"""Train predictor heads on cached latents, one run per (head, p, seed); resumable, per-step timing.

    python -m cvar.predictors.train_heads --data-dir $STABLEWM_HOME/pusht/data/main-grid-v1 \
        --p 0.15 --heads det,mix,flow --seed 0 --run-root $RUNS_DIR/train-p0.15-s0 [--device cuda] [--smoke]

Data (cvar/data/collect.py, condition dir cond-p<p>/chunk_*.npz): latents z for every observation,
actions per row. Windows are LeWM's training windows (config/train: history 3, frameskip 5,
num_preds 1): rows j, j+5, j+10, j+15 of one episode, with action blocks a_k = the 5 env actions
from row j+5k (normalized by the expert StandardScaler, flattened to 10-d). Inputs z[0:3], a[0:3];
targets z[1:4]; the loss covers all 3 causal positions, as upstream's
`(pred_emb - tgt_emb).pow(2).mean()`. Validation = episodes with ep_index % 20 == 3 (5%; the same
episodes at every p, since episodes are paired across p).

Recipe (decision 2026-11-30, identical for all heads): upstream's optimizer (config/train/lewm.yaml:
AdamW lr 5e-5, weight decay 1e-3, batch 128, grad clip 1.0, bf16 autocast on CUDA, fp32 on CPU), at
most 40 epochs (--epochs; 20 until the 2026-11-30 evening decision), validation after every epoch, early stopping with patience 3 (--patience):
stop once 3 consecutive epochs fail to beat the best val_loss; the final weights are the best-val
epoch's (candidates: epochs 1.., not the step-0 weights; the step-0 val_loss is logged for comparison).
Validation uses fixed draws: a generator re-seeded (10000 + seed) at every validation, the same val
windows in the same order, so flow tau/eps, the flow mean's eps and anything else random are identical
across epochs and val losses are comparable. Training seed k:
the data order (permutation per epoch from default_rng([seed, epoch])) is the same for every head;
head-specific randomness (mixture init noise, flow eps/tau) from a torch.Generator seeded
(seed, head). model.train() for training steps, model.eval() for validation (decision 2026-11-29).

Per run dir <run-root>/<head>-p<p>-s<seed>/:
  metrics.jsonl  every --log-every steps: step, epoch, wall_s, step_time_s (mean GPU-synchronized
                 seconds per step over the interval), windows_per_s, train_loss, lr; and val rows
                 (val_loss, val_mse_sum_last = squared error summed over 192 dims at the last position,
                 for the head's mean prediction) at step 0 and after every epoch.
  ckpt/          wall-clock checkpoints (--ckpt-every-s, default 900 s), atomic, newest kept; SIGTERM or
                 a termination warning -> checkpoint and exit 75; a rerun resumes exactly.
  best.pt        weights of the best epoch so far (atomic; part of the resume state).
  final.pt       the best epoch's weights + meta when the run finishes. A run stopped by patience then
                 removes ckpt/ and best.pt; a run that ends at the epoch cap KEEPS them (ckpt/ = full state
                 with optimizer at the cap), so `--extend --epochs <more>` can continue it later: it renames
                 done.json / final.pt to done_e<old>.json / final_e<old>.pt and resumes from the cap.
  done.json      chosen_epoch, best_val_loss, epochs_run, stopped_early, val_loss_step0; timing summary
                 (median step time, windows/s, wall time) and rollout timing.
Runs already done (done.json present) are skipped, so one job resumes across all its heads.
Resume test hook: CVL_SIGTERM_AT_STEP=<head>:<step> sends this process a real SIGTERM after that step.
Early-stop test hook (--smoke only): CVL_FAKE_VAL_LOSS=v1,v2,... replaces epoch k's val_loss by v_k for
the stopping decision (smoke data has no val episodes); the real val_loss is still logged.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

from cvar.predictors.heads import HeadModel, param_counts
from cvar.utils.resilience import CheckpointManager, InterruptGuard, rng_state, restore_rng_state, save_atomic

HIST, SKIP = 3, 5
SPAN = HIST * SKIP  # window covers rows j .. j+15
VAL_MOD, VAL_REM = 20, 3
EXIT_INTERRUPTED = 75


def load_condition(data_dir: Path, p: float):
    d = data_dir / f"cond-p{p:g}"
    files = sorted(d.glob("chunk_*.npz"))
    if not files:
        sys.exit(f"ERROR: no chunks in {d}")
    Z, A, starts, val = [], [], [], []
    row0 = 0
    for f in files:
        with np.load(f) as c:
            z, a = c["z"], c["action"]
            off, ln, epi = c["ep_offset"].astype(np.int64), c["ep_len"].astype(np.int64), c["ep_index"]
        for o, L, e in zip(off, ln, epi):
            if L < SPAN + 1:
                continue
            js = row0 + o + np.arange(L - SPAN)
            starts.append(js)
            val.append(np.full(len(js), int(e) % VAL_MOD == VAL_REM))
        Z.append(z); A.append(a)
        row0 += len(z)
    return (np.concatenate(Z), np.concatenate(A), np.concatenate(starts), np.concatenate(val), len(files))


def action_scaler():
    with np.load(Path(os.environ["STABLEWM_HOME"]) / "pusht" / "expert_eval_states.npz") as ev:
        return ev["scaler_action_mean"].astype(np.float32), ev["scaler_action_scale"].astype(np.float32)


class Windows:
    def __init__(self, Z, A, device):
        mean, scale = action_scaler()
        self.Z = torch.as_tensor(Z, dtype=torch.float32, device=device)
        self.A = torch.as_tensor(np.nan_to_num((A - mean) / scale), dtype=torch.float32, device=device)
        self.fr = torch.arange(HIST + 1, device=device) * SKIP
        self.ac = torch.arange(SPAN, device=device)

    def batch(self, starts: torch.Tensor):
        z = self.Z[starts[:, None] + self.fr]                                  # (B, 4, 192)
        a = self.A[starts[:, None] + self.ac].reshape(len(starts), HIST, -1)   # (B, 3, 10)
        return z[:, :HIST], a, z[:, 1:]


class EarlyStop:
    """Best-val tracking with patience. NaN val (no val windows) counts as an improvement: then the
    last epoch is kept and nothing stops early."""

    def __init__(self, patience: int):
        self.patience = patience
        self.best, self.best_epoch, self.bad, self.stopped, self.v0 = math.inf, None, 0, False, None

    def update(self, epoch, vl: float) -> bool:
        if math.isnan(vl) or vl < self.best:
            self.best = vl if not math.isnan(vl) else self.best
            self.best_epoch, self.bad = epoch, 0
            return True
        self.bad += 1
        self.stopped = self.bad >= self.patience
        return False

    def state(self) -> dict:
        return dict(best=self.best, best_epoch=self.best_epoch, bad=self.bad, stopped=self.stopped, v0=self.v0)

    def load(self, d: dict) -> None:
        for k, v in d.items():
            setattr(self, k, v)


def fake_val(epoch: int):
    v = os.environ.get("CVL_FAKE_VAL_LOSS")
    if not v:
        return None
    vals = [float(x) for x in v.split(",")]
    return vals[epoch - 1] if 1 <= epoch <= len(vals) else None


def head_mean(model: HeadModel, h, gen):
    if model.kind == "flow":
        return model.head.mean(h, n=8, gen=gen)
    return model.head.mean(h)


@torch.no_grad()
def validate(model, win, val_starts, device, seed, bs=1024):
    if len(val_starts) == 0:
        return float("nan"), float("nan")
    model.eval()
    gen = torch.Generator(device=device).manual_seed(10_000 + seed)  # fixed draws: same at every validation
    tot, mse, n = 0.0, 0.0, 0
    for i in range(0, len(val_starts), bs):
        s = val_starts[i:i + bs]
        z, a, zt = win.batch(s)
        with autocast(device):
            h = model.trunk(z, a)
            loss = model.head.loss(h, zt, gen)
        pred = head_mean(model, h.float(), gen)[:, -1]
        tot += float(loss) * len(s)
        mse += float((pred.float() - zt[:, -1]).pow(2).sum(-1).sum())
        n += len(s)
    model.train()
    return tot / n, mse / n


def autocast(device):
    if str(device).startswith("cuda"):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


@torch.no_grad()
def time_rollout(model, device, S, N=300, steps=5, n_euler=4, reps=5):
    """Planning-shaped forward: N candidates x S samples, LeWM's 5 autoregressive predictions with
    history <= 3 (context 1). Median seconds per call (one get_cost minus encoding)."""
    model.eval()
    B = N * S
    gen = torch.Generator(device=device).manual_seed(0)
    a = torch.randn(B, steps, 10, generator=gen, device=device)
    times = []
    for r in range(reps + 1):
        z = torch.randn(B, 1, 192, generator=gen, device=device)
        sync(device); t0 = time.perf_counter()
        with autocast(device):
            for t in range(steps):
                h = model.trunk(z[:, -HIST:], a[:, max(0, t + 1 - HIST):t + 1])[:, -1]
                noise = (torch.rand(B, generator=gen, device=device) if model.kind == "mix"
                         else torch.randn(B, 192, generator=gen, device=device))
                nxt = model.head.sample(h.float(), noise, n_euler=n_euler)
                z = torch.cat([z, nxt[:, None].to(z.dtype)], 1)
        sync(device)
        if r:
            times.append(time.perf_counter() - t0)
    model.train()
    return float(np.median(times))


def train_one(args, head: str, Z, A, starts, is_val, lewm, device, guard: InterruptGuard) -> int:
    run = Path(args.run_root) / f"{head}-p{args.p:g}-s{args.seed}"
    run.mkdir(parents=True, exist_ok=True)
    if (run / "done.json").exists():
        d = json.loads((run / "done.json").read_text())
        if not (args.extend and d.get("stopped_early") is False and (run / "ckpt").is_dir()
                and (run / "best.pt").exists() and args.epochs > d["epochs"]):
            print(f"[train] {run.name}: done.json present, skipping", flush=True)
            return 0
        tag = f"e{d['epochs']}"
        os.replace(run / "final.pt", run / f"final_{tag}.pt")
        os.replace(run / "done.json", run / f"done_{tag}.json")
        print(f"[train] {run.name}: --extend: ended at the {d['epochs']}-epoch cap; continuing to {args.epochs} "
              f"(previous result kept as final_{tag}.pt / done_{tag}.json)", flush=True)
    torch.manual_seed(args.seed)
    gen_init = torch.Generator().manual_seed(1000 * args.seed + {"det": 1, "mix": 2, "flow": 3}[head])
    model = HeadModel(lewm, head, gen_init).to(device)
    model.train()
    counts = param_counts(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    gen = torch.Generator(device=device).manual_seed(2000 * args.seed + {"det": 1, "mix": 2, "flow": 3}[head])
    win = Windows(Z, A, device)
    tr = torch.as_tensor(starts[~is_val], device=device)
    va = torch.as_tensor(starts[is_val][:args.val_max], device=device)
    spe = len(tr) // args.batch_size
    if args.epoch_steps:
        spe = min(spe, args.epoch_steps)
    total = spe * args.epochs if args.max_steps is None else min(spe * args.epochs, args.max_steps)

    ckm = CheckpointManager(str(run), every_s=args.ckpt_every_s, keep=1)
    st = ckm.load_latest()
    step, epoch, it = 0, 0, 0
    es = EarlyStop(args.patience)
    if st is not None:
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        step, epoch, it = st["step"], st["epoch"], st["it"]
        es.load(st["es"])
        gen.set_state(st["gen"].cpu() if hasattr(st["gen"], "cpu") else st["gen"])
        restore_rng_state(st["rng"])
        print(f"[train] {run.name}: resumed at step {step} (epoch {epoch}, batch {it})", flush=True)
    meta = dict(head=head, p=args.p, seed=args.seed, params=counts, windows_train=int(len(tr)),
                windows_val=int(is_val.sum()), steps_per_epoch=spe, total_steps=total, epochs=args.epochs,
                batch_size=args.batch_size, lr=args.lr, wd=args.wd, clip=args.clip, device=str(device),
                smoke=args.smoke, chunks=args.n_chunks, patience=args.patience, val_windows_used=int(len(va)),
                recipe=f"2026-11-30: <= {args.epochs} epochs, val every epoch, early stop patience {args.patience}, best-val weights")
    (run / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[train] {run.name}: {json.dumps(meta)}", flush=True)
    mlog = open(run / "metrics.jsonl", "a")

    def log(rec):
        mlog.write(json.dumps(rec) + "\n"); mlog.flush()

    def state():
        return dict(model=model.state_dict(), opt=opt.state_dict(), step=step, epoch=epoch, it=it,
                    gen=gen.get_state(), rng=rng_state(), es=es.state())

    def end_of_epoch(label):
        vl, vm = validate(model, win, va, device, args.seed)
        fv = fake_val(epoch) if args.smoke else None
        used = vl if fv is None else fv
        improved = es.update(label, used)
        if improved:
            save_atomic(dict(model=model.state_dict(), meta=dict(epoch=label, step=step, val_loss=used)),
                        str(run / "best.pt"))
        rec = dict(step=step, epoch=label, wall_s=time.time() - t_start, val_loss=vl, val_mse_sum_last=vm,
                   best_epoch=es.best_epoch, bad_epochs=es.bad)
        if fv is not None:
            rec["val_loss_fake"] = fv
        log(rec)
        print(f"[train] {run.name}: epoch {label} val_loss {vl:.5f} val_mse_sum_last {vm:.4f}"
              + (f" (fake {fv})" if fv is not None else "")
              + f" best epoch {es.best_epoch} bad {es.bad}/{args.patience}", flush=True)
        if es.stopped:
            print(f"[train] {run.name}: early stop after epoch {label}: {args.patience} epochs without "
                  f"improvement; best epoch {es.best_epoch} (val_loss {es.best:.5f})", flush=True)

    t_start = time.time()
    if step == 0:
        vl, vm = validate(model, win, va, device, args.seed)
        es.v0 = vl
        log(dict(step=0, epoch=0, wall_s=0.0, val_loss=vl, val_mse_sum_last=vm))
        print(f"[train] {run.name}: step 0 val_loss {vl:.5f} val_mse_sum_last {vm:.4f}", flush=True)
    if guard.should_stop():  # SIGTERM during setup / step-0 validation: nothing to save beyond a checkpoint
        ckm.save_now(state(), step)
        print(f"[resilience] stop requested before training {run.name} (step {step}); exiting {EXIT_INTERRUPTED}",
              flush=True)
        mlog.close()
        return EXIT_INTERRUPTED
    acc = torch.zeros((), device=device)
    sync(device); t_int = time.perf_counter(); steps_int = 0
    step_times = []
    while step < total and not es.stopped:
        perm_np = np.random.default_rng([args.seed, epoch]).permutation(len(tr))
        perm = torch.as_tensor(perm_np, device=device)
        while it < spe and step < total:
            s = tr[perm[it * args.batch_size:(it + 1) * args.batch_size]]
            z, a, zt = win.batch(s)
            with autocast(device):
                loss = model.loss(z, a, zt, gen)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            step += 1; it += 1; steps_int += 1
            acc += loss.detach().float()  # no host sync per step
            if os.environ.get("CVL_SIGTERM_AT_STEP") == f"{head}:{step}":  # resume test hook (smoke only)
                os.kill(os.getpid(), signal.SIGTERM)
            if step % args.log_every == 0:
                sync(device)
                dt = (time.perf_counter() - t_int) / steps_int
                step_times.append(dt)
                tl = float(acc) / steps_int
                log(dict(step=step, epoch=epoch, wall_s=time.time() - t_start, step_time_s=dt,
                         windows_per_s=args.batch_size / dt, train_loss=tl, lr=opt.param_groups[0]["lr"]))
                if step % (args.log_every * 10) == 0:
                    print(f"[train] {run.name}: step {step}/{total} ep {epoch} loss {tl:.5f} "
                          f"{dt * 1e3:.1f} ms/step", flush=True)
                acc.zero_()
                t_int = time.perf_counter(); steps_int = 0
            if guard.should_stop():
                ckm.save_now(state(), step)
                waited = guard.seconds_since_sigterm()
                print(f"[resilience] checkpointed at step {step}; exiting {EXIT_INTERRUPTED}"
                      + (f" ({waited:.1f} s after SIGTERM)" if waited is not None else ""), flush=True)
                mlog.close()
                return EXIT_INTERRUPTED
            ckm.maybe_save(state, step)
        if it >= spe:
            epoch += 1; it = 0
            end_of_epoch(epoch)
    if it and not es.stopped:  # stopped mid-epoch by --max-steps: the partial epoch is a candidate too
        end_of_epoch(round(epoch + it / spe, 3))
    at_cap = not es.stopped
    if at_cap:  # ended at the epoch cap (or --max-steps): keep the full state for --extend
        ckm.save_now(state(), step)
    if not (run / "best.pt").exists():  # no epoch completed (total = 0): keep the current weights
        save_atomic(dict(model=model.state_dict(), meta=dict(epoch=0, step=step, val_loss=es.v0)), str(run / "best.pt"))
    best = torch.load(run / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    chosen = dict(chosen_epoch=best["meta"]["epoch"], chosen_step=best["meta"]["step"],
                  best_val_loss=best["meta"]["val_loss"], epochs_run=epoch + (round(it / spe, 3) if it else 0),
                  stopped_early=bool(es.stopped), val_loss_step0=es.v0, kept_ckpt_for_extend=at_cap)
    log(dict(step=step, epoch=epoch, **chosen))
    print(f"[train] {run.name}: CHOSEN epoch {chosen['chosen_epoch']} (val_loss {chosen['best_val_loss']}; "
          f"step 0 {es.v0}); ran {chosen['epochs_run']} epochs, early stop {es.stopped}", flush=True)
    S = 1 if head == "det" else args.S
    roll = time_rollout(model, device, S, N=args.rollout_N)
    done = dict(meta, **chosen, step=step, wall_s_this_pod=time.time() - t_start,
                step_time_s_median=float(np.median(step_times)) if step_times else None,
                windows_per_s_median=float(args.batch_size / np.median(step_times)) if step_times else None,
                rollout_s_median={"S": S, "N": args.rollout_N, "n_euler": 4, "seconds": roll})
    save_atomic(dict(model=model.state_dict(), meta=done), str(run / "final.pt"))
    (run / "done.json").write_text(json.dumps(done, indent=1))
    if not at_cap:
        shutil.rmtree(run / "ckpt", ignore_errors=True)
        (run / "best.pt").unlink(missing_ok=True)  # final.pt holds the same weights
    print(f"[train] {run.name}: done {json.dumps(done)}", flush=True)
    mlog.close()
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--p", type=float, required=True)
    ap.add_argument("--heads", default="det,mix,flow")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=None, help="epoch cap (default 40; smoke 8)")
    ap.add_argument("--extend", action="store_true", help="continue runs that ended at a smaller epoch cap")
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--epoch-steps", type=int, default=None, help="cap steps per epoch (smoke tests)")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--S", type=int, default=8)
    ap.add_argument("--rollout-N", type=int, default=300)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--ckpt-every-s", type=float, default=900)
    ap.add_argument("--val-max", type=int, default=20_000)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny CPU run: <= 8 epochs of 5 steps, batch 16")
    a = ap.parse_args(argv)
    if a.smoke:
        a.epochs = a.epochs or 8
        a.batch_size, a.log_every, a.val_max, a.rollout_N = 16, 5, 256, 8
        a.epoch_steps = a.epoch_steps or 5
    a.epochs = a.epochs or 40
    if not a.smoke and os.environ.get("CVL_FAKE_VAL_LOSS"):
        sys.exit("ERROR: CVL_FAKE_VAL_LOSS is a smoke-test hook; unset it")
    if "CVL_NCPU" in os.environ:
        torch.set_num_threads(int(os.environ["CVL_NCPU"]))
    guard = InterruptGuard()  # ONE guard for the process: a SIGTERM between runs must not be forgotten
    from cvar.utils.checkpoint import load_lewm

    Z, A, starts, is_val, n_chunks = load_condition(Path(a.data_dir), a.p)
    a.n_chunks = n_chunks
    print(f"[train] p={a.p:g}: {len(Z)} rows, {len(starts)} windows ({int(is_val.sum())} val) from {n_chunks} chunks",
          flush=True)
    lewm = load_lewm("pusht/lewm", "cpu")
    rc = 0
    for head in a.heads.split(","):
        if guard.should_stop():  # a SIGTERM that arrived after the previous run's last training step
            waited = guard.seconds_since_sigterm()
            print(f"[resilience] stop requested; not starting {head}; exiting {EXIT_INTERRUPTED}"
                  + (f" ({waited:.1f} s after SIGTERM)" if waited is not None else ""), flush=True)
            return EXIT_INTERRUPTED
        rc = train_one(a, head, Z, A, starts, is_val, lewm, a.device, guard)
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
