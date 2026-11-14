"""Collect stochastic-PushT training data and encode it with the frozen LeWM encoder in one pass.

    python -m cvar.data.collect --out-dir $STABLEWM_HOME/pusht/data/main-grid-v1 [--device cuda] [--smoke]
    python -m cvar.data.collect --plan-only ...      # print episode counts, steps and disk estimate

Plan (decision 2026-11-13 "Training data for the heads"; kick size medium, decision "Kick size"):
  conditions  p in {0, 0.05, 0.15}, medium kicks (config/cvar/env/pusht_stoch.yaml), physics off.
  episodes    per condition, the SAME 4,000 episode specs (paired across p):
                replay0  1,500 expert episodes replayed open loop from their start state, no action noise
                replay2  1,500 expert episodes replayed with Gaussian action noise, sigma = 0.2 x the
                         expert action std (StandardScaler scale), clipped to the action space
                weak     1,000 WeakPolicy-style near-block random-action episodes from expert start
                         states, as long as the source episode
              source episodes drawn without replacement (seed 0) from the expert episodes NOT in
              excluded_episodes (no eval pair's episode is ever used); disjoint across the 3 kinds.
  seeds       env reset seed (= kick stream, via StochasticPushT) and action-noise / weak-policy seed
              derived from (base seed, episode index): identical in every condition, so kicks are
              coupled across p.
  workers     CVL_NCPU processes step + render (224 px) episodes; the main process encodes their
              frames on the device (uint8 upload, ImageNet normalization on the device; equal to
              eval.py's transform, gpu_timing max |emb diff| 0.0) in fp32 and stores fp16.
Storage, per condition dir cond-p<p>/, one file per chunk of 100 episodes, written atomically
(tmp + rename; a rerun skips finished chunks; chunks interleave conditions so a partial run stays
paired):
  chunk_XXXX.npz      z (rows, 192) fp16 latents, one per observation (T+1 per episode: the start
                      observation and one after every step); state (rows, 7) f32; action (rows, 2) f32
                      (action taken at that row; NaN on an episode's last row); kick (rows, 6) f32
                      ([fired, u, theta, dist, rot, scale] of the kick applied during that step; NaN
                      last row); terminated (rows,) bool; per episode: ep_offset, ep_len (= T+1),
                      ep_index, kind (0 replay0, 1 replay2, 2 weak), source_episode, reset_seed;
                      fp16 check: max |z - fp16(z)| and rounding MSE / consecutive-step MSE.
  frames_XXXX.npz     224 px uint8 frames of the episodes with ep_index % 5 == 0 (20%), all rows:
                      one zlib (level 6) stream per episode, compressed in the worker: frames_zlib
                      (concatenated bytes), frames_zlib_offset, frame_ep_index, frame_ep_len. Decode
                      episode i: np.frombuffer(zlib.decompress(b[o[i]:o[i+1]]), uint8).reshape(len, 224, 224, 3).
  manifest.json       plan, config, code SHA; summary.json written at the end (counts, kick rates).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np

PS = (0.0, 0.05, 0.15)
KINDS = {"replay0": 0, "replay2": 1, "weak": 2}
COUNTS = {"replay0": 1500, "replay2": 1500, "weak": 1000}
NOISE_SIGMA = 0.2
CHUNK = 100
FRAME_EVERY = 5  # keep frames for ep_index % 5 == 0 (20%)


def store() -> Path:
    return Path(os.environ["STABLEWM_HOME"]) / "pusht"


def episode_specs(counts: dict, base_seed: int, max_steps: int | None) -> tuple[list[dict], dict]:
    # NpzFile[key] decompresses the whole array on every access: read each array exactly once
    with np.load(store() / "expert_columns.npz") as zf:
        z = {k: zf[k] for k in ("ep_len", "ep_offset", "excluded_episodes", "state", "action")}
    with np.load(store() / "expert_eval_states.npz") as ef:
        ev = {"scaler_action_scale": ef["scaler_action_scale"]}
    ep_len, ep_off = z["ep_len"].astype(np.int64), z["ep_offset"].astype(np.int64)
    allowed = np.setdiff1d(np.arange(len(ep_len)), z["excluded_episodes"])
    rng = np.random.default_rng(base_seed)
    pick = rng.choice(allowed, size=sum(counts.values()), replace=False)
    scale = ev["scaler_action_scale"].astype(np.float32)
    specs, i, k0 = [], 0, 0
    for kind, n in counts.items():
        for e in pick[k0:k0 + n]:
            e = int(e)
            T = int(ep_len[e]) if max_steps is None else min(int(ep_len[e]), max_steps)
            o = int(ep_off[e])
            ss = np.random.SeedSequence([base_seed, i])
            reset_seed, noise_seed = (int(x) for x in ss.generate_state(2))
            spec = {"ep_index": i, "kind": kind, "source_episode": e, "T": T, "reset_seed": reset_seed,
                    "noise_seed": noise_seed, "state0": z["state"][o].astype(np.float64),
                    "goal": z["state"][o + int(ep_len[e]) - 1].astype(np.float64)}
            if kind != "weak":
                spec["actions"] = z["action"][o:o + T].astype(np.float32)
                spec["noise_std"] = (NOISE_SIGMA * scale) if kind == "replay2" else None
            specs.append(spec)
            i += 1
        k0 += n
    info = {"n_allowed_episodes": int(len(allowed)), "n_excluded": int(len(z["excluded_episodes"])),
            "action_scale": scale.tolist(), "noise_std_env_units": (NOISE_SIGMA * scale).tolist()}
    return specs, info


# ----------------------------------------------------------------------------- worker side

_ENVS: dict = {}


def _env(p: float):
    if p not in _ENVS:
        import stable_worldmodel.envs.pusht.env as pusht
        from cvar.envs.stochastic_pusht import StochasticPushT, load_config

        cfg = load_config()
        assert not cfg.get("randomize_physics", False)
        _ENVS[p] = StochasticPushT.from_config(pusht.PushT(), cfg, p=p)
    return _ENVS[p]


def run_episode(args: tuple) -> dict:
    p, spec = args
    from cvar.data.throughput_probe import near_block_action

    env = _env(p)
    obs, _ = env.reset(seed=spec["reset_seed"], options={"state": spec["state0"].copy(),
                                                          "goal_state": spec["goal"].copy()})
    rng = np.random.default_rng(spec["noise_seed"])
    lo, hi = env.action_space.low, env.action_space.high
    T = spec["T"]
    frames = np.empty((T + 1, 224, 224, 3), np.uint8)
    states = np.empty((T + 1, 7), np.float32)
    actions = np.full((T + 1, 2), np.nan, np.float32)
    kicks = np.full((T + 1, 6), np.nan, np.float32)
    term = np.zeros(T + 1, bool)
    frames[0], states[0] = env.render(), obs["state"]
    for t in range(T):
        if spec["kind"] == "weak":
            a = near_block_action(env.unwrapped, rng)
        else:
            a = spec["actions"][t].copy()
            if spec["noise_std"] is not None:
                a = a + rng.normal(0.0, 1.0, 2).astype(np.float32) * spec["noise_std"]
            a = np.clip(a, lo, hi).astype(np.float32)
        obs, _, terminated, _, info = env.step(a)
        actions[t], kicks[t], term[t + 1] = a, info["cvl_kick"], terminated
        frames[t + 1], states[t + 1] = env.render(), obs["state"]
    keep = spec["ep_index"] % FRAME_EVERY == 0
    return {"p": p, "ep_index": spec["ep_index"], "frames": frames, "state": states, "action": actions,
            "kick": kicks, "terminated": term, "kind": KINDS[spec["kind"]],
            "source_episode": spec["source_episode"], "reset_seed": spec["reset_seed"],
            "frames_z": zlib.compress(frames.tobytes(), 6) if keep else None}


def _worker_init():
    import signal

    import torch
    # the parent's InterruptGuard handler is inherited across fork; workers must die on pool.terminate()
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the parent decides
    torch.set_num_threads(1)


# ----------------------------------------------------------------------------- main side

def encode_frames(model, pre, frames: np.ndarray, device: str, batch: int = 256) -> np.ndarray:
    import torch

    out = []
    with torch.inference_mode():
        for i in range(0, len(frames), batch):
            out.append(model.encode({"pixels": pre(frames[i:i + batch])})["emb"][:, -1].float().cpu())
    return torch.cat(out).numpy()


def save_chunk(cdir: Path, ci: int, eps: list[dict]) -> dict:
    z32 = np.concatenate([e["z"] for e in eps])
    lens = np.array([len(e["state"]) for e in eps])
    off = np.concatenate([[0], np.cumsum(lens)[:-1]])
    z16 = z32.astype(np.float16)
    err = np.abs(z32 - z16.astype(np.float32))
    same = np.ones(len(z32) - 1, bool)
    same[off[1:] - 1] = False  # no consecutive pair across an episode boundary
    step_mse = float(((z32[1:][same] - z32[:-1][same]) ** 2).mean())
    data = {"z": z16, "state": np.concatenate([e["state"] for e in eps]),
            "action": np.concatenate([e["action"] for e in eps]), "kick": np.concatenate([e["kick"] for e in eps]),
            "terminated": np.concatenate([e["terminated"] for e in eps]), "ep_offset": off, "ep_len": lens,
            "ep_index": np.array([e["ep_index"] for e in eps]), "kind": np.array([e["kind"] for e in eps], np.int8),
            "source_episode": np.array([e["source_episode"] for e in eps]),
            "reset_seed": np.array([e["reset_seed"] for e in eps], np.uint64),
            "fp16_max_abs_err": np.float32(err.max()),
            "fp16_round_to_step_mse": np.float64(float((err ** 2).mean()) / step_mse)}
    keep = [e for e in eps if e["frames_z"] is not None]
    blobs = [np.frombuffer(e["frames_z"], np.uint8) for e in keep]
    fdata = {"frames_zlib": np.concatenate(blobs) if blobs else np.zeros(0, np.uint8),
             "frames_zlib_offset": np.concatenate([[0], np.cumsum([len(x) for x in blobs])]).astype(np.int64),
             "frame_ep_index": np.array([e["ep_index"] for e in keep], np.int64),
             "frame_ep_len": np.array([len(e["state"]) for e in keep], np.int64),
             "frame_shape": np.array([224, 224, 3]), "codec": np.array("zlib level 6 of the episode's (T+1,224,224,3) uint8 frames")}
    # frames first, chunk last: chunk_XXXX.npz existing means the whole chunk (both files) is done
    for name, d in ((f"frames_{ci:04d}.npz", fdata), (f"chunk_{ci:04d}.npz", data)):
        tmp = cdir / (name + ".tmp.npz")
        np.savez(tmp, **d)  # frames are already zlib-compressed by the worker
        os.replace(tmp, cdir / name)
    fired = np.nansum(data["kick"][:, 0])
    full = np.nansum((data["kick"][:, 0] == 1) & (data["kick"][:, 5] == 1.0))
    return {"episodes": len(eps), "rows": int(lens.sum()), "steps": int((lens - 1).sum()),
            "kicks_fired": int(fired), "kicks_full": int(full),
            "fp16_max_abs_err": float(err.max()), "fp16_round_to_step_mse": data["fp16_round_to_step_mse"].item(),
            "bytes": (cdir / f"chunk_{ci:04d}.npz").stat().st_size + (cdir / f"frames_{ci:04d}.npz").stat().st_size}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--base-seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=None, help="default CVL_NCPU")
    ap.add_argument("--resume", default="auto", choices=["auto"])
    ap.add_argument("--smoke", action="store_true", help="4 episodes per kind, <= 30 steps, chunks of 4")
    ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args(argv)
    global CHUNK
    counts, max_steps = (dict(replay0=4, replay2=4, weak=4), 30) if a.smoke else (COUNTS, None)
    if a.smoke:
        CHUNK = 4
    specs, sinfo = episode_specs(counts, a.base_seed, max_steps)
    n_chunks = (len(specs) + CHUNK - 1) // CHUNK
    steps = sum(s["T"] for s in specs)
    rows = steps + len(specs)
    n_frame_rows = sum(s["T"] + 1 for s in specs if s["ep_index"] % FRAME_EVERY == 0)
    est = {"episodes_per_condition": len(specs), "steps_per_condition": steps, "rows_per_condition": rows,
           "chunks_per_condition": n_chunks, "frame_rows_per_condition": n_frame_rows,
           # bytes: latents 384, state 28, action 8, kick 24, terminated 1 (np.savez, uncompressed);
           # frames ~2,138 B each (zlib, measured in results/phase0/data_probe.json)
           "est_bytes_per_condition": int(rows * (384 + 28 + 8 + 24 + 1) + n_frame_rows * 2138),
           **sinfo}
    est["est_bytes_total"] = est["est_bytes_per_condition"] * len(PS)
    print("plan:", json.dumps({k: v for k, v in est.items() if not isinstance(v, list)}), flush=True)
    if a.plan_only:
        return 0

    import torch
    from cvar.eval.gpu_timing import device_preprocess
    from cvar.utils.checkpoint import load_lewm
    from cvar.utils.resilience import InterruptGuard

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ncpu = int(os.environ.get("CVL_NCPU", "1"))
    workers = a.workers or ncpu
    torch.set_num_threads(max(1, ncpu // 2) if device == "cpu" else 1)
    out = Path(a.out_dir)
    for p in PS:
        (out / f"cond-p{p:g}").mkdir(parents=True, exist_ok=True)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    man = out / "manifest.json"
    if not man.exists():
        man.write_text(json.dumps({"plan": est, "ps": PS, "counts": counts, "noise_sigma": NOISE_SIGMA,
                                   "chunk": CHUNK, "frame_every": FRAME_EVERY, "base_seed": a.base_seed,
                                   "smoke": a.smoke, "git": sha, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=1))
    guard = InterruptGuard()
    todo = [(ci, p) for ci in range(n_chunks) for p in PS
            if not (out / f"cond-p{p:g}" / f"chunk_{ci:04d}.npz").exists()]
    print(f"[collect] {n_chunks} chunks x {len(PS)} conditions; {len(todo)} to do; {workers} workers; device {device}",
          flush=True)
    if not todo:
        return finish(out)
    log = out / "chunks.jsonl"
    tasks = [(ci, p, sp) for ci, p in todo for sp in specs[ci * CHUNK:(ci + 1) * CHUNK]]
    # Pool before CUDA init (fork after CUDA is unsafe); workers run ahead of the encoder (ordered imap).
    with mp.get_context("fork").Pool(workers, initializer=_worker_init) as pool:
        model = load_lewm("pusht/lewm", device)
        pre = device_preprocess(device)
        t_start, steps_done, t_chunk, buf = time.time(), 0, time.time(), []
        results = pool.imap(run_episode, [(p, sp) for _, p, sp in tasks], chunksize=1)
        for (ci, p, sp), ep in zip(tasks, results):
            assert ep["ep_index"] == sp["ep_index"] and ep["p"] == p
            ep["z"] = encode_frames(model, pre, ep.pop("frames"), device)
            buf.append(ep)
            n_in_chunk = len(specs[ci * CHUNK:(ci + 1) * CHUNK])
            if len(buf) == n_in_chunk:
                st = save_chunk(out / f"cond-p{p:g}", ci, buf)
                st.update(chunk=ci, p=p, wall_s=round(time.time() - t_chunk, 2))
                with open(log, "a") as fh:
                    fh.write(json.dumps(st) + "\n")
                steps_done += st["steps"]
                print(f"[collect] p={p:<5g} chunk {ci:3d}: {st['episodes']} ep {st['steps']} steps, {st['wall_s']:.1f} s; "
                      f"{steps_done / (time.time() - t_start):.0f} steps/s so far; fp16 ratio "
                      f"{st['fp16_round_to_step_mse']:.1e}", flush=True)
                buf, t_chunk = [], time.time()
            if guard.should_stop():  # unfinished chunk is dropped; it is seeded, so the rerun redoes it identically
                dt = guard.seconds_since_sigterm()
                print("[resilience] stopping after this episode; rerun resumes from the last saved chunk"
                      + (f" ({dt:.1f} s after SIGTERM)" if dt is not None else " (termination warning)"), flush=True)
                pool.terminate()
                return 75
    return finish(out)


def finish(out: Path) -> int:
    rows = [json.loads(x) for x in (out / "chunks.jsonl").read_text().splitlines() if x.strip()]
    last = {}
    for r in rows:  # a chunk re-done after an interrupt mid-save: keep the latest record
        last[(r["p"], r["chunk"])] = r
    summ = {}
    for p in PS:
        rs = [r for (pp, _), r in last.items() if pp == p]
        st = sum(r["steps"] for r in rs)
        summ[f"p{p:g}"] = {"chunks": len(rs), "episodes": sum(r["episodes"] for r in rs), "steps": st,
                           "fired_rate": sum(r["kicks_fired"] for r in rs) / max(st, 1),
                           "full_rate": sum(r["kicks_full"] for r in rs) / max(st, 1),
                           "bytes": sum(r["bytes"] for r in rs),
                           "fp16_round_to_step_mse_max": max((r["fp16_round_to_step_mse"] for r in rs), default=None),
                           "steps_per_s_median": float(np.median([r["steps"] / r["wall_s"] for r in rs])) if rs else None}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print("[collect] done:", json.dumps(summ), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
