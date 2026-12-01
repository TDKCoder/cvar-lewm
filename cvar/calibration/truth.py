"""H3 ground truth: true simulator outcomes of fixed (state, plan) pairs under kicks (CPU worker).

    python -m cvar.calibration.truth --out $RUNS_DIR/h3-truth [--ps 0.15 0.05 0] [--rollouts 32] [--smoke]

Items (state, plan), from the pretrained-LeWM kick checks (runs/phase0-gpu-eval-pusht/kickcheck = our
seed-0 pairs 0-49, and its replication runs/phase0-evict-test/kickcheck = pairs 50-99; none are main-grid
pairs): for each pair's p = 0 episode,
  segment 0: the pair's start state and the episode's first 25 env actions (= its first plan; identical in
             every condition, since call 0 sees the same observation and CEM seed);
  segment 1: the state after replaying those 25 actions at p = 0 (deterministic) and the next 25 actions,
             if the episode lasted >= 50 steps.
For each item and p: R rollouts (default 32) of the 25 actions from the item's state in
cvar/PushTStoch-v0 (medium kicks at p; base env and kick stream seeded per (item, rollout)), goal pose set
as in eval (env._set_goal_state), final frame rendered and encoded by the frozen LeWM encoder -> y (R, 192).
Cost of an outcome: c = ||y - z_goal||^2 with z_goal = encoding of the pair's goal frame (as the planner's
cost). Start latent z0 = encoding of the env's render after placing the state (what the planner sees).
Action blocks for the predictor: the 25 actions normalized by the expert scaler, 5 blocks of 5 x 2 = 10-d.

Output per p: <out>/truth-p<p>.npz with z0 (M, D), z_goal (M, D), blocks (M, 5, 10), y (M, R, D),
c_true (M, R), kicks_fired (M, R), item_pair, item_segment, states (M, 7); plus items.json.
Writes each p's file atomically when that p is complete; finished p are skipped on a rerun.

Note: each rollout resets the base env with its own seed (as an eval episode does with its kick seed);
PushT.reset steps physics before the state is placed, which leaves slightly different pymunk contact state.
So the p = 0 "truth" is not exactly deterministic: measured within-item cost std 1.4 at p = 0 vs 51 / 72
at p = 0.05 / 0.15 (62 items, 2026-11-30). This residual is part of the simulator's real spread.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

H3_SALT = 0xCA11B
SEG = 25


def load_items(sources: list[tuple[Path, int]], n_pairs: int):
    """sources: (kick-check dir, pair offset); n_pairs pairs from each."""
    from cvar.eval.closed_loop import load_pairs

    items = []
    for kick_dir, offset in sources:
        items += _items_from(kick_dir, offset, n_pairs, load_pairs)
    return items


def _items_from(kick_dir: Path, offset: int, n_pairs: int, load_pairs):
    rows = [json.loads(x) for x in (kick_dir / "episodes.jsonl").read_text().splitlines() if x.strip()]
    p0 = {r["pair"]: r for r in rows if r["condition"] == "p0"}
    pairs = load_pairs("ours", n_pairs, "render", offset)
    items = []
    for pr in pairs:
        r = p0.get(pr.idx)
        if r is None or len(r["actions"]) < SEG:
            continue
        acts = np.asarray(r["actions"], np.float32)
        items.append(dict(pair=pr, segment=0, actions=acts[:SEG]))
        if len(acts) >= 2 * SEG:
            items.append(dict(pair=pr, segment=1, actions=acts[SEG:2 * SEG], prefix=acts[:SEG]))
    return items


def make_env(p: float):
    import gymnasium as gym
    import cvar.envs  # noqa: F401
    from cvar.eval.closed_loop import KICK_SIZES

    kw = {}
    if p > 0:
        kw = {"kick_dist_px": KICK_SIZES["medium"][0], "kick_rot_deg": KICK_SIZES["medium"][1]}
    env = gym.make("cvar/PushTStoch-v0", p=p, render_mode="rgb_array", **kw)
    wrap = env
    from cvar.envs.stochastic_pusht import StochasticPushT
    while not isinstance(wrap, StochasticPushT):
        wrap = wrap.env
    return env, wrap


def place(wrap, seed: int, state: np.ndarray, goal_state: np.ndarray):
    wrap.reset(seed=int(seed))
    base = wrap.unwrapped
    base._set_state(np.asarray(state, np.float64))
    base._set_goal_state(np.asarray(goal_state, np.float64))
    return base


def start_state(item, wrap0) -> np.ndarray:
    """Segment 0: the pair's start state; segment 1: after replaying the prefix at p = 0."""
    pr = item["pair"]
    base = place(wrap0, 0, pr.init["state"], pr.goal["state"])
    if item["segment"] == 1:
        for a in item["prefix"]:
            wrap0.step(a)
    return np.asarray(base._get_obs(), np.float64)


@torch.no_grad()
def encode(model, frames: list[np.ndarray], bs: int = 64) -> np.ndarray:
    from cvar.planning.bench_cpu import eval_transform

    tf = eval_transform()
    out = []
    for i in range(0, len(frames), bs):
        x = torch.stack([tf(f) for f in frames[i:i + bs]])[:, None]
        out.append(model.encode({"pixels": x})["emb"][:, -1].float().numpy())
    return np.concatenate(out)


def main(argv=None) -> int:
    from cvar.predictors.train_heads import action_scaler
    from cvar.utils.checkpoint import load_lewm

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--kick-dirs", nargs="+", default=None,
                    help="<dir>:<pair offset> ...; default the two kick checks (offsets 0 and 50)")
    ap.add_argument("--ps", type=float, nargs="+", default=[0.15, 0.05, 0.0])
    ap.add_argument("--rollouts", type=int, default=32)
    ap.add_argument("--pairs", type=int, default=50)
    ap.add_argument("--smoke", action="store_true", help="3 pairs, 4 rollouts")
    a = ap.parse_args(argv)
    if a.smoke:
        a.pairs, a.rollouts = 3, 4
    if "CVL_NCPU" in os.environ:
        torch.set_num_threads(int(os.environ["CVL_NCPU"]))
    R = Path(os.environ["RUNS_DIR"])
    specs = a.kick_dirs or [f"{R}/phase0-gpu-eval-pusht/kickcheck:0", f"{R}/phase0-evict-test/kickcheck:50"]
    sources = [(Path(x.rsplit(":", 1)[0]), int(x.rsplit(":", 1)[1])) for x in specs]
    if a.smoke:
        sources = sources[:1]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    items = load_items(sources, a.pairs)
    print(f"[h3-truth] {len(items)} items from {a.pairs} pairs x {len(sources)} kick checks ({sum(i['segment'] == 1 for i in items)} second segments); "
          f"{a.rollouts} rollouts per item and p; ps {a.ps}", flush=True)
    model = load_lewm("pusht/lewm", "cpu").eval()
    model.interpolate_pos_encoding = True
    mean, scale = action_scaler()

    _, wrap0 = make_env(0.0)
    states = np.stack([start_state(it, wrap0) for it in items])
    # start frames (what the planner sees after placing the state) and goal frames
    frames0 = []
    for it, s in zip(items, states):
        base = place(wrap0, 0, s, it["pair"].goal["state"])
        frames0.append(base.render().copy())
    z0 = encode(model, frames0)
    z_goal = encode(model, [it["pair"].frames[1] for it in items])
    blocks = np.stack([((it["actions"] - mean) / scale).reshape(5, 10) for it in items]).astype(np.float32)
    meta = dict(n_items=len(items), rollouts=a.rollouts, pairs=a.pairs, seg_len=SEG, smoke=a.smoke,
                items=[dict(pair=it["pair"].idx, uid=it["pair"].uid, segment=it["segment"]) for it in items])
    (out / "items.json").write_text(json.dumps(meta))

    for p in a.ps:
        f = out / f"truth-p{p:g}.npz"
        if f.exists():
            print(f"[h3-truth] p={p:g}: {f.name} exists, skipping", flush=True)
            continue
        t0 = time.time()
        _, wrap = make_env(p)
        frames, fired = [], np.zeros((len(items), a.rollouts), np.int32)
        for i, (it, s) in enumerate(zip(items, states)):
            for j in range(a.rollouts):
                seed = int(np.random.SeedSequence([H3_SALT, it["pair"].uid, it["segment"], j]).generate_state(1)[0])
                base = place(wrap, seed, s, it["pair"].goal["state"])
                for act in it["actions"]:
                    wrap.step(act)
                fired[i, j] = wrap.episode_kicks["kicks_fired"]
                frames.append(base.render().copy())
            if i % 10 == 0:
                print(f"[h3-truth] p={p:g}: item {i}/{len(items)} ({time.time() - t0:.0f} s)", flush=True)
        y = encode(model, frames).reshape(len(items), a.rollouts, -1)
        c = ((y - z_goal[:, None]) ** 2).sum(-1)
        tmp = out / f".truth-p{p:g}.tmp.npz"
        np.savez(tmp, z0=z0, z_goal=z_goal, blocks=blocks, y=y, c_true=c, kicks_fired=fired, states=states,
                 item_pair=np.array([it["pair"].idx for it in items]), item_segment=np.array([it["segment"] for it in items]))
        os.replace(tmp, f)
        print(f"[h3-truth] p={p:g}: wrote {f.name} in {time.time() - t0:.0f} s; fired rate "
              f"{fired.sum() / (fired.size * SEG):.4f}; mean cost {c.mean():.2f}, mean within-item std {c.std(1).mean():.3f}",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
