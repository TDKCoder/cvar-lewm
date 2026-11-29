"""SU plan to the Dec 10 report (weeks C-E) from measured A30 timings (numpy + pandas; local).

    .venv-analysis/bin/python cvar/eval/su_plan.py --out results/phase0/su_plan.md

Inputs (measured in smoke-eval-pusht, A30):
  results/phase0/gpu_timing.json                        get_cost medians at N = 300..4800; encode and
                                                        4-process env rates
  runs/phase0-gpu-eval-pusht/kickcheck/episodes.jsonl   plan calls per episode per condition,
                                                        non-planning time, kick-check episode times

Planning cost (decision 2026-11-14 "Predictor heads share one trunk"):
    get_cost(P) = a + b P   (least squares on the four medians; N = 300 P candidate rollouts)
    P = trunk passes per candidate: deterministic 1 (S = 1); mixture S (one trunk pass per sample;
        the K linear readouts are free); flow S (1 + f n_euler): the trunk runs once per sample and
        step, each Euler step reruns only the velocity MLP, assumed to cost f = 0.1 of a trunk pass
    plan call = 30 CEM iterations x get_cost(P)
    episode   = c_p x plan call + e    (c_p = mean plan calls per episode at that p, kick check)
Training cost (NOT measured; re-time in the first training job):
    one forward of the trunk on one window ~ b / (300 x 5)  (a get_cost candidate = 5 predictor calls)
    one training window ~ 3 x forward (forward + backward), x (1 + f) for the flow head
    run = windows per condition x epochs x that   (windows ~ env steps; 100 epochs = upstream max_epochs)
SU = (GPU-h + jobs x per-job overhead) x 1.25 buffer x 0.5 (medium, off-peak). Pessimistic column:
c = 2 plan calls in every episode and training 2x the estimate.
Plan (decision 2026-11-29 "Replan to Dec 10"): seed 0 is the core (training seed 0 = eval seed 0, pairs
100-199); the pretrained reference row keeps its 2 eval seeds (the queued job, as smoke-tested).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ITER, BUF, OFFPEAK = 30, 1.25, 0.5
PAIRS, SEEDS = 100, 1               # core: seed 0 only (decision 2026-11-29)
REF_SEEDS = 2                       # reference row: eval seeds 0 and 1 (jobs/queue/ref-pretrained-pusht.sh)
JOB_OVERHEAD_H = (185 + 90) / 3600  # venv cold build (measured) + pod start (~1.5 min, not measured)
STEPS_PER_COND = 494_462            # python -m cvar.data.collect --plan-only (collect-main-grid header)
EPOCHS = 100                        # config/train/lewm.yaml trainer.max_epochs
WEEK_CAP = 10.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing", default="results/phase0/gpu_timing.json")
    ap.add_argument("--episodes", default="runs/phase0-gpu-eval-pusht/kickcheck/episodes.jsonl")
    ap.add_argument("--n-euler", type=int, default=4)
    ap.add_argument("--mlp-frac", type=float, default=0.1, help="velocity-MLP pass / trunk pass")
    ap.add_argument("--S", type=int, default=8, help="main-grid samples per candidate")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    f, ne = a.mlp_frac, a.n_euler

    t = json.load(open(a.timing))
    N = np.array([r["N"] for r in t["get_cost"]], float)
    m = np.array([r["median_s"] for r in t["get_cost"]])
    b, a0 = np.polyfit(N / 300, m, 1)
    df = pd.read_json(a.episodes, lines=True)
    c = {p: float(df[df.condition == cond].plan_calls.mean())
         for p, cond in ((0.0, "p0"), (0.05, "p0.05-medium"), (0.15, "p0.15-medium"))}
    e = float((df.episode_time_s - df.plan_times_s.apply(sum)).median())
    P_meas = N.max() / 300
    env_rate = t["parallel_env"]["aggregate_steps_per_s"]
    enc_rate = t["encode"]["frames_per_s"]
    t_fwd = b / (300 * 5)

    def plan_s(P):
        return ITER * (a0 + b * P)

    def ep_h(P, p, pess=False):
        return ((2 if pess else c[p]) * plan_s(P) + e) / 3600

    def P_of(head, S=a.S, n_euler=ne):
        return {"det": 1, "mix": S, "flow": S * (1 + f * n_euler)}[head]

    def eval_h(head, ps, n_ep_per_p, pess=False, **kw):
        return sum(n_ep_per_p * ep_h(P_of(head, **kw), p, pess) for p in ps)

    def train_h(head, runs, pess=False):
        per = STEPS_PER_COND * EPOCHS * 3 * t_fwd * (1 + f if head == "flow" else 1) / 3600
        return runs * per * (2 if pess else 1)

    def collect_h(conds, pess=False):
        steps = conds * STEPS_PER_COND
        return steps / (1 / (1 / env_rate + 1 / enc_rate) if pess else env_rate) / 3600

    P3 = (0.0, 0.05, 0.15)
    L = ["# SU plan to the Dec 10 report, weeks C-E (A30 timings from smoke-eval-pusht)", ""]
    L += [f"get_cost(P) = {a0:.4f} + {b:.4f} P s (fit to P = 1..{P_meas:.0f}; max residual "
          f"{np.abs(a0 + b * N / 300 - m).max():.4f} s). Plan call = {ITER} x get_cost(P). Plan calls per episode "
          f"(kick check, pretrained LeWM): c = {c[0.0]:.2f} / {c[0.05]:.2f} / {c[0.15]:.2f} at p = 0 / 0.05 / 0.15 "
          f"(medium); non-planning time e = {e:.3f} s per episode.",
          f"P = trunk passes per candidate: deterministic 1; mixture S; flow S x (1 + {f:g} x {ne} Euler steps) = "
          f"{1 + f * ne:.1f} S (the velocity MLP is assumed to cost {f:g} of a trunk pass; re-time once the head exists).",
          f"One (head, cost) run of the main grid = 3 p x {SEEDS} seed (seed 0) x {PAIRS} pairs = {3 * SEEDS * PAIRS} episodes. "
          "GPU-h below are before the 1.25x buffer.", ""]

    # --- per-method table
    L += ["## Main grid per method, GPU-h per (head, cost) run", "",
          "| head | cost | S = 4: P | GPU-h | S = 8: P | GPU-h | S = 16: P | GPU-h | S = 8, c = 2 |", "|---|---|---|---|---|---|---|---|---|"]
    for head, name in (("det", "deterministic"), ("mix", "mixture"), ("flow", "flow")):
        for cost in ("mean", "mean+std", "CVaR_0.25"):
            if head == "det" and cost != "mean":
                L.append(f"| {name} | {cost} | same plans as mean (S = 1): run once, reported in all three columns |"
                         " | | | | | |")
                continue
            cells = []
            for S in (4, 8, 16):
                P = P_of(head, S)
                cells += [f"{P:g}", f"{eval_h(head, P3, SEEDS * PAIRS, S=S):.2f}"]
            L.append(f"| {name} | {cost} | " + " | ".join(cells) + f" | {eval_h(head, P3, SEEDS * PAIRS, True):.2f} |")

    def grid_h(S, pess=False):
        return eval_h("det", P3, SEEDS * PAIRS, pess, S=S) + 3 * (eval_h("mix", P3, SEEDS * PAIRS, pess, S=S)
                                                                  + eval_h("flow", P3, SEEDS * PAIRS, pess, S=S))

    L += ["", "| S | grid GPU-h (7 runs, seed 0) | SU off-peak (x1.25, 2 jobs) | pessimistic (c = 2) SU |", "|---|---|---|---|"]
    for S in (4, 8, 16):
        su = lambda h: (h + 2 * JOB_OVERHEAD_H) * BUF * OFFPEAK
        L.append(f"| {S}{' (main grid)' if S == a.S else ''} | {grid_h(S):.1f} | {su(grid_h(S)):.1f} | {su(grid_h(S, True)):.1f} |")
    L += ["", f"Edge case: at S = 4, CVaR_0.25 is the max of 4 samples (ceil(0.25 x 4) = 1); at S = 8 it is the "
          f"mean of the 2 largest. Hence S = {a.S}. (The S sweep is cut; the rows for S = 4 and 16 are for reference.)", ""]

    # --- items
    kc = df.episode_time_s.sum() / 3600
    def opt_h(pess=False):  # optional: flow, n_euler = 1, p = 0.15, 3 costs x 100 pairs (n = 4 is the main grid's)
        return 3 * eval_h("flow", (0.15,), SEEDS * PAIRS, pess, n_euler=1)

    def train_set(heads, conds, pess=False):
        return sum(train_h(h, conds * SEEDS, pess) for h in heads)

    def ref_h(pess=False):
        return eval_h("det", P3, REF_SEEDS * PAIRS, pess)

    items = [  # week, item, GPU-h fn(pessimistic), jobs. Week C's SU expire Mon Nov 30 00:00 Pacific.
        ("C", "eviction test (pairs 50-99 kick check, killed + resumed)", lambda p: kc * (1 + p), 2),
        ("C", "collect + encode, 3 main-grid conditions", lambda p: collect_h(3, p), 1),
        ("C", f"pretrained-LeWM reference row ({REF_SEEDS * 3 * PAIRS} ep: 3 p x eval seeds 0, 1)", ref_h, 1),
        ("D", "train seed 0, 3 heads at p = 0.15 (3 runs; logs per-step time = the training-time measurement)",
         lambda p: train_set(("det", "mix", "flow"), 1, p), 1),
        ("D", "train seed 0, 3 heads at p = 0, 0.05 (6 runs; re-sized from the first job's timing)",
         lambda p: train_set(("det", "mix", "flow"), 2, p), 2),
        ("D", f"main grid, seed 0 (7 runs x 300 ep, S = {a.S})", lambda p: grid_h(a.S, p), 2),
        ("D", "calibration study H3 (CPU worker: true rollouts + head samples)", lambda p: 0.0, 0),
        ("E", "OPTIONAL if time: flow n_euler = 1 at p = 0.15, 3 costs x 100 ep (n = 4 from the main grid)", opt_h, 1),
    ]
    rows = []
    for wk, name, fn, jobs in items:
        h, hp = fn(False), fn(True)
        su, sup = ((x + jobs * JOB_OVERHEAD_H) * BUF * OFFPEAK for x in (h, hp))
        rows.append((wk, name, h, hp, su, sup, jobs))
    L += ["## Week-by-week (10 SU per week, Mon 00:00-Mon 00:00 Pacific, no carry-over; 12 h max per job)", "",
          "| week | item | GPU-h | GPU-h pessimistic | jobs | SU off-peak | SU pessimistic |", "|---|---|---|---|---|---|---|"]
    for wk, name, h, hp, su, sup, jobs in rows:
        L.append(f"| {wk} | {name} | {h:.2f} | {hp:.2f} | {jobs} | {su:.2f} | {sup:.2f} |")
    L += ["", "| week | dates | SU off-peak | pessimistic | of 10 |", "|---|---|---|---|---|"]
    dates = {"C": "Nov 23-29 (expires Mon Nov 30 00:00)", "D": "Nov 30-Dec 6", "E": "Dec 7-9 (report Thu Dec 10)"}
    for wk in "CDE":
        s = sum(r[4] for r in rows if r[0] == wk)
        sp = sum(r[5] for r in rows if r[0] == wk)
        L.append(f"| {wk} | {dates[wk]} | {s:.1f} | {sp:.1f} | {'over' if sp > WEEK_CAP else 'ok'} |")
    core = [r for r in rows if not r[1].startswith("OPTIONAL")]
    tot, totp = sum(r[4] for r in core), sum(r[5] for r in core)
    L += ["", f"Core plan (weeks C-D, without the optional item): {tot:.1f} SU expected, {totp:.1f} pessimistic.",
          "Cut (decision 2026-11-29): TwoRoom, randomize_physics (drag and mass), beta sweep, S sweep,",
          "the compute-matched control, seed 1, the separate training-timing job. Not planned (neither kept nor",
          "cut; open): alpha in {0.1, 0.5}, Euler n in {2, 8}.",
          f"Per-run training estimate: {train_h('det', 1):.2f} GPU-h (det/mixture), {train_h('flow', 1):.2f} (flow) "
          f"on one condition ({STEPS_PER_COND:,} windows x {EPOCHS} epochs at {3 * t_fwd * 1e6:.0f} us per window): "
          "an extrapolation from inference timings, not a measurement.",
          f"Longest single job: main grid flow runs of one seed = "
          f"{3 * eval_h('flow', P3, PAIRS, True):.1f} GPU-h pessimistic (limit 12 h).",
          f"Caveats: P > {P_meas:.0f} extrapolates the get_cost fit; c comes from the pretrained head (a weaker head "
          "succeeds less often, so c -> 2: the pessimistic column)."]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
