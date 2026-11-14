"""SU estimate for the spec section-7 main grid from measured GPU timings (numpy + pandas; local).

    .venv-analysis/bin/python cvar/eval/su_estimate.py --out results/phase0/su_main_grid.md

Inputs (both measured on an A30 in smoke-eval-pusht):
  results/phase0/gpu_timing.json      get_cost medians at N = 300, 1200, 2400, 4800 candidates
  runs/phase0-gpu-eval-pusht/kickcheck/episodes.jsonl   plan calls per episode, non-planning time

Model of one get_cost call (= one CEM iteration) with N = 300 * P predictor rollouts, where
P = S for the mixture head and S * n_euler for the flow head (each Euler step is one pass of a
velocity net assumed to cost the same as LeWM's predictor, matched parameter count):
    get_cost(P) = a + b * P,   (a, b) = least-squares fit to the four medians
    plan call   = 30 iterations * get_cost(P)
    episode     = c * plan call + e,   c = mean plan calls per episode, e = median non-planning time
    cell hours  = 600 episodes (3 p x 2 seeds x 100) * episode / 3600
Costs mean, mean+std and CVaR need the same S rollouts, so they cost the same per S; the
deterministic head has S = 1 (all three costs reduce to its mean). SU = hours x 1.25 buffer x
(0.5 off-peak | 1 peak), plus per-job overhead (venv 185 s measured + pod start ~1.5 min, ~6 jobs).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ITER, EP_PER_CELL, BUF = 30, 3 * 2 * 100, 1.25
COSTS = ["mean", "mean+std", "CVaR"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing", default="results/phase0/gpu_timing.json")
    ap.add_argument("--episodes", default="runs/phase0-gpu-eval-pusht/kickcheck/episodes.jsonl")
    ap.add_argument("--n-euler", type=int, default=4)
    ap.add_argument("--weeks-left", type=int, default=5, help="weeks B-F (Nov 16 - Dec 20)")
    ap.add_argument("--su-per-week", type=float, default=10.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    t = json.load(open(a.timing))
    N = np.array([r["N"] for r in t["get_cost"]], float)
    m = np.array([r["median_s"] for r in t["get_cost"]])
    b, c0 = np.polyfit(N / 300, m, 1)
    df = pd.read_json(a.episodes, lines=True)
    calls = float(df.plan_calls.mean())
    calls_max = int(df.plan_calls.max())
    e = float((df.episode_time_s - df.plan_times_s.apply(sum)).median())
    P_max_measured = N.max() / 300

    def hours(P: float, c: float) -> float:
        plan = ITER * (c0 + b * P)
        return EP_PER_CELL * (c * plan + e) / 3600

    lines = [f"# SU estimate, spec section 7 main grid (A30 timings)", "",
             f"get_cost(P) = {c0:.4f} + {b:.4f} P s (fit to N = 300..4800, i.e. P = 1..{P_max_measured:.0f}; "
             f"max residual {np.abs(c0 + b * N / 300 - m).max():.4f} s). Plan call = {ITER} x get_cost. "
             f"Plan calls per episode c = {calls:.3f} (kick-check mean; max {calls_max}); non-planning time "
             f"e = {e:.3f} s/episode. 600 episodes per (head, cost) cell. Flow: P = S x {a.n_euler} Euler steps. "
             f"Hours are GPU-h before the {BUF}x buffer.", ""]
    lines += ["| head | cost | S | P = rollouts/candidate | plan call (s) | GPU-h per cell (c = %.2f) | GPU-h if c = 2 |" % calls,
              "|---|---|---|---|---|---|---|"]
    grid = {}
    for S in (4, 8, 16):
        tot = tot2 = 0.0
        for head, P in (("deterministic", 1), ("mixture", S), ("flow", S * a.n_euler)):
            for cost in COSTS:
                h, h2 = hours(P, calls), hours(P, 2)
                tot += h; tot2 += h2
                s_col = "1" if head == "deterministic" else str(S)
                if head != "deterministic" or S == 4:
                    lines.append(f"| {head} | {cost} | {s_col} | {P} | {ITER * (c0 + b * P):.1f} | {h:.2f} | {h2:.2f} |")
        grid[S] = (tot, tot2)
    jobs_h = 6 * (185 + 90) / 3600
    lines += ["", "Deterministic rows are the same for every S (S = 1). mean, mean+std and CVaR cost the same per S.",
              "", "| S (mixture and flow) | grid GPU-h (c measured) | x1.25 + job overhead | SU off-peak | SU peak | GPU-h if c = 2 -> SU off-peak |",
              "|---|---|---|---|---|---|"]
    for S, (h, h2) in grid.items():
        hh, hh2 = (h + jobs_h) * BUF, (h2 + jobs_h) * BUF
        lines.append(f"| {S} | {h:.1f} | {hh:.1f} | {hh * 0.5:.1f} | {hh:.1f} | {h2:.1f} -> {hh2 * 0.5:.1f} |")
    budget = a.weeks_left * a.su_per_week
    lines += ["", f"Budget: {a.su_per_week:g} SU/week x {a.weeks_left} weeks left (B-F) = {budget:g} SU "
              f"(= {budget * 2:g} GPU-h off-peak or {budget:g} at peak), shared with head training, data encoding, "
              f"ablations and TwoRoom.",
              f"Caveats: P > {P_max_measured:.0f} extrapolates the fit beyond the measured range (flow S = 8 and 16); "
              f"the flow head's velocity-net cost per pass is assumed equal to LeWM's predictor; c comes from the "
              f"pretrained head on the kick-check conditions (a weaker head succeeds less, so c -> 2)."]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
