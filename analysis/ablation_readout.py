"""Paired differences for the read-outs written before the ablation (EXPERIMENTS, 8b9f676 and the addendum). Laptop.

    .venv-analysis/bin/python analysis/ablation_readout.py --out results/ablate-p015

All at p = 0.15, seed 0, pairs 100-199 (A - B over the same 100 pairs; 95% pair bootstrap, main_grid.paired_diff).
The last column is a separate pure-Python bootstrap (random.Random, 10,000 resamples).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import main_grid as mg  # noqa: E402

F, M, D = "flow", "mix", "det"
COMPS = [  # (read-out, A, B)
    ("P2", (F, "mean@n1"), (D, "mean")), ("P2", (F, "cvar0.25@n1"), (F, "mean@n1")),
    ("P2", (F, "mean@n1"), (F, "mean")), ("P2", (F, "cvar0.25@n1"), (F, "cvar0.25")),
    ("P3 flow", (F, "cvar0.25@S32"), (F, "cvar0.25")), ("P3 flow", (F, "cvar0.25@S32"), (F, "mean")),
    ("P3 mix", (M, "cvar0.25@S32"), (M, "cvar0.25")), ("P3 mix", (M, "cvar0.25@S32"), (M, "mean")),
    ("P3 alpha", (F, "cvar0.5"), (F, "mean")), ("P3 alpha", (F, "cvar0.5"), (F, "cvar0.25")),
]


def indep(df, a, b, B=10_000):
    """Success difference and its CI with none of main_grid's code."""
    def cell(x):
        d = df[(df["head"] == x[0]) & (df.score == x[1])]
        return {u: float(s) for u, s in zip(d.pair_uid, d.success)}
    ca, cb = cell(a), cell(b)
    u = sorted(set(ca) & set(cb))
    d = [ca[k] - cb[k] for k in u]
    rng = random.Random(7)
    v = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(B))
    return sum(d) / len(d), v[int(.025 * B)], v[int(.975 * B)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="runs/main-s0/grid")
    ap.add_argument("--ablate", default="runs/ablate-p015/grid")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    df = pd.concat([mg.load([a.grid], [0]), mg.load([a.ablate], [0])], ignore_index=True)
    df = df[df.p == 0.15]
    cells = mg.cell_stats(df)
    rows, bad = [], 0
    for tag, x, y in COMPS:
        d = mg.paired_diff(df, x, y, 0.15)
        pt, lo, hi = indep(df, x, y)
        bad += abs(pt - d["d_success"]) > 1e-9 or abs(lo - d["d_success_lo"]) > .011 or abs(hi - d["d_success_hi"]) > .011
        rows.append(dict(readout=tag, A=d["A"], B=d["B"], n_pairs=d["n_pairs"],
                         sA=float(cells[(cells["head"] == x[0]) & (cells.score == x[1])].success.iloc[0]),
                         sB=float(cells[(cells["head"] == y[0]) & (cells.score == y[1])].success.iloc[0]),
                         **{k: d[k] for k in ("d_success", "d_success_lo", "d_success_hi", "d_worst10", "d_worst10_lo", "d_worst10_hi",
                                              "d_cost", "d_cost_lo", "d_cost_hi")}, indep_lo=lo, indep_hi=hi))
    r = pd.DataFrame(rows)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / "readout_diffs.csv", index=False, float_format="%.6g")
    lines = ["| read-out | A | B | success A / B (%) | Δ success [CI] | Δ worst-10% cost [CI] (minus is better) |", "|---|---|---|---|---|---|"]
    for _, x in r.iterrows():
        lines.append(f"| {x.readout} | {x.A} | {x.B} | {100*x.sA:.0f} / {100*x.sB:.0f} | {x.d_success:+.2f} [{x.d_success_lo:+.2f}, {x.d_success_hi:+.2f}] | "
                     f"{x.d_worst10:+.0f} [{x.d_worst10_lo:+.0f}, {x.d_worst10_hi:+.0f}] |")
    (out / "readout_diffs.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("CI half-widths (success):", [round((x.d_success_hi - x.d_success_lo) / 2, 3) for _, x in r.iterrows()])
    print("INDEP_CHECK:", "PASS" if not bad else f"FAIL {bad}")
    return int(bool(bad))


if __name__ == "__main__":
    raise SystemExit(main())
