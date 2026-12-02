"""Seed-0 tables for the slides: every (head, score) cell at every p, plus the paired differences Rohan
asked for on 2026-12-01 (laptop analysis; no job imports this).

    .venv-analysis/bin/python analysis/seed0_tables.py runs/main-s0/grid --ref runs/main-ref-pretrained-pusht/reference \
        --out results/main-s0/tables

1. Full success table: head x score x p (success with 95% pair-bootstrap CI, worst-10% cost, realized
   full-kick rate), the seed-0 reference row alongside.
2. Each stochastic head's best score minus det at each p. "Best" = highest point success at that p,
   chosen AFTER seeing the results (a post-hoc pick: the CI is not corrected for the 3-way choice, so it
   is optimistic; read it as "the best this head did", not as a test).
3. CVaR_0.25 minus mean within each head at p = 0.15.
All differences: main_grid.paired_diff (pair bootstrap over shared pairs, 10,000 resamples), the same code
checked against aggregate.py by analysis/check_main_grid.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import main_grid as mg  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("grid", nargs="+")
    ap.add_argument("--ref", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=mg.B_DEFAULT)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = mg.load(a.grid, [0])
    parts = [df]
    if a.ref:
        ref = mg.load(a.ref, [0])
        ref = ref.assign(head="ref") if "ref" not in set(ref["head"]) else ref
        parts.append(ref)
    allc = mg.cell_stats(pd.concat(parts, ignore_index=True), n_boot=a.n_boot)
    allc.to_csv(out / "cells_all.csv", index=False)

    lines = ["# Seed 0: every cell (n = 100 pairs, 1 episode each)", "",
             "Success % [95% CI]; worst-10% final cost; realized full-kick rate per step.", "",
             "| head | score | p | success % [CI] | worst-10% [CI] | full-kick rate |", "|---|---|---|---|---|---|"]
    order = {"ref": 0, "det": 1, "mix": 2, "flow": 3}
    allc = allc.sort_values(["p", "head", "score"], key=lambda s: s.map(order) if s.name == "head" else s)
    for _, r in allc.iterrows():
        lines.append(f"| {r['head']} | {r.score} | {r.p:g} | {100 * r.success:.0f} [{100 * r.success_lo:.0f}, {100 * r.success_hi:.0f}] | "
                     f"{r.worst10:.1f} [{r.worst10_lo:.1f}, {r.worst10_hi:.1f}] | {r.full_rate:.3f} |")

    rows = []
    cells = mg.cell_stats(df, n_boot=a.n_boot)
    for p in sorted(df.p.unique()):
        for head in ("mix", "flow"):
            c = cells[(cells["head"] == head) & (cells.p == p)].sort_values("success", ascending=False)
            best = c.iloc[0].score
            ties = list(c[c.success == c.iloc[0].success].score)
            d = mg.paired_diff(df, (head, best), ("det", "mean"), p, a.n_boot)
            rows.append(dict(kind="best score - det", tie=",".join(ties) if len(ties) > 1 else "", **d))
    for head in ("mix", "flow"):
        d = mg.paired_diff(df, (head, "cvar0.25"), (head, "mean"), 0.15, a.n_boot)
        rows.append(dict(kind="cvar - mean", tie="", **d))
    diffs = pd.DataFrame(rows)
    diffs.to_csv(out / "diffs_requested.csv", index=False)

    lines += ["", "# Paired differences (A - B, same 100 pairs; 95% pair-bootstrap CI)", "",
              "Best score = highest point success at that p, picked after seeing the results (post hoc, CI not "
              "corrected for the choice).", "",
              "| kind | p | A | B | Δ success [CI] | Δ worst-10% [CI] | Δ mean cost [CI] |", "|---|---|---|---|---|---|---|"]
    for _, r in diffs.iterrows():
        tie = f" (tie: {r.tie})" if r.tie else ""
        lines.append(f"| {r.kind} | {r.p:g} | {r.A}{tie} | {r.B} | {r.d_success:+.2f} [{r.d_success_lo:+.2f}, {r.d_success_hi:+.2f}] | "
                     f"{r.d_worst10:+.1f} [{r.d_worst10_lo:+.1f}, {r.d_worst10_hi:+.1f}] | "
                     f"{r.d_cost:+.1f} [{r.d_cost_lo:+.1f}, {r.d_cost_hi:+.1f}] |")
    (out / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
