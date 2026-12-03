"""Read-outs of job A, spread-kappa (EXPERIMENTS: plan fac1fc3 + Amendment 1). Laptop. Written before the results were pulled.

    .venv-analysis/bin/python analysis/kappa_readout.py --out results/spread-kappa

p0.15, seed-0 weights, pairs 100-199, S = 8. A - B over the same 100 pairs, 95% pair bootstrap (main_grid.paired_diff); the same
success and worst-10% differences are recomputed by seed_tables.indep (pure Python; points must be equal).
kappa = 1 cells: main-s0's S = 8 cells. mix kappa 1.15, flow kappa 1.3.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import main_grid as mg  # noqa: E402
from seed_tables import indep  # noqa: E402

K = {"mix": "1.15", "flow": "1.3"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    out = Path(a.out); (out / "figs").mkdir(parents=True, exist_ok=True)
    df = pd.concat([mg.load(["runs/main-s0/grid"], [0]), mg.load(["runs/spread-kappa/grid"], [0])], ignore_index=True)
    df = df[df.p == 0.15]
    comps = []
    for h, k in K.items():
        mk, ck = f"mean@k{k}", f"cvar0.25@k{k}"
        comps += [("CVaR@k vs mean@k", (h, ck), (h, mk)), ("CVaR@k vs CVaR (kappa 1)", (h, ck), (h, "cvar0.25")),
                  ("mean@k vs mean (kappa 1)", (h, mk), (h, "mean")), ("CVaR@k vs mean (kappa 1)", (h, ck), (h, "mean")),
                  ("mean@k vs det", (h, mk), ("det", "mean")), ("CVaR@k vs det", (h, ck), ("det", "mean"))]
    cells = mg.cell_stats(df)
    S = lambda x: cells[(cells["head"] == x[0]) & (cells.score == x[1])].iloc[0]
    rows, bad = [], []
    for tag, x, y in comps:
        d = mg.paired_diff(df, x, y, 0.15)
        pt, s, w = indep(df, x, y, 0.15)
        if abs(pt[0] - d["d_success"]) > 1e-9 or abs(pt[1] - d["d_worst10"]) > 1e-6:
            bad.append(f"{x}-{y} point")
        if max(abs(s[0] - d["d_success_lo"]), abs(s[1] - d["d_success_hi"])) > 0.015:
            bad.append(f"{x}-{y} success CI")
        wd = d["d_worst10_hi"] - d["d_worst10_lo"]
        if max(abs(w[0] - d["d_worst10_lo"]), abs(w[1] - d["d_worst10_hi"])) > 0.1 * wd:
            bad.append(f"{x}-{y} worst10 CI")
        rows.append(dict(comparison=tag, sA=S(x).success, sB=S(y).success, wA=S(x).worst10, wB=S(y).worst10, **d))
    r = pd.DataFrame(rows)
    r.to_csv(out / "readout_diffs.csv", index=False, float_format="%.6g")
    keep = [("det", "mean")] + [(h, s) for h, k in K.items() for s in ("mean", f"mean@k{k}", "cvar0.25", f"cvar0.25@k{k}")]
    L = ["# Cells (p0.15, seed 0, 100 pairs)", "", "| head | score | success % [CI] | worst-10% cost [CI] | full-kick rate [CI] |", "|---|---|---|---|---|"]
    for x in keep:
        c = S(x)
        L.append(f"| {x[0]} | {x[1]} | {100*c.success:.0f} [{100*c.success_lo:.0f}, {100*c.success_hi:.0f}] | {c.worst10:.1f} [{c.worst10_lo:.1f}, {c.worst10_hi:.1f}] | "
                 f"{c.full_rate:.3f} [{c.full_rate_lo:.3f}, {c.full_rate_hi:.3f}] |")
    L += ["", "# Paired differences (A - B)", "", "| comparison | A | B | success A / B | change in success [CI] | change in worst-10% cost [CI] (minus is better) |", "|---|---|---|---|---|---|"]
    for x in r.itertuples():
        L.append(f"| {x.comparison} | {x.A} | {x.B} | {100*x.sA:.0f} / {100*x.sB:.0f} | {x.d_success:+.2f} [{x.d_success_lo:+.2f}, {x.d_success_hi:+.2f}] | "
                 f"{x.d_worst10:+.0f} [{x.d_worst10_lo:+.0f}, {x.d_worst10_hi:+.0f}] |")
    (out / "readout.md").write_text("\n".join(L) + "\n")
    print("\n".join(L)); print("INDEP_CHECK:", "PASS" if not bad else "FAIL " + "; ".join(bad))
    cells[[tuple(x) in set(keep) for x in zip(cells["head"], cells.score)]].to_csv(out / "cells.csv", index=False, float_format="%.6g")
    f = mg.fig_cells_at_p(cells, 0.15, keep, title="Spread-corrected planning (p = 0.15, seed 0, 100 pairs; 95% CI)")
    f.savefig(out / "figs/kappa_cells.png", dpi=200, bbox_inches="tight"); plt.close(f)
    for m, lab, n in (("d_success", "change in success, A − B (> 0: A better)", "kappa_forest_success"), ("d_worst10", "change in worst-10% cost, A − B (< 0: A better)", "kappa_forest_worst10")):
        f = mg.fig_forest(r, m, lab, title="Spread-corrected planning, paired differences"); f.savefig(out / f"figs/{n}.png", dpi=200, bbox_inches="tight"); plt.close(f)
    return int(bool(bad))


if __name__ == "__main__":
    raise SystemExit(main())
