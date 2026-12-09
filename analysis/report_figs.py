"""Title-less PDF figures for the final report (laptop). Captions: report/figs/CAPTIONS.md.

    .venv-analysis/bin/python analysis/report_figs.py --out report/figs

Same data and code paths as the result files they come from; only the figure titles are dropped (they move into
the captions). Panel letters replace panel titles.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import main_grid as mg  # noqa: E402
import final_p015 as fp  # noqa: E402
from h3_euler import NS, TOY  # noqa: E402

COL, MK = {"mix": "#2a78d6", "flow": "#eb6834"}, {"mix": "s", "flow": "^"}


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def final_forests(out):
    d = pd.read_csv("results/final-p015/diffs.csv")
    d = d[d.scope.str.startswith("all pairs")].drop_duplicates(["A", "B"])
    save(mg.fig_forest(d, "d_success", "change in success, A − B (> 0: A better)"), out, "final_forest_success")
    save(mg.fig_forest(d, "d_worst10", "change in worst-10% final cost, A − B (< 0: A better)"), out, "final_forest_worst10")


def euler(out):
    r = pd.read_csv("results/h3/euler/euler_steps.csv")
    col = {0.0: "#7a3d00", 0.05: "#c2600a", 0.15: "#f0a04b"}
    run = {0.0: "train__flow-p0-s0", 0.05: "train__flow-p0.05-s0", 0.15: "train__flow-p0.15-s0"}
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw=dict(width_ratios=[1.7, 1]))
    for ax, lab in zip(axs, "ab"):
        ax.axhline(1, color="#444444", ls="--", lw=1.2)
        ax.set_xscale("log", base=2); ax.set_xticks(NS); ax.set_xticklabels(NS); ax.set_xlabel("Euler steps n")
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
        ax.text(0.01, 1.02, f"({lab})", transform=ax.transAxes, fontsize=10, fontweight="bold")
    for p in (0.05, 0.15):
        x = r[(r.p == p) & (r.run == run[p])]
        axs[0].errorbar(x.n * (0.97 if p == 0.05 else 1.03), x.spread, yerr=[x.spread - x.spread_lo, x.spread_hi - x.spread], color=col[p],
                        marker="o", ms=6, lw=2, elinewidth=1, capsize=2, label=f"flow, p = {p:g}")
    axs[0].plot(list(TOY), list(TOY.values()), color="#777777", marker="s", ms=6, lw=1.5, ls=":", label="1-D toy (exact field)")
    axs[0].set_ylabel("predicted spread / true spread"); axs[0].set_ylim(-0.03, 1.15); axs[0].legend(frameon=False, loc="lower right")
    x = r[(r.p == 0) & (r.run == run[0.0])]
    axs[1].errorbar(x.n, x.spread, yerr=[x.spread - x.spread_lo, x.spread_hi - x.spread], color=col[0.0], marker="o", ms=6, lw=2, elinewidth=1, capsize=2,
                    label="flow, p = 0")
    axs[1].set_ylim(bottom=0); axs[1].legend(frameon=False, loc="lower right")
    fig.tight_layout(); save(fig, out, "spread_vs_euler")


def h3(out):
    t = pd.read_csv("results/h3/seed1/h3_by_seed.csv"); t = t[t["head"] != "det"]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, lab, (p, c, ylab, ref) in zip(axs, "abc", ((0.15, "spread", "spread ratio (p = 0.15)", 1.0), (0.15, "coverage", "coverage (p = 0.15)", 0.753),
                                                      (0.0, "spread", "spread ratio (p = 0)", 1.0))):
        for i, h in enumerate(("mix", "flow")):
            for s in (0, 1):
                x = t[(t.p == p) & (t["head"] == h) & (t.seed == s)].iloc[0]
                lo, hi = ("spread_lo", "spread_hi") if c == "spread" else ("cov_lo", "cov_hi")
                ax.errorbar(i + (s - 0.5) * 0.25, x[c], yerr=[[x[c] - x[lo]], [x[hi] - x[c]]], color=COL[h], marker=MK[h], ms=8, mfc=COL[h] if s == 0 else "white",
                            capsize=3, lw=1.5, label=f"seed {s}" if i == 0 else None)
        ax.axhline(ref, color="#444444", ls="--", lw=1.2)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["mix", "flow"]); ax.set_xlim(-0.6, 1.6); ax.set_ylim(bottom=0); ax.set_ylabel(ylab, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e4e3df", lw=0.8); ax.set_axisbelow(True)
        ax.text(0.01, 1.02, f"({lab})", transform=ax.transAxes, fontsize=10, fontweight="bold")
    axs[0].legend(frameon=False, fontsize=8, loc="lower left"); axs[1].set_ylim(0, 0.9)
    fig.tight_layout(); save(fig, out, "h3_spread_coverage")


def kappa(out):
    df = pd.concat([mg.load(["runs/main-s0/grid"], [0]), mg.load(["runs/spread-kappa/grid"], [0])], ignore_index=True)
    c = mg.cell_stats(df[df.p == 0.15])
    keep = [("det", "mean")] + [(h, s) for h, k in (("mix", "1.15"), ("flow", "1.3")) for s in ("mean", f"mean@k{k}", "cvar0.25", f"cvar0.25@k{k}")]
    f = mg.fig_cells_at_p(c, 0.15, keep)
    f.suptitle(""); f.tight_layout(); save(f, out, "kappa_cells")


def pooled(out):
    df = pd.concat([mg.load(["runs/main-s0/grid"], [0]), mg.load(["runs/main-s1/grid"], [1])], ignore_index=True)
    ref = mg.load(["runs/main-ref-pretrained-pusht/reference"], [0, 1])
    df, ref = df[df.p.isin([0.0, 0.15])], ref[ref.p.isin([0.0, 0.15])].assign(head="ref")
    c = mg.cell_stats(pd.concat([df, ref], ignore_index=True))
    save(mg.fig_vs_p(c, "success", c[c["head"] == "ref"], ylabel="success rate", title=None), out, "success_vs_p_pooled")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); o = Path(ap.parse_args().out); o.mkdir(parents=True, exist_ok=True)
    final_forests(o); fp.fig_final(str(o / "final_p015_cells")); (o / "final_p015_cells.png").unlink(missing_ok=True)
    euler(o); h3(o); kappa(o); pooled(o)
    print(sorted(x.name for x in o.iterdir()))
