"""Data figures for the talk (laptop): slide 5 (validation loss per epoch), slide 9 (H3 coverage and spread ratio by
head, p and training seed), slide 7 (success by score, seeds 0+1 pooled, p0 and p0.15).

    .venv-analysis/bin/python analysis/talk_figs.py --out results/talk-figs
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import main_grid as mg  # noqa: E402

COL = {"det": "#8a8985", "mix": "#2a78d6", "flow": "#eb6834"}
MK = {"det": "o", "mix": "s", "flow": "^"}


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e4e3df", lw=0.8); ax.set_axisbelow(True)


def vals(d):
    seen = {}
    for x in open(d / "metrics.jsonl"):
        r = json.loads(x)
        if "val_loss" in r and "epoch" in r and "chosen_epoch" not in r and r["epoch"] > 0:
            seen[r["epoch"]] = r["val_loss"]
    return sorted(seen.items())


def fig_val(out):
    runs = {(h, p, s): None for h in COL for p in (0.0, 0.05, 0.15) for s in (0, 1)}
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.6))
    for ax, h in zip(axs, ("det", "mix", "flow")):
        for p, ls in ((0.0, ":"), (0.05, "--"), (0.15, "-")):
            for s in (0, 1):
                d = Path(f"runs/main-s{s}/train/{h}-p{p:g}-s{s}")
                if not d.exists() and s == 0 and p == 0.15:
                    d = Path(f"runs/train-p0.15-s0-es/{h}-p0.15-s0")
                if not (d / "metrics.jsonl").exists():
                    continue
                v = vals(d)
                ax.plot([a for a, _ in v], [b / v[0][1] for _, b in v], color=COL[h], ls=ls, lw=1.8, alpha=1 if s == 0 else 0.45,
                        label=f"p = {p:g}, seed {s}")
        ax.set_title(h); ax.set_xlabel("epoch"); clean(ax); ax.legend(frameon=False, fontsize=7)
    axs[0].set_ylabel("validation loss / its epoch-1 value")
    fig.tight_layout(); fig.savefig(out / "val_loss_vs_epoch.png", dpi=200); plt.close(fig)


def fig_h3(out):
    t = pd.read_csv("results/h3/seed1/h3_by_seed.csv")
    t = t[t["head"] != "det"]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, (p, col, ylab, ref) in zip(axs, ((0.15, "spread", "spread ratio, p = 0.15", 1.0), (0.15, "coverage", "coverage, p = 0.15", 0.753),
                                             (0.0, "spread", "spread ratio, p = 0", 1.0))):
        for i, h in enumerate(("mix", "flow")):
            for s in (0, 1):
                r = t[(t.p == p) & (t["head"] == h) & (t.seed == s)].iloc[0]
                lo, hi = ("spread_lo", "spread_hi") if col == "spread" else ("cov_lo", "cov_hi")
                ax.errorbar(i + (s - 0.5) * 0.25, r[col], yerr=[[r[col] - r[lo]], [r[hi] - r[col]]], color=COL[h], marker=MK[h], ms=8, mfc=COL[h] if s == 0 else "white",
                            capsize=3, lw=1.5, label=f"seed {s}" if i == 0 else None)
        ax.axhline(ref, color="#444444", ls="--", lw=1.2)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["mix", "flow"]); ax.set_title(ylab, fontsize=10); ax.set_xlim(-0.6, 1.6); ax.set_ylim(bottom=0); clean(ax)
    axs[0].legend(frameon=False, title="filled = seed 0, open = seed 1", fontsize=8, title_fontsize=8, loc="lower left")
    axs[1].set_ylim(0, 0.9)
    fig.text(0.5, 0.0, "dashed line = perfect model (spread 1; coverage 0.753)", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(out / "h3_spread_coverage.png", dpi=200); plt.close(fig)


def fig_pooled(out, tmp):
    """Pooled seeds 0+1 at p0 and p0.15 only (p0.05 exists for seed 0 only)."""
    df = pd.concat([mg.load(["runs/main-s0/grid"], [0]), mg.load(["runs/main-s1/grid"], [1])], ignore_index=True)
    ref = mg.load(["runs/main-ref-pretrained-pusht/reference"], [0, 1])
    df = df[df.p.isin([0.0, 0.15])]; ref = ref[ref.p.isin([0.0, 0.15])].assign(head="ref")
    c = mg.cell_stats(pd.concat([df, ref], ignore_index=True))
    f = mg.fig_vs_p(c, "success", c[c["head"] == "ref"], ylabel="success rate", title="Success vs p (seeds 0 + 1 pooled, p = 0 and 0.15)")
    f.savefig(out / "success_vs_p_pooled.png", dpi=200, bbox_inches="tight"); plt.close(f)
    d = mg.all_diffs(df, mg.default_comparisons(df))
    for m, lab, name in (("d_success", "change in success, A − B", "forest_success_pooled"), ("d_worst10", "change in worst-10% cost, A − B (< 0: A better)", "forest_worst10_pooled")):
        g = mg.fig_forest(d, m, lab, title="Seeds 0 + 1 pooled, paired differences")
        g.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight"); plt.close(g)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    o = Path(ap.parse_args().out); o.mkdir(parents=True, exist_ok=True)
    fig_val(o); fig_h3(o); fig_pooled(o, None)
    print(sorted(x.name for x in o.iterdir()))
