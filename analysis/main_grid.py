"""Main-grid figures and paired differences from per-episode logs (laptop analysis; no job imports this).

    .venv-analysis/bin/python analysis/main_grid.py "runs/main-s0/grid" \
        --ref runs/main-ref-pretrained-pusht/reference --seeds 0 --out results/main-s0/figs

Input: episodes.jsonl files (or dirs holding one) of the grid phase (cvar/eval/closed_loop.py --phase grid)
and of the reference phase (pretrained LeWM, head "lewm-pretrained" -> "ref"). One line per episode with
p, head, cost, alpha, beta, S, n_euler, seed (eval seed), pair_set, pair, success, final_cost.

Cell = (head, score, p); score = mean | mean+std (beta 1; "mean+<b>std" otherwise) | cvar<alpha>, plus
"@n<k>" for a flow cell whose n_euler is not 4 (the ablation). det is evaluated with "mean" only.

Statistics (same definitions as .claude/skills/report-results/scripts/aggregate.py, spec section 5; the
unit is the eval PAIR, because all episodes of a pair share start and goal):
  success  = sum_g s_g / sum_g n_g;  worst10 = mean of the ceil(0.1 n) largest final costs.
  95% CI   = percentile bootstrap over pairs (B = 10,000; all episodes of a drawn pair kept together;
             worst10's k recomputed on each resample's episode count), RNG seeded from crc32(cell key).
  Paired difference A - B over the pairs both cells share: d_g = mean_A,g - mean_B,g (success, final
  cost); CI by bootstrap of mean(d) over pairs; worst10 difference by joint resampling (one index draw
  per resample for both cells).
Outputs in --out: cells.csv, diffs.csv, success_vs_p.png, worst10_vs_p.png, forest_success.png,
forest_worst10.png (+ .pdf of each figure).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

B_DEFAULT = 10_000
KEEP = ["env", "p", "kick", "head", "cost", "alpha", "beta", "S", "n_euler", "kappa", "seed", "train_seed",
        "pair_set", "pair", "success", "final_cost", "phase", "n_steps", "kicks_fired", "kicks_full"]
MAIN_SCORES = ["mean", "mean+std", "cvar0.25"]
# House style (report-results skill): deterministic = gray, mixture = blue, flow = orange, in every figure
# (blue/orange = slots 1-2 of the dataviz reference palette); the pretrained reference row is black, dashed.
HEAD_STYLE = {
    "det": dict(color="#8a8985", marker="o", label="det"),
    "mix": dict(color="#2a78d6", marker="s", label="mix (K-head)"),
    "flow": dict(color="#eb6834", marker="^", label="flow"),
}
REF_STYLE = dict(color="#0b0b0b", ls="--", marker="D", ms=5, lw=1.3, label="pretrained LeWM (ref)")
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


# ---------------------------------------------------------------------------------------------- load
def _files(patterns) -> list[Path]:
    out = []
    for pat in patterns:
        for f in sorted(glob.glob(str(pat))):
            f = Path(f)
            if f.is_dir():
                f = f / "episodes.jsonl"
            if f.exists():
                out.append(f)
    return out


def score_label(r) -> str:
    c = r["cost"]
    if c == "mean":
        s = "mean"
    elif c == "mean+std":
        b = 1.0 if pd.isna(r["beta"]) else float(r["beta"])
        s = "mean+std" if b == 1.0 else f"mean+{b:g}std"
    elif c == "cvar":
        s = f"cvar{float(r['alpha']):g}"
    else:
        s = str(c)
    if r["head"] == "flow" and not pd.isna(r["n_euler"]) and int(r["n_euler"]) != 4:
        s += f"@n{int(r['n_euler'])}"
    if r["head"] != "det" and "S" in r and not pd.isna(r["S"]) and int(r["S"]) != 8:
        s += f"@S{int(r['S'])}"
    if "kappa" in r and not pd.isna(r["kappa"]) and float(r["kappa"]) != 1.0:
        s += f"@k{float(r['kappa']):g}"
    return s


def load(patterns, seeds=None) -> pd.DataFrame:
    """One row per episode, with head ('ref' for the pretrained model), score, pair_uid."""
    files = _files(patterns)
    if not files:
        raise FileNotFoundError(f"no episodes.jsonl under {patterns}")
    rows = []
    for f in files:
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                rows.append({k: r.get(k) for k in KEEP} | {"src": str(f)})
    df = pd.DataFrame(rows)
    df["head"] = df["head"].replace({"lewm-pretrained": "ref"})
    df["p"] = df["p"].astype(float).round(4)
    df["score"] = df.apply(score_label, axis=1)
    df["pair_uid"] = df["pair_set"].astype(str) + ":" + df["pair"].astype(int).astype(str)
    df["success"] = df["success"].astype(bool).astype(float)
    df["final_cost"] = df["final_cost"].astype(float)
    for k in ("n_steps", "kicks_fired", "kicks_full"):
        df[k] = pd.to_numeric(df[k], errors="coerce").fillna(0.0)
    if seeds is not None:
        df = df[df["seed"].isin(list(seeds))]
    key = ["head", "score", "p", "seed", "pair_uid"]
    dup = df.duplicated(key, keep=False)
    if dup.any():
        raise ValueError(f"{int(dup.sum())} episodes share a (head, score, p, seed, pair) key, e.g.\n"
                         f"{df.loc[dup, key + ['src']].head()}")
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------------------- bootstrap
def _rng(key: str, seed: int = 0) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(key.encode())])


def _per_pair_kicks(d: pd.DataFrame, pairs) -> tuple[np.ndarray, np.ndarray]:
    """(G,) total full-size kicks and env steps per pair."""
    g = d.groupby("pair_uid")[["kicks_full", "n_steps"]].sum()
    return g.loc[pairs, "kicks_full"].to_numpy(float), g.loc[pairs, "n_steps"].to_numpy(float)


def _per_pair(d: pd.DataFrame, pairs) -> tuple[np.ndarray, np.ndarray]:
    """(G, m) success and cost matrices, one row per pair in `pairs` (m = episodes per pair)."""
    g = d.groupby("pair_uid")
    m = g.size()
    if m.nunique() != 1:
        raise ValueError(f"unequal episodes per pair in a cell: {m.value_counts().to_dict()}")
    m = int(m.iloc[0])
    d = d.sort_values(["pair_uid", "seed"])
    s = np.stack([d.loc[d.pair_uid == u, "success"].to_numpy() for u in pairs])
    c = np.stack([d.loc[d.pair_uid == u, "final_cost"].to_numpy() for u in pairs])
    assert s.shape == (len(pairs), m)
    return s, c


def worst10(costs: np.ndarray, tail: float = 0.1) -> np.ndarray:
    """costs (..., n) -> mean of the ceil(tail * n) largest along the last axis."""
    n = costs.shape[-1]
    k = math.ceil(tail * n)
    return np.sort(costs, axis=-1)[..., n - k:].mean(-1)


def _ci(x: np.ndarray) -> tuple[float, float]:
    return float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))


def cell_stats(df: pd.DataFrame, n_boot: int = B_DEFAULT, seed: int = 0) -> pd.DataFrame:
    out = []
    for (head, score, p), d in df.groupby(["head", "score", "p"], sort=True):
        pairs = sorted(d.pair_uid.unique())
        s, c = _per_pair(d, pairs)
        G, m = s.shape
        idx = _rng(f"cell|{head}|{score}|{p:g}", seed).integers(0, G, (n_boot, G))
        sr_b = s[idx].reshape(n_boot, -1).mean(1)
        w_b = worst10(c[idx].reshape(n_boot, -1))
        kf, ns = _per_pair_kicks(d, pairs)
        fr = kf.sum() / ns.sum() if ns.sum() > 0 else 0.0
        fr_b = kf[idx].sum(1) / np.maximum(ns[idx].sum(1), 1)
        out.append(dict(head=head, score=score, p=p, n_pairs=G, n_episodes=G * m,
                        seeds=",".join(str(x) for x in sorted(d.seed.unique())),
                        success=s.mean(), success_lo=_ci(sr_b)[0], success_hi=_ci(sr_b)[1],
                        worst10=float(worst10(c.reshape(-1))), worst10_lo=_ci(w_b)[0], worst10_hi=_ci(w_b)[1],
                        mean_cost=c.mean(), full_rate=fr, full_rate_lo=_ci(fr_b)[0], full_rate_hi=_ci(fr_b)[1]))
    return pd.DataFrame(out)


def paired_diff(df: pd.DataFrame, a: tuple, b: tuple, p: float, n_boot: int = B_DEFAULT, seed: int = 0) -> dict | None:
    """a, b = (head, score). A - B at p over shared pairs; None if either cell is missing."""
    da = df[(df["head"] == a[0]) & (df.score == a[1]) & (df.p == p)]
    db = df[(df["head"] == b[0]) & (df.score == b[1]) & (df.p == p)]
    if da.empty or db.empty:
        return None
    common = sorted(set(da.pair_uid) & set(db.pair_uid))
    sa, ca = _per_pair(da[da.pair_uid.isin(common)], common)
    sb, cb = _per_pair(db[db.pair_uid.isin(common)], common)
    G = len(common)
    ds, dc = sa.mean(1) - sb.mean(1), ca.mean(1) - cb.mean(1)
    idx = _rng(f"diff|{a}|{b}|{p:g}", seed).integers(0, G, (n_boot, G))
    dw_b = worst10(ca[idx].reshape(n_boot, -1)) - worst10(cb[idx].reshape(n_boot, -1))
    return dict(p=p, A=f"{a[0]} {a[1]}", B=f"{b[0]} {b[1]}", n_pairs=G,
                d_success=float(ds.mean()), d_success_lo=_ci(ds[idx].mean(1))[0], d_success_hi=_ci(ds[idx].mean(1))[1],
                d_cost=float(dc.mean()), d_cost_lo=_ci(dc[idx].mean(1))[0], d_cost_hi=_ci(dc[idx].mean(1))[1],
                d_worst10=float(worst10(ca.reshape(-1)) - worst10(cb.reshape(-1))),
                d_worst10_lo=_ci(dw_b)[0], d_worst10_hi=_ci(dw_b)[1])


def kick_check(cells: pd.DataFrame) -> pd.DataFrame:
    """Per p: realized full-size kick rate of every grid cell; do all cells' 95% CIs share a point?
    (spec section 5: heads are compared only where their kick exposure CIs overlap)."""
    rows = []
    for p, d in cells[cells["head"] != "ref"].groupby("p"):
        rows.append(dict(p=p, n_cells=len(d), full_rate_min=d.full_rate.min(), full_rate_max=d.full_rate.max(),
                         all_cis_overlap=bool(d.full_rate_lo.max() <= d.full_rate_hi.min()),
                         lowest=f"{d.loc[d.full_rate.idxmin(), 'head']} {d.loc[d.full_rate.idxmin(), 'score']}",
                         highest=f"{d.loc[d.full_rate.idxmax(), 'head']} {d.loc[d.full_rate.idxmax(), 'score']}"))
    return pd.DataFrame(rows)


def default_comparisons(df: pd.DataFrame) -> list[tuple[tuple, tuple]]:
    """Main grid: CVaR - mean within each stochastic head; each stochastic head (main scores) - det mean.
    Ablation cells (n_euler != 4, other alphas) are left to ablation_comparisons."""
    cells = set(zip(df["head"], df.score))
    comps = []
    for h in ("mix", "flow"):
        for s in sorted(s for hh, s in cells if hh == h and s in MAIN_SCORES and s.startswith("cvar")):
            if (h, "mean") in cells:
                comps.append(((h, s), (h, "mean")))
    for h in ("flow", "mix"):
        for s in sorted((s for hh, s in cells if hh == h and s in MAIN_SCORES), key=_score_order):
            if ("det", "mean") in cells:
                comps.append(((h, s), ("det", "mean")))
    return comps


def ablation_comparisons(df: pd.DataFrame) -> list[tuple[tuple, tuple]]:
    """Ablation (ablate-p015 + main-s0 cells): Euler steps 1 vs 4, CVaR at n = 1, CVaR alpha sweep, and
    CVaR_0.25 with S = 32 samples vs the S = 8 grid cells (flow and mix)."""
    cells = set(zip(df["head"], df.score))
    cand = [(("flow", "mean@n1"), ("flow", "mean")), (("flow", "cvar0.25@n1"), ("flow", "cvar0.25")),
            (("flow", "cvar0.25@n1"), ("flow", "mean@n1"))]
    cand += [(("flow", s), ("flow", "mean")) for s in sorted(s for h, s in cells if h == "flow" and s.startswith("cvar") and "@" not in s)]
    for h in ("flow", "mix"):
        cand += [((h, "cvar0.25@S32"), (h, "mean")), ((h, "cvar0.25@S32"), (h, "cvar0.25"))]
    return [(a, b) for a, b in cand if a in cells and b in cells]


def comparison_group(a: str, b: str) -> str:
    ha, hb = a.split()[0], b.split()[0]
    if hb == "ref":
        return "vs pretrained"
    if hb == "det" and ha != "det":
        return "vs det"
    return "within head"


def _score_order(s: str):
    return (MAIN_SCORES.index(s) if s in MAIN_SCORES else 99, s)


def all_diffs(df, comps=None, n_boot=B_DEFAULT) -> pd.DataFrame:
    comps = comps if comps is not None else default_comparisons(df)
    rows = [paired_diff(df, a, b, p, n_boot) for p in sorted(df.p.unique()) for a, b in comps]
    return pd.DataFrame([r for r in rows if r is not None])


# --------------------------------------------------------------------------------------------- plots
def _style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)


def _p_ticklabels(cells: pd.DataFrame, ps) -> list[str]:
    g = cells[cells["head"] != "ref"]
    out = []
    for p in ps:
        d = g[g.p == p]
        out.append(f"{p:g}\nfull {d.full_rate.min():.3f}-{d.full_rate.max():.3f}" if len(d) and p > 0 else f"{p:g}")
    return out


def fig_vs_p(cells: pd.DataFrame, metric: str, ref: pd.DataFrame | None = None, scores=None, ylabel=None, title=None):
    """One panel per score; lines per head (det = its only score, mean, in every panel); ref overlaid."""
    import matplotlib.pyplot as plt

    grid_cells = cells[cells["head"] != "ref"]
    present = sorted(set(grid_cells.loc[grid_cells["head"] != "det", "score"]), key=_score_order)
    if scores is None:
        scores = [s for s in MAIN_SCORES if s in present] or present
    ps = sorted(cells.p.unique())
    fig, axes = plt.subplots(1, len(scores), figsize=(3.6 * len(scores), 3.4), sharey=True, squeeze=False)
    dodge = {"ref": -1.5, "det": -0.5, "mix": 0.5, "flow": 1.5}
    span = (max(ps) - min(ps)) or 1.0
    for ax, sc in zip(axes[0], scores):
        if ref is not None and not ref.empty:
            r = ref.sort_values("p")
            ax.errorbar(r.p + dodge["ref"] * 0.012 * span, r[metric], yerr=[r[metric] - r[f"{metric}_lo"], r[f"{metric}_hi"] - r[metric]],
                        capsize=2, elinewidth=1, **REF_STYLE)
        for h, st in HEAD_STYLE.items():
            d = grid_cells[(grid_cells["head"] == h) & (grid_cells.score == ("mean" if h == "det" else sc))].sort_values("p")
            if d.empty:
                continue
            x = d.p + dodge[h] * 0.012 * span
            lab = st["label"] + (" (mean)" if h == "det" and sc != "mean" else "")
            ax.errorbar(x, d[metric], yerr=[d[metric] - d[f"{metric}_lo"], d[f"{metric}_hi"] - d[metric]],
                        color=st["color"], marker=st["marker"], ms=7, lw=2, capsize=2, elinewidth=1,
                        mec="white", mew=1, label=lab)
        ax.set_title(f"score: {sc}", fontsize=10, color=INK)
        ax.set_xticks(ps)
        ax.set_xticklabels(_p_ticklabels(cells, ps), fontsize=8)
        ax.set_xlabel("p", fontsize=9, color=INK2)
        _style(ax)
    axes[0][0].set_ylabel(ylabel or metric, fontsize=9, color=INK2)
    h, l = axes[0][-1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.text(0.5, 0.075, "p = kick probability; below it the realized full-size kicks per step (range over the grid cells)",
             ha="center", fontsize=8, color=INK2)
    if title:
        npairs = int(grid_cells.n_pairs.median()) if len(grid_cells) else 0
        fig.suptitle(f"{title}\nn = {npairs} pairs per point; 95% CI = pair bootstrap", fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    return fig


def fig_forest(diffs: pd.DataFrame, metric: str, xlabel: str, title=None):
    """Columns = p; one row per comparison (A - B) with its 95% CI; zero line."""
    import matplotlib.pyplot as plt

    ps = sorted(diffs.p.unique())
    comps = list(dict.fromkeys(zip(diffs.A, diffs.B)))
    fig, axes = plt.subplots(1, len(ps), figsize=(3.3 * len(ps) + 1.6, 0.42 * len(comps) + 1.3), sharey=True, squeeze=False)
    groups = [comparison_group(a, b) for a, b in comps]
    for ax, p in zip(axes[0], ps):
        d = diffs[diffs.p == p]
        for i in range(1, len(comps)):
            if groups[i] != groups[i - 1]:
                ax.axhline(i - 0.5, color=GRID, lw=1.2)
        for i, (a, b) in enumerate(comps):
            r = d[(d.A == a) & (d.B == b)]
            if r.empty:
                continue
            r = r.iloc[0]
            st = HEAD_STYLE.get(a.split()[0], dict(color=INK, marker="o"))
            ax.errorbar(r[metric], i, xerr=[[r[metric] - r[f"{metric}_lo"]], [r[f"{metric}_hi"] - r[metric]]],
                        color=st["color"], marker=st["marker"], ms=7, capsize=2, elinewidth=1.5, mec="white", mew=1)
        ax.axvline(0, color=INK2, lw=1)
        ax.set_title(f"p = {p:g}", fontsize=10, color=INK)
        ax.set_xlabel(xlabel, fontsize=8.5, color=INK2)
        _style(ax)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.grid(axis="y", visible=False)
    axes[0][0].set_yticks(range(len(comps)))
    axes[0][0].set_yticklabels([f"{a}  −  {b}" for a, b in comps], fontsize=8.5, color=INK)
    axes[0][0].invert_yaxis()
    if title:
        fig.suptitle(f"{title}\nn = {int(diffs.n_pairs.median())} shared pairs per comparison; 95% CI = pair bootstrap",
                     fontsize=10.5, color=INK)
    fig.tight_layout()
    return fig


def fig_cells_at_p(cells: pd.DataFrame, p: float, rows: list[tuple], title=None):
    """Dot plot of a few cells at one p (e.g. the flow ablation): success and worst-10% side by side."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 0.45 * len(rows) + 1.4), sharey=True)
    for ax, (m, lab) in zip(axes, (("success", "success rate"), ("worst10", "worst-10% final cost"))):
        for i, (h, sc) in enumerate(rows):
            r = cells[(cells["head"] == h) & (cells.score == sc) & (cells.p == p)]
            if r.empty:
                continue
            r = r.iloc[0]
            st = HEAD_STYLE.get(h, dict(color=REF_STYLE["color"], marker="D"))
            ax.errorbar(r[m], i, xerr=[[r[m] - r[f"{m}_lo"]], [r[f"{m}_hi"] - r[m]]], color=st["color"],
                        marker=st["marker"], ms=7, capsize=2, elinewidth=1.5, mec="white", mew=1)
        ax.set_xlabel(lab, fontsize=9, color=INK2)
        _style(ax)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([f"{h} {sc}" for h, sc in rows], fontsize=8.5, color=INK)
    axes[0].invert_yaxis()
    fig.suptitle(title or f"Cells at p = {p:g}", fontsize=11, color=INK)
    fig.tight_layout()
    return fig


def make_ablation(main_patterns, ablate_patterns, ref_patterns=None, seeds=(0,), p=0.15, out=None, n_boot=B_DEFAULT):
    """Ablation at p: cells of ablate-p015 next to main-s0's flow/mix/det cells (and the ref row)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parts = [load(main_patterns, seeds), load(ablate_patterns, seeds)]
    if ref_patterns:
        parts.append(load(ref_patterns, seeds))
    df = pd.concat(parts, ignore_index=True)
    df = df[(df.p == p) & df["head"].isin(["flow", "mix", "det", "ref"])]
    cells = cell_stats(df, n_boot)
    order = ["mean", "mean@n1", "cvar0.1", "cvar0.25", "cvar0.25@S32", "cvar0.25@n1", "cvar0.5", "mean+std"]
    rows = [(h, s) for h in ("flow", "mix") for s in order if ((cells["head"] == h) & (cells.score == s)).any()]
    rows += [(h, "mean") for h in ("det", "ref") if ((cells["head"] == h) & (cells.score == "mean")).any()]
    diffs = all_diffs(df, ablation_comparisons(df), n_boot)
    sfx = f" (p = {p:g}, eval seed{'s' if len(seeds) > 1 else ''} {','.join(map(str, seeds))})"
    figs = {"ablation_cells": fig_cells_at_p(cells, p, rows, title="Ablation" + sfx)}
    if not diffs.empty:
        figs["ablation_forest_success"] = fig_forest(diffs, "d_success", "Δ success, A − B  (> 0: A better)",
                                                     title="Ablation, paired differences, success" + sfx)
        figs["ablation_forest_worst10"] = fig_forest(diffs, "d_worst10", "Δ worst-10% cost, A − B  (< 0: A better)",
                                                     title="Ablation, paired differences, worst-10% cost" + sfx)
    if out:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        cells.to_csv(out / "ablation_cells.csv", index=False, float_format="%.6g")
        diffs.to_csv(out / "ablation_diffs.csv", index=False, float_format="%.6g")
        for k, f in figs.items():
            f.savefig(out / f"{k}.png", dpi=200, bbox_inches="tight", facecolor="white")
            f.savefig(out / f"{k}.pdf", bbox_inches="tight", facecolor="white")
    plt.close("all")
    return dict(cells=cells, diffs=diffs, figs=figs)


def make_all(grid_patterns, ref_patterns=None, seeds=None, out=None, n_boot=B_DEFAULT, show=False):
    """Load, compute cells + diffs, draw the four figures; save under `out` if given. Returns a dict."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = load(grid_patterns, seeds)
    seeds = sorted(g.seed.unique()) if seeds is None else seeds
    df = g
    if ref_patterns:
        r = load(ref_patterns, seeds)
        r = r[r.p.isin(g.p.unique())]
        df = pd.concat([g, r], ignore_index=True)
    cells = cell_stats(df, n_boot)
    comps = default_comparisons(g)
    if ref_patterns:
        comps += [((h, "mean"), ("ref", "mean")) for h in ("det", "mix", "flow") if ((g["head"] == h) & (g.score == "mean")).any()]
    diffs = all_diffs(df, comps, n_boot)
    ref_cells = cells[cells["head"] == "ref"] if ref_patterns else None
    sfx = f" (eval seed{'s' if len(seeds) > 1 else ''} {','.join(map(str, seeds))})"
    figs = {
        "success_vs_p": fig_vs_p(cells, "success", ref_cells, ylabel="success rate", title="Success vs p" + sfx),
        "worst10_vs_p": fig_vs_p(cells, "worst10", ref_cells, ylabel="worst-10% final cost (lower is better)",
                                 title="Worst-10% final cost vs p" + sfx),
    }
    if not diffs.empty:
        figs["forest_success"] = fig_forest(diffs, "d_success", "Δ success, A − B  (> 0: A better)",
                                            title="Paired differences, success" + sfx)
        figs["forest_worst10"] = fig_forest(diffs, "d_worst10", "Δ worst-10% cost, A − B  (< 0: A better)",
                                            title="Paired differences, worst-10% cost" + sfx)
    if out:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        cells.to_csv(out / "cells.csv", index=False, float_format="%.6g")
        diffs.to_csv(out / "diffs.csv", index=False, float_format="%.6g")
        kick_check(cells).to_csv(out / "kick_check.csv", index=False, float_format="%.6g")
        for k, f in figs.items():
            f.savefig(out / f"{k}.png", dpi=200, bbox_inches="tight", facecolor="white")
            f.savefig(out / f"{k}.pdf", bbox_inches="tight", facecolor="white")
    if not show:
        plt.close("all")
    return dict(episodes=df, cells=cells, diffs=diffs, figs=figs, kick=kick_check(cells))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("grid", nargs="+", help="globs of grid run dirs or episodes.jsonl")
    ap.add_argument("--ref", nargs="*", default=None, help="reference-row episodes (pretrained LeWM)")
    ap.add_argument("--seeds", default=None, help="eval seeds, e.g. 0 or 0,1 (default: all in the grid logs)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=B_DEFAULT)
    ap.add_argument("--ablate", nargs="*", default=None,
                    help="ablate-p015 episodes: also write the flow-ablation figures (with the grid's p0.15 cells)")
    a = ap.parse_args(argv)
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else None
    if a.ablate:
        ab = make_ablation(a.grid, a.ablate, a.ref, seeds or (0,), 0.15, a.out, a.n_boot)
        print(ab["cells"].round(4).to_string(index=False))
        print(ab["diffs"].round(4).to_string(index=False))
    res = make_all(a.grid, a.ref, seeds, a.out, a.n_boot)
    pd.set_option("display.width", 200)
    print(res["cells"].round(4).to_string(index=False))
    print(res["diffs"].round(4).to_string(index=False))
    print(res["kick"].round(4).to_string(index=False))
    print(f"wrote {a.out}: cells.csv, diffs.csv, {', '.join(res['figs'])} (.png, .pdf)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
