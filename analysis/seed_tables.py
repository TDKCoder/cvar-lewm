"""Seed-1 and pooled (seeds 0+1) tables for p0.15 and p0, laid out like seed 0's (analysis/seed0_tables.py). Laptop.

    .venv-analysis/bin/python analysis/seed_tables.py --out results/main-s1/tables

Pooled = both seeds' episodes of a pair together (2 episodes per pair and cell); the 95% interval resamples PAIRS, so
both seeds of a drawn pair come along (same as the reference row). It does not include variation between training
seeds: each seed's heads were trained once. p = 0.05 exists for seed 0 only. All paired numbers: main_grid.paired_diff;
checked here by a separate pure-Python bootstrap (random.Random, 10,000 resamples; point estimates must agree exactly).
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import main_grid as mg  # noqa: E402

S0, S1, REF = "runs/main-s0/grid", "runs/main-s1/grid", "runs/main-ref-pretrained-pusht/reference"
DET = ("det", "mean")
PS = (0.15, 0.0)


def worst(c):
    c = sorted(c)
    k = math.ceil(0.1 * len(c))
    return sum(c[-k:]) / k


def indep(df, a, b, p, B=10_000, seed=11):
    """Success and worst-10% difference with none of main_grid's code: {pair: [(succ, cost), ...]}."""
    def cell(x):
        out = {}
        for r in df[(df["head"] == x[0]) & (df.score == x[1]) & (df.p == p)].itertuples():
            out.setdefault(r.pair_uid, []).append((r.success, r.final_cost))
        return out
    A, Bc = cell(a), cell(b)
    u = sorted(set(A) & set(Bc))
    rng = random.Random(seed)
    def stat(ps):
        sa = sum(sum(s for s, _ in A[k]) / len(A[k]) for k in ps) / len(ps)
        sb = sum(sum(s for s, _ in Bc[k]) / len(Bc[k]) for k in ps) / len(ps)
        return sa - sb, worst([c for k in ps for _, c in A[k]]) - worst([c for k in ps for _, c in Bc[k]])
    pt = stat(u)
    bs = [stat([u[rng.randrange(len(u))] for _ in u]) for _ in range(B)]
    q = lambda i: (sorted(x[i] for x in bs)[int(.025 * B)], sorted(x[i] for x in bs)[int(.975 * B)])
    return pt, q(0), q(1)


def did(df, a, b, p_hi, p_lo=0.0, B=10_000):
    """(a - b at p_hi) - (a - b at p_lo), success, pair bootstrap over pairs present in all four cells."""
    def per(x, p):
        return df[(df["head"] == x[0]) & (df.score == x[1]) & (df.p == p)].groupby("pair_uid").success.mean()
    s = pd.concat([per(a, p_hi), per(b, p_hi), per(a, p_lo), per(b, p_lo)], axis=1, join="inner").to_numpy()
    d = (s[:, 0] - s[:, 1]) - (s[:, 2] - s[:, 3])
    idx = np.random.default_rng(0).integers(0, len(d), (B, len(d)))
    lo, hi = np.quantile(d[idx].mean(1), [0.025, 0.975])
    return d.mean(), lo, hi


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d0, d1 = mg.load([S0], [0]), mg.load([S1], [1])
    ref = mg.load([REF], [0, 1]).assign(head="ref")
    pool = pd.concat([d0, d1], ignore_index=True)
    order = {"ref": 0, "det": 1, "mix": 2, "flow": 3}
    bad, rows = [], []

    def cells_md(df, title):
        c = mg.cell_stats(df)
        c = c.sort_values(["p", "head", "score"], key=lambda s: s.map(order) if s.name == "head" else s)
        L = [f"# {title}", "", "| head | score | p | success % [CI] | worst-10% cost [CI] | full-kick rate |", "|---|---|---|---|---|---|"]
        for _, r in c.iterrows():
            L.append(f"| {r['head']} | {r.score} | {r.p:g} | {100*r.success:.0f} [{100*r.success_lo:.0f}, {100*r.success_hi:.0f}] | "
                     f"{r.worst10:.1f} [{r.worst10_lo:.1f}, {r.worst10_hi:.1f}] | {r.full_rate:.3f} |")
        return c, L

    def add(scope, df, kind, x, y, p, note=""):
        d = mg.paired_diff(df, x, y, p)
        pt, s_ci, w_ci = indep(df, x, y, p)
        tag = f"{scope}:{kind}:{x}-{y}:p{p}"
        if abs(pt[0] - d["d_success"]) > 1e-9 or abs(pt[1] - d["d_worst10"]) > 1e-6:
            bad.append(tag + " point")
        if max(abs(s_ci[0] - d["d_success_lo"]), abs(s_ci[1] - d["d_success_hi"])) > 0.015:
            bad.append(tag + " success CI")
        w = d["d_worst10_hi"] - d["d_worst10_lo"]
        if max(abs(w_ci[0] - d["d_worst10_lo"]), abs(w_ci[1] - d["d_worst10_hi"])) > 0.1 * w:
            bad.append(tag + " worst10 CI")
        rows.append(dict(scope=scope, kind=kind, note=note, **d))

    scopes = [("seed 1", d1, [1]), ("seeds 0+1", pool[pool.p.isin(PS)], [0, 1])]
    L = []
    for scope, df, seeds in scopes:
        r = ref[ref.seed.isin(seeds) & ref.p.isin(PS)]
        c, ll = cells_md(pd.concat([df, r], ignore_index=True), f"{scope}: every cell")
        c.to_csv(out / f"cells_{scope.replace(' ', '').replace('+', '_')}.csv", index=False)
        L += ll + [""]
        cc = mg.cell_stats(df)
        for p in PS:
            for h in ("mix", "flow"):
                z = cc[(cc["head"] == h) & (cc.p == p)].sort_values("success", ascending=False)
                ties = list(z[z.success == z.iloc[0].success].score)
                add(scope, df, "best score - det", (h, z.iloc[0].score), DET, p, note=("tie: " + ",".join(ties)) if len(ties) > 1 else "")
                add(scope, df, "mean - det", (h, "mean"), DET, p)
                add(scope, df, "CVaR - mean", (h, "cvar0.25"), (h, "mean"), p)
        add(scope, df, "PRE-REGISTERED mix mean+std - det", ("mix", "mean+std"), DET, 0.15)
    add("seed 0", d0, "PRE-REGISTERED mix mean+std - det", ("mix", "mean+std"), DET, 0.15)
    D = pd.DataFrame(rows)
    D.to_csv(out / "diffs_seed1_pooled.csv", index=False, float_format="%.6g")
    L += ["# Paired differences (A - B over the same 100 pairs; 95% pair bootstrap)", "",
          "Best score = highest success at that p, picked after seeing the results (optimistic).", "",
          "| seeds | kind | p | A | B | change in success [CI] | change in worst-10% cost [CI] |", "|---|---|---|---|---|---|---|"]
    for _, r in D.iterrows():
        L.append(f"| {r.scope} | {r.kind}{' (' + r.note + ')' if r.note else ''} | {r.p:g} | {r.A} | {r.B} | "
                 f"{r.d_success:+.2f} [{r.d_success_lo:+.2f}, {r.d_success_hi:+.2f}] | {r.d_worst10:+.0f} [{r.d_worst10_lo:+.0f}, {r.d_worst10_hi:+.0f}] |")
    L += ["", "# Difference in differences vs det (success, p0.15 minus p0)", "", "| seeds | head, score | DiD [CI] |", "|---|---|---|"]
    for scope, df in (("seed 0", d0), ("seed 1", d1), ("seeds 0+1", pool)):
        for h in ("mix", "flow"):
            for s in mg.MAIN_SCORES:
                m, lo, hi = did(df, (h, s), DET, 0.15)
                L.append(f"| {scope} | {h} {s} | {m:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
    (out / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print("INDEP_CHECK:", "PASS" if not bad else "FAIL " + "; ".join(bad))
    return int(bool(bad))


if __name__ == "__main__":
    raise SystemExit(main())
