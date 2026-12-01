"""Cross-checks analysis/main_grid.py against the verified report-results pipeline (aggregate.py) and a
plain-loop recomputation. Laptop only.

    .venv-analysis/bin/python analysis/check_main_grid.py [--smoke runs/smoke-job-main-s0/grid]

1. Cells: success and worst-10% point estimates equal aggregate.py's summary.csv exactly; CIs agree
   within Monte-Carlo tolerance (different RNG streams): success 0.015 + 1/n, worst10 5% of the value.
   On the reference row (pooled seeds 0+1 and seed 0) and on a grid log (smoke).
2. Paired differences: main_grid.paired_diff equals aggregate.py's paired p-differences on the
   reference row (each p relabeled as a "score" at a common p, so the same pairs are compared).
3. A plain-python loop recomputation of every paired point estimate on the grid log.
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import main_grid as mg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
AGG = ROOT / ".claude/skills/report-results/scripts/aggregate.py"
REF = ROOT / "runs/main-ref-pretrained-pusht/reference"
fails = []


def ok(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name}{(' — ' + detail) if detail and not cond else ''}")
    if not cond:
        fails.append(name)


def agg_summary(run, seeds, out):
    subprocess.run([sys.executable, str(AGG), str(run), "--seeds", seeds, "--out", str(out)], check=True,
                   stdout=subprocess.DEVNULL)
    s = pd.read_csv(out / "summary.csv")
    s["head"] = s["head"].replace({"lewm-pretrained": "ref"})
    s["p"] = s["p"].astype(float).round(4)
    s["score"] = s.apply(mg.score_label, axis=1)
    return s


def compare_cells(name, mine, agg):
    m = mine.merge(agg, on=["head", "score", "p"], suffixes=("", "_agg"))
    ok(f"{name}: every cell matched ({len(mine)} mine, {len(agg)} aggregate)", len(m) == len(mine) == len(agg))
    for _, r in m.iterrows():
        tag = f"{name} {r['head']} {r.score} p{r.p:g}"
        ok(f"{tag}: n episodes {r.n_episodes} = {r.n}", r.n_episodes == r.n)
        ok(f"{tag}: success {r.success:.4f} = {r.success_rate:.4f}", abs(r.success - r.success_rate) < 1e-9)
        ok(f"{tag}: worst10 {r.worst10:.3f} = {r.worst10_cost:.3f}", abs(r.worst10 - r.worst10_cost) < 1e-6)
        tol = 0.015 + 1 / r.n
        ok(f"{tag}: success CI [{r.success_lo:.3f}, {r.success_hi:.3f}] ~ [{r.success_lo_agg:.3f}, {r.success_hi_agg:.3f}]",
           abs(r.success_lo - r.success_lo_agg) <= tol and abs(r.success_hi - r.success_hi_agg) <= tol)
        tw = 0.05 * max(abs(r.worst10), 1.0)
        ok(f"{tag}: worst10 CI [{r.worst10_lo:.1f}, {r.worst10_hi:.1f}] ~ [{r.worst10_lo_agg:.1f}, {r.worst10_hi_agg:.1f}]",
           abs(r.worst10_lo - r.worst10_lo_agg) <= tw and abs(r.worst10_hi - r.worst10_hi_agg) <= tw)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", default=str(ROOT / "runs/smoke-job-main-s0/grid"))
    a = ap.parse_args(argv)
    tmp = Path(tempfile.mkdtemp(prefix="check-main-grid-"))

    print("1. cells vs aggregate.py")
    for seeds in ("0,1", "0"):
        mine = mg.cell_stats(mg.load([REF], [int(s) for s in seeds.split(",")]))
        compare_cells(f"ref seeds {seeds}", mine, agg_summary(REF, seeds, tmp / f"ref{seeds}"))
    sm = mg.load([a.smoke])
    compare_cells("smoke grid", mg.cell_stats(sm), agg_summary(a.smoke, "0", tmp / "smoke"))

    print("2. paired differences vs aggregate.py's p-differences on the reference row")
    subprocess.run([sys.executable, str(AGG), str(REF), "--seeds", "0,1", "--diff", "p", "--out", str(tmp / "refdiff")],
                   check=True, stdout=subprocess.DEVNULL)
    ad = pd.read_csv(tmp / "refdiff/diffs.csv")
    ref = mg.load([REF], [0, 1])
    ref = ref.assign(score=lambda d: "p" + d.p.map(lambda x: f"{x:g}"), p=0.0)
    for _, r in ad.iterrows():
        A, B = f"p{float(r.A):g}", f"p{float(r.B):g}"
        d = mg.paired_diff(ref, ("ref", A), ("ref", B), 0.0)
        tag = f"ref {A} - {B}"
        for k in ("d_success", "d_cost", "d_worst10"):
            ok(f"{tag}: {k} {d[k]:.4f} = {r[k]:.4f}", abs(d[k] - r[k]) < 1e-6)
        tol = 0.015 + 1 / 100
        ok(f"{tag}: d_success CI [{d['d_success_lo']:.3f}, {d['d_success_hi']:.3f}] ~ [{r.d_success_lo:.3f}, {r.d_success_hi:.3f}]",
           abs(d["d_success_lo"] - r.d_success_lo) <= tol and abs(d["d_success_hi"] - r.d_success_hi) <= tol)
        tw = 0.05 * abs(r.d_worst10) + 5
        ok(f"{tag}: d_worst10 CI [{d['d_worst10_lo']:.1f}, {d['d_worst10_hi']:.1f}] ~ [{r.d_worst10_lo:.1f}, {r.d_worst10_hi:.1f}]",
           abs(d["d_worst10_lo"] - r.d_worst10_lo) <= tw and abs(d["d_worst10_hi"] - r.d_worst10_hi) <= tw)

    print("3. plain-loop recomputation of every paired point estimate on the grid log")
    diffs = mg.all_diffs(sm, n_boot=200)
    ok("some comparisons produced", len(diffs) > 0)
    for _, r in diffs.iterrows():
        (ha, sa), (hb, sb) = r.A.split(" ", 1), r.B.split(" ", 1)
        A, B = {}, {}
        for _, e in sm.iterrows():
            if e.p != r.p:
                continue
            if e["head"] == ha and e.score == sa:
                A.setdefault(e.pair_uid, []).append((e.success, e.final_cost))
            if e["head"] == hb and e.score == sb:
                B.setdefault(e.pair_uid, []).append((e.success, e.final_cost))
        common = sorted(set(A) & set(B))
        ds = sum(np.mean([x[0] for x in A[g]]) - np.mean([x[0] for x in B[g]]) for g in common) / len(common)
        ca = sorted((x[1] for g in common for x in A[g]), reverse=True)
        cb = sorted((x[1] for g in common for x in B[g]), reverse=True)
        k = math.ceil(0.1 * len(ca))
        dw = sum(ca[:k]) / k - sum(cb[:k]) / k
        tag = f"p{r.p:g} {r.A} - {r.B}"
        ok(f"{tag}: d_success {r.d_success:.4f} = {ds:.4f}; d_worst10 {r.d_worst10:.3f} = {dw:.3f}",
           abs(r.d_success - ds) < 1e-9 and abs(r.d_worst10 - dw) < 1e-6 and r.n_pairs == len(common))

    n_ok = "PASS" if not fails else f"FAIL ({len(fails)})"
    print(f"CHECK_MAIN_GRID: {n_ok}")
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
