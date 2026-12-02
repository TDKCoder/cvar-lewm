"""Choose the spread scale kappa per head from the H3 truth at p0.15 (laptop).

    .venv-analysis/bin/python analysis/h3_kappa.py --out results/h3/kappa

Rule (EXPERIMENTS, written before the sweep): per head, the kappa in the planned grid plus the finer grid of Amendment 1 whose spread ratio
(mean sd_pred / mean sd_true over the 62 items) is closest to 1; ties: the smaller. S = 32, n = 4, "same" seeds.
kappa = 1 must equal the stored H3 run exactly (raw predicted costs), else it stops. The table is also recomputed with
separate pure-Python code.
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h3_check import per_item  # noqa: E402
from h3_euler import mean_ci, ratio_ci  # noqa: E402

RUNS = {"mix": "train-p0.15-s0-es__mix-p0.15-s0", "flow": "train__flow-p0.15-s0"}
KS = [1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.4, 1.45, 1.5, 2.0, 2.5, 3.0]


def load(d, run, k):
    return json.loads((Path(d) / f"{run}__S32{'' if k == 1 else f'__k{k:g}'}__same.json").read_text())


def quant(v, f):
    v = sorted(v); x = f * (len(v) - 1); i = int(x)
    return v[i] + (x - i) * (v[min(i + 1, len(v) - 1)] - v[i])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="runs/h3-kappa"); ap.add_argument("--old", default="runs/h3-check")
    ap.add_argument("--out", required=True); a = ap.parse_args()
    for h, run in RUNS.items():
        n, o = load(a.dir, run, 1.0), load(a.old, run, 1.0)
        same = [x["c_pred"] for x in n["items"]] == [x["c_pred"] for x in o["items"]]
        print(f"{h}: kappa = 1 identical to the stored H3 run: {same}")
        if not same:
            return 1
    rows, bad = [], 0
    for h, run in RUNS.items():
        for k in KS:
            r = load(a.dir, run, k)
            assert r.get("kappa", 1.0) == k
            m = per_item(r); rng = np.random.default_rng(0)
            lo, hi = ratio_ci(m, rng); c = mean_ci(m.cover, rng)
            row = dict(head=h, kappa=k, spread=m.sd_pred.mean() / m.sd_true.mean(), spread_lo=lo, spread_hi=hi, coverage=m.cover.mean(),
                       cov_lo=c[0], cov_hi=c[1], es=m.es.mean())
            it = r["items"]
            sp = sum(st.pstdev(x["c_pred"]) for x in it) / sum(st.pstdev(x["c_true"]) for x in it)
            cv = sum(sum(quant(x["c_pred"], .1) <= c_ <= quant(x["c_pred"], .9) for c_ in x["c_true"]) / len(x["c_true"]) for x in it) / len(it)
            bad += abs(sp - row["spread"]) > 1e-6 or abs(cv - row["coverage"]) > 1e-9
            rows.append(row)
    t = pd.DataFrame(rows)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pick = {h: float(min(g.itertuples(), key=lambda x: (abs(x.spread - 1), x.kappa)).kappa) for h, g in t.groupby("head")}
    t["picked"] = [pick[h] == k for h, k in zip(t["head"], t.kappa)]
    t.to_csv(out / "kappa_sweep.csv", index=False, float_format="%.6g")
    L = ["| head | kappa | spread ratio [CI] | coverage [CI] (0.753 = perfect) | energy score | picked |", "|---|---|---|---|---|---|"]
    for x in t.itertuples():
        L.append(f"| {x.head} | {x.kappa:g} | {x.spread:.2f} [{x.spread_lo:.2f}, {x.spread_hi:.2f}] | {x.coverage:.3f} [{x.cov_lo:.3f}, {x.cov_hi:.3f}] | {x.es:.2f} | {'yes' if x.picked else ''} |")
    (out / "kappa_sweep.md").write_text("\n".join(L) + "\n")
    print("\n".join(L)); print("picked:", pick, "INDEP_CHECK:", "PASS" if not bad else f"FAIL {bad}")
    return int(bool(bad))


if __name__ == "__main__":
    raise SystemExit(main())
