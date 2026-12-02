"""Flow at p0.15: 40-epoch (main-s0) minus 20-epoch (train-p0.15-s0-es), paired over the same 62 H3 items (laptop).

    .venv-analysis/bin/python analysis/h3_epochs.py --out results/h3/euler

Reads runs/h3-euler (written by h3_check_worker.py --euler-steps). S = 32, "same" noise seeds (identical for the
two heads) and, as a check on sampling noise, "alt" seeds. The spread ratio is mean_i sd_pred / mean_i sd_true; the
true spread is the same for both heads, so the paired bootstrap resamples items (10,000 draws) for both at once.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h3_check import per_item  # noqa: E402
from h3_euler import NS, load  # noqa: E402

NEW, OLD = "train__flow-p0.15-s0", "train-p0.15-s0-es__flow-p0.15-s0"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/h3-euler")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rows = []
    for tag in ("same", "alt"):
        for n in NS:
            A, B = (per_item(load(Path(a.dir), r, n, tag)) for r in (NEW, OLD))
            assert (A.sd_true.to_numpy() == B.sd_true.to_numpy()).all() and (A.i.to_numpy() == B.i.to_numpy()).all()
            idx = np.random.default_rng(0).integers(0, len(A), (10_000, len(A)))
            st = A.sd_true.to_numpy()
            d_sp, d_es, d_cov = (A.sd_pred - B.sd_pred).to_numpy(), (A.es - B.es).to_numpy(), (A.cover - B.cover).to_numpy()
            q = lambda v: np.quantile(v, [0.025, 0.975])
            r = dict(tag=tag, n=n, spread_40=A.sd_pred.mean() / st.mean(), spread_20=B.sd_pred.mean() / st.mean(),
                     d_spread=d_sp.mean() / st.mean(), es_40=A.es.mean(), es_20=B.es.mean(), d_es=d_es.mean(), d_cov=d_cov.mean())
            r["d_spread_lo"], r["d_spread_hi"] = q(d_sp[idx].mean(1) / st[idx].mean(1))
            r["d_es_lo"], r["d_es_hi"] = q(d_es[idx].mean(1))
            r["d_cov_lo"], r["d_cov_hi"] = q(d_cov[idx].mean(1))
            rows.append(r)
            print(f"{tag} n={n:2d}: spread {r['spread_40']:.3f} - {r['spread_20']:.3f} = {r['d_spread']:+.3f} [{r['d_spread_lo']:+.3f}, {r['d_spread_hi']:+.3f}]"
                  f"   ES {r['es_40']:.2f} - {r['es_20']:.2f} = {r['d_es']:+.3f} [{r['d_es_lo']:+.3f}, {r['d_es_hi']:+.3f}]"
                  f"   coverage {r['d_cov']:+.3f} [{r['d_cov_lo']:+.3f}, {r['d_cov_hi']:+.3f}]")
    if a.out:
        pd.DataFrame(rows).to_csv(Path(a.out) / "epochs_40_vs_20.csv", index=False, float_format="%.6g")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
