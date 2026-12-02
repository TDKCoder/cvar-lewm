"""H3 by training seed: spread ratio and coverage with 95% item-bootstrap intervals, S = 32, n = 4 (laptop).

    .venv-analysis/bin/python analysis/h3_seeds.py --out results/h3/seed1

Seed 0 = runs/h3-check, seed 1 = runs/h3-check-s1 (both independently checked). Same truth files and items, different
trained weights. Seed 0's p = 0.15 det/mix heads come from train-p0.15-s0-es; the grid's flow head is main-s0.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h3_check import per_item  # noqa: E402
from h3_euler import mean_ci, ratio_ci  # noqa: E402

RUNS = {  # (p, head, seed): run
    (0.15, "det", 0): "train-p0.15-s0-es__det-p0.15-s0", (0.15, "mix", 0): "train-p0.15-s0-es__mix-p0.15-s0",
    (0.15, "flow", 0): "train__flow-p0.15-s0", (0.0, "det", 0): "train__det-p0-s0",
    (0.0, "mix", 0): "train__mix-p0-s0", (0.0, "flow", 0): "train__flow-p0-s0",
    (0.15, "det", 1): "train__det-p0.15-s1", (0.15, "mix", 1): "train__mix-p0.15-s1", (0.15, "flow", 1): "train__flow-p0.15-s1",
    (0.0, "det", 1): "train__det-p0-s1", (0.0, "mix", 1): "train__mix-p0-s1", (0.0, "flow", 1): "train__flow-p0-s1"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    out = Path(ap.parse_args(argv).out)
    rows = []
    for (p, head, seed), run in RUNS.items():
        d = "runs/h3-check" if seed == 0 else "runs/h3-check-s1"
        S = 1 if head == "det" else 32
        r = json.loads((Path(d) / f"{run}__S{S}__same.json").read_text())
        m = per_item(r); rng = np.random.default_rng(0)
        row = dict(p=p, head=head, seed=seed, epochs=f"{r['chosen_epoch']}/{r['epochs_run']}", spread=m.sd_pred.mean() / m.sd_true.mean(),
                   coverage=m.cover.mean(), es=m.es.mean())
        row["spread_lo"], row["spread_hi"] = ratio_ci(m, rng) if S > 1 else (np.nan, np.nan)
        row["cov_lo"], row["cov_hi"] = mean_ci(m.cover, rng)
        rows.append(row)
    t = pd.DataFrame(rows).sort_values(["p", "head", "seed"], ascending=[False, True, True])
    t.to_csv(out / "h3_by_seed.csv", index=False, float_format="%.6g")
    L = ["| p | head | seed | epoch chosen/run | spread ratio [CI] | coverage [CI] (0.753 = perfect) | energy score |", "|---|---|---|---|---|---|---|"]
    for _, x in t.iterrows():
        sp = f"{x.spread:.2f} [{x.spread_lo:.2f}, {x.spread_hi:.2f}]" if x["head"] != "det" else "0 (one point, no spread)"
        L.append(f"| {x.p:g} | {x['head']} | {x.seed} | {x.epochs} | {sp} | {x.coverage:.3f} [{x.cov_lo:.3f}, {x.cov_hi:.3f}] | {x.es:.2f} |")
    (out / "h3_by_seed.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
