"""H3 scores of trained heads against the simulator ground truth (cvar/calibration/truth.py); CPU.

    python -m cvar.calibration.score --truth $RUNS_DIR/h3-truth --out $RUNS_DIR/h3-score \
        --ckpts "$RUNS_DIR/train-p0.15-s0-es/*/final.pt" "$RUNS_DIR/main-s*/train/*/final.pt" [--S 32 8]

For every final.pt (head kind, training p and seed from its meta) whose truth-p<p>.npz exists, and every S:
predicted latents X (S, D) per item from RiskCostModel.predict_final (the planner's own rollout: context
z0, 5 action blocks, history <= 3, flow n_euler 4; noise seeded per item), and per item i with true
outcomes Y_j (j = 1..R) and costs c = ||. - z_goal||^2:
    ES_i       = (1/(R S)) sum_{j,s} ||X_s - Y_j|| - (1/(2 S^2)) sum_{s,s'} ||X_s - X_s'||    (energy score, lower better)
    cover_i    = (1/R) sum_j 1[q_0.1(c_pred) <= c_true_j <= q_0.9(c_pred)]                  (target 0.8)
    sd_pred_i  = std_s c_pred, sd_true_i = std_j c_true                                     (population std)
Reported: mean ES, mean coverage (both with a 95% bootstrap CI over items), Spearman(sd_pred, sd_true)
across items (with a bootstrap CI), mean sd_pred / mean sd_true, and one reference ES,
"truth-split": half the true outcomes as the "prediction" for the other half, i.e. the ES of a perfect
model at that sample size (a floor to compare against).
The deterministic head has S = 1: its interval is a point (coverage ~0) and its spread is 0 (Spearman
undefined); its ES is the mean distance to the outcomes.
Output: <out>/<run-name>__S<S>.json (summary) and .csv (per item); skips files that exist and are newer
than the checkpoint. Summary rows also go to <out>/summary.csv.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import torch

N_BOOT = 2000


def energy_score(X: np.ndarray, Y: np.ndarray) -> float:
    a = np.linalg.norm(X[:, None] - Y[None], axis=-1).mean()
    b = np.linalg.norm(X[:, None] - X[None], axis=-1).mean() / 2 if len(X) > 1 else 0.0
    return float(a - b)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Rank correlation with average ranks for ties; NaN if either input is constant (det head: sd_pred = 0)."""
    import pandas as pd

    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(pd.Series(x).corr(pd.Series(y), method="spearman"))


def boot(vals_fn, n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        out.append(vals_fn(idx))
    out = np.array(out, float)
    out = out[~np.isnan(out)]
    return (float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))) if len(out) else (float("nan"),) * 2


def summarize(per: dict, z: dict) -> dict:
    n = len(per["es"])
    es, cov, sp, st = (np.asarray(per[k]) for k in ("es", "cover", "sd_pred", "sd_true"))
    return dict(n_items=n, es=float(es.mean()), es_ci=boot(lambda i: es[i].mean(), n),
                coverage=float(cov.mean()), coverage_ci=boot(lambda i: cov[i].mean(), n),
                spearman=spearman(sp, st), spearman_ci=boot(lambda i: spearman(sp[i], st[i]), n),
                sd_pred_mean=float(sp.mean()), sd_true_mean=float(st.mean()),
                spread_ratio=float(sp.mean() / st.mean()) if st.mean() > 0 else float("nan"), **z)


def truth_split_es(Y: np.ndarray) -> float:
    h = len(Y) // 2
    return energy_score(Y[:h], Y[h:])


@torch.no_grad()
def score_one(ckpt: Path, truth: dict, S: int, lewm) -> tuple[dict, dict]:
    from cvar.planning.risk_cost import RiskCostModel
    from cvar.predictors.heads import HeadModel

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    meta = ck.get("meta", {})
    head = meta["head"]
    hm = HeadModel(lewm, head)
    hm.load_state_dict(ck["model"])
    hm.eval()
    rc = RiskCostModel(lewm, hm, S=S, cost="mean", n_euler=4)
    z0, zg, blocks, Y, ct = (truth[k] for k in ("z0", "z_goal", "blocks", "y", "c_true"))
    per = {k: [] for k in ("es", "cover", "sd_pred", "sd_true", "es_truth_split")}
    for i in range(len(z0)):
        rc.begin_solve(int(np.random.SeedSequence([0xE5C0, i]).generate_state(1)[0]))
        X = rc.predict_final(torch.as_tensor(z0[i])[None, None], torch.as_tensor(blocks[i])[None, None])[0, 0].numpy()
        cp = ((X - zg[i]) ** 2).sum(-1)
        lo, hi = np.quantile(cp, 0.1), np.quantile(cp, 0.9)
        per["es"].append(energy_score(X, Y[i]))
        per["cover"].append(float(((ct[i] >= lo) & (ct[i] <= hi)).mean()))
        per["sd_pred"].append(float(cp.std()))
        per["sd_true"].append(float(ct[i].std()))
        per["es_truth_split"].append(truth_split_es(Y[i]))
    info = dict(head=head, p=meta.get("p"), seed=meta.get("seed"), chosen_epoch=meta.get("chosen_epoch"),
                epochs_run=meta.get("epochs_run"), S=rc.S, ckpt=str(ckpt),
                es_truth_split=float(np.mean(per["es_truth_split"])))
    return summarize(per, info), per


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpts", nargs="+", required=True, help="globs of final.pt")
    ap.add_argument("--S", type=int, nargs="+", default=[32, 8])
    ap.add_argument("--every-min", type=float, default=0, help="rescan the globs every N minutes (0: once)")
    ap.add_argument("--hours", type=float, default=0, help="with --every-min: stop after this many hours")
    a = ap.parse_args(argv)
    if a.every_min > 0:
        import time
        t_end = time.time() + a.hours * 3600
        while True:
            once(a)
            if time.time() + a.every_min * 60 > t_end:
                return 0
            time.sleep(a.every_min * 60)
    return once(a)


def once(a) -> int:
    from cvar.utils.checkpoint import load_lewm

    if "CVL_NCPU" in os.environ:
        torch.set_num_threads(int(os.environ["CVL_NCPU"]))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    lewm = load_lewm("pusht/lewm", "cpu").eval()
    ckpts = sorted({Path(f) for g in a.ckpts for f in glob.glob(g)})
    print(f"[h3-score] {len(ckpts)} checkpoints", flush=True)
    rows = []
    for ck in ckpts:
        meta = torch.load(ck, map_location="cpu", weights_only=False).get("meta", {})
        tf = Path(a.truth) / f"truth-p{meta.get('p', -1):g}.npz"
        if not tf.exists():
            print(f"[h3-score] {ck}: no truth for p={meta.get('p')}, skipping", flush=True)
            continue
        truth = dict(np.load(tf))
        run = f"{ck.parent.parent.name}__{ck.parent.name}"
        for S in a.S:
            S_eff = 1 if meta.get("head") == "det" else S
            if meta.get("head") == "det" and S != a.S[0]:
                continue
            js = out / f"{run}__S{S_eff}.json"
            if js.exists() and js.stat().st_mtime > ck.stat().st_mtime:
                rows.append(json.loads(js.read_text()))
                continue
            summ, per = score_one(ck, truth, S, lewm)
            js.write_text(json.dumps(summ, indent=1))
            import pandas as pd
            pd.DataFrame(per).to_csv(out / f"{run}__S{S_eff}.csv", index=False)
            rows.append(summ)
            print(f"[h3-score] {run} S={S_eff}: ES {summ['es']:.3f} {summ['es_ci']} (truth-split {summ['es_truth_split']:.3f}) "
                  f"coverage {summ['coverage']:.3f} {summ['coverage_ci']} Spearman {summ['spearman']:.3f} "
                  f"{summ['spearman_ci']} spread ratio {summ['spread_ratio']:.3f}", flush=True)
    if rows:
        import pandas as pd
        pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
