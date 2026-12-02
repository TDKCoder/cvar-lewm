"""Independent re-computation of the H3 scores (cvar/calibration/score.py), run on the CPU worker.

Copied to the cluster store with scripts/sync.sh put and run from the mirror root (no repo sync, so it
works while a GPU chain snapshots the working tree); no job imports it.

    python $STABLEWM_HOME/h3check/h3_check_worker.py --truth runs/h3-truth-100p --out runs/h3-check \
        --ckpts runs/train-p0.15-s0-es/*/final.pt runs/main-s0/train/flow-p0.15-s0/final.pt --S 32 8

What is shared with score.py: the truth files, checkpoint loading, and the planner's own rollout
(RiskCostModel.predict_final; H3 is about *that* predictive distribution). What is re-done here:
  * truth checks: c_true == ||y - z_goal||^2, shapes, finiteness, fired kick rate per p;
  * samples drawn twice: with score.py's per-item seeds (tag "same": per-item results must equal
    score.py's CSV) and with other seeds (tag "alt": Monte-Carlo variability of the summary);
  * energy score with a separate implementation (Gram-matrix distances), both the V-statistic of the
    spec (spread term over all S^2 pairs, diagonal included) and the unbiased U-statistic (S(S-1) pairs);
    the same for the truth-split floor;
  * the raw predicted costs (S per item) and true costs (R per item) are written out, so coverage,
    spreads and Spearman are recomputed on the laptop from these numbers (analysis/h3_check.py).
Output: <out>/<run>__S<S>__<tag>.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import torch


def pdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Euclidean distances via the Gram identity ||a-b||^2 = |a|^2 + |b|^2 - 2 a.b (float64)."""
    A, B = A.astype(np.float64), B.astype(np.float64)
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
    return np.sqrt(np.clip(d2, 0.0, None))


def es_v_u(X: np.ndarray, Y: np.ndarray) -> tuple[float, float]:
    """Energy score of the sample X (S, D) against outcomes Y (R, D), averaged over the outcomes:
    term1 = mean_{s,j} ||X_s - Y_j||; V spread = sum_{s,s'} ||X_s - X_s'|| / (2 S^2); U spread = same / (2 S (S-1))."""
    S = len(X)
    t1 = pdist(X, Y).mean()
    if S == 1:
        return float(t1), float(t1)
    dxx = pdist(X, X)
    np.fill_diagonal(dxx, 0.0)
    tot = dxx.sum()
    return float(t1 - tot / (2 * S * S)), float(t1 - tot / (2 * S * (S - 1)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--S", type=int, nargs="+", default=[32, 8])
    ap.add_argument("--euler-steps", type=int, nargs="+", default=[4],
                    help="flow: Euler steps n (default 4 = H3, outputs unchanged). Noise is drawn before the steps, so every n "
                         "starts from the same eps. Other heads ignore n: only the first value is used for them.")
    ap.add_argument("--kappa", type=float, nargs="+", default=[1.0],
                    help="spread scale after every rollout step (1 = H3; other values get a __k<kappa> file suffix)")
    a = ap.parse_args(argv)
    if "CVL_NCPU" in os.environ:
        torch.set_num_threads(int(os.environ["CVL_NCPU"]))
    from cvar.planning.risk_cost import RiskCostModel
    from cvar.predictors.heads import HeadModel
    from cvar.utils.checkpoint import load_lewm

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lewm = load_lewm("pusht/lewm", "cpu").eval()

    # ---- truth checks
    tchk = {}
    for tf in sorted(Path(a.truth).glob("truth-p*.npz")):
        t = dict(np.load(tf))
        y, zg, ct = t["y"].astype(np.float64), t["z_goal"].astype(np.float64), t["c_true"].astype(np.float64)
        c_re = ((y - zg[:, None, :]) ** 2).sum(-1)
        tchk[tf.name] = dict(
            shapes={k: list(v.shape) for k, v in t.items()},
            finite=bool(all(np.isfinite(v).all() for v in t.values() if v.dtype.kind == "f")),
            c_true_max_abs_err=float(np.abs(c_re - ct).max()), c_true_max_rel_err=float((np.abs(c_re - ct) / np.maximum(ct, 1e-9)).max()),
            fired_rate_per_step=float(t["kicks_fired"].sum() / (t["kicks_fired"].size * 25)),
            rollouts_with_kick=float((t["kicks_fired"] > 0).mean()),
            within_item_cost_std_mean=float(ct.std(1).mean()))
        print(f"[h3-check] {tf.name}: {tchk[tf.name]}", flush=True)
    (out / "truth_checks.json").write_text(json.dumps(tchk, indent=1))

    ckpts = sorted({Path(f) for g in a.ckpts for f in glob.glob(g)})
    for ck in ckpts:
        blob = torch.load(ck, map_location="cpu", weights_only=False)
        meta = blob.get("meta", {})
        head, p = meta["head"], meta.get("p")
        tf = Path(a.truth) / f"truth-p{p:g}.npz"
        if not tf.exists():
            print(f"[h3-check] {ck}: no truth for p={p}", flush=True)
            continue
        t = dict(np.load(tf))
        hm = HeadModel(lewm, head)
        hm.load_state_dict(blob["model"])
        hm.eval()
        run = f"{ck.parent.parent.name}__{ck.parent.name}"
        for S, n, kap in [(S, n, kap) for S in (a.S if head != "det" else a.S[:1]) for n in (a.euler_steps if head == "flow" else a.euler_steps[:1])
                          for kap in (a.kappa if head != "det" else [1.0])]:
            for tag, salt in (("same", 0xE5C0), ("alt", 0xA17C)):
                rc = RiskCostModel(lewm, hm, S=S, cost="mean", n_euler=n, kappa=kap)
                t0 = time.time()
                items = []
                for i in range(len(t["z0"])):
                    rc.begin_solve(int(np.random.SeedSequence([salt, i]).generate_state(1)[0]))
                    X = rc.predict_final(torch.as_tensor(t["z0"][i])[None, None],
                                         torch.as_tensor(t["blocks"][i])[None, None])[0, 0].double().numpy()
                    Y = t["y"][i].astype(np.float64)
                    zg = t["z_goal"][i].astype(np.float64)
                    es_v, es_u = es_v_u(X, Y)
                    h = len(Y) // 2
                    ts_v, ts_u = es_v_u(Y[:h], Y[h:])
                    items.append(dict(i=i, pair=int(t["item_pair"][i]), segment=int(t["item_segment"][i]),
                                      c_pred=((X - zg) ** 2).sum(1).tolist(), c_true=t["c_true"][i].astype(float).tolist(),
                                      es_v=es_v, es_u=es_u, ts_v=ts_v, ts_u=ts_u))
                rec = dict(run=run, ckpt=str(ck), head=head, p=p, S=rc.S, n_euler=n, kappa=kap, tag=tag, salt=salt,
                           chosen_epoch=meta.get("chosen_epoch"), epochs_run=meta.get("epochs_run"),
                           seconds=round(time.time() - t0, 1), items=items)
                nt = ("" if n == 4 else f"__n{n}") + ("" if kap == 1.0 else f"__k{kap:g}")   # n = 4, kappa = 1 keep H3's file name
                (out / f"{run}__S{rc.S}{nt}__{tag}.json").write_text(json.dumps(rec))
                print(f"[h3-check] {run} S={rc.S} n={n} kappa={kap:g} {tag}: mean ES_V {np.mean([x['es_v'] for x in items]):.4f} "
                      f"ES_U {np.mean([x['es_u'] for x in items]):.4f} ({rec['seconds']} s)", flush=True)
    print("[h3-check] done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
