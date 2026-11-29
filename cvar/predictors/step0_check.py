"""Step-0 test (decision 2026-11-29): before training, the deterministic head IS pretrained LeWM.

    python -m cvar.predictors.step0_check --out results/phase1/step0_check.json [--device cpu]

On zspace_check's held-out windows (upstream's 50 eval episodes, odd-ranked ones; same windows and
split as results/phase0/zspace_check.json), one-step error against the encoder's true z_{t+1}:
    MSE = mean over windows of sum_d (zhat_d - z_d)^2,  zhat = W h + b with W = I, b = 0,
    h = pred_proj(ARPredictor(z_{t-2:t}, action_encoder(a)))[last position]   (HeadModel trunk, eval())
Pass iff (1) |MSE_det - MSE_pretrained| <= 1e-4 x MSE_pretrained, where MSE_pretrained = LeWM's own
`predict` on the same windows, (2) MSE_pretrained matches zspace_check's 1.59 (|diff| < 0.005), and
(3) max |zhat - LeWM predict| <= 1e-4. Exit 1 if not.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

ZSPACE_MSE = 1.59  # results/phase0/zspace_check.json, pretrained_pred_proj (rounded in decisions.md)


def main(argv=None) -> int:
    from cvar.predictors.heads import HeadModel, param_counts
    from cvar.predictors.zspace_check import build_windows
    from cvar.utils.checkpoint import load_lewm

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    if "CVL_NCPU" in os.environ:
        torch.set_num_threads(int(os.environ["CVL_NCPU"]))
    lewm = load_lewm("pusht/lewm", a.device).eval()
    E, A, T, ep, te = build_windows(lewm, a.device)
    det = HeadModel(lewm, "det").to(a.device).eval()
    ref_all, det_all = [], []
    with torch.inference_mode():
        for i in range(0, len(E), 512):
            e_, a_ = E[i:i + 512].to(a.device), A[i:i + 512].to(a.device)
            ref_all.append(lewm.predict(e_, lewm.action_encoder(a_))[:, -1].float().cpu())
            det_all.append(det.head.sample(det.trunk(e_, a_))[:, -1].float().cpu())
    ref = torch.cat(ref_all).numpy().astype(np.float64)
    dh = torch.cat(det_all).numpy().astype(np.float64)
    mse = lambda x: float(((x[te] - T[te]) ** 2).sum(1).mean())  # noqa: E731
    m_ref, m_det = mse(ref), mse(dh)
    maxdiff = float(np.abs(dh - ref).max())
    zs = Path("results/phase0/zspace_check.json")
    zs_mse = json.loads(zs.read_text())["mse_vs_true_next_z"]["pretrained_pred_proj"] if zs.exists() else ZSPACE_MSE
    checks = {"det_equals_pretrained_mse": abs(m_det - m_ref) <= 1e-4 * m_ref,
              "pretrained_matches_zspace_check": abs(m_ref - zs_mse) < 0.005,
              "max_abs_pred_diff_le_1e-4": maxdiff <= 1e-4}
    out = {"n_windows": int(len(T)), "n_test": int(te.sum()), "mse_det_step0": m_det, "mse_pretrained": m_ref,
           "zspace_check_mse": zs_mse, "max_abs_pred_diff": maxdiff, "params": param_counts(det),
           "device": a.device, "checks": checks, "pass": all(checks.values())}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
