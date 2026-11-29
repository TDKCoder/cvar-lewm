"""Is the pretrained trunk's output h_t already in z-space? (decision 2026-11-14, head init)

    python -m cvar.predictors.zspace_check --out runs/phase1-zspace/zspace_check.json [--device cpu]

LeWM predicts z_{t+1} = pred_proj(ARPredictor(z_{t-2:t}, A(a_{t-2:t})))[-1], with pred_proj an MLP
(Linear-BN-GELU-Linear). Our deterministic head replaces pred_proj with one linear readout W h + b.
On upstream's 50 eval episodes (stored frames, 6,812 rows; frameskip 5, history 3, exactly LeWM's
training windows) this measures, against the encoder's true z_{t+1}:
    pretrained   pred_proj(h)       LeWM's own one-step error
    identity     h                  W = I, b = 0
    linear fit   W* h + b*          least squares h -> pred_proj(h) on even episodes, scored on odd ones
    copy         z_t                no-change baseline
as mean squared error per window (sum over 192 dims), plus the R^2 of each against z_{t+1}.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

HIST, SKIP = 3, 5


def build_windows(model, device: str):
    """Upstream's 50 eval episodes -> LeWM training windows. Returns E (n, 3, 192) history latents,
    A (n, 3, 10) normalized action blocks, T (n, 192) true z_{t+1}, ep (n,) episode ids, and the
    held-out mask (odd-ranked episodes; the linear fit uses the even ones)."""
    from cvar.planning.bench_cpu import eval_transform

    store = Path(os.environ["STABLEWM_HOME"]) / "pusht"
    zc = np.load(store / "expert_columns.npz")
    ev = np.load(store / "expert_eval_states.npz")
    rows = zc["eval_episode_rows"]
    epi, step = zc["episode_idx"][rows], zc["step_idx"][rows]
    act = (zc["action"][rows] - ev["scaler_action_mean"]) / ev["scaler_action_scale"]
    px = zc["eval_pixels"]
    tf = eval_transform()
    Z = []
    with torch.inference_mode():
        for i in range(0, len(px), 256):
            x = torch.stack([tf(f) for f in px[i:i + 256]])[:, None].to(device)
            Z.append(model.encode({"pixels": x})["emb"][:, -1].float().cpu())
    Z = torch.cat(Z).numpy()

    # windows: frames j, j+5, j+10 (history) -> j+15 (target), actions = 5 env actions per frame, flattened
    W_e, W_a, W_t, W_ep = [], [], [], []
    for e in np.unique(epi):
        idx = np.nonzero(epi == e)[0]
        idx = idx[np.argsort(step[idx])]
        assert np.all(np.diff(step[idx]) == 1), f"episode {e} rows not contiguous"
        n = len(idx)
        for j in range(0, n - HIST * SKIP):
            fr = idx[j + SKIP * np.arange(HIST + 1)]
            ablk = np.stack([act[idx[j + SKIP * k: j + SKIP * k + SKIP]].reshape(-1) for k in range(HIST)])
            if not np.isfinite(ablk).all():
                continue
            W_e.append(Z[fr[:HIST]]); W_a.append(ablk); W_t.append(Z[fr[HIST]]); W_ep.append(e)
    E = torch.tensor(np.stack(W_e)); A = torch.tensor(np.stack(W_a), dtype=torch.float32)
    T = np.stack(W_t); ep = np.array(W_ep)
    te = ~np.isin(ep, np.unique(ep)[::2])
    return E, A, T, ep, te


def main(argv=None) -> int:
    from cvar.utils.checkpoint import load_lewm

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    if "CVL_NCPU" in os.environ:
        torch.set_num_threads(int(os.environ["CVL_NCPU"]))
    model = load_lewm("pusht/lewm", a.device).eval()
    E, A, T, ep, _ = build_windows(model, a.device)
    with torch.inference_mode():
        H, P = [], []
        for i in range(0, len(E), 512):
            e_, a_ = E[i:i + 512].to(a.device), A[i:i + 512].to(a.device)
            h = model.predictor(e_, model.action_encoder(a_))[:, -1]
            H.append(h.float().cpu()); P.append(model.pred_proj(h).float().cpu())
    H, P = torch.cat(H).numpy().astype(np.float64), torch.cat(P).numpy().astype(np.float64)

    tr = np.isin(ep, np.unique(ep)[::2]); te = ~tr
    X = np.c_[H[tr], np.ones(tr.sum())]
    Wls, *_ = np.linalg.lstsq(X, P[tr], rcond=None)
    lin = np.c_[H, np.ones(len(H))] @ Wls
    copy = E[:, -1].numpy()

    def mse(x, y):
        return float(((x - y) ** 2).sum(1).mean())

    def r2(x, y):
        return float(1 - ((x - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())

    tgt = T[te]
    out = {"n_windows": int(len(T)), "n_test": int(te.sum()), "episodes": int(len(np.unique(ep))),
           "mse_vs_true_next_z": {"pretrained_pred_proj": mse(P[te], tgt), "identity_h": mse(H[te], tgt),
                                  "linear_fit_to_pred_proj": mse(lin[te], tgt), "copy_z_t": mse(copy[te], tgt)},
           "r2_vs_true_next_z": {"pretrained_pred_proj": r2(P[te], tgt), "identity_h": r2(H[te], tgt),
                                 "linear_fit_to_pred_proj": r2(lin[te], tgt), "copy_z_t": r2(copy[te], tgt)},
           "linear_fit_r2_vs_pred_proj": r2(lin[te], P[te]),
           "h_stats": {"mean_norm": float(np.linalg.norm(H, axis=1).mean()),
                       "z_mean_norm": float(np.linalg.norm(T, axis=1).mean()),
                       "cos_h_vs_pred_proj": float((np.sum(H * P, 1) / np.linalg.norm(H, axis=1)
                                                    / np.linalg.norm(P, axis=1)).mean())}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    np.savez(Path(a.out).with_suffix(".readout.npz"), W=Wls[:-1].T.astype(np.float32), b=Wls[-1].astype(np.float32))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
