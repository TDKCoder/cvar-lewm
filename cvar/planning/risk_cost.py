"""Risk-sensitive cost model for CEM: S sampled futures per candidate, reduced by mean / mean+std / CVaR.

Drop-in for JEPA as CEMSolver's `model`: `get_cost(info_dict, candidates) -> (B, N)`. It mirrors
JEPA.get_cost / JEPA.rollout step for step (goal and start encoded by the frozen LeWM encoder; H
context frames; T - H autoregressive steps + one final prediction, history <= 3), with the predictor
replaced by a HeadModel (cvar/predictors/heads.py) and each candidate rolled out S times:

    c^(s)(a) = || zhat_T^(s)(a) - z_g ||^2            (sum over the 192 dims; last step, as JEPA.criterion)
    mean      = (1/S) sum_s c^(s)
    mean+std  = mean + beta * sqrt((1/S) sum_s (c^(s) - mean)^2)      (population std: 0 at S = 1)
    CVaR_a    = mean of the ceil(a S) largest c^(s)    (Rockafellar-Uryasev, empirical; a = 1 -> mean)

Common random numbers (spec section 4): the noise of one get_cost call (= one CEM iteration) is drawn
once, (S, steps, ...), and shared by all N candidates (and all B envs); it is redrawn at the next call.
`kappa` (default 1 = off) scales the samples' spread after every rollout step. `begin_solve(seed)` seeds the noise; CRNCEMSolver.solve calls it with its per-(pair, plan call) seed, so every
head, cost and p sees the same noise sequence for a pair and plan call. Noise per head: flow eps ~ N(0, I)
(192-d per sample and step), mixture u ~ U[0, 1) (one per sample and step), deterministic none (S = 1).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

COSTS = ("mean", "mean+std", "cvar")
NOISE_SALT = 0x5EED_C0DE


def reduce_costs(c: torch.Tensor, cost: str, alpha: float = 0.25, beta: float = 1.0) -> torch.Tensor:
    """c (..., S) sample costs -> (...) risk score."""
    if cost == "mean":
        return c.mean(-1)
    if cost == "mean+std":
        return c.mean(-1) + beta * c.std(-1, unbiased=False)
    if cost == "cvar":
        k = max(1, math.ceil(alpha * c.shape[-1] - 1e-9))
        return c.topk(k, dim=-1).values.mean(-1)
    raise ValueError(f"cost {cost!r} not in {COSTS}")


class RiskCostModel(nn.Module):
    def __init__(self, lewm: nn.Module, head_model: nn.Module, S: int = 8, cost: str = "mean",
                 alpha: float = 0.25, beta: float = 1.0, n_euler: int = 4, history_size: int = 3,
                 kappa: float = 1.0):
        super().__init__()
        assert cost in COSTS, cost
        self.lewm = lewm.eval().requires_grad_(False)
        self.hm = head_model.eval().requires_grad_(False)
        self.kind = head_model.kind
        self.S = 1 if self.kind == "det" else int(S)
        self.cost, self.alpha, self.beta, self.n_euler, self.HS = cost, alpha, beta, n_euler, history_size
        self.kappa = float(kappa)          # spread scale: 1 = off (that code path is untouched)
        self.gen: torch.Generator | None = None
        self.calls_this_solve = 0

    def begin_solve(self, seed: int) -> None:
        dev = next(self.hm.parameters()).device
        self.gen = torch.Generator(device=dev).manual_seed(int(np.uint64(seed) ^ np.uint64(NOISE_SALT)))
        self.calls_this_solve = 0

    def _noise(self, steps: int, device) -> torch.Tensor | None:
        if self.gen is None:
            self.begin_solve(0)
        if self.kind == "flow":
            return torch.randn(self.S, steps, 192, generator=self.gen, device=device)
        if self.kind == "mix":
            return torch.rand(self.S, steps, generator=self.gen, device=device)
        return None

    @torch.no_grad()
    def predict_final(self, emb0: torch.Tensor, action_candidates: torch.Tensor) -> torch.Tensor:
        """emb0 (B, H, D) context latents, action_candidates (B, N, T, A) -> (B, N, S, D): the S sampled
        latents after the last prediction, exactly as get_cost rolls them out (draws one noise tensor
        from the generator, shared over (b, n))."""
        device = emb0.device
        H = emb0.size(1)
        B, N, T = action_candidates.shape[:3]
        act_0, act_future = torch.split(action_candidates, [H, T - H], dim=2)
        S = self.S
        R = B * N * S                                                       # rollout index = (b, n, s)
        emb = emb0[:, None, None].expand(B, N, S, *emb0.shape[1:]).reshape(R, *emb0.shape[1:]).clone()
        act = act_0[:, :, None].expand(B, N, S, *act_0.shape[2:]).reshape(R, *act_0.shape[2:])
        fut = act_future[:, :, None].expand(B, N, S, *act_future.shape[2:]).reshape(R, *act_future.shape[2:])
        steps = T - H + 1
        noise = self._noise(steps, device)                                  # shared over (b, n): CRN
        self.calls_this_solve += 1
        for t in range(steps):
            h = self.hm.trunk(emb[:, -self.HS:], act[:, -self.HS:])[:, -1]  # (R, D)
            if noise is None:
                nxt = self.hm.head.sample(h)
            else:
                nz = noise[:, t].unsqueeze(0).expand(B * N, *noise[:, t].shape).reshape(R, *noise.shape[2:])
                nxt = self.hm.head.sample(h, nz, n_euler=self.n_euler) if self.kind == "flow" else \
                    self.hm.head.sample(h, nz)
            if self.kappa != 1.0 and S > 1:  # z_s <- zbar + kappa (z_s - zbar), zbar = mean over this candidate's S samples
                z = nxt.reshape(B * N, S, -1)
                zbar = z.mean(1, keepdim=True)
                nxt = (zbar + self.kappa * (z - zbar)).reshape(R, -1)
            emb = torch.cat([emb, nxt[:, None].to(emb.dtype)], 1)
            if t < steps - 1:
                act = torch.cat([act, fut[:, t:t + 1]], 1)
        return emb[:, -1].reshape(B, N, S, -1)

    @torch.no_grad()
    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor) -> torch.Tensor:
        assert "goal" in info_dict, "goal not in info_dict"
        device = next(self.hm.parameters()).device
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)
        action_candidates = action_candidates.to(device)
        # goal: exactly JEPA.get_cost
        goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
        goal["pixels"] = goal["goal"]
        for k in list(info_dict):
            if k.startswith("goal_"):
                goal[k[len("goal_"):]] = goal.pop(k)
        goal.pop("action", None)
        z_goal = self.lewm.encode(goal)["emb"][:, -1]                      # (B, D)

        # start: exactly JEPA.rollout's context handling
        H = info_dict["pixels"].size(2)
        B, N, T = action_candidates.shape[:3]
        act_0, act_future = torch.split(action_candidates, [H, T - H], dim=2)
        init = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
        init["action"] = act_0[:, 0]
        emb0 = self.lewm.encode(init)["emb"]                                # (B, H, D)
        final = self.predict_final(emb0, action_candidates)                 # (B, N, S, D)
        B, N, S = final.shape[:3]
        emb = final.reshape(B * N * S, 1, -1)
        c = (emb[:, -1] - z_goal.repeat_interleave(N * S, 0)).pow(2).sum(-1).reshape(B, N, S)
        self.last_sample_costs = c
        return reduce_costs(c, self.cost, self.alpha, self.beta)
