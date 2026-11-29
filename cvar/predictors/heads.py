"""Predictor heads on a shared, pretrained trunk (decisions 2026-11-14 and 2026-11-29).

Trunk = LeWM's whole predictor path, from the pretrained weights:
    h = pred_proj(ARPredictor(z_hist, action_encoder(a_hist)))        (B, T, 192)
It is causal: h[:, t] is LeWM's prediction of z_{t+1}. pred_proj is Linear-BN-GELU-Linear, so:
model.train() during training (BN batch statistics, running stats updated), model.eval() for
everything else (planning, calibration, validation, the step-0 test). Identical for all heads.

Heads, all on h (192-d):
  det   z_{t+1} = W h + b, W = I, b = 0 at init  ->  exactly pretrained LeWM at step 0.
        loss = mean squared error (mean over batch, positions, dims; as upstream train.py).
  mix   K = 8 readouts W_k h + b_k, W_k = I + N(0, 0.0065^2) elementwise, b_k = 0; mixture logits
        W_pi h + b_pi, zero init (uniform weights). Winner-take-all:
            e_k = mean_d (W_k h + b_k - z)^2,  k* = argmin_k e_k
            loss = mean(e_{k*}) + LAMBDA_ALL mean_k(e_k) + CE_WEIGHT CE(logits(h.detach()), k*)
        The classifier sees h detached, so the trunk is trained by regression only (as det, flow).
        Sampling: k ~ Categorical(softmax(logits)), by inverse CDF of a shared uniform u (CRN).
  flow  velocity MLP v(z^tau, tau; h): MAR's SimpleMLPAdaLN, width 192, 3 residual AdaLN blocks,
        sinusoidal tau embedding (tau x 1000, 256 freqs), AdaLN modulations and output layer zero-init
        (v = 0 at step 0). Flow matching:
            z^tau = (1 - tau) eps + tau z_{t+1},  eps ~ N(0, I),  tau ~ U[0, 1]
            loss  = mean || v(z^tau, tau; h) - (z_{t+1} - eps) ||^2   (mean over elements)
        Sampling: z = eps; for i in 0..n-1: z <- z + v(z, i/n; h) / n. Euler steps rerun only the MLP.

`sample(h, noise)` takes its randomness as arguments (eps for flow, u for the mixture), so a
planner can share it across candidates (common random numbers).
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

D = 192
K_MIX = 8
MIX_INIT_STD = 0.0065
LAMBDA_ALL = 0.01   # all-heads term (keeps every readout trained a little); Claude's choice, decisions 2026-11-29
CE_WEIGHT = 1.0     # winner classifier
FLOW_WIDTH, FLOW_BLOCKS, FREQ_DIM = 192, 3, 256


class Trunk(nn.Module):
    """action_encoder + ARPredictor + pred_proj, deep-copied from a loaded LeWM (trainable)."""

    def __init__(self, lewm: nn.Module):
        super().__init__()
        self.action_encoder = copy.deepcopy(lewm.action_encoder)
        self.predictor = copy.deepcopy(lewm.predictor)
        self.pred_proj = copy.deepcopy(lewm.pred_proj)
        self.requires_grad_(True)

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """z (B, T, 192) latents, a (B, T, 10) normalized action blocks -> h (B, T, 192)."""
        x = self.predictor(z, self.action_encoder(a))
        B, T, _ = x.shape
        return self.pred_proj(x.reshape(B * T, -1)).reshape(B, T, -1)


class DetHead(nn.Module):
    kind = "det"

    def __init__(self, gen: torch.Generator | None = None):
        super().__init__()
        self.readout = nn.Linear(D, D)
        with torch.no_grad():
            self.readout.weight.copy_(torch.eye(D))
            self.readout.bias.zero_()

    def loss(self, h, z_next, gen=None):
        return F.mse_loss(self.readout(h), z_next)

    def mean(self, h):
        return self.readout(h)

    def sample(self, h, noise=None, n_euler=None):
        """One future per input (S = 1): the deterministic prediction."""
        return self.readout(h)


class MixHead(nn.Module):
    kind = "mix"

    def __init__(self, gen: torch.Generator | None = None, K: int = K_MIX):
        super().__init__()
        self.K = K
        noise = torch.randn(K, D, D, generator=gen) * MIX_INIT_STD
        self.W = nn.Parameter(torch.eye(D).expand(K, D, D) + noise)
        self.b = nn.Parameter(torch.zeros(K, D))
        self.logits = nn.Linear(D, K)
        nn.init.zeros_(self.logits.weight)
        nn.init.zeros_(self.logits.bias)

    def all_preds(self, h):  # (..., K, D)
        return torch.einsum("kij,...j->...ki", self.W, h) + self.b

    def loss(self, h, z_next, gen=None):
        err = (self.all_preds(h) - z_next.unsqueeze(-2)).pow(2).mean(-1)  # (..., K)
        wta, kstar = err.min(-1)
        ce = F.cross_entropy(self.logits(h.detach()).reshape(-1, self.K), kstar.reshape(-1))
        return wta.mean() + LAMBDA_ALL * err.mean() + CE_WEIGHT * ce

    def probs(self, h):
        return torch.softmax(self.logits(h).float(), -1)

    def mean(self, h):
        return (self.probs(h).unsqueeze(-1) * self.all_preds(h)).sum(-2)

    def sample(self, h, noise, n_euler=None):
        """noise: uniforms u, shape h.shape[:-1] (one per sample); k = inverse CDF of the weights."""
        cdf = self.probs(h).cumsum(-1)
        k = torch.searchsorted(cdf.contiguous(), noise.unsqueeze(-1).float().contiguous()).clamp(max=self.K - 1)
        preds = self.all_preds(h)                                     # (..., K, D)
        return preds.gather(-2, k.unsqueeze(-1).expand(*k.shape[:-1], 1, preds.shape[-1])).squeeze(-2)


def timestep_embedding(t: torch.Tensor, dim: int = FREQ_DIM, max_period: float = 10_000.0) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float().unsqueeze(-1) * freqs
    return torch.cat([torch.cos(args), torch.sin(args)], -1)


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class ResBlock(nn.Module):
    def __init__(self, w: int):
        super().__init__()
        self.in_ln = nn.LayerNorm(w, eps=1e-6, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(w, 3 * w))

    def forward(self, x, c):
        shift, scale, gate = self.adaLN_modulation(c).chunk(3, -1)
        return x + gate * self.mlp(modulate(self.in_ln(x), shift, scale))


class FinalLayer(nn.Module):
    def __init__(self, w: int, out: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(w, eps=1e-6, elementwise_affine=False)
        self.linear = nn.Linear(w, out)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(w, 2 * w))

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, -1)
        return self.linear(modulate(self.norm_final(x), shift, scale))


class FlowHead(nn.Module):
    kind = "flow"

    def __init__(self, gen: torch.Generator | None = None, w: int = FLOW_WIDTH, n_blocks: int = FLOW_BLOCKS):
        super().__init__()
        self.time_embed = nn.Sequential(nn.Linear(FREQ_DIM, w), nn.SiLU(), nn.Linear(w, w))
        self.cond_embed = nn.Linear(D, w)
        self.input_proj = nn.Linear(D, w)
        self.res_blocks = nn.ModuleList(ResBlock(w) for _ in range(n_blocks))
        self.final_layer = FinalLayer(w, D)
        self._init(gen)

    def _init(self, gen):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                bound = math.sqrt(6.0 / (m.in_features + m.out_features))  # xavier uniform, from gen
                with torch.no_grad():
                    m.weight.copy_(torch.empty_like(m.weight).uniform_(-bound, bound, generator=gen))
                    m.bias.zero_()
        with torch.no_grad():
            for lin in (self.time_embed[0], self.time_embed[2]):
                lin.weight.copy_(torch.randn(lin.weight.shape, generator=gen) * 0.02)
            for blk in self.res_blocks:
                blk.adaLN_modulation[-1].weight.zero_(); blk.adaLN_modulation[-1].bias.zero_()
            self.final_layer.adaLN_modulation[-1].weight.zero_(); self.final_layer.adaLN_modulation[-1].bias.zero_()
            self.final_layer.linear.weight.zero_(); self.final_layer.linear.bias.zero_()

    def velocity(self, z_tau, tau, h):
        x = self.input_proj(z_tau)
        c = self.time_embed(timestep_embedding(tau * 1000.0)).to(x.dtype) + self.cond_embed(h)
        for blk in self.res_blocks:
            x = blk(x, c)
        return self.final_layer(x, c)

    def loss(self, h, z_next, gen=None):
        eps = torch.randn(z_next.shape, generator=gen, device=z_next.device, dtype=z_next.dtype)
        tau = torch.rand(z_next.shape[:-1], generator=gen, device=z_next.device, dtype=z_next.dtype)
        z_tau = (1 - tau.unsqueeze(-1)) * eps + tau.unsqueeze(-1) * z_next
        return F.mse_loss(self.velocity(z_tau, tau, h), z_next - eps)

    def sample(self, h, noise, n_euler: int = 4):
        """noise: eps with h's shape. Euler from tau = 0 to 1 in n_euler steps."""
        z = noise.to(h.dtype)
        for i in range(n_euler):
            tau = torch.full(h.shape[:-1], i / n_euler, device=h.device, dtype=h.dtype)
            z = z + self.velocity(z, tau, h) / n_euler
        return z

    def mean(self, h, n: int = 32, gen=None, n_euler: int = 4):
        eps = torch.randn((n,) + tuple(h.shape), generator=gen, device=h.device, dtype=h.dtype)
        return self.sample(h.unsqueeze(0).expand_as(eps), eps, n_euler).mean(0)


HEADS = {"det": DetHead, "mix": MixHead, "flow": FlowHead}


class HeadModel(nn.Module):
    """Trunk + one head."""

    def __init__(self, lewm: nn.Module, head: str, gen: torch.Generator | None = None):
        super().__init__()
        self.trunk = Trunk(lewm)
        self.head = HEADS[head](gen)
        self.kind = head

    def loss(self, z, a, z_next, gen=None):
        return self.head.loss(self.trunk(z, a), z_next, gen)


def param_counts(m: HeadModel) -> dict[str, int]:
    n = lambda mod: sum(p.numel() for p in mod.parameters())  # noqa: E731
    return {"trunk": n(m.trunk), "head": n(m.head), "total": n(m)}
