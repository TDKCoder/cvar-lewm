"""Risk-sensitive cost model (cvar/planning/risk_cost.py): reductions, equality with pretrained LeWM's
get_cost for the step-0 deterministic head, and common random numbers."""
import math
import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("stable_worldmodel")
from cvar.planning.risk_cost import RiskCostModel, reduce_costs  # noqa: E402
from cvar.predictors.heads import HeadModel  # noqa: E402
from cvar.utils.checkpoint import checkpoint_dir, load_lewm  # noqa: E402

CKPT = checkpoint_dir("pusht/lewm")
needs_ckpt = pytest.mark.skipif(not (CKPT / "weights.pt").is_file(), reason=f"no checkpoint in {CKPT}")


def test_reductions_on_known_costs():
    c = torch.arange(1.0, 9.0)[None]                                     # S = 8: 1..8
    assert float(reduce_costs(c, "mean")) == 4.5
    assert math.isclose(float(reduce_costs(c, "mean+std", beta=1.0)), 4.5 + math.sqrt(5.25), rel_tol=1e-6)
    assert float(reduce_costs(c, "cvar", alpha=0.25)) == 7.5             # mean of the 2 largest
    assert float(reduce_costs(c, "cvar", alpha=0.1)) == 8.0              # ceil(0.8) = 1: the max (spec edge case)
    assert float(reduce_costs(c, "cvar", alpha=1.0)) == 4.5              # alpha = 1 -> mean
    one = torch.tensor([[3.0]])                                          # S = 1: all three scores agree
    assert {float(reduce_costs(one, k)) for k in ("mean", "mean+std", "cvar")} == {3.0}


@pytest.fixture(scope="module")
def lewm():
    torch.set_num_threads(int(os.environ.get("CVL_NCPU", "4")))
    return load_lewm("pusht/lewm", "cpu")


def info_and_candidates(N=4, T=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    pix = torch.rand(1, N, 1, 3, 224, 224, generator=g)
    goal = torch.rand(1, 1, 1, 3, 224, 224, generator=g).expand(1, N, 1, 3, 224, 224)
    info = {"pixels": pix[:, :1].expand(1, N, 1, 3, 224, 224).contiguous(), "goal": goal.contiguous(),
            "action": torch.zeros(1, N, 1, 10)}
    cand = torch.randn(1, N, T, 10, generator=g)
    return info, cand


@needs_ckpt
def test_det_step0_equals_pretrained_get_cost(lewm):
    info, cand = info_and_candidates()
    with torch.no_grad():
        ref = lewm.get_cost({k: v.clone() for k, v in info.items()}, cand.clone())
    for cost in ("mean", "mean+std", "cvar"):
        rc = RiskCostModel(lewm, HeadModel(lewm, "det"), S=8, cost=cost)
        assert rc.S == 1
        out = rc.get_cost({k: v.clone() for k, v in info.items()}, cand.clone())
        assert out.shape == ref.shape == (1, 4)
        assert torch.allclose(out, ref, rtol=1e-5, atol=1e-4), (cost, out, ref)


def perturbed_flow(lewm):
    m = HeadModel(lewm, "flow", torch.Generator().manual_seed(1))
    with torch.no_grad():
        for p in m.head.final_layer.parameters():                        # zero-init -> make v non-zero
            p.add_(0.02 * torch.randn(p.shape, generator=torch.Generator().manual_seed(2)))
    return m


@needs_ckpt
@pytest.mark.parametrize("kind", ["flow", "mix"])
def test_crn_identical_candidates_and_reseeding(lewm, kind):
    m = perturbed_flow(lewm) if kind == "flow" else HeadModel(lewm, "mix", torch.Generator().manual_seed(1))
    rc = RiskCostModel(lewm, m, S=8, cost="cvar")
    info, cand = info_and_candidates(N=3)
    cand[:, 1] = cand[:, 0]                                              # candidates 0 and 1 identical
    rc.begin_solve(123)
    c1 = rc.get_cost({k: v.clone() for k, v in info.items()}, cand.clone())
    s1 = rc.last_sample_costs.clone()
    assert torch.equal(s1[0, 0], s1[0, 1]) and torch.equal(c1[0, 0], c1[0, 1])  # same noise for every candidate
    c2 = rc.get_cost({k: v.clone() for k, v in info.items()}, cand.clone())
    assert not torch.equal(rc.last_sample_costs, s1)                    # next CEM iteration: fresh noise
    rc.begin_solve(123)
    c3 = rc.get_cost({k: v.clone() for k, v in info.items()}, cand.clone())
    assert torch.equal(c3, c1) and torch.equal(rc.last_sample_costs, s1)  # same seed -> same noise
    assert float(s1[0, 0].std()) > 0                                    # the S samples differ


@needs_ckpt
def test_crn_solver_drives_the_noise(lewm):
    """Two fresh solvers, same (base seed, pair, call): identical CEM noise AND identical sample noise
    -> identical plans; a different pair -> a different plan."""
    import gymnasium as gym
    import numpy as np
    import stable_worldmodel as swm
    from cvar.planning.crn import CRNCEMSolver

    rc = RiskCostModel(lewm, perturbed_flow(lewm), S=4, cost="cvar")
    info, _ = info_and_candidates(N=1)
    info = {k: v[:, 0] for k, v in info.items()}                       # (B, T, ...) as the policy passes it

    def plan(pair_uid):
        solver = CRNCEMSolver(model=rc, device="cpu", seed=0, base_seed=0, batch_size=1, num_samples=8,
                              n_steps=2, topk=3, var_scale=1.0)
        solver.configure(action_space=gym.spaces.Box(-1, 1, shape=(1, 2), dtype=np.float32), n_envs=1,
                         config=swm.PlanConfig(horizon=5, receding_horizon=5, action_block=5))
        solver.begin_episode(pair_uid=pair_uid)
        return solver.solve({k: v.clone() for k, v in info.items()})["actions"]

    a, b, c = plan(712), plan(712), plan(713)
    assert torch.equal(a, b) and not torch.equal(a, c)


def _old_predict_final(rc, emb0, cand):
    """The rollout loop as it was before kappa existed (kept here so kappa = 1 is compared with the old code, not with itself)."""
    B, N, T = cand.shape[:3]
    H, S, R = emb0.size(1), rc.S, B * N * rc.S
    act_0, act_future = torch.split(cand, [H, T - H], dim=2)
    emb = emb0[:, None, None].expand(B, N, S, *emb0.shape[1:]).reshape(R, *emb0.shape[1:]).clone()
    act = act_0[:, :, None].expand(B, N, S, *act_0.shape[2:]).reshape(R, *act_0.shape[2:])
    fut = act_future[:, :, None].expand(B, N, S, *act_future.shape[2:]).reshape(R, *act_future.shape[2:])
    steps = T - H + 1
    noise = rc._noise(steps, emb0.device)
    for t in range(steps):
        h = rc.hm.trunk(emb[:, -rc.HS:], act[:, -rc.HS:])[:, -1]
        if noise is None:
            nxt = rc.hm.head.sample(h)
        else:
            nz = noise[:, t].unsqueeze(0).expand(B * N, *noise[:, t].shape).reshape(R, *noise.shape[2:])
            nxt = rc.hm.head.sample(h, nz, n_euler=rc.n_euler) if rc.kind == "flow" else rc.hm.head.sample(h, nz)
        emb = torch.cat([emb, nxt[:, None].to(emb.dtype)], 1)
        if t < steps - 1:
            act = torch.cat([act, fut[:, t:t + 1]], 1)
    return emb[:, -1].reshape(B, N, S, -1)


def _head(lewm, kind):
    if kind == "flow":
        return perturbed_flow(lewm)
    m = HeadModel(lewm, kind, torch.Generator().manual_seed(1))
    return m


@needs_ckpt
@pytest.mark.parametrize("kind", ["det", "mix", "flow"])
def test_kappa_one_is_bit_for_bit_the_old_rollout(lewm, kind):
    m, g = _head(lewm, kind), torch.Generator().manual_seed(3)
    emb0, cand = torch.randn(1, 1, 192, generator=g), torch.randn(1, 3, 5, 10, generator=g)
    for rc in (RiskCostModel(lewm, m, S=8), RiskCostModel(lewm, m, S=8, kappa=1.0)):
        rc.begin_solve(11)
        new = rc.predict_final(emb0, cand)
        rc.begin_solve(11)
        with torch.no_grad():
            old = _old_predict_final(rc, emb0, cand)
        assert torch.equal(new, old)


@needs_ckpt
@pytest.mark.parametrize("kind", ["mix", "flow"])
def test_kappa_scales_one_step_spread_exactly_and_keeps_the_mean(lewm, kind):
    m, g = _head(lewm, kind), torch.Generator().manual_seed(4)
    emb0, cand = torch.randn(1, 1, 192, generator=g), torch.randn(1, 3, 1, 10, generator=g)   # T = H = 1: a single rollout step
    out = {}
    for k in (1.0, 2.5):
        rc = RiskCostModel(lewm, m, S=8, kappa=k)
        rc.begin_solve(5)
        out[k] = rc.predict_final(emb0, cand)
    a, b = out[1.0], out[2.5]
    assert torch.allclose(a.mean(2), b.mean(2), atol=1e-4)
    assert torch.allclose(b - b.mean(2, keepdim=True), 2.5 * (a - a.mean(2, keepdim=True)), atol=1e-4)
    assert not torch.allclose(a, b)


@needs_ckpt
def test_kappa_does_nothing_for_the_deterministic_head(lewm):
    m, g = HeadModel(lewm, "det"), torch.Generator().manual_seed(6)
    emb0, cand = torch.randn(1, 1, 192, generator=g), torch.randn(1, 3, 5, 10, generator=g)
    a, b = RiskCostModel(lewm, m, S=8).predict_final(emb0, cand), RiskCostModel(lewm, m, S=8, kappa=2.5).predict_final(emb0, cand)
    assert torch.equal(a, b)
