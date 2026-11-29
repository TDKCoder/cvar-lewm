"""Predictor heads on the pretrained trunk (decision 2026-11-29): parameter counts, step-0 equivalence
of the deterministic head with pretrained LeWM, init of the mixture and flow heads, sampling with
shared noise (common random numbers), and train/eval handling of the trunk's BatchNorm.

The step-0 MSE (1.59 on zspace_check's held-out windows) is checked end-to-end by
`python -m cvar.predictors.step0_check` (needs the expert frames); here: exact equality with
LeWM's `predict` on random inputs, which implies it.
"""
import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("stable_worldmodel")
from cvar.predictors.heads import MIX_INIT_STD, HeadModel, param_counts  # noqa: E402
from cvar.utils.checkpoint import checkpoint_dir, load_lewm  # noqa: E402

CKPT = checkpoint_dir("pusht/lewm")
pytestmark = pytest.mark.skipif(not (CKPT / "weights.pt").is_file(), reason=f"no checkpoint in {CKPT}")

# Planned in decisions.md 2026-11-14 ("Head decisions"): trunk = action_encoder + ARPredictor + pred_proj.
EXPECTED_TOTAL = {"det": 11_777_390, "mix": 12_038_326, "flow": 12_567_854}
TRUNK = 11_740_334


@pytest.fixture(scope="module")
def lewm():
    torch.set_num_threads(int(os.environ.get("CVL_NCPU", "4")))
    return load_lewm("pusht/lewm", "cpu")


@pytest.fixture(scope="module")
def models(lewm):
    return {k: HeadModel(lewm, k, torch.Generator().manual_seed(1)).eval() for k in ("det", "mix", "flow")}


def inputs(B=6, T=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, T, 192, generator=g), torch.randn(B, T, 10, generator=g)


def test_param_counts_match_plan_and_within_10pct(models):
    counts = {k: param_counts(m) for k, m in models.items()}
    assert all(c["trunk"] == TRUNK for c in counts.values())
    assert {k: c["total"] for k, c in counts.items()} == EXPECTED_TOTAL
    base = counts["det"]["total"]
    assert all(abs(c["total"] / base - 1) <= 0.10 for c in counts.values())


def test_det_head_is_pretrained_lewm_at_step0(lewm, models):
    z, a = inputs()
    with torch.no_grad():
        ref = lewm.predict(z, lewm.action_encoder(a))
        h = models["det"].trunk(z, a)
        out = models["det"].head.sample(h)
    assert torch.allclose(h, ref, atol=1e-5) and torch.allclose(out, ref, atol=1e-5)


def test_trunk_is_a_trainable_copy(lewm, models):
    m = models["det"]
    assert all(p.requires_grad for p in m.parameters())
    assert not any(p.requires_grad for p in lewm.parameters())          # the loaded LeWM stays frozen
    assert m.trunk.pred_proj is not lewm.pred_proj


def test_mixture_init(models):
    mh = models["mix"].head
    dev = mh.W.detach() - torch.eye(192)
    assert abs(float(dev.std()) / MIX_INIT_STD - 1) < 0.01 and abs(float(dev.mean())) < 1e-4
    assert float(mh.b.abs().max()) == 0.0
    z, a = inputs()
    with torch.no_grad():
        pr = mh.probs(models["mix"].trunk(z, a))
    assert torch.allclose(pr, torch.full_like(pr, 1 / 8))


def test_mixture_inverse_cdf_sampling(models):
    m = models["mix"]
    z, a = inputs(B=4, T=1)
    with torch.no_grad():
        h = m.trunk(z, a)[:, -1]
        allp = m.head.all_preds(h)                                      # (4, 8, 192)
        for k in range(8):                                              # uniform weights: u in [k/8, (k+1)/8) -> k
            u = torch.full((4,), (k + 0.5) / 8)
            assert torch.allclose(m.head.sample(h, u), allp[:, k], atol=1e-5)


def test_flow_zero_init_and_euler(models):
    m = models["flow"]
    z, a = inputs(B=5, T=1)
    with torch.no_grad():
        h = m.trunk(z, a)[:, -1]
        eps = torch.randn(5, 192, generator=torch.Generator().manual_seed(3))
        v = m.head.velocity(eps, torch.full((5,), 0.3), h)
        out = m.head.sample(h, eps, n_euler=4)
    assert float(v.abs().max()) == 0.0 and torch.equal(out, eps)


def test_shared_noise_gives_identical_samples_across_candidates(models):
    """CRN: two candidates with the same inputs and the same noise get the same samples; samples are a
    deterministic function of (inputs, noise)."""
    m = models["flow"]
    with torch.no_grad():
        for p in m.head.final_layer.linear.parameters():                # make v non-zero for this test
            p.add_(0.01 * torch.randn(p.shape, generator=torch.Generator().manual_seed(4)))
        z, a = inputs(B=1, T=3)
        h = m.trunk(z.expand(2, -1, -1), a.expand(2, -1, -1))[:, -1]
        eps = torch.randn(1, 192, generator=torch.Generator().manual_seed(5)).expand(2, -1)
        s1, s2 = m.head.sample(h, eps, 4), m.head.sample(h, eps, 4)
        for p in m.head.final_layer.linear.parameters():
            p.zero_()
    assert torch.equal(s1[0], s1[1]) and torch.equal(s1, s2) and not torch.equal(s1[0], eps[0])


def test_batchnorm_train_vs_eval(lewm):
    """train(): BN uses batch statistics and updates running stats; eval(): running stats, so a sample's
    output does not depend on the rest of the batch (what planning needs)."""
    m = HeadModel(lewm, "det").eval()
    z, a = inputs(B=8)
    with torch.no_grad():
        alone = m.trunk(z[:1], a[:1])
        batch = m.trunk(z, a)[:1]
    assert torch.allclose(alone, batch, atol=1e-5)
    bn = [mod for mod in m.trunk.pred_proj.modules() if isinstance(mod, torch.nn.BatchNorm1d)]
    assert len(bn) == 1
    before = bn[0].running_mean.clone()
    m.train()
    with torch.no_grad():
        m.trunk(z, a)
    assert not torch.equal(before, bn[0].running_mean)


def test_losses_finite_and_backprop_into_trunk(lewm):
    z, a = inputs(B=16)
    zt = torch.randn(16, 3, 192, generator=torch.Generator().manual_seed(6))
    for k in ("det", "mix", "flow"):
        m = HeadModel(lewm, k, torch.Generator().manual_seed(1)).train()
        loss = m.loss(z, a, zt, torch.Generator().manual_seed(2))
        loss.backward()
        assert torch.isfinite(loss)
        if k == "flow":  # zero-init output layer (MAR): at step 0 only it gets a gradient; the trunk from step 1
            g = m.head.final_layer.linear.weight.grad
        else:
            g = m.trunk.predictor.parameters().__next__().grad
        assert g is not None and float(g.abs().sum()) > 0
