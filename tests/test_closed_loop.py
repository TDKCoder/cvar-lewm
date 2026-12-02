"""Closed-loop eval with planner common random numbers (cvar/eval/closed_loop.py, cvar/planning/crn.py).

CPU only: the same pair with the same kick and CEM seeds must give identical actions on two runs
(on GPU the job reports drift instead of failing). Uses the real pretrained checkpoint and eval
npz; skipped where they are absent.
"""
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("stable_worldmodel")
torch = pytest.importorskip("torch")

STORE = Path(os.environ.get("STABLEWM_HOME", "/nonexistent"))
need = pytest.mark.skipif(
    not (STORE / "pusht" / "expert_eval_states.npz").is_file()
    or not (STORE / "checkpoints" / "pusht" / "lewm" / "weights.pt").is_file(),
    reason="needs the eval npz and the pretrained checkpoint in $STABLEWM_HOME")


@pytest.fixture(scope="module")
def setup():
    from cvar.eval import closed_loop as CL

    torch.set_num_threads(int(os.environ.get("CVL_NCPU", "1")))
    ecfg = CL.eval_config(smoke=True)
    model, solver, policy = CL.build_policy("cpu", ecfg, base_seed=0)
    pair = CL.load_pairs("ours", 1, "render")[0]
    worlds = {name: CL.make_world(p, kick, ecfg) for name, p, kick in CL.KICKCHECK_CONDITIONS[::2]}
    yield CL, ecfg, model, solver, policy, pair, worlds
    for w in worlds.values():
        w.close()


def run(CL, ecfg, model, solver, policy, pair, world, kseed):
    world.set_policy(policy)
    return CL.run_episode(world, policy, solver, model, pair, kseed, ecfg, "cpu")


@need
def test_same_pair_and_seeds_give_identical_actions(setup):
    CL, ecfg, model, solver, policy, pair, worlds = setup
    a = run(CL, ecfg, model, solver, policy, pair, worlds["p0.15-medium"], kseed=123)
    b = run(CL, ecfg, model, solver, policy, pair, worlds["p0.15-medium"], kseed=123)
    assert a["plan_seeds"] == b["plan_seeds"] and a["plan_calls"] == b["plan_calls"] >= 1
    assert np.array_equal(np.array(a["actions"]), np.array(b["actions"]))
    assert (a["success"], a["n_steps"], a["kicks_fired"], a["kicks_full"]) == \
           (b["success"], b["n_steps"], b["kicks_fired"], b["kicks_full"])


@need
def test_first_plan_is_shared_across_conditions(setup):
    """Plan call 0 sees the same observation and the same CEM seed in every condition."""
    CL, ecfg, model, solver, policy, pair, worlds = setup
    r0 = run(CL, ecfg, model, solver, policy, pair, worlds["p0"], kseed=7)
    r1 = run(CL, ecfg, model, solver, policy, pair, worlds["p0.15-large"], kseed=7)
    assert r0["plan_seeds"][0] == r1["plan_seeds"][0]
    k = min(25, len(r0["actions"]), len(r1["actions"]))
    assert np.array_equal(np.array(r0["actions"][:k]), np.array(r1["actions"][:k]))
    assert r0["kicks_fired"] == 0
    assert r0["env_steps_between_replans"] in ([], [25])  # receding horizon 5 blocks x action_block 5


@need
def test_plan_seed_changes_the_plan(setup):
    from cvar.planning.crn import plan_seed

    CL, ecfg, model, solver, policy, pair, worlds = setup
    a = run(CL, ecfg, model, solver, policy, pair, worlds["p0"], kseed=7)
    solver.base_seed = 1
    try:
        b = run(CL, ecfg, model, solver, policy, pair, worlds["p0"], kseed=7)
    finally:
        solver.base_seed = 0
    assert b["plan_seeds"][0] == plan_seed(1, pair.uid, 0) != a["plan_seeds"][0]
    assert not np.array_equal(np.array(a["actions"][:5]), np.array(b["actions"][:5]))


def test_seed_derivation_is_stable():
    from cvar.planning.crn import kick_seed, plan_seed

    assert plan_seed(0, 5, 0) == plan_seed(0, 5, 0)
    assert len({plan_seed(0, 5, c) for c in range(4)} | {plan_seed(0, 6, 0), plan_seed(1, 5, 0)}) == 6
    assert kick_seed(0, 5) != plan_seed(0, 5, 0)


@need
def test_reference_phase_protocol(tmp_path):
    """Main-grid protocol (pretrained reference row): pairs from 100, 3 conditions x 2 eval seeds,
    paired within a seed (same kick seed and first plan), different across seeds; a rerun resumes."""
    import json

    from cvar.eval import closed_loop as CL
    from cvar.planning.crn import kick_seed

    assert CL.main(["--phase", "reference", "--run-dir", str(tmp_path), "--device", "cpu", "--smoke"]) == 0
    rows = [json.loads(x) for x in (tmp_path / "reference" / "episodes.jsonl").read_text().splitlines()]
    assert len(rows) == 2 * 3 * 2
    assert {r["pair"] for r in rows} == {100, 101} and {r["seed"] for r in rows} == {0, 1}
    assert {r["condition"] for r in rows} == {"p0", "p0.05-medium", "p0.15-medium"}
    assert len({(r["condition"], r["seed"], r["pair"]) for r in rows}) == len(rows)
    for r in rows:
        assert r["kick_seed"] == kick_seed(r["seed"], r["pair_uid"])
    by = {}
    for r in rows:
        by.setdefault((r["seed"], r["pair"]), []).append(r)
    for (seed, pair), rs in by.items():
        assert len({r["kick_seed"] for r in rs}) == 1 and len({r["plan_seeds"][0] for r in rs}) == 1
        k = min(25, *(len(r["actions"]) for r in rs))
        assert all(r["actions"][:k] == rs[0]["actions"][:k] for r in rs)
    assert by[(0, 100)][0]["plan_seeds"][0] != by[(1, 100)][0]["plan_seeds"][0]
    assert CL.main(["--phase", "reference", "--run-dir", str(tmp_path), "--device", "cpu", "--smoke"]) == 0
    assert len((tmp_path / "reference" / "episodes.jsonl").read_text().splitlines()) == len(rows)


def test_parse_cell_suffixes():
    from cvar.eval.closed_loop import parse_cell

    # pre-existing specs parse exactly as before (run defaults for n_euler and S)
    assert parse_cell("mean", 4, 8) == ("mean", None, 4, 8)
    assert parse_cell("mean+std", 4, 8) == ("mean+std", None, 4, 8)
    assert parse_cell("cvar:0.25", 4, 8) == ("cvar", 0.25, 4, 8)
    assert parse_cell("cvar", 4, 8) == ("cvar", 0.25, 4, 8)
    assert parse_cell("mean@n1", 4, 8) == ("mean", None, 1, 8)
    assert parse_cell("cvar:0.25@n1", 4, 8) == ("cvar", 0.25, 1, 8)
    # per-cell sample count, alone or with @n, in either order
    assert parse_cell("cvar:0.25@s32", 4, 8) == ("cvar", 0.25, 4, 32)
    assert parse_cell("cvar:0.5@n1@s32", 4, 8) == ("cvar", 0.5, 1, 32)
    assert parse_cell("mean@s32@n2", 4, 8) == ("mean", None, 2, 32)
    with pytest.raises(ValueError):
        parse_cell("cvar:0.25@x3", 4, 8)


def test_parse_kappa_suffix():
    from cvar.eval.closed_loop import parse_cell, parse_kappa

    assert parse_kappa("mean") == parse_kappa("cvar:0.25@s32") == parse_kappa("mean@n1") == 1.0
    assert parse_kappa("mean@k1.5") == 1.5 and parse_kappa("cvar:0.25@s32@k2") == 2.0
    assert parse_cell("cvar:0.25@k2.5", 4, 8) == ("cvar", 0.25, 4, 8)      # @k leaves the other fields alone
    assert parse_cell("mean@n1@k1.5@s32", 4, 8) == ("mean", None, 1, 32)
    for bad in ("mean@k0", "mean@k-1", "mean@kx", "mean@z3"):
        with pytest.raises(ValueError):
            parse_cell(bad, 4, 8)
