"""cvar/data/collect.py on a smoke run (CPU, real expert columns + checkpoint; skipped without them)."""
import json
import os
import zlib
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("stable_worldmodel")
torch = pytest.importorskip("torch")

STORE = Path(os.environ.get("STABLEWM_HOME", "/nonexistent")) / "pusht"
pytestmark = pytest.mark.skipif(
    not (STORE / "expert_columns.npz").is_file()
    or not (STORE.parent / "checkpoints" / "pusht" / "lewm" / "weights.pt").is_file(),
    reason="needs expert_columns.npz and the pretrained checkpoint in $STABLEWM_HOME")

PS = ("p0", "p0.05", "p0.15")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from cvar.data import collect

    out = tmp_path_factory.mktemp("collect")
    assert collect.main(["--out-dir", str(out), "--smoke", "--device", "cpu"]) == 0
    return out


def load(run, p, ci=0):
    return dict(np.load(run / f"cond-{p}" / f"chunk_{ci:04d}.npz"))


def test_paired_across_p(run):
    c = {p: load(run, p) for p in PS}
    for k in ("ep_index", "kind", "source_episode", "reset_seed", "ep_len", "ep_offset"):
        assert all(np.array_equal(c[p][k], c["p0"][k]) for p in PS), k
    for p in PS:  # every episode starts from the same state
        assert np.array_equal(c[p]["state"][c[p]["ep_offset"]], c["p0"]["state"][c["p0"]["ep_offset"]])
    # kick draws (u, theta, dist, rot) are identical every step; only p decides which fire
    for p in PS:
        assert np.array_equal(c[p]["kick"][:, 1:5], c["p0"]["kick"][:, 1:5], equal_nan=True)
    assert np.nansum(c["p0"]["kick"][:, 0]) == 0
    f05, f15 = c["p0.05"]["kick"][:, 0], c["p0.15"]["kick"][:, 0]
    ok = ~np.isnan(f05)
    assert np.all(f05[ok] <= f15[ok])  # fired at 0.05 => fired at 0.15


def test_no_excluded_episode_and_kinds(run):
    with np.load(STORE / "expert_columns.npz") as z:
        excl = set(z["excluded_episodes"].tolist())
    seen = []
    for ci in range(3):
        d = load(run, "p0", ci)
        seen += d["source_episode"].tolist()
        assert set(d["kind"].tolist()) <= {0, 1, 2}
    assert not excl & set(seen) and len(set(seen)) == len(seen)


def test_replay_at_p0_tracks_expert(run):
    d = load(run, "p0")
    with np.load(STORE / "expert_columns.npz") as z:
        off, st = z["ep_offset"], z["state"]
        for i in np.nonzero(d["kind"] == 0)[0]:
            o, n = d["ep_offset"][i], d["ep_len"][i]
            e = d["source_episode"][i]
            mine = d["state"][o:o + n, 2:4]
            ref = st[off[e]:off[e] + n, 2:4]
            assert np.abs(mine - ref).max() < 10.0  # spread study: max block deviation 5.78 px over 25 steps


def test_frames_decode_and_match_latents(run):
    from cvar.planning.bench_cpu import eval_transform
    from cvar.utils.checkpoint import load_lewm

    f = np.load(run / "cond-p0.15" / "frames_0000.npz")
    d = load(run, "p0.15")
    assert len(f["frame_ep_index"]) >= 1 and all(i % 5 == 0 for i in f["frame_ep_index"])
    b, o = f["frames_zlib"], f["frames_zlib_offset"]
    fr = np.frombuffer(zlib.decompress(b[o[0]:o[1]].tobytes()), np.uint8).reshape(f["frame_ep_len"][0], 224, 224, 3)
    j = int(np.nonzero(d["ep_index"] == f["frame_ep_index"][0])[0][0])
    z_stored = d["z"][d["ep_offset"][j]:d["ep_offset"][j] + d["ep_len"][j]].astype(np.float32)
    model, tf = load_lewm("pusht/lewm", "cpu"), eval_transform()
    with torch.inference_mode():
        z = model.encode({"pixels": torch.stack([tf(x) for x in fr[:4]])[:, None]})["emb"][:, -1].numpy()
    assert d["z"].dtype == np.float16
    assert np.abs(z - z_stored[:4]).max() < 5e-3  # fp16 rounding (max |z| ~ 4: step 2^-9)


def test_resume_redoes_only_missing_chunk_identically(run):
    from cvar.data import collect

    target = run / "cond-p0.05" / "chunk_0001.npz"
    before = target.read_bytes()
    mtimes = {p: (run / f"cond-{p}" / "chunk_0000.npz").stat().st_mtime for p in PS}
    target.unlink()
    assert collect.main(["--out-dir", str(run), "--smoke", "--device", "cpu"]) == 0
    assert target.read_bytes() == before
    assert all((run / f"cond-{p}" / "chunk_0000.npz").stat().st_mtime == mtimes[p] for p in PS)
    summ = json.loads((run / "summary.json").read_text())
    assert summ["p0.05"]["chunks"] == 3
