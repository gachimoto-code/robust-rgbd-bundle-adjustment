"""Paper-frontend tests with a synthetic fake adapter.

No torch/lightglue/OpenCV and no learned weights are needed: the
adapter protocol and track-building logic are exercised with
deterministic fake features, and PnP is stubbed.  The real
SuperPoint--LightGlue path is unverified by these tests (weights
are user-supplied under a restrictive licence).
"""
import sys
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robust_rgbd_ba import paper_frontend as pf  # noqa: E402
from robust_rgbd_ba.paper_pipeline import (  # noqa: E402
    aggregate,
    global_conditions,
    recovery,
    select_tracks,
)
from robust_rgbd_ba.paper_series import PAPER45  # noqa: E402


class FakeDataset:
    fx = fy = 500.0
    cx, cy = 320.0, 240.0

    def __init__(self, n_frames=100):
        self.n = n_frames

    def __len__(self):
        return self.n

    def load_frame(self, idx):
        gray = np.zeros((480, 640))
        depth = np.full((480, 640), 2.0)
        return float(idx), gray, depth

    def timestamps(self, indices):
        return np.array([float(i) for i in indices])

    def backproject(self, pts, depth_m):
        z = np.full(len(pts), 2.0)
        x = (pts[:, 0] - self.cx) * z / self.fx
        y = (pts[:, 1] - self.cy) * z / self.fy
        return np.stack([x, y, z], axis=1), np.ones(len(pts), bool)

    def depth_at(self, pts, depth_m):
        return np.full(len(pts), 2.0)

    def gt_pose_nearest(self, ts, max_dt=0.02):
        T = np.eye(4)
        T[0, 3] = 0.01 * ts
        return T, 0.0


class FakeAdapter:
    """Same 100 keypoints every frame; identity matches."""

    def extract(self, gray):
        rng = np.random.default_rng(0)
        kps = np.stack([rng.uniform(50, 590, 100),
                        rng.uniform(50, 430, 100)], axis=1)
        desc = np.eye(100, dtype=np.float32)
        return kps, desc, kps

    def match(self, state_a, state_b):
        idx = np.arange(100)
        return idx, idx


def test_registry_is_45():
    assert len(PAPER45) == 45
    assert sum(1 for s in PAPER45 if s["group"] == "dev34") == 34
    assert sum(1 for s in PAPER45 if s["group"] == "conf11") == 11


def test_candidate_pairs_lags_and_loops():
    cfg = pf.PaperFrontendConfig()
    descs = {i: np.eye(100, dtype=np.float32) for i in range(40)}
    pairs = pf.candidate_pairs(40, descs, cfg)
    lag_pairs = [(i, i + lag) for lag in (1, 2, 3, 5)
                 for i in range(40 - lag)]
    assert pairs[:len(lag_pairs)] == lag_pairs
    loop_pairs = pairs[len(lag_pairs):]
    assert loop_pairs  # mutual NN = 100 >= 80, so loops exist
    assert all(b - a >= 15 and a % 3 == 0 and b % 3 == 0
               for a, b in loop_pairs)


def test_build_tracks_with_fake_adapter(tmp_path=None):
    ds = FakeDataset()
    kf = list(range(0, len(ds), 5))
    with mock.patch.object(
            pf, "pnp_inliers",
            side_effect=lambda d, p3, p2, c: np.arange(len(p3))):
        tracks, stats = pf.build_tracks(ds, kf, FakeAdapter())
    assert stats["n_keyframes"] == 20
    assert stats["n_tracks"] == 100
    assert all(len(t) == 20 for t in tracks)
    assert all(o[3] == 2.0 for t in tracks for o in t)
    # cache round-trip
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "tracks.npz"
        pf.save_track_cache(path, tracks, stats)
        tracks2, stats2 = pf.load_track_cache(path)
    assert len(tracks2) == 100
    assert stats2["n_tracks"] == 100


def test_verify_weights_missing_raises(tmp_path=None):
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        try:
            pf.verify_weights(td)
        except FileNotFoundError as e:
            assert "does not bundle" in str(e)
        else:
            raise AssertionError("expected FileNotFoundError")


def test_select_tracks_span_priority():
    short = [(0, 0, 0, 2.0), (1, 0, 0, 2.0), (2, 0, 0, 2.0)]
    long_span = [(0, 0, 0, 2.0), (20, 0, 0, 2.0)]
    sel = select_tracks([short, long_span], cap=1)
    assert sel == [long_span]


def test_recovery_and_aggregate():
    assert recovery(100.0, 10.0, 10.0) == 1.0
    assert recovery(10.0, 5.0, 20.0) is None  # no headroom
    cond = {name: {"ate_m": ate, "objective_A": obj,
                   "objective_B": obj}
            for name, ate, obj in [
                ("A_native", 0.10, 100.0), ("A_nocurv", 0.05, 10.0),
                ("A_irls", 0.05, 10.0), ("B_native", 0.10, 100.0),
                ("B_nocurv", 0.05, 10.0), ("B_irls", 0.05, 10.0)]}
    summary = aggregate([{"group": "dev34", "series": "x",
                          "conditions": cond}])
    entry = summary["dev34"]
    assert entry["ate_change_pct_A"] == -50.0
    assert entry["recovery_obj_A_ge_0.7"] == 1


def test_global_conditions_synthetic():
    ds = FakeDataset(n_frames=50)
    kf = list(range(0, 50, 5))
    with mock.patch.object(
            pf, "pnp_inliers",
            side_effect=lambda d, p3, p2, c: np.arange(len(p3))):
        tracks, _ = pf.build_tracks(ds, kf, FakeAdapter())
    poses = np.tile(np.eye(4), (len(kf), 1, 1))
    poses[:, 0, 3] = 0.05 * np.arange(len(kf))
    out = global_conditions(ds, ds.timestamps(kf), poses, tracks,
                            budget=20)
    assert set(out) == {"A_native", "A_nocurv", "A_irls",
                        "B_native", "B_nocurv", "B_irls"}
    for rec in out.values():
        assert rec["ate_m"] is not None
        assert rec["objective_A"] > 0
