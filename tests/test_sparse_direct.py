import numpy as np
import pytest

from robust_rgbd_ba import RGBDBundleAdjustment, solve_sparse_direct
from robust_rgbd_ba.sparse_direct import _objective


def _toy_ba(depth=True):
    rng = np.random.default_rng(1)
    n_poses, n_lm = 6, 60
    poses = np.tile(np.eye(4), (n_poses, 1, 1))
    poses[:, 0, 3] = np.linspace(0, 0.5, n_poses)
    landmarks = np.column_stack([
        rng.uniform(-0.5, 1.0, n_lm),
        rng.uniform(-0.4, 0.4, n_lm),
        rng.uniform(1.5, 3.0, n_lm),
    ])
    obs_pose, obs_lm, obs_uv, obs_z = [], [], [], []
    for i in range(n_poses):
        pc = landmarks - poses[i, :3, 3]
        obs_pose += [i] * n_lm
        obs_lm += list(range(n_lm))
        obs_uv.append(np.column_stack([
            500 * pc[:, 0] / pc[:, 2] + 320,
            500 * pc[:, 1] / pc[:, 2] + 240,
        ]))
        obs_z.append(pc[:, 2] if depth else np.zeros(n_lm))
    ba = RGBDBundleAdjustment(
        fx=500, fy=500, cx=320, cy=240,
        obs_pose=np.array(obs_pose), obs_landmark=np.array(obs_lm),
        obs_uv=np.vstack(obs_uv), obs_depth=np.concatenate(obs_z),
    )
    return ba, poses, landmarks


def _perturbed(poses, landmarks, seed=3):
    rng = np.random.default_rng(seed)
    poses_init = poses.copy()
    poses_init[1:, :3, 3] += rng.normal(0, 0.02, (len(poses) - 1, 3))
    lm_init = landmarks + rng.normal(0, 0.02, landmarks.shape)
    return poses_init, lm_init


@pytest.mark.parametrize("loss", ["A", "B"])
def test_sparse_direct_recovers_poses(loss):
    ba, poses, landmarks = _toy_ba()
    poses_init, lm_init = _perturbed(poses, landmarks)
    poses_out, lm_out, info = solve_sparse_direct(
        ba, poses_init, lm_init, loss=loss, max_nfev=130
    )
    assert info["nfev"] <= 130
    assert info["termination"] in (
        "MAX_NFEV", "CONVERGED_REL", "LAMBDA_OVERFLOW"
    )
    # First pose is the fixed gauge.
    assert np.allclose(poses_out[0], poses_init[0])
    assert np.max(np.abs(poses_out[:, :3, 3] - poses[:, :3, 3])) < 0.01
    assert np.max(np.abs(lm_out - landmarks)) < 0.05
    # Objective reported in info matches an independent evaluation.
    c_uv, c_z = (2.0, 2.0) if loss == "A" else (8.0, 2.0)
    obj = _objective(
        ba, poses_out[:, :3, :3], poses_out[:, :3, 3], lm_out, c_uv, c_z
    )
    assert obj == pytest.approx(info["objective"], rel=1e-9)
    assert info["objective"] < 1.0


def test_sparse_direct_objective_comparable_to_scipy_no_curvature():
    ba, poses, landmarks = _toy_ba()
    poses_init, lm_init = _perturbed(poses, landmarks)
    _, _, info = solve_sparse_direct(ba, poses_init, lm_init, loss="A")
    poses_scipy, lm_scipy, _ = ba.solve(
        poses_init, lm_init, loss="no_curvature", max_nfev=130
    )
    obj_scipy = _objective(
        ba, poses_scipy[:, :3, :3], poses_scipy[:, :3, 3], lm_scipy,
        2.0, 2.0,
    )
    # Same objective and weighting, different procedure: on this
    # well-posed toy both reach essentially the same optimum.
    assert info["objective"] <= obj_scipy * 1.05 + 1e-6


def test_sparse_direct_without_depth():
    ba, poses, landmarks = _toy_ba(depth=False)
    poses_init, lm_init = _perturbed(poses, landmarks)
    poses_out, _, info = solve_sparse_direct(ba, poses_init, lm_init)
    assert np.all(np.isfinite(poses_out))
    assert np.max(np.abs(poses_out[:, :3, 3] - poses[:, :3, 3])) < 0.05
    assert info["objective"] < 10.0


def test_sparse_direct_budget_and_bad_loss():
    ba, poses, landmarks = _toy_ba()
    poses_init, lm_init = _perturbed(poses, landmarks)
    _, _, info = solve_sparse_direct(
        ba, poses_init, lm_init, loss="A", max_nfev=5
    )
    assert info["nfev"] <= 5
    with pytest.raises(ValueError):
        solve_sparse_direct(ba, poses_init, lm_init, loss="C")
