import numpy as np
from scipy.optimize import least_squares

from robust_rgbd_ba import (
    RGBDBundleAdjustment,
    huber_no_curvature,
    huber_objective,
    stagnation_diagnostic,
)


def test_no_curvature_matches_scipy_huber_objective_and_gradient():
    z = np.array([0.0, 0.25, 1.0, 4.0, 100.0])
    rho = huber_no_curvature(z)
    assert np.allclose(rho[0], [0.0, 0.25, 1.0, 3.0, 19.0])
    assert np.allclose(rho[1], [1.0, 1.0, 1.0, 0.5, 0.1])
    assert np.all(rho[2] == 0.0)


def test_synthetic_stagnation_and_recovery():
    # One linear-region residual is enough to trigger the stall.
    rng = np.random.default_rng(0)
    n = 200
    x_true = np.cumsum(0.05 + 0.01 * rng.standard_normal(n))
    rows, y = [], []
    r = np.zeros(n); r[0] = 10; rows.append(r); y.append(10 * x_true[0])
    for i in range(1, n):
        r = np.zeros(n); r[i] = 10; r[i - 1] = -10
        rows.append(r); y.append(10 * (x_true[i] - x_true[i - 1]))
    for i in range(0, n - 50, 10):
        r = np.zeros(n); r[i + 50] = 10; r[i] = -10
        rows.append(r); y.append(10 * (x_true[i + 50] - x_true[i]))
    for _ in range(60):
        i = int(rng.integers(0, n - 50))
        r = np.zeros(n); r[i + 50] = 1; r[i] = -1
        rows.append(r); y.append(x_true[i + 50] - x_true[i] + 30.0)
    jac, y = np.array(rows), np.array(y)
    x0 = np.zeros(n)
    diag = stagnation_diagnostic(jac, jac @ x0 - y, c=2.0)
    assert diag["n_clamped"] > 0
    assert diag["D_over_atol"] < 1.0  # LSMR stops before iterating

    native = least_squares(lambda x: jac @ x - y, x0, jac=lambda x: jac.copy(),
                           loss="huber", f_scale=2.0, method="trf",
                           tr_solver="lsmr", max_nfev=130)
    nocurv = least_squares(lambda x: jac @ x - y, x0, jac=lambda x: jac.copy(),
                           loss=huber_no_curvature, f_scale=2.0, method="trf",
                           tr_solver="lsmr", max_nfev=130)
    assert huber_objective(jac @ native.x - y) > 4000.0
    assert huber_objective(jac @ nocurv.x - y) < 3500.0


def _toy_ba():
    rng = np.random.default_rng(1)
    n_poses, n_lm = 4, 30
    poses = np.tile(np.eye(4), (n_poses, 1, 1))
    poses[:, 0, 3] = np.linspace(0, 0.3, n_poses)
    landmarks = np.column_stack([
        rng.uniform(-0.5, 0.8, n_lm),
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
        obs_z.append(pc[:, 2])
    ba = RGBDBundleAdjustment(
        fx=500, fy=500, cx=320, cy=240,
        obs_pose=np.array(obs_pose), obs_landmark=np.array(obs_lm),
        obs_uv=np.vstack(obs_uv), obs_depth=np.concatenate(obs_z),
    )
    return ba, poses, landmarks


def test_ba_jacobian_matches_finite_differences():
    ba, poses, landmarks = _toy_ba()
    rng = np.random.default_rng(2)
    r0, t0 = poses[:, :3, :3], poses[:, :3, 3]
    x = np.concatenate([0.01 * rng.standard_normal(18),
                        landmarks.ravel() + 0.01 * rng.standard_normal(90)])
    analytic = ba.jacobian(x, r0, t0, 4, 30).toarray()
    numeric = np.zeros_like(analytic)
    for j in range(len(x)):
        step = np.zeros(len(x)); step[j] = 1e-6
        numeric[:, j] = (ba.residuals(x + step, r0, t0, 4, 30)
                         - ba.residuals(x - step, r0, t0, 4, 30)) / 2e-6
    assert np.allclose(analytic, numeric, atol=1e-4, rtol=1e-4)


def test_ba_solve_recovers_poses():
    ba, poses, landmarks = _toy_ba()
    rng = np.random.default_rng(3)
    poses_init = poses.copy()
    poses_init[1:, 0, 3] += 0.02
    lm_init = landmarks + 0.02 * rng.standard_normal(landmarks.shape)
    poses_out, _, result = ba.solve(poses_init, lm_init)
    assert np.max(np.abs(poses_out[:, :3, 3] - poses[:, :3, 3])) < 0.01
    assert result.cost < 1.0
