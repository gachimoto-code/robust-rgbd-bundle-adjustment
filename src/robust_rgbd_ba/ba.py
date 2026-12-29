"""RGB-D bundle adjustment residuals with an exact Jacobian.

Poses are camera-to-world transforms ``T = [R | t]``; landmarks are
world points.  Each observation contributes a reprojection residual
(pixels) and, when a depth measurement is present, a depth residual
normalised by ``sigma_z = 0.01 * z_obs**2`` -- the residual model of
the paper.  The first pose is held fixed (gauge).

The Jacobian is exact for the total-rotation-vector parameterisation
``R = R0 exp([dtheta]x)`` (right-Jacobian factor included) and gives
zero derivative through the ``Z >= 0.1`` clip.

Only NumPy/SciPy are used.  The paper frontend (SuperPoint--LightGlue) is provided as an
adapter in :mod:`robust_rgbd_ba.paper_frontend`; its weights are
not bundled (restrictive licence) and must be obtained by the user.
"""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import least_squares

from .loss import huber_no_curvature


def _rodrigues_batch(w):
    theta = np.linalg.norm(w, axis=1)
    k = np.zeros((len(w), 3, 3))
    k[:, 0, 1], k[:, 0, 2] = -w[:, 2], w[:, 1]
    k[:, 1, 0], k[:, 1, 2] = w[:, 2], -w[:, 0]
    k[:, 2, 0], k[:, 2, 1] = -w[:, 1], w[:, 0]
    k2 = np.einsum("nij,njk->nik", k, k)
    small = theta < 1e-8
    th = np.maximum(theta, 1e-8)
    a = np.where(small, 1.0, np.sin(theta) / th)
    b = np.where(small, 0.5, (1.0 - np.cos(theta)) / th**2)
    return np.eye(3)[None] + a[:, None, None] * k + b[:, None, None] * k2


def _right_jacobian_batch(w):
    theta = np.linalg.norm(w, axis=1)
    k = np.zeros((len(w), 3, 3))
    k[:, 0, 1], k[:, 0, 2] = -w[:, 2], w[:, 1]
    k[:, 1, 0], k[:, 1, 2] = w[:, 2], -w[:, 0]
    k[:, 2, 0], k[:, 2, 1] = -w[:, 1], w[:, 0]
    k2 = np.einsum("nij,njk->nik", k, k)
    small = theta < 1e-8
    th = np.maximum(theta, 1e-8)
    a = np.where(small, 0.5, (1.0 - np.cos(theta)) / th**2)
    b = np.where(small, 1.0 / 6.0, (theta - np.sin(theta)) / th**3)
    return np.eye(3)[None] - a[:, None, None] * k + b[:, None, None] * k2


@dataclass
class RGBDBundleAdjustment:
    """Bundle adjustment problem defined by observations.

    Attributes
    ----------
    fx, fy, cx, cy : float
        Pinhole intrinsics.
    obs_pose, obs_landmark : (N,) int arrays
        Pose/landmark index of each observation.
    obs_uv : (N, 2) float array
        Observed pixel coordinates.
    obs_depth : (N,) float array
        Observed depth in metres; ``0`` (or negative) means absent.
    row_weights : (3N,) float array or None
        Optional per-residual-row multipliers (sqrt of IRLS weights),
        applied to residuals and Jacobian rows.  Row order is
        ``[r_uv (2N), r_z (N)]`` as returned by :meth:`residuals`.
    """

    fx: float
    fy: float
    cx: float
    cy: float
    obs_pose: np.ndarray
    obs_landmark: np.ndarray
    obs_uv: np.ndarray
    obs_depth: np.ndarray
    row_weights: np.ndarray = None

    def _unpack(self, x, r0, t0, n_poses, n_landmarks):
        dth = np.zeros((n_poses, 3))
        dt = np.zeros((n_poses, 3))
        pv = x[: (n_poses - 1) * 6].reshape(n_poses - 1, 6)
        dth[1:], dt[1:] = pv[:, :3], pv[:, 3:]
        r = np.einsum("nij,njk->nik", r0, _rodrigues_batch(dth))
        return r, t0 + dt, x[(n_poses - 1) * 6 :].reshape(n_landmarks, 3), dth

    def _camera_points(self, x, r0, t0, n_poses, n_landmarks):
        r, t, pw, dth = self._unpack(x, r0, t0, n_poses, n_landmarks)
        d = pw[self.obs_landmark] - t[self.obs_pose]
        pc = np.einsum("nji,nj->ni", r[self.obs_pose], d)
        return r, t, pw, dth, pc

    def residuals(self, x, r0, t0, n_poses, n_landmarks):
        _, _, _, _, pc = self._camera_points(x, r0, t0, n_poses, n_landmarks)
        z = np.clip(pc[:, 2], 0.1, None)
        r_uv = np.stack(
            [
                self.fx * pc[:, 0] / z + self.cx - self.obs_uv[:, 0],
                self.fy * pc[:, 1] / z + self.cy - self.obs_uv[:, 1],
            ],
            axis=1,
        )
        has_z = self.obs_depth > 0
        sigma = 0.01 * np.maximum(self.obs_depth, 1e-6) ** 2
        r_z = np.where(has_z, (pc[:, 2] - self.obs_depth) / sigma, 0.0)
        r = np.concatenate([r_uv.ravel(), r_z])
        if self.row_weights is not None:
            r = r * self.row_weights
        return r

    def jacobian(self, x, r0, t0, n_poses, n_landmarks):
        r, _, _, dth, pc = self._camera_points(x, r0, t0, n_poses, n_landmarks)
        n_obs = len(self.obs_pose)
        z = np.clip(pc[:, 2], 0.1, None)
        j_uv = np.zeros((n_obs, 2, 3))
        j_uv[:, 0, 0] = self.fx / z
        j_uv[:, 0, 2] = -self.fx * pc[:, 0] / z**2
        j_uv[:, 1, 1] = self.fy / z
        j_uv[:, 1, 2] = -self.fy * pc[:, 1] / z**2
        j_uv[pc[:, 2] < 0.1, :, 2] = 0.0  # no derivative through the clip

        rt = np.transpose(r[self.obs_pose], (0, 2, 1))
        skew = np.zeros((n_obs, 3, 3))
        skew[:, 0, 1], skew[:, 0, 2] = -pc[:, 2], pc[:, 1]
        skew[:, 1, 0], skew[:, 1, 2] = pc[:, 2], -pc[:, 0]
        skew[:, 2, 0], skew[:, 2, 1] = -pc[:, 1], pc[:, 0]
        jr = _right_jacobian_batch(dth)[self.obs_pose]
        skew_jr = np.einsum("nij,njk->nik", skew, jr)  # dPc/ddtheta

        j_pose = np.concatenate(
            [np.einsum("nij,njk->nik", j_uv, skew_jr),
             np.einsum("nij,njk->nik", j_uv, -rt)],
            axis=2,
        )  # (N, 2, 6)
        j_lm = np.einsum("nij,njk->nik", j_uv, rt)  # (N, 2, 3)

        has_z = self.obs_depth > 0
        inv_sigma = np.where(
            has_z, 1.0 / np.maximum(0.01 * self.obs_depth**2, 1e-6), 0.0
        )
        jz_pose = np.concatenate([skew_jr[:, 2, :], -rt[:, 2, :]], axis=1)
        jz_pose = jz_pose * inv_sigma[:, None]
        jz_lm = rt[:, 2, :] * inv_sigma[:, None]

        n_pose_var = (n_poses - 1) * 6
        rows, cols, vals = [], [], []

        def add(row_idx, col_base, block):
            # block: (N, R, C) or (N, C) with R=1
            block = block.reshape(n_obs, -1, block.shape[-1])
            rr, cc = np.meshgrid(np.arange(block.shape[1]),
                                 np.arange(block.shape[2]), indexing="ij")
            rows.append((row_idx[:, None, None] + rr[None]).ravel())
            cols.append((col_base[:, None, None] + cc[None]).ravel())
            vals.append(block.ravel())

        pose_col = np.maximum(self.obs_pose - 1, 0) * 6
        free_pose = self.obs_pose > 0
        uv_row = np.arange(n_obs) * 2
        # pose blocks only for free poses; landmark blocks for all
        if np.any(free_pose):
            sub = np.where(free_pose)[0]
            rows.append(np.repeat(uv_row[sub], 12) +
                        np.tile(np.repeat([0, 1], 6), len(sub)))
            cols.append(np.repeat(pose_col[sub], 12) +
                        np.tile(np.arange(6), 2 * len(sub)))
            vals.append(j_pose[sub].ravel())
            rows.append(np.repeat(2 * n_obs + sub, 6))
            cols.append(np.repeat(pose_col[sub], 6) +
                        np.tile(np.arange(6), len(sub)))
            vals.append(jz_pose[sub].ravel())
        add(uv_row, n_pose_var + self.obs_landmark * 3, j_lm)
        add(2 * n_obs + np.arange(n_obs),
            n_pose_var + self.obs_landmark * 3, jz_lm[:, None, :])

        shape = (3 * n_obs, n_pose_var + n_landmarks * 3)
        jac = sparse.coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=shape,
        ).tocsr()
        if self.row_weights is not None:
            jac = sparse.diags(self.row_weights) @ jac
        return jac

    def solve(self, poses_init, landmarks_init, loss="no_curvature",
              f_scale=2.0, max_nfev=130):
        """Run BA. ``loss`` is ``"no_curvature"`` (proposed),
        ``"huber"`` (SciPy native, curvature correction on), or any
        SciPy loss callable/name.  Solver is TRF with LSMR, as in the
        paper.  Returns ``(poses, landmarks, scipy_result)``."""
        poses_init = np.asarray(poses_init, dtype=float)
        landmarks_init = np.asarray(landmarks_init, dtype=float)
        n_poses, n_landmarks = len(poses_init), len(landmarks_init)
        r0, t0 = poses_init[:, :3, :3].copy(), poses_init[:, :3, 3].copy()
        x0 = np.concatenate([np.zeros((n_poses - 1) * 6),
                             landmarks_init.ravel()])
        loss_fn = huber_no_curvature if loss == "no_curvature" else loss
        result = least_squares(
            lambda x: self.residuals(x, r0, t0, n_poses, n_landmarks),
            x0,
            jac=lambda x: self.jacobian(x, r0, t0, n_poses, n_landmarks),
            method="trf",
            tr_solver="lsmr",
            loss=loss_fn,
            f_scale=f_scale,
            max_nfev=max_nfev,
        )
        r, t, pw, _ = self._unpack(result.x, r0, t0, n_poses, n_landmarks)
        poses = np.tile(np.eye(4), (n_poses, 1, 1))
        poses[:, :3, :3], poses[:, :3, 3] = r, t
        return poses, pw, result
