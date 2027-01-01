"""Sparse direct solver: first-derivative-weighted Gauss--Newton with
landmark elimination (Schur complement) and a sparse direct solve,
wrapped in Levenberg--Marquardt damping.

This is an additional comparison condition, not part of the paper's
main evaluation.  It solves the same residual model as
:class:`robust_rgbd_ba.RGBDBundleAdjustment` (reprojection in pixels,
depth normalised by ``sigma_z = 0.01 * z_obs**2``, depth residual
absent when ``z_obs <= 0.1``, first pose fixed) with the
first-derivative Huber weights ``w = rho'(z) = min(1, c / |r|)`` --
the no-curvature weighting -- but with a completely different
optimisation procedure from SciPy TRF--LSMR: each LM trial builds the
weighted normal equations, eliminates the landmarks through the
Schur complement, solves the reduced pose system directly with
``scipy.sparse.linalg`` (SuperLU), and back-substitutes the landmark
increments.  Rotation increments are re-centred every iteration
(``R <- R exp([dw]x)``), so the rotation block of the Jacobian is
``[Pc]x`` (the right Jacobian at zero increment is the identity);
the derivative with respect to raw depth is zero in the depth-clip
region (``Pc_z < 0.1`` m), as in the analytic Jacobian of
:mod:`robust_rgbd_ba.ba`.

Losses follow the paper: loss A uses Huber threshold ``c = 2`` for
both reprojection and depth residuals; loss B uses ``c = 8`` px for
reprojection and ``c = 2`` for depth.  The budget is counted in
objective evaluations (initial evaluation plus one per LM trial),
matching the nominal ``max_nfev = 130`` budget of the SciPy
conditions.

Only NumPy/SciPy are used; no additional dependencies.
"""
import time

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from .ba import _rodrigues_batch
from .loss import huber_objective

_LOSSES = {"A": (2.0, 2.0), "B": (8.0, 2.0)}


def _residuals(ba, r, t, pw):
    """Reprojection (N, 2) and depth (N,) residuals at poses/landmarks."""
    d = pw[ba.obs_landmark] - t[ba.obs_pose]
    pc = np.einsum("nji,nj->ni", r[ba.obs_pose], d)
    z = np.clip(pc[:, 2], 0.1, None)
    r_uv = np.stack(
        [
            ba.fx * pc[:, 0] / z + ba.cx - ba.obs_uv[:, 0],
            ba.fy * pc[:, 1] / z + ba.cy - ba.obs_uv[:, 1],
        ],
        axis=1,
    )
    has_z = ba.obs_depth > 0.1
    sigma = np.maximum(0.01 * ba.obs_depth**2, 1e-6)
    r_z = (pc[:, 2] - ba.obs_depth) / sigma
    return pc, r_uv, r_z, has_z


def _objective(ba, r, t, pw, c_uv, c_z):
    _, r_uv, r_z, has_z = _residuals(ba, r, t, pw)
    return huber_objective(r_uv.ravel(), c_uv) + huber_objective(
        r_z[has_z], c_z
    )


def solve_sparse_direct(ba, poses_init, landmarks_init, loss="A",
                        max_nfev=130):
    """Run sparse-direct LM bundle adjustment.

    Parameters
    ----------
    ba : RGBDBundleAdjustment
        Problem definition (intrinsics and observations).
    poses_init : (n_poses, 4, 4) array
        Initial camera-to-world poses; the first pose is held fixed.
    landmarks_init : (n_landmarks, 3) array
        Initial landmark positions.
    loss : "A" or "B"
        Paper loss: A = Huber c=2 (reprojection and depth),
        B = Huber c=8 px (reprojection) / c=2 (depth).
    max_nfev : int
        Objective-evaluation budget (initial evaluation plus one per
        LM trial).

    Returns
    -------
    poses : (n_poses, 4, 4) array
    landmarks : (n_landmarks, 3) array
    info : dict
        ``objective`` (for the requested loss), ``objective_A``,
        ``objective_B``, ``iterations``, ``accepted``, ``nfev``,
        ``elapsed_s``, ``termination`` (``"MAX_NFEV"``,
        ``"CONVERGED_REL"`` or ``"LAMBDA_OVERFLOW"``) and final
        ``lambda``.
    """
    if loss not in _LOSSES:
        raise ValueError(f"loss must be 'A' or 'B', got {loss!r}")
    c_uv, c_z = _LOSSES[loss]
    poses_init = np.asarray(poses_init, dtype=float)
    landmarks_init = np.asarray(landmarks_init, dtype=float)
    n_poses, n_lm = len(poses_init), len(landmarks_init)
    n_obs = len(ba.obs_pose)
    dim_p = (n_poses - 1) * 6

    r = poses_init[:, :3, :3].copy()
    t = poses_init[:, :3, 3].copy()
    pw = landmarks_init.copy()
    cost = _objective(ba, r, t, pw, c_uv, c_z)
    nfev, iterations, accepted = 1, 0, 0
    lam = 1e-3
    termination = "MAX_NFEV"

    free = ba.obs_pose > 0
    pose_base = np.maximum(ba.obs_pose - 1, 0) * 6

    t_start = time.perf_counter()
    while nfev < max_nfev:
        pc, r_uv, r_z, has_z = _residuals(ba, r, t, pw)
        res = np.column_stack([r_uv, r_z])               # (N, 3)
        cvec = np.array([c_uv, c_uv, c_z])
        w = np.minimum(1.0, cvec / np.maximum(np.abs(res), 1e-300))
        w[~has_z, 2] = 0.0

        # dr/dPc per component; zero depth derivative in the clip region.
        z = np.clip(pc[:, 2], 0.1, None)
        clipped = pc[:, 2] < 0.1
        dr = np.zeros((n_obs, 3, 3))
        dr[:, 0, 0] = ba.fx / z
        dr[:, 0, 2] = np.where(clipped, 0.0, -ba.fx * pc[:, 0] / z**2)
        dr[:, 1, 1] = ba.fy / z
        dr[:, 1, 2] = np.where(clipped, 0.0, -ba.fy * pc[:, 1] / z**2)
        sigma = np.maximum(0.01 * ba.obs_depth**2, 1e-6)
        dr[:, 2, 2] = 1.0 / sigma

        rt = np.transpose(r[ba.obs_pose], (0, 2, 1))     # (N, 3, 3)
        skew = np.zeros((n_obs, 3, 3))
        skew[:, 0, 1], skew[:, 0, 2] = -pc[:, 2], pc[:, 1]
        skew[:, 1, 0], skew[:, 1, 2] = pc[:, 2], -pc[:, 0]
        skew[:, 2, 0], skew[:, 2, 1] = -pc[:, 1], pc[:, 0]
        # dPc/d(dw, dt) = [[Pc]x, -R^T]; dPc/dPw = R^T.
        dpc_pose = np.concatenate([skew, -rt], axis=2)   # (N, 3, 6)
        j_pose = np.einsum("nij,njk->nik", dr, dpc_pose)  # (N, 3, 6)
        j_lm = np.einsum("nij,njk->nik", dr, rt)          # (N, 3, 3)

        wr = w * res                                      # (N, 3)
        # Landmark blocks and gradient (all observations).
        h_ll = np.zeros((n_lm, 3, 3))
        np.add.at(
            h_ll, ba.obs_landmark,
            np.einsum("nc,nci,ncj->nij", w, j_lm, j_lm),
        )
        g_l = np.zeros((n_lm, 3))
        np.add.at(g_l, ba.obs_landmark,
                  np.einsum("nc,nci->ni", wr, j_lm))

        # Pose blocks/gradient and pose--landmark blocks (free poses).
        g_p = np.zeros(dim_p)
        if np.any(free):
            np.add.at(
                g_p.reshape(n_poses - 1, 6), ba.obs_pose[free] - 1,
                np.einsum("nc,nci->ni", wr[free], j_pose[free]),
            )
        h_pl = np.einsum("nc,nci,ncj->nij", w, j_pose, j_lm)  # (N, 6, 3)
        h_pp = np.einsum("nc,nci,ncj->nij", w, j_pose, j_pose)  # (N, 6, 6)

        # LM damping on landmark blocks, then Schur complement.
        diag_ll = np.diagonal(h_ll, axis1=1, axis2=2).copy()
        h_ll_damped = h_ll.copy()
        idx = np.arange(3)
        h_ll_damped[:, idx, idx] += lam * np.maximum(diag_ll, 1e-12) + 1e-12
        h_ll_inv = np.linalg.inv(h_ll_damped)

        rows, cols, vals = [], [], []
        rhs = -g_p
        if np.any(free):
            base = pose_base[free]
            off = np.arange(6)
            block_rows = np.broadcast_to(
                base[:, None, None] + off[None, :, None],
                (len(base), 6, 6),
            ).ravel()
            block_cols = np.broadcast_to(
                base[:, None, None] + off[None, None, :],
                (len(base), 6, 6),
            ).ravel()
            rows.append(block_rows)
            cols.append(block_cols)
            vals.append(h_pp[free].ravel())
            # Per-observation Schur term -H_pl H_ll^-1 H_pl^T.
            m = np.einsum("nij,njk->nik", h_pl[free],
                          h_ll_inv[ba.obs_landmark[free]])
            schur = np.einsum("nij,nkj->nik", m, h_pl[free])
            rows.append(block_rows)
            cols.append(block_cols)
            vals.append((-schur).ravel())
            np.add.at(
                rhs.reshape(n_poses - 1, 6), ba.obs_pose[free] - 1,
                np.einsum("nij,nj->ni", m, g_l[ba.obs_landmark[free]]),
            )
        h_red = sparse.coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows),
                                    np.concatenate(cols))),
            shape=(dim_p, dim_p),
        ).tocsc() if vals else sparse.csc_matrix((dim_p, dim_p))
        # Marquardt diagonal damping on the reduced system.
        diag = h_red.diagonal()
        h_red = h_red + sparse.diags(
            lam * np.maximum(diag, 1e-12) + 1e-12, format="csc"
        )
        try:
            dx_p = spla.factorized(h_red)(rhs)
        except RuntimeError:
            dx_p = np.full(dim_p, np.nan)
        if not np.all(np.isfinite(dx_p)):
            lam *= 10.0
            if lam > 1e12:
                termination = "LAMBDA_OVERFLOW"
                break
            continue

        # Landmark back-substitution: dx_l = -H_ll^-1 (g_l + H_lp dx_p).
        acc = np.zeros((n_lm, 3))
        if np.any(free):
            np.add.at(
                acc, ba.obs_landmark[free],
                np.einsum("nji,nj->ni", h_pl[free],
                          dx_p.reshape(n_poses - 1, 6)[ba.obs_pose[free] - 1]),
            )
        dx_l = -np.einsum("nij,nj->ni", h_ll_inv, g_l + acc)

        r_new, t_new = r.copy(), t.copy()
        if n_poses > 1:
            step = dx_p.reshape(n_poses - 1, 6)
            r_new[1:] = np.einsum(
                "nij,njk->nik", r[1:], _rodrigues_batch(step[:, :3])
            )
            t_new[1:] = t[1:] + step[:, 3:]
        pw_new = pw + dx_l

        cost_new = _objective(ba, r_new, t_new, pw_new, c_uv, c_z)
        nfev += 1
        iterations += 1
        if np.isfinite(cost_new) and cost_new < cost:
            rel = (cost - cost_new) / max(cost, 1e-300)
            r, t, pw, cost = r_new, t_new, pw_new, cost_new
            accepted += 1
            lam = max(lam / 3.0, 1e-12)
            if rel < 1e-12:
                termination = "CONVERGED_REL"
                break
        else:
            lam *= 10.0
            if lam > 1e12:
                termination = "LAMBDA_OVERFLOW"
                break

    elapsed = time.perf_counter() - t_start
    poses = np.tile(np.eye(4), (n_poses, 1, 1))
    poses[:, :3, :3], poses[:, :3, 3] = r, t
    info = {
        "solver": "sparse_direct",
        "loss": loss,
        "objective": float(cost),
        "objective_A": float(_objective(ba, r, t, pw, *_LOSSES["A"])),
        "objective_B": float(_objective(ba, r, t, pw, *_LOSSES["B"])),
        "iterations": iterations,
        "accepted": accepted,
        "nfev": nfev,
        "elapsed_s": elapsed,
        "termination": termination,
        "lambda": lam,
    }
    return poses, pw, info
