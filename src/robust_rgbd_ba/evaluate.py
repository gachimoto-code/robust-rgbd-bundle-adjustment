"""Trajectory evaluation: ATE after SE(3) alignment (no scale).

RGB-D is metric, so alignment is rigid (Umeyama without scale), the
same convention as the paper.
"""
import numpy as np


def umeyama_se3(src, dst):
    """Rigid transform ``dst ~= R src + t`` (least squares)."""
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    xs, xd = src - cs, dst - cd
    u, _, vt = np.linalg.svd(xs.T @ xd)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    R = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return R, cd - R @ cs


def ate(dataset, est_ts, est_poses, gt_max_dt=0.02):
    """ATE of estimated poses against dataset ground truth.

    Returns a summary dict (RMSE/mean/median/max in metres, number of
    associated poses) or ``None`` when fewer than 3 poses associate.
    """
    pairs = []
    for ts, T in zip(est_ts, est_poses):
        T_gt, _ = dataset.gt_pose_nearest(ts, gt_max_dt)
        if T_gt is not None:
            pairs.append((T[:3, 3], T_gt[:3, 3]))
    if len(pairs) < 3:
        return None
    est_p = np.array([p[0] for p in pairs])
    gt_p = np.array([p[1] for p in pairs])
    R, t = umeyama_se3(est_p, gt_p)
    err = np.linalg.norm((R @ est_p.T).T + t - gt_p, axis=1)
    return {
        "n_poses": len(pairs),
        "ate_rmse_m": float(np.sqrt(np.mean(err ** 2))),
        "ate_mean_m": float(err.mean()),
        "ate_median_m": float(np.median(err)),
        "ate_max_m": float(err.max()),
    }
