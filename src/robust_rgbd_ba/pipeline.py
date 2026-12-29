"""End-to-end pipeline: dataset -> correspondences -> BA -> ATE.

Keyframes are taken every ``stride`` frames.  Consecutive (and
skip-one) keyframes are matched with the classical frontend in
:mod:`robust_rgbd_ba.frontend`; initial poses come from chaining
3D-3D RANSAC relative poses (depth back-projection on both sides);
landmarks are tracks (union-find over matches) initialised from
depth.  The bundle adjustment itself is
:class:`robust_rgbd_ba.RGBDBundleAdjustment`, run with native Huber
(curvature correction on) and/or no-curvature Huber under identical
correspondences, initialisation and budget.
"""
import numpy as np

from .ba import RGBDBundleAdjustment
from .dataset import make_T
from .evaluate import ate
from .frontend import extract, match_mutual
from .loss import huber_objective


def _kabsch(src, dst):
    """Rigid ``dst ~= R src + t``."""
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    u, _, vt = np.linalg.svd((src - cs).T @ (dst - cd))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    R = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return R, cd - R @ cs


def relative_pose_ransac(pts_prev, pts_cur, thresh_m=0.05,
                         iterations=500, seed=0):
    """Transform mapping current-camera points to previous-camera
    points, from matched 3D points.  Returns ``(R, t, inliers)`` or
    ``None`` when there are too few matches."""
    n = len(pts_prev)
    if n < 10:
        return None
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iterations):
        idx = rng.choice(n, size=3, replace=False)
        R, t = _kabsch(pts_cur[idx], pts_prev[idx])
        err = np.linalg.norm((R @ pts_cur.T).T + t - pts_prev, axis=1)
        inl = err < thresh_m
        if best is None or inl.sum() > best[2].sum():
            best = (R, t, inl)
    R, t, inl = best
    for _ in range(3):  # refit on inliers
        if inl.sum() < 10:
            break
        R, t = _kabsch(pts_cur[inl], pts_prev[inl])
        err = np.linalg.norm((R @ pts_cur.T).T + t - pts_prev, axis=1)
        inl = err < thresh_m
    return R, t, inl


def _rodrigues(w):
    theta = np.linalg.norm(w)
    k = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if theta < 1e-8:
        return np.eye(3) + k
    return (np.eye(3) + np.sin(theta) / theta * k
            + (1 - np.cos(theta)) / theta ** 2 * (k @ k))


def refine_relative_pose(pts_prev, uv_cur, z_cur, dataset, R, t,
                         iterations=20):
    """Refine cur->prev transform by robust reprojection + depth
    residuals in the current frame (PnP-style IRLS, numeric Jacobian
    over 6 parameters).  Much more accurate than 3D-3D Kabsch alone,
    whose depth noise is anisotropic."""
    def residuals(x):
        Rx = R @ _rodrigues(x[:3])
        tx = t + x[3:]
        pc = (Rx.T @ (pts_prev - tx).T).T
        z = np.clip(pc[:, 2], 0.1, None)
        r_uv = np.stack([dataset.fx * pc[:, 0] / z + dataset.cx
                         - uv_cur[:, 0],
                         dataset.fy * pc[:, 1] / z + dataset.cy
                         - uv_cur[:, 1]], axis=1)
        has_z = z_cur > 0.1
        sigma = 0.01 * np.maximum(z_cur, 1e-6) ** 2
        r_z = np.where(has_z, (pc[:, 2] - z_cur) / sigma, 0.0)
        return np.concatenate([r_uv.ravel(), r_z])

    x = np.zeros(6)
    for _ in range(iterations):
        r = residuals(x)
        jac = np.zeros((len(r), 6))
        for j in range(6):
            step = np.zeros(6)
            step[j] = 1e-6
            jac[:, j] = (residuals(x + step) - r) / 1e-6
        w = np.minimum(1.0, 2.0 / np.maximum(np.abs(r), 1e-12))
        jw = jac * np.sqrt(w)[:, None]
        dx = np.linalg.solve(jw.T @ jw + 1e-9 * np.eye(6),
                             -jw.T @ (np.sqrt(w) * r))
        x = x + dx
        if np.linalg.norm(dx) < 1e-10:
            break
    return R @ _rodrigues(x[:3]), t + x[3:]


class _UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        p = self.parent.setdefault(x, x)
        if p != x:
            self.parent[x] = p = self.find(p)
        return p

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def build_problem(dataset, stride=5, max_frames=None,
                  max_features=1500, max_landmarks=4000, seed=0):
    """Build initial poses and a BA problem from a dataset.

    Returns a dict with keyframe indices/timestamps, initial poses,
    landmark initialisation and the :class:`RGBDBundleAdjustment`.
    """
    n_frames = len(dataset) if max_frames is None else min(
        max_frames, len(dataset))
    kf = list(range(0, n_frames, stride))
    if kf[-1] != n_frames - 1:
        kf.append(n_frames - 1)

    feats, depths = [], []
    for idx in kf:
        _, gray, depth = dataset.load_frame(idx)
        pts, desc = extract(gray, max_features=max_features)
        feats.append((pts, desc))
        depths.append(depth)

    # matches for consecutive and skip-one keyframe pairs
    pair_matches = {}
    for gap in (1, 2):
        for i in range(len(kf) - gap):
            j = i + gap
            ia, ib, _ = match_mutual(feats[i][1], feats[j][1])
            pair_matches[(i, j)] = (ia, ib)

    # initial poses by chaining consecutive relative poses
    poses = [np.eye(4)]
    for i in range(len(kf) - 1):
        ia, ib = pair_matches[(i, i + 1)]
        p_prev, v_prev = dataset.backproject(feats[i][0][ia], depths[i])
        p_cur, v_cur = dataset.backproject(feats[i + 1][0][ib],
                                           depths[i + 1])
        ok = v_prev & v_cur & (p_prev[:, 2] < 8.0) & (p_cur[:, 2] < 8.0)
        est = relative_pose_ransac(p_prev[ok], p_cur[ok], seed=seed + i)
        if est is None or est[2].sum() < 10:
            poses.append(poses[-1].copy())  # tracking lost: hold pose
        else:
            R, t, inl = est
            idx = np.where(ok)[0][inl]
            R, t = refine_relative_pose(
                p_prev[idx], feats[i + 1][0][ib[idx]],
                dataset.depth_at(feats[i + 1][0][ib[idx]],
                                 depths[i + 1]), dataset, R, t)
            poses.append(poses[-1] @ make_T(R, t))
    poses = np.array(poses)

    # tracks via union-find over all pair matches
    uf = _UnionFind()
    for (i, j), (ia, ib) in pair_matches.items():
        for a, b in zip(ia, ib):
            uf.union((i, int(a)), (j, int(b)))
    tracks = {}
    for node in list(uf.parent):
        tracks.setdefault(uf.find(node), []).append(node)
    # one observation per keyframe per track; longest tracks first
    track_list = []
    for nodes in tracks.values():
        by_kf = {}
        for k, f in nodes:
            by_kf.setdefault(k, f)
        if len(by_kf) >= 2:
            track_list.append(sorted(by_kf.items()))
    track_list.sort(key=len, reverse=True)
    track_list = track_list[:max_landmarks]

    obs_pose, obs_lm, obs_uv, obs_z = [], [], [], []
    landmarks = []
    for lm, nodes in enumerate(track_list):
        world_pts = []
        for k, f in nodes:
            uv = feats[k][0][f]
            z = float(dataset.depth_at(uv[None], depths[k])[0])
            obs_pose.append(k)
            obs_lm.append(lm)
            obs_uv.append(uv)
            obs_z.append(z if 0.1 < z < 8.0 else 0.0)
            if 0.1 < z < 8.0:
                pc, _ = dataset.backproject(uv[None], depths[k])
                world_pts.append(poses[k][:3, :3] @ pc[0]
                                 + poses[k][:3, 3])
        if world_pts:
            landmarks.append(np.median(world_pts, axis=0))
        else:  # no depth anywhere: place 2 m ahead of first observer
            k, f = nodes[0]
            uv = feats[k][0][f]
            pc = np.array([(uv[0] - dataset.cx) * 2.0 / dataset.fx,
                           (uv[1] - dataset.cy) * 2.0 / dataset.fy, 2.0])
            landmarks.append(poses[k][:3, :3] @ pc + poses[k][:3, 3])
    landmarks = np.array(landmarks)

    # Drop observations inconsistent with the initial poses/landmarks
    # (wrong matches): reprojection error above 5 px, or depth
    # residual above 5 sigma.  Tracks left with <2 observations go.
    obs_pose = np.array(obs_pose)
    obs_lm = np.array(obs_lm)
    obs_uv = np.array(obs_uv)
    obs_z = np.array(obs_z)
    pc = np.einsum("nji,nj->ni", poses[obs_pose, :3, :3],
                   landmarks[obs_lm] - poses[obs_pose, :3, 3])
    z_clip = np.clip(pc[:, 2], 0.1, None)
    proj = np.stack([dataset.fx * pc[:, 0] / z_clip + dataset.cx,
                     dataset.fy * pc[:, 1] / z_clip + dataset.cy],
                    axis=1)
    reproj = np.linalg.norm(proj - obs_uv, axis=1)
    sigma = 0.01 * np.maximum(obs_z, 1e-6) ** 2
    depth_ok = (obs_z <= 0) | (np.abs(pc[:, 2] - obs_z) < 5 * sigma)
    keep = (reproj < 5.0) & (pc[:, 2] > 0.1) & depth_ok
    counts = np.bincount(obs_lm[keep], minlength=len(landmarks))
    keep &= counts[obs_lm] >= 2
    obs_pose, obs_uv, obs_z = obs_pose[keep], obs_uv[keep], obs_z[keep]
    # renumber landmarks to those still observed
    used, obs_lm = np.unique(obs_lm[keep], return_inverse=True)
    landmarks = landmarks[used]

    ba = RGBDBundleAdjustment(
        fx=dataset.fx, fy=dataset.fy, cx=dataset.cx, cy=dataset.cy,
        obs_pose=np.array(obs_pose), obs_landmark=np.array(obs_lm),
        obs_uv=np.array(obs_uv), obs_depth=np.array(obs_z),
    )
    return {
        "keyframe_indices": kf,
        "timestamps": dataset.timestamps(kf),
        "poses_init": poses,
        "landmarks_init": landmarks,
        "ba": ba,
        "n_matches": int(sum(len(v[0]) for v in pair_matches.values())),
    }


def run_sequence(dataset, stride=5, max_frames=None, losses=("huber",
                 "no_curvature"), f_scale=2.0, max_nfev=130, **kwargs):
    """Dataset -> BA (per loss) -> ATE summary dict."""
    prob = build_problem(dataset, stride=stride, max_frames=max_frames,
                         **kwargs)
    ba, ts = prob["ba"], prob["timestamps"]
    summary = {
        "n_keyframes": len(prob["keyframe_indices"]),
        "n_landmarks": len(prob["landmarks_init"]),
        "n_observations": int(len(ba.obs_pose)),
        "n_matches": prob["n_matches"],
        "init": ate(dataset, ts, prob["poses_init"]),
        "results": {},
        "poses": {},
    }
    for loss in losses:
        poses, _, result = ba.solve(prob["poses_init"],
                                    prob["landmarks_init"], loss=loss,
                                    f_scale=f_scale, max_nfev=max_nfev)
        # objective on the common residual vector, for comparability
        r0 = prob["poses_init"][:, :3, :3]
        t0 = prob["poses_init"][:, :3, 3]
        resid = ba.residuals(result.x, r0, t0, len(poses),
                             len(prob["landmarks_init"]))
        summary["results"][loss] = {
            "ate": ate(dataset, ts, poses),
            "huber_objective": huber_objective(resid, c=f_scale),
            "nfev": int(result.nfev),
            "optimality": float(result.optimality),
        }
        summary["poses"][loss] = poses
    summary["timestamps"] = ts
    return summary
