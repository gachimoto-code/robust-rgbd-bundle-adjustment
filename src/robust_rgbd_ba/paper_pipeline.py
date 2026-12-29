"""Paper pipeline: tracks -> initial poses -> local BA -> global BA.

Reconstructed from the original research code (stage83
``prepare`` for the confirmation set; stage65/69/72/79/80 for the
development set):

1. initial poses by chaining consecutive-keyframe PnP relative
   poses from SuperPoint--LightGlue matches (no static-probability
   head; the development set originally used mixed VO
   initialisation, which the paper states as a limitation -- this
   module uses the unified confirmation-set procedure for all
   series, so development-set numbers may differ in the last
   digits from the paper);
2. local BA: sliding window of 15 keyframes, step 5, at most 1500
   tracks per window, separated Huber (reprojection 8 px, depth 2)
   IRLS, at most 4 iterations, inner ``max_nfev=8``, final 50;
3. global BA over at most 4000 tracks (span >= 15 keyframes
   prioritised, then length), landmarks initialised from the
   median observed depth, budget ``max_nfev=130``:
   loss A (common Huber threshold 2) and loss B (separated:
   reprojection 8 px, depth 2), each as native SciPy TRF--LSMR,
   no-curvature, and IRLS (8 iterations, inner 10, final 50).
   Loss-B native uses the paper's 16-replicated-row representation
   ``[r_uv/4 x16, r_z]`` with ``f_scale=2``; loss-B no-curvature
   uses the equivalent single-row form.

Residuals: reprojection in pixels, depth normalised by
``sigma_z = 0.01 * z_obs**2`` (absent when ``z_obs <= 0.1``).
ATE is RMSE after SE(3) alignment, in metres.
"""
import time

import numpy as np
from scipy import sparse
from scipy.optimize import least_squares

from .ba import RGBDBundleAdjustment
from .dataset import make_T
from .evaluate import ate as _ate
from .loss import huber_b_single_no_curvature, huber_no_curvature
from .paper_frontend import PaperFrontendConfig, build_tracks

SPEC_A = (1.0, 1.0, 2.0, 1.0, 2.0)   # a, s, c, a_z, c_z
SPEC_B = (1.0, 1.0, 8.0, 1.0, 2.0)
BUDGET = 130


def select_tracks(tracks, cap, kf_lo=None, kf_hi=None):
    """At most ``cap`` tracks; span >= 15 first, then length."""
    cand = []
    for t in tracks:
        obs = [o for o in t
               if kf_lo is None or kf_lo <= o[0] <= kf_hi]
        if len(obs) >= 2:
            cand.append(obs)
    cand.sort(key=lambda t: (-(t[-1][0] - t[0][0] >= 15), -len(t)))
    return cand[:cap]


def init_landmarks(dataset, poses, tracks_sel):
    """Median-depth landmark initialisation (paper procedure)."""
    Pw = []
    for t in tracks_sel:
        pts = []
        for pos, u, v, z in t:
            if z > 0.1:
                pc = np.array([(u - dataset.cx) * z / dataset.fx,
                               (v - dataset.cy) * z / dataset.fy, z])
                pts.append(poses[pos][:3, :3] @ pc + poses[pos][:3, 3])
        if pts:
            Pw.append(np.median(np.array(pts), axis=0))
        else:
            pos = t[0][0]
            Pw.append(poses[pos][:3, 3] + poses[pos][:3, 2] * 2.0)
    return np.array(Pw)


def make_ba(dataset, tracks_sel, n_poses):
    obs_pose, obs_lm, obs_uv, obs_z = [], [], [], []
    for j, t in enumerate(tracks_sel):
        for pos, u, v, z in t:
            obs_pose.append(pos)
            obs_lm.append(j)
            obs_uv.append([u, v])
            obs_z.append(z if z > 0.1 else 0.0)
    return RGBDBundleAdjustment(
        fx=dataset.fx, fy=dataset.fy, cx=dataset.cx, cy=dataset.cy,
        obs_pose=np.array(obs_pose), obs_landmark=np.array(obs_lm),
        obs_uv=np.array(obs_uv, dtype=float),
        obs_depth=np.array(obs_z, dtype=float))


def _split_residuals(ba, poses, landmarks):
    r0 = poses[:, :3, :3]
    t0 = poses[:, :3, 3]
    x0 = np.concatenate([np.zeros((len(poses) - 1) * 6),
                         landmarks.ravel()])
    r = ba.residuals(x0, r0, t0, len(poses), len(landmarks))
    n = len(ba.obs_pose)
    return r[:2 * n].reshape(n, 2), r[2 * n:]


def _rho_c(r, c):
    a = np.abs(r)
    return np.where(a <= c, 0.5 * r ** 2, c * a - 0.5 * c ** 2)


def objective(spec, r_uv, r_z, has_z):
    a, s, c, az, cz = spec
    return float(np.sum(a * _rho_c(r_uv / s, c)) +
                 np.sum(az * _rho_c(r_z[has_z], cz)))


def _huber_w(r, f):
    return np.where(np.abs(r) <= f, 1.0,
                    f / np.maximum(np.abs(r), 1e-12))


def irls_ba(dataset, poses_init, tracks_sel, f_uv, f_z,
            max_iter=8, inner_nfev=10, final_nfev=50):
    """Separated-Huber IRLS BA (frozen first-derivative weights)."""
    poses = np.array(poses_init, dtype=float)
    landmarks = init_landmarks(dataset, poses, tracks_sel)
    w_uv = w_z = None
    iters = 0
    for it in range(max_iter):
        ba = make_ba(dataset, tracks_sel, len(poses))
        r_uv, r_z = _split_residuals(ba, poses, landmarks)
        new_uv, new_z = _huber_w(r_uv, f_uv), _huber_w(r_z, f_z)
        dw = None
        if w_uv is not None:
            dw = float(max(np.max(np.abs(new_uv - w_uv)),
                           np.max(np.abs(new_z - w_z))))
        w_uv, w_z = new_uv, new_z
        ba.row_weights = np.concatenate(
            [np.sqrt(w_uv).ravel(), np.sqrt(w_z)])
        poses, landmarks, _ = ba.solve(
            poses, landmarks, loss="linear", max_nfev=inner_nfev)
        iters = it + 1
        if dw is not None and dw < 1e-3:
            break
    ba = make_ba(dataset, tracks_sel, len(poses))
    ba.row_weights = np.concatenate(
        [np.sqrt(w_uv).ravel(), np.sqrt(w_z)])
    poses, landmarks, result = ba.solve(
        poses, landmarks, loss="linear", max_nfev=final_nfev)
    return poses, landmarks, {"irls_iters": iters,
                              "nfev": int(result.nfev)}


def local_ba_sep(dataset, poses_init, tracks, f_uv=8.0, f_z=2.0):
    """Sliding-window local BA (window 15, step 5, cap 1500)."""
    poses = [np.array(T, dtype=float) for T in poses_init]
    n = len(poses)
    win, step = 15, 5
    n_windows = 0
    for start in range(0, max(1, n - 2), step):
        end = min(n - 1, start + win - 1)
        if end - start < 2:
            break
        sel = select_tracks(tracks, 1500, start, end)
        if not sel:
            n_windows += 1
            if end == n - 1:
                break
            continue
        sel_local = [[(o[0] - start, o[1], o[2], o[3]) for o in t]
                     for t in sel]
        poses_win, _, _ = irls_ba(
            dataset, np.array(poses[start:end + 1]), sel_local,
            f_uv, f_z, max_iter=4, inner_nfev=8)
        delta = poses_win[-1] @ np.linalg.inv(poses[end])
        for i in range(start, end + 1):
            poses[i] = poses_win[i - start]
        for i in range(end + 1, n):
            poses[i] = delta @ poses[i]
        n_windows += 1
        if end == n - 1:
            break
    return np.array(poses), {"n_windows": n_windows}


def initial_poses_vo(dataset, keyframe_indices, adapter,
                     config=PaperFrontendConfig()):
    """Chain consecutive-keyframe PnP relative poses (paper VO).

    Uses OpenCV PnP RANSAC + refinement, seed 0, plausibility gates
    (step <= 1 m, <= 45 deg); on failure the pose is held.
    """
    try:
        import cv2
    except ImportError as e:
        raise ImportError(
            "opencv-python-headless is required for the paper "
            "frontend (see REPRODUCING.md).") from e
    K = np.array([[dataset.fx, 0, dataset.cx],
                  [0, dataset.fy, dataset.cy],
                  [0, 0, 1]], dtype=np.float64)
    feats = []
    for idx in keyframe_indices:
        _, gray, depth = dataset.load_frame(idx)
        kps, desc, state = adapter.extract(gray)
        feats.append((kps, state, depth))
    poses = [np.eye(4)]
    n_fail = 0
    for i in range(len(keyframe_indices) - 1):
        kps_a, state_a, depth_a = feats[i]
        kps_b, state_b, _ = feats[i + 1]
        ia, ib = adapter.match(state_a, state_b)
        T_rel = None
        if len(ia) >= 30:
            p3, valid = dataset.backproject(kps_a[ia], depth_a)
            if valid.sum() >= 30:
                cv2.setRNGSeed(config.seed)
                try:
                    ok, rvec, tvec, inl = cv2.solvePnPRansac(
                        p3[valid].astype(np.float64),
                        kps_b[ib][valid].astype(np.float64), K, None,
                        iterationsCount=200, reprojectionError=2.0,
                        confidence=0.999,
                        flags=cv2.SOLVEPNP_ITERATIVE)
                except cv2.error:
                    ok, inl = False, None
                if ok and inl is not None and len(inl) >= 20:
                    inl = inl.ravel()
                    try:
                        ok2, rvec, tvec = cv2.solvePnP(
                            p3[valid][inl].astype(np.float64),
                            kps_b[ib][valid][inl].astype(np.float64),
                            K, None, rvec=rvec, tvec=tvec,
                            useExtrinsicGuess=True,
                            flags=cv2.SOLVEPNP_ITERATIVE)
                    except cv2.error:
                        ok2 = False
                    R, _ = cv2.Rodrigues(rvec)
                    t = tvec.ravel()
                    angle = np.degrees(np.arccos(np.clip(
                        (np.trace(R) - 1) / 2, -1, 1)))
                    if np.linalg.norm(t) <= 1.0 and angle <= 45.0:
                        T_rel = make_T(R, t)
        if T_rel is None:
            n_fail += 1
            poses.append(poses[-1].copy())
        else:
            poses.append(poses[-1] @ np.linalg.inv(T_rel))
    return np.array(poses), n_fail


def _solve_b_native(ba, poses_init, landmarks_init, max_nfev=BUDGET):
    """Loss-B native: [r_uv/4 replicated 16x, r_z], huber f_scale=2."""
    n_poses, n_lm = len(poses_init), len(landmarks_init)
    r0, t0 = poses_init[:, :3, :3], poses_init[:, :3, 3]
    n = len(ba.obs_pose)

    def resid(x):
        r = ba.residuals(x, r0, t0, n_poses, n_lm)
        return np.concatenate([np.tile(r[:2 * n] / 4.0, 16), r[2 * n:]])

    def jac(x):
        J = ba.jacobian(x, r0, t0, n_poses, n_lm)
        return sparse.vstack(
            [sparse.vstack([J[:2 * n] / 4.0] * 16), J[2 * n:]]).tocsr()

    x0 = np.concatenate([np.zeros((n_poses - 1) * 6),
                         landmarks_init.ravel()])
    result = least_squares(resid, x0, jac=jac, method="trf",
                           tr_solver="lsmr", loss="huber",
                           f_scale=2.0, max_nfev=max_nfev)
    r, t, pw, _ = ba._unpack(result.x, r0, t0, n_poses, n_lm)
    poses = np.tile(np.eye(4), (n_poses, 1, 1))
    poses[:, :3, :3], poses[:, :3, 3] = r, t
    return poses, pw, result


def global_conditions(dataset, timestamps, poses_local, tracks,
                      budget=BUDGET):
    """The six global-BA conditions of the paper for one series."""
    sel = select_tracks(tracks, 4000)
    ba = make_ba(dataset, sel, len(poses_local))
    landmarks0 = init_landmarks(dataset, poses_local, sel)
    has_z = ba.obs_depth > 0.1
    out = {}

    def record(name, poses, landmarks, info, t0):
        r_uv, r_z = _split_residuals(ba, poses, landmarks)
        summary = _ate(dataset, timestamps, poses)
        out[name] = {
            "ate_m": None if summary is None
                     else summary["ate_rmse_m"],
            "objective_A": objective(SPEC_A, r_uv, r_z, has_z),
            "objective_B": objective(SPEC_B, r_uv, r_z, has_z),
            "elapsed_s": time.time() - t0,
            **info,
        }

    def scipy_info(result):
        return {"nfev": int(result.nfev),
                "status": int(result.status),
                "optimality": float(result.optimality)}

    t0 = time.time()
    poses, lm, res = ba.solve(poses_local, landmarks0, loss="huber",
                              f_scale=2.0, max_nfev=budget)
    record("A_native", poses, lm, scipy_info(res), t0)

    t0 = time.time()
    poses, lm, res = ba.solve(poses_local, landmarks0,
                              loss=huber_no_curvature, f_scale=2.0,
                              max_nfev=budget)
    record("A_nocurv", poses, lm, scipy_info(res), t0)

    t0 = time.time()
    poses, lm, info = irls_ba(dataset, poses_local, sel, 2.0, 2.0)
    record("A_irls", poses, lm, info, t0)

    t0 = time.time()
    poses, lm, res = _solve_b_native(ba, poses_local, landmarks0,
                                     max_nfev=budget)
    record("B_native", poses, lm, scipy_info(res), t0)

    t0 = time.time()
    poses, lm, res = ba.solve(
        poses_local, landmarks0,
        loss=huber_b_single_no_curvature(2 * len(ba.obs_pose)),
        f_scale=2.0, max_nfev=budget)
    record("B_nocurv", poses, lm, scipy_info(res), t0)

    t0 = time.time()
    poses, lm, info = irls_ba(dataset, poses_local, sel, 8.0, 2.0)
    record("B_irls", poses, lm, info, t0)
    return out


def run_paper_series(dataset, adapter=None, tracks=None,
                     config=PaperFrontendConfig(), progress=None):
    """One series end to end: tracks -> VO -> local BA -> 6 conditions.

    Provide either ``adapter`` (build tracks + VO with the paper
    frontend) or prebuilt ``tracks`` plus ``adapter`` for VO; when
    ``tracks`` are given without an adapter, initial poses must be
    supplied via ``run_paper_series_from_poses``.
    """
    kf = list(range(0, len(dataset), config.keyframe_stride))
    timestamps = dataset.timestamps(kf)
    if tracks is None:
        if adapter is None:
            raise ValueError("adapter or tracks required")
        tracks, tstats = build_tracks(dataset, kf, adapter, config,
                                      progress=progress)
    else:
        tstats = {"n_tracks": len(tracks), "source": "provided"}
    if adapter is None:
        raise ValueError(
            "adapter required for VO initial poses; use "
            "run_paper_series_from_poses with cached poses instead")
    poses_init, n_fail = initial_poses_vo(dataset, kf, adapter, config)
    return _finish_series(dataset, timestamps, poses_init, tracks,
                          tstats, n_fail)


def run_paper_series_from_poses(dataset, timestamps, poses_init,
                                tracks):
    """Series from cached tracks + initial poses (no adapter)."""
    return _finish_series(dataset, np.asarray(timestamps), poses_init,
                          tracks, {"n_tracks": len(tracks),
                                   "source": "cache"}, None)


def _finish_series(dataset, timestamps, poses_init, tracks, tstats,
                   n_fail):
    poses_local, local_info = local_ba_sep(dataset, poses_init, tracks)
    conditions = global_conditions(dataset, timestamps, poses_local,
                                   tracks)
    return {
        "n_keyframes": len(timestamps),
        "track_stats": tstats,
        "vo_failures": n_fail,
        "local_ba": local_info,
        "conditions": conditions,
    }


def recovery(native, nocurv, irls):
    """Log-ratio recovery R; None when no headroom (denominator<=0)."""
    if native is None or nocurv is None or irls is None:
        return None
    if native <= 0 or nocurv <= 0 or irls <= 0:
        return None
    denom = np.log(native / irls)
    if denom <= 0:
        return None
    return float(np.log(native / nocurv) / denom)


def aggregate(rows):
    """Aggregate per-series condition rows into paper-style summary.

    ``rows``: list of dicts with ``group``, ``series`` and the six
    condition dicts.  Returns per-group geometric-mean ATE per
    condition, ATE change native->nocurv (%), and objective
    recovery >= 0.7 counts for losses A and B.
    """
    groups = {}
    for row in rows:
        groups.setdefault(row["group"], []).append(row)
    summary = {}
    for group, grows in groups.items():
        entry = {"n_series": len(grows)}
        for cond in ("A_native", "A_nocurv", "A_irls",
                     "B_native", "B_nocurv", "B_irls"):
            ates = [r["conditions"][cond]["ate_m"] for r in grows
                    if r["conditions"][cond]["ate_m"]]
            entry[f"gm_ate_{cond}"] = (
                float(np.exp(np.mean(np.log(ates)))) if ates else None)
            entry[f"n_ate_{cond}"] = len(ates)
        for loss in ("A", "B"):
            gm_nat = entry[f"gm_ate_{loss}_native"]
            gm_nc = entry[f"gm_ate_{loss}_nocurv"]
            entry[f"ate_change_pct_{loss}"] = (
                100.0 * (gm_nc / gm_nat - 1.0)
                if gm_nat and gm_nc else None)
            recs = []
            for r in grows:
                c = r["conditions"]
                recs.append(recovery(
                    c[f"{loss}_native"][f"objective_{loss}"],
                    c[f"{loss}_nocurv"][f"objective_{loss}"],
                    c[f"{loss}_irls"][f"objective_{loss}"]))
            eligible = [x for x in recs if x is not None]
            entry[f"recovery_obj_{loss}_eligible"] = len(eligible)
            entry[f"recovery_obj_{loss}_ge_0.7"] = int(
                sum(1 for x in eligible if x >= 0.7))
        summary[group] = entry
    return summary
