import numpy as np
from PIL import Image

from robust_rgbd_ba import RGBDDataset, ate, run_sequence, umeyama_se3
from robust_rgbd_ba.frontend import extract, match_mutual


def _write_sequence(root, n_frames=12, size=(240, 320)):
    """Synthetic TUM-format sequence: textured plane, camera moving
    sideways, constant depth, matching ground truth."""
    rng = np.random.default_rng(0)
    h, w = size
    texture = rng.integers(0, 256, (h, w + 4 * n_frames)).astype(np.uint8)
    (root / "rgb").mkdir(parents=True)
    (root / "depth").mkdir()
    rgb_lines, depth_lines, gt_lines = [], [], []
    fx = 300.0
    for i in range(n_frames):
        ts = 1000.0 + i / 30.0
        img = texture[:, 2 * i:2 * i + w]
        Image.fromarray(img).save(root / "rgb" / f"{i}.png")
        depth = np.full((h, w), 10000, dtype=np.uint16)  # 2 m
        Image.fromarray(depth).save(root / "depth" / f"{i}.png")
        rgb_lines.append(f"{ts:.6f} rgb/{i}.png")
        depth_lines.append(f"{ts:.6f} depth/{i}.png")
        # image shifts left by 2 px/frame at z=2 m -> camera moves +x
        gt_lines.append(f"{ts:.6f} {2.0 * 2 * i / fx:.6f} 0 0 0 0 0 1")
    (root / "rgb.txt").write_text("\n".join(rgb_lines) + "\n")
    (root / "depth.txt").write_text("\n".join(depth_lines) + "\n")
    (root / "groundtruth.txt").write_text("\n".join(gt_lines) + "\n")
    return dict(fx=fx, fy=fx, cx=w / 2, cy=h / 2)


def test_dataset_loading_and_gt(tmp_path):
    intr = _write_sequence(tmp_path)
    ds = RGBDDataset(tmp_path, intrinsics=intr)
    assert len(ds) == 12
    ts, gray, depth = ds.load_frame(0)
    assert gray.shape == (240, 320)
    assert np.allclose(depth, 2.0)
    T, dt = ds.gt_pose_nearest(ts)
    assert T is not None and abs(dt) < 1e-6


def test_frontend_matches_shifted_image(tmp_path):
    _write_sequence(tmp_path)
    ds = RGBDDataset(tmp_path, intrinsics=dict(fx=300, fy=300,
                                               cx=160, cy=120))
    _, g0, _ = ds.load_frame(0)
    _, g1, _ = ds.load_frame(1)
    p0, d0 = extract(g0)
    p1, d1 = extract(g1)
    ia, ib, _ = match_mutual(d0, d1)
    assert len(ia) > 50
    shift = np.median(p1[ib] - p0[ia], axis=0)
    assert abs(shift[0] + 2.0) < 0.6 and abs(shift[1]) < 0.6


def test_ate_zero_for_ground_truth(tmp_path):
    intr = _write_sequence(tmp_path)
    ds = RGBDDataset(tmp_path, intrinsics=intr)
    ts = ds.timestamps(range(len(ds)))
    poses = np.array([ds.gt_pose_nearest(t)[0] for t in ts])
    summary = ate(ds, ts, poses)
    assert summary["ate_rmse_m"] < 1e-9


def test_umeyama_recovers_rigid_transform():
    rng = np.random.default_rng(1)
    src = rng.standard_normal((20, 3))
    R_true, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(R_true) < 0:
        R_true[:, 0] *= -1
    dst = (R_true @ src.T).T + np.array([1.0, -2.0, 0.5])
    R, t = umeyama_se3(src, dst)
    assert np.allclose(R, R_true, atol=1e-10)
    assert np.allclose(t, [1.0, -2.0, 0.5], atol=1e-10)


def test_run_sequence_end_to_end(tmp_path):
    intr = _write_sequence(tmp_path)
    ds = RGBDDataset(tmp_path, intrinsics=intr)
    summary = run_sequence(ds, stride=2, max_features=800)
    assert summary["n_keyframes"] == 7  # stride 2 + last frame
    assert summary["n_landmarks"] > 50
    for loss in ("huber", "no_curvature"):
        result = summary["results"][loss]
        assert result["ate"] is not None
        assert result["ate"]["ate_rmse_m"] < 0.05
