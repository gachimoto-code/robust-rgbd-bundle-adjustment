"""TUM-format RGB-D dataset loading.

Reads a sequence directory in the TUM RGB-D format used by the TUM
RGB-D, Bonn RGB-D Dynamic and ICL-NUIM datasets::

    sequence/
        rgb.txt            # timestamp path
        depth.txt          # timestamp path
        groundtruth.txt    # timestamp tx ty tz qx qy qz qw
        rgb/  depth/       # PNG images

``associated.txt`` (``rgb_ts rgb_path depth_ts depth_path``), when
present, takes precedence over nearest-timestamp association of
``rgb.txt``/``depth.txt``.  Depth images are 16-bit PNGs converted to
metres with ``depth / depth_scale`` (5000 for TUM/Bonn/ICL-NUIM).

Only NumPy and Pillow are used for image IO.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

# Official calibration values published by each dataset.
INTRINSICS_PRESETS = {
    # TUM RGB-D freiburg1 / freiburg2 / freiburg3
    "freiburg1": dict(fx=517.3, fy=516.5, cx=318.6, cy=255.3),
    "freiburg2": dict(fx=520.9, fy=521.0, cx=325.1, cy=249.7),
    "freiburg3": dict(fx=535.4, fy=539.2, cx=320.1, cy=247.6),
    # Bonn RGB-D Dynamic
    "bonn": dict(fx=542.822841, fy=542.57687, cx=315.59352, cy=237.756098),
    # ICL-NUIM (synthetic, 640x480)
    # Official ICL-NUIM K has fy < 0; projections need the sign.
    "icl-nuim": dict(fx=481.2, fy=-480.0, cx=319.5, cy=239.5),
}


def quat_to_R(qx, qy, qz, qw):
    n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw),
         2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz),
         2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw),
         1 - 2 * (qx * qx + qy * qy)],
    ])


def make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


@dataclass
class RGBDDataset:
    """A TUM-format RGB-D sequence.

    Parameters
    ----------
    directory : str or Path
        Sequence directory containing ``rgb.txt`` etc.
    intrinsics : dict or str
        ``dict(fx=..., fy=..., cx=..., cy=...)`` or a preset name from
        :data:`INTRINSICS_PRESETS`.
    depth_scale : float
        Stored depth value per metre (5000 for TUM/Bonn/ICL-NUIM).
    assoc_max_dt_s : float
        Maximum |rgb_ts - depth_ts| for association.
    bonn_gt_transform : bool
        Apply the Bonn RGB-D Dynamic ground-truth correction
        (motion-capture marker frame to camera frame) published by
        the dataset.  Only for Bonn sequences.
    """

    directory: Path
    intrinsics: object = "freiburg1"
    depth_scale: float = 5000.0
    assoc_max_dt_s: float = 0.02
    bonn_gt_transform: bool = False
    _cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.directory = Path(self.directory)
        if isinstance(self.intrinsics, str):
            if self.intrinsics not in INTRINSICS_PRESETS:
                raise ValueError(
                    f"unknown intrinsics preset {self.intrinsics!r}; "
                    f"choose from {sorted(INTRINSICS_PRESETS)} or pass a dict")
            intr = INTRINSICS_PRESETS[self.intrinsics]
        else:
            intr = dict(self.intrinsics)
        self.fx, self.fy = float(intr["fx"]), float(intr["fy"])
        self.cx, self.cy = float(intr["cx"]), float(intr["cy"])
        self.assoc = self._load_associations()
        if not self.assoc:
            raise ValueError(f"no rgb/depth associations in {self.directory}")
        self.gt_rows = self._load_groundtruth()
        self.gt_ts = np.array([r[0] for r in self.gt_rows])

    def __len__(self):
        return len(self.assoc)

    # -- file lists ---------------------------------------------------
    def _load_list(self, name):
        rows = []
        for line in (self.directory / name).read_text().splitlines():
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            rows.append((float(parts[0]), parts[1]))
        return rows

    def _load_associations(self):
        assoc_file = self.directory / "associated.txt"
        if assoc_file.exists():
            rows = []
            for line in assoc_file.read_text().splitlines():
                if line.startswith("#") or not line.strip():
                    continue
                p = line.split()
                if len(p) >= 4:
                    rows.append((float(p[0]), p[1], float(p[2]), p[3]))
            if rows:
                return rows
        rgb = self._load_list("rgb.txt")
        depth = self._load_list("depth.txt")
        depth_ts = np.array([d[0] for d in depth])
        assoc = []
        for ts, path in rgb:
            i = int(np.argmin(np.abs(depth_ts - ts)))
            if abs(depth_ts[i] - ts) < self.assoc_max_dt_s:
                assoc.append((ts, path, depth[i][0], depth[i][1]))
        return assoc

    def _load_groundtruth(self):
        gt_file = self.directory / "groundtruth.txt"
        if not gt_file.exists():
            return []
        rows = []
        for line in gt_file.read_text().splitlines():
            if line.startswith("#") or not line.strip():
                continue
            v = [float(x) for x in line.split()]
            if len(v) < 8:
                continue
            rows.append((v[0], make_T(quat_to_R(v[4], v[5], v[6], v[7]),
                                      v[1:4])))
        if self.bonn_gt_transform and rows:
            # Bonn RGB-D Dynamic: groundtruth.txt is in the motion
            # capture marker frame; the dataset page gives the ROS
            # axis correction T_ROS and marker-to-sensor calibration
            # T_m, with T_cam = T_ROS^-1 T_gt T_ROS T_m.
            T_ROS = np.array([[-1, 0, 0, 0], [0, 0, 1, 0],
                              [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)
            T_m = np.array([
                [1.0157, 0.1828, -0.2389, 0.0113],
                [0.0009, -0.8431, -0.6413, -0.0098],
                [-0.3009, 0.6147, -0.8085, 0.0111],
                [0, 0, 0, 1]], dtype=float)
            rows = [(ts, np.linalg.inv(T_ROS) @ T @ T_ROS @ T_m)
                    for ts, T in rows]
        return rows

    # -- frames -------------------------------------------------------
    def load_frame(self, idx):
        """Return ``(timestamp, gray float image, depth in metres)``."""
        if idx in self._cache:
            return self._cache[idx]
        ts, rgb_path, _, depth_path = self.assoc[idx]
        gray = np.asarray(
            Image.open(self.directory / rgb_path).convert("L"),
            dtype=np.float64)
        depth_file = self.directory / depth_path
        if depth_file.exists():
            depth = np.asarray(Image.open(depth_file),
                               dtype=np.float64) / self.depth_scale
        else:
            # Some official archives lack depth files (Bonn static:
            # 906 missing).  Treat as absent depth (0), keeping the
            # frame and its ground truth instead of failing.
            depth = np.zeros_like(gray)
        frame = (ts, gray, depth)
        if len(self._cache) > 8:
            self._cache.clear()
        self._cache[idx] = frame
        return frame

    def timestamps(self, indices):
        return np.array([self.assoc[i][0] for i in indices])

    def backproject(self, pts, depth_m):
        """Pixel points + depth image -> camera points and validity."""
        h, w = depth_m.shape
        xi = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
        z = depth_m[yi, xi]
        valid = z > 0.1
        x = (pts[:, 0] - self.cx) * z / self.fx
        y = (pts[:, 1] - self.cy) * z / self.fy
        return np.stack([x, y, z], axis=1), valid

    def depth_at(self, pts, depth_m):
        h, w = depth_m.shape
        xi = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
        return depth_m[yi, xi]

    def gt_pose_nearest(self, ts, max_dt=0.02):
        """Nearest ground-truth pose within ``max_dt`` seconds."""
        if not len(self.gt_ts):
            return None, None
        i = int(np.argmin(np.abs(self.gt_ts - ts)))
        if abs(self.gt_ts[i] - ts) <= max_dt:
            return self.gt_rows[i][1], float(self.gt_ts[i] - ts)
        return None, None
