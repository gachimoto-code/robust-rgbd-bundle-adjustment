"""Paper frontend: SuperPoint--LightGlue tracks (adapter, no weights).

This is the frontend that produced the correspondences for the
paper's numbers, reconstructed from the original research code
(``build_tracks65`` / ``stage83_conf11.prepare`` in the private
research repository):

- keyframes every 5 frames (stride 5);
- SuperPoint extraction, ``max_num_keypoints=2048`` (all other
  SuperPoint/LightGlue settings at the pinned LightGlue defaults);
- LightGlue matching for keyframe lags 1, 2, 3, 5, plus loop
  candidates: every 3rd keyframe against earlier every-3rd
  keyframes at lag >= 15 whose mutual-nearest-neighbour descriptor
  matches number >= 80, top 5 by that count;
- a pair is used only with >= 30 LightGlue matches and >= 30 PnP
  RANSAC inliers (OpenCV ``solvePnPRansac``, ITERATIVE, 200
  iterations, 2 px, confidence 0.999, RNG seed 0);
- tracks are union-find components over inlier matches, kept when
  length >= 3 with at most one observation per keyframe.

Licence: LightGlue is Apache-2.0, but the SuperPoint implementation
and weights are under a restrictive licence (academic / non-profit
non-commercial research).  Therefore **no SuperPoint code, weights,
or generated correspondence cache is bundled with this package**.
:class:`SuperPointLightGlueAdapter` imports ``torch``/``lightglue``
lazily from the user's own installation and verifies the weight
files the user obtained from the official LightGlue release against
the recorded SHA-256 hashes.  It never downloads anything.

Any object with ``extract(gray) -> (keypoints, descriptors, state)``
and ``match(state_a, state_b) -> (idx_a, idx_b)`` can be used as the
adapter (see the tests for a synthetic fake), which is also how the
track-building logic is tested without the learned weights.
"""
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

# Pinned upstream versions used for the paper (recorded in the
# research repository's REPRODUCIBILITY.md).  The user installs
# these themselves; see REPRODUCING.md.
LIGHTGLUE_GIT = "https://github.com/cvg/LightGlue.git"
LIGHTGLUE_COMMIT = "5a650c444718caffc2669dc0094cde908f42dd73"
WEIGHTS = {
    "superpoint_v1.pth": {
        "url": "https://github.com/cvg/LightGlue/releases/download/"
               "v0.1_arxiv/superpoint_v1.pth",
        "size_bytes": 5206086,
        "sha256": "52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c"
                  "8ca0d69db12c40e",
    },
    "superpoint_lightglue_v0-1_arxiv.pth": {
        "url": "https://github.com/cvg/LightGlue/releases/download/"
               "v0.1_arxiv/superpoint_lightglue.pth",
        "size_bytes": 47500279,
        "sha256": "6ff7040d0a497fc6639337946d7538dae07428c18f77a067a"
                  "0b5a960e7cc551a",
    },
}


@dataclass(frozen=True)
class PaperFrontendConfig:
    """Frozen frontend settings of the paper."""

    keyframe_stride: int = 5
    superpoint_max_keypoints: int = 2048
    lags: tuple = (1, 2, 3, 5)
    loop_node_step: int = 3
    loop_min_lag: int = 15
    loop_min_mutual_nn: int = 80
    loop_top_k: int = 5
    min_matches: int = 30
    min_pnp_inliers: int = 30
    pnp_iterations: int = 200
    pnp_reproj_error_px: float = 2.0
    pnp_confidence: float = 0.999
    seed: int = 0
    min_track_length: int = 3

    def fingerprint(self):
        blob = json.dumps(asdict(self), sort_keys=True,
                          default=list).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_weights(weights_dir):
    """Verify user-supplied weight files against recorded hashes.

    Returns a dict of per-file records.  Raises ``FileNotFoundError``
    with acquisition instructions when a file is missing; never
    downloads anything.
    """
    weights_dir = Path(weights_dir)
    records = {}
    for name, spec in WEIGHTS.items():
        path = weights_dir / name
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Obtain it yourself from the "
                f"official LightGlue release ({spec['url']}), check "
                f"the SuperPoint licence terms, and place it in "
                f"{weights_dir}/. This package does not bundle or "
                f"download SuperPoint weights.")
        digest = sha256_file(path)
        records[name] = {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": digest,
            "matches_recorded": digest == spec["sha256"],
        }
    return records


class SuperPointLightGlueAdapter:
    """Adapter over the user's own torch + lightglue installation.

    ``weights_dir`` must contain the two files in :data:`WEIGHTS`
    (verified by hash) and should be the torch hub checkpoints
    directory (``~/.cache/torch/hub/checkpoints`` by default),
    which is where the pinned LightGlue looks for them; with the
    files already present it does not download.  Construction
    imports torch/lightglue; if they are absent, an
    ``ImportError`` explains what to install.
    """

    def __init__(self, weights_dir, config=PaperFrontendConfig(),
                 device="cpu"):
        self.config = config
        self.weight_records = verify_weights(weights_dir)
        try:
            import torch
            from lightglue import LightGlue, SuperPoint
        except ImportError as e:
            raise ImportError(
                "torch and lightglue are required for the paper "
                "frontend and are not dependencies of this package. "
                f"Install LightGlue pinned at {LIGHTGLUE_COMMIT} "
                f"from {LIGHTGLUE_GIT} (see REPRODUCING.md), after "
                "checking the SuperPoint licence for your use."
            ) from e
        self._torch = torch
        self.device = device
        # LightGlue resolves checkpoints from the torch hub cache;
        # point TORCH_HOME at the parent of weights_dir when the
        # caller gave a non-default location, so no download occurs.
        import os
        weights_dir = Path(weights_dir).expanduser()
        if weights_dir.name == "checkpoints" and \
                weights_dir.parent.name == "hub":
            os.environ.setdefault(
                "TORCH_HOME", str(weights_dir.parent.parent))
        self.extractor = SuperPoint(
            max_num_keypoints=config.superpoint_max_keypoints,
        ).eval().to(device)
        self.matcher = LightGlue(
            features="superpoint").eval().to(device)
        for module in (self.extractor, self.matcher):
            for p in module.parameters():
                p.requires_grad_(False)

    def extract(self, gray):
        """Gray image (H, W) float -> (keypoints, descriptors, state)."""
        from lightglue.utils import rbd
        torch = self._torch
        img = torch.from_numpy(
            np.asarray(gray, dtype=np.float32) / 255.0
        )[None, None].to(self.device)
        with torch.no_grad():
            feats = self.extractor.extract(img)
        r = rbd(feats)
        kps = r["keypoints"].cpu().numpy().astype(np.float64)
        desc = r["descriptors"].cpu().numpy().astype(np.float32)
        return kps, desc, feats

    def match(self, state_a, state_b):
        from lightglue.utils import rbd
        torch = self._torch
        with torch.no_grad():
            m = self.matcher({"image0": state_a, "image1": state_b})
        matches = rbd(m)["matches"].cpu().numpy()
        if len(matches) == 0:
            return (np.zeros(0, dtype=int), np.zeros(0, dtype=int))
        return matches[:, 0].astype(int), matches[:, 1].astype(int)


def mutual_nn(desc_a, desc_b):
    """Mutual nearest neighbours between descriptor sets.

    Returns ``(idx_a, idx_b)``.  Used for loop-candidate scoring,
    as in the original code.
    """
    if len(desc_a) == 0 or len(desc_b) == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    # descriptors are L2-normalised by SuperPoint; cosine via dot
    sim = desc_a @ desc_b.T
    best_b = np.argmax(sim, axis=1)
    best_a = np.argmax(sim, axis=0)
    idx_a = np.arange(len(desc_a))
    keep = best_a[best_b] == idx_a
    return idx_a[keep], best_b[keep]


def pnp_inliers(dataset, pts3d_src, pts2d_dst, config):
    """PnP RANSAC inlier indices, or ``None`` (paper settings).

    Requires OpenCV (``opencv-python-headless``), an optional
    dependency of the paper frontend only.
    """
    if len(pts3d_src) < config.min_pnp_inliers:
        return None
    try:
        import cv2
    except ImportError as e:
        raise ImportError(
            "opencv-python-headless is required for PnP RANSAC in "
            "the paper frontend (see REPRODUCING.md).") from e
    K = np.array([[dataset.fx, 0, dataset.cx],
                  [0, dataset.fy, dataset.cy],
                  [0, 0, 1]], dtype=np.float64)
    cv2.setRNGSeed(config.seed)
    try:
        ok, _, _, inl = cv2.solvePnPRansac(
            np.asarray(pts3d_src, dtype=np.float64),
            np.asarray(pts2d_dst, dtype=np.float64), K, None,
            iterationsCount=config.pnp_iterations,
            reprojectionError=config.pnp_reproj_error_px,
            confidence=config.pnp_confidence,
            flags=cv2.SOLVEPNP_ITERATIVE)
    except cv2.error:
        return None
    if not ok or inl is None:
        return None
    return inl.ravel()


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


def candidate_pairs(n_keyframes, descriptors, config):
    """Lag pairs + loop candidates, exactly as the original code."""
    pairs = []
    for lag in config.lags:
        pairs += [(i, i + lag) for i in range(n_keyframes - lag)]
    loop_nodes = list(range(0, n_keyframes, config.loop_node_step))
    for bi, b in enumerate(loop_nodes):
        cands = []
        for a in loop_nodes[:bi]:
            if b - a < config.loop_min_lag:
                continue
            ia, _ = mutual_nn(descriptors[a], descriptors[b])
            if len(ia) >= config.loop_min_mutual_nn:
                cands.append((len(ia), a))
        cands.sort(reverse=True)
        pairs += [(a, b) for _, a in cands[:config.loop_top_k]]
    return pairs


def build_tracks(dataset, keyframe_indices, adapter,
                 config=PaperFrontendConfig(), progress=None):
    """Build paper tracks for one sequence.

    Returns ``(tracks, stats)`` where each track is a list of
    ``(keyframe_pos, u, v, depth_m)`` sorted by keyframe position;
    depth is 0 when absent/invalid at that observation.
    """
    n = len(keyframe_indices)
    kps, descs, states, depths = {}, {}, {}, {}
    for pos, idx in enumerate(keyframe_indices):
        _, gray, depth = dataset.load_frame(idx)
        k, d, state = adapter.extract(gray)
        kps[pos], descs[pos], states[pos], depths[pos] = k, d, state, depth
        if progress and (pos + 1) % 50 == 0:
            progress(f"extract {pos + 1}/{n}")
    pairs = candidate_pairs(n, descs, config)
    dsu = _UnionFind()
    n_pairs_used = 0
    for pi, (a, b) in enumerate(pairs):
        ia, ib = adapter.match(states[a], states[b])
        if len(ia) < config.min_matches:
            continue
        p3_a, va = dataset.backproject(kps[a][ia], depths[a])
        inl = pnp_inliers(dataset, p3_a[va], kps[b][ib][va], config)
        if inl is None or len(inl) < config.min_pnp_inliers:
            continue
        n_pairs_used += 1
        keep = np.where(va)[0][inl]
        for k in keep:
            dsu.union((a, int(ia[k])), (b, int(ib[k])))
        if progress and (pi + 1) % 200 == 0:
            progress(f"match {pi + 1}/{len(pairs)}")
    groups = {}
    for node in list(dsu.parent):
        groups.setdefault(dsu.find(node), []).append(node)
    tracks = []
    for nodes in groups.values():
        if len(nodes) < config.min_track_length:
            continue
        kfs = [nd[0] for nd in nodes]
        if len(set(kfs)) != len(kfs):
            continue
        obs = []
        for pos, kpi in sorted(nodes):
            u, v = kps[pos][kpi]
            z = float(dataset.depth_at(np.array([[u, v]]),
                                       depths[pos])[0])
            obs.append((pos, float(u), float(v), z if z > 0.1 else 0.0))
        tracks.append(obs)
    lens = np.array([len(t) for t in tracks]) if tracks else np.zeros(0)
    spans = (np.array([t[-1][0] - t[0][0] for t in tracks])
             if tracks else np.zeros(0))
    stats = {
        "n_keyframes": n,
        "n_pairs_tried": len(pairs),
        "n_pairs_used": n_pairs_used,
        "n_tracks": len(tracks),
        "track_len_mean": float(lens.mean()) if len(lens) else 0.0,
        "track_len_max": int(lens.max()) if len(lens) else 0,
        "n_tracks_span_ge15": int((spans >= 15).sum()),
        "n_obs": int(lens.sum()),
        "config_fingerprint": config.fingerprint(),
    }
    return tracks, stats


# -- correspondence cache IO -----------------------------------------
# Format: .npz with obs (M, 5) float64 [track_id, kf_pos, u, v, z]
# and stats (JSON string).  A cache generated with SuperPoint is a
# generated cache of a restrictively licensed model: keep it local,
# do not redistribute it with this package.

def save_track_cache(path, tracks, stats):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    obs = np.array([[tid, o[0], o[1], o[2], o[3]]
                    for tid, t in enumerate(tracks) for o in t],
                   dtype=np.float64).reshape(-1, 5)
    np.savez_compressed(path, obs=obs, stats=json.dumps(stats))
    return path


def load_track_cache(path):
    d = np.load(path)
    obs = d["obs"]
    tracks = []
    if len(obs):
        for tid in range(int(obs[:, 0].max()) + 1):
            rows = obs[obs[:, 0] == tid]
            tracks.append([(int(r[1]), r[2], r[3], r[4]) for r in rows])
    return tracks, json.loads(str(d["stats"]))
