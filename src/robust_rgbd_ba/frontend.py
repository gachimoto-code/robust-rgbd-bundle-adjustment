"""A small classical feature frontend (NumPy/SciPy only).

Harris corners + normalised intensity-patch descriptors + mutual
nearest-neighbour matching with a ratio test.  This is intentionally
simple and dependency-free: it exists so the dataset -> bundle
adjustment -> ATE pipeline runs end to end without any learned model
weights.  It is *not* the frontend used for the paper's numbers
(those correspondences came from a learned matcher); expect a
different, generally worse, absolute ATE.  The native-vs-no-curvature
comparison is unaffected in kind: both losses see identical
correspondences, initialisation and budget.
"""
import numpy as np
from scipy import ndimage


def detect_corners(gray, max_features=1500, border=12,
                   grid_cols=8, grid_rows=6):
    """Harris corners with grid-balanced selection.

    Returns ``(pts, scores)`` with ``pts`` an ``(N, 2)`` float array
    of ``(u, v)`` pixel coordinates.
    """
    img = ndimage.gaussian_filter(gray, 1.0)
    gy, gx = np.gradient(img)
    sxx = ndimage.gaussian_filter(gx * gx, 1.5)
    syy = ndimage.gaussian_filter(gy * gy, 1.5)
    sxy = ndimage.gaussian_filter(gx * gy, 1.5)
    det = sxx * syy - sxy * sxy
    trace = sxx + syy
    response = det - 0.04 * trace * trace
    # local maxima in a 5x5 neighbourhood
    local_max = ndimage.maximum_filter(response, size=5)
    cand = (response == local_max) & (response > 0.0005 * response.max())
    cand[:border], cand[-border:] = False, False
    cand[:, :border], cand[:, -border:] = False, False
    ys, xs = np.nonzero(cand)
    scores = response[ys, xs]
    if len(xs) == 0:
        return np.zeros((0, 2)), np.zeros(0)
    # grid-balanced cap: strongest corners per cell first
    h, w = gray.shape
    cell_x = np.minimum(xs * grid_cols // w, grid_cols - 1)
    cell_y = np.minimum(ys * grid_rows // h, grid_rows - 1)
    per_cell = max(1, max_features // (grid_cols * grid_rows))
    keep = []
    order = np.argsort(-scores)
    counts = {}
    for i in order:
        key = (cell_y[i], cell_x[i])
        if counts.get(key, 0) >= per_cell:
            continue
        counts[key] = counts.get(key, 0) + 1
        keep.append(i)
        if len(keep) >= max_features:
            break
    keep = np.array(keep)
    xs_k, ys_k = xs[keep], ys[keep]
    # subpixel refinement: parabola fit to the response in x and y
    def _offset(c, lo, hi):
        denom = lo - 2 * c + hi
        return np.where(np.abs(denom) > 1e-12,
                        np.clip(0.5 * (lo - hi) / np.where(
                            np.abs(denom) > 1e-12, denom, 1.0),
                            -0.5, 0.5), 0.0)
    dx = _offset(response[ys_k, xs_k], response[ys_k, xs_k - 1],
                 response[ys_k, xs_k + 1])
    dy = _offset(response[ys_k, xs_k], response[ys_k - 1, xs_k],
                 response[ys_k + 1, xs_k])
    pts = np.stack([xs_k + dx, ys_k + dy], axis=1)
    return pts, scores[keep]


def patch_descriptors(gray, pts, radius=8):
    """Gradient-orientation histogram descriptors (SIFT-style, no
    dominant-orientation assignment: keyframe baselines are small).

    A ``2*radius`` patch is split into 4x4 cells; each cell collects
    an 8-bin orientation histogram weighted by gradient magnitude and
    a Gaussian window.  The 128-d vector is unit-normalised, clipped
    at 0.2 and renormalised, as in SIFT.
    """
    img = ndimage.gaussian_filter(gray, 1.0)
    gy, gx = np.gradient(img)
    mag = np.hypot(gx, gy)
    # orientation bin in [0, 8)
    ang = (np.arctan2(gy, gx) + np.pi) / (2 * np.pi) * 8.0
    offsets = np.arange(-radius, radius)
    oy, ox = np.meshgrid(offsets, offsets, indexing="ij")
    sample_u = pts[:, 0:1] + ox.ravel()[None]
    sample_v = pts[:, 1:2] + oy.ravel()[None]
    m = ndimage.map_coordinates(mag, [sample_v, sample_u],
                                order=1, mode="nearest")
    a = ndimage.map_coordinates(ang, [sample_v, sample_u],
                                order=0, mode="nearest")
    # Gaussian window over the patch
    w = np.exp(-(ox.ravel() ** 2 + oy.ravel() ** 2)
               / (2 * (radius / 2) ** 2))
    m = m * w[None]
    cell = radius // 2
    cell_x = np.minimum((ox.ravel() + radius) // cell, 3)
    cell_y = np.minimum((oy.ravel() + radius) // cell, 3)
    bin_idx = (cell_y * 4 + cell_x) * 8  # (patch,) base index
    desc = np.zeros((len(pts), 128))
    a_bin = np.minimum(a.astype(int), 7)
    np.add.at(desc, (np.repeat(np.arange(len(pts)), a.shape[1]),
                     (bin_idx[None] + a_bin).ravel()), m.ravel())
    norm = np.linalg.norm(desc, axis=1, keepdims=True)
    desc = np.minimum(desc / np.maximum(norm, 1e-12), 0.2)
    norm = np.linalg.norm(desc, axis=1, keepdims=True)
    return desc / np.maximum(norm, 1e-12)


def extract(gray, max_features=1500):
    pts, _ = detect_corners(gray, max_features=max_features)
    if len(pts) == 0:
        return pts, np.zeros((0, 128))
    return pts, patch_descriptors(gray, pts)


def match_mutual(desc_a, desc_b, ratio=0.85, max_dist=0.9):
    """Mutual nearest neighbours with a Lowe-style ratio test.

    Descriptors are unit-norm, so distance is ``sqrt(2 - 2 corr)``.
    Returns ``(idx_a, idx_b, dist)`` index arrays.
    """
    if len(desc_a) == 0 or len(desc_b) == 0:
        return (np.zeros(0, int), np.zeros(0, int), np.zeros(0))
    sim = desc_a @ desc_b.T
    dist = np.sqrt(np.maximum(2.0 - 2.0 * sim, 0.0))
    best_b = np.argmin(dist, axis=1)
    best_a = np.argmin(dist, axis=0)
    # second-best distance in b for the ratio test
    part = np.partition(dist, 1, axis=1)
    d1, d2 = part[:, 0], part[:, 1]
    idx_a = np.arange(len(desc_a))
    ok = (best_a[best_b] == idx_a) & (d1 < ratio * d2) & (d1 < max_dist)
    return idx_a[ok], best_b[ok], d1[ok]
