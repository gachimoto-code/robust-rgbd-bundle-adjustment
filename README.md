# Robust RGB-D Bundle Adjustment

**Avoiding optimization stagnation in robust RGB-D bundle adjustment:
no-curvature Huber with TRF–LSMR.**

Curvature correction on, optimization stalls; curvature correction
off, the stall disappears and trajectory accuracy improves overall.

## What this is

SciPy's `least_squares(loss="huber")` applies the Triggs curvature
correction: it passes the loss second derivative `rho''` into the
robust-loss transform. For Huber, the curvature factor
`q = rho' + 2 z rho''` is identically zero in the linear region, so
the transform divides by a floor-clamped `sqrt(q)` and inflates the
transformed residual to order `c / sqrt(eps)`. With the iterative
LSMR trust-region solver, the relative stopping test can then be
satisfied before any useful iteration — optimization stagnates far
from the optimum, even though the loss itself is fine (an exact
linear solver reaches the optimum with the same native loss).

This package provides:

- `huber_no_curvature` — a drop-in SciPy loss callable returning the
  same `rho` and `rho'` as SciPy's Huber (objective and gradient
  unchanged) with `rho'' = 0`. This is the first-derivative,
  IRLS-style weighting that g2o/GTSAM-style backends use, expressed
  for a generic TRF–LSMR solver. Ceres likewise omits the curvature
  correction where `rho'' <= 0`, noting in its source that applying
  it "slows down the convergence of the algorithm significantly".
- `RGBDBundleAdjustment` — RGB-D bundle adjustment (reprojection +
  depth residuals, exact Jacobian, first pose fixed) solved with
  SciPy TRF–LSMR, with native Huber or no-curvature Huber.
- `stagnation_diagnostic` — clamped-residual count, transformed
  residual inflation, and `D / atol`; values `<= 1` predict LSMR
  early termination before iterating.
- `examples/synthetic_posegraph.py` — a minimal 1-D pose-graph
  reproduction (200 poses, Huber `c = 2`, budget 130) comparing
  native TRF–LSMR, no-curvature TRF–LSMR, exact-solver, dogbox,
  tightened LSMR tolerances, soft-L1, and an independent IRLS
  implementation. Raw output of the paper run is in `results/`.
- An end-to-end pipeline — dataset loading (TUM format: TUM RGB-D,
  Bonn RGB-D Dynamic, ICL-NUIM), a classical feature frontend
  (Harris corners, gradient-histogram descriptors, mutual matching),
  initial poses from 3D-3D RANSAC + reprojection refinement, track
  building, bundle adjustment, and ATE evaluation after SE(3)
  alignment — so a sequence can be run from raw files to ATE with
  no learned model weights.
- The **paper frontend** as an adapter — SuperPoint–LightGlue
  tracks (stride-5 keyframes, lags 1/2/3/5 + loop candidates, PnP
  inlier gating), VO initial poses, local BA, the six global-BA
  conditions (losses A/B × native / no-curvature / IRLS, budget
  130), sequence registries for every ground-truth sequence of
  TUM RGB-D, Bonn RGB-D Dynamic and ICL-NUIM (47 + 26 + 8 = 81),
  recovery scores and aggregation.
  SuperPoint weights are restrictively licensed, so none are
  bundled: you obtain them from the official LightGlue release
  and the adapter verifies their SHA-256. See
  [REPRODUCING.md](REPRODUCING.md).

## Results (all 81 sequences)

The full evaluation has been run internally on **all 81
ground-truth sequences** of TUM RGB-D (47), Bonn RGB-D Dynamic
(26) and ICL-NUIM (8) — 486/486 conditions (6 per sequence:
losses A/B × native / no-curvature / IRLS), no failures, budget
130, exact Jacobian, with all other conditions identical and
only the curvature correction toggled. Geometric-mean ATE (m):

| sequences | loss | native | no-curvature | IRLS | change | lower ATE |
|---|---|---:|---:|---:|---:|---:|
| all 81 | A | 0.05239 | 0.04678 | 0.04667 | −10.72% | 52/81 |
| all 81 | B | 0.05260 | 0.04739 | 0.04738 | −9.90% | 53/81 |
| TUM 47 | A | 0.06362 | 0.05707 | 0.05713 | −10.30% | 27/47 |
| Bonn 26 | A | 0.05880 | 0.05749 | 0.05694 | −2.23% | 17/26 |
| ICL-NUIM 8 | A | 0.01150 | 0.00744 | 0.00744 | −35.32% | 8/8 |

Objective recovery ≥ 0.7 on 81/81 sequences for loss A and
80/80 for loss B (one sequence is excluded from the loss-B
denominator because its native objective was already at or
below the IRLS objective, so the recovery ratio is undefined
there). Per-sequence values and run notes are in
[results/all81-2026-12-29.md](results/all81-2026-12-29.md) and
[results/all81-2026-12-29-summary.csv](results/all81-2026-12-29-summary.csv).
Reproducing the run with this package requires your own
datasets and licensed SuperPoint weights; see
[REPRODUCING.md](REPRODUCING.md). A single linear-region
residual is enough to trigger the stall in the synthetic
problem; outliers are not required.

## Usage

```python
from scipy.optimize import least_squares
from robust_rgbd_ba import huber_no_curvature

result = least_squares(
    residuals, x0, jac=jacobian,
    method="trf", tr_solver="lsmr",
    loss=huber_no_curvature, f_scale=2.0,
)
```

```python
from robust_rgbd_ba import RGBDBundleAdjustment

ba = RGBDBundleAdjustment(
    fx=..., fy=..., cx=..., cy=...,
    obs_pose=...,      # (N,) pose index per observation
    obs_landmark=...,  # (N,) landmark index per observation
    obs_uv=...,        # (N, 2) observed pixels
    obs_depth=...,     # (N,) observed depth [m], 0 = absent
)
poses, landmarks, result = ba.solve(poses_init, landmarks_init,
                                    loss="no_curvature")  # or "huber"
```

## End to end: dataset to ATE

Download a TUM RGB-D sequence, e.g. freiburg1_desk:

```bash
curl -O https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz
tar xzf rgbd_dataset_freiburg1_desk.tgz
pip install -e .
robust-rgbd-ba rgbd_dataset_freiburg1_desk --preset freiburg1
# or: python examples/run_sequence.py rgbd_dataset_freiburg1_desk --preset freiburg1
```

This prints a JSON summary: keyframes/landmarks/observations, ATE
of the initial poses, and ATE + Huber objective after BA with native
Huber and with no-curvature Huber, under identical correspondences,
initialisation and budget (`f_scale=2`, `max_nfev=130`, keyframe
stride 5). Intrinsics presets: `freiburg1`, `freiburg2`,
`freiburg3`, `bonn` (add `--bonn-gt-transform` for Bonn ground
truth), `icl-nuim`; or pass `--fx/--fy/--cx/--cy`. The same pipeline
is available in Python:

```python
from robust_rgbd_ba import RGBDDataset, run_sequence

ds = RGBDDataset("rgbd_dataset_freiburg1_desk", intrinsics="freiburg1")
summary = run_sequence(ds, stride=5)   # losses=("huber", "no_curvature")
print(summary["init"], summary["results"])
```

## Scope

Two frontends, kept distinct:

- **Classical** (Harris + gradient histograms, `pipeline.py`):
  runs with no learned weights. It is **not** the frontend used
  for the paper's numbers, so absolute ATE from it will differ
  from (and generally be worse than) the paper's. The
  native-vs-no-curvature comparison remains controlled:
  identical correspondences, initialisation and budget, only the
  curvature correction toggled.
- **Paper** (SuperPoint–LightGlue adapter, `paper_frontend.py` /
  `paper_pipeline.py`): the paper's procedure, run on all
  ground-truth sequences of TUM RGB-D (47), Bonn RGB-D Dynamic
  (26, dynamic 24 + static 2) and ICL-NUIM (8) — 81 in total,
  the standard denominator of this code — given your own
  licensed weights and datasets: `--set tum|bonn|icl|all` in
  `examples/reproduce_paper.py` (default `--set all`). See
  [REPRODUCING.md](REPRODUCING.md) for acquisition,
  licence/safety checks, commands, and the all-81 results.

No third-party model weights or generated correspondence caches
are included. You can also supply your own correspondences as
observation arrays to `RGBDBundleAdjustment` directly.

## Install / test

```bash
pip install -e .
python -m pytest tests/
python examples/synthetic_posegraph.py
```

Requires NumPy, SciPy and Pillow only.

## License

Apache License 2.0. See [LICENSE](LICENSE). This covers the
code in this repository only; third-party model weights and
datasets are not included and remain under their own licences.

## Citation

Satoshi Fujimoto, *Avoiding Optimization Stagnation in Robust RGB-D
Bundle Adjustment: No-Curvature Huber with TRF–LSMR*, preprint,
Zenodo. Concept DOI:
[10.5281/zenodo.25417351](https://doi.org/10.5281/zenodo.25417351)
(Version 2.0, 29 December 2026:
[10.5281/zenodo.25733812](https://doi.org/10.5281/zenodo.25733812)).
See `CITATION.cff`.
