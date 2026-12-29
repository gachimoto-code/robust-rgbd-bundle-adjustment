# Reproducing the evaluation

This document describes how to run the paper's procedure —
including the frontend that produced the correspondences — on
**all 81 ground-truth sequences** of TUM RGB-D (47), Bonn RGB-D
Dynamic (26) and ICL-NUIM (8), which is the standard denominator
of this code. This evaluation has been run internally on all
81 sequences (486/486 conditions, no failures); the aggregate
and per-sequence results are in
[results/all81-2026-12-29.md](results/all81-2026-12-29.md) and
[results/all81-2026-12-29-summary.csv](results/all81-2026-12-29-summary.csv).
Geometric-mean ATE over all 81 sequences went from 0.05239 m
(native) to 0.04678 m (no-curvature) for loss A (−10.72%,
IRLS 0.04667 m, lower ATE on 52/81 sequences) and from
0.05260 m to 0.04739 m for loss B (−9.90%, IRLS 0.04738 m,
lower ATE on 53/81 sequences).

## What is and is not in this repository

The paper frontend is **SuperPoint + LightGlue** (offline,
stride-5 keyframes). LightGlue is Apache-2.0, but the SuperPoint
implementation and weights are under a restrictive licence
(academic / non-profit, non-commercial research). Therefore this
repository contains **no SuperPoint code, no weights, and no
correspondence caches generated from them**. Instead it contains:

- the exact frozen frontend configuration
  (`PaperFrontendConfig`: SuperPoint `max_num_keypoints=2048`,
  lags 1/2/3/5, loop candidates every 3rd keyframe at lag ≥ 15
  with ≥ 80 mutual-NN matches, top 5; pair kept with ≥ 30 matches
  and ≥ 30 PnP RANSAC inliers at 2 px; tracks of length ≥ 3);
- an adapter (`SuperPointLightGlueAdapter`) over **your own**
  torch + LightGlue installation that verifies the weight files
  **you** obtained against the recorded SHA-256 hashes and never
  downloads anything;
- all downstream code: track building, VO initial poses, local BA
  (window 15, step 5, separated Huber 8 px / 2), global BA
  (≤ 4000 tracks, budget `max_nfev=130`, losses A/B ×
  native / no-curvature / IRLS), ATE, recovery scores, aggregation;
- sequence registries (`paper_series`): `TUM_ALL` (47),
  `BONN_ALL` (26) and `ICL_ALL` (8), 81 in total (`ALL_SERIES`),
  with the intrinsics recorded in the original configs;
- a track-cache format (`.npz`: `obs` = [track, kf, u, v, z],
  `stats` JSON) so you can cache your own generated tracks
  locally. **Do not redistribute such caches** — they are
  generated from a restrictively licensed model.

The classical Harris frontend in `frontend.py`/`pipeline.py` is a
separate, weight-free demo pipeline. It is **not** the paper
frontend and will not reproduce the paper's ATE values.

## Safety / licence check before installing anything

External code and weights are involved. Before installing or
running them, check for yourself:

- **Provenance**: LightGlue from `github.com/cvg/LightGlue`,
  pinned at commit `5a650c444718caffc2669dc0094cde908f42dd73`
  (the commit used for the paper); weights from its official
  `v0.1_arxiv` release (URLs and SHA-256 below).
- **Licence**: LightGlue Apache-2.0; SuperPoint restrictive
  (non-commercial research). If your use is commercial, stop —
  this reproduction path is not licensed for you.
- **Execution / network / files**: installing runs setup code
  from those projects; the adapter itself performs no network
  access and reads only the dataset, the weight files, and the
  optional local cache directory.

## Steps

1. **Environment** (paper: Python 3.12, NumPy 2.5.4, SciPy 1.17.1,
   torch 2.15.0+cpu):

   ```bash
   pip install -e .
   pip install torch torchvision   # build for your platform
   pip install -r requirements-paper.txt
   ```

2. **Weights** — obtain them yourself from the official release
   and place them in `~/.cache/torch/hub/checkpoints/`:

   | file | source | bytes | SHA-256 |
   |---|---|---:|---|
   | `superpoint_v1.pth` | github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_v1.pth | 5,206,086 | `52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e` |
   | `superpoint_lightglue_v0-1_arxiv.pth` | github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_lightglue.pth | 47,500,279 | `6ff7040d0a497fc6639337946d7538dae07428c18f77a067a0b5a960e7cc551a` |

   The adapter verifies both hashes before use and reports
   `matches_recorded` per file.

3. **Datasets** — download from the official distributions and
   lay out sequence directories under one root, using the
   directory names in the registry (`--list` prints them):
   TUM RGB-D (cvg.cit.tum.de), Bonn RGB-D Dynamic
   (ipb.uni-bonn.de), ICL-NUIM (doc.ic.ac.uk; TUM-format PNGs,
   living room `living_room_traj<N>_frei_png`, office
   `traj<N>_frei_png`). Each sequence
   is TUM format (`rgb.txt`, `depth.txt`, `groundtruth.txt`,
   `rgb/`, `depth/`; depth scale 5000 for TUM/Bonn/ICL-NUIM).
   Bonn ground truth is corrected with the dataset's published
   transform (`bonn_gt_transform`, on for Bonn entries).
   ICL-NUIM intrinsics use the official `fy = -480.0`. The
   official `bonn_static` archive lacks 906 depth files; the
   loader treats those frames as absent depth and keeps the
   sequence in the denominator. TUM validation sequences have no
   public ground truth and are not in `TUM_ALL`.

4. **Run**:

   ```bash
   python examples/reproduce_paper.py \
       --data-root data \
       --weights-dir ~/.cache/torch/hub/checkpoints \
       --cache-dir cache/all81 \
       --out results-all.csv
   ```

   `--set` selects the denominator: `all` (default, 81), `tum`
   (47), `bonn` (26) or `icl` (8); `--list` prints the selected
   registry without needing data or weights, and
   `--only fr1_desk,bonn_static,icl_of_kt3` runs a subset by
   canonical series name. Progress is printed as done/total with
   elapsed time and an ETA from measured throughput. Output:
   per-series × condition CSV (ATE, objective A/B, nfev, status,
   optimality) plus `results-all.csv.summary.json` with
   per-group geometric-mean ATE, native→no-curvature change (%),
   and objective-recovery ≥ 0.7 counts. For `--set all` the
   summary carries the per-dataset groups (`tum47`, `bonn26`,
   `icl8`), an overall `all81` group, and a `_set` record of the
   selected/completed denominator.

## Expected agreement and notes

- Denominator: the standard denominator of this code is all 81
  ground-truth sequences (`tum`/`bonn`/`icl`/`all` = 47/26/8/81).
  Report results on that denominator.
- ICL-NUIM intrinsics keep the official `fy = -480.0`.
- In the internal all-81 run, `icl_lr_kt2` used an existing
  track graph equivalent to keyframe stride 10, while the other
  seven ICL-NUIM sequences used stride 5.
- The official `bonn_static` archive lacks some depth files
  (see step 3 above); the sequence stays in the denominator.
- Objective recovery ≥ 0.7 held on 81/81 sequences for loss A
  and 80/80 for loss B; the loss-B denominator excludes one
  sequence whose native objective was already at or below the
  IRLS objective, where the recovery ratio is undefined.

## Verification status

The adapter protocol, track building, cache IO, six global
conditions, recovery and aggregation are covered by
`tests/test_paper_frontend.py` with a synthetic fake adapter
(no weights needed).

The real SuperPoint–LightGlue path was executed on
29 December 2026 on an Apple MacBook Air (M5, 32 GB; macOS
26.6.2, Python 3.12.16, torch 2.16.0 CPU, OpenCV 5.1.0.95,
NumPy 2.5.5, SciPy 1.18.1) for one sequence, `fr1_desk`
(613 frames, 120 keyframes, 634 pairs, 5,421 tracks, no VO
failures). Both weight files matched the recorded SHA-256
hashes.

The full 81-sequence evaluation (486/486 conditions, no
failures) was run internally on 29 December 2026, split across
a GMKtec EVO-X2 (SciPy 1.17.1) and an Apple MacBook Air M5
(SciPy 1.18.1); note the SciPy version difference between the
two machines. Aggregate and per-sequence results are in
[results/all81-2026-12-29.md](results/all81-2026-12-29.md) and
[results/all81-2026-12-29-summary.csv](results/all81-2026-12-29-summary.csv).
Reproducing it with this package requires your own datasets
and licensed weights, as described above.
