"""Command line: run a TUM-format sequence end to end.

Example (TUM RGB-D freiburg1_desk)::

    robust-rgbd-ba data/rgbd_dataset_freiburg1_desk --preset freiburg1

Prints a JSON summary with ATE for the initial poses and for BA with
native Huber (curvature correction on) and no-curvature Huber, under
identical correspondences, initialisation and budget.
"""
import argparse
import json
import sys

from .dataset import INTRINSICS_PRESETS, RGBDDataset
from .pipeline import run_sequence


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="robust-rgbd-ba",
        description="RGB-D bundle adjustment on a TUM-format sequence: "
                    "dataset loading, matching, BA, ATE.")
    p.add_argument("directory", help="sequence directory "
                   "(rgb.txt / depth.txt / groundtruth.txt)")
    p.add_argument("--preset", default="freiburg1",
                   choices=sorted(INTRINSICS_PRESETS),
                   help="intrinsics preset (default: freiburg1)")
    p.add_argument("--fx", type=float)
    p.add_argument("--fy", type=float)
    p.add_argument("--cx", type=float)
    p.add_argument("--cy", type=float)
    p.add_argument("--depth-scale", type=float, default=5000.0)
    p.add_argument("--bonn-gt-transform", action="store_true",
                   help="apply the Bonn ground-truth frame correction")
    p.add_argument("--stride", type=int, default=5,
                   help="keyframe stride in frames (default: 5)")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--max-features", type=int, default=1500)
    p.add_argument("--max-landmarks", type=int, default=4000)
    p.add_argument("--loss", choices=["huber", "no_curvature", "both"],
                   default="both")
    p.add_argument("--f-scale", type=float, default=2.0)
    p.add_argument("--max-nfev", type=int, default=130)
    args = p.parse_args(argv)

    intrinsics = args.preset
    if None not in (args.fx, args.fy, args.cx, args.cy):
        intrinsics = dict(fx=args.fx, fy=args.fy, cx=args.cx, cy=args.cy)
    dataset = RGBDDataset(args.directory, intrinsics=intrinsics,
                          depth_scale=args.depth_scale,
                          bonn_gt_transform=args.bonn_gt_transform)
    losses = ("huber", "no_curvature") if args.loss == "both" \
        else (args.loss,)
    summary = run_sequence(
        dataset, stride=args.stride, max_frames=args.max_frames,
        losses=losses, f_scale=args.f_scale, max_nfev=args.max_nfev,
        max_features=args.max_features,
        max_landmarks=args.max_landmarks)
    out = {k: v for k, v in summary.items()
           if k not in ("poses", "timestamps")}
    json.dump(out, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
