#!/usr/bin/env python3
"""End-to-end example: TUM-format sequence -> BA -> ATE.

Download a sequence first, e.g. TUM RGB-D freiburg1_desk:

    curl -O https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz
    tar xzf rgbd_dataset_freiburg1_desk.tgz

Then:

    python examples/run_sequence.py rgbd_dataset_freiburg1_desk --preset freiburg1

(equivalent to the ``robust-rgbd-ba`` console script).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from robust_rgbd_ba.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
