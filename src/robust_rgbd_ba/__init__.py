"""Robust RGB-D bundle adjustment with no-curvature Huber."""
from .ba import RGBDBundleAdjustment
from .dataset import INTRINSICS_PRESETS, RGBDDataset
from .evaluate import ate, umeyama_se3
from .loss import (
    huber_gradient,
    huber_no_curvature,
    huber_objective,
    stagnation_diagnostic,
)
from .pipeline import build_problem, run_sequence

__all__ = [
    "INTRINSICS_PRESETS",
    "RGBDBundleAdjustment",
    "RGBDDataset",
    "ate",
    "build_problem",
    "huber_gradient",
    "huber_no_curvature",
    "huber_objective",
    "run_sequence",
    "stagnation_diagnostic",
    "umeyama_se3",
]
