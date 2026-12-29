"""Robust RGB-D bundle adjustment with no-curvature Huber."""
from .ba import RGBDBundleAdjustment
from .loss import (
    huber_gradient,
    huber_no_curvature,
    huber_objective,
    stagnation_diagnostic,
)

__all__ = [
    "RGBDBundleAdjustment",
    "huber_gradient",
    "huber_no_curvature",
    "huber_objective",
    "stagnation_diagnostic",
]
