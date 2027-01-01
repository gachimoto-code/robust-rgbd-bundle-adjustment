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
from .paper_frontend import (
    PaperFrontendConfig,
    SuperPointLightGlueAdapter,
    build_tracks,
    load_track_cache,
    save_track_cache,
    verify_weights,
)
from .paper_pipeline import aggregate, recovery, run_paper_series
from .paper_series import (
    ALL_SERIES,
    BONN_ALL,
    ICL_ALL,
    SERIES_SETS,
    TUM_ALL,
    select_entries,
)
from .pipeline import build_problem, run_sequence
from .sparse_direct import solve_sparse_direct

__all__ = [
    "ALL_SERIES",
    "BONN_ALL",
    "ICL_ALL",
    "INTRINSICS_PRESETS",
    "SERIES_SETS",
    "TUM_ALL",
    "PaperFrontendConfig",
    "SuperPointLightGlueAdapter",
    "aggregate",
    "build_tracks",
    "load_track_cache",
    "recovery",
    "run_paper_series",
    "save_track_cache",
    "verify_weights",
    "RGBDBundleAdjustment",
    "RGBDDataset",
    "ate",
    "build_problem",
    "huber_gradient",
    "huber_no_curvature",
    "huber_objective",
    "run_sequence",
    "select_entries",
    "solve_sparse_direct",
    "stagnation_diagnostic",
    "umeyama_se3",
]
