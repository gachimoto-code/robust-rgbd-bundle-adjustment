"""Sequence registries: TUM/Bonn/ICL-NUIM all ground-truth series.

The standard denominator of this package is 80 ground-truth
sequences of TUM RGB-D (47), Bonn RGB-D Dynamic (25) and ICL-NUIM
(8): ``TUM_ALL`` / ``BONN_ALL`` / ``ICL_ALL``, combined as
``ALL_SERIES``.  The TUM validation sequences, whose ground truth
is withheld by the benchmark, are not included.  Bonn includes
its 24 dynamic sequences plus ``bonn_static_close_far``; the
official ``bonn_static`` archive lacks 906 depth files and its
initialization ATE (1.7147 m) is an order of magnitude larger
than that of the other sequences, so ``bonn_static`` is excluded
from the standard denominator (it remains selectable explicitly
via ``--only bonn_static``).  All sequences, including
``icl_lr_kt2``, use keyframe stride 5.  ICL-NUIM is living-room ``lr kt0``--``kt3`` plus
office ``of kt0``--``kt3`` (TUM-format PNGs, depth scale 5000,
official ``fy = -480.0``).

Dataset bodies are not bundled.  ``source`` names the official
distribution; see REPRODUCING.md for acquisition.
"""

_BONN = dict(fx=542.822841, fy=542.57687, cx=315.59352, cy=237.756098)
_FR1 = dict(fx=517.3, fy=516.5, cx=318.6, cy=255.3)
_FR2 = dict(fx=520.9, fy=521.0, cx=325.1, cy=249.7)
_FR3 = dict(fx=535.4, fy=539.2, cx=320.1, cy=247.6)
_ICL = dict(fx=481.2, fy=-480.0, cx=319.5, cy=239.5)


_DATASET_BY_SOURCE = {}


def _s(name, group, directory, intr, source, bonn_gt=False,
       dataset=None, depth_scale=5000.0):
    if dataset is None:
        dataset = _DATASET_BY_SOURCE.get(source, group)
    return {
        "name": name, "group": group, "directory": directory,
        "intrinsics": intr, "source": source,
        "bonn_gt_transform": bonn_gt,
        "dataset": dataset, "depth_scale": float(depth_scale),
    }


_TUM = "TUM RGB-D (cvg.cit.tum.de)"
_BONN_SRC = "Bonn RGB-D Dynamic (ipb.uni-bonn.de)"
_ICL_SRC = "ICL-NUIM (imperial.ac.uk)"
_DATASET_BY_SOURCE.update({
    _TUM: "tum", _BONN_SRC: "bonn", _ICL_SRC: "icl",
})

# ---------------------------------------------------------------------
# Ground-truth sequences of TUM RGB-D (47), Bonn RGB-D Dynamic
# (25) and ICL-NUIM (8), 80 in total.  Canonical names are the
# fr1_desk style used by --only.
# ---------------------------------------------------------------------

_TUM_ALL_SPEC = [
    # freiburg1 (9)
    ("fr1_360", "freiburg1_360", _FR1),
    ("fr1_desk", "freiburg1_desk", _FR1),
    ("fr1_desk2", "freiburg1_desk2", _FR1),
    ("fr1_floor", "freiburg1_floor", _FR1),
    ("fr1_plant", "freiburg1_plant", _FR1),
    ("fr1_room", "freiburg1_room", _FR1),
    ("fr1_rpy", "freiburg1_rpy", _FR1),
    ("fr1_teddy", "freiburg1_teddy", _FR1),
    ("fr1_xyz", "freiburg1_xyz", _FR1),
    # freiburg2 (18)
    ("fr2_360_hemisphere", "freiburg2_360_hemisphere", _FR2),
    ("fr2_360_kidnap", "freiburg2_360_kidnap", _FR2),
    ("fr2_coke", "freiburg2_coke", _FR2),
    ("fr2_desk", "freiburg2_desk", _FR2),
    ("fr2_desk_with_person", "freiburg2_desk_with_person", _FR2),
    ("fr2_dishes", "freiburg2_dishes", _FR2),
    ("fr2_flowerbouquet", "freiburg2_flowerbouquet", _FR2),
    ("fr2_flowerbouquet_brownbackground",
     "freiburg2_flowerbouquet_brownbackground", _FR2),
    ("fr2_large_no_loop", "freiburg2_large_no_loop", _FR2),
    ("fr2_large_with_loop", "freiburg2_large_with_loop", _FR2),
    ("fr2_metallic_sphere", "freiburg2_metallic_sphere", _FR2),
    ("fr2_metallic_sphere2", "freiburg2_metallic_sphere2", _FR2),
    ("fr2_pioneer_360", "freiburg2_pioneer_360", _FR2),
    ("fr2_pioneer_slam", "freiburg2_pioneer_slam", _FR2),
    ("fr2_pioneer_slam2", "freiburg2_pioneer_slam2", _FR2),
    ("fr2_pioneer_slam3", "freiburg2_pioneer_slam3", _FR2),
    ("fr2_rpy", "freiburg2_rpy", _FR2),
    ("fr2_xyz", "freiburg2_xyz", _FR2),
    # freiburg3 (20)
    ("fr3_cabinet", "freiburg3_cabinet", _FR3),
    ("fr3_large_cabinet", "freiburg3_large_cabinet", _FR3),
    ("fr3_long_office_household",
     "freiburg3_long_office_household", _FR3),
    ("fr3_nostructure_notexture_far",
     "freiburg3_nostructure_notexture_far", _FR3),
    ("fr3_nostructure_notexture_near_withloop",
     "freiburg3_nostructure_notexture_near_withloop", _FR3),
    ("fr3_nostructure_texture_far",
     "freiburg3_nostructure_texture_far", _FR3),
    ("fr3_nostructure_texture_near_withloop",
     "freiburg3_nostructure_texture_near_withloop", _FR3),
    ("fr3_sitting_halfsphere", "freiburg3_sitting_halfsphere", _FR3),
    ("fr3_sitting_rpy", "freiburg3_sitting_rpy", _FR3),
    ("fr3_sitting_static", "freiburg3_sitting_static", _FR3),
    ("fr3_sitting_xyz", "freiburg3_sitting_xyz", _FR3),
    ("fr3_structure_notexture_far",
     "freiburg3_structure_notexture_far", _FR3),
    ("fr3_structure_notexture_near",
     "freiburg3_structure_notexture_near", _FR3),
    ("fr3_structure_texture_far",
     "freiburg3_structure_texture_far", _FR3),
    ("fr3_structure_texture_near",
     "freiburg3_structure_texture_near", _FR3),
    ("fr3_teddy", "freiburg3_teddy", _FR3),
    ("fr3_walking_halfsphere", "freiburg3_walking_halfsphere", _FR3),
    ("fr3_walking_rpy", "freiburg3_walking_rpy", _FR3),
    ("fr3_walking_static", "freiburg3_walking_static", _FR3),
    ("fr3_walking_xyz", "freiburg3_walking_xyz", _FR3),
]

TUM_ALL = [
    _s(name, "tum47", f"rgbd_dataset_{suffix}", intr, _TUM,
       dataset="tum")
    for name, suffix, intr in _TUM_ALL_SPEC
]

_BONN_ALL_NAMES = [
    "balloon", "balloon2", "balloon_tracking", "balloon_tracking2",
    "crowd", "crowd2", "crowd3",
    "kidnapping_box", "kidnapping_box2",
    "moving_nonobstructing_box", "moving_nonobstructing_box2",
    "moving_obstructing_box", "moving_obstructing_box2",
    "person_tracking", "person_tracking2",
    "placing_nonobstructing_box", "placing_nonobstructing_box2",
    "placing_nonobstructing_box3", "placing_obstructing_box",
    "removing_nonobstructing_box", "removing_nonobstructing_box2",
    "removing_obstructing_box",
    "synchronous", "synchronous2",
    "static_close_far",
]

# Excluded from the standard denominator (906 missing depth files
# in the official archive); still selectable via --only.
_BONN_EXCLUDED_NAMES = ["static"]

BONN_ALL = [
    _s(f"bonn_{name}", "bonn25", f"rgbd_bonn_{name}", _BONN,
       _BONN_SRC, True, dataset="bonn")
    for name in _BONN_ALL_NAMES
]

BONN_EXCLUDED = [
    _s(f"bonn_{name}", "bonn_excluded", f"rgbd_bonn_{name}", _BONN,
       _BONN_SRC, True, dataset="bonn")
    for name in _BONN_EXCLUDED_NAMES
]

ICL_ALL = [
    _s(f"icl_lr_kt{i}", "icl8", f"living_room_traj{i}_frei_png",
       _ICL, _ICL_SRC, dataset="icl")
    for i in range(4)
] + [
    # Official office archives extract to traj<N>_frei_png.
    _s(f"icl_of_kt{i}", "icl8", f"traj{i}_frei_png",
       _ICL, _ICL_SRC, dataset="icl")
    for i in range(4)
]

ALL_SERIES = TUM_ALL + BONN_ALL + ICL_ALL

SERIES_SETS = {
    "tum": TUM_ALL,
    "bonn": BONN_ALL,
    "icl": ICL_ALL,
    "all": ALL_SERIES,
}

def select_entries(set_name="all", only=None):
    """Entries of a named set, optionally filtered by ``only``.

    ``only`` is a comma-separated string (or iterable) of
    canonical series names (e.g. ``fr1_desk``).  Unknown names
    raise ``KeyError`` instead of silently selecting nothing.
    """
    if set_name not in SERIES_SETS:
        raise KeyError(
            f"unknown series set {set_name!r}; "
            f"choose from {sorted(SERIES_SETS)}")
    entries = SERIES_SETS[set_name]
    if not only:
        return list(entries)
    if isinstance(only, str):
        wanted = [w.strip() for w in only.split(",") if w.strip()]
    else:
        wanted = list(only)
    by_name = {entry["name"]: entry for entry in entries}
    # Excluded sequences stay reachable by explicit name only.
    for entry in BONN_EXCLUDED:
        by_name.setdefault(entry["name"], entry)
    selected, unknown = [], []
    for name in wanted:
        entry = by_name.get(name)
        if entry is None:
            unknown.append(name)
        elif entry not in selected:
            selected.append(entry)
    if unknown:
        raise KeyError(
            f"unknown series in set {set_name!r}: {unknown}")
    return selected


def series_by_name(name, set_name="all"):
    return select_entries(set_name, [name])[0]


def load_dataset(data_root, entry):
    """Open a registry sequence under ``data_root`` as RGBDDataset."""
    from pathlib import Path

    from .dataset import RGBDDataset

    directory = Path(data_root) / entry["directory"]
    return RGBDDataset(
        directory, intrinsics=entry["intrinsics"],
        depth_scale=entry.get("depth_scale", 5000.0),
        bonn_gt_transform=entry["bonn_gt_transform"])
