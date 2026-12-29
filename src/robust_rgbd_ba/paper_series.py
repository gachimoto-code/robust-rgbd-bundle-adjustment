"""Sequence registries: the paper 45 and TUM/Bonn/ICL-NUIM all.

``dev34``: TUM fr1/fr2/fr3, ICL-NUIM, Bonn dynamic (the
development set of the paper).  ``conf11``: ETH3D, Bonn, OpenLORIS
market/home (the held-out confirmation set).  Intrinsics are the
values recorded in the original research configs; note
``icl_lr_kt2`` was run with ``fy = -480.0`` exactly as recorded
there, and is kept verbatim for reproduction.

Dataset bodies are not bundled.  ``source`` names the official
distribution; see REPRODUCING.md for acquisition.

Denominators are kept distinct and must not be mixed:

- ``PAPER45``: the paper's 45 sequences (34 + 11, including ETH3D
  and OpenLORIS confirmation sequences).
- ``TUM_ALL`` (47), ``BONN_ALL`` (26) and ``ICL_ALL`` (8): every
  ground-truth sequence of those three datasets, 81 in total
  (``ALL_SERIES``).  The TUM validation sequences, whose ground
  truth is withheld by the benchmark, are not included.  Bonn
  includes its 24 dynamic plus 2 static sequences; the official
  ``bonn_static`` archive is known to lack 906 depth files, which
  the loader treats as absent depth rather than dropping the
  sequence.  ICL-NUIM is living-room ``lr kt0``--``kt3`` plus
  office ``of kt0``--``kt3`` (TUM-format PNGs, depth scale 5000,
  official ``fy = -480.0``).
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
_ETH3D = "ETH3D SLAM (eth3d.net)"
_OPENLORIS = "OpenLORIS-Scene (lifelong-robotic-vision.github.io)"
_DATASET_BY_SOURCE.update({
    _TUM: "tum", _BONN_SRC: "bonn", _ICL_SRC: "icl",
    _ETH3D: "eth3d", _OPENLORIS: "openloris",
})

DEV34 = [
    _s("fr1desk", "dev34", "rgbd_dataset_freiburg1_desk", _FR1, _TUM),
    _s("icl_lr_kt2", "dev34", "living_room_traj2_frei_png", _ICL,
       _ICL_SRC),
    _s("fr3sitting", "dev34", "rgbd_dataset_freiburg3_sitting_xyz",
       _FR3, _TUM),
    _s("fr3walking", "dev34", "rgbd_dataset_freiburg3_walking_xyz",
       _FR3, _TUM),
    _s("bonn_balloon_tracking", "dev34", "rgbd_bonn_balloon_tracking",
       _BONN, _BONN_SRC, True),
    _s("bonn_person_tracking", "dev34", "rgbd_bonn_person_tracking",
       _BONN, _BONN_SRC, True),
    _s("fr1desk2", "dev34", "rgbd_dataset_freiburg1_desk2", _FR1, _TUM),
    _s("fr1floor", "dev34", "rgbd_dataset_freiburg1_floor", _FR1, _TUM),
    _s("fr1plant", "dev34", "rgbd_dataset_freiburg1_plant", _FR1, _TUM),
    _s("fr1room", "dev34", "rgbd_dataset_freiburg1_room", _FR1, _TUM),
    _s("fr1teddy", "dev34", "rgbd_dataset_freiburg1_teddy", _FR1, _TUM),
    _s("fr1xyz", "dev34", "rgbd_dataset_freiburg1_xyz", _FR1, _TUM),
    _s("fr2desk", "dev34", "rgbd_dataset_freiburg2_desk", _FR2, _TUM),
    _s("fr2desk_with_person", "dev34",
       "rgbd_dataset_freiburg2_desk_with_person", _FR2, _TUM),
    _s("fr2dishes", "dev34", "rgbd_dataset_freiburg2_dishes", _FR2,
       _TUM),
    _s("fr2flowerbouquet", "dev34",
       "rgbd_dataset_freiburg2_flowerbouquet", _FR2, _TUM),
    _s("fr2flowerbouquet_brownbg", "dev34",
       "rgbd_dataset_freiburg2_flowerbouquet_brownbackground", _FR2,
       _TUM),
    _s("fr2metallic_sphere", "dev34",
       "rgbd_dataset_freiburg2_metallic_sphere", _FR2, _TUM),
    _s("fr2rpy", "dev34", "rgbd_dataset_freiburg2_rpy", _FR2, _TUM),
    _s("fr2xyz", "dev34", "rgbd_dataset_freiburg2_xyz", _FR2, _TUM),
    _s("fr3large_cabinet", "dev34",
       "rgbd_dataset_freiburg3_large_cabinet", _FR3, _TUM),
    _s("fr3long_office_household", "dev34",
       "rgbd_dataset_freiburg3_long_office_household", _FR3, _TUM),
    _s("fr3nostructure_texture_near", "dev34",
       "rgbd_dataset_freiburg3_nostructure_texture_near_withloop",
       _FR3, _TUM),
    _s("fr3sitting_static", "dev34",
       "rgbd_dataset_freiburg3_sitting_static", _FR3, _TUM),
    _s("fr3structure_texture_far", "dev34",
       "rgbd_dataset_freiburg3_structure_texture_far", _FR3, _TUM),
    _s("bonn_balloon", "dev34", "rgbd_bonn_balloon", _BONN,
       _BONN_SRC, True),
    _s("bonn_balloon2", "dev34", "rgbd_bonn_balloon2", _BONN,
       _BONN_SRC, True),
    _s("bonn_crowd2", "dev34", "rgbd_bonn_crowd2", _BONN,
       _BONN_SRC, True),
    _s("bonn_crowd3", "dev34", "rgbd_bonn_crowd3", _BONN,
       _BONN_SRC, True),
    _s("bonn_kidnapping_box2", "dev34", "rgbd_bonn_kidnapping_box2",
       _BONN, _BONN_SRC, True),
    _s("bonn_moving_nonobstructing_box", "dev34",
       "rgbd_bonn_moving_nonobstructing_box", _BONN, _BONN_SRC, True),
    _s("bonn_placing_nonobstructing_box", "dev34",
       "rgbd_bonn_placing_nonobstructing_box", _BONN, _BONN_SRC, True),
    _s("bonn_synchronous2", "dev34", "rgbd_bonn_synchronous2", _BONN,
       _BONN_SRC, True),
    _s("bonn_static_close_far", "dev34", "rgbd_bonn_static_close_far",
       _BONN, _BONN_SRC, True),
]

# ETH3D intrinsics come from each sequence's calibration.txt in the
# original code; OpenLORIS likewise from its calibration files.
# ``intrinsics=None`` means: read calibration.txt (fx fy cx cy ...)
# from the sequence directory.
CONF11 = [
    _s("desk_3", "conf11", "desk_3", None, _ETH3D),
    _s("sofa_1", "conf11", "sofa_1", None, _ETH3D),
    _s("plant_scene_2", "conf11", "plant_scene_2", None, _ETH3D),
    _s("motion_1", "conf11", "motion_1", None, _ETH3D),
    _s("planar_2", "conf11", "planar_2", None, _ETH3D),
    _s("ceiling_1", "conf11", "ceiling_1", None, _ETH3D),
    _s("reflective_1", "conf11", "reflective_1", None, _ETH3D),
    _s("bonn_moving_obstructing_box2", "conf11",
       "rgbd_bonn_moving_obstructing_box2", _BONN, _BONN_SRC, True),
    _s("bonn_person_tracking2", "conf11",
       "rgbd_bonn_person_tracking2", _BONN, _BONN_SRC, True),
    _s("market1-3", "conf11", "market1-3", None, _OPENLORIS),
    _s("home1-1", "conf11", "home1-1", None, _OPENLORIS),
]

PAPER45 = DEV34 + CONF11


# ---------------------------------------------------------------------
# All ground-truth sequences of TUM RGB-D (47), Bonn RGB-D Dynamic
# (26) and ICL-NUIM (8).  Names follow the internal all-81 registry
# (fr1_desk style); paper45 names such as fr1desk are accepted as
# aliases by select_entries().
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
    "static", "static_close_far",
]

BONN_ALL = [
    _s(f"bonn_{name}", "bonn26", f"rgbd_bonn_{name}", _BONN,
       _BONN_SRC, True, dataset="bonn")
    for name in _BONN_ALL_NAMES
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
    "paper45": PAPER45,
    "tum": TUM_ALL,
    "bonn": BONN_ALL,
    "icl": ICL_ALL,
    "all": ALL_SERIES,
}

# Aliases accepted by --only in addition to canonical names: the
# paper45 short names (same directory) and two internal all-81
# spellings.
_ALIASES = {
    "fr2_flowerbouquet_brownbg":
        "fr2_flowerbouquet_brownbackground",
    "fr3_nostructure_texture_near":
        "fr3_nostructure_texture_near_withloop",
}
for _paper in PAPER45:
    for _entry in ALL_SERIES:
        if _paper["directory"] == _entry["directory"]:
            _ALIASES.setdefault(_paper["name"], _entry["name"])
            _ALIASES.setdefault(_entry["name"], _paper["name"])


def select_entries(set_name="paper45", only=None):
    """Entries of a named set, optionally filtered by ``only``.

    ``only`` is a comma-separated string (or iterable) of series
    names; paper45 short names and directory names are accepted as
    aliases.  Unknown names raise ``KeyError`` instead of silently
    selecting nothing.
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
    by_key = {}
    for entry in entries:
        by_key[entry["name"]] = entry
        by_key[entry["directory"]] = entry
    selected, unknown = [], []
    for name in wanted:
        entry = by_key.get(name) or by_key.get(_ALIASES.get(name))
        if entry is None:
            unknown.append(name)
        elif entry not in selected:
            selected.append(entry)
    if unknown:
        raise KeyError(
            f"unknown series in set {set_name!r}: {unknown}")
    return selected


def series_by_name(name, set_name="paper45"):
    return select_entries(set_name, [name])[0]


def load_dataset(data_root, entry):
    """Open a registry sequence under ``data_root`` as RGBDDataset."""
    from pathlib import Path

    from .dataset import RGBDDataset

    directory = Path(data_root) / entry["directory"]
    intr = entry["intrinsics"]
    if intr is None:
        calib = (directory / "calibration.txt").read_text().split()
        fx, fy, cx, cy = (float(v) for v in calib[:4])
        intr = dict(fx=fx, fy=fy, cx=cx, cy=cy)
    return RGBDDataset(
        directory, intrinsics=intr,
        depth_scale=entry.get("depth_scale", 5000.0),
        bonn_gt_transform=entry["bonn_gt_transform"])
