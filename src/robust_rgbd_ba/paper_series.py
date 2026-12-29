"""The 45 sequences of the paper (34 + 11), as a registry.

``dev34``: TUM fr1/fr2/fr3, ICL-NUIM, Bonn dynamic (the
development set of the paper).  ``conf11``: ETH3D, Bonn, OpenLORIS
market/home (the held-out confirmation set).  Intrinsics are the
values recorded in the original research configs; note
``icl_lr_kt2`` was run with ``fy = -480.0`` exactly as recorded
there, and is kept verbatim for reproduction.

Dataset bodies are not bundled.  ``source`` names the official
distribution; see REPRODUCING.md for acquisition.  This registry is
the 45-sequence version of the paper; any later all-sequence
re-measurement is a different denominator and must not be mixed
with these numbers.
"""

_BONN = dict(fx=542.822841, fy=542.57687, cx=315.59352, cy=237.756098)
_FR1 = dict(fx=517.3, fy=516.5, cx=318.6, cy=255.3)
_FR2 = dict(fx=520.9, fy=521.0, cx=325.1, cy=249.7)
_FR3 = dict(fx=535.4, fy=539.2, cx=320.1, cy=247.6)
_ICL = dict(fx=481.2, fy=-480.0, cx=319.5, cy=239.5)


def _s(name, group, directory, intr, source, bonn_gt=False):
    return {
        "name": name, "group": group, "directory": directory,
        "intrinsics": intr, "source": source,
        "bonn_gt_transform": bonn_gt,
    }


_TUM = "TUM RGB-D (cvg.cit.tum.de)"
_BONN_SRC = "Bonn RGB-D Dynamic (ipb.uni-bonn.de)"
_ICL_SRC = "ICL-NUIM (imperial.ac.uk)"
_ETH3D = "ETH3D SLAM (eth3d.net)"
_OPENLORIS = "OpenLORIS-Scene (lifelong-robotic-vision.github.io)"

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


def series_by_name(name):
    for s in PAPER45:
        if s["name"] == name:
            return s
    raise KeyError(f"unknown paper series {name!r}")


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
        bonn_gt_transform=entry["bonn_gt_transform"])
