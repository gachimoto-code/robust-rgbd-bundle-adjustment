"""All-series registry tests (TUM 47 + Bonn 26 + ICL-NUIM 8 = 81)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robust_rgbd_ba.dataset import INTRINSICS_PRESETS, RGBDDataset  # noqa: E402
from robust_rgbd_ba.paper_pipeline import aggregate  # noqa: E402
from robust_rgbd_ba.paper_series import (  # noqa: E402
    ALL_SERIES,
    BONN_ALL,
    ICL_ALL,
    PAPER45,
    SERIES_SETS,
    TUM_ALL,
    load_dataset,
    select_entries,
)

ROOT = Path(__file__).resolve().parents[1]


def test_registry_counts_and_no_duplicates():
    assert len(PAPER45) == 45
    assert len(TUM_ALL) == 47
    assert len(BONN_ALL) == 26
    assert len(ICL_ALL) == 8
    assert len(ALL_SERIES) == 81
    assert {k: len(v) for k, v in SERIES_SETS.items()} == {
        "paper45": 45, "tum": 47, "bonn": 26, "icl": 8, "all": 81}
    for entries in (TUM_ALL, BONN_ALL, ICL_ALL, ALL_SERIES):
        names = [e["name"] for e in entries]
        dirs = [e["directory"] for e in entries]
        assert len(set(names)) == len(names)
        assert len(set(dirs)) == len(dirs)
    # TUM camera split fr1/fr2/fr3 = 9/18/20.
    assert sum(e["name"].startswith("fr1_") for e in TUM_ALL) == 9
    assert sum(e["name"].startswith("fr2_") for e in TUM_ALL) == 18
    assert sum(e["name"].startswith("fr3_") for e in TUM_ALL) == 20
    # Bonn static pair included; ICL living/office kt0-3.
    assert {"bonn_static", "bonn_static_close_far"} <= {
        e["name"] for e in BONN_ALL}
    assert {e["name"] for e in ICL_ALL} == {
        f"icl_{scene}_kt{i}" for scene in ("lr", "of")
        for i in range(4)}


def test_intrinsics_and_loader_flags():
    for entry in ALL_SERIES:
        intr = entry["intrinsics"]
        assert intr is not None
        assert intr["fx"] > 0 and intr["fy"] != 0
        assert 0 < intr["cx"] < 640 and 0 < intr["cy"] < 480
        assert entry["depth_scale"] == 5000.0
    # Official ICL-NUIM fy is negative.
    assert all(e["intrinsics"]["fy"] == -480.0 for e in ICL_ALL)
    assert INTRINSICS_PRESETS["icl-nuim"]["fy"] == -480.0
    # Bonn GT correction on for Bonn only.
    assert all(e["bonn_gt_transform"] for e in BONN_ALL)
    assert not any(e["bonn_gt_transform"]
                   for e in TUM_ALL + ICL_ALL)
    # Per-camera TUM intrinsics.
    by_name = {e["name"]: e for e in TUM_ALL}
    assert by_name["fr1_desk"]["intrinsics"]["fx"] == 517.3
    assert by_name["fr2_desk"]["intrinsics"]["fx"] == 520.9
    assert by_name["fr3_teddy"]["intrinsics"]["fx"] == 535.4


def test_select_entries_aliases_and_unknown():
    assert [e["name"] for e in select_entries()] == [
        e["name"] for e in PAPER45]
    assert [e["name"] for e in select_entries(
        "all", "fr1desk,bonn_static,icl_of_kt3")] == [
        "fr1_desk", "bonn_static", "icl_of_kt3"]
    assert [e["name"] for e in select_entries(
        "paper45", "fr1_desk")] == ["fr1desk"]
    assert [e["name"] for e in select_entries(
        "tum", "fr3_nostructure_texture_near")] == [
        "fr3_nostructure_texture_near_withloop"]
    for bad in (("all", "no_such_series"), ("nope", None)):
        try:
            select_entries(*bad)
        except KeyError:
            pass
        else:
            raise AssertionError(f"expected KeyError for {bad}")


def test_cli_list_selection():
    out = subprocess.run(
        [sys.executable, "examples/reproduce_paper.py",
         "--set", "all", "--list"],
        cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert "set=all n=81" in out
    assert "bonn_static\trgbd_bonn_static" in out
    out = subprocess.run(
        [sys.executable, "examples/reproduce_paper.py", "--list"],
        cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert "set=paper45 n=45" in out


def test_aggregate_groups_for_all_set():
    cond = {name: {"ate_m": ate, "objective_A": obj,
                   "objective_B": obj}
            for name, ate, obj in [
                ("A_native", 0.10, 100.0), ("A_nocurv", 0.05, 10.0),
                ("A_irls", 0.05, 10.0), ("B_native", 0.10, 100.0),
                ("B_nocurv", 0.05, 10.0), ("B_irls", 0.05, 10.0)]}
    rows = [{"group": g, "series": g, "conditions": cond}
            for g in ("tum47", "bonn26", "icl8")]
    summary = aggregate(rows)
    assert {g: summary[g]["n_series"] for g in summary} == {
        "tum47": 1, "bonn26": 1, "icl8": 1}


def test_missing_depth_file_is_absent_depth(tmp_path=None):
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "rgbd_bonn_static"
        (root / "rgb").mkdir(parents=True)
        (root / "depth").mkdir()
        Image.fromarray(
            np.zeros((4, 6, 3), dtype=np.uint8)).save(
                root / "rgb" / "0.png")
        # depth/0.png deliberately missing (Bonn static archive).
        (root / "rgb.txt").write_text("0.0 rgb/0.png\n")
        (root / "depth.txt").write_text("0.0 depth/0.png\n")
        (root / "groundtruth.txt").write_text(
            "0.0 0 0 0 0 0 0 1\n")
        entry = select_entries("bonn", "bonn_static")[0]
        ds = load_dataset(td, entry)
        assert isinstance(ds, RGBDDataset)
        assert len(ds) == 1 and len(ds.gt_rows) == 1
        _, gray, depth = ds.load_frame(0)
        assert depth.shape == gray.shape
        assert not depth.any()
