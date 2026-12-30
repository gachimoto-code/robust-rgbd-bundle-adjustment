#!/usr/bin/env python3
"""Run the paper frontend on TUM/Bonn/ICL-NUIM all series.

Prerequisites (see REPRODUCING.md): datasets under --data-root,
your own torch + pinned LightGlue + OpenCV installation, and the
SuperPoint/LightGlue weight files you obtained from the official
release in --weights-dir (hash-verified, never downloaded here).

Examples:
    python examples/reproduce_paper.py --data-root data \
        --weights-dir ~/.cache/torch/hub/checkpoints \
        --only fr1_desk --out results-all.csv
    python examples/reproduce_paper.py --data-root data \
        --weights-dir ~/.cache/torch/hub/checkpoints \
        --cache-dir cache/all80 --out results-all.csv
    python examples/reproduce_paper.py --list
    python examples/reproduce_paper.py --set tum --list

``--set`` selects the denominator: ``all`` (default, 80 =
47 + 25 + 8), ``tum`` (47), ``bonn`` (25) or ``icl`` (8).
``bonn_static`` is excluded from the standard denominator
(906 missing depth files in the official archive) but remains
selectable via ``--only bonn_static``.
``--only`` takes canonical series names (e.g.
``fr1_desk,bonn_static,icl_of_kt3``).

Track caches (--cache-dir) are generated caches of a restrictively
licensed model: keep them local, do not redistribute.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robust_rgbd_ba.paper_frontend import (  # noqa: E402
    PaperFrontendConfig,
    SuperPointLightGlueAdapter,
    build_tracks,
    load_track_cache,
    save_track_cache,
)
from robust_rgbd_ba.paper_pipeline import (  # noqa: E402
    aggregate,
    initial_poses_vo,
    run_paper_series_from_poses,
)
from robust_rgbd_ba.paper_series import (  # noqa: E402
    SERIES_SETS,
    load_dataset,
    select_entries,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--set", default="all",
                    choices=sorted(SERIES_SETS),
                    help="series set / denominator (default all)")
    ap.add_argument("--list", action="store_true",
                    help="list selected series and exit")
    ap.add_argument("--data-root", default=None,
                    help="directory containing the sequence folders")
    ap.add_argument("--weights-dir", default=None,
                    help="dir with superpoint_v1.pth and "
                         "superpoint_lightglue_v0-1_arxiv.pth "
                         "(obtained by you; hash-verified)")
    ap.add_argument("--only", default=None,
                    help="comma-separated series names in the set")
    ap.add_argument("--cache-dir", default=None,
                    help="local track-cache directory (optional)")
    ap.add_argument("--out", default="results-all.csv")
    args = ap.parse_args()
    entries = select_entries(args.set, args.only)
    if args.list:
        for entry in entries:
            print(f"{entry['group']}\t{entry['name']}\t"
                  f"{entry['directory']}")
        print(f"set={args.set} n={len(entries)}")
        return
    if not args.data_root or not args.weights_dir:
        ap.error("--data-root and --weights-dir are required "
                 "unless --list is given")

    config = PaperFrontendConfig()
    adapter = SuperPointLightGlueAdapter(args.weights_dir, config)
    print("weights verified:",
          {k: v["matches_recorded"]
           for k, v in adapter.weight_records.items()}, flush=True)
    rows = []
    t_start = time.time()
    for i, entry in enumerate(entries):
        t0 = time.time()
        ds = load_dataset(args.data_root, entry)
        kf = list(range(0, len(ds), config.keyframe_stride))
        cache_path = (Path(args.cache_dir) /
                      f"tracks-{entry['name']}.npz"
                      if args.cache_dir else None)
        if cache_path and cache_path.exists():
            tracks, tstats = load_track_cache(cache_path)
        else:
            tracks, tstats = build_tracks(
                ds, kf, adapter, config,
                progress=lambda m: print(f"[{entry['name']}] {m}",
                                         flush=True))
            if cache_path:
                save_track_cache(cache_path, tracks, tstats)
        poses_init, n_fail = initial_poses_vo(ds, kf, adapter, config)
        result = run_paper_series_from_poses(
            ds, ds.timestamps(kf), poses_init, tracks)
        row = {"group": entry["group"], "series": entry["name"],
               "conditions": result["conditions"]}
        rows.append(row)
        done = i + 1
        elapsed = time.time() - t_start
        eta = elapsed / done * (len(entries) - done)
        print(f"[{entry['name']}] done {done}/{len(entries)} "
              f"tracks={len(tracks)} vo_fail={n_fail} "
              f"{time.time() - t0:.0f}s elapsed={elapsed:.0f}s "
              f"eta~{eta:.0f}s", flush=True)
        for cond, rec in result["conditions"].items():
            print(f"  {cond}: ate={rec['ate_m']} "
                  f"objA={rec['objective_A']:.1f} "
                  f"objB={rec['objective_B']:.1f}", flush=True)

    fieldnames = ["group", "series", "condition", "ate_m",
                  "objective_A", "objective_B", "nfev", "status",
                  "optimality", "elapsed_s"]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            for cond, rec in row["conditions"].items():
                w.writerow({"group": row["group"],
                            "series": row["series"],
                            "condition": cond,
                            **{k: rec.get(k) for k in fieldnames[3:]}})
    summary = aggregate(rows)
    if args.set == "all" and rows:
        # Overall 80-series denominator alongside per-dataset groups.
        summary["all80"] = aggregate(
            [{**row, "group": "all80"} for row in rows])["all80"]
    summary["_set"] = {"set": args.set, "n_selected": len(entries),
                        "n_completed": len(rows)}
    print(json.dumps(summary, indent=2))
    Path(str(args.out) + ".summary.json").write_text(
        json.dumps(summary, indent=2))
    print(f"wrote {args.out} and {args.out}.summary.json")


if __name__ == "__main__":
    main()
