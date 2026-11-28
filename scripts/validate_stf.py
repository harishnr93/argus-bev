"""Validate the STF adapter on real data: calibration, label conventions, LiDAR/label/image consistency.

    python scripts/validate_stf.py --root data/seeingthroughfog_native --n 300 \
        --out results/metrics/phase_08/stf_validation.json

Gates (all on real frames):
  1. calibration consistency checks (rigid, rectified stereo, axis directions)
  2. label convention: among candidate box conventions, the chosen one (bottom centre, ry = orient3d)
     encloses the most LiDAR points and gives the best agreement between the projected 3D box and the
     annotated 2D box
  3. projected-3D-box vs annotated-2D-box IoU (median) >= 0.7 for LiDAR-visible cars
  4. >= 90 % of LiDAR-visible cars within 40 m contain >= 5 LiDAR points (STF labels reach 60-200 m,
     where an HDL64 returns only a handful of points, so the gate is distance-stratified and the full
     distance breakdown is reported)
  5. (if images present) image size matches calibration and LiDAR points project inside the image
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from argus_bev.datasets.stf import StfDataset, read_stf_split  # noqa: E402
from argus_bev.geometry.boxes import (box_corners_lidar, boxes_2d_from_corners, iou_2d,  # noqa: E402
                                      kitti_camera_boxes_to_lidar, points_in_boxes_lidar, project_box_corners)


def candidate_boxes(objs, T) -> dict[str, torch.Tensor]:
    loc = torch.tensor([o.location for o in objs], dtype=torch.float64)
    hwl = torch.tensor([o.hwl for o in objs], dtype=torch.float64)
    ori = torch.tensor([o.orient3d for o in objs], dtype=torch.float64)
    rotz = torch.tensor([o.rot_xyz[2] for o in objs], dtype=torch.float64)
    centre = loc.clone(); centre[:, 1] += hwl[:, 0] / 2        # treat location as geometric centre
    cands = {
        "bottom_ry=orient3d": torch.cat([loc, hwl, ori[:, None]], 1),
        "centre_ry=orient3d": torch.cat([centre, hwl, ori[:, None]], 1),
        "bottom_ry=-orient3d": torch.cat([loc, hwl, -ori[:, None]], 1),
        "bottom_ry=rotz": torch.cat([loc, hwl, rotz[:, None]], 1),
        "bottom_ry=orient3d+pi/2": torch.cat([loc, hwl, ori[:, None] + math.pi / 2], 1),
    }
    return {k: kitti_camera_boxes_to_lidar(v, T) for k, v in cands.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data/seeingthroughfog_native"))
    ap.add_argument("--split", default="val_clear_day")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", type=Path, default=Path("results/metrics/phase_08/stf_validation.json"))
    args = ap.parse_args()

    ids = [i for i in read_stf_split(args.root / "splits" / f"{args.split}.txt")]
    ds = StfDataset(args.root, ids)
    calib_checks = {k: {"pass": bool(ok), "value": v} for k, (ok, v) in ds.calib.checks().items()}
    rng = np.random.default_rng(0)
    sel = sorted(rng.choice(len(ids), min(args.n, len(ids)), replace=False).tolist())
    stats = {}
    n_frames = n_cars = 0
    img_checks = []
    for i in sel:
        fr = ds[i]
        if not fr.has("lidar"):
            continue
        n_frames += 1
        pts = torch.from_numpy(fr.points)
        cars = [o for o in fr.annotated_objects(("PassengerCar",)) if o.visible["lidar"]]
        if fr.has("image_left") and len(img_checks) < 20:
            img = fr.image_left
            from argus_bev.geometry.projection import project_lidar_to_image
            pr = project_lidar_to_image(pts[:, :3].double(), ds.calib.T_rect_from_lidar, ds.calib.P2, img.shape[:2])
            img_checks.append({"hw_ok": tuple(img.shape[:2]) == ds.calib.image_hw, "dtype": str(img.dtype),
                               "n_in_view": int(pr.in_view.sum())})
        if not cars:
            continue
        n_cars += len(cars)
        bb2d = torch.tensor([o.bbox2d for o in cars], dtype=torch.float64)
        for name, boxes in candidate_boxes(cars, ds.calib.T_rect_from_lidar).items():
            inside = points_in_boxes_lidar(pts[:, :3].float(), boxes.float()).sum(0)
            uv, _ = project_box_corners(box_corners_lidar(boxes), ds.calib.T_rect_from_lidar, ds.calib.P2)
            proj2d = boxes_2d_from_corners(uv, ds.calib.image_hw)
            iou = iou_2d(proj2d, bb2d)
            s = stats.setdefault(name, {"pts": [], "iou": [], "dist": []})
            s["pts"] += inside.tolist()
            s["iou"] += iou.tolist()
            s["dist"] += torch.linalg.norm(boxes[:, :2], dim=1).tolist()

    summary = {k: {"median_points_in_box": float(np.median(v["pts"])), "frac_cars_ge5_points": float(np.mean(np.array(v["pts"]) >= 5)),
                   "median_iou_2d": float(np.median(v["iou"])), "frac_iou_ge_0.5": float(np.mean(np.array(v["iou"]) >= 0.5))}
               for k, v in stats.items()}
    ch = {k: np.array(v) for k, v in stats["bottom_ry=orient3d"].items()}
    by_distance = {f"{lo}-{hi}m": {"n": int(m.sum()), "median_points": float(np.median(ch["pts"][m])) if m.any() else None,
                                   "frac_ge5_points": float(np.mean(ch["pts"][m] >= 5)) if m.any() else None,
                                   "median_iou_2d": float(np.median(ch["iou"][m])) if m.any() else None}
                   for lo, hi in ((0, 20), (20, 40), (40, 60), (60, 250))
                   for m in [(ch["dist"] >= lo) & (ch["dist"] < hi)]}
    near = ch["dist"] < 40
    chosen = summary["bottom_ry=orient3d"]
    best_pts = max(summary, key=lambda k: summary[k]["median_points_in_box"])
    best_iou = max(summary, key=lambda k: summary[k]["median_iou_2d"])
    gates = {
        "calibration": all(c["pass"] for c in calib_checks.values()),
        "convention_best_points": best_pts == "bottom_ry=orient3d" or summary[best_pts]["median_points_in_box"] == chosen["median_points_in_box"],
        "convention_best_iou": best_iou == "bottom_ry=orient3d",
        "median_iou_2d>=0.7": chosen["median_iou_2d"] >= 0.7,
        "cars_within_40m_ge5_points>=0.9": float(np.mean(ch["pts"][near] >= 5)) >= 0.9,
    }
    if img_checks:
        gates["image_size_matches_calib"] = all(c["hw_ok"] for c in img_checks)
        gates["lidar_projects_into_image"] = all(c["n_in_view"] > 1000 for c in img_checks)
    out = {"split": args.split, "n_frames": n_frames, "n_lidar_visible_cars": n_cars, "calibration": calib_checks,
           "conventions": summary, "chosen_by_distance": by_distance, "image_checks": img_checks[:5], "gates": gates, "all_pass": all(gates.values())}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("n_frames", "n_lidar_visible_cars", "chosen_by_distance", "gates", "all_pass")}, indent=2))
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
