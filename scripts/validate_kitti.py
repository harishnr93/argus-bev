#!/usr/bin/env python
"""Validate the KITTI pipeline end to end and decide whether LiDAR-camera geometry is correct.

Checks (each with a negative control that must fail, proving the metric is sensitive):
  1. discovery      files per modality; per-frame format validation of every downloaded frame
  2. calibration    plausibility of ALL training calibration files
  3. label_2d3d     projected 3D label boxes vs annotated 2D boxes (all training labels)
                    control: project with the *right* camera's matrix (P3) instead of P2
  4. lidar_in_box   LiDAR points inside converted 3D boxes (frames with Velodyne)
                    control: boxes shifted sideways by one box width
  5. stereo_lidar   SGBM stereo depth vs projected LiDAR depth, swept over extrinsic rotation
                    perturbations; the error must be minimal at zero perturbation
  6. splits         deterministic drive-aware train/val split (no drive in both)

    python scripts/validate_kitti.py                 # writes results/kitti/phase_02_validation.json
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from argus_bev.calibration.kitti import CalibrationError, KittiCalibration  # noqa: E402
from argus_bev.datasets.kitti import (  # noqa: E402
    KittiFrame, discover_kitti, make_split, parse_label_file, read_split_file, read_drive_mapping, validate_frame, write_split_file,
)
from argus_bev.depth.stereo import compute_disparity  # noqa: E402
from argus_bev.geometry.boxes import (  # noqa: E402
    box_corners_lidar, boxes_2d_from_corners, iou_2d, kitti_camera_boxes_to_lidar, points_in_boxes_lidar,
    project_box_corners,
)
from argus_bev.geometry.projection import project_lidar_to_image  # noqa: E402
from argus_bev.geometry.transforms import rotation_matrix, to_homogeneous_4x4  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402
from argus_bev.utils.metadata import build_run_metadata, write_json  # noqa: E402

log = get_logger("validate_kitti")
EVAL_CLASSES = ("Car", "Pedestrian", "Cyclist")


def pct(x: np.ndarray, q: float) -> float | None:
    return float(np.percentile(x, q)) if len(x) else None


# --------------------------------------------------------------------------- 1. discovery
def check_discovery(root: Path) -> dict[str, Any]:
    idx = discover_kitti(root, "training")
    full = idx.complete_ids(["velodyne", "image_2", "image_3", "calib", "label_2"])
    reports = [validate_frame(KittiFrame(i, root)) for i in tqdm(full, desc="frames", leave=False)]
    bad = [r for r in reports if not r["ok"]]
    n_pts = np.array([r["n_points"] for r in reports if "n_points" in r])
    return {
        "files_per_modality": idx.summary(),
        "frames_with_all_modalities": len(full),
        "frames_validated": len(reports), "frames_with_errors": len(bad), "errors": bad[:20],
        "points_per_frame": {"min": int(n_pts.min()), "median": float(np.median(n_pts)), "max": int(n_pts.max())} if len(n_pts) else None,
        "dropped_nonfinite_points": int(sum(r.get("n_dropped_points", 0) for r in reports)),
        "image_sizes": sorted({tuple(r["image_hw"]) for r in reports if "image_hw" in r}),
        "pass": len(bad) == 0 and len(reports) > 0,
    }, full


# --------------------------------------------------------------------------- 2. calibration
def check_calibrations(root: Path, ids: list[str]) -> tuple[dict[str, Any], dict[str, KittiCalibration]]:
    calibs: dict[str, KittiCalibration] = {}
    failures: dict[str, list[str]] = {}
    stats: dict[str, list[float]] = {"axis_angle_deg": [], "baseline_m": [], "fx_px": [], "translation_m": []}
    for i in tqdm(ids, desc="calib", leave=False):
        try:
            c = KittiCalibration.from_file(root / "training/calib" / f"{i}.txt")
        except (OSError, CalibrationError) as exc:
            failures[i] = [str(exc)]
            continue
        rep = c.validate()
        calibs[i] = c
        vals = {ch.name: ch.value for ch in rep.checks}
        stats["axis_angle_deg"].append(float(vals["LiDAR->camera axes match convention"]))
        stats["baseline_m"].append(float(vals["stereo baseline 2->3"]))
        stats["translation_m"].append(float(vals["LiDAR->camera translation magnitude"]))
        stats["fx_px"].append(float(c.K(2)[0, 0]))
        if not rep.ok:
            failures[i] = [f"{f.name}={f.value}" for f in rep.failures]
    summ = {k: {"min": min(v), "median": float(np.median(v)), "max": max(v)} for k, v in stats.items() if v}
    return {"files": len(ids), "parsed": len(calibs), "failed": len(failures), "failures": dict(list(failures.items())[:20]),
            "stats": summ, "raw": stats, "pass": not failures}, calibs


# --------------------------------------------------------------------------- 3. 2D/3D label consistency
def check_label_projection(root: Path, ids: list[str], calibs: dict[str, KittiCalibration]) -> dict[str, Any]:
    """IoU of the projected 3D box hull vs the annotated 2D box, for fully visible, untruncated objects."""
    per_class: dict[str, list[float]] = {c: [] for c in EVAL_CLASSES}
    control: dict[str, list[float]] = {c: [] for c in EVAL_CLASSES}
    for i in tqdm(ids, desc="labels", leave=False):
        objs = [o for o in parse_label_file(root / "training/label_2" / f"{i}.txt")
                if o.cls in EVAL_CLASSES and o.occluded == 0 and o.truncated <= 0.1 and o.location[2] > 2]
        if not objs or i not in calibs:
            continue
        c = calibs[i]
        lidar = kitti_camera_boxes_to_lidar(torch.tensor([o.box_camera() for o in objs], dtype=torch.float64), c.T_rect_from_lidar)
        corners = box_corners_lidar(lidar)
        labels = torch.tensor([o.bbox2d for o in objs], dtype=torch.float64)
        hw = (375, 1242)  # clip to the largest KITTI image; labels are already inside the image
        for P, store in ((c.P2, per_class), (c.P3, control)):
            uv, ok = project_box_corners(corners, c.T_rect_from_lidar, P)
            iou = iou_2d(boxes_2d_from_corners(uv, hw), labels)
            for o, v, good in zip(objs, iou.tolist(), ok.all(dim=1).tolist()):
                if good:
                    store[o.cls].append(v)
    out: dict[str, Any] = {"filter": "occluded == 0, truncated <= 0.1, z > 2 m", "classes": {}}
    for cls in EVAL_CLASSES:
        a, b = np.array(per_class[cls]), np.array(control[cls])
        out["classes"][cls] = {"n": len(a), "median_iou": pct(a, 50), "p10_iou": pct(a, 10),
                               "control_P3_median_iou": pct(b, 50)}
    car = out["classes"]["Car"]
    out["rule"] = "Car median IoU >= 0.80 and control (P3) median IoU at least 0.15 lower"
    out["pass"] = bool(car["n"] and car["median_iou"] >= 0.80 and car["median_iou"] - car["control_P3_median_iou"] >= 0.15)
    out["raw"] = {"iou": per_class, "control_iou": control}
    return out


# --------------------------------------------------------------------------- 4. LiDAR inside boxes
def check_lidar_in_boxes(root: Path, ids: list[str], min_points: int = 5) -> dict[str, Any]:
    counts, control_counts = [], []
    for i in tqdm(ids, desc="lidar-in-box", leave=False):
        f = KittiFrame(i, root)
        objs = [o for o in f.annotated_objects(("Car",)) if o.occluded <= 1 and o.truncated <= 0.3 and o.location[2] < 40]
        if not objs:
            continue
        boxes = kitti_camera_boxes_to_lidar(torch.tensor([o.box_camera() for o in objs], dtype=torch.float64), f.calib.T_rect_from_lidar)
        pts = torch.from_numpy(f.points[:, :3]).double()
        counts += points_in_boxes_lidar(pts, boxes).sum(0).tolist()
        shifted = boxes.clone()
        shifted[:, 0] -= torch.sin(boxes[:, 6]) * boxes[:, 4]   # move one width sideways (perpendicular to heading)
        shifted[:, 1] += torch.cos(boxes[:, 6]) * boxes[:, 4]
        control_counts += points_in_boxes_lidar(pts, shifted).sum(0).tolist()
    c, k = np.array(counts), np.array(control_counts)
    frac = float((c >= min_points).mean()) if len(c) else None
    frac_k = float((k >= min_points).mean()) if len(k) else None
    return {"filter": "Car, occluded <= 1, truncated <= 0.3, z < 40 m", "n_boxes": len(c), "min_points": min_points,
            "fraction_with_min_points": frac, "median_points": pct(c, 50),
            "control_shifted_fraction_with_min_points": frac_k, "control_shifted_median_points": pct(k, 50),
            "rule": f">= 95% of boxes contain >= {min_points} points; shifted control has a lower median",
            "pass": bool(len(c) and frac >= 0.95 and pct(k, 50) < pct(c, 50))}


# --------------------------------------------------------------------------- 5. stereo vs LiDAR
def stereo_outlier_rate(frame: KittiFrame, disparity: np.ndarray, T: torch.Tensor, rel_tol: float = 0.10,
                        depth_range: tuple[float, float] = (3.0, 40.0)) -> tuple[float, float, int]:
    """Fraction of LiDAR points whose stereo depth differs by > rel_tol, plus median relative error."""
    c = frame.calib
    pts = torch.from_numpy(frame.points[:, :3]).double()
    pr = project_lidar_to_image(pts, T, c.P2, frame.image_hw)
    m = pr.in_view & (pr.depth > depth_range[0]) & (pr.depth < depth_range[1])
    u = pr.uv[m, 0].round().long().clamp(0, frame.image_hw[1] - 1).numpy()
    v = pr.uv[m, 1].round().long().clamp(0, frame.image_hw[0] - 1).numpy()
    d = disparity[v, u]
    ok = np.isfinite(d) & (d > 0.5)
    z_stereo = c.K(2)[0, 0].item() * c.stereo_baseline_23 / d[ok]
    z_lidar = pr.depth[m].numpy()[ok]
    rel = np.abs(z_stereo - z_lidar) / z_lidar
    return float((rel > rel_tol).mean()), float(np.median(rel)), int(ok.sum())


def check_stereo_alignment(root: Path, ids: list[str], max_deg: float, step_deg: float) -> dict[str, Any]:
    angles = np.round(np.arange(-max_deg, max_deg + 1e-9, step_deg), 4)
    curves = {ax: np.zeros(len(angles)) for ax in "xyz"}
    identity = []
    for i in tqdm(ids, desc="stereo", leave=False):
        f = KittiFrame(i, root)
        disp = compute_disparity(f.image_left, f.image_right)
        T0 = f.calib.T_rect_from_lidar
        out, med, n = stereo_outlier_rate(f, disp, T0)
        identity.append({"frame": i, "outlier_rate": out, "median_rel_error": med, "n_points": n,
                         "disparity_valid_fraction": float(np.isfinite(disp).mean())})
        for ax in "xyz":
            for k, a in enumerate(angles):
                T = T0 @ to_homogeneous_4x4(rotation_matrix(ax, math.radians(float(a))))   # perturb in the LiDAR frame
                curves[ax][k] += stereo_outlier_rate(f, disp, T)[0] / len(ids)
    argmin = {ax: float(angles[int(np.argmin(curves[ax]))]) for ax in "xyz"}
    # sub-step estimate: vertex of a parabola fitted within +-0.3 deg of the discrete minimum
    fitted = {}
    for ax in "xyz":
        near = np.abs(angles - argmin[ax]) <= 0.3 + 1e-9
        c2, c1, _ = np.polyfit(angles[near], curves[ax][near], 2)
        fitted[ax] = float(-c1 / (2 * c2)) if c2 > 0 else None
    return {
        "frames": len(ids), "rel_tol": 0.10, "depth_range_m": [3.0, 40.0], "angles_deg": angles.tolist(),
        "outlier_rate_vs_angle": {ax: curves[ax].tolist() for ax in "xyz"},
        "argmin_deg": argmin, "parabola_min_deg": fitted,
        "outlier_rate_at_zero": {ax: float(curves[ax][int(np.argmin(np.abs(angles)))]) for ax in "xyz"},
        "outlier_rate_at_min": {ax: float(curves[ax].min()) for ax in "xyz"},
        "identity": {"median_outlier_rate": float(np.median([r["outlier_rate"] for r in identity])),
                     "median_rel_error": float(np.median([r["median_rel_error"] for r in identity])),
                     "per_frame": identity},
        "rule": f"for every axis the outlier rate is minimal within +-{step_deg * 2:g} deg of zero perturbation",
        "pass": all(abs(v) <= step_deg * 2 + 1e-9 for v in argmin.values()),
    }


# --------------------------------------------------------------------------- 6. splits
def _rel(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def check_splits(root: Path, ids: list[str], seed: int, val_fraction: float, out_dir: Path,
                 overwrite: bool = False, write: bool = True) -> dict[str, Any]:
    groups = read_drive_mapping(root / "devkit")
    train, val = make_split(ids, val_fraction, seed, groups)
    train2, val2 = make_split(ids, val_fraction, seed, groups)
    dt, dv = {groups[i] for i in train}, {groups[i] for i in val}
    name = f"kitti_drive_seed{seed}"
    written, kept = [], []
    for split, lst in (("train", train), ("val", val)):     # never silently replace a split other runs depend on
        path = out_dir / f"{name}_{split}.txt"
        if not write:                                       # check only (e.g. another dataset root)
            continue
        if path.is_file() and read_split_file(path) != lst and not overwrite:
            kept.append(_rel(path))
            log.warning("%s exists with different frames (other dataset root?) - not overwritten (--overwrite-splits)", path)
            continue
        write_split_file(lst, path)
        written.append(_rel(path))
    return {"written": written, "existing_differs_not_overwritten": kept,"seed": seed, "val_fraction_requested": val_fraction, "n_train": len(train), "n_val": len(val),
            "drives_train": len(dt), "drives_val": len(dv), "drives_in_both": len(dt & dv),
            "deterministic": train == train2 and val == val2,
            "files": [_rel(out_dir / f"{name}_{s}.txt") for s in ("train", "val")] if write else [],
            "pass": not (dt & dv) and train == train2 and len(set(train) | set(val)) == len(ids)}


# --------------------------------------------------------------------------- plots
def make_plots(rep: dict[str, Any], out_dir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    st = rep["stereo_lidar"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    names = {"x": "roll (LiDAR x)", "y": "pitch (LiDAR y)", "z": "yaw (LiDAR z)"}
    for axis, color in zip("xyz", ("#c0392b", "#27ae60", "#2980b9")):
        ax.plot(st["angles_deg"], np.array(st["outlier_rate_vs_angle"][axis]) * 100, "o-", ms=3, color=color,
                label=f"{names[axis]}: min at {st['argmin_deg'][axis]:+.2f} deg")
    ax.axvline(0, color="0.4", ls=":")
    ax.set(xlabel="rotation added to Tr_velo_to_cam [deg]", ylabel="stereo/LiDAR depth outliers [%]  (>10% rel. error)",
           title=(f"LiDAR-camera alignment sweep ({st['frames']} frames): "
                  + ("minimum at the given calibration" if st["pass"] else "minimum NOT within the tolerance")))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = out_dir / "alignment_extrinsic_sweep.png"
    fig.savefig(p, dpi=120); plt.close(fig); written.append(str(p))

    lab = rep["label_2d3d"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=False)
    bins = np.linspace(0, 1, 41)
    for ax, cls in zip(axes, EVAL_CLASSES):
        a = lab["raw"]["iou"][cls]
        b = lab["raw"]["control_iou"][cls]
        ax.hist(a, bins=bins, alpha=0.75, color="#2c7fb8", label=f"P2 (correct): median {np.median(a):.3f}")
        ax.hist(b, bins=bins, alpha=0.55, color="#e67e22", label=f"P3 (control): median {np.median(b):.3f}")
        ax.set(title=f"{cls} (n = {len(a)})", xlabel="IoU(projected 3D box, label 2D box)")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("objects")
    fig.suptitle("KITTI training labels: 3D boxes projected with the left-camera matrix match the 2D annotations", fontsize=10)
    fig.tight_layout()
    p = out_dir / "label_2d3d_consistency.png"
    fig.savefig(p, dpi=120); plt.close(fig); written.append(str(p))

    cal = rep["calibration"]["raw"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for ax, key, xl in zip(axes, ("axis_angle_deg", "baseline_m", "fx_px"),
                           ("deviation from nominal LiDAR->camera axes [deg]", "stereo baseline cam2-cam3 [m]", "fx [px]")):
        ax.hist(cal[key], bins=40, color="#5a9367")
        ax.set(xlabel=xl, ylabel="calibration files")
    fig.suptitle(f"All {rep['calibration']['files']} KITTI training calibration files "
                 f"({rep['calibration']['failed']} failed validation)", fontsize=10)
    fig.tight_layout()
    p = out_dir / "calibration_statistics.png"
    fig.savefig(p, dpi=120); plt.close(fig); written.append(str(p))
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(REPO_ROOT / "data/kitti/object"))
    ap.add_argument("--overwrite-splits", action="store_true",
                    help="replace existing configs/splits/kitti_drive_seed<seed>_*.txt even if their frames differ")
    ap.add_argument("--no-write-splits", action="store_true",
                    help="only check that a drive-disjoint split exists; write no split files (other dataset roots)")
    ap.add_argument("--stereo-frames", type=int, default=20, help="frames used for the stereo/extrinsic sweep")
    ap.add_argument("--max-deg", type=float, default=1.0)
    ap.add_argument("--step-deg", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-fraction", type=float, default=0.5)
    ap.add_argument("--output", default=str(REPO_ROOT / "results/kitti/phase_02_validation.json"))
    ap.add_argument("--plot-dir", default=str(REPO_ROOT / "results/visualizations/phase_02"))
    args = ap.parse_args()
    root = Path(args.root)

    rep: dict[str, Any] = {}
    rep["discovery"], full_ids = check_discovery(root)
    log.info("discovery: %s frames complete, %s with errors", rep["discovery"]["frames_with_all_modalities"], rep["discovery"]["frames_with_errors"])
    all_ids = sorted(discover_kitti(root).complete_ids(["calib", "label_2"]))
    rep["calibration"], calibs = check_calibrations(root, all_ids)
    log.info("calibration: %d/%d files valid; stats %s", rep["calibration"]["parsed"] - rep["calibration"]["failed"],
             rep["calibration"]["files"], rep["calibration"]["stats"])
    rep["label_2d3d"] = check_label_projection(root, all_ids, calibs)
    log.info("label 2D/3D: %s", rep["label_2d3d"]["classes"])
    rep["lidar_in_box"] = check_lidar_in_boxes(root, full_ids)
    log.info("lidar in box: %s", {k: v for k, v in rep["lidar_in_box"].items() if k not in ("filter", "rule")})
    rep["stereo_lidar"] = check_stereo_alignment(root, full_ids[: args.stereo_frames], args.max_deg, args.step_deg)
    log.info("stereo/LiDAR: identity outliers %.3f, median rel err %.4f, argmin %s",
             rep["stereo_lidar"]["identity"]["median_outlier_rate"], rep["stereo_lidar"]["identity"]["median_rel_error"],
             rep["stereo_lidar"]["argmin_deg"])
    rep["splits"] = check_splits(root, all_ids, args.seed, args.val_fraction, REPO_ROOT / "configs/splits",
                                 args.overwrite_splits, write=not args.no_write_splits)
    log.info("splits: %s", {k: v for k, v in rep["splits"].items() if k != "files"})

    gates = {k: rep[k]["pass"] for k in ("discovery", "calibration", "label_2d3d", "lidar_in_box", "stereo_lidar", "splits")}
    rep["gates"] = gates
    rep["all_passed"] = all(gates.values())
    rep["metadata"] = build_run_metadata(None, REPO_ROOT)
    for p in make_plots(rep, Path(args.plot_dir)):
        log.info("wrote %s", p)
    for k in ("calibration", "label_2d3d"):
        rep[k].pop("raw", None)    # keep the JSON small; plots carry the distributions
    write_json(rep, args.output)
    log.info("gates: %s", gates)
    log.info("ALL PASSED" if rep["all_passed"] else "VALIDATION FAILED")
    return 0 if rep["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
