"""Estimate the STF thermal camera calibration (none is released) and validate it on held-out frames.

    python scripts/calibrate_thermal.py --root data/seeingthroughfog_native \
        --out configs/stf/thermal_calibration_estimated.json

Fit (clear-weather *train* frames only): warm-body target alignment (argus_bev.calibration.thermal):
annotated pedestrian boxes (<= 30 m) are projected into the thermal image and the mean box-vs-ring heat
contrast is maximised over (f, cx, cy, rotation correction): coarse grid over f x pitch x yaw, then
coordinate descent with shrinking steps.

Validation (clear-weather *val* frames only, never seen by the fit):
  * warm-body contrast of the estimate vs the nominal pose with each Q1922 lens option (10 / 19 / 35 mm),
    with a bootstrap 95 % CI of the improvement over the best nominal option;
  * fraction of pedestrian boxes warmer than the same box shifted sideways by 1.5 widths;
  * perturbation test: the estimate must beat +-3 % f, +-8 px principal point and +-1 deg rotations;
  * independent geometric check: LiDAR depth-edge / thermal-edge alignment score and median pixel
    distance from strong LiDAR edges to the nearest thermal edge.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from argus_bev.calibration.stf import StfCalibration  # noqa: E402
from argus_bev.calibration.thermal import (LENS_OPTIONS_PX, THERMAL_HW, EdgeFrame, ThermalCalibration,  # noqa: E402
                                           WarmTarget, box_heat_contrast, edge_pixel_distance, frame_score,
                                           lidar_edge_points, math_deg, params_to_calibration, project_box,
                                           thermal_edge_map, warm_body_contrasts, warm_body_score)
from argus_bev.datasets.stf import StfFrame, read_stf_split, recording_of, stf_boxes_camera  # noqa: E402
from argus_bev.geometry.boxes import box_corners_lidar, kitti_camera_boxes_to_lidar  # noqa: E402

REF_F = 1400.0          # reference (narrow) focal length that defines the common target set
MAX_RANGE = 30.0


def split_ids(root: Path, name: str) -> list[str]:
    return read_stf_split(root / f"splits/{name}_clear_day.txt") + read_stf_split(root / f"splits/{name}_clear_night.txt")


def warm_targets(root: Path, ids: list[str], calib: StfCalibration, max_frames: int, seed: int) -> list[WarmTarget]:
    ids = list(ids)
    np.random.default_rng(seed).shuffle(ids)
    out, n = [], 0
    for fid in ids:
        fr = StfFrame(fid, root, calib)
        objs = [o for o in fr.objects if o.cls == "Pedestrian" and o.is_box]
        if not objs:
            continue
        th = fr.thermal
        if th is None or float(th.std()) < 3.0:          # missing or near-uniform (saturated / fog) image
            continue
        b = kitti_camera_boxes_to_lidar(stf_boxes_camera(objs), calib.T_rect_from_lidar)
        cs = box_corners_lidar(b).numpy().astype(np.float64)
        cs = cs[np.linalg.norm(cs.mean(1)[:, :2], axis=1) < MAX_RANGE]
        out += [WarmTarget(fid, th, c) for c in cs]
        n += bool(len(cs))
        if n >= max_frames:
            break
    return out


def common_set(targets: list[WarmTarget], T_nom: np.ndarray) -> list[WarmTarget]:
    """Targets fully in view at the narrow reference FOV: the same set scores every hypothesis."""
    K, T = params_to_calibration(np.array([REF_F, THERMAL_HW[1] / 2, THERMAL_HW[0] / 2, 0, 0, 0]), T_nom)
    return [t for t in targets if project_box(K, T, t.corners) is not None]


def edge_frames(root: Path, ids: list[str], calib: StfCalibration, per_rec: int, n: int, seed: int) -> list[EdgeFrame]:
    by = defaultdict(list)
    for i in ids:
        by[recording_of(i)].append(i)
    rng = np.random.default_rng(seed)
    pick = [x for rec in sorted(by) for x in rng.choice(by[rec], min(per_rec, len(by[rec])), replace=False)]
    rng.shuffle(pick)
    out = []
    for fid in pick[:n]:
        fr = StfFrame(fid, root, calib)
        th = fr.thermal
        if th is None or float(th.std()) < 3.0:
            continue
        raw = np.fromfile(fr.path("lidar"), np.float32).reshape(-1, 5)
        pts, w, smooth = lidar_edge_points(raw[np.isfinite(raw).all(1)])
        g = cv2.GaussianBlur(th.astype(np.float32), (3, 3), 0)
        e = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
        e = np.clip(e / max(float(np.percentile(e, 99)), 1e-6), 0, 1)
        out.append(EdgeFrame(fid, pts, w, smooth, thermal_edge_map(th), e))
    return out


def fit(targets: list[WarmTarget], T_nom: np.ndarray, log) -> tuple[np.ndarray, float]:
    cx0, cy0 = THERMAL_HW[1] / 2, THERMAL_HW[0] / 2
    grid = []
    for f in np.geomspace(500, 2400, 20):
        for pitch in np.arange(-8, 6.1, 1.0):
            for yaw in np.arange(-8, 8.1, 1.0):
                p = np.array([f, cx0, cy0, np.deg2rad(pitch), np.deg2rad(yaw), 0.0])
                grid.append((warm_body_score(p, T_nom, targets), p))
    grid.sort(key=lambda t: -t[0])
    s, p = grid[0]
    log(f"grid best: f={p[0]:.0f} pitch={np.rad2deg(p[3]):.1f} yaw={np.rad2deg(p[4]):.1f} score={s:.4f}")
    step = np.array([60.0, 12.0, 12.0, np.deg2rad(1.0), np.deg2rad(1.0), np.deg2rad(1.0)])
    for _ in range(5):                                   # coordinate descent, halving steps
        improved = True
        while improved:
            improved = False
            for i in range(6):
                for sgn in (-1, 1):
                    q = p.copy()
                    q[i] += sgn * step[i]
                    sq = warm_body_score(q, T_nom, targets)
                    if sq > s + 1e-6:
                        s, p, improved = sq, q, True
        step /= 2
    log(f"refined: f={p[0]:.1f} cx={p[1]:.1f} cy={p[2]:.1f} rot={np.rad2deg(p[3:]).round(2).tolist()} score={s:.4f}")
    return p, s


def shifted_control(t: WarmTarget, K: np.ndarray, T: np.ndarray) -> tuple[float, float] | None:
    b = project_box(K, T, t.corners)
    c = None if b is None else box_heat_contrast(t.image, b)
    if c is None:
        return None
    w = b[2] - b[0]
    ctl = [box_heat_contrast(t.image, b + np.array([s * 1.5 * w, 0, s * 1.5 * w, 0])) for s in (-1, 1)]
    ctl = [x for x in ctl if x is not None]
    return (c, float(np.mean(ctl))) if ctl else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data/seeingthroughfog_native"))
    ap.add_argument("--out", type=Path, default=Path("configs/stf/thermal_calibration_estimated.json"))
    ap.add_argument("--metrics", type=Path, default=Path("results/metrics/phase_08/thermal_calibration.json"))
    ap.add_argument("--fit-frames", type=int, default=400)
    ap.add_argument("--val-frames", type=int, default=400)
    args = ap.parse_args()
    t0 = time.time()
    log = lambda m: print(f"{m}  ({time.time() - t0:.0f}s)", flush=True)  # noqa: E731
    calib = StfCalibration.from_dir(args.root)
    T_nom = (torch.linalg.inv(calib.T_body_from_fir_nominal) @ calib.T_body_from_lidar).numpy()
    fit_all = warm_targets(args.root, split_ids(args.root, "train"), calib, args.fit_frames, 0)
    val_all = warm_targets(args.root, split_ids(args.root, "val"), calib, args.val_frames, 1)
    fit_t, val_t = common_set(fit_all, T_nom), common_set(val_all, T_nom)
    log(f"pedestrian targets: fit {len(fit_t)} / {len(fit_all)} (in reference view), val {len(val_t)} / {len(val_all)}")

    p, fit_score = fit(fit_t, T_nom, log)
    K, T = params_to_calibration(p, T_nom)

    # ---- validation on held-out val frames
    cx0, cy0 = THERMAL_HW[1] / 2, THERMAL_HW[0] / 2
    est_c = warm_body_contrasts(K, T, val_t)
    nominal = {name: params_to_calibration(np.array([f, cx0, cy0, 0, 0, 0]), T_nom) for name, f in LENS_OPTIONS_PX.items()}
    nom_c = {name: warm_body_contrasts(*kt, val_t) for name, kt in nominal.items()}
    best_nom = max(nom_c, key=lambda n: nom_c[n].mean())
    diff = est_c - nom_c[best_nom]
    rng = np.random.default_rng(0)
    boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]

    perturb = {}
    for i, name in enumerate(["f", "cx", "cy", "rx", "ry", "rz"]):
        for sgn in (-1, 1):
            q = p.copy()
            q[i] += sgn * np.array([0.03 * p[0], 8, 8, np.deg2rad(1), np.deg2rad(1), np.deg2rad(1)])[i]
            perturb[f"{name}{'+' if sgn > 0 else '-'}"] = warm_body_score(q, T_nom, val_t)
    est_val = float(est_c.mean())

    pairs = [x for x in (shifted_control(t, K, T) for t in val_t) if x is not None]
    box_c, ctl_c = np.array([a for a, _ in pairs]), np.array([b for _, b in pairs])

    log("edge check on val frames ...")
    ef = edge_frames(args.root, split_ids(args.root, "val"), calib, 3, 120, 1)
    def edge_stats(Kx, Tx):
        d = np.concatenate([edge_pixel_distance(Kx, Tx, f) for f in ef])
        return {"edge_score": float(np.mean([frame_score(Kx, Tx, f) for f in ef])),
                "edge_dist_px_median": float(np.median(d)) if d.size else None}

    val_metrics = {
        "n_val_targets": len(val_t), "n_val_edge_frames": len(ef),
        "warm_contrast_estimate": est_val,
        "warm_contrast_nominal": {n: float(c.mean()) for n, c in nom_c.items()},
        "improvement_over_best_nominal": {"vs": best_nom, "mean": float(diff.mean()),
                                          "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]},
        "frac_box_warmer_than_shifted_control": float(np.mean(box_c > ctl_c)) if len(pairs) else None,
        "median_box_contrast": float(np.median(box_c)) if len(pairs) else None,
        "median_shifted_control": float(np.median(ctl_c)) if len(pairs) else None,
        "perturbation_scores": perturb,
        "perturbation_win_rate": float(np.mean([est_val >= v for v in perturb.values()])),
        "edge_check": {"estimate": edge_stats(K, T), **{f"nominal_{n}": edge_stats(*kt) for n, kt in nominal.items()}},
    }
    est = ThermalCalibration(
        K=K.tolist(), T_fir_from_lidar=T.tolist(), image_hw=THERMAL_HW, source="estimated",
        method="warm-body target alignment: annotated pedestrian 3D boxes (STF labels, from LiDAR/RGB) projected "
               "into the thermal image, box-vs-ring heat contrast maximised over f, cx, cy and a rotation correction "
               "of the nominal STF tf pose; translation nominal; no lens distortion; fitted on clear-weather train "
               "frames, validated on clear-weather val frames",
        params={"f_px": float(p[0]), "cx": float(p[1]), "cy": float(p[2]),
                "rotation_correction_deg": [float(np.rad2deg(x)) for x in p[3:]],
                "rotation_correction_norm_deg": math_deg(p[3:]), "implied_lens_mm": float(p[0] * 0.017),
                "fit_score": float(fit_score), "n_fit_targets": len(fit_t)},
        validation=val_metrics)
    est.save(args.out)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps({"params": est.params, "validation": val_metrics}, indent=2))
    print(json.dumps({"params": est.params, "validation": val_metrics}, indent=2))
    log(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
