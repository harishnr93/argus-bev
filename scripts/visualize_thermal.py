"""Phase 8 thermal visualisations from real STF frames (results/visualizations/phase_08/).

    python scripts/visualize_thermal.py data          # intensity distributions, LiDAR/label projection, RGB/thermal pairs
    python scripts/visualize_thermal.py models        # thermal BEV features, detections, fusion GIF (needs checkpoints)

Everything shown is a real FIR frame (Axis Q1922, 8-bit AGC output) with real LiDAR / labels; the thermal
calibration used is the *estimated* one (configs/stf/thermal_calibration_estimated.json) - STF releases
none. No RGB image is shown as or converted to "thermal".
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from argus_bev.calibration.stf import StfCalibration  # noqa: E402
from argus_bev.calibration.thermal import THERMAL_HW, LENS_OPTIONS_PX, ThermalCalibration, params_to_calibration, project_points  # noqa: E402
from argus_bev.datasets.stf import StfFrame, read_stf_split, recording_of, stf_boxes_camera  # noqa: E402
from argus_bev.geometry.boxes import box_corners_lidar, kitti_camera_boxes_to_lidar  # noqa: E402
from argus_bev.models.encoders.thermal import normalize_thermal  # noqa: E402

CONDITIONS = ["val_clear_day", "val_clear_night", "light_fog_day", "dense_fog_day", "snow_day", "snow_night", "rain"]
CAL_JSON = REPO_ROOT / "configs/stf/thermal_calibration_estimated.json"
CLASS_COLORS = {"Pedestrian": (0, 255, 0), "PassengerCar": (255, 0, 255), "RidableVehicle": (0, 200, 255)}


def save(fig, path: Path, dpi: int = 110) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path.relative_to(REPO_ROOT))


def plot_distributions(root: Path, out: Path, per_split: int = 150) -> dict:
    """Raw 8-bit grey-level histograms, per-image p1/p99 (AGC range) and flat-image rate per condition."""
    calib = StfCalibration.from_dir(root)
    rng = np.random.default_rng(0)
    stats: dict = {}
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    cmap = plt.get_cmap("tab10")
    for k, name in enumerate(CONDITIONS):
        ids = read_stf_split(root / f"splits/{name}.txt")
        ids = list(rng.choice(ids, min(per_split, len(ids)), replace=False))
        hist = np.zeros(256)
        lo, hi, flat, missing, std = [], [], 0, 0, []
        for fid in ids:
            th = StfFrame(fid, root, calib).thermal
            if th is None:
                missing += 1
                continue
            assert th.dtype == np.uint8
            hist += np.bincount(th.ravel(), minlength=256)
            _, st = normalize_thermal(th)
            lo.append(st["lo"]); hi.append(st["hi"]); std.append(float(th.std()))
            flat += st["flat"] or th.std() < 3
        n = len(lo)
        stats[name] = {"n_frames": len(ids), "missing": missing, "dtype": "uint8", "flat_or_low_contrast": int(flat),
                       "p1_median": float(np.median(lo)), "p99_median": float(np.median(hi)),
                       "std_median": float(np.median(std))}
        ax[0].plot(hist / hist.sum(), color=cmap(k), lw=1.3, label=f"{name} (n={n})")
        ax[1].scatter(lo, hi, s=7, color=cmap(k), alpha=0.6, label=name)
        ax[2].bar(k, np.median(np.array(hi) - np.array(lo)), color=cmap(k))
    ax[0].set(title="Raw FIR grey-level histogram (8-bit AGC output)", xlabel="grey level", ylabel="fraction of pixels", xlim=(0, 255))
    ax[0].legend(fontsize=7)
    ax[1].plot([0, 255], [0, 255], "k:", lw=0.8)
    ax[1].set(title="Per-image p1 / p99 (normalisation range)", xlabel="p1", ylabel="p99", xlim=(0, 255), ylim=(0, 255))
    ax[2].set_xticks(range(len(CONDITIONS)), CONDITIONS, rotation=35, ha="right", fontsize=8)
    ax[2].set(title="Median per-image dynamic range (p99 - p1)", ylabel="grey levels")
    fig.suptitle("STF thermal intensity: AGC video, not radiometric - each image is normalised by its own p1/p99", fontsize=11)
    save(fig, out / "thermal_intensity_distributions.png")
    return stats


def overlay(th: np.ndarray, K: np.ndarray, T: np.ndarray, raw: np.ndarray, objs, corners, title: str) -> np.ndarray:
    img = cv2.cvtColor(th, cv2.COLOR_GRAY2BGR)
    uv, z, ok = project_points(K, T, raw[:, :3], THERMAL_HW, 1.0)
    col = cv2.applyColorMap(np.clip(255 - z[ok] * 255 / 40, 0, 255).astype(np.uint8)[:, None], cv2.COLORMAP_JET)[:, 0]
    for (u, v), c in zip(np.round(uv[ok]).astype(int), col):
        cv2.circle(img, (int(u), int(v)), 1, tuple(int(x) for x in c), -1)
    for o, c in zip(objs, corners):
        uvb, zb, _ = project_points(K, T, c, (10 ** 6, 10 ** 6), 0.5)
        if not (zb > 0.5).all():
            continue
        x0, y0 = uvb.min(0).astype(int)
        x1, y1 = uvb.max(0).astype(int)
        cv2.rectangle(img, (x0, y0), (x1, y1), CLASS_COLORS.get(o.cls, (255, 255, 255))[::-1], 2)
    cv2.rectangle(img, (0, 0), (640, 26), (0, 0, 0), -1)
    cv2.putText(img, title, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img[:, :, ::-1]


def plot_projection(root: Path, out: Path, n: int = 3) -> None:
    """LiDAR (coloured by range) + annotated 3D boxes on the thermal image: nominal pose with the 19 mm lens
    vs the estimated calibration. Val frames only (never used by the fit)."""
    calib = StfCalibration.from_dir(root)
    est = ThermalCalibration.load(CAL_JSON)
    T_nom = (torch.linalg.inv(calib.T_body_from_fir_nominal) @ calib.T_body_from_lidar).numpy()
    Kn, Tn = params_to_calibration(np.array([LENS_OPTIONS_PX["19mm"], 320, 240, 0, 0, 0]), T_nom)
    ids = read_stf_split(root / "splits/val_clear_day.txt") + read_stf_split(root / "splits/val_clear_night.txt")
    rng = np.random.default_rng(5)
    rng.shuffle(ids)
    rows, used = [], set()
    for fid in ids:
        if recording_of(fid) in used:
            continue
        fr = StfFrame(fid, root, calib)
        objs = [o for o in fr.objects if o.cls in CLASS_COLORS and o.is_box]
        th = fr.thermal
        if th is None or th.std() < 10 or sum(o.cls == "Pedestrian" for o in objs) < 1:
            continue
        used.add(recording_of(fid))
        raw = np.fromfile(fr.path("lidar"), np.float32).reshape(-1, 5)
        cs = box_corners_lidar(kitti_camera_boxes_to_lidar(stf_boxes_camera(objs), calib.T_rect_from_lidar)).numpy()
        rows.append(np.concatenate([overlay(th, Kn, Tn, raw, objs, cs, f"{fid}  nominal pose, 19 mm lens"),
                                    overlay(th, est.K_np, est.T_np, raw, objs, cs, f"estimated (f={est.params['f_px']:.0f} px)")], 1))
        if len(rows) >= n:
            break
    fig, ax = plt.subplots(len(rows), 1, figsize=(13, 4.9 * len(rows)))
    for a, r in zip(np.atleast_1d(ax), rows):
        a.imshow(r)
        a.axis("off")
    fig.suptitle("Thermal <- LiDAR projection (dots: LiDAR coloured by range, red near / blue far; boxes: STF labels - "
                 "green pedestrian, magenta car)", fontsize=10)
    fig.tight_layout()
    save(fig, out / "thermal_lidar_projection.png", dpi=100)


def labelled(img: np.ndarray, K: np.ndarray, T: np.ndarray, objs, corners, title: str, hw) -> np.ndarray:
    """Draw projected 3D label boxes (as enclosing 2D boxes) on an (H, W, 3) RGB uint8 image."""
    out = np.ascontiguousarray(img.copy())
    th = max(2, out.shape[1] // 400)
    for o, c in zip(objs, corners):
        uvb, zb, _ = project_points(K, T, c, (10 ** 6, 10 ** 6), 0.5)
        if not (zb > 0.5).all():
            continue
        x0, y0 = uvb.min(0).astype(int)
        x1, y1 = uvb.max(0).astype(int)
        if x1 < 0 or y1 < 0 or x0 >= hw[1] or y0 >= hw[0]:
            continue
        cv2.rectangle(out, (x0, y0), (x1, y1), CLASS_COLORS.get(o.cls, (255, 255, 255)), th)
    s = out.shape[1] / 640
    cv2.rectangle(out, (0, 0), (out.shape[1], int(26 * s)), (0, 0, 0), -1)
    cv2.putText(out, title, (int(6 * s), int(19 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * s, (255, 255, 255), max(1, int(s)), cv2.LINE_AA)
    return out


def plot_rgb_thermal_pairs(root: Path, out: Path) -> None:
    """Real synchronised RGB (left camera, tone-mapped LUT release) and FIR frames from the same STF
    frame id, with the same 3D labels projected through each camera's own calibration (RGB: released
    P2; thermal: estimated). One frame per condition."""
    calib = StfCalibration.from_dir(root)
    est = ThermalCalibration.load(CAL_JSON)
    K_rgb = calib.P2[:, :3].numpy().astype(np.float64)
    T_rgb = calib.T_rect_from_lidar.numpy().astype(np.float64)
    rng = np.random.default_rng(3)
    rows = []
    for name in ["val_clear_day", "val_clear_night", "dense_fog_day", "snow_night"]:
        label = f"split {name}"
        ids = read_stf_split(root / f"splits/{name}.txt")
        rng.shuffle(ids)
        for fid in ids:
            fr = StfFrame(fid, root, calib)
            if not fr.has("image_left"):
                continue
            th = fr.thermal
            objs = [o for o in fr.objects if o.cls in CLASS_COLORS and o.is_box]
            if th is None or th.std() < 3 or not any(o.cls in ("Pedestrian", "PassengerCar") for o in objs):
                continue
            cs = box_corners_lidar(kitti_camera_boxes_to_lidar(stf_boxes_camera(objs), calib.T_rect_from_lidar)).numpy()
            near = [np.linalg.norm(c.mean(0)[:2]) < 40 for c in cs]
            if not any(near):
                continue
            rgb = fr.image_left
            rgb = rgb if rgb.ndim == 3 else np.repeat(rgb[..., None], 3, 2)   # loader already returns RGB
            rgb = (rgb / 256).astype(np.uint8) if rgb.dtype == np.uint16 else rgb
            a = labelled(rgb, K_rgb, T_rgb, objs, cs, f"{label}: RGB left  {fid}", rgb.shape[:2])
            th_n = (normalize_thermal(th)[0] * 255).astype(np.uint8)          # what the model receives
            b = labelled(np.repeat(th_n[..., None], 3, 2), est.K_np, est.T_np, objs, cs,
                         f"thermal, p1-p99 stretch (raw p1={np.percentile(th, 1):.0f} p99={np.percentile(th, 99):.0f})", THERMAL_HW)
            a = cv2.resize(a, (int(a.shape[1] * 480 / a.shape[0]), 480), interpolation=cv2.INTER_AREA)
            rows.append(np.concatenate([a, b], 1))
            break
    fig, ax = plt.subplots(len(rows), 1, figsize=(15, 3.9 * len(rows)))
    for a, r in zip(np.atleast_1d(ax), rows):
        a.imshow(r)
        a.axis("off")
    fig.suptitle("Real STF RGB / thermal pairs (same frame id), STF 3D labels projected into each camera "
                 "(green pedestrian, magenta car).\nThermal shown with its per-image p1-p99 stretch, exactly as fed to the model; the FIR camera "
                 "(estimated calibration) has a narrower view than the RGB camera.",
                 fontsize=10)
    fig.tight_layout()
    save(fig, out / "rgb_thermal_pairs.png", dpi=95)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["data", "models"])
    ap.add_argument("--root", type=Path, default=REPO_ROOT / "data/seeingthroughfog_native")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results/visualizations/phase_08")
    args = ap.parse_args()
    if args.what == "data":
        stats = plot_distributions(args.root, args.out)
        p = REPO_ROOT / "results/metrics/phase_08/thermal_intensity_stats.json"
        p.write_text(json.dumps(stats, indent=2))
        print("wrote", p.relative_to(REPO_ROOT))
        plot_projection(args.root, args.out)
        plot_rgb_thermal_pairs(args.root, args.out)
    else:
        from visualize_thermal_models import run_models  # noqa: E402  (separate module: needs trained checkpoints)
        run_models(args.root, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
