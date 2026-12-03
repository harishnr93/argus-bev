"""Phase 8 model visualisations (called by ``visualize_thermal.py models``): thermal BEV features,
LiDAR-only vs LiDAR+thermal detections, and a thermal fusion GIF over consecutive labelled STF frames.

The detection figure shows each frame in the real RGB image (released calibration) and the real thermal
image (estimated calibration); no image is converted into another modality.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import imageio.v2 as imageio
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

from visualize_fusion import boxes_bev, lidar_points, pca_rgb
from visualize_thermal import REPO_ROOT, save

from argus_bev.calibration.thermal import THERMAL_HW, project_points
from argus_bev.datasets.kitti_lidar import collate, to_device
from argus_bev.datasets.stf import read_stf_split, recording_of
from argus_bev.evaluation.decode import decode_detections
from argus_bev.geometry.boxes import box_corners_lidar
from argus_bev.training.train_detector import build_dataset, build_model
from argus_bev.visualization.kitti import figure_to_array

RUNS = {"lidar_only": "stf_lidar_only", "thermal": "stf_lidar_thermal_reliability"}
GT_C, LID_C, TH_C = "#2ecc71", "#3498db", "#e74c3c"


def load(run: str, device):
    ck = torch.load(REPO_ROOT / f"checkpoints/{run}/latest.pt", map_location="cpu", weights_only=False)
    m = build_model(ck["config"]).to(device).eval()
    m.load_state_dict(ck["model"])
    return m, ck["config"]


def infer(model, cfg, root: Path, fid: str, device) -> dict:
    s = build_dataset(root, [fid], cfg, False, int(cfg["experiment"]["seed"]))[0]
    b = to_device(collate([s]), device)
    rel = getattr(model.fusion, "reliability", None) is not None
    model.fusion.store_attention = rel
    with torch.inference_mode():
        o = model(b, return_bev=True)
        d = cfg["decode"]
        det = decode_detections(o, model.head_grid, d["score_threshold"], d["top_k"], d["nms_iou"], d["max_detections"])[0]
        r = {"sample": s, "det": {k: v.cpu() for k, v in det.items()}}
        if "thermal" in model.modalities:
            t = model.thermal_bev(b)
            r["thermal"] = {k: v[0].cpu() for k, v in t.items()}
            r["thermal_feat"] = o["bev"]["feats"]["thermal"][0].cpu()
        if rel:
            L = model.fusion.last
            k = L["modalities"].index("thermal") if "thermal" in L["modalities"] else None
            if k is not None:
                r["w_thermal"] = L["weights"][0, k].cpu()
    return r


def thermal_rgb(s) -> np.ndarray:
    return (np.repeat(s["thermal"][0].numpy()[..., None], 3, 2) * 255).astype(np.uint8).copy()


def draw_boxes_on_thermal(img: np.ndarray, boxes: torch.Tensor, s, color: str, lw: int = 2) -> None:
    if len(boxes) == 0:
        return
    K, T = s["thermal_K"].numpy(), s["T_thermal_from_lidar"].numpy()
    rgb = tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
    for c in box_corners_lidar(boxes.double()).numpy():
        uv, z, _ = project_points(K, T, c, (10 ** 6, 10 ** 6), 0.5)
        if not (z > 0.5).all():
            continue
        x0, y0 = uv.min(0).astype(int)
        x1, y1 = uv.max(0).astype(int)
        if x1 < 0 or y1 < 0 or x0 >= THERMAL_HW[1] or y0 >= THERMAL_HW[0]:
            continue
        cv2.rectangle(img, (x0, y0), (x1, y1), rgb, lw)


def ext(g):
    return (g.x_range[0], g.x_range[1], g.y_range[0], g.y_range[1])


def pick_frames(root: Path, n: int, seed: int) -> list[str]:
    from argus_bev.datasets.stf import StfFrame
    from argus_bev.calibration.stf import StfCalibration
    calib = StfCalibration.from_dir(root)
    ids = read_stf_split(root / "splits/test_clear_day.txt") + read_stf_split(root / "splits/test_clear_night.txt")
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    out, used = [], set()
    for fid in ids:
        if recording_of(fid) in used:
            continue
        fr = StfFrame(fid, root, calib)
        th = fr.thermal
        if th is None or th.std() < 10:
            continue
        objs = [o for o in fr.objects if o.is_box and o.cls in ("PassengerCar", "Pedestrian")]
        if sum(o.cls == "PassengerCar" for o in objs) < 2:
            continue
        used.add(recording_of(fid))
        out.append(fid)
        if len(out) >= n:
            break
    return out


def consecutive_run(root: Path, splits: tuple[str, ...] = ("dense_fog_day",)) -> list[str]:
    """Longest run of labelled frames (index step 10 = 1 s at 10 Hz) with thermal in one recording of the
    given held-out splits (never used for training)."""
    ids = sorted(sum((read_stf_split(root / f"splits/{s}.txt") for s in splits), []))
    ids = [i for i in ids if (root / "fir_axis" / f"{i}.tiff").is_file()]
    best, cur = [], []
    for fid in ids:
        if cur and recording_of(fid) == recording_of(cur[-1]) and int(fid[-5:]) - int(cur[-1][-5:]) == 10:
            cur.append(fid)
        else:
            cur = [fid]
        if len(cur) > len(best):
            best = list(cur)
    return best


def plot_bev_features(models, root: Path, out: Path, fids: list[str], device) -> None:
    m, cfg = models["thermal"]
    g = m.head_grid
    cm = matplotlib.colormaps["viridis"].copy()
    cm.set_bad("#202020")
    fig, ax = plt.subplots(len(fids), 5, figsize=(22, 4.6 * len(fids)), gridspec_kw={"width_ratios": [2.2, 1, 1, 1, 1]})
    for row, fid in zip(np.atleast_2d(ax), fids):
        r = infer(m, cfg, root, fid, device)
        s, t = r["sample"], r["thermal"]
        valid = t["mask"][0] > 0
        img = thermal_rgb(s)
        draw_boxes_on_thermal(img, s["gt_boxes"], s, GT_C)
        row[0].imshow(img); row[0].set_axis_off(); row[0].set_title(f"STF {fid} thermal (labels green)", fontsize=10)
        panels = [(np.log1p(t["count"][0].numpy()), "log(1 + LiDAR pts seeing thermal)", "magma", None),
                  (np.where(valid, t["cues"][0].numpy(), np.nan), "mean thermal intensity per cell", cm, (0, 1)),
                  (pca_rgb(r["thermal_feat"], valid), "thermal BEV features (PCA)", None, None),
                  (np.where(valid, r["w_thermal"][0].numpy(), np.nan) if "w_thermal" in r else None, "reliability weight w_thermal", cm, (0, 1))]
        for a, (data, title, cmap, lim) in zip(row[1:], panels):
            a.set_facecolor("#202020")
            if data is not None:
                kw = {} if lim is None else {"vmin": lim[0], "vmax": lim[1]}
                im = a.imshow(data, origin="lower", extent=ext(g), cmap=cmap, **kw)
                if cmap is not None:
                    plt.colorbar(im, ax=a, fraction=0.046)
            boxes_bev(a, s["gt_boxes"], GT_C, lw=0.8)
            a.set(xlim=g.x_range, ylim=g.y_range, aspect="equal", title=title)
            a.title.set_fontsize(9)
            a.tick_params(labelsize=7)
    fig.suptitle("Thermal -> BEV: LiDAR-anchored point painting with the estimated thermal calibration "
                 "(cells without a LiDAR point in the thermal view are masked)", fontsize=12)
    fig.tight_layout()
    save(fig, out / "thermal_bev_features.png", dpi=90)


def draw_boxes_on_rgb(img: np.ndarray, boxes: torch.Tensor, K: np.ndarray, T: np.ndarray, color: str, lw: int) -> None:
    rgb = tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
    for c in box_corners_lidar(boxes.double()).numpy() if len(boxes) else []:
        uv, z, _ = project_points(K, T, c, (10 ** 6, 10 ** 6), 0.5)
        if not (z > 0.5).all():
            continue
        x0, y0 = uv.min(0).astype(int)
        x1, y1 = uv.max(0).astype(int)
        if x1 < 0 or y1 < 0 or x0 >= img.shape[1] or y0 >= img.shape[0]:
            continue
        cv2.rectangle(img, (x0, y0), (x1, y1), rgb, lw)


def plot_detections(models, root: Path, out: Path, fids: list[str], device) -> None:
    """Same frame in RGB (released P2) and thermal (estimated calibration): labels, LiDAR-only and
    LiDAR+thermal (reliability) detections; BEV on the right."""
    from argus_bev.calibration.stf import StfCalibration
    from argus_bev.datasets.stf import StfFrame
    calib = StfCalibration.from_dir(root)
    K_rgb, T_rgb = calib.P2[:, :3].numpy().astype(np.float64), calib.T_rect_from_lidar.numpy().astype(np.float64)
    fig, ax = plt.subplots(len(fids), 3, figsize=(22, 4.6 * len(fids)), gridspec_kw={"width_ratios": [2.0, 1.33, 1]})
    for row, fid in zip(np.atleast_2d(ax), fids):
        res = {k: infer(m, cfg, root, fid, device) for k, (m, cfg) in models.items()}
        g = models["thermal"][0].head_grid
        s = res["thermal"]["sample"]
        rgb = np.ascontiguousarray(StfFrame(fid, root, calib).image_left)
        for boxes, color, lw in [(s["gt_boxes"], GT_C, 5), (res["lidar_only"]["det"]["boxes"], LID_C, 3), (res["thermal"]["det"]["boxes"], TH_C, 3)]:
            draw_boxes_on_rgb(rgb, boxes, K_rgb, T_rgb, color, lw)
        row[0].imshow(rgb); row[0].set_axis_off()
        row[0].set_title(f"{fid}  RGB left (released calibration)", fontsize=10)
        th = thermal_rgb(s)
        draw_boxes_on_thermal(th, s["gt_boxes"], s, GT_C, 2)
        draw_boxes_on_thermal(th, res["lidar_only"]["det"]["boxes"], s, LID_C, 1)
        draw_boxes_on_thermal(th, res["thermal"]["det"]["boxes"], s, TH_C, 1)
        row[1].imshow(th); row[1].set_axis_off()
        row[1].set_title("thermal (estimated calibration, narrower view)", fontsize=10)
        b = row[2]
        b.set_facecolor("black")
        lid = lidar_points(res["lidar_only"]["sample"])
        b.scatter(lid[:, 0], lid[:, 1], s=0.3, c="0.6", linewidths=0)
        boxes_bev(b, s["gt_boxes"], GT_C, lw=1.2)
        boxes_bev(b, res["lidar_only"]["det"]["boxes"], LID_C, lw=1.0)
        boxes_bev(b, res["thermal"]["det"]["boxes"], TH_C, lw=1.0)
        b.set(xlim=g.x_range, ylim=g.y_range, aspect="equal")
        b.set_title(f"BEV: LiDAR-only {len(res['lidar_only']['det']['boxes'])} / LiDAR+thermal {len(res['thermal']['det']['boxes'])} detections", fontsize=9)
    fig.suptitle("STF clear test frames: labels (green), LiDAR-only detections (blue), LiDAR+thermal reliability-fusion "
                 "detections (red), projected into the real RGB and thermal images", fontsize=12)
    fig.tight_layout()
    save(fig, out / "detections_rgb_vs_thermal.png", dpi=85)


def fusion_gif(models, root: Path, out: Path, fids: list[str], device, split: str) -> None:
    """Consecutive real frames: RGB and thermal with labels and both models' detections, BEV, and the
    learned per-cell thermal weight of the reliability model."""
    from argus_bev.calibration.stf import StfCalibration
    from argus_bev.datasets.stf import StfFrame
    calib = StfCalibration.from_dir(root)
    K_rgb, T_rgb = calib.P2[:, :3].numpy().astype(np.float64), calib.T_rect_from_lidar.numpy().astype(np.float64)
    m, cfg = models["thermal"]
    g = m.head_grid
    cm = matplotlib.colormaps["viridis"].copy()
    cm.set_bad("#202020")
    frames = []
    for fid in fids:
        res = {k: infer(mm, cc, root, fid, device) for k, (mm, cc) in models.items()}
        r = res["thermal"]
        s, t = r["sample"], r["thermal"]
        fig = plt.figure(figsize=(19, 4.3), dpi=65)
        gs = fig.add_gridspec(1, 4, width_ratios=[1.9, 1.27, 1, 1])
        rgb = np.ascontiguousarray(StfFrame(fid, root, calib).image_left)
        for boxes, color, lw in [(s["gt_boxes"], GT_C, 6), (res["lidar_only"]["det"]["boxes"], LID_C, 4), (r["det"]["boxes"], TH_C, 4)]:
            draw_boxes_on_rgb(rgb, boxes, K_rgb, T_rgb, color, lw)
        a = fig.add_subplot(gs[0]); a.imshow(rgb); a.set_axis_off(); a.set_title("RGB left", fontsize=10)
        img = thermal_rgb(s)
        draw_boxes_on_thermal(img, s["gt_boxes"], s, GT_C, 2)
        draw_boxes_on_thermal(img, res["lidar_only"]["det"]["boxes"], s, LID_C, 1)
        draw_boxes_on_thermal(img, r["det"]["boxes"], s, TH_C, 1)
        a = fig.add_subplot(gs[1]); a.imshow(img); a.set_axis_off()
        a.set_title("thermal " + ("(present)" if float(s["presence"][3]) > 0 else "(ABSENT / flat)"), fontsize=10)
        b = fig.add_subplot(gs[2])
        b.set_facecolor("black")
        lid = lidar_points(s)
        b.scatter(lid[:, 0], lid[:, 1], s=0.3, c="0.6", linewidths=0)
        boxes_bev(b, s["gt_boxes"], GT_C, lw=1.0)
        boxes_bev(b, res["lidar_only"]["det"]["boxes"], LID_C, lw=1.0)
        boxes_bev(b, r["det"]["boxes"], TH_C, lw=1.0)
        b.set(xlim=g.x_range, ylim=g.y_range, aspect="equal"); b.tick_params(labelsize=7)
        b.set_title(f"BEV ({len(lid)} LiDAR pts)", fontsize=10)
        c = fig.add_subplot(gs[3])
        valid = t["mask"][0] > 0
        w = r.get("w_thermal")
        data = np.where(valid, (w[0] if w is not None else t["cues"][0]).numpy(), np.nan)
        c.imshow(data, origin="lower", extent=ext(g), cmap=cm, vmin=0, vmax=1)
        c.set(xlim=g.x_range, ylim=g.y_range, aspect="equal"); c.tick_params(labelsize=7)
        c.set_title("learned weight w_thermal (0-1)" if w is not None else "thermal intensity per cell", fontsize=10)
        fig.suptitle(f"STF {split} {fid} (held out; consecutive labelled frames, 1 s apart): labels green, "
                     f"LiDAR-only blue, LiDAR+thermal red", fontsize=12)
        fig.tight_layout()
        frames.append(figure_to_array(fig))
        plt.close(fig)
    p = out / "thermal_fusion.gif"
    imageio.mimsave(p, frames, duration=0.8, loop=0)
    print("wrote", p.relative_to(REPO_ROOT), f"({len(frames)} frames)")


def run_models(root: Path, out: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {k: load(v, device) for k, v in RUNS.items()}
    fids = pick_frames(root, 3, 0)
    plot_bev_features(models, root, out, fids[:2], device)
    plot_detections(models, root, out, fids, device)
    fusion_gif(models, root, out, consecutive_run(root, ("dense_fog_day",)), device, "dense_fog_day")
