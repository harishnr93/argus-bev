"""Phase 12 demo panels for one ``InferenceResult`` and GIF assembly.

Panels (each a function of an Axes, so the CLI, the demo and tests compose them freely):
  rgb_panel          camera image the model received (degraded if a corruption is active) with projected 3D boxes:
                     predictions coloured by score, ground truth green
  thermal_panel      STF FIR image with predicted boxes projected through the (estimated) thermal calibration
  lidar_panel        3D view of the LiDAR points the model received, coloured by height, with 3D box wireframes
  bev_panel          BEV detections with 2-sigma centre ellipses (localisation uncertainty) coloured by sigma_xy
  depth_panel        stereo depth map (invalid pixels black)
  reliability_panel  per-cell modality weight w_m (Phase 7 reliability network; dark grey = modality invalid there)
  gate_panel         camera gate g of the reliability-guided attention
``demo_figure`` combines them; ``write_gif`` builds small README-friendly GIFs with one shared palette.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Ellipse, Polygon  # noqa: E402
from PIL import Image  # noqa: E402

from argus_bev.geometry.boxes import box_corners_lidar, project_box_corners  # noqa: E402
from argus_bev.visualization.kitti import BOX_EDGES, figure_to_array  # noqa: E402

GT_C, PR_C = "#00e676", "#ff3d00"
SCORE_CMAP = plt.get_cmap("autumn_r")
SIG_CMAP = plt.get_cmap("plasma")
SIG_MAX = 0.25           # colour scale for sigma_xy [m]
IMAGE_CONDITIONS = ("rgb_", "motion_cam_rot")   # conditions that change the camera image: show the network image
MOD_LABEL = {"lidar": "LiDAR", "rgb": "RGB", "depth": "stereo depth", "thermal": "thermal"}


def _ext(g) -> list[float]:
    return [g.x_range[0], g.x_range[1], g.y_range[0], g.y_range[1]]


def _points(res) -> np.ndarray:
    s = res.sample
    v, n = s["voxels"], s["num_points"]
    keep = torch.arange(v.shape[1])[None] < n[:, None]
    return v[keep][:, :4].numpy()


def _sigma_xy(res) -> np.ndarray:
    if res.sigma is None or not {"x", "y"} <= set(res.sigma_components):
        return np.full(len(res.scores), np.nan)
    c = list(res.sigma_components)
    return np.hypot(res.sigma[:, c.index("x")].numpy(), res.sigma[:, c.index("y")].numpy())


def _draw_projected(ax, boxes: torch.Tensor, T: torch.Tensor, P: torch.Tensor, hw: tuple[int, int], colors, lw: float) -> None:
    if len(boxes) == 0:
        return
    uv, front = project_box_corners(box_corners_lidar(boxes.double()), T.double(), P.double())
    for c, ok, col in zip(uv.numpy(), front.numpy(), colors):
        if not ok.all():
            continue
        if c[:, 0].max() < 0 or c[:, 0].min() > hw[1] or c[:, 1].max() < 0 or c[:, 1].min() > hw[0]:
            continue
        for a, b in BOX_EDGES:
            ax.plot(*c[[a, b]].T, color=col, lw=lw)


def rgb_panel(ax, res, title: str | None = None) -> None:
    s, fr = res.sample, res.frame
    calib = getattr(fr, "calib", None)
    degraded = res.condition.startswith(IMAGE_CONDITIONS)
    if degraded and "image" in s and "P" in s:          # the (corrupted) network image the model received
        img, P = s["image"].permute(1, 2, 0).numpy(), s["P"]
    else:                                               # full-resolution left image
        img, P = fr.image_left, getattr(calib, "P2", None)
    missing = "rgb" in res.modalities and "rgb" not in res.used
    ax.imshow(np.zeros_like(img) if missing else img)
    hw = img.shape[:2]
    T = getattr(calib, "T_rect_from_lidar", None)
    if T is not None and P is not None:
        P = torch.as_tensor(P)
        if res.gt_boxes is not None and len(res.gt_boxes):
            _draw_projected(ax, res.gt_boxes, T, P, hw, [GT_C] * len(res.gt_boxes), 1.6)
        _draw_projected(ax, res.boxes, T, P, hw, [SCORE_CMAP(float(v)) for v in res.scores], 1.2)
    if missing:
        ax.text(10, 12, "RGB not available (presence 0)", color="white", ha="left", va="top", fontsize=10)
    ax.set(xlim=(0, hw[1]), ylim=(hw[0], 0))
    ax.set_axis_off()
    ax.set_title(title or f"camera + 3D boxes ({len(res.scores)} detections; GT green)", fontsize=9)


def thermal_panel(ax, res, title: str | None = None) -> None:
    s = res.sample
    if "thermal" not in s:
        ax.set_axis_off()
        ax.set_title("thermal: not available in this dataset", fontsize=9)
        return
    th = s["thermal"][0].numpy()
    missing = "thermal" in res.modalities and "thermal" not in res.used
    ax.imshow(np.zeros_like(th) if missing else th, cmap="inferno", vmin=0, vmax=1)
    K, T = s["thermal_K"].double(), s["T_thermal_from_lidar"].double()
    P = torch.cat([K, torch.zeros(3, 1, dtype=K.dtype)], 1)
    hw = th.shape
    if res.gt_boxes is not None and len(res.gt_boxes):
        _draw_projected(ax, res.gt_boxes, T, P, hw, [GT_C] * len(res.gt_boxes), 1.4)
    _draw_projected(ax, res.boxes, T, P, hw, ["white"] * len(res.boxes), 1.2)
    ax.set(xlim=(0, hw[1]), ylim=(hw[0], 0))
    ax.set_axis_off()
    ax.set_title(title or "thermal (FIR, estimated calibration): predictions white, GT green" + (" - MISSING" if missing else ""), fontsize=9)


def lidar_panel(ax, res, max_range: float | None = None, title: str | None = None) -> None:
    p = _points(res)
    g = res.grid
    xr = (g.x_range[0], max_range or g.x_range[1])
    if len(p) > 20000:
        p = p[np.random.default_rng(0).choice(len(p), 20000, replace=False)]
    ax.scatter(p[:, 0], p[:, 1], p[:, 2], c=np.clip(p[:, 2], -2.5, 1.0), cmap="viridis", s=0.25, linewidths=0)
    for boxes, col, lw in ((res.gt_boxes, GT_C, 1.4), (res.boxes, PR_C, 1.0)):
        if boxes is None or not len(boxes):
            continue
        for c in box_corners_lidar(boxes.double()).numpy():
            for a, b in BOX_EDGES:
                ax.plot(*c[[a, b]].T, color=col, lw=lw)
    ax.set(xlim=xr, ylim=g.y_range, zlim=(-3, 2))
    ax.set_box_aspect((xr[1] - xr[0], g.y_range[1] - g.y_range[0], 8), zoom=1.45)
    ax.view_init(elev=24, azim=-165)
    ax.tick_params(labelsize=5, pad=0)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor((0.08, 0.08, 0.08, 1.0))
    ax.set_title(title or f"LiDAR ({len(_points(res))} points in pillars; colour = height)", fontsize=9)


def bev_panel(ax, res, title: str | None = None, ellipses: bool = True, colorbar: bool = True) -> None:
    g = res.grid
    ax.set_facecolor("black")
    p = _points(res)
    ax.scatter(p[:, 0], p[:, 1], s=0.2, c="0.6", linewidths=0)
    if res.gt_boxes is not None:
        for c in box_corners_lidar(res.gt_boxes.double())[:, :4, :2].numpy() if len(res.gt_boxes) else []:
            ax.add_patch(Polygon(c, closed=True, fill=False, ec=GT_C, lw=2.0))
    sxy = _sigma_xy(res)
    for k, c in enumerate(box_corners_lidar(res.boxes.double())[:, :4, :2].numpy() if len(res.boxes) else []):
        col = SIG_CMAP(min(sxy[k] / SIG_MAX, 1.0)) if np.isfinite(sxy[k]) else SCORE_CMAP(float(res.scores[k]))
        ax.add_patch(Polygon(c, closed=True, fill=False, ec=col, lw=1.1))
        if ellipses and np.isfinite(sxy[k]):
            ci = list(res.sigma_components)
            sx, sy = float(res.sigma[k, ci.index("x")]), float(res.sigma[k, ci.index("y")])
            ax.add_patch(Ellipse((float(res.boxes[k, 0]), float(res.boxes[k, 1])), 4 * sx, 4 * sy, fill=False, ec=col, lw=0.9, ls="--"))
    ax.set(xlim=g.x_range, ylim=g.y_range, aspect="equal")
    ax.tick_params(labelsize=6)
    has = np.isfinite(sxy).any()
    unc = (f" - colour = predicted sigma_xy (median {100 * np.nanmedian(sxy):.0f} cm), dashed = 2-sigma ellipse"
           if has else " (colour = score)")
    ax.set_title(title or "BEV detections" + unc, fontsize=8.5)
    if has and colorbar:
        sm = plt.cm.ScalarMappable(cmap=SIG_CMAP, norm=plt.Normalize(0, 100 * SIG_MAX))
        ax.figure.colorbar(sm, ax=ax, shrink=0.75, pad=0.01, label="sigma_xy [cm] (raw)")


def depth_panel(ax, res, vmax: float = 50.0, title: str | None = None) -> None:
    s = res.sample
    if "depth" not in s:
        ax.set_axis_off()
        ax.set_title("stereo depth: not used by this model", fontsize=9)
        return
    d = s["depth"].float().numpy()
    v = s["valid"].numpy().astype(bool)
    missing = "depth" in res.modalities and "depth" not in res.used
    cm = plt.get_cmap("turbo").copy()
    cm.set_bad("black")
    ax.imshow(np.ma.masked_where(~v | missing, d), cmap=cm, vmin=0, vmax=vmax)
    ax.set_axis_off()
    frac = 0.0 if missing else float(v.mean())
    ax.set_title(title or f"stereo depth (SGBM, 0-{vmax:.0f} m; valid {100 * frac:.0f} %)" + (" - MISSING" if missing else ""), fontsize=9)


def reliability_panel(ax, res, m: str, title: str | None = None):
    r = res.reliability
    g = res.grid
    if r is None or m not in r["modalities"]:
        ax.set_axis_off()
        ax.set_title(f"w {MOD_LABEL.get(m, m)}: n/a", fontsize=9)
        return None
    k = r["modalities"].index(m)
    cm = plt.get_cmap("viridis").copy()
    cm.set_bad("#202020")
    w = np.where(r["valid"][m], r["weights"][k], np.nan)
    im = ax.imshow(w, origin="lower", extent=_ext(g), cmap=cm, vmin=0, vmax=1)
    mean = np.nanmean(w) if np.isfinite(w).any() else float("nan")
    ax.set(xlim=g.x_range, ylim=g.y_range, aspect="equal")
    ax.tick_params(labelsize=6)
    lab = MOD_LABEL.get(m, m)
    stat = f"mean {mean:.2f}" if np.isfinite(mean) else "stream absent: w = 0"
    ax.set_title(title or f"reliability w {lab} ({stat})", fontsize=9)
    return im


def gate_panel(ax, res, title: str | None = None):
    r = res.reliability
    g = res.grid
    if r is None or r.get("gate") is None:
        ax.set_axis_off()
        ax.set_title("camera gate: n/a", fontsize=9)
        return None
    cov = r["covered"] if r.get("covered") is not None else np.ones_like(r["gate"], bool)
    gm = np.where(cov, r["gate"], np.nan)
    cm = plt.get_cmap("magma").copy()
    cm.set_bad("#202020")
    im = ax.imshow(gm, origin="lower", extent=_ext(g), cmap=cm, vmin=0, vmax=1)
    ax.set(xlim=g.x_range, ylim=g.y_range, aspect="equal")
    ax.tick_params(labelsize=6)
    stat = f"mean {np.nanmean(gm):.2f}" if np.isfinite(gm).any() else "no camera key: g = 0"
    ax.set_title(title or f"camera/thermal gate g ({stat})", fontsize=9)
    return im


def demo_figure(res, title: str = "") -> np.ndarray:
    """3 x 4 panel overview of one result (RGB/thermal, depth, LiDAR, BEV + uncertainty, reliability, gate)."""
    has_thermal = "thermal" in res.modalities
    fig = plt.figure(figsize=(17, 10.5))
    gs = fig.add_gridspec(3, 4, height_ratios=[0.75, 1.35, 1.0], hspace=0.22, wspace=0.16,
                          left=0.03, right=0.97, top=0.93, bottom=0.04)
    if has_thermal:
        thermal_panel(fig.add_subplot(gs[0, :2]), res)
        ax = fig.add_subplot(gs[0, 2:])
        try:
            rgb_panel(ax, res, "RGB (not used by this model) - for reference")
        except Exception:                                                  # noqa: BLE001
            ax.set_axis_off()
    else:
        rgb_panel(fig.add_subplot(gs[0, :2]), res)
        depth_panel(fig.add_subplot(gs[0, 2:]), res)
    lidar_panel(fig.add_subplot(gs[1, :2], projection="3d"), res)
    bev_panel(fig.add_subplot(gs[1, 2:]), res)
    mods = [m for m in res.modalities][:3]
    im, rel_axes = None, []
    for i, m in enumerate(mods):
        a = fig.add_subplot(gs[2, i])
        rel_axes.append(a)
        im = reliability_panel(a, res, m) or im
    for i in range(len(mods), 3):
        fig.add_subplot(gs[2, i]).set_axis_off()
    gax = fig.add_subplot(gs[2, 3])
    gi = gate_panel(gax, res)
    if im is not None:
        fig.colorbar(im, ax=rel_axes, shrink=0.8, label="modality weight w_m", pad=0.01)
    if gi is not None:
        fig.colorbar(gi, ax=[gax], shrink=0.8, pad=0.01)
    fig.suptitle(title or f"frame {res.frame_id} | condition {res.condition} | sensors used: {', '.join(res.used)}",
                 fontsize=12, y=0.995)
    arr = figure_to_array(fig)
    plt.close(fig)
    return arr


def compact_figure(res, title: str) -> np.ndarray:
    """Camera (or thermal) + BEV side by side: one frame of a sequence / degradation GIF."""
    fig = plt.figure(figsize=(15, 4.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.25, 1.0, 1.0], wspace=0.06, left=0.01, right=0.99, top=0.86, bottom=0.07)
    if "thermal" in res.modalities:
        thermal_panel(fig.add_subplot(gs[0, 0]), res)
    else:
        rgb_panel(fig.add_subplot(gs[0, 0]), res)
    bev_panel(fig.add_subplot(gs[0, 1]), res, "BEV (GT green)", colorbar=False)
    if res.reliability is not None:
        cams = [m for m in res.reliability["modalities"] if m != "lidar"]
        if cams:
            reliability_panel(fig.add_subplot(gs[0, 2]), res, cams[-1])
        else:
            gate_panel(fig.add_subplot(gs[0, 2]), res)
    else:
        depth_panel(fig.add_subplot(gs[0, 2]), res)
    fig.suptitle(title, fontsize=10.5)
    arr = figure_to_array(fig)
    plt.close(fig)
    return arr


def save_png(arr: np.ndarray, path: Path, width: int | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(arr[..., :3])
    if width and im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    im.save(path, optimize=True)
    return path


def write_gif(frames: Sequence[np.ndarray], path: Path, width: int = 1100, ms: int = 900, colors: int = 192) -> Path:
    """Downscaled GIF with one palette computed from every frame (small files, no palette flicker)."""
    h = min(f.shape[0] for f in frames)
    w = min(f.shape[1] for f in frames)
    scale = min(1.0, width / w)
    pil = [Image.fromarray(f[:h, :w, :3]).resize((round(w * scale), round(h * scale)), Image.LANCZOS) for f in frames]
    mosaic = Image.new("RGB", (pil[0].width, pil[0].height * len(pil)))
    for k, im in enumerate(pil):
        mosaic.paste(im, (0, k * pil[0].height))
    pal = mosaic.quantize(colors=colors, method=Image.MEDIANCUT)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in pil]
    path.parent.mkdir(parents=True, exist_ok=True)
    q[0].save(path, save_all=True, append_images=q[1:], duration=ms, loop=0, optimize=True)
    return path
