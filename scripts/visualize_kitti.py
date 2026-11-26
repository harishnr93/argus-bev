#!/usr/bin/env python
"""Phase 2 visualizations from real KITTI frames (all geometry via argus_bev).

Outputs (results/visualizations/phase_02/):
  lidar_on_image_<id>.png        LiDAR projected into camera 2 and camera 3 + 3D GT boxes
  pointcloud_boxes_<id>.png      3D point cloud with GT boxes + BEV view
  bev_occupancy_<id>.png         BEV point count and max-height maps (config grid) with boxes and FOV
  sensor_frames_<id>.png         LiDAR and camera frames placed by the real calibration
  stereo_depth_<id>.png          SGBM disparity, stereo vs LiDAR depth, stereo back-projection in BEV
  kitti_frames.gif               multi-frame walkthrough (image+LiDAR+boxes | BEV)
  alignment_perturbation.gif     the same frame with a yaw error added to the extrinsic, -2..+2 deg

    python scripts/visualize_kitti.py
    python scripts/visualize_kitti.py --frame 000008 --gif-frames 40
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from argus_bev.datasets.kitti import KittiFrame, KittiObjectDataset  # noqa: E402
from argus_bev.depth.stereo import compute_disparity  # noqa: E402
from argus_bev.geometry.bev_grid import BEVGrid  # noqa: E402
from argus_bev.geometry.projection import (  # noqa: E402
    backproject_depth_map, disparity_to_depth, project_lidar_to_image,
)
from argus_bev.geometry.transforms import rotation_matrix, to_homogeneous_4x4, transform_points  # noqa: E402
from argus_bev.utils.config import load_config  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402
from argus_bev.visualization.kitti import (  # noqa: E402
    draw_bev, draw_boxes_on_image, draw_lidar_on_image, draw_points_3d, draw_sensor_frames, figure_to_array,
    frame_panel,
)

log = get_logger("visualize_kitti")
REQUIRE = ("velodyne", "image_2", "image_3", "calib", "label_2")


def save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    log.info("wrote %s", path)


def pick_frame(ds: KittiObjectDataset) -> str:
    """Frame with the most labelled cars among the first 100 (a busy, informative scene)."""
    best = max(ds.frame_ids[:100], key=lambda i: len(KittiFrame(i, ds.root).annotated_objects(("Car",))))
    return best


def plot_lidar_on_image(f: KittiFrame, out: Path) -> None:
    boxes, names = f.boxes_lidar()
    fig, axes = plt.subplots(2, 1, figsize=(14, 9))
    for ax, cam, img in ((axes[0], 2, f.image_left), (axes[1], 3, f.image_right)):
        n = draw_lidar_on_image(ax, img, f.points, f.calib, cam=cam, point_size=1.5)
        draw_boxes_on_image(ax, boxes, names, f.calib, cam=cam)
        ax.set_title(f"camera {cam} ({'left' if cam == 2 else 'right'}): {n} LiDAR points, colour = depth (0-70 m); "
                     f"3D GT boxes projected with P{cam} (thick = front face)", fontsize=10)
    fig.suptitle(f"KITTI {f.frame_id}: u = pi(P_i R0_rect Tr_velo_to_cam p_lidar)", fontsize=11)
    fig.tight_layout()
    save(fig, out / f"lidar_on_image_{f.frame_id}.png")


def plot_pointcloud(f: KittiFrame, grid: BEVGrid, out: Path) -> None:
    boxes, names = f.boxes_lidar()
    fig = plt.figure(figsize=(16, 7))
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    draw_points_3d(ax3, f.points, boxes, names)
    ax3.set_title("LiDAR points (grey) with GT boxes in the LiDAR frame; points inside a box in its colour", fontsize=10)
    ax = fig.add_subplot(1, 2, 2)
    p = f.points
    keep = (p[:, 0] > 0) & (p[:, 0] < 45) & (np.abs(p[:, 1]) < 22)
    ax.scatter(p[keep, 1], p[keep, 0], c=p[keep, 2], s=0.4, cmap="viridis", vmin=-2.5, vmax=1, linewidths=0)
    draw_bev(ax, p[:0], grid, boxes, names)   # boxes + axes only
    ax.set(xlim=(22, -22), ylim=(0, 45))
    ax.set_title("Top view: points and boxes (x forward up, y left)", fontsize=10)
    fig.suptitle(f"KITTI {f.frame_id}: {len(f.points)} points, {len(names)} labelled objects", fontsize=11)
    fig.tight_layout()
    save(fig, out / f"pointcloud_boxes_{f.frame_id}.png")


def plot_bev(f: KittiFrame, grid: BEVGrid, out: Path) -> None:
    boxes, names = f.boxes_lidar()
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.5))
    for ax, mode in zip(axes, ("count", "max_z")):
        im, label = draw_bev(ax, f.points, grid, boxes, names, f.calib, f.image_hw[1], mode=mode)
        fig.colorbar(im, ax=ax, shrink=0.7, label=label)
        ax.set_title(f"{'occupancy' if mode == 'count' else 'max height'} at {grid.resolution} m "
                     f"({grid.nx} x {grid.ny} cells)", fontsize=10)
    fig.suptitle(f"KITTI {f.frame_id}: BEV rasterisation of the config grid; dashed = camera-2 field of view", fontsize=11)
    fig.tight_layout()
    save(fig, out / f"bev_occupancy_{f.frame_id}.png")


def plot_sensor_frames(f: KittiFrame, out: Path) -> None:
    fig = plt.figure(figsize=(13, 5))
    draw_sensor_frames(fig, f.calib, f.image_hw)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    save(fig, out / f"sensor_frames_{f.frame_id}.png")


def plot_stereo(f: KittiFrame, grid: BEVGrid, out: Path) -> dict[str, float]:
    c = f.calib
    disp = compute_disparity(f.image_left, f.image_right)
    fx, b = c.K(2)[0, 0].item(), c.stereo_baseline_23
    depth, valid = disparity_to_depth(torch.from_numpy(np.nan_to_num(disp, nan=0.0)).double(), fx, b)
    valid &= depth < 60
    pts_rect, _ = backproject_depth_map(depth, c.P2, valid)
    stereo_lidar = transform_points(c.T_lidar_from_rect, pts_rect).numpy()

    pr = project_lidar_to_image(torch.from_numpy(f.points[:, :3]).double(), c.T_rect_from_lidar, c.P2, f.image_hw)
    m = pr.in_view & (pr.depth > 3) & (pr.depth < 60)
    u, v = pr.uv[m, 0].round().long().numpy(), pr.uv[m, 1].round().long().numpy()
    u = u.clip(0, f.image_hw[1] - 1); v = v.clip(0, f.image_hw[0] - 1)
    zs = depth.numpy()[v, u]
    ok = valid.numpy()[v, u]
    zl = pr.depth[m].numpy()
    rel = np.abs(zs[ok] - zl[ok]) / zl[ok]

    fig = plt.figure(figsize=(15, 8.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.35])
    a0 = fig.add_subplot(gs[0, :2]); a0.imshow(disp, cmap="magma"); a0.set_axis_off()
    a0.set_title(f"SGBM disparity (left = cam2); valid {np.isfinite(disp).mean():.0%} of pixels", fontsize=10)
    a1 = fig.add_subplot(gs[0, 2])
    a1.hexbin(zl[ok], zs[ok], gridsize=60, bins="log", cmap="viridis", extent=(3, 60, 3, 60))
    a1.plot([3, 60], [3, 60], "r--", lw=1)
    a1.set(xlabel="LiDAR depth [m]", ylabel="stereo depth fx*b/d [m]",
           title=f"median |rel. error| {np.median(rel):.3f} (n={ok.sum()})")
    a2 = fig.add_subplot(gs[1, :])
    p = f.points
    keep = (p[:, 0] > 0) & (p[:, 0] < 60) & (np.abs(p[:, 1]) < 25)
    s = stereo_lidar[(stereo_lidar[:, 0] < 60) & (np.abs(stereo_lidar[:, 1]) < 25)]
    s = s[np.random.default_rng(0).choice(len(s), min(len(s), 60000), replace=False)]
    a2.scatter(s[:, 0], s[:, 1], s=0.3, c="#e67e22", alpha=0.5, linewidths=0, label="stereo back-projected (cam2 -> LiDAR frame)")
    a2.scatter(p[keep, 0], p[keep, 1], s=0.3, c="#1f3b73", linewidths=0, label="LiDAR")
    a2.set(xlim=(0, 60), ylim=(-25, 25), aspect="equal", xlabel="x [m] (forward)", ylabel="y [m] (left)")
    a2.legend(markerscale=15, fontsize=8, loc="upper left")
    a2.set_title("Top view: X = T_lidar<-rect K^-1 (w [u, v, 1] - p4), w = fx b / d", fontsize=10)
    fig.suptitle(f"KITTI {f.frame_id}: stereo depth back-projection (baseline {b:.4f} m, fx {fx:.1f} px)", fontsize=11)
    fig.tight_layout()
    save(fig, out / f"stereo_depth_{f.frame_id}.png")
    return {"median_rel_error": float(np.median(rel)), "n": int(ok.sum())}


def make_gif(ds: KittiObjectDataset, grid: BEVGrid, n: int, out: Path) -> None:
    frames = [frame_panel(ds[i], grid, title=f"[{i + 1}/{min(n, len(ds))}] ") for i in range(min(n, len(ds)))]
    path = out / "kitti_frames.gif"
    imageio.mimsave(path, frames, duration=0.9, loop=0)
    log.info("wrote %s (%d frames)", path, len(frames))


def make_perturbation_gif(f: KittiFrame, out: Path, max_deg: float = 2.0, steps: int = 9) -> None:
    """Same frame, LiDAR re-projected with a growing yaw error: misalignment becomes visible."""
    ramp = np.linspace(-max_deg, max_deg, steps)
    seq = np.concatenate([[0.0], ramp, ramp[::-1][1:], [0.0]])
    boxes, names = f.boxes_lidar()
    T0 = f.calib.T_rect_from_lidar
    frames = []
    for deg in seq:
        fig, ax = plt.subplots(figsize=(12, 3.9), dpi=80)
        T = T0 @ to_homogeneous_4x4(rotation_matrix("z", math.radians(float(deg))))
        pr = project_lidar_to_image(torch.from_numpy(f.points[:, :3]).double(), T, f.calib.P2, f.image_hw)
        v = pr.in_view
        ax.imshow(f.image_left)
        ax.scatter(pr.uv[v, 0], pr.uv[v, 1], c=pr.depth[v].clamp(max=70), s=1.2, cmap="turbo", vmin=0, vmax=70, linewidths=0)
        draw_boxes_on_image(ax, boxes, names, f.calib)
        ax.set_xlim(-0.5, f.image_hw[1] - 0.5); ax.set_ylim(f.image_hw[0] - 0.5, -0.5); ax.set_axis_off()
        status = "KITTI calibration (aligned)" if abs(deg) < 1e-9 else "misaligned"
        ax.set_title(f"KITTI {f.frame_id}: yaw error {deg:+.1f} deg added to Tr_velo_to_cam ({status}); "
                     "boxes use the true calibration", fontsize=10)
        fig.tight_layout()
        frames.append(figure_to_array(fig))
        plt.close(fig)
    path = out / "alignment_perturbation.gif"
    imageio.mimsave(path, frames, duration=[1.5 if abs(d) < 1e-9 else 0.5 for d in seq], loop=0)
    log.info("wrote %s (%d frames)", path, len(frames))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(REPO_ROOT / "data/kitti/object"))
    ap.add_argument("--config", default=str(REPO_ROOT / "configs/base.yaml"))
    ap.add_argument("--frame", default=None, help="frame id for the single-frame figures (default: busiest)")
    ap.add_argument("--gif-frames", type=int, default=30)
    ap.add_argument("--out", default=str(REPO_ROOT / "results/visualizations/phase_02"))
    args = ap.parse_args()

    grid = BEVGrid.from_config(load_config(args.config)["bev"])
    ds = KittiObjectDataset(args.root, require=REQUIRE)
    if not len(ds):
        log.error("no complete KITTI frames under %s; run scripts/download_kitti.py first", args.root)
        return 1
    fid = args.frame or pick_frame(ds)
    f = ds.frame(fid)
    out = Path(args.out)
    log.info("dataset: %d complete frames; figures for frame %s", len(ds), fid)
    plot_lidar_on_image(f, out)
    plot_pointcloud(f, grid, out)
    plot_bev(f, grid, out)
    plot_sensor_frames(f, out)
    log.info("stereo vs LiDAR: %s", plot_stereo(f, grid, out))
    make_gif(ds, grid, args.gif_frames, out)
    make_perturbation_gif(f, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
