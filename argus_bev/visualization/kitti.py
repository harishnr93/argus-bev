"""KITTI plots: LiDAR-on-image, 3D boxes, BEV occupancy, sensor-frame diagram, stereo depth, GIF panels.

Every plot is computed from real data through ``argus_bev.geometry`` / ``argus_bev.calibration``,
so a convention error in the library shows up as visible misalignment here.
"""

from __future__ import annotations

from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

from argus_bev.calibration.kitti import KittiCalibration  # noqa: E402
from argus_bev.datasets.kitti import KittiFrame  # noqa: E402
from argus_bev.geometry.bev_grid import BEVGrid, rasterize_points  # noqa: E402
from argus_bev.geometry.boxes import box_corners_lidar, points_in_boxes_lidar, project_box_corners  # noqa: E402
from argus_bev.geometry.projection import project_lidar_to_image  # noqa: E402
from argus_bev.geometry.transforms import transform_points  # noqa: E402

CLASS_COLORS = {"Car": "#00e676", "Van": "#00b0ff", "Truck": "#2979ff", "Pedestrian": "#ff1744",
                "Person_sitting": "#ff80ab", "Cyclist": "#ffea00", "Tram": "#d500f9", "Misc": "#bdbdbd"}
BOX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def figure_to_array(fig: Figure) -> np.ndarray:
    """Render a figure to an (H, W, 3) uint8 array (for GIF frames)."""
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def draw_lidar_on_image(ax: Axes, image: np.ndarray, points: np.ndarray, calib: KittiCalibration,
                        cam: int = 2, max_depth: float = 70.0, point_size: float = 1.0) -> int:
    """Show ``image`` with LiDAR points projected into camera ``cam``, coloured by depth. Returns #points drawn."""
    pts = torch.from_numpy(points[:, :3]).double()
    pr = project_lidar_to_image(pts, calib.T_rect_from_lidar, calib.P(cam), image.shape[:2])
    v = pr.in_view
    ax.imshow(image)
    ax.scatter(pr.uv[v, 0], pr.uv[v, 1], c=pr.depth[v].clamp(max=max_depth), s=point_size, cmap="turbo",
               vmin=0, vmax=max_depth, linewidths=0)
    ax.set_xlim(-0.5, image.shape[1] - 0.5)
    ax.set_ylim(image.shape[0] - 0.5, -0.5)
    ax.set_axis_off()
    return int(v.sum())


def draw_boxes_on_image(ax: Axes, boxes_lidar: torch.Tensor, names: Sequence[str], calib: KittiCalibration,
                        cam: int = 2, lw: float = 1.4) -> None:
    """Draw projected 3D box wireframes; the front face is drawn thicker. Boxes behind the camera are skipped."""
    if len(boxes_lidar) == 0:
        return
    uv, ok = project_box_corners(box_corners_lidar(boxes_lidar), calib.T_rect_from_lidar, calib.P(cam))
    for m, name in enumerate(names):
        if not ok[m].all():
            continue
        color = CLASS_COLORS.get(name, "white")
        for a, b in BOX_EDGES:
            front = (a, b) in [(0, 1), (4, 5), (0, 4), (1, 5)]
            ax.plot(uv[m, [a, b], 0], uv[m, [a, b], 1], color=color, lw=lw * (1.8 if front else 1.0))


def draw_bev(ax: Axes, points: np.ndarray, grid: BEVGrid, boxes_lidar: torch.Tensor | None = None,
             names: Sequence[str] = (), calib: KittiCalibration | None = None, image_w: int | None = None,
             mode: str = "max_z") -> tuple[object, str]:
    """Top-down BEV: occupancy (``count``) or max height (``max_z``) per cell, GT boxes, camera FOV.

    Drawn with x (forward) pointing up and y (left) pointing left, as seen from above.
    Returns the image artist and its colour-bar label.
    """
    pts = torch.from_numpy(points[:, :3]).double()
    count, max_z = rasterize_points(pts, grid)
    if mode == "count":
        img = np.log1p(count.numpy().astype(np.float32))
        cmap, label = "magma", "log(1 + points per cell)"
    else:
        img = np.where(count.numpy() > 0, max_z.numpy(), np.nan)
        cmap, label = "viridis", "max z [m]"
    x0, x1 = grid.x_range
    y0, y1 = grid.y_range
    # feat[iy, ix] with x up and y to the left: transpose -> rows = x, cols = y, then flip y.
    im = ax.imshow(img.T[:, ::-1], origin="lower", extent=(y1, y0, x0, x1), cmap=cmap, interpolation="nearest")
    ax.set_facecolor("black")
    if boxes_lidar is not None and len(boxes_lidar):
        corners = box_corners_lidar(boxes_lidar)[:, :4, :2].numpy()
        for c, name in zip(corners, names):
            color = CLASS_COLORS.get(name, "white")
            ax.add_patch(Polygon(c[:, ::-1], closed=True, fill=False, ec=color, lw=1.3))
            front = (c[0] + c[1]) / 2
            ctr = c.mean(axis=0)
            ax.plot([ctr[1], front[1]], [ctr[0], front[0]], color=color, lw=1.3)
    if calib is not None and image_w is not None:
        for u in (-0.5, image_w - 0.5):
            ray = _camera_ray_lidar(calib, 2, u, 50.0)
            origin = calib.camera_center_lidar(2).numpy()
            ax.plot([origin[1], ray[1]], [origin[0], ray[0]], color="white", lw=0.8, ls="--", alpha=0.8)
    ax.plot(0, 0, marker="^", color="red", ms=6)
    ax.set(xlim=(y1, y0), ylim=(x0, x1), xlabel="y [m] (left <-)", ylabel="x [m] (forward)", aspect="equal")
    return im, label


def _camera_ray_lidar(calib: KittiCalibration, cam: int, u: float, depth: float) -> np.ndarray:
    """Point at ``depth`` along the image-centre-row ray through column ``u``, in the LiDAR frame."""
    from argus_bev.geometry.projection import backproject_pixels
    K = calib.K(cam)
    uv = torch.tensor([[u, K[1, 2].item()]], dtype=torch.float64)
    rect = backproject_pixels(uv, torch.tensor([depth], dtype=torch.float64), calib.P(cam))
    return transform_points(calib.T_lidar_from_rect, rect)[0].numpy()


def draw_points_3d(ax: Axes, points: np.ndarray, boxes_lidar: torch.Tensor, names: Sequence[str],
                   max_range: float = 40.0, max_points: int = 25000, seed: int = 0) -> None:
    """3D scatter of LiDAR points (subsampled, within ``max_range`` ahead) with GT box wireframes.

    Points that fall inside a box (``points_in_boxes_lidar``) are drawn in that box's colour, so
    box/point agreement is visible despite the 3D perspective.
    """
    keep = (points[:, 0] > -5) & (points[:, 0] < max_range) & (np.abs(points[:, 1]) < max_range / 2)
    p = points[keep]
    inside = np.zeros(len(p), dtype=np.int64) - 1
    if len(boxes_lidar) and len(p):
        member = points_in_boxes_lidar(torch.from_numpy(p[:, :3]).double(), boxes_lidar)
        has = member.any(dim=1)
        inside[has.numpy()] = member[has].float().argmax(dim=1).numpy()
    bg = p[inside < 0]
    if len(bg) > max_points:
        bg = bg[np.random.default_rng(seed).choice(len(bg), max_points, replace=False)]
    ax.scatter(bg[:, 0], bg[:, 1], bg[:, 2], c="0.55", s=0.2, linewidths=0, alpha=0.6)
    if len(boxes_lidar):
        for m, (c, name) in enumerate(zip(box_corners_lidar(boxes_lidar).numpy(), names)):
            color = CLASS_COLORS.get(name, "black")
            q = p[inside == m]
            ax.scatter(q[:, 0], q[:, 1], q[:, 2], color=color, s=1.5, linewidths=0)
            for a, b in BOX_EDGES:
                ax.plot(*c[[a, b]].T, color=color, lw=1.0)
    ax.set(xlabel="x [m]", ylabel="y [m]", zlabel="z [m]", xlim=(-5, max_range), ylim=(-max_range / 2, max_range / 2), zlim=(-3, 2))
    ax.set_box_aspect((max_range + 5, max_range, 5 * 2))
    ax.view_init(elev=22, azim=-155)


def draw_sensor_frames(fig: Figure, calib: KittiCalibration, image_hw: tuple[int, int]) -> None:
    """Top and side views of the LiDAR frame and the four rectified cameras from a real calibration file."""
    ax_top, ax_side = fig.subplots(1, 2)
    R_lidar_from_rect = calib.T_lidar_from_rect[:3, :3]
    axis_len = 0.15
    colors = {"x": "#c0392b", "y": "#27ae60", "z": "#2980b9"}

    def axes_at(ax: Axes, origin: np.ndarray, R: torch.Tensor, dims: tuple[int, int], tag: str) -> None:
        for k, name in enumerate("xyz"):
            d = R[:, k].numpy() * axis_len
            ax.annotate("", xy=(origin[dims[0]] + d[dims[0]], origin[dims[1]] + d[dims[1]]),
                        xytext=(origin[dims[0]], origin[dims[1]]),
                        arrowprops=dict(arrowstyle="-|>", color=colors[name], lw=1.5))
            ax.text(origin[dims[0]] + d[dims[0]] * 1.15, origin[dims[1]] + d[dims[1]] * 1.15, f"{tag}{name}",
                    fontsize=7, color=colors[name], ha="center", va="center")

    eye = torch.eye(3, dtype=torch.float64)
    cam_style = {0: ("#555555", "s", "cam0 (gray L)"), 1: ("#aaaaaa", "s", "cam1 (gray R)"),
                 2: ("#e67e22", "o", "cam2 (colour L)"), 3: ("#8e44ad", "o", "cam3 (colour R)")}
    centers = {cam: calib.camera_center_lidar(cam).numpy() for cam in range(4)}
    for ax, dims, title in ((ax_top, (1, 0), "Top view (x forward, y left)"), (ax_side, (0, 2), "Side view (x forward, z up)")):
        axes_at(ax, np.zeros(3), eye, dims, "L")
        ax.plot(0, 0, "k^", ms=8, label="LiDAR origin")
        for cam, c in centers.items():
            color, marker, label = cam_style[cam]
            ax.plot(c[dims[0]], c[dims[1]], marker, color=color, ms=7, label=label, mec="black", mew=0.5)
        axes_at(ax, centers[2], R_lidar_from_rect, dims, "C")
        pass
        if dims == (1, 0):
            for u in (-0.5, image_hw[1] - 0.5):
                ray = _camera_ray_lidar(calib, 2, u, 1.2)
                c2 = calib.camera_center_lidar(2).numpy()
                ax.plot([c2[1], ray[1]], [c2[0], ray[0]], color="#e67e22", ls="--", lw=1)
            ax.invert_xaxis()   # y (left) points left on the page
            ax.set(xlabel="y [m]", ylabel="x [m]")
            ax.legend(fontsize=7, loc="lower right")
        else:
            ax.set(xlabel="x [m]", ylabel="z [m]", xlim=(-0.1, 0.55), ylim=(-0.3, 0.2))
            ax.legend(fontsize=7, loc="upper right")
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
    table = "   ".join(f"cam{k}: ({c[0]:+.3f}, {c[1]:+.3f}, {c[2]:+.3f})" for k, c in centers.items())
    fig.text(0.5, 0.015, "camera centres in the LiDAR frame [m]:  " + table, ha="center", fontsize=8, family="monospace")
    t = calib.Tr_velo_to_cam[:, 3].numpy()
    fig.suptitle(f"KITTI sensor frames from calibration: baseline cam2-cam3 = {calib.stereo_baseline_23:.3f} m, "
                 f"Tr_velo_to_cam t = ({t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f}) m, fx = {calib.K(2)[0, 0]:.1f} px", fontsize=9)


def frame_panel(frame: KittiFrame, grid: BEVGrid, title: str = "") -> np.ndarray:
    """One GIF frame: camera image with LiDAR + 3D boxes (left), BEV max-height with boxes (right)."""
    boxes, names = frame.boxes_lidar()
    fig = plt.figure(figsize=(13, 4.3), dpi=80)
    gs = fig.add_gridspec(1, 2, width_ratios=[3.3, 1])
    ax_img, ax_bev = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    n = draw_lidar_on_image(ax_img, frame.image_left, frame.points, frame.calib)
    draw_boxes_on_image(ax_img, boxes, names, frame.calib)
    draw_bev(ax_bev, frame.points, grid, boxes, names, frame.calib, frame.image_hw[1])
    ax_bev.set_xlim(25, -25)
    ax_bev.set_ylim(0, 50)
    ax_img.set_title(f"{title}frame {frame.frame_id}: {n} LiDAR points in view, {len(names)} labelled objects", fontsize=10)
    fig.tight_layout()
    arr = figure_to_array(fig)
    plt.close(fig)
    return arr
