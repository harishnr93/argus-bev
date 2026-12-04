"""Phase 12: py123d dumps -> KITTI object format (stage 2 of the py123d integration).

Stage 1 (``scripts/py123d_dump.py``, run in the separate py123d environment) reads any py123d-converted dataset with a
LiDAR, a front stereo pair and 3D boxes (Argoverse 2 Sensor here) through the py123d Scene API and writes one neutral
``.npz`` per frame (ego-frame points and boxes, raw stereo images, intrinsics / distortion / camera-to-ego poses).
This module turns such frames into the KITTI object layout so every existing loader, the stereo pipeline, the feature
cache, training and the official devkit evaluation run unchanged:

  * stereo: OpenCV ``stereoRectify`` from the two calibrated cameras (intrinsics, distortion, relative pose), then a
    horizontal band with KITTI's aspect ratio (375 / 1242) around the principal row is cropped and resized to
    1242 x 375, so the network sees KITTI-like geometry. P2 / P3 / R0_rect are the rectified projections and rotation.
  * LiDAR frame ("virtual velodyne"): the ego axes (x forward, y left, z up, ISO 8855) translated to the LiDAR's
    x / y position and to a height of 1.73 m above the ground - the KITTI HDL-64 mounting height - so the detector's
    z range [-3, 1] m and its learned box heights stay meaningful. The ground height is estimated from the points
    (mode of z in a patch 4-20 m ahead, |y| < 4 m), per log, without labels.
  * labels: KITTI lines in the rectified camera frame; class mapping ``CLASS_MAP``; 2D box = projected corners clipped
    to the image; truncation = 1 - clipped / unclipped 2D area. Occlusion is NOT annotated in AV2; a proxy from the
    number of LiDAR points in the box sets KITTI's occlusion level (>= 50 -> 0, >= 10 -> 1, else 2), so the
    Easy / Moderate / Hard levels are "KITTI-style", not the official KITTI or AV2 metrics. Objects whose box is
    behind the camera or outside the cropped image (truncation > 0.9) are not labelled (KITTI labels visible objects).
  * mapping files (devkit/mapping/train_mapping.txt + train_rand.txt) record dataset, log and timestamp per frame, so
    ``argus_bev.inference.sequence`` orders AV2 frames in time like KITTI drives.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import torch

from argus_bev.geometry.boxes import box_corners_lidar, boxes_2d_from_corners, lidar_boxes_to_kitti_camera, project_box_corners

KITTI_HW = (375, 1242)
KITTI_LIDAR_HEIGHT = 1.73            # m, Velodyne HDL-64 mounting height above the ground (KITTI setup)
CLASS_MAP = {                        # AV2 Sensor category -> KITTI class (devkit: Van is "neighbouring" to Car, ignored)
    "REGULAR_VEHICLE": "Car",
    "LARGE_VEHICLE": "Van",
    "BOX_TRUCK": "Truck", "TRUCK": "Truck", "TRUCK_CAB": "Truck",
    "BUS": "Misc", "ARTICULATED_BUS": "Misc", "SCHOOL_BUS": "Misc", "VEHICULAR_TRAILER": "Misc",
    "PEDESTRIAN": "Pedestrian", "OFFICIAL_SIGNALER": "Pedestrian",
    "BICYCLIST": "Cyclist", "MOTORCYCLIST": "Cyclist", "WHEELED_RIDER": "Cyclist",
}


def occlusion_proxy(num_points: int | None) -> int:
    if num_points is None or num_points < 0:
        return 0
    return 0 if num_points >= 50 else (1 if num_points >= 10 else 2)


@dataclass
class Rectification:
    map_l: tuple[np.ndarray, np.ndarray]
    map_r: tuple[np.ndarray, np.ndarray]
    R1: np.ndarray                     # rotation: left camera -> rectified left camera
    P_left: np.ndarray                 # 3x4 after crop + resize
    P_right: np.ndarray
    crop_top: int
    crop_h: int
    scale: float
    baseline: float


def stereo_rectification(K_l, D_l, K_r, D_r, T_ego_cl, T_ego_cr, hw: tuple[int, int]) -> Rectification:
    """Rectify the pair (alpha = 0: only valid pixels), crop a KITTI-aspect band around the principal row, scale to
    1242 px width. T_ego_c*: 4x4 camera -> ego poses (OpenCV camera axes: x right, y down, z forward)."""
    h, w = hw
    f64 = lambda a: np.ascontiguousarray(a, dtype=np.float64)  # noqa: E731
    K_l, K_r, D_l, D_r = f64(K_l), f64(K_r), f64(D_l).reshape(1, -1), f64(D_r).reshape(1, -1)
    T_cr_cl = np.linalg.inv(f64(T_ego_cr)) @ f64(T_ego_cl)  # left camera -> right camera
    R, t = f64(T_cr_cl[:3, :3]), f64(T_cr_cl[:3, 3]).reshape(3, 1)
    R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(K_l, D_l, K_r, D_r, (w, h), R, t, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    map_l = cv2.initUndistortRectifyMap(K_l, D_l, R1, P1, (w, h), cv2.CV_32FC1)
    map_r = cv2.initUndistortRectifyMap(K_r, D_r, R2, P2, (w, h), cv2.CV_32FC1)
    crop_h = int(round(w * KITTI_HW[0] / KITTI_HW[1]))
    cy = float(P1[1, 2])
    top = int(round(cy - 0.4613 * crop_h))                  # KITTI: principal row at ~46 % of the image height
    top = min(max(top, 0), h - crop_h)
    s = KITTI_HW[1] / w
    Pl, Pr = P1.copy(), P2.copy()
    for P in (Pl, Pr):
        P[1, 2] -= top
        P[:2] *= s
    return Rectification(map_l, map_r, R1, Pl, Pr, top, crop_h, s, float(-P2[0, 3] / P2[0, 0]))


def rectify_image(img: np.ndarray, maps, rect: Rectification) -> np.ndarray:
    r = cv2.remap(img, maps[0], maps[1], cv2.INTER_LINEAR)
    band = r[rect.crop_top:rect.crop_top + rect.crop_h]
    return cv2.resize(band, (KITTI_HW[1], KITTI_HW[0]), interpolation=cv2.INTER_AREA)


def ground_height(points_ego: np.ndarray, x_range=(4.0, 20.0), half_width: float = 4.0, bin_m: float = 0.05) -> float | None:
    """Mode of z (5 cm bins) of the points in a patch ahead of the vehicle: the road surface in ego coordinates."""
    p = points_ego
    m = (p[:, 0] > x_range[0]) & (p[:, 0] < x_range[1]) & (np.abs(p[:, 1]) < half_width) & (p[:, 2] < 1.0)
    z = p[m, 2]
    if len(z) < 200:
        return None
    hist, edges = np.histogram(z, bins=np.arange(z.min(), z.max() + bin_m, bin_m))
    k = int(hist.argmax())
    return float(0.5 * (edges[k] + edges[k + 1]))


def calib_text(P_left: np.ndarray, P_right: np.ndarray, R0: np.ndarray, Tr_velo_to_cam: np.ndarray) -> str:
    f = lambda a: " ".join(f"{v:.12e}" for v in np.asarray(a, float).reshape(-1))  # noqa: E731
    return (f"P0: {f(P_left)}\nP1: {f(P_right)}\nP2: {f(P_left)}\nP3: {f(P_right)}\nR0_rect: {f(R0)}\n"
            f"Tr_velo_to_cam: {f(Tr_velo_to_cam[:3])}\nTr_imu_to_velo: {f(np.eye(4)[:3])}\n")


def label_lines(boxes_velo: np.ndarray, classes: Sequence[str], num_points: Sequence[int | None],
                T_rect_from_velo: np.ndarray, P2: np.ndarray, hw: tuple[int, int] = KITTI_HW) -> list[str]:
    """KITTI label lines for velodyne-frame boxes [x, y, z_center, l, w, h, yaw] (visible objects only)."""
    if len(boxes_velo) == 0:
        return []
    b = torch.as_tensor(boxes_velo, dtype=torch.float64)
    T, P = torch.as_tensor(T_rect_from_velo, dtype=torch.float64), torch.as_tensor(P2, dtype=torch.float64)
    cam = lidar_boxes_to_kitti_camera(b, T)
    uv, front = project_box_corners(box_corners_lidar(b), T, P)
    full = boxes_2d_from_corners(uv)
    clip = boxes_2d_from_corners(uv, hw)
    area = lambda x: ((x[:, 2] - x[:, 0]).clamp(min=0) * (x[:, 3] - x[:, 1]).clamp(min=0))  # noqa: E731
    trunc = 1.0 - area(clip) / area(full).clamp(min=1e-6)
    lines = []
    for k in range(len(b)):
        if not bool(front[k].all()) or float(cam[k, 2]) < 1.0 or float(trunc[k]) > 0.9 or float(area(clip[k:k + 1])[0]) <= 0:
            continue
        x, y, z, h, w, l, ry = cam[k].tolist()
        alpha = float(np.arctan2(np.sin(ry - np.arctan2(x, z)), np.cos(ry - np.arctan2(x, z))))
        u1, v1, u2, v2 = clip[k].tolist()
        lines.append(f"{classes[k]} {float(trunc[k]):.2f} {occlusion_proxy(num_points[k])} {alpha:.2f} {u1:.2f} {v1:.2f} "
                     f"{u2:.2f} {v2:.2f} {h:.2f} {w:.2f} {l:.2f} {x:.2f} {y:.2f} {z:.2f} {ry:.2f}")
    return lines


def velo_from_ego(lidar_xy: Sequence[float], ground_z: float) -> np.ndarray:
    """4x4 transform ego -> virtual velodyne (axes unchanged, origin at the LiDAR x/y, 1.73 m above the ground)."""
    T = np.eye(4)
    T[:3, 3] = [-float(lidar_xy[0]), -float(lidar_xy[1]), -(ground_z + KITTI_LIDAR_HEIGHT)]
    return T


class KittiWriter:
    """Writes frames into <out>/training/{velodyne,image_2,image_3,calib,label_2} + devkit/mapping."""

    def __init__(self, out: Path) -> None:
        self.out = Path(out)
        for d in ("velodyne", "image_2", "image_3", "calib", "label_2"):
            (self.out / "training" / d).mkdir(parents=True, exist_ok=True)
        (self.out / "devkit" / "mapping").mkdir(parents=True, exist_ok=True)
        self.mapping: list[str] = []
        self.meta: dict[str, Any] = {}

    def write(self, fid: str, points_velo: np.ndarray, img_l: np.ndarray, img_r: np.ndarray, calib: str,
              labels: list[str], mapping_row: str) -> None:
        t = self.out / "training"
        np.ascontiguousarray(points_velo[:, :4], np.float32).tofile(t / "velodyne" / f"{fid}.bin")
        cv2.imwrite(str(t / "image_2" / f"{fid}.png"), img_l[..., ::-1])
        cv2.imwrite(str(t / "image_3" / f"{fid}.png"), img_r[..., ::-1])
        (t / "calib" / f"{fid}.txt").write_text(calib)
        (t / "label_2" / f"{fid}.txt").write_text("".join(x + "\n" for x in labels))
        self.mapping.append(mapping_row)

    def finish(self, meta: Mapping[str, Any]) -> None:
        d = self.out / "devkit" / "mapping"
        (d / "train_mapping.txt").write_text("".join(r + "\n" for r in self.mapping))
        (d / "train_rand.txt").write_text(",".join(str(i + 1) for i in range(len(self.mapping))) + "\n")
        (self.out / "export_meta.json").write_text(json.dumps(meta, indent=1, default=str))
