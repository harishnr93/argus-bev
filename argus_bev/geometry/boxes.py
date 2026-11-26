"""3D bounding boxes: KITTI camera <-> LiDAR conversion, corners, point membership, projection."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from argus_bev.geometry.projection import project_points
from argus_bev.geometry.transforms import invert_rigid, limit_period, transform_points


def _check_boxes(boxes: Tensor) -> None:
    if boxes.ndim != 2 or boxes.shape[1] != 7:
        raise ValueError(f"boxes must be (N, 7), got {tuple(boxes.shape)}")


def kitti_camera_boxes_to_lidar(boxes_cam: Tensor, T_rect_from_lidar: Tensor) -> Tensor:
    """KITTI ``(x, y, z, h, w, l, ry)`` [rect cam, bottom centre] -> canonical ``(x, y, z, l, w, h, yaw)``
    [LiDAR, geometric centre].

    centre_rect = (x, y - h/2, z) (camera y points down, so "up" is -y); centre_lidar =
    T_rect<-lidar^{-1} centre_rect (exact). yaw = wrap(-ry - pi/2) assumes camera y is
    anti-parallel to LiDAR z (KITTI: true to within the rig's calibration tilt, ~0.5 deg).
    """
    _check_boxes(boxes_cam)
    h, w, l, ry = boxes_cam[:, 3], boxes_cam[:, 4], boxes_cam[:, 5], boxes_cam[:, 6]
    centre_cam = boxes_cam[:, :3].clone()
    centre_cam[:, 1] -= h / 2
    centre_lidar = transform_points(invert_rigid(T_rect_from_lidar), centre_cam)
    yaw = limit_period(-ry - math.pi / 2)
    return torch.stack([*centre_lidar.unbind(-1), l, w, h, yaw], dim=-1)


def lidar_boxes_to_kitti_camera(boxes_lidar: Tensor, T_rect_from_lidar: Tensor) -> Tensor:
    """Inverse of :func:`kitti_camera_boxes_to_lidar`."""
    _check_boxes(boxes_lidar)
    l, w, h, yaw = boxes_lidar[:, 3], boxes_lidar[:, 4], boxes_lidar[:, 5], boxes_lidar[:, 6]
    bottom_cam = transform_points(T_rect_from_lidar, boxes_lidar[:, :3])
    bottom_cam[:, 1] += h / 2
    ry = limit_period(-yaw - math.pi / 2)
    return torch.stack([*bottom_cam.unbind(-1), h, w, l, ry], dim=-1)


def box_corners_lidar(boxes: Tensor) -> Tensor:
    """Corners (N, 8, 3) of canonical LiDAR boxes.

    Indices 0-3 bottom face, 4-7 top face (same order): front-left (+l/2, +w/2), front-right,
    rear-right, rear-left, i.e. clockwise seen from above. Edge 0 -> 1 is the front edge.
    """
    _check_boxes(boxes)
    x, y, z, l, w, h, yaw = boxes.unbind(-1)
    sx = torch.tensor([1, 1, -1, -1, 1, 1, -1, -1], dtype=boxes.dtype, device=boxes.device)
    sy = torch.tensor([1, -1, -1, 1, 1, -1, -1, 1], dtype=boxes.dtype, device=boxes.device)
    sz = torch.tensor([-1, -1, -1, -1, 1, 1, 1, 1], dtype=boxes.dtype, device=boxes.device)
    lx, ly, lz = sx * (l / 2).unsqueeze(-1), sy * (w / 2).unsqueeze(-1), sz * (h / 2).unsqueeze(-1)
    c, s = torch.cos(yaw).unsqueeze(-1), torch.sin(yaw).unsqueeze(-1)
    return torch.stack([c * lx - s * ly + x.unsqueeze(-1), s * lx + c * ly + y.unsqueeze(-1), lz + z.unsqueeze(-1)], dim=-1)


def kitti_box_corners_camera(boxes_cam: Tensor) -> Tensor:
    """Corners (N, 8, 3) of KITTI label boxes directly in the rectified camera frame.

    Independent of :func:`box_corners_lidar` (built from the KITTI devkit definition), so the
    two can be cross-checked: the object's local x is its length, y its height (down), z its width;
    rotation by ry about camera y; bottom face at y = 0 (local).
    """
    _check_boxes(boxes_cam)
    x, y, z, h, w, l, ry = boxes_cam.unbind(-1)
    sx = torch.tensor([1, 1, -1, -1, 1, 1, -1, -1], dtype=boxes_cam.dtype, device=boxes_cam.device)
    sz = torch.tensor([1, -1, -1, 1, 1, -1, -1, 1], dtype=boxes_cam.dtype, device=boxes_cam.device)
    sy = torch.tensor([0, 0, 0, 0, -1, -1, -1, -1], dtype=boxes_cam.dtype, device=boxes_cam.device)
    lx, lz, ly = sx * (l / 2).unsqueeze(-1), sz * (w / 2).unsqueeze(-1), sy * h.unsqueeze(-1)
    c, s = torch.cos(ry).unsqueeze(-1), torch.sin(ry).unsqueeze(-1)
    # rotation about +y: x' = c x + s z, z' = -s x + c z
    return torch.stack([c * lx + s * lz + x.unsqueeze(-1), ly + y.unsqueeze(-1), -s * lx + c * lz + z.unsqueeze(-1)], dim=-1)


def points_in_boxes_lidar(points: Tensor, boxes: Tensor, margin: float = 0.0) -> Tensor:
    """Boolean (N, M): point n lies inside box m (optionally enlarged by ``margin`` metres per side)."""
    _check_boxes(boxes)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"points must be (N, >=3), got {tuple(points.shape)}")
    d = points[:, None, :3] - boxes[None, :, :3]                         # (N, M, 3)
    c, s = torch.cos(boxes[:, 6]), torch.sin(boxes[:, 6])                # rotate by -yaw into box frame
    lx = c * d[..., 0] + s * d[..., 1]
    ly = -s * d[..., 0] + c * d[..., 1]
    half = boxes[:, 3:6] / 2 + margin
    return (lx.abs() <= half[:, 0]) & (ly.abs() <= half[:, 1]) & (d[..., 2].abs() <= half[:, 2])


def project_box_corners(corners_lidar: Tensor, T_rect_from_lidar: Tensor, P: Tensor,
                        min_depth: float = 0.1) -> tuple[Tensor, Tensor]:
    """Project (M, 8, 3) LiDAR-frame corners -> pixels (M, 8, 2) and in-front mask (M, 8)."""
    M = corners_lidar.shape[0]
    rect = transform_points(T_rect_from_lidar, corners_lidar.reshape(-1, 3))
    uv, _, valid = project_points(P, rect, min_depth)
    return uv.reshape(M, 8, 2), valid.reshape(M, 8)


def boxes_2d_from_corners(uv: Tensor, image_hw: tuple[int, int] | None = None) -> Tensor:
    """Axis-aligned 2D boxes (M, 4) = (u1, v1, u2, v2) enclosing projected corners, optionally clipped."""
    lo, hi = uv.min(dim=1).values, uv.max(dim=1).values
    out = torch.cat([lo, hi], dim=1)
    if image_hw is not None:
        H, W = image_hw
        out[:, 0::2] = out[:, 0::2].clamp(0, W - 1)
        out[:, 1::2] = out[:, 1::2].clamp(0, H - 1)
    return out


def iou_2d(a: Tensor, b: Tensor) -> Tensor:
    """Element-wise IoU of aligned (M, 4) box sets in (x1, y1, x2, y2)."""
    lt = torch.maximum(a[:, :2], b[:, :2])
    rb = torch.minimum(a[:, 2:], b[:, 2:])
    inter = (rb - lt).clamp(min=0).prod(dim=1)
    area = lambda x: (x[:, 2:] - x[:, :2]).clamp(min=0).prod(dim=1)  # noqa: E731
    return inter / (area(a) + area(b) - inter).clamp(min=1e-9)
