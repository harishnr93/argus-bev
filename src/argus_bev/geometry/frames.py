"""Coordinate-frame conventions and rigid-transform utilities (CPU and GPU, pure PyTorch).

Conventions (see docs/coordinate_frames.md):

* **LiDAR / BEV frame** (KITTI Velodyne): x forward, y left, z up, right-handed, metres.
* **Rectified camera frame** (KITTI cam0 after ``R0_rect``): x right, y down, z forward.
* **Image frame**: u right, v down, pixels, origin at the top-left pixel corner.
* **Canonical 3D box** (LiDAR frame): ``(x, y, z, l, w, h, yaw)`` with (x, y, z) the geometric
  centre, l along the heading, w across it, h vertical, yaw about +z measured counter-clockwise
  from +x, wrapped to [-pi, pi).
* **KITTI label box** (rectified camera frame): ``(x, y, z, h, w, l, ry)`` with (x, y, z) the
  *bottom* centre and ``ry`` about the camera +y (down) axis, 0 when facing camera +x.

Transforms are 4x4 homogeneous matrices named ``T_<to>_from_<from>`` so that
``p_to = T_to_from_from @ p_from``; matrices compose right-to-left.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

# Ideal axis permutation LiDAR -> camera (cam_x = -lidar_y, cam_y = -lidar_z, cam_z = lidar_x).
# For tests and illustrations only: real experiments must use per-drive calibration files.
NOMINAL_R_CAM_FROM_LIDAR = torch.tensor(
    [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=torch.float64
)


def limit_period(angle: Tensor, offset: float = 0.5, period: float = 2 * math.pi) -> Tensor:
    """Wrap angles into ``[-offset*period, (1-offset)*period)``; default gives [-pi, pi)."""
    return angle - torch.floor(angle / period + offset) * period


def make_transform(rotation: Tensor, translation: Tensor) -> Tensor:
    """Build a 4x4 homogeneous transform from a (3, 3) rotation and a (3,) translation."""
    if rotation.shape != (3, 3) or translation.shape[-1] != 3:
        raise ValueError(f"expected (3,3) rotation and (3,) translation, got {tuple(rotation.shape)}, "
                         f"{tuple(translation.shape)}")
    T = torch.eye(4, dtype=rotation.dtype, device=rotation.device)
    T[:3, :3] = rotation
    T[:3, 3] = translation.reshape(3).to(rotation)
    return T


def to_homogeneous_4x4(mat: Tensor) -> Tensor:
    """Pad a (3, 3) rotation or (3, 4) transform (e.g. KITTI ``R0_rect``/``Tr_velo_to_cam``) to 4x4."""
    if mat.shape == (4, 4):
        return mat.clone()
    out = torch.eye(4, dtype=mat.dtype, device=mat.device)
    if mat.shape == (3, 3):
        out[:3, :3] = mat
    elif mat.shape == (3, 4):
        out[:3, :] = mat
    else:
        raise ValueError(f"cannot lift matrix of shape {tuple(mat.shape)} to 4x4")
    return out


def is_rigid_transform(T: Tensor, atol: float = 1e-4) -> bool:
    """True if ``T`` is 4x4 with an orthonormal, det=+1 rotation and bottom row [0, 0, 0, 1]."""
    if T.shape != (4, 4):
        return False
    R = T[:3, :3].double()
    eye = torch.eye(3, dtype=torch.float64, device=T.device)
    bottom = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64, device=T.device)
    return bool(
        torch.allclose(R @ R.T, eye, atol=atol)
        and abs(torch.det(R).item() - 1.0) < atol
        and torch.allclose(T[3].double(), bottom, atol=atol)
    )


def invert_rigid(T: Tensor, atol: float = 1e-4) -> Tensor:
    """Closed-form inverse of a rigid transform: ``[R^T, -R^T t]``. Raises if ``T`` is not rigid."""
    if not is_rigid_transform(T, atol=atol):
        raise ValueError("invert_rigid: matrix is not a rigid transform (check calibration)")
    R, t = T[:3, :3], T[:3, 3]
    return make_transform(R.T, -(R.T @ t))


def transform_points(T: Tensor, points: Tensor) -> Tensor:
    """Apply a 4x4 transform to (..., 3) points; extra trailing columns (e.g. intensity) pass through."""
    if T.shape != (4, 4):
        raise ValueError(f"transform must be 4x4, got {tuple(T.shape)}")
    if points.shape[-1] < 3:
        raise ValueError(f"points need >= 3 trailing values, got shape {tuple(points.shape)}")
    xyz = points[..., :3]
    T = T.to(dtype=xyz.dtype, device=xyz.device)
    out = xyz @ T[:3, :3].T + T[:3, 3]
    return torch.cat([out, points[..., 3:]], dim=-1) if points.shape[-1] > 3 else out


def project_points(P: Tensor, points_cam: Tensor, min_depth: float = 0.1) -> tuple[Tensor, Tensor, Tensor]:
    """Project (N, 3) rectified-camera points with a (3, 4) projection matrix (e.g. KITTI ``P2``).

    Returns:
        uv: (N, 2) pixel coordinates (meaningless where ``valid`` is False).
        depth: (N,) third homogeneous coordinate (equals z_rect up to the small P[2,3] offset).
        valid: (N,) bool, True where depth > ``min_depth`` (in front of the camera).
    """
    if P.shape != (3, 4):
        raise ValueError(f"projection matrix must be 3x4, got {tuple(P.shape)}")
    if points_cam.ndim != 2 or points_cam.shape[1] < 3:
        raise ValueError(f"points must be (N, >=3), got {tuple(points_cam.shape)}")
    P = P.to(dtype=points_cam.dtype, device=points_cam.device)
    uvw = points_cam[:, :3] @ P[:, :3].T + P[:, 3]
    depth = uvw[:, 2]
    valid = depth > min_depth
    uv = uvw[:, :2] / depth.clamp(min=1e-6).unsqueeze(1)
    return uv, depth, valid


def kitti_T_rect_from_lidar(tr_velo_to_cam: Tensor, r0_rect: Tensor) -> Tensor:
    """Compose KITTI ``R0_rect @ Tr_velo_to_cam`` into ``T_rect_from_lidar`` (4x4)."""
    return to_homogeneous_4x4(r0_rect) @ to_homogeneous_4x4(tr_velo_to_cam)


def kitti_camera_boxes_to_lidar(boxes_cam: Tensor, T_rect_from_lidar: Tensor) -> Tensor:
    """Convert KITTI label boxes ``(x, y, z, h, w, l, ry)`` [rect cam, bottom centre] to canonical
    LiDAR boxes ``(x, y, z, l, w, h, yaw)`` [geometric centre].

    The centre is moved half a height *up* (camera -y) before transforming, so the conversion is
    exact for position. ``yaw = -ry - pi/2`` assumes the camera y axis is anti-parallel to LiDAR
    z, which holds for KITTI to within its small calibration tilt (documented approximation).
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

    Order: indices 0-3 bottom face, 4-7 top face (same order), each going front-left
    (+l/2, +w/2), front-right, rear-right, rear-left, i.e. clockwise seen from above.
    Corners 0 -> 1 span the front edge, so the heading points from the box centre through
    the midpoint of corners 0 and 1.
    """
    _check_boxes(boxes)
    x, y, z, l, w, h, yaw = boxes.unbind(-1)
    sx = torch.tensor([1, 1, -1, -1, 1, 1, -1, -1], dtype=boxes.dtype, device=boxes.device)
    sy = torch.tensor([1, -1, -1, 1, 1, -1, -1, 1], dtype=boxes.dtype, device=boxes.device)
    sz = torch.tensor([-1, -1, -1, -1, 1, 1, 1, 1], dtype=boxes.dtype, device=boxes.device)
    local_x = sx * (l / 2).unsqueeze(-1)
    local_y = sy * (w / 2).unsqueeze(-1)
    local_z = sz * (h / 2).unsqueeze(-1)
    c, s = torch.cos(yaw).unsqueeze(-1), torch.sin(yaw).unsqueeze(-1)
    gx = c * local_x - s * local_y + x.unsqueeze(-1)
    gy = s * local_x + c * local_y + y.unsqueeze(-1)
    gz = local_z + z.unsqueeze(-1)
    return torch.stack([gx, gy, gz], dim=-1)


def _check_boxes(boxes: Tensor) -> None:
    if boxes.ndim != 2 or boxes.shape[1] != 7:
        raise ValueError(f"boxes must be (N, 7), got {tuple(boxes.shape)}")
