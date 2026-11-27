"""Pinhole projection, back-projection and stereo geometry for rectified cameras.

A KITTI projection matrix is ``P = K [I | t]`` (3x4) for rectified camera coordinates X:

    w [u, v, 1]^T = P [X; 1] = K X + p4,   with p4 = P[:, 3] = K t

so ``w = Z + p4_z`` (the third row of K is [0, 0, 1]). For P2, p4_z is ~3 mm. Back-projection
inverts this exactly: ``X = K^{-1} (w [u, v, 1]^T - p4)``. In this module "depth" means ``w``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from argus_bev.geometry.transforms import transform_points


def split_projection(P: Tensor) -> tuple[Tensor, Tensor]:
    """Decompose ``P = K [I | t]`` into intrinsics ``K`` (3x3) and camera offset ``t`` (3,).

    ``t`` is the translation from the reference rectified frame (cam0) to this camera's frame.
    """
    if P.shape != (3, 4):
        raise ValueError(f"projection matrix must be 3x4, got {tuple(P.shape)}")
    K = P[:, :3]
    if abs(K[1, 0].item()) > 1e-6 or abs(K[2, 0].item()) > 1e-6 or abs(K[2, 1].item()) > 1e-6 or abs(K[2, 2].item() - 1) > 1e-6:
        raise ValueError("P[:, :3] is not an upper-triangular intrinsic matrix with K[2,2] = 1")
    t = torch.linalg.solve(K.double(), P[:, 3].double()).to(P.dtype)
    return K, t


def stereo_baseline(P_left: Tensor, P_right: Tensor) -> float:
    """Baseline in metres between two rectified cameras: ``t_left_x - t_right_x`` (> 0 if left is left)."""
    return float(split_projection(P_left)[1][0] - split_projection(P_right)[1][0])


def project_points(P: Tensor, points_cam: Tensor, min_depth: float = 0.1) -> tuple[Tensor, Tensor, Tensor]:
    """Project (N, >=3) rectified-camera points with a (3, 4) matrix.

    Returns ``uv`` (N, 2), ``depth`` (N,) = w, and ``valid`` (N,) = depth > ``min_depth``.
    ``uv`` is meaningless where ``valid`` is False (points behind or at the camera).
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


def in_image(uv: Tensor, image_hw: tuple[int, int]) -> Tensor:
    """True where pixel coordinates fall inside an ``(H, W)`` image (pixel centres at integers)."""
    H, W = image_hw
    u, v = uv[:, 0], uv[:, 1]
    return (u >= -0.5) & (u < W - 0.5) & (v >= -0.5) & (v < H - 0.5)


@dataclass
class LidarProjection:
    """Result of :func:`project_lidar_to_image`; arrays are aligned with the *input* points."""

    uv: Tensor        # (N, 2) pixel coordinates
    depth: Tensor     # (N,)  w = Z_rect + p4_z, metres
    in_front: Tensor  # (N,)  depth > min_depth
    in_view: Tensor   # (N,)  in_front AND inside the image

    @property
    def indices(self) -> Tensor:
        """Indices of points visible in the image."""
        return torch.nonzero(self.in_view, as_tuple=False).squeeze(1)


def project_lidar_to_image(points_lidar: Tensor, T_rect_from_lidar: Tensor, P: Tensor,
                           image_hw: tuple[int, int], min_depth: float = 0.1) -> LidarProjection:
    """LiDAR points (N, >=3) -> pixels of the camera with projection matrix ``P``.

    ``uv = pi(P T_rect<-lidar p)``; points behind the camera are never marked visible.
    """
    if points_lidar.ndim != 2 or points_lidar.shape[1] < 3:
        raise ValueError(f"points must be (N, >=3), got {tuple(points_lidar.shape)}")
    pts_rect = transform_points(T_rect_from_lidar, points_lidar[:, :3])
    uv, depth, front = project_points(P, pts_rect, min_depth)
    return LidarProjection(uv=uv, depth=depth, in_front=front, in_view=front & in_image(uv, image_hw))


def backproject_pixels(uv: Tensor, depth: Tensor, P: Tensor) -> Tensor:
    """Inverse of :func:`project_points`: pixels (N, 2) with depth w (N,) -> rectified points (N, 3)."""
    if uv.ndim != 2 or uv.shape[1] != 2 or depth.shape != uv.shape[:1]:
        raise ValueError(f"expected uv (N, 2) and depth (N,), got {tuple(uv.shape)}, {tuple(depth.shape)}")
    P = P.to(dtype=uv.dtype, device=uv.device)
    K, p4 = P[:, :3], P[:, 3]
    rays = torch.cat([uv, torch.ones_like(uv[:, :1])], dim=1) * depth.unsqueeze(1)   # w [u, v, 1]
    return torch.linalg.solve(K, (rays - p4).T).T


def backproject_depth_map(depth_map: Tensor, P: Tensor, valid: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Dense (H, W) depth (w) -> rectified points (N, 3) for valid pixels, plus their (N, 2) pixel coords.

    Pixels with non-finite or non-positive depth are always skipped.
    """
    if depth_map.ndim != 2:
        raise ValueError(f"depth map must be (H, W), got {tuple(depth_map.shape)}")
    ok = torch.isfinite(depth_map) & (depth_map > 0)
    if valid is not None:
        ok &= valid
    v, u = torch.nonzero(ok, as_tuple=True)
    uv = torch.stack([u, v], dim=1).to(depth_map.dtype)
    return backproject_pixels(uv, depth_map[v, u], P), uv


def disparity_to_depth(disparity: Tensor, fx: float, baseline: float, min_disparity: float = 0.5) -> tuple[Tensor, Tensor]:
    """Rectified stereo: ``Z = fx * b / d``. Returns depth (0 where invalid) and the valid mask.

    Exact for cameras whose offsets differ only along x; KITTI's P2/P3 z-offsets (~mm) are ignored.
    """
    if fx <= 0 or baseline <= 0:
        raise ValueError(f"fx and baseline must be positive, got fx={fx}, baseline={baseline}")
    valid = torch.isfinite(disparity) & (disparity > min_disparity)
    depth = torch.where(valid, fx * baseline / disparity.clamp(min=min_disparity), torch.zeros_like(disparity))
    return depth, valid


def image_resize_matrix(src_hw: tuple[int, int], dst_hw: tuple[int, int], dtype: torch.dtype = torch.float64) -> Tensor:
    """3x3 pixel-coordinate map for resizing an image from ``src_hw`` to ``dst_hw``.

    With integer pixel coordinates at pixel *centres* (OpenCV/KITTI, and ``cv2.resize``), a
    resize by ``s = W'/W`` maps ``u' + 1/2 = s (u + 1/2)``, i.e. ``u' = s u + (s - 1)/2``.
    """
    (H, W), (H2, W2) = src_hw, dst_hw
    if min(H, W, H2, W2) <= 0:
        raise ValueError(f"image sizes must be positive, got {src_hw} -> {dst_hw}")
    sx, sy = W2 / W, H2 / H
    return torch.tensor([[sx, 0.0, (sx - 1) / 2], [0.0, sy, (sy - 1) / 2], [0.0, 0.0, 1.0]], dtype=dtype)


def resize_projection(P: Tensor, src_hw: tuple[int, int], dst_hw: tuple[int, int]) -> Tensor:
    """Projection matrix for the resized image: ``P' = S P`` (updates fx, fy, cx, cy *and* p4).

    The camera pose and the stereo baseline are unchanged: ``split_projection(P')`` returns the
    same offset t, while disparities scale by ``sx`` together with ``fx``, so Z = fx b / d holds.
    """
    if P.shape != (3, 4):
        raise ValueError(f"projection matrix must be 3x4, got {tuple(P.shape)}")
    return image_resize_matrix(src_hw, dst_hw, P.dtype).to(P.device) @ P
