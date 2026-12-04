"""Lift image-plane features into the common BEV grid with stereo depth (no dense 3D volume).

For a network image of size H x W with projection matrix P' (already rescaled for any resize,
Phase 3) and a stride-s feature map F (H/s x W/s):

  1. sample pixels on a regular sub-grid with step k (centres u = k j + (k-1)/2, v = k i + (k-1)/2);
  2. keep pixels with valid stereo depth Z (2-80 m, LR-consistent; Phase 3 validity mask);
  3. back-project:            X_rect  = K^-1 (Z [u, v, 1]^T - p4)                 (Phase 2, exact)
  4. to LiDAR (+ augmentation): X_lidar = M_aug T_lidar<-rect X_rect
  5. feature at the pixel:    bilinear sample of F at feature coordinate f = (u + 1/2) / s - 1/2,
                              i.e. grid_sample with x_n = 2 (u + 1/2) / W - 1 (align_corners=False),
                              valid because F covers the image exactly (W = s * W_F);
  6. aggregate into BEV cells (bev.feature_aggregation): mean or max, with counts.

Geometry (depth, calibration) is fixed and not learned; the feature path is differentiable.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from argus_bev.bev.feature_aggregation import BEVAggregate, aggregate_points
from argus_bev.geometry.bev_grid import BEVGrid
from argus_bev.geometry.projection import backproject_pixels, project_points
from argus_bev.geometry.transforms import transform_points


def pixel_subgrid(image_hw: tuple[int, int], step: int, device: torch.device | str = "cpu") -> Tensor:
    """(N, 2) pixel coordinates (u, v) of the centres of step x step blocks covering the image."""
    H, W = image_hw
    if step < 1:
        raise ValueError("step must be >= 1")
    us = torch.arange(W // step, device=device, dtype=torch.float32) * step + (step - 1) / 2
    vs = torch.arange(H // step, device=device, dtype=torch.float32) * step + (step - 1) / 2
    v, u = torch.meshgrid(vs, us, indexing="ij")
    return torch.stack([u.reshape(-1), v.reshape(-1)], dim=1)


def sample_feature_map(feat: Tensor, uv: Tensor, image_hw: tuple[int, int]) -> Tensor:
    """Bilinear features (N, C) at image pixels uv (N, 2) from a (C, H_F, W_F) map covering the image.

    With stride s = W / W_F, pixel u lies at feature coordinate f = (u + 1/2) / s - 1/2. In
    grid_sample's normalised coordinates (align_corners=False) that is 2 (f + 1/2) / W_F - 1 =
    2 (u + 1/2) / W - 1, so the stride cancels as long as the map covers the whole image.
    """
    H, W = image_hw
    g = torch.stack([2 * (uv[:, 0] + 0.5) / W - 1, 2 * (uv[:, 1] + 0.5) / H - 1], dim=1).to(feat.dtype)
    out = F.grid_sample(feat[None], g[None, None], mode="bilinear", padding_mode="border", align_corners=False)
    return out[0, :, 0].T                                                 # (N, C)


def sample_map_nearest(img: Tensor, uv: Tensor) -> Tensor:
    """Values of an (H, W) map at integer-rounded pixel centres uv (N, 2)."""
    H, W = img.shape
    u = uv[:, 0].round().long().clamp(0, W - 1)
    v = uv[:, 1].round().long().clamp(0, H - 1)
    return img[v, u]


def lift_pixels(uv: Tensor, depth: Tensor, P: Tensor, T_lidar_from_rect: Tensor, dtype: torch.dtype = torch.float32) -> Tensor:
    """Pixels (N, 2) with depth Z (N,) -> LiDAR-frame points (N, 3) via X_rect = K^-1 (Z [u,v,1] - p4).

    float32 by default: measured max deviation from float64 is 7.6e-6 m on a KITTI frame, and FP64
    is slow on consumer GPUs. Pass ``dtype=torch.float64`` for exact geometry checks.
    """
    rect = backproject_pixels(uv.to(dtype), depth.to(dtype), P.to(dtype))
    return transform_points(T_lidar_from_rect.to(dtype), rect).to(uv.dtype)


@dataclass
class LiftedPoints:
    xyz: Tensor        # (N, 3) LiDAR / augmented frame
    uv: Tensor         # (N, 2) pixel coordinates in the network image
    depth: Tensor      # (N,)
    confidence: Tensor  # (N,)


def lift_valid_pixels(depth_map: Tensor, valid_map: Tensor, conf_map: Tensor, P: Tensor, T_lidar_from_rect: Tensor,
                      step: int, max_depth: float | None = None) -> LiftedPoints:
    """Sub-sample the network image, keep pixels with valid stereo depth (optionally <= ``max_depth`` m), lift them to 3D."""
    uv = pixel_subgrid(tuple(depth_map.shape), step, depth_map.device)
    z = sample_map_nearest(depth_map.float(), uv)
    ok = sample_map_nearest(valid_map, uv).bool() & torch.isfinite(z) & (z > 0)
    if max_depth is not None:
        ok &= z <= max_depth
    uv, z = uv[ok], z[ok]
    conf = sample_map_nearest(conf_map.float(), uv) if uv.numel() else z.new_zeros(0)
    return LiftedPoints(xyz=lift_pixels(uv, z, P, T_lidar_from_rect), uv=uv, depth=z, confidence=conf)


def features_to_bev(points: LiftedPoints, feat_map: Tensor, image_hw: tuple[int, int], grid: BEVGrid,
                    reduce: str = "mean") -> BEVAggregate:
    """Aggregate image features sampled at the lifted pixels into the BEV grid."""
    vals = sample_feature_map(feat_map, points.uv, image_hw) if points.uv.numel() else feat_map.new_zeros(0, feat_map.shape[0])
    return aggregate_points(points.xyz, vals, grid, reduce)


def depth_statistics_bev(points: LiftedPoints, grid: BEVGrid) -> tuple[Tensor, Tensor]:
    """Geometric stereo channels per cell: [log(1 + n), mean z, max z, mean confidence] (4, H, W) and the mask."""
    xyz = points.xyz
    vals = torch.stack([xyz[:, 2], points.confidence], dim=1) if xyz.numel() else xyz.new_zeros(0, 2)
    mean = aggregate_points(xyz, vals, grid, "mean")
    zmax = aggregate_points(xyz, xyz[:, 2:3] if xyz.numel() else xyz.new_zeros(0, 1), grid, "max")
    stats = torch.stack([torch.log1p(mean.count), mean.features[0], zmax.features[0], mean.features[1]], dim=0)
    return stats, mean.mask


def camera_visibility(grid: BEVGrid, P: Tensor, T_rect_from_lidar: Tensor, image_hw: tuple[int, int],
                      depth_map: Tensor | None = None, valid_map: Tensor | None = None, z_probe: float = -1.0,
                      margin: float = 1.0) -> tuple[Tensor, Tensor]:
    """Per-cell camera field-of-view mask and stereo occlusion mask (H, W), both bool.

    A cell is in view if its centre at height ``z_probe`` projects into the image in front of the
    camera. It is occluded if stereo saw a surface at that pixel more than ``margin`` metres closer
    than the cell (the camera cannot observe it).
    """
    centers = grid.cell_centers(device=P.device, dtype=torch.float64).reshape(-1, 2)
    pts = torch.cat([centers, torch.full_like(centers[:, :1], z_probe)], dim=1)
    uv, w, front = project_points(P.double(), transform_points(T_rect_from_lidar.double(), pts))
    H, W = image_hw
    inside = front & (uv[:, 0] >= -0.5) & (uv[:, 0] < W - 0.5) & (uv[:, 1] >= -0.5) & (uv[:, 1] < H - 0.5)
    occluded = torch.zeros_like(inside)
    if depth_map is not None and valid_map is not None and inside.any():
        d = sample_map_nearest(depth_map.double(), uv[inside])
        ok = sample_map_nearest(valid_map, uv[inside]).bool()
        occluded[inside] = ok & (d < w[inside] - margin)
    return inside.view(grid.shape_hw), occluded.view(grid.shape_hw)
