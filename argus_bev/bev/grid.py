"""The one BEV grid every modality uses, with explicit physical boundaries and cell size.

The fusion grid is the detector's head grid: x in [x0, x1), y in [y0, y1) (LiDAR frame, metres,
half-open), cell size r. A 3D point (x, y, z) belongs to cell

    i_x = floor((x - x0) / r),   i_y = floor((y - y0) / r),   flat = i_y * W + i_x

if x0 <= x < x1, y0 <= y < y1 and z0 <= z < z1. Feature maps are (C, H, W) with H along y and W
along x. LiDAR (via the backbone), RGB and stereo depth (via image_to_bev) are all indexed with
this same function, so cross-modal cells are aligned by construction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import Tensor

from argus_bev.geometry.bev_grid import BEVGrid


@dataclass(frozen=True)
class FusionGrids:
    pillar: BEVGrid   # LiDAR pillarization grid (fine)
    bev: BEVGrid      # common fusion / head grid (pillar size x backbone output stride)

    @property
    def stride(self) -> int:
        return round(self.bev.resolution / self.pillar.resolution)


def fusion_grids(det_cfg: Mapping[str, Any], backbone_stride: int) -> FusionGrids:
    x0, y0, z0, x1, y1, z1 = (float(v) for v in det_cfg["point_range"])
    s = float(det_cfg["pillar_size"])
    return FusionGrids(BEVGrid((x0, x1), (y0, y1), (z0, z1), s), BEVGrid((x0, x1), (y0, y1), (z0, z1), s * backbone_stride))


def points_to_cells(points: Tensor, grid: BEVGrid) -> tuple[Tensor, Tensor]:
    """(N, >=3) points -> flat cell index (N,) and in-grid mask (N,). The single indexing rule for all modalities."""
    ix, iy, valid = grid.points_to_indices(points)
    return iy * grid.nx + ix, valid


def assert_same_grid(a: BEVGrid, b: BEVGrid) -> None:
    """Raise if two grids differ in extent or cell size (cross-modal features must share one grid)."""
    if (a.x_range, a.y_range, a.z_range, a.resolution) != (b.x_range, b.y_range, b.z_range, b.resolution):
        raise ValueError(f"BEV grids differ: {a} vs {b}")
