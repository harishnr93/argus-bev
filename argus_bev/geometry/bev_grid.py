"""BEV grid definition and point <-> cell indexing in the LiDAR frame.

Tensor layout: BEV feature maps are ``(B, C, H, W)`` with **H = ny along +y (rows)** and
**W = nx along +x (columns)**: ``feat[b, c, iy, ix]``. Row 0 is the most negative y (right of
the vehicle). Plot with ``imshow(..., origin="lower")`` and x/y extents to get a metric view.
Cell (ix, iy) covers the half-open box
``[x_min + ix*res, x_min + (ix+1)*res) x [y_min + iy*res, y_min + (iy+1)*res)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import Tensor


@dataclass(frozen=True)
class BEVGrid:
    """Axis-aligned BEV grid over ``[x_min, x_max) x [y_min, y_max) x [z_min, z_max)``."""

    x_range: tuple[float, float]
    y_range: tuple[float, float]
    z_range: tuple[float, float]
    resolution: float

    def __post_init__(self) -> None:
        if self.resolution <= 0:
            raise ValueError("resolution must be positive")
        for name, (lo, hi) in (("x", self.x_range), ("y", self.y_range), ("z", self.z_range)):
            if not hi > lo:
                raise ValueError(f"{name}_range must satisfy max > min")
        for name, (lo, hi) in (("x", self.x_range), ("y", self.y_range)):
            cells = (hi - lo) / self.resolution
            if not math.isclose(cells, round(cells), abs_tol=1e-6):
                raise ValueError(f"{name}_range span is not a multiple of resolution")

    @classmethod
    def from_config(cls, bev_cfg: Mapping[str, Any]) -> "BEVGrid":
        """Build from the ``bev`` section of a config."""
        return cls(
            x_range=tuple(float(v) for v in bev_cfg["x_range"]),  # type: ignore[arg-type]
            y_range=tuple(float(v) for v in bev_cfg["y_range"]),  # type: ignore[arg-type]
            z_range=tuple(float(v) for v in bev_cfg["z_range"]),  # type: ignore[arg-type]
            resolution=float(bev_cfg["resolution"]),
        )

    @property
    def nx(self) -> int:
        """Number of cells along x (tensor width W)."""
        return round((self.x_range[1] - self.x_range[0]) / self.resolution)

    @property
    def ny(self) -> int:
        """Number of cells along y (tensor height H)."""
        return round((self.y_range[1] - self.y_range[0]) / self.resolution)

    @property
    def shape_hw(self) -> tuple[int, int]:
        """``(H, W) = (ny, nx)``."""
        return self.ny, self.nx

    def points_to_indices(self, points: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Map (N, >=3) LiDAR-frame points to integer cells.

        Returns ``(ix, iy, valid)``; ``valid`` is False for points outside the x/y/z ranges
        (their indices are clamped and must not be used).
        """
        if points.ndim != 2 or points.shape[1] < 3:
            raise ValueError(f"points must be (N, >=3), got {tuple(points.shape)}")
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
        ix = torch.floor((x - self.x_range[0]) / self.resolution).long()
        iy = torch.floor((y - self.y_range[0]) / self.resolution).long()
        valid = (
            (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
            & (z >= self.z_range[0]) & (z < self.z_range[1])
        )
        return ix.clamp(0, self.nx - 1), iy.clamp(0, self.ny - 1), valid

    def cell_centers(self, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> Tensor:
        """Metric (x, y) centre of every cell as an ``(H, W, 2)`` tensor (``[iy, ix] -> (x, y)``)."""
        xs = self.x_range[0] + (torch.arange(self.nx, device=device, dtype=dtype) + 0.5) * self.resolution
        ys = self.y_range[0] + (torch.arange(self.ny, device=device, dtype=dtype) + 0.5) * self.resolution
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack([gx, gy], dim=-1)

    def extent(self) -> tuple[float, float, float, float]:
        """``(x_min, x_max, y_min, y_max)``: ``imshow(feat[iy, ix], origin="lower", extent=...)``
        draws x horizontally and y vertically in metres."""
        return (self.x_range[0], self.x_range[1], self.y_range[0], self.y_range[1])


def rasterize_points(points: Tensor, grid: BEVGrid) -> tuple[Tensor, Tensor]:
    """BEV occupancy of LiDAR points: per-cell point count and maximum z, each ``(H, W)``.

    Cells without points have count 0 and max_z = ``grid.z_range[0]``. Points outside the grid's
    x/y/z ranges are ignored. Works for empty inputs.
    """
    ix, iy, valid = grid.points_to_indices(points)
    H, W = grid.shape_hw
    flat = (iy * W + ix)[valid]
    count = torch.zeros(H * W, dtype=torch.int64, device=points.device)
    count.index_add_(0, flat, torch.ones_like(flat))
    max_z = torch.full((H * W,), grid.z_range[0], dtype=points.dtype, device=points.device)
    max_z.scatter_reduce_(0, flat, points[valid, 2], reduce="amax", include_self=True)
    return count.view(H, W), max_z.view(H, W)
