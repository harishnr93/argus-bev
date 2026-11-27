"""Pillarization, pillar feature network and pillar-to-BEV scatter (PointPillars-inspired).

Pillarization (``pillarize``) runs on the CPU inside the data loader:
  1. keep points inside the detection range [x, y, z] (half-open, see ``BEVGrid``);
  2. pillar index (ix, iy) = floor((x - x_min) / s), floor((y - y_min) / s);
  3. at most ``max_points`` points per pillar (random subset when a generator is given, otherwise
     the first points in scan order, so evaluation is deterministic);
  4. at most ``max_pillars`` pillars (the pillars with the most points are kept).
Every cap reports how much it dropped, so its effect is measurable.

The feature net augments each point (x, y, z, r) with offsets to the pillar's point mean and to the
pillar centre (9 features), applies Linear -> BatchNorm -> ReLU (BatchNorm over *real* points only)
and max-pools over the pillar's points. The scatter writes pillar features into a dense
(B, C, ny, nx) canvas with one indexed assignment.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from argus_bev.geometry.bev_grid import BEVGrid


@dataclass
class Pillars:
    voxels: Tensor       # (P, M, 4) float32, zero padded
    num_points: Tensor   # (P,) int64, >= 1
    coords: Tensor       # (P, 2) int64 (iy, ix)
    stats: dict[str, int]


def pillarize(points: Tensor, grid: BEVGrid, max_points: int, max_pillars: int,
              generator: torch.Generator | None = None) -> Pillars:
    """Group (N, 4) LiDAR points into pillars of the BEV ``grid``. Works for empty inputs."""
    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError(f"points must be (N, 4) [x, y, z, r], got {tuple(points.shape)}")
    if max_points < 1 or max_pillars < 1:
        raise ValueError("max_points and max_pillars must be >= 1")
    ix, iy, valid = grid.points_to_indices(points)
    pts, ix, iy = points[valid], ix[valid], iy[valid]
    n_in = int(pts.shape[0])
    if generator is not None and n_in:
        perm = torch.randperm(n_in, generator=generator)
        pts, ix, iy = pts[perm], ix[perm], iy[perm]
    flat = iy * grid.nx + ix
    flat_sorted, order = torch.sort(flat, stable=True)
    pts = pts[order]
    uniq, counts = torch.unique_consecutive(flat_sorted, return_counts=True)
    starts = torch.cumsum(counts, 0) - counts
    rank = torch.arange(n_in) - torch.repeat_interleave(starts, counts)
    pillar_of_point = torch.repeat_interleave(torch.arange(uniq.numel()), counts)
    keep_pt = rank < max_points
    n_pillars_total = int(uniq.numel())

    pillar_keep = torch.ones(n_pillars_total, dtype=torch.bool)
    if n_pillars_total > max_pillars:
        top = torch.argsort(counts, descending=True, stable=True)[:max_pillars]
        pillar_keep = torch.zeros(n_pillars_total, dtype=torch.bool)
        pillar_keep[top] = True
    new_id = torch.cumsum(pillar_keep.long(), 0) - 1
    sel = keep_pt & pillar_keep[pillar_of_point]
    P = int(pillar_keep.sum())
    voxels = torch.zeros(P, max_points, 4, dtype=torch.float32)
    voxels[new_id[pillar_of_point[sel]], rank[sel]] = pts[sel].float()
    num = counts[pillar_keep].clamp(max=max_points)
    u = uniq[pillar_keep]
    coords = torch.stack([u // grid.nx, u % grid.nx], dim=1)
    stats = {"points_in_range": n_in, "points_kept": int(sel.sum()), "points_dropped_by_pillar_cap": int((~keep_pt).sum()),
             "pillars_total": n_pillars_total, "pillars_kept": P, "pillars_dropped": n_pillars_total - P}
    return Pillars(voxels=voxels, num_points=num, coords=coords, stats=stats)


class PillarFeatureNet(nn.Module):
    """(P, M, 4) points -> (P, C) pillar features."""

    def __init__(self, grid: BEVGrid, out_channels: int = 32) -> None:
        super().__init__()
        self.grid = grid
        self.linear = nn.Linear(9, out_channels, bias=False)
        self.norm = nn.BatchNorm1d(out_channels, eps=1e-3, momentum=0.01)
        self.out_channels = out_channels

    def forward(self, voxels: Tensor, num_points: Tensor, coords: Tensor) -> Tensor:
        P, M, _ = voxels.shape
        mask = torch.arange(M, device=voxels.device)[None, :] < num_points[:, None]          # (P, M)
        xyz = voxels[..., :3]
        mean = (xyz * mask[..., None]).sum(1) / num_points.clamp(min=1)[:, None].to(xyz.dtype)
        cx = coords[:, 1].to(xyz.dtype) * self.grid.resolution + self.grid.x_range[0] + self.grid.resolution / 2
        cy = coords[:, 0].to(xyz.dtype) * self.grid.resolution + self.grid.y_range[0] + self.grid.resolution / 2
        feats = torch.cat([voxels, xyz - mean[:, None], xyz[..., :1] - cx[:, None, None], xyz[..., 1:2] - cy[:, None, None]], -1)
        x = self.linear(feats[mask])                                       # real points only
        x = torch.relu(self.norm(x))
        out = x.new_zeros(P, M, self.out_channels)
        out[mask] = x
        return out.max(dim=1).values                                       # padded slots are 0 <= relu outputs


def scatter_to_bev(features: Tensor, coords: Tensor, batch_index: Tensor, batch_size: int, grid: BEVGrid) -> Tensor:
    """Pillar features (P, C) -> BEV canvas (B, C, ny, nx); empty cells are 0."""
    C = features.shape[1]
    canvas = features.new_zeros(batch_size, C, grid.ny * grid.nx)
    flat = coords[:, 0] * grid.nx + coords[:, 1]
    canvas[batch_index, :, flat] = features
    return canvas.view(batch_size, C, grid.ny, grid.nx)
