"""Scatter per-point features into BEV cells with mean or max, plus valid-observation counts.

For a modality with points p_k (features f_k) falling into cell c:

    n_c = |{k : cell(p_k) = c}|,   mean_c = (1 / n_c) sum_k f_k,   max_c = max_k f_k  (per channel)

Cells with n_c = 0 are *empty*: their features are exactly 0 and their mask is False. Every
modality is aggregated into its own channels, so a dense modality (stereo, ~30k samples) cannot
outweigh a sparse one (LiDAR) by sheer number of points: each cell carries one value per modality,
and counts are only exposed as masks / log-count channels.

Both reductions are differentiable w.r.t. the point features (index_add_ / scatter_reduce).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from argus_bev.bev.grid import points_to_cells
from argus_bev.geometry.bev_grid import BEVGrid


@dataclass
class BEVAggregate:
    features: Tensor   # (C, H, W), 0 in empty cells
    count: Tensor      # (H, W) float, number of points per cell
    mask: Tensor       # (H, W) bool, count > 0


def scatter_mean(values: Tensor, index: Tensor, num_cells: int) -> tuple[Tensor, Tensor]:
    """values (N, C), index (N,) -> per-cell mean (num_cells, C) and count (num_cells,)."""
    C = values.shape[1]
    total = values.new_zeros(num_cells, C).index_add(0, index, values)
    count = values.new_zeros(num_cells).index_add(0, index, torch.ones_like(index, dtype=values.dtype))
    return total / count.clamp(min=1)[:, None], count


def scatter_max(values: Tensor, index: Tensor, num_cells: int) -> tuple[Tensor, Tensor]:
    """values (N, C), index (N,) -> per-cell max (num_cells, C) (0 for empty cells) and count."""
    C = values.shape[1]
    out = values.new_zeros(num_cells, C).scatter_reduce(0, index[:, None].expand(-1, C), values, reduce="amax", include_self=False)
    count = values.new_zeros(num_cells).index_add(0, index, torch.ones_like(index, dtype=values.dtype))
    return out, count


def aggregate_points(xyz: Tensor, values: Tensor, grid: BEVGrid, reduce: str = "mean") -> BEVAggregate:
    """Aggregate point features (N, C) at LiDAR-frame positions (N, 3) into the BEV ``grid``."""
    if xyz.shape[0] != values.shape[0]:
        raise ValueError(f"{xyz.shape[0]} positions vs {values.shape[0]} feature rows")
    if reduce not in ("mean", "max"):
        raise ValueError(f"reduce must be mean|max, got {reduce!r}")
    flat, valid = points_to_cells(xyz, grid)
    H, W = grid.shape_hw
    fn = scatter_mean if reduce == "mean" else scatter_max
    feats, count = fn(values[valid], flat[valid], H * W)
    return BEVAggregate(features=feats.T.reshape(-1, H, W), count=count.view(H, W), mask=count.view(H, W) > 0)
