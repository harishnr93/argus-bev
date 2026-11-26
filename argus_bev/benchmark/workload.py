"""Synthetic BEV workload approximating the ARGUS-BEV compute pattern.

It is a *sizing proxy*, not the detector: a conv stem on a "LiDAR" BEV map, windowed cross-
attention to a second "camera" BEV map, a residual MLP, and a 1x1 head. Inputs are random
tensors; measurements from it bound memory/latency of the real model's BEV stages only.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from argus_bev.geometry.bev_grid import BEVGrid
from argus_bev.ops.windows import WindowCrossAttention


@dataclass(frozen=True)
class WorkloadSpec:
    """Configurable size of the synthetic workload."""

    resolution: float
    channels: int = 64
    batch_size: int = 1
    window_size: int = 8
    num_heads: int = 4
    conv_layers: int = 2
    head_channels: int = 10   # e.g. 1 heatmap + 7 box params + 2 uncertainty terms

    def grid(self, base: BEVGrid) -> BEVGrid:
        """Same metric extent as ``base`` at this spec's resolution."""
        return BEVGrid(base.x_range, base.y_range, base.z_range, self.resolution)


def _conv_block(c: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True))


class SyntheticBEVWorkload(nn.Module):
    """conv stem -> windowed cross-attention (+residual) -> MLP (+residual) -> 1x1 head."""

    def __init__(self, spec: WorkloadSpec) -> None:
        super().__init__()
        c = spec.channels
        self.stem = nn.Sequential(*[_conv_block(c) for _ in range(spec.conv_layers)])
        self.norm_q = nn.GroupNorm(1, c)
        self.norm_kv = nn.GroupNorm(1, c)
        self.attn = WindowCrossAttention(c, spec.num_heads, spec.window_size)
        self.mlp = nn.Sequential(nn.Conv2d(c, 2 * c, 1), nn.GELU(), nn.Conv2d(2 * c, c, 1))
        self.head = nn.Conv2d(c, spec.head_channels, 1)

    def forward(self, lidar_bev: Tensor, camera_bev: Tensor, camera_valid: Tensor | None = None) -> Tensor:
        x = self.stem(lidar_bev)
        x = x + self.attn(self.norm_q(x), self.norm_kv(camera_bev), camera_valid)
        x = x + self.mlp(x)
        return self.head(x)


def make_inputs(spec: WorkloadSpec, base: BEVGrid, device: torch.device,
                generator: torch.Generator | None = None) -> tuple[Tensor, Tensor, Tensor]:
    """Random BEV inputs plus a camera validity mask covering a forward-facing wedge (|y| < x)."""
    grid = spec.grid(base)
    H, W = grid.shape_hw
    shape = (spec.batch_size, spec.channels, H, W)
    lidar = torch.randn(shape, generator=generator).to(device)
    camera = torch.randn(shape, generator=generator).to(device)
    centers = grid.cell_centers(device=device)
    valid = (centers[..., 1].abs() < centers[..., 0])[None, None].expand(spec.batch_size, 1, H, W).contiguous()
    return lidar, camera, valid
