"""Small trainable CNN for stereo depth maps (16-32 channels, stride 8 to match ResNet layer2).

Inputs are *stereo estimates* (depth, validity, confidence), never LiDAR depth. Invalid pixels are
zero in every input channel, so the network sees "unknown" explicitly instead of a fake depth.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn


def encode_depth_input(depth: Tensor, valid: Tensor, confidence: Tensor, min_depth: float = 2.0) -> Tensor:
    """Stack network inputs (B, 3, H, W): [min_depth / Z (in (0, 1], 0 if invalid), valid, confidence].

    Inverse depth is used because stereo error is roughly uniform in disparity (∝ 1/Z), and it
    maps the unbounded far range into (0, 1] without a max-depth normaliser.
    """
    if depth.shape != valid.shape or depth.shape != confidence.shape or depth.ndim != 3:
        raise ValueError(f"depth/valid/confidence must share shape (B, H, W), got {tuple(depth.shape)}, "
                         f"{tuple(valid.shape)}, {tuple(confidence.shape)}")
    v = valid.bool()
    inv = torch.where(v, min_depth / depth.float().clamp(min=min_depth), torch.zeros_like(depth, dtype=torch.float32))
    return torch.stack([inv, v.float(), torch.where(v, confidence.float(), torch.zeros_like(inv))], dim=1)


def _block(cin: int, cout: int, stride: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DepthEncoder(nn.Module):
    """3 stride-2 conv blocks (output stride 8) + 1 refinement block; widths from ``channels``."""

    def __init__(self, in_channels: int = 3, channels: Sequence[int] = (16, 32, 32)) -> None:
        super().__init__()
        if len(channels) != 3 or not all(16 <= c <= 32 for c in channels):
            raise ValueError(f"channels must be three widths in [16, 32], got {list(channels)}")
        c1, c2, c3 = channels
        self.net = nn.Sequential(_block(in_channels, c1, 2), _block(c1, c2, 2), _block(c2, c3, 2), _block(c3, c3, 1))
        self.out_channels = c3
        self.stride = 8

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"expected (B, C, H, W), got {tuple(x.shape)}")
        return self.net(x)
