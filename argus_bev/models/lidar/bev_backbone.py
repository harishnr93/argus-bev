"""Compact 2D BEV backbone (PointPillars/SECOND-style multi-scale blocks + upsampling)."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn


def _conv(cin: int, cout: int, stride: int = 1) -> list[nn.Module]:
    return [nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(cout, eps=1e-3, momentum=0.01), nn.ReLU(inplace=True)]


class BEVBackbone(nn.Module):
    """Blocks i = 1..K: one stride-s_i conv then ``layers[i]`` stride-1 convs (``channels[i]``).

    Every block output is upsampled (transposed conv, or 1x1 conv when the factor is 1) to the
    resolution of the first block and concatenated: output stride = strides[0] relative to the input.
    """

    def __init__(self, in_channels: int, layers: Sequence[int] = (3, 5, 5), strides: Sequence[int] = (2, 2, 2),
                 channels: Sequence[int] = (64, 128, 128), up_channels: Sequence[int] = (64, 64, 64)) -> None:
        super().__init__()
        if not (len(layers) == len(strides) == len(channels) == len(up_channels)):
            raise ValueError("layers, strides, channels and up_channels must have equal length")
        self.blocks, self.deblocks = nn.ModuleList(), nn.ModuleList()
        cin, total = in_channels, 1
        for k, (n, s, c, u) in enumerate(zip(layers, strides, channels, up_channels)):
            mods = _conv(cin, c, s)
            for _ in range(n):
                mods += _conv(c, c)
            self.blocks.append(nn.Sequential(*mods))
            total *= s
            factor = total // strides[0]
            if factor == 1:
                up = nn.Conv2d(c, u, 1, bias=False)
            else:
                up = nn.ConvTranspose2d(c, u, factor, stride=factor, bias=False)
            self.deblocks.append(nn.Sequential(up, nn.BatchNorm2d(u, eps=1e-3, momentum=0.01), nn.ReLU(inplace=True)))
            cin = c
        self.out_channels = sum(up_channels)
        self.stride = strides[0]

    def forward(self, x: Tensor) -> Tensor:
        ups = []
        for block, deblock in zip(self.blocks, self.deblocks):
            x = block(x)
            ups.append(deblock(x))
        return torch.cat(ups, dim=1)
