"""Concatenation-and-convolution BEV fusion baseline.

Each modality m (LiDAR backbone output, RGB BEV, depth BEV) is projected to a common embedding E
with a 1x1 conv + BN + ReLU, multiplied by its per-cell presence mask (0 where the modality is
absent for this sample or has no observation in the cell), concatenated with the masks themselves,
and fused by two 3x3 conv + BN + ReLU layers:

    e_m = m_m * ReLU(BN(W_m x_m)),   y = Conv3x3(Conv3x3([e_L, e_R, e_D, m_L, m_R, m_D]))

The masks let the network tell "no observation" from "observed zero feature".
"""

from __future__ import annotations

from typing import Mapping

import torch
from torch import Tensor, nn


def projection(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout, eps=1e-3, momentum=0.01), nn.ReLU(inplace=True))


def conv3(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout, eps=1e-3, momentum=0.01), nn.ReLU(inplace=True))


class ConcatFusion(nn.Module):
    def __init__(self, in_channels: Mapping[str, int], embed: int = 32, out_channels: int = 64) -> None:
        super().__init__()
        self.modalities = list(in_channels)
        self.proj = nn.ModuleDict({m: projection(c, embed) for m, c in in_channels.items()})
        n = len(self.modalities)
        self.fuse = nn.Sequential(conv3(n * embed + n, out_channels), conv3(out_channels, out_channels))
        self.embed, self.out_channels = embed, out_channels

    def embeddings(self, feats: Mapping[str, Tensor], masks: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """Masked per-modality embeddings (B, E, H, W)."""
        return {m: self.proj[m](feats[m]) * masks[m] for m in self.modalities}

    def forward(self, feats: Mapping[str, Tensor], masks: Mapping[str, Tensor]) -> Tensor:
        """feats[m]: (B, C_m, H, W); masks[m]: (B, 1, H, W) float in {0, 1}."""
        e = self.embeddings(feats, masks)
        x = torch.cat([e[m] for m in self.modalities] + [masks[m] for m in self.modalities], dim=1)
        return self.fuse(x)
