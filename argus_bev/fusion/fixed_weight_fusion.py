"""Fixed-weight BEV fusion baseline: per-cell weighted average of modality embeddings.

With fixed (not learned) weights w_m and presence masks m_m(c) in {0, 1}:

    y(c) = Conv3x3( sum_m w_m m_m(c) e_m(c) / max(sum_m w_m m_m(c), eps) )

Weights are renormalised per cell over the modalities that are present there, so a missing
modality never shrinks the fused features towards zero, and a cell seen by no modality stays 0.
"""

from __future__ import annotations

from typing import Mapping

import torch
from torch import Tensor, nn

from argus_bev.fusion.concat_fusion import conv3, projection


class FixedWeightFusion(nn.Module):
    def __init__(self, in_channels: Mapping[str, int], weights: Mapping[str, float], embed: int = 32,
                 out_channels: int = 64) -> None:
        super().__init__()
        if set(weights) != set(in_channels):
            raise ValueError(f"weights {sorted(weights)} must name exactly the modalities {sorted(in_channels)}")
        if any(w < 0 for w in weights.values()) or sum(weights.values()) <= 0:
            raise ValueError("fusion weights must be non-negative with a positive sum")
        self.modalities = list(in_channels)
        self.proj = nn.ModuleDict({m: projection(c, embed) for m, c in in_channels.items()})
        self.register_buffer("w", torch.tensor([float(weights[m]) for m in self.modalities]), persistent=False)
        self.fuse = nn.Sequential(conv3(embed, out_channels), conv3(out_channels, out_channels))
        self.embed, self.out_channels = embed, out_channels

    def forward(self, feats: Mapping[str, Tensor], masks: Mapping[str, Tensor]) -> Tensor:
        num, den = 0.0, 0.0
        for k, m in enumerate(self.modalities):
            wm = self.w[k] * masks[m]
            num = num + wm * self.proj[m](feats[m])
            den = den + wm
        return self.fuse(num / torch.clamp(den, min=1e-6))
