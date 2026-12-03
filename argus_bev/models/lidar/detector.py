"""PointPillars-inspired LiDAR-only detector: pillar features -> BEV scatter -> 2D CNN -> center head.

This is *inspired by* PointPillars (Lang et al., CVPR 2019): same pillar encoding and scatter idea,
a smaller backbone, and an anchor-free center-based head instead of SSD anchors. It is not a
reproduction and its numbers must not be compared with the paper's.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import Tensor, nn

from argus_bev.geometry.bev_grid import BEVGrid
from argus_bev.models.heads.center_head import CenterHead
from argus_bev.models.lidar.bev_backbone import BEVBackbone
from argus_bev.models.lidar.pillar_encoder import PillarFeatureNet, scatter_to_bev
from argus_bev.uncertainty.parameterization import UncertaintySpec


def grids_from_config(det: Mapping[str, Any], output_stride: int) -> tuple[BEVGrid, BEVGrid]:
    """Pillar grid and head grid (pillar size x output stride) for ``point_range`` = [x0, y0, z0, x1, y1, z1]."""
    x0, y0, z0, x1, y1, z1 = (float(v) for v in det["point_range"])
    s = float(det["pillar_size"])
    return BEVGrid((x0, x1), (y0, y1), (z0, z1), s), BEVGrid((x0, x1), (y0, y1), (z0, z1), s * output_stride)


class PillarDetector(nn.Module):
    def __init__(self, cfg: Mapping[str, Any]) -> None:
        super().__init__()
        det, m = cfg["detection"], cfg["model"]
        bb = m["backbone"]
        self.pillar_grid, self.head_grid = grids_from_config(det, int(bb["strides"][0]))
        self.num_classes = len(det["classes"])
        self.pfn = PillarFeatureNet(self.pillar_grid, int(m["pillar_channels"]))
        self.backbone = BEVBackbone(int(m["pillar_channels"]), bb["layers"], bb["strides"], bb["channels"], bb["up_channels"])
        self.head = CenterHead(self.backbone.out_channels, self.num_classes, int(m["head_channels"]),
                               uncertainty=UncertaintySpec.from_config(cfg))

    def bev_features(self, batch: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
        """Pseudo-image (B, C, ny, nx) after scatter, and backbone output (B, C', H, W)."""
        feats = self.pfn(batch["voxels"], batch["num_points"], batch["coords"])
        canvas = scatter_to_bev(feats, batch["coords"], batch["batch_index"], int(batch["batch_size"]), self.pillar_grid)
        return canvas, self.backbone(canvas)

    def forward(self, batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
        _, x = self.bev_features(batch)
        return self.head(x)
