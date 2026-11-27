"""Center-based detection head (CenterPoint/CenterNet-style) and its training targets.

Per BEV cell of the head grid (0.32 m by default) the head predicts
  * a class heatmap (sigmoid logits; peak = object centre), and
  * 8 regression channels: [dx, dy] sub-cell centre offset, z, log l, log w, log h, sin yaw, cos yaw.
Targets: a Gaussian per object drawn on its centre cell (radius from the CenterNet formula with the
box footprint in cells, minimum ``min_radius``), regression targets stored at the centre cell index.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from argus_bev.geometry.bev_grid import BEVGrid

REG_NAMES = ("dx", "dy", "z", "log_l", "log_w", "log_h", "sin_yaw", "cos_yaw")


class CenterHead(nn.Module):
    def __init__(self, in_channels: int, num_classes: int = 1, head_channels: int = 64, prior: float = 0.1) -> None:
        super().__init__()
        self.shared = nn.Sequential(nn.Conv2d(in_channels, head_channels, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(head_channels, eps=1e-3, momentum=0.01), nn.ReLU(inplace=True))

        def branch(out: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(head_channels, head_channels, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(head_channels, eps=1e-3, momentum=0.01), nn.ReLU(inplace=True),
                                 nn.Conv2d(head_channels, out, 1))
        self.heatmap = branch(num_classes)
        self.reg = branch(len(REG_NAMES))
        nn.init.constant_(self.heatmap[-1].bias, -math.log((1 - prior) / prior))   # sigmoid(bias) = prior

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        x = self.shared(x)
        return {"heatmap": self.heatmap(x), "reg": self.reg(x)}


def gaussian_radius(height: float, width: float, min_overlap: float = 0.1) -> float:
    """CenterNet's radius so that a box shifted by r still has IoU >= min_overlap (in cells)."""
    b1 = height + width
    c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + math.sqrt(b1 ** 2 - 4 * c1)) / 2
    b2 = 2 * (height + width)
    c2 = (1 - min_overlap) * width * height
    r2 = (b2 + math.sqrt(b2 ** 2 - 16 * c2)) / 2
    a3 = 4 * min_overlap
    b3 = -2 * min_overlap * (height + width)
    c3 = (min_overlap - 1) * width * height
    r3 = (b3 + math.sqrt(b3 ** 2 - 4 * a3 * c3)) / 2
    return min(r1, r2, r3)


def draw_gaussian(heatmap: Tensor, cx: int, cy: int, radius: int) -> None:
    """Max-blend a 2D Gaussian (sigma = (2r + 1) / 6) centred on integer cell (cx, cy) into (H, W)."""
    H, W = heatmap.shape
    d = 2 * radius + 1
    sigma = d / 6
    ys, xs = torch.meshgrid(torch.arange(-radius, radius + 1), torch.arange(-radius, radius + 1), indexing="ij")
    g = torch.exp(-(xs ** 2 + ys ** 2) / (2 * sigma ** 2)).to(heatmap.dtype)
    x0, x1 = max(0, cx - radius), min(W, cx + radius + 1)
    y0, y1 = max(0, cy - radius), min(H, cy + radius + 1)
    if x0 >= x1 or y0 >= y1:
        return
    patch = g[y0 - (cy - radius): y1 - (cy - radius), x0 - (cx - radius): x1 - (cx - radius)]
    heatmap[y0:y1, x0:x1] = torch.maximum(heatmap[y0:y1, x0:x1], patch)


@dataclass
class CenterTargets:
    heatmap: Tensor   # (C, H, W) float32
    index: Tensor     # (K,) int64 flat cell index iy * W + ix
    mask: Tensor      # (K,) bool
    reg: Tensor       # (K, 8) float32
    labels: Tensor    # (K,) int64


def build_targets(boxes: Tensor, labels: Tensor, grid: BEVGrid, num_classes: int, max_objects: int = 128,
                  min_overlap: float = 0.1, min_radius: int = 2) -> CenterTargets:
    """Targets on the head ``grid`` for canonical LiDAR boxes (M, 7); boxes whose centre is outside are skipped."""
    H, W = grid.shape_hw
    hm = torch.zeros(num_classes, H, W)
    index = torch.zeros(max_objects, dtype=torch.long)
    mask = torch.zeros(max_objects, dtype=torch.bool)
    reg = torch.zeros(max_objects, len(REG_NAMES))
    lab = torch.zeros(max_objects, dtype=torch.long)
    k = 0
    r = grid.resolution
    for b, c in zip(boxes.double(), labels.tolist()):
        if k >= max_objects:
            break
        fx = (b[0].item() - grid.x_range[0]) / r
        fy = (b[1].item() - grid.y_range[0]) / r
        ix, iy = math.floor(fx), math.floor(fy)
        if not (0 <= ix < W and 0 <= iy < H):
            continue
        radius = max(min_radius, int(gaussian_radius(b[3].item() / r, b[4].item() / r, min_overlap)))
        draw_gaussian(hm[c], ix, iy, radius)
        index[k], mask[k], lab[k] = iy * W + ix, True, c
        reg[k] = torch.tensor([fx - ix, fy - iy, b[2].item(), math.log(b[3].item()), math.log(b[4].item()),
                               math.log(b[5].item()), math.sin(b[6].item()), math.cos(b[6].item())])
        k += 1
    return CenterTargets(heatmap=hm, index=index, mask=mask, reg=reg, labels=lab)
