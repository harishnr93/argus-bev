"""Decode center-head outputs into 3D boxes, then class-aware rotated NMS.

Decoding: sigmoid heatmap -> 3x3 max-pool peak test -> top-K peaks over all classes -> score
threshold -> boxes from the regression channels at each peak:
    x = (ix + dx) s + x_min,  y = (iy + dy) s + y_min,  (l, w, h) = exp(log dims),
    yaw = atan2(sin, cos) (already in (-pi, pi]).
NMS: greedy, per class, on rotated BEV IoU (pure PyTorch, GPU or CPU).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from argus_bev.geometry.bev_grid import BEVGrid
from argus_bev.geometry.rotated_iou import iou_bev


def rotated_nms(boxes: Tensor, scores: Tensor, iou_threshold: float) -> Tensor:
    """Greedy NMS on rotated BEV IoU. Returns kept indices sorted by descending score."""
    if boxes.shape[0] == 0:
        return torch.zeros(0, dtype=torch.long, device=boxes.device)
    order = scores.argsort(descending=True)
    iou = iou_bev(boxes[order], boxes[order]).cpu()
    n = order.numel()
    suppressed = torch.zeros(n, dtype=torch.bool)
    keep = []
    for i in range(n):
        if suppressed[i]:
            continue
        keep.append(i)
        suppressed |= iou[i] > iou_threshold
    return order[torch.tensor(keep, dtype=torch.long, device=order.device)]


def class_aware_nms(boxes: Tensor, scores: Tensor, labels: Tensor, iou_threshold: float) -> Tensor:
    """NMS applied independently per class; returns kept indices sorted by descending score."""
    keep = [torch.nonzero(labels == c).squeeze(1)[rotated_nms(boxes[labels == c], scores[labels == c], iou_threshold)]
            for c in labels.unique()]
    if not keep:
        return torch.zeros(0, dtype=torch.long, device=boxes.device)
    k = torch.cat(keep)
    return k[scores[k].argsort(descending=True)]


@torch.no_grad()
def decode_detections(outputs: dict[str, Tensor], grid: BEVGrid, score_threshold: float = 0.1, top_k: int = 100,
                      nms_iou: float | None = 0.1, max_detections: int = 100) -> list[dict[str, Tensor]]:
    """Per batch element: {'boxes': (N, 7), 'scores': (N,), 'labels': (N,)} in the LiDAR frame."""
    heat = torch.sigmoid(outputs["heatmap"].float())
    reg = outputs["reg"].float()
    B, C, H, W = heat.shape
    peaks = heat * (F.max_pool2d(heat, 3, stride=1, padding=1) == heat)
    results = []
    for b in range(B):
        scores, idx = peaks[b].reshape(-1).topk(min(top_k, C * H * W))
        keep = scores > score_threshold
        scores, idx = scores[keep], idx[keep]
        cls, cell = idx // (H * W), idx % (H * W)
        iy, ix = cell // W, cell % W
        r = reg[b].reshape(reg.shape[1], -1)[:, cell]                          # (8, N)
        x = (ix.float() + r[0]) * grid.resolution + grid.x_range[0]
        y = (iy.float() + r[1]) * grid.resolution + grid.y_range[0]
        dims = torch.exp(r[3:6].clamp(max=5.0))
        yaw = torch.atan2(r[6], r[7])
        boxes = torch.stack([x, y, r[2], dims[0], dims[1], dims[2], yaw], dim=1)
        if nms_iou is not None and boxes.shape[0]:
            k = class_aware_nms(boxes, scores, cls, nms_iou)[:max_detections]
            boxes, scores, cls = boxes[k], scores[k], cls[k]
        results.append({"boxes": boxes, "scores": scores, "labels": cls})
    return results
