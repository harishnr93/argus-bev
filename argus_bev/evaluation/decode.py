"""Decode center-head outputs into 3D boxes, then class-aware rotated NMS.

Decoding: sigmoid heatmap -> 3x3 max-pool peak test -> top-K peaks over all classes -> score
threshold -> boxes from the regression channels at each peak:
    x = (ix + dx) s + x_min,  y = (iy + dy) s + y_min,  (l, w, h) = exp(log dims),
    yaw = atan2(sin, cos) (already in (-pi, pi]).
NMS: greedy, per class, on rotated BEV IoU (pure PyTorch, GPU or CPU).

Uncertainty (Phase 9): if the head returns ``log_var`` and a spec is given, every detection also gets
``log_var`` (N, K) (bounded log variance / log kappa at its peak cell) and ``sigma`` (N, K) in natural
units: metres for x, y, z; relative (log-space) for l, w, h; circular standard deviation (rad) for yaw.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from argus_bev.geometry.bev_grid import BEVGrid
from argus_bev.geometry.rotated_iou import _EPS, bev_intersection_area_paired, iou_bev
from argus_bev.uncertainty.parameterization import UncertaintySpec, sigma_from_log_param


def rotated_nms(boxes: Tensor, scores: Tensor, iou_threshold: float) -> Tensor:
    """Greedy NMS on rotated BEV IoU. Returns kept indices sorted by descending score.

    Phase 11 optimisation: the dense (N, N) IoU on the GPU was ~5 ms per frame on the GTX 1650 Ti regardless of N
    (dozens of tiny kernel launches). Boxes are now moved to the CPU once and the IoU is computed only for the pairs
    whose circumscribed circles overlap (all other pairs have zero intersection, so for thresholds >= 0 the result is
    the same greedy suppression). See tests/unit/test_nms_equivalence.py for the equivalence check against the dense version.
    """
    n = boxes.shape[0]
    if n == 0:
        return torch.zeros(0, dtype=torch.long, device=boxes.device)
    order = scores.argsort(descending=True)
    if iou_threshold < 0:                                       # zero-overlap pairs would also suppress: dense path
        return _rotated_nms_dense(boxes, order, iou_threshold)
    b = boxes[order].detach().float().cpu()
    radius = 0.5 * torch.hypot(b[:, 3], b[:, 4])
    near = torch.cdist(b[:, :2], b[:, :2]) <= radius[:, None] + radius[None] + 1e-3
    i, j = torch.triu(near, diagonal=1).nonzero(as_tuple=True)  # i < j: i has the higher score
    suppress: dict[int, list[int]] = {}
    if i.numel():
        inter = bev_intersection_area_paired(b[i], b[j])
        area = b[:, 3] * b[:, 4]
        iou = inter / (area[i] + area[j] - inter).clamp(min=_EPS)
        hit = iou > iou_threshold
        for a, c in zip(i[hit].tolist(), j[hit].tolist()):
            suppress.setdefault(a, []).append(c)
    suppressed = [False] * n
    keep = []
    for a in range(n):
        if suppressed[a]:
            continue
        keep.append(a)
        for c in suppress.get(a, ()):
            suppressed[c] = True
    return order[torch.tensor(keep, dtype=torch.long, device=order.device)]


def _rotated_nms_dense(boxes: Tensor, order: Tensor, iou_threshold: float) -> Tensor:
    """Reference greedy NMS on the dense IoU matrix (pre-Phase-11 implementation)."""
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
                      nms_iou: float | None = 0.1, max_detections: int = 100,
                      spec: UncertaintySpec | None = None) -> list[dict[str, Tensor]]:
    """Per batch element: {'boxes': (N, 7), 'scores': (N,), 'labels': (N,)} in the LiDAR frame,
    plus 'log_var' and 'sigma' (N, K) when the outputs carry uncertainty and ``spec`` is given."""
    heat = torch.sigmoid(outputs["heatmap"].float())
    reg = outputs["reg"].float()
    B, C, H, W = heat.shape
    peaks = heat * (F.max_pool2d(heat, 3, stride=1, padding=1) == heat)
    lv_all = outputs.get("log_var") if spec is not None and spec.enabled else None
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
        lv = lv_all[b].float().reshape(lv_all.shape[1], -1)[:, cell].T if lv_all is not None else None   # (N, K)
        if nms_iou is not None and boxes.shape[0]:
            k = class_aware_nms(boxes, scores, cls, nms_iou)[:max_detections]
            boxes, scores, cls = boxes[k], scores[k], cls[k]
            lv = lv[k] if lv is not None else None
        res = {"boxes": boxes, "scores": scores, "labels": cls}
        if lv is not None:
            res["log_var"] = lv
            res["sigma"] = torch.stack([sigma_from_log_param(c, lv[:, j]) for j, c in enumerate(spec.components)], 1) \
                if lv.shape[0] else lv.new_zeros(0, spec.channels)
        results.append(res)
    return results
