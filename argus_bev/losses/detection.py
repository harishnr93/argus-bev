"""Detection losses: penalty-reduced focal loss on the centre heatmap and masked L1 box regression.

Focal loss (CenterNet), with p = sigmoid(logit) clamped to [1e-4, 1 - 1e-4] and Gaussian targets y:

    L_hm = -1/N_pos * sum[ y == 1 : (1 - p)^a log p ;  y < 1 : (1 - y)^b p^a log(1 - p) ],  a = 2, b = 4

Regression: L1 between predictions gathered at the object centre cells and the targets, per-channel
weights, normalised by the number of objects (masked: only cells that hold an object contribute).
Losses are computed in float32 even if the network runs under autocast.
"""

from __future__ import annotations

import torch
from torch import Tensor


def focal_loss(logits: Tensor, target: Tensor, alpha: float = 2.0, beta: float = 4.0) -> Tensor:
    p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    target = target.float()
    pos = target.eq(1).float()
    neg = 1.0 - pos
    pos_loss = torch.log(p) * (1 - p).pow(alpha) * pos
    neg_loss = torch.log(1 - p) * p.pow(alpha) * (1 - target).pow(beta) * neg
    num_pos = pos.sum().clamp(min=1.0)
    return -(pos_loss.sum() + neg_loss.sum()) / num_pos


def gather_cells(feature: Tensor, index: Tensor) -> Tensor:
    """(B, C, H, W) features gathered at flat indices (B, K) -> (B, K, C)."""
    B, C = feature.shape[:2]
    flat = feature.reshape(B, C, -1)
    return flat.gather(2, index[:, None, :].expand(-1, C, -1)).transpose(1, 2)


def regression_loss(reg: Tensor, index: Tensor, mask: Tensor, target: Tensor,
                    code_weights: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Masked L1. Returns the total (scalar) and the per-channel losses (C,)."""
    pred = gather_cells(reg.float(), index)                                # (B, K, C)
    m = mask.float()[..., None]
    per = (torch.abs(pred - target.float()) * m).sum(dim=(0, 1)) / m.sum().clamp(min=1.0)
    w = code_weights.to(per) if code_weights is not None else torch.ones_like(per)
    return (per * w).sum(), per


def detection_loss(outputs: dict[str, Tensor], targets: dict[str, Tensor], hm_weight: float = 1.0,
                   reg_weight: float = 2.0, code_weights: Tensor | None = None) -> dict[str, Tensor]:
    hm = focal_loss(outputs["heatmap"], targets["heatmap"])
    reg, per = regression_loss(outputs["reg"], targets["index"], targets["mask"], targets["reg"], code_weights)
    total = hm_weight * hm + reg_weight * reg
    return {"loss": total, "heatmap": hm.detach(), "reg": reg.detach(), "reg_per_channel": per.detach()}
