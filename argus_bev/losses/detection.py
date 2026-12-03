"""Detection losses: penalty-reduced focal loss on the centre heatmap and masked L1 box regression.

Focal loss (CenterNet), with p = sigmoid(logit) clamped to [1e-4, 1 - 1e-4] and Gaussian targets y:

    L_hm = -1/N_pos * sum[ y == 1 : (1 - p)^a log p ;  y < 1 : (1 - y)^b p^a log(1 - p) ],  a = 2, b = 4

Regression: L1 between predictions gathered at the object centre cells and the targets, per-channel
weights, normalised by the number of objects (masked: only cells that hold an object contribute).
Losses are computed in float32 even if the network runs under autocast.

Uncertainty (Phase 9, optional ``spec``): for every component with a predicted spread a likelihood term
is added (Gaussian NLL for x, y, z, log l, log w, log h; von Mises NLL for yaw), weighted by
``spec.loss_weight``. With ``spec.mean_from_nll`` the L1 term of the Gaussian components' channels is
dropped, so their means are fitted by the likelihood alone; the yaw mean always keeps its L1 on (sin, cos).
The reported ``reg`` is always the full L1 over all 8 channels (a diagnostic comparable across models).
"""

from __future__ import annotations

import torch
from torch import Tensor

from argus_bev.uncertainty.losses import uncertainty_nll
from argus_bev.uncertainty.parameterization import UncertaintySpec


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
                    code_weights: Tensor | None = None, skip_channels: list[int] | None = None) -> tuple[Tensor, Tensor]:
    """Masked L1. Returns the weighted total over the channels not in ``skip_channels`` (scalar) and the
    per-channel losses of all channels (C,)."""
    pred = gather_cells(reg.float(), index)                                # (B, K, C)
    m = mask.float()[..., None]
    per = (torch.abs(pred - target.float()) * m).sum(dim=(0, 1)) / m.sum().clamp(min=1.0)
    w = code_weights.to(per) if code_weights is not None else torch.ones_like(per)
    if skip_channels:
        w = w.clone()
        w[skip_channels] = 0.0
    return (per * w).sum(), per


def detection_loss(outputs: dict[str, Tensor], targets: dict[str, Tensor], hm_weight: float = 1.0,
                   reg_weight: float = 2.0, code_weights: Tensor | None = None,
                   spec: UncertaintySpec | None = None, cell_size: float = 0.32) -> dict[str, Tensor]:
    hm = focal_loss(outputs["heatmap"], targets["heatmap"])
    use_unc = spec is not None and spec.enabled and "log_var" in outputs
    skip = spec.nll_replaced_channels() if use_unc else None
    reg, per = regression_loss(outputs["reg"], targets["index"], targets["mask"], targets["reg"], code_weights, skip)
    total = hm_weight * hm + reg_weight * reg
    out = {"heatmap": hm.detach(), "reg": (per * (code_weights.to(per) if code_weights is not None else 1.0)).sum().detach(),
           "reg_per_channel": per.detach()}
    if use_unc:
        pred = gather_cells(outputs["reg"].float(), targets["index"])
        lv = gather_cells(outputs["log_var"].float(), targets["index"])
        nll, nll_per = uncertainty_nll(pred, lv, targets["reg"], targets["mask"], spec, cell_size)
        total = total + spec.loss_weight * nll
        out["nll"], out["nll_per_component"] = nll.detach(), nll_per.detach()
    out["loss"] = total
    return out
