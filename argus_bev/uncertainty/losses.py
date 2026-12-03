"""Likelihood losses for the uncertainty head.

Gaussian NLL of a residual e with predicted log variance s = log sigma^2 (constant 0.5 log 2 pi kept,
so values are true negative log densities and comparable across models):

    NLL_G(e; s) = 0.5 * (e^2 exp(-s) + s + log 2 pi)

    d/ds  = 0.5 * (1 - e^2 exp(-s))         -> zero at s = log e^2 (the variance matches the residual)
    d/de  = e exp(-s)                        -> large-variance samples are down-weighted (loss attenuation)

beta-NLL (Seitzer et al., ICLR 2022) multiplies each term by stopgrad(sigma^(2 beta)); beta = 0 is the
plain NLL, beta = 1 gives the mean the gradient of an MSE.

von Mises NLL of a wrapped angle error e with log concentration t = log kappa:

    NLL_vM(e; t) = -kappa cos(e) + log(2 pi I0(kappa)),  log I0 via the exponentially scaled i0e.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from argus_bev.uncertainty.parameterization import UncertaintySpec, log_bessel_i0

LOG_2PI = math.log(2 * math.pi)


def gaussian_nll(e: Tensor, s: Tensor, beta: float = 0.0) -> Tensor:
    nll = 0.5 * (e * e * torch.exp(-s) + s + LOG_2PI)
    if beta > 0:
        nll = nll * torch.exp(beta * s).detach()
    return nll


def von_mises_nll(e: Tensor, log_kappa: Tensor) -> Tensor:
    kappa = torch.exp(log_kappa)
    return -kappa * torch.cos(e) + LOG_2PI + log_bessel_i0(kappa)


def wrap_angle(a: Tensor) -> Tensor:
    """Wrap to [-pi, pi)."""
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def component_residuals(pred: Tensor, target: Tensor, spec: UncertaintySpec, cell_size: float) -> Tensor:
    """(..., 8) regression predictions / targets -> (..., K) residuals in each component's natural unit.

    x / y: (dx_pred - dx_t) * cell size [m]; z: metres; l w h: log residual; yaw: wrapped angle difference
    between atan2(sin, cos) of prediction and target (the prediction's mean direction is *detached* for the
    yaw term: the mean is trained by the L1 on (sin, cos); the von Mises term only learns kappa)."""
    cols = []
    for c in spec.components:
        if c in ("x", "y"):
            k = 0 if c == "x" else 1
            cols.append((pred[..., k] - target[..., k]) * cell_size)
        elif c == "z":
            cols.append(pred[..., 2] - target[..., 2])
        elif c in ("l", "w", "h"):
            k = {"l": 3, "w": 4, "h": 5}[c]
            cols.append(pred[..., k] - target[..., k])
        else:
            mu = torch.atan2(pred[..., 6], pred[..., 7]).detach()
            cols.append(wrap_angle(mu - torch.atan2(target[..., 6], target[..., 7])))
    return torch.stack(cols, -1)


def uncertainty_nll(pred: Tensor, log_param: Tensor, target: Tensor, mask: Tensor, spec: UncertaintySpec,
                    cell_size: float) -> tuple[Tensor, Tensor]:
    """Masked mean NLL per component (K,) and their sum. ``pred`` (B, M, 8), ``log_param`` (B, M, K)."""
    e = component_residuals(pred.float(), target.float(), spec, cell_size)
    s = log_param.float()
    terms = []
    for k, c in enumerate(spec.components):
        if c == "yaw":
            terms.append(von_mises_nll(e[..., k], s[..., k]))
        else:
            terms.append(gaussian_nll(e[..., k], s[..., k], spec.beta))
    nll = torch.stack(terms, -1)
    m = mask.float()[..., None]
    per = (nll * m).sum(dim=(0, 1)) / m.sum().clamp(min=1.0)
    return per.sum(), per
