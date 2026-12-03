"""Which box components carry a predicted uncertainty, in which units, and how it is bounded.

Components and their distributions (all *aleatoric*: the spread of the residual given this input;
they say nothing about the model's own parameter uncertainty):

    x, y   Gaussian on the metric centre residual. The head regresses the sub-cell offset (dx, dy)
           in cell units; the residual is converted to metres (x cell size) before the likelihood,
           so sigma_x, sigma_y are in metres.
    z      Gaussian on the centre height residual, metres.
    l w h  Gaussian on the *log* dimension residual (= log-normal dimensions; positive support).
           sigma is dimensionless: approximately the relative size error.
    yaw    von Mises on the wrapped angle error (a Gaussian on a wrapped angle is not a valid
           density: an error of +pi - eps and -pi + eps are neighbours). The head predicts the
           log concentration log kappa; the reported spread is the circular standard deviation
           sqrt(-2 ln(I1(kappa) / I0(kappa))) in radians.

Raw head outputs are mapped into [lo, hi] with a *soft* clamp (identity in the interior, smooth
saturation at both ends, gradient never exactly zero), so exp(-s) can neither overflow nor vanish.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import Tensor

COMPONENTS = ("x", "y", "z", "l", "w", "h", "yaw")
# regression channel (REG_NAMES index) whose mean the component describes
REG_CHANNEL = {"x": 0, "y": 1, "z": 2, "l": 3, "w": 4, "h": 5}
GAUSSIAN = ("x", "y", "z", "l", "w", "h")

# defaults: log-variance bounds (Gaussian) or log-kappa bounds (yaw) and the initial value
DEFAULT_BOUNDS = {"x": (-9.21, 2.77), "y": (-9.21, 2.77), "z": (-9.21, 2.77),      # sigma 1 cm .. 4 m
                  "l": (-10.6, 0.0), "w": (-10.6, 0.0), "h": (-10.6, 0.0),          # sigma 0.5 % .. 100 %
                  "yaw": (-3.0, 9.2)}                                               # kappa 0.05 .. 1e4
DEFAULT_INIT = {"x": math.log(0.2 ** 2), "y": math.log(0.2 ** 2), "z": math.log(0.2 ** 2),
                "l": math.log(0.05 ** 2), "w": math.log(0.05 ** 2), "h": math.log(0.05 ** 2), "yaw": math.log(10.0)}


def soft_clamp(x: Tensor, lo: Tensor | float, hi: Tensor | float) -> Tensor:
    """Smooth map R -> (lo, hi): lo + softplus(x - lo), then hi - softplus(hi - .).

    ~identity for lo + 3 < x < hi - 3, non-decreasing, derivative in (0, 1]. The result lies in
    [lo - log(1 + exp(lo - hi)), hi]: the lower bound is undershot by at most that (6e-6 for hi - lo = 12)."""
    y = lo + F.softplus(x - lo)
    return hi - F.softplus(hi - y)


@dataclass(frozen=True)
class UncertaintySpec:
    components: tuple[str, ...] = ()
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    init: dict[str, float] = field(default_factory=dict)
    loss_weight: float = 1.0          # lambda on the summed NLL terms
    beta: float = 0.0                 # beta-NLL (Seitzer et al. 2022): NLL * stopgrad(sigma^(2 beta)); 0 = plain NLL
    mean_from_nll: bool = True        # Gaussian means trained by the NLL (L1 dropped for those channels)

    @property
    def enabled(self) -> bool:
        return len(self.components) > 0

    @property
    def channels(self) -> int:
        return len(self.components)

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "UncertaintySpec":
        u = cfg.get("uncertainty") or {}
        if not u.get("enabled", False):
            return cls()
        comps = tuple(u.get("components", ("x", "y", "z")))
        bad = [c for c in comps if c not in COMPONENTS]
        if bad or len(set(comps)) != len(comps):
            raise ValueError(f"uncertainty.components must be distinct members of {COMPONENTS}, got {comps}")
        bounds = {c: tuple(float(v) for v in (u.get("bounds", {}) or {}).get(c, DEFAULT_BOUNDS[c])) for c in comps}
        for c, (lo, hi) in bounds.items():
            if not lo < hi:
                raise ValueError(f"uncertainty bounds for {c} must satisfy lo < hi, got {(lo, hi)}")
        init = {c: float((u.get("init", {}) or {}).get(c, DEFAULT_INIT[c])) for c in comps}
        beta = float(u.get("beta", 0.0))
        if not 0.0 <= beta <= 1.0:
            raise ValueError(f"uncertainty.beta must be in [0, 1], got {beta}")
        return cls(comps, bounds, init, float(u.get("loss_weight", 1.0)), beta, bool(u.get("mean_from_nll", True)))

    def lo_hi(self, like: Tensor) -> tuple[Tensor, Tensor]:
        lo = torch.tensor([self.bounds[c][0] for c in self.components], dtype=like.dtype, device=like.device)
        hi = torch.tensor([self.bounds[c][1] for c in self.components], dtype=like.dtype, device=like.device)
        return lo, hi

    def bound(self, raw: Tensor, dim: int = 1) -> Tensor:
        """Soft-clamp raw head outputs; ``dim`` is the component axis."""
        lo, hi = self.lo_hi(raw)
        shape = [1] * raw.dim()
        shape[dim] = -1
        return soft_clamp(raw, lo.view(shape), hi.view(shape))

    def nll_replaced_channels(self) -> list[int]:
        """Regression channels whose L1 term is replaced by the Gaussian NLL."""
        return [REG_CHANNEL[c] for c in self.components if c in GAUSSIAN] if self.mean_from_nll else []


def log_bessel_i0(kappa: Tensor) -> Tensor:
    """log I0(kappa), stable for large kappa (I0 overflows float32 above ~88)."""
    return torch.log(torch.special.i0e(kappa)) + kappa


def von_mises_circular_std(kappa: Tensor) -> Tensor:
    """sqrt(-2 ln R), R = I1(kappa) / I0(kappa) = mean resultant length (radians)."""
    R = (torch.special.i1e(kappa) / torch.special.i0e(kappa)).clamp(1e-12, 1 - 1e-12)
    return torch.sqrt(-2.0 * torch.log(R))


def sigma_from_log_param(name: str, s: Tensor) -> Tensor:
    """Natural-unit spread for a bounded log variance (Gaussian) or log kappa (yaw)."""
    if name == "yaw":
        return von_mises_circular_std(torch.exp(s.double())).to(s.dtype)
    return torch.exp(0.5 * s)
