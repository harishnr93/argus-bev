"""Thermal (LWIR) image normalisation and a lightweight trainable CNN encoder.

Normalisation. The STF release stores the Axis Q1922 video output: 8-bit grey with the camera's
automatic gain control (AGC), *not* radiometric temperature. Absolute grey levels therefore change
from frame to frame with the AGC, while the relative contrast inside a frame (warm bodies against
the background) is the signal. We map each image robustly to [0, 1] with its own p1 / p99
percentiles. The function is bit-depth aware: 8-bit and 16-bit inputs are converted to float32 exactly
(both fit in float32's 24-bit mantissa) before the percentiles, so a 16-bit radiometric source is not
quantised to 8 bits. Nothing here invents thermal values: a missing image is reported, not filled.

Encoder. No pretrained thermal backbone is used (none is available at this size, and ImageNet RGB
weights do not describe heat). ``ThermalEncoder`` mirrors the stereo-depth encoder: three stride-2
Conv-BN-ReLU blocks + one refinement block on [normalised intensity, local contrast] -> stride 8.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn

from argus_bev.models.encoders.depth import _block

SUPPORTED_DTYPES = (np.uint8, np.uint16, np.float32)


def normalize_thermal(img: np.ndarray, lo_pct: float = 1.0, hi_pct: float = 99.0) -> tuple[np.ndarray, dict]:
    """(H, W) uint8 / uint16 / float32 thermal image -> float32 in [0, 1] and the stats used.

    Constant images (dead or saturated frames) map to all zeros with ``flat=True`` so callers can
    treat them as not informative."""
    if img.ndim != 2:
        raise ValueError(f"thermal image must be (H, W), got {img.shape}")
    if img.dtype.type not in SUPPORTED_DTYPES:
        raise TypeError(f"unsupported thermal dtype {img.dtype}")
    x = img.astype(np.float32)                       # exact for uint8 / uint16
    lo, hi = np.percentile(x, [lo_pct, hi_pct])
    flat = bool(hi - lo < 1e-6)
    out = np.zeros_like(x) if flat else np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return out.astype(np.float32), {"lo": float(lo), "hi": float(hi), "bit_depth": int(img.dtype.itemsize * 8), "flat": flat}


def thermal_input(t: Tensor) -> Tensor:
    """(B, 1, H, W) normalised thermal -> (B, 2, H, W): intensity and local contrast (5x5 std)."""
    pool = lambda a: torch.nn.functional.avg_pool2d(a, 5, 1, 2, count_include_pad=False)  # noqa: E731
    mu = pool(t)
    contrast = (pool(t * t) - mu * mu).clamp(min=0).sqrt()
    return torch.cat([t, contrast * 4.0], 1)


class ThermalEncoder(nn.Module):
    stride = 8

    def __init__(self, in_channels: int = 2, channels: tuple[int, int, int] = (16, 32, 32)) -> None:
        super().__init__()
        c1, c2, c3 = channels
        self.net = nn.Sequential(_block(in_channels, c1, 2), _block(c1, c2, 2), _block(c2, c3, 2), _block(c3, c3, 1))
        self.out_channels = c3

    def forward(self, thermal: Tensor) -> Tensor:
        """(B, 1, H, W) normalised thermal -> (B, C, H/8, W/8)."""
        return self.net(thermal_input(thermal))
