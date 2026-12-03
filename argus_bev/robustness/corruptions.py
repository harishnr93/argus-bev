"""Controlled, reproducible sensor degradations (Phase 7).

Every corruption has three severity levels with fixed physical parameters (``SEVERITY``). A sample's
corruption is described by a plan ``{"kind", "severity", "drop"}``; random parts (noise, which blocks
or points are removed) are drawn from a generator seeded by (seed, epoch, frame index), so every run
and every evaluation sees the same corrupted inputs.

    rgb_dark       intensity scale s of the 8-bit image (then re-quantised):    0.5 / 0.25 / 0.1
    rgb_blur       Gaussian blur sigma on the 192 x 624 network image [px]:      1 / 2 / 4
    depth_noise    Gaussian disparity noise sigma on the network image [px]:      0.5 / 1 / 2
                   (Z = f b / d, so depth error grows ~ Z^2 as in real stereo)
    depth_invalid  fraction of valid depth pixels removed, in 8 x 8 blocks:      0.25 / 0.5 / 0.75
    lidar_dropout  fraction of LiDAR points removed uniformly at random:          0.3 / 0.6 / 0.9
    drop           complete modality dropout: rgb | depth | camera (= rgb + depth)

Camera corruptions act on one camera stream at a time: RGB corruptions change the image and its
ResNet features, not the cached stereo depth (a dark scene would in reality also degrade stereo;
documented limitation).
"""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np
import torch
from torch import Tensor

SEVERITY: dict[str, dict[int, float]] = {
    "rgb_dark": {1: 0.5, 2: 0.25, 3: 0.1},
    "rgb_blur": {1: 1.0, 2: 2.0, 3: 4.0},
    "depth_noise": {1: 0.5, 2: 1.0, 3: 2.0},
    "depth_invalid": {1: 0.25, 2: 0.5, 3: 0.75},
    "lidar_dropout": {1: 0.3, 2: 0.6, 3: 0.9},
}
KINDS = tuple(SEVERITY)
DROPS = ("rgb", "depth", "camera")
CLEAN: dict[str, Any] = {"kind": None, "severity": 0, "drop": None}


def darken(image: np.ndarray, scale: float) -> np.ndarray:
    """(H, W, 3) uint8 -> uint8 with intensities scaled by ``scale`` and re-quantised."""
    return np.clip(np.rint(image.astype(np.float32) * scale), 0, 255).astype(np.uint8)


def blur(image: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)


def disparity_noise(depth: Tensor, valid: Tensor, fx: float, baseline: float, sigma: float, rng: np.random.Generator,
                    min_depth: float = 2.0, max_depth: float = 80.0) -> tuple[Tensor, Tensor]:
    """Add N(0, sigma^2) noise to the disparity d = fx b / Z of valid pixels; out-of-range results become invalid."""
    z = depth.double()
    d = fx * baseline / z.clamp(min=1e-6)
    noise = torch.from_numpy(rng.normal(0.0, sigma, size=tuple(depth.shape)))
    d2 = d + noise
    z2 = fx * baseline / d2.clamp(min=1e-6)
    ok = valid & (d2 > 0) & (z2 >= min_depth) & (z2 <= max_depth)
    out = torch.where(valid, z2, z).to(depth.dtype)
    return out, ok


def invalidate_blocks(valid: Tensor, fraction: float, rng: np.random.Generator, block: int = 8) -> Tensor:
    """Remove ``fraction`` of the valid pixels in whole ``block`` x ``block`` blocks (random order)."""
    H, W = valid.shape
    by, bx = -(-H // block), -(-W // block)
    pad = torch.zeros(by * block, bx * block, dtype=torch.bool)
    pad[:H, :W] = valid
    per_block = pad.view(by, block, bx, block).sum((1, 3)).flatten().numpy()
    target = fraction * per_block.sum()
    order = rng.permutation(by * bx)
    removed = np.cumsum(per_block[order])
    k = int(np.searchsorted(removed, target, side="left")) + 1 if target > 0 else 0
    drop = np.zeros(by * bx, dtype=bool)
    drop[order[: min(k, len(order))]] = True
    m = torch.from_numpy(drop).view(by, 1, bx, 1).expand(by, block, bx, block).reshape(by * block, bx * block)[:H, :W]
    return valid & ~m


# Phase 9 evaluation-only LiDAR corruption (not part of the Phase 7 training mix / KINDS):
#   lidar_jitter   isotropic Gaussian noise added to every point's x, y, z [m]:   0.02 / 0.05 / 0.10
LIDAR_JITTER_SIGMA: dict[int, float] = {1: 0.02, 2: 0.05, 3: 0.10}


def jitter_points(points: Tensor, sigma: float, rng: np.random.Generator) -> Tensor:
    """Add N(0, sigma^2 I) to x, y, z (reflectance unchanged)."""
    out = points.clone()
    out[:, :3] += torch.from_numpy(rng.normal(0.0, sigma, size=(points.shape[0], 3))).to(points.dtype)
    return out


def drop_points(points: Tensor, fraction: float, rng: np.random.Generator) -> Tensor:
    keep = torch.from_numpy(rng.random(points.shape[0]) >= fraction)
    return points[keep]


def sample_plan(rng: np.random.Generator, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Training plan: clean with probability ``p_clean``, else one corruption kind and severity; independently,
    complete modality dropout with probability ``modality_dropout``."""
    plan = dict(CLEAN)
    kinds = list(cfg.get("kinds", KINDS))
    if kinds and rng.random() >= float(cfg.get("p_clean", 0.4)):
        plan["kind"] = kinds[int(rng.integers(len(kinds)))]
        sev = list(cfg.get("severities", (1, 2, 3)))
        plan["severity"] = int(sev[int(rng.integers(len(sev)))])
    if rng.random() < float(cfg.get("modality_dropout", 0.0)):
        drops = list(cfg.get("drop_kinds", DROPS))
        plan["drop"] = drops[int(rng.integers(len(drops)))]
    return plan


def validate_plan(plan: Mapping[str, Any]) -> dict[str, Any]:
    p = {**CLEAN, **plan}
    if p["kind"] is not None and (p["kind"] not in SEVERITY or p["severity"] not in SEVERITY[p["kind"]]):
        raise ValueError(f"unknown corruption {p['kind']!r} severity {p['severity']!r}")
    if p["drop"] is not None and p["drop"] not in DROPS:
        raise ValueError(f"unknown modality drop {p['drop']!r}")
    return p


def plan_name(plan: Mapping[str, Any]) -> str:
    parts = [f"{plan['kind']}_s{plan['severity']}"] if plan.get("kind") else []
    parts += [f"no_{plan['drop']}"] if plan.get("drop") else []
    return "+".join(parts) or "clean"
