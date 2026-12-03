"""KITTI LiDAR-only samples with an evaluation-time LiDAR corruption (Phase 9).

    lidar_dropout  severity 1 / 2 / 3: remove 30 / 60 / 90 % of the points (uniform; Phase 7 levels)
    lidar_jitter   severity 1 / 2 / 3: add isotropic Gaussian noise sigma = 2 / 5 / 10 cm to x, y, z

The corruption is applied after the camera-FOV filter and before pillarization; its random part is
seeded by (seed, frame index), so every model sees identical corrupted point clouds. Training samples
are never corrupted here (the Phase 9 models are trained on clean data).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from torch import Tensor

from argus_bev.datasets.kitti_lidar import KittiLidarDetection
from argus_bev.robustness.corruptions import LIDAR_JITTER_SIGMA, SEVERITY, drop_points, jitter_points

LIDAR_KINDS = ("lidar_dropout", "lidar_jitter")
_STREAM = 13


def parse_condition(name: str) -> tuple[str | None, int]:
    """'clean' -> (None, 0); 'lidar_jitter:2' -> ('lidar_jitter', 2)."""
    if name == "clean":
        return None, 0
    kind, _, sev = name.partition(":")
    if kind not in LIDAR_KINDS or sev not in ("1", "2", "3"):
        raise ValueError(f"condition must be 'clean' or one of {LIDAR_KINDS} with ':1|2|3', got {name!r}")
    return kind, int(sev)


class KittiLidarCorrupted(KittiLidarDetection):
    def __init__(self, root, frame_ids: Sequence[str], cfg: Mapping[str, Any], train: bool = False, seed: int = 0,
                 condition: str = "clean") -> None:
        super().__init__(root, frame_ids, cfg, train, seed)
        self.kind, self.severity = parse_condition(condition)

    def degrade_points(self, points: Tensor, i: int) -> Tensor:
        if self.kind is None:
            return points
        rng = np.random.default_rng([self.seed, i, _STREAM])
        if self.kind == "lidar_dropout":
            return drop_points(points, SEVERITY["lidar_dropout"][self.severity], rng)
        return jitter_points(points, LIDAR_JITTER_SIGMA[self.severity], rng)
