"""STF (Seeing Through Fog) samples for the LiDAR detector: same pipeline as KITTI, STF geometry.

Differences from KITTI handled here (all measured on the release, see docs/phases/phase_08_thermal_stf.md):
  * HDL64 (strongest return) scans are float32 (N, 5); intensity is 0..255 (KITTI reflectance 0..1),
    so it is divided by 255 to keep the pillar features in the KITTI range.
  * Camera FOV = rectified left camera, 1024 x 1920, f = 2355.7 (horizontal FOV ~44 deg vs ~81 deg in KITTI).
  * The LiDAR is mounted ~2.15 m above the road (KITTI 1.73 m): configs/stf/* shift the z range.
  * Labels are read through :class:`StfKittiFrame` (KITTI class names; see KITTI_CLASS_MAP).
  * The FOV point cache lives under ``<root>/velodyne_fov`` (``scripts/prepare_lidar_cache.py --dataset stf``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor

from argus_bev.calibration.stf import StfCalibration
from argus_bev.datasets.kitti_lidar import KittiLidarDetection
from argus_bev.datasets.stf import StfKittiFrame

INTENSITY_SCALE = 1.0 / 255.0
STF_FOV_CACHE_DIR = "velodyne_fov"


def stf_fov_cache_valid(root: Path, image_hw: tuple[int, int]) -> bool:
    m = root / STF_FOV_CACHE_DIR / "manifest.json"
    if not m.is_file():
        return False
    man = json.loads(m.read_text())
    return man.get("fov_image_hw") == list(image_hw) and man.get("intensity_scale") == INTENSITY_SCALE


class StfLidarMixin:
    """Dataset hooks for STF; mixed in before a KITTI dataset class."""

    root: Path

    def _stf_init(self) -> None:
        self.calib = StfCalibration.from_dir(self.root)
        self.fov_hw = self.calib.image_hw
        det = self.cfg["detection"]
        self.use_fov_cache = bool(det.get("fov_only", True)) and stf_fov_cache_valid(self.root, self.fov_hw)

    def make_frame(self, fid: str) -> StfKittiFrame:
        return StfKittiFrame(fid, self.root, self.calib)

    def load_points(self, frame: StfKittiFrame) -> Tensor:
        p = torch.from_numpy(frame.points.copy())
        p[:, 3] *= INTENSITY_SCALE
        return p

    def cached_points(self, fid: str) -> Tensor:
        path = self.root / STF_FOV_CACHE_DIR / f"{fid}.npy"
        try:
            return torch.from_numpy(np.load(path))
        except (EOFError, ValueError) as e:
            raise RuntimeError(f"corrupt FOV cache file {path}; rebuild with "
                               "`python scripts/prepare_stf.py --fov-cache`") from e

    def eval_kwargs(self, frame: StfKittiFrame) -> dict[str, Any]:
        return frame.eval_kwargs


class StfLidarDetection(StfLidarMixin, KittiLidarDetection):
    def __init__(self, root: str | Path, frame_ids: Sequence[str], cfg: Mapping[str, Any], train: bool, seed: int = 0) -> None:
        super().__init__(root, frame_ids, cfg, train, seed)
        self._stf_init()
