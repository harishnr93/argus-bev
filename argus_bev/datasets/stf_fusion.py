"""STF samples for LiDAR + thermal fusion (Phase 8).

Adds to every STF LiDAR sample (stf_lidar):
  * ``thermal`` (1, 480, 640) float32: the frame's FIR image, normalised per image to [0, 1]
    (``normalize_thermal``; the release is 8-bit AGC video, so only relative contrast is meaningful);
  * ``thermal_K`` (3, 3) and ``T_thermal_from_lidar`` (4, 4) from the *estimated* thermal calibration
    (configs/stf/thermal_calibration_estimated.json). The sample's augmentation p_aug = M p is undone
    in the transform, ``T_thermal<-lidar(aug) = T_thermal<-lidar @ M4^-1``, so thermal pixels are sampled
    exactly where the augmented LiDAR points came from;
  * ``presence`` (4,) = (lidar, rgb, depth, thermal). Thermal is 0 when the frame has no FIR image
    (23 labelled frames), when the image is flat (dead / saturated), when dropped for training
    (``fusion.thermal_dropout``, drawn from (seed, epoch, index)), or for every frame with
    ``fusion.drop_thermal: true`` (inference without thermal). Absent thermal is all zeros, never filled.

RGB and stereo depth on STF need the cam_stereo_*_lut archives; they are rejected here until those
inputs are implemented, rather than silently replaced.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from argus_bev.calibration.thermal import THERMAL_HW, ThermalCalibration
from argus_bev.datasets.kitti_lidar import KittiLidarDetection
from argus_bev.datasets.stf_lidar import StfLidarMixin
from argus_bev.models.encoders.thermal import normalize_thermal

REPO_ROOT = Path(__file__).resolve().parents[2]


class StfFusionDetection(StfLidarMixin, KittiLidarDetection):
    def __init__(self, root: str | Path, frame_ids: Sequence[str], cfg: Mapping[str, Any], train: bool, seed: int = 0) -> None:
        super().__init__(root, frame_ids, cfg, train, seed)
        self._stf_init()
        fz = cfg["fusion"]
        self.modalities = list(fz["modalities"])
        unsupported = set(self.modalities) - {"lidar", "thermal"}
        if unsupported:
            raise NotImplementedError(f"STF inputs {sorted(unsupported)} are not implemented yet "
                                      "(they need the cam_stereo_*_lut archives)")
        self.use_thermal = "thermal" in self.modalities
        if self.use_thermal:
            p = Path(fz["thermal_calibration"])
            self.thermal_calib = ThermalCalibration.load(p if p.is_absolute() else REPO_ROOT / p)
            if self.thermal_calib.source != "estimated":
                raise ValueError("STF has no released thermal calibration; expected an estimated one")
            self.K = torch.tensor(self.thermal_calib.K, dtype=torch.float64)
            self.T = torch.tensor(self.thermal_calib.T_fir_from_lidar, dtype=torch.float64)
        self.thermal_dropout = float(fz.get("thermal_dropout", 0.0)) if train else 0.0
        self.drop_thermal = bool(fz.get("drop_thermal", False))

    def thermal_dropped(self, i: int) -> bool:
        if self.thermal_dropout <= 0:
            return False
        return bool(np.random.default_rng([self.seed, self.epoch, i, 8]).random() < self.thermal_dropout)

    def __getitem__(self, i: int) -> dict[str, Any]:
        s = super().__getitem__(i)
        present = 0.0
        if self.use_thermal:
            img = None if self.drop_thermal or self.thermal_dropped(i) else self.make_frame(s["frame_id"]).thermal
            if img is not None:
                if img.shape != THERMAL_HW:
                    raise ValueError(f"{s['frame_id']}: thermal image {img.shape} != {THERMAL_HW}")
                norm, st = normalize_thermal(img)
                present = 0.0 if st["flat"] else 1.0
            th = torch.from_numpy(norm)[None] if present else torch.zeros(1, *THERMAL_HW)
            M4 = torch.eye(4, dtype=torch.float64)
            M4[:3, :3] = s["aug_matrix"]
            s.update(thermal=th, thermal_K=self.K.clone(), T_thermal_from_lidar=self.T @ torch.linalg.inv(M4))
        s["presence"] = torch.tensor([1.0, 0.0, 0.0, present])
        return s


def build_stf_fusion_dataset(root: Path, ids: list[str], cfg: Mapping[str, Any], train: bool, seed: int) -> StfFusionDetection:
    return StfFusionDetection(root, ids, cfg, train=train, seed=seed)
