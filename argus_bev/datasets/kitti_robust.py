"""KITTI fusion samples with controlled sensor degradation (Phase 7).

Adds to every fusion sample (kitti_fusion):
  * ``image``: the real left colour image, resized to the network size exactly as in the Phase 3 cache
    (INTER_AREA, full frame) and then degraded; the detector recomputes the frozen ResNet features
    from it online, so clean and degraded samples go through the same feature path;
  * degraded stereo depth / validity (disparity noise, invalid blocks) on the cached depth;
  * LiDAR point dropout (before pillarization) and complete modality dropout (presence = 0);
  * ``corruption``: the plan that was applied.

Training plans are sampled per sample from (seed, epoch, index), so clean and degraded examples are
mixed and the mix is reproducible. Evaluation applies ``eval_plan`` (default: clean) to every frame,
with random parts seeded by (seed, index): every model sees identical corrupted inputs.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor

from argus_bev.datasets.kitti import KittiFrame
from argus_bev.datasets.kitti_fusion import KittiFusionDetection
from argus_bev.features.preprocess import resize_image
from argus_bev.robustness.corruptions import (CLEAN, SEVERITY, blur, darken, disparity_noise, drop_points,
                                              invalidate_blocks, sample_plan, validate_plan)

_PLAN_STREAM, _NOISE_STREAM = 7, 11


class KittiRobustFusion(KittiFusionDetection):
    def __init__(self, root, frame_ids: Sequence[str], cfg: Mapping[str, Any], train: bool, seed: int = 0) -> None:
        super().__init__(root, frame_ids, cfg, train, seed)
        self.rob = dict(cfg.get("robustness", {}))
        self.train_cfg = dict(self.rob.get("train", {}))
        self.eval_plan: dict[str, Any] = dict(CLEAN)
        self.image_hw = tuple(self.cache.manifest["layout"]["depth"][0]) if self.cache else (192, 624)

    def set_eval_plan(self, plan: Mapping[str, Any] | None) -> None:
        self.eval_plan = validate_plan(plan or CLEAN)

    def plan(self, i: int) -> dict[str, Any]:
        if self.train and self.train_cfg.get("enabled", True):
            return sample_plan(np.random.default_rng([self.seed, self.epoch, i, _PLAN_STREAM]), self.train_cfg)
        return dict(self.eval_plan) if not self.train else dict(CLEAN)

    def _noise_rng(self, i: int, part: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, self.epoch if self.train else 0, i, _NOISE_STREAM, part])

    def degrade_points(self, points: Tensor, i: int) -> Tensor:
        p = self.plan(i)
        if p["kind"] == "lidar_dropout":
            return drop_points(points, SEVERITY["lidar_dropout"][p["severity"]], self._noise_rng(i, 0))
        return points

    def __getitem__(self, i: int) -> dict[str, Any]:
        s = super().__getitem__(i)
        p = self.plan(i)
        frame = self.make_frame(s["frame_id"])
        img = resize_image(frame.image_left, self.image_hw)
        if p["kind"] == "rgb_dark":
            img = darken(img, SEVERITY["rgb_dark"][p["severity"]])
        elif p["kind"] == "rgb_blur":
            img = blur(img, SEVERITY["rgb_blur"][p["severity"]])
        s["image"] = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).contiguous()
        if self.need_camera and p["kind"] == "depth_noise":
            fx = float(s["P"][0, 0])
            s["depth"], s["valid"] = disparity_noise(s["depth"], s["valid"], fx, frame.calib.stereo_baseline_23,
                                                     SEVERITY["depth_noise"][p["severity"]], self._noise_rng(i, 1))
        elif self.need_camera and p["kind"] == "depth_invalid":
            s["valid"] = invalidate_blocks(s["valid"], SEVERITY["depth_invalid"][p["severity"]], self._noise_rng(i, 2))
        if p["drop"] in ("rgb", "camera"):
            s["presence"][1] = 0.0
        if p["drop"] in ("depth", "camera"):
            s["presence"][2] = 0.0
        s["corruption"] = p
        return s
