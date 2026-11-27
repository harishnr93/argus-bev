"""KITTI samples for LiDAR + RGB + stereo-depth fusion.

Adds to every LiDAR sample (kitti_lidar) the cached camera inputs from Phase 3
(data/.../cache/features/<spec>/NNNNNN.npz): frozen ResNet-18 layer2 features, stereo depth,
validity (invalid_reason == 0), confidence and the projection matrix of the network image. The
camera -> LiDAR transform is composed with the sample's augmentation map M, so lifted camera
features land exactly where the augmented LiDAR points and boxes are:

    T_lidar<-rect (augmented) = M4 @ T_lidar<-rect,   M4 = [[M, 0], [0, 1]]

A requested modality whose cache entry is missing raises (it is never silently replaced) unless
``fusion.allow_missing_camera`` is true, in which case its presence flag is 0 for that sample.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from argus_bev.datasets.kitti import KittiFrame
from argus_bev.datasets.kitti_lidar import KittiLidarDetection
from argus_bev.features.cache import FeatureCache

REPO_ROOT = Path(__file__).resolve().parents[2]


class KittiFusionDetection(KittiLidarDetection):
    def __init__(self, root: str | Path, frame_ids: Sequence[str], cfg: Mapping[str, Any], train: bool, seed: int = 0) -> None:
        super().__init__(root, frame_ids, cfg, train, seed)
        fz = cfg["fusion"]
        self.modalities = list(fz["modalities"])
        self.need_camera = bool({"rgb", "depth"} & set(self.modalities))
        self.allow_missing = bool(fz.get("allow_missing_camera", False))
        self.cache: FeatureCache | None = None
        if self.need_camera:
            cache_dir = Path(fz["feature_cache_dir"])
            cache_dir = cache_dir if cache_dir.is_absolute() else REPO_ROOT / cache_dir
            spec = json.loads((cache_dir / "manifest.json").read_text())["spec"]
            self.cache = FeatureCache(cache_dir, spec)           # validates the spec hash of the cache

    def __getitem__(self, i: int) -> dict[str, Any]:
        s = super().__getitem__(i)
        present = {m: m in self.modalities for m in ("lidar", "rgb", "depth")}
        if self.need_camera:
            fid = s["frame_id"]
            if self.cache.has(fid):
                a = self.cache.load(fid)
                T = KittiFrame(fid, self.root).calib.T_lidar_from_rect
                M4 = torch.eye(4, dtype=torch.float64)
                M4[:3, :3] = s["aug_matrix"]
                s.update(rgb_feat=torch.from_numpy(a["rgb_layer2"]), depth=torch.from_numpy(a["depth"].astype(np.float32)),
                         valid=torch.from_numpy(a["invalid_reason"] == 0), confidence=torch.from_numpy(a["confidence"].astype(np.float32)),
                         P=torch.from_numpy(a["P2"]), T_lidar_from_rect=M4 @ T)
            elif self.allow_missing:
                present["rgb"] = present["depth"] = False
                hw = tuple(self.cache.manifest["layout"]["depth"][0])
                c, fh, fw = self.cache.manifest["layout"]["rgb_layer2"][0]
                s.update(rgb_feat=torch.zeros(c, fh, fw, dtype=torch.float16), depth=torch.zeros(hw), valid=torch.zeros(hw, dtype=torch.bool),
                         confidence=torch.zeros(hw), P=torch.zeros(3, 4, dtype=torch.float64), T_lidar_from_rect=torch.eye(4, dtype=torch.float64))
            else:
                raise FileNotFoundError(f"camera features for frame {fid} missing from {self.cache.dir} (requested {self.modalities})")
        s["presence"] = torch.tensor([float(present[m]) for m in ("lidar", "rgb", "depth")])
        return s
