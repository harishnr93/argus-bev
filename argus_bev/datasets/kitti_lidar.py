"""KITTI LiDAR-only detection samples: FOV filtering, augmentation, pillarization and center targets.

Why camera-FOV points only: KITTI labels exist only inside the camera image. Points outside it would
teach the detector that real (unlabelled) cars are background, so points are restricted to the
image of camera 2. All frames use the smallest KITTI image size (370 x 1224) for this test, which
drops at most 18 border columns on the larger images (documented approximation; image files are
not needed for LiDAR-only training).

Augmentation (training only, applied to points and boxes together, in this order):
  random flip about the x axis (y -> -y, yaw -> -yaw), global rotation about z, global scaling.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor

from argus_bev.datasets.kitti import KittiFrame
from argus_bev.geometry.projection import project_lidar_to_image
from argus_bev.geometry.transforms import limit_period
from argus_bev.models.heads.center_head import build_targets
from argus_bev.models.lidar.detector import grids_from_config
from argus_bev.models.lidar.pillar_encoder import pillarize

FOV_IMAGE_HW = (370, 1224)
CAMERA_KEYS = ("rgb_feat", "depth", "valid", "confidence", "P", "T_lidar_from_rect", "presence", "image",
               "thermal", "thermal_K", "T_thermal_from_lidar")
FOV_CACHE_DIR = "velodyne_fov"   # <root>/training/velodyne_fov/NNNNNN.npy + manifest.json (prepare_lidar_cache.py)


def fov_cache_valid(root: Path) -> bool:
    """True if a camera-FOV point cache exists for ``root`` and was built with the current FOV size."""
    import json
    m = root / "training" / FOV_CACHE_DIR / "manifest.json"
    return m.is_file() and json.loads(m.read_text()).get("fov_image_hw") == list(FOV_IMAGE_HW)


def fov_mask(points: Tensor, frame: KittiFrame, image_hw: tuple[int, int] = FOV_IMAGE_HW) -> Tensor:
    pr = project_lidar_to_image(points[:, :3].double(), frame.calib.T_rect_from_lidar, frame.calib.P2, image_hw)
    return pr.in_view


def augment(points: Tensor, boxes: Tensor, rng: np.random.Generator, aug: Mapping[str, Any],
            return_matrix: bool = False) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
    """Apply flip / rotation / scaling. With ``return_matrix`` also return the 3x3 linear map M
    (p_aug = M p) so other modalities' geometry (camera -> LiDAR transform) can follow exactly."""
    points, boxes = points.clone(), boxes.clone()
    M = torch.eye(3, dtype=torch.float64)
    if aug.get("flip_y", False) and rng.random() < 0.5:
        points[:, 1] = -points[:, 1]
        boxes[:, 1] = -boxes[:, 1]
        boxes[:, 6] = -boxes[:, 6]
        M = torch.diag(torch.tensor([1.0, -1.0, 1.0], dtype=torch.float64)) @ M
    lo, hi = aug.get("rotation", (0.0, 0.0))
    if hi > lo:
        th = float(rng.uniform(lo, hi))
        c, s = math.cos(th), math.sin(th)
        R = torch.tensor([[c, -s], [s, c]], dtype=points.dtype)
        points[:, :2] = points[:, :2] @ R.T
        boxes[:, :2] = boxes[:, :2] @ R.T.to(boxes)
        boxes[:, 6] = boxes[:, 6] + th
        M = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64) @ M
    lo, hi = aug.get("scaling", (1.0, 1.0))
    if hi > lo:
        k = float(rng.uniform(lo, hi))
        points[:, :3] *= k
        boxes[:, :6] *= k
        M = k * M
    boxes[:, 6] = limit_period(boxes[:, 6])
    return (points, boxes, M) if return_matrix else (points, boxes)


class KittiLidarDetection(torch.utils.data.Dataset):
    """Training/eval samples for the pillar detector (one KITTI frame each)."""

    def __init__(self, root: str | Path, frame_ids: Sequence[str], cfg: Mapping[str, Any], train: bool, seed: int = 0) -> None:
        self.root, self.frame_ids, self.cfg, self.train, self.seed = Path(root), list(frame_ids), cfg, train, seed
        det = cfg["detection"]
        self.classes = list(det["classes"])
        self.pillar_grid, self.head_grid = grids_from_config(det, int(cfg["model"]["backbone"]["strides"][0]))
        self.epoch = 0
        self.use_fov_cache = bool(det.get("fov_only", True)) and fov_cache_valid(self.root)

    def __len__(self) -> int:
        return len(self.frame_ids)

    # ---- dataset hooks (overridden by other datasets, e.g. STF in stf_lidar.py)
    fov_hw: tuple[int, int] = FOV_IMAGE_HW

    def make_frame(self, fid: str) -> KittiFrame:
        return KittiFrame(fid, self.root)

    def load_points(self, frame: KittiFrame) -> Tensor:
        """Raw (N, 4) points [x, y, z, reflectance in 0..1] in the LiDAR frame."""
        return torch.from_numpy(frame.points)

    def cached_points(self, fid: str) -> Tensor:
        return torch.from_numpy(np.load(self.root / "training" / FOV_CACHE_DIR / f"{fid}.npy"))

    def eval_kwargs(self, frame: KittiFrame) -> dict[str, Any]:
        """Extra arguments for :func:`argus_bev.evaluation.kitti_eval.prepare_frame`."""
        return {}

    def set_epoch(self, epoch: int) -> None:
        """Augmentation randomness = f(seed, epoch, index): reproducible and different every epoch."""
        self.epoch = epoch

    def degrade_points(self, points: Tensor, i: int) -> Tensor:
        """Hook for controlled LiDAR degradation (Phase 7 subclasses); identity here."""
        return points

    def gt_boxes(self, frame: KittiFrame) -> tuple[Tensor, Tensor]:
        boxes, names = frame.boxes_lidar(self.classes)
        labels = torch.tensor([self.classes.index(n) for n in names], dtype=torch.long)
        return boxes.float(), labels

    def __getitem__(self, i: int) -> dict[str, Any]:
        fid = self.frame_ids[i]
        frame = self.make_frame(fid)
        det = self.cfg["detection"]
        if self.use_fov_cache:                                # already FOV-filtered (deterministic, pre-augmentation)
            points = self.cached_points(fid)
        else:
            points = self.load_points(frame)
            if det.get("fov_only", True):
                points = points[fov_mask(points, frame, self.fov_hw)]
        boxes, labels = self.gt_boxes(frame)
        gen = None
        M = torch.eye(3, dtype=torch.float64)
        if self.train:
            rng = np.random.default_rng([self.seed, self.epoch, i])
            points, boxes, M = augment(points, boxes, rng, self.cfg["train"].get("augment", {}), return_matrix=True)
            gen = torch.Generator().manual_seed(int(rng.integers(2**31)))
        points = self.degrade_points(points, i)
        pillars = pillarize(points, self.pillar_grid, int(det["max_points_per_pillar"]), int(det["max_pillars"]), gen)
        t = build_targets(boxes, labels, self.head_grid, len(self.classes), int(det.get("max_objects", 128)),
                          float(det.get("gaussian_overlap", 0.1)), int(det.get("min_radius", 2)),
                          int(det.get("reg_radius", 0)))
        return {"frame_id": fid, "voxels": pillars.voxels, "num_points": pillars.num_points, "coords": pillars.coords,
                "pillar_stats": pillars.stats, "gt_boxes": boxes, "gt_labels": labels, "aug_matrix": M,
                "heatmap": t.heatmap, "index": t.index, "mask": t.mask, "reg": t.reg}


def collate(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Concatenate pillars with a batch index; stack dense targets; keep per-sample metadata as lists."""
    out: dict[str, Any] = {
        "voxels": torch.cat([s["voxels"] for s in samples]),
        "num_points": torch.cat([s["num_points"] for s in samples]),
        "coords": torch.cat([s["coords"] for s in samples]),
        "batch_index": torch.cat([torch.full((s["coords"].shape[0],), b, dtype=torch.long) for b, s in enumerate(samples)]),
        "batch_size": len(samples),
    }
    for k in ("heatmap", "index", "mask", "reg", "aug_matrix") + CAMERA_KEYS:
        if k in samples[0]:
            out[k] = torch.stack([s[k] for s in samples])
    for k in ("frame_id", "gt_boxes", "gt_labels", "pillar_stats", "corruption", "condition", "corruption_info"):
        if k in samples[0]:
            out[k] = [s[k] for s in samples]
    return out


def to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: (v.to(device, non_blocking=True) if isinstance(v, Tensor) else v) for k, v in batch.items()}
