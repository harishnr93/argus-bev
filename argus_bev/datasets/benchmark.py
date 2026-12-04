"""Phase 10 benchmark datasets: evaluation samples with one benchmark condition applied.

    KittiBenchmarkFusion   KITTI LiDAR + RGB + depth (Phase 7 protocol: online RGB from the real image)
    KittiLidarBenchmark    KITTI LiDAR-only pillar models (Phase 9 uncertainty model)
    StfBenchmarkFusion     Seeing Through Fog LiDAR (+ thermal) models (Phase 8)

Only inputs change: points (before pillarization), the image (before the frozen ResNet), stereo depth /
validity, thermal (before normalisation), presence flags, and - for calibration conditions - the
camera->LiDAR transform the *model* uses for lifting. Targets, labels and the evaluator's frames come
from the untouched annotation files (``tests/unit/test_benchmark.py`` checks this). Each sample gets
``condition`` and ``corruption_info`` (realised random parameters, e.g. the removed sector).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor

from argus_bev.datasets.kitti import KittiFrame
from argus_bev.datasets.kitti_lidar import KittiLidarDetection
from argus_bev.features.preprocess import resize_image
from argus_bev.robustness import benchmark as B
from argus_bev.robustness.corruptions import blur, darken, disparity_noise, drop_points, invalidate_blocks, jitter_points


class LidarConditionMixin:
    """degrade_points for the LiDAR and LiDAR-motion conditions (shared by every dataset)."""

    condition: str = "clean"
    bench_seed: int = 0
    frame_ids: list[str]

    def _setup_condition(self, condition: str, seed: int) -> None:
        self.corruption, self.severity = B.parse_condition(condition)
        self.condition = B.condition_name(self.corruption, self.severity)
        self.bench_seed = int(seed)
        self._info: dict[int, dict[str, Any]] = {}

    def _rng(self, i: int, part: int = 0) -> np.random.Generator:
        return B.rng_for(self.bench_seed, self.frame_ids[i], self.corruption.name, part)

    def degrade_points(self, points: Tensor, i: int) -> Tensor:
        c = self.corruption
        if c is None or c.modality not in ("lidar", "motion") or c.name == "motion_cam_rot":
            return points
        v, rng = c.levels[self.severity], self._rng(i)
        if c.name == "lidar_dropout":
            return drop_points(points, v, rng)
        if c.name == "lidar_range":
            return B.lidar_keep_range(points, v, rng)
        if c.name == "lidar_jitter":
            return jitter_points(points, v, rng)
        if c.name == "lidar_fov":
            out, centre = B.lidar_remove_sector(points, v, rng)
            self._info[i] = {"sector_centre_deg": centre, "sector_width_deg": v}
            return out
        if c.name == "lidar_drop":
            return points[:0]
        if c.name == "motion_lidar_rot":
            T = B.random_rigid(rng, v, 0.0)
        else:                                                         # motion_lidar_trans
            T = B.random_rigid(rng, 0.0, v)
        self._info[i] = {"T_new_from_old": T.tolist()}
        return B.lidar_move(points, T)


class KittiLidarBenchmark(LidarConditionMixin, KittiLidarDetection):
    def __init__(self, root, frame_ids: Sequence[str], cfg: Mapping[str, Any], condition: str = "clean", seed: int = 0) -> None:
        KittiLidarDetection.__init__(self, root, frame_ids, cfg, train=False, seed=int(cfg["experiment"]["seed"]))
        self._setup_condition(condition, seed)

    def __getitem__(self, i: int) -> dict[str, Any]:
        s = super().__getitem__(i)
        s["condition"], s["corruption_info"] = self.condition, self._info.pop(i, {})
        return s


@lru_cache(maxsize=None)
def _date_of(devkit: str) -> dict[str, str]:
    d = Path(devkit) / "mapping"
    mapping = [ln.split() for ln in (d / "train_mapping.txt").read_text().splitlines() if ln.strip()]
    rand = [int(x) for x in (d / "train_rand.txt").read_text().replace("\n", "").split(",") if x.strip()]
    return {f"{i:06d}": mapping[r - 1][0] for i, r in enumerate(rand)}


def other_day_calibration(root: Path, devkit: Path, fid: str) -> tuple[Tensor, str]:
    """T_lidar<-rect of another KITTI recording day (calib_wrong:1). Within a day all calibrations are identical."""
    dates = _date_of(str(devkit))
    target = B.OTHER_DAY[dates[fid]]
    rep = next(f for f, d in sorted(dates.items()) if d == target)
    return torch.as_tensor(KittiFrame(rep, root).calib.T_lidar_from_rect, dtype=torch.float64), target


def _kitti_robust_base():
    from argus_bev.datasets.kitti_robust import KittiRobustFusion
    return KittiRobustFusion


class KittiBenchmarkFusion(LidarConditionMixin, _kitti_robust_base()):
    """Phase 7 fusion sample (online RGB, cached depth) with one benchmark condition; training mix disabled."""

    def __init__(self, root, frame_ids: Sequence[str], cfg: Mapping[str, Any], condition: str = "clean", seed: int = 0,
                 devkit: str | Path | None = None) -> None:
        super().__init__(root, frame_ids, cfg, False, int(cfg["experiment"]["seed"]))
        self._setup_condition(condition, seed)
        self.devkit = Path(devkit) if devkit else Path(root) / "devkit"

    def plan(self, i: int) -> dict[str, Any]:
        return {"kind": None, "severity": 0, "drop": None}            # Phase 7 plans are never applied here

    def __getitem__(self, i: int) -> dict[str, Any]:
        s = super().__getitem__(i)                                     # clean camera inputs, corrupted points
        c, sev = self.corruption, self.severity
        info = self._info.pop(i, {})
        if c is not None and c.modality in ("rgb", "depth", "camera", "calibration") or (c is not None and c.name == "motion_cam_rot"):
            v = c.levels[sev]
            fid = s["frame_id"]
            frame = self.make_frame(fid)
            img = None
            if c.name == "rgb_noise":
                img = resize_image(B.add_image_noise(frame.image_left, v, self._rng(i)), self.image_hw)
            elif c.name in ("rgb_dark", "rgb_blur", "rgb_occlusion"):
                img = resize_image(frame.image_left, self.image_hw)
                if c.name == "rgb_dark":
                    img = darken(img, v)
                elif c.name == "rgb_blur":
                    img = blur(img, v)
                else:
                    img, info["covered"] = B.occlude(img, v, self._rng(i))
            if c.name in ("rgb_drop", "camera_drop"):
                s["presence"][1] = 0.0
            if c.name in ("depth_drop", "camera_drop"):
                s["presence"][2] = 0.0
            if self.need_camera:
                if c.name == "depth_noise":
                    s["depth"], s["valid"] = disparity_noise(s["depth"], s["valid"], float(s["P"][0, 0]),
                                                             frame.calib.stereo_baseline_23, v, self._rng(i))
                elif c.name == "depth_invalid":
                    s["valid"] = invalidate_blocks(s["valid"], v, self._rng(i))
                elif c.name == "depth_sparse":
                    s["valid"] = B.sparsify(s["valid"], v, self._rng(i))
                elif c.name in ("calib_rot", "calib_trans") or (c.name == "calib_wrong" and sev > 1):
                    deg, m = {"calib_rot": (v, 0.0), "calib_trans": (0.0, v)}.get(c.name, v if isinstance(v, tuple) else (0, 0))
                    D = B.random_rigid(self._rng(i), deg, m)                  # error of the assumed rect -> LiDAR pose
                    s["T_lidar_from_rect"] = s["T_lidar_from_rect"] @ torch.from_numpy(D)
                    info["assumed_error"] = {"deg": deg, "m": m}
                elif c.name == "calib_wrong":
                    T, day = other_day_calibration(self.root, self.devkit, fid)
                    D = np.linalg.inv(s["T_lidar_from_rect"].numpy()) @ T.numpy()
                    s["T_lidar_from_rect"] = T
                    info["assumed_error"] = {"other_day": day, "deg": B.rotation_angle_deg(D[:3, :3]),
                                             "m": float(np.linalg.norm(D[:3, 3]))}
                elif c.name == "motion_cam_rot":
                    R = B.axis_angle(B.random_unit_vector(self._rng(i)), v)
                    K = s["P"][:, :3].numpy()
                    base = s["image"].permute(1, 2, 0).numpy()
                    img, s["depth"], s["valid"] = B.rotate_camera(base, s["depth"], s["valid"], K, R)
                    info["R_new_from_old"] = R.tolist()
            elif c.name == "motion_cam_rot":                                      # LiDAR-only model: nothing to do
                pass
            if img is not None:
                s["image"] = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).contiguous()
        s["condition"], s["corruption_info"] = self.condition, info
        return s


def _stf_fusion_base():
    from argus_bev.datasets.stf_fusion import StfFusionDetection
    return StfFusionDetection


class StfBenchmarkFusion(LidarConditionMixin, _stf_fusion_base()):
    """STF LiDAR (+ thermal) sample with one benchmark condition. Thermal is corrupted on the raw 8-bit
    AGC image, then normalised exactly as in Phase 8."""

    def __init__(self, root, frame_ids: Sequence[str], cfg: Mapping[str, Any], condition: str = "clean", seed: int = 0) -> None:
        super().__init__(root, frame_ids, cfg, False, int(cfg["experiment"]["seed"]))
        self._setup_condition(condition, seed)

    def __getitem__(self, i: int) -> dict[str, Any]:
        from argus_bev.models.encoders.thermal import normalize_thermal
        s = super().__getitem__(i)
        c, sev = self.corruption, self.severity
        info = self._info.pop(i, {})
        if self.use_thermal and c is not None and c.modality == "thermal" and s["presence"][3] > 0:
            v = c.levels[sev]
            missing = c.name == "thermal_drop" or (c.name == "thermal_missing" and self._rng(i).random() < v)
            if missing:
                s["presence"][3] = 0.0
                s["thermal"] = torch.zeros_like(s["thermal"])
                info["missing"] = True
            elif c.name in ("thermal_noise", "thermal_contrast"):
                raw = self.make_frame(s["frame_id"]).thermal
                raw = B.thermal_add_noise(raw, v, self._rng(i)) if c.name == "thermal_noise" else B.thermal_reduce_contrast(raw, v)
                norm, st = normalize_thermal(raw)
                if st["flat"]:
                    s["presence"][3] = 0.0
                    s["thermal"] = torch.zeros_like(s["thermal"])
                else:
                    s["thermal"] = torch.from_numpy(norm)[None]
                info["grey_levels"] = int(len(np.unique(raw)))
        s["condition"], s["corruption_info"] = self.condition, info
        return s


def build_benchmark_dataset(root: Path, ids: list[str], cfg: Mapping[str, Any], condition: str, seed: int,
                            devkit: Path | None = None) -> KittiLidarDetection:
    from argus_bev.training.train_detector import dataset_name
    fusion = cfg["model"].get("type", "pillars") == "fusion"
    if dataset_name(cfg) == "stf":
        if not fusion:
            raise NotImplementedError("STF benchmark expects the Phase 8 fusion-family models")
        return StfBenchmarkFusion(root, ids, cfg, condition, seed)
    if fusion:
        return KittiBenchmarkFusion(root, ids, cfg, condition, seed, devkit)
    return KittiLidarBenchmark(root, ids, cfg, condition, seed)
