"""KITTI object-benchmark calibration: parsing, derived transforms, and plausibility validation.

File format (one per frame, ``training/calib/NNNNNN.txt``), row-major floats:

    P0..P3:          3x4 projection matrices of the rectified cameras 0-3 (0/1 gray, 2/3 colour)
    R0_rect:         3x3 rectifying rotation of camera 0
    Tr_velo_to_cam:  3x4 Velodyne -> (unrectified) camera 0
    Tr_imu_to_velo:  3x4 IMU -> Velodyne

Composition used everywhere (see docs/coordinate_frames.md):

    T_rect<-lidar = R0_rect (4x4) @ Tr_velo_to_cam (4x4)
    w [u, v, 1]^T = P_i @ T_rect<-lidar @ [x, y, z, 1]^T      (camera i, rectified)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import Tensor

from argus_bev.geometry.frames import NOMINAL_R_CAM_FROM_LIDAR
from argus_bev.geometry.projection import split_projection, stereo_baseline
from argus_bev.geometry.transforms import invert_rigid, is_rotation, to_homogeneous_4x4, transform_points

_SHAPES = {"P0": (3, 4), "P1": (3, 4), "P2": (3, 4), "P3": (3, 4), "R0_rect": (3, 3),
           "Tr_velo_to_cam": (3, 4), "Tr_imu_to_velo": (3, 4)}
_REQUIRED = ("P2", "P3", "R0_rect", "Tr_velo_to_cam")


class CalibrationError(ValueError):
    """Raised when a calibration file cannot be parsed."""


@dataclass
class CalibrationCheck:
    name: str
    passed: bool
    value: float | str
    requirement: str


@dataclass
class CalibrationReport:
    checks: list[CalibrationCheck] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def failures(self) -> list[CalibrationCheck]:
        return [c for c in self.checks if not c.passed]

    def add(self, name: str, passed: bool, value: float | str, requirement: str) -> None:
        self.checks.append(CalibrationCheck(name, bool(passed), value, requirement))


@dataclass(frozen=True)
class KittiCalibration:
    """Calibration of one KITTI frame; all matrices float64 tensors."""

    P0: Tensor
    P1: Tensor
    P2: Tensor
    P3: Tensor
    R0_rect: Tensor
    Tr_velo_to_cam: Tensor
    Tr_imu_to_velo: Tensor | None = None

    # ----------------------------------------------------------------- parsing
    @classmethod
    def from_file(cls, path: str | Path) -> "KittiCalibration":
        return cls.from_text(Path(path).read_text(encoding="utf-8"), source=str(path))

    @classmethod
    def from_text(cls, text: str, source: str = "<text>") -> "KittiCalibration":
        mats: dict[str, Tensor] = {}
        for lineno, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            key, sep, values = line.partition(":")
            key = key.strip()
            if not sep:
                raise CalibrationError(f"{source}:{lineno}: expected 'key: values'")
            if key not in _SHAPES:
                continue  # tolerate extra keys
            try:
                nums = [float(v) for v in values.split()]
            except ValueError as exc:
                raise CalibrationError(f"{source}:{lineno}: non-numeric value in {key}") from exc
            rows, cols = _SHAPES[key]
            if len(nums) != rows * cols:
                raise CalibrationError(f"{source}:{lineno}: {key} needs {rows * cols} values, got {len(nums)}")
            t = torch.tensor(nums, dtype=torch.float64).reshape(rows, cols)
            if not torch.isfinite(t).all():
                raise CalibrationError(f"{source}:{lineno}: {key} contains non-finite values")
            mats[key] = t
        missing = [k for k in _REQUIRED if k not in mats]
        if missing:
            raise CalibrationError(f"{source}: missing required keys {missing}")
        return cls(P0=mats.get("P0", mats["P2"]), P1=mats.get("P1", mats["P3"]), P2=mats["P2"], P3=mats["P3"],
                   R0_rect=mats["R0_rect"], Tr_velo_to_cam=mats["Tr_velo_to_cam"],
                   Tr_imu_to_velo=mats.get("Tr_imu_to_velo"))

    # ----------------------------------------------------------------- derived quantities
    @property
    def T_rect_from_lidar(self) -> Tensor:
        """4x4: LiDAR -> rectified camera-0 frame (``R0_rect @ Tr_velo_to_cam``)."""
        return to_homogeneous_4x4(self.R0_rect) @ to_homogeneous_4x4(self.Tr_velo_to_cam)

    @property
    def T_lidar_from_rect(self) -> Tensor:
        return invert_rigid(self.T_rect_from_lidar)

    def P(self, cam: int) -> Tensor:
        """Projection matrix of camera ``cam`` (0-3)."""
        return {0: self.P0, 1: self.P1, 2: self.P2, 3: self.P3}[cam]

    def K(self, cam: int = 2) -> Tensor:
        return split_projection(self.P(cam))[0]

    def camera_offset(self, cam: int) -> Tensor:
        """Translation t_i in ``P_i = K [I | t_i]`` (rectified cam0 -> camera i, metres)."""
        return split_projection(self.P(cam))[1]

    def camera_center_lidar(self, cam: int) -> Tensor:
        """Optical centre of camera ``cam`` in the LiDAR frame: T_lidar<-rect (-t_i)."""
        return transform_points(self.T_lidar_from_rect, -self.camera_offset(cam)[None])[0]

    @property
    def stereo_baseline_23(self) -> float:
        """Baseline between colour cameras 2 (left) and 3 (right), metres."""
        return stereo_baseline(self.P2, self.P3)

    # ----------------------------------------------------------------- validation
    def validate(self, image_hw: tuple[int, int] | None = None) -> CalibrationReport:
        """Plausibility checks for KITTI-like rigs; failures mean the geometry cannot be trusted."""
        r = CalibrationReport()
        r.add("R0_rect is a rotation", is_rotation(self.R0_rect, 1e-4), "orthonormal", "R R^T = I, det = +1")
        R_tr = self.Tr_velo_to_cam[:, :3]
        r.add("Tr_velo_to_cam rotation block is a rotation", is_rotation(R_tr, 1e-3), "orthonormal",
              "R R^T = I, det = +1 (tol 1e-3)")
        R_rect = self.T_rect_from_lidar[:3, :3]
        cos = ((R_rect @ NOMINAL_R_CAM_FROM_LIDAR.T).trace().item() - 1) / 2
        angle = math.degrees(math.acos(max(-1.0, min(1.0, cos))))
        r.add("LiDAR->camera axes match convention", angle < 5.0, round(angle, 3),
              "< 5 deg from (cam x=-lidar y, cam y=-lidar z, cam z=lidar x)")
        t_norm = float(torch.linalg.vector_norm(self.Tr_velo_to_cam[:, 3]))
        r.add("LiDAR->camera translation magnitude", t_norm < 1.0, round(t_norm, 4), "< 1 m")
        K2, K3 = self.K(2), self.K(3)
        r.add("positive focal lengths", bool(K2[0, 0] > 0 and K2[1, 1] > 0), f"fx={K2[0, 0]:.2f}, fy={K2[1, 1]:.2f}", "> 0")
        r.add("zero skew", abs(K2[0, 1].item()) < 1e-6, K2[0, 1].item(), "K[0,1] = 0")
        same = torch.allclose(K2, K3, rtol=1e-6, atol=1e-6)
        r.add("cameras 2 and 3 share intrinsics", same, float((K2 - K3).abs().max()), "rectified stereo: K2 = K3")
        t2, t3 = self.camera_offset(2), self.camera_offset(3)
        dyz = float((t2[1:] - t3[1:]).abs().max())
        r.add("stereo offset purely horizontal", dyz < 0.01, round(dyz, 5), "|dt_y|, |dt_z| < 1 cm")
        b = self.stereo_baseline_23
        r.add("stereo baseline 2->3", 0.4 < b < 0.7, round(b, 4), "0.4 m < b < 0.7 m (KITTI rig ~0.54 m)")
        if image_hw is not None:
            H, W = image_hw
            cx, cy = K2[0, 2].item(), K2[1, 2].item()
            r.add("principal point inside image", 0 <= cx < W and 0 <= cy < H, f"({cx:.1f}, {cy:.1f})", f"within {W}x{H}")
        return r
