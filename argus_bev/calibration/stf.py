"""Seeing Through Fog (STF / DENSE) calibration: ROS tf tree + rectified stereo projection matrices.

Files (dataset root): ``calib_tf_tree_full.json`` (list of ROS ``geometry_msgs/TransformStamped``),
``calib_cam_stereo_left.json`` / ``calib_cam_stereo_right.json`` (ROS ``CameraInfo``).

Conventions (verified on the released files, see docs/phases/phase_08_thermal_stf.md):

* A tf entry ``parent -> child`` stores the child's pose in the parent frame, i.e. ``T_parent<-child``
  (``p_parent = R p_child + t``). Quaternions are stored un-normalised in some entries (the official
  reader scales them by 360 / 2 pi, which only works because pyquaternion re-normalises) - we normalise.
* The stereo pair is rectified: both ``P`` share ``f = 2355.72``, ``cx, cy``; ``P_right[0, 3] = -f * b``
  with baseline ``b ~ 0.203 m``. ``P`` is expressed in the left optical frame (rectification is folded
  into ``P``, so ``R_rect = I`` as in the official reader).
* The right camera's tf entry is a child of ``cam_stereo_left_optical`` (the official ``load_calib_data``
  treats it as a child of ``body``, which is wrong for the right camera); we only use ``P_right`` and never
  that tf entry for projection.
* LiDAR -> left camera: ``T_cam<-lidar = T_body<-cam^-1 @ T_body<-lidar``.
* FIR (thermal) camera: only a nominal axis-permutation pose ``body -> fir_axis_roof_optical`` exists and no
  intrinsics are released; it is exposed as ``T_body_from_fir_nominal`` and flagged as uncalibrated.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from argus_bev.geometry.transforms import invert_rigid, is_rigid_transform

LIDAR_FRAME = "lidar_hdl64_s3_roof"
CAM_LEFT_FRAME = "cam_stereo_left_optical"
CAM_RIGHT_FRAME = "cam_stereo_right_optical"
FIR_FRAME = "fir_axis_roof_optical"
BODY_FRAME = "body"


class StfCalibrationError(ValueError):
    """Missing or inconsistent STF calibration."""


def quaternion_to_matrix(x: float, y: float, z: float, w: float) -> Tensor:
    """Rotation matrix of a (possibly un-normalised) quaternion, float64."""
    q = torch.tensor([w, x, y, z], dtype=torch.float64)
    n = torch.linalg.norm(q)
    if n < 1e-12:
        raise StfCalibrationError("zero quaternion")
    w, x, y, z = (q / n).tolist()
    return torch.tensor([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=torch.float64)


class TfTree:
    """Static transform tree; :meth:`T` returns ``T_target<-source`` for any two connected frames."""

    def __init__(self, entries: list[dict]) -> None:
        self.parent: dict[str, tuple[str, Tensor]] = {}
        for e in entries:
            child, par = e["child_frame_id"], e["header"]["frame_id"]
            t, r = e["transform"]["translation"], e["transform"]["rotation"]
            T = torch.eye(4, dtype=torch.float64)
            T[:3, :3] = quaternion_to_matrix(r["x"], r["y"], r["z"], r["w"])
            T[:3, 3] = torch.tensor([t["x"], t["y"], t["z"]], dtype=torch.float64)
            if child in self.parent:
                raise StfCalibrationError(f"frame {child!r} has two parents")
            self.parent[child] = (par, T)

    @classmethod
    def from_file(cls, path: str | Path) -> "TfTree":
        return cls(json.loads(Path(path).read_text()))

    @property
    def frames(self) -> set[str]:
        return set(self.parent) | {p for p, _ in self.parent.values()}

    def _to_root(self, frame: str) -> tuple[str, Tensor]:
        """(root, T_root<-frame)."""
        if frame not in self.frames:
            raise StfCalibrationError(f"unknown frame {frame!r}")
        T = torch.eye(4, dtype=torch.float64)
        seen = set()
        while frame in self.parent:
            if frame in seen:
                raise StfCalibrationError("cycle in tf tree")
            seen.add(frame)
            par, T_pc = self.parent[frame]
            T = T_pc @ T
            frame = par
        return frame, T

    def T(self, target: str, source: str) -> Tensor:
        """4x4 float64 ``T_target<-source`` (maps points from ``source`` into ``target``)."""
        r1, T_r_s = self._to_root(source)
        r2, T_r_t = self._to_root(target)
        if r1 != r2:
            raise StfCalibrationError(f"{source!r} and {target!r} are not connected")
        return invert_rigid(T_r_t) @ T_r_s


def _camera_info(path: Path) -> dict:
    d = json.loads(path.read_text())
    P = torch.tensor(d["P"], dtype=torch.float64).reshape(3, 4)
    K = torch.tensor(d["K"], dtype=torch.float64).reshape(3, 3)
    return {"P": P, "K": K, "D": d["D"], "hw": (int(d["height"]), int(d["width"])), "frame": d["header"]["frame_id"]}


@dataclass(frozen=True)
class StfCalibration:
    """KITTI-compatible view: ``P2``/``P3`` (rectified left/right) and ``T_rect_from_lidar``."""

    P2: Tensor                    # 3x4 left rectified projection (float64)
    P3: Tensor                    # 3x4 right rectified projection
    T_cam_from_lidar: Tensor      # 4x4 LiDAR -> left optical (= rectified) frame
    T_body_from_lidar: Tensor
    T_body_from_cam: Tensor
    T_body_from_fir_nominal: Tensor   # nominal mounting pose only (no fine calibration released)
    image_hw: tuple[int, int]
    K_left: Tensor                # unrectified intrinsics (informational)

    @property
    def T_rect_from_lidar(self) -> Tensor:
        return self.T_cam_from_lidar

    @property
    def T_lidar_from_rect(self) -> Tensor:
        return invert_rigid(self.T_cam_from_lidar)

    @property
    def baseline(self) -> float:
        return float(-self.P3[0, 3] / self.P3[0, 0] + self.P2[0, 3] / self.P2[0, 0])

    @classmethod
    def from_dir(cls, root: str | Path, lidar_frame: str = LIDAR_FRAME) -> "StfCalibration":
        root = Path(root)
        files = {n: root / f"calib_{n}.json" for n in ("tf_tree_full", "cam_stereo_left", "cam_stereo_right")}
        missing = [str(p) for p in files.values() if not p.is_file()]
        if missing:
            raise StfCalibrationError(f"missing calibration files: {missing}")
        tf = TfTree.from_file(files["tf_tree_full"])
        left, right = _camera_info(files["cam_stereo_left"]), _camera_info(files["cam_stereo_right"])
        if left["frame"] != CAM_LEFT_FRAME or right["frame"] != CAM_RIGHT_FRAME:
            raise StfCalibrationError(f"unexpected camera frames {left['frame']}, {right['frame']}")
        return cls(
            P2=left["P"], P3=right["P"],
            T_cam_from_lidar=tf.T(CAM_LEFT_FRAME, lidar_frame),
            T_body_from_lidar=tf.T(BODY_FRAME, lidar_frame),
            T_body_from_cam=tf.T(BODY_FRAME, CAM_LEFT_FRAME),
            T_body_from_fir_nominal=tf.T(BODY_FRAME, FIR_FRAME),
            image_hw=left["hw"], K_left=left["K"],
        )

    def checks(self) -> dict[str, tuple[bool, float]]:
        """Consistency checks on the released calibration (value, pass)."""
        P2, P3 = self.P2, self.P3
        same_intr = float((P2[:, :3] - P3[:, :3]).abs().max())
        return {
            "rigid_T_cam_from_lidar": (is_rigid_transform(self.T_cam_from_lidar), 0.0),
            "stereo_rectified_same_intrinsics": (same_intr < 1e-6, same_intr),
            "left_P_no_translation": (float(P2[:, 3].abs().max()) < 1e-9, float(P2[:, 3].abs().max())),
            "baseline_m_in_[0.1,0.5]": (0.1 < self.baseline < 0.5, self.baseline),
            # camera z (optical axis) should point forward = body +x, camera y down = body -z
            "cam_z_is_body_forward": (float(self.T_body_from_cam[0, 2]) > 0.99, float(self.T_body_from_cam[0, 2])),
            "cam_y_is_body_down": (float(self.T_body_from_cam[2, 1]) < -0.99, float(self.T_body_from_cam[2, 1])),
        }
