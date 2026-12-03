"""Seeing Through Fog (STF / DENSE, Bijelic et al. CVPR 2020): discovery, lazy loading, labels, splits.

Expected layout (archives fetched by ``scripts/download_stf.py`` and extracted by
``scripts/prepare_stf.py`` onto the native disk)::

    <root>/calib_{tf_tree_full,cam_stereo_left,cam_stereo_right}.json
    <root>/lidar_hdl64_strongest/<id>.bin      float32 (N, 5) x, y, z, intensity, ring
    <root>/cam_stereo_left_lut/<id>.png        8-bit tone-mapped, rectified 1024 x 1920
    <root>/cam_stereo_right_lut/<id>.png
    <root>/fir_axis/<id>.tiff                  thermal 640 x 480, 8-bit grey stored as 3 identical channels
                                               (camera AGC output, not radiometric; no intrinsics released;
                                               23 labelled frames have no FIR image)
    <root>/cam_left_labels_TMP/<id>.txt        KITTI-like labels, 27 fields
    <root>/labeltool_labels_refined/<id>.json  per-frame weather / daytime / road tags
    <root>/splits/*.txt                        official splits ("<recording>,<frame>" per line)

Frame id = ``<recording>_<frame>``, e.g. ``2018-12-13_15-39-55_02300``.
Every frame carries one calibration (the rig did not change); see :mod:`argus_bev.calibration.stf`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from torch import Tensor

from argus_bev.calibration.stf import StfCalibration
from argus_bev.datasets.kitti import KittiObject
from argus_bev.geometry.boxes import kitti_camera_boxes_to_lidar

MODALITIES = {
    "lidar": ("lidar_hdl64_strongest", ".bin"),
    "image_left": ("cam_stereo_left_lut", ".png"),
    "image_right": ("cam_stereo_right_lut", ".png"),
    "thermal": ("fir_axis", ".tiff"),
    "label": ("cam_left_labels_TMP", ".txt"),
    "tags": ("labeltool_labels_refined", ".json"),
}
# STF classes; "Car" for KITTI-style evaluation = PassengerCar (Vehicle/LargeVehicle kept separate)
STF_CLASSES = ("PassengerCar", "Pedestrian", "RidableVehicle", "LargeVehicle", "Vehicle", "Obstacle")
# STF -> KITTI class names for the shared training/evaluation code. "Vehicle" (vehicle of unspecified
# type) plays KITTI's "Van" role: neighbour class of Car, ignored (neither TP nor FP). Group boxes and
# rows without a 3D box (2D-only, mostly far objects) become DontCare regions.
KITTI_CLASS_MAP = {"PassengerCar": "Car", "Vehicle": "Van", "LargeVehicle": "Truck", "Pedestrian": "Pedestrian",
                   "RidableVehicle": "Cyclist", "Obstacle": "Misc"}
KITTI_FOCAL = 721.5377   # KITTI P2[0, 0]; used to rescale 2D heights for difficulty bins
N_FIELDS = 27


class StfFormatError(ValueError):
    """An STF file exists but is malformed."""


def load_stf_lidar(path: str | Path) -> tuple[np.ndarray, int]:
    """(N, 4) float32 ``[x, y, z, intensity]`` in the HDL64 frame (ring column dropped), n_dropped."""
    raw = np.fromfile(path, dtype=np.float32)
    if raw.size % 5:
        raise StfFormatError(f"{path}: {raw.size} floats is not a multiple of 5")
    pts = raw.reshape(-1, 5)[:, :4]
    finite = np.isfinite(pts).all(axis=1)
    return np.ascontiguousarray(pts[finite]), int((~finite).sum())


def load_image_any_depth(path: str | Path) -> np.ndarray:
    """Read an image keeping its bit depth (8- or 16-bit, 1 or 3 channels); colour returned as RGB."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise StfFormatError(f"{path}: unreadable image")
    if img.ndim == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    return img


def load_thermal(path: str | Path) -> np.ndarray:
    img = load_image_any_depth(path)
    if img.ndim == 3:
        if not (np.array_equal(img[..., 0], img[..., 1]) and np.array_equal(img[..., 0], img[..., 2])):
            raise StfFormatError(f"{path}: thermal image has differing colour channels (false-colour palette?)")
        img = np.ascontiguousarray(img[..., 0])
    return img


@dataclass(frozen=True)
class StfObject:
    cls: str
    truncated: float
    occluded: int
    alpha: float
    bbox2d: tuple[float, float, float, float]
    hwl: tuple[float, float, float]
    location: tuple[float, float, float]      # camera (left optical) frame, metres
    orient3d: float
    rot_xyz: tuple[float, float, float]
    score: float
    quat_xyzw: tuple[float, float, float, float]
    visible: dict[str, bool | None]           # rgb, gated, lidar, radar

    @property
    def is_box(self) -> bool:
        return self.cls != "DontCare" and self.hwl[0] > 0 and self.location[2] > -999


def _bool(s: str) -> bool | None:
    return {"True": True, "False": False}.get(s)


def parse_stf_label_file(path: str | Path) -> list[StfObject]:
    objs = []
    for lineno, line in enumerate(Path(path).read_text().splitlines(), 1):
        p = line.split()
        if not p:
            continue
        if len(p) != N_FIELDS:
            raise StfFormatError(f"{path}:{lineno}: expected {N_FIELDS} fields, got {len(p)}")
        try:
            v = [float(x) for x in p[1:23]]
        except ValueError as exc:
            raise StfFormatError(f"{path}:{lineno}: non-numeric field") from exc
        objs.append(StfObject(
            cls=p[0], truncated=v[0], occluded=int(v[1]), alpha=v[2], bbox2d=(v[3], v[4], v[5], v[6]),
            hwl=(v[7], v[8], v[9]), location=(v[10], v[11], v[12]), orient3d=v[13], rot_xyz=(v[14], v[15], v[16]),
            score=v[17], quat_xyzw=(v[18], v[19], v[20], v[21]),
            visible=dict(zip(("rgb", "gated", "lidar", "radar"), (_bool(s) for s in p[23:27]))),
        ))
    return objs


def stf_boxes_camera(objs: Sequence[StfObject]) -> Tensor:
    """KITTI-style camera boxes ``(x, y, z, h, w, l, ry)`` [bottom centre, yaw about camera y].

    Convention verified against LiDAR point membership on real frames (scripts/validate_stf.py,
    docs/phases/phase_08_thermal_stf.md): ``location`` is the bottom centre and ``ry = orient3d``,
    exactly as in KITTI ``label_2``.
    """
    if not objs:
        return torch.zeros(0, 7, dtype=torch.float64)
    return torch.tensor([[*o.location, *o.hwl, o.orient3d] for o in objs], dtype=torch.float64)


@dataclass
class StfFrame:
    frame_id: str
    root: Path
    calib_obj: StfCalibration | None = None

    def __post_init__(self) -> None:
        self.root = Path(self.root)

    def path(self, modality: str) -> Path:
        sub, ext = MODALITIES[modality]
        return self.root / sub / f"{self.frame_id}{ext}"

    def has(self, modality: str) -> bool:
        return self.path(modality).is_file()

    @cached_property
    def _lidar(self) -> tuple[np.ndarray, int]:
        return load_stf_lidar(self.path("lidar"))

    @property
    def points(self) -> np.ndarray:
        return self._lidar[0]

    @cached_property
    def image_left(self) -> np.ndarray:
        return load_image_any_depth(self.path("image_left"))

    @cached_property
    def image_right(self) -> np.ndarray:
        return load_image_any_depth(self.path("image_right"))

    @cached_property
    def thermal(self) -> np.ndarray | None:
        """(H, W) thermal image at its native bit depth (uint8 in the release), or None if this frame has
        no FIR image. Grey images stored with identical colour channels are collapsed to one channel;
        a genuinely colour (palette) image raises, since palette colours are not thermal intensity."""
        return load_thermal(self.path("thermal")) if self.has("thermal") else None

    @property
    def image_hw(self) -> tuple[int, int]:
        return self.calib.image_hw

    @cached_property
    def calib(self) -> StfCalibration:
        return self.calib_obj if self.calib_obj is not None else StfCalibration.from_dir(self.root)

    @cached_property
    def objects(self) -> list[StfObject]:
        return parse_stf_label_file(self.path("label")) if self.has("label") else []

    @cached_property
    def tags(self) -> dict:
        return json.loads(self.path("tags").read_text()) if self.has("tags") else {}

    def annotated_objects(self, classes: Sequence[str] = STF_CLASSES) -> list[StfObject]:
        return [o for o in self.objects if o.cls in classes and o.is_box]

    def boxes_lidar(self, classes: Sequence[str] = STF_CLASSES) -> tuple[Tensor, list[str]]:
        objs = self.annotated_objects(classes)
        if not objs:
            return torch.zeros(0, 7, dtype=torch.float64), []
        return kitti_camera_boxes_to_lidar(stf_boxes_camera(objs), self.calib.T_rect_from_lidar), [o.cls for o in objs]


def to_kitti_object(o: StfObject) -> KittiObject:
    cls = KITTI_CLASS_MAP.get(o.cls, "DontCare") if o.is_box else "DontCare"
    return KittiObject(cls=cls, truncated=o.truncated, occluded=max(o.occluded, 0), alpha=o.alpha, bbox2d=o.bbox2d,
                       hwl=o.hwl, location=o.location, rotation_y=o.orient3d)


class StfKittiFrame(StfFrame):
    """STF frame seen through KITTI semantics (class names, ``objects`` as :class:`KittiObject`), so the
    KITTI LiDAR/fusion datasets and evaluation run unchanged. Raw STF labels stay in ``stf_objects``."""

    @cached_property
    def stf_objects(self) -> list[StfObject]:
        return parse_stf_label_file(self.path("label")) if self.has("label") else []

    @cached_property
    def objects(self) -> list[KittiObject]:   # type: ignore[override]
        return [to_kitti_object(o) for o in self.stf_objects]

    def annotated_objects(self, classes: Sequence[str] = ("Car",)) -> list[KittiObject]:   # type: ignore[override]
        return [o for o in self.objects if o.cls in classes]

    def boxes_lidar(self, classes: Sequence[str] = ("Car",)) -> tuple[Tensor, list[str]]:
        objs = self.annotated_objects(classes)
        if not objs:
            return torch.zeros(0, 7, dtype=torch.float64), []
        cam = torch.tensor([o.box_camera() for o in objs], dtype=torch.float64)
        return kitti_camera_boxes_to_lidar(cam, self.calib.T_rect_from_lidar), [o.cls for o in objs]

    @property
    def eval_kwargs(self) -> dict:
        """Image size for projected 2D boxes and the 2D-height rescale that maps KITTI's pixel-height
        difficulty thresholds to the same object distances under STF's ~3.3x longer focal length."""
        return {"image_hw": self.calib.image_hw, "height_scale": KITTI_FOCAL / float(self.calib.P2[0, 0])}


def read_stf_split(path: str | Path) -> list[str]:
    """Official split file (``recording,frame`` per line) -> frame ids ``recording_frame``."""
    ids = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line:
            rec, fr = line.split(",")
            ids.append(f"{rec}_{fr}")
    return ids


def recording_of(frame_id: str) -> str:
    return frame_id.rsplit("_", 1)[0]


class StfDataset(torch.utils.data.Dataset):
    def __init__(self, root: str | Path, frame_ids: Sequence[str]) -> None:
        self.root = Path(root)
        self.frame_ids = list(frame_ids)
        self.calib = StfCalibration.from_dir(self.root)   # single rig calibration shared by all frames

    def __len__(self) -> int:
        return len(self.frame_ids)

    def __getitem__(self, i: int) -> StfFrame:
        return StfFrame(self.frame_ids[i], self.root, self.calib)

    def frame(self, frame_id: str) -> StfFrame:
        return StfFrame(frame_id, self.root, self.calib)


def yaw_from_label_quaternion(o: StfObject) -> float:
    """Heading about the camera y axis implied by the label quaternion (cross-check for ``orient3d``)."""
    x, y, z, w = o.quat_xyzw
    return math.atan2(2 * (w * y + x * z), 1 - 2 * (y * y + z * z))
