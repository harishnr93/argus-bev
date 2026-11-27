"""KITTI 3D object detection dataset: discovery, lazy loading, labels, validation and splits.

Expected layout (created by ``scripts/download_kitti.py``)::

    <root>/training/{velodyne/*.bin, image_2/*.png, image_3/*.png, calib/*.txt, label_2/*.txt}
    <root>/testing/{velodyne, image_2, image_3, calib}          (no labels)
    <root>/devkit/mapping/{train_mapping.txt, train_rand.txt}   (frame -> raw drive)

Nothing is read from disk until a frame attribute is accessed (``functools.cached_property``),
so building a dataset over 7481 frames is instant and memory stays flat.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
import torch
from torch import Tensor

from argus_bev.calibration.kitti import KittiCalibration
from argus_bev.geometry.boxes import kitti_camera_boxes_to_lidar
from argus_bev.geometry.frames import KITTI_CLASSES

MODALITIES = {
    "velodyne": ("velodyne", ".bin"),
    "image_2": ("image_2", ".png"),
    "image_3": ("image_3", ".png"),
    "calib": ("calib", ".txt"),
    "label_2": ("label_2", ".txt"),
}


class KittiFormatError(ValueError):
    """A KITTI file exists but is malformed."""


# --------------------------------------------------------------------------- raw file readers
def load_velodyne(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a Velodyne scan as (N, 4) float32 ``[x, y, z, reflectance]`` in the LiDAR frame.

    Returns ``(points, n_dropped)``; rows with non-finite values are dropped and counted.
    An empty file yields a (0, 4) array. A size that is not a multiple of 16 bytes is an error.
    """
    raw = np.fromfile(path, dtype=np.float32)
    if raw.size % 4:
        raise KittiFormatError(f"{path}: {raw.size * 4} bytes is not a multiple of 16 (4 x float32 per point)")
    pts = raw.reshape(-1, 4)
    finite = np.isfinite(pts).all(axis=1)
    return pts[finite], int((~finite).sum())


def load_image(path: str | Path) -> np.ndarray:
    """Read a PNG as (H, W, 3) uint8 RGB."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise KittiFormatError(f"{path}: unreadable image")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


@dataclass(frozen=True)
class KittiObject:
    """One line of a KITTI label file (camera-frame annotation)."""

    cls: str
    truncated: float        # 0 (fully visible) .. 1 (leaving image)
    occluded: int           # 0 visible, 1 partly, 2 largely occluded, 3 unknown
    alpha: float            # observation angle [-pi, pi]
    bbox2d: tuple[float, float, float, float]  # (left, top, right, bottom) px in image_2
    hwl: tuple[float, float, float]            # height, width, length (m)
    location: tuple[float, float, float]       # bottom centre in rectified camera coords (m)
    rotation_y: float       # yaw about camera y, [-pi, pi]
    score: float | None = None

    def box_camera(self) -> list[float]:
        """``(x, y, z, h, w, l, ry)`` for :func:`kitti_camera_boxes_to_lidar`."""
        return [*self.location, *self.hwl, self.rotation_y]


def parse_label_file(path: str | Path) -> list[KittiObject]:
    """Parse a ``label_2`` file (15 fields, or 16 with a score). Empty files yield ``[]``."""
    objects = []
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) not in (15, 16):
            raise KittiFormatError(f"{path}:{lineno}: expected 15 or 16 fields, got {len(parts)}")
        try:
            v = [float(x) for x in parts[1:]]
        except ValueError as exc:
            raise KittiFormatError(f"{path}:{lineno}: non-numeric field") from exc
        objects.append(KittiObject(
            cls=parts[0], truncated=v[0], occluded=int(v[1]), alpha=v[2], bbox2d=(v[3], v[4], v[5], v[6]),
            hwl=(v[7], v[8], v[9]), location=(v[10], v[11], v[12]), rotation_y=v[13],
            score=v[14] if len(v) == 15 else None,
        ))
    return objects


# --------------------------------------------------------------------------- frame
@dataclass
class KittiFrame:
    """Lazy view of one frame; each attribute reads its file on first access and caches it."""

    frame_id: str
    root: Path
    split: str = "training"

    def path(self, modality: str) -> Path:
        sub, ext = MODALITIES[modality]
        return self.root / self.split / sub / f"{self.frame_id}{ext}"

    def has(self, modality: str) -> bool:
        return self.path(modality).is_file()

    @cached_property
    def _velodyne(self) -> tuple[np.ndarray, int]:
        return load_velodyne(self.path("velodyne"))

    @property
    def points(self) -> np.ndarray:
        """(N, 4) float32 LiDAR points [x, y, z, reflectance] (non-finite rows removed)."""
        return self._velodyne[0]

    @property
    def n_dropped_points(self) -> int:
        return self._velodyne[1]

    @cached_property
    def image_left(self) -> np.ndarray:
        """Left colour camera (camera 2), (H, W, 3) uint8 RGB."""
        return load_image(self.path("image_2"))

    @cached_property
    def image_right(self) -> np.ndarray:
        """Right colour camera (camera 3), (H, W, 3) uint8 RGB."""
        return load_image(self.path("image_3"))

    @property
    def image_hw(self) -> tuple[int, int]:
        return self.image_left.shape[:2]  # type: ignore[return-value]

    @cached_property
    def calib(self) -> KittiCalibration:
        return KittiCalibration.from_file(self.path("calib"))

    @cached_property
    def objects(self) -> list[KittiObject]:
        """All label lines, including ``DontCare`` (empty for the testing split)."""
        return parse_label_file(self.path("label_2")) if self.split == "training" else []

    def annotated_objects(self, classes: Sequence[str] = KITTI_CLASSES) -> list[KittiObject]:
        """Objects of the given classes (``DontCare`` regions are excluded by default)."""
        return [o for o in self.objects if o.cls in classes]

    def boxes_lidar(self, classes: Sequence[str] = KITTI_CLASSES) -> tuple[Tensor, list[str]]:
        """Canonical LiDAR-frame boxes (M, 7) float64 and their class names."""
        objs = self.annotated_objects(classes)
        if not objs:
            return torch.zeros(0, 7, dtype=torch.float64), []
        cam = torch.tensor([o.box_camera() for o in objs], dtype=torch.float64)
        return kitti_camera_boxes_to_lidar(cam, self.calib.T_rect_from_lidar), [o.cls for o in objs]


# --------------------------------------------------------------------------- discovery
@dataclass
class KittiIndex:
    """What exists on disk for one split."""

    root: Path
    split: str
    ids_by_modality: dict[str, set[str]] = field(default_factory=dict)

    def complete_ids(self, modalities: Iterable[str]) -> list[str]:
        """Sorted frame ids that have every requested modality."""
        sets = [self.ids_by_modality.get(m, set()) for m in modalities]
        return sorted(set.intersection(*sets)) if sets else []

    def summary(self) -> dict[str, int]:
        return {m: len(ids) for m, ids in self.ids_by_modality.items()}


def discover_kitti(root: str | Path, split: str = "training") -> KittiIndex:
    """Index frame ids per modality by listing directories (no file contents are read)."""
    root = Path(root)
    if not (root / split).is_dir():
        raise FileNotFoundError(f"KITTI split directory not found: {root / split}")
    idx = KittiIndex(root=root, split=split)
    for modality, (sub, ext) in MODALITIES.items():
        d = root / split / sub
        idx.ids_by_modality[modality] = {p.stem for p in d.glob(f"*{ext}")} if d.is_dir() else set()
    return idx


def validate_frame(frame: KittiFrame) -> dict[str, object]:
    """Read every modality of a frame and report format/consistency problems (never raises)."""
    report: dict[str, object] = {"frame_id": frame.frame_id, "errors": []}
    errors: list[str] = report["errors"]  # type: ignore[assignment]
    try:
        report["n_points"] = int(frame.points.shape[0])
        report["n_dropped_points"] = frame.n_dropped_points
        if frame.points.shape[0] == 0:
            errors.append("empty point cloud")
    except (OSError, KittiFormatError) as exc:
        errors.append(f"velodyne: {exc}")
    try:
        hl, hr = frame.image_left.shape, frame.image_right.shape
        report["image_hw"] = list(hl[:2])
        if hl != hr:
            errors.append(f"left/right image sizes differ: {hl} vs {hr}")
    except (OSError, KittiFormatError) as exc:
        errors.append(f"image: {exc}")
    try:
        rep = frame.calib.validate(tuple(report["image_hw"]) if "image_hw" in report else None)  # type: ignore[arg-type]
        report["calibration_ok"] = rep.ok
        errors.extend(f"calib: {c.name} = {c.value} (need {c.requirement})" for c in rep.failures)
    except (OSError, ValueError) as exc:
        errors.append(f"calib: {exc}")
    if frame.split == "training":
        try:
            report["n_objects"] = len(frame.annotated_objects())
        except (OSError, KittiFormatError) as exc:
            errors.append(f"label: {exc}")
    report["ok"] = not errors
    return report


# --------------------------------------------------------------------------- splits
def read_drive_mapping(devkit_dir: str | Path) -> dict[str, str]:
    """Map training frame id -> raw drive name using the devkit's ``train_rand``/``train_mapping``.

    ``train_rand.txt`` holds one comma-separated, 1-based permutation: frame i corresponds to
    line ``rand[i]`` of ``train_mapping.txt`` ("<date> <drive> <raw frame>").
    """
    d = Path(devkit_dir) / "mapping"
    mapping = [ln.split() for ln in (d / "train_mapping.txt").read_text().splitlines() if ln.strip()]
    rand = [int(x) for x in (d / "train_rand.txt").read_text().replace("\n", "").split(",") if x.strip()]
    return {f"{i:06d}": mapping[r - 1][1] for i, r in enumerate(rand)}


def make_split(frame_ids: Sequence[str], val_fraction: float = 0.5, seed: int = 0,
               groups: dict[str, str] | None = None) -> tuple[list[str], list[str]]:
    """Deterministic train/val split.

    With ``groups`` (frame -> drive), whole drives go to one side, so no drive is in both
    (avoids near-duplicate frames leaking across the split). Drives are shuffled with ``seed``
    and assigned to val until it holds >= ``val_fraction`` of the frames. Without ``groups`` the
    split is a seeded per-frame shuffle.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    ids = sorted(frame_ids)
    rng = random.Random(seed)
    if groups is None:
        shuffled = ids[:]
        rng.shuffle(shuffled)
        n_val = round(len(ids) * val_fraction)
        val = set(shuffled[:n_val])
    else:
        missing = [i for i in ids if i not in groups]
        if missing:
            raise KeyError(f"{len(missing)} frames have no group, e.g. {missing[:3]}")
        by_group: dict[str, list[str]] = {}
        for i in ids:
            by_group.setdefault(groups[i], []).append(i)
        names = sorted(by_group)
        rng.shuffle(names)
        val = set()
        for g in names:
            if len(val) >= val_fraction * len(ids):
                break
            val.update(by_group[g])
    return [i for i in ids if i not in val], [i for i in ids if i in val]


def write_split_file(ids: Iterable[str], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(ids) + "\n", encoding="utf-8")
    return out


def read_split_file(path: str | Path) -> list[str]:
    return [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


# --------------------------------------------------------------------------- dataset
class KittiObjectDataset(torch.utils.data.Dataset):
    """Indexable KITTI object dataset returning lazy :class:`KittiFrame` objects.

    Only frames that have every modality in ``require`` are included (reported, not silently
    filled). ``frame_ids`` restricts to a split list.
    """

    def __init__(self, root: str | Path, split: str = "training", frame_ids: Sequence[str] | None = None,
                 require: Sequence[str] = ("velodyne", "image_2", "calib", "label_2")) -> None:
        self.root, self.split = Path(root), split
        self.index = discover_kitti(self.root, split)
        available = self.index.complete_ids(require)
        if frame_ids is not None:
            avail = set(available)
            self.missing = [i for i in frame_ids if i not in avail]
            self.frame_ids = [i for i in frame_ids if i in avail]
        else:
            self.missing = []
            self.frame_ids = available

    def __len__(self) -> int:
        return len(self.frame_ids)

    def __getitem__(self, i: int) -> KittiFrame:
        return KittiFrame(self.frame_ids[i], self.root, self.split)

    def frame(self, frame_id: str) -> KittiFrame:
        if frame_id not in set(self.frame_ids):
            raise KeyError(frame_id)
        return KittiFrame(frame_id, self.root, self.split)


# --------------------------------------------------------------------------- temporal sequences
def stereo_sequence(frame: KittiFrame) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Consecutive stereo pairs ending at ``frame``, in temporal order: t-3, t-2, t-1, t.

    Uses KITTI's ``prev_2``/``prev_3`` images (``NNNNNN_01`` = t-1 ... ``_03`` = t-3; the order was
    verified on real data: image difference to frame t grows from _01 to _03). The preceding frames
    share the object frame's calibration. Raises FileNotFoundError if they were not downloaded
    (``scripts/download_kitti.py --prev-frames``).
    """
    base = frame.root / frame.split
    seq = []
    for k in (3, 2, 1):
        left, right = base / "prev_2" / f"{frame.frame_id}_{k:02d}.png", base / "prev_3" / f"{frame.frame_id}_{k:02d}.png"
        if not (left.is_file() and right.is_file()):
            raise FileNotFoundError(f"missing preceding stereo pair {left.name} for frame {frame.frame_id}")
        seq.append((f"t-{k}", load_image(left), load_image(right)))
    seq.append(("t", frame.image_left, frame.image_right))
    return seq
