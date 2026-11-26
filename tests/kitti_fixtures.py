"""Helpers to build tiny synthetic KITTI trees and load the real frame-000000 calibration fixture.

``tests/fixtures/kitti_calib_000000.txt`` / ``kitti_label_000000.txt`` are verbatim copies of the
KITTI object training files for frame 000000 (CC BY-NC-SA 3.0), used as known calibration examples.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

FIXTURES = Path(__file__).resolve().parent / "fixtures"
CALIB_000000 = (FIXTURES / "kitti_calib_000000.txt").read_text()
LABEL_000000 = (FIXTURES / "kitti_label_000000.txt").read_text()


def write_frame(root: Path, fid: str, points: np.ndarray | None = None, labels: str = LABEL_000000,
                image_hw: tuple[int, int] = (370, 1224), right_hw: tuple[int, int] | None = None,
                calib: str = CALIB_000000, skip: tuple[str, ...] = (), split: str = "training") -> None:
    """Write one synthetic frame in KITTI layout; modalities in ``skip`` are omitted."""
    base = root / split
    if "velodyne" not in skip:
        pts = points if points is not None else np.array([[10, 0, -1, 0.5], [20, 2, -1.2, 0.3]], np.float32)
        (base / "velodyne").mkdir(parents=True, exist_ok=True)
        pts.astype(np.float32).tofile(base / "velodyne" / f"{fid}.bin")
    for cam, hw in (("image_2", image_hw), ("image_3", right_hw or image_hw)):
        if cam not in skip:
            (base / cam).mkdir(parents=True, exist_ok=True)
            img = np.zeros((*hw, 3), np.uint8)
            img[..., 0] = 200   # pure red in RGB -> written as BGR by cv2
            cv2.imwrite(str(base / cam / f"{fid}.png"), img[..., ::-1])
    if "calib" not in skip:
        (base / "calib").mkdir(parents=True, exist_ok=True)
        (base / "calib" / f"{fid}.txt").write_text(calib)
    if "label_2" not in skip and split == "training":
        (base / "label_2").mkdir(parents=True, exist_ok=True)
        (base / "label_2" / f"{fid}.txt").write_text(labels)
