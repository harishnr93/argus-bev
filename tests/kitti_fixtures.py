"""Helpers to build tiny synthetic KITTI-layout trees.

``tests/fixtures/kitti_calib_synthetic.txt`` / ``kitti_label_synthetic.txt`` are made-up values in the KITTI file
format (fx = fy = 720 px, 0.54 m stereo baseline, small rotations; one pedestrian and one car whose 2D boxes are the
projections of their 3D boxes). They contain no KITTI data.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

FIXTURES = Path(__file__).resolve().parent / "fixtures"
CALIB_SYNTH = (FIXTURES / "kitti_calib_synthetic.txt").read_text()
LABEL_SYNTH = (FIXTURES / "kitti_label_synthetic.txt").read_text()


def write_frame(root: Path, fid: str, points: np.ndarray | None = None, labels: str = LABEL_SYNTH,
                image_hw: tuple[int, int] = (370, 1224), right_hw: tuple[int, int] | None = None,
                calib: str = CALIB_SYNTH, skip: tuple[str, ...] = (), split: str = "training") -> None:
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
