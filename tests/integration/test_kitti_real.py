"""Checks on the real downloaded KITTI frames (skipped when the dataset is not present)."""

from pathlib import Path

import numpy as np
import pytest
import torch

from argus_bev.datasets.kitti import KittiObjectDataset, validate_frame
from argus_bev.depth.stereo import compute_disparity
from argus_bev.geometry.boxes import points_in_boxes_lidar
from argus_bev.geometry.projection import project_lidar_to_image

ROOT = Path(__file__).resolve().parents[2] / "data/kitti/object"
REQUIRE = ("velodyne", "image_2", "image_3", "calib", "label_2")


@pytest.fixture(scope="module")
def ds() -> KittiObjectDataset:
    if not (ROOT / "training").is_dir():
        pytest.skip("KITTI not downloaded (scripts/download_kitti.py --subset 200)")
    d = KittiObjectDataset(ROOT, require=REQUIRE)
    if len(d) == 0:
        pytest.skip("no complete KITTI frames")
    return d


def test_first_frames_validate(ds: KittiObjectDataset) -> None:
    for i in range(min(5, len(ds))):
        rep = validate_frame(ds[i])
        assert rep["ok"], rep


def test_lidar_projection_and_boxes(ds: KittiObjectDataset) -> None:
    f = ds[0]
    pts = torch.from_numpy(f.points[:, :3]).double()
    pr = project_lidar_to_image(pts, f.calib.T_rect_from_lidar, f.calib.P2, f.image_hw)
    assert 10_000 < int(pr.in_view.sum()) < len(pts)        # front camera sees a fraction of the 360 deg scan
    boxes, _ = f.boxes_lidar()
    if len(boxes):
        assert (points_in_boxes_lidar(pts, boxes).sum(0) > 0).any()


def test_stereo_agrees_with_lidar(ds: KittiObjectDataset) -> None:
    f = ds[0]
    disp = compute_disparity(f.image_left, f.image_right)
    pr = project_lidar_to_image(torch.from_numpy(f.points[:, :3]).double(), f.calib.T_rect_from_lidar, f.calib.P2, f.image_hw)
    m = pr.in_view & (pr.depth > 3) & (pr.depth < 40)
    u = pr.uv[m, 0].round().long().clamp(0, f.image_hw[1] - 1).numpy()
    v = pr.uv[m, 1].round().long().clamp(0, f.image_hw[0] - 1).numpy()
    d = disp[v, u]
    ok = np.isfinite(d)
    z = f.calib.K(2)[0, 0].item() * f.calib.stereo_baseline_23 / d[ok]
    rel = np.abs(z - pr.depth[m].numpy()[ok]) / pr.depth[m].numpy()[ok]
    assert np.median(rel) < 0.05
