"""py123d -> KITTI export geometry (argus_bev/datasets/py123d_kitti.py) on a synthetic stereo rig."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from argus_bev.calibration.kitti import KittiCalibration
from argus_bev.datasets.kitti import parse_label_file
from argus_bev.datasets.py123d_kitti import (KITTI_HW, KITTI_LIDAR_HEIGHT, calib_text, ground_height, label_lines,
                                             occlusion_proxy, rectify_image, stereo_rectification, velo_from_ego)
from argus_bev.geometry.boxes import kitti_camera_boxes_to_lidar


def cam_pose(x, y, z, yaw_deg=0.0, pitch_deg=0.0):
    """camera -> ego pose for an OpenCV camera looking along ego +x (x right = -y_ego, y down = -z_ego)."""
    base = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)      # columns: cam x, y, z axes in ego
    a, p = np.radians(yaw_deg), np.radians(pitch_deg)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    T = np.eye(4)
    T[:3, :3] = Rz @ Ry @ base
    T[:3, 3] = [x, y, z]
    return T


@pytest.fixture
def rig():
    K = np.array([[1680.0, 0, 1024], [0, 1680.0, 775], [0, 0, 1]])
    D = np.array([-0.27, -0.05, 0.0, 0.0, 0.12])
    return K, D, cam_pose(1.6, 0.25, 1.2, 0.3, 0.4), cam_pose(1.6, -0.25, 1.2, -0.2, 0.3)


def test_rectification_rows_align_and_baseline(rig):
    K, D, Tl, Tr = rig
    r = stereo_rectification(K, D, K, D, Tl, Tr, (1550, 2048))
    assert r.baseline == pytest.approx(0.5, abs=2e-3)
    calib = KittiCalibration.from_text(calib_text(r.P_left, r.P_right, r.R1, np.linalg.inv(Tl)))
    assert calib.stereo_baseline_23 == pytest.approx(0.5, abs=2e-3)
    # a 3D point in the left-camera frame projects to the same row in both rectified images
    X = np.array([[2.0, 0.5, 15.0, 1.0], [-3.0, 1.2, 30.0, 1.0]])
    rect = (r.R1 @ X[:, :3].T).T
    for x in rect:
        ul = r.P_left @ np.r_[x, 1]
        ur = r.P_right @ np.r_[x, 1]
        assert ul[1] / ul[2] == pytest.approx(ur[1] / ur[2], abs=1e-6)
        disp = ul[0] / ul[2] - ur[0] / ur[2]
        assert disp == pytest.approx(r.P_left[0, 0] * r.baseline / x[2], rel=1e-6)
    img = np.zeros((1550, 2048, 3), np.uint8)
    assert rectify_image(img, r.map_l, r) .shape == (*KITTI_HW, 3)


def test_label_lines_roundtrip(tmp_path, rig):
    K, D, Tl, Tr = rig
    r = stereo_rectification(K, D, K, D, Tl, Tr, (1550, 2048))
    T_ve = velo_from_ego((1.35, 0.0), -0.3)
    Tr_velo_to_cam = np.linalg.inv(Tl) @ np.linalg.inv(T_ve)
    T_rect = np.eye(4)
    T_rect[:3, :3] = r.R1
    T_rect = T_rect @ Tr_velo_to_cam
    boxes = np.array([[15.0, 2.0, -1.0, 4.2, 1.8, 1.5, 0.3],      # visible car
                      [-10.0, 0.0, -1.0, 4.0, 1.8, 1.5, 0.0],     # behind the camera: dropped
                      [25.0, -3.0, -0.9, 4.5, 1.9, 1.6, -1.2]])
    lines = label_lines(boxes, ["Car", "Car", "Car"], [80, 80, 5], T_rect, r.P_left)
    assert len(lines) == 2
    p = tmp_path / "l.txt"
    p.write_text("\n".join(lines) + "\n")
    objs = parse_label_file(p)
    assert [o.occluded for o in objs] == [0, 2]
    cam = torch.tensor([o.box_camera() for o in objs], dtype=torch.float64)
    back = kitti_camera_boxes_to_lidar(cam, torch.from_numpy(T_rect)).numpy()
    np.testing.assert_allclose(back[:, :6], boxes[[0, 2], :6], atol=0.011)      # label lines are rounded to 1 cm
    d = (back[:, 6] - boxes[[0, 2], 6] + np.pi) % (2 * np.pi) - np.pi
    assert np.abs(d).max() < 0.011


def test_ground_height_and_virtual_velodyne():
    rng = np.random.default_rng(0)
    ground = np.c_[rng.uniform(4, 20, 3000), rng.uniform(-4, 4, 3000), rng.normal(-0.32, 0.01, 3000)]
    clutter = np.c_[rng.uniform(4, 20, 500), rng.uniform(-4, 4, 500), rng.uniform(0, 0.9, 500)]
    gz = ground_height(np.r_[ground, clutter])
    assert gz == pytest.approx(-0.32, abs=0.03)
    assert ground_height(ground[:50]) is None
    T = velo_from_ego((1.35, 0.1), gz)
    p = np.array([5.0, 0.0, gz, 1.0])
    assert (T @ p)[2] == pytest.approx(-KITTI_LIDAR_HEIGHT)
    assert (T @ np.array([1.35, 0.1, 0, 1]))[:2] == pytest.approx([0, 0])


def test_occlusion_proxy():
    assert [occlusion_proxy(n) for n in (None, -1, 0, 9, 10, 49, 50)] == [0, 0, 2, 2, 1, 1, 0]
