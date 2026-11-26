import math

import pytest
import torch

from argus_bev.calibration.kitti import KittiCalibration
from argus_bev.geometry.boxes import (
    box_corners_lidar, boxes_2d_from_corners, iou_2d, kitti_box_corners_camera, kitti_camera_boxes_to_lidar,
    lidar_boxes_to_kitti_camera, points_in_boxes_lidar, project_box_corners,
)
from argus_bev.geometry.frames import NOMINAL_R_CAM_FROM_LIDAR
from argus_bev.geometry.transforms import make_transform, rotation_matrix, transform_points
from tests.kitti_fixtures import CALIB_000000

D = torch.float64
CAL = KittiCalibration.from_text(CALIB_000000)


def nominal_T(tilt: float = 0.0) -> torch.Tensor:
    return make_transform(rotation_matrix("x", tilt) @ NOMINAL_R_CAM_FROM_LIDAR, torch.tensor([0.0, -0.08, -0.27], dtype=D))


def random_lidar_boxes(n: int = 50, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.rand(*s, generator=g, dtype=D)  # noqa: E731
    return torch.cat([r(n, 1) * 60, r(n, 1) * 60 - 30, r(n, 1) * 2 - 2, r(n, 3) * 4 + 0.5, r(n, 1) * 6.28 - 3.14], 1)


def test_box_roundtrip_with_tilted_calibration() -> None:
    boxes = random_lidar_boxes()
    for T in (nominal_T(0.02), CAL.T_rect_from_lidar):
        back = kitti_camera_boxes_to_lidar(lidar_boxes_to_kitti_camera(boxes, T), T)
        assert torch.allclose(back[:, :6], boxes[:, :6], atol=1e-9)
        assert torch.allclose(torch.cos(back[:, 6] - boxes[:, 6]), torch.ones(len(boxes), dtype=D), atol=1e-12)


def test_devkit_corners_match_lidar_corners_exactly_for_ideal_rig() -> None:
    """Two independent corner definitions (KITTI devkit in camera frame vs ours in LiDAR frame)."""
    T = nominal_T()
    cam = lidar_boxes_to_kitti_camera(random_lidar_boxes(), T)
    c_cam_in_lidar = transform_points(torch.linalg.inv(T), kitti_box_corners_camera(cam).reshape(-1, 3)).reshape(-1, 8, 3)
    assert torch.allclose(c_cam_in_lidar, box_corners_lidar(kitti_camera_boxes_to_lidar(cam, T)), atol=1e-9)


def test_devkit_corners_with_real_calibration_within_tilt_error() -> None:
    """With KITTI's real (slightly tilted) rig, the documented yaw approximation costs < 5 cm."""
    cam = torch.tensor([[1.84, 1.47, 8.41, 1.89, 0.48, 1.20, 0.01], [-3.0, 1.7, 25.0, 1.5, 1.6, 4.2, 1.2]], dtype=D)
    T = CAL.T_rect_from_lidar
    a = transform_points(CAL.T_lidar_from_rect, kitti_box_corners_camera(cam).reshape(-1, 3)).reshape(-1, 8, 3)
    b = box_corners_lidar(kitti_camera_boxes_to_lidar(cam, T))
    assert (a - b).norm(dim=-1).max().item() < 0.05


def test_known_label_frame_000000() -> None:
    """Pedestrian in label 000000: x=1.84 y=1.47 z=8.41 h=1.89 w=0.48 l=1.20 ry=0.01."""
    cam = torch.tensor([[1.84, 1.47, 8.41, 1.89, 0.48, 1.20, 0.01]], dtype=D)
    box = kitti_camera_boxes_to_lidar(cam, CAL.T_rect_from_lidar)[0]
    assert box[0].item() == pytest.approx(8.736, abs=0.01)      # ~8.4 m ahead of cam0 + 0.33 m offset
    assert box[1].item() == pytest.approx(-1.868, abs=0.01)     # camera x = +1.84 (right) -> LiDAR y < 0
    assert box[2].item() == pytest.approx(-0.655, abs=0.01)     # centre 0.945 m above its bottom
    assert box[3:6].tolist() == pytest.approx([1.20, 0.48, 1.89])
    assert box[6].item() == pytest.approx(-0.01 - math.pi / 2)


def test_kitti_heading_convention() -> None:
    T = nominal_T()
    box = kitti_camera_boxes_to_lidar(torch.tensor([[0.0, 1.6, 20.0, 1.5, 1.6, 4.0, 0.0]], dtype=D), T)[0]
    assert box[6].item() == pytest.approx(-math.pi / 2)          # faces camera +x = LiDAR -y
    assert box[2].item() == pytest.approx(-(1.6 - 0.75) - 0.08, abs=1e-9)
    assert box[0].item() == pytest.approx(20.27, abs=1e-9)


def test_box_corners_geometry() -> None:
    box = torch.tensor([[10.0, 5.0, -1.0, 4.0, 2.0, 1.5, math.pi / 2]])
    c = box_corners_lidar(box)[0]
    assert torch.allclose(c.mean(0), box[0, :3], atol=1e-6)
    assert torch.allclose((c[0] + c[1]) / 2, torch.tensor([10.0, 7.0, -1.75]), atol=1e-6)   # front edge: heading +y
    assert torch.linalg.norm(c[0] - c[1]).item() == pytest.approx(2.0)                       # width
    assert torch.linalg.norm(c[1] - c[2]).item() == pytest.approx(4.0)                       # length
    assert torch.allclose(c[4:, 2] - c[:4, 2], torch.full((4,), 1.5))                        # height
    cross = torch.linalg.cross(c[1] - c[0], c[2] - c[1])
    assert cross[2] < 0                                                                       # clockwise from above


def test_points_in_boxes() -> None:
    box = torch.tensor([[10.0, 0.0, 0.0, 4.0, 2.0, 2.0, math.pi / 4]], dtype=D)
    d = torch.tensor([math.cos(math.pi / 4), math.sin(math.pi / 4)], dtype=D)
    inside_along = torch.tensor([[10 + 1.9 * d[0], 1.9 * d[1], 0.0]], dtype=D)       # 1.9 m along heading
    outside_across = torch.tensor([[10 - 1.1 * d[1], 1.1 * d[0], 0.0]], dtype=D)     # 1.1 m sideways (> w/2)
    above = torch.tensor([[10.0, 0.0, 1.1]], dtype=D)
    m = points_in_boxes_lidar(torch.cat([inside_along, outside_across, above]), box)
    assert m[:, 0].tolist() == [True, False, False]
    assert points_in_boxes_lidar(above, box, margin=0.2)[0, 0]
    assert points_in_boxes_lidar(torch.zeros(0, 3, dtype=D), box).shape == (0, 1)
    assert points_in_boxes_lidar(above, torch.zeros(0, 7, dtype=D)).shape == (1, 0)


def test_projected_box_and_iou() -> None:
    cam = torch.tensor([[1.84, 1.47, 8.41, 1.89, 0.48, 1.20, 0.01]], dtype=D)
    boxes = kitti_camera_boxes_to_lidar(cam, CAL.T_rect_from_lidar)
    uv, ok = project_box_corners(box_corners_lidar(boxes), CAL.T_rect_from_lidar, CAL.P2)
    assert ok.all()
    b2 = boxes_2d_from_corners(uv, (370, 1224))
    label = torch.tensor([[712.40, 143.00, 810.73, 307.92]], dtype=D)     # annotated 2D box of 000000
    assert iou_2d(b2, label).item() > 0.8
    assert iou_2d(label, label).item() == pytest.approx(1.0)
    assert iou_2d(label, label + 500).item() == 0.0


def test_corner_shape_validation() -> None:
    with pytest.raises(ValueError):
        box_corners_lidar(torch.zeros(3, 6))
