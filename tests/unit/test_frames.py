import math

import pytest
import torch

from argus_bev.geometry.frames import (
    NOMINAL_R_CAM_FROM_LIDAR, box_corners_lidar, invert_rigid, is_rigid_transform,
    kitti_T_rect_from_lidar, kitti_camera_boxes_to_lidar, lidar_boxes_to_kitti_camera,
    limit_period, make_transform, project_points, to_homogeneous_4x4, transform_points,
)


def _rotation(axis: str, angle: float) -> torch.Tensor:
    c, s = math.cos(angle), math.sin(angle)
    return {
        "x": torch.tensor([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=torch.float64),
        "y": torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=torch.float64),
        "z": torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=torch.float64),
    }[axis]


def nominal_T_rect_from_lidar(tilt: float = 0.0) -> torch.Tensor:
    """Ideal LiDAR->camera extrinsic, optionally tilted about camera x (pitch)."""
    R = _rotation("x", tilt) @ NOMINAL_R_CAM_FROM_LIDAR
    return make_transform(R, torch.tensor([0.0, -0.08, -0.27], dtype=torch.float64))


def test_nominal_axes_map_as_documented() -> None:
    T = nominal_T_rect_from_lidar()
    fwd, left, up = torch.eye(3, dtype=torch.float64)
    origin = transform_points(T, torch.zeros(1, 3, dtype=torch.float64))
    d = lambda v: (transform_points(T, v[None]) - origin)[0]  # noqa: E731
    assert torch.allclose(d(fwd), torch.tensor([0.0, 0, 1], dtype=torch.float64))   # lidar x -> cam z
    assert torch.allclose(d(left), torch.tensor([-1.0, 0, 0], dtype=torch.float64))  # lidar y -> cam -x
    assert torch.allclose(d(up), torch.tensor([0.0, -1, 0], dtype=torch.float64))    # lidar z -> cam -y


def test_invert_rigid_roundtrip() -> None:
    T = make_transform(_rotation("z", 0.3) @ _rotation("x", -0.1), torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64))
    assert is_rigid_transform(T)
    assert torch.allclose(invert_rigid(T) @ T, torch.eye(4, dtype=torch.float64), atol=1e-12)


def test_invert_rigid_rejects_non_rigid() -> None:
    T = torch.eye(4, dtype=torch.float64)
    T[0, 0] = 2.0
    with pytest.raises(ValueError, match="not a rigid"):
        invert_rigid(T)


def test_transform_points_passes_extra_columns() -> None:
    pts = torch.tensor([[1.0, 2.0, 3.0, 0.7]])
    out = transform_points(make_transform(torch.eye(3), torch.tensor([1.0, 0, 0])), pts)
    assert torch.allclose(out, torch.tensor([[2.0, 2.0, 3.0, 0.7]]))


def test_kitti_compose_matches_manual() -> None:
    tr = nominal_T_rect_from_lidar()[:3, :]   # 3x4 as stored in calib files
    r0 = _rotation("y", 0.01)                 # 3x3 as stored in calib files
    T = kitti_T_rect_from_lidar(tr, r0)
    assert torch.allclose(T, to_homogeneous_4x4(r0) @ to_homogeneous_4x4(tr))


def test_limit_period_range() -> None:
    a = torch.linspace(-20, 20, 1001, dtype=torch.float64)
    w = limit_period(a)
    assert (w >= -math.pi).all() and (w < math.pi).all()
    assert torch.allclose(torch.cos(w), torch.cos(a), atol=1e-9)


def test_box_roundtrip_with_tilted_calibration() -> None:
    gen = torch.Generator().manual_seed(0)
    n = 50
    boxes = torch.cat([
        torch.rand(n, 1, generator=gen, dtype=torch.float64) * 60,          # x
        torch.rand(n, 1, generator=gen, dtype=torch.float64) * 60 - 30,     # y
        torch.rand(n, 1, generator=gen, dtype=torch.float64) * 2 - 2,       # z
        torch.rand(n, 3, generator=gen, dtype=torch.float64) * 4 + 0.5,     # l, w, h
        torch.rand(n, 1, generator=gen, dtype=torch.float64) * 6.28 - 3.14,  # yaw
    ], dim=1)
    T = nominal_T_rect_from_lidar(tilt=0.02)
    back = kitti_camera_boxes_to_lidar(lidar_boxes_to_kitti_camera(boxes, T), T)
    assert torch.allclose(back[:, :6], boxes[:, :6], atol=1e-9)
    assert torch.allclose(torch.cos(back[:, 6] - boxes[:, 6]), torch.ones(n, dtype=torch.float64), atol=1e-12)


def test_kitti_heading_convention() -> None:
    """KITTI ry = 0 faces camera +x (vehicle's right) -> LiDAR yaw = -pi/2 (pointing -y)."""
    T = nominal_T_rect_from_lidar()
    box_cam = torch.tensor([[0.0, 1.6, 20.0, 1.5, 1.6, 4.0, 0.0]], dtype=torch.float64)
    box = kitti_camera_boxes_to_lidar(box_cam, T)[0]
    assert box[6].item() == pytest.approx(-math.pi / 2)
    # bottom centre at cam y=1.6 (below camera), h=1.5 -> centre is 0.75 m higher
    assert box[2].item() == pytest.approx(-(1.6 - 0.75) - 0.08, abs=1e-9)
    assert box[0].item() == pytest.approx(20.0 + 0.27, abs=1e-9)


def test_box_corners_geometry() -> None:
    box = torch.tensor([[10.0, 5.0, -1.0, 4.0, 2.0, 1.5, math.pi / 2]])
    c = box_corners_lidar(box)[0]
    assert c.shape == (8, 3)
    assert torch.allclose(c.mean(0), box[0, :3], atol=1e-6)
    front_mid = (c[0] + c[1]) / 2   # heading +y for yaw = pi/2
    assert torch.allclose(front_mid, torch.tensor([10.0, 7.0, -1.75]), atol=1e-6)
    assert torch.allclose(torch.linalg.norm(c[0] - c[1]), torch.tensor(2.0))   # width edge
    assert torch.allclose(torch.linalg.norm(c[1] - c[2]), torch.tensor(4.0))   # length edge
    assert torch.allclose(c[4:, 2] - c[:4, 2], torch.full((4,), 1.5))          # height


def test_project_points_pinhole() -> None:
    P = torch.tensor([[700.0, 0, 600, 0], [0, 700, 180, 0], [0, 0, 1, 0]])
    pts = torch.tensor([[0.0, 0.0, 10.0], [1.0, -0.5, 10.0], [0.0, 0.0, -5.0]])
    uv, depth, valid = project_points(P, pts)
    assert torch.allclose(uv[0], torch.tensor([600.0, 180.0]))
    assert torch.allclose(uv[1], torch.tensor([670.0, 145.0]))
    assert valid.tolist() == [True, True, False]
    assert torch.allclose(depth, pts[:, 2])


def test_shape_validation() -> None:
    with pytest.raises(ValueError):
        box_corners_lidar(torch.zeros(3, 6))
    with pytest.raises(ValueError):
        project_points(torch.zeros(3, 3), torch.zeros(2, 3))
