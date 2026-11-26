import math

import pytest
import torch

from argus_bev.calibration.kitti import KittiCalibration
from argus_bev.geometry.projection import (
    backproject_depth_map, backproject_pixels, disparity_to_depth, in_image, project_lidar_to_image,
    project_points, split_projection, stereo_baseline,
)
from argus_bev.geometry.transforms import transform_points
from tests.kitti_fixtures import CALIB_000000

D = torch.float64
CAL = KittiCalibration.from_text(CALIB_000000)


def test_projection_against_hand_computed_kitti_example() -> None:
    """Frame 000000 P2; expected values computed by hand from the P2 entries (see test docstring)."""
    uv, depth, valid = project_points(CAL.P2, torch.tensor([[1.0, -0.5, 10.0]], dtype=D))
    # u = (fx*1 + cx*10 + P2[0,3]) / (10 + P2[2,3]), v analog, w = 10 + P2[2,3]
    assert uv[0, 0].item() == pytest.approx(679.0239380899991, abs=1e-9)
    assert uv[0, 1].item() == pytest.approx(145.04734511532226, abs=1e-9)
    assert depth[0].item() == pytest.approx(10.004981016, abs=1e-12)
    assert bool(valid[0])


def test_split_projection_and_baseline_hand_computed() -> None:
    K, t2 = split_projection(CAL.P2)
    assert torch.allclose(K, CAL.P2[:, :3])
    assert t2[0].item() == pytest.approx(0.06046165505191448, abs=1e-12)    # (P2[0,3] - cx*P2[2,3]) / fx
    assert stereo_baseline(CAL.P2, CAL.P3) == pytest.approx(0.5357352420363782, abs=1e-12)


def test_stereo_disparity_matches_baseline() -> None:
    """A point at depth Z appears shifted by fx*b/Z between cameras 2 and 3 (up to the mm z-offsets)."""
    fx, b = CAL.K(2)[0, 0].item(), CAL.stereo_baseline_23
    for z in (5.0, 20.0, 60.0):
        p = torch.tensor([[1.5, 0.3, z]], dtype=D)
        d = project_points(CAL.P2, p)[0][0, 0] - project_points(CAL.P3, p)[0][0, 0]
        assert d.item() == pytest.approx(fx * b / z, rel=2e-3)


def test_backprojection_inverts_projection() -> None:
    gen = torch.Generator().manual_seed(0)
    pts = torch.rand(200, 3, generator=gen, dtype=D) * torch.tensor([20, 6, 60], dtype=D) + torch.tensor([-10, -3, 1], dtype=D)
    for P in (CAL.P2, CAL.P3):
        uv, w, _ = project_points(P, pts)
        assert torch.allclose(backproject_pixels(uv, w, P), pts, atol=1e-9)


def test_pixel_lidar_pixel_correspondence_with_real_calibration() -> None:
    """Pixel -> rect (depth w) -> LiDAR -> rect -> pixel must return the same pixel."""
    uv = torch.tensor([[0.0, 0.0], [604.0, 180.0], [1241.0, 374.0], [300.5, 250.25]], dtype=D)
    w = torch.tensor([5.0, 12.0, 30.0, 70.0], dtype=D)
    lidar = transform_points(CAL.T_lidar_from_rect, backproject_pixels(uv, w, CAL.P2))
    proj = project_lidar_to_image(lidar, CAL.T_rect_from_lidar, CAL.P2, (375, 1242))
    assert torch.allclose(proj.uv, uv, atol=1e-8) and torch.allclose(proj.depth, w, atol=1e-10)
    assert proj.in_view.all()


def test_lidar_axes_land_where_expected() -> None:
    """Forward LiDAR points project near the principal point; +y (left) moves left in the image."""
    pts = torch.tensor([[30.0, 0.0, -0.1], [30.0, 5.0, -0.1], [30.0, 0.0, 2.0]], dtype=D)
    proj = project_lidar_to_image(pts, CAL.T_rect_from_lidar, CAL.P2, (375, 1242))
    cx, cy = CAL.K(2)[0, 2].item(), CAL.K(2)[1, 2].item()
    assert abs(proj.uv[0, 0].item() - cx) < 30 and abs(proj.uv[0, 1].item() - cy) < 30
    assert proj.uv[1, 0] < proj.uv[0, 0]          # left in the world -> smaller u
    assert proj.uv[2, 1] < proj.uv[0, 1]          # up in the world -> smaller v
    assert proj.depth[0].item() == pytest.approx(30.0 - 0.33, abs=0.1)   # cameras are ~0.33 m ahead of the LiDAR


def test_points_behind_camera_are_never_visible() -> None:
    pts = torch.tensor([[-10.0, 0.0, 0.0], [-0.05, 0.0, 0.0], [10.0, 0.0, -1.0]], dtype=D)
    proj = project_lidar_to_image(pts, CAL.T_rect_from_lidar, CAL.P2, (375, 1242))
    assert proj.in_front.tolist() == [False, False, True]
    assert proj.in_view.tolist() == [False, False, True]
    assert proj.indices.tolist() == [2]


def test_empty_point_cloud() -> None:
    proj = project_lidar_to_image(torch.zeros(0, 4, dtype=D), CAL.T_rect_from_lidar, CAL.P2, (375, 1242))
    assert proj.uv.shape == (0, 2) and proj.in_view.shape == (0,) and proj.indices.numel() == 0


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        project_points(torch.zeros(3, 3), torch.zeros(2, 3))
    with pytest.raises(ValueError):
        project_lidar_to_image(torch.zeros(5, 2), CAL.T_rect_from_lidar, CAL.P2, (375, 1242))
    with pytest.raises(ValueError):
        split_projection(torch.ones(3, 4))   # not upper triangular
    with pytest.raises(ValueError):
        disparity_to_depth(torch.ones(2), fx=0.0, baseline=0.5)


def test_in_image_pixel_centre_convention() -> None:
    uv = torch.tensor([[-0.5, 0.0], [-0.51, 0.0], [1241.49, 374.49], [1241.5, 0.0]], dtype=D)
    assert in_image(uv, (375, 1242)).tolist() == [True, False, True, False]


def test_disparity_to_depth_and_invalid() -> None:
    fx, b = 700.0, 0.54
    disp = torch.tensor([70.0, 7.0, 0.0, -3.0, float("nan")], dtype=D)
    depth, valid = disparity_to_depth(disp, fx, b)
    assert valid.tolist() == [True, True, False, False, False]
    assert depth[:2].tolist() == pytest.approx([5.4, 54.0])
    assert (depth[2:] == 0).all() and torch.isfinite(depth).all()


def test_backproject_depth_map_skips_invalid() -> None:
    depth = torch.tensor([[10.0, 0.0], [float("nan"), 20.0]], dtype=D)
    pts, uv = backproject_depth_map(depth, CAL.P2)
    assert uv.tolist() == [[0.0, 0.0], [1.0, 1.0]]
    reproj, w, _ = project_points(CAL.P2, pts)
    assert torch.allclose(reproj, uv, atol=1e-9) and torch.allclose(w, torch.tensor([10.0, 20.0], dtype=D))


def test_float32_support() -> None:
    uv, depth, valid = project_points(CAL.P2.float(), torch.tensor([[1.0, -0.5, 10.0]]))
    assert uv.dtype == torch.float32 and uv[0, 0].item() == pytest.approx(679.0239, abs=1e-3)
    assert not math.isnan(depth.item()) and bool(valid[0])
