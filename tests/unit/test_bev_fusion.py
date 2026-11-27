import math

import pytest
import torch

from argus_bev.bev.feature_aggregation import aggregate_points, scatter_max, scatter_mean
from argus_bev.bev.grid import assert_same_grid, fusion_grids, points_to_cells
from argus_bev.bev.image_to_bev import (
    camera_visibility, depth_statistics_bev, features_to_bev, lift_pixels, lift_valid_pixels, pixel_subgrid, sample_feature_map,
)
from argus_bev.calibration.kitti import KittiCalibration
from argus_bev.fusion.concat_fusion import ConcatFusion
from argus_bev.fusion.fixed_weight_fusion import FixedWeightFusion
from argus_bev.geometry.bev_grid import BEVGrid
from argus_bev.geometry.projection import project_points, resize_projection
from argus_bev.geometry.transforms import transform_points
from tests.kitti_fixtures import CALIB_000000

CAL = KittiCalibration.from_text(CALIB_000000)
DET = {"point_range": [0.0, -23.04, -3.0, 46.08, 23.04, 1.0], "pillar_size": 0.16}
G = fusion_grids(DET, 2)
NET_HW = (192, 624)
P_NET = resize_projection(CAL.P2, (375, 1242), NET_HW)


def test_known_point_maps_to_expected_cell() -> None:
    p = torch.tensor([[10.05, -3.30, -1.0], [0.0, -23.04, 0.0], [46.08, 0.0, 0.0], [10.0, 0.0, 1.5]])
    flat, valid = points_to_cells(p, G.bev)
    ix, iy = math.floor(10.05 / 0.32), math.floor((-3.30 + 23.04) / 0.32)
    assert valid.tolist() == [True, True, False, False]           # x upper bound and z upper bound excluded
    assert flat[0].item() == iy * 144 + ix and flat[1].item() == 0


def test_cross_modal_grid_consistency() -> None:
    """Pillar cell (iy, ix) lies inside fusion cell (iy // 2, ix // 2); same extent; lifted pixel = same cell."""
    assert G.stride == 2 and G.bev.shape_hw == (144, 144) and G.pillar.shape_hw == (288, 288)
    pts = torch.rand(500, 3) * torch.tensor([46.0, 46.0, 3.9]) + torch.tensor([0.0, -23.0, -2.95])
    pix, pv = G.pillar.points_to_indices(pts)[:2], None
    bix, biy, _ = G.bev.points_to_indices(pts)
    assert torch.equal(pix[0] // 2, bix) and torch.equal(pix[1] // 2, biy)
    assert_same_grid(G.bev, fusion_grids(DET, 2).bev)
    with pytest.raises(ValueError):
        assert_same_grid(G.bev, G.pillar)
    # a LiDAR point and the pixel it projects to (lifted with its own depth) fall in the same cell
    lidar = torch.tensor([[12.3, 2.1, -0.7], [25.0, -4.0, -1.2]], dtype=torch.float64)
    uv, w, _ = project_points(P_NET, transform_points(CAL.T_rect_from_lidar, lidar))
    back = lift_pixels(uv, w, P_NET, CAL.T_lidar_from_rect, dtype=torch.float64)
    assert torch.allclose(back, lidar, atol=1e-6)
    assert torch.equal(points_to_cells(back.float(), G.bev)[0], points_to_cells(lidar.float(), G.bev)[0])


def test_pixel_subgrid_and_stride_aware_sampling() -> None:
    uv = pixel_subgrid((8, 16), 4)
    assert uv.tolist() == [[1.5, 1.5], [5.5, 1.5], [9.5, 1.5], [13.5, 1.5], [1.5, 5.5], [5.5, 5.5], [9.5, 5.5], [13.5, 5.5]]
    # feature value = column index of a stride-8 map over a 16 x 64 image (2 x 8 feature cells)
    feat = torch.arange(8.0).view(1, 1, 8).expand(1, 2, 8).clone()
    centres = torch.tensor([[8 * j + 3.5, 3.5] for j in range(8)])          # centres of the feature cells
    assert torch.allclose(sample_feature_map(feat, centres, (16, 64))[:, 0], torch.arange(8.0), atol=1e-5)
    between = torch.tensor([[7.5, 3.5]])                                     # halfway between cells 0 and 1
    assert sample_feature_map(feat, between, (16, 64)).item() == pytest.approx(0.5, abs=1e-5)


def test_invalid_depth_is_not_lifted_and_bev_stays_finite() -> None:
    depth = torch.full(NET_HW, 15.0)
    valid = torch.ones(NET_HW, dtype=torch.bool)
    depth[:, :300] = 0.0                       # zero depth
    depth[:, 300:400] = float("nan")           # NaN depth
    valid[:, 400:500] = False                  # invalid by mask
    pts = lift_valid_pixels(depth, valid, torch.ones(NET_HW), P_NET, CAL.T_lidar_from_rect, 2)
    assert (pts.uv[:, 0] >= 500).all() and torch.isfinite(pts.xyz).all() and len(pts.xyz) > 0
    none = lift_valid_pixels(torch.zeros(NET_HW), valid, torch.ones(NET_HW), P_NET, CAL.T_lidar_from_rect, 2)
    assert none.xyz.shape == (0, 3)
    agg = features_to_bev(none, torch.ones(8, 24, 78), NET_HW, G.bev)
    stats, mask = depth_statistics_bev(none, G.bev)
    assert agg.features.shape == (8, 144, 144) and agg.features.abs().sum() == 0 and not agg.mask.any()
    assert torch.isfinite(stats).all() and not mask.any()


def test_scatter_mean_max_and_empty_cells() -> None:
    v = torch.tensor([[1.0, 4.0], [3.0, 2.0], [5.0, 5.0]], requires_grad=True)
    idx = torch.tensor([0, 0, 2])
    mean, cnt = scatter_mean(v, idx, 4)
    mx, _ = scatter_max(v, idx, 4)
    assert mean.tolist() == [[2.0, 3.0], [0, 0], [5.0, 5.0], [0, 0]] and cnt.tolist() == [2, 0, 1, 0]
    assert mx.tolist() == [[3.0, 4.0], [0, 0], [5.0, 5.0], [0, 0]]
    (mean.sum() + mx.sum()).backward()
    assert v.grad is not None and torch.isfinite(v.grad).all()
    agg = aggregate_points(torch.tensor([[10.0, 0.0, -1.0]]), torch.tensor([[7.0]]), G.bev, "max")
    assert agg.mask.sum() == 1 and agg.features.sum() == 7.0 and agg.count.sum() == 1
    with pytest.raises(ValueError):
        aggregate_points(torch.zeros(2, 3), torch.zeros(3, 1), G.bev)


def test_dense_stereo_cannot_outweigh_lidar_in_a_cell() -> None:
    """1,000 stereo samples and 1 LiDAR point in one cell: each modality still yields one mean value."""
    cell_pt = torch.tensor([[10.0, 0.0, -1.0]])
    stereo = aggregate_points(cell_pt.repeat(1000, 1), torch.full((1000, 1), 2.0), G.bev)
    lidar = aggregate_points(cell_pt, torch.full((1, 1), 2.0), G.bev)
    assert torch.equal(stereo.features, lidar.features) and stereo.count.max() == 1000


def test_camera_visibility_and_occlusion() -> None:
    fov, occ = camera_visibility(G.bev, P_NET, CAL.T_rect_from_lidar, NET_HW)
    centers = G.bev.cell_centers()
    assert fov.any() and not fov[(centers[..., 0] < 1.0)].any()            # nothing right next to / behind the camera
    assert not fov[(centers[..., 1].abs() > centers[..., 0] * 1.2)].any()   # outside the ~81 deg horizontal FOV
    wall = torch.full(NET_HW, 20.0)                                          # a wall 20 m ahead everywhere
    fov2, occ2 = camera_visibility(G.bev, P_NET, CAL.T_rect_from_lidar, NET_HW, wall, torch.ones(NET_HW, dtype=torch.bool))
    assert occ2[fov2 & (centers[..., 0] > 25)].all() and not occ2[fov2 & (centers[..., 0] < 15)].any()


def test_fusion_modules_shapes_masks_and_absence() -> None:
    torch.manual_seed(0)
    chans = {"lidar": 12, "rgb": 8, "depth": 8}
    feats = {m: torch.randn(2, c, 16, 16) for m, c in chans.items()}
    ones = {m: torch.ones(2, 1, 16, 16) for m in chans}
    for fusion in (ConcatFusion(chans, 8, 10).eval(), FixedWeightFusion(chans, {"lidar": 0.5, "rgb": 0.25, "depth": 0.25}, 8, 10).eval()):
        y = fusion(feats, ones)
        assert y.shape == (2, 10, 16, 16) and torch.isfinite(y).all()
        absent = dict(ones, rgb=torch.zeros(2, 1, 16, 16))
        garbage = dict(feats, rgb=torch.randn(2, 8, 16, 16) * 100)
        assert torch.allclose(fusion(feats, absent), fusion(garbage, absent), atol=1e-5)   # absent modality has no effect
        none = {m: torch.zeros(2, 1, 16, 16) for m in chans}
        assert torch.isfinite(fusion(feats, none)).all()
    with pytest.raises(ValueError):
        FixedWeightFusion(chans, {"lidar": 1.0}, 8, 10)
