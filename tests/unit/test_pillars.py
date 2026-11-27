import pytest
import torch

from argus_bev.geometry.bev_grid import BEVGrid
from argus_bev.models.lidar.bev_backbone import BEVBackbone
from argus_bev.models.lidar.pillar_encoder import PillarFeatureNet, pillarize, scatter_to_bev

GRID = BEVGrid((0.0, 4.0), (-2.0, 2.0), (-3.0, 1.0), 1.0)          # 4 x 4 pillars of 1 m


def pts(*rows):
    return torch.tensor(rows, dtype=torch.float32)


def test_pillar_indexing_and_padding() -> None:
    p = pts([0.5, -1.5, 0, 0.1], [0.6, -1.4, 0, 0.2], [3.5, 1.5, 0, 0.3], [9.0, 0.0, 0, 0.0], [1.0, 0.0, 5.0, 0.0])
    out = pillarize(p, GRID, max_points=4, max_pillars=10)
    assert out.coords.tolist() == [[0, 0], [3, 3]]                   # (iy, ix), sorted by flat index
    assert out.num_points.tolist() == [2, 1]
    assert torch.equal(out.voxels[0, :2], p[:2]) and out.voxels[0, 2:].abs().sum() == 0
    assert out.stats["points_in_range"] == 3                          # x out of range and z out of range dropped


def test_point_and_pillar_caps() -> None:
    p = torch.cat([pts(*[[0.5, -1.5, 0, i] for i in range(5)]), pts([1.5, -1.5, 0, 9], [1.5, -1.5, 0, 9], [2.5, -1.5, 0, 9])])
    out = pillarize(p, GRID, max_points=3, max_pillars=1)
    assert out.num_points.tolist() == [3] and out.coords.tolist() == [[0, 0]]   # the fullest pillar is kept
    assert out.voxels[0, :, 3].tolist() == [0, 1, 2]                            # first points in scan order (eval)
    assert out.stats["points_dropped_by_pillar_cap"] == 2 and out.stats["pillars_dropped"] == 2


def test_random_subset_is_seeded() -> None:
    p = pts(*[[0.5, -1.5, 0, i] for i in range(20)])
    a = pillarize(p, GRID, 5, 10, torch.Generator().manual_seed(0)).voxels
    b = pillarize(p, GRID, 5, 10, torch.Generator().manual_seed(0)).voxels
    c = pillarize(p, GRID, 5, 10, torch.Generator().manual_seed(1)).voxels
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_empty_cloud_and_validation() -> None:
    out = pillarize(torch.zeros(0, 4), GRID, 4, 10)
    assert out.voxels.shape == (0, 4, 4) and out.coords.shape == (0, 2)
    with pytest.raises(ValueError):
        pillarize(torch.zeros(5, 3), GRID, 4, 10)


def test_feature_net_ignores_padding() -> None:
    torch.manual_seed(0)
    net = PillarFeatureNet(GRID, 8).eval()
    p = pts([0.5, -1.5, 0, 0.1], [0.7, -1.2, 0.3, 0.2])
    a = pillarize(p, GRID, 2, 10)
    b = pillarize(p, GRID, 6, 10)                                     # same points, more zero padding
    fa = net(a.voxels, a.num_points, a.coords)
    fb = net(b.voxels, b.num_points, b.coords)
    assert torch.allclose(fa, fb, atol=1e-6) and fa.shape == (1, 8)


def test_scatter_places_features() -> None:
    f = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    coords = torch.tensor([[0, 0], [3, 2], [1, 1]])
    bi = torch.tensor([0, 0, 1])
    canvas = scatter_to_bev(f, coords, bi, 2, GRID)
    assert canvas.shape == (2, 2, 4, 4)
    assert canvas[0, :, 0, 0].tolist() == [1, 2] and canvas[0, :, 3, 2].tolist() == [3, 4]
    assert canvas[1, :, 1, 1].tolist() == [5, 6] and canvas.abs().sum() == 21


def test_backbone_output_stride() -> None:
    bb = BEVBackbone(8, layers=(1, 1, 1), strides=(2, 2, 2), channels=(8, 16, 16), up_channels=(4, 4, 4))
    y = bb(torch.zeros(1, 8, 64, 48))
    assert y.shape == (1, 12, 32, 24) and bb.stride == 2
    with pytest.raises(ValueError):
        BEVBackbone(8, layers=(1,), strides=(2, 2), channels=(8,), up_channels=(4,))
