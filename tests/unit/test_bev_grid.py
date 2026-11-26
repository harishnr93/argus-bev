import pytest
import torch

from argus_bev.geometry.bev_grid import BEVGrid
from argus_bev.utils.config import load_config


@pytest.fixture
def grid(repo_root) -> BEVGrid:
    return BEVGrid.from_config(load_config(repo_root / "configs/base.yaml")["bev"])


def test_shape(grid: BEVGrid) -> None:
    assert (grid.nx, grid.ny) == (216, 248)
    assert grid.shape_hw == (248, 216)


def test_indices_and_bounds(grid: BEVGrid) -> None:
    pts = torch.tensor([
        [0.0, -39.68, 0.0],     # first cell (inclusive lower bound)
        [0.31, -39.37, 0.0],    # still cell (0, 0)
        [0.33, -39.35, 0.0],    # cell (1, 1)
        [69.12, 0.0, 0.0],      # x upper bound is exclusive -> invalid
        [10.0, 0.0, 1.0],       # z upper bound exclusive -> invalid
        [-0.01, 0.0, 0.0],      # behind -> invalid
        [10.0, 0.0, -3.0],      # z lower bound inclusive -> valid
    ])
    ix, iy, valid = grid.points_to_indices(pts)
    assert valid.tolist() == [True, True, True, False, False, False, True]
    assert (ix[:3].tolist(), iy[:3].tolist()) == ([0, 0, 1], [0, 0, 1])


def test_cell_centers_roundtrip(grid: BEVGrid) -> None:
    centers = grid.cell_centers()
    assert centers.shape == (248, 216, 2)
    flat = torch.cat([centers.reshape(-1, 2), torch.zeros(248 * 216, 1)], dim=1)
    ix, iy, valid = grid.points_to_indices(flat)
    assert valid.all()
    expect_iy, expect_ix = torch.meshgrid(torch.arange(248), torch.arange(216), indexing="ij")
    assert torch.equal(ix, expect_ix.reshape(-1)) and torch.equal(iy, expect_iy.reshape(-1))


def test_rejects_bad_grid() -> None:
    with pytest.raises(ValueError):
        BEVGrid((0.0, 10.0), (-5.0, 5.0), (-3.0, 1.0), 0.3)


def test_rasterize_points(grid: BEVGrid) -> None:
    from argus_bev.geometry.bev_grid import rasterize_points
    pts = torch.tensor([[0.1, -39.6, -1.0], [0.2, -39.5, 0.5], [10.0, 0.0, -2.0], [80.0, 0.0, 0.0], [10.0, 0.0, 5.0]])
    count, max_z = rasterize_points(pts, grid)
    assert count.shape == (248, 216) and count.sum() == 3        # two points outside x/z ranges ignored
    assert count[0, 0] == 2 and max_z[0, 0].item() == pytest.approx(0.5)
    ix, iy, _ = grid.points_to_indices(pts[2:3])
    assert count[iy, ix] == 1 and max_z[iy, ix].item() == pytest.approx(-2.0)
    empty_count, empty_z = rasterize_points(torch.zeros(0, 3), grid)
    assert empty_count.sum() == 0 and (empty_z == grid.z_range[0]).all()
