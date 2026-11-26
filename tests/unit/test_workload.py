import pytest
import torch

from argus_bev.benchmark.workload import SyntheticBEVWorkload, WorkloadSpec, make_inputs
from argus_bev.geometry.bev_grid import BEVGrid

BASE = BEVGrid((0.0, 69.12), (-39.68, 39.68), (-3.0, 1.0), 0.32)


def test_spec_grid_keeps_extent() -> None:
    g = WorkloadSpec(resolution=1.28).grid(BASE)
    assert g.shape_hw == (62, 54) and g.x_range == BASE.x_range


def test_invalid_resolution_rejected() -> None:
    with pytest.raises(ValueError):
        WorkloadSpec(resolution=0.24).grid(BASE)   # 79.36 / 0.24 is not an integer


def test_cpu_forward_backward() -> None:
    spec = WorkloadSpec(resolution=1.28, channels=16, window_size=8, num_heads=4, batch_size=2)
    model = SyntheticBEVWorkload(spec)
    lidar, camera, valid = make_inputs(spec, BASE, torch.device("cpu"), torch.Generator().manual_seed(0))
    assert lidar.shape == (2, 16, 62, 54) and valid.dtype == torch.bool
    out = model(lidar, camera, valid)
    assert out.shape == (2, spec.head_channels, 62, 54)
    out.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_camera_mask_is_forward_wedge() -> None:
    spec = WorkloadSpec(resolution=1.28, channels=8, num_heads=2)
    _, _, valid = make_inputs(spec, BASE, torch.device("cpu"))
    centers = spec.grid(BASE).cell_centers()
    expected = centers[..., 1].abs() < centers[..., 0]
    assert torch.equal(valid[0, 0], expected)
    assert 0 < valid.float().mean() < 1
