import math

import pytest
import torch

from argus_bev.geometry.frames import NOMINAL_R_CAM_FROM_LIDAR
from argus_bev.geometry.transforms import (
    compose, invert_rigid, is_rigid_transform, limit_period, make_transform, rotation_matrix,
    to_homogeneous_4x4, transform_points,
)

D = torch.float64


def test_rotation_is_counter_clockwise() -> None:
    assert torch.allclose(rotation_matrix("z", math.pi / 2) @ torch.tensor([1.0, 0, 0], dtype=D), torch.tensor([0.0, 1, 0], dtype=D), atol=1e-12)
    assert torch.allclose(rotation_matrix("x", math.pi / 2) @ torch.tensor([0.0, 1, 0], dtype=D), torch.tensor([0.0, 0, 1], dtype=D), atol=1e-12)
    assert torch.allclose(rotation_matrix("y", math.pi / 2) @ torch.tensor([0.0, 0, 1], dtype=D), torch.tensor([1.0, 0, 0], dtype=D), atol=1e-12)


def test_invert_rigid_roundtrip() -> None:
    T = make_transform(rotation_matrix("z", 0.3) @ rotation_matrix("x", -0.1), torch.tensor([1.0, -2.0, 0.5], dtype=D))
    assert is_rigid_transform(T)
    assert torch.allclose(invert_rigid(T) @ T, torch.eye(4, dtype=D), atol=1e-12)
    assert torch.allclose(T @ invert_rigid(T), torch.eye(4, dtype=D), atol=1e-12)


def test_invert_rigid_rejects_non_rigid() -> None:
    T = torch.eye(4, dtype=D)
    T[0, 0] = 2.0
    with pytest.raises(ValueError, match="not a rigid"):
        invert_rigid(T)
    R = torch.eye(4, dtype=D)
    R[0, 0] = -1.0   # reflection: orthonormal but det = -1
    assert not is_rigid_transform(R)


def test_compose_order_is_right_to_left() -> None:
    A = make_transform(torch.eye(3, dtype=D), torch.tensor([1.0, 0, 0], dtype=D))       # translate x
    B = make_transform(rotation_matrix("z", math.pi / 2), torch.zeros(3, dtype=D))      # rotate 90 deg
    p = torch.tensor([[1.0, 0, 0]], dtype=D)
    # compose(A, B): rotate first, then translate -> (0,1,0) + (1,0,0)
    assert torch.allclose(transform_points(compose(A, B), p), torch.tensor([[1.0, 1.0, 0.0]], dtype=D), atol=1e-12)
    assert torch.allclose(transform_points(compose(B, A), p), torch.tensor([[0.0, 2.0, 0.0]], dtype=D), atol=1e-12)


def test_roundtrip_points_through_chain() -> None:
    gen = torch.Generator().manual_seed(0)
    pts = torch.randn(100, 3, generator=gen, dtype=D) * 20
    T1 = make_transform(NOMINAL_R_CAM_FROM_LIDAR, torch.tensor([0.0, -0.08, -0.27], dtype=D))
    T2 = to_homogeneous_4x4(rotation_matrix("y", 0.01))
    chain = compose(T2, T1)
    back = transform_points(invert_rigid(chain), transform_points(chain, pts))
    assert torch.allclose(back, pts, atol=1e-10)


def test_transform_points_extra_columns_and_empty() -> None:
    T = make_transform(torch.eye(3), torch.tensor([1.0, 0, 0]))
    assert torch.allclose(transform_points(T, torch.tensor([[1.0, 2.0, 3.0, 0.7]])), torch.tensor([[2.0, 2.0, 3.0, 0.7]]))
    assert transform_points(T, torch.zeros(0, 4)).shape == (0, 4)


def test_homogeneous_lifting_and_errors() -> None:
    assert torch.equal(to_homogeneous_4x4(torch.eye(3))[3], torch.tensor([0.0, 0, 0, 1]))
    with pytest.raises(ValueError):
        to_homogeneous_4x4(torch.zeros(2, 2))
    with pytest.raises(ValueError):
        transform_points(torch.eye(3), torch.zeros(1, 3))
    with pytest.raises(ValueError):
        compose()


def test_limit_period_range() -> None:
    a = torch.linspace(-20, 20, 1001, dtype=D)
    w = limit_period(a)
    assert (w >= -math.pi).all() and (w < math.pi).all()
    assert torch.allclose(torch.cos(w), torch.cos(a), atol=1e-9)
