"""Rigid transforms in homogeneous coordinates (pure PyTorch, CPU and GPU)."""

from __future__ import annotations

import math

import torch
from torch import Tensor


def limit_period(angle: Tensor, offset: float = 0.5, period: float = 2 * math.pi) -> Tensor:
    """Wrap angles into ``[-offset*period, (1-offset)*period)``; default gives [-pi, pi)."""
    return angle - torch.floor(angle / period + offset) * period


def rotation_matrix(axis: str, angle: float, dtype: torch.dtype = torch.float64) -> Tensor:
    """Right-handed (counter-clockwise) rotation by ``angle`` radians about ``x``, ``y`` or ``z``."""
    c, s = math.cos(angle), math.sin(angle)
    mats = {
        "x": [[1, 0, 0], [0, c, -s], [0, s, c]],
        "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
        "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]],
    }
    if axis not in mats:
        raise ValueError(f"axis must be x, y or z, got {axis!r}")
    return torch.tensor(mats[axis], dtype=dtype)


def make_transform(rotation: Tensor, translation: Tensor) -> Tensor:
    """Build a 4x4 homogeneous transform from a (3, 3) rotation and a (3,) translation."""
    if rotation.shape != (3, 3) or translation.numel() != 3:
        raise ValueError(f"expected (3,3) rotation and 3-vector translation, got {tuple(rotation.shape)}, "
                         f"{tuple(translation.shape)}")
    T = torch.eye(4, dtype=rotation.dtype, device=rotation.device)
    T[:3, :3] = rotation
    T[:3, 3] = translation.reshape(3).to(rotation)
    return T


def to_homogeneous_4x4(mat: Tensor) -> Tensor:
    """Pad a (3, 3) rotation or (3, 4) transform (e.g. KITTI ``R0_rect``/``Tr_velo_to_cam``) to 4x4."""
    if mat.shape == (4, 4):
        return mat.clone()
    out = torch.eye(4, dtype=mat.dtype, device=mat.device)
    if mat.shape == (3, 3):
        out[:3, :3] = mat
    elif mat.shape == (3, 4):
        out[:3, :] = mat
    else:
        raise ValueError(f"cannot lift matrix of shape {tuple(mat.shape)} to 4x4")
    return out


def is_rotation(R: Tensor, atol: float = 1e-4) -> bool:
    """True if ``R`` is 3x3 orthonormal with determinant +1."""
    if R.shape != (3, 3):
        return False
    R = R.double()
    return bool(torch.allclose(R @ R.T, torch.eye(3, dtype=torch.float64, device=R.device), atol=atol)
                and abs(torch.det(R).item() - 1.0) < atol)


def is_rigid_transform(T: Tensor, atol: float = 1e-4) -> bool:
    """True if ``T`` is 4x4 with a proper rotation block and bottom row [0, 0, 0, 1]."""
    if T.shape != (4, 4):
        return False
    bottom = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64, device=T.device)
    return is_rotation(T[:3, :3], atol) and bool(torch.allclose(T[3].double(), bottom, atol=atol))


def invert_rigid(T: Tensor, atol: float = 1e-4) -> Tensor:
    """Inverse of a rigid transform; raises if ``T`` is not rigid within ``atol``.

    For an ideal rigid transform the inverse is ``[R^T, -R^T t]``. Calibration files store
    rotations to ~7 significant digits, so ``R^T`` and ``R^-1`` differ by ~1e-7; we return the
    exact inverse ``[R^-1, -R^-1 t]`` of the matrix as given, so forward/backward chains round-trip
    to machine precision.
    """
    if not is_rigid_transform(T, atol=atol):
        raise ValueError("invert_rigid: matrix is not a rigid transform (check calibration)")
    R_inv = torch.linalg.inv(T[:3, :3])
    return make_transform(R_inv, -(R_inv @ T[:3, 3]))


def compose(*transforms: Tensor) -> Tensor:
    """``compose(A, B, C) = A @ B @ C`` (C is applied first)."""
    if not transforms:
        raise ValueError("compose needs at least one transform")
    out = transforms[0]
    for T in transforms[1:]:
        if T.shape != (4, 4):
            raise ValueError(f"all transforms must be 4x4, got {tuple(T.shape)}")
        out = out @ T.to(out)
    return out


def transform_points(T: Tensor, points: Tensor) -> Tensor:
    """Apply a 4x4 transform to (..., >=3) points; trailing columns (e.g. intensity) pass through.

    Accepts empty inputs (0 points) and preserves dtype/device of ``points``.
    """
    if T.shape != (4, 4):
        raise ValueError(f"transform must be 4x4, got {tuple(T.shape)}")
    if points.shape[-1] < 3:
        raise ValueError(f"points need >= 3 trailing values, got shape {tuple(points.shape)}")
    xyz = points[..., :3]
    T = T.to(dtype=xyz.dtype, device=xyz.device)
    out = xyz @ T[:3, :3].T + T[:3, 3]
    return torch.cat([out, points[..., 3:]], dim=-1) if points.shape[-1] > 3 else out
