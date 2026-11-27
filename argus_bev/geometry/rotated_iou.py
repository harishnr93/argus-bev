"""Rotated BEV and 3D IoU for canonical LiDAR boxes ``(x, y, z, l, w, h, yaw)`` in pure PyTorch.

No custom CUDA kernels (no nvcc on the target machine): the intersection of two convex
quadrilaterals is computed fully vectorised and runs on CPU or GPU.

For every box pair, the intersection polygon's vertices are a subset of
  * the 4 corners of A inside B, the 4 corners of B inside A, and
  * the up-to-16 intersection points of A's and B's edges.
The valid candidates are ordered by angle around their centroid and the area follows from the
shoelace formula. Pairs with fewer than 3 vertices have zero intersection.
"""

from __future__ import annotations

import torch
from torch import Tensor

_EPS = 1e-6


def _check(boxes: Tensor) -> None:
    if boxes.ndim != 2 or boxes.shape[1] != 7:
        raise ValueError(f"boxes must be (N, 7), got {tuple(boxes.shape)}")


def bev_corners(boxes: Tensor) -> Tensor:
    """BEV corners (N, 4, 2), counter-clockwise: front-left, rear-left, rear-right, front-right."""
    x, y, l, w, yaw = boxes[:, 0], boxes[:, 1], boxes[:, 3], boxes[:, 4], boxes[:, 6]
    sx = torch.tensor([0.5, -0.5, -0.5, 0.5], dtype=boxes.dtype, device=boxes.device)
    sy = torch.tensor([0.5, 0.5, -0.5, -0.5], dtype=boxes.dtype, device=boxes.device)
    lx, ly = sx * l[:, None], sy * w[:, None]
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    return torch.stack([c * lx - s * ly + x[:, None], s * lx + c * ly + y[:, None]], dim=-1)


def _inside(points: Tensor, boxes: Tensor) -> Tensor:
    """points (N, M, K, 2) tested against boxes broadcast as (1, M, 1) -> bool (N, M, K)."""
    d = points - boxes[None, :, None, :2]
    c, s = torch.cos(boxes[:, 6])[None, :, None], torch.sin(boxes[:, 6])[None, :, None]
    lx = c * d[..., 0] + s * d[..., 1]
    ly = -s * d[..., 0] + c * d[..., 1]
    return (lx.abs() <= boxes[None, :, None, 3] / 2 + _EPS) & (ly.abs() <= boxes[None, :, None, 4] / 2 + _EPS)


def bev_intersection_area(a: Tensor, b: Tensor) -> Tensor:
    """Pairwise BEV intersection areas (N, M) between box sets ``a`` (N, 7) and ``b`` (M, 7)."""
    _check(a)
    _check(b)
    N, M = a.shape[0], b.shape[0]
    if N == 0 or M == 0:
        return a.new_zeros(N, M)
    ca, cb = bev_corners(a), bev_corners(b)                              # (N,4,2), (M,4,2)
    pa = ca[:, None].expand(N, M, 4, 2)
    pb = cb[None].expand(N, M, 4, 2)
    in_a = _inside(pa, b)                                                 # corners of a inside b
    in_b = _inside(pb.transpose(0, 1), a).transpose(0, 1)                 # corners of b inside a

    # edge intersections: p + t r  and  q + u s, t, u in [0, 1]
    p, r = ca, ca.roll(-1, dims=1) - ca                                   # (N,4,2)
    q, sv = cb, cb.roll(-1, dims=1) - cb                                  # (M,4,2)
    P, R = p[:, None, :, None], r[:, None, :, None]                       # (N,1,4,1,2)
    Q, S = q[None, :, None], sv[None, :, None]                            # (1,M,1,4,2)
    cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]   # noqa: E731
    denom = cross(R, S)                                                   # (N,M,4,4)
    qp = Q - P
    safe = torch.where(denom.abs() < 1e-12, torch.ones_like(denom), denom)
    t = cross(qp, S) / safe
    u = cross(qp, R) / safe
    ok = (denom.abs() >= 1e-12) & (t >= -_EPS) & (t <= 1 + _EPS) & (u >= -_EPS) & (u <= 1 + _EPS)
    inter = (P + t[..., None] * R).reshape(N, M, 16, 2)

    pts = torch.cat([pa, pb, inter], dim=2)                               # (N,M,24,2)
    valid = torch.cat([in_a, in_b, ok.reshape(N, M, 16)], dim=2)          # (N,M,24)
    n = valid.sum(-1)
    vf = valid.to(pts.dtype)
    centroid = (pts * vf[..., None]).sum(2) / n.clamp(min=1)[..., None].to(pts.dtype)
    rel = pts - centroid[:, :, None]
    ang = torch.atan2(rel[..., 1], rel[..., 0])
    ang = torch.where(valid, ang, torch.full_like(ang, 10.0))            # invalid points sort last
    order = ang.argsort(dim=-1)
    sorted_pts = torch.gather(rel, 2, order[..., None].expand(-1, -1, -1, 2))
    sorted_valid = torch.gather(valid, 2, order)
    first = sorted_pts[:, :, :1].expand_as(sorted_pts)
    sorted_pts = torch.where(sorted_valid[..., None], sorted_pts, first)  # pad with the first vertex
    nxt = sorted_pts.roll(-1, dims=2)
    area = 0.5 * cross(sorted_pts, nxt).sum(-1).abs()
    return torch.where(n >= 3, area, torch.zeros_like(area))


def iou_bev(a: Tensor, b: Tensor) -> Tensor:
    """Pairwise rotated BEV IoU (N, M)."""
    inter = bev_intersection_area(a, b)
    area_a = (a[:, 3] * a[:, 4])[:, None]
    area_b = (b[:, 3] * b[:, 4])[None]
    return inter / (area_a + area_b - inter).clamp(min=_EPS)


def iou_3d(a: Tensor, b: Tensor) -> Tensor:
    """Pairwise rotated 3D IoU (N, M): BEV intersection x vertical overlap over the volume union."""
    inter = bev_intersection_area(a, b)
    za0, za1 = a[:, 2] - a[:, 5] / 2, a[:, 2] + a[:, 5] / 2
    zb0, zb1 = b[:, 2] - b[:, 5] / 2, b[:, 2] + b[:, 5] / 2
    dz = (torch.minimum(za1[:, None], zb1[None]) - torch.maximum(za0[:, None], zb0[None])).clamp(min=0)
    inter3 = inter * dz
    vol_a = (a[:, 3] * a[:, 4] * a[:, 5])[:, None]
    vol_b = (b[:, 3] * b[:, 4] * b[:, 5])[None]
    return inter3 / (vol_a + vol_b - inter3).clamp(min=_EPS)
