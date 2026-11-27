"""Rotated IoU against analytic cases and an independent Sutherland-Hodgman reference."""

import math

import numpy as np
import pytest
import torch

from argus_bev.geometry.rotated_iou import bev_corners, bev_intersection_area, iou_3d, iou_bev

D = torch.float64


def box(x, y, l, w, yaw, z=0.0, h=1.0):
    return [x, y, z, l, w, h, yaw]


def ref_intersection(pa: np.ndarray, pb: np.ndarray) -> float:
    """Sutherland-Hodgman clipping of convex polygon pa by convex polygon pb (both CCW)."""
    def inside(p, a, b):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-12

    def intersect(p1, p2, a, b):
        d1, d2 = p2 - p1, b - a
        den = d1[0] * d2[1] - d1[1] * d2[0]
        t = ((a[0] - p1[0]) * d2[1] - (a[1] - p1[1]) * d2[0]) / den
        return p1 + t * d1

    out = list(pa)
    for i in range(len(pb)):
        a, b = pb[i], pb[(i + 1) % len(pb)]
        inp, out = out, []
        if not inp:
            break
        s = inp[-1]
        for e in inp:
            if inside(e, a, b):
                if not inside(s, a, b):
                    out.append(intersect(s, e, a, b))
                out.append(e)
            elif inside(s, a, b):
                out.append(intersect(s, e, a, b))
            s = e
    if len(out) < 3:
        return 0.0
    P = np.array(out)
    return 0.5 * abs(np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1)))


def test_corners_counter_clockwise() -> None:
    c = bev_corners(torch.tensor([box(0, 0, 4, 2, 0.3)], dtype=D))[0].numpy()
    signed = 0.5 * (np.dot(c[:, 0], np.roll(c[:, 1], -1)) - np.dot(c[:, 1], np.roll(c[:, 0], -1)))
    assert signed == pytest.approx(8.0)


def test_analytic_cases() -> None:
    a = torch.tensor([box(0, 0, 2, 2, 0)], dtype=D)
    assert iou_bev(a, a).item() == pytest.approx(1.0)
    assert iou_bev(a, torch.tensor([box(5, 0, 2, 2, 0)], dtype=D)).item() == 0.0
    shifted = torch.tensor([box(1, 0, 2, 2, 0)], dtype=D)                 # overlap 1x2 = 2, union 6
    assert iou_bev(a, shifted).item() == pytest.approx(2 / 6)
    rot = torch.tensor([box(0, 0, 2, 2, math.pi / 4)], dtype=D)         # octagon area 8(sqrt2 - 1)
    assert bev_intersection_area(a, rot).item() == pytest.approx(8 * (math.sqrt(2) - 1), rel=1e-9)
    assert iou_bev(a, torch.tensor([box(0, 0, 2, 2, math.pi / 2)], dtype=D)).item() == pytest.approx(1.0)
    touching = torch.tensor([box(2, 0, 2, 2, 0)], dtype=D)
    assert iou_bev(a, touching).item() == pytest.approx(0.0, abs=1e-9)


def test_against_reference_random() -> None:
    rng = np.random.default_rng(0)
    n = 60
    A = np.column_stack([rng.uniform(-3, 3, n), rng.uniform(-3, 3, n), np.zeros(n), rng.uniform(0.5, 5, n),
                         rng.uniform(0.5, 3, n), np.ones(n), rng.uniform(-np.pi, np.pi, n)])
    B = np.column_stack([rng.uniform(-3, 3, n), rng.uniform(-3, 3, n), np.zeros(n), rng.uniform(0.5, 5, n),
                         rng.uniform(0.5, 3, n), np.ones(n), rng.uniform(-np.pi, np.pi, n)])
    ta, tb = torch.tensor(A), torch.tensor(B)
    got = bev_intersection_area(ta, tb).numpy()
    ca, cb = bev_corners(ta).numpy(), bev_corners(tb).numpy()
    ref = np.array([[ref_intersection(ca[i], cb[j]) for j in range(n)] for i in range(n)])
    assert np.abs(got - ref).max() < 1e-9
    assert (ref > 0).mean() > 0.2                       # the test actually exercises overlaps


def test_symmetry_and_rigid_invariance() -> None:
    g = torch.Generator().manual_seed(1)
    a = torch.cat([torch.rand(20, 2, generator=g, dtype=D) * 4, torch.zeros(20, 1, dtype=D),
                   torch.rand(20, 3, generator=g, dtype=D) * 3 + 0.5, torch.rand(20, 1, generator=g, dtype=D) * 6], 1)
    b = a.flip(0) + torch.tensor([0.3, -0.2, 0, 0, 0, 0, 0.4], dtype=D)
    iou = iou_bev(a, b)
    assert torch.allclose(iou, iou_bev(b, a).T, atol=1e-12)
    th = 0.77
    R = torch.tensor([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], dtype=D)
    move = lambda x: torch.cat([x[:, :2] @ R.T + torch.tensor([10.0, -3.0], dtype=D), x[:, 2:6], x[:, 6:] + th], 1)  # noqa: E731
    assert torch.allclose(iou, iou_bev(move(a), move(b)), atol=1e-9)
    assert ((iou >= 0) & (iou <= 1 + 1e-9)).all()


def test_iou_3d() -> None:
    a = torch.tensor([box(0, 0, 2, 2, 0, z=0.0, h=2.0)], dtype=D)
    b = torch.tensor([box(0, 0, 2, 2, 0, z=1.0, h=2.0)], dtype=D)       # half vertical overlap
    assert iou_3d(a, b).item() == pytest.approx(4 / 12)                 # inter 4, union 8 + 8 - 4
    assert iou_3d(a, torch.tensor([box(0, 0, 2, 2, 0, z=5.0, h=2.0)], dtype=D)).item() == 0.0
    assert iou_3d(a, a).item() == pytest.approx(1.0)


def test_empty_and_validation() -> None:
    assert iou_bev(torch.zeros(0, 7), torch.zeros(3, 7)).shape == (0, 3)
    with pytest.raises(ValueError):
        iou_bev(torch.zeros(2, 6), torch.zeros(2, 7))


@pytest.mark.cuda
def test_gpu_matches_cpu() -> None:
    g = torch.Generator().manual_seed(2)
    a = torch.cat([torch.rand(300, 2, generator=g) * 20, torch.zeros(300, 1), torch.rand(300, 3, generator=g) * 3 + 1,
                   torch.rand(300, 1, generator=g) * 6], 1)
    cpu = iou_bev(a, a)
    gpu = iou_bev(a.cuda(), a.cuda()).cpu()
    assert torch.allclose(cpu, gpu, atol=1e-4)
    assert torch.allclose(torch.diagonal(gpu), torch.ones(300), atol=1e-4)
