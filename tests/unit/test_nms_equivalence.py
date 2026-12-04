"""Phase 11: the pre-filtered CPU rotated NMS keeps exactly the boxes the dense reference keeps."""

import pytest
import torch

from argus_bev.evaluation.decode import _rotated_nms_dense, rotated_nms
from argus_bev.geometry.rotated_iou import bev_intersection_area, bev_intersection_area_paired


def _boxes(n: int, g: torch.Generator, spread: float) -> torch.Tensor:
    b = torch.zeros(n, 7)
    b[:, 0] = torch.rand(n, generator=g) * spread
    b[:, 1] = torch.rand(n, generator=g) * spread - spread / 2
    b[:, 2] = torch.randn(n, generator=g) * 0.3 - 0.8
    b[:, 3] = 3.9 + torch.randn(n, generator=g) * 0.3
    b[:, 4] = 1.6 + torch.randn(n, generator=g) * 0.1
    b[:, 5] = 1.5
    b[:, 6] = torch.rand(n, generator=g) * 6.283
    return b


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA"))])
@pytest.mark.parametrize("thr", [0.0, 0.1, 0.5])
def test_prefiltered_nms_matches_dense(device: str, thr: float) -> None:
    g = torch.Generator().manual_seed(7)
    for trial in range(20):
        n = [1, 5, 40, 100][trial % 4]
        b = _boxes(n, g, spread=[6.0, 20.0, 40.0][trial % 3])        # dense clusters -> many overlapping pairs
        s = torch.rand(n, generator=g)
        b, s = b.to(device), s.to(device)
        fast = rotated_nms(b, s, thr)
        ref = _rotated_nms_dense(b, s.argsort(descending=True), thr)
        assert fast.device == b.device
        assert torch.equal(fast.cpu(), ref.cpu()), (trial, n, thr)


def test_empty_and_negative_threshold() -> None:
    assert rotated_nms(torch.zeros(0, 7), torch.zeros(0), 0.1).numel() == 0
    g = torch.Generator().manual_seed(1)
    b, s = _boxes(10, g, 40.0), torch.rand(10, generator=g)
    assert rotated_nms(b, s, -1.0).numel() == 1                      # every pair has IoU >= 0 > -1: keep the best only


def test_paired_intersection_equals_dense_diagonal() -> None:
    g = torch.Generator().manual_seed(2)
    a, b = _boxes(30, g, 8.0), _boxes(30, g, 8.0)
    assert torch.allclose(bev_intersection_area_paired(a, b), torch.diagonal(bev_intersection_area(a, b)), atol=1e-5)
    with pytest.raises(ValueError):
        bev_intersection_area_paired(a, b[:5])
