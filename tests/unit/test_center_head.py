import math

import pytest
import torch

from argus_bev.evaluation.decode import class_aware_nms, decode_detections, rotated_nms
from argus_bev.geometry.bev_grid import BEVGrid
from argus_bev.geometry.transforms import limit_period
from argus_bev.losses.detection import detection_loss, focal_loss, gather_cells, regression_loss
from argus_bev.models.heads.center_head import CenterHead, build_targets, draw_gaussian, gaussian_radius

GRID = BEVGrid((0.0, 20.48), (-10.24, 10.24), (-3.0, 1.0), 0.32)    # 64 x 64 head cells


def car(x, y, yaw=0.3):
    return [x, y, -0.8, 4.0, 1.7, 1.5, yaw]


def test_targets_center_offset_and_regression() -> None:
    boxes = torch.tensor([car(10.1, 2.05, 0.3), car(30.0, 0.0)])         # second box outside the grid
    t = build_targets(boxes, torch.tensor([0, 0]), GRID, num_classes=1)
    assert int(t.mask.sum()) == 1
    fx, fy = 10.1 / 0.32, (2.05 + 10.24) / 0.32
    ix, iy = math.floor(fx), math.floor(fy)
    assert t.index[0].item() == iy * 64 + ix and t.heatmap[0, iy, ix].item() == 1.0
    assert t.reg[0, :2].tolist() == pytest.approx([fx - ix, fy - iy], abs=1e-5)   # float32 boxes
    assert t.reg[0, 2:6].tolist() == pytest.approx([-0.8, math.log(4.0), math.log(1.7), math.log(1.5)], abs=1e-6)
    assert t.reg[0, 6:].tolist() == pytest.approx([math.sin(0.3), math.cos(0.3)], abs=1e-6)
    assert t.heatmap.max() == 1.0 and (t.heatmap == 1).sum() == 1


def test_gaussian_properties() -> None:
    assert gaussian_radius(12.5, 5.3, 0.1) > 2
    hm = torch.zeros(10, 10)
    draw_gaussian(hm, 0, 0, 3)                                         # clipped at the border
    assert hm[0, 0] == 1.0 and hm[0, 1] < 1 and hm[0, 4] == 0
    draw_gaussian(hm, 20, 20, 2)                                       # fully outside: no-op, no error


def test_decode_inverts_targets() -> None:
    """Perfect network outputs built from the targets decode back to the GT boxes."""
    yaws = [0.3, -2.9, 3.1]
    boxes = torch.tensor([car(5.3, -4.1, yaws[0]), car(12.7, 3.3, yaws[1]), car(17.9, -8.0, yaws[2])])
    t = build_targets(boxes, torch.zeros(3, dtype=torch.long), GRID, 1)
    reg = torch.zeros(1, 8, 64, 64)
    reg.view(1, 8, -1)[0][:, t.index[t.mask]] = t.reg[t.mask].T
    logits = torch.logit(t.heatmap.clamp(1e-4, 1 - 1e-4))[None]
    det = decode_detections({"heatmap": logits, "reg": reg}, GRID, score_threshold=0.5, nms_iou=0.1)[0]
    assert det["boxes"].shape == (3, 7)
    got = det["boxes"][det["boxes"][:, 0].argsort()]
    assert torch.allclose(got[:, :6], boxes[:, :6], atol=1e-4)
    assert torch.allclose(limit_period(got[:, 6] - boxes[:, 6]), torch.zeros(3), atol=1e-5)   # angle wrapping


def test_angle_wrapping() -> None:
    a = torch.tensor([math.pi + 0.1, -math.pi - 0.1, 7.0, -7.0, math.pi])
    w = limit_period(a)
    assert ((w >= -math.pi) & (w < math.pi)).all()
    assert torch.allclose(torch.atan2(torch.sin(a), torch.cos(a)).cos(), w.cos(), atol=1e-6)


def test_focal_and_regression_losses() -> None:
    tgt = torch.zeros(1, 1, 4, 4)
    tgt[0, 0, 1, 1] = 1.0
    good = torch.where(tgt > 0, torch.tensor(9.0), torch.tensor(-9.0))
    bad = -good
    assert focal_loss(good, tgt) < 1e-3 < focal_loss(bad, tgt)
    assert torch.isfinite(focal_loss(torch.full((1, 1, 4, 4), 1e4), tgt))         # extreme logits stay finite
    assert torch.isfinite(focal_loss(torch.zeros(1, 1, 4, 4), torch.zeros(1, 1, 4, 4)))   # no positives
    reg = torch.randn(1, 8, 4, 4)
    idx = torch.tensor([[5, 0]])
    mask = torch.tensor([[True, False]])
    target = gather_cells(reg, idx).clone()
    total, per = regression_loss(reg, idx, mask, target)
    assert total.item() == 0 and per.shape == (8,)
    target[0, 1] += 100                                                            # masked slot ignored
    assert regression_loss(reg, idx, mask, target)[0].item() == 0


def test_detection_loss_finite_and_backprop() -> None:
    torch.manual_seed(0)
    head = CenterHead(16, 1, 16)
    x = torch.randn(1, 16, 64, 64)
    out = head(x)
    t = build_targets(torch.tensor([car(10.0, 0.0)]), torch.tensor([0]), GRID, 1)
    batch = {"heatmap": t.heatmap[None], "index": t.index[None], "mask": t.mask[None], "reg": t.reg[None]}
    L = detection_loss(out, batch)
    assert all(torch.isfinite(v).all() for v in L.values())
    L["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in head.parameters() if p.grad is not None)
    assert torch.sigmoid(head(x)["heatmap"]).mean().item() == pytest.approx(0.1, abs=0.05)   # prior bias


def test_nms_behaviour() -> None:
    b = torch.tensor([car(10, 0), car(10.2, 0.05), car(20, 5), car(10.1, 0)])
    s = torch.tensor([0.9, 0.95, 0.5, 0.3])
    keep = rotated_nms(b, s, 0.5)
    assert keep.tolist() == [1, 2]                                    # highest of the overlapping trio, plus the far box
    assert rotated_nms(b, s, 0.999).tolist() == [1, 0, 2, 3]          # nothing suppressed, score order
    assert rotated_nms(torch.zeros(0, 7), torch.zeros(0), 0.5).numel() == 0
    labels = torch.tensor([0, 1, 0, 1])
    k = class_aware_nms(b, s, labels, 0.5)
    assert sorted(k.tolist()) == [0, 1, 2]                            # 0 and 1 overlap but differ in class
    rotated = torch.tensor([car(10, 0, 0.0), car(10, 0, math.pi / 2)]) # cross shape: IoU = 1.7^2 / (2*6.8 - 2.89)
    assert rotated_nms(rotated, torch.tensor([0.9, 0.8]), 0.3).tolist() == [0, 1]
    assert rotated_nms(rotated, torch.tensor([0.9, 0.8]), 0.2).tolist() == [0]
