"""Phase 11: the fused camera-BEV aggregation (one scatter for all mean channels) equals the reference path."""

from pathlib import Path

import pytest
import torch

from argus_bev.datasets.kitti_lidar import collate
from argus_bev.models.fusion_detector import FusionDetector
from argus_bev.utils.config import load_config
from tests.unit.test_fusion_detector import NO_ONLINE, SMALL, sample

REPO = Path(__file__).resolve().parents[2]


def _batch(cfg):
    a = sample(cfg)
    a["depth"] = 4.0 + 20.0 * torch.rand(a["depth"].shape, generator=torch.Generator().manual_seed(3))   # varied depth: non-trivial spread cue
    a["confidence"] = torch.rand(a["depth"].shape, generator=torch.Generator().manual_seed(4))
    b = sample(cfg, 8.0)
    b["valid"][:] = False                                                   # no lifted pixel: reference fallback inside the fused path
    c = sample(cfg)
    c["presence"] = torch.tensor([1.0, 0.0, 0.0])                           # camera absent
    return collate([a, b, c])


@pytest.mark.parametrize("variant", ["fusion/lidar_rgb", "fusion/lidar_rgb_depth", "reliability/reliability_dropout"])
def test_fused_aggregation_matches_reference(variant: str) -> None:
    cfg = load_config(REPO / f"configs/{variant}.yaml", overrides=SMALL + NO_ONLINE)
    torch.manual_seed(0)
    model = FusionDetector(cfg)
    assert model.fused_aggregation                                          # default for reduce = mean
    batch = _batch(cfg)
    res, grads = {}, {}
    for fused in (False, True):
        model.zero_grad()
        model.fused_aggregation = fused
        cam = model.camera_bev(batch)
        sum(v.float().sum() for v in cam.values() if v.requires_grad).backward()
        res[fused] = {k: v.detach() for k, v in cam.items()}
        grads[fused] = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    assert res[False].keys() == res[True].keys()
    for k in res[False]:
        assert torch.allclose(res[False][k], res[True][k], rtol=1e-4, atol=1e-5), k
    assert grads[False].keys() == grads[True].keys() and grads[False]
    for n in grads[False]:
        assert torch.allclose(grads[False][n], grads[True][n], rtol=1e-4, atol=1e-5), n


def test_max_reduce_keeps_reference_path() -> None:
    cfg = load_config(REPO / "configs/fusion/lidar_rgb_depth.yaml", overrides=SMALL + NO_ONLINE + ["fusion.reduce=max"])
    assert not FusionDetector(cfg).fused_aggregation
