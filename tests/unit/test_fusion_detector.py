from pathlib import Path

import numpy as np
import pytest
import torch

from argus_bev.calibration.kitti import KittiCalibration
from argus_bev.datasets.kitti_lidar import collate
from argus_bev.geometry.projection import resize_projection
from argus_bev.losses.detection import detection_loss
from argus_bev.models.fusion_detector import FusionDetector
from argus_bev.models.lidar.pillar_encoder import pillarize
from argus_bev.models.heads.center_head import build_targets
from argus_bev.utils.config import load_config
from tests.kitti_fixtures import CALIB_000000

REPO = Path(__file__).resolve().parents[2]
CAL = KittiCalibration.from_text(CALIB_000000)
SMALL = ["detection.point_range=[0.0,-10.24,-3.0,20.48,10.24,1.0]", "detection.pillar_size=0.32", "detection.max_points_per_pillar=8",
         "model.pillar_channels=8", "model.backbone.layers=[1,1,1]", "model.backbone.channels=[8,16,16]",
         "model.backbone.up_channels=[8,8,8]", "model.head_channels=8", "fusion.embed_channels=8", "fusion.out_channels=16"]


def sample(cfg, depth_value: float = 12.0, rgb_scale: float = 1.0) -> dict:
    torch.manual_seed(0)
    pts = torch.cat([torch.rand(500, 2) * torch.tensor([18.0, 18.0]) + torch.tensor([1.0, -9.0]), torch.rand(500, 1) * 2 - 2, torch.rand(500, 1)], 1)
    m = FusionDetector(cfg)
    pil = pillarize(pts, m.pillar_grid, 8, 4000)
    t = build_targets(torch.tensor([[10.0, 0.0, -0.8, 4.0, 1.7, 1.5, 0.0]]), torch.tensor([0]), m.head_grid, 1)
    hw = (192, 624)
    return {"frame_id": "x", "voxels": pil.voxels, "num_points": pil.num_points, "coords": pil.coords, "pillar_stats": pil.stats,
            "gt_boxes": torch.zeros(1, 7), "gt_labels": torch.zeros(1, dtype=torch.long), "aug_matrix": torch.eye(3, dtype=torch.float64),
            "heatmap": t.heatmap, "index": t.index, "mask": t.mask, "reg": t.reg,
            "rgb_feat": (torch.randn(128, 24, 78) * rgb_scale).half(), "depth": torch.full(hw, depth_value),
            "valid": torch.ones(hw, dtype=torch.bool), "confidence": torch.ones(hw),
            "P": resize_projection(CAL.P2, (375, 1242), hw), "T_lidar_from_rect": CAL.T_lidar_from_rect,
            "presence": torch.tensor([1.0, 1.0, 1.0])}


@pytest.mark.parametrize("variant", ["fusion/lidar_only", "fusion/lidar_rgb", "fusion/lidar_rgb_depth",
                                     "fusion/lidar_rgb_depth_fixed", "attention/attention"])
def test_variants_forward_backward(variant: str) -> None:
    cfg = load_config(REPO / f"configs/{variant}.yaml", overrides=SMALL)
    torch.manual_seed(0)
    model = FusionDetector(cfg)
    batch = collate([sample(cfg), sample(cfg, 8.0)])
    out = model(batch, return_bev=True)
    assert out["heatmap"].shape == (2, 1, 32, 32) and out["reg"].shape == (2, 8, 32, 32)   # 64 pillars of 0.32 m, head stride 2
    assert torch.isfinite(out["heatmap"]).all() and torch.isfinite(out["reg"]).all()
    assert out["bev"]["fused"].shape == (2, 16, 32, 32)
    for m in model.modalities:
        assert out["bev"]["feats"][m].shape[-2:] == (32, 32)
    L = detection_loss(out, batch)
    L["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_absent_rgb_has_no_effect_and_empty_camera_is_finite() -> None:
    cfg = load_config(REPO / "configs/fusion/lidar_rgb_depth.yaml", overrides=SMALL)
    torch.manual_seed(0)
    model = FusionDetector(cfg).eval()
    a, b = sample(cfg), sample(cfg, rgb_scale=50.0)
    for s in (a, b):
        s["presence"] = torch.tensor([1.0, 0.0, 1.0])
    with torch.no_grad():
        ya, yb = model(collate([a]))["heatmap"], model(collate([b]))["heatmap"]
    assert torch.allclose(ya, yb, atol=1e-5)                                # RGB absent: its features are ignored
    c = sample(cfg)
    c["valid"][:] = False                                                    # no valid stereo pixel at all
    with torch.no_grad():
        out = model(collate([c]), return_bev=True)
    assert torch.isfinite(out["heatmap"]).all()
    assert out["bev"]["masks"]["rgb"].sum() == 0 and out["bev"]["masks"]["depth"].sum() == 0
    d = sample(cfg)
    d["presence"] = torch.tensor([0.0, 1.0, 1.0])                            # LiDAR absent
    with torch.no_grad():
        assert torch.isfinite(model(collate([d]))["heatmap"]).all()


def test_attention_detector_falls_back_without_camera() -> None:
    cfg = load_config(REPO / "configs/attention/attention.yaml", overrides=SMALL)
    torch.manual_seed(0)
    model = FusionDetector(cfg).eval()
    a, b = sample(cfg), sample(cfg, rgb_scale=50.0)
    for s in (a, b):
        s["valid"][:] = False                                             # no valid stereo -> no camera key anywhere
    with torch.no_grad():
        ya, yb = model(collate([a]))["heatmap"], model(collate([b]))["heatmap"]
    assert torch.isfinite(ya).all() and torch.allclose(ya, yb, atol=1e-5)
