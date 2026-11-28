"""Phase 7 degradations on real KITTI frames (skipped when the native fusion data is not present)."""

from pathlib import Path

import numpy as np
import pytest
import torch

from argus_bev.robustness.corruptions import SEVERITY
from argus_bev.utils.config import load_config

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "data/kitti_native/object"


@pytest.fixture(scope="module")
def ds():
    cfg = load_config(REPO / "configs/reliability/reliability_dropout.yaml")
    cache = REPO / cfg["fusion"]["feature_cache_dir"]
    if not (ROOT / "training/image_2").is_dir() or not (cache / "manifest.json").is_file():
        pytest.skip("native KITTI images / feature cache not present")
    from argus_bev.training.train_detector import build_dataset, frame_ids
    ids = [i for i in frame_ids(ROOT, cfg, "val", None) if (cache / f"{i}.npz").is_file()][:3]
    return build_dataset(ROOT, ids, cfg, False, 0)


def test_eval_plans_have_configured_severity(ds) -> None:
    ds.set_eval_plan(None)
    clean = ds[0]
    for sev in (1, 2, 3):
        ds.set_eval_plan({"kind": "rgb_dark", "severity": sev})
        d = ds[0]
        assert abs(d["image"].float().mean() / clean["image"].float().mean() - SEVERITY["rgb_dark"][sev]) < 0.01
        ds.set_eval_plan({"kind": "depth_invalid", "severity": sev})
        removed = 1 - ds[0]["valid"].sum() / clean["valid"].sum()
        assert abs(float(removed) - SEVERITY["depth_invalid"][sev]) < 0.01
        ds.set_eval_plan({"kind": "lidar_dropout", "severity": sev})
        kept = ds[0]["num_points"].sum() / clean["num_points"].sum()
        assert abs(float(1 - kept) - SEVERITY["lidar_dropout"][sev]) < 0.03     # pillar caps make it approximate
    ds.set_eval_plan({"drop": "camera"})
    assert ds[0]["presence"].tolist() == [1.0, 0.0, 0.0]
    ds.set_eval_plan(None)
    again = ds[0]
    for k in ("voxels", "image", "depth", "valid"):
        assert torch.equal(clean[k], again[k])                              # clean evaluation is deterministic


def test_eval_corruption_is_reproducible_and_clean_is_untouched(ds) -> None:
    ds.set_eval_plan({"kind": "depth_noise", "severity": 2})
    a, b = ds[1], ds[1]
    assert torch.equal(a["depth"], b["depth"]) and torch.equal(a["valid"], b["valid"])
    ds.set_eval_plan(None)
    c = ds[1]
    assert not torch.equal(a["depth"], c["depth"]) and a["corruption"]["kind"] == "depth_noise"
    assert c["corruption"] == {"kind": None, "severity": 0, "drop": None}


def test_training_mixes_clean_and_degraded_samples(ds) -> None:
    from argus_bev.robustness.corruptions import sample_plan
    cfg = ds.train_cfg
    plans = [sample_plan(np.random.default_rng([0, 0, i, 7]), cfg) for i in range(300)]
    assert 0.3 < np.mean([p["kind"] is None for p in plans]) < 0.5
    assert 0.1 < np.mean([p["drop"] is not None for p in plans]) < 0.3
