"""Phase 12 inference engine / CLI on real KITTI val frames with the final checkpoint (skipped if unavailable)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
CKPT = REPO / "checkpoints/p11_rd_nll_nb/latest.pt"
ROOT = REPO / "data/kitti_native/object"
pytestmark = pytest.mark.skipif(not (CKPT.is_file() and (ROOT / "training/velodyne_fov").is_dir()),
                                reason="needs checkpoints/p11_rd_nll_nb and the KITTI native copy")


@pytest.fixture(scope="module")
def engine():
    from argus_bev.inference.engine import InferenceEngine
    return InferenceEngine.from_checkpoint(CKPT)


def test_run_matches_evaluation_pipeline(engine):
    """Engine detections == model + decode on the evaluation dataset sample (scripts/evaluate_kitti.py path)."""
    from argus_bev.datasets.benchmark import build_benchmark_dataset
    from argus_bev.datasets.kitti_lidar import collate, to_device
    from argus_bev.evaluation.decode import decode_detections
    r = engine.run("000008")
    ds = build_benchmark_dataset(ROOT, ["000008"], engine.cfg, "clean", 42)
    with torch.inference_mode():
        out = engine.model(to_device(collate([ds[0]]), engine.device))
    d = engine.cfg["decode"]
    det = decode_detections(out, engine.grid, d["score_threshold"], d["top_k"], d["nms_iou"], d["max_detections"], spec=engine.spec)[0]
    torch.testing.assert_close(r.boxes, det["boxes"].float().cpu())
    torch.testing.assert_close(r.scores, det["scores"].float().cpu())
    assert r.sigma is not None and r.sigma.shape == (len(r.scores), 3) and (r.sigma > 0).all()
    assert r.reliability is not None and r.reliability["weights"].shape[0] == 3


def test_available_modalities_equal_presence_dropout(engine):
    """A platform without cameras (available=lidar) gives exactly the camera_drop result (presence 0 both ways)."""
    a = engine.run("000021", available=["lidar"])
    b = engine.run("000021", condition="camera_drop")
    assert a.used == ("lidar",) and b.used == ("lidar",)
    torch.testing.assert_close(a.boxes, b.boxes)
    torch.testing.assert_close(a.scores, b.scores)


def test_memory_frame_equals_dataset_frame(engine):
    from argus_bev.datasets.kitti import KittiFrame
    from argus_bev.inference.engine import MemoryFrame
    kf = KittiFrame("000008", ROOT)
    mf = MemoryFrame("mem_000008", np.load(ROOT / "training/velodyne_fov/000008.npy"), kf.calib, kf.image_left, kf.image_right)
    a, b = engine.run("000008"), engine.run_frame(mf)
    torch.testing.assert_close(a.boxes, b.boxes, atol=1e-4, rtol=0)
    torch.testing.assert_close(a.scores, b.scores, atol=1e-5, rtol=0)


def test_cli_infer_exports_and_sequence(tmp_path):
    from argus_bev.cli import main
    assert main(["infer", "--frames", "000008", "--drop", "depth", "--out", str(tmp_path / "a")]) == 0
    d = json.loads((tmp_path / "a/json/000008.json").read_text())
    assert d["condition"] == "depth_drop" and d["modalities_used"] == ["lidar", "rgb"]
    lines = (tmp_path / "a/kitti/000008.txt").read_text().splitlines()
    assert len(lines) == len(d["scores"]) and all(ln.startswith("Car ") and len(ln.split()) == 16 for ln in lines)
    assert main(["infer", "--frames", "000008", "--available", "rgb", "--out", str(tmp_path / "b")]) == 2
    assert main(["sequence", "--drive", "auto", "--n", "2", "--gif", "--out", str(tmp_path / "s")]) == 0
    m = json.loads((tmp_path / "s/manifest.json").read_text())
    assert len(m["sequence"]) == 2 and Path(m["gif"]).is_file()
