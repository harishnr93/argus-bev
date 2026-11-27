#!/usr/bin/env python
"""Measure training-step and inference memory/latency of the pillar detector on real KITTI frames.

For each range configuration: a training step (forward + backward + AdamW step) and an inference
pass (forward + decode + NMS) are timed with GPU synchronisation, on the frame with the most pillars
among ``--frames`` (worst case), after warm-up.

    python scripts/profile_detector.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from argus_bev.datasets.kitti import discover_kitti  # noqa: E402
from argus_bev.datasets.kitti_lidar import KittiLidarDetection, collate, to_device  # noqa: E402
from argus_bev.evaluation.decode import decode_detections  # noqa: E402
from argus_bev.losses.detection import detection_loss  # noqa: E402
from argus_bev.models.lidar.detector import PillarDetector  # noqa: E402
from argus_bev.utils.config import load_config  # noqa: E402
from argus_bev.utils.device import apply_vram_budget, describe_environment, select_device  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402
from argus_bev.utils.metadata import build_run_metadata, write_json  # noqa: E402
from argus_bev.utils.profiling import profile_callable, release_cuda_memory  # noqa: E402

log = get_logger("profile_detector")
RANGES = {
    "reduced_46m": [0.0, -23.04, -3.0, 46.08, 23.04, 1.0],
    "full_69m": [0.0, -39.68, -3.0, 69.12, 39.68, 1.0],
}


def profile_range(name: str, point_range: list[float], cfg_path: str, root: Path, ids: list[str], device: torch.device) -> dict[str, Any]:
    cfg = load_config(cfg_path, overrides=[f"detection.point_range={point_range}"])
    ds = KittiLidarDetection(root, ids, cfg, train=False)
    samples = [ds[i] for i in range(len(ds))]
    worst = max(samples, key=lambda s: s["voxels"].shape[0])
    batch = to_device(collate([worst]), device)
    model = PillarDetector(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    def train_step() -> None:
        model.train()
        opt.zero_grad(set_to_none=True)
        detection_loss(model(batch), batch)["loss"].backward()
        opt.step()

    def infer() -> None:
        model.eval()
        with torch.inference_mode():
            decode_detections(model(batch), model.head_grid)

    tr = profile_callable(train_step, device, warmup=3, iterations=10).to_dict()
    release_cuda_memory()
    inf = profile_callable(infer, device, warmup=3, iterations=10).to_dict()
    res = {"point_range": point_range, "pillar_grid_hw": list(model.pillar_grid.shape_hw), "head_grid_hw": list(model.head_grid.shape_hw),
           "parameters": sum(p.numel() for p in model.parameters()), "worst_frame": worst["frame_id"],
           "worst_frame_pillars": int(worst["voxels"].shape[0]), "pillar_stats": worst["pillar_stats"],
           "train_step": tr, "inference": inf}
    log.info("%-12s grid %s pillars %d | train %s ms, peak %s MB | infer %s ms, peak %s MB", name, res["pillar_grid_hw"],
             res["worst_frame_pillars"], f"{tr['latency_ms_mean']:.1f}" if tr["latency_ms_mean"] else tr["status"],
             f"{tr['peak_reserved_mb']:.0f}" if tr["peak_reserved_mb"] else "-", f"{inf['latency_ms_mean']:.1f}" if inf["latency_ms_mean"] else inf["status"],
             f"{inf['peak_reserved_mb']:.0f}" if inf["peak_reserved_mb"] else "-")
    del model, opt, batch
    release_cuda_memory()
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs/detection/pillars_car.yaml"))
    ap.add_argument("--root", default=str(REPO_ROOT / "data/kitti/object"))
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--output", default=str(REPO_ROOT / "results/benchmarks/phase_04_detector_profile.json"))
    args = ap.parse_args()
    device = select_device(args.device)
    apply_vram_budget(device, load_config(args.config)["runtime"]["vram_budget_mb"])
    root = Path(args.root)
    ids = sorted(discover_kitti(root).complete_ids(["velodyne", "calib", "label_2"]))[: args.frames]
    report = {"device": describe_environment(), "frames_considered": ids,
              "ranges": {n: profile_range(n, r, args.config, root, ids, device) for n, r in RANGES.items()},
              "metadata": build_run_metadata(None, REPO_ROOT)}
    write_json(report, args.output)
    log.info("wrote %s", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
