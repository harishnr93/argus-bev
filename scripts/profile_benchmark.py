#!/usr/bin/env python
"""Phase 10: inference latency and peak GPU memory of every model of a suite on its worst-case frame
(most pillars among the first 60 suite frames), clean input, batch 1, FP32. Run with the GPU otherwise idle.

    python scripts/profile_benchmark.py --suite configs/benchmark/suite_kitti.yaml

Latency covers the whole model forward (including the online ResNet-18 for KITTI fusion models and the thermal
CNN for STF) plus decoding and NMS; data loading / image decoding on the CPU is excluded.
-> results/benchmark/<suite>/profile.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from argus_bev.datasets.benchmark import build_benchmark_dataset  # noqa: E402
from argus_bev.datasets.kitti_lidar import collate, to_device  # noqa: E402
from argus_bev.evaluation.decode import decode_detections  # noqa: E402
from argus_bev.utils.device import describe_environment  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402
from argus_bev.utils.profiling import profile_callable, release_cuda_memory  # noqa: E402
from run_benchmark import OUT, load_model, load_suite, suite_frames  # noqa: E402

log = get_logger("profile_benchmark")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=100)
    args = ap.parse_args()
    suite = load_suite(args.suite if args.suite.is_absolute() else REPO_ROOT / args.suite)
    dev = torch.device("cuda")
    root = REPO_ROOT / suite["dataset_root"]
    rep = {"device": describe_environment(), "batch_size": 1, "precision": "fp32", "models": {}}
    worst = None
    for m in suite["models"]:
        if not (REPO_ROOT / "checkpoints" / m["run"] / "latest.pt").is_file():
            continue
        model, cfg, _, _ = load_model(m["run"], dev)
        if worst is None:
            ids = suite_frames(root, cfg, suite["split"], suite.get("frames"))[:60]
            ds = build_benchmark_dataset(root, ids, cfg, "clean", int(suite["seed"]))
            worst = max(range(len(ds)), key=lambda i: int(ds[i]["voxels"].shape[0]))
            worst = ids[worst]
            rep["worst_frame"] = worst
        s = build_benchmark_dataset(root, [worst], cfg, "clean", int(suite["seed"]))[0]
        batch = to_device(collate([s]), dev)
        d = cfg["decode"]

        def infer():
            with torch.inference_mode():
                decode_detections(model(batch), model.head_grid, d["score_threshold"], d["top_k"], d["nms_iou"], d["max_detections"])

        release_cuda_memory()
        r = profile_callable(infer, dev, 10, args.repeats).to_dict()
        # the mean is sensitive to WSL scheduling spikes: also time each iteration and report median / p90
        times = []
        for _ in range(args.repeats):
            t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t0.record()
            infer()
            t1.record()
            torch.cuda.synchronize(dev)
            times.append(t0.elapsed_time(t1))
        times = torch.tensor(times)
        r["latency_ms_median"] = float(times.median())
        r["latency_ms_p90"] = float(times.quantile(0.9))
        rep["models"][m["name"]] = {"run": m["run"], "label": m["label"], "parameters": sum(p.numel() for p in model.parameters()),
                                    "pillars": int(s["voxels"].shape[0]), "inference": r}
        log.info("%-20s %8d params | %.1f ms median / %.1f p90 / %.1f mean / %.1f min | peak %.0f MB", m["name"],
                 rep["models"][m["name"]]["parameters"], r["latency_ms_median"], r["latency_ms_p90"], r["latency_ms_mean"],
                 r["latency_ms_min"], r["peak_allocated_mb"])
        del model, batch, infer
        release_cuda_memory()
    out = OUT / suite["name"] / "profile.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
