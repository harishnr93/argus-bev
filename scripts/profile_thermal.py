#!/usr/bin/env python
"""Profile the Phase 8 STF variants (batch 1) on the worst-case (most pillars) STF val frame:
thermal branch time (encoder + LiDAR-anchored BEV projection, CUDA events, median of 100),
full train step and inference (min of 40), peak VRAM, parameters.

    python scripts/profile_thermal.py      -> results/benchmarks/phase_08_thermal_profile.json
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from argus_bev.datasets.kitti_lidar import collate, to_device  # noqa: E402
from argus_bev.evaluation.decode import decode_detections  # noqa: E402
from argus_bev.losses.detection import detection_loss  # noqa: E402
from argus_bev.training.train_detector import build_dataset, build_model, stf_frame_ids  # noqa: E402
from argus_bev.utils.config import load_config  # noqa: E402
from argus_bev.utils.device import describe_environment  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402
from argus_bev.utils.metadata import build_run_metadata, write_json  # noqa: E402
from argus_bev.utils.profiling import profile_callable, release_cuda_memory  # noqa: E402

log = get_logger("profile_thermal")
VARIANTS = ("lidar_only", "lidar_thermal_concat", "lidar_thermal_attention", "lidar_thermal_reliability")


def cuda_median_ms(fn, n: int = 100, warm: int = 10) -> float:
    ts = []
    for i in range(n + warm):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record()
        torch.cuda.synchronize()
        if i >= warm:
            ts.append(s.elapsed_time(e))
    return float(torch.tensor(ts).median())


def main() -> int:
    dev = torch.device("cuda")
    root = REPO_ROOT / "data/seeingthroughfog_native"
    base = load_config(REPO_ROOT / "configs/stf/lidar_thermal_concat.yaml")
    ids = stf_frame_ids(root, base, "val", 40)
    ds = build_dataset(root, ids, base, False, 0)
    worst = max((ds[i] for i in range(len(ds))), key=lambda s: s["voxels"].shape[0])
    batch = to_device(collate([worst]), dev)
    rep = {"device": describe_environment(), "worst_frame": worst["frame_id"], "n_pillars": int(worst["voxels"].shape[0]),
           "batch_size": 1, "variants": {}}
    for v in VARIANTS:
        cfg = load_config(REPO_ROOT / f"configs/stf/{v}.yaml")
        m = build_model(cfg).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)

        def step():
            m.train(); opt.zero_grad(set_to_none=True)
            out = m(batch)
            (detection_loss(out, batch)["loss"] + out.get("aux_loss", 0)).backward(); opt.step()

        def infer():
            m.eval()
            with torch.inference_mode():
                decode_detections(m(batch), m.head_grid)

        r = {"parameters": sum(p.numel() for p in m.parameters()),
             "train_step": profile_callable(step, dev, 10, 40).to_dict()}
        release_cuda_memory()
        r["inference"] = profile_callable(infer, dev, 10, 40).to_dict()
        if "thermal" in m.modalities:
            r["thermal_parameters"] = sum(p.numel() for n, p in m.named_parameters() if n.startswith("thermal_"))
            m.eval()
            with torch.inference_mode():
                r["thermal_encoder_ms_median"] = cuda_median_ms(lambda: m.thermal_reduce(m.thermal_encoder(batch["thermal"].float())))
                r["thermal_branch_ms_median"] = cuda_median_ms(lambda: m.thermal_bev(batch))
        rep["variants"][v] = r
        log.info("%-26s params %8d | thermal branch %s ms | train min %.1f ms peak %.0f MB | infer min %.1f ms peak %.0f MB", v,
                 r["parameters"], f"{r.get('thermal_branch_ms_median', 0):.2f}", r["train_step"]["latency_ms_min"],
                 r["train_step"]["peak_allocated_mb"], r["inference"]["latency_ms_min"], r["inference"]["peak_allocated_mb"])
        del m, opt
        release_cuda_memory()
    rep["metadata"] = build_run_metadata(None, REPO_ROOT)
    write_json(rep, REPO_ROOT / "results/benchmarks/phase_08_thermal_profile.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
