#!/usr/bin/env python
"""Profile the Phase 7 variants on the worst-case val frame: fusion-module time (CUDA events, median of 100),
full train step and inference (min of 40), peak VRAM.  python scripts/profile_reliability.py"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from profile_attention import fusion_module_timing  # noqa: E402

from argus_bev.datasets.kitti_lidar import collate, to_device  # noqa: E402
from argus_bev.evaluation.decode import decode_detections  # noqa: E402
from argus_bev.losses.detection import detection_loss  # noqa: E402
from argus_bev.training.train_detector import build_dataset, build_model, frame_ids  # noqa: E402
from argus_bev.utils.config import load_config  # noqa: E402
from argus_bev.utils.device import describe_environment  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402
from argus_bev.utils.metadata import build_run_metadata, write_json  # noqa: E402
from argus_bev.utils.profiling import profile_callable, release_cuda_memory  # noqa: E402

log = get_logger("profile_reliability")


def main() -> int:
    dev = torch.device("cuda")
    root = REPO_ROOT / "data/kitti_native/object"
    base = load_config(REPO_ROOT / "configs/reliability/reliability.yaml")
    ids = frame_ids(root, base, "val", None)[:20]
    ds = build_dataset(root, ids, base, False, 0)
    worst = max((ds[i] for i in range(len(ds))), key=lambda s: s["voxels"].shape[0])
    batch = to_device(collate([worst]), dev)
    rep = {"device": describe_environment(), "worst_frame": worst["frame_id"], "variants": {}}
    for v in ("fixed", "attention", "reliability"):
        cfg = load_config(REPO_ROOT / f"configs/reliability/{v}.yaml")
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

        r = {"fusion_parameters": sum(p.numel() for p in m.fusion.parameters()), "parameters": sum(p.numel() for p in m.parameters()),
             "train_step": profile_callable(step, dev, 10, 40).to_dict()}
        release_cuda_memory()
        r["inference"] = profile_callable(infer, dev, 10, 40).to_dict()
        r["fusion_module"] = fusion_module_timing(m, batch, dev) if v != "reliability" else None
        if v == "reliability":   # fusion module needs cues: time it through its own inputs
            maps = m.bev_maps(batch)
            feats = {k: x.detach() for k, x in maps["feats"].items() if not k.startswith("_")}
            args = (feats, {k: x.detach() for k, x in maps["masks"].items()}, {k: x.detach() for k, x in maps["cues"].items()},
                    {k: x.detach() for k, x in maps["cell_valid"].items()})
            ts = []
            m.eval()
            for i in range(110):
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                with torch.inference_mode():
                    s.record(); m.fusion(*args); e.record()
                torch.cuda.synchronize()
                if i >= 10:
                    ts.append(s.elapsed_time(e))
            r["fusion_module"] = {"forward_ms_median": float(torch.tensor(ts).median())}
        rep["variants"][v] = r
        log.info("%-12s fusion %6d params | fusion fwd %.2f ms | train min %.1f ms peak %.0f MB | infer min %.1f ms peak %.0f MB", v,
                 r["fusion_parameters"], r["fusion_module"]["forward_ms_median"], r["train_step"]["latency_ms_min"],
                 r["train_step"]["peak_allocated_mb"], r["inference"]["latency_ms_min"], r["inference"]["peak_allocated_mb"])
        del m, opt
        release_cuda_memory()
    rep["metadata"] = build_run_metadata(None, REPO_ROOT)
    write_json(rep, REPO_ROOT / "results/benchmarks/phase_07_reliability_profile.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
