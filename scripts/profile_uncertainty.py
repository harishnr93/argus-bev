#!/usr/bin/env python
"""Profile the Phase 9 variants (batch 1) on the worst-case (most pillars) KITTI val frame: parameters,
train step and inference (min of 40, peak VRAM), and the uncertainty branch alone (CUDA events, median of 100).

    python scripts/profile_uncertainty.py      -> results/benchmarks/phase_09_uncertainty_profile.json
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
from argus_bev.training.train_detector import build_dataset, build_model, frame_ids  # noqa: E402
from argus_bev.uncertainty.parameterization import UncertaintySpec  # noqa: E402
from argus_bev.utils.config import load_config  # noqa: E402
from argus_bev.utils.device import describe_environment  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402
from argus_bev.utils.metadata import build_run_metadata, write_json  # noqa: E402
from argus_bev.utils.profiling import profile_callable, release_cuda_memory  # noqa: E402

log = get_logger("profile_uncertainty")
VARIANTS = ("l1_baseline", "nll_xyz", "nll_full", "l1_nb", "nll_xyz_nb", "nll_full_nb")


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
    root = REPO_ROOT / "data/kitti_native/object"
    base = load_config(REPO_ROOT / "configs/uncertainty/l1_baseline.yaml")
    ids = frame_ids(root, base, "val", 60)
    ds = build_dataset(root, ids, base, False, 0)
    worst = max((ds[i] for i in range(len(ds))), key=lambda s: s["voxels"].shape[0])
    batch = to_device(collate([worst]), dev)
    rep = {"device": describe_environment(), "worst_frame": worst["frame_id"], "n_pillars": int(worst["voxels"].shape[0]),
           "batch_size": 1, "variants": {}}
    for v in VARIANTS:
        cfg = load_config(REPO_ROOT / f"configs/uncertainty/{v}.yaml")
        spec = UncertaintySpec.from_config(cfg)
        # same frame, but targets built with this variant's config (3x3 neighbourhood slots for the *_nb runs)
        batch = to_device(collate([build_dataset(root, [worst["frame_id"]], cfg, False, 0)[0]]), dev)
        m = build_model(cfg).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        res = float(m.head_grid.resolution)

        def step():
            m.train(); opt.zero_grad(set_to_none=True)
            detection_loss(m(batch), batch, 1.0, 2.0, None, spec, res)["loss"].backward(); opt.step()

        def infer():
            m.eval()
            with torch.inference_mode():
                decode_detections(m(batch), m.head_grid, spec=spec)

        r = {"parameters": sum(p.numel() for p in m.parameters()),
             "uncertainty_parameters": sum(p.numel() for n, p in m.named_parameters() if n.startswith("head.log_var")),
             "train_step": profile_callable(step, dev, 10, 40).to_dict()}
        release_cuda_memory()
        r["inference"] = profile_callable(infer, dev, 10, 40).to_dict()
        if spec.enabled:
            m.eval()
            with torch.inference_mode():
                _, x = m.bev_features(batch)
                sh = m.head.shared(x)
                r["uncertainty_branch_ms_median"] = cuda_median_ms(lambda: spec.bound(m.head.log_var(sh), 1))
                out = m(batch)
                r["decode_ms_median"] = cuda_median_ms(lambda: decode_detections(out, m.head_grid, spec=spec))
                r["decode_no_sigma_ms_median"] = cuda_median_ms(lambda: decode_detections(out, m.head_grid))
        rep["variants"][v] = r
        log.info("%-12s params %8d (+%d) | branch %s ms | train min %.1f ms peak %.0f MB | infer min %.1f ms peak %.0f MB", v,
                 r["parameters"], r["uncertainty_parameters"], f"{r.get('uncertainty_branch_ms_median', 0):.2f}",
                 r["train_step"]["latency_ms_min"], r["train_step"]["peak_allocated_mb"], r["inference"]["latency_ms_min"],
                 r["inference"]["peak_allocated_mb"])
        # the closures and cached tensors also hold the model: drop them all so the next variant starts clean
        del m, opt, step, infer, batch
        out = sh = x = None
        release_cuda_memory()
    rep["metadata"] = build_run_metadata(None, REPO_ROOT)
    write_json(rep, REPO_ROOT / "results/benchmarks/phase_09_uncertainty_profile.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
