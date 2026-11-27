#!/usr/bin/env python
"""Profile Phase 6 fusion modules and attention configurations (latency, peak VRAM, analytic cost).

  * the three trained Phase 6 variants (concat / fixed_weight / attention) as full detectors:
    train step (forward + backward + AdamW) and inference (forward + decode/NMS) on the real val
    frame with the most pillars;
  * a sweep of attention configurations (heads, layers, window, embed) as full detectors - each
    config is measured only if it fits the VRAM budget (OOM is recorded, not hidden);
  * the analytic attention cost per layer: score entries N*M*T*h for local windows vs N^2*M*h for
    (hypothetical, never run) global attention over the same BEV.

    python scripts/profile_attention.py --root data/kitti_native/object
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from argus_bev.datasets.kitti_fusion import KittiFusionDetection  # noqa: E402
from argus_bev.datasets.kitti_lidar import collate, to_device  # noqa: E402
from argus_bev.evaluation.decode import decode_detections  # noqa: E402
from argus_bev.losses.detection import detection_loss  # noqa: E402
from argus_bev.models.fusion_detector import FusionDetector  # noqa: E402
from argus_bev.training.train_detector import frame_ids  # noqa: E402
from argus_bev.utils.config import load_config  # noqa: E402
from argus_bev.utils.device import apply_vram_budget, describe_environment  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402
from argus_bev.utils.metadata import build_run_metadata, write_json  # noqa: E402
from argus_bev.utils.profiling import profile_callable, release_cuda_memory  # noqa: E402

log = get_logger("profile_attention")
SWEEP = [  # (heads, layers, window, embed); first entry = default config
    (2, 1, 4, 32), (4, 1, 4, 32), (2, 2, 4, 32), (2, 1, 8, 32), (2, 1, 2, 32),
    (2, 1, 4, 64), (4, 2, 8, 64),
]


def analytic_cost(H: int, W: int, heads: int, window: int, kv_modalities: int, embed: int) -> dict[str, float]:
    N, T, M = H * W, window * window, kv_modalities
    local = N * M * T * heads
    glob = N * N * M * heads
    return {"cells": N, "tokens_per_window": T, "score_entries_local": local, "score_entries_global": glob,
            "global_over_local": glob / local, "attention_mb_fp32_local": local * 4 / 2**20,
            "attention_mb_fp32_global": glob * 4 / 2**20,
            "matmul_flops_local": 2 * 2 * N * M * T * embed,            # QK^T and AV
            "matmul_flops_global": 2 * 2 * N * N * M * embed}


def fusion_module_timing(model: FusionDetector, batch: dict, device: torch.device, iters: int = 100) -> dict[str, float]:
    """Fusion module alone on its real inputs (captured with a hook): median / min forward and fwd+bwd ms."""
    captured: dict[str, Any] = {}
    h = model.fusion.register_forward_pre_hook(lambda mod, args: captured.setdefault("args", args))
    model.eval()
    with torch.no_grad():
        model(batch)
    h.remove()
    feats, masks = ({k: v.detach() for k, v in a.items()} for a in captured["args"])
    if device.type != "cuda":
        return {}

    def timed(fn) -> list[float]:
        ts = []
        for i in range(iters + 10):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(); fn(); e.record(); torch.cuda.synchronize(device)
            if i >= 10:
                ts.append(s.elapsed_time(e))
        return ts

    def fwd() -> None:
        with torch.inference_mode():
            model.fusion(feats, masks)

    def fwd_bwd() -> None:
        model.fusion.train()
        model.fusion(feats, masks).sum().backward()

    f = torch.tensor(timed(fwd))
    model.fusion.train()
    b = torch.tensor(timed(fwd_bwd))
    model.zero_grad(set_to_none=True)
    return {"forward_ms_median": float(f.median()), "forward_ms_min": float(f.min()),
            "fwd_bwd_ms_median": float(b.median()), "fwd_bwd_ms_min": float(b.min()), "iterations": iters}


def profile_config(cfg: dict, batch: dict, device: torch.device) -> dict[str, Any]:
    model = FusionDetector(cfg).to(device)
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

    fusion_params = sum(p.numel() for p in model.fusion.parameters())
    res: dict[str, Any] = {"parameters": sum(p.numel() for p in model.parameters()), "fusion_parameters": fusion_params}
    try:
        res["train_step"] = profile_callable(train_step, device, 10, 40).to_dict()
        release_cuda_memory()
        res["inference"] = profile_callable(infer, device, 10, 40).to_dict()
        res["fusion_module"] = fusion_module_timing(model, batch, device)
    except torch.cuda.OutOfMemoryError as e:  # recorded, never hidden
        res["oom"] = str(e).splitlines()[0]
    res["head_hw"] = list(model.head_grid.shape_hw)
    del model, opt
    release_cuda_memory()
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(REPO_ROOT / "data/kitti_native/object"))
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--vram-budget-mb", type=int, default=3200)
    ap.add_argument("--output", default=str(REPO_ROOT / "results/benchmarks/phase_06_attention_profile.json"))
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    apply_vram_budget(device, args.vram_budget_mb)
    root = Path(args.root)
    base = load_config(REPO_ROOT / "configs/attention/attention.yaml")
    cache = REPO_ROOT / base["fusion"]["feature_cache_dir"]
    cached = {p.stem for p in cache.glob("*.npz")}
    ids = [i for i in frame_ids(root, base, "val", None) if i in cached][: args.frames]
    ds = KittiFusionDetection(root, ids, base, train=False)
    worst = max((ds[i] for i in range(len(ds))), key=lambda s: s["voxels"].shape[0])
    batch = to_device(collate([worst]), device)
    log.info("worst-case frame %s with %d pillars", worst["frame_id"], worst["voxels"].shape[0])

    variants = {}
    for v in ("concat", "fixed_weight", "attention"):
        cfg = load_config(REPO_ROOT / f"configs/attention/{v}.yaml")
        variants[v] = profile_config(cfg, batch, device)
        r = variants[v]
        log.info("%-13s fusion params %6d | fusion fwd %.2f / fwd+bwd %.2f ms (median) | train min %.1f ms %.0f MB | infer min %.1f ms %.0f MB",
                 v, r["fusion_parameters"], r["fusion_module"]["forward_ms_median"], r["fusion_module"]["fwd_bwd_ms_median"],
                 r["train_step"]["latency_ms_min"], r["train_step"]["peak_reserved_mb"],
                 r["inference"]["latency_ms_min"], r["inference"]["peak_reserved_mb"])

    sweep = []
    for heads, layers, window, embed in SWEEP:
        cfg = load_config(REPO_ROOT / "configs/attention/attention.yaml", overrides=[
            f"fusion.attention.heads={heads}", f"fusion.attention.layers={layers}",
            f"fusion.attention.window={window}", f"fusion.embed_channels={embed}"])
        r = profile_config(cfg, batch, device)
        H, W = r["head_hw"]
        r.update(heads=heads, layers=layers, window=window, embed=embed,
                 analytic=analytic_cost(H, W, heads, window, 2, embed))
        sweep.append(r)
        if "oom" in r:
            log.info("h=%d L=%d w=%d E=%d: OOM (%s)", heads, layers, window, embed, r["oom"])
        else:
            log.info("h=%d L=%d w=%d E=%d: fusion %6d params | fusion fwd %.2f / fwd+bwd %.2f ms | train min %.1f ms %.0f MB | infer min %.1f ms %.0f MB | global/local %.0fx",
                     heads, layers, window, embed, r["fusion_parameters"], r["fusion_module"]["forward_ms_median"],
                     r["fusion_module"]["fwd_bwd_ms_median"], r["train_step"]["latency_ms_min"],
                     r["train_step"]["peak_reserved_mb"], r["inference"]["latency_ms_min"],
                     r["inference"]["peak_reserved_mb"], r["analytic"]["global_over_local"])
    report = {"device": describe_environment(), "frames": ids, "worst_frame": worst["frame_id"],
              "worst_pillars": int(worst["voxels"].shape[0]), "variants": variants, "attention_sweep": sweep,
              "metadata": build_run_metadata(None, REPO_ROOT)}
    write_json(report, args.output)
    log.info("wrote %s", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
