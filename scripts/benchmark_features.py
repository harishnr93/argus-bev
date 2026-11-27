#!/usr/bin/env python
"""Phase 3 benchmark: depth processing time, RGB / depth encoder latency, peak GPU memory, cache disk usage.

All numbers are measured on real KITTI frames. GPU timings synchronise before and after each call
(``profile_callable``) and exclude warm-up; CPU stereo timings exclude the first frame.

    python scripts/benchmark_features.py
    python scripts/benchmark_features.py --device cpu --frames 3     # CPU fallback
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from argus_bev.datasets.kitti import KittiFrame, discover_kitti, read_split_file  # noqa: E402
from argus_bev.depth.stereo import StereoConfig, estimate_stereo_depth  # noqa: E402
from argus_bev.features.cache import FeatureCache  # noqa: E402
from argus_bev.features.preprocess import prepare_image  # noqa: E402
from argus_bev.models.encoders.depth import DepthEncoder, encode_depth_input  # noqa: E402
from argus_bev.models.encoders.rgb import ResNet18Encoder  # noqa: E402
from argus_bev.utils.config import load_config  # noqa: E402
from argus_bev.utils.device import apply_vram_budget, describe_environment, select_device  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402
from argus_bev.utils.metadata import build_run_metadata, write_json  # noqa: E402
from argus_bev.utils.profiling import profile_callable, release_cuda_memory  # noqa: E402

log = get_logger("benchmark_features")
RESOLUTIONS = {"reduced_192x624": (192, 624), "full_384x1248": (384, 1248)}


def bench_stereo(frames: list[KittiFrame], base: StereoConfig) -> dict[str, Any]:
    variants = {"full_lr": base, "full_no_lr": replace(base, lr_check=False), "half_lr": replace(base, scale=0.5),
                "half_no_lr": replace(base, scale=0.5, lr_check=False)}
    out = {}
    for name, cfg in variants.items():
        rows = [estimate_stereo_depth(f.image_left, f.image_right, f.calib, cfg).timings_ms for f in frames]
        rows = rows[1:] if len(rows) > 1 else rows            # drop the first (cold) frame
        out[name] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        log.info("stereo %-10s total %.1f ms  (sgbm %.1f, lr %.1f)", name, out[name]["total"], out[name]["sgbm_left"], out[name]["lr_check"])
    return out


def bench_rgb(frame: KittiFrame, device: torch.device, layers: list[str]) -> dict[str, Any]:
    enc = ResNet18Encoder(layers=layers, pretrained=True).to(device)
    out = {}
    for name, hw in RESOLUTIONS.items():
        img, _ = prepare_image(frame.image_left, frame.calib.P2, hw)
        x = img[None].to(device)
        for prec in (("fp32", "amp_fp16") if device.type == "cuda" else ("fp32",)):
            def step() -> None:
                with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=prec == "amp_fp16"):
                    feats = enc(x)
                    for v in feats.values():
                        v.to("cpu")                        # include the device->host copy we do in caching
            r = profile_callable(step, device, warmup=3, iterations=20).to_dict()
            out[f"{name}/{prec}"] = r
            log.info("rgb %-16s %-8s %s ms  peak alloc %s MB", name, prec,
                     None if r["latency_ms_mean"] is None else f"{r['latency_ms_mean']:.2f}",
                     None if r["peak_allocated_mb"] is None else f"{r['peak_allocated_mb']:.1f}")
        del x
        release_cuda_memory()
    del enc
    release_cuda_memory()
    return out


def bench_depth_encoder(device: torch.device, channels: list[int]) -> dict[str, Any]:
    net = DepthEncoder(channels=channels).to(device).train()
    out = {"parameters": sum(p.numel() for p in net.parameters())}
    for name, hw in RESOLUTIONS.items():
        d = torch.rand(1, *hw, device=device) * 60 + 2
        v = torch.rand(1, *hw, device=device) > 0.3
        x = encode_depth_input(d, v, v.float())

        def fwd_bwd() -> None:
            net.zero_grad(set_to_none=True)
            net(x).mean().backward()
        out[f"{name}/train_fwd_bwd"] = profile_callable(fwd_bwd, device, warmup=3, iterations=20).to_dict()
        log.info("depth-cnn %-16s fwd+bwd %.2f ms", name, out[f"{name}/train_fwd_bwd"]["latency_ms_mean"])
        release_cuda_memory()
    return out


def cache_disk(cfg: dict) -> dict[str, Any] | None:
    d = REPO_ROOT / cfg["features"]["cache_dir"]
    if not (d / "manifest.json").is_file():
        return None
    import json
    m = json.loads((d / "manifest.json").read_text())
    c = FeatureCache(d, m["spec"])
    usage = c.disk_usage()
    per_array = {k: int(np.prod(shape)) * np.dtype(dtype).itemsize for k, (shape, dtype) in (m["layout"] or {}).items()}
    return {**usage, "bytes_per_array": per_array, "projected_gb_7481_frames": usage["mb_per_frame"] * 7481 / 1024,
            "cache_dir": str(d.relative_to(REPO_ROOT))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs/features/kitti.yaml"))
    ap.add_argument("--root", default=str(REPO_ROOT / "data/kitti/object"))
    ap.add_argument("--frames", type=int, default=11, help="frames for stereo timing (first is discarded)")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None)
    ap.add_argument("--output", default=str(REPO_ROOT / "results/benchmarks/phase_03_feature_benchmark.json"))
    ap.add_argument("--plot", default=str(REPO_ROOT / "results/visualizations/phase_03/feature_benchmark.png"))
    args = ap.parse_args()

    cfg = load_config(args.config, overrides=[f"runtime.device={args.device}"] if args.device else [])
    device = select_device(cfg["runtime"]["device"])
    apply_vram_budget(device, cfg["runtime"]["vram_budget_mb"])
    root = Path(args.root)
    have = set(discover_kitti(root).complete_ids(["image_2", "image_3", "calib"]))
    val = [i for i in read_split_file(REPO_ROOT / "configs/splits/kitti_drive_seed42_val.txt") if i in have][: args.frames]
    frames = [KittiFrame(i, root) for i in val]
    for f in frames:                                         # load files first: time compute, not disk
        _ = f.image_left, f.image_right, f.calib

    report = {"device": describe_environment(), "frames": val,
              "stereo_ms": bench_stereo(frames, StereoConfig.from_dict(cfg["stereo"])),
              "rgb_encoder": bench_rgb(frames[0], device, cfg["features"]["rgb_layers"]),
              "depth_encoder": bench_depth_encoder(device, cfg["features"]["depth_channels"]),
              "cache_disk": cache_disk(cfg),
              "metadata": build_run_metadata(cfg, REPO_ROOT)}
    write_json(report, args.output)
    log.info("wrote %s", args.output)
    plot(report, Path(args.plot))
    return 0


def plot(rep: dict[str, Any], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    st = rep["stereo_ms"]
    names = list(st)
    stages = ["sgbm_left", "lr_check", "to_depth_and_masks", "resize"]
    bottom = np.zeros(len(names))
    for s, c in zip(stages, ("#2c7fb8", "#e67e22", "#5a9367", "#999999")):
        vals = np.array([st[n].get(s, 0.0) for n in names])
        axes[0].bar(names, vals, bottom=bottom, color=c, label=s)
        bottom += vals
    axes[0].set(ylabel="ms per frame (CPU)", title="Stereo depth processing")
    axes[0].legend(fontsize=7)
    rgb = rep["rgb_encoder"]
    keys = [k for k in rgb if rgb[k]["status"] == "ok"]
    axes[1].bar([k.replace("/", "\n") for k in keys], [rgb[k]["latency_ms_mean"] for k in keys], color="#8e44ad")
    axes[1].set(ylabel="ms per image (incl. copy to CPU)", title="Frozen ResNet-18 inference latency")
    mem = [rgb[k]["peak_allocated_mb"] or 0 for k in keys]
    axes[2].bar([k.replace("/", "\n") for k in keys], mem, color="#c0392b")
    axes[2].set(ylabel="peak allocated GPU memory [MB]", title="RGB encoder peak memory (batch 1)")
    for a in axes:
        a.tick_params(axis="x", labelsize=7)
        a.grid(axis="y", alpha=0.3)
    disk = rep.get("cache_disk")
    sub = f"; cache {disk['mb_per_frame']:.2f} MB/frame -> {disk['projected_gb_7481_frames']:.1f} GB for 7481 frames" if disk else ""
    fig.suptitle(f"Measured on {rep['device'].get('gpu_name', 'CPU')}{sub}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    log.info("wrote %s", path)


if __name__ == "__main__":
    raise SystemExit(main())
