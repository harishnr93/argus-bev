#!/usr/bin/env python
"""Phase 0: report the environment and *measure* VRAM/latency of a BEV-sized probe block.

The probe is a stack of 3x3 conv layers on a (1, C, H, W) BEV tensor with forward + backward
under AMP. It is a sizing reference for the grid, NOT the ARGUS-BEV model.

    python scripts/check_env.py                      # CUDA if available
    python scripts/check_env.py --device cpu --channels 16
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from argus_bev.geometry.bev_grid import BEVGrid  # noqa: E402
from argus_bev.utils.config import load_config  # noqa: E402
from argus_bev.utils.device import select_device  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402
from argus_bev.utils.metadata import build_run_metadata, write_json  # noqa: E402
from argus_bev.utils.profiling import profile_callable, release_cuda_memory  # noqa: E402
from argus_bev.utils.seed import seed_everything  # noqa: E402

log = get_logger("check_env")


def make_probe(channels: int, depth: int = 4) -> nn.Module:
    layers: list[nn.Module] = []
    for _ in range(depth):
        layers += [nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


def run_probe(channels: int, grid: BEVGrid, device: torch.device, amp: bool, iterations: int) -> dict:
    model = make_probe(channels).to(device)
    x = torch.randn(1, channels, *grid.shape_hw, device=device)
    use_amp = amp and device.type == "cuda"

    def step() -> None:
        model.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss = model(x).float().square().mean()
        loss.backward()

    res = profile_callable(step, device, warmup=2, iterations=iterations).to_dict()
    res.update(channels=channels, amp=use_amp, input_shape=list(x.shape))
    del model, x
    release_cuda_memory()
    return res


def plot(results: list[dict], budget_mb: float, out: Path, device_name: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = [r for r in results if r["status"] == "ok"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar([str(r["channels"]) for r in ok], [r["peak_allocated_mb"] for r in ok], color="#3b6ea8")
    axes[0].axhline(budget_mb, color="#c0392b", ls="--", label=f"budget {budget_mb:.0f} MB")
    axes[0].set(xlabel="BEV channels C", ylabel="peak allocated VRAM (MB)", title="Probe peak memory")
    axes[0].legend()
    axes[1].bar([str(r["channels"]) for r in ok], [r["latency_ms_mean"] for r in ok], color="#5a9367")
    axes[1].set(xlabel="BEV channels C", ylabel="fwd+bwd latency (ms)", title="Probe latency")
    for r in results:
        if r["status"] != "ok":
            axes[0].annotate(f"C={r['channels']}: OOM", (0.02, 0.9), xycoords="axes fraction", color="#c0392b")
    fig.suptitle(f"Measured: 4x conv3x3 on 1xCx248x216 BEV, AMP fp16, batch 1 ({device_name})", fontsize=10)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs/base.yaml"))
    ap.add_argument("--device", default=None, choices=["auto", "cuda", "cpu"])
    ap.add_argument("--channels", type=int, nargs="+", default=[32, 64, 128, 256])
    ap.add_argument("--iterations", type=int, default=5)
    ap.add_argument("--output", default=str(REPO_ROOT / "results/profiling/phase_00_env.json"))
    ap.add_argument("--plot", default=str(REPO_ROOT / "results/visualizations/phase_00/vram_probe.png"))
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides, e.g. experiment.deterministic=false")
    args = ap.parse_args()

    overrides = ([f"runtime.device={args.device}"] if args.device else []) + list(args.set)
    cfg = load_config(args.config, overrides=overrides)
    seed_everything(cfg["experiment"]["seed"], cfg["experiment"]["deterministic"])
    device = select_device(cfg["runtime"]["device"])
    grid = BEVGrid.from_config(cfg["bev"])
    log.info("device=%s  BEV grid H x W = %s", device, grid.shape_hw)

    results = []
    for c in args.channels:
        r = run_probe(c, grid, device, cfg["runtime"]["amp"], args.iterations)
        log.info("C=%4d  status=%s  peak_alloc=%s MB  latency=%s ms", c, r["status"],
                 None if r["peak_allocated_mb"] is None else f"{r['peak_allocated_mb']:.1f}",
                 None if r["latency_ms_mean"] is None else f"{r['latency_ms_mean']:.2f}")
        results.append(r)

    report = {
        "device": device.type,
        "bev_shape_hw": list(grid.shape_hw),
        "vram_budget_mb": cfg["runtime"]["vram_budget_mb"],
        "probe_description": "4x (conv3x3+BN+ReLU) fwd+bwd on 1xCxHxW BEV tensor; sizing reference only",
        "probe": results,
        "metadata": build_run_metadata(cfg, REPO_ROOT),
    }
    write_json(report, args.output)
    log.info("wrote %s", args.output)
    if not args.no_plot and device.type == "cuda":
        plot(results, cfg["runtime"]["vram_budget_mb"], Path(args.plot), report["metadata"]["environment"].get("gpu_name", "cuda"))
        log.info("wrote %s", args.plot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
