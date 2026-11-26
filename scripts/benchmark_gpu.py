#!/usr/bin/env python
"""Measure what this GPU can train/infer for ARGUS-BEV-sized BEV workloads.

Sections (all measured, nothing estimated):
  1. device      CUDA availability, total/free VRAM, compute capability
  2. precision   small CNN fwd+bwd in FP32 / pure FP16 / AMP(FP16), cudnn.benchmark off/on
  3. stability   AMP+GradScaler vs FP32 training on a learnable synthetic task
  4. resolution  synthetic BEV workload (conv + windowed cross-attention) train/infer sweep
  5. window      window-size sweep at the base resolution
  6. batch       batch-size sweep at the base resolution
Timing synchronises the GPU before and after every measured call; memory uses
torch.cuda.reset_peak_memory_stats() / max_memory_allocated() / max_memory_reserved().

    python scripts/benchmark_gpu.py                       # full CUDA benchmark
    python scripts/benchmark_gpu.py --device cpu --quick  # CPU fallback smoke run
"""

from __future__ import annotations

import argparse
import copy
import math
import sys
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from argus_bev.benchmark.workload import SyntheticBEVWorkload, WorkloadSpec, make_inputs  # noqa: E402
from argus_bev.geometry.bev_grid import BEVGrid  # noqa: E402
from argus_bev.utils.config import load_config  # noqa: E402
from argus_bev.utils.device import apply_vram_budget, describe_environment, select_device  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402
from argus_bev.utils.metadata import build_run_metadata, write_json  # noqa: E402
from argus_bev.utils.profiling import OutOfMemoryError, profile_callable, release_cuda_memory  # noqa: E402
from argus_bev.utils.seed import seed_everything  # noqa: E402

log = get_logger("benchmark_gpu")


# --------------------------------------------------------------------------- helpers
def _mb(x: float | None) -> str:
    return "  n/a " if x is None else f"{x:7.1f}"


def _ms(x: float | None) -> str:
    return "  n/a " if x is None else f"{x:8.2f}"


def small_cnn(channels: int, depth: int = 4) -> nn.Sequential:
    layers: list[nn.Module] = []
    for _ in range(depth):
        layers += [nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


def grads_finite(model: nn.Module) -> bool:
    return all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)


# --------------------------------------------------------------------------- 2. precision
def bench_precision(cfg: dict, device: torch.device, grid: BEVGrid) -> list[dict[str, Any]]:
    b = cfg["benchmark"]
    modes = ["fp32", "fp16", "amp_fp16"] if device.type == "cuda" else ["fp32"]
    cudnn_opts = [False, True] if device.type == "cuda" else [False]
    rows = []
    for c in b["cnn_channels"]:
        for mode in modes:
            for cudnn_bench in cudnn_opts:
                torch.backends.cudnn.benchmark = cudnn_bench
                model = small_cnn(c).to(device)
                x = torch.randn(1, c, *grid.shape_hw, device=device)
                if mode == "fp16":
                    model, x = model.half(), x.half()
                use_amp = mode == "amp_fp16"

                def step() -> None:
                    model.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                        out = model(x)
                    out.float().square().mean().backward()

                row: dict[str, Any] = {"channels": c, "mode": mode, "cudnn_benchmark": cudnn_bench,
                                       "input_shape": list(x.shape)}
                try:
                    step()
                    row["supported"] = True
                    row["grads_finite"] = grads_finite(model)
                except OutOfMemoryError as exc:
                    row.update(supported=None, status="oom", error=str(exc).splitlines()[0])
                except RuntimeError as exc:  # e.g. kernel not implemented for dtype
                    row.update(supported=False, error=str(exc).splitlines()[0])
                if row.get("supported"):
                    row.update(profile_callable(step, device, b["warmup"], b["iterations"]).to_dict())
                rows.append(row)
                log.info("precision C=%3d %-8s cudnn.bench=%-5s peak_alloc=%s MB  latency=%s ms  finite=%s",
                         c, mode, cudnn_bench, _mb(row.get("peak_allocated_mb")), _ms(row.get("latency_ms_mean")),
                         row.get("grads_finite"))
                del model, x
                release_cuda_memory()
    torch.backends.cudnn.benchmark = bool(cfg["runtime"]["cudnn_benchmark"])
    return rows


# --------------------------------------------------------------------------- 3. AMP stability
def bench_stability(cfg: dict, device: torch.device, base: BEVGrid) -> dict[str, Any]:
    """Train identical copies in FP32 and AMP(FP16)+GradScaler on a learnable target.

    The target is the output of a frozen, randomly initialised *teacher* workload, so the task
    is learnable and both runs should converge similarly if AMP is numerically stable.
    """
    if device.type != "cuda":
        return {"status": "skipped", "reason": "FP16 autocast stability is only meaningful on CUDA"}
    b = cfg["benchmark"]
    spec = WorkloadSpec(resolution=0.64, channels=b["channels"], window_size=b["window_size"], num_heads=b["num_heads"])
    gen = torch.Generator().manual_seed(cfg["experiment"]["seed"])
    lidar, camera, valid = make_inputs(spec, base, device, gen)
    torch.manual_seed(cfg["experiment"]["seed"] + 1)
    teacher = SyntheticBEVWorkload(spec).to(device).eval()
    with torch.no_grad():
        target = teacher(lidar, camera, valid)
    torch.manual_seed(cfg["experiment"]["seed"] + 2)
    m32 = SyntheticBEVWorkload(spec).to(device)
    m16 = copy.deepcopy(m32)

    # forward parity at identical weights (eval mode: BN uses running stats, no batch effects)
    m32.eval(); m16.eval()
    with torch.no_grad():
        y32 = m32(lidar, camera, valid)
        with torch.autocast("cuda", dtype=torch.float16):
            y16 = m16(lidar, camera, valid).float()
    fwd_rel_err = (torch.linalg.vector_norm(y16 - y32) / torch.linalg.vector_norm(y32)).item()
    m32.train(); m16.train()

    opt32 = torch.optim.Adam(m32.parameters(), lr=b["stability_lr"])
    opt16 = torch.optim.Adam(m16.parameters(), lr=b["stability_lr"])
    scaler = torch.amp.GradScaler("cuda")
    loss32, loss16, scales, skipped = [], [], [], 0
    for _ in range(b["stability_steps"]):
        opt32.zero_grad(set_to_none=True)
        l32 = nn.functional.mse_loss(m32(lidar, camera, valid), target)
        l32.backward()
        opt32.step()
        loss32.append(l32.item())

        opt16.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            out = m16(lidar, camera, valid)
        l16 = nn.functional.mse_loss(out.float(), target)
        scale_before = scaler.get_scale()
        scaler.scale(l16).backward()
        scaler.step(opt16)
        scaler.update()
        if scaler.get_scale() < scale_before:   # GradScaler found inf/NaN grads and skipped the step
            skipped += 1
        loss16.append(l16.item())
        scales.append(scaler.get_scale())

    all_finite = all(math.isfinite(v) for v in loss16 + loss32)
    final_rel_diff = abs(loss16[-1] - loss32[-1]) / max(loss32[-1], 1e-12)
    stable = all_finite and final_rel_diff < 0.10 and fwd_rel_err < 1e-2
    result = {
        "status": "stable" if stable else "unstable",
        "criteria": "all losses finite AND |L_amp-L_fp32|/L_fp32 < 0.10 at the last step AND forward rel. error < 1e-2",
        "workload": spec.__dict__, "steps": b["stability_steps"], "lr": b["stability_lr"],
        "forward_relative_error": fwd_rel_err, "all_losses_finite": all_finite,
        "skipped_steps_overflow": skipped, "final_loss_fp32": loss32[-1], "final_loss_amp": loss16[-1],
        "initial_loss_fp32": loss32[0], "final_relative_difference": final_rel_diff,
        "loss_fp32": loss32, "loss_amp": loss16, "grad_scale": scales,
    }
    log.info("stability: %s  fwd_rel_err=%.2e  loss fp32 %.4f->%.4f  amp %.4f->%.4f  skipped=%d",
             result["status"], fwd_rel_err, loss32[0], loss32[-1], loss16[0], loss16[-1], skipped)
    del m32, m16, teacher
    release_cuda_memory()
    return result


# --------------------------------------------------------------------------- 4-6. workload sweeps
def run_workload(spec: WorkloadSpec, base: BEVGrid, device: torch.device, precision: str,
                 warmup: int, iterations: int) -> dict[str, Any]:
    """Measure one training step (fwd+bwd+Adam, GradScaler) and one inference pass.

    All tensors live in :func:`_measure_workload`'s frame, so they are freed when it returns
    (or once the OOM exception is dropped) *before* the allocator cache is emptied.
    """
    grid = spec.grid(base)
    use_amp = precision == "amp_fp16" and device.type == "cuda"
    row: dict[str, Any] = {**spec.__dict__, "precision": "amp_fp16" if use_amp else "fp32",
                           "grid_hw": list(grid.shape_hw), "cells": grid.nx * grid.ny}
    error: str | None = None
    try:
        _measure_workload(row, spec, grid, base, device, use_amp, warmup, iterations)
    except OutOfMemoryError as exc:   # setup itself can OOM at fine resolutions
        error = str(exc).splitlines()[0]
    release_cuda_memory()
    for phase in ("train", "inference"):
        row.setdefault(phase, {"status": "oom", "error": error})
    return row


def _measure_workload(row: dict[str, Any], spec: WorkloadSpec, grid: BEVGrid, base: BEVGrid,
                      device: torch.device, use_amp: bool, warmup: int, iterations: int) -> None:
    model = SyntheticBEVWorkload(spec).to(device)
    row["parameters"] = sum(p.numel() for p in model.parameters())
    lidar, camera, valid = make_inputs(spec, base, device)
    target = torch.zeros(spec.batch_size, spec.head_channels, *grid.shape_hw, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    def train_step() -> None:
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(lidar, camera, valid)
        scaler.scale(nn.functional.mse_loss(out.float(), target)).backward()
        scaler.step(opt)
        scaler.update()

    def infer_step() -> None:
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            model(lidar, camera, valid)

    model.train()
    row["train"] = profile_callable(train_step, device, warmup, iterations).to_dict()
    model.eval()
    row["inference"] = profile_callable(infer_step, device, warmup, iterations).to_dict()


def sweep(label: str, specs: list[WorkloadSpec], base: BEVGrid, device: torch.device, cfg: dict,
          precision: str) -> list[dict[str, Any]]:
    rows = []
    for spec in specs:
        r = run_workload(spec, base, device, precision, cfg["benchmark"]["warmup"], cfg["benchmark"]["iterations"])
        t, i = r["train"], r["inference"]
        log.info("%-10s %-8s res=%.2f grid=%s B=%d win=%2d | train %s peak_res=%s MB %s ms | infer %s peak_res=%s MB %s ms",
                 label, r["precision"], spec.resolution, r["grid_hw"], spec.batch_size, spec.window_size,
                 t["status"], _mb(t.get("peak_reserved_mb")), _ms(t.get("latency_ms_mean")),
                 i["status"], _mb(i.get("peak_reserved_mb")), _ms(i.get("latency_ms_mean")))
        rows.append(r)
    return rows


# --------------------------------------------------------------------------- recommendation
def preferred_precision(precision: list[dict], stability: dict, device: torch.device) -> tuple[str, str]:
    """AMP only if it is numerically stable AND not slower than FP32 at C=64 (measured)."""
    if device.type != "cuda":
        return "fp32", "CPU run: FP32"

    def lat(mode: str) -> float | None:
        vals = [p["latency_ms_mean"] for p in precision
                if p["channels"] == 64 and p["mode"] == mode and not p["cudnn_benchmark"] and p.get("status") == "ok"]
        return vals[0] if vals else None

    f32, amp = lat("fp32"), lat("amp_fp16")
    if stability.get("status") != "stable":
        return "fp32", "AMP failed the stability check"
    if f32 is None or amp is None:
        return "fp32", "FP32/AMP latency at C=64 not measured"
    if amp > f32 * 1.05:
        return "fp32", f"AMP is stable but {amp / f32:.1f}x slower than FP32 at C=64 ({amp:.1f} vs {f32:.1f} ms)"
    return "amp_fp16", f"AMP is stable and {f32 / amp:.2f}x the speed of FP32 at C=64"


def recommend(cfg: dict, precision: list[dict], res_rows: list[dict], device: torch.device,
              chosen_precision: str, precision_reason: str) -> dict[str, Any]:
    """Derive a supported training configuration from the measurements (rule stated in output)."""
    b = cfg["benchmark"]
    budget = float(cfg["runtime"]["vram_budget_mb"])
    frac, max_ms = float(b["headroom_fraction"]), float(b["max_train_step_ms"])
    rec: dict[str, Any] = {
        "precision": chosen_precision, "precision_reason": precision_reason,
        "vram_budget_mb": budget, "headroom_fraction": frac, "max_train_step_ms": max_ms,
        "rule": f"finest resolution whose synthetic-workload training step (precision={chosen_precision}) has "
                f"peak_reserved <= {frac:.0%} of the VRAM budget AND latency <= {max_ms:.0f} ms",
    }
    rows = [r for r in res_rows if r["precision"] == chosen_precision and r["train"]["status"] == "ok"]
    if device.type == "cuda":
        mem_ok = [r for r in rows if r["train"]["peak_reserved_mb"] <= frac * budget]
        if mem_ok:
            rec["finest_resolution_memory_only"] = min(r["resolution"] for r in mem_ok)
        both = [r for r in mem_ok if r["train"]["latency_ms_mean"] <= max_ms]
        if both:
            best = min(both, key=lambda r: r["resolution"])
            rec.update(bev_resolution=best["resolution"], grid_hw=best["grid_hw"],
                       train_peak_reserved_mb=best["train"]["peak_reserved_mb"],
                       train_latency_ms=best["train"]["latency_ms_mean"],
                       inference_peak_reserved_mb=best["inference"]["peak_reserved_mb"],
                       inference_latency_ms=best["inference"]["latency_ms_mean"])

        def lat(mode: str, bench: bool) -> float | None:
            vals = [p["latency_ms_mean"] for p in precision if p["channels"] == 64 and p["mode"] == mode
                    and p["cudnn_benchmark"] == bench and p.get("status") == "ok"]
            return vals[0] if vals else None

        off, on = lat(chosen_precision, False), lat(chosen_precision, True)
        rec["cudnn_benchmark_speedup_c64"] = None if not (off and on) else off / on
        rec["cudnn_benchmark"] = bool(rec["cudnn_benchmark_speedup_c64"] and rec["cudnn_benchmark_speedup_c64"] > 1.10)
    rec.update(batch_size=b["batch_size"], channels=b["channels"], window_size=b["window_size"],
               grad_accumulation_steps=cfg["training"]["grad_accumulation_steps"])
    return rec


# --------------------------------------------------------------------------- plots
def make_plots(report: dict, out_dir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    gpu = report["device"].get("gpu_name", "cpu")
    budget = report["config"]["runtime"]["vram_budget_mb"]

    # memory & latency vs resolution, per precision
    rows = report["resolution_sweep"]
    rec = report["recommendation"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    styles = {"fp32": ("-", "o"), "amp_fp16": ("--", "s")}
    for prec in sorted({r["precision"] for r in rows}):
        ls, mk = styles.get(prec, ("-", "o"))
        for phase, color in (("train", "#c0392b"), ("inference", "#2c7fb8")):
            ok = [r for r in rows if r["precision"] == prec and r[phase]["status"] == "ok"]
            res = [r["resolution"] for r in ok]
            a1.plot(res, [r[phase]["peak_reserved_mb"] for r in ok], ls, marker=mk, color=color, label=f"{phase}, {prec}")
            a2.plot(res, [r[phase]["latency_ms_mean"] for r in ok], ls, marker=mk, color=color, label=f"{phase}, {prec}")
            for r in rows:
                if r["precision"] == prec and r[phase]["status"] == "oom":
                    a1.scatter([r["resolution"]], [budget], marker="x", s=80, color=color, label=f"{phase}, {prec}: OOM")
    for r in rows:
        if r["precision"] == rec["precision"] and r["train"]["status"] == "ok":
            a1.annotate(f"{r['grid_hw'][1]}x{r['grid_hw'][0]}", (r["resolution"], r["train"]["peak_reserved_mb"]),
                        textcoords="offset points", xytext=(4, 6), fontsize=8)
    a1.axhline(budget, color="0.3", ls=":", label=f"VRAM budget {budget} MB")
    a1.axhline(budget * rec["headroom_fraction"], color="0.6", ls="-.", lw=1, label="memory threshold (rule)")
    a2.axhline(rec["max_train_step_ms"], color="0.6", ls="-.", lw=1, label="train latency threshold (rule)")
    if "bev_resolution" in rec:
        for a in (a1, a2):
            a.axvline(rec["bev_resolution"], color="#27ae60", lw=6, alpha=0.18, label=f"recommended {rec['bev_resolution']} m")
    resolutions = sorted({r["resolution"] for r in rows})
    for a in (a1, a2):
        a.set_xscale("log", base=2)
        a.set_xticks(resolutions, [f"{v:g}" for v in resolutions])
        a.minorticks_off()
        a.invert_xaxis()
        a.set_xlabel("BEV resolution [m/cell]  (finer ->)")
        a.set_yscale("log")
        a.grid(alpha=0.3)
    a1.set(ylabel="peak reserved VRAM [MB]", title="Peak memory vs BEV resolution")
    a2.set(ylabel="latency per step [ms]", title="Latency vs BEV resolution")
    a1.legend(fontsize=7, loc="upper left")
    a2.legend(fontsize=7, loc="upper left")
    b = report["config"]["benchmark"]
    fig.suptitle(f"Measured on {gpu}: synthetic BEV workload (C={b['channels']}, window={b['window_size']}, "
                 f"batch={b['batch_size']}; train = fwd+bwd+Adam, inference = fwd)", fontsize=10)
    fig.tight_layout()
    p = out_dir / "memory_vs_resolution.png"
    fig.savefig(p, dpi=120); plt.close(fig); written.append(str(p))

    # precision comparison
    prec = [r for r in report["precision"] if r.get("status") == "ok"]
    if prec:
        chans = sorted({r["channels"] for r in prec})
        combos = sorted({(r["mode"], r["cudnn_benchmark"]) for r in prec}, key=lambda m: (["fp32", "fp16", "amp_fp16"].index(m[0]), m[1]))
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4))
        width = 0.8 / len(combos)
        colors = {"fp32": "#555555", "fp16": "#e67e22", "amp_fp16": "#2c7fb8"}
        for k, (mode, bench) in enumerate(combos):
            lat = [next((r["latency_ms_mean"] for r in prec if r["channels"] == c and r["mode"] == mode and r["cudnn_benchmark"] == bench), 0) for c in chans]
            mem = [next((r["peak_allocated_mb"] for r in prec if r["channels"] == c and r["mode"] == mode and r["cudnn_benchmark"] == bench), 0) for c in chans]
            xs = [i + (k - (len(combos) - 1) / 2) * width for i in range(len(chans))]
            kw = dict(width=width, color=colors[mode], alpha=1.0 if bench else 0.55, hatch="" if bench else "//",
                      label=f"{mode}, cudnn.benchmark={'on' if bench else 'off'}")
            a1.bar(xs, lat, **kw)
            a2.bar(xs, mem, **kw)
        for a, ylabel, title in ((a1, "fwd+bwd latency [ms]", "Latency"), (a2, "peak allocated [MB]", "Memory")):
            a.set_xticks(range(len(chans)), [f"C={c}" for c in chans])
            a.set(ylabel=ylabel, title=title)
            a.grid(axis="y", alpha=0.3)
        a1.legend(fontsize=7)
        fig.suptitle(f"Measured on {gpu}: 4x conv3x3+BN+ReLU on 1xCx{prec[0]['input_shape'][2]}x{prec[0]['input_shape'][3]}, "
                     "FP32 vs pure FP16 vs AMP", fontsize=10)
        fig.tight_layout()
        p = out_dir / "precision_comparison.png"
        fig.savefig(p, dpi=120); plt.close(fig); written.append(str(p))

    # AMP stability
    st = report["amp_stability"]
    if st.get("status") in {"stable", "unstable"}:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
        a1.plot(st["loss_fp32"], label="FP32", color="#555555")
        a1.plot(st["loss_amp"], label="AMP fp16 + GradScaler", color="#2c7fb8", ls="--")
        a1.set(xlabel="step", ylabel="MSE loss", title=f"Training loss ({st['status']}; final rel. diff "
               f"{st['final_relative_difference']:.2%})", yscale="log")
        a1.legend(); a1.grid(alpha=0.3)
        a2.plot(st["grad_scale"], color="#8e44ad")
        a2.set(xlabel="step", ylabel="GradScaler scale", yscale="log",
               title=f"Loss scale (skipped overflow steps: {st['skipped_steps_overflow']})")
        a2.grid(alpha=0.3)
        fig.suptitle(f"Measured on {gpu}: AMP vs FP32 on a learnable synthetic task "
                     f"(forward rel. error {st['forward_relative_error']:.1e})", fontsize=10)
        fig.tight_layout()
        p = out_dir / "amp_stability.png"
        fig.savefig(p, dpi=120); plt.close(fig); written.append(str(p))
    return written


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs/benchmark/gpu.yaml"))
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None)
    ap.add_argument("--quick", action="store_true", help="tiny sweep for smoke tests / CPU")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    ap.add_argument("--output", default=str(REPO_ROOT / "results/benchmarks/phase_01_gpu_benchmark.json"))
    ap.add_argument("--plot-dir", default=str(REPO_ROOT / "results/visualizations/phase_01"))
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    overrides = ([f"runtime.device={args.device}"] if args.device else []) + list(args.set)
    if args.quick:
        overrides = ["benchmark.resolutions=[1.28, 0.64]", "benchmark.cnn_channels=[16]", "benchmark.window_sizes=[8]",
                     "benchmark.batch_sizes=[1]", "benchmark.warmup=1", "benchmark.iterations=2",
                     "benchmark.stability_steps=5", "benchmark.channels=16"] + overrides
    cfg = load_config(args.config, overrides=overrides)
    b = cfg["benchmark"]
    seed_everything(cfg["experiment"]["seed"], cfg["experiment"]["deterministic"])
    device = select_device(cfg["runtime"]["device"])
    fraction = apply_vram_budget(device, cfg["runtime"]["vram_budget_mb"])
    base = BEVGrid.from_config(cfg["bev"])

    dev_info = describe_environment()
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        dev_info.update(vram_total_mb=total / 2**20, vram_free_mb_before_benchmark=free / 2**20,
                        per_process_memory_fraction=fraction)
    log.info("device=%s  budget=%s MB  fraction=%s", device, cfg["runtime"]["vram_budget_mb"], fraction)

    report: dict[str, Any] = {"device": dev_info, "config": cfg}
    report["precision"] = bench_precision(cfg, device, base)
    report["amp_stability"] = bench_stability(cfg, device, base)

    def specs(**over: Any) -> Callable[[float], WorkloadSpec]:
        def make(res: float) -> WorkloadSpec:
            kw = dict(resolution=res, channels=b["channels"], batch_size=b["batch_size"],
                      window_size=b["window_size"], num_heads=b["num_heads"])
            kw.update(over)
            return WorkloadSpec(**kw)
        return make

    chosen, reason = preferred_precision(report["precision"], report["amp_stability"], device)
    log.info("preferred precision: %s (%s)", chosen, reason)
    precisions = b["sweep_precisions"] if device.type == "cuda" else ["fp32"]
    base_res = float(cfg["bev"]["resolution"])
    report["resolution_sweep"] = [row for prec in precisions
                                  for row in sweep("resolution", [specs()(r) for r in b["resolutions"]], base, device, cfg, prec)]
    report["window_sweep"] = sweep("window", [specs(window_size=w)(base_res) for w in b["window_sizes"]], base, device, cfg, chosen)
    report["batch_sweep"] = sweep("batch", [specs(batch_size=n)(base_res) for n in b["batch_sizes"]], base, device, cfg, chosen)
    report["recommendation"] = recommend(cfg, report["precision"], report["resolution_sweep"], device, chosen, reason)

    all_rows = report["resolution_sweep"] + report["window_sweep"] + report["batch_sweep"]
    ooms = [{"resolution": r["resolution"], "window": r["window_size"], "batch": r["batch_size"], "precision": r["precision"]}
            for r in all_rows if "oom" in (r["train"]["status"], r["inference"]["status"])]
    ooms += [{"precision": p["mode"], "channels": p["channels"]} for p in report["precision"] if p.get("status") == "oom"]
    report["summary"] = {"oom_cases": ooms, "completed_without_oom": not ooms}
    report["metadata"] = build_run_metadata(None, REPO_ROOT)

    write_json(report, args.output)
    log.info("wrote %s", args.output)
    if not args.no_plot:
        for p in make_plots(report, Path(args.plot_dir)):
            log.info("wrote %s", p)
    log.info("recommendation: %s", {k: v for k, v in report["recommendation"].items() if k != "rule"})
    log.info("completed_without_oom=%s", report["summary"]["completed_without_oom"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
