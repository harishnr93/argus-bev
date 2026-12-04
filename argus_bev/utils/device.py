"""Device selection with an explicit CPU fallback, and environment description."""

from __future__ import annotations

import platform
import sys
from typing import Any

import torch

from argus_bev.utils.logging import get_logger

_log = get_logger(__name__)


def select_device(preference: str = "auto") -> torch.device:
    """Resolve ``auto|cuda|cpu`` to a device.

    ``auto`` uses CUDA when available and logs a warning when falling back to CPU.
    ``cuda`` raises if no GPU is available, so a GPU experiment never silently runs on CPU.
    """
    if preference not in {"auto", "cuda", "cpu"}:
        raise ValueError(f"device preference must be auto|cuda|cpu, got {preference!r}")
    if preference == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    if preference == "cuda":
        raise RuntimeError("runtime.device=cuda requested but CUDA is not available")
    _log.warning("CUDA not available; falling back to CPU")
    return torch.device("cpu")


def describe_environment() -> dict[str, Any]:
    """Collect software/hardware facts for run metadata and the environment report."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        info.update(
            gpu_name=props.name,
            gpu_compute_capability=f"{props.major}.{props.minor}",
            gpu_total_mb=round(total / 2**20, 1),
            gpu_free_mb_at_start=round(free / 2**20, 1),
            bf16_supported=torch.cuda.is_bf16_supported(),
        )
    return info


def apply_vram_budget(device: torch.device, budget_mb: float) -> float | None:
    """Cap this process's CUDA allocations at ``budget_mb`` (no-op on CPU).

    Exceeding the cap raises a normal CUDA OOM, which callers handle, instead of starving
    the display or other processes. Returns the fraction applied, or ``None`` on CPU.
    """
    if device.type != "cuda":
        return None
    index = device.index if device.index is not None else torch.cuda.current_device()
    total = torch.cuda.get_device_properties(index).total_memory
    fraction = min(1.0, budget_mb * 2**20 / total)
    torch.cuda.set_per_process_memory_fraction(fraction, index)
    return fraction


_AMP_DECISION: dict[str, Any] = {}


def resolve_amp(setting: Any, device: torch.device, min_speedup: float = 1.2) -> tuple[bool, dict[str, Any]]:
    """Resolve ``runtime.amp`` (true | false | "auto") to a bool and a record of how it was decided.

    ``auto`` times a representative 3x3 conv block (forward + backward) in FP32 and under FP16 autocast on this
    device and enables AMP only if FP16 is at least ``min_speedup`` x faster. On the GTX 1650 Ti (no tensor cores)
    FP16 is slower, so ``auto`` resolves to FP32 there. CPU always resolves to FP32.
    """
    if isinstance(setting, str) and setting.lower() == "auto":
        if device.type != "cuda":
            return False, {"setting": "auto", "resolved": False, "reason": "cpu"}
        key = str(device)
        if key not in _AMP_DECISION:
            import time
            net = torch.nn.Sequential(*[torch.nn.Sequential(torch.nn.Conv2d(64, 64, 3, padding=1), torch.nn.BatchNorm2d(64),
                                                            torch.nn.ReLU()) for _ in range(4)]).to(device)
            x = torch.randn(1, 64, 128, 128, device=device)

            def bench(fp16: bool) -> float:
                ts = []
                for i in range(25):
                    torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                        y = net(x).float().sum()
                    y.backward()
                    torch.cuda.synchronize(device)
                    if i >= 5:
                        ts.append(time.perf_counter() - t0)
                return float(sorted(ts)[len(ts) // 2] * 1e3)

            t32, t16 = bench(False), bench(True)
            del net, x
            torch.cuda.empty_cache()
            _AMP_DECISION[key] = {"setting": "auto", "fp32_ms": t32, "fp16_ms": t16, "speedup": t32 / t16,
                                  "resolved": t32 / t16 >= min_speedup, "min_speedup": min_speedup}
            _log.info("runtime.amp=auto: conv block fp32 %.2f ms, fp16 %.2f ms -> %s", t32, t16,
                      "FP16 autocast" if _AMP_DECISION[key]["resolved"] else "FP32")
        d = _AMP_DECISION[key]
        return bool(d["resolved"]), dict(d)
    return bool(setting) and device.type == "cuda", {"setting": bool(setting), "resolved": bool(setting) and device.type == "cuda"}
