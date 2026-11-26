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
