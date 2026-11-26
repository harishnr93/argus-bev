"""Latency and peak-memory measurement, plus graceful CUDA out-of-memory handling."""

from __future__ import annotations

import gc
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable

import torch

# torch.OutOfMemoryError is the public name in recent releases; keep a fallback for older ones.
OutOfMemoryError: type[BaseException] = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)


@dataclass
class ProfileResult:
    """Outcome of :func:`profile_callable`. Memory fields are ``None`` on CPU."""

    device: str
    iterations: int
    latency_ms_mean: float | None
    latency_ms_min: float | None
    peak_allocated_mb: float | None
    peak_reserved_mb: float | None
    status: str  # "ok" | "oom"
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def release_cuda_memory() -> None:
    """Free cached allocator blocks (call after an OOM or between profiling runs)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def profile_callable(
    fn: Callable[[], Any], device: torch.device, warmup: int = 2, iterations: int = 5
) -> ProfileResult:
    """Time ``fn`` and record peak CUDA memory; an OOM returns ``status="oom"`` instead of raising.

    Latency on CUDA uses events around each call (synchronised), so it measures GPU time
    including kernel launch, not just Python dispatch.
    """
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    is_cuda = device.type == "cuda"
    try:
        if is_cuda:
            release_cuda_memory()
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(warmup):
            fn()
        if is_cuda:
            torch.cuda.synchronize(device)
        times: list[float] = []
        for _ in range(iterations):
            if is_cuda:
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                fn()
                end.record()
                torch.cuda.synchronize(device)
                times.append(start.elapsed_time(end))
            else:
                t0 = time.perf_counter()
                fn()
                times.append((time.perf_counter() - t0) * 1e3)
        peak_alloc = torch.cuda.max_memory_allocated(device) / 2**20 if is_cuda else None
        peak_res = torch.cuda.max_memory_reserved(device) / 2**20 if is_cuda else None
        return ProfileResult(
            device=str(device), iterations=iterations,
            latency_ms_mean=sum(times) / len(times), latency_ms_min=min(times),
            peak_allocated_mb=peak_alloc, peak_reserved_mb=peak_res, status="ok",
        )
    except OutOfMemoryError as exc:
        release_cuda_memory()
        return ProfileResult(
            device=str(device), iterations=iterations, latency_ms_mean=None, latency_ms_min=None,
            peak_allocated_mb=None, peak_reserved_mb=None, status="oom", error=str(exc).splitlines()[0],
        )
