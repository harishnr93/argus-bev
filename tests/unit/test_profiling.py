import pytest
import torch

from argus_bev.utils.device import select_device
from argus_bev.utils.profiling import OutOfMemoryError, profile_callable


def test_cpu_profiling_has_no_memory_fields() -> None:
    x = torch.randn(64, 64)
    res = profile_callable(lambda: x @ x, torch.device("cpu"), warmup=1, iterations=3)
    assert res.status == "ok" and res.latency_ms_mean is not None and res.peak_allocated_mb is None


def test_oom_is_reported_not_raised() -> None:
    def boom() -> None:
        raise OutOfMemoryError("CUDA out of memory. simulated")
    res = profile_callable(boom, torch.device("cpu"))
    assert res.status == "oom" and "simulated" in (res.error or "")


def test_select_device_cpu_and_validation() -> None:
    assert select_device("cpu").type == "cpu"
    with pytest.raises(ValueError):
        select_device("tpu")


@pytest.mark.cuda
def test_cuda_profiling_reports_memory() -> None:
    dev = torch.device("cuda")
    x = torch.randn(1024, 1024, device=dev)
    res = profile_callable(lambda: x @ x, dev, warmup=1, iterations=3)
    assert res.status == "ok" and res.peak_allocated_mb is not None and res.peak_allocated_mb >= 4.0


@pytest.mark.cuda
def test_vram_budget_turns_overallocation_into_oom() -> None:
    from argus_bev.utils.device import apply_vram_budget
    from argus_bev.utils.profiling import release_cuda_memory
    dev = torch.device("cuda")
    try:
        apply_vram_budget(dev, 256)
        res = profile_callable(lambda: torch.empty(512 * 2**20, dtype=torch.uint8, device=dev), dev, warmup=0, iterations=1)
        assert res.status == "oom"
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0, torch.cuda.current_device())
        release_cuda_memory()


def test_vram_budget_noop_on_cpu() -> None:
    from argus_bev.utils.device import apply_vram_budget
    assert apply_vram_budget(torch.device("cpu"), 1000) is None
