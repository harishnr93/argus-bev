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
