"""Deterministic seeding for Python, NumPy and PyTorch."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = True) -> int:
    """Seed all RNGs and optionally request deterministic kernels.

    Determinism uses ``warn_only=True`` so ops without a deterministic implementation warn
    instead of crashing; bitwise reproducibility across GPUs/driver versions is not promised.
    """
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        # Required by cuBLAS for deterministic matmuls (CUDA >= 10.2).
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    return seed


def worker_init_fn(worker_id: int) -> None:
    """DataLoader worker initializer: per-worker seeds from the torch base seed, one torch thread.

    Workers inherit torch's multi-threaded default; with several workers the threads oversubscribe
    the CPU (measured on the pillar pipeline: 6.3 frames/s with 2 workers vs 32.5 with 1 thread each).
    """
    torch.set_num_threads(1)
    worker_seed = (torch.initial_seed() + worker_id) % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
