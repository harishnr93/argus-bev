"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip tests marked ``cuda`` when no GPU is available (reported as skipped, not passed)."""
    if torch.cuda.is_available():
        return
    skip = pytest.mark.skip(reason="CUDA not available")
    for item in items:
        if "cuda" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


def pytest_report_header(config: pytest.Config) -> str:
    """Show the interpreter and flag a leaking ROS PYTHONPATH, which can shadow venv packages."""
    import os
    import sys

    leak = "ros2" in os.environ.get("PYTHONPATH", "")
    note = "  WARNING: ROS PYTHONPATH is set; run `source scripts/activate_env.sh`" if leak else ""
    return f"argus-bev: python={sys.executable} torch={torch.__version__} cuda={torch.cuda.is_available()}{note}"
