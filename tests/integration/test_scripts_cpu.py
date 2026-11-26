"""Run the Phase 1 scripts end-to-end on CPU (no GPU or dataset required)."""

import json
import subprocess
import sys
from pathlib import Path


def _run(repo_root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, timeout=600, cwd=repo_root)


def test_check_environment(repo_root: Path, tmp_path: Path) -> None:
    out = tmp_path / "env.json"
    proc = _run(repo_root, "scripts/check_environment.py", "--output", str(out))
    assert proc.returncode == 0, proc.stderr
    rep = json.loads(out.read_text())
    assert rep["status"]["missing_packages"] == []
    assert {"os", "python", "ram_total_gb", "disk_free_gb"} <= rep["system"].keys()
    assert "cuda_available" in rep["torch"]


def test_benchmark_cpu_fallback(repo_root: Path, tmp_path: Path) -> None:
    out = tmp_path / "bench.json"
    proc = _run(repo_root, "scripts/benchmark_gpu.py", "--device", "cpu", "--quick", "--no-plot",
                "--set", "benchmark.resolutions=[1.28]", "--output", str(out))
    assert proc.returncode == 0, proc.stderr
    rep = json.loads(out.read_text())
    assert rep["summary"]["completed_without_oom"] is True
    assert rep["amp_stability"]["status"] == "skipped"
    row = rep["resolution_sweep"][0]
    assert row["train"]["status"] == "ok" and row["train"]["peak_allocated_mb"] is None
    assert rep["recommendation"]["precision"] == "fp32"
