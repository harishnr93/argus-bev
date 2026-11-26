#!/usr/bin/env python
"""Inspect the OS, Python, NVIDIA driver, CUDA, GPU, RAM, disk and required packages.

Writes a JSON report and exits non-zero if a required package is missing (or, with
``--require-cuda``, if CUDA is unavailable). Runs on machines without a GPU.

    python scripts/check_environment.py
    python scripts/check_environment.py --require-cuda
"""

from __future__ import annotations

import argparse
import importlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

# import name -> distribution label; all are required for the project
REQUIRED_PACKAGES = {
    "torch": "torch", "torchvision": "torchvision", "numpy": "numpy", "cv2": "opencv-python-headless",
    "open3d": "open3d", "yaml": "pyyaml", "matplotlib": "matplotlib", "pytest": "pytest",
    "tqdm": "tqdm", "PIL": "pillow", "imageio": "imageio", "psutil": "psutil", "scipy": "scipy",
}


def check_packages() -> dict[str, dict[str, Any]]:
    """Import every required package and record its version or the import error."""
    out: dict[str, dict[str, Any]] = {}
    for module, dist in REQUIRED_PACKAGES.items():
        try:
            mod = importlib.import_module(module)
            out[dist] = {"ok": True, "version": str(getattr(mod, "__version__", "unknown"))}
        except Exception as exc:  # noqa: BLE001 - report any import failure, e.g. missing .so
            out[dist] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return out


def nvidia_smi() -> dict[str, Any]:
    """Driver version and max supported CUDA from ``nvidia-smi`` (None if unavailable)."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return {"available": False}
    try:
        q = subprocess.run([exe, "--query-gpu=driver_version,name,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, check=True, timeout=20).stdout.strip().splitlines()[0]
        driver, name, mem = (s.strip() for s in q.split(","))
        header = subprocess.run([exe], capture_output=True, text=True, timeout=20).stdout
        cuda = None
        if "CUDA Version:" in header:
            cuda = header.split("CUDA Version:")[1].split()[0]
        return {"available": True, "driver_version": driver, "gpu_name": name,
                "memory_total_mb": float(mem), "driver_max_cuda": cuda}
    except (OSError, subprocess.SubprocessError, IndexError, ValueError) as exc:
        return {"available": False, "error": str(exc)}


def system_info() -> dict[str, Any]:
    import psutil

    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(REPO_ROOT)
    release = platform.release()
    os_name = platform.platform()
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            if line.startswith("PRETTY_NAME="):
                os_name = line.split("=", 1)[1].strip('"')
    except OSError:
        pass
    return {
        "os": os_name,
        "kernel": release,
        "wsl": "microsoft" in release.lower(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "in_virtualenv": sys.prefix != sys.base_prefix,
        "pythonpath_contains_ros": "ros" in os.environ.get("PYTHONPATH", "").lower(),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(vm.total / 2**30, 2),
        "ram_available_gb": round(vm.available / 2**30, 2),
        "disk_path": str(REPO_ROOT),
        "disk_total_gb": round(disk.total / 2**30, 1),
        "disk_free_gb": round(disk.free / 2**30, 1),
    }


def torch_info() -> dict[str, Any]:
    import torch

    info: dict[str, Any] = {
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        info.update(
            gpu_name=props.name,
            compute_capability=f"{props.major}.{props.minor}",
            multiprocessors=props.multi_processor_count,
            vram_total_mb=round(total / 2**20, 1),
            vram_free_mb=round(free / 2**20, 1),
            # Tensor cores exist from sm_70, but TU117 (GTX 16xx) omits them despite sm_75.
            tensor_cores_expected=props.major >= 7 and "GTX 16" not in props.name,
        )
        try:  # a real kernel launch, not just a flag check
            x = torch.ones(1024, device="cuda")
            info["cuda_kernel_ok"] = bool((x * 2).sum().item() == 2048)
        except RuntimeError as exc:
            info["cuda_kernel_ok"] = False
            info["cuda_kernel_error"] = str(exc)
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", default=str(REPO_ROOT / "results/environment/phase_01_environment.json"))
    ap.add_argument("--require-cuda", action="store_true", help="exit 1 if CUDA is not usable")
    args = ap.parse_args()

    packages = check_packages()
    report: dict[str, Any] = {"system": system_info(), "nvidia_smi": nvidia_smi(), "packages": packages}
    if packages["torch"]["ok"]:
        report["torch"] = torch_info()

    import argus_bev
    from argus_bev.utils.metadata import git_revision, write_json

    report["argus_bev"] = {"version": argus_bev.__version__, "path": str(Path(argus_bev.__file__).parent),
                           "git": git_revision(REPO_ROOT)}
    missing = [k for k, v in packages.items() if not v["ok"]]
    cuda_ok = bool(report.get("torch", {}).get("cuda_available")) and bool(report.get("torch", {}).get("cuda_kernel_ok"))
    report["status"] = {"missing_packages": missing, "cuda_usable": cuda_ok}
    write_json(report, args.output)

    s, t, n = report["system"], report.get("torch", {}), report["nvidia_smi"]
    print(f"OS            : {s['os']} (kernel {s['kernel']}, WSL={s['wsl']})")
    print(f"Python        : {s['python']}  venv={s['in_virtualenv']}  ({s['python_executable']})")
    if s["pythonpath_contains_ros"]:
        print("WARNING       : PYTHONPATH contains ROS paths; use `source scripts/activate_env.sh`")
    print(f"CPU / RAM     : {s['cpu_logical_cores']} cores, {s['ram_total_gb']} GB total, {s['ram_available_gb']} GB available")
    print(f"Disk          : {s['disk_free_gb']} GB free of {s['disk_total_gb']} GB at {s['disk_path']}")
    print(f"NVIDIA driver : {n.get('driver_version')} (supports CUDA <= {n.get('driver_max_cuda')})")
    print(f"PyTorch       : {t.get('torch')} (CUDA build {t.get('torch_cuda_build')}, cuDNN {t.get('cudnn')})")
    if t.get("cuda_available"):
        print(f"GPU           : {t['gpu_name']}  sm_{t['compute_capability'].replace('.', '')}  "
              f"{t['vram_free_mb']:.0f}/{t['vram_total_mb']:.0f} MB free  kernel_ok={t.get('cuda_kernel_ok')}")
    else:
        print("GPU           : CUDA not available -> CPU fallback")
    for dist, v in packages.items():
        print(f"  {'ok ' if v['ok'] else 'MISSING'} {dist:24s} {v.get('version', v.get('error'))}")
    print(f"wrote {args.output}")

    if missing:
        print(f"ERROR: missing packages: {missing}", file=sys.stderr)
        return 1
    if args.require_cuda and not cuda_ok:
        print("ERROR: --require-cuda given but CUDA is not usable", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
