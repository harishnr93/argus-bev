"""GPU / CPU compatibility checks (``argus-bev check``).

Each check returns {"name", "status": ok|warn|fail|skip, "detail"}; nothing is assumed:
  * software: Python / PyTorch / CUDA build / cuDNN / OpenCV / NumPy versions;
  * device: CUDA availability, GPU name, compute capability, total and free VRAM vs the configured budget,
    measured FP16-vs-FP32 speed (``runtime.amp: auto`` decision) - GTX 16xx (TU116/TU117) GPUs have no tensor cores;
  * checkpoint: loads, model modalities, BEV region, parameters;
  * data: dataset root, calibration / LiDAR / images / labels, camera feature cache (spec hash), drive mapping;
  * consistency (optional): the same frame on CPU and GPU - detections must agree (scores within 1e-3,
    matched box centres within 1 cm) - plus peak VRAM and latency of one real forward pass.
"""

from __future__ import annotations

import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

OK, WARN, FAIL, SKIP = "ok", "warn", "fail", "skip"


def _c(name: str, status: str, detail: str, **extra) -> dict[str, Any]:
    return {"name": name, "status": status, "detail": detail, **extra}


def software() -> list[dict[str, Any]]:
    import cv2
    out = [_c("python", OK, f"{sys.version.split()[0]} ({platform.platform()})"),
           _c("torch", OK, f"{torch.__version__} (CUDA build {torch.version.cuda}, cuDNN "
                           f"{torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else 'n/a'})"),
           _c("numpy", OK, np.__version__), _c("opencv", OK, cv2.__version__)]
    try:
        import torchvision
        out.append(_c("torchvision", OK, torchvision.__version__))
    except ImportError:
        out.append(_c("torchvision", FAIL, "not installed (needed for the frozen ResNet-18)"))
    return out


def device_checks(budget_mb: float = 3200.0, measure_amp: bool = True) -> list[dict[str, Any]]:
    out = []
    if not torch.cuda.is_available():
        out.append(_c("cuda", WARN, "CUDA not available: CPU inference only (supported, ~10-30x slower)"))
        out.append(_c("cpu_threads", OK, f"{torch.get_num_threads()} torch threads"))
        return out
    p = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    out.append(_c("cuda", OK, f"{p.name}, compute capability {p.major}.{p.minor}, {p.multi_processor_count} SMs"))
    no_tc = p.major < 7 or "GTX 16" in p.name
    out.append(_c("tensor_cores", WARN if no_tc else OK,
                  "none (GTX 16xx / pre-Volta): FP16 autocast is not expected to help" if no_tc else "available"))
    out.append(_c("vram", OK if total / 2**20 >= budget_mb else FAIL,
                  f"total {total / 2**20:.0f} MB, free {free / 2**20:.0f} MB, configured budget {budget_mb:.0f} MB"))
    if free / 2**20 < 1000:
        out.append(_c("vram_free", WARN, f"only {free / 2**20:.0f} MB free: another process is using the GPU"))
    if measure_amp:
        from argus_bev.utils.device import resolve_amp
        use, d = resolve_amp("auto", torch.device("cuda", 0))
        out.append(_c("amp_auto", OK, f"conv block FP32 {d['fp32_ms']:.2f} ms vs FP16 {d['fp16_ms']:.2f} ms -> "
                                      f"{'FP16 autocast' if use else 'FP32'}", decision=d))
    return out


def checkpoint_checks(path: Path) -> tuple[list[dict[str, Any]], dict | None]:
    if not path.is_file():
        return [_c("checkpoint", FAIL, f"{path} not found (checkpoints are not in git: train or copy them)")], None
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    n = sum(v.numel() for v in ck["model"].values())
    mods = cfg.get("fusion", {}).get("modalities", ["lidar"]) if cfg["model"].get("type") == "fusion" else ["lidar"]
    x0, y0, _, x1, y1, _ = cfg["detection"]["point_range"]
    meta = ck.get("metadata", {})
    return [_c("checkpoint", OK, f"{cfg['experiment']['name']} epoch {int(ck.get('epoch', 0)) - 1}, {n / 1e6:.3f} M parameters + buffers"
                                 f", modalities {mods}, region x[{x0},{x1}) y[{y0},{y1}) m",
               git=meta.get("git", {}).get("commit") if isinstance(meta.get("git"), dict) else meta.get("git_commit"))], cfg


def data_checks(cfg: dict, root: Path) -> list[dict[str, Any]]:
    from argus_bev.inference.engine import dataset_of
    out = []
    if not root.exists():
        return [_c("dataset_root", FAIL, f"{root} missing (see docs/setup.md, dataset preparation)")]
    out.append(_c("dataset_root", OK, str(root)))
    if dataset_of(cfg) == "stf":
        return out
    tr = root / "training"
    for sub, need in (("calib", True), ("velodyne", False), ("velodyne_fov", False), ("image_2", True), ("image_3", True),
                      ("label_2", False)):
        d = tr / sub
        n = sum(1 for _ in d.glob("*")) if d.is_dir() else 0
        st = OK if n else (FAIL if need else WARN)
        detail = f"{n} files" if n else "missing"
        if not n and sub == "velodyne" and (tr / "velodyne_fov").is_dir():
            detail = "missing - the camera-FOV LiDAR cache velodyne_fov/ is used instead"
        out.append(_c(f"kitti/{sub}", st, detail))
    if not ((tr / "velodyne").is_dir() or (tr / "velodyne_fov").is_dir()):
        out.append(_c("lidar", FAIL, "neither velodyne/ nor the velodyne_fov/ cache exists"))
    fz = cfg.get("fusion", {})
    if fz.get("feature_cache_dir"):
        from argus_bev.inference.engine import REPO_ROOT
        cd = Path(fz["feature_cache_dir"])
        cd = cd if cd.is_absolute() else REPO_ROOT / cd
        mf = cd / "manifest.json"
        if mf.is_file():
            import json
            m = json.loads(mf.read_text())
            out.append(_c("camera_cache", OK, f"{len(m.get('frames', {}))} frames, spec {m.get('spec_hash')}"))
        else:
            out.append(_c("camera_cache", WARN, f"{cd} missing: camera inputs will be computed online (slow)"))
    mp = root / "devkit" / "mapping" / "train_mapping.txt"
    out.append(_c("drive_mapping", OK if mp.is_file() else WARN,
                  "present (sequence inference available)" if mp.is_file() else "missing: sequence inference unavailable"))
    return out


def consistency_check(ckpt: Path, frame_id: str, root: Path | None = None) -> list[dict[str, Any]]:
    """Run one frame on GPU (if available) and CPU; compare detections; report latency and peak VRAM."""
    from argus_bev.inference.engine import InferenceEngine
    out = []
    devs = (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]
    res = {}
    for d in devs:
        eng = InferenceEngine.from_checkpoint(ckpt, device=d, root=root)
        if d == "cuda":
            torch.cuda.reset_peak_memory_stats()
        eng.run(frame_id)                                               # warm-up (lazy encoder load, cuDNN)
        r = eng.run(frame_id)
        res[d] = r
        extra = ""
        if d == "cuda":
            extra = (f", peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MB allocated / "
                     f"{torch.cuda.max_memory_reserved() / 2**20:.0f} MB reserved")
        out.append(_c(f"forward_{d}", OK, f"frame {frame_id}: {len(r.scores)} detections, {r.latency_ms:.1f} ms forward+decode{extra}"))
        del eng
        if d == "cuda":
            torch.cuda.empty_cache()
    if len(res) == 2:
        a, b = res["cuda"], res["cpu"]
        ka, kb = a.scores >= 0.3, b.scores >= 0.3
        A, Bx = a.boxes[ka], b.boxes[kb]
        if len(A) != len(Bx):
            out.append(_c("cpu_gpu_agreement", WARN, f"{len(A)} vs {len(Bx)} detections with score >= 0.3"))
        elif len(A) == 0:
            out.append(_c("cpu_gpu_agreement", OK, "no detections on either device"))
        else:
            d = torch.cdist(A[:, :2].double(), Bx[:, :2].double())
            dc = float(d.min(1).values.max())
            ds = float((a.scores[ka].sort().values - b.scores[kb].sort().values).abs().max())
            st = OK if dc < 0.01 and ds < 1e-3 else WARN
            out.append(_c("cpu_gpu_agreement", st, f"{len(A)} detections; max centre offset {dc * 100:.3f} cm, "
                                                   f"max score difference {ds:.2e}", centre_m=dc, score=ds))
    return out


def run_all(ckpt: Path | None, root: Path | None, frame_id: str | None, measure_amp: bool = True) -> list[dict[str, Any]]:
    checks = software()
    budget = 3200.0
    cfg = None
    if ckpt is not None:
        cc, cfg = checkpoint_checks(ckpt)
        checks += cc
        if cfg:
            budget = float(cfg["runtime"].get("vram_budget_mb", budget))
    checks += device_checks(budget, measure_amp)
    if cfg is not None:
        from argus_bev.inference.engine import default_root
        r = root or default_root(cfg)
        checks += data_checks(cfg, r)
        if frame_id:
            checks += consistency_check(ckpt, frame_id, r)
    return checks
