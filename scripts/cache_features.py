#!/usr/bin/env python
"""Cache frozen ResNet-18 features and stereo depth (depth, validity, confidence) for KITTI frames.

LiDAR is never read here: cached depth is stereo-estimated, so caching val frames cannot leak
depth labels. The split each frame belongs to is stored in the manifest.

    python scripts/cache_features.py --split all            # every downloaded frame of both splits
    python scripts/cache_features.py --split train --limit 20
    python scripts/cache_features.py --device cpu --no-pretrained --limit 2   # offline smoke run
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from argus_bev.datasets.kitti import KittiFrame, discover_kitti, read_split_file  # noqa: E402
from argus_bev.features.cache import FeatureCache  # noqa: E402
from argus_bev.features.pipeline import FeatureExtractor  # noqa: E402
from argus_bev.utils.config import load_config  # noqa: E402
from argus_bev.utils.device import apply_vram_budget, select_device  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402
from argus_bev.utils.metadata import build_run_metadata, write_json  # noqa: E402
from argus_bev.utils.seed import seed_everything  # noqa: E402

log = get_logger("cache_features")


def frames_for_split(root: Path, split: str, split_dir: Path, seed: int, split_name: str | None = None) -> list[tuple[str, str]]:
    have = set(discover_kitti(root).complete_ids(["image_2", "image_3", "calib"]))
    out = []
    prefix = split_name or f"kitti_drive_seed{seed}"
    for name in (("train", "val") if split == "all" else (split,)):
        ids = read_split_file(split_dir / f"{prefix}_{name}.txt")
        out += [(i, name) for i in ids if i in have]
    return sorted(out)


def stats(values: list[float]) -> dict[str, float]:
    a = np.asarray(values)
    return {"mean": float(a.mean()), "median": float(np.median(a)), "p95": float(np.percentile(a, 95)), "max": float(a.max())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs/features/kitti.yaml"))
    ap.add_argument("--root", default=str(REPO_ROOT / "data/kitti/object"))
    ap.add_argument("--split", choices=["train", "val", "all"], default="all")
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--split-name", default=None, help="split file prefix (default kitti_drive_seed<seed>; e.g. av2_subset)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None)
    ap.add_argument("--no-pretrained", action="store_true", help="random encoder weights (offline tests only)")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--report", default=str(REPO_ROOT / "results/features/phase_03_cache_run.json"))
    args = ap.parse_args()

    overrides = ([f"runtime.device={args.device}"] if args.device else []) + list(args.set)
    cfg = load_config(args.config, overrides=overrides)
    seed_everything(cfg["experiment"]["seed"], cfg["experiment"]["deterministic"])
    device = select_device(cfg["runtime"]["device"])
    apply_vram_budget(device, cfg["runtime"]["vram_budget_mb"])
    root = Path(args.root)
    frames = frames_for_split(root, args.split, REPO_ROOT / "configs/splits", args.split_seed, args.split_name)[: args.limit]
    if not frames:
        log.error("no frames with image_2, image_3 and calib for split %s under %s", args.split, root)
        return 1

    extractor = FeatureExtractor.from_config(cfg, device, pretrained=False if args.no_pretrained else None)
    cache_dir = Path(args.cache_dir or REPO_ROOT / cfg["features"]["cache_dir"])
    cache = FeatureCache(cache_dir, extractor.spec(), overwrite=args.overwrite)
    cache.manifest["dataset_root"] = str(Path(root).resolve())  # frame ids repeat across datasets (KITTI / AV2 export)
    log.info("device=%s  frames=%d  cache=%s  spec=%s", device, len(frames), cache_dir, cache.hash)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    timings: dict[str, list[float]] = {}
    skipped = 0
    t_start = time.perf_counter()
    for k, (fid, split) in enumerate(frames, 1):
        if cache.has(fid) and not args.overwrite:
            skipped += 1
            continue
        arrays, t, stereo = extractor.process(KittiFrame(fid, root))
        t0 = time.perf_counter()
        cache.save(fid, arrays, {"split": split, "valid_fraction": float(stereo.valid.mean())})
        t["save"] = (time.perf_counter() - t0) * 1e3
        for key, v in t.items():
            timings.setdefault(key, []).append(v)
        if k % 20 == 0 or k == len(frames):
            cache.write_manifest()
            log.info("%d/%d  last: stereo %.0f ms, rgb %.1f ms, save %.0f ms", k, len(frames),
                     t["stereo_total"], t["rgb_encoder"], t["save"])
    cache.write_manifest()
    wall = time.perf_counter() - t_start

    usage = cache.disk_usage()
    report = {
        "device": str(device), "frames_requested": len(frames), "frames_computed": len(frames) - skipped,
        "frames_skipped_existing": skipped, "cache_dir": str(cache_dir), "spec_hash": cache.hash, "spec": cache.spec,
        "layout": cache.manifest["layout"],
        "timings_ms": {k: stats(v) for k, v in timings.items()},
        "wall_time_s": wall,
        "peak_gpu_allocated_mb": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
        "peak_gpu_reserved_mb": torch.cuda.max_memory_reserved(device) / 2**20 if device.type == "cuda" else None,
        "disk": {**usage, "projected_gb_for_7481_frames": usage["mb_per_frame"] * 7481 / 1024},
        "metadata": build_run_metadata(None, REPO_ROOT),
    }
    write_json(report, args.report)
    log.info("cached %d frames (%d already present) in %.1f s; %.2f MB/frame; peak GPU %s MB; report %s",
             report["frames_computed"], skipped, wall, usage["mb_per_frame"],
             None if report["peak_gpu_allocated_mb"] is None else f"{report['peak_gpu_allocated_mb']:.1f}", args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
