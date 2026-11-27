#!/usr/bin/env python
"""Build a fast-storage copy of what LiDAR training reads: camera-FOV points, calibration, labels.

Why: on WSL2 the repository sits on a Windows drive (/mnt/e, 9p); cold reads measured 8 files/s
(15 MB/s), which capped training at ~5 frames/s. The FOV filter is deterministic (calibration
only, applied before augmentation), so caching its output changes nothing about training. FOV
points are ~6x smaller than full scans and live on the native ext4 disk.

    python scripts/prepare_lidar_cache.py --dst ~/argus_data/kitti/object
    ln -s ~/argus_data/kitti data/kitti_native      # then train with --root data/kitti_native/object
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from argus_bev.datasets.kitti import KittiFrame, discover_kitti  # noqa: E402
from argus_bev.datasets.kitti_lidar import FOV_CACHE_DIR, FOV_IMAGE_HW, fov_mask  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402

log = get_logger("prepare_lidar_cache")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(REPO_ROOT / "data/kitti/object"))
    ap.add_argument("--dst", required=True)
    args = ap.parse_args()
    src, dst = Path(args.src), Path(args.dst).expanduser()
    ids = discover_kitti(src).complete_ids(["velodyne", "calib", "label_2"])
    out = dst / "training" / FOV_CACHE_DIR
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("calib", "label_2"):
        (dst / "training" / sub).mkdir(parents=True, exist_ok=True)
    if (src / "devkit").is_dir() and not (dst / "devkit").exists():
        shutil.copytree(src / "devkit", dst / "devkit")
    existing = {p.stem for p in out.glob("*.npy")}
    n_full, n_fov, t0 = 0, 0, time.perf_counter()
    for fid in tqdm(ids, desc="FOV cache", mininterval=10):
        for sub, ext in (("calib", ".txt"), ("label_2", ".txt")):
            target = dst / "training" / sub / f"{fid}{ext}"
            if not target.exists():
                shutil.copyfile(src / "training" / sub / f"{fid}{ext}", target)
        if fid in existing:
            continue
        f = KittiFrame(fid, src)
        pts = torch.from_numpy(f.points)
        fov = pts[fov_mask(pts, f)].numpy().astype(np.float32)
        np.save(out / f"{fid}.npy", fov)
        n_full += len(pts); n_fov += len(fov)
    (out / "manifest.json").write_text(json.dumps({
        "fov_image_hw": list(FOV_IMAGE_HW), "source": str(src), "frames": len(ids),
        "note": "LiDAR points projecting into camera 2 (P2, R0_rect, Tr_velo_to_cam) within the smallest KITTI image"}, indent=1))
    log.info("%d frames in %.0f s; FOV keeps %.1f%% of points (new frames only); %s", len(ids), time.perf_counter() - t0,
             100 * n_fov / max(n_full, 1), out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
