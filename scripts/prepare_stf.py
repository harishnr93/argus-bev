"""Extract downloaded STF archives onto the native disk (fast small-file reads for training).

    python scripts/prepare_stf.py --archives data/seeingthroughfog --out data/seeingthroughfog_native \
        --folders lidar_hdl64_strongest cam_stereo_left_lut

Each folder's multi-part archive (``<folder>/<folder>.z01.. + .zip``) is read with the pure-Python
split-zip reader (CRC-checked); members are written under ``--out`` keeping their archive paths.
Already-extracted files with the right size are skipped, so the script is resumable. Calibration
jsons and the official split files are copied as well.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from argus_bev.datasets.split_zip import SplitZip, safe_member_path  # noqa: E402

LABEL_ZIPS = {"gt_labels": "cam_left_labels_TMP.zip", "labeltool_labels": "labeltool_labels_refined.zip"}


def extract(zip_path: Path, out: Path) -> tuple[int, int]:
    n_new = n_skip = 0
    t0 = time.time()
    with SplitZip(zip_path) as z:
        files = list(z.files())
        print(f"{zip_path.name}: {len(z.parts)} parts, {len(files)} files", flush=True)
        for i, m in enumerate(files):
            dst = safe_member_path(out, m.name)
            if dst.is_file() and dst.stat().st_size == m.size:
                n_skip += 1
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".tmp")
            tmp.write_bytes(z.read(m))
            tmp.rename(dst)
            n_new += 1
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1}/{len(files)}  {time.time() - t0:.0f}s", flush=True)
    return n_new, n_skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archives", type=Path, default=Path("data/seeingthroughfog"))
    ap.add_argument("--out", type=Path, default=Path("data/seeingthroughfog_native"))
    ap.add_argument("--folders", nargs="*", default=[],
                    help="archive folders, e.g. lidar_hdl64_strongest cam_stereo_left_lut fir_axis gt_labels")
    ap.add_argument("--splits", type=Path, default=None, help="official splits/ dir (from the STF GitHub repo)")
    ap.add_argument("--fov-cache", action="store_true",
                    help="after extraction, cache camera-FOV LiDAR points (intensity scaled to 0..1) as .npy")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for js in args.archives.glob("calib_*.json"):
        shutil.copy2(js, args.out / js.name)
    if args.splits:
        shutil.copytree(args.splits, args.out / "splits", dirs_exist_ok=True)
    for folder in args.folders or []:
        name = LABEL_ZIPS.get(folder, f"{folder}.zip")
        new, skip = extract(args.archives / folder / name, args.out)
        print(f"{folder}: {new} extracted, {skip} already present", flush=True)
    if args.fov_cache:
        build_fov_cache(args.out)
    return 0


def build_fov_cache(root: Path) -> None:
    """Deterministic, pre-augmentation camera-FOV filter (same as StfLidarDetection without the cache)."""
    import json

    import numpy as np
    import torch

    from argus_bev.datasets.kitti_lidar import fov_mask
    from argus_bev.datasets.stf import StfKittiFrame
    from argus_bev.datasets.stf_lidar import INTENSITY_SCALE, STF_FOV_CACHE_DIR
    from argus_bev.calibration.stf import StfCalibration

    calib = StfCalibration.from_dir(root)
    out = root / STF_FOV_CACHE_DIR
    out.mkdir(exist_ok=True)
    ids = sorted(p.stem for p in (root / "lidar_hdl64_strongest").glob("*.bin"))
    n_full = n_fov = 0
    t0 = time.time()
    for k, fid in enumerate(ids):
        dst = out / f"{fid}.npy"
        if dst.exists() and dst.stat().st_size > 128:   # 128 B = .npy header; 0-byte files were left by an interrupted run
            continue
        fr = StfKittiFrame(fid, root, calib)
        pts = torch.from_numpy(fr.points.copy())
        pts[:, 3] *= INTENSITY_SCALE
        fov = pts[fov_mask(pts, fr, calib.image_hw)].numpy().astype(np.float32)
        tmp = dst.with_suffix(".tmp.npy")
        np.save(tmp, fov)
        tmp.replace(dst)                                  # atomic: a crash never leaves a truncated cache file
        n_full += len(pts); n_fov += len(fov)
        if (k + 1) % 1000 == 0:
            print(f"  FOV cache {k + 1}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    (out / "manifest.json").write_text(json.dumps({
        "fov_image_hw": list(calib.image_hw), "intensity_scale": INTENSITY_SCALE, "frames": len(ids),
        "note": "HDL64 strongest-return points projecting into the rectified left camera (P2, T_cam<-lidar)"}, indent=1))
    print(f"FOV cache: {len(ids)} frames; FOV keeps {100 * n_fov / max(n_full, 1):.1f}% of points (new frames)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
