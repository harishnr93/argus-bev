#!/usr/bin/env python
"""Download the KITTI 3D object detection benchmark (or a frame subset of it).

KITTI is released under CC BY-NC-SA 3.0 for non-commercial use; by downloading you accept the
terms at https://www.cvlibs.net/datasets/kitti/. Data goes to ``data/kitti/object`` (git-ignored):

    data/kitti/object/
      training/{calib,label_2,velodyne,image_2,image_3}/NNNNNN.{txt,bin,png}
      testing/{calib,velodyne,image_2,image_3}/NNNNNN.*
      devkit/mapping/{train_mapping.txt,train_rand.txt}

Modes:
    # subset: full calib + labels + devkit mapping (~40 MB) and the first N training frames of
    # velodyne/image_2/image_3 read with HTTP range requests (~5.4 MB per frame)
    python scripts/download_kitti.py --subset 200

    # full benchmark (~53 GB of zips, plus the same again extracted); asks for confirmation
    python scripts/download_kitti.py --full

    # LiDAR only for all 7481 training frames (~14 GB; labels/calib come with any mode), 8 connections
    python scripts/download_kitti.py --subset 7481 --components velodyne --workers 8

    # the 3 temporally preceding stereo pairs of selected frames (consecutive-frame sequences)
    python scripts/download_kitti.py --prev-frames 95 107 122
"""

from __future__ import annotations

import argparse
import os
import re
from concurrent.futures import ThreadPoolExecutor
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from argus_bev.utils.logging import get_logger  # noqa: E402
from argus_bev.utils.remote_zip import USER_AGENT, HTTPRangeReader, extract_members  # noqa: E402

log = get_logger("download_kitti")

BASE_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/"
ARCHIVES = {
    "calib": ("data_object_calib.zip", r"(training|testing)/calib/\d{6}\.txt"),
    "label_2": ("data_object_label_2.zip", r"training/label_2/\d{6}\.txt"),
    "velodyne": ("data_object_velodyne.zip", r"(training|testing)/velodyne/\d{6}\.bin"),
    "image_2": ("data_object_image_2.zip", r"(training|testing)/image_2/\d{6}\.png"),
    "image_3": ("data_object_image_3.zip", r"(training|testing)/image_3/\d{6}\.png"),
    # the three temporally preceding frames of each object frame (same calibration), suffix _01.._03
    "prev_2": ("data_object_prev_2.zip", r"training/prev_2/\d{6}_0[1-3]\.png"),
    "prev_3": ("data_object_prev_3.zip", r"training/prev_3/\d{6}_0[1-3]\.png"),
}
DEVKIT = ("devkit_object.zip", r"mapping/train_(mapping|rand)\.txt")
SMALL = ("calib", "label_2")
LARGE = ("velodyne", "image_2", "image_3")


def download_file(url: str, dest: Path) -> Path:
    """Download with resume support (HTTP Range) to ``dest``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    head = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(head, timeout=60) as resp:
        total = int(resp.headers["Content-Length"])
    if dest.exists() and dest.stat().st_size == total:
        log.info("already downloaded: %s", dest.name)
        return dest
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Range": f"bytes={have}-"})
    log.info("downloading %s (%.2f GB, resuming at %.2f GB)", dest.name, total / 1e9, have / 1e9)
    with urllib.request.urlopen(req, timeout=60) as resp, part.open("ab") as fh:
        shutil.copyfileobj(resp, fh, length=1 << 22)
    if part.stat().st_size != total:
        raise OSError(f"incomplete download of {dest.name}: {part.stat().st_size} of {total} bytes")
    part.replace(dest)
    return dest


def _existing(dest: Path, names: list[str]) -> set[str]:
    """Relative names already on disk, using one directory listing per folder (fast on /mnt drives)."""
    found: set[str] = set()
    for d in {str(Path(n).parent) for n in names}:
        folder = dest / d
        if folder.is_dir():
            found.update(f"{d}/{f}" for f in os.listdir(folder))
    return found


def extract_local(zip_path: Path, pattern: str, dest: Path) -> int:
    allowed = re.compile(pattern)
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if allowed.fullmatch(n)]
        have = _existing(dest, names)
        extract_members(zf, [n for n in names if n not in have], dest, allowed)
    return len(names)


def _remote_names(component: str, frame_ids: list[str]) -> list[str]:
    if component.startswith("prev_"):
        return [f"training/{component}/{i}_{k:02d}.png" for i in frame_ids for k in (1, 2, 3)]
    ext = {"velodyne": "bin", "image_2": "png", "image_3": "png"}[component]
    return [f"training/{component}/{i}.{ext}" for i in frame_ids]


def _extract_chunk(zip_name: str, pattern: str, names: list[str], dest: Path) -> tuple[int, int]:
    reader = HTTPRangeReader(BASE_URL + zip_name)
    with zipfile.ZipFile(reader) as zf:  # each worker reads the central directory once
        present = set(zf.namelist())
        missing = [n for n in names if n not in present]
        if missing:
            raise FileNotFoundError(f"{len(missing)} requested members missing from {zip_name}, e.g. {missing[:3]}")
        written = extract_members(zf, names, dest, re.compile(pattern))
    return len(written), reader.bytes_fetched


def extract_remote_subset(component: str, frame_ids: list[str], dest: Path, workers: int = 1) -> int:
    """Extract ``training/<component>/<id>.*`` for the given ids straight from the remote ZIP.

    Files already present with the right size are skipped. ``workers`` > 1 splits the ids into
    chunks fetched over parallel HTTP connections (each opens its own range reader).
    """
    zip_name, pattern = ARCHIVES[component]
    names = _remote_names(component, frame_ids)
    have = _existing(dest, names)
    todo = [n for n in names if n not in have]
    if not todo:
        log.info("%-8s %d/%d already present", component, len(names), len(names))
        return len(names)
    chunks = [todo[k::workers] for k in range(max(1, workers)) if todo[k::workers]]
    with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
        results = list(pool.map(lambda c: _extract_chunk(zip_name, pattern, c, dest), chunks))
    log.info("%-8s %d/%d files present (%d new), %.1f MB transferred with %d workers", component,
             len(_existing(dest, names)), len(names), sum(r[0] for r in results),
             sum(r[1] for r in results) / 1e6, len(chunks))
    return len(names)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--subset", type=int, metavar="N", help="first N training frames of the large modalities")
    mode.add_argument("--full", action="store_true", help="download and extract every archive")
    mode.add_argument("--prev-frames", nargs="+", metavar="ID",
                      help="only fetch the 3 preceding stereo frames (prev_2, prev_3) of these training ids")
    ap.add_argument("--root", default=str(REPO_ROOT / "data/kitti"))
    ap.add_argument("--start", type=int, default=0, help="first frame index for --subset")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt for --full")
    ap.add_argument("--keep-zips", action="store_true", help="keep downloaded zips after extraction")
    ap.add_argument("--components", nargs="+", choices=list(LARGE), default=list(LARGE),
                    help="large modalities to fetch in --subset mode (e.g. velodyne only for LiDAR training)")
    ap.add_argument("--workers", type=int, default=1, help="parallel HTTP connections for --subset / --prev-frames")
    args = ap.parse_args()

    root = Path(args.root)
    obj, zips = root / "object", root / "zips"

    if args.prev_frames:
        ids = [f"{int(i):06d}" for i in args.prev_frames]
        for comp in ("prev_2", "prev_3"):
            extract_remote_subset(comp, ids, obj, args.workers)
        log.info("done: %s", obj)
        return 0

    # small archives: always complete
    for comp in SMALL:
        zip_name, pattern = ARCHIVES[comp]
        n = extract_local(download_file(BASE_URL + zip_name, zips / zip_name), pattern, obj)
        log.info("%-8s %d files", comp, n)
    n = extract_local(download_file(BASE_URL + DEVKIT[0], zips / DEVKIT[0]), DEVKIT[1], obj / "devkit")
    log.info("devkit   %d mapping files", n)

    if args.subset is not None:
        if args.subset < 1:
            ap.error("--subset must be >= 1")
        ids = [f"{i:06d}" for i in range(args.start, args.start + args.subset)]
        for comp in args.components:
            extract_remote_subset(comp, ids, obj, args.workers)
    else:
        if not args.yes:
            reply = input("Download ~53 GB of KITTI archives and extract them (~110 GB total)? [y/N] ")
            if reply.strip().lower() != "y":
                log.info("aborted")
                return 1
        for comp in LARGE:
            zip_name, pattern = ARCHIVES[comp]
            path = download_file(BASE_URL + zip_name, zips / zip_name)
            log.info("%-8s %d files", comp, extract_local(path, pattern, obj))
            if not args.keep_zips:
                path.unlink()
    log.info("done: %s", obj)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
