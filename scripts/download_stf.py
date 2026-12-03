"""Download the Seeing Through Fog (STF / DENSE) subset used by ARGUS-BEV from signed S3 links.

The signed links come from the DENSE download portal after registration (research use only, no
redistribution) and expire after 5 days. Save the portal's JSON link listing (or the page text containing
it) to a git-ignored file and pass it with --links. Downloads are resumable (HTTP Range) and every file is
checked against the server-reported size.

    python scripts/download_stf.py --links others_/SeeingThroughFog.md --out data/seeingthroughfog
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# folder -> purpose; root-level calib jsons are always included
SUBSETS = {
    "core": ["lidar_hdl64_strongest", "cam_stereo_left_lut", "cam_stereo_right_lut", "gt_labels", "fir_axis"],
    "extra": ["cam_stereo_sgm", "labeltool_labels"],
}
CHUNK = 8 << 20


def parse_links(path: Path) -> dict[str, str]:
    text = path.read_text(errors="ignore")
    pairs = re.findall(r'"key":\s*"([^"]*)"\s*,\s*"url":\s*"([^"]*)"', text, re.S)
    return {k: re.sub(r"\s+", "", u) for k, u in pairs}   # page copies wrap long URLs over lines


def remote_size(url: str) -> int:
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})   # signed for GET only (HEAD -> 403)
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Range"].split("/")[-1])


def fetch(key: str, url: str, dest: Path, retries: int = 8) -> tuple[str, int, str]:
    size = remote_size(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    if dest.exists() and dest.stat().st_size == size:
        return key, size, "exists"
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        if have == size:
            break
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab") as f:
                while chunk := r.read(CHUNK):
                    f.write(chunk)
        except Exception as e:   # network hiccup: resume from current offset
            print(f"  retry {attempt + 1} {key}: {e}", flush=True)
            time.sleep(min(60, 5 * 2 ** attempt))
    if part.stat().st_size != size:
        raise RuntimeError(f"{key}: size {part.stat().st_size} != {size}")
    part.rename(dest)
    return key, size, "downloaded"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--links", type=Path, required=True, help="file containing the portal's key/url JSON")
    ap.add_argument("--out", type=Path, default=Path("data/seeingthroughfog"))
    ap.add_argument("--subset", nargs="+", default=["core", "extra"], choices=sorted(SUBSETS))
    ap.add_argument("--folders", nargs="+", default=None,
                    help="download only these archive folders (overrides --subset), e.g. cam_stereo_right_lut")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="only list files and sizes")
    args = ap.parse_args()

    links = parse_links(args.links)
    folders = set(args.folders) if args.folders else {f for s in args.subset for f in SUBSETS[s]}
    todo = {k: u for k, u in links.items() if not k.endswith("/") and not k.endswith(".DS_Store")
            and (k.count("/") == 1 or k.split("/")[1] in folders)}
    if not todo:
        print("no matching keys in links file", file=sys.stderr)
        return 1
    print(f"{len(todo)} files from {len(links)} links; folders: {sorted(folders)}", flush=True)
    if args.dry_run:
        tot = 0
        for k in sorted(todo):
            n = remote_size(todo[k]); tot += n
            print(f"{n / 1e9:8.3f} GB  {k}")
        print(f"total {tot / 1e9:.2f} GB")
        return 0

    done = 0
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        # calib/labels/LiDAR first so adapter work can start before the camera archives finish
        order = ["gt_labels", "labeltool_labels", "lidar_hdl64_strongest", "fir_axis", "cam_stereo_sgm",
                 "cam_stereo_left_lut", "cam_stereo_right_lut"]
        rank = lambda k: -1 if k.count("/") == 1 else order.index(k.split("/")[1])   # noqa: E731
        futs = [ex.submit(fetch, k, todo[k], args.out / k.split("/", 1)[1]) for k in sorted(todo, key=rank)]
        for fut in as_completed(futs):
            key, size, status = fut.result()
            done += size if status == "downloaded" else 0
            print(f"[{time.time() - t0:7.0f}s] {status:10s} {size / 1e9:7.3f} GB  {key}  "
                  f"({done / max(time.time() - t0, 1) / 1e6:.1f} MB/s)", flush=True)
    print("all files complete and size-verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
