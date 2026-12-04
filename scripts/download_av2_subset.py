#!/usr/bin/env python
"""Phase 12: download a deterministic subset of the Argoverse 2 Sensor dataset (public, anonymous S3) for py123d.

Run with the separate py123d environment (needs boto3 only):

    .venv-py123d/bin/python -I scripts/download_av2_subset.py --out ~/argus_data/av2 --train 24 --val 12

Only the files this project uses are fetched, in the layout the py123d AV2 parser expects
(<out>/sensor/<split>/<log_id>/...):
  annotations.feather, city_SE3_egovehicle.feather, calibration/*, map/*,
  sensors/lidar/*.feather, sensors/cameras/stereo_front_{left,right}/*.jpg
(~0.32 GB per log instead of 1.14 GB with the seven ring cameras). Logs are the first N log ids of each split in
sorted order, so the selection is reproducible; the chosen ids are written to <out>/subset.json.
Dataset licence: CC BY-NC-SA 4.0 (Argoverse 2 terms of use) - data is never committed to this repository.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
from pathlib import Path

BUCKET, ROOT = "argoverse", "datasets/av2/sensor"
KEEP_PREFIXES = ("annotations.feather", "city_SE3_egovehicle.feather", "calibration/", "map/", "sensors/lidar/",
                 "sensors/cameras/stereo_front_left/", "sensors/cameras/stereo_front_right/")


def client():
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    return boto3.client("s3", config=Config(signature_version=UNSIGNED, max_pool_connections=32))


def list_logs(c, split: str) -> list[str]:
    out = []
    for page in c.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=f"{ROOT}/{split}/", Delimiter="/"):
        out += [p["Prefix"].rstrip("/").split("/")[-1] for p in page.get("CommonPrefixes", [])]
    return sorted(out)


def log_objects(c, split: str, log: str) -> list[tuple[str, int]]:
    pre = f"{ROOT}/{split}/{log}/"
    objs = []
    for page in c.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=pre):
        for o in page.get("Contents", []):
            rel = o["Key"][len(pre):]
            if rel.startswith(KEEP_PREFIXES):
                objs.append((o["Key"], int(o["Size"])))
    return objs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train", type=int, default=24, help="number of train logs (first N sorted ids)")
    ap.add_argument("--val", type=int, default=12, help="number of val logs (first N sorted ids)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    c = client()
    out = args.out.expanduser()
    chosen = {"train": list_logs(c, "train")[:args.train], "val": list_logs(c, "val")[:args.val]}
    jobs = []
    for split, logs in chosen.items():
        for log in logs:
            for key, size in log_objects(c, split, log):
                dst = out / "sensor" / key[len(ROOT) + 1:]
                if not (dst.is_file() and dst.stat().st_size == size):
                    jobs.append((key, dst, size))
    total = sum(s for _, _, s in jobs)
    print(f"{sum(map(len, chosen.values()))} logs, {len(jobs)} files to fetch, {total / 1e9:.2f} GB", flush=True)
    if args.dry_run:
        return 0

    def fetch(job):
        key, dst, size = job
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        c.download_file(BUCKET, key, str(tmp))
        tmp.replace(dst)
        return size

    done = 0
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for i, n in enumerate(ex.map(fetch, jobs), 1):
            done += n
            if i % 500 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} files, {done / 1e9:.2f} GB", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "subset.json").write_text(json.dumps({"bucket": f"s3://{BUCKET}/{ROOT}", "files": list(KEEP_PREFIXES), "logs": chosen}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
