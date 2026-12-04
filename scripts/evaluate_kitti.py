#!/usr/bin/env python
"""Phase 11: official KITTI evaluation of a checkpoint on its fixed val split.

    python scripts/evaluate_kitti.py --checkpoint checkpoints/p7_reliability_dropout/latest.pt
    python scripts/evaluate_kitti.py --checkpoint ... --fp16            # same model, FP16 autocast inference
    python scripts/evaluate_kitti.py --checkpoint ... --validate        # also run the Python port and compare

1. Inference (torch.inference_mode, batch 1) over the whole val split of the checkpoint's config
   (KITTI: configs/splits/kitti_drive_seed42_val.txt, 3,814 frames; STF: the checkpoint's clear-weather val split).
2. Detections inside the model's declared BEV region are written in KITTI result format
   (checkpoints/p11_eval/<name>/data/<frame>.txt: class, -1, -1, alpha, projected 2D box, h w l, x y z, ry, score).
3. Ground truth is restricted to the same region (object centre, LiDAR frame) and evaluated with the official
   devkit binary (third_party/kitti_devkit, see scripts/build_kitti_devkit.py): Car at IoU 0.7, Easy / Moderate / Hard,
   2D / AOS / BEV / 3D, AP|R40 (primary) and AP|R11.
   KITTI models are also evaluated in the common 40.96 m region so models with different ranges are comparable
   (only when the model's region contains it); --extra-region adds further regions, e.g. r32=0,-16,32,16.
-> results/evaluation/<name>.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from argus_bev.datasets.kitti_lidar import to_device  # noqa: E402
from argus_bev.evaluation import kitti_official as K  # noqa: E402
from argus_bev.training.train_detector import Trainer, dataset_name, frame_ids, make_loader  # noqa: E402
from argus_bev.utils.config import set_by_path  # noqa: E402
from argus_bev.utils.device import describe_environment, select_device  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402

log = get_logger("evaluate_kitti")
EVAL_DIR = REPO_ROOT / "checkpoints" / "p11_eval"
OUT = REPO_ROOT / "results" / "evaluation"
COMMON_REGION = (0.0, -20.48, 40.96, 20.48)        # the 128 x 128 BEV region of Phases 6-11


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def gt_line(o, yscale: float) -> str:
    x1, y1, x2, y2 = o.bbox2d
    h, w, l = o.hwl
    x, y, z = o.location
    return (f"{o.cls} {o.truncated:.2f} {o.occluded:d} {o.alpha:.2f} {x1:.2f} {y1 * yscale:.2f} {x2:.2f} {y2 * yscale:.2f} "
            f"{h:.2f} {w:.2f} {l:.2f} {x:.2f} {y:.2f} {z:.2f} {o.rotation_y:.2f}")


def scale_det_line(line: str, yscale: float) -> str:
    if yscale == 1.0:
        return line
    p = line.split()
    p[5], p[7] = f"{float(p[5]) * yscale:.2f}", f"{float(p[7]) * yscale:.2f}"
    return " ".join(p)


def image_hw(frame, kw: dict) -> tuple[int, int]:
    if "image_hw" in kw:
        return tuple(kw["image_hw"])
    w, h = Image.open(frame.path("image_2")).size        # header only
    return (h, w)


def write_set(dirpath: Path, lines: dict[str, list[str]]) -> None:
    if dirpath.exists():
        shutil.rmtree(dirpath)
    dirpath.mkdir(parents=True)
    for fid, ls in lines.items():
        (dirpath / f"{fid}.txt").write_text("".join(x + "\n" for x in ls))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--root", type=Path, default=None, help="dataset root (default: KITTI native or the STF root of the config)")
    ap.add_argument("--name", default=None, help="output name (default: run name [+ _fp16])")
    ap.add_argument("--fp16", action="store_true", help="FP16 autocast inference")
    ap.add_argument("--validate", action="store_true", help="also evaluate with the Python port and record the max difference")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--extra-region", nargs="*", default=[], metavar="NAME=X0,Y0,X1,Y1",
                    help="additional evaluation regions (LiDAR frame, m), e.g. r32=0,-16,32,16 for the Phase 12 32 m model")
    args = ap.parse_args()

    ck_path = args.checkpoint if args.checkpoint.is_absolute() else REPO_ROOT / args.checkpoint
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    for item in args.set:
        k, _, v = item.partition("=")
        set_by_path(cfg, k.strip(), yaml.safe_load(v))
    stf = dataset_name(cfg) == "stf"
    root = args.root or (REPO_ROOT / ("data/seeingthroughfog_native" if stf else "data/kitti_native/object"))
    run = cfg["experiment"]["name"]
    name = args.name or (run + ("_fp16" if args.fp16 else ""))
    dev = select_device("auto")
    ids = frame_ids(root, cfg, "val", args.limit)
    trainer = Trainer(cfg, root, EVAL_DIR / "_trainer", dev, ids[:1], ids)
    trainer.model.load_state_dict(ck["model"])
    model = trainer.model.eval()
    x0, y0, _, x1, y1, _ = cfg["detection"]["point_range"]
    native = (x0, y0, x1, y1)
    regions = {"native": native}
    covers = lambda big, small: big[0] <= small[0] and big[1] <= small[1] and big[2] >= small[2] and big[3] >= small[3]  # noqa: E731
    if not stf and tuple(round(v, 3) for v in native) != COMMON_REGION and covers(native, COMMON_REGION):
        regions["common"] = COMMON_REGION          # only if the model sees the whole common region (else not comparable)
    for item in args.extra_region:
        rn, _, v = item.partition("=")
        reg = tuple(float(x) for x in v.split(","))
        if len(reg) != 4 or not covers(native, reg):
            raise SystemExit(f"--extra-region {item}: needs 4 values inside the model region {native}")
        regions[rn] = reg
    log.info("%s: %d val frames, region %s, fp16=%s", run, len(ids), native, args.fp16)

    loader = make_loader(trainer.val_ds, False, 0, 0, int(cfg["runtime"]["num_workers"]))
    dets: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    frames, lat = {}, []
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
    t_all = time.perf_counter()
    with torch.inference_mode():
        for batch in loader:
            batch = to_device(batch, dev)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            with torch.autocast(dev.type, dtype=torch.float16, enabled=args.fp16):
                out = model(batch)
            det = trainer.decode(out)[0]
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            lat.append((time.perf_counter() - t0) * 1e3)
            fid = batch["frame_id"][0]
            dets[fid] = (det["boxes"].float().cpu(), det["scores"].float().cpu())
            frames[fid] = trainer.val_ds.make_frame(fid)
    wall = time.perf_counter() - t_all
    peak_alloc = torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else None
    peak_res = torch.cuda.max_memory_reserved(dev) / 2**20 if dev.type == "cuda" else None

    cls = cfg["detection"]["classes"][0]
    report = {"name": name, "run": run, "checkpoint": str(ck_path.relative_to(REPO_ROOT)), "checkpoint_sha256": sha256(ck_path),
              "epoch": ck["epoch"] - 1, "dataset": "stf" if stf else "kitti", "split": "val", "frames": len(ids),
              "frames_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(), "class": cls,
              "min_overlap": K.MIN_OVERLAP[cls], "precision": "fp16 autocast" if args.fp16 else "fp32",
              "decode": cfg["decode"], "modalities": cfg.get("fusion", {}).get("modalities", ["lidar"]),
              "parameters": sum(p.numel() for p in model.parameters()),
              "inference_during_eval": {"latency_ms_median": float(np.median(lat[5:])), "latency_ms_p90": float(np.percentile(lat[5:], 90)),
                                        "peak_allocated_mb": peak_alloc, "peak_reserved_mb": peak_res, "wall_s": wall,
                                        "note": "forward + decode/NMS per frame; GPU may be shared - see profile_phase11.py for isolated numbers"},
              "protocol": "KITTI object devkit (evaluate_object.cpp), I/O-patched build; AP|R40 primary, AP|R11 reference",
              "device": describe_environment(), "regions": {}}
    for rname, reg in regions.items():
        yscale = None
        det_lines, gt_lines = {}, {}
        for fid, (b, s) in dets.items():
            fr = frames[fid]
            kw = trainer.val_ds.eval_kwargs(fr)
            yscale = float(kw.get("height_scale", 1.0))
            T = fr.calib.T_rect_from_lidar
            keep = K.in_region(b, reg)
            det_lines[fid] = [scale_det_line(x, yscale) for x in
                              K.kitti_result_lines(b[keep], s[keep], T, fr.calib.P2, image_hw(fr, kw), cls)]
            gl = []
            for o in fr.objects:
                if o.cls != "DontCare":
                    c = K.kitti_camera_boxes_to_lidar(torch.tensor([o.box_camera()], dtype=torch.float64), T.double())[0]
                    if not (reg[0] <= c[0] < reg[2] and reg[1] <= c[1] < reg[3]):
                        continue
                gl.append(gt_line(o, yscale))
            gt_lines[fid] = gl
        base = EVAL_DIR / name / rname
        write_set(base / "data", det_lines)
        write_set(base / "gt", gt_lines)
        res = K.run_official(base / "gt", base / "data", list(det_lines))
        res.pop("_stdout", None)
        entry = {"region_xy": list(reg), "height_scale": yscale, "n_detections": sum(len(v) for v in det_lines.values()),
                 "n_gt_car": sum(1 for v in gt_lines.values() for x in v if x.startswith(cls + " ")), "official": res}
        if args.validate:
            gts = [K.parse_kitti_txt(base / "gt" / f"{f}.txt", False) for f in det_lines]
            dts = [K.parse_kitti_txt(base / "data" / f"{f}.txt", True) for f in det_lines]
            py = K.evaluate_python(gts, dts, (cls,))
            diff = max(abs(np.array(py[cls][m][d]["precision"]) - np.array(res[cls][m][d]["precision"])).max()
                       for m in ("2d", "bev", "3d", "aos") if m in res[cls] for d in K.DIFFS)
            entry["python_port_max_precision_diff"] = float(diff)
            log.info("python port vs devkit (%s): max |precision diff| = %.2e", rname, diff)
        report["regions"][rname] = entry
        r = res.get(cls, {})
        log.info("[%s] %s  3D R40 E/M/H %.2f / %.2f / %.2f | BEV %.2f / %.2f / %.2f | 2D mod %.2f AOS mod %.2f", name, rname,
                 *(r["3d"][d]["ap_r40"] for d in K.DIFFS), *(r["bev"][d]["ap_r40"] for d in K.DIFFS),
                 r["2d"]["moderate"]["ap_r40"], r.get("aos", {}).get("moderate", {}).get("ap_r40", float("nan")))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(report, indent=1, default=float))
    log.info("wrote %s (latency %.1f ms median during eval, peak %.0f / %.0f MB)", OUT / f"{name}.json",
             report["inference_during_eval"]["latency_ms_median"], peak_alloc or 0, peak_res or 0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
