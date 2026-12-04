#!/usr/bin/env python
"""Phase 10 robustness benchmark runner: every model of a suite x every condition, paired (same frames,
identical corrupted inputs), resumable.

    python scripts/run_benchmark.py --suite configs/benchmark/suite_kitti.yaml
    python scripts/run_benchmark.py --suite configs/benchmark/suite_stf.yaml --models lidar_only --conditions clean thermal_drop

Writes
    results/benchmark/<suite>/manifest.json   suite config, corruption registry with physical parameters, frame
                                              list (+ sha256), seed, per-model checkpoint sha256 / training config /
                                              seen-in-training flags, git commit, environment, command
    checkpoints/p10_bench/<suite>/<model>/<condition>.pt   (git-ignored) per-frame FrameEval, AP matches,
                                              per-frame latency, peak VRAM, point counts, reliability weights
A condition that cannot reach a model's inputs (e.g. RGB blur for LiDAR-only) is not run; the
aggregator uses that model's clean result for it and marks it ``not_applicable``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from argus_bev.datasets.benchmark import build_benchmark_dataset  # noqa: E402
from argus_bev.datasets.kitti_lidar import to_device  # noqa: E402
from argus_bev.evaluation.decode import decode_detections  # noqa: E402
from argus_bev.evaluation.kitti_eval import _in_range, evaluate, match_frame, prepare_frame  # noqa: E402
from argus_bev.robustness import benchmark as B  # noqa: E402
from argus_bev.utils.config import set_by_path  # noqa: E402
from argus_bev.training.train_detector import build_model, frame_ids, make_loader  # noqa: E402
from argus_bev.uncertainty.parameterization import UncertaintySpec  # noqa: E402
from argus_bev.utils.device import describe_environment  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402

log = get_logger("run_benchmark")
AP_KEYS = ("3d_moderate_iou0.7", "bev_moderate_iou0.7", "3d_moderate_iou0.5", "3d_easy_iou0.7", "3d_hard_iou0.7")
MATCH_SPECS = {"3d_moderate_iou0.7": ("3d", 0.7, "moderate"), "bev_moderate_iou0.7": ("bev", 0.7, "moderate")}
RAW = REPO_ROOT / "checkpoints/p10_bench"
OUT = REPO_ROOT / "results/benchmark"


def load_suite(path: Path) -> dict[str, Any]:
    s = yaml.safe_load(path.read_text())
    conds: list[str] = []
    for item in s["conditions"]:
        for name in ([item] if isinstance(item, str) else item):
            if name == "clean":
                conds.append("clean")
                continue
            c = B.REGISTRY[name]
            conds += [B.condition_name(c, k) for k in c.levels]
    s["condition_list"] = conds
    return s


def suite_frames(root: Path, cfg: dict, split: str, n: int | None) -> list[str]:
    ids = frame_ids(root, cfg, split, None)
    if not n:
        return ids
    step = max(1, len(ids) // n)
    return ids[::step][:n]


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def git_state() -> dict[str, Any]:
    run = lambda *a: subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    return {"commit": run("rev-parse", "HEAD"), "dirty_files": [ln for ln in run("status", "--porcelain").splitlines() if ln][:200]}


def model_modalities(cfg: dict) -> list[str]:
    return list(cfg["fusion"]["modalities"]) if cfg["model"].get("type") == "fusion" else ["lidar"]


def load_model(run: str, device: torch.device) -> tuple[torch.nn.Module, dict, Path, int]:
    path = REPO_ROOT / "checkpoints" / run / "latest.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ck["config"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck["config"], path, int(ck.get("epoch", 0))


def reliability_weights(model) -> dict[str, float] | None:
    fusion = getattr(model, "fusion", None)
    if fusion is None or getattr(fusion, "reliability", None) is None or not getattr(fusion, "last", None):
        return None
    L = fusion.last
    out = {}
    for k, m in enumerate(L["modalities"]):
        v = L["valid"][m][:, 0]
        out[m] = (float(L["weights"][:, k][v].sum()), int(v.sum()))
    return out


@torch.inference_mode()
def run_condition(model, cfg: dict, root: Path, ids: list[str], cond: str, seed: int, device: torch.device,
                  workers: int) -> dict[str, Any]:
    ds = build_benchmark_dataset(root, ids, cfg, cond, seed)
    d = cfg["decode"]
    x0, y0, _, x1, y1, _ = cfg["detection"]["point_range"]
    spec = UncertaintySpec.from_config(cfg)
    if getattr(model, "fusion", None) is not None and getattr(model.fusion, "reliability", None) is not None:
        model.fusion.store_attention = True
    frames, sigmas, lat, npts, infos = [], [], [], [], []
    wsum: dict[str, list[float]] = {}
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for batch in make_loader(ds, False, 0, 0, workers):
        npts.append(int(batch["num_points"].sum()))
        infos.append(batch.get("corruption_info", [{}])[0])
        batch = to_device(batch, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts = time.perf_counter()
        out = model(batch)
        det = decode_detections(out, model.head_grid, d["score_threshold"], d["top_k"], d["nms_iou"], d["max_detections"],
                                spec=spec if spec.enabled else None)[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat.append((time.perf_counter() - ts) * 1000.0)
        w = reliability_weights(model)
        if w:
            for m, (s, n) in w.items():
                acc = wsum.setdefault(m, [0.0, 0])
                acc[0] += s; acc[1] += n
        fid = batch["frame_id"][0]
        keep = _in_range(det["boxes"].double().cpu(), (x0, y0, x1, y1))
        frame = ds.make_frame(fid)
        fe = prepare_frame(frame, det["boxes"].cpu()[keep], det["scores"].cpu()[keep], cfg["detection"]["classes"][0],
                           (x0, y0, x1, y1), **ds.eval_kwargs(frame))
        frames.append(fe)
        if spec.enabled:
            sigmas.append(det["sigma"].cpu()[keep].numpy())
    wall = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
    ap = {k: v["ap"] for k, v in evaluate(frames, cfg["evaluation"]["iou_thresholds"], int(cfg["evaluation"]["recall_points"])).items()}
    matches = {k: [match_frame(f, *s) for f in frames] for k, s in MATCH_SPECS.items()}
    for f in frames:
        f.__dict__.pop("_iou_cache", None)
    return {"condition": cond, "frames": frames, "matches": matches, "ap": {k: ap[k] for k in AP_KEYS},
            "latency_ms": np.asarray(lat), "peak_vram_mb": peak, "points": np.asarray(npts), "corruption_info": infos,
            "reliability_weight": {m: s / n if n else None for m, (s, n) in wsum.items()} or None,
            "sigma": sigmas if spec.enabled else None, "components": list(spec.components), "wall_s": wall}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", type=Path, required=True)
    ap.add_argument("--models", nargs="*", default=None, help="subset of the suite's model names")
    ap.add_argument("--conditions", nargs="*", default=None, help="subset of conditions (e.g. clean lidar_fov:2)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--frames", type=int, default=None, help="override the suite's frame count (smoke tests)")
    ap.add_argument("--name", default=None, help="override the suite name / output folder (smoke tests)")
    args = ap.parse_args()
    suite = load_suite(args.suite if args.suite.is_absolute() else REPO_ROOT / args.suite)
    if args.frames:
        suite["frames"] = args.frames
    if args.name:
        suite["name"] = args.name
    root = REPO_ROOT / suite["dataset_root"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    conds = args.conditions or suite["condition_list"]
    for c in conds:
        B.parse_condition(c)
    models = [m for m in suite["models"] if not args.models or m["name"] in args.models]
    out_dir = OUT / suite["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    man_path = out_dir / "manifest.json"
    manifest = json.loads(man_path.read_text()) if man_path.is_file() else {}
    manifest.update({"suite": {k: v for k, v in suite.items() if k != "condition_list"}, "suite_file": str(args.suite),
                     "conditions": suite["condition_list"], "corruptions": B.registry_table(),
                     "seed_scheme": "numpy default_rng([seed, crc32(frame_id), corruption stream, part])",
                     "environment": describe_environment(), "git": git_state(),
                     "command": " ".join([Path(sys.executable).name] + sys.argv)})
    manifest.setdefault("models", {})
    ids = None
    for m in models:
        run_dir = RAW / suite["name"] / m["name"]
        ck_path = REPO_ROOT / "checkpoints" / m["run"] / "latest.pt"
        if not ck_path.is_file():
            log.warning("skip %s: %s missing", m["name"], ck_path)
            continue
        model, cfg, path, epoch = load_model(m["run"], device)
        for key, val in (suite.get("overrides") or {}).items():       # Phase 12: e.g. evaluate KITTI models on AV2
            set_by_path(cfg, key, val)
        mods = model_modalities(cfg)
        if ids is None:
            ids = suite_frames(root, cfg, suite["split"], suite.get("frames"))
            manifest["frames"] = {"n": len(ids), "ids": ids, "sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
                                  "selection": f"every k-th '{suite['split']}' frame, k = len // {suite.get('frames')}" if suite.get("frames") else "all"}
        rob = (cfg.get("robustness") or {}).get("train")
        thermal_drop = float((cfg.get("fusion") or {}).get("thermal_dropout", 0.0))
        manifest["models"][m["name"]] = {
            "run": m["run"], "label": m["label"], "checkpoint": str(path.relative_to(REPO_ROOT)), "sha256": sha256(path),
            "epoch": epoch, "modalities": mods, "fusion_type": (cfg.get("fusion") or {}).get("type"),
            "training_degradation": rob, "training_thermal_dropout": thermal_drop,
            "seen_in_training": {c: B.seen_in_training(c, rob) or (c in ("thermal_drop", "thermal_missing:1", "thermal_missing:2",
                                                                         "thermal_missing:3") and thermal_drop > 0) for c in suite["condition_list"]},
            "not_applicable": [c for c in suite["condition_list"] if not B.applies_to(c, mods)]}
        man_path.write_text(json.dumps(manifest, indent=1))
        for cond in conds:
            if not B.applies_to(cond, mods):
                continue
            out = run_dir / f"{cond.replace(':', '_')}.pt"
            if out.is_file() and not args.overwrite:
                continue
            r = run_condition(model, cfg, root, ids, cond, int(suite["seed"]), device, args.workers)
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(r, out)
            w = r["reliability_weight"]
            log.info("%-20s %-22s 3D %.2f BEV %.2f | %.1f ms (median) | peak %s MB | pts %d%s (%.0f s)", m["name"], cond,
                     r["ap"]["3d_moderate_iou0.7"], r["ap"]["bev_moderate_iou0.7"], float(np.median(r["latency_ms"])),
                     f"{r['peak_vram_mb']:.0f}" if r["peak_vram_mb"] else "-", int(np.mean(r["points"])),
                     "" if not w else " | w " + " ".join(f"{k}={v:.2f}" for k, v in w.items() if v is not None), r["wall_s"])
        del model
        torch.cuda.empty_cache()
    man_path.write_text(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
