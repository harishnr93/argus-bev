#!/usr/bin/env python
"""Phase 11 compute profile on the GTX 1650 Ti (run with the GPU otherwise idle).

    python scripts/profile_phase11.py stages  --runs p10_lidar_only p7_reliability_dropout ...   # per-stage latency, FP32 + FP16
    python scripts/profile_phase11.py train   --runs ...                                         # training step time + memory
    python scripts/profile_phase11.py scaling                                                    # configurations vs the 4 GB limit
    python scripts/profile_phase11.py cache   --runs p7_reliability_dropout                      # frozen encoder: online vs cached

stages   real val frames (first N of the fixed split), batch 1, inference_mode. CUDA events around the model's own
         modules: LiDAR pillar encoder (pfn + scatter), LiDAR BEV backbone, RGB encoder (frozen ResNet-18 to layer2),
         depth / thermal encoders, camera BEV projection (lifting + aggregation + cue maps, encoders excluded),
         fusion (concat / attention / reliability attention), detection head, decoding + NMS; plus the host->device copy.
         End-to-end latency (median / p90), peak allocated and reserved VRAM, parameters (registered + frozen encoder).
train    real training samples (augmentation and degradation on), 5 warm-up + N timed optimizer steps: median step time
         (forward + loss + backward + clip + step, batch on the GPU), data-loading time per sample, peak VRAM.
scaling  randomly initialised models (accuracy not needed) of larger / smaller configurations: one training step and
         inference; a configuration that does not fit into 4 GB is recorded with the OOM and the reason, then reduced.
cache    the same model with ResNet-18 features computed online vs loaded from the Phase 3 feature cache (clean images):
         latency and the max. difference of features and detections.
-> results/evaluation/profile_<mode>.json
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from argus_bev.datasets.kitti_lidar import collate, to_device  # noqa: E402
from argus_bev.evaluation.decode import decode_detections  # noqa: E402
from argus_bev.training.train_detector import Trainer, build_dataset, dataset_name, frame_ids  # noqa: E402
from argus_bev.utils.config import set_by_path  # noqa: E402
from argus_bev.utils.device import describe_environment  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402
from argus_bev.utils.profiling import release_cuda_memory  # noqa: E402

log = get_logger("profile_phase11")
OUT = REPO_ROOT / "results" / "evaluation"
DEV = torch.device("cuda")


def root_for(cfg) -> Path:
    return REPO_ROOT / ("data/seeingthroughfog_native" if dataset_name(cfg) == "stf" else "data/kitti_native/object")


def load(run: str, overrides: dict | None = None):
    ck = torch.load(REPO_ROOT / "checkpoints" / run / "latest.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    for k, v in (overrides or {}).items():
        set_by_path(cfg, k, v)
    root = root_for(cfg)
    ids = frame_ids(root, cfg, "val", None)
    tr = Trainer(cfg, root, REPO_ROOT / "checkpoints" / "p11_eval" / "_trainer", DEV, ids[:1], ids[:1])
    tr.model.load_state_dict(ck["model"])
    return tr, cfg, root, ids


class StageTimer:
    """CUDA-event timing of named stages (module forward hooks or wrapped bound methods); nested stages allowed."""

    def __init__(self) -> None:
        self.events: dict[str, list] = {}
        self.handles = []

    def _start(self, name):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        self.events.setdefault(name, []).append([e, None])

    def _end(self, name):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        self.events[name][-1][1] = e

    def module(self, mod, name):
        if mod is None:
            return
        self.handles.append(mod.register_forward_pre_hook(lambda *_: self._start(name)))
        self.handles.append(mod.register_forward_hook(lambda *_: self._end(name)))

    def method(self, obj, attr, name):
        fn = getattr(obj, attr)

        def wrapped(*a, **k):
            self._start(name)
            r = fn(*a, **k)
            self._end(name)
            return r
        setattr(obj, attr, wrapped)

    def reset(self):
        self.events = {}

    def collect(self) -> dict[str, float]:
        torch.cuda.synchronize(DEV)
        return {k: sum(s.elapsed_time(e) for s, e in v if e is not None) for k, v in self.events.items()}


def params(model) -> dict[str, int]:
    reg = sum(p.numel() for p in model.parameters())
    frozen = sum(p.numel() for enc in getattr(model, "_rgb_encoder", []) for p in enc.parameters())
    return {"registered": reg, "frozen_rgb_encoder": frozen, "total": reg + frozen,
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}


def stages(run: str, n: int, fp16: bool) -> dict:
    tr, cfg, root, ids = load(run)
    model = tr.model.eval()
    ds = build_dataset(root, ids[:n + 5], cfg, False, 0)
    samples = [ds[i] for i in range(len(ds))]
    timer = StageTimer()
    timer.module(model.pfn, "lidar_pillar_encoder")
    timer.module(model.backbone, "lidar_bev_backbone")
    if hasattr(model, "camera_bev"):
        timer.method(model, "camera_bev", "_camera_bev_total")
        timer.method(model, "rgb_features", "rgb_encoder")
    timer.module(getattr(model, "depth_encoder", None), "depth_encoder")
    if hasattr(model, "thermal_bev"):
        timer.method(model, "thermal_bev", "_thermal_bev_total")
    timer.module(getattr(model, "thermal_encoder", None), "thermal_encoder")
    timer.module(getattr(model, "fusion", None), "fusion")
    timer.module(model.head, "detection_head")
    d = cfg["decode"]
    per, e2e = [], []
    torch.cuda.synchronize(DEV)
    torch.cuda.reset_peak_memory_stats(DEV)
    with torch.inference_mode():
        for i, s in enumerate(samples):
            timer.reset()
            c0, c1, c2, c3 = (torch.cuda.Event(enable_timing=True) for _ in range(4))
            cpu_batch = collate([s])
            c0.record()
            batch = to_device(cpu_batch, DEV)
            c1.record()
            with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                out = model(batch)
            c2.record()
            decode_detections(out, model.head_grid, d["score_threshold"], d["top_k"], d["nms_iou"], d["max_detections"])
            c3.record()
            st = timer.collect()
            st["host_to_device_copy"] = c0.elapsed_time(c1)
            st["decode_nms"] = c2.elapsed_time(c3)
            st["model_forward"] = c1.elapsed_time(c2)
            if "_camera_bev_total" in st:
                st["camera_bev_projection"] = st.pop("_camera_bev_total") - st.get("rgb_encoder", 0) - st.get("depth_encoder", 0)
            if "_thermal_bev_total" in st:
                st["thermal_bev_projection"] = st.pop("_thermal_bev_total") - st.get("thermal_encoder", 0)
            if i >= 5:
                per.append(st)
                e2e.append(c0.elapsed_time(c3))
    keys = sorted({k for p in per for k in p})
    res = {"run": run, "precision": "fp16 autocast" if fp16 else "fp32", "frames": len(per),
           "stages_ms_median": {k: float(np.median([p.get(k, 0.0) for p in per])) for k in keys},
           "end_to_end_ms": {"median": float(np.median(e2e)), "p90": float(np.percentile(e2e, 90)), "mean": float(np.mean(e2e))},
           "peak_allocated_mb": torch.cuda.max_memory_allocated(DEV) / 2**20,
           "peak_reserved_mb": torch.cuda.max_memory_reserved(DEV) / 2**20, "parameters": params(model),
           "bev_hw": list(model.head_grid.shape_hw), "embed_channels": cfg.get("fusion", {}).get("embed_channels"),
           "window": cfg.get("fusion", {}).get("attention", {}).get("window")}
    log.info("%-30s %-5s e2e %.1f ms | %s | peak %.0f/%.0f MB", run, "fp16" if fp16 else "fp32", res["end_to_end_ms"]["median"],
             " ".join(f"{k}={v:.1f}" for k, v in res["stages_ms_median"].items()), res["peak_allocated_mb"], res["peak_reserved_mb"])
    del model, tr
    release_cuda_memory()
    return res


def train_profile(run: str | None, n: int, cfg_override: dict | None = None, base_run: str | None = None, init: bool = True) -> dict:
    src = run or base_run
    ck = torch.load(REPO_ROOT / "checkpoints" / src / "latest.pt", map_location="cpu", weights_only=False)
    cfg = copy.deepcopy(ck["config"])
    for k, v in (cfg_override or {}).items():
        set_by_path(cfg, k, v)
    root = root_for(cfg)
    ids = frame_ids(root, cfg, "train", None)[: n + 8]
    release_cuda_memory()
    torch.cuda.reset_peak_memory_stats(DEV)
    out = {"run": run or f"{base_run}+{cfg_override}", "overrides": cfg_override or {}}
    try:
        tr = Trainer(cfg, root, REPO_ROOT / "checkpoints" / "p11_eval" / "_trainer", DEV, ids, ids[:1])
        if init and run:
            tr.model.load_state_dict(ck["model"])
        tr.model.train()
        ds = tr.train_ds
        ds.set_epoch(0)
        step, data = [], []
        for i in range(len(ids)):
            t0 = time.perf_counter()
            batch = collate([ds[i]])
            data.append((time.perf_counter() - t0) * 1e3)
            torch.cuda.synchronize(DEV)
            t1 = time.perf_counter()
            batch = to_device(batch, DEV)
            losses = tr._loss(batch)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(tr.model.parameters(), 10.0)
            tr.optimizer.step()
            tr.optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize(DEV)
            if i >= 5:
                step.append((time.perf_counter() - t1) * 1e3)
        out |= {"status": "ok", "steps": len(step), "step_ms_median": float(np.median(step)), "step_ms_p90": float(np.percentile(step, 90)),
                "data_ms_per_sample_median": float(np.median(data)),
                "peak_allocated_mb": torch.cuda.max_memory_allocated(DEV) / 2**20, "peak_reserved_mb": torch.cuda.max_memory_reserved(DEV) / 2**20,
                "parameters": params(tr.model), "bev_hw": list(tr.model.head_grid.shape_hw)}
        del tr
    except torch.OutOfMemoryError as e:
        out |= {"status": "oom", "error": str(e).splitlines()[0][:300],
                "peak_allocated_mb": torch.cuda.max_memory_allocated(DEV) / 2**20, "peak_reserved_mb": torch.cuda.max_memory_reserved(DEV) / 2**20}
    release_cuda_memory()
    log.info("train %-60s %s", out["run"][:60], {k: (round(v, 1) if isinstance(v, float) else v) for k, v in out.items()
                                                 if k in ("status", "step_ms_median", "data_ms_per_sample_median", "peak_allocated_mb", "peak_reserved_mb")})
    return out


SCALING = [
    # (name, overrides on p7_reliability_dropout, reason)
    ("default_128x128_E32_w4", {}, "Phase 7 / 11 default"),
    ("E64", {"fusion.embed_channels": 64}, "larger fusion embedding"),
    ("window8", {"fusion.attention.window": 8}, "larger attention window"),
    ("window16", {"fusion.attention.window": 16}, "much larger attention window"),
    ("bev256_pillar0.08", {"detection.pillar_size": 0.08, "detection.max_pillars": 40000}, "4x more BEV cells (256 x 256)"),
    ("bev256_E64_w8", {"detection.pillar_size": 0.08, "detection.max_pillars": 40000, "fusion.embed_channels": 64,
                       "fusion.attention.window": 8}, "256 x 256 BEV, E 64, window 8 (largest)"),
    # 80 m x 80 m at 0.32 m gives 250 x 250 cells, which the backbone (stride 4 + upsampling) cannot round-trip
    # (250 -> 252, size mismatch); reduced to the nearest valid grid: 81.92 m x 81.92 m = 256 x 256 cells
    ("range82m_bev256", {"detection.point_range": [0.0, -40.96, -3.0, 81.92, 40.96, 1.0], "detection.max_pillars": 40000},
     "long range 81.92 m x 81.92 m at 0.32 m cells (256 x 256); 80 m (250 cells) is not stride-compatible"),
    ("bev64_pillar0.32", {"detection.pillar_size": 0.32, "detection.max_points_per_pillar": 200}, "reduced BEV (64 x 64)"),
    ("E16", {"fusion.embed_channels": 16}, "smaller fusion embedding"),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["stages", "train", "scaling", "cache"])
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    rep = {"device": describe_environment(), "mode": args.mode, "results": []}
    if args.mode == "stages":
        for r in args.runs:
            for fp16 in (False, True):
                rep["results"].append(stages(r, args.frames, fp16))
    elif args.mode == "train":
        for r in args.runs:
            rep["results"].append(train_profile(r, args.steps))
    elif args.mode == "scaling":
        for name, ov, why in SCALING:
            try:
                r = train_profile(None, 12, ov, base_run="p7_reliability_dropout", init=False)
            except Exception as e:                       # record and continue: one bad config must not drop the rest
                log.error("scaling %s failed: %s", name, e)
                r = {"status": "error", "error": f"{type(e).__name__}: {e}"}
                release_cuda_memory()
            r |= {"name": name, "reason": why}
            rep["results"].append(r)
    elif args.mode == "cache":
        for r in args.runs:
            rep["results"].append(cache_compare(r, args.frames))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"profile_{args.mode}{args.tag}.json"
    old = json.loads(path.read_text()) if path.is_file() else {"results": []}
    keep = [x for x in old["results"] if (x.get("run"), x.get("precision"), x.get("name")) not in
            {(y.get("run"), y.get("precision"), y.get("name")) for y in rep["results"]}]
    rep["results"] = keep + rep["results"]
    path.write_text(json.dumps(rep, indent=1, default=float))
    log.info("wrote %s", path)
    return 0


def cache_compare(run: str, n: int) -> dict:
    """Online frozen ResNet-18 vs the Phase 3 feature cache on clean val frames (identical weights / preprocessing)."""
    res = {"run": run}
    outs = {}
    for mode, ov in (("online", {}), ("cached", {"fusion.online_rgb": False})):
        tr, cfg, root, ids = load(run, ov)
        model = tr.model.eval()
        ds = build_dataset(root, ids[:n + 5], cfg, False, 0)
        lat, dl, feats, boxes = [], [], [], []
        d = cfg["decode"]
        with torch.inference_mode():
            for i in range(len(ds)):
                t0 = time.perf_counter()
                s = ds[i]
                dl.append((time.perf_counter() - t0) * 1e3)
                batch = to_device(collate([s]), DEV)
                torch.cuda.synchronize(DEV)
                t1 = time.perf_counter()
                out = model(batch)
                det = decode_detections(out, model.head_grid, d["score_threshold"], d["top_k"], d["nms_iou"], d["max_detections"])[0]
                torch.cuda.synchronize(DEV)
                if i >= 5:
                    lat.append((time.perf_counter() - t1) * 1e3)
                if i < 20:
                    feats.append(model.rgb_features(batch).cpu())
                    boxes.append((det["boxes"].cpu(), det["scores"].cpu()))
        outs[mode] = (feats, boxes)
        res[mode] = {"gpu_ms_median": float(np.median(lat)), "data_ms_per_sample_median": float(np.median(dl)),
                     "peak_allocated_mb": torch.cuda.max_memory_allocated(DEV) / 2**20}
        del model, tr
        release_cuda_memory()
        torch.cuda.reset_peak_memory_stats(DEV)
    fa, fb = outs["online"][0], outs["cached"][0]
    res["feature_max_abs_diff"] = float(max((a - b).abs().max() for a, b in zip(fa, fb)))
    res["feature_rel_rms_diff"] = float(np.mean([float((a - b).pow(2).mean().sqrt() / a.pow(2).mean().sqrt()) for a, b in zip(fa, fb)]))
    same = [len(a[0]) == len(b[0]) and (len(a[0]) == 0 or float((a[0] - b[0]).abs().max()) < 0.05) for a, b in zip(outs["online"][1], outs["cached"][1])]
    res["frames_with_identical_detections_5cm"] = f"{sum(same)}/{len(same)}"
    log.info("cache %s: %s", run, res)
    return res


if __name__ == "__main__":
    raise SystemExit(main())
