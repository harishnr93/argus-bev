#!/usr/bin/env python
"""Phase 9: run trained models on the full KITTI val split, clean and under LiDAR corruption, and store
everything the uncertainty analysis needs.

    python scripts/evaluate_uncertainty.py                                  # all Phase 9 runs x all conditions
    python scripts/evaluate_uncertainty.py --runs p9_nll_xyz --conditions clean lidar_jitter:3

Per (run, condition): checkpoints/p9_eval/<run>/<condition>.pt (git-ignored) holding the AP evaluator's
per-frame data (FrameEval: in-range detections, GT with difficulty fields), the per-detection predicted
sigma (aligned with FrameEval.det_boxes) and AP|R40; plus results/uncertainty/ap_<run>.json (AP only).
Identical inputs for every model: corruption noise is seeded by (seed, frame index).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from argus_bev.datasets.kitti_lidar import collate, to_device  # noqa: E402
from argus_bev.datasets.kitti_lidar_corrupted import KittiLidarCorrupted  # noqa: E402
from argus_bev.evaluation.kitti_eval import _in_range, evaluate, prepare_frame  # noqa: E402
from argus_bev.training.train_detector import build_model, frame_ids, make_loader  # noqa: E402
from argus_bev.uncertainty.parameterization import UncertaintySpec  # noqa: E402
from argus_bev.evaluation.decode import decode_detections  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402

log = get_logger("evaluate_uncertainty")
RUNS = ["p9_l1_baseline", "p9_nll_xyz", "p9_nll_xyz_beta", "p9_nll_full", "p9_l1_nb", "p9_nll_xyz_nb", "p9_nll_full_nb"]
CONDITIONS = ["clean", "lidar_dropout:1", "lidar_dropout:2", "lidar_dropout:3",
              "lidar_jitter:1", "lidar_jitter:2", "lidar_jitter:3"]
OUT_RAW = REPO_ROOT / "checkpoints/p9_eval"


def load_run(run: str, device: torch.device) -> tuple[torch.nn.Module, dict]:
    ck = torch.load(REPO_ROOT / "checkpoints" / run / "latest.pt", map_location="cpu", weights_only=False)
    model = build_model(ck["config"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck["config"]


@torch.inference_mode()
def run_condition(model: torch.nn.Module, cfg: dict, root: Path, ids: list[str], condition: str,
                  device: torch.device, workers: int = 3) -> dict:
    spec = UncertaintySpec.from_config(cfg)
    ds = KittiLidarCorrupted(root, ids, cfg, train=False, seed=int(cfg["experiment"]["seed"]), condition=condition)
    d = cfg["decode"]
    x0, y0, _, x1, y1, _ = cfg["detection"]["point_range"]
    frames, sigmas, t0 = [], [], time.perf_counter()
    for batch in make_loader(ds, False, 0, 0, workers):
        batch = to_device(batch, device)
        out = model(batch)
        det = decode_detections(out, model.head_grid, d["score_threshold"], d["top_k"], d["nms_iou"], d["max_detections"], spec=spec)[0]
        keep = _in_range(det["boxes"].double().cpu(), (x0, y0, x1, y1))
        frame = ds.make_frame(batch["frame_id"][0])
        fe = prepare_frame(frame, det["boxes"].cpu()[keep], det["scores"].cpu()[keep], cfg["detection"]["classes"][0], (x0, y0, x1, y1))
        assert fe.det_boxes.shape[0] == int(keep.sum())
        frames.append(fe)
        sigmas.append(det["sigma"].cpu()[keep].numpy() if "sigma" in det else np.zeros((int(keep.sum()), 0)))
    ap = {k: v["ap"] for k, v in evaluate(frames, cfg["evaluation"]["iou_thresholds"], int(cfg["evaluation"]["recall_points"])).items()}
    return {"frames": frames, "sigma": sigmas, "components": list(spec.components), "ap": ap,
            "condition": condition, "wall_s": time.perf_counter() - t0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=RUNS)
    ap.add_argument("--conditions", nargs="*", default=CONDITIONS)
    ap.add_argument("--root", type=Path, default=REPO_ROOT / "data/kitti_native/object")
    ap.add_argument("--val-limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for run in args.runs:
        if not (REPO_ROOT / "checkpoints" / run / "latest.pt").is_file():
            log.warning("skip %s: no checkpoint", run)
            continue
        model, cfg = load_run(run, device)
        ids = frame_ids(args.root, cfg, "val", args.val_limit)
        summary_path = REPO_ROOT / "results/uncertainty" / f"ap_{run}.json"
        summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
        for cond in args.conditions:
            out = OUT_RAW / run / f"{cond.replace(':', '_')}.pt"
            if out.is_file() and not args.overwrite:
                log.info("%s %s: exists", run, cond)
                continue
            r = run_condition(model, cfg, args.root, ids, cond, device)
            out.parent.mkdir(parents=True, exist_ok=True)
            for f in r["frames"]:
                f.__dict__.pop("_iou_cache", None)
            torch.save(r, out)
            summary[cond] = {"ap": r["ap"], "n_frames": len(ids), "wall_s": r["wall_s"]}
            log.info("%-18s %-16s 3D mod %.2f  BEV mod %.2f  (%.0f s)", run, cond, r["ap"]["3d_moderate_iou0.7"],
                     r["ap"]["bev_moderate_iou0.7"], r["wall_s"])
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=1))
        del model
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
