#!/usr/bin/env python
"""Evaluate a trained pillar detector on the full val split and measure inference cost per stage.

Outputs in results/detection/<run>/: eval_<checkpoint>.json (AP|R40 for BEV/3D x easy/moderate/hard
x IoU 0.7/0.5, per-stage latency, peak GPU memory), predictions_<checkpoint>.npz and
pr_curves_<checkpoint>.png (each run writes only into its own folder).

    python scripts/evaluate_detector.py --checkpoint checkpoints/pillars_car_r46/best.pt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from argus_bev.datasets.kitti_lidar import collate, to_device  # noqa: E402
from argus_bev.evaluation.decode import decode_detections  # noqa: E402
from argus_bev.training.train_detector import Trainer, build_dataset, frame_ids  # noqa: E402
from argus_bev.utils.config import set_by_path  # noqa: E402
from argus_bev.utils.device import apply_vram_budget, describe_environment, select_device  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402
from argus_bev.utils.metadata import build_run_metadata, write_json  # noqa: E402

log = get_logger("evaluate_detector")


def stage_latency(trainer: Trainer, ids: list[str], n: int = 50) -> dict[str, float]:
    """Median per-stage latency on ``n`` val frames: CPU preprocessing, GPU forward, decode + NMS."""
    ds = build_dataset(trainer.root, ids[:n], trainer.cfg, False, 0)
    d = trainer.cfg["decode"]
    model, dev = trainer.model.eval(), trainer.device
    prep, fwd, dec = [], [], []
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)
    with torch.inference_mode():
        for i in range(len(ds)):
            t0 = time.perf_counter()
            batch = to_device(collate([ds[i]]), dev)
            sync(); t1 = time.perf_counter()
            out = model(batch)
            sync(); t2 = time.perf_counter()
            decode_detections(out, model.head_grid, d["score_threshold"], d["top_k"], d["nms_iou"], d["max_detections"])
            sync(); t3 = time.perf_counter()
            if i:                                            # first frame = warm-up
                prep.append(t1 - t0); fwd.append(t2 - t1); dec.append(t3 - t2)
    med = lambda v: float(np.median(v) * 1e3)  # noqa: E731
    return {"frames": len(prep), "preprocess_cpu_ms": med(prep), "forward_gpu_ms": med(fwd), "decode_nms_ms": med(dec),
            "total_ms": med(np.array(prep) + np.array(fwd) + np.array(dec))}


def plot_pr(ap_details: dict, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    levels = np.linspace(1 / 40, 1, 40)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, kind in zip(axes, ("bev", "3d")):
        for diff, c in zip(("easy", "moderate", "hard"), ("#2ca25f", "#2c7fb8", "#c0392b")):
            for thr, ls in ((0.7, "-"), (0.5, "--")):
                r = ap_details[f"{kind}_{diff}_iou{thr}"]
                if "precision_at_levels" in r:
                    ax.plot(levels, r["precision_at_levels"], ls, color=c, label=f"{diff} IoU {thr}: {r['ap']:.1f}")
        ax.set(xlabel="recall", ylabel="interpolated precision", title=f"{kind.upper()} AP|R40 (Car)", xlim=(0, 1), ylim=(0, 1.02))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower left")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    log.info("wrote %s", path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--root", default=str(REPO_ROOT / "data/kitti/object"))
    ap.add_argument("--val-limit", type=int, default=None)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--split", default="val", help="config split to evaluate (val / test)")
    ap.add_argument("--stf-splits", nargs="*", default=None,
                    help="STF: evaluate on these split files instead (e.g. dense_fog_day dense_fog_night)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override the checkpoint config, e.g. fusion.drop_thermal=true")
    ap.add_argument("--tag", default=None, help="suffix for the output file names")
    args = ap.parse_args()

    ck_path = Path(args.checkpoint)
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    for item in args.set:
        key, _, raw = item.partition("=")
        set_by_path(cfg, key.strip(), yaml.safe_load(raw))
    split = args.split
    if args.stf_splits:
        cfg["dataset"]["splits"]["eval"] = list(args.stf_splits)
        split = "eval"
    device = select_device(args.device)
    apply_vram_budget(device, cfg["runtime"]["vram_budget_mb"])
    root = Path(args.root)
    val_ids = frame_ids(root, cfg, split, args.val_limit)
    trainer = Trainer(cfg, root, ck_path.parent, device, val_ids[:1], val_ids)
    trainer.model.load_state_dict(ck["model"])
    log.info("evaluating %s (epoch %d) on %d val frames", ck_path, ck["epoch"] - 1, len(val_ids))
    t0 = time.perf_counter()
    res = trainer.validate(collect=True)
    wall = time.perf_counter() - t0
    preds = res.pop("predictions")
    out_dir = Path(args.out_dir or REPO_ROOT / "results/detection" / cfg["experiment"]["name"])
    name = ck_path.stem + (f"_{args.tag}" if args.tag else "")
    report = {"checkpoint": str(ck_path), "epoch": ck["epoch"] - 1, "val_frames": len(val_ids),
              "split": args.stf_splits or split, "overrides": args.set, "eval_wall_s": wall,
              "ap": res["ap"], "ap_details": res["ap_details"], "val_loss": res["val_loss"],
              "latency_full_pipeline_ms_median": res["val_latency_ms_median"], "peak_alloc_mb": res["val_peak_alloc_mb"],
              "stages": stage_latency(trainer, val_ids), "device": describe_environment(),
              "config": cfg, "metadata": build_run_metadata(None, REPO_ROOT)}
    write_json(report, out_dir / f"eval_{name}.json")
    np.savez_compressed(out_dir / f"predictions_{name}.npz",
                        **{f"{fid}/{k}": v for fid, p in preds.items() for k, v in p.items()})
    for k in ("3d_easy_iou0.7", "3d_moderate_iou0.7", "3d_hard_iou0.7", "bev_moderate_iou0.7", "3d_moderate_iou0.5"):
        log.info("%-22s %.2f", k, res["ap"][k])
    log.info("stages: %s", report["stages"])
    plot_pr(res["ap_details"], out_dir / f"pr_curves_{name}.png",
            f"{cfg['experiment']['name']} ({name}, epoch {ck['epoch'] - 1}) on {len(val_ids)} val frames; KITTI-style, reduced range")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
