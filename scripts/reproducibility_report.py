#!/usr/bin/env python
"""Phase 12: one machine-readable record of everything needed to reproduce the reported results.

    python scripts/reproducibility_report.py            # -> results/metrics/phase_12/reproducibility.{json,md}

Records: hardware, OS, Python / PyTorch / CUDA / cuDNN versions, key package versions, git state, split files
(frame count + SHA-256), and for every reported checkpoint: SHA-256, seed, epochs trained, best epoch, git commit at
training time, training hyper-parameters, model / BEV configuration, parameter count, AMP decision. Checkpoints that
do not exist are listed as "not trained". Nothing is executed on the GPU.
"""

from __future__ import annotations

import hashlib
import json
import sys
from importlib import metadata
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from argus_bev.utils.device import describe_environment  # noqa: E402
from argus_bev.utils.metadata import git_revision  # noqa: E402

OUT = REPO / "results" / "metrics" / "phase_12"
RUNS = {  # reported checkpoints (README / docs/experiments.md)
    "p10_lidar_only": "KITTI LiDAR-only reference (Phase 10/11)",
    "p11_rd_nll_nb": "KITTI final model (Phase 11)",
    "p12_start_32m": "KITTI Phase 12 recommended starting configuration (32 m)",
    "stf_lidar_thermal_reliability": "Seeing Through Fog LiDAR + thermal (Phase 8)",
    "av2_lidar_only_ft": "Argoverse 2 (py123d) LiDAR-only fine-tuned",
    "av2_rd_nll_nb_ft": "Argoverse 2 (py123d) final model fine-tuned",
}
PACKAGES = ["torch", "torchvision", "numpy", "opencv-python", "opencv-python-headless", "scipy", "matplotlib", "PyYAML",
            "Pillow", "pytest"]
SPLITS = ["kitti_drive_seed42_train", "kitti_drive_seed42_val", "av2_subset_train", "av2_subset_val"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def pkg(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def checkpoint_record(run: str) -> dict:
    p = REPO / "checkpoints" / run / "latest.pt"
    if not p.is_file():
        return {"status": "not trained", "path": str(p.relative_to(REPO))}
    ck = torch.load(p, map_location="cpu", weights_only=False)
    c = ck["config"]
    n = sum(v.numel() for k, v in ck["model"].items() if v.is_floating_point() and "running_" not in k)
    det, fus = c.get("detection", {}), c.get("fusion", {})
    tr = c.get("train", {})
    md = ck.get("metadata", {})
    return {
        "status": "trained", "path": str(p.relative_to(REPO)), "sha256": sha256(p),
        "seed": c["experiment"].get("seed"), "epochs_trained": ck["epoch"], "epochs_planned": tr.get("epochs"),
        "best_epoch_val_subset": ck.get("best_epoch"), "best_val_3d_moderate_own_evaluator": ck.get("best"),
        "trained_at_utc": md.get("timestamp_utc"), "git_at_training": md.get("git"),
        "amp_decision": ck.get("amp_decision"),
        "hyperparameters": {k: tr.get(k) for k in ("epochs", "lr", "weight_decay", "grad_accumulation_steps",
                                                   "grad_clip_norm", "warmup_fraction", "init_from", "augment", "val_limit")},
        "batch_size": c["runtime"].get("batch_size"), "amp_setting": c["runtime"].get("amp"),
        "dataset": {"split_name": c.get("paths", {}).get("split_name"), "classes": det.get("classes")},
        "bev": {"point_range": det.get("point_range"), "pillar_size": det.get("pillar_size"),
                "max_points_per_pillar": det.get("max_points_per_pillar"), "max_pillars": det.get("max_pillars")},
        "fusion": {k: fus.get(k) for k in ("type", "modalities", "embed_channels", "out_channels", "attention",
                                           "max_depth", "depth_channels")} if fus else None,
        "modality_dropout": c.get("robustness", {}).get("train", {}).get("modality_dropout"),
        "uncertainty": c.get("uncertainty"),
        "state_dict_float_values": n,
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    env = describe_environment()
    rec = {
        "environment": env, "git": git_revision(REPO),
        "packages": {p: v for p in PACKAGES if (v := pkg(p))},
        "determinism": "seeded (python, numpy, torch, CUDA; per-sample corruption seeds keyed by frame id); "
                       "experiment.deterministic false: CUDA scatter/index ops are non-deterministic - reruns agree to "
                       "within run-to-run noise, not bit-exactly",
        "splits": {}, "checkpoints": {},
    }
    for s in SPLITS:
        p = REPO / "configs" / "splits" / f"{s}.txt"
        if p.is_file():
            ids = p.read_text().split()
            rec["splits"][s] = {"frames": len(ids), "sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
                                "file": str(p.relative_to(REPO))}
        else:
            rec["splits"][s] = "missing"
    for run, desc in RUNS.items():
        rec["checkpoints"][run] = {"description": desc, **checkpoint_record(run)}
    (OUT / "reproducibility.json").write_text(json.dumps(rec, indent=1, default=str))

    md = ["# Reproducibility record (generated by scripts/reproducibility_report.py)", "",
          f"- Hardware: {env.get('gpu_name')} ({env.get('gpu_total_mb')} MB, CC {env.get('gpu_compute_capability')}), "
          f"{env.get('platform')}",
          f"- Python {env.get('python')}, PyTorch {env.get('torch')} (CUDA build {env.get('torch_cuda_build')}, cuDNN {env.get('cudnn')})",
          "- Packages: " + ", ".join(f"{k} {v}" for k, v in rec["packages"].items()),
          f"- Git: {rec['git'].get('commit')} (dirty: {rec['git'].get('dirty')})", "",
          "| split | frames | SHA-256 of the frame list |", "|---|---|---|"]
    for s, v in rec["splits"].items():
        md.append(f"| {s} | {v['frames']} | `{v['sha256'][:16]}…` |" if isinstance(v, dict) else f"| {s} | missing | |")
    md += ["", "| run | seed | epochs | lr | wd | accum | clip | AMP | BEV range | checkpoint SHA-256 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for run, v in rec["checkpoints"].items():
        if v["status"] != "trained":
            md.append(f"| {run} | – | not trained | | | | | | | |")
            continue
        h, amp = v["hyperparameters"], v.get("amp_decision") or {"resolved": v["amp_setting"]}
        md.append(f"| {run} | {v['seed']} | {v['epochs_trained']}/{h['epochs']} | {h['lr']} | {h['weight_decay']} | "
                  f"{h['grad_accumulation_steps']} | {h['grad_clip_norm']} | {amp.get('resolved')} | "
                  f"{v['bev']['point_range']} | `{v['sha256'][:16]}…` |")
    (OUT / "reproducibility.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
