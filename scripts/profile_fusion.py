#!/usr/bin/env python
"""Profile the Phase 5 fusion variants: latency, peak VRAM, lifting cost, cache size, alignment check.

  * train step (forward + backward + AdamW) and inference (forward + decode/NMS) per variant,
    embed E = 32 and (separately) E = 64, on the real frame with the most pillars, after warm-up;
  * camera lifting alone (pixels -> 3D -> BEV mean) and its sample / cell counts;
  * cache bytes per frame needed by fusion training, and the projection for all training frames;
  * augmentation alignment: share of stereo-observed BEV cells that also hold LiDAR points, with the
    augmentation-consistent camera transform vs a control that omits the augmentation matrix.

    python scripts/profile_fusion.py --root data/kitti_native/object
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from argus_bev.bev.feature_aggregation import aggregate_points  # noqa: E402
from argus_bev.bev.image_to_bev import lift_valid_pixels  # noqa: E402
from argus_bev.datasets.kitti import KittiFrame  # noqa: E402
from argus_bev.datasets.kitti_fusion import KittiFusionDetection  # noqa: E402
from argus_bev.datasets.kitti_lidar import FOV_CACHE_DIR, collate, to_device  # noqa: E402
from argus_bev.evaluation.decode import decode_detections  # noqa: E402
from argus_bev.losses.detection import detection_loss  # noqa: E402
from argus_bev.models.fusion_detector import FusionDetector  # noqa: E402
from argus_bev.training.train_detector import frame_ids  # noqa: E402
from argus_bev.utils.config import load_config  # noqa: E402
from argus_bev.utils.device import apply_vram_budget, describe_environment  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402
from argus_bev.utils.metadata import build_run_metadata, write_json  # noqa: E402
from argus_bev.utils.profiling import profile_callable, release_cuda_memory  # noqa: E402

log = get_logger("profile_fusion")
VARIANTS = [("lidar_only", 32), ("lidar_rgb", 32), ("lidar_rgb_depth", 32), ("lidar_rgb_depth_fixed", 32), ("lidar_rgb_depth", 64)]


def profile_variant(name: str, embed: int, root: Path, ids: list[str], device: torch.device, cache_dir: str) -> dict[str, Any]:
    cfg = load_config(REPO_ROOT / f"configs/fusion/{name}.yaml",
                      overrides=[f"fusion.embed_channels={embed}", f"fusion.feature_cache_dir={cache_dir}"])
    ds = KittiFusionDetection(root, ids, cfg, train=False)
    samples = [ds[i] for i in range(len(ds))]
    worst = max(samples, key=lambda s: s["voxels"].shape[0])
    batch = to_device(collate([worst]), device)
    model = FusionDetector(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    def train_step() -> None:
        model.train()
        opt.zero_grad(set_to_none=True)
        detection_loss(model(batch), batch)["loss"].backward()
        opt.step()

    def infer() -> None:
        model.eval()
        with torch.inference_mode():
            decode_detections(model(batch), model.head_grid)

    res: dict[str, Any] = {"variant": name, "embed": embed, "parameters": sum(p.numel() for p in model.parameters()),
                           "train_step": profile_callable(train_step, device, 3, 10).to_dict()}
    release_cuda_memory()
    res["inference"] = profile_callable(infer, device, 3, 10).to_dict()
    if "rgb" in model.modalities or "depth" in model.modalities:
        model.eval()
        def lift() -> None:
            with torch.inference_mode():
                model.camera_bev(batch)
        res["camera_branch"] = profile_callable(lift, device, 3, 10).to_dict()
    tr, inf = res["train_step"], res["inference"]
    log.info("%-22s E=%d params %d | train %.1f ms peak %.0f MB | infer %.1f ms peak %.0f MB", name, embed, res["parameters"],
             tr["latency_ms_mean"], tr["peak_reserved_mb"], inf["latency_ms_mean"], inf["peak_reserved_mb"])
    del model, opt, batch
    release_cuda_memory()
    return res


def lifting_and_alignment(root: Path, ids: list[str], cache_dir: str) -> dict[str, Any]:
    cfg = load_config(REPO_ROOT / "configs/fusion/lidar_rgb_depth.yaml", overrides=[f"fusion.feature_cache_dir={cache_dir}"])
    grid = FusionDetector(cfg).head_grid
    ds = KittiFusionDetection(root, ids, cfg, train=True, seed=7)
    n_lift, n_cells_cam, n_cells_lidar, aligned, control, t_lift = [], [], [], [], [], []
    for i in range(len(ds)):
        s = ds[i]
        lp = s["voxels"].reshape(-1, 4)
        lp = lp[lp.abs().sum(1) > 0]
        lid = aggregate_points(lp[:, :3], torch.zeros(len(lp), 1), grid).mask
        t0 = time.perf_counter()
        pts = lift_valid_pixels(s["depth"], s["valid"], s["confidence"], s["P"], s["T_lidar_from_rect"], cfg["fusion"]["pixel_step"])
        cam = aggregate_points(pts.xyz.float(), torch.zeros(len(pts.xyz), 1), grid).mask
        t_lift.append((time.perf_counter() - t0) * 1e3)
        bad = lift_valid_pixels(s["depth"], s["valid"], s["confidence"], s["P"],
                                KittiFrame(s["frame_id"], root).calib.T_lidar_from_rect, cfg["fusion"]["pixel_step"]).xyz
        camb = aggregate_points(bad.float(), torch.zeros(len(bad), 1), grid).mask
        n_lift.append(len(pts.xyz)); n_cells_cam.append(int(cam.sum())); n_cells_lidar.append(int(lid.sum()))
        aligned.append(float((cam & lid).sum() / max(cam.sum(), 1))); control.append(float((camb & lid).sum() / max(camb.sum(), 1)))
    return {"frames": len(ds), "lifted_samples_median": float(np.median(n_lift)), "stereo_cells_median": float(np.median(n_cells_cam)),
            "lidar_cells_median": float(np.median(n_cells_lidar)), "lift_cpu_ms_median": float(np.median(t_lift)),
            "alignment_aligned_mean": float(np.mean(aligned)), "alignment_control_mean": float(np.mean(control)),
            "alignment_aligned_per_frame": aligned, "alignment_control_per_frame": control,
            "rule": "share of stereo-observed cells that also contain LiDAR points (augmented samples)"}


def cache_requirements(cache_dir: Path, fov_dir: Path, n_frames: int = 7481) -> dict[str, Any]:
    m = json.loads((cache_dir / "manifest.json").read_text())
    per = {k: int(np.prod(shape)) * np.dtype(dtype).itemsize for k, (shape, dtype) in m["layout"].items()}
    used = ("rgb_layer2", "depth", "confidence", "invalid_reason", "P2")
    files = list(cache_dir.glob("*.npz"))
    fov = list(fov_dir.glob("*.npy")) if fov_dir.is_dir() else []
    fov_mb = float(np.mean([f.stat().st_size for f in fov[:500]]) / 2**20) if fov else None
    return {"bytes_per_array": per, "fusion_bytes_per_frame": sum(per[k] for k in used),
            "cache_file_mb_per_frame": float(np.mean([f.stat().st_size for f in files[:500]]) / 2**20) if files else None,
            "cached_frames": len(files), "fov_lidar_mb_per_frame": fov_mb,
            "projected_gb_all_training_frames": (sum(per.values()) * n_frames + (fov_mb or 0) * 2**20 * n_frames) / 2**30}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(REPO_ROOT / "data/kitti_native/object"))
    ap.add_argument("--cache-dir", default="data/kitti_native/cache/features/kitti_rgb_stereo_192x624")
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--output", default=str(REPO_ROOT / "results/benchmarks/phase_05_fusion_profile.json"))
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    apply_vram_budget(device, 3200)
    root = Path(args.root)
    cache_abs = Path(args.cache_dir) if Path(args.cache_dir).is_absolute() else REPO_ROOT / args.cache_dir
    cached = {p.stem for p in cache_abs.glob("*.npz")}
    cfg = load_config(REPO_ROOT / "configs/fusion/lidar_rgb_depth.yaml")
    ids = [i for i in frame_ids(root, cfg, "val", None) if i in cached][: args.frames]
    report = {"device": describe_environment(), "frames": ids,
              "variants": [profile_variant(n, e, root, ids, device, args.cache_dir) for n, e in VARIANTS],
              "lifting_alignment": lifting_and_alignment(root, ids, args.cache_dir),
              "cache": cache_requirements(cache_abs, root / "training" / FOV_CACHE_DIR),
              "metadata": build_run_metadata(None, REPO_ROOT)}
    la = report["lifting_alignment"]
    log.info("lifting: %d samples, %d stereo cells, %.1f ms CPU; alignment %.1f%% vs control %.1f%%", la["lifted_samples_median"],
             la["stereo_cells_median"], la["lift_cpu_ms_median"], 100 * la["alignment_aligned_mean"], 100 * la["alignment_control_mean"])
    log.info("cache: %s", {k: v for k, v in report["cache"].items() if k != "bytes_per_array"})
    write_json(report, args.output)
    log.info("wrote %s", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
