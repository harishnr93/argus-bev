#!/usr/bin/env python
"""Evaluate stereo rectification and stereo depth on real KITTI frames.

Reference depth = LiDAR points projected into camera 2 (sparse, ~5% of pixels). It is NOT ground
truth either (LiDAR/camera timing, occlusion from a different viewpoint, calibration residual),
and it is used here ONLY for measurement: no stereo parameter is fitted to it, all parameters come
from configs/features/kitti.yaml, and results are reported per split (train / val).

Variants: full resolution with and without the left-right check, and half resolution.

    python scripts/evaluate_stereo.py                 # all downloaded frames
    python scripts/evaluate_stereo.py --limit 20
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from argus_bev.datasets.kitti import KittiFrame, discover_kitti, read_split_file  # noqa: E402
from argus_bev.depth.stereo import StereoConfig, estimate_stereo_depth, validate_rectification  # noqa: E402
from argus_bev.geometry.projection import project_lidar_to_image  # noqa: E402
from argus_bev.utils.config import load_config  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402
from argus_bev.utils.metadata import build_run_metadata, write_json  # noqa: E402

log = get_logger("evaluate_stereo")
BINS = [(2, 10), (10, 20), (20, 40), (40, 80)]


def lidar_reference(frame: KittiFrame, P2: torch.Tensor, hw: tuple[int, int], depth_range: tuple[float, float]):
    """Pixel indices (v, u) and depth of LiDAR points visible in camera 2 at the stereo resolution."""
    pr = project_lidar_to_image(torch.from_numpy(frame.points[:, :3]).double(), frame.calib.T_rect_from_lidar, P2, hw)
    m = pr.in_view & (pr.depth >= depth_range[0]) & (pr.depth <= depth_range[1])
    u = pr.uv[m, 0].round().long().clamp(0, hw[1] - 1).numpy()
    v = pr.uv[m, 1].round().long().clamp(0, hw[0] - 1).numpy()
    return v, u, pr.depth[m].numpy()


def metrics(z_ref: np.ndarray, z_est: np.ndarray, has: np.ndarray) -> dict[str, float | int | None]:
    """Standard depth metrics on reference points that have a valid estimate, plus coverage."""
    out: dict[str, Any] = {"n_reference": int(len(z_ref)), "coverage": float(has.mean()) if len(has) else None}
    if has.sum() == 0:
        return out
    r, e = z_ref[has], z_est[has]
    rel = np.abs(e - r) / r
    out.update(n_compared=int(has.sum()), absrel_mean=float(rel.mean()), absrel_median=float(np.median(rel)),
               rmse_m=float(np.sqrt(np.mean((e - r) ** 2))), within_5pct=float((rel < 0.05).mean()),
               within_10pct=float((rel < 0.10).mean()))
    return out


def evaluate_variant(frames: list[tuple[str, str]], root: Path, cfg: StereoConfig) -> dict[str, Any]:
    acc: dict[str, dict[str, list[np.ndarray]]] = {}
    fractions: dict[str, list[dict[str, float]]] = {}
    times = []
    for fid, split in tqdm(frames, desc=f"stereo scale={cfg.scale} lr={cfg.lr_check}", leave=False, disable=None):
        f = KittiFrame(fid, root)
        st = estimate_stereo_depth(f.image_left, f.image_right, f.calib, cfg)
        times.append(st.timings_ms["total"])
        v, u, zr = lidar_reference(f, st.P2, st.hw, (cfg.min_depth, cfg.max_depth))
        has = st.valid[v, u]
        a = acc.setdefault(split, {"ref": [], "est": [], "has": []})
        a["ref"].append(zr); a["est"].append(st.depth[v, u]); a["has"].append(has)
        fractions.setdefault(split, []).append(st.fractions())
    out: dict[str, Any] = {"config": {"scale": cfg.scale, "lr_check": cfg.lr_check, "lr_max_diff": cfg.lr_max_diff,
                                      "depth_range_m": [cfg.min_depth, cfg.max_depth]},
                           "time_ms_mean": float(np.mean(times)), "splits": {}}
    for split, a in acc.items():
        zr, ze, has = (np.concatenate(a[k]) for k in ("ref", "est", "has"))
        per_bin = {}
        for lo, hi in BINS:
            m = (zr >= lo) & (zr < hi)
            per_bin[f"{lo}-{hi}m"] = metrics(zr[m], ze[m], has[m])
        out["splits"][split] = {
            "frames": len(a["ref"]), "overall": metrics(zr, ze, has), "by_distance": per_bin,
            "pixel_fractions_mean": {k: float(np.mean([fr[k] for fr in fractions[split]])) for k in fractions[split][0]},
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs/features/kitti.yaml"))
    ap.add_argument("--root", default=str(REPO_ROOT / "data/kitti/object"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--output", default=str(REPO_ROOT / "results/features/phase_03_stereo_eval.json"))
    ap.add_argument("--plot-dir", default=str(REPO_ROOT / "results/visualizations/phase_03"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    base = StereoConfig.from_dict(cfg["stereo"])
    root = Path(args.root)
    have = set(discover_kitti(root).complete_ids(["velodyne", "image_2", "image_3", "calib"]))
    frames = []
    for split in ("train", "val"):
        frames += [(i, split) for i in read_split_file(REPO_ROOT / f"configs/splits/kitti_drive_seed42_{split}.txt") if i in have]
    frames = sorted(frames)[: args.limit]
    log.info("%d frames (%d train, %d val)", len(frames), sum(s == "train" for _, s in frames), sum(s == "val" for _, s in frames))

    # 1. rectification
    rect = []
    for fid, split in tqdm(frames, desc="rectification", leave=False, disable=None):
        f = KittiFrame(fid, root)
        r = validate_rectification(f.image_left, f.image_right, f.calib)
        rect.append({"frame": fid, "split": split, **{k: r[k] for k in ("pass", "n_matches", "median_abs_dy_px", "mean_dy_px",
                                                                       "median_disparity_px", "fraction_disparity_below_minus1px",
                                                                       "fraction_near_zero_disparity")}})
    dy = np.array([r["median_abs_dy_px"] for r in rect])
    rect_summary = {"frames": len(rect), "passed": int(sum(r["pass"] for r in rect)),
                    "median_of_median_abs_dy_px": float(np.median(dy)), "max_median_abs_dy_px": float(dy.max()),
                    "mean_signed_dy_px": float(np.mean([r["mean_dy_px"] for r in rect])),
                    "min_median_disparity_px": float(min(r["median_disparity_px"] for r in rect)),
                    "max_fraction_disparity_below_minus1px": float(max(r["fraction_disparity_below_minus1px"] for r in rect)),
                    "max_fraction_near_zero_disparity": float(max(r["fraction_near_zero_disparity"] for r in rect)),
                    "rule": "geometry checks pass, median |dy| < 0.5 px, median disparity > 0, < 5% of matches below -1 px"}
    log.info("rectification: %s", rect_summary)

    # 2. stereo depth vs LiDAR reference
    variants = {"full_lr": base, "full_lr_pad_none": replace(base, border_padding="none"),
                "full_lr_pad_both": replace(base, border_padding="both"),
                "full_no_lr": replace(base, lr_check=False), "half_lr": replace(base, scale=0.5)}
    results = {name: evaluate_variant(frames, root, c) for name, c in variants.items()}
    for name, r in results.items():
        for split, s in r["splits"].items():
            o = s["overall"]
            log.info("%-10s %-5s coverage %.3f  AbsRel median %.4f mean %.4f  RMSE %.2f m  <5%% %.3f  (%.0f ms/frame)",
                     name, split, o["coverage"], o["absrel_median"], o["absrel_mean"], o["rmse_m"], o["within_5pct"], r["time_ms_mean"])

    report = {
        "reference": "LiDAR projected into camera 2 (sparse); NOT ground truth; evaluation only",
        "leakage_controls": ["stereo parameters fixed in config before evaluation, none fitted to LiDAR",
                             "LiDAR never enters cached features or model inputs", "metrics reported per split"],
        "rectification": {"summary": rect_summary, "per_frame": rect},
        "stereo_vs_lidar": results,
        "metadata": build_run_metadata(cfg, REPO_ROOT),
    }
    write_json(report, args.output)
    log.info("wrote %s", args.output)
    make_plots(report, Path(args.plot_dir))
    return 0 if rect_summary["passed"] == rect_summary["frames"] else 1


def make_plots(rep: dict[str, Any], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    res = rep["stereo_vs_lidar"]
    labels = {"full_lr": "full res + LR check (default, right padding)", "full_lr_pad_none": "full res + LR, no padding",
              "full_lr_pad_both": "full res + LR, padding both passes",
              "full_no_lr": "full res, no LR check", "half_lr": "half res + LR check"}
    styles = {"train": "-", "val": "--"}
    centers = [np.mean(b) for b in BINS]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.3))
    for name, color in zip(labels, ("#2c7fb8", "#999999", "#8e44ad", "#e67e22", "#5a9367")):
        for split, ls in styles.items():
            s = res[name]["splits"].get(split)
            if not s:
                continue
            bins = list(s["by_distance"].values())
            a1.plot(centers, [b.get("absrel_median", np.nan) * 100 for b in bins], ls, marker="o", color=color,
                    label=f"{labels[name]} ({split})")
            a2.plot(centers, [b["coverage"] * 100 for b in bins], ls, marker="o", color=color, label=f"{labels[name]} ({split})")
    a1.set(xlabel="LiDAR reference depth [m] (bin centre)", ylabel="median |Z_stereo - Z_lidar| / Z_lidar [%]",
           title="Stereo depth error vs distance")
    a2.set(xlabel="LiDAR reference depth [m] (bin centre)", ylabel="LiDAR points with a valid stereo depth [%]",
           title="Stereo coverage vs distance")
    for a in (a1, a2):
        a.grid(alpha=0.3)
    a2.legend(fontsize=7)
    n = sum(s["frames"] for s in res["full_lr"]["splits"].values())
    fig.suptitle(f"SGBM stereo vs LiDAR-projected sparse reference (not ground truth), {n} KITTI frames", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "stereo_error_vs_distance.png", dpi=120)
    plt.close(fig)

    rect = rep["rectification"]["per_frame"]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.hist([r["median_abs_dy_px"] for r in rect], bins=30, color="#5a9367")
    ax.axvline(0.5, color="#c0392b", ls="--", label="pass threshold 0.5 px")
    ax.set(xlabel="median |v_left - v_right| of ORB matches [px]", ylabel="frames",
           title=f"Rectification check: {rep['rectification']['summary']['passed']}/{len(rect)} frames pass")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "rectification_vertical_residual.png", dpi=120)
    plt.close(fig)
    log.info("wrote plots to %s", out)


if __name__ == "__main__":
    raise SystemExit(main())
