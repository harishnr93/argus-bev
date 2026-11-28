#!/usr/bin/env python
"""Phase 7 robustness evaluation: every trained variant x every controlled degradation.

For each run (checkpoint ``checkpoints/<run>/latest.pt``) and each condition (clean; rgb_dark,
rgb_blur, depth_noise, depth_invalid, lidar_dropout at severity 1-3; RGB / depth / camera missing)
on the same fixed val subset (every k-th val frame, identical corrupted inputs for every model):

  * KITTI-style AP|R40 (Car; 3D / BEV moderate IoU 0.7, 3D moderate IoU 0.5) and per-frame match
    results, from which paired bootstrap confidence intervals of AP differences are computed;
  * for reliability models: mean modality weight w_m over the cells where m is valid, weight
    histograms, and the mean camera gate over covered cells;
  * independent check of the depth reliability (clean and depth-noise conditions): stereo depth error
    against projected LiDAR depth per BEV cell vs the predicted depth weight.

Output: results/robustness/phase_07_robustness.json (+ per-frame matches in phase_07_robustness.matches.pt).

    python scripts/evaluate_robustness.py --runs p7_fixed p7_attention p7_reliability p7_reliability_dropout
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

from argus_bev.datasets.kitti import KittiFrame  # noqa: E402
from argus_bev.datasets.kitti_lidar import collate, to_device  # noqa: E402
from argus_bev.evaluation.decode import decode_detections  # noqa: E402
from argus_bev.evaluation.kitti_eval import average_precision, evaluate, match_frame, prepare_frame  # noqa: E402
from argus_bev.robustness.corruptions import DROPS, KINDS, plan_name  # noqa: E402
from argus_bev.training.train_detector import build_dataset, build_model, frame_ids  # noqa: E402
from argus_bev.utils.device import describe_environment  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402
from argus_bev.utils.metadata import build_run_metadata, write_json  # noqa: E402
from argus_bev.utils.seed import worker_init_fn  # noqa: E402

log = get_logger("evaluate_robustness")
KEYS = ("3d_moderate_iou0.7", "bev_moderate_iou0.7", "3d_moderate_iou0.5", "3d_easy_iou0.7", "3d_hard_iou0.7")
MATCH = ("3d", 0.7, "moderate")
MODS = ("lidar", "rgb", "depth")


def conditions() -> list[dict[str, Any]]:
    c = [{"kind": None, "severity": 0, "drop": None}]
    c += [{"kind": k, "severity": s, "drop": None} for k in KINDS for s in (1, 2, 3)]
    c += [{"kind": None, "severity": 0, "drop": d} for d in DROPS]
    return c


def val_subset(root: Path, cfg: dict, n: int) -> list[str]:
    ids = frame_ids(root, cfg, "val", None)
    step = max(1, len(ids) // n)
    return ids[::step][:n]


def depth_error_cells(batch: dict, grid, w_depth: torch.Tensor | None) -> tuple[np.ndarray, np.ndarray]:
    """Per BEV cell: mean relative stereo depth error |Z_s - Z_L| / Z_L at LiDAR points that project onto
    valid stereo pixels, and the depth weight of that cell. Returns (errors, weights) for cells with >= 3 points."""
    vox, n = batch["voxels"], batch["num_points"]
    keep = torch.arange(vox.shape[1], device=vox.device)[None] < n[:, None]
    pts = vox[keep][:, :3].double()
    if pts.shape[0] == 0 or w_depth is None:
        return np.zeros(0), np.zeros(0)
    T = torch.linalg.inv(batch["T_lidar_from_rect"][0].double())
    P = batch["P"][0].double()
    xr = pts @ T[:3, :3].T + T[:3, 3]
    uvw = xr @ P[:, :3].T + P[:, 3]
    z = uvw[:, 2]
    ok = z > 1.0
    u, v = (uvw[:, 0] / z).round().long(), (uvw[:, 1] / z).round().long()
    H, W = batch["depth"].shape[-2:]
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z, p = u[ok], v[ok], z[ok], pts[ok]
    valid = batch["valid"][0][v, u]
    zs = batch["depth"][0].double()[v, u]
    u, z, p, zs = u[valid], z[valid], p[valid], zs[valid]
    if p.shape[0] == 0:
        return np.zeros(0), np.zeros(0)
    err = ((zs - z).abs() / z).float()
    ix = ((p[:, 0] - grid.x_range[0]) / grid.resolution).floor().long()
    iy = ((p[:, 1] - grid.y_range[0]) / grid.resolution).floor().long()
    inside = (ix >= 0) & (ix < grid.nx) & (iy >= 0) & (iy < grid.ny)
    flat = (iy * grid.nx + ix)[inside]
    s = torch.zeros(grid.ny * grid.nx, device=err.device).index_add_(0, flat, err[inside])
    c = torch.zeros(grid.ny * grid.nx, device=err.device).index_add_(0, flat, torch.ones_like(err[inside]))
    wd = w_depth.flatten()
    sel = (c >= 3) & (wd > 0)
    return (s[sel] / c[sel]).cpu().numpy(), wd[sel].cpu().numpy()


def run_condition(model, ds, cfg, plan, device, workers: int, analyse_depth: bool) -> dict[str, Any]:
    ds.set_eval_plan(plan)
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=workers, collate_fn=collate,
                                         worker_init_fn=worker_init_fn)
    d = cfg["decode"]
    x0, y0, _, x1, y1, _ = cfg["detection"]["point_range"]
    rel = getattr(model.fusion, "reliability", None) is not None
    model.fusion.store_attention = rel
    frames, matches = [], []
    wsum = {m: 0.0 for m in MODS}
    wcnt = {m: 0 for m in MODS}
    hist = {m: np.zeros(20, dtype=np.int64) for m in MODS}
    gate_sum, gate_cnt = 0.0, 0
    fsum, fcnt = {m: 0.0 for m in MODS}, 0            # cells where every modality present in the frame is valid
    derr, dw = [], []
    with torch.inference_mode():
        for batch in loader:
            batch = to_device(batch, device)
            out = model(batch)
            det = decode_detections(out, model.head_grid, d["score_threshold"], d["top_k"], d["nms_iou"], d["max_detections"])[0]
            fe = prepare_frame(KittiFrame(batch["frame_id"][0], ds.root), det["boxes"], det["scores"], cfg["detection"]["classes"][0],
                               (x0, y0, x1, y1))
            frames.append(fe)
            matches.append(match_frame(fe, *MATCH))
            if rel:
                L = model.fusion.last
                for k, m in enumerate(L["modalities"]):
                    v = L["valid"][m][:, 0]
                    if v.any():
                        wm = L["weights"][:, k][v]
                        wsum[m] += float(wm.sum()); wcnt[m] += int(v.sum())
                        hist[m] += np.histogram(wm.cpu().numpy(), bins=20, range=(0, 1))[0]
                vs = torch.stack([L["valid"][m][:, 0] for m in L["modalities"]], 0)       # (3, B, H, W)
                present = vs.flatten(1).any(1)
                full = vs[present].all(0)
                if full.any():
                    fcnt += int(full.sum())
                    for k, m in enumerate(L["modalities"]):
                        fsum[m] += float(L["weights"][:, k][full].sum())
                cov = L["covered"][:, 0]
                if L["gate"] is not None and cov.any():
                    gate_sum += float(L["gate"][:, 0][cov].sum()); gate_cnt += int(cov.sum())
                if analyse_depth:
                    e, w = depth_error_cells(batch, model.head_grid, L["weights"][0, L["modalities"].index("depth")])
                    derr.append(e); dw.append(w)
    metrics = evaluate(frames, cfg["evaluation"]["iou_thresholds"], int(cfg["evaluation"]["recall_points"]))
    res: dict[str, Any] = {"condition": plan_name(plan), "plan": plan, "frames": len(frames),
                           "ap": {k: metrics[k]["ap"] for k in KEYS}, "matches": matches}
    if rel:
        res["mean_weight"] = {m: (wsum[m] / wcnt[m] if wcnt[m] else None) for m in MODS}
        res["mean_weight_full_cells"] = {m: fsum[m] / fcnt if fcnt else None for m in MODS}
        res["full_cells"] = fcnt
        res["valid_cells"] = wcnt
        res["weight_hist"] = {m: hist[m].tolist() for m in MODS}
        res["mean_gate_covered"] = gate_sum / gate_cnt if gate_cnt else None
    if analyse_depth and derr:
        e, w = np.concatenate(derr), np.concatenate(dw)
        res["depth_check"] = depth_check(e, w)
    return res


def depth_check(err: np.ndarray, w: np.ndarray) -> dict[str, Any]:
    """Spearman correlation and mean depth weight per error quintile (independent quality measure)."""
    from scipy.stats import spearmanr
    if len(err) < 20:
        return {"cells": int(len(err))}
    q = np.quantile(err, [0.2, 0.4, 0.6, 0.8])
    b = np.digitize(err, q)
    rho = spearmanr(err, w)
    return {"cells": int(len(err)), "spearman_rho": float(rho.statistic), "spearman_p": float(rho.pvalue),
            "error_quintile_edges": q.tolist(),
            "mean_error_per_quintile": [float(err[b == k].mean()) for k in range(5)],
            "mean_weight_per_quintile": [float(w[b == k].mean()) for k in range(5)]}


def ap_from_matches(matches: list, idx: np.ndarray) -> float:
    s = np.concatenate([matches[i][0] for i in idx]) if len(idx) else np.zeros(0)
    t = np.concatenate([matches[i][1] for i in idx]) if len(idx) else np.zeros(0, dtype=bool)
    n = int(sum(matches[i][2] for i in idx))
    return float(average_precision(s, t, n)["ap"])


def paired_bootstrap(a: list, b: list, n_boot: int, seed: int = 0) -> dict[str, float]:
    """AP(a) - AP(b) on resampled frames (same resample for both): mean and 95% interval."""
    rng = np.random.default_rng(seed)
    N = len(a)
    diffs = [ap_from_matches(a, idx) - ap_from_matches(b, idx) for idx in (rng.integers(0, N, N) for _ in range(n_boot))]
    full = ap_from_matches(a, np.arange(N)) - ap_from_matches(b, np.arange(N))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": full, "ci95": [float(lo), float(hi)], "n_boot": n_boot}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=["p7_fixed", "p7_attention", "p7_reliability", "p7_reliability_dropout",
                                                  "p7_reliability_entropy"])
    ap.add_argument("--root", default=str(REPO_ROOT / "data/kitti_native/object"))
    ap.add_argument("--frames", type=int, default=500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--output", default=str(REPO_ROOT / "results/robustness/phase_07_robustness.json"))
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(args.root)
    report: dict[str, Any] = {"device": describe_environment(), "runs": {}, "conditions": [plan_name(c) for c in conditions()]}
    all_matches: dict[str, dict[str, list]] = {}
    for run in args.runs:
        ck_path = REPO_ROOT / f"checkpoints/{run}/latest.pt"
        if not ck_path.is_file():
            log.warning("missing %s, skipped", ck_path)
            continue
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        model = build_model(cfg).to(device).eval()
        model.load_state_dict(ck["model"])
        ids = val_subset(root, cfg, args.frames)
        report["frames"] = ids
        ds = build_dataset(root, ids, cfg, False, int(cfg["experiment"]["seed"]))
        rows, all_matches[run] = {}, {}
        for plan in conditions():
            t0 = time.perf_counter()
            r = run_condition(model, ds, cfg, plan, device, args.workers,
                              analyse_depth=plan_name(plan) in ("clean", "depth_noise_s1", "depth_noise_s2", "depth_noise_s3"))
            all_matches[run][r["condition"]] = r.pop("matches")
            rows[r["condition"]] = r
            w = r.get("mean_weight")
            log.info("%-24s %-20s 3D mod %.2f  BEV mod %.2f  %s  (%.0f s)", run, r["condition"], r["ap"]["3d_moderate_iou0.7"],
                     r["ap"]["bev_moderate_iou0.7"], "" if not w else "w(full cells) L/R/D " + "/".join(
                         "-" if r["mean_weight_full_cells"][m] is None or not r["mean_weight"][m] else f"{r['mean_weight_full_cells'][m]:.3f}" for m in MODS),
                     time.perf_counter() - t0)
        report["runs"][run] = {"checkpoint": str(ck_path), "epoch": ck["epoch"] - 1, "conditions": rows,
                               "fusion_type": cfg["fusion"]["type"]}
        del model
        torch.cuda.empty_cache()
    # paired bootstrap of 3D moderate AP differences against the baselines, per condition
    pairs = [(a, b) for a in args.runs for b in args.runs if a != b and a in all_matches and b in all_matches
             and b in ("p7_fixed", "p7_attention") and a not in ("p7_fixed",)]
    report["bootstrap_3d_moderate"] = {f"{a}-vs-{b}": {c: paired_bootstrap(all_matches[a][c], all_matches[b][c], args.bootstrap)
                                                        for c in report["conditions"]} for a, b in pairs}
    report["metadata"] = build_run_metadata(None, REPO_ROOT)
    out = Path(args.output)
    write_json(report, out)
    torch.save({"frames": report.get("frames"), "matches": all_matches}, out.with_suffix(".matches.pt"))
    log.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
