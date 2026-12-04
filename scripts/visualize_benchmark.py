#!/usr/bin/env python
"""Phase 10 figures, failure-case gallery and sensor-failure GIFs.

    python scripts/visualize_benchmark.py plots    --suite configs/benchmark/suite_kitti.yaml
    python scripts/visualize_benchmark.py failures --suite configs/benchmark/suite_kitti.yaml
    python scripts/visualize_benchmark.py gif      --suite configs/benchmark/suite_kitti.yaml

plots     (from results/benchmark/<suite>/results.json, summary.json, profile.json):
          performance_vs_severity, retention_heatmap, modality_ablation, latency_vs_accuracy,
          calibration_sensitivity (KITTI), uncertainty_under_corruption (uncertainty track)
failures  renders the automatically selected failure frames (failure_cases.json): clean vs corrupted input
          as the model saw it, GT and detections - the worst cases, not hand-picked examples
gif       sensor failure over consecutive val frames of one drive: the failing sensor degrades step by step
          (clean -> severity 1 -> 2 -> 3 -> complete failure); every model sees identical inputs
Output: results/visualizations/phase_10/<suite>/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from PIL import Image  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from argus_bev.datasets.benchmark import build_benchmark_dataset  # noqa: E402
from argus_bev.datasets.kitti_lidar import collate, to_device  # noqa: E402
from argus_bev.evaluation.decode import decode_detections  # noqa: E402
from argus_bev.geometry.boxes import box_corners_lidar  # noqa: E402
from argus_bev.robustness import benchmark as B  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402
from argus_bev.visualization.kitti import figure_to_array  # noqa: E402
from run_benchmark import OUT, load_model, load_suite  # noqa: E402

log = get_logger("visualize_benchmark")
VIS = REPO_ROOT / "results/visualizations/phase_10"
COLORS = {"lidar_only": "#7f8c8d", "concat": "#e67e22", "attention": "#2c7fb8", "reliability": "#27ae60",
          "reliability_dropout": "#c0392b", "nll_xyz_nb": "#16a085"}
GT_C, PR_C = "#2ecc71", "#e74c3c"


def save(fig, path: Path, dpi: int = 110) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s", path)


def value_label(c: B.Corruption, s: int) -> str:
    v = c.levels[s]
    if c.name == "calib_wrong":
        return "other day" if s == 1 else f"{v[0]:g}°+{v[1]:g}m"
    if c.unit == "-":
        return f"{v:.3g}" if not isinstance(v, bool) else "fail"
    if c.unit == "m" and v < 1:
        return f"{v * 100:g} cm"
    return f"{v:g} {c.unit}".replace(" deg", "°").replace(" x", "×")


# ============================================================================================ plots
def plots(suite: dict) -> None:
    name = suite["name"]
    res = json.loads((OUT / name / "results.json").read_text())
    summ = json.loads((OUT / name / "summary.json").read_text())
    out = VIS / name
    models = list(res["models"])
    cond_all = suite["condition_list"]
    ap = lambda m, c, k="ap_3d_moderate_iou0.7": res["models"][m]["conditions"].get(c, {}).get(k, np.nan)  # noqa: E731
    label = lambda m: res["models"][m]["label"]  # noqa: E731
    seen = lambda c: any(res["models"][m]["conditions"].get(c, {}).get("seen_in_training") for m in models)  # noqa: E731

    # 1. performance vs severity (graded corruptions)
    kinds = []
    for c in cond_all:
        if c != "clean":
            k = B.parse_condition(c)[0]
            if not k.binary and k.name not in kinds:
                kinds.append(k.name)
    cols = 4 if len(kinds) > 6 else 3
    rows = -(-len(kinds) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.3 * rows), squeeze=False)
    for ax, k in zip(axes.flat, kinds):
        c = B.REGISTRY[k]
        conds = ["clean"] + [B.condition_name(c, s) for s in (1, 2, 3)]
        for m in models:
            y = [ap(m, cd) for cd in conds]
            lo = [res["models"][m]["conditions"].get(cd, {}).get("retention_3d_ci_lo", np.nan) * ap(m, "clean") for cd in conds]
            hi = [res["models"][m]["conditions"].get(cd, {}).get("retention_3d_ci_hi", np.nan) * ap(m, "clean") for cd in conds]
            na = res["models"][m]["conditions"].get(conds[1], {}).get("not_applicable", False)
            ax.plot(range(4), y, "o-" if not na else ":", color=COLORS.get(m), label=label(m), ms=4, lw=1.6 if not na else 1.0)
            if not na:
                ax.fill_between(range(4), lo, hi, color=COLORS.get(m), alpha=0.10, lw=0)
        ax.set_xticks(range(4), ["clean"] + [value_label(c, s) for s in (1, 2, 3)], fontsize=8)
        ax.set_title(f"{k}{'  [in training mix]' if seen(conds[1]) else '  [unseen]'}", fontsize=9.5)
        ax.set_ylabel("3D AP mod. IoU 0.7", fontsize=8)
        ax.grid(alpha=0.3)
    for ax in list(axes.flat)[len(kinds):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(f"{name}: 3D AP vs corruption severity (bands: paired 95 % CI of the retention, scaled by clean AP; dotted = input not used by the model)",
                 fontsize=10.5)
    fig.tight_layout()
    save(fig, out / "performance_vs_severity.png")

    # 2. retention heatmap
    conds = [c for c in cond_all if c != "clean"]
    M = np.array([[res["models"][m]["conditions"].get(c, {}).get("retention_3d", np.nan) for c in conds] for m in models])
    NA = np.array([[res["models"][m]["conditions"].get(c, {}).get("not_applicable", False) for c in conds] for m in models])
    fig, ax = plt.subplots(figsize=(max(10, 0.33 * len(conds) + 3), 0.55 * len(models) + 2.4))
    im = ax.imshow(M * 100, cmap="RdYlGn", vmin=0, vmax=105, aspect="auto")
    for i in range(len(models)):
        for j in range(len(conds)):
            if np.isfinite(M[i, j]):
                ax.text(j, i, "=" if NA[i, j] else f"{M[i, j] * 100:.0f}", ha="center", va="center", fontsize=6.3,
                        color="0.35" if NA[i, j] else ("white" if M[i, j] < 0.35 else "black"))
    ax.set_yticks(range(len(models)), [label(m) for m in models], fontsize=8)
    ax.set_xticks(range(len(conds)), conds, rotation=90, fontsize=7)
    for j, c in enumerate(conds):
        if seen(c):
            ax.get_xticklabels()[j].set_fontweight("bold")
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01, label="3D AP retention AP_c / AP_clean (%)")
    ax.set_title(f"{name}: relative 3D AP retention ('=' : input not used, equals clean; bold: in the training mix)", fontsize=10)
    save(fig, out / "retention_heatmap.png")

    # 3. modality ablation (complete failures)
    abl = ["clean"] + [c for c in cond_all if c != "clean" and B.parse_condition(c)[0].group == "failure"]
    fig, ax = plt.subplots(figsize=(1.6 + 1.5 * len(abl), 3.6))
    w = 0.8 / len(models)
    for k, m in enumerate(models):
        y = [ap(m, c) for c in abl]
        ax.bar(np.arange(len(abl)) + (k - (len(models) - 1) / 2) * w, y, w, color=COLORS.get(m), label=label(m))
    ax.set_xticks(range(len(abl)), abl)
    ax.set_ylabel("3D AP mod. IoU 0.7")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3, axis="y")
    ax.set_title(f"{name}: modality ablation (complete sensor failure at test time)", fontsize=10)
    save(fig, out / "modality_ablation.png")

    # 4. latency vs accuracy
    prof_p = OUT / name / "profile.json"
    if prof_p.is_file():
        prof = json.loads(prof_p.read_text())["models"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for m in models:
            if m not in prof:
                continue
            inf_ = prof[m]["inference"]
            x = inf_.get("latency_ms_median", inf_["latency_ms_mean"])
            s = summ["models"][m]
            axes[0].scatter(x, s["clean_3d"], s=60, color=COLORS.get(m), label=label(m), zorder=3)
            r = s.get("mean_retention_all_graded")
            if r:
                axes[1].errorbar(x, r["value"] * 100, yerr=[[100 * (r["value"] - r["ci95"][0])], [100 * (r["ci95"][1] - r["value"])]],
                                 fmt="o", color=COLORS.get(m), ms=7, capsize=3, label=label(m))
            axes[0].annotate(f"{prof[m]['inference']['peak_allocated_mb']:.0f} MB", (x, s["clean_3d"]), textcoords="offset points",
                             xytext=(5, 5), fontsize=7)
        axes[0].set(xlabel="inference latency, batch 1 (ms; worst-case frame, median)", ylabel="clean 3D AP mod. IoU 0.7",
                    title="Accuracy vs latency (labels: peak VRAM)")
        axes[1].set(xlabel="inference latency (ms)", ylabel="mean 3D AP retention, graded corruptions (%)",
                    title="Robustness vs latency (95 % CI)")
        for a in axes:
            a.grid(alpha=0.3)
        axes[0].legend(fontsize=7)
        fig.suptitle(f"{name}: GTX 1650 Ti, FP32", fontsize=10)
        fig.tight_layout()
        save(fig, out / "latency_vs_accuracy.png")

    # 5. calibration sensitivity (KITTI)
    if "calib_rot:1" in cond_all:
        panels = [("calib_rot", "assumed camera->LiDAR rotation error [deg]"), ("motion_cam_rot", "camera physically rotated [deg]"),
                  ("motion_lidar_rot", "LiDAR physically rotated [deg]"), ("calib_trans", "assumed translation error [cm]"),
                  ("motion_lidar_trans", "LiDAR physically translated [cm]"), ("calib_wrong", "incorrect extrinsic")]
        fig, axes = plt.subplots(2, 3, figsize=(14, 7.2), sharey=True)
        for ax, (k, xl) in zip(axes.flat, panels):
            c = B.REGISTRY[k]
            xs = [0.0] + [(c.levels[s] * (100 if c.unit == "m" else 1)) if k != "calib_wrong" else s for s in (1, 2, 3)]
            for m in models:
                y = [ap(m, cd) for cd in ["clean"] + [B.condition_name(c, s) for s in (1, 2, 3)]]
                na = res["models"][m]["conditions"].get(f"{k}:1", {}).get("not_applicable", False)
                ax.plot(xs, y, "o-" if not na else ":", color=COLORS.get(m), label=label(m), ms=4, lw=1.6 if not na else 1.0)
            if k == "calib_wrong":
                ax.set_xticks(xs, ["correct", "other day\n(0.3-1.0°, 1-7 cm)", "5° + 0.5 m", "10° + 1 m"], fontsize=8)
            ax.set(xlabel=xl, title=("ASSUMED calibration wrong (sensors fixed)" if c.group == "assumed_calibration"
                                     else "PHYSICAL motion, stale calibration"))
            ax.grid(alpha=0.3)
        for a in axes[:, 0]:
            a.set_ylabel("3D AP mod. IoU 0.7")
        axes[0, 0].legend(fontsize=7)
        fig.suptitle(f"{name}: calibration error sensitivity. Assumed-calibration errors only move the lifted camera features; "
                     "a physically moved LiDAR moves the whole scene relative to the ground truth", fontsize=10)
        fig.tight_layout()
        save(fig, out / "calibration_sensitivity.png")

    # 6. uncertainty under corruption (models with an uncertainty head)
    um = [m for m in models if any("unc_x_coverage_68" in v for v in res["models"][m]["conditions"].values())]
    if um:
        m = um[0]
        cs = [c for c in cond_all if c in res["models"][m]["conditions"]]
        C = res["models"][m]["conditions"]
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
        x = np.arange(len(cs))
        for comp, mk in (("x", "o"), ("y", "s"), ("z", "^")):
            axes[0].plot(x, [C[c][f"unc_{comp}_rmse"] for c in cs], mk + "-", label=f"RMSE {comp}")
            axes[0].plot(x, [C[c][f"unc_{comp}_mean_sigma"] for c in cs], mk + "--", label=f"mean sigma {comp}")
            axes[1].plot(x, [C[c][f"unc_{comp}_coverage_68"] for c in cs], mk + "-", label=f"{comp} raw")
            axes[1].plot(x, [C[c][f"unc_{comp}_coverage_68_clean_scale"] for c in cs], mk + "--", label=f"{comp}, scale fitted on clean")
            axes[2].plot(x, [C[c][f"unc_{comp}_variance_scale"] for c in cs], mk + "-", label=comp)
        axes[1].axhline(0.6827, color="k", ls=":", lw=0.8)
        axes[2].axhline(1.0, color="k", ls=":", lw=0.8)
        axes[0].set(ylabel="m", title="Matched cars: RMSE (solid) vs mean predicted sigma (dashed)")
        axes[1].set(ylabel="coverage of the 68 % interval", title="Calibration (target 0.683)", ylim=(0, 1))
        axes[2].set(ylabel="variance scale sqrt(mean e^2/sigma^2)", title="Sigma multiplier needed (1 = calibrated)")
        for a in axes:
            a.set_xticks(x, cs, rotation=70, fontsize=7)
            a.grid(alpha=0.3)
            a.legend(fontsize=6)
        fig.suptitle(f"{label(m)}: aleatoric uncertainty under LiDAR corruption and LiDAR motion (500 KITTI val frames)", fontsize=10)
        fig.tight_layout()
        save(fig, out / "uncertainty_under_corruption.png")


# ============================================================================================ inference helpers
class Infer:
    def __init__(self, suite: dict, device) -> None:
        self.suite, self.device, self.models = suite, device, {}
        self.root = REPO_ROOT / suite["dataset_root"]

    def model(self, name: str):
        if name not in self.models:
            run = next(m["run"] for m in self.suite["models"] if m["name"] == name)
            m, cfg, _, _ = load_model(run, self.device)
            self.models[name] = (m, cfg)
        return self.models[name]

    @torch.inference_mode()
    def __call__(self, name: str, fid: str, cond: str) -> dict:
        model, cfg = self.model(name)
        ds = build_benchmark_dataset(self.root, [fid], cfg, cond, int(self.suite["seed"]))
        s = ds[0]
        if getattr(model, "fusion", None) is not None and getattr(model.fusion, "reliability", None) is not None:
            model.fusion.store_attention = True
        o = model(to_device(collate([s]), self.device))
        d = cfg["decode"]
        det = decode_detections(o, model.head_grid, d["score_threshold"], d["top_k"], d["nms_iou"], d["max_detections"])[0]
        keep = det["scores"] >= 0.3
        return {"sample": s, "boxes": det["boxes"][keep].cpu(), "scores": det["scores"][keep].cpu(), "grid": model.head_grid,
                "frame": ds.make_frame(fid), "cfg": cfg}


def lidar_points(s: dict) -> np.ndarray:
    v, n = s["voxels"], s["num_points"]
    keep = torch.arange(v.shape[1])[None] < n[:, None]
    return v[keep][:, :2].numpy()


def boxes_bev(ax, boxes, color, lw=1.0) -> None:
    if len(boxes) == 0:
        return
    for c in box_corners_lidar(boxes.double())[:, :4, :2].numpy():
        ax.add_patch(Polygon(c, closed=True, fill=False, ec=color, lw=lw))


def camera_view(s: dict) -> np.ndarray | None:
    if "image" not in s:
        return None
    img = s["image"].permute(1, 2, 0).numpy()
    return img if s["presence"][1] > 0 else np.zeros_like(img)


def thermal_view(s: dict) -> np.ndarray | None:
    if "thermal" not in s:
        return None
    return s["thermal"][0].numpy()


def bev_panel(ax, r: dict, title: str, dz: bool = False) -> None:
    """BEV panel: LiDAR points, GT (thick, underneath) and detections. dz=True writes each detection's height error
    (cm, vs the nearest GT within 2 m in BEV): a BEV-perfect box can still fail 3D IoU 0.7 through its height."""
    g = r["grid"]
    ax.set_facecolor("black")
    p = lidar_points(r["sample"])
    ax.scatter(p[:, 0], p[:, 1], s=0.25, c="0.65", linewidths=0)
    gt = r["sample"]["gt_boxes"]
    boxes_bev(ax, gt, GT_C, 2.4)
    boxes_bev(ax, r["boxes"], PR_C, 1.0)
    if dz and len(gt) and len(r["boxes"]):
        d = torch.cdist(r["boxes"][:, :2].double(), gt[:, :2].double())
        j = d.argmin(1)
        for b, jj, dd in zip(r["boxes"], j, d.min(1).values):
            if dd <= 2.0 and g.x_range[0] < b[0] < g.x_range[1] and g.y_range[0] < b[1] < g.y_range[1]:
                ax.text(float(b[0]), float(b[1]) + 1.6, f"{(float(b[2]) - float(gt[jj, 2])) * 100:+.0f}", color="yellow",
                        fontsize=7.5, ha="center")
    ax.set(xlim=g.x_range, ylim=g.y_range, aspect="equal")
    ax.tick_params(labelsize=6)
    ax.set_title(title, fontsize=8.5)


# ============================================================================================ failure gallery
def info_text(d: dict) -> str:
    """Compact, human-readable failure record (matrices summarised as angles / shifts)."""
    parts = []
    for k, v in d.items():
        if k == "info":
            for ik, iv in (v or {}).items():
                if ik in ("R_new_from_old", "T_new_from_old"):
                    M = np.asarray(iv)
                    parts.append(f"rotation {B.rotation_angle_deg(M[:3, :3]):.2f} deg" + (f", shift {np.linalg.norm(M[:3, 3]) * 100:.0f} cm"
                                                                                       if M.shape == (4, 4) else ""))
                elif isinstance(iv, dict):
                    parts.append(", ".join(f"{a}={b:.3g}" if isinstance(b, float) else f"{a}={b}" for a, b in iv.items()))
                else:
                    parts.append(f"{ik}={iv:.3g}" if isinstance(iv, float) else f"{ik}={iv}")
        else:
            parts.append(f"{k}={v}")
    return "; ".join(parts)


def failures(suite: dict, n: int, device) -> None:
    name = suite["name"]
    fc = json.loads((OUT / name / "failure_cases.json").read_text())
    inf = Infer(suite, device)
    out = VIS / name / "failure_cases"
    picked = []
    for cat in ("largest_tp_loss", "fusion_misses_lidar_only_finds", "largest_fp_gain"):
        seen = set()
        for d in fc.get(cat, []):
            # a complete LiDAR failure loses every car for every model: one example is enough
            # same frame missed under several conditions (often already on clean): show it once
            key = ("*", "lidar_drop") if d["condition"] == "lidar_drop" else \
                (d["model"], d["frame"]) if cat == "fusion_misses_lidar_only_finds" else (d["model"], d["condition"].split(":")[0])
            if key in seen:
                continue
            seen.add(key)
            picked.append((cat, d))
            if len([p for p in picked if p[0] == cat]) >= n:
                break
    index = []
    for cat, d in picked:
        m, cond, fid = d["model"], d["condition"], d["frame"]
        if cat == "fusion_misses_lidar_only_finds":
            pairs = [(suite["reference"], cond, "LiDAR-only (reference)"), (m, cond, m)]
        else:
            pairs = [(m, "clean", f"{m}: clean"), (m, cond, f"{m}: {cond}")]
        rs = [inf(a, fid, c) for a, c, _ in pairs]
        cam = [camera_view(r["sample"]) if camera_view(r["sample"]) is not None else thermal_view(r["sample"]) for r in rs]
        def uses_camera(r) -> bool:
            return any(x in (r["cfg"].get("fusion", {}).get("modalities") or []) for x in ("rgb", "depth", "thermal"))

        has_cam = any(c is not None and uses_camera(r) for c, r in zip(cam, rs))
        fig = plt.figure(figsize=(13, 9.2 if has_cam else 6.4))
        gs = fig.add_gridspec(2 if has_cam else 1, 2, height_ratios=[1, 2.4] if has_cam else None)
        if cat == "fusion_misses_lidar_only_finds":
            counts = [f"TP @3D IoU 0.7: {d.get('tp_reference')}", f"TP @3D IoU 0.7: {d.get('tp_model')}"]
        elif cat == "largest_fp_gain":
            counts = [f"FP @3D IoU 0.7: {d.get('fp_clean')}", f"FP @3D IoU 0.7: {d.get('fp')}"]
        else:
            counts = [f"TP @3D IoU 0.7: {d.get('tp_clean')}", f"TP @3D IoU 0.7: {d.get('tp')}"]
        for k, (r, (a_name, c, ttl)) in enumerate(zip(rs, pairs)):
            if has_cam and cam[k] is not None:
                a = fig.add_subplot(gs[0, k])
                mods = r["cfg"].get("fusion", {}).get("modalities") or r["cfg"].get("modalities") or []
                if "rgb" not in mods and "thermal" not in mods and len(mods) == 1:
                    a.text(0.5, 0.5, "camera not used by this model", ha="center", va="center", fontsize=9, transform=a.transAxes)
                else:
                    a.imshow(cam[k], cmap="gray" if cam[k].ndim == 2 else None)
                a.set_axis_off()
                a.set_title(f"{ttl} - input as the model saw it", fontsize=8.5)
            tp_txt = f"{len(r['boxes'])} det. >= 0.3, {counts[k]}"
            bev_panel(fig.add_subplot(gs[1 if has_cam else 0, k]), r, f"{ttl} | {c}\n{tp_txt}", dz=True)
        detail = info_text({k: v for k, v in d.items() if k not in ("model", "condition", "frame")})
        fig.suptitle(f"[{cat}] {m}, {cond}, frame {fid}\n{detail}\n(green GT, red detections >= 0.3, yellow: height error vs GT in cm)",
                     fontsize=9.5)
        fn = f"{cat}_{m}_{cond.replace(':', '_')}_{fid}.png"
        save(fig, out / fn, dpi=95)
        index.append({"category": cat, "file": fn, **d})
    (out / "index.json").write_text(json.dumps(index, indent=1, default=float))


# ============================================================================================ GIFs
def drive_frames(suite: dict, cfg: dict, n: int) -> list[str]:
    from argus_bev.training.train_detector import frame_ids
    root = REPO_ROOT / suite["dataset_root"]
    ids = frame_ids(root, cfg, suite["split"], None)
    if suite["name"].startswith("kitti"):
        from visualize_uncertainty import drive_sequence
        return drive_sequence(root, root / "training" / "label_2", ids, n)[1]
    # STF: consecutive ids of the longest recording in the split (ids are <recording>_<frame>)
    by: dict[str, list[str]] = {}
    for f in ids:
        by.setdefault(f.rsplit("_", 1)[0], []).append(f)
    rec = max(by, key=lambda k: len(by[k]))
    return sorted(by[rec])[:n]


def write_gif(frames: list[np.ndarray], path: Path, width: int = 1100, ms: int = 900) -> None:
    h, w = min(f.shape[0] for f in frames), min(f.shape[1] for f in frames)
    pil = [Image.fromarray(f[:h, :w, :3]).resize((width, round(h * width / w)), Image.LANCZOS) for f in frames]
    mosaic = Image.new("RGB", (pil[0].width, pil[0].height * len(pil)))
    for k, im in enumerate(pil):
        mosaic.paste(im, (0, k * pil[0].height))
    pal = mosaic.quantize(colors=192, method=Image.MEDIANCUT)
    pil = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in pil]
    path.parent.mkdir(parents=True, exist_ok=True)
    pil[0].save(path, save_all=True, append_images=pil[1:], duration=ms, loop=0, optimize=True)
    log.info("wrote %s (%d frames, %.1f MB)", path, len(pil), path.stat().st_size / 2**20)


SCENARIOS = {
    "kitti": [("camera_failure", "Camera failing: lens occlusion grows, then RGB + depth lost",
               ["clean", "rgb_occlusion:1", "rgb_occlusion:2", "rgb_occlusion:3", "camera_drop"]),
              ("lidar_failure", "LiDAR failing: fog-like range loss grows, then the sensor fails",
               ["clean", "lidar_range:1", "lidar_range:2", "lidar_range:3", "lidar_drop"]),
              ("calibration_drift", "Camera physically rotated, calibration stale vs the same error only in the assumed calibration",
               ["clean", "motion_cam_rot:3", "calib_rot:3", "calib_wrong:2", "calib_wrong:3"])],
    "stf": [("thermal_failure", "Thermal failing: noise grows, contrast collapses, thermal camera fails, finally LiDAR range collapses (dense-fog-like)",
             ["clean", "thermal_noise:3", "thermal_contrast:3", "thermal_drop", "lidar_range:3"])],
}


def gifs(suite: dict, device, n_frames: int) -> None:
    name = suite["name"]
    inf = Infer(suite, device)
    show = [m["name"] for m in suite["models"] if m["name"] in ("lidar_only", "concat", "reliability_dropout")]
    labels = {m["name"]: m["label"] for m in suite["models"]}
    _, cfg0 = inf.model(show[-1])
    fids = drive_frames(suite, cfg0, n_frames)
    for key, title, steps in SCENARIOS.get(name, []):
        frames = []
        per = max(1, len(fids) // len(steps))
        for k, fid in enumerate(fids[: per * len(steps)]):
            cond = steps[min(k // per, len(steps) - 1)]
            rs = {m: inf(m, fid, cond) for m in show}
            s = rs[show[-1]]["sample"]
            img = camera_view(s) if name.startswith("kitti") else thermal_view(s)
            fig = plt.figure(figsize=(16, 5.0))
            gs = fig.add_gridspec(1, 1 + len(show), width_ratios=[2.3] + [1.0] * len(show))
            a = fig.add_subplot(gs[0, 0])
            if img is not None:
                a.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=1 if img.ndim == 2 else None)
            pres = s["presence"].tolist()
            a.set_title(("camera" if name.startswith("kitti") else "thermal") + " input as the models see it"
                        + ("" if (pres[1] if name.startswith("kitti") else pres[3]) > 0 else "  [MISSING]"), fontsize=9)
            a.set_axis_off()
            for j, m in enumerate(show):
                r = rs[m]
                bev_panel(fig.add_subplot(gs[0, 1 + j]), r, f"{labels[m]}\n{len(r['boxes'])} det. (GT {len(r['sample']['gt_boxes'])}), "
                                                             f"{len(lidar_points(r['sample']))} LiDAR pts")
            fig.suptitle(f"{title}\nframe {fid} - condition: {cond}   (green GT, red detections >= 0.3)", fontsize=10)
            fig.tight_layout()
            frames.append(figure_to_array(fig))
            plt.close(fig)
        write_gif(frames, VIS / name / f"{key}.gif")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["plots", "failures", "gif"])
    ap.add_argument("--suite", type=Path, required=True)
    ap.add_argument("--n", type=int, default=4, help="failure cases per category")
    ap.add_argument("--frames", type=int, default=20, help="GIF frames")
    ap.add_argument("--name", default=None, help="override the suite name (smoke tests)")
    args = ap.parse_args()
    suite = load_suite(args.suite if args.suite.is_absolute() else REPO_ROOT / args.suite)
    if args.name:
        suite["name"] = args.name
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.what == "plots":
        plots(suite)
    elif args.what == "failures":
        failures(suite, args.n, device)
    else:
        gifs(suite, device, args.frames)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
