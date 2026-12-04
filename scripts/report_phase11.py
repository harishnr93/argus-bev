#!/usr/bin/env python
"""Phase 11 report: tables (markdown + CSV) and figures from measured results only.

    python scripts/report_phase11.py

Inputs : results/evaluation/<run>.json (scripts/evaluate_kitti.py), results/evaluation/profile_*.json
         (scripts/profile_phase11.py), results/benchmark/kitti*/ (Phase 10 robustness suites).
Outputs: results/evaluation/tables/{detection_benchmark,ablation,robustness,memory_latency,optimisation}.{md,csv}
         results/visualizations/phase_11/{pareto,stage_latency,pr_curves_final,scaling_memory}.png
A row whose experiment has no result file is written as "not run"; nothing is estimated.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
EV = REPO_ROOT / "results" / "evaluation"
TAB = EV / "tables"
VIS = REPO_ROOT / "results" / "visualizations" / "phase_11"
NR = "not run"
DIFFS = ("easy", "moderate", "hard")

# (row label, run, protocol note)
DETECTION = [
    ("Phase 4 LiDAR pillars (46 m)", "pillars_car_r46"),
    ("Phase 5 LiDAR-only (46 m)", "fusion_lidar_only"),
    ("Phase 5 LiDAR + RGB (46 m)", "fusion_lidar_rgb"),
    ("Phase 5 LiDAR + RGB + depth (46 m)", "fusion_lidar_rgb_depth"),
    ("Phase 5 fixed-weight L+R+D (46 m)", "fusion_lidar_rgb_depth_fixed"),
    ("Phase 6 concat (cached RGB)", "p6_concat"),
    ("Phase 6 fixed weight (cached RGB)", "p6_fixed_weight"),
    ("Phase 6 cross-attention (cached RGB)", "p6_attention"),
    ("LiDAR-only", "p10_lidar_only"),
    ("LiDAR + RGB (concat)", "p11_lidar_rgb"),
    ("LiDAR + RGB + depth (concat)", "p10_concat"),
    ("Fixed fusion", "p7_fixed"),
    ("Cross-attention", "p7_attention"),
    ("Reliability-guided attention", "p7_reliability"),
    ("Reliability + entropy regulariser", "p7_reliability_entropy"),
    ("Reliability + modality dropout", "p7_reliability_dropout"),
    ("Rel. + dropout, 3x3 sup., L1", "p11_rd_l1_nb"),
    ("Rel. + dropout, 3x3 sup., NLL x/y/z", "p11_rd_nll_nb"),
    ("Rel. + dropout, E = 16", "p11_rd_e16"),
    ("Rel. + dropout, window 8", "p11_rd_w8"),
    ("Rel. + dropout, 64 x 64 BEV", "p11_rd_bev64"),
    ("Phase 9 LiDAR L1 (46 m)", "p9_l1_baseline"),
    ("Phase 9 LiDAR NLL x/y/z (46 m)", "p9_nll_xyz"),
    ("Phase 9 LiDAR L1, 3x3 sup. (46 m)", "p9_l1_nb"),
    ("Phase 9 LiDAR NLL x/y/z, 3x3 sup. (46 m)", "p9_nll_xyz_nb"),
]
ABLATION = [  # (group, label, run, reference run for the delta)
    ("Modalities (concat)", "LiDAR only", "p10_lidar_only", None),
    ("Modalities (concat)", "LiDAR + RGB", "p11_lidar_rgb", "p10_lidar_only"),
    ("Modalities (concat)", "LiDAR + RGB + depth", "p10_concat", "p10_lidar_only"),
    ("Modalities (STF, concat)", "LiDAR only (STF)", "stf_lidar_only", None),
    ("Modalities (STF, concat)", "LiDAR + thermal (STF)", "stf_lidar_thermal_concat", "stf_lidar_only"),
    ("Fusion operator (L+R+D)", "Concatenation", "p10_concat", "p10_lidar_only"),
    ("Fusion operator (L+R+D)", "Fixed fusion", "p7_fixed", "p10_lidar_only"),
    ("Fusion operator (L+R+D)", "Cross-attention", "p7_attention", "p10_lidar_only"),
    ("Fusion operator (L+R+D)", "Reliability-guided attention", "p7_reliability", "p10_lidar_only"),
    ("Modality dropout", "Reliability, without dropout", "p7_reliability", None),
    ("Modality dropout", "Reliability, with dropout (0.2)", "p7_reliability_dropout", "p7_reliability"),
    ("Modality dropout (STF thermal)", "Reliability, without thermal dropout", "stf_lidar_thermal_reliability_nodrop", None),
    ("Modality dropout (STF thermal)", "Reliability, with thermal dropout (0.2)", "stf_lidar_thermal_reliability", "stf_lidar_thermal_reliability_nodrop"),
    ("Uncertainty loss (fusion)", "Rel. + dropout, L1", "p11_rd_l1_nb", None),
    ("Uncertainty loss (fusion)", "Rel. + dropout, NLL x/y/z", "p11_rd_nll_nb", "p11_rd_l1_nb"),
    ("Uncertainty loss (LiDAR, 46 m)", "L1", "p9_l1_nb", None),
    ("Uncertainty loss (LiDAR, 46 m)", "NLL x/y/z", "p9_nll_xyz_nb", "p9_l1_nb"),
]
OPTIM = [("Default (E 32, window 4, 128 x 128)", "p7_reliability_dropout"), ("E = 16", "p11_rd_e16"),
         ("Window 8 x 8", "p11_rd_w8"), ("64 x 64 BEV (0.64 m cells)", "p11_rd_bev64")]


def load_eval(name: str) -> dict | None:
    p = EV / f"{name}.json"
    return json.loads(p.read_text()) if p.is_file() else None


def region_of(e: dict) -> dict:
    """Common 40.96 m region if evaluated there, else the native one (STF, and models whose native region is it)."""
    return e["regions"].get("common", e["regions"]["native"])


def ap(e: dict | None, metric: str, diff: str, key: str = "ap_r40", region: str | None = None) -> float | None:
    if e is None:
        return None
    reg = e["regions"][region] if region else region_of(e)
    try:
        return float(reg["official"][e["class"]][metric][diff][key])
    except KeyError:
        return None


def f(v, nd=2) -> str:
    return NR if v is None else f"{v:.{nd}f}"


def write_table(name: str, header: list[str], rows: list[list], note: str = "") -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    with (TAB / f"{name}.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    (TAB / f"{name}.md").write_text((note + "\n\n" if note else "") + "\n".join(md) + "\n")
    print(f"wrote {TAB / name}.md ({len(rows)} rows)")


def detection_table() -> None:
    rows = []
    for label, run in DETECTION:
        e = load_eval(run)
        if e is None:
            rows.append([label, run] + [NR] * 10)
            continue
        reg = "common" if "common" in e["regions"] else "native"
        rows.append([label, run, *(f(ap(e, "3d", d)) for d in DIFFS), *(f(ap(e, "bev", d)) for d in DIFFS),
                     f(ap(e, "2d", "moderate")), f(ap(e, "aos", "moderate")), f(ap(e, "3d", "moderate", "ap_r11")),
                     "common" if reg == "native" else f"common (native {e['regions']['native']['region_xy'][2]:.2f} m)"])
    for label, run in (("LiDAR-only (STF)", "stf_lidar_only"), ("LiDAR + thermal concat (STF)", "stf_lidar_thermal_concat"),
                       ("LiDAR + thermal attention (STF)", "stf_lidar_thermal_attention"),
                       ("LiDAR + thermal reliability (STF)", "stf_lidar_thermal_reliability_nodrop"),
                       ("LiDAR + thermal reliability + dropout (STF)", "stf_lidar_thermal_reliability")):
        e = load_eval(run)
        rows.append([label, run] + ([NR] * 10 if e is None else
                    [*(f(ap(e, "3d", d)) for d in DIFFS), *(f(ap(e, "bev", d)) for d in DIFFS), f(ap(e, "2d", "moderate")),
                     f(ap(e, "aos", "moderate")), f(ap(e, "3d", "moderate", "ap_r11")), "STF native"]))
    write_table("detection_benchmark", ["Model", "Run", "3D Easy", "3D Mod.", "3D Hard", "BEV Easy", "BEV Mod.", "BEV Hard",
                                        "2D Mod.", "AOS Mod.", "3D Mod. R11", "Eval. region"], rows,
                "Car, IoU 0.7, official KITTI devkit, AP|R40 unless marked R11; KITTI: fixed val split (3,814 frames), common "
                "region x 0-40.96, y -20.48-20.48 m; STF: clear-weather val, native region, 2D heights rescaled to the KITTI focal length.")


def ablation_table() -> None:
    rows = []
    for group, label, run, ref in ABLATION:
        e, r = load_eval(run), (load_eval(ref) if ref else None)
        m3, mb = ap(e, "3d", "moderate"), ap(e, "bev", "moderate")
        d3 = None if (ref is None or m3 is None or ap(r, "3d", "moderate") is None) else m3 - ap(r, "3d", "moderate")
        rows.append([group, label, run, *(f(ap(e, "3d", d)) for d in DIFFS), f(mb),
                     "-" if ref is None else (NR if d3 is None else f"{d3:+.2f}"), ref or "-"])
    write_table("ablation", ["Ablation", "Variant", "Run", "3D Easy", "3D Mod.", "3D Hard", "BEV Mod.", "Δ 3D Mod.", "vs"], rows,
                "Official KITTI devkit, Car IoU 0.7, AP|R40, fixed val split; single training runs (differences of 1-2 AP are "
                "within run-to-run variance).")


def robustness_table() -> None:
    rows = []
    for suite in ("kitti", "kitti_final", "stf"):
        p = REPO_ROOT / "results" / "benchmark" / suite / "summary.json"
        if not p.is_file():
            continue
        s = json.loads(p.read_text())
        for m, v in s["models"].items():
            if suite == "kitti_final" and m != "final":      # the other kitti_final models are the 'kitti' suite runs (symlinked)
                continue
            g = lambda k: v.get(k)  # noqa: E731
            cell = lambda k: NR if g(k) is None else f"{100 * g(k)['value']:.1f} [{100 * g(k)['ci95'][0]:.1f}, {100 * g(k)['ci95'][1]:.1f}]"  # noqa: E731
            rows.append([suite, v.get("label", m), f(v["clean_3d"]), cell("mean_retention_rgb"), cell("mean_retention_depth"),
                         cell("mean_retention_lidar"), cell("mean_retention_thermal"), cell("mean_retention_assumed_calibration"),
                         cell("mean_retention_physical_motion"), cell("mean_retention_unseen_in_training")])
    write_table("robustness", ["Suite", "Model", "Clean 3D Mod.", "RGB", "Depth", "LiDAR", "Thermal", "Assumed calib.",
                               "Physical motion", "Unseen in training"], rows,
                "Phase 10 protocol (own evaluator, AP|R40, 500 KITTI val frames / 808 STF frames): mean retention AP_c / AP_clean in % "
                "with paired-bootstrap 95 % CI; 'not run' = the modality is not an input of that suite. kitti_final = the same "
                "corruptions / frames / seeds for the Phase 11 final model (its LiDAR-only and reliability + dropout references "
                "are the 'kitti' rows). The clean column uses the Phase 10 evaluator on 500 frames, not the official devkit.")


def memory_latency_table() -> dict:
    st = json.loads((EV / "profile_stages.json").read_text())["results"] if (EV / "profile_stages.json").is_file() else []
    tr = json.loads((EV / "profile_train.json").read_text())["results"] if (EV / "profile_train.json").is_file() else []
    trm = {x["run"]: x for x in tr}
    opt = {(x["run"], x["precision"]): x for x in load_profile("profile_stages_optimized.json")}
    rows, by = [], {}
    for x in st:
        by[(x["run"], x["precision"])] = x
    runs = list(dict.fromkeys(x["run"] for x in st))
    for run in runs:
        a, h = by.get((run, "fp32")), by.get((run, "fp16 autocast"))
        t = trm.get(run)
        rows.append([run, f"{a['parameters']['registered'] / 1e6:.3f}", f"{a['parameters']['frozen_rgb_encoder'] / 1e6:.3f}",
                     f(a["end_to_end_ms"]["median"], 1), f(a["end_to_end_ms"]["p90"], 1),
                     f(h["end_to_end_ms"]["median"], 1) if h else NR,
                     f(opt[(run, "fp32")]["end_to_end_ms"]["median"], 1) if (run, "fp32") in opt else NR,
                     f(a["peak_allocated_mb"], 0), f(a["peak_reserved_mb"], 0),
                     NR if t is None else f(t.get("step_ms_median"), 1), NR if t is None else f(t.get("data_ms_per_sample_median"), 1),
                     NR if t is None else f(t.get("peak_allocated_mb"), 0), NR if t is None else f(t.get("peak_reserved_mb"), 0)])
    write_table("memory_latency", ["Run", "Params [M]", "Frozen encoder [M]", "Infer. FP32 median [ms]", "Infer. FP32 p90 [ms]",
                                   "Infer. FP16 median [ms]", "Infer. FP32 median after code opt. [ms]", "Infer. peak alloc. [MB]", "Infer. peak reserved [MB]",
                                   "Train step median [ms]", "Data / sample [ms]", "Train peak alloc. [MB]", "Train peak reserved [MB]"], rows,
                "GTX 1650 Ti (4 GB), batch 1, idle GPU. Inference: host->device copy + forward + decode/NMS, CUDA events, median over "
                "real val frames. Training: forward + loss + backward + clip + AdamW step with the batch on the GPU; data = CPU "
                "loading / augmentation per sample (runs in parallel workers during training). 'After code opt.': same weights "
                "with the Phase 11 fused camera-BEV aggregation and pre-filtered CPU NMS (see code_optimisation table).")
    return by


def load_profile(name: str) -> list[dict]:
    p = EV / name
    return json.loads(p.read_text())["results"] if p.is_file() else []


def code_optimisation_table() -> None:
    """Before / after the Phase 11 code changes (same weights, same frames, idle GPU), plus the cached-encoder check."""
    before = {(x["run"], x["precision"]): x for x in load_profile("profile_stages.json")}
    after = {(x["run"], x["precision"]): x for x in load_profile("profile_stages_optimized.json")}
    rows = []
    for (run, prec), a in after.items():
        if prec != "fp32" or (run, prec) not in before:
            continue
        b = before[(run, prec)]
        sb, sa = b["stages_ms_median"], a["stages_ms_median"]
        rows.append([run, f(sb.get("camera_bev_projection"), 1) if "camera_bev_projection" in sb else "-",
                     f(sa.get("camera_bev_projection"), 1) if "camera_bev_projection" in sa else "-",
                     f(sb.get("decode_nms"), 1), f(sa.get("decode_nms"), 1),
                     f(b["end_to_end_ms"]["median"], 1), f(a["end_to_end_ms"]["median"], 1),
                     f"{100 * (1 - a['end_to_end_ms']['median'] / b['end_to_end_ms']['median']):.0f} %"])
    write_table("code_optimisation", ["Run", "Camera->BEV before [ms]", "after [ms]", "Decode + NMS before [ms]", "after [ms]",
                                      "End-to-end before [ms]", "after [ms]", "Reduction"], rows,
                "FP32, batch 1, idle GPU, median over the same val frames. Changes: one scatter for all mean-reduced camera "
                "channels instead of five aggregations; NMS IoU only for box pairs whose circumscribed circles overlap, on the "
                "CPU (the dense GPU IoU was launch-bound at ~5 ms). Both are exact up to float rounding (unit tests).")
    rows = []
    for run in ("p11_rd_nll_nb", "p10_lidar_only"):
        e0, e1 = load_eval(run), load_eval(run + "_optimized")
        rows.append([run] + [f(ap(e, m, d)) if e else NR for m in ("3d", "bev") for e in (e0, e1) for d in ("moderate",)]
                    + [NR if not (e0 and e1) else f"{max(abs(ap(e1, m, d) - ap(e0, m, d)) for m in ('2d', 'bev', '3d') for d in DIFFS):.3f}"])
    write_table("code_optimisation_accuracy", ["Run", "3D Mod. before", "3D Mod. after", "BEV Mod. before", "BEV Mod. after",
                                               "max abs. Δ AP (2D, BEV, 3D; E, M, H)"], rows,
                "Official KITTI AP|R40 on the full val split, before / after the code optimisations (same checkpoint).")
    c = load_profile("profile_cache.json")
    rows = [[x["run"], f(x["online"]["gpu_ms_median"], 1), f(x["cached"]["gpu_ms_median"], 1),
             f(x["online"]["data_ms_per_sample_median"], 1), f(x["cached"]["data_ms_per_sample_median"], 1),
             f"{x['feature_max_abs_diff']:.4f}", f"{x['feature_rel_rms_diff']:.1e}", x["frames_with_identical_detections_5cm"]] for x in c]
    write_table("encoder_cache", ["Run", "GPU online [ms]", "GPU cached [ms]", "Data online [ms]", "Data cached [ms]",
                                  "Feature max abs. Δ", "Feature rel. RMS Δ", "Same detections (5 cm)"], rows,
                "Frozen ResNet-18 layer-2 features computed online vs read from the Phase 3 cache (fusion.online_rgb=false). "
                "The cache only applies to undegraded images: image corruptions need the online encoder.")


def optimisation_table() -> None:
    rows = []
    st = json.loads((EV / "profile_stages.json").read_text())["results"] if (EV / "profile_stages.json").is_file() else []
    by = {(x["run"], x["precision"]): x for x in st}
    base = load_eval("p7_reliability_dropout")
    for label, run in OPTIM:
        e = load_eval(run)
        p = by.get((run, "fp32"))
        rows.append([label, run, f(ap(e, "3d", "moderate")), f(ap(e, "bev", "moderate")),
                     NR if (e is None or base is None) else f"{ap(e, '3d', 'moderate') - ap(base, '3d', 'moderate'):+.2f}",
                     NR if p is None else f(p["end_to_end_ms"]["median"], 1), NR if p is None else f(p["stages_ms_median"].get("fusion"), 1),
                     NR if p is None else f(p["peak_allocated_mb"], 0)])
    for run in ("p7_reliability_dropout", "p11_rd_nll_nb", "p10_lidar_only"):
        e, p = load_eval(run + "_fp16"), by.get((run, "fp16 autocast"))
        base_run = load_eval(run)
        rows.append(["FP16 autocast inference (same weights)", run, f(ap(e, "3d", "moderate")), f(ap(e, "bev", "moderate")),
                     NR if (e is None or base_run is None) else f"{ap(e, '3d', 'moderate') - ap(base_run, '3d', 'moderate'):+.2f} (vs FP32)",
                     NR if p is None else f(p["end_to_end_ms"]["median"], 1), NR if p is None else f(p["stages_ms_median"].get("fusion"), 1),
                     NR if p is None else f(p["peak_allocated_mb"], 0)])
    for label in ("INT8 quantisation", "TensorRT"):
        rows.append([label, "-", NR, NR, NR, NR, NR, NR])
    write_table("optimisation", ["Variant", "Run", "3D Mod.", "BEV Mod.", "Δ 3D vs default", "Latency median [ms]", "Fusion [ms]",
                                 "Peak alloc. [MB]"], rows,
                "Official KITTI AP|R40 (Car, IoU 0.7); latency / memory from profile_phase11.py stages (idle GPU). "
                "Quantisation and TensorRT are deliberately not applied (optional, separate experiments).")


def pareto(by: dict) -> None:
    """FP32 points at the current (post-code-optimisation) latency, FP16 autocast as hollow markers; front over FP32 only."""
    opt = {(x["run"], x["precision"]): x for x in load_profile("profile_stages_optimized.json")}
    pts = []
    for (run, prec), x in by.items():
        e = load_eval(run if prec == "fp32" else run + "_fp16")
        a = ap(e, "3d", "moderate")
        if a is None or e["dataset"] != "kitti":
            continue
        cur = opt.get((run, prec), x) if prec == "fp32" else x
        pts.append({"lat": cur["end_to_end_ms"]["median"], "ap": a, "mb": cur["peak_allocated_mb"], "fp16": prec != "fp32",
                    "name": run.replace("p11_", "").replace("p10_", "").replace("p7_", "") + (" (FP16)" if prec != "fp32" else "")})
    if not pts:
        return
    VIS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5.8))
    f32 = [p for p in pts if not p["fp16"]]
    front = [p for p in f32 if not any((q["lat"] <= p["lat"] and q["ap"] > p["ap"]) or (q["lat"] < p["lat"] and q["ap"] >= p["ap"]) for q in f32)]
    front.sort(key=lambda p: p["lat"])
    ax.step([p["lat"] for p in front], [p["ap"] for p in front], where="post", color="0.4", ls="--", lw=1, zorder=2, label="Pareto front (FP32)")
    lo, hi = min(p["mb"] for p in pts), max(p["mb"] for p in pts)
    sc = ax.scatter([p["lat"] for p in f32], [p["ap"] for p in f32], c=[p["mb"] for p in f32], cmap="viridis", vmin=lo, vmax=hi, s=60, zorder=3, label="FP32")
    h16 = [p for p in pts if p["fp16"]]
    ax.scatter([p["lat"] for p in h16], [p["ap"] for p in h16], facecolors="none", edgecolors=plt.get_cmap("viridis")((np.array([p["mb"] for p in h16]) - lo) / max(hi - lo, 1)),
               s=60, lw=1.5, zorder=3, label="FP16 autocast (same weights)")
    for p in pts:
        ax.annotate(p["name"], (p["lat"], p["ap"]), fontsize=7, xytext=(4, 3), textcoords="offset points",
                    fontweight="bold" if p in front else "normal")
    plt.colorbar(sc, ax=ax, label="peak allocated VRAM, inference [MB]")
    ax.set_xlim(right=max(p["lat"] for p in pts) * 1.18)
    ax.set(xlabel="inference latency, batch 1, median [ms] (copy + forward + decode/NMS, GTX 1650 Ti, Phase 11 code)",
           ylabel="3D AP|R40 moderate (official KITTI, Car IoU 0.7)", title="Accuracy vs compute (KITTI val, 3,814 frames, common 40.96 m region)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(VIS / "pareto.png", dpi=120)
    plt.close(fig)
    print("wrote pareto.png")


def stage_plot(by: dict) -> None:
    from matplotlib.patches import Patch
    opt = {(x["run"], x["precision"]): x for x in load_profile("profile_stages_optimized.json")}
    runs = [r for (r, p) in by if p == "fp32"]
    if not runs:
        return
    keys = ["host_to_device_copy", "lidar_pillar_encoder", "lidar_bev_backbone", "rgb_encoder", "depth_encoder", "camera_bev_projection",
            "thermal_encoder", "thermal_bev_projection", "fusion", "detection_head", "decode_nms"]
    present = set()
    for d in (by, opt):
        for x in d.values():
            present |= set(x["stages_ms_median"])
    keys = [k for k in keys if k in present] + sorted(present - set(keys) - {"model_forward"})
    cmap = plt.get_cmap("tab20")
    colour = {k: cmap(i) for i, k in enumerate(keys)}
    panels = [("FP32 (before code opt.)", by, "fp32"), ("FP32 (after code opt.)", opt, "fp32"), ("FP16 autocast (before)", by, "fp16 autocast")]
    fig, axes = plt.subplots(1, 3, figsize=(18, 0.45 * len(runs) + 2.2), sharey=True)
    for ax, (title, src, prec) in zip(axes, panels):
        for i, r in enumerate(runs):
            x = src.get((r, prec))
            if x is None:
                continue
            left = 0.0
            for key in keys:
                v = x["stages_ms_median"].get(key, 0.0)
                if v > 0:
                    ax.barh(i, v, left=left, color=colour[key])
                    left += v
            ax.text(left + 0.5, i, f"{x['end_to_end_ms']['median']:.1f}", va="center", fontsize=6)
        ax.set_yticks(range(len(runs)))
        ax.set_yticklabels(runs, fontsize=8)
        ax.set(xlabel="median latency per stage [ms] (label: end-to-end median)", title=title)
        ax.grid(alpha=0.3, axis="x")
    xmax = max(ax.get_xlim()[1] for ax in axes[:2])
    for ax in axes[:2]:
        ax.set_xlim(0, xmax)
    fig.legend([Patch(color=colour[k]) for k in keys], keys, fontsize=8, ncol=6, loc="lower center")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    VIS.mkdir(parents=True, exist_ok=True)
    fig.savefig(VIS / "stage_latency.png", dpi=120)
    plt.close(fig)
    print("wrote stage_latency.png")


def scaling_plot() -> None:
    p = EV / "profile_scaling.json"
    if not p.is_file():
        return
    res = json.loads(p.read_text())["results"]
    rows = []
    for x in res:
        rows.append([x["name"], x["reason"], x["status"], "x".join(map(str, x.get("bev_hw", []))) or "-",
                     f(x.get("step_ms_median"), 1) if x["status"] == "ok" else "OOM", f(x.get("peak_allocated_mb"), 0), f(x.get("peak_reserved_mb"), 0),
                     x.get("error", "")[:80]])
    write_table("scaling", ["Configuration", "Purpose", "Status", "BEV", "Train step [ms]", "Train peak alloc. [MB]",
                            "Train peak reserved [MB]", "Error"], rows,
                "One training step (batch 1, FP32, random init; real KITTI samples) per configuration on the 4 GB GTX 1650 Ti.")
    fig, ax = plt.subplots(figsize=(9, 4))
    names = [x["name"] for x in res]
    ax.barh(names, [x.get("peak_reserved_mb", 0) for x in res], color=["#c0392b" if x["status"] != "ok" else "#2c7fb8" for x in res])
    ax.axvline(4096, color="k", ls="--", lw=1)
    ax.text(4096, -0.6, " 4 GB", fontsize=8)
    ax.set(xlabel="peak reserved VRAM in one training step [MB] (red: out of memory)", title="Configurations vs the 4 GB limit")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(VIS / "scaling_memory.png", dpi=120)
    plt.close(fig)


def pr_plot(run: str) -> None:
    e = load_eval(run)
    if e is None:
        return
    reg = region_of(e)["official"][e["class"]]
    r = np.linspace(0, 1, 41)
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True)
    for ax, m in zip(axes, ("2d", "aos", "bev", "3d")):
        for d, c in zip(DIFFS, ("#2ca25f", "#2c7fb8", "#c0392b")):
            if m in reg:
                ax.plot(r, reg[m][d]["precision"], color=c, label=f"{d}: {reg[m][d]['ap_r40']:.1f}")
        ax.set(title={"2d": "2D (projected boxes)", "aos": "AOS", "bev": "BEV IoU 0.7", "3d": "3D IoU 0.7"}[m], xlabel="recall", xlim=(0, 1), ylim=(0, 1.02))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower left", title="AP|R40")
    axes[0].set_ylabel("precision (orientation similarity for AOS)")
    fig.suptitle(f"{run}: official KITTI devkit precision-recall, Car, val split", fontsize=10)
    fig.tight_layout()
    VIS.mkdir(parents=True, exist_ok=True)
    fig.savefig(VIS / f"pr_curves_{run}.png", dpi=120)
    plt.close(fig)
    print(f"wrote pr_curves_{run}.png")


def main() -> int:
    detection_table()
    ablation_table()
    robustness_table()
    by = memory_latency_table()
    optimisation_table()
    code_optimisation_table()
    scaling_plot()
    pareto(by)
    stage_plot(by)
    final = sys.argv[1] if len(sys.argv) > 1 else "p11_rd_nll_nb"
    pr_plot(final)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
