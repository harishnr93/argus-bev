#!/usr/bin/env python
"""Phase 7 visualizations (results/visualizations/phase_07/).

  reliability_maps_<id>.png       w_LiDAR / w_RGB / w_depth and the camera gate per BEV cell for the same
                                  frame under clean, dark RGB, noisy depth and LiDAR dropout (model D)
  clean_vs_degraded_<id>.png      A fixed / B attention / C reliability / D reliability + dropout:
                                  predictions on clean vs degraded inputs (BEV)
  sensor_dropout.gif              val frames x {all sensors, no RGB, no depth, no camera, LiDAR -60%, -90%}:
                                  input image, D's predictions and its modality weights
  weight_distributions.png        histograms of the per-cell weights (C, D) by condition       [robustness JSON]
  weights_vs_severity.png         mean weight on fully observed cells vs corruption severity  [robustness JSON]
  robustness_vs_severity.png      3D AP vs corruption severity and with missing modalities    [robustness JSON]
  depth_reliability_check.png     depth weight vs independent stereo-vs-LiDAR depth error      [robustness JSON]

    python scripts/visualize_reliability.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from visualize_fusion import boxes_bev, lidar_points  # noqa: E402

from argus_bev.datasets.kitti_lidar import collate, to_device  # noqa: E402
from argus_bev.evaluation.decode import decode_detections  # noqa: E402
from argus_bev.robustness.corruptions import KINDS, SEVERITY, plan_name  # noqa: E402
from argus_bev.training.train_detector import build_dataset, build_model  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402
from argus_bev.visualization.kitti import figure_to_array  # noqa: E402

log = get_logger("visualize_reliability")
RUNS = {"A fixed": "p7_fixed", "B attention": "p7_attention", "C reliability": "p7_reliability",
        "D reliability + dropout": "p7_reliability_dropout", "C + entropy reg.": "p7_reliability_entropy"}
COLORS = {"A fixed": "#5a9367", "B attention": "#2c7fb8", "C reliability": "#e6550d", "D reliability + dropout": "#c0392b",
          "C + entropy reg.": "#9e9ac8"}
MOD_COL = {"lidar": "#2c7fb8", "rgb": "#e6550d", "depth": "#31a354"}
GT_C, PR_C = "#00e676", "#ff1744"
KIND_LABEL = {"rgb_dark": "RGB darkness (intensity x)", "rgb_blur": "RGB blur (sigma px)", "depth_noise": "depth: disparity noise (sigma px)",
              "depth_invalid": "depth: invalid fraction", "lidar_dropout": "LiDAR point dropout fraction"}


def save(fig, path: Path, dpi: int = 110) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    log.info("wrote %s", path)


def load(run: str, device):
    ck = torch.load(REPO_ROOT / f"checkpoints/{run}/latest.pt", map_location="cpu", weights_only=False)
    m = build_model(ck["config"]).to(device).eval()
    m.load_state_dict(ck["model"])
    return m, ck["config"]


class Runner:
    """One dataset per config; runs a model on a frame under a corruption plan."""

    def __init__(self, root: Path, device) -> None:
        self.root, self.device, self.ds = root, device, {}

    def __call__(self, model, cfg, fid: str, plan: dict | None) -> dict:
        key = (id(cfg), fid)
        if key not in self.ds:
            self.ds[key] = build_dataset(self.root, [fid], cfg, False, int(cfg["experiment"]["seed"]))
        ds = self.ds[key]
        ds.set_eval_plan(plan)
        s = ds[0]
        rel = getattr(model.fusion, "reliability", None) is not None
        model.fusion.store_attention = rel
        with torch.inference_mode():
            o = model(to_device(collate([s]), self.device))
            d = cfg["decode"]
            det = decode_detections(o, model.head_grid, d["score_threshold"], d["top_k"], d["nms_iou"], d["max_detections"])[0]
        r = {"sample": s, "det": {k: v.cpu() for k, v in det.items()}}
        if rel:
            L = model.fusion.last
            r.update(weights=L["weights"][0].cpu(), valid={m: v[0, 0].cpu() for m, v in L["valid"].items()},
                     gate=L["gate"][0, 0].cpu(), covered=L["covered"][0, 0].cpu())
        return r


def ext(g):
    return (g.x_range[0], g.x_range[1], g.y_range[0], g.y_range[1])


def weight_map(r, k: int, m: str) -> np.ndarray:
    return np.where(r["valid"][m].numpy(), r["weights"][k].numpy(), np.nan)


def plot_reliability_maps(model, cfg, run: Runner, fid: str, out: Path) -> None:
    plans = [None, {"kind": "rgb_dark", "severity": 3}, {"kind": "depth_noise", "severity": 3},
             {"kind": "lidar_dropout", "severity": 3}, {"drop": "rgb"}]
    g = model.head_grid
    fig, axes = plt.subplots(len(plans), 5, figsize=(22, 3.6 * len(plans)), gridspec_kw={"width_ratios": [2.4, 1, 1, 1, 1]},
                             layout="constrained")
    cm = matplotlib.colormaps["viridis"].copy()
    cm.set_bad("#202020")
    for row, plan in enumerate(plans):
        r = run(model, cfg, fid, plan)
        img = r["sample"]["image"].permute(1, 2, 0).numpy()
        a = axes[row, 0]
        a.imshow(img if r["sample"]["presence"][1] > 0 else np.zeros_like(img))
        a.set_title(f"{plan_name(plan or {})}: network image" + (" (RGB missing)" if r["sample"]["presence"][1] == 0 else ""), fontsize=10)
        a.set_axis_off()
        for k, (m, lab) in enumerate((("lidar", "w LiDAR"), ("rgb", "w RGB"), ("depth", "w depth"))):
            ax = axes[row, 1 + k]
            im = ax.imshow(weight_map(r, k, m), origin="lower", extent=ext(g), cmap=cm, vmin=0, vmax=1)
            v = r["valid"][m]
            mean = float(r["weights"][k][v].mean()) if v.any() else float("nan")
            ax.set_title(f"{lab} (mean on valid cells {mean:.2f})", fontsize=9)
        ax = axes[row, 4]
        gm = np.where(r["covered"].numpy(), r["gate"].numpy(), np.nan)
        im2 = ax.imshow(gm, origin="lower", extent=ext(g), cmap="magma", vmin=0, vmax=1)
        ax.set_title(f"camera gate g (mean {np.nanmean(gm) if np.isfinite(gm).any() else float('nan'):.2f})", fontsize=9)
        for ax in axes[row, 1:]:
            boxes_bev(ax, r["sample"]["gt_boxes"], GT_C, lw=0.7)
            ax.set(xlim=g.x_range, ylim=g.y_range, aspect="equal")
            ax.tick_params(labelsize=7)
    fig.colorbar(im, ax=axes[:, 1:4], shrink=0.5, label="modality weight w_m (softmax over valid modalities)")
    fig.colorbar(im2, ax=axes[:, 4], shrink=0.5, label="gate")
    fig.suptitle(f"KITTI {fid}: reliability weights of model D under controlled degradation (dark grey = modality invalid in the cell)", fontsize=12)
    save(fig, out / f"reliability_maps_{fid}.png", dpi=80)


def plot_clean_vs_degraded(models: dict, run: Runner, fid: str, out: Path, plans=None) -> None:
    plans = plans or [None, {"kind": "rgb_dark", "severity": 3}, {"kind": "lidar_dropout", "severity": 3}, {"drop": "camera"}]
    fig, axes = plt.subplots(len(plans), len(models), figsize=(4.6 * len(models), 4.4 * len(plans)), squeeze=False)
    for c, (name, (model, cfg)) in enumerate(models.items()):
        g = model.head_grid
        for rI, plan in enumerate(plans):
            r = run(model, cfg, fid, plan)
            a = axes[rI, c]
            a.set_facecolor("black")
            lid = lidar_points(r["sample"])
            a.scatter(lid[:, 0], lid[:, 1], s=0.2, c="0.6", linewidths=0)
            boxes_bev(a, r["sample"]["gt_boxes"], GT_C, lw=1.0)
            boxes_bev(a, r["det"]["boxes"], PR_C, lw=1.0, scores=r["det"]["scores"])
            a.set(xlim=g.x_range, ylim=g.y_range, aspect="equal")
            a.tick_params(labelsize=7)
            a.set_title(f"{name} | {plan_name(plan or {})}: {len(r['det']['boxes'])} det.", fontsize=9)
    fig.suptitle(f"KITTI {fid}: clean vs degraded inputs (GT green, predictions red with scores)", fontsize=12)
    fig.tight_layout()
    save(fig, out / f"clean_vs_degraded_{fid}.png", dpi=85)


def sensor_dropout_gif(model, cfg, run: Runner, fids: list[str], out: Path) -> None:
    plans = [None, {"drop": "rgb"}, {"drop": "depth"}, {"drop": "camera"}, {"kind": "lidar_dropout", "severity": 2},
             {"kind": "lidar_dropout", "severity": 3}]
    g = model.head_grid
    frames = []
    cm = matplotlib.colormaps["viridis"].copy()
    cm.set_bad("#202020")
    for fid in fids:
        for plan in plans:
            r = run(model, cfg, fid, plan)
            s = r["sample"]
            fig = plt.figure(figsize=(16, 5.2), dpi=70)
            gs = fig.add_gridspec(2, 5, width_ratios=[2.2, 1.5, 1, 1, 1], height_ratios=[1, 1])
            a = fig.add_subplot(gs[0, 0])
            img = s["image"].permute(1, 2, 0).numpy()
            a.imshow(img if s["presence"][1] > 0 else np.zeros_like(img))
            a.set_axis_off()
            a.set_title("RGB " + ("MISSING" if s["presence"][1] == 0 else "present"), fontsize=10,
                        color="#c0392b" if s["presence"][1] == 0 else "black")
            a = fig.add_subplot(gs[1, 0])
            d = np.where(s["valid"].numpy(), s["depth"].numpy(), np.nan)
            a.imshow(d if s["presence"][2] > 0 else np.full_like(d, np.nan), cmap="turbo_r", vmin=2, vmax=50)
            a.set_facecolor("black")
            a.set_axis_off()
            a.set_title("stereo depth " + ("MISSING" if s["presence"][2] == 0 else "present"), fontsize=10,
                        color="#c0392b" if s["presence"][2] == 0 else "black")
            b = fig.add_subplot(gs[:, 1])
            b.set_facecolor("black")
            lid = lidar_points(s)
            b.scatter(lid[:, 0], lid[:, 1], s=0.3, c="0.6", linewidths=0)
            boxes_bev(b, s["gt_boxes"], GT_C, lw=1.0)
            boxes_bev(b, r["det"]["boxes"], PR_C, lw=1.0)
            b.set(xlim=g.x_range, ylim=g.y_range, aspect="equal")
            b.tick_params(labelsize=7)
            b.set_title(f"D: {len(r['det']['boxes'])} detections ({len(lid)} LiDAR pts)", fontsize=10)
            for k, m in enumerate(("lidar", "rgb", "depth")):
                ax = fig.add_subplot(gs[:, 2 + k])
                ax.imshow(weight_map(r, k, m), origin="lower", extent=ext(g), cmap=cm, vmin=0, vmax=1)
                ax.set(xlim=g.x_range, ylim=g.y_range, aspect="equal")
                ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(f"w {m}", fontsize=10)
            fig.suptitle(f"KITTI {fid} (val) - condition: {plan_name(plan or {})}", fontsize=13)
            fig.tight_layout()
            frames.append(figure_to_array(fig))
            plt.close(fig)
    imageio.mimsave(out / "sensor_dropout.gif", frames, duration=1.1, loop=0)
    log.info("wrote %s (%d frames)", out / "sensor_dropout.gif", len(frames))


def _sev_axis(kind: str) -> list[float]:
    base = {"rgb_dark": 1.0}.get(kind, 0.0)
    return [base] + [SEVERITY[kind][s] for s in (1, 2, 3)]


def plot_from_report(rep: dict, out: Path) -> None:
    runs = {n: rep["runs"][r] for n, r in RUNS.items() if r in rep["runs"]}
    # robustness vs severity
    fig, axes = plt.subplots(1, 6, figsize=(27, 4.6))
    for ax, kind in zip(axes, KINDS):
        xs = _sev_axis(kind)
        for name, R in runs.items():
            c = R["conditions"]
            ys = [c["clean"]["ap"]["3d_moderate_iou0.7"]] + [c[f"{kind}_s{s}"]["ap"]["3d_moderate_iou0.7"] for s in (1, 2, 3)]
            ax.plot(xs, ys, marker="o", color=COLORS[name], label=name, lw=1.6, ls="--" if "entropy" in name else "-")
        ax.set(title=KIND_LABEL[kind], xlabel="severity parameter", ylabel="3D AP|R40 mod. [%]")
        if kind == "rgb_dark":
            ax.invert_xaxis()
        ax.grid(alpha=0.3)
    ax = axes[5]
    conds = ["clean", "no_rgb", "no_depth", "no_camera"]
    wbar = 0.8 / len(runs)
    for k, (name, R) in enumerate(runs.items()):
        ax.bar(np.arange(4) + k * wbar, [R["conditions"][c]["ap"]["3d_moderate_iou0.7"] for c in conds], wbar, color=COLORS[name], label=name)
    ax.set_xticks(np.arange(4) + 0.4 - wbar / 2, conds)
    ax.set(title="complete modality dropout", ylabel="3D AP|R40 mod. [%]")
    lo = min(R["conditions"][c]["ap"]["3d_moderate_iou0.7"] for R in runs.values() for c in conds)
    ax.set_ylim(max(0, lo - 5), None)
    ax.grid(alpha=0.3, axis="y")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Phase 7: robustness on {len(rep.get('frames', []))} val frames (identical corrupted inputs for every model; single training runs)", fontsize=11)
    fig.tight_layout()
    save(fig, out / "robustness_vs_severity.png")

    rel = {n: R for n, R in runs.items() if "mean_weight" in R["conditions"]["clean"]}
    if not rel:
        return
    # weights vs severity (fully observed cells: no composition effect)
    fig, axes = plt.subplots(len(rel), 5, figsize=(24, 3.6 * len(rel)), squeeze=False)
    for row, (name, R) in enumerate(rel.items()):
        for ax, kind in zip(axes[row], KINDS):
            xs = _sev_axis(kind)
            c = R["conditions"]
            for m in ("lidar", "rgb", "depth"):
                ys = [c["clean"]["mean_weight_full_cells"][m]] + [c[f"{kind}_s{s}"]["mean_weight_full_cells"][m] for s in (1, 2, 3)]
                ax.plot(xs, ys, "o-", color=MOD_COL[m], label=f"w {m}")
            gs = [c["clean"]["mean_gate_covered"]] + [c[f"{kind}_s{s}"]["mean_gate_covered"] for s in (1, 2, 3)]
            ax.plot(xs, gs, "s--", color="k", label="camera gate g", lw=1)
            ax.set(title=f"{name}: {KIND_LABEL[kind]}", ylim=(0, 1), xlabel="severity parameter")
            if kind == "rgb_dark":
                ax.invert_xaxis()
            ax.grid(alpha=0.3)
        axes[row, 0].set_ylabel("mean weight (cells where all\npresent modalities are valid)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Reliability weights vs corruption severity (does the corrupted modality lose weight?)", fontsize=12)
    fig.tight_layout()
    save(fig, out / "weights_vs_severity.png")

    # weight distributions
    groups = ["clean", "rgb_dark_s3", "rgb_blur_s3", "depth_noise_s3", "depth_invalid_s3", "lidar_dropout_s3", "no_rgb"]
    fig, axes = plt.subplots(len(rel), 3, figsize=(18, 3.8 * len(rel)), squeeze=False)
    edges = np.linspace(0, 1, 21)
    cmap = matplotlib.colormaps["tab10"]
    for row, (name, R) in enumerate(rel.items()):
        for ax, m in zip(axes[row], ("lidar", "rgb", "depth")):
            for k, gname in enumerate(groups):
                h = np.array(R["conditions"][gname]["weight_hist"][m], float)
                if h.sum() == 0:
                    continue
                ax.step(edges[:-1], h / h.sum(), where="post", color=cmap(k), label=gname, lw=1.4)
            ax.set(title=f"{name}: per-cell w {m} (cells where {m} is valid)", xlabel="weight", ylabel="fraction of cells", xlim=(0, 1))
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    save(fig, out / "weight_distributions.png")

    # independent depth check
    fig, axes = plt.subplots(1, len(rel), figsize=(6 * len(rel), 4.2), squeeze=False)
    for ax, (name, R) in zip(axes[0], rel.items()):
        for cond, ls in (("clean", "-"), ("depth_noise_s1", "--"), ("depth_noise_s2", "-."), ("depth_noise_s3", ":")):
            dc = R["conditions"][cond].get("depth_check")
            if dc and "mean_weight_per_quintile" in dc:
                ax.plot(np.array(dc["mean_error_per_quintile"]) * 100, dc["mean_weight_per_quintile"], "o" + ls, color=MOD_COL["depth"],
                        label=f"{cond} (Spearman {dc['spearman_rho']:+.2f})")
        ax.set(xscale="log", xlabel="stereo depth error vs LiDAR per cell [%] (quintile means)", ylabel="mean w depth",
               title=f"{name}: depth weight vs measured depth error")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Independent check: is the depth weight lower where stereo depth is actually worse? (cells with >= 3 LiDAR points on valid stereo pixels)", fontsize=10)
    fig.tight_layout()
    save(fig, out / "depth_reliability_check.png")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame", default="000113")
    ap.add_argument("--gif-frames", nargs="+", default=["000008", "000113", "000531"])
    ap.add_argument("--root", default=str(REPO_ROOT / "data/kitti_native/object"))
    ap.add_argument("--report", default=str(REPO_ROOT / "results/robustness/phase_07_robustness.json"))
    ap.add_argument("--out", default=str(REPO_ROOT / "results/visualizations/phase_07"))
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out, root = Path(args.out), Path(args.root)
    if Path(args.report).is_file():
        plot_from_report(json.loads(Path(args.report).read_text()), out)
    models = {n: load(r, device) for n, r in list(RUNS.items())[:4] if (REPO_ROOT / f"checkpoints/{r}/latest.pt").is_file()}
    run = Runner(root, device)
    if "D reliability + dropout" in models:
        mD, cD = models["D reliability + dropout"]
        plot_reliability_maps(mD, cD, run, args.frame, out)
        sensor_dropout_gif(mD, cD, run, args.gif_frames, out)
    for fid in (args.frame, "000531"):
        plot_clean_vs_degraded(models, run, fid, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
