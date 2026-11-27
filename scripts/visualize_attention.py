#!/usr/bin/env python
"""Phase 6 visualizations of local cross-modal attention (results/visualizations/phase_06/).

  attention_maps_<id>.png        per-query share of attention on RGB vs depth keys, attention entropy,
                                 windows with valid camera keys (fallback cells), lifted image colours
  query_attention_<id>.png       selected LiDAR queries (GT car centres): 4x4 attention weights over the
                                 RGB keys and depth keys of their window, with LiDAR points and GT box
  features_before_after_<id>.png LiDAR embedding before / after attention, attention update norm, fused output
  detection_comparison_<id>.png  concat vs fixed-weight vs attention predictions (image + BEV)
  attention_evolution.gif        the same frame and queries at the end of every training epoch
  accuracy_vs_latency.png        3D AP vs inference latency of the trained Phase 6 variants

    python scripts/visualize_attention.py --frame 000008
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from visualize_fusion import Ctx, boxes_bev, lidar_points, pca_rgb  # noqa: E402

from argus_bev.bev.feature_aggregation import aggregate_points  # noqa: E402
from argus_bev.datasets.kitti import KittiFrame  # noqa: E402
from argus_bev.datasets.kitti_lidar import collate, to_device  # noqa: E402
from argus_bev.evaluation.decode import decode_detections  # noqa: E402
from argus_bev.geometry.boxes import box_corners_lidar, project_box_corners  # noqa: E402
from argus_bev.models.fusion_detector import FusionDetector  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402
from argus_bev.visualization.kitti import BOX_EDGES, figure_to_array  # noqa: E402

log = get_logger("visualize_attention")
VARIANTS = ("concat", "fixed_weight", "attention")
GT_C, PR_C = "#00e676", "#ff1744"


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    log.info("wrote %s", path)


def load(ck: Path, device) -> FusionDetector:
    c = torch.load(ck, map_location="cpu", weights_only=False)
    m = FusionDetector(c["config"]).to(device).eval()
    m.load_state_dict(c["model"])
    return m


def run(model: FusionDetector, ctx: Ctx, fid: str, device) -> dict:
    s = ctx.sample(fid)
    is_attn = hasattr(model.fusion, "store_attention")
    if is_attn:
        model.fusion.store_attention = True
    with torch.inference_mode():
        o = model(to_device(collate([s]), device), return_bev=True)
        d = ctx.cfg["decode"]
        det = decode_detections({k: o[k] for k in ("heatmap", "reg")}, model.head_grid, d["score_threshold"], d["top_k"], d["nms_iou"], d["max_detections"])[0]
    res = {"sample": s, "det": {k: v.cpu() for k, v in det.items()}, "fused": o["bev"]["fused"][0].cpu(),
           "heat": torch.sigmoid(o["heatmap"][0, 0]).cpu()}
    if is_attn:
        last = model.fusion.last
        res.update(attn=last["attention"][0].cpu(), before=last["before"][0].cpu(), after=last["after"][0].cpu(),
                   covered=last["covered"][0, 0].cpu(), window=last["window"], hw=last["hw"], kv=last["kv_modalities"])
    return res


def attention_to_bev(attn: torch.Tensor, hw: tuple[int, int], window: int) -> dict[str, np.ndarray]:
    """(Nw, h, T, M*T) weights -> per-query maps: mass on each key modality and entropy (head average)."""
    H, W = hw
    nwx = math.ceil(W / window)
    a = attn.mean(1)                                                   # (Nw, T, M*T)
    T = window * window
    M = a.shape[-1] // T
    share = [a[..., m * T:(m + 1) * T].sum(-1) for m in range(M)]      # (Nw, T) each
    ent = -(a.clamp(min=1e-12) * a.clamp(min=1e-12).log()).sum(-1)
    out = {}
    for name, val in [(f"mass_{m}", s) for m, s in enumerate(share)] + [("entropy", ent)]:
        grid = np.zeros((math.ceil(H / window) * window, nwx * window))
        for n in range(val.shape[0]):
            wy, wx = divmod(n, nwx)
            grid[wy * window:(wy + 1) * window, wx * window:(wx + 1) * window] = val[n].reshape(window, window).numpy()
        out[name] = grid[:H, :W]
    return out


def ext(g):
    return (g.x_range[0], g.x_range[1], g.y_range[0], g.y_range[1])


def plot_attention_maps(model, ctx, res, fid, out: Path) -> None:
    g = model.head_grid
    maps = attention_to_bev(res["attn"], res["hw"], res["window"])
    cov = res["covered"].numpy()
    rgb_share = np.where(cov, maps["mass_0"], np.nan)
    fig, ax = plt.subplots(1, 4, figsize=(23, 5.8))
    pts = ctx.lift(res["sample"])
    cols = ctx.colours(fid, pts)
    ax[0].set_facecolor("black")
    ax[0].scatter(pts.xyz[:, 0], pts.xyz[:, 1], c=np.clip(cols * 1.3, 0, 1), s=1.0, linewidths=0)
    ax[0].set_title("lifted image colours (camera evidence)", fontsize=10)
    cm = matplotlib.colormaps["coolwarm"].copy()
    cm.set_bad("black")
    im = ax[1].imshow(rgb_share, origin="lower", extent=ext(g), cmap=cm, norm=TwoSlopeNorm(0.5, 0, 1))
    fig.colorbar(im, ax=ax[1], shrink=0.75, label="attention mass on RGB keys (rest: depth keys)")
    ax[1].set_title("cross-modal attention: RGB (red) vs depth (blue) per LiDAR query", fontsize=10)
    ent = np.where(cov, maps["entropy"], np.nan)
    cm2 = matplotlib.colormaps["viridis"].copy()
    cm2.set_bad("black")
    im = ax[2].imshow(ent, origin="lower", extent=ext(g), cmap=cm2, vmin=0, vmax=math.log(2 * res["window"] ** 2))
    fig.colorbar(im, ax=ax[2], shrink=0.75, label="entropy [nats] (max = log 32)")
    ax[2].set_title("attention entropy (low = focused on few keys)", fontsize=10)
    lid = lidar_points(res["sample"])
    lmask = aggregate_points(lid[:, :3], torch.zeros(len(lid), 1), g).mask.numpy()
    vis = np.zeros((*g.shape_hw, 3))
    vis[cov] = (0.2, 0.45, 0.9)
    vis[~cov & lmask] = (1.0, 0.6, 0.1)
    vis[cov & lmask] = (0.3, 0.9, 0.4)
    ax[3].imshow(vis, origin="lower", extent=ext(g))
    ax[3].set_title(f"windows with valid camera keys ({cov.mean():.0%} of cells); orange = LiDAR-only fallback", fontsize=9)
    for a in ax:
        a.set(xlim=g.x_range, ylim=g.y_range, aspect="equal", xlabel="x [m]", ylabel="y [m]")
        boxes_bev(a, res["sample"]["gt_boxes"], GT_C, lw=0.9)
    fig.suptitle(f"KITTI {fid}: local cross-modal attention ({res['window']}x{res['window']} windows, "
                 f"{res['attn'].shape[1]} heads, keys = RGB + depth cells of the window)", fontsize=11)
    fig.tight_layout()
    save(fig, out / f"attention_maps_{fid}.png")


def pick_queries(model, res, k: int = 4) -> list[tuple[int, int]]:
    """Head-grid cells (iy, ix) of GT car centres whose window has valid camera keys."""
    g = model.head_grid
    cov = res["covered"]
    cells = []
    for b in res["sample"]["gt_boxes"]:
        ix = int((b[0] - g.x_range[0]) / g.resolution)
        iy = int((b[1] - g.y_range[0]) / g.resolution)
        if 0 <= ix < g.nx and 0 <= iy < g.ny and cov[iy, ix]:
            cells.append((iy, ix))
    return cells[:k]


def query_panels(model, ctx, res, queries, axes_row_pairs, title_prefix: str = "") -> None:
    g = model.head_grid
    w = res["window"]
    nwx = math.ceil(g.nx / w)
    T = w * w
    lid = lidar_points(res["sample"])
    for (iy, ix), (a_rgb, a_dep) in zip(queries, axes_row_pairs):
        wy, wx = iy // w, ix // w
        n, t = wy * nwx + wx, (iy % w) * w + (ix % w)
        a = res["attn"][n].mean(0)[t]                                  # (M*T,)
        x0, y0 = g.x_range[0] + wx * w * g.resolution, g.y_range[0] + wy * w * g.resolution
        span = w * g.resolution
        for ax, m, name in ((a_rgb, 0, "RGB"), (a_dep, 1, "depth")):
            wm = a[m * T:(m + 1) * T].reshape(w, w).numpy()
            ax.imshow(wm, origin="lower", extent=(x0, x0 + span, y0, y0 + span), cmap="inferno", vmin=0,
                      vmax=max(float(a.max()), 1e-6))
            pad = 1.2
            sel = (lid[:, 0] > x0 - pad) & (lid[:, 0] < x0 + span + pad) & (lid[:, 1] > y0 - pad) & (lid[:, 1] < y0 + span + pad)
            ax.scatter(lid[sel, 0], lid[sel, 1], s=2, c="cyan", linewidths=0)
            boxes_bev(ax, res["sample"]["gt_boxes"], GT_C, lw=1.0)
            qx, qy = g.x_range[0] + ix * g.resolution, g.y_range[0] + iy * g.resolution
            ax.add_patch(Rectangle((qx, qy), g.resolution, g.resolution, fill=False, ec="white", lw=1.5))
            ax.set(xlim=(x0 - pad, x0 + span + pad), ylim=(y0 - pad, y0 + span + pad), aspect="equal")
            ax.set_title(f"{title_prefix}query ({iy},{ix}) -> {name} keys: {a[m * T:(m + 1) * T].sum():.2f}", fontsize=8)
            ax.tick_params(labelsize=6)


def plot_query_attention(model, ctx, res, fid, out: Path) -> list[tuple[int, int]]:
    qs = pick_queries(model, res)
    if not qs:
        log.warning("no GT car centre with valid camera keys in %s", fid)
        return []
    fig, axes = plt.subplots(2, len(qs), figsize=(4.2 * len(qs), 8), squeeze=False)
    query_panels(model, ctx, res, qs, list(zip(axes[0], axes[1])))
    fig.suptitle(f"KITTI {fid}: attention of LiDAR queries at GT car centres (white square) over the 4x4 window's "
                 f"RGB keys (top) and depth keys (bottom); cyan = LiDAR, green = GT box", fontsize=10)
    fig.tight_layout()
    save(fig, out / f"query_attention_{fid}.png")
    return qs


def plot_before_after(model, res, fid, out: Path) -> None:
    g = model.head_grid
    lid = lidar_points(res["sample"])
    obs = aggregate_points(lid[:, :3], torch.zeros(len(lid), 1), g).mask | res["covered"].bool()
    delta = (res["after"] - res["before"]).norm(dim=0)
    fig, ax = plt.subplots(1, 4, figsize=(23, 5.8))
    ax[0].imshow(pca_rgb(res["before"], obs), origin="lower", extent=ext(g))
    ax[0].set_title("LiDAR query embedding BEFORE attention (PCA)", fontsize=10)
    ax[1].imshow(pca_rgb(res["after"], obs), origin="lower", extent=ext(g))
    ax[1].set_title("AFTER attention + FFN (PCA)", fontsize=10)
    im = ax[2].imshow(np.where(obs.numpy(), delta.numpy(), np.nan), origin="lower", extent=ext(g), cmap="magma")
    fig.colorbar(im, ax=ax[2], shrink=0.75)
    ax[2].set_title("|after - before| per cell (camera contribution + FFN)", fontsize=10)
    ax[3].imshow(pca_rgb(res["fused"], obs), origin="lower", extent=ext(g))
    ax[3].set_title("fused output to the head (64 ch, PCA)", fontsize=10)
    for a in ax:
        a.set_facecolor("black")
        a.set(xlim=g.x_range, ylim=g.y_range, xlabel="x [m]", ylabel="y [m]")
        boxes_bev(a, res["sample"]["gt_boxes"], GT_C, lw=0.8)
    fig.suptitle(f"KITTI {fid}: BEV features before and after local cross-modal attention (observed cells)", fontsize=11)
    fig.tight_layout()
    save(fig, out / f"features_before_after_{fid}.png")


def plot_detection_comparison(models: dict, ctx, fid, device, out: Path) -> None:
    frame = KittiFrame(fid, ctx.root)
    fig, axes = plt.subplots(2, len(models), figsize=(7.5 * len(models), 7.5), gridspec_kw={"height_ratios": [1, 1.6]})
    for k, (name, model) in enumerate(models.items()):
        res = run(model, ctx, fid, device)
        det, gt = res["det"], res["sample"]["gt_boxes"]
        a = axes[0, k]
        a.imshow(frame.image_left)
        for boxes, c in ((gt, GT_C), (det["boxes"], PR_C)):
            if len(boxes):
                uv, ok = project_box_corners(box_corners_lidar(boxes.double()), frame.calib.T_rect_from_lidar, frame.calib.P2)
                for m in range(len(boxes)):
                    if ok[m].all():
                        for i, j in BOX_EDGES:
                            a.plot(uv[m, [i, j], 0], uv[m, [i, j], 1], color=c, lw=1.0)
        H, W = frame.image_hw
        a.set_xlim(-0.5, W - 0.5); a.set_ylim(H - 0.5, -0.5); a.set_axis_off()
        a.set_title(f"{name}: {len(det['boxes'])} detections", fontsize=11)
        b = axes[1, k]
        b.set_facecolor("black")
        lid = lidar_points(res["sample"])
        b.scatter(lid[:, 0], lid[:, 1], s=0.2, c="0.55", linewidths=0)
        boxes_bev(b, gt, GT_C)
        boxes_bev(b, det["boxes"], PR_C, scores=det["scores"])
        g = model.head_grid
        b.set(xlim=g.x_range, ylim=g.y_range, aspect="equal", xlabel="x [m]", ylabel="y [m]")
    fig.suptitle(f"KITTI {fid} (val): GT green, predictions red - same split, init, budget and head", fontsize=11)
    fig.tight_layout()
    save(fig, out / f"detection_comparison_{fid}.png")


def attention_evolution_gif(run_dir: Path, ctx, fid, device, out: Path) -> None:
    cks = sorted(run_dir.glob("epoch_*.pt"))
    if not cks:
        log.warning("no per-epoch checkpoints in %s", run_dir)
        return
    frames, qs = [], None
    for ck in cks:
        model = load(ck, device)
        res = run(model, ctx, fid, device)
        if qs is None:
            qs = pick_queries(model, res, 2)
        g = model.head_grid
        maps = attention_to_bev(res["attn"], res["hw"], res["window"])
        fig = plt.figure(figsize=(17, 5.6), dpi=72)
        gs = fig.add_gridspec(2, 4, width_ratios=[1.4, 1.4, 0.7, 0.7])
        a0, a1 = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[:, 1])
        cm = matplotlib.colormaps["coolwarm"].copy()
        cm.set_bad("black")
        a0.imshow(np.where(res["covered"].numpy(), maps["mass_0"], np.nan), origin="lower", extent=ext(g), cmap=cm,
                  norm=TwoSlopeNorm(0.5, 0, 1))
        a0.set_title("attention mass on RGB (red) vs depth (blue)", fontsize=10)
        a1.imshow(res["heat"].numpy(), origin="lower", extent=ext(g), cmap="inferno", vmin=0, vmax=1)
        a1.set_title("predicted Car heatmap", fontsize=10)
        for a in (a0, a1):
            boxes_bev(a, res["sample"]["gt_boxes"], GT_C, lw=0.8)
            a.set(xlim=g.x_range, ylim=g.y_range, aspect="equal")
            a.tick_params(labelsize=7)
        pairs = [(fig.add_subplot(gs[r, 2]), fig.add_subplot(gs[r, 3])) for r in range(min(2, len(qs or [])))]
        if qs:
            query_panels(model, ctx, res, qs[: len(pairs)], pairs)
        epoch = int(ck.stem.split("_")[1])
        fig.suptitle(f"KITTI {fid}: attention after training epoch {epoch + 1} of {len(cks)}", fontsize=12)
        fig.tight_layout()
        frames.append(figure_to_array(fig))
        plt.close(fig)
        del model
    imageio.mimsave(out / "attention_evolution.gif", frames, duration=1.2, loop=0)
    log.info("wrote %s (%d epochs)", out / "attention_evolution.gif", len(frames))


def attention_statistics(model, ctx, ids: list[str], device, path: Path) -> None:
    """Attention coverage, RGB/depth share and entropy on LiDAR-occupied cells over ``ids`` (val frames)."""
    rows = []
    for fid in ids:
        r = run(model, ctx, fid, device)
        c = r["covered"].numpy()
        lp = lidar_points(r["sample"])
        lm = aggregate_points(lp[:, :3], torch.zeros(len(lp), 1), model.head_grid).mask.numpy()
        mp = attention_to_bev(r["attn"], r["hw"], r["window"])
        d = (r["after"] - r["before"]).norm(dim=0).numpy()
        rows.append({"frame": fid, "covered_cells": float(c.mean()), "lidar_cells_with_camera_keys": float((c & lm).sum() / max(lm.sum(), 1)),
                     "rgb_mass": float(mp["mass_0"][c & lm].mean()), "entropy": float(mp["entropy"][c & lm].mean()),
                     "update_norm_covered": float(d[c & lm].mean()),
                     "update_norm_fallback": float(d[~c & lm].mean()) if (~c & lm).any() else float("nan")})
    keys = [k for k in rows[0] if k != "frame"]
    summary = {k: float(np.nanmean([r[k] for r in rows])) for k in keys}
    summary.update(frames=len(rows), entropy_max=math.log(2 * model.fusion.window ** 2))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"summary": summary, "per_frame": rows}, indent=1))
    log.info("attention statistics on %d val frames: %s", len(rows), {k: round(v, 3) for k, v in summary.items()})


def plot_accuracy_latency(out: Path) -> None:
    pts = []
    for v in VARIANTS:
        f = REPO_ROOT / f"results/detection/p6_{v}/eval_latest.json"
        if f.is_file():
            e = json.loads(f.read_text())
            pts.append((v, e["stages"]["forward_gpu_ms"], e["stages"]["total_ms"], e["ap"]["3d_moderate_iou0.7"], e["ap"]["bev_moderate_iou0.7"]))
    if not pts:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, k, lab in ((axes[0], 3, "3D AP|R40 moderate, IoU 0.7 [%]"), (axes[1], 4, "BEV AP|R40 moderate, IoU 0.7 [%]")):
        for (name, fwd, tot, *_), c in zip(pts, ("#2c7fb8", "#5a9367", "#c0392b")):
            p = [q for q in pts if q[0] == name][0]
            ax.scatter(tot, p[k], s=90, color=c, label=f"{name} (GPU forward {fwd:.1f} ms)")
            ax.annotate(f"{p[k]:.2f}", (tot, p[k]), textcoords="offset points", xytext=(6, 4), fontsize=9)
        ax.set(xlabel="inference latency per frame [ms] (median, CPU prep + GPU forward + decode)", ylabel=lab)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Phase 6 controlled comparison, full val split (3,814 frames), 128x128 BEV, same split/init/budget/head.\n"
                 "Single training runs: the 1-2 AP gaps are within what seed-to-seed variance could explain (not measured); note the zoomed y-axes.", fontsize=9)
    fig.tight_layout()
    save(fig, out / "accuracy_vs_latency.png")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame", default="000008")
    ap.add_argument("--frames", nargs="+", default=["000008", "000113", "000531"], help="detection comparison frames")
    ap.add_argument("--root", default=str(REPO_ROOT / "data/kitti_native/object"))
    ap.add_argument("--out", default=str(REPO_ROOT / "results/visualizations/phase_06"))
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out, root = Path(args.out), Path(args.root)
    models = {v: load(REPO_ROOT / f"checkpoints/p6_{v}/latest.pt", device) for v in VARIANTS
              if (REPO_ROOT / f"checkpoints/p6_{v}/latest.pt").is_file()}
    att = models["attention"]
    cfg = torch.load(REPO_ROOT / "checkpoints/p6_attention/latest.pt", map_location="cpu", weights_only=False)["config"]
    ctx = Ctx(cfg, root, root)
    res = run(att, ctx, args.frame, device)
    plot_attention_maps(att, ctx, res, args.frame, out)
    plot_query_attention(att, ctx, res, args.frame, out)
    plot_before_after(att, res, args.frame, out)
    for fid in args.frames:
        plot_detection_comparison(models, ctx, fid, device, out)
    attention_evolution_gif(REPO_ROOT / "checkpoints/p6_attention", ctx, args.frame, device, out)
    plot_accuracy_latency(out)
    from argus_bev.training.train_detector import frame_ids
    val = frame_ids(root, cfg, "val", None)
    attention_statistics(att, ctx, val[::38][:100], device, REPO_ROOT / "results/detection/p6_attention/attention_statistics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
