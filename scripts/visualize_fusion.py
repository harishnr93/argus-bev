#!/usr/bin/env python
"""Phase 5 visualizations: image-to-BEV lifting, per-modality and fused BEV features, GIFs.

  lifting_<id>.png             stereo samples in the image | image colours lifted to BEV + LiDAR + GT |
                               camera FOV / occlusion / observation masks | per-cell observation counts
                               of LiDAR and stereo | histogram of observations per cell (dense vs sparse)
  bev_features_<id>.png        LiDAR / RGB / depth / fused BEV maps (PCA false colour + norms),
                               modality overlay (R = LiDAR, G = RGB, B = depth), predicted heatmap
  lifting_sweep.gif            one frame: depth limit grows 2 -> 46 m, pixels stream from image to BEV
  fusion.gif                   val frames: image | lifted colours + LiDAR + GT | fused features + predictions
  variant_comparison.gif       val frames: GT vs LiDAR-only / +RGB / +RGB+depth predictions in BEV
  modality_comparison.png      AP of the trained variants on the full val split

    python scripts/visualize_fusion.py --checkpoint checkpoints/fusion_lidar_rgb_depth/latest.pt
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
from matplotlib.patches import Polygon  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from argus_bev.bev.feature_aggregation import aggregate_points  # noqa: E402
from argus_bev.bev.image_to_bev import camera_visibility, lift_valid_pixels, sample_map_nearest  # noqa: E402
from argus_bev.datasets.kitti import KittiFrame, read_split_file  # noqa: E402
from argus_bev.datasets.kitti_fusion import KittiFusionDetection  # noqa: E402
from argus_bev.datasets.kitti_lidar import collate, to_device  # noqa: E402
from argus_bev.evaluation.decode import decode_detections  # noqa: E402
from argus_bev.geometry.boxes import box_corners_lidar  # noqa: E402
from argus_bev.geometry.transforms import invert_rigid  # noqa: E402
from argus_bev.models.fusion_detector import FusionDetector  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402
from argus_bev.visualization.kitti import figure_to_array  # noqa: E402

log = get_logger("visualize_fusion")
GT_C, PR_C = "#00e676", "#ff1744"
VARIANTS = ("lidar_only", "lidar_rgb", "lidar_rgb_depth")


def save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    log.info("wrote %s", path)


def extent(g):
    return (g.x_range[0], g.x_range[1], g.y_range[0], g.y_range[1])


def boxes_bev(ax, boxes: torch.Tensor, color: str, lw: float = 1.3, scores=None) -> None:
    for k, c in enumerate(box_corners_lidar(boxes.double().cpu())[:, :4, :2].numpy()):
        ax.add_patch(Polygon(c, closed=True, fill=False, ec=color, lw=lw))
        f = (c[0] + c[1]) / 2
        ax.plot([c.mean(0)[0], f[0]], [c.mean(0)[1], f[1]], color=color, lw=lw)
        if scores is not None:
            ax.text(c[:, 0].max(), c[:, 1].max(), f"{float(scores[k]):.2f}", color=color, fontsize=6)


def pca_rgb(feat: torch.Tensor, mask: torch.Tensor | None = None) -> np.ndarray:
    """(C, H, W) -> (H, W, 3) false colour from the 3 leading principal components of observed cells."""
    C, H, W = feat.shape
    X = feat.reshape(C, -1).T.float()
    m = mask.reshape(-1).bool() if mask is not None else X.abs().sum(1) > 0
    out = np.zeros((H * W, 3))
    if m.sum() > 3:
        Xm = X[m] - X[m].mean(0)
        _, _, V = torch.pca_lowrank(Xm, q=3, center=False)
        Y = Xm @ V[:, :3]
        lo, hi = torch.quantile(Y, 0.02, dim=0), torch.quantile(Y, 0.98, dim=0)
        out[m.numpy()] = ((Y - lo) / (hi - lo).clamp(min=1e-6)).clamp(0, 1).numpy()
    return out.reshape(H, W, 3)


def norm01(x: torch.Tensor, mask: torch.Tensor | None = None) -> np.ndarray:
    x = x.float()
    vals = x[mask.bool()] if mask is not None and mask.any() else x.reshape(-1)
    hi = torch.quantile(vals, 0.98) if vals.numel() else torch.tensor(1.0)
    return (x / hi.clamp(min=1e-6)).clamp(0, 1).numpy()


def lidar_points(s) -> torch.Tensor:
    p = s["voxels"].reshape(-1, 4)
    return p[p.abs().sum(1) > 0]


class Ctx:
    def __init__(self, cfg, root: Path, image_root: Path) -> None:
        self.cfg, self.root, self.image_root = cfg, root, image_root
        self.grid = FusionDetector(cfg).head_grid

    def sample(self, fid: str) -> dict:
        return KittiFusionDetection(self.root, [fid], self.cfg, train=False)[0]

    def lift(self, s):
        return lift_valid_pixels(s["depth"], s["valid"], s["confidence"], s["P"], s["T_lidar_from_rect"], int(self.cfg["fusion"]["pixel_step"]))

    def colours(self, fid: str, pts) -> np.ndarray:
        """Image colours (N, 3) at the lifted pixels (network image -> original image coordinates)."""
        img = KittiFrame(fid, self.image_root).image_left
        H, W = img.shape[:2]
        sx, sy = W / 624, H / 192
        u = ((pts.uv[:, 0].numpy() + 0.5) * sx - 0.5).round().clip(0, W - 1).astype(int)
        v = ((pts.uv[:, 1].numpy() + 0.5) * sy - 0.5).round().clip(0, H - 1).astype(int)
        return img[v, u] / 255.0


def plot_lifting(ctx: Ctx, fid: str, out: Path) -> None:
    s = ctx.sample(fid)
    pts = ctx.lift(s)
    cols = ctx.colours(fid, pts)
    g = ctx.grid
    lid = lidar_points(s)
    cnt_l = aggregate_points(lid[:, :3], torch.zeros(len(lid), 1), g).count
    cnt_s = aggregate_points(pts.xyz.float(), torch.zeros(len(pts.xyz), 1), g).count
    T_rect = invert_rigid(s["T_lidar_from_rect"])
    fov, occ = camera_visibility(g, s["P"], T_rect, tuple(s["depth"].shape), s["depth"], s["valid"])
    fig, ax = plt.subplots(2, 3, figsize=(18, 10.5))
    img = KittiFrame(fid, ctx.image_root).image_left
    ax[0, 0].imshow(img)
    H, W = img.shape[:2]
    ax[0, 0].scatter((pts.uv[:, 0] + 0.5) * W / 624 - 0.5, (pts.uv[:, 1] + 0.5) * H / 192 - 0.5, c=pts.depth, cmap="turbo",
                     s=0.15, vmin=2, vmax=46, linewidths=0)
    ax[0, 0].set_title(f"{len(pts.xyz)} stereo samples (every 2nd pixel of 192x624, valid depth), colour = depth", fontsize=9)
    ax[0, 0].set_axis_off()
    ax[0, 1].set_facecolor("black")
    keep = (pts.xyz[:, 0] < g.x_range[1]) & (pts.xyz[:, 1].abs() < g.y_range[1])
    ax[0, 1].scatter(lid[:, 0], lid[:, 1], s=0.08, c="#ff5252", alpha=0.5, linewidths=0)
    ax[0, 1].scatter(pts.xyz[keep, 0], pts.xyz[keep, 1], c=np.clip(cols[keep.numpy()] * 1.3, 0, 1), s=2.0, linewidths=0)
    boxes_bev(ax[0, 1], s["gt_boxes"], GT_C)
    ax[0, 1].set(xlim=g.x_range, ylim=g.y_range, aspect="equal", xlabel="x [m]", ylabel="y [m]")
    ax[0, 1].set_title("image colours lifted to BEV by stereo depth; red = LiDAR; green = GT", fontsize=9)
    vis = np.zeros((*g.shape_hw, 3))
    vis[fov.numpy()] = (0.25, 0.25, 0.35)
    vis[(occ & fov).numpy()] = (0.45, 0.2, 0.2)
    vis[(cnt_s > 0).numpy()] = (0.2, 0.55, 0.95)
    vis[(cnt_l > 0).numpy()] = (1.0, 0.85, 0.2)
    vis[((cnt_l > 0) & (cnt_s > 0)).numpy()] = (0.3, 0.95, 0.4)
    ax[0, 2].imshow(vis, origin="lower", extent=extent(g))
    ax[0, 2].set_title("cells: FOV (grey), occluded (dark red), stereo (blue), LiDAR (yellow), both (green)", fontsize=8)
    for a, cnt, title in ((ax[1, 0], cnt_l, "LiDAR points per cell"), (ax[1, 1], cnt_s, "stereo samples per cell")):
        im = a.imshow(np.ma.masked_equal(cnt.numpy(), 0), origin="lower", extent=extent(g), cmap="viridis",
                      norm=matplotlib.colors.LogNorm(vmin=1, vmax=max(2, float(cnt.max()))))
        a.set_facecolor("black")
        fig.colorbar(im, ax=a, shrink=0.75)
        a.set_title(f"{title}: {int((cnt > 0).sum())} cells, {int(cnt.sum())} total", fontsize=9)
    both = (cnt_l > 0) & (cnt_s > 0)
    ax[1, 2].hist([np.log10(cnt_l[cnt_l > 0].numpy()), np.log10(cnt_s[cnt_s > 0].numpy())], bins=30,
                  color=["#ffb300", "#2c7fb8"], label=["LiDAR", "stereo"])
    ax[1, 2].set(xlabel="log10(observations per occupied cell)", ylabel="cells",
                 title=f"dense vs sparse: one mean per modality per cell ({int(both.sum())} cells seen by both)")
    ax[1, 2].title.set_fontsize(9)
    ax[1, 2].legend()
    for a in (ax[0, 2], ax[1, 0], ax[1, 1]):
        a.set(xlabel="x [m]", ylabel="y [m]")
    fig.suptitle(f"KITTI {fid}: image -> BEV lifting on the shared {g.nx}x{g.ny} grid ({g.resolution} m)", fontsize=11)
    fig.tight_layout()
    save(fig, out / f"lifting_{fid}.png")


def run_model(model: FusionDetector, ctx: Ctx, fid: str, device: torch.device):
    s = ctx.sample(fid)
    with torch.inference_mode():
        o = model(to_device(collate([s]), device), return_bev=True)
        d = ctx.cfg["decode"]
        det = decode_detections({k: o[k] for k in ("heatmap", "reg")}, model.head_grid, d["score_threshold"], d["top_k"], d["nms_iou"], d["max_detections"])[0]
    bev = {k: {m: v[0].cpu() for m, v in o["bev"][k].items()} for k in ("feats", "masks")}
    return s, bev, o["bev"]["fused"][0].cpu(), torch.sigmoid(o["heatmap"][0, 0]).cpu(), {k: v.cpu() for k, v in det.items()}


def observed_masks(s, bev, g) -> tuple[torch.Tensor, torch.Tensor]:
    """Cells holding LiDAR points, and cells observed by any sensor (LiDAR or stereo)."""
    lid = lidar_points(s)
    lidar_mask = aggregate_points(lid[:, :3], torch.zeros(len(lid), 1), g).mask
    cam = bev["feats"].get("_count")
    any_mask = lidar_mask | (cam[0] > 0 if cam is not None else torch.zeros_like(lidar_mask))
    return lidar_mask, any_mask


def plot_features(model, ctx: Ctx, fid: str, device, out: Path) -> None:
    s, bev, fused, heat, det = run_model(model, ctx, fid, device)
    g = model.head_grid
    lidar_mask, any_mask = observed_masks(s, bev, g)
    with torch.inference_mode():
        emb = model.fusion.embeddings({k: v[None].to(device) for k, v in bev["feats"].items() if not k.startswith("_")},
                                      {k: v[None].to(device) for k, v in bev["masks"].items()}) if hasattr(model.fusion, "embeddings") else None
    emb = {k: v[0].cpu() for k, v in emb.items()} if emb else {}
    fig, ax = plt.subplots(2, 4, figsize=(22, 11))
    panels = [("lidar", "LiDAR BEV embedding (PCA)"), ("rgb", "RGB BEV embedding (PCA)"), ("depth", "depth BEV embedding (PCA)")]
    obs = {"lidar": lidar_mask}
    for m in ("rgb", "depth"):
        if m in bev["masks"]:
            obs[m] = bev["masks"][m][0] > 0
    for a, (m, title) in zip(ax[0, :3], panels):
        if m in emb:
            a.imshow(pca_rgb(emb[m], obs[m]), origin="lower", extent=extent(g))
            title += f" - {int(obs[m].sum())} observed cells"
        a.set_title(title, fontsize=10)
    overlay = np.zeros((*g.shape_hw, 3))
    for c, m in enumerate(("lidar", "rgb", "depth")):
        if m in emb:
            overlay[..., c] = norm01(emb[m].norm(dim=0), obs[m]) * obs[m].numpy()
    ax[0, 3].imshow(overlay, origin="lower", extent=extent(g))
    ax[0, 3].set_title("overlay (observed cells): R LiDAR, G RGB, B depth", fontsize=10)
    ax[1, 0].imshow(pca_rgb(fused, any_mask), origin="lower", extent=extent(g))
    ax[1, 0].set_title(f"fused BEV ({fused.shape[0]} ch, PCA on observed cells)", fontsize=10)
    ax[1, 1].imshow(norm01(fused.norm(dim=0), any_mask) * any_mask.numpy(), origin="lower", extent=extent(g), cmap="magma")
    ax[1, 1].set_title("fused BEV L2 norm (observed cells)", fontsize=10)
    ax[1, 2].imshow(heat.numpy(), origin="lower", extent=extent(g), cmap="inferno", vmin=0, vmax=1)
    ax[1, 2].set_title("predicted Car heatmap", fontsize=10)
    ax[1, 3].set_facecolor("black")
    lid = lidar_points(s)
    ax[1, 3].scatter(lid[:, 0], lid[:, 1], s=0.2, c="0.6", linewidths=0)
    boxes_bev(ax[1, 3], s["gt_boxes"], GT_C)
    boxes_bev(ax[1, 3], det["boxes"], PR_C, scores=det["scores"])
    ax[1, 3].set_title("GT (green) vs fused predictions (red)", fontsize=10)
    for a in ax.flat:
        a.set(xlim=g.x_range, ylim=g.y_range, xlabel="x [m]", ylabel="y [m]")
        boxes_bev(a, s["gt_boxes"], GT_C, lw=0.7) if a is not ax[1, 3] else None
    fig.suptitle(f"KITTI {fid}: LiDAR / RGB / depth features on one BEV grid and their fusion ({ctx.cfg['experiment']['name']})", fontsize=12)
    fig.tight_layout()
    save(fig, out / f"bev_features_{fid}.png")


def lifting_sweep_gif(ctx: Ctx, fid: str, out: Path, steps: int = 22) -> None:
    s = ctx.sample(fid)
    pts = ctx.lift(s)
    cols = ctx.colours(fid, pts)
    img = KittiFrame(fid, ctx.image_root).image_left
    H, W = img.shape[:2]
    g = ctx.grid
    lid = lidar_points(s)
    u = ((pts.uv[:, 0] + 0.5) * W / 624 - 0.5).numpy()
    v = ((pts.uv[:, 1] + 0.5) * H / 192 - 0.5).numpy()
    z = pts.depth.numpy()
    frames = []
    turbo = matplotlib.colormaps["turbo"]
    zc = turbo(np.clip((z - 2) / (g.x_range[1] - 2), 0, 1))[:, :3]       # same depth colour in image and BEV
    for d in list(np.linspace(2, g.x_range[1], steps)) + [g.x_range[1]] * 4:
        sel = z <= d
        fig = plt.figure(figsize=(14, 4.8), dpi=80)
        gs = fig.add_gridspec(1, 2, width_ratios=[2.6, 1])
        a, b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        a.imshow(img * 0.35 / 255.0)
        a.scatter(u[sel], v[sel], c=zc[sel], s=1.6, linewidths=0)
        a.set_axis_off()
        a.set_title(f"KITTI {fid}: stereo pixels with depth <= {d:4.1f} m ({sel.sum()} of {len(z)}), colour = depth", fontsize=10)
        b.set_facecolor("black")
        b.scatter(lid[:, 0], lid[:, 1], s=0.15, c="0.35", linewidths=0)
        xyz = pts.xyz.numpy()
        b.scatter(xyz[sel, 0], xyz[sel, 1], c=zc[sel], s=1.0, linewidths=0)
        b.axvline(d, color="#ffeb3b", lw=0.8, ls="--")
        boxes_bev(b, s["gt_boxes"], GT_C, lw=1.0)
        b.set(xlim=g.x_range, ylim=g.y_range, aspect="equal", xlabel="x [m]", ylabel="y [m]")
        b.set_title("lifted into BEV (grey = LiDAR)", fontsize=10)
        fig.tight_layout()
        frames.append(figure_to_array(fig))
        plt.close(fig)
    imageio.mimsave(out / "lifting_sweep.gif", frames, duration=0.25, loop=0)
    log.info("wrote %s (%d frames)", out / "lifting_sweep.gif", len(frames))


def fusion_gif(model, ctx: Ctx, ids: list[str], device, out: Path) -> None:
    frames = []
    g = model.head_grid
    for fid in ids:
        s, bev, fused, heat, det = run_model(model, ctx, fid, device)
        _, any_mask = observed_masks(s, bev, g)
        pts = ctx.lift(s)
        cols = ctx.colours(fid, pts)
        fig = plt.figure(figsize=(16, 4.6), dpi=75)
        gs = fig.add_gridspec(1, 3, width_ratios=[2.4, 1, 1])
        a, b, c = (fig.add_subplot(gs[k]) for k in range(3))
        a.imshow(KittiFrame(fid, ctx.image_root).image_left)
        a.set_axis_off()
        a.set_title(f"KITTI {fid} (val)", fontsize=10)
        b.set_facecolor("black")
        lid = lidar_points(s)
        b.scatter(lid[:, 0], lid[:, 1], s=0.08, c="#ff5252", alpha=0.5, linewidths=0)
        b.scatter(pts.xyz[:, 0], pts.xyz[:, 1], c=np.clip(cols * 1.3, 0, 1), s=1.2, linewidths=0)
        boxes_bev(b, s["gt_boxes"], GT_C, lw=1.0)
        b.set_title("lifted image colours + LiDAR (red)", fontsize=9)
        c.imshow(pca_rgb(fused, any_mask), origin="lower", extent=extent(g))
        boxes_bev(c, s["gt_boxes"], GT_C, lw=1.0)
        boxes_bev(c, det["boxes"], PR_C, lw=1.0)
        c.set_title("fused BEV (PCA): GT green, predictions red", fontsize=9)
        for ax in (b, c):
            ax.set(xlim=g.x_range, ylim=g.y_range, aspect="equal")
            ax.tick_params(labelsize=7)
        fig.tight_layout()
        frames.append(figure_to_array(fig))
        plt.close(fig)
    h = min(f.shape[0] for f in frames); w = min(f.shape[1] for f in frames)
    imageio.mimsave(out / "fusion.gif", [f[:h, :w] for f in frames], duration=1.0, loop=0)
    log.info("wrote %s (%d frames)", out / "fusion.gif", len(frames))


def variant_gif(models: dict, ctx: Ctx, ids: list[str], device, out: Path) -> None:
    frames = []
    g = ctx.grid
    for fid in ids:
        fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 5), dpi=75)
        for ax, (name, model) in zip(np.atleast_1d(axes), models.items()):
            s, _, _, _, det = run_model(model, ctx, fid, device)
            lid = lidar_points(s)
            ax.set_facecolor("black")
            ax.scatter(lid[:, 0], lid[:, 1], s=0.15, c="0.55", linewidths=0)
            boxes_bev(ax, s["gt_boxes"], GT_C)
            boxes_bev(ax, det["boxes"], PR_C, scores=det["scores"])
            ax.set(xlim=g.x_range, ylim=g.y_range, aspect="equal")
            ax.set_title(f"{name}: {len(det['boxes'])} detections", fontsize=10)
            ax.tick_params(labelsize=7)
        fig.suptitle(f"KITTI {fid} (val): GT green, predictions red", fontsize=10)
        fig.tight_layout()
        frames.append(figure_to_array(fig))
        plt.close(fig)
    imageio.mimsave(out / "variant_comparison.gif", frames, duration=1.0, loop=0)
    log.info("wrote %s (%d frames)", out / "variant_comparison.gif", len(frames))


def plot_comparison(out: Path) -> None:
    rows = []
    for name in VARIANTS + ("lidar_rgb_depth_fixed",):
        f = REPO_ROOT / f"results/detection/fusion_{name}/eval_latest.json"
        if f.is_file():
            rows.append((name, json.loads(f.read_text())["ap"]))
    base = REPO_ROOT / "results/detection/pillars_car_r46/eval_latest.json"
    if base.is_file():
        rows.insert(0, ("phase4_lidar", json.loads(base.read_text())["ap"]))
    if not rows:
        return
    keys = ["3d_easy_iou0.7", "3d_moderate_iou0.7", "3d_hard_iou0.7", "bev_moderate_iou0.7"]
    fig, ax = plt.subplots(figsize=(12, 4.5))
    w = 0.8 / len(rows)
    for k, (name, ap) in enumerate(rows):
        xs = np.arange(len(keys)) + (k - (len(rows) - 1) / 2) * w
        bars = ax.bar(xs, [ap[key] for key in keys], w, label=name)
        for x, key in zip(xs, keys):
            ax.text(x, ap[key] + 0.5, f"{ap[key]:.1f}", ha="center", fontsize=6.5)
    ax.set_xticks(range(len(keys)), keys)
    ax.set(ylabel="AP|R40 [%] (Car)", title="Full val split (3,814 frames), reduced range, KITTI-style evaluation")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    save(fig, out / "modality_comparison.png")


def load_model(ck: Path, device) -> tuple[FusionDetector, dict]:
    c = torch.load(ck, map_location="cpu", weights_only=False)
    m = FusionDetector(c["config"]).to(device).eval()
    m.load_state_dict(c["model"])
    return m, c["config"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=str(REPO_ROOT / "checkpoints/fusion_lidar_rgb_depth/latest.pt"))
    ap.add_argument("--root", default=str(REPO_ROOT / "data/kitti_native/object"))
    ap.add_argument("--frame", default="000008")
    ap.add_argument("--gif-frames", type=int, default=24)
    ap.add_argument("--out", default=str(REPO_ROOT / "results/visualizations/phase_05"))
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out, root = Path(args.out), Path(args.root)
    model, cfg = load_model(Path(args.checkpoint), device)
    ctx = Ctx(cfg, root, root)
    plot_lifting(ctx, args.frame, out)
    lifting_sweep_gif(ctx, args.frame, out)
    plot_features(model, ctx, args.frame, device, out)
    cached = {p.stem for p in Path(REPO_ROOT / cfg["fusion"]["feature_cache_dir"]).glob("*.npz")}
    val = [i for i in read_split_file(REPO_ROOT / "configs/splits/kitti_drive_seed42_val.txt") if i in cached]
    ids = val[: args.gif_frames]
    fusion_gif(model, ctx, ids, device, out)
    models = {}
    for name in VARIANTS:
        ck = REPO_ROOT / f"checkpoints/fusion_{name}/latest.pt"
        if ck.is_file():
            models[name] = load_model(ck, device)[0]
    if len(models) > 1:
        variant_gif(models, ctx, ids[:16], device, out)
    plot_comparison(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
