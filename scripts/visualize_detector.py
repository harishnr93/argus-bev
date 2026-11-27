#!/usr/bin/env python
"""Phase 4 visualizations from a trained checkpoint and real KITTI val frames.

  pillar_occupancy_<id>.png    points per pillar on the pillar grid (cap and drop statistics)
  bev_features_<id>.png        pseudo-image after scatter and backbone output (L2 norm + strongest channels)
  heatmap_<id>.png             predicted vs target centre heatmap with GT boxes
  detections_<id>.png          GT (green) vs predictions (red, score) in BEV and projected into the image
  training_curves.png          training losses per step, val loss and AP per epoch
  detections.gif               val frames: image with projected boxes | BEV

    python scripts/visualize_detector.py --checkpoint checkpoints/pillars_car_r46/best.pt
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

from argus_bev.datasets.kitti import KittiFrame, read_split_file  # noqa: E402
from argus_bev.datasets.kitti_lidar import KittiLidarDetection, collate, to_device  # noqa: E402
from argus_bev.evaluation.decode import decode_detections  # noqa: E402
from argus_bev.geometry.boxes import box_corners_lidar, project_box_corners  # noqa: E402
from argus_bev.models.lidar.detector import PillarDetector  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402
from argus_bev.visualization.kitti import BOX_EDGES, figure_to_array  # noqa: E402

log = get_logger("visualize_detector")
GT_C, PR_C = "#00e676", "#ff1744"


def save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    log.info("wrote %s", path)


def extent(grid) -> tuple[float, float, float, float]:
    return (grid.x_range[0], grid.x_range[1], grid.y_range[0], grid.y_range[1])


def draw_bev_boxes(ax, boxes: torch.Tensor, color: str, scores: torch.Tensor | None = None, lw: float = 1.4) -> None:
    """Boxes in (x right/forward, y up/left) axes: x on the horizontal axis."""
    for k, c in enumerate(box_corners_lidar(boxes.double().cpu())[:, :4, :2].numpy()):
        ax.add_patch(Polygon(c, closed=True, fill=False, ec=color, lw=lw))
        front = (c[0] + c[1]) / 2                       # corners 0 -> 1 span the front edge
        ctr = c.mean(0)
        ax.plot([ctr[0], front[0]], [ctr[1], front[1]], color=color, lw=lw)
        if scores is not None:
            ax.text(c[:, 0].max(), c[:, 1].max(), f"{scores[k]:.2f}", color=color, fontsize=6)


def draw_image_boxes(ax, frame: KittiFrame, boxes: torch.Tensor, color: str) -> None:
    if not len(boxes):
        return
    uv, ok = project_box_corners(box_corners_lidar(boxes.double().cpu()), frame.calib.T_rect_from_lidar, frame.calib.P2)
    for m in range(len(boxes)):
        if ok[m].all():
            for a, b in BOX_EDGES:
                ax.plot(uv[m, [a, b], 0], uv[m, [a, b], 1], color=color, lw=1.2)


class Runner:
    def __init__(self, ckpt: Path, root: Path, device: torch.device) -> None:
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.cfg, self.epoch = ck["config"], ck["epoch"] - 1
        self.model = PillarDetector(self.cfg).to(device).eval()
        self.model.load_state_dict(ck["model"])
        self.device, self.root = device, root

    @torch.inference_mode()
    def run(self, fid: str) -> dict:
        ds = KittiLidarDetection(self.root, [fid], self.cfg, train=False)
        s = ds[0]
        batch = to_device(collate([s]), self.device)
        canvas, feats = self.model.bev_features(batch)
        out = self.model.head(feats)
        d = self.cfg["decode"]
        det = decode_detections(out, self.model.head_grid, d["score_threshold"], d["top_k"], d["nms_iou"], d["max_detections"])[0]
        return {"sample": s, "canvas": canvas[0].cpu(), "feats": feats[0].cpu(), "heat": torch.sigmoid(out["heatmap"][0, 0]).cpu(),
                "det": {k: v.cpu() for k, v in det.items()}}


def plot_occupancy(r: Runner, res: dict, fid: str, out: Path) -> None:
    s, g = res["sample"], r.model.pillar_grid
    occ = np.zeros(g.shape_hw)
    occ[s["coords"][:, 0], s["coords"][:, 1]] = s["num_points"].numpy()
    cap = int(r.cfg["detection"]["max_points_per_pillar"])
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(np.ma.masked_equal(occ, 0), origin="lower", extent=extent(g), cmap="viridis",
                   norm=matplotlib.colors.LogNorm(vmin=1, vmax=cap))
    full = np.argwhere(occ >= cap)
    ax.scatter(g.x_range[0] + (full[:, 1] + 0.5) * g.resolution, g.y_range[0] + (full[:, 0] + 0.5) * g.resolution,
               s=6, c="red", label=f"pillars at the {cap}-point cap ({len(full)})")
    draw_bev_boxes(ax, s["gt_boxes"], GT_C)
    ax.set_facecolor("black")
    fig.colorbar(im, ax=ax, shrink=0.8, label="points per pillar (log)")
    st = s["pillar_stats"]
    ax.set(xlabel="x [m] (forward)", ylabel="y [m] (left)", aspect="equal",
           title=f"{fid}: {st['pillars_kept']} pillars ({g.nx}x{g.ny} grid, {g.resolution} m), {st['points_kept']} points kept, "
                 f"{st['points_dropped_by_pillar_cap']} dropped by cap")
    ax.title.set_fontsize(9)
    ax.legend(fontsize=8, loc="upper right")
    save(fig, out / f"pillar_occupancy_{fid}.png")


def plot_features(r: Runner, res: dict, fid: str, out: Path) -> None:
    pg, hg = r.model.pillar_grid, r.model.head_grid
    canvas, feats = res["canvas"], res["feats"]
    var = feats.flatten(1).var(1).argsort(descending=True)[:2].tolist()
    panels = [(canvas.norm(dim=0), pg, f"pseudo-image after scatter: L2 norm of {canvas.shape[0]} ch"),
              (feats.norm(dim=0), hg, f"backbone output: L2 norm of {feats.shape[0]} ch (stride {r.model.backbone.stride})"),
              (feats[var[0]], hg, f"backbone channel {var[0]} (highest variance)"),
              (feats[var[1]], hg, f"backbone channel {var[1]}")]
    fig, axes = plt.subplots(1, 4, figsize=(20, 5.2))
    for ax, (img, g, title) in zip(axes, panels):
        ax.imshow(img.numpy(), origin="lower", extent=extent(g), cmap="magma")
        draw_bev_boxes(ax, res["sample"]["gt_boxes"], GT_C, lw=0.8)
        ax.set_title(title, fontsize=8)
        ax.set(xlabel="x [m]", ylabel="y [m]")
    fig.suptitle(f"KITTI {fid}: LiDAR BEV features (epoch {r.epoch}); green = GT boxes", fontsize=10)
    fig.tight_layout()
    save(fig, out / f"bev_features_{fid}.png")


def plot_heatmap(r: Runner, res: dict, fid: str, out: Path) -> None:
    hg = r.model.head_grid
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, img, title in ((axes[0], res["sample"]["heatmap"][0], "target heatmap (Gaussians at GT centres)"),
                           (axes[1], res["heat"], "predicted heatmap sigmoid(logits)")):
        im = ax.imshow(img.numpy(), origin="lower", extent=extent(hg), cmap="inferno", vmin=0, vmax=1)
        draw_bev_boxes(ax, res["sample"]["gt_boxes"], GT_C, lw=0.8)
        ax.set_title(title, fontsize=9)
        ax.set(xlabel="x [m]", ylabel="y [m]")
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.suptitle(f"KITTI {fid}: Car centre heatmap on the {hg.nx}x{hg.ny} head grid ({hg.resolution} m cells)", fontsize=10)
    save(fig, out / f"heatmap_{fid}.png")


def detection_panel(r: Runner, res: dict, fid: str, image_root: Path, dpi: int = 80) -> plt.Figure:
    frame = KittiFrame(fid, image_root)
    det, gt = res["det"], res["sample"]["gt_boxes"]
    fig = plt.figure(figsize=(14, 4.6), dpi=dpi)
    gs = fig.add_gridspec(1, 2, width_ratios=[2.7, 1])
    ax_img, ax_bev = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    ax_img.imshow(frame.image_left)
    draw_image_boxes(ax_img, frame, gt, GT_C)
    draw_image_boxes(ax_img, frame, det["boxes"], PR_C)
    H, W = frame.image_hw
    ax_img.set_xlim(-0.5, W - 0.5)                       # boxes of truncated cars project far outside the image
    ax_img.set_ylim(H - 0.5, -0.5)
    ax_img.set_axis_off()
    pts = res["sample"]["voxels"].reshape(-1, 4)
    pts = pts[pts.abs().sum(1) > 0]
    ax_bev.scatter(pts[:, 0], pts[:, 1], s=0.2, c="0.6", linewidths=0)
    draw_bev_boxes(ax_bev, gt, GT_C)
    draw_bev_boxes(ax_bev, det["boxes"], PR_C, det["scores"])
    g = r.model.pillar_grid
    ax_bev.set(xlim=g.x_range, ylim=g.y_range, aspect="equal", xlabel="x [m]", ylabel="y [m]")
    ax_bev.set_facecolor("black")
    ax_img.set_title(f"KITTI {fid} (val): GT green, predictions red ({len(det['boxes'])} with score > "
                     f"{r.cfg['decode']['score_threshold']}), LiDAR-only model epoch {r.epoch}", fontsize=9)
    fig.tight_layout()
    return fig


def plot_curves(run_dir: Path, out: Path) -> None:
    hist = json.loads((run_dir / "history.json").read_text())["history"]
    steps = [json.loads(line) for line in (run_dir / "train_log.jsonl").read_text().splitlines() if line.strip()]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    st = [s["step"] for s in steps]
    for k, c in (("loss", "k"), ("heatmap", "#c0392b"), ("reg", "#2c7fb8")):
        axes[0].plot(st, [s[k] for s in steps], color=c, label=f"train {k} (running mean within epoch)", lw=1)
    axes[0].set(xlabel="optimizer step", ylabel="loss", yscale="log", title="training losses")
    axes[0].legend(fontsize=7)
    ep = [h["epoch"] for h in hist]
    axes[1].plot(ep, [h["train_loss"] for h in hist], "o-", label="train (epoch mean)")
    axes[1].plot([h["epoch"] for h in hist if "val_loss" in h], [h["val_loss"] for h in hist if "val_loss" in h], "s-", label="val")
    axes[1].set(xlabel="epoch", ylabel="total loss", title="train vs val loss")
    axes[1].legend(fontsize=8)
    for key, c in (("3d_easy_iou0.7", "#2ca25f"), ("3d_moderate_iou0.7", "#2c7fb8"), ("3d_hard_iou0.7", "#c0392b"),
                   ("bev_moderate_iou0.7", "#8e44ad")):
        axes[2].plot([h["epoch"] for h in hist if "ap" in h], [h["ap"][key] for h in hist if "ap" in h], "o-", color=c, ms=3, label=key)
    axes[2].set(xlabel="epoch", ylabel="AP|R40 [%]", title="validation AP (per-epoch val subset)")
    axes[2].legend(fontsize=7)
    for a in axes:
        a.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, out / "training_curves.png")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--root", default=str(REPO_ROOT / "data/kitti_native/object"))
    ap.add_argument("--image-root", default=str(REPO_ROOT / "data/kitti/object"))
    ap.add_argument("--frame", default="000008")
    ap.add_argument("--gif-frames", type=int, default=30)
    ap.add_argument("--out", default=str(REPO_ROOT / "results/visualizations/phase_04"))
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = Path(args.checkpoint)
    r = Runner(ck, Path(args.root), device)
    out, image_root = Path(args.out), Path(args.image_root)
    res = r.run(args.frame)
    plot_occupancy(r, res, args.frame, out)
    plot_features(r, res, args.frame, out)
    plot_heatmap(r, res, args.frame, out)
    save(detection_panel(r, res, args.frame, image_root, dpi=110), out / f"detections_{args.frame}.png")
    plot_curves(ck.parent, out)
    val = read_split_file(REPO_ROOT / "configs/splits/kitti_drive_seed42_val.txt")
    with_images = [i for i in val if (image_root / "training/image_2" / f"{i}.png").is_file()][: args.gif_frames]
    frames = []
    for fid in with_images:
        fig = detection_panel(r, r.run(fid), fid, image_root)
        frames.append(figure_to_array(fig))
        plt.close(fig)
    h = min(f.shape[0] for f in frames); w = min(f.shape[1] for f in frames)
    imageio.mimsave(out / "detections.gif", [f[:h, :w] for f in frames], duration=0.9, loop=0)
    log.info("wrote %s (%d frames)", out / "detections.gif", len(frames))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
