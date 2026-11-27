#!/usr/bin/env python
"""Phase 3 visualizations from real KITTI frames (results/visualizations/phase_03/).

  stereo_pair_<id>.png         left/right images, horizontal epipolar lines, ORB matches
  stereo_maps_<id>.png         disparity, depth, invalid-depth mask (by reason), confidence
  stereo_pointcloud_<id>.png   stereo depth back-projected to 3D, coloured by depth (+ LiDAR for reference)
  rgb_activations_<id>.png     frozen ResNet-18 layer2/layer3 activation maps over the image
  depth_sequence.gif           stereo depth over consecutive frames (t-3 .. t) of several sequences

    python scripts/visualize_features.py --frame 000008
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from argus_bev.datasets.kitti import KittiFrame, stereo_sequence  # noqa: E402
from argus_bev.depth.stereo import INVALID_NAMES, StereoConfig, estimate_stereo_depth  # noqa: E402
from argus_bev.features.preprocess import prepare_image  # noqa: E402
from argus_bev.geometry.projection import backproject_depth_map  # noqa: E402
from argus_bev.geometry.transforms import transform_points  # noqa: E402
from argus_bev.models.encoders.rgb import ResNet18Encoder  # noqa: E402
from argus_bev.utils.config import load_config  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402
from argus_bev.visualization.kitti import figure_to_array  # noqa: E402

log = get_logger("visualize_features")
REASON_COLORS = ["#2ca25f", "#636363", "#e6550d", "#3182bd"]   # valid, no match, LR, range
REASON_CMAP = ListedColormap(REASON_COLORS)
DEPTH_CMAP = matplotlib.colormaps["turbo"].copy()
DEPTH_CMAP.set_bad("black")          # invalid / masked pixels
DISP_CMAP = matplotlib.colormaps["magma"].copy()
DISP_CMAP.set_bad("#3a3a3a")
DEPTH_RANGE = (2.0, 80.0)


def depth_image(depth: np.ndarray, valid: np.ndarray) -> np.ma.MaskedArray:
    return np.ma.masked_where(~valid, depth)


def save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    log.info("wrote %s", path)


def plot_stereo_pair(f: KittiFrame, out: Path) -> None:
    left, right = f.image_left, f.image_right
    orb = cv2.ORB_create(nfeatures=1500)
    kl, dl = orb.detectAndCompute(cv2.cvtColor(left, cv2.COLOR_RGB2GRAY), None)
    kr, dr = orb.detectAndCompute(cv2.cvtColor(right, cv2.COLOR_RGB2GRAY), None)
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(dl, dr, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
    good = sorted(good, key=lambda m: m.distance)[:40]
    H, W = left.shape[:2]
    canvas = np.concatenate([left, right], axis=0)
    fig, ax = plt.subplots(figsize=(14, 8.5))
    ax.imshow(canvas)
    for y in range(20, H, 40):
        ax.axhline(y, color="yellow", lw=0.5, alpha=0.7)
        ax.axhline(y + H, color="yellow", lw=0.5, alpha=0.7)
    for m in good:
        (ul, vl), (ur, vr) = kl[m.queryIdx].pt, kr[m.trainIdx].pt
        ax.plot([ul, ur], [vl, vr + H], color="cyan", lw=0.7)
        ax.plot(ul, vl, "c.", ms=3); ax.plot(ur, vr + H, "c.", ms=3)
    dy = [kl[m.queryIdx].pt[1] - kr[m.trainIdx].pt[1] for m in good]
    ax.set_axis_off()
    ax.set_title(f"KITTI {f.frame_id}: left (cam2, top) / right (cam3, bottom); yellow = image rows (epipolar lines after "
                 f"rectification); cyan = 40 best ORB matches, median |dv| = {np.median(np.abs(dy)):.2f} px", fontsize=9)
    fig.tight_layout()
    save(fig, out / f"stereo_pair_{f.frame_id}.png")


def plot_stereo_maps(f: KittiFrame, cfg: StereoConfig, out: Path):
    st = estimate_stereo_depth(f.image_left, f.image_right, f.calib, cfg)
    fig, axes = plt.subplots(2, 2, figsize=(15, 6.5))
    im = axes[0, 0].imshow(np.ma.masked_invalid(st.disparity), cmap=DISP_CMAP)
    fig.colorbar(im, ax=axes[0, 0], shrink=0.8, label="px")
    axes[0, 0].set_title(f"SGBM disparity d (left image); grey = no match ({np.isnan(st.disparity).mean():.0%})", fontsize=9)
    im = axes[0, 1].imshow(depth_image(st.depth, st.valid), cmap=DEPTH_CMAP, vmin=DEPTH_RANGE[0], vmax=DEPTH_RANGE[1])
    fig.colorbar(im, ax=axes[0, 1], shrink=0.8, label="m")
    axes[0, 1].set_title(f"stereo depth Z = fx b / d  (fx {st.fx:.1f} px, b {st.baseline:.4f} m); black = invalid", fontsize=9)
    axes[1, 0].imshow(st.invalid_reason, cmap=REASON_CMAP, vmin=-0.5, vmax=3.5, interpolation="nearest")
    frac = st.fractions()
    axes[1, 0].legend(handles=[Patch(color=c, label=f"{INVALID_NAMES[k]} ({frac[INVALID_NAMES[k]]:.1%})")
                               for k, c in enumerate(REASON_COLORS)], fontsize=7, loc="lower left", framealpha=0.9)
    axes[1, 0].set_title("validity mask by reason", fontsize=9)
    im = axes[1, 1].imshow(st.confidence, cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(im, ax=axes[1, 1], shrink=0.8)
    axes[1, 1].set_title(f"confidence (heuristic from LR residual, threshold {cfg.lr_max_diff} px); 0 = invalid", fontsize=9)
    for a in axes.flat:
        a.set_axis_off()
    fig.suptitle(f"KITTI {f.frame_id}: stereo depth is an estimate, not ground truth "
                 f"({st.timings_ms['total']:.0f} ms on CPU)", fontsize=10)
    fig.tight_layout()
    save(fig, out / f"stereo_maps_{f.frame_id}.png")
    return st


def plot_pointcloud(f: KittiFrame, st, out: Path) -> None:
    rect, uv = backproject_depth_map(torch.from_numpy(st.depth).double(), st.P2, torch.from_numpy(st.valid))
    pts = transform_points(f.calib.T_lidar_from_rect, rect).numpy()
    z = st.depth[uv[:, 1].long().numpy(), uv[:, 0].long().numpy()]
    colors = f.image_left[uv[:, 1].long().numpy(), uv[:, 0].long().numpy()] / 255.0
    rng = np.random.default_rng(0)
    keep = rng.choice(len(pts), min(len(pts), 60000), replace=False)
    lid = f.points[(f.points[:, 0] > 0) & (f.points[:, 0] < 60) & (np.abs(f.points[:, 1]) < 25)]
    fig = plt.figure(figsize=(16, 6.5))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    sc = ax.scatter(pts[keep, 0], pts[keep, 1], pts[keep, 2], c=z[keep], cmap="turbo", vmin=DEPTH_RANGE[0], vmax=60, s=0.3, linewidths=0)
    ax.set(xlim=(0, 60), ylim=(-25, 25), zlim=(-3, 4), xlabel="x [m]", ylabel="y [m]", zlabel="z [m]")
    ax.set_box_aspect((60, 50, 7 * 2))
    ax.view_init(elev=20, azim=-160)
    fig.colorbar(sc, ax=ax, shrink=0.6, label="stereo depth [m]")
    ax.set_title("stereo depth back-projected to 3D (LiDAR frame), coloured by depth", fontsize=9)
    a2 = fig.add_subplot(1, 2, 2)
    a2.scatter(pts[keep, 1], pts[keep, 0], c=colors[keep], s=0.4, linewidths=0, label="stereo points (image colour)")
    a2.scatter(lid[:, 1], lid[:, 0], s=0.25, c="#ff3b3b", alpha=0.6, linewidths=0, label="LiDAR (reference only)")
    a2.set(xlim=(25, -25), ylim=(0, 60), aspect="equal", xlabel="y [m] (left <-)", ylabel="x [m] (forward)")
    a2.set_facecolor("black")
    a2.legend(markerscale=12, fontsize=8, loc="upper right")
    a2.set_title("top view: stereo surface (image colours) with LiDAR overlay", fontsize=9)
    fig.suptitle(f"KITTI {f.frame_id}: {st.valid.sum()} valid stereo pixels -> 3D via X = K^-1 (Z [u, v, 1] - p4)", fontsize=10)
    fig.tight_layout()
    save(fig, out / f"stereo_pointcloud_{f.frame_id}.png")


def plot_activations(f: KittiFrame, cfg: dict, device: torch.device, out: Path) -> None:
    hw = tuple(cfg["features"]["image_hw"])
    enc = ResNet18Encoder(layers=cfg["features"]["rgb_layers"], pretrained=True).to(device)
    img, _ = prepare_image(f.image_left, f.calib.P2, hw)
    with torch.inference_mode():
        feats = {k: v[0].float().cpu() for k, v in enc(img[None].to(device)).items()}
    base = cv2.cvtColor(img.permute(1, 2, 0).numpy(), cv2.COLOR_RGB2GRAY)
    rows = len(feats)
    fig, axes = plt.subplots(rows, 4, figsize=(18, 2.6 * rows + 0.6))
    for r, (name, fm) in enumerate(feats.items()):
        norm = fm.norm(dim=0).numpy()
        up = cv2.resize(norm, (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR)
        up = np.clip(up / np.percentile(up, 99), 0, 1)
        axes[r, 0].imshow(base, cmap="gray")
        axes[r, 0].imshow(up, cmap="inferno", alpha=0.65, vmin=0, vmax=1)
        axes[r, 0].set_title(f"{name}: L2 norm over {fm.shape[0]} ch ({fm.shape[1]}x{fm.shape[2]}, stride {hw[0] // fm.shape[1]})", fontsize=8)
        var = fm.flatten(1).var(dim=1)
        for c, ch in enumerate(var.argsort(descending=True)[:3].tolist(), start=1):
            axes[r, c].imshow(fm[ch].numpy(), cmap="viridis")
            axes[r, c].set_title(f"{name} channel {ch} (spatial variance rank {c})", fontsize=8)
        for a in axes[r]:
            a.set_axis_off()
    fig.suptitle(f"KITTI {f.frame_id}: frozen ImageNet ResNet-18 activations at {hw[0]}x{hw[1]} input", fontsize=10)
    fig.tight_layout()
    save(fig, out / f"rgb_activations_{f.frame_id}.png")


def make_sequence_gif(root: Path, ids: list[str], cfg: StereoConfig, out: Path) -> None:
    frames = []
    for fid in ids:
        try:
            seq = stereo_sequence(KittiFrame(fid, root))
        except FileNotFoundError as exc:
            log.warning("skipping %s: %s", fid, exc)
            continue
        calib = KittiFrame(fid, root).calib
        for label, left, right in seq:
            st = estimate_stereo_depth(left, right, calib, cfg)
            fig, axes = plt.subplots(3, 1, figsize=(10, 7.2), dpi=80)
            axes[0].imshow(left)
            axes[1].imshow(depth_image(st.depth, st.valid), cmap=DEPTH_CMAP, vmin=DEPTH_RANGE[0], vmax=DEPTH_RANGE[1])
            axes[2].imshow(st.invalid_reason, cmap=REASON_CMAP, vmin=-0.5, vmax=3.5, interpolation="nearest")
            for a in axes:
                a.set_axis_off()
            axes[0].set_title(f"sequence {fid}, frame {label}: left image", fontsize=9)
            axes[1].set_title(f"stereo depth (2-80 m, turbo; black = invalid), valid {st.valid.mean():.0%}", fontsize=9)
            axes[2].set_title("invalid reasons: green valid / grey no match / orange LR / blue range", fontsize=9)
            fig.tight_layout()
            frames.append(figure_to_array(fig))
            plt.close(fig)
    if frames:
        h = min(fr.shape[0] for fr in frames); w = min(fr.shape[1] for fr in frames)
        imageio.mimsave(out / "depth_sequence.gif", [fr[:h, :w] for fr in frames], duration=0.6, loop=0)
        log.info("wrote %s (%d frames)", out / "depth_sequence.gif", len(frames))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs/features/kitti.yaml"))
    ap.add_argument("--root", default=str(REPO_ROOT / "data/kitti/object"))
    ap.add_argument("--frame", default="000008")
    ap.add_argument("--sequences", nargs="+", default=["000003", "000008", "000021", "000041", "000058", "000068"])
    ap.add_argument("--out", default=str(REPO_ROOT / "results/visualizations/phase_03"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    stereo_cfg = StereoConfig.from_dict(cfg["stereo"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root, out = Path(args.root), Path(args.out)
    f = KittiFrame(args.frame, root)
    plot_stereo_pair(f, out)
    st = plot_stereo_maps(f, stereo_cfg, out)
    plot_pointcloud(f, st, out)
    plot_activations(f, cfg, device, out)
    make_sequence_gif(root, args.sequences, stereo_cfg, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
