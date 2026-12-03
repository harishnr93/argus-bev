#!/usr/bin/env python
"""Phase 9 uncertainty-aware detection figures from a trained checkpoint and real KITTI val frames.

  boxes_uncertainty_<id>.png   3D boxes in the image coloured by sigma_xy with (sigma_x, sigma_y, sigma_z)
                               annotations; BEV with GT, predictions and 2-sigma centre ellipses
                               (and the +-2 circular-std yaw wedge when yaw uncertainty is predicted)
  uncertainty_sequence.gif     frames of one val drive in temporal order (KITTI object frames are sparse
                               samples of the drive, not consecutive scans): clean vs 90 % LiDAR dropout

    python scripts/visualize_uncertainty.py --run p9_nll_full_nb
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Ellipse, Polygon  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from argus_bev.datasets.kitti import KittiFrame  # noqa: E402
from argus_bev.datasets.kitti_lidar import collate, to_device  # noqa: E402
from argus_bev.datasets.kitti_lidar_corrupted import KittiLidarCorrupted  # noqa: E402
from argus_bev.evaluation.decode import decode_detections  # noqa: E402
from argus_bev.geometry.boxes import box_corners_lidar, project_box_corners  # noqa: E402
from argus_bev.training.train_detector import build_model, frame_ids  # noqa: E402
from argus_bev.uncertainty.parameterization import UncertaintySpec  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402
from argus_bev.visualization.kitti import BOX_EDGES, figure_to_array  # noqa: E402

log = get_logger("visualize_uncertainty")
GT_C = "#00e676"
CMAP = plt.get_cmap("plasma")
SIG_MAX = 0.4            # colour scale for sigma_xy [m]
MIN_SCORE = 0.3
OUT = REPO_ROOT / "results/visualizations/phase_09"


class Runner:
    def __init__(self, run: str, root: Path, device: torch.device) -> None:
        ck = torch.load(REPO_ROOT / "checkpoints" / run / "latest.pt", map_location="cpu", weights_only=False)
        self.cfg, self.run = ck["config"], run
        self.model = build_model(self.cfg).to(device).eval()
        self.model.load_state_dict(ck["model"])
        self.spec = UncertaintySpec.from_config(self.cfg)
        if not {"x", "y", "z"} <= set(self.spec.components):
            raise SystemExit(f"{run} predicts no centre uncertainty")
        self.root, self.device = root, device

    @torch.inference_mode()
    def infer(self, fid: str, condition: str = "clean") -> dict:
        ds = KittiLidarCorrupted(self.root, [fid], self.cfg, seed=int(self.cfg["experiment"]["seed"]), condition=condition)
        s = ds[0]
        out = self.model(to_device(collate([s]), self.device))
        d = self.cfg["decode"]
        det = decode_detections(out, self.model.head_grid, d["score_threshold"], d["top_k"], d["nms_iou"], d["max_detections"],
                                spec=self.spec)[0]
        keep = det["scores"] >= MIN_SCORE
        det = {k: v[keep].cpu() for k, v in det.items()}
        pts = s["voxels"][:, :, :3][torch.arange(s["voxels"].shape[1])[None] < s["num_points"][:, None]].numpy()
        return {"det": det, "points": pts, "gt": s["gt_boxes"], "frame": KittiFrame(fid, self.root)}

    def sig(self, det: dict, c: str) -> np.ndarray:
        return det["sigma"][:, self.spec.components.index(c)].numpy()


def color_of(sxy: float):
    return CMAP(min(sxy / SIG_MAX, 1.0) * 0.9)


def draw_image(ax, r: Runner, res: dict, title: str) -> None:
    fr, det = res["frame"], res["det"]
    ax.imshow(fr.image_left)
    ax.set_axis_off()
    ax.set_title(title, fontsize=8)
    if not len(det["boxes"]):
        return
    T, P = fr.calib.T_rect_from_lidar, fr.calib.P2
    uv, ok = project_box_corners(box_corners_lidar(res["gt"].double()), T, P) if len(res["gt"]) else (None, None)
    if uv is not None:
        for m in range(len(res["gt"])):
            if ok[m].all():
                for a, b in BOX_EDGES:
                    ax.plot(uv[m, [a, b], 0], uv[m, [a, b], 1], color=GT_C, lw=0.6, alpha=0.7)
    uv, ok = project_box_corners(box_corners_lidar(det["boxes"].double()), T, P)
    sx, sy, sz = (r.sig(det, c) for c in ("x", "y", "z"))
    H, W = fr.image_left.shape[:2]
    for m in range(len(det["boxes"])):
        if not ok[m].all():
            continue
        col = color_of(float(np.hypot(sx[m], sy[m])))
        for a, b in BOX_EDGES:
            ax.plot(uv[m, [a, b], 0], uv[m, [a, b], 1], color=col, lw=1.3)
        u, v = uv[m, :, 0].min(), uv[m, :, 1].min()
        if 0 <= u < W and 0 <= v < H:
            ax.text(u, v - 3, f"{100 * sx[m]:.0f}/{100 * sy[m]:.0f}/{100 * sz[m]:.0f}", color="white", fontsize=5.5,
                    bbox={"facecolor": col, "alpha": 0.75, "pad": 0.8, "lw": 0})
    ax.set_xlim(0, W); ax.set_ylim(H, 0)


def draw_bev(ax, r: Runner, res: dict, title: str) -> None:
    g = r.model.head_grid
    p = res["points"]
    ax.scatter(p[:, 0], p[:, 1], s=0.2, c="#9e9e9e", alpha=0.5, lw=0)
    for c in box_corners_lidar(res["gt"].double())[:, :4, :2].numpy() if len(res["gt"]) else []:
        ax.add_patch(Polygon(c, closed=True, fill=False, ec=GT_C, lw=1.0))
    det = res["det"]
    if len(det["boxes"]):
        sx, sy = r.sig(det, "x"), r.sig(det, "y")
        syaw = r.sig(det, "yaw") if "yaw" in r.spec.components else None
        for m, c in enumerate(box_corners_lidar(det["boxes"].double())[:, :4, :2].numpy()):
            col = color_of(float(np.hypot(sx[m], sy[m])))
            ax.add_patch(Polygon(c, closed=True, fill=False, ec=col, lw=1.0))
            x, y, yaw = (float(v) for v in det["boxes"][m, [0, 1, 6]])
            ax.add_patch(Ellipse((x, y), 4 * sx[m], 4 * sy[m], fc=col, ec=col, alpha=0.45))     # +-2 sigma
            if syaw is not None:
                L = float(det["boxes"][m, 3]) * 0.8
                for s in (-2 * syaw[m], 0.0, 2 * syaw[m]):
                    ax.plot([x, x + L * np.cos(yaw + s)], [y, y + L * np.sin(yaw + s)], color=col, lw=0.6 if s else 1.0)
    ax.set(xlim=g.x_range, ylim=g.y_range, aspect="equal")
    ax.set_facecolor("black")
    ax.tick_params(labelsize=6)
    ax.set_title(title, fontsize=8)


def colorbar(fig, axes) -> None:
    sm = plt.cm.ScalarMappable(cmap=matplotlib.colors.ListedColormap(CMAP(np.linspace(0, 0.9, 256))),
                               norm=matplotlib.colors.Normalize(0, SIG_MAX))
    fig.colorbar(sm, ax=axes, shrink=0.8, label="predicted sigma_xy = |(sigma_x, sigma_y)| [m]")


def boxes_figure(r: Runner, fid: str) -> None:
    res = r.infer(fid)
    fig = plt.figure(figsize=(16, 4.6))
    a1 = fig.add_axes([0.005, 0.04, 0.6, 0.88])
    a2 = fig.add_axes([0.62, 0.06, 0.26, 0.86])
    draw_image(a1, r, res, f"KITTI val {fid}: predicted 3D boxes coloured by sigma_xy; labels = sigma_x / sigma_y / sigma_z [cm]; GT green")
    yaw_note = " and the +-2 sigma yaw wedge" if "yaw" in r.spec.components else ""
    draw_bev(a2, r, res, f"BEV: GT (green), predictions with 2-sigma centre ellipses{yaw_note}")
    colorbar(fig, [a1, a2])
    p = OUT / f"boxes_uncertainty_{fid}.png"
    fig.savefig(p, dpi=115)
    plt.close(fig)
    log.info("wrote %s", p)


def cars_in_range(label_dir: Path, fid: str) -> int:
    """Car labels whose centre lies in the detector's BEV range (camera z < 46 m, |x| < 23 m)."""
    n = 0
    for ln in (label_dir / f"{fid}.txt").read_text().splitlines():
        v = ln.split()
        if v and v[0] == "Car" and 0 < float(v[13]) < 46.0 and abs(float(v[11])) < 23.0:
            n += 1
    return n


def drive_sequence(root: Path, label_dir: Path, val_ids: list[str], n: int) -> tuple[str, list[str]]:
    """Val frames of one drive, ordered by raw frame index. Among drives with at least n val frames,
    the one with the most in-range cars per frame (a drive of empty highway makes an uninformative GIF)."""
    d = root / "devkit" / "mapping"
    mapping = [ln.split() for ln in (d / "train_mapping.txt").read_text().splitlines() if ln.strip()]
    rand = [int(x) for x in (d / "train_rand.txt").read_text().replace("\n", "").split(",") if x.strip()]
    info = {f"{i:06d}": mapping[r - 1] for i, r in enumerate(rand)}
    by: dict[str, list[tuple[int, str]]] = {}
    for f in val_ids:
        date, drive, raw = info[f]
        by.setdefault(drive, []).append((int(raw), f))
    cand = [k for k in by if len(by[k]) >= n] or list(by)
    drive = max(cand, key=lambda k: np.mean([cars_in_range(label_dir, f) for _, f in by[k]]))
    seq = [f for _, f in sorted(by[drive])]
    step = max(1, len(seq) // n)
    return drive, seq[::step][:n]


def sequence_gif(r: Runner, root: Path, n: int, devkit_root: Path) -> None:
    ids = frame_ids(root, r.cfg, "val", None)
    drive, seq = drive_sequence(devkit_root, root / "training" / "label_2", ids, n)
    frames = []
    for fid in seq:
        fig = plt.figure(figsize=(16, 8.4))
        for row, (cond, name) in enumerate((("clean", "clean LiDAR"), ("lidar_dropout:3", "90 % of LiDAR points removed"))):
            res = r.infer(fid, cond)
            y0 = 0.52 - row * 0.49
            a1 = fig.add_axes([0.01, y0, 0.58, 0.42])
            a2 = fig.add_axes([0.61, y0, 0.27, 0.42])
            sxy = np.hypot(r.sig(res["det"], "x"), r.sig(res["det"], "y")) if len(res["det"]["boxes"]) else np.zeros(0)
            draw_image(a1, r, res, f"{name}: {len(sxy)} detections (score >= {MIN_SCORE}), median sigma_xy "
                                   f"{100 * np.median(sxy) if len(sxy) else float('nan'):.0f} cm")
            draw_bev(a2, r, res, f"BEV, {name}")
            if row == 0:
                colorbar(fig, [a2])
        fig.suptitle(f"{r.run}: drive {drive}, frame {fid} (val frames of one drive in temporal order; labels sigma_x/y/z cm)",
                     fontsize=10)
        frames.append(figure_to_array(fig))
        plt.close(fig)
    h = min(f.shape[0] for f in frames); w = min(f.shape[1] for f in frames)
    p = OUT / "uncertainty_sequence.gif"
    # downscale + one shared 192-colour palette keeps the README GIF small (~2-3 MB instead of ~9 MB)
    scale = 1100 / w
    pil = [Image.fromarray(f[:h, :w, :3]).resize((1100, round(h * scale)), Image.LANCZOS) for f in frames]
    mosaic = Image.new("RGB", (pil[0].width, pil[0].height * len(pil)))     # palette from every frame, not just the first
    for k, im in enumerate(pil):
        mosaic.paste(im, (0, k * pil[0].height))
    pal = mosaic.quantize(colors=192, method=Image.MEDIANCUT)
    pil = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in pil]
    pil[0].save(p, save_all=True, append_images=pil[1:], duration=900, loop=0, optimize=True)
    log.info("wrote %s (%d frames, drive %s)", p, len(frames), drive)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="p9_nll_full_nb")
    ap.add_argument("--root", type=Path, default=REPO_ROOT / "data/kitti_native/object")
    ap.add_argument("--devkit-root", type=Path, default=REPO_ROOT / "data/kitti/object")
    ap.add_argument("--frames", nargs="*", default=["000113", "000531"])
    ap.add_argument("--gif-frames", type=int, default=20)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    r = Runner(args.run, args.root, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    for fid in args.frames:
        boxes_figure(r, fid)
    if args.gif_frames:
        sequence_gif(r, args.root, args.gif_frames, args.devkit_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
