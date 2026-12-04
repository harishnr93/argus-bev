#!/usr/bin/env python
"""Phase 11 failure analysis of a model under the official KITTI protocol (uses the files written by evaluate_kitti.py).

    python scripts/failures_phase11.py --name p11_rd_nll_nb [--score 0.3] [--n 8]

For every val frame, detections with score >= --score are matched to moderate Car GT exactly as the devkit does
(3D IoU > 0.7, ignored GT / detections, ignored neighbour classes). Every missed moderate car (FN) is classified:
  height     a detection overlaps it in BEV (IoU > 0.7) but not in 3D: vertical position / height error
  heading    BEV centre within 1 m but heading off by > 30 deg (incl. 180 deg flips)
  bev_loc    a detection within 2 m of its centre but BEV IoU <= 0.7: horizontal position / size error
  missed     no detection within 2 m
and every FP as near_gt (within 2 m of any GT of any class / difficulty) or background.
Frames are ranked by FN + FP and the worst are rendered (camera with projected boxes + BEV) - no hand-picking.
-> results/evaluation/failures_<name>.json, results/visualizations/phase_11/failures/<name>_*.png
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from argus_bev.datasets.kitti import KittiFrame  # noqa: E402
from argus_bev.datasets.kitti_lidar import FOV_CACHE_DIR  # noqa: E402
from argus_bev.evaluation import kitti_official as K  # noqa: E402
from argus_bev.geometry.boxes import box_corners_lidar, kitti_camera_boxes_to_lidar, project_box_corners  # noqa: E402

EVAL = REPO_ROOT / "checkpoints" / "p11_eval"
VIS = REPO_ROOT / "results" / "visualizations" / "phase_11" / "failures"
ROOT = REPO_ROOT / "data" / "kitti_native" / "object"


def cam_to_lidar(o: K.KObj, T) -> torch.Tensor:
    return kitti_camera_boxes_to_lidar(torch.tensor([[o.t1, o.t2, o.t3, o.h, o.w, o.l, o.ry]], dtype=torch.float64), T)[0]


def analyse_frame(gts, dets, score):
    dets = [d for d in dets if d.score >= score]
    ig_gt, ig_det, dc, _ = K._clean("Car", gts, dets, 1, K.MIN_HEIGHT)
    ov3 = K._overlaps(dets, gts, "3d")
    ovb = K._overlaps(dets, gts, "bev")
    # devkit matching at this score threshold (compute_fp pass), keeping the assignment
    assigned, gt_tp = [False] * len(dets), [False] * len(gts)
    for i in range(len(gts)):
        if ig_gt[i] == -1:
            continue
        best, j_best = 0.0, -1
        for j in range(len(dets)):
            if ig_det[j] == -1 or assigned[j]:
                continue
            if ov3[j, i] > 0.7 and ov3[j, i] > best:
                best, j_best = ov3[j, i], j
        if j_best >= 0:
            assigned[j_best] = True
            gt_tp[i] = ig_gt[i] == 0 and ig_det[j_best] == 0
    fn, fp = [], []
    for i, g in enumerate(gts):
        if ig_gt[i] != 0 or gt_tp[i]:
            continue
        c = np.array([g.t1, g.t3])
        dist = [float(np.hypot(d.t1 - c[0], d.t3 - c[1])) for d in dets]
        j = int(np.argmin(dist)) if dist else -1
        if j >= 0 and ovb[j, i] > 0.7:
            kind = "height"
        elif j >= 0 and dist[j] < 1.0 and abs(math.remainder(dets[j].ry - g.ry, 2 * math.pi)) > math.radians(30):
            kind = "heading"
        elif j >= 0 and dist[j] < 2.0:
            kind = "bev_loc"
        else:
            kind = "missed"
        fn.append((i, kind, float(np.hypot(g.t1, g.t3))))
    for j, d in enumerate(dets):
        if assigned[j] or ig_det[j] != 0:
            continue
        near = any(np.hypot(d.t1 - g.t1, d.t3 - g.t3) < 2.0 for g in gts if g.type != "DontCare")
        fp.append((j, "near_gt" if near else "background", d.score))
    return dets, fn, fp, sum(gt_tp)


def corners_cam(o: K.KObj) -> np.ndarray:
    c, s = math.cos(o.ry), math.sin(o.ry)
    xs = np.array([1, 1, -1, -1]) * o.l / 2
    zs = np.array([1, -1, -1, 1]) * o.w / 2
    return np.stack([o.t1 + c * xs + s * zs, o.t3 - s * xs + c * zs], 1)


def render(fid, gts, dets, fn, fp, out: Path, title: str) -> None:
    fr = KittiFrame(fid, ROOT)
    T, P = fr.calib.T_rect_from_lidar.double(), fr.calib.P2.double()
    img = fr.image_left
    fig = plt.figure(figsize=(14, 4.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.6, 1])
    a = fig.add_subplot(gs[0, 0])
    a.imshow(img)
    fn_idx = {i: k for i, k, _ in fn}
    fp_idx = {j for j, _, _ in fp}
    for i, g in enumerate(gts):
        if g.type not in ("Car", "Van"):
            continue
        b = cam_to_lidar(g, T)[None]
        uv, front = project_box_corners(box_corners_lidar(b), T, P)
        if not bool(front.all()):
            continue
        col = "#ff9800" if i in fn_idx else ("#2ecc71" if g.type == "Car" else "#95a5a6")
        q = uv[0].numpy()
        for e in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)):
            a.plot(q[list(e), 0], q[list(e), 1], color=col, lw=1.6 if i in fn_idx else 1.0)
        if i in fn_idx:
            a.text(q[:, 0].min(), q[:, 1].min() - 4, fn_idx[i], color="#ff9800", fontsize=8, fontweight="bold")
    for j, d in enumerate(dets):
        b = cam_to_lidar(d, T)[None]
        uv, front = project_box_corners(box_corners_lidar(b), T, P)
        if not bool(front.all()):
            continue
        q = uv[0].numpy()
        col = "#e74c3c" if j in fp_idx else "#3498db"
        for e in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)):
            a.plot(q[list(e), 0], q[list(e), 1], color=col, lw=1.3, ls=(0, (3, 2)), zorder=4)
    a.set_xlim(0, img.shape[1])
    a.set_ylim(img.shape[0], 0)
    a.set_axis_off()
    bx = fig.add_subplot(gs[0, 1])
    bx.set_facecolor("black")
    pts = np.load(ROOT / "training" / FOV_CACHE_DIR / f"{fid}.npy")
    m = (pts[:, 0] > 0) & (pts[:, 0] < 46) & (np.abs(pts[:, 1]) < 23)
    pc = (T[:3, :3].float().numpy() @ pts[m, :3].T).T + T[:3, 3].float().numpy()     # camera frame
    bx.scatter(pc[:, 0], pc[:, 2], s=0.2, c="0.6", linewidths=0)
    for i, g in enumerate(gts):
        if g.type in ("Car", "Van"):
            bx.add_patch(Polygon(corners_cam(g), fill=False, ec="#ff9800" if i in fn_idx else ("#2ecc71" if g.type == "Car" else "#95a5a6"), lw=2.4, alpha=0.85, zorder=3))
    for j, d in enumerate(dets):
        bx.add_patch(Polygon(corners_cam(d), fill=False, ec="#e74c3c" if j in fp_idx else "#3498db", lw=1.4, ls=(0, (3, 1.5)), zorder=4))
    bx.set(xlim=(-23, 23), ylim=(0, 46), aspect="equal", xlabel="x [m]", ylabel="z [m]")
    bx.tick_params(labelsize=6)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def montage(paths: list[Path], out: Path, cols: int = 2) -> None:
    """All gallery panels in one image (README); panels keep their titles."""
    from PIL import Image
    ims = [Image.open(p).convert("RGB") for p in paths]
    if not ims:
        return
    w, h = max(i.width for i in ims), max(i.height for i in ims)
    rows = (len(ims) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * w, rows * h), "white")
    for k, im in enumerate(ims):
        canvas.paste(im, ((k % cols) * w, (k // cols) * h))
    canvas = canvas.resize((canvas.width // 2, canvas.height // 2))
    canvas.save(out, optimize=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--region", default="native")
    ap.add_argument("--score", type=float, default=0.3)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--gif", type=int, default=0, metavar="N",
                    help="also render N val frames of one drive in temporal order (KITTI raw mapping) as a GIF")
    args = ap.parse_args()
    base = EVAL / args.name / args.region
    frames = sorted(p.stem for p in (base / "data").glob("*.txt"))
    kinds, fpk, per = Counter(), Counter(), []
    fn_dist = {k: [] for k in ("height", "heading", "bev_loc", "missed")}
    n_tp = 0
    for fid in frames:
        gts = K.parse_kitti_txt(base / "gt" / f"{fid}.txt", False)
        dets = K.parse_kitti_txt(base / "data" / f"{fid}.txt", True)
        d2, fn, fp, tp = analyse_frame(gts, dets, args.score)
        n_tp += tp
        for _, k, dist in fn:
            kinds[k] += 1
            fn_dist[k].append(dist)
        for _, k, _ in fp:
            fpk[k] += 1
        per.append({"frame": fid, "fn": len(fn), "fp": len(fp), "tp": tp, "fn_kinds": dict(Counter(k for _, k, _ in fn)),
                    "fp_kinds": dict(Counter(k for _, k, _ in fp))})
    n_fn = sum(kinds.values())
    summary = {"name": args.name, "region": args.region, "score_threshold": args.score, "frames": len(frames),
               "moderate_tp": n_tp, "moderate_fn": n_fn, "fp": sum(fpk.values()),
               "fn_by_cause": {k: {"count": kinds[k], "share": kinds[k] / max(n_fn, 1),
                                   "median_distance_m": float(np.median(fn_dist[k])) if fn_dist[k] else None} for k in fn_dist},
               "fp_by_cause": dict(fpk)}
    per.sort(key=lambda r: (r["fn"] + r["fp"], r["fn"]), reverse=True)
    summary["worst_frames"] = per[: args.n]
    # gallery: the worst frames overall + the worst frame of each FN cause
    picks = [(r["frame"], "worst") for r in per[: args.n // 2]]
    for k in ("height", "heading", "bev_loc", "missed"):
        r = next((r for r in per if r["fn_kinds"].get(k) and r["frame"] not in {p[0] for p in picks}), None)
        if r:
            picks.append((r["frame"], f"fn_{k}"))
    files = []
    for fid, why in picks:
        gts = K.parse_kitti_txt(base / "gt" / f"{fid}.txt", False)
        dets = K.parse_kitti_txt(base / "data" / f"{fid}.txt", True)
        d2, fn, fp, tp = analyse_frame(gts, dets, args.score)
        title = (f"{args.name} | frame {fid} | selected: {why} | moderate cars: TP {tp}, FN {len(fn)} "
                 f"({', '.join(f'{k}' for _, k, _ in fn) or '-'}), FP {len(fp)} at score >= {args.score}\n"
                 "solid: GT (green car, grey Van = ignored, orange = missed, labelled with cause) | dashed: predictions (blue matched, red FP)")
        out = VIS / f"{args.name}_{why}_{fid}.png"
        render(fid, gts, d2, fn, fp, out, title)
        files.append(out.name)
    summary["gallery"] = files
    montage([VIS / f for f in files], VIS / f"gallery_{args.name}.png")
    if args.gif:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        from visualize_uncertainty import drive_sequence          # KITTI raw mapping: real temporal order of one drive
        drive, seq = drive_sequence(REPO_ROOT / "data/kitti/object", ROOT / "training" / "label_2", frames, args.gif)
        summary["gif_drive"] = drive
        tiles = []
        for fid in seq:
            gts = K.parse_kitti_txt(base / "gt" / f"{fid}.txt", False)
            dets = K.parse_kitti_txt(base / "data" / f"{fid}.txt", True)
            d2, fn, fp, tp = analyse_frame(gts, dets, args.score)
            out = VIS / "_gif" / f"{fid}.png"
            render(fid, gts, d2, fn, fp, out, f"{args.name} | drive {drive}, val frames in temporal order | frame {fid} | moderate cars TP {tp}, FN {len(fn)}, "
                   f"FP {len(fp)} at score >= {args.score}\nsolid: GT (orange = missed) | dashed: predictions (blue matched, red FP)")
            tiles.append(out)
        from PIL import Image
        ims = [Image.open(t).convert("RGB") for t in tiles]
        ims = [im.resize((im.width * 3 // 4, im.height * 3 // 4)) for im in ims]
        gif = VIS.parent / f"sequence_{args.name}.gif"
        ims[0].save(gif, save_all=True, append_images=ims[1:], duration=700, loop=0, optimize=True)
        for t in tiles:
            t.unlink()
        (VIS / "_gif").rmdir()
        summary["gif"] = gif.name
    p = REPO_ROOT / "results" / "evaluation" / f"failures_{args.name}.json"
    p.write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("worst_frames",)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
