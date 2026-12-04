"""Official KITTI object evaluation: KITTI-format I/O, the devkit binary, and a line-by-line Python port.

Protocol (KITTI object devkit ``evaluate_object.cpp``, unchanged):
  * classes and minimum overlaps: Car 0.7, Pedestrian 0.5, Cyclist 0.5 (2D, BEV and 3D);
  * difficulties: min. 2D height 40 / 25 / 25 px, max. occlusion 0 / 1 / 2, max. truncation 0.15 / 0.30 / 0.50;
    GT failing the filter, and neighbour classes (Van for Car, Person_sitting for Pedestrian), are *ignored*;
    detections with 2D height < min. height are ignored; overlap must be strictly greater than the threshold;
  * DontCare regions suppress false positives in the 2D image evaluation only (they have no 3D box);
  * 41 score thresholds chosen on the recall axis, precision interpolated as max over higher recall;
  * AP|R40 = mean of precision at recall 1/40 ... 40/40 (the KITTI benchmark metric since 2019);
    AP|R11 = mean of precision at recall 0, 0.1, ..., 1 (the original metric; reported for reference).

``run_official`` calls the compiled devkit (``scripts/build_kitti_devkit.py``); ``evaluate_python`` is a faithful
port of ``cleanData`` / ``computeStatistics`` / ``getThresholds`` / ``eval_class`` used to cross-check the binary
(tests and ``scripts/evaluate_kitti.py --validate``) and where no compiler is available.

Attribution: the Python port follows ``evaluate_object.cpp`` of the KITTI object development kit by A. Geiger,
P. Lenz and R. Urtasun (https://www.cvlibs.net/datasets/kitti/eval_object.php). It is a derivative of that code and is
subject to the KITTI devkit terms, not to this repository's MIT licence. The devkit itself is not redistributed.

Region: the devkit has no detection region. ``filter_gt_lines`` writes ground truth restricted to the model's
declared BEV region (object centre in the LiDAR frame; DontCare kept) and predictions are restricted the same way,
so a car outside the region is neither a TP nor a FN. Numbers are therefore NOT comparable with the KITTI leaderboard.
"""

from __future__ import annotations

import math
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import Tensor

from argus_bev.geometry.boxes import box_corners_lidar, boxes_2d_from_corners, kitti_camera_boxes_to_lidar, lidar_boxes_to_kitti_camera, project_box_corners
from argus_bev.geometry.rotated_iou import bev_intersection_area, iou_3d, iou_bev

REPO_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_BIN = REPO_ROOT / "third_party" / "kitti_devkit" / "evaluate_object_offline"

CLASSES = ("Car", "Pedestrian", "Cyclist")
MIN_OVERLAP = {"Car": 0.7, "Pedestrian": 0.5, "Cyclist": 0.5}
MIN_HEIGHT = (40, 25, 25)
MAX_OCCLUSION = (0, 1, 2)
MAX_TRUNCATION = (0.15, 0.3, 0.5)
DIFFS = ("easy", "moderate", "hard")
METRICS = ("2d", "bev", "3d")          # devkit: IMAGE, GROUND, BOX3D
N_SAMPLE_PTS = 41


# ============================================================================ KITTI-format I/O
@dataclass
class KObj:
    """One KITTI label / result line (camera frame, bottom centre)."""
    type: str
    truncation: float
    occlusion: int
    alpha: float
    x1: float
    y1: float
    x2: float
    y2: float
    h: float
    w: float
    l: float
    t1: float
    t2: float
    t3: float
    ry: float
    score: float = 1.0


def parse_kitti_txt(path: Path, with_score: bool) -> list[KObj]:
    out = []
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if len(p) < 15:
            continue
        v = [float(x) for x in p[1:16]] + ([1.0] if len(p) < 16 else [])
        out.append(KObj(p[0], v[0], int(v[1]), *v[2:14], score=v[14] if with_score and len(p) >= 16 else 1.0))
    return out


def kitti_result_lines(boxes_lidar: Tensor, scores: Tensor, T_rect_from_lidar: Tensor, P2: Tensor,
                       image_hw: tuple[int, int], cls: str = "Car") -> list[str]:
    """KITTI result lines for LiDAR-frame boxes (x, y, z, l, w, h, yaw): 2D box = projected 3D corners clipped to the
    image (0 0 0 0 if any corner is behind the camera), alpha = ry - atan2(x, z)."""
    if boxes_lidar.shape[0] == 0:
        return []
    b = boxes_lidar.double().cpu()
    T, P = T_rect_from_lidar.double(), P2.double()
    cam = lidar_boxes_to_kitti_camera(b, T)
    uv, front = project_box_corners(box_corners_lidar(b), T, P)
    b2 = boxes_2d_from_corners(uv, image_hw)
    b2[~front.all(dim=1)] = 0.0
    lines = []
    for (x, y, z, h, w, l, ry), (u1, v1, u2, v2), s in zip(cam.tolist(), b2.tolist(), scores.double().cpu().tolist()):
        alpha = math.atan2(math.sin(ry - math.atan2(x, z)), math.cos(ry - math.atan2(x, z)))
        lines.append(f"{cls} -1 -1 {alpha:.6f} {u1:.2f} {v1:.2f} {u2:.2f} {v2:.2f} {h:.4f} {w:.4f} {l:.4f} "
                     f"{x:.4f} {y:.4f} {z:.4f} {ry:.6f} {s:.6f}")
    return lines


def filter_gt_lines(label_path: Path, T_rect_from_lidar: Tensor, xy_range: Sequence[float] | None) -> list[str]:
    """Label lines whose object centre (LiDAR frame) lies in ``xy_range`` = (x0, y0, x1, y1); DontCare always kept."""
    lines = [ln for ln in Path(label_path).read_text().splitlines() if ln.strip()]
    if xy_range is None:
        return lines
    x0, y0, x1, y1 = xy_range
    keep = []
    for ln in lines:
        p = ln.split()
        if p[0] == "DontCare":
            keep.append(ln)
            continue
        h, w, l, x, y, z, ry = (float(v) for v in p[8:15])
        c = kitti_camera_boxes_to_lidar(torch.tensor([[x, y, z, h, w, l, ry]], dtype=torch.float64), T_rect_from_lidar.double())[0]
        if x0 <= c[0] < x1 and y0 <= c[1] < y1:
            keep.append(ln)
    return keep


def in_region(boxes_lidar: Tensor, xy_range: Sequence[float] | None) -> Tensor:
    if xy_range is None:
        return torch.ones(boxes_lidar.shape[0], dtype=torch.bool)
    x0, y0, x1, y1 = xy_range
    return (boxes_lidar[:, 0] >= x0) & (boxes_lidar[:, 0] < x1) & (boxes_lidar[:, 1] >= y0) & (boxes_lidar[:, 1] < y1)


def ap_from_precision(prec: Sequence[float]) -> dict[str, float]:
    p = np.asarray(prec, dtype=np.float64)
    return {"ap_r40": float(p[1:].mean() * 100), "ap_r11": float(p[0::4].mean() * 100)}


# ============================================================================ official binary
def run_official(gt_dir: Path, det_dir: Path, frames: Sequence[str], binary: Path = OFFICIAL_BIN) -> dict:
    """Run the devkit on ``det_dir/<frame>.txt`` vs ``gt_dir/<frame>.txt``. Returns
    {class: {metric: {difficulty: {ap_r40, ap_r11, precision}}}} (+ "aos" from the 2D evaluation)."""
    if not binary.is_file():
        raise FileNotFoundError(f"{binary} missing: run python scripts/build_kitti_devkit.py")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "data").symlink_to(Path(det_dir).resolve(), target_is_directory=True)
        lst = work / "frames.txt"
        lst.write_text("\n".join(frames) + "\n")
        r = subprocess.run([str(binary), str(Path(gt_dir).resolve()), str(work), str(lst)], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"devkit failed ({r.returncode}): {r.stdout[-2000:]} {r.stderr[-2000:]}")
        out: dict = {}
        for c in CLASSES:
            name = c.lower()
            for metric, fn in (("2d", f"stats_{name}_detection.txt"), ("bev", f"stats_{name}_detection_ground.txt"),
                               ("3d", f"stats_{name}_detection_3d.txt"), ("aos", f"stats_{name}_orientation.txt")):
                f = work / fn
                if not f.is_file():
                    continue
                rows = [list(map(float, ln.split())) for ln in f.read_text().splitlines() if ln.strip()]
                out.setdefault(c, {})[metric] = {d: ap_from_precision(p) | {"precision": p} for d, p in zip(DIFFS, rows)}
        out["_stdout"] = r.stdout[-4000:]
    return out


# ============================================================================ Python port of the devkit
def _canon(o: KObj) -> list[float]:
    """Camera-frame box as a canonical box for the rotated-IoU code: (x, z) ground plane, up = -y, yaw = -ry.
    The devkit's polygon is R(-ry) [+-l/2, +-w/2] in (x, z); the vertical extent is [t2 - h, t2] in camera y."""
    return [o.t1, o.t3, -(o.t2 - o.h / 2), o.l, o.w, o.h, -o.ry]


def _overlaps(dets: list[KObj], gts: list[KObj], metric: str) -> np.ndarray:
    D, G = len(dets), len(gts)
    if D == 0 or G == 0:
        return np.zeros((D, G))
    if metric == "2d":
        a = np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets])
        b = np.array([[g.x1, g.y1, g.x2, g.y2] for g in gts])
        w = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
        h = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
        inter = np.where((w > 0) & (h > 0), w * h, 0.0)
        aa = ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))[:, None]
        bb = ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(inter > 0, inter / (aa + bb - inter), 0.0)
    valid = np.array([g.l > 0 and g.w > 0 and g.h > 0 for g in gts])
    out = np.zeros((D, G))
    if valid.any():
        A = torch.tensor([_canon(d) for d in dets], dtype=torch.float64)
        B = torch.tensor([_canon(g) for g, v in zip(gts, valid) if v], dtype=torch.float64)
        out[:, valid] = (iou_bev if metric == "bev" else iou_3d)(A, B).numpy()
    return out


def _dontcare_overlap(dets: list[KObj], dcs: list[KObj], metric: str) -> np.ndarray:
    """(D, C) overlap w.r.t. the detection (devkit criterion 0): intersection / detection area (2D, BEV) or volume (3D).

    KITTI DontCare labels carry no 3D box (dims -1 at -1000 m), so their BEV / 3D overlap is 0. Other datasets in KITTI
    format (e.g. Seeing Through Fog) give some DontCare objects a real 3D box; the devkit then suppresses detections on
    them in BEV / 3D too, so the port does the same.
    """
    if not dets or not dcs:
        return np.zeros((len(dets), len(dcs)))
    if metric != "2d":
        out = np.zeros((len(dets), len(dcs)))
        valid = np.array([g.l > 0 and g.w > 0 and g.h > 0 for g in dcs])
        if not valid.any():
            return out
        A = torch.tensor([_canon(d) for d in dets], dtype=torch.float64)
        B = torch.tensor([_canon(g) for g, v in zip(dcs, valid) if v], dtype=torch.float64)
        inter = bev_intersection_area(A, B)
        if metric == "bev":
            ov = inter / (A[:, 3] * A[:, 4])[:, None]
        else:
            top = torch.minimum(A[:, None, 2] + A[:, None, 5] / 2, B[None, :, 2] + B[None, :, 5] / 2)
            bot = torch.maximum(A[:, None, 2] - A[:, None, 5] / 2, B[None, :, 2] - B[None, :, 5] / 2)
            ov = inter * (top - bot).clamp(min=0) / (A[:, 3] * A[:, 4] * A[:, 5])[:, None]
        out[:, valid] = ov.numpy()
        return out
    a = np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets])
    b = np.array([[g.x1, g.y1, g.x2, g.y2] for g in dcs])
    w = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    h = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    inter = np.where((w > 0) & (h > 0), w * h, 0.0)
    area = ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(inter > 0, inter / area, 0.0)


def _clean(cls: str, gts: list[KObj], dets: list[KObj], diff: int, min_height: Sequence[float]):
    ig_gt, n_gt = [], 0
    for g in gts:
        t = g.type.lower()
        if t == cls.lower():
            valid = 1
        elif (cls == "Pedestrian" and t == "person_sitting") or (cls == "Car" and t == "van"):
            valid = 0
        else:
            valid = -1
        height = g.y2 - g.y1
        ignore = g.occlusion > MAX_OCCLUSION[diff] or g.truncation > MAX_TRUNCATION[diff] or height <= min_height[diff]
        if valid == 1 and not ignore:
            ig_gt.append(0)
            n_gt += 1
        elif valid == 0 or (ignore and valid == 1):
            ig_gt.append(1)
        else:
            ig_gt.append(-1)
    dc = [g for g in gts if g.type.lower() == "dontcare"]
    ig_det = []
    for d in dets:
        valid = 1 if d.type.lower() == cls.lower() else -1
        height = int(abs(d.y1 - d.y2))                       # devkit: int32_t height = fabs(...)
        ig_det.append(1 if height < min_height[diff] else (0 if valid == 1 else -1))
    return ig_gt, ig_det, dc, n_gt


def _stats(cls, gts, dets, dc_ov, ig_gt, ig_det, ov, compute_fp, compute_aos=False, thresh=0.0):
    NO_DET = -10000000.0
    thr = MIN_OVERLAP[cls]
    assigned = [False] * len(dets)
    ignored_thr = [compute_fp and d.score < thresh for d in dets]
    tp = fp = fn = 0
    v, delta = [], []
    for i in range(len(gts)):
        if ig_gt[i] == -1:
            continue
        det_idx, valid_det, max_ov, assigned_ign = -1, NO_DET, 0.0, False
        for j in range(len(dets)):
            if ig_det[j] == -1 or assigned[j] or ignored_thr[j]:
                continue
            o = ov[j, i]
            if not compute_fp and o > thr and dets[j].score > valid_det:
                det_idx, valid_det = j, dets[j].score
            elif compute_fp and o > thr and (o > max_ov or assigned_ign) and ig_det[j] == 0:
                max_ov, det_idx, valid_det, assigned_ign = o, j, 1.0, False
            elif compute_fp and o > thr and valid_det == NO_DET and ig_det[j] == 1:
                det_idx, valid_det, assigned_ign = j, 1.0, True
        if valid_det == NO_DET and ig_gt[i] == 0:
            fn += 1
        elif valid_det != NO_DET and (ig_gt[i] == 1 or ig_det[det_idx] == 1):
            assigned[det_idx] = True
        elif valid_det != NO_DET:
            tp += 1
            v.append(dets[det_idx].score)
            if compute_aos:
                delta.append(gts[i].alpha - dets[det_idx].alpha)
            assigned[det_idx] = True
    sim = 0.0
    if compute_fp:
        for j in range(len(dets)):
            if not (assigned[j] or ig_det[j] in (-1, 1) or ignored_thr[j]):
                fp += 1
        nstuff = 0
        for c in range(dc_ov.shape[1]):
            for j in range(len(dets)):
                if assigned[j] or ig_det[j] in (-1, 1) or ignored_thr[j]:
                    continue
                if dc_ov[j, c] > thr:
                    assigned[j] = True
                    nstuff += 1
        fp -= nstuff
        if compute_aos:
            sim = sum((1.0 + math.cos(dd)) / 2.0 for dd in delta) if (tp > 0 or fp > 0) else -1.0
    return tp, fp, fn, v, sim


def _thresholds(v: list[float], n_gt: int) -> list[float]:
    v = sorted(v, reverse=True)
    t, cur = [], 0.0
    for i in range(len(v)):
        l_rec = (i + 1) / n_gt
        r_rec = (i + 2) / n_gt if i < len(v) - 1 else l_rec
        if (r_rec - cur) < (cur - l_rec) and i < len(v) - 1:
            continue
        t.append(v[i])
        cur += 1.0 / (N_SAMPLE_PTS - 1.0)
    return t


def evaluate_python(gts: Sequence[list[KObj]], dets: Sequence[list[KObj]], classes: Sequence[str] = ("Car",),
                    metrics: Sequence[str] = METRICS, min_height: Sequence[float] = MIN_HEIGHT) -> dict:
    """Same output structure as :func:`run_official`. A class is evaluated only if detected at least once (devkit rule).
    AOS is computed with the 2D evaluation when every detection has a valid alpha (!= -10)."""
    out: dict = {}
    compute_aos = all(d.alpha != -10 for fr in dets for d in fr)
    for cls in classes:
        if not any(d.type.lower() == cls.lower() for fr in dets for d in fr):
            continue
        for metric in metrics:
            ovs = [_overlaps(d, g, metric) for g, d in zip(gts, dets)]
            dcs = [_dontcare_overlap(d, [x for x in g if x.type.lower() == "dontcare"], metric) for g, d in zip(gts, dets)]
            aos_on = compute_aos and metric == "2d"
            for di, dname in enumerate(DIFFS):
                cleaned = [_clean(cls, g, d, di, min_height) for g, d in zip(gts, dets)]
                n_gt = sum(c[3] for c in cleaned)
                v = []
                for k, (g, d) in enumerate(zip(gts, dets)):
                    v += _stats(cls, g, d, dcs[k], cleaned[k][0], cleaned[k][1], ovs[k], False)[3]
                th = _thresholds(v, n_gt) if n_gt else []
                tp = np.zeros(len(th)); fp = np.zeros(len(th)); fn = np.zeros(len(th)); sim = np.zeros(len(th))
                for k, (g, d) in enumerate(zip(gts, dets)):
                    for t, thv in enumerate(th):
                        a, b, c, _, s = _stats(cls, g, d, dcs[k], cleaned[k][0], cleaned[k][1], ovs[k], True, aos_on, thv)
                        tp[t] += a; fp[t] += b; fn[t] += c
                        if s != -1:
                            sim[t] += s
                prec = np.zeros(N_SAMPLE_PTS); aos = np.zeros(N_SAMPLE_PTS)
                for t in range(len(th)):
                    prec[t] = tp[t] / (tp[t] + fp[t])
                    aos[t] = sim[t] / (tp[t] + fp[t])
                for t in range(len(th)):
                    prec[t] = prec[t:].max()
                    aos[t] = aos[t:].max()
                out.setdefault(cls, {}).setdefault(metric, {})[dname] = ap_from_precision(prec) | {"precision": prec.tolist()}
                if aos_on:
                    out[cls].setdefault("aos", {})[dname] = ap_from_precision(aos) | {"precision": aos.tolist()}
    return out
