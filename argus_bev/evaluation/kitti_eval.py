"""KITTI-style 3D / BEV average precision (AP|R40) -- our implementation, not the official devkit.

Protocol (follows the KITTI object benchmark rules as closely as practical):
  * Difficulty filters on ground truth (2D box height in px, occlusion level, truncation):
        easy (>= 40, <= 0, <= 0.15), moderate (>= 25, <= 1, <= 0.30), hard (>= 25, <= 2, <= 0.50).
    GT of the evaluated class that fails the filter, and GT of the neighbouring class (Van for Car),
    is *ignored*: a detection matched to it is neither TP nor FP.
  * Detections whose projected 2D box is shorter than the difficulty's minimum height are discarded.
  * An unmatched detection whose 2D box lies > 50 % inside a DontCare region is ignored.
  * Matching: detections in descending score order, each to the unmatched GT with the highest IoU
    >= threshold (rotated BEV IoU or 3D IoU). This greedy matching is the common VOC-style variant
    and can differ slightly from the devkit's per-threshold matching.
  * AP|R40: mean of the interpolated precision max_{r' >= r} p(r') at r = 1/40, 2/40, ..., 1.

Range: GT and detections are restricted to the detector's x/y range by box centre (GT outside is
neither TP nor FN). Numbers are therefore NOT comparable with the KITTI leaderboard or papers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch import Tensor

from argus_bev.datasets.kitti import KittiFrame
from argus_bev.geometry.boxes import box_corners_lidar, boxes_2d_from_corners, kitti_camera_boxes_to_lidar, project_box_corners
from argus_bev.geometry.rotated_iou import iou_3d, iou_bev

DIFFICULTIES = {"easy": (40.0, 0, 0.15), "moderate": (25.0, 1, 0.30), "hard": (25.0, 2, 0.50)}
NEIGHBOUR = {"Car": ("Van",), "Pedestrian": ("Person_sitting",), "Cyclist": ()}
IMAGE_HW = (370, 1224)


@dataclass
class FrameEval:
    frame_id: str
    gt_boxes: Tensor        # (G, 7) LiDAR frame, float64
    gt_is_class: np.ndarray  # (G,) bool: evaluated class (else neighbour class)
    gt_height: np.ndarray   # (G,) 2D box height px
    gt_occluded: np.ndarray
    gt_truncated: np.ndarray
    dontcare: np.ndarray    # (D, 4) 2D boxes
    det_boxes: Tensor       # (N, 7) float64
    det_scores: np.ndarray  # (N,)
    det_height: np.ndarray  # (N,) projected 2D height px
    det_box2d: np.ndarray   # (N, 4)

    def iou(self, iou_type: str) -> np.ndarray:
        """(N, G) IoU between all detections and GT, computed once per type and cached."""
        cache = self.__dict__.setdefault("_iou_cache", {})
        if iou_type not in cache:
            if self.det_boxes.shape[0] and self.gt_boxes.shape[0]:
                cache[iou_type] = (iou_bev if iou_type == "bev" else iou_3d)(self.det_boxes, self.gt_boxes).numpy()
            else:
                cache[iou_type] = np.zeros((self.det_boxes.shape[0], self.gt_boxes.shape[0]))
        return cache[iou_type]


def _in_range(boxes: Tensor, xy_range: Sequence[float]) -> Tensor:
    x0, y0, x1, y1 = xy_range
    return (boxes[:, 0] >= x0) & (boxes[:, 0] < x1) & (boxes[:, 1] >= y0) & (boxes[:, 1] < y1)


def prepare_frame(frame: KittiFrame, det_boxes: Tensor, det_scores: Tensor, cls: str,
                  xy_range: Sequence[float], image_hw: tuple[int, int] = IMAGE_HW,
                  height_scale: float = 1.0) -> FrameEval:
    """Collect GT (class + neighbour class, in range), DontCare regions and in-range detections.

    ``image_hw`` clips projected detection boxes; ``height_scale`` multiplies GT and detection 2D heights
    before the difficulty thresholds (1 for KITTI; f_KITTI / f for another camera, so the thresholds
    select the same object distances)."""
    names = (cls,) + NEIGHBOUR.get(cls, ())
    objs = [o for o in frame.objects if o.cls in names]
    T = frame.calib.T_rect_from_lidar
    if objs:
        gt = kitti_camera_boxes_to_lidar(torch.tensor([o.box_camera() for o in objs], dtype=torch.float64), T)
        keep = _in_range(gt, xy_range)
    else:
        gt, keep = torch.zeros(0, 7, dtype=torch.float64), torch.zeros(0, dtype=torch.bool)
    objs = [o for o, k in zip(objs, keep.tolist()) if k]
    gt = gt[keep]
    det = det_boxes.double().cpu()
    sc = det_scores.double().cpu()
    dkeep = _in_range(det, xy_range)
    det, sc = det[dkeep], sc[dkeep]
    if det.shape[0]:
        uv, front = project_box_corners(box_corners_lidar(det), T, frame.calib.P2)
        b2 = boxes_2d_from_corners(uv, image_hw).numpy()
        b2[~front.all(dim=1).numpy()] = 0.0             # boxes reaching behind the camera: no valid 2D box
    else:
        b2 = np.zeros((0, 4))
    dc = np.array([o.bbox2d for o in frame.objects if o.cls == "DontCare"], dtype=np.float64).reshape(-1, 4)
    return FrameEval(
        frame_id=frame.frame_id, gt_boxes=gt, gt_is_class=np.array([o.cls == cls for o in objs], dtype=bool),
        gt_height=np.array([o.bbox2d[3] - o.bbox2d[1] for o in objs], dtype=np.float64) * height_scale,
        gt_occluded=np.array([o.occluded for o in objs]), gt_truncated=np.array([o.truncated for o in objs]),
        dontcare=dc, det_boxes=det, det_scores=sc.numpy(), det_height=(b2[:, 3] - b2[:, 1]) * height_scale, det_box2d=b2)


def _dontcare_overlap(det2d: np.ndarray, dc: np.ndarray) -> np.ndarray:
    """Max over DontCare regions of intersection / detection area, per detection."""
    if dc.shape[0] == 0 or det2d.shape[0] == 0:
        return np.zeros(det2d.shape[0])
    lt = np.maximum(det2d[:, None, :2], dc[None, :, :2])
    rb = np.minimum(det2d[:, None, 2:], dc[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area = np.clip(det2d[:, 2:] - det2d[:, :2], 1e-9, None).prod(-1)
    return (inter / area[:, None]).max(1)


def match_frame(f: FrameEval, iou_type: str, iou_threshold: float, difficulty: str) -> tuple[np.ndarray, np.ndarray, int]:
    """Returns (scores, is_tp) of non-ignored detections and the number of valid GT."""
    min_h, max_occ, max_trunc = DIFFICULTIES[difficulty]
    valid_gt = f.gt_is_class & (f.gt_height >= min_h) & (f.gt_occluded <= max_occ) & (f.gt_truncated <= max_trunc)
    n_valid = int(valid_gt.sum())
    keep = f.det_height >= min_h
    scores, box2d = f.det_scores[keep], f.det_box2d[keep]
    if scores.shape[0] == 0:
        return np.zeros(0), np.zeros(0, dtype=bool), n_valid
    iou = f.iou(iou_type)[keep]
    order = np.argsort(-scores, kind="stable")
    matched = np.zeros(f.gt_boxes.shape[0], dtype=bool)
    dc = _dontcare_overlap(box2d, f.dontcare)
    out_s, out_tp = [], []
    for d in order:
        cand = np.where(~matched & (iou[d] >= iou_threshold))[0]
        if cand.size:
            g = cand[np.argmax(iou[d, cand])]
            matched[g] = True
            if valid_gt[g]:
                out_s.append(scores[d]); out_tp.append(True)
            continue                                    # matched an ignored GT: neither TP nor FP
        if dc[d] > 0.5:
            continue                                    # inside a DontCare region
        out_s.append(scores[d]); out_tp.append(False)
    return np.asarray(out_s), np.asarray(out_tp, dtype=bool), n_valid


def average_precision(scores: np.ndarray, is_tp: np.ndarray, n_gt: int, recall_points: int = 40) -> dict[str, object]:
    """Interpolated AP over ``recall_points`` equally spaced recall levels (1/R ... 1)."""
    if n_gt == 0:
        return {"ap": float("nan"), "n_gt": 0, "n_det": int(len(scores))}
    order = np.argsort(-scores, kind="stable")
    tp = np.cumsum(is_tp[order])
    fp = np.cumsum(~is_tp[order])
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1)
    levels = np.linspace(1.0 / recall_points, 1.0, recall_points)
    interp = np.array([precision[recall >= r].max() if np.any(recall >= r) else 0.0 for r in levels])
    return {"ap": float(interp.mean() * 100), "n_gt": n_gt, "n_det": int(len(scores)),
            "max_recall": float(recall[-1]) if len(recall) else 0.0, "precision_at_levels": interp.tolist()}


def evaluate(frames: Sequence[FrameEval], iou_thresholds: Sequence[float] = (0.7, 0.5),
             recall_points: int = 40) -> dict[str, dict[str, object]]:
    """All (bev|3d) x difficulty x IoU-threshold combinations; keys like 'bev_moderate_iou0.7'."""
    out: dict[str, dict[str, object]] = {}
    for iou_type in ("bev", "3d"):
        for thr in iou_thresholds:
            for diff in DIFFICULTIES:
                s, t, n = [], [], 0
                for f in frames:
                    fs, ft, fn = match_frame(f, iou_type, thr, diff)
                    s.append(fs); t.append(ft); n += fn
                out[f"{iou_type}_{diff}_iou{thr}"] = average_precision(
                    np.concatenate(s) if s else np.zeros(0), np.concatenate(t) if t else np.zeros(0, dtype=bool), n, recall_points)
    return out
