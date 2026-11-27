import numpy as np
import pytest
import torch

from argus_bev.evaluation.kitti_eval import FrameEval, average_precision, evaluate, match_frame


def frame(gt, is_class, heights, dets, scores, det_heights, occl=None, trunc=None, dontcare=None, det2d=None):
    g = len(gt)
    return FrameEval(
        frame_id="x", gt_boxes=torch.tensor(gt, dtype=torch.float64).reshape(-1, 7), gt_is_class=np.array(is_class, bool),
        gt_height=np.array(heights, float), gt_occluded=np.array(occl or [0] * g), gt_truncated=np.array(trunc or [0.0] * g),
        dontcare=np.array(dontcare or [], float).reshape(-1, 4), det_boxes=torch.tensor(dets, dtype=torch.float64).reshape(-1, 7),
        det_scores=np.array(scores, float), det_height=np.array(det_heights, float),
        det_box2d=np.array(det2d if det2d is not None else [[0, 0, 10, h] for h in det_heights], float).reshape(-1, 4))


CAR = [10, 0, -0.8, 4, 1.7, 1.5, 0.0]
CAR2 = [20, 5, -0.8, 4, 1.7, 1.5, 0.5]


def test_perfect_and_empty() -> None:
    f = frame([CAR, CAR2], [True, True], [60, 40], [CAR, CAR2], [0.9, 0.8], [60, 40])
    ap = evaluate([f])
    assert ap["3d_moderate_iou0.7"]["ap"] == pytest.approx(100.0) and ap["bev_easy_iou0.7"]["ap"] == pytest.approx(100.0)
    none = frame([CAR], [True], [60], [], [], [])
    assert evaluate([none])["3d_moderate_iou0.7"]["ap"] == 0.0


def test_false_positive_ranked_first_lowers_ap() -> None:
    fp = [40, -10, -0.8, 4, 1.7, 1.5, 0]
    f = frame([CAR], [True], [60], [fp, CAR], [0.9, 0.5], [60, 60])
    s, tp, n = match_frame(f, "3d", 0.7, "moderate")
    assert n == 1 and tp.tolist() == [True, False] or tp.tolist() == [False, True]
    assert evaluate([f])["3d_moderate_iou0.7"]["ap"] == pytest.approx(50.0)     # precision 1/2 at every recall level


def test_ignored_gt_and_neighbour_class() -> None:
    van = [10, 0, -0.8, 5, 2.0, 2.0, 0]
    f = frame([van], [False], [60], [van], [0.9], [60])              # detection on a Van: ignored, not FP
    s, tp, n = match_frame(f, "bev", 0.7, "moderate")
    assert n == 0 and len(s) == 0
    hard = frame([CAR], [True], [60], [CAR], [0.9], [60], occl=[2])  # occlusion 2: ignored for moderate
    assert match_frame(hard, "3d", 0.7, "moderate")[2] == 0 and match_frame(hard, "3d", 0.7, "hard")[2] == 1


def test_small_detections_and_dontcare() -> None:
    f = frame([], [], [], [CAR], [0.9], [20])                         # 2D height 20 < 25: discarded
    assert len(match_frame(f, "3d", 0.7, "moderate")[0]) == 0
    g = frame([], [], [], [CAR], [0.9], [60], dontcare=[[0, 0, 100, 100]], det2d=[[10, 10, 50, 70]])
    assert len(match_frame(g, "3d", 0.7, "moderate")[0]) == 0         # inside DontCare: ignored
    h = frame([], [], [], [CAR], [0.9], [60], dontcare=[[0, 0, 15, 15]], det2d=[[10, 10, 50, 70]])
    assert match_frame(h, "3d", 0.7, "moderate")[1].tolist() == [False]


def test_iou_threshold_and_r40() -> None:
    off = [10.6, 0, -0.8, 4, 1.7, 1.5, 0]                            # BEV IoU (3.4*1.7)/(2*6.8-5.78) = 0.74
    f = frame([CAR], [True], [60], [off], [0.9], [60])
    assert evaluate([f])["bev_moderate_iou0.7"]["ap"] == pytest.approx(100.0)
    far = [11.5, 0, -0.8, 4, 1.7, 1.5, 0]                            # IoU 0.45: FN at 0.7 and 0.5
    assert evaluate([frame([CAR], [True], [60], [far], [0.9], [60])])["bev_moderate_iou0.5"]["ap"] == 0.0
    r = average_precision(np.array([0.9, 0.8]), np.array([True, False]), 2, 40)  # recall 0.5 max
    assert r["ap"] == pytest.approx(50.0) and r["max_recall"] == 0.5
    assert np.isnan(average_precision(np.zeros(0), np.zeros(0, bool), 0)["ap"])
