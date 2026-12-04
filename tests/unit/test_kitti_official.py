"""Phase 11: KITTI-format writer and the Python port of the official devkit (cross-checked with the binary)."""

import math
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from argus_bev.evaluation import kitti_official as K
from argus_bev.geometry.boxes import kitti_camera_boxes_to_lidar

REPO = Path(__file__).resolve().parents[2]
LABELS = REPO / "data/kitti_native/object/training/label_2"


def obj(t="Car", x1=100, y1=100, x2=200, y2=180, trunc=0.0, occ=0, h=1.5, w=1.6, l=3.9, x=0.0, y=1.6, z=20.0, ry=0.0, score=1.0, alpha=0.0):
    return K.KObj(t, trunc, occ, alpha, x1, y1, x2, y2, h, w, l, x, y, z, ry, score)


def test_perfect_detections_give_100_and_misses_lower_recall() -> None:
    n = 80                                                                       # >= 40 GT: every recall step reachable
    gts = [[obj(x=float(i))] for i in range(n)]
    dets = [[obj(x=float(i), score=1 - i / 1000)] for i in range(n)]
    r = K.evaluate_python(gts, dets)
    for m in ("2d", "bev", "3d", "aos"):
        assert r["Car"][m]["moderate"]["ap_r40"] == pytest.approx(100.0)
    half = [d if i % 2 == 0 else [] for i, d in enumerate(dets)]
    r = K.evaluate_python(gts, half)
    # recall reaches 0.5 at precision 1: R40 = 20/40 (recall 1/40 ... 20/40), R11 = 6/11 (0, 0.1, ..., 0.5)
    assert r["Car"]["3d"]["moderate"]["ap_r40"] == pytest.approx(50.0)
    assert r["Car"]["3d"]["moderate"]["ap_r11"] == pytest.approx(600 / 11)


def test_official_thresholds_need_many_ground_truth_objects() -> None:
    """Devkit behaviour kept on purpose: one score threshold per 1/40 recall step, so with only 10 GT objects
    perfect detections fill 10 of the 41 precision slots (AP|R40 = 9/40). The val split has thousands of cars."""
    gts = [[obj(x=float(i))] for i in range(10)]
    dets = [[obj(x=float(i), score=0.9)] for i in range(10)]
    assert K.evaluate_python(gts, dets)["Car"]["3d"]["moderate"]["ap_r40"] == pytest.approx(22.5)


def test_devkit_rules_ignored_classes_heights_and_dontcare() -> None:
    # per frame: a Car (TP), a Van with a detection on it (neighbour class: neither TP nor FP) and a detection inside a
    # DontCare region (suppressed in 2D only: this KITTI-style DontCare has no 3D box)
    dc = obj("DontCare", x1=800, y1=100, x2=900, y2=200, h=-1, w=-1, l=-1, x=-1000, y=-1000, z=-1000, ry=-10)
    gts, dets = [], []
    for i in range(60):
        gts.append([obj(x=float(i)), obj("Van", x=float(i), z=40.0, x1=500, x2=600), dc])
        dets.append([obj(x=float(i), score=0.5 + i / 1000), obj(x=float(i), z=40.0, x1=500, x2=600, score=0.4),
                     obj(x=float(i) + 5, z=60.0, x1=810, x2=890, y1=110, y2=190, score=0.95)])
    r = K.evaluate_python(gts, dets)
    assert r["Car"]["2d"]["moderate"]["ap_r40"] == pytest.approx(100.0)
    assert r["Car"]["3d"]["moderate"]["ap_r40"] < 60.0                          # the high-scoring FP counts in 3D
    assert "Pedestrian" not in r                                                 # classes never detected are not evaluated
    # a GT of 40 px is ignored at 'easy' (height <= 40) but valid at 'moderate'
    ig_gt, _, _, n_easy = K._clean("Car", [obj(y1=100, y2=140)], [], 0, K.MIN_HEIGHT)
    assert ig_gt == [1] and n_easy == 0
    assert K._clean("Car", [obj(y1=100, y2=140)], [], 1, K.MIN_HEIGHT)[3] == 1


def test_overlap_threshold_is_strict() -> None:
    g, d = obj(), obj(score=0.9)
    ig_gt, ig_det, dc, n = K._clean("Car", [g], [d], 1, K.MIN_HEIGHT)
    for ov, tp in ((0.7, 0), (0.7 + 1e-9, 1)):                                   # devkit: overlap > MIN_OVERLAP
        assert K._stats("Car", [g], [d], np.zeros((1, 0)), ig_gt, ig_det, np.array([[ov]]), True)[0] == tp
    # sanity of the geometric overlap: same box shifted by s along its length l: IoU = (l - s) / (l + s)
    s = 4.0 * 0.3 / 1.7
    assert K._overlaps([obj(l=4.0, w=2.0, x=s)], [obj(l=4.0, w=2.0)], "bev")[0, 0] == pytest.approx(0.7, abs=1e-9)


def test_result_lines_round_trip_and_alpha() -> None:
    T = torch.eye(4, dtype=torch.float64)
    T[:3, :3] = torch.tensor([[0.0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=torch.float64)   # LiDAR -> camera axes
    P2 = torch.tensor([[700.0, 0, 600, 0], [0, 700, 180, 0], [0, 0, 1, 0]], dtype=torch.float64)
    b = torch.tensor([[20.0, 3.0, -0.8, 4.0, 1.7, 1.5, 0.4]], dtype=torch.float64)
    line = K.kitti_result_lines(b, torch.tensor([0.8]), T, P2, (375, 1242))[0].split()
    h, w, l, x, y, z, ry = map(float, line[8:15])
    back = kitti_camera_boxes_to_lidar(torch.tensor([[x, y, z, h, w, l, ry]], dtype=torch.float64), T)[0]
    assert torch.allclose(back, b[0], atol=1e-3)
    alpha = float(line[3])
    expect = ry - math.atan2(x, z)
    assert math.cos(alpha - expect) == pytest.approx(1.0, abs=1e-9)
    assert float(line[15]) == pytest.approx(0.8) and 0 <= float(line[4]) < float(line[6]) <= 1242


@pytest.mark.skipif(not (K.OFFICIAL_BIN.is_file() and LABELS.is_dir()), reason="needs the compiled devkit and KITTI labels")
def test_python_port_matches_official_binary(tmp_path) -> None:
    ids = sorted(p.stem for p in LABELS.glob("*.txt"))[:120]
    rng = random.Random(1)
    det_dir = tmp_path / "data"
    det_dir.mkdir()
    for f in ids:
        out = []
        for ln in (LABELS / f"{f}.txt").read_text().splitlines():
            p = ln.split()
            if p[0] not in ("Car", "Van") or rng.random() < 0.2:
                continue
            v = [float(x) for x in p[1:15]]
            for k in (10, 11, 12):
                v[k] += rng.gauss(0, 0.2)
            v[13] += rng.gauss(0, 0.1)
            out.append("Car " + " ".join(f"{a:.4f}" for a in v) + f" {rng.random():.4f}")
        (det_dir / f"{f}.txt").write_text("\n".join(out) + ("\n" if out else ""))
    official = K.run_official(LABELS, det_dir, ids)
    port = K.evaluate_python([K.parse_kitti_txt(LABELS / f"{f}.txt", False) for f in ids],
                             [K.parse_kitti_txt(det_dir / f"{f}.txt", True) for f in ids])
    for m in ("2d", "aos", "bev", "3d"):
        for d in K.DIFFS:
            assert np.allclose(official["Car"][m][d]["precision"], port["Car"][m][d]["precision"], atol=1e-6), (m, d)


def _line(o: K.KObj, score: bool) -> str:
    s = (f"{o.type} {o.truncation:.2f} {o.occlusion:d} {o.alpha:.2f} {o.x1:.2f} {o.y1:.2f} {o.x2:.2f} {o.y2:.2f} "
         f"{o.h:.2f} {o.w:.2f} {o.l:.2f} {o.t1:.2f} {o.t2:.2f} {o.t3:.2f} {o.ry:.2f}")
    return s + (f" {o.score:.4f}" if score else "")


def test_dontcare_with_3d_box_suppresses_fp_in_bev_and_3d(tmp_path) -> None:
    """Some KITTI-format datasets (Seeing Through Fog) give DontCare objects a real 3D box. The devkit then also
    suppresses detections on them in BEV / 3D (overlap w.r.t. the detection > MIN_OVERLAP); KITTI's own DontCare
    (dims -1 at -1000 m) never does. Found by the port-vs-binary check on STF."""
    gts, dets = [], []
    for i in range(60):
        dc3d = obj("DontCare", x1=800, x2=900, x=float(i), z=50.0)                           # 3D DontCare box
        gts.append([obj(x=float(i)), dc3d])
        dets.append([obj(x=float(i), score=0.5), obj(x=float(i), z=50.0, x1=800, x2=900, score=0.9)])
    r = K.evaluate_python(gts, dets)
    for m in ("2d", "bev", "3d"):
        assert r["Car"][m]["moderate"]["ap_r40"] == pytest.approx(100.0), m                 # the FP on the DontCare is not counted
    if K.OFFICIAL_BIN.is_file():
        for name, rows in (("gt", gts), ("data", dets)):
            (tmp_path / name).mkdir()
            for k, objs in enumerate(rows):
                (tmp_path / name / f"{k:06d}.txt").write_text("".join(_line(o, name == "data") + "\n" for o in objs))
        official = K.run_official(tmp_path / "gt", tmp_path / "data", [f"{k:06d}" for k in range(60)])
        for m in ("2d", "bev", "3d"):
            assert np.allclose(official["Car"][m]["moderate"]["precision"], r["Car"][m]["moderate"]["precision"], atol=1e-6), m
