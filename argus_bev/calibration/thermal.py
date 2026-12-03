"""Thermal (FIR) camera calibration for STF: *estimated*, because the release has none.

STF ships thermal images (Axis Q1922, 640 x 480, 17 um pixels) and only a nominal mounting pose
(``body -> fir_axis_roof_optical``: an axis permutation, no fine calibration) - no intrinsics, no
distortion, no refined extrinsics. We estimate a pinhole model (f, cx, cy) and a small rotation
correction of the nominal pose; translation stays nominal (a few cm move targets at >= 5 m by well
under the fit's pixel precision). Lens distortion is not modelled.

Primary objective - warm-body targets. Pedestrians are reliably warmer than their surroundings in
LWIR. Their 3D boxes come from the STF annotation (LiDAR / RGB), i.e. independent of the thermal
image. For a hypothesis we project each box and measure ``box_heat_contrast`` (mean inside minus
mean of the surrounding ring, in image std units); a box leaving the image counts as a miss. Every
hypothesis is scored on the *same* boxes (those in view at a narrow reference FOV), so zooming out
cannot buy coverage. This is a target-based calibration with people as targets.

Secondary, independent check - LiDAR depth edges vs thermal edges (after Levinson & Thrun 2013):
contrast of the decaying thermal edge map at projected depth-discontinuity points vs smooth-surface
points. On its own this score has a wrong optimum on STF (it prefers a short focal length with a
10 deg yaw that visibly mis-places every object), so it is reported, not optimised.

The result is stored as JSON with ``"source": "estimated"`` and its validation metrics. It must never
be presented as a factory calibration.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

THERMAL_HW = (480, 640)
PIXEL_PITCH_MM = 0.017
# Axis Q1922 lens options -> focal length in pixels (focal_mm / pixel pitch)
LENS_OPTIONS_PX = {"10mm": 10 / PIXEL_PITCH_MM, "19mm": 19 / PIXEL_PITCH_MM, "35mm": 35 / PIXEL_PITCH_MM}


def rotvec_to_matrix(r: np.ndarray) -> np.ndarray:
    R, _ = cv2.Rodrigues(np.asarray(r, dtype=np.float64).reshape(3, 1))
    return R


@dataclass
class ThermalCalibration:
    K: list[list[float]]                    # 3x3 pinhole intrinsics (pixels)
    T_fir_from_lidar: list[list[float]]     # 4x4 LiDAR -> thermal optical frame
    image_hw: tuple[int, int] = THERMAL_HW
    source: str = "estimated"               # never "factory": STF releases no FIR calibration
    method: str = ""
    params: dict = field(default_factory=dict)
    validation: dict = field(default_factory=dict)

    @property
    def K_np(self) -> np.ndarray:
        return np.asarray(self.K, dtype=np.float64)

    @property
    def T_np(self) -> np.ndarray:
        return np.asarray(self.T_fir_from_lidar, dtype=np.float64)

    def project(self, pts_lidar: np.ndarray, min_depth: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(N, 3) LiDAR points -> pixel (N, 2), depth (N,), in-image mask (N,)."""
        return project_points(self.K_np, self.T_np, pts_lidar, self.image_hw, min_depth)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "ThermalCalibration":
        d = json.loads(Path(path).read_text())
        d["image_hw"] = tuple(d["image_hw"])
        return cls(**d)


def project_points(K: np.ndarray, T: np.ndarray, pts: np.ndarray, hw: tuple[int, int],
                   min_depth: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pc = pts[:, :3] @ T[:3, :3].T + T[:3, 3]
    z = pc[:, 2]
    zs = np.where(z > min_depth, z, 1.0)
    u = K[0, 0] * pc[:, 0] / zs + K[0, 2]
    v = K[1, 1] * pc[:, 1] / zs + K[1, 2]
    ok = (z > min_depth) & (u >= 0) & (u <= hw[1] - 1) & (v >= 0) & (v <= hw[0] - 1)
    return np.stack([u, v], 1), z, ok


def params_to_calibration(p: np.ndarray, T_nominal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """p = (f, cx, cy, rx, ry, rz) -> K, T_fir<-lidar (rotation correction applied in the camera frame)."""
    f, cx, cy = p[:3]
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64)
    D = np.eye(4)
    D[:3, :3] = rotvec_to_matrix(p[3:6])
    return K, D @ T_nominal


def lidar_edge_points(raw: np.ndarray, min_jump: float = 0.3, max_range: float = 80.0,
                      smooth_jump: float = 0.03, n_smooth: int = 4000, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(N, 5) STF scan [x, y, z, intensity, ring] -> depth-discontinuity points (M, 3), their weights (M,)
    and a random subset of smooth-surface points (S, 3) (both neighbours within ``smooth_jump`` m)."""
    out_p, out_w, out_s = [], [], []
    rng = np.linalg.norm(raw[:, :3], axis=1)
    az = np.arctan2(raw[:, 1], raw[:, 0])
    ring = raw[:, 4].astype(np.int64)
    for r in np.unique(ring):
        idx = np.where(ring == r)[0]
        if idx.size < 3:
            continue
        idx = idx[np.argsort(az[idx])]
        d = rng[idx]
        prev = np.r_[d[0], d[:-1]] - d
        nxt = np.r_[d[1:], d[-1]] - d
        jump = np.maximum(np.maximum(prev, nxt), 0.0)
        keep = (jump > min_jump) & (d < max_range)
        out_p.append(raw[idx[keep], :3])
        out_w.append(np.sqrt(jump[keep]))
        smooth = (np.abs(prev) < smooth_jump) & (np.abs(nxt) < smooth_jump) & (d < max_range) & (d > 2.0)
        out_s.append(raw[idx[smooth], :3])
    if not out_p:
        return np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3))
    sm = np.concatenate(out_s).astype(np.float64)
    if sm.shape[0] > n_smooth:
        sm = sm[np.random.default_rng(seed).choice(sm.shape[0], n_smooth, replace=False)]
    return np.concatenate(out_p).astype(np.float64), np.concatenate(out_w), sm


def thermal_edge_map(img: np.ndarray, radius: int = 10, gamma: float = 0.8) -> np.ndarray:
    """Edge strength in [0, 1] spread with a decaying max filter (smooth basin for the alignment score)."""
    g = cv2.GaussianBlur(img.astype(np.float32), (3, 3), 0)
    e = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    e = np.clip(e / max(float(np.percentile(e, 99)), 1e-6), 0.0, 1.0)
    out = e.copy()
    for k in range(1, radius + 1):
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        out = np.maximum(out, (gamma ** k) * cv2.dilate(e, ker))
    return out


@dataclass
class EdgeFrame:
    frame_id: str
    pts: np.ndarray       # (M, 3) LiDAR edge points
    w: np.ndarray         # (M,)
    smooth: np.ndarray    # (S, 3) smooth-surface LiDAR points
    D: np.ndarray         # (H, W) thermal edge map
    E: np.ndarray         # (H, W) raw normalised edge magnitude (for pixel-distance metrics)


def _sample(D: np.ndarray, uv: np.ndarray) -> np.ndarray:
    return cv2.remap(D, uv[:, 0].astype(np.float32)[None], uv[:, 1].astype(np.float32)[None], cv2.INTER_LINEAR)[0]


def frame_score(K: np.ndarray, T: np.ndarray, fr: EdgeFrame) -> float:
    """Edge-vs-smooth contrast of the thermal edge map at projected LiDAR points (0 if too few in view)."""
    uv, _, ok = project_points(K, T, fr.pts, fr.D.shape)
    uvs, _, oks = project_points(K, T, fr.smooth, fr.D.shape)
    if ok.sum() < 20 or oks.sum() < 50:
        return 0.0
    edge = float((fr.w[ok] * _sample(fr.D, uv[ok])).sum() / fr.w[ok].sum())
    return edge - float(_sample(fr.D, uvs[oks]).mean())


def total_score(p: np.ndarray, T_nominal: np.ndarray, frames: list[EdgeFrame]) -> float:
    K, T = params_to_calibration(p, T_nominal)
    return float(np.mean([frame_score(K, T, f) for f in frames]))


def edge_pixel_distance(K: np.ndarray, T: np.ndarray, fr: EdgeFrame, w_min: float = 1.0,
                        edge_thr: float = 0.35) -> np.ndarray:
    """Distance (px) from projected strong LiDAR edge points to the nearest strong thermal edge pixel."""
    edges = (fr.E > edge_thr).astype(np.uint8)
    if edges.sum() == 0:
        return np.zeros(0)
    dist = cv2.distanceTransform(1 - edges, cv2.DIST_L2, 5)
    sel = fr.w >= w_min
    uv, _, ok = project_points(K, T, fr.pts[sel], fr.D.shape)
    if ok.sum() == 0:
        return np.zeros(0)
    return dist[np.round(uv[ok, 1]).astype(int), np.round(uv[ok, 0]).astype(int)]


def box_heat_contrast(img: np.ndarray, box: np.ndarray, ring: float = 0.5) -> float | None:
    """(mean inside 2D box - mean of the surrounding ring) / image std. None if the box leaves the image."""
    H, W = img.shape
    x0, y0, x1, y1 = box
    if x1 - x0 < 4 or y1 - y0 < 8 or x0 < 0 or y0 < 0 or x1 >= W or y1 >= H:
        return None
    bw, bh = x1 - x0, y1 - y0
    X0, Y0 = max(0, int(x0 - ring * bw)), max(0, int(y0 - ring * bh))
    X1, Y1 = min(W, int(x1 + ring * bw)), min(H, int(y1 + ring * bh))
    outer = img[Y0:Y1, X0:X1].astype(np.float64)
    inner = img[int(y0):int(y1), int(x0):int(x1)].astype(np.float64)
    ring_sum, ring_n = outer.sum() - inner.sum(), outer.size - inner.size
    if ring_n <= 0:
        return None
    s = float(img.std()) or 1.0
    return float((inner.mean() - ring_sum / ring_n) / s)


def math_deg(r: np.ndarray) -> float:
    return float(np.linalg.norm(r) * 180.0 / math.pi)


def project_box(K: np.ndarray, T: np.ndarray, corners: np.ndarray, hw: tuple[int, int] = THERMAL_HW) -> np.ndarray | None:
    """(8, 3) LiDAR box corners -> enclosing 2D box (x0, y0, x1, y1), or None unless fully in view."""
    uv, _, ok = project_points(K, T, corners, hw, min_depth=0.5)
    return np.r_[uv.min(0), uv.max(0)] if ok.all() else None


@dataclass
class WarmTarget:
    frame_id: str
    image: np.ndarray       # (H, W) thermal image
    corners: np.ndarray     # (8, 3) pedestrian box corners, LiDAR frame


MISS_CONTRAST = -0.5


def warm_body_contrasts(K: np.ndarray, T: np.ndarray, targets: list[WarmTarget]) -> np.ndarray:
    """Per-target box-vs-ring heat contrast; ``MISS_CONTRAST`` when the box leaves the image."""
    out = np.empty(len(targets))
    for i, t in enumerate(targets):
        b = project_box(K, T, t.corners, t.image.shape)
        c = None if b is None else box_heat_contrast(t.image, b)
        out[i] = MISS_CONTRAST if c is None else c
    return out


def warm_body_score(p: np.ndarray, T_nominal: np.ndarray, targets: list[WarmTarget]) -> float:
    K, T = params_to_calibration(p, T_nominal)
    return float(warm_body_contrasts(K, T, targets).mean())
