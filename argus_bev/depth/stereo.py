"""Stereo depth from rectified KITTI pairs: OpenCV SGBM, left-right consistency, masks, metric depth.

Stereo depth is an *estimate*, never ground truth. LiDAR projected into the image gives a separate,
sparse depth that this module never uses: LiDAR enters only through evaluation scripts, and no
parameter here was tuned against it.

Pipeline (``estimate_stereo_depth``):
  1. optional downscale of both images; P2/P3 updated with ``resize_projection``
  2. left disparity d_L = SGBM(L, R); right disparity d_R from the mirrored pair
  3. left-right check: |d_L(u) - d_R(u - d_L(u))| <= lr_max_diff
  4. Z = fx * b / d with fx from the (scaled) P2 and b = t2_x - t3_x from P2/P3
  5. range clipping: depths outside [min_depth, max_depth] are marked invalid (not clamped)
Every invalid pixel keeps a reason code (``INVALID_*``) so masks can be inspected.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch

from argus_bev.calibration.kitti import KittiCalibration
from argus_bev.geometry.projection import resize_projection, split_projection, stereo_baseline

VALID, INVALID_NO_MATCH, INVALID_LR, INVALID_RANGE = 0, 1, 2, 3
INVALID_NAMES = {VALID: "valid", INVALID_NO_MATCH: "no SGBM match", INVALID_LR: "left-right inconsistent",
                 INVALID_RANGE: "outside depth range"}


@dataclass(frozen=True)
class SGBMParams:
    num_disparities: int = 128   # multiple of 16; at full KITTI resolution d <= 128 px <=> Z >= ~3 m
    block_size: int = 5
    uniqueness_ratio: int = 10
    speckle_window: int = 100
    speckle_range: int = 2
    disp12_max_diff: int = 1


@dataclass(frozen=True)
class StereoConfig:
    sgbm: SGBMParams = SGBMParams()
    scale: float = 1.0           # image scale for matching (0.5 = half resolution, ~4x faster)
    lr_check: bool = True
    lr_max_diff: float = 1.0     # px at the matching resolution
    # SGBM border padding (see compute_disparity): "right" pads only the right-image pass used by the
    # LR check (otherwise valid left pixels near the right border are rejected for lack of a partner);
    # "both" also pads the left pass (recovers the left border band, measured ~2.5x higher error there);
    # "none" disables padding.
    border_padding: str = "right"

    def __post_init__(self) -> None:
        if self.border_padding not in ("none", "right", "both"):
            raise ValueError(f"border_padding must be none|right|both, got {self.border_padding!r}")
    min_depth: float = 2.0       # m
    max_depth: float = 80.0      # m; stereo error grows with Z^2, far depth is unreliable

    @classmethod
    def from_dict(cls, d: dict) -> "StereoConfig":
        d = dict(d)
        sgbm = SGBMParams(**d.pop("sgbm", {}))
        return cls(sgbm=sgbm, **d)


@dataclass
class StereoDepth:
    """Stereo estimate at the matching resolution (``hw``); depth 0 and confidence 0 where invalid."""

    disparity: np.ndarray        # (H, W) float32, NaN where SGBM found no match
    depth: np.ndarray            # (H, W) float32 metres, 0 where invalid
    valid: np.ndarray            # (H, W) bool
    confidence: np.ndarray       # (H, W) float32 in [0, 1]; heuristic from the LR residual
    invalid_reason: np.ndarray   # (H, W) uint8, see INVALID_*
    P2: torch.Tensor             # projection matrix of the matching resolution (left camera)
    fx: float
    baseline: float
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def hw(self) -> tuple[int, int]:
        return self.depth.shape  # type: ignore[return-value]

    def fractions(self) -> dict[str, float]:
        n = self.invalid_reason.size
        return {name: float((self.invalid_reason == code).sum() / n) for code, name in INVALID_NAMES.items()}


def _sgbm(params: SGBMParams) -> cv2.StereoSGBM:
    if params.num_disparities % 16 or params.num_disparities <= 0:
        raise ValueError("num_disparities must be a positive multiple of 16")
    bs = params.block_size
    return cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=params.num_disparities, blockSize=bs,
        P1=8 * 3 * bs * bs, P2=32 * 3 * bs * bs, disp12MaxDiff=params.disp12_max_diff,
        uniquenessRatio=params.uniqueness_ratio, speckleWindowSize=params.speckle_window,
        speckleRange=params.speckle_range, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img


def compute_disparity(left_rgb: np.ndarray, right_rgb: np.ndarray, params: SGBMParams = SGBMParams(),
                      pad: int = 0) -> np.ndarray:
    """Left-image disparity in pixels (float32, NaN where invalid) for a rectified pair.

    OpenCV's SGBM returns no disparity for the first ``num_disparities`` columns because it cannot
    evaluate the full search range there. ``pad > 0`` prepends that many black columns to both
    images (and crops them afterwards) so those columns are searched; pixels whose true match lies
    outside the other image then match into the black band, so padding must be combined with the
    left-right check (or used only where such pixels are never consulted).
    """
    if left_rgb.shape != right_rgb.shape:
        raise ValueError(f"stereo images differ in shape: {left_rgb.shape} vs {right_rgb.shape}")
    gl, gr = _gray(left_rgb), _gray(right_rgb)
    if pad:
        gl = cv2.copyMakeBorder(gl, 0, 0, pad, 0, cv2.BORDER_CONSTANT, value=0)
        gr = cv2.copyMakeBorder(gr, 0, 0, pad, 0, cv2.BORDER_CONSTANT, value=0)
    disp = _sgbm(params).compute(gl, gr).astype(np.float32) / 16.0   # fixed-point x16
    disp = np.ascontiguousarray(disp[:, pad:])
    disp[disp <= 0] = np.nan
    return disp


def compute_right_disparity(left_rgb: np.ndarray, right_rgb: np.ndarray, params: SGBMParams = SGBMParams(),
                            pad: int = 0) -> np.ndarray:
    """Right-image disparity (u_L - u_R, indexed by u_R) via SGBM on the mirrored, swapped pair.

    Mirroring turns the right image into a "left" image whose matches lie to its left, so the same
    matcher applies; no opencv-contrib dependency is needed. Without ``pad`` the right image's
    rightmost ``num_disparities`` columns get no disparity, which would make the left-right check
    reject valid left pixels near the right border.
    """
    flipped = compute_disparity(np.ascontiguousarray(right_rgb[:, ::-1]), np.ascontiguousarray(left_rgb[:, ::-1]), params, pad)
    return np.ascontiguousarray(flipped[:, ::-1])


def left_right_residual(disp_left: np.ndarray, disp_right: np.ndarray) -> np.ndarray:
    """``|d_L(u) - d_R(u - d_L(u))|`` per left pixel; NaN where either disparity is missing."""
    H, W = disp_left.shape
    u = np.arange(W, dtype=np.float32)[None, :].repeat(H, axis=0)
    ur = np.rint(u - np.nan_to_num(disp_left, nan=-1e6)).astype(np.int64)
    inside = np.isfinite(disp_left) & (ur >= 0) & (ur < W)
    rows = np.arange(H)[:, None].repeat(W, axis=1)
    dr = np.full_like(disp_left, np.nan)
    dr[inside] = disp_right[rows[inside], ur[inside]]
    return np.abs(disp_left - dr)


def disparity_to_depth_np(disparity: np.ndarray, fx: float, baseline: float) -> np.ndarray:
    """``Z = fx b / d`` (float32, NaN where d is NaN or <= 0)."""
    if fx <= 0 or baseline <= 0:
        raise ValueError(f"fx and baseline must be positive, got fx={fx}, baseline={baseline}")
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (fx * baseline / disparity).astype(np.float32)
    z[~(disparity > 0)] = np.nan
    return z


def estimate_stereo_depth(left_rgb: np.ndarray, right_rgb: np.ndarray, calib: KittiCalibration,
                          config: StereoConfig = StereoConfig()) -> StereoDepth:
    """Full stereo pipeline for camera 2 (left) / camera 3 (right); see module docstring."""
    t0 = time.perf_counter()
    H, W = left_rgb.shape[:2]
    P2, P3 = calib.P2, calib.P3
    if config.scale != 1.0:
        hw = (round(H * config.scale), round(W * config.scale))
        left_rgb = cv2.resize(left_rgb, hw[::-1], interpolation=cv2.INTER_AREA)
        right_rgb = cv2.resize(right_rgb, hw[::-1], interpolation=cv2.INTER_AREA)
        P2, P3 = resize_projection(P2, (H, W), hw), resize_projection(P3, (H, W), hw)
    fx = float(split_projection(P2)[0][0, 0])
    b = stereo_baseline(P2, P3)
    t1 = time.perf_counter()
    nd = config.sgbm.num_disparities
    # the left pass may only be padded when the LR check can reject pixels whose match is out of view
    pad_left = nd if (config.border_padding == "both" and config.lr_check) else 0
    pad_right = nd if config.border_padding in ("right", "both") else 0
    disp_l = compute_disparity(left_rgb, right_rgb, config.sgbm, pad_left)
    t2 = time.perf_counter()

    reason = np.full(disp_l.shape, VALID, dtype=np.uint8)
    reason[~np.isfinite(disp_l)] = INVALID_NO_MATCH
    confidence = np.isfinite(disp_l).astype(np.float32)
    if config.lr_check:
        disp_r = compute_right_disparity(left_rgb, right_rgb, config.sgbm, pad_right)
        res = left_right_residual(disp_l, disp_r)
        bad = np.isfinite(disp_l) & ~(res <= config.lr_max_diff)
        reason[bad] = INVALID_LR
        # heuristic confidence: 1 at perfect agreement, falling linearly to 0.5 at the threshold
        confidence = np.where(reason == VALID, 1.0 - 0.5 * np.nan_to_num(res, nan=0.0) / config.lr_max_diff, 0.0).astype(np.float32)
    t3 = time.perf_counter()

    depth = disparity_to_depth_np(disp_l, fx, b)
    out_of_range = (reason == VALID) & ~((depth >= config.min_depth) & (depth <= config.max_depth))
    reason[out_of_range] = INVALID_RANGE
    valid = reason == VALID
    depth = np.where(valid, depth, 0.0).astype(np.float32)
    confidence = np.where(valid, confidence, 0.0).astype(np.float32)
    t4 = time.perf_counter()
    return StereoDepth(
        disparity=disp_l, depth=depth, valid=valid, confidence=confidence, invalid_reason=reason,
        P2=P2, fx=fx, baseline=b,
        timings_ms={"resize": (t1 - t0) * 1e3, "sgbm_left": (t2 - t1) * 1e3,
                    "lr_check": (t3 - t2) * 1e3, "to_depth_and_masks": (t4 - t3) * 1e3, "total": (t4 - t0) * 1e3},
    )


def validate_rectification(left_rgb: np.ndarray, right_rgb: np.ndarray, calib: KittiCalibration,
                           max_features: int = 3000, ratio: float = 0.75) -> dict[str, object]:
    """Check that a stereo pair is rectified as the calibration claims.

    Geometry: K2 == K3 and the camera offsets differ only along x (calibration checks).
    Image evidence from ORB matches (|dy| < 5 px):
      * vertical offset ~0: epipolar lines are image rows (median |v_L - v_R| < 0.5 px);
      * camera order: median disparity u_L - u_R > 0 and < 5 % of matches below -1 px. Distant points
        have disparity ~0 and scatter around it by keypoint quantisation, so "all disparities > 0" is
        not a valid criterion; swapped cameras flip the median and make most matches negative.
    """
    rep = calib.validate(left_rgb.shape[:2])
    geom = {c.name: c.passed for c in rep.checks if c.name in (
        "cameras 2 and 3 share intrinsics", "stereo offset purely horizontal", "stereo baseline 2->3")}
    orb = cv2.ORB_create(nfeatures=max_features)
    kl, dl = orb.detectAndCompute(_gray(left_rgb), None)
    kr, dr = orb.detectAndCompute(_gray(right_rgb), None)
    if dl is None or dr is None or len(kl) < 10 or len(kr) < 10:
        return {"geometry_checks": geom, "n_matches": 0, "pass": False, "reason": "too few features"}
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(dl, dr, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < ratio * n.distance]
    pl = np.array([kl[m.queryIdx].pt for m in good])
    pr = np.array([kr[m.trainIdx].pt for m in good])
    dy, dx = pl[:, 1] - pr[:, 1], pl[:, 0] - pr[:, 0]
    inl = np.abs(dy) < 5          # robust statistics on plausible matches; outliers are reported
    med = float(np.median(np.abs(dy[inl]))) if inl.any() else float("inf")
    dxi = dx[inl]
    out = {
        "geometry_checks": geom, "n_matches": int(len(good)), "n_inliers_dy_lt_5px": int(inl.sum()),
        "median_abs_dy_px": med, "p90_abs_dy_px": float(np.percentile(np.abs(dy[inl]), 90)) if inl.any() else None,
        "mean_dy_px": float(np.mean(dy[inl])) if inl.any() else None,
        "median_disparity_px": float(np.median(dxi)) if inl.any() else None,
        "fraction_disparity_below_minus1px": float((dxi < -1).mean()) if inl.any() else None,
        "fraction_near_zero_disparity": float((np.abs(dxi) <= 1).mean()) if inl.any() else None,
        "rule": "geometry checks pass, median |dy| < 0.5 px, median disparity > 0, < 5% of matches with disparity < -1 px",
    }
    out["pass"] = bool(all(geom.values()) and med < 0.5 and (out["median_disparity_px"] or 0) > 0
                       and (out["fraction_disparity_below_minus1px"] if out["fraction_disparity_below_minus1px"] is not None else 1) < 0.05)
    return out
