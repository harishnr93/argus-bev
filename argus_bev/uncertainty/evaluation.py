"""Evaluate predicted localisation uncertainty on matched detections.

Matching (independent of the AP evaluator, which only says TP / FP): per frame, detections in
descending score order are matched one-to-one to the nearest unmatched ground-truth Car whose BEV
centre is within ``max_dist`` metres. Only matched pairs enter the uncertainty metrics, so the
residuals are truncated at ``max_dist`` in x / y (documented; 2 m >> the typical error).

Residuals use the same conventions as training: x, y, z in metres; log-size residuals for l, w, h;
wrapped yaw difference in [-pi, pi).

Metrics per component (natural units):
  * NLL: Gaussian (with 0.5 log 2 pi) or von Mises for yaw, averaged over matched detections.
  * Calibration via the probability integral transform (PIT): u = F(e) under the predicted
    distribution. A calibrated model has u ~ U(0, 1); the calibration curve plots the observed
    fraction of u <= p against p. Calibration error = mean |observed - p| over p = 0.01 .. 0.99.
  * Central-interval coverage at 68.27 % and 95.45 %.
  * ENCE (Levi et al. 2019): bins by predicted sigma (equal counts); mean |RMV - RMSE| / RMV.
  * Spearman rank correlation between |e| and sigma.
  * Post-hoc variance scale s^2 = mean(e^2 / sigma^2) (Gaussian MLE), for recalibration experiments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import special, stats

GAUSS_COMPONENTS = ("x", "y", "z", "l", "w", "h")
PS = np.linspace(0.01, 0.99, 99)


def match_by_center(det_boxes: np.ndarray, det_scores: np.ndarray, gt_boxes: np.ndarray,
                    max_dist: float = 2.0) -> list[tuple[int, int]]:
    """Greedy one-to-one matching by BEV centre distance (detections in descending score order)."""
    if len(det_boxes) == 0 or len(gt_boxes) == 0:
        return []
    d = np.linalg.norm(det_boxes[:, None, :2] - gt_boxes[None, :, :2], axis=-1)
    used = np.zeros(len(gt_boxes), dtype=bool)
    pairs = []
    for i in np.argsort(-det_scores, kind="stable"):
        cand = np.where(~used & (d[i] <= max_dist))[0]
        if cand.size:
            g = cand[np.argmin(d[i, cand])]
            used[g] = True
            pairs.append((int(i), int(g)))
    return pairs


def wrap(a: np.ndarray) -> np.ndarray:
    return np.remainder(a + np.pi, 2 * np.pi) - np.pi


def box_residuals(det: np.ndarray, gt: np.ndarray) -> dict[str, np.ndarray]:
    """(N, 7) matched detection and GT boxes -> residual per component (prediction - truth)."""
    return {"x": det[:, 0] - gt[:, 0], "y": det[:, 1] - gt[:, 1], "z": det[:, 2] - gt[:, 2],
            "l": np.log(det[:, 3] / gt[:, 3]), "w": np.log(det[:, 4] / gt[:, 4]), "h": np.log(det[:, 5] / gt[:, 5]),
            "yaw": wrap(det[:, 6] - gt[:, 6])}


def kappa_from_circular_std(sd: np.ndarray) -> np.ndarray:
    """Invert sd = sqrt(-2 ln(I1(k)/I0(k))) numerically (vectorised bisection on log kappa)."""
    target = np.exp(-0.5 * np.asarray(sd, dtype=np.float64) ** 2)          # mean resultant length R
    lo, hi = np.full_like(target, -8.0), np.full_like(target, 14.0)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        k = np.exp(mid)
        R = special.i1e(k) / special.i0e(k)
        lo, hi = np.where(R < target, mid, lo), np.where(R < target, hi, mid)
    return np.exp(0.5 * (lo + hi))


def nll(component: str, e: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    if component == "yaw":
        k = kappa_from_circular_std(sigma)
        return -k * np.cos(e) + math.log(2 * math.pi) + np.log(special.i0e(k)) + k
    return 0.5 * (e ** 2 / sigma ** 2 + 2 * np.log(sigma) + math.log(2 * math.pi))


def pit(component: str, e: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """F(e) under the predicted distribution (residual = prediction - truth, so use F(-e) for truth; the
    distributions are symmetric, the sign convention does not change calibration)."""
    if component == "yaw":
        return stats.vonmises.cdf(e, kappa_from_circular_std(sigma), loc=0.0)
    return stats.norm.cdf(e / sigma)


def central_coverage(component: str, e: np.ndarray, sigma: np.ndarray, p: float) -> float:
    u = pit(component, e, sigma)
    return float(np.mean(np.abs(u - 0.5) <= p / 2))


def calibration_curve(component: str, e: np.ndarray, sigma: np.ndarray, ps: np.ndarray = PS) -> np.ndarray:
    u = np.sort(pit(component, e, sigma))
    return np.searchsorted(u, ps, side="right") / max(len(u), 1)


def ence(e: np.ndarray, sigma: np.ndarray, n_bins: int = 10) -> tuple[float, np.ndarray, np.ndarray]:
    """ENCE and per-bin (RMV, RMSE) with equal-count bins of predicted sigma."""
    order = np.argsort(sigma)
    bins = np.array_split(order, n_bins)
    rmv = np.array([np.sqrt(np.mean(sigma[b] ** 2)) for b in bins if len(b)])
    rmse = np.array([np.sqrt(np.mean(e[b] ** 2)) for b in bins if len(b)])
    return float(np.mean(np.abs(rmv - rmse) / rmv)), rmv, rmse


def variance_scale(e: np.ndarray, sigma: np.ndarray) -> float:
    """Gaussian MLE of s in sigma' = s * sigma."""
    return float(np.sqrt(np.mean(e ** 2 / sigma ** 2)))


@dataclass
class ComponentReport:
    n: int
    mae: float
    rmse: float
    mean_sigma: float
    median_sigma: float
    nll: float
    calibration_error: float
    coverage_68: float
    coverage_95: float
    ence: float
    spearman: float
    spearman_p: float

    def as_dict(self) -> dict[str, float]:
        return dict(self.__dict__)


def component_report(component: str, e: np.ndarray, sigma: np.ndarray) -> ComponentReport:
    curve = calibration_curve(component, e, sigma)
    en, _, _ = ence(e, sigma) if len(e) >= 20 else (float("nan"), None, None)
    rho, p = stats.spearmanr(np.abs(e), sigma) if len(e) > 2 and np.ptp(sigma) > 0 else (float("nan"), float("nan"))
    return ComponentReport(
        n=int(len(e)), mae=float(np.mean(np.abs(e))), rmse=float(np.sqrt(np.mean(e ** 2))),
        mean_sigma=float(np.mean(sigma)), median_sigma=float(np.median(sigma)), nll=float(np.mean(nll(component, e, sigma))),
        calibration_error=float(np.mean(np.abs(curve - PS))), coverage_68=central_coverage(component, e, sigma, 0.6827),
        coverage_95=central_coverage(component, e, sigma, 0.9545), ence=en, spearman=float(rho), spearman_p=float(p))


def constant_sigma(component: str, e_fit: np.ndarray) -> float:
    """Homoscedastic baseline fitted on held-out residuals: RMS for Gaussians; circular std for yaw."""
    if component == "yaw":
        R = np.abs(np.mean(np.exp(1j * e_fit)))
        return float(np.sqrt(-2 * np.log(max(R, 1e-12))))
    return float(np.sqrt(np.mean(e_fit ** 2)))
