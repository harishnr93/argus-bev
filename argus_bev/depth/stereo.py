"""Classical stereo disparity (OpenCV semi-global matching) for rectified KITTI image pairs.

No learned weights: this is the geometry reference used to validate the stereo calibration
(``Z = fx * b / d``) against LiDAR, and the depth source until a learned model is approved.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class SGBMParams:
    num_disparities: int = 128   # multiple of 16; 128 px covers Z >= fx*b/128 ~ 3 m on KITTI
    block_size: int = 5
    uniqueness_ratio: int = 10
    speckle_window: int = 100
    speckle_range: int = 2
    disp12_max_diff: int = 1


def compute_disparity(left_rgb: np.ndarray, right_rgb: np.ndarray, params: SGBMParams = SGBMParams()) -> np.ndarray:
    """Left-image disparity in pixels (float32, NaN where invalid) for a rectified pair."""
    if left_rgb.shape != right_rgb.shape:
        raise ValueError(f"stereo images differ in shape: {left_rgb.shape} vs {right_rgb.shape}")
    if params.num_disparities % 16:
        raise ValueError("num_disparities must be a multiple of 16")
    bs = params.block_size
    sgbm = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=params.num_disparities, blockSize=bs,
        P1=8 * 3 * bs * bs, P2=32 * 3 * bs * bs, disp12MaxDiff=params.disp12_max_diff,
        uniquenessRatio=params.uniqueness_ratio, speckleWindowSize=params.speckle_window,
        speckleRange=params.speckle_range, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    gl = cv2.cvtColor(left_rgb, cv2.COLOR_RGB2GRAY)
    gr = cv2.cvtColor(right_rgb, cv2.COLOR_RGB2GRAY)
    disp = sgbm.compute(gl, gr).astype(np.float32) / 16.0   # OpenCV returns fixed-point x16
    disp[disp <= 0] = np.nan
    return disp
