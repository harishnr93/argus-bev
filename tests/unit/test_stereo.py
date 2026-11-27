import cv2
import numpy as np
import pytest

from argus_bev.calibration.kitti import KittiCalibration
from argus_bev.depth.stereo import (
    INVALID_LR, INVALID_NO_MATCH, INVALID_RANGE, VALID, SGBMParams, StereoConfig, compute_disparity,
    compute_right_disparity, disparity_to_depth_np, estimate_stereo_depth, left_right_residual, validate_rectification,
)
from tests.kitti_fixtures import CALIB_000000

CAL = KittiCalibration.from_text(CALIB_000000)
FX, B = 707.0493, 0.5357352420363782


def textured_pair(d: int, hw: tuple[int, int] = (120, 320), seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Rectified pair with constant disparity d: right(u) = left(u + d)."""
    rng = np.random.default_rng(seed)
    noise = rng.random((hw[0], hw[1] + d)).astype(np.float32)
    tex = cv2.GaussianBlur(noise, (0, 0), 1.2)
    tex = ((tex - tex.min()) / (tex.max() - tex.min()) * 255).astype(np.uint8)
    left = np.repeat(tex[:, :hw[1], None], 3, axis=2)
    right = np.repeat(tex[:, d:d + hw[1], None], 3, axis=2)
    return np.ascontiguousarray(left), np.ascontiguousarray(right)


SMALL = SGBMParams(num_disparities=32, block_size=5)


def test_disparity_to_depth_numerics() -> None:
    d = np.array([[70.0, 7.0, 0.0, -2.0, np.nan]], np.float32)
    z = disparity_to_depth_np(d, FX, B)
    assert z[0, :2] == pytest.approx([FX * B / 70.0, FX * B / 7.0], rel=1e-6)
    assert np.isnan(z[0, 2:]).all()
    with pytest.raises(ValueError):
        disparity_to_depth_np(d, 0.0, B)


def test_sgbm_recovers_constant_disparity() -> None:
    left, right = textured_pair(12)
    disp = compute_disparity(left, right, SMALL)
    interior = disp[10:-10, 60:-10]
    assert np.nanmedian(interior) == pytest.approx(12.0, abs=0.25)
    assert np.isfinite(interior).mean() > 0.9


def test_right_disparity_matches_left() -> None:
    left, right = textured_pair(12)
    dr = compute_right_disparity(left, right, SMALL)
    assert np.nanmedian(dr[10:-10, 20:-60]) == pytest.approx(12.0, abs=0.25)


def test_left_right_residual() -> None:
    dl = np.full((2, 10), 3.0, np.float32)
    dr = np.full((2, 10), 3.0, np.float32)
    dr[1, :] = 6.0                                     # inconsistent row
    dl[0, 0] = np.nan                                  # no left match
    res = left_right_residual(dl, dr)
    assert np.isnan(res[0, 0]) and np.isnan(res[0, 1:3]).all()   # u - d < 0 -> no partner
    assert (res[0, 3:] == 0).all() and (res[1, 3:] == 3).all()


def test_estimate_depth_end_to_end() -> None:
    left, right = textured_pair(12)
    out = estimate_stereo_depth(left, right, CAL, StereoConfig(sgbm=SMALL))
    assert out.fx == pytest.approx(FX) and out.baseline == pytest.approx(B)
    z = out.depth[10:-10, 60:-10][out.valid[10:-10, 60:-10]]
    assert np.median(z) == pytest.approx(FX * B / 12.0, rel=0.03)
    assert (out.depth[~out.valid] == 0).all() and (out.confidence[~out.valid] == 0).all()
    assert ((out.confidence >= 0) & (out.confidence <= 1)).all()
    assert set(np.unique(out.invalid_reason)) <= {VALID, INVALID_NO_MATCH, INVALID_LR, INVALID_RANGE}
    assert sum(out.fractions().values()) == pytest.approx(1.0)


def test_reduced_resolution_uses_scaled_focal_length() -> None:
    """Half-resolution matching halves fx and the disparity; the metric depth must not change."""
    left, right = textured_pair(24, hw=(160, 480))
    full = estimate_stereo_depth(left, right, CAL, StereoConfig(sgbm=SMALL))
    half = estimate_stereo_depth(left, right, CAL, StereoConfig(sgbm=SMALL, scale=0.5))
    assert half.hw == (80, 240) and half.fx == pytest.approx(FX / 2, rel=1e-3)
    zf = np.median(full.depth[20:-20, 80:-20][full.valid[20:-20, 80:-20]])
    zh = np.median(half.depth[10:-10, 40:-10][half.valid[10:-10, 40:-10]])
    assert zh == pytest.approx(zf, rel=0.03) and zf == pytest.approx(FX * B / 24, rel=0.03)


def test_range_clipping_marks_invalid() -> None:
    left, right = textured_pair(12)                     # Z ~ 31.6 m
    out = estimate_stereo_depth(left, right, CAL, StereoConfig(sgbm=SMALL, max_depth=20.0))
    assert out.valid.sum() == 0 and (out.invalid_reason == INVALID_RANGE).any()


def test_lr_check_flags_inconsistency() -> None:
    left, right = textured_pair(12)
    right = right.copy()
    right[:, 150:200] = np.random.default_rng(1).integers(0, 255, right[:, 150:200].shape, dtype=np.uint8)  # destroy matches
    on = estimate_stereo_depth(left, right, CAL, StereoConfig(sgbm=SMALL, lr_check=True, border_padding="none"))
    off = estimate_stereo_depth(left, right, CAL, StereoConfig(sgbm=SMALL, lr_check=False, border_padding="none"))
    assert (on.invalid_reason == INVALID_LR).sum() > 0
    assert on.valid.sum() < off.valid.sum()
    assert not (off.invalid_reason == INVALID_LR).any()


def test_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        compute_disparity(np.zeros((10, 20, 3), np.uint8), np.zeros((10, 21, 3), np.uint8))
    with pytest.raises(ValueError):
        compute_disparity(np.zeros((10, 20, 3), np.uint8), np.zeros((10, 20, 3), np.uint8), SGBMParams(num_disparities=20))


def test_rectification_validation_detects_vertical_shift() -> None:
    left, right = textured_pair(12, hw=(240, 480))
    good = validate_rectification(left, right, CAL)
    assert good["pass"] and good["median_abs_dy_px"] < 0.5 and good["median_disparity_px"] == pytest.approx(12, abs=1)
    shifted = np.roll(right, 3, axis=0)                 # break the rectification by 3 rows
    bad = validate_rectification(left, shifted, CAL)
    assert bad["median_abs_dy_px"] > 2.0 and not bad["pass"]


def test_rectification_validation_detects_swapped_cameras() -> None:
    left, right = textured_pair(12, hw=(240, 480))
    swapped = validate_rectification(right, left, CAL)
    assert swapped["median_abs_dy_px"] < 0.5                    # rows still aligned ...
    assert swapped["median_disparity_px"] < 0 and swapped["fraction_disparity_below_minus1px"] > 0.5
    assert not swapped["pass"]                                  # ... but the camera order is wrong


def test_border_padding_recovers_columns_and_rejects_out_of_view() -> None:
    """Without padding SGBM never searches the first num_disparities (32) columns. With padding +
    LR check, columns 12..31 (true match in view) are recovered with the right depth, while columns
    0..11 (true match left of the right image, d = 12) must stay invalid."""
    left, right = textured_pair(12)
    plain = estimate_stereo_depth(left, right, CAL, StereoConfig(sgbm=SMALL, border_padding="none"))
    padded = estimate_stereo_depth(left, right, CAL, StereoConfig(sgbm=SMALL, border_padding="both"))
    assert plain.valid[:, :32].sum() == 0
    rows = slice(10, -10)
    recovered = padded.valid[rows, 16:32]
    assert recovered.mean() > 0.8
    assert np.median(padded.depth[rows, 16:32][recovered]) == pytest.approx(FX * B / 12, rel=0.03)
    assert padded.valid[rows, :10].mean() < 0.05                  # out-of-view pixels rejected by the LR check
    assert padded.valid.sum() > plain.valid.sum()


def test_right_padding_fixes_lr_border_artifact() -> None:
    """Without right-pass padding the LR check rejects valid pixels near the right border because the
    mirrored right pass has no disparity there; "right" padding keeps them (left band unchanged)."""
    left, right = textured_pair(12)
    none = estimate_stereo_depth(left, right, CAL, StereoConfig(sgbm=SMALL, border_padding="none"))
    rpad = estimate_stereo_depth(left, right, CAL, StereoConfig(sgbm=SMALL, border_padding="right"))
    band = slice(320 - 32, 320 - 4)
    assert (none.invalid_reason[10:-10, band] == INVALID_LR).mean() > 0.5
    assert rpad.valid[10:-10, band].mean() > 0.8
    assert rpad.valid[:, :32].sum() == 0                          # left border untouched in "right" mode
    with pytest.raises(ValueError):
        StereoConfig(border_padding="left")
