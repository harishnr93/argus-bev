"""Phase 7: controlled sensor degradations have the configured severity and are reproducible."""

import numpy as np
import pytest
import torch

from argus_bev.robustness.corruptions import (KINDS, SEVERITY, blur, darken, disparity_noise, drop_points,
                                              invalidate_blocks, plan_name, sample_plan, validate_plan)


def image(seed=0):
    return np.random.default_rng(seed).integers(20, 236, size=(96, 160, 3)).astype(np.uint8)


@pytest.mark.parametrize("sev", [1, 2, 3])
def test_darkness_scales_intensity(sev) -> None:
    img = image()
    s = SEVERITY["rgb_dark"][sev]
    out = darken(img, s)
    assert out.dtype == np.uint8
    assert abs(out.mean() / img.mean() - s) < 0.01
    assert np.abs(out.astype(float) - np.rint(img * s)).max() == 0


@pytest.mark.parametrize("sev", [1, 2, 3])
def test_blur_sigma(sev) -> None:
    """A single bright pixel spreads with the configured standard deviation."""
    sigma = SEVERITY["rgb_blur"][sev]
    img = np.zeros((81, 81, 3), np.float32)
    img[40, 40] = 1.0
    out = blur(img, sigma)[..., 0]
    xs = np.arange(81) - 40
    measured = np.sqrt((out.sum(0) * xs ** 2).sum() / out.sum())
    assert abs(measured - sigma) < 0.05 * sigma + 0.05
    assert blur(image(), sigma).std() < image().std()                    # less contrast


@pytest.mark.parametrize("sev", [1, 2, 3])
def test_disparity_noise_sigma_and_validity(sev) -> None:
    sigma = SEVERITY["depth_noise"][sev]
    rng = np.random.default_rng(0)
    fx, b = 360.0, 0.54
    z = torch.from_numpy(rng.uniform(5, 30, size=(120, 200))).float()
    valid = torch.ones_like(z, dtype=torch.bool)
    valid[:10] = False
    z2, ok = disparity_noise(z, valid, fx, b, sigma, np.random.default_rng(1))
    assert not ok[:10].any() and torch.equal(z2[:10], z[:10])           # invalid pixels untouched, stay invalid
    keep = ok & valid
    dd = fx * b / z2[keep].double() - fx * b / z[keep].double()
    assert abs(dd.std().item() - sigma) < 0.05 * sigma                   # disparity noise has the configured std
    assert ((z2[keep] >= 2) & (z2[keep] <= 80)).all()
    z3, ok3 = disparity_noise(z, valid, fx, b, sigma, np.random.default_rng(1))
    assert torch.equal(z2, z3) and torch.equal(ok, ok3)                  # reproducible


@pytest.mark.parametrize("sev", [1, 2, 3])
def test_invalid_blocks_fraction(sev) -> None:
    frac = SEVERITY["depth_invalid"][sev]
    valid = torch.rand(192, 624, generator=torch.Generator().manual_seed(0)) < 0.75
    out = invalidate_blocks(valid, frac, np.random.default_rng(3))
    removed = 1 - out.sum().item() / valid.sum().item()
    assert abs(removed - frac) < 0.01
    assert not (out & ~valid).any()                                      # never creates valid pixels
    gone = (valid & ~out).float()
    blocks = gone.view(24, 8, 78, 8).sum((1, 3))
    full = valid.float().view(24, 8, 78, 8).sum((1, 3))
    assert ((blocks == 0) | (blocks == full)).all()                       # whole 8 x 8 blocks


@pytest.mark.parametrize("sev", [1, 2, 3])
def test_lidar_dropout_fraction(sev) -> None:
    p = SEVERITY["lidar_dropout"][sev]
    pts = torch.randn(20000, 4)
    out = drop_points(pts, p, np.random.default_rng(0))
    assert abs(1 - len(out) / len(pts) - p) < 0.015
    assert torch.equal(out, drop_points(pts, p, np.random.default_rng(0)))


def test_plan_sampling_mixes_clean_and_degraded_reproducibly() -> None:
    cfg = {"p_clean": 0.4, "kinds": list(KINDS), "severities": [1, 2, 3], "modality_dropout": 0.2}
    plans = [sample_plan(np.random.default_rng([0, 0, i, 7]), cfg) for i in range(4000)]
    clean = np.mean([p["kind"] is None for p in plans])
    assert abs(clean - 0.4) < 0.03
    assert {p["kind"] for p in plans} == set(KINDS) | {None}
    assert {p["severity"] for p in plans if p["kind"]} == {1, 2, 3}
    assert abs(np.mean([p["drop"] is not None for p in plans]) - 0.2) < 0.03
    again = [sample_plan(np.random.default_rng([0, 0, i, 7]), cfg) for i in range(50)]
    assert again == plans[:50]
    other_epoch = [sample_plan(np.random.default_rng([0, 1, i, 7]), cfg) for i in range(50)]
    assert other_epoch != plans[:50]
    assert all(p["drop"] is None for p in (sample_plan(np.random.default_rng(i), dict(cfg, modality_dropout=0.0)) for i in range(200)))


def test_plan_validation_and_names() -> None:
    assert plan_name(validate_plan({"kind": "rgb_dark", "severity": 2})) == "rgb_dark_s2"
    assert plan_name(validate_plan({"drop": "camera"})) == "no_camera"
    assert plan_name(validate_plan({})) == "clean"
    with pytest.raises(ValueError):
        validate_plan({"kind": "fog", "severity": 1})
    with pytest.raises(ValueError):
        validate_plan({"kind": "rgb_dark", "severity": 4})
    with pytest.raises(ValueError):
        validate_plan({"drop": "lidar"})
