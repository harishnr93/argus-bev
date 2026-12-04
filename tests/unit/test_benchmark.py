"""Phase 10: corruption registry, physical correctness of the corruptions, determinism, untouched annotations."""

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from argus_bev.robustness import benchmark as B

REPO = Path(__file__).resolve().parents[2]
KITTI = REPO / "data/kitti_native/object"
P7_CK = REPO / "checkpoints/p7_reliability_dropout/latest.pt"


# ------------------------------------------------------------------ registry and conditions
def test_registry_conditions_round_trip_and_validation() -> None:
    for name, c in B.REGISTRY.items():
        assert c.levels and c.needs and c.group in ("sensor", "failure", "assumed_calibration", "physical_motion")
        for s in c.levels:
            cond = B.condition_name(c, s)
            c2, s2 = B.parse_condition(cond)
            assert (c2.name, s2) == (name, s)
    assert B.parse_condition("clean") == (None, 0)
    with pytest.raises(ValueError):
        B.parse_condition("rgb_blur:4")
    with pytest.raises(ValueError):
        B.parse_condition("fog:1")
    # graded sensor corruptions: severity increases the physical harm monotonically
    for name in ("rgb_blur", "rgb_noise", "rgb_occlusion", "depth_invalid", "depth_noise", "lidar_dropout", "lidar_jitter",
                 "lidar_fov", "thermal_noise", "thermal_missing", "calib_rot", "calib_trans", "motion_lidar_rot"):
        v = [B.REGISTRY[name].levels[s] for s in (1, 2, 3)]
        assert v[0] < v[1] < v[2], name
    for name in ("rgb_dark", "depth_sparse", "lidar_range", "thermal_contrast"):      # smaller value = worse
        v = [B.REGISTRY[name].levels[s] for s in (1, 2, 3)]
        assert v[0] > v[1] > v[2], name


def test_applicability_and_seen_in_training() -> None:
    assert not B.applies_to("rgb_blur:2", ["lidar"]) and not B.applies_to("calib_rot:1", ["lidar"])
    assert B.applies_to("motion_lidar_rot:1", ["lidar"]) and B.applies_to("calib_rot:1", ["lidar", "rgb", "depth"])
    assert B.applies_to("clean", ["lidar"]) and not B.applies_to("thermal_noise:1", ["lidar", "rgb", "depth"])
    mix = {"enabled": True, "kinds": ["rgb_dark", "lidar_dropout"], "modality_dropout": 0.0, "drop_kinds": ["rgb", "depth", "camera"]}
    assert B.seen_in_training("rgb_dark:2", mix) and not B.seen_in_training("rgb_noise:2", mix)
    assert not B.seen_in_training("camera_drop", mix)
    assert B.seen_in_training("camera_drop", {**mix, "modality_dropout": 0.2})
    assert not B.seen_in_training("clean", mix) and not B.seen_in_training("rgb_dark:1", None)


def test_rng_depends_on_frame_id_not_list_position() -> None:
    a = B.rng_for(1, "000123", "lidar_dropout").random(5)
    assert np.array_equal(a, B.rng_for(1, "000123", "lidar_dropout").random(5))
    assert not np.array_equal(a, B.rng_for(1, "000124", "lidar_dropout").random(5))
    assert not np.array_equal(a, B.rng_for(2, "000123", "lidar_dropout").random(5))
    assert not np.array_equal(a, B.rng_for(1, "000123", "lidar_jitter").random(5))


# ------------------------------------------------------------------ LiDAR
def cloud(n=20000, seed=0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    r = rng.uniform(2, 45, n)
    az = np.radians(rng.uniform(-40, 40, n))
    return torch.tensor(np.c_[r * np.cos(az), r * np.sin(az), rng.uniform(-2, 1, n), rng.uniform(0, 1, n)], dtype=torch.float32)


def test_range_sparsification_follows_two_way_beer_lambert() -> None:
    p = cloud(200000)
    out = B.lidar_keep_range(p, 100.0, np.random.default_rng(12345))   # independent of the cloud's generator
    r_in, r_out = np.linalg.norm(p[:, :3].numpy(), axis=1), np.linalg.norm(out[:, :3].numpy(), axis=1)
    for lo, hi in ((5, 10), (20, 25), (35, 40)):
        frac = ((r_out >= lo) & (r_out < hi)).sum() / ((r_in >= lo) & (r_in < hi)).sum()
        expect = np.mean(np.exp(-2 * 3.912 / 100.0 * r_in[(r_in >= lo) & (r_in < hi)]))
        assert frac == pytest.approx(expect, abs=0.01)


def test_fov_sector_removed_exactly_and_inside_fov() -> None:
    p = cloud()
    out, c = B.lidar_remove_sector(p, 30.0, np.random.default_rng(3))
    assert -25.0 <= c <= 25.0
    az = np.degrees(np.arctan2(out[:, 1].numpy(), out[:, 0].numpy()))
    assert not ((az > c - 15) & (az < c + 15)).any()
    az_in = np.degrees(np.arctan2(p[:, 1].numpy(), p[:, 0].numpy()))
    assert len(out) == int(((az_in < c - 15) | (az_in > c + 15)).sum())


def test_rigid_perturbations_have_the_requested_magnitude() -> None:
    rng = np.random.default_rng(0)
    for deg, m in ((0.5, 0.0), (2.0, 0.0), (0.0, 0.1), (10.0, 1.0)):
        T = B.random_rigid(rng, deg, m)
        assert B.rotation_angle_deg(T[:3, :3]) == pytest.approx(deg, abs=1e-6)
        assert np.linalg.norm(T[:3, 3]) == pytest.approx(m, abs=1e-9)
        assert np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-12)
    p = cloud(100)
    T = B.random_rigid(rng, 1.0, 0.1)
    back = B.lidar_move(B.lidar_move(p, T), np.linalg.inv(T))
    assert torch.allclose(back, p, atol=1e-5)
    assert torch.equal(B.lidar_move(p, T)[:, 3], p[:, 3])                        # reflectance untouched


# ------------------------------------------------------------------ camera
def test_camera_rotation_rerenders_geometry_exactly() -> None:
    """A fronto-parallel plane at Z = 20 m seen by a camera rotated by R: every re-rendered pixel's depth must equal
    the new-camera depth of the same 3D point."""
    H, W = 96, 160
    K = np.array([[100.0, 0, W / 2], [0, 100.0, H / 2], [0, 0, 1]])
    img = (np.random.default_rng(0).random((H, W, 3)) * 255).astype(np.uint8)
    depth = torch.full((H, W), 20.0)
    valid = torch.ones(H, W, dtype=torch.bool)
    R = B.axis_angle([0.2, 1.0, 0.1], 2.0)
    _, d2, v2 = B.rotate_camera(img, depth, valid, K, R)
    assert 0.8 < v2.float().mean() < 1.0                                       # borders lost, most pixels kept
    vv, uu = np.nonzero(v2.numpy())
    rays_new = np.c_[uu, vv, np.ones_like(uu)] @ np.linalg.inv(K).T             # X_new = Z_new * ray_new
    X_old = (d2.numpy()[vv, uu][:, None] * rays_new) @ R                         # R^T X_new
    assert np.allclose(X_old[:, 2], 20.0, atol=0.05)                             # the point lies on the old plane


def test_occlusion_noise_and_sparsify() -> None:
    img = np.full((192, 624, 3), 128, np.uint8)
    out, cov = B.occlude(img, 0.25, np.random.default_rng(0))
    assert 0.25 <= cov < 0.6 and (out == 0).all(-1).mean() == pytest.approx(cov)
    noisy = B.add_image_noise(img, 10.0, np.random.default_rng(0))
    assert noisy.astype(float).std() == pytest.approx(10.0, rel=0.05)
    v = torch.ones(400, 400, dtype=torch.bool)
    assert B.sparsify(v, 1 / 16, np.random.default_rng(0)).float().mean() == pytest.approx(1 / 16, rel=0.05)


# ------------------------------------------------------------------ thermal
def test_thermal_noise_and_contrast() -> None:
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(120, 14, (480, 640)), 0, 255).astype(np.uint8)
    n = B.thermal_add_noise(img, 8.0, np.random.default_rng(1))
    assert (n.astype(float) - img).std() == pytest.approx(8.0, rel=0.05) and n.dtype == np.uint8
    c = B.thermal_reduce_contrast(img, 0.1)
    assert c.std() == pytest.approx(0.1 * img.std(), rel=0.1)
    assert len(np.unique(c)) < 0.2 * len(np.unique(img))                         # quantisation: few grey levels left


# ------------------------------------------------------------------ real data: annotations are never corrupted
@pytest.mark.skipif(not (KITTI.is_dir() and P7_CK.is_file()), reason="needs KITTI native data and the Phase 7 checkpoint")
def test_conditions_never_touch_targets_and_are_order_independent() -> None:
    from argus_bev.datasets.benchmark import build_benchmark_dataset
    from argus_bev.training.train_detector import frame_ids
    cfg = torch.load(P7_CK, map_location="cpu", weights_only=False)["config"]
    ids = frame_ids(KITTI, cfg, "val", None)[:3]
    ref = build_benchmark_dataset(KITTI, ids, cfg, "clean", 0)[1]
    for cond in ("rgb_occlusion:3", "depth_sparse:2", "lidar_fov:3", "calib_wrong:1", "motion_cam_rot:3", "motion_lidar_rot:3"):
        s = build_benchmark_dataset(KITTI, ids, cfg, cond, 0)[1]
        for k in ("heatmap", "reg", "mask", "index", "gt_boxes", "gt_labels"):
            assert torch.equal(s[k], ref[k]), (cond, k)
    a = build_benchmark_dataset(KITTI, ids, cfg, "lidar_dropout:2", 0)[1]
    b = build_benchmark_dataset(KITTI, list(reversed(ids)), cfg, "lidar_dropout:2", 0)[1]    # same frame, other position
    assert a["frame_id"] == b["frame_id"] and torch.equal(a["voxels"], b["voxels"])
    w = build_benchmark_dataset(KITTI, ids, cfg, "calib_wrong:1", 0)[1]
    assert 0.3 <= w["corruption_info"]["assumed_error"]["deg"] <= 1.1
