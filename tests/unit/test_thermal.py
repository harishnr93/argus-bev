"""Phase 8 thermal path: normalisation / bit depth, calibration I/O and projection, thermal-to-BEV
geometry, presence / dropout handling, inference without RGB and without thermal."""

from pathlib import Path

import numpy as np
import pytest
import torch

from argus_bev.calibration.thermal import (MISS_CONTRAST, THERMAL_HW, ThermalCalibration, WarmTarget,
                                           box_heat_contrast, params_to_calibration, project_box, warm_body_contrasts)
from argus_bev.datasets.kitti_lidar import collate
from argus_bev.losses.detection import detection_loss
from argus_bev.models.encoders.thermal import ThermalEncoder, normalize_thermal
from argus_bev.models.fusion_detector import FusionDetector
from argus_bev.models.heads.center_head import build_targets
from argus_bev.models.lidar.pillar_encoder import pillarize
from argus_bev.utils.config import load_config

REPO = Path(__file__).resolve().parents[2]
SMALL = ["detection.point_range=[0.0,-10.24,-3.0,20.48,10.24,1.0]", "detection.pillar_size=0.32", "detection.max_points_per_pillar=8",
         "model.pillar_channels=8", "model.backbone.layers=[1,1,1]", "model.backbone.channels=[8,16,16]",
         "model.backbone.up_channels=[8,8,8]", "model.head_channels=8", "fusion.embed_channels=8", "fusion.out_channels=16"]
# LiDAR (x fwd, y left, z up) -> optical (x right, y down, z fwd), camera at the LiDAR origin
T_AXES = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
K600 = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])


# ---------------------------------------------------------------- normalisation / bit depth
def test_normalize_preserves_16bit_resolution() -> None:
    img = (np.arange(480 * 640, dtype=np.int64) % 4000 + 20000).astype(np.uint16).reshape(480, 640)
    out, st = normalize_thermal(img, 0, 100)
    assert out.dtype == np.float32 and st["bit_depth"] == 16 and not st["flat"]
    assert len(np.unique(out)) == 4000                         # adjacent 16-bit levels stay distinct (no 8-bit quantisation)
    assert out.min() == 0.0 and out.max() == 1.0
    assert np.allclose(out, (img.astype(np.float64) - 20000) / 3999, atol=1e-6)


def test_normalize_uint8_float_and_flat() -> None:
    img = np.tile(np.arange(256, dtype=np.uint8), (480, 3))[:, :640]
    out, st = normalize_thermal(img, 0, 100)
    assert st["bit_depth"] == 8 and np.allclose(out, img / 255.0, atol=1e-6)
    out_f, st_f = normalize_thermal(img.astype(np.float32), 0, 100)
    assert st_f["bit_depth"] == 32 and np.allclose(out_f, out)
    flat, st0 = normalize_thermal(np.full((480, 640), 77, np.uint8))
    assert st0["flat"] and not flat.any()                       # dead / saturated frame: reported, nothing invented
    with pytest.raises(ValueError):
        normalize_thermal(np.zeros((480, 640, 3), np.uint8))   # colour (e.g. palette) images are rejected
    with pytest.raises(TypeError):
        normalize_thermal(np.zeros((480, 640), np.int32))


def test_thermal_encoder_shape() -> None:
    enc = ThermalEncoder()
    assert enc(torch.rand(2, 1, 480, 640)).shape == (2, 32, 60, 80)


# ---------------------------------------------------------------- calibration
def test_calibration_roundtrip_and_projection(tmp_path: Path) -> None:
    cal = ThermalCalibration(K=K600.tolist(), T_fir_from_lidar=T_AXES.tolist(), params={"f_px": 600.0})
    cal.save(tmp_path / "c.json")
    back = ThermalCalibration.load(tmp_path / "c.json")
    assert back.source == "estimated" and back.image_hw == THERMAL_HW
    assert np.array_equal(back.K_np, K600) and np.array_equal(back.T_np, T_AXES)
    pts = np.array([[10.0, 0.0, 0.0], [10.0, 1.0, -0.5], [-5.0, 0.0, 0.0], [10.0, 20.0, 0.0]])
    uv, z, ok = back.project(pts)
    assert np.allclose(uv[0], [320, 240]) and z[0] == 10.0                     # optical axis -> principal point
    assert np.allclose(uv[1], [320 - 60, 240 + 30])                             # left / down in LiDAR -> left / lower in image
    assert ok.tolist() == [True, True, False, False]                            # behind camera / outside the image


def test_params_to_calibration_rotation_correction() -> None:
    K, T = params_to_calibration(np.array([600.0, 320, 240, 0, 0, 0]), T_AXES)
    assert np.allclose(K, K600) and np.allclose(T, T_AXES)
    _, Ty = params_to_calibration(np.array([600.0, 320, 240, 0, np.deg2rad(5), 0]), T_AXES)
    assert np.allclose(Ty[:3, :3] @ Ty[:3, :3].T, np.eye(3)) and np.allclose(Ty[:3, 3], 0)
    uv_yaw = project_box(K, Ty, np.array([[10.0, 0, 0]] * 8))
    assert uv_yaw is not None and abs(uv_yaw[0] - (320 + 600 * np.tan(np.deg2rad(5)))) < 1e-6   # yaw moves the axis by f*tan


def test_warm_body_contrast_and_miss() -> None:
    img = np.zeros((480, 640), np.float32)
    img[200:280, 300:340] = 100.0                                 # warm "person" around the optical axis
    hot = box_heat_contrast(img, np.array([300.0, 200, 339, 279]))
    cold = box_heat_contrast(img, np.array([400.0, 200, 439, 279]))
    assert hot > 1.0 and cold < 0.1
    # a 0.5 x 0.5 x 1.3 m box at 10 m ahead -> ~30 x 78 px around (320, 240)
    c = np.array([[x, y, z] for x in (9.75, 10.25) for y in (-0.25, 0.25) for z in (-0.65, 0.65)])
    good = warm_body_contrasts(K600, T_AXES, [WarmTarget("a", img, c)])[0]
    _, T_off = params_to_calibration(np.array([600.0, 320, 240, 0, np.deg2rad(10), 0]), T_AXES)
    bad = warm_body_contrasts(K600, T_off, [WarmTarget("a", img, c)])[0]
    gone = warm_body_contrasts(K600, T_AXES, [WarmTarget("a", img, c + [0, 50, 0])])[0]
    assert good > 1.0 and bad < good and gone == MISS_CONTRAST


# ---------------------------------------------------------------- model: thermal BEV
def sample(cfg, pts: torch.Tensor, thermal: torch.Tensor | None = None, present: float = 1.0,
           presence_len: int = 4) -> dict:
    m = FusionDetector(cfg)
    pil = pillarize(pts, m.pillar_grid, 8, 4000)
    t = build_targets(torch.tensor([[10.0, 0.0, -0.8, 4.0, 1.7, 1.5, 0.0]]), torch.tensor([0]), m.head_grid, 1)
    th = torch.zeros(1, *THERMAL_HW) if thermal is None else thermal
    pres = [1.0, 0.0, 0.0, present][:presence_len]
    return {"frame_id": "x", "voxels": pil.voxels, "num_points": pil.num_points, "coords": pil.coords, "pillar_stats": pil.stats,
            "gt_boxes": torch.zeros(1, 7), "gt_labels": torch.zeros(1, dtype=torch.long), "aug_matrix": torch.eye(3, dtype=torch.float64),
            "heatmap": t.heatmap, "index": t.index, "mask": t.mask, "reg": t.reg,
            "thermal": th, "thermal_K": torch.tensor(K600), "T_thermal_from_lidar": torch.tensor(T_AXES),
            "presence": torch.tensor(pres)}


def random_points(n: int = 600) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    return torch.cat([torch.rand(n, 2, generator=g) * torch.tensor([18.0, 18.0]) + torch.tensor([1.0, -9.0]),
                      torch.rand(n, 1, generator=g) * 2 - 2, torch.rand(n, 1, generator=g)], 1)


def stf_cfg(name: str):
    return load_config(REPO / f"configs/stf/{name}.yaml", overrides=SMALL)


def test_thermal_bev_projection_matches_calibration() -> None:
    cfg = stf_cfg("lidar_thermal_concat")
    torch.manual_seed(0)
    model = FusionDetector(cfg).eval()
    pts = torch.tensor([[10.05, 0.05, -0.5, 0.3], [15.05, 3.05, -0.5, 0.3]])   # -> pixels (317, 270) and (198, 260)
    uv, _, ok = ThermalCalibration(K=K600.tolist(), T_fir_from_lidar=T_AXES.tolist()).project(pts[:, :3].double().numpy())
    assert ok.all()
    img = torch.zeros(1, *THERMAL_HW)
    u0, v0 = np.round(uv[0]).astype(int)
    img[0, v0 - 12:v0 + 13, u0 - 12:u0 + 13] = 1.0                            # hot patch only around point 0's pixel
    with torch.no_grad():
        out = model.thermal_bev(collate([sample(cfg, pts, img)]))
    ix, iy, valid = model.head_grid.points_to_indices(pts[:, :3])
    assert valid.all()
    assert out["count"].sum() == 2 and out["count"][0, 0, iy[0], ix[0]] == 1 and out["count"][0, 0, iy[1], ix[1]] == 1
    assert out["mask"].sum() == 2
    intensity = out["cues"][0, 0]
    assert intensity[iy[0], ix[0]] == pytest.approx(1.0, abs=1e-5)            # sampled where the calibration says
    assert intensity[iy[1], ix[1]] == pytest.approx(0.0, abs=1e-5)


def test_thermal_projection_undoes_augmentation() -> None:
    """The dataset passes T @ M4^-1 for augmented points p' = M p, so p' samples the same pixel as p."""
    a = np.deg2rad(20.0)
    M = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ np.diag([1.0, -1.0, 1.0]) * 1.05
    M4 = np.eye(4); M4[:3, :3] = M
    p = np.array([[12.0, 2.0, -0.7], [8.0, -3.0, 0.4]])
    cal = ThermalCalibration(K=K600.tolist(), T_fir_from_lidar=T_AXES.tolist())
    aug = ThermalCalibration(K=K600.tolist(), T_fir_from_lidar=(T_AXES @ np.linalg.inv(M4)).tolist())
    assert np.allclose(cal.project(p)[0], aug.project(p @ M.T)[0])


@pytest.mark.parametrize("name", ["lidar_only", "lidar_thermal_concat", "lidar_thermal_attention", "lidar_thermal_reliability"])
def test_stf_variants_forward_backward_without_rgb(name: str) -> None:
    """STF variants run on LiDAR + thermal only: no RGB / stereo key exists in the batch."""
    cfg = stf_cfg(name)
    torch.manual_seed(0)
    model = FusionDetector(cfg)
    th = torch.rand(1, *THERMAL_HW, generator=torch.Generator().manual_seed(2))
    batch = collate([sample(cfg, random_points(), th), sample(cfg, random_points(), th, present=0.0)])
    assert not {"rgb_feat", "image", "depth"} & set(batch)
    out = model(batch, return_bev=True)
    assert out["heatmap"].shape == (2, 1, 32, 32) and torch.isfinite(out["heatmap"]).all()
    if "thermal" in model.modalities:
        masks = out["bev"]["masks"]["thermal"]
        assert masks[0].sum() > 0 and masks[1].sum() == 0                     # absent thermal -> empty mask
    L = detection_loss(out, batch)
    L["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize("name", ["lidar_thermal_concat", "lidar_thermal_attention", "lidar_thermal_reliability"])
def test_inference_without_thermal_ignores_image(name: str) -> None:
    cfg = stf_cfg(name)
    torch.manual_seed(0)
    model = FusionDetector(cfg).eval()
    imgs = [torch.zeros(1, *THERMAL_HW), torch.rand(1, *THERMAL_HW, generator=torch.Generator().manual_seed(3)) * 50]
    with torch.no_grad():
        ys = [model(collate([sample(cfg, random_points(), im, present=0.0)]))["heatmap"] for im in imgs]
        y3 = model(collate([sample(cfg, random_points(), imgs[1], presence_len=3)]))["heatmap"]   # KITTI-style presence
        y_on = model(collate([sample(cfg, random_points(), imgs[1], present=1.0)]))["heatmap"]
    assert torch.isfinite(ys[0]).all() and torch.allclose(ys[0], ys[1], atol=1e-5)
    assert torch.allclose(ys[0], y3, atol=1e-5)                                  # 3-entry presence == thermal absent
    assert not torch.allclose(ys[0], y_on, atol=1e-5)                            # and present thermal does change the output


def test_reliability_gives_thermal_zero_weight_when_absent() -> None:
    cfg = stf_cfg("lidar_thermal_reliability")
    torch.manual_seed(0)
    model = FusionDetector(cfg).eval()
    for net in model.fusion.reliability.nets.values():
        torch.nn.init.normal_(net[-1].weight, std=1.0)
    model.fusion.store_attention = True
    th = torch.rand(1, *THERMAL_HW, generator=torch.Generator().manual_seed(4))
    for present in (1.0, 0.0):
        with torch.no_grad():
            model(collate([sample(cfg, random_points(), th, present=present)]))
        last = model.fusion.last
        w = last["weights"]
        k = last["modalities"].index("thermal")
        valid = torch.cat([last["valid"][m] for m in last["modalities"]], 1)
        assert torch.allclose(w.sum(1)[valid.any(1)], torch.ones(int(valid.any(1).sum())), atol=1e-6)
        if present == 0.0:
            assert w[:, k].abs().max() == 0
        else:
            assert w[:, k].max() > 0


# ---------------------------------------------------------------- dataset (dropout; real data if available)
def test_thermal_dropout_deterministic_and_rate() -> None:
    from argus_bev.datasets.stf_fusion import StfFusionDetection
    ds = StfFusionDetection.__new__(StfFusionDetection)
    ds.seed, ds.epoch, ds.thermal_dropout = 0, 0, 0.2
    a = [ds.thermal_dropped(i) for i in range(2000)]
    assert a == [ds.thermal_dropped(i) for i in range(2000)]                   # same (seed, epoch, index) -> same draw
    assert 0.17 < np.mean(a) < 0.23
    ds.epoch = 1
    assert a != [ds.thermal_dropped(i) for i in range(2000)]                   # re-drawn each epoch
    ds.thermal_dropout = 0.0
    assert not any(ds.thermal_dropped(i) for i in range(100))


STF_ROOT = REPO / "data/seeingthroughfog_native"
CALIB_JSON = REPO / "configs/stf/thermal_calibration_estimated.json"


@pytest.mark.skipif(not (STF_ROOT / "fir_axis").is_dir() or not CALIB_JSON.is_file(), reason="STF data not available")
def test_stf_fusion_dataset_real_sample() -> None:
    from argus_bev.datasets.stf import read_stf_split
    from argus_bev.datasets.stf_fusion import StfFusionDetection
    cfg = load_config(REPO / "configs/stf/lidar_thermal_concat.yaml")
    ids = [i for i in read_stf_split(STF_ROOT / "splits/val_clear_day.txt")
           if (STF_ROOT / "fir_axis" / f"{i}.tiff").is_file()][:2]
    s = StfFusionDetection(STF_ROOT, ids, cfg, train=False)[0]
    assert s["thermal"].shape == (1, *THERMAL_HW) and s["thermal"].dtype == torch.float32
    assert 0.0 <= float(s["thermal"].min()) and float(s["thermal"].max()) <= 1.0
    assert s["presence"].tolist() == [1.0, 0.0, 0.0, 1.0]
    assert torch.allclose(s["T_thermal_from_lidar"], torch.tensor(ThermalCalibration.load(CALIB_JSON).T_fir_from_lidar, dtype=torch.float64))
    cfg["fusion"]["drop_thermal"] = True
    d = StfFusionDetection(STF_ROOT, ids, cfg, train=False)[0]
    assert d["presence"].tolist() == [1.0, 0.0, 0.0, 0.0] and not d["thermal"].any()   # absent: zeros, never filled
    cfg["fusion"]["modalities"] = ["lidar", "rgb", "thermal"]
    with pytest.raises(NotImplementedError):
        StfFusionDetection(STF_ROOT, ids, cfg, train=False)
