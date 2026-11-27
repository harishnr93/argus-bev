import json
from pathlib import Path

import numpy as np
import pytest
import torch

from argus_bev.datasets.kitti import KittiFrame
from argus_bev.depth.stereo import SGBMParams, StereoConfig
from argus_bev.features.cache import CacheError, FeatureCache, spec_hash
from argus_bev.features.pipeline import FeatureExtractor, cached_valid
from argus_bev.models.encoders.rgb import ResNet18Encoder
from tests.kitti_fixtures import write_frame

SPEC = {"image_hw": [192, 624], "x": 1}


def arrays(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {"rgb_layer2": rng.random((4, 3, 5)).astype(np.float16), "invalid_reason": rng.integers(0, 4, (6, 8)).astype(np.uint8)}


def test_roundtrip_and_manifest(tmp_path: Path) -> None:
    c = FeatureCache(tmp_path / "c", SPEC)
    a = arrays()
    c.save("000001", a, {"split": "val"})
    c.write_manifest()
    re = FeatureCache(tmp_path / "c", SPEC)                     # reopen from manifest
    b = re.load("000001")
    assert all(np.array_equal(a[k], b[k]) and a[k].dtype == b[k].dtype for k in a)
    assert re.manifest["frames"]["000001"]["split"] == "val"
    assert not list((tmp_path / "c").glob("*.tmp*"))           # atomic writes leave no temp files
    assert re.disk_usage()["files"] == 1


def test_stale_spec_is_refused_unless_overwrite(tmp_path: Path) -> None:
    c = FeatureCache(tmp_path / "c", SPEC)
    c.save("000001", arrays())
    c.write_manifest()
    other = {**SPEC, "image_hw": [384, 1248]}
    assert spec_hash(other) != spec_hash(SPEC)
    with pytest.raises(CacheError, match="spec"):
        FeatureCache(tmp_path / "c", other)
    fresh = FeatureCache(tmp_path / "c", other, overwrite=True)
    assert not fresh.has("000001") and not (tmp_path / "c" / "000001.npz").exists()


def test_layout_mismatch_detected(tmp_path: Path) -> None:
    c = FeatureCache(tmp_path / "c", SPEC)
    c.save("000001", arrays())
    bad = arrays()
    bad["rgb_layer2"] = bad["rgb_layer2"].astype(np.float32)
    with pytest.raises(CacheError, match="layout"):
        c.save("000002", bad)
    np.savez(c.path("000001"), rgb_layer2=np.zeros((1, 1, 1), np.float16), invalid_reason=np.zeros((6, 8), np.uint8))
    with pytest.raises(CacheError, match="manifest layout"):
        c.load("000001")
    with pytest.raises(KeyError):
        c.load("999999")


def test_pipeline_cache_consistency_cpu(tmp_path: Path) -> None:
    """Features loaded from the cache equal a fresh computation (CPU, random encoder weights)."""
    rng = np.random.default_rng(0)
    write_frame(tmp_path / "kitti", "000000")
    left = (rng.random((370, 1224, 3)) * 255).astype(np.uint8)
    import cv2
    cv2.imwrite(str(tmp_path / "kitti/training/image_2/000000.png"), left)
    cv2.imwrite(str(tmp_path / "kitti/training/image_3/000000.png"), np.roll(left, -8, axis=1))
    torch.manual_seed(0)
    ex = FeatureExtractor(image_hw=(96, 320), stereo=StereoConfig(sgbm=SGBMParams(num_disparities=32)),
                          encoder=ResNet18Encoder(pretrained=False), device=torch.device("cpu"))
    frame = KittiFrame("000000", tmp_path / "kitti")
    a, timings, stereo = ex.process(frame)
    cache = FeatureCache(tmp_path / "cache", ex.spec())
    cache.save("000000", a)
    cache.write_manifest()
    b = FeatureCache(tmp_path / "cache", ex.spec()).load("000000")
    assert all(np.array_equal(a[k], b[k]) for k in a)
    again, _, _ = ex.process(KittiFrame("000000", tmp_path / "kitti"))
    assert all(np.array_equal(again[k], b[k]) for k in b)       # deterministic recomputation
    assert b["rgb_layer2"].shape == (128, 12, 40) and b["rgb_layer2"].dtype == np.float16
    assert b["depth"].shape == (96, 320) and b["P2"].shape == (3, 4)
    assert np.array_equal(cached_valid(b), b["depth"] > 0)
    assert {"stereo_total", "rgb_encoder", "io"} <= timings.keys()
    assert json.loads((tmp_path / "cache/manifest.json").read_text())["spec"]["image_hw"] == [96, 320]
