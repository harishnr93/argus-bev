import json
from pathlib import Path

import numpy as np
import torch

from argus_bev.datasets.kitti import KittiFrame
from argus_bev.datasets.kitti_lidar import FOV_CACHE_DIR, FOV_IMAGE_HW, KittiLidarDetection, augment, collate, fov_mask
from argus_bev.utils.config import load_config
from tests.kitti_fixtures import write_frame

REPO = Path(__file__).resolve().parents[2]
CFG = load_config(REPO / "configs/detection/pillars_car.yaml")
LABEL = "Car 0.00 0 0.0 500 150 700 250 1.50 1.70 4.00 -1.00 1.65 12.00 0.00\n"


def tree(tmp: Path) -> Path:
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(-10, 40, 3000), rng.uniform(-20, 20, 3000), rng.uniform(-2, 0.5, 3000),
                           rng.uniform(0, 1, 3000)]).astype(np.float32)
    write_frame(tmp, "000000", points=pts, labels=LABEL)
    return tmp


def test_fov_filter_keeps_only_points_in_front_camera(tmp_path: Path) -> None:
    f = KittiFrame("000000", tree(tmp_path))
    pts = torch.from_numpy(f.points)
    m = fov_mask(pts, f)
    assert 0 < m.sum() < len(m)
    assert (pts[m, 0] > 0).all()                                    # nothing behind the camera
    assert (pts[~m][:, 0] < 0).any()


def test_fov_cache_gives_identical_samples(tmp_path: Path) -> None:
    root = tree(tmp_path)
    ref = KittiLidarDetection(root, ["000000"], CFG, train=False)
    assert not ref.use_fov_cache
    a = ref[0]
    f = KittiFrame("000000", root)
    pts = torch.from_numpy(f.points)
    d = root / "training" / FOV_CACHE_DIR
    d.mkdir(parents=True)
    np.save(d / "000000.npy", pts[fov_mask(pts, f)].numpy())
    (d / "manifest.json").write_text(json.dumps({"fov_image_hw": list(FOV_IMAGE_HW)}))
    cached = KittiLidarDetection(root, ["000000"], CFG, train=False)
    assert cached.use_fov_cache
    b = cached[0]
    for k in ("voxels", "num_points", "coords", "heatmap", "reg", "mask", "gt_boxes"):
        assert torch.equal(a[k], b[k]), k
    (d / "manifest.json").write_text(json.dumps({"fov_image_hw": [1, 1]}))
    assert not KittiLidarDetection(root, ["000000"], CFG, train=False).use_fov_cache   # stale cache ignored


def test_augment_moves_points_and_boxes_together() -> None:
    rng = np.random.default_rng(3)
    box = torch.tensor([[10.0, 2.0, -0.8, 4.0, 1.7, 1.5, 0.4]])
    corners_pts = torch.tensor([[10.0, 2.0, -0.8, 0.5]])           # a point at the box centre
    aug = {"flip_y": True, "rotation": [-0.8, 0.8], "scaling": [0.9, 1.1]}
    for _ in range(10):
        p, b = augment(corners_pts, box, rng, aug)
        assert torch.allclose(p[0, :3], b[0, :3], atol=1e-5)        # the centre point stays at the box centre
        assert -np.pi <= b[0, 6] < np.pi


def test_training_sample_and_collate(tmp_path: Path) -> None:
    ds = KittiLidarDetection(tree(tmp_path), ["000000"], CFG, train=True, seed=1)
    s0 = ds[0]
    ds.set_epoch(1)
    s1 = ds[0]
    assert not torch.equal(s0["gt_boxes"], s1["gt_boxes"])         # augmentation differs per epoch
    ds.set_epoch(0)
    assert torch.equal(ds[0]["gt_boxes"], s0["gt_boxes"])          # ... and is reproducible
    b = collate([s0, s1])
    assert b["batch_size"] == 2 and b["heatmap"].shape == (2, 1, 144, 144)
    assert b["batch_index"].max() == 1 and len(b["batch_index"]) == len(b["coords"])
