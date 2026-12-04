"""Training on a tiny synthetic KITTI tree (CPU): losses finite, checkpoints written, and resuming
from ``latest.pt`` reproduces uninterrupted training bit for bit."""

from pathlib import Path

import numpy as np
import torch

from argus_bev.training.train_detector import Trainer
from argus_bev.utils.config import load_config
from argus_bev.utils.seed import seed_everything
from tests.kitti_fixtures import write_frame

REPO = Path(__file__).resolve().parents[2]
OVERRIDES = [
    "detection.point_range=[0.0,-10.24,-3.0,20.48,10.24,1.0]", "detection.pillar_size=0.32",
    "detection.max_points_per_pillar=16", "model.pillar_channels=8", "model.backbone.layers=[1,1,1]",
    "model.backbone.channels=[8,16,16]", "model.backbone.up_channels=[8,8,8]", "model.head_channels=8",
    "train.epochs=2", "train.grad_accumulation_steps=2", "train.log_every=1", "runtime.num_workers=0",
    "runtime.device=cpu", "experiment.deterministic=true",
]


def synthetic_tree(root: Path, n: int = 4) -> list[str]:
    rng = np.random.default_rng(0)
    ids = []
    for k in range(n):
        x, y = 10.0 + k, (-1.0) ** k * 1.5                          # LiDAR-frame car centre (inside the camera FOV)
        car = np.column_stack([rng.uniform(x - 2, x + 2, 400), rng.uniform(y - 0.85, y + 0.85, 400),
                               rng.uniform(-1.6, -0.1, 400), rng.uniform(0, 1, 400)])
        ground = np.column_stack([rng.uniform(3, 20, 1500), rng.uniform(-6, 6, 1500), np.full(1500, -1.7), rng.uniform(0, 1, 1500)])
        # KITTI label: camera x = -y_lidar, bottom y ~ 1.65, z ~ x_lidar - 0.27 (synthetic fixture calibration)
        label = f"Car 0.00 0 0.0 500 150 700 250 1.50 1.70 4.00 {-y:.2f} 1.65 {x - 0.27:.2f} 0.00\n"
        fid = f"{k:06d}"
        write_frame(root, fid, points=np.vstack([car, ground]).astype(np.float32), labels=label)
        ids.append(fid)
    return ids


def make_trainer(root: Path, out: Path, ids: list[str]) -> Trainer:
    cfg = load_config(REPO / "configs/detection/pillars_car.yaml", overrides=OVERRIDES)
    seed_everything(0, True)
    return Trainer(cfg, root, out, torch.device("cpu"), ids, ids[:2])


def test_resume_matches_uninterrupted(tmp_path: Path) -> None:
    ids = synthetic_tree(tmp_path / "kitti")
    full = make_trainer(tmp_path / "kitti", tmp_path / "a", ids)
    hist = full.fit()
    assert len(hist) == 2 and all(np.isfinite(h["train_loss"]) and np.isfinite(h["val_loss"]) for h in hist)
    assert {"3d_moderate_iou0.7", "bev_easy_iou0.5"} <= hist[-1]["ap"].keys()
    assert (tmp_path / "a/latest.pt").is_file() and (tmp_path / "a/history.json").is_file()

    part = make_trainer(tmp_path / "kitti", tmp_path / "b", ids)
    part.fit(stop_after=1)
    resumed = make_trainer(tmp_path / "kitti", tmp_path / "b", ids)
    resumed.load(tmp_path / "b/latest.pt")
    assert resumed.epoch == 1 and resumed.global_step == part.global_step
    resumed.fit()
    for (k, a), b in zip(full.model.state_dict().items(), resumed.model.state_dict().values()):
        assert torch.equal(a, b), k
    assert resumed.scheduler.last_epoch == full.scheduler.last_epoch
    assert [h["train_loss"] for h in resumed.history] == [h["train_loss"] for h in hist]
