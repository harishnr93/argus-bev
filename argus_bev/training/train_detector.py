"""Train the PointPillars-inspired LiDAR Car detector (batch size 1, gradient accumulation, AdamW).

    python -m argus_bev.training.train_detector --config configs/detection/pillars_car.yaml
    python -m argus_bev.training.train_detector --config ... --resume checkpoints/pillars_car_r46/latest.pt

Per epoch: train (OneCycle LR, accumulation, clipping, optional AMP, OOM-safe steps) -> validation
(loss + KITTI-style AP|R40) -> ``latest.pt`` and, when the configured metric improves, ``best.pt``.
Checkpoints hold model, optimizer, scheduler, scaler, RNG states, epoch, step, history and config,
so ``--resume`` continues exactly where training stopped (tested bit-for-bit on CPU).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from argus_bev.datasets.kitti import discover_kitti, read_split_file
from argus_bev.datasets.kitti_lidar import FOV_CACHE_DIR, KittiLidarDetection, collate, fov_cache_valid, to_device
from argus_bev.evaluation.decode import decode_detections
from argus_bev.evaluation.kitti_eval import evaluate, prepare_frame
from argus_bev.losses.detection import detection_loss
from argus_bev.models.lidar.detector import PillarDetector
from argus_bev.uncertainty.parameterization import UncertaintySpec


def build_model(cfg: Mapping[str, Any]) -> torch.nn.Module:
    if cfg["model"].get("type", "pillars") == "fusion":
        from argus_bev.models.fusion_detector import FusionDetector
        return FusionDetector(cfg)
    return PillarDetector(cfg)


def dataset_name(cfg: Mapping[str, Any]) -> str:
    return str(cfg.get("dataset", {}).get("name", "kitti"))


def build_dataset(root: Path, ids: list[str], cfg: Mapping[str, Any], train: bool, seed: int) -> KittiLidarDetection:
    if dataset_name(cfg) == "stf":
        if cfg["model"].get("type", "pillars") == "fusion":
            from argus_bev.datasets.stf_fusion import build_stf_fusion_dataset
            return build_stf_fusion_dataset(root, ids, cfg, train=train, seed=seed)
        from argus_bev.datasets.stf_lidar import StfLidarDetection
        return StfLidarDetection(root, ids, cfg, train=train, seed=seed)
    if cfg["model"].get("type", "pillars") == "fusion" and "robustness" in cfg:
        from argus_bev.datasets.kitti_robust import KittiRobustFusion
        return KittiRobustFusion(root, ids, cfg, train=train, seed=seed)
    if cfg["model"].get("type", "pillars") == "fusion":
        from argus_bev.datasets.kitti_fusion import KittiFusionDetection
        return KittiFusionDetection(root, ids, cfg, train=train, seed=seed)
    return KittiLidarDetection(root, ids, cfg, train=train, seed=seed)


def load_pretrained(model: torch.nn.Module, path: Path) -> dict[str, list[str]]:
    """Load every tensor whose name and shape match; report what was loaded, skipped and left new."""
    src = torch.load(path, map_location="cpu", weights_only=False)["model"]
    dst = model.state_dict()
    ok = {k: v for k, v in src.items() if k in dst and dst[k].shape == v.shape}
    model.load_state_dict(ok, strict=False)
    return {"loaded": sorted(ok), "skipped_shape_or_name": sorted(set(src) - set(ok)), "newly_initialised": sorted(set(dst) - set(ok))}
from argus_bev.utils.config import load_config, save_config
from argus_bev.utils.device import apply_vram_budget, resolve_amp, select_device
from argus_bev.utils.logging import get_logger
from argus_bev.utils.metadata import build_run_metadata, write_json
from argus_bev.utils.profiling import OutOfMemoryError, release_cuda_memory
from argus_bev.utils.seed import seed_everything, worker_init_fn

log = get_logger("train_detector")
REPO_ROOT = Path(__file__).resolve().parents[2]


def stf_frame_ids(root: Path, cfg: Mapping[str, Any], split: str, limit: int | None) -> list[str]:
    """Official STF split files (``dataset.splits.<split>`` lists e.g. train_clear_day, train_clear_night);
    keeps frames that have a LiDAR scan and a label file."""
    from argus_bev.datasets.stf import MODALITIES, read_stf_split
    ids: list[str] = []
    for name in cfg["dataset"]["splits"][split]:
        ids += read_stf_split(root / "splits" / f"{name}.txt")
    lidar_dir, label_dir = root / MODALITIES["lidar"][0], root / MODALITIES["label"][0]
    ids = [i for i in ids if (lidar_dir / f"{i}.bin").is_file() and (label_dir / f"{i}.txt").is_file()]
    return ids[:limit] if limit else ids


def frame_ids(root: Path, cfg: Mapping[str, Any], split: str, limit: int | None) -> list[str]:
    if dataset_name(cfg) == "stf":
        return stf_frame_ids(root, cfg, split, limit)
    idx = discover_kitti(root)
    with_points = idx.ids_by_modality["velodyne"]
    if fov_cache_valid(root):
        with_points = with_points | {p.stem for p in (root / "training" / FOV_CACHE_DIR).glob("*.npy")}
    have = set(idx.complete_ids(["calib", "label_2"])) & with_points
    p = cfg["paths"]
    ids = [i for i in read_split_file(REPO_ROOT / p["split_dir"] / f"{p['split_name']}_{split}.txt") if i in have]
    return ids[:limit] if limit else ids


def make_loader(ds: KittiLidarDetection, shuffle: bool, seed: int, epoch: int, workers: int) -> torch.utils.data.DataLoader:
    g = torch.Generator().manual_seed(seed * 1000 + epoch)
    return torch.utils.data.DataLoader(ds, batch_size=1, shuffle=shuffle, generator=g, num_workers=workers,
                                       collate_fn=collate, worker_init_fn=worker_init_fn, pin_memory=False,
                                       persistent_workers=False)


class Trainer:
    def __init__(self, cfg: dict[str, Any], root: Path, out_dir: Path, device: torch.device,
                 train_ids: list[str], val_ids: list[str]) -> None:
        self.cfg, self.root, self.out_dir, self.device = cfg, root, out_dir, device
        t = cfg["train"]
        self.seed = int(cfg["experiment"]["seed"])
        self.model = build_model(cfg)
        self.init_report = None
        if t.get("init_from"):
            init = Path(t["init_from"])
            self.init_report = load_pretrained(self.model, init if init.is_absolute() else REPO_ROOT / init)
            log.info("initialised %d tensors from %s; %d new", len(self.init_report["loaded"]), t["init_from"],
                     len(self.init_report["newly_initialised"]))
        self.model.to(device)
        self.train_ds = build_dataset(root, train_ids, cfg, True, self.seed)
        self.val_ds = build_dataset(root, val_ids, cfg, False, self.seed)
        self.accum = int(t["grad_accumulation_steps"])
        self.steps_per_epoch = math.ceil(len(self.train_ds) / self.accum)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=float(t["lr"]), weight_decay=float(t["weight_decay"]))
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer, max_lr=float(t["lr"]), total_steps=max(1, int(t["epochs"]) * self.steps_per_epoch),
            pct_start=float(t["warmup_fraction"]), anneal_strategy="cos")
        self.use_amp, self.amp_decision = resolve_amp(cfg["runtime"]["amp"], device)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.code_weights = torch.tensor(cfg["loss"]["code_weights"], dtype=torch.float32, device=device)
        self.unc_spec = UncertaintySpec.from_config(cfg)
        self.loss_keys = ("loss", "heatmap", "reg") + (("nll",) if self.unc_spec.enabled else ())
        self.epoch, self.global_step, self.best, self.best_epoch = 0, 0, -math.inf, -1
        self.history: list[dict[str, Any]] = []
        self.log_path = out_dir / "train_log.jsonl"

    # ------------------------------------------------------------------ checkpoints
    def state(self) -> dict[str, Any]:
        return {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(), "scaler": self.scaler.state_dict(),
                "epoch": self.epoch, "global_step": self.global_step, "best": self.best, "best_epoch": self.best_epoch,
                "history": self.history, "config": self.cfg, "amp_decision": self.amp_decision,
                "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(),
                        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
                "metadata": build_run_metadata(None, REPO_ROOT)}

    def save(self, name: str) -> Path:
        path = self.out_dir / name
        tmp = path.with_suffix(".tmp")
        torch.save(self.state(), tmp)
        os.replace(tmp, path)
        return path

    def load(self, path: Path) -> None:
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ck["model"])
        self.optimizer.load_state_dict(ck["optimizer"])
        self.scheduler.load_state_dict(ck["scheduler"])
        self.scaler.load_state_dict(ck["scaler"])
        self.epoch, self.global_step = ck["epoch"], ck["global_step"]
        self.best, self.best_epoch, self.history = ck["best"], ck["best_epoch"], ck["history"]
        torch.set_rng_state(ck["rng"]["torch"])
        np.random.set_state(ck["rng"]["numpy"])
        random.setstate(ck["rng"]["python"])
        if ck["rng"]["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
        log.info("resumed from %s at epoch %d (step %d, best %.3f @ %d)", path, self.epoch, self.global_step, self.best, self.best_epoch)

    # ------------------------------------------------------------------ loops
    def _loss(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.use_amp):
            out = self.model(batch)
        losses = self.loss_fn(out, batch)
        if "aux_loss" in out:                        # e.g. reliability regularisation (Phase 7)
            losses["loss"] = losses["loss"] + out["aux_loss"]
        return losses

    def loss_fn(self, out: dict[str, Any], batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        L = self.cfg["loss"]
        return detection_loss(out, batch, L["heatmap_weight"], L["reg_weight"], self.code_weights,
                              self.unc_spec, float(self.model.head_grid.resolution))

    def decode(self, out: dict[str, Any]) -> list[dict[str, torch.Tensor]]:
        d = self.cfg["decode"]
        return decode_detections(out, self.model.head_grid, d["score_threshold"], d["top_k"], d["nms_iou"],
                                 d["max_detections"], spec=self.unc_spec)

    def train_epoch(self) -> dict[str, Any]:
        t = self.cfg["train"]
        self.model.train()
        self.train_ds.set_epoch(self.epoch)
        loader = make_loader(self.train_ds, True, self.seed, self.epoch, int(self.cfg["runtime"]["num_workers"]))
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        sums = {k: 0.0 for k in self.loss_keys}
        n, skipped, t0 = 0, 0, time.perf_counter()
        self.optimizer.zero_grad(set_to_none=True)
        for k, batch in enumerate(loader, 1):
            batch = to_device(batch, self.device)
            try:
                losses = self._loss(batch)
                if not torch.isfinite(losses["loss"]):
                    raise FloatingPointError(f"non-finite loss at step {self.global_step} frame {batch['frame_id']}")
                self.scaler.scale(losses["loss"] / self.accum).backward()
            except OutOfMemoryError:
                skipped += 1
                self.optimizer.zero_grad(set_to_none=True)
                release_cuda_memory()
                log.warning("CUDA OOM on frame %s: step skipped", batch["frame_id"])
                continue
            for key in sums:
                sums[key] += float(losses[key].detach())
            n += 1
            if k % self.accum == 0 or k == len(loader):
                self.scaler.unscale_(self.optimizer)
                gnorm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(t["grad_clip_norm"]))
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                if self.global_step < self.scheduler.total_steps - 1:
                    self.scheduler.step()
                self.global_step += 1
                if self.global_step % int(t["log_every"]) == 0:
                    rec = {"epoch": self.epoch, "step": self.global_step, "lr": self.scheduler.get_last_lr()[0],
                           "grad_norm": float(gnorm), **{k2: v / max(n, 1) for k2, v in sums.items()},
                           "frames_per_s": n / (time.perf_counter() - t0)}
                    with self.log_path.open("a") as fh:
                        fh.write(json.dumps(rec) + "\n")
        dt = time.perf_counter() - t0
        return {"train_" + k: v / max(n, 1) for k, v in sums.items()} | {
            "train_frames": n, "train_skipped_oom": skipped, "train_time_s": dt, "train_frames_per_s": n / dt,
            "train_peak_alloc_mb": torch.cuda.max_memory_allocated(self.device) / 2**20 if self.device.type == "cuda" else None,
            "train_peak_reserved_mb": torch.cuda.max_memory_reserved(self.device) / 2**20 if self.device.type == "cuda" else None}

    @torch.inference_mode()
    def validate(self, collect: bool = False) -> dict[str, Any]:
        self.model.eval()
        d = self.cfg["decode"]
        loader = make_loader(self.val_ds, False, self.seed, 0, int(self.cfg["runtime"]["num_workers"]))
        x0, y0, _, x1, y1, _ = self.cfg["detection"]["point_range"]
        frames, sums, n, lat = [], {k: 0.0 for k in self.loss_keys}, 0, []
        preds: dict[str, dict[str, np.ndarray]] = {}
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        for batch in loader:
            batch = to_device(batch, self.device)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.use_amp):
                out = self.model(batch)
            det = self.decode(out)[0]
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            lat.append((time.perf_counter() - t0) * 1e3)
            losses = self.loss_fn(out, batch)
            for key in sums:
                sums[key] += float(losses[key].detach())
            n += 1
            fid = batch["frame_id"][0]
            frame = self.val_ds.make_frame(fid)
            frames.append(prepare_frame(frame, det["boxes"], det["scores"], self.cfg["detection"]["classes"][0],
                                        (x0, y0, x1, y1), **self.val_ds.eval_kwargs(frame)))
            if collect:
                preds[fid] = {k: v.cpu().numpy() for k, v in det.items()}
        metrics = evaluate(frames, self.cfg["evaluation"]["iou_thresholds"], int(self.cfg["evaluation"]["recall_points"]))
        res = {"val_" + k: v / max(n, 1) for k, v in sums.items()} | {
            "val_frames": n, "val_latency_ms_median": float(np.median(lat[1:] if len(lat) > 1 else lat)),
            "val_peak_alloc_mb": torch.cuda.max_memory_allocated(self.device) / 2**20 if self.device.type == "cuda" else None,
            "ap": {k: v["ap"] for k, v in metrics.items()}, "ap_details": metrics}
        if collect:
            res["predictions"] = preds
        return res

    def fit(self, stop_after: int | None = None) -> list[dict[str, Any]]:
        """Train until ``train.epochs`` (or ``stop_after`` more epochs, to simulate an interruption)."""
        t = self.cfg["train"]
        save_config(self.cfg, self.out_dir / "config.yaml")
        last = int(t["epochs"]) if stop_after is None else min(int(t["epochs"]), self.epoch + stop_after)
        while self.epoch < last:
            rec: dict[str, Any] = {"epoch": self.epoch} | self.train_epoch()
            if (self.epoch + 1) % int(t["val_every"]) == 0 or self.epoch + 1 == int(t["epochs"]):
                v = self.validate()
                v.pop("ap_details")
                rec |= v
                metric = rec["ap"].get(self.cfg["evaluation"]["best_metric"], float("nan"))
                if not math.isnan(metric) and metric > self.best:
                    self.best, self.best_epoch = metric, self.epoch
                    rec["is_best"] = True
            self.history.append(rec)
            log.info("epoch %d: train loss %.4f (%.1f fr/s, peak %s MB) | val loss %s | %s %s",
                     self.epoch, rec["train_loss"], rec["train_frames_per_s"],
                     None if rec["train_peak_alloc_mb"] is None else f"{rec['train_peak_alloc_mb']:.0f}",
                     f"{rec['val_loss']:.4f}" if "val_loss" in rec else "-", self.cfg["evaluation"]["best_metric"],
                     f"{rec['ap'][self.cfg['evaluation']['best_metric']]:.2f}" if "ap" in rec else "-")
            self.epoch += 1
            self.save("latest.pt")
            if t.get("save_every_epoch", False):
                self.save(f"epoch_{self.epoch - 1:02d}.pt")
            if rec.get("is_best"):
                self.save("best.pt")
            write_json({"history": self.history, "best": self.best, "best_epoch": self.best_epoch}, self.out_dir / "history.json")
        return self.history


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs/detection/pillars_car.yaml"))
    ap.add_argument("--root", default=str(REPO_ROOT / "data/kitti/object"))
    ap.add_argument("--resume", default=None)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None)
    ap.add_argument("--train-limit", type=int, default=None)
    ap.add_argument("--val-limit", type=int, default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, overrides=([f"runtime.device={args.device}"] if args.device else []) + list(args.set))
    seed_everything(int(cfg["experiment"]["seed"]), bool(cfg["experiment"]["deterministic"]))
    device = select_device(cfg["runtime"]["device"])
    apply_vram_budget(device, cfg["runtime"]["vram_budget_mb"])
    root = Path(args.root)
    out_dir = Path(args.out_dir or REPO_ROOT / cfg["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    val_limit = args.val_limit or cfg["train"].get("val_limit")
    train_ids, val_ids = frame_ids(root, cfg, "train", args.train_limit), frame_ids(root, cfg, "val", val_limit)
    log.info("device=%s train=%d val=%d out=%s", device, len(train_ids), len(val_ids), out_dir)
    trainer = Trainer(cfg, root, out_dir, device, train_ids, val_ids)
    if args.resume:
        trainer.load(Path(args.resume))
    trainer.fit()
    log.info("done: best %s = %.2f at epoch %d", cfg["evaluation"]["best_metric"], trainer.best, trainer.best_epoch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
