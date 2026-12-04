"""Inference engine shared by the CLI (``argus-bev``), the demo and the ROS 2 adapter.

    eng = InferenceEngine.from_checkpoint("checkpoints/p11_rd_nll_nb/latest.pt")
    res = eng.run("000008")                                    # clean, all sensors of the model
    res = eng.run("000008", available=["lidar", "depth"])      # RGB camera not available on this platform
    res = eng.run("000008", condition="rgb_dark:3")            # simulated sensor degradation (Phase 10 registry)
    res = eng.run("000008", condition="camera_drop")           # sensor dropout at inference time

Inputs are built by the same dataset classes as evaluation (``build_benchmark_dataset``), so single-frame inference
reproduces the evaluated pipeline exactly. Differences to evaluation, all explicit:
  * frames without a label file are allowed (no ground truth, e.g. the KITTI testing split or exported data);
  * frames missing from the Phase 3 camera cache get their stereo depth / camera arrays computed online with the
    same extractor settings as the cache (``OnlineFeatureCache``), instead of raising;
  * ``available`` removes sensors before the model sees them (presence 0 and zeroed data), which is how a platform
    without that sensor would run the model. LiDAR is required: every model in this repository uses the LiDAR stream
    as the query / residual path, and camera-only inference was never trained or evaluated (``UnsupportedModalities``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

from argus_bev.datasets.kitti_lidar import collate, to_device
from argus_bev.evaluation.decode import decode_detections
from argus_bev.uncertainty.parameterization import UncertaintySpec

REPO_ROOT = Path(__file__).resolve().parents[2]
ALL_MODALITIES = ("lidar", "rgb", "depth", "thermal")
DROP_CONDITION = {"rgb": "rgb_drop", "depth": "depth_drop", "thermal": "thermal_drop", "lidar": "lidar_drop"}
PRESENCE_INDEX = {"lidar": 0, "rgb": 1, "depth": 2, "thermal": 3}


class UnsupportedModalities(ValueError):
    """The requested sensor set cannot be served by this model."""


@dataclass
class InferenceResult:
    frame_id: str
    boxes: torch.Tensor                       # (K, 7) LiDAR frame [x, y, z_center, l, w, h, yaw]
    scores: torch.Tensor                      # (K,)
    sigma: torch.Tensor | None                # (K, C) predicted std of the uncertainty components (raw, uncalibrated)
    sigma_components: tuple[str, ...]
    condition: str
    modalities: tuple[str, ...]               # modalities of the model
    used: tuple[str, ...]                     # modalities with presence 1 for this frame
    latency_ms: float                         # forward + decode (GPU-synchronised); excludes data loading
    load_ms: float                            # sample construction (I/O, stereo if online, degradation)
    sample: dict[str, Any]
    frame: Any
    grid: Any
    reliability: dict[str, Any] | None = None  # weights (M, H, W), valid masks, gate (H, W), modalities
    gt_boxes: torch.Tensor | None = None
    notes: list[str] = field(default_factory=list)

    def above(self, min_score: float) -> "InferenceResult":
        k = self.scores >= min_score
        return InferenceResult(**{**self.__dict__, "boxes": self.boxes[k], "scores": self.scores[k],
                                  "sigma": None if self.sigma is None else self.sigma[k]})

    def summary(self) -> dict[str, Any]:
        return {"frame_id": self.frame_id, "condition": self.condition, "modalities_used": list(self.used),
                "detections": int(len(self.scores)), "latency_ms": round(self.latency_ms, 2), "load_ms": round(self.load_ms, 1),
                "notes": list(self.notes)}


def cache_belongs_to(cache_dir: Path, root: Path) -> bool:
    """True if the feature cache at ``cache_dir`` was built from the dataset at ``root``: the manifest's
    ``dataset_root`` (written by scripts/cache_features.py) or, for older caches, both under one data directory
    (data/<dataset>/cache/... and data/<dataset>/object)."""
    import json
    m = cache_dir / "manifest.json"
    if m.is_file():
        rec = json.loads(m.read_text()).get("dataset_root")
        if rec:
            return Path(rec).resolve() == root.resolve()
    return root.parent.resolve() in cache_dir.resolve().parents or root.resolve() in cache_dir.resolve().parents


def find_cache_for_root(root: Path, spec_hash: str | None) -> Path | None:
    """A feature cache with the same spec next to ``root`` (<root>/../cache/features/*), if any."""
    import json
    base = root.parent / "cache" / "features"
    for m in sorted(base.glob("*/manifest.json")) if base.is_dir() else []:
        man = json.loads(m.read_text())
        if (spec_hash is None or man.get("spec_hash") == spec_hash) and cache_belongs_to(m.parent, root):
            return m.parent
    return None


def dataset_of(cfg: Mapping[str, Any]) -> str:
    return str(cfg.get("dataset", {}).get("name", "kitti"))


def default_root(cfg: Mapping[str, Any]) -> Path:
    return REPO_ROOT / ("data/seeingthroughfog_native" if dataset_of(cfg) == "stf" else "data/kitti_native/object")


@dataclass
class MemoryFrame:
    """A KITTI-convention frame held in memory (streams, ROS messages, files outside a KITTI tree).

    points: (N, 4) float32 [x, y, z, reflectance 0..1] in the LiDAR frame; images (H, W, 3) uint8 RGB, rectified;
    calib: KittiCalibration (P2, P3, R0_rect, Tr_velo_to_cam). No labels (empty ground truth)."""
    frame_id: str
    points: np.ndarray
    calib: Any
    image_left: np.ndarray | None = None
    image_right: np.ndarray | None = None
    objects: list = field(default_factory=list)

    def has(self, modality: str) -> bool:
        return {"velodyne": True, "image_2": self.image_left is not None, "image_3": self.image_right is not None,
                "calib": True}.get(modality, False)

    @property
    def image_hw(self) -> tuple[int, int]:
        return tuple(self.image_left.shape[:2]) if self.image_left is not None else (375, 1242)

    def boxes_lidar(self, classes=()):
        return torch.zeros(0, 7, dtype=torch.float64), []


class InferenceEngine:
    def __init__(self, model: torch.nn.Module, cfg: dict[str, Any], device: torch.device, root: Path | None = None,
                 precision: str = "fp32", checkpoint: Path | None = None, epoch: int | None = None,
                 online_features: bool = True, seed: int = 42) -> None:
        if precision not in ("fp32", "fp16"):
            raise ValueError("precision must be fp32 or fp16")
        self.model, self.cfg, self.device = model.eval(), cfg, device
        self.root = Path(root) if root else default_root(cfg)
        self.precision, self.checkpoint, self.epoch, self.seed = precision, checkpoint, epoch, seed
        self.online_features = online_features
        self.modalities = tuple(cfg.get("fusion", {}).get("modalities", ["lidar"])) if cfg["model"].get("type") == "fusion" \
            else ("lidar",)
        self.spec = UncertaintySpec.from_config(cfg)
        fusion = getattr(model, "fusion", None)
        if fusion is not None and hasattr(fusion, "store_attention"):
            fusion.store_attention = True       # keeps reliability weights / gate of the last forward (detached)
        self._datasets: dict[str, Any] = {}
        self._warm = False
        self.cache_note = self._select_cache()

    def _select_cache(self) -> str | None:
        """Point fusion.feature_cache_dir at a cache built from self.root (never mix datasets through equal ids)."""
        import json
        f = self.cfg.get("fusion", {})
        cd = f.get("feature_cache_dir")
        if not cd or self.cfg["model"].get("type") != "fusion":
            return None
        cdir = Path(cd) if Path(cd).is_absolute() else REPO_ROOT / cd
        if cdir.is_dir() and cache_belongs_to(cdir, self.root):
            return None
        m = cdir / "manifest.json"
        spec_hash = json.loads(m.read_text()).get("spec_hash") if m.is_file() else None
        alt = find_cache_for_root(self.root, spec_hash)
        if alt is not None:
            f["feature_cache_dir"] = str(alt)
            return f"camera feature cache of {self.root}: {alt}"
        self._ignore_cache = True
        return f"no camera feature cache for {self.root}: stereo depth / RGB features computed online"

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str | torch.device = "auto", root: str | Path | None = None,
                        precision: str = "fp32", overrides: Mapping[str, Any] | None = None, **kw) -> "InferenceEngine":
        from argus_bev.training.train_detector import build_model
        from argus_bev.utils.config import set_by_path
        from argus_bev.utils.device import select_device
        p = Path(path)
        p = p if p.is_absolute() else REPO_ROOT / p
        if not p.is_file():
            raise FileNotFoundError(f"checkpoint not found: {p}")
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        for k, v in (overrides or {}).items():
            set_by_path(cfg, k, v)
        dev = device if isinstance(device, torch.device) else select_device(device)
        model = build_model(cfg)
        model.load_state_dict(ck["model"])
        return cls(model.to(dev), cfg, dev, Path(root) if root else None, precision, p, int(ck.get("epoch", 0)) - 1, **kw)

    @property
    def name(self) -> str:
        return str(self.cfg["experiment"]["name"])

    @property
    def grid(self):
        return self.model.head_grid

    # ------------------------------------------------------------------ modality handling
    def resolve_modalities(self, available: Iterable[str] | None) -> tuple[tuple[str, ...], list[str]]:
        """Modalities the model will actually use given the platform's ``available`` sensors, and notes."""
        if available is None:
            return self.modalities, []
        avail = tuple(dict.fromkeys(a.strip().lower() for a in available if a.strip()))
        unknown = set(avail) - set(ALL_MODALITIES)
        if unknown:
            raise UnsupportedModalities(f"unknown modalities {sorted(unknown)}; choose from {ALL_MODALITIES}")
        if "lidar" in self.modalities and "lidar" not in avail:
            raise UnsupportedModalities("LiDAR is required: every model here uses LiDAR as the query/residual stream; "
                                        "camera-only inference was never trained or evaluated")
        notes = [f"{m} available but not used by {self.name}" for m in avail if m not in self.modalities]
        used = tuple(m for m in self.modalities if m in avail)
        notes += [f"{m} not available: presence 0 (model input zeroed)" for m in self.modalities if m not in used]
        return used, notes

    # ------------------------------------------------------------------ data
    def dataset(self, frame_ids: Sequence[str], condition: str = "clean"):
        from argus_bev.datasets.benchmark import build_benchmark_dataset
        key = f"{condition}|{','.join(frame_ids)}"
        if key not in self._datasets:
            ds = build_benchmark_dataset(self.root, list(frame_ids), self.cfg, condition, self.seed)
            _allow_unlabelled(ds)
            if self.online_features and getattr(ds, "cache", None) is not None:
                from argus_bev.inference.features_online import OnlineFeatureCache
                if not isinstance(ds.cache, OnlineFeatureCache):
                    ds.cache = OnlineFeatureCache(ds.cache, ds.make_frame,
                                                  trust_base=not getattr(self, "_ignore_cache", False))
            self._datasets = {key: ds}                 # one dataset at a time keeps host memory flat
        return self._datasets[key]

    def sample(self, frame_id: str, condition: str = "clean", used: Sequence[str] | None = None) -> tuple[dict, Any, Any]:
        ds = self.dataset([frame_id], condition)
        s = ds[0]
        used = self.modalities if used is None else used
        for m in self.modalities:
            if m not in used:
                _remove_modality(s, m)
        return s, ds.make_frame(frame_id), ds

    # ------------------------------------------------------------------ inference
    @torch.inference_mode()
    def run(self, frame_id: str, condition: str = "clean", available: Iterable[str] | None = None,
            min_score: float | None = None) -> InferenceResult:
        from argus_bev.robustness.benchmark import condition_name, parse_condition
        c, sev = parse_condition(condition)
        condition = condition_name(c, sev)
        used, notes = self.resolve_modalities(available)
        notes = ([self.cache_note] if self.cache_note else []) + notes
        t0 = time.perf_counter()
        s, frame, ds = self.sample(frame_id, condition, used)
        load_ms = (time.perf_counter() - t0) * 1e3
        batch = to_device(collate([s]), self.device)
        sync = torch.cuda.synchronize if self.device.type == "cuda" else (lambda *a: None)
        amp = self.precision == "fp16" and self.device.type == "cuda"
        if not self._warm:                     # untimed warm-up: lazy frozen-encoder load, cuDNN / allocator set-up
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=amp):
                self.model(batch)
            self._warm = True
        sync(self.device)
        t1 = time.perf_counter()
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=amp):
            out = self.model(batch)
        d = self.cfg["decode"]
        det = decode_detections(out, self.grid, d["score_threshold"], d["top_k"], d["nms_iou"], d["max_detections"],
                                spec=self.spec)[0]
        sync(self.device)
        lat = (time.perf_counter() - t1) * 1e3
        pres = s["presence"]
        present = tuple(m for m in self.modalities if PRESENCE_INDEX[m] < len(pres) and float(pres[PRESENCE_INDEX[m]]) > 0)
        if "lidar" in self.modalities and int(s["num_points"].sum()) == 0:
            present = tuple(m for m in present if m != "lidar")
        res = InferenceResult(
            frame_id=frame_id, boxes=det["boxes"].float().cpu(), scores=det["scores"].float().cpu(),
            sigma=det["sigma"].float().cpu() if "sigma" in det else None,
            sigma_components=tuple(self.spec.components) if self.spec.enabled else (),
            condition=condition, modalities=self.modalities, used=present, latency_ms=lat, load_ms=load_ms,
            sample=s, frame=frame, grid=self.grid, reliability=self._reliability(),
            gt_boxes=s.get("gt_boxes"), notes=notes)
        return res.above(min_score) if min_score is not None else res

    def run_frame(self, frame: MemoryFrame, condition: str = "clean", available: Iterable[str] | None = None,
                  min_score: float | None = None) -> InferenceResult:
        """Inference on an in-memory frame (no files): the same dataset code path, with ``make_frame`` returning it.
        Camera arrays are computed online (stereo + encoder). A camera-using model needs both images; if they are
        missing, RGB and depth are treated as unavailable."""
        avail = list(available) if available is not None else list(self.modalities)
        if frame.image_left is None or frame.image_right is None:
            avail = [m for m in avail if m not in ("rgb", "depth")]
            if set(self.modalities) & {"rgb", "depth"}:
                frame.image_left = np.zeros((375, 1242, 3), np.uint8) if frame.image_left is None else frame.image_left
                frame.image_right = np.zeros_like(frame.image_left) if frame.image_right is None else frame.image_right
        ds = self.dataset([frame.frame_id], condition)
        ds.make_frame = lambda fid: frame
        ds.use_fov_cache = False
        if getattr(ds, "cache", None) is not None and hasattr(ds.cache, "make_frame"):
            ds.cache.make_frame = ds.make_frame
        return self.run(frame.frame_id, condition, avail, min_score)

    def _reliability(self) -> dict[str, Any] | None:
        f = getattr(self.model, "fusion", None)
        L = getattr(f, "last", None) if f is not None else None
        if not L or "weights" not in L:
            return None
        return {"modalities": list(L["modalities"]), "weights": L["weights"][0].float().cpu().numpy(),
                "valid": {m: v[0, 0].cpu().numpy() for m, v in L["valid"].items()},
                "gate": None if L["gate"] is None else L["gate"][0, 0].float().cpu().numpy(),
                "covered": L["covered"][0, 0].cpu().numpy() if L.get("covered") is not None else None}

    def describe(self) -> dict[str, Any]:
        n_par = sum(p.numel() for p in self.model.parameters())
        return {"name": self.name, "checkpoint": str(self.checkpoint), "epoch": self.epoch, "dataset": dataset_of(self.cfg),
                "modalities": list(self.modalities), "fusion": self.cfg.get("fusion", {}).get("type", "none"),
                "uncertainty": list(self.spec.components) if self.spec.enabled else [], "parameters": n_par,
                "region_xy": [self.grid.x_range[0], self.grid.y_range[0], self.grid.x_range[1], self.grid.y_range[1]],
                "bev_cells": list(self.grid.shape_hw), "device": str(self.device), "precision": self.precision}


# ---------------------------------------------------------------------------------------------- helpers
def _remove_modality(s: dict[str, Any], m: str) -> None:
    """A sensor the platform does not have: presence 0 and its data zeroed (never just ignored)."""
    if m == "lidar":
        raise UnsupportedModalities("LiDAR cannot be removed")
    k = PRESENCE_INDEX[m]
    if "presence" in s and k < len(s["presence"]):
        s["presence"][k] = 0.0
    if m == "rgb":
        for key in ("image", "rgb_feat"):
            if key in s:
                s[key] = torch.zeros_like(s[key])
    elif m == "depth":
        for key in ("depth", "confidence"):
            if key in s:
                s[key] = torch.zeros_like(s[key])
        if "valid" in s:
            s["valid"] = torch.zeros_like(s["valid"])
    elif m == "thermal" and "thermal" in s:
        s["thermal"] = torch.zeros_like(s["thermal"])


def _allow_unlabelled(ds) -> None:
    """Frames without a label file get empty ground truth (inference on unlabelled data)."""
    orig = ds.gt_boxes

    def gt_boxes(frame):
        try:
            has = frame.has("label_2")
        except Exception:                                  # noqa: BLE001 - non-KITTI frame types
            has = True
        if not has:
            return torch.zeros(0, 7), torch.zeros(0, dtype=torch.long)
        return orig(frame)

    ds.gt_boxes = gt_boxes


def condition_for_drop(m: str) -> str:
    if m == "camera":
        return "camera_drop"
    if m not in DROP_CONDITION:
        raise ValueError(f"cannot drop {m!r}; choose from {sorted(DROP_CONDITION) + ['camera']}")
    return DROP_CONDITION[m]


def as_numpy_points(s: Mapping[str, Any]) -> np.ndarray:
    """(N, 4) LiDAR points the model actually received (from the pillars)."""
    v, n = s["voxels"], s["num_points"]
    keep = torch.arange(v.shape[1])[None] < n[:, None]
    return v[keep][:, :4].numpy()
