"""Prediction export.

  KITTI result format  <out>/kitti/<frame>.txt   one line per detection (class, -1, -1, alpha, 2D box, h w l, x y z, ry,
                                                 score) in the rectified camera frame - readable by the official devkit
                                                 (scripts/evaluate_kitti.py writes the same lines)
  JSON                 <out>/json/<frame>.json   LiDAR-frame boxes [x, y, z_center, l, w, h, yaw], scores, predicted
                                                 sigma per uncertainty component (raw, uncalibrated), condition, modalities,
                                                 latency, model / checkpoint identity
  run manifest         <out>/manifest.json       engine description, arguments, environment, per-frame summaries
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from argus_bev.inference.engine import InferenceResult

FORMATS = ("kitti", "json")


def image_hw_of(frame) -> tuple[int, int]:
    try:
        from PIL import Image
        w, h = Image.open(frame.path("image_2")).size
        return int(h), int(w)
    except Exception:                                              # noqa: BLE001
        return 375, 1242


def kitti_lines(res: InferenceResult, cls: str = "Car") -> list[str]:
    """KITTI result lines (empty list if the frame has no KITTI-style camera calibration)."""
    from argus_bev.evaluation.kitti_official import kitti_result_lines
    calib = getattr(res.frame, "calib", None)
    T = getattr(calib, "T_rect_from_lidar", None)
    P2 = getattr(calib, "P2", None)
    if T is None or P2 is None:
        return []
    return kitti_result_lines(res.boxes, res.scores, T, P2, image_hw_of(res.frame), cls)


def result_dict(res: InferenceResult, engine_name: str | None = None) -> dict[str, Any]:
    d: dict[str, Any] = {
        "frame_id": res.frame_id, "model": engine_name, "condition": res.condition,
        "modalities_model": list(res.modalities), "modalities_used": list(res.used),
        "frame": "LiDAR (x forward, y left, z up); box = [x, y, z_center, l, w, h, yaw]",
        "boxes": np.round(res.boxes.numpy().astype(float), 4).tolist(),
        "scores": np.round(res.scores.numpy().astype(float), 5).tolist(),
        "latency_ms": round(res.latency_ms, 3), "load_ms": round(res.load_ms, 1), "notes": list(res.notes)}
    if res.sigma is not None:
        d["sigma"] = {"components": list(res.sigma_components),
                      "values": np.round(res.sigma.numpy().astype(float), 4).tolist(),
                      "note": "predicted std (m for x/y/z/l/w/h, rad for yaw), raw network output, not post-hoc calibrated"}
    if res.reliability is not None:
        r = res.reliability
        d["reliability_mean_weight"] = {m: (float(r["weights"][k][r["valid"][m]].mean()) if r["valid"][m].any() else None)
                                        for k, m in enumerate(r["modalities"])}
        if r.get("gate") is not None and r.get("covered") is not None and r["covered"].any():
            d["camera_gate_mean"] = float(r["gate"][r["covered"]].mean())
    return d


def export(res: InferenceResult, out: Path, formats: Iterable[str] = FORMATS, engine_name: str | None = None,
           cls: str = "Car") -> dict[str, str]:
    paths: dict[str, str] = {}
    for f in formats:
        if f not in FORMATS:
            raise ValueError(f"unknown export format {f!r}; choose from {FORMATS}")
        if f == "kitti":
            p = out / "kitti" / f"{res.frame_id}.txt"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("".join(x + "\n" for x in kitti_lines(res, cls)))
        else:
            p = out / "json" / f"{res.frame_id}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(result_dict(res, engine_name), indent=1))
        paths[f] = str(p)
    return paths
