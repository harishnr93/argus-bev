"""ROS-free conversions used by the ROS 2 adapter (unit-tested without a ROS installation).

sensor_msgs/PointCloud2 <-> (N, 4) [x, y, z, intensity], sensor_msgs/Image -> RGB uint8, detections -> line-list marker
specs and a JSON payload. Field datatypes follow sensor_msgs/PointField (1 INT8 ... 7 FLOAT32, 8 FLOAT64).
"""

from __future__ import annotations

import json
from typing import Any, Sequence

import numpy as np

POINTFIELD_DTYPE = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}
FLOAT32 = 7
BOX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def pointcloud2_to_xyzi(fields: Sequence[tuple[str, int, int]], point_step: int, data: bytes, n_points: int,
                        is_bigendian: bool = False, intensity_scale: float = 1.0) -> np.ndarray:
    """fields: (name, offset, datatype). Returns (N, 4) float32; intensity 0 if the cloud has none; non-finite rows dropped.
    ``intensity_scale`` maps the sensor's intensity to KITTI reflectance in [0, 1] (e.g. 1/255 for 8-bit sensors)."""
    end = ">" if is_bigendian else "<"
    by = {name: (off, dt) for name, off, dt in fields}
    for k in ("x", "y", "z"):
        if k not in by:
            raise ValueError(f"PointCloud2 has no '{k}' field (fields: {sorted(by)})")
    names, formats, offsets = [], [], []
    for k in ("x", "y", "z", "intensity"):
        if k in by:
            off, dt = by[k]
            if dt not in POINTFIELD_DTYPE:
                raise ValueError(f"unsupported PointField datatype {dt} for {k}")
            names.append(k)
            formats.append(end + POINTFIELD_DTYPE[dt])
            offsets.append(off)
    dtype = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": point_step})
    arr = np.frombuffer(data, dtype=dtype, count=n_points)
    out = np.zeros((n_points, 4), np.float32)
    for j, k in enumerate(("x", "y", "z")):
        out[:, j] = arr[k]
    if "intensity" in names:
        out[:, 3] = arr["intensity"].astype(np.float32) * intensity_scale
    return out[np.isfinite(out).all(1)]


def xyzi_to_pointcloud2(points: np.ndarray) -> tuple[list[tuple[str, int, int]], int, bytes]:
    """(N, 4) float32 -> (fields, point_step, data) for a little-endian PointCloud2 (x, y, z, intensity FLOAT32)."""
    p = np.ascontiguousarray(points[:, :4], dtype="<f4")
    return [("x", 0, FLOAT32), ("y", 4, FLOAT32), ("z", 8, FLOAT32), ("intensity", 12, FLOAT32)], 16, p.tobytes()


def image_to_rgb(encoding: str, height: int, width: int, step: int, data: bytes) -> np.ndarray:
    """sensor_msgs/Image (rgb8 | bgr8 | mono8 | rgba8 | bgra8) -> (H, W, 3) uint8 RGB."""
    ch = {"rgb8": 3, "bgr8": 3, "mono8": 1, "rgba8": 4, "bgra8": 4}.get(encoding)
    if ch is None:
        raise ValueError(f"unsupported image encoding {encoding!r}")
    a = np.frombuffer(data, np.uint8, count=height * step).reshape(height, step)[:, :width * ch].reshape(height, width, ch)
    if encoding == "mono8":
        return np.repeat(a, 3, axis=2).copy()
    if encoding.startswith("bgr"):
        return a[..., [2, 1, 0]].copy()
    return a[..., :3].copy()


def box_corners(box: Sequence[float]) -> np.ndarray:
    """[x, y, z_center, l, w, h, yaw] -> (8, 3) corners: bottom 0-3, top 4-7 (same order as argus_bev.geometry.boxes)."""
    x, y, z, l, w, h, yaw = (float(v) for v in box)
    c, s = np.cos(yaw), np.sin(yaw)
    dx = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * l / 2
    dy = np.array([1, -1, -1, 1, 1, -1, -1, 1]) * w / 2
    dz = np.array([-1, -1, -1, -1, 1, 1, 1, 1]) * h / 2
    return np.stack([x + c * dx - s * dy, y + s * dx + c * dy, z + dz], 1)


def detection_markers(boxes: np.ndarray, scores: np.ndarray, min_score: float = 0.3) -> list[dict[str, Any]]:
    """One LINE_LIST spec per detection: {'id', 'points' (24, 3), 'color' (r, g, b, a), 'text', 'position'}."""
    out = []
    for i, (b, s) in enumerate(zip(boxes, scores)):
        if s < min_score:
            continue
        c = box_corners(b)
        pts = np.concatenate([c[[a, e]] for a, e in BOX_EDGES], 0)
        out.append({"id": i, "points": pts, "color": (1.0, float(1.0 - s), 0.0, 1.0), "text": f"{s:.2f}",
                    "position": (float(b[0]), float(b[1]), float(b[2] + b[5] / 2 + 0.3))})
    return out


def detections_json(frame_id: str, stamp: float, boxes: np.ndarray, scores: np.ndarray, sigma: np.ndarray | None,
                    components: Sequence[str], used: Sequence[str], latency_ms: float, model: str) -> str:
    d = {"frame_id": frame_id, "stamp": stamp, "model": model, "modalities_used": list(used),
         "latency_ms": round(float(latency_ms), 2), "box_format": "[x, y, z_center, l, w, h, yaw] in the LiDAR frame",
         "boxes": np.round(np.asarray(boxes, float), 4).tolist(), "scores": np.round(np.asarray(scores, float), 4).tolist()}
    if sigma is not None:
        d["sigma"] = {"components": list(components), "values": np.round(np.asarray(sigma, float), 4).tolist()}
    return json.dumps(d)
