"""ROS-free message conversions of the ROS 2 adapter (argus_bev/ros2/conversions.py)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from argus_bev.geometry.boxes import box_corners_lidar
from argus_bev.ros2.conversions import (box_corners, detection_markers, detections_json, image_to_rgb,
                                        pointcloud2_to_xyzi, xyzi_to_pointcloud2)


def test_pointcloud_roundtrip():
    p = np.random.default_rng(0).normal(size=(100, 4)).astype(np.float32)
    fields, step, data = xyzi_to_pointcloud2(p)
    np.testing.assert_array_equal(pointcloud2_to_xyzi(fields, step, data, len(p)), p)


def test_pointcloud_padding_bigendian_float64_and_scale():
    n = 5
    dt = np.dtype([("x", ">f8"), ("y", ">f8"), ("z", ">f8"), ("pad", "u1", (3,)), ("intensity", ">u2")])
    a = np.zeros(n, dt)
    a["x"], a["y"], a["z"], a["intensity"] = np.arange(n), 2.0, -1.0, 255
    fields = [("x", 0, 8), ("y", 8, 8), ("z", 16, 8), ("intensity", 27, 4)]
    out = pointcloud2_to_xyzi(fields, dt.itemsize, a.tobytes(), n, is_bigendian=True, intensity_scale=1 / 255)
    np.testing.assert_allclose(out, np.c_[np.arange(n), np.full(n, 2.0), np.full(n, -1.0), np.ones(n)])


def test_pointcloud_without_intensity_and_nan_rows():
    a = np.array([[1, 2, 3], [np.nan, 0, 0]], "<f4")
    out = pointcloud2_to_xyzi([("x", 0, 7), ("y", 4, 7), ("z", 8, 7)], 12, a.tobytes(), 2)
    np.testing.assert_array_equal(out, [[1, 2, 3, 0]])
    with pytest.raises(ValueError):
        pointcloud2_to_xyzi([("x", 0, 7), ("y", 4, 7)], 8, a[:, :2].tobytes(), 2)


@pytest.mark.parametrize("enc", ["rgb8", "bgr8", "mono8", "rgba8"])
def test_image_encodings(enc):
    rgb = np.random.default_rng(1).integers(0, 255, (4, 5, 3), dtype=np.uint8)
    if enc == "mono8":
        src, want = rgb[..., 0], np.repeat(rgb[..., :1], 3, 2)
    elif enc == "bgr8":
        src, want = rgb[..., ::-1], rgb
    elif enc == "rgba8":
        src, want = np.concatenate([rgb, np.full((4, 5, 1), 9, np.uint8)], 2), rgb
    else:
        src, want = rgb, rgb
    ch = 1 if src.ndim == 2 else src.shape[2]
    step = 5 * ch + 3                                            # row padding
    buf = np.zeros((4, step), np.uint8)
    buf[:, :5 * ch] = src.reshape(4, -1)
    np.testing.assert_array_equal(image_to_rgb(enc, 4, 5, step, buf.tobytes()), want)
    with pytest.raises(ValueError):
        image_to_rgb("yuv422", 4, 5, 10, buf.tobytes())


def test_corners_markers_json():
    b = np.array([[10.0, 2.0, -0.8, 4.0, 1.8, 1.5, 0.4], [20.0, -3.0, -0.7, 4.2, 1.9, 1.6, -1.0]])
    for i in range(2):
        np.testing.assert_allclose(box_corners(b[i]), box_corners_lidar(torch.from_numpy(b[i:i + 1]))[0].numpy(), atol=1e-12)
    m = detection_markers(b, np.array([0.9, 0.2]), 0.3)
    assert len(m) == 1 and m[0]["points"].shape == (24, 3) and m[0]["text"] == "0.90"
    d = json.loads(detections_json("f", 1.5, b, np.array([0.9, 0.2]), np.ones((2, 3)) * 0.1, ("x", "y", "z"), ("lidar",), 12.3, "m"))
    assert d["sigma"]["components"] == ["x", "y", "z"] and len(d["boxes"]) == 2
