"""STF (Seeing Through Fog) adapter: split-zip reader, tf tree, calibration, labels, bit depth."""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from argus_bev.calibration.stf import StfCalibration, StfCalibrationError, TfTree, quaternion_to_matrix
from argus_bev.datasets.split_zip import SplitZip, SplitZipError, safe_member_path
from argus_bev.datasets.stf import (StfFormatError, StfFrame, load_image_any_depth, load_stf_lidar, load_thermal,
                                    parse_stf_label_file, read_stf_split, stf_boxes_camera)
from argus_bev.geometry.boxes import box_corners_lidar, points_in_boxes_lidar
from argus_bev.geometry.transforms import transform_points

# synthetic tf tree in the STF calib_tf_tree_full.json format (made-up values, no dataset content)
TF = [
    {"header": {"frame_id": "body"}, "child_frame_id": "lidar_hdl64_s3_roof", "transform": {
        "translation": {"x": 1.40, "y": 0.0, "z": 1.30},
        "rotation": {"x": 0.0, "y": -0.007, "z": -0.004, "w": 0.9999674994718578}}},
    {"header": {"frame_id": "body"}, "child_frame_id": "cam_stereo_left_optical", "transform": {
        "translation": {"x": 2.10, "y": 0.10, "z": 0.90},
        "rotation": {"x": -0.49799751001867487, "y": 0.4989975050187124, "z": -0.5009974950187873, "w": 0.5019974900188249}}},
    {"header": {"frame_id": "cam_stereo_left_optical"}, "child_frame_id": "cam_stereo_right_optical", "transform": {
        "translation": {"x": 0.0, "y": 0.0, "z": 0.0}, "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}}},
    {"header": {"frame_id": "base_link"}, "child_frame_id": "body", "transform": {
        "translation": {"x": 0.0, "y": 0.0, "z": 0.35}, "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}}},
    {"header": {"frame_id": "body"}, "child_frame_id": "fir_axis_roof_optical", "transform": {
        "translation": {"x": 1.60, "y": 0.25, "z": 1.25},
        "rotation": {"x": 0.5, "y": -0.4999999999999999, "z": 0.5, "w": -0.5000000000000001}}},
]
F, CX, CY, TX = 2350.0, 990.0, 510.0, -470.0


def cam_info(frame: str, tx: float) -> dict:
    return {"P": [F, 0, CX, tx, 0, F, CY, 0, 0, 0, 1, 0], "K": [2600.0, 0, 965.0, 0, 2600.0, 510.0, 0, 0, 1],
            "D": [-0.5, 0, 0, 0, 0], "width": 1920, "height": 1024, "header": {"frame_id": frame}}


@pytest.fixture
def stf_root(tmp_path: Path) -> Path:
    (tmp_path / "calib_tf_tree_full.json").write_text(json.dumps(TF))
    (tmp_path / "calib_cam_stereo_left.json").write_text(json.dumps(cam_info("cam_stereo_left_optical", 0.0)))
    (tmp_path / "calib_cam_stereo_right.json").write_text(json.dumps(cam_info("cam_stereo_right_optical", TX)))
    return tmp_path


# ------------------------------------------------------------------ split zip
def build_split_zip(dest: Path, members: dict[str, bytes], part_size: int, deflate: bool = True) -> Path:
    """Write a spanned zip (name.z01.. + name.zip) the way Info-ZIP ``zip -s`` lays it out."""
    stream, entries = bytearray(b"PK\x07\x08"), []
    for name, data in members.items():
        comp = data
        if deflate:
            c = zlib.compressobj(6, zlib.DEFLATED, -15)
            comp = c.compress(data) + c.flush()
        crc, method, nb = zlib.crc32(data) & 0xFFFFFFFF, 8 if deflate else 0, name.encode()
        entries.append((nb, method, crc, len(comp), len(data), len(stream)))
        stream += struct.pack("<IHHHHHIIIHH", 0x04034B50, 20, 0, method, 0, 0, crc, len(comp), len(data), len(nb), 0)
        stream += nb + comp
    # cut data region into parts; central directory goes in the final part
    cuts = list(range(0, len(stream), part_size)) + [len(stream)]
    parts = [bytes(stream[a:b]) for a, b in zip(cuts[:-1], cuts[1:])]
    starts = cuts[:-1]
    last = len(parts)
    cd = bytearray()
    for nb, method, crc, csize, usize, gpos in entries:
        disk = max(i for i, s in enumerate(starts) if s <= gpos)
        cd += struct.pack("<IHHHHHHIIIHHHHHII", 0x02014B50, 20, 20, 0, method, 0, 0, crc, csize, usize,
                          len(nb), 0, 0, disk, 0, 0, gpos - starts[disk]) + nb
    eocd = struct.pack("<IHHHHIIH", 0x06054B50, last, last, len(entries), len(entries), len(cd), 0, 0)
    paths = []
    for i, p in enumerate(parts, 1):
        path = dest / f"arch.z{i:02d}"
        path.write_bytes(p)
        paths.append(path)
    final = dest / "arch.zip"
    final.write_bytes(bytes(cd) + eocd)
    return final


@pytest.mark.parametrize("deflate", [True, False])
def test_split_zip_roundtrip_across_part_boundaries(tmp_path: Path, deflate: bool) -> None:
    rng = np.random.default_rng(0)
    members = {f"lidar/{i:05d}.bin": rng.integers(0, 255, 3000 + 517 * i, dtype=np.uint8).tobytes() for i in range(7)}
    members["labels/a.txt"] = b"PassengerCar 0 0 0\n" * 50
    z = build_split_zip(tmp_path, members, part_size=4096, deflate=deflate)
    with SplitZip(z) as sz:
        assert len(sz.parts) > 3
        got = {m.name: sz.read(m) for m in sz.files()}
    assert got == members


def test_split_zip_detects_corruption_and_missing_parts(tmp_path: Path) -> None:
    z = build_split_zip(tmp_path, {"a.bin": bytes(range(256)) * 40}, part_size=2000, deflate=False)
    p = tmp_path / "arch.z02"
    b = bytearray(p.read_bytes()); b[10] ^= 0xFF; p.write_bytes(bytes(b))
    with SplitZip(z) as sz, pytest.raises(SplitZipError, match="CRC"):
        sz.read(next(sz.files()))
    p.unlink()
    with pytest.raises(SplitZipError, match="missing part"):
        SplitZip(z)


def test_safe_member_path_rejects_zip_slip(tmp_path: Path) -> None:
    assert safe_member_path(tmp_path, "a/b.bin") == tmp_path / "a" / "b.bin"
    for bad in ("../x", "/etc/passwd", "a/../../x"):
        with pytest.raises(SplitZipError):
            safe_member_path(tmp_path, bad)


# ------------------------------------------------------------------ calibration
def test_quaternion_normalisation_and_tf_chaining() -> None:
    R1 = quaternion_to_matrix(0.1, 0.2, 0.3, 0.9)
    R2 = quaternion_to_matrix(0.1 * 57.3, 0.2 * 57.3, 0.3 * 57.3, 0.9 * 57.3)   # official reader's scaling
    assert torch.allclose(R1, R2) and torch.allclose(R1 @ R1.T, torch.eye(3, dtype=torch.float64), atol=1e-12)
    tf = TfTree(TF)
    T = tf.T("cam_stereo_left_optical", "lidar_hdl64_s3_roof")
    T_inv = tf.T("lidar_hdl64_s3_roof", "cam_stereo_left_optical")
    assert torch.allclose(T @ T_inv, torch.eye(4, dtype=torch.float64), atol=1e-12)
    # chaining through base_link gives the same as directly through body
    assert torch.allclose(tf.T("base_link", "lidar_hdl64_s3_roof"),
                          tf.T("base_link", "body") @ tf.T("body", "lidar_hdl64_s3_roof"), atol=1e-12)
    with pytest.raises(StfCalibrationError):
        tf.T("body", "nonexistent")


def test_calibration_consistency(stf_root: Path) -> None:
    c = StfCalibration.from_dir(stf_root)
    assert all(ok for ok, _ in c.checks().values()), c.checks()
    assert abs(c.baseline - 470.0 / 2350.0) < 1e-9
    # LiDAR forward (+x) maps to camera +z, LiDAR left (+y) to camera -x, LiDAR up (+z) to camera -y
    R = c.T_cam_from_lidar[:3, :3]
    assert R[2, 0] > 0.99 and R[0, 1] < -0.99 and R[1, 2] < -0.99
    # a point 20 m ahead of the LiDAR projects near the principal point and at the same row in both images
    p_cam = transform_points(c.T_cam_from_lidar, torch.tensor([[20.0, 0.0, 0.0]], dtype=torch.float64))
    uvw2 = c.P2 @ torch.cat([p_cam, torch.ones(1, 1, dtype=torch.float64)], 1).T
    uvw3 = c.P3 @ torch.cat([p_cam, torch.ones(1, 1, dtype=torch.float64)], 1).T
    u2, v2 = (uvw2[:2] / uvw2[2]).flatten().tolist()
    u3, v3 = (uvw3[:2] / uvw3[2]).flatten().tolist()
    assert abs(v2 - v3) < 1e-9 and u2 > u3                    # rectified: same row, positive disparity
    assert abs((u2 - u3) - F * c.baseline / float(p_cam[0, 2])) < 1e-6
    # thermal camera: only a nominal pose, distinct from the RGB camera
    assert not torch.allclose(c.T_body_from_fir_nominal, c.T_body_from_cam, atol=1e-2)


def test_missing_calibration_file_raises(stf_root: Path) -> None:
    (stf_root / "calib_cam_stereo_right.json").unlink()
    with pytest.raises(StfCalibrationError, match="missing"):
        StfCalibration.from_dir(stf_root)


# ------------------------------------------------------------------ labels, LiDAR, images
# synthetic label lines in the STF label format (made-up values)
CAR = ("PassengerCar 0.00 0 -1 840.00 570.00 915.00 630.00 1.50 1.80 4.00 -2.70 2.75 55.00 -1.650 0.000 0.000 "
       "-0.080 1.00 0.0000000000 0.0000000000 -0.0400000000 0.9991996797 True True True False")
DC = ("DontCare 0.00 -1 -1 750.00 570.00 768.00 612.00 -1.00 -1.00 -1.00 -1000.00 -1000.00 -1000.00 -1.000 "
      "-1.000 -1.000 -1.000 1.00 -1000.0 -1000.0 -1000.0 -1000.0 False False False False")


def test_label_parsing(tmp_path: Path) -> None:
    f = tmp_path / "x.txt"
    f.write_text(CAR + "\n" + DC + "\n\n")
    objs = parse_stf_label_file(f)
    assert len(objs) == 2 and objs[0].is_box and not objs[1].is_box
    o = objs[0]
    assert o.hwl == (1.50, 1.80, 4.00) and o.location == (-2.70, 2.75, 55.00) and o.orient3d == -1.650
    assert o.visible == {"rgb": True, "gated": True, "lidar": True, "radar": False}
    f.write_text(CAR.rsplit(" ", 1)[0])
    with pytest.raises(StfFormatError, match="27"):
        parse_stf_label_file(f)


def test_label_box_to_lidar_contains_synthetic_object(stf_root: Path, tmp_path: Path) -> None:
    """A label converted to the LiDAR frame encloses points sampled inside the same box in camera coords."""
    (stf_root / "cam_left_labels_TMP").mkdir()
    (stf_root / "cam_left_labels_TMP" / "r_00001.txt").write_text(CAR + "\n" + DC)
    fr = StfFrame("r_00001", stf_root)
    boxes, cls = fr.boxes_lidar()
    assert cls == ["PassengerCar"] and boxes.shape == (1, 7)
    # bottom centre in camera -> centre_lidar; box height up in LiDAR z
    c = fr.calib
    bottom_l = transform_points(torch.linalg.inv(c.T_cam_from_lidar), torch.tensor([[-2.70, 2.75, 55.00]], dtype=torch.float64))
    assert torch.allclose(boxes[0, :2], bottom_l[0, :2], atol=0.05)
    assert abs(float(boxes[0, 2] - bottom_l[0, 2]) - 0.75) < 0.05
    corners = box_corners_lidar(boxes)[0]
    inner = corners.mean(0, keepdim=True) + 0.9 * (corners - corners.mean(0, keepdim=True))
    assert points_in_boxes_lidar(inner.float(), boxes.float()).all()
    assert stf_boxes_camera([]).shape == (0, 7)


def test_lidar_reader_drops_ring_and_nonfinite(tmp_path: Path) -> None:
    pts = np.arange(25, dtype=np.float32).reshape(5, 5)
    pts[2, 1] = np.nan
    pts.tofile(tmp_path / "a.bin")
    out, dropped = load_stf_lidar(tmp_path / "a.bin")
    assert out.shape == (4, 4) and dropped == 1 and out[0].tolist() == [0, 1, 2, 3]
    np.arange(7, dtype=np.float32).tofile(tmp_path / "b.bin")
    with pytest.raises(StfFormatError):
        load_stf_lidar(tmp_path / "b.bin")


@pytest.mark.parametrize("dtype,ch", [(np.uint16, 1), (np.uint8, 1), (np.uint8, 3)])
def test_image_bit_depth_preserved(tmp_path: Path, dtype, ch: int) -> None:
    rng = np.random.default_rng(1)
    hi = np.iinfo(dtype).max
    img = rng.integers(0, hi, (12, 16) if ch == 1 else (12, 16, 3), dtype=dtype)
    img[0, 0] = hi                                         # full range survives
    cv2.imwrite(str(tmp_path / "t.png"), img if ch == 1 else img[..., ::-1])
    out = load_image_any_depth(tmp_path / "t.png")
    assert out.dtype == dtype and np.array_equal(out, img)


def test_split_file_parsing(tmp_path: Path) -> None:
    f = tmp_path / "s.txt"
    f.write_text("2019-09-11_18-41-27,02580\n2018-12-13_15-39-55,02300\n\n")
    assert read_stf_split(f) == ["2019-09-11_18-41-27_02580", "2018-12-13_15-39-55_02300"]


def test_thermal_grey_tiff_collapsed_and_palette_rejected(tmp_path: Path) -> None:
    g = np.random.default_rng(2).integers(0, 255, (48, 64), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "g.tiff"), np.dstack([g, g, g]))
    out = load_thermal(tmp_path / "g.tiff")
    assert out.shape == (48, 64) and out.dtype == np.uint8 and np.array_equal(out, g)
    g16 = (g.astype(np.uint16) * 257)
    cv2.imwrite(str(tmp_path / "g16.tiff"), g16)
    assert load_thermal(tmp_path / "g16.tiff").dtype == np.uint16        # 16-bit radiometric data kept
    col = np.dstack([g, 255 - g, g])
    cv2.imwrite(str(tmp_path / "c.tiff"), col)
    with pytest.raises(StfFormatError, match="palette"):
        load_thermal(tmp_path / "c.tiff")
