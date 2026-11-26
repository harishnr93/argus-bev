from pathlib import Path

import numpy as np
import pytest
import torch

from argus_bev.datasets.kitti import (
    KittiFormatError, KittiFrame, KittiObjectDataset, discover_kitti, load_velodyne, make_split,
    parse_label_file, read_drive_mapping, read_split_file, validate_frame, write_split_file,
)
from tests.kitti_fixtures import write_frame

LABELS = (
    "Car 0.00 0 -1.58 587.0 173.3 614.1 200.1 1.65 1.67 3.64 -0.65 1.71 46.70 -1.59\n"
    "Pedestrian 0.00 1 0.21 423.2 173.7 433.5 224.0 1.72 0.42 0.46 -4.50 1.70 30.70 0.07\n"
    "DontCare -1 -1 -10 400.0 170.0 410.0 180.0 -1 -1 -1 -1000 -1000 -1000 -10\n"
)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    for fid in ("000000", "000001", "000002"):
        write_frame(tmp_path, fid, labels=LABELS)
    write_frame(tmp_path, "000003", skip=("image_3",))          # incomplete frame
    return tmp_path


def test_discovery_counts_and_complete_ids(root: Path) -> None:
    idx = discover_kitti(root)
    assert idx.summary()["image_3"] == 3 and idx.summary()["velodyne"] == 4
    assert idx.complete_ids(["velodyne", "image_2", "image_3"]) == ["000000", "000001", "000002"]
    with pytest.raises(FileNotFoundError):
        discover_kitti(root / "nope")


def test_dataset_reports_missing_requested_frames(root: Path) -> None:
    ds = KittiObjectDataset(root, frame_ids=["000001", "000003", "000009"], require=("velodyne", "image_3"))
    assert ds.frame_ids == ["000001"] and ds.missing == ["000003", "000009"]
    assert len(KittiObjectDataset(root, require=("velodyne",))) == 4


def test_lazy_loading_reads_nothing_until_accessed(root: Path) -> None:
    (root / "training/velodyne/000002.bin").write_bytes(b"\x00" * 7)   # corrupt, but not read yet
    ds = KittiObjectDataset(root)
    frame = ds.frame("000002")                                          # no error: nothing read
    assert "_velodyne" not in frame.__dict__
    with pytest.raises(KittiFormatError, match="multiple of 16"):
        _ = frame.points
    good = ds.frame("000000")
    assert good.points is good.points                                   # cached after first read


def test_frame_contents(root: Path) -> None:
    f = KittiFrame("000000", root)
    assert f.points.shape == (2, 4) and f.points.dtype == np.float32
    assert f.image_left.shape == (370, 1224, 3) and f.image_left[0, 0].tolist() == [200, 0, 0]   # RGB order
    assert [o.cls for o in f.objects] == ["Car", "Pedestrian", "DontCare"]
    assert [o.cls for o in f.annotated_objects()] == ["Car", "Pedestrian"]
    boxes, names = f.boxes_lidar()
    assert boxes.shape == (2, 7) and names == ["Car", "Pedestrian"]
    assert boxes[0, 0].item() == pytest.approx(46.70 + 0.33, abs=0.15)      # z_cam 46.7 -> ~47 m ahead
    assert boxes[0, 3:6].tolist() == pytest.approx([3.64, 1.67, 1.65])      # (l, w, h) reordered from (h, w, l)
    assert KittiFrame("000000", root).boxes_lidar(classes=("Cyclist",))[0].shape == (0, 7)


def test_velodyne_edge_cases(tmp_path: Path) -> None:
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    pts, dropped = load_velodyne(empty)
    assert pts.shape == (0, 4) and dropped == 0
    bad = np.array([[1, 2, 3, 0.5], [np.nan, 0, 0, 0], [4, 5, np.inf, 0]], np.float32)
    bad.tofile(tmp_path / "nan.bin")
    pts, dropped = load_velodyne(tmp_path / "nan.bin")
    assert pts.tolist() == [[1, 2, 3, 0.5]] and dropped == 2
    (tmp_path / "odd.bin").write_bytes(b"\x00" * 20)
    with pytest.raises(KittiFormatError):
        load_velodyne(tmp_path / "odd.bin")


def test_label_parsing(tmp_path: Path) -> None:
    p = tmp_path / "l.txt"
    p.write_text("Car 0.5 2 1.0 1 2 3 4 1.5 1.6 4.0 1.0 1.7 20.0 0.3 0.87\n\n")
    (o,) = parse_label_file(p)
    assert o.cls == "Car" and o.occluded == 2 and o.score == pytest.approx(0.87)
    assert o.box_camera() == pytest.approx([1.0, 1.7, 20.0, 1.5, 1.6, 4.0, 0.3])
    p.write_text("")
    assert parse_label_file(p) == []
    p.write_text("Car 1 2 3\n")
    with pytest.raises(KittiFormatError, match="15 or 16"):
        parse_label_file(p)


def test_validate_frame(root: Path, tmp_path: Path) -> None:
    assert validate_frame(KittiFrame("000000", root))["ok"]
    write_frame(tmp_path / "b", "000000", points=np.zeros((0, 4), np.float32), right_hw=(371, 1224))
    rep = validate_frame(KittiFrame("000000", tmp_path / "b"))
    assert not rep["ok"]
    assert any("empty point cloud" in e for e in rep["errors"]) and any("sizes differ" in e for e in rep["errors"])


def test_testing_split_has_no_labels(tmp_path: Path) -> None:
    write_frame(tmp_path, "000000", split="testing")
    f = KittiFrame("000000", tmp_path, split="testing")
    assert f.objects == [] and validate_frame(f)["ok"]


def test_random_split_is_deterministic_and_disjoint() -> None:
    ids = [f"{i:06d}" for i in range(100)]
    a = make_split(ids, 0.3, seed=1)
    assert a == make_split(ids, 0.3, seed=1)
    assert a != make_split(ids, 0.3, seed=2)
    train, val = a
    assert len(val) == 30 and not set(train) & set(val) and sorted(train + val) == ids


def test_group_split_keeps_drives_together() -> None:
    ids = [f"{i:06d}" for i in range(60)]
    groups = {i: f"drive_{int(i) // 7}" for i in ids}
    train, val = make_split(ids, 0.5, seed=0, groups=groups)
    assert not {groups[i] for i in train} & {groups[i] for i in val}
    assert len(val) >= 30 and sorted(train + val) == ids
    with pytest.raises(KeyError):
        make_split(ids + ["999999"], 0.5, 0, groups)
    with pytest.raises(ValueError):
        make_split(ids, 1.0)


def test_split_files_and_drive_mapping(tmp_path: Path) -> None:
    assert read_split_file(write_split_file(["000001", "000002"], tmp_path / "s.txt")) == ["000001", "000002"]
    m = tmp_path / "devkit/mapping"
    m.mkdir(parents=True)
    (m / "train_mapping.txt").write_text("2011_09_26 drive_A 0000000001\n2011_09_26 drive_B 0000000002\n")
    (m / "train_rand.txt").write_text("2,1\n")
    assert read_drive_mapping(tmp_path / "devkit") == {"000000": "drive_B", "000001": "drive_A"}
