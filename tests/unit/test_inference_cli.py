"""Phase 12 inference package pieces that need no checkpoint or dataset."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from argus_bev.cli import build_parser
from argus_bev.inference.engine import (InferenceEngine, MemoryFrame, UnsupportedModalities, _remove_modality,
                                        condition_for_drop)
from argus_bev.inference.sequence import drive_sequences, read_mapping, select_drive
from argus_bev.utils.device import resolve_amp


def fake_engine(modalities):
    e = InferenceEngine.__new__(InferenceEngine)
    e.modalities, e.cfg = tuple(modalities), {"experiment": {"name": "m"}}
    return e


def test_resolve_modalities():
    e = fake_engine(["lidar", "rgb", "depth"])
    assert e.resolve_modalities(None) == (("lidar", "rgb", "depth"), [])
    used, notes = e.resolve_modalities(["lidar", "depth", "thermal"])
    assert used == ("lidar", "depth")
    assert any("thermal available but not used" in n for n in notes) and any("rgb not available" in n for n in notes)
    with pytest.raises(UnsupportedModalities):
        e.resolve_modalities(["rgb", "depth"])
    with pytest.raises(UnsupportedModalities):
        e.resolve_modalities(["lidar", "radar"])


def test_remove_modality_zeroes_data_and_presence():
    s = {"presence": torch.ones(3), "image": torch.ones(3, 4, 4, dtype=torch.uint8), "depth": torch.ones(4, 4),
         "valid": torch.ones(4, 4, dtype=torch.bool), "confidence": torch.ones(4, 4)}
    _remove_modality(s, "rgb")
    _remove_modality(s, "depth")
    assert s["presence"].tolist() == [1, 0, 0]
    assert not s["image"].any() and not s["depth"].any() and not s["valid"].any() and not s["confidence"].any()
    with pytest.raises(UnsupportedModalities):
        _remove_modality(s, "lidar")


def test_condition_for_drop():
    assert [condition_for_drop(m) for m in ("rgb", "depth", "camera", "lidar", "thermal")] == \
        ["rgb_drop", "depth_drop", "camera_drop", "lidar_drop", "thermal_drop"]
    with pytest.raises(ValueError):
        condition_for_drop("radar")


def test_sequence_ordering(tmp_path):
    d = tmp_path / "mapping"
    d.mkdir()
    rows = ["2011_09_26 drive_a 0000000005", "2011_09_26 drive_a 0000000001", "2011_09_26 drive_b 0000000003",
            "2011_09_26 drive_a 0000000009"]
    (d / "train_mapping.txt").write_text("\n".join(rows) + "\n")
    (d / "train_rand.txt").write_text("2,4,1,3\n")         # frame 0 -> row 2, frame 1 -> row 4, ...
    mp = read_mapping(tmp_path)
    assert mp["000000"] == ("2011_09_26", "drive_a", 1)
    seqs = drive_sequences(tmp_path)
    assert seqs["drive_a"] == ["000000", "000002", "000001"]          # raw frames 1, 5, 9
    assert drive_sequences(tmp_path, ["000001", "000002"])["drive_a"] == ["000002", "000001"]
    assert select_drive(seqs, "auto", 2) == ("drive_a", ["000000", "000002"])
    assert select_drive(seqs, "drive_b", 5)[1] == ["000003"]
    with pytest.raises(KeyError):
        select_drive(seqs, "drive_z", 1)


def test_memory_frame_interface():
    f = MemoryFrame("x", np.zeros((3, 4), np.float32), calib=None)
    assert f.has("velodyne") and not f.has("label_2") and not f.has("image_2")
    b, n = f.boxes_lidar()
    assert b.shape == (0, 7) and n == []


def test_resolve_amp_cpu_and_explicit():
    cpu = torch.device("cpu")
    assert resolve_amp("auto", cpu)[0] is False
    assert resolve_amp(True, cpu)[0] is False
    assert resolve_amp(False, cpu)[1]["resolved"] is False


def test_cli_parser():
    p = build_parser()
    a = p.parse_args(["infer", "--frames", "000008", "--available", "lidar,depth", "--drop", "camera", "--viz"])
    assert a.frames == ["000008"] and a.available == "lidar,depth" and a.drop == "camera" and a.export == ["kitti", "json"]
    a = p.parse_args(["sequence", "--gif"])
    assert a.gif is True and a.drive == "auto"
    a = p.parse_args(["degrade", "--frame", "000008", "--conditions", "clean", "rgb_dark:3"])
    assert a.conditions == ["clean", "rgb_dark:3"]
    assert p.parse_args(["check"]).func.__name__ == "cmd_check"


def test_cli_condition_conflict():
    from argus_bev.cli import _condition
    assert _condition(SimpleNamespace(drop="camera", condition="clean")) == "camera_drop"
    with pytest.raises(SystemExit):
        _condition(SimpleNamespace(drop="rgb", condition="rgb_dark:3"))
