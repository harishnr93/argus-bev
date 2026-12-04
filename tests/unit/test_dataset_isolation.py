"""Phase 12: several datasets share KITTI-style frame ids (KITTI, py123d exports) - nothing may mix them.

Regression tests for two bugs found while adding Argoverse 2:
  * inference on another dataset root silently read the checkpoint's KITTI camera cache for equal frame ids;
  * scripts/validate_kitti.py --root <other dataset> rewrote configs/splits/kitti_drive_seed42_*.txt.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

from argus_bev.inference.engine import cache_belongs_to, find_cache_for_root
from argus_bev.inference.features_online import OnlineFeatureCache

REPO = Path(__file__).resolve().parents[2]


def make_cache(d: Path, spec_hash: str = "abc", dataset_root: Path | None = None) -> Path:
    d.mkdir(parents=True)
    m = {"spec": {}, "spec_hash": spec_hash, "layout": None, "frames": {}}
    if dataset_root is not None:
        m["dataset_root"] = str(dataset_root)
    (d / "manifest.json").write_text(json.dumps(m))
    return d


def test_cache_root_matching(tmp_path):
    kitti, av2 = tmp_path / "kitti" / "object", tmp_path / "av2" / "object"
    kitti.mkdir(parents=True)
    av2.mkdir(parents=True)
    k_cache = make_cache(tmp_path / "kitti" / "cache" / "features" / "k")          # old cache: no dataset_root
    a_cache = make_cache(tmp_path / "av2" / "cache" / "features" / "a", dataset_root=av2)
    assert cache_belongs_to(k_cache, kitti) and not cache_belongs_to(k_cache, av2)
    assert cache_belongs_to(a_cache, av2) and not cache_belongs_to(a_cache, kitti)
    # manifest root wins over the directory layout
    moved = make_cache(tmp_path / "kitti" / "cache" / "features" / "moved", dataset_root=av2)
    assert not cache_belongs_to(moved, kitti)
    assert find_cache_for_root(av2, "abc") == a_cache
    assert find_cache_for_root(av2, "other_spec") is None
    assert find_cache_for_root(tmp_path / "none" / "object", "abc") is None


class _Base:
    manifest = {"spec": {}}
    dir = Path(".")

    def has(self, fid):
        return True

    def load(self, fid):
        return {"src": np.array(["cache"])}


def test_online_cache_ignores_foreign_cache(monkeypatch):
    c = OnlineFeatureCache(_Base(), make_frame=lambda f: f, trust_base=False)

    class Ex:
        def process(self, frame):
            return {"src": np.array(["online"])}, None, None

    monkeypatch.setattr(c, "extractor", lambda: Ex())
    assert c.load("000123")["src"][0] == "online" and c.online_frames == ["000123"]
    assert OnlineFeatureCache(_Base(), make_frame=lambda f: f).load("000123")["src"][0] == "cache"


def test_validate_kitti_never_overwrites_a_different_split(tmp_path):
    spec = importlib.util.spec_from_file_location("validate_kitti", REPO / "scripts" / "validate_kitti.py")
    vk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vk)
    root = tmp_path / "object"
    (root / "devkit" / "mapping").mkdir(parents=True)
    ids = [f"{i:06d}" for i in range(6)]
    (root / "devkit" / "mapping" / "train_mapping.txt").write_text(
        "".join(f"2011_09_26 drive_{i // 2} {i:010d}\n" for i in range(6)))
    (root / "devkit" / "mapping" / "train_rand.txt").write_text(",".join(str(i + 1) for i in range(6)) + "\n")
    out = tmp_path / "splits"
    out.mkdir()
    existing = out / "kitti_drive_seed42_val.txt"
    existing.write_text("999999\n")
    r = vk.check_splits(root, ids, 42, 0.5, out)
    assert existing.read_text() == "999999\n" and r["existing_differs_not_overwritten"] and r["pass"]
    vk.check_splits(root, ids, 42, 0.5, out, overwrite=True)
    assert existing.read_text() != "999999\n"


def test_validate_kitti_check_only_writes_nothing(tmp_path):
    spec = importlib.util.spec_from_file_location("validate_kitti", REPO / "scripts" / "validate_kitti.py")
    vk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vk)
    root = tmp_path / "object"
    (root / "devkit" / "mapping").mkdir(parents=True)
    ids = [f"{i:06d}" for i in range(6)]
    (root / "devkit" / "mapping" / "train_mapping.txt").write_text(
        "".join(f"2011_09_26 drive_{i // 2} {i:010d}\n" for i in range(6)))
    (root / "devkit" / "mapping" / "train_rand.txt").write_text(",".join(str(i + 1) for i in range(6)) + "\n")
    out = tmp_path / "splits"
    out.mkdir()
    r = vk.check_splits(root, ids, 42, 0.5, out, write=False)
    assert r["pass"] and r["written"] == [] and r["files"] == [] and not any(out.iterdir())
