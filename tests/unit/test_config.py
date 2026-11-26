from pathlib import Path

import pytest
import yaml

from argus_bev.utils.config import (
    ConfigError, deep_merge, get_by_path, load_config, save_config, set_by_path,
)


def test_base_config_loads_and_validates(repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs/base.yaml")
    assert cfg["bev"]["resolution"] == pytest.approx(0.32)
    assert cfg["runtime"]["batch_size"] == 1


def test_inheritance_and_override(repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs/experiments/smoke.yaml", overrides=["bev.channels=32"])
    assert cfg["experiment"]["name"] == "smoke"          # from child
    assert cfg["experiment"]["seed"] == 42               # inherited
    assert cfg["runtime"]["num_workers"] == 0            # child overrides base
    assert cfg["bev"]["channels"] == 32                  # CLI override parsed as int


def test_deep_merge_does_not_mutate_inputs() -> None:
    base = {"a": {"b": 1, "c": 2}}
    out = deep_merge(base, {"a": {"b": 5}})
    assert out == {"a": {"b": 5, "c": 2}} and base == {"a": {"b": 1, "c": 2}}


def test_dotted_access() -> None:
    cfg: dict = {}
    set_by_path(cfg, "x.y.z", 3)
    assert get_by_path(cfg, "x.y.z") == 3
    assert get_by_path(cfg, "x.missing", None) is None
    with pytest.raises(KeyError):
        get_by_path(cfg, "x.missing")


def test_circular_base_detected(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("_base_: b.yaml\n")
    (tmp_path / "b.yaml").write_text("_base_: a.yaml\n")
    with pytest.raises(ConfigError, match="Circular"):
        load_config(tmp_path / "a.yaml", validate=False)


@pytest.mark.parametrize("override, match", [
    ("bev.resolution=0.33", "multiple of resolution"),
    ("runtime.device=tpu", "runtime.device"),
    ("bev.x_range=[10, 0]", "max > min"),
    ("runtime.batch_size=0", "batch_size"),
])
def test_validation_rejects_bad_values(repo_root: Path, override: str, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        load_config(repo_root / "configs/base.yaml", overrides=[override])


def test_malformed_override(repo_root: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(repo_root / "configs/base.yaml", overrides=["no_equals_sign"])


def test_save_roundtrip(repo_root: Path, tmp_path: Path) -> None:
    cfg = load_config(repo_root / "configs/base.yaml")
    out = save_config(cfg, tmp_path / "resolved.yaml")
    assert yaml.safe_load(out.read_text()) == cfg


@pytest.mark.parametrize("override, match", [
    ("runtime.vram_budget_mb=0", "vram_budget_mb"),
    ("training.grad_accumulation_steps=0", "grad_accumulation_steps"),
    ("fusion.num_heads=5", "divisible"),
])
def test_validation_of_4gb_defaults(repo_root: Path, override: str, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        load_config(repo_root / "configs/base.yaml", overrides=[override])


def test_conservative_defaults(repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs/base.yaml")
    assert cfg["runtime"]["batch_size"] == 1
    assert cfg["runtime"]["vram_budget_mb"] <= 3300
    assert cfg["runtime"]["amp"] is False            # measured: FP16 slower than FP32 on this GPU
    assert cfg["runtime"]["pin_memory"] is False


def test_benchmark_config_resolutions_are_valid(repo_root: Path) -> None:
    from argus_bev.geometry.bev_grid import BEVGrid
    cfg = load_config(repo_root / "configs/benchmark/gpu.yaml")
    for res in cfg["benchmark"]["resolutions"]:
        BEVGrid.from_config({**cfg["bev"], "resolution": res})   # raises if not a divisor
