"""YAML configuration loading with `_base_` inheritance, dotted overrides and validation."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

BASE_KEY = "_base_"


class ConfigError(ValueError):
    """Raised when a configuration file is malformed or fails validation."""


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``.

    Mappings are merged key by key; any other value in ``override`` replaces the base value.
    """
    merged: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: str | Path, overrides: Iterable[str] = (), validate: bool = True) -> dict[str, Any]:
    """Load a YAML config, resolve ``_base_`` chains (relative to the file) and apply overrides.

    Args:
        path: Path to the YAML file.
        overrides: Strings of the form ``"section.key=value"``; values are parsed as YAML.
        validate: Run :func:`validate_config` on the result.
    """
    cfg = _load_recursive(Path(path).resolve(), seen=())
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise ConfigError(f"Override must look like 'a.b=value', got {item!r}")
        set_by_path(cfg, key.strip(), yaml.safe_load(raw))
    if validate:
        validate_config(cfg)
    return cfg


def _load_recursive(path: Path, seen: tuple[Path, ...]) -> dict[str, Any]:
    if path in seen:
        chain = " -> ".join(str(p) for p in (*seen, path))
        raise ConfigError(f"Circular _base_ inheritance: {chain}")
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"Top level of {path} must be a mapping")
    bases = data.pop(BASE_KEY, [])
    if isinstance(bases, str):
        bases = [bases]
    merged: dict[str, Any] = {}
    for base in bases:
        merged = deep_merge(merged, _load_recursive((path.parent / base).resolve(), (*seen, path)))
    return deep_merge(merged, data)


def get_by_path(cfg: Mapping[str, Any], dotted: str, default: Any = ...) -> Any:
    """Return ``cfg["a"]["b"]`` for ``dotted="a.b"``; raise KeyError unless ``default`` is given."""
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            if default is ...:
                raise KeyError(dotted)
            return default
        node = node[part]
    return node


def set_by_path(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    """Set ``cfg["a"]["b"] = value`` for ``dotted="a.b"``, creating intermediate mappings."""
    parts = dotted.split(".")
    node = cfg
    for part in parts[:-1]:
        child = node.get(part)
        if not isinstance(child, dict):
            child = {}
            node[part] = child
        node = child
    node[parts[-1]] = value


def save_config(cfg: Mapping[str, Any], path: str | Path) -> Path:
    """Write a resolved config to YAML (used to store config next to checkpoints/results)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(dict(cfg), fh, sort_keys=False)
    return out


def validate_config(cfg: Mapping[str, Any]) -> None:
    """Check the keys and invariants every ARGUS-BEV experiment relies on."""
    required = [
        "experiment.name", "experiment.seed", "runtime.device", "runtime.batch_size",
        "bev.x_range", "bev.y_range", "bev.z_range", "bev.resolution", "bev.channels",
    ]
    missing = [k for k in required if get_by_path(cfg, k, None) is None]
    if missing:
        raise ConfigError(f"Missing required config keys: {missing}")

    device = get_by_path(cfg, "runtime.device")
    if device not in {"auto", "cuda", "cpu"}:
        raise ConfigError(f"runtime.device must be auto|cuda|cpu, got {device!r}")
    if int(get_by_path(cfg, "runtime.batch_size")) < 1:
        raise ConfigError("runtime.batch_size must be >= 1")
    amp_dtype = get_by_path(cfg, "runtime.amp_dtype", "float16")
    if amp_dtype not in {"float16", "bfloat16"}:
        raise ConfigError(f"runtime.amp_dtype must be float16|bfloat16, got {amp_dtype!r}")

    budget = get_by_path(cfg, "runtime.vram_budget_mb", None)
    if budget is not None and float(budget) <= 0:
        raise ConfigError("runtime.vram_budget_mb must be positive")
    accum = get_by_path(cfg, "training.grad_accumulation_steps", 1)
    if int(accum) < 1:
        raise ConfigError("training.grad_accumulation_steps must be >= 1")
    window = get_by_path(cfg, "fusion.window_size", None)
    if window is not None and int(window) < 1:
        raise ConfigError("fusion.window_size must be >= 1")
    heads = get_by_path(cfg, "fusion.num_heads", None)
    if heads is not None and int(get_by_path(cfg, "bev.channels")) % int(heads):
        raise ConfigError("bev.channels must be divisible by fusion.num_heads")

    res = float(get_by_path(cfg, "bev.resolution"))
    if res <= 0:
        raise ConfigError("bev.resolution must be positive")
    for axis in ("x_range", "y_range", "z_range"):
        lo, hi = (float(v) for v in get_by_path(cfg, f"bev.{axis}"))
        if not hi > lo:
            raise ConfigError(f"bev.{axis} must satisfy max > min, got {[lo, hi]}")
        if axis != "z_range":
            cells = (hi - lo) / res
            if not math.isclose(cells, round(cells), abs_tol=1e-6):
                raise ConfigError(f"bev.{axis} span {hi - lo} is not a multiple of resolution {res}")
