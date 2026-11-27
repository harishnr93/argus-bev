"""On-disk per-frame feature cache with a manifest that pins the configuration that produced it.

Layout::

    <cache_dir>/manifest.json     spec, spec_hash, array layout (name -> shape, dtype), frames
    <cache_dir>/<frame_id>.npz    arrays for one frame (uncompressed, written atomically)

Loading checks the spec hash and every array's shape/dtype against the manifest, so a cache built
with a different resolution, encoder or stereo setting is never silently reused.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Mapping

import numpy as np


class CacheError(RuntimeError):
    """Cache is stale (different spec) or inconsistent (unexpected arrays, shapes or dtypes)."""


def spec_hash(spec: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()[:16]


class FeatureCache:
    def __init__(self, cache_dir: str | Path, spec: Mapping[str, Any], overwrite: bool = False) -> None:
        self.dir = Path(cache_dir)
        self.spec = dict(spec)
        self.hash = spec_hash(self.spec)
        self.manifest_path = self.dir / "manifest.json"
        if self.manifest_path.exists():
            manifest = json.loads(self.manifest_path.read_text())
            if manifest.get("spec_hash") != self.hash:
                if not overwrite:
                    raise CacheError(f"cache at {self.dir} was built with spec {manifest.get('spec_hash')}, "
                                     f"current spec is {self.hash}; pass overwrite=True to rebuild")
                shutil.rmtree(self.dir)
                manifest = None
        else:
            manifest = None
        self.manifest: dict[str, Any] = manifest or {"spec": self.spec, "spec_hash": self.hash, "layout": None, "frames": {}}
        self.dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ io
    def path(self, frame_id: str) -> Path:
        return self.dir / f"{frame_id}.npz"

    def has(self, frame_id: str) -> bool:
        return frame_id in self.manifest["frames"] and self.path(frame_id).is_file()

    def save(self, frame_id: str, arrays: Mapping[str, np.ndarray], info: Mapping[str, Any] | None = None) -> Path:
        layout = {k: [list(v.shape), str(v.dtype)] for k, v in arrays.items()}
        fixed = {k: v for k, v in layout.items() if not k.startswith("var_")}   # var_* may differ per frame
        if self.manifest["layout"] is None:
            self.manifest["layout"] = fixed
        elif self.manifest["layout"] != fixed:
            raise CacheError(f"frame {frame_id}: array layout {fixed} differs from cache layout {self.manifest['layout']}")
        out = self.path(frame_id)
        tmp = out.with_name(out.stem + ".tmp.npz")
        np.savez(tmp, **arrays)
        os.replace(tmp, out)
        self.manifest["frames"][frame_id] = dict(info or {})
        return out

    def load(self, frame_id: str) -> dict[str, np.ndarray]:
        if not self.has(frame_id):
            raise KeyError(f"frame {frame_id} not in cache {self.dir}")
        with np.load(self.path(frame_id)) as z:
            arrays = {k: z[k] for k in z.files}
        layout = self.manifest["layout"] or {}
        got = {k: [list(v.shape), str(v.dtype)] for k, v in arrays.items() if not k.startswith("var_")}
        if got != layout:
            raise CacheError(f"frame {frame_id}: cached arrays {got} do not match manifest layout {layout}")
        return arrays

    def write_manifest(self) -> Path:
        tmp = self.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.manifest, indent=1, default=str))
        os.replace(tmp, self.manifest_path)
        return self.manifest_path

    # ------------------------------------------------------------------ stats
    def disk_usage(self) -> dict[str, float]:
        files = list(self.dir.glob("*.npz"))
        total = sum(f.stat().st_size for f in files)
        return {"files": len(files), "bytes": total, "mb_per_frame": (total / len(files) / 2**20) if files else 0.0}
