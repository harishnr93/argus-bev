"""Camera arrays for frames that are not in the Phase 3 feature cache, computed on demand.

The fusion datasets read stereo depth, validity, confidence, the network-image projection and (Phase 5/6 models)
the frozen ResNet-18 features from the cache. ``OnlineFeatureCache`` wraps that cache: cached frames are read as
before, missing frames are computed with a ``FeatureExtractor`` built from the cache manifest's own spec (same
image size, stereo/SGBM parameters, encoder layers and dtype), so online and cached inputs follow one definition.
``trust_base=False`` ignores the cache entirely (a cache built for another dataset root: frame ids such as 000123
exist in KITTI and in the py123d exports). Online stereo costs ~0.3-0.5 s per KITTI frame on the CPU (SGBM); results are kept in memory for the frame only.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch


class OnlineFeatureCache:
    def __init__(self, cache, make_frame: Callable[[str], Any], device: torch.device | None = None,
                 trust_base: bool = True) -> None:
        self.base, self.make_frame, self.trust_base = cache, make_frame, trust_base
        self.manifest = cache.manifest
        self.dir = cache.dir
        self.device = device or torch.device("cpu")
        self._extractor = None
        self._last: tuple[str, dict[str, np.ndarray]] | None = None
        self.online_frames: list[str] = []

    def has(self, frame_id: str) -> bool:
        return True

    def extractor(self):
        if self._extractor is None:
            from argus_bev.features.pipeline import FeatureExtractor
            spec = self.manifest["spec"]
            cfg = {"features": {"image_hw": spec["image_hw"], "rgb_layers": spec["rgb_layers"], "rgb_pretrained": True,
                                "rgb_frozen": spec["rgb_frozen"], "cache_dtype": spec["cache_dtype"]},
                   "stereo": spec["stereo"]}
            self._extractor = FeatureExtractor.from_config(cfg, self.device)
        return self._extractor

    def load(self, frame_id: str) -> dict[str, np.ndarray]:
        if self.trust_base and self.base.has(frame_id):
            return self.base.load(frame_id)
        if self._last is not None and self._last[0] == frame_id:
            return self._last[1]
        arrays, _, _ = self.extractor().process(self.make_frame(frame_id))
        self._last = (frame_id, arrays)
        self.online_frames.append(frame_id)
        return arrays
