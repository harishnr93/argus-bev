"""Per-frame RGB + stereo-depth feature extraction shared by the cache script, benchmarks and tests.

GPU discipline (4 GB card): batch size 1; images stay on the CPU until the encoder call; the
encoder runs under ``torch.inference_mode``; outputs are moved to the CPU (fp16) immediately and
the GPU copies are dropped before the next frame.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Mapping

import cv2
import numpy as np
import torch

import argus_bev
from argus_bev.datasets.kitti import KittiFrame
from argus_bev.depth.stereo import StereoConfig, StereoDepth, estimate_stereo_depth
from argus_bev.features.preprocess import check_network_hw, prepare_image, resize_nearest
from argus_bev.models.encoders.rgb import ResNet18Encoder


def cached_valid(arrays: Mapping[str, np.ndarray]) -> np.ndarray:
    """Validity mask of cached stereo depth (stored once, as ``invalid_reason == 0``)."""
    return arrays["invalid_reason"] == 0


@dataclass
class FeatureExtractor:
    image_hw: tuple[int, int]
    stereo: StereoConfig
    encoder: ResNet18Encoder
    device: torch.device
    cache_dtype: str = "float16"

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], device: torch.device, pretrained: bool | None = None) -> "FeatureExtractor":
        f = cfg["features"]
        enc = ResNet18Encoder(layers=f["rgb_layers"], pretrained=f["rgb_pretrained"] if pretrained is None else pretrained,
                              frozen=f["rgb_frozen"]).to(device)
        return cls(image_hw=check_network_hw(tuple(f["image_hw"])), stereo=StereoConfig.from_dict(cfg["stereo"]),
                   encoder=enc, device=device, cache_dtype=f["cache_dtype"])

    def spec(self) -> dict[str, Any]:
        """Everything that changes the cached arrays; hashed by :class:`FeatureCache`."""
        return {
            "image_hw": list(self.image_hw), "rgb_layers": list(self.encoder.layers),
            "rgb_weights": self.encoder.weights_info, "rgb_frozen": self.encoder.frozen,
            "stereo": asdict(self.stereo), "cache_dtype": self.cache_dtype,
            "versions": {"argus_bev": argus_bev.__version__, "torch": torch.__version__, "opencv": cv2.__version__},
        }

    @torch.inference_mode()
    def rgb_features(self, image_chw_uint8: torch.Tensor) -> tuple[dict[str, np.ndarray], float]:
        """Encoder forward for one image; returns CPU numpy features and GPU-synchronised latency (ms)."""
        x = image_chw_uint8[None].to(self.device, non_blocking=False)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        feats = self.encoder(x)
        out = {k: v[0].to("cpu", dtype=getattr(torch, self.cache_dtype)).numpy() for k, v in feats.items()}  # syncs
        dt = (time.perf_counter() - t0) * 1e3
        del x, feats
        return out, dt

    def process(self, frame: KittiFrame) -> tuple[dict[str, np.ndarray], dict[str, float], StereoDepth]:
        """Arrays to cache for one frame, per-stage timings (ms), and the full-resolution stereo result."""
        t0 = time.perf_counter()
        left, right, calib = frame.image_left, frame.image_right, frame.calib
        t_io = (time.perf_counter() - t0) * 1e3

        stereo = estimate_stereo_depth(left, right, calib, self.stereo)
        t1 = time.perf_counter()
        img, P2_net = prepare_image(left, calib.P2, self.image_hw)
        depth = resize_nearest(stereo.depth, self.image_hw)
        conf = resize_nearest(stereo.confidence, self.image_hw)
        reason = resize_nearest(stereo.invalid_reason, self.image_hw)
        t_prep = (time.perf_counter() - t1) * 1e3

        rgb, t_rgb = self.rgb_features(img)
        dt = getattr(np, self.cache_dtype)
        arrays = {f"rgb_{k}": v for k, v in rgb.items()}
        arrays.update(
            depth=depth.astype(dt), confidence=conf.astype(dt), invalid_reason=reason,   # valid == (invalid_reason == 0)
            P2=P2_net.numpy(), src_hw=np.asarray(left.shape[:2], dtype=np.int32),
        )
        timings = {"io": t_io, **{f"stereo_{k}": v for k, v in stereo.timings_ms.items()},
                   "preprocess": t_prep, "rgb_encoder": t_rgb}
        return arrays, timings, stereo
