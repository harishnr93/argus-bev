"""Resize images and depth maps to the network resolution while keeping camera geometry exact."""

from __future__ import annotations

import cv2
import numpy as np
import torch

from argus_bev.geometry.projection import resize_projection


def check_network_hw(hw: tuple[int, int], multiple: int = 16) -> tuple[int, int]:
    """Network input size must be divisible by the deepest feature stride used."""
    H, W = (int(v) for v in hw)
    if H <= 0 or W <= 0 or H % multiple or W % multiple:
        raise ValueError(f"network image size {hw} must be positive multiples of {multiple}")
    return H, W


def resize_image(image: np.ndarray, dst_hw: tuple[int, int]) -> np.ndarray:
    """Area interpolation when shrinking, bilinear when enlarging (both pixel-centre aligned in OpenCV)."""
    H, W = image.shape[:2]
    interp = cv2.INTER_AREA if dst_hw[0] <= H and dst_hw[1] <= W else cv2.INTER_LINEAR
    return cv2.resize(image, (dst_hw[1], dst_hw[0]), interpolation=interp)


def resize_nearest(array: np.ndarray, dst_hw: tuple[int, int]) -> np.ndarray:
    """Pixel-centre-aligned nearest neighbour (``INTER_NEAREST_EXACT``): never mixes depths across edges."""
    src = array.astype(np.uint8) if array.dtype == bool else array
    out = cv2.resize(src, (dst_hw[1], dst_hw[0]), interpolation=cv2.INTER_NEAREST_EXACT)
    return out.astype(bool) if array.dtype == bool else out


def prepare_image(image: np.ndarray, P: torch.Tensor, dst_hw: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """(H, W, 3) uint8 RGB -> ((3, H', W') uint8 CPU tensor, projection matrix for the resized image)."""
    src_hw = image.shape[:2]
    resized = resize_image(image, dst_hw)
    tensor = torch.from_numpy(np.ascontiguousarray(resized)).permute(2, 0, 1).contiguous()
    return tensor, resize_projection(P, src_hw, dst_hw)
