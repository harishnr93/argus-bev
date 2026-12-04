"""Phase 10 robustness benchmark: corruption registry and the pure functions that apply it.

A *condition* is ``"clean"`` or ``"<corruption>:<severity>"`` (severity 1-3; binary failures use
severity 1). Every corruption acts on the **sensor inputs or on the calibration the model assumes**,
never on the annotations: boxes, labels and the transform used by the evaluator are untouched.

Random parts are drawn from ``rng_for(seed, frame_id, corruption)`` - a generator keyed by the
benchmark seed, the frame id (not its position in a list) and the corruption - so every model,
every rerun and every subset sees identical corrupted inputs.

Physical parameters (also exported to every experiment manifest via ``registry_table()``):

RGB (KITTI left colour camera; sensor image 375 x 1242, network image 192 x 624, scale ~0.51)
    rgb_dark        exposure scale of the 8-bit image (re-quantised)      0.5 / 0.25 / 0.1   (-1 / -2 / -3.3 EV)
    rgb_blur        Gaussian blur sigma on the network image [px]          1 / 2 / 4          (~2 / 4 / 8 sensor px)
    rgb_noise       Gaussian noise sigma on the 8-bit *sensor* image [DN]  5 / 10 / 20        (before resizing)
    rgb_occlusion   fraction of the image covered by opaque (black)        0.1 / 0.25 / 0.5
                    rectangles (dirt / mud / an obstruction on the lens)
    rgb_drop        RGB stream missing (presence 0)                        binary
Depth (cached SGBM stereo depth on the network image)
    depth_invalid   fraction of valid depth pixels removed in 8 x 8 blocks 0.25 / 0.5 / 0.75
    depth_noise     Gaussian *disparity* noise sigma [px]; Z = f b / d, so 0.5 / 1 / 2
                    depth error grows ~Z^2 as in real stereo
    depth_sparse    fraction of valid depth pixels kept (uniformly random) 1/4 / 1/16 / 1/64
    depth_drop      depth stream missing (presence 0)                      binary
    camera_drop     RGB and depth missing (camera failure)                 binary
LiDAR (HDL-64E points in the camera-FOV, LiDAR frame, before pillarization)
    lidar_dropout   fraction of points removed uniformly                   0.3 / 0.6 / 0.9
    lidar_range     range-dependent loss: keep with p = exp(-2 alpha r),   V = 400 / 200 / 100 m
                    alpha = 3.912 / V (Koschmieder, meteorological visibility V; two-way Beer-Lambert
                    transmission only - no fog backscatter clutter); at 30 m p = 0.56 / 0.31 / 0.10
    lidar_jitter    isotropic Gaussian noise on x, y, z [m]                0.02 / 0.05 / 0.10
    lidar_fov       contiguous azimuth sector removed [deg] (of the ~81 deg 15 / 30 / 45
                    camera FOV; sector centre uniform so it stays inside +-40 deg)
    lidar_drop      no LiDAR points (sensor failure)                       binary
Thermal (STF Axis FIR, 8-bit AGC video, 640 x 480; corrupted *before* the per-image normalisation)
    thermal_noise   additive Gaussian noise sigma [DN]                     4 / 8 / 16
                    (clear-weather image std is 13-15 DN, dense fog 5-6 DN; Phase 8)
    thermal_contrast contrast scale c about the image mean, re-quantised   0.5 / 0.25 / 0.1
                    to 8 bit. The 1-99 % stretch re-expands the image, so reduced contrast acts
                    through quantisation (c = 0.1 leaves ~7 of ~70 used grey levels) - as when the
                    camera's AGC stretches a low-contrast foggy scene
    thermal_missing fraction of frames whose thermal image is missing      0.25 / 0.5 / 0.75
    thermal_drop    thermal missing in every frame                         binary
Calibration - ERROR IN THE ASSUMED CALIBRATION (the sensors did not move; only the camera->LiDAR
transform the model uses to lift camera features is wrong; the LiDAR points are untouched):
    calib_rot       rotation error about a random axis through the camera  0.5 / 1 / 2 deg
    calib_trans     translation error in a random direction                0.05 / 0.1 / 0.2 m
    calib_wrong     incorrect extrinsic: s1 = the calibration of another KITTI recording day
                    (real: 0.3-1.0 deg, 1-7 cm), s2 = 5 deg + 0.5 m, s3 = 10 deg + 1 m (random axes)
Physical sensor motion with a STALE calibration (the sensor moved, nobody re-calibrated):
    motion_cam_rot  camera rotated about its centre; image and depth re-rendered exactly with the
                    rotation homography K R^T K^-1 (new borders invalid)   0.5 / 1 / 2 deg
    motion_lidar_rot LiDAR rotated about its origin: points move relative  0.5 / 1 / 2 deg
                    to the vehicle / ground truth (affects every model)
    motion_lidar_trans LiDAR translated (mount shift)                      0.05 / 0.1 / 0.2 m

A camera rotation with a stale calibration is, to first order, the same error as ``calib_rot`` of the
opposite sign (plus lost image borders); a LiDAR motion is not equivalent to any assumed-calibration
error, because the LiDAR frame *is* the detection frame: it moves the whole scene relative to the
ground truth. The benchmark measures both so the difference is explicit.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import torch
from torch import Tensor

# corruption kinds (with the same severity values) that the Phase 7 KITTI models saw during training
PHASE7_TRAINING_KINDS = ("rgb_dark", "rgb_blur", "depth_noise", "depth_invalid", "lidar_dropout")
PHASE7_DROPOUT_KINDS = ("rgb_drop", "depth_drop", "camera_drop")      # only with robustness.train.modality_dropout > 0


@dataclass(frozen=True)
class Corruption:
    name: str
    modality: str                   # rgb | depth | camera | lidar | thermal | calibration | motion
    parameter: str
    unit: str
    levels: dict[int, Any]
    group: str                      # "sensor" | "assumed_calibration" | "physical_motion" | "failure"
    needs: tuple[str, ...] = field(default_factory=tuple)   # model modalities it can affect

    @property
    def binary(self) -> bool:
        return list(self.levels) == [1]


def _c(name, modality, parameter, unit, levels, group, needs):
    return Corruption(name, modality, parameter, unit, levels, group, tuple(needs))


REGISTRY: dict[str, Corruption] = {c.name: c for c in [
    _c("rgb_dark", "rgb", "exposure scale", "x", {1: 0.5, 2: 0.25, 3: 0.1}, "sensor", ["rgb"]),
    _c("rgb_blur", "rgb", "Gaussian blur sigma (network image)", "px", {1: 1.0, 2: 2.0, 3: 4.0}, "sensor", ["rgb"]),
    _c("rgb_noise", "rgb", "Gaussian noise sigma (sensor image)", "DN", {1: 5.0, 2: 10.0, 3: 20.0}, "sensor", ["rgb"]),
    _c("rgb_occlusion", "rgb", "occluded image fraction", "-", {1: 0.1, 2: 0.25, 3: 0.5}, "sensor", ["rgb"]),
    _c("rgb_drop", "rgb", "RGB missing", "-", {1: True}, "failure", ["rgb"]),
    _c("depth_invalid", "depth", "valid pixels removed (8x8 blocks)", "-", {1: 0.25, 2: 0.5, 3: 0.75}, "sensor", ["depth"]),
    _c("depth_noise", "depth", "disparity noise sigma", "px", {1: 0.5, 2: 1.0, 3: 2.0}, "sensor", ["depth"]),
    _c("depth_sparse", "depth", "valid pixels kept", "-", {1: 1 / 4, 2: 1 / 16, 3: 1 / 64}, "sensor", ["depth"]),
    _c("depth_drop", "depth", "depth missing", "-", {1: True}, "failure", ["depth"]),
    _c("camera_drop", "camera", "RGB and depth missing", "-", {1: True}, "failure", ["rgb", "depth"]),
    _c("lidar_dropout", "lidar", "points removed", "-", {1: 0.3, 2: 0.6, 3: 0.9}, "sensor", ["lidar"]),
    _c("lidar_range", "lidar", "meteorological visibility V (keep p = exp(-2 * 3.912 r / V))", "m",
       {1: 400.0, 2: 200.0, 3: 100.0}, "sensor", ["lidar"]),
    _c("lidar_jitter", "lidar", "xyz noise sigma", "m", {1: 0.02, 2: 0.05, 3: 0.10}, "sensor", ["lidar"]),
    _c("lidar_fov", "lidar", "azimuth sector removed", "deg", {1: 15.0, 2: 30.0, 3: 45.0}, "sensor", ["lidar"]),
    _c("lidar_drop", "lidar", "no LiDAR points", "-", {1: True}, "failure", ["lidar"]),
    _c("thermal_noise", "thermal", "additive noise sigma (8-bit)", "DN", {1: 4.0, 2: 8.0, 3: 16.0}, "sensor", ["thermal"]),
    _c("thermal_contrast", "thermal", "contrast scale", "x", {1: 0.5, 2: 0.25, 3: 0.1}, "sensor", ["thermal"]),
    _c("thermal_missing", "thermal", "frames without thermal", "-", {1: 0.25, 2: 0.5, 3: 0.75}, "sensor", ["thermal"]),
    _c("thermal_drop", "thermal", "thermal missing", "-", {1: True}, "failure", ["thermal"]),
    _c("calib_rot", "calibration", "assumed camera->LiDAR rotation error", "deg", {1: 0.5, 2: 1.0, 3: 2.0},
       "assumed_calibration", ["rgb", "depth"]),
    _c("calib_trans", "calibration", "assumed camera->LiDAR translation error", "m", {1: 0.05, 2: 0.1, 3: 0.2},
       "assumed_calibration", ["rgb", "depth"]),
    _c("calib_wrong", "calibration", "incorrect extrinsic (s1: other recording day; s2/s3: deg, m)", "-",
       {1: "other_day", 2: (5.0, 0.5), 3: (10.0, 1.0)}, "assumed_calibration", ["rgb", "depth"]),
    _c("motion_cam_rot", "motion", "camera physically rotated, calibration stale", "deg", {1: 0.5, 2: 1.0, 3: 2.0},
       "physical_motion", ["rgb", "depth"]),
    _c("motion_lidar_rot", "motion", "LiDAR physically rotated, calibration stale", "deg", {1: 0.5, 2: 1.0, 3: 2.0},
       "physical_motion", ["lidar"]),
    _c("motion_lidar_trans", "motion", "LiDAR physically translated, calibration stale", "m", {1: 0.05, 2: 0.1, 3: 0.2},
       "physical_motion", ["lidar"]),
]}

# raw-recording calibration used for calib_wrong:1 (another day's camera->LiDAR transform)
OTHER_DAY = {"2011_09_26": "2011_09_28", "2011_09_28": "2011_09_26", "2011_09_29": "2011_09_26", "2011_10_03": "2011_09_26"}
_STREAM = {name: k + 101 for k, name in enumerate(REGISTRY)}


def parse_condition(cond: str) -> tuple[Corruption | None, int]:
    """'clean' -> (None, 0); 'lidar_fov:2' -> (REGISTRY['lidar_fov'], 2); binary kinds accept ':1' or no suffix."""
    if cond == "clean":
        return None, 0
    name, _, sev = cond.partition(":")
    if name not in REGISTRY:
        raise ValueError(f"unknown corruption {name!r}; known: {sorted(REGISTRY)}")
    c = REGISTRY[name]
    s = int(sev) if sev else 1
    if s not in c.levels:
        raise ValueError(f"{name}: severity must be one of {sorted(c.levels)}, got {s}")
    return c, s


def condition_name(c: Corruption | None, s: int) -> str:
    return "clean" if c is None else (c.name if c.binary else f"{c.name}:{s}")


def applies_to(cond: str, modalities: list[str] | tuple[str, ...]) -> bool:
    """Whether the condition can change the input of a model using ``modalities`` (otherwise it equals clean)."""
    c, _ = parse_condition(cond)
    return c is None or bool(set(c.needs) & set(modalities))


def seen_in_training(cond: str, robustness_train: dict | None) -> bool:
    """True if the model's training-time degradation mix contained this corruption at this level."""
    c, _ = parse_condition(cond)
    if c is None or not robustness_train or not robustness_train.get("enabled", False):
        return False
    if c.name in tuple(robustness_train.get("kinds", ())):
        return True
    if c.name in PHASE7_DROPOUT_KINDS and float(robustness_train.get("modality_dropout", 0.0)) > 0:
        return c.name.replace("_drop", "") in tuple(robustness_train.get("drop_kinds", ()))
    return False


def frame_key(frame_id: str) -> int:
    return zlib.crc32(frame_id.encode())


def rng_for(seed: int, frame_id: str, name: str, part: int = 0) -> np.random.Generator:
    return np.random.default_rng([int(seed), frame_key(frame_id), _STREAM[name], part])


def registry_table() -> list[dict[str, Any]]:
    return [{"name": c.name, "modality": c.modality, "group": c.group, "parameter": c.parameter, "unit": c.unit,
             "levels": {str(k): (list(v) if isinstance(v, tuple) else v) for k, v in c.levels.items()},
             "affects_models_with": list(c.needs)} for c in REGISTRY.values()]


# ---------------------------------------------------------------------------------------- geometry helpers
def random_unit_vector(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def axis_angle(axis: np.ndarray, deg: float) -> np.ndarray:
    """3x3 rotation of ``deg`` degrees about ``axis`` (Rodrigues)."""
    a = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    t = math.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def rigid(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def random_rigid(rng: np.random.Generator, deg: float, metres: float) -> np.ndarray:
    """Rigid transform: rotation of ``deg`` about a random axis, translation of ``metres`` in a random direction."""
    R = axis_angle(random_unit_vector(rng), deg) if deg else np.eye(3)
    t = random_unit_vector(rng) * metres if metres else np.zeros(3)
    return rigid(R, t)


def rotation_angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


# ---------------------------------------------------------------------------------------- LiDAR
def lidar_keep_range(points: Tensor, visibility_m: float, rng: np.random.Generator) -> Tensor:
    """Keep each point with p = exp(-2 alpha r), alpha = 3.912 / V (two-way Beer-Lambert, Koschmieder)."""
    r = torch.linalg.norm(points[:, :3].double(), dim=1).numpy()
    p = np.exp(-2.0 * 3.912 / visibility_m * r)
    return points[torch.from_numpy(rng.random(len(r)) < p)]


def lidar_remove_sector(points: Tensor, width_deg: float, rng: np.random.Generator, half_fov_deg: float = 40.0) -> tuple[Tensor, float]:
    """Remove the azimuth sector [c - w/2, c + w/2] (LiDAR frame, x forward, y left); c uniform so the sector
    stays inside +-half_fov. Returns (points, centre_deg)."""
    c = float(rng.uniform(-half_fov_deg + width_deg / 2, half_fov_deg - width_deg / 2))
    az = torch.rad2deg(torch.atan2(points[:, 1].double(), points[:, 0].double()))
    keep = (az < c - width_deg / 2) | (az > c + width_deg / 2)
    return points[keep], c


def lidar_move(points: Tensor, T_new_from_old: np.ndarray) -> Tensor:
    """Express points in the frame of a physically moved LiDAR: p' = T p (reflectance unchanged)."""
    out = points.clone()
    T = torch.from_numpy(T_new_from_old).to(points.dtype)
    out[:, :3] = points[:, :3] @ T[:3, :3].T + T[:3, 3]
    return out


# ---------------------------------------------------------------------------------------- camera
def add_image_noise(image: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    return np.clip(np.rint(image.astype(np.float32) + rng.normal(0.0, sigma, image.shape)), 0, 255).astype(np.uint8)


def occlude(image: np.ndarray, fraction: float, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Paint opaque black rectangles (each 10-30 % of the height, aspect 1-3) until >= ``fraction`` of the
    image is covered. Returns (image, covered fraction)."""
    H, W = image.shape[:2]
    mask = np.zeros((H, W), dtype=bool)
    while mask.mean() < fraction:
        h = int(rng.uniform(0.1, 0.3) * H)
        w = min(W, int(h * rng.uniform(1.0, 3.0)))
        y, x = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
        mask[y:y + h, x:x + w] = True
    out = image.copy()
    out[mask] = 0
    return out, float(mask.mean())


def sparsify(valid: Tensor, keep: float, rng: np.random.Generator) -> Tensor:
    return valid & torch.from_numpy(rng.random(tuple(valid.shape)) < keep)


def rotation_homography_maps(K: np.ndarray, R_new_from_old: np.ndarray, hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For a camera rotated about its centre (X_new = R X_old), the source pixel of every new pixel:
    p_old ~ K R^T K^-1 p_new. Returns (map_x, map_y, ray_z) where ray_z[p_new] = (R K^-1 p_old)_z / (K^-1 p_old)_z
    converts the old depth Z_old at the source pixel into the new depth Z_new = Z_old * ray_z."""
    H, W = hw
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    pn = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(K).T            # new normalised rays
    po = pn @ R_new_from_old                                                    # R^T applied: old rays
    ray_z = 1.0 / po[..., 2]                                                    # Z_new / Z_old for that ray
    pix = po @ K.T
    return (pix[..., 0] / pix[..., 2]).astype(np.float32), (pix[..., 1] / pix[..., 2]).astype(np.float32), ray_z


def rotate_camera(image: np.ndarray, depth: Tensor | None, valid: Tensor | None, K: np.ndarray, R_new_from_old: np.ndarray):
    """Re-render image (bilinear), depth and validity (nearest) for a physically rotated camera. Pixels whose
    source falls outside the old image are black / invalid."""
    H, W = image.shape[:2]
    mx, my, rz = rotation_homography_maps(K, R_new_from_old, (H, W))
    inside = (mx >= 0) & (mx <= W - 1) & (my >= 0) & (my <= H - 1)
    img = cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if depth is None:
        return img, None, None
    d = cv2.remap(depth.numpy().astype(np.float32), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ok = cv2.remap(valid.numpy().astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    d = d * rz.astype(np.float32)
    ok &= inside & (d > 0)
    return img, torch.from_numpy(d), torch.from_numpy(ok)


# ---------------------------------------------------------------------------------------- thermal
def thermal_add_noise(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    hi = 255 if img.dtype == np.uint8 else 65535
    return np.clip(np.rint(img.astype(np.float64) + rng.normal(0.0, sigma, img.shape)), 0, hi).astype(img.dtype)


def thermal_reduce_contrast(img: np.ndarray, c: float) -> np.ndarray:
    m = float(img.mean())
    hi = 255 if img.dtype == np.uint8 else 65535
    return np.clip(np.rint(m + c * (img.astype(np.float64) - m)), 0, hi).astype(img.dtype)
