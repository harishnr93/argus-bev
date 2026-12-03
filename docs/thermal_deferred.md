# Thermal infrared: deferred (optional sensor)

> **Update (2026-12-03): implemented in [Phase 8](phases/phase_08_thermal_stf.md).** The FIR intrinsics were
> estimated from warm-body alignment and validated on held-out frames, as anticipated below. This page is kept as the
> original decision record.

**Decision (2026-11-28):** thermal (LWIR) is treated as an *optional* sensor. The main pipeline continues with
KITTI LiDAR + stereo RGB + stereo depth. KITTI has no thermal camera, so no thermal input is ever synthesised
for it (no pseudo-thermal from RGB). When thermal is added, it enters the fusion interface like any other
modality: absent frames get a zero presence mask and zero fusion weight, exactly as a dropped camera does in
[Phase 7](phases/phase_07_reliability.md).

## Candidate dataset: Seeing Through Fog (STF / DENSE)

Verified against the official repo ([princeton-computational-imaging/SeeingThroughFog](https://github.com/princeton-computational-imaging/SeeingThroughFog)),
the paper ([arXiv:1902.08913](https://arxiv.org/abs/1902.08913)) and the access-controlled S3 file listing.
Access: registration via the [DENSE datasets page](https://www.uni-ulm.de/en/in/institute-of-measurement-control-and-microtechnology/research/data-sets/dense-datasets/);
research use only, no redistribution. Download links are signed and expire after 5 days.

| Item | Status |
|---|---|
| FIR camera (Axis Q1922, 640×480, 30 Hz) images | available (`fir_axis/`, 2.08 GB) |
| LiDAR HDL64 strongest return | available (`lidar_hdl64_strongest/`, 9.44 GB) |
| RGB left camera, tone-mapped | available (`cam_stereo_left_lut/`, 37.6 GB) |
| 3D labels (camera frame, every 100th frame) | available (`gt_labels/cam_left_labels_TMP.zip`, 9 MB) |
| RGB intrinsics + full tf tree | available (`calib_*.json`) |
| FIR extrinsic | only a **nominal** axis-permutation pose in `calib_tf_tree_full.json` |
| FIR intrinsics | **not provided** anywhere in the release |
| FIR timestamps / FIR visibility flag in labels | **not provided** (sensors are system-synced at 10 Hz per the paper) |

Consequences if this is resumed:
- FIR intrinsics must be estimated (LiDAR–FIR correspondences, reprojection error reported) or derived from
  the lens spec; either must be documented as an assumption, never presented as factory calibration.
- STF AP is not comparable with KITTI AP (different classes, label frequency, splits by recording and weather,
  and evaluation protocol).
- Minimal download: calib jsons + `gt_labels` + `fir_axis` + `lidar_hdl64_strongest` (~11.5 GB); add
  `cam_stereo_left_lut` (+37.6 GB) for RGB comparisons. Each folder is a multi-part zip: all parts are needed.

Other candidates from the comparison (MID-3K, SEW AMR) are not yet evaluated.
