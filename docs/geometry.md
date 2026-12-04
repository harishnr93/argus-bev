# Sensor geometry

[README](../README.md) · [architecture](architecture.md) · full derivation: [coordinate_frames.md](coordinate_frames.md) ·
summary: [conventions_summary.md](conventions_summary.md)

All geometry is fixed and explicit. Calibration and stereo depth are inputs to the network, never learned.
Every transform below has a unit test, and a real-data validation gate in [Phase 2](phases/phase_02_kitti_geometry.md).

## Frames and transforms

| Frame | Axes | Used for |
|---|---|---|
| LiDAR / BEV | x forward, y left, z up | points, boxes `(x, y, z, l, w, h, yaw)` (geometric centre), the BEV grid |
| Rectified camera | x right, y down, z forward | KITTI labels `(x, y, z, h, w, l, r_y)` (bottom centre), stereo depth |
| Image | u right, v down (pixel centres at integers) | projections, 2D boxes |

Transforms are written `T_a_from_b`. The KITTI chain is

$$
T_{rect \leftarrow lidar} = R0_{rect} \cdot Tr_{velo \to cam}, \qquad
\tilde{\mathbf u} = P_{2}\, T_{rect \leftarrow lidar}\, \tilde{\mathbf p}_{lidar}, \qquad
(u, v) = (\tilde u_1 / \tilde u_3,\ \tilde u_2 / \tilde u_3), \quad \tilde u_3 > 0.1\,\mathrm{m}
$$

Box conversion: the centre is c_lidar = T⁻¹ (x, y − h/2, z), and yaw = wrap(−r_y − π/2). The rig's 0.6–0.9° deviation from
the nominal axis alignment moves the corners by less than 5 cm. This was measured on all 7,481 calibrations.

## Stereo depth (Phase 3)

The rectified pair has identical intrinsics, so

$$
d = u_2 - u_3 = \frac{f_x b}{Z}, \qquad Z = \frac{f_x b}{d}, \qquad \sigma_Z \approx \frac{Z^2}{f_x b}\,\sigma_d
$$

- **Matching:** OpenCV SGBM on the 192 × 624 network image with a left-right consistency check. Pixels
  with d ≤ 0.5 px or outside 2–80 m are invalid.
- **Accuracy:** median relative error against LiDAR on KITTI is 1.4 %.
- **Rectification:** 200 / 200 frames pass the rectification check.

Depth error grows with Z². This is why the Phase 12 starting configuration caps lifted depth at
`fusion.max_depth = 32 m`.

## Camera → BEV lifting (Phase 5)

Valid stereo pixels on a 2-px sub-grid are back-projected with their own depth:
X_rect = K⁻¹(Z [u, v, 1]ᵀ − p₄). They are then moved to the LiDAR frame, including the sample's augmentation map M₄:
X_L = M₄ T_{L←rect} X_rect. Image features are sampled bilinearly at each pixel and averaged per BEV cell, per
modality. There is no depth-bin frustum: about 20 k points per frame are lifted. Float32 lifting deviates from
float64 by at most 7.6 µm.

## BEV grids

| Configuration | x range | y range | Cell | Cells |
|---|---|---|---|---|
| Phase 2 reference grid | [0, 69.12) | [−39.68, 39.68) | 0.32 m | 216 × 248 |
| Phases 6–11 (final model) | [0, 40.96) | [−20.48, 20.48) | 0.32 m (pillars 0.16 m) | 128 × 128 |
| Phase 12 starting config | [0, 32) | [−16, 16) | 0.25 m (pillars 0.125 m) | 128 × 128 |

The pillar grid is 2× finer than the head grid, and the backbone has stride 2, so pillar cell (i_y, i_x) lies
inside fusion cell (⌊i_y/2⌋, ⌊i_x/2⌋). This is tested.

## Thermal (Seeing Through Fog)

STF releases no FIR intrinsics, so the thermal camera model is **estimated** ([Phase 8](phases/phase_08_thermal_stf.md)).
The fit maximises the warm-body contrast of projected pedestrian boxes, giving f = 1332 px and a 1.4° rotation correction.
It is validated on held-out frames. There is no thermal stereo: thermal features are painted onto **LiDAR points**,
which carry the depth, and then pooled into the BEV grid.

## New datasets through py123d: Argoverse 2 → KITTI layout (Phase 12)

[py123d](https://github.com/kesai-labs/py123d) (Apache-2.0) converts driving datasets into one Arrow log
format and API. `scripts/py123d_dump.py` reads frames with that API, in the separate `.venv-py123d`.
[`argus_bev/datasets/py123d_kitti.py`](../argus_bev/datasets/py123d_kitti.py) then writes the KITTI object
layout, so every loader, the stereo pipeline, training and the official devkit run unchanged.

- **Stereo:** AV2's front stereo pair is 2048 × 1550, greyscale, with a 0.499 m baseline and strong distortion
  (k₁ ≈ −0.27).
  - `cv2.stereoRectify` with α = 0, using the calibrated intrinsics, distortion and relative pose.
  - A band with KITTI's aspect ratio is cropped around the principal row (placed at 46 % of the height, as in
    KITTI) and resized to 1242 × 375.
  - P2 / P3 / R0_rect are the rectified matrices after the crop and resize.
  - Tested: rows align, and disparity equals f·b/Z to 10⁻⁶.
- **Virtual velodyne:** ego axes (ISO 8855), with the origin at the top LiDAR's x/y and **1.73 m above the ground**,
  KITTI's HDL-64 mounting height. The ground height is the mode of z over points 4–20 m ahead, estimated
  per frame without labels. This keeps the detector's z range and its learned box heights meaningful.
- **Labels:**
  - Boxes are transformed from the global frame into the ego frame at the LiDAR timestamp, then written as
    KITTI lines in the rectified camera frame.
  - Only visible objects are kept: in front of the camera, with truncation ≤ 0.9.
  - The AV2 → KITTI class map is in `CLASS_MAP`: REGULAR_VEHICLE → Car, LARGE_VEHICLE → Van, which the
    devkit ignores for Car.
  - **AV2 has no occlusion labels.** Occlusion is a proxy from the number of LiDAR points in the box. Easy /
    Moderate / Hard on AV2 are therefore *KITTI-style* levels, not official AV2 metrics.
- **Validation:** on a probe log, stereo depth agrees with LiDAR to a median relative error of 3–4 %, and
  LiDAR projections onto the rectified image line up.
