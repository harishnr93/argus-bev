# Coordinate frames and transformation equations

These are the conventions **implemented** in `argus_bev/geometry/` and `argus_bev/calibration/`.
They are checked by `tests/unit/test_transforms.py`, `test_projection.py`, `test_boxes.py`,
`test_calibration_kitti.py` and `test_bev_grid.py`, and validated on real data by
`scripts/validate_kitti.py`. If this document and the tests disagree, the tests decide, and this
document must be corrected.

## 1. Frames

| Frame | Axes | Units | Origin |
|---|---|---|---|
| **LiDAR / BEV** (`lidar`) | x forward, y left, z up (right-handed) | m | Velodyne HDL-64E centre |
| **Rectified camera** (`rect`) | x right, y down, z forward | m | camera 0 after `R0_rect` |
| **Camera i** (i = 0…3) | same axes as `rect` | m | `rect` origin shifted by the offset t_i |
| **Image** (`img`) | u right (columns), v down (rows) | px | integer (u, v) is a pixel **centre** |
| **Thermal camera** | x right, y down, z forward | m | defined per thermal dataset (later phase) |

KITTI has four rectified cameras that share one orientation: 0 and 1 are greyscale left and
right, 2 and 3 are colour left and right. An image of size H × W covers
−0.5 ≤ u < W − 0.5 and −0.5 ≤ v < H − 0.5.

All models work in the LiDAR/BEV frame. Every other modality enters it only through validated
calibration.

## 2. Homogeneous transforms

A 4 × 4 matrix `T_a_from_b` maps points from frame `b` to frame `a`. Transforms compose right to
left (`compose(A, B) = A @ B` applies B first):

$$
\mathbf{p}_{a} = T_{a \leftarrow b} \mathbf{p}_{b}, \qquad T_{a \leftarrow c} = T_{a \leftarrow b} T_{b \leftarrow c}
$$

A transform is **rigid** if its rotation block R satisfies R Rᵀ = I and det R = +1 (tolerance
1e-4) and its bottom row is [0 0 0 1]. `invert_rigid` checks this, then returns the **exact**
inverse:

$$
T^{-1} = \begin{bmatrix} R^{-1} & -R^{-1} t \cr 0 & 1 \end{bmatrix}
$$

R⁻¹ is used rather than Rᵀ because KITTI stores rotations to about 7 significant digits, so the
two differ by about 1e-7. With R⁻¹, LiDAR → pixel → LiDAR round trips are exact to machine
precision (tested).

## 3. KITTI calibration

Each `calib/NNNNNN.txt` holds `P0..P3` (3 × 4), `R0_rect` (3 × 3), `Tr_velo_to_cam` (3 × 4) and
`Tr_imu_to_velo` (3 × 4). Each is padded to 4 × 4 by adding the row [0 0 0 1], and to the
identity block for `R0_rect`.

**LiDAR to rectified camera:**

$$
T_{rect \leftarrow lidar} = R0_{rect} \cdot Tr_{velo \to cam}
$$

**Projection matrices.** Each camera's matrix has the form P_i = K [I | t_i] with a shared
intrinsic matrix K. The offset t_i is recovered as:

$$
P_{i} = \left[ K \mid p_{4} \right], \qquad t_{i} = K^{-1} p_{4}
$$

The centre of camera i in the LiDAR frame is T_lidar←rect applied to −t_i.

| Quantity (frame 000000) | Value |
|---|---|
| f_x = f_y | 707.0493 px |
| (c_x, c_y) | (604.08, 180.51) px |
| t₂ (x) | +0.0605 m |
| t₃ (x) | −0.4753 m |
| Baseline 2 → 3 | 0.5357 m |
| Camera 0 relative to the LiDAR | 0.27 m ahead, 0.08 m below |

## 4. LiDAR → image projection

$$
\mathbf{p}_{rect} = T_{rect \leftarrow lidar} \mathbf{p}_{lidar}, \qquad
w \begin{bmatrix} u \cr v \cr 1 \end{bmatrix} = P_{i} \begin{bmatrix} \mathbf{p}_{rect} \cr 1 \end{bmatrix} = K \mathbf{p}_{rect} + p_{4}
$$

Because K's third row is [0 0 1], the depth is w = Z_rect + p₄,z, and p₄,z is about 5 mm for P₂.
A point is in front of the camera if w > 0.1 m. It is in view if it is in front **and**
(u, v) lies inside the image. Points behind the camera are never in view, even if their divided
coordinates happen to fall inside the image (tested).

## 5. Camera → LiDAR and back-projection

Camera to LiDAR:

$$
\mathbf{p}_{lidar} = T_{rect \leftarrow lidar}^{-1} \mathbf{p}_{rect}
$$

Pixel (u, v) with depth w back to the rectified frame, the exact inverse of §4:

$$
\mathbf{p}_{rect} = K^{-1} \left( w \begin{bmatrix} u \cr v \cr 1 \end{bmatrix} - p_{4} \right)
$$

## 6. Stereo depth

Cameras 2 and 3 are rectified with identical K (validated). Their offsets differ almost only
along x (|Δt_y|, |Δt_z| < 1 cm, validated). For a point at depth Z:

$$
b = t_{2,x} - t_{3,x}, \qquad d = u_{2} - u_{3} = \frac{f_{x} b}{Z}, \qquad Z = \frac{f_{x} b}{d}
$$

The disparity d comes from OpenCV semi-global matching on the left (camera 2) image. Pixels with
d ≤ 0.5 px are invalid. Stereo points are back-projected with §5 using w = Z, which ignores the
~5 mm p₄,z and the ~2 mm Δt_z, and then moved into the LiDAR frame with §5.

## 7. 3D boxes

**KITTI label** (rectified camera frame): `(x, y, z, h, w, l, r_y)`
- `(x, y, z)` is the **bottom** centre.
- `r_y` is the rotation about camera +y, which points down.
- `r_y = 0` means the object's length axis points along camera +x.

**Canonical box** (LiDAR frame): `(x, y, z, l, w, h, yaw)`
- `(x, y, z)` is the geometric centre.
- `yaw` is the rotation about +z, counter-clockwise from +x, wrapped to [−π, π).

Conversion (`kitti_camera_boxes_to_lidar`):

$$
\mathbf{c}_{rect} = \left( x, \enspace y - \frac{h}{2}, \enspace z \right), \qquad
\mathbf{c}_{lidar} = T_{rect \leftarrow lidar}^{-1} \mathbf{c}_{rect}, \qquad
\mathrm{yaw} = \mathrm{wrap}_{[-\pi, \pi)} \left( -r_{y} - \frac{\pi}{2} \right)
$$

and (l, w, h) are reordered from the label's (h, w, l). The centre conversion is exact. The yaw
formula assumes camera y is exactly anti-parallel to LiDAR z. KITTI's rig is 0.6–0.9° away from
that nominal orientation (measured on all 7,481 calibrations), which moves box corners by
**< 5 cm** (tested on frame 000000).

**Corners, KITTI devkit definition** (camera frame, `kitti_box_corners_camera`), with local
coordinates rotated by R_y(r_y) and translated by (x, y, z):

$$
x_{k} = \pm \frac{l}{2}, \qquad y_{k} \in \lbrace 0, -h \rbrace, \qquad z_{k} = \pm \frac{w}{2}
$$

**Corners, LiDAR frame** (`box_corners_lidar`): local (±l/2, ±w/2, ±h/2), rotated by R_z(yaw) and
translated by the centre. Indices 0–3 are the bottom face, in the order front-left, front-right,
rear-right, rear-left (clockwise seen from above). Indices 4–7 are the top face in the same
order. The two corner definitions agree index by index (tested exactly for an ideal rig).

**Point in box** (`points_in_boxes_lidar`). Express the point in the box's local frame, then test
each axis against half the box size:

$$
\begin{bmatrix} \ell_{x} \cr \ell_{y} \end{bmatrix} = R_{z}(-\mathrm{yaw}) \begin{bmatrix} p_{x} - x \cr p_{y} - y \end{bmatrix}, \qquad
|\ell_{x}| \le \frac{l}{2}, \quad |\ell_{y}| \le \frac{w}{2}, \quad |p_{z} - z| \le \frac{h}{2}
$$

## 8. BEV grid

- **Ranges** are half-open: [0, 69.12) × [−39.68, 39.68) × [−3, 1) m at r = 0.32 m, giving
  **216 (x) × 248 (y)** cells.
- **Cell indices:** i_x = ⌊(x − x_min) / r⌋ and i_y = ⌊(y − y_min) / r⌋. Points outside any range
  are dropped.
- **Tensor layout:** `feat[b, c, iy, ix]`, so H runs along +y and W along +x. Row 0 is the most
  negative y, which is to the vehicle's right.
- **Rasterisation** (`rasterize_points`): the point count per cell and the maximum z per cell.
- **Plotting:** the Phase 2 figures draw BEV as seen from above, with x pointing up and y pointing
  left. The library function `imshow(feat[c], origin="lower", extent=(x_min, x_max, y_min, y_max))`
  instead draws x to the right and y up.

Figures: `results/visualizations/phase_01/coordinate_conventions.png` (the conventions) and
`results/visualizations/phase_02/sensor_frames_*.png` (a real KITTI rig).
