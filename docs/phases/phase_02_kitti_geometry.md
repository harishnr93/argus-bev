[← Phase 1](./phase_01_environment.md) · [README](../../README.md) · [Phase 3 →](./phase_03_features.md)

# Phase 2: KITTI dataset pipeline and LiDAR–camera geometry

| | |
|:-:|:-:|
| <img src="../../results/visualizations/phase_02/kitti_frames.gif" width="420"><br><sub>LiDAR projected onto KITTI images</sub> | <img src="../../results/visualizations/phase_02/alignment_perturbation.gif" width="420"><br><sub>Calibration perturbation check</sub> |

## Completed features

| Component | Location | What it does |
|---|---|---|
| Dataset | [argus_bev/datasets/kitti.py](../../argus_bev/datasets/kitti.py) | Discovery per modality; **lazy** `KittiFrame` (each file read on first access, then cached); Velodyne/image/calibration/label readers; frame validation; drive-aware and random seeded splits; `KittiObjectDataset` reporting frames that are missing modalities instead of filling them |
| Calibration | [argus_bev/calibration/kitti.py](../../argus_bev/calibration/kitti.py) | Strict parser (key, count and finiteness checks); `T_rect_from_lidar`, `K`, camera offsets t_i, camera centres in the LiDAR frame, stereo baseline; 10 plausibility checks |
| Transforms | [argus_bev/geometry/transforms.py](../../argus_bev/geometry/transforms.py) | Rotations, composition, rigidity checks, exact rigid inverse, point transforms (any batch shape, empty inputs) |
| Projection | [argus_bev/geometry/projection.py](../../argus_bev/geometry/projection.py) | `P = K[I\|t]` decomposition, LiDAR→image with in-front and in-view masks, exact back-projection, depth maps → points, disparity → depth |
| Boxes | [argus_bev/geometry/boxes.py](../../argus_bev/geometry/boxes.py) | KITTI↔LiDAR boxes, corners (LiDAR, plus the independent KITTI-devkit camera-frame definition), points in boxes, box projection, 2D IoU |
| Stereo | [argus_bev/depth/stereo.py](../../argus_bev/depth/stereo.py) | OpenCV SGBM disparity (no learned weights) |
| BEV raster | [argus_bev/geometry/bev_grid.py](../../argus_bev/geometry/bev_grid.py) | `rasterize_points`: point count and max height per cell |
| Visualization | [argus_bev/visualization/kitti.py](../../argus_bev/visualization/kitti.py) | LiDAR on image, box wireframes, BEV, 3D point cloud, sensor-frame diagram, GIF panels |
| Download | [scripts/download_kitti.py](../../scripts/download_kitti.py) | Subset via HTTP range requests, or full download with resume |
| Validation | [scripts/validate_kitti.py](../../scripts/validate_kitti.py) | Six gates on real data, each with a negative control |

## Transformation equations (full derivation: [docs/coordinate_frames.md](../../docs/coordinate_frames.md))

LiDAR → camera i pixel (KITTI rectified cameras, P_i = K [I | t_i] with p₄ = K t_i):

$$
\mathbf{p}_{rect} = R0_{rect} \cdot Tr_{velo \to cam} \cdot \mathbf{p}_{lidar}, \qquad
w \begin{bmatrix} u \cr v \cr 1 \end{bmatrix} = K \mathbf{p}_{rect} + p_{4}, \qquad w = Z_{rect} + p_{4,z}
$$

Camera → LiDAR and pixel back-projection (the exact inverses):

$$
\mathbf{p}_{lidar} = T_{rect \leftarrow lidar}^{-1} \mathbf{p}_{rect}, \qquad
\mathbf{p}_{rect} = K^{-1} \left( w \begin{bmatrix} u \cr v \cr 1 \end{bmatrix} - p_{4} \right)
$$

Stereo depth from cameras 2 and 3:

$$
b = t_{2,x} - t_{3,x}, \qquad Z = \frac{f_{x} b}{d}, \qquad d = u_{2} - u_{3}
$$

Label box `(x, y, z, h, w, l, r_y)` (camera frame, bottom centre) → LiDAR box `(x, y, z, l, w, h, yaw)`
(geometric centre):

$$
\mathbf{c}_{lidar} = T_{rect \leftarrow lidar}^{-1} \left( x, \enspace y - \frac{h}{2}, \enspace z \right)^{\top}, \qquad
\mathrm{yaw} = \mathrm{wrap}_{[-\pi, \pi)} \left( -r_{y} - \frac{\pi}{2} \right)
$$

Conventions:
- **Pixels:** integer (u, v) is a pixel centre.
- **Projection validity:** a point projects only if w > 0.1 m.
- **BEV tensors:** laid out `[C, iy, ix]` on the 216 × 248 grid. Plots show x pointing up and y
  pointing left, as seen from above.

## Validation on real KITTI data (`results/kitti/phase_02_validation.json`)

Each gate has a **negative control**: a deliberately wrong variant that must score clearly worse.
This shows the metric can detect a geometry error rather than passing everything.

| Gate | Data | Result | Negative control | Pass rule |
|---|---|---|---|---|
| Discovery | 200 downloaded frames | 200 complete, 0 errors, 0 non-finite points; 101–127 k points per frame (median 121 k); 4 image sizes from 370 × 1224 to 376 × 1241 | — | no errors |
| Calibration | **all 7,481** training files | 7,481 valid. Axes deviate 0.62–0.85° from nominal; baseline 0.532–0.536 m; f_x 707.0–721.5 px; LiDAR→cam translation 0.27–0.34 m | — | every check passes |
| 2D/3D labels | **all** training labels: fully visible, untruncated, z > 2 m | Car (n = 11,219): median IoU **0.990**, p10 0.984. Cyclist (932): 0.979. Pedestrian (2,476): 0.698 ¹ | projecting with P3 instead of P2: Car 0.630, Cyclist 0.346, Pedestrian 0.219 | Car median ≥ 0.80 and ≥ 0.15 above control |
| LiDAR in boxes | 367 Cars (occlusion ≤ 1, truncation ≤ 0.3, < 40 m) in the 200 frames | **99.5 %** contain ≥ 5 points; median 179 points | box shifted one width sideways: median 19 points | ≥ 95 % and above control |
| Stereo vs LiDAR | 20 frames, 3–40 m, outlier = > 10 % relative depth error | median relative error **1.3 %**; outliers 9.0 % (per-frame median) / 10.0 % (pooled mean) at the KITTI calibration | adding ±1° to the extrinsics raises pooled outliers to 13.8–15.9 % (roll), 13.4–15.2 % (yaw) and 44.1–50.4 % (pitch) | minimum within ±0.2° of zero |
| Splits | all 7,481 frames | 3,667 / 3,814 frames, 55 / 86 drives, 0 shared drives, identical on re-run | — | disjoint drives, deterministic |

¹ Pedestrian IoU is lower for a structural reason: annotators draw 2D boxes around limbs, while
the 3D boxes are torso-tight cuboids. The P3 control shows the metric still separates correct
from incorrect projection.

**Alignment residual.** The discrete sweep (0.1° steps) has its minimum at +0.1° on every axis.
A parabola fitted around the minimum puts it at **+0.11° (roll), +0.09° (pitch) and +0.13° (yaw)**
(`parabola_min_deg` in the JSON). Correcting by these would lower the pooled outlier rate only
from 10.04 % to 9.89–9.95 %. A finer run over 40 frames in 0.02° steps
(`python scripts/validate_kitti.py --stereo-frames 40 --max-deg 0.3 --step-deg 0.02`) gave
+0.12°, +0.09° and +0.15°. A convention error (swapped axes, a wrong sign, an inverted
transform) would move the optimum by degrees, or break alignment entirely, so this result
confirms the pipeline. The residual of about 0.1° is consistent with KITTI's calibration accuracy
or a small SGBM bias. It is recorded, not corrected.

## Visualizations (`results/visualizations/phase_02/`)

| File | Shows |
|---|---|
| `lidar_on_image_000095.png` | LiDAR points (coloured by depth) projected into **both** colour cameras, with all 15 ground-truth 3D boxes projected by P2 and P3 |
| `pointcloud_boxes_000095.png` | 3D point cloud with ground-truth boxes; points inside each box drawn in its colour; top view |
| `bev_occupancy_000095.png` | BEV point count and max height on the 0.32 m config grid, with boxes and the camera-2 field of view |
| `sensor_frames_000095.png` | LiDAR origin and all four camera centres and axes, placed by the real calibration (top and side views) |
| `stereo_depth_000095.png` | SGBM disparity; stereo vs LiDAR depth (median error 1.4 %); stereo back-projected into the LiDAR frame overlaid on LiDAR in BEV |
| `kitti_frames.gif` | 30 frames: image with LiDAR and boxes, alongside BEV. The object benchmark's frames are **not** consecutive in time, so this steps through the dataset, not a drive |
| `alignment_perturbation.gif` | One frame with a −2°…+2° yaw error added to the extrinsics: the LiDAR visibly slides off the scene while the boxes (true calibration) stay put |
| `alignment_extrinsic_sweep.png` | Stereo/LiDAR outlier rate vs added roll, pitch and yaw |
| `label_2d3d_consistency.png` | IoU histograms per class, P2 against the P3 control |
| `calibration_statistics.png` | Axis deviation, baseline and f_x across all 7,481 calibration files |

## Commands

```bash
source scripts/activate_env.sh
python scripts/download_kitti.py --subset 200   # ~11 min on this machine (much of it writing 22k small files to /mnt/e)
python scripts/validate_kitti.py                # ~5 min; exits 1 if any gate fails
python scripts/visualize_kitti.py               # ~1 min; --frame NNNNNN --gif-frames N to change
pytest -q                                       # 122 tests, ~4 min
```

## Tests

| File | Covers |
|---|---|
| `tests/unit/test_transforms.py` | rotation direction, rigid inverse (and rejecting non-rigid and reflection matrices), composition order, chain round trip, extra columns, empty inputs |
| `tests/unit/test_projection.py` | **hand-computed** projection with frame-000000 P2; P = K[I\|t] decomposition and baseline; stereo disparity = f_x b / Z; back-projection inverse; **pixel → LiDAR → pixel** with the real calibration; LiDAR axis directions and units; points behind the camera; empty clouds; pixel-centre bounds; invalid disparity |
| `tests/unit/test_boxes.py` | camera↔LiDAR round trip (tilted and real rigs); **devkit corners equal LiDAR corners** index by index; real-rig approximation < 5 cm; the frame-000000 pedestrian; heading convention; corner geometry and winding; points in boxes (rotated, margin, empty); 2D IoU against the annotated box |
| `tests/unit/test_calibration_kitti.py` | parsing the real file; validation passes; camera positions (cam2 left of cam0, ~0.27 m ahead of the LiDAR); malformed, missing and NaN entries; six kinds of deliberate corruption, each detected |
| `tests/unit/test_kitti_dataset.py` | discovery, missing-modality reporting, **lazy loading** (corrupt file not read until accessed), RGB channel order, label parsing with DontCare and scores, empty and odd-sized or NaN point clouds, frame validation, testing split, deterministic random and drive-grouped splits, split files, drive mapping |
| `tests/unit/test_visualization_kitti.py` | every plotting function on a synthetic frame |
| `tests/integration/test_kitti_real.py` | real frames: validation, a plausible number of in-view points, boxes containing points, stereo/LiDAR median error < 5 % (skipped without data) |

## Known limitations

- Results use the **200-frame subset** for checks that need Velodyne or images. Calibration and
  2D/3D label checks cover all 7,481 frames. Training will need `--full`.
- The yaw conversion assumes camera y is anti-parallel to LiDAR z. The resulting error is under
  5 cm at the corners on KITTI's real rig.
- Stereo depth uses Z = f_x b / d and ignores the ~5 mm p₄,z and the ~2 mm Δt_z between cameras 2
  and 3. SGBM fails on textureless and occluded regions (81 % valid pixels on frame 000095), and
  the invalid pixels are masked, not filled.
- About a 0.1° extrinsic residual remains (see above). It is not corrected.
- The drive-aware split differs from the 3,712 / 3,769 split used in most KITTI papers, so
  numbers from it are not directly comparable to published results.
- Writing tens of thousands of small files to the Windows-mounted drive is slow (about 25 ms per
  file).
