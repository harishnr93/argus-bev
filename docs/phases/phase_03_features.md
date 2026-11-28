[← Phase 2](./phase_02_kitti_geometry.md) · [README](../../README.md) · [Phase 4 →](./phase_04_lidar_detector.md)

# Phase 3: RGB and stereo-depth feature extraction

| | |
|:-:|:-:|
| <img src="../../results/visualizations/phase_03/depth_sequence.gif" width="420"><br><sub>SGBM stereo depth over a sequence</sub> | <img src="../../results/visualizations/phase_03/stereo_error_vs_distance.png" width="420"><br><sub>Stereo depth error vs distance (vs LiDAR)</sub> |

## Completed features

| Component | Location | What it does |
|---|---|---|
| Stereo depth | [argus_bev/depth/stereo.py](../../argus_bev/depth/stereo.py) | SGBM disparity; right-image disparity from the mirrored pair; left-right consistency check; Z = f_x b / d with f_x and b from the (resized) P2/P3; range clipping; validity mask with a **reason code** per pixel; heuristic confidence; border padding option; rectification validation |
| Resizing with intrinsics | [geometry/projection.py](../../argus_bev/geometry/projection.py) `resize_projection`, [features/preprocess.py](../../argus_bev/features/preprocess.py) | Every resize updates P with P′ = S P; depth and masks are resampled with pixel-centre nearest neighbour, never blended across edges |
| RGB encoder | [models/encoders/rgb.py](../../argus_bev/models/encoders/rgb.py) | torchvision ResNet-18, ImageNet weights (46.8 MB, hash-checked, in `checkpoints/pretrained/`), multi-scale output (layer2 stride 8, layer3 stride 16), **frozen by default**: no gradients, and BatchNorm stays in eval mode even if `.train()` is called |
| Depth encoder | [models/encoders/depth.py](../../argus_bev/models/encoders/depth.py) | Trainable 4-block CNN, 16/32/32 channels, stride 8 (aligned with RGB layer2), 23,696 parameters. Inputs: min_depth / Z, validity, confidence |
| Feature cache | [features/cache.py](../../argus_bev/features/cache.py), [features/pipeline.py](../../argus_bev/features/pipeline.py) | One `.npz` per frame (atomic writes); the manifest pins a hash of the config, encoder weights and library versions; stale or inconsistent caches are refused |
| Scripts | `cache_features.py`, `evaluate_stereo.py`, `benchmark_features.py`, `visualize_features.py` | Caching; rectification and stereo-vs-LiDAR evaluation; timing and memory; figures and GIF |

## Algorithms

**Rectification validation.** The calibration must give identical K for cameras 2 and 3, and their
offsets must differ only along x (Phase 2 checks). On the images, ORB features are matched between
left and right with a ratio test (0.75). Three conditions must hold:
- The median vertical offset |v_L − v_R| is below 0.5 px, i.e. epipolar lines are image rows.
- The median disparity u_L − u_R is positive.
- Fewer than 5% of matches have a disparity below −1 px.

A first version required 95% of matches to have *positive* disparity. On real data it failed 23
frames even though their median |dv| was 0.0 px: distant points have disparity ≈ 0, and keypoint
quantisation scatters them on both sides of zero. With the cameras swapped, 80–96% of matches are
below −1 px, so the corrected rule still catches a swap (covered by a test).

**Stereo depth.** For each pixel u of the left image:

$$
d_{L}(u) = \mathrm{SGBM}(I_{L}, I_{R}), \qquad
r(u) = \left| d_{L}(u) - d_{R}\big(u - d_{L}(u)\big) \right|, \qquad
Z(u) = \frac{f_{x} b}{d_{L}(u)}, \qquad b = t_{2,x} - t_{3,x}
$$

- **SGBM settings:** semi-global matching, 3-way mode, 128 disparities, block size 5, uniqueness
  ratio 10, speckle filter 100 px / 2. These are fixed in `configs/features/kitti.yaml` and were
  never tuned against LiDAR.
- **Right disparity d_R:** computed by running SGBM on the horizontally mirrored pair (right image
  as the "left" input), so no opencv-contrib dependency is needed.
- **Validity:** a pixel is valid only if all of the following hold:
  1. SGBM found a match (d > 0).
  2. The left-right residual r(u) ≤ 1 px.
  3. 2 m ≤ Z ≤ 80 m. Out-of-range depths are invalidated, not clamped.
- **Reason codes:** every invalid pixel keeps one: no match, LR-inconsistent or out of range.
- **Confidence:** 1 − 0.5 · r/1 px on valid pixels, 0 elsewhere. It's a heuristic, not a
  calibrated probability.

**Border padding.** OpenCV's SGBM returns nothing for the first 128 columns of its input. In the
mirrored right pass, that dead band lands on the right edge of the image. Without a fix, the
LR check then rejects valid left pixels near the right border, because it finds no partner value.
I found this as an orange LR-rejected band in the validity mask. `border_padding` prepends 128
black columns before SGBM and crops them afterwards:

| Setting | Behaviour | Val coverage | Median AbsRel | Mean AbsRel |
|---|---|---|---|---|
| `none` | no padding | 77.8 % | 1.32 % | 4.61 % |
| **`right`** (default) | pad the right pass only: fixes the LR artifact | **81.1 %** | **1.38 %** | **4.95 %** |
| `both` | also pad the left pass: recovers the left border band | 85.2 % | 1.44 % | 5.14 % |

The left pass is padded only together with the LR check. Pixels whose true match lies outside the
right image match into the black band, and only the LR check reliably rejects them (tested: for
u < d the valid fraction is < 5%). Over 40 val frames, padding leaves the error on interior
pixels unchanged (median 1.31% vs 1.32%). The higher overall error comes entirely from the
recovered border pixels, which are harder to match: median 3.1–3.6% vs 1.3%.

**Resizing and intrinsics.** Integer pixel coordinates are pixel *centres*, so resizing
W → W′ (s_x = W′/W) maps u′ + ½ = s_x(u + ½). The projection matrix is updated as:

$$
S = \begin{bmatrix} s_{x} & 0 & \frac{s_{x}-1}{2} \cr 0 & s_{y} & \frac{s_{y}-1}{2} \cr 0 & 0 & 1 \end{bmatrix}, \qquad P' = S P
$$

This updates f_x, f_y, c_x, c_y and p₄ together, and leaves the camera offsets and the baseline
unchanged. Disparities scale with s_x exactly as f_x does, so Z = f_x b / d holds at any
resolution. Tested two ways:
- A Gaussian blob resized with `cv2.resize` lands within 0.05 px of S·(u, v), for shrinking and
  for enlarging.
- Half-resolution matching reproduces the full-resolution depth to within 3%.

**Depth encoder input** (B × 3 × H × W): [min_depth / Z, valid, confidence], all zero on invalid
pixels. Inverse depth matches stereo's roughly uniform error in disparity (∝ 1/Z) and needs no
maximum-depth normaliser.

**What is cached, and why.** Per frame (192 × 624 network input):
- frozen ResNet-18 features: layer2 (128 × 24 × 78, fp16) and layer3 (256 × 12 × 39, fp16);
- stereo depth (fp16), confidence (fp16) and reason codes (uint8), where validity is
  `invalid_reason == 0`;
- the resized P2 and the original image size.

The **depth CNN's outputs are not cached**. The network is trainable and starts from random
weights, so cached outputs would be meaningless now and stale after the first training step. The
expensive part of the depth path is SGBM, at about 100 ms per frame, and its output is cached.

## Leakage controls and terminology

- **Stereo depth is an estimate, not ground truth.** LiDAR projected into camera 2 is a separate
  *sparse reference* (about 5% of pixels). It isn't ground truth either: it comes from a different
  viewpoint and time, and carries the ~0.1° calibration residual from Phase 2.
- **LiDAR is used only by `evaluate_stereo.py`, for measurement.** It never enters the cache or
  any model input, and no stereo parameter was fitted to it.
- **Metrics are reported per split** (train / val). Their agreement (val median AbsRel 1.38% vs
  train 1.40%) is consistent with nothing having been tuned on either split.
- **Split membership is stored per cached frame** in the manifest, so later training code can
  enforce the split.

## Measured results

**Rectification** (`results/features/phase_03_stereo_eval.json`): **200/200 frames pass**.
- Median |dv| is 0.0 px on every frame, with a mean signed dv of −0.006 px.
- The median disparity is at least +2.5 px on every frame.
- Matches below −1 px: at most 3.5% on any frame (limit 5%).

**Stereo vs LiDAR reference.** All 200 frames, depth range 2–80 m, metrics on LiDAR points that
have a valid stereo depth:

| Variant | Split | Coverage | AbsRel median | AbsRel mean | RMSE | Within 5 % | Within 10 % | CPU time |
|---|---|---|---|---|---|---|---|---|
| **full res, LR check, right padding (default)** | val | **81.1 %** | **1.38 %** | **4.95 %** | **3.56 m** | **81.9 %** | **90.9 %** | 108 ms |
| | train | 81.7 % | 1.40 % | 4.85 % | 3.73 m | 81.1 % | 90.7 % | |
| full res, no LR check | val | 85.3 % | 1.45 % | 5.95 % | 3.99 m | 80.1 % | 89.3 % | 40 ms |
| half res, LR check, right padding | val | 76.3 % | 1.91 % | 5.98 % | 3.83 m | 76.8 % | 88.5 % | 24 ms |

Effect of each choice:
- **LR check:** lowers the mean error (5.95% → 4.95%) and the RMSE (3.99 → 3.56 m), for 4 points
  of coverage.
- **Half resolution:** 4.5× faster, at the cost of accuracy.

**Error grows with distance** (default, val):

| Distance | Coverage | Median AbsRel |
|---|---|---|
| 2–10 m | 78.9 % | 0.78 % |
| 10–20 m | 82.6 % | 1.50 % |
| 20–40 m | 82.5 % | 3.93 % |
| 40–80 m | 81.8 % | 8.18 % |

This is expected. A fixed disparity error δd gives a relative depth error δZ/Z = Z δd / (f_x b),
so the relative error grows linearly with Z.

**Mean pixel fractions (default, val):** 69.4% valid, 20.6% no SGBM match (including the left
128-column band), 5.4% LR-inconsistent, 4.6% outside 2–80 m (mostly sky).

**Timings and memory** (`results/benchmarks/phase_03_feature_benchmark.json`, GTX 1650 Ti; CPU
timings exclude the first frame):

| Stage | Time | Peak GPU memory |
|---|---|---|
| Stereo, full res, LR check (SGBM 42 + LR pass 78 + conversion 3 ms) | 124 ms | — |
| Stereo, full res, no LR check | 42 ms | — |
| Stereo, half res, LR check / no LR check | 24 / 10 ms | — |
| ResNet-18, 192 × 624, FP32 (incl. copy to CPU) | **5.7 ms** | **27.7 MB** allocated / 48 MB reserved |
| ResNet-18, 384 × 1248, FP32 | 13.8 ms | 77.5 MB / 104 MB |
| ResNet-18, AMP FP16 (192 × 624 / 384 × 1248) | 16.2 / 57.7 ms | 21.3 / 53.2 MB |
| Depth CNN forward + backward (192 × 624 / 384 × 1248) | 4.3 / 7.2 ms | — |

- **AMP is again 3–4× slower than FP32** on this GPU, consistent with Phase 1, so the encoder runs
  in FP32.
- **Inside the caching loop** the RGB step measures a 24 ms median (p95 99 ms). That figure also
  includes the host-to-device copy and competes with the multithreaded SGBM for CPU time. The
  first frame takes 3.9 s (cuDNN start-up).
- **Whole caching run:** 200 frames in 61.6 s (≈ 0.31 s per frame: reading 113 ms, stereo 100 ms,
  RGB 24 ms, writing 34 ms; medians). Peak GPU memory was 27.7 MB allocated / 48 MB reserved.
- **Disk:** 1.26 MB per frame. By array: layer2 468 KB, layer3 234 KB, depth 234 KB, confidence
  234 KB, reason codes 117 KB. That's 252 MB for the 200 frames, **projected 9.2 GB for all 7,481
  training frames**.

## Visualizations (`results/visualizations/phase_03/`)

| File | Shows |
|---|---|
| `stereo_pair_000008.png` | Left and right images, image rows as epipolar lines, and the 40 best ORB matches (median \|dv\| = 0.00 px) |
| `stereo_maps_000008.png` | Disparity; depth (black = invalid); validity mask coloured by reason, with percentages; confidence |
| `stereo_pointcloud_000008.png` | Stereo depth back-projected to 3D in the LiDAR frame, coloured by depth; top view with LiDAR overlaid as a reference |
| `rgb_activations_000008.png` | Frozen ResNet-18 layer2 and layer3: L2-norm heat map over the image, and the three highest-variance channels |
| `depth_sequence.gif` | 24 frames: 6 sequences × 4 **consecutive** stereo pairs (t−3 … t, from `prev_2`/`prev_3`); image, depth and invalid-reason mask |
| `stereo_error_vs_distance.png` | Median AbsRel and coverage vs distance for every variant, train and val |
| `rectification_vertical_residual.png` | Median \|v_L − v_R\| for all 200 frames |
| `feature_benchmark.png` | Stereo stage timings, RGB encoder latency and peak memory |

## Commands

```bash
source scripts/activate_env.sh
python scripts/download_kitti.py --prev-frames 3 8 21 41 58 68   # consecutive pairs for the GIF (~41 MB)
python scripts/cache_features.py --split all       # ~62 s for 200 frames; downloads ResNet-18 weights once (46.8 MB)
python scripts/evaluate_stereo.py                  # ~5 min; rectification + stereo vs LiDAR, per split; exits 1 if a frame fails rectification
python scripts/benchmark_features.py               # ~1 min; timings, peak GPU memory, disk usage
python scripts/visualize_features.py --frame 000008
pytest -q                                          # 154 tests, ~3.5 min
# Options:
python scripts/cache_features.py --set features.image_hw=[384,1248] features.cache_dir=data/cache/features/kitti_384x1248   # full resolution
python scripts/cache_features.py --set stereo.scale=0.5        # half-resolution matching (4.5x faster, less accurate)
python scripts/cache_features.py --device cpu --no-pretrained --limit 2   # CPU / offline smoke run
```

## Output files

| File | Content |
|---|---|
| `data/cache/features/kitti_rgb_stereo_192x624/` | `manifest.json` (spec, hash, layout, per-frame split) and one `NNNNNN.npz` per frame (git-ignored) |
| `results/features/phase_03_cache_run.json` | Caching run: per-stage timings, peak GPU memory, disk usage |
| `results/features/phase_03_stereo_eval.json` | Rectification per frame; stereo metrics per variant, split and distance bin |
| `results/benchmarks/phase_03_feature_benchmark.json` | Stereo, RGB and depth-CNN timings, peak memory, cache disk usage per array |
| `checkpoints/pretrained/resnet18-f37072fd.pth` | ImageNet weights (git-ignored) |

## Tests

| File | Covers |
|---|---|
| `tests/unit/test_stereo.py` | Z = f_x b / d numerics; invalid, zero, negative and NaN disparities; SGBM recovers a known disparity (± 0.25 px); right disparity; LR residual; end-to-end depth; **half resolution with a scaled f_x gives the same depth**; range clipping; LR rejection; border-padding artifact and out-of-view rejection; rectification check catches a 3-row shift and swapped cameras |
| `tests/unit/test_resize_intrinsics.py` | **S matches `cv2.resize` pixel positions** (3 size pairs); P′ = S P equals projecting then resizing; offsets, baseline and f_x/f_y after a resize; nearest-neighbour depth never blends across edges; network-size checks |
| `tests/unit/test_encoders.py` | ResNet-18 output shapes and strides; frozen encoder (no grads, BatchNorm statistics unchanged after `.train()`); uint8 and float inputs agree; pretrained weights load (skipped if not downloaded); depth-input encoding; depth-CNN shape, gradients and size limit |
| `tests/unit/test_feature_cache.py` | Round trip, dtypes, atomic writes; stale spec refused and overwrite rebuilds; layout mismatch detected on save and on load; **cache equals recomputation** (CPU pipeline) |
| `tests/integration/test_feature_scripts_cpu.py` | `cache_features.py` on CPU with random weights on a synthetic KITTI tree; manifest records the split |

## Known limitations

- **Subset data:** results use the 200-frame subset. The six `prev` sequences are 4 frames long,
  which is all KITTI's object benchmark provides.
- **Stereo coverage:** SGBM fails on textureless, reflective and occluded regions (20% no match),
  and the left 128-column band is unsearched by default (`border_padding: both` recovers 58% of it
  at about 2.5× the error).
- **Confidence is a heuristic** derived from the LR residual, not a calibrated probability.
- **Depth-map resizing:** the stereo depth is computed at full resolution and resampled to
  192 × 624 with nearest neighbour, so thin structures can disappear at the lower resolution.
- **ResNet-18 is ImageNet-trained and frozen,** so no KITTI-specific image features are learned.
  Unfreezing is a config switch, but costs memory.
- **Disk:** the full-dataset cache is projected at 9.2 GB. It needs the `--full` KITTI download
  first.
