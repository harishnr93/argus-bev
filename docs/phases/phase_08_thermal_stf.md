[← Phase 7](./phase_07_reliability.md) · [README](../../README.md) · [Phase 9 →](./phase_09_uncertainty.md)

# Phase 8: Real thermal infrared on Seeing Through Fog (LiDAR + thermal fusion)

| | |
|:-:|:-:|
| <img src="../../results/visualizations/phase_08/thermal_fusion.gif" width="420"><br><sub>22 consecutive real dense-fog frames: RGB, thermal, BEV detections and the learned per-cell thermal weight</sub> | <img src="../../results/visualizations/phase_08/rgb_thermal_pairs.png" width="420"><br><sub>Real RGB / thermal pairs: clear day, clear night, dense fog, snow at night</sub> |

KITTI has no thermal camera. Phase 8 therefore uses **Seeing Through Fog (STF / DENSE)**, which records a
real far-infrared camera next to LiDAR and stereo RGB. **No thermal image is synthesised anywhere.**
Pseudo-thermal colour maps of RGB images are not used either.

The phase builds:
- an STF adapter (LiDAR, RGB, FIR, labels, official splits);
- an **estimated** thermal calibration (STF releases none), validated on held-out frames;
- bit-depth-correct thermal normalisation and a small trainable thermal CNN;
- LiDAR-anchored thermal-to-BEV projection with presence and validity masks;
- three LiDAR + thermal fusion variants, compared with LiDAR-only on identical frames, in every weather.

> **Result in brief** (details and confidence intervals below):
> - **Thermal gives no measurable detection gain on STF.** On every split the paired 95 % CI of
>   *(thermal variant − LiDAR-only)* in 3D AP contains 0, or is negative. Concat is significantly worse
>   on clear val (−2.4 [−4.5, −0.4]) and rain (−4.5 [−9.0, −1.0]). Attention and reliability are
>   +1.7–1.8 on clear test, but the CIs touch 0. Dense fog, where thermal should help most, gives
>   +0.2 to +1.4, with every CI including 0.
> - **Removing thermal at test time changes nothing significant** (all with-vs-without CIs include 0).
>   The reliability model gives thermal a mean weight of **0.065** in clear weather and **0.069** in
>   dense fog. The fusion has learned to rely on LiDAR.
> - **Why:** in fog and snow the camera's automatic gain collapses thermal contrast (median image std
>   13–15 → 5–6 grey levels). The thermal FOV is narrow (27° vs 44° RGB; 73 % of evaluable cars have their
>   centre in the thermal image). The calibration is estimated, not factory-measured. Most of the
>   LiDAR-only error is vertical (z precision), which a 2D thermal image cannot fix.
> - **Calibration:** the warm-body estimate (f = 1332 px ≈ 22.6 mm, rotation correction 1.4°) beats every
>   nominal lens on held-out frames: warm contrast 0.530 vs 0.289 for the best nominal lens (19 mm),
>   improvement +0.24 [+0.15, +0.33].
> - **STF AP is not comparable with KITTI AP** (see [below](#why-stf-ap-is-not-comparable-with-kitti-ap)).

## Data provenance and access

- **Dataset:** Seeing Through Fog / DENSE (Bijelic et al., CVPR 2020, [arXiv:1902.08913](https://arxiv.org/abs/1902.08913)).
  Code and splits: [princeton-computational-imaging/SeeingThroughFog](https://github.com/princeton-computational-imaging/SeeingThroughFog).
- **Access:** registration on the [DENSE datasets page](https://www.uni-ulm.de/en/in/institute-of-measurement-control-and-microtechnology/research/data-sets/dense-datasets/).
  Research use only; no redistribution. Download links are signed and expire.
  - The link files are kept in the git-ignored `others_/` folder.
  - Data, archives and checkpoints are never committed.
- **Extraction:** [scripts/prepare_stf.py](../../scripts/prepare_stf.py) reads the split zips with CRC
  checks and zip-slip protection. It also builds the camera-FOV LiDAR cache, with atomic writes; truncated
  cache files are detected and reported.

| Folder (`data/seeingthroughfog_native/`) | Contents | Used for |
|---|---|---|
| `lidar_hdl64_strongest/` | HDL-64, float32 (N, 5), sensor ≈ 2.15 m above the road | LiDAR branch |
| `fir_axis/` (12,974 images) | Axis Q1922 FIR, 640 × 480, **8-bit with automatic gain control** (`.tiff`) | thermal branch |
| `cam_stereo_left_lut/`, `cam_stereo_right_lut/` (12,997 each) | Rectified, tone-mapped 1024 × 1920 RGB | visualisation, label checks (no RGB fusion on STF yet) |
| `cam_stereo_sgm/` | Stereo depth from the release | downloaded, not used yet |
| `gt_labels/`, `splits/`, `calib_*.json` | 3D boxes in the left camera frame, official splits by recording, RGB intrinsics and tf tree | labels, splits, geometry |

**Checks on the real data** ([stf_validation.json](../../results/metrics/phase_08/stf_validation.json)): all gates pass on 300 val frames with 1,171 LiDAR-visible cars.
- **Calibration:** rigid LiDAR→camera transform; rectified stereo with identical intrinsics; 0.203 m baseline; camera axes.
- **Box convention:** bottom-centre z, KITTI-style yaw. Median 2D IoU of the projected boxes with the
  label boxes is 0.87, and 87 % of cars have ≥ 5 LiDAR points.
- **Images:** gate checks on the RGB images.

## Thermal calibration (estimated, because STF releases none)

The release has **no FIR intrinsics** and only a nominal axis-permutation extrinsic in the tf tree. The
thermal camera is **not** assumed to share the RGB camera's intrinsics or extrinsics.

**Model:**
- pinhole, 640 × 480, no distortion;
- translation from the nominal tf tree;
- unknowns: focal length f, principal point, and a small rotation correction to the nominal extrinsic.

**Objective (warm-body alignment)**, in [argus_bev/calibration/thermal.py](../../argus_bev/calibration/thermal.py) and [scripts/calibrate_thermal.py](../../scripts/calibrate_thermal.py):
- Pedestrians are warmer than their surroundings in LWIR.
- Each labelled 3D pedestrian box (≤ 30 m, thermal image std ≥ 3) is projected into the thermal image.
- The score is the box-vs-surrounding-ring heat contrast. A box that misses the image scores −0.5.
- All candidates are scored on a **common target set**: the targets visible at a reference f = 1400 px.
  Otherwise, short focal lengths would win simply because more boxes fall inside the image.
- Search: a grid over f ∈ [500, 2400] px (20 values), pitch −8..6° and yaw −8..8°, then coordinate descent.
- Fit and validation use different frames: 455 fit targets, 304 held-out validation targets.

**Why not edges?**
- An edge-alignment objective (LiDAR depth discontinuities vs thermal gradients) was tried first.
- Its optimum is degenerate (f ≈ 594 px, yaw −10°), and overlays show it is misaligned.
- It is kept only as an independent check.

| Held-out validation (304 targets, 116 edge frames) | Estimate | Nominal 10 mm | Nominal 19 mm | Nominal 35 mm |
|---|---|---|---|---|
| Warm-body contrast (higher is better) | **0.530** | 0.073 | 0.289 | 0.012 |
| Edge score (independent check, higher is better) | **0.099** | 0.066 | 0.081 | 0.058 |
| Median LiDAR-edge → thermal-edge distance (px) | **6.20** | 6.39 | 6.39 | 7.00 |

**Result:**
- **Estimate:** f = 1331.6 px (implied lens 22.6 mm for 17 µm pixels), cx = 326, cy = 240, rotation correction
  (−1.0°, −1.0°, 0.06°), 1.42° in total.
- **Improvement over the best nominal lens:** +0.241, bootstrap CI [+0.152, +0.332].
- **Perturbation test:** the estimate beats 11 of 12 perturbations (±3 % f, ±8 px principal point, ±1° per
  axis). The exception, cx + 8 px, scores 0.532 vs 0.530.
- **Caveat:** a box is warmer than a box shifted sideways by its own width in only 54 % of cases. The
  alignment is good on average but not pixel-exact per object.
- **Files:** [thermal_calibration.json](../../results/metrics/phase_08/thermal_calibration.json);
  the calibration used by the models is [configs/stf/thermal_calibration_estimated.json](../../configs/stf/thermal_calibration_estimated.json).

<img src="../../results/visualizations/phase_08/thermal_lidar_projection.png" width="860"><br>
<sub>LiDAR points projected into real thermal images with the nominal 19 mm lens vs the estimated calibration (val frames)</sub>

## Thermal intensity: bit depth and weather

[argus_bev/models/encoders/thermal.py](../../argus_bev/models/encoders/thermal.py) `normalize_thermal`:
- **What the camera stores:** 8-bit grey with automatic gain control, not radiometric temperature.
- **Normalisation:** each image is mapped to [0, 1] with its own p1 / p99 percentiles.
- **Bit depth:** 8-bit and 16-bit inputs are converted to float32 exactly, so 16-bit resolution is preserved
  (tested). Palette and colour images are rejected.
- **Flat images:** an image with no contrast becomes zeros and is flagged as not informative.

| Split | Median image std (grey levels) |
|---|---|
| Clear day / night | 13.1 / 14.5 |
| Rain | 12.1 |
| Light fog | 6.5 |
| Dense fog | 5.6 |
| Snow day / night | 4.8 / 5.1 |

Fog and snow shrink the used grey-level range from about 62–75 levels to 21–27. Some dense-fog frames
contain only fixed-pattern stripe noise ([rgb_thermal_pairs.png](../../results/visualizations/phase_08/rgb_thermal_pairs.png)).
Others still show pedestrians and hot vehicles ([thermal_fusion.gif](../../results/visualizations/phase_08/thermal_fusion.gif)).
Details: [thermal_intensity_stats.json](../../results/metrics/phase_08/thermal_intensity_stats.json).

<img src="../../results/visualizations/phase_08/thermal_intensity_distributions.png" width="860"><br>
<sub>Raw thermal intensity distributions per weather split</sub>

**Coverage** ([thermal_coverage.json](../../results/metrics/phase_08/thermal_coverage.json)):
- thermal HFOV 27.0° vs RGB 44.3°;
- of 856 clear-test cars inside the detection range and the RGB FOV, **73.2 %** have their centre inside
  the thermal image.

## What was built

| Component | Location | What it does |
|---|---|---|
| STF frames and calibration | [argus_bev/datasets/stf.py](../../argus_bev/datasets/stf.py), [argus_bev/calibration/stf.py](../../argus_bev/calibration/stf.py) | Frame reader (LiDAR, RGB, FIR, labels), tf tree, rectified P2, STF difficulty definitions |
| STF LiDAR dataset | [argus_bev/datasets/stf_lidar.py](../../argus_bev/datasets/stf_lidar.py) | Camera-FOV LiDAR cache with corruption check; official splits |
| Thermal calibration | [argus_bev/calibration/thermal.py](../../argus_bev/calibration/thermal.py), [scripts/calibrate_thermal.py](../../scripts/calibrate_thermal.py) | `ThermalCalibration`, projection, warm-body objective, edge check, fit and validation |
| Thermal encoder | [argus_bev/models/encoders/thermal.py](../../argus_bev/models/encoders/thermal.py) | `normalize_thermal`; input = [intensity, 5 × 5 local contrast]; 3 stride-2 Conv-BN-ReLU blocks + 1 refinement block → stride 8, 32 channels; trained from scratch |
| Thermal → BEV | [argus_bev/models/fusion_detector.py](../../argus_bev/models/fusion_detector.py) `thermal_bev` | LiDAR-anchored painting (below) |
| Fusion dataset | [argus_bev/datasets/stf_fusion.py](../../argus_bev/datasets/stf_fusion.py) | LiDAR + thermal samples, 4-entry presence (lidar, rgb, depth, thermal), seeded thermal dropout, `drop_thermal` for evaluation; the thermal pose follows the LiDAR augmentation |
| Fusion | [argus_bev/fusion/reliability_fusion.py](../../argus_bev/fusion/reliability_fusion.py) | The Phase 5–7 fusion modules, with thermal as a fourth modality with its own quality cues |
| Configs | [configs/stf/](../../configs/stf/) | `pillars_car.yaml` (STF LiDAR baseline), `fusion_base.yaml`, `lidar_only`, `lidar_thermal_{concat,attention,reliability}` |
| Experiments | [scripts/run_thermal_experiments.sh](../../scripts/run_thermal_experiments.sh), [scripts/evaluate_detector.py](../../scripts/evaluate_detector.py) | Train, then evaluate on 6 splits plus 2 no-thermal ablations (`--split`, `--stf-splits`, `--set`, `--tag`) |
| Benchmark | [scripts/analyze_thermal_results.py](../../scripts/analyze_thermal_results.py) | Rebuilds the matches from the saved predictions, checks them against the reported AP (max deviation 0.0014), runs paired frame bootstraps |
| Figures | [scripts/visualize_thermal.py](../../scripts/visualize_thermal.py), [scripts/visualize_thermal_models.py](../../scripts/visualize_thermal_models.py) | All Phase 8 figures and the GIF |
| Profiling | [scripts/profile_thermal.py](../../scripts/profile_thermal.py) | GPU latency and memory per variant |

### Thermal to BEV (LiDAR-anchored)

A thermal image has no depth. Rather than guess one, each in-range LiDAR point is used as the anchor:
1. Transform the point with the estimated `T_thermal_from_lidar`.
2. Keep it if z > 1 m and it lands inside the 640 × 480 image.
3. Bilinearly sample the thermal CNN features and the raw intensity and contrast at that pixel.
4. Average the samples per BEV cell (144 × 144, 0.32 m).

Per cell this gives:
- 32 thermal features;
- a log point count;
- intensity and contrast cues;
- a **validity mask**: thermal present, and at least one LiDAR point in the cell is seen by the thermal camera.

When thermal is absent (presence 0), every thermal output is exactly zero and its fusion weight is 0.
The model then runs on LiDAR alone. RGB and depth are not loaded on STF and are marked absent, never filled in.

## Compared variants (identical protocol)

| Variant | Fusion | Thermal dropout (training) |
|---|---|---|
| `lidar_only` | Same fusion model, LiDAR only (controls for the extra 6 epochs) | – |
| `lidar_thermal_concat` | Masked concatenation + 1 × 1 conv (Phase 5) | 0 |
| `lidar_thermal_attention` | Local window cross-attention, LiDAR queries (Phase 6) | 0 |
| `lidar_thermal_reliability` | Reliability-guided attention, per-cell weights from quality cues (Phase 7) | 0.2 |

**Common settings:**
- **Initialisation:** the STF LiDAR baseline (`checkpoints/stf_pillars_car_r46`, 20 epochs, 32.08 % 3D AP on clear val).
- **Schedule:** 6 epochs, learning rate 0.001.
- **Data and evaluation:** same clear-weather split (3,526 train / 808 val frames), same 46 m BEV, same evaluator.

**Evaluation sets:**
- clear val, clear test;
- light fog, rain, snow, dense fog (the adverse-weather test splits; never used for training).

The test numbers come from the final checkpoint; no model was selected on test data.

## Why STF AP is not comparable with KITTI AP

- **Annotation:** different labelling team and protocol; boxes in the left-camera frame of a different rig;
  STF class names are mapped to Car.
- **Labelled frames:** one every 10 sensor frames, so consecutive labelled frames are less correlated
  than KITTI's.
- **Range:** 46 m forward and ±23 m lateral here, vs 40.96 m for our KITTI runs. The sensor is at a different
  height, and the z range is shifted.
- **Difficulty:** the KITTI moderate/hard pixel-height thresholds are scaled by the focal-length ratio
  (2356 vs 721 px) and use STF occlusion and truncation fields.
- **Splits:** by recording and weather; validation and test are clear weather only, and adverse
  weather is test-only.
- **Evaluator:** our AP|R40 implementation, applied identically to every model here.

STF numbers are comparable only with each other: same frames, same evaluator.

## Results

### Detection (Car, 3D AP|R40 moderate, IoU 0.7; 95 % frame-bootstrap CI, 1000 resamples)

[benchmark.json](../../results/metrics/phase_08/benchmark.json)

| Variant | val clear (808) | test clear (1882) | light fog (1052) | rain (282) | snow (4733) | dense fog (887) |
|---|---|---|---|---|---|---|
| LiDAR-only | **32.98** | 31.00 | 28.39 | **29.31** | 24.48 | 12.39 |
| + thermal concat | 30.63 | 30.84 | 26.90 | 24.86 | 23.79 | **13.79** |
| + thermal attention | 31.77 | 32.73 | **28.81** | 26.76 | **25.57** | 13.47 |
| + thermal reliability | 31.97 | **32.79** | 28.30 | 26.06 | 25.44 | 12.55 |

BEV AP moderate, IoU 0.7:

| Variant | val clear | test clear | light fog | rain | snow | dense fog |
|---|---|---|---|---|---|---|
| LiDAR-only | 63.89 | 65.44 | **64.90** | **66.06** | 61.36 | 35.61 |
| + thermal concat | **64.07** | 65.42 | 64.66 | 62.59 | 62.21 | **35.98** |
| + thermal attention | 63.96 | **66.35** | 63.91 | 64.93 | **62.36** | 35.14 |
| + thermal reliability | 62.76 | 66.09 | 64.02 | 63.75 | 62.12 | 33.87 |

**Paired difference vs LiDAR-only** (3D AP mod. 0.7, same resampled frames; * = CI excludes 0):

| Variant | val clear | test clear | light fog | rain | snow | dense fog |
|---|---|---|---|---|---|---|
| concat | −2.36 [−4.52, −0.35] * | −0.16 [−1.62, +1.70] | −1.50 [−4.48, +0.92] | −4.45 [−9.00, −1.01] * | −0.69 [−2.08, +0.18] | +1.40 [−0.71, +3.36] |
| attention | −1.21 [−2.60, +1.35] | +1.73 [−0.26, +2.71] | +0.41 [−2.07, +2.63] | −2.55 [−5.94, +0.89] | +1.09 [−0.30, +2.03] | +1.08 [−1.02, +2.59] |
| reliability | −1.01 [−2.38, +1.41] | +1.79 [−0.12, +2.85] | −0.09 [−2.58, +1.65] | −3.24 [−7.36, +1.00] | +0.96 [−0.15, +2.24] | +0.16 [−1.69, +1.93] |

**With vs without thermal, same model** (`fusion.drop_thermal=true` at test time):

| Variant | test clear | dense fog |
|---|---|---|
| concat | −0.94 [−1.36, +0.26] | 0.00 [−0.68, +0.54] |
| attention | −0.16 [−1.58, +0.56] | −0.74 [−2.14, +0.48] |
| reliability (trained with thermal dropout) | −0.34 [−1.44, +0.07] | +0.30 [−0.56, +1.19] |

All three models run without thermal and lose nothing significant. Thermal is therefore safe to lose, but
it is not being used.

<img src="../../results/visualizations/phase_08/benchmark_weather.png" width="860"><br>
<sub>3D and BEV AP per weather split, same frames for every model</sub>

### Does the fusion use thermal?

Reliability model, 200 frames per split, BEV cells where LiDAR and thermal are both valid
([thermal_reliability_weights.json](../../results/metrics/phase_08/thermal_reliability_weights.json)):

| Split | Cells | Mean w_thermal | p95 | Max | Mean w_LiDAR |
|---|---|---|---|---|---|
| Clear test | 139,598 | 0.065 | 0.130 | 0.347 | 0.935 |
| Dense fog | 93,707 | 0.069 | 0.140 | 0.330 | 0.931 |

The weight barely changes between clear weather and dense fog. LiDAR stays at 0.93 even in fog, where the
LiDAR-only AP falls from 31 to 12.

### Where the LiDAR-only error is

[stf_baseline_error_diagnosis.json](../../results/metrics/phase_08/stf_baseline_error_diagnosis.json),
[stf_label_vertical_tightness.json](../../results/metrics/phase_08/stf_label_vertical_tightness.json)

- **The gap is vertical.** The 3D vs BEV gap at IoU 0.7 comes from height:
  - matched cars have median IoU 0.629 in 3D and 0.759 in BEV;
  - replacing predicted z and h by the label's gives 0.759, which closes the gap;
  - mean absolute z error is 0.131 m.
- **The labels are vertically tight:** box tops are 0.039 m above the highest LiDAR point and bottoms
  0.016 m from the ground (171 cars). So the limit is the detector's z precision.
- **Thermal can't fix it:** a 2D thermal image projected through LiDAR anchors adds no height information.

### GPU, latency and memory (GTX 1650 Ti, FP32, batch 1, worst-case val frame with 3,191 pillars)

[phase_08_thermal_profile.json](../../results/benchmarks/phase_08_thermal_profile.json)

| Variant | Params | Inference (min of 40) | Inference peak | Train step (min of 40) | Train peak | Thermal branch | Training throughput |
|---|---|---|---|---|---|---|---|
| LiDAR-only | 2,170,921 | 15.5 ms | 108 MB | 42.7 ms | 269 MB | – | 16–18 fr/s |
| concat | 2,225,513 | 22.3 ms | 109 MB | 59.8 ms | 306 MB | 9.25 ms | 11–12 fr/s |
| attention | 2,214,667 | 26.8 ms | 114 MB | 69.7 ms | 345 MB | 9.59 ms | 11–12 fr/s |
| reliability | 2,224,957 | 37.1 ms | 116 MB | 77.3 ms | 363 MB | 9.77 ms | 11–12 fr/s |

- **Thermal branch cost:** about 9–10 ms per frame (CNN on 640 × 480 + per-point sampling), plus about 50 k
  parameters.
- **Memory:** every variant stays below 370 MB of the 3.2 GB budget.

### Visualizations (`results/visualizations/phase_08/`)

| File | Shows |
|---|---|
| [rgb_thermal_pairs.png](../../results/visualizations/phase_08/rgb_thermal_pairs.png) | Real RGB / thermal pairs (clear day, clear night, dense fog day, snow night); thermal shown as fed to the model |
| [thermal_intensity_distributions.png](../../results/visualizations/phase_08/thermal_intensity_distributions.png) | Raw intensity histograms and per-image std per weather split |
| [thermal_lidar_projection.png](../../results/visualizations/phase_08/thermal_lidar_projection.png) | LiDAR → thermal projection: nominal 19 mm vs estimated calibration |
| [thermal_bev_features.png](../../results/visualizations/phase_08/thermal_bev_features.png) | Thermal BEV intensity, features, validity mask and learned thermal weight |
| [detections_rgb_vs_thermal.png](../../results/visualizations/phase_08/detections_rgb_vs_thermal.png) | LiDAR-only vs LiDAR + thermal detections drawn on RGB and on thermal |
| [thermal_fusion.gif](../../results/visualizations/phase_08/thermal_fusion.gif) | 22 consecutive real dense-fog frames (`2018-10-08_08-50-46`): RGB, thermal, BEV detections, w_thermal |
| [benchmark_weather.png](../../results/visualizations/phase_08/benchmark_weather.png) | AP per weather split with CIs |

| | |
|:-:|:-:|
| <img src="../../results/visualizations/phase_08/thermal_bev_features.png" width="420"><br><sub>Thermal BEV features and learned thermal weight</sub> | <img src="../../results/visualizations/phase_08/detections_rgb_vs_thermal.png" width="420"><br><sub>Detections on RGB and on thermal</sub> |

## Commands

```bash
source scripts/activate_env.sh
# 1. extract the downloaded archives (CRC-checked) and build the camera-FOV LiDAR cache
python -I scripts/prepare_stf.py --archives ../argus_data/seeingthroughfog_archives --out data/seeingthroughfog_native \
    --folders lidar_hdl64_strongest fir_axis cam_stereo_left_lut cam_stereo_right_lut --fov-cache
# 2. STF LiDAR baseline (20 epochs) - initialisation for every Phase 8 variant
python -m argus_bev.training.train_detector --config configs/stf/pillars_car.yaml --root data/seeingthroughfog_native
# 3. estimate and validate the thermal calibration (~33 min, CPU)
python scripts/calibrate_thermal.py
# 4. four variants: train (~6 epochs each) + 6 splits + 2 no-thermal ablations
bash scripts/run_thermal_experiments.sh
# 5. benchmark with paired bootstrap CIs (1000 resamples, ~1.5 h CPU)
python scripts/analyze_thermal_results.py
# 6. figures, GIF and GPU profile
python scripts/visualize_thermal.py data
python scripts/visualize_thermal.py models
python scripts/profile_thermal.py
pytest -q
```

## Tests

| File | Covers |
|---|---|
| `tests/unit/test_thermal.py` (18 tests) | **Bit depth:** 16-bit resolution preserved, uint8 / float / flat images; palette and unsupported dtypes rejected. **Encoder** output shape. **Calibration:** save/load round trip, projection, rotation correction moves points by f·tan(angle). **Warm-body score** for hits and misses. **Projection:** a hot patch at a known LiDAR point lands in the expected BEV cell. **Augmentation:** the thermal pose is undone correctly. **Without RGB:** forward and backward for all 4 STF variants with no RGB keys. **Without thermal:** the image is ignored (presence 0 = 3-entry presence), while a present image changes the output; reliability weight 0 when absent. **Dropout:** deterministic, correct rate. **Real STF sample:** shapes, presence, `drop_thermal` zeros, RGB request raises |
| `tests/unit/test_stf.py` (12 tests) | Label parsing, calibration consistency (rigid transforms, rectification, axes), box convention, splits, FOV cache |

Result: **280/280 tests pass on CUDA; 276 pass + 4 skipped (CUDA-only) with the GPU hidden.**

## Known limitations

- **Estimated thermal calibration.** STF releases no FIR intrinsics. The warm-body estimate is validated
  on held-out frames, but:
  - it is not a factory calibration;
  - the translation is nominal and lens distortion is ignored;
  - the per-object alignment is loose (a box is warmer than its shifted control in only 54 % of cases).
- **The thermal signal is weak where it should help.** The data is 8-bit with automatic gain control, not
  radiometric. Fog and snow collapse the contrast, and some dense-fog frames show only stripe noise.
- **Narrow thermal FOV.** About 27 % of evaluable cars are outside the thermal image.
- **The fusion ignores thermal** (w_thermal ≈ 0.07) under the detection loss alone. Untested ideas:
  - thermal-specific auxiliary supervision (e.g. pedestrian/vehicle heat masks);
  - training on adverse weather;
  - classes where heat matters more (pedestrians).
- **Single training runs.** The CIs cover test-frame sampling, not seed variance. Differences of 1–2 AP
  points are within run-to-run noise.
- **Car only.** No RGB or depth fusion on STF yet, although the stereo images and SGM depth are downloaded.
- **Not comparable with KITTI** (see [above](#why-stf-ap-is-not-comparable-with-kitti-ap)).
