[← Phase 9](phase_09_uncertainty.md) · [README](../../README.md) · [Phase 11 →](phase_11_evaluation_optimisation.md)

# Phase 10: Reproducible robustness benchmark

Phase 10 is a paired clean/corrupted benchmark for multimodal BEV 3D detection. It covers 25 corruptions
(RGB, stereo depth, LiDAR, thermal, assumed calibration, physical sensor motion), 3 physically parameterised
severities, and seeds keyed by frame id. Each run writes an experiment manifest. The pipeline aggregates
everything automatically: paired-bootstrap CIs, CSV/JSON reports, figures, failure galleries selected from
the data, and sensor-failure GIFs.

Five models are compared under identical training and evaluation conditions:
- LiDAR-only;
- concatenation fusion;
- cross-attention fusion;
- reliability-guided fusion;
- reliability-guided fusion with modality-dropout training.

The benchmark runs on KITTI (LiDAR + RGB + stereo depth) and on Seeing Through Fog (LiDAR + real thermal IR).
A third track measures uncertainty calibration under corruption.

<p align="center">
  <img src="../../results/visualizations/phase_10/kitti/camera_failure.gif" width="100%" alt="Camera failing: occlusion grows, then RGB and depth are lost"><br>
  <sub>Real consecutive KITTI val frames. The camera degrades (lens occlusion 10 → 25 → 50 %, then no RGB and no depth); every model sees identical inputs</sub>
</p>

## Headline results

All results are on KITTI val (500 frames, Car, 3D AP moderate, IoU 0.7) with 95 % paired frame-bootstrap CIs.
Each model is a single training run.

1. **Modality-dropout training is the only fusion model that never falls below LiDAR-only.**
   - Across all 36 camera, depth and calibration conditions, reliability + dropout is significantly above
     LiDAR-only in 35 and never significantly below. Its worst condition is 56.5 AP (`rgb_occlusion:3`),
     against 54.4 for clean LiDAR-only.
   - Every other fusion model is significantly *worse* than LiDAR-only somewhere:
     - concat: occlusion 50 % −4.7 [−8.2, −1.5]; wrong extrinsic 5° + 0.5 m −7.1 [−11.1, −3.1];
     - attention: depth missing −7.0 [−10.3, −2.8];
     - reliability without dropout: RGB missing −5.8 [−10.0, −1.3]; depth missing −8.6 [−12.6, −4.9].
2. **The learned reliability gate does not detect calibration errors.**
   - Under `calib_wrong:2` (5° + 0.5 m) the mean RGB / depth weights stay at their clean values
     (0.41 / 0.34 vs 0.41 / 0.33).
   - The reliability model without dropout keeps fusing the misplaced camera features and drops to 51.6 AP.
   - The dropout-trained model keeps 58.5 (99 %). It is robust to calibration errors because it learned to
     rely on LiDAR, not because it detects them.
3. **No model compensates for LiDAR degradation with the camera.**
   - With a 45° LiDAR blind sector, every model is at 11.5–12.4 AP: cars inside the sector are lost even though
     the camera sees them.
   - With LiDAR range loss at V = 100 m, fusion keeps 38–42 AP vs 37.4 for LiDAR-only, a constant offset rather
     than a recovery.
   - Mean 3D AP over all 51 graded conditions: 48.6 (LiDAR-only), 50.4 (concat), 50.9 (attention),
     51.9 (reliability), 52.2 (reliability + dropout).
4. **Physical LiDAR motion with a stale calibration is the most damaging graded corruption.**
   - A 1° rotation of the LiDAR leaves 18–24 % of clean 3D AP for every model; 2° leaves 2–3 %.
   - The same angle applied only to the *assumed* camera calibration costs at most 9 %.
   - The LiDAR frame is the detection frame, so moving the LiDAR moves the whole scene relative to the
     ground truth (BEV AP at 1°: 80–85 % retained; the error is mostly vertical and in heading).
5. **A real calibration from another recording day is harmless.**
   - KITTI's between-day differences are 0.3–1.0° and 1–7 cm, and they leave 99–103 % retention for every model.
   - Errors need to reach the 5° + 0.5 m scale before the non-dropout fusion models lose 10–18 %.
6. **On Seeing Through Fog, thermal corruptions do not matter.**
   - Thermal noise, contrast loss, missing frames and complete thermal failure leave 98–104 % of clean 3D AP for
     every fusion model. This is consistent with the Phase 8 finding that the models put only ~7 % weight on
     thermal.
   - LiDAR corruption dominates: 90 % point dropout leaves 14–20 %.
7. **Aleatoric σ does not respond to corruption.**
   - The predicted σ_x stays at 0.12–0.14 m under every condition.
   - After a scale is fitted on clean data, the 68 % coverage stays near target for point-density corruptions
     (0.72–0.79). It collapses under physical LiDAR motion (σ_y coverage 0.41 at 1°, 0.14 at 2°).
   - σ therefore cannot flag a mis-calibrated LiDAR.

## Benchmark protocol

### Tracks and models

| Track | Data | Frames | Models (checkpoint) | Training protocol |
|---|---|---|---|---|
| `kitti` | KITTI native val split (drive-aware), LiDAR + RGB + SGBM stereo depth | 500 (every k-th val frame, the Phase 7 robustness subset) | LiDAR-only (`p10_lidar_only`, new), concat (`p10_concat`, new), cross-attention (`p7_attention`), reliability (`p7_reliability`), reliability + modality dropout (`p7_reliability_dropout`) | All: Phase 7 protocol. 128 × 128 BEV over 40.96 m, online frozen ResNet-18 features, Phase 4 initialisation, 6 epochs, identical OneCycle schedule, identical training degradation mix (`rgb_dark`, `rgb_blur`, `depth_noise`, `depth_invalid`, `lidar_dropout`); dropout model additionally modality dropout 0.2 |
| `stf` | Seeing Through Fog, clear-weather val | 808 (all) | LiDAR-only, concat, attention (Phase 8), reliability **without** thermal dropout (`stf_lidar_thermal_reliability_nodrop`, new), reliability **with** thermal dropout 0.2 (Phase 8) | All: Phase 8 protocol (same split, schedule, init) |
| `kitti_uncertainty` | KITTI val, LiDAR only | 500 | Phase 9 NLL x/y/z model with 3 × 3 supervision (`p9_nll_xyz_nb`) | Phase 9 protocol (46 m range: its AP is not comparable with the `kitti` track) |

The two new KITTI baselines were trained for this phase so that all five models share one protocol. The
Phase 5 / 6 runs used a different BEV size and schedule.

| New model | Best 3D AP mod. (val, full) | 3D easy / hard | BEV mod. |
|---|---|---|---|
| `p10_lidar_only` | 56.82 | 64.56 / 50.58 | 85.22 |
| `p10_concat` | 60.80 | 70.76 / 54.12 | 87.61 |

(These are full-val numbers from training. The benchmark uses the 500-frame subset: 54.35 and 57.42.)

### Conditions and severities

Every corruption acts on **sensor inputs, or on the calibration the model assumes, never on the annotations**.
Boxes, labels and the transform the evaluator uses are untouched. A real-data test verifies that the targets
(`heatmap`, `reg`, `mask`, `index`, `gt_boxes`, `gt_labels`) are bit-identical to clean under occlusion,
sparse depth, the FOV cut, the wrong extrinsic, camera motion and LiDAR motion.

| Corruption | Physical parameter | Severity 1 / 2 / 3 | Physical meaning |
|---|---|---|---|
| `rgb_dark` | exposure scale of the 8-bit image (re-quantised) | 0.5 / 0.25 / 0.1 | −1 / −2 / −3.3 EV |
| `rgb_blur` | Gaussian σ on the network image | 1 / 2 / 4 px | ≈ 2 / 4 / 8 sensor px: defocus, motion blur |
| `rgb_noise` | Gaussian σ on the 8-bit *sensor* image (before resizing) | 5 / 10 / 20 DN | high-gain / low-light sensor noise |
| `rgb_occlusion` | image fraction covered by opaque rectangles | 0.1 / 0.25 / 0.5 | dirt, mud, an obstruction on the lens |
| `rgb_drop` | RGB missing (presence 0) | binary | camera stream lost |
| `depth_invalid` | valid depth removed in 8 × 8 blocks | 0.25 / 0.5 / 0.75 | textureless regions, LR-check failures |
| `depth_noise` | Gaussian *disparity* noise | 0.5 / 1 / 2 px | Z = f b / d, so depth error grows ≈ Z², as in real stereo |
| `depth_sparse` | fraction of valid depth kept | 1/4 / 1/16 / 1/64 | sparse depth source |
| `depth_drop` | depth missing | binary | stereo matcher failure |
| `camera_drop` | RGB and depth missing | binary | camera failure |
| `lidar_dropout` | points removed uniformly | 0.3 / 0.6 / 0.9 | lower beam count, packet loss |
| `lidar_range` | keep with p = exp(−2 · 3.912 r / V) | V = 400 / 200 / 100 m | two-way Beer–Lambert transmission at meteorological visibility V (Koschmieder); at 30 m p = 0.56 / 0.31 / 0.10. No backscatter clutter |
| `lidar_jitter` | isotropic xyz Gaussian noise | 2 / 5 / 10 cm | ranging noise, rolling-shutter / ego-motion error |
| `lidar_fov` | contiguous azimuth sector removed (inside the ±40° camera FOV) | 15 / 30 / 45° | partial occlusion of the sensor, a blocked window |
| `lidar_drop` | no points | binary | LiDAR failure |
| `thermal_noise` | additive Gaussian noise on the 8-bit AGC image | 4 / 8 / 16 DN | clear-weather image std is 13–15 DN, dense fog 5–6 DN (Phase 8) |
| `thermal_contrast` | contrast scale about the mean, re-quantised | 0.5 / 0.25 / 0.1 | low-contrast scene stretched by AGC: c = 0.1 leaves ~7 of ~70 grey levels |
| `thermal_missing` | fraction of frames with no thermal image | 0.25 / 0.5 / 0.75 | intermittent stream |
| `thermal_drop` | thermal missing in every frame | binary | thermal camera failure |
| `calib_rot` | **assumed** camera→LiDAR rotation error, random axis | 0.5 / 1 / 2° | wrong extrinsic, sensors fixed |
| `calib_trans` | **assumed** translation error, random direction | 5 / 10 / 20 cm | wrong extrinsic, sensors fixed |
| `calib_wrong` | **assumed** extrinsic replaced | another recording day's real calibration (0.3–1.0°, 1–7 cm) / 5° + 0.5 m / 10° + 1 m | stale or swapped calibration file |
| `motion_cam_rot` | camera **physically** rotated, calibration stale; image and depth re-rendered with the homography K Rᵀ K⁻¹, exact depth scaling, new borders invalid | 0.5 / 1 / 2° | camera mount knocked |
| `motion_lidar_rot` | LiDAR **physically** rotated; points move relative to the vehicle and GT | 0.5 / 1 / 2° | LiDAR mount knocked |
| `motion_lidar_trans` | LiDAR **physically** translated | 5 / 10 / 20 cm | LiDAR mount shift |

### Assumed calibration vs physical sensor motion

These are kept strictly apart:

- **Assumed-calibration errors (`calib_*`).** The sensors did not move, and the images, depth and LiDAR points
  are untouched. Only the `T_lidar_from_rect` the model uses to lift camera features into the BEV is replaced
  by `T @ ΔT`. These conditions can only affect models that use the camera.
- **Physical motion (`motion_*`).** The sensor moved and nobody re-calibrated.
  - A rotated **camera** is re-rendered exactly. A unit test checks that every re-rendered depth pixel lies on
    the original 3D surface. To first order this is equivalent to `calib_rot` of the opposite sign, plus lost
    borders.
  - A moved **LiDAR** is not equivalent to any assumed-calibration error. The LiDAR frame is the detection
    frame, so the whole scene moves relative to the ground truth, and every model, including LiDAR-only, is
    affected.

The `calibration_sensitivity.png` figure plots the two side by side.

### Determinism and pairing

- **Seeds.** Every random draw comes from `rng_for(seed, frame_id, corruption)`
  = `numpy.default_rng([seed, crc32(frame_id), stream, part])`. Every model, every rerun and every frame subset
  therefore sees *identical* corrupted inputs: noise depends on the frame id, not on its list position (tested).
  The benchmark seed is 2026.
- **Pairing.** Retention AP_c / AP_clean and ΔAP vs LiDAR-only use a paired bootstrap over frames
  (1000 resamples). Clean and corrupted runs of the same frames are resampled together.
- **Conditions a model cannot see.** A condition that cannot reach a model's inputs (e.g. `rgb_blur` for
  LiDAR-only) is not run. The aggregator copies the clean result and marks it `not_applicable` ("=" in the
  heatmap).
- **Seen in training.** Each result records whether the corruption kind was in that model's training mix
  (bold in the heatmap, "[in training mix]" in the severity plot). The summary reports retention separately
  over unseen conditions.

### Metrics

| Metric | Definition |
|---|---|
| 3D AP / BEV AP | Car, AP\|R40 at IoU 0.7 (moderate; easy, hard and IoU 0.5 also stored), own evaluator on the reduced range |
| Relative AP retention | AP_c / AP_clean, paired-bootstrap 95 % CI; group means (RGB, depth, LiDAR, assumed calibration, physical motion, all graded, unseen in training), each with CI and difference vs LiDAR-only |
| Localisation error | Greedy matching (BEV centre distance ≤ 2 m, score ≥ 0.3): RMSE of x, y, z, yaw and recall within 2 m |
| Latency, peak GPU memory | During the benchmark (median per frame, includes GPU contention), and in an isolated profile on an idle GPU (worst-case frame, batch 1, FP32, 10 warm-up + 100 timed: median / p90 / mean / min) |
| Uncertainty calibration | Fraction of matched cars inside the predicted 68 % / 95 % interval, raw and with a variance scale fitted on clean; required scale sqrt(mean e² / σ²) |
| Reliability weights | Mean learned per-modality weight over occupied cells (reliability models) |

### Experiment manifest

`run_benchmark.py` writes `results/benchmark/<suite>/manifest.json` before running anything. It records:
- the suite file and resolved conditions, and the full corruption registry with physical parameters;
- the seed scheme;
- the frame list with a sha256;
- every model's checkpoint path, sha256, epoch, modalities, training degradation mix and per-condition
  `seen_in_training` / `not_applicable`;
- git commit and dirty state, the environment (GPU, driver, torch, CUDA) and the exact command.

Raw per-run results (matches, AP, latency, VRAM, corruption parameters per frame, weights, σ) go to
`checkpoints/p10_bench/<suite>/<model>/<condition>.pt`. Runs are resumable, and finished (model, condition)
pairs are skipped unless `--overwrite` is given.

### Reports

`aggregate_benchmark.py` writes `results/benchmark/<suite>/`:
- `results.csv` / `results.json`: one row per (model, condition) with every metric above;
- `retention_3d.csv`: the heatmap as a table;
- `ablation.csv`: complete sensor failures;
- `summary.json`: group-mean retention with CIs and differences vs the reference;
- `failure_cases.json` / `.csv`;
- `profile.json`: written by `profile_benchmark.py`.

## Results: KITTI

### Clean and complete sensor failures (modality ablation)

3D AP moderate on the 500-frame subset; Δ vs LiDAR-only. `*` = this failure was in the model's training mix.

| Model | Clean | RGB missing | Depth missing | Camera missing | LiDAR missing |
|---|---|---|---|---|---|
| LiDAR-only | 54.35 | = | = | = | 0.00 |
| Concat | 57.42 (+3.1) | 58.58 | 53.03 | 54.46 | 0.00 |
| Cross-attention | 58.46 (+4.1) | 55.36 | **47.36** | 55.05 | 0.00 |
| Reliability | 59.13 (+4.8) | **48.58** | **45.76** | 55.36 | 0.00 |
| Reliability + modality dropout | 59.20 (+4.8 [2.5, 8.5]) | 58.36* | 58.42* | 60.51* | 0.00 |

- No model can detect without LiDAR. Every camera branch is lifted into the BEV and fused onto LiDAR-anchored
  features, so `lidar_drop` gives 0 AP for every model.
- Without dropout training, losing *one* camera stream is worse than losing both (reliability: depth missing
  45.8 vs camera missing 55.4). The partially present input is out of distribution, while the all-camera-missing
  case is masked consistently.

<p align="center"><img src="../../results/visualizations/phase_10/kitti/modality_ablation.png" width="85%" alt="Modality ablation"></p>

### Performance vs severity and retention

<p align="center"><img src="../../results/visualizations/phase_10/kitti/retention_heatmap.png" width="100%" alt="KITTI AP retention heatmap"></p>
<p align="center"><img src="../../results/visualizations/phase_10/kitti/performance_vs_severity.png" width="100%" alt="KITTI AP vs severity"></p>

Selected severity-3 conditions (3D AP moderate; `=`: input not used; `*`: in the training mix):

| Condition | LiDAR-only | Concat | Attention | Reliability | Rel. + dropout |
|---|---|---|---|---|---|
| clean | 54.4 | 57.4 | 58.5 | 59.1 | 59.2 |
| `rgb_noise:3` (20 DN) | = | 57.9 | 58.3 | 59.0 | 60.6 |
| `rgb_occlusion:3` (50 %) | = | **49.7** | 55.8 | 57.1 | 56.5 |
| `depth_sparse:3` (1/64) | = | 54.0 | 55.0 | 54.4 | 58.7 |
| `lidar_dropout:3` (90 %) | 29.9* | 32.5* | 30.8* | 31.1* | 29.7* |
| `lidar_range:3` (V = 100 m) | 37.4 | 42.1 | 40.4 | 40.1 | 38.3 |
| `lidar_jitter:3` (10 cm) | 52.7 | 55.7 | 54.9 | 55.9 | 53.9 |
| `lidar_fov:3` (45° cut) | 11.5 | 12.1 | 12.3 | 12.4 | 12.4 |
| `calib_rot:3` (2°, assumed) | = | 52.2 | 53.6 | 53.8 | 58.9 |
| `calib_wrong:1` (other day) | = | 59.1 | 59.1 | 58.7 | 59.1 |
| `calib_wrong:2` (5° + 0.5 m) | = | **47.2** | 51.7 | 51.6 | 58.5 |
| `motion_cam_rot:3` (2°, physical) | = | 53.1 | 55.7 | 56.1 | 58.9 |
| `motion_lidar_rot:1` (1°, physical) | 32.7 | 36.3 | 36.7 | 37.1 | 33.6 |
| `motion_lidar_trans:2` (10 cm, physical) | 47.7 | 49.3 | 50.4 | 51.5 | 50.6 |

Group-mean retention (% of clean 3D AP; 95 % CI). Conditions a model cannot see count as 100 %, which
favours LiDAR-only by construction, so compare it on the LiDAR and physical-motion groups:

| Model | RGB | Depth | LiDAR | Assumed calib. | Physical motion | All graded | Unseen in training |
|---|---|---|---|---|---|---|---|
| LiDAR-only | = | = | 79.4 [75.9, 82.8] | = | 67.6 [65.1, 70.0] | 89.4 [88.2, 90.5] | 86.6 [85.2, 87.7] |
| Concat | 98.1 [96.2, 99.8] | 98.5 [95.5, 102.2] | 79.2 [76.2, 82.3] | 95.8 [92.6, 99.1] | 67.0 [64.3, 70.5] | 87.8 [85.8, 90.3] | 84.4 [82.2, 87.0] |
| Cross-attention | 98.8 [96.8, 101.1] | 97.1 [94.9, 100.2] | 77.0 [74.8, 80.3] | 95.5 [93.4, 98.4] | 66.7 [64.2, 69.7] | 87.1 [85.4, 89.6] | 84.1 [82.3, 86.5] |
| Reliability | 99.0 [96.2, 100.4] | 97.7 [94.0, 99.5] | 77.9 [74.5, 80.2] | 95.6 [92.3, 97.2] | 67.8 [64.8, 70.3] | 87.7 [84.9, 89.2] | 84.5 [81.8, 86.1] |
| Rel. + dropout | 99.8 [96.9, 100.8] | 100.4 [97.2, 102.4] | 76.0 [72.7, 78.4] | **99.5 [97.3, 100.5]** | 65.2 [62.3, 67.1] | 88.2 [85.7, 89.3] | 85.0 [82.6, 86.1] |

Mean *absolute* 3D AP over all 51 graded conditions: 48.6 / 50.4 / 50.9 / 51.9 / 52.2 (same order). Fusion is
ahead in absolute AP, while LiDAR-only has the higher *relative* retention because it cannot be hurt by camera
corruptions.

Observations:
- **Camera corruptions in the training mix are absorbed.** All fusion models keep ≥ 95 % under dark, blurred
  and noisy images and noisy or invalid depth, including `rgb_noise`, which was never trained on.
- **Unseen camera corruptions separate the models.** Concat is the most fragile: 50 % occlusion costs 13 %.
  The dropout model is flat on sparse depth (99 %), where the others lose 6–8 %.
- **Retention under LiDAR degradation does not improve with fusion.** Relative retention is similar or lower;
  fusion's advantage there is the clean-AP offset.
- **Localisation.** On clean data, RMSE is x 0.19–0.20 m, y 0.12 m, z 0.10–0.11 m for every model, with recall
  within 2 m at 0.89–0.91.
  - Missing camera streams raise the *height* error of the non-dropout reliability model: z RMSE 0.099 →
    0.141 (depth missing) and 0.160 m (RGB missing). The dropout model stays at 0.101–0.105 m.
  - This is the mechanism behind its 3D AP loss: in the failure gallery, BEV positions are still right while
    boxes sit 17–25 cm too low.

### Calibration error sensitivity

<p align="center"><img src="../../results/visualizations/phase_10/kitti/calibration_sensitivity.png" width="100%" alt="Calibration error sensitivity: assumed vs physical"></p>

- **Assumed-calibration errors up to 2° / 20 cm cost at most 9 %**, and the dropout model loses nothing
  (58.9–59.2).
- **A physically rotated camera** behaves like the assumed rotation error, as expected (up to 8 % at 2°;
  dropout model 99.5 %).
- **A physically moved LiDAR is catastrophic for every model.**
  - At 0.5° rotation, 57–63 % is retained; at 1°, 18–24 %; at 2°, 2–3 %.
  - A 20 cm shift leaves 31–42 %.
  - BEV AP degrades much less (1°: 80–85 % retained), so most of the error is in height and heading. A 1°
    pitch moves a car at 30 m by 0.5 m vertically.
  - This is a *calibration-to-vehicle* error: the LiDAR→vehicle frame, in which the labels are defined, is
    stale.
- **The reliability weights do not react to calibration errors** (`calib_wrong:2`: RGB / depth weight 0.41 / 0.34,
  clean 0.41 / 0.33). The gate was trained to track input quality, which a wrong extrinsic does not change.

### Latency, memory and accuracy

Isolated profile: GTX 1650 Ti, FP32, batch 1, worst-case frame of the first 60 suite frames, idle GPU,
10 warm-up + 100 timed iterations. The time covers the model forward pass, including the frozen ResNet-18
for KITTI fusion and the thermal CNN for STF, plus decoding and NMS. Data loading is excluded.

| Track | Model | Parameters¹ | Latency median / p90 [ms] | Peak allocated [MB] |
|---|---|---|---|---|
| KITTI | LiDAR-only | 2.17 M | 12.9 / 13.2 | 154 |
| KITTI | Concat | 2.26 M | 25.5 / 26.4 | 158 |
| KITTI | Cross-attention | 2.23 M | 29.1 / 37.7 | 159 |
| KITTI | Reliability | 2.25 M | 34.7 / 70.3 | 159 |
| KITTI | Rel. + dropout | 2.25 M | 34.8 / 81.7 | 159 |
| STF | LiDAR-only | 2.17 M | 19.1 / 39.7 | 74 |
| STF | Concat | 2.23 M | 25.1 / 54.0 | 75 |
| STF | Cross-attention | 2.21 M | 27.8 / 29.8 | 81 |
| STF | Reliability (no thermal dropout) | 2.22 M | 31.0 / 69.8 | 82 |
| STF | Reliability + thermal dropout | 2.22 M | 31.2 / 67.9 | 82 |
| KITTI uncertainty | NLL x/y/z (3 × 3) | 2.22 M | 16.5 / 20.3 | 158 |

¹ Registered parameters. The frozen ResNet-18 trunk up to layer2 (≈ 0.68 M) is held outside the module tree
and is not counted, though it is included in the latency.

- The p90 values of 40–80 ms are WSL2 scheduling spikes. The median is stable between runs (±1 ms), while
  the mean is not, which is why the median is reported.
- Peak memory is dominated by the shared BEV backbone. The camera branches add only ~5 MB because the ResNet
  features are computed at stride 8 on a 192 × 624 image.

<p align="center"><img src="../../results/visualizations/phase_10/kitti/latency_vs_accuracy.png" width="90%" alt="Latency vs accuracy and robustness"></p>

Fusion doubles or nearly triples the latency of LiDAR-only (12.9 → 25–35 ms) for +3 to +4.8 clean 3D AP.
Robustness to unseen corruptions comes from modality-dropout training, not from the more expensive fusion
operator.

## Results: Seeing Through Fog (LiDAR + thermal)

808 clear-weather val frames; 3D AP moderate, IoU 0.7. STF AP is not comparable with KITTI (different
sensor, labels and range; Phase 8).

| Model | Clean 3D / BEV | Thermal (9 conditions, mean retention) | Thermal missing (all frames) | LiDAR (6 conditions, mean retention) | `lidar_range:3` | `lidar_dropout:3` |
|---|---|---|---|---|---|---|
| LiDAR-only | 32.98 / 63.89 | = | = | 70.1 [65.7, 75.7] | 47 % | 18 % |
| Concat | 30.63 / 64.07 | 100.0 [98.3, 102.5] | 30.76 (100 %) | 71.8 [67.1, 78.4] | 51 % | 20 % |
| Cross-attention | 31.77 / 63.96 | 100.3 [98.2, 101.7] | 31.17 (98 %) | 73.2 [67.1, 78.2] | 50 % | 19 % |
| Reliability (no thermal dropout) | 33.18 / 62.68 | 100.4 [99.7, 102.2] | 33.62 (101 %) | 65.7 [61.5, 71.7] | 45 % | 14 % |
| Reliability + thermal dropout | 31.97 / 62.76 | 100.2 [99.0, 101.3] | 33.31* (104 %) | 68.7 [62.8, 73.2] | 48 % | 16 % |

- No thermal corruption, including complete thermal failure, changes any model's AP beyond 98–104 %.
- The models carry no measurable thermal dependence. This is consistent with Phase 8: no thermal gain in any
  weather split, and a learned thermal weight of ≈ 0.07.
- The benchmark therefore cannot show thermal *robustness*, only thermal *irrelevance*, for these models.
- Thermal dropout training changes nothing measurable: all differences between the two reliability variants
  have CIs including 0.

<p align="center"><img src="../../results/visualizations/phase_10/stf/retention_heatmap.png" width="100%" alt="STF retention heatmap"></p>

## Results: uncertainty under corruption

Phase 9 NLL model, 500 KITTI val frames, matched cars.

<p align="center"><img src="../../results/visualizations/phase_10/kitti_uncertainty/uncertainty_under_corruption.png" width="100%" alt="Uncertainty calibration under corruption"></p>

| Condition | 3D AP | mean σ_x / σ_y / σ_z [m] | 68 % coverage x / y / z, clean-fitted scale |
|---|---|---|---|
| clean | 62.9 | 0.12 / 0.09 / 0.07 | 0.74 / 0.73 / 0.73 |
| `lidar_dropout:3` | 28.4 | 0.14 / 0.10 / 0.08 | 0.76 / 0.79 / 0.75 |
| `lidar_range:3` | 38.2 | 0.12 / 0.09 / 0.07 | 0.77 / 0.75 / 0.75 |
| `lidar_fov:3` | 12.6 | 0.13 / 0.10 / 0.08 | 0.76 / 0.66 / 0.62 |
| `motion_lidar_rot:1` | 32.2 | 0.12 / 0.09 / 0.07 | 0.72 / **0.41** / **0.54** |
| `motion_lidar_rot:2` | 9.1 | 0.12 / 0.09 / 0.07 | 0.69 / **0.26** / **0.37** |
| `motion_lidar_trans:3` | 17.6 | 0.12 / 0.09 / 0.07 | 0.61 / **0.38** / **0.47** |

- σ is essentially constant under every corruption.
- For corruptions that remove cars, and so lower AP, without biasing the surviving matches, calibration holds:
  missed cars are not in the matched set.
- For a moved LiDAR the matched cars are systematically displaced. The σ_y scale needed rises from 1.05 to
  1.96 (1°) and 6.19 (2°), with coverage far below target.
- Aleatoric σ is a property of the input appearance and cannot reveal an extrinsic error. That would need a
  consistency check between sensors or an epistemic estimate.

## Failure cases

Selected automatically from `failure_cases.json`, not hand-picked. Three categories, deduplicated:
- **largest true-positive loss:** clean vs corrupted, same model, same frame;
- **largest false-positive gain;**
- **frames where a fusion model misses cars that LiDAR-only finds** under the same condition.

Yellow numbers are each detection's height error vs the nearest GT, in cm.

| | |
|:-:|:-:|
| <img src="../../results/visualizations/phase_10/kitti/failure_cases/fusion_misses_lidar_only_finds_reliability_rgb_drop_006125.png" width="420"><br><sub>Reliability (no dropout), RGB missing: all 3 cars lost at 3D IoU 0.7 that LiDAR-only finds</sub> | <img src="../../results/visualizations/phase_10/kitti/failure_cases/fusion_misses_lidar_only_finds_concat_calib_wrong_3_004007.png" width="420"><br><sub>Concat, assumed extrinsic 10° + 1 m wrong: BEV positions survive, but misplaced camera features push the boxes up by 15–36 cm (TP 4 → 1)</sub> |
| <img src="../../results/visualizations/phase_10/kitti/failure_cases/largest_fp_gain_lidar_only_motion_lidar_rot_2_005403.png" width="420"><br><sub>LiDAR physically rotated 1°: detections drift off the GT and turn into false positives (2 → 11)</sub> | <img src="../../results/visualizations/phase_10/kitti/failure_cases/largest_tp_loss_lidar_only_lidar_fov_3_001274.png" width="420"><br><sub>45° LiDAR blind sector: cars inside it are lost; no model recovers them from the camera</sub> |

The full galleries are in `results/visualizations/phase_10/<suite>/failure_cases/`, with `index.json` giving the
reason for each selection.

On STF, the "fusion misses" frames are already missed on *clean* data (e.g. `2018-02-03_20-50-46_00200`), so
thermal corruption is not the cause. The genuine STF failures are LiDAR-driven: 90 % dropout and V = 100 m
range loss.

## Sensor-failure GIFs

Each GIF shows consecutive val frames of one drive. The failing sensor degrades step by step, and every model
sees identical inputs.

| GIF | Sequence |
|---|---|
| `kitti/camera_failure.gif` | clean → occlusion 10 / 25 / 50 % → camera lost |
| `kitti/lidar_failure.gif` | clean → range loss V = 400 / 200 / 100 m → LiDAR lost |
| `kitti/calibration_drift.gif` | clean → assumed-calibration errors and physical rotations, distinguished in the title |
| `stf/thermal_failure.gif` | clean → thermal noise → contrast collapse → thermal lost → LiDAR range collapse |

<p align="center"><img src="../../results/visualizations/phase_10/kitti/calibration_drift.gif" width="100%" alt="Calibration drift"></p>
<p align="center"><img src="../../results/visualizations/phase_10/stf/thermal_failure.gif" width="100%" alt="Thermal failure on Seeing Through Fog"></p>

## Commands

```bash
source scripts/activate_env.sh
# everything (resumable): train the 3 new models, run all 3 suites, profile, aggregate, figures, failures, GIFs
bash scripts/run_phase10.sh
# or step by step:
CONFIG_DIR=configs/benchmark PREFIX=p10_ bash scripts/run_fusion_experiments.sh lidar_only concat   # ~40 + 50 min
bash scripts/run_thermal_experiments.sh lidar_thermal_reliability_nodrop                           # ~60 min
python scripts/run_benchmark.py --suite configs/benchmark/suite_kitti.yaml --workers 2              # ~2.7 h (244 runs)
python scripts/run_benchmark.py --suite configs/benchmark/suite_stf.yaml --workers 3                # ~75 min
python scripts/run_benchmark.py --suite configs/benchmark/suite_kitti_uncertainty.yaml              # ~15 min
python scripts/profile_benchmark.py --suite configs/benchmark/suite_kitti.yaml                      # idle GPU, ~1 min
python scripts/aggregate_benchmark.py --suite configs/benchmark/suite_kitti.yaml                    # bootstrap, ~5 min (CPU)
python scripts/visualize_benchmark.py plots    --suite configs/benchmark/suite_kitti.yaml
python scripts/visualize_benchmark.py failures --suite configs/benchmark/suite_kitti.yaml
python scripts/visualize_benchmark.py gif      --suite configs/benchmark/suite_kitti.yaml
# subsets for a quick check (written under a separate name):
python scripts/run_benchmark.py --suite configs/benchmark/suite_kitti.yaml --frames 40 --name smoke_kitti \
    --models lidar_only reliability_dropout --conditions clean lidar_range:3 calib_wrong:2
```

A new corruption is one `REGISTRY` entry in `argus_bev/robustness/benchmark.py` plus its application in
`argus_bev/datasets/benchmark.py`. A new model is one line in a suite YAML.

## Implementation

| File | Role |
|---|---|
| `argus_bev/robustness/benchmark.py` | Corruption registry (physical parameters, groups, applicability), condition parsing, seeding, pure corruption functions (Beer–Lambert range loss, FOV sector, rigid motion, rotation homography re-rendering, occlusion, sparsification, thermal noise / contrast) |
| `argus_bev/datasets/benchmark.py` | `KittiBenchmarkFusion`, `KittiLidarBenchmark`, `StfBenchmarkFusion`: apply one condition to clean samples; targets are always built from clean geometry |
| `configs/benchmark/` | Suite definitions (models, conditions, frames, seed, reference) and the two new KITTI baseline configs |
| `scripts/run_benchmark.py` | Manifest, per-(model, condition) inference with latency and VRAM, resumable |
| `scripts/aggregate_benchmark.py` | Metrics, paired bootstrap, group means, failure-case selection, CSV / JSON |
| `scripts/profile_benchmark.py` | Isolated latency and memory profile |
| `scripts/visualize_benchmark.py` | Figures, failure gallery, GIFs |
| `scripts/run_phase10.sh` | End-to-end runner |

## Tests

`tests/unit/test_benchmark.py` (10 tests):
- registry round-trip and monotonic severities;
- applicability and seen-in-training flags;
- RNG keyed by frame id, not list position;
- range sparsification matches exp(−2αr) per range bin;
- the FOV sector is removed exactly;
- rigid perturbations have the requested angle and length, and invert exactly;
- camera rotation re-renders geometry exactly (every pixel stays on the original 3D plane);
- occlusion coverage, noise σ and sparsity are as specified;
- thermal noise σ and contrast quantisation;
- **on real KITTI data, no condition changes any target tensor, and corruption is order-independent**.

Whole suite: **294 unit + 10 integration pass on CUDA; 300 pass + 4 CUDA-only skipped on CPU.**

## Known limitations

- **Single training runs.** CIs cover frame sampling, not training seed variance. Differences of 1–2 AP
  between fusion models are within run-to-run variance.
- **Synthetic corruptions.** The range model is transmission-only (no fog backscatter or false returns), and
  occlusion is opaque rectangles. Real adverse weather is in Phase 8; at most 2 of these corruptions are
  combined at once.
- **One subset per track.** 500 KITTI frames; STF clear weather only. The KITTI subset is the Phase 7 one, so
  numbers are directly comparable with Phase 7 but not with the full-val AP in the Phase 4–7 tables.
- **Training mix overlap.** Five KITTI corruption kinds were in every fusion model's training mix (flagged
  per result). The "unseen" mean excludes them.
- **Latency on WSL2.** Medians are stable; tails (p90) are dominated by host scheduling.
- **Thermal.** Thermal robustness cannot be assessed while the models ignore thermal.
- **Calibration errors.** Random-axis perturbations; a systematic (e.g. pure-pitch) error of the same angle
  can be more or less harmful.
