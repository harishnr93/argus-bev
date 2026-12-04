# ARGUS-BEV

**Uncertainty-Aware Multimodal Transformer Fusion for Robust 3D Object Detection**

ARGUS-BEV is a lightweight, reproducible 3D object detection stack in Bird's-Eye-View (BEV). It
fuses LiDAR, RGB, stereo-derived depth and (on Seeing Through Fog) real thermal infrared on one BEV grid and learns how much to trust each sensor
in every cell. It is built and measured on a **4 GB GTX 1650 Ti** at batch size 1. Every number here
was measured on that hardware with the scripts in this repository, from single training runs unless stated
otherwise.
- **Final benchmark (Phase 11):** the official KITTI devkit on a fixed val split
  ([all results](docs/experiments.md)).
- **Phases 4–10:** AP|R40 from our own evaluator.

<p align="center">
  <img src="results/visualizations/phase_07/sensor_dropout.gif" width="100%" alt="Sensor dropout: detections and per-cell modality weights"><br>
  <sub>Sensor dropout on real KITTI frames: detections and learned per-cell modality weights (<a href="docs/phases/phase_07_reliability.md">Phase 7</a>)</sub>
</p>

## Phases

| Phase | What | Headline result | Details |
|---|---|---|---|
| 1 | Environment, config system, geometry, GPU benchmark | FP32 beats FP16 on this GPU (no tensor cores); BEV size chosen from measured VRAM | [phase_01](docs/phases/phase_01_environment.md) |
| 2 | KITTI pipeline, calibration validation, LiDAR–camera geometry | All 6 real-data validation gates pass | [phase_02](docs/phases/phase_02_kitti_geometry.md) |
| 3 | SGBM stereo depth + LR check, frozen ResNet-18, feature cache | 200/200 frames pass rectification; median depth error 1.4 % | [phase_03](docs/phases/phase_03_features.md) |
| 4 | PointPillars-inspired LiDAR detector, rotated IoU/NMS, AP\|R40 | **3D AP mod. 55.6 %** (Car, full drive-aware val split) | [phase_04](docs/phases/phase_04_lidar_detector.md) |
| 5 | Image/depth → BEV lifting, concat and fixed-weight fusion | Fixed weight 57.3 % vs LiDAR-only 55.4 % 3D mod. | [phase_05](docs/phases/phase_05_bev_fusion.md) |
| 6 | Local cross-modal window attention (LiDAR queries) | 60.7 % vs concat 60.0 % / fixed 58.7 % at 128×128 BEV | [phase_06](docs/phases/phase_06_attention.md) |
| 7 | Reliability-guided fusion, controlled degradation, modality dropout | Modality-dropout training: **+11.1 AP [6.8, 14.3]** with depth missing and +5.5 [2.4, 7.9] with no cameras (vs plain attention); learned reliability weights track LiDAR density but **not** camera quality | [phase_07](docs/phases/phase_07_reliability.md) |
| 8 | Real thermal IR on Seeing Through Fog: estimated FIR calibration, thermal CNN, LiDAR-anchored thermal BEV, LiDAR + thermal fusion in 6 weather splits | **No measurable thermal gain**: every paired CI vs LiDAR-only includes 0 or is negative (dense fog +0.2 to +1.4, CIs include 0); learned thermal weight ≈ 0.07; fog/snow collapse thermal contrast. STF AP is not comparable with KITTI | [phase_08](docs/phases/phase_08_thermal_stf.md) |
| 9 | Predictive (aleatoric) localisation uncertainty: Gaussian NLL on x, y, z and log sizes, von Mises on yaw, soft-clamped log variance, 3×3 centre supervision, calibration and corruption study | NLL training **+3.0 3D AP [1.3, 3.7]** vs matched L1; σ ranks errors (ρ 0.31–0.55) but is over-confident on val (σ_x × 1.5 needed); σ barely rises under LiDAR corruption (aleatoric ≠ epistemic) | [phase_09](docs/phases/phase_09_uncertainty.md) |
| 10 | Reproducible robustness benchmark: 25 physically parameterised corruptions (RGB, depth, LiDAR, thermal, assumed calibration, physical sensor motion), frame-keyed seeds, manifests, paired-bootstrap CIs, 5 models × 3 tracks | Only **modality-dropout** fusion never falls below LiDAR-only (above it in 35/36 camera / calibration conditions); other fusion models lose up to −8.6 AP vs LiDAR-only when one camera stream is missing; the reliability gate ignores calibration errors; a 1° physically rotated LiDAR leaves 18–24 % of AP for every model | [phase_10](docs/phases/phase_10_robustness_benchmark.md) |
| 11 | Official KITTI devkit evaluation (I/O-only patch, Python port matches it to 10⁻⁶), ablations, stage profiling, FP32 vs FP16, scaling vs 4 GB, exact code optimisations, failure analysis | **Final model 63.48 3D / 88.20 BEV AP\|R40 moderate** (official devkit) at **39.5 ms, 156 MB**. Depth carries the camera gain (+4.3 vs +0.6 RGB); FP16 is 2× slower here; fused BEV aggregation + pre-filtered NMS cut latency by up to 18 % with bit-identical AP; 61 % of misses are height errors | [phase_11](docs/phases/phase_11_evaluation_optimisation.md) · [experiments](docs/experiments.md) |

Tests: **323/323 pass on CUDA (313 unit + 10 integration); 316 + 7 skipped (CUDA-only) on CPU**. Results are single training runs: 1–2 AP-point differences are within what
run-to-run variance could explain, unless a confidence interval says otherwise.

## Architecture

<p align="center">
  <img src="docs/assets/architecture.svg" width="640" alt="ARGUS-BEV architecture flowchart">
</p>

<sub>Source: [docs/assets/architecture.dot](docs/assets/architecture.dot) (`dot -Tsvg docs/assets/architecture.dot -o docs/assets/architecture.svg`).</sub>

Design rules: frozen 2D encoders, no global attention over the dense BEV, no custom CUDA ops,
missing modalities are masked and never fabricated, and every phase is validated (tests, real-data
checks, measured GPU numbers) before the next one starts.

## Final model and benchmark (Phase 11)

<p align="center">
  <img src="results/visualizations/phase_11/sequence_p11_rd_nll_nb.gif" width="100%" alt="Final model on one KITTI val drive"><br>
  <sub>Final model on one KITTI val drive in temporal order: solid GT (orange = missed, labelled with the cause), dashed predictions (blue matched, red false positive)</sub>
</p>

The final model, `p11_rd_nll_nb`, fuses LiDAR, RGB and stereo depth with reliability-guided window attention.
It is trained with modality dropout and a Gaussian NLL on x, y and z.

Official KITTI devkit, Car, IoU 0.7, AP|R40 E / M / H, fixed val split of 3,814 frames:

| Model | 3D | BEV | Latency FP32 | Peak VRAM (alloc. / reserved) | Params |
|---|---|---|---|---|---|
| **Final** | **73.51 / 63.48 / 58.25** | 92.61 / 88.20 / 81.25 | 39.5 ms | 156 / 338 MB | 2.28 M + 0.68 M frozen |
| LiDAR-only (same protocol) | 65.70 / 57.66 / 51.55 | 92.59 / 86.60 / 81.06 | 18.5 ms | 150 / 340 MB | 2.17 M |

Full tables are in **[docs/experiments.md](docs/experiments.md)**: detection benchmark (30 models),
ablations, robustness, memory and latency, optimisation, scaling, failure cases.

**Findings**
- **Better-trained LiDAR-only still wins on clean data.** The Phase 9 model scores 66.22 3D moderate. Fusion
  pays off under sensor faults: the final model keeps 99–101 % of its AP under every RGB, depth and calibration
  corruption.
- **FP16 autocast** keeps AP (±0.03) and saves 30 % memory, but is 2× slower: this GPU has no tensor cores.
  INT8 and TensorRT were not run.
- **Most misses are height errors.** 61 % of missed moderate cars are correct in BEV but fail 3D IoU on height
  or vertical position.

| | |
|:-:|:-:|
| <img src="results/visualizations/phase_11/pareto.png" width="420"><br><sub>Accuracy vs latency (colour: VRAM)</sub> | <img src="results/visualizations/phase_11/stage_latency.png" width="420"><br><sub>Per-stage latency: FP32 before / after optimisation, FP16</sub> |

<p align="center">
  <img src="results/visualizations/phase_11/failures/gallery_p11_rd_nll_nb.png" width="100%" alt="Failure gallery"><br>
  <sub>Automatically selected failure cases: the worst frames by FN + FP, then one frame per miss cause (height, heading, BEV location, missed)</sub>
</p>

## Robustness benchmark (Phase 10)

<p align="center">
  <img src="results/visualizations/phase_10/kitti/camera_failure.gif" width="100%" alt="Camera failing on real KITTI frames"><br>
  <sub>Real KITTI val frames: lens occlusion 10 → 25 → 50 %, then RGB and depth lost; LiDAR-only, concat and reliability + modality dropout see identical inputs</sub>
</p>

**Protocol**
- **Tracks:**
  - KITTI: 500 val frames, LiDAR + RGB + stereo depth;
  - Seeing Through Fog: 808 frames, LiDAR + real thermal;
  - an uncertainty track.
- **Models:** LiDAR-only, concatenation, cross-attention, reliability-guided, and reliability-guided with
  modality-dropout training. All are trained under one protocol, with identical training data, schedule and
  degradation mix.
- **Corruptions:** 25, each at 3 physically interpretable severities. Examples:
  - range loss from two-way Beer–Lambert transmission at visibility V = 400 / 200 / 100 m;
  - stereo noise in disparity pixels;
  - a real calibration from another recording day.
- **Calibration:** errors in the **assumed** calibration (only the lifting transform changes) are kept separate
  from **physical** sensor motion with a stale calibration (the image is re-rendered with the rotation
  homography, or the LiDAR points move relative to the ground truth).
- **Annotations are never corrupted.** A real-data test checks that the targets stay bit-identical.
- **Reproducibility:** noise is keyed by (seed, frame id, corruption). Every run writes a manifest with
  checkpoint hashes, git state and environment. Retention and ΔAP come with paired frame-bootstrap CIs.
  Failure cases are selected automatically.

Results (KITTI, Car, 3D AP moderate IoU 0.7, 95 % CIs; single training runs). Full tables: [phase_10](docs/phases/phase_10_robustness_benchmark.md).
- **Modality-dropout training decides robustness, not the fusion operator.** Reliability + dropout is
  significantly above LiDAR-only in 35 of 36 camera, depth and calibration conditions, and never below it.
  Without dropout, a missing stream costs up to −8.6 AP [−12.6, −4.9] *vs LiDAR-only*.
- **The learned reliability gate is blind to calibration errors.** Its weights are unchanged under a 5° + 0.5 m
  wrong extrinsic, and non-dropout fusion loses 10–18 %.
- **Physical LiDAR motion is the most damaging graded corruption.** At 1°, every model keeps only 18–24 % of
  its 3D AP, against ≤ 9 % lost for the same error in the assumed camera calibration. No model recovers cars in
  a LiDAR blind sector from the camera.
- **Thermal corruptions do not affect the STF models** (98–104 % retention): they carry no measurable thermal
  dependence (Phase 8).
- **Aleatoric σ does not flag an extrinsic error.** It is constant under every corruption, and coverage collapses
  under LiDAR motion.
- **Latency** (GTX 1650 Ti, FP32, batch 1, median): LiDAR-only 12.9 ms; fusion 25–35 ms; peak memory ≤ 159 MB.

| | |
|:-:|:-:|
| <img src="results/visualizations/phase_10/kitti/retention_heatmap.png" width="420"><br><sub>AP retention for every model × condition</sub> | <img src="results/visualizations/phase_10/kitti/calibration_sensitivity.png" width="420"><br><sub>Assumed calibration errors vs physical sensor motion</sub> |
| <img src="results/visualizations/phase_10/kitti/latency_vs_accuracy.png" width="420"><br><sub>Latency vs clean AP and vs robustness</sub> | <img src="results/visualizations/phase_10/kitti/failure_cases/fusion_misses_lidar_only_finds_concat_calib_wrong_3_004007.png" width="420"><br><sub>Automatically selected failure: wrong extrinsic pushes fusion boxes up 15–36 cm</sub> |

<p align="center">
  <img src="results/visualizations/phase_10/kitti/calibration_drift.gif" width="100%" alt="Calibration drift: assumed vs physical"><br>
  <sub>Calibration drift: errors in the assumed calibration vs physically rotated sensors</sub>
</p>

## Predictive uncertainty (Phase 9)

<p align="center">
  <img src="results/visualizations/phase_09/uncertainty_sequence.gif" width="100%" alt="Detections with predicted localisation uncertainty, clean vs 90 % LiDAR dropout"><br>
  <sub>Real KITTI val frames of one drive: boxes coloured by predicted σ_xy, labels σx/σy/σz (cm), 2σ ellipses and ±2σ yaw wedges in BEV; clean LiDAR (top) vs 90 % of points removed (bottom)</sub>
</p>

The detection head also predicts a **spread for every box parameter**. This is *aleatoric* uncertainty, the noise
expected for this input; model (epistemic) uncertainty is not estimated. For a residual e = y − μ and a predicted
log variance s = log σ²:

$$\mathcal{L}_{\mathrm G} = \tfrac12\left(e^2 e^{-s} + s + \log 2\pi\right),\qquad \partial_s \mathcal{L}_{\mathrm G} = 0 \iff \sigma^2 = e^2,\qquad \partial_\mu \mathcal{L}_{\mathrm G} = -e/\sigma^2$$

- **x, y, z:** Gaussian on the metric residual.
- **l, w, h:** Gaussian on the log residual (log-normal sizes).
- **Yaw:** a Gaussian is invalid on a wrapped angle, so yaw uses a **von Mises** NLL,
  −κ cos e + log I₀(κ) (computed stably with `i0e`). The reported spread is the circular std √(−2 ln(I₁/I₀)).
- **Stability:** s is mapped into [lo, hi] (σ from 1 cm to 4 m) with a smooth two-sided softplus clamp, so the gradient is
  never zero and e^{−s} cannot overflow.
- **Options:** β-NLL and the loss weight λ are configurable.
- **Checkpoints:** models without uncertainty keep their exact state dict.

Results (KITTI val, Car; 95 % paired-bootstrap CIs; single runs). Full derivation, tables and figures are in [phase_09](docs/phases/phase_09_uncertainty.md).
- **Training with the NLL improves AP:** +3.0 3D AP [1.3, 3.7] over the matched L1 model (61.7 vs 58.7).
- **Over-confidence diagnosed and fixed:** CenterPoint-style supervision trains box and σ only at the GT centre
  cell, but 49–58 % of detections are decoded at a neighbouring, never-supervised cell. That made σ_x 2.85×
  over-confident. Supervising the 3×3 neighbourhood brings the scale to **1.5 / 1.1 / 1.3** (x / y / z) on val.
- **σ is informative:** Spearman ρ(|e|, σ) is 0.41 / 0.55 / 0.31 for x / y / z. After one scale fitted on
  held-out drives it beats a constant σ in NLL. Re-scoring detections by exp(−α‖σ‖) adds +0.7 AP [0.4, 1.1].
- **Limitations:**
  - σ is not calibrated without that post-hoc scale.
  - Under 90 % LiDAR dropout AP halves, but σ rises only ~14 %. Per-box aleatoric σ cannot flag missed or
    out-of-distribution inputs.
  - The von Mises yaw cannot represent 180° heading flips.

| | |
|:-:|:-:|
| <img src="results/visualizations/phase_09/calibration_curves.png" width="420"><br><sub>Calibration on held-out drives (raw, rescaled, constant σ)</sub> | <img src="results/visualizations/phase_09/uncertainty_under_corruption.png" width="420"><br><sub>σ, AP, error and coverage under LiDAR dropout and jitter</sub> |

## Gallery

All panels are rendered from real frames (KITTI; Seeing Through Fog for thermal) by the scripts in `scripts/visualize_*.py`.

<p align="center">
  <img src="results/visualizations/phase_08/thermal_fusion.gif" width="100%" alt="LiDAR + thermal fusion in dense fog"><br>
  <sub>Real consecutive dense-fog frames from Seeing Through Fog: RGB, thermal, BEV detections and the learned thermal weight (<a href="docs/phases/phase_08_thermal_stf.md">Phase 8</a>)</sub>
</p>

<p align="center">
  <img src="results/visualizations/phase_08/rgb_thermal_pairs.png" width="100%" alt="Real RGB and thermal pairs"><br>
  <sub>Real RGB / thermal pairs in clear weather, dense fog and snow (<a href="docs/phases/phase_08_thermal_stf.md">Phase 8</a>)</sub>
</p>

<p align="center">
  <img src="results/visualizations/phase_06/attention_evolution.gif" width="100%" alt="Local cross-modal attention during training"><br>
  <sub>Local cross-modal attention during training (<a href="docs/phases/phase_06_attention.md">Phase 6</a>)</sub>
</p>

<p align="center">
  <img src="results/visualizations/phase_05/lifting_sweep.gif" width="100%" alt="Stereo pixels lifted into the BEV grid"><br>
  <sub>Stereo pixels lifted into the BEV grid (<a href="docs/phases/phase_05_bev_fusion.md">Phase 5</a>)</sub>
</p>

<p align="center">
  <img src="results/visualizations/phase_04/detections.gif" width="100%" alt="LiDAR-only pillar detector"><br>
  <sub>LiDAR-only pillar detector (<a href="docs/phases/phase_04_lidar_detector.md">Phase 4</a>)</sub>
</p>

<p align="center">
  <img src="results/visualizations/phase_03/depth_sequence.gif" width="70%" alt="SGBM stereo depth with LR check"><br>
  <sub>SGBM stereo depth with left-right consistency check (<a href="docs/phases/phase_03_features.md">Phase 3</a>)</sub>
</p>

<p align="center">
  <img src="results/visualizations/phase_02/kitti_frames.gif" width="100%" alt="Validated LiDAR-camera geometry"><br>
  <sub>Validated LiDAR–camera geometry (<a href="docs/phases/phase_02_kitti_geometry.md">Phase 2</a>)</sub>
</p>

## Quick start

```bash
git clone https://github.com/harishnr93/argus-bev.git && cd argus-bev
python3 -m venv .venv && source scripts/activate_env.sh
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt && pip install --no-deps -e .
python scripts/check_environment.py
python scripts/download_kitti.py --subset 200      # dev subset (~705 MB); full data and caches: docs/setup.md
pytest -q
# Phase 7 controlled comparison and robustness evaluation (needs the full camera cache):
CONFIG_DIR=configs/reliability PREFIX=p7_ bash scripts/run_fusion_experiments.sh fixed attention reliability reliability_dropout
python scripts/evaluate_robustness.py && python scripts/visualize_reliability.py
# Phase 8 thermal on Seeing Through Fog (registration required; see the phase doc for data preparation):
python scripts/calibrate_thermal.py && bash scripts/run_thermal_experiments.sh
python scripts/analyze_thermal_results.py && python scripts/visualize_thermal.py data && python scripts/visualize_thermal.py models
# Phase 9 predictive uncertainty (KITTI, LiDAR-only):
CONFIG_DIR=configs/uncertainty PREFIX=p9_ bash scripts/run_fusion_experiments.sh l1_baseline nll_xyz nll_full l1_nb nll_xyz_nb nll_full_nb
python scripts/evaluate_uncertainty.py && python scripts/analyze_uncertainty.py && python scripts/visualize_uncertainty.py
# Phase 10 robustness benchmark (needs the Phase 4/7/8/9 checkpoints; resumable; ~5 h on the GTX 1650 Ti):
bash scripts/run_phase10.sh                      # train 3 baselines, run 3 suites, profile, aggregate, figures, failures, GIFs
python scripts/run_benchmark.py --suite configs/benchmark/suite_kitti.yaml        # one suite: raw results + manifest
python scripts/aggregate_benchmark.py --suite configs/benchmark/suite_kitti.yaml  # CSV / JSON reports with CIs
python scripts/visualize_benchmark.py plots --suite configs/benchmark/suite_kitti.yaml   # also: failures, gif
# Phase 11 official evaluation, profiling and reports (needs the earlier checkpoints; ~9 h):
python scripts/build_kitti_devkit.py                   # official KITTI devkit -> third_party/ (git-ignored)
bash scripts/run_phase11.sh                            # train 6 ablations, devkit eval, robustness, profile, report
python scripts/evaluate_kitti.py --checkpoint checkpoints/p11_rd_nll_nb/latest.pt [--fp16] [--validate]
```

More: [setup and data](docs/setup.md) · [coordinate conventions](docs/conventions_summary.md)
([full derivation](docs/coordinate_frames.md)) · per-phase write-ups in [docs/phases/](docs/phases/).

## Repository layout

```
argus_bev/  bev/ (grid, lifting, aggregation)  calibration/  datasets/ (KITTI, LiDAR, fusion, robust, STF)
            depth/ (SGBM)  evaluation/ (decode, NMS, AP|R40)  features/  fusion/ (concat, fixed weight,
            window attention, reliability)  geometry/  losses/  models/  ops/  robustness/  training/
            uncertainty/ (NLL, von Mises, calibration metrics)  utils/  visualization/
configs/    base.yaml  detection/  fusion/ (P5)  attention/ (P6)  reliability/ (P7)  stf/ (P8)  uncertainty/ (P9)
            benchmark/ (P10 suites)  phase11/ (P11 ablations)  features/  splits/
scripts/    data download and validation, feature caching, training runners, evaluation, profiling, plots
tests/      unit/ + integration/ (real-data tests skip when the data is absent)
docs/       setup, conventions, experiments.md (all results), phases/phase_NN_*.md
results/    metrics (JSON), evaluation/ (P11 devkit results + tables), benchmark/ (P10 reports), visualizations/phase_NN/
            data/, checkpoints/ and third_party/ (KITTI devkit) are git-ignored
```

## References

- A. Geiger, P. Lenz, R. Urtasun. *Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite.* CVPR 2012. [cvlibs.net/datasets/kitti](https://www.cvlibs.net/datasets/kitti/)
- A. H. Lang et al. *PointPillars: Fast Encoders for Object Detection from Point Clouds.* CVPR 2019. [arXiv:1812.05784](https://arxiv.org/abs/1812.05784)
- T. Yin, X. Zhou, P. Krähenbühl. *Center-based 3D Object Detection and Tracking.* CVPR 2021. [arXiv:2006.11275](https://arxiv.org/abs/2006.11275)
- X. Zhou, D. Wang, P. Krähenbühl. *Objects as Points.* 2019. [arXiv:1904.07850](https://arxiv.org/abs/1904.07850)
- A. Geiger, P. Lenz, R. Urtasun. KITTI object development kit (`evaluate_object.cpp`), used unmodified apart from file I/O. [cvlibs.net/datasets/kitti/eval_object.php](https://www.cvlibs.net/datasets/kitti/eval_object.php)
- A. Simonelli et al. *Disentangling Monocular 3D Object Detection* (AP\|R40). ICCV 2019. [arXiv:1905.12365](https://arxiv.org/abs/1905.12365)
- H. Hirschmüller. *Stereo Processing by Semiglobal Matching and Mutual Information.* TPAMI 2008. [doi:10.1109/TPAMI.2007.1166](https://doi.org/10.1109/TPAMI.2007.1166)
- K. He et al. *Deep Residual Learning for Image Recognition.* CVPR 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
- Y. Wang et al. *Pseudo-LiDAR from Visual Depth Estimation.* CVPR 2019. [arXiv:1812.07179](https://arxiv.org/abs/1812.07179)
- J. Philion, S. Fidler. *Lift, Splat, Shoot.* ECCV 2020. [arXiv:2008.05085](https://arxiv.org/abs/2008.05085)
- Z. Liu et al. *BEVFusion: Multi-Task Multi-Sensor Fusion with Unified Bird's-Eye View Representation.* ICRA 2023. [arXiv:2205.13542](https://arxiv.org/abs/2205.13542)
- X. Bai et al. *TransFusion: Robust LiDAR-Camera Fusion for 3D Object Detection with Transformers.* CVPR 2022. [arXiv:2203.11496](https://arxiv.org/abs/2203.11496)
- Z. Liu et al. *Swin Transformer* (window attention, relative position bias). ICCV 2021. [arXiv:2103.14030](https://arxiv.org/abs/2103.14030)
- N. Neverova et al. *ModDrop: Adaptive Multi-Modal Gesture Recognition* (modality dropout). TPAMI 2016. [arXiv:1501.00102](https://arxiv.org/abs/1501.00102)
- D. Hendrycks, T. Dietterich. *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations.* ICLR 2019. [arXiv:1903.12261](https://arxiv.org/abs/1903.12261)
- A. Kendall, Y. Gal. *What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?* NeurIPS 2017. [arXiv:1703.04977](https://arxiv.org/abs/1703.04977)
- M. Seitzer et al. *On the Pitfalls of Heteroscedastic Uncertainty Estimation with Probabilistic Neural Networks* (β-NLL). ICLR 2022. [arXiv:2203.09168](https://arxiv.org/abs/2203.09168)
- V. Kuleshov, N. Fenner, S. Ermon. *Accurate Uncertainties for Deep Learning Using Calibrated Regression.* ICML 2018. [arXiv:1807.00263](https://arxiv.org/abs/1807.00263)
- D. Levi et al. *Evaluating and Calibrating Uncertainty Prediction in Regression Tasks* (ENCE). 2019. [arXiv:1905.11659](https://arxiv.org/abs/1905.11659)
- K. V. Mardia, P. E. Jupp. *Directional Statistics.* Wiley 2000 (von Mises distribution).

ARGUS-BEV is an independent implementation inspired by these works and does not reproduce their
published results.

## License

MIT; see [LICENSE](LICENSE).
