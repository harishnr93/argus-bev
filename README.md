# ARGUS-BEV

**Uncertainty-aware multimodal transformer fusion for robust 3D object detection, on a 4 GB GPU**

ARGUS-BEV detects cars in 3D from LiDAR, RGB, stereo depth and (on Seeing Through Fog) real thermal infrared.
- **One grid:** every sensor is moved into a single Bird's-Eye-View grid.
- **Learned trust:** a small network decides how much to trust each sensor in every cell.
- **Uncertainty:** each box comes with a predicted localisation uncertainty.
- **Measured on modest hardware:** everything was trained and measured on a **GTX 1650 Ti (4 GB), batch size 1**.
- **Honest reporting:** experiments that were not run are marked *not run*, and every result comes from a single
  training run unless a confidence interval is given.

<p align="center">
  <img src="results/visualizations/phase_12/sequence_final_model.gif" width="100%" alt="Final model on a KITTI val drive"><br>
  <sub>Final model on one KITTI val drive in temporal order: camera with projected 3D boxes (GT green), BEV detections, per-cell stereo-depth reliability</sub>
</p>

| | |
|:-:|:-:|
| <img src="results/visualizations/phase_12/degradation_000008.gif" width="430"><br><sub>Sensor degradation on one frame: dark / blurred RGB, noisy or missing depth, no cameras, LiDAR dropout, rotated calibration</sub> | <img src="results/visualizations/phase_08/benchmark_weather.png" width="430"><br><sub>Seeing Through Fog: 3D / BEV AP per weather split with and without real thermal</sub> |

## Contents
[Overview](#1-overview) · [Motivation](#2-motivation) · [Hypotheses](#3-research-hypotheses) · [Architecture](#4-architecture) ·
[Datasets](#5-datasets-and-sensor-specifications) · [Calibration](#6-calibration-and-coordinate-frames) ·
[LiDAR](#7-lidar-features) · [RGB + depth](#8-rgb-and-stereo-depth-encoding) · [Thermal](#9-thermal-encoding) ·
[BEV alignment](#10-bev-alignment) · [Cross-modal transformer](#11-cross-modal-transformer) · [Reliability](#12-reliability-estimation) ·
[3D head](#13-3d-detection-head) · [Uncertainty](#14-uncertainty-estimation) · [Training](#15-training-methodology) ·
[Baselines](#16-baselines) · [Metrics](#17-evaluation-metrics) · [Robustness](#18-robustness-experiments) ·
[Results](#19-quantitative-results) · [GPU](#20-gpu-memory-and-latency) · [Install](#21-installation) ·
[Data prep](#22-dataset-preparation) · [Train](#23-training-commands) · [Infer](#24-inference-commands) ·
[Visualise](#25-visualization-commands) · [Tests](#26-testing) · [Limitations](#27-known-limitations) · [Future work](#28-future-research) ·
[Status](#implementation-status) · [Licences](#datasets-third-party-software-and-licences)

## 1. Overview

| Phase | What was built | Write-up |
|---|---|---|
| 1–3 | Environment and GPU benchmark; KITTI geometry with 6 real-data validation gates; SGBM stereo depth and frozen ResNet-18 feature cache | [1](docs/phases/phase_01_environment.md) · [2](docs/phases/phase_02_kitti_geometry.md) · [3](docs/phases/phase_03_features.md) |
| 4–6 | Pillar LiDAR detector; camera → BEV lifting; local cross-modal window attention | [4](docs/phases/phase_04_lidar_detector.md) · [5](docs/phases/phase_05_bev_fusion.md) · [6](docs/phases/phase_06_attention.md) |
| 7–9 | Reliability-guided fusion with modality dropout; real thermal on Seeing Through Fog; predictive localisation uncertainty | [7](docs/phases/phase_07_reliability.md) · [8](docs/phases/phase_08_thermal_stf.md) · [9](docs/phases/phase_09_uncertainty.md) |
| 10–11 | Robustness benchmark (25 corruptions × 3 severities); official KITTI devkit evaluation, ablations, profiling | [10](docs/phases/phase_10_robustness_benchmark.md) · [11](docs/phases/phase_11_evaluation_optimisation.md) |
| 12 | `argus-bev` inference CLI, demo outputs, ROS 2 node, Argoverse 2 via py123d, the 32 m starting configuration, reproducibility record | [12](docs/phases/phase_12_reproducible_demo.md) |

All numbers are in **[docs/experiments.md](docs/experiments.md)**. Design notes are in [architecture](docs/architecture.md) ·
[geometry](docs/geometry.md) · [fusion](docs/fusion.md) · [uncertainty](docs/uncertainty.md) ·
[reproducibility](docs/reproducibility.md) · [limitations](docs/limitations.md).

## 2. Motivation
LiDAR and cameras fail in different ways: darkness, blur, stereo noise, sparse points, drifting calibration.
A fusion model should:
- use a sensor where it helps;
- fall back cleanly where it does not;
- say how sure it is.

It should also fit the compute budget of a small embedded GPU. This project builds that stack end to end and measures
it honestly: official devkit, paired confidence intervals, real and synthetic degradations, and measured memory and
latency.

## 3. Research hypotheses
| Hypothesis | Outcome |
|---|---|
| H1: geometry-aware camera fusion improves 3D detection over LiDAR alone | **Partly.** +5.8 3D AP under one protocol (63.48 vs 57.66), almost all of it from stereo depth (+4.3) rather than RGB (+0.6). A better-trained LiDAR-only model reaches 66.22 |
| H2: per-cell reliability weights make fusion robust to sensor faults | **Not by themselves.** Robustness comes from modality-dropout training. The weights track LiDAR density, but not camera quality or calibration errors |
| H3: thermal helps in fog and at night | **Not supported** on STF. No measurable gain in any weather; the learned thermal weight is about 0.07 |
| H4: predicted σ is informative and helps training | **Yes, with caveats.** +3.0 AP [1.3, 3.7] from NLL training, and σ ranks errors. It needs a post-hoc scale and does not react to sensor faults |
| H5: the models transfer to another vehicle and city | **No.** 6–7 3D AP zero-shot on Argoverse 2 (Phase 12); see [§19](#19-quantitative-results) for fine-tuning |

## 4. Architecture
<p align="center"><img src="docs/assets/architecture.svg" width="100%" alt="Architecture"></p>

- **LiDAR:** pillars feed a BEV backbone.
- **Cameras:** frozen ResNet-18 features and SGBM stereo depth are lifted pixel by pixel into the **same** BEV grid.
- **Fusion:** reliability-guided cross-attention inside 4 × 4 BEV windows, with a gate and a LiDAR residual.
- **Head:** a center-based head predicts boxes and σ.

The model has 2.28 M trainable parameters and runs in 39.5 ms with 156 MB peak memory.
Details: [docs/architecture.md](docs/architecture.md).

## 5. Datasets and sensor specifications
| Dataset | Sensors used | Frames (train / val) | Role |
|---|---|---|---|
| KITTI object | HDL-64 LiDAR, colour stereo 1242 × 375, 0.54 m baseline | 3,667 / 3,814 (drive-disjoint split of the training set) | main benchmark |
| Seeing Through Fog | HDL-64 LiDAR, FIR thermal camera, stereo | official splits, clear weather + fog / snow / rain | thermal, real adverse weather |
| Argoverse 2 Sensor, via [py123d](https://github.com/kesai-labs/py123d) | two VLP-32C LiDARs, **greyscale** stereo 2048 × 1550, 0.5 m baseline | 1,886 / 352 (24 / 11 logs) | cross-dataset transfer |

## 6. Calibration and coordinate frames
- **Frames and boxes:** LiDAR x forward / y left / z up; rectified camera x right / y down / z forward; explicit
  `T_a_from_b` transforms and box conversions.
- **Validation:** every transform is unit-tested and checked by a real-data validation gate.
- **Thermal:** the FIR calibration is **estimated**, because STF releases none.
- **Argoverse 2:** the stereo pair is rectified with OpenCV, and a "virtual velodyne" is placed 1.73 m above the
  ground.

[docs/geometry.md](docs/geometry.md) · [coordinate_frames.md](docs/coordinate_frames.md)

## 7. LiDAR features
- **Pillars:** 0.16 m pillars over the camera field of view (0.125 m in the 32 m configuration).
- **Pillar encoding:** per-point PointNet with max-pooling, then scattered into a BEV pseudo-image.
- **Backbone:** 3-stage backbone (strides 2/2/2) with upsampling to a 0.32 m BEV.
- No custom CUDA ops. [Phase 4](docs/phases/phase_04_lidar_detector.md)

## 8. RGB and stereo depth encoding
- **Stereo depth:** SGBM with a left-right check on the 192 × 624 network image; median error 1.4 % against LiDAR
  on KITTI.
- **RGB features:** frozen ImageNet ResNet-18 up to `layer2` (stride 8).
- **Depth features:** a small trainable depth CNN.
- **Lifting:** each valid pixel is back-projected with its own depth. There is no depth-bin frustum.

[Phase 3](docs/phases/phase_03_features.md) · [Phase 5](docs/phases/phase_05_bev_fusion.md)

## 9. Thermal encoding
- **Input:** bit-depth-aware normalisation and local contrast.
- **Encoder:** a small CNN trained from scratch.
- **Projection:** there is no thermal stereo, so thermal features are painted onto LiDAR points and pooled into the
  BEV.

[Phase 8](docs/phases/phase_08_thermal_stf.md)

## 10. BEV alignment
- **Shared grid:** all modalities share one metric grid in the LiDAR frame.
- **Cell alignment:** the pillar grid is exactly 2× the fusion grid, so cells align by construction.
- **Augmentation:** handled by transforming the camera → LiDAR map (M₄ T), so images are never warped.
- **Aggregation:** each modality keeps its own channels (a mean per cell). Counts are used only as masks.

[docs/geometry.md](docs/geometry.md)

## 11. Cross-modal transformer
- **Queries and keys:** LiDAR cells are the queries; camera cells in the same 4 × 4 window are the keys.
- **Position and modality:** relative-position bias and modality embeddings.
- **Masking:** a masked softmax with an exact LiDAR-only fallback.
- **Cost:** linear. Scores take 4 MB, against 4 GB for global attention over 128 × 128 cells.

[docs/fusion.md](docs/fusion.md) · [Phase 6](docs/phases/phase_06_attention.md)

## 12. Reliability estimation
- **Weights:** per modality, a small net reads the embedding plus quality cues (density, luminance, contrast,
  stereo confidence and spread). A masked softmax gives per-cell weights w_m.
- **Use:** the weights bias the attention keys (+log w) and gate the camera update.
- **Training:** modality dropout (20 %) teaches the model to run without a stream.

[Phase 7](docs/phases/phase_07_reliability.md)

## 13. 3D detection head
- **Head:** CenterPoint-style heatmap plus box regression (x, y, z, log l / w / h, sin / cos yaw).
- **Supervision:** 3 × 3 centre neighbourhood.
- **Decoding:** top-k, then rotated-IoU NMS.

[Phase 4](docs/phases/phase_04_lidar_detector.md)

## 14. Uncertainty estimation
- **Prediction:** aleatoric σ for every box parameter.
- **Losses:** Gaussian NLL on x, y, z and log sizes; von Mises on yaw. The log variance is soft-clamped.
- **Final model:** uses x, y, z.
- **Output:** σ is exported per detection (raw, uncalibrated) and drawn as 2σ ellipses.

[docs/uncertainty.md](docs/uncertainty.md) · [Phase 9](docs/phases/phase_09_uncertainty.md)

## 15. Training methodology
- **Common settings:**
  - batch 1 with gradient accumulation 4;
  - AdamW, one-cycle learning rate, clip;
  - FP32 (`amp: auto` measured FP16 3–5× slower here);
  - seed 42;
  - flip / rotation / scale augmentation.
- **Fusion models:**
  - 40 % clean samples, otherwise one graded corruption;
  - 20 % modality dropout;
  - initialised from the LiDAR detector, 6 epochs.
- **Phase 12 starting configuration:**
  - 32 m × 32 m at 0.25 m;
  - trained from scratch for 30 epochs, lr 2e-4, clip 5;
  - [configs/phase12/start_32m.yaml](configs/phase12/start_32m.yaml).

## 16. Baselines
Every baseline is trained under one protocol: same data, schedule and degradation mix. The baselines are:
- LiDAR-only;
- concatenation;
- fixed weights;
- plain cross-attention;
- reliability without dropout;
- reliability with modality dropout;
- matched L1 vs NLL heads.

[docs/experiments.md](docs/experiments.md#detection-benchmark)

## 17. Evaluation metrics
- **Primary:** the official KITTI devkit (I/O-only patch; the Python port matches it to 10⁻⁶), Car, IoU 0.7,
  AP|R40 Easy / Moderate / Hard, 3D and BEV.
- **Robustness:** AP retention with paired frame-bootstrap 95 % CIs.
- **Uncertainty:** NLL, coverage, ECE, Spearman ρ.
- **Compute:** latency median / p90 and peak VRAM.

## 18. Robustness experiments
- **Corruptions:** 25 conditions × 3 physically parameterised severities, covering RGB, depth, LiDAR (including
  Beer–Lambert fog range loss), thermal, assumed calibration errors and physical sensor motion.
- **Reproducibility:** frame-keyed seeds and manifests.
- **Finding:** only modality-dropout fusion never falls below LiDAR-only (above it in 35/36 camera / calibration
  conditions).

[Phase 10](docs/phases/phase_10_robustness_benchmark.md)

<p align="center"><img src="results/visualizations/phase_10/kitti/retention_heatmap.png" width="70%" alt="Retention heatmap"></p>

## 19. Quantitative results
Official KITTI devkit, val split (3,814 frames), Car, IoU 0.7, AP|R40 Easy / Moderate / Hard:

| Model | Region | 3D | BEV | Latency | Peak VRAM |
|---|---|---|---|---|---|
| **Final** (LiDAR + RGB + stereo, reliability + dropout, NLL) | 40.96 m | **73.51 / 63.48 / 58.25** | 92.61 / 88.20 / 81.25 | 39.5 ms | 156 MB |
| LiDAR-only (same protocol) | 40.96 m | 65.70 / 57.66 / 51.55 | 92.59 / 86.60 / 81.06 | 18.5 ms | 150 MB |
| Phase 12 start config (32 m at 0.25 m, from scratch, 30 epochs) | 32 m | 68.14 / 64.72 / 59.63 | 92.60 / 92.23 / 86.93 | 30.9 ms | 91 MB |
| Final, evaluated on the same 32 m region | 32 m | 76.07 / 75.16 / 69.78 | 94.96 / 93.02 / 89.59 | – | – |
| LiDAR-only, evaluated on the same 32 m region | 32 m | 68.30 / 67.66 / 62.58 | 92.99 / 92.85 / 87.53 | – | – |

Compare rows only within one region: the 32 m region is easier (closer cars). The **starting configuration** is a
memory-conscious first setting, not a tuned one. On the same region it is about 10 3D AP below the final model and at
or below LiDAR-only (−2.9 moderate). Next steps for it are in [§28](#28-future-research).

**Argoverse 2 via py123d** (352 val frames from 11 logs; KITTI-style levels using an occlusion proxy, *not* official AV2 metrics):

| Model | KITTI val 3D | AV2 zero-shot 3D / BEV | AV2 fine-tuned (6 epochs) 3D / BEV |
|---|---|---|---|
| LiDAR-only | 65.70 / 57.66 / 51.55 | 7.04 / 6.46 / 6.40 · 53.71 / 52.33 / 50.74 | 40.08 / 37.32 / 37.31 · 74.91 / 73.15 / 71.02 |
| Final fusion | 73.51 / 63.48 / 58.25 | 7.29 / 7.34 / 7.16 · 50.05 / 47.90 / 47.27 | 39.99 / 38.10 / 38.01 · 75.56 / 73.57 / 71.42 |
| 32 m start config | (32 m region) 68.14 / 64.72 / 59.63 | 6.59 / 6.70 / 6.74 · 48.37 / 48.42 / 47.15 | not run |

- **BEV transfers, 3D does not.** Boxes land in the right place (about 50 BEV AP zero-shot) but at the wrong height
  and size.
- **Fine-tuning closes much of the gap.** Fusion and LiDAR-only end up level: +0.8 3D AP, paired 95 % CI [−2.7, 3.5].
- **The AV2 camera branch hurts.** The fine-tuned fusion model scores *higher* with both cameras removed (41.6 vs
  37.0, retention 1.12 [1.05, 1.18]); removing only stereo depth costs 10 %. The greyscale images and the 27 %
  stereo-depth outliers found by the validation gates are the likely causes; this is not yet isolated.

<p align="center"><img src="results/visualizations/phase_12/av2_comparison.png" width="70%" alt="KITTI vs AV2"></p>


Full tables: [experiments.md](docs/experiments.md) (detection, ablations, robustness, memory / latency, optimisation,
failure cases, Phase 12).

## 20. GPU memory and latency
- **Hardware:** GTX 1650 Ti, FP32, batch 1, on an otherwise idle GPU.
- **Final model:** 39.5 ms and 156 MB allocated at inference; 642 MB reserved in training.
- **Precision:** FP16 keeps AP but is **2× slower** without tensor cores, so `amp: auto` selects FP32.
- **Optimisation:** fused BEV aggregation and pre-filtered NMS cut latency by up to 18 %, with bit-identical AP.

[Phase 11](docs/phases/phase_11_evaluation_optimisation.md)

<p align="center"><img src="results/visualizations/phase_11/pareto.png" width="60%" alt="Accuracy vs latency"></p>

## 21. Installation
```bash
git clone https://github.com/harishnr93/argus-bev.git && cd argus-bev
python3 -m venv .venv && source scripts/activate_env.sh
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt && pip install --no-deps -e .      # also installs the `argus-bev` command
argus-bev check                                                     # GPU / CPU compatibility and data checks
```

## 22. Dataset preparation
```bash
python scripts/download_kitti.py && python scripts/validate_kitti.py --root data/kitti_native/object
python scripts/cache_features.py --root data/kitti_native/object --split all      # stereo depth + RGB features
python scripts/build_kitti_devkit.py                                              # official devkit -> third_party/
bash scripts/run_av2_py123d.sh       # Argoverse 2 subset -> py123d -> KITTI layout (needs .venv-py123d; 11.5 GB)
```
Seeing Through Fog needs registration: [Phase 8](docs/phases/phase_08_thermal_stf.md). Details: [setup](docs/setup.md).

## 23. Training commands
```bash
python -m argus_bev.training.train_detector --config configs/phase12/start_32m.yaml --root data/kitti_native/object
CONFIG_DIR=configs/phase11 PREFIX=p11_ bash scripts/run_fusion_experiments.sh rd_nll_nb    # final model
bash scripts/run_phase10.sh && bash scripts/run_phase11.sh                                # all benchmark models
python scripts/evaluate_kitti.py --checkpoint checkpoints/p11_rd_nll_nb/latest.pt          # official devkit
```

## 24. Inference commands
```bash
argus-bev infer --frames 000008 --viz                        # KITTI + JSON export, figure
argus-bev infer --frames 000008 --available lidar,depth      # platform without RGB
argus-bev infer --frames 000008 --drop camera                # sensor dropout
argus-bev sequence --drive auto --n 20 --gif                 # one drive in temporal order
argus-bev infer --root data/av2_native/object --frames 001985 --viz   # another dataset in KITTI layout
```
An optional ROS 2 node (`python -m argus_bev.ros2.node`) publishes MarkerArray and JSON. See [Phase 12](docs/phases/phase_12_reproducible_demo.md#ros-2-adapter-optional).

## 25. Visualization commands
```bash
argus-bev demo --thermal-frame 2018-02-03_22-10-20_00200 --out results/visualizations/phase_12   # all demo figures + GIFs
argus-bev degrade --frame 000008 --conditions clean rgb_dark:3 depth_drop camera_drop lidar_dropout:3 --gif
python scripts/visualize_benchmark.py plots --suite configs/benchmark/suite_kitti.yaml          # robustness plots
```

## 26. Testing
```bash
pytest -q                     # unit + integration; real-data tests skip when data / checkpoints are absent
```
Last run (2026-12-04): **352 passed** on the GPU (unit + integration, including the ROS 2 loopback with ROS sourced);
**330 passed, 7 skipped** (CUDA-only) on CPU with `CUDA_VISIBLE_DEVICES=` (unit). `argus-bev check` passes on GPU
and CPU-only; CPU and GPU detections agree to 0.000 cm.

## 27. Known limitations
- **Single training runs:** differences of 1–2 AP are not established.
- **Scope:** Car only, at reduced range (≤ 40.96 m).
- **3D AP is limited by height:** most misses are height errors.
- **Reliability weights** ignore camera quality and calibration errors.
- **σ** is uncalibrated and blind to sensor faults.
- **Thermal** brings no measurable gain.
- **Cross-dataset transfer** is poor, and the AV2 levels are a proxy.

Full list: [docs/limitations.md](docs/limitations.md).

## 28. Future research
Planned, not yet run:
- 32 m starting configuration: LiDAR pre-training, NLL head and a longer schedule (it trails the final model by 10 AP on the same region);
- 3-seed variance;
- full 70 m range with Pedestrian / Cyclist;
- z/height refinement;
- supervised reliability weights;
- epistemic uncertainty (ensembles);
- temporal BEV fusion;
- mixed KITTI + AV2 training, and more py123d datasets (nuScenes, PandaSet, Waymo);
- TensorRT on a tensor-core GPU.

Each item has a first experiment in [docs/limitations.md](docs/limitations.md#future-research-planned-work-none-of-it-run-yet).

## Implementation status
| Status | Items |
|---|---|
| **Implemented and tested** | KITTI geometry + 6 validation gates; SGBM stereo + RGB feature cache; pillar LiDAR detector; camera → BEV lifting; window cross-attention; reliability fusion + modality dropout; NLL uncertainty heads; 25-corruption robustness benchmark; official devkit evaluation; `argus-bev` CLI (infer / sequence / degrade / demo / check), modality selection, sensor dropout, KITTI + JSON export; demo figures and GIFs; GPU/CPU checks; Argoverse 2 via py123d (export, gates, zero-shot, fine-tune, benchmark); 32 m starting configuration; reproducibility record |
| **Implemented but not fully tested** | ROS 2 node (loopback only; no vehicle, bags or real-time sync); thermal pipeline (estimated calibration, STF only); AV2 export (stereo/LiDAR gate fails: roll −0.3° vs 0.2° tolerance, 27 % depth outliers) |
| **Planned** | Seed variance; full 70 m range and Pedestrian / Cyclist; z/height refinement; supervised reliability; epistemic uncertainty; temporal fusion; mixed KITTI + AV2 training; more py123d datasets; TensorRT on a tensor-core GPU |
| **Unsupported** | KITTI test-server submission; official AV2 metrics; FP16 speed-up on GPUs without tensor cores; multi-GPU / batch > 1 training on 4 GB |

## References
ARGUS-BEV is an independent implementation and does not reproduce the published results of the works below. The only
code derived from third-party code is the Python port of the KITTI devkit evaluation (see the licence table). Full citations: [docs/references.md](docs/references.md).

- **Datasets:** KITTI (Geiger et al., CVPR 2012) · Seeing Through Fog (Bijelic et al., CVPR 2020) ·
  Argoverse 2 (Wilson et al., NeurIPS 2021)
- **Methods:** PointPillars · CenterPoint · AP|R40 · SGM · ResNet · Lift-Splat-Shoot · BEVFusion · TransFusion · Swin ·
  ModDrop · ImageNet-C · Kendall & Gal · β-NLL
- **Tools:** py123d (dataset conversion) · KITTI object devkit (evaluation)

## Datasets, third-party software and licences
**No dataset files, pretrained weights or third-party code are stored in this repository.** Each is obtained from its
official source by the user, under its own terms:

| Item | Licence / terms | Source | Used here |
|---|---|---|---|
| KITTI object | [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/), academic use | [cvlibs.net/datasets/kitti](https://www.cvlibs.net/datasets/kitti/) | downloaded by `scripts/download_kitti.py` |
| Argoverse 2 Sensor | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), non-commercial; © 2021 Argo AI, LLC | [argoverse.org](https://www.argoverse.org/about.html) | 36-log subset, downloaded by `scripts/run_av2_py123d.sh` |
| Seeing Through Fog (DENSE) | research and teaching only; registration; no disclosure to third parties | [uni-ulm.de DENSE datasets](https://www.uni-ulm.de/en/in/institute-of-measurement-control-and-microtechnology/research/data-sets/dense-datasets/) | registered download; **no STF images or point clouds are published here** |
| py123d | Apache-2.0 | [github.com/kesai-labs/py123d](https://github.com/kesai-labs/py123d) | pip dependency in a separate venv, not vendored |
| KITTI object devkit | KITTI terms | [eval_object.php](https://www.cvlibs.net/datasets/kitti/eval_object.php) | downloaded and built locally into git-ignored `third_party/`; its evaluation logic is ported to Python in [kitti_official.py](argus_bev/evaluation/kitti_official.py) (attributed in the file) |
| ResNet-18 ImageNet weights | torchvision (BSD-3-Clause); trained on ImageNet | [pytorch.org/vision](https://pytorch.org/vision/stable/models.html) | downloaded at first use, git-ignored |

**What is published.**
- **Code:** own source code, configs and tests (test fixtures are synthetic).
- **Results:** metrics, logs and plots.
- **Figures that render KITTI or Argoverse 2 frames:** adaptations of those datasets, shared for non-commercial
  research under the datasets' CC BY-NC-SA licences, with attribution to the dataset authors.
- **Split files:** contain frame indices only.

## License
- **Code:** MIT; see [LICENSE](LICENSE). Exception: the devkit port in `argus_bev/evaluation/kitti_official.py` follows the KITTI devkit terms.
- **Figures derived from KITTI / Argoverse 2:** not covered by MIT. They follow CC BY-NC-SA 3.0 / 4.0 respectively.
- **Datasets:** none are redistributed. Using them requires accepting their own terms (all non-commercial).
