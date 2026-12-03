# ARGUS-BEV

**Uncertainty-Aware Multimodal Transformer Fusion for Robust 3D Object Detection**

ARGUS-BEV is a lightweight, reproducible 3D object detection stack in Bird's-Eye-View (BEV). It
fuses LiDAR, RGB, stereo-derived depth and (on Seeing Through Fog) real thermal infrared on one BEV grid and learns how much to trust each sensor
in every cell. It is built and measured on a **4 GB GTX 1650 Ti** at batch size 1. Every number here
was measured on that hardware with the scripts in this repository: KITTI-style AP|R40 from our own
evaluator on a reduced range (not the official devkit), single training runs unless stated otherwise.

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

Tests: **280/280 pass on CUDA; 276 + 4 skipped (CUDA-only) on CPU**. Results are single training runs: 1–2 AP-point differences are within what
run-to-run variance could explain, unless a confidence interval says otherwise.

## Architecture

<p align="center">
  <img src="docs/assets/architecture.svg" width="640" alt="ARGUS-BEV architecture flowchart">
</p>

<sub>Source: [docs/assets/architecture.dot](docs/assets/architecture.dot) (`dot -Tsvg docs/assets/architecture.dot -o docs/assets/architecture.svg`).</sub>

Design rules: frozen 2D encoders, no global attention over the dense BEV, no custom CUDA ops,
missing modalities are masked and never fabricated, and every phase is validated (tests, real-data
checks, measured GPU numbers) before the next one starts.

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
```

More: [setup and data](docs/setup.md) · [coordinate conventions](docs/conventions_summary.md)
([full derivation](docs/coordinate_frames.md)) · per-phase write-ups in [docs/phases/](docs/phases/).

## Repository layout

```
argus_bev/  bev/ (grid, lifting, aggregation)  calibration/  datasets/ (KITTI, LiDAR, fusion, robust, STF)
            depth/ (SGBM)  evaluation/ (decode, NMS, AP|R40)  features/  fusion/ (concat, fixed weight,
            window attention, reliability)  geometry/  losses/  models/  ops/  robustness/  training/
            utils/  visualization/
configs/    base.yaml  detection/  fusion/ (P5)  attention/ (P6)  reliability/ (P7)  stf/ (P8)  features/  splits/
scripts/    data download and validation, feature caching, training runners, evaluation, profiling, plots
tests/      unit/ + integration/ (real-data tests skip when the data is absent)
docs/       setup, conventions, phases/phase_0N_*.md
results/    metrics (JSON) and visualizations/phase_0N/; data/ and checkpoints/ are git-ignored
```

## References

- A. Geiger, P. Lenz, R. Urtasun. *Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite.* CVPR 2012. [cvlibs.net/datasets/kitti](https://www.cvlibs.net/datasets/kitti/)
- A. H. Lang et al. *PointPillars: Fast Encoders for Object Detection from Point Clouds.* CVPR 2019. [arXiv:1812.05784](https://arxiv.org/abs/1812.05784)
- T. Yin, X. Zhou, P. Krähenbühl. *Center-based 3D Object Detection and Tracking.* CVPR 2021. [arXiv:2006.11275](https://arxiv.org/abs/2006.11275)
- X. Zhou, D. Wang, P. Krähenbühl. *Objects as Points.* 2019. [arXiv:1904.07850](https://arxiv.org/abs/1904.07850)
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

ARGUS-BEV is an independent implementation inspired by these works and does not reproduce their
published results.

## License

MIT; see [LICENSE](LICENSE).
