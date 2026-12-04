[README](../../README.md) · [experiments](../experiments.md) · [architecture](../architecture.md) · [reproducibility](../reproducibility.md) · [limitations](../limitations.md)

# Phase 12: Reproducible inference, demonstration, a new dataset through py123d, and the 32 m starting configuration

<p align="center">
  <img src="../../results/visualizations/phase_12/demo_overview_000008.png" width="100%" alt="Demo overview"><br>
  <sub>One KITTI val frame through the final model: camera with projected 3D boxes, stereo depth, LiDAR (3D), BEV with
  predicted σ (2σ ellipses), per-cell reliability weights of LiDAR / RGB / stereo depth and the camera gate</sub>
</p>

## What was built

| Piece | Where | Tested by |
|---|---|---|
| Unified inference CLI (`argus-bev check / infer / sequence / degrade / demo`) | [argus_bev/cli.py](../../argus_bev/cli.py) | `tests/unit/test_inference_cli.py`, `tests/integration/test_inference_real.py` |
| Inference engine: checkpoint → model; single frame, in-memory frame, sequences | [argus_bev/inference/engine.py](../../argus_bev/inference/engine.py) | equality with the evaluation path (`scripts/evaluate_kitti.py`) to 1e-7 |
| Available-modality selection (`--available`) and sensor-dropout inference (`--drop`, `--condition`) | engine `resolve_modalities`, `_remove_modality` | `--available lidar` gives exactly the `camera_drop` result |
| Prediction export: KITTI result files + JSON (boxes, scores, σ, reliability summary) | [argus_bev/inference/export.py](../../argus_bev/inference/export.py) | CLI test: 16-field KITTI lines, one per detection |
| GPU / CPU compatibility checks (software, device, tensor cores, VRAM, AMP probe, data, CPU-vs-GPU agreement) | [argus_bev/inference/compat.py](../../argus_bev/inference/compat.py) | `argus-bev check` (results below) |
| Online camera features for frames outside the cache; never a cache of another dataset | [argus_bev/inference/features_online.py](../../argus_bev/inference/features_online.py) | `tests/unit/test_dataset_isolation.py` |
| Automated visualisations and GIFs | [argus_bev/visualization/demo.py](../../argus_bev/visualization/demo.py) | demo outputs below |
| Optional ROS 2 node (PointCloud2 + stereo images → MarkerArray + JSON) | [argus_bev/ros2/](../../argus_bev/ros2/) | `tests/unit/test_ros2_conversions.py`; loopback `tests/integration/test_ros2_adapter.py` on ROS 2 Humble |
| AMP `auto`: time FP16 vs FP32 on the actual GPU, keep FP32 unless FP16 is ≥ 1.2× faster | [argus_bev/utils/device.py](../../argus_bev/utils/device.py) `resolve_amp` | unit test; decision stored in checkpoints |
| Recommended 32 m starting configuration, trained from scratch for 30 epochs | [configs/phase12/start_32m.yaml](../../configs/phase12/start_32m.yaml) | results below |
| New dataset: Argoverse 2 Sensor through [py123d](https://github.com/kesai-labs/py123d) → KITTI layout | [scripts/run_av2_py123d.sh](../../scripts/run_av2_py123d.sh), [argus_bev/datasets/py123d_kitti.py](../../argus_bev/datasets/py123d_kitti.py) | `tests/unit/test_py123d_kitti.py`, validation gates below |
| Reproducibility record | [scripts/reproducibility_report.py](../../scripts/reproducibility_report.py) | [reproducibility.md](../../results/metrics/phase_12/reproducibility.md) |

## Inference CLI

```bash
pip install --no-deps -e .                         # installs the `argus-bev` command
argus-bev check --frame 000008                     # software, GPU, VRAM, AMP probe, data, CPU-vs-GPU agreement
argus-bev infer --frames 000008 000021 --viz       # single frames -> out/kitti/*.txt, out/json/*.json, out/viz/*.png
argus-bev infer --frames 000008 --available lidar,depth     # a platform without an RGB stream
argus-bev infer --frames 000008 --drop camera               # sensor dropout (same as benchmark camera_drop)
argus-bev infer --frames 000008 --condition rgb_dark:3      # any of the 25 Phase 10 corruptions
argus-bev sequence --drive auto --n 20 --gif                # KITTI frames of one drive in temporal order (devkit mapping)
argus-bev degrade --frame 000008 --conditions clean rgb_dark:3 depth_drop camera_drop lidar_dropout:3 --gif
argus-bev demo --thermal-frame 2018-02-03_22-10-20_00200 --out results/visualizations/phase_12   # every demo output
argus-bev infer --root data/av2_native/object --frames 001985 --viz    # another dataset in KITTI layout
```

- **Inputs.** Every command takes `--checkpoint`, `--root`, `--device {auto,cuda,cpu}` and `--precision {fp32,fp16}`.
- **Manifest.** Each run writes `manifest.json` with the checkpoint SHA-256, epoch, condition, modalities, git state,
  environment and per-frame latency.
- **Unsupported modalities.** A request the model cannot serve (e.g. `--available rgb`: no LiDAR) exits with code 2
  and an explanation, never a traceback.
- **Modality removal.** A modality the platform lacks gets presence 0 and zeroed data, exactly as in modality-dropout
  training. It is never filled in.
- **Online camera features.** Frames outside the Phase 3 cache are computed online with the cache's own
  specification (SGBM parameters, image size, encoder layers). For a different dataset root, the engine uses only a
  camera cache built from that root (`dataset_root` in the cache manifest, or the cache's directory). Frame ids such as
  `001985` exist in KITTI *and* in the AV2 export, and an early version silently read the KITTI cache. The regression
  test is in `tests/unit/test_dataset_isolation.py`.

## ROS 2 adapter (optional)

```bash
source ~/ros2_humble/install/setup.bash
PYTHONPATH=$PYTHONPATH:$PWD .venv/bin/python -m argus_bev.ros2.node --ros-args \
    -p checkpoint:=checkpoints/p11_rd_nll_nb/latest.pt -p calib_file:=data/kitti_native/object/training/calib/000008.txt
```

- **Subscriptions:** `~/points` (PointCloud2), `~/image_left` and `~/image_right` (rectified Image).
- **Publications:** `~/detections` (MarkerArray) and `~/detections_json` (boxes, scores, σ, sensors used, latency).
- **Synchronisation:** images are matched to the LiDAR stamp within `max_sync_dt`. Without them the node runs
  LiDAR-only, with presence 0.
- **Conversions:** PointCloud2 / Image ↔ numpy, including padded, big-endian, float64 and 8-bit-intensity fields. They
  are ROS-free and unit-tested.
- **Loopback test:** publishes a real KITTI frame and checks the received detections against the engine. It runs
  with ROS sourced; `pyproject.toml` disables ROS's auto-loaded pytest plugins.
- **Not tested:** on a vehicle or with recorded bags.

## Results: the 32 m starting configuration

[configs/phase12/start_32m.yaml](../../configs/phase12/start_32m.yaml): seed 42, `amp: auto` (→ FP32), batch 1 ×
accumulation 4, KITTI Car, LiDAR + RGB + stereo, 32 m × 32 m BEV at 0.25 m, reliability transformer (E 32, 2 heads,
1 layer, window 4), modality dropout 0.15, no uncertainty head, AdamW 2e-4, wd 0.01, 30 epochs, clip 5. Trained **from
scratch** (no LiDAR pre-training), about 4.4 h, peak 331 MB in training.

Official devkit, all 3,814 val frames, Car, IoU 0.7, AP|R40 E / M / H, **same 32 m region for every row**:

| Model | 3D | BEV | Latency (FP32) | Peak allocated |
|---|---|---|---|---|
| 32 m start config, 30 epochs | 68.14 / 64.72 / 59.63 | 92.60 / 92.23 / 86.93 | 30.9 ms | 91 MB |
| Final model `p11_rd_nll_nb` | **76.07 / 75.16 / 69.78** | 94.96 / 93.02 / 89.59 | 34.4 ms | 156 MB |
| LiDAR-only `p10_lidar_only` | 68.30 / 67.66 / 62.58 | 92.99 / 92.85 / 87.53 | – | – |

- **Reading.** The starting configuration is −10.4 3D AP moderate below the final model and −2.9 below LiDAR-only on
  the same region. It saves memory (91 vs 156 MB) and 10 % latency. Single run; no CI.
- **Likely reasons (not tested):** no LiDAR pre-training (the final model starts from a trained LiDAR detector), no
  NLL head (+3.0 AP in Phase 9), and the short schedule (the own-evaluator val curve flattens at 63 in epochs 28–29).
- **Profiling:** `scripts/profile_phase11.py stages --runs p12_start_32m p11_rd_nll_nb --tag _p12`
  → [profile_stages_p12.json](../../results/evaluation/profile_stages_p12.json). FP16 autocast was 2.3× slower
  (71.9 ms); 3.3 GB free at start. This measurement gives the final model 34.4 ms; the README keeps the Phase 11
  value (39.5 ms).

## Results: Argoverse 2 through py123d

**Pipeline:** download 36 logs (11.5 GB) → py123d 0.7.0 conversion (own venv) → `py123d_dump.py` → KITTI-layout
export (stereo rectification, KITTI-aspect crop, virtual velodyne at 1.73 m, occlusion proxy from point counts) →
feature cache → zero-shot → 6-epoch fine-tune → robustness suite → report. One val log (0b86f508) has no stereo
calibration and is skipped. 1,886 train / 352 val frames.

**Validation gates** ([av2_validation.json](../../results/metrics/phase_12/av2_validation.json),
[plots](../../results/visualizations/phase_12/av2_validation/)): discovery, calibration, 2D/3D label consistency,
LiDAR-in-box (100 % of boxes ≥ 5 points, median 206) and split checks pass. **Stereo/LiDAR alignment fails:** 27 %
depth outliers (KITTI 9 %), median relative error 4.5 % (KITTI 1.3 %), roll minimum at −0.3° against a ±0.2°
tolerance on a flat curve. Box heights match the points to 1–3 cm.

| Model | KITTI val 3D | AV2 zero-shot 3D · BEV | AV2 fine-tuned 3D · BEV |
|---|---|---|---|
| LiDAR-only | 65.70 / 57.66 / 51.55 | 7.04 / 6.46 / 6.40 · 53.71 / 52.33 / 50.74 | 40.08 / 37.32 / 37.31 · 74.91 / 73.15 / 71.02 |
| Final fusion | 73.51 / 63.48 / 58.25 | 7.29 / 7.34 / 7.16 · 50.05 / 47.90 / 47.27 | 39.99 / 38.10 / 38.01 · 75.56 / 73.57 / 71.42 |
| 32 m start config | (32 m) 68.14 / 64.72 / 59.63 | 6.59 / 6.70 / 6.74 · 48.37 / 48.42 / 47.15 | not run |

Robustness suite on AV2 val (3D AP moderate, paired bootstrap 95 % CI; [full table](../../results/metrics/phase_12/av2_report.md)):
- fine-tuned fusion vs LiDAR-only, clean: +0.8 [−2.7, 3.5]: no established difference;
- fine-tuned fusion, **cameras removed: retention 1.12 [1.05, 1.18]**; RGB removed 1.06 [1.00, 1.13]; depth removed
  0.90 [0.83, 0.94]. The AV2 camera branch hurts as a whole; the cause (greyscale RGB, stereo errors, or both) is
  not isolated.

<p align="center">
  <img src="../../results/visualizations/phase_12/av2_comparison.png" width="80%" alt="KITTI vs AV2"><br>
  <img src="../../results/visualizations/phase_12/sequence_av2_finetuned.gif" width="100%" alt="AV2 fine-tuned"><br>
  <sub>Fine-tuned fusion model on one AV2 val log (greyscale left stereo image)</sub>
</p>

## Bugs found while adding a second dataset

| Bug | Effect | Fix and test |
|---|---|---|
| Inference on another root read the KITTI camera cache for equal frame ids | wrong camera features on AV2 | root-aware cache selection; `test_cache_root_matching`, `test_online_cache_ignores_foreign_cache` |
| `validate_kitti.py --root <AV2>` rewrote the KITTI split files | KITTI splits corrupted (restored from git; no run used them) | no silent overwrite, `--no-write-splits`; two tests |
| `cache_features.py` overwrote the tracked Phase 3 report | report lost (restored) | AV2 uses `--report` |
| ROS launch_testing pytest plugins failed to import | test collection error with ROS sourced | plugins disabled in `pyproject.toml` |

## Demo outputs ([results/visualizations/phase_12/](../../results/visualizations/phase_12/))

| File | Content |
|---|---|
| `demo_overview_000008.png` | RGB + projected 3D boxes, stereo depth, LiDAR, BEV with 2σ ellipses, reliability weights, camera gate |
| `demo_thermal_stf.png` (local only: STF data may not be redistributed) | real FIR thermal (estimated calibration), LiDAR, BEV, LiDAR / thermal reliability |
| `degradation_000008.{png,gif}` | one frame under clean, dark / blurred RGB, depth noise / drop, camera drop, LiDAR dropout, rotated calibration |
| `sequence_final_model.gif`, `sequence_final_model_camera_drop.gif` | one KITTI val drive in temporal order, all sensors / LiDAR only |
| `sequence_av2_finetuned.gif` | one AV2 val log, fine-tuned fusion model |
| `av2_comparison.png`, `av2_validation/` | KITTI → AV2 comparison and export validation plots |

## Tests (2026-12-04)

- GPU, ROS 2 Humble sourced: `pytest -q` → **352 passed** (unit + integration, incl. ROS 2 loopback).
- CPU only: `CUDA_VISIBLE_DEVICES= pytest -q tests/unit` → **330 passed, 7 skipped** (CUDA-only tests).
- `argus-bev check`: all checks pass on GPU and CPU-only; CPU vs GPU box difference 0.000 cm, score difference 3e-7.
- Dataset smoke: `validate_kitti.py --root data/kitti/object --no-write-splits` → all 6 gates pass (identity
  stereo/LiDAR outliers 9.0 %, regenerated split identical: 3,667 / 3,814 frames, 0 shared drives). On the working
  copy `data/kitti_native`, which holds only FoV-cropped LiDAR (`velodyne_fov/`), the LiDAR gates cannot run; the
  validator needs raw `velodyne/`. On AV2 every gate but stereo/LiDAR passes.

## Exact commands

```bash
python -m argus_bev.training.train_detector --config configs/phase12/start_32m.yaml --root data/kitti_native/object
python scripts/evaluate_kitti.py --checkpoint checkpoints/p12_start_32m/latest.pt
python scripts/evaluate_kitti.py --checkpoint checkpoints/p11_rd_nll_nb/latest.pt --extra-region r32=0,-16,32,16 --name p11_rd_nll_nb_r32
python scripts/evaluate_kitti.py --checkpoint checkpoints/p10_lidar_only/latest.pt --extra-region r32=0,-16,32,16 --name p10_lidar_only_r32
python scripts/profile_phase11.py stages --runs p12_start_32m p11_rd_nll_nb --tag _p12
bash scripts/run_av2_py123d.sh                       # download convert dump export cache zeroshot train eval_ft bench report
python scripts/validate_kitti.py --root data/av2_native/object --no-write-splits --stereo-frames 40 \
    --output results/metrics/phase_12/av2_validation.json --plot-dir results/visualizations/phase_12/av2_validation
argus-bev sequence --checkpoint checkpoints/av2_rd_nll_nb_ft/latest.pt --root data/av2_native/object --drive auto --n 20 \
    --gif results/visualizations/phase_12/sequence_av2_finetuned.gif
argus-bev demo --thermal-frame 2018-02-03_22-10-20_00200 --out results/visualizations/phase_12
python scripts/reproducibility_report.py
```

## Known limitations of this phase

- The 32 m starting configuration was run once, from scratch, without tuning; its gap to the final model is not
  attributed to a cause.
- AV2: 36 logs, Car only, KITTI-style levels with an occlusion proxy, fine-tune of 6 epochs, stereo gate failed.
- The ROS 2 node is only loopback-tested.
