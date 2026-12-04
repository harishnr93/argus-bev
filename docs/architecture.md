# Architecture

[README](../README.md) · [geometry](geometry.md) · [fusion](fusion.md) · [uncertainty](uncertainty.md) ·
[experiments](experiments.md) · [reproducibility](reproducibility.md) · [limitations](limitations.md)

ARGUS-BEV is a single-stage, centre-based 3D detector in Bird's-Eye View (BEV). Every sensor is moved
into **one metric BEV grid in the LiDAR frame** and fused there, cell by cell. A small network estimates
how much to trust each sensor in each cell.

<p align="center"><img src="assets/architecture.svg" width="100%" alt="ARGUS-BEV architecture"></p>

## Data flow (final model `p11_rd_nll_nb`)

| Stage | Module | Output | Notes |
|---|---|---|---|
| LiDAR | `argus_bev/models/lidar/pillar_encoder.py` | pillar features → BEV | 0.16 m pillars, ≤ 100 points, ≤ 12,000 pillars, FOV-cropped points |
| LiDAR backbone | `argus_bev/models/lidar/bev_backbone.py` | 192-ch BEV at 0.32 m | 3 stages (3/5/5 blocks, stride 2), FPN-style upsampling |
| RGB | frozen ResNet-18 `layer2` (stride 8), `models/encoders/rgb.py` | 128-ch image features | `online_rgb: true` computes them on the GPU; `argus_bev/features/` caches them |
| Stereo depth | OpenCV SGBM + left-right check (`argus_bev/depth/stereo.py`) | metric depth + confidence | cached per frame (Phase 3), 192 × 624 network image |
| Depth encoder | `models/encoders/depth.py`, channels 16/32/32 | depth features | trained end to end |
| Lifting | `argus_bev/bev/image_to_bev.py` | per-pixel 3D points | valid stereo pixels on a 2-px sub-grid, back-projected with their own depth |
| Aggregation | `argus_bev/bev/feature_aggregation.py` | per-modality BEV maps | scatter-mean per cell, **separate channels per modality** |
| Fusion | `argus_bev/fusion/reliability_fusion.py` | fused 32-ch BEV | reliability net + local 4 × 4 window cross-attention + gate + LiDAR residual |
| Head | `argus_bev/models/heads/center_head.py` | heatmap + box (+ log σ) | CenterPoint-style, 3 × 3 regression neighbourhood, Gaussian NLL on x, y, z |
| Decode | `argus_bev/evaluation/decode.py` | boxes, scores, σ | top-k, rotated-IoU NMS 0.1, ≤ 50 boxes |

Thermal (Seeing Through Fog only): a thermal CNN gives features that are **lifted with the LiDAR depth**,
because there is no thermal stereo. They enter the same reliability fusion as a third key modality ([Phase 8](phases/phase_08_thermal_stf.md)).

## Design rules

- **One grid, one frame.** All sensors share the LiDAR-frame BEV grid, so the cells line up by construction.
  The pillar grid at 0.16 m and backbone stride 2 equal the 0.32 m fusion grid.
- **Linear-cost attention only.** Attention stays inside 4 × 4 BEV windows. Global attention over 128 × 128 cells
  would need 4 GB for the scores of a single layer.
- **Missing sensors are masked, never filled in.** A missing modality has presence 0 and contributes exactly 0.
  The model then reduces to the LiDAR pathway, and this is tested.
- **Frozen 2D encoders, fixed geometry.** Stereo depth and calibration are inputs, not learned. The feature path
  is differentiable.
- **No custom CUDA ops.** Everything is pure PyTorch, and runs on CPU as well as GPU (`argus-bev check`).

## Inference package (Phase 12)

```
argus_bev/inference/engine.py      InferenceEngine: checkpoint -> model; run(frame), run_frame(MemoryFrame)
argus_bev/inference/features_online.py   camera features for frames missing from the cache (computed on demand)
argus_bev/inference/export.py      KITTI result lines + JSON (boxes, scores, sigma, reliability summary)
argus_bev/inference/sequence.py    temporal ordering of KITTI object frames via the devkit mapping files
argus_bev/inference/compat.py      software / device / checkpoint / data checks; CPU-vs-GPU agreement
argus_bev/visualization/demo.py    camera, LiDAR, BEV, depth, thermal, reliability and gate panels; GIFs
argus_bev/cli.py                   `argus-bev {check,infer,sequence,degrade,demo}`
argus_bev/ros2/                    optional ROS 2 node (PointCloud2 + stereo images -> MarkerArray + JSON)
```

**Available-modality selection.** `--available lidar,depth` describes a platform's sensors. The engine
uses the intersection with the model's modalities. A missing modality is removed exactly as in sensor-dropout
training: presence 0 and its data zeroed. A test checks that this gives the same result as the
`camera_drop` benchmark condition. LiDAR is required, and a model without it exits with code 2.

**Sensor-dropout and degradation inference.** `--drop rgb|depth|camera|lidar|thermal`, or any
[benchmark condition](phases/phase_10_robustness_benchmark.md), e.g. `--condition rgb_dark:3`, uses the same
code path as the robustness benchmark.

## Parameters and cost (GTX 1650 Ti, FP32, batch 1)

| Model | Trainable | Frozen | Latency | Peak allocated |
|---|---|---|---|---|
| Final (`p11_rd_nll_nb`, 40.96 m, 128 × 128) | 2.28 M | 0.68 M (ResNet-18 up to `layer2`) | 39.5 ms | 156 MB |
| LiDAR-only (`p10_lidar_only`) | 2.17 M | – | 18.5 ms | 150 MB |

The numbers come from [Phase 11](phases/phase_11_evaluation_optimisation.md), measured on an idle GPU. The
Phase 12 32 m starting configuration is profiled in [phase_12](phases/phase_12_reproducible_demo.md).
