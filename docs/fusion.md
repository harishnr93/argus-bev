# Reliability-guided cross-modal fusion

[README](../README.md) · [architecture](architecture.md) · details: [Phase 5](phases/phase_05_bev_fusion.md) (lifting, concat,
fixed weights) · [Phase 6](phases/phase_06_attention.md) (window attention) · [Phase 7](phases/phase_07_reliability.md)
(reliability, dropout) · [Phase 10](phases/phase_10_robustness_benchmark.md) (benchmark)

## Problem

Cameras and LiDAR fail differently: darkness, blur, stereo noise, missing points, wrong extrinsics. A fusion
operator should use a sensor where it is informative and fall back cleanly where it is not. It must do this per
BEV cell, on a 4 GB GPU.

## Operator (`argus_bev/fusion/reliability_fusion.py`)

Each modality m ∈ {LiDAR, RGB, depth (, thermal)} gives an embedding e_m ∈ ℝ^{E×H×W} (E = 32) and a validity
mask μ_m. μ_m is 1 where the modality has at least one observation in the cell and the sensor is present.

1. **Reliability weights.**
   - Per modality, a small conv net reads [e_m, q_m, μ_m], where q_m are hand-defined quality cues:
     - LiDAR: point density;
     - RGB: luminance and local contrast;
     - depth: stereo confidence, depth spread and roughness.
   - It outputs a logit ρ_m. A masked softmax gives
     $w_m(c) = \mu_m(c) e^{\rho_m(c)} / \sum_{m'} \mu_{m'}(c) e^{\rho_{m'}(c)}$.
   - A missing modality gets exactly 0, and a cell with no valid modality gets all zeros, without NaN.
2. **Local cross-attention.**
   - LiDAR cells are the queries; camera cells in the same 4 × 4 window are the keys and values.
   - Each key carries a learned modality embedding, and there is a relative-position bias B[Δ].
   - The reliability enters as a key bias: $s_{i,(m,j)} = q_i\cdot k_{m,j}/\sqrt d + B[\Delta(i,j)] + \log w_m(j)$.
3. **Gate and residual.**
   - $g_i = \sum \bar a_{i,(m,j)} w_m(j) \in [0, 1]$ is the expected camera share of what cell i attends to.
   - Update: $x_i \leftarrow x_i + g_i\, o_i$, then $x \leftarrow x + \mathrm{FFN}(\mathrm{LN}(x))$. The LiDAR residual is never scaled.
   - With no valid camera key, o = 0 and g = 0, which leaves exactly the LiDAR pathway (tested).
4. **Modality dropout during training.**
   - 20 % of samples lose RGB, depth or both cameras: presence 0 and data zeroed.
   - Separately, 60 % of samples get one graded corruption.

**Cost.** Attention is linear in the number of cells. At 128 × 128 cells, 2 heads and 2 key modalities, the scores
take 4 MB for 4 × 4 windows. Global attention would take 4 GB, the whole GPU. The final model's fusion stage costs
about 10 ms ([Phase 11 stage profile](phases/phase_11_evaluation_optimisation.md)).

## What the experiments show

| Question | Answer (single runs, 95 % paired-bootstrap CIs) | Source |
|---|---|---|
| Does fusion beat LiDAR-only on clean KITTI? | Final model 63.48 vs 57.66 3D AP mod. (same protocol). A better-trained LiDAR-only model (Phase 9) reaches 66.22 | [Phase 11](phases/phase_11_evaluation_optimisation.md) |
| Which camera stream carries the gain? | Stereo depth: +4.3 AP; RGB features: +0.6 | Phase 11 ablation |
| Does the operator or the training decide robustness? | **Modality-dropout training.** Reliability + dropout is above LiDAR-only in 35/36 camera / calibration conditions and never below it. Without dropout, a missing stream costs up to −8.6 AP vs LiDAR-only | [Phase 10](phases/phase_10_robustness_benchmark.md) |
| Do the reliability weights track sensor quality? | They track LiDAR density, but **not** camera quality or calibration errors. The weights are unchanged under a 5° + 0.5 m wrong extrinsic | Phase 7, Phase 10 |
| Does thermal help (STF)? | No measurable gain in any weather. The learned thermal weight is about 0.07 | [Phase 8](phases/phase_08_thermal_stf.md) |

## Using it at inference

```bash
argus-bev infer --frames 000008 --viz                    # all modalities of the model
argus-bev infer --frames 000008 --available lidar,depth  # platform without an RGB stream
argus-bev infer --frames 000008 --drop camera            # sensor dropout (same as benchmark camera_drop)
argus-bev degrade --frame 000008 --conditions clean rgb_dark:3 depth_noise:3 lidar_dropout:3 --gif
```

The demo figures show the per-cell weights w_m and the gate g next to the detections
(`results/visualizations/phase_12/`).
