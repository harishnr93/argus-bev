[← Phase 5](./phase_05_bev_fusion.md) · [README](../../README.md) · [Phase 7 →](./phase_07_reliability.md)

# Phase 6: Geometry-aware local cross-modal attention fusion

| | |
|:-:|:-:|
| <img src="../../results/visualizations/phase_06/attention_evolution.gif" width="420"><br><sub>Attention over training epochs</sub> | <img src="../../results/visualizations/phase_06/attention_maps_000008.png" width="420"><br><sub>RGB vs depth attention per LiDAR query</sub> |

Phase 6 replaces concatenation with a small transformer block. **LiDAR BEV cells are the queries;
RGB and stereo-depth BEV cells are the keys and values.** Attention is restricted to local 4 × 4
BEV windows, and a residual LiDAR path carries the queries through unchanged wherever no camera
cell is valid. It is compared against concatenation and fixed-weight fusion under the same
controlled setup.

## What was built

| Component | Location | What it does |
|---|---|---|
| Window attention | [argus_bev/fusion/attention_fusion.py](../../argus_bev/fusion/attention_fusion.py) `CrossModalWindowAttention` | Multi-head attention of each w × w query window over the same window's cells in every key modality; relative-position bias; modality embeddings; key masks; fully masked windows output exact zeros |
| Transformer block | same file, `AttentionBlock` | Pre-LayerNorm → cross-attention → residual → LayerNorm → FFN (E → 2E → E, GELU) → residual |
| Fusion module | same file, `AttentionFusion` | Per-modality 1×1 projection to E = 32 (same as Phase 5), L configurable blocks, output 3 × 3 convs E → 64 → 64 (same head input width as concat / fixed weight); optional attention-map extraction (`store_attention`) |
| Window ops | [argus_bev/ops/windows.py](../../argus_bev/ops/windows.py) | Pad to a multiple of w, partition into non-overlapping windows, reverse |
| Detector wiring | [argus_bev/models/fusion_detector.py](../../argus_bev/models/fusion_detector.py) | `fusion.type: attention`, with `fusion.attention.{heads, layers, window, ffn_ratio, relative_position, modality_embedding}` |
| Controlled configs | [configs/attention/](../../configs/attention/) | `base.yaml` (128 × 128 BEV) + `concat.yaml`, `fixed_weight.yaml`, `attention.yaml`, which differ only in `fusion.type` |
| Profiling | [scripts/profile_attention.py](../../scripts/profile_attention.py) | Variants and an attention sweep: fusion-module timing, full train step and inference, peak VRAM, analytic attention cost |
| Visualizations | [scripts/visualize_attention.py](../../scripts/visualize_attention.py) | Attention heatmaps, query attention maps, features before and after, detection comparison, evolution GIF, accuracy vs latency, attention statistics |

## Architecture

```
 LiDAR pillars ─ pillar net ─ BEV backbone ─ x_L (192 ch) ─ 1×1 proj ─ e_L (32) ──────────────┐ queries
 RGB layer2 ─── 1×1 proj ─ lift (stereo depth) ─ scatter-mean ─ x_R ─ 1×1 proj ─ e_R (32) ─┐   │
 depth CNN ──── 1×1 proj ─ lift (stereo depth) ─ scatter-mean ─ x_D ─ 1×1 proj ─ e_D (32) ─┤   │
                                                       masks μ_R, μ_D (valid cells) ───────┤   │
                                                                                           ▼   ▼
  ┌──────────────────────── AttentionBlock × L (default L = 1) ────────────────────────────────────┐
  │ q = LN_q(x)              k, v = LN_kv(e_m) + m_m    (m ∈ {RGB, depth}, modality embedding)    │
  │ partition into 4×4 windows → 16 queries attend to 2 × 16 keys of the SAME window              │
  │ scores + relative-position bias B[Δy, Δx];  invalid keys → −∞;  no valid key → output 0       │
  │ x ← x + W_O·Attn          (residual LiDAR pathway)                                            │
  │ x ← x + FFN(LN(x))        (32 → 64 → 32, GELU)                                                │
  └───────────────────────────────────────────────────────────────────────────────────────────────┘
                                         ▼
               Conv3×3-BN-ReLU (32 → 64) → Conv3×3-BN-ReLU (64 → 64)
                                         ▼
                      Center head (unchanged) → heatmap + 8 box channels
```

The BEV is 128 × 128 cells at r = 0.32 m (x ∈ [0, 40.96) m, y ∈ [−20.48, 20.48) m), so there are
32 × 32 = 1,024 windows of 16 cells.

## Equations

**Tokens.** Each BEV cell is a token. Window n contains the cells i = (i_y, i_x) with
⌊i_y / w⌋ = n_y and ⌊i_x / w⌋ = n_x. The maps are zero-padded to a multiple of w, and padded key
cells are invalid. For layer input x (the LiDAR embedding in the first layer) and camera
embeddings e_m with validity masks μ_m:

$$
q_{i} = \mathrm{LN}_{q}(x_{i}) W_{Q}, \qquad
k_{m,j} = \left( \mathrm{LN}_{kv}(e_{m,j}) + \mathbf{m}_{m} \right) W_{K}, \qquad
v_{m,j} = \left( \mathrm{LN}_{kv}(e_{m,j}) + \mathbf{m}_{m} \right) W_{V}
$$

Here **m**_m ∈ ℝ^E is a learned modality embedding, and W_Q, W_K, W_V are shared across modalities.

**Scores with relative position.** For head h (d = E / h_total channels per head) and a query i
and key j in the same window, the in-window offset Δ(i, j) = (i_y − j_y, i_x − j_x) indexes a
learned (2w − 1)² table:

$$
s^{h}_{i,(m,j)} = \frac{q^{h}_{i} \cdot k^{h}_{m,j}}{\sqrt{d}} + B^{h}\left[ \Delta(i, j) \right]
$$

The same geometric bias applies to every key modality, because all modalities share one BEV grid.

**Masked softmax over both modalities of the window** (M = 2 modalities, T = w² cells each):

$$
a^{h}_{i,(m,j)} = \frac{\mu_{m,j} \exp \left( s^{h}_{i,(m,j)} \right)}{\sum_{m'} \sum_{j'} \mu_{m',j'} \exp \left( s^{h}_{i,(m',j')} \right)}
$$

**Output with fallback.** Let χ_n = 1 if window n has at least one valid camera key, otherwise 0:

$$
o_{i} = \chi_{n(i)} W_{O} \left[ \sum_{m,j} a^{h}_{i,(m,j)} v^{h}_{m,j} \right]_{h=1..h_{total}}
$$

For a fully masked window the implementation unmasks its scores before the softmax and then
multiplies by χ = 0. The softmax never sees a row of −∞, so there is no NaN, and the output is
**exactly zero** (tested).

**Residual block:**

$$
x \leftarrow x + o, \qquad x \leftarrow x + W_{2} \mathrm{GELU} \left( W_{1} \mathrm{LN}(x) \right)
$$

With no valid camera key anywhere, the fusion therefore reduces to the LiDAR pathway
x + FFN(LN(x)), followed by the output convolutions (tested exactly against this formula).

## Computational complexity

For N = H·W cells, window w (T = w² tokens), M key modalities, h heads, E channels, per layer:

| | Score entries | Matmul FLOPs (QKᵀ + AV) | Score memory, fp32, 128 × 128, h = 2, M = 2 |
|---|---|---|---|
| **Local windows (this phase)** | N · M · T · h | 4 · N · M · T · E | **4 MB** (w = 4), 16 MB (w = 8) |
| Global attention (never run) | N² · M · h | 4 · N² · M · E | **4,096 MB**: more than the whole 4 GB GPU for one layer's scores |

The cost is linear in N, and global attention is N / T times more expensive: 1,024× for w = 4
and 256× for w = 8. Projections and the FFN are O(N · E²), the same as a 1 × 1 convolution.

## Controlled comparison protocol

All three variants share the same setup:
- **Data:** the same 3,667 training frames and 3,814 val frames (drive-aware split, no shared drive), with the same augmentation and seed.
- **Initialisation:** the same Phase 4 LiDAR checkpoint; 141 tensors are loaded, and the fusion layers and the head's first conv start fresh.
- **Training:** the same schedule (6 epochs of AdamW with OneCycle, lr 1e-3, accumulation 4, batch 1).
- **Model:** the same embedding width (E = 32), the same 64-channel head input and the same head.
- **Range:** the same 128 × 128 BEV range, which is smaller than Phase 5's 144 × 144, so the numbers are **not comparable to the Phase 5 table**.

Fusion-module parameter budgets are comparable: concat 102,528, fixed weight 63,936 and attention
72,706. Of the full detector's 2.23–2.26 M parameters, all but these are shared.

## Results (full val split, 3,814 frames, Car, AP|R40, reduced 40.96 m range)

| Fusion | 3D easy | **3D mod.** | 3D hard | BEV easy | BEV mod. | BEV hard | 3D mod. @0.5 |
|---|---|---|---|---|---|---|---|
| Concatenation | 68.36 | 60.02 | 53.55 | 90.60 | 85.10 | 79.54 | 91.47 |
| Fixed weight | 69.96 | 58.65 | 53.43 | **91.18** | **87.22** | **79.81** | 93.21 |
| **Local cross-attention** | **70.70** | **60.69** | **54.02** | 91.11 | 86.78 | 79.62 | **93.31** |

What the numbers do and don't show:
- **Attention is best on all 3D IoU-0.7 metrics**, but the margins are small:
  - +0.67 3D moderate over concatenation and +2.04 over fixed weight;
  - +2.34 / +0.74 3D easy;
  - +0.47 / +0.59 3D hard.
- **Fixed weight is best on BEV AP** (+2.1 BEV moderate over concat). Attention is between the
  two, and its BEV numbers are within 0.45 of fixed weight's.
- **Each number is one training run.** Run-to-run variance wasn't measured. In Phase 5 the
  per-variant differences were of the same size (about 0.3–1.9 points), so **none of these gaps
  is established**. The honest summary: on this setup local cross-attention is *at least as good
  as* the two baselines, at a small latency cost. It is not shown to be better.
- **The ranking shifted with more val data.** On the 1,000-frame training-time subset, the final
  epochs scored 57.71 / 59.54 / 59.66 (concat / fixed / attention). On the full split concat
  overtakes fixed weight, which shows how noisy differences under 2 points are.

**What the attention does** (100 val frames, `results/detection/p6_attention/attention_statistics.json`):

| Quantity | Value |
|---|---|
| Head-grid cells whose window has a valid camera key | 29.9% |
| LiDAR-occupied cells with camera keys (the rest use the LiDAR fallback) | 84.5% |
| Attention mass on RGB keys, LiDAR-occupied cells (rest: depth keys) | 56.1% |
| Mean attention entropy (max log 32 = 3.47 nats) | 2.64 nats |
| Mean ‖after − before‖ on covered / fallback LiDAR cells | 1.65 / 1.11 |

The trained block uses both camera modalities, slightly preferring RGB. It is moderately selective
(entropy is well below uniform). It changes covered cells about 50% more than fallback cells, where
only the FFN acts.

## GPU, latency and memory (GTX 1650 Ti, FP32, batch 1)

Variants (`results/benchmarks/phase_06_attention_profile.json`). Worst-case val frame 000005,
7,366 pillars:

| Fusion | Fusion params | Fusion fwd (median of 100) | Fusion fwd + bwd | Train step (min of 40) | Train peak alloc. / reserved | Training throughput | Inference per frame† | Inference peak |
|---|---|---|---|---|---|---|---|---|
| Concatenation | 102,528 | 1.63 ms | 6.39 ms | 50.9 ms | 274 / 318 MB | 12.3–13.7 fr/s | 50.9 ms (23.4 + 22.0 + 5.5) | 158 MB |
| Fixed weight | 63,936 | 1.71 ms | 5.45 ms | 49.4 ms | 269 / 296 MB | 11.4–13.1 fr/s | 53.6 ms (26.4 + 21.8 + 5.5) | 158 MB |
| **Attention** | 72,706 | **4.97 ms** | **13.64 ms** | 58.3 ms | 315 / 338 MB | 11.1–11.5 fr/s | 55.0 ms (23.7 + 25.7 + 5.7) | 159 MB |

† Median of 49 val frames from each evaluation: CPU prep + GPU forward + decode/NMS.

**Attention costs about +3.3 ms of fusion forward time and +7 ms per training step**, with
+41 MB of allocated training memory. A training run took 45 min, against 40–43 min for the
baselines.

**Larger configurations** were profiled because memory allows them (all fit easily); only the
default config was trained:

| Heads | Layers | Window | E | Fusion params | Fusion fwd | Fusion fwd + bwd | Train step (min) | Train peak alloc. / reserved | Score entries per layer | Global / local |
|---|---|---|---|---|---|---|---|---|---|---|
| **2** | **1** | **4** | **32** | 72,706 | 5.03 ms | 13.67 ms | 58.7 ms | 315 / 336 MB | 1.05 M | 1,024× |
| 4 | 1 | 4 | 32 | 72,804 | 5.62 ms | 15.69 ms | 61.5 ms | 323 / 336 MB | 2.10 M | 1,024× |
| 2 | 2 | 4 | 32 | 81,476 | 8.54 ms | 22.93 ms | 67.7 ms | 355 / 378 MB | 1.05 M | 1,024× |
| 2 | 1 | 8 | 32 | 73,058 | 7.02 ms | 15.16 ms | 60.3 ms | 338 / 364 MB | 4.19 M | 256× |
| 2 | 1 | 2 | 32 | 72,626 | 4.64 ms | 13.87 ms | 60.5 ms | 309 / 336 MB | 0.26 M | 4,096× |
| 2 | 1 | 4 | 64 | 128,674 | 6.95 ms | 19.90 ms | 67.4 ms | 383 / 400 MB | 1.05 M | 1,024× |
| 4 | 2 | 8 | 64 | 164,104 | 17.09 ms | 43.61 ms | 91.7 ms | 568 / 622 MB | 8.39 M | 256× |

- **Latency grows with layers and embedding width.** Heads and window size matter less. The
  largest config (4 heads, 2 layers, 8 × 8, E = 64) raises the fusion cost 3.4×, yet still
  uses only 622 MB.
- **Measurement noise:** full-model latency on this WSL2 GPU varies by up to about 25% between
  identical runs; the default config gave 25.5 and 31.4 ms minimum inference in two rows. The
  fusion-module medians (CUDA events, 100 iterations) are the reliable comparison.

## Visualizations (`results/visualizations/phase_06/`)

| File | Shows |
|---|---|
| `attention_maps_000008.png` | Lifted image colours; per-query **attention mass on RGB vs depth keys** (cross-modal heatmap); attention entropy; windows with valid camera keys vs **LiDAR-only fallback** cells |
| `query_attention_000008.png` | Four LiDAR queries at ground-truth car centres: their 4 × 4 attention weights over the window's RGB keys (top) and depth keys (bottom), with LiDAR points and the GT box |
| `features_before_after_000008.png` | LiDAR query embedding **before** and **after** attention + FFN (PCA), the per-cell update norm, and the fused 64-channel output |
| `detection_comparison_{000008,000113,000531}.png` | Concat vs fixed weight vs attention: predictions and GT on the image and in BEV |
| `attention_evolution.gif` | The same frame and queries after each of the 6 training epochs: RGB-vs-depth attention, predicted heatmap and query windows |
| `accuracy_vs_latency.png` | 3D and BEV moderate AP vs measured inference latency for the three variants |
| `results/detection/p6_*/pr_curves_latest.png` | Per-run precision–recall curves |

## Commands

```bash
source scripts/activate_env.sh
# the three controlled experiments, each followed by a full-val evaluation (~2.5 h in total)
CONFIG_DIR=configs/attention PREFIX=p6_ bash scripts/run_fusion_experiments.sh concat fixed_weight attention
# or one at a time:
python -m argus_bev.training.train_detector --config configs/attention/attention.yaml --root data/kitti_native/object
python scripts/evaluate_detector.py --checkpoint checkpoints/p6_attention/latest.pt --root data/kitti_native/object
# other configurations, via overrides:
python -m argus_bev.training.train_detector --config configs/attention/attention.yaml --root data/kitti_native/object \
    --set fusion.attention.heads=4 fusion.attention.layers=2 fusion.attention.window=8 experiment.name=p6_attention_h4l2w8 \
    --out-dir checkpoints/p6_attention_h4l2w8
python scripts/profile_attention.py          # variants + attention sweep: latency, VRAM, analytic cost (~3 min)
python scripts/visualize_attention.py        # all Phase 6 figures, GIF and attention statistics (~1 min)
pytest -q                                     # 212 tests, ~3.5 min
```

## Tests

| File | Covers |
|---|---|
| `tests/unit/test_attention_fusion.py` | Relative-position index; **output shapes** and attention weights summing to 1; equality with a naive single-window implementation; **invalid keys get zero weight and don't affect the output**; **fully masked windows (one window, and all windows) give exact zeros, zero attention weights and no NaN**; locality (windows don't interact); padding for non-divisible maps; layers and attention-map extraction; **no valid camera → output equals the LiDAR residual pathway**; **non-zero, finite gradients for Q/K projections, the relative-position table, the modality embeddings and the RGB and LiDAR inputs**; finite outputs for inputs scaled by 10⁴; **deterministic inference**; **memory**: fwd + bwd at 128 × 128 under 150 MB (CUDA) |
| `tests/unit/test_fusion_detector.py` | All fusion variants, including `attention/attention`: shapes, finite outputs and gradients; attention detector without any camera input falls back to LiDAR and stays finite |

Result: **212/212 pass on CUDA; 208 pass + 4 skipped (CUDA-only) with the GPU hidden.**

## Known limitations

- **Single runs.** Run-to-run variance isn't measured, and the 0.5–2-point differences between
  fusion types aren't established.
- **Only the default config was trained.** The sweep measures cost, not accuracy.
- **Windows are non-overlapping and not shifted.** A car straddling a window border sees only the
  camera evidence of its own window (1.28 m windows; cars are about 4 m). Shifted windows or more
  layers would add cross-window context.
- **Keys exist only where stereo depth is valid.** About 15% of LiDAR-occupied cells get no
  camera key and use the fallback. Lifting errors (wrong depth) put camera evidence in the wrong
  window, and attention can't fix that.
- **No reliability or uncertainty modelling yet.** Attention weights are learned similarity, not
  calibrated sensor confidence.
- **Reduced range (40.96 m), Car only, our evaluator.**
