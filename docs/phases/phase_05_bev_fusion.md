[← Phase 4](./phase_04_lidar_detector.md) · [README](../../README.md) · [Phase 6 →](./phase_06_attention.md)

# Phase 5: LiDAR + RGB + stereo-depth fusion in one BEV grid

| | |
|:-:|:-:|
| <img src="../../results/visualizations/phase_05/lifting_sweep.gif" width="420"><br><sub>Stereo pixels lifted into BEV</sub> | <img src="../../results/visualizations/phase_05/fusion.gif" width="420"><br><sub>Fused BEV features and detections</sub> |

## What was built

| Component | Location | What it does |
|---|---|---|
| Common grid | [argus_bev/bev/grid.py](../../argus_bev/bev/grid.py) | Explicit physical extent and cell size; the single point→cell rule used by every modality; `assert_same_grid` |
| Image → BEV | [argus_bev/bev/image_to_bev.py](../../argus_bev/bev/image_to_bev.py) | Pixel sub-grid, stereo-depth back-projection, camera → LiDAR transform (with augmentation), stride-aware feature sampling, depth statistics, camera FOV and occlusion masks |
| Aggregation | [argus_bev/bev/feature_aggregation.py](../../argus_bev/bev/feature_aggregation.py) | Differentiable per-cell **mean / max** with observation counts and empty-cell masks |
| Concat fusion | [argus_bev/fusion/concat_fusion.py](../../argus_bev/fusion/concat_fusion.py) | Per-modality projection to a common embedding, presence masking, concatenation with the masks, two 3×3 convs |
| Fixed-weight fusion | [argus_bev/fusion/fixed_weight_fusion.py](../../argus_bev/fusion/fixed_weight_fusion.py) | Per-cell weighted average with fixed weights, renormalised over the modalities present in that cell |
| Fusion detector | [argus_bev/models/fusion_detector.py](../../argus_bev/models/fusion_detector.py) | LiDAR branch (Phase 4, initialised from its checkpoint) + RGB and depth branches + fusion + center head |
| Fusion data | [argus_bev/datasets/kitti_fusion.py](../../argus_bev/datasets/kitti_fusion.py) | Phase 3 cached camera inputs; augmentation-consistent camera → LiDAR transform; presence flags |

## Design

- **One grid:** every modality lives on the detector's head grid. It covers x ∈ [0, 46.08) m and
  y ∈ [−23.04, 23.04) m with r = 0.32 m cells (144 × 144). That is exactly where the LiDAR backbone
  output sits (the pillar grid at 0.16 m and backbone stride 2), so cells align by construction:
  pillar cell (i_y, i_x) lies inside fusion cell (⌊i_y/2⌋, ⌊i_x/2⌋), which is tested.
- **No dense 3D volume:** about 20k valid pixels per frame are lifted as individual points with
  their own stereo depth. There is no depth-bin frustum and no voxel grid.
- **Differentiability:** the geometry (stereo depth and calibration) is fixed and *not* learned.
  The feature path (1×1 projection → bilinear gather → scatter-mean) is differentiable, so the
  projections applied before lifting are trained end to end.
- **No double counting:** each modality is aggregated into its *own* channels as one mean per
  cell. About 20k stereo samples never mix with LiDAR points: a cell holding 1,000 stereo samples
  and 1 LiDAR point gets one stereo value and one LiDAR value (tested). Counts appear only as masks
  and as a log-count channel, never as weights.
- **Augmentation consistency:** LiDAR augmentation (flip, rotation, scaling) is a linear map M.
  The sample's camera → LiDAR transform becomes M₄ T, so lifted camera features land exactly where
  the augmented points and boxes are. No image is warped.

## Equations

**BEV grid:** the same for every modality. A point (x, y, z) falls in cell

$$
i_{x} = \left\lfloor \frac{x - x_{0}}{r} \right\rfloor, \qquad
i_{y} = \left\lfloor \frac{y - y_{0}}{r} \right\rfloor, \qquad
c = i_{y} W + i_{x}
$$

if x₀ ≤ x < x₁, y₀ ≤ y < y₁ and z₀ ≤ z < z₁ (half-open ranges).

**Pixel sub-grid:** step k = 2 on the 192 × 624 network image, at the centres of k × k blocks:

$$
u_{j} = k j + \frac{k - 1}{2}, \qquad v_{i} = k i + \frac{k - 1}{2}
$$

A sample is kept only if its stereo depth is valid (Phase 3: SGBM match, left-right consistency,
2–80 m).

**Back-projection and transform to LiDAR.** P′ is the resized P2 (Phase 3), P′ = [K | p₄], and M₄
holds the sample's augmentation map:

$$
\mathbf{X}_{rect} = K^{-1} \left( Z \begin{bmatrix} u \cr v \cr 1 \end{bmatrix} - p_{4} \right), \qquad
\mathbf{X}_{L} = M_{4} T_{L \leftarrow rect} \mathbf{X}_{rect}
$$

The computation runs in float32: the measured deviation from float64 is at most 7.6 × 10⁻⁶ m.

**Stride-aware feature sampling.** A stride-s feature map F (W_F = W/s) covers the image, so pixel
u lies at feature coordinate f = (u + ½)/s − ½. In `grid_sample`'s normalised coordinates
(`align_corners=False`) the stride cancels:

$$
x_{n} = \frac{2 (f + \frac{1}{2})}{W_{F}} - 1 = \frac{2 (u + \frac{1}{2})}{W} - 1
$$

Tested: the centres of the feature cells return their exact values, and midpoints return the
average of the two neighbours.

**Aggregation:** per cell c and modality m, over the lifted points k that fall in c:

$$
n_{c} = \left| \lbrace k : c(k) = c \rbrace \right|, \qquad
\bar{f}_{c} = \frac{1}{n_{c}} \sum_{k : c(k) = c} f_{k}, \qquad
\hat{f}_{c} = \max_{k : c(k) = c} f_{k}
$$

Empty cells (n_c = 0) hold exactly 0 and are masked.

**Depth branch geometry channels:** [log(1 + n_c), mean z, max z, mean stereo confidence], plus
the lifted depth-CNN features.

**Visibility masks:**
- **In view:** a cell is in view if its centre at z = −1 m projects inside the image with
  w > 0.1 m.
- **Occluded:** a cell in view is occluded if the stereo depth Z at its pixel is less than w − 1 m,
  meaning the camera sees a surface in front of it.
- **Observed:** a cell is observed by a modality if it holds at least one of that modality's
  samples.

**Common embedding and masks.** For each modality m ∈ {L, R, D}:

$$
e_{m} = \mu_{m} \odot \mathrm{ReLU}(\mathrm{BN}(W_{m} x_{m})) \in \mathbb{R}^{E \times H \times W}
$$

with E = 32 (64 profiled separately) and masks:
- **LiDAR:** μ_L = presence_L. The backbone output is dense, so only presence is applied.
- **RGB and depth:** μ_R = presence_R · [n_c > 0] and μ_D = presence_D · [n_c > 0].

**Concat-and-conv fusion:**

$$
y = \mathrm{Conv}_{3 \times 3} \left( \mathrm{Conv}_{3 \times 3} \left( \left[ e_{L}, e_{R}, e_{D}, \mu_{L}, \mu_{R}, \mu_{D} \right] \right) \right)
$$

**Fixed-weight fusion** (w_L = 0.5, w_R = 0.25, w_D = 0.25; not learned):

$$
y = \mathrm{Conv}_{3 \times 3} \left( \frac{\sum_{m} w_{m} \mu_{m} e_{m}}{\max \left( \sum_{m} w_{m} \mu_{m}, \epsilon \right)} \right)
$$

The weights are renormalised per cell over the modalities present, so a missing modality never
shrinks the features towards zero.

**Presence masks.** Each sample carries presence (lidar, rgb, depth). An absent modality
contributes a zero embedding and a zero mask, and its input values have no effect on the output
(tested for both fusion types, including with LiDAR absent).

## Data and cache (all 7,481 training frames)

| Item | Size | Location |
|---|---|---|
| `image_2` + `image_3`, both colour cameras | 12.2 GB (22 min download, 12 connections) | `~/argus_data/kitti/object/training/` (native ext4) |
| Camera feature cache (Phase 3 format: layer2/layer3, depth, confidence, reason codes, P2) | **1.26 MB per frame, 9.3 GB** (23 min to build; median per frame: stereo 107 ms, RGB 26 ms, read 31 ms, write 10 ms) | `data/kitti_native/cache/features/kitti_rgb_stereo_192x624/` |
| Arrays fusion actually reads | **1.08 MB per frame**: layer2 468 KB, depth 234 KB, confidence 234 KB, reason codes 117 KB | (same) |
| LiDAR camera-FOV points (Phase 4) | 0.28 MB per frame, 2.1 GB | `data/kitti_native/object/training/velodyne_fov/` |
| **Total for fusion training** | **≈ 11.2 GB** | native disk |

## Experiment protocol

Every variant uses the same setup:
- **Starting point:** the Phase 4 LiDAR checkpoint. The pillar net and backbone are loaded (141 tensors); the fusion layers and the head's first conv start fresh.
- **Training:** 6 epochs of AdamW with OneCycle (lr 1e-3), on the same 3,667 training frames with the same augmentation.
- **Evaluation:** the full drive-aware val split (3,814 frames) with the Phase 4 KITTI-style AP|R40 and the same reduced range.

The concat variants differ only in which modalities are present. The fixed-weight variant swaps the
fusion operator. "LiDAR-only (fusion)" is the fusion architecture with the camera branches
removed; it controls for the extra fine-tuning and the new head.

## Results (full val split, Car, AP|R40)

| Model | 3D easy | **3D mod.** | 3D hard | BEV easy | BEV mod. | BEV hard | 3D mod. @0.5 |
|---|---|---|---|---|---|---|---|
| Phase 4 LiDAR (20 epochs) | 67.67 | 55.62 | 50.80 | 91.12 | 84.13 | 78.61 | 90.83 |
| LiDAR-only (fusion, +6 ep.) | 67.63 | 55.44 | 50.64 | 90.95 | 83.94 | 78.56 | 90.94 |
| LiDAR + RGB (concat) | 69.96 | 56.08 | 51.06 | 91.42 | **84.69** | **79.09** | 91.08 |
| LiDAR + RGB + depth (concat) | 68.70 | 55.77 | 50.82 | 90.78 | 84.06 | 78.61 | **91.27** |
| LiDAR + RGB + depth (fixed weight) | **70.20** | **57.29** | **52.31** | 90.90 | 84.18 | 78.65 | 91.18 |

What the numbers do and don't show:

- **Pipeline sanity check.** LiDAR-only through the fusion pipeline reproduces the Phase 4 model
  (55.44 vs 55.62 3D moderate). The fusion architecture and fine-tuning alone don't change the
  results, so the camera variants can be compared against it.
- **Cameras help 3D AP slightly.** Every camera variant beats LiDAR-only on every 3D IoU-0.7
  metric:
  - +0.33 to +1.85 points 3D moderate;
  - +1.07 to +2.57 points 3D easy;
  - the fixed-weight fusion is best (+1.85 3D moderate, +1.67 3D hard).
- **The depth branch adds nothing measurable** in the concat baseline. LiDAR+RGB+depth (55.77)
  is slightly *below* LiDAR+RGB (56.08).
- **BEV AP barely moves** (83.9–84.7).
- **The gains aren't from better box placement.** The Phase 4 error analysis, repeated on 600 val
  frames never used for model selection (`results/detection/phase_05_error_analysis.json`), shows
  the same localisation quality for LiDAR-only, LiDAR+RGB and fixed-weight:

  | Variant | z std | Matched boxes with 3D IoU ≥ 0.7 |
  |---|---|---|
  | LiDAR-only | 0.103 m | 70.5 % |
  | LiDAR + RGB | 0.100 m | 69.6 % |
  | Fixed weight | 0.098 m | 70.8 % |

  The small AP differences therefore come from *which* cars are detected and how detections are
  *ranked*, not from more precise boxes.
- **Statistical caveat:** each number is **one training run**. Run-to-run variance wasn't
  measured, so differences under about a point (most concat-vs-concat gaps) aren't established.
  The fixed-weight gain (+1.85) is the largest effect, but it also needs repeat runs before it
  can be claimed. Nothing here shows that a fusion operator is better *in general*.

## GPU, latency and memory (GTX 1650 Ti, FP32, batch 1)

| Variant | Parameters | Train step* | Train peak (alloc. / reserved) | Training throughput | Inference per frame† (CPU prep + GPU forward + decode) | Inference peak |
|---|---|---|---|---|---|---|
| LiDAR-only (fusion) | 2.17 M | 49–51 ms | 288 / 686 MB | 15.5 fr/s | 33.6 ms (13.7 + 14.1 + 6.0) | 162 MB |
| LiDAR + RGB | 2.20 M | 61–63 ms | 310 / 712 MB | 11.8 fr/s | 55.0 ms (25.6 + 22.1 + 6.6) | 163 MB |
| LiDAR + RGB + depth, **E = 32** | 2.26 M | 68–88 ms | 340 / 766 MB | 10.2 fr/s | 61.9 ms (28.9 + 26.4 + 6.4) | 164 MB |
| LiDAR + RGB + depth, fixed weight | 2.22 M | 70–71 ms | 333 / 736 MB | 10.0 fr/s | 77.4 ms (30.6 + 34.4 + 8.1) | 163 MB |
| LiDAR + RGB + depth, **E = 64** (profiled only) | 2.39 M | 96–108 ms | 498 MB reserved (profile) | — | — | 266 MB reserved (profile) |

\* Worst of 20 val frames, forward + backward + AdamW, synchronised, after warm-up. The range covers
two profiling runs (`results/benchmarks/phase_05_fusion_profile.json`); single-frame inference
latency varied by up to 2× between those runs, while memory was identical.
† Median of 49 val frames from each evaluation (`results/detection/<run>/eval_latest.json`). CPU
preprocessing includes reading the cached camera features.

Other measurements:
- **The camera branch costs 7–15 ms** of GPU time per frame.
- **Lifting:** a median of 20,068 stereo samples per frame lands in 2,178 BEV cells (LiDAR: 2,229
  cells), in 3.0 ms on the CPU.
- **E = 64 vs E = 32** adds 9% to the training step in the first profiling run (88.1 → 95.9 ms)
  and 59% in the second (68.2 → 108.1 ms), plus 36 MB of memory. It wasn't trained.
- **Every variant uses under 800 MB** of the 3.2 GB budget.

**Augmentation alignment check** (20 augmented val frames): 58.3% of stereo-observed cells also
contain LiDAR points with the augmentation-consistent transform, against 29.5% for a control that
omits the augmentation matrix.

## Visualizations (`results/visualizations/phase_05/`)

| File | Shows |
|---|---|
| `lifting_000008.png` | Stereo samples on the image (colour = depth); **image colours lifted into BEV** with LiDAR and ground truth; camera FOV, occlusion and per-modality observation masks; per-cell LiDAR and stereo counts; histogram of observations per cell (dense vs sparse) |
| `bev_features_000008.png` | LiDAR, RGB and depth BEV embeddings (PCA false colour on observed cells); **aligned overlay** (R = LiDAR, G = RGB, B = depth); fused BEV (PCA and norm); predicted heatmap; ground truth vs predictions |
| `lifting_sweep.gif` | One frame: the depth limit grows from 2 to 46 m and stereo pixels (coloured by depth) stream from the image into their BEV positions over the LiDAR |
| `fusion.gif` | 24 val frames: image, lifted image colours + LiDAR, fused BEV features with ground truth and predictions |
| `variant_comparison.gif` | 16 val frames: ground truth vs predictions of LiDAR-only, LiDAR+RGB and LiDAR+RGB+depth side by side |
| `modality_comparison.png` | AP of all variants on the full val split |
| `results/detection/<run>/pr_curves_latest.png` | Per-run interpolated precision vs recall (BEV and 3D, 3 difficulties, IoU 0.7 / 0.5) |

## Commands

```bash
source scripts/activate_env.sh
# both colour cameras for all training frames, straight to the native disk (~12 GB, ~22 min)
python scripts/download_kitti.py --root ~/argus_data/kitti --subset 7481 --components image_2 image_3 --workers 12
# camera feature cache for every frame (~23 min, 9.3 GB)
python scripts/cache_features.py --root data/kitti_native/object --split all \
    --cache-dir data/kitti_native/cache/features/kitti_rgb_stereo_192x624
# the four experiments, each followed by a full-val evaluation (~3.5 h in total)
bash scripts/run_fusion_experiments.sh                        # or: ... lidar_rgb lidar_rgb_depth
python -m argus_bev.training.train_detector --config configs/fusion/lidar_rgb_depth.yaml --root data/kitti_native/object
python scripts/evaluate_detector.py --checkpoint checkpoints/fusion_lidar_rgb_depth/latest.pt --root data/kitti_native/object
python scripts/profile_fusion.py                              # latency, VRAM (E = 32 / 64), lifting, cache, alignment
python scripts/visualize_fusion.py                            # all figures and GIFs
pytest -q                                                     # 198 tests, ~4.5 min
```

## Tests

| File | Covers |
|---|---|
| `tests/unit/test_bev_fusion.py` | **A known 3D point maps to the expected cell** (bounds included and excluded); **cross-modal grid consistency** (pillar → fusion cell; a LiDAR point and its re-lifted pixel share a cell); pixel sub-grid; **stride-aware feature sampling**; **invalid depth** (zero, NaN, masked) never lifted, and an all-invalid frame gives empty, finite BEV maps; mean/max aggregation, gradients and **empty cells stay zero and masked**; dense stereo cannot outweigh LiDAR in a cell; camera FOV and occlusion masks; both fusion modules: **output shapes**, **absent modality has no effect**, no-modality input stays finite, weight validation |
| `tests/unit/test_fusion_detector.py` | All four variants: **output shapes**, **finite outputs and gradients**; RGB presence 0 makes its features irrelevant; all-invalid stereo gives zero camera masks and finite outputs; LiDAR absent gives finite outputs |

## Known limitations

- **Single runs, 6 fine-tuning epochs.** Run-to-run variance isn't measured, so the small
  differences above aren't established.
- **Image features are coarse:** ResNet-18 layer2 at stride 8 on a 192 × 624 image is about 1°
  per feature column, around 0.35 m at 20 m. The RGB encoder is frozen and ImageNet-trained.
- **Camera features exist only where stereo depth is valid** (about 70% of pixels, 2–80 m). Cars
  without stereo depth (textureless, occluded, far away) get no camera feature.
- **Geometry is fixed:** depth isn't refined and lifting isn't learned. Depth errors (median
  1.4%, growing with distance; Phase 3) move features to the wrong cells.
- **Simple fusion:** concatenation and convolution, or fixed weights. Phase 6 adds local
  cross-modal attention; reliability weighting comes later.
- **Reduced range, Car only, our evaluator,** as in Phase 4.
