[← Phase 3](./phase_03_features.md) · [README](../../README.md) · [Phase 5 →](./phase_05_bev_fusion.md)

# Phase 4: LiDAR-only 3D Car detector (PointPillars-inspired)

| | |
|:-:|:-:|
| <img src="../../results/visualizations/phase_04/detections.gif" width="420"><br><sub>LiDAR-only detections on val frames</sub> | <img src="../../results/visualizations/phase_04/training_curves.png" width="420"><br><sub>Training curves</sub> |

> This model is **inspired by** PointPillars (Lang et al., CVPR 2019): the same pillar encoding and
> scatter, a smaller backbone, and an anchor-free **center-based head** (CenterPoint-style) in place
> of the paper's SSD anchors. It is not a reproduction. The evaluation also differs (our KITTI-style
> AP, our drive-aware val split, reduced range), so **none of these numbers are comparable with the
> PointPillars paper or the KITTI leaderboard.**

## Architecture (`configs/detection/pillars_car.yaml`)

```
LiDAR points (N x 4)  camera-FOV points inside x in [0, 46.08), y in [-23.04, 23.04), z in [-3, 1) m
 -> pillarize            0.16 m pillars -> 288 x 288 grid; <= 100 points per pillar; <= 12,000 pillars   (CPU, data loader)
 -> PillarFeatureNet     9 features per point -> Linear(9, 32) -> BatchNorm over real points -> ReLU -> max over points
 -> scatter              (P, 32) -> pseudo-image (1, 32, 288, 288)
 -> BEVBackbone          3 blocks, stride 2/2/2, 64/128/128 ch, 3/5/5 convs; upsampled to stride 2 and concatenated (192 ch, 144 x 144)
 -> CenterHead           shared 3x3 conv (64) -> heatmap (1 class: Car) and regression (8) on 144 x 144 cells of 0.32 m
 -> decode + NMS         3x3 peaks, top 100, score > 0.1, class-aware rotated NMS (BEV IoU 0.1), <= 50 boxes
```

2,182,313 parameters. There are no custom CUDA ops: rotated IoU and NMS are vectorised PyTorch
and run on the GPU.

## Algorithms

**Pillarization** (`models/lidar/pillar_encoder.py::pillarize`). Points outside the range are
dropped, and each remaining point goes to pillar (⌊(x − x₀)/s⌋, ⌊(y − y₀)/s⌋).
- **Points-per-pillar cap:** in training a seeded random subset is kept; in evaluation, the first
  points in scan order. Measured on 30 frames: a cap of 32 drops 4.5% of points (25% on the worst
  frame), and 100 drops 0.9% (7% at most), so the cap is 100.
- **Pillar cap:** if there are more than 12,000 pillars, those with the most points are kept. Never
  reached: the maximum seen was 7,593 pillars in range and FOV.
- **Reporting:** every frame reports how much each cap dropped.

**Pillar features.** Each point (x, y, z, r) is extended with its offset to the pillar's point mean
(x_c, y_c, z_c) and to the pillar centre (x_p, y_p), giving 9 features. A linear layer, BatchNorm
computed only over real points (padded slots would otherwise skew its statistics) and ReLU follow,
then max-pooling over the pillar's points. The scatter is a single indexed write into the
B × C × n_y × n_x canvas.

**Targets** (on the 0.32 m head grid). For each Car with centre (x, y):
- the cell is (i_x, i_y) = (⌊f_x⌋, ⌊f_y⌋), with f = (x − x₀)/r;
- a Gaussian of radius ρ = max(2, ρ_CenterNet(l/r, w/r; overlap 0.1)) is max-blended into the
  heatmap;
- the regression targets are (f_x − i_x, f_y − i_y, z, ln l, ln w, ln h, sin yaw, cos yaw).

**Losses** (`losses/detection.py`, always computed in FP32):

$$
L = L_{hm} + 2 L_{reg}, \qquad
L_{hm} = -\frac{1}{N_{pos}} \sum \begin{cases} (1-p)^{2} \log p & y = 1 \cr (1-y)^{4} p^{2} \log(1-p) & y < 1 \end{cases}, \qquad
L_{reg} = \frac{1}{N_{obj}} \sum_{k \in \mathrm{objects}} \left\lVert \hat{r}_{k} - r_{k} \right\rVert_{1}
$$

Here p is the sigmoid of the heatmap logit, clamped to [1e-4, 1 − 1e-4]. The regression loss is
**masked**: only cells holding an object centre contribute.

**Decoding.**

$$
x = (i_{x} + \hat{d}_{x}) r + x_{0}, \qquad y = (i_{y} + \hat{d}_{y}) r + y_{0}, \qquad
(l, w, h) = \exp(\cdot), \qquad \mathrm{yaw} = \mathrm{atan2}(\hat{s}, \hat{c})
$$

**Rotated IoU** (`geometry/rotated_iou.py`). For each box pair, the candidate vertices are:
- corners of A inside B, and corners of B inside A;
- all 16 edge–edge intersections.

The valid ones are sorted by angle around their centroid, and the area comes from the shoelace
formula. 3D IoU multiplies the BEV intersection by the vertical overlap. It's checked against an
independent Sutherland–Hodgman reference on 3,600 random pairs (max error < 1e-9), and GPU results
match CPU.

**NMS.** Greedy and class-aware: per class, sort by score and suppress boxes with BEV IoU above the
threshold.

## Training (`argus_bev/training/train_detector.py`)

**Optimisation:** batch size 1, gradient accumulation 4 (effective batch 4), AdamW (lr 2e-3,
weight decay 0.01) with OneCycle (30% warm-up, cosine decay), gradient clipping at 10, 20 epochs,
FP32. Mixed precision is a config switch but stays off: Phases 1 and 3 measured FP16 as 3–4× slower
on this GPU, so the "numerically stable" condition is moot.

**Augmentation:** a random flip of y, a global rotation of ±45° and global scaling of 0.95–1.05,
applied to points and boxes together. It's reproducible per (seed, epoch, frame). There is no
ground-truth sampling (pasting extra cars into scenes).

**Camera-FOV points only.** KITTI labels exist only inside the camera image, so points outside it
would teach the detector that real, unlabelled cars are background. All frames use the smallest
KITTI image (370 × 1224), which drops at most 18 border columns on larger images.

**Each epoch:**
- **Validation** on a fixed subset of 1,000 val frames (loss plus AP), used for choosing the best
  checkpoint.
- **Checkpoints:** `latest.pt` every epoch, and `best.pt` when the 3D moderate AP improves. Each
  holds model, optimiser, scheduler, scaler and RNG states, epoch, step, history and config.
  `--resume` continues exactly; a test checks that the result is bit-identical on CPU.
- **Out-of-memory handling:** a step that runs out of memory is skipped and counted, and the run
  continues. None were skipped.

**Two data-pipeline bottlenecks** were found and fixed, both measured:
1. **Worker threads.** Data-loader workers inherited PyTorch's multi-threaded default and
   oversubscribed the CPU: 6.3 frames/s with 2 workers, against 32.5 when each worker runs
   single-threaded (now the default in `worker_init_fn`).
2. **Slow storage.** The repo sits on a Windows drive reached through WSL's 9p bridge, where cold
   reads managed 8 files/s (15 MB/s). That capped training at about 5 frames/s.
   `prepare_lidar_cache.py` stores the camera-FOV points (15.5% of each scan, 2.1 GB in total),
   calibration and labels on the native ext4 disk. This is exact: the FOV filter is deterministic
   and runs before augmentation, and a test checks that cached and uncached samples are identical.

## Evaluation protocol (`argus_bev/evaluation/kitti_eval.py`, our implementation)

- **Measure:** AP|R40 for Car, at IoU 0.7 and 0.5, in BEV (rotated IoU) and 3D.
- **Difficulty:** easy, moderate and hard by 2D box height (≥ 40 / 25 / 25 px), occlusion
  (≤ 0 / 1 / 2) and truncation (≤ 0.15 / 0.30 / 0.50). Cars outside a difficulty, and Vans, are
  *ignored*: matching one is neither a TP nor an FP.
- **Detection filters:** a detection's 2D height comes from projecting its 3D box with P2;
  detections below the minimum height are dropped. An unmatched detection lying more than 50%
  inside a DontCare region is ignored.
- **Matching:** greedy by score, each detection to the highest-IoU unmatched ground truth. This is
  VOC-style and can differ slightly from the devkit's per-threshold matching.
- **Range:** ground truth and detections are restricted to the detection range by box centre, so
  cars beyond 46 m count as neither TP nor FN.

## Results: full drive-aware val split (3,814 frames from 86 drives, none seen in training)

Final epoch (19), `results/detection/pillars_car_r46/eval_latest.json`:

| AP\|R40 (Car) | Easy | Moderate | Hard |
|---|---|---|---|
| **3D, IoU 0.7** | **67.67** | **55.62** | **50.80** |
| BEV, IoU 0.7 | 91.12 | 84.13 | 78.61 |
| 3D, IoU 0.5 | 94.36 | 90.83 | 85.65 |
| BEV, IoU 0.5 | 94.67 | 93.78 | 90.50 |
| Ground-truth cars counted | 2,363 | 6,082 | 8,081 |

- **Best checkpoint vs final epoch:** the best checkpoint (epoch 18, chosen on the 1,000-frame
  subset) scores 55.57 / 83.95 (3D / BEV moderate), within 0.2 points of the final epoch.
  Reporting the final epoch avoids any selection bias.
- **Training curve:** the AP rose steadily as the learning rate annealed, then levelled off over the
  last three epochs (52.7 / 53.1 / 53.0 on the subset) as the rate reached zero. Whether a longer
  schedule would help is untested.

**What limits 3D AP** (`error_analysis_latest.json`). On 600 val frames *not* used for model
selection, 1,276 detections were matched to ground truth (BEV IoU > 0.5):

| Quantity | Mean | Std |
|---|---|---|
| Centre error in BEV | 0.17 m | — |
| z error | −0.007 m | 0.10 m |
| Height error | −0.02 m | 0.13 m |
| Length error | −0.02 m | 0.35 m |
| Width error | −0.03 m | 0.09 m |

- **The vertical errors are unbiased**, so there's no convention error; they're imprecise.
- **IoU outcomes:** 92% of matched detections reach BEV IoU ≥ 0.7, but only 70.8% reach 3D IoU ≥
  0.7. With the ground-truth z and height substituted, 92% would.
- **So the whole gap between BEV and 3D AP comes from vertical (z / height) regression error.**
  Reducing it is the most direct way to raise 3D AP: higher z/h loss weights, longer training,
  ground-truth sampling.

## GPU and runtime measurements (GTX 1650 Ti, FP32, batch size 1)

| Quantity | Value |
|---|---|
| Training throughput | **17.6 frames/s** (69.6 min for 20 × 3,667 frames; whole run 90.1 min including about 1 min of validation per epoch) |
| Training peak GPU memory | **274 MB allocated / 716 MB reserved**; 0 out-of-memory skips |
| Inference, per frame (median of 49 val frames) | **33.1 ms**: CPU preprocessing 13.5 + GPU forward 13.4 + decode/NMS 6.5 |
| Inference peak GPU memory | 185 MB allocated |
| Full val evaluation (3,814 frames incl. AP) | 191 s |

**Range profile** (`results/benchmarks/phase_04_detector_profile.json`, worst of 20 frames,
synchronised, after warm-up):

| Range | Pillar grid | Training step | Training peak (reserved) | Inference | Inference peak |
|---|---|---|---|---|---|
| **Reduced 46 m (trained)** | 288 × 288 | 49.3 ms | 362 MB | 27.9 ms | 260 MB |
| Full KITTI 69 m | 496 × 432 | 96.7 ms | 782 MB | 34.2 ms | 272 MB |

**Larger range.** With memory profiled and the reduced model's detection quality measured,
`configs/detection/pillars_car_full.yaml` adds the standard KITTI range. It fits easily in 4 GB, and
a training step takes about 2× longer. **It hasn't been trained, and no metrics are claimed for it.**

## Visualizations (`results/visualizations/phase_04/`)

| File | Shows |
|---|---|
| `pillar_occupancy_000008.png` | Points per pillar (log scale) on the 288 × 288 grid, pillars at the cap, drop statistics, ground-truth boxes |
| `bev_features_000008.png` | Pseudo-image after the scatter (L2 norm), backbone output (L2 norm) and its two highest-variance channels |
| `heatmap_000008.png` | Target vs predicted Car centre heatmap on the 144 × 144 head grid |
| `detections_000008.png` | Ground truth (green) vs predictions (red, with scores) projected into the image and in BEV |
| `training_curves.png` | Per-step training losses, train/val loss per epoch, validation AP per epoch |
| `pr_curves_latest.png`, `pr_curves_best.png` | Interpolated precision vs recall: BEV and 3D, 3 difficulties, IoU 0.7 / 0.5 |
| `detections.gif` | 30 val frames: image with projected ground truth and predictions, alongside BEV |

## Commands

```bash
source scripts/activate_env.sh
python scripts/download_kitti.py --subset 7481 --components velodyne --workers 12   # ~23 min, 13.8 GB
python scripts/prepare_lidar_cache.py --dst ~/argus_data/kitti/object && ln -s ~/argus_data/kitti data/kitti_native   # ~25 min
python scripts/profile_detector.py                                                    # range profile
python -m argus_bev.training.train_detector --root data/kitti_native/object           # ~1.5 h, 20 epochs
python -m argus_bev.training.train_detector --root data/kitti_native/object --resume checkpoints/pillars_car_r46/latest.pt
python scripts/evaluate_detector.py --checkpoint checkpoints/pillars_car_r46/latest.pt --root data/kitti_native/object   # ~3.5 min
python scripts/visualize_detector.py --checkpoint checkpoints/pillars_car_r46/latest.pt
python -m argus_bev.training.train_detector --config configs/detection/pillars_car_full.yaml --root data/kitti_native/object   # larger range (untrained)
pytest -q                                                                             # 185 tests, ~3.5 min
```

## Output files

| File | Content |
|---|---|
| `checkpoints/pillars_car_r46/{latest,best}.pt` | Resumable checkpoints, 26 MB each (git-ignored) |
| `results/detection/pillars_car_r46/eval_{latest,best}.json` | Every AP (3D/BEV × difficulty × IoU) with per-recall-level precision, latency stages, peak memory |
| `results/detection/pillars_car_r46/history.json`, `train_log.jsonl`, `train_stdout.log`, `config.yaml` | Per-epoch metrics (train/val loss, AP, throughput, peak memory), per-step losses, the exact config |
| `results/detection/pillars_car_r46/error_analysis_latest.json` | z / h / l / w / centre error statistics and the IoU decomposition |
| `results/detection/pillars_car_r46/predictions_*.npz` | All val predictions (git-ignored) |
| `results/benchmarks/phase_04_detector_profile.json` | Reduced- vs full-range training/inference profile |

## Tests

| File | Covers |
|---|---|
| `tests/unit/test_rotated_iou.py` | Analytic cases (identical, disjoint, shifted, 45° octagon, touching); **matches a Sutherland–Hodgman reference** on random pairs; symmetry; rigid invariance; 3D IoU; empty inputs; GPU equals CPU |
| `tests/unit/test_pillars.py` | Pillar indexing and padding; point and pillar caps; seeded random subset; empty clouds; feature net ignores padding; **BEV scatter placement**; backbone output stride |
| `tests/unit/test_center_head.py` | **Target generation** (cell, sub-cell offset, log dims, sin/cos); Gaussian clipping; **decoding inverts the targets exactly**; **angle wrapping**; focal and masked regression losses (**finite** for extreme logits, no positives); **NMS** (suppression, score order, class awareness, rotated overlap thresholds) |
| `tests/unit/test_kitti_eval.py` | Perfect / empty / FP-first AP; ignored Van and difficulty filters; small-detection and DontCare handling; IoU threshold; R40 interpolation |
| `tests/unit/test_lidar_dataset.py` | FOV filtering; **FOV cache gives identical samples** and a stale cache is ignored; augmentation keeps points and boxes consistent; per-epoch reproducible augmentation; batching |
| `tests/integration/test_train_resume.py` | Two-epoch CPU training on a synthetic KITTI tree: finite losses, checkpoints and history written; **resuming from `latest.pt` is bit-identical to uninterrupted training** |

## Known limitations

- **Reduced range (≤ 46 m forward, ±23 m)** and the **Car class only.** Cars beyond range are
  excluded from both ground truth and predictions.
- **No ground-truth sampling, 20 epochs, small backbone.** PointPillars-style models are usually
  trained for 80–160 epochs with ground-truth sampling. This run's AP levelled off as its one-cycle
  schedule ended, and longer schedules are untested.
- **3D AP is limited by z/height precision** (see above). BEV AP is 28 points higher.
- **The evaluator is not the official devkit** (greedy matching, range restriction, our split), so
  the numbers aren't comparable with published results.
- **The FOV filter uses the smallest KITTI image size,** dropping up to 18 border columns on larger
  images. Predictions near the image edge in those frames therefore see slightly fewer points.
- **Model selection is on a val subset,** so the best checkpoint is mildly optimistic. The final
  epoch is reported, and differs by ≤ 0.2 points.
- **Storage:** training needs the native-disk FOV cache. Reading directly from the Windows drive
  caps throughput at about 5 frames/s.
