[← Phase 6](./phase_06_attention.md) · [README](../../README.md)

# Phase 7: Reliability-guided fusion under controlled sensor degradation

| | |
|:-:|:-:|
| <img src="../../results/visualizations/phase_07/sensor_dropout.gif" width="420"><br><sub>Model D with missing RGB / depth / cameras and LiDAR dropout: detections and per-cell weights</sub> | <img src="../../results/visualizations/phase_07/robustness_vs_severity.png" width="420"><br><sub>3D AP vs corruption severity and missing modalities</sub> |

A small **reliability network** estimates, for every BEV cell and every sensor, how much that
sensor should be trusted from observation-quality cues. Its weights guide the Phase 6 window
cross-attention: camera keys are biased by their reliability, and the camera update is gated, while
the LiDAR residual path is always kept. Training uses **controlled, reproducible degradations** of
every sensor and, in one variant, **complete modality dropout**.

> **Result in brief** (details and confidence intervals below):
> - **Modality-dropout training (D) is the one clearly measured robustness gain.** With a camera stream
>   missing, D keeps 58.4–60.5 % 3D AP. The same architecture without dropout (C) falls to 45.8–55.4 %,
>   and plain attention (B) to 47.4–55.1 %. D vs B: depth missing **+11.1 [+6.8, +14.3]**, both cameras
>   missing **+5.5 [+2.4, +7.9]**.
> - **The learned reliability weights did not become camera-quality estimates.** RGB and depth weights
>   change by less than 0.02 under darkness, blur and disparity noise, and the depth weight is *higher*
>   where the measured stereo error is higher. The weights do respond to LiDAR density: at 90 % LiDAR
>   dropout, the LiDAR weight drops and the camera gate opens.
> - **Without dropout, reliability gating made missing cameras worse** than fixed fusion: no RGB −7.9,
>   no depth −8.6 (both significant).
> - **Camera corruptions barely move AP for any model** (all within about 2.5 points). LiDAR dropout
>   dominates: at 90 % every model falls to 31–33 %.
> - **Clean accuracy** is the same within single-run noise (60.3–61.8 % on the full val split).

## What was built

| Component | Location | What it does |
|---|---|---|
| Degradations | [argus_bev/robustness/corruptions.py](../../argus_bev/robustness/corruptions.py) | RGB darkness and blur, disparity noise, invalid depth blocks, LiDAR point dropout, complete modality dropout; fixed severity tables; seeded per-sample plans |
| Robust dataset | [argus_bev/datasets/kitti_robust.py](../../argus_bev/datasets/kitti_robust.py) | Loads the real image (same resize as the Phase 3 cache), degrades image / cached stereo / LiDAR (hook before pillarization), sets presence flags; evaluation applies one plan to every frame |
| Online RGB features | [argus_bev/models/fusion_detector.py](../../argus_bev/models/fusion_detector.py) `rgb_features` | Frozen ResNet-18 layer2 recomputed from the (degraded) image; matches the cache to 2 × 10⁻⁴ relative error; kept out of the checkpoints |
| Quality cues | same file, `image_cue_maps`, `camera_cues`, `lidar_cues` | Per-cell LiDAR density, RGB luminance / contrast, stereo confidence, depth spread and roughness |
| Reliability fusion | [argus_bev/fusion/reliability_fusion.py](../../argus_bev/fusion/reliability_fusion.py) | `masked_softmax`, `ReliabilityNet`, `ReliabilityAttentionFusion` (key bias, gate, LiDAR residual, entropy regulariser) |
| Attention hooks | [argus_bev/fusion/attention_fusion.py](../../argus_bev/fusion/attention_fusion.py) | Optional per-key log-weight bias and reliability gate in the Phase 6 window attention (Phase 6 behaviour unchanged by default) |
| Configs | [configs/reliability/](../../configs/reliability/) | `base.yaml` + `fixed`, `attention`, `reliability`, `reliability_dropout`, `reliability_entropy` |
| Evaluation | [scripts/evaluate_robustness.py](../../scripts/evaluate_robustness.py) | 19 conditions × all models on identical inputs; weight statistics; independent depth check; paired bootstrap |
| Plots | [scripts/visualize_reliability.py](../../scripts/visualize_reliability.py) | All Phase 7 figures and the GIF |

## Model

**Inputs per cell c.** LiDAR, RGB and depth BEV embeddings e_m(c) (E = 32, Phase 6), presence flags
and per-cell observation validity μ_m(c):
- **LiDAR:** valid if the cell holds at least one point (and LiDAR is present).
- **RGB and depth:** valid if at least one lifted stereo pixel lands in the cell (and the camera stream is present).

**Quality cues q_m(c)** (computed without gradients):

| Modality | Cues |
|---|---|
| LiDAR | log(1 + points in cell) / 5, occupied 0.16 m pillars / 4 |
| RGB | mean luminance and mean 5 × 5 local contrast of the lifted pixels, log(1 + samples) / 5 |
| Depth | log(1 + samples) / 5, mean stereo confidence, relative depth spread std(Z)/mean(Z) in the cell, mean pixel roughness \|Z − mean₃ₓ₃(Z)\| / Z |

**Reliability logits and weights.** One small conv net per modality (3 × 3 conv to 16 channels, GELU,
1 × 1 conv to 1; the last layer starts at zero, so training starts from uniform weights):

$$
\rho_{m}(c) = f_{m} \left( \left[ e_{m}(c), q_{m}(c), \mu_{m}(c) \right] \right)
$$

$$
w_{m}(c) = \frac{\mu_{m}(c) \exp \rho_{m}(c)}{\sum_{m'} \mu_{m'}(c) \exp \rho_{m'}(c)}
$$

The weights sum to 1 over the modalities valid in the cell. A missing modality gets exactly 0, and
a cell with no valid modality gets all zeros (no NaN). The softmax is computed as a masked
log-softmax, so log w is finite wherever it is used.

**Reliability-guided window attention** (Phase 6 notation: query i, camera key (m, j) in the same
4 × 4 window):

$$
s_{i,(m,j)} = \frac{q_{i} \cdot k_{m,j}}{\sqrt{d}} + B \left[ \Delta(i,j) \right] + \log w_{m}(j), \qquad
a_{i,(m,j)} = \mathrm{softmax}_{(m,j) \text{ valid}} \left( s_{i,(m,j)} \right)
$$

$$
g_{i} = \sum_{(m,j)} \bar{a}_{i,(m,j)} w_{m}(j) \in [0, 1], \qquad
x_{i} \leftarrow x_{i} + g_{i} o_{i}, \qquad x \leftarrow x + \mathrm{FFN}(\mathrm{LN}(x))
$$

Here ā is the head-averaged attention. The **key bias** moves attention towards camera cells judged
more reliable. It is relative: a constant shift of all keys cancels in the softmax. The **gate** g
is absolute: it is the expected camera share of the attended keys, so the camera update shrinks
where LiDAR dominates the weights and grows where LiDAR has no points. The LiDAR residual x is
never scaled. With no valid camera key, o = 0 and g = 0, which leaves exactly the LiDAR pathway
(tested).

**Regularisation experiment.** Run C + entropy adds L_aux = −λ · mean_c H(w(c)) with λ = 0.05, over
cells with at least 2 valid modalities. It discourages collapse onto one modality.

**Reliability is not attention.** The weights come from a separate network fed with quality cues.
They are checked against *independent* quality measures (known corruption type and severity, and
measured stereo-vs-LiDAR depth error), never inferred from attention weights.

## Controlled degradation

| Corruption | Parameter | Severity 1 / 2 / 3 | Applied to |
|---|---|---|---|
| RGB darkness | intensity scale (then 8-bit re-quantisation) | 0.5 / 0.25 / 0.1 | image before the frozen ResNet |
| RGB blur | Gaussian σ on the 192 × 624 image | 1 / 2 / 4 px | image |
| Depth noise | Gaussian disparity noise σ (Z = f b / d, so depth error grows ~ Z²) | 0.5 / 1 / 2 px | cached stereo depth; out-of-range results become invalid |
| Invalid depth | fraction of valid pixels removed in 8 × 8 blocks | 25 / 50 / 75 % | stereo validity mask |
| LiDAR dropout | fraction of points removed uniformly | 30 / 60 / 90 % | points before pillarization |
| Modality dropout | RGB, depth or both cameras absent | – | presence flags |

**Training mix** (per sample, drawn from (seed, epoch, index), so it is reproducible and changes
every epoch):
- 40 % of samples are clean;
- otherwise one corruption kind, uniform over the 5 kinds, at a severity uniform over 1–3;
- variant D only: independently, 20 % complete modality dropout (RGB, depth or camera, uniform).

The corruption is never identical across samples. The stereo confidence map is **not** updated by
the corruption, so the reliability net has to detect degraded depth from the depth itself.

**Evaluation:** a fixed subset of 500 val frames (every 7th frame of the drive-aware val split).
Each condition applies one plan to every frame, with the noise seeded by frame, so **every model
sees identical corrupted inputs**.

## Compared variants (identical protocol)

All variants share the Phase 6 setup:
- 128 × 128 BEV, E = 32, 64-channel head input;
- initialisation from the Phase 4 checkpoint;
- 6 epochs of AdamW with OneCycle (lr 1e-3), on the same split with the same augmentation;
- the same degradation mix.

| | Fusion | Modality dropout | Fusion params |
|---|---|---|---|
| A | Fixed weights (0.5 / 0.25 / 0.25, renormalised over present modalities) | no | 63,936 |
| B | Window cross-attention, no reliability (Phase 6) | no | 72,706 |
| C | Reliability-guided window cross-attention | no | 88,357 |
| D | Reliability-guided window cross-attention | **20 %** | 88,357 |
| C + entropy | C with λ = 0.05 entropy regulariser | no | 88,357 |

## Results

### Clean, full val split (3,814 frames, Car, AP|R40, reduced range)

| | 3D easy | **3D mod.** | 3D hard | BEV easy | BEV mod. | BEV hard | 3D mod. @0.5 |
|---|---|---|---|---|---|---|---|
| A fixed | 70.37 | 60.33 | **55.20** | 91.19 | 86.89 | **81.45** | 93.45 |
| B attention | 69.63 | 60.47 | 53.98 | 91.22 | 85.50 | 79.82 | **93.57** |
| C reliability | **72.04** | **61.78** | 54.83 | 91.12 | 85.25 | 79.61 | 91.56 |
| D reliability + dropout | 71.63 | 61.04 | 54.31 | **91.58** | 87.32 | 79.98 | **93.57** |
| C + entropy | 71.68 | 61.50 | 54.61 | 91.56 | **87.37** | 80.05 | 91.54 |

These are single training runs, and the spread (1.5 points on 3D moderate) is the size of
run-to-run noise seen in Phases 5–6. **No variant is shown to be more accurate on clean data.**

### Robustness (500 val frames, identical corrupted inputs, 3D AP|R40 moderate)

| Condition | A fixed | B attention | C reliability | D rel. + dropout | C + entropy |
|---|---|---|---|---|---|
| clean | 58.49 | 58.46 | 59.13 | 59.20 | **60.13** |
| mean of 12 camera corruptions (dark, blur, depth noise, depth invalid × 3) | 57.88 | 57.95 | 58.79 | **59.67** | 59.57 |
| LiDAR dropout 30 % | 54.93 | 55.62 | 58.45 | 58.27 | **59.50** |
| LiDAR dropout 60 % | 53.07 | 53.40 | **55.46** | 51.19 | 52.89 |
| LiDAR dropout 90 % | 33.06 | **33.42** | 33.07 | 31.22 | 32.32 |
| RGB missing | 56.45 | 55.36 | 48.58 | **58.36** | 51.87 |
| depth missing | 54.40 | 47.36 | 45.76 | **58.42** | 47.50 |
| both cameras missing | 57.72 | 55.05 | 55.36 | **60.51** | 58.25 |

Per-condition values for all 19 conditions: [phase_07_robustness.json](../../results/robustness/phase_07_robustness.json)
and the figure above.

**Paired bootstrap** (1,000 resamples of the 500 frames, the same resample for both models; 95 %
percentile interval of the 3D-moderate AP difference). Intervals that exclude 0 are in **bold**.
They capture test-frame sampling only, **not** training-seed variance.

| Condition | D − B | D − A | C − B | C − A |
|---|---|---|---|---|
| clean | +0.74 [−1.18, +4.60] | +0.70 [−1.98, +5.38] | +0.68 [−1.55, +4.02] | +0.64 [−1.93, +4.97] |
| RGB dark, s3 | **+2.10 [+0.34, +5.50]** | +1.47 [−1.62, +5.94] | +1.82 [−0.06, +5.62] | +1.19 [−1.30, +5.74] |
| depth noise, s3 | +3.21 [−0.43, +5.76] | +0.41 [−2.80, +3.79] | +2.73 [−0.45, +4.61] | −0.07 [−3.32, +3.27] |
| depth invalid, s3 | **+3.60 [+0.43, +6.03]** | **+4.63 [+0.98, +7.14]** | +0.00 [−2.58, +2.40] | +1.04 [−2.29, +3.66] |
| LiDAR dropout, s2 | −2.21 [−4.06, +1.14] | −1.87 [−4.59, +1.39] | +2.06 [−0.86, +4.74] | +2.40 [−0.72, +4.97] |
| RGB missing | +3.00 [−1.26, +6.87] | +1.91 [−1.88, +6.46] | **−6.78 [−11.35, −2.82]** | **−7.87 [−11.63, −3.49]** |
| depth missing | **+11.06 [+6.78, +14.25]** | +4.03 [−0.53, +7.56] | −1.61 [−5.42, +1.62] | **−8.64 [−13.45, −4.59]** |
| both cameras missing | **+5.46 [+2.35, +7.86]** | +2.78 [−1.33, +5.32] | +0.31 [−1.58, +3.55] | −2.36 [−5.33, +1.05] |

### Do the reliability weights change in useful ways?

Mean weights on cells where **every present modality is valid**, so a changed mix of observed
cells (e.g. fewer depth cells) cannot move the averages. The gate is averaged over covered cells.

| Condition | C: w L / R / D | C: gate | D: w L / R / D | D: gate | Useful direction? |
|---|---|---|---|---|---|
| clean | 0.463 / 0.297 / 0.240 | 0.43 | 0.494 / 0.390 / 0.115 | 0.52 | – |
| RGB dark, s3 | 0.459 / 0.302 / 0.239 | 0.43 | 0.496 / 0.388 / 0.116 | 0.51 | **no**: w RGB does not fall |
| RGB blur, s3 | 0.457 / 0.306 / 0.238 | 0.44 | 0.484 / 0.404 / 0.112 | 0.53 | **no**: w RGB rises slightly |
| depth noise, s3 | 0.460 / 0.300 / 0.241 | 0.46 | 0.493 / 0.387 / 0.120 | 0.54 | **no**: w depth unchanged |
| depth invalid, s3 | 0.466 / 0.287 / 0.247 | 0.41 | 0.540 / 0.335 / 0.125 | 0.46 | weakly: camera share and gate fall |
| LiDAR dropout, s3 | 0.433 / 0.313 / 0.254 | 0.48 | 0.431 / 0.440 / 0.129 | 0.59 | **yes**: w LiDAR falls, gate opens |
| RGB missing | 0.653 / 0 / 0.347 | 0.80 | 0.804 / 0 / 0.196 | 0.79 | weights renormalise as designed |

**Independent depth check:** per BEV cell, the relative error of stereo depth against projected LiDAR
depth vs the predicted depth weight (cells with ≥ 3 LiDAR points on valid stereo pixels: 455k clean, 514k–520k
under depth noise). Spearman ρ is **positive**: C +0.36 clean (+0.33 to +0.39 under depth noise), D +0.27
(+0.31 to +0.32). Between the best and the worst error quintiles the depth weight moves by only
0.03 (C: 0.224 → 0.254). So **the depth weight is not a stereo-quality estimate**. A likely, *untested*
explanation is range: far cells have sparse LiDAR (lower LiDAR weight, so a higher camera share) and
larger stereo error.

**Regularisation experiment.** With λ = 0.05 the entropy term dominated: the weights collapsed to
uniform (0.335 / 0.336 / 0.328) and do not react to any corruption. Its clean and camera-corruption
APs are among the best, so the extra capacity and gate help slightly, but **not** through
reliability estimation. Only one λ was tried.

**Answers to the phase questions:**
- **Do the reliability weights change usefully?** Only for LiDAR density, and modestly. They don't
  track RGB or depth quality. The likely reason is that camera corruptions barely affect detection,
  because LiDAR dominates the queries, so the detection loss gives the reliability net almost no
  signal to learn camera quality (hypothesis, untested).
- **Does detection improve?** Not on clean data, and not significantly under graded corruptions
  except a few severe camera-corruption cases for D. **It improves clearly with missing modalities,
  and that comes from modality-dropout training, not from reliability gating.** Without dropout,
  gating made missing cameras worse.

### GPU, latency and memory (GTX 1650 Ti, FP32, batch 1)

| | Fusion params | Fusion fwd (median of 100)* | Train step (min of 40)* | Train peak alloc. | Training throughput | Inference per frame† | Training time (6 ep.) |
|---|---|---|---|---|---|---|---|
| A fixed | 63,936 | 1.60 ms | 61.9 ms | 281 MB | 9.8–12.4 fr/s | 72.1 ms (37.5 + 26.0 + 5.7) | 44 min |
| B attention | 72,706 | 5.16 ms | 69.6 ms | 327 MB | 10.8 fr/s | 69.5 ms (37.0 + 27.7 + 5.4) | 47 min |
| C / D / C + ent. | 88,357 | 7.13 ms | 77.9 ms | 345 MB | 9.0–10.1 fr/s | 75.9–85.9 ms (37–44 + 33–37 + 6) | 52–53 min |

\* Worst-case val frame, `results/benchmarks/phase_07_reliability_profile.json`.
† Median of 49 val frames from each full-val evaluation: CPU prep + GPU forward + decode. CPU prep
went up by about 14 ms over Phase 6 because the image is now decoded and degraded per sample. The
frozen ResNet runs online on the GPU, at about 2 ms.

Reliability adds about 2 ms of fusion time over plain attention and 18 MB of training memory.
Every variant stays below 350 MB of the 3.2 GB budget.

### Visualizations (`results/visualizations/phase_07/`)

| File | Shows |
|---|---|
| [reliability_maps_000113.png](../../results/visualizations/phase_07/reliability_maps_000113.png) | Sensor reliability heatmaps (w LiDAR / RGB / depth and the gate) for one frame: clean, dark RGB, noisy depth, 90 % LiDAR dropout, RGB missing |
| [weight_distributions.png](../../results/visualizations/phase_07/weight_distributions.png) | Per-cell weight histograms per modality and condition (C, D, C + entropy) |
| [clean_vs_degraded_000113.png](../../results/visualizations/phase_07/clean_vs_degraded_000113.png), [_000531](../../results/visualizations/phase_07/clean_vs_degraded_000531.png) | A / B / C / D predictions: clean, dark RGB, 90 % LiDAR dropout, cameras missing |
| [sensor_dropout.gif](../../results/visualizations/phase_07/sensor_dropout.gif) | 3 val frames × {all sensors, no RGB, no depth, no camera, LiDAR −60 %, −90 %}: inputs, D's detections and weights |
| [weights_vs_severity.png](../../results/visualizations/phase_07/weights_vs_severity.png) | Mean weights and gate vs severity for every corruption |
| [robustness_vs_severity.png](../../results/visualizations/phase_07/robustness_vs_severity.png) | 3D AP vs severity for all models, plus missing-modality bars |
| [depth_reliability_check.png](../../results/visualizations/phase_07/depth_reliability_check.png) | Depth weight vs measured stereo-vs-LiDAR depth error (quintiles) |

| | |
|:-:|:-:|
| <img src="../../results/visualizations/phase_07/weights_vs_severity.png" width="420"><br><sub>Weights vs severity: they only follow LiDAR density</sub> | <img src="../../results/visualizations/phase_07/reliability_maps_000113.png" width="420"><br><sub>Per-cell reliability maps of model D</sub> |

## Commands

```bash
source scripts/activate_env.sh
# 5 trainings + full-val evaluation (~5 h); A-D are the comparison, the last is the regularisation experiment
CONFIG_DIR=configs/reliability PREFIX=p7_ bash scripts/run_fusion_experiments.sh \
    fixed attention reliability reliability_dropout reliability_entropy
# one variant:
python -m argus_bev.training.train_detector --config configs/reliability/reliability_dropout.yaml --root data/kitti_native/object
# 19 conditions x all runs on 500 val frames + bootstrap CIs + independent depth check (~1.5 h)
python scripts/evaluate_robustness.py
python scripts/visualize_reliability.py
pytest -q
```

## Tests

| File | Covers |
|---|---|
| `tests/unit/test_reliability_fusion.py` | **Weights sum to 1 over valid modalities**; **missing modalities get exactly 0**; no valid modality gives zeros, not NaN; matches a plain softmax over the valid entries; finite gradients with masked entries; **fully missing cameras give exactly the LiDAR pathway** (gate 0); gate in [0, 1]; key bias changes attention; weights respond to cues; **stable gradients** to reliability, attention and inputs; finite outputs for inputs × 10⁴; entropy regulariser finite and ≤ 0 |
| `tests/unit/test_corruptions.py` | **Severity is what it says**: darkness ratio, blur σ (measured from the impulse response), disparity-noise σ, invalid fraction in whole 8 × 8 blocks, LiDAR dropout fraction; reproducibility; the training mix has 40 % clean, every kind and severity, 20 % modality dropout, and differs across epochs; invalid plans rejected |
| `tests/unit/test_fusion_detector.py` | All Phase 7 variants: forward and backward, finite; missing RGB / depth / both at detector level (zero weight, sum 1, camera garbage has no effect, gate 0); online RGB features equal the frozen encoder, which is not saved in the state dict |
| `tests/integration/test_robust_real.py` | Real KITTI frames: darkness, invalid fraction and LiDAR dropout severities; modality dropout flags; deterministic clean and corrupted evaluation; training mix |

Result: **247/247 tests pass on CUDA; 243 pass + 4 skipped (CUDA-only) with the GPU hidden.**

## Known limitations

- **Single training runs.** The bootstrap intervals cover test-frame sampling, not training-seed
  variance. The missing-modality effects (5–11 points) are much larger than the 1–2-point seed noise
  seen so far; the clean and graded-corruption differences are not.
- **The reliability net did not learn camera quality** from the detection loss alone. Untested
  candidates: corruption-aware auxiliary supervision of the weights, or training where cameras
  matter more (e.g. sparse-LiDAR regimes).
- **The depth-weight vs depth-error correlation is probably range-confounded** (not verified).
- **The corruptions are synthetic and independent per stream:**
  - a dark image doesn't also degrade stereo;
  - the disparity noise is i.i.d. per pixel;
  - LiDAR dropout is uniform (no weather, occlusion or beam loss).
- **Modality dropout covers the cameras only.** Complete LiDAR loss isn't trained or evaluated,
  because LiDAR provides the queries.
- **One entropy weight (λ = 0.05) was tried,** and it collapsed the weights.
- **The robustness grid uses a 500-frame val subset;** only the clean condition is on the full split.
- **Reduced range (40.96 m), Car only, our evaluator.**
