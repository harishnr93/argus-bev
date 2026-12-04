[← Phase 8](./phase_08_thermal_stf.md) · [README](../../README.md) · [Phase 10 →](./phase_10_robustness_benchmark.md)

# Phase 9: Predictive localisation uncertainty (aleatoric)

| | |
|:-:|:-:|
| <img src="../../results/visualizations/phase_09/uncertainty_sequence.gif" width="420"><br><sub>20 val frames of one KITTI drive in temporal order: clean LiDAR (top) vs 90 % of the points removed (bottom). Boxes coloured by predicted σ_xy; labels σx/σy/σz in cm; BEV with 2σ centre ellipses and the ±2σ yaw wedge</sub> | <img src="../../results/visualizations/phase_09/calibration_curves.png" width="420"><br><sub>Calibration (PIT) on the held-out half of val; diagonal = calibrated, dotted = after one scale fitted on the other half</sub> |

The Phase 4 LiDAR pillar detector is extended so that every detected box also comes with a predicted
**spread for each box parameter**: a Gaussian for x, y, z and the log sizes, a von Mises
distribution for yaw. The head is trained with the negative log-likelihood (NLL) of these
distributions instead of (or next to) the L1 regression loss. It is then evaluated as a probabilistic
forecast: calibration, sharpness, error–uncertainty correlation, NLL against a constant-σ baseline,
and behaviour under LiDAR corruption.

> **Result in brief** (KITTI val, Car; CIs are 95 % paired frame-bootstrap, 1000 resamples; single training runs):
> - **The raw uncertainties are over-confident at the detection level.** With the standard CenterPoint
>   supervision (box and σ trained only at the GT centre cell), σ_x must be multiplied by **2.85** to
>   match the observed error. The cause was found and fixed:
>   - σ is calibrated *at the GT centre cell* (scale x 1.03 / y 0.97 / z 1.03 on train), but the detector
>     decodes the box at the heatmap peak, which is a **different, never-supervised cell for 49 % (train)
>     to 58 % (val)** of objects.
>   - Supervising regression and σ on the **3×3 cells around each centre** (`detection.reg_radius: 1`)
>     makes the decoded σ calibrated on training frames (scale 1.14 / 1.10 / 1.03). On val the scale drops to
>     **x 1.53, y 1.10, z 1.31**. The remaining gap is train → val generalisation, so a post-hoc scale is still
>     needed for calibrated intervals.
> - **Uncertainty training does not cost AP; it gains AP.** NLL xyz with 3×3 supervision vs the L1 model with the
>   same supervision: **+3.0 3D AP [+1.3, +3.7]** (61.7 vs 58.7). NLL xyz vs L1 at the centre cell:
>   +1.5 [+0.9, +3.2]. β-NLL (β = 0.5) gives no AP change (+0.0 [−1.4, +1.6]).
> - **σ ranks errors** (Spearman ρ x 0.41, y 0.55, z 0.31; all p < 1e-60). After one scale, it beats a
>   constant σ in NLL on x, y and z.
> - **Uncertainty-aware re-scoring** `score · exp(−α‖σ_xyz‖)`, with α chosen on a disjoint half of val, adds
>   **+0.5 to +0.8 3D AP** on the other half (significant for 4 of 5 models).
> - **Under LiDAR corruption σ barely moves.** At 90 % point dropout AP halves (61.7 → 31.4), but mean σ_x rises only
>   from 12.1 to 14.1 cm. The localisation error of the cars that are still found barely changes either
>   (RMSE_x 0.20 → 0.21 m). The corruption costs *detections*, which a per-box aleatoric σ cannot report. That
>   is an epistemic / out-of-distribution question, which this phase does **not** model.

## Aleatoric vs model (epistemic) uncertainty

The predicted σ is **aleatoric** (heteroscedastic) uncertainty: the spread of the box residual that the model
expects *for this input*, learned by maximum likelihood from the training residuals. It describes noise and
ambiguity in the observation: a sparse, distant or occluded car gets a larger σ.

It is **not** epistemic (model) uncertainty, i.e. the uncertainty about the network weights that grows on
inputs unlike the training data. Nothing in this phase estimates that: no ensembles, MC dropout, Bayesian
layers or density models. Consequences that the measurements confirm:
- A single deterministic network trained only on clean data has no reason to raise σ on corrupted inputs.
  It hardly does (see [corruption](#under-lidar-corruption-models-trained-on-clean-data)).
- A missed object has no box, so it has no σ. Per-box aleatoric σ cannot flag false negatives.
- σ is only as good as the train → test generalisation of the residual distribution. The val scale > 1 is
  exactly such a generalisation gap.

## Mathematical derivation

Notation: for one box component, μ is the predicted mean, y the target, e = y − μ the residual,
s = log σ² the predicted log-variance (Gaussian components) and κ the predicted concentration (yaw).

### Gaussian NLL (x, y, z, log l, log w, log h)

$$
\mathcal{L}_{\mathrm{G}}(e, s) \;=\; -\log \mathcal{N}(y \mid \mu, e^{s}) \;=\; \tfrac12\left(e^2 e^{-s} + s + \log 2\pi\right)
$$

$$
\frac{\partial \mathcal{L}_{\mathrm G}}{\partial s} = \tfrac12\left(1 - e^2 e^{-s}\right) = 0 \iff \sigma^2 = e^2,
\qquad
\frac{\partial \mathcal{L}_{\mathrm G}}{\partial \mu} = -\frac{e}{\sigma^2}.
$$

- At the optimum, σ² equals the expected squared residual for that input (the conditional variance), which is
  the definition of a calibrated heteroscedastic Gaussian.
- The mean gradient is **attenuated** by 1/σ²: examples the model declares uncertain pull the mean less.
- Predicting s (not σ) keeps the parameter unconstrained, and e^{−s} keeps the loss smooth.

**Units.** The head regresses the sub-cell centre offset (dx, dy) in cell units. The residual is converted to
metres (× 0.32 m cell size) before the likelihood, so σ_x, σ_y and σ_z are in metres. Sizes are regressed as
log l, log w, log h. A Gaussian on the log residual is a log-normal size distribution, which has positive
support. Its σ is dimensionless and is approximately the relative size error.

**β-NLL** (Seitzer et al., ICLR 2022), optional: the plain NLL can neglect hard examples, because the model can
raise σ instead of fitting them. β-NLL scales each term by a stop-gradient factor:

$$
\mathcal{L}_\beta = \operatorname{sg}\!\left(\sigma^{2\beta}\right)\,\mathcal{L}_{\mathrm G}
\;\Rightarrow\;
\frac{\partial \mathcal{L}_\beta}{\partial \mu} = -\frac{e}{\sigma^{2(1-\beta)}}
$$

β = 0 is the plain NLL; β = 1 gives the mean the MSE gradient.

### Von Mises NLL (yaw)

A Gaussian on a wrapped angle is not a valid density: errors of +π − ε and −π + ε are neighbours, but a
Gaussian treats them as maximally far apart, and its mass leaks outside (−π, π]. Yaw therefore uses the von
Mises distribution on the circle:

$$
p(\theta \mid \mu, \kappa) = \frac{\exp(\kappa \cos(\theta-\mu))}{2\pi I_0(\kappa)},
\qquad
\mathcal{L}_{\mathrm{vM}} = -\kappa\cos e + \log I_0(\kappa) + \log 2\pi,
\quad e = \operatorname{wrap}(\theta-\mu)
$$

$$
\frac{\partial \mathcal{L}_{\mathrm{vM}}}{\partial \log\kappa} = \kappa\left(A(\kappa) - \cos e\right),
\qquad A(\kappa) = \frac{I_1(\kappa)}{I_0(\kappa)}
$$

- The optimum sets the mean resultant length A(κ) to the expected cos e: the circular analogue of σ² = E[e²].
- **Stable evaluation:** log I0(κ) = log(i0e(κ)) + κ, using the exponentially scaled Bessel function, because
  I0 overflows float32 above κ ≈ 88.
- **Reported spread:** the circular standard deviation √(−2 ln A(κ)) in radians. For large κ it tends to 1/√κ.
- **The mean is not trained by this term.** μ = atan2(sin, cos) of the existing sin/cos regression and is
  detached in the κ term; sin/cos keep their L1 loss. A unit test checks that the κ term sends zero gradient to sin/cos.
- **Limitation:** a von Mises is unimodal. The common 180° heading flip of a box makes the yaw error bimodal,
  and the model can only cover that with a broad κ.

### Numerically stable log-variance bounds

Raw head outputs r are mapped into [lo, hi] with a smooth two-sided soft clamp:

$$
s = \mathrm{hi} - \operatorname{softplus}\!\left(\mathrm{hi} - \left(\mathrm{lo} + \operatorname{softplus}(r-\mathrm{lo})\right)\right)
$$

- It is approximately the identity in the interior, monotone, and its derivative is in (0, 1]. Unlike a hard
  clamp, the gradient is never exactly zero, so a saturated output can recover.
- The lower bound can be undershot by log(1 + e^{lo−hi}), which is 6·10⁻⁶ for the default ranges.
- Defaults:
  - s_x, s_y, s_z ∈ [−9.21, 2.77]: σ from 1 cm to 4 m.
  - s_l, s_w, s_h ∈ [−10.6, 0]: σ from 0.5 % to 100 %.
  - log κ ∈ [−3, 9.2]: κ from 0.05 to 10⁴.
- exp(−s) therefore stays within [0.06, 10⁴]: it cannot overflow or vanish, and the loss stays finite for
  any network output. This is tested with head inputs scaled up to 10⁸.

### Total loss

$$
\mathcal{L} = \mathcal{L}_{\mathrm{heatmap}} + 2\,\mathcal{L}_{1}^{\setminus\mathrm{NLL}} + \lambda \sum_{c}\mathcal{L}^{(c)}_{\mathrm{NLL}}
$$

- L1 covers the regression channels whose mean is *not* trained by a Gaussian NLL: sin/cos yaw always,
  and everything if `mean_from_nll: false`.
- λ is `uncertainty.loss_weight`; the default is 1.
- The logged `reg` value is always the full L1 over all channels, so runs stay comparable.

## Implementation

| Piece | Where | Choice |
|---|---|---|
| Spec / config | [parameterization.py](../../argus_bev/uncertainty/parameterization.py), `uncertainty:` section | components, bounds, init, loss_weight λ, β, mean_from_nll; validated |
| Head | [center_head.py](../../argus_bev/models/heads/center_head.py) | separate `log_var` branch (same 2-conv layout as the box branch) on the shared features; created **only** when uncertainty is enabled. Last conv zero-initialised, bias = init (σ = 20 cm for xyz, 5 % for sizes, κ = 10), so training starts from a neutral, well-conditioned state |
| Losses | [losses.py](../../argus_bev/uncertainty/losses.py), [detection.py](../../argus_bev/losses/detection.py) | Gaussian / β-NLL on metric residuals; von Mises on wrapped yaw with detached μ; per-component NLL logged |
| 3×3 supervision | `build_targets(reg_radius=1)`, `detection.reg_radius` | each object also supervises its 8 neighbour cells with *their* offsets to the true centre (dx = fx − jx); other targets identical; default 0 = previous behaviour |
| Decoding | [decode.py](../../argus_bev/evaluation/decode.py) | each detection carries `log_var` and `sigma` (natural units), read at its peak cell and kept aligned through NMS |
| Checkpoints | — | models without uncertainty are unchanged (same state dict). An uncertainty model loads an old checkpoint with only `head.log_var.*` missing, so every Phase 9 run starts from the Phase 4 checkpoint |
| Corruption | [kitti_lidar_corrupted.py](../../argus_bev/datasets/kitti_lidar_corrupted.py) | evaluation-only LiDAR dropout (30/60/90 % of points) and N(0, σ²I) xyz jitter (σ = 2/5/10 cm), seeded by (seed, frame) so every model sees identical inputs |
| Evaluation | [evaluation.py](../../argus_bev/uncertainty/evaluation.py), [analyze_uncertainty.py](../../scripts/analyze_uncertainty.py) | see below |

**Validation sequence** (as the brief requires, the simpler model came first):
1. **Stage A:** x, y, z only (`nll_xyz`, plus `nll_xyz_beta`) vs the L1 baseline.
2. **Diagnosis:** Stage A was over-confident on val, so the diagnosis split the error between generalisation
   and decoding, using training frames and teacher-forced GT cells.
3. **3×3 supervision:** the fix for the decoding mismatch, as a matched pair (`l1_nb`, `nll_xyz_nb`).
4. **Stage B:** sizes and von Mises yaw added (`nll_full`, `nll_full_nb`), only after x, y, z were understood.

## Evaluation protocol

- **Models.** Every variant uses the same Phase 4 architecture, range (46.08 m), split, augmentation and
  schedule: 6 epochs at lr 1e-3, fine-tuned from the Phase 4 checkpoint. Only the loss, the `log_var` branch and
  `reg_radius` differ.
- **AP.** Full KITTI val (3,814 frames), Car AP|R40. The paired frame bootstrap compares each NLL model with the
  L1 model trained with the *same* `reg_radius`.
- **Matching for uncertainty metrics.** Detections with score ≥ 0.3 are matched greedily one-to-one to in-range
  GT cars by BEV centre distance ≤ 2 m. The residuals are x, y, z differences in metres, log size ratios and
  wrapped yaw. Errors above 2 m are therefore excluded (truncation; see limitations).
- **Drive-disjoint halves of val.** The CAL half (1,888 frames, 36 drives) fits everything post-hoc: the
  variance scale, the constant-σ baseline and the ranking α. The EVAL half (1,926 frames, 50 drives) is used for
  reporting (about 3,240 matched cars per model).
- **Metrics.**
  - Calibration curve from the probability integral transform (PIT: Gaussian or von Mises CDF of the residual).
  - Calibration error: mean |observed − expected| over 99 quantiles.
  - Central-interval coverage at 68.27 % and 95.45 %.
  - ENCE (expected normalised calibration error over 10 σ bins).
  - Spearman ρ between |e| and σ.
  - Mean NLL.
  - Variance scale k = √(mean e²/σ²): the σ multiplier that makes the mean z-score² equal 1.
  - **Constant-σ baseline:** one σ (or κ) fitted on CAL. It is the reference that any input-dependent σ must beat.

## Results

### Detection AP: with and without uncertainty training (full val, Car, AP|R40)

| Run | supervision | 3D mod 0.7 | BEV mod 0.7 | 3D easy | 3D hard | 3D mod 0.5 | Δ 3D mod vs matched L1 [95 % CI] |
|---|---|---|---|---|---|---|---|
| L1 baseline | centre cell | 58.15 | 84.55 | 69.15 | 53.17 | 91.03 | — |
| NLL xyz | centre cell | 59.66 | 82.14 | 72.90 | 54.68 | 90.81 | **+1.51 [+0.87, +3.20]** |
| β-NLL xyz (β = 0.5) | centre cell | 58.19 | 83.83 | 69.15 | 53.13 | 90.96 | +0.04 [−1.38, +1.57] |
| NLL full (+ lwh, vM yaw) | centre cell | 59.74 | 82.16 | 72.97 | 54.81 | 90.91 | **+1.59 [+0.99, +3.31]** |
| L1, 3×3 | 3×3 | 58.65 | 84.82 | 70.94 | 53.76 | 91.11 | +0.50 [−0.17, +2.31] (vs L1 baseline) |
| **NLL xyz, 3×3** | 3×3 | **61.66** | 84.64 | **73.23** | **56.81** | 91.01 | **+3.01 [+1.32, +3.70]** |
| NLL full, 3×3 | 3×3 | 61.41 | 84.32 | 73.17 | 56.62 | 90.92 | **+2.77 [+1.16, +3.52]** |

- 3D AP at IoU 0.5 is unchanged (≈ 91 for all models), so the gain is in tight (0.7) localisation.
- **Likely mechanism, not isolated:** loss attenuation (∂L/∂μ = −e/σ²) lets the mean ignore ambiguous
  examples. β-NLL, which removes half of that attenuation, also removes the gain.
- At the centre cell, BEV AP drops 2.4 points with NLL training. With 3×3 supervision it does not (84.6 vs 84.8).
- These are single runs. The CIs cover frame sampling, not seed-to-seed training variance.

### Calibration, sharpness and error correlation (EVAL half, matched cars)

Raw = σ as predicted; *rescaled* = σ × k with k fitted on the CAL half. Coverage targets: 0.683 / 0.954.

| Run | comp. | RMSE | mean σ | k (CAL) | cov 68 raw / rescaled | cov 95 raw / rescaled | ρ (Spearman) | NLL raw / rescaled / const-σ |
|---|---|---|---|---|---|---|---|---|
| NLL xyz | x | 0.205 m | 0.069 m | 2.85 | 0.35 / 0.77 | 0.63 / 0.96 | 0.39 | 2.03 / −0.26 / −0.17 |
| | y | 0.154 m | 0.057 m | 1.96 | 0.51 / 0.79 | 0.80 / 0.95 | 0.54 | 0.28 / −0.72 / −0.43 |
| | z | 0.097 m | 0.070 m | 1.28 | 0.60 / 0.70 | 0.88 / 0.94 | 0.28 | −0.93 / −1.01 / −0.92 |
| **NLL xyz, 3×3** | x | 0.200 m | 0.120 m | 1.53 | 0.54 / 0.76 | 0.86 / 0.96 | 0.42 | −0.14 / **−0.35** / −0.19 |
| | y | 0.146 m | 0.091 m | 1.10 | **0.71** / 0.75 | **0.94** / 0.96 | 0.55 | **−0.89** / −0.91 / −0.45 |
| | z | 0.098 m | 0.071 m | 1.31 | 0.60 / 0.72 | 0.88 / 0.95 | 0.31 | −0.95 / **−1.03** / −0.91 |
| NLL full, 3×3 | x | 0.203 m | 0.124 m | 1.50 | 0.56 / 0.76 | 0.87 / 0.95 | 0.41 | −0.12 / −0.32 / −0.18 |
| | y | 0.150 m | 0.095 m | 1.06 | 0.74 / 0.76 | 0.95 / 0.96 | 0.53 | −0.82 / −0.84 / −0.42 |
| | z | 0.095 m | 0.079 m | 1.18 | 0.65 / 0.73 | 0.92 / 0.96 | 0.27 | −1.01 / −1.03 / −0.94 |
| | log l | 0.092 | 0.064 | 1.63 | 0.60 / 0.81 | 0.88 / 0.97 | 0.32 | −0.90 / −1.02 / −0.96 |
| | log w | 0.052 | 0.053 | — | 0.72 / 0.81 | 0.96 / 0.98 | 0.19 | **−1.57** / −1.52 / −1.50 |
| | log h | 0.078 | 0.058 | — | 0.57 / 0.64 | 0.86 / 0.92 | 0.11 | −1.01 / −1.11 / **−1.12** |
| | yaw (vM) | 0.555 rad | 0.140 rad (circ.) | — | 0.74 | 0.93 | 0.43 | 0.65 / — / **0.47** |

Numbers: [uncertainty_clean.json](../../results/metrics/phase_09/uncertainty_clean.json). Bootstrap CIs of
"NLL raw − constant": x +0.05 [+0.005, +0.10], y −0.43 [−0.48, −0.39], z −0.045 [−0.08, −0.01] for NLL xyz 3×3.

**Reading the table**
- **x is still the weak axis.** Even with 3×3 supervision, raw σ_x is over-confident and loses to a constant σ in NLL.
  After one scale it wins: −0.35 vs −0.19, with k and the constant both fitted on the same CAL half.
  - The x RMSE (≈ 0.20 m) is dominated by a heavy tail: the MAE is 0.14 m.
  - Most cars are seen end-on, so x is the along-track direction, where the visible LiDAR face makes the
    centre ambiguous by up to half the car's length.
- **y is calibrated as predicted** (coverage 0.71 / 0.94) and has the strongest error correlation (ρ 0.55).
- **z** is close: k = 1.18–1.31. The train/val diagnosis shows z is calibrated on train (scale 1.01–1.03), so
  its gap is generalisation.
- **Sizes:** log l is informative after rescaling. log w is already calibrated. log h is no better than a
  constant: ρ 0.11, and its NLL is worse than constant.
- **Yaw (von Mises)** is reasonably calibrated in its PIT (calibration error 0.025). It ranks errors (ρ 0.43), but
  its NLL is worse than a constant κ (+0.19 [−0.27, +0.75], CI includes 0). The RMSE of 0.555 rad comes from
  heading flips near π (MAE 0.16 rad), which a unimodal von Mises cannot represent. A flip-aware (bimodal or
  axial) model is the next step; until then, yaw σ should not be trusted.
- The [error vs σ figure](../../results/visualizations/phase_09/error_vs_sigma.png) shows the binned
  RMSE rising with σ for every component. The 3×3 models' bins sit close to the diagonal except in the top x decile.

### Where the over-confidence came from (diagnosis)

[diagnose_uncertainty.py](../../scripts/diagnose_uncertainty.py) →
[uncertainty_train_frames.json](../../results/metrics/phase_09/uncertainty_train_frames.json),
[uncertainty_at_gt_cells.json](../../results/metrics/phase_09/uncertainty_at_gt_cells.json)
(every 6th frame, no augmentation, clean).

| Variance scale k (1 = calibrated) | x | y | z |
|---|---|---|---|
| NLL xyz: decoded detections, **train** frames | 2.18 | 1.94 | 1.01 |
| NLL xyz: **GT centre cell** (teacher-forced), train frames | 1.03 | 0.97 | 1.03 |
| NLL xyz: GT centre cell, val frames | 1.14 | 1.00 | 1.41 |
| NLL xyz, **3×3**: decoded detections, train frames | **1.14** | **1.10** | **1.03** |
| NLL xyz, 3×3: decoded detections, val (EVAL half; = k fitted on CAL) | 1.53 | 1.10 | 1.31 |

- The centre-cell model learned exactly what it was trained on. At the GT cell, σ is calibrated, and the x RMSE is only 7.3 cm.
- But the GT cell is the decoded heatmap peak for just **51 %** (train) / **42–43 %** (val) of objects. All other
  detections read box and σ from a cell that never received a regression loss. There the error is larger, and
  σ (smooth across cells) does not know it.
- This is a property of CenterPoint-style supervision, not of the NLL. It affects the L1 model's boxes in the
  same way, but there is no σ to reveal it.
- 3×3 supervision closes the train-side gap. Val-side over-confidence of 1.1–1.5× remains: residuals grow from
  train to val more than the predicted σ does.

### Uncertainty-aware ranking (separate experiment)

`score' = score · exp(−α σ_u)`, σ_u ∈ {‖(σx, σy, σz)‖, σz}, α ∈ {0.5, 1, 2, 4, 8}. The best (σ_u, α) is selected
on CAL by 3D AP mod. 0.7 and reported on EVAL ([uncertainty_ranking.json](../../results/metrics/phase_09/uncertainty_ranking.json)).

| Run | selected | EVAL 3D AP α = 0 | EVAL re-scored | Δ [95 % CI] |
|---|---|---|---|---|
| NLL xyz | ‖σ_xyz‖, α = 8 | 61.24 | 61.87 | **+0.63 [+0.34, +0.96]** |
| β-NLL xyz | ‖σ_xyz‖, α = 8 | 60.77 | 61.28 | **+0.51 [+0.20, +0.88]** |
| NLL full | ‖σ_xyz‖, α = 8 | 61.82 | 62.15 | +0.33 [−0.05, +0.57] |
| NLL xyz, 3×3 | ‖σ_xyz‖, α = 8 | 61.00 | 61.72 | **+0.72 [+0.35, +1.09]** |
| NLL full, 3×3 | ‖σ_xyz‖, α = 8 | 61.43 | 62.23 | **+0.79 [+0.28, +1.08]** |

- α = 8 is the edge of the grid. On EVAL the AP is flat between α = 4 and 8 (within 0.1), so a larger grid
  would change little.
- Using σ_z alone helps less than ‖σ_xyz‖.
- The scores are per-detection confidence; folding in σ makes boxes with uncertain centres rank lower, which is
  what IoU-0.7 AP rewards. The ranking is an evaluation-time option, not part of the default decoder.

### Under LiDAR corruption (models trained on clean data)

Full val for AP; matched cars for RMSE and σ ([uncertainty_corruption.json](../../results/metrics/phase_09/uncertainty_corruption.json),
[figure](../../results/visualizations/phase_09/uncertainty_under_corruption.png)).

| Condition | 3D AP L1 3×3 | 3D AP NLL xyz 3×3 | NLL xyz 3×3: matched cars | RMSE_x | mean σ_x | cov68 x / z | ρ_x |
|---|---|---|---|---|---|---|---|
| clean | 58.65 | 61.66 | 8,126 | 0.202 | 0.121 | 0.55 / 0.59 | 0.34 |
| dropout 30 % | 56.51 | 59.27 | 7,794 | 0.204 | 0.125 | 0.56 / 0.61 | 0.36 |
| dropout 60 % | 51.74 | 54.52 | 6,942 | 0.199 | 0.129 | 0.59 / 0.62 | 0.35 |
| dropout 90 % | 29.54 | 31.40 | 3,979 | 0.210 | 0.141 | 0.61 / 0.63 | 0.29 |
| jitter 2 cm | 58.57 | 60.39 | 8,103 | 0.202 | 0.121 | 0.55 / 0.59 | 0.34 |
| jitter 5 cm | 58.69 | 59.78 | 8,023 | 0.202 | 0.122 | 0.56 / 0.59 | 0.35 |
| jitter 10 cm | 50.96 | 54.13 | 7,574 | 0.202 | 0.124 | 0.56 / 0.60 | 0.33 |

(Coverage and ρ here use all val frames, not just EVAL, so the clean row differs slightly from the table above.)

- **The NLL models keep their AP lead under every corruption** (+1.1 to +3.2 vs L1 3×3; point values, no CI
  computed per condition).
- **σ responds, but weakly.** At 90 % dropout the mean σ_x of all detections (score ≥ 0.3) rises 14 % and σ_z 6 %,
  while AP halves. Under 10 cm jitter, σ_x rises 2 %.
- **The surviving detections are not much worse localised** (RMSE_x 0.20 → 0.21 m), so in that narrow sense σ is
  not wrong. Coverage even *improves* slightly, because σ rises a little and the hard cars are the ones that
  disappear.
- What the corruption actually does is remove detections. A per-box aleatoric σ cannot express that.
  Detecting degraded inputs needs an input-level reliability signal (Phase 7) or epistemic uncertainty.
- The [σ distributions](../../results/visualizations/phase_09/uncertainty_under_corruption.png) show
  the same thing: the violins shift up only slightly with severity.

### σ vs distance

σ grows with range for x, y and z, and so does the RMSE
([sigma_vs_distance.png](../../results/visualizations/phase_09/sigma_vs_distance.png)). For the 3×3 models,
σ_x tracks the RMSE shape (minimum at 10–20 m, largest beyond 30 m), offset by the same ~1.5× scale.

### GPU, latency and memory (GTX 1650 Ti, FP32, batch 1, worst-case val frame 000005 with 7,644 pillars)

[phase_09_uncertainty_profile.json](../../results/benchmarks/phase_09_uncertainty_profile.json)

| Variant | params | + uncertainty | train step (min) | inference (min) | uncertainty branch (median) | peak VRAM train / infer |
|---|---|---|---|---|---|---|
| L1 baseline | 2,182,313 | — | 38.6 ms | 14.9 ms | — | 264 / 188 MB |
| NLL xyz | 2,219,500 | +37,187 (+1.7 %) | 45.8 ms | 16.0–21.6 ms¹ | 1.1–1.2 ms | 265 / 189 MB |
| NLL full | 2,219,760 | +37,447 | 48.5 ms | 16.1 ms | 1.0 ms | 275 / 199 MB |
| L1, 3×3 | 2,182,313 | — | 38.4 ms | 14.9 ms | — | 274 / 198 MB |
| NLL xyz, 3×3 | 2,219,500 | +37,187 | 45.9 ms | 16.0 ms | 1.1 ms | 275 / 199 MB |
| NLL full, 3×3 | 2,219,760 | +37,447 | 49.0 ms | 16.2 ms | 1.0 ms | 275 / 199 MB |

- Uncertainty costs about **1 ms per frame at inference** (+7 %) and 7–10 ms per training step (the extra
  branch plus the per-object NLL).
- The 3×3 supervision itself costs nothing measurable.
- Peak-memory differences of ≤ 11 MB between variants are within allocator drift: the same L1 model measured 264 MB
  first and 274 MB later in one process.
- ¹ One of two profiling runs measured 21.6 ms for NLL xyz inference and the other 16.1 ms; the variants are otherwise identical in cost.

### Visualizations (`results/visualizations/phase_09/`)

| File | What |
|---|---|
| [uncertainty_sequence.gif](../../results/visualizations/phase_09/uncertainty_sequence.gif) | 20 val frames of drive 2011_09_26_0104 (the drive with the most in-range cars per frame) in temporal order; clean vs 90 % dropout; `p9_nll_full_nb` |
| [boxes_uncertainty_000113.png](../../results/visualizations/phase_09/boxes_uncertainty_000113.png), [_000531](../../results/visualizations/phase_09/boxes_uncertainty_000531.png) | 3D boxes on the image coloured by σ_xy with σx/σy/σz labels (cm); BEV with 2σ centre ellipses and the ±2σ (circular) yaw wedge; GT in green |
| [error_vs_sigma.png](../../results/visualizations/phase_09/error_vs_sigma.png) | \|e\| vs predicted σ per component, with binned RMSE vs RMV and the ideal diagonal |
| [calibration_curves.png](../../results/visualizations/phase_09/calibration_curves.png) | PIT calibration curves, raw and rescaled, vs L1 + constant σ |
| [uncertainty_under_corruption.png](../../results/visualizations/phase_09/uncertainty_under_corruption.png) | σ distributions, AP, RMSE vs mean σ, and 68 % coverage under dropout and jitter |
| [sigma_vs_distance.png](../../results/visualizations/phase_09/sigma_vs_distance.png) | RMSE and mean σ in range bins |

## Commands

```bash
# 1. train + evaluate (AP) every variant: ~35-60 min each on the GTX 1650 Ti
CONFIG_DIR=configs/uncertainty PREFIX=p9_ bash scripts/run_fusion_experiments.sh \
    l1_baseline nll_xyz nll_xyz_beta nll_full l1_nb nll_xyz_nb nll_full_nb
# 2. per-detection sigma on full val, clean + 6 LiDAR corruptions (~3-5 min per run x condition)
python scripts/evaluate_uncertainty.py
# 3. AP CIs, calibration, ranking, corruption tables + figures (~8 min, CPU)
python scripts/analyze_uncertainty.py
# 4. diagnosis: train frames and teacher-forced GT cells
python scripts/diagnose_uncertainty.py
# 5. boxes, GIF and GPU profile
python scripts/visualize_uncertainty.py --run p9_nll_full_nb
python scripts/profile_uncertainty.py
```

Configs: [configs/uncertainty/](../../configs/uncertainty/). `base.yaml` holds the `uncertainty:` options
(`components`, `bounds`, `init`, `loss_weight`, `beta`, `mean_from_nll`). Set `detection.reg_radius: 1` for
3×3 supervision.

## Tests

[tests/unit/test_uncertainty.py](../../tests/unit/test_uncertainty.py) (14 tests):
- spec validation;
- soft clamp bounded and monotone;
- head output finite and in bounds for input scales from 10⁻⁶ to 10⁸; zero-init gives the configured initial σ;
- Gaussian NLL minimum at σ² = e², and β-NLL;
- von Mises NLL equals `torch.distributions.VonMises`, is 2π-periodic, treats ±(π − ε) as neighbours and stays finite for κ up to 10¹³;
- every loss finite; the NLL replaces the L1 only for its channels;
- metric residual units;
- gradients reach the mean, the log variance and the backbone; the yaw κ term sends none to sin/cos;
- decoded σ matches the head output at the peak cell;
- checkpoint compatibility in both directions, including the real Phase 4 checkpoint;
- greedy matching correctness;
- calibration metrics on synthetic data with known calibration;
- 3×3 neighbourhood targets decode to the true centre from every neighbour cell.

Full suite:
- With CUDA: **284 unit + 10 integration pass**.
- With CUDA hidden (`CUDA_VISIBLE_DEVICES=""`): **290 pass, 4 skipped** (CUDA-only).

## Known limitations

- **Aleatoric only.** No epistemic estimate: no ensemble or MC dropout. σ does not rise meaningfully on
  corrupted inputs and cannot flag missed objects.
- **Not calibrated as predicted.** On val, σ_x and σ_z need a post-hoc scale (1.5 and 1.3 for the 3×3 models).
  It must be fitted on held-out data, as done here with drive-disjoint halves.
- **Single training runs.** The CIs cover frame sampling, not seed variance. The +3 AP gain of NLL training is
  significant against frame resampling, but its mechanism (loss attenuation) is inferred, not isolated.
- **Matching truncates errors at 2 m** (centre distance), so gross mislocalisations are excluded from the
  uncertainty metrics. They show up only in AP.
- **Yaw:** von Mises is unimodal, and heading flips (≈ π errors) make the yaw NLL worse than a constant κ. Height σ
  carries almost no information (ρ 0.11).
- **Corruptions are synthetic** (uniform point dropout, isotropic jitter), and models were trained on clean data
  only. Real weather effects (Phase 8 STF data) were not evaluated with uncertainty.
- **KITTI Car only, LiDAR-only model.** Uncertainty is not yet wired into the fusion models' evaluation, although
  `FusionDetector` builds the same head.
