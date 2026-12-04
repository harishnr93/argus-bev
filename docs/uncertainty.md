# Localisation uncertainty

[README](../README.md) · full derivation, diagnosis and results: [Phase 9](phases/phase_09_uncertainty.md) ·
robustness of σ: [Phase 10](phases/phase_10_robustness_benchmark.md)

## What is estimated

The head predicts, for every box parameter, a mean μ and a log variance s = log σ². This is **aleatoric**
uncertainty: the spread expected for this input. Model (epistemic) uncertainty is **not** estimated. There are no
ensembles and no MC dropout.

| Parameter | Likelihood | Reported spread |
|---|---|---|
| x, y, z | Gaussian on the metric residual | σ (m) |
| l, w, h | Gaussian on the log residual (log-normal size) | relative σ |
| yaw | von Mises, −κ cos e + log I₀(κ), computed with `i0e` | circular std √(−2 ln(I₁/I₀)) |

$$
\mathcal L_G = \tfrac12\left(e^2 e^{-s} + s + \log 2\pi\right),\qquad \partial_s\mathcal L_G = 0 \iff \sigma^2 = e^2
$$

- s is soft-clamped to σ ∈ [1 cm, 4 m] with a two-sided softplus, so the gradient never vanishes and e^{−s}
  cannot overflow.
- β-NLL and a loss weight are available as options.
- The final model uses the NLL on **x, y, z only**, with 3 × 3 centre supervision (`reg_radius: 1`).

## Key results (KITTI val, Car)

- **NLL training improves detection:** +3.0 3D AP [1.3, 3.7] over the matched L1 model (Phase 9, LiDAR-only).
- **Diagnosed and fixed over-confidence:**
  - CenterPoint-style supervision trains box and σ only at the GT centre cell.
  - 49–58 % of detections are decoded at a neighbouring cell that was never supervised.
  - Supervising the 3 × 3 neighbourhood reduced the required σ scale from 2.85 to 1.5 / 1.1 / 1.3 (x / y / z).
- **σ is informative:**
  - Spearman ρ(|e|, σ) is 0.41 / 0.55 / 0.31 for x / y / z.
  - After a single scale fitted on held-out drives, σ beats a constant σ in NLL.
- **σ does not detect sensor faults:**
  - Under 90 % LiDAR dropout, AP halves but σ rises only about 14 %.
  - Under a wrong extrinsic, σ stays constant while coverage collapses.

## How σ is shown and exported

- `argus-bev infer` writes σ_x, σ_y, σ_z per detection to the JSON export, in metres. The values are **raw and
  uncalibrated**: multiply by the Phase 9 scale for calibrated intervals.
- The BEV panel colours each box by σ_xy, with a colour bar from 0 to 25 cm, and draws the 2σ ellipse.
- The ROS 2 node publishes σ in its JSON topic.

## Open problems

These feed into [limitations](limitations.md) and future work:
- uncertainty that responds to sensor degradation: an epistemic component, or conditioning on the reliability
  weights;
- calibration without a post-hoc scale;
- yaw ambiguity of 180°, which a unimodal von Mises cannot represent;
- using σ downstream, for example in tracking or fusion over time.
