[← Phase 10](phase_10_robustness_benchmark.md) · [README](../../README.md) · [All results: experiments.md](../experiments.md)

# Phase 11: Official evaluation and GTX 1650 Ti optimisation

Phase 11 does three things:
- evaluates every model of the project with the **official KITTI object devkit** on one fixed val split;
- runs the remaining ablations;
- profiles and optimises the final model for a 4 GB GTX 1650 Ti.

Every table is in [docs/experiments.md](../experiments.md). This page covers how the numbers were produced and
which decisions were taken.

<p align="center">
  <img src="../../results/visualizations/phase_11/sequence_p11_rd_nll_nb.gif" width="100%" alt="Final model on one val drive"><br>
  <sub>Final model on val frames of one drive in temporal order: solid GT (orange = missed, labelled with the cause), dashed predictions (blue matched, red false positive)</sub>
</p>

## Headline results

**Final model `p11_rd_nll_nb`** fuses LiDAR, RGB and stereo depth with reliability-guided window attention. It
is trained with modality dropout, 3×3 centre supervision and a Gaussian NLL on x, y and z.

**Accuracy** (official devkit, Car, AP|R40 moderate; easy / hard in brackets):
- **3D:** 63.48 (73.51 / 58.25)
- **BEV:** 88.20 (92.61 / 81.25)
- **AOS:** 88.96

**Compute** (GTX 1650 Ti, batch 1):

| Item | Value |
|---|---|
| Latency, FP32, end to end | 39.5 ms median (44.4 ms before the Phase 11 code optimisations) |
| Inference memory | 156 MB peak allocated, 338 MB reserved |
| Training memory | 343 MB allocated, 642 MB reserved |
| Parameters | 2.28 M trained, plus 0.68 M in the frozen ResNet-18 |

**Findings**

| Topic | Result |
|---|---|
| Ablations (single runs) | Stereo depth carries the camera gain: +4.3 3D AP over LiDAR-only, against +0.6 for RGB alone. The four fusion operators lie within 1.6 AP of each other. The NLL localisation loss beats L1, by +4.7 in fusion and +2.0 in LiDAR-only. Thermal gives no gain on STF. |
| Robustness | The final model keeps 99–101 % of its AP under every RGB, depth and assumed-calibration corruption. It keeps 92.7 % with stereo depth removed entirely. |
| Clean data | A better-trained LiDAR-only model (Phase 9, 66.22) still beats every fusion model on clean KITTI. |
| Compute | Every configuration tested fits in 4 GB; the largest reserves 1.98 GB in training. FP16 keeps AP (±0.03) and saves 30 % memory, but is 2× slower on this GPU. Smaller embeddings, larger attention windows and a 64 × 64 BEV save no time after the code optimisations and cost 2.8–14.3 AP. |
| Code optimisations | Two exact optimisations cut latency by up to 18 %, with bit-identical official AP: one scatter for all camera BEV channels, and NMS IoU only for nearby pairs. |
| Failures | 61 % of missed moderate cars are found in BEV but fail 3D IoU on height or vertical position, at a median of 30 m. |

## 1. Official KITTI evaluation

**Devkit build** (`scripts/build_kitti_devkit.py`)
- Downloads `devkit_object.zip` from the KITTI server and prints its sha256 (ce0b76b6…), so the source can be identified.
- Patches only the I/O of `cpp/evaluate_object.cpp`:
  - GT directory, result directory and frame list come from the command line;
  - the gnuplot / ps2pdf / pdfcrop calls, the result deletion and the e-mail are removed.
- Each replacement is asserted to match exactly once.
- Compiles with `g++ -O3`.
- The KITTI source and binary stay in git-ignored `third_party/`.

**Validation.** `argus_bev/evaluation/kitti_official.py` contains a line-by-line Python port of the
evaluation:
- `clean_data`, `computeStatistics`, `getThresholds`;
- the camera-frame BEV / 3D overlap;
- interpolated precision.

Its 41 precision values match the binary to ≤ 10⁻⁶ in three settings:
- real models on the full val split (stored as `python_port_max_precision_diff` in the result JSON);
- STF;
- perturbed real labels (`tests/unit/test_kitti_official.py`).

The tests also pin down several devkit rules:
- the overlap must be strictly greater than the threshold;
- KITTI DontCare regions (no 3D box) suppress false positives in 2D only; DontCare labels with a 3D box suppress them in BEV / 3D too;
- Van is ignored for Car;
- a GT box of exactly 40 px is ignored at easy;
- with fewer than 40 GT objects, perfect detections score below 100 AP|R40.

The last rule is real devkit behaviour (one score threshold per 1/40 recall step) and is irrelevant on 8,538 cars.

**A port bug found by this check.** The first STF comparison differed by up to 9·10⁻³ in BEV / 3D precision,
while 2D, AOS and all of KITTI matched.
- **Cause:** the devkit suppresses a detection that overlaps a DontCare object in BEV / 3D (intersection over
  the detection's area or volume > 0.7). The port had assumed DontCare never has a 3D box. That holds for KITTI
  (dims −1 at −1000 m), but Seeing Through Fog labels some DontCare objects with real 3D boxes.
- **Fix:** the port now computes that overlap, and a regression test compares it with the binary.
- **Reported numbers are unaffected:** every number comes from the binary itself.

**Pipeline** (`scripts/evaluate_kitti.py`)
1. Batch-1 inference under `torch.inference_mode()` over the whole val split.
2. Detections are converted to KITTI result lines:
   - camera-frame location and dimensions;
   - `alpha = ry − atan2(x, z)`;
   - a 2D box from the projected 3D corners, clipped to the image.
3. Detections and GT are both restricted to the declared BEV region (object centre, LiDAR frame).
4. The devkit runs on them.

Every result JSON records:
- the checkpoint sha256 and the sha256 of the frame list;
- the decode settings, the parameter count and the environment;
- AP|R40 (primary) and AP|R11 for 2D / AOS / BEV / 3D at easy / moderate / hard, with the full precision curves.

**Decisions**
- **Final epoch, not best epoch.** Every run is evaluated at `latest.pt`, so the val split never selects a model.
- **Common region.** Models trained on 46 m are scored in the common 40.96 m square as well, so every KITTI row is
  comparable. The native region is kept in the JSON.
- **STF.** Its 2D box heights (GT and detections) are scaled by the KITTI/STF focal ratio so the 25 / 40 px
  difficulty limits mean the same distance. 2D IoU is invariant to this scaling.

## 2. Ablations

Six new runs (`configs/phase11/`) fill the gaps of the Phase 5–10 model zoo. They use the Phase 7 protocol:
128 × 128 BEV, Phase 4 init, 6 epochs, the same degradation mix and the online frozen ResNet-18.

| Run | Fills |
|---|---|
| `p11_lidar_rgb` | LiDAR + RGB without depth |
| `p11_rd_l1_nb`, `p11_rd_nll_nb` | with / without the uncertainty loss, on the fusion model |
| `p11_rd_e16`, `p11_rd_w8`, `p11_rd_bev64` | smaller feature dims, a larger attention window, a reduced BEV resolution |

**Final-model rule**, fixed before the results: the best official 3D moderate AP among the modality-dropout
fusion variants that fit the latency and memory budget. Modality dropout is required because Phase 10 showed it is
the only fusion training that never falls below LiDAR-only. The rule selected `p11_rd_nll_nb` (63.48, against
62.00 / 58.83 / 59.17 / 58.48 / 47.71).

## 3. Profiling and optimisation

`scripts/profile_phase11.py` has four modes; every number is recorded with the GPU otherwise idle.

| Mode | What it measures |
|---|---|
| `stages` | Per-stage latency with CUDA events on module hooks, for 60 real val frames after warm-up, in FP32 and FP16 autocast. Stages: host → device copy, pillar encoder, BEV backbone, frozen ResNet-18, depth encoder, camera → BEV projection, thermal encoder / projection, fusion, head, decode + NMS. Also records peak allocated and reserved memory and the parameter counts. |
| `train` | 30 timed optimiser steps (forward, loss, backward, clip, AdamW) on the GPU, plus CPU data time per sample and peak memory. Out-of-memory errors are caught and recorded. |
| `scaling` | One training step per configuration against the 4 GB limit: E 16 / 32 / 64, window 4 / 8 / 16, BEV 64² / 128² / 256², and an 82 m range. Errors are recorded per configuration. |
| `cache` | Online frozen encoder vs the Phase 3 feature cache: latency, feature difference and identical detections. |

**Optimisations applied** (details and before / after tables in
[experiments.md § Optimisation](../experiments.md#optimisation))
- **Fused camera → BEV aggregation.** The reference path bins the same lifted pixels into the grid five times:
  RGB, depth, depth mean, depth max and cues.
  - It is now one scatter for every mean channel, plus one for max z (`FusionDetector._camera_bev_fused`).
  - Kept switchable: `fusion.fused_aggregation`, which is automatically off for `reduce: max`.
  - Tests: `tests/unit/test_camera_bev_fused.py` (outputs and gradients).
- **Pre-filtered CPU rotated NMS.** The dense N × N GPU polygon IoU was launch-bound at about 5 ms whatever N was.
  - Now the IoU is computed only for pairs whose circumscribed circles overlap, on the CPU, after one transfer.
  - The suppression is identical for any threshold ≥ 0; the dense path is kept as `_rotated_nms_dense`.
  - Tests: `tests/unit/test_nms_equivalence.py`.
- The intersection code was refactored into one broadcastable core (`rotated_iou._intersection`). Dense and
  paired IoU therefore share the same arithmetic, and the dense output is bit-identical to the old one.

**Checked, no change needed**
- Evaluation already runs under `inference_mode`.
- Training logs detached scalars, so no graph is retained.
- The frozen ResNet runs under `no_grad`, outside the module tree.

**Evaluated, not adopted**
- **FP16 autocast:** 2× slower on a GPU without tensor cores.
- **Smaller or larger fusion settings:** no speed-up, lower AP.
- **The cached frozen encoder by default:** −2 ms, but it is invalid under image corruptions. It stays opt-in.

**Not run by design.** INT8 quantisation and TensorRT are optional, separate experiments. They would need a
check of operator compatibility (custom scatter / polygon code) and of numerical behaviour first.

**Reduced configuration.** The 80 m × 80 m scaling configuration (250 × 250 cells) crashed with a size mismatch:
250 is not divisible by the backbone stride. It was replaced by 81.92 m (256 × 256 cells), and the reason is
recorded in the scaling table. No configuration exceeded 4 GB.

## 4. Failure analysis

`scripts/failures_phase11.py` repeats the devkit's matching at score ≥ 0.3 for every val frame and assigns every
missed moderate car a cause: height, BEV localisation, heading or missed. It also labels every false positive as
near a real object or background. It then renders the worst frames and one frame per cause, with no hand-picking.

The numbers are in [experiments.md § Failure cases](../experiments.md#failure-cases). The dominant error is
vertical: boxes that are correct in BEV but placed too low or too high (see the gallery). This is consistent with
BEV AP being saturated (88 moderate) while 3D AP is 63.

## Tests

- **7 tests:** KITTI writer and devkit port, including two comparisons with the binary.
- **8 tests:** pre-filtered NMS on CPU and CUDA.
- **4 tests:** fused camera BEV.
- **Full suite:** 323 / 323 pass on CUDA (313 unit + 10 integration). On CPU, 316 pass and 7 are skipped
  because they need CUDA.

## Limitations

- **Single training runs.** Differences of 1–2 AP are within run-to-run variance. Only the Phase 10 robustness
  numbers carry confidence intervals, and those come from bootstrapping frames, not training seeds.
- **Car only.** Pedestrian and Cyclist were never trained (a 4 GB budget, 6-epoch protocol).
- **Different evaluators.** The robustness benchmark uses the Phase 10 evaluator on 500 frames; it was not re-run
  under the devkit.
- **Val, not test.** The KITTI test server was not used. All numbers are on our drive-aware val split, which is
  harder to compare with published val results that use the standard 3,712 / 3,769 split.
- **Shared-machine latency.** Inference latency is measured on WSL2. The p90 tail (up to 2.4× the median) includes
  scheduling noise.

## Commands

```bash
python scripts/build_kitti_devkit.py
bash scripts/run_phase11.sh                                   # STAGES="train eval bench profile report"
python scripts/evaluate_kitti.py --checkpoint checkpoints/p11_rd_nll_nb/latest.pt --validate
python scripts/profile_phase11.py stages --runs p11_rd_nll_nb --tag _optimized
python scripts/report_phase11.py p11_rd_nll_nb
python scripts/failures_phase11.py --name p11_rd_nll_nb --gif 24
pytest -q tests/unit/test_kitti_official.py tests/unit/test_nms_equivalence.py tests/unit/test_camera_bev_fused.py
```
