[README](../../README.md) · [Phase 2 →](./phase_02_kitti_geometry.md)

# Phase 1: Environment, foundations and GPU benchmark

| | |
|:-:|:-:|
| <img src="../../results/visualizations/phase_01/memory_vs_resolution.png" width="420"><br><sub>Peak VRAM vs BEV resolution (synthetic proxy)</sub> | <img src="../../results/visualizations/phase_01/coordinate_conventions.png" width="420"><br><sub>Coordinate conventions</sub> |

## Completed features

| Component | Location | What it does |
|---|---|---|
| Environment check | [scripts/check_environment.py](../../scripts/check_environment.py) | Reports OS, WSL, Python and venv, driver and max CUDA (`nvidia-smi`), torch/CUDA/cuDNN, compute capability, a **real kernel launch**, RAM, disk and imports of every required package. Writes JSON; exits non-zero on a missing package (or, with `--require-cuda`, on no CUDA) |
| GPU benchmark | [scripts/benchmark_gpu.py](../../scripts/benchmark_gpu.py) | Precision, AMP stability, and resolution/window/batch sweeps; derives a recommended config; writes JSON and plots |
| Synthetic BEV workload | [argus_bev/benchmark/workload.py](../../argus_bev/benchmark/workload.py) | Sizing proxy: conv stem → windowed cross-attention → MLP → head. Resolution, channels, batch size and window size are configurable |
| Windowed attention | [argus_bev/ops/windows.py](../../argus_bev/ops/windows.py) | Window partition/reverse, padding, multi-head cross-attention with key-validity masks; windows with no valid key return 0 instead of NaN. Will be reused for fusion |
| Configuration | [argus_bev/utils/config.py](../../argus_bev/utils/config.py), [configs/](../../configs/) | YAML with `_base_` inheritance, dotted overrides and validation; conservative 4 GB defaults |
| VRAM cap and OOM handling | [device.py](../../argus_bev/utils/device.py), [profiling.py](../../argus_bev/utils/profiling.py) | `set_per_process_memory_fraction` cap at the budget; an OOM is recorded as `status="oom"` and the cache freed, so the run doesn't crash |
| Reproducibility | [seed.py](../../argus_bev/utils/seed.py), [metadata.py](../../argus_bev/utils/metadata.py) | Seeds, deterministic algorithms (`warn_only`), worker seeding, git revision and environment metadata in every result |
| Geometry | [frames.py](../../argus_bev/geometry/frames.py), [bev_grid.py](../../argus_bev/geometry/bev_grid.py) | Rigid transforms, KITTI calibration chain, KITTI↔LiDAR boxes, corners, projection, BEV indexing |
| Frame specification | [docs/coordinate_frames.md](../../docs/coordinate_frames.md) | The conventions all later phases rely on |

## How the benchmark measures

- **Timing:** CUDA events around each call, with `torch.cuda.synchronize()` before and after.
  Warm-up iterations (3) are excluded, and the reported value is the mean of 10 iterations.
- **Memory:** `torch.cuda.reset_peak_memory_stats()` is called before each case, then
  `max_memory_allocated()` and `max_memory_reserved()` are read. *Reserved* includes the caching
  allocator's spare blocks, so it is the number to compare against the budget.
- **Budget:** the process is capped at 3200 MB (fraction 0.781 of 4096 MB). Going over raises a
  normal OOM instead of taking memory from the display.
- **Training step:** forward, backward and an Adam step, with `GradScaler` when AMP is on.
  Inference is a forward pass under `torch.inference_mode()`.

## Synthetic BEV workload

Two random BEV maps, a "LiDAR" map $L$ and a "camera" map $C$, each `B × 64 × H × W` over the
grid's metric extent. A validity mask $V$ marks the camera's forward wedge $|y| < x$. Then:

$$
X = \mathrm{Conv}^{2}(L), \qquad
X \leftarrow X + \mathrm{WinAttn}\big(\mathrm{GN}(X), \mathrm{GN}(C), V\big), \qquad
X \leftarrow X + \mathrm{MLP}(X), \qquad
Y = \mathrm{Conv}_{1\times1}(X)
$$

Windowed attention splits the grid into non-overlapping $w \times w$ windows. For a query $q$ in
window $\mathcal{W}$:

$$
\mathrm{WinAttn}(q) = \sum_{k \in \mathcal{W},\ V_k = 1} \mathrm{softmax}_k\left(\frac{q^{\top} k}{\sqrt{d}}\right) v_k
$$

If no cell in $\mathcal{W}$ is valid, the output is 0. Padded cells always count as invalid. The
number of attention scores is $N w^{2}$ for $N$ cells, against $N^{2}$ for global attention. At
0.32 m that is 3.4 M scores per head instead of 2.9 billion.

## Measured results (`results/benchmarks/phase_01_gpu_benchmark.json`)

**1. FP32 vs FP16.** Small CNN (4 × conv3×3 + BN + ReLU), forward + backward on `1 × C × 248 × 216`,
with cudnn.benchmark off. Turning cudnn.benchmark on changed latency by at most 11% (C=32 FP32,
11.2 → 10.1 ms) and by under 1% at C=64 and C=128.

| C | FP32 latency | Pure FP16 latency | AMP FP16 latency | FP32 peak alloc. | FP16 peak alloc. | AMP peak alloc. |
|---|---|---|---|---|---|---|
| 32 | **11.2 ms** | 28.9 ms | 28.7 ms | 96.7 MB | 63.0 MB | 69.7 MB |
| 64 | **19.3 ms** | 77.0 ms | 77.1 ms | 200.7 MB | 132.3 MB | 146.9 MB |
| 128 | **52.7 ms** | 319.1 ms | 318.6 ms | 384.4 MB | 251.5 MB | 279.9 MB |

FP16 convolutions work and all gradients were finite, but **FP16 is 2.6–6× slower than FP32 on
this GPU.** It saves only 27–35% of memory. FP32 at C=128 reaches about 3.6 TFLOP/s, near the
card's FP32 peak; FP16 reaches about 0.6 TFLOP/s. TU117 has no tensor cores, and cuDNN's FP16
kernels here are much slower than its FP32 ones. **Consequence: `runtime.amp` defaults to `false`.**

**2. Mixed-precision stability.** AMP FP16 + GradScaler vs FP32, 60 Adam steps on a learnable
synthetic task (matching a frozen random teacher), at a 0.64 m grid:

| Metric | Value |
|---|---|
| Forward relative error at identical weights | 7.2 × 10⁻⁴ |
| Loss, FP32 | 0.2141 → 0.005216 |
| Loss, AMP | 0.2141 → 0.005218 (0.02% difference) |
| Overflow-skipped steps | 0 |
| Verdict | **stable**: AMP works numerically if it is ever needed for memory |

**3. Memory and latency vs BEV resolution** (C=64, window 8, batch 1). Training columns are
peak reserved memory and step time; inference columns likewise.

| Resolution | Grid (W × H) | FP32 train | FP32 inference | AMP train | AMP inference |
|---|---|---|---|---|---|
| 1.28 m | 54 × 62 | 102 MB, 9.9 ms | 100 MB, 2.9 ms | 102 MB, 12.2 ms | 80 MB, 3.6 ms |
| 0.64 m | 108 × 124 | 166 MB, 11.2 ms | 128 MB, 4.9 ms | 130 MB, 27.6 ms | 108 MB, 10.1 ms |
| **0.32 m** | **216 × 248** | **498 MB, 38.5 ms** | **284 MB, 15.8 ms** | 346 MB, 97.6 ms | 212 MB, 37.5 ms |
| 0.16 m | 432 × 496 | 1716 MB, 151.6 ms | 896 MB, 61.1 ms | 1036 MB, 387.2 ms | 606 MB, 161.4 ms |
| 0.08 m ¹ | 864 × 992 | **OOM** at the 3200 MB cap | 2854 MB, 251.8 ms | **OOM** | 2102 MB, 588.2 ms |

¹ This was a separate limit probe (`results/benchmarks/phase_01_limit_probe_0.08m.json`), not part
of the default sweep. The OOMs were caught and recorded, and the run finished normally.

**4. Window size** (FP32, 0.32 m): w=4: 594 MB / 58.5 ms; **w=8: 498 MB / 38.8 ms**; w=16:
530 MB / 67.2 ms. Window 8 is both the fastest and the smallest of the three, which confirms
the default.

**5. Batch size** (FP32, 0.32 m, w=8): B=1: 498 MB / 38.6 ms; B=2: 922 MB / 77.8 ms. Memory and
time both scale about linearly, so B=1 with gradient accumulation loses nothing in throughput.

## Supported training configuration (derived from the measurements)

**Rule:** choose the finest resolution whose proxy training step needs at most 50% of the 3200 MB
budget *and* at most 150 ms. The other half of the budget is reserved for encoders the proxy
doesn't include. The output is:

| Setting | Value | Evidence |
|---|---|---|
| Precision | **FP32** (`runtime.amp: false`) | AMP is stable but 4.0× slower at C=64 |
| BEV resolution | **0.32 m → 216 × 248** | 498 MB, 38.5 ms per proxy training step. 0.16 m misses both limits (1716 MB, 151.6 ms) |
| BEV channels | 64 | |
| Batch size | 1, with `grad_accumulation_steps: 4` | memory and time are linear in batch size |
| Attention window | 8 × 8 cells (2.56 m) | fastest and smallest of 4 / 8 / 16 |
| cudnn.benchmark | off | 0.99× speed-up at C=64 (none), and keeps determinism |
| VRAM cap | 3200 MB | |
| DataLoader | `num_workers: 2`, `pin_memory: false` | 7.4 GB host RAM |

These settings bound the **BEV stages only.** Later phases measure the real model (pillar
encoder, frozen ResNet-18, all modalities) against the same budget before training starts.

## Plots (`results/visualizations/phase_01/`)

| File | Shows |
|---|---|
| `memory_vs_resolution.png` | Peak reserved VRAM and step time vs resolution for train and inference in FP32 and AMP, with the rule's thresholds and the recommended resolution |
| `precision_comparison.png` | FP32, pure FP16 and AMP latency and memory for C=32/64/128, with cudnn.benchmark off and on |
| `amp_stability.png` | Training-loss curves for FP32 and AMP, and the GradScaler loss scale |
| `coordinate_conventions.png` | Grid, axes, box corners, heading and cell indexing, drawn by the geometry library itself (synthetic box, labelled as such) |

No GIF is produced in this phase: nothing here changes over time or across an experiment in a
way an animation would show better than these plots.

## Commands

```bash
source scripts/activate_env.sh
python scripts/check_environment.py --require-cuda
python scripts/benchmark_gpu.py                            # full benchmark (CUDA)
python scripts/benchmark_gpu.py --device cpu --quick       # CPU fallback smoke run
python scripts/benchmark_gpu.py --no-plot --set "benchmark.resolutions=[0.08]" \
    "benchmark.cnn_channels=[64]" "benchmark.window_sizes=[8]" "benchmark.batch_sizes=[1]" \
    "benchmark.stability_steps=2" --output results/benchmarks/phase_01_limit_probe_0.08m.json
python scripts/visualize_conventions.py
pytest -q
```

Any config value can be overridden, for example `--set benchmark.channels=128 benchmark.window_size=16`.

## Output files

| File | Content |
|---|---|
| `results/environment/phase_01_environment.json` | system, driver, torch/CUDA, package versions, git revision |
| `results/benchmarks/phase_01_gpu_benchmark.json` | every measurement, the resolved config, the recommendation and run metadata |
| `results/benchmarks/phase_01_limit_probe_0.08m.json` | the 0.08 m limit probe (training OOM recorded) |
| `results/visualizations/phase_01/*.png` | the plots listed above |

## Tests

| File | Covers |
|---|---|
| `tests/unit/test_imports.py` | every project module and required third-party package imports |
| `tests/unit/test_config.py` | inheritance, overrides, validation, 4 GB defaults, benchmark resolutions dividing the grid |
| `tests/unit/test_windows.py` | partition/reverse, padding; one window equals global MHA; windows are independent; invalid and padded keys are ignored; an all-invalid window gives 0, not NaN; gradients |
| `tests/unit/test_workload.py` | CPU forward/backward, shapes, camera-wedge mask, invalid resolutions rejected |
| `tests/unit/test_profiling.py` | CPU timing, simulated OOM, VRAM cap turning over-allocation into a handled OOM (CUDA) |
| `tests/unit/test_frames.py`, `test_bev_grid.py`, `test_seed.py` | geometry conventions, grid indexing, seeding |
| `tests/integration/test_scripts_cpu.py` | `check_environment.py` and `benchmark_gpu.py --device cpu` end to end |

## Known limitations

- The benchmark workload is a **proxy.** It has no pillar scatter, no image backbone and no
  detection losses, so the real model will use more memory, which is why half the budget is
  kept back.
- The FP16 finding applies to this GPU (TU117, no tensor cores) and to cuDNN 9.10. On GPUs with
  tensor cores, AMP is usually faster, so the benchmark should be re-run on any other GPU.
- Latency varies by a few percent from run to run (C=64 FP32 measured 19.3 ms and 20.6 ms in two
  runs). Close calls, such as 0.16 m at 151.6 ms against the 150 ms limit, may flip between runs.
- The KITTI yaw conversion assumes the camera y axis is anti-parallel to LiDAR z (a small,
  documented approximation).
- The repository sits on a Windows-mounted drive (`/mnt/e`), so file I/O is slower than on the
  native WSL filesystem. This matters for dataset loading from Phase 2 on.
