# ARGUS-BEV

**Uncertainty-Aware Multimodal Transformer Fusion for Robust 3D Object Detection**

ARGUS-BEV is a lightweight, reproducible system for 3D object detection in Bird's-Eye-View (BEV).
It fuses LiDAR, RGB, stereo-derived depth and thermal IR, and a reliability estimate decides
how much each modality contributes. It is designed to train and run on a **4 GB GPU**
(GTX 1650 Ti) at batch size 1.

> **Status: Phase 6 (geometry-aware local cross-modal attention fusion) complete.** LiDAR BEV
> queries attend to RGB and stereo-depth keys in 4 × 4 BEV windows, compared against concat and
> fixed-weight fusion under identical conditions. All detectors use a reduced range and are
> evaluated with our KITTI-style protocol, not the official devkit. Every number in this README was
> measured on the hardware and data listed below with the scripts in this repository. Phase 1
> benchmark numbers come from a **synthetic proxy workload**, not from the detector.

---

## Implementation status

| Phase | Scope | Status |
|---|---|---|
| 1 | Environment, skeleton, config system, geometry, GPU benchmark | ✅ **complete**: 78/78 tests pass on CUDA; 76 pass + 2 skipped with the GPU hidden |
| 2 | KITTI dataset pipeline, calibration, LiDAR–camera geometry, stereo back-projection | ✅ **complete**: 122/122 tests pass; all 6 real-data validation gates pass |
| 3 | Stereo rectification check, SGBM + LR-consistency depth, frozen ResNet-18, depth CNN, feature cache | ✅ **complete**: 154/154 tests pass on CUDA; 152 pass + 2 skipped with the GPU hidden; 200/200 frames pass rectification |
| 4 | Pillarization, pillar encoder, BEV backbone, center head, rotated IoU/NMS, training, KITTI-style AP\|R40; LiDAR-only Car baseline | ✅ **complete**: 185/185 tests pass on CUDA; 182 pass + 3 skipped with the GPU hidden; **3D AP\|R40 (moderate, IoU 0.7) = 55.6 %** on the full drive-aware val split, reduced range |
| 5 | Common BEV grid, stereo-depth image→BEV lifting, mean/max aggregation with counts and masks, concat and fixed-weight fusion, presence masks; LiDAR vs +RGB vs +RGB+depth | ✅ **complete**: 198/198 tests pass; best variant (fixed-weight L+R+D) **3D mod. 57.3 %** vs 55.4 % LiDAR-only (single runs) |
| 6 | Geometry-aware local cross-modal attention (LiDAR queries, RGB/depth keys, 4×4 windows, relative-position bias, modality embeddings, masks, LiDAR fallback); controlled comparison vs concat / fixed weight | ✅ **complete**: 212/212 tests pass on CUDA; 208 pass + 4 skipped with the GPU hidden; attention **3D mod. 60.69 %** vs concat 60.02 % / fixed 58.65 % at 128×128 BEV (single runs; gaps not established) |
| 7+ | Thermal branch, reliability estimation, uncertainty head, corruption and sensor-dropout benchmark | ⏳ (defined one phase at a time) |

Later phases are a tentative plan and will be confirmed one phase at a time.

## Planned architecture

```
LiDAR ──────── Pillar encoder ───────────── LiDAR BEV ───────────┐
RGB ────────── Frozen ResNet-18 ── image→BEV (calibrated) ───────┤
Stereo depth ─ Lightweight CNN ─── Depth BEV ────────────────────┤
Thermal IR ─── Lightweight encoder ── thermal→BEV (calibrated) ──┤
                                                                 ▼
              Calibration-aware alignment + validity/visibility masks
                                  ▼
                    Reliability estimation network
                                  ▼
       Windowed cross-modal attention (LiDAR BEV as query, local windows)
                                  ▼
                       Residual LiDAR feature fusion
                                  ▼
          Center-based 3D head → boxes + class scores + uncertainty
```

Design rules: the 2D image encoders are frozen and their features cached; attention is never
global over the dense BEV grid; there are no custom CUDA ops (no `nvcc` is installed, so the
code is pure PyTorch); missing modalities are masked out, never filled with made-up data.

**Datasets.** KITTI provides LiDAR, RGB and stereo (depth is derived from stereo). KITTI has no
thermal camera, so the thermal branch uses a separate real thermal dataset with its own
calibration. KITTI frames are never paired with thermal frames from a different recording.
**Phase 1 needs no dataset.**

---

## Installation

The virtual environment lives **inside the repository** at `.venv/` and is git-ignored.

```bash
cd argus-bev
python3 -m venv .venv
source scripts/activate_env.sh        # activates .venv and clears ROS's PYTHONPATH (see below)
python -m pip install --upgrade pip setuptools wheel
# PyTorch from the official CUDA 12.8 wheel index (bundles the CUDA runtime; no toolkit needed)
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install --no-deps -e .
```

- **Downloads:** PyTorch is about 3 GB with its CUDA libraries. Open3D brings a large dependency
  tree of its own (Dash, Plotly, IPython).
- **Compatibility,** checked with `pip install --dry-run` before installing, and with `pip check`
  afterwards ("No broken requirements found"):
  - `open3d 0.20.0` and `psutil 7.2.2` resolve against numpy 2.2.6 and torch 2.10.0 with no
    downgrades.
  - The cu128 wheels need an NVIDIA driver that supports CUDA ≥ 12.8. This machine's driver,
    591.74, supports up to 13.1.
  - A standalone CUDA toolkit is **not** needed, and none is installed.
- **ROS 2 users:** if your shell sources ROS 2, `PYTHONPATH` holds ROS site-packages that take
  precedence over the venv. Always activate with `source scripts/activate_env.sh`, which unsets
  `PYTHONPATH`, and open a new shell to get ROS back. Both the test header and
  `check_environment.py` warn when this leak is present.

### Verify the installation

```bash
source scripts/activate_env.sh
python scripts/check_environment.py --require-cuda   # exits 1 if a package is missing or CUDA is unusable
pytest -q                                            # 78 tests, about 2.5 min
CUDA_VISIBLE_DEVICES="" pytest -q -rs                # CPU fallback: 76 pass, 2 GPU tests reported as skipped
python scripts/benchmark_gpu.py                      # about 1.5 min; writes JSON + plots
```

### Verified environment (`results/environment/phase_01_environment.json`)

| Component | Value |
|---|---|
| OS | Ubuntu 22.04.5 LTS on WSL2 (kernel 6.6.87.2-microsoft-standard-WSL2) |
| Python | 3.10.12 in `.venv` |
| NVIDIA driver | 591.74 (supports CUDA ≤ 13.1) |
| PyTorch / torchvision | 2.10.0+cu128 / 0.25.0+cu128, cuDNN 9.10.2 |
| GPU | GeForce GTX 1650 Ti (TU117), sm_75, 4096 MB, **no tensor cores** |
| Free VRAM before benchmark | 3289 MB (the GPU also drives the display) |
| CPU / RAM | 16 logical cores / 7.44 GB (WSL2) |
| Disk | 3028 GB free on `/mnt/e` |
| Key packages | numpy 2.2.6, opencv-python-headless 5.1.0, open3d 0.20.0, pyyaml 6.0.4, matplotlib 3.10.9, pytest 9.2.0, tqdm 4.70.1, pillow 12.3.0, imageio 2.38.0, psutil 7.2.2, scipy 1.15.3 |

---

## Dataset setup (KITTI 3D object detection)

KITTI is released under **CC BY-NC-SA 3.0** for non-commercial use. By downloading it you accept
the terms at <https://www.cvlibs.net/datasets/kitti/>. The data goes to `data/kitti/` and is
git-ignored. The two frame-000000 text files in `tests/fixtures/` are verbatim KITTI files, kept
as known calibration examples, with attribution.

```bash
source scripts/activate_env.sh
# Development subset (what this README's results use): full calibration and labels (~40 MB),
# the devkit frame-to-drive mapping, and the first 200 training frames of Velodyne + both
# colour cameras, fetched with HTTP range requests straight out of the official zips (~705 MB)
python scripts/download_kitti.py --subset 200
# Full benchmark (~53 GB of zips, ~110 GB with extraction); asks for confirmation
python scripts/download_kitti.py --full
# The 3 preceding stereo pairs of selected frames (consecutive sequences; used for the Phase 3 GIF)
python scripts/download_kitti.py --prev-frames 3 8 21 41 58 68
# LiDAR only, all 7,481 training frames (Phase 4; ~13.8 GB, ~23 min with 12 connections)
python scripts/download_kitti.py --subset 7481 --components velodyne --workers 12
# Fast-storage copy for training (camera-FOV points + calib + labels on the native WSL disk, ~2.1 GB)
python scripts/prepare_lidar_cache.py --dst ~/argus_data/kitti/object
ln -s ~/argus_data/kitti data/kitti_native
# Both colour cameras for all training frames, straight to the native disk (Phase 5; ~12.2 GB)
python scripts/download_kitti.py --root ~/argus_data/kitti --subset 7481 --components image_2 image_3 --workers 12
```

| Archive | Size | Subset mode |
|---|---|---|
| `data_object_calib.zip` | 0.03 GB | all 7,481 training + 7,518 testing files |
| `data_object_label_2.zip` | 0.01 GB | all 7,481 training labels |
| `devkit_object.zip` | 64 KB | `mapping/train_mapping.txt`, `train_rand.txt` only |
| `data_object_velodyne.zip` | 28.75 GB | 200 frames (379 MB); Phase 4: **all 7,481 training frames** (13.8 GB, `--components velodyne`) |
| `data_object_image_2.zip` | 12.57 GB | 200 frames, 166 MB transferred |
| `data_object_image_3.zip` | 12.00 GB | 200 frames, 159 MB transferred |
| `data_object_prev_2.zip` / `prev_3.zip` | 37.6 / 35.9 GB | the 3 preceding stereo pairs of 6 val frames (`--prev-frames`), 41 MB transferred |

Only archive members whose names match the expected KITTI paths are extracted (`argus_bev/utils/remote_zip.py`).

```
data/kitti/object/
  training/
    velodyne/NNNNNN.bin    float32 x 4 per point: x, y, z [m, LiDAR frame], reflectance
    image_2/NNNNNN.png     left colour camera (cam2), ~375 x 1242 RGB
    image_3/NNNNNN.png     right colour camera (cam3)
    calib/NNNNNN.txt       P0..P3, R0_rect, Tr_velo_to_cam, Tr_imu_to_velo
    label_2/NNNNNN.txt     type trunc occl alpha  bbox(4)  h w l  x y z  r_y   (camera frame)
    prev_2/, prev_3/       NNNNNN_01..03.png: left/right images at t-1..t-3 (same calibration)
  testing/                 same without label_2
  devkit/mapping/          train_mapping.txt (raw drive per line), train_rand.txt (permutation)
configs/splits/
  kitti_drive_seed42_{train,val}.txt   deterministic drive-aware split (committed)
```

**Splits.** `make_split` groups frames by their raw drive, using the devkit mapping, and assigns
whole drives to train or val with a seeded shuffle. This stops near-duplicate frames from the
same drive appearing on both sides. With seed 42 and a requested val fraction of 0.5, the result
is 3,667 train / 3,814 val frames from 55 / 86 drives, with **0 drives in both**. This is *not*
the widely used 3,712 / 3,769 split from the literature. Any split list can be loaded with
`read_split_file` instead. A seeded per-frame split is also available when no grouping is wanted.

---

## Phase 1: Environment, foundations and GPU benchmark

### Completed features

| Component | Location | What it does |
|---|---|---|
| Environment check | [scripts/check_environment.py](scripts/check_environment.py) | Reports OS, WSL, Python and venv, driver and max CUDA (`nvidia-smi`), torch/CUDA/cuDNN, compute capability, a **real kernel launch**, RAM, disk and imports of every required package. Writes JSON; exits non-zero on a missing package (or, with `--require-cuda`, on no CUDA) |
| GPU benchmark | [scripts/benchmark_gpu.py](scripts/benchmark_gpu.py) | Precision, AMP stability, and resolution/window/batch sweeps; derives a recommended config; writes JSON and plots |
| Synthetic BEV workload | [argus_bev/benchmark/workload.py](argus_bev/benchmark/workload.py) | Sizing proxy: conv stem → windowed cross-attention → MLP → head. Resolution, channels, batch size and window size are configurable |
| Windowed attention | [argus_bev/ops/windows.py](argus_bev/ops/windows.py) | Window partition/reverse, padding, multi-head cross-attention with key-validity masks; windows with no valid key return 0 instead of NaN. Will be reused for fusion |
| Configuration | [argus_bev/utils/config.py](argus_bev/utils/config.py), [configs/](configs/) | YAML with `_base_` inheritance, dotted overrides and validation; conservative 4 GB defaults |
| VRAM cap and OOM handling | [device.py](argus_bev/utils/device.py), [profiling.py](argus_bev/utils/profiling.py) | `set_per_process_memory_fraction` cap at the budget; an OOM is recorded as `status="oom"` and the cache freed, so the run doesn't crash |
| Reproducibility | [seed.py](argus_bev/utils/seed.py), [metadata.py](argus_bev/utils/metadata.py) | Seeds, deterministic algorithms (`warn_only`), worker seeding, git revision and environment metadata in every result |
| Geometry | [frames.py](argus_bev/geometry/frames.py), [bev_grid.py](argus_bev/geometry/bev_grid.py) | Rigid transforms, KITTI calibration chain, KITTI↔LiDAR boxes, corners, projection, BEV indexing |
| Frame specification | [docs/coordinate_frames.md](docs/coordinate_frames.md) | The conventions all later phases rely on |

### How the benchmark measures

- **Timing:** CUDA events around each call, with `torch.cuda.synchronize()` before and after.
  Warm-up iterations (3) are excluded, and the reported value is the mean of 10 iterations.
- **Memory:** `torch.cuda.reset_peak_memory_stats()` is called before each case, then
  `max_memory_allocated()` and `max_memory_reserved()` are read. *Reserved* includes the caching
  allocator's spare blocks, so it is the number to compare against the budget.
- **Budget:** the process is capped at 3200 MB (fraction 0.781 of 4096 MB). Going over raises a
  normal OOM instead of taking memory from the display.
- **Training step:** forward, backward and an Adam step, with `GradScaler` when AMP is on.
  Inference is a forward pass under `torch.inference_mode()`.

### Synthetic BEV workload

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

### Measured results (`results/benchmarks/phase_01_gpu_benchmark.json`)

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

### Supported training configuration (derived from the measurements)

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

### Plots (`results/visualizations/phase_01/`)

| File | Shows |
|---|---|
| `memory_vs_resolution.png` | Peak reserved VRAM and step time vs resolution for train and inference in FP32 and AMP, with the rule's thresholds and the recommended resolution |
| `precision_comparison.png` | FP32, pure FP16 and AMP latency and memory for C=32/64/128, with cudnn.benchmark off and on |
| `amp_stability.png` | Training-loss curves for FP32 and AMP, and the GradScaler loss scale |
| `coordinate_conventions.png` | Grid, axes, box corners, heading and cell indexing, drawn by the geometry library itself (synthetic box, labelled as such) |

No GIF is produced in this phase: nothing here changes over time or across an experiment in a
way an animation would show better than these plots.

### Commands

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

### Output files

| File | Content |
|---|---|
| `results/environment/phase_01_environment.json` | system, driver, torch/CUDA, package versions, git revision |
| `results/benchmarks/phase_01_gpu_benchmark.json` | every measurement, the resolved config, the recommendation and run metadata |
| `results/benchmarks/phase_01_limit_probe_0.08m.json` | the 0.08 m limit probe (training OOM recorded) |
| `results/visualizations/phase_01/*.png` | the plots listed above |

### Tests

| File | Covers |
|---|---|
| `tests/unit/test_imports.py` | every project module and required third-party package imports |
| `tests/unit/test_config.py` | inheritance, overrides, validation, 4 GB defaults, benchmark resolutions dividing the grid |
| `tests/unit/test_windows.py` | partition/reverse, padding; one window equals global MHA; windows are independent; invalid and padded keys are ignored; an all-invalid window gives 0, not NaN; gradients |
| `tests/unit/test_workload.py` | CPU forward/backward, shapes, camera-wedge mask, invalid resolutions rejected |
| `tests/unit/test_profiling.py` | CPU timing, simulated OOM, VRAM cap turning over-allocation into a handled OOM (CUDA) |
| `tests/unit/test_frames.py`, `test_bev_grid.py`, `test_seed.py` | geometry conventions, grid indexing, seeding |
| `tests/integration/test_scripts_cpu.py` | `check_environment.py` and `benchmark_gpu.py --device cpu` end to end |

### Known limitations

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

---

## Phase 2: KITTI dataset pipeline and LiDAR–camera geometry

### Completed features

| Component | Location | What it does |
|---|---|---|
| Dataset | [argus_bev/datasets/kitti.py](argus_bev/datasets/kitti.py) | Discovery per modality; **lazy** `KittiFrame` (each file read on first access, then cached); Velodyne/image/calibration/label readers; frame validation; drive-aware and random seeded splits; `KittiObjectDataset` reporting frames that are missing modalities instead of filling them |
| Calibration | [argus_bev/calibration/kitti.py](argus_bev/calibration/kitti.py) | Strict parser (key, count and finiteness checks); `T_rect_from_lidar`, `K`, camera offsets t_i, camera centres in the LiDAR frame, stereo baseline; 10 plausibility checks |
| Transforms | [argus_bev/geometry/transforms.py](argus_bev/geometry/transforms.py) | Rotations, composition, rigidity checks, exact rigid inverse, point transforms (any batch shape, empty inputs) |
| Projection | [argus_bev/geometry/projection.py](argus_bev/geometry/projection.py) | `P = K[I\|t]` decomposition, LiDAR→image with in-front and in-view masks, exact back-projection, depth maps → points, disparity → depth |
| Boxes | [argus_bev/geometry/boxes.py](argus_bev/geometry/boxes.py) | KITTI↔LiDAR boxes, corners (LiDAR, plus the independent KITTI-devkit camera-frame definition), points in boxes, box projection, 2D IoU |
| Stereo | [argus_bev/depth/stereo.py](argus_bev/depth/stereo.py) | OpenCV SGBM disparity (no learned weights) |
| BEV raster | [argus_bev/geometry/bev_grid.py](argus_bev/geometry/bev_grid.py) | `rasterize_points`: point count and max height per cell |
| Visualization | [argus_bev/visualization/kitti.py](argus_bev/visualization/kitti.py) | LiDAR on image, box wireframes, BEV, 3D point cloud, sensor-frame diagram, GIF panels |
| Download | [scripts/download_kitti.py](scripts/download_kitti.py) | Subset via HTTP range requests, or full download with resume |
| Validation | [scripts/validate_kitti.py](scripts/validate_kitti.py) | Six gates on real data, each with a negative control |

### Transformation equations (full derivation: [docs/coordinate_frames.md](docs/coordinate_frames.md))

LiDAR → camera i pixel (KITTI rectified cameras, P_i = K [I | t_i] with p₄ = K t_i):

$$
\mathbf{p}_{rect} = R0_{rect} \cdot Tr_{velo \to cam} \cdot \mathbf{p}_{lidar}, \qquad
w \begin{bmatrix} u \cr v \cr 1 \end{bmatrix} = K \mathbf{p}_{rect} + p_{4}, \qquad w = Z_{rect} + p_{4,z}
$$

Camera → LiDAR and pixel back-projection (the exact inverses):

$$
\mathbf{p}_{lidar} = T_{rect \leftarrow lidar}^{-1} \mathbf{p}_{rect}, \qquad
\mathbf{p}_{rect} = K^{-1} \left( w \begin{bmatrix} u \cr v \cr 1 \end{bmatrix} - p_{4} \right)
$$

Stereo depth from cameras 2 and 3:

$$
b = t_{2,x} - t_{3,x}, \qquad Z = \frac{f_{x} b}{d}, \qquad d = u_{2} - u_{3}
$$

Label box `(x, y, z, h, w, l, r_y)` (camera frame, bottom centre) → LiDAR box `(x, y, z, l, w, h, yaw)`
(geometric centre):

$$
\mathbf{c}_{lidar} = T_{rect \leftarrow lidar}^{-1} \left( x, \enspace y - \frac{h}{2}, \enspace z \right)^{\top}, \qquad
\mathrm{yaw} = \mathrm{wrap}_{[-\pi, \pi)} \left( -r_{y} - \frac{\pi}{2} \right)
$$

Conventions:
- **Pixels:** integer (u, v) is a pixel centre.
- **Projection validity:** a point projects only if w > 0.1 m.
- **BEV tensors:** laid out `[C, iy, ix]` on the 216 × 248 grid. Plots show x pointing up and y
  pointing left, as seen from above.

### Validation on real KITTI data (`results/kitti/phase_02_validation.json`)

Each gate has a **negative control**: a deliberately wrong variant that must score clearly worse.
This shows the metric can detect a geometry error rather than passing everything.

| Gate | Data | Result | Negative control | Pass rule |
|---|---|---|---|---|
| Discovery | 200 downloaded frames | 200 complete, 0 errors, 0 non-finite points; 101–127 k points per frame (median 121 k); 4 image sizes from 370 × 1224 to 376 × 1241 | — | no errors |
| Calibration | **all 7,481** training files | 7,481 valid. Axes deviate 0.62–0.85° from nominal; baseline 0.532–0.536 m; f_x 707.0–721.5 px; LiDAR→cam translation 0.27–0.34 m | — | every check passes |
| 2D/3D labels | **all** training labels: fully visible, untruncated, z > 2 m | Car (n = 11,219): median IoU **0.990**, p10 0.984. Cyclist (932): 0.979. Pedestrian (2,476): 0.698 ¹ | projecting with P3 instead of P2: Car 0.630, Cyclist 0.346, Pedestrian 0.219 | Car median ≥ 0.80 and ≥ 0.15 above control |
| LiDAR in boxes | 367 Cars (occlusion ≤ 1, truncation ≤ 0.3, < 40 m) in the 200 frames | **99.5 %** contain ≥ 5 points; median 179 points | box shifted one width sideways: median 19 points | ≥ 95 % and above control |
| Stereo vs LiDAR | 20 frames, 3–40 m, outlier = > 10 % relative depth error | median relative error **1.3 %**; outliers 9.0 % (per-frame median) / 10.0 % (pooled mean) at the KITTI calibration | adding ±1° to the extrinsics raises pooled outliers to 13.8–15.9 % (roll), 13.4–15.2 % (yaw) and 44.1–50.4 % (pitch) | minimum within ±0.2° of zero |
| Splits | all 7,481 frames | 3,667 / 3,814 frames, 55 / 86 drives, 0 shared drives, identical on re-run | — | disjoint drives, deterministic |

¹ Pedestrian IoU is lower for a structural reason: annotators draw 2D boxes around limbs, while
the 3D boxes are torso-tight cuboids. The P3 control shows the metric still separates correct
from incorrect projection.

**Alignment residual.** The discrete sweep (0.1° steps) has its minimum at +0.1° on every axis.
A parabola fitted around the minimum puts it at **+0.11° (roll), +0.09° (pitch) and +0.13° (yaw)**
(`parabola_min_deg` in the JSON). Correcting by these would lower the pooled outlier rate only
from 10.04 % to 9.89–9.95 %. A finer run over 40 frames in 0.02° steps
(`python scripts/validate_kitti.py --stereo-frames 40 --max-deg 0.3 --step-deg 0.02`) gave
+0.12°, +0.09° and +0.15°. A convention error (swapped axes, a wrong sign, an inverted
transform) would move the optimum by degrees, or break alignment entirely, so this result
confirms the pipeline. The residual of about 0.1° is consistent with KITTI's calibration accuracy
or a small SGBM bias. It is recorded, not corrected.

### Visualizations (`results/visualizations/phase_02/`)

| File | Shows |
|---|---|
| `lidar_on_image_000095.png` | LiDAR points (coloured by depth) projected into **both** colour cameras, with all 15 ground-truth 3D boxes projected by P2 and P3 |
| `pointcloud_boxes_000095.png` | 3D point cloud with ground-truth boxes; points inside each box drawn in its colour; top view |
| `bev_occupancy_000095.png` | BEV point count and max height on the 0.32 m config grid, with boxes and the camera-2 field of view |
| `sensor_frames_000095.png` | LiDAR origin and all four camera centres and axes, placed by the real calibration (top and side views) |
| `stereo_depth_000095.png` | SGBM disparity; stereo vs LiDAR depth (median error 1.4 %); stereo back-projected into the LiDAR frame overlaid on LiDAR in BEV |
| `kitti_frames.gif` | 30 frames: image with LiDAR and boxes, alongside BEV. The object benchmark's frames are **not** consecutive in time, so this steps through the dataset, not a drive |
| `alignment_perturbation.gif` | One frame with a −2°…+2° yaw error added to the extrinsics: the LiDAR visibly slides off the scene while the boxes (true calibration) stay put |
| `alignment_extrinsic_sweep.png` | Stereo/LiDAR outlier rate vs added roll, pitch and yaw |
| `label_2d3d_consistency.png` | IoU histograms per class, P2 against the P3 control |
| `calibration_statistics.png` | Axis deviation, baseline and f_x across all 7,481 calibration files |

### Commands

```bash
source scripts/activate_env.sh
python scripts/download_kitti.py --subset 200   # ~11 min on this machine (much of it writing 22k small files to /mnt/e)
python scripts/validate_kitti.py                # ~5 min; exits 1 if any gate fails
python scripts/visualize_kitti.py               # ~1 min; --frame NNNNNN --gif-frames N to change
pytest -q                                       # 122 tests, ~4 min
```

### Tests

| File | Covers |
|---|---|
| `tests/unit/test_transforms.py` | rotation direction, rigid inverse (and rejecting non-rigid and reflection matrices), composition order, chain round trip, extra columns, empty inputs |
| `tests/unit/test_projection.py` | **hand-computed** projection with frame-000000 P2; P = K[I\|t] decomposition and baseline; stereo disparity = f_x b / Z; back-projection inverse; **pixel → LiDAR → pixel** with the real calibration; LiDAR axis directions and units; points behind the camera; empty clouds; pixel-centre bounds; invalid disparity |
| `tests/unit/test_boxes.py` | camera↔LiDAR round trip (tilted and real rigs); **devkit corners equal LiDAR corners** index by index; real-rig approximation < 5 cm; the frame-000000 pedestrian; heading convention; corner geometry and winding; points in boxes (rotated, margin, empty); 2D IoU against the annotated box |
| `tests/unit/test_calibration_kitti.py` | parsing the real file; validation passes; camera positions (cam2 left of cam0, ~0.27 m ahead of the LiDAR); malformed, missing and NaN entries; six kinds of deliberate corruption, each detected |
| `tests/unit/test_kitti_dataset.py` | discovery, missing-modality reporting, **lazy loading** (corrupt file not read until accessed), RGB channel order, label parsing with DontCare and scores, empty and odd-sized or NaN point clouds, frame validation, testing split, deterministic random and drive-grouped splits, split files, drive mapping |
| `tests/unit/test_visualization_kitti.py` | every plotting function on a synthetic frame |
| `tests/integration/test_kitti_real.py` | real frames: validation, a plausible number of in-view points, boxes containing points, stereo/LiDAR median error < 5 % (skipped without data) |

### Known limitations

- Results use the **200-frame subset** for checks that need Velodyne or images. Calibration and
  2D/3D label checks cover all 7,481 frames. Training will need `--full`.
- The yaw conversion assumes camera y is anti-parallel to LiDAR z. The resulting error is under
  5 cm at the corners on KITTI's real rig.
- Stereo depth uses Z = f_x b / d and ignores the ~5 mm p₄,z and the ~2 mm Δt_z between cameras 2
  and 3. SGBM fails on textureless and occluded regions (81 % valid pixels on frame 000095), and
  the invalid pixels are masked, not filled.
- About a 0.1° extrinsic residual remains (see above). It is not corrected.
- The drive-aware split differs from the 3,712 / 3,769 split used in most KITTI papers, so
  numbers from it are not directly comparable to published results.
- Writing tens of thousands of small files to the Windows-mounted drive is slow (about 25 ms per
  file).

---

## Phase 3: RGB and stereo-depth feature extraction

### Completed features

| Component | Location | What it does |
|---|---|---|
| Stereo depth | [argus_bev/depth/stereo.py](argus_bev/depth/stereo.py) | SGBM disparity; right-image disparity from the mirrored pair; left-right consistency check; Z = f_x b / d with f_x and b from the (resized) P2/P3; range clipping; validity mask with a **reason code** per pixel; heuristic confidence; border padding option; rectification validation |
| Resizing with intrinsics | [geometry/projection.py](argus_bev/geometry/projection.py) `resize_projection`, [features/preprocess.py](argus_bev/features/preprocess.py) | Every resize updates P with P′ = S P; depth and masks are resampled with pixel-centre nearest neighbour, never blended across edges |
| RGB encoder | [models/encoders/rgb.py](argus_bev/models/encoders/rgb.py) | torchvision ResNet-18, ImageNet weights (46.8 MB, hash-checked, in `checkpoints/pretrained/`), multi-scale output (layer2 stride 8, layer3 stride 16), **frozen by default**: no gradients, and BatchNorm stays in eval mode even if `.train()` is called |
| Depth encoder | [models/encoders/depth.py](argus_bev/models/encoders/depth.py) | Trainable 4-block CNN, 16/32/32 channels, stride 8 (aligned with RGB layer2), 23,696 parameters. Inputs: min_depth / Z, validity, confidence |
| Feature cache | [features/cache.py](argus_bev/features/cache.py), [features/pipeline.py](argus_bev/features/pipeline.py) | One `.npz` per frame (atomic writes); the manifest pins a hash of the config, encoder weights and library versions; stale or inconsistent caches are refused |
| Scripts | `cache_features.py`, `evaluate_stereo.py`, `benchmark_features.py`, `visualize_features.py` | Caching; rectification and stereo-vs-LiDAR evaluation; timing and memory; figures and GIF |

### Algorithms

**Rectification validation.** The calibration must give identical K for cameras 2 and 3, and their
offsets must differ only along x (Phase 2 checks). On the images, ORB features are matched between
left and right with a ratio test (0.75). Three conditions must hold:
- The median vertical offset |v_L − v_R| is below 0.5 px, i.e. epipolar lines are image rows.
- The median disparity u_L − u_R is positive.
- Fewer than 5% of matches have a disparity below −1 px.

A first version required 95% of matches to have *positive* disparity. On real data it failed 23
frames even though their median |dv| was 0.0 px: distant points have disparity ≈ 0, and keypoint
quantisation scatters them on both sides of zero. With the cameras swapped, 80–96% of matches are
below −1 px, so the corrected rule still catches a swap (covered by a test).

**Stereo depth.** For each pixel u of the left image:

$$
d_{L}(u) = \mathrm{SGBM}(I_{L}, I_{R}), \qquad
r(u) = \left| d_{L}(u) - d_{R}\big(u - d_{L}(u)\big) \right|, \qquad
Z(u) = \frac{f_{x} b}{d_{L}(u)}, \qquad b = t_{2,x} - t_{3,x}
$$

- **SGBM settings:** semi-global matching, 3-way mode, 128 disparities, block size 5, uniqueness
  ratio 10, speckle filter 100 px / 2. These are fixed in `configs/features/kitti.yaml` and were
  never tuned against LiDAR.
- **Right disparity d_R:** computed by running SGBM on the horizontally mirrored pair (right image
  as the "left" input), so no opencv-contrib dependency is needed.
- **Validity:** a pixel is valid only if all of the following hold:
  1. SGBM found a match (d > 0).
  2. The left-right residual r(u) ≤ 1 px.
  3. 2 m ≤ Z ≤ 80 m. Out-of-range depths are invalidated, not clamped.
- **Reason codes:** every invalid pixel keeps one: no match, LR-inconsistent or out of range.
- **Confidence:** 1 − 0.5 · r/1 px on valid pixels, 0 elsewhere. It's a heuristic, not a
  calibrated probability.

**Border padding.** OpenCV's SGBM returns nothing for the first 128 columns of its input. In the
mirrored right pass, that dead band lands on the right edge of the image. Without a fix, the
LR check then rejects valid left pixels near the right border, because it finds no partner value.
I found this as an orange LR-rejected band in the validity mask. `border_padding` prepends 128
black columns before SGBM and crops them afterwards:

| Setting | Behaviour | Val coverage | Median AbsRel | Mean AbsRel |
|---|---|---|---|---|
| `none` | no padding | 77.8 % | 1.32 % | 4.61 % |
| **`right`** (default) | pad the right pass only: fixes the LR artifact | **81.1 %** | **1.38 %** | **4.95 %** |
| `both` | also pad the left pass: recovers the left border band | 85.2 % | 1.44 % | 5.14 % |

The left pass is padded only together with the LR check. Pixels whose true match lies outside the
right image match into the black band, and only the LR check reliably rejects them (tested: for
u < d the valid fraction is < 5%). Over 40 val frames, padding leaves the error on interior
pixels unchanged (median 1.31% vs 1.32%). The higher overall error comes entirely from the
recovered border pixels, which are harder to match: median 3.1–3.6% vs 1.3%.

**Resizing and intrinsics.** Integer pixel coordinates are pixel *centres*, so resizing
W → W′ (s_x = W′/W) maps u′ + ½ = s_x(u + ½). The projection matrix is updated as:

$$
S = \begin{bmatrix} s_{x} & 0 & \frac{s_{x}-1}{2} \cr 0 & s_{y} & \frac{s_{y}-1}{2} \cr 0 & 0 & 1 \end{bmatrix}, \qquad P' = S P
$$

This updates f_x, f_y, c_x, c_y and p₄ together, and leaves the camera offsets and the baseline
unchanged. Disparities scale with s_x exactly as f_x does, so Z = f_x b / d holds at any
resolution. Tested two ways:
- A Gaussian blob resized with `cv2.resize` lands within 0.05 px of S·(u, v), for shrinking and
  for enlarging.
- Half-resolution matching reproduces the full-resolution depth to within 3%.

**Depth encoder input** (B × 3 × H × W): [min_depth / Z, valid, confidence], all zero on invalid
pixels. Inverse depth matches stereo's roughly uniform error in disparity (∝ 1/Z) and needs no
maximum-depth normaliser.

**What is cached, and why.** Per frame (192 × 624 network input):
- frozen ResNet-18 features: layer2 (128 × 24 × 78, fp16) and layer3 (256 × 12 × 39, fp16);
- stereo depth (fp16), confidence (fp16) and reason codes (uint8), where validity is
  `invalid_reason == 0`;
- the resized P2 and the original image size.

The **depth CNN's outputs are not cached**. The network is trainable and starts from random
weights, so cached outputs would be meaningless now and stale after the first training step. The
expensive part of the depth path is SGBM, at about 100 ms per frame, and its output is cached.

### Leakage controls and terminology

- **Stereo depth is an estimate, not ground truth.** LiDAR projected into camera 2 is a separate
  *sparse reference* (about 5% of pixels). It isn't ground truth either: it comes from a different
  viewpoint and time, and carries the ~0.1° calibration residual from Phase 2.
- **LiDAR is used only by `evaluate_stereo.py`, for measurement.** It never enters the cache or
  any model input, and no stereo parameter was fitted to it.
- **Metrics are reported per split** (train / val). Their agreement (val median AbsRel 1.38% vs
  train 1.40%) is consistent with nothing having been tuned on either split.
- **Split membership is stored per cached frame** in the manifest, so later training code can
  enforce the split.

### Measured results

**Rectification** (`results/features/phase_03_stereo_eval.json`): **200/200 frames pass**.
- Median |dv| is 0.0 px on every frame, with a mean signed dv of −0.006 px.
- The median disparity is at least +2.5 px on every frame.
- Matches below −1 px: at most 3.5% on any frame (limit 5%).

**Stereo vs LiDAR reference.** All 200 frames, depth range 2–80 m, metrics on LiDAR points that
have a valid stereo depth:

| Variant | Split | Coverage | AbsRel median | AbsRel mean | RMSE | Within 5 % | Within 10 % | CPU time |
|---|---|---|---|---|---|---|---|---|
| **full res, LR check, right padding (default)** | val | **81.1 %** | **1.38 %** | **4.95 %** | **3.56 m** | **81.9 %** | **90.9 %** | 108 ms |
| | train | 81.7 % | 1.40 % | 4.85 % | 3.73 m | 81.1 % | 90.7 % | |
| full res, no LR check | val | 85.3 % | 1.45 % | 5.95 % | 3.99 m | 80.1 % | 89.3 % | 40 ms |
| half res, LR check, right padding | val | 76.3 % | 1.91 % | 5.98 % | 3.83 m | 76.8 % | 88.5 % | 24 ms |

Effect of each choice:
- **LR check:** lowers the mean error (5.95% → 4.95%) and the RMSE (3.99 → 3.56 m), for 4 points
  of coverage.
- **Half resolution:** 4.5× faster, at the cost of accuracy.

**Error grows with distance** (default, val):

| Distance | Coverage | Median AbsRel |
|---|---|---|
| 2–10 m | 78.9 % | 0.78 % |
| 10–20 m | 82.6 % | 1.50 % |
| 20–40 m | 82.5 % | 3.93 % |
| 40–80 m | 81.8 % | 8.18 % |

This is expected. A fixed disparity error δd gives a relative depth error δZ/Z = Z δd / (f_x b),
so the relative error grows linearly with Z.

**Mean pixel fractions (default, val):** 69.4% valid, 20.6% no SGBM match (including the left
128-column band), 5.4% LR-inconsistent, 4.6% outside 2–80 m (mostly sky).

**Timings and memory** (`results/benchmarks/phase_03_feature_benchmark.json`, GTX 1650 Ti; CPU
timings exclude the first frame):

| Stage | Time | Peak GPU memory |
|---|---|---|
| Stereo, full res, LR check (SGBM 42 + LR pass 78 + conversion 3 ms) | 124 ms | — |
| Stereo, full res, no LR check | 42 ms | — |
| Stereo, half res, LR check / no LR check | 24 / 10 ms | — |
| ResNet-18, 192 × 624, FP32 (incl. copy to CPU) | **5.7 ms** | **27.7 MB** allocated / 48 MB reserved |
| ResNet-18, 384 × 1248, FP32 | 13.8 ms | 77.5 MB / 104 MB |
| ResNet-18, AMP FP16 (192 × 624 / 384 × 1248) | 16.2 / 57.7 ms | 21.3 / 53.2 MB |
| Depth CNN forward + backward (192 × 624 / 384 × 1248) | 4.3 / 7.2 ms | — |

- **AMP is again 3–4× slower than FP32** on this GPU, consistent with Phase 1, so the encoder runs
  in FP32.
- **Inside the caching loop** the RGB step measures a 24 ms median (p95 99 ms). That figure also
  includes the host-to-device copy and competes with the multithreaded SGBM for CPU time. The
  first frame takes 3.9 s (cuDNN start-up).
- **Whole caching run:** 200 frames in 61.6 s (≈ 0.31 s per frame: reading 113 ms, stereo 100 ms,
  RGB 24 ms, writing 34 ms; medians). Peak GPU memory was 27.7 MB allocated / 48 MB reserved.
- **Disk:** 1.26 MB per frame. By array: layer2 468 KB, layer3 234 KB, depth 234 KB, confidence
  234 KB, reason codes 117 KB. That's 252 MB for the 200 frames, **projected 9.2 GB for all 7,481
  training frames**.

### Visualizations (`results/visualizations/phase_03/`)

| File | Shows |
|---|---|
| `stereo_pair_000008.png` | Left and right images, image rows as epipolar lines, and the 40 best ORB matches (median \|dv\| = 0.00 px) |
| `stereo_maps_000008.png` | Disparity; depth (black = invalid); validity mask coloured by reason, with percentages; confidence |
| `stereo_pointcloud_000008.png` | Stereo depth back-projected to 3D in the LiDAR frame, coloured by depth; top view with LiDAR overlaid as a reference |
| `rgb_activations_000008.png` | Frozen ResNet-18 layer2 and layer3: L2-norm heat map over the image, and the three highest-variance channels |
| `depth_sequence.gif` | 24 frames: 6 sequences × 4 **consecutive** stereo pairs (t−3 … t, from `prev_2`/`prev_3`); image, depth and invalid-reason mask |
| `stereo_error_vs_distance.png` | Median AbsRel and coverage vs distance for every variant, train and val |
| `rectification_vertical_residual.png` | Median \|v_L − v_R\| for all 200 frames |
| `feature_benchmark.png` | Stereo stage timings, RGB encoder latency and peak memory |

### Commands

```bash
source scripts/activate_env.sh
python scripts/download_kitti.py --prev-frames 3 8 21 41 58 68   # consecutive pairs for the GIF (~41 MB)
python scripts/cache_features.py --split all       # ~62 s for 200 frames; downloads ResNet-18 weights once (46.8 MB)
python scripts/evaluate_stereo.py                  # ~5 min; rectification + stereo vs LiDAR, per split; exits 1 if a frame fails rectification
python scripts/benchmark_features.py               # ~1 min; timings, peak GPU memory, disk usage
python scripts/visualize_features.py --frame 000008
pytest -q                                          # 154 tests, ~3.5 min
# Options:
python scripts/cache_features.py --set features.image_hw=[384,1248] features.cache_dir=data/cache/features/kitti_384x1248   # full resolution
python scripts/cache_features.py --set stereo.scale=0.5        # half-resolution matching (4.5x faster, less accurate)
python scripts/cache_features.py --device cpu --no-pretrained --limit 2   # CPU / offline smoke run
```

### Output files

| File | Content |
|---|---|
| `data/cache/features/kitti_rgb_stereo_192x624/` | `manifest.json` (spec, hash, layout, per-frame split) and one `NNNNNN.npz` per frame (git-ignored) |
| `results/features/phase_03_cache_run.json` | Caching run: per-stage timings, peak GPU memory, disk usage |
| `results/features/phase_03_stereo_eval.json` | Rectification per frame; stereo metrics per variant, split and distance bin |
| `results/benchmarks/phase_03_feature_benchmark.json` | Stereo, RGB and depth-CNN timings, peak memory, cache disk usage per array |
| `checkpoints/pretrained/resnet18-f37072fd.pth` | ImageNet weights (git-ignored) |

### Tests

| File | Covers |
|---|---|
| `tests/unit/test_stereo.py` | Z = f_x b / d numerics; invalid, zero, negative and NaN disparities; SGBM recovers a known disparity (± 0.25 px); right disparity; LR residual; end-to-end depth; **half resolution with a scaled f_x gives the same depth**; range clipping; LR rejection; border-padding artifact and out-of-view rejection; rectification check catches a 3-row shift and swapped cameras |
| `tests/unit/test_resize_intrinsics.py` | **S matches `cv2.resize` pixel positions** (3 size pairs); P′ = S P equals projecting then resizing; offsets, baseline and f_x/f_y after a resize; nearest-neighbour depth never blends across edges; network-size checks |
| `tests/unit/test_encoders.py` | ResNet-18 output shapes and strides; frozen encoder (no grads, BatchNorm statistics unchanged after `.train()`); uint8 and float inputs agree; pretrained weights load (skipped if not downloaded); depth-input encoding; depth-CNN shape, gradients and size limit |
| `tests/unit/test_feature_cache.py` | Round trip, dtypes, atomic writes; stale spec refused and overwrite rebuilds; layout mismatch detected on save and on load; **cache equals recomputation** (CPU pipeline) |
| `tests/integration/test_feature_scripts_cpu.py` | `cache_features.py` on CPU with random weights on a synthetic KITTI tree; manifest records the split |

### Known limitations

- **Subset data:** results use the 200-frame subset. The six `prev` sequences are 4 frames long,
  which is all KITTI's object benchmark provides.
- **Stereo coverage:** SGBM fails on textureless, reflective and occluded regions (20% no match),
  and the left 128-column band is unsearched by default (`border_padding: both` recovers 58% of it
  at about 2.5× the error).
- **Confidence is a heuristic** derived from the LR residual, not a calibrated probability.
- **Depth-map resizing:** the stereo depth is computed at full resolution and resampled to
  192 × 624 with nearest neighbour, so thin structures can disappear at the lower resolution.
- **ResNet-18 is ImageNet-trained and frozen,** so no KITTI-specific image features are learned.
  Unfreezing is a config switch, but costs memory.
- **Disk:** the full-dataset cache is projected at 9.2 GB. It needs the `--full` KITTI download
  first.

---

## Phase 4: LiDAR-only 3D Car detector (PointPillars-inspired)

> This model is **inspired by** PointPillars (Lang et al., CVPR 2019): the same pillar encoding and
> scatter, a smaller backbone, and an anchor-free **center-based head** (CenterPoint-style) in place
> of the paper's SSD anchors. It is not a reproduction. The evaluation also differs (our KITTI-style
> AP, our drive-aware val split, reduced range), so **none of these numbers are comparable with the
> PointPillars paper or the KITTI leaderboard.**

### Architecture (`configs/detection/pillars_car.yaml`)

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

### Algorithms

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

### Training (`argus_bev/training/train_detector.py`)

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

### Evaluation protocol (`argus_bev/evaluation/kitti_eval.py`, our implementation)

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

### Results: full drive-aware val split (3,814 frames from 86 drives, none seen in training)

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

### GPU and runtime measurements (GTX 1650 Ti, FP32, batch size 1)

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

### Visualizations (`results/visualizations/phase_04/`)

| File | Shows |
|---|---|
| `pillar_occupancy_000008.png` | Points per pillar (log scale) on the 288 × 288 grid, pillars at the cap, drop statistics, ground-truth boxes |
| `bev_features_000008.png` | Pseudo-image after the scatter (L2 norm), backbone output (L2 norm) and its two highest-variance channels |
| `heatmap_000008.png` | Target vs predicted Car centre heatmap on the 144 × 144 head grid |
| `detections_000008.png` | Ground truth (green) vs predictions (red, with scores) projected into the image and in BEV |
| `training_curves.png` | Per-step training losses, train/val loss per epoch, validation AP per epoch |
| `pr_curves_latest.png`, `pr_curves_best.png` | Interpolated precision vs recall: BEV and 3D, 3 difficulties, IoU 0.7 / 0.5 |
| `detections.gif` | 30 val frames: image with projected ground truth and predictions, alongside BEV |

### Commands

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

### Output files

| File | Content |
|---|---|
| `checkpoints/pillars_car_r46/{latest,best}.pt` | Resumable checkpoints, 26 MB each (git-ignored) |
| `results/detection/pillars_car_r46/eval_{latest,best}.json` | Every AP (3D/BEV × difficulty × IoU) with per-recall-level precision, latency stages, peak memory |
| `results/detection/pillars_car_r46/history.json`, `train_log.jsonl`, `train_stdout.log`, `config.yaml` | Per-epoch metrics (train/val loss, AP, throughput, peak memory), per-step losses, the exact config |
| `results/detection/pillars_car_r46/error_analysis_latest.json` | z / h / l / w / centre error statistics and the IoU decomposition |
| `results/detection/pillars_car_r46/predictions_*.npz` | All val predictions (git-ignored) |
| `results/benchmarks/phase_04_detector_profile.json` | Reduced- vs full-range training/inference profile |

### Tests

| File | Covers |
|---|---|
| `tests/unit/test_rotated_iou.py` | Analytic cases (identical, disjoint, shifted, 45° octagon, touching); **matches a Sutherland–Hodgman reference** on random pairs; symmetry; rigid invariance; 3D IoU; empty inputs; GPU equals CPU |
| `tests/unit/test_pillars.py` | Pillar indexing and padding; point and pillar caps; seeded random subset; empty clouds; feature net ignores padding; **BEV scatter placement**; backbone output stride |
| `tests/unit/test_center_head.py` | **Target generation** (cell, sub-cell offset, log dims, sin/cos); Gaussian clipping; **decoding inverts the targets exactly**; **angle wrapping**; focal and masked regression losses (**finite** for extreme logits, no positives); **NMS** (suppression, score order, class awareness, rotated overlap thresholds) |
| `tests/unit/test_kitti_eval.py` | Perfect / empty / FP-first AP; ignored Van and difficulty filters; small-detection and DontCare handling; IoU threshold; R40 interpolation |
| `tests/unit/test_lidar_dataset.py` | FOV filtering; **FOV cache gives identical samples** and a stale cache is ignored; augmentation keeps points and boxes consistent; per-epoch reproducible augmentation; batching |
| `tests/integration/test_train_resume.py` | Two-epoch CPU training on a synthetic KITTI tree: finite losses, checkpoints and history written; **resuming from `latest.pt` is bit-identical to uninterrupted training** |

### Known limitations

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

---

## Phase 5: LiDAR + RGB + stereo-depth fusion in one BEV grid

### What was built

| Component | Location | What it does |
|---|---|---|
| Common grid | [argus_bev/bev/grid.py](argus_bev/bev/grid.py) | Explicit physical extent and cell size; the single point→cell rule used by every modality; `assert_same_grid` |
| Image → BEV | [argus_bev/bev/image_to_bev.py](argus_bev/bev/image_to_bev.py) | Pixel sub-grid, stereo-depth back-projection, camera → LiDAR transform (with augmentation), stride-aware feature sampling, depth statistics, camera FOV and occlusion masks |
| Aggregation | [argus_bev/bev/feature_aggregation.py](argus_bev/bev/feature_aggregation.py) | Differentiable per-cell **mean / max** with observation counts and empty-cell masks |
| Concat fusion | [argus_bev/fusion/concat_fusion.py](argus_bev/fusion/concat_fusion.py) | Per-modality projection to a common embedding, presence masking, concatenation with the masks, two 3×3 convs |
| Fixed-weight fusion | [argus_bev/fusion/fixed_weight_fusion.py](argus_bev/fusion/fixed_weight_fusion.py) | Per-cell weighted average with fixed weights, renormalised over the modalities present in that cell |
| Fusion detector | [argus_bev/models/fusion_detector.py](argus_bev/models/fusion_detector.py) | LiDAR branch (Phase 4, initialised from its checkpoint) + RGB and depth branches + fusion + center head |
| Fusion data | [argus_bev/datasets/kitti_fusion.py](argus_bev/datasets/kitti_fusion.py) | Phase 3 cached camera inputs; augmentation-consistent camera → LiDAR transform; presence flags |

### Design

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

### Equations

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

### Data and cache (all 7,481 training frames)

| Item | Size | Location |
|---|---|---|
| `image_2` + `image_3`, both colour cameras | 12.2 GB (22 min download, 12 connections) | `~/argus_data/kitti/object/training/` (native ext4) |
| Camera feature cache (Phase 3 format: layer2/layer3, depth, confidence, reason codes, P2) | **1.26 MB per frame, 9.3 GB** (23 min to build; median per frame: stereo 107 ms, RGB 26 ms, read 31 ms, write 10 ms) | `data/kitti_native/cache/features/kitti_rgb_stereo_192x624/` |
| Arrays fusion actually reads | **1.08 MB per frame**: layer2 468 KB, depth 234 KB, confidence 234 KB, reason codes 117 KB | (same) |
| LiDAR camera-FOV points (Phase 4) | 0.28 MB per frame, 2.1 GB | `data/kitti_native/object/training/velodyne_fov/` |
| **Total for fusion training** | **≈ 11.2 GB** | native disk |

### Experiment protocol

Every variant uses the same setup:
- **Starting point:** the Phase 4 LiDAR checkpoint. The pillar net and backbone are loaded (141 tensors); the fusion layers and the head's first conv start fresh.
- **Training:** 6 epochs of AdamW with OneCycle (lr 1e-3), on the same 3,667 training frames with the same augmentation.
- **Evaluation:** the full drive-aware val split (3,814 frames) with the Phase 4 KITTI-style AP|R40 and the same reduced range.

The concat variants differ only in which modalities are present. The fixed-weight variant swaps the
fusion operator. "LiDAR-only (fusion)" is the fusion architecture with the camera branches
removed; it controls for the extra fine-tuning and the new head.

### Results (full val split, Car, AP|R40)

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

### GPU, latency and memory (GTX 1650 Ti, FP32, batch 1)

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

### Visualizations (`results/visualizations/phase_05/`)

| File | Shows |
|---|---|
| `lifting_000008.png` | Stereo samples on the image (colour = depth); **image colours lifted into BEV** with LiDAR and ground truth; camera FOV, occlusion and per-modality observation masks; per-cell LiDAR and stereo counts; histogram of observations per cell (dense vs sparse) |
| `bev_features_000008.png` | LiDAR, RGB and depth BEV embeddings (PCA false colour on observed cells); **aligned overlay** (R = LiDAR, G = RGB, B = depth); fused BEV (PCA and norm); predicted heatmap; ground truth vs predictions |
| `lifting_sweep.gif` | One frame: the depth limit grows from 2 to 46 m and stereo pixels (coloured by depth) stream from the image into their BEV positions over the LiDAR |
| `fusion.gif` | 24 val frames: image, lifted image colours + LiDAR, fused BEV features with ground truth and predictions |
| `variant_comparison.gif` | 16 val frames: ground truth vs predictions of LiDAR-only, LiDAR+RGB and LiDAR+RGB+depth side by side |
| `modality_comparison.png` | AP of all variants on the full val split |
| `results/detection/<run>/pr_curves_latest.png` | Per-run interpolated precision vs recall (BEV and 3D, 3 difficulties, IoU 0.7 / 0.5) |

### Commands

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

### Tests

| File | Covers |
|---|---|
| `tests/unit/test_bev_fusion.py` | **A known 3D point maps to the expected cell** (bounds included and excluded); **cross-modal grid consistency** (pillar → fusion cell; a LiDAR point and its re-lifted pixel share a cell); pixel sub-grid; **stride-aware feature sampling**; **invalid depth** (zero, NaN, masked) never lifted, and an all-invalid frame gives empty, finite BEV maps; mean/max aggregation, gradients and **empty cells stay zero and masked**; dense stereo cannot outweigh LiDAR in a cell; camera FOV and occlusion masks; both fusion modules: **output shapes**, **absent modality has no effect**, no-modality input stays finite, weight validation |
| `tests/unit/test_fusion_detector.py` | All four variants: **output shapes**, **finite outputs and gradients**; RGB presence 0 makes its features irrelevant; all-invalid stereo gives zero camera masks and finite outputs; LiDAR absent gives finite outputs |

### Known limitations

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

---

## Phase 6: Geometry-aware local cross-modal attention fusion

Phase 6 replaces concatenation with a small transformer block. **LiDAR BEV cells are the queries;
RGB and stereo-depth BEV cells are the keys and values.** Attention is restricted to local 4 × 4
BEV windows, and a residual LiDAR path carries the queries through unchanged wherever no camera
cell is valid. It is compared against concatenation and fixed-weight fusion under the same
controlled setup.

### What was built

| Component | Location | What it does |
|---|---|---|
| Window attention | [argus_bev/fusion/attention_fusion.py](argus_bev/fusion/attention_fusion.py) `CrossModalWindowAttention` | Multi-head attention of each w × w query window over the same window's cells in every key modality; relative-position bias; modality embeddings; key masks; fully masked windows output exact zeros |
| Transformer block | same file, `AttentionBlock` | Pre-LayerNorm → cross-attention → residual → LayerNorm → FFN (E → 2E → E, GELU) → residual |
| Fusion module | same file, `AttentionFusion` | Per-modality 1×1 projection to E = 32 (same as Phase 5), L configurable blocks, output 3 × 3 convs E → 64 → 64 (same head input width as concat / fixed weight); optional attention-map extraction (`store_attention`) |
| Window ops | [argus_bev/ops/windows.py](argus_bev/ops/windows.py) | Pad to a multiple of w, partition into non-overlapping windows, reverse |
| Detector wiring | [argus_bev/models/fusion_detector.py](argus_bev/models/fusion_detector.py) | `fusion.type: attention`, with `fusion.attention.{heads, layers, window, ffn_ratio, relative_position, modality_embedding}` |
| Controlled configs | [configs/attention/](configs/attention/) | `base.yaml` (128 × 128 BEV) + `concat.yaml`, `fixed_weight.yaml`, `attention.yaml`, which differ only in `fusion.type` |
| Profiling | [scripts/profile_attention.py](scripts/profile_attention.py) | Variants and an attention sweep: fusion-module timing, full train step and inference, peak VRAM, analytic attention cost |
| Visualizations | [scripts/visualize_attention.py](scripts/visualize_attention.py) | Attention heatmaps, query attention maps, features before and after, detection comparison, evolution GIF, accuracy vs latency, attention statistics |

### Architecture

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

### Equations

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

### Computational complexity

For N = H·W cells, window w (T = w² tokens), M key modalities, h heads, E channels, per layer:

| | Score entries | Matmul FLOPs (QKᵀ + AV) | Score memory, fp32, 128 × 128, h = 2, M = 2 |
|---|---|---|---|
| **Local windows (this phase)** | N · M · T · h | 4 · N · M · T · E | **4 MB** (w = 4), 16 MB (w = 8) |
| Global attention (never run) | N² · M · h | 4 · N² · M · E | **4,096 MB**: more than the whole 4 GB GPU for one layer's scores |

The cost is linear in N, and global attention is N / T times more expensive: 1,024× for w = 4
and 256× for w = 8. Projections and the FFN are O(N · E²), the same as a 1 × 1 convolution.

### Controlled comparison protocol

All three variants share the same setup:
- **Data:** the same 3,667 training frames and 3,814 val frames (drive-aware split, no shared drive), with the same augmentation and seed.
- **Initialisation:** the same Phase 4 LiDAR checkpoint; 141 tensors are loaded, and the fusion layers and the head's first conv start fresh.
- **Training:** the same schedule (6 epochs of AdamW with OneCycle, lr 1e-3, accumulation 4, batch 1).
- **Model:** the same embedding width (E = 32), the same 64-channel head input and the same head.
- **Range:** the same 128 × 128 BEV range, which is smaller than Phase 5's 144 × 144, so the numbers are **not comparable to the Phase 5 table**.

Fusion-module parameter budgets are comparable: concat 102,528, fixed weight 63,936 and attention
72,706. Of the full detector's 2.23–2.26 M parameters, all but these are shared.

### Results (full val split, 3,814 frames, Car, AP|R40, reduced 40.96 m range)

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

### GPU, latency and memory (GTX 1650 Ti, FP32, batch 1)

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

### Visualizations (`results/visualizations/phase_06/`)

| File | Shows |
|---|---|
| `attention_maps_000008.png` | Lifted image colours; per-query **attention mass on RGB vs depth keys** (cross-modal heatmap); attention entropy; windows with valid camera keys vs **LiDAR-only fallback** cells |
| `query_attention_000008.png` | Four LiDAR queries at ground-truth car centres: their 4 × 4 attention weights over the window's RGB keys (top) and depth keys (bottom), with LiDAR points and the GT box |
| `features_before_after_000008.png` | LiDAR query embedding **before** and **after** attention + FFN (PCA), the per-cell update norm, and the fused 64-channel output |
| `detection_comparison_{000008,000113,000531}.png` | Concat vs fixed weight vs attention: predictions and GT on the image and in BEV |
| `attention_evolution.gif` | The same frame and queries after each of the 6 training epochs: RGB-vs-depth attention, predicted heatmap and query windows |
| `accuracy_vs_latency.png` | 3D and BEV moderate AP vs measured inference latency for the three variants |
| `results/detection/p6_*/pr_curves_latest.png` | Per-run precision–recall curves |

### Commands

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

### Tests

| File | Covers |
|---|---|
| `tests/unit/test_attention_fusion.py` | Relative-position index; **output shapes** and attention weights summing to 1; equality with a naive single-window implementation; **invalid keys get zero weight and don't affect the output**; **fully masked windows (one window, and all windows) give exact zeros, zero attention weights and no NaN**; locality (windows don't interact); padding for non-divisible maps; layers and attention-map extraction; **no valid camera → output equals the LiDAR residual pathway**; **non-zero, finite gradients for Q/K projections, the relative-position table, the modality embeddings and the RGB and LiDAR inputs**; finite outputs for inputs scaled by 10⁴; **deterministic inference**; **memory**: fwd + bwd at 128 × 128 under 150 MB (CUDA) |
| `tests/unit/test_fusion_detector.py` | All fusion variants, including `attention/attention`: shapes, finite outputs and gradients; attention detector without any camera input falls back to LiDAR and stays finite |

Result: **212/212 pass on CUDA; 208 pass + 4 skipped (CUDA-only) with the GPU hidden.**

### Known limitations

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

---

## Coordinate conventions (summary)

| Frame | Axes |
|---|---|
| LiDAR / BEV | x forward, y left, z up |
| Rectified camera | x right, y down, z forward |
| Image | u right, v down (pixels; integer coordinates are pixel centres) |

Transforms are named `T_a_from_b`, meaning they map points from frame `b` into frame `a`:

$$
\mathbf{p}_{a} = T_{a \leftarrow b} \mathbf{p}_{b}
$$

The KITTI chain is

$$
T_{rect \leftarrow lidar} = R0_{rect} \cdot Tr_{velo \to cam}, \qquad
\tilde{\mathbf{u}} = P_{2} T_{rect \leftarrow lidar} \tilde{\mathbf{p}}_{lidar}, \qquad
(u, v) = \left( \frac{\tilde{u}_{1}}{\tilde{u}_{3}}, \frac{\tilde{u}_{2}}{\tilde{u}_{3}} \right)
$$

and a point is projected only if its depth (the third coordinate of ũ) is greater than 0.1 m.

**Boxes.** Canonical boxes are `(x, y, z, l, w, h, yaw)` in the LiDAR frame, where (x, y, z) is
the geometric centre and yaw is measured counter-clockwise from +x. KITTI labels
`(x, y, z, h, w, l, r_y)` give the bottom centre in the rectified camera frame. Conversion:

$$
\mathbf{c}_{lidar} = T_{rect \leftarrow lidar}^{-1} \left( x, \enspace y - \frac{h}{2}, \enspace z \right)^{\top}, \qquad
\mathrm{yaw} = \mathrm{wrap}_{[-\pi, \pi)} \left( -r_{y} - \frac{\pi}{2} \right)
$$

**BEV grid.** The grid covers [0, 69.12) × [−39.68, 39.68) m at a resolution r = 0.32 m, giving
**216 (x) × 248 (y)** cells. A point maps to the cell

$$
i_{x} = \left\lfloor \frac{x - x_{min}}{r} \right\rfloor, \qquad
i_{y} = \left\lfloor \frac{y - y_{min}}{r} \right\rfloor
$$

and feature tensors are laid out as `[B, C, iy, ix]` (H = y, W = x). Valid resolutions must divide
both spans (69.12 m and 79.36 m), so they are 2.56/k m: 1.28, 0.64, 0.32, 0.16, 0.08. Full
specification: [docs/coordinate_frames.md](docs/coordinate_frames.md).

---

## Repository layout

```
argus_bev/
  benchmark/        synthetic BEV workload (sizing proxy)
  calibration/      KITTI calibration parsing + validation
  bev/              common BEV grid, image->BEV lifting, mean/max aggregation with counts
  datasets/         KITTI object dataset (lazy frames, labels, splits, consecutive stereo sequences),
                    LiDAR detection samples, fusion samples (cached camera inputs, augmentation-consistent)
  depth/            SGBM stereo depth, LR check, masks, rectification validation
  features/         image/depth preprocessing (intrinsics-consistent resizing), extraction pipeline, cache
  geometry/         frames, transforms, projection, boxes, rotated BEV/3D IoU, BEV grid + rasterisation
  evaluation/       decoding, class-aware rotated NMS, KITTI-style AP|R40
  fusion/           concat-and-conv, fixed-weight and local cross-modal attention BEV fusion
  losses/           focal heatmap loss, masked box regression
  models/encoders/  frozen ResNet-18 RGB encoder, trainable depth CNN
  models/lidar/     pillarization, pillar feature net, scatter, BEV backbone, detector
  models/heads/     center head and target assignment
  models/fusion_detector.py  LiDAR + RGB + depth BEV fusion detector
  ops/              window partitioning + windowed cross-attention
  training/         detector training loop (accumulation, OOM handling, checkpoints, resume)
  utils/            config, seed, device/VRAM cap, logging, profiling, metadata, remote zip
  visualization/    KITTI plots and GIF panels
configs/
  base.yaml         conservative 4 GB defaults (every config inherits from it)
  benchmark/gpu.yaml
  experiments/smoke.yaml
  features/kitti.yaml  feature extraction + stereo settings
  detection/        pillars_car.yaml (reduced range, trained), pillars_car_full.yaml (KITTI range, profiled)
  fusion/           base.yaml + lidar_only / lidar_rgb / lidar_rgb_depth / lidar_rgb_depth_fixed
  attention/        base.yaml (128x128 BEV) + concat / fixed_weight / attention (Phase 6 controlled comparison)
  splits/           deterministic KITTI train/val frame lists
scripts/            activate_env.sh, check_environment.py, benchmark_gpu.py, visualize_conventions.py,
                    download_kitti.py, validate_kitti.py, visualize_kitti.py,
                    cache_features.py, evaluate_stereo.py, benchmark_features.py, visualize_features.py,
                    prepare_lidar_cache.py, profile_detector.py, evaluate_detector.py, visualize_detector.py,
                    profile_fusion.py, visualize_fusion.py, run_fusion_experiments.sh,
                    profile_attention.py, visualize_attention.py
tests/              unit/ + integration/ + fixtures/ (two verbatim KITTI text files)
docs/               coordinate_frames.md
results/            environment/, benchmarks/, kitti/, features/, detection/, visualizations/phase_XX/
data/, checkpoints/ git-ignored (datasets, feature caches, checkpoints and weights are never committed)
                    data/kitti_native -> ~/argus_data/kitti (native-disk LiDAR training cache)
```

## License

MIT; see [LICENSE](LICENSE).
