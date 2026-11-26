# ARGUS-BEV

**Uncertainty-Aware Multimodal Transformer Fusion for Robust 3D Object Detection**

ARGUS-BEV is a lightweight, reproducible system for 3D object detection in Bird's-Eye-View (BEV).
It fuses LiDAR, RGB, stereo-derived depth and thermal IR, and a reliability estimate decides
how much each modality contributes. It is designed to train and run on a **4 GB GPU**
(GTX 1650 Ti) at batch size 1.

> **Status: Phase 0 (environment and foundations) complete.** No detection model, dataset
> loader or benchmark result exists yet. Every number in this README was measured on the
> hardware listed below. Nothing is estimated or copied from papers.

---

## Implementation status

| Phase | Scope | Status |
|---|---|---|
| 0 | Environment, scaffold, config/seed/profiling utilities, coordinate-frame spec | ✅ **complete**: 33/33 tests pass (CPU + CUDA) |
| 1 | KITTI adapter and calibration validation | ⏳ not started (needs KITTI download) |
| 2 | Stereo depth (SGBM) and depth-BEV, checked against LiDAR | ⏳ |
| 3 | Pillar encoder, center head, LiDAR-only baseline, KITTI AP\|R40 | ⏳ |
| 4 | Frozen ResNet-18, feature cache, image→BEV with visibility masks | ⏳ |
| 5 | Thermal dataset adapter, calibration validation, thermal encoder | ⏳ (dataset not chosen) |
| 6 | Reliability net, windowed cross-modal attention, residual fusion | ⏳ |
| 7 | Uncertainty head and calibration metrics | ⏳ |
| 8 | Corruption and sensor-dropout benchmark | ⏳ |
| 9 | Documentation and reproducibility pass | ⏳ |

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
calibration, to be chosen before Phase 5. KITTI frames are never paired with thermal frames
from a different recording.

---

## Installation

The virtual environment lives **inside the repository** at `.venv/` and is git-ignored.

```bash
cd argus-bev
python3 -m venv .venv
source scripts/activate_env.sh        # activates .venv and clears ROS's PYTHONPATH (see below)
python -m pip install --upgrade pip setuptools wheel
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install --no-deps -e .
```

The PyTorch download is about 3 GB (CUDA runtime included). A system CUDA toolkit is **not**
needed. The NVIDIA driver must support CUDA 12.8; this machine's driver reports 13.1.

**ROS 2 users:** if your shell sources ROS 2, `PYTHONPATH` contains ROS site-packages that take
precedence over the venv and add ROS's pytest plugins. Always activate with
`source scripts/activate_env.sh`, which unsets `PYTHONPATH`. Open a new shell to get ROS back.
The test header prints a warning if the leak is present.

### Verified environment

| Component | Version / value |
|---|---|
| OS | Ubuntu 22.04.5 on WSL2 (kernel 6.6.87.2) |
| Python | 3.10.12 (`.venv`) |
| PyTorch / torchvision | 2.10.0+cu128 / 0.25.0+cu128, cuDNN 9.10 |
| GPU | NVIDIA GeForce GTX 1650 Ti, 4096 MB, compute capability 7.5 |
| Free VRAM at start | **3279 MB** (the GPU also drives the display) |
| Host RAM | 7.4 GB (WSL2), 16 cores |

---

## Phase 0: Environment and foundations

### Completed features
- **Configuration** ([src/argus_bev/utils/config.py](src/argus_bev/utils/config.py)): YAML with
  `_base_` inheritance (cycles are detected), dotted CLI overrides (`bev.channels=32`), validation
  of required keys, ranges and grid divisibility, and saving of the fully resolved config.
- **Reproducibility** ([seed.py](src/argus_bev/utils/seed.py), [metadata.py](src/argus_bev/utils/metadata.py)):
  seeds for Python, NumPy and Torch; deterministic algorithms (`warn_only`); DataLoader worker
  seeding; run metadata with the git commit, a dirty-tree flag, the environment and the config.
- **Device handling** ([device.py](src/argus_bev/utils/device.py)): `auto` falls back to CPU
  with a warning, and `cuda` raises if no GPU exists, so a GPU experiment never runs on the CPU
  without you knowing.
- **Profiling and OOM handling** ([profiling.py](src/argus_bev/utils/profiling.py)): latency
  timed with CUDA events and peak allocated/reserved VRAM. An out-of-memory error returns
  `status="oom"` and frees the cache instead of crashing the run.
- **Geometry** ([frames.py](src/argus_bev/geometry/frames.py), [bev_grid.py](src/argus_bev/geometry/bev_grid.py)):
  rigid transforms with checked inversion, the KITTI calibration chain, conversion between KITTI
  and LiDAR boxes, box corners, pinhole projection with a depth-validity mask, and BEV
  point→cell indexing. Everything runs on CPU and GPU.
- **Coordinate-frame specification**: [docs/coordinate_frames.md](docs/coordinate_frames.md).

### Coordinate conventions (summary)

| Frame | Axes |
|---|---|
| LiDAR / BEV | x forward, y left, z up |
| Rectified camera | x right, y down, z forward |
| Image | u right, v down (pixels) |

Transforms are named `T_a_from_b`, so $\mathbf{p}_a = T_{a\leftarrow b}\,\mathbf{p}_b$. The
KITTI chain is

$$T_{rect\leftarrow lidar} = R0_{rect}\,Tr_{velo\to cam},\qquad
\tilde{\mathbf u} = P_2\,T_{rect\leftarrow lidar}\,\tilde{\mathbf p}_{lidar},\quad (u,v)=(\tilde u_1/\tilde u_3,\ \tilde u_2/\tilde u_3),$$

and a point is projected only if $\tilde u_3 > 0.1$ m.

**Boxes.** Canonical boxes are `(x, y, z, l, w, h, yaw)` in the LiDAR frame, where (x, y, z) is
the geometric centre and yaw is measured counter-clockwise from +x. KITTI labels
`(x, y, z, h, w, l, r_y)` give the bottom centre in the rectified camera frame. Conversion:

$$\mathbf c_{lidar} = T_{rect\leftarrow lidar}^{-1}\,(x,\ y-\tfrac h2,\ z)^\top,\qquad
\text{yaw} = \operatorname{wrap}_{[-\pi,\pi)}(-r_y - \tfrac\pi2).$$

**BEV grid.** The grid covers $[0, 69.12) \times [-39.68, 39.68)$ m at 0.32 m, giving **216 (x) × 248 (y)**
cells. A point maps to cell $i_x = \lfloor (x - x_{min})/r \rfloor$, $i_y = \lfloor (y - y_{min})/r \rfloor$,
and feature tensors are laid out as `[B, C, iy, ix]` (H = y, W = x).

### Commands

```bash
source scripts/activate_env.sh

# Tests (CPU + CUDA; CUDA tests are reported as skipped when no GPU is present)
pytest -q

# Environment report + measured VRAM/latency of a BEV-sized probe block
python scripts/check_env.py                      # CUDA
python scripts/check_env.py --device cpu --channels 16 --no-plot
python scripts/check_env.py --set experiment.deterministic=false --no-plot \
       --output results/profiling/phase_00_env_nondeterministic.json

# Coordinate-convention figure, drawn by the library's own geometry functions
python scripts/visualize_conventions.py
```

### Output files

| File | Content |
|---|---|
| `results/profiling/phase_00_env.json` | environment, git revision, resolved config, probe measurements |
| `results/profiling/phase_00_env_nondeterministic.json` | the same probe with deterministic algorithms off |
| `results/visualizations/phase_00/vram_probe.png` | measured peak VRAM and latency vs. BEV channels |
| `results/visualizations/phase_00/coordinate_conventions.png` | grid, axes, box corners, heading and cell indexing |

Phase 0 involves no sensor data, so the conventions figure uses one synthetic box and three
synthetic points, and it is labelled that way. It exists to check the geometry code visually.
It is not a result.

### Measured GPU memory and latency (Phase 0 probe)

The probe is four `conv3x3 + BN + ReLU` layers run forward and backward on a
`1 × C × 248 × 216` BEV tensor, with AMP fp16 and batch size 1. It is a **sizing reference for
the BEV grid, not the ARGUS-BEV model.**

| C | Peak allocated VRAM | Latency (fwd + bwd) |
|---|---|---|
| 32 | 69.7 MB | 30.6 ms |
| 64 | 146.9 MB | 72.6 ms |
| 128 | 279.9 MB | 300.2 ms |
| 256 | 565.2 MB | 1054.5 ms |

**Takeaways:**
- At this grid size, memory is not the bottleneck: C = 256 uses only 565 MB of the 3.2 GB budget.
- **Compute is the bottleneck.** Latency grows with C², as convolution FLOPs do. For example,
  C = 256 is about 758 GFLOP in 1.05 s, roughly 0.7 TFLOP/s. The TU117 chip in this GPU has no
  tensor cores, so fp16 brings no tensor-core speed-up.
- Turning deterministic algorithms off made no measurable difference (C = 256: 1049 ms vs.
  1054 ms).
- The default of **C = 64 for BEV features** is set by training time, not by memory.

### Known limitations
- The KITTI yaw conversion assumes the camera y axis is anti-parallel to LiDAR z. On KITTI this
  adds a small error, at the level of the rig's calibration tilt, which is documented and is
  the same as in common KITTI toolkits.
- `torch.cuda.is_bf16_supported()` reports `True` on this GPU, but Turing has no native bf16,
  so the configs use fp16.
- Determinism uses `warn_only=True`, so bitwise reproducibility across GPUs and drivers is not
  promised.
- The repository sits on a Windows-mounted drive (`/mnt/e`), so file I/O is slower than on the
  native WSL filesystem. This matters for dataset loading and feature caching from Phase 1 on.

---

## Repository layout

```
configs/            base.yaml + experiments/ (inherit via _base_)
src/argus_bev/
  geometry/         frames, transforms, boxes, BEV grid
  utils/            config, seed, device, logging, profiling, metadata
scripts/            activate_env.sh, check_env.py, visualize_conventions.py
tests/              unit/ + integration/
docs/               coordinate_frames.md
results/            profiling/, metrics/, visualizations/phase_XX/
data/, checkpoints/ git-ignored (datasets and weights are never committed)
```

Modules for datasets, calibration, depth, models, training, evaluation and corruption are added
in the phases that implement them.

## License

MIT; see [LICENSE](LICENSE).
