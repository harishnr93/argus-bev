# Setup: installation and KITTI data

[README](../README.md)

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
