# Phase 12 - Argoverse 2 (via py123d) vs KITTI

Car, IoU 0.7, AP|R40 Easy / Moderate / Hard, official KITTI devkit; each model in its own BEV region.
AV2 difficulty levels use KITTI rules with an occlusion proxy from LiDAR point counts (not official AV2 metrics).

| model | metric | KITTI val | AV2 val zero-shot | AV2 val fine-tuned |
|---|---|---|---|---|
| LiDAR-only | 3D | 65.70 / 57.66 / 51.55 | 7.04 / 6.46 / 6.40 | 40.08 / 37.32 / 37.31 |
| LiDAR-only | BEV | 92.59 / 86.60 / 81.06 | 53.71 / 52.33 / 50.74 | 74.91 / 73.15 / 71.02 |
| Final fusion (LiDAR+RGB+stereo, NLL) | 3D | 73.51 / 63.48 / 58.25 | 7.29 / 7.34 / 7.16 | 39.99 / 38.10 / 38.01 |
| Final fusion (LiDAR+RGB+stereo, NLL) | BEV | 92.61 / 88.20 / 81.25 | 50.05 / 47.90 / 47.27 | 75.56 / 73.57 / 71.42 |
| Phase 12 start config (32 m region, not comparable; same region: final 75.2) | 3D | 68.14 / 64.72 / 59.63 | 6.59 / 6.70 / 6.74 | not planned |
| Phase 12 start config (32 m region, not comparable; same region: final 75.2) | BEV | 92.60 / 92.23 / 86.93 | 48.37 / 48.42 / 47.15 | not planned |

## Robustness on AV2 val (3D AP moderate, IoU 0.7)

| model | clean | rgb_dark:1 | rgb_dark:2 | rgb_dark:3 | rgb_drop | depth_noise:1 | depth_noise:2 | depth_noise:3 | depth_drop | camera_drop | lidar_dropout:1 | lidar_dropout:2 | lidar_dropout:3 | lidar_fov:1 | lidar_fov:2 | lidar_fov:3 | calib_rot:1 | calib_rot:2 | calib_rot:3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KITTI LiDAR-only, zero-shot | 6.11 | 6.11 | 6.11 | 6.11 | 6.11 | 6.11 | 6.11 | 6.11 | 6.11 | 6.11 | 4.65 | 3.22 | 0.57 | 4.41 | 3.41 | 0.98 | 6.11 | 6.11 | 6.11 |
| KITTI final fusion, zero-shot | 7.03 | 6.56 | 6.42 | 6.53 | 7.16 | 6.48 | 6.75 | 6.46 | 4.74 | 7.23 | 4.84 | 1.94 | 0.15 | 4.59 | 2.90 | 0.67 | 6.84 | 6.63 | 6.60 |
| LiDAR-only, AV2 fine-tuned | 36.21 | 36.21 | 36.21 | 36.21 | 36.21 | 36.21 | 36.21 | 36.21 | 36.21 | 36.21 | 39.04 | 36.48 | 15.28 | 27.80 | 17.03 | 4.88 | 36.21 | 36.21 | 36.21 |
| Final fusion, AV2 fine-tuned | 36.98 | 38.67 | 38.93 | 37.30 | 39.28 | 36.88 | 37.21 | 36.85 | 33.15 | 41.57 | 37.73 | 36.31 | 23.10 | 30.10 | 16.95 | 5.54 | 37.17 | 37.64 | 37.23 |
