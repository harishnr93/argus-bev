Car, IoU 0.7, official KITTI devkit, AP|R40 unless marked R11; KITTI: fixed val split (3,814 frames), common region x 0-40.96, y -20.48-20.48 m; STF: clear-weather val, native region, 2D heights rescaled to the KITTI focal length.

| Model | Run | 3D Easy | 3D Mod. | 3D Hard | BEV Easy | BEV Mod. | BEV Hard | 2D Mod. | AOS Mod. | 3D Mod. R11 | Eval. region |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Phase 4 LiDAR pillars (46 m) | pillars_car_r46 | 68.92 | 61.30 | 54.71 | 92.37 | 88.34 | 82.82 | 88.67 | 88.25 | 61.94 | common (native 46.08 m) |
| Phase 5 LiDAR-only (46 m) | fusion_lidar_only | 69.08 | 61.03 | 54.70 | 92.78 | 86.76 | 81.32 | 86.82 | 86.55 | 61.83 | common (native 46.08 m) |
| Phase 5 LiDAR + RGB (46 m) | fusion_lidar_rgb | 71.37 | 61.74 | 56.33 | 92.80 | 89.10 | 83.51 | 86.91 | 86.63 | 62.60 | common (native 46.08 m) |
| Phase 5 LiDAR + RGB + depth (46 m) | fusion_lidar_rgb_depth | 69.68 | 61.34 | 54.73 | 92.39 | 88.57 | 83.02 | 89.58 | 89.30 | 62.18 | common (native 46.08 m) |
| Phase 5 fixed-weight L+R+D (46 m) | fusion_lidar_rgb_depth_fixed | 71.29 | 61.52 | 56.46 | 92.62 | 88.39 | 81.34 | 89.21 | 88.78 | 62.62 | common (native 46.08 m) |
| Phase 6 concat (cached RGB) | p6_concat | 71.14 | 61.26 | 54.78 | 92.03 | 86.55 | 81.08 | 89.12 | 88.77 | 61.85 | common |
| Phase 6 fixed weight (cached RGB) | p6_fixed_weight | 71.51 | 59.69 | 54.60 | 92.84 | 88.60 | 81.32 | 86.59 | 86.24 | 60.59 | common |
| Phase 6 cross-attention (cached RGB) | p6_attention | 71.89 | 61.70 | 55.18 | 92.47 | 88.13 | 81.10 | 87.01 | 86.67 | 62.52 | common |
| LiDAR-only | p10_lidar_only | 65.70 | 57.66 | 51.55 | 92.59 | 86.60 | 81.06 | 86.37 | 86.06 | 59.10 | common |
| LiDAR + RGB (concat) | p11_lidar_rgb | 67.45 | 58.26 | 53.12 | 92.90 | 86.86 | 81.33 | 86.24 | 85.88 | 59.54 | common |
| LiDAR + RGB + depth (concat) | p10_concat | 72.13 | 61.94 | 55.25 | 92.93 | 89.03 | 83.28 | 88.81 | 88.42 | 62.62 | common |
| Fixed fusion | p7_fixed | 71.61 | 61.34 | 56.32 | 92.88 | 88.26 | 82.92 | 88.92 | 88.49 | 62.47 | common |
| Cross-attention | p7_attention | 71.00 | 61.58 | 55.12 | 92.91 | 86.87 | 81.29 | 86.88 | 86.53 | 62.05 | common |
| Reliability-guided attention | p7_reliability | 73.45 | 62.90 | 55.98 | 92.75 | 86.68 | 81.07 | 89.23 | 88.74 | 63.82 | common |
| Reliability + entropy regulariser | p7_reliability_entropy | 72.70 | 62.39 | 55.65 | 93.19 | 88.68 | 81.52 | 88.89 | 88.49 | 63.34 | common |
| Reliability + modality dropout | p7_reliability_dropout | 72.81 | 62.00 | 55.40 | 92.88 | 88.65 | 81.45 | 86.92 | 86.54 | 62.54 | common |
| Rel. + dropout, 3x3 sup., L1 | p11_rd_l1_nb | 68.96 | 58.83 | 53.94 | 93.03 | 88.78 | 83.33 | 86.15 | 85.83 | 60.02 | common |
| Rel. + dropout, 3x3 sup., NLL x/y/z | p11_rd_nll_nb | 73.51 | 63.48 | 58.25 | 92.61 | 88.20 | 81.25 | 89.42 | 88.96 | 64.52 | common |
| Rel. + dropout, E = 16 | p11_rd_e16 | 69.37 | 59.17 | 54.14 | 92.79 | 86.80 | 81.29 | 86.75 | 86.38 | 60.14 | common |
| Rel. + dropout, window 8 | p11_rd_w8 | 68.29 | 58.48 | 53.53 | 92.44 | 86.50 | 80.98 | 86.86 | 86.49 | 59.71 | common |
| Rel. + dropout, 64 x 64 BEV | p11_rd_bev64 | 58.46 | 47.71 | 42.19 | 86.11 | 77.52 | 70.65 | 81.57 | 81.04 | 49.84 | common |
| Phase 9 LiDAR L1 (46 m) | p9_l1_baseline | 70.21 | 62.51 | 57.30 | 93.03 | 88.95 | 83.29 | 89.63 | 89.33 | 63.58 | common (native 46.08 m) |
| Phase 9 LiDAR NLL x/y/z (46 m) | p9_nll_xyz | 73.93 | 63.89 | 58.79 | 92.02 | 86.53 | 81.12 | 89.87 | 89.57 | 64.95 | common (native 46.08 m) |
| Phase 9 LiDAR L1, 3x3 sup. (46 m) | p9_l1_nb | 72.01 | 64.23 | 57.87 | 92.85 | 89.16 | 83.76 | 89.55 | 89.26 | 63.99 | common (native 46.08 m) |
| Phase 9 LiDAR NLL x/y/z, 3x3 sup. (46 m) | p9_nll_xyz_nb | 74.43 | 66.22 | 61.13 | 92.43 | 88.81 | 83.45 | 89.67 | 89.35 | 65.72 | common (native 46.08 m) |
| LiDAR-only (STF) | stf_lidar_only | 38.29 | 33.09 | 29.01 | 66.18 | 64.10 | 58.24 | 61.34 | 51.54 | 36.98 | STF native |
| LiDAR + thermal concat (STF) | stf_lidar_thermal_concat | 34.74 | 30.63 | 26.75 | 66.17 | 64.24 | 58.11 | 57.76 | 48.12 | 34.33 | STF native |
| LiDAR + thermal attention (STF) | stf_lidar_thermal_attention | 39.12 | 32.22 | 28.71 | 66.49 | 64.18 | 57.87 | 62.24 | 51.31 | 36.46 | STF native |
| LiDAR + thermal reliability (STF) | stf_lidar_thermal_reliability_nodrop | 38.68 | 33.47 | 28.81 | 65.21 | 62.80 | 55.78 | 59.57 | 49.03 | 36.98 | STF native |
| LiDAR + thermal reliability + dropout (STF) | stf_lidar_thermal_reliability | 38.24 | 32.03 | 28.88 | 65.15 | 63.11 | 56.08 | 62.19 | 51.19 | 35.65 | STF native |
