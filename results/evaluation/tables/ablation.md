Official KITTI devkit, Car IoU 0.7, AP|R40, fixed val split; single training runs (differences of 1-2 AP are within run-to-run variance).

| Ablation | Variant | Run | 3D Easy | 3D Mod. | 3D Hard | BEV Mod. | Δ 3D Mod. | vs |
|---|---|---|---|---|---|---|---|---|
| Modalities (concat) | LiDAR only | p10_lidar_only | 65.70 | 57.66 | 51.55 | 86.60 | - | - |
| Modalities (concat) | LiDAR + RGB | p11_lidar_rgb | 67.45 | 58.26 | 53.12 | 86.86 | +0.60 | p10_lidar_only |
| Modalities (concat) | LiDAR + RGB + depth | p10_concat | 72.13 | 61.94 | 55.25 | 89.03 | +4.28 | p10_lidar_only |
| Modalities (STF, concat) | LiDAR only (STF) | stf_lidar_only | 38.29 | 33.09 | 29.01 | 64.10 | - | - |
| Modalities (STF, concat) | LiDAR + thermal (STF) | stf_lidar_thermal_concat | 34.74 | 30.63 | 26.75 | 64.24 | -2.45 | stf_lidar_only |
| Fusion operator (L+R+D) | Concatenation | p10_concat | 72.13 | 61.94 | 55.25 | 89.03 | +4.28 | p10_lidar_only |
| Fusion operator (L+R+D) | Fixed fusion | p7_fixed | 71.61 | 61.34 | 56.32 | 88.26 | +3.68 | p10_lidar_only |
| Fusion operator (L+R+D) | Cross-attention | p7_attention | 71.00 | 61.58 | 55.12 | 86.87 | +3.91 | p10_lidar_only |
| Fusion operator (L+R+D) | Reliability-guided attention | p7_reliability | 73.45 | 62.90 | 55.98 | 86.68 | +5.24 | p10_lidar_only |
| Modality dropout | Reliability, without dropout | p7_reliability | 73.45 | 62.90 | 55.98 | 86.68 | - | - |
| Modality dropout | Reliability, with dropout (0.2) | p7_reliability_dropout | 72.81 | 62.00 | 55.40 | 88.65 | -0.90 | p7_reliability |
| Modality dropout (STF thermal) | Reliability, without thermal dropout | stf_lidar_thermal_reliability_nodrop | 38.68 | 33.47 | 28.81 | 62.80 | - | - |
| Modality dropout (STF thermal) | Reliability, with thermal dropout (0.2) | stf_lidar_thermal_reliability | 38.24 | 32.03 | 28.88 | 63.11 | -1.43 | stf_lidar_thermal_reliability_nodrop |
| Uncertainty loss (fusion) | Rel. + dropout, L1 | p11_rd_l1_nb | 68.96 | 58.83 | 53.94 | 88.78 | - | - |
| Uncertainty loss (fusion) | Rel. + dropout, NLL x/y/z | p11_rd_nll_nb | 73.51 | 63.48 | 58.25 | 88.20 | +4.65 | p11_rd_l1_nb |
| Uncertainty loss (LiDAR, 46 m) | L1 | p9_l1_nb | 72.01 | 64.23 | 57.87 | 89.16 | - | - |
| Uncertainty loss (LiDAR, 46 m) | NLL x/y/z | p9_nll_xyz_nb | 74.43 | 66.22 | 61.13 | 88.81 | +1.99 | p9_l1_nb |
