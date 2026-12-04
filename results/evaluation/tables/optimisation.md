Official KITTI AP|R40 (Car, IoU 0.7); latency / memory from profile_phase11.py stages (idle GPU). Quantisation and TensorRT are deliberately not applied (optional, separate experiments).

| Variant | Run | 3D Mod. | BEV Mod. | Δ 3D vs default | Latency median [ms] | Fusion [ms] | Peak alloc. [MB] |
|---|---|---|---|---|---|---|---|
| Default (E 32, window 4, 128 x 128) | p7_reliability_dropout | 62.00 | 88.65 | +0.00 | 45.8 | 7.3 | 155 |
| E = 16 | p11_rd_e16 | 59.17 | 86.80 | -2.83 | 43.4 | 6.4 | 155 |
| Window 8 x 8 | p11_rd_w8 | 58.48 | 86.50 | -3.51 | 43.9 | 8.1 | 156 |
| 64 x 64 BEV (0.64 m cells) | p11_rd_bev64 | 47.71 | 77.52 | -14.29 | 43.3 | 6.3 | 151 |
| FP16 autocast inference (same weights) | p7_reliability_dropout | 62.01 | 88.67 | +0.01 (vs FP32) | 87.0 | 14.8 | 109 |
| FP16 autocast inference (same weights) | p11_rd_nll_nb | 63.49 | 88.18 | +0.01 (vs FP32) | 90.9 | 14.9 | 109 |
| FP16 autocast inference (same weights) | p10_lidar_only | 57.64 | 86.59 | -0.03 (vs FP32) | 51.9 | 4.9 | 103 |
| INT8 quantisation | - | not run | not run | not run | not run | not run | not run |
| TensorRT | - | not run | not run | not run | not run | not run | not run |
