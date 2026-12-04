FP32, batch 1, idle GPU, median over the same val frames. Changes: one scatter for all mean-reduced camera channels instead of five aggregations; NMS IoU only for box pairs whose circumscribed circles overlap, on the CPU (the dense GPU IoU was launch-bound at ~5 ms). Both are exact up to float rounding (unit tests).

| Run | Camera->BEV before [ms] | after [ms] | Decode + NMS before [ms] | after [ms] | End-to-end before [ms] | after [ms] | Reduction |
|---|---|---|---|---|---|---|---|
| p10_lidar_only | - | - | 6.5 | 3.9 | 20.0 | 18.5 | 8 % |
| p11_lidar_rgb | 5.9 | 5.6 | 6.1 | 3.1 | 28.8 | 28.2 | 2 % |
| p10_concat | 10.5 | 6.9 | 6.0 | 3.2 | 34.0 | 29.4 | 13 % |
| p7_fixed | 11.0 | 7.7 | 6.6 | 3.3 | 36.8 | 30.2 | 18 % |
| p7_attention | 10.1 | 7.0 | 6.0 | 3.3 | 36.9 | 32.5 | 12 % |
| p7_reliability | 13.5 | 9.6 | 6.4 | 3.3 | 44.4 | 39.4 | 11 % |
| p7_reliability_dropout | 14.1 | 9.3 | 6.4 | 3.4 | 45.8 | 39.0 | 15 % |
| p11_rd_nll_nb | 13.4 | 8.8 | 6.3 | 3.4 | 44.4 | 39.5 | 11 % |
| p11_rd_e16 | 13.6 | 10.1 | 6.3 | 3.5 | 43.4 | 40.9 | 6 % |
| p11_rd_w8 | 12.8 | 10.4 | 6.1 | 3.5 | 43.9 | 43.3 | 1 % |
| p11_rd_bev64 | 13.6 | 10.8 | 6.6 | 4.3 | 43.3 | 45.1 | -4 % |
| stf_lidar_only | - | - | 6.5 | 4.7 | 20.6 | 20.0 | 3 % |
| stf_lidar_thermal_reliability | - | - | 6.7 | 4.3 | 35.6 | 34.0 | 4 % |
