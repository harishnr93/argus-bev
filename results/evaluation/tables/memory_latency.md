GTX 1650 Ti (4 GB), batch 1, idle GPU. Inference: host->device copy + forward + decode/NMS, CUDA events, median over real val frames. Training: forward + loss + backward + clip + AdamW step with the batch on the GPU; data = CPU loading / augmentation per sample (runs in parallel workers during training). 'After code opt.': same weights with the Phase 11 fused camera-BEV aggregation and pre-filtered CPU NMS (see code_optimisation table).

| Run | Params [M] | Frozen encoder [M] | Infer. FP32 median [ms] | Infer. FP32 p90 [ms] | Infer. FP16 median [ms] | Infer. FP32 median after code opt. [ms] | Infer. peak alloc. [MB] | Infer. peak reserved [MB] | Train step median [ms] | Data / sample [ms] | Train peak alloc. [MB] | Train peak reserved [MB] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p10_lidar_only | 2.171 | 0.000 | 20.0 | 22.7 | 51.9 | 18.5 | 150 | 340 | 42.1 | 31.5 | 230 | 540 |
| p11_lidar_rgb | 2.204 | 0.683 | 28.8 | 32.0 | 71.4 | 28.2 | 154 | 334 | 58.5 | 34.8 | 251 | 556 |
| p10_concat | 2.260 | 0.683 | 34.0 | 69.6 | 77.1 | 29.4 | 154 | 334 | 67.1 | 27.9 | 275 | 600 |
| p7_fixed | 2.221 | 0.683 | 36.8 | 87.3 | 73.3 | 30.2 | 154 | 334 | 66.1 | 27.1 | 270 | 576 |
| p7_attention | 2.230 | 0.683 | 36.9 | 42.9 | 80.5 | 32.5 | 155 | 336 | 76.4 | 26.6 | 316 | 618 |
| p7_reliability | 2.246 | 0.683 | 44.4 | 49.2 | 88.0 | 39.4 | 155 | 338 | 87.1 | 26.6 | 334 | 642 |
| p7_reliability_dropout | 2.246 | 0.683 | 45.8 | 57.5 | 87.0 | 39.0 | 155 | 338 | 91.3 | 27.1 | 334 | 642 |
| p11_rd_nll_nb | 2.283 | 0.683 | 44.4 | 53.9 | 90.9 | 39.5 | 156 | 338 | 96.5 | 27.4 | 343 | 642 |
| p11_rd_e16 | 2.201 | 0.683 | 43.4 | 51.3 | 85.4 | 40.9 | 155 | 350 | 92.0 | 27.5 | 296 | 608 |
| p11_rd_w8 | 2.246 | 0.683 | 43.9 | 67.1 | 87.9 | 43.3 | 156 | 390 | 93.6 | 27.8 | 364 | 670 |
| p11_rd_bev64 | 2.246 | 0.683 | 43.3 | 47.7 | 56.0 | 45.1 | 151 | 342 | 77.9 | 27.3 | 173 | 462 |
| stf_lidar_only | 2.171 | 0.000 | 20.6 | 34.4 | 66.6 | 20.0 | 76 | 208 | 46.8 | 7.9 | 266 | 366 |
| stf_lidar_thermal_reliability | 2.225 | 0.000 | 35.6 | 78.2 | 85.0 | 34.0 | 83 | 206 | 76.8 | 17.6 | 359 | 448 |
