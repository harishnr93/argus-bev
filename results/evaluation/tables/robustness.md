Phase 10 protocol (own evaluator, AP|R40, 500 KITTI val frames / 808 STF frames): mean retention AP_c / AP_clean in % with paired-bootstrap 95 % CI; 'not run' = the modality is not an input of that suite. kitti_final = the same corruptions / frames / seeds for the Phase 11 final model (its LiDAR-only and reliability + dropout references are the 'kitti' rows). The clean column uses the Phase 10 evaluator on 500 frames, not the official devkit.

| Suite | Model | Clean 3D Mod. | RGB | Depth | LiDAR | Thermal | Assumed calib. | Physical motion | Unseen in training |
|---|---|---|---|---|---|---|---|---|---|
| kitti | LiDAR-only | 54.35 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 79.4 [75.9, 82.8] | not run | 100.0 [100.0, 100.0] | 67.6 [65.1, 70.0] | 86.6 [85.2, 87.7] |
| kitti | Concat fusion | 57.42 | 98.1 [96.2, 99.8] | 98.5 [95.5, 102.2] | 79.2 [76.2, 82.3] | not run | 95.8 [92.6, 99.1] | 67.0 [64.3, 70.5] | 84.4 [82.2, 87.0] |
| kitti | Cross-attention | 58.46 | 98.8 [96.8, 101.1] | 97.1 [94.9, 100.2] | 77.0 [74.8, 80.3] | not run | 95.5 [93.4, 98.4] | 66.7 [64.2, 69.7] | 84.1 [82.3, 86.5] |
| kitti | Reliability-guided | 59.13 | 99.0 [96.2, 100.4] | 97.7 [94.0, 99.5] | 77.9 [74.5, 80.2] | not run | 95.6 [92.3, 97.2] | 67.8 [64.8, 70.3] | 84.5 [81.8, 86.1] |
| kitti | Reliability + modality dropout | 59.20 | 99.8 [96.9, 100.8] | 100.4 [97.2, 102.4] | 76.0 [72.7, 78.4] | not run | 99.5 [97.3, 100.5] | 65.2 [62.3, 67.1] | 85.0 [82.6, 86.1] |
| kitti_final | Final: rel. + dropout + 3x3 NLL | 62.52 | 99.4 [97.5, 101.0] | 100.7 [98.9, 103.2] | 75.9 [73.2, 78.7] | not run | 99.8 [97.7, 101.3] | 64.0 [62.0, 66.2] | 84.7 [83.1, 86.4] |
| stf | LiDAR-only | 32.98 | not run | not run | 70.1 [65.7, 75.7] | 100.0 [100.0, 100.0] | not run | not run | 88.1 [86.3, 90.3] |
| stf | Concat fusion | 30.63 | not run | not run | 71.8 [67.1, 78.4] | 100.0 [98.3, 102.5] | not run | not run | 88.7 [86.5, 92.1] |
| stf | Cross-attention | 31.77 | not run | not run | 73.2 [67.1, 78.2] | 100.3 [98.2, 101.7] | not run | not run | 89.4 [86.5, 91.7] |
| stf | Reliability-guided | 33.18 | not run | not run | 65.7 [61.5, 71.7] | 100.4 [99.7, 102.2] | not run | not run | 86.5 [84.8, 89.4] |
| stf | Reliability + thermal dropout | 31.97 | not run | not run | 68.7 [62.8, 73.2] | 100.2 [99.0, 101.3] | not run | not run | 84.1 [81.0, 86.4] |
