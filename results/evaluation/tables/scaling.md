One training step (batch 1, FP32, random init; real KITTI samples) per configuration on the 4 GB GTX 1650 Ti.

| Configuration | Purpose | Status | BEV | Train step [ms] | Train peak alloc. [MB] | Train peak reserved [MB] | Error |
|---|---|---|---|---|---|---|---|
| default_128x128_E32_w4 | Phase 7 / 11 default | ok | 128x128 | 95.4 | 333 | 548 |  |
| E64 | larger fusion embedding | ok | 128x128 | 102.6 | 409 | 642 |  |
| window8 | larger attention window | ok | 128x128 | 92.3 | 364 | 588 |  |
| window16 | much larger attention window | ok | 128x128 | 111.5 | 530 | 802 |  |
| bev256_pillar0.08 | 4x more BEV cells (256 x 256) | ok | 256x256 | 207.7 | 1101 | 1554 |  |
| bev256_E64_w8 | 256 x 256 BEV, E 64, window 8 (largest) | ok | 256x256 | 255.2 | 1509 | 1984 |  |
| range82m_bev256 | long range 81.92 m x 81.92 m at 0.32 m cells (256 x 256); 80 m (250 cells) is not stride-compatible | ok | 256x256 | 198.9 | 1093 | 1364 |  |
| bev64_pillar0.32 | reduced BEV (64 x 64) | ok | 64x64 | 77.0 | 155 | 304 |  |
| E16 | smaller fusion embedding | ok | 128x128 | 90.1 | 297 | 506 |  |
