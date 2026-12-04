Frozen ResNet-18 layer-2 features computed online vs read from the Phase 3 cache (fusion.online_rgb=false). The cache only applies to undegraded images: image corruptions need the online encoder.

| Run | GPU online [ms] | GPU cached [ms] | Data online [ms] | Data cached [ms] | Feature max abs. Δ | Feature rel. RMS Δ | Same detections (5 cm) |
|---|---|---|---|---|---|---|---|
| p7_reliability_dropout | 49.8 | 47.7 | 25.4 | 23.7 | 0.0019 | 2.1e-04 | 20/20 |
