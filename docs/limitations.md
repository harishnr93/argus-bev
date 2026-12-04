# Known limitations and future research

[README](../README.md) · per-phase detail: the "Known limitations" section of each [phase write-up](phases/)

## Most important technical limitations

1. **Single training runs.** Every configuration was trained once. The bootstrap CIs cover test-frame sampling,
   not training-seed variance. Differences of 1–2 AP points between models are not established.
2. **Scope is Car, at reduced range.**
   - Final model: x ∈ [0, 40.96) m, |y| < 20.48 m. Phase 12 starting configuration: 32 m × 32 m (64.72 3D AP moderate vs 75.16 for the final model on the same region).
   - KITTI's official leaderboard range and the Pedestrian / Cyclist classes are not evaluated.
   - The val split is our own drive-disjoint split of the KITTI training set. Test-server numbers were never
     produced.
3. **3D AP is limited by height.** 61 % of missed moderate cars are correct in BEV but fail 3D IoU on height or
   vertical position (Phase 11). BEV AP is 25 points higher than 3D AP.
4. **Reliability weights do not see camera quality or calibration errors.**
   - The reliability net learned LiDAR density from the detection loss, but not darkness, blur or a wrong
     extrinsic.
   - Robustness comes from **modality-dropout training**, not from the weights (Phases 7 and 10).
5. **Uncertainty is aleatoric and uncalibrated as predicted.** σ ranks errors but needs a post-hoc scale. It
   barely rises under LiDAR corruption or a wrong extrinsic, so it cannot flag out-of-distribution input
   (Phase 9, Phase 10).
6. **Thermal brings no measurable gain** on Seeing Through Fog. The calibration is estimated, the images are
   8-bit with gain control, and the learned thermal weight is about 0.07 (Phase 8).
7. **Synthetic corruptions.** Fog is modelled as transmission only, occlusion as opaque rectangles, and noise is
   i.i.d. Real adverse weather is covered only by the STF track.
8. **Cross-dataset transfer is poor.**
   - KITTI-trained models score 6–7 3D AP zero-shot on the Argoverse 2 subset (Phase 12).
   - The AV2 export is a KITTI-style *proxy*:
     - occlusion levels come from LiDAR point counts;
     - the stereo pair is greyscale;
     - stereo depth on AV2 has 27 % outliers against LiDAR, vs 9 % on KITTI;
     - the stereo/LiDAR roll check misses its 0.2° gate by 0.1°.
   - The AV2 numbers are **not** official AV2 metrics.
9. **Hardware-bound design choices.**
   - Batch size 1 with gradient accumulation; FP32, because FP16 is slower without tensor cores.
   - A frozen ResNet-18 at stride 8; one attention layer with 4 × 4 windows.
   - None of these were tuned on a larger GPU.
10. **ROS 2 adapter.**
    - Tested in a loopback (publish → node → subscribe) on ROS 2 Humble.
    - Not tested on a vehicle, with recorded bags, or with real-time sensor synchronisation (simple nearest
      stamp, `max_sync_dt`).
    - `vision_msgs` is not used; output is a MarkerArray plus JSON.

## Future research (planned work, none of it run yet)

| Direction | Why | First experiment |
|---|---|---|
| **32 m starting configuration** | Trails the final model by 10.4 3D AP on the same region | Initialise from a 32 m LiDAR detector, add the NLL head, 50 epochs; then sweep 0.25 vs 0.32 m cells |
| **Seed variance** | Establish which 1–3 AP differences are real | 3 seeds of LiDAR-only, final and the 32 m start configuration; report mean ± std next to the paired CIs |
| **Full range and classes** | Leaderboard comparability | 0–70 m at 0.32 m with 0.16 m pillars (fits in about 0.5 GB, Phase 11 scaling); Pedestrian + Cyclist heads |
| **Height / z refinement** | The largest error source | A second-stage z/h refinement from points in the box, or a vertical-aware BEV (pillar height bins) |
| **Supervised reliability** | Weights should track sensor quality | Auxiliary loss on the weights from the known corruption plan; check against measured stereo error |
| **Epistemic uncertainty** | σ should rise on unfamiliar or degraded input | Small deep ensemble (3 heads) or MC dropout in the fusion block; evaluate on the Phase 10 corruptions |
| **σ calibration in training** | Remove the post-hoc scale | Calibration-aware loss (e.g. β-NLL sweep, CRPS) and the 3 × 3 neighbourhood in the fusion models |
| **Temporal fusion** | Use the sequence information exposed by `argus-bev sequence` | Ego-motion-aligned BEV memory (2–3 frames) on KITTI raw drives / AV2 logs |
| **Better camera features** | RGB adds only +0.6 AP | Learned depth distribution (LSS-style) on top of stereo; a trainable or larger image encoder |
| **Cross-dataset generalisation** | Zero-shot AV2 transfer is poor | Mixed KITTI + AV2 training, intensity normalisation, per-dataset BEV statistics; more AV2 logs and classes |
| **More datasets via py123d** | The KITTI-layout export is generic | nuScenes / PandaSet / Waymo through the same `py123d_dump.py` + `export_py123d_kitti.py` path (LiDAR-only where there is no stereo) |
| **Real adverse weather** | Synthetic corruptions are idealised | STF fog / snow splits with RGB + stereo fusion, not only thermal |
| **Deployment** | Show the latency budget on target hardware | TensorRT / ONNX export on a tensor-core GPU (INT8/FP16), ROS 2 bag replay with timing |
