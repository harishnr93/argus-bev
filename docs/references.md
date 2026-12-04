# References

[README](../README.md)

- A. Geiger, P. Lenz, R. Urtasun. *Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite.* CVPR 2012. [cvlibs.net/datasets/kitti](https://www.cvlibs.net/datasets/kitti/)
- A. H. Lang et al. *PointPillars: Fast Encoders for Object Detection from Point Clouds.* CVPR 2019. [arXiv:1812.05784](https://arxiv.org/abs/1812.05784)
- T. Yin, X. Zhou, P. Krähenbühl. *Center-based 3D Object Detection and Tracking.* CVPR 2021. [arXiv:2006.11275](https://arxiv.org/abs/2006.11275)
- X. Zhou, D. Wang, P. Krähenbühl. *Objects as Points.* 2019. [arXiv:1904.07850](https://arxiv.org/abs/1904.07850)
- A. Geiger, P. Lenz, R. Urtasun. KITTI object development kit (`evaluate_object.cpp`), used unmodified apart from file I/O. [cvlibs.net/datasets/kitti/eval_object.php](https://www.cvlibs.net/datasets/kitti/eval_object.php)
- A. Simonelli et al. *Disentangling Monocular 3D Object Detection* (AP\|R40). ICCV 2019. [arXiv:1905.12365](https://arxiv.org/abs/1905.12365)
- H. Hirschmüller. *Stereo Processing by Semiglobal Matching and Mutual Information.* TPAMI 2008. [doi:10.1109/TPAMI.2007.1166](https://doi.org/10.1109/TPAMI.2007.1166)
- K. He et al. *Deep Residual Learning for Image Recognition.* CVPR 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
- Y. Wang et al. *Pseudo-LiDAR from Visual Depth Estimation.* CVPR 2019. [arXiv:1812.07179](https://arxiv.org/abs/1812.07179)
- J. Philion, S. Fidler. *Lift, Splat, Shoot.* ECCV 2020. [arXiv:2008.05085](https://arxiv.org/abs/2008.05085)
- Z. Liu et al. *BEVFusion: Multi-Task Multi-Sensor Fusion with Unified Bird's-Eye View Representation.* ICRA 2023. [arXiv:2205.13542](https://arxiv.org/abs/2205.13542)
- X. Bai et al. *TransFusion: Robust LiDAR-Camera Fusion for 3D Object Detection with Transformers.* CVPR 2022. [arXiv:2203.11496](https://arxiv.org/abs/2203.11496)
- Z. Liu et al. *Swin Transformer* (window attention, relative position bias). ICCV 2021. [arXiv:2103.14030](https://arxiv.org/abs/2103.14030)
- N. Neverova et al. *ModDrop: Adaptive Multi-Modal Gesture Recognition* (modality dropout). TPAMI 2016. [arXiv:1501.00102](https://arxiv.org/abs/1501.00102)
- D. Hendrycks, T. Dietterich. *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations.* ICLR 2019. [arXiv:1903.12261](https://arxiv.org/abs/1903.12261)
- A. Kendall, Y. Gal. *What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?* NeurIPS 2017. [arXiv:1703.04977](https://arxiv.org/abs/1703.04977)
- M. Seitzer et al. *On the Pitfalls of Heteroscedastic Uncertainty Estimation with Probabilistic Neural Networks* (β-NLL). ICLR 2022. [arXiv:2203.09168](https://arxiv.org/abs/2203.09168)
- V. Kuleshov, N. Fenner, S. Ermon. *Accurate Uncertainties for Deep Learning Using Calibrated Regression.* ICML 2018. [arXiv:1807.00263](https://arxiv.org/abs/1807.00263)
- D. Levi et al. *Evaluating and Calibrating Uncertainty Prediction in Regression Tasks* (ENCE). 2019. [arXiv:1905.11659](https://arxiv.org/abs/1905.11659)
- K. V. Mardia, P. E. Jupp. *Directional Statistics.* Wiley 2000 (von Mises distribution).

- M. Bijelic et al. *Seeing Through Fog Without Seeing Fog: Deep Multimodal Sensor Fusion in Unseen Adverse Weather.* CVPR 2020. [arXiv:1902.08913](https://arxiv.org/abs/1902.08913)
- B. Wilson et al. *Argoverse 2: Next Generation Datasets for Self-Driving Perception and Forecasting.* NeurIPS Datasets and Benchmarks 2021. [arXiv:2301.00493](https://arxiv.org/abs/2301.00493)
- py123d: unified API and Arrow format for driving datasets (Apache-2.0). [github.com/kesai-labs/py123d](https://github.com/kesai-labs/py123d) · [kesai.eu/py123d](https://kesai.eu/py123d/)

ARGUS-BEV is an independent implementation inspired by these works. The only code derived from third-party code is the Python port of the KITTI devkit evaluation (`argus_bev/evaluation/kitti_official.py`). It does not reproduce their published results. Dataset and software licences: [README](../README.md#datasets-third-party-software-and-licences).
