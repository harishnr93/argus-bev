#!/usr/bin/env bash
# Phase 11: final quantitative evaluation and GTX 1650 Ti optimisation (resumable; ~9 h on the GTX 1650 Ti).
#   bash scripts/run_phase11.sh                         # all stages
#   STAGES="eval report" bash scripts/run_phase11.sh    # a subset
# Needs: the Phase 4-10 checkpoints (checkpoints/<run>/latest.pt), the KITTI native copy and the official devkit
# (python scripts/build_kitti_devkit.py). Every stage skips work whose output already exists, except profiling.
# Stages:
#   train     6 new KITTI runs (configs/phase11): LiDAR + RGB, rel. + dropout with 3x3 supervision (L1 / NLL x,y,z),
#             E 16, window 8, 64 x 64 BEV - same Phase 7 protocol (Phase 4 init, 6 epochs, degradation mix)
#   eval      official devkit evaluation of every model on its fixed val split (FP32), FP16 for three models
#   bench     Phase 10 robustness suite for the final model (configs/benchmark/suite_kitti_final.yaml) + aggregation
#   profile   isolated stage latency (FP32 / FP16), training step, scaling sweep vs 4 GB, cached-encoder check
#   report    tables (results/evaluation/tables), Pareto / stage / scaling / PR figures, failure gallery + GIF
set -uo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH
PY=.venv/bin/python
STAGES=${STAGES:-"train eval bench profile report"}
FINAL=${FINAL:-p11_rd_nll_nb}
has() { [[ " $STAGES " == *" $1 "* ]]; }
KITTI_EVAL="pillars_car_r46 fusion_lidar_only fusion_lidar_rgb fusion_lidar_rgb_depth fusion_lidar_rgb_depth_fixed
  p6_concat p6_fixed_weight p6_attention p10_lidar_only p10_concat p7_fixed p7_attention p7_reliability p7_reliability_entropy
  p7_reliability_dropout p9_l1_baseline p9_nll_xyz p9_l1_nb p9_nll_xyz_nb
  p11_lidar_rgb p11_rd_l1_nb p11_rd_nll_nb p11_rd_e16 p11_rd_w8 p11_rd_bev64"
STF_EVAL="stf_lidar_only stf_lidar_thermal_concat stf_lidar_thermal_attention stf_lidar_thermal_reliability_nodrop
  stf_lidar_thermal_reliability"
PROFILE_RUNS="p10_lidar_only p11_lidar_rgb p10_concat p7_fixed p7_attention p7_reliability p7_reliability_dropout p11_rd_nll_nb
  p11_rd_e16 p11_rd_w8 p11_rd_bev64 stf_lidar_only stf_lidar_thermal_reliability"

[ -x third_party/kitti_devkit/evaluate_object_offline ] || $PY scripts/build_kitti_devkit.py

if has train; then
  CONFIG_DIR=configs/phase11 PREFIX=p11_ bash scripts/run_fusion_experiments.sh lidar_rgb rd_l1_nb rd_nll_nb rd_e16 rd_w8 rd_bev64
fi
if has eval; then
  bash scripts/run_phase11_eval.sh $KITTI_EVAL $STF_EVAL
  FP16=1 bash scripts/run_phase11_eval.sh p10_lidar_only p7_reliability_dropout $FINAL
fi
if has bench; then
  mkdir -p checkpoints/p10_bench/kitti_final
  for m in lidar_only reliability_dropout; do                  # reuse the Phase 10 KITTI results of the two references
    [ -e checkpoints/p10_bench/kitti_final/$m ] || ln -s ../kitti/$m checkpoints/p10_bench/kitti_final/$m
  done
  $PY scripts/run_benchmark.py --suite configs/benchmark/suite_kitti_final.yaml --workers 3
  $PY scripts/aggregate_benchmark.py --suite configs/benchmark/suite_kitti_final.yaml
fi
if has profile; then                                           # needs an otherwise idle GPU
  $PY scripts/profile_phase11.py stages --runs $PROFILE_RUNS
  $PY scripts/profile_phase11.py train --runs $PROFILE_RUNS
  $PY scripts/profile_phase11.py scaling
  $PY scripts/profile_phase11.py cache --runs p7_reliability_dropout
fi
if has report; then
  $PY scripts/report_phase11.py $FINAL
  $PY scripts/failures_phase11.py --name $FINAL --gif 24
  $PY scripts/failures_phase11.py --name p10_lidar_only
fi
echo "phase 11 done"
