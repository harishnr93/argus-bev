#!/usr/bin/env bash
# Phase 10 robustness benchmark, end to end (resumable: finished (model, condition) results are skipped).
#   bash scripts/run_phase10.sh            # everything
#   STAGES="bench aggregate plots" bash scripts/run_phase10.sh
# Stages: train (the two KITTI baselines + the STF reliability model without dropout), bench, profile,
# aggregate, plots, failures, gif. Needs the Phase 4/7/8/9 checkpoints (see docs/phases/phase_10_robustness_benchmark.md).
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH
PY=.venv/bin/python
STAGES=${STAGES:-"train bench profile aggregate plots failures gif"}
SUITES="configs/benchmark/suite_kitti.yaml configs/benchmark/suite_stf.yaml configs/benchmark/suite_kitti_uncertainty.yaml"
has() { [[ " $STAGES " == *" $1 "* ]]; }
if has train; then
  [ -f checkpoints/p10_lidar_only/latest.pt ] && [ -f checkpoints/p10_concat/latest.pt ] || \
    CONFIG_DIR=configs/benchmark PREFIX=p10_ bash scripts/run_fusion_experiments.sh lidar_only concat
  [ -f checkpoints/stf_lidar_thermal_reliability_nodrop/latest.pt ] || bash scripts/run_thermal_experiments.sh lidar_thermal_reliability_nodrop
fi
for s in $SUITES; do
  has bench && $PY scripts/run_benchmark.py --suite $s
  has profile && $PY scripts/profile_benchmark.py --suite $s
  has aggregate && $PY scripts/aggregate_benchmark.py --suite $s
  has plots && $PY scripts/visualize_benchmark.py plots --suite $s
  has failures && $PY scripts/visualize_benchmark.py failures --suite $s
  has gif && [[ $s != *uncertainty* ]] && $PY scripts/visualize_benchmark.py gif --suite $s
done
echo "=== $(date +%H:%M:%S) phase 10 done"
