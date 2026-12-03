#!/usr/bin/env bash
# Phase 8: train the STF LiDAR / LiDAR+thermal variants (same split, init = STF LiDAR baseline, same
# 6-epoch schedule) and evaluate each on: clear val, clear test, the adverse-weather splits, and - for
# thermal variants - clear test and dense fog with thermal removed (fusion.drop_thermal=true).
#   bash scripts/run_thermal_experiments.sh                       # all four variants
#   bash scripts/run_thermal_experiments.sh lidar_thermal_concat  # a subset
# Logs: checkpoints/stf_<v>_stdout.log; reports: results/detection/stf_<v>/eval_latest_<tag>.json
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH
PY=.venv/bin/python
ROOT=data/seeingthroughfog_native
VARIANTS=("${@:-lidar_only lidar_thermal_concat lidar_thermal_attention lidar_thermal_reliability}")
declare -A WEATHER=(
  [dense_fog]="dense_fog_day dense_fog_night"
  [light_fog]="light_fog_day light_fog_night"
  [snow]="snow_day snow_night"
  [rain]="rain"
)
evaluate() {  # run tag [extra args...]
  local run=$1 tag=$2; shift 2
  $PY scripts/evaluate_detector.py --checkpoint checkpoints/$run/latest.pt --root $ROOT --tag $tag "$@" 2>&1 \
    | grep -E "3d_moderate_iou0.7|bev_moderate_iou0.7|Error" | sed "s/.*evaluate_detector | /  [$tag] /"
}
for v in ${VARIANTS[@]}; do
  run=stf_${v}
  if [ ! -f checkpoints/$run/latest.pt ]; then
    echo "=== $(date +%H:%M:%S) training $run"
    $PY -m argus_bev.training.train_detector --config configs/stf/$v.yaml --root $ROOT > checkpoints/${run}_stdout.log 2>&1
    grep -E "epoch [0-9]+:|done" checkpoints/${run}_stdout.log | sed 's/.*train_detector | //'
  fi
  echo "=== $(date +%H:%M:%S) evaluating $run"
  evaluate $run val_clear
  evaluate $run test_clear --split test
  for w in "${!WEATHER[@]}"; do
    evaluate $run $w --stf-splits ${WEATHER[$w]}
  done
  if [ "$v" != "lidar_only" ]; then
    evaluate $run test_clear_no_thermal --split test --set fusion.drop_thermal=true
    evaluate $run dense_fog_no_thermal --stf-splits ${WEATHER[dense_fog]} --set fusion.drop_thermal=true
  fi
  mkdir -p results/detection/$run
  cp checkpoints/$run/{history.json,train_log.jsonl,config.yaml} results/detection/$run/ 2>/dev/null || true
  cp checkpoints/${run}_stdout.log results/detection/$run/train_stdout.log
done
echo "=== $(date +%H:%M:%S) all done"
