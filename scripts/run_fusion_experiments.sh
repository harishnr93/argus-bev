#!/usr/bin/env bash
# Train each listed variant (same split, init and schedule) and evaluate it on the full val split.
#   bash scripts/run_fusion_experiments.sh                                   # Phase 5: configs/fusion, runs fusion_<v>
#   CONFIG_DIR=configs/attention PREFIX=p6_ bash scripts/run_fusion_experiments.sh concat fixed_weight attention
# Logs: checkpoints/<run>_stdout.log; results copied to results/detection/<run>/.
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH
PY=.venv/bin/python
ROOT=${ROOT:-data/kitti_native/object}
CONFIG_DIR=${CONFIG_DIR:-configs/fusion}
PREFIX=${PREFIX:-fusion_}
VARIANTS=("${@:-lidar_only lidar_rgb lidar_rgb_depth lidar_rgb_depth_fixed}")
for v in ${VARIANTS[@]}; do
  run=${PREFIX}${v}
  echo "=== $(date +%H:%M:%S) training $run"
  $PY -m argus_bev.training.train_detector --config $CONFIG_DIR/$v.yaml --root $ROOT > checkpoints/${run}_stdout.log 2>&1
  grep -E "epoch [0-9]+:|done" checkpoints/${run}_stdout.log | sed 's/.*train_detector | //'
  echo "=== $(date +%H:%M:%S) evaluating $run"
  $PY scripts/evaluate_detector.py --checkpoint checkpoints/$run/latest.pt --root $ROOT 2>&1 | grep -E "iou0|stages" | sed 's/.*evaluate_detector | //'
  mkdir -p results/detection/$run
  cp checkpoints/$run/{history.json,train_log.jsonl,config.yaml} results/detection/$run/
  cp checkpoints/${run}_stdout.log results/detection/$run/train_stdout.log
done
echo "=== $(date +%H:%M:%S) all done"
