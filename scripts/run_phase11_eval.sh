#!/usr/bin/env bash
# Phase 11: official KITTI evaluation (full fixed val split) of every listed checkpoint; skips finished ones.
#   bash scripts/run_phase11_eval.sh p10_lidar_only p7_reliability_dropout ...
#   FP16=1 bash scripts/run_phase11_eval.sh p7_reliability_dropout      # FP16 autocast inference
set -uo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH
PY=.venv/bin/python
WORKERS=${WORKERS:-2}
for run in "$@"; do
  name=$run; flag=""
  [ "${FP16:-0}" = 1 ] && { name=${run}_fp16; flag="--fp16"; }
  [ -f results/evaluation/$name.json ] && { echo "skip $name"; continue; }
  [ -f checkpoints/$run/latest.pt ] || { echo "missing checkpoint $run"; continue; }
  echo "=== $(date +%H:%M:%S) $name"
  $PY scripts/evaluate_kitti.py --checkpoint checkpoints/$run/latest.pt $flag --set runtime.num_workers=$WORKERS 2>&1 \
    | grep -E "\] (native|common)|python port|Error|Traceback" | sed 's/.*evaluate_kitti | //'
done
echo "=== $(date +%H:%M:%S) eval done"
