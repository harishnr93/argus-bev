#!/usr/bin/env bash
# Phase 12: new dataset through py123d - Argoverse 2 Sensor subset -> py123d Arrow logs -> KITTI format -> the
# complete ARGUS-BEV pipeline (stereo cache, zero-shot evaluation, fine-tuning, evaluation, robustness suite).
#   bash scripts/run_av2_py123d.sh                     # all stages (~3.5 h on the GTX 1650 Ti, ~11.5 GB download)
#   STAGES="eval_zs report" bash scripts/run_av2_py123d.sh
# Needs: .venv-py123d (python3 -m venv .venv-py123d && .venv-py123d/bin/pip install "py123d[av2]==0.7.0"),
# the KITTI checkpoints p10_lidar_only / p11_rd_nll_nb / p12_start_32m and the official devkit (build_kitti_devkit.py).
# Data stays outside git: ~/argus_data/{av2,py123d,av2_dump,av2_kitti}; data/av2_native -> ~/argus_data/av2_kitti.
set -uo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH
PY=.venv/bin/python
PYD=.venv-py123d/bin/python
D=${AV2_WORK:-$HOME/argus_data}
STAGES=${STAGES:-"download convert dump export cache eval_zs train eval_ft bench report"}
has() { [[ " $STAGES " == *" $1 "* ]]; }
SET="paths.split_name=av2_subset fusion.feature_cache_dir=data/av2_native/cache/features/av2_rgb_stereo_192x624"

has download && $PYD -I scripts/download_av2_subset.py --out $D/av2 --train 24 --val 12
has convert && AV2_DATA_ROOT=$D/av2 PY123D_DATA_ROOT=$D/py123d $PYD -I scripts/py123d_convert.py dataset=av2-sensor \
  'dataset.parser.splits=[av2-sensor_train,av2-sensor_val]' execution=sequential_executor
has dump && AV2_DATA_ROOT=$D/av2 $PYD -I scripts/py123d_dump.py --data-root $D/py123d --out $D/av2_dump \
  --split av2-sensor_train:2 --split av2-sensor_val:5
if has export; then
  $PY -I scripts/export_py123d_kitti.py --dump $D/av2_dump --out $D/av2_kitti/object --split-name av2_subset \
    --map av2-sensor_train=train --map av2-sensor_val=val
  ln -sfn $D/av2_kitti data/av2_native
fi
has cache && $PY scripts/cache_features.py --root data/av2_native/object --split all --split-name av2_subset \
  --cache-dir data/av2_native/cache/features/av2_rgb_stereo_192x624 --report results/metrics/phase_12/av2_cache_run.json
if has eval_zs; then                                     # KITTI models, zero-shot on AV2 val
  for r in p10_lidar_only p11_rd_nll_nb p12_start_32m; do
    $PY scripts/evaluate_kitti.py --checkpoint checkpoints/$r/latest.pt --root data/av2_native/object --name av2_zs_$r --set $SET
  done
fi
if has train; then
  CONFIG_DIR=configs/av2 PREFIX=av2_ ROOT=data/av2_native/object bash scripts/run_fusion_experiments.sh lidar_only_ft rd_nll_nb_ft
fi
if has eval_ft; then
  for r in av2_lidar_only_ft av2_rd_nll_nb_ft; do
    $PY scripts/evaluate_kitti.py --checkpoint checkpoints/$r/latest.pt --root data/av2_native/object --name $r
  done
fi
if has bench; then
  $PY scripts/run_benchmark.py --suite configs/benchmark/suite_av2.yaml --workers 2
  $PY scripts/aggregate_benchmark.py --suite configs/benchmark/suite_av2.yaml
fi
has report && $PY scripts/report_av2.py
echo "av2 pipeline done"
