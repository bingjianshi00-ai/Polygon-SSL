#!/usr/bin/env bash
# Data-scaling sweep: 4 single-GPU pretraining runs in parallel (GPU 0-3),
# one corpus size per GPU, identical hyperparameters. Writes only to
# runs/ijgis_next/scaling/. Does not touch original experiment artifacts.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
PY="${PYTHON_BIN:-python}"
LOG=runs/ijgis_next/scaling/logs
mkdir -p "$LOG"

names=(0p2M 0p5M 1p0M 2p0M)
gpus=(0 1 2 3)
pids=()
for i in "${!names[@]}"; do
  name=${names[$i]}; g=${gpus[$i]}
  CUDA_VISIBLE_DEVICES=$g nohup "$PY" scripts/pretrain.py \
      --config "configs/pretrain_scale_${name}.yaml" \
      > "$LOG/train_${name}.log" 2>&1 &
  pids+=($!)
  echo "$(date +%H:%M:%S) launched ${name} on GPU ${g} pid $!"
  sleep 25   # stagger startup so the 4 data loaders don't collide
done

echo "waiting on pids: ${pids[*]}"
fail=0
for p in "${pids[@]}"; do
  wait "$p" || fail=$((fail+1))
done
echo "ALL_SCALING_RUNS_DONE failures=${fail}"
