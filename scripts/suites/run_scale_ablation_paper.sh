#!/usr/bin/env bash
# Paper-facing scale/global-feature ablation.
#
# This foreground wrapper does not use nohup. It writes to a separate output
# directory so the original experiment results remain untouched.
set -euo pipefail
trap 'rc=$?; echo "[ERROR] line $LINENO exited with status $rc"; exit $rc' ERR

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CKPT="${CKPT:-runs/pretrain/last.ckpt}"
DATA="${DATA:-data/downstream/building_shapes/data/test_5010.shp}"
OUT_DIR="${OUT_DIR:-runs/ijgis_next/scale_ablation_paper}"
SUMMARY_DIR="${SUMMARY_DIR:-runs/ijgis_next/summary_paper}"
MAX_N="${MAX_N:-3000}"
RUN_CLASSIFICATION="${RUN_CLASSIFICATION:-1}"
CLASS_MODES="${CLASS_MODES:-probe}"
PER_CLASS_LIST="${PER_CLASS_LIST:-10 all}"
GLOBAL_MODES="${GLOBAL_MODES:-full no_area none}"
EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-256}"
GPU="${GPU:-0}"
OVERWRITE="${OVERWRITE:-0}"

cd "$ROOT_DIR"
mkdir -p logs

if [[ ! -f "$CKPT" ]]; then
  echo "[ERROR] checkpoint not found: $CKPT" >&2
  exit 1
fi
if [[ ! -f "$DATA" ]]; then
  echo "[ERROR] data file not found: $DATA" >&2
  exit 1
fi

if [[ "$OVERWRITE" != "1" ]] && compgen -G "$OUT_DIR/*.csv" > /dev/null; then
  echo "[ERROR] output CSV already exists in $OUT_DIR" >&2
  echo "        Re-run with OVERWRITE=1 if you intentionally want to overwrite this paper ablation." >&2
  exit 1
fi

echo "===== Paper scale ablation wrapper ====="
echo "root:               $ROOT_DIR"
echo "python:             $PYTHON_BIN"
echo "gpu:                $GPU"
echo "ckpt:               $CKPT"
echo "data:               $DATA"
echo "out_dir:            $OUT_DIR"
echo "summary_dir:        $SUMMARY_DIR"
echo "max_n:              $MAX_N"
echo "global_modes:       $GLOBAL_MODES"
echo "run_classification: $RUN_CLASSIFICATION"
echo "class_modes:        $CLASS_MODES"
echo "per_class:          $PER_CLASS_LIST"
echo "epochs:             $EPOCHS"
echo "batch_size:         $BATCH_SIZE"
echo "========================================"

PYTHON_BIN="$PYTHON_BIN" \
GPU="$GPU" \
CKPT="$CKPT" \
DATA="$DATA" \
OUT_DIR="$OUT_DIR" \
SUMMARY_DIR="$SUMMARY_DIR" \
MAX_N="$MAX_N" \
RUN_CLASSIFICATION="$RUN_CLASSIFICATION" \
CLASS_MODES="$CLASS_MODES" \
PER_CLASS_LIST="$PER_CLASS_LIST" \
GLOBAL_MODES="$GLOBAL_MODES" \
EPOCHS="$EPOCHS" \
BATCH_SIZE="$BATCH_SIZE" \
  bash scripts/suites/run_scale_ablation_suite.sh
