#!/usr/bin/env bash
# Classic descriptor baselines for the Yan building-shape dataset.
#
# Outputs are written to runs/ijgis_next/classic_baselines by default and do not
# overwrite the original Polygon-SSL experiment directories.
set -euo pipefail
trap 'rc=$?; echo "[ERROR] line $LINENO exited with status $rc"; exit $rc' ERR

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA="${DATA:-data/downstream/building_shapes/data/test_5010.shp}"
OUT_DIR="${OUT_DIR:-runs/ijgis_next/classic_baselines}"
SEED="${SEED:-42}"
MAX_N="${MAX_N:-3000}"
PER_CLASS_LIST="${PER_CLASS_LIST:-5 10 50 all}"
DESCRIPTORS="${DESCRIPTORS:-geom fourier turning all}"
CLASSIFIERS="${CLASSIFIERS:-logistic rbf_svm}"
RUN_CLASSIFICATION="${RUN_CLASSIFICATION:-1}"
RUN_RETRIEVAL="${RUN_RETRIEVAL:-1}"

cd "$ROOT_DIR"
mkdir -p "$OUT_DIR"

echo "===== Classic shape descriptor baselines ====="
echo "python:        $PYTHON_BIN"
echo "data:          $DATA"
echo "out_dir:       $OUT_DIR"
echo "seed:          $SEED"
echo "max_n:         $MAX_N"
echo "per_class:     $PER_CLASS_LIST"
echo "descriptors:   $DESCRIPTORS"
echo "classifiers:   $CLASSIFIERS"
echo "classification:$RUN_CLASSIFICATION"
echo "retrieval:     $RUN_RETRIEVAL"
echo "=============================================="

args=(
  scripts/eval_classic_shape_baselines.py
  --data "$DATA"
  --out-dir "$OUT_DIR"
  --seed "$SEED"
  --max-n "$MAX_N"
  --per-class-list $PER_CLASS_LIST
  --descriptors $DESCRIPTORS
  --classifiers $CLASSIFIERS
)

if [[ "$RUN_CLASSIFICATION" != "1" ]]; then
  args+=(--skip-classification)
fi
if [[ "$RUN_RETRIEVAL" != "1" ]]; then
  args+=(--skip-retrieval)
fi

"$PYTHON_BIN" "${args[@]}"

echo "done: $(date '+%F %T')"
