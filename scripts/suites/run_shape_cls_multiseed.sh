#!/usr/bin/env bash
# Repeat the Yan building-shape label-efficiency experiment over multiple seeds.
set -euo pipefail
trap 'rc=$?; echo "[ERROR] line $LINENO exited with status $rc"; exit $rc' ERR

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
GPU="${GPU:-0}"
CKPT="${CKPT:-runs/pretrain/last.ckpt}"
DATA="${DATA:-data/downstream/building_shapes/data/test_5010.shp}"
OUT_DIR="${OUT_DIR:-runs/ijgis_next/shape_cls_multiseed}"
SUMMARY_DIR="${SUMMARY_DIR:-runs/ijgis_next/summary}"
SEEDS="${SEEDS:-42 43 44 45 46}"
PER_CLASS_LIST="${PER_CLASS_LIST:-5 10 50 all}"
MODES="${MODES:-probe scratch finetune}"
GLOBAL_MODE="${GLOBAL_MODE:-full}"
EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-256}"

cd "$ROOT_DIR"
mkdir -p "$OUT_DIR" "$SUMMARY_DIR"

RESULTS_CSV="$OUT_DIR/shape_cls_results.csv"
rm -f "$RESULTS_CSV"

echo "===== Multi-seed shape classification ====="
echo "python:      $PYTHON_BIN"
echo "gpu:         $GPU"
echo "ckpt:        $CKPT"
echo "data:        $DATA"
echo "out_dir:     $OUT_DIR"
echo "seeds:       $SEEDS"
echo "modes:       $MODES"
echo "per_class:   $PER_CLASS_LIST"
echo "global_mode: $GLOBAL_MODE"
echo "epochs:      $EPOCHS"
echo "batch:       $BATCH_SIZE"
echo "==========================================="

for seed in $SEEDS; do
  for mode in $MODES; do
    for k in $PER_CLASS_LIST; do
      echo
      echo "----- seed=$seed mode=$mode per_class=$k global_mode=$GLOBAL_MODE -----"
      args=(
        scripts/linear_probe.py
        --data "$DATA"
        --seed "$seed"
        --global-mode "$GLOBAL_MODE"
        --epochs "$EPOCHS"
        --batch-size "$BATCH_SIZE"
        --run-dir "$OUT_DIR/shape_cls"
        --results-csv "$RESULTS_CSV"
      )
      if [[ "$k" != "all" ]]; then
        args+=(--per-class "$k")
      fi
      case "$mode" in
        probe) args+=(--ckpt "$CKPT") ;;
        scratch) args+=(--scratch) ;;
        finetune) args+=(--ckpt "$CKPT" --finetune) ;;
        *) echo "unknown mode: $mode" >&2; exit 1 ;;
      esac
      CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" "${args[@]}"
    done
  done
done

"$PYTHON_BIN" scripts/summarize_experiment_tables.py \
  --shape-cls "$RESULTS_CSV" \
  --out-dir "$SUMMARY_DIR"

echo "done: $(date '+%F %T')"
