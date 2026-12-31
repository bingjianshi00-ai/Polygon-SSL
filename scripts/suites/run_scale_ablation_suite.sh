#!/usr/bin/env bash
# Evaluate how much absolute/global geometry contributes to invariance and probing.
set -euo pipefail
trap 'rc=$?; echo "[ERROR] line $LINENO exited with status $rc"; exit $rc' ERR

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
GPU="${GPU:-0}"
CKPT="${CKPT:-runs/pretrain/last.ckpt}"
DATA="${DATA:-data/downstream/building_shapes/data/test_5010.shp}"
OUT_DIR="${OUT_DIR:-runs/ijgis_next/scale_ablation}"
SUMMARY_DIR="${SUMMARY_DIR:-runs/ijgis_next/summary}"
SEED="${SEED:-42}"
MAX_N="${MAX_N:-5000}"
GLOBAL_MODES="${GLOBAL_MODES:-full no_area none}"
RUN_CLASSIFICATION="${RUN_CLASSIFICATION:-1}"
CLASS_MODES="${CLASS_MODES:-probe}"
PER_CLASS_LIST="${PER_CLASS_LIST:-10 all}"
EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-256}"

cd "$ROOT_DIR"
mkdir -p "$OUT_DIR" "$SUMMARY_DIR"

SHAPE_CSVS=()
RETRIEVAL_CSVS=()

echo "===== Scale/global-feature ablation ====="
echo "python:             $PYTHON_BIN"
echo "gpu:                $GPU"
echo "ckpt:               $CKPT"
echo "data:               $DATA"
echo "out_dir:            $OUT_DIR"
echo "seed:               $SEED"
echo "max_n:              $MAX_N"
echo "global_modes:       $GLOBAL_MODES"
echo "run_classification: $RUN_CLASSIFICATION"
echo "========================================="

for gm in $GLOBAL_MODES; do
  echo
  echo "===== retrieval global_mode=$gm ====="
  RET_CSV="$OUT_DIR/retrieval_${gm}.csv"
  RET_NPZ="$OUT_DIR/retrieval_${gm}.npz"
  CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" scripts/eval_retrieval.py \
    --ckpt "$CKPT" \
    --data "$DATA" \
    --seed "$SEED" \
    --allow-tokenizer-override --global-mode "$gm" \
    --max-n "$MAX_N" \
    --out "$RET_NPZ" \
    --metrics-csv "$RET_CSV"
  RETRIEVAL_CSVS+=("$RET_CSV")

  if [[ "$RUN_CLASSIFICATION" == "1" ]]; then
    CLS_CSV="$OUT_DIR/shape_cls_${gm}.csv"
    rm -f "$CLS_CSV"
    for mode in $CLASS_MODES; do
      for k in $PER_CLASS_LIST; do
        echo
        echo "----- classification global_mode=$gm mode=$mode per_class=$k -----"
        args=(
          scripts/linear_probe.py
          --data "$DATA"
          --seed "$SEED"
          --allow-tokenizer-override --global-mode "$gm"
          --epochs "$EPOCHS"
          --batch-size "$BATCH_SIZE"
          --run-dir "$OUT_DIR/shape_cls_${gm}"
          --results-csv "$CLS_CSV"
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
    SHAPE_CSVS+=("$CLS_CSV")
  fi
done

"$PYTHON_BIN" scripts/summarize_experiment_tables.py \
  --shape-cls "${SHAPE_CSVS[@]}" \
  --retrieval "${RETRIEVAL_CSVS[@]}" \
  --out-dir "$SUMMARY_DIR"

echo "done: $(date '+%F %T')"
