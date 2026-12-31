#!/usr/bin/env bash
# Run the first downstream validation suite:
#   1) retrieval / invariance metrics
#   2) label-efficiency shape classification for probe, scratch, finetune
set -euo pipefail
trap 'rc=$?; echo "[ERROR] line $LINENO exited with status $rc"; exit $rc' ERR

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
GPU="${GPU:-0}"
CKPT="${CKPT:-runs/pretrain/last.ckpt}"
DATA="${DATA:-data/downstream/building_shapes/data/test_5010.shp}"
OUT_DIR="${OUT_DIR:-runs/eval_shape_suite}"
EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-256}"
MAX_N="${MAX_N:-5000}"

cd "$ROOT_DIR"
mkdir -p "$OUT_DIR"

echo "===== Shape evaluation suite ====="
echo "time:      $(date '+%F %T')"
echo "python:    $PYTHON_BIN"
echo "gpu:       $GPU"
echo "ckpt:      $CKPT"
echo "data:      $DATA"
echo "out_dir:   $OUT_DIR"
echo "epochs:    $EPOCHS"
echo "batch:     $BATCH_SIZE"
echo "max_n:     $MAX_N"
echo "=================================="

echo
echo "===== [1/2] Retrieval / invariance ====="
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" scripts/eval_retrieval.py \
  --ckpt "$CKPT" \
  --data "$DATA" \
  --max-n "$MAX_N" \
  --out "$OUT_DIR/retrieval_embeddings.npz" \
  --metrics-csv "$OUT_DIR/retrieval_metrics.csv"

echo
echo "===== [2/2] Shape classification label-efficiency ====="
RESULTS_CSV="$OUT_DIR/shape_cls_results.csv"
rm -f "$RESULTS_CSV"

for mode in probe scratch finetune; do
  for k in 5 10 50 all; do
    echo
    echo "----- mode=$mode per_class=$k -----"
    args=(
      scripts/linear_probe.py
      --data "$DATA"
      --epochs "$EPOCHS"
      --batch-size "$BATCH_SIZE"
      --run-dir "$OUT_DIR/shape_cls"
      --results-csv "$RESULTS_CSV"
    )
    if [[ "$k" != "all" ]]; then
      args+=(--per-class "$k")
    fi
    case "$mode" in
      probe)
        args+=(--ckpt "$CKPT")
        ;;
      scratch)
        args+=(--scratch)
        ;;
      finetune)
        args+=(--ckpt "$CKPT" --finetune)
        ;;
      *)
        echo "unknown mode: $mode" >&2
        exit 1
        ;;
    esac
    CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" "${args[@]}"
  done
done

echo
echo "===== Summary ====="
"$PYTHON_BIN" scripts/summarize_shape_eval.py --dir "$OUT_DIR"
echo "done: $(date '+%F %T')"
