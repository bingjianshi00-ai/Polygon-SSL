#!/usr/bin/env bash
# One seed42 pretraining run, followed by none-input supervised finetuning.
# Usage: bash scripts/suites/run_none_mask010_finetune.sh [all|pretrain|finetune]
# Optional: GPUS=0,1,2,3 FINETUNE_SEED=42 PER_CLASS=all PYTHON_BIN=...
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
PYTHON_BIN="${PYTHON_BIN:-python}"
export CUDA_VISIBLE_DEVICES="${GPUS:-0,1,2,3}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
STAGE="${1:-all}"
FINETUNE_SEED="${FINETUNE_SEED:-42}"
PER_CLASS="${PER_CLASS:-all}"
RUN_ROOT="runs/none_mask010_4gpu_80k"
CKPT="$RUN_ROOT/pretrain/seed42/step0080000.ckpt"
FT_DIR="$RUN_ROOT/finetune/seed${FINETUNE_SEED}_pc${PER_CLASS}"

case "$STAGE" in
  all|pretrain|finetune) ;;
  *) echo "Usage: $0 [all|pretrain|finetune]" >&2; exit 2 ;;
esac
case "$FINETUNE_SEED" in
  42|43|44|45|46) ;;
  *) echo "FINETUNE_SEED must be 42, 43, 44, 45, or 46" >&2; exit 2 ;;
esac
case "$PER_CLASS" in
  all|5|10|50) ;;
  *) echo "PER_CLASS must be all, 5, 10, or 50" >&2; exit 2 ;;
esac

if [[ "$STAGE" == all || "$STAGE" == pretrain ]]; then
  if [[ -d "$RUN_ROOT/pretrain/seed42" ]]; then
    echo "Pretraining directory already exists; use scripts/pretrain.py --resume with this experiment's checkpoint to continue." >&2
    exit 1
  fi
  "$PYTHON_BIN" scripts/pretrain.py --config configs/pretrain_none_mask010_4gpu.yaml
fi

if [[ "$STAGE" == all || "$STAGE" == finetune ]]; then
  [[ -f "$CKPT" ]] || { echo "Missing 80k checkpoint: $CKPT" >&2; exit 1; }
  # The DDP finetuning entry point requires a saved split. Reuse the exact
  # split from the existing none80 experiment for a paired comparison.
  "$PYTHON_BIN" - "$FT_DIR" "$FINETUNE_SEED" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
seed = sys.argv[2]
plan = json.loads(Path('configs/ablation_none80_finetune_v1/paper_evaluation.json').read_text())
split = plan['splits'][seed]
out.mkdir(parents=True, exist_ok=False)
(out / f'split_seed{seed}.json').write_text(json.dumps(split, indent=2) + '\n')
PY
  extra=()
  if [[ "$PER_CLASS" != all ]]; then
    extra+=(--per-class "$PER_CLASS")
  fi
  "$PYTHON_BIN" -m torch.distributed.run \
    --standalone --nnodes=1 --nproc_per_node=4 \
    scripts/finetune_shape_ddp.py \
    --ckpt "$CKPT" \
    --data data/downstream/building_shapes/data/test_5010.shp \
    --global-mode none --finetune \
    --expect-world-size 4 --accelerator gpu \
    --seed "$FINETUNE_SEED" --split-seed "$FINETUNE_SEED" \
    --epochs 100 --batch-size 768 \
    --lr 0.001 --encoder-lr 0.0001 \
    --precision bf16-mixed --num-workers 4 \
    --run-dir "$FT_DIR" \
    --results-csv "$FT_DIR/metrics.csv" \
    --predictions-csv "$FT_DIR/predictions.csv" \
    "${extra[@]}"
fi
