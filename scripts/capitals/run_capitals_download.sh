#!/usr/bin/env bash
# Parallel capital download: 8 workers, each a disjoint subset (round-robin),
# all writing per-capital caches to data/capitals/raw/ (cached -> skipped).
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
PY="${PYTHON_BIN:-python}"
LOG=runs/capitals_logs; mkdir -p "$LOG"
W=${W:-10}
pids=()
for i in $(seq 0 $((W-1))); do
  "$PY" -u scripts/capitals/download_capitals_overture.py --skip-combine --worker "$i" --num-workers "$W" \
      > "$LOG/worker_$i.log" 2>&1 &
  pids+=($!)
  echo "worker $i pid $!"
done
for p in "${pids[@]}"; do wait "$p"; done
echo "ALL_WORKERS_DONE; combining..."
"$PY" scripts/capitals/download_capitals_overture.py > "$LOG/combine.log" 2>&1
echo "COMBINE_DONE"
tail -4 "$LOG/combine.log"
