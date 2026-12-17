#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
SOURCE="data/direct_test"
OUT="log2/st_direct_eval"
mkdir -p "$OUT"
worker() {
    local city="$1" gpu="$2"
    python -B -u tools/direct_eval/evaluate.py run --source "$SOURCE" --out "$OUT" --city "$city" --gpu-id "$gpu" --stage smoke
    python -B -u tools/direct_eval/evaluate.py run --source "$SOURCE" --out "$OUT" --city "$city" --gpu-id "$gpu" --stage formal
}
worker bj "${1:-0}" > "$OUT/bj_worker.log" 2>&1 &
B=$!
worker porto "${2:-1}" > "$OUT/porto_worker.log" 2>&1 &
P=$!
echo "Inference only. BJ PID=$B; Porto PID=$P; logs=$OUT"
status=0
wait "$B" || status=1
wait "$P" || status=1
if [ "$status" -ne 0 ]; then
    echo "Inspect worker logs. Completed compatible models are resumable."
    exit 1
fi
python -B -u tools/direct_eval/evaluate.py export --source "$SOURCE" --out "$OUT"
