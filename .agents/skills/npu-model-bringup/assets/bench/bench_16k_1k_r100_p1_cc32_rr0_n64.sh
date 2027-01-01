#!/usr/bin/env bash
# Pure decode: serve with radix enabled. The first report is prefix warmup.
# --prefix_seed selects one question from tools/GSM8K.jsonl for the shared 16K prefix.
set -euo pipefail

AISBENCH=/workspace/bringup/aisbench
# Adjust these in the D trial copy for the TPOT target.
CONCURRENCY=32
REQUESTS=64
cd "$AISBENCH/tools"
export PATH="$AISBENCH/bin:$PATH"
export NO_PROXY=127.0.0.1,localhost
export no_proxy="$NO_PROXY"

mkdir -p "$HOME/logs"
exec 9>"$HOME/logs/bench-l1.lock"
flock -n 9 || { printf 'AISBench is busy.\n' >&2; exit 1; }

exec python3 aisbench_test.py \
    --input_len 16384 \
    --output_len 1024 \
    --data_num "$REQUESTS" \
    --concurrency "$CONCURRENCY" \
    --dataset_type prefix_cache \
    --repeat_rate 100% \
    --prefix_num 1 \
    --prefix_seed 42 \
    --prefix_test \
    --dp 16 \
    --request_rate 0 \
    --npu_num 8 \
    --seed 1 \
    --test_type stream
