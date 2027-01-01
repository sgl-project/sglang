#!/usr/bin/env bash
# Pure prefill: --disable-radix-cache is optional when prefix reuse is low.
# AISBench normal mode builds or reuses 16K prompts from tools/GSM8K.jsonl.
set -euo pipefail

AISBENCH=/workspace/bringup/aisbench
# Adjust these in the P trial copy for the TTFT target.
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
    --output_len 1 \
    --data_num "$REQUESTS" \
    --concurrency "$CONCURRENCY" \
    --dataset_type normal \
    --request_rate 0 \
    --npu_num 8 \
    --seed 1 \
    --test_type stream
