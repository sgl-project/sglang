#!/usr/bin/env bash
set -euo pipefail

root=$(git rev-parse --show-toplevel)
bench="$root/benchmark/kernels/fused_moe_triton"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="$root/python${PYTHONPATH:+:$PYTHONPATH}"
model=${MODEL:-ibm-granite/granite-3.1-3b-a800m-instruct}
dtype=${DTYPE:-auto}
results=$(realpath -e "${1:?pass the Results directory from verify_cold_timing.sh}")
version=$(python -c "import triton; print('triton_' + triton.__version__.replace('.','_'))")
shopt -s nullglob
for mode in warm cold; do
    files=("$results/$mode/configs/$version"/E=*.json)
    if (( ${#files[@]} != 1 )); then
        echo "Expected one $mode config for $version, found ${#files[@]}" >&2
        exit 1
    fi
    echo "Checking ${files[0]}"
    SGLANG_MOE_CONFIG_DIR="$results/$mode" python "$bench/tuning_fused_moe_triton.py" \
        --model "$model" --tp-size 1 --dtype "$dtype" --batch-size 1 --l2-state cold \
        --require-config-file "${files[0]}" |& tee "$results/rescore-$mode-verified.log"
    python - "${files[0]}" "$results/rescore-$mode-verified.log" <<'PY'
import ast, json, math, re, sys
from pathlib import Path
expected = json.loads(Path(sys.argv[1]).read_text())['1']
log = Path(sys.argv[2]).read_text()
assert ast.literal_eval(re.search(r'Batch size: 1, config: (.+)', log)[1]) == expected
latency = float(re.search(r'Kernel time:\s+([0-9.]+) us', log)[1])
assert math.isfinite(latency) and latency > 0
PY
    echo "Verified ${files[0]} for batch 1" | tee -a "$results/rescore-$mode-verified.log"
done
echo "Results: $results"
