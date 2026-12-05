#!/usr/bin/env bash
set -euo pipefail

root=$(git rev-parse --show-toplevel)
bench="$root/benchmark/kernels/fused_moe_triton"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="$root/python${PYTHONPATH:+:$PYTHONPATH}"
model=${MODEL:-ibm-granite/granite-3.1-3b-a800m-instruct}
dtype=${DTYPE:-auto}
results=$(mktemp -d "${TMPDIR:-/tmp}/sglang-moe-l2.XXXXXXXXXX")
echo "Results: $results"
git -C "$root" rev-parse HEAD | tee "$results/commit.txt"
nvidia-smi | tee "$results/nvidia-smi.txt"
python - <<'PY' | tee "$results/environment.txt"
import ray, torch, triton
assert torch.cuda.device_count() == 1 and torch.version.cuda, "Select one NVIDIA GPU"
print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda, triton.__version__, ray.__version__)
PY
printf 'model=%s\ndtype=%s\n' "$model" "$dtype" >> "$results/environment.txt"
python -m pytest -q "$bench/test_cold_timing.py" \
    "$root/test/registered/moe/test_fused_moe.py::TestFusedMOE::test_single_expert_routing" \
    |& tee "$results/tests.log"
cat > "$results/candidates.json" <<'JSON'
[
  {"BLOCK_SIZE_M":16,"BLOCK_SIZE_N":32,"BLOCK_SIZE_K":64,"GROUP_SIZE_M":1,"num_warps":4,"num_stages":4},
  {"BLOCK_SIZE_M":16,"BLOCK_SIZE_N":32,"BLOCK_SIZE_K":256,"GROUP_SIZE_M":1,"num_warps":4,"num_stages":5}
]
JSON
version=$(python -c "import triton; print('triton_' + triton.__version__.replace('.','_'))")
for mode in warm cold auto; do
    dir="$results/$mode/configs/$version"
    mkdir -p "$dir"
    (
        cd "$dir"
        python "$bench/tuning_fused_moe_triton.py" --model "$model" --tp-size 1 \
            --dtype "$dtype" --batch-size 1 --tune --l2-state "$mode" \
            --search-space-file "$results/candidates.json" |& tee "$results/$mode.log"
        grep -q 'Valid configurations: 2/2' "$results/$mode.log" || \
            echo "WARNING: fewer than two valid candidates; ranking is inconclusive" >&2
        python - "$results/candidates.json" <<'PY'
import json, sys
from pathlib import Path
winner_file, = Path('.').glob('E=*.json')
winner = json.loads(winner_file.read_text())['1']
assert winner in json.loads(Path(sys.argv[1]).read_text()), winner
print(winner_file, winner)
PY
    )
done
for mode in warm cold; do
    SGLANG_MOE_CONFIG_DIR="$results/$mode" python "$bench/tuning_fused_moe_triton.py" \
        --model "$model" --tp-size 1 --dtype "$dtype" --batch-size 1 --l2-state cold \
        |& tee "$results/rescore-$mode.log"
    python - "$results/$mode/configs/$version" "$results/rescore-$mode.log" "$results/$mode/" <<'PY'
import ast, json, math, re, sys
from pathlib import Path
config_file, = Path(sys.argv[1]).glob('E=*.json')
expected = json.loads(config_file.read_text())['1']
log = Path(sys.argv[2]).read_text()
assert f'Using MoE kernel config from {sys.argv[3]}' in log
assert ast.literal_eval(re.search(r'Batch size: 1, config: (.+)', log)[1]) == expected
latency = float(re.search(r'Kernel time:\s+([0-9.]+) us', log)[1])
assert math.isfinite(latency) and latency > 0
PY
done
echo "Results: $results"
