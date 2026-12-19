#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Use a fresh benchmark environment and four visible gfx950 GPUs.
set -euo pipefail

usage() {
    echo 'Usage: bash launch_tp4.sh {1|2|4|8|32|64|72|80|96} MODEL_DIRECTORY [--language-model-only] [--extra-decode-graphs] [--agentx-speed]' >&2
    exit 2
}
(( $# >= 2 )) || usage
text_only=0
extra_graphs=0
speed=0
for option in "${@:3}"; do
    case "$option" in
        --language-model-only) text_only=1 ;;
        --extra-decode-graphs) extra_graphs=1 ;;
        --agentx-speed) speed=1 ;;
        *) usage ;;
    esac
done
[[ -d $2/dspark ]] || { echo "Expected a complete native checkpoint with a dspark directory" >&2; exit 2; }

export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export SGLANG_USE_AITER=1 SGLANG_TIMEOUT_KEEP_ALIVE=1800
export SGLANG_MINIMAX_M3_INDEX_TOPK_FREQ=1
export SGLANG_MINIMAX_M3_TEXT_WITHOUT_TOOLS=1
export SGLANG_ROCM_VERIFY_SPLIT_SOFTMAX=1
export TORCH_BLAS_PREFER_HIPBLASLT=0
# Keep the original page scoring precision for prompt chunks in both profiles.
unset SGLANG_MINIMAX_M3_AMD_FP8_PREFILL_INDEX SGLANG_AMD_MONO_M31_GPU_LENS
unset SGLANG_SIMULATE_ACC_LEN SGLANG_SIMULATE_ACC_METHOD SGLANG_SIMULATE_ACC_TOKEN_MODE
unset SGLANG_SIMULATE_ACC_GREEDY
args=(
    --model-path "$2" --served-model-name MiniMaxAI/MiniMax-M3.1-Flash
    --host 127.0.0.1 --port "${PORT:-30000}" --trust-remote-code
    --tensor-parallel-size 4 --chunked-prefill-size 32768
    --reasoning-parser minimax-m3 --tool-call-parser minimax-m3
    --speculative-algorithm DSPARK --speculative-use-block-verification
    --cuda-graph-backend-prefill breakable --cuda-graph-max-bs-prefill 2048
    --fp8-gemm-backend aiter --enable-metrics --watchdog-timeout 3600
)
profile=$1
# Retain the monokernel C1 launcher for the original plugin environment.
if [[ $profile == 1 && ${M31_QUARK_TP4:-0} == 1 ]]; then profile=quark1; fi
case "$profile" in
    quark1|2|4|8|32)
        (( extra_graphs == 0 )) || usage
        max_requests=$((2 * $1))
        export RAYON_NUM_THREADS=8
        unset SGLANG_RENDERED_PROMPT_CACHE_TOKENS SGLANG_MINIMAX_M3_AMD_LM_HEAD
        if [[ ${SGLANG_MINIMAX_M3_AMD_FP8_INDEX_CP:-0} == 1 ]]; then
            export SGLANG_MINIMAX_M3_INDEXER_CP=1
            unset SGLANG_MINIMAX_M3_AMD_FP8_INDEX
        else
            unset SGLANG_MINIMAX_M3_INDEXER_CP
            export SGLANG_MINIMAX_M3_AMD_FP8_INDEX=1
        fi
        args+=(
            --language-model-only --mem-fraction-static 0.85
            --speculative-dspark-block-size 7 --speculative-draft-kv-cache-dtype fp8_e4m3
            --cuda-graph-max-bs-decode "$max_requests" --max-running-requests "$max_requests"
            --tokenizer-worker-num 8
        )
        if [[ $1 == 32 ]]; then
            export HSA_USERPTR_FOR_PAGED_MEM=0
            args+=(--enable-hierarchical-cache --hicache-size 240 --hicache-write-policy write_back)
        fi
        acceptance=4.04
        ;;
    1)
        (( extra_graphs == 0 )) || usage
        unset SGLANG_MINIMAX_M3_INDEXER_CP
        export SGLANG_MINIMAX_M3_AMD_LM_HEAD=1 SGLANG_MINIMAX_M3_AMD_FP8_INDEX=1
        export SGLANG_RENDERED_PROMPT_CACHE_TOKENS=1048576 RAYON_NUM_THREADS=8
        # Ensure the plugin actually uses the backend's direct FP8 path.
        "${PYTHON:-python}" - <<'PY'
import inspect
import amd_kernels.gemm.bf16_n50016_k6144
import amd_kernels.indexer.indexer_nvfp4_d128_p128_top16.score_decode
from sgl_amd_mono.minimax_m31.runner import FrontRunner

if "fp8_iq" not in inspect.signature(FrontRunner.__call__).parameters:
    raise SystemExit("Apply mono-fp8.patch to the pinned plugin before launching C1")
PY
        args+=(
            --mem-fraction-static 0.8 --speculative-dspark-block-size 7
            --cuda-graph-max-bs-decode 2 --max-running-requests 2
            --enable-amd-monokernel --language-model-only --tokenizer-worker-num 1
        )
        acceptance=4.04
        ;;
    64|72|80|96)
        max_requests=$((2 * $1))
        unset SGLANG_MINIMAX_M3_AMD_LM_HEAD SGLANG_MINIMAX_M3_AMD_FP8_INDEX
        unset SGLANG_RENDERED_PROMPT_CACHE_TOKENS
        if (( text_only )); then
            export RAYON_NUM_THREADS=8
            args+=(--language-model-only)
        fi
        export HSA_USERPTR_FOR_PAGED_MEM=0 SGLANG_MINIMAX_M3_INDEXER_CP=1
        args+=(
            --mem-fraction-static 0.89 --speculative-dspark-block-size 3
            --speculative-draft-kv-cache-dtype fp8_e4m3 --tokenizer-worker-num 8
            --cuda-graph-max-bs-decode "$max_requests" --max-running-requests "$max_requests"
            --schedule-policy shortest-prefill-first --prefill-decode-interval "${PREFILL_DECODE_INTERVAL:-1}"
            --enable-hierarchical-cache --hicache-size 240
            --hicache-write-policy write_back
        )
        if (( extra_graphs )); then
            # Keep all existing static DSpark sizes. Capture the common
            # 16-24 batches exactly and use steps of four from 32 to 112.
            args+=(--cuda-graph-bs-decode {1..8} {10..16..2} {17..24} {26..32..2} {36..112..4})
            for (( size=120; size<=max_requests; size+=8 )); do
                args+=("$size")
            done
        fi
        acceptance=2.88
        ;;
    *) usage ;;
esac
if (( speed )); then
    echo "AgentX speed test with simulated acceptance length $acceptance" >&2
    export SGLANG_SIMULATE_ACC_LEN="$acceptance"
    export SGLANG_SIMULATE_ACC_METHOD=match-expected
    export SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token
fi
exec "${PYTHON:-python}" -m sglang.launch_server "${args[@]}"
