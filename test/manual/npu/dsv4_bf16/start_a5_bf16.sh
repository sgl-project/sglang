#!/usr/bin/env bash
# DeepSeek-V4-Flash BF16, single-node Ascend 950, TP8 / attention DP8.
# From the repository root, run
# MODEL_PATH=/models/DeepSeek-V4-Flash-BF16 bash test/manual/npu/dsv4_bf16/start_a5_bf16.sh
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    echo "Run with bash instead of sourcing this file." >&2
    return 1
fi
set -eo pipefail

: "${MODEL_PATH:?Set MODEL_PATH to your local DeepSeek-V4-Flash-BF16 directory}"
if [[ -z "${SGLANG_ROOT:-}" ]]; then
    SGLANG_ROOT=$PWD
    if [[ ! -d "$SGLANG_ROOT/python/sglang" ]]; then
        SGLANG_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
    fi
fi
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8001}

# Weights count toward the static budget. Limit KV separately so the
# remaining space is available for eager activations and HCCL workspaces.
MEM_FRACTION=${MEM_FRACTION:-0.92}
MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS:-16384}
SWA_RATIO=${SWA_RATIO:-0.25}
if [[ ! -f "$MODEL_PATH/config.json" ]]; then
    echo "Missing $MODEL_PATH/config.json" >&2
    exit 1
fi
if [[ ! -f "$SGLANG_ROOT/python/sglang/srt/hardware_backend/npu/dsv4/bf16_pool.py" ]]; then
    echo "Set SGLANG_ROOT to an SGLang checkout with DeepSeek-V4 BF16 support." >&2
    exit 1
fi

# A configured container may already have CANN and ATB on its paths.
if [[ -f /usr/local/Ascend/ascend-toolkit/latest/set_env.sh ]]; then
    source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
fi
if [[ -f /usr/local/Ascend/nnal/atb/set_env.sh ]]; then
    source /usr/local/Ascend/nnal/atb/set_env.sh
fi

export PYTHONPATH="$SGLANG_ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export STREAMS_PER_DEVICE="${STREAMS_PER_DEVICE:-32}"
export TASK_QUEUE_ENABLE=1
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-1024}"
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-lo}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export ASCEND_USE_FIA=1

# Unquantized experts, projections, SWA/C4/C128 KV and C4 index keys.
export SGLANG_ENABLE_DSV4_NPU_BF16=1
export SGLANG_DSV4_FP4_EXPERTS=0
export SGLANG_DSV4_FP4_DEQUANT=0
export SGLANG_OPT_USE_ONLINE_COMPRESS=0
export SGLANG_DSV4_COMPRESS_STATE_DTYPE=float32
export SGLANG_OPT_FP8_WO_A_GEMM=0
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=0
export SGLANG_OPT_USE_TILELANG_MHC_PRE=0
export SGLANG_OPT_USE_TILELANG_MHC_POST=0
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=0
export SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1
export SGLANG_NPU_USE_MULTI_STREAM=0
export SGLANG_ENABLE_WAR_BARRIER=1
export SGLANG_FORCE_COARSE_WAR_BARRIER=1

# At 16 simultaneous requests, TP8 / attention DP8 admits two per rank.
# Keep the first prefill bucket small to bound captured attention scratch.
GRAPH_MODE=${GRAPH_MODE:-eager}
decode=(--disable-decode-cuda-graph)
prefill=(--disable-prefill-cuda-graph)
case "$GRAPH_MODE" in
    eager|decode|prefill|both) ;;
    *) echo "GRAPH_MODE must be eager, decode, prefill or both" >&2; exit 2 ;;
esac
if [[ "$GRAPH_MODE" == decode || "$GRAPH_MODE" == both ]]; then
    decode=(--cuda-graph-backend-decode full --cuda-graph-bs-decode 1 2)
fi
if [[ "$GRAPH_MODE" == prefill || "$GRAPH_MODE" == both ]]; then
    prefill=(--cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 128)
fi

entry=(-m sglang.launch_server)
extra=()
if [[ "${REPLAY:-0}" == 1 ]]; then
    extra+=(--enable-return-indexer-topk --enable-return-routed-experts)
fi
if [[ "${REFIT_TEST:-0}" == 1 ]]; then
    entry=("$SGLANG_ROOT/test/manual/npu/dsv4_bf16/refit.py")
fi
if [[ "${REFIT_TEST:-0}" == 1 || "${REPLAY:-0}" == 1 ]]; then
    extra+=(--decode-log-interval 1 --load-balance-method round_robin)
fi
export MODEL_PATH
echo "A5 BF16: graph=$GRAPH_MODE mem_fraction_static=$MEM_FRACTION max_total_tokens=$MAX_TOTAL_TOKENS swa_full_tokens_ratio=$SWA_RATIO"
exec python3 "${entry[@]}" \
    --model-path "$MODEL_PATH" \
    --served-model-name deepseek-v4-flash-bf16 \
    --device npu \
    --dtype bfloat16 \
    --kv-cache-dtype bfloat16 \
    --attention-backend dsv4 \
    --page-size 128 \
    --tp-size 8 \
    --attn-dp-size 8 \
    --enable-dp-lm-head \
    --ep-size 1 \
    --moe-a2a-backend none \
    --context-length "${CONTEXT_LENGTH:-8192}" \
    --max-running-requests "${MAX_RUNNING_REQUESTS:-16}" \
    --max-total-tokens "$MAX_TOTAL_TOKENS" \
    --swa-full-tokens-ratio "$SWA_RATIO" \
    --chunked-prefill-size 8192 \
    --max-prefill-tokens 8192 \
    --mem-fraction-static "$MEM_FRACTION" \
    --disable-radix-cache \
    "${decode[@]}" "${prefill[@]}" "${extra[@]}" \
    --reasoning-parser deepseek-v4 \
    --watchdog-timeout 9000 \
    --host "$HOST" --port "$PORT" \
    "$@"
