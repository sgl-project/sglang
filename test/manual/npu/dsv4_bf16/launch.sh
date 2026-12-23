#!/usr/bin/env bash
# Single-node eager baseline. Run in an initialized SGLang Ascend 950 environment.
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    echo "Run this launcher with bash in a separate process." >&2
    return 1
fi
set -eo pipefail
: "${MODEL_PATH:?Set MODEL_PATH to a local DeepSeek-V4-Flash BF16 export}"
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$here/../../../.." && pwd)
export PYTHONPATH="$root/python${PYTHONPATH:+:$PYTHONPATH}"
python3 "$here/check_checkpoint.py" "$MODEL_PATH"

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
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=0
export SGLANG_OPT_USE_TILELANG_MHC_POST=0
export SGLANG_NPU_USE_MULTI_STREAM=0
export SGLANG_ENABLE_WAR_BARRIER=1
export SGLANG_FORCE_COARSE_WAR_BARRIER=1
export SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:False}"
export ASCEND_USE_FIA=1
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-lo}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"

entry=(-m sglang.launch_server)
extra=()
if [[ "${REFIT_TEST:-0}" == "1" ]]; then
    entry=("$here/refit.py")
elif [[ "${REPLAY:-0}" == "1" ]]; then
    # The upstream indexer capturer requires attn_tp_size == 1.
    extra=(--attn-dp-size "${TP_SIZE:-8}" --enable-dp-lm-head
           --enable-return-indexer-topk --enable-return-routed-experts
           --max-total-tokens 16384)
fi
exec python3 "${entry[@]}" \
    --model-path "$MODEL_PATH" --device npu --dtype bfloat16 \
    --attention-backend dsv4 --page-size 128 --kv-cache-dtype bfloat16 \
    --tp-size "${TP_SIZE:-8}" --ep-size 1 --moe-a2a-backend none \
    --context-length 8192 --max-running-requests 8 \
    --chunked-prefill-size 2048 --max-prefill-tokens 8192 \
    --mem-fraction-static "${MEM_FRACTION:-0.85}" --watchdog-timeout 9000 \
    --disable-radix-cache --disable-decode-cuda-graph --disable-prefill-cuda-graph \
    --host "${HOST:-127.0.0.1}" --port "${PORT:-30000}" "${extra[@]}" "$@"
