#!/usr/bin/env bash
# Eight-device control using the built-in Ascend operator path.
set -eu
: "${MODEL_PATH:?Set MODEL_PATH to DeepSeek-V4-Flash W8A8}"
: "${ASCEND_RT_VISIBLE_DEVICES:?Select eight unoccupied devices}"
source "$(dirname "$0")/env.sh"
export HCCL_OP_EXPANSION_MODE=AIV DEEPEP_HCCL_BUFFSIZE=1200
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
graph_args=(--disable-decode-cuda-graph)
if [[ ${AFD_DECODE_GRAPH:-0} == 1 ]]; then
    graph_args=(--cuda-graph-bs-decode 1 2 4 8 12)
fi
exec python -m sglang.launch_server --model-path "$MODEL_PATH" \
    --device npu --tp-size 8 --attn-dp-size 8 --enable-dp-lm-head \
    --model-loader-extra-config '{"enable_multithread_load":false}' --max-total-tokens 32768 \
    --trust-remote-code --quantization modelslim --kv-cache-dtype bfloat16 \
    --watchdog-timeout 1200 --attention-backend dsv4 --page-size 128 \
    --disable-shared-experts-fusion --moe-a2a-backend ascend_ops \
    --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency"}' \
    --disable-prefill-cuda-graph "${graph_args[@]}" --disable-overlap-schedule \
    --context-length 4096 --max-running-requests 32 --chunked-prefill-size 1024 \
    --mem-fraction-static 0.88 --host 127.0.0.1 --port 32644 "$@"
