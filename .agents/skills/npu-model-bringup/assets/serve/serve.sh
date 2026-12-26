#!/usr/bin/env bash
# A3 MoE example: 16 logical devices. Remove --disable-radix-cache for pure decode.
set -eo pipefail

REPO=/workspace/bringup/repos/sglang
MODEL=/models/Qwen3-235B-A22B-Instruct-2507
cd "$REPO"

source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
driver=/usr/local/Ascend/driver/lib64
export LD_LIBRARY_PATH="$driver/driver:$driver/common:$driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$REPO/python${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

export XDG_CACHE_HOME="$HOME/.cache"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch"
export CANNBOTDSL_CACHE_DIR="$XDG_CACHE_HOME/cannbotdsl"

# Single-node communication.
export HCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo
export HCCL_CONNECT_TIMEOUT=120
export HCCL_EXEC_TIMEOUT=600
export HCCL_BUFFSIZE=400
export HCCL_OP_EXPANSION_MODE=AIV

unset ASCEND_LAUNCH_BLOCKING
export OMP_NUM_THREADS=2
export SGLANG_SET_CPU_AFFINITY=1
export TASK_QUEUE_ENABLE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32

# Only on revisions accepting an explicit per-rank limit, use this config instead:
# --moe-ascend-ops-config '{"prefill":"fused_op","decode":"fused_op","fused_op_max_tokens_per_rank":1920}'
# Keep --trust-remote-code only for reviewed, authorized model code.
exec python3 -m sglang.launch_server \
    --model-path "$MODEL" \
    --served-model-name "${MODEL##*/}" \
    --host 127.0.0.1 \
    --port 30000 \
    --device npu \
    --attention-backend ascend \
    --tp-size 16 \
    --ep-size 16 \
    --attn-dp-size 16 \
    --moe-a2a-backend ascend_ops \
    --disable-shared-experts-fusion \
    --moe-ascend-ops-config '{"prefill":"fused_op","decode":"fused_op"}' \
    --cuda-graph-backend-decode full \
    --cuda-graph-bs-decode 1 2 4 8 10 \
    --cuda-graph-backend-prefill disabled \
    --context-length 139264 \
    --page-size 128 \
    --mem-fraction-static 0.76 \
    --max-total-tokens 163840 \
    --max-running-requests 160 \
    --chunked-prefill-size 30720 \
    --load-balance-method round_robin \
    --language-model-only \
    --disable-radix-cache \
    --disable-overlap-schedule \
    --trust-remote-code \
    --enable-metrics \
    --enable-cache-report
