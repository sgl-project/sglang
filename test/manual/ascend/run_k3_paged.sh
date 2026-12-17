#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
nodes=${1:-1}
rank=${2:-0}
case "$nodes:$rank" in 1:0|2:0|2:1) ;; *) exit 2;; esac
# Set K3_MODEL_PATH and K3_DRAFT_MODEL_PATH to the target and draft checkpoints.
# For EP32 use the same MASTER_IP on both hosts, with arguments "2 0" and "2 1".
if (( nodes == 2 )); then
    : "${MASTER_IP:?Set MASTER_IP to the rank 0 host address}"
fi
master=${MASTER_IP:-127.0.0.1}
export SGLANG_HOST_IP=${LOCAL_IP:-$(hostname -I | awk '{print $1}')}
if [[ -n "${HCCL_SOCKET_IFNAME:-}" ]]; then
    export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$HCCL_SOCKET_IFNAME}
fi
export HCCL_CONNECT_TIMEOUT=1800 HCCL_EXEC_TIMEOUT=1800
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 STREAMS_PER_DEVICE=32
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=200 DEEPEP_HCCL_BUFFSIZE=1800
# DeepEP default normal transport and MC2 low-latency dispatch/combine.
export DEEP_USE_MODE=ops MOE_EXPERT_TOKEN_NUMS_TYPE=1
export DEEP_NORMAL_MODE_USE_INT8_QUANT=1
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=512 DEEPEP_NORMAL_LONG_SEQ_ROUND=2
export SGLANG_SET_CPU_AFFINITY=1 SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=1
export SGLANG_NPU_USE_TRITON_PREFIX_KV_CACHE_STORE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True TASK_QUEUE_ENABLE=1
export ASCEND_USE_FIA=1 SGLANG_NPU_USE_FIAS_V2_BSND=1
model=${K3_MODEL_PATH:?Set K3_MODEL_PATH to the ModelSlim W4A8 checkpoint}
extra=()
# TP16 must divide both target and draft rows. A single batch bucket
# of 16 satisfies the alignment even with three DSpark draft queries.
if (( nodes == 2 )); then
    extra+=(--enable-dp-lm-head)
fi
if [[ ${K3_DSPARK:-1} == 1 ]]; then
    export SGLANG_RAGGED_VERIFY_MODE=static SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
    export SGLANG_DSPARK_FOLDED_PROPOSAL=1 SGLANG_DSPARK_STACKED_CTX_KV=0
    export SGLANG_DSPARK_EMBED_IN_GRAPH=1
    extra+=(--speculative-algorithm DSPARK
        --speculative-draft-model-path "${K3_DRAFT_MODEL_PATH:?Set K3_DRAFT_MODEL_PATH to the DSpark checkpoint}"
        --speculative-dspark-block-size 3 --speculative-draft-attention-backend ascend
        --speculative-eagle-topk 1 --speculative-draft-model-quantization unquant)
fi
exec python -m sglang.launch_server \
    --model-path "$model" --tokenizer-path "$model" \
    --weight-loader-drop-cache-after-load --model-loader-extra-config '{"enable_multithread_load":false}' \
    --trust-remote-code --device npu --attention-backend ascend \
    --quantization modelslim --dtype bfloat16 --mamba-ssm-dtype bfloat16 \
    --dist-init-addr "$master:${DIST_PORT:-51116}" --nnodes "$nodes" --node-rank "$rank" \
    --host 127.0.0.1 --port "${PORT:-32116}" --served-model-name kimi_k3 \
    --tp-size "$((16 * nodes))" --pp-size 1 --ep-size "$((16 * nodes))" \
    --attn-dp-size "$nodes" --enable-shared-experts-attn-tp --enable-dense-mlp-attn-tp \
    --moe-a2a-backend deepep --deepep-mode auto --enable-paged-experts \
    --context-length 147456 --max-total-tokens 151552 --max-running-requests "$((16 * nodes))" \
    --chunked-prefill-size 2048 --max-prefill-tokens 2048 --max-mamba-cache-size 64 \
    --mem-fraction-static 0.86 --watchdog-timeout 9000 --disable-radix-cache \
    --cuda-graph-backend-prefill disabled --cuda-graph-backend-decode full \
    --cuda-graph-bs-decode 16 --reasoning-parser kimi_k3 \
    --enable-metrics --decode-log-interval 10 "${extra[@]}"
