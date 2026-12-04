#!/usr/bin/env bash
if [[ $# != 1 || ! $1 =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: bash $0 BATCH_SIZE_PER_DP" >&2
    exit 2
fi
b=$1

# Four A5 hosts, eight devices per host. Update RUN_ID once per run.
nodes=(141.61.141.22 141.61.141.54 141.61.141.66 141.61.141.26)
#每次跑完要更改run_id
RUN_ID=a5-dp32-ep32-r32-038
local_ips=$(hostname -I 2>/dev/null)
if [[ -z $local_ips ]]; then
    local_ips=$(ip -o -4 addr show | awk '{split($4,a,"/"); print a[1]}' | xargs)
fi
for rank in "${!nodes[@]}"; do
    [[ " $local_ips " == *" ${nodes[rank]} "* ]] && break
done
if [[ " $local_ips " != *" ${nodes[rank]} "* ]]; then
    echo "No benchmark node matches local addresses: $local_ips" >&2
    exit 2
fi
world=$((8 * ${#nodes[@]}))
printf 'RUN_ID=%s NODE_RANK=%s LOCAL_IP=%s MASTER_ADDR=%s BATCH=%s\n' "$RUN_ID" "$rank" "${nodes[rank]}" "${nodes[0]}" "$b"

# Host setup and Ascend runtime
unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING

pkill -9 python  2>/dev/null || true
pkill -9 sglang 2>/dev/null || true
pkill -9 VLLM   2>/dev/null || true


echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custom_transformer/bin/set_env.bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

set -euo pipefail

# Model, source checkout and operator cache
export PYTHONPATH="/xxx/python${PYTHONPATH:+:$PYTHONPATH}"
MODEL_PATH=/mnt/share/weight/DeepSeek-V4.1-Flash-1017
export TRANSFORMERS_VERBOSITY=error
export CANNBOTDSL_CACHE_DIR=/mnt/share/l00850654/code/dsv41/cannbot_cache

# Distributed communication
export HCCL_HOST_SOCKET_PORT_RANGE=auto
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-data0.3001}"
export DEEPEP_HCCL_BUFFSIZE=1500

# Device runtime
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export SGLANG_SET_CPU_AFFINITY=1

# DSpark and expert routing
export FORCE_DRAFT_MODEL_NON_QUANT=1
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=1
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=$(( b * 4 > 128 ? b * 4 : 128 ))

# DSV4 model and attention kernels
export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export SGLANG_DSV4_FP4_EXPERTS=True
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_DSV4_GRAPH_MAX_SEQ=131072
export SGLANG_DEFAULT_THINKING=1
export SGLANG_DSV4_NATIVE_ATTN=0
export SGLANG_SHALLOW_FUSED_ROPE_FQ4=0
export SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1
export SGLANG_COMPRESSOR_DECODE_USE_TRITON=1
export SGLANG_OPT_DEEPGEMM_MEGA_GATE=1

exec python3 -m sglang.benchmark.offline_throughput steady-decode \
    --model-path "$MODEL_PATH" --language-model-only --trust-remote-code \
    --json-model-override-args '{"architectures":["DeepseekV4ForCausalLM"]}' \
    --device npu --attention-backend dsv4 --page-size 128 \
    --nnodes "${#nodes[@]}" --node-rank "$rank" --dist-init-addr "${nodes[0]}:${DIST_PORT:-5567}" \
    --tp-size "$world" --attn-dp-size "$world" --ep-size "$world" --enable-dp-lm-head \
    --ep-num-redundant-experts "32" \
    --speculative-algorithm DSPARK --speculative-draft-model-path "$MODEL_PATH" \
    --speculative-dspark-block-size 3 --speculative-num-draft-tokens 4 \
    --cuda-graph-backend-prefill disabled --cuda-graph-bs-decode 1 "$b" \
    --chunked-prefill-size 32768 --max-prefill-tokens 32768 \
    --mem-fraction-static "${MEM_FRACTION_STATIC:-0.81}" \
    --input-len "${INPUT_LEN:-131072}" --suffix-len "${SUFFIX_LEN:-4096}" \
    --decode-batch-size-per-dp "$b" --warmup-steps 50 --measure-steps 60 \
    --assumed-acceptance 0.75 \
    --moe-a2a-backend ascend_ops \
    --speculative-moe-a2a-backend ascend_ops \
    --expert-distribution-recorder-buffer-size 1000 \
    --max-running-requests "$(( world * (b + 1) ))" \
    --min-free-slots-delay 1 \
    --eplb-rebalance-num-iterations 4000 --eplb-min-rebalancing-utilization-threshold 0.88 \
    --moe-ascend-ops-config '{"prefill":"fused_op","decode":"fused_op","fused_op_provider":"deepgemm"}' \
    --speculative-moe-ascend-ops-config '{"prefill":"fused_op","decode":"fused_op","fused_op_provider":"deepgemm"}' \
    --ep-dispatch-algorithm static \
    --run-dir "${RESULT_ROOT:-/xxx}/$RUN_ID/bs$b" \
#    --bench-profile-dp-rank 0 --bench-profile-steps 5
