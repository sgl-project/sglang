#!/usr/bin/env bash
set -eu

: "${MODEL_PATH:?Set MODEL_PATH to the local GLM-5.2-w4a4c8-mxfp4 checkpoint}"
test -d "$MODEL_PATH"
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
unset ASCEND_LAUNCH_BLOCKING
unset TORCH_HCCL_BLOCKING_WAIT
unset HCCL_BLOCKING_WAIT

export TASK_QUEUE_ENABLE=1
export STREAMS_PER_DEVICE=32

# HCCL
export HCCL_BUFFSIZE=256
export DEEPEP_HCCL_BUFFSIZE=2500
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_CONNECT_TIMEOUT=120
export HCCL_EXEC_TIMEOUT=204
export HCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo
export NO_PROXY=localhost,127.0.0.1,::1
export no_proxy=localhost,127.0.0.1,::1

# Memory
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_SET_CPU_AFFINITY=1

# DCP
export SGLANG_NPU_DCP_EXTEND_GATHER_PIECE_ROWS=131072

# Native A5 MegaMoE
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=8192

exec python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --load-format auto \
  --random-seed 4 \
  --device npu \
  --attention-backend ascend \
  --trust-remote-code \
  --quantization modelslim \
  --dtype bfloat16 \
  --model-impl sglang \
  --tp-size 8 \
  --dcp-size 8 \
  --ep-size 8 \
  --moe-a2a-backend ascend_ops \
  --moe-ascend-ops-config '{"prefill":"fused_op","decode":"fused_op"}' \
  --disable-shared-experts-fusion \
  --kv-cache-dtype bf16 \
  --indexer-kv-cache-dtype fp4_e2m1 \
  --page-size 128 \
  --context-length 1048576 \
  --max-total-tokens 131072 \
  --chunked-prefill-size 32768 \
  --max-prefill-tokens 32768 \
  --max-running-requests 1 \
  --prefill-max-requests 1 \
  --disable-overlap-schedule \
  --disable-prefill-cuda-graph \
  --disable-decode-cuda-graph \
  --mem-fraction-static 0.95 \
  --watchdog-timeout 7200 \
  --host 127.0.0.1 --port 30115 \
  --enable-metrics
