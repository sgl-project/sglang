#!/bin/bash

# A5 机型: 单节点 8 卡, tp8 / dp8
# 依据 A5 上验证过的 V4.1 启动脚本改写; DSPARK 投机, 图模式关闭


# ===== CPU / System =====
if [[ -w /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]]; then
  echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null
fi
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0

unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING || true


# 设置基础收集路径
# export COLLECT_LOGS_PATH=/home/d00662834/plog

# 创建带时间戳的子目录
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
export LOG_PATH="$COLLECT_LOGS_PATH/$TIMESTAMP"
mkdir -p "$LOG_PATH"

# Plog相关配置
#export ASCEND_SLOG_PRINT_TO_STDOUT=0  # 1/0 Plog是否打屏（推荐为0）
#export ASCEND_GLOBAL_LOG_LEVEL=3  # 日志等级 0: debug 1: info 2: warning 3: error
#export ASCEND_PROCESS_LOG_PATH="$LOG_PATH"  # 设置Plog存储路径


# ===== Ascend Environment =====
# ===== DEBUG: 定位集合通信挂死; 拿到准确算子栈后删除本段 =====
# 同步执行能让报错栈指向真正卡住的算子(日志里的 "asynchronous" 报错位置不可信)
#export ASCEND_LAUNCH_BLOCKING=1

# 调试跑用较短超时快速失败(原值 300/68); 定位完后恢复
export HCCL_CONNECT_TIMEOUT=300
export HCCL_EXEC_TIMEOUT=300
export HCCL_OP_EXPANSION_MODE=AIV
export ACL_DEVICE_SYNC_TIMEOUT=60

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export TRANSFORMERS_VERBOSITY=error

# 单机不需要; auto 依赖 /etc/hccl_rootinfo.json, 文件损坏时 HCCL 建链报 error code 4
# export HCCL_HOST_SOCKET_PORT_RANGE=auto
export HCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=""${GLOO_SOCKET_IFNAME:-lo}""

export SGLANG_SET_CPU_AFFINITY=1
export TASK_QUEUE_ENABLE=1
export INF_NAN_MODE_FORCE_DISABLE=1

export SGLANG_DEFAULT_THINKING=1
export SGLANG_DSV4_REASONING_EFFORT=max

export HCCL_BUFFSIZE=300
export DEEPEP_HCCL_BUFFSIZE=3086

# ===== Ascend Toolkit =====
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
if [[ -f /usr/local/memfabric_hybrid/set_env.sh ]]; then
  source /usr/local/memfabric_hybrid/set_env.sh
fi

# ===== Model / SGLang Environment =====
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1

# Long prompts are tokenized by one tokenizer process per HTTP worker.
# A single worker caps 65k-token prompts at ~5 req/s.
export TOKENIZERS_PARALLELISM=true

# ===== DSPARK =====
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_DSPARK_FAST_KERNEL=0

export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
export DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=386

export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export FORCE_DRAFT_MODEL_NON_QUANT=1
export SGLANG_DSV4_FP4_EXPERTS=True
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_FP8_WO_A_GEMM=False

# 参考脚本里的开关; 本分支 Python 侧没有对应 env 定义, 由自定义算子包读取
export SGLANG_DSV4_NATIVE_ATTN=0
export SGLANG_DSV4_DBG_ATTN=1
export SGLANG_SHALLOW_FUSED_ROPE_FQ4=0
export SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1
export SGLANG_COMPRESSOR_DECODE_USE_TRITON=1
export SGLANG_OPT_USE_HC_TRITON=0
export SGLANG_OPT_USE_HC_TILELANG=0

export SGLANG_DSV4_GRAPH_MAX_SEQ=131072

# /start_profile 等管理接口是 ADMIN_FORCE: 服务端没配 admin key 时一律 403
export SGLANG_ADMIN_API_KEY=${SGLANG_ADMIN_API_KEY:-sglang-admin}

# cannbot DSL 的 L2 磁盘缓存; 不设只有进程内缓存, 8 个 rank 各编一遍(单 variant 约 172s)
#export CANNBOTDSL_CACHE_DIR=${CANNBOTDSL_CACHE_DIR:-/home/y30082119/cannbot_dsl_cache}
#mkdir -p "$CANNBOTDSL_CACHE_DIR"

export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export SGLANG_NPU_FUSE_MEGA_MOE_INPUTS=1
export SGLANG_NPU_DIRECT_DSPARK_SPARSE=1
MODEL_PATH=/mnt/share/weight/DeepSeek-V4.1-Flash-1017


#mem-fraction-static
#chunked-prefill-size

# 草稿 MoE 为 128 experts/topk3, 与 target 的 384/topk6 不共享 MegaMoE 对称缓冲区,
# 故草稿解码显式退回 low_latency, 保留 target 的 fused_op
# ===== Launch =====
python3 -m sglang.launch_server \
    --model-path ""$MODEL_PATH"" \
    --served-model-name dsv4 \
    --host 0.0.0.0 --port 30000 \
    --tp-size 8 \
    --page-size 128 \
    --trust-remote-code \
    --device npu \
    --attention-backend dsv4 \
    --attn-dp-size 8 \
    --enable-dp-lm-head \
    --watchdog-timeout 9000 \
    --max-running-requests 384 \
    --mem-fraction-static 0.84 \
    --max-prefill-tokens 131072 \
    --max-total-tokens 600000 \
    --chunked-prefill-size 16384 \
    --kv-cache-dtype auto \
    --json-model-override-args '{"architectures": ["DeepseekV4ForCausalLM"]}' \
    --reasoning-parser deepseek-v4 \
    --language-model-only \
    --moe-a2a-backend ascend_ops \
    --deepep-mode auto \
    --speculative-moe-a2a-backend ascend_ops \
    --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"fused_op"}' \
    --speculative-moe-ascend-ops-config '{"decode": "low_latency"}' \
    --enable-metrics \
    --tokenizer-worker-num 8 \
    --prefill-decode-interval 8 \
    --prefill-decode-interval-min-bs 32 \
    --speculative-algorithm DSPARK \
    --speculative-draft-attention-backend ascend \
    --speculative-num-draft-tokens 6 \
    --speculative-dspark-block-size 5 \
    --cuda-graph-bs-decode 1 2 3 4 5 6 7 8 9 10 12 14 16 18 20 22 24 26 28 30 32 34 36 40 48 52 58 64

