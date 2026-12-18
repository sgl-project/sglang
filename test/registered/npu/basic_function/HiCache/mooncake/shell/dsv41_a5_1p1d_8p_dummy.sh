#!/bin/bash

# 启动前清掉上一轮残留进程
pkill -9 python || true
pkill -9 sglang || true
pkill -9 sgl-router 2>/dev/null || true

# A5 机型: 单节点 8 卡, 1P1D PD 分离 (prefill 0-3 / decode 4-7)
# 由 dsv41_a5_1p1d_16p_real.sh (双机 1P1D) 改造为单机版: 同一台机器上分别拉起 prefill / decode
# 两个 SGLang 实例和 sgl-router, PD KV 通过 mooncake (TENT / MemFabric) 传输。
# DSPARK 投机、图模式保持与原脚本一致。
#
# 用法:
#   bash dsv41_a5_1p1d_8p_dummy.sh
#   # 就绪后请求 router: http://127.0.0.1:8000
#
# 常用环境变量:
#   P_NPU_DEVICES   prefill 使用的卡, 默认 0,1,2,3
#   D_NPU_DEVICES   decode  使用的卡, 默认 4,5,6,7
#   MODEL_PATH      模型路径, 默认 /mnt/share/weight/DeepSeek-V4.1-Flash-1017
#   DUMMY           默认 1: dummy 随机权重 + 减层, 只验证 PD 链路(不启用 DSPARK); 0 用全量权重
#   DUMMY_NUM_LAYERS / DUMMY_NUM_EXPERTS / DUMMY_MOE_INTERMEDIATE_SIZE  减层规模
#   PREFILL_PORT / DECODE_PORT / ROUTER_PORT / BOOTSTRAP_PORT
#   SERVER_START_TIMEOUT  等服务就绪的超时秒数, 默认 1800


# ===== CPU / System =====
if [[ -w /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]]; then
  echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null
fi
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0

unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING || true
# mooncake PD 传输走 TENT, 不设置旧的 ascend memfabric store URL
unset ASCEND_MF_STORE_URL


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
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-lo}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"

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

# cannbot DSL 的 L2 磁盘缓存; 不设只有进程内缓存, 每个 rank 各编一遍(单 variant 约 172s)
# 用本地目录, 不要放 NFS(并发 os.replace 会 EBUSY)
export CANNBOTDSL_CACHE_DIR=${CANNBOTDSL_CACHE_DIR:-/tmp/dsv41/cannbot_dsl}
mkdir -p "$CANNBOTDSL_CACHE_DIR"

export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export SGLANG_NPU_FUSE_MEGA_MOE_INPUTS=1
export SGLANG_NPU_DIRECT_DSPARK_SPARSE=1

MODEL_PATH=${MODEL_PATH:-/mnt/share/weight/DeepSeek-V4.1-Flash-1017}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-dsv4}

# MODEL_PATH 可能从上一个 shell 里沿用了别的模型 (例如 Kimi-K3), 提前拦住
if [ ! -f "$MODEL_PATH/config.json" ]; then
    echo "Error: 找不到 $MODEL_PATH/config.json"
    exit 1
fi
MODEL_TYPE=$(python3 - "$MODEL_PATH/config.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    print(json.load(f).get("model_type", ""))
PY
)
if [ "$MODEL_TYPE" != "deepseek_v41" ]; then
    echo "Error: $MODEL_PATH/config.json 的 model_type=$MODEL_TYPE, 本脚本需要 deepseek_v41。"
    echo "       当前 MODEL_PATH 可能沿用了其它模型的导出值, 请 unset MODEL_PATH 或显式指定。"
    exit 1
fi

# ===== DUMMY 减层模式 =====
# 单机拆 4+4 时每卡要放约 119G 权重, 超过 92G 显存, 全量权重放不下。
# 默认用 --load-format dummy 随机权重并缩减结构, 只验证 PD 分离链路是否通。
#   DUMMY=0            使用全量真实权重 (4+4 一定 OOM, 仅留给更大规格的机器)
#   DUMMY_NUM_LAYERS   目标模型层数, 默认 8
#   DUMMY_NUM_EXPERTS  路由专家数, 默认 32
#   DUMMY_MOE_INTERMEDIATE_SIZE  MoE 中间维, 默认 512
DUMMY=${DUMMY:-1}
DUMMY_NUM_LAYERS=${DUMMY_NUM_LAYERS:-8}
DUMMY_NUM_EXPERTS=${DUMMY_NUM_EXPERTS:-32}
DUMMY_EXPERTS_PER_TOKEN=${DUMMY_EXPERTS_PER_TOKEN:-6}
DUMMY_MOE_INTERMEDIATE_SIZE=${DUMMY_MOE_INTERMEDIATE_SIZE:-512}
DUMMY_DSPARK_EXPERTS=${DUMMY_DSPARK_EXPERTS:-32}

if [ "$DUMMY" = "1" ]; then
    MODEL_OVERRIDE=$(python3 - "$MODEL_PATH/config.json" \
        "$DUMMY_NUM_LAYERS" "$DUMMY_NUM_EXPERTS" "$DUMMY_EXPERTS_PER_TOKEN" \
        "$DUMMY_MOE_INTERMEDIATE_SIZE" "$DUMMY_DSPARK_EXPERTS" <<'PY'
import json
import sys

path = sys.argv[1]
num_layers, num_experts, topk, moe_inter, dspark_experts = sys.argv[2:7]
num_layers = int(num_layers)
num_experts = int(num_experts)
dspark_experts = int(dspark_experts)

with open(path, encoding="utf-8") as f:
    text = json.load(f).get("text_config", {})


def trim_layers(ids):
    return [int(i) for i in ids or [] if int(i) < num_layers]


text_override = {
    "num_hidden_layers": num_layers,
    "n_routed_experts": num_experts,
    "num_experts_per_tok": min(int(topk), num_experts),
    "moe_intermediate_size": int(moe_inter),
    # dummy 权重是 bf16, 关掉 checkpoint 里的 fp8/fp4 量化布局
    "quantization_config": None,
    # Engram 表原始规模约 4 亿行, 4 卡放不下, dummy 链路测试直接关闭
    "engram_layer_ids": [],
    "engram_num_embeddings": [],
    # 所有按层编号索引的字段都裁到新层数, 否则会越界
    "kv_source_layer_ids": trim_layers(text.get("kv_source_layer_ids")),
    "index_source_layer_ids": trim_layers(text.get("index_source_layer_ids")),
    "candidate_source_layer_id": min(
        int(text.get("candidate_source_layer_id") or 0), num_layers - 1
    ),
    # DSPARK 草稿固定 3 个 stage, 对齐裁剪后的最后三层, 并缩小草稿 MoE
    "dspark_target_layer_ids": list(range(num_layers - 3, num_layers)),
    "dspark_n_routed_experts": dspark_experts,
    "dspark_num_experts_per_tok": min(3, dspark_experts),
}

print(json.dumps({"text_config": text_override, "quantization_config": None}))
PY
    )
    DUMMY_WEIGHT_ARGS=(--load-format dummy)
    # dummy 权重是 bf16, 不走 fp4 专家 kernel
    export SGLANG_DSV4_FP4_EXPERTS=False
    # A5(arch35) 的 fused_op/MegaMoE 只支持 fp8/w4a8(fp4) 量化专家,
    # 未量化的 bf16 dummy 必须退回 low_latency
    TARGET_MOE_OPS_CONFIG='{"prefill":"alltoallv","decode":"low_latency"}'
    # dummy 随机 logits 会让 DSPARK verify 的 NPU kernel (_build_out_tokens_kernel)
    # 触发 aicore 异常, dummy 只验证 PD 链路, 不启用投机
    SPEC_ARGS=()
else
    MODEL_OVERRIDE='{"architectures": ["DeepseekV4ForCausalLM"]}'
    DUMMY_WEIGHT_ARGS=()
    TARGET_MOE_OPS_CONFIG='{"prefill":"alltoallv","decode":"fused_op"}'
    SPEC_ARGS=(
        --speculative-moe-a2a-backend ascend_ops
        --speculative-moe-ascend-ops-config '{"decode": "low_latency"}'
        --speculative-algorithm DSPARK
        --speculative-draft-attention-backend ascend
        --speculative-num-draft-tokens 6
        --speculative-dspark-block-size 5
    )
fi

# ===== PD 分离环境 =====
# PD KV 传输: mooncake + TENT (MemFabric, A5)
export MC_USE_TENT=1
export MF_PROTOCOL=${MF_PROTOCOL:-device_urma}
export MF_TRANSFER_TIMEOUT=10000
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1800
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1800

# MemFabric / Mooncake 的 .so 也可能装在 Python 包里, 定位后追加到 LD_LIBRARY_PATH
MEMFABRIC_LD_DIRS=$(python3 - <<'PY'
import importlib.util
import pathlib

dirs = []
for mod, sub in (("memfabric_hybrid", "lib"), ("mooncake", None)):
    try:
        spec = importlib.util.find_spec(mod)
    except Exception:
        spec = None
    if spec is None or spec.origin is None:
        continue
    p = pathlib.Path(spec.origin).parent
    if sub:
        p = p / sub
    if p.is_dir():
        dirs.append(str(p))
print(":".join(dirs))
PY
)
if [ -n "$MEMFABRIC_LD_DIRS" ]; then
    export LD_LIBRARY_PATH="${MEMFABRIC_LD_DIRS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

# ---------------------------------------------------------------------------
# 拓扑与端口（单机）
# ---------------------------------------------------------------------------
P_NPU_DEVICES=${P_NPU_DEVICES:-0,1,2,3}
D_NPU_DEVICES=${D_NPU_DEVICES:-4,5,6,7}

PREFILL_PORT=${PREFILL_PORT:-30000}
# DP attention 会从 HTTP 端口 +233 派生一组 IPC 端口(6~8 个), 两个实例的端口段不能相邻
DECODE_PORT=${DECODE_PORT:-31000}
ROUTER_PORT=${ROUTER_PORT:-8000}
BOOTSTRAP_PORT=${BOOTSTRAP_PORT:-8998}

SERVER_START_TIMEOUT=${SERVER_START_TIMEOUT:-1800}

count_devices() {
    echo "$1" | tr ',' '\n' | grep -c '[0-9]'
}
P_TP=$(count_devices "$P_NPU_DEVICES")
D_TP=$(count_devices "$D_NPU_DEVICES")
TP_SIZE=${TP_SIZE:-$P_TP}
if [ "$P_TP" -ne "$D_TP" ] || [ "$TP_SIZE" -ne "$P_TP" ]; then
    echo "Error: 卡数不匹配: P_NPU_DEVICES=$P_NPU_DEVICES ($P_TP 卡), D_NPU_DEVICES=$D_NPU_DEVICES ($D_TP 卡), TP_SIZE=$TP_SIZE"
    exit 1
fi

echo "MODEL_PATH=$MODEL_PATH"
echo "served_model_name=$SERVED_MODEL_NAME, prefill=$P_NPU_DEVICES, decode=$D_NPU_DEVICES, tp=$TP_SIZE"
if [ "$DUMMY" = "1" ]; then
    echo "DUMMY=1: layers=$DUMMY_NUM_LAYERS, experts=$DUMMY_NUM_EXPERTS, moe_inter=$DUMMY_MOE_INTERMEDIATE_SIZE, dspark_experts=$DUMMY_DSPARK_EXPERTS"
fi

# 两个实例各自占用 HTTP 端口 +233 之后的连续派生端口, 间隔太小会互相抢端口
PORT_GAP=$((DECODE_PORT - PREFILL_PORT))
if [ "$PORT_GAP" -lt 0 ]; then
    PORT_GAP=$((-PORT_GAP))
fi
if [ "$PORT_GAP" -lt 16 ]; then
    echo "Error: PREFILL_PORT=$PREFILL_PORT 与 DECODE_PORT=$DECODE_PORT 间隔过小(需 >= 16), 派生 IPC 端口会冲突。"
    exit 1
fi

# 每次运行写独立子目录 logs/<时间戳>/，避免覆盖历史日志
LOGS_DIR="logs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOGS_DIR"

LOCAL_IP=$(hostname -I 2>/dev/null | awk '{print $1}')
LOCAL_IP=${LOCAL_IP:-127.0.0.1}

# 本机 TENT 配置（metadata_type=p2p 时每个进程自建 RPC server）
cat > /tmp/memfabric_tent.json <<EOF
{
  "metadata_type": "p2p",
  "rpc_server_hostname": "${LOCAL_IP}",
  "rpc_server_port": 0,
  "log_level": "info",
  "transports": {
    "memfabric": {"enable": true},
    "ascend_direct": {"enable": false},
    "rdma": {"enable": false},
    "tcp": {"enable": false},
    "shm": {"enable": false},
    "gds": {"enable": false},
    "hp_tcp": {"enable": false},
    "fabric": {"enable": false},
    "mnnvl": {"enable": false},
    "nvlink": {"enable": false}
  },
  "policy": [
    {"name": "default_memory", "segment_type": "memory", "transports": ["memfabric"]}
  ]
}
EOF
export MC_TENT_CONF=/tmp/memfabric_tent.json

# ---------------------------------------------------------------------------
# 启动参数
# ---------------------------------------------------------------------------
# 两个池共享的参数（沿用 dsv41_a5_1p1d_16p_real.sh 的模型配置）
COMMON_ARGS=(
    --model-path "$MODEL_PATH"
    --served-model-name "$SERVED_MODEL_NAME"
    --host 0.0.0.0
    --page-size 128
    --trust-remote-code
    --device npu
    --attention-backend dsv4
    --attn-dp-size "$TP_SIZE"
    --enable-dp-lm-head
    --watchdog-timeout 9000
    --kv-cache-dtype auto
    "${DUMMY_WEIGHT_ARGS[@]}"
    --json-model-override-args "$MODEL_OVERRIDE"
    --reasoning-parser deepseek-v4
    --language-model-only
    --moe-a2a-backend ascend_ops
    --deepep-mode auto
    --moe-ascend-ops-config "$TARGET_MOE_OPS_CONFIG"
    --enable-metrics
    --tokenizer-worker-num 8
    "${SPEC_ARGS[@]}"
    --disaggregation-transfer-backend mooncake
)

# prefill 池: 只跑 prefill, 因此去掉 --prefill-decode-interval 等混合调度参数
PREFILL_ARGS=(
    --tp-size "$TP_SIZE"
    --mem-fraction-static 0.84
    --max-running-requests 384
    --max-prefill-tokens 131072
    --max-total-tokens 300000
    --chunked-prefill-size 16384
    --disaggregation-mode prefill
    --disaggregation-bootstrap-port "$BOOTSTRAP_PORT"
    --port "$PREFILL_PORT"
)

# decode 池: 只跑 decode, 保留 graph 的 batch size 列表
DECODE_ARGS=(
    --tp-size "$TP_SIZE"
    --mem-fraction-static 0.84
    --max-running-requests 384
    --max-total-tokens 300000
    --disaggregation-mode decode
    --cuda-graph-bs-decode 1
    --port "$DECODE_PORT"
)

# ---------------------------------------------------------------------------
# 启动辅助
# ---------------------------------------------------------------------------
PIDS=()

cleanup() {
    trap - INT TERM
    echo
    echo "Stopping all processes..."
    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
}
trap cleanup INT TERM

wait_tcp() {
    local name=$1 host=$2 port=$3 pid=$4
    local deadline=$((SECONDS + SERVER_START_TIMEOUT))
    while [ "$SECONDS" -lt "$deadline" ]; do
        if (exec 3<>"/dev/tcp/${host}/${port}") 2>/dev/null; then
            echo "${name} listening on ${host}:${port}"
            return 0
        fi
        if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
            echo "Error: ${name} 进程已退出，见 ${LOGS_DIR}/${name}.log"
            return 1
        fi
        sleep 3
    done
    echo "Error: ${name} 在 ${SERVER_START_TIMEOUT}s 内未监听 ${host}:${port}，见 ${LOGS_DIR}/${name}.log"
    return 1
}

# TCP 刚 listen 时 warmup 还没结束, /server_info 会失败; router 会把该 worker
# 当成 plain 并拒绝和其它 PD worker 混用, 所以等角色上报后再起 router
wait_server_info_role() {
    local name=$1 port=$2 pid=$3
    local deadline=$((SECONDS + SERVER_START_TIMEOUT))
    while [ "$SECONDS" -lt "$deadline" ]; do
        if python3 - "$port" <<'PY' >/dev/null 2>&1
import json
import sys
import urllib.request

port = sys.argv[1]
with urllib.request.urlopen(f"http://127.0.0.1:{port}/server_info", timeout=5) as resp:
    info = json.load(resp)
assert info.get("disaggregation_mode") in ("prefill", "decode"), info.get(
    "disaggregation_mode"
)
PY
        then
            echo "${name} /server_info ready (disaggregation_mode reported)"
            return 0
        fi
        if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
            echo "Error: ${name} 进程已退出，见 ${LOGS_DIR}/${name}.log"
            return 1
        fi
        sleep 5
    done
    echo "Error: ${name} 在 ${SERVER_START_TIMEOUT}s 内未返回 /server_info 的 disaggregation_mode，见 ${LOGS_DIR}/${name}.log"
    return 1
}

# 1. prefill（只占 P_NPU_DEVICES）
ASCEND_RT_VISIBLE_DEVICES="$P_NPU_DEVICES" \
python3 -m sglang.launch_server \
    "${COMMON_ARGS[@]}" \
    "${PREFILL_ARGS[@]}" \
    > "${LOGS_DIR}/prefill.log" 2>&1 &
PIDS+=($!)
prefill_pid=$!

# 2. decode（只占 D_NPU_DEVICES）
ASCEND_RT_VISIBLE_DEVICES="$D_NPU_DEVICES" \
python3 -m sglang.launch_server \
    "${COMMON_ARGS[@]}" \
    "${DECODE_ARGS[@]}" \
    > "${LOGS_DIR}/decode.log" 2>&1 &
PIDS+=($!)
decode_pid=$!

# 3. 等 prefill/decode 起来后再起 router（router 本身也会重试注册）
wait_tcp prefill 127.0.0.1 "$PREFILL_PORT" "$prefill_pid" || { cleanup; exit 1; }
wait_tcp decode 127.0.0.1 "$DECODE_PORT" "$decode_pid" || { cleanup; exit 1; }
wait_server_info_role prefill "$PREFILL_PORT" "$prefill_pid" || { cleanup; exit 1; }
wait_server_info_role decode "$DECODE_PORT" "$decode_pid" || { cleanup; exit 1; }

if ! command -v sgl-router >/dev/null 2>&1; then
    echo "Error: 未找到 sgl-router，请先构建/安装 sgl-router。"
    cleanup
    exit 1
fi
# model-id 必须和 server 的 --served-model-name 一致
sgl-router \
    --model-id "$SERVED_MODEL_NAME" \
    --no-tokenizer \
    --worker-urls "http://127.0.0.1:${PREFILL_PORT}" "http://127.0.0.1:${DECODE_PORT}" \
    --host 0.0.0.0 --port "$ROUTER_PORT" \
    --disable-circuit-breaker \
    > "${LOGS_DIR}/router.log" 2>&1 &
PIDS+=($!)

echo
echo "Single-node 1P1D is up:"
echo "  prefill : devices ${P_NPU_DEVICES}, port ${PREFILL_PORT}, log ${LOGS_DIR}/prefill.log"
echo "  decode  : devices ${D_NPU_DEVICES}, port ${DECODE_PORT}, log ${LOGS_DIR}/decode.log"
echo "  router  : port ${ROUTER_PORT}, log ${LOGS_DIR}/router.log"
echo "  request : http://127.0.0.1:${ROUTER_PORT}"
echo "Ctrl-C to stop all processes."

wait
