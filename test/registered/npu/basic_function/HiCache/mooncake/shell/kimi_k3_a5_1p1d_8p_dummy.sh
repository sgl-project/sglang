#!/bin/bash
# Kimi-K3 dummy 权重 · 单机 1P1D PD 分离启动脚本
#
# 一台 8 卡机器上同时跑 prefill + decode（默认各占 4 卡），并自动拉起
# mooncake_master（L3 store）和 sgl-router，进程退出时一起清理。
#
# 权重不读真实 checkpoint：--load-format dummy 随机初始化，模型结构只依赖
# config.json。默认用 --json-model-override-args 把 K3 裁成小模型（层数/专家数/
# MoE 中间维）并关闭量化，否则 bf16 随机权重放不下全量 2.8T。
#
# 用法：
#   export MODEL_PATH=/path/to/dir      # 必填，目录下需已有 config.json
#   bash kimi_k3_a5_1p1d_8p_dummy.sh
#   # 就绪后请求 router：http://127.0.0.1:8000
#   # 缓存命中率压测：HOST=127.0.0.1 PORT=8000 bash kimi_k3_a5_bench_cache_hit.sh l3
#
# 常用环境变量：
#   MODEL_PATH        模型目录（必填，使用者提供，脚本不会创建或拷贝）
#   P_NPU_DEVICES     prefill 使用的卡，默认 0,1,2,3
#   D_NPU_DEVICES     decode  使用的卡，默认 4,5,6,7
#   TP_SIZE           每个池的 TP，默认按 P_NPU_DEVICES 的卡数
#   TOKENIZER_PATH    有 tokenizer 时启用文本输入（默认 --skip-tokenizer-init）
#   DUMMY_TRUNCATE=0  保留全量结构（全量 dummy 权重一般放不下）
#   HICACHE_RATIO     L2 host 池倍率，默认 1.2
#   L3_SEGMENT_SIZE   L3 每 rank 段大小，默认 8gb（不支持 mb 后缀）
#   PREFILL_PORT / DECODE_PORT / ROUTER_PORT / BOOTSTRAP_PORT / MOONCAKE_MASTER_PORT
#   SERVER_START_TIMEOUT  等服务就绪的超时秒数，默认 1800
#   NIC_NAME          HCCL/GLOO 网卡，默认 enp35s0f2（单机也可用 lo）

set -o pipefail

echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>/dev/null || true
sysctl -w vm.swappiness=10 2>/dev/null || true
sysctl -w kernel.numa_balancing=0 2>/dev/null || true
sysctl -w kernel.sched_migration_cost_ns=50000 2>/dev/null || true
export SGLANG_SET_CPU_AFFINITY=1

unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY
unset ASCEND_LAUNCH_BLOCKING
# mooncake PD 传输走 TENT，不设置旧的 ascend memfabric store URL
unset ASCEND_MF_STORE_URL

# ---------------------------------------------------------------------------
# 拓扑与端口（单机）
# ---------------------------------------------------------------------------
P_NPU_DEVICES=${P_NPU_DEVICES:-0,1,2,3}
D_NPU_DEVICES=${D_NPU_DEVICES:-4,5,6,7}

PREFILL_PORT=${PREFILL_PORT:-30000}
DECODE_PORT=${DECODE_PORT:-30001}
ROUTER_PORT=${ROUTER_PORT:-8000}
BOOTSTRAP_PORT=${BOOTSTRAP_PORT:-8998}
MOONCAKE_MASTER_PORT=${MOONCAKE_MASTER_PORT:-50051}
MOONCAKE_METRICS_PORT=${MOONCAKE_METRICS_PORT:-9003}

L3_SEGMENT_SIZE=${L3_SEGMENT_SIZE:-8gb}
HICACHE_RATIO=${HICACHE_RATIO:-1.2}
SERVER_START_TIMEOUT=${SERVER_START_TIMEOUT:-1800}

# 单机通信网卡，按实际环境修改
NIC_NAME=${NIC_NAME:-enp35s0f2}

count_devices() {
    echo "$1" | tr ',' '\n' | grep -c '[0-9]'
}
P_TP=$(count_devices "$P_NPU_DEVICES")
D_TP=$(count_devices "$D_NPU_DEVICES")
TP_SIZE=${TP_SIZE:-$P_TP}
if [ "$P_TP" -ne "$D_TP" ] || [ "$TP_SIZE" -ne "$P_TP" ]; then
    echo "Error: 卡数不匹配：P_NPU_DEVICES=$P_NPU_DEVICES ($P_TP 卡), D_NPU_DEVICES=$D_NPU_DEVICES ($D_TP 卡), TP_SIZE=$TP_SIZE"
    exit 1
fi

# ---------------------------------------------------------------------------
# 模型：MODEL_PATH 由使用者提供（目录里已有 config.json）
# ---------------------------------------------------------------------------
if [ -z "${MODEL_PATH:-}" ]; then
    echo "Error: 请用 MODEL_PATH=/path/to/dir 指定模型目录（该目录需已存在 config.json）。"
    exit 1
fi
if [ ! -f "$MODEL_PATH/config.json" ]; then
    echo "Error: 找不到 $MODEL_PATH/config.json"
    echo "请把 Kimi-K3 的 config.json 放到该目录下。"
    exit 1
fi

# dummy 随机权重默认用 bf16，需关掉 checkpoint 里的 w4a8/mxfp4 量化配置
DUMMY_TRUNCATE=${DUMMY_TRUNCATE:-1}
DUMMY_NUM_LAYERS=${DUMMY_NUM_LAYERS:-8}
DUMMY_NUM_EXPERTS=${DUMMY_NUM_EXPERTS:-32}
DUMMY_EXPERTS_PER_TOKEN=${DUMMY_EXPERTS_PER_TOKEN:-8}
DUMMY_MOE_INTERMEDIATE_SIZE=${DUMMY_MOE_INTERMEDIATE_SIZE:-512}

if [ "$DUMMY_TRUNCATE" = "1" ]; then
    DUMMY_OVERRIDE=$(python3 - "$MODEL_PATH/config.json" \
        "$DUMMY_NUM_LAYERS" "$DUMMY_NUM_EXPERTS" \
        "$DUMMY_EXPERTS_PER_TOKEN" "$DUMMY_MOE_INTERMEDIATE_SIZE" <<'PY'
import json
import sys

path, num_layers, num_experts, top_k, moe_inter = sys.argv[1:6]
with open(path, encoding="utf-8") as f:
    raw = json.load(f)
text = raw.get("text_config", raw)

linear = dict(text.get("linear_attn_config") or {})
first_dense = int(text.get("first_k_dense_replace") or 0)
num_layers = max(int(num_layers), first_dense + 1)
full_attn_layers = sorted(linear.get("full_attn_layers") or [])
# 至少保留一层 MLA，才能同时覆盖 K3 的 linear-attn 与 full-attn 两条路径
if full_attn_layers and full_attn_layers[0] > num_layers:
    num_layers = full_attn_layers[0]
if linear:
    linear["kda_layers"] = [l for l in linear.get("kda_layers", []) if l <= num_layers]
    linear["full_attn_layers"] = [l for l in full_attn_layers if l <= num_layers]

text_override = {
    "num_hidden_layers": num_layers,
    "n_routed_experts": int(num_experts),
    "num_experts": int(num_experts),
    "num_experts_per_token": min(int(top_k), int(num_experts)),
    "moe_intermediate_size": int(moe_inter),
    # dummy 权重是 bf16，必须关掉 w4a8 量化布局
    "quantization_config": None,
}
if linear:
    text_override["linear_attn_config"] = linear

print(json.dumps({
    "text_config": text_override,
    # KimiK3Config 会把 text_config.quantization_config 复制到顶层，这里一并清空
    "quantization_config": None,
}))
PY
)
else
    DUMMY_OVERRIDE='{}'
fi

# 有完整 tokenizer 就用；否则跳过初始化（dummy 只验证 PD 链路，请求需带 input_ids）。
# 只有 tokenizer.json 而没有 tokenizer_config.json 时不能自动启用：sglang 读不到
# tokenizer_config.json 会把这个本地目录当成 HF repo id 去下载，直接抛 HFValidationError。
if [ -z "${TOKENIZER_PATH:-}" ]; then
    TOKENIZER_FILES_FOUND=0
    for f in tokenizer.json tokenizer.model tiktoken.model vocab.json; do
        if [ -f "$MODEL_PATH/$f" ]; then
            TOKENIZER_FILES_FOUND=1
            break
        fi
    done
    if [ "$TOKENIZER_FILES_FOUND" = "1" ] && [ -f "$MODEL_PATH/tokenizer_config.json" ]; then
        TOKENIZER_PATH="$MODEL_PATH"
        echo "Detected complete tokenizer in MODEL_PATH, enabling tokenizer init."
    else
        echo "Skip tokenizer init: need tokenizer_config.json plus a tokenizer file in MODEL_PATH."
    fi
fi
TOKENIZER_ARGS=(--skip-tokenizer-init)
if [ -n "${TOKENIZER_PATH:-}" ]; then
    TOKENIZER_ARGS=(--tokenizer-path "$TOKENIZER_PATH")
fi

# ---------------------------------------------------------------------------
# 公共环境变量
# ---------------------------------------------------------------------------
export HCCL_SOCKET_IFNAME=${HCCL_SOCKET_IFNAME:-$NIC_NAME}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$NIC_NAME}
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1200
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_EXEC_TIMEOUT=1800

export SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=1
export SGLANG_NPU_USE_TRITON_PREFIX_KV_CACHE_STORE=1
export SGLANG_K3_SHARED_EXPERTS_ATTN_TP=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export SGLANG_NPU_USE_FIAS_V2_BSND=1
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=64
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1800
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1800
# dummy 权重是 bf16：normal 模式若按 int8 量化激活，会和 bf16 权重不匹配
# （npu_grouped_matmul: x DT_INT8 / weight BFLOAT16 not supported），必须关掉
export DEEP_NORMAL_MODE_USE_INT8_QUANT=0
export DEEPEP_NORMAL_LONG_SEQ_ROUND=64
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=512
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export ASCEND_USE_FIA=1
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/tmp/triton_cache}

export SGLANG_HUGEPAGE_SIZE=2MB

# PD KV 传输：mooncake + TENT（MemFabric device_urma，A5）
export MC_USE_TENT=1
export MF_PROTOCOL=${MF_PROTOCOL:-device_urma}
export MF_TRANSFER_TIMEOUT=10000
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true
# A5 的 MemFabric 动态库（libmf_smem.so 等）由安装目录的 set_env.sh 提供，必须先 source
if [ -f /usr/local/memfabric_hybrid/set_env.sh ]; then
    . /usr/local/memfabric_hybrid/set_env.sh
fi
# MemFabric/Mooncake 的 .so 也可能装在 Python 包里，定位后追加到 LD_LIBRARY_PATH
# （对齐 NPU 测试框架 append_ld_library_path 的做法）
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
if ! python3 -c "import ctypes; ctypes.CDLL('libmf_smem.so')" >/dev/null 2>&1; then
    echo "WARN: 仍无法加载 libmf_smem.so，PD/L3 的 MemFabric 传输可能失败。"
    echo "      请确认 memfabric 安装路径，或手动 export LD_LIBRARY_PATH=<memfabric_hybrid/lib>:\$LD_LIBRARY_PATH"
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

COMMON_ARGS=(
    --model-path "$MODEL_PATH"
    --trust-remote-code
    --disable-multimodal
    --attention-backend ascend
    --device npu
    --dtype bfloat16
    --mamba-ssm-dtype bfloat16
    --load-format dummy
    --json-model-override-args "$DUMMY_OVERRIDE"
    --tp-size "$TP_SIZE"
    --enable-dp-lm-head
    --enable-shared-experts-attn-tp
    --enable-dense-mlp-attn-tp
    --moe-a2a-backend deepep
    --deepep-mode auto
    # dummy 权重是 bf16，显式让 DeepEP 按 bf16 分发激活
    --deepep-dispatcher-output-dtype bf16
    --disable-custom-all-reduce
    --disable-prefill-cuda-graph
    --disable-decode-cuda-graph
    --mem-fraction-static 0.8
    --max-running-requests 16
    # 关闭 graph 后 NPU MLA decode 每步都会拼接整层 KV，池子开太大容易 OOM
    --max-total-tokens 65536
    --max-mamba-cache-size 64
    --watchdog-timeout 9000
    --host 0.0.0.0
    "${TOKENIZER_ARGS[@]}"
)

# L3 HiCache 只在 prefill 池开启：L2 host 池 + L3 mooncake store 两级
HICACHE_ARGS=(
    --enable-hierarchical-cache
    --hicache-io-backend kernel_ascend
    --enable-cache-report
    --hicache-ratio "$HICACHE_RATIO"
    --hicache-write-policy write_through
    --hicache-mem-layout layer_first
    --hicache-storage-prefetch-policy wait_complete
    --hicache-storage-backend mooncake
)

L3_CONFIG=$(cat <<EOF
{"master_server_address":"${LOCAL_IP}:${MOONCAKE_MASTER_PORT}","metadata_server":"P2PHANDSHAKE","protocol":"ascend","global_segment_size":"${L3_SEGMENT_SIZE}","local_hostname":"${LOCAL_IP}","extra_backend_tag":"single-node-1p1d-kimi-k3-dummy"}
EOF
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

# 1. L3 store master（prefill 的 store client 不会重试，必须先就绪）
mooncake_master \
    --rpc_address=0.0.0.0 \
    --rpc_port="$MOONCAKE_MASTER_PORT" \
    --metrics_host=127.0.0.1 \
    --metrics_port="$MOONCAKE_METRICS_PORT" \
    --eviction_high_watermark_ratio=0.95 \
    > "${LOGS_DIR}/mooncake_master.log" 2>&1 &
PIDS+=($!)
master_pid=$!
wait_tcp mooncake_master 127.0.0.1 "$MOONCAKE_MASTER_PORT" "$master_pid" || { cleanup; exit 1; }

# 2. prefill（只占 P_NPU_DEVICES，开启 L3）
ASCEND_RT_VISIBLE_DEVICES="$P_NPU_DEVICES" \
MF_STORE_PROTOCOL="${MF_STORE_PROTOCOL:-device_urma}" \
SGLANG_HICACHE_MOONCAKE_REUSE_TE=0 \
MOONCAKE_LOCAL_HOSTNAME="$LOCAL_IP" \
sglang serve \
    "${COMMON_ARGS[@]}" \
    "${HICACHE_ARGS[@]}" \
    --hicache-storage-backend-extra-config "$L3_CONFIG" \
    --disaggregation-mode prefill \
    --disaggregation-transfer-backend mooncake \
    --disaggregation-bootstrap-port "$BOOTSTRAP_PORT" \
    --chunked-prefill-size 4096 \
    --port "$PREFILL_PORT" \
    > "${LOGS_DIR}/prefill.log" 2>&1 &
PIDS+=($!)
prefill_pid=$!

# 3. decode（只占 D_NPU_DEVICES）
ASCEND_RT_VISIBLE_DEVICES="$D_NPU_DEVICES" \
sglang serve \
    "${COMMON_ARGS[@]}" \
    --disaggregation-mode decode \
    --disaggregation-transfer-backend mooncake \
    --port "$DECODE_PORT" \
    > "${LOGS_DIR}/decode.log" 2>&1 &
PIDS+=($!)
decode_pid=$!

# 4. 等 prefill/decode 起来后再起 router（router 本身也会重试注册）
wait_tcp prefill 127.0.0.1 "$PREFILL_PORT" "$prefill_pid" || { cleanup; exit 1; }
wait_tcp decode 127.0.0.1 "$DECODE_PORT" "$decode_pid" || { cleanup; exit 1; }

if ! command -v sgl-router >/dev/null 2>&1; then
    echo "Error: 未找到 sgl-router，请先构建/安装 sgl-router。"
    cleanup
    exit 1
fi
# model-id 必须和 server 的 served_model_name 一致（默认就是完整 model_path）
sgl-router \
    --model-id "$MODEL_PATH" \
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
echo "  store   : mooncake_master ${LOCAL_IP}:${MOONCAKE_MASTER_PORT}, log ${LOGS_DIR}/mooncake_master.log"
echo "  request : http://127.0.0.1:${ROUTER_PORT}"
echo "Ctrl-C to stop all processes."

wait
