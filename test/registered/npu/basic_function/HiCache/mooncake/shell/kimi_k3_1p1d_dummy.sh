#!/bin/bash
# Kimi-K3 dummy 权重 · 双机 1P1D PD 分离启动脚本
#
# 三种进程分开启动（同一个脚本，用第一个参数区分）：
#   默认（不带参数）：按本机 IP 自动判断角色
#     P_IP 节点 -> prefill，D_IP 节点 -> decode
#   mooncake_master : 只起 L3 store 的 mooncake master（P 节点）
#   router          : 只起 PD 转发用的 sgl-router（P 节点）
#
# 权重不读真实 checkpoint：--load-format dummy 随机初始化，模型结构只依赖
# config.json（本地文件：D:\Code\trae\kimi\config.json）。
# 由于 bf16 随机权重放不下 2.8T 全量 K3，默认用 --json-model-override-args
# 把 text_config 裁剪成小模型（层数/专家数/MoE 中间维），并关闭量化。
# 如需保留全量结构，设 DUMMY_TRUNCATE=0（注意：全量 K3 约 2.8T 参数，dummy bf16
# 权重远超单机显存，一般跑不起来，仅用于确有完整结构需求的场景）。
#
# 同时在 prefill 节点开启 L3 HiCache（--hicache-storage-backend mooncake）：
# 脚本会在 P 节点后台拉起 mooncake_master，并把本机 IP 写入 store 的
# extra-config / TENT 配置。decode 节点只做 PD 交接，不挂 L3。
#
# 用法（A5 双机，两台机器分别执行同一份脚本）
#
# 0. 前置条件
#    - A5 单机 8 卡，两台机器各跑一个池（脚本默认 --tp-size 8），已装 CANN + mooncake/memfabric，
#      建议 root 执行（脚本会调 cpufreq/sysctl，失败会自动跳过）。
#    - 两台机器把本脚本放到同一路径，并用 MODEL_PATH 指向同一个已存在的模型目录
#      （目录下需已有 config.json，脚本不会创建该目录、也不会拷贝文件）：
#        export MODEL_PATH=/mnt/share/recipes/kimi/kimi_k3_dummy
#
# 1. 按实际环境改脚本顶部变量
#    - P_IP / D_IP：prefill、decode 两台机器的 IP（按 hostname -I 的结果填）
#    - NIC_NAME：HCCL/GLOO 通信网卡（默认 enp35s0f2，按需改）
#    - SERVICE_PORT=30000、ROUTER_PORT=8000、BOOTSTRAP_PORT=8998、MOONCAKE_MASTER_PORT=50051
#
# 2. 启动（先 cd 到脚本目录；每个进程各开一个 tmux/终端，前台运行，每个终端都要
#    先 export MODEL_PATH）
#    P 节点（顺序：master 先起来，prefill/decode 起来后再起 router）：
#        bash kimi_k3_1p1d_dummy.sh mooncake_master   # L3 store master
#        bash kimi_k3_1p1d_dummy.sh                   # prefill（按本机 IP 识别）
#        bash kimi_k3_1p1d_dummy.sh router            # PD router，端口 8000
#    D 节点：
#        bash kimi_k3_1p1d_dummy.sh                   # decode（按本机 IP 识别）
#    prefill 启动前会检查 mooncake_master 端口，未就绪会直接报错退出；
#    router 可以在 prefill/decode 就绪前启动，sgl-router 会周期性重试未注册的 worker。
#    可选环境变量：
#        MODEL_PATH=/path/to/dir          # 必填，使用者提供的模型目录（需已含 config.json）
#        TOKENIZER_PATH=/path/to/tokenizer # 有 tokenizer 时启用文本输入
#        DUMMY_TRUNCATE=0                  # 保留全量结构（全量 dummy 权重一般放不下）
#        HICACHE_RATIO=1.2                 # L2 host 池倍率
#        L3_SEGMENT_SIZE=8gb               # L3 每 rank 段大小（不支持 mb）
#
# 3. 确认服务
#    - P 节点：curl http://<P_IP>:8000/health      # router
#    - 日志：logs/prefill_latest.log、logs/decode_latest.log、
#            logs/router_latest.log、logs/mooncake_master_latest.log
#
# 4. 发请求 / 压测
#    - dummy 模式默认 --skip-tokenizer-init，服务端只接受 input_ids；请求必须走
#      router http://<P_IP>:8000（PD 的 decode 需要 router 注入 bootstrap_host/
#      bootstrap_port/bootstrap_room，直连 30000 端口不会完成交接）。
#    - 缓存命中率压测：bash kimi_k3_bench_cache_hit.sh l3   # host | l3 | all
#      （HOST=<P_IP> PORT=8000 MODEL=<真实 K3 tokenizer 目录>）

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
# 节点拓扑与端口
# ---------------------------------------------------------------------------
P_IP=('141.61.94.103')
D_IP=('141.61.94.111')

SERVICE_PORT=30000          # prefill/decode 各自的服务端口（两台机器可复用）
ROUTER_PORT=8000            # router 对外端口（跑在 P 节点）
BOOTSTRAP_PORT=8998         # PD 交接 bootstrap 端口（仅 prefill）

MOONCAKE_MASTER_PORT=50051  # mooncake_master 端口（跑在 P 节点）
MOONCAKE_METRICS_PORT=9003
L3_SEGMENT_SIZE=${L3_SEGMENT_SIZE:-8gb}   # 每个 scheduler rank 的单段大小，不支持 mb 后缀
HICACHE_RATIO=${HICACHE_RATIO:-1.2}       # L2 host 池相对设备池的倍率

# 每台机器的 RDMA/通信网卡，按实际环境修改
NIC_NAME=${NIC_NAME:-enp35s0f2}

# 第一个参数：空 = 按本机 IP 起 prefill/decode；mooncake_master / router = 单独进程
MODE=${1:-}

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

# 有 tokenizer 就用；没有则跳过初始化（dummy 只验证 PD 链路，请求需带 input_ids）。
# 未显式设置 TOKENIZER_PATH 时，若 MODEL_PATH 下存在 tokenizer 文件则自动启用。
if [ -z "${TOKENIZER_PATH:-}" ]; then
    for f in tokenizer.json tokenizer.model tiktoken.model vocab.json; do
        if [ -f "$MODEL_PATH/$f" ]; then
            TOKENIZER_PATH="$MODEL_PATH"
            echo "Detected tokenizer files in MODEL_PATH, enabling tokenizer init."
            break
        fi
    done
fi
TOKENIZER_ARGS=(--skip-tokenizer-init)
if [ -n "${TOKENIZER_PATH:-}" ]; then
    TOKENIZER_ARGS=(--tokenizer-path "$TOKENIZER_PATH")
fi

# ---------------------------------------------------------------------------
# 公共环境变量（对齐 kimi_k3.sh / dummy 用例）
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

mkdir -p logs

# 每台节点用自己的 IP 生成 TENT 配置（metadata_type=p2p 时每节点自建 RPC server）
write_tent_conf() {
    cat > /tmp/memfabric_tent.json <<EOF
{
  "metadata_type": "p2p",
  "rpc_server_hostname": "$1",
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
}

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
    --tp-size 8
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
    --port "$SERVICE_PORT"
    "${TOKENIZER_ARGS[@]}"
)

# L3 HiCache 只在 prefill 池开启：共享前缀在 prefill 侧命中，L2 host 池 + L3
# mooncake store 两级。store 的 master 由 P 节点在启动前拉起。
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

# L3 store master，单独进程启动（P 节点，需先于 prefill 就绪）
run_mooncake_master() {
    if ! command -v mooncake_master >/dev/null 2>&1; then
        echo "Error: 未找到 mooncake_master，L3 HiCache 需要先安装 mooncake。"
        exit 1
    fi
    mooncake_master \
        --rpc_address=0.0.0.0 \
        --rpc_port="$MOONCAKE_MASTER_PORT" \
        --metrics_host=127.0.0.1 \
        --metrics_port="$MOONCAKE_METRICS_PORT" \
        --eviction_high_watermark_ratio=0.95 \
        2>&1 | tee "logs/mooncake_master_$(date +%Y-%m-%d_%H-%M-%S).log" "logs/mooncake_master_latest.log"
    exit "${PIPESTATUS[0]}"
}

# prefill 启动前确认 master 已就绪（store client 连不上 master 时不会重试）
check_mooncake_master() {
    if (exec 3<>"/dev/tcp/${P_IP[0]}/${MOONCAKE_MASTER_PORT}") 2>/dev/null; then
        return
    fi
    echo "Error: mooncake_master (${P_IP[0]}:${MOONCAKE_MASTER_PORT}) 未就绪，请先在 P 节点执行："
    echo "  bash $(basename "$0") mooncake_master"
    exit 1
}

# PD router，单独进程启动（P 节点）
run_router() {
    if ! command -v sgl-router >/dev/null 2>&1; then
        echo "Error: 未找到 sgl-router，请先构建/安装 sgl-router。"
        exit 1
    fi
    # model-id 必须和 server 的 served_model_name 一致（默认就是完整 model_path）
    sgl-router \
        --model-id "$MODEL_PATH" \
        --no-tokenizer \
        --worker-urls "http://${P_IP[0]}:${SERVICE_PORT}" "http://${D_IP[0]}:${SERVICE_PORT}" \
        --host 0.0.0.0 --port "$ROUTER_PORT" \
        --disable-circuit-breaker \
        2>&1 | tee "logs/router_$(date +%Y-%m-%d_%H-%M-%S).log" "logs/router_latest.log"
    exit "${PIPESTATUS[0]}"
}

# ---------------------------------------------------------------------------
# 按本机 IP 判断角色并启动
# ---------------------------------------------------------------------------
LOCAL_IPS=$(hostname -I 2>/dev/null)
ROLE=""
LOCAL_IP=""

for ip in $LOCAL_IPS; do
    for p in "${P_IP[@]}"; do
        if [ "$ip" = "$p" ]; then ROLE="prefill"; LOCAL_IP="$ip"; fi
    done
    for d in "${D_IP[@]}"; do
        if [ "$ip" = "$d" ]; then ROLE="decode"; LOCAL_IP="$ip"; fi
    done
done

write_tent_conf "${LOCAL_IP:-127.0.0.1}"

case "$MODE" in
    mooncake_master)
        run_mooncake_master
        ;;
    router)
        run_router
        ;;
    "") ;;
    *)
        echo "Error: 未知模式 '$MODE'。用法: bash $(basename "$0") [mooncake_master|router]（不传参数按 IP 起 prefill/decode）"
        exit 1
        ;;
esac

if [ "$ROLE" = "prefill" ]; then
    echo "Prefill node -> ${LOCAL_IP}"

    # L3 store client：MemFabric TENT over device path，独立于 PD 的 Mooncake TE
    export MF_STORE_PROTOCOL="${MF_STORE_PROTOCOL:-device_urma}"
    export SGLANG_HICACHE_MOONCAKE_REUSE_TE=0
    export MOONCAKE_LOCAL_HOSTNAME="$LOCAL_IP"
    check_mooncake_master
    L3_CONFIG=$(cat <<EOF
{"master_server_address":"${P_IP[0]}:${MOONCAKE_MASTER_PORT}","metadata_server":"P2PHANDSHAKE","protocol":"ascend","global_segment_size":"${L3_SEGMENT_SIZE}","local_hostname":"${LOCAL_IP}","extra_backend_tag":"pd-1p1d-kimi-k3-dummy"}
EOF
)

    sglang serve \
        "${COMMON_ARGS[@]}" \
        "${HICACHE_ARGS[@]}" \
        --hicache-storage-backend-extra-config "$L3_CONFIG" \
        --disaggregation-mode prefill \
        --disaggregation-transfer-backend mooncake \
        --disaggregation-bootstrap-port "$BOOTSTRAP_PORT" \
        --chunked-prefill-size 4096 \
        2>&1 | tee "logs/prefill_$(date +%Y-%m-%d_%H-%M-%S).log" "logs/prefill_latest.log"
    exit "${PIPESTATUS[0]}"
fi

if [ "$ROLE" = "decode" ]; then
    echo "Decode node -> ${LOCAL_IP}"
    sglang serve \
        "${COMMON_ARGS[@]}" \
        --disaggregation-mode decode \
        --disaggregation-transfer-backend mooncake \
        2>&1 | tee "logs/decode_$(date +%Y-%m-%d_%H-%M-%S).log" "logs/decode_latest.log"
    exit "${PIPESTATUS[0]}"
fi

echo "Error: Local IP ($LOCAL_IPS) not found in P_IP/D_IP list."
exit 1
