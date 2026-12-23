#!/bin/bash

# GLM-5.3 dummy 权重 · 双机 1P1D PD 分离启动脚本（PD 传输 + L3 HiCache 均使用 Mooncake）
#
# 拓扑：
#   - P_IPS 中的机器起 prefill 池，D_IPS 中的机器起 decode 池，每台机器执行同一份脚本，
#     脚本通过 hostname -I 与本机 IP 匹配自动判断角色。
#   - PD KV 传输：--disaggregation-transfer-backend mooncake（TENT / MemFabric device_urma）。
#   - L3 HiCache 只在 prefill 池开启：L2 host 池（--hicache-ratio）+ L3 Mooncake store
#     （--hicache-storage-backend mooncake）。decode 池只做 PD 交接，不挂 L3。
#   - prefill 首节点（P_IPS[0]）会自动后台拉起 mooncake_master 作为 store master，
#     其余 prefill 节点等待该端口就绪后再启动，脚本退出时回收 master。
#   - prefill 首节点还会后台拉起 sgl-router（默认 8000）作为 PD 请求入口，
#     并把所有 prefill / decode worker 注册进去，脚本退出时一起回收。
#
# 权重不读真实 checkpoint：--load-format dummy 随机初始化，模型结构只依赖
# config.json（GLM-5.3 / GlmMoeDsaForCausalLM，内容同 GLM-5.3-W8A8C8-mxfp8/config.json）。
# 默认用 --json-model-override-args 把结构裁成小模型（层数 / 专家数 / MoE 中间维），
# 并关掉量化，否则 78 层 256 专家的 bf16 随机权重放不下单机 8 卡。
# 如需保留全量结构，设 DUMMY_TRUNCATE=0（一般跑不起来，仅供有完整结构需求的场景）。
#
# 前置条件：
#   - A5 单机 8 卡，已装 CANN、mooncake / memfabric_hybrid，且 mooncake_master、
#     sgl-router 均已安装并在 PATH 中。
#   - 两台机器把本脚本放到同一路径，并用 MODEL_PATH 指向同一个已存在的模型目录
#     （目录下需已有 config.json，脚本不会创建该目录、也不会拷贝文件）。
#   - TENT / MemFabric 配置由脚本按本机 IP 自动生成到 /tmp（prefill:
#     /tmp/memfabric_tent_p.json, decode: /tmp/memfabric_tent_d.json），无需手工准备。
#
# 使用方法：
#   1. 节点 IP / 网卡默认值见 "Cluster Config" 段, 可通过环境变量覆盖（多节点用空格分隔）：
#        MODEL_PATH=/path/to/dir P_IPS="141.61.45.105" P_IFS="enp34s0f1" \
#          D_IPS="141.61.45.113" D_IFS="enp34s0f1" bash glm53_a5_1p1d_16p_dummy.sh
#   2. P 节点执行：bash glm53_a5_1p1d_16p_dummy.sh     # 起 prefill + mooncake_master + router
#      D 节点执行：bash glm53_a5_1p1d_16p_dummy.sh     # 起 decode
#   3. 请求入口：http://<P_IP>:8000（router 日志见 ${ROOT}/logs/<时间戳>/router.log；worker 未就绪时
#      router 会周期性重试）。PD 的 decode 需要 router 注入 bootstrap_host / bootstrap_port，
#      直连 30000 端口不会完成交接。
#   4. dummy 模式默认 --skip-tokenizer-init（MODEL_PATH 下没有完整 tokenizer 时），
#      服务端只接受 input_ids；若 MODEL_PATH 下 tokenizer_config.json 与词表文件齐全
#      会自动启用并挂 glm45 / glm47 解析器，也可用 TOKENIZER_PATH 显式指定。
#   5. 缓存命中率：--enable-cache-report 已开启，可查看 /metrics 中的
#      cache hit（L2 host）与 storage hit（L3）计数。
#      服务日志（tee 同时输出到终端）：${ROOT}/logs/<时间戳>/prefill.log、decode.log、
#      router.log、mooncake_master.log。
#
# 可调环境变量：
#   P_IPS / P_IFS           prefill 各节点 IP / HCCL 网卡（空格分隔，一一对应），
#                           默认 "141.61.45.105" / "enp34s0f1"
#   D_IPS / D_IFS           decode 各节点 IP / HCCL 网卡（空格分隔，一一对应），
#                           默认 "141.61.45.113" / "enp34s0f1"
#   GLOO_SOCKET_IFNAME      Gloo 通信网卡，默认 data0.3001
#   MODEL_PATH              模型目录，默认 /mnt/share/weight/GLM-5.3-W8A8C8-mxfp8
#                           （只需已含 config.json）
#   TOKENIZER_PATH          有 tokenizer 时启用文本输入（默认在 MODEL_PATH 下自动探测）
#   DUMMY_TRUNCATE          1=裁剪模型结构（默认），0=保留全量结构
#   DUMMY_NUM_LAYERS / DUMMY_NUM_EXPERTS / DUMMY_EXPERTS_PER_TOKEN /
#   DUMMY_MOE_INTERMEDIATE_SIZE  裁剪后的小模型结构，默认 8 / 32 / 8 / 512
#   MOONCAKE_MASTER_PORT    L3 store master 端口，默认 50051
#   MOONCAKE_METRICS_PORT   master metrics 端口，默认 9003
#   MOONCAKE_MASTER_TIMEOUT 等待 master 就绪的超时秒数，默认 600
#   MOONCAKE_KV_LEASE_TTL_MS  store 读 lease 有效期(ms)，默认 10000
#   L3_SEGMENT_SIZE         整个 store 池的段大小，默认 8gb
#                           （只支持字节数或 gb 后缀，不支持 mb）
#   HICACHE_RATIO           L2 host 池相对设备池的倍率，默认 1.2
#   ROUTER_PORT             sgl-router 监听端口，默认 8000
#   MF_PROTOCOL / MF_STORE_PROTOCOL  MemFabric 传输协议，默认 device_urma
#
# ===== Cleanup =====
set -o pipefail

unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING

pkill -9 python  2>/dev/null || true
pkill -9 sglang 2>/dev/null || true
pkill -9 VLLM   2>/dev/null || true
pkill -9 sgl-router 2>/dev/null || true
pkill -9 mooncake_master 2>/dev/null || true

# ===== Environment =====
echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>/dev/null || true
sysctl -w vm.swappiness=0 2>/dev/null || true
sysctl -w kernel.numa_balancing=0 2>/dev/null || true

for f in \
  /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize/bin/set_env.bash \
  /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custom_transformer/bin/set_env.bash \
  /usr/local/Ascend/ascend-toolkit/latest/set_env.sh \
  /usr/local/Ascend/nnal/atb/set_env.sh \
  /usr/local/memfabric_hybrid/set_env.sh; do
  [ -f "$f" ] && . "$f"
done

# mooncake PD 传输走 TENT，不设置旧的 ascend memfabric store URL
unset ASCEND_MF_STORE_URL

# ===== 动态库路径 =====
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# 每次运行写独立子目录 logs/<时间戳>/，避免覆盖历史日志
LOGS_DIR="${ROOT}/logs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "${LOGS_DIR}"
MOONCAKE_PACKAGE_DIR="$(python3 -c 'import pathlib,mooncake; print(pathlib.Path(mooncake.__file__).parent)' | tail -1)"
MEMFABRIC_PACKAGE_DIR="$(python3 -c 'import pathlib,memfabric_hybrid; print(pathlib.Path(memfabric_hybrid.__file__).parent)' | tail -1)"
export LD_LIBRARY_PATH="$MEMFABRIC_PACKAGE_DIR/lib:$MOONCAKE_PACKAGE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# ===== Environment (A5 原版) =====
# 多机 + L3 store 初始化会阻塞 scheduler 数分钟，HCCL 超时需放大
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_EXEC_TIMEOUT=1800
export HCCL_OP_EXPANSION_MODE=AIV
# DeepEP normal dispatch 需要按公式预留 HCCL 缓冲，默认 200MB 放不下
# （2 * (102 + 4 + 512*6144*3*8 / 1MB) ≈ 356MB）；1200 与其它 A5 dummy 用例一致
export HCCL_BUFFSIZE=1200
export ACL_DEVICE_SYNC_TIMEOUT=60
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export MF_HYBM_USE_VMM_SEGMENT=1
export STREAMS_PER_DEVICE=32
export ASCEND_USE_FIA=1
export TRANSFORMERS_VERBOSITY=error
export SGLANG_SET_CPU_AFFINITY=1
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1800
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1800
# dummy 权重是 bf16：normal 模式若按 int8 量化激活，会和 bf16 权重不匹配
# （npu_grouped_matmul: x DT_INT8 / weight BFLOAT16 not supported），必须关掉
export DEEP_NORMAL_MODE_USE_INT8_QUANT=0
export DEEPEP_NORMAL_LONG_SEQ_ROUND=64
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=512
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/tmp/triton_cache}

# PD KV 传输：mooncake + TENT（MemFabric device_urma，A5）
export MC_USE_TENT=1
export MF_PROTOCOL=${MF_PROTOCOL:-device_urma}
export MF_TRANSFER_TIMEOUT=10000
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true

# ===== L3 HiCache (Mooncake store) =====
# store master 只在 prefill 首节点启动, 其余 prefill 节点连过去
MOONCAKE_MASTER_PORT=${MOONCAKE_MASTER_PORT:-50051}
MOONCAKE_METRICS_PORT=${MOONCAKE_METRICS_PORT:-9003}
MOONCAKE_MASTER_TIMEOUT=${MOONCAKE_MASTER_TIMEOUT:-600}
# store 读（BatchGet）的 lease 有效期(ms)。A5 上 L3 大页传输可能超过 mooncake 默认 5s，
# 过期会刷 LEASE_EXPIRED、storage 命中率恒为 0；官方 GLM-5.3 配方取 10000
MOONCAKE_KV_LEASE_TTL_MS=${MOONCAKE_KV_LEASE_TTL_MS:-10000}
# 整个 store 池的段大小, 只支持字节数或 gb 后缀
L3_SEGMENT_SIZE=${L3_SEGMENT_SIZE:-8gb}
# L2 host 池相对设备池的倍率
HICACHE_RATIO=${HICACHE_RATIO:-1.2}
# PD 请求入口 (sgl-router, 只在 prefill 首节点启动)
ROUTER_PORT=${ROUTER_PORT:-8000}

SERVICE_PORT=30000          # prefill/decode 各自的服务端口（两台机器可复用）
BOOTSTRAP_PORT=8998         # PD 交接 bootstrap 端口（仅 prefill）

# ===== Model Config =====
# dummy 只读 config.json；目录必须由使用者提供（脚本不创建、不拷贝）
MODEL_PATH=${MODEL_PATH:-/mnt/share/weight/GLM-5.3-W8A8C8-mxfp8}
if [ ! -f "$MODEL_PATH/config.json" ]; then
  echo "Error: 找不到 $MODEL_PATH/config.json"
  echo "请用 MODEL_PATH=/path/to/dir 指定一个已含 GLM-5.3 config.json 的目录。"
  exit 1
fi
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-glm53}

# dummy 随机权重默认用 bf16，需关掉 checkpoint 里的 w8a8/mxfp8 量化配置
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

# GLM-5.3 是扁平 config（无 text_config）；VLM 类 checkpoint 才有 text_config
nested = isinstance(raw.get("text_config"), dict)
text = raw["text_config"] if nested else raw

num_layers = int(num_layers)
first_dense = int(text.get("first_k_dense_replace") or 0)
# 至少保留一层 dense + 一层 MoE
num_layers = max(num_layers, first_dense + 1)

override = {
    "num_hidden_layers": num_layers,
    "n_routed_experts": int(num_experts),
    "num_experts": int(num_experts),
    "num_experts_per_tok": min(int(top_k), int(num_experts)),
    "moe_intermediate_size": int(moe_inter),
    # dummy 权重是 bf16，必须关掉 w8a8/mxfp8 量化布局
    "quantization_config": None,
}
# 逐层结构列表必须和 num_hidden_layers 同长，否则截断后按层索引会错位
for key in ("mlp_layer_types", "indexer_types", "layer_types"):
    if isinstance(text.get(key), list):
        override[key] = text[key][:num_layers]

print(json.dumps({"text_config": override} if nested else override))
PY
  )
else
  DUMMY_OVERRIDE='{}'
fi

# 有完整 tokenizer 就用；否则跳过初始化（dummy 只验证 PD 链路，压测脚本会直接发 input_ids）。
# 注意：只放 tokenizer.json、没有 tokenizer_config.json 时不能自动启用——sglang 读不到
# tokenizer_config.json 会把这个本地目录当成 HF repo id 去下载，直接抛 HFValidationError。
# 需要显式启用时设 TOKENIZER_PATH=<完整 tokenizer 目录>。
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
PARSER_ARGS=()
if [ -n "${TOKENIZER_PATH:-}" ]; then
  TOKENIZER_ARGS=(--tokenizer-path "$TOKENIZER_PATH")
  PARSER_ARGS=(--reasoning-parser glm45 --tool-call-parser glm47)
fi

# ===== Cluster Config ===========================================
# A5 机型单机 8 NPU; P_NNODES / D_NNODES 由 P_IPS / D_IPS 的数量决定
# 并行策略: TP = 节点数 x 8
# ================================================================

# 节点 IP 与 HCCL 网卡, 支持外部环境变量覆盖, 多节点用空格分隔, IP 与网卡一一对应:
#   P_IPS="141.61.45.105 141.61.45.106" P_IFS="enp34s0f1 enp34s0f1" \
#   D_IPS="141.61.45.113" D_IFS="enp34s0f1" bash glm53_a5_1p1d_16p_dummy.sh
# Prefill 节点
read -r -a P_IPS <<< "${P_IPS:-141.61.45.105}"
read -r -a P_IFS <<< "${P_IFS:-enp34s0f1}"

# Decode 节点
read -r -a D_IPS <<< "${D_IPS:-141.61.45.113}"
read -r -a D_IFS <<< "${D_IFS:-enp34s0f1}"

if [[ ${#P_IPS[@]} -ne ${#P_IFS[@]} || ${#D_IPS[@]} -ne ${#D_IFS[@]} ]]; then
  echo "ERROR: P_IPS/P_IFS 或 D_IPS/D_IFS 数量不一致"
  echo "  P_IPS=[${P_IPS[*]}] P_IFS=[${P_IFS[*]}]"
  echo "  D_IPS=[${D_IPS[*]}] D_IFS=[${D_IFS[*]}]"
  exit 1
fi

export HCCL_HOST_SOCKET_PORT_RANGE=auto
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-data0.3001}"

unset HCCL_IF_IP 2>/dev/null || true
unset HCCL_SOCKET_FAMILY 2>/dev/null || true
unset RANK_TABLE_FILE 2>/dev/null || true

NUM_NPUS_PER_NODE=8

P_NNODES=${#P_IPS[@]}
D_NNODES=${#D_IPS[@]}

# 并行度 (总 NPU = TP_SIZE):  P/D 各自 TP = 节点数 x 8
P_TP_SIZE=$(( P_NNODES * NUM_NPUS_PER_NODE ))
D_TP_SIZE=$(( D_NNODES * NUM_NPUS_PER_NODE ))
# ================================================================

P_MASTER="${P_IPS[0]}"
D_MASTER="${D_IPS[0]}"
P_DIST_INIT="${P_MASTER}:5567"
D_DIST_INIT="${D_MASTER}:5569"

# 等待 TCP 端口就绪 (mooncake_master 未就绪时 store client 不会重试)
wait_port() {
  local name=$1 host=$2 port=$3
  local deadline=$((SECONDS + MOONCAKE_MASTER_TIMEOUT))
  while [[ "$SECONDS" -lt "$deadline" ]]; do
    if (exec 3<>"/dev/tcp/${host}/${port}") 2>/dev/null; then
      echo "${name} ready at ${host}:${port}"
      return 0
    fi
    sleep 2
  done
  echo "ERROR: ${name} not ready at ${host}:${port} after ${MOONCAKE_MASTER_TIMEOUT}s"
  return 1
}

# 按本机 IP 生成 TENT / MemFabric 配置 (metadata_type=p2p 时每节点自建 RPC server),
# PD 传输与 L3 store 共用这份配置
write_tent_conf() {
  local path=$1 host=$2
  cat > "$path" <<EOF
{
  "metadata_type": "p2p",
  "rpc_server_hostname": "${host}",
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
  export MC_TENT_CONF="$path"
}

# 退出时回收本脚本拉起的后台进程 (mooncake_master / sgl-router)
cleanup_children() {
  if [[ -n "${MOONCAKE_MASTER_PID:-}" ]]; then
    kill "${MOONCAKE_MASTER_PID}" 2>/dev/null || true
  fi
  if [[ -n "${ROUTER_PID:-}" ]]; then
    kill "${ROUTER_PID}" 2>/dev/null || true
  fi
}
trap cleanup_children EXIT

# ===== 公共启动参数 =====
COMMON_ARGS=(
  --model-path "$MODEL_PATH"
  --served-model-name "$SERVED_MODEL_NAME"
  --trust-remote-code
  --disable-multimodal
  --attention-backend ascend
  --device npu
  --dtype bfloat16
  # 随机权重：不读真实 checkpoint，只依赖 config.json
  --load-format dummy
  --json-model-override-args "$DUMMY_OVERRIDE"
  --moe-a2a-backend deepep
  --deepep-mode auto
  # dummy 权重是 bf16，显式让 DeepEP 按 bf16 分发激活
  --deepep-dispatcher-output-dtype bf16
  --disable-shared-experts-fusion
  --moe-dense-tp 1
  --disable-custom-all-reduce
  --disable-prefill-cuda-graph
  --disable-decode-cuda-graph
  --mem-fraction-static 0.8
  --max-running-requests 16
  # 关闭 graph 后 NPU MLA decode 每步都会拼接整层 KV，池子开太大容易 OOM
  --max-total-tokens 65536
  --watchdog-timeout 9000
  --enable-metrics
  --host 0.0.0.0
  --port "$SERVICE_PORT"
  "${TOKENIZER_ARGS[@]}"
  "${PARSER_ARGS[@]}"
)

# L3 HiCache 只在 prefill 池开启：共享前缀在 prefill 侧命中，L2 host 池 + L3
# mooncake store 两级。store 的 master 由 prefill 首节点自动拉起。
# GLM-5.3 是 MLA 架构，用 layer_first（NPU 上会解析为 layer_first_kv_split）。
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

# ===== Auto-detect node by matching local IPs ==================
LOCAL_HOST1=$(hostname -I | awk '{print $1}')
LOCAL_HOST2=$(hostname -I | awk '{print $2}')

# ===== Launch Prefill nodes ====================================
for i in "${!P_IPS[@]}"; do
  if [[ "$LOCAL_HOST1" == "${P_IPS[$i]}" || "$LOCAL_HOST2" == "${P_IPS[$i]}" ]]; then
    export HCCL_SOCKET_IFNAME="${P_IFS[$i]}"
    echo "========================================"
    echo "Launching GLM5.3 dummy Prefill node ${i}"
    echo "node-rank       : ${i}"
    echo "local IPs       : ${LOCAL_HOST1} ${LOCAL_HOST2}"
    echo "dist-init-addr  : ${P_DIST_INIT}"
    echo "nnodes          : ${P_NNODES}"
    echo "tp-size         : ${P_TP_SIZE}"
    echo "HCCL interface  : ${HCCL_SOCKET_IFNAME}"
    echo "GLOO interface  : ${GLOO_SOCKET_IFNAME}"
    echo "bootstrap       : ${BOOTSTRAP_PORT}"
    echo "store           : ${P_MASTER}:${MOONCAKE_MASTER_PORT}"
    echo "========================================"

    # ===== L3 HiCache store (Mooncake) =====
    # 生成 TENT 配置 (PD 传输 + L3 store 共用)
    write_tent_conf "/tmp/memfabric_tent_p.json" "${P_IPS[$i]}"
    # store client 走本机设备路径, 与 PD 的 TENT 传输分开, 不要复用 PD TE
    export MF_STORE_PROTOCOL="${MF_STORE_PROTOCOL:-device_urma}"
    export SGLANG_HICACHE_MOONCAKE_REUSE_TE=0
    export MOONCAKE_LOCAL_HOSTNAME="${P_IPS[$i]}"

    # 只在 prefill 首节点启动 store master, 其余 prefill 节点连过去
    if [[ "$i" -eq 0 ]]; then
      if ! command -v mooncake_master >/dev/null 2>&1; then
        echo "ERROR: 未找到 mooncake_master, L3 HiCache 需要先安装 mooncake 并加入 PATH"
        exit 1
      fi
      echo "Starting mooncake_master (L3 store) on ${P_IPS[$i]}:${MOONCAKE_MASTER_PORT}"
      mooncake_master \
        --rpc_address=0.0.0.0 \
        --rpc_port="${MOONCAKE_MASTER_PORT}" \
        --metrics_host=127.0.0.1 \
        --metrics_port="${MOONCAKE_METRICS_PORT}" \
        --eviction_high_watermark_ratio=0.95 \
        --default_kv_lease_ttl "${MOONCAKE_KV_LEASE_TTL_MS}" \
        > "${LOGS_DIR}/mooncake_master.log" 2>&1 &
      MOONCAKE_MASTER_PID=$!
    fi
    wait_port mooncake_master "${P_MASTER}" "${MOONCAKE_MASTER_PORT}" || exit 1

    # ===== sgl-router (PD 请求入口) =====
    # 只在 prefill 首节点启动, 注册所有 prefill / decode worker;
    # worker 未就绪时 sgl-router 会周期性重试, 因此可以先于服务监听启动
    if [[ "$i" -eq 0 ]]; then
      if ! command -v sgl-router >/dev/null 2>&1; then
        echo "ERROR: 未找到 sgl-router, 请先构建/安装 sgl-router 并加入 PATH"
        exit 1
      fi
      ROUTER_WORKER_URLS=()
      for ip in "${P_IPS[@]}"; do
        ROUTER_WORKER_URLS+=("http://${ip}:${SERVICE_PORT}")
      done
      for ip in "${D_IPS[@]}"; do
        ROUTER_WORKER_URLS+=("http://${ip}:${SERVICE_PORT}")
      done
      echo "Starting sgl-router on 0.0.0.0:${ROUTER_PORT}, workers: ${ROUTER_WORKER_URLS[*]}"
      sgl-router \
        --model-id "$SERVED_MODEL_NAME" \
        --no-tokenizer \
        --worker-urls "${ROUTER_WORKER_URLS[@]}" \
        --host 0.0.0.0 \
        --port "$ROUTER_PORT" \
        --disable-circuit-breaker \
        > "${LOGS_DIR}/router.log" 2>&1 &
      ROUTER_PID=$!
    fi

    L3_CONFIG="{\"master_server_address\":\"${P_MASTER}:${MOONCAKE_MASTER_PORT}\",\"metadata_server\":\"P2PHANDSHAKE\",\"protocol\":\"ascend\",\"global_segment_size\":\"${L3_SEGMENT_SIZE}\",\"local_hostname\":\"${P_IPS[$i]}\",\"extra_backend_tag\":\"pd-1p1d-glm5.3-w8a8-dummy\"}"

    python3 -m sglang.launch_server \
      "${COMMON_ARGS[@]}" \
      "${HICACHE_ARGS[@]}" \
      --hicache-storage-backend-extra-config "${L3_CONFIG}" \
      --nnodes ${P_NNODES} \
      --node-rank ${i} \
      --dist-init-addr ${P_DIST_INIT} \
      --tp-size ${P_TP_SIZE} \
      --disaggregation-mode prefill \
      --disaggregation-transfer-backend mooncake \
      --disaggregation-bootstrap-port "$BOOTSTRAP_PORT" \
      --chunked-prefill-size 4096 2>&1 | tee "${LOGS_DIR}/prefill.log"

    exit 1
  fi
done


# ===== Launch Decode nodes =====================================
for i in "${!D_IPS[@]}"; do
  if [[ "$LOCAL_HOST1" == "${D_IPS[$i]}" || "$LOCAL_HOST2" == "${D_IPS[$i]}" ]]; then
    export HCCL_SOCKET_IFNAME="${D_IFS[$i]}"
    export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
    export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32
    # 生成 TENT 配置 (PD 传输)
    write_tent_conf "/tmp/memfabric_tent_d.json" "${D_IPS[$i]}"

    echo "========================================"
    echo "Launching GLM5.3 dummy Decode node ${i}"
    echo "node-rank       : ${i}"
    echo "local IPs       : ${LOCAL_HOST1} ${LOCAL_HOST2}"
    echo "dist-init-addr  : ${D_DIST_INIT}"
    echo "nnodes          : ${D_NNODES}"
    echo "tp-size         : ${D_TP_SIZE}"
    echo "HCCL interface  : ${HCCL_SOCKET_IFNAME}"
    echo "GLOO interface  : ${GLOO_SOCKET_IFNAME}"
    echo "========================================"

    python3 -m sglang.launch_server \
      "${COMMON_ARGS[@]}" \
      --nnodes ${D_NNODES} \
      --node-rank ${i} \
      --dist-init-addr ${D_DIST_INIT} \
      --tp-size ${D_TP_SIZE} \
      --disaggregation-mode decode \
      --disaggregation-transfer-backend mooncake 2>&1 | tee "${LOGS_DIR}/decode.log"

    exit 1
  fi
done

echo "ERROR: local IPs [${LOCAL_HOST1} ${LOCAL_HOST2}] not found in P_IPS=[${P_IPS[*]}] or D_IPS=[${D_IPS[*]}]"
exit 1
