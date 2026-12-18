#!/bin/bash

# DeepSeek-V4.1-Flash A5 双机 1P1D PD 分离启动脚本（PD 传输 + L3 HiCache 均使用 Mooncake）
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
# 前置条件：
#   - 已安装 CANN、mooncake / memfabric_hybrid，且 mooncake_master、sgl-router
#     均已安装并在 PATH 中。
#   - TENT / MemFabric 配置由脚本按本机 IP 自动生成到 /tmp（prefill:
#     /tmp/memfabric_tent_p.json, decode: /tmp/memfabric_tent_d.json），无需手工准备。
#
# 使用方法：
#   1. 节点 IP / 网卡默认值见 "Cluster Config" 段, 可通过环境变量覆盖（多节点用空格分隔）：
#        P_IPS="141.61.45.121" P_IFS="lo" D_IPS="141.61.45.122" D_IFS="lo" \
#          bash dsv41_a5_1p1d_16p_real.sh
#   2. P 节点执行：bash dsv41_a5_1p1d_16p_real.sh     # 起 prefill + mooncake_master
#      D 节点执行：bash dsv41_a5_1p1d_16p_real.sh     # 起 decode
#   3. prefill 首节点会自动后台拉起 sgl-router（默认 8000 端口），注册全部
#      prefill / decode worker；请求入口：http://<P_IP>:8000
#      （router 日志见 ${ROOT}/logs/<时间戳>/router.log；router 会在 worker 未就绪时周期性重试）
#   4. 缓存命中率：--enable-cache-report 已开启，可查看 /metrics 中的
#      cache hit（L2 host）与 storage hit（L3）计数。
#      服务日志（tee 同时输出到终端）：${ROOT}/logs/<时间戳>/prefill.log、decode.log、
#      router.log、mooncake_master.log。
#
# 可调环境变量：
#   P_IPS / P_IFS           prefill 各节点 IP / HCCL 网卡（空格分隔，一一对应），
#                           默认 "141.61.45.121" / "enp34s0f1"
#   D_IPS / D_IFS           decode 各节点 IP / HCCL 网卡（空格分隔，一一对应），
#                           默认 "141.61.45.122" / "enp34s0f1"
#   GLOO_SOCKET_IFNAME      Gloo 通信网卡，默认 data0.3001
#   MODEL_PATH              模型路径，默认 /mnt/share/weight/DeepSeek-V4.1-Flash-1017
#   MOONCAKE_MASTER_PORT    L3 store master 端口，默认 50051
#   MOONCAKE_METRICS_PORT   master metrics 端口，默认 9003
#   MOONCAKE_MASTER_TIMEOUT 等待 master 就绪的超时秒数，默认 600
#   L3_SEGMENT_SIZE         每个 scheduler rank 贡献的 store 段大小，默认 8gb
#                           （只支持字节数或 gb 后缀，不支持 mb）
#   HICACHE_RATIO           L2 host 池相对设备池的倍率，默认 1.2
#   ROUTER_PORT             sgl-router 监听端口，默认 8000
#   MF_PROTOCOL / MF_STORE_PROTOCOL  MemFabric 传输协议，默认 device_urma
#
# ===== Cleanup =====
unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING

pkill -9 python  2>/dev/null || true
pkill -9 sglang 2>/dev/null || true
pkill -9 VLLM   2>/dev/null || true
pkill -9 sgl-router 2>/dev/null || true
pkill -9 mooncake_master 2>/dev/null || true


# ===== Environment =====
echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize/bin/set_env.bash
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custom_transformer/bin/set_env.bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
source /usr/local/memfabric_hybrid/set_env.sh
source /usr/local/Ascend/ascend-toolkit/latest/vendors/dsv41a3_transformer/bin/set_env.bash
source /usr/local/Ascend/ascend-toolkit/latest/vendors/dsv41a3cmp_transformer/bin/set_env.bash
source /usr/local/Ascend/nnal/atb/set_env.sh




# ===== Environment =====

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export SGLANG_SET_CPU_AFFINITY=1

# skip gpu branch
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

export SGLANG_DSV4_GRAPH_MAX_SEQ=131072
export SGLANG_DEFAULT_THINKING=1
#export SGLANG_DSV4_REASONING_EFFORT=max
export SGLANG_DSV4_NATIVE_ATTN=0
# export SGLANG_DSV4_DBG_ATTN=1
export SGLANG_SHALLOW_FUSED_ROPE_FQ4=0

export SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1
export SGLANG_COMPRESSOR_DECODE_USE_TRITON=1

export SGLANG_RAGGED_VERIFY_MODE=static

export SGLANG_DSPARK_NVLINK_VOCAB_GATHER=0


ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# 每次运行写独立子目录 logs/<时间戳>/，避免覆盖历史日志
LOGS_DIR="${ROOT}/logs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "${LOGS_DIR}"
MOONCAKE_PACKAGE_DIR="$(python3 -c 'import pathlib,mooncake; print(pathlib.Path(mooncake.__file__).parent)' | tail -1)"
MEMFABRIC_PACKAGE_DIR="$(python3 -c 'import pathlib,memfabric_hybrid; print(pathlib.Path(memfabric_hybrid.__file__).parent)' | tail -1)"
export LD_LIBRARY_PATH="$MEMFABRIC_PACKAGE_DIR/lib:$MOONCAKE_PACKAGE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MF_PROTOCOL=device_urma
export MC_USE_TENT=1
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true

# ===== L3 HiCache (Mooncake store) =====
# store master 只在 prefill 首节点启动, 其余 prefill 节点连过去
MOONCAKE_MASTER_PORT=${MOONCAKE_MASTER_PORT:-50051}
MOONCAKE_METRICS_PORT=${MOONCAKE_METRICS_PORT:-9003}
MOONCAKE_MASTER_TIMEOUT=${MOONCAKE_MASTER_TIMEOUT:-600}
# 每个 scheduler rank 贡献的 store 段大小, 只支持字节数或 gb 后缀
L3_SEGMENT_SIZE=${L3_SEGMENT_SIZE:-8gb}
# L2 host 池相对设备池的倍率
HICACHE_RATIO=${HICACHE_RATIO:-1.2}
# PD 请求入口 (sgl-router, 只在 prefill 首节点启动)
ROUTER_PORT=${ROUTER_PORT:-8000}




# export HCCL_CONNECT_TIMEOUT=300
# export HCCL_EXEC_TIMEOUT=68
# export HCCL_OP_EXPANSION_MODE=AIV
# export ACL_DEVICE_SYNC_TIMEOUT=60

export MF_HYBM_USE_VMM_SEGMENT=1
export ASCEND_MF_TRANSFER_PROTOCOL="device_urma"
# [DEEPEP]
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128
export TRANSFORMERS_VERBOSITY=error
export CANNBOTDSL_CACHE_DIR=/tmp/dsv41/cannbot_cache
# [多机]
#export HCCL_HOST_SOCKET_PORT_RANGE=auto
#export GLOO_SOCKET_IFNAME=data0.3001

unset HCCL_IF_IP 2>/dev/null || true
unset HCCL_SOCKET_FAMILY 2>/dev/null || true
unset RANK_TABLE_FILE 2>/dev/null || true

# ===== Model Config =====
#MODEL_PATH=/mnt/share/weights/deepseekv4-flash-w8a8-mtp
export MODEL_PATH=${MODEL_PATH:-/mnt/share/weight/DeepSeek-V4.1-Flash-1017}
SERVED_MODEL_NAME=dsv4

# ===== Cluster Config ===========================================
# A5 机型单机 8 NPU; P_NNODES / D_NNODES 由 P_IPS / D_IPS 的数量决定
# 并行策略: TP = 节点数 x 8, attention DP 固定 8 (DP 组内做 attention TP)
# ================================================================

# 节点 IP 与 HCCL 网卡, 支持外部环境变量覆盖, 多节点用空格分隔, IP 与网卡一一对应:
#   P_IPS="141.61.45.121 141.61.45.123" P_IFS="eth0 eth0" \
#   D_IPS="141.61.45.122" D_IFS="eth0" bash dsv41_a5_1p1d_16p_real.sh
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

NUM_NPUS_PER_NODE=8

P_NNODES=${#P_IPS[@]}
D_NNODES=${#D_IPS[@]}

# 并行度 (enable-dp-attention 模式下总 NPU = TP_SIZE):
#   P: TP = P_NNODES * 8, attention DP = 8
#   D: TP = D_NNODES * 8, attention DP = 8
P_TP_SIZE=$(( P_NNODES * NUM_NPUS_PER_NODE ))
D_TP_SIZE=$(( D_NNODES * NUM_NPUS_PER_NODE ))
P_DP_SIZE=8
D_DP_SIZE=8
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

#--enable-prefill-cp --cp-strategy interleave \
# export ASCEND_MF_LOG_LEVEL=2
# ===== Auto-detect node by matching local IPs ==================
LOCAL_HOST1=$(hostname -I | awk '{print $1}')
LOCAL_HOST2=$(hostname -I | awk '{print $2}')

# ===== Launch Prefill nodes ====================================
for i in "${!P_IPS[@]}"; do
  if [[ "$LOCAL_HOST1" == "${P_IPS[$i]}" || "$LOCAL_HOST2" == "${P_IPS[$i]}" ]]; then
    export HCCL_SOCKET_IFNAME="${P_IFS[$i]}"
    export DEEPEP_HCCL_BUFFSIZE=1500
    # [Prefill Delay]
    #export SGLANG_SCHEDULER_DECREASE_PREFILL_IDLE=1
    #export SGLANG_PREFILL_DELAYER_MAX_DELAY_PASSES=200
	export SGLANG_ENABLE_WAR_BARRIER=1
	export SGLANG_FORCE_COARSE_WAR_BARRIER=1
    echo "========================================"
    echo "Launching DSV4.1 Prefill node ${i}"
    echo "node-rank       : ${i}"
    echo "local IPs       : ${LOCAL_HOST1} ${LOCAL_HOST2}"
    echo "dist-init-addr  : ${P_DIST_INIT}"
    echo "nnodes          : ${P_NNODES}"
    echo "tp-size         : ${P_TP_SIZE}"
    echo "dp-size         : ${P_DP_SIZE}"
    echo "HCCL interface  : ${HCCL_SOCKET_IFNAME}"
    echo "GLOO interface  : ${GLOO_SOCKET_IFNAME}"
    echo "boostrap        : 8998"
    echo "store           : ${P_MASTER}:${MOONCAKE_MASTER_PORT}"
    echo "========================================"

    # ===== L3 HiCache store (Mooncake) =====
    # 生成 TENT 配置 (PD 传输 + L3 store 共用)
    export MC_TENT_CONF="/tmp/memfabric_tent_p.json"
    write_tent_conf "${MC_TENT_CONF}" "${P_IPS[$i]}"
    # store client 走本机 device_urma, 与 PD 的 TENT 传输分开, 不要复用 PD TE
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
        ROUTER_WORKER_URLS+=("http://${ip}:30000")
      done
      for ip in "${D_IPS[@]}"; do
        ROUTER_WORKER_URLS+=("http://${ip}:30000")
      done
      echo "Starting sgl-router on 0.0.0.0:${ROUTER_PORT}, workers: ${ROUTER_WORKER_URLS[*]}"
      sgl-router \
        --model-id "${SERVED_MODEL_NAME}" \
        --no-tokenizer \
        --worker-urls "${ROUTER_WORKER_URLS[@]}" \
        --host 0.0.0.0 \
        --port "${ROUTER_PORT}" \
        --disable-circuit-breaker \
        > "${LOGS_DIR}/router.log" 2>&1 &
      ROUTER_PID=$!
    fi

    L3_CONFIG="{\"master_server_address\":\"${P_MASTER}:${MOONCAKE_MASTER_PORT}\",\"metadata_server\":\"P2PHANDSHAKE\",\"protocol\":\"ascend\",\"global_segment_size\":\"${L3_SEGMENT_SIZE}\",\"local_hostname\":\"${P_IPS[$i]}\",\"extra_backend_tag\":\"pd-1p1d-dsv41-a5\"}"

    python3 -m sglang.launch_server \
      --model-path ${MODEL_PATH} \
      --served-model-name "${SERVED_MODEL_NAME}" \
      --page-size 128 \
      --host 0.0.0.0 \
      --port 30000 \
      --nnodes ${P_NNODES} \
      --node-rank ${i} \
      --dist-init-addr ${P_DIST_INIT} \
      --tp-size ${P_TP_SIZE} \
      --attn-dp-size ${P_DP_SIZE} \
      --enable-dp-lm-head \
      --load-balance-method round_robin \
      --disaggregation-mode prefill \
      --disaggregation-transfer-backend mooncake \
      --disaggregation-bootstrap-port 8998 \
      --trust-remote-code \
      --attention-backend dsv4 \
      --tokenizer-worker-num 16 \
      --device npu \
      --watchdog-timeout 9000 \
      --max-running-requests 16 \
      --mem-fraction-static 0.85 \
      --kv-cache-dtype auto \
      --max-prefill-tokens 131072 \
      --chunked-prefill-size 8192 \
      --moe-a2a-backend deepep \
      --deepep-mode auto \
      --disable-decode-cuda-graph \
      --disable-prefill-cuda-graph \
      --enable-metrics \
      --language-model-only \
      --enable-hierarchical-cache \
      --hicache-io-backend kernel_ascend \
      --hicache-ratio ${HICACHE_RATIO} \
      --hicache-write-policy write_through \
      --hicache-mem-layout layer_first \
      --hicache-storage-prefetch-policy wait_complete \
      --hicache-storage-backend mooncake \
      --hicache-storage-backend-extra-config "${L3_CONFIG}" \
      --enable-cache-report \
      --speculative-algorithm DSPARK \
      --speculative-draft-model-path "${MODEL_PATH}" \
      --speculative-dspark-block-size 6 2>&1 | tee "${LOGS_DIR}/prefill.log"

    exit 1
  fi
done


# ===== Launch Decode nodes =====================================
for i in "${!D_IPS[@]}"; do
  if [[ "$LOCAL_HOST1" == "${D_IPS[$i]}" || "$LOCAL_HOST2" == "${D_IPS[$i]}" ]]; then
    export HCCL_SOCKET_IFNAME="${D_IFS[$i]}"
    export DEEPEP_HCCL_BUFFSIZE=1500
    export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128
    ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
    MOONCAKE_PACKAGE_DIR="$(python3 -c 'import pathlib,mooncake; print(pathlib.Path(mooncake.__file__).parent)' | tail -1)"
    MEMFABRIC_PACKAGE_DIR="$(python3 -c 'import pathlib,memfabric_hybrid; print(pathlib.Path(memfabric_hybrid.__file__).parent)' | tail -1)"
    export LD_LIBRARY_PATH="$MEMFABRIC_PACKAGE_DIR/lib:$MOONCAKE_PACKAGE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export MF_PROTOCOL=device_urma
    export MC_USE_TENT=1
    # 生成 TENT 配置 (PD 传输)
    export MC_TENT_CONF="/tmp/memfabric_tent_d.json"
    write_tent_conf "${MC_TENT_CONF}" "${D_IPS[$i]}"
    export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true

    #export SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=1000
    #export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
    #export DEEPEP_NORMAL_LONG_SEQ_ROUND=16
    #export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
    #export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=150

    # [MTP]
    #export SGLANG_ENABLE_SPEC_V2=1
    #export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
    #export SGLANG_SIMULATE_ACC_LEN=2.5
    #export SGLANG_SIMULATE_ACC_METHOD="multinomial"
    #export SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=1
     #--deepep-mode auto \
    #export SGLANG_NPU_USE_MULTI_STREAM=1
    #export LD_LIBRARY_PATH="/mnt/share/w00889861/fuseep_decode/lib:$LD_LIBRARY_PATH"

    echo "========================================"
    echo "Launching DSV4.1 Decode node ${i}"
    echo "node-rank       : ${i}"
    echo "local IPs       : ${LOCAL_HOST1} ${LOCAL_HOST2}"
    echo "dist-init-addr  : ${D_DIST_INIT}"
    echo "nnodes          : ${D_NNODES}"
    echo "tp-size         : ${D_TP_SIZE}"
    echo "dp-size         : ${D_DP_SIZE}"
    echo "HCCL interface  : ${HCCL_SOCKET_IFNAME}"
    echo "GLOO interface  : ${GLOO_SOCKET_IFNAME}"
    echo "========================================"

    python3 -m sglang.launch_server \
      --model-path ${MODEL_PATH} \
      --served-model-name "${SERVED_MODEL_NAME}" \
      --host 0.0.0.0 \
      --port 30000 \
      --nnodes ${D_NNODES} \
      --node-rank ${i} \
      --dist-init-addr ${D_DIST_INIT} \
      --tp-size ${D_TP_SIZE} \
      --swa-prefix-tails 8 \
      --attn-dp-size ${D_DP_SIZE} \
      --enable-dp-lm-head \
      --load-balance-method round_robin \
      --disaggregation-mode decode \
      --disaggregation-transfer-backend mooncake \
      --trust-remote-code \
      --attention-backend dsv4 \
      --device npu \
      --watchdog-timeout 9000 \
      --max-running-requests 32 \
      --mem-fraction-static 0.85 \
      --moe-a2a-backend deepep \
      --deepep-mode low_latency \
      --cuda-graph-bs-decode 1 2 4 \
      --tokenizer-worker-num 8 \
      --enable-metrics \
      --language-model-only \
      --speculative-algorithm DSPARK \
      --speculative-draft-model-path "${MODEL_PATH}" \
      --speculative-dspark-block-size 6 2>&1 | tee "${LOGS_DIR}/decode.log"

    exit 1
  fi
done

echo "ERROR: local IPs [${LOCAL_HOST1} ${LOCAL_HOST2}] not found in P_IPS=[${P_IPS[*]}] or D_IPS=[${D_IPS[*]}]"
exit 1


