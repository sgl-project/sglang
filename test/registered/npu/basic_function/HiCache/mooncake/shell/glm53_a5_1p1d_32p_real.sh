#!/bin/bash
# GLM-5.3-W8A8C8-mxfp8 A5 2p2d launcher (prefill 走 PCP; 环境变量用 A5 原版)
#   prefill (2p): 141.61.94.99 / 141.61.94.103   tp4 x cp4 x pp4 (interleave PCP)
#   decode  (2d): 141.61.94.107 / 141.61.94.111   tp16 x dp4 (dp-attention)
#
# 节点 IP / HCCL 网卡可用环境变量覆盖（多节点空格分隔，与默认值一一对应）：
#   P_IPS / P_IFS / D_IPS / D_IFS / GLOO_SOCKET_IFNAME
#
# PD KV 传输与 L3 HiCache 后端均使用 Mooncake：
#   - PD KV 传输：--disaggregation-transfer-backend mooncake（TENT / MemFabric device_urma）
#   - L3 HiCache 只在 prefill 池开启：L2 host 池（--hicache-ratio）+ L3 Mooncake store
#     （--hicache-storage-backend mooncake）；decode 池只做 PD 交接，不挂 L3
#   - prefill 首节点自动后台拉起 mooncake_master 作为 store master，其余节点等待端口就绪，
#     脚本退出时回收（日志 ${ROOT}/logs/<时间戳>/mooncake_master.log）
#   - TENT / MemFabric 配置按本机 IP 生成到 /tmp（prefill: /tmp/memfabric_tent_p.json,
#     decode: /tmp/memfabric_tent_d.json）
#   - prefill 首节点还会后台拉起 sgl-router（默认 6611）作为 PD 请求入口，注册全部
#     prefill / decode worker，脚本退出时一起回收（日志 ${ROOT}/logs/<时间戳>/router.log）
#     请求入口：http://<P_MASTER>:6611

# ===== Cleanup =====
unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING
pkill -9 python 2>/dev/null || true
pkill -9 sglang 2>/dev/null || true
pkill -9 VLLM   2>/dev/null || true
pkill -9 sgl-router 2>/dev/null || true
pkill -9 mooncake_master 2>/dev/null || true

source /usr/local/memfabric_hybrid/set_env.sh

# ===== Environment (A5 原版) =====
# 32 个 prefill rank 的 L3 store 建链会阻塞 scheduler 数分钟，HCCL 超时需放大
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_EXEC_TIMEOUT=1800
export HCCL_OP_EXPANSION_MODE=AIV
export ACL_DEVICE_SYNC_TIMEOUT=60
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export MF_HYBM_USE_VMM_SEGMENT=1
export STREAMS_PER_DEVICE=32
export ASCEND_USE_FIA=1
export SGLANG_NPU_USE_MLAPO=1
export TRANSFORMERS_VERBOSITY=error
export HCCL_HOST_SOCKET_PORT_RANGE=auto
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-data0.173}"
unset HCCL_IF_IP 2>/dev/null || true
unset HCCL_SOCKET_FAMILY 2>/dev/null || true
unset RANK_TABLE_FILE 2>/dev/null || true

# PCP 必需(非 A3 调参, 缺了 P->D 的 KV 传输会失败): P 有 CP、D 无 CP
export SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1

# ===== PD KV 传输：mooncake + TENT（MemFabric device_urma，A5）=====
# mooncake PD 传输走 TENT，不设置旧的 ascend memfabric store URL
unset ASCEND_MF_STORE_URL
export ASCEND_MF_TRANSFER_PROTOCOL="device_urma"
export ASCEND_MF_LOG_LEVEL=2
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
# 整个 store 池的段大小（按 tp*pp 均分给各 rank），只支持字节数或 gb 后缀
L3_SEGMENT_SIZE=${L3_SEGMENT_SIZE:-16gb}
# PD 请求入口 (sgl-router, 只在 prefill 首节点启动；server 占用 8000, router 用 6611)
ROUTER_PORT=${ROUTER_PORT:-6611}

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# 每次运行写独立子目录 logs/<时间戳>/，避免覆盖历史日志
LOGS_DIR="${ROOT}/logs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "${LOGS_DIR}"

# ===== Model Config =====
MODEL_PATH=/mnt/share/weight/GLM-5.3-W8A8C8-mxfp8
SERVED_MODEL_NAME=glm53

# ===== Cluster Config =====
# 节点 IP 与 HCCL 网卡支持外部环境变量覆盖, 多节点用空格分隔, IP 与网卡一一对应:
#   P_IPS="141.61.94.99 141.61.94.103" P_IFS="enp35s0f2 enp35s0f2" \
#   D_IPS="141.61.94.107 141.61.94.111" D_IFS="enp35s0f2 enp35s0f2" \
#     bash glm53_a5_1p1d_32p_real.sh
# Prefill 节点
read -r -a P_IPS <<< "${P_IPS:-141.61.94.99 141.61.94.103}"
read -r -a P_IFS <<< "${P_IFS:-enp35s0f2 enp35s0f2}"

# Decode 节点
read -r -a D_IPS <<< "${D_IPS:-141.61.94.107 141.61.94.111}"
read -r -a D_IFS <<< "${D_IFS:-enp35s0f2 enp35s0f2}"

if [[ ${#P_IPS[@]} -ne ${#P_IFS[@]} || ${#D_IPS[@]} -ne ${#D_IFS[@]} ]]; then
  echo "ERROR: P_IPS/P_IFS 或 D_IPS/D_IFS 数量不一致"
  echo "  P_IPS=[${P_IPS[*]}] P_IFS=[${P_IFS[*]}]"
  echo "  D_IPS=[${D_IPS[*]}] D_IFS=[${D_IFS[*]}]"
  exit 1
fi

# 并行度按 2p2d 固定；若改节点数需同步调整下面的 TP/CP/PP/DP
P_NNODES=${#P_IPS[@]}
D_NNODES=${#D_IPS[@]}

# P: tp4 x cp4 x pp4 = 64 ranks / 16 NPU(PCP 模式)
P_TP_SIZE=4
P_CP_SIZE=4
P_PP_SIZE=4
# D: tp16 x dp4(dp-attention, 无 dcp)
D_TP_SIZE=16
D_DP_SIZE=16

P_MASTER="${P_IPS[0]}"
D_MASTER="${D_IPS[0]}"
P_DIST_INIT="${P_MASTER}:5567"
D_DIST_INIT="${D_MASTER}:5569"

LOCAL_HOST1=$(hostname -I | awk '{print $1}')
LOCAL_HOST2=$(hostname -I | awk '{print $2}')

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

# ===== Prefill (2p) =====
for i in "${!P_IPS[@]}"; do
  if [[ "$LOCAL_HOST1" == "${P_IPS[$i]}" || "$LOCAL_HOST2" == "${P_IPS[$i]}" ]]; then
    export HCCL_SOCKET_IFNAME="${P_IFS[$i]}"
    export DEEPEP_HCCL_BUFFSIZE=2500          # A5 原值
    export SGLANG_PP_OUTPUT_VIA_CPU=1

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
        ROUTER_WORKER_URLS+=("http://${ip}:8000")
      done
      for ip in "${D_IPS[@]}"; do
        ROUTER_WORKER_URLS+=("http://${ip}:8000")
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

    L3_CONFIG="{\"master_server_address\":\"${P_MASTER}:${MOONCAKE_MASTER_PORT}\",\"metadata_server\":\"P2PHANDSHAKE\",\"protocol\":\"ascend\",\"global_segment_size\":\"${L3_SEGMENT_SIZE}\",\"local_hostname\":\"${P_IPS[$i]}\",\"extra_backend_tag\":\"glm53-a5-2p2d-pcp\"}"

    echo "========================================"
    echo "Launching GLM5.3 Prefill node ${i}  (PCP tp4xcp4xpp4 interleave)"
    echo "node-rank=${i} dist-init=${P_DIST_INIT} tp=${P_TP_SIZE} cp=${P_CP_SIZE} pp=${P_PP_SIZE}"
    echo "L3 store=${P_MASTER}:${MOONCAKE_MASTER_PORT} segment=${L3_SEGMENT_SIZE}"
    echo "========================================"

    python3 -m sglang.launch_server \
      --model-path ${MODEL_PATH} \
      --served-model-name "${SERVED_MODEL_NAME}" \
      --reasoning-parser glm45 \
      --tool-call-parser glm47 \
      --host ${P_IPS[$i]} \
      --port 8000 \
      --nnodes ${P_NNODES} \
      --node-rank ${i} \
      --dist-init-addr ${P_DIST_INIT} \
      --tp-size ${P_TP_SIZE} \
      --attn-cp-size ${P_CP_SIZE} \
      --enable-prefill-cp \
      --cp-strategy interleave \
      --pp-size ${P_PP_SIZE} \
      --load-balance-method round_robin \
      --disaggregation-mode prefill \
      --disaggregation-transfer-backend mooncake \
      --disaggregation-bootstrap-port 8995 \
      --trust-remote-code \
      --attention-backend ascend \
      --device npu \
      --watchdog-timeout 9000 \
      --max-running-requests 64 \
      --mem-fraction-static 0.88 \
      --quantization modelslim \
      --max-prefill-tokens 180000 \
      --chunked-prefill-size 4096 \
      --disable-shared-experts-fusion \
      --moe-dense-tp 1 \
      --moe-a2a-backend deepep \
      --deepep-mode normal \
      --disable-cuda-graph \
      --dtype bfloat16 \
      --speculative-algorithm NEXTN \
      --speculative-num-steps 1 \
      --speculative-eagle-topk 1 \
      --speculative-num-draft-tokens 2 \
      --enable-hierarchical-cache \
      --hicache-io-backend kernel_ascend \
      --hicache-ratio 1.2 \
      --hicache-mem-layout layer_first \
      --hicache-write-policy write_through \
      --hicache-storage-prefetch-policy wait_complete \
      --hicache-storage-backend mooncake \
      --hicache-storage-backend-extra-config "${L3_CONFIG}" \
      --enable-cache-report \
      --enable-metrics
    exit 1
  fi
done

# ===== Decode (2d) =====
for i in "${!D_IPS[@]}"; do
  if [[ "$LOCAL_HOST1" == "${D_IPS[$i]}" || "$LOCAL_HOST2" == "${D_IPS[$i]}" ]]; then
    export HCCL_SOCKET_IFNAME="${D_IFS[$i]}"
    export DEEPEP_HCCL_BUFFSIZE=400          # A5 原值
    export SGLANG_ENABLE_SPEC_V2=1
    export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
    export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32
    # 生成 TENT 配置 (PD 传输)
    write_tent_conf "/tmp/memfabric_tent_d.json" "${D_IPS[$i]}"
    echo "========================================"
    echo "Launching GLM5.3 Decode node ${i}"
    echo "node-rank=${i} dist-init=${D_DIST_INIT} tp=${D_TP_SIZE} dp=${D_DP_SIZE}"
    echo "========================================"

    python3 -m sglang.launch_server \
      --model-path ${MODEL_PATH} \
      --served-model-name "${SERVED_MODEL_NAME}" \
      --reasoning-parser glm45 \
      --tool-call-parser glm47 \
      --host ${D_IPS[$i]} \
      --port 8000 \
      --nnodes ${D_NNODES} \
      --node-rank ${i} \
      --dist-init-addr ${D_DIST_INIT} \
      --tp-size ${D_TP_SIZE} \
      --dp-size ${D_DP_SIZE} \
      --enable-dp-attention \
      --enable-dp-lm-head \
      --load-balance-method round_robin \
      --disaggregation-mode decode \
      --disaggregation-transfer-backend mooncake \
      --trust-remote-code \
      --attention-backend ascend \
      --device npu \
      --watchdog-timeout 9000 \
      --max-running-requests 128 \
      --mem-fraction-static 0.88 \
      --quantization modelslim \
      --moe-a2a-backend deepep \
      --deepep-mode low_latency \
      --cuda-graph-max-bs-decode 8 \
      --tokenizer-worker-num 16 \
      --speculative-algorithm NEXTN \
      --speculative-num-steps 3 \
      --speculative-eagle-topk 1 \
      --speculative-num-draft-tokens 4 \
      --dtype bfloat16 \
      --context-length 220000 \
      --disable-shared-experts-fusion \
      --enable-metrics
    exit 1
  fi
done

echo "ERROR: local IPs [${LOCAL_HOST1} ${LOCAL_HOST2}] not found in P_IPS=[${P_IPS[*]}] or D_IPS=[${D_IPS[*]}]"
exit 1

# ===== Router =====
# sgl-router 已由 prefill 首节点自动拉起（见上方 Prefill 分支），请求入口：
#   http://<P_MASTER>:${ROUTER_PORT}     # 默认 141.61.94.99:6611
# 进程日志：${LOGS_DIR}/router.log
