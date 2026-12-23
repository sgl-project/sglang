#!/usr/bin/env bash

# GLM-5.3-Flash A5 双机 1P1D PD 分离启动脚本（PD KV 传输 + L3 HiCache 均使用 Mooncake）
#
# 拓扑：
#   - P_IPS 中的机器起 prefill 池，D_IPS 中的机器起 decode 池，每台机器执行同一份脚本，
#     脚本通过 hostname -I 与本机 IP 匹配自动判断角色。
#   - PD KV 传输：--disaggregation-transfer-backend mooncake（TENT / MemFabric device_urma）。
#   - L3 HiCache 只在 prefill 池开启：L2 host 池（--hicache-ratio）+ L3 Mooncake store
#     （--hicache-storage-backend mooncake）。decode 池只做 PD 交接，不挂 L3。
#   - prefill 首节点（P_IPS[0]）会自动后台拉起 mooncake_master 作为 store master，
#     其余 prefill 节点等待该端口就绪后再启动，脚本退出时回收 master
#     （mooncake_master 日志见 ${ROOT}/logs/<时间戳>/mooncake_master.log）。
#   - prefill 首节点还会后台拉起 sgl-router（默认 8001）作为 PD 请求入口，
#     注册全部 prefill / decode worker，脚本退出时一起回收
#     （router 日志见 ${ROOT}/logs/<时间戳>/router.log，会等所有 P/D worker 就绪并报出角色后再启动）。
#   - 服务日志（tee 同时输出到终端）：${ROOT}/logs/<时间戳>/prefill.log、decode.log。
#
# 使用方法：
#   1. 节点 IP / 网卡默认值见 "Cluster Config" 段，可通过环境变量覆盖（多节点用空格分隔）：
#        P_IPS="141.61.45.105" P_IFS="enp34s0f1" D_IPS="141.61.45.113" D_IFS="enp34s0f1" \
#          bash glm53_flash_a5_1p1d_16p_real.sh
#   2. P 节点执行：bash glm53_flash_a5_1p1d_16p_real.sh     # 起 prefill + mooncake_master + sgl-router
#      D 节点执行：bash glm53_flash_a5_1p1d_16p_real.sh     # 起 decode
#   3. 请求入口：http://<P_MASTER>:8001
#      （router 会等所有 P/D worker 就绪并报出角色后再启动）
#   4. 缓存命中率：--enable-cache-report 已开启，可查看 /metrics 中的
#      cache hit（L2 host）与 storage hit（L3）计数（需 /metrics）。
#
# 可调环境变量：
#   P_IPS / P_IFS           prefill 各节点 IP / HCCL 网卡（空格分隔，一一对应），
#                           默认 "141.61.45.105" / "enp34s0f1"
#   D_IPS / D_IFS           decode 各节点 IP / HCCL 网卡（空格分隔，一一对应），
#                           默认 "141.61.45.113" / "enp34s0f1"
#   MODEL_PATH              模型路径，默认 /mnt/weight/GLM-5.3-Flash-w8a8-mxfp8
#   PREFILL_PORT            prefill 服务端口，默认 18815
#   DECODE_PORT             decode 服务端口，默认 18816
#   ROUTER_PORT             sgl-router 监听端口，默认 8001
#   PD_ROLE_TIMEOUT         等待所有 P/D worker 就绪并报出角色后再起 router，默认 1800 秒
#   MOONCAKE_MASTER_PORT    L3 store master 端口，默认 50051
#   MOONCAKE_METRICS_PORT   master metrics 端口，默认 9003
#   MOONCAKE_MASTER_TIMEOUT 等待 master 就绪的超时秒数，默认 600
#   MOONCAKE_KV_LEASE_TTL_MS  store 读 lease 有效期(ms)，默认 10000
#   L3_SEGMENT_SIZE         整个 store 池的段大小（按 tp*pp 均分给各 rank），默认 16gb
#                           （只支持字节数或 gb 后缀，不支持 mb）
#   HICACHE_RATIO           L2 host 池相对设备池的倍率，默认 1.2
#   MF_PROTOCOL / MF_STORE_PROTOCOL  MemFabric 传输协议，默认 device_urma

# ===== Cleanup =====
unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY all_proxy ALL_PROXY ASCEND_LAUNCH_BLOCKING

pkill -9 python  2>/dev/null || true
pkill -9 sglang  2>/dev/null || true
pkill -9 VLLM    2>/dev/null || true
pkill -9 sgl-router 2>/dev/null || true
pkill -9 mooncake_master 2>/dev/null || true

# =========================
# Basic Configuration
# =========================
export MODEL_PATH=${MODEL_PATH:-/mnt/weight/GLM-5.3-Flash-w8a8-mxfp8}
SERVED_MODEL_NAME=GLM-5.3-Flash

PREFILL_PORT=${PREFILL_PORT:-18815}
DECODE_PORT=${DECODE_PORT:-18816}
ROUTER_PORT=${ROUTER_PORT:-8001}
# sgl-router 只在启动时 introspect 一次 /server_info，必须等 P/D 都报出角色后再拉起
PD_ROLE_TIMEOUT=${PD_ROLE_TIMEOUT:-1800}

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
# L2 host 池相对设备池的倍率
HICACHE_RATIO=${HICACHE_RATIO:-1.2}

# =========================
# Ascend Environment
# =========================
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# =========================
# Mooncake / MemFabric (PD KV 传输 + L3 store)
# =========================
# mooncake PD / store 走 TENT，不设置旧的 ascend memfabric store URL
unset ASCEND_MF_STORE_URL

export SGLANG_MOONCAKE_TRANSFER_ENGINE=tent
export MF_PROTOCOL=${MF_PROTOCOL:-device_urma}
export MF_TRANSFER_TIMEOUT=10000
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true

export SGLANG_TENT_CONFIG_OVERRIDE='{"log_level":"info","metrics":{"enabled":false},"transports":{"rdma":{"enable":false},"tcp":{"enable":false},"nvlink":{"enable":false},"ascend_direct":{"enable":false},"memfabric":{"enable":true}}}'

MF_LIB_DIR=$(python3 -c 'from importlib.metadata import distribution; print(distribution("memfabric_hybrid").locate_file("memfabric_hybrid/lib"))')
MOONCAKE_PACKAGE_DIR=$(python3 -c 'import pathlib,mooncake; print(pathlib.Path(mooncake.__file__).parent)' | tail -1)
export LD_LIBRARY_PATH="$MF_LIB_DIR:$MOONCAKE_PACKAGE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# =========================
# SGLang Environment
# =========================
export SGLANG_NPU_PROFILING=0
export SGLANG_OPT_FUSE_MHC_POST_PRE=0

export SGLANG_ENABLE_JIT_DEEPGEMM=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False

export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False

export HCCL_BUFFSIZE=1024
export DEEPEP_HCCL_BUFFSIZE=1024

export TORCHDYNAMO_DISABLE=1
export TASK_QUEUE_ENABLE=0
export PYTHONUNBUFFERED=1

# =========================
# Cluster Config
# =========================
# 节点 IP 与 HCCL 网卡支持外部环境变量覆盖，多节点用空格分隔，IP 与网卡一一对应：
#   P_IPS="141.61.45.105 141.61.45.107" P_IFS="enp34s0f1 enp34s0f1" \
#   D_IPS="141.61.45.113 141.61.45.115" D_IFS="enp34s0f1 enp34s0f1" \
#     bash glm53_flash_a5_1p1d_16p_real.sh
read -r -a P_IPS <<< "${P_IPS:-141.61.45.105}"
read -r -a P_IFS <<< "${P_IFS:-enp34s0f1}"

read -r -a D_IPS <<< "${D_IPS:-141.61.45.113}"
read -r -a D_IFS <<< "${D_IFS:-enp34s0f1}"

if [[ ${#P_IPS[@]} -ne ${#P_IFS[@]} || ${#D_IPS[@]} -ne ${#D_IFS[@]} ]]; then
  echo "ERROR: P_IPS/P_IFS 或 D_IPS/D_IFS 数量不一致"
  echo "  P_IPS=[${P_IPS[*]}] P_IFS=[${P_IFS[*]}]"
  echo "  D_IPS=[${D_IPS[*]}] D_IFS=[${D_IFS[*]}]"
  exit 1
fi

P_MASTER="${P_IPS[0]}"
D_MASTER="${D_IPS[0]}"

# =========================
# Network Environment
# =========================
NO_PROXY_LIST="127.0.0.1,localhost"
for ip in "${P_IPS[@]}" "${D_IPS[@]}"; do
  NO_PROXY_LIST+=",$ip"
done
export no_proxy="${NO_PROXY_LIST},${no_proxy:-}"
export NO_PROXY="$no_proxy"

# 每次运行写独立子目录 logs/<时间戳>/，避免覆盖历史日志
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LOGS_DIR="${ROOT}/logs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "${LOGS_DIR}"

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

# 按本机 IP 生成 TENT / MemFabric 配置 (metadata_type=p2p 时每节点自建 RPC server)，
# 供 L3 store client 使用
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

# 等待所有 P/D worker 就绪并报出 PD 角色。
# sgl-router 在启动时只 introspect 一次 /server_info，静态 worker URL 不会重试：
# 若在 engine warmup 完成前拉起，prefill 会被注册成 Plain，decode 随后因
# "mixed PD/plain" 被拒，PD 交接被静默绕过。这里先要求 /health=200
#（warmup 完成前为 503）再读 /server_info 校验角色。
wait_for_pd_roles() {
  local role_args=()
  local ip
  for ip in "${P_IPS[@]}"; do
    role_args+=("${ip}" "prefill" "${PREFILL_PORT}")
  done
  for ip in "${D_IPS[@]}"; do
    role_args+=("${ip}" "decode" "${DECODE_PORT}")
  done
  python3 - "${PD_ROLE_TIMEOUT}" "${role_args[@]}" <<'PY'
import json
import sys
import time
import urllib.error
import urllib.request

timeout = float(sys.argv[1])
flat = sys.argv[2:]
workers = [(flat[i], flat[i + 1], int(flat[i + 2])) for i in range(0, len(flat), 3)]
pending = {ip: (role, port) for ip, role, port in workers}
last_seen = {}
start = time.time()
next_report = start + 30


def fetch(url, timeout=5):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, b""
    except Exception as e:  # noqa: BLE001 - report and keep polling
        return None, str(e).encode()


while time.time() - start < timeout:
    for ip in list(pending):
        role, port = pending[ip]
        status, _ = fetch(f"http://{ip}:{port}/health")
        if status != 200:
            last_seen[ip] = f"health={status}"
            continue
        status, body = fetch(f"http://{ip}:{port}/server_info")
        if status != 200:
            last_seen[ip] = f"server_info={status}"
            continue
        try:
            info = json.loads(body)
        except Exception as e:  # noqa: BLE001
            last_seen[ip] = f"server_info json error: {e}"
            continue
        mode = info.get("disaggregation_mode")
        boot = info.get("disaggregation_bootstrap_port")
        last_seen[ip] = (
            f"mode={mode!r} bootstrap={boot!r} "
            f"dp_ranks={len(info.get('internal_states') or [])}"
        )
        if mode != role:
            continue
        if mode == "prefill" and not boot:
            continue
        print(f"worker {ip}:{port} ready role={mode} bootstrap={boot}", flush=True)
        del pending[ip]

    if not pending:
        print("all PD workers report their roles", flush=True)
        sys.exit(0)

    now = time.time()
    if now >= next_report:
        print(f"waiting PD roles {now - start:.0f}s, pending={last_seen}", flush=True)
        next_report = now + 30
    time.sleep(5)

print(f"ERROR: PD worker roles not ready within {timeout:.0f}s: {last_seen}",
      file=sys.stderr, flush=True)
sys.exit(1)
PY
}

# 后台等待角色就绪后再 exec sgl-router：exec 让后台子 shell 直接变成 router 进程，
# 这样记录的 ROUTER_PID 就是 router 本身，退出时 trap 能正确回收。
start_router_when_ready() {
  echo "Waiting for PD worker roles before starting sgl-router (timeout ${PD_ROLE_TIMEOUT}s) ..."
  if ! wait_for_pd_roles; then
    echo "ERROR: PD worker roles not ready within ${PD_ROLE_TIMEOUT}s; sgl-router not started"
    return 1
  fi
  echo "Starting sgl-router on 0.0.0.0:${ROUTER_PORT}, workers: ${ROUTER_WORKER_URLS[*]}"
  exec sgl-router \
    --model-id "${SERVED_MODEL_NAME}" \
    --no-tokenizer \
    --worker-urls "${ROUTER_WORKER_URLS[@]}" \
    --host 0.0.0.0 \
    --port "${ROUTER_PORT}" \
    --policy round_robin \
    --request-timeout-secs 600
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

# ===== 按本机 IP 自动识别角色 =====
LOCAL_HOST1=$(hostname -I | awk '{print $1}')
LOCAL_HOST2=$(hostname -I | awk '{print $2}')

# =========================
# Prefill
# =========================
for i in "${!P_IPS[@]}"; do
  if [[ "$LOCAL_HOST1" == "${P_IPS[$i]}" || "$LOCAL_HOST2" == "${P_IPS[$i]}" ]]; then
    export HCCL_SOCKET_IFNAME="${P_IFS[$i]}"
    export SGLANG_HOST_IP="${P_IPS[$i]}"

    # ===== L3 HiCache store (Mooncake) =====
    # 生成 TENT 配置 (L3 store client 使用)，并按本机 IP 设置 store hostname
    write_tent_conf "/tmp/memfabric_tent_p.json" "${P_IPS[$i]}"
    export MC_USE_TENT=1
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

    L3_CONFIG="{\"master_server_address\":\"${P_MASTER}:${MOONCAKE_MASTER_PORT}\",\"metadata_server\":\"P2PHANDSHAKE\",\"protocol\":\"ascend\",\"global_segment_size\":\"${L3_SEGMENT_SIZE}\",\"local_hostname\":\"${P_IPS[$i]}\",\"extra_backend_tag\":\"pd-1p1d-glm5.3-flash-a5\"}"

    # ===== sgl-router (PD 请求入口) =====
    # 只在 prefill 首节点启动, 注册所有 prefill / decode worker;
    # 后台等 P/D 都通过 /health 且 /server_info 报出正确角色后再拉起 router，
    # 避免 prefill 被注册成 Plain、decode 因 mixed PD/plain 被拒（见 start_router_when_ready）
    if [[ "$i" -eq 0 ]]; then
      if ! command -v sgl-router >/dev/null 2>&1; then
        echo "ERROR: 未找到 sgl-router, 请先构建/安装 sgl-router 并加入 PATH"
        exit 1
      fi
      ROUTER_WORKER_URLS=()
      for ip in "${P_IPS[@]}"; do
        ROUTER_WORKER_URLS+=("http://${ip}:${PREFILL_PORT}")
      done
      for ip in "${D_IPS[@]}"; do
        ROUTER_WORKER_URLS+=("http://${ip}:${DECODE_PORT}")
      done
      start_router_when_ready > "${LOGS_DIR}/router.log" 2>&1 &
      ROUTER_PID=$!
    fi

    echo "========================================"
    echo "Launching GLM5.3-Flash Prefill node ${i}"
    echo "local IPs       : ${LOCAL_HOST1} ${LOCAL_HOST2}"
    echo "HCCL interface  : ${HCCL_SOCKET_IFNAME}"
    echo "host / port     : ${P_IPS[$i]}:${PREFILL_PORT}"
    echo "router          : http://${P_MASTER}:${ROUTER_PORT}"
    echo "L3 store        : ${P_MASTER}:${MOONCAKE_MASTER_PORT} segment=${L3_SEGMENT_SIZE} ratio=${HICACHE_RATIO}"
    echo "========================================"

    python3 -m sglang.launch_server \
      --model-path "$MODEL_PATH" \
      --served-model-name GLM-5.3-Flash \
      --quantization modelslim \
      --load-format auto \
      --trust-remote-code \
      --device npu \
      --attention-backend ascend \
      --tp-size 8 \
      --pp-size 1 \
      --attn-dp-size 1 \
      --ep-size 1 \
      --nnodes 1 \
      --disaggregation-mode prefill \
      --disaggregation-bootstrap-port 19001 \
      --disaggregation-transfer-backend mooncake \
      --context-length 133120 \
      --chunked-prefill-size 40960 \
      --max-prefill-tokens 40960 \
      --mem-fraction-static 0.86 \
      --page-size 64 \
      --max-running-requests 32 \
      --kv-cache-dtype fp8_e4m3 \
      --speculative-draft-model-path "$MODEL_PATH" \
      --speculative-draft-kv-cache-dtype bf16 \
      --speculative-algorithm NEXTN \
      --speculative-num-steps 4 \
      --speculative-eagle-topk 1 \
      --speculative-num-draft-tokens 5 \
      --watchdog-timeout 1200 \
      --cuda-graph-bs-decode 1 4 8 12 16 24 32 \
      --enable-metrics \
      --enable-cache-report \
      --enable-prefill-cp \
      --attn-cp-size 8 \
      --cp-strategy interleave \
      --mamba-track-interval 512 \
      --enable-hierarchical-cache \
      --hicache-io-backend kernel_ascend \
      --hicache-ratio ${HICACHE_RATIO} \
      --hicache-write-policy write_through \
      --hicache-mem-layout layer_first \
      --hicache-storage-prefetch-policy wait_complete \
      --hicache-storage-backend mooncake \
      --hicache-storage-backend-extra-config "${L3_CONFIG}" \
      --host "${P_IPS[$i]}" \
      --port "$PREFILL_PORT" 2>&1 | tee "${LOGS_DIR}/prefill.log"

    exit 1
  fi
done

# =========================
# Decode
# =========================
for i in "${!D_IPS[@]}"; do
  if [[ "$LOCAL_HOST1" == "${D_IPS[$i]}" || "$LOCAL_HOST2" == "${D_IPS[$i]}" ]]; then
    export HCCL_SOCKET_IFNAME="${D_IFS[$i]}"
    export SGLANG_HOST_IP="${D_IPS[$i]}"
    export SGLANG_DECODE_STATE_FREE_RADIX=1

    echo "========================================"
    echo "Launching GLM5.3-Flash Decode node ${i}"
    echo "local IPs       : ${LOCAL_HOST1} ${LOCAL_HOST2}"
    echo "HCCL interface  : ${HCCL_SOCKET_IFNAME}"
    echo "host / port     : ${D_IPS[$i]}:${DECODE_PORT}"
    echo "router          : http://${P_MASTER}:${ROUTER_PORT}"
    echo "========================================"

    python3 -m sglang.launch_server \
      --model-path "$MODEL_PATH" \
      --served-model-name GLM-5.3-Flash \
      --quantization modelslim \
      --load-format auto \
      --trust-remote-code \
      --device npu \
      --attention-backend ascend \
      --tp-size 8 \
      --pp-size 1 \
      --attn-dp-size 1 \
      --ep-size 1 \
      --nnodes 1 \
      --disaggregation-mode decode \
      --disaggregation-bootstrap-port 19001 \
      --disaggregation-transfer-backend mooncake \
      --context-length 133120 \
      --mem-fraction-static 0.86 \
      --page-size 64 \
      --max-running-requests 48 \
      --kv-cache-dtype fp8_e4m3 \
      --speculative-draft-model-path "$MODEL_PATH" \
      --speculative-draft-kv-cache-dtype bf16 \
      --speculative-algorithm NEXTN \
      --speculative-num-steps 4 \
      --speculative-eagle-topk 1 \
      --speculative-num-draft-tokens 5 \
      --watchdog-timeout 1200 \
      --cuda-graph-bs-decode 1 4 8 12 16 24 32 40 48 \
      --enable-metrics \
      --enable-cache-report \
      --disaggregation-decode-enable-radix-cache \
      --host "${D_IPS[$i]}" \
      --port "$DECODE_PORT" 2>&1 | tee "${LOGS_DIR}/decode.log"

    exit 1
  fi
done

echo "ERROR: local IPs [${LOCAL_HOST1} ${LOCAL_HOST2}] not found in P_IPS=[${P_IPS[*]}] or D_IPS=[${D_IPS[*]}]"
exit 1
