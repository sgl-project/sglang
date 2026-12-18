#!/bin/bash
# GLM-5.3-Flash 部署的缓存命中率压测：sglang.benchmark.serving + generated-shared-prefix（GSP）
#
# 服务端由同目录的 glm53_flash_a5_1p1d_16p_dummy.sh / glm53_flash_a5_1p1d_16p_real.sh 拉起。
# 共享前缀场景下，同一个 system prompt 的重复请求会依次命中 L1 device / L2 host /
# L3 storage，脚本跑完打印 "Cache Hit Details" 汇总。
#
# 注意：要让 L2/L3 命中率不为 0，服务端设备 KV 池必须小于工作集的唯一前缀量。
# 本脚本按服务端池大小（DEVICE_TOKENS / HOST_TOKENS）自动推导两档工作集大小：
#   host：唯一前缀 ≈ device + 0.75*(host-device)，超过设备池但能留在 host 池 -> 看 L2
#   l3  ：唯一前缀 ≈ 1.3*(device+host)，超过 device+host -> 溢出到 storage，看 L3
#         （仅在服务端启用了 --hicache-storage-backend 时有意义；无 L3 部署只看 host）
# 真实权重部署请用 --max-total-tokens 限制设备池，并把 DEVICE_TOKENS 设成同一个值。
# dummy 模型 KV 很小：池压得太小会让 host pool 只剩几十 MB，memfabric 注册 host buffer
# 可能失败（HalHostRegister ret=13），所以 dummy 做 L2/L3 测试时建议把 --max-total-tokens
# 设成让 host pool 达到数 GB 的值，再用 DEVICE_TOKENS/HOST_TOKENS 同步压测档位。
#
# 用法：
#   MODEL=/path/to/tokenizer_dir bash glm53_flash_a5_bench_cache_hit.sh host   # 默认
#   MODEL=/path/to/tokenizer_dir bash glm53_flash_a5_bench_cache_hit.sh l3
#   MODEL=/path/to/tokenizer_dir bash glm53_flash_a5_bench_cache_hit.sh all    # 先 host 再 l3
#   请求地址默认 127.0.0.1:8001（router 入口），双机部署时用 P 节点 IP：
#   HOST=141.61.45.105 MODEL=/path/to/tokenizer_dir bash glm53_flash_a5_bench_cache_hit.sh all
#
# 常用环境变量：
#   MODEL              客户端 tokenizer（本地目录或 HF repo id）；默认取 TOKENIZER_PATH、
#                      再取 MODEL_PATH、最后取 /mnt/weight/GLM-5.3-Flash-w8a8-mxfp8。
#                      只需要 tokenizer 文件，不需要模型权重。
#   SERVED_MODEL_NAME  请求里携带的 model 名，必须与服务端 --served-model-name /
#                      router --model-id 一致，默认 GLM-5.3-Flash
#   HOST / PORT        请求地址，默认 127.0.0.1:8001（router 入口）
#   DEVICE_TOKENS      服务端设备 KV 池 token 数（即 --max-total-tokens）；
#                      默认取 MAX_TOTAL_TOKENS，再取 65536
#   HOST_TOKENS        服务端 L2 host 池 token 数，默认 ceil(DEVICE_TOKENS * HICACHE_RATIO)
#   HICACHE_RATIO      服务端 --hicache-ratio，用于推导 HOST_TOKENS，默认 1.2
#   TOKENIZE_PROMPT    1=客户端发 input_ids（服务端 --skip-tokenizer-init 时必须为 1，默认）
#                      0=发文本（服务端已启用 tokenizer 时可用）
#   NUM_GROUPS / PROMPTS_PER_GROUP / SYSTEM_PROMPT_LEN / QUESTION_LEN / OUTPUT_LEN /
#   NUM_PROMPTS / MAX_CONCURRENCY / SEED / WARMUP   覆盖档位默认值
#   PYTHON             默认 python3

set -o pipefail

HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8001}
MODEL=${MODEL:-${TOKENIZER_PATH:-${MODEL_PATH:-/mnt/weight/GLM-5.3-Flash-w8a8-mxfp8}}}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-GLM-5.3-Flash}
TOKENIZE_PROMPT=${TOKENIZE_PROMPT:-1}
PYTHON=${PYTHON:-python3}

# 服务端池大小（token 数）：用于自动推导两档工作集，需与服务端实际配置一致。
# 默认优先沿用 MAX_TOTAL_TOKENS（与服务端同名变量），再用 65536。
DEVICE_TOKENS=${DEVICE_TOKENS:-${MAX_TOTAL_TOKENS:-65536}}
HICACHE_RATIO=${HICACHE_RATIO:-1.2}
HOST_TOKENS=${HOST_TOKENS:-$($PYTHON -c "import math; print(math.ceil(${DEVICE_TOKENS} * ${HICACHE_RATIO}))")}

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LOGS_DIR="${ROOT}/logs"
mkdir -p "${LOGS_DIR}"

TIER=${1:-host}

# ---------------------------------------------------------------------------
# 参数检查
# ---------------------------------------------------------------------------
if [ -z "$MODEL" ]; then
    echo "Error: 需要指定 MODEL（或 TOKENIZER_PATH / MODEL_PATH）为包含 tokenizer 文件的目录。"
    echo "  例：MODEL=/mnt/weight/GLM-5.3-Flash-w8a8-mxfp8 bash $(basename "$0") host"
    exit 1
fi
if [ -e "$MODEL" ]; then
    if [ ! -d "$MODEL" ]; then
        echo "Error: MODEL 不是目录: $MODEL"
        exit 1
    fi
    found=0
    for f in tokenizer.json tokenizer.model tiktoken.model vocab.json; do
        if [ -f "$MODEL/$f" ]; then found=1; break; fi
    done
    if [ "$found" = "0" ]; then
        echo "WARN: $MODEL 下没找到 tokenizer 文件（tokenizer.json/tokenizer.model/...），造数据集可能失败。"
    fi
    if [ -f "$MODEL/config.json" ]; then
        model_type=$($PYTHON - "$MODEL/config.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    cfg = json.load(f)
# Glm5Next 是 VLM 嵌套结构，顶层 model_type=glm5_next
print(cfg.get("model_type", ""))
PY
        )
        if [ "$model_type" != "glm5_next" ]; then
            echo "WARN: $MODEL/config.json 的 model_type=$model_type，不是 glm5_next，确认是否用了别的模型目录。"
        fi
    fi
else
    echo "INFO: MODEL=$MODEL 不是本地目录，按 HF repo id 解析 tokenizer（需要联网）。"
fi

check_server() {
    if ! (exec 3<>"/dev/tcp/${HOST}/${PORT}") 2>/dev/null; then
        echo "Error: http://${HOST}:${PORT} 不可达，请先在 P 节点启动 prefill + router。"
        exit 1
    fi
}

# ---------------------------------------------------------------------------
# 档位与压测
# ---------------------------------------------------------------------------
run_one_tier() {
    local tier=$1

    local D_PPG D_SYS D_Q D_OUT D_CONC D_SEED D_TARGET
    case "$tier" in
        host)
            # 唯一前缀 ≈ device + 0.75*(host-device)：超过设备池、能留在 host 池 -> L2
            D_TARGET=$(( DEVICE_TOKENS + (HOST_TOKENS - DEVICE_TOKENS) * 3 / 4 ))
            D_PPG=8; D_SYS=32112; D_Q=655; D_OUT=32
            D_CONC=3; D_SEED=7
            ;;
        l3)
            # 唯一前缀 ≈ 1.3*(device+host)：超过 device+host -> 溢出 storage
            D_TARGET=$(( (DEVICE_TOKENS + HOST_TOKENS) * 13 / 10 ))
            D_PPG=3; D_SYS=16056; D_Q=327; D_OUT=32
            D_CONC=4; D_SEED=11
            ;;
        *)
            echo "Error: 未知档位 '$tier'，可选 host | l3 | all"
            exit 1
            ;;
    esac

    local ppg=${PROMPTS_PER_GROUP:-$D_PPG}
    local sys_len=${SYSTEM_PROMPT_LEN:-$D_SYS}
    local q_len=${QUESTION_LEN:-$D_Q}
    local out_len=${OUTPUT_LEN:-$D_OUT}
    # 按池大小推导组数；每个组 gsp_prompts_per_group 条请求共享同一 system prompt
    local default_groups=$(( (D_TARGET + sys_len - 1) / sys_len ))
    local num_groups=${NUM_GROUPS:-$default_groups}
    local num_prompts=${NUM_PROMPTS:-$((num_groups * ppg))}
    local concurrency=${MAX_CONCURRENCY:-$D_CONC}
    local seed=${SEED:-$D_SEED}
    local warmup=${WARMUP:-2}

    local tokenize_args=()
    if [ "$TOKENIZE_PROMPT" = "1" ]; then
        tokenize_args=(--tokenize-prompt)
    fi

    local log="${LOGS_DIR}/bench_glm53_flash_cache_${tier}_$(date +%Y-%m-%d_%H-%M-%S).log"
    echo
    echo "===== bench ${tier} ====="
    echo "  server  : http://${HOST}:${PORT}"
    echo "  pool    : device=${DEVICE_TOKENS} host=${HOST_TOKENS} target_prefix≈${D_TARGET}"
    echo "  model   : ${SERVED_MODEL_NAME} (tokenizer=${MODEL}, tokenize_prompt=${TOKENIZE_PROMPT})"
    echo "  data    : groups=${num_groups} ppg=${ppg} sys=${sys_len} q=${q_len} out=${out_len}"
    echo "  load    : num_prompts=${num_prompts} concurrency=${concurrency} seed=${seed} warmup=${warmup}"
    echo "  log     : ${log}"
    if [ "$tier" = "l3" ]; then
        echo "  提示    : storage 命中率需要服务端开启 --hicache-storage-backend，否则只会看到 L1/L2。"
    fi

    $PYTHON -m sglang.benchmark.serving \
        --host "$HOST" \
        --port "$PORT" \
        --model "$MODEL" \
        --served-model-name "$SERVED_MODEL_NAME" \
        --backend sglang \
        --dataset-name generated-shared-prefix \
        --gsp-num-groups "$num_groups" \
        --gsp-prompts-per-group "$ppg" \
        --gsp-system-prompt-len "$sys_len" \
        --gsp-question-len "$q_len" \
        --gsp-output-len "$out_len" \
        --num-prompts "$num_prompts" \
        --max-concurrency "$concurrency" \
        --seed "$seed" \
        --warmup-requests "$warmup" \
        --cache-report \
        "${tokenize_args[@]}" \
        2>&1 | tee "$log"
    local rc=${PIPESTATUS[0]}

    echo
    echo "===== ${tier} cache hit summary ====="
    awk '/Cache Hit Details/{flag=1} flag' "$log" | head -n 14

    return "$rc"
}

check_server
case "$TIER" in
    host | l3)
        run_one_tier "$TIER"
        ;;
    all)
        run_one_tier host
        rc_host=$?
        run_one_tier l3
        rc_l3=$?
        if [ "$rc_host" -ne 0 ] || [ "$rc_l3" -ne 0 ]; then
            exit 1
        fi
        ;;
    *)
        echo "Error: 未知档位 '$TIER'，可选 host | l3 | all"
        exit 1
        ;;
esac
