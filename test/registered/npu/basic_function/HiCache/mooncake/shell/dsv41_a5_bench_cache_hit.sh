#!/bin/bash
# DeepSeek-V4.1 缓存命中率压测：sglang.benchmark.serving + generated-shared-prefix（GSP）
#
# 参考 kimi_k3_a5_bench_cache_hit.sh 改写，面向 dsv41_a5*.sh 拉起的单机/PD dummy 部署
# （服务端可 --load-format dummy，只跑随机权重）。共享前缀场景下，同一个 system prompt
# 的重复请求会依次命中 L1 device / L2 host / L3 storage，脚本跑完打印 “Cache Hit Details”。
#
# 两档工作集（与 DeepSeek-V4.1 的 128k 上下文对齐）：
#   host：3 组 × 32k 前缀 ≈ 96k，超过 device 池但能留在 host 池 -> 看 L2
#   l3  ：12 组 × 16k 前缀 ≈ 192k，超过 device+host -> 溢出到 storage，看 L3
#         （仅在服务端启用了 --hicache-storage-backend 时有意义；no-L3 部署只看 host）
#
# 用法：
#   MODEL=/path/to/DeepSeek-V4.1-Flash-1017 bash dsv41_a5_bench_cache_hit.sh host   # 默认
#   MODEL=/path/to/DeepSeek-V4.1-Flash-1017 bash dsv41_a5_bench_cache_hit.sh l3
#   MODEL=/path/to/DeepSeek-V4.1-Flash-1017 bash dsv41_a5_bench_cache_hit.sh all    # 先 host 再 l3
#
# 常用环境变量：
#   MODEL              客户端 tokenizer（本地目录或 HF repo id）；默认取 TOKENIZER_PATH、
#                      再取 MODEL_PATH、最后取 /mnt/share/weight/DeepSeek-V4.1-Flash-1017。
#                      只需要 tokenizer 文件，不需要模型权重。
#   SERVED_MODEL_NAME  服务端 --served-model-name，默认 dsv4（与 dsv41_a5*.sh 保持一致）
#   HOST / PORT        请求地址，默认 127.0.0.1:8000（router）
#   TOKENIZE_PROMPT    1=客户端发 input_ids（服务端 --skip-tokenizer-init 时必须为 1，默认）
#                      0=发文本（服务端已启用 tokenizer 时可用）
#   NUM_GROUPS / PROMPTS_PER_GROUP / SYSTEM_PROMPT_LEN / QUESTION_LEN / OUTPUT_LEN /
#   NUM_PROMPTS / MAX_CONCURRENCY / SEED / WARMUP   覆盖档位默认值
#   PYTHON             默认 python3

set -o pipefail

HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}
MODEL=${MODEL:-${TOKENIZER_PATH:-${MODEL_PATH:-/mnt/share/weight/DeepSeek-V4.1-Flash-1017}}}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-dsv4}
TOKENIZE_PROMPT=${TOKENIZE_PROMPT:-1}
PYTHON=${PYTHON:-python3}

TIER=${1:-host}
mkdir -p logs

# ---------------------------------------------------------------------------
# 参数检查
# ---------------------------------------------------------------------------
if [ -z "$MODEL" ]; then
    echo "Error: 需要指定 MODEL（或 TOKENIZER_PATH / MODEL_PATH）为包含 tokenizer 文件的目录。"
    echo "  例：MODEL=/mnt/share/weight/DeepSeek-V4.1-Flash-1017 bash $(basename "$0") host"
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
    print(json.load(f).get("model_type", ""))
PY
        )
        if [ "$model_type" != "deepseek_v41" ]; then
            echo "WARN: $MODEL/config.json 的 model_type=$model_type，不是 deepseek_v41，确认是否用了别的模型目录。"
        fi
    fi
else
    echo "INFO: MODEL=$MODEL 不是本地目录，按 HF repo id 解析 tokenizer（需要联网）。"
fi

check_server() {
    if ! (exec 3<>"/dev/tcp/${HOST}/${PORT}") 2>/dev/null; then
        echo "Error: http://${HOST}:${PORT} 不可达，请先启动 prefill/decode/router。"
        exit 1
    fi
}

# ---------------------------------------------------------------------------
# 档位与压测
# ---------------------------------------------------------------------------
run_one_tier() {
    local tier=$1

    local D_GROUPS D_PPG D_SYS D_Q D_OUT D_NUM D_CONC D_SEED
    case "$tier" in
        host)
            # ~32k 前缀 × 3 组：device 池放不下、host 池放得下
            D_GROUPS=3; D_PPG=8; D_SYS=32112; D_Q=655; D_OUT=32
            D_NUM=24; D_CONC=3; D_SEED=7
            ;;
        l3)
            # ~16k 前缀 × 12 组：超过 device+host，强制走 storage
            D_GROUPS=12; D_PPG=3; D_SYS=16056; D_Q=327; D_OUT=32
            D_NUM=36; D_CONC=4; D_SEED=11
            ;;
        *)
            echo "Error: 未知档位 '$tier'，可选 host | l3 | all"
            exit 1
            ;;
    esac

    local num_groups=${NUM_GROUPS:-$D_GROUPS}
    local ppg=${PROMPTS_PER_GROUP:-$D_PPG}
    local sys_len=${SYSTEM_PROMPT_LEN:-$D_SYS}
    local q_len=${QUESTION_LEN:-$D_Q}
    local out_len=${OUTPUT_LEN:-$D_OUT}
    local num_prompts=${NUM_PROMPTS:-$D_NUM}
    local concurrency=${MAX_CONCURRENCY:-$D_CONC}
    local seed=${SEED:-$D_SEED}
    local warmup=${WARMUP:-2}

    local tokenize_args=()
    if [ "$TOKENIZE_PROMPT" = "1" ]; then
        tokenize_args=(--tokenize-prompt)
    fi

    local log="logs/bench_dsv41_cache_${tier}_$(date +%Y-%m-%d_%H-%M-%S).log"
    echo
    echo "===== bench ${tier} ====="
    echo "  server : http://${HOST}:${PORT}"
    echo "  model  : ${MODEL} (served_name=${SERVED_MODEL_NAME}, tokenize_prompt=${TOKENIZE_PROMPT})"
    echo "  data   : groups=${num_groups} ppg=${ppg} sys=${sys_len} q=${q_len} out=${out_len}"
    echo "  load   : num_prompts=${num_prompts} concurrency=${concurrency} seed=${seed} warmup=${warmup}"
    echo "  log    : ${log}"
    if [ "$tier" = "l3" ]; then
        echo "  提示   : storage 命中率需要服务端开启 --hicache-storage-backend，否则只会看到 L1/L2。"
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
        [ "$rc_host" -ne 0 ] || [ "$rc_l3" -ne 0 ]
        ;;
    *)
        echo "Error: 未知档位 '$TIER'，可选 host | l3 | all"
        exit 1
        ;;
esac
