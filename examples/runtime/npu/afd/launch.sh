#!/usr/bin/env bash
# A3 reference launch with single-host defaults. Use one shell per role.
set -eu
source "$(dirname "$0")/env.sh"
if [[ ${AFD_FULL_GRAPH:-0} == 1 ]]; then
    export AFD_TRANSPORT=${AFD_TRANSPORT:-camp2p} AFD_DECODE_GRAPH=1 AFD_FFN_GRAPH=1
    export AFD_CHUNK_SIZE=${AFD_CHUNK_SIZE:-1024} AFD_CAM_TOKENS=${AFD_CAM_TOKENS:-512}
elif [[ ${AFD_TRANSPORT:-async} == camp2p ]]; then
    export AFD_FFN_GRAPH=${AFD_FFN_GRAPH:-0}
fi
: "${MODEL_PATH:?Set MODEL_PATH to a supported DeepSeek checkpoint}"
: "${ASCEND_RT_VISIBLE_DEVICES:?Select the unoccupied devices for this role}"
role=${1:?Use f-mixed, mixed, f-pd, prefill or decode}
shift
tp=${AFD_TP:-1}
dp=${AFD_DP:-1}
replicas=${AFD_REPLICAS:-1}
ffn=${AFD_FFN:-8}
a=$((tp * replicas))
offset=0
args=()
model_args=(--quantization modelslim --kv-cache-dtype bfloat16 --attention-backend dsv4)
if [[ ${AFD_V41:-0} == 1 ]]; then
    export AFD_EXPERT_QUANT=${AFD_EXPERT_QUANT:-w4a8}
    model_args=(--quantization modelslim --kv-cache-dtype auto --attention-backend dsv4
                --language-model-only --json-model-override-args '{"architectures":["DeepseekV4ForCausalLM"]}')
elif [[ ${AFD_EXPERT_QUANT:-w8a8} == bf16 ]]; then
    export AFD_TRANSPORT=${AFD_TRANSPORT:-camp2p} AFD_EXECUTOR=${AFD_EXECUTOR:-grouped}
    export AFD_FFN_GRAPH=${AFD_FFN_GRAPH:-0}
    model_args=(--dtype bfloat16 --attention-backend ascend)
fi
case "$role" in
    mixed|f-mixed) port=32616 ;;
    f-pd|prefill|decode)
        if (( replicas != 1 )); then
            echo "Use AFD_REPLICAS only in mixed mode" >&2
            exit 2
        fi
        ptp=${AFD_PREFILL_TP:-1}
        dtp=${AFD_DECODE_TP:-1}
        a=$((ptp + dtp))
        if [[ $role == decode ]]; then
            offset=$ptp
            tp=$dtp
            dp=${AFD_DECODE_DP:-1}
            port=32622
        else
            tp=$ptp
            dp=${AFD_PREFILL_DP:-1}
            port=32621
        fi
        args+=(--skip-server-warmup --disaggregation-mode "$role"
               --disaggregation-transfer-backend ascend --disaggregation-bootstrap-port 32625)
        ;;
    *) echo "Unknown AFD role $role" >&2; exit 2 ;;
esac
draft=0
if [[ ${AFD_DSPARK:-0} == 1 ]]; then
    draft=3
    export SGLANG_RAGGED_VERIFY_MODE=static SGLANG_DSPARK_ENABLE_MULTI_STREAM=0
    export SGLANG_ENABLE_SPEC_V2=1 SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
    export SGLANG_DSPARK_QUANT_AUDIT=1 SGLANG_DSPARK_QUANT_AUDIT_STRICT=0
    args+=(--disable-radix-cache --speculative-algorithm DSPARK
           --speculative-draft-model-path "$MODEL_PATH" --speculative-draft-model-quantization modelslim
           --speculative-draft-attention-backend ascend --speculative-num-draft-tokens 6
           --speculative-dspark-block-size 5)
fi
cfg=$(python - "$a" "$offset" "$ffn" "$draft" <<'PY'
import json
import os
import sys
from pathlib import Path

attention, offset, ffn, draft = map(int, sys.argv[1:])
print(json.dumps(dict(
    attention=attention, offset=offset, ffn=ffn, draft_layers=draft,
    address=os.getenv("AFD_CAM_ADDR", "127.0.0.1:29454"),
    max_tokens=int(os.getenv("AFD_CAM_TOKENS", "128")),
    executor=os.getenv("AFD_EXECUTOR", "layered"), graph=os.getenv("AFD_FFN_GRAPH", "1") == "1",
    model_id=os.getenv("AFD_MODEL_ID", Path(os.environ["MODEL_PATH"]).name),
    expert_quant=os.getenv("AFD_EXPERT_QUANT", "w8a8"),
    fused_activation=os.getenv("AFD_FUSED_ACTIVATION", "0") == "1",
    w8a8_unclipped=os.getenv("AFD_W8A8_UNCLIPPED", "0") == "1",
    submit_batch_size=int(os.getenv("AFD_SUBMIT_BATCH_SIZE", "1")),
    transport=os.getenv("AFD_TRANSPORT", "async"),
    v4_route_on_ffn=os.getenv("AFD_V4_ROUTE_ON_FFN", "0") == "1",
    elastic_dir=os.getenv("AFD_ELASTIC_DIR", ""),
)))
PY
)
if [[ ${AFD_PRINT_CONFIG:-0} == 1 ]]; then
    printf '%s\n' "$cfg"
    exit 0
fi
if [[ $role == f-* ]]; then
    nodes=${AFD_FFN_NODES:-1}
    if (( nodes < 1 || ffn % nodes )); then
        echo "AFD_FFN must split evenly across FFN nodes" >&2
        exit 2
    fi
    if (( nodes > 1 )); then
        : "${AFD_MASTER_ADDR:?Set the FFN torchrun master address}"
        : "${AFD_NODE_RANK:?Set the local FFN node rank}"
    fi
    exec torchrun --master-port="${AFD_MASTER_PORT:-29453}" \
        --master-addr="${AFD_MASTER_ADDR:-127.0.0.1}" --nnodes="$nodes" \
        --node-rank="${AFD_NODE_RANK:-0}" --nproc-per-node=$((ffn / nodes)) \
        -m sglang.srt.hardware_backend.npu.afd.serve \
        --config "$cfg" --model-path "$MODEL_PATH" "$@"
fi
if (( replicas < 1 || (replicas > 1 && dp != 1) )); then
    echo "Replicas require AFD_DP=1 and a positive AFD_REPLICAS" >&2
    exit 2
fi
if (( replicas > 1 )); then
    args+=(--dp-size "$replicas")
fi
if (( dp < 1 || tp % dp )); then
    echo "The attention group size must be a positive multiple of DP" >&2
    exit 2
fi
if (( dp > 1 )); then
    args+=(--attn-dp-size "$dp" --enable-dp-lm-head)
fi
chunk=${AFD_CHUNK_SIZE:-$((128 * dp))}
if [[ ${AFD_DECODE_GRAPH:-0} == 1 && $role != prefill ]]; then
    args+=(--cuda-graph-bs-decode 1 2 4 8 16 32 64)
else
    args+=(--disable-decode-cuda-graph)
fi
if [[ ${AFD_FULL_GRAPH:-0} == 1 && $role != decode ]]; then
    # NPU V4 captures the exact request count for each token bucket.
    args+=(--cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 128 256 512 1024
           --prefill-max-requests "${AFD_PREFILL_MAX_REQUESTS:-1}")
else
    args+=(--disable-prefill-cuda-graph)
fi
if [[ ${AFD_DBO:-0} == 1 ]]; then
    args+=(--enable-two-batch-overlap)
fi
if [[ $role != mixed || ${AFD_OVERLAP_SCHEDULE:-0} != 1 ]]; then
    args+=(--disable-overlap-schedule)
fi
exec python -m sglang.launch_server --model-path "$MODEL_PATH" \
    --device npu --tp-size "$tp" --model-loader-extra-config '{"enable_multithread_load":false}' \
    --max-total-tokens 32768 --trust-remote-code "${model_args[@]}" \
    --watchdog-timeout 1800 --page-size 128 \
    --disable-shared-experts-fusion --moe-a2a-backend none \
    --context-length 4096 --max-running-requests 4 --chunked-prefill-size "$chunk" \
    --mem-fraction-static 0.74 --host "${AFD_SERVER_HOST:-127.0.0.1}" --port "$port" \
    --afd-config "$cfg" "${args[@]}" "$@"
