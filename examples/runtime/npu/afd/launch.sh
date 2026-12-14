#!/usr/bin/env bash
# Single-host A3 reference launch. Start each role in a separate shell.
set -eu
source "$(dirname "$0")/env.sh"
: "${MODEL_PATH:?Set MODEL_PATH to DeepSeek-V4-Flash W8A8}"
: "${ASCEND_RT_VISIBLE_DEVICES:?Select the unoccupied devices for this role}"
role=${1:?Use f-mixed, mixed, f-pd, prefill or decode}
shift
a=1
offset=0
args=()
case "$role" in
    mixed|f-mixed) port=32616 ;;
    f-pd|prefill|decode)
        a=2
        if [[ $role == decode ]]; then offset=1; port=32622; else port=32621; fi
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
cfg=$(printf '{"attention":%d,"offset":%d,"ffn":8,"address":"127.0.0.1:29454","max_tokens":128,"draft_layers":%d,"executor":"layered","graph":true,"model_id":"0731"}' "$a" "$offset" "$draft")
if [[ $role == f-* ]]; then
    exec torchrun --master-port=29453 --nproc-per-node=8 \
        -m sglang.srt.hardware_backend.npu.afd.serve \
        --config "$cfg" --model-path "$MODEL_PATH" "$@"
fi
exec python -m sglang.launch_server --model-path "$MODEL_PATH" \
    --device npu --tp-size 1 --model-loader-extra-config '{"enable_multithread_load":false}' \
    --max-total-tokens 32768 --trust-remote-code --quantization modelslim \
    --kv-cache-dtype bfloat16 --watchdog-timeout 1800 --attention-backend dsv4 --page-size 128 \
    --disable-shared-experts-fusion --moe-a2a-backend none \
    --disable-prefill-cuda-graph --disable-decode-cuda-graph --disable-overlap-schedule \
    --context-length 4096 --max-running-requests 4 --chunked-prefill-size 128 \
    --mem-fraction-static 0.74 --host 127.0.0.1 --port "$port" \
    --afd-config "$cfg" "${args[@]}" "$@"
