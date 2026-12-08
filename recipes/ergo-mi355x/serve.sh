#!/bin/bash
# Serve Amazon Ergo on 4 MI355X GPUs (TP 4, EP 4, MXFP4 experts, FP8 KV, DSpark block 6) with the flags and
# environment of the measured results in README.md. Run it inside the pinned SGLang ROCm image.
#
# usage: serve.sh C [chunk16k]
#   C         1, 2, 4, 8, 16, 32 or 64: the client concurrency the server is set up for (one fresh server per C)
#   chunk16k  C 16 only: the second C 16 row of the results (16k prefill chunks, interval 64)
#   serve.sh gsm8k: the accuracy setup (real acceptance, 8k prefill chunks, no prefill-decode interval)
#
# env:
#   MODEL             Amazon-FMR/Ergo at 5700ec7df58ec686f71aff5705e640c03aa530f9 (local directory)
#   DRAFT             Amazon-FMR/Ergo-dspark at dd6ea892381880c614a3b6167efb37ebd6dc781f (local directory)
#   SGL_AMD_MONO_DIR  a checkout of sgl-amd-mono at e8e49008fc (unset when the package is pip-installed)
#   PYDEPS            the directory of the pinned extra packages (pip install --target, see README.md)
#   PORT              default 30000
set -euo pipefail

C=${1:?usage: serve.sh C [chunk16k] | serve.sh gsm8k}
VARIANT=${2:-}
MODEL=${MODEL:?MODEL: the Amazon-FMR/Ergo checkpoint directory}
DRAFT=${DRAFT:?DRAFT: the Amazon-FMR/Ergo-dspark checkpoint directory}
PORT=${PORT:-30000}
SGLANG_DIR=$(cd "$(dirname "$0")/../.." && pwd)

ARGS=(
  --trust-remote-code --tp 4 --ep-size 4 --moe-a2a-backend none
  --quantization mxfp4 --moe-runner-backend triton --attention-backend triton
  --reasoning-parser ergo --tool-call-parser ergo --grammar-backend xgrammar
  --enable-fp32-lm-head --kv-cache-dtype fp8_e4m3
  --speculative-algorithm DSPARK --speculative-draft-model-path "$DRAFT"
  --speculative-dspark-block-size 6 --speculative-dspark-draft-window 8192
  --draft-window-band-tokens 1049344
  --schedule-policy shortest-prefill-first
  --watchdog-timeout 3600 --enable-metrics --enable-cache-report --decode-log-interval 1
)
MEM=(--max-running-requests 64 --mem-fraction-static 0.92 --swa-full-tokens-ratio 0.04)
CHUNK8K=(--chunked-prefill-size 8192 --max-prefill-tokens 16384)
CHUNK16K=(--chunked-prefill-size 16384 --max-prefill-tokens 16384)

case "$C:$VARIANT" in
  1: | 2: | 4: | 8: | 16:)
    ARGS+=("${MEM[@]}" "${CHUNK8K[@]}" --prefill-decode-interval 96 --prefill-decode-interval-min-bs 1) ;;
  16:chunk16k | 32:)
    ARGS+=("${MEM[@]}" "${CHUNK16K[@]}" --prefill-decode-interval 64 --prefill-decode-interval-min-bs 1) ;;
  64:)
    ARGS+=(--max-running-requests 48 --mem-fraction-static 0.935 --swa-full-tokens-ratio 0.03
      "${CHUNK16K[@]}" --prefill-decode-interval 32 --prefill-decode-interval-min-bs 1) ;;
  gsm8k:)
    ARGS+=("${MEM[@]}" --chunked-prefill-size 8192 --max-prefill-tokens 8192) ;;
  *)
    echo "serve.sh: no setup for '$C${VARIANT:+ $VARIANT}' (C: 1 2 4 8 16 32 64, '16 chunk16k' or gsm8k)" >&2
    exit 2 ;;
esac

export SGLANG_SET_CPU_AFFINITY=0 SGLANG_TIMEOUT_KEEP_ALIVE=900
export SGLANG_ERGO_PREFILL_SEQ_PARALLEL=1 SGLANG_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS=1024
# prefill's large-M experts on MXFP8 activations (lossy, opt-in; as measured, GSM8K included)
export SGLANG_ERGO_MOE_W4A8=1
# acceptance simulated at InferenceX's length for Ergo + DSpark at block 6 (thinking on); real for the accuracy run
if [[ $C != gsm8k ]]; then
  export SGLANG_SIMULATE_ACC_LEN=3.96 SGLANG_SIMULATE_ACC_METHOD=match-expected
  export SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token
fi
export PYTHONPATH="$SGLANG_DIR/python${SGL_AMD_MONO_DIR:+:$SGL_AMD_MONO_DIR}${PYDEPS:+:$PYDEPS}${PYTHONPATH:+:$PYTHONPATH}"

exec python3 -m sglang.launch_server --model-path "$MODEL" --served-model-name ergo \
  --host 0.0.0.0 --port "$PORT" "${ARGS[@]}"
