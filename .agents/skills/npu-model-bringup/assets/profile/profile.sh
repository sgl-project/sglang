#!/usr/bin/env bash
# Run on the serving host during a separate, warmed P or D diagnostic workload.
set -euo pipefail
umask 077

URL=http://127.0.0.1:30000
: "${SGLANG_ADMIN_API_KEY:?Use the same protected admin environment as the server}"
: "${SGLANG_TORCH_PROFILER_DIR:?Set an absolute trial path visible to the server}"
[[ $SGLANG_TORCH_PROFILER_DIR == /* ]] || exit 2
export NO_PROXY=127.0.0.1,localhost
export no_proxy="$NO_PROXY"

# On Ascend, SGLang maps --gpu to the NPU activity. The server stops after five steps.
exec python3 -m sglang.profiler \
    --url "$URL" \
    --output-dir "$SGLANG_TORCH_PROFILER_DIR" \
    --num-steps 5 \
    --cpu --gpu
