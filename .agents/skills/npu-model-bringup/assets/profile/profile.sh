#!/usr/bin/env bash
# Default profiler only. Use HTTP if the CLI's /server_info GET needs authentication.
set +x
set -euo pipefail
umask 077

URL=http://127.0.0.1:30000
: "${SGLANG_ADMIN_API_KEY:?Use the same protected admin environment as the server}"
: "${SGLANG_TORCH_PROFILER_DIR:?Set an absolute trial path visible to the server}"
[[ $SGLANG_TORCH_PROFILER_DIR == /* ]] || exit 2
export NO_PROXY=127.0.0.1,localhost
export no_proxy="$NO_PROXY"

# SGLang maps --gpu to NPU on Ascend. Only the capture stops after five steps.
exec python3 -m sglang.profiler \
    --url "$URL" \
    --output-dir "$SGLANG_TORCH_PROFILER_DIR" \
    --num-steps 5 \
    --cpu --gpu
