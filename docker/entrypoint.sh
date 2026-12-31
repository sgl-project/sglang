#!/usr/bin/env bash
# Backwards-compatible Docker ENTRYPOINT for SGLang engine images.
#
# Dispatch rules:
#   - No arguments: exec /bin/bash (fallback /bin/sh).
#   - Flags (-*): exec python3 -m sglang.launch_server "$@"
#   - Explicit python[3] ... -m sglang.launch_server ...: log deprecation notice
#     to stderr, then exec "$@" unchanged.
#   - Other executable commands (bash, sglang, pytest, python3 -c, etc.):
#     exec "$@" unchanged.
#   - Positional model path (non-flag, non-executable):
#     exec python3 -m sglang.launch_server --model-path "$@"
#
# On CUDA images the resolved command is exec'd through the NVIDIA base image's
# /opt/nvidia/nvidia_entrypoint.sh when present, so its entrypoint.d hooks run.

set -euo pipefail

exec_command() {
    if [ -x /opt/nvidia/nvidia_entrypoint.sh ]; then
        exec /opt/nvidia/nvidia_entrypoint.sh "$@"
    fi
    exec "$@"
}

if [ $# -eq 0 ]; then
    if [ -x /bin/bash ]; then
        exec_command /bin/bash
    fi
    exec_command /bin/sh
fi

is_legacy_launch_server() {
    case "${1##*/}" in
        python|python3|python3.*) ;;
        *) return 1 ;;
    esac
    shift
    while [ $# -gt 0 ]; do
        case "$1" in
            -m)
                [ "${2:-}" = "sglang.launch_server" ]
                return
                ;;
            -msglang.launch_server)
                return 0
                ;;
            -u|-B|-E|-I|-O|-OO|-s|-S)
                shift
                ;;
            *)
                return 1
                ;;
        esac
    done
    return 1
}

case "$1" in
    -*)
        exec_command python3 -m sglang.launch_server "$@"
        ;;
    "")
        exec_command "$@"
        ;;
esac

if type -P -- "$1" >/dev/null 2>&1; then
    if is_legacy_launch_server "$@"; then
        echo "Notice: passing 'python3 -m sglang.launch_server' explicitly is deprecated; pass server flags or a model path directly to the image." >&2
    fi
    exec_command "$@"
fi

exec_command python3 -m sglang.launch_server --model-path "$@"
