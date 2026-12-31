#!/usr/bin/env bash
# Run the supplied Ling-3.3-Flash TP8 command with the H20-3e CSA prefill
# settings. Keep loading, sampling and speculative decoding in the caller's
# command. Only wide20 supplies its own chunk and prefill token limits.
#
#   bash benchmark/bailing_vl/ling_flash_h20_3e.sh cp python -m sglang.launch_server ...
#   bash benchmark/bailing_vl/ling_flash_h20_3e.sh tuned python -m sglang.launch_server ...
#   bash benchmark/bailing_vl/ling_flash_h20_3e.sh p2p python -m sglang.launch_server ...
#   bash benchmark/bailing_vl/ling_flash_h20_3e.sh verify --capture-42 python -m sglang.launch_server ...
#   bash benchmark/bailing_vl/ling_flash_h20_3e.sh nvnorm --capture-42 python -m sglang.launch_server ...
#   bash benchmark/bailing_vl/ling_flash_h20_3e.sh wide20 --capture-42 python -m sglang.launch_server ...
#
# Use --capture-42 with the direct launch command on both sides of an A/B
# to include a 42-request DSPARK bucket with max-running-requests=68:
#   bash benchmark/bailing_vl/ling_flash_h20_3e.sh p2p --capture-42 python -m sglang.launch_server ...
#
# "all" enables the follow-up decode and DSpark switches at the caller's chunk size.
# Start each variant in a fresh process. Use identical long prompts, warm
# the same batch size, flush prefix state and measure without profiling.
set -euo pipefail

if [[ -z ${2:-} || ( ${2:-} == --capture-42 && -z ${3:-} ) ]]; then
    echo "Usage: $0 {baseline|cp|tuned|p2p|verify|nvnorm|wide20|all} [--capture-42] COMMAND [ARGS...]" >&2
    exit 2
fi
variant=$1
shift

case "$variant" in
    baseline|cp|tuned|p2p|verify|nvnorm|wide20|all) ;;
    *) echo "Unknown H20-3e variant: $variant" >&2; exit 2 ;;
esac

if [[ $1 == --capture-42 ]]; then
    shift
    for arg in "$@"; do
        case "${arg%%=*}" in
            --cuda-graph-bs|--cuda-graph-bs-decode|--cuda-graph-config)
                echo "Conflicting graph settings: --capture-42 and $arg" >&2
                exit 2
                ;;
        esac
    done
    # Avoid rounding 42 to 44, which pads a width-6 verify from 252 to
    # 264 rows. Retain all other DSPARK buckets up to the request limit.
    set -- "$@" --cuda-graph-bs-decode \
        1 2 3 4 5 6 7 8 10 12 14 16 18 20 22 24 26 28 30 32 40 42 44 48 52 56 60 64 68
fi

# Reset inherited flags so each profile can be benchmarked in a fresh process.
export SGLANG_LING_CSA_WORKSPACE_MB=512
export SGLANG_ENABLE_LING_CSA_PREFILL_QUERY_HEAD_CP=0
export SGLANG_LING_CSA_PREFILL_CP_SYMM_P2P=0
export SGLANG_ENABLE_LING_CSA_VERIFY_QUERY_HEAD_CP=0
export SGLANG_ENABLE_LING_MOE_ROUTER_ROW_SPLIT=0
export SGLANG_ENABLE_LING_VERIFY_ROUTER_COLUMN_SPLIT=0
export SGLANG_ENABLE_LING_PREFILL_NVLS_NORM=0
export SGLANG_ENABLE_LING_DSPARK_PREFILL_ROW_SPLIT=0
export SGLANG_ENABLE_LING_DSPARK_VERIFY_TOPK_ROW_SPLIT=0
export SGLANG_ENABLE_FUSED_KDA_OUTPUT_QUANT=0
export SGLANG_ENABLE_FP8_BLOCK_GEMV=0
export SGLANG_OPT_FP8_BLOCK_GEMM_FLASHINFER_MIN_M=0
unset SGLANG_ENABLE_LING_SMALL_M_DECODE

if [[ $variant == wide20 ]]; then
    for arg in "$@"; do
        case "${arg%%=*}" in
            --chunked-prefill-size|--max-prefill-tokens)
                echo "Conflicting prefill settings: wide20 and $arg" >&2
                exit 2
                ;;
        esac
    done
    set -- "$@" --chunked-prefill-size 20480 --max-prefill-tokens 20480
    variant=nvnorm
fi
if [[ $variant == all ]]; then
    export SGLANG_ENABLE_LING_VERIFY_ROUTER_COLUMN_SPLIT=1
    export SGLANG_ENABLE_LING_DSPARK_PREFILL_ROW_SPLIT=1
    export SGLANG_ENABLE_LING_DSPARK_VERIFY_TOPK_ROW_SPLIT=1
    export SGLANG_ENABLE_FP8_BLOCK_GEMV=1
    export SGLANG_ENABLE_LING_SMALL_M_DECODE=1
    variant=nvnorm
fi
if [[ $variant == nvnorm ]]; then
    # NVLS rounds the TP reduction only once. Check quality on the target model.
    export SGLANG_ENABLE_LING_PREFILL_NVLS_NORM=1
    variant=verify
fi
if [[ $variant == verify ]]; then
    export SGLANG_ENABLE_LING_CSA_VERIFY_QUERY_HEAD_CP=1
    variant=p2p
fi
if [[ $variant == p2p ]]; then
    export SGLANG_LING_CSA_PREFILL_CP_SYMM_P2P=1
    variant=tuned
fi
if [[ $variant == tuned ]]; then
    export SGLANG_ENABLE_LING_MOE_ROUTER_ROW_SPLIT=1
    export SGLANG_ENABLE_FUSED_KDA_OUTPUT_QUANT=1
    export SGLANG_OPT_FP8_BLOCK_GEMM_FLASHINFER_MIN_M=1024
fi
if [[ $variant != baseline ]]; then
    export SGLANG_ENABLE_LING_CSA_PREFILL_QUERY_HEAD_CP=1
fi

exec "$@"
