#!/usr/bin/env bash
# Profile one all-reduce backend with rocprofv3, one profiler instance per rank.
#
#   ./rocprof_backend.sh --gpus 8 --mode graph --output-dir /workspace/prof \
#       --reduce-backend sglang.srt.distributed.device_communicators.custom_all_reduce_v2.CustomAllReduceV2 \
#       --sizes 65536 1048576 --aiter-dir /sgl-workspace/aiter --sglang-dir /sgl-workspace/sglang/python
#
# Rank i runs on GPU i of 0..N-1, under its own rocprofv3, so every rank leaves its own kernel trace. The tuner
# starts the same worker under torchrun; here there is no torchrun, because the profiler has to be the parent of
# the worker itself rather than of a launcher that forks it.
#
# Every option this script does not own is passed to all_reduce_worker unchanged: --sizes, --n-iter, --burst,
# --spin-time, --calibration-time, --warmup, --ingraph-calls, --timeout and the scan options --qr-quant, --skip,
# --aiter-dir, --sglang-dir, --ignore-acr-max-size, --ignore-scr-max-size. At least one tree must be named, and it
# must be the tree this process imports, or the worker refuses to time anything.
#
# The image needs the rocprofv3 fixes (one libamd_comgr.so.3, ROCPROFILER_LIBRARY_CTOR off) and a container started
# with --cap-add=SYS_PTRACE --security-opt seccomp=unconfined.
set -Eeuo pipefail

gpus=""
backend=""
mode="eager"
output_dir="all_reduce_rocprof"
run_timeout=900
forward=()
need_arg() {
    (($# >= 2)) || { echo "$1 requires a value" >&2; exit 2; }
}
while (($#)); do
    case "$1" in
    --gpus) need_arg "$@"; gpus="$2"; shift 2 ;;
    --gpus=*) gpus="${1#*=}"; shift ;;
    --reduce-backend) need_arg "$@"; backend="$2"; shift 2 ;;
    --reduce-backend=*) backend="${1#*=}"; shift ;;
    --mode) need_arg "$@"; mode="$2"; shift 2 ;;
    --mode=*) mode="${1#*=}"; shift ;;
    --output-dir) need_arg "$@"; output_dir="$2"; shift 2 ;;
    --output-dir=*) output_dir="${1#*=}"; shift ;;
    --run-timeout) need_arg "$@"; run_timeout="$2"; shift 2 ;;
    --run-timeout=*) run_timeout="${1#*=}"; shift ;;
    --) shift; forward+=("$@"); break ;;
    *) forward+=("$1"); shift ;;
    esac
done

[[ "${gpus}" =~ ^[1-9][0-9]*$ ]] || { echo "--gpus needs a GPU count, for example --gpus 8" >&2; exit 2; }
[[ -n "${backend}" ]] || { echo "--reduce-backend needs a class name from the scan" >&2; exit 2; }
command -v rocprofv3 >/dev/null || { echo "no rocprofv3 on PATH" >&2; exit 2; }

# The sweep directory of all_reduce_tuner: a new stamped parent, so a rerun never writes into an earlier result.
sweep="${output_dir}_$(date +%Y%m%dT%H%M%S)"
mkdir -p "$(dirname "${sweep}")"
mkdir "${sweep}"
# The worker's own output lands in the same parent, unless the caller already said where it goes. Its stacks follow,
# because the worker puts them under the raw results by default.
has_raw_dir=0
for arg in "${forward[@]-}"; do
    case "$arg" in
    --raw-results-dir|--raw-results-dir=*) has_raw_dir=1; break ;;
    esac
done
if (( ! has_raw_dir )); then
    forward+=(--raw-results-dir "${sweep}/raw_results")
fi

# Both visibility variables name the same list, so rank i runs on the i-th GPU, as under torchrun.
visible="$(seq -s, 0 "$((gpus - 1))")"
export HIP_VISIBLE_DEVICES="${visible}" CUDA_VISIBLE_DEVICES="${visible}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-$(python3 -c 'import socket
with socket.socket() as probe:
    probe.bind(("", 0))
    print(probe.getsockname()[1])')}"
export WORLD_SIZE="${gpus}"

pids=()
# A rank that outlives the script keeps its GPU and its IPC buffers, and the next run meets them.
trap 'kill "${pids[@]}" 2>/dev/null || true' EXIT INT TERM

echo "profiling ${backend} (${mode}) on ${visible}, results in ${sweep}"
for ((rank = 0; rank < gpus; rank++)); do
    trace="${sweep}/traces/rank${rank}"
    mkdir -p "${trace}"
    # timeout 0 waits forever; without it a rank whose sibling died waits in its collective for good.
    RANK="${rank}" LOCAL_RANK="${rank}" \
        timeout -k 10 "${run_timeout}" \
        rocprofv3 --runtime-trace --output-format csv pftrace --output-directory "${trace}" -- \
        python3 -m sglang.auto_tune.all_reduce_worker \
        --reduce-backend "${backend}" --mode "${mode}" "${forward[@]}" \
        >"${sweep}/rank${rank}.log" 2>&1 &
    pids+=($!)
done

status=0
for rank in "${!pids[@]}"; do
    code=0
    wait "${pids[rank]}" || code=$?
    if ((code != 0)); then
        echo "rank ${rank} exited ${code}, see ${sweep}/rank${rank}.log" >&2
        status="${code}"
    fi
done
if ((status != 0)); then
    exit "${status}"
fi

echo "traces: ${sweep}/traces/rank*/ (csv for a summary, pftrace for https://ui.perfetto.dev)"
echo "rows:   ${sweep}/raw_results"
