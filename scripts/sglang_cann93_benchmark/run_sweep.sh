#!/usr/bin/env bash
# SGLang (CANN 9.3 / Ascend 950) 原生 `sglang.benchmark.offline_throughput` 压测与 Pareto 扫点脚本
# 使用 steady-prefill 测量纯 Prefill 性能，保持 SGLang 原生调度逻辑。
#
#   source run_sweep.sh env                                                             # 激活 CANN 9.3 环境，随后可直接 python3 -m sglang.benchmark.offline_throughput ...
#   bash run_sweep.sh prepare                                                           # 可选：首次构建 .work-cann930 (adapter + DeepGEMM-Ascend)
#   bash run_sweep.sh single  [benchmark.py 参数...]                                    # 单点压测 (底层调用 sglang.benchmark.offline_throughput)
#   bash run_sweep.sh prefill <tag> <context_length> --sweep_values N... [参数...]      # Prefill Pareto 扫描 (steady-prefill)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${WORK_DIR:-$SCRIPT_DIR/.work-cann930}"
[[ "$WORK_DIR" = /* ]] || WORK_DIR="$PWD/$WORK_DIR"

_detect_cann_root() {
    local cand
    for cand in \
        "${CANN_RUNTIME_HOME:-}" \
        "${ASCEND_HOME_PATH:-}" \
        "${ASCEND_TOOLKIT_HOME:-}" \
        "/usr/local/Ascend/ascend-toolkit/latest" \
        "/usr/local/Ascend/cann-9.3.0" \
        "/usr/local/Ascend/cann" \
        "/usr/local/Ascend/latest" \
        /usr/local/Ascend/cann-*; do
        if [[ -n "$cand" && -d "$cand" ]]; then
            printf '%s\n' "$cand"
            return 0
        fi
    done
    return 1
}

setup_cann93_env() {
    [[ -n "${ASCEND_HOME_PATH:-}" && ! -d "${ASCEND_HOME_PATH}" ]] && unset ASCEND_HOME_PATH
    [[ -n "${ASCEND_TOOLKIT_HOME:-}" && ! -d "${ASCEND_TOOLKIT_HOME}" ]] && unset ASCEND_TOOLKIT_HOME

    local cann_root
    if ! cann_root=$(_detect_cann_root); then
        echo "[run_sweep] ERROR: 未找到 CANN 安装目录，请先手动 source 对应路径下的 set_env.sh 或指定 CANN_RUNTIME_HOME" >&2
        return 1
    fi

    local toolkit=""
    for t in \
        "${CANN_TOOLKIT_ENV:-}" \
        "$cann_root/set_env.sh" \
        "$(dirname "$cann_root")/set_env.sh" \
        "/usr/local/Ascend/ascend-toolkit/set_env.sh"; do
        if [[ -n "$t" && -r "$t" ]]; then
            toolkit="$t"
            break
        fi
    done
    local had_u=0
    [[ $- == *u* ]] && { had_u=1; set +u; }
    [[ -n "$toolkit" ]] && source "$toolkit"

    local atb="${ATB_ENV:-/usr/local/Ascend/nnal/atb/set_env.sh}"
    [[ -r "$atb" ]] && source "$atb"
    [[ -r /usr/local/memfabric_hybrid/set_env.sh ]] && source /usr/local/memfabric_hybrid/set_env.sh
    (( had_u )) && set -u

    [[ -d "${ASCEND_HOME_PATH:-}" ]] || export ASCEND_HOME_PATH="$cann_root"
    [[ -d "${ASCEND_TOOLKIT_HOME:-}" ]] || export ASCEND_TOOLKIT_HOME="$ASCEND_HOME_PATH"
    [[ -d "${ASCEND_OPP_PATH:-}" || ! -d "$ASCEND_HOME_PATH/opp" ]] || export ASCEND_OPP_PATH="$ASCEND_HOME_PATH/opp"

    local driver="${ASCEND_DRIVER_LIBDIR:-/usr/local/Ascend/driver/lib64}"
    # 显式将 GCC 13/12 C++20 头文件置顶到 CPATH 与 CPLUS_INCLUDE_PATH，压过 bisheng 内置的 /usr/include/c++/11 搜索路径
    if [[ -d /usr/include/c++/13 ]]; then
        export CPLUS_INCLUDE_PATH="/usr/include/c++/13:/usr/include/aarch64-linux-gnu/c++/13"
        export CPATH="/usr/include/c++/13:/usr/include/aarch64-linux-gnu/c++/13"
    elif [[ -d /usr/include/c++/12 ]]; then
        export CPLUS_INCLUDE_PATH="/usr/include/c++/12:/usr/include/aarch64-linux-gnu/c++/12"
        export CPATH="/usr/include/c++/12:/usr/include/aarch64-linux-gnu/c++/12"
    elif [[ -z "${CPLUS_INCLUDE_PATH:-}" && -d /usr/include/c++/11 ]]; then
        export CPLUS_INCLUDE_PATH="/usr/include/c++/11:/usr/include/aarch64-linux-gnu/c++/11"
    fi
    local site
    # Ignore inherited PYTHONPATH hooks before regenerating this run's hook.
    site=$(python3 -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
    export LD_LIBRARY_PATH="$ASCEND_HOME_PATH/lib64:$ASCEND_HOME_PATH/aarch64-linux/lib64:$driver/driver:$driver/common:$ASCEND_HOME_PATH/tools/hcc/aarch64-target-linux-gnu/lib64:${ELFUTILS_LIBDIR:+$ELFUTILS_LIBDIR:}$site/torch/lib:$site/torch_npu/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

    export DG_JIT_CACHE_DIR="${DG_JIT_CACHE_DIR:-$WORK_DIR/deepgemm-jit}"
    [[ "$DG_JIT_CACHE_DIR" = /* ]] || export DG_JIT_CACHE_DIR="$PWD/$DG_JIT_CACHE_DIR"
    export CANNBOTDSL_CACHE_DIR="${CANNBOTDSL_CACHE_DIR:-$WORK_DIR/cannbot-cache}"
    [[ "$CANNBOTDSL_CACHE_DIR" = /* ]] || export CANNBOTDSL_CACHE_DIR="$PWD/$CANNBOTDSL_CACHE_DIR"
    mkdir -p "$DG_JIT_CACHE_DIR" "$CANNBOTDSL_CACHE_DIR"

    if [[ -d "$WORK_DIR/adapter" || -d "$WORK_DIR/deepgemm" ]]; then
        export PYTHONPATH="$WORK_DIR/adapter:$WORK_DIR/adapter/compat:$WORK_DIR/deepgemm${PYTHONPATH:+:$PYTHONPATH}"
    fi
    if [[ -z "${SGLANG_PATH:-}" && -f "$SCRIPT_DIR/../../python/sglang/__init__.py" ]]; then
        export SGLANG_PATH="$(cd "$SCRIPT_DIR/../.." && pwd)"
    fi
    local sgl_py=""
    if [[ -n "${SGLANG_PATH:-}" ]]; then
        if [[ -d "$SGLANG_PATH/python/sglang" ]]; then
            sgl_py="$SGLANG_PATH/python"
        else
            sgl_py="$SGLANG_PATH"
        fi
    elif [[ -d "$WORK_DIR/sglang/python" ]]; then
        sgl_py="$WORK_DIR/sglang/python"
    fi
    if [[ -n "$sgl_py" ]]; then
        local hook_dir="$WORK_DIR/bench_site"
        mkdir -p "$hook_dir"
        cat > "$hook_dir/sitecustomize.py" <<'PY'
import importlib.machinery, importlib.util, json, os, sys
if _sgl_py := os.environ.get("SGLANG_PYTHON_ROOT"):
    while _sgl_py in sys.path:
        sys.path.remove(_sgl_py)
    sys.path.insert(0, _sgl_py)
    sys.meta_path[:] = [f for f in sys.meta_path if not ("editable" in type(f).__name__.lower() and "sglang" in getattr(f, "__module__", "").lower())]
if _raw_env := os.environ.get("BENCH_BISHENG_ENV_JSON"):
    for _k, _v in json.loads(_raw_env).items():
        if _v:
            os.environ[_k] = _v
        else:
            os.environ.pop(_k, None)
# Track real files across hooks inherited from multiple benchmark checkouts.
_seen = sys.__dict__.setdefault("_sglang_bench_sitecustomize_seen", set())
_seen.add(os.path.normcase(os.path.realpath(__file__)))
for _path in sys.path.copy():
    if not _path:
        continue
    _spec = importlib.machinery.PathFinder.find_spec("sitecustomize", [_path])
    if _spec is None or _spec.loader is None or _spec.origin is None:
        continue
    _origin = os.path.normcase(os.path.realpath(_spec.origin))
    if _origin in _seen:
        continue
    _seen.add(_origin)
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    break
PY
        export SGLANG_PYTHON_ROOT="$sgl_py"
        export PYTHONPATH="$hook_dir:$sgl_py${PYTHONPATH:+:$PYTHONPATH}"
    fi
    export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-400}" DEEPEP_HCCL_BUFFSIZE="${DEEPEP_HCCL_BUFFSIZE:-400}"
    export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}" ASCEND_USE_FIA="${ASCEND_USE_FIA:-1}"
    export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-lo}" GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
    export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-300}" HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-900}"
    # PR #123: also select MQSMLA for native launches after `source ... env`.
    export SGLANG_NPU_DSV41_MQSMLA="${SGLANG_NPU_DSV41_MQSMLA:-1}"
}

prepare_cann93() {
    set -eo pipefail
    setup_cann93_env
    local deepgemm_sha="fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7"
    local adapter_sha="2012994ad904ea234716168de9448950e4f8fedebebf05e3bc3b70479abc97e6"
    mkdir -p "$WORK_DIR"
    local archive="${CANN93_ADAPTER_TGZ:-$WORK_DIR/cann93-v41-arch35-adapter.tgz}"
    if [[ ! -r "$archive" && -z "${CANN93_ADAPTER_TGZ:-}" ]]; then
        gh release download dsv41-pr41-cann930-repro -R AkiYangDev/profiling-artifacts -p cann93-v41-arch35-adapter.tgz -D "$WORK_DIR"
    fi
    printf '%s  %s\n' "$adapter_sha" "$archive" | sha256sum -c -
    if git -C "$SCRIPT_DIR" rev-parse --show-toplevel >/dev/null 2>&1 && [[ ! -e "$WORK_DIR/sglang" ]]; then
        local repo
        repo=$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)
        git -C "$repo" worktree add --detach "$WORK_DIR/sglang" "$(git -C "$repo" rev-parse HEAD)"
        [[ -f "$SCRIPT_DIR/cann93-mhc.patch" ]] && git -C "$WORK_DIR/sglang" apply "$SCRIPT_DIR/cann93-mhc.patch"
    fi
    if [[ ! -e "$WORK_DIR/deepgemm" ]]; then
        mkdir -p "$WORK_DIR/deepgemm" && git -C "$WORK_DIR/deepgemm" init -q
        git -C "$WORK_DIR/deepgemm" fetch --depth=1 "${DEEPGEMM_GIT_REMOTE:-https://github.com/deepseek-ai/DeepGEMM-Ascend.git}" "$deepgemm_sha"
        git -C "$WORK_DIR/deepgemm" checkout -q --detach FETCH_HEAD
        [[ -f "$SCRIPT_DIR/late-weight-dense.patch" ]] && git -C "$WORK_DIR/deepgemm" apply "$SCRIPT_DIR/late-weight-dense.patch"
    fi
    if [[ ! -d "$WORK_DIR/adapter" ]]; then
        mkdir -p "$WORK_DIR/adapter" && tar -xzf "$archive" -C "$WORK_DIR/adapter"
    fi
    (cd "$WORK_DIR/deepgemm" && git submodule update --init --recursive &&
        env -u CPLUS_INCLUDE_PATH CC="${CC_HOST:-gcc-13}" CXX="${CXX_HOST:-g++-13}" MAX_JOBS="${MAX_JOBS:-4}" bash develop.sh)
}

# 支持 `source run_sweep.sh env` 直接在当前终端激活环境后运行 `python3 -m sglang.benchmark.offline_throughput ...`
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    setup_cann93_env
    return 0
fi

set -o pipefail
MODE="${1:-help}"
case "$MODE" in
    env) setup_cann93_env; exit 0 ;;
    prepare) prepare_cann93; exit $? ;;
    single) shift; setup_cann93_env; exec python3 -u "${SCRIPT_DIR}/benchmark.py" "$@" ;;
    prefill) ;;
    *)
        echo "Usage: bash run_sweep.sh {prepare | single [args...] | prefill <tag> <ctx> --sweep_values N...}" >&2
        exit 1
        ;;
esac

TAG="${2:?missing <tag>}"
shift 2

setup_cann93_env
OUT="${SCRIPT_DIR}/sweeps/${TAG}"
RESULTS="${OUT}/results.jsonl"
mkdir -p "${OUT}"

export WORLD_SIZE="${WORLD_SIZE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export SGLANG_ZERO_OVERHEAD_SCHEDULING="${SGLANG_ZERO_OVERHEAD_SCHEDULING:-1}"
BASE_PORT="${MASTER_PORT:-29500}"
HTTP_BASE_PORT="${SGLANG_BENCH_PORT:-31000}"
HCCL_BASE_PORT="${HCCL_IF_BASE_PORT:-60000}"

CONTEXT="${1:?prefill requires <context_length>}"
shift 1
SWEEP_FLAG="--chunksize"
EXTRA_ARGS=(--mode prefill --context_length "${CONTEXT}" --yoco_clip 140)

[[ "${1:-}" == "--sweep_values" ]] || { echo "Missing --sweep_values N..." >&2; exit 2; }
shift
SWEEP_VALUES=()
while [[ "$#" -gt 0 && "$1" != --* ]]; do
    SWEEP_VALUES+=("$1")
    shift
done
[[ "${#SWEEP_VALUES[@]}" -gt 0 ]] || { echo "--sweep_values requires at least one point" >&2; exit 2; }

echo "=== sweep mode=${MODE} (sglang.benchmark.offline_throughput steady-${MODE}) tag=${TAG} context=${CONTEXT} -> ${OUT}"
FAILED=0
for IDX in "${!SWEEP_VALUES[@]}"; do
    VALUE="${SWEEP_VALUES[IDX]}"
    (( IDX > 0 )) && sleep 5
    echo "--- point ${SWEEP_FLAG#--}${VALUE} ($(date +%H:%M:%S)) ---"
    MASTER_PORT=$((BASE_PORT + IDX)) \
    SGLANG_BENCH_PORT=$((HTTP_BASE_PORT + IDX * 32)) \
    HCCL_IF_BASE_PORT=$((HCCL_BASE_PORT + (IDX * 32) % 4000)) \
    PROFILE="${PROFILE:-0}" python3 -u "${SCRIPT_DIR}/benchmark.py" \
        "${SWEEP_FLAG}" "${VALUE}" \
        "${EXTRA_ARGS[@]}" \
        --tracing_path "${OUT}/traces" \
        --result_jsonl "${RESULTS}" \
        "$@" || FAILED=1
done

if [[ "${RANK:-0}" -eq 0 && -s "${RESULTS}" ]]; then
    python3 - "${MODE}" "${RESULTS}" "${OUT}/summary.txt" <<'PY'
import json, pathlib, sys
mode, jsonl_path, summary_path = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
latest = {
    int(r.get("chunksize", r.get("chunked_prefill_size_per_dp", r.get("prefill_batch_size", 0)))): r
    for r in rows
    if "prefill_tokens_per_s_per_device" in r or "prefill_tokens_per_s_per_gpu" in r
}
hdr = f"{'chunksize':>10} | {'moe_mode':>12} | {'Per-NPU Input(tok/s)':>20} | {'Total Input(tok/s)':>18} | {'TTFT Avg(ms)':>12} | {'TTFT P50(ms)':>12} | {'Step Avg(ms)':>12}"
sep = "-" * len(hdr)
out_lines = ["\n=== SGLang Native Steady-Prefill Sweep Summary ===", hdr, sep]
for ck in sorted(latest):
    r = latest[ck]
    per_npu = r.get("prefill_tokens_per_s_per_device", r.get("prefill_tokens_per_s_per_gpu", 0.0))
    tot = r.get("prefill_input_tps_total", per_npu * r.get("ep_size", 8))
    step_avg = r.get("prefill_avg_step_ms", r.get("prefill_step_avg_ms", 0.0))
    out_lines.append(
        f"{ck:10d} | {str(r.get('moe_prefill_mode', 'auto')):>12} | {per_npu:20.1f} | {tot:18.1f} | "
        f"{r.get('prefill_ttft_avg_ms', 0.0):12.2f} | {r.get('prefill_ttft_p50_ms', 0.0):12.2f} | {step_avg:12.2f}"
    )
text = "\n".join(out_lines)
print(text, flush=True)
summary_path.write_text(text + "\n", encoding="utf-8")
PY
fi

[[ "${FAILED}" -ne 0 ]] && { echo "有扫描点失败，跳过出图" >&2; exit 1; }
[[ "${RANK:-0}" -ne 0 || ! -s "${RESULTS}" ]] && exit 0

if python3 -c "import matplotlib" >/dev/null 2>&1; then
    PLOT_ARGS=(--mode "${MODE}" --result_jsonl "${RESULTS}" --out "${OUT}/${MODE}_pareto.png" --device_type NPU)
    [[ -n "${BASELINE_JSONL:-}" ]] && PLOT_ARGS+=(--baseline_jsonl "${BASELINE_JSONL}")
    python3 "${SCRIPT_DIR}/plot_pareto.py" "${PLOT_ARGS[@]}"
fi
