#!/usr/bin/env bash
# From the scratch checkout root. Never source the CI installer or activate /opt.
# Every arm intentionally shadows the parent's cache variables in its subshell.
# shellcheck disable=SC2030,SC2031
set -euo pipefail
umask 077

die() { printf 'HQ: %s\n' "$*" >&2; exit 1; }

main() {
    [[ $(uname -s) == Linux ]] || die 'Ubuntu runner required'
    repo=$(pwd -P)
    [[ $repo == "$(git rev-parse --show-toplevel)" && -f python/pyproject.toml ]] || die 'cd to scratch checkout root'
    here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
    temp=$(realpath -e "${RUNNER_TEMP:?}")
    root=$(realpath -m "${HQ_DIAG_ROOT:?}")
    [[ "$root" == "$temp/"* && "$root" != "$repo" && "$root" != "$repo/"* &&
       ! -L $HQ_DIAG_ROOT && ! -e $root/state ]] || die 'need a fresh private root under RUNNER_TEMP'
    probe=$(realpath -e "${HQ_PROBE_PATH:?}")
    [[ -f $probe/sitecustomize.py ]] || die 'probe/sitecustomize.py missing'
    mkdir -p -- "$root"
    [[ -O $root && ! -L $root ]] || die 'invalid root owner'
    chmod 700 "$root"
    for dir in state private endpoints report; do
        [[ ! -L $root/$dir ]] || die "refusing symlink $dir"
        mkdir -p -- "$root/$dir"
        [[ -O $root/$dir ]] || die "invalid owner: $dir"
    done
    mkdir "$root/state/work"
    uv=$(command -v uv || true)
    [[ -x $uv ]] || uv=/opt/sglang-ci-py3.12/bin/uv
    [[ -x $uv && -x /opt/sglang-ci-py3.12/bin/python ]] || die 'missing uv or CI Python 3.12'
    # The original cache paths are input to a copy helper only. Neither uv nor
    # HF nor server workers inherit shared cache paths, tokens, or pip config.
    timeout --signal=TERM --kill-after=30s 98m env -i HOME="$root/state/home" TMPDIR="$root/state/tmp" PATH="/usr/local/cuda/bin:/usr/local/nvidia/bin:/usr/local/bin:/usr/bin:/bin" \
        LANG=C.UTF-8 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
        HQ_DIAG_ROOT="$root" HQ_PROBE_PATH="$probe" HQ_UV="$uv" \
        HQ_INPUT_HUB="${HQ_INPUT_HUB:-${HF_HUB_CACHE:-${HUGGINGFACE_HUB_CACHE:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub}}}" \
        HQ_OFFLINE="${HQ_OFFLINE:-0}" HQ_DEVICE="${CUDA_VISIBLE_DEVICES-}" \
        HQ_ENDPOINTS_PY="${HQ_ENDPOINTS_PY:-$probe/../endpoints.py}" \
        bash "$here/run.sh" --private
}

setup() (
    set -euo pipefail
    side=$1
    venv="$root/state/venv-$side"
    cu=cu130; [[ $side == A ]] || cu=cu134
    "$HQ_UV" --no-config venv --python "$base" "$venv"
    py="$venv/bin/python"
    "$py" -I "$here/support.py" pins "$side" "$repo" "$root/state/work"
    pins="$root/state/work/$side.pins"
    # Override the scratch source's *packaging* pins, not its runtime code.
    # CI also overrides NCCL after installing torch. SM90a is the only JIT
    # provider required here; don't install six unrelated GPU architectures.
    install=("$HQ_UV" --no-config pip install --python "$py" --index-strategy unsafe-best-match)
    "${install[@]}" --no-deps --index-url "https://docs.sglang.ai/whl/$cu/" "$(grep '^sglang-kernel==' "$pins")"
    "${install[@]}" --no-deps --index-url https://flashinfer.ai/whl "$(grep '^flashinfer-cubin==' "$pins")"
    "${install[@]}" --no-deps --index-url "https://flashinfer.ai/whl/$cu" \
        "$(grep '^flashinfer-jit-cache==' "$pins")" "$(grep '^flashinfer-jit-cache-sm90a==' "$pins")"
    "${install[@]}" --index-url https://pypi.org/simple --extra-index-url "https://download.pytorch.org/whl/$cu" \
        --overrides "$pins" -r "$root/state/work/$side.requirements"
    "$HQ_UV" --no-config pip freeze --python "$py" > "$root/state/$side.freeze"
    # The native pytest server spawns "sglang" by name. No editable install,
    # shared console-script shebang, or write into the scratch source.
    printf '#!/bin/sh\nexec "%s" -m sglang.cli.main "$@"\n' "$py" > "$venv/bin/sglang"
    chmod 700 "$venv/bin/sglang"
)

select_device() {
    local visible spec=(--query-gpu=uuid "--format=csv,noheader")
    [[ -z $HQ_DEVICE ]] || spec+=(-i "$HQ_DEVICE")
    device=$(nvidia-smi "${spec[@]}")
    [[ $device =~ ^GPU-[0-9a-fA-F-]{36}$ ]] || die 'need exactly one allocated physical GPU (CUDA_VISIBLE_DEVICES)'
    # The native CI port allocator parses the first character as a digit. A
    # container exposing one board numbers it 0 even if the host index differs.
    visible=$(nvidia-smi --query-gpu=uuid --format=csv,noheader)
    if [[ $visible == "$device" ]]; then
        CUDA_VISIBLE_DEVICES=0
    else
        CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$device" --query-gpu=index --format=csv,noheader,nounits)
    fi
    [[ $CUDA_VISIBLE_DEVICES =~ ^[0-9]+$ ]] || die 'invalid GPU ordinal'
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES
}

board() {
    nvidia-smi -i "$device" --query-gpu=uuid,name,driver_version --format=csv,noheader
}

pytest_hq() {
    local node='sglang/multimodal_gen/test/server/test_server_1_gpu.py::TestDiffusionServerOneGpu::test_diffusion_generation[ltx_2_3_hq_pipeline]'
    "$py" -m pytest "$@" -p no:cacheprovider -p hq_endpoint --junitxml="$work/junit.xml" "$repo/python/$node"
}

arm() (
    set -euo pipefail
    label=$1 side=$2 trace=$3
    work="$root/state/work/$label"
    venv="$root/state/venv-$side"; py="$venv/bin/python"
    mkdir "$work" "$root/private/$trace" "$work/tmp" "$work/home" "$work/cache"
    export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
    export HF_HOME="$work/hf" HF_HUB_CACHE="$work/hf/hub" HUGGINGFACE_HUB_CACHE="$work/hf/hub"
    export SGLANG_DIFFUSION_CACHE_ROOT="$work/diffusion" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export VIRTUAL_ENV="$venv" PATH="$venv/bin:$PATH"
    export TORCHINDUCTOR_CACHE_DIR="$work/cache/inductor" TRITON_CACHE_DIR="$work/cache/triton"
    export FLASHINFER_WORKSPACE_BASE="$work/cache/flashinfer" CUDA_CACHE_PATH="$work/cache/cuda"
    export SGLANG_CACHE_DIR="$work/cache/sglang" SGLANG_IS_IN_CI=true CI=true
    export SGLANG_RUST_BUILD_MODE=never SGLANG_BUILD_RUST_EXTS=none
    export SGLANG_DIFFUSION_ARTIFACT_DIR="$work/artifacts" HQ_ENDPOINT="$root/endpoints/$label.mp4"
    export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH="$repo/python:$here"
    [[ $(git -C "$repo" rev-parse HEAD) == "$revision" && $(board) == "$physical" ]] || die 'source/board changed'
    git -C "$repo" diff --quiet HEAD -- python || die 'tracked Python source differs from scratch HEAD'
    busy=$(nvidia-smi -i "$device" --query-compute-apps=pid --format=csv,noheader,nounits)
    [[ -z $busy ]] || die "reserved board has an active compute process before $label"
    "$py" -I "$here/support.py" arm-cache "$root" "$label"
    "$py" "$here/support.py" verify "$side" "$repo" "$root/state/work/$side.pins" "$device" > "$work/environment.json"
    export HQ_TRACE_DIR="$root/private/$trace" HQ_TRACE_MODE=capture
    unset HQ_REPLAY_DIR HQ_REPLAY_KEY
    if [[ $trace == BB || $trace == AB ]]; then
        export HQ_TRACE_MODE=replay HQ_REPLAY_DIR="$root/private/B" HQ_REPLAY_KEY="$selector"
    fi
    export PYTHONPATH="$HQ_PROBE_PATH:$PYTHONPATH"
    cd "$work"
    rc=0
    pytest_hq -q -s > "$work/pytest.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$work/pytest.exit"
    verdict_rc=0
    "$py" -I "$here/support.py" verdict "$root" "$label" "$trace" "$rc" "$revision" "$device" \
        > "$work/verdict.log" 2>&1 || verdict_rc=$?
    if (( verdict_rc != 0 )); then
        # The outer EXIT trap emits only the allowlisted identifier and exit codes.
        (( rc == 0 )) || return "$rc"
        return "$verdict_rc"
    fi
)

private_run() {
    root=$HQ_DIAG_ROOT; repo=$(pwd -P); here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
    base=/opt/sglang-ci-py3.12/bin/python
    [[ $HQ_OFFLINE == 0 || $HQ_OFFLINE == 1 ]] || die 'HQ_OFFLINE must be 0 or 1'
    [[ -d $root/state/work && ! -e $root/state/start ]] || die 'not a new run'
    date -u > "$root/state/start"
    phase=preflight
    trap 'rc=$?; if (( rc != 0 )); then
        "$base" -I -B "$here/support.py" failure "$root" "$phase" "$rc" 2>"$root/state/failure.log" ||
            printf "HQ failure: phase=%s exit=%d detail_id=report_unavailable\n" "$phase" "$rc" >&2
    fi; exit "$rc"' EXIT
    mkdir -p "$HOME" "$TMPDIR"
    export XDG_CACHE_HOME="$root/state/cache" UV_CACHE_DIR="$root/state/uv" UV_LINK_MODE=copy
    export UV_PYTHON_DOWNLOADS=never UV_HTTP_TIMEOUT=300
    export HF_HOME="$root/state/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
    export HF_HUB_CACHE="$HF_HOME/hub" HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
    export SGLANG_DIFFUSION_CACHE_ROOT="$root/state/diffusion"
    "$base" -I -B -c 'import sys; assert sys.version_info[:2] == (3,12)'
    revision=$(git rev-parse HEAD)
    select_device
    physical=$(board)
    [[ $physical == "$device, NVIDIA H100 80GB HBM3, "* ]] || die 'not an H100 80GB HBM3'
    printf '%s\n' "$physical" > "$root/state/board"
    compare="$HQ_PROBE_PATH/hq_compare.py"
    [[ -f $compare && -f $HQ_ENDPOINTS_PY ]] || die 'missing trace comparator or parent endpoints.py'
    phase=setup-A
    setup A > "$root/state/setup-A.log" 2>&1
    phase=seed
    "$root/state/venv-A/bin/python" -I -B "$here/support.py" seed > "$root/state/seed.log" 2>&1
    phase=A
    arm A A A
    phase=setup-B
    setup B > "$root/state/setup-B.log" 2>&1
    phase=B
    arm B B B
    phase=plan
    selector=$("$base" -I -B "$compare" plan "$root")
    [[ $selector =~ ^[[:alnum:]_.-]+$ ]] || die 'invalid replay selector'
    phase=B-replay
    arm B-replay B BB
    phase=gates
    gates
}

gates() {
    tensor_rc=0; media_rc=0
    "$base" -I -B "$compare" gate-bb "$root" || tensor_rc=$?
    "$root/state/venv-B/bin/python" -B "$HQ_ENDPOINTS_PY" "$root" || media_rc=$?
    (( tensor_rc == 0 && media_rc == 0 )) || die "BB trace gate=$tensor_rc; A/B/BB endpoint oracle=$media_rc"
    eligible=$("$base" -I -B -c 'import json,sys; e=json.load(open(sys.argv[1]))["crossover_eligible"]; assert type(e) is bool; print(int(e))' "$root/report/plan.json")
    if [[ $eligible == 1 ]]; then
        phase=A-from-B
        arm A-from-B A AB
        phase=cross
        "$base" -I -B "$compare" cross "$root"
    fi
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    case $#:${1-} in 0:) main ;; 1:--private) private_run ;; *) die 'run.sh takes no arguments' ;; esac
fi
