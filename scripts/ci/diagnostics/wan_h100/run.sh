#!/usr/bin/env bash
# This branch runs exactly one diagnostic, outside the PR test suite.
set -euo pipefail
umask 077

repo=$(pwd -P)
here="$repo/scripts/ci/diagnostics/hq_h100"
diag="$repo/scripts/ci/diagnostics/wan_h100"
root=${WAN_ROOT:?}
base=/opt/sglang-ci-py3.12/bin/python

if [[ ${1-} != --private ]]; then
    [[ $root == "$(realpath -e "${RUNNER_TEMP:?}")/wan720-${GITHUB_RUN_ID:?}-"* && ! -L $root &&
       -O $root && "$(stat -c %a "$root")" == 700 && -d $root/report && ! -e $root/state ]]
    mkdir -m 700 -p "$root/state/work" "$root/state/home" "$root/state/tmp" "$root/arms"
    uv=$(command -v uv || true)
    [[ -x $uv ]] || uv=/opt/sglang-ci-py3.12/bin/uv
    [[ -x $uv && -x $base ]]
    hub=${HF_HUB_CACHE:-${HUGGINGFACE_HUB_CACHE:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub}}
    exec timeout --signal=TERM --kill-after=30s 108m env -i \
        PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 \
        WAN_ROOT="$root" WAN_SHARED_HUB="$hub" WAN_MASK="${CUDA_VISIBLE_DEVICES-}" HQ_UV="$uv" \
        HOME="$root/state/home" TMPDIR="$root/state/tmp" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
        bash "$diag/run.sh" --private
fi

# Only borrow the known historical wheel installer. It always creates a fresh
# --python-specific venv, and never activates/modifies either runner environment.
source "$here/run.sh"
export XDG_CACHE_HOME="$root/state/cache" UV_CACHE_DIR="$root/state/uv" UV_LINK_MODE=copy
export UV_PYTHON_DOWNLOADS=never UV_HTTP_TIMEOUT=300 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_CACHE_PATH="$root/preflight"
if [[ -n $WAN_MASK ]]; then export CUDA_VISIBLE_DEVICES="$WAN_MASK"; fi
phase=preflight
trap 'rc=$?; "$base" -I -B "$diag/record.py" status "$root" "$phase" "$rc" || true' EXIT
"$base" -I -B "$diag/record.py" devices "$root"
WAN_UUIDS=$(<"$root/preflight/uuids")
CUDA_VISIBLE_DEVICES=$(<"$root/preflight/ordinals")
export WAN_UUIDS CUDA_VISIBLE_DEVICES
node='sglang/multimodal_gen/test/server/test_server_2_gpu.py::TestDiffusionServerTwoGpu::test_diffusion_generation[wan2_1_i2v_14b_720P_2gpu]'

capture() (
    set -euo pipefail
    local arm=$1 side=$2
    local work="$root/arms/$arm" venv="$root/state/venv-$side"
    local py="$venv/bin/python" rc=0
    mkdir -m 700 -p "$work/tmp" "$work/home"
    export WAN_ARM="$arm" VIRTUAL_ENV="$venv" PATH="$venv/bin:$PATH"
    export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
    export HF_HOME="$work/hf" HF_HUB_CACHE="$work/hf/hub" HUGGINGFACE_HUB_CACHE="$work/hf/hub"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SGLANG_DIFFUSION_CACHE_ROOT="$work/diffusion"
    export TORCHINDUCTOR_CACHE_DIR="$work/inductor" TRITON_CACHE_DIR="$work/triton"
    export FLASHINFER_WORKSPACE_BASE="$work/flashinfer" CUDA_CACHE_PATH="$work/cuda" SGLANG_CACHE_DIR="$work/sglang"
    export SGLANG_IS_IN_CI=true CI=true SGLANG_RUST_BUILD_MODE=never SGLANG_BUILD_RUST_EXTS=none
    export SGLANG_DIFFUSION_ARTIFACT_DIR="$work/artifacts" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
    export PYTHONPATH="$repo/python:$diag"
    "$py" -I -B "$diag/provision.py" arm-cache "$root" "$arm"
    "$py" -B "$diag/provision.py" verify "$root" "$arm"
    export PYTHONPATH="$diag/probe:$PYTHONPATH"
    cd "$work"
    timeout --signal=TERM --kill-after=20s 22m "$py" -m pytest -q -s -p no:cacheprovider -p wan_endpoint \
        --junitxml="$work/junit.xml" "$repo/python/$node" > "$work/pytest.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$work/exit"
    "$py" -I -B "$diag/record.py" arm "$root" "$arm" "$rc"
)

phase=setup-B
setup B > "$root/state/setup-B.log" 2>&1
phase=seed
"$root/state/venv-B/bin/python" -I -B "$diag/provision.py" seed "$root" "$WAN_SHARED_HUB" > "$root/state/seed.log" 2>&1
phase=B
capture B B
phase=setup-A
setup A > "$root/state/setup-A.log" 2>&1
phase=A
capture A A
phase=controls
"$base" -I -B "$diag/record.py" controls "$root"
phase=D
capture D A
phase=compare
"$root/state/venv-B/bin/python" -I -B "$diag/record.py" compare "$root"
phase=finished
