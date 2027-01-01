#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

phase=${1:?Usage: build_and_test.sh build|test}
invalid() { printf 'Invalid %s\n' "$1" >&2; exit 2; }
[[ $phase == build || $phase == test ]] || invalid "phase: $phase"
: "${PPU_CI_ARTIFACT_DIR:?}" "${PPU_CI_WHEEL_DIR:?}" "${PPU_CI_SOURCE_SHA:?}"
mkdir -p "$PPU_CI_ARTIFACT_DIR"
artifacts=$(realpath "$PPU_CI_ARTIFACT_DIR")
wheel_dir=$(realpath "$PPU_CI_WHEEL_DIR")
exec > >(tee "$artifacts/$phase.log") 2>&1
repo=$(realpath "$(dirname "${BASH_SOURCE[0]}")/../../..")
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 SGLANG_TEST_MAX_RETRY=0 SGLANG_IS_IN_CI=1

if [[ $phase == build ]]; then
    [[ "$(git -C "$repo" rev-parse HEAD)" == "$PPU_CI_SOURCE_SHA" ]] || invalid 'source checkout SHA'
    : "${PPU_SDK:?}"
    sdk_root=$(realpath "$PPU_SDK")
    set +u
    # shellcheck source=/dev/null
    source "$sdk_root/envsetup.sh" ppu
    set -u
    export PPU_SDK="$sdk_root" PPU_HOME="$sdk_root" CUDA_HOME="$sdk_root" CUDA_PATH="$sdk_root"
    export PATH="$sdk_root/bin:$PATH" LD_LIBRARY_PATH="$sdk_root/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export LIBRARY_PATH="$sdk_root/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
    unset TORCH_CUDA_ARCH_LIST SGL_KERNEL_SKIP_SAILIFY SGL_KERNEL_SKIP_THIRD_PARTY
    export PYTORCH_SAIL_ARCH="${PYTORCH_SAIL_ARCH:-ppu_10;ppu_15}" SGL_KERNEL_USE_SAILIFY=1
    export MAX_JOBS="${MAX_JOBS:-8}" SGL_KERNEL_COMPILE_THREADS="${SGL_KERNEL_COMPILE_THREADS:-8}"
    python3 - <<'PY'
import torch
from torch.utils.cpp_extension import _get_cuda_arch_flags

assert getattr(torch.version, "sail", None), "Expected a SAIL Torch build"
flags = _get_cuda_arch_flags()
assert any(flag.startswith("--gpu-architecture=ppu_") for flag in flags), flags
assert not any("gencode" in flag for flag in flags), flags
PY
    hgcc --version
    python3 -m pip install --index-url https://pypi.org/simple \
        'setuptools>=75' 'setuptools-scm>=8' 'setuptools-rust>=1.10' wheel build ninja
    python3 -m pip wheel --no-deps --no-build-isolation --wheel-dir "$wheel_dir" \
        git+https://github.com/t-head/sailify.git@f401ecae76d7b4991d44920bde9edaac7e655fd8
    python3 -m pip wheel --no-deps --no-build-isolation --wheel-dir "$wheel_dir" \
        "git+https://github.com/triton-lang/triton.git@c69c3a9544a8d3d4061848fed4e94e43770f9b10#subdirectory=python/triton_kernels"
    python3 -m pip wheel --index-url https://pypi.org/simple --no-deps --no-build-isolation \
        --wheel-dir "$wheel_dir" \
        'blake3>=1.0.0' 'meteorjson>=3.13.0,<4' sgl-eval==0.1.2 math-verify==0.9.0 latex2sympy2-extended==1.11.0 \
        antlr4-python3-runtime==4.9.3 editdistance==0.8.1
    python3 -m pip wheel --index-url https://pypi.org/simple --no-build-isolation \
        --wheel-dir "$wheel_dir" pytest
    python3 -m pip install --no-deps --force-reinstall "$wheel_dir"/sailify-*.whl

    work=$(mktemp -d)
    trap 'rm -rf "$work"' EXIT
    mkdir "$work/source"
    git -C "$repo" archive "$PPU_CI_SOURCE_SHA" | tar -C "$work/source" -xf -
    cp "$work/source/python/pyproject_other.toml" "$work/source/python/pyproject.toml"
    export SGLANG_BUILD_RUST_EXTS=none
    python3 -m build --wheel --no-isolation --outdir "$wheel_dir" "$work/source/python"
    cd "$work/source/python/sglang/kernels/aot"
    mv pyproject.toml pyproject_upstream.toml
    cp pyproject_sail.toml pyproject.toml
    python3 setup_sail.py bdist_wheel --dist-dir "$wheel_dir"
    printf '%s\n' "$PPU_CI_SOURCE_SHA" > "$wheel_dir/source-sha.txt"
    exit 0
fi

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
HOME=$(mktemp -d)
export HOME HF_HOME="$HOME/hf-cache" HF_MODULES_CACHE="$HOME/hf-cache/modules"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
finalize() {
    local code=$?
    trap - EXIT
    set +e
    if [[ -n "${HOST_UID:-}" && -n "${HOST_GID:-}" ]]; then
        if ! chown -hR "$HOST_UID:$HOST_GID" "$artifacts" ${PPU_CI_JIT_CACHE_CONTAINER_DIR:+"$PPU_CI_JIT_CACHE_CONTAINER_DIR"}; then
            (( code )) || code=1
        fi
    fi
    printf '%s\n' "$code" > "$artifacts/exit-code.txt"
    if [[ -n "${HOST_UID:-}" && -n "${HOST_GID:-}" ]]; then
        chown "$HOST_UID:$HOST_GID" "$artifacts/exit-code.txt" 2>/dev/null || true
    fi
    rm -rf "$HOME"
    exit "$code"
}
trap finalize EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
[[ "$(<"$wheel_dir/source-sha.txt")" == "$PPU_CI_SOURCE_SHA" ]] || invalid 'wheel source SHA'
: "${PPU_CI_HF_HUB_DIR:?}" "${PPU_CI_EVAL_CACHE:?}"
export HF_HUB_CACHE="$PPU_CI_HF_HUB_DIR"
if [[ -n "${PPU_CI_JIT_CACHE_CONTAINER_DIR:-}" ]]; then
    cache=$PPU_CI_JIT_CACHE_CONTAINER_DIR
    export SGLANG_CACHE_DIR="$cache/sglang-cache" SGLANG_JIT_CACHE_DIR="$cache/jit" SGLANG_DG_CACHE_DIR="$cache/sglang"
    export DG_JIT_CACHE_DIR="$cache/deepgemm" DG_CACHE_DIR="$cache/deepgemm" TRITON_CACHE_DIR="$cache/triton"
    export TORCHINDUCTOR_CACHE_DIR="$SGLANG_CACHE_DIR/inductor" FLASHINFER_WORKSPACE_BASE="$SGLANG_CACHE_DIR"
    mkdir -p "$SGLANG_CACHE_DIR" "$SGLANG_JIT_CACHE_DIR" "$SGLANG_DG_CACHE_DIR" "$DG_JIT_CACHE_DIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
fi
export UMD_ENABLE_COREDUMP_ON_EXCEPTION=1 UMD_ENABLE_LIGHTWEIGHT_COREDUMP=1
mkdir -p "$artifacts/eval-results" "$HOME/.cache/sgl_eval/mmlu"
ln -s "$artifacts/eval-results" "$HOME/.sgl_eval"
cp "$PPU_CI_EVAL_CACHE/mmlu/test.jsonl" "$HOME/.cache/sgl_eval/mmlu/test.jsonl"
echo "2182319e74add5855b87c4abf4136310b900f8d2772460054681feadb7f2c52f  $HOME/.cache/sgl_eval/mmlu/test.jsonl" | sha256sum -c -
if [[ -f "$PPU_CI_EVAL_CACHE/mmlu/test.jsonl.sha256" ]]; then
    cp "$PPU_CI_EVAL_CACHE/mmlu/test.jsonl.sha256" "$HOME/.cache/sgl_eval/mmlu/"
fi

# Record name==version even for direct-URL platform wheels and SAIL aliases.
PLATFORM_REGEX='^(torch|torchvision|torchaudio|torchao|torch[-_]memory[-_]saver|triton|deep[-_]gemm|deep[-_]ep|flash[-_]attn|flash[-_]attn[-_]3|flash[-_]attn[-_]4|flash[-_]mla|flashinfer[-_]python|nvidia[-_].*|cuda[-_].*|.*[-_]for[-_]sail)=='
python3 -m pip list --format=freeze | sort > "$artifacts/pip-freeze-before.txt"
grep -iE "$PLATFORM_REGEX" "$artifacts/pip-freeze-before.txt" > "$artifacts/platform-pins.txt" || true
grep -iq '^torch==' "$artifacts/platform-pins.txt"
python3 -m pip uninstall -y sgl-kernel sglang-kernel sglang || true
shopt -s nullglob
wheels=("$wheel_dir"/*.whl)
shopt -u nullglob
(( ${#wheels[@]} > 0 )) || invalid 'empty wheel directory'
python3 -m pip install --no-index --no-deps --force-reinstall "${wheels[@]}"
python3 -m pip list --format=freeze | sort > "$artifacts/pip-freeze-after.txt"
grep -iE "$PLATFORM_REGEX" "$artifacts/pip-freeze-after.txt" > "$artifacts/platform-pins-after.txt" || true
diff -u "$artifacts/platform-pins.txt" "$artifacts/platform-pins-after.txt"
printf '=== Platform dependency snapshot ===\n'
cat "$artifacts/platform-pins-after.txt"

python3 - <<'PY'
import blake3

# SGLang sets the server's JIT cache paths before FlashInfer picks its workspace.
from sglang.srt.platforms import current_platform
from sglang.srt.utils import is_sail

import flashinfer.sampling as sampling
import flashinfer.topk as topk
import meteorjson
import pytest
import sailify
import sgl_kernel
import torch
import triton_kernels
from sgl_eval.registry import get

assert torch.cuda.device_count() == 1, "Expected a single visible PPU"
assert current_platform.is_sail() and is_sail(), "Expected SAIL"
print(
    "Runtime device:",
    torch.cuda.get_device_name(0),
    "SM:",
    torch.cuda.get_device_capability(0),
    "Torch:",
    torch.__version__,
    "PPU:",
    getattr(torch.version, "ppu", None),
)
_ = blake3.blake3
_ = meteorjson.dumps({"ok": True})
_ = pytest.__version__
_ = sgl_kernel.common_ops
assert get("mmlu").name == "mmlu"
# The first sampling request must not spend its timeout compiling a cold module.
sampling.get_sampling_module()
topk.get_topk_module()
PY

suite=${PPU_CI_SUITE:-"extra-test-1-gpu-ppu"}
timeout=${PPU_CI_TIMEOUT_PER_FILE:-1200}
[[ $suite =~ [^[:space:]] ]] || invalid PPU_CI_SUITE
[[ $timeout =~ ^0*[1-9][0-9]*$ ]] || invalid PPU_CI_TIMEOUT_PER_FILE
suite_args=(--hw ppu --suite "$suite" --timeout-per-file "$timeout")
case ${PPU_CI_NIGHTLY:-0} in 0) ;; 1) suite_args+=(--nightly);; *) invalid PPU_CI_NIGHTLY;; esac
case ${PPU_CI_CONTINUE_ON_ERROR:-0} in 0) ;; 1) suite_args+=(--continue-on-error);; *) invalid PPU_CI_CONTINUE_ON_ERROR;; esac
cd "$artifacts"
python3 "$repo/test/run_suite.py" "${suite_args[@]}" 2>&1 | tee "$artifacts/sanity.log"
awk '/^Test Summary: [0-9]+\/[0-9]+ passed$/ {
    split($3, counts, "/"); summaries++; ok = counts[2] > 0 && counts[1] == counts[2]
} END { exit !(summaries == 1 && ok) }' "$artifacts/sanity.log" || invalid 'sanity summary: expected one non-empty, fully passing suite'
