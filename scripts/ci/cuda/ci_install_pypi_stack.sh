#!/usr/bin/env bash
# Install SGLang the way a user does with plain pip from PyPI: no extra index, so
# torch is PyPI's default torch 2.15 Linux build (CUDA 13.2) and the kernel
# packages are whatever PyPI carries. CI otherwise installs the CUDA 13.4 stack
# (scripts/ci/cuda/ci_install_dependency.sh). For rerun-test.yml's install_script.
#
# Set KERNEL_WHEELS_DIR to a directory of kernel wheels to install over PyPI's
# (e.g. the PyPI artifacts of validation_only release runs).
#
# --editable installs the checkout with `pip install -e`, the way a developer
# does; plain pip ignores [tool.uv.sources], so it also gets PyPI's torch.
set -euxo pipefail

editable=()
if [ "${1:-}" = "--editable" ]; then
    editable=(-e)
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO_ROOT}"

venv="${RUNNER_TEMP:?missing Actions runner temp directory}/pypi-stack-venv"
rm -rf "${venv}"
python3 -m pip install --quiet --upgrade uv
uv_bin="$(dirname "$(python3 -c 'import uv; print(uv.find_uv_bin())')")"
"${uv_bin}/uv" venv "${venv}" --python 3.12 --python-preference only-managed --seed
export PATH="${venv}/bin:${PATH}"
export VIRTUAL_ENV="${venv}"
if [ -n "${GITHUB_PATH:-}" ]; then
    echo "${venv}/bin" >> "${GITHUB_PATH}"
    echo "VIRTUAL_ENV=${venv}" >> "${GITHUB_ENV}"
fi

# download-rust-ext sets this when the prebuilt extensions are in the checkout;
# otherwise installing the checkout builds them with cargo.
if [ "${SGLANG_BUILD_RUST_EXTS:-}" != "none" ]; then
    bash scripts/ci/utils/install_rust_protoc.sh
    export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:${PATH}"
fi

python3 -m pip install --upgrade pip
python3 -m pip install "${editable[@]}" "./python[test]"
if [ -n "${KERNEL_WHEELS_DIR:-}" ]; then
    python3 -m pip install "${KERNEL_WHEELS_DIR}"/*.whl --force-reinstall --no-deps
fi

python3 - <<'PY'
import importlib.metadata as md

import torch

print("torch:", torch.__version__, "CUDA:", torch.version.cuda)
assert torch.version.cuda == "13.2", f"expected PyPI's CUDA 13.2 torch, got {torch.version.cuda}"
for dist in ["sglang-kernel", "sgl-deep-gemm", "sgl-deep-ep", "sgl-flash-mla", "sgl-fa3", "flashinfer-python"]:
    try:
        print(f"{dist}=={md.version(dist)}")
    except md.PackageNotFoundError:
        print(f"{dist}: not installed")
PY
