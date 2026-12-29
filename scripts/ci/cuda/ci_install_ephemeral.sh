#!/bin/bash
# Single-job Blackwell pods set SGLANG_CI_EPHEMERAL=1 and pin
# SGLANG_CI_IMAGE_REVISION to the image's org.opencontainers.image.revision.
# For a targeted smoke run, pass that revision directly to this script.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    export SGLANG_CI_EPHEMERAL=1
    export SGLANG_CI_IMAGE_REVISION="${1:?expected image source commit}"
    shift
    exec bash "$(dirname "$0")/ci_install_dependency.sh" "$@"
fi

image_dependencies_match() {
    local revision=${SGLANG_CI_IMAGE_REVISION:-}
    [[ "$revision" =~ ^[0-9a-f]{40}$ ]] || return 1
    # Actions normally checks out only one commit. Read the pinned sources as
    # data, without fetching history or executing code from the image revision.
    python3 -I - "$revision" <<'PYTHON'
import concurrent.futures
from pathlib import Path
import re
import subprocess
import sys

revision = sys.argv[1]
local = subprocess.run(["git", "cat-file", "-e", revision + "^{commit}"],
                       stderr=subprocess.DEVNULL).returncode == 0

def inputs(path, data):
    if path == "docker/Dockerfile":
        return re.findall(rb"^ARG MSA_COMMIT=.*$", data, re.M)
    if path.endswith("/ci_install_dependency.sh"):
        # Also check pins outside pyproject, independently of changes to
        # bootstrap, host cleanup and the checkout dispatch itself.
        return re.findall(rb"^    local gdrcopy_version=.*$", data, re.M) + re.findall(
            rb"^(?:install_apt_packages|install_pytorch_stack|"
            rb"install_extra_deps|install_msa|install_nccl|install_flashinfer_cubin|"
            rb"download_flashinfer_cache|install_sglang_kernel)\(\) \{.*?^\}",
            data, re.M | re.S,
        )
    return data

def matches(path):
    if local:
        cmd = ["git", "show", f"{revision}:{path}"]
    else:
        cmd = ["curl", "-fsS", "--max-time", "15",
               f"https://raw.githubusercontent.com/sgl-project/sglang/{revision}/{path}"]
    try:
        expected = inputs(path, subprocess.check_output(cmd))
        if expected and expected == inputs(path, Path(path).read_bytes()):
            return True
    except (OSError, subprocess.CalledProcessError):
        pass
    print(f"Changed or unavailable image dependency input: {path}", file=sys.stderr)
    return False

with concurrent.futures.ThreadPoolExecutor() as pool:
    sys.exit(0 if all(pool.map(matches, (
        "python/pyproject.toml",
        "python/setup.py",
        "python/sglang/kernels/aot/pyproject.toml",
        "docker/Dockerfile",
        "scripts/ci/cuda/ci_install_dependency.sh",
        "scripts/ci/cuda/ci_download_flashinfer_jit_cache.sh",
        "scripts/ci/cuda/ci_check_flashinfer_jit_cache.sh",
    ))) else 1)
PYTHON
}

ephemeral_image_matches() {
    [ "${SGLANG_CI_IMAGE_BUILD:-0}" != 1 ] || return 1
    [ "$USE_VENV" = 0 ] && [ -z "$OPTIONAL_DEPS" ] || return 1
    [ "$CU_VERSION" = cu134 ] && [ "$IS_BLACKWELL" = 1 ] || return 1
    [ "${CUSTOM_BUILD_SGL_KERNEL:-}" != true ] || return 1
    [ "${SGLANG_BUILD_RUST_EXTS:-}" = none ] || return 1
    [ -f "/opt/sglang-ci-py${CI_PYTHON_VER}/.install-complete" ] || return 1
    command -v uv >/dev/null || return 1
    image_dependencies_match
}

install_ephemeral_checkout() {
    echo "Using prebuilt CUDA dependencies for this ephemeral job"
    configure_uv_pip
    # --no-deps alone still builds in an isolated environment that pulls
    # torch again. Use the image's torch and add only missing build tools.
    local missing
    missing=$(python3 -I - <<'PYTHON'
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import tomllib

from packaging.requirements import Requirement

for spec in tomllib.loads(Path("python/pyproject.toml").read_text())["build-system"]["requires"]:
    req = Requirement(spec)
    if req.marker and not req.marker.evaluate():
        continue
    try:
        if version(req.name) in req.specifier:
            continue
    except PackageNotFoundError:
        pass
    if req.name == "torch":
        raise SystemExit(f"CI image does not satisfy build requirement {spec}")
    print(spec)
PYTHON
    )
    if [ -n "$missing" ]; then
        $PIP_CMD install -r - $PIP_INSTALL_SUFFIX <<< "$missing"
    fi
    install_checkout --no-deps --no-build-isolation --reinstall-package sglang
    install_sglang_kernel
    setup_ld_library_path
    set_diffusion_cache_root
    bash "${SCRIPT_DIR}/ci_check_flashinfer_jit_cache.sh"
    verify_imports
}
