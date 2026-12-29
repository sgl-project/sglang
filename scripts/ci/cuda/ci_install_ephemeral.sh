# shellcheck shell=bash
# Sourced by ci_install_dependency.sh. Only single-job deployments with a
# fresh writable image layer per job should set SGLANG_CI_EPHEMERAL=1.

image_fingerprint() {
    python3 -I - "$CU_VERSION" "$IS_BLACKWELL" "$ARCH" "$OPTIONAL_DEPS" <<'PYTHON'
import hashlib
from pathlib import Path
import sys

digest = hashlib.sha256()
for path in (
    "python/pyproject.toml",
    "python/setup.py",
    "python/sglang/kernels/aot/pyproject.toml",
    "scripts/ci/cuda/ci_install_dependency.sh",
    "scripts/ci/cuda/ci_install_ephemeral.sh",
    "scripts/ci/cuda/ci_download_flashinfer_jit_cache.sh",
    "scripts/ci/cuda/ci_check_flashinfer_jit_cache.sh",
):
    digest.update(hashlib.sha256(Path(path).read_bytes()).digest())
for line in Path("docker/Dockerfile").read_bytes().splitlines():
    if line.startswith(b"ARG MSA_COMMIT="):
        digest.update(line)
digest.update(repr(sys.argv[1:]).encode())
print(digest.hexdigest())
PYTHON
}

ephemeral_image_matches() {
    local venv="/opt/sglang-ci-py${CI_PYTHON_VER}" expected
    [ "${SGLANG_CI_IMAGE_BUILD:-0}" != 1 ] || return 1
    [ "$USE_VENV" = 0 ] || return 1
    [ "${CUSTOM_BUILD_SGL_KERNEL:-}" != true ] || return 1
    [ "${SGLANG_BUILD_RUST_EXTS:-}" = none ] || return 1
    [ -f "$venv/.install-complete" ] && [ -s "$venv/.image-dependencies" ] || return 1
    command -v uv >/dev/null || return 1
    expected=$(image_fingerprint) || return 1
    [ "$expected" = "$(<"$venv/.image-dependencies")" ]
}

install_ephemeral_checkout() {
    echo "Using prebuilt CUDA dependencies for this ephemeral job"
    configure_uv_pip
    install_checkout --no-deps --reinstall-package sglang
    install_sglang_kernel
    setup_ld_library_path
    set_diffusion_cache_root
    bash "${SCRIPT_DIR}/ci_check_flashinfer_jit_cache.sh"
    verify_imports
}
