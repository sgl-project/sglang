#!/bin/bash
# Opt-in UID1001 bootstrap for the existing pinned public ARM64 image.
# Requires writable Actions files, private generated state and a read-only Hub cache.
# Uses the current installer, current dependencies and native ARM64 artifacts.
set -euo pipefail

ROOTLESS_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOTLESS_REPO_ROOT="$(cd "${ROOTLESS_SCRIPT_DIR}/../../.." && pwd)"
cd "$ROOTLESS_REPO_ROOT"
: "${GITHUB_ENV:?Missing writable Actions environment file}"
: "${GITHUB_PATH:?Missing writable Actions path file}"
test "$(id -u)" -eq 1001
test "$(uname -s)" = Linux && test "$(uname -m)" = aarch64
test -w "$ROOTLESS_REPO_ROOT" && test -w "$ROOTLESS_REPO_ROOT/python"
test -f "$GITHUB_ENV" && test -w "$GITHUB_ENV"
test -f "$GITHUB_PATH" && test -w "$GITHUB_PATH"
if command -v sudo >/dev/null 2>&1 && sudo -n true >/dev/null 2>&1; then
    echo "ERROR: rootless GB300 CI must not have passwordless sudo"
    exit 1
fi
for tool in python3 git curl protoc cc cmake pkg-config ffmpeg flock nvidia-smi; do
    command -v "$tool" || { echo "ERROR: missing image prerequisite: $tool"; exit 1; }
done
protoc --version
ldconfig -p | grep 'libgdrapi\.so' >/dev/null
# Reuse the image environment in this ephemeral job container.
export SGLANG_CI_VENV_PATH=/opt/sglang-ci-py3.12
test -f "$SGLANG_CI_VENV_PATH/.install-complete"
test -w "$SGLANG_CI_VENV_PATH"
# shellcheck disable=SC1091
source "$SGLANG_CI_VENV_PATH/bin/activate"
python3 -c 'import ensurepip, os, pathlib, sys, venv; p = pathlib.Path("/opt/sglang-ci-py3.12"); assert pathlib.Path(sys.prefix).resolve() == p and p.stat().st_uid == os.getuid() == 1001'
printf 'SGLANG_CI_VENV_PATH=%s\n' "$SGLANG_CI_VENV_PATH" >> "$GITHUB_ENV"

SGLANG_CI_ROOTLESS_WORK_ROOT="$(mktemp -d /tmp/sglang-rootless.XXXXXX)"
export SGLANG_CI_ROOTLESS_WORK_ROOT
# Persist the one job-owned path even when environment preparation fails.
printf 'SGLANG_CI_ROOTLESS_WORK_ROOT=%s\n' "$SGLANG_CI_ROOTLESS_WORK_ROOT" >> "$GITHUB_ENV"
python3 "$ROOTLESS_SCRIPT_DIR/rootless_runtime_contract.py" prepare \
    --work-root "$SGLANG_CI_ROOTLESS_WORK_ROOT"
# shellcheck disable=SC1091
source "$SGLANG_CI_ROOTLESS_WORK_ROOT/env.sh"

# Install the checkout into the image environment, never a user/global pip target.
unset PIP_TARGET PIP_PREFIX PIP_USER PYTHONUSERBASE PYTHONHOME PYTHONPATH SGLANG_CI_IMAGE_BUILD
export PYTHONNOUSERSITE=1
printf '%s\n' 'PYTHONNOUSERSITE=1' 'PIP_TARGET=' 'PIP_PREFIX=' 'PIP_USER=' \
    'PYTHONUSERBASE=' 'PYTHONHOME=' 'PYTHONPATH=' 'SGLANG_CI_IMAGE_BUILD=' >> "$GITHUB_ENV"
test "${SGLANG_BUILD_RUST_EXTS:-}" = none
test "${SGLANG_RUST_BUILD_MODE:-}" = never
python3 "$ROOTLESS_SCRIPT_DIR/rootless_runtime_contract.py" rust-artifacts \
    --output "$SGLANG_CI_ROOTLESS_WORK_ROOT/rust-artifacts-delivered.json"
bash "$ROOTLESS_SCRIPT_DIR/ci_install_dependency.sh" "$@"
# shellcheck disable=SC1091
source "$SGLANG_CI_VENV_PATH/bin/activate"
# shellcheck disable=SC1091
source "$SGLANG_CI_VENV_PATH/env.sh"
# Child-shell fallback changes must reach this verifier and subsequent tests.
# Read only these known scalar exports, never source the Actions command file.
for name in SGLANG_BUILD_RUST_EXTS SGLANG_RUST_BUILD_MODE RUSTUP_TOOLCHAIN; do
    if grep -q "^${name}=" "$GITHUB_ENV"; then
        value="$(sed -n "s/^${name}=//p" "$GITHUB_ENV" | tail -n 1)"
        export "$name=$value"
        printf 'export %s=%q\n' "$name" "$value" >> "$SGLANG_CI_VENV_PATH/env.sh"
    fi
done
test "$SGLANG_BUILD_RUST_EXTS" = none
test "$SGLANG_RUST_BUILD_MODE" = never
python3 - <<'PYTHON'
import importlib
import importlib.metadata
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import sglang
import torch
from huggingface_hub import constants as hub_constants
from sglang.srt.environ import envs

venv = Path(os.environ["SGLANG_CI_VENV_PATH"]).resolve()
assert Path(sys.prefix).resolve() == venv
assert venv.stat().st_uid == os.getuid() == 1001
source = (Path.cwd() / "python/sglang").resolve()
assert Path(sglang.__file__).resolve().is_relative_to(source)
assert torch.cuda.is_available() and torch.cuda.device_count() == 4
hub = Path(os.environ["HF_HUB_CACHE"]).resolve(strict=True)
assert Path(hub_constants.HF_HUB_CACHE).resolve(strict=True) == hub
assert hub_constants.HF_HUB_OFFLINE
assert envs.SGLANG_HF_CACHE_READ_ONLY.get()
assert hub == Path(os.environ["SGLANG_CI_SHARED_HUB_CACHE"]).resolve(strict=True)
assert os.statvfs(hub).f_flag & os.ST_RDONLY
# Successful imports in this ARM64 Python validate actual load compatibility;
# path and byte checks prevent installation from substituting other modules.
sys.path.insert(0, str(Path.cwd() / "scripts/ci/cuda"))
from rootless_runtime_contract import NATIVE_RUST_MODULES, verify_imported_rust_artifacts

modules = {}
for name in NATIVE_RUST_MODULES:
    loaded = Path(importlib.import_module(name).__file__).resolve()
    assert loaded.is_relative_to(source), (name, loaded, source)
    modules[name] = str(loaded)
delivered = json.loads((Path(os.environ["SGLANG_CI_ROOTLESS_WORK_ROOT"]) / "rust-artifacts-delivered.json").read_text())
verified_artifacts = verify_imported_rust_artifacts(delivered, modules)
print("Test Python:", sys.executable)
print("Test SGLang source:", sglang.__file__)
print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)
topology = json.loads(subprocess.check_output(
    [sys.executable, "scripts/ci/cuda/probe_gb300_capabilities.py", "topology"], text=True
))
print("Topology prerequisites (native suite validates fabric/NUMA behavior):", topology)
source_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
router = Path(os.environ["SGLANG_TEST_PD_ROUTER_BINARY"]).resolve(strict=True)
assert router.is_relative_to(Path.cwd().resolve()) and router.is_file()
router_digest = hashlib.sha256()
with router.open("rb") as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        router_digest.update(chunk)
provenance = {
    "source_sha": source_sha,
    "image": os.environ["SGLANG_CI_CONTAINER_IMAGE"],
    "rust_artifact": os.environ.get("SGLANG_CI_RUST_ARTIFACT", ""),
    "rust_artifact_download_outcome": os.environ.get("SGLANG_CI_RUST_ARTIFACT_OUTCOME", "not provided"),
    "rust_build_mode": os.environ.get("SGLANG_RUST_BUILD_MODE"),
    "router_artifact": os.environ.get("SGLANG_CI_ROUTER_ARTIFACT"),
    "router_artifact_download_outcome": os.environ.get("SGLANG_CI_ROUTER_ARTIFACT_OUTCOME"),
    "router_binary": str(router),
    "router_sha256": router_digest.hexdigest(),
    "rust_build_exts": os.environ.get("SGLANG_BUILD_RUST_EXTS"),
    "rust_modules": modules,
    "rust_delivered_artifacts": verified_artifacts,
    "rust_imported_bytes_match_delivered": True,
    "uid": os.getuid(),
    "architecture": platform.machine(),
    "python": sys.version,
    "python_executable": sys.executable,
    "python_extension_suffix": sysconfig.get_config_var("EXT_SUFFIX"),
    "venv": str(venv),
    "sglang_import": str(Path(sglang.__file__).resolve()),
    "torch_version": torch.__version__,
    "cuda_version": torch.version.cuda,
    "visible_gpus": torch.cuda.device_count(),
    "topology_prerequisites": topology,
    "cache_strategy": "inherited read-only Hub plus private generated state; native model IDs and revision defaults retained",
    "hf_hub_cache_read_only": True,
    "hf_hub_offline": hub_constants.HF_HUB_OFFLINE,
    "final_environment_versions": {name: importlib.metadata.version(name) for name in ("huggingface_hub", "transformers", "tokenizers", "torch", "safetensors")},
    "native_tmp_namespace_contract": "Job-private /tmp is required and must be supplied by the platform; this bootstrap does not prove or provision it",
    "hf_home": os.environ["HF_HOME"],
    "hf_hub_cache": str(hub),
    "temporary_directory": os.environ["TMPDIR"],
    "private_storage_free_bytes_before_suite": shutil.disk_usage(os.environ["SGLANG_CI_ROOTLESS_WORK_ROOT"]).free,
    "private_work_root": os.environ["SGLANG_CI_ROOTLESS_WORK_ROOT"],
}
Path("test/nvidia-gb300-native-provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
with Path(os.environ["GITHUB_ENV"]).open("a") as stream:
    stream.write(f"SGLANG_CI_TEST_SOURCE_SHA={source_sha}\n")
PYTHON
python3 "$ROOTLESS_SCRIPT_DIR/probe_gb300_capabilities.py" python
python3 "$ROOTLESS_SCRIPT_DIR/probe_gb300_capabilities.py" media
