#!/bin/bash
# Install dependencies for CUDA CI jobs.
#
# CU_VERSION (default: cu134) controls PyTorch index URL, FlashInfer JIT cache
# index, and the sglang wheel index. CUDA 13 only.
set -euxo pipefail

# Hugging Face tokens on self-hosted runners come from the runner environment,
# not from GitHub secrets, so GitHub does not mask them. Register them as
# masks so later steps print *** instead. Tracing is off here: with -x on,
# the echo line itself would print the token before GitHub masks it.
{ set +x; } 2>/dev/null
for _hf_token in "${HF_TOKEN:-}" "${HUGGING_FACE_HUB_TOKEN:-}" \
    "$(cat "${HF_HOME:-${HOME}/.cache/huggingface}/token" 2>/dev/null || true)"; do
    if [ -n "${_hf_token}" ]; then
        echo "::add-mask::${_hf_token}"
    fi
done
unset _hf_token
set -x

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
# docker/ci.Dockerfile points this at a fixed path: a job container's HOME changes per job.
CI_CACHE_DIR="${XDG_CACHE_HOME:-${HOME}/.cache}"

# shellcheck source=scripts/ci/utils/git_clone_with_retry.sh
source "${SCRIPT_DIR}/../utils/git_clone_with_retry.sh"

# ---------------------------------------------------------------------------
# Timing helper
# ---------------------------------------------------------------------------
SECONDS=0
_CI_MARK_PREV=${SECONDS}

mark_step_done() {
    local label=$1
    local now=${SECONDS}
    local step=$((now - _CI_MARK_PREV))
    printf '\n[STEP DONE] %s,  step: %ss,  total: %ss,  date: %s\n' \
        "${label}" "${step}" "${now}" "$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    _CI_MARK_PREV=${now}
}

# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

configure_environment() {
    # CU_VERSION controls PyTorch index URL, FlashInfer JIT cache index, and
    # the sglang wheel index. Only CUDA 13 lanes exist; PyTorch 2.15 publishes
    # its CUDA 13.4 wheels on the cu134 index and none on cu130.
    CU_VERSION="${CU_VERSION:-cu134}"
    CU_STRIP="${CU_VERSION#cu}"
    case "${CU_STRIP}" in
        13*) ;;
        *) echo "FATAL: unsupported CU_VERSION=${CU_VERSION}; only CUDA 13 is supported"; exit 1 ;;
    esac

    OPTIONAL_DEPS="${1:-}"
    if [ "$OPTIONAL_DEPS" = "diffusion" ]; then
        export SGLANG_BUILD_RUST_EXTS=none
        export SGLANG_RUST_BUILD_MODE=never
        if [ -n "${GITHUB_ENV:-}" ]; then
            echo "SGLANG_BUILD_RUST_EXTS=none" >> "$GITHUB_ENV"
            echo "SGLANG_RUST_BUILD_MODE=never" >> "$GITHUB_ENV"
        fi
    fi

    # Whether to create a uv venv (set USE_VENV=1). Default: 0.
    USE_VENV="${USE_VENV:-0}"
    echo "USE_VENV=${USE_VENV}"

    # A stale uv only knows the managed Python builds released before it.
    python3 -m pip install --upgrade pip uv
    # Put that uv ahead of any older copy on PATH (runner image, standalone installer).
    UV_BIN_DIR="$(dirname "$(python3 -c 'import uv; print(uv.find_uv_bin())')")"
    export PATH="${UV_BIN_DIR}:${PATH}"
    if [ -n "${GITHUB_PATH:-}" ]; then
        mkdir -p "$(dirname "$GITHUB_PATH")" 2>/dev/null || true
        echo "$UV_BIN_DIR" >> "$GITHUB_PATH" || true
    fi
    uv --version

    # Every job installs into a uv-managed venv, whatever Python the runner image ships.
    # Keep in sync with the python-version matrix in _pr-test-rust-ext-build.yml.
    CI_PYTHON_VER="3.12"

    # Managed builds ship Python.h, which Triton's runtime launcher compiles against.
    # The download comes from github.com, which some pools reach slowly enough to time
    # out this step, so keep the installed build unless it predates os.memfd_create
    # (python-build-standalone before 20260718). --upgrade repoints uv's minor-version
    # link at the latest patch; a kept venv follows it.
    CI_PYTHON_BIN="$(uv python find "$CI_PYTHON_VER" --system --python-preference only-managed 2>/dev/null || true)"
    if [ -z "$CI_PYTHON_BIN" ] || ! "$CI_PYTHON_BIN" -c 'import os; os.memfd_create' 2>/dev/null; then
        uv python install --upgrade "$CI_PYTHON_VER" --python-preference only-managed
    fi

    IMAGE_FINGERPRINT=""
    UV_VENV_COMPLETE_MARKER=""
    if [ "$USE_VENV" = "1" ]; then
        UV_VENV="/tmp/sglang-ci-${GITHUB_RUN_ID:-norun}-${GITHUB_JOB:-nojob}-$$"
        uv venv "$UV_VENV" --python "$CI_PYTHON_VER" --python-preference only-managed --seed
    else
        # Kept across jobs so installs stay incremental and path-keyed JIT caches hit.
        UV_VENV="/opt/sglang-ci-py${CI_PYTHON_VER}"
        # A cancelled install leaves dist-info that later installs treat as satisfied;
        # rebuild unless the last install ran to completion.
        UV_VENV_COMPLETE_MARKER="$UV_VENV/.install-complete"
        if [ ! -f "$UV_VENV_COMPLETE_MARKER" ]; then
            if [ "${SGLANG_CI_ROOTLESS:-0}" = "1" ]; then
                echo "ERROR: rootless CI requires the image's completed environment: $UV_VENV"
                return 1
            fi
            rm -rf "$UV_VENV"
            uv venv "$UV_VENV" --python "$CI_PYTHON_VER" --python-preference only-managed --seed
        fi
        # Only the image build writes a nonempty marker. Consume it even on
        # a mismatch so a later job cannot reuse a modified environment.
        if [ -s "$UV_VENV_COMPLETE_MARKER" ]; then
            IMAGE_FINGERPRINT=$(cat "$UV_VENV_COMPLETE_MARKER")
        fi
        rm -f "$UV_VENV_COMPLETE_MARKER"
    fi

    # shellcheck disable=SC1091
    source "$UV_VENV/bin/activate"
    [ "${VIRTUAL_ENV:-}" = "$UV_VENV" ] || { echo "FATAL: venv activation did not set VIRTUAL_ENV correctly"; exit 1; }
    [ "$(command -v python3)" = "$UV_VENV/bin/python3" ] || { echo "FATAL: python3 still resolves outside venv (got $(command -v python3))"; exit 1; }

    if [ -n "${GITHUB_ENV:-}" ]; then
        # Self-heal: see install_rustup.sh for context on missing _runner_file_commands/.
        mkdir -p "$(dirname "$GITHUB_ENV")" 2>/dev/null || true
        printf 'CU_VERSION=%s\nUSE_VENV=%s\n' "$CU_VERSION" "$USE_VENV" >> "$GITHUB_ENV"
        echo "VIRTUAL_ENV=$UV_VENV" >> "$GITHUB_ENV" || true
        # ci_cleanup_venv.sh deletes this path, so only the per-job venv exports it.
        if [ "$USE_VENV" = "1" ]; then
            echo "SGLANG_CI_VENV_PATH=$UV_VENV" >> "$GITHUB_ENV" || true
        fi
        echo "BASH_ENV=$UV_VENV/env.sh" >> "$GITHUB_ENV" || true
        : > "$UV_VENV/env.sh"
    fi
    if [ -n "${GITHUB_PATH:-}" ]; then
        mkdir -p "$(dirname "$GITHUB_PATH")" 2>/dev/null || true
        echo "$UV_VENV/bin" >> "$GITHUB_PATH" || true
    fi

    mark_step_done "${FUNCNAME[0]}"
}

# A host whose GPU driver has wedged makes nvidia-smi block forever, sometimes
# unkillably, and the job then dies at the step timeout with no clue why
# (#58029, #60109). Poll it against a deadline instead of waiting on it, and
# fail fast with a message that names the runner. Prints nothing when
# nvidia-smi is absent, and ignores its exit status, as the callers expect.
# Call it inside $(...): it turns off xtrace for the shell it runs in.
query_nvidia_smi() {
    command -v nvidia-smi >/dev/null 2>&1 || return 0
    local limit=${NVIDIA_SMI_TIMEOUT_S:-60} out pid waited=0
    out=$(mktemp)
    # Redirect to a file, not a pipe: a caller's $(...) would otherwise wait
    # for a hung nvidia-smi to close its stdout.
    nvidia-smi "$@" >"$out" 2>/dev/null &
    pid=$!
    { set +x; } 2>/dev/null
    while kill -0 "$pid" 2>/dev/null; do
        if [ "$waited" -ge "$((limit * 10))" ]; then
            kill -9 "$pid" 2>/dev/null || true
            rm -f "$out"
            echo "::error::Unhealthy runner ${RUNNER_NAME:-$(hostname)}: 'nvidia-smi $*' did not respond within ${limit}s. The GPU driver on this host is likely wedged; ask the CI admins to drain it." >&2
            return 1
        fi
        sleep 0.1
        waited=$((waited + 1))
    done
    wait "$pid" || true
    cat "$out"
    rm -f "$out"
}

detect_host() {
    ARCH=$(uname -m)
    echo "Detected architecture: ${ARCH}"

    if [ "${IS_BLACKWELL+set}" = set ]; then
        case "$IS_BLACKWELL" in 1 | true | yes) IS_BLACKWELL=1 ;; *) IS_BLACKWELL=0 ;; esac
        echo "IS_BLACKWELL=${IS_BLACKWELL} (manually set via environment)"
    else
        IS_BLACKWELL=0
        local caps
        caps=$(query_nvidia_smi --query-gpu=compute_cap --format=csv,noheader)
        while IFS= read -r cap; do
            major="${cap%%.*}"
            if [ "${major:-0}" -ge 10 ] 2>/dev/null; then
                IS_BLACKWELL=1
                break
            fi
        done <<< "$caps"
        echo "IS_BLACKWELL=${IS_BLACKWELL} (auto-detected via nvidia-smi)"
    fi

    if [ "${USE_UV+set}" != set ]; then
        if [ "$IS_BLACKWELL" = "1" ]; then
            USE_UV=false
        else
            USE_UV=true
        fi
    fi
    case "$(printf '%s' "$USE_UV" | tr '[:upper:]' '[:lower:]')" in 1 | true | yes) USE_UV=1 ;; *) USE_UV=0 ;; esac
    echo "USE_UV=${USE_UV}"

    mark_step_done "${FUNCNAME[0]}"
}

kill_existing_processes() {
    python3 "${REPO_ROOT}/python/sglang/cli/killall.py"
    KILLALL_EXIT=$?
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"

    if [ $KILLALL_EXIT -ne 0 ]; then
        echo "ERROR: killall.py detected uncleanable GPU memory. Aborting CI."
        exit 1
    fi

    mark_step_done "${FUNCNAME[0]}"
}

cleanup_stale_shm() {
    # Reclaim /dev/shm segments leaked by SIGKILLed processes from earlier
    # jobs; leaked segments accumulate until the tmpfs fills and scheduler
    # init dies with SIGBUS. Runs right after killall so every dead creator's
    # segments are reclaimable. The module is dependency-free and runnable by
    # path, so this works before sglang is installed.
    SGLANG_IS_IN_CI=true python3 "${REPO_ROOT}/python/sglang/srt/utils/stale_shm_cleanup.py" || true

    mark_step_done "${FUNCNAME[0]}"
}

repair_stale_nvidia_dkms() {
    # GDRCopy used to install nvidia-dkms-580, whose nvidia-firmware-580
    # dependency collides with the host firmware the NVIDIA container runtime
    # mounts in. The failed install leaves packages unpacked but unconfigured,
    # and apt then refuses every later install. Drop those packages and finish
    # configuring the rest. Removable once no runner still has them.
    local -a stale_nvidia_packages
    mapfile -t stale_nvidia_packages < <(
        dpkg-query -W -f='${db:Status-Abbrev} ${Package}\n' \
            'nvidia-dkms-*' 'nvidia-kernel-common-*' 'nvidia-kernel-source-*' 2>/dev/null |
            awk 'substr($1, 2, 1) !~ /[nci]/ || substr($1, 3, 1) != "" {print $2}'
    )
    if [ "${#stale_nvidia_packages[@]}" -gt 0 ]; then
        echo "Removing half-installed packages: ${stale_nvidia_packages[*]}"
        dpkg --remove --force-depends "${stale_nvidia_packages[@]}"
        dpkg --configure -a
    fi

    mark_step_done "${FUNCNAME[0]}"
}

is_apt_package_installed() {
    local name
    # Ubuntu 24.04 renamed time64 libraries (librdmacm1 -> librdmacm1t64);
    # apt-get follows the Provides alias, dpkg -l does not.
    for name in "$1" "${1}t64"; do
        if dpkg -l "$name" 2>/dev/null | grep -q "^ii"; then
            return 0
        fi
    done
    return 1
}

install_apt_packages() {
    CI_APT_PACKAGES=(
        python3 python3-pip python3-venv python3-dev git libnuma-dev libssl-dev pkg-config
        build-essential cmake rdma-core infiniband-diags perftest libibumad3
        libibverbs-dev libibverbs1 ibverbs-providers ibverbs-utils
        libfabric-dev libnl-3-200 libnl-route-3-200 librdmacm1
        ffmpeg libavcodec-dev libavformat-dev libavutil-dev libswscale-dev
    )
    if [ "$OPTIONAL_DEPS" = "diffusion" ]; then
        # gpu worker NUMA discovery needs the numactl executable, not just libnuma
        CI_APT_PACKAGES+=(numactl)
    fi

    # The images bake these in, so the usual run pays apt-get update's round
    # trips to install nothing. Skipping it costs no currency either: apt-get
    # install only ever considers the packages named above, and a passing run
    # leaves 100+ others un-upgraded - the image is what pins these versions.
    local pkg
    local -a MISSING_APT_PACKAGES=()
    for pkg in "${CI_APT_PACKAGES[@]}"; do
        is_apt_package_installed "$pkg" || MISSING_APT_PACKAGES+=("$pkg")
    done

    if [ ${#MISSING_APT_PACKAGES[@]} -eq 0 ]; then
        echo "All required apt packages are already installed, skipping apt-get"
    elif [ "${SGLANG_CI_ROOTLESS:-0}" = "1" ]; then
        echo "ERROR: rootless CI image lacks required system packages: ${MISSING_APT_PACKAGES[*]}"
        return 1
    else
        echo "Installing missing apt packages: ${MISSING_APT_PACKAGES[*]}"
        apt-get update || true
        apt-get install -y --no-install-recommends "${MISSING_APT_PACKAGES[@]}" || {
            echo "ERROR: apt-get failed to install: ${MISSING_APT_PACKAGES[*]}"
            exit 1
        }
    fi

    mark_step_done "${FUNCNAME[0]}"
}

install_gdrcopy() {
    # DeepEP tests only run on 4+ GPU hosts. Keep GDRCopy in the shared CUDA
    # bootstrap while avoiding the libgdrapi package build on the 1- and 2-GPU jobs.
    # INSTALL_GDRCOPY overrides the GPU count either way, e.g. docker/ci.Dockerfile
    # builds with no GPU visible.
    local install=0
    if [ "${INSTALL_GDRCOPY+set}" = set ]; then
        case "$INSTALL_GDRCOPY" in 1 | true | yes) install=1 ;; esac
        echo "INSTALL_GDRCOPY=${INSTALL_GDRCOPY} (manually set via environment)"
    else
        local gpus gpu_count
        gpus=$(query_nvidia_smi --query-gpu=name --format=csv,noheader)
        gpu_count=$(awk 'NF {count++} END {print count + 0}' <<< "$gpus")
        echo "${gpu_count}-GPU runner"
        if [ "${gpu_count}" -ge 4 ]; then
            install=1
        fi
    fi
    if [ "${install}" != 1 ]; then
        echo "Skipping GDRCopy install"
        mark_step_done "${FUNCNAME[0]}"
        return
    fi

    if ldconfig -p 2>/dev/null | grep 'libgdrapi\.so' >/dev/null; then
        echo "GDRCopy userspace library is already installed"
        mark_step_done "${FUNCNAME[0]}"
        return
    fi

    if [ "${SGLANG_CI_ROOTLESS:-0}" = "1" ]; then
        echo "ERROR: rootless image must provide libgdrapi.so; system installation is disabled"
        return 1
    fi

    local gdrcopy_root=/opt/gdrcopy
    local gdrcopy_version=2.5.1
    # Userspace libgdrapi only: the gdrdrv kernel module comes from the host
    # and must be exposed to the container, and the gdrcopy test tools are
    # unused.
    local -a gdrcopy_packages=(devscripts debhelper fakeroot)

    apt-get update || true
    apt-get install -y --no-install-recommends "${gdrcopy_packages[@]}" || {
        echo "Warning: apt-get failed while installing GDRCopy build dependencies; checking installed packages"
        local package
        for package in "${gdrcopy_packages[@]}"; do
            if ! dpkg -l "${package}" 2>/dev/null | grep -q '^ii'; then
                echo "ERROR: Required GDRCopy package ${package} is unavailable"
                exit 1
            fi
        done
    }

    git_clone_with_retry https://github.com/NVIDIA/gdrcopy.git "${gdrcopy_root}" "--branch v${gdrcopy_version}"
    (
        cd "${gdrcopy_root}/packages"
        CUDA=/usr/local/cuda ./build-deb-packages.sh -k -t
        dpkg -i libgdrapi_*.deb
    )

    local lib_path="/usr/lib/${ARCH}-linux-gnu"
    if [ ! -e "${lib_path}/libmlx5.so" ] && [ -e "${lib_path}/libmlx5.so.1" ]; then
        ln -s "${lib_path}/libmlx5.so.1" "${lib_path}/libmlx5.so"
    fi
    ldconfig

    mark_step_done "${FUNCNAME[0]}"
}

clean_site_packages() {
    # The torch compilation cache is deliberately NOT wiped here: entries are
    # content-hash addressed so stale ones are never reused, and hosts packing
    # several runners share one cache mount - a wipe unlinks files a concurrent
    # job is compiling against.

    # Remove broken dist-info directories (missing METADATA per PEP 376)
    SITE_PACKAGES=$(python3 -c "import site; print(site.getsitepackages()[0])")
    if [ -d "$SITE_PACKAGES" ]; then
        { set +x; } 2>/dev/null
        find "$SITE_PACKAGES" -maxdepth 1 -name "*.dist-info" -type d | while read -r d; do
            if [ ! -f "$d/METADATA" ]; then
                echo "Removing broken dist-info: $d"
                rm -rf "$d"
            fi
        done
        set -x
    fi

    # An orphaned sglang/ shadows the checkout: `uv pip uninstall` deletes only
    # what RECORD lists, so __pycache__ keeps the directory alive without
    # __init__.py, PathFinder claims it as a namespace portion, and the editable
    # install's _EditableFinder sits at the END of sys.meta_path - submodule
    # imports fail. No install leaves this directory without __init__.py.
    if [ -d "$SITE_PACKAGES/sglang" ] && [ ! -f "$SITE_PACKAGES/sglang/__init__.py" ]; then
        echo "Removing orphaned sglang skeleton that would shadow the checkout: $SITE_PACKAGES/sglang"
        find "$SITE_PACKAGES/sglang" -maxdepth 2 | head -20
        rm -rf "$SITE_PACKAGES/sglang"
    fi

    # diffusion does not use the SRT Rust extensions
    if [ "$OPTIONAL_DEPS" = "diffusion" ]; then
        mark_step_done "${FUNCNAME[0]}"
        return
    fi

    # Install protoc + Rust toolchain (needed by setuptools-rust, e.g. the native gRPC extension)
    if [ "${SGLANG_CI_ROOTLESS:-0}" = "1" ]; then
        # Protoc is an image prerequisite; never invoke its system installer.
        command -v protoc >/dev/null || { echo "ERROR: rootless image must provide protoc"; return 1; }
        protoc --version
        bash "${SCRIPT_DIR}/../utils/install_rustup.sh"
    else
        bash "${SCRIPT_DIR}/../utils/install_rust_protoc.sh"
    fi
    export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:${PATH}"

    # Same-step counterpart of the PATH export above: install_rustup.sh exports
    # RUSTUP_TOOLCHAIN too, but as a child process only reaches later steps.
    # rust-toolchain.toml does not cover it either - setuptools-rust runs cargo
    # from python/, outside the pin's cwd scope - so without this an image's own
    # older rustc builds the crates and fails their MSRV.
    RUST_PINNED_CHANNEL=$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "${REPO_ROOT}/rust/rust-toolchain.toml" 2>/dev/null || true)
    if [ -n "${RUST_PINNED_CHANNEL}" ]; then
        export RUSTUP_TOOLCHAIN="${RUST_PINNED_CHANNEL}"
        echo "Using pinned Rust toolchain ${RUST_PINNED_CHANNEL} for this install"
    fi

    mark_step_done "${FUNCNAME[0]}"
}

setup_cargo_cache() {
    if [ "${SGLANG_BUILD_RUST_EXTS:-}" = "none" ]; then
        echo "Rust extension compilation disabled; skipping Cargo target setup"
        mark_step_done "${FUNCNAME[0]}"
        return
    fi

    # actions/checkout's `git clean -ffdx` deletes the gitignored in-repo
    # rust/target, so every job recompiles the whole dependency graph. Move the
    # target dir out of the tree: setuptools-rust has no target-dir option of its
    # own and defers to CARGO_TARGET_DIR, which uv passes to the build backend.
    # Runner containers built from different images share CI_CACHE_DIR, and
    # cargo reruns a cached build-script binary without rebuilding it when only
    # the libc changed, so each glibc gets its own tree.
    local cargo_target_root="${CI_CACHE_DIR}/sglang-cargo-target"
    local libc_tag
    libc_tag="$(getconf GNU_LIBC_VERSION 2>/dev/null | tr ' ' '-')"
    export CARGO_TARGET_DIR="${cargo_target_root}/${libc_tag:-unknown-libc}"
    local cargo_target_lock="${CI_CACHE_DIR}/sglang-cargo-target.lock"
    mkdir -p "${CI_CACHE_DIR}"
    exec 9>"${cargo_target_lock}"
    echo "Waiting for exclusive cargo target lock: ${cargo_target_lock}"
    flock --exclusive 9
    CARGO_TARGET_LOCK_HELD=1
    echo "Acquired cargo target lock"
    # Drop the flat layout from before the per-libc split; its artifacts may
    # come from another glibc.
    if [ -d "${cargo_target_root}" ]; then
        find "${cargo_target_root}" -mindepth 1 -maxdepth 1 \
            ! -name 'glibc-*' ! -name 'unknown-libc' -exec rm -rf {} +
    fi
    mkdir -p "${CARGO_TARGET_DIR}"

    # Same disk-pressure guard as the uv cache in ci_cleanup_venv.sh (which
    # carries the ENOSPC story). cargo cannot prune partially, so drop the whole
    # tree and pay one cold build.
    local used
    used="$(df --output=pcent "${CARGO_TARGET_DIR}" 2>/dev/null | tr -dc '0-9')"
    if [ "${used:-0}" -ge 85 ]; then
        echo "cargo target dir filesystem at ${used}%; dropping ${cargo_target_root}"
        rm -rf "${cargo_target_root}"
        mkdir -p "${CARGO_TARGET_DIR}"
    fi

    # Cargo checks path crates by mtime and all runners share one checkout path,
    # so rebuild them unless this target dir was built from the same rust/ tree.
    CARGO_TREE_STAMP="${CARGO_TARGET_DIR}/.rust-tree"
    CARGO_TREE_KEY="$(git -C "${REPO_ROOT}" rev-parse HEAD:rust 2>/dev/null || true)"
    if [ -z "${CARGO_TREE_KEY}" ] || [ "$(cat "${CARGO_TREE_STAMP}" 2>/dev/null)" != "${CARGO_TREE_KEY}" ]; then
        git -C "${REPO_ROOT}" ls-files -z rust | (cd "${REPO_ROOT}" && xargs -0 touch)
    fi
    rm -f "${CARGO_TREE_STAMP}"

    mark_step_done "${FUNCNAME[0]}"
}

release_cargo_cache_lock() {
    if [ "${CARGO_TARGET_LOCK_HELD:-0}" = "1" ]; then
        # Only reached after a successful build.
        [ -z "${CARGO_TREE_KEY:-}" ] || echo "${CARGO_TREE_KEY}" > "${CARGO_TREE_STAMP}"
        flock --unlock 9
        exec 9>&-
        CARGO_TARGET_LOCK_HELD=0
        echo "Released cargo target lock"
    fi
}

setup_pip_toolchain() {
    # The bootstrap upgrade hit system pip; this upgrades the venv's own.
    python3 -m pip install --upgrade pip

    export UV_LINK_MODE=copy
    PIP_CMD="uv pip"
    PIP_INSTALL_SUFFIX="--index-strategy unsafe-best-match"
    PIP_UNINSTALL_CMD="uv pip uninstall"
    PIP_UNINSTALL_SUFFIX=""

    mark_step_done "${FUNCNAME[0]}"
}

remove_conflicting_packages() {
    # Remove both the legacy source distribution and the SGLang wheel before
    # resolving the pyproject pin. They own the same deep_ep module files, so
    # leaving either installed can make pip preserve a mixed installation.
    $PIP_UNINSTALL_CMD deep-ep sgl-deep-ep $PIP_UNINSTALL_SUFFIX || true

    # sglang-kernel stays: install_sglang_kernel version-gates and reinstalls it.
    $PIP_UNINSTALL_CMD sgl-kernel sglang sgl-fa4 flash-attn-4 $PIP_UNINSTALL_SUFFIX || true

    mark_step_done "${FUNCNAME[0]}"
}

remove_stale_cuda12_nvidia_wheels() {
    local package_name spec
    local -a INSTALLED_NVIDIA_WHEELS=()
    local -a NVIDIA_WHEELS_TO_RESTORE=()
    local -a STALE_CUDA12_NVIDIA_WHEELS=()

    mapfile -t INSTALLED_NVIDIA_WHEELS < <(
        python3 -m pip list --format=freeze | sed -n '/^nvidia-.*==/p'
    )
    for spec in "${INSTALLED_NVIDIA_WHEELS[@]}"; do
        package_name="${spec%%==*}"
        case "$package_name" in
            # nvidia-cutlass-dsl[cu13] requires both runtimes in separate cu12/ and cu13/ directories.
            nvidia-cutlass-dsl-libs-cu12) continue ;;
            *-cu12) STALE_CUDA12_NVIDIA_WHEELS+=("$package_name") ;;
            *) NVIDIA_WHEELS_TO_RESTORE+=("$spec") ;;
        esac
    done

    if [ ${#STALE_CUDA12_NVIDIA_WHEELS[@]} -eq 0 ]; then
        echo "No stale CUDA 12 NVIDIA wheels found for ${CU_VERSION} job"
        mark_step_done "${FUNCNAME[0]}"
        return
    fi

    echo "Removing stale CUDA 12 NVIDIA wheels from ${CU_VERSION} job: ${STALE_CUDA12_NVIDIA_WHEELS[*]}"
    $PIP_UNINSTALL_CMD "${STALE_CUDA12_NVIDIA_WHEELS[@]}" $PIP_UNINSTALL_SUFFIX

    # CUDA 12 and CUDA 13 wheels can own the same nvidia/* paths. Uninstalling
    # the stale variant deletes those shared files even though the remaining
    # wheel metadata still says they are installed. Restore every remaining
    # NVIDIA wheel at its already-installed version to make the transition
    # atomic and avoid package-specific payload checks.
    if [ ${#NVIDIA_WHEELS_TO_RESTORE[@]} -gt 0 ]; then
        echo "Restoring NVIDIA wheels after CUDA 12 cleanup: ${NVIDIA_WHEELS_TO_RESTORE[*]}"
        $PIP_CMD install --force-reinstall --no-deps "${NVIDIA_WHEELS_TO_RESTORE[@]}" $PIP_INSTALL_SUFFIX
    fi

    mark_step_done "${FUNCNAME[0]}"
}

uninstall_stale_flashinfer() {
    # Keep flashinfer packages if version matches to avoid re-downloading:
    # - flashinfer-cubin: 150+ MB
    # - flashinfer-jit-cache: 1.2+ GB
    FLASHINFER_PYTHON_REQUIRED=$(grep -Po -m1 'flashinfer_python(\[[^]]+\])?==\K[0-9A-Za-z\.\-]+' python/pyproject.toml || echo "")
    # flashinfer-cubin is no longer a pyproject dependency (installed explicitly below), tracks the same version as flashinfer_python
    FLASHINFER_CUBIN_REQUIRED="$FLASHINFER_PYTHON_REQUIRED"
    FLASHINFER_CUBIN_INSTALLED=$(python3 -m pip show flashinfer-cubin 2>/dev/null | grep "^Version:" | awk '{print $2}' || echo "")
    FLASHINFER_JIT_INSTALLED=$(python3 -m pip show flashinfer-jit-cache 2>/dev/null | grep "^Version:" | awk '{print $2}' | sed 's/+.*//' || echo "")
    FLASHINFER_JIT_CU_VERSION=$(python3 -m pip show flashinfer-jit-cache 2>/dev/null | grep "^Version:" | awk '{print $2}' | sed -n 's/.*+//p' || echo "")

    UNINSTALL_CUBIN=true
    UNINSTALL_JIT_CACHE=true

    if [ "$FLASHINFER_CUBIN_INSTALLED" = "$FLASHINFER_CUBIN_REQUIRED" ] && [ -n "$FLASHINFER_CUBIN_REQUIRED" ]; then
        echo "flashinfer-cubin==${FLASHINFER_CUBIN_REQUIRED} already installed, keeping it"
        UNINSTALL_CUBIN=false
    else
        echo "flashinfer-cubin version mismatch (installed: ${FLASHINFER_CUBIN_INSTALLED:-none}, required: ${FLASHINFER_CUBIN_REQUIRED}), reinstalling"
    fi

    if [ "$FLASHINFER_JIT_INSTALLED" = "$FLASHINFER_PYTHON_REQUIRED" ] && [ -n "$FLASHINFER_PYTHON_REQUIRED" ]; then
        # Since 0.7.0 that version is the shim's; it does not imply a provider.
        if bash "${SCRIPT_DIR}/ci_check_flashinfer_jit_cache.sh"; then
            echo "flashinfer-jit-cache==${FLASHINFER_PYTHON_REQUIRED} already installed, keeping it"
            UNINSTALL_JIT_CACHE=false
        else
            echo "flashinfer-jit-cache==${FLASHINFER_PYTHON_REQUIRED} installed but serves no cubins, will reinstall"
        fi
    else
        echo "flashinfer-jit-cache version mismatch (installed: ${FLASHINFER_JIT_INSTALLED:-none}, required: ${FLASHINFER_PYTHON_REQUIRED}), will reinstall"
    fi

    if [ "$UNINSTALL_JIT_CACHE" = false ] && [ "$FLASHINFER_JIT_CU_VERSION" != "$CU_VERSION" ]; then
        echo "flashinfer-jit-cache CUDA version mismatch (installed: ${FLASHINFER_JIT_CU_VERSION:-none}, required: ${CU_VERSION}), will reinstall"
        UNINSTALL_JIT_CACHE=true
    fi

    FLASHINFER_UNINSTALL="flashinfer-python"
    [ "$UNINSTALL_CUBIN" = true ] && FLASHINFER_UNINSTALL="$FLASHINFER_UNINSTALL flashinfer-cubin"
    if [ "$UNINSTALL_JIT_CACHE" = true ]; then
        # Which per-arch packages exist varies by release, so drop whatever is
        # installed rather than a fixed list.
        JIT_CACHE_PKGS=$(python3 -m pip list --format=freeze) || {
            echo "ERROR: pip list failed; cannot enumerate per-arch jit-cache packages"
            return 1
        }
        JIT_CACHE_ARCH=$(printf '%s\n' "$JIT_CACHE_PKGS" | sed -n 's/^\(flashinfer-jit-cache-[0-9a-z]*\)==.*/\1/p' | tr '\n' ' ')
        FLASHINFER_UNINSTALL="$FLASHINFER_UNINSTALL flashinfer-jit-cache $JIT_CACHE_ARCH"
    fi
    $PIP_UNINSTALL_CMD $FLASHINFER_UNINSTALL $PIP_UNINSTALL_SUFFIX || true
    $PIP_UNINSTALL_CMD opencv-python opencv-python-headless $PIP_UNINSTALL_SUFFIX || true

    mark_step_done "${FUNCNAME[0]}"
}

install_pytorch_stack() {
    PYTORCH_SPECS=()
    for package in torch torchaudio torchvision; do
        spec=$(grep -Po -m1 "\"${package}([<>=!~ ;][^\"]*)?\"" python/pyproject.toml | tr -d '"' || true)
        if [ -n "$spec" ]; then
            PYTORCH_SPECS+=("$spec")
        fi
    done
    # torchcodec has no cu134 build on the PyTorch index; its PyPI wheel is
    # installed separately so the PyTorch-index-only install above can resolve.
    TORCHCODEC_SPEC=$(grep -Po -m1 '"torchcodec([<>=!~ ;][^"]*)?"' python/pyproject.toml | tr -d '"' || true)

    # A cancelled install can leave dist-info without files, which uv then skips.
    REINSTALL_ARGS=$(python3 -c '
import importlib.metadata as md
for name in ("torch", "torchaudio", "torchvision", "torchcodec", "triton"):
    try:
        dist = md.distribution(name)
    except md.PackageNotFoundError:
        continue
    if not all(dist.locate_file(f).exists() for f in dist.files or []):
        print("--reinstall-package", name)
')

    $PIP_CMD install \
        "${PYTORCH_SPECS[@]}" \
        $REINSTALL_ARGS \
        --index-url "https://download.pytorch.org/whl/${CU_VERSION}"

    # --no-deps keeps the PyPI resolve from swapping the torch installed above.
    if [ -n "$TORCHCODEC_SPEC" ]; then
        $PIP_CMD install "$TORCHCODEC_SPEC" --no-deps $PIP_INSTALL_SUFFIX
    fi

    mark_step_done "${FUNCNAME[0]}"
}

require_prebuilt_rust_exts() {
    if [ "$OPTIONAL_DEPS" = "diffusion" ]; then
        mark_step_done "${FUNCNAME[0]}"
        return
    fi
    # Stages whose download succeeded set this to none. Runs before
    # remove_conflicting_packages uninstalls sglang, so clearing it here still reaches
    # install_sglang below - setup.py reads it from the environment at build time.
    if [ "${SGLANG_BUILD_RUST_EXTS:-}" != "none" ]; then
        if [ "${SGLANG_CI_ROOTLESS:-0}" = "1" ]; then
            echo "ERROR: rootless CI requires downloaded Rust artifacts; source-build fallback is disabled"
            return 1
        fi
        mark_step_done "${FUNCNAME[0]}"
        return
    fi

    # Exact EXT_SUFFIX rather than an _*.so glob: no crate sets abi3, so a module
    # built for another minor version satisfies the glob while the import system
    # ignores it, leaving is_rust_server_built() false and the Rust-server tests
    # silently skipped. A CI_PYTHON_VER outside the build matrix has no module;
    # build it from source rather than fail.
    local suffix
    suffix=$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
    local missing=()
    local module
    for module in server multimodal; do
        [ -f "python/sglang/srt/rust_extensions/_${module}${suffix}" ] || missing+=("${module}")
    done
    [ -f "python/sglang/srt/mem_cache/rust_tree_core/mem_cache${suffix}" ] \
        || missing+=("mem_cache")
    [ -f "python/sglang/srt/mem_cache/rust_tree_core/mem_cache_inspection${suffix}" ] \
        || missing+=("mem_cache_inspection")
    if [ ${#missing[@]} -gt 0 ]; then
        if [ "${SGLANG_CI_ROOTLESS:-0}" = "1" ]; then
            echo "ERROR: rootless CI lacks matching Rust artifacts ${suffix} for: ${missing[*]}; source-build fallback is disabled"
            return 1
        fi
        echo "::warning::no prebuilt Rust extension ${suffix} for: ${missing[*]}; building from source"
        ls -l python/sglang/srt/rust_extensions/_*.so 2>/dev/null || echo "(no extension modules at all)"
        ls -l python/sglang/srt/mem_cache/rust_tree_core/mem_cache*.so 2>/dev/null || true
        export SGLANG_BUILD_RUST_EXTS=
        export SGLANG_RUST_BUILD_MODE=auto
        if [ -n "${GITHUB_ENV:-}" ]; then
            echo "SGLANG_RUST_BUILD_MODE=auto" >> "${GITHUB_ENV}"
        fi
        mark_step_done "${FUNCNAME[0]}"
        return
    fi
    echo "Using prebuilt Rust extension modules; skipping the cargo build."

    mark_step_done "${FUNCNAME[0]}"
}

install_checkout() {
    EXTRAS="dev,runai,tracing"
    if [ -n "$OPTIONAL_DEPS" ]; then
        EXTRAS="dev,runai,tracing,${OPTIONAL_DEPS}"
    fi
    echo "Installing python extras: [${EXTRAS}]"
    # editable checkout paths are identical across runner containers; keep
    # distribution locks separate while reusing each runner's warm cache.
    # Keep these caches outside the shared uv cache root: `uv cache prune`
    # (ci_cleanup_venv.sh) deletes any unknown directory there, including
    # caches other runners are installing from.
    local editable_cache_dir="${UV_CACHE_DIR:-${CI_CACHE_DIR}/uv}"
    if [ -n "${RUNNER_NAME:-}" ]; then
        editable_cache_dir="${editable_cache_dir}-runners/${RUNNER_NAME}"
    fi
    # The extra index keeps the cu134 torch build in scope for pip, which
    # ignores the pyproject's [tool.uv.sources] entry for torch.
    UV_CACHE_DIR="$editable_cache_dir" $PIP_CMD install -e "python[${EXTRAS}]" $PIP_INSTALL_SUFFIX \
        --extra-index-url "https://download.pytorch.org/whl/${CU_VERSION}" "$@"
}

install_sglang() {
    install_checkout

    # Defensive: some runners ended up with nvidia-cusparselt-cu13 metadata
    # present but libcusparseLt.so.0 missing on disk, breaking any torch import.
    # If the file is missing, force-reinstall the wheel before downstream steps.
    SITE_PACKAGES=$(python3 -c "import site; print(site.getsitepackages()[0])")
    if [ ! -f "$SITE_PACKAGES/nvidia/cusparselt/lib/libcusparseLt.so.0" ] \
       && pip show nvidia-cusparselt-cu13 >/dev/null 2>&1; then
        echo "WARNING: nvidia-cusparselt-cu13 metadata present but libcusparseLt.so.0 missing — reinstalling"
        $PIP_CMD install --reinstall nvidia-cusparselt-cu13 $PIP_INSTALL_SUFFIX
    fi

    mark_step_done "${FUNCNAME[0]}"
}

install_nccl() {
    # DeepEP needs NCCL 2.31.2 whatever torch pins, so this must run
    # after every command that resolves Python dependencies (including lmms-eval).
    $PIP_CMD install "nvidia-nccl-cu13==2.31.2" \
        --force-reinstall --no-deps $PIP_INSTALL_SUFFIX

    mark_step_done "${FUNCNAME[0]}"
}

# Trust an installed wheel only if the version matches and every RECORD file is
# on disk (dist-info can survive a partial install - cf. the cusparselt guard).
# reject-local refuses wheels installed from a local file: a kernel-PR job
# installs its own build under the SAME +cuXXX version string, and only file://
# provenance (PEP 610; index installs record none) tells them apart.
installed_wheel_ok() {
    WHEEL_DIST="$1" WHEEL_WANTED="$2" WHEEL_REJECT_LOCAL="${3:-}" python3 - <<'EOF'
import importlib.metadata as md
import os
import sys

name = os.environ["WHEEL_DIST"]
wanted = os.environ["WHEEL_WANTED"]
try:
    dist = md.distribution(name)
except md.PackageNotFoundError:
    print(f"{name} not installed (required: {wanted}); installing")
    sys.exit(1)
if dist.version != wanted:
    print(f"{name} mismatch (installed: {dist.version}, required: {wanted}); reinstalling")
    sys.exit(1)
if os.environ["WHEEL_REJECT_LOCAL"] and "file://" in (dist.read_text("direct_url.json") or ""):
    print(f"{name} came from a locally built wheel; reinstalling from the index")
    sys.exit(1)
if dist.files is None:
    print(f"{name} has no RECORD to verify; reinstalling")
    sys.exit(1)
missing = [str(f) for f in dist.files if not dist.locate_file(f).exists()]
if missing:
    print(f"{name} is missing {len(missing)} installed files (e.g. {missing[0]}); reinstalling")
    sys.exit(1)
EOF
}

install_sglang_kernel() {
    SGL_KERNEL_VERSION_FROM_KERNEL=$(grep -Po '(?<=^version = ")[^"]*' python/sglang/kernels/aot/pyproject.toml)
    SGL_KERNEL_VERSION_FROM_SRT=$(grep -Po -m1 '(?<=sglang-kernel==)[0-9A-Za-z\.\-]+' python/pyproject.toml)
    echo "SGL_KERNEL_VERSION_FROM_KERNEL=${SGL_KERNEL_VERSION_FROM_KERNEL} SGL_KERNEL_VERSION_FROM_SRT=${SGL_KERNEL_VERSION_FROM_SRT}"

    if [ "${CUSTOM_BUILD_SGL_KERNEL:-}" = "true" ] && [ -d "python/sglang/kernels/aot/dist" ]; then
        ls -alh python/sglang/kernels/aot/dist
        if [ "$ARCH" = "aarch64" ] || [ "$ARCH" = "arm64" ]; then
            WHEEL_ARCH="aarch64"
        else
            WHEEL_ARCH="x86_64"
        fi
        KERNEL_WHL=$(ls python/sglang/kernels/aot/dist/sglang_kernel-${SGL_KERNEL_VERSION_FROM_KERNEL}+${CU_VERSION}-cp311-abi3-manylinux2014_${WHEEL_ARCH}.whl 2>/dev/null | head -1 || true)
        if [ -z "$KERNEL_WHL" ]; then
            echo "ERROR: No matching sgl-kernel wheel found in python/sglang/kernels/aot/dist/ for version ${SGL_KERNEL_VERSION_FROM_KERNEL} arch ${WHEEL_ARCH} cuda ${CU_VERSION}"
            ls -alh python/sglang/kernels/aot/dist/
            exit 1
        fi
        echo "Installing sgl-kernel wheel: $KERNEL_WHL"
        # Without --no-deps the reinstall swaps the cu134 torch for PyPI's CUDA 13.2 build.
        $PIP_CMD install "$KERNEL_WHL" --force-reinstall --no-deps $PIP_INSTALL_SUFFIX
    else
        if [ "${CUSTOM_BUILD_SGL_KERNEL:-}" = "true" ] && [ ! -d "python/sglang/kernels/aot/dist" ]; then
            echo "ERROR: CUSTOM_BUILD_SGL_KERNEL=true but python/sglang/kernels/aot/dist not found."
            echo "This usually happens when rerunning a stage without the sgl-kernel-build-wheels job."
            echo "Please re-run the full workflow using /tag-and-rerun-ci to rebuild the kernel."
            exit 1
        fi
    fi

    if [ "${CUSTOM_BUILD_SGL_KERNEL:-}" != "true" ]; then
        # The PyPI default wheel tracks one CUDA version (currently cu130); other
        # runners need the +${CU_VERSION}-tagged wheel from the sglang index,
        # linked against the right libnvrtc.
        SGL_KERNEL_WANTED="${SGL_KERNEL_VERSION_FROM_SRT}+${CU_VERSION}"
        if installed_wheel_ok sglang-kernel "${SGL_KERNEL_WANTED}" reject-local; then
            echo "sglang-kernel==${SGL_KERNEL_WANTED} already installed, keeping it"
        else
            $PIP_CMD install "sglang-kernel==${SGL_KERNEL_VERSION_FROM_SRT}" --index-url "https://docs.sglang.ai/whl/${CU_VERSION}/" --force-reinstall --no-deps $PIP_INSTALL_SUFFIX
        fi
    else
        echo "CUSTOM_BUILD_SGL_KERNEL=true: keeping freshly built sgl-kernel wheel."
    fi
    SGL_DEEP_GEMM_VERSION=$(grep -Po -m1 '(?<=sgl-deep-gemm==)[0-9A-Za-z\.\-]+' python/pyproject.toml)
    # No reject-local: nothing builds sgl-deep-gemm locally.
    if installed_wheel_ok sgl-deep-gemm "${SGL_DEEP_GEMM_VERSION}"; then
        echo "sgl-deep-gemm==${SGL_DEEP_GEMM_VERSION} already installed, keeping it"
    else
        $PIP_CMD install "sgl-deep-gemm==${SGL_DEEP_GEMM_VERSION}" --force-reinstall --no-deps $PIP_INSTALL_SUFFIX
    fi

    mark_step_done "${FUNCNAME[0]}"
}

install_flashinfer_cubin() {
    if [ "$UNINSTALL_CUBIN" = false ]; then
        echo "flashinfer-cubin==${FLASHINFER_CUBIN_REQUIRED} already installed, skipping install"
    else
        # flashinfer-cubin is CUDA-version-agnostic, unlike jit-cache, so its index-url has no cu${CU_VERSION} suffix
        $PIP_CMD install "flashinfer-cubin==${FLASHINFER_CUBIN_REQUIRED}" --index-url https://flashinfer.ai/whl $PIP_INSTALL_SUFFIX
    fi

    mark_step_done "${FUNCNAME[0]}"
}

download_flashinfer_cache() {
    UNINSTALL_JIT_CACHE="$UNINSTALL_JIT_CACHE" \
        FLASHINFER_PYTHON_REQUIRED="$FLASHINFER_PYTHON_REQUIRED" \
        CU_VERSION="$CU_VERSION" \
        PIP_CMD="$PIP_CMD" \
        PIP_INSTALL_SUFFIX="$PIP_INSTALL_SUFFIX" \
        CI_CACHE_DIR="$CI_CACHE_DIR" \
        bash "${SCRIPT_DIR}/ci_download_flashinfer_jit_cache.sh"

    mark_step_done "${FUNCNAME[0]}"
}

stabilize_flashinfer_jit_paths() {
    # In venv mode, FlashInfer JIT writes build.ninja with hardcoded -isystem
    # paths. Per-job venvs get unique paths, but the JIT cache is shared on the
    # host mount. Fix by symlinking venv copies to a stable host-mounted path.
    if [ "$USE_VENV" != "1" ]; then
        return
    fi

    FI_DATA=$(python3 -c "import flashinfer, os; print(os.path.join(os.path.dirname(flashinfer.__file__), 'data'))")
    TVM_INC=$(python3 -c "import tvm_ffi, os; print(os.path.join(os.path.dirname(tvm_ffi.__file__), 'include'))")

    # Jobs on one host can run different FlashInfer or tvm-ffi versions at once
    # (e.g. a bump PR next to main), so each pair of versions gets its own
    # directory. It is built in a staging directory and published with an
    # atomic rename; once published, files are only ever added to it, since
    # other jobs may be compiling against it.
    FI_VERSION="${FLASHINFER_PYTHON_REQUIRED}"
    TVM_FFI_VERSION=$(python3 -c "from importlib.metadata import version; print(version('apache-tvm-ffi'))")
    STABLE_FI_DIR="${CI_CACHE_DIR}/flashinfer/_stable_src-${FI_VERSION}-tvm-ffi-${TVM_FFI_VERSION}"

    # Runner containers share CI_CACHE_DIR: one job at a time cleans, checks,
    # repairs, publishes and prunes the shared FlashInfer directories.
    mkdir -p "${CI_CACHE_DIR}/sglang-ci" "${CI_CACHE_DIR}/flashinfer"
    exec 7>"${CI_CACHE_DIR}/sglang-ci/flashinfer-stable-src.lock"
    flock --exclusive 7

    # Clear stale cached_ops (keep valid compiled kernels)
    if [ -d "${CI_CACHE_DIR}/flashinfer" ]; then
        STALE_COUNT=0
        while IFS= read -r ninja_file; do
            STALE_PATH=$(grep -o '/tmp/sglang-ci-[^ ]*\|flashinfer-src' "$ninja_file" 2>/dev/null | head -1 || true)
            if [ -n "$STALE_PATH" ]; then
                if echo "$STALE_PATH" | grep -q "flashinfer-src" || [ ! -d "$STALE_PATH" ]; then
                    rm -rf "$(dirname "$ninja_file")"
                    STALE_COUNT=$((STALE_COUNT + 1))
                fi
            fi
        done < <(find "${CI_CACHE_DIR}/flashinfer" -name "build.ninja" -type f 2>/dev/null)
        echo "Cleaned $STALE_COUNT stale FlashInfer cached_ops (kept valid ones)"
    fi

    # Copy source files to stable path and symlink venv copies there
    if [ ! -e "$STABLE_FI_DIR" ]; then
        STAGING_DIR=$(mktemp -d "${STABLE_FI_DIR}.tmp.XXXXXX")
        cp -a "$FI_DATA" "$STAGING_DIR/flashinfer-data"
        cp -a "$TVM_INC" "$STAGING_DIR/tvm-ffi-include"
        if mv -T "$STAGING_DIR" "$STABLE_FI_DIR"; then
            echo "Published flashinfer source files to stable path: $STABLE_FI_DIR"
        elif [ -d "$STABLE_FI_DIR/flashinfer-data" ]; then
            # Reached only when a job on an older copy of this script (no lock)
            # published at the same time.
            echo "Another job published $STABLE_FI_DIR first; using its copy"
            rm -rf "$STAGING_DIR"
        else
            echo "Failed to publish $STABLE_FI_DIR" >&2
            exit 1
        fi
    else
        # repair missing files in both trees without replacing any active reader's files
        local source_dir cache_dir rel_file dst repaired=0
        for source_dir in "$FI_DATA" "$TVM_INC"; do
            if [ "$source_dir" = "$FI_DATA" ]; then
                cache_dir="$STABLE_FI_DIR/flashinfer-data"
            else
                cache_dir="$STABLE_FI_DIR/tvm-ffi-include"
            fi
            if [ ! -d "$cache_dir" ]; then
                STAGING_DIR=$(mktemp -d "${STABLE_FI_DIR}.tmp.XXXXXX")
                cp -a "$source_dir/." "$STAGING_DIR"
                mv -T "$STAGING_DIR" "$cache_dir"
                repaired=1
                continue
            fi
            while IFS= read -r -d '' rel_file; do
                dst="$cache_dir/$rel_file"
                if [ ! -e "$dst" ]; then
                    mkdir -p "$(dirname "$dst")"
                    cp -a "$source_dir/$rel_file" "$dst.tmp.$$"
                    mv -f "$dst.tmp.$$" "$dst"
                    repaired=1
                fi
            done < <(cd "$source_dir" && find . \( -type f -o -type l \) -print0)
        done
        if [ "$repaired" = 1 ]; then
            echo "Restored missing flashinfer source files in stable path: $STABLE_FI_DIR"
        else
            echo "Stable flashinfer source path up to date: $STABLE_FI_DIR"
        fi
    fi

    # Each copy is about 0.5 GB: mark this version as used, and drop versions
    # (and staging leftovers of killed jobs) that no job has used in 3 days.
    touch "$STABLE_FI_DIR"
    find "${CI_CACHE_DIR}/flashinfer" -maxdepth 1 -name '_stable_src-*' -mmin +4320 -exec rm -rf {} + || true
    flock --unlock 7
    exec 7>&-

    rm -rf "$FI_DATA"
    ln -s "$STABLE_FI_DIR/flashinfer-data" "$FI_DATA"
    TVM_INC_PARENT=$(dirname "$TVM_INC")
    rm -rf "$TVM_INC_PARENT/include"
    ln -s "$STABLE_FI_DIR/tvm-ffi-include" "$TVM_INC_PARENT/include"
    echo "Symlinked venv flashinfer/tvm_ffi -> $STABLE_FI_DIR"

    mark_step_done "${FUNCNAME[0]}"
}

install_extra_deps() {
    MOONCAKE_VERSION="0.3.14"
    NIXL_VERSION="1.5.2"
    MOONCAKE_PKG="mooncake-transfer-engine-cuda13==${MOONCAKE_VERSION}"
    MOONCAKE_STALE_PKG="mooncake-transfer-engine"
    NIXL_BIN_NAME="nixl-cu13"
    EXTRA_NVIDIA_SPECS="nvidia-cuda-nvrtc"
    # Both variants own the same mooncake/ package files and bin/ scripts
    # (mooncake_master, etc.). Uninstalling the stale variant deletes shared
    # files that the live variant's RECORD still references, so we force a
    # reinstall to restore them — pip would otherwise see "already satisfied"
    # and skip.
    if pip show ${MOONCAKE_STALE_PKG} >/dev/null 2>&1; then
        $PIP_UNINSTALL_CMD ${MOONCAKE_STALE_PKG} $PIP_UNINSTALL_SUFFIX || true
        $PIP_CMD install ${MOONCAKE_PKG} --force-reinstall --no-deps $PIP_INSTALL_SUFFIX
    fi
    $PIP_CMD install ${MOONCAKE_PKG} ${EXTRA_NVIDIA_SPECS} py-spy scipy huggingface_hub[hf_xet] pytest $PIP_INSTALL_SUFFIX

    $PIP_CMD install "helion==1.4.0" $PIP_INSTALL_SUFFIX

    NIXL_INSTALLED=$(pip show nixl 2>/dev/null | grep "^Version:" | awk '{print $2}' || echo "")
    NIXL_BIN_INSTALLED=$(pip show "${NIXL_BIN_NAME}" 2>/dev/null | grep "^Version:" | awk '{print $2}' || echo "")
    if [ "$NIXL_INSTALLED" = "$NIXL_VERSION" ] && [ "$NIXL_BIN_INSTALLED" = "$NIXL_VERSION" ]; then
        echo "nixl==${NIXL_VERSION} and ${NIXL_BIN_NAME}==${NIXL_VERSION} already installed, keeping them"
    else
        echo "nixl mismatch (meta: ${NIXL_INSTALLED:-none}, ${NIXL_BIN_NAME}: ${NIXL_BIN_INSTALLED:-none}, required: ${NIXL_VERSION}); installing"
        # Meta stub owns the nixl import path; install only the CUDA binary for
        # this runner's torch CUDA major. --no-deps avoids pulling the other CUDA
        # variant; leave any other variant already on the runner image untouched.
        $PIP_CMD install "nixl==${NIXL_VERSION}" "${NIXL_BIN_NAME}==${NIXL_VERSION}" \
            --no-deps --force-reinstall $PIP_INSTALL_SUFFIX
    fi

    if [ "$OPTIONAL_DEPS" = "diffusion" ]; then
        # The media client uses httpcore's sni_hostname when dialing a validated IP.
        # Resolve both packages for runners that retained the older evaluation stack.
        $PIP_CMD install httpx "httpcore>=0.17.2" $PIP_INSTALL_SUFFIX
    elif [ "$IS_BLACKWELL" != "1" ]; then
        # pyarrow 26 and ml-dtypes 0.6 need NumPy 2 at import, but lmms_eval pins
        # numpy 1.26.4; drop the caps once lmms_eval allows NumPy 2.
        $PIP_CMD install "lmms_eval==0.5.0" "pyarrow<26" "ml-dtypes<0.6" $PIP_INSTALL_SUFFIX
        # lmms_eval 0.5.0 pulls antlr4-python3-runtime==4.7.2, clobbering the
        # 4.9.3 that sgl-eval's latex2sympy2_extended needs (4.7.2 ImportError
        # at sgl-eval import). Pin it back so the nightly sgl-eval path works.
        $PIP_CMD install "antlr4-python3-runtime==4.9.3" --force-reinstall --no-deps $PIP_INSTALL_SUFFIX
    fi
    $PIP_CMD uninstall xformers || true

    mark_step_done "${FUNCNAME[0]}"
}

install_msa() {
    if [ "$OPTIONAL_DEPS" = "diffusion" ]; then
        mark_step_done "${FUNCNAME[0]}"
        return
    fi
    # MiniMax MSA sparse-attention kernels: MiniMax-M3.1 imports them at startup on
    # Blackwell. Same commit and layout as docker/Dockerfile; editable because
    # prefill JIT-compiles against its CUTLASS submodule.
    if [ "$IS_BLACKWELL" != "1" ]; then
        mark_step_done "${FUNCNAME[0]}"
        return
    fi
    local msa_commit msa_dir
    msa_commit=$(sed -n 's/^ARG MSA_COMMIT=\([0-9a-f]\{40\}\)$/\1/p' "${REPO_ROOT}/docker/Dockerfile")
    if [ -z "$msa_commit" ]; then
        echo "FATAL: no MSA_COMMIT default in docker/Dockerfile"
        exit 1
    fi
    msa_dir="${CI_CACHE_DIR}/sglang-ci/minimax-msa/${msa_commit}"
    # Runner containers share CI_CACHE_DIR: without the lock, one job's rm -rf
    # deletes the tree another job is still cloning.
    mkdir -p "${CI_CACHE_DIR}/sglang-ci"
    exec 8>"${CI_CACHE_DIR}/sglang-ci/minimax-msa.lock"
    flock --exclusive 8
    if [ ! -f "${msa_dir}/.complete" ]; then
        rm -rf "$msa_dir"
        git init -q "$msa_dir"
        git -C "$msa_dir" remote add origin https://github.com/MiniMax-AI/MSA.git
        _git_with_github_auth git -C "$msa_dir" fetch -q --depth 1 origin "$msa_commit"
        git -C "$msa_dir" checkout -q --detach FETCH_HEAD
        _git_with_github_auth git -C "$msa_dir" submodule update -q --init --recursive
        touch "${msa_dir}/.complete"
    fi
    $PIP_CMD install --no-deps -e "$msa_dir" $PIP_INSTALL_SUFFIX
    if [ -f "${msa_dir}/integrations/sglang/pyproject.toml" ]; then
        $PIP_CMD install --no-deps -e "${msa_dir}/integrations/sglang" $PIP_INSTALL_SUFFIX
    fi
    flock --unlock 8
    exec 8>&-
    python3 -c "import inference, msa_v1; print(f'MSA {inference.__file__}')"

    mark_step_done "${FUNCNAME[0]}"
}

prepare_runner() {
    if [ "${SGLANG_CI_ROOTLESS:-0}" = "1" ]; then
        echo "Rootless job: shared model cache cleanup is disabled"
    else
        bash "${SCRIPT_DIR}/prepare_runner.sh"
    fi

    mark_step_done "${FUNCNAME[0]}"
}

setup_ld_library_path() {
    # NVIDIA pip packages and torch ship .so files under site-packages that are
    # not on the default LD_LIBRARY_PATH; lib/ always nests under nvidia/.
    SITE_PACKAGES=$(python3 -c "import site, sys; print(site.getsitepackages()[0])")
    NVIDIA_LIBS=$( (find "$SITE_PACKAGES/nvidia" -type d -name lib 2>/dev/null || true) | tr '\n' ':')
    TORCH_LIB="$SITE_PACKAGES/torch/lib"
    VENV_LD="${NVIDIA_LIBS}${TORCH_LIB}"
    export LD_LIBRARY_PATH="${VENV_LD}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

    echo "export LD_LIBRARY_PATH=\"$LD_LIBRARY_PATH\"" >> "$UV_VENV/env.sh"
    if [ -n "${GITHUB_ENV:-}" ]; then
        echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH" >> "$GITHUB_ENV" || echo "WARNING: GITHUB_ENV write failed; LD_LIBRARY_PATH will be set via BASH_ENV instead"
    fi
    echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"

    mark_step_done "${FUNCNAME[0]}"
}

set_diffusion_cache_root() {
    # The diffusion cache (materialized overlay models alone are ~44 GB each) defaults
    # to ~/.cache/sgl_diffusion, which lives on the runner's root disk and is not
    # shared between runners on a host. Keep it under ~/.cache/sglang, which runners
    # mount from the host's data disk next to the other model caches.
    if [ -n "${SGLANG_DIFFUSION_CACHE_ROOT:-}" ]; then
        echo "SGLANG_DIFFUSION_CACHE_ROOT already set: $SGLANG_DIFFUSION_CACHE_ROOT"
    else
        export SGLANG_DIFFUSION_CACHE_ROOT="${HOME}/.cache/sglang/sgl_diffusion"
        echo "export SGLANG_DIFFUSION_CACHE_ROOT=\"$SGLANG_DIFFUSION_CACHE_ROOT\"" >> "$UV_VENV/env.sh"
        if [ -n "${GITHUB_ENV:-}" ]; then
            echo "SGLANG_DIFFUSION_CACHE_ROOT=$SGLANG_DIFFUSION_CACHE_ROOT" >> "$GITHUB_ENV" || true
        fi
        echo "SGLANG_DIFFUSION_CACHE_ROOT=$SGLANG_DIFFUSION_CACHE_ROOT"
    fi

    mark_step_done "${FUNCNAME[0]}"
}

verify_imports() {
    $PIP_CMD list || return 1

    # One process; torch/cutlass do not import sglang, so the find_spec check
    # still runs ahead of any sglang import.
    SGLANG_CI_OPTIONAL_DEPS="$OPTIONAL_DEPS" SGLANG_EXPECTED_INIT="${REPO_ROOT}/python/sglang/__init__.py" python3 -c '
import ctypes
import importlib.metadata
import os

if importlib.metadata.version("nvidia-nccl-cu13") != "2.31.2":
    raise SystemExit("nvidia-nccl-cu13 was changed after the final CI override")
nccl = ctypes.CDLL("libnccl.so.2")
nccl_version = ctypes.c_int()
status = nccl.ncclGetVersion(ctypes.byref(nccl_version))
if status != 0 or nccl_version.value != 23102:
    raise SystemExit(
        f"expected NCCL runtime 2.31.2, got status={status}, "
        f"raw_version={nccl_version.value}"
    )
print("NCCL package and runtime versions are 2.31.2")

import torch
print(torch.version.cuda)
if os.environ.get("SGLANG_CI_IMAGE_BUILD") == "1":
    # deep_ep refuses to import without a CUDA device, and an image build has
    # none: check that it is installed instead.
    import importlib.util
    deep_ep_spec = importlib.util.find_spec("deep_ep")
    if deep_ep_spec is None:
        raise SystemExit("deep_ep is not installed")
    print(f"deep_ep installed at {deep_ep_spec.origin} (not imported: no GPU in an image build)")
else:
    import deep_ep
    print(f"deep_ep loads from {deep_ep.__file__}")
import cutlass
import cutlass.cute

# A shadowed sglang still imports, so without this the failure only surfaces
# as a missing submodule during the test step. find_spec, not import: the
# finders alone answer this without importing sglang.
import importlib.util
want = os.environ["SGLANG_EXPECTED_INIT"]
spec = importlib.util.find_spec("sglang")
if spec is None:
    raise SystemExit("sglang is not importable at all after install")
if spec.origin != want:
    raise SystemExit(
        f"sglang resolves to origin={spec.origin} "
        f"(search={list(spec.submodule_search_locations or [])}), expected {want}; "
        "something in site-packages is shadowing the checkout"
    )
print(f"sglang resolves to {spec.origin}")

# Import, not find_spec: the finders locate an extension without dlopening it,
# so a .so that cannot load passes find_spec and only fails inside some suite.
import importlib
if os.environ["SGLANG_CI_OPTIONAL_DEPS"] != "diffusion":
    for mod in ("server", "multimodal"):
        name = f"sglang.srt.rust_extensions._{mod}"
        try:
            importlib.import_module(name)
        except Exception as exc:
            raise SystemExit(f"{name} is present but does not load: {exc!r}")
        print(f"{name} loads")
' || return 1

    mark_step_done "${FUNCNAME[0]}"
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

# Include the installed inventory so a changed or missing distribution
# invalidates the image even if the checkout still specifies the same pins.
image_fingerprint() {
    python3 -I - "$CU_VERSION" "$IS_BLACKWELL" "$ARCH" "$OPTIONAL_DEPS" <<'PYTHON'
import hashlib
import importlib.metadata
from pathlib import Path
import sys

digest = hashlib.sha256()
for path in (
    "python/pyproject.toml",
    "python/setup.py",
    "python/sglang/kernels/aot/pyproject.toml",
    "scripts/ci/cuda/ci_install_dependency.sh",
    "scripts/ci/cuda/ci_download_flashinfer_jit_cache.sh",
    "scripts/ci/cuda/ci_check_flashinfer_jit_cache.sh",
):
    digest.update(hashlib.sha256(Path(path).read_bytes()).digest())
for line in Path("docker/Dockerfile").read_bytes().splitlines():
    if line.startswith(b"ARG MSA_COMMIT="):
        digest.update(line)
packages = sorted((d.name, d.version) for d in importlib.metadata.distributions())
digest.update(repr((sys.argv[1:], sys.version, packages)).encode())
print(digest.hexdigest())
PYTHON
}

image_matches() {
    [ -n "$IMAGE_FINGERPRINT" ] || return 1
    [ "${SGLANG_CI_IMAGE_BUILD:-0}" != 1 ] || return 1
    [ "${CUSTOM_BUILD_SGL_KERNEL:-}" != true ] || return 1
    [ "${SGLANG_BUILD_RUST_EXTS:-}" = none ] || return 1
    local current
    current=$(image_fingerprint) || return 1
    [ "$IMAGE_FINGERPRINT" = "$current" ] || return 1
    bash "${SCRIPT_DIR}/ci_check_flashinfer_jit_cache.sh"
}

install_full_stack() {
    remove_conflicting_packages
    remove_stale_cuda12_nvidia_wheels
    uninstall_stale_flashinfer
    install_pytorch_stack
    setup_cargo_cache
    install_sglang
    release_cargo_cache_lock
    install_sglang_kernel
    install_flashinfer_cubin
    download_flashinfer_cache
    stabilize_flashinfer_jit_paths
    install_extra_deps
    install_msa
    install_nccl
}

main() {
    if [ "${SGLANG_CI_ROOTLESS:-0}" = "1" ]; then
        python3 "${SCRIPT_DIR}/rootless_runtime_contract.py" environment
    fi
    configure_environment "$@"
    detect_host
    if [ "${SGLANG_CI_ROOTLESS:-0}" != "1" ]; then
        kill_existing_processes
        cleanup_stale_shm
        repair_stale_nvidia_dkms
    fi
    install_apt_packages
    install_gdrcopy
    clean_site_packages
    require_prebuilt_rust_exts
    setup_pip_toolchain
    local reused=0
    if image_matches && install_checkout --no-deps --reinstall-package sglang; then
        echo "Reusing CUDA image dependencies for this checkout"
        install_sglang_kernel
        reused=1
    else
        install_full_stack
    fi
    prepare_runner
    setup_ld_library_path
    set_diffusion_cache_root
    if [ "$reused" = 1 ]; then
        if ! verify_imports; then
            echo "::warning::Image validation failed, retrying with the full install"
            install_full_stack
            setup_ld_library_path
            verify_imports
        fi
    else
        verify_imports
    fi
    if [ -n "$UV_VENV_COMPLETE_MARKER" ]; then
        if [ "${SGLANG_CI_IMAGE_BUILD:-0}" = 1 ]; then
            image_fingerprint > "$UV_VENV_COMPLETE_MARKER"
        else
            touch "$UV_VENV_COMPLETE_MARKER"
        fi
    fi
}

main "$@"
