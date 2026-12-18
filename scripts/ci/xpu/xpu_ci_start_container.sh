#!/bin/bash
set -euo pipefail

# Start the Intel XPU CI container (default name ci_sglang_xpu) using the intel/sglang-dev:latest
# image published by .github/workflows/release-docker-intel-xpu-nightly.yml.
#
# Pulls the :latest tag and starts a long-running container that subsequent
# steps `docker exec` into.

CONTAINER_NAME="ci_sglang_xpu"
IMAGE_REPO="intel/sglang-dev"
IMAGE_TAG="latest"
CUSTOM_IMAGE=""

while [[ $# -gt 0 ]]; do
  case $1 in
    --custom-image) CUSTOM_IMAGE="$2"; shift 2;;
    --container-name) CONTAINER_NAME="$2"; shift 2;;
    --image-tag) IMAGE_TAG="$2"; shift 2;;
    -h|--help)
      echo "Usage: $0 [OPTIONS]"
      echo "Options:"
      echo "  --custom-image IMAGE     Use a specific Docker image directly"
      echo "  --container-name NAME    Override container name (default: ${CONTAINER_NAME})"
      echo "  --image-tag TAG          Tag of ${IMAGE_REPO} to pull (default: ${IMAGE_TAG})"
      exit 0
      ;;
    *) echo "Unknown option $1"; exit 1;;
  esac
done

# Retry a command with exponential backoff. Usage: retry_with_backoff <max_attempts> <cmd...>
retry_with_backoff() {
  local max_attempts=$1; shift
  local attempt=1
  local wait_secs=30
  local jitter=$(( RANDOM % 30 ))
  while true; do
    if "$@"; then
      return 0
    fi
    if (( attempt >= max_attempts )); then
      echo "Error: '$*' failed after ${max_attempts} attempts" >&2
      return 1
    fi
    local sleep_time=$(( wait_secs + jitter ))
    echo "Attempt ${attempt}/${max_attempts} failed. Retrying in ${sleep_time}s..." >&2
    sleep "${sleep_time}"
    (( attempt++ ))
    (( wait_secs = wait_secs * 2 > 300 ? 300 : wait_secs * 2 ))
    jitter=$(( RANDOM % 30 ))
  done
}

# Authenticate to Docker Hub when credentials are present (avoids anonymous pull
# rate limits). Both vars are optional; falls back to unauthenticated pulls.
if [[ -n "${DOCKERHUB_INTEL_USERNAME:-}" && -n "${DOCKERHUB_INTEL_TOKEN:-}" ]]; then
  # The runners are long-lived and also run approved PR code: log in to a throwaway
  # config so the token never lands in the runner user's ~/.docker/config.json.
  # RUNNER_TEMP is emptied after every job, should the trap not run.
  DOCKER_CONFIG="$(mktemp -d "${RUNNER_TEMP:-/tmp}/docker-config.XXXXXX")"
  export DOCKER_CONFIG
  trap 'rm -rf "${DOCKER_CONFIG}"' EXIT
  echo "Logging in to Docker Hub..."
  if retry_with_backoff 6 sh -c 'echo "${DOCKERHUB_INTEL_TOKEN}" | docker login -u "${DOCKERHUB_INTEL_USERNAME}" --password-stdin >/dev/null 2>&1'; then
    echo "Docker Hub login successful"
  else
    echo "Warning: Docker Hub login failed after retries; continuing with unauthenticated pulls" >&2
  fi
fi

if [[ -n "${CUSTOM_IMAGE}" ]]; then
  IMAGE="${CUSTOM_IMAGE}"
  echo "Using custom image: ${IMAGE}"
else
  IMAGE="${IMAGE_REPO}:${IMAGE_TAG}"
  echo "Using image: ${IMAGE}"
fi
# Always pull so each stage runs the registry's current image; the cleanup
# step removes the image after the stage so the runner doesn't accumulate
# stale layers across runs.
retry_with_backoff 6 docker pull "${IMAGE}"

# Export the resolved image so the cleanup step can rmi the exact tag used.
if [[ -n "${GITHUB_ENV:-}" ]]; then
  echo "CI_SGLANG_XPU_IMAGE=${IMAGE}" >> "${GITHUB_ENV}"
fi

# Remove any stale container of the same name so re-runs are idempotent.
if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  echo "Removing existing container: ${CONTAINER_NAME}"
  docker rm -f "${CONTAINER_NAME}" >/dev/null
fi

VIDEO_GID=$(getent group video | cut -d: -f3)
RENDER_GID=$(getent group render | cut -d: -f3)

# Forward ZE_AFFINITY_MASK so each runner pins to its own GPU(s) (else all pile onto L0 dev 0).
# ONEAPI_DEVICE_SELECTOR keeps SYCL consistent with the L0-filtered devices; the
# mask renumbers them from 0, so level_zero:* exposes exactly the masked cards.
GPU_AFFINITY_ARGS=()
if [[ -n "${ZE_AFFINITY_MASK:-}" ]]; then
  echo "Pinning container to GPU(s) via ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK}"
  GPU_AFFINITY_ARGS+=(-e "ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK}")
  GPU_AFFINITY_ARGS+=(-e "ONEAPI_DEVICE_SELECTOR=level_zero:*")
else
  echo "Warning: ZE_AFFINITY_MASK is not set; container will default to GPU 0." >&2
  echo "         Set ZE_AFFINITY_MASK per runner to spread jobs across GPUs." >&2
fi

# PR jobs run the PR's code inside this container. Treat them as untrusted:
# no Hugging Face token, no writable host workspace, and no write access to caches
# that trusted runs (schedule, push, workflow_dispatch) read later. XPU_CI_UNTRUSTED=1|0 overrides.
case "${XPU_CI_UNTRUSTED:-}" in
  1|0) UNTRUSTED="${XPU_CI_UNTRUSTED}" ;;
  *)
    case "${GITHUB_EVENT_NAME:-}" in
      pull_request|pull_request_target) UNTRUSTED=1 ;;
      *) UNTRUSTED=0 ;;
    esac
    ;;
esac

HF_TOKEN_FILE="${HOME}/huggingface_token.txt"
HF_TOKEN_VALUE=""
if [[ "${UNTRUSTED}" == "1" ]]; then
  echo "Untrusted (PR) job: starting the container without a Hugging Face token."
  unset HF_TOKEN
elif [[ -n "${HF_TOKEN:-}" ]]; then
  HF_TOKEN_VALUE="${HF_TOKEN}"
elif [[ -r "${HF_TOKEN_FILE}" ]]; then
  HF_TOKEN_VALUE=$(cat "${HF_TOKEN_FILE}")
fi
# Self-hosted runners read the token from the host, not from a GitHub secret,
# so GitHub does not mask it. Register the mask with tracing off, so the echo
# line itself is never traced.
if [[ -n "${HF_TOKEN_VALUE}" && -n "${GITHUB_ACTIONS:-}" ]]; then
  { set +x; } 2>/dev/null
  echo "::add-mask::${HF_TOKEN_VALUE}"
fi
# Passed to docker by name (-e HF_TOKEN) so the value never shows in the argv.
if [[ -n "${HF_TOKEN_VALUE}" ]]; then
  export HF_TOKEN="${HF_TOKEN_VALUE}"
fi

# Hugging Face cache. Trusted runs mount the host cache read-write. Untrusted
# runs get an overlay: they read everything already cached, but every write
# (new downloads, or a PR rewriting a cached file) lands in a throwaway upper
# layer, so a PR can't plant files that a later trusted run loads.
HF_CACHE_HOST="${HOME}/.cache/huggingface"
mkdir -p "${HF_CACHE_HOST}"
HF_MOUNT_SRC="${HF_CACHE_HOST}"
if [[ "${UNTRUSTED}" == "1" ]]; then
  OVERLAY_ROOT="${HOME}/.cache/sglang-xpu-ci-pr-overlay"
  mkdir -p "${OVERLAY_ROOT}"
  # Held until this job's container exists, so a concurrent start never sees our
  # overlay without its container and removes it. Released on exit if we fail.
  exec {OVERLAY_LOCK_FD}>"${OVERLAY_ROOT}/.lock"
  flock "${OVERLAY_LOCK_FD}"
  # Drop overlays left by earlier PR runs whose container is gone.
  shopt -s nullglob
  for dir in "${OVERLAY_ROOT}"/*/; do
    name=$(basename "${dir}")
    if [[ "${name}" == "${CONTAINER_NAME}" ]] || ! docker ps -a --format '{{.Names}}' | grep -qx "${name}"; then
      docker volume rm -f "${name}-hf" >/dev/null 2>&1 || true
      docker run --rm -v "${OVERLAY_ROOT}:/o" busybox:latest rm -rf "/o/${name}" || true
    fi
  done
  shopt -u nullglob
  OVERLAY_DIR="${OVERLAY_ROOT}/${CONTAINER_NAME}"
  mkdir -p "${OVERLAY_DIR}/upper" "${OVERLAY_DIR}/work"
  # Hide tokens that trusted runs' `hf auth login` left in the host cache:
  # a 0/0 character device in the upper layer is an overlayfs whiteout.
  docker run --rm -v "${OVERLAY_DIR}/upper:/u" busybox:latest \
    sh -c 'mknod /u/token c 0 0 && mknod /u/stored_tokens c 0 0'
  HF_MOUNT_SRC="${CONTAINER_NAME}-hf"
  docker volume create --driver local \
    --opt type=overlay --opt device=overlay \
    --opt "o=lowerdir=${HF_CACHE_HOST},upperdir=${OVERLAY_DIR}/upper,workdir=${OVERLAY_DIR}/work" \
    "${HF_MOUNT_SRC}" >/dev/null
  echo "Using a throwaway overlay of the Hugging Face cache: ${HF_MOUNT_SRC}"
fi

# Persistent JIT kernel cache keyed by GPU mask + image ID (new image -> new
# cache; avoids dlopen of stale .so's like libsycl.so.8 after a torch bump).
if [[ -n "${XPU_KERNEL_CACHE_DIR:-}" ]]; then
  XPU_KERNEL_CACHE_HOST="${XPU_KERNEL_CACHE_DIR}"
else
  # `|| IMG_ID_SHORT=""` keeps pipefail from killing the script on inspect failure.
  IMG_ID_SHORT=$(docker image inspect --format '{{.Id}}' "${IMAGE}" 2>/dev/null \
    | sed 's/^sha256://' | cut -c1-12) || IMG_ID_SHORT=""
  # PR jobs compile into their own cache, so a PR can't leave a kernel .so
  # that a trusted run later loads.
  CACHE_ROOT="${HOME}/.cache/sglang-xpu-ci"
  [[ "${UNTRUSTED}" == "1" ]] && CACHE_ROOT="${HOME}/.cache/sglang-xpu-ci-pr"
  GPU_KEY="gpu${ZE_AFFINITY_MASK:-shared}"
  if [[ -n "${IMG_ID_SHORT}" ]]; then
    XPU_KERNEL_CACHE_HOST="${CACHE_ROOT}/kernel-cache-${GPU_KEY}-${IMG_ID_SHORT}"
    # Prune caches for other image IDs + the legacy unversioned dir (root-owned).
    shopt -s nullglob
    stale_siblings=("${CACHE_ROOT}"/kernel-cache-"${GPU_KEY}"-* "${CACHE_ROOT}/kernel-cache-${GPU_KEY}")
    shopt -u nullglob
    for sibling in "${stale_siblings[@]}"; do
      [[ -d "${sibling}" ]] || continue
      [[ "${sibling}" == "${XPU_KERNEL_CACHE_HOST}" ]] && continue
      echo "Pruning stale kernel cache: ${sibling}"
      docker run --rm -v "${CACHE_ROOT}:/c" busybox:latest \
        rm -rf "/c/$(basename "${sibling}")" || true
    done
  else
    # Throwaway per-run dir; legacy path may be poisoned. Next good run prunes it.
    echo "Warning: could not resolve image ID for ${IMAGE}; using throwaway cache." >&2
    XPU_KERNEL_CACHE_HOST="${CACHE_ROOT}/kernel-cache-${GPU_KEY}-unversioned-$$"
  fi
fi
mkdir -p "${XPU_KERNEL_CACHE_HOST}"/{triton,inductor,neo,sycl}
echo "Using persistent XPU kernel cache: ${XPU_KERNEL_CACHE_HOST}"

# Cap the cache (default 5 GiB); over-cap resets it via busybox (root-owned).
XPU_KERNEL_CACHE_MAX_MB="${XPU_KERNEL_CACHE_MAX_MB:-5120}"
cache_mb=$(du -sm "${XPU_KERNEL_CACHE_HOST}" 2>/dev/null | cut -f1)
if [[ -n "${cache_mb}" && "${cache_mb}" -gt "${XPU_KERNEL_CACHE_MAX_MB}" ]]; then
  echo "XPU kernel cache is ${cache_mb} MiB (> ${XPU_KERNEL_CACHE_MAX_MB} MiB cap); resetting it."
  docker run --rm -v "${XPU_KERNEL_CACHE_HOST}:/c" busybox:latest \
    sh -c 'rm -rf /c/triton /c/inductor /c/neo /c/sycl' || true
  mkdir -p "${XPU_KERNEL_CACHE_HOST}"/{triton,inductor,neo,sycl}
fi

# Untrusted jobs get a copy of the checkout instead of a bind mount, so root in the
# container can't plant files (e.g. .git/hooks) that later run on the host.
WORKSPACE_MOUNT=(-v "${GITHUB_WORKSPACE:-$PWD}:/sglang-checkout")
if [[ "${UNTRUSTED}" == "1" ]]; then
  WORKSPACE_MOUNT=()
fi

echo "Launching container: ${CONTAINER_NAME} from ${IMAGE}"
# SGLANG_SERVER_LAUNCH_TIMEOUT=36000 matches /data/pgirijal/scripts/setup_upstream_env.sh:
# 4-GPU MoE loads (Qwen3.5-35B-A3B, gemma-4-26B-A4B, ...) on Arc Pro B60 can
# take >1h from a cold HF cache, so give sglang server startup a 10h ceiling.
# SYCL_CACHE_PERSISTENT=0: the SYCL runtime's persistent kernel cache mishandles
# torch 2.13's XPU aten.topk kernel on compute-runtime 26.05 / IGC 2.28 -- reload
# segfaults inside libsycl. Keep off until Intel ships a fix in newer runtimes.
# UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1: with copy offload on, a new process's first
# H2D copy intermittently deadlocks on the copy engine (bcs and ccs both parked
# in MI_SEMAPHORE_WAIT) and urEventWait blocks forever; keep copies on ccs.
# SYS_PTRACE: Level Zero IPC (NIXL's UCX ze_ipc and Mooncake's XPU transport) maps
# the peer's device memory via pidfd_getfd(), which needs ptrace rights. Without
# them NIXL fails with EPERM and Mooncake stops copying KV card to card.
docker run -dt \
  --shm-size 8g \
  --cap-add SYS_PTRACE \
  --group-add 992 \
  ${VIDEO_GID:+--group-add "${VIDEO_GID}"} \
  ${RENDER_GID:+--group-add "${RENDER_GID}"} \
  --device /dev/dri \
  -v /dev/dri/by-path:/dev/dri/by-path \
  -v "${HF_MOUNT_SRC}:/root/.cache/huggingface" \
  "${WORKSPACE_MOUNT[@]}" \
  -v "${XPU_KERNEL_CACHE_HOST}:/root/.cache/sglang-xpu" \
  ${HF_TOKEN_VALUE:+-e HF_TOKEN} \
  -e SGLANG_SERVER_LAUNCH_TIMEOUT=36000 \
  -e TRITON_CACHE_DIR=/root/.cache/sglang-xpu/triton \
  -e TORCHINDUCTOR_CACHE_DIR=/root/.cache/sglang-xpu/inductor \
  -e NEO_CACHE_DIR=/root/.cache/sglang-xpu/neo \
  -e NEO_CACHE_PERSISTENT=1 \
  -e SYCL_CACHE_DIR=/root/.cache/sglang-xpu/sycl \
  -e SYCL_CACHE_PERSISTENT=0 \
  -e UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1 \
  "${GPU_AFFINITY_ARGS[@]}" \
  --name "${CONTAINER_NAME}" \
  "${IMAGE}"

# The container now marks our overlay as in use; let other starts clean up.
if [[ -n "${OVERLAY_LOCK_FD:-}" ]]; then
  exec {OVERLAY_LOCK_FD}>&-
fi

if [[ "${UNTRUSTED}" == "1" ]]; then
  # docker cp copies symlinks as links and does not follow them out of the checkout.
  docker cp "${GITHUB_WORKSPACE:-$PWD}/." "${CONTAINER_NAME}:/sglang-checkout"
fi

# Mark the workspace mount as a safe directory so git operations as root
# inside the container don't trip the cross-user repo guard.
docker exec "${CONTAINER_NAME}" git config --global --add safe.directory /sglang-checkout || true

# Pre-warm the HF cache for models used by tests that time out on cold download.
# popen_launch_server's inner timeout counts network time, so a slow HF Hub can
# eat the whole window before shard loading begins. Best-effort: on failure the
# test still tries a live download.
# No `hf auth login`: it writes the token into the mounted cache on the host.
# The HF_TOKEN environment variable is enough for downloads.
for model in \
    "meta-llama/Llama-3.2-1B-Instruct" \
    "rescommons/SpecForge-EAGLE3-Llama-3.2-1B-Instruct" \
    "Qwen/Qwen3-0.6B" \
    "Qwen/Qwen3-8B" \
    "deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct"; do
  echo "Pre-downloading HF model: ${model}"
  docker exec "${CONTAINER_NAME}" /opt/venv/bin/hf download "${model}" \
    >/dev/null 2>&1 || echo "Warning: pre-download of ${model} failed; test will retry online" >&2
done
