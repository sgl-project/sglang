#!/bin/bash
set -euo pipefail
# Container the CI steps run in. Spur jobs that share a node give each job its
# own; everywhere else it stays ci_sglang.
CI_CONTAINER_NAME="${CI_CONTAINER_NAME:-ci_sglang}"

# Get version from git tags
SGLANG_VERSION="v0.5.5"   # Default version, will be overridden if git tags are found

# List the release tags on origin rather than fetching them: `git fetch --tags`
# also pulls every branch head (~30 s per job) just to read one tag name.
# The shared helper sorts stable/post releases above rc tags.
VERSION_FROM_TAG=$(python3 scripts/release/get_version_tag.py --tag-only --remote || true)
if [ -n "$VERSION_FROM_TAG" ]; then
  SGLANG_VERSION="$VERSION_FROM_TAG"
  echo "Using SGLang version from git tags: $SGLANG_VERSION"
else
  echo "Warning: Failed to list version tags on origin; using default $SGLANG_VERSION" >&2
fi


# Default base tags (can be overridden by command line arguments).
# Keep this aligned with the default AMD PR and Nightly CI lane.
ROCM_VERSION="rocm10"
DEFAULT_MI30X_BASE_TAG="${SGLANG_VERSION}-${ROCM_VERSION}-mi30x"
DEFAULT_MI35X_BASE_TAG="${SGLANG_VERSION}-${ROCM_VERSION}-mi35x"
LOCAL_DOCKER_REGISTRY="10.44.14.109:5000"

# Parse command line arguments
MI30X_BASE_TAG="${DEFAULT_MI30X_BASE_TAG}"
MI35X_BASE_TAG="${DEFAULT_MI35X_BASE_TAG}"
CUSTOM_IMAGE="${AMD_CI_IMAGE:-}"
BUILD_FROM_DOCKERFILE=""
GPU_ARCH_BUILD=""

while [[ $# -gt 0 ]]; do
  case $1 in
    --mi30x-base-tag) MI30X_BASE_TAG="$2"; shift 2;;
    --mi35x-base-tag) MI35X_BASE_TAG="$2"; shift 2;;
    --custom-image) CUSTOM_IMAGE="$2"; shift 2;;
    --build-from-dockerfile) BUILD_FROM_DOCKERFILE="1"; shift;;
    --gpu-arch) GPU_ARCH_BUILD="$2"; shift 2;;
    --rocm-version)
      ROCM_VERSION="$2"
      MI30X_BASE_TAG="${SGLANG_VERSION}-${ROCM_VERSION}-mi30x"
      MI35X_BASE_TAG="${SGLANG_VERSION}-${ROCM_VERSION}-mi35x"
      echo "Using ROCm version override: ${ROCM_VERSION}"
      shift 2;;
    -h|--help)
      echo "Usage: $0 [OPTIONS]"
      echo "Options:"
      echo "  --mi30x-base-tag TAG       Override MI30x base image tag"
      echo "  --mi35x-base-tag TAG       Override MI35x base image tag"
      echo "  --custom-image IMAGE       Use a specific Docker image directly (or set AMD_CI_IMAGE)"
      echo "  --build-from-dockerfile    Build image from docker/rocm.Dockerfile"
      echo "  --gpu-arch ARCH            GPU architecture for Dockerfile build (e.g., gfx950-rocm1000)"
      echo "  --rocm-version VERSION     Override ROCm version for image lookup (e.g., rocm10)"
      echo ""
      echo "Environment:"
      echo "  ENABLE_CACHE_HOST=1|0"
      echo "      Mount the host cache (AMD_CI_CACHE_HOST) to /sgl-data. Defaults to 1 when AMD_CI_CACHE_HOST is set or RUNNER_NAME contains 300, 325 or 35x, otherwise 0. Missing host cache falls back to container-local /sgl-data."
      echo "  AMD_CI_CACHE_HOST=PATH"
      echo "      Host directory for the persistent cache. Default: /home/runner/sglang-data."
      echo "  AMD_CI_GPU_ARCH=mi35x|mi30x"
      echo "      GPU architecture for runners whose hostname is not linux-<arch>-gpu-N (non-ARC hosts)."
      exit 0
      ;;
    *) echo "Unknown option $1"; exit 1;;
  esac
done



# Detect GPU architecture from the Kubernetes runner hostname
HOSTNAME_VALUE=$(hostname)
GPU_ARCH="mi30x"   # default

# Host names look like: linux-mi35x-gpu-1-xxxxx-runner-zzzzz
# Non-ARC runners have no such hostname and set AMD_CI_GPU_ARCH instead.
if [[ -n "${AMD_CI_GPU_ARCH:-}" ]]; then
  GPU_ARCH="${AMD_CI_GPU_ARCH}"
  echo "Using GPU architecture from AMD_CI_GPU_ARCH: ${GPU_ARCH}"
elif [[ "${HOSTNAME_VALUE}" =~ ^linux-(mi[0-9]+[a-z]*)-gpu-[0-9]+ ]]; then
  GPU_ARCH="${BASH_REMATCH[1]}"
  echo "Detected GPU architecture from hostname: ${GPU_ARCH}"
else
  echo "Warning: could not parse GPU architecture from '${HOSTNAME_VALUE}', defaulting to ${GPU_ARCH}"
fi

# Normalise / collapse architectures we don't yet build specifically for
case "${GPU_ARCH}" in
  mi35x)
    echo "Runner uses ${GPU_ARCH}; will fetch mi35x image."
    ;;
  mi30x|mi300|mi325)
    echo "Runner uses ${GPU_ARCH}; will fetch mi30x image."
    GPU_ARCH="mi30x"
    ;;
  *)
    echo "Runner architecture '${GPU_ARCH}' unrecognised; defaulting to mi30x image." >&2
    GPU_ARCH="mi30x"
    ;;
esac


# Set up DEVICE_FLAG based on Kubernetes pod info. AMD_CI_RENDER_DEVICES (space-
# separated /dev/dri/renderD* paths) does the same for Spur jobs that hold only
# some of a node's GPUs; unset, nothing changes.
if [[ -n "${AMD_CI_RENDER_DEVICES:-}" ]]; then
  DEVICE_FLAG=""
  for dev in ${AMD_CI_RENDER_DEVICES}; do
    DEVICE_FLAG+=" --device ${dev}"
  done
elif [[ -f /etc/podinfo/gha-render-devices ]]; then
  DEVICE_FLAG=$(cat /etc/podinfo/gha-render-devices)
else
  DEVICE_FLAG="--device /dev/dri"
fi

# Retry a command with exponential backoff. Usage: retry_with_backoff <max_attempts> <cmd...>
retry_with_backoff() {
  local max_attempts=$1; shift
  local attempt=1
  local wait_secs=30
  # Add jitter (0-30s) so concurrent jobs don't all retry at the same instant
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
    echo "Attempt ${attempt}/${max_attempts} failed. Retrying in ${sleep_time}s…" >&2
    sleep "${sleep_time}"
    (( attempt++ ))
    (( wait_secs = wait_secs * 2 > 300 ? 300 : wait_secs * 2 ))
    jitter=$(( RANDOM % 30 ))
  done
}

# Authenticate to Docker Hub to avoid anonymous pull rate limits.
# Credentials are optional; when absent we fall back to unauthenticated pulls.
if [[ -n "${DOCKERHUB_AMD_USERNAME:-}" && -n "${DOCKERHUB_AMD_TOKEN:-}" ]]; then
  echo "Logging in to Docker Hub…"
  if retry_with_backoff 6 sh -c 'echo "${DOCKERHUB_AMD_TOKEN}" | docker login -u "${DOCKERHUB_AMD_USERNAME}" --password-stdin >/dev/null 2>&1'; then
    echo "Docker Hub login successful"
  else
    echo "Warning: Docker Hub login failed after retries; continuing with unauthenticated pulls" >&2
  fi
fi

# Find the latest image
find_latest_image() {
  local gpu_arch=$1
  local base_tag days_back image_tag image_id remote_tags

  case "${gpu_arch}" in
      mi30x) base_tag="${MI30X_BASE_TAG}" ;;
      mi35x) base_tag="${MI35X_BASE_TAG}" ;;
      *)     echo "Error: unsupported GPU architecture '${gpu_arch}'" >&2; return 1 ;;
  esac

  # Prefer the newest date, checking both local and remote before falling back.
  for days_back in {0..6}; do
    image_tag="${base_tag}-$(date -d "${days_back} days ago" +%Y%m%d)"
    image_id=$(docker images -q "rocm/sgl-dev:${image_tag}")
    if [[ -n "$image_id" ]]; then
      echo "Found cached image locally: rocm/sgl-dev:${image_tag}" >&2
      echo "rocm/sgl-dev:${image_tag}"
      return 0
    fi
    echo "Checking for image: rocm/sgl-dev:${image_tag}" >&2
    if docker manifest inspect "rocm/sgl-dev:${image_tag}" >/dev/null 2>&1; then
      echo "Found available image: rocm/sgl-dev:${image_tag}" >&2
      echo "rocm/sgl-dev:${image_tag}"
      return 0
    fi
    echo "Image unavailable: rocm/sgl-dev:${image_tag}; checking older dates" >&2
  done

  # Docker Hub's `name=` filter is fuzzy; only accept official version tags.
  echo "Exact version not found. Searching remote registry for versioned ${ROCM_VERSION}-${gpu_arch} images…" >&2
  for days_back in {0..6}; do
    local target_date=$(date -d "${days_back} days ago" +%Y%m%d)
    local sgl_tag_regex="^v[0-9][A-Za-z0-9._-]*-${ROCM_VERSION}-${gpu_arch}-${target_date}$"
    remote_tags=$(curl -s "https://registry.hub.docker.com/v2/repositories/rocm/sgl-dev/tags?page_size=100&name=${ROCM_VERSION}-${gpu_arch}-${target_date}" 2>/dev/null | grep -o '"name":"[^"]*"' | cut -d'"' -f4 | while read -r tag; do
      if [[ "${tag}" =~ ${sgl_tag_regex} ]]; then
        echo "${tag}"
        break
      fi
    done || true)
    if [[ -n "$remote_tags" ]]; then
      echo "Found available image: rocm/sgl-dev:${remote_tags}" >&2
      echo "rocm/sgl-dev:${remote_tags}"
      return 0
    fi
  done

  echo "No recent images found. Searching cached local versioned images matching ROCm+arch…" >&2
  local any_local
  any_local=$(docker images --format '{{.Repository}}:{{.Tag}}' --filter "reference=rocm/sgl-dev:v*-${ROCM_VERSION}-${gpu_arch}-*" | while read -r image; do
    local tag="${image#rocm/sgl-dev:}"
    if [[ "${tag}" =~ ^v[0-9][A-Za-z0-9._-]*-${ROCM_VERSION}-${gpu_arch}-[0-9]{8}$ ]]; then
      echo "${image}"
    fi
  done | sort -r | head -n 1)
  if [[ -n "$any_local" ]]; then
      echo "Using cached fallback image: ${any_local}" >&2
      echo "${any_local}"
      return 0
  fi

  echo "Error: no ${gpu_arch} image found in the last 7 days for base ${base_tag}" >&2
  echo "Using hard-coded fallback for ${ROCM_VERSION}…" >&2
  case "${ROCM_VERSION}" in
    rocm720)
      if [[ "${gpu_arch}" == "mi35x" ]]; then
        echo "rocm/sgl-dev:v0.5.8.post1-rocm720-mi35x-20260211-preview"
      else
        echo "rocm/sgl-dev:v0.5.8.post1-rocm720-mi30x-20260211-preview"
      fi
      ;;
    *)
      echo "Error: no hard-coded fallback available for ${ROCM_VERSION}" >&2
      return 1
      ;;
  esac
}

# Determine which image to use
if [[ -n "${CUSTOM_IMAGE}" ]]; then
  # Use explicitly provided custom image
  IMAGE="${CUSTOM_IMAGE}"
  echo "Using custom image: ${IMAGE}"
  if [[ "${IMAGE}" == "${LOCAL_DOCKER_REGISTRY}/"* ]]; then
    docker pull "${IMAGE}"
  else
    retry_with_backoff 6 docker pull "${IMAGE}"
  fi
elif [[ -n "${BUILD_FROM_DOCKERFILE}" ]]; then
  # Build image from Dockerfile
  if [[ -z "${GPU_ARCH_BUILD}" ]]; then
    echo "Error: --gpu-arch is required when using --build-from-dockerfile" >&2
    exit 1
  fi

  DOCKERFILE_DIR="${GITHUB_WORKSPACE:-$PWD}/docker"
  DOCKERFILE="${DOCKERFILE_DIR}/rocm.Dockerfile"

  if [[ ! -f "${DOCKERFILE}" ]]; then
    echo "Error: Dockerfile not found at ${DOCKERFILE}" >&2
    exit 1
  fi

  IMAGE="sglang-ci:${GPU_ARCH_BUILD}-$(date +%Y%m%d)"
  echo "Building Docker image from ${DOCKERFILE} with GPU_ARCH=${GPU_ARCH_BUILD}..."

  # Pass full GPU_ARCH (e.g., gfx950-rocm1000) - Dockerfile handles stripping suffix
  docker build \
    --build-arg GPU_ARCH="${GPU_ARCH_BUILD}" \
    --build-arg SGL_BRANCH="main" \
    -t "${IMAGE}" \
    -f "${DOCKERFILE}" \
    "${DOCKERFILE_DIR}"
  echo "Successfully built image: ${IMAGE}"
else
  # Find the latest pre-built image
  IMAGE=$(find_latest_image "${GPU_ARCH}")
  # Temporarily bypass the shared local registry while concurrent CI pulls
  # saturate it. Keep using the authenticated, retried public-registry path.
  retry_with_backoff 6 docker pull "${IMAGE}"
fi

# Non-ARC hosts have no /home/runner; setting AMD_CI_CACHE_HOST also turns the mount on.
CACHE_HOST="${AMD_CI_CACHE_HOST:-/home/runner/sglang-data}"
if [[ -z "${ENABLE_CACHE_HOST:-}" && -n "${AMD_CI_CACHE_HOST:-}" ]]; then
  ENABLE_CACHE_HOST="1"
fi
if [[ -z "${ENABLE_CACHE_HOST:-}" ]]; then
  RUNNER_NAME_LOWER="${RUNNER_NAME:-}"
  RUNNER_NAME_LOWER="${RUNNER_NAME_LOWER,,}"
  if [[ "${RUNNER_NAME_LOWER}" == *300* || "${RUNNER_NAME_LOWER}" == *325* || "${RUNNER_NAME_LOWER}" == *35x* ]]; then
    ENABLE_CACHE_HOST="1"
  else
    ENABLE_CACHE_HOST="0"
  fi
fi
case "${ENABLE_CACHE_HOST,,}" in
  1|true|yes|on|pvc|persistent)
    if [[ -d "$CACHE_HOST" ]]; then
      CACHE_VOLUME="-v $CACHE_HOST:/sgl-data"
      echo "Mounting persistent CI data: ${CACHE_HOST} -> /sgl-data"
    else
      CACHE_VOLUME=""
      echo "Warning: ${CACHE_HOST} does not exist; using container-local /sgl-data." >&2
    fi
    ;;
  0|false|no|off|"")
    CACHE_VOLUME=""
    echo "Not mounting ${CACHE_HOST}; /sgl-data will be container-local."
    ;;
  *)
    echo "Error: unsupported ENABLE_CACHE_HOST='${ENABLE_CACHE_HOST}'" >&2
    echo "Use 1/true/pvc/persistent or 0/false/off." >&2
    exit 1
    ;;
esac

echo "Launching container: $CI_CONTAINER_NAME"
docker run -dt --user root --device=/dev/kfd ${DEVICE_FLAG} \
  --ulimit nofile=65536:65536 \
  -v "${GITHUB_WORKSPACE:-$PWD}:/sglang-checkout" \
  $CACHE_VOLUME \
  --group-add video \
  --shm-size 32g \
  --cap-add=SYS_PTRACE \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  -e HF_HOME=/sgl-data/hf-cache \
  -e HF_HUB_ETAG_TIMEOUT=300 \
  -e HF_HUB_DOWNLOAD_TIMEOUT=300 \
  -e MIOPEN_USER_DB_PATH=/sgl-data/miopen-cache \
  -e MIOPEN_CUSTOM_CACHE_DIR=/sgl-data/miopen-cache \
  -e PYTHONPATH="/opt/tilelang:${PYTHONPATH:-}" \
  --security-opt seccomp=unconfined \
  -w /sglang-checkout \
  --name "$CI_CONTAINER_NAME" \
  "${IMAGE}"

docker exec "$CI_CONTAINER_NAME" mkdir -p \
  /sgl-data/hf-cache/hub \
  /sgl-data/pip-cache \
  /sgl-data/miopen-cache

# The checkout is owned by the runner (non-root) but the container runs as
# root.  Git >= 2.35.2 rejects cross-user repos; mark the mount as safe so
# setuptools-scm / vcs_versioning can resolve the package version.
docker exec "$CI_CONTAINER_NAME" git config --global --add safe.directory /sglang-checkout

# [test-only] MI325 PVC probe: does the Docker daemon bind the same volume the runner sees, and does it persist across jobs?
if [[ -n "$CACHE_VOLUME" ]]; then
  PROBE=".ci-probe/${GITHUB_RUN_ID:-x}-${GITHUB_JOB:-x}-$(hostname)"
  echo "=== cache probe: runner side ==="
  grep " ${CACHE_HOST} " /proc/mounts || echo "runner: ${CACHE_HOST} is not a mountpoint"
  df -h "$CACHE_HOST" || true
  echo "=== cache probe: container side ==="
  docker exec "$CI_CONTAINER_NAME" sh -c "grep ' /sgl-data ' /proc/mounts; df -h /sgl-data; ls -la /sgl-data/.ci-probe 2>/dev/null; ls /sgl-data/hf-cache/hub 2>/dev/null | head -40; mkdir -p /sgl-data/.ci-probe && touch /sgl-data/$PROBE" || true
  if [[ -e "${CACHE_HOST}/${PROBE}" ]]; then
    echo "CACHE PROBE: SHARED (runner sees the file the container wrote)"
  else
    echo "CACHE PROBE: NOT SHARED (docker bound a different ${CACHE_HOST})"
  fi
fi

# [test-only] egress probe: why does Python time out where curl succeeds?
PROBE_HOST=is1-ssl.mzstatic.com
cat > /tmp/tls_probe.py <<'PY'
import socket, ssl, sys, time
host = sys.argv[1]
print("python", sys.version.split()[0], "|", ssl.OPENSSL_VERSION)
ip = socket.getaddrinfo(host, 443, socket.AF_INET, socket.SOCK_STREAM)[0][4][0]
print("resolved", ip)
def tls(label, curve=None, pad=None):
    t = time.time()
    try:
        s = socket.create_connection((ip, 443), timeout=10)
        tcp = time.time() - t
        ctx = ssl.create_default_context()
        if curve:
            ctx.set_ecdh_curve(curve)
        ss = ctx.wrap_socket(s, server_hostname=host)
        print(f"{label}: tcp={tcp:.3f}s tls_ok={time.time()-t:.3f}s {ss.version()} {ss.cipher()[0]}")
        ss.close()
    except Exception as e:
        print(f"{label}: {type(e).__name__} {e} after {time.time()-t:.2f}s")
tls("default groups")
tls("X25519 only", curve="X25519")
tls("prime256v1 only", curve="prime256v1")
PY
for where in runner container; do
  echo "=== tls probe: $where ==="
  if [[ $where == runner ]]; then
    command -v python3 >/dev/null && python3 /tmp/tls_probe.py "$PROBE_HOST" || echo "no python3 on runner"
    echo "runner eth0 mtu=$(cat /sys/class/net/eth0/mtu 2>/dev/null)"
  else
    docker cp /tmp/tls_probe.py "$CI_CONTAINER_NAME":/tmp/tls_probe.py && docker exec "$CI_CONTAINER_NAME" python3 /tmp/tls_probe.py "$PROBE_HOST" || true
    docker exec "$CI_CONTAINER_NAME" sh -c 'curl -V | head -1; openssl version; echo container eth0 mtu=$(cat /sys/class/net/eth0/mtu)' || true
  fi
done
echo "=== fresh containers: default bridge (mtu 1500) vs mtu1450 network ==="
docker network create --opt com.docker.network.driver.mtu=1450 mtu1450 >/dev/null 2>&1 || true
for net in bridge mtu1450; do
  for i in 1 2; do
    echo "--- $net try $i"
    docker run -i --rm --network "$net" "${IMAGE}" sh -c 'echo eth0 mtu=$(cat /sys/class/net/eth0/mtu); python3 - '"$PROBE_HOST" < /tmp/tls_probe.py 2>&1 | grep -v '^python' || true
  done
done
echo "=== dind MTU ==="
docker network inspect bridge --format '{{json .Options}}' 2>/dev/null || true
[[ "${GITHUB_JOB:-}" == base-a-test-1-gpu-small-amd ]] && { echo "probe-only run, stopping"; exit 1; }
