#!/bin/bash
set -euo pipefail
# Container the CI steps run in. Spur jobs that share a node give each job its
# own; everywhere else it stays ci_sglang.
CI_CONTAINER_NAME="${CI_CONTAINER_NAME:-ci_sglang}"

# Detect GPU family from hostname (e.g., linux-mi35x-gpu-1-xxxxx-runner-zzzzz)
HOSTNAME_VALUE=$(hostname)
GPU_FAMILY=""

# Host names look like: linux-mi35x-gpu-1-xxxxx-runner-zzzzz
# Non-ARC runners have no such hostname and set AMD_CI_GPU_ARCH instead.
if [[ -n "${AMD_CI_GPU_ARCH:-}" ]]; then
  GPU_FAMILY="${AMD_CI_GPU_ARCH}"
  echo "Using GPU family from AMD_CI_GPU_ARCH: ${GPU_FAMILY}"
elif [[ "${HOSTNAME_VALUE}" =~ ^linux-(mi[0-9]+[a-z]*)-gpu-[0-9]+ ]]; then
  GPU_FAMILY="${BASH_REMATCH[1]}"
  echo "Detected GPU family from hostname: ${GPU_FAMILY}"
else
  echo "Warning: could not parse GPU family from '${HOSTNAME_VALUE}'"
fi

WORKDIR="/sglang-checkout/test"
declare -A ENV_MAP=(
  [SGLANG_IS_IN_CI_AMD]=1
  [SGLANG_IS_IN_CI]=1
  # Disabled on AMD: the async-assert probes (#27461) fire torch._assert_async in
  # the MXFP4 EAGLE-MTP decode path and abort the queue with an HSA hardware
  # exception.
  [SGLANG_ENABLE_ASYNC_ASSERT]=0
  [SGLANG_USE_AITER]=1
)

# Conditionally add GPU_ARCHS only for mi35x
if [[ "${GPU_FAMILY}" == "mi35x" ]]; then
  ENV_MAP[GPU_ARCHS]="gfx950"
fi

# The download-sgl-router action puts the binary in the workspace, which the
# container mounts at /sglang-checkout.
if [[ -n "${SGLANG_TEST_PD_ROUTER_BINARY:-}" && -n "${GITHUB_WORKSPACE:-}" ]]; then
  router="/sglang-checkout${SGLANG_TEST_PD_ROUTER_BINARY#"${GITHUB_WORKSPACE}"}"
  # A router built on the runner can require a newer glibc than the ROCm
  # container ships. Keep testing the checkout, including any router changes.
  if ! probe=$(docker exec "$CI_CONTAINER_NAME" "$router" --version 2>&1); then
    echo "$probe" >&2
    if [[ "$probe" != *GLIBC_*"not found"* ]]; then
      exit 1
    fi
    echo "Rebuilding sgl-router against the CI container's glibc"
    router_dir=$(docker exec "$CI_CONTAINER_NAME" mktemp -d /tmp/sgl-router.XXXXXXXX)
    router="$router_dir/sgl-router"
    docker exec "$CI_CONTAINER_NAME" bash /sglang-checkout/sgl-router/scripts/build.sh "$router"
  fi
  ENV_MAP[SGLANG_TEST_PD_ROUTER_BINARY]="$router"
fi

# Parse -w/--workdir and -e ENV=VAL
while [[ $# -gt 0 ]]; do
  case "$1" in
    -w|--workdir)
      WORKDIR="$2"
      shift 2
      ;;
    -e)
      IFS="=" read -r key val <<< "$2"
      ENV_MAP["$key"]="$val"
      shift 2
      ;;
    --)
      shift
      break
      ;;
    *)
      break
      ;;
  esac
done

# Build final ENV_ARGS
ENV_ARGS=()
for key in "${!ENV_MAP[@]}"; do
  ENV_ARGS+=("-e" "$key=${ENV_MAP[$key]}")
done

# Run docker exec with retry logic for HuggingFace network/download issues
# When HF model downloads fail due to network timeouts or rate limits,
# retrying with HF_HUB_OFFLINE=1 uses cached models from previous downloads.
#
# First attempt: normal mode (allows HF downloads)
if docker exec \
  -w "$WORKDIR" \
  "${ENV_ARGS[@]}" \
  "$CI_CONTAINER_NAME" "$@"; then
  exit 0
else
  FIRST_EXIT_CODE=$?
fi

echo "First attempt failed with exit code $FIRST_EXIT_CODE"

# Skip retry for test failures that won't be fixed by offline mode:
#   - Exit 1: Test assertion failures (accuracy below threshold)
#   - Exit 137 (128+9): Process killed by OOM
#   - Exit 255: Test suite completed with test errors
# Only retry for other exit codes (e.g., network timeouts, HF download failures)
if [[ "$FIRST_EXIT_CODE" -eq 1 || "$FIRST_EXIT_CODE" -eq 137 || "$FIRST_EXIT_CODE" -eq 255 ]]; then
  echo "Exit code $FIRST_EXIT_CODE indicates test failure (not network issue), not retrying"
  exit $FIRST_EXIT_CODE
fi

echo "Retrying with HF_HUB_OFFLINE=1 (offline mode to use cached models)..."

# Second attempt: force HF offline mode to avoid network timeouts
docker exec \
  -w "$WORKDIR" \
  "${ENV_ARGS[@]}" \
  -e HF_HUB_OFFLINE=1 \
  "$CI_CONTAINER_NAME" "$@"
