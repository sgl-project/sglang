#!/usr/bin/env bash
# Build sgl-deep-ep-v25 (DeepEP 2.5, imported as `deep_ep_v25`) wheels in a
# CUDA-versioned manylinux container.
#
# Usage:
#   build_sgl_deepep_v25.sh <python-version> <cuda-version> <deepep-source> [architecture]
#
# Writes CUDA-tagged wheels to <deepep-source>/dist, plus PyPI-ready wheels
# without the local CUDA version in <deepep-source>/dist-pypi.

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: build_sgl_deepep_v25.sh <python-version> <cuda-version> <deepep-source> [architecture]

  python-version:     3.11, 3.12, or 3.13
  cuda-version:       13.2 (published to PyPI) or 13.4 (published to the sglang wheel
                      index); DeepEP 2.5 needs CUDA 13.1 or newer
  deepep-source:      DeepEP checkout containing the sgl_deep_ep_v25 package (sgl-deepep-v25)
  architecture:       x86_64 or aarch64 (defaults to the current machine)

Set SGL_DEEP_EP_V25_VERSION to override the checked-in package version.
Set TORCH_VERSION to override the PyTorch version (default 2.15.0) the wheel is
built against; it comes from the PyTorch index of the CUDA version (cu132 or cu134).
EOF
}

if [[ $# -lt 3 || $# -gt 4 ]]; then
    usage >&2
    exit 2
fi

PYTHON_VERSION="$1"
CUDA_VERSION="$2"
DEEPEP_SOURCE="$(cd "$3" && pwd)"
ARCHITECTURE="${4:-$(uname -m)}"

if [[ "${ARCHITECTURE}" == arm64 ]]; then
    ARCHITECTURE=aarch64
fi

case "${PYTHON_VERSION}" in
    3.11|3.12|3.13) ;;
    *)
        echo "Unsupported Python version: ${PYTHON_VERSION}" >&2
        exit 2
        ;;
esac

case "${CUDA_VERSION}" in
    13.2)
        CUDA_TAG=cu132
        ;;
    13.4)
        CUDA_TAG=cu134
        ;;
    *)
        echo "Unsupported CUDA version: ${CUDA_VERSION}" >&2
        exit 2
        ;;
esac

case "${ARCHITECTURE}" in
    x86_64)
        BASE_IMAGE=pytorch/manylinux2_28-builder
        ;;
    aarch64)
        BASE_IMAGE=pytorch/manylinuxaarch64-builder
        ;;
    *)
        echo "Unsupported architecture: ${ARCHITECTURE}" >&2
        exit 2
        ;;
esac

for required_file in setup.py deep_ep/__init__.py sgl_deep_ep_v25/build_sgl_deep_ep_v25.sh sgl_deep_ep_v25/setup.py sgl_deep_ep_v25/VERSION; do
    if [[ ! -f "${DEEPEP_SOURCE}/${required_file}" ]]; then
        echo "DeepEP source is missing ${required_file}: ${DEEPEP_SOURCE}" >&2
        exit 1
    fi
done
if ! command -v docker >/dev/null; then
    echo "docker is required to build sgl-deep-ep-v25" >&2
    exit 1
fi

PYTHON_TAG="cp${PYTHON_VERSION//.}-cp${PYTHON_VERSION//.}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPOSITORY_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DOCKERFILE="${REPOSITORY_ROOT}/docker/sgl-deep-ep-v25.Dockerfile"
IMAGE_TAG="sgl-deep-ep-v25-builder:cuda${CUDA_VERSION}-${PYTHON_TAG}-${ARCHITECTURE}"
DIST_DIR="${DEEPEP_SOURCE}/dist"
PYPI_DIST_DIR="${DEEPEP_SOURCE}/dist-pypi"

mkdir -p "${DIST_DIR}" "${PYPI_DIST_DIR}"

echo "----------------------------------------"
echo "Python:            ${PYTHON_VERSION} (${PYTHON_TAG})"
echo "CUDA:              ${CUDA_VERSION} (${CUDA_TAG})"
echo "Architecture:      ${ARCHITECTURE}"
echo "Base image:        ${BASE_IMAGE}:cuda${CUDA_VERSION}"
echo "DeepEP source:     ${DEEPEP_SOURCE}"
echo "Builder image:     ${IMAGE_TAG}"
echo "----------------------------------------"

docker build \
    --file "${DOCKERFILE}" \
    --build-arg BASE_IMAGE="${BASE_IMAGE}" \
    --build-arg CUDA_VERSION="${CUDA_VERSION}" \
    --build-arg CUDA_TAG="${CUDA_TAG}" \
    --build-arg PYTHON_TAG="${PYTHON_TAG}" \
    --build-arg ARCHITECTURE="${ARCHITECTURE}" \
    --build-arg TORCH_VERSION="${TORCH_VERSION:-2.15.0}" \
    --tag "${IMAGE_TAG}" \
    --network=host \
    "${REPOSITORY_ROOT}/docker"

docker run --rm \
    --network=host \
    --env ARCHITECTURE="${ARCHITECTURE}" \
    --env CUDA_TAG="${CUDA_TAG}" \
    --env CUDA_VERSION="${CUDA_VERSION}" \
    --env MAX_JOBS="${MAX_JOBS:-8}" \
    --env SGL_DEEP_EP_V25_VERSION="${SGL_DEEP_EP_V25_VERSION:-}" \
    --volume "${DEEPEP_SOURCE}:/deepep:ro" \
    --volume "${DIST_DIR}:/output/dist" \
    --volume "${PYPI_DIST_DIR}:/output/dist-pypi" \
    "${IMAGE_TAG}" \
    bash -euo pipefail -c '
find /output/dist -maxdepth 1 -type f -name "sgl_deep_ep_v25-*.whl" -delete
find /output/dist-pypi -maxdepth 1 -type f -name "sgl_deep_ep_v25-*.whl" -delete
raw_dir="$(mktemp -d -t sgl-deep-ep-v25-raw.XXXXXX)"
trap '\''rm -rf -- "${raw_dir}"'\'' EXIT

bash /deepep/sgl_deep_ep_v25/build_sgl_deep_ep_v25.sh \
    "${raw_dir}" "${CUDA_VERSION}" "${ARCHITECTURE}"

shopt -s nullglob
raw_wheels=("${raw_dir}"/*.whl)
if [[ ${#raw_wheels[@]} -ne 1 ]]; then
    echo "Expected exactly one raw wheel, found ${#raw_wheels[@]}" >&2
    exit 1
fi

auditwheel repair \
    --plat "manylinux_2_28_${ARCHITECTURE}" \
    --wheel-dir /output/dist \
    --exclude libcuda.so.1 \
    --exclude libcudart.so.13 \
    --exclude libc10.so \
    --exclude libc10_cuda.so \
    --exclude libtorch.so \
    --exclude libtorch_cpu.so \
    --exclude libtorch_cuda.so \
    --exclude libtorch_python.so \
    --exclude libnccl.so.2 \
    --exclude libnvToolsExt.so.1 \
    "${raw_wheels[0]}"

# Every CUDA 13 wheel also goes to PyPI, without the local CUDA version
tagged_wheels=(/output/dist/sgl_deep_ep_v25-*+${CUDA_TAG}-*.whl)
if [[ ${#tagged_wheels[@]} -ne 1 ]]; then
    echo "Expected exactly one ${CUDA_TAG} wheel, found ${#tagged_wheels[@]}" >&2
    exit 1
fi
(
    unpack_root="$(mktemp -d -t sgl-deep-ep-v25-pypi.XXXXXX)"
    python -m wheel unpack "${tagged_wheels[0]}" --dest "${unpack_root}"
    unpacked="$(find "${unpack_root}" -mindepth 1 -maxdepth 1 -type d | head -1)"
    dist_info="$(find "${unpacked}" -maxdepth 1 -type d -name "*.dist-info" | head -1)"
    metadata="${dist_info}/METADATA"
    original_version="$(sed -n "s/^Version:[[:space:]]*//p" "${metadata}" | head -1)"
    public_version="${original_version%+${CUDA_TAG}}"
    if [[ "${original_version}" == "${public_version}" ]]; then
        echo "Wheel metadata lacks the +${CUDA_TAG} local version" >&2
        exit 1
    fi
    sed -i "s/^Version:.*/Version: ${public_version}/" "${metadata}"
    old_dist_info="$(basename "${dist_info}")"
    new_dist_info="${old_dist_info/${original_version}/${public_version}}"
    mv "${dist_info}" "$(dirname "${dist_info}")/${new_dist_info}"
    python -m wheel pack "${unpacked}" --dest-dir /output/dist-pypi
)

ls -lh /output/dist/*.whl /output/dist-pypi/*.whl
'
