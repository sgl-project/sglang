#!/usr/bin/env bash
# Build the RoboTwin 2.0 simulator environment that eval_robotwin.py runs in.
#
#   setup_env.sh <install-dir>
#
# Creates <install-dir>/RoboTwin (pinned checkout with assets and cuRobo) and
# <install-dir>/venv (Python 3.10). Needs uv, git, curl, unzip, an NVIDIA driver
# with Vulkan, and the CUDA compiler of the PyTorch build below (CUDA_HOME).
# Re-running skips what is already there.
#
#   ROBOTWIN_TORCH        PyTorch version (default 2.7.1)
#   ROBOTWIN_TORCH_CUDA   its wheel index (default cu128)
#   ROBOTWIN_CUDA_ARCH    TORCH_CUDA_ARCH_LIST for cuRobo (default: this GPU's)
#   ROBOTWIN_OIDN         replace SAPIEN's Open Image Denoise 2.0.1 with this
#                         release (2.3.3 for RTX 50 / Blackwell, which 2.0.1
#                         rejects with "unsupported device type: CUDA")
set -Eeuo pipefail

[[ $# -eq 1 ]] || { echo "usage: $0 <install-dir>" >&2; exit 2; }
mkdir -p "$1"
ROOT="$(cd -- "$1" && pwd -P)"
ROBOTWIN_COMMIT=13c3c47ff4312dd62484bcd51be034af55c062d1
# The v0.7.8 tag RoboTwin's script/_install.sh clones.
CUROBO_COMMIT=d64c4b005459db10c5dd867d8b30a87d5bda9bdb
ASSETS=https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/resolve/3dc3b798668feb99ac61cc9086d84cbcc3d79186
TORCH="${ROBOTWIN_TORCH:-2.7.1}"
TORCH_CUDA="${ROBOTWIN_TORCH_CUDA:-cu128}"
PY="${ROOT}/venv/bin/python"

fetch_commit() {
  local dir=$1 url=$2 commit=$3
  [[ -d "${dir}/.git" ]] && return
  git init -q "${dir}"
  git -C "${dir}" remote add origin "${url}"
  git -C "${dir}" fetch -q --depth 1 origin "${commit}"
  git -C "${dir}" checkout -q FETCH_HEAD
}

fetch_assets() {
  local name=$1 sha256=$2 dir="${ROOT}/RoboTwin/assets"
  [[ -d "${dir}/${name}" ]] && return
  curl -fL --retry 5 -sS -o "${dir}/${name}.zip" "${ASSETS}/${name}.zip"
  echo "${sha256}  ${dir}/${name}.zip" | sha256sum -c - >/dev/null
  unzip -q -o "${dir}/${name}.zip" -d "${dir}"
  rm "${dir}/${name}.zip"
}

fetch_commit "${ROOT}/RoboTwin" https://github.com/RoboTwin-Platform/RoboTwin.git "${ROBOTWIN_COMMIT}"
fetch_commit "${ROOT}/RoboTwin/envs/curobo" https://github.com/NVlabs/curobo.git "${CUROBO_COMMIT}"
downloads=()
fetch_assets background_texture 54ede0fb5b783e0faa2bc98720d3affd6ca3bb9280b225b48c1aafaf31473070 & downloads+=($!)
fetch_assets embodiments 85ffeff55a5066def5931224a85cfa3f8abaa1fbf779bd17789a7fb3f85bc789 & downloads+=($!)
fetch_assets objects 6aa56b3cf1e1064f7c809308144da36b00815f8b137fef2d7e4de856f8becf27 & downloads+=($!)

[[ -x "${PY}" ]] || uv venv -q --seed --python 3.10 "${ROOT}/venv"
uv pip install -q --python "${PY}" --index-url "https://download.pytorch.org/whl/${TORCH_CUDA}" "torch==${TORCH}"
# RoboTwin's script/requirements.txt without its data-generation and training
# extras, plus the two packages the evaluation client needs.
uv pip install -q --python "${PY}" \
  transforms3d==0.4.2 sapien==3.0.0b1 scipy==1.10.1 mplib==0.2.1 gymnasium==0.29.1 \
  trimesh==4.4.3 open3d==0.18.0 imageio==2.34.2 numpy==1.26.4 toppra pyyaml pillow \
  opencv-python-headless matplotlib h5py pydantic setuptools==69.5.1 setuptools-scm wheel \
  msgpack websockets

# The two site-packages edits of RoboTwin's script/_install.sh.
SITE="$("${PY}" -c 'import site; print(site.getsitepackages()[0])')"
sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' "${SITE}/sapien/wrapper/urdf_loader.py"
sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' \
  "${SITE}/mplib/planner.py"

if ! "${PY}" -c 'import curobo' 2>/dev/null; then
  [[ -x "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" ]] || {
    echo "cuRobo needs nvcc: set CUDA_HOME to the CUDA toolkit matching torch ${TORCH}+${TORCH_CUDA}" >&2
    exit 3
  }
  arch="${ROBOTWIN_CUDA_ARCH:-$("${PY}" -c 'import torch; print("%d.%d" % torch.cuda.get_device_capability())')}"
  (cd "${ROOT}/RoboTwin/envs/curobo" &&
    CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" TORCH_CUDA_ARCH_LIST="${arch}" SETUPTOOLS_SCM_PRETEND_VERSION=0.7.8 \
      "${PY}" -m pip install -q --no-build-isolation -e .)
  uv pip install -q --python "${PY}" warp-lang==1.12.0 setuptools==69.5.1 numpy==1.26.4
fi

if [[ -n "${ROBOTWIN_OIDN:-}" && ! -f "${SITE}/sapien/oidn_library/libOpenImageDenoise_core.so.${ROBOTWIN_OIDN}" ]]; then
  oidn="oidn-${ROBOTWIN_OIDN}.x86_64.linux"
  curl -fL --retry 5 -sS "https://github.com/RenderKit/oidn/releases/download/v${ROBOTWIN_OIDN}/${oidn}.tar.gz" |
    tar -xz -C "${ROOT}"
  lib="${ROOT}/${oidn}/lib" dst="${SITE}/sapien/oidn_library"
  # SAPIEN opens the two 2.0.1 file names; the core library loads its CUDA
  # device module by its own version.
  rm -f "${dst}"/libOpenImageDenoise*
  cp "${lib}/libOpenImageDenoise.so.${ROBOTWIN_OIDN}" "${dst}/libOpenImageDenoise.so.2.0.1"
  cp "${lib}/libOpenImageDenoise_core.so.${ROBOTWIN_OIDN}" "${dst}/libOpenImageDenoise_core.so.2.0.1"
  cp "${lib}/libOpenImageDenoise_core.so.${ROBOTWIN_OIDN}" "${lib}/libOpenImageDenoise_device_cuda.so.${ROBOTWIN_OIDN}" "${dst}/"
  rm -rf "${ROOT:?}/${oidn}"
fi

for pid in "${downloads[@]}"; do wait "${pid}"; done
(cd "${ROOT}/RoboTwin" && "${PY}" script/update_embodiment_config_path.py >/dev/null)
"${PY}" -c 'import curobo, mplib, sapien, toppra, msgpack, websockets'
echo "RoboTwin ready: ${ROOT}/RoboTwin (python: ${PY})"
