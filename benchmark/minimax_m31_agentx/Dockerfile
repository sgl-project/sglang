# SPDX-License-Identifier: Apache-2.0
# Self-contained MI355X (gfx950) Docker image for MiniMax-M3.1-Flash SGLang AgentX.
#
# Build from the root of the sglang repository (`m3.1-amd-agentX` branch):
#   docker build -f benchmark/minimax_m31_agentx/Dockerfile \
#     -t lmsysorg/sglang-rocm:m31-flash-agentx-mi35x .
#
# Or trigger the full ROCm 10 CI build directly on sgl-project/sglang:
#   gh workflow run release-docker-amd-rocm10.yml --ref m3.1-amd-agentX \
#     -f job_select=publish -f gpu_arch=gfx950-rocm1000 -f push=true

ARG BASE_IMAGE="lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261205@sha256:84cb806da54e742298045c262374d9f55c2d09f2c3d27dde13f9cba18a90b5fb"
FROM ${BASE_IMAGE}

ARG AMD_KERNELS_REPO="https://github.com/Inferact/amd-kernels.git"
ARG AMD_KERNELS_COMMIT="3d62453931fe3958dde4a5c5c08e9f39f48d6c59"

# Preserve prebuilt Rust multimodal extension from the base image, then overlay
# this branch's sglang Python tree and custom FlyDSL/AKR kernels.
RUN cp /sgl-workspace/sglang/python/sglang/srt/rust_extensions/_multimodal*.so /tmp/ 2>/dev/null || true

COPY python/ /sgl-workspace/sglang/python/
COPY benchmark/minimax_m31_agentx/ /sgl-workspace/sglang/benchmark/minimax_m31_agentx/

RUN cp /tmp/_multimodal*.so /sgl-workspace/sglang/python/sglang/srt/rust_extensions/ 2>/dev/null || true \
 && rm -f /tmp/_multimodal*.so \
 && python3 -m pip install --no-cache-dir --no-deps --no-build-isolation -e /sgl-workspace/sglang/python

# Install pinned Inferact/amd-kernels (bit-for-bit matched to verified MI355X runs),
# overlay M3.1 AgentX FlyDSL kernels, and bind raw HIP runtime / IPC calls to torch's
# own libamdhip64 copy (avoids dual-HIP clashes when UCX/NIXL loads /opt/rocm).
RUN mkdir -p /sgl-workspace/amd-kernels \
 && cd /sgl-workspace/amd-kernels \
 && git init \
 && git remote add origin "${AMD_KERNELS_REPO}" \
 && git fetch --depth 1 origin "${AMD_KERNELS_COMMIT}" \
 && git checkout -f FETCH_HEAD \
 && cp -a /sgl-workspace/sglang/benchmark/minimax_m31_agentx/akr_overlay/amd_kernels/. /sgl-workspace/amd-kernels/amd_kernels/ \
 && python3 -c 'from pathlib import Path; p1=Path("/sgl-workspace/amd-kernels/amd_kernels/common/hip_runtime.py"); s1=p1.read_text(); assert "    return ctypes.CDLL(hip_runtime_path())" in s1; p1.write_text(s1.replace("    return ctypes.CDLL(hip_runtime_path())","    return ctypes.CDLL(torch._C.__file__, mode=os.RTLD_NOLOAD)",1)); p2=Path("/sgl-workspace/amd-kernels/amd_kernels/indexer/indexer_nvfp4_d128_p128_top16/hip_ipc.py"); s2=p2.read_text(); old2="    lib = ctypes.CDLL(path if os.path.exists(path) else \"libamdhip64.so\")"; assert old2 in s2; p2.write_text(s2.replace(old2,"    lib = ctypes.CDLL(torch._C.__file__, mode=os.RTLD_NOLOAD)",1))' \
 && python3 -m pip install --no-cache-dir --no-deps --no-build-isolation -e /sgl-workspace/amd-kernels \
 && python3 -c "import sglang, amd_kernels; print('M3.1 AgentX image OK:', sglang.__file__, amd_kernels.__file__)" \
 && chmod -R a+rX /sgl-workspace/sglang /sgl-workspace/amd-kernels /sgl-workspace/aiter/aiter/jit 2>/dev/null || true
