# SPDX-License-Identifier: Apache-2.0
# Self-contained MI355X (gfx950) Docker image for MiniMax-M3.1-Flash SGLang AgentX.
#
# Build from the root of the sglang repository (`codex/m31-1p2d-build` branch):
#   docker build -f benchmark/minimax_m31_agentx/Dockerfile \
#     -t lmsysorg/sglang-rocm:m31-flash-agentx-mi35x .
#
# Or trigger the full ROCm 10 CI build directly on sgl-project/sglang
# (docker/rocm.Dockerfile installs the pinned sgl-amd-mono commit automatically):
#   gh workflow run release-docker-amd-rocm10.yml --ref codex/m31-1p2d-build \
#     -f job_select=publish -f gpu_arch=gfx950-rocm1000 -f push=true

ARG BASE_IMAGE="lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261205@sha256:84cb806da54e742298045c262374d9f55c2d09f2c3d27dde13f9cba18a90b5fb"
FROM ${BASE_IMAGE}

ARG SGL_AMD_MONO_REPO="https://github.com/sgl-project/sgl-amd-mono.git"
ARG SGL_AMD_MONO_COMMIT="2c266983ccca894f6d6fda4d9105031aa07ae99d"

# Preserve prebuilt Rust multimodal extension from the base image, then overlay
# this branch's sglang Python tree.
RUN cp /sgl-workspace/sglang/python/sglang/srt/rust_extensions/_multimodal*.so /tmp/ 2>/dev/null || true

COPY python/ /sgl-workspace/sglang/python/
COPY benchmark/minimax_m31_agentx/ /sgl-workspace/sglang/benchmark/minimax_m31_agentx/

RUN cp /tmp/_multimodal*.so /sgl-workspace/sglang/python/sglang/srt/rust_extensions/ 2>/dev/null || true \
 && rm -f /tmp/_multimodal*.so \
 && python3 -m pip install --no-cache-dir --no-deps --no-build-isolation -e /sgl-workspace/sglang/python

# Install pinned sgl-amd-mono plugin (includes sgl_amd_mono.ops FlyDSL gfx950 kernels
# registered through the sglang.srt.plugins entry point; no external amd-kernels needed).
RUN rm -rf /sgl-workspace/sgl-amd-mono \
 && mkdir -p /sgl-workspace/sgl-amd-mono \
 && cd /sgl-workspace/sgl-amd-mono \
 && git init \
 && git remote add origin "${SGL_AMD_MONO_REPO}" \
 && git fetch --depth 1 origin "${SGL_AMD_MONO_COMMIT}" \
 && git checkout -f FETCH_HEAD \
 && python3 -m pip install --no-cache-dir --no-deps --no-build-isolation -e /sgl-workspace/sgl-amd-mono \
 && python3 -c "from importlib.metadata import entry_points; assert any(e.name == 'sgl_amd_mono' for e in entry_points(group='sglang.srt.plugins')); from sglang.kernels.plugin_kernels.amd.ops import registered_ops; ops = registered_ops(); assert len(ops) >= 50, ops; print('M3.1 AgentX image OK:', len(ops), 'ops registered')" \
 && chmod -R a+rX /sgl-workspace/sglang /sgl-workspace/sgl-amd-mono /sgl-workspace/aiter/aiter/jit 2>/dev/null || true
