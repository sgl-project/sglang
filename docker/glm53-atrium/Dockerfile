# GLM-5.3 on SGLang with Atrium for Vera Rubin (arm64): prefill, decode, the Dynamo frontend and the Atrium services in
# one image. Nothing is mounted at run time except the model weights.
#
#   docker build --platform linux/arm64 -f docker/glm53-atrium/Dockerfile .
ARG BASE_IMAGE=docker.io/lmsysorg/sglang@sha256:2163259be9cc2423e10f5f5b1827d73ea6b9d5f4b6ddd4d2226c5ceaa50b1486

# The two prefill top-k CUDA ops, for Rubin (SM107) and Blackwell (SM100 family). No GPU needed.
FROM ${BASE_IMAGE} AS natives
COPY docker/glm53-atrium/natives python/sglang/kernels/aot/csrc/elementwise/topk_overflow_prefix.cu /src/
COPY python/sglang/kernels/aot/include/sgl_kernel/dsa /src/include/sgl_kernel/dsa
RUN CUDA_HOME=/usr/local/cuda MAX_JOBS=8 python3 -B /src/build_natives.py /src /opt/sglang-natives

FROM ${BASE_IMAGE}
ARG SITE=/opt/sglang/lib/python3.12/site-packages
COPY --from=natives /opt/sglang-natives /opt/sglang-natives
ENV TOPK_OVERFLOW_NATIVE_SO=/opt/sglang-natives/topk_overflow_prefix.so \
    SGLANG_HCB_PREFILL_PORT_SO=/opt/sglang-natives/hcb_prefill_port.so
# FlashInfer 0.7.3: the Triton MoE finalize kernel behind SGLANG_MOE_FINALIZE_IMPL (default: FlashInfer's own).
# Dynamo 1.7.0.dev20261106: a decode worker runs its step code once before it registers.
COPY docker/glm53-atrium/patches /tmp/patches
RUN set -eux; cd "${SITE}"; for p in /tmp/patches/*.patch; do patch -p1 --fuzz=0 < "$p"; done; \
    find dynamo/sglang flashinfer/fused_moe -name '*.orig' -delete; rm -r /tmp/patches
# Measures the GPUs at their power cap and orders the pipeline stages by it (run before a prefill server).
COPY docker/glm53-atrium/gpuord /opt/atrium/gpuord
# Triton settings of the draft layer's experts on a prefill GPU: set SGLANG_MOE_CONFIG_DIR to this folder on prefill only.
COPY docker/glm53-atrium/draft-moe-configs /opt/atrium/draft-moe-configs

# Atrium, its native libraries built here.
COPY atrium /tmp/atrium
RUN set -eux; pip install --no-deps --no-build-isolation --no-cache-dir /tmp/atrium; rm -r /tmp/atrium; \
    cd /; python3 -m atrium.prebuilt

# This SGLang in place of the base image's, whose editable install, version file and Rust extensions stay
# (rust/ is the same). Last, so that a code change rebuilds in a minute.
RUN cd /sgl-workspace/sglang && git ls-files -z python | xargs -0 rm
COPY python /sgl-workspace/sglang/python
RUN python3 -m compileall -q -j 0 /sgl-workspace/sglang/python/sglang || true
