# syntax=docker/dockerfile:1

ARG ENABLE_SGL_NVIDIA_MEGA=1

# MSA has no versioned release yet; pin a commit with the multi-head q8kv4 indexer,
# strided cache views, and the SGLang monokernel plugin.
ARG MSA_COMMIT=1e7bf76f26a5f53cfc2d4d297e1ec2e40955e431
# GLM-5.3 release pins (docker/glm53-release.md). FlashInfer is built from FLASHINFER_REF, which no released wheel
# matches; its cubin store must list exactly FLASHINFER_CUBIN_LIST_SHA256 (sha256 of the sorted "path size" lines).
ARG FLASHINFER_REPO=https://github.com/flashinfer-ai/flashinfer.git
ARG FLASHINFER_REF=78157a9d6116d75ba0a55915d4dcaffabbcf6ddf
# The downloaded cubin set differs by build architecture: FLASHINFER_CUBIN_LIST_SHA256 is the arm64 list and
# FLASHINFER_CUBIN_LIST_SHA256_AMD64 the amd64 one.
ARG FLASHINFER_CUBIN_LIST_SHA256=79ec14c71949bd54f1327168112d23f283bdd48ea38b7d1c19e5a7fb66917b85
ARG FLASHINFER_CUBIN_LIST_SHA256_AMD64=f2025353fd70536df7233f7413dcbb6b57021ad2697fb6be528007c4964a0217
# AI Dynamo main 28d33ae480 + ai-dynamo/dynamo#19772 (the prefill router closes the response at decode EOF).
ARG DYNAMO_REPO=https://github.com/nvjullin/dynamo.git
ARG DYNAMO_REF=97b111eb14faf13d893d595e787032cc3b1451dc
# The repository that holds the sgl-nvidia-mega commit pinned in docker/mega-release-ref.txt.
ARG GLM53_MEGA_REPO=https://github.com/nvjullin/sgl-nvidia-mega.git
ARG CUDA_VERSION=13.4.1
ARG UV_VERSION=latest
ARG PYTHON_VERSION=3.12
# AWS EFA userspace (libfabric, aws-ofi-nccl), see scripts/install_efa.sh.
ARG EFA_INSTALLER_VERSION=1.51.0
ARG EFA_INSTALLER_SHA256=83993044fa4df3dc2f8b5c2f7051d61b9689441be023a2c92ea51d3f53f2465c

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

FROM nvidia/cuda:${CUDA_VERSION}-cudnn-devel-ubuntu24.04 AS base

ARG TARGETARCH
ARG BUILD_TYPE=all
ARG BRANCH_TYPE=remote
ARG SGL_KERNEL_VERSION=0.4.12
ARG SGL_VERSION
ARG USE_LATEST_SGLANG=0
ARG GDRCOPY_VERSION=2.5.1
ARG SGL_NCCL_VERSION=2.31.2
ARG PIP_DEFAULT_INDEX
ARG UBUNTU_MIRROR
ARG GITHUB_ARTIFACTORY=github.com
ARG INSTALL_FLASHINFER_JIT_CACHE=0
ARG FLASHINFER_VERSION=0.7.7
ARG MOONCAKE_VERSION=0.3.14
ARG MSCCLPP_VERSION=sglang-v0.10.1

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda \
    GDRCOPY_HOME=/usr/src/gdrdrv-${GDRCOPY_VERSION}/ \
    FLASHINFER_VERSION=${FLASHINFER_VERSION}

# Add GKE default lib and bin locations
ENV PATH="${PATH}:/usr/local/nvidia/bin" \
    LD_LIBRARY_PATH="${LD_LIBRARY_PATH}:/usr/local/nvidia/lib:/usr/local/nvidia/lib64"

# Replace Ubuntu sources if specified
RUN if [ -n "$UBUNTU_MIRROR" ]; then \
    sed -i "s|http://.*archive.ubuntu.com|$UBUNTU_MIRROR|g" /etc/apt/sources.list && \
    sed -i "s|http://.*security.ubuntu.com|$UBUNTU_MIRROR|g" /etc/apt/sources.list; \
fi

# create virtual env for sglang to avoid conflict with system python packages
ARG PYTHON_VERSION
COPY --from=uv /uv /uvx /usr/local/bin/
# torch 2.15: its NCCL2 path crashes EPLB rebalance (#45456); Triton uses the image's ptxas.
ENV TORCH_DIST_USE_NCCL2=0 \
    TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas

ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_LINK_MODE=copy \
    VIRTUAL_ENV=/opt/sglang
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ -n "${PIP_DEFAULT_INDEX}" ]; then \
        mkdir -p /etc/uv \
        && printf '[[index]]\nurl = "%s"\ndefault = true\n' "${PIP_DEFAULT_INDEX}" > /etc/uv/uv.toml; \
    fi \
    && if [ "${GITHUB_ARTIFACTORY}" != "github.com" ]; then \
        export UV_PYTHON_INSTALL_MIRROR="https://${GITHUB_ARTIFACTORY}/astral-sh/python-build-standalone/releases/download"; \
    fi \
    && uv --version \
    && uv python install ${PYTHON_VERSION} \
    && uv venv --seed --python ${PYTHON_VERSION} /opt/sglang \
    && uv pip install --upgrade pip \
    && /opt/sglang/bin/python -VV
ENV PATH="/opt/sglang/bin:${PATH}"

# Every later uv pip install resolves within the package versions the GLM-5.3
# runs of record ran on (docker/release-constraints.txt).
COPY docker/release-constraints.txt /opt/release-constraints.txt
ENV UV_CONSTRAINT=/opt/release-constraints.txt

# Install system dependencies (organized by category for better caching)
RUN --mount=type=cache,target=/var/cache/apt,id=base-apt \
    apt-get update && apt-get install -y --no-install-recommends \
    # Core system utilities
    ca-certificates \
    netcat-openbsd \
    kmod \
    unzip \
    openssh-server \
    curl \
    wget \
    lsof \
    locales \
    # Build essentials (needed for framework stage)
    build-essential \
    cmake \
    perl \
    patchelf \
    ccache \
    git-lfs \
    # NUMA
    libnuma1 \
    libnuma-dev \
    numactl \
    # transformers multimodal VLM
    ffmpeg \
    # InfiniBand/RDMA
    libibverbs-dev \
    libibverbs1 \
    libibumad3 \
    librdmacm1 \
    libnl-3-200 \
    libnl-route-3-200 \
    libnl-route-3-dev \
    libnl-3-dev \
    ibverbs-providers \
    infiniband-diags \
    perftest \
    # Development libraries
    libgoogle-glog-dev \
    libgtest-dev \
    libjsoncpp-dev \
    libunwind-dev \
    libboost-dev \
    libssl-dev \
    libgrpc-dev \
    libgrpc++-dev \
    libprotobuf-dev \
    protobuf-compiler \
    protobuf-compiler-grpc \
    pybind11-dev \
    libhiredis-dev \
    libcurl4-openssl-dev \
    libczmq4 \
    libczmq-dev \
    linux-libc-dev \
    # Package building tools
    devscripts \
    debhelper \
    fakeroot \
    dkms \
    check \
    libsubunit0 \
    libsubunit-dev \
    && rm -f /usr/bin/python \
    && printf '#!/bin/sh\nexec /opt/sglang/bin/python "$@"\n' > /usr/bin/python \
    && chmod +x /usr/bin/python \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Replace pip global cache if specified
RUN if [ -n "${PIP_DEFAULT_INDEX}" ]; then \
    python3 -m pip config set global.index-url ${PIP_DEFAULT_INDEX}; \
fi

# GDRCopy installation
RUN mkdir -p /tmp/gdrcopy && cd /tmp \
    && curl --retry 3 --retry-delay 2 -fsSL -o v${GDRCOPY_VERSION}.tar.gz \
        https://${GITHUB_ARTIFACTORY}/NVIDIA/gdrcopy/archive/refs/tags/v${GDRCOPY_VERSION}.tar.gz \
    && tar -xzf v${GDRCOPY_VERSION}.tar.gz && rm v${GDRCOPY_VERSION}.tar.gz \
    && cd gdrcopy-${GDRCOPY_VERSION}/packages \
    && CUDA=/usr/local/cuda ./build-deb-packages.sh \
    && dpkg -i gdrdrv-dkms_*.deb libgdrapi_*.deb gdrcopy-tests_*.deb gdrcopy_*.deb \
    && cd / && rm -rf /tmp/gdrcopy

# Fix DeepEP IBGDA symlink
RUN ln -sf /usr/lib/$(uname -m)-linux-gnu/libmlx5.so.1 /usr/lib/$(uname -m)-linux-gnu/libmlx5.so

# Set up locale
RUN locale-gen en_US.UTF-8
ENV LANG=en_US.UTF-8 \
    LANGUAGE=en_US:en \
    LC_ALL=en_US.UTF-8

########################################################
########## PARALLEL BUILDER STAGES ####################
########################################################
#
# These stages run IN PARALLEL via BuildKit:
#
#   base
#     |
#     +-- torch_deps ------> flashinfer_cache (needs flashinfer)
#     |                  \-> hpc_ops_builder (cmake-only build)
#     |                  \-> halops_wheel (prebuilt wheel download)
#     |
#     +-- devtools_builder (independent)
#     +-- router_builder   (independent, only needs router source)
#     |
#     v
#   framework (combines all artifacts)
#

########################################################
# PARALLEL STAGE 1: Torch/Deps Builder (starts from base)
########################################################
FROM base AS torch_deps

ARG CUDA_VERSION
ARG BUILD_TYPE
ARG SGL_KERNEL_VERSION
ARG GITHUB_ARTIFACTORY

WORKDIR /sgl-workspace

# Rust toolchain for setuptools-rust extensions (sglang-mm, sglang-server).
# Requires >= 1.85 (edition 2024). Inherited by framework via FROM torch_deps.
ENV PATH="/root/.cargo/bin:${PATH}"
RUN curl --proto '=https' --tlsv1.2 --retry 3 --retry-delay 2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --no-modify-path --profile minimal \
    && rustc --version && cargo --version

# Install sgl-kernel (from pre-built wheel)
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --upgrade pip setuptools wheel html5lib six \
    && case "$CUDA_VERSION" in \
        13.0.3) KERNEL_INDEX="" ;; \
        # The sglang wheel index carries the +cu134 builds of the pinned kernel.
        13.4.1) KERNEL_INDEX="--index-url https://docs.sglang.ai/whl/cu134/" ;; \
        *) echo "Unsupported CUDA version: $CUDA_VERSION" && exit 1 ;; \
    esac \
    # --no-deps prevents uv from pulling torch from default PyPI
    && uv pip install sglang-kernel==${SGL_KERNEL_VERSION} ${KERNEL_INDEX} --reinstall --no-deps

# Copy the dependency spec, Rust extension sources, and shared API types.
# Split from the pip install so changes to these build inputs invalidate the
# dependency layer, while unrelated Python source changes do not.
COPY python/pyproject.toml /tmp/sglang_deps/python/pyproject.toml
COPY rust/sglang-mm        /tmp/sglang_deps/rust/sglang-mm

# Install sglang dependencies (torch, transformers, etc.).
# Generate constraints.txt to prevent reinstalling these deps in later stages.
# cryptography<51: msal (needed by runai-model-streamer[azure]) requires
# cryptography<51. Drop once msal allows 51.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=cache,target=/root/.cargo/registry \
    case "$CUDA_VERSION" in \
        13.0.3) CUINDEX=130 ;; \
        13.4.1) CUINDEX=134 ;; \
        *) echo "Unsupported CUDA version: $CUDA_VERSION" && exit 1 ;; \
    esac \
    && cd /tmp/sglang_deps/python \
    && mkdir -p sglang \
    && touch sglang/__init__.py \
    && echo '__version__ = "0.0.0"' > sglang/version.py \
    && touch README.md \
    && touch LICENSE \
    && uv pip install --extra-index-url https://download.pytorch.org/whl/cu${CUINDEX} \
        --index-strategy unsafe-best-match ".[${BUILD_TYPE}]" "cryptography<51" \
    && cd /sgl-workspace \
    && rm -rf /tmp/sglang_deps \
    && uv pip freeze | grep -vE "^sglang( |==|@)" > /sgl-workspace/constraints.txt

# Cosmos3 guardrails default ON: sglang enables them whenever `cosmos_guardrail`
# is importable (Cosmos3Pipeline.create_pipeline_stages); opt out at runtime with
# SGLANG_DISABLE_COSMOS3_GUARDRAILS=1. Installed with --no-deps because the
# package metadata conflicts with our pins in ways that don't matter at runtime
# (imageio>=2.37 vs our ==2.36) or would be harmful (opencv-python — also pulled
# by retinaface-py — would shadow our opencv-python-headless cv2). The deps not
# already in the image are installed explicitly; the find_spec check mirrors
# sglang's availability probe plus cosmos_guardrail's own imports.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --no-deps \
        cosmos-guardrail==0.3.1 \
        retinaface-py==0.0.2 \
    && uv pip install \
        "better-profanity==0.7.0" \
        "nltk==3.10.4" \
        "peft==0.18.1" \
    && python3 -c "import importlib.util as u; missing = [m for m in ('cosmos_guardrail', 'retinaface', 'better_profanity', 'nltk', 'cv2', 'peft', 'sentencepiece') if u.find_spec(m) is None]; assert not missing, f'guardrail deps missing: {missing}'"

########################################################
# PARALLEL STAGE 2: HPC-Ops Builder (needs torch_deps)
########################################################
FROM torch_deps AS hpc_ops_builder

# HPC-Ops (https://github.com/Tencent/hpc-ops, MIT): fused attention / MoE /
# RoPE kernels from the Tencent Hunyuan AI Infra team, consumed by the opt-in
# hpc_ops attention and MoE runner backends.
ARG HPC_OPS_COMMIT=ab1a402724635507037426068f6cddc3d30dc0a8

WORKDIR /build

# The kernels target Hopper (sm90a) only, so skip non-x86_64 images.
# setup.py derives the version from `git rev-parse`, so keep the .git dir
# (a source zip archive would not build).
RUN mkdir -p /wheels && \
    if [ "$(uname -m)" = "x86_64" ]; then \
        git clone https://github.com/Tencent/hpc-ops.git && \
        cd hpc-ops && \
        git checkout ${HPC_OPS_COMMIT} && \
        python3 setup.py bdist_wheel -d /wheels; \
    fi

########################################################
# PARALLEL STAGE 2b: HALOps Wheel (needs torch_deps)
########################################################
FROM torch_deps AS halops_wheel

# HALOps (https://github.com/PaddlePaddle/HALOps): MXFP8 w8a8 dense GEMM kernels
# for the opt-in --fp8-gemm-backend=halops and the DSA prefill top-k. Only
# prebuilt wheels are published, so fetch the one matching this image's Python
# and platform. A missing or mismatched wheel leaves /wheels empty and the
# install step skips it.
ARG HALOPS_VERSION=0.2.0
ARG HALOPS_INDEX_URL=https://www.paddlepaddle.org.cn/packages/stable/cu132/halops/

WORKDIR /build

RUN mkdir -p /wheels && \
    (python3 -m pip download "halops==${HALOPS_VERSION}" \
        --no-deps --only-binary=:all: --no-index \
        -f "${HALOPS_INDEX_URL}" -d /wheels \
    || echo "WARNING: no halops ${HALOPS_VERSION} wheel for this platform; skipping")

########################################################
# PARALLEL STAGE 3: FlashInfer from FLASHINFER_REF (needs torch_deps)
########################################################
# The GLM-5.3 release runs FlashInfer main 78157a9d (version 0.7.8, between the 0.7.8 release candidates and the
# release, which diverged from it), so this stage builds flashinfer-python from that commit and downloads that
# commit's cubin store with FlashInfer's own artifact download. The FLASHINFER_VERSION release wheels
# (flashinfer-cubin, flashinfer-jit-cache) belong to another commit and are not installed; FlashInfer compiles its
# JIT modules at runtime instead.
FROM torch_deps AS flashinfer_cache

ARG FLASHINFER_REPO
ARG FLASHINFER_REF
ARG FLASHINFER_CUBIN_LIST_SHA256
ARG FLASHINFER_CUBIN_LIST_SHA256_AMD64
ARG TARGETARCH
ARG INSTALL_FLASHINFER_JIT_CACHE

# No NIXL-EP library and no installs from FlashInfer's build hooks (BUILD_NIXL_EP=0, FLASHINFER_BUILD_NO_PIP=1): the
# wheel then has the files of the wheel the runs of record used.
RUN git init -q /flashinfer \
    && cd /flashinfer \
    && git remote add origin "${FLASHINFER_REPO}" \
    && git fetch -q --depth=1 origin "${FLASHINFER_REF}" \
    && git checkout -q FETCH_HEAD \
    && git submodule update --init --recursive \
    && mkdir -p /flashinfer_jit_output/wheels \
    && BUILD_NIXL_EP=0 FLASHINFER_BUILD_NO_PIP=1 \
        python3 -m pip wheel --no-build-isolation --no-deps -w /flashinfer_jit_output/wheels . \
    && ls -la /flashinfer_jit_output/wheels \
    && cd / && rm -rf /flashinfer \
    && if [ "${INSTALL_FLASHINFER_JIT_CACHE}" = "1" ]; then \
        echo "INSTALL_FLASHINFER_JIT_CACHE=1 ignored: no flashinfer-jit-cache wheel matches FlashInfer ${FLASHINFER_REF}"; \
    fi

RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --no-deps --reinstall /flashinfer_jit_output/wheels/flashinfer_python-*.whl \
    && mkdir -p /flashinfer_jit_output/cubins \
    && FLASHINFER_CUBIN_DIR=/flashinfer_jit_output/cubins \
        python3 -c "from flashinfer.artifacts import download_artifacts; download_artifacts()" \
    && got="$(cd /flashinfer_jit_output/cubins && find . -type f -printf '%P %s\n' | LC_ALL=C sort | sha256sum | cut -c1-64)" \
    && echo "FlashInfer ${FLASHINFER_REF} cubin store: $(find /flashinfer_jit_output/cubins -type f | wc -l) files, list sha256 ${got}" \
    && want="${FLASHINFER_CUBIN_LIST_SHA256}" \
    && if [ "${TARGETARCH:-$(dpkg --print-architecture)}" = "amd64" ]; then want="${FLASHINFER_CUBIN_LIST_SHA256_AMD64}"; fi \
    && if [ -n "${want}" ] && [ "${got}" != "${want}" ]; then \
        echo "The cubin store differs from the validated one (${want})" && exit 1; \
    fi

########################################################
# PARALLEL STAGE 3b: AI Dynamo wheels (ai-dynamo, ai-dynamo-runtime) from a pinned commit
########################################################
FROM torch_deps AS dynamo_wheels

ARG TARGETARCH
ARG DYNAMO_REPO
ARG DYNAMO_REF
# The ai-dynamo-runtime features of Dynamo's own wheel build, without media-ffmpeg.
ARG DYNAMO_RUNTIME_FEATURES="kv-indexer,slot-tracker,select-service,mm-routing,ais-forward-pass,request-trace-s3,nvtx"
ARG PROTOC_VERSION=25.3

RUN --mount=type=cache,target=/var/cache/apt,id=dynamo-apt \
    apt-get update && apt-get install -y --no-install-recommends \
        clang libclang-dev pkg-config libssl-dev zlib1g-dev \
    && rm -rf /var/lib/apt/lists/* \
    && case "${TARGETARCH:-$(dpkg --print-architecture)}" in \
           amd64) PROTOC_ARCH=x86_64 ;; \
           arm64) PROTOC_ARCH=aarch_64 ;; \
           *) echo "Unsupported architecture for protoc" && exit 1 ;; \
       esac \
    && curl -fsSL -o /tmp/protoc.zip \
        "https://github.com/protocolbuffers/protobuf/releases/download/v${PROTOC_VERSION}/protoc-${PROTOC_VERSION}-linux-${PROTOC_ARCH}.zip" \
    && unzip -o /tmp/protoc.zip -d /usr/local bin/protoc 'include/*' \
    && rm /tmp/protoc.zip \
    && protoc --version

RUN git init -q /dynamo \
    && cd /dynamo \
    && git remote add origin "${DYNAMO_REPO}" \
    && git fetch -q --depth=1 origin "${DYNAMO_REF}" \
    && git checkout -q FETCH_HEAD

RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=cache,target=/root/.cargo/registry \
    --mount=type=cache,target=/root/.cargo/git \
    export PROTOC=/usr/local/bin/protoc \
    && cd /dynamo \
    && rustup toolchain install --profile minimal \
        "$(sed -n 's/^channel = "\(.*\)"/\1/p' rust-toolchain.toml)" \
    && uv build --wheel --out-dir /wheels \
    && uv pip install "maturin[patchelf]>=1.0,<2.0" \
    && cd /dynamo/lib/bindings/python \
    && maturin build --release --features "${DYNAMO_RUNTIME_FEATURES}" \
        --interpreter /opt/sglang/bin/python --out /wheels \
    && ls -la /wheels

########################################################
# PARALLEL STAGE 4: Dev Tools Builder (starts from base)
########################################################
FROM base AS devtools_builder

ARG GITHUB_ARTIFACTORY

WORKDIR /tools

# Minimal apt deps needed for oh-my-zsh install in this stage
# Full dev apt packages (gdb, vim, tmux, nsight, etc.) are installed in the framework stage
RUN --mount=type=cache,target=/var/cache/apt,id=devtools-apt \
    apt-get update && apt-get install -y --no-install-recommends zsh git \
    && rm -rf /var/lib/apt/lists/*

# Download CLI tools (each in its own layer for parallel downloads)
RUN curl --retry 3 --retry-delay 2 -LSso /tools/diff-so-fancy \
        https://${GITHUB_ARTIFACTORY}/so-fancy/diff-so-fancy/releases/download/v1.4.4/diff-so-fancy \
    && chmod +x /tools/diff-so-fancy

RUN curl --retry 3 --retry-delay 2 -LSso /tools/clang-format \
        https://${GITHUB_ARTIFACTORY}/muttleyxd/clang-tools-static-binaries/releases/download/master-32d3ac78/clang-format-16_linux-amd64 \
    && chmod +x /tools/clang-format

RUN curl --retry 3 --retry-delay 2 -fsSL -o /tmp/clangd.zip \
        https://${GITHUB_ARTIFACTORY}/clangd/clangd/releases/download/18.1.3/clangd-linux-18.1.3.zip \
    && unzip -q /tmp/clangd.zip -d /tmp \
    && cp /tmp/clangd_18.1.3/bin/* /tools/ \
    && mkdir -p /tools/lib && cp -r /tmp/clangd_18.1.3/lib/* /tools/lib/ \
    && rm -rf /tmp/clangd.zip /tmp/clangd_18.1.3

RUN CMAKE_VERSION=3.31.1 \
    && ARCH=$(uname -m) \
    && CMAKE_INSTALLER="cmake-${CMAKE_VERSION}-linux-${ARCH}" \
    && curl --retry 3 --retry-delay 2 -fsSL -o "/tmp/${CMAKE_INSTALLER}.tar.gz" \
        "https://${GITHUB_ARTIFACTORY}/Kitware/CMake/releases/download/v${CMAKE_VERSION}/${CMAKE_INSTALLER}.tar.gz" \
    && tar -xzf "/tmp/${CMAKE_INSTALLER}.tar.gz" -C /tmp \
    && cp -r "/tmp/${CMAKE_INSTALLER}/bin/"* /tools/ \
    && mkdir -p /tools/share && cp -r "/tmp/${CMAKE_INSTALLER}/share/"* /tools/share/ \
    && rm -rf "/tmp/${CMAKE_INSTALLER}" "/tmp/${CMAKE_INSTALLER}.tar.gz"

RUN curl --proto '=https' --tlsv1.2 --retry 3 --retry-delay 2 -sSf https://just.systems/install.sh | \
    sed "s|https://github.com|https://${GITHUB_ARTIFACTORY}|g" | \
    bash -s -- --tag 1.42.4 --to /tools

# Install oh-my-zsh and plugins
RUN sh -c "$(curl --retry 3 --retry-delay 2 -fsSL https://raw.githubusercontent.com/ohmyzsh/ohmyzsh/master/tools/install.sh)" "" --unattended \
    && git clone --depth 1 https://github.com/zsh-users/zsh-autosuggestions ${ZSH_CUSTOM:-/root/.oh-my-zsh/custom}/plugins/zsh-autosuggestions \
    && git clone --depth 1 https://github.com/zsh-users/zsh-syntax-highlighting.git ${ZSH_CUSTOM:-/root/.oh-my-zsh/custom}/plugins/zsh-syntax-highlighting

########################################################
# PARALLEL STAGE 5: Router Builder (starts from base)
########################################################
# Builds sgl-router in isolation so Python-only changes
# don't trigger a full Rust recompilation.
FROM base AS router_builder

WORKDIR /build

# sgl-router and the rust/ workspace that holds its path dependencies
COPY sgl-router /build/sgl-router
COPY rust /build/rust

RUN bash /build/sgl-router/scripts/build.sh /build/sgl-router-bin

########################################################
########## Final Framework Image ######################
########################################################
#
# Combines all artifacts from parallel builder stages
#
FROM torch_deps AS framework

ARG BRANCH_TYPE
ARG BUILD_TYPE
ARG CUDA_VERSION
ARG SGL_VERSION
ARG USE_LATEST_SGLANG
ARG GITHUB_ARTIFACTORY
ARG MOONCAKE_VERSION
ARG MSCCLPP_VERSION
# Renamed from NCCL_VERSION: the nvidia/cuda base image sets ENV NCCL_VERSION
# (Debian apt format, e.g. 2.28.3-1), which shadows a same-named ARG inside RUN.
ARG SGL_NCCL_VERSION

WORKDIR /sgl-workspace

# =============================================================================
# Copy artifacts from parallel builders
# =============================================================================

# Copy HPC-Ops wheel and install (empty on non-x86_64; kernels are sm90a-only)
COPY --from=hpc_ops_builder /wheels /tmp/wheels/hpc-ops
RUN --mount=type=cache,target=/root/.cache/uv \
    if ls /tmp/wheels/hpc-ops/*.whl >/dev/null 2>&1; then \
        uv pip install --no-deps /tmp/wheels/hpc-ops/*.whl; \
    fi && rm -rf /tmp/wheels/hpc-ops

# Copy HALOps wheel and install if it was staged; a platform-mismatched or
# otherwise unusable wheel must not fail the image build.
COPY --from=halops_wheel /wheels /tmp/wheels/halops
RUN --mount=type=cache,target=/root/.cache/uv \
    if ls /tmp/wheels/halops/*.whl >/dev/null 2>&1; then \
        uv pip install --no-deps /tmp/wheels/halops/*.whl \
        || (uv pip uninstall halops >/dev/null 2>&1 || true; \
            echo "WARNING: halops wheel install failed; building without it"); \
    fi; \
    rm -rf /tmp/wheels/halops

# FlashInfer from FLASHINFER_REF in place of the flashinfer-python the dependency solve installed, and its cubin store,
# which FlashInfer reads (and sha256-checks) from FLASHINFER_CUBIN_DIR without downloading.
ARG FLASHINFER_REF
COPY --from=flashinfer_cache /flashinfer_jit_output/wheels /tmp/flashinfer-wheels
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --no-deps --reinstall /tmp/flashinfer-wheels/flashinfer_python-*.whl \
    && rm -rf /tmp/flashinfer-wheels
COPY --from=flashinfer_cache /flashinfer_jit_output/cubins /opt/flashinfer-cubins/${FLASHINFER_REF}
ENV FLASHINFER_CUBIN_DIR=/opt/flashinfer-cubins/${FLASHINFER_REF} \
    FLASHINFER_NO_DOWNLOAD=1

# Copy dev tools
COPY --from=devtools_builder /tools/diff-so-fancy /usr/local/bin/
COPY --from=devtools_builder /tools/clang-format /usr/local/bin/
COPY --from=devtools_builder /tools/clangd /usr/local/bin/
COPY --from=devtools_builder /tools/lib /usr/local/lib/
COPY --from=devtools_builder /tools/cmake /usr/local/bin/
COPY --from=devtools_builder /tools/ctest /usr/local/bin/
COPY --from=devtools_builder /tools/cpack /usr/local/bin/
COPY --from=devtools_builder /tools/share/cmake-3.31 /usr/local/share/cmake-3.31
COPY --from=devtools_builder /tools/just /usr/local/bin/
COPY --from=devtools_builder /root/.oh-my-zsh /root/.oh-my-zsh

# Install dev apt packages (need to re-run since we're in a different stage)
RUN --mount=type=cache,target=/var/cache/apt,id=framework-apt \
    apt-get update && apt-get install -y --no-install-recommends \
    gdb \
    ninja-build \
    vim \
    tmux \
    htop \
    zsh \
    tree \
    silversearcher-ag \
    cloc \
    pkg-config \
    bear \
    less \
    rdma-core \
    openssh-server \
    gnuplot \
    infiniband-diags \
    perftest \
    ibverbs-providers \
    libibumad3 \
    libibverbs1 \
    libnl-3-200 \
    libnl-route-3-200 \
    librdmacm1 \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Install NVIDIA development tools
RUN --mount=type=cache,target=/var/cache/apt,id=framework-apt \
    apt update -y \
    && apt install -y --no-install-recommends gnupg \
    && echo "deb http://developer.download.nvidia.com/devtools/repos/ubuntu2004/$(if [ "$(uname -m)" = "aarch64" ]; then echo "arm64"; else echo "amd64"; fi) /" | tee /etc/apt/sources.list.d/nvidia-devtools.list \
    && apt-key adv --fetch-keys http://developer.download.nvidia.com/compute/cuda/repos/ubuntu1804/$(if [ "$(uname -m)" = "aarch64" ]; then echo "arm64"; else echo "x86_64"; fi)/7fa2af80.pub \
    && apt update -y \
    && apt install -y --no-install-recommends nsight-systems-cli \
    && rm -rf /var/lib/apt/lists/*

# =============================================================================
# Python packages and tools (before source copy for better caching)
# =============================================================================

# Install Mooncake
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install mooncake-transfer-engine-cuda13==${MOONCAKE_VERSION}

# Install MSCCL++ Python dependencies and package (builds extension via CMake through uv)
RUN --mount=type=cache,target=/root/.cache/uv \
    git clone --depth=1 --branch ${MSCCLPP_VERSION} https://${GITHUB_ARTIFACTORY}/microsoft/mscclpp.git /tmp/mscclpp \
    && case "${CUDA_VERSION}" in \
           13.*) \
               CMAKE_ARGS="-DMSCCLPP_BYPASS_GPU_CHECK=ON -DMSCCLPP_USE_CUDA=ON -DMSCCLPP_GPU_ARCHS=80,90,100,100a,103,103a" \
               uv pip install "/tmp/mscclpp[cuda13]"; \
               ;; \
           *) \
               echo "Unsupported CUDA version for MSCCL++: ${CUDA_VERSION}" && exit 1; \
               ;; \
       esac \
    && rm -rf /tmp/mscclpp

# Install essential Python packages (use constraints to prevent conflicts).
# An explicit -c replaces UV_CONSTRAINT instead of adding to it, so pass both. typeguard is left out here: the
# release set pairs inflect 7.6.0 (needs typeguard>=4.0.1) with typeguard 2.13.3, which no single solve accepts.
RUN --mount=type=cache,target=/root/.cache/uv \
    grep -v -i '^typeguard==' "${UV_CONSTRAINT}" > /tmp/release-constraints-tools.txt \
    && uv pip install -c /sgl-workspace/constraints.txt -c /tmp/release-constraints-tools.txt \
    datamodel_code_generator \
    pre-commit \
    pytest \
    black \
    isort \
    icdiff \
    wheel \
    scikit-build-core \
    py-spy \
    cubloaty \
    google-cloud-storage \
    pandas \
    matplotlib \
    tabulate \
    termplotlib \
    "runai-model-streamer[s3,gcs,azure]>=0.15.7" \
    && rm /tmp/release-constraints-tools.txt

# DeepEP needs SGL_NCCL_VERSION at runtime even if torch pins another version;
# install it after the constrained dependency solve so the solve cannot revert it.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --reinstall --no-deps \
        "nvidia-nccl-cu13==${SGL_NCCL_VERSION}"

# The `nixl` stub package is needed (it owns the `nixl` import path) but
# unconditionally requires nixl-cu12, so install it with --no-deps and pair it
# with the nixl-cu13 binary to avoid shipping wrong-CUDA libs.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install nixl nixl-cu13 --no-deps \
    && uv pip install "cuda-python>=13,<14"

# AI Dynamo from the wheels of the pinned commit (dynamo_wheels stage).
COPY --from=dynamo_wheels /wheels /tmp/dynamo-wheels
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --index-strategy unsafe-best-match \
        --extra-index-url https://pypi.nvidia.com/ \
        /tmp/dynamo-wheels/ai_dynamo_runtime-*.whl /tmp/dynamo-wheels/ai_dynamo-*.whl \
    && rm -rf /tmp/dynamo-wheels

# Install the AWS EFA userspace for NIXL's LIBFABRIC backend, Mooncake's EFA
# transport and NCCL over aws-ofi-nccl.
ARG EFA_INSTALLER_VERSION
ARG EFA_INSTALLER_SHA256
RUN --mount=type=bind,source=scripts/install_efa.sh,target=/tmp/install_efa.sh \
    bash /tmp/install_efa.sh
# LD_LIBRARY_PATH is required: under `--gpus` the NVIDIA toolkit reruns
# ldconfig, which puts the distro libfabric first in the cache.
ENV LD_LIBRARY_PATH="/opt/amazon/efa/lib:${LD_LIBRARY_PATH}" \
    PATH="/opt/amazon/efa/bin:${PATH}"

# CUDA 13.5 forward-compatible user-mode driver (620.70.06, the version the runs of record used), first on the
# library path, so processes run the 13.5 driver API on hosts with a 580.x kernel driver.
# It is NVIDIA driver software under the NVIDIA driver license; set
# ENABLE_CUDA_COMPAT=0 to build without it.
ARG ENABLE_CUDA_COMPAT=1
ARG CUDA_COMPAT_PACKAGE=cuda-compat-13-5
ARG CUDA_COMPAT_VERSION=620.70.06-1ubuntu1
RUN --mount=type=cache,target=/var/cache/apt,id=framework-apt \
    if [ "${ENABLE_CUDA_COMPAT}" = "1" ]; then \
        apt-get update \
        && apt-get install -y --no-install-recommends \
            "${CUDA_COMPAT_PACKAGE}=${CUDA_COMPAT_VERSION}" \
        && rm -rf /var/lib/apt/lists/* \
        && ls /usr/local/cuda-13.5/compat/libcuda.so.1; \
    else \
        mkdir -p /usr/local/cuda-13.5/compat; \
    fi
ENV LD_LIBRARY_PATH="/usr/local/cuda-13.5/compat:${LD_LIBRARY_PATH}"

# Add yank script
COPY --chown=root:root --chmod=755 docker/configs/yank /usr/local/bin/yank

# These configs are optional; users can override them by mounting their own files
COPY docker/configs/opt/.vimrc /opt/sglang/.vimrc
COPY docker/configs/opt/.tmux.conf /opt/sglang/.tmux.conf
COPY docker/configs/opt/.gitconfig /opt/sglang/.gitconfig

# Configure development environment
COPY docker/configs/.zshrc /root/.zshrc

# Fix Trivy-reported CVEs
# pip:             urllib3 (CVE-2025-43859), pillow (CVE-2026-25990)
# binutils family: CVE-2025-{1147,1148,3198,5244,5245,7545,7546,8225,11082,11083,11412,11413,11414,11494,11839,11840}
# libgnutls30t64:  CVE-2025-{9820,14831}
# libpam:          CVE-2024-10963
# libsqlite3-0:    CVE-2025-{6965,7709}
# libtasn1-6:      CVE-2025-13151
# dpkg:            CVE-2025-6297
# pillow is pinned here to the release set's 13.0.0 rather than in docker/release-constraints.txt,
# since the dependency solve above requires pillow<13.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --upgrade "urllib3>=2.6.3" "pillow==13.0.0"
RUN --mount=type=cache,target=/var/cache/apt,id=framework-apt \
    apt-get update && apt-get install -y --only-upgrade \
    binutils binutils-common binutils-x86-64-linux-gnu libbinutils \
    libctf0 libctf-nobfd0 libgprofng0 libsframe1 \
    libgnutls30t64 \
    libpam-modules libpam-modules-bin libpam-runtime libpam0g \
    libsqlite3-0 libtasn1-6 \
    dpkg dpkg-dev libdpkg-perl \
    && rm -rf /var/lib/apt/lists/*

# =============================================================================
# Copy sglang source and do editable install (LAST for better caching)
# =============================================================================

# Copy local source if building from local
FROM scratch AS local_src
COPY . /src

# Select the empty stage when disabled so those builds do not need access to the Mega repo.
FROM scratch AS mega_source_0
WORKDIR /src

# The GLM-5.3 release builds Mega from the commit pinned in docker/mega-release-ref.txt,
# fetched from GLM53_MEGA_REPO. The SGL_NVIDIA_MEGA_* arguments CI passes are not used,
# so every build of this branch gets the pinned Mega.
FROM base AS mega_source_1
ARG GLM53_MEGA_REPO
COPY docker/mega-release-ref.txt /tmp/mega-release-ref.txt
RUN ref="$(tr -d '[:space:]' < /tmp/mega-release-ref.txt)" \
    && { echo "${ref}" | grep -Eq '^[0-9a-f]{40}$' \
         || { echo "docker/mega-release-ref.txt must hold a 40-character SHA" && exit 1; }; } \
    && git init -q /src \
    && cd /src \
    && git remote add origin "${GLM53_MEGA_REPO}" \
    && git fetch -q --depth=1 origin "${ref}" \
    && git checkout -q FETCH_HEAD

FROM mega_source_${ENABLE_SGL_NVIDIA_MEGA} AS mega_source

FROM framework AS framework_final

ARG BRANCH_TYPE
ARG BUILD_TYPE
ARG CUDA_VERSION
ARG SGL_VERSION
ARG USE_LATEST_SGLANG

WORKDIR /sgl-workspace

# torch 2.14 pins cuBLAS 13.1, which has no SM120 GEMM kernels; SM120 images can opt into
# 13.4 (--build-arg SGL_CUBLAS_VERSION=13.4.3.11). Keep after every torch dependency install.
ARG SGL_CUBLAS_VERSION=
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ -n "${SGL_CUBLAS_VERSION}" ]; then \
        if [ "${CUDA_VERSION%%.*}" != "13" ]; then \
            echo "SGL_CUBLAS_VERSION installs the CUDA 13 cuBLAS wheel, not for CUDA ${CUDA_VERSION}" && exit 1; \
        fi; \
        uv pip install --reinstall --no-deps "nvidia-cublas==${SGL_CUBLAS_VERSION}"; \
    fi

COPY --from=local_src /src /tmp/local_src
RUN if [ "$BRANCH_TYPE" = "local" ]; then \
        cp -r /tmp/local_src /sgl-workspace/sglang; \
    elif [ "$USE_LATEST_SGLANG" = "1" ]; then \
        git clone --depth=1 https://github.com/sgl-project/sglang.git /sgl-workspace/sglang; \
    elif [ -z "$SGL_VERSION" ]; then \
        echo "ERROR: SGL_VERSION must be set when USE_LATEST_SGLANG=0 and BRANCH_TYPE!=local" && exit 1; \
    else \
        git clone --depth=1 --branch v${SGL_VERSION} https://github.com/sgl-project/sglang.git /sgl-workspace/sglang; \
    fi \
    && rm -rf /tmp/local_src

# Editable install (fast - dependencies already installed via constraints)
# Clean up __pycache__/tests/pyc in same RUN to avoid writing ~28k files to layer
# The Cargo cache mounts keep the crates fetched for the Rust extensions out of the image.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=cache,target=/root/.cargo/registry \
    --mount=type=cache,target=/root/.cargo/git \
    cd /sgl-workspace/sglang \
    && uv pip install --no-deps -e "python[${BUILD_TYPE}]" \
    && kernels lock python \
    && ( success=0; \
         # aarch64: kernels-community/sgl-flash-attn3 ships no arm variants; JIT-compile at runtime.
         # Remove this branch once arm cubins are published upstream.
         if [ "$(uname -m)" = "aarch64" ]; then \
             echo "Skipping kernels-community/sgl-flash-attn3 cubin download on aarch64 (no variants published upstream); kernels will be JIT-compiled at runtime"; \
             success=1; \
         else \
             for i in 1 2 3; do \
                 echo "Attempt $i/3: downloading sgl-kernel cubins..." && \
                 kernels download python && \
                 success=1 && break; \
                 echo "sgl-kernel cubin download failed, retrying in 30s..." && sleep 30; \
             done; \
             # x86: if no prebuilt sgl-flash-attn3 variant matches this torch+CUDA \
             # combo, fall back to runtime JIT instead of failing the build, \
             # mirroring the aarch64 branch. \
             if [ "$success" != "1" ]; then \
                 echo "WARNING: no matching sgl-flash-attn3 cubin variant for this torch+CUDA; kernels will be JIT-compiled at runtime"; \
                 success=1; \
             fi; \
         fi; \
         [ "$success" = "1" ] ) \
    && mkdir -p /root/.cache/huggingface /root/.cache/sglang \
    && ( if [ -f python/kernels.lock ]; then mv python/kernels.lock /root/.cache/sglang/; fi ) \
    && ( find /opt/sglang/lib/python3.12/site-packages -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true )

ENV SGLANG_RUST_BUILD_MODE=never


# Install the pre-built router from the parallel builder
COPY --from=router_builder /build/sgl-router-bin /opt/sglang/bin/sgl-router

# sgl-nvidia-mega: the NVIDIA megakernel plugin, inert unless a server passes
# --enable-nvidia-megakernel. Installed with CUDA >= 12.9 only (its kernels are
# SM103, compiled at runtime); disable with --build-arg ENABLE_SGL_NVIDIA_MEGA=0.
ARG ENABLE_SGL_NVIDIA_MEGA
RUN --mount=type=bind,from=mega_source,source=/src,target=/tmp/mega-src \
    --mount=type=cache,target=/root/.cache/uv \
    if [ "${ENABLE_SGL_NVIDIA_MEGA}" != "1" ]; then \
        echo "[sgl-nvidia-mega] skip (ENABLE_SGL_NVIDIA_MEGA=${ENABLE_SGL_NVIDIA_MEGA})"; \
    elif ! printf '%s\n' 12.9 "${CUDA_VERSION}" | sort -V -C; then \
        echo "[sgl-nvidia-mega] skip (CUDA_VERSION=${CUDA_VERSION} < 12.9)"; \
    else \
        mkdir -p /sgl-workspace/sgl-nvidia-mega \
        && cp -a /tmp/mega-src/. /sgl-workspace/sgl-nvidia-mega/ \
        && cd /sgl-workspace/sgl-nvidia-mega \
        && git rev-parse HEAD > /sgl-workspace/sgl-nvidia-mega.commit \
        && echo "[sgl-nvidia-mega] revision=$(cat /sgl-workspace/sgl-nvidia-mega.commit)" \
        && uv pip install --no-deps -e . \
        && cd / \
        && python3 -c "from importlib.metadata import entry_points; assert any(e.name == 'nvidia_megakernel' for e in entry_points(group='sglang.srt.plugins')), 'sgl-nvidia-mega plugin not registered'"; \
    fi

# MiniMax MSA (https://github.com/MiniMax-AI/MSA, MIT), editable because prefill compiles
# against its CUTLASS submodule; installed last so nothing overwrites its top-level packages.
# Its MSA-v1 monokernel plugin (integrations/sglang) serves --enable-nvidia-megakernel, inert
# unless a server passes the flag; commits that predate the plugin skip it.
ARG MSA_COMMIT
RUN --mount=type=cache,target=/root/.cache/pip \
    set -eu; \
    if [ -z "${MSA_COMMIT}" ]; then \
        echo 'WARNING: MSA_COMMIT is empty; the MSA kernels are not installed' >&2; \
    else \
        printf '%s\n' "${MSA_COMMIT}" | grep -Eq '^[0-9a-f]{40}$'; \
        git init /sgl-workspace/minimax-msa; \
        git -C /sgl-workspace/minimax-msa remote add origin https://github.com/MiniMax-AI/MSA.git; \
        git -C /sgl-workspace/minimax-msa fetch --depth 1 origin "${MSA_COMMIT}"; \
        git -C /sgl-workspace/minimax-msa checkout --detach FETCH_HEAD; \
        git -C /sgl-workspace/minimax-msa submodule update --init --recursive; \
        python3 -m pip install --no-deps -e /sgl-workspace/minimax-msa; \
        test -f /sgl-workspace/minimax-msa/third_party/cutlass/include/cutlass/cutlass.h; \
        python3 -c "import importlib.metadata as m; d = m.packages_distributions(); \
bad = {k: d.get(k) for k in ('inference', 'datas', 'msa_v1') if d.get(k) != ['minimax-msa']}; \
assert not bad, f'MSA top-level packages are shadowed or missing: {bad}'"; \
        if [ -f /sgl-workspace/minimax-msa/integrations/sglang/pyproject.toml ]; then \
            python3 -m pip install --no-deps -e /sgl-workspace/minimax-msa/integrations/sglang; \
            python3 -c "from importlib.metadata import entry_points; \
assert any(e.name == 'msa' for e in entry_points(group='sglang.srt.plugins')), 'MSA monokernel plugin not registered'"; \
        else \
            echo "MSA ${MSA_COMMIT} has no SGLang monokernel plugin; --enable-nvidia-megakernel has no MSA plugin" >&2; \
        fi; \
    fi

# The GLM-5.3 release components, checked after every install: the pinned Mega commit, FlashInfer from
# FLASHINFER_REF with its cubin store and no release cubin or jit-cache package, and the pinned AI Dynamo.
COPY docker/mega-release-ref.txt /opt/mega-release-ref.txt
RUN set -eu; \
    if [ "${ENABLE_SGL_NVIDIA_MEGA}" = "1" ]; then \
        test "$(cat /sgl-workspace/sgl-nvidia-mega.commit)" = "$(tr -d '[:space:]' < /opt/mega-release-ref.txt)"; \
    fi; \
    test -n "$(find "${FLASHINFER_CUBIN_DIR}" -type f -print -quit)"; \
    python3 -c "import importlib.metadata as m; \
v = {d.metadata['Name'].lower().replace('_', '-'): d.version for d in m.distributions()}; \
assert v.get('flashinfer-python') == '0.7.8', v.get('flashinfer-python'); \
extra = sorted(k for k in v if k.startswith(('flashinfer-cubin', 'flashinfer-jit-cache'))); \
assert not extra, extra; \
assert v.get('ai-dynamo') == v.get('ai-dynamo-runtime') == '1.9.0', (v.get('ai-dynamo'), v.get('ai-dynamo-runtime')); \
print('GLM-5.3 release components OK:', {k: v.get(k) for k in ('sglang', 'sgl-nvidia-mega', 'flashinfer-python', 'ai-dynamo', 'ai-dynamo-runtime', 'torch')})"

# The release pins constrain this build only. uv reads an empty UV_CONSTRAINT as no constraint file, so uv calls
# at runtime (e.g. a benchmark client creating its own venv) resolve freely.
ENV UV_CONSTRAINT=

# Set workspace directory
WORKDIR /sgl-workspace/sglang

# Keep build provenance at the end so metadata changes do not invalidate build layers.
ARG SGLANG_BUILD_COMMIT=unknown
ARG SGLANG_BUILD_URL=
ARG SGLANG_IMAGE_TAG=local/sglang:dev
ENV SGLANG_BUILD_COMMIT=${SGLANG_BUILD_COMMIT:-unknown} \
    SGLANG_BUILD_URL=${SGLANG_BUILD_URL:-} \
    SGLANG_IMAGE_TAG=${SGLANG_IMAGE_TAG:-local/sglang:dev}
LABEL org.opencontainers.image.source="https://github.com/sgl-project/sglang" \
      org.opencontainers.image.revision="${SGLANG_BUILD_COMMIT}" \
      org.opencontainers.image.version="${SGLANG_IMAGE_TAG}" \
      org.opencontainers.image.url="${SGLANG_BUILD_URL}" \
      ai.sglang.build.commit="${SGLANG_BUILD_COMMIT}" \
      ai.sglang.build.url="${SGLANG_BUILD_URL}" \
      ai.sglang.image.tag="${SGLANG_IMAGE_TAG}"

########################################################
########## Runtime Image ##############################
########################################################
#
# PURPOSE: Production runtime environment with JIT support
#
# This stage creates a production-ready image containing:
# - Pre-installed SGLang and CUDA dependencies
# - Full CUDA toolchain for JIT compilation (DeepGEMM, Triton, FlashInfer)
# - Optimized for inference workloads and deployment
# - Smaller than framework (no dev tools like vim, tmux, nsight, etc.)
#
# Use this stage when you need:
# - Production deployment of SGLang
# - JIT compilation support for FP8/microscaling kernels
# - Ready-to-run inference server environment
#
# Note: Uses devel base for complete NVCC toolchain required by DeepGEMM JIT
FROM nvidia/cuda:${CUDA_VERSION}-cudnn-devel-ubuntu24.04 AS runtime

ARG CUDA_VERSION
ARG TARGETARCH
ARG GDRCOPY_VERSION=2.5.1
ARG PYTHON_VERSION

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda \
    GDRCOPY_HOME=/usr/src/gdrdrv-${GDRCOPY_VERSION}/ \
    SGLANG_RUST_BUILD_MODE=never

# Add GKE default lib and bin locations + CUDA compiler paths for FlashInfer JIT
ENV PATH="${PATH}:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/cuda/nvvm/bin" \
    LD_LIBRARY_PATH="${LD_LIBRARY_PATH}:/usr/local/nvidia/lib:/usr/local/nvidia/lib64"

# Install runtime dependencies (devel base provides gcc/g++/build tools)
RUN --mount=type=cache,target=/var/cache/apt,id=runtime-apt \
    apt-get update && apt-get install -y --no-install-recommends --allow-change-held-packages \
    wget \
    # Core system utilities
    ca-certificates \
    netcat-openbsd \
    curl \
    ffmpeg \
    git \
    # Runtime libraries
    libopenmpi3 \
    libnuma1 \
    numactl \
    libibverbs1 \
    libibumad3 \
    librdmacm1 \
    libnl-3-200 \
    libnl-route-3-200 \
    ibverbs-providers \
    libgoogle-glog0v6t64 \
    libunwind8 \
    libboost-system1.83.0 \
    libboost-thread1.83.0 \
    libboost-filesystem1.83.0 \
    libgrpc++1.51t64 \
    libprotobuf32t64 \
    libhiredis1.1.0 \
    libcurl4 \
    libczmq4 \
    libfabric1 \
    libssl-dev \
    # RDMA runtime
    rdma-core \
    infiniband-diags \
    perftest \
    # Build tools for JIT compilation
    ninja-build \
    # NCCL packages needed for pynccl_allocator JIT compilation (-lnccl)
    libnccl2 \
    libnccl-dev \
    # GPG key verification
    gnupg2 \
    linux-libc-dev \
    && for py in python python3; do \
        rm -f /usr/bin/$py \
        && printf '#!/bin/sh\nexec /opt/sglang/bin/python "$@"\n' > /usr/bin/$py \
        && chmod +x /usr/bin/$py; \
    done \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# create virtual env for sglang to avoid conflict with system python packages
COPY --from=uv /uv /uvx /usr/local/bin/
COPY --from=base /opt/python /opt/python
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_LINK_MODE=copy \
    VIRTUAL_ENV=/opt/sglang
RUN UV_PYTHON_DOWNLOADS=never uv venv --python ${PYTHON_VERSION} /opt/sglang \
    && /opt/sglang/bin/python -VV
ENV PATH="/opt/sglang/bin:${PATH}"

# Set up locale
RUN apt-get update && apt-get install -y --no-install-recommends locales \
    && locale-gen en_US.UTF-8 \
    && rm -rf /var/lib/apt/lists/*

ENV LANG=en_US.UTF-8 \
    LANGUAGE=en_US:en \
    LC_ALL=en_US.UTF-8

# Fix Trivy-reported CVEs (see framework stage for full CVE list)
RUN --mount=type=cache,target=/var/cache/apt,id=runtime-apt \
    apt-get update && apt-get install -y --only-upgrade \
    binutils binutils-common binutils-x86-64-linux-gnu libbinutils \
    libctf0 libctf-nobfd0 libgprofng0 libsframe1 \
    libgnutls30t64 \
    libpam-modules libpam-modules-bin libpam-runtime libpam0g \
    libsqlite3-0 libtasn1-6 \
    dpkg dpkg-dev libdpkg-perl \
    && rm -rf /var/lib/apt/lists/*

# Copy Python site-packages from framework (already cleaned of __pycache__/tests/pyc files)
COPY --from=framework_final /opt/sglang/lib/python3.12/site-packages /opt/sglang/lib/python3.12/site-packages
COPY --from=framework_final /opt/sglang/bin/pip* /opt/sglang/bin/

# Copy SGLang workspace
COPY --from=framework_final /sgl-workspace /sgl-workspace

# Copy sgl-router binary
COPY --from=framework_final /opt/sglang/bin/sgl-router /opt/sglang/bin/sgl-router

# Copy sglang binary
COPY --from=framework_final /opt/sglang/bin/sglang /opt/sglang/bin/sglang

# Copy py-spy binary
COPY --from=framework_final /opt/sglang/bin/py-spy /opt/sglang/bin/py-spy

# Copy cache for kernels from kernels community
COPY --from=framework_final /root/.cache/huggingface /root/.cache/huggingface
COPY --from=framework_final /root/.cache/sglang /root/.cache/sglang

# Copy GDRCopy runtime libraries (but not the build artifacts)
COPY --from=framework_final /usr/lib/*-linux-gnu/libgdrapi.so* /usr/lib/
COPY --from=framework_final /usr/bin/gdrcopy_* /usr/bin/
COPY --from=framework_final /usr/src/gdrdrv-2.5.1 /usr/src/gdrdrv-2.5.1

# Fix DeepEP IBGDA symlink in runtime
RUN ln -sf /usr/lib/$(uname -m)-linux-gnu/libmlx5.so.1 /usr/lib/$(uname -m)-linux-gnu/libmlx5.so \
    && ldconfig

# Install the AWS EFA userspace, as in the framework image. Runs after the
# site-packages copy because the script checks NIXL's LIBFABRIC plugin.
ARG EFA_INSTALLER_VERSION
ARG EFA_INSTALLER_SHA256
RUN --mount=type=bind,source=scripts/install_efa.sh,target=/tmp/install_efa.sh \
    bash /tmp/install_efa.sh
ENV LD_LIBRARY_PATH="/opt/amazon/efa/lib:${LD_LIBRARY_PATH}" \
    PATH="/opt/amazon/efa/bin:${PATH}"

WORKDIR /sgl-workspace/sglang

# Keep build provenance at the end so metadata changes do not invalidate build layers.
ARG SGLANG_BUILD_COMMIT=unknown
ARG SGLANG_BUILD_URL=
ARG SGLANG_IMAGE_TAG=local/sglang:dev
ENV SGLANG_BUILD_COMMIT=${SGLANG_BUILD_COMMIT:-unknown} \
    SGLANG_BUILD_URL=${SGLANG_BUILD_URL:-} \
    SGLANG_IMAGE_TAG=${SGLANG_IMAGE_TAG:-local/sglang:dev}
LABEL org.opencontainers.image.source="https://github.com/sgl-project/sglang" \
      org.opencontainers.image.revision="${SGLANG_BUILD_COMMIT}" \
      org.opencontainers.image.version="${SGLANG_IMAGE_TAG}" \
      org.opencontainers.image.url="${SGLANG_BUILD_URL}" \
      ai.sglang.build.commit="${SGLANG_BUILD_COMMIT}" \
      ai.sglang.build.url="${SGLANG_BUILD_URL}" \
      ai.sglang.image.tag="${SGLANG_IMAGE_TAG}"

# Default command
CMD ["/bin/bash"]
