# docker build -t sglang:xpu -f xpu.Dockerfile --build-arg http_proxy=${http_proxy} --build-arg https_proxy=${https_proxy} --build-arg no_proxy=${no_proxy} --no-cache .

# Use Intel deep learning essentials base image with Ubuntu 24.04
FROM intel/deep-learning-essentials:2026.2.0-devel-ubuntu24.04

# Avoid interactive prompts during package install
ENV DEBIAN_FRONTEND=noninteractive

# Define build arguments
ARG PYTHON_VERSION=3.12

ARG SG_LANG_REPO=https://github.com/sgl-project/sglang.git
ARG SG_LANG_BRANCH=main

ARG SG_LANG_KERNEL_REPO=https://github.com/sgl-project/sgl-kernel-xpu.git
# Branch, tag or commit SHA; only used when SG_LANG_KERNEL_SOURCE=source.
ARG SG_LANG_KERNEL_BRANCH=main
# wheel: prebuilt sglang-kernel-xpu pinned in pyproject_xpu.toml; source: build SG_LANG_KERNEL_BRANCH.
ARG SG_LANG_KERNEL_SOURCE=wheel

USER root

# Versioned Intel GPU stack instead of the base image's rolling PPA (see sgl-kernel-xpu#296).
# OMIX 0.5.0 (compute runtime 26.35) with IGC 2.43.9 swapped in for its own IGC 2.41.16: IGC 2.41.5-2.42.6
# miscompile the sgl-kernel-xpu MLA dsv4 sparse decode and MXFP4 quant kernels. Same stack as sgl-kernel-xpu.
ARG INTEL_OMIX_VERSION=0.5.0

RUN rm -f /etc/apt/sources.list.d/kobuk-team-ubuntu-intel-graphics-*.sources && \
    apt-get update && apt-get install -y curl gpg && \
    curl -fsSL https://repositories.intel.com/gpu/intel-graphics.key | \
        gpg --yes --dearmor --output /usr/share/keyrings/intel-graphics.gpg && \
    echo "deb [arch=amd64 signed-by=/usr/share/keyrings/intel-graphics.gpg] https://repositories.intel.com/gpu/ubuntu noble/intel-omix/${INTEL_OMIX_VERSION} unified" \
        > /etc/apt/sources.list.d/intel-gpu-noble.list && \
    # Fail here if the omix channel can't be fetched.
    apt-get update -o APT::Update::Error-Mode=any && \
    apt-get install -y \
        intel-gpu-compute intel-metrics-discovery clinfo \
        intel-media-va-driver-non-free libmfx-gen1 libvpl2 libvpl-tools libva-glx2 va-driver-all vainfo \
        ffmpeg && \
    rm -rf /var/lib/apt/lists/*

# Upstream IGC release debs in place of OMIX's libigc2/libigdfcl2. Empty libigc2/libigdfcl2 packages that depend on
# them keep the compute runtime's apt dependencies (libigc2 >= 2.41.5) satisfied for the apt-get installs below.
ARG IGC_VERSION=2.43.9
ARG IGC_BUILD=23453
RUN set -eux; mkdir /tmp/igc; cd /tmp/igc; \
    for p in intel-igc-core-2 intel-igc-opencl-2 intel-igc-core-devel intel-igc-opencl-devel; do \
        curl -fsSLO "https://github.com/intel/intel-graphics-compiler/releases/download/v${IGC_VERSION}/${p}_${IGC_VERSION}+${IGC_BUILD}_amd64.deb"; done; \
    dpkg -r --force-depends libigc2 libigdfcl2; \
    dpkg -i ./*.deb; \
    for pair in libigc2:intel-igc-core-2 libigdfcl2:intel-igc-opencl-2; do \
        n=${pair%%:*}; d=${pair#*:}; mkdir -p "shim_$n/DEBIAN"; \
        printf 'Package: %s\nVersion: %s-igcshim\nArchitecture: amd64\nMaintainer: none\nDepends: %s (= %s)\nDescription: empty, %s is provided by %s\n' \
            "$n" "${IGC_VERSION}" "$d" "${IGC_VERSION}" "$n" "$d" > "shim_$n/DEBIAN/control"; \
        dpkg-deb --build "shim_$n" "$n.deb"; dpkg -i "$n.deb"; done; \
    apt-mark hold libigc2 libigdfcl2 intel-igc-core-2 intel-igc-opencl-2; \
    apt-get check; \
    ldconfig; ldconfig -p | grep -E 'libigc\.so\.2 ' | grep -q /usr/local/lib; \
    cd /; rm -rf /tmp/igc


RUN apt-get update && apt-get install -y \
    python3-dev \
    build-essential \
    libssl-dev \
    protobuf-compiler \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:/root/.cargo/bin:$PATH"
# No toolchain yet: the sglang step below makes rust/rust-toolchain.toml's pin the default.
RUN curl --proto '=https' --retry 3 --retry-delay 2 --tlsv1.2 -sSf https://sh.rustup.rs \
| sh -s -- -y --no-modify-path --profile minimal --default-toolchain none
ENV VIRTUAL_ENV="/opt/venv"
ENV UV_PYTHON_INSTALL_DIR=/opt/uv/python
RUN uv venv --python ${PYTHON_VERSION} --seed ${VIRTUAL_ENV}
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

WORKDIR /sgl-workspace

RUN uv pip install --no-cache torch==2.16.0+xpu torchvision==0.29.2+xpu torchaudio==2.11.1+xpu --index-url https://download.pytorch.org/whl/xpu && \
    uv pip install --no-cache msgspec blake3 py-cpuinfo compressed_tensors gguf partial_json_parser einops tabulate

# SG_LANG_KERNEL_SOURCE=source points the sglang-kernel-xpu dependency at the kernel repo.
RUN echo "Cloning ${SG_LANG_BRANCH} from ${SG_LANG_REPO}" && \
    git clone --branch ${SG_LANG_BRANCH} --single-branch ${SG_LANG_REPO} sglang && \
    git -C sglang fetch --tags --force origin && \
    cd sglang && \
    # As in CI's install_rustup.sh: setuptools-rust runs cargo from python/, outside
    # the pin's cwd scope, so only the default makes it match rust/ and sgl-router/.
    rustup default "$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' rust/rust-toolchain.toml)" && \
    rustc --version && cargo --version && \
    cd python && \
    if [ "${SG_LANG_KERNEL_SOURCE}" = "source" ]; then \
        echo "Building sgl-kernel-xpu ${SG_LANG_KERNEL_BRANCH} from ${SG_LANG_KERNEL_REPO}" && \
        sed -i -E \
            -e 's|"sglang-kernel-xpu==[^"]*"|"sglang-kernel-xpu"|' \
            -e "s|^sglang-kernel-xpu = \{ index = [^}]* \}$|sglang-kernel-xpu = { git = \"${SG_LANG_KERNEL_REPO}\", rev = \"${SG_LANG_KERNEL_BRANCH}\" }|" \
            pyproject_xpu.toml && \
        grep -q '"sglang-kernel-xpu",' pyproject_xpu.toml && \
        grep -q '^sglang-kernel-xpu = { git = ' pyproject_xpu.toml && \
        export CMAKE_PREFIX_PATH="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)'):${CMAKE_PREFIX_PATH}"; \
    elif [ "${SG_LANG_KERNEL_SOURCE}" != "wheel" ]; then \
        echo "Invalid SG_LANG_KERNEL_SOURCE=${SG_LANG_KERNEL_SOURCE} (expected wheel or source)" && exit 1; \
    fi && \
    cp pyproject_xpu.toml pyproject.toml && \
    # Editable, as in the CUDA image: the Rust extension loader expects the rust/
    # workspace next to the package. The cargo target dir (~2.4 GB) stays out of the tree.
    CARGO_TARGET_DIR=/tmp/sglang-cargo-target uv pip install --no-cache -e ".[dev,diffusion,tracing]" && \
    rm -rf /tmp/sglang-cargo-target && \
    uv pip install --no-cache --no-deps xgrammar==0.1.33 && \
    uv pip install --no-cache apache-tvm-ffi==0.1.11

# Load the Rust extensions built in-tree above; under auto, a source checkout
# rebuilds every extension with cargo on first import.
ENV SGLANG_RUST_BUILD_MODE=never

# Test-only assets for the Rust extension tests: the TreeCore inspection build of the
# radix-tree extension (rust-ext-build supplies it to the CPU lane), and the gitignored
# goldens that rust/sglang-mm/tests/test_golden.py reads, which no CI job generates.
RUN cd /sgl-workspace/sglang && \
    SGLANG_CACHE_DIR=/tmp/sglang-rust-cache python3 -c "\
import shutil, sysconfig; from pathlib import Path; \
from sglang.srt.environ import envs; \
from sglang.srt.mem_cache.rust_tree_core import extension; \
envs.SGLANG_RUST_BUILD_MODE.set('auto'); \
built = extension.load_tree_core_extension(inspection=True); \
shutil.copy2(built.__file__, Path(extension.__file__).with_name('mem_cache_inspection' + sysconfig.get_config_var('EXT_SUFFIX')))" && \
    rm -rf /tmp/sglang-rust-cache && \
    python3 rust/sglang-mm/tests/generate_golden.py

# Install torch_memory_saver for release/resume_memory_occupation ("memory saver").
# XPU ships no prebuilt wheel: it is built from source against the local oneAPI +
# torch-XPU runtime (the .so links libsycl.so.<N>, which must match the installed
# intel-sycl-rt). TMS_PLATFORM=xpu forces the XPU backend; --no-build-isolation
# lets the build import the installed torch (above) so it can match the libsycl
# major to it -- under build isolation torch is absent and the match is skipped.
# Pinned (v0.0.10b2) so image builds are reproducible; bump via --build-arg.
ARG TORCH_MEMORY_SAVER_REF=a5c99f11b18ebb8e9fda71a68812e476ae49e417
# Base image already applies setvars.sh in its own layers (SETVARS_COMPLETED=1,
# icpx on PATH, LIBRARY_PATH/CPATH populated), so re-sourcing here is redundant.
RUN TMS_PLATFORM=xpu pip install --no-cache-dir --no-build-isolation \
    git+https://github.com/fzyzcjy/torch_memory_saver.git@${TORCH_MEMORY_SAVER_REF}

# Mooncake transfer engine for PD disaggregation and Mooncake store for HiCache
# L3, built with icpx (the XPU TUs use -fsycl). TENT carries the XPU path: on one
# node it copies KV card to card through Level Zero IPC (kvcache-ai/Mooncake#4379),
# so no RDMA NIC is needed. The store builds with icpx at this commit; the Rust
# bindings are not used by sglang, so WITH_STORE_RUST stays off. cmake --install
# puts mooncake_master in bin but leaves mooncake_client (the standalone store
# service the HiCache tests launch) in the build tree, so it is installed by hand.
# Both link libtent_metrics/libasio from /usr/local/lib, which needs an ldconfig
# after the install (mooncake_client's build-tree RUNPATH is gone with /tmp/Mooncake).
ARG MOONCAKE_REPO=https://github.com/kvcache-ai/Mooncake.git
ARG MOONCAKE_COMMIT=c67a88f381f69e869045f353539e90c76e738830
RUN git clone ${MOONCAKE_REPO} /tmp/Mooncake && \
    cd /tmp/Mooncake && \
    git checkout ${MOONCAKE_COMMIT} && \
    # Mooncake uses Boost headers only (as the script's SHCA path assumes), and
    # libboost-all-dev pulls OpenMPI, libfabric and a second UCX (about 500 MB).
    # The grep, anchored to the package entry, fails the build if a
    # MOONCAKE_COMMIT bump renames or drops it.
    grep -qE '^ +libboost-all-dev \\$' dependencies.sh && \
    sed -i 's/libboost-all-dev/libboost-dev/' dependencies.sh && \
    bash dependencies.sh -y && \
    cmake -S . -B build -G Ninja \
        -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
        -DCMAKE_BUILD_TYPE=Release -DENABLE_DEBUG_SYMBOLS=OFF \
        -DUSE_XPU=ON -DUSE_TENT=ON \
        -DWITH_STORE=ON -DWITH_STORE_RUST=OFF \
        -DBUILD_UNIT_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARK=OFF && \
    cmake --build build -j "$(nproc)" && \
    cmake --install build && \
    install -m 755 build/mooncake-store/src/mooncake_client /usr/local/bin/ && \
    ldconfig && \
    cd / && rm -rf /tmp/Mooncake /usr/local/go && \
    sed -i '\|/usr/local/go/bin|d' /root/.bashrc && \
    apt-get clean && rm -rf /var/lib/apt/lists/* && \
    python -c "import mooncake.engine, mooncake.store, mooncake.http_metadata_server" && \
    for bin in mooncake_master mooncake_client; do \
        command -v "$bin" && ! ldd "$(command -v "$bin")" | grep 'not found' || exit 1; \
    done

# UCX with the Level Zero (ze) and mlx5 transports, then NIXL on top of it, for
# the NIXL PD transfer backend. --with-ze=yes builds ZE copy and ZE IPC.
# A master commit, not a release: ZE IPC for Intel GPUs (openucx/ucx#11218) is in no
# release yet (not v1.22.0, v1.23.0-rc1 or the v1.23.x branch). Move to the first
# release tag that contains it.
ARG UCX_REPO=https://github.com/openucx/ucx.git
ARG UCX_COMMIT=d76cd54b62b64d263e5e588e91871085dc4da7b2
ARG UCX_INSTALL_DIR=/opt/ucx
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        autoconf automake libtool pkg-config libibverbs-dev libaio-dev && \
    git clone ${UCX_REPO} /tmp/ucx && \
    cd /tmp/ucx && \
    git checkout ${UCX_COMMIT} && \
    ./autogen.sh && \
    ./configure --prefix=${UCX_INSTALL_DIR} --with-mlx5=yes --with-ze=yes --enable-mt \
        --disable-static --enable-optimizations --disable-doxygen-doc && \
    make -j "$(nproc)" && \
    make -j install-strip && \
    cd / && rm -rf /tmp/ucx && \
    apt-get clean && rm -rf /var/lib/apt/lists/* && \
    test -f ${UCX_INSTALL_DIR}/lib/ucx/libuct_ze.so && \
    test -f ${UCX_INSTALL_DIR}/lib/ucx/libuct_ib_mlx5.so

# NIXL needs Abseil 20240116 or newer (older fails with VLOG not declared), but
# Mooncake's dependencies.sh pulls in Ubuntu's libabsl-dev 20220623. Build a static
# copy and put it first on PKG_CONFIG_PATH so meson resolves every absl module to it.
ARG ABSEIL_VERSION=20250814.1
ARG ABSEIL_PREFIX=/opt/abseil
# Record which NIXL build tools the venv lacks, so only those are removed after the
# NIXL build; ones sglang already depends on (ninja, pyyaml) stay.
RUN for pkg in meson ninja pybind11 meson-python patchelf pyyaml tomlkit; do \
        pip show -q "$pkg" >/dev/null 2>&1 || echo "$pkg"; \
    done > /tmp/nixl-build-only.txt && \
    pip install --no-cache-dir meson ninja pybind11 && \
    curl -fsSL https://github.com/abseil/abseil-cpp/releases/download/${ABSEIL_VERSION}/abseil-cpp-${ABSEIL_VERSION}.tar.gz \
        | tar xz -C /tmp && \
    cmake -S /tmp/abseil-cpp-${ABSEIL_VERSION} -B /tmp/absl_build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=${ABSEIL_PREFIX} \
        -DCMAKE_CXX_STANDARD=20 \
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
        -DBUILD_SHARED_LIBS=OFF \
        -DABSL_PROPAGATE_CXX_STD=ON \
        -DBUILD_TESTING=OFF && \
    ninja -C /tmp/absl_build install && \
    rm -rf /tmp/abseil-cpp-${ABSEIL_VERSION} /tmp/absl_build

# libaio-dev (installed with the UCX build deps) gives NIXL's POSIX plugin the Linux AIO
# queue, which works where Docker's default seccomp profile blocks io_uring.
# NIXL's documented source install: the nixl-cu12 Python package, the C++ libraries
# and plugins, then the nixl meta package. The Python package keeps a RUNPATH to the
# meson prefix for libnixl_common and friends, so both builds must share NIXL_PREFIX.
# --no-build-isolation reuses the image's XPU torch (pyproject pins a CUDA torch).
ARG NIXL_REPO=https://github.com/ai-dynamo/nixl.git
# Includes ai-dynamo/nixl#1536: the UCX plugin passes the VRAM memory type to UCX at
# registration (auto-selects ze-device on a ZE-only UCX), so XPU memory is not
# misclassified as host and no UCX_MEMTYPE_CACHE override is needed.
ARG NIXL_COMMIT=466ebb1ccc5a6e4e8cbaf954c94020400c9ae876
ARG NIXL_PREFIX=/opt/nixl
RUN export PKG_CONFIG_PATH=${ABSEIL_PREFIX}/lib/pkgconfig:${UCX_INSTALL_DIR}/lib/pkgconfig${PKG_CONFIG_PATH:+:${PKG_CONFIG_PATH}} && \
    pip install --no-cache-dir meson-python patchelf pyyaml tomlkit && \
    git clone ${NIXL_REPO} /tmp/nixl && \
    cd /tmp/nixl && \
    git checkout ${NIXL_COMMIT} && \
    pip install --no-cache-dir --no-deps --no-build-isolation . \
        --config-settings=setup-args="-Dprefix=${NIXL_PREFIX}" \
        --config-settings=setup-args="-Ducx_path=${UCX_INSTALL_DIR}" \
        --config-settings=setup-args="-Denable_plugins=UCX,POSIX" \
        --config-settings=setup-args="-Dbuild_examples=false" && \
    meson setup build --prefix=${NIXL_PREFIX} --buildtype=release \
        -Dinstall_headers=true -Ducx_path=${UCX_INSTALL_DIR} \
        -Denable_plugins=UCX,POSIX -Dbuild_examples=false && \
    ninja -C build install && \
    pip install --no-cache-dir --no-deps build/src/bindings/python/nixl-meta/nixl-*-py3-none-any.whl && \
    xargs -r pip uninstall -y < /tmp/nixl-build-only.txt && \
    cd / && rm -rf /tmp/nixl /tmp/nixl-build-only.txt
# The HiCache L3 tests start POSIX with the Linux AIO queue (Docker's seccomp blocks
# io_uring); the plugin loads without libaio, so start the backend to fail the build instead.
RUN python -c "from nixl._api import nixl_agent, nixl_agent_config; \
a = nixl_agent('agent1', nixl_agent_config(backends=[])); \
assert 'POSIX' in a.get_plugin_list(), a.get_plugin_list(); \
a.create_backend('POSIX', {'use_aio': 'true'})"

# The PD tests launch sgl-router between the prefill and decode servers, built
# from the same clone as the sglang install above.
RUN cd /sgl-workspace/sglang/sgl-router && \
    CARGO_TARGET_DIR=/tmp/sgl-router-target cargo build --locked --release --bin sgl-router && \
    install -m 0755 /tmp/sgl-router-target/release/sgl-router /usr/local/bin/sgl-router && \
    rm -rf /tmp/sgl-router-target

CMD ["bash"]
