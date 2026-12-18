# Qwen3.8-Flash-Next image (Rubin VR200 and GB300, arm64) of branch qwen38-fn-rubin, built by
# .github/workflows/release-docker-dev.yml. Starts from lmsysorg/sglang:qwen38-fn-rubin-c2f1df5 (docker/Dockerfile.cu134
# at SGL_BASE, target runtime) and changes only three things: /sgl-workspace/sglang moves to the build context's HEAD,
# the Rust TreeCore is rebuilt from it, and the base's ai-dynamo gets docker/patches/ai-dynamo-<version>.
# Build context: the repository root with its .git, deep enough to contain SGL_BASE.
ARG BASE_IMAGE=lmsysorg/sglang@sha256:4b926c6be5aac443dd1ad86ace5138c10e520a49867e907f1dd3e0d2b48a1f0b

FROM ${BASE_IMAGE} AS tree
ARG SGL_BASE=c2f1df56ee2b7c775d2d6bbe463eab9f7a7f24cd
WORKDIR /sgl-workspace/sglang
# The tracked files at HEAD over the base checkout, minus what the branch deleted since SGL_BASE; .git becomes a
# depth-1 repository at HEAD. Untracked build outputs of the base stay. upload-pack gets its own safe.directory:
# git drops -c config for local transports, so a .git not owned by the RUN user would fail the fetch.
# hadolint ignore=SC2086
RUN --mount=type=bind,source=.git,target=/tmp/src.git \
    set -euf; \
    deleted=$(git -c safe.directory='*' --git-dir=/tmp/src.git diff --name-only --no-renames --diff-filter=D \
        "${SGL_BASE}" HEAD); \
    rm -rf .git; \
    git init -q; \
    git remote add origin https://github.com/sgl-project/sglang; \
    git -c safe.directory='*' fetch -q --depth 1 --upload-pack="git -c safe.directory='*' upload-pack" \
        file:///tmp/src.git HEAD; \
    git reset -q --hard FETCH_HEAD; \
    rm -f ${deleted}

FROM tree AS treecore
ARG RUST_TOOLCHAIN=1.92.0
ENV PATH="/root/.cargo/bin:${PATH}"
RUN curl --proto '=https' --tlsv1.2 --retry 3 --retry-delay 2 -sSf https://sh.rustup.rs -o /tmp/rustup-init.sh \
    && sh /tmp/rustup-init.sh -y --no-modify-path --profile minimal --default-toolchain "${RUST_TOOLCHAIN}"
# Same build as Dockerfile.cu134's framework stage, then the crate's unit tests against the same torch.
# RUSTUP_TOOLCHAIN overrides rust/rust-toolchain.toml (channel "1.92"); without it cargo test, run from the crate
# dir, needs rustup to auto-install that channel as a second toolchain.
ENV RUSTUP_TOOLCHAIN=${RUST_TOOLCHAIN}
WORKDIR /sgl-workspace/sglang/python
RUN SGLANG_BUILD_RUST_EXTS=mem_cache python3 setup.py build_rust --inplace \
    && python3 -c 'import runpy, subprocess, sys; from pathlib import Path; \
c = Path("/sgl-workspace/sglang/rust/sglang-radix-tree"); \
b = runpy.run_path("sglang/srt/rust_extensions/torch_build.py")["torch_build_configuration"]( \
    compat_header=c / "torch_compat.h", python_module="sglang.srt.mem_cache.rust_tree_core.mem_cache"); \
sys.exit(subprocess.run(["cargo", "test", "--release", "--lib", "--locked"], cwd=c, env=b.environment).returncode)'

FROM tree
COPY --from=treecore /sgl-workspace/sglang/python/sglang/srt/mem_cache/rust_tree_core/mem_cache.*.so \
    /sgl-workspace/sglang/python/sglang/srt/mem_cache/rust_tree_core/
RUN sh docker/patches/ai-dynamo-1.8.0.dev20261201/apply.sh \
    && SGLANG_RUST_BUILD_MODE=never python3 -c 'from sglang.srt.mem_cache.rust_tree_core import extension as e; \
b = e.RustUnifiedTreeCoreBinding; \
assert all(hasattr(b, n) for n in ("device_value_epoch_max", "host_eviction_candidates_cascade")), e.bindings.__file__; \
print(e.bindings.__file__)'

ARG SGLANG_BUILD_COMMIT=unknown
ARG SGLANG_BUILD_URL=
ARG SGLANG_IMAGE_TAG=local/sglang:dev
ARG BASE_IMAGE
ENV SGLANG_BUILD_COMMIT=${SGLANG_BUILD_COMMIT:-unknown} \
    SGLANG_BUILD_URL=${SGLANG_BUILD_URL:-} \
    SGLANG_IMAGE_TAG=${SGLANG_IMAGE_TAG:-local/sglang:dev}
LABEL org.opencontainers.image.source="https://github.com/sgl-project/sglang" \
      org.opencontainers.image.revision="${SGLANG_BUILD_COMMIT}" \
      org.opencontainers.image.version="${SGLANG_IMAGE_TAG}" \
      org.opencontainers.image.url="${SGLANG_BUILD_URL}" \
      ai.sglang.build.commit="${SGLANG_BUILD_COMMIT}" \
      ai.sglang.build.url="${SGLANG_BUILD_URL}" \
      ai.sglang.image.tag="${SGLANG_IMAGE_TAG}" \
      ai.sglang.base.image="${BASE_IMAGE}"
