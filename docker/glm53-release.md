# GLM-5.3 release image

`docker/Dockerfile` on this branch builds the image the GLM-5.3 AgentX recipes (GB300, Dynamo frontend, SGLang
prefill and decode workers) run, with no runtime overlay. Target: `framework_final`.

| component | source | pin |
|---|---|---|
| SGLang | this branch (build context, `BRANCH_TYPE=local`) | the checked-out commit |
| sgl-nvidia-mega | `GLM53_MEGA_REPO` (default github.com/nvjullin/sgl-nvidia-mega) | `docker/mega-release-ref.txt` (see `mega-release.md`) |
| FlashInfer (`flashinfer-python`) | wheel built from `FLASHINFER_REPO` at `FLASHINFER_REF` (main 78157a9d, version 0.7.8; the 0.7.8 release is a different commit) | `FLASHINFER_REF` |
| FlashInfer cubins | that commit's artifact download, in `/opt/flashinfer-cubins/<FLASHINFER_REF>` (`FLASHINFER_CUBIN_DIR`, `FLASHINFER_NO_DOWNLOAD=1`) | file list sha256 `FLASHINFER_CUBIN_LIST_SHA256` (arm64) / `FLASHINFER_CUBIN_LIST_SHA256_AMD64` (amd64) |
| AI Dynamo (`ai-dynamo`, `ai-dynamo-runtime` 1.9.0) | wheels built from `DYNAMO_REPO` (default github.com/nvjullin/dynamo) | `DYNAMO_REF`: main 28d33ae480 + ai-dynamo/dynamo#19772 |
| Python dependencies | PyPI and the indexes the Dockerfile names | `docker/release-constraints.txt`, applied to every `uv pip install` of the build (not at runtime; kept in the image as `/opt/release-constraints.txt`) |
| CUDA user-mode driver | `cuda-compat-13-5` from NVIDIA's CUDA apt repository | `CUDA_COMPAT_VERSION` (620.70.06) |

The build fails if the cubin store's file list, the installed Mega commit, the FlashInfer version or the Dynamo
version differ from the pins, or if a release `flashinfer-cubin` / `flashinfer-jit-cache` package is installed. The
`INSTALL_FLASHINFER_JIT_CACHE`, `FLASHINFER_VERSION` and `SGL_NVIDIA_MEGA_*` arguments CI passes have no effect on
these components.

Base image `nvidia/cuda:13.4.1-cudnn-devel-ubuntu24.04`. The host kernel driver can stay on 580.x, since
`/usr/local/cuda-13.5/compat` comes first on `LD_LIBRARY_PATH`. On a host whose driver is newer than the compat
package, build with `--build-arg ENABLE_CUDA_COMPAT=0`. The compat libraries are NVIDIA driver software under the
NVIDIA driver license.

## Startup

The image carries no prebuilt startup caches for GLM-5.3 (FlashInfer AOT modules for sm103a, SGLang JIT and CuTe
DSL objects). Each server compiles those kernels from the image's sources the first time it starts, as a cold start
does, so the first start of each worker shape takes several minutes longer than with such caches. Kernel code is
the same either way.

## Official build

`release-agentx-image.yml` builds `framework_final` from a branch of sgl-project/sglang and publishes
`lmsysorg/sglang-agentx:<tag>`:

```bash
gh workflow run release-agentx-image.yml -R sgl-project/sglang -f branch=<this branch> -f tag=<tag>
```

Every pinned commit must be reachable in its repository before the build: the Mega SHA in `GLM53_MEGA_REPO`,
`DYNAMO_REF` in `DYNAMO_REPO` and `FLASHINFER_REF` in `FLASHINFER_REPO`.

## Local build

Build from a clean checkout: the build context is the repository root, and `.dockerignore` follows `.gitignore`,
so untracked files in a working tree would enter the image.

```bash
docker buildx build --target framework_final --platform linux/arm64 -f docker/Dockerfile \
  --build-arg CUDA_VERSION=13.4.1 --build-arg BUILD_TYPE=all --build-arg BRANCH_TYPE=local \
  --build-arg SGLANG_BUILD_COMMIT="$(git rev-parse HEAD)" \
  --build-arg SGLANG_IMAGE_TAG=<registry>/<name>:<tag> \
  -t <registry>/<name>:<tag> .
```

GB300 nodes are aarch64 (`linux/arm64`); for x86_64 use `--platform linux/amd64` on an x86_64 builder.

## Identity checks inside the image

- `cat /sgl-workspace/sgl-nvidia-mega.commit` equals `docker/mega-release-ref.txt`.
- `echo $SGLANG_BUILD_COMMIT` is the SGLang commit.
- `echo $FLASHINFER_CUBIN_DIR` ends in `FLASHINFER_REF`.
- `uv pip freeze` matches `docker/release-constraints.txt` for every package it lists.
- `python3 -c "import ctypes; v = ctypes.c_int(); ctypes.CDLL('libcuda.so.1').cuDriverGetVersion(ctypes.byref(v)); print(v.value)"`
  prints 13050 on a GPU node.

## Runtime notes

- sgl-nvidia-mega and FlashInfer compile CUDA C++ at load time, so the image keeps `nvcc` and the CUDA headers.
  Mega's GLM-5.3 spec accepts only the validated `nvidia-cutlass-dsl` (4.8.0).
- The recipes set `SGLANG_CACHE_DIR` per job; nothing in the image depends on a cache directory.
- Use the `framework_final` target. The `runtime` target copies selected paths from it and leaves out the FlashInfer
  cubin store and the CUDA compat driver.
