# GLM-5.3 release image

`docker/Dockerfile` on this branch builds the image the GLM-5.3 recipes run, with no
runtime overlay. It contains:

| component | source | pin |
|---|---|---|
| SGLang | this branch, `sgl-project/sglang` `glm53-agentx/consolidated` (build context, `BRANCH_TYPE=local`) | the checked-out commit |
| sgl-nvidia-mega | `GLM53_MEGA_REPO` (default github.com/sgl-project/sgl-nvidia-mega, branch `glm53-agentx/consolidated`) | `docker/mega-release-ref.txt` (see `mega-release.md`) |
| AI Dynamo (`ai-dynamo`, `ai-dynamo-runtime`) | wheels built from `DYNAMO_REPO` (default github.com/nvjullin/dynamo; `DYNAMO_REF` is the head of ai-dynamo/dynamo#19772) | `DYNAMO_REF` in `docker/Dockerfile` |
| Python dependencies | PyPI and the indexes the Dockerfile names | `docker/release-constraints.txt`, applied to every `uv pip install` of the build (not at runtime; kept in the image as `/opt/release-constraints.txt`) |
| CUDA user-mode driver | `cuda-compat-13-5` from NVIDIA's CUDA apt repository | `CUDA_COMPAT_VERSION` (620.70.06) |

Base image `nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04`; the host kernel driver can stay
on 580.x, since `/usr/local/cuda-13.5/compat` comes first on `LD_LIBRARY_PATH`. On a host
whose driver is newer than the compat package, build with `--build-arg ENABLE_CUDA_COMPAT=0`.
The compat libraries are NVIDIA driver software under the NVIDIA driver license.

## Official build

`lmsysorg/sglang:dev-glm53-agentx` (alias `dev-cu13-glm53-agentx`, `linux/amd64` and
`linux/arm64`) is built from this branch by `release-docker-dev.yml`:

```bash
gh workflow run release-docker-dev.yml -R sgl-project/sglang \
  --ref glm53-agentx/consolidated -f tag=glm53-agentx
```

## Local build

Build from a clean checkout: the build context is the repository root, and `.dockerignore`
follows `.gitignore`, so untracked files in a working tree would enter the image.

```bash
git clone --branch glm53-agentx/consolidated https://github.com/sgl-project/sglang.git
cd sglang
docker buildx build --target framework_final --platform linux/arm64 -f docker/Dockerfile \
  --build-arg CUDA_VERSION=13.0.3 --build-arg BUILD_TYPE=all \
  --build-arg INSTALL_FLASHINFER_JIT_CACHE=1 --build-arg BRANCH_TYPE=local \
  --build-arg SGLANG_BUILD_COMMIT="$(git rev-parse HEAD)" \
  --build-arg SGLANG_IMAGE_TAG=<registry>/<name>:<tag> \
  -t <registry>/<name>:<tag> .
```

GB300 nodes are aarch64 (`linux/arm64`); for x86_64 use `--platform linux/amd64` on an
x86_64 builder.

## Identity checks inside the image

- `cat /sgl-workspace/sgl-nvidia-mega.commit` equals `docker/mega-release-ref.txt`.
- `echo $SGLANG_BUILD_COMMIT` is the SGLang commit.
- `uv pip freeze` matches `docker/release-constraints.txt` for every package it lists.
- `python3 -c "import ctypes; v = ctypes.c_int(); ctypes.CDLL('libcuda.so.1').cuDriverGetVersion(ctypes.byref(v)); print(v.value)"`
  prints 13050 on a GPU node.

## Runtime notes

- sgl-nvidia-mega compiles CUDA C++ at load time, so the image keeps `nvcc` and the CUDA
  headers. Its GLM-5.3 spec accepts only the validated `nvidia-cutlass-dsl` (4.8.0).
- Recipe-level settings, not baked into the image: the prefill autotune seed
  (`MC_AUTOTUNE_SEED`, a recipe mount) and `SGLANG_JIT_CACHE_DIR`.
