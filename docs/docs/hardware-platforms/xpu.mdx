---
title: XPU
sidebarTitle: Intel GPUs (XPU)
---
The document addresses how to set up the [SGLang](https://github.com/sgl-project/sglang) environment and run LLM inference on Intel GPU, [see more context about Intel GPU support within PyTorch ecosystem](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html).

Specifically, SGLang is optimized for [Intel® Arc™ Pro B-Series Graphics](https://www.intel.com/content/www/us/en/ark/products/series/242616/intel-arc-pro-b-series-graphics.html) and [
Intel® Arc™ B-Series Graphics](https://www.intel.com/content/www/us/en/ark/products/series/240391/intel-arc-b-series-graphics.html).

A number of popular LLMs are optimized and run efficiently on XPU, including the most notable open-source models like Llama series, Qwen series, and Diffusion model series like FLUX and Z-Image.
Please check the [SGLang Cookbook pages](https://docs.sglang.io/cookbook/intro) in which the support status and example commands can be found.

Quantized MoE models are covered separately in
[MXFP4 MoE Quantization](#mxfp4-moe-quantization) and
[FP8 and MXFP8 MoE quantization](#fp8-and-mxfp8-moe-quantization) below.

## Installation

### Install From Source

Currently SGLang XPU only supports installation from source. Please refer to ["Getting Started on Intel GPU"](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html) to install XPU dependency.

```bash Command
# Below commands shows Ubuntu/Debian OS as example, other OS requires similar command change
# add sudo if required to install below packages
# Install curl and protobuf compiler

apt-get update && apt-get install -y curl protobuf-compiler

# Install Rust (non-interactive)
curl --proto '=https' --tlsv1.2 --retry 3 --retry-delay 2 -sSf https://sh.rustup.rs | sh -s -- -y
# Make cargo available in the current shell
source "$HOME/.cargo/env"

# Install uv, then create and activate a virtual environment
# --seed installs pip into the venv, which the pip fallback below needs
pip install uv
uv venv --python 3.12 --seed sgl-xpu
source sgl-xpu/bin/activate

uv pip install xgrammar==0.1.33 --no-deps # xgrammar will introduce CUDA-enabled triton which might conflict with XPU

# Clone the SGLang code
git clone https://github.com/sgl-project/sglang.git
cd sglang
# Use a recent XPU-enabled tag: the commands below assume v0.5.22 or v0.5.23.
# Earlier tags need changes here: v0.5.3.post1 ships no python/pyproject_xpu.toml
# for the `cp` below, and v0.5.10.post1 has no `diffusion` extra and pins
# torch==2.10.0+xpu. If SGLang-Omni is going to run on top of this build, use
# v0.5.23: Omni's XPU port targets that release's APIs and carries no
# compatibility shims for later ones.
git checkout <YOUR-DESIRED-VERSION>

# Use dedicated toml file
cd python
cp pyproject_xpu.toml pyproject.toml
# Install SGLang dependent libs, and build SGLang main package
uv pip install -v ".[dev,diffusion]"
```

> **Note**: the uv command above resolves `torch==2.14.0+xpu` through the `[[tool.uv.index]]`
> and `[tool.uv.sources]` sections of `pyproject_xpu.toml`. The two tags that pin that torch —
> `v0.5.22` and `v0.5.23` — carry neither section, so on them it stops with
> `Because there is no version of torch==2.14.0+xpu and you require torch==2.14.0+xpu, we can
> conclude that your requirements are unsatisfiable`. On those tags pass the indexes
> explicitly (`uv pip install -v ".[dev,diffusion]" --extra-index-url
> https://download.pytorch.org/whl/xpu --extra-index-url https://docs.sglang.io/whl/xpu/`) or
> use the pip command below.

pip ignores the `[tool.uv.*]` sections of `pyproject.toml`. To install with pip instead of uv, pass the package indexes explicitly:

```bash Command
pip install -v ".[dev,diffusion]" \
    --extra-index-url https://download.pytorch.org/whl/xpu \
    --extra-index-url https://docs.sglang.io/whl/xpu/
```

> **Note**: `uv venv` ships no `pip`, so the pip command above fails with
> `No module named pip` in the `sgl-xpu` environment. Creating it with `--seed`
> (`uv venv --python 3.12 --seed sgl-xpu`, as `docker/xpu.Dockerfile` does) installs pip for
> you; otherwise run `uv pip install pip` once, or keep using the `uv pip install` form.

### Runtime environment

Do **not** `source /opt/intel/oneapi/setvars.sh` in the shell that builds or runs SGLang unless
the `/opt/intel/oneapi` install matches the runtime the `torch+xpu` wheel was built against.
`setvars.sh` prepends `/opt/intel/oneapi/compiler/<version>/lib` to `LD_LIBRARY_PATH`, so the
`libur_loader.so.0` found there is loaded in preference to the `intel-cmplr-lib-ur` copy that
sits beside `libsycl.so.9` in the environment (`$ORIGIN`). With a toolchain newer than the wheel
runtime the two disagree:

```text
ImportError: .../libsycl.so.9: undefined symbol: urKernelSetArgLocal, version LIBUR_LOADER_0.12
```

Both libraries declare the `LIBUR_LOADER_0.12` version node; the symbol itself was dropped from
the toolkit. A oneAPI 2026.2 `libur_loader.so.0.12.0` exports no `urKernelSetArgLocal`, while
the copy shipped by `intel-cmplr-lib-ur` 2026.1.0 (the runtime of `torch==2.14.0+xpu`) exports
`urKernelSetArgLocal@@LIBUR_LOADER_0.12`. A host at the matching 2026.1 version — for example
`intel/deep-learning-essentials:2026.1.3-devel-ubuntu24.04` — sources `setvars.sh` without harm.

The shadowing breaks any step that imports torch, including the `setuptools-rust` build of
SGLang itself. If the shell is already contaminated, `deactivate`, start a fresh shell and
re-activate — or run the command with `LD_LIBRARY_PATH=` to drop the inherited value.

A basic single-node launch then needs no further environment variables; the XPU backend is
auto-detected. The sections below add their own, each scoped to the feature described there:
`ZE_AFFINITY_MASK` with `--base-gpu-id` for device selection, `MC_USE_TENT` and
`MOONCAKE_PROTOCOL` for P/D disaggregation, `SGLANG_ADMIN_API_KEY` for the memory-saver admin
endpoints, and `SGLANG_ENABLE_WAR_BARRIER`/`SGLANG_FORCE_COARSE_WAR_BARRIER` for stream-level
sync. The one source build that does need the toolkit — `torch_memory_saver` under Memory
Saver below — is the case where `setvars.sh` has to be sourced.

SGLang queries `torch.xpu.mem_get_info()` for device-wide free memory, clamped
by `total_memory - torch.xpu.memory_allocated()` (and falling back to it when
Level Zero Sysman is unavailable, such as WSL2 GPU-PV). Some `torch 2.14.0+xpu`
environments report `free == total` from `mem_get_info()`; clamping protects
single-process sizing, while cross-process visibility still depends on driver
and PyTorch support.

### Install Using Docker

It is recommended to use Docker for setting up the SGLang environment.

#### Pull from Docker Hub

Pull the prebuilt docker image of SGLang package releases from the [`lmsysorg/sglang-xpu`](https://hub.docker.com/r/lmsysorg/sglang-xpu/tags) repository, tagged by version (`lmsysorg/sglang-xpu:vX.Y.Z`).
Releases earlier than v1.0.1 stay in `lmsysorg/sglang` with an `xpu` suffix (see [Docker image repositories](/docs/get-started/install#docker-image-repositories)), so v1.0.0 is pulled with:

```bash Command
docker pull lmsysorg/sglang:v1.0.0-xpu
```

#### Build from Dockerfile

[The SGLang XPU Dockerfile](https://github.com/sgl-project/sglang/blob/main/docker/xpu.Dockerfile) is provided to facilitate the installation.
Replace `<secret>` below with your [HuggingFace access token](https://huggingface.co/docs/hub/en/security-tokens).

```bash Command
# Clone the SGLang repository
git clone https://github.com/sgl-project/sglang.git
cd sglang/docker

# Build the docker image
docker build -t sglang-xpu:latest -f xpu.Dockerfile .

# Initiate a docker container
docker run \
    -it \
    --privileged \
    --ipc=host \
    --network=host \
    --user root \
    --group-add $(getent group video | cut -d: -f3) \
    --device /dev/dri \
    -v /dev/dri/by-path:/dev/dri/by-path \
    -v /dev/shm:/dev/shm \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -p 30000:30000 \
    -e "HF_TOKEN=<secret>" \
    sglang-xpu:latest /bin/bash
```

## Launch of the Serving Engine

Example command to launch SGLang serving:

```bash
sglang serve                         \
    --model-path <MODEL_ID_OR_PATH>  \
    --trust-remote-code              \
    --device xpu                     \
    --host 0.0.0.0                   \
    --tp 2                           \   # using multi GPUs
    --attention-backend intel_xpu    \   # using intel optimized XPU attention backend
    --page-size                      \   # intel_xpu attention backend supports [32, 64, 128]
```

To run the vision encoder and the language model of a multimodal model as separate servers, see [EPD disaggregation on Intel XPU](/docs/advanced_features/epd_disaggregation#intel-xpu).

## MXFP4 MoE Quantization

Native MXFP4 MoE checkpoints (OCP microscaling FP4: packed `e2m1` weights plus
per-32-element `ue8m0` block scales) run on Intel GPUs through the
`sgl-kernel-xpu` W4A16 grouped GEMM. The expert weights stay in the checkpoint's
packed layout end to end — there is no dequantization to BF16 — so GPT-OSS-20B
loads in roughly 13 GB rather than the ~42 GB a BF16 upcast would need, which is
what lets it fit on a single 24 GB card.

The `mxfp4` method is registered automatically on `--device xpu`, which already
requires `sgl-kernel-xpu` — no extra flag is needed:

```bash
sglang serve                        \
    --model-path openai/gpt-oss-20b \
    --device xpu                    \
    --attention-backend intel_xpu
```

**Tested models:**

| Model | Notes |
|:---|:---|
| [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) | 32 experts, top-k 4, hidden 2880, intermediate 2880; clamped-swiglu activation (`gemm1_alpha` 1.702, limit 7.0) with expert biases |

**Requirements and limitations:**

| Item | Status |
|---|---|
| GPU architecture | Xe2 / BMG only (Intel® Arc™ B-Series and Arc™ Pro B-Series) |
| Quantized layers | Fused MoE experts only; attention, router, embeddings and LM head stay BF16 (per the checkpoint's `modules_to_not_convert`) |
| Activations | BF16 (W4A16). Clamped swiglu (GPT-OSS) and plain SiLU are supported |
| Expert parallelism | Not yet validated on this path |

## FP8 and MXFP8 MoE Quantization

FP8 and MXFP8 MoE models run on Intel GPUs through `sgl-kernel-xpu` grouped GEMM
kernels and Triton. The `fp8` and `compressed-tensors` methods are supported
automatically on `--device xpu` (default runner is `auto`):

```bash
sglang serve                 \
    --model-path <model-path> \
    --device xpu             \
    --attention-backend intel_xpu
```

| Weight format | Native XPU path | Notes |
|:---|:---|:---|
| FP8 per-tensor | Supported | Per-expert scalar scales |
| FP8 block-wise [128, 128] | Supported | DeepSeek-V3 / Mixtral FP32 block scales |
| MXFP8 block-wise [1, 32] | Supported | OCP microscaling UE8M0 scales per 32 elements, including online quantization |

The native path supports BF16 activations with gated SiLU, gated GELU (`gelu_tanh`),
non-gated squared ReLU, and GPT-OSS / DeepSeek-V4 SwiGLU. Expert biases and routed
scaling are supported.

Configurations not handled by the native path (such as FP16 activations, per-channel
scales, other block shapes, uncombined expert outputs, input-side router weighting,
exact erf GELU, or expert parallelism), as well as an explicit
`--moe-runner-backend triton`, automatically use the Triton MoE runner.

## Benchmarking with Requests

Benchmark from another terminal with `sglang.benchmark.server_traffic`:

```bash
python -m sglang.benchmark.server_traffic   \
    --dataset-name random        \
    --random-input-len 1024      \
    --random-output-len 1024     \
    --num-prompts 1              \
    --request-rate inf           \
    --random-range-ratio 1.0
```

The detail explanations of the parameters can be looked up by the command:

```bash
python -m sglang.benchmark.server_traffic -h
```

Additionally, the requests can be formed with
[OpenAI Completions API](../basic_usage/openai_api_completions)
and sent via the command line (e.g. using `curl`) or via your own script.

## XPU Graph [Experimental]

SGLang enables XPU graph capture to reduce per-step kernel-launch overhead.

| Phase | Backend | Mechanism | Default |
|---|---|---|---|
| Decode | `full` | One `torch.xpu.XPUGraph` per batch size, captured on startup | **Off** (opt-in) |
| Prefill | `full` | One `torch.xpu.XPUGraph` per token-length bucket, capturing the whole prefill forward | **Off** (opt-in) |
| Prefill | `breakable` | Segmented `torch.xpu.XPUGraph` capture/replay (no `torch.compile`); eager break points at attention / MoE boundaries | **Off** (opt-in) |

### Enable Decode Graph

Decode graph capture is **opt-in** on XPU. Enable it explicitly:

```bash
python -m sglang.launch_server --model-path <MODEL> --device xpu \
    --cuda-graph-backend-decode full
```

### Enable Prefill Graph

Prefill graph capture is **opt-in** on XPU and must be enabled explicitly.
The available backends are `full` and `breakable`.

#### full

Captures the full prefill forward as one `torch.xpu.XPUGraph` per
token-length bucket. For `full` prefill, the graph also fixes the
number of request slots baked into each capture. If you do not set that
explicitly, SGLang derives it from `chunked_prefill_size // 512` and
clamps it by the phase-level `max_bs`.

```bash
python -m sglang.launch_server --model-path <MODEL> --device xpu \
    --cuda-graph-backend-prefill full
```

To override the request-slot cap for `full` prefill, pass it through
`--cuda-graph-config`, for example:

```bash
python -m sglang.launch_server --model-path <MODEL> --device xpu \
    --cuda-graph-config '{"prefill":{"backend":"full","bs":[64,128,256],"full_prefill_max_req":8}}'
```

#### breakable

Captures the transformer stack as segmented `XPUGraph`s with eager break points
at attention / MoE boundaries, without `torch.compile`:

```bash
python -m sglang.launch_server --model-path <MODEL> --device xpu \
    --cuda-graph-backend-prefill breakable
```

You can also configure both phases together with a single `--cuda-graph-config` JSON argument:

```bash
python -m sglang.launch_server --model-path <MODEL> --device xpu \
    --cuda-graph-config '{"decode":{"backend":"full"},"prefill":{"backend":"breakable"}}'
```

### Enable torch.compile for Decode

`--enable-torch-compile` adds a `torch.compile` pass on top of the decode
XPU graph: the model forward is compiled first, and the compiled forward is
then captured as an `XPUGraph`. This can reduce per-kernel overhead further
but increases startup time.

```bash
python -m sglang.launch_server --model-path <MODEL> --device xpu \
    --enable-torch-compile
```

### Disable XPU Graph

Both phases are disabled by default. To explicitly disable them anyway:

```bash
# Disable decode graph (already off by default; explicit form)
python -m sglang.launch_server --model-path <MODEL> --device xpu \
    --cuda-graph-backend-decode=disabled

# Disable prefill graph (already off by default; explicit form)
python -m sglang.launch_server --model-path <MODEL> --device xpu \
    --cuda-graph-backend-prefill=disabled

# Disable both phases
python -m sglang.launch_server --model-path <MODEL> --device xpu \
    --cuda-graph-backend-decode=disabled \
    --cuda-graph-backend-prefill=disabled
```

### Customize Capture Buckets

By default, prefill capture sizes are derived from `--chunked-prefill-size`.
To specify explicit token-length buckets:

```bash
python -m sglang.launch_server \
    --model-path <MODEL> --device xpu \
    --cuda-graph-backend-prefill breakable \
    --cuda-graph-bs-prefill 64 128 256 512
```

To specify explicit decode graph batch sizes:

```bash
python -m sglang.launch_server \
    --model-path <MODEL> --device xpu \
    --cuda-graph-bs-decode 1 2 4 8
```

### Server Args

| Argument | XPU allowed values | Default | Description |
|---|---|---|---|
| `--cuda-graph-backend-decode` | `full`, `disabled` | `disabled` | Backend for the decode phase. Set to `full` to enable. |
| `--cuda-graph-backend-prefill` | `full`, `breakable`, `disabled` | `disabled`* | Backend for the prefill phase. Set to `full` or `breakable` explicitly to enable. |
| `--cuda-graph-bs-prefill` | list of ints | auto | Explicit token-length buckets to capture for prefill. |
| `--cuda-graph-bs-decode` | list of ints | auto | Explicit batch sizes to capture for decode. |
| `--cuda-graph-config` | JSON string | — | One-shot JSON config for both phases, e.g. `'{"decode":{"backend":"full"},"prefill":{"backend":"full"}}'` or `'{"decode":{"backend":"full"},"prefill":{"backend":"breakable"}}'`. Overrides all per-phase flags. |
| `--disable-decode-cuda-graph` | — | `False` | Shorthand for `--cuda-graph-backend-decode=disabled`. |
| `--disable-prefill-cuda-graph` | — | `False` | Shorthand for `--cuda-graph-backend-prefill=disabled`. |
| `--enable-torch-compile` | — | `False` | Apply `torch.compile` on top of the decode XPU graph for further kernel optimization. |
| `--torch-compile-max-bs` | int | `32` | Maximum batch size compiled by `torch.compile` when `--enable-torch-compile` is set. |

\* Prefill graph is auto-disabled on XPU unless you lock the backend explicitly
via `--cuda-graph-backend-prefill` or `--cuda-graph-config`.

### Limitations

| Feature | Status |
|---|---|
| In-graph event synchronization | Not supported (use `SGLANG_ENABLE_WAR_BARRIER=1` and `SGLANG_FORCE_COARSE_WAR_BARRIER=1` for stream-level sync) |
| Two-batch overlap (`--enable-two-batch-overlap`) | Not yet supported |
| Decode breakable graph (`--cuda-graph-backend-decode breakable`) | Not yet supported |

## Decode Context Parallel (DCP) on Intel XPU [Experimental]

DCP shards the KV cache across the ranks of a TP group by token position. It grows
the servable context only when `tp_size` exceeds the model's KV heads, which TP would
otherwise replicate, and decode gets slower, so use it only when the context you need
does not fit.

```bash
python -m sglang.launch_server --model-path Qwen/Qwen3.5-4B --device xpu \
    --attention-backend intel_xpu --tp 2 --dcp-size 2 \
    --disable-radix-cache --mem-fraction-static 0.60
```

It needs the `intel_xpu` attention backend and ranks that share their DCP group's
KV heads: Qwen3.5 models, or models with at most `tp_size / dcp_size` KV heads.
Unsupported features are refused at startup. If startup fails with
`UR_RESULT_ERROR_OUT_OF_RESOURCES`, lower `--mem-fraction-static`.

With P/D disaggregation, DCP on XPU skips the DCP pack fast path: the pack
kernel runs only on CUDA, so KV is transferred per token instead.

## Memory Saver (release/resume memory occupation) on Intel XPU [Experimental]

SGLang can temporarily release most of the GPU memory it holds — model weights
and/or KV cache — and reclaim it later without restarting the process. This is
the same `release_memory_occupation` / `resume_memory_occupation` feature
available on CUDA, used for RL rollout/training hand-off and for freeing the
device between inference bursts.

This is backed by the [`torch_memory_saver`](https://github.com/fzyzcjy/torch_memory_saver)
package — the same package used on CUDA — which gained an Intel XPU backend
built natively on Level Zero (keeping virtual addresses fixed while
releasing/re-committing physical pages via `zeVirtualMemUnmap` /
`zeVirtualMemMap`).

**Install `torch_memory_saver`.** Unlike CUDA (prebuilt wheel), the XPU backend
is built from source against your local oneAPI + `torch+xpu` runtime (the `.so`
links `libsycl.so.<N>`, which must match the installed `intel-sycl-rt`).
`TMS_PLATFORM=xpu` forces the XPU backend, and `--no-build-isolation` lets the
build import your installed `torch` so it can match the `libsycl` major to it:

The published wheels are CUDA-only, so install from git and let it build. The ref
below is the `v0.0.10b2` release, pinned so the build is reproducible.

```bash
source /opt/intel/oneapi/setvars.sh
TMS_PLATFORM=xpu uv pip install --no-build-isolation \
    git+https://github.com/fzyzcjy/torch_memory_saver.git@a5c99f11b18ebb8e9fda71a68812e476ae49e417
```

> **Note**: this is the one step that needs the oneAPI toolkit (`icpx` and its headers), so it is
> the exception to [Runtime environment](#runtime-environment) above. When the host toolkit does
> not match the `torch+xpu` wheel runtime, `setvars.sh` puts a `libur_loader` ahead of the
> wheel's own and `--no-build-isolation` aborts at `import torch` with
> `undefined symbol: urKernelSetArgLocal`; use a toolkit that matches the wheels (the Docker
> image applies `setvars.sh` in its own layers) instead of dropping `LD_LIBRARY_PATH` here.

**Use it** by launching with `--enable-memory-saver` (the XPU backend is
selected automatically); optionally add `--enable-weights-cpu-backup` to keep
weights in host RAM across a release. The release/resume endpoints are admin
endpoints, so the server also needs `SGLANG_ADMIN_API_KEY` (or `--admin-api-key`)
and the calls must carry that key (exported as `SGLANG_ADMIN_API_KEY` below):

```bash
export SGLANG_ADMIN_API_KEY=<key>
python -m sglang.launch_server --model-path Qwen/Qwen3-0.6B \
    --trust-remote-code --device xpu --enable-memory-saver
```

```bash
# Release GPU memory while idle, then reclaim it (server must be idle).
curl -X POST http://127.0.0.1:30000/release_memory_occupation \
    -H "Authorization: Bearer ${SGLANG_ADMIN_API_KEY}"
curl -X POST http://127.0.0.1:30000/resume_memory_occupation \
    -H "Authorization: Bearer ${SGLANG_ADMIN_API_KEY}"
```

The Python engine API (`engine.release_memory_occupation(tags=...)` /
`engine.resume_memory_occupation(tags=...)`) and the `weights` / `kv_cache` tags
behave the same as on CUDA. Pauseable CUDA-graph capture is not used on XPU, so
the `cuda_graph` tag is a no-op there.

> **Verifying memory was freed:** neither `torch.xpu.memory_allocated()` nor
> `torch.xpu.mem_get_info()` drops when physical pages are released — the first is
> allocator accounting, and the second stays flat because torch keeps the freed block
> cached. Query actual device memory via sysman (`ZES_ENABLE_SYSMAN=1`) instead.

## Hierarchical Cache (HiCache) with Unified Memory on Intel XPU [Experimental]

HiCache with `--enable-unified-memory` runs on Intel XPU for hybrid models. It is
tested on XPU with sliding-window attention (SWA) models (Gemma 4), gated-delta-net
(GDN) state models (Qwen3.5), and MLA with KDA state models (Kimi Linear).

```bash
python -m sglang.launch_server --model-path <hybrid model> --device xpu \
    --enable-unified-memory --enable-hierarchical-cache --hicache-ratio 2 \
    --attention-backend triton
```

- Use `--attention-backend triton`: the unified-memory pool needs a page-major KV
  layout, which the `intel_xpu` backend does not provide.
- GDN and MLA models keep full-attention KV in per-layer host pools, and the
  unified-memory pool stores those device KV rows a page envelope apart. The XPU KV
  transfer kernels step over them with a row stride
  ([sgl-kernel-xpu#608](https://github.com/sgl-project/sgl-kernel-xpu/pull/608)),
  which needs `sglang-kernel-xpu` 0.7.0 or newer, the version pinned in
  `pyproject_xpu.toml`. With an older build, the server refuses to build the HiCache
  host pool for these models at startup.
- SWA models copy whole page envelopes between device and host, so they need no row
  stride and the startup check above does not apply to them.
- Tri-pool models (full attention, SWA and ShortConv state, such as Inkling) are
  also not tested on XPU.

## Prefill-Decode (P/D) Disaggregation on Intel XPU [Experimental]

SGLang supports prefill-decode disaggregation on Intel XPU with the [Mooncake](https://github.com/kvcache-ai/Mooncake) and [NIXL](https://github.com/ai-dynamo/nixl) KV-transfer backends. Both are covered by the XPU nightly P/D test.

**Tested configurations:**

| Model | Backend | Notes |
|:---:|:---:|:---:|
| [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | Mooncake (TENT, Level Zero IPC) | Used in the XPU nightly P/D test; homogeneous P/D (XPU prefill + XPU decode) |
| [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | NIXL (UCX with Level Zero) | Used in the XPU nightly P/D test; homogeneous P/D (XPU prefill + XPU decode) |
| [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | NIXL | Verified on Intel XPU with homogeneous P/D (XPU prefill + XPU decode) |
| [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | NIXL | Verified on Intel XPU with homogeneous P/D (XPU prefill + XPU decode) |

### Mooncake backend

Mooncake supports Intel XPU through its TENT engine. The PyPI `mooncake-transfer-engine` wheel does not include it, so either use the XPU Docker image, which builds Mooncake from a pinned upstream commit (see `docker/xpu.Dockerfile`), or build Mooncake from source with icpx and `-DUSE_XPU=ON -DUSE_TENT=ON`. The image builds Mooncake without its store (`-DWITH_STORE=OFF`), so the Mooncake store HiCache L3 backend (`--hicache-storage-backend mooncake`) is not available on XPU.

**Prerequisites:** Mooncake with XPU support (above) and the `sgl-router` binary, which the XPU Docker image installs at `/usr/local/bin/sgl-router` (outside the image, install it with `pip install sgl-router` or see [installing sgl-router](../advanced_features/dp_dpa_router_guide#quick-start-for-sgl-router)).

Set `MC_USE_TENT=1` on both the prefill and decode servers, and leave `MOONCAKE_PROTOCOL` at its default. On one node, the TENT engine then copies KV card to card through Level Zero IPC, so no RDMA NIC is needed.

Both servers must see both cards: give them the same `ZE_AFFINITY_MASK` and pick each server's card with `--base-gpu-id`. If a server cannot see the peer's card, TENT logs `... is on a device not visible here ... using another route` and does not copy card to card.

Inside a container, run with `--cap-add SYS_PTRACE`, or `--privileged` as in the Docker example above. TENT imports the peer's buffer through `pidfd_getfd()`, which Docker blocks by default; without it TENT logs `cannot map peer buffer ... Operation not permitted ... using another route`, and requests still succeed but KV no longer goes card to card.

**Start the prefill server (GPU 0):**

```bash
ZE_AFFINITY_MASK=0,1 MC_USE_TENT=1 python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-1.5B-Instruct --trust-remote-code --device xpu \
    --disaggregation-mode prefill --disaggregation-transfer-backend mooncake \
    --disaggregation-bootstrap-port 12335 --host 0.0.0.0 --port 30000
```

**Start the decode server (GPU 1):**

```bash
ZE_AFFINITY_MASK=0,1 MC_USE_TENT=1 python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-1.5B-Instruct --trust-remote-code --device xpu --base-gpu-id 1 \
    --disaggregation-mode decode --disaggregation-transfer-backend mooncake \
    --disaggregation-bootstrap-port 12335 --host 0.0.0.0 --port 30001
```

Start the router and send a request as shown for NIXL below, using `Qwen/Qwen2.5-1.5B-Instruct` as the model.

`SGLANG_MOONCAKE_CUSTOM_MEM_POOL` (`NVLINK`, `BAREX`, `INTRA_NODE_NVLINK`) selects Mooncake's CUDA allocators and is CUDA-only; do not set it on XPU.

### NIXL backend

**Prerequisites:** NIXL on a UCX built with the Level Zero transport (`--with-ze`), and the `sgl-router` binary (see the Mooncake prerequisites above). The PyPI `nixl` wheel bundles a UCX without it, so either use the XPU Docker image, which builds UCX, Abseil, and NIXL from pinned upstream commits (see `docker/xpu.Dockerfile`), or build them from source the same way.

Inside a container, run with `--cap-add SYS_PTRACE`, or `--privileged` as in the Docker example above: UCX's ze_ipc transport maps the peer's device memory through `pidfd_getfd()`, which Docker blocks by default, and the first transfer fails with `Operation not permitted`.

**Start the prefill server (GPU 0):**

```bash
ZE_AFFINITY_MASK=0 python -m sglang.launch_server \
    --model-path Qwen/Qwen3-0.6B --trust-remote-code --device xpu \
    --disaggregation-mode prefill --disaggregation-transfer-backend nixl \
    --disaggregation-bootstrap-port 12335 --host 0.0.0.0 --port 30000
```

**Start the decode server (GPU 1):**

```bash
ZE_AFFINITY_MASK=1 python -m sglang.launch_server \
    --model-path Qwen/Qwen3-0.6B --trust-remote-code --device xpu \
    --disaggregation-mode decode --disaggregation-transfer-backend nixl \
    --disaggregation-bootstrap-port 12335 --host 0.0.0.0 --port 30001
```

**Start the router:**

```bash
sgl-router \
    --model-id Qwen/Qwen3-0.6B \
    --no-tokenizer \
    --worker-urls http://127.0.0.1:30000 http://127.0.0.1:30001 \
    --host 0.0.0.0 --port 8000
```

**Send a request:**

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"model": "Qwen/Qwen3-0.6B", "prompt": "The capital of France is", "max_tokens": 32}'
```

> **Note:** If UCX's shared-memory transport fails to attach a peer's segment (it opens `/proc/<pid>/fd/<fd>`, which needs ptrace rights), set `UCX_POSIX_USE_PROC_LINK=n` to have it open the segment by its `/dev/shm` path instead.
