---
title: "Apple Silicon with Metal"
metatags:
    description: "Run SGLang on Apple Silicon using the Metal backend."
---

This document describes how to run the SGLang serving runtime on Apple Silicon
using [MLX](https://opensource.apple.com/projects/mlx/). SGLang Diffusion uses
PyTorch MPS instead; see its [installation guide](/docs/sglang-diffusion/installation#platform-specific-apple-mps).
If you encounter issues or have questions, please [open an issue](https://github.com/sgl-project/sglang/issues).

## Prerequisites

The MLX runtime requires Apple Silicon with macOS 14 or newer, stable PyTorch
2.13.x, and stable MLX 0.32.0 or newer. The `srt_mps` extra installs PyTorch
2.13.0 and MLX 0.32.0 or newer; startup accepts stable PyTorch 2.13 patch
releases and newer stable MLX releases.

With `SGLANG_USE_MLX=1`, SGLang validates both framework versions and Metal
availability during argument initialization and stops before resolving or
downloading a model when the runtime is incompatible.

Building the optional native Metal kernels in `sgl-kernel` requires the Metal
shader compiler from the full Xcode application. The standalone Xcode Command
Line Tools are not sufficient. After installing Xcode, select it with:

```bash
sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
```

Verify the compiler with `xcrun -sdk macosx metal --version`.

## Install SGLang

You can install SGLang using one of the methods below.

### Install from Source

```bash
# Use the default branch
git clone https://github.com/sgl-project/sglang.git
cd sglang

# Create and activate a virtual environment
uv venv -p 3.12 sglang-metal
source sglang-metal/bin/activate

# (Optional) Compile sgl-kernel
uv pip install --upgrade pip
uv run python/sglang/kernels/aot/setup_metal.py install

# Install sglang python package along with diffusion support
rm -f python/pyproject.toml && mv python/pyproject_other.toml python/pyproject.toml
uv pip install -e "python[all_mps]"
```

## Launch of the Serving Engine

Launch the server with:

```bash
SGLANG_USE_MLX=1 python -m sglang.launch_server \
  --model <MODEL_ID_OR_PATH> \
  --disable-decode-cuda-graph --disable-prefill-cuda-graph \
  --host 0.0.0.0
```

**Key Parameters Explained:**

1. `SGLANG_USE_MLX=1` - Enables the use of MLX as the SGLang runtime backend (if disabled, SGLang will fall back to `torch.mps`, which has less support)
2. `--disable-decode-cuda-graph --disable-prefill-cuda-graph` - Disables usage of CUDA graph, which is not relevant for Apple Metal.
3. `--disable-overlap-schedule` - Disables overlap scheduling (enabled/not present by default) achieved using MLX's `async_eval()`
4. `SGLANG_MLX_USE_CUSTOM_ROPE=1` - Enables the optional custom Metal RoPE kernel. It is disabled by default, so the MLX backend uses the standard RoPE path unless you opt in for A/B testing.
5. `SGLANG_MLX_FUSE_SWIGLU=1` - Enables the use of fused Swish-Gated Linear Unit kernel (disabled by default)
6. `SGLANG_MLX_CLEAR_CACHE_STEPS=256` - Sets the number of decode steps before clearing the MLX cache (256 by default)

## Quantization

The MLX backend supports two quantization paths on Apple Silicon:

1. **Pre-quantized HF repos.** Any `mlx-community/<model>-4bit` (or `-8bit`) repo loads directly through `mlx_lm.load(...)` — no extra flag needed.
   ```bash
   SGLANG_USE_MLX=1 python -m sglang.launch_server \
     --model-path mlx-community/Qwen3-0.6B-4bit \
     --disable-decode-cuda-graph --disable-prefill-cuda-graph
   ```
2. **On-the-fly quantization.** For any fp16 model, pass `--quantization mlx_q4` or `--quantization mlx_q8` to have sglang quantize the weights at load time via `mlx_lm.utils.quantize_model` (group size 64, the mlx-community default). The quantized weights stay in process memory; the on-disk model is untouched.
   ```bash
   SGLANG_USE_MLX=1 python -m sglang.launch_server \
     --model-path Qwen/Qwen3-0.6B \
     --quantization mlx_q4 \
     --disable-decode-cuda-graph --disable-prefill-cuda-graph
   ```
   Expected log line:
   ```
   Quantizing MLX model on-the-fly: bits=4 group_size=64 (preset=mlx_q4)
   Quantization complete in 0.13s — active mem: 1.11 GB -> 0.31 GB (71.9% reduction)
   ```
   The MLX backend silently ignores `--quantization mlx_q4` when the model is already quantized in its HF config (path 1), so the same flag is safe to pass either way.

## Unlimited-OCR v2

[Unlimited-OCR-2](/cookbook/autoregressive/Baidu/Unlimited-OCR-2) runs on the standard PyTorch MPS runtime, without `SGLANG_USE_MLX`. The BF16 checkpoint is supported; quantized checkpoints are rejected on this path. DASH routing and sparse attention, the per-step page metadata, Page2D RoPE and the MoE experts run Metal kernels compiled with `torch.mps.compile_shader`; the remaining layers run PyTorch MPS operators.

```bash
sglang serve \
  --model-path baidu/Unlimited-OCR-2 \
  --device mps \
  --chat-template unlimited-ocr \
  --uocr-doc-split \
  --enable-streaming-session \
  --uocr-max-page-tokens 8000
```

- With `--uocr-doc-split` and `--uocr-max-page-tokens`, SGLang sizes the KV pool in document windows. One window is `--uocr-doc-page-window` * `--uocr-max-page-tokens` plus prompt and lookahead slack and one `--chunked-prefill-size` chunk: 15,168 tokens for one page and 8000 tokens on a 16 GB Mac. The pool holds two windows on a 16 GB Mac (a Metal working-set limit of 10 GiB or more), one more for each 2 GiB above 12,124 MiB (the measured 16 GB M5) up to eight, and one window below 10 GiB. Only that M5 has been measured. Pass `--max-total-tokens` to size the pool yourself.
- Without `--uocr-doc-split` and `--uocr-max-page-tokens` the pool is not capped and takes most of the free memory, which on a 16 GB Mac can leave the vision encoder short and make the system swap. Pass `--max-total-tokens` there, for example `--max-total-tokens 32768` as in the cookbook recipe.
- Requests that send `DeepseekOCRNoRepeatNGramLogitProcessor` as `custom_logit_processor` need `--enable-custom-logit-processor`.
- `--warmups unlimited_ocr_v2` sends one drawn page through the model before the server starts listening. On an M5 the warmup takes 3.6 s with a warm Metal cache and 12.7 s with an empty one, and cuts the first request's TTFT from 2.4 s to 1.6 s (warm) and from 7.5 s to 1.7 s (empty), so it helps a server that is idle for a while before its first request.
- Overlap scheduling and CUDA graphs are not available on MPS.

On an M5 MacBook Pro with 16 GB of memory, one document decodes at about 70 tokens/s.

## Benchmarking with Requests

`sglang.benchmark.model_batch` calls the synchronous prefill/decode methods directly without going through the scheduler and the overlap code path.

`sglang.benchmark.server_traffic` goes through a running server, so the scheduler and overlap path run; toggle overlap with the server flag `--disable-overlap-schedule`.

### Throughput Testing

Basic synchronous one batch throughput:
```bash
SGLANG_USE_MLX=1 python -m sglang.benchmark.model_batch \
  --model-path <MODEL_ID_OR_PATH> \
  --disable-decode-cuda-graph --disable-prefill-cuda-graph \
  --tp-size 1 \
  --batch-size 1 \
  --input-len 60 \
  --output-len 10
```

Synchronous offline throughput:
```bash
SGLANG_USE_MLX=1 python -m sglang.launch_server \
  --model-path <MODEL_ID_OR_PATH> \
  --disable-decode-cuda-graph --disable-prefill-cuda-graph \
  --disable-overlap-schedule

# in another terminal, once the server is up
python -m sglang.benchmark.server_traffic --backend sglang --num-prompts 1 --request-rate inf
```

Asynchronous offline throughput:
```bash
SGLANG_USE_MLX=1 python -m sglang.launch_server \
  --model-path <MODEL_ID_OR_PATH> \
  --disable-decode-cuda-graph --disable-prefill-cuda-graph

# in another terminal, once the server is up
python -m sglang.benchmark.server_traffic --backend sglang --num-prompts 1 --request-rate inf
```
