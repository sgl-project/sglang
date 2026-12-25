---
title: Ideogram 4
description: "Serve Ideogram 4 text-to-image models and Ideogram 4.6 dev for generation and multi-image editing with SGLang Diffusion."
metatags:
    description: "Serve Ideogram 4 text-to-image models and Ideogram 4.6 dev for generation and multi-image editing with SGLang Diffusion."
modalities: [image]
use_cases: [image-generation]
capabilities: [t2i, image-editing]
highlights: ["multi-image editing (4.6)", "typography", "8/12/20-step distilled", "NF4 / FP8 / NVFP4"]
---

<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#image">Image</a><a href="/cookbook/browse/by-modality?tag=t2i">T2I</a><a href="/cookbook/browse/by-modality?tag=i2i">I2I</a><a href="/cookbook/browse/by-modality?tag=image-editing">Image Editing</a><span>multi-image editing (4.6)</span><span>typography</span><span>8/12/20-step distilled</span><span>NF4 / FP8 / NVFP4</span></div>

import { Deployment } from '/src/snippets/_deployment.jsx';
import { config } from '/src/snippets/configs/Ideogram/ideogram4.jsx';

## 1. Quick start

Set up your GPU environment using the [SGLang Diffusion installation guide](/docs/sglang-diffusion/installation), then install SGLang with diffusion support from the upstream `main` branch.

```bash
uv pip install --prerelease=allow 'sglang[diffusion] @ git+https://github.com/sgl-project/sglang.git@main#subdirectory=python'
```

Set `HF_TOKEN` with access to the gated Ideogram repositories. Install `bitsandbytes>=0.46.1` and `accelerate>=1.1.0` for NF4 and the shared NF4 text encoder.

<Accordion title="Installation and prerequisites">

<a id="2-prerequisites" />

- NVIDIA CUDA GPU.
- SGLang installed with diffusion dependencies.
- `bitsandbytes>=0.46.1` and `accelerate>=1.1.0` for the NF4 checkpoint and the fal variants' shared NF4 text encoder.
- `HF_TOKEN` with access to the Ideogram 4 gated repositories.

</Accordion>

<Deployment config={config} />

<a id="1-model-introduction" />

## 2. Model capabilities

[Ideogram 4](https://huggingface.co/ideogram-ai/ideogram-4-nf4) is a text-to-image family focused on polished composition and typography-aware generation. SGLang supports the official NF4 and FP8 checkpoints, Comfy-Org's NVFP4 transformer, and fal's distilled Fast and Instant variants.

Choose NF4 when memory is the primary constraint, FP8/NVFP4 for supported accelerator deployments, Fast for a 20-step balance, and Instant for the 8-step latency target. The public repositories are gated, and the available releases are already quantized or distilled rather than a single full-precision baseline.

| Variant | Hugging Face model ID | Notes |
| --- | --- | --- |
| NF4 | `ideogram-ai/ideogram-4-nf4` | Official bitsandbytes NF4 checkpoint. Use this path first for low-memory deployment. |
| FP8 | `ideogram-ai/ideogram-4-fp8` | Official FP8 checkpoint. |
| NVFP4 | `Comfy-Org/Ideogram-4` | Comfy-Org NVFP4 transformer weights. SGLang loads non-transformer components from `ideogram-ai/ideogram-4-fp8`. |
| Fast | `fal/ideogram-v4-fast` | 20-step, CFG-distilled, FP4-targeted floating checkpoint. Defaults to `V4_FAST_20`. |
| Instant | `fal/ideogram-v4-instant` | 8-step, CFG- and timestep-distilled BF16 checkpoint. Defaults to `V4_INSTANT_8`. |

The fal repositories contain only the transformer component. When either model ID is passed directly to `--model-path`, SGLang loads the text encoder, tokenizer, VAE, and scheduler from the `ideogram-ai/ideogram-4-nf4-diffusers` revision referenced by fal's model cards, then runs the distilled transformer without the unconditional branch.

### Single H200 latency

At 1024×1024 and batch size 1, the official FP8 checkpoint completed the default 20-step request in 5.89 seconds. NF4 took 6.53 seconds and saved 48.7 GiB of peak reserved GPU memory.

| Checkpoint | Turbo · 12 steps | Default · 20 steps | Quality · 48 steps | Peak reserved GPU memory |
| --- | ---: | ---: | ---: | ---: |
| FP8 | 3.55 s | 5.89 s | 13.98 s | 69.6 GiB |
| NF4 | 3.96 s | 6.53 s | 15.54 s | 20.9 GiB |

Each latency is the median of three sequential requests after one warmup per preset. The local HTTP client alternated two structured captions with seed 42 and decoded the returned PNG from Base64. The server used eager execution with the DiTs resident, automatic placement for the remaining components, and the default FP8 dequantization cache. About 81 GiB was free before each server started. Memory is the image worker's PyTorch peak reserved memory across the three presets.

For FP8 on a memory-constrained H200, setting `SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE=0` reduced the peak to 26.4 GiB and increased the default 20-step median to 7.58 seconds. The seeded bookstore output matched the cached FP8 output pixel for pixel.

### Single RTX 5090 latency

On a 32 GB RTX 5090, the 1024×1024 default 20-step preset gave the following warm HTTP medians under the same timing protocol. Both recipes used PyTorch SDPA.

| Checkpoint | Latency | Peak reserved GPU memory | Component placement |
| --- | ---: | ---: | --- |
| NF4 | 17.55 s | 22.9 GiB | All components resident |
| FP8 | 18.63 s | 30.0 GiB | DiTs resident, text encoder and VAE offloaded, FP8 dequantization cache disabled |

FP8 with all components resident ran out of memory on a subsequent request. Select **RTX 5090** in the deployment picker to use the measured placement.

### Ideogram 4.6 dev

Use any of the following checkpoints for generation or editing. Each includes a conditional DiT, Qwen3-VL encoder, tokenizer, VAE and the 12-step sampler. The precision in the table applies to the DiT and encoder. The VAE and optional Magic Prompt adapter are shared across variants.

| Model ID | Weight format |
| --- | --- |
| `ideogram-ai/Ideogram-4.6-dev` | BF16 |
| `ideogram-ai/Ideogram-4.6-dev-fp8` | Row-scaled, weight-only FP8 |
| `ideogram-ai/Ideogram-4.6-dev-nf4` | bitsandbytes NF4 with mixed-precision layers |

For a single H200, start the image server with the model ID you want to serve.

```bash
export MODEL_ID=ideogram-ai/Ideogram-4.6-dev
sglang serve --model-path "$MODEL_ID" --num-gpus 1 --dit-cpu-offload false --port 30010
```

Use the command picker's generation request, or use an ordered set of source images with the edit endpoint. Omitting `size` preserves the first image's dimensions. Pass `-F 'size=1024x1024'` to set an explicit canvas.

```bash
curl --fail-with-body -sS http://127.0.0.1:30010/v1/images/edits \
  -F "model=$MODEL_ID" -F 'prompt=Use the colors in the second image to repaint the cup in the first.' \
  -F 'image=@cup.png' -F 'image=@palette.png' -F 'output_format=png' \
  -F 'response_format=b64_json' | jq -r '.data[0].b64_json' | base64 -d > edited.png
```

#### Single RTX 5090 recipes and latency

All three Ideogram 4.6 dev checkpoints fit on a single 32 GB RTX 5090 for both text-to-image generation and ordered multi-image editing. Select **RTX 5090** and a **4.6 dev** checkpoint in the deployment picker above, or launch one of the verified lossless commands below:

- **BF16** (fastest lossless recipe; keeps the 18.56 GB DiT and VAE on GPU while streaming the Qwen3-VL text encoder layerwise from ~14.1 GB of host RAM, including 12.9 GB pinned):

```bash
HF_TOKEN=$HF_TOKEN sglang serve \
  --model-path ideogram-ai/Ideogram-4.6-dev \
  --num-gpus 1 \
  --performance-mode auto \
  --component-residency dit=resident text_encoder=layerwise-offload vae=resident \
  --port 30010
```

- **NF4** (lowest VRAM, all components GPU-resident, zero host offloading; requires `bitsandbytes>=0.46.1` and `accelerate>=1.1.0`):

```bash
HF_TOKEN=$HF_TOKEN sglang serve \
  --model-path ideogram-ai/Ideogram-4.6-dev-nf4 \
  --num-gpus 1 \
  --performance-mode auto \
  --component-residency all=resident \
  --port 30010
```

- **FP8** (all components GPU-resident with the FP8 dequantization cache disabled so the text encoder does not promote its weights into BF16 and exhaust headroom):

```bash
HF_TOKEN=$HF_TOKEN SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE=0 sglang serve \
  --model-path ideogram-ai/Ideogram-4.6-dev-fp8 \
  --num-gpus 1 \
  --performance-mode auto \
  --component-residency all=resident \
  --port 30010
```

At 1024×1024, batch size 1, and the default 12-step `V4_6_TURBO_12` preset on a single 32 GB RTX 5090, warm HTTP medians were:

| Checkpoint | 1024×1024 T2I | 1024×1024 2-image edit | Peak reserved GPU memory | Peak allocated GPU memory | Component placement and settings |
| --- | ---: | ---: | ---: | ---: | --- |
| BF16 | 5.26 s | 7.21 s | 23.07 GiB | 20.03 GiB | `dit=resident text_encoder=layerwise-offload vae=resident` |
| NF4 | 5.42 s | 7.46 s | 15.32 GiB | 12.93 GiB | `all=resident` |
| FP8 | 5.68 s | 7.64 s | 20.69 GiB | 19.00 GiB | `all=resident`, `SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE=0` |
| FP8 (approximate W8A8) | 3.12 s | 4.59 s | 21.50 GiB | 19.00 GiB | `all=resident`, `SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE=0`, `SGLANG_DIFFUSION_ENABLE_W8A8_FP8_GEMM=1` |

Each latency is the median of three sequential HTTP requests after one warmup per mode, using distinct prompts on every request (no conditioning-cache hits), seed 42, and Base64 PNG decoding. The 2-image edit benchmark passed a 1024×1024 primary image and a 512×512 color-palette reference with default snapback enabled. All runs used eager execution and the default SM120 `torch_sdpa` attention backend (PyTorch 2.14.1+cu130, Transformers 5.19.0, bitsandbytes 0.50.2).

- **Attention and graph modes**: explicit `fa` and `flashinfer_fa2` matched `torch_sdpa` in steady-state BF16 latency (5.24 s T2I / 7.19 s edit) while adding 4–20 s of cold JIT startup; Breakable CUDA Graph was slower on 1024×1024 T2I (6.32 s) and used more reserved VRAM (24.29 GiB).
- **Placement tradeoffs**: BF16 with `dit=component-offload text_encoder=component-offload` ran slower on T2I (7.10 s) and hit CUDA OOM during 2-image edits (30.14 GiB reserved). With `dit=resident text_encoder=layerwise-offload vae=resident`, BF16 also cleared 1536×1024 (8.26 s) and 1024×1536 (8.46 s) across 10 consecutive requests at 25.70 GiB peak reserved. Omitting `--component-residency` under `--performance-mode auto` runs all three checkpoints end to end (NF4: 5.39 s T2I / 7.42 s edit at 15.32 GiB; FP8 with `SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE=0`: 6.07 s T2I / 8.05 s edit at 13.84 GiB reserved, a lower-VRAM option; BF16: 6.06 s T2I / 7.94 s edit at 22.75 GiB).
- **FP8 cache and approximate W8A8**: disabling `SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE` matched cached FP8 pixel for pixel while cutting peak reserved VRAM from 30.02 GiB to 20.69 GiB. Adding `SGLANG_DIFFUSION_ENABLE_W8A8_FP8_GEMM=1` is an opt-in approximate path that quantizes activations to FP8 (T2I SSIM 0.9395, RGB MAE 9.35/255 against weight-only FP8 at seed 42) to cut latency to 3.12 s T2I / 4.59 s edit.

#### Two-GPU RTX 5090 and 2048×2048 scaling

With two 32 GB RTX 5090 GPUs, `TP=2` keeps all BF16 and FP8 components GPU-resident with zero host offloading. Select **RTX 5090**, **4.6 dev BF16** or **4.6 dev FP8**, and **2 GPUs / node** in the deployment picker above, or launch BF16 directly with:

```bash
HF_TOKEN=$HF_TOKEN sglang serve \
  --model-path ideogram-ai/Ideogram-4.6-dev \
  --num-gpus 2 \
  --tp-size 2 \
  --performance-mode auto \
  --component-residency all=resident \
  --port 30010
```

For FP8 `TP=2`, replace the model ID with `ideogram-ai/Ideogram-4.6-dev-fp8` and prepend `SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE=0`. Measured warm HTTP latencies on two PCIe-connected RTX 5090 GPUs under the same 12-step `V4_6_TURBO_12` protocol (median of three timed 1024×1024 requests and mean of two timed 2048×2048 requests after one warmup each) were:

| 2× RTX 5090 layout | 1024×1024 T2I | 1024×1024 2-image edit | 2048×2048 T2I | Peak reserved per GPU (1024 / 2048) | Placement and parallelism |
| --- | ---: | ---: | ---: | ---: | --- |
| BF16 TP=2 | 3.74 s | 5.19 s | 19.57 s | 21.54 / 28.05 GiB | `--tp-size 2`, `all=resident` |
| FP8 TP=2 | 4.00 s | 5.48 s | 18.61 s | 13.55 / 27.07 GiB | `--tp-size 2`, `all=resident`, `SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE=0` |
| BF16 Ulysses SP=2 (PCIe) | 9.38 s | 13.94 s | 77.58 s | 23.36 / 29.22 GiB | `--ulysses-degree 2`, `dit=resident text_encoder=layerwise-offload vae=resident` |

- **2048×2048 single-GPU headroom**: all three single-RTX 5090 recipes above also clear 2048×2048 generation (BF16: 28.76 s at 29.70 GiB peak reserved across 2048×2048 requests, FP8: 28.15 s at 29.84 GiB, NF4: 28.57 s at 28.84 GiB). Moving to 2× RTX 5090 `TP=2` cuts 2048×2048 latency to 19.57 s (BF16) and 18.61 s (FP8) while dropping BF16 host offloading.
- **PCIe topology tradeoff**: on non-NVLink PCIe RTX 5090 pairs, `--tp-size 2` speeds up both 1024×1024 (~1.4×) and 2048×2048 (~1.5×) generation. `--ulysses-degree 2` keeps the 18.56 GB DiT replicated on each GPU, retains text-encoder offloading, and pays heavy PCIe all-to-all overhead, making it slower than a single card.

#### Optional Magic Prompt

The image server accepts plain text and prewritten structured captions. To have it rewrite natural-language requests, serve Qwen3-VL-8B-Instruct with the trained Magic Prompt adapter on an OpenAI-compatible endpoint. The adapter covers the vision tower as well as the language model. The generator repositories contain the adapter and LM head. The standalone prompt-enhancer repository packages the captioning stage for modular workflows. See the [official server setup](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md#faster-magic-prompt-on-a-separate-server).

You can also serve both models with SGLang. Download the BF16 generator once, then export the language and vision LoRA weights into a BF16 Qwen3-VL checkpoint. Allow about 17 GB of disk space for the export. This step requires `peft` and `accelerate`.

```bash
BF16_DIR=$(hf download ideogram-ai/Ideogram-4.6-dev --include 'text_encoder/*' 'magic_prompt_lora/*')
python -m sglang.multimodal_gen.tools.prepare_ideogram46_prompt_enhancer \
  --model-dir "$BF16_DIR" --output-dir ./ideogram46-magic-prompt
sglang serve --model-path ./ideogram46-magic-prompt \
  --served-model-name magic-prompt-llm --context-length 8192 \
  --mem-fraction-static 0.23 --host 127.0.0.1 --port 8000
```

The memory fraction above was tested with both servers on one H200. On a 32 GB RTX 5090, run the BF16 Magic Prompt server (~17 GB weights) on a separate GPU or host instead of co-locating it with the image server. The exported enhancer can caption for any of the three image checkpoints.

On a two-GPU RTX 5090 machine, omit `--mem-fraction-static 0.23` so the dedicated Magic Prompt GPU uses its default static memory fraction (`CUDA_VISIBLE_DEVICES=1` for `./ideogram46-magic-prompt` on port 8000, and `CUDA_VISIBLE_DEVICES=0` for the BF16 image server with `--prompt-enhancer-config enhancer.json`). Under that split, warm 1024×1024 end-to-end medians with `enhance_prompt=true` were 20.15 s for text-to-image (two captioning turns plus generation) and 11.05 s for two-image editing (one vision-language turn plus editing), with valid structured JSON returned in `revised_prompt`, 23.52 GiB peak reserved on the image GPU, and 24.53 GiB peak device memory on the Magic Prompt GPU.

Save the following as `enhancer.json`, adapt the endpoint address, and add `--prompt-enhancer-config enhancer.json` to the image server command.

```json
{
  "protocol": "ideogram46-magic-prompt",
  "protocol_source": "ideogram-ai/Ideogram-4.6-dev",
  "base_url": "http://127.0.0.1:8000/v1",
  "model": "magic-prompt-llm",
  "timeout": 240
}
```

Set `"enhance_prompt": true` in a generation request or add `-F 'enhance_prompt=true'` to an edit. Generation expands a brief into a structured caption in two calls. Editing sends the instruction and reference images together in one call. The image response includes the caption in `revised_prompt`.

## 3. Serve the model

NF4:

```bash Command
HF_TOKEN=$HF_TOKEN sglang serve \
  --model-path ideogram-ai/ideogram-4-nf4 \
  --num-gpus 1 \
  --performance-mode auto \
  --port 30010
```

FP8:

```bash Command
HF_TOKEN=$HF_TOKEN sglang serve \
  --model-path ideogram-ai/ideogram-4-fp8 \
  --num-gpus 1 \
  --performance-mode auto \
  --port 30010
```

Comfy-Org NVFP4:

```bash Command
HF_TOKEN=$HF_TOKEN sglang serve \
  --model-path Comfy-Org/Ideogram-4 \
  --num-gpus 1 \
  --performance-mode auto \
  --port 30010
```

Use B200 or another Blackwell GPU for NVFP4.

fal Fast:

```bash Command
HF_TOKEN=$HF_TOKEN sglang serve \
  --model-path fal/ideogram-v4-fast \
  --num-gpus 1 \
  --performance-mode auto \
  --port 30010
```

fal Instant:

```bash Command
HF_TOKEN=$HF_TOKEN sglang serve \
  --model-path fal/ideogram-v4-instant \
  --num-gpus 1 \
  --performance-mode auto \
  --port 30010
```

### Tensor and sequence parallelism

Both fal variants support native DiT tensor parallelism and Ulysses sequence parallelism. The following two-GPU layouts were validated at 1024×1024 on B200 GPUs for both `fal/ideogram-v4-fast` and `fal/ideogram-v4-instant`.

TP2 shards the distilled DiT weights. The shared bitsandbytes NF4 text encoder is replicated because 4-bit row-parallel quantization states cannot be safely sharded:

```bash Command
HF_TOKEN=$HF_TOKEN sglang serve \
  --model-path fal/ideogram-v4-instant \
  --num-gpus 2 \
  --tp-size 2 \
  --port 30010
```

Ulysses/SP2 shards the image-token sequence while keeping the DiT weights replicated:

```bash Command
HF_TOKEN=$HF_TOKEN sglang serve \
  --model-path fal/ideogram-v4-instant \
  --num-gpus 2 \
  --ulysses-degree 2 \
  --port 30010
```

Replace the model ID with `fal/ideogram-v4-fast` to use the same layouts for Fast. TP2 and Ulysses/SP2 are the validated configurations; Ring SP is not yet validated for this pipeline. Ideogram 4 has 18 attention heads, so any other TP degree must divide 18.

### Layerwise offload

If the distilled DiT does not fit in GPU memory, enable transformer layerwise offload. This keeps the shared NF4 text encoder on the GPU while streaming the DiT blocks from pinned CPU memory. It reduces peak VRAM at the cost of additional latency:

```bash Command
HF_TOKEN=$HF_TOKEN sglang serve \
  --model-path fal/ideogram-v4-instant \
  --num-gpus 1 \
  --dit-layerwise-offload \
  --layerwise-offload-components transformer \
  --port 30010
```

The same option applies to Fast. Layerwise offload was validated with a real Instant generation; TP2 and Ulysses/SP2 were validated separately without offload.

The released Fast weights are stored in a floating-point pre-pack form and can be loaded directly, but fal trained them with QAD for an NVFP4 execution path. SGLang does not currently quantize dense NVIDIA DiTs to NVFP4 at load time, so direct Fast inference bypasses the intended quantization path and may be visibly degraded. Treat direct floating-point Fast inference as compatibility/testing support, not the production-quality path. The released Instant checkpoint is BF16 and is the recommended local checkpoint today.

## 4. Generate an image

```python Example
import base64
import json

from openai import OpenAI

client = OpenAI(api_key="EMPTY", base_url="http://localhost:30010/v1")

response = client.images.generate(
    model="ideogram-ai/ideogram-4-nf4",
    prompt=json.dumps({
        "high_level_description": "A quiet bookstore at dusk with a hand-lettered OPEN sign.",
        "compositional_deconstruction": {
            "background": "A blue storefront lit by warm light from the window.",
            "elements": [
                {
                    "type": "text",
                    "bbox": [350, 400, 650, 600],
                    "text": "OPEN",
                    "desc": "Cream lettering centered on the glass door.",
                    "color_palette": ["#FFF0CB"],
                }
            ],
        },
    }),
    size="1024x1024",
    n=1,
    response_format="b64_json",
    extra_body={"preset": "V4_QUALITY_48", "seed": 0, "output_format": "png"},
)

image_bytes = base64.b64decode(response.data[0].b64_json)
with open("ideogram4.png", "wb") as f:
    f.write(image_bytes)
```

fal's hosted endpoint expands natural-language prompts, but these local checkpoints expect Ideogram 4's structured JSON caption format. Pass a complete caption as the API `prompt`, for example:

```python Example
import json

prompt = json.dumps(
    {
        "high_level_description": (
            "A bold typographic poster centered on the exact words INSTANT BY FAL, "
            "printed in black and electric orange on warm white paper."
        ),
        "compositional_deconstruction": {
            "background": "Warm white textured paper with generous negative space.",
            "elements": [
                {
                    "type": "text",
                    "bbox": [100, 350, 900, 650],
                    "text": "INSTANT BY FAL",
                    "desc": "Large uppercase geometric sans-serif lettering, precisely centered.",
                    "color_palette": ["#161616", "#F46821"],
                }
            ],
        },
    },
    ensure_ascii=False,
    separators=(",", ":"),
)

response = client.images.generate(
    model="fal/ideogram-v4-instant",
    prompt=prompt,
    size="1024x1024",
    n=1,
    response_format="b64_json",
    extra_body={"seed": 42},
)
```

Base Ideogram 4 presets are `V4_DEFAULT_20`, `V4_QUALITY_48`, and `V4_TURBO_12`. The fal variants automatically select `V4_FAST_20` and `V4_INSTANT_8`, respectively. A preset controls both `num_inference_steps` and guidance, so do not set those fields directly.

You can also produce captions with a separate SRT LLM using
[prompt enhancement](/docs/sglang-diffusion/models_with_pe). Configure an
Ideogram-specific JSON caption template and schema; the generic prose template
is not appropriate for these checkpoints. This does not reproduce fal's
checkpoint-specific prompt expander or establish equivalent image quality.

## 5. Run in ComfyUI

import { ComfyUISupport } from '/src/snippets/diffusion/comfyui-support.jsx';

<ComfyUISupport model="image" />
