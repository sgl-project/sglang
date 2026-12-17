---
title: Z-Image-Turbo
description: "Deploy Z-Image-Turbo with SGLang - community contribution guide for Z-Image's fast image generation model."
metatags:
    description: "Deploy Z-Image-Turbo with SGLang - community contribution guide for Z-Image's fast image generation model."
modalities: [image]
use_cases: [image-generation]
capabilities: [t2i]
highlights: ["6B S3-DiT", "8-step", "bilingual text"]
---

<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#image">Image</a><a href="/cookbook/browse/by-modality?tag=t2i">T2I</a><span>6B S3-DiT</span><span>8-step</span><span>bilingual text</span></div>

import { Deployment } from '/src/snippets/_deployment.jsx';
import { config } from '/src/snippets/configs/TongyiMAI/z-image-turbo.jsx';

## 1. Quick start

Follow the [SGLang Diffusion installation guide](/docs/sglang-diffusion/installation) for your GPU platform.

<a id="2-sglang-diffusion-installation" />

<Deployment config={config} />

<a id="1-model-introduction" />

## 2. Model capabilities

[Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) is a distilled 6B single-stream DiT for fast text-to-image generation. It reaches its intended operating point in 8 function evaluations and is particularly strong at photorealistic scenes, prompt adherence, and English/Chinese text rendering.

Choose it when latency and a relatively small deployment footprint matter more than the editability or maximum capacity of larger image models. It is a generation-only checkpoint; use Qwen-Image-Edit or FLUX.2 when the request includes source images or identity-preserving edits.

For the base model, use `Tongyi-MAI/Z-Image`. The eight-step recipe below
is specific to Turbo.

## 3. Model Deployment

This section provides deployment configurations optimized for different hardware platforms and use cases.

### 3.1 Basic Configuration

Z-Image-Turbo is optimized for high-quality image generation with only 8 inference steps. The recommended launch configurations vary by hardware.

Use the [command builder](#1-quick-start) above.

### 3.2 Configuration Tips

See [Performance Optimization](/docs/sglang-diffusion/performance-optimization) for acceleration features and their runtime requirements.

- `--vae-path`: Path to a custom VAE model or HuggingFace model ID. If not specified, the VAE will be loaded from the main model path.
- `--num-gpus`: Number of GPUs to use
- `--tp-size`: Tensor parallelism size. Depending on the pipeline it shards the DiT, the encoders, or both.
- `--sp-degree`: Sequence parallelism size (typically should match the number of GPUs)
- `--ulysses-degree`: The degree of DeepSpeed-Ulysses-style SP in USP
- `--ring-degree`: The degree of ring attention-style SP in USP

**AMD ROCm Notes**: Requires SGLang >= v0.5.8.

## 4. API Usage

For complete API documentation, please refer to the [official API usage guide](/docs/sglang-diffusion/api/openai_api).

### 4.1 Generate an Image

Choose a width and height divisible by 16 for the native Z-Image pipeline.
Other positive dimensions are rounded down to the nearest multiple of 16,
with a minimum of 16 pixels per side: `size="1000x1000"` produces `992x992`.
Startup warmup resolutions use the same alignment. This applies to Z-Image
and Z-Image-Turbo; the diffusers backend keeps its own size handling.

```python Example
import base64
from openai import OpenAI

client = OpenAI(api_key="EMPTY", base_url="http://localhost:30000/v1")

response = client.images.generate(
    model="Tongyi-MAI/Z-Image-Turbo",
    prompt="A logo With Bold Large text: SGL Diffusion",
    n=1,
    response_format="b64_json",
)

# Save the generated image
image_bytes = base64.b64decode(response.data[0].b64_json)
with open("output.png", "wb") as f:
    f.write(image_bytes)
```

### 4.2 Advanced Usage

Z-Image uses `positive + guidance_scale * (positive - negative)` guidance, unlike
the standard CFG convention. Any positive `guidance_scale` enables CFG; omitted
negative prompts use an empty string. Z-Image-Turbo defaults to `guidance_scale=0`
and does not run the negative branch. Enabling CFG adds a second DiT branch, so
expect additional inference cost; it is not automatically recommended for Turbo.

#### 4.2.1 Cache-DiT Acceleration

SGLang integrates [Cache-DiT](https://github.com/vipshop/cache-dit), a caching acceleration engine for Diffusion Transformers (DiT), to achieve up to 7.4x inference speedup with minimal quality loss. You can set `SGLANG_CACHE_DIT_ENABLED=True` to enable it. For more details, please refer to the SGLang Cache-DiT [documentation](/docs/sglang-diffusion/cache_dit).

**Basic Usage**

```bash Command
SGLANG_CACHE_DIT_ENABLED=true sglang serve --model-path Tongyi-MAI/Z-Image-Turbo
```

**Advanced Usage**

- DBCache Parameters: DBCache controls block-level caching behavior:

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <colgroup>
    <col style={{width: "25.0%"}} />
    <col style={{width: "25.0%"}} />
    <col style={{width: "25.0%"}} />
    <col style={{width: "25.0%"}} />
  </colgroup>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, whiteSpace: "nowrap", backgroundColor: "rgba(255,255,255,0.02)"}}>Parameter</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, whiteSpace: "nowrap", backgroundColor: "rgba(255,255,255,0.05)"}}>Env Variable</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, whiteSpace: "nowrap", backgroundColor: "rgba(255,255,255,0.02)"}}>Default</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, whiteSpace: "nowrap", backgroundColor: "rgba(255,255,255,0.05)"}}>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>Fn</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>`SGLANG_CACHE_DIT_FN`</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>1</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>Number of first blocks to always compute</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>Bn</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>`SGLANG_CACHE_DIT_BN`</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>0</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>Number of last blocks to always compute</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>W</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>`SGLANG_CACHE_DIT_WARMUP`</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>4</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>Warmup steps before caching starts</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>R</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>`SGLANG_CACHE_DIT_RDT`</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>0.24</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>Residual difference threshold</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>MC</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>`SGLANG_CACHE_DIT_MC`</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>3</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>Maximum continuous cached steps</td>
    </tr>
  </tbody>
</table>
- TaylorSeer Configuration: TaylorSeer improves caching accuracy using Taylor expansion:

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <colgroup>
    <col style={{width: "25.0%"}} />
    <col style={{width: "25.0%"}} />
    <col style={{width: "25.0%"}} />
    <col style={{width: "25.0%"}} />
  </colgroup>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, whiteSpace: "nowrap", backgroundColor: "rgba(255,255,255,0.02)"}}>Parameter</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, whiteSpace: "nowrap", backgroundColor: "rgba(255,255,255,0.05)"}}>Env Variable</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, whiteSpace: "nowrap", backgroundColor: "rgba(255,255,255,0.02)"}}>Default</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, whiteSpace: "nowrap", backgroundColor: "rgba(255,255,255,0.05)"}}>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>Enable</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>`SGLANG_CACHE_DIT_TAYLORSEER`</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>false</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>Enable TaylorSeer calibrator</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>Order</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>`SGLANG_CACHE_DIT_TS_ORDER`</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>1</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>Taylor expansion order (1 or 2)</td>
    </tr>
  </tbody>
</table>

  Combined Configuration Example:

```bash Command
SGLANG_CACHE_DIT_ENABLED=true \
SGLANG_CACHE_DIT_FN=2 \
SGLANG_CACHE_DIT_BN=1 \
SGLANG_CACHE_DIT_WARMUP=4 \
SGLANG_CACHE_DIT_RDT=0.4 \
SGLANG_CACHE_DIT_MC=4 \
SGLANG_CACHE_DIT_TAYLORSEER=true \
SGLANG_CACHE_DIT_TS_ORDER=2 \
sglang serve --model-path Tongyi-MAI/Z-Image-Turbo
```

#### 4.2.2 CPU Offload

- `--dit-cpu-offload`: Use CPU offload for DiT inference. Enable if run out of memory.
- `--text-encoder-cpu-offload`: Use CPU offload for text encoder inference.
- `--vae-cpu-offload`: Use CPU offload for VAE.
- `--pin-cpu-memory`: Pin memory for CPU offload. Only added as a temp workaround if it throws "CUDA error: invalid argument".

#### 4.2.3 Known LoRA examples

Use `--lora-path` at startup or the [LoRA management API](/docs/sglang-diffusion/api/openai_api#lora-management) to load an adapter. Known Z-Image-Turbo examples include:

- [`tarn59/pixel_art_style_lora_z_image_turbo`](https://huggingface.co/tarn59/pixel_art_style_lora_z_image_turbo)
- [`wcde/Z-Image-Turbo-DeJPEG-Lora`](https://huggingface.co/wcde/Z-Image-Turbo-DeJPEG-Lora)

#### 4.2.4 Community GGUF weights

Community GGUF files load with `--transformer-weights-path`; the base repository
still supplies the text encoder, VAE and configs. See the [GGUF guide](/docs/sglang-diffusion/quantization#community-gguf-files).

```bash
sglang generate \
  --model-path Tongyi-MAI/Z-Image-Turbo \
  --transformer-weights-path unsloth/Z-Image-Turbo-GGUF/z-image-turbo-Q4_K_M.gguf \
  --prompt "<your prompt>" \
  --save-output
```

Measured on one RTX PRO 6000 Blackwell (the RTX 5090 architecture) at 1024x1024 against BF16 with the same seed: `Q4_K_M` (3.6 GiB) peaks at 8.0 GB versus 22.3 GB for BF16, with 19.9 dB PSNR; `Q8_0` (6.9 GiB) peaks at 11.0 GB with 28.2 dB. Every level from `Q2_K` to `Q8_0` in that repository loads.

## 5. Benchmark

Test Environment:

- Hardware: AMD Instinct MI300X GPU (1x)
- Model: Tongyi-MAI/Z-Image-Turbo
- Docker Image: lmsysorg/sglang:v0.5.8-rocm700-mi30x
- sglang diffusion version: 0.5.8

### 5.1 Speedup Benchmark

#### 5.1.1 Generate an image

<Tabs>
  <Tab title="AMD MI300X">
    **Server Command**:

    ```shell Command
    sglang serve --model-path Tongyi-MAI/Z-Image-Turbo \
        --ulysses-degree=1 --ring-degree=1 --port 30000
    ```

    **Benchmark Command**:

    ```shell Command
    python3 -m sglang.multimodal_gen.benchmarks.bench_serving \
        --dataset vbench --task text-to-image --num-prompts 1 --max-concurrency 1
    ```

    **Result**:

    ```text Output
    ================= Serving Benchmark Result =================
    Task:                                    text-to-image
    Model:                                   Tongyi-MAI/Z-Image-Turbo
    Dataset:                                 vbench
    --------------------------------------------------
    Benchmark duration (s):                  1.84
    Request rate:                            inf
    Max request concurrency:                 1
    Successful requests:                     1/1
    --------------------------------------------------
    Request throughput (req/s):              0.54
    Latency Mean (s):                        1.8435
    Latency Median (s):                      1.8435
    Latency P99 (s):                         1.8435
    --------------------------------------------------
    Peak Memory Max (MB):                    30689.20
    Peak Memory Mean (MB):                   30689.20
    Peak Memory Median (MB):                 30689.20
    ============================================================
    ```
  </Tab>
  <Tab title="Ascend A3 Series">
    **Server Command**:

    ```shell Command
    #One A3 Series card has 2 npu chips
    sglang serve --model-path Tongyi-MAI/Z-Image-Turbo --tp-size 2 --sp-degree 1 --num-gpus 2
    ```

    **Benchmark Command**:

    ```shell Command
    python -m sglang.multimodal_gen.benchmarks.bench_serving --dataset vbench --task text-to-image --num-prompts 1 --max-concurrency 1
    ```

    **Result**:

    ```text Output
    ================= Serving Benchmark Result =================
    Task:                                         text-to-image
    Model:                                        Tongyi-MAI/Z-Image-Turbo
    Dataset:                                      vbench
    --------------------------------------------------
    Benchmark duration (s):                       2.43
    Request rate:                                 inf
    Max request concurrency:                      1
    Successful requests:                          1/1
    Completed outputs:                            1
    Outputs per prompt:                           1
    --------------------------------------------------
    Request throughput (req/s):                   0.41
    Output throughput (outputs/s):                0.41
    Latency Mean (s):                             2.43
    Latency Median (s):                           2.43
    Latency P90 (s):                              2.43
    Latency P95 (s):                              2.43
    Latency P99 (s):                              2.43
    --------------------------------------------------
    Peak Memory Max (MB):                         11052.00
    Peak Memory Mean (MB):                        11052.00
    Peak Memory Median (MB):                      11052.00
    ------------------------------------------------------------
    ```
  </Tab>
</Tabs>

#### 5.1.2 Generate images with high concurrency

<Tabs>
  <Tab title="AMD MI300X">
    **Benchmark Command**:

    ```shell Command
    python3 -m sglang.multimodal_gen.benchmarks.bench_serving \
        --dataset vbench --task text-to-image --num-prompts 20 --max-concurrency 20
    ```

    **Result**:

    ```text Output
    ================= Serving Benchmark Result =================
    Task:                                    text-to-image
    Model:                                   Tongyi-MAI/Z-Image-Turbo
    Dataset:                                 vbench
    --------------------------------------------------
    Benchmark duration (s):                  35.32
    Request rate:                            inf
    Max request concurrency:                 20
    Successful requests:                     20/20
    --------------------------------------------------
    Request throughput (req/s):              0.57
    Latency Mean (s):                        18.5672
    Latency Median (s):                      18.5573
    Latency P99 (s):                         34.9880
    --------------------------------------------------
    Peak Memory Max (MB):                    30689.26
    Peak Memory Mean (MB):                   30689.21
    Peak Memory Median (MB):                 30689.21
    ============================================================
    ```
  </Tab>
  <Tab title="Ascend A3 Series">
    **Benchmark Command**:

    ```shell Command
    python -m sglang.multimodal_gen.benchmarks.bench_serving --dataset vbench --task text-to-image --num-prompts 20 --max-concurrency 20
    ```

    **Result**:

    ```text Output
    ================= Serving Benchmark Result =================
    Task:                                         text-to-image
    Model:                                        /models/Tongyi-MAI/Z-Image-Turbo/Z-Image-Turbo
    Dataset:                                      vbench
    --------------------------------------------------
    Benchmark duration (s):                       49.08
    Request rate:                                 inf
    Max request concurrency:                      20
    Successful requests:                          20/20
    Completed outputs:                            20
    Outputs per prompt:                           1
    --------------------------------------------------
    Request throughput (req/s):                   0.41
    Output throughput (outputs/s):                0.41
    Latency Mean (s):                             25.78
    Latency Median (s):                           25.77
    Latency P90 (s):                              44.42
    Latency P95 (s):                              46.75
    Latency P99 (s):                              48.61
    --------------------------------------------------
    Peak Memory Max (MB):                         11054.00
    Peak Memory Mean (MB):                        11054.00
    Peak Memory Median (MB):                      11054.00
    ------------------------------------------------------------
    ```
  </Tab>
</Tabs>

## 6. Run in ComfyUI

import { ComfyUISupport } from '/src/snippets/diffusion/comfyui-support.jsx';

<ComfyUISupport model="z-image" />
