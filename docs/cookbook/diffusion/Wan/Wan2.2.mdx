---
title: Wan2.2
description: "Deploy Wan2.2 video generation models with SGLang - MoE architecture, cinematic aesthetics, and efficient 720P@24fps generation."
metatags:
    description: "Deploy Wan2.2 video generation models with SGLang - MoE architecture, cinematic aesthetics, and efficient 720P@24fps generation."
modalities: [video]
use_cases: [video-generation]
capabilities: [t2v, i2v, avatar, moe]
highlights: ["TI2V / S2V", "720p @ 24 fps", "cinematic motion"]
---

<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#video">Video</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-modality?tag=t2v">T2V</a><a href="/cookbook/browse/by-modality?tag=i2v">I2V</a><a href="/cookbook/browse/by-modality?tag=avatar">Avatar</a><span>TI2V / S2V</span><span>720p @ 24 fps</span><span>cinematic motion</span></div>

import { Deployment } from '/src/snippets/_deployment.jsx';
import { config } from '/src/snippets/configs/Wan/wan22.jsx';

## 1. Quick start

Follow the [SGLang Diffusion installation guide](/docs/sglang-diffusion/installation) for your GPU platform.

<a id="2-sglang-diffusion-installation" />

<Deployment config={config} />

<a id="1-model-introduction" />

## 2. Model capabilities

[Wan2.2](https://github.com/Wan-Video/Wan2.2) extends the Wan family with timestep-specialized Mixture-of-Experts models and a unified 5B TI2V checkpoint. It targets cinematic composition, lighting, and complex motion while supporting text-to-video, image-to-video, and hybrid text/image conditioning.

Choose the A14B MoE checkpoints for maximum T2V or I2V capacity and the 5B TI2V model for a smaller unified 720p-at-24-fps path. MoE reduces active compute relative to total capacity but does not remove the memory cost of loading expert weights, so hardware selection still matters.

<Warning>
The Wan2.2 TI2V 5B checkpoint currently has known quality issues when it is used
for image-to-video generation. Use `Wan-AI/Wan2.2-I2V-A14B-Diffusers` when I2V
quality is the priority.
</Warning>

The registry also recognizes these variants. Check their requirements before
reusing a deployment command for the standard checkpoints.

| Variant | Checkpoint IDs |
| --- | --- |
| FastWan | `FastVideo/FastWan2.2-TI2V-5B-Diffusers`<br/>`FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers` |
| TurboWan | `IPostYellow/TurboWan2.2-I2V-A14B-Diffusers` |
| NVFP4 | `nvidia/Wan2.2-T2V-A14B-Diffusers-NVFP4` |

## 3. Model Deployment

This section provides deployment configurations optimized for different hardware platforms and use cases.

### 3.1 Basic Configuration

The Wan2.2 series offers models in various sizes, architectures and input types, optimized for different hardware platforms. The recommended launch configurations vary by hardware and model size.

Use the [command builder](#1-quick-start) above.

### 3.2 Configuration Tips

See [Performance Optimization](/docs/sglang-diffusion/performance-optimization) for acceleration features and their runtime requirements.

- `--vae-path`: Path to a custom VAE model or HuggingFace model ID. If not specified, the VAE will be loaded from the main model path.
- `--num-gpus {NUM_GPUS}`: Number of GPUs to use
- `--tp-size {TP_SIZE}`: Tensor parallelism size. Depending on the pipeline it shards the DiT, the encoders, or both.
- `--sp-degree {SP_SIZE}`: Sequence parallelism size (typically should match the number of GPUs)
- `--ulysses-degree {ULYSSES_DEGREE}`: The degree of DeepSpeed-Ulysses-style SP in USP
- `--ring-degree {RING_DEGREE}`: The degree of ring attention-style SP in USP

Wan2.2 also supports the optional [UMT5 padding trim](/cookbook/diffusion/Wan/Wan2.1#optional-umt5-padding-trim).
`SGLANG_DIFFUSION_WAN_TEXT_PADDING=max` remains the default; `longest` and
`bucket` change encoder shapes and can change the generated video for the
same seed. They do not shorten the DiT's input or denoising work.

## 4. Model Invocation

### 4.1 Basic Usage

For more API usage and request examples, please refer to:
[SGLang Diffusion OpenAI API](/docs/sglang-diffusion/api/openai_api)

On the native Wan2.2 TI2V 5B pipeline, use multiples of 32 for the requested
width and height. The pipeline rounds each positive dimension down, with a
minimum of 32: for example, `size=1280x720` requests a `1280x704` canvas.
The Diffusers backend handles sizing separately.

#### 4.1.1 Launch a server and then send requests

Use the Server and Request commands in the [command builder](#1-quick-start)
for the selected checkpoint and T2V, I2V or TI2V mode. The request submits an
asynchronous job to `POST /v1/videos`; it does not return base64 image data.
Poll `GET /v1/videos/{video_id}` until `status` is `completed`, then download
`GET /v1/videos/{video_id}/content` to an MP4 file. If the job is `failed`,
inspect its error instead. See [Video generation](/docs/sglang-diffusion/api/openai_api#video-generation)
for polling and download examples.

#### 4.1.2 Generate a video without launching a server

```shell Command
SERVER_ARGS=(
  --model-path Wan-AI/Wan2.2-T2V-A14B-Diffusers
  --text-encoder-cpu-offload
  --pin-cpu-memory
  --num-gpus 4
  --ulysses-degree=2
  --enable-cfg-parallel
)

SAMPLING_ARGS=(
  --prompt "A curious raccoon"
  --save-output
  --output-path outputs
  --output-file-name "A curious raccoon.mp4"
)

sglang generate "${SERVER_ARGS[@]}" "${SAMPLING_ARGS[@]}"

```

#### Speech-to-video (offline)

[Wan2.2-S2V-14B](https://huggingface.co/Wan-AI/Wan2.2-S2V-14B) animates a
reference image using a speech recording. The native pipeline generates one clip
per request. It needs a componentized checkpoint: for the original Wan weights,
configure a trusted [model overlay](/docs/sglang-diffusion/api/cli#overlay-repos-for-non-diffusers-models).
The following example pins both the overlay and the source weights:

```bash
export SGLANG_DIFFUSION_MODEL_OVERLAY_REGISTRY='{
  "Wan-AI/Wan2.2-S2V-14B": {
    "overlay_repo_id": "MickJ/Wan2.2-S2V-14B-overlay",
    "overlay_revision": "355f9aed1ad0d43447ffd05cdb5ede3926c05cd6",
    "source_revision": "dab4e9c55bbe4c8c4d03db1c2c98c7f0ac9c454b"
  }
}'
sglang generate \
  --model-path Wan-AI/Wan2.2-S2V-14B --backend sglang \
  --prompt "A speaker addressing the camera" \
  --image-path portrait.png --audio-path speech.wav \
  --save-output
```

### 4.2 Advanced Usage

#### 4.2.1 Cache-DiT Acceleration

SGLang integrates [Cache-DiT](https://github.com/vipshop/cache-dit), a caching acceleration engine for Diffusion Transformers (DiT), to achieve up to 7.4x inference speedup with minimal quality loss. You can set `SGLANG_CACHE_DIT_ENABLED=True` to enable it. For more details, please refer to the SGLang Cache-DiT [documentation](/docs/sglang-diffusion/cache_dit).

**Basic Usage**

```shell Command
SGLANG_CACHE_DIT_ENABLED=true sglang serve --model-path Wan-AI/Wan2.2-T2V-A14B-Diffusers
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

```shell Command
SGLANG_CACHE_DIT_ENABLED=true \
SGLANG_CACHE_DIT_FN=2 \
SGLANG_CACHE_DIT_BN=1 \
SGLANG_CACHE_DIT_WARMUP=4 \
SGLANG_CACHE_DIT_RDT=0.4 \
SGLANG_CACHE_DIT_MC=4 \
SGLANG_CACHE_DIT_TAYLORSEER=true \
SGLANG_CACHE_DIT_TS_ORDER=2 \
sglang serve --model-path Wan-AI/Wan2.2-T2V-A14B-Diffusers
```

#### 4.2.2 GPU Optimization

- `--dit-cpu-offload`: Keep DiT weights on the CPU and move them onto the GPU whole around each use. This takes the DiT out of FSDP, which shards only resident components.
- `--text-encoder-cpu-offload`: Use CPU offload for text encoder inference. Enable if run out of memory with FSDP.
- `--image-encoder-cpu-offload`: Use CPU offload for image encoder inference. Enable if run out of memory with FSDP.
- `--vae-cpu-offload`: Use CPU offload for VAE. Enable if run out of memory.
- `--pin-cpu-memory`: Pin memory for CPU offload. Only added as a temp workaround if it throws "CUDA error: invalid argument".

#### 4.2.3 Supported LoRA Registry
<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <colgroup>
    <col style={{width: "50%"}} />
    <col style={{width: "50%"}} />
  </colgroup>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, whiteSpace: "nowrap", backgroundColor: "rgba(255,255,255,0.02)"}}>origin model</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, whiteSpace: "nowrap", backgroundColor: "rgba(255,255,255,0.05)"}}>supported LoRA</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>[Wan-AI/Wan2.2-I2V-A14B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers)</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>[lightx2v/Wan2.2-Distill-Loras](https://huggingface.co/lightx2v/Wan2.2-Distill-Loras)</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>[Wan-AI/Wan2.2-T2V-A14B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers)</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>[Cseti/wan2.2-14B-Arcane_Jinx-lora-v1](https://huggingface.co/Cseti/wan2.2-14B-Arcane_Jinx-lora-v1)</td>
    </tr>
  </tbody>
</table>
Both repos ship one file for the high-noise expert and one for the low-noise expert, so load them with the [LoRA management API](/docs/sglang-diffusion/api/openai_api#lora-management) after the server starts, one per target. A bare repo id fails here because it holds several weight files.

**Example**:
```shell Command
sglang serve --model-path Wan-AI/Wan2.2-T2V-A14B-Diffusers --port 3000

curl -X POST http://localhost:3000/v1/set_lora -H "Content-Type: application/json" -d '{
  "lora_nickname": ["jinx_high", "jinx_low"],
  "lora_path": [
    "Cseti/wan2.2-14B-Arcane_Jinx-lora-v1/985347-wan22_14B-high-Nfj1nx-e71.safetensors",
    "Cseti/wan2.2-14B-Arcane_Jinx-lora-v1/985347-wan22_14B-low-Nfj1nx-e65.safetensors"
  ],
  "target": ["transformer", "transformer_2"]
}'
```

For `lightx2v/Wan2.2-Distill-Loras` with Wan2.2-I2V-A14B, use `wan2.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step_1022.safetensors` and `wan2.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step_1022.safetensors` the same way.

#### 4.2.4 Community GGUF weights

Community GGUF files load with `--transformer-weights-path`; the base repository
still supplies the text encoder, VAE and configs. See the [GGUF guide](/docs/sglang-diffusion/quantization#community-gguf-files).

```bash
sglang generate \
  --model-path Wan-AI/Wan2.2-TI2V-5B-Diffusers \
  --transformer-weights-path QuantStack/Wan2.2-TI2V-5B-GGUF/Wan2.2-TI2V-5B-Q4_K_M.gguf \
  --height 480 --width 832 \
  --prompt "<your prompt>" \
  --save-output
```

Measured on one RTX PRO 6000 Blackwell (the RTX 5090 architecture) at 480x832, 33 frames: `Q4_K_M` (3.2 GiB) peaks at 14.0 GB, 20.1 dB PSNR against BF16 with the same seed. The two-expert A14B models take one file per expert: `--component-weights-paths.transformer <HighNoise.gguf>` and `--component-weights-paths.transformer_2 <LowNoise.gguf>`.

## 5. Benchmark

Test Environment:

- Hardware: NVIDIA B200 GPU (1x)
- Model: Wan-AI/Wan2.2-T2V-A14B-Diffusers
- sglang diffusion version: 0.5.6.post2

### 5.1 Speedup Benchmark

### 5.1.1 Generate a video

<Tabs>
  <Tab title="NVIDIA B200">
    **Server Command**:
    ```shell Command
    sglang serve --model-path Wan-AI/Wan2.2-T2V-A14B-Diffusers
    ```

    **Benchmark Command**:
    ```shell Command
    python3 -m sglang.multimodal_gen.benchmarks.bench_serving \
        --dataset vbench --task text-to-video --num-prompts 1 --max-concurrency 1
    ```

    **Result**:
    ```text Output
    ================= Serving Benchmark Result =================
    Model:                                   Wan-AI/Wan2.2-T2V-A14B-Diffusers
    Dataset:                                 vbench
    Task:                                    text-to-video
    --------------------------------------------------
    Benchmark duration (s):                  630.43
    Request rate:                            inf
    Max request concurrency:                 1
    Successful requests:                     1/1
    --------------------------------------------------
    Request throughput (req/s):              0.00
    Latency Mean (s):                        630.4277
    Latency Median (s):                      630.4277
    Latency P99 (s):                         630.4277
    --------------------------------------------------
    Peak Memory Max (MB):                    62627.41
    Peak Memory Mean (MB):                   62627.41
    Peak Memory Median (MB):                 62627.41

    ============================================================
    ```
  </Tab>

  <Tab title="Ascend A3 Series">
    **Server Command**:
    ```shell Command
    #One A3 Series card has 2 npu chips. Using four A3 Series cards in benchmarking
    sglang serve \
      --model-path /models/Wan-AI/Wan2.2-T2V-A14B-Diffusers/ \
      --tp-size 2 \
      --sp-degree 4 \
      --num-gpus 8 \
      --attention-backend laser_attn
    ```

    **Benchmark Command**:
    ```shell Command
    python -m sglang.multimodal_gen.benchmarks.bench_serving \
      --dataset vbench \
      --task text-to-video \
      --num-prompts 1 \
      --max-concurrency 1
    ```

    **Result**:
    ```text Output
    ================= Serving Benchmark Result =================
    Task:                                         text-to-video
    Model:                                        Wan-AI/Wan2.2-T2V-A14B-Diffusers/
    Dataset:                                      vbench
    --------------------------------------------------
    Benchmark duration (s):                       214.50
    Request rate:                                 inf
    Max request concurrency:                      1
    Successful requests:                          1/1
    Completed outputs:                            1
    Outputs per prompt:                           1
    --------------------------------------------------
    Request throughput (req/s):                   0.00
    Output throughput (outputs/s):                0.00
    Latency Mean (s):                             214.50
    Latency Median (s):                           214.50
    Latency P90 (s):                              214.50
    Latency P95 (s):                              214.50
    Latency P99 (s):                              214.50
    --------------------------------------------------
    Peak Memory Max (MB):                         46692.00
    Peak Memory Mean (MB):                        46692.00
    Peak Memory Median (MB):                      46692.00
    ------------------------------------------------------------
    ```
  </Tab>
</Tabs>

#### 5.1.2 Generate videos with high concurrency

<Tabs>
  <Tab title="NVIDIA B200">
    **Server Command**:

    ```shell Command
    SGLANG_CACHE_DIT_ENABLED=true \
    SGLANG_CACHE_DIT_FN=2 \
    SGLANG_CACHE_DIT_BN=1 \
    SGLANG_CACHE_DIT_WARMUP=4 \
    SGLANG_CACHE_DIT_RDT=0.4 \
    SGLANG_CACHE_DIT_MC=4 \
    SGLANG_CACHE_DIT_TAYLORSEER=true \
    SGLANG_CACHE_DIT_TS_ORDER=2 \
    sglang serve --model-path Wan-AI/Wan2.2-T2V-A14B-Diffusers
    ```

    **Benchmark Command**:

    ```shell Command
    python3 -m sglang.multimodal_gen.benchmarks.bench_serving \
        --dataset vbench --task text-to-video --num-prompts 20 --max-concurrency 20
    ```

    **Result**:

    ```text Output
    ================= Serving Benchmark Result =================
    Model:                                   Wan-AI/Wan2.2-T2V-A14B-Diffusers
    Dataset:                                 vbench
    Task:                                    text-to-video
    --------------------------------------------------
    Benchmark duration (s):                  5163.21
    Request rate:                            inf
    Max request concurrency:                 20
    Successful requests:                     20/20
    --------------------------------------------------
    Request throughput (req/s):              0.00
    Latency Mean (s):                        2739.7695
    Latency Median (s):                      2742.0673
    Latency P99 (s):                         5121.6331
    --------------------------------------------------
    Peak Memory Max (MB):                    72523.56
    Peak Memory Mean (MB):                   70253.34
    Peak Memory Median (MB):                 70824.46

    ============================================================
    ```
  </Tab>

  <Tab title="Ascend A3 Series">
    **Server Command**:

    ```shell Command
    #One A3 Series card has 2 npu chips. Using four A3 Series cards in benchmarking
    SGLANG_CACHE_DIT_FN=2 \
    SGLANG_CACHE_DIT_BN=1 \
    SGLANG_CACHE_DIT_WARMUP=4 \
    SGLANG_CACHE_DIT_RDT=0.4 \
    SGLANG_CACHE_DIT_MC=4 \
    SGLANG_CACHE_DIT_TAYLORSEER=true \
    SGLANG_CACHE_DIT_TS_ORDER=2 \
    SGLANG_CACHE_DIT_ENABLED=true sglang serve \
      --model-path /models/Wan-AI/Wan2.2-T2V-A14B-Diffusers/ \
      --tp-size 2 \
      --sp-degree 4 \
      --num-gpus 8 \
      --attention-backend laser_attn
    ```

    **Benchmark Command**:

    ```shell Command
    python -m sglang.multimodal_gen.benchmarks.bench_serving \
      --dataset vbench \
      --task text-to-video \
      --num-prompts 20 \
      --max-concurrency 20
    ```

    **Result**:

    ```text Output
    ================= Serving Benchmark Result =================
    Task:                                         text-to-video
    Model:                                        Wan-AI/Wan2.2-T2V-A14B-Diffusers/
    Dataset:                                      vbench
    --------------------------------------------------
    Benchmark duration (s):                       4384.65
    Request rate:                                 inf
    Max request concurrency:                      20
    Successful requests:                          20/20
    Completed outputs:                            20
    Outputs per prompt:                           1
    --------------------------------------------------
    Request throughput (req/s):                   0.00
    Output throughput (outputs/s):                0.00
    Latency Mean (s):                             2304.17
    Latency Median (s):                           2297.69
    Latency P90 (s):                              3972.32
    Latency P95 (s):                              4178.99
    Latency P99 (s):                              4343.52
    --------------------------------------------------
    Peak Memory Max (MB):                         46692.00
    Peak Memory Mean (MB):                        46691.90
    Peak Memory Median (MB):                      46692.00
    ------------------------------------------------------------
    ```
  </Tab>
</Tabs>

## 6. Run in ComfyUI

import { ComfyUISupport } from '/src/snippets/diffusion/comfyui-support.jsx';

<ComfyUISupport model="video" />
