---
title: Wan2.1
description: "Deploy Wan2.1 video generation models with SGLang - community contribution guide for Wan Video's diffusion models."
metatags:
    description: "Deploy Wan2.1 video generation models with SGLang - community contribution guide for Wan Video's diffusion models."
modalities: [video]
use_cases: [video-generation]
capabilities: [t2v, i2v]
highlights: ["1.3B / 14B", "bilingual text"]
---

<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#video">Video</a><a href="/cookbook/browse/by-modality?tag=t2v">T2V</a><a href="/cookbook/browse/by-modality?tag=i2v">I2V</a><span>1.3B / 14B</span><span>bilingual text</span></div>

import { Deployment } from '/src/snippets/_deployment.jsx';
import { config } from '/src/snippets/configs/Wan/wan21.jsx';

## 1. Quick start

Follow the [SGLang Diffusion installation guide](/docs/sglang-diffusion/installation) for your GPU platform.

<a id="2-sglang-diffusion-installation" />

<Deployment config={config} />

<a id="1-model-introduction" />

## 2. Model capabilities

[Wan2.1](https://github.com/Wan-Video/Wan2.1) is a broad open video family covering text-to-video and image-to-video across 1.3B and 14B checkpoints. Its practical strengths are motion-rich generation, temporal consistency, and readable Chinese/English text, with 480p and 720p variants for different quality and memory targets.

Choose the 1.3B T2V model for consumer-GPU experiments and the 14B models when quality matters more than footprint. Wan2.1 is a dense DiT family; for timestep-specialized MoE capacity or the unified 5B TI2V path, use Wan2.2 instead.

Additional registered checkpoints use their own sampling defaults:

| Variant | Checkpoint IDs |
| --- | --- |
| FastWan | `FastVideo/FastWan2.1-T2V-1.3B-Diffusers` |
| TurboWan | `IPostYellow/TurboWan2.1-T2V-1.3B-Diffusers`<br/>`IPostYellow/TurboWan2.1-T2V-14B-Diffusers`<br/>`IPostYellow/TurboWan2.1-T2V-14B-720P-Diffusers` |
| Wan Fun | `weizhou03/Wan2.1-Fun-1.3B-InP-Diffusers` |

## 3. Model Deployment

This section provides deployment configurations optimized for different hardware platforms and use cases.

### 3.1 Basic Configuration

The Wan2.1 series offers models in multiple sizes and resolutions. SGLang supports Wan2.1 deployment on NVIDIA B200, B300, H200, H100, AMD MI300X, MI325X, MI355X GPUs, Intel Xeon CPUs, and Ascend A2/A3 Series NPUs. The recommended launch configurations vary by hardware, model size, and memory headroom.

Use the [command builder](#1-quick-start) above.

### 3.2 Configuration Tips

Current supported optimization options are listed in the [SGLang diffusion support matrix](../../../docs/sglang-diffusion/attention_backends#platform-support-matrix).

- `--vae-path`: Path to a custom VAE model or HuggingFace model ID. If not specified, the VAE will be loaded from the main model path.
- `--num-gpus {NUM_GPUS}`: Number of GPUs to use.
- `--tp-size {TP_SIZE}`: Tensor parallelism size (for the encoder/DiT; keep \(\leq 1\) if relying heavily on CPU offload).
- `--sp-degree {SP_SIZE}`: Sequence parallelism degree.
- `--ulysses-degree {ULYSSES_DEGREE}`: Degree of DeepSpeed-Ulysses-style SP in USP.
- `--ring-degree {RING_DEGREE}`: Degree of ring attention-style SP in USP.
- `--text-encoder-cpu-offload`, `--dit-cpu-offload`, `--vae-cpu-offload`: Use CPU offload to reduce peak GPU memory when needed.

#### Optional UMT5 padding trim

Set `SGLANG_DIFFUSION_WAN_TEXT_PADDING` before starting `sglang serve` or
`sglang generate` to change the UMT5 encoder's padding:

- `max` (default): pad to 512 tokens, preserving the existing inference path.
- `longest`: pad to the longest prompt in the encoder batch.
- `bucket`: use the longest prompt length rounded up to a multiple of 64.

The DiT still receives 512-token, zero-padded embeddings with a matching mask.
Shorter encoder inputs can reduce text-encoding work, but change BF16 rounding
and can produce a different video for the same seed. Keep `max` for output
comparisons with the default path; trimming is not a bit-exact optimization.
It does not reduce the DiT's sequence length or denoising work.

### 3.3 24 GB NVIDIA GPUs

The 14B DiTs do not fit on a 24 GB card in BF16 (the I2V-14B one is 30.5 GiB), so their weights have to stream from host memory layer by layer. On CUDA, `--performance-mode memory` streams the DiT, text encoder, image encoder and VAE:

```bash
# 1 GPU
sglang serve --model-path Wan-AI/Wan2.1-I2V-14B-480P-Diffusers --performance-mode memory

# 8 GPUs: CFG parallel x Ulysses 4
sglang serve --model-path Wan-AI/Wan2.1-I2V-14B-480P-Diffusers --num-gpus 8 \
  --enable-cfg-parallel --ulysses-degree 4 --performance-mode memory
```

Each GPU's worker keeps its own copy of the streamed weights in host memory, about 60 GiB, so 8 GPUs need close to 500 GiB of RAM.

Measured with SGLang main `c7be3e9` (2026-09-29) on RTX 4090 24 GB (PCIe, no P2P between GPUs), for Wan2.1-I2V-14B-480P image-to-video at 480x832, 81 frames, 40 steps, BF16:

| GPUs | Time per video | Time per step | Peak GPU memory | Host memory |
|---|---:|---:|---:|---:|
| 1 | 840 s | 20.7 s | 12.5 GiB | 59 GiB |
| 8 | 198 s | 4.8 s | 11.9 GiB | 483 GiB |

These numbers were measured with the UMT5 text encoder in FP32. It now loads in BF16 by default, which takes about 10.6 GiB less memory per worker.

Component CPU offload (`--dit-cpu-offload`) does not help here: it moves the whole DiT onto the GPU around each use.

## 4. Model Invocation

### 4.1 Basic Usage

For more API usage and request examples, please refer to:
[SGLang Diffusion OpenAI API](../../../docs/sglang-diffusion/api/openai_api)

#### 4.1.1 Launch a server and then send requests

Use the Server and Request commands in the [command builder](#1-quick-start)
for the selected checkpoint and T2V or I2V mode. The request submits an
asynchronous job to `POST /v1/videos`; it does not return base64 image data.
Poll `GET /v1/videos/{video_id}` until `status` is `completed`, then download
`GET /v1/videos/{video_id}/content` to an MP4 file. If the job is `failed`,
inspect its error instead. See [Video generation](/docs/sglang-diffusion/api/openai_api#video-generation)
for polling and download examples.

#### 4.1.2 Generate a video without launching a server

```bash Command
SERVER_ARGS=(
  --model-path Wan-AI/Wan2.1-T2V-14B-Diffusers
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

### 4.2 Advanced Usage

#### 4.2.1 Cache-DiT Acceleration

SGLang integrates [Cache-DiT](https://github.com/vipshop/cache-dit), a caching acceleration engine for Diffusion Transformers (DiT), to achieve significant inference speedups with minimal quality loss. You can set `SGLANG_CACHE_DIT_ENABLED=True` to enable it. For more details, please refer to the SGLang Cache-DiT [documentation](../../../docs/sglang-diffusion/cache_dit).

**Basic Usage**

```bash Command
SGLANG_CACHE_DIT_ENABLED=true sglang serve --model-path Wan-AI/Wan2.1-T2V-14B-Diffusers
```

**Advanced Usage**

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
  sglang serve --model-path Wan-AI/Wan2.1-T2V-14B-Diffusers
  ```

#### 4.2.2 GPU Optimization

- `--dit-cpu-offload`: Keep DiT weights on the CPU and move them onto the GPU whole around each use. This takes the DiT out of FSDP, which shards only resident components.
- `--text-encoder-cpu-offload`: Use CPU offload for text encoder inference.
- `--image-encoder-cpu-offload`: Use CPU offload for image encoder inference.
- `--vae-cpu-offload`: Use CPU offload for VAE.
- `--pin-cpu-memory`: Pin memory for CPU offload. Use as a workaround if you see "CUDA error: invalid argument".

#### 4.2.3 Supported LoRA Registry

SGLang supports applying Wan2.1 LoRA adapters on top of base models:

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
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>[Wan-AI/Wan2.1-T2V-14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B)</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>[NIVEDAN/wan2.1-lora](https://huggingface.co/NIVEDAN/wan2.1-lora)</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>[Wan-AI/Wan2.1-I2V-14B-720P](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P)</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>[valiantcat/Wan2.1-Fight-LoRA](https://huggingface.co/valiantcat/Wan2.1-Fight-LoRA)</td>
    </tr>
  </tbody>
</table>

**Example**:

```bash Command
sglang serve --model-path Wan-AI/Wan2.1-T2V-14B-Diffusers --port 30000 \
    --lora-path NIVEDAN/wan2.1-lora
```

#### 4.2.4 Community GGUF weights

Community GGUF files load with `--transformer-weights-path`; the base repository
still supplies the text encoder, VAE and configs. See the [GGUF guide](/docs/sglang-diffusion/quantization#community-gguf-files).

```bash
sglang generate \
  --model-path Wan-AI/Wan2.1-T2V-14B-Diffusers \
  --transformer-weights-path city96/Wan2.1-T2V-14B-gguf/wan2.1-t2v-14b-Q4_K_M.gguf \
  --height 480 --width 832 \
  --prompt "<your prompt>" \
  --save-output
```

city96's files keep the original Wan tensor names, which SGLang maps on load. Measured on one RTX PRO 6000 Blackwell (the RTX 5090 architecture) at 480x832, 33 frames: `Q4_K_M` (9.4 GiB) runs with the DiT resident at a 14.5 GB peak, 19.7 dB PSNR against BF16 with the same seed.

## 5. Reference Benchmark

The following benchmark is a point-in-time reference for one model, hardware platform, SGLang image, and parameter set. It is not a complete hardware support matrix.

Test Environment:

- Hardware: AMD MI300X GPU (1x)
- Model: Wan-AI/Wan2.1-T2V-14B-Diffusers
- SGLang Docker Image Version: 0.5.9

### 5.1 How to Run Benchmarks with SGLang

You can use the built-in SGLang diffusion benchmark script to evaluate Wan2.1 performance on your hardware.

#### 5.1.1 Generate a single video

<Tabs>
  <Tab title="NVIDIA B200">
    **Server Command**:

    ```bash Command
    sglang serve --model-path Wan-AI/Wan2.1-T2V-14B-Diffusers
    ```

    **Benchmark Command**:

    ```bash Command
    python3 -m sglang.multimodal_gen.benchmarks.bench_serving \
        --dataset vbench --task text-to-video --num-prompts 1 --max-concurrency 1
    ```

    **Result**:

    ```text Output
    ================= Serving Benchmark Result =================
    Task:                                    text-to-video
    Model:                                   Wan-AI/Wan2.1-T2V-14B-Diffusers
    Dataset:                                 vbench
    --------------------------------------------------
    Benchmark duration (s):                  1958.41
    Request rate:                            inf
    Max request concurrency:                 1
    Successful requests:                     1/1
    --------------------------------------------------
    Request throughput (req/s):              0.00
    Latency Mean (s):                        1958.4059
    Latency Median (s):                      1958.4059
    Latency P99 (s):                         1958.4059
    --------------------------------------------------
    Peak Memory Max (MB):                    59662.00
    Peak Memory Mean (MB):                   59662.00
    Peak Memory Median (MB):                 59662.00
    ============================================================
    ```
  </Tab>

  <Tab title="Ascend A3 Series">
    **Server Command**:

    ```bash Command
    #One A3 Series card has 2 npu chips. Benchmark was done with two A3 Series cards
    sglang serve \
      --model-path /models/Wan-AI/Wan2.1-T2V-14B-Diffusers/ \
      --tp-size 2 \
      --sp-degree 2 \
      --num-gpus 4 \
      --attention-backend laser_attn
    ```

    **Benchmark Command**:

    ```bash Command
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
    Model:                                        Wan-AI/Wan2.1-T2V-14B-Diffusers/
    Dataset:                                      vbench
    --------------------------------------------------
    Benchmark duration (s):                       1282.90
    Request rate:                                 inf
    Max request concurrency:                      1
    Successful requests:                          1/1
    Completed outputs:                            1
    Outputs per prompt:                           1
    --------------------------------------------------
    Request throughput (req/s):                   0.00
    Output throughput (outputs/s):                0.00
    Latency Mean (s):                             1282.90
    Latency Median (s):                           1282.90
    Latency P90 (s):                              1282.90
    Latency P95 (s):                              1282.90
    Latency P99 (s):                              1282.90
    --------------------------------------------------
    Peak Memory Max (MB):                         31938.00
    Peak Memory Mean (MB):                        31938.00
    Peak Memory Median (MB):                      31938.00
    ============================================================
    ```
  </Tab>
</Tabs>

#### 5.1.2 Generate videos with Cache-DiT acceleration

<Tabs>
  <Tab title="NVIDIA B200">
    **Server Command**:

    ```bash Command
    SGLANG_CACHE_DIT_ENABLED=true \
    SGLANG_CACHE_DIT_FN=2 \
    SGLANG_CACHE_DIT_BN=1 \
    SGLANG_CACHE_DIT_WARMUP=4 \
    SGLANG_CACHE_DIT_RDT=0.4 \
    SGLANG_CACHE_DIT_MC=4 \
    SGLANG_CACHE_DIT_TAYLORSEER=true \
    SGLANG_CACHE_DIT_TS_ORDER=2 \
    sglang serve --model-path Wan-AI/Wan2.1-T2V-14B-Diffusers
    ```

    **Benchmark Command**:

    ```bash Command
    python3 -m sglang.multimodal_gen.benchmarks.bench_serving \
        --dataset vbench --task text-to-video --num-prompts 1 --max-concurrency 1
    ```

    **Result**:

    ```text Output
    ================= Serving Benchmark Result =================
    Task:                                    text-to-video
    Model:                                   Wan-AI/Wan2.1-T2V-14B-Diffusers
    Dataset:                                 vbench
    --------------------------------------------------
    Benchmark duration (s):                  556.99
    Request rate:                            inf
    Max request concurrency:                 1
    Successful requests:                     1/1
    --------------------------------------------------
    Request throughput (req/s):              0.00
    Latency Mean (s):                        556.9885
    Latency Median (s):                      556.9885
    Latency P99 (s):                         556.9885
    --------------------------------------------------
    Peak Memory Max (MB):                    69306.00
    Peak Memory Mean (MB):                   69306.00
    Peak Memory Median (MB):                 69306.00
    ============================================================
    ```
  </Tab>

  <Tab title="Ascend A3 Series">
    **Server Command**:

    ```bash Command
    #One A3 Series card has 2 npu chips. Benchmark was done with two A3 Series cards
    SGLANG_CACHE_DIT_FN=2 \
    SGLANG_CACHE_DIT_BN=1 \
    SGLANG_CACHE_DIT_WARMUP=4 \
    SGLANG_CACHE_DIT_RDT=0.4 \
    SGLANG_CACHE_DIT_MC=4 \
    SGLANG_CACHE_DIT_TAYLORSEER=true \
    SGLANG_CACHE_DIT_TS_ORDER=2 \
    SGLANG_CACHE_DIT_ENABLED=true sglang serve \
      --model-path /models/Wan-AI/Wan2.1-T2V-14B-Diffusers/ \
      --tp-size 2 \
      --sp-degree 2 \
      --num-gpus 4 \
      --attention-backend laser_attn
    ```

    **Benchmark Command**:

    ```bash Command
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
    Model:                                        Wan-AI/Wan2.1-T2V-14B-Diffusers/
    Dataset:                                      vbench
    --------------------------------------------------
    Benchmark duration (s):                       413.88
    Request rate:                                 inf
    Max request concurrency:                      1
    Successful requests:                          1/1
    Completed outputs:                            1
    Outputs per prompt:                           1
    --------------------------------------------------
    Request throughput (req/s):                   0.00
    Output throughput (outputs/s):                0.00
    Latency Mean (s):                             413.88
    Latency Median (s):                           413.88
    Latency P90 (s):                              413.88
    Latency P95 (s):                              413.88
    Latency P99 (s):                              413.88
    --------------------------------------------------
    Peak Memory Max (MB):                         32782.00
    Peak Memory Mean (MB):                        32782.00
    Peak Memory Median (MB):                      32782.00
    ============================================================
    ```
  </Tab>
</Tabs>

## 6. Run in ComfyUI

import { ComfyUISupport } from '/src/snippets/diffusion/comfyui-support.jsx';

<ComfyUISupport model="video" />
