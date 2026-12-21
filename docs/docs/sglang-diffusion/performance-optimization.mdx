---
title: "Performance Optimization"
description: "Choose performance levers for SGLang Diffusion by latency, throughput, memory, and quality tradeoffs."
---

Use this page as the starting point for SGLang Diffusion performance work. It separates performance levers into two decision classes:

- **Output-preserving / lossless-style:** system settings that should preserve model behavior while changing residency, parallelism, kernels, or scheduling.
- **Quality-tradeoff / lossy or approximate:** techniques that can change the denoising path, numerical representation, or generated output.

The docs use "output-preserving" instead of promising bit-exact "lossless" because different kernels, GPU types, or precision paths can still introduce small numerical differences. The decision boundary is whether the optimization intentionally trades quality or output equivalence for speed.

## Start Here

1. Pick a serving or generation mode from [Deployment and Performance Modes](/docs/sglang-diffusion/deployment_cookbook). `--performance-mode auto` is the default; use `speed` when the model fits in GPU memory and latency matters most, `memory` when GPU memory is the bottleneck, and `manual` when every performance flag should be explicit.
2. Choose the right attention backend from [Attention Backends](/docs/sglang-diffusion/attention_backends).
3. Use [Sequence Parallelism](/docs/sglang-diffusion/ring_sp_performance) only when the model and video shape benefit from sequence splitting.
4. Use [Inference Batching](/docs/sglang-diffusion/dynamic_batching) for concurrent compatible requests during serving.
5. Use [Profiling](/docs/sglang-diffusion/profiling) before changing several levers at once.

## Image and Video Input Processing

Eligible RGB inputs on NVIDIA CUDA use GPU Lanczos resize, crop, and normalization before
encoding. This path retains Pillow's uint8 rounding, model-specific crop
geometry, and the encoder input layout.
It covers Cosmos3 image/video conditioning, Wan TI2V, FLUX.2/Klein reference
images, Qwen-Image-Edit 2509/2511 VAE inputs, and RGB conversion in the shared
image-VAE stage. Small images and unsupported image modes keep the CPU path.
GPU preprocessing uses temporary device buffers and compiles its kernels on first
use. Measure warmed-up end-to-end requests as well as peak memory; faster input
processing does not imply the same speedup for the full generation pipeline.

Set `SGLANG_FORCE_CPU_IMAGE_PREPROCESSING=1` before starting the process to
compare against CPU preprocessing or troubleshoot a numerical issue. This does
not move the learned encoder to CPU. File/image decoding, tokenization, and
model-specific preprocessing outside these paths are unchanged; video readers
stop early where only a prefix is required. GPU hardware codecs are not enabled
by this setting.

## Choose a request quality tier

`--quality` is cumulative: a broader tier never drops an optimization from a
stricter tier.

| Tier | Optimization boundary |
| --- | --- |
| `exact` | The selected deployment's reference execution plus all unconditional bit-exact replacements. Output is bit-identical to the reference path in the same environment |
| `lossless` (default) | Everything in `exact`, plus request-gated DiT/VAE fusions that keep the reference math and the precision of every operand and accumulator, changing only where or in which order the rounding happens. Output matches the reference to rounding error, not bit for bit |
| `high` | Everything in `lossless`, plus model-owned paths that change what is computed -- lower precision, sparsity, or reuse across steps, such as an audited Cache-DiT policy or lower-precision VAE decode |

Bit-identical describes reproducibility, not quality: a `lossless` fast path is
the same mathematical function, and its rounding is no further from the exact
value than the reference's own. On FLUX.1-dev the two tiers differ by 34.5 dB
PSNR, while the same tier differs by 32.5 dB between one GPU and two -- the
tier moves the image less than the parallel layout does, which is why it is
the default. Ask for `exact` when a run has to be byte-for-byte reproducible,
or when bisecting a numerical bug.

`extra-high` is accepted as the former name of `lossless`. Note that
`lossless` itself was the former name of `exact`, and that it is now the
default: a request that passed `quality="lossless"` for bit-identical output
has to pass `quality="exact"`, and a deployment that never set `quality` moves
from the bit-exact path to this one.

A tier may be a no-op when the active model has no eligible path.
Separately configured quantization, attention, or caching options still apply.
See [Fused Kernels](/docs/sglang-diffusion/fused_kernels) for the current
request-gated families and their numerical contracts.

### Library numerics below the tiers

PyTorch enables two approximations by default, underneath the whole tier
system: `torch.backends.cudnn.allow_tf32` truncates fp32 convolution inputs to
10 mantissa bits, and
`torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction` lets a bf16
GEMM accumulate split-K partials below fp32. Both change what is computed, so
by the definitions above they belong to `high`.

They are process-global and a server mixes tiers across concurrent batches, so
they cannot follow a request. The runtime sets both explicitly per worker and
logs the result, instead of inheriting whatever the installed PyTorch defaults
to:

| Flag | Default | Effect of turning it off |
| --- | --- | --- |
| `--allow-cudnn-tf32` | `true` (PyTorch's own default) | fp32 convolutions run on fp32 CUDA cores instead of TF32 tensor cores. Affects the VAE decoders that default to `vae_precision="fp32"` |
| `--allow-bf16-reduced-precision-reduction` | `true` (PyTorch's own default) | bf16 GEMMs accumulate split-K partials at fp32 |

The defaults keep PyTorch's values so that `exact` is no slower than it was
before these flags existed. A deployment that needs the strict contract — fp32
and bf16 math at reference precision throughout — passes both as `false` and
accepts the slower convolutions.

## Output-Preserving / Lossless-Style Levers

These settings should preserve model behavior while changing residency, parallelism, kernels, or scheduling. They are the first choices for production tuning.

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <colgroup>
    <col style={{width: "24%"}} />
    <col style={{width: "30%"}} />
    <col style={{width: "46%"}} />
  </colgroup>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700}}>Lever</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700}}>Use when</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700}}>Docs</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500}}><code>{"--performance-mode"}</code></td>
      <td style={{padding: "9px 12px"}}>You want a safe preset for speed or memory without overriding explicit flags.</td>
      <td style={{padding: "9px 12px"}}><a href="/docs/sglang-diffusion/deployment_cookbook">Deployment and Performance Modes</a></td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500}}>Breakable CUDA graph</td>
      <td style={{padding: "9px 12px"}}>A supported pipeline serves a fixed set of shapes and eager execution is launch-bound.</td>
      <td style={{padding: "9px 12px"}}><a href="/docs/sglang-diffusion/api/cli">CLI reference</a></td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500}}>Offload, FSDP, CFG parallelism</td>
      <td style={{padding: "9px 12px"}}>GPU memory, multi-GPU residency, or CFG branch splitting is the main bottleneck.</td>
      <td style={{padding: "9px 12px"}}><a href="/docs/sglang-diffusion/deployment_cookbook">Deployment and Performance Modes</a></td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500}}>Sequence parallelism</td>
      <td style={{padding: "9px 12px"}}>Long image/video sequences need sequence-level parallelism.</td>
      <td style={{padding: "9px 12px"}}><a href="/docs/sglang-diffusion/ring_sp_performance">Sequence Parallelism</a></td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500}}><code>{"--encoder-parallel"}</code></td>
      <td style={{padding: "9px 12px"}}>Text/image encoding is a visible share of the request and the DiT replica sits idle during it.</td>
      <td style={{padding: "9px 12px"}}><a href="/docs/sglang-diffusion/encoder_parallel">Encoder Parallelism</a></td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500}}>Attention backend</td>
      <td style={{padding: "9px 12px"}}>Kernel choice dominates DiT latency or memory.</td>
      <td style={{padding: "9px 12px"}}><a href="/docs/sglang-diffusion/attention_backends">Attention Backends</a></td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500}}>Fused kernels</td>
      <td style={{padding: "9px 12px"}}>You want to know which elementwise chains are already fused, or to opt into the request-gated set.</td>
      <td style={{padding: "9px 12px"}}><a href="/docs/sglang-diffusion/fused_kernels">Fused Kernels</a></td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500}}>Dynamic batching</td>
      <td style={{padding: "9px 12px"}}>Serving many compatible requests concurrently.</td>
      <td style={{padding: "9px 12px"}}><a href="/docs/sglang-diffusion/dynamic_batching">Inference Batching</a></td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500}}><code>{"--async-output-save"}</code></td>
      <td style={{padding: "9px 12px"}}>Image/video encoding and disk writes leave the GPU idle between queued requests.</td>
      <td style={{padding: "9px 12px"}}><a href="/docs/sglang-diffusion/performance-optimization#asynchronous-output-saving">Asynchronous output saving</a></td>
    </tr>
  </tbody>
</table>

## Asynchronous output saving

Enable `--async-output-save` to overlap output saving with the next request's GPU
work during serving. Frame materialization, image/video encoding, and disk writes
run on a background thread. The flag is disabled by default and does not change
the model's generation settings or the requested output format.

Use it when you have concurrent requests and saving takes a noticeable share of
each request, such as PNG images or large videos from a fast model. A client that
waits for each response before sending the next request has no work to overlap.

### Enable

The feature requires NVIDIA CUDA and the native SGLang backend in monolithic
serving mode. After following [Installation](/docs/sglang-diffusion/installation),
you can start this example on one GPU with the public Hugging Face model
`Tongyi-MAI/Z-Image-Turbo`:

```bash Command
sglang serve \
  --model-path Tongyi-MAI/Z-Image-Turbo \
  --backend sglang \
  --num-gpus 1 \
  --batching-max-size 1 \
  --async-output-save
```

Send concurrent requests using the [OpenAI-compatible API](/docs/sglang-diffusion/api/openai_api).
`--batching-max-size 1` keeps each forward separate while allowing requests to
queue. Grouped and dynamically batched forwards currently keep synchronous output
saving.

### Scope and tradeoffs

- Only the output rank performs asynchronous saving, and only for requests whose
  outputs it encodes: `return_file_paths_only=true` together with
  `save_output=true` or `return_image_bytes=true` (set by `/v1/images`) in the
  sampling parameters.
- Warmup requests, raw-frame responses, other requests with `save_output=false`, and
  requests with `perf_dump_path` set or `SGLANG_DIFFUSION_STAGE_LOGGING=1` keep the
  synchronous path. This includes the frame-return path used by `/rollout/generate`.
- Each reply is sent from the saving thread as soon as its output is saved,
  even while the next request's forward is running. Measure both throughput and
  response latency against the flag disabled.
- Up to two pending finalizations retain request outputs in GPU memory. The
  scheduler waits for capacity before starting another forward; leave memory
  headroom for the pending outputs as well as inference.
- Per-request peak memory metrics can include allocations from the next request.
  Asynchronous finalization skips the usual per-request allocator cache release.

Compare the flag on and off with the same model, output shape, format, and client
concurrency. Keep it disabled when the reply latency or extra memory outweighs
the throughput gain.

## Encoding during VAE decode

Native Wan, H3, and LTX video VAEs can hand completed frames to the shared MP4
encoder within the current request. Unlike `--async-output-save`, this does not
require a second request to obtain a benefit. Eligible single-video, CUDA,
file-path-only requests use this path automatically; raw frames, compilation,
interpolation, upscaling, and custom post-decoding hooks keep the normal path.
LTX's diffusion decoder is not included.

Ordinary VAEs without frame callbacks keep the existing GPU-direct saving path.
Handing over a complete clip cannot overlap encoding with decode, and is not
automatically enabled: it can add overhead to short requests. The shared
`DecodingStage.decode(..., on_frames=...)` supports an explicit complete-clip
hand-off for custom integrations. Custom decoding stages retain their original
path unless they explicitly integrate the encoder, preserving output transforms
and audio muxing. Image, audio, and mesh outputs are not MP4 inputs.

LTX without temporal tiling hands over the complete clip after decode. This
reduces CPU float-frame materialization but does not overlap VAE decoding with
encoding. Existing temporal tiling can emit finalized, blended prefixes while
later tiles decode. This optimization does **not** enable temporal tiling:
changing the tile schedule can change the video.

Keep the same decode, output compression, and x264 preset when measuring.
Include time until the MP4 is fully written, not just the decoding-stage timer.
The encoder bounds queued frames and frame-conversion intermediates, and a
failed encode falls back to normal saving. Model authors can follow the
[frame hand-off contract](/docs/sglang-diffusion/support_new_models#video-encode-hand-off).

## FFmpeg binary for MP4 encoding

MP4 outputs are encoded with the static ffmpeg build bundled with
`imageio-ffmpeg`. SGLang uses this pinned binary on purpose: a different x264
version can change the lossy video pixels, so outputs stay reproducible across
machines. On some CPUs the bundled build is much slower than a recent ffmpeg.
For example, on an aarch64 host (8x RTX 5090, LTX-2.5, 960x544, 121 frames,
`--x264-preset fast`), the bundled ffmpeg 4.2.2 took 1.21 s per video. ffmpeg
6.1.1 from the distribution took 0.42 s with the same arguments. Changing the
x264 preset barely helped the bundled build (1.10 s with `ultrafast`).

If encoding takes a noticeable share of each request, point `imageio-ffmpeg` at
a newer binary before starting the server:

```bash Command
IMAGEIO_FFMPEG_EXE=/usr/bin/ffmpeg sglang serve ...
```

The binary needs `libx264`, which is in most distribution builds. The decoded
frames are unchanged. Only the encoded MP4 can differ from the pinned build. In
the run above, the PSNR between the two encodes was 42 dB or higher and the
file sizes were the same. Leave the variable unset when you compare outputs
byte for byte, as CI does.

## Quality-Tradeoff / Lossy Or Approximate Levers

These techniques can change the denoising path, numerical representation, or generated output. They are useful after you have a baseline and an acceptance criterion for quality.

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <colgroup>
    <col style={{width: "24%"}} />
    <col style={{width: "30%"}} />
    <col style={{width: "46%"}} />
  </colgroup>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700}}>Lever</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700}}>Tradeoff</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700}}>Docs</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500}}>Cache-DiT</td>
      <td style={{padding: "9px 12px"}}>Skips selected DiT block or step computation based on cache decisions.</td>
      <td style={{padding: "9px 12px"}}><a href="/docs/sglang-diffusion/cache_dit">Cache-DiT</a></td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500}}>TeaCache</td>
      <td style={{padding: "9px 12px"}}>Reuses residuals when consecutive denoising steps are similar enough.</td>
      <td style={{padding: "9px 12px"}}><a href="/docs/sglang-diffusion/teacache">TeaCache</a></td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500}}>Spectrum</td>
      <td style={{padding: "9px 12px"}}>Forecasts DiT features to skip selected denoising steps on supported native pipelines.</td>
      <td style={{padding: "9px 12px"}}><a href="/docs/sglang-diffusion/spectrum">Spectrum Acceleration</a></td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500}}>Progressive resolution</td>
      <td style={{padding: "9px 12px"}}>Runs early denoising at lower latent resolution for supported pipelines.</td>
      <td style={{padding: "9px 12px"}}><a href="/docs/sglang-diffusion/progressive_resolution">Progressive Resolution Generation</a></td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500}}>Quantization</td>
      <td style={{padding: "9px 12px"}}>Uses lower-precision transformer weights or activations.</td>
      <td style={{padding: "9px 12px"}}><a href="/docs/sglang-diffusion/quantization">Quantization</a></td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500}}>Per-step precision</td>
      <td style={{padding: "9px 12px"}}>A <code>{"quality=\"high\""}</code> request keeps chosen steps on 16-bit attention or GEMMs and runs the rest quantized.</td>
      <td style={{padding: "9px 12px"}}><a href="/docs/sglang-diffusion/attention_backends#per-step-precision">Per-step precision</a></td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500}}>FP8 Ulysses exchange</td>
      <td style={{padding: "9px 12px"}}>Carries the Ulysses all-to-alls of 16-bit attention in E4M3 (<code>{"ulysses_comm_quantization=\"fp8\""}</code>); pays off on PCIe and between nodes.</td>
      <td style={{padding: "9px 12px"}}><a href="/docs/sglang-diffusion/parallelism#the-ulysses-transport">The Ulysses transport</a></td>
    </tr>
  </tbody>
</table>

## Practical Order

1. Establish a baseline with the target model, resolution, frame count, step count, and GPU type.
2. Select `--performance-mode` and explicit residency or parallelism flags.
3. Compare `quality=exact` with `quality=lossless` to isolate the request-gated fusion set.
4. Compare breakable CUDA graph against eager execution for supported fixed-shape pipelines. Pass every served resolution to `--warmup-resolutions` and confirm capture in the server log. For mixed-quality traffic, use `--warmup-mode server` and [`--bcg-extra-warmup-sampling-params`](/docs/sglang-diffusion/api/cli#model-and-runtime) to warm additional quality levels at those resolutions. Each extra capture costs startup time and GPU memory; requests without a matching graph run eagerly.
5. Tune attention backend and batching for the deployment pattern.
6. Profile if the bottleneck is unclear.
7. Add `quality=high`, caching, progressive resolution, or quantization only after comparing output quality against your acceptance target.

### Warming up media-conditioned attention

Wan-Animate-2 fits the reference image and driving video independently to the requested pixel area. On Hopper, equal and unequal token grids can select different attention kernels. To move first-request tuning into startup, pass local fixtures matching the **two input aspect ratios**, serving resolution, clip length, and quality. The fixtures can be synthetic; use a short video spanning one representative clip.

```shell
--warmup-resolutions 576x1024 \
--warmup-sampling-params '{"image_path":"/data/portrait.png","video_path":"/data/driving.mp4","clip_len":37,"quality":"exact","enable_audio":false}'
```

Other input geometries can still trigger tuning. Measure startup-to-ready, first request, and steady-state latency separately.

## Python garbage collection

Workers collect startup garbage after loading and again after the final warmup,
including compile prewarms. Automatic cyclic GC is deferred during model forward
and output materialization/reply, then restored with its original thresholds.
Reference counting and explicit, memory-critical collections still work;
model objects are not frozen and CUDA allocator caches are not flushed by GC.

With `--async-output-save`, continuous forward/save overlap is drained at a request
boundary after 30 seconds without a GC opportunity. This bounds deferral, not an
individual request's duration. Cyclic garbage can remain alive until execution
finishes, so benchmark sustained traffic and host/device memory as well as P99
latency. GC may still run between protected regions or through an explicit call.

## Per-model tuning starting points

Warmup and breakable CUDA graph (BCG) solve different problems. `--warmup-mode request` runs a warmup copy derived from the first request to prime one-time compilation and caches; it does not remove recurring Python launches from each denoising step. BCG captures supported DiT segments and can reduce that recurring launch overhead for captured shapes. Use the table below as a first experiment, then keep a lever only when profiling confirms that it addresses the active bottleneck.

| Observed bottleneck or constraint | Example models | First experiment | What to verify |
| --- | --- | --- | --- |
| The first execution of a shape pays substantial compilation or cache setup | ERNIE-Image-Turbo, GLM-Image, FastWan / TurboWan family, FLUX.2-klein-4B, LingBot-World, LongLive, Cosmos3, SANA, LongCat-Image-Edit-Turbo | Compare `--warmup-mode request` with `off` | Separate warmup time, first-real-request latency, and warmed steady-state latency. Request-based warmup is primarily a benchmark aid and still consumes time before the first real request completes. |
| A supported fixed-shape pipeline shows recurring host-launch gaps between GPU kernels | GLM-Image, Z-Image-Turbo, Qwen-Image-2512, Ideogram-4, LongCat-Image, LTX-2 / LTX-2.3, SANA-1.5 1.6B, JoyEcho | Compare eager execution with `--enable-breakable-cuda-graph` | Confirm graph capture and replay in the server log, then compare steady-state latency and GPU memory. Pass additional production shapes through `--warmup-resolutions`; without it, BCG captures only the model's default warmup resolution. |
| The model does not fit while both DiT stages are resident | Wan2.2-T2V-A14B, Wan2.2-I2V-A14B, LingBot-Video-MoE | Start with `--dit-layerwise-offload` | Verify peak GPU memory first, then measure the transfer overhead. Add warmup separately if first-run compilation is also material. |
| Dynamic masks, metadata, or image conditions make graph replay ineffective | Qwen-Image-Edit family, FireRed-Image-Edit | Keep eager execution as the baseline | Profile before attempting BCG. Dynamic per-step host work can outweigh graph replay savings, and unsupported pipelines fall back to eager execution. |
| Kernels or collectives already dominate a many-step workload | Qwen-Image, FLUX.1-dev, FLUX.2-dev, LTX-2, Wan2.1 14B, HunyuanVideo, MOVA | Warm the baseline, then profile before enabling another lever | A small host gap limits the benefit available from BCG. Prioritize kernels, attention, parallelism, or residency according to the trace. |
| A one-shot or very few-step workload cannot amortize warmup | FastVideo-FastH3 (8-step) | Start with `--warmup-mode off` | Compare end-to-end latency including warmup. Use request warmup only when intentionally separating cold-start setup from the measured request. |

The example assignments come from single-GPU NVIDIA B300/GB300 profiles and are directional rather than an exhaustive compatibility list. A model can match more than one row as resolution, frame count, step count, parallelism, or GPU type changes; the measured bottleneck takes precedence over the model name.

BCG has a list of validated model and pipeline configurations. On a model outside the list it stays enabled and logs a `[Diffusion BCG] not validated` warning, so compare its output against eager. It captures the default warmup shape automatically. Use `--warmup-resolutions` for additional served resolutions; for video and variable prompt lengths, set `--warmup-num-frames` and `--bcg-text-buckets` to cover the intended workload. Requests that do not match a captured signature fall back to eager execution.

Warmup and BCG do not intentionally trade output quality for speed, but that is not a guarantee of byte-identical output. Different execution paths can introduce numerical differences, and some pipelines customize the scheduler or schedule used by a synthetic warmup request. Before production rollout, compare output hashes when bitwise stability is required, otherwise run the project's quality acceptance check.

Performance results are configuration-dependent. Record the exact checkpoint revision, GPU, precision, resolution, frame count, step count, parallelism, command line, and whether the measurement includes warmup. Re-profile with [Profiling](/docs/sglang-diffusion/profiling) on the target workload rather than transferring a percentage from another model or shape.

## Diagnostics

[Profiling](/docs/sglang-diffusion/profiling) is not an optimization technique by itself. It belongs in the performance workflow because it tells you which stage, kernel, or denoising step is worth optimizing before you change multiple levers.

## References

- [Deployment and Performance Modes](/docs/sglang-diffusion/deployment_cookbook)
- [Attention Backends](/docs/sglang-diffusion/attention_backends)
- [Fused Kernels](/docs/sglang-diffusion/fused_kernels)
- [Sequence Parallelism](/docs/sglang-diffusion/ring_sp_performance)
- [Caching Strategies](/docs/sglang-diffusion/caching-acceleration)
- [Exact conditioning reuse across requests](/docs/sglang-diffusion/caching-acceleration#conditioning-cache)
- [Profiling](/docs/sglang-diffusion/profiling)
