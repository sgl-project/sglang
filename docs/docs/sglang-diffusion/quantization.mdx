---
title: "Quantization"
tag: "approx"
metatags:
    description: "Configure quantized component repositories, component-local online quantization, and Quant-VideoGen causal KV-cache quantization in SGLang-Diffusion."
---

SGLang-Diffusion treats component path selection and quantized checkpoint
materialization as separate capabilities. Every loaded component can use an
independent checkpoint path, but that checkpoint is quantized only when its
selected loader supports the serialized format. Transformer, encoder, and VAE
precision are resolved independently.

## Quick Reference

Choose the option from the source you have, not from the precision name:

| Source or operation | CLI | Result |
| --- | --- | --- |
| Complete component repo/directory | `--component-paths.<component> <source>` | Replaces that component's config and weights. |
| Weight file/directory for an existing component | `--component-weights-paths.<component> <source>` | Keeps the base component config and replaces only its weights. |
| Online quantization of unquantized weights | `--component-quantizations.<component> <method>` | Constructs a supported quantized implementation during load; use `--component-quantization-ignored-layers.<component>` for exclusions. |
| Primary DiT convenience spellings | `--transformer-path`, `--transformer-weights-path`, `--quantization` | Aliases for pipelines with one primary DiT; they remain supported but are not generic component names. |
| Causal KV-cache compression | `--kv-cache-quant` | Quantizes completed runtime cache chunks, not checkpoint weights. |

`--model-path` always selects the base model. The component key must be a real
key from its `model_index.json` or native pipeline registry; examples include
`transformer`, `transformer_2`, `text_encoder`, `video_vae`, and `audio_vae`,
but no one name is universal.

Recommended example for pre-quantized checkpoints:

```bash
sglang generate \
  --model-path black-forest-labs/FLUX.2-dev \
  --component-weights-paths.transformer black-forest-labs/FLUX.2-dev-NVFP4 \
  --prompt "a curious pikachu"
```

For quantized transformers-style transformer component folders:

```bash
sglang generate \
  --model-path /path/to/base-model \
  --component-paths.transformer /path/to/quantized-transformer \
  --prompt "A Logo With Bold Large Text: SGL Diffusion"
```

NOTE: Some model-specific integrations also accept a quantized repo or local
directory directly as `--model-path`, but that is a compatibility path. If a
repo contains multiple candidate checkpoints, select an exact component or
weight source explicitly.

Pre-quantized files are self-describing. Pass one selected file by local path,
`owner/repo/path/file.safetensors`, or direct Hugging Face file URL and do not
add an online quantization option. The
[MiniMax-H3 compatibility table](/cookbook/diffusion/MiniMax/MiniMax-H3#checkpoint-and-adapter-formats)
is the canonical list of H3 component formats and published example sources;
this page defines the backend families and their shared constraints.

## Quantized Component Repositories

Every loaded component can point to an independent repository, but path routing
does not imply that every loader can materialize every quantization format.
SGLang resolves quantized component checkpoints through one of three explicit
paths:

- load through an SGLang quantization implementation;
- delegate a standard component to Transformers or Diffusers;
- fail closed in a native plain-state loader when the format cannot be restored.

| Component path | Quantized checkpoint behavior |
| --- | --- |
| `transformer`, `transformer_2`, `unconditional_transformer`, `audio_dit`, `video_dit` | Uses the SGLang transformer quantization adapters documented below. |
| `text_encoder*`, `image_encoder*` | Prefers a compatible registered native encoder. Otherwise, a standard top-level `quantization_config` recognized by the installed Transformers version is delegated to its `from_pretrained` path; unsupported formats and metadata locations fail closed. |
| `vae`, `video_vae`, `audio_vae` | A standard top-level Diffusers `quantization_config` is delegated to `AutoModel.from_pretrained`. Native-only VAEs and nested/compression metadata fail closed. |
| Library-managed Transformers or Diffusers components | Delegates to the upstream `from_pretrained` path and inherits its format support and validation behavior. The local PE model uses this path; compatible formats remain model-specific. |
| Native auxiliary components that load raw state dicts | Quantized checkpoints are rejected before model construction until that component has a quantized materialization implementation. This includes connectors, duration heads, bridges, diffusion decoders, sound tokenizers, spatial upsamplers, and vocoders. |

`--quantization` is the explicit override for the primary transformer loader;
`--component-quantizations.<component>` expresses the same intent for one
supported component. Pair the latter with
`--component-quantization-ignored-layers.<component>` to keep matching layers
unquantized. Pre-quantized component repositories instead select their format
through their own metadata and the capability of the selected loader. A generic
string override without a matching materialization backend would advertise
support that the component does not have, while a quantized weight file without
matching config metadata cannot be identified or restored generically.

## Quant Families

Here, `quant_family` means a checkpoint and loading family with shared CLI
usage and loader behavior. It is not just the numeric precision or a kernel
backend.

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <colgroup>
    <col style={{width: "16.67%"}} />
    <col style={{width: "16.67%"}} />
    <col style={{width: "16.67%"}} />
    <col style={{width: "16.67%"}} />
    <col style={{width: "16.67%"}} />
    <col style={{width: "16.67%"}} />
  </colgroup>
  <thead>
    <tr>
      <th>quant_family</th>
      <th>checkpoint form</th>
      <th>checkpoint selector</th>
      <th>supported models</th>
      <th>extra dependency</th>
      <th>platform / notes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>fp8</code> / <code>mxfp4</code> (online quantization)</td>
      <td>Unquantized checkpoint (offline via AMD Quark coming soon)</td>
      <td><code>{"--component-quantizations.<component> {fp8,mxfp4}"}</code></td>
      <td>Z-Image-Turbo (validated), others likely work. More support coming soon.</td>
      <td>MXFP4: <code>aiter</code> on ROCm</td>
      <td>MXFP4 requires ROCm and MI350+ (gfx95x). Weights quantized at load time, activations quantized to <code>fp8</code> / <code>mxfp4</code> dynamically.</td>
    </tr>
    <tr>
      <td><code>convrot_int8</code> (online quantization)</td>
      <td>Unquantized BF16/FP16 checkpoint</td>
      <td><code>{"--component-quantizations.<component> convrot_int8"}</code></td>
      <td>MiniMax-H3, Qwen-Image, Qwen-Image-Edit (quality-validated); other BF16 DiTs load but are not quality-validated</td>
      <td>SGLang JIT ops (bundled, need nvcc) or <code>comfy-kitchen</code></td>
      <td>Data-free INT8 ConvRot W8A8 at load time, per layer on the fused JIT-compiled ops (CC 9.0, 10.0, 12.0, 12.1) or on <code>comfy_kitchen.int8_linear</code> (Turing+); <code>SGLANG_DIFFUSION_CONVROT_INT8_BACKEND</code> forces one. Layers whose input dim is not divisible by the group size stay in BF16. TP, LoRA, FSDP and memory notes under ConvRot INT8 below.</td>
    </tr>
    <tr>
      <td><code>fp8</code> (offline quantization)</td>
      <td>Quantized transformer component folder, or safetensors with <code>quantization_config</code> metadata</td>
      <td><code>{"--component-paths.<component>"}</code> or <code>{"--component-weights-paths.<component>"}</code></td>
      <td>Native DiTs whose linear layers support the selected FP8 method; validate quality per model</td>
      <td>None</td>
      <td>Component-folder and single-file flows are both supported</td>
    </tr>
    <tr>
      <td><code>modelopt-fp8</code></td>
      <td>Converted ModelOpt FP8 transformer directory or repo with <code>config.json</code></td>
      <td><code>{"--component-paths.<component>"}</code></td>
      <td>FLUX.1, FLUX.2, Wan2.2, HunyuanVideo, Qwen Image, Qwen Image Edit</td>
      <td>None</td>
      <td>Serialized config stays <code>quant_method=modelopt</code> with <code>quant_algo=FP8</code>; <code>dit_layerwise_offload</code> is supported and <code>dit_cpu_offload</code> stays disabled</td>
    </tr>
    <tr>
      <td><code>auto-round</code> W4A16</td>
      <td>Transformer component repo with a self-describing <code>quantization_config</code> and <code>auto_round:auto_gptq</code> packing</td>
      <td><code>{"--component-paths.<component>"}</code></td>
      <td>Native dense DiTs with compatible component parameter mappings; MiniMax-H3 Diffusers components are supported</td>
      <td>None</td>
      <td>Auto-detected; reuses the SRT GPTQ/Marlin backend. No <code>{"--quantization"}</code> flag is needed; use TP/sequence parallelism rather than FSDP.</td>
    </tr>
    <tr>
      <td><code>modelopt-nvfp4</code></td>
      <td>Mixed transformer directory/repo with <code>config.json</code>, raw or Comfy layer-marked NVFP4 safetensors, or full ModelOpt Diffusers repo</td>
      <td><code>{"--component-paths.<component>"}</code> for component repos; <code>{"--component-weights-paths.<component>"}</code> for raw files; <code>{"--model-path"}</code> for full repos</td>
      <td>FLUX.1, FLUX.2, Wan2.2, Qwen Image, Qwen Image 2512, Qwen Image Edit, Qwen Image Edit 2511, MiniMax-H3</td>
      <td>None</td>
      <td>Mixed override repos keep the base model separate; full Qwen Image exports can be loaded directly as <code>{"--model-path"}</code>; raw exports such as <code>black-forest-labs/FLUX.2-dev-NVFP4</code> use the weights-path flow. Comfy markers select NVFP4 plus INT8 or FP8 companion linears automatically; omit <code>{"--quantization"}</code>.</td>
    </tr>
    <tr>
      <td><code>gguf</code></td>
      <td>One selected GGUF DiT or native encoder file</td>
      <td><code>{"--component-weights-paths.<component>"}</code></td>
      <td>MiniMax-H3 original or pruned FL2VA / Ref2VA DiTs and its Qwen3-VL text encoder; community DiT files for Z-Image-Turbo, FLUX.1-dev, FLUX.2, Qwen-Image (2512, Edit 2511, 2.1), Wan2.1, Wan2.2, HunyuanVideo and LTX-2.3</td>
      <td>None</td>
      <td>CUDA only and auto-detected; supports standard and K-quant GGML types. TP requires aligned GGML blocks; component/layerwise offload is supported and FSDP is not.</td>
    </tr>
    <tr>
      <td><code>comfy-fp8</code></td>
      <td>One selected Comfy safetensors file with per-layer <code>comfy_quant</code> metadata, or an older ComfyUI <code>fp8_scaled</code> / <code>fp8_e4m3fn</code> file (one <code>scale_weight</code> per layer, or none)</td>
      <td><code>{"--component-weights-paths.<component>"}</code></td>
      <td>MiniMax-H3 pruned FL2VA / Ref2VA DiTs; Wan <code>fp8_scaled</code> / <code>fp8_e4m3fn</code> files (Comfy-Org and Kijai layouts)</td>
      <td>None</td>
      <td>CUDA; auto-detected; TP, sequence parallelism, and component/layerwise offload are supported, while FSDP is not. Checkpoint-marked <code>fc2</code> layers retain FP8 storage and use compute-dtype matmul.</td>
    </tr>
    <tr>
      <td><code>comfy-int8-convrot</code></td>
      <td>One selected safetensors file with per-layer <code>int8_tensorwise</code> and ConvRot metadata</td>
      <td><code>{"--component-weights-paths.<component>"}</code></td>
      <td>Native DiTs and encoders whose parameter mappings preserve each marked linear; MiniMax-H3 DiT and Qwen3-VL encoder checkpoints have validated tensor contracts</td>
      <td>SGLang JIT ops (bundled, need nvcc) or <code>comfy-kitchen</code></td>
      <td>CUDA; auto-detected; each layer runs on the JIT-compiled ConvRot ops where they apply (CC 9.0/10.0/12.0/12.1, group size 64 or 256) and on <code>comfy_kitchen.int8_linear</code> otherwise; weight/scale layout is validated before model construction. TP requires every row-parallel input shard to preserve the checkpoint's ConvRot group boundary. The H3 256-group DiT supports TP1/2/4, not TP8; its Qwen3-VL encoder keeps TP8 by replicating only incompatible row projections. Offload is supported; FSDP is not.</td>
    </tr>
    <tr>
      <td><code>mxfp8</code></td>
      <td>Self-describing serialized weights, or BF16/FP16 weights for online quantization</td>
      <td><code>{"--component-weights-paths.<component>"}</code>, or <code>{"--component-quantizations.<component> mxfp8"}</code> online</td>
      <td>Native diffusion linears; mixed MiniMax-H3 checkpoints are selected per layer</td>
      <td>SRT's platform MXFP8 backend</td>
      <td>Serialized metadata is auto-detected. NVIDIA and ROCm reuse SRT's dense MXFP8 kernels; Ascend keeps its native online path. Mixed per-layer checkpoints do not support FSDP.</td>
    </tr>
    <tr>
      <td><code>comfy-w4a8-convrot</code></td>
      <td>Safetensors with serialized <code>asym_w4a8_int8</code> layer metadata and packed weights</td>
      <td><code>{"--component-weights-paths.<component>"}</code></td>
      <td>MiniMax-H3 FL2VA / Ref2VA DiTs and its native Qwen3-VL encoder</td>
      <td><code>comfy-kitchen&gt;=0.2.27</code></td>
      <td>Auto-detected; omit <code>{"--quantization"}</code>. Requires SM80+ and validates packed weights, group/channel scales, and optional codebooks before model construction. Mixed encoder files may keep their embedding tensorwise INT8. TP must preserve ConvRot group boundaries; offload is supported and FSDP is not.</td>
    </tr>
    <tr>
      <td><code>comfy-w4a4-convrot</code></td>
      <td>Safetensors with serialized <code>convrot_w4a4</code> metadata, optionally mixed with <code>int8_tensorwise</code> layers</td>
      <td><code>{"--component-weights-paths.<component>"}</code></td>
      <td>Native DiTs and encoders with matching parameter mappings; MiniMax-H3 FL2VA / Ref2VA DiTs and Qwen3-VL encoder layouts are recognized</td>
      <td><code>comfy-kitchen</code></td>
      <td>Auto-detected; omit <code>{"--quantization"}</code>. Each layer dispatches to its serialized W4A4 or INT8 ConvRot kernel. CUDA requires SM75+; TP must preserve each format's quantization and ConvRot group boundaries. Offload is supported and FSDP is not.</td>
    </tr>
    <tr>
      <td><code>comfy-nvfp4</code></td>
      <td>Safetensors with serialized <code>nvfp4</code> and optional scalar/row-wise <code>int8_tensorwise</code> layer metadata</td>
      <td><code>{"--component-weights-paths.text_encoder"}</code></td>
      <td>MiniMax-H3 native Qwen3-VL encoder</td>
      <td><code>comfy-kitchen</code> for NVFP4 matmul</td>
      <td>Auto-detected; omit explicit quantization. Preserves high-nibble-first weights, swizzled block scales, and optional AWQ input pre-scales. Layers declaring <code>full_precision_matrix_mult</code> use BF16/FP16 compute with packed storage. Other NVFP4 layers use dynamic activation quantization and NVFP4 matmul on NVIDIA SM100+. Companion INT8 embeddings support scalar or per-row scales without expanding the full table.</td>
    </tr>
    <tr>
      <td><code>quanto-int8</code></td>
      <td>One native encoder safetensors file with an embedded Quanto quantization map</td>
      <td><code>{"--component-weights-paths.<component>"}</code></td>
      <td>Native encoders whose mapped linear layers consume every declared qint8 entry; MiniMax-H3's Qwen3-VL encoder is supported</td>
      <td>None</td>
      <td>Auto-detected weight-only qint8 storage. Each active matrix is dequantized to the compute dtype for the ordinary linear operation, so this reduces stored/resident weight memory rather than promising INT8 GEMM speed. TP and offload are supported; FSDP is not.</td>
    </tr>
    <tr>
      <td><code>qvg-kv</code></td>
      <td>Unquantized model with runtime causal KV-cache compression</td>
      <td><code>{"--kv-cache-quant {int4,int2}"}</code></td>
      <td>LingBot World realtime causal path</td>
      <td><code>quant-videogen</code></td>
      <td>CUDA only; compresses completed cache chunks rather than model weights; lossy and disabled by default</td>
    </tr>
    <tr>
      <td><code>nunchaku-svdq</code></td>
      <td>Pre-quantized Nunchaku transformer weights, usually named <code>{"svdq-{int4|fp4}_r{rank}-..."}</code></td>
      <td><code>{"--transformer-weights-path"}</code></td>
      <td>Model-specific support such as Qwen-Image, FLUX, and Z-Image</td>
      <td><code>nunchaku</code></td>
      <td>SGLang can infer precision and rank from the filename and supports both <code>int4</code> and <code>nvfp4</code></td>
    </tr>
    <tr>
      <td><code>msmodelslim</code></td>
      <td>Pre-quantized msmodelslim transformer weights</td>
      <td><code>{"--model-path"}</code></td>
      <td>Wan2.2 family</td>
      <td>None</td>
      <td>Currently only compatible with the Ascend NPU family and supports <code>mxfp8</code>, <code>mxfp4</code>, <code>w8a8</code>, and <code>w4a4</code></td>
    </tr>
  </tbody>
</table>

## Causal KV-Cache Quantization

Quant-VideoGen KV-cache quantization targets long-running autoregressive video
sessions, where the causal self-attention cache can become comparable to the
model weights. It does not change or quantize the checkpoint weights.

See [Realtime and Causal Video Models](./realtime_models) for the session
lifecycle, supported pipelines, and the distinction between realtime and
request-based causal generation.

Install the optional dependency without allowing its stale Torch requirement to
replace SGLang's pinned Torch version, then enable int4 compression when serving
a supported LingBot World realtime pipeline:

```bash
pip install "sglang[diffusion,diffusion-qvg]"
# From the SGLang checkout, with uv installed in PATH:
python scripts/install_quant_videogen.py

sglang serve \
  --model-path robbyant/lingbot-world-fast-diffusers \
  --pipeline-class-name LingBotWorldCausalDMDPipeline \
  --num-gpus 4 \
  --ulysses-degree 4 \
  --kv-cache-quant int4 \
  --dit-cpu-offload false \
  --text-encoder-cpu-offload false
```

### Storage Policy

The current chunk is rewritten at every denoising step, so it remains in BF16.
The newest `--kv-cache-quant-keep-recent` completed chunks also remain in BF16.
Older completed chunks are stable and are packed once with Progressive Residual
Quantization (PRQ); their dense BF16 tensors are then released.

When a transformer layer runs attention, its packed visible chunks are
dequantized and concatenated with the recent BF16 chunks. This creates one
layer's dense attention view at a time instead of keeping dense windows
resident for every transformer layer.

### How PRQ Works

For each K or V vector, PRQ uses k-means to select a centroid, then quantizes
the remaining error:

```text
x = centroid_1 + residual_1
residual_1 = centroid_2 + residual_2
...
x_hat = centroid_1 + centroid_2 + ... + dequantize(low_bit_residual)
```

Each additional stage applies another centroid lookup to the previous stage's
residual. SGLang's default uses one stage, 128 centroids, and an int4 or int2
block-quantized residual. More stages or centroids can reduce reconstruction
error but add codebook storage and packing work.

PRQ is the compression algorithm; selecting older completed chunks is the
runtime storage policy that makes it practical. Stable chunks are compressed
once, while mutable and recent chunks avoid repeated packing and retain higher
precision.

### Quality And Performance

<Warning>
KV-cache quantization is lossy. Disabling it uses the original dense BF16 cache
and is bit-exact with the unmodified path. Enabling int4 or int2 reconstructs an
approximation of K and V, so fixed-seed generated frames are not expected to be
pixel-identical to BF16.
</Warning>

In the initial LingBot measurements, int4 used about 47% of the dense resident
KV-cache memory for a 24-frame window and added about 18% per-chunk latency.
Int2 used about 37% of the dense resident KV-cache memory but introduces more
quantization error. These measurements are configuration-specific; benchmark
memory, latency, temporal consistency, identity stability, and motion quality
on the intended session length. Start with int4 unless capacity requires int2.

The current implementation is limited to the LingBot realtime
sliding-window-and-sink path, including Ulysses sequence sharding. It does not
support LongLive2 pinned sinks, global sinks, or dynamically growing caches.

### Tuning Options

| Option | Default | Effect |
| --- | ---: | --- |
| `--kv-cache-quant {off,int4,int2}` | `off` | Enables QVG KV-cache compression and selects residual precision. |
| `--kv-cache-quant-stages` | `1` | Number of progressive centroid-residual stages. |
| `--kv-cache-quant-centroids` | `128` | Number of k-means centroids per stage. |
| `--kv-cache-quant-block-size` | `64` | Block size used to quantize the final residual. |
| `--kv-cache-quant-iters` | `2` | K-means iterations used while packing a chunk. |
| `--kv-cache-quant-asymmetric` | disabled | Uses asymmetric residual quantization. |
| `--kv-cache-quant-keep-recent` | `1` | Number of newest completed chunks retained in BF16. |
| `--kv-cache-quant-sink {0,1}` | `1` | Whether to quantize completed sink chunks. |
| `--kv-cache-quant-sink-keep` | `0` | Number of leading sink chunks retained in BF16. |

## Online Quantization

This section describes the online methods currently implemented by the
transformer loader. They are useful when a pre-quantized transformer checkpoint
is not available. Encoders, VAEs, and auxiliary components are independent:
their repositories may still carry serialized quantized weights, which are
restored when the selected component loader supports that format.

### FP8 Online Quantization

Apply FP8 quantization to a supported unquantized DiT checkpoint:

```bash
sglang generate \
  --model-path Tongyi-MAI/Z-Image-Turbo \
  --component-quantizations.transformer fp8 \
  --prompt "a beautiful sunset" \
  --save-output
```

For a pipeline whose primary DiT is named `transformer`, the shorter
`--quantization fp8` spelling is equivalent.

MiniMax-H3 supports this path while preserving its required FP32 patch,
timestep, and output projections. See the
[MiniMax-H3 cookbook](/cookbook/diffusion/MiniMax/MiniMax-H3#9-feature-contracts-and-advanced-recipes)
for its distributed serving recipe.

### NVFP4 Online Quantization

`nvfp4` quantizes a BF16/FP16 DiT to NVFP4 W4A4 while it loads, for models
without a published NVFP4 checkpoint. Each eligible linear stores E2M1 weights
with one E4M3 scale per 16 inputs and one FP32 scale per layer, and each call
quantizes its activation the same way before the FlashInfer FP4 GEMM. On
B200/B300 and GB200/GB300 (SM100/SM103) the activation gets one FP32 scale per
token, computed with the quantization in one kernel, and weights are rounded
with the 4-over-6 MSE search, as in SRT's `nvfp4_online`. On RTX PRO 6000
Blackwell, RTX 50 series and DGX Spark (SM12x), whose FP4 GEMMs take one
activation scale, each call uses one scale from the activation's absolute
maximum.

```bash
sglang generate \
  --model-path Wan-AI/Wan2.1-T2V-14B-Diffusers \
  --quantization nvfp4 \
  --prompt "A corgi running along a sunny beach" \
  --save-output
```

NVFP4 is approximate and is only used when selected. These linears keep their
checkpoint precision by default. The quality numbers come from one-step paired
tests on B200: a single denoising step from the same noise and prompt, so the
difference to BF16 is one forward pass's error rather than a diverged sampling
trajectory.

| Kept in BF16 | Why |
| --- | --- |
| Linears outside the repeated transformer blocks: patch, text and timestep embedders, the final norm and projection | They run on a handful of rows or map between latent and hidden space, so quantizing them saves little memory and no time. Quantizing the one such linear Wan2.1 builds cost 1.0 dB. |
| AdaLN modulation projections inside the blocks (`img_mod`, `txt_mod`, `norm1.linear`, `adaLN_modulation`) | Their output scales and shifts every token of the block, so their error is not averaged out the way a token-wise GEMM's is. Quantizing them in Qwen-Image-2512 cost 3.0 dB and 0.10 SSIM, the largest loss of any group. They hold 12.7 GiB of BF16 there; `--quantization fp8` is the smaller option when that matters. |
| The first and last block of each block list | An error in the first block passes through every later block, and the last one feeds the output projection. Keeping them recovered 1.9 dB on Qwen-Image-2512 and 3.0 dB on Wan2.1-T2V-14B for 0.6–1.1 GiB, the most per byte of any group tested; keeping every projection of one kind (all attention outputs, all cross-attention or all MLP layers) recovered at most 2.7 dB while keeping 1.5–6.5 GB more weights in BF16. |
| Linears whose widths are not a multiple of 32 (SM100/SM103) or whose input width is not a multiple of 16 (SM12x) | Kernel alignment |

`--quantization-ignored-layers` keeps additional layers in BF16; each pattern
matches a module path, for example `blocks.0` or `attn2`.

Measured on one B200 with the default exclusions. Times are full requests
without CUDA graphs; peak is the request's PyTorch peak; quality is the
one-step paired PSNR / SSIM against BF16 (8 image or 4 video prompts).

| Model, workload | BF16 | FP8 | NVFP4 | One-step quality, FP8 / NVFP4 |
| --- | --- | --- | --- | --- |
| Wan2.1-T2V-14B, 480x832, 81 frames, 20 steps | 52.0 s, 45.6 GiB | 47.3 s, 24.2 GiB | 45.7 s, 21.2 GiB | 36.7 dB / 32.5 dB (SSIM 0.970 / 0.967) |
| Qwen-Image-2512, 1024x1024, 30 steps | 4.0 s, 57.1 GiB | 4.4 s, 26.6 GiB | 10.6 s, 28.1 GiB | 26.5 dB / 27.8 dB (0.918 / 0.958) |
| Z-Image-Turbo, 1024x1024, 9 steps | 0.51 s, 22.1 GiB | 0.68 s, 9.9 GiB | 0.61 s, 8.5 GiB | 22.6 dB / 17.3 dB (0.881 / 0.757) |

NVFP4 adds about 0.1 ms of host work per linear call, for the activation
quantization and the FlashInfer GEMM dispatch. Long video sequences hide it and
run faster than BF16 and FP8. At 1024x1024 the per-layer GEMMs are shorter
than that, so eager Qwen-Image-2512 is host-bound and slower than BF16; use
NVFP4 there to fit memory, not for speed. Few-step distilled models such as
Z-Image-Turbo lose more quality than FP8 does.

### MXFP4 Online Quantization

MXFP4 provides aggressive 4-bit compression with online quantization. **Note: Requires ROCm and MI350+ (gfx95x) GPU.**

```bash
sglang generate \
  --model-path Tongyi-MAI/Z-Image-Turbo \
  --component-quantizations.transformer mxfp4 \
  --prompt "a beautiful sunset" \
  --save-output
```
**Note:** Requires `aiter` package with MXFP4 kernel support

### ConvRot INT8

`convrot_int8`
is online W8A8 INT8 for DiTs and compatible native encoders:
every linear whose input dim is divisible by the Hadamard group size (256) is
rotated and quantized per output channel after loading a stock BF16 checkpoint
(ConvRot, arXiv:2512.03673; no calibration data). Each forward call runs one
fused op per linear: group-wise Hadamard rotation, dynamic per-row INT8
activation quantization, INT8 GEMM, dequantization and bias add.

Two kernel backends implement the same quantization and consume the same INT8
weights and per-row scales, so the choice is made per layer at load time:

- `jit`: the `convrot_int8` ops in `sglang.kernels.ops.gemm.convrot_int8`,
  compiled by SGLang's JIT for the local GPU on first use (about a minute with
  `nvcc` on the machine; cached under `SGLANG_JIT_CACHE_DIR`, default
  `~/.cache/sglang/jit`, for later runs). CC 9.0 (Hopper), 10.0 (B200, GB200)
  and 12.0 / 12.1 (RTX PRO 6000 Blackwell, RTX 50 series, DGX Spark); group
  size 64, 128, 256 or 512; output width a multiple of 8. CC 10.3 (B300,
  GB300) is refused on purpose: Blackwell Ultra cuts INT8 tensor-core
  throughput to a fraction of its BF16 rate, so use FP8 or NVFP4 there. Linears sharing one input (a block's Q/K/V projections)
  rotate and quantize it once, and the Qwen-Image FFN down-projection folds its
  GELU(tanh) into the rotate kernel; both are bitwise identical to the
  per-linear ops.
- `comfy_kitchen`: `comfy_kitchen.int8_linear` from the optional
  `comfy-kitchen` package (`pip install comfy-kitchen`). Turing and later
  (SM75); group size 16, 64 or 256.

The default `auto` takes `jit` wherever its ops build and run (no CUDA
toolchain, or a failed build, counts as unavailable and is logged) and
`comfy_kitchen` otherwise; loading stops with an install hint if
`comfy-kitchen` is then missing. A layer whose output width is not a multiple
of 8 goes to `comfy_kitchen` when it is installed and stays BF16 otherwise.
`SGLANG_DIFFUSION_CONVROT_INT8_BACKEND=jit` or `=comfy_kitchen` forces one
backend. LoRA adapters run in dynamic mode (they cannot be merged into
rotated INT8 weights); under FSDP `auto` resolves to `comfy_kitchen` and an
explicit `jit` is refused. Serialized Comfy ConvRot INT8 DiTs and native
encoders use `--component-weights-paths.<component>`; they are auto-detected
from per-layer markers, load INT8 weights and row scales directly (omit online
quantization), and follow the same per-layer backend choice.
`--transformer-weights-path` remains the primary-DiT convenience spelling.

```bash
sglang generate \
  --model-path Qwen/Qwen-Image \
  --quantization convrot_int8 \
  --prompt "a beautiful sunset" \
  --save-output
```

```bash
sglang generate \
  --model-path MiniMaxAI/MiniMax-H3 \
  --model-variant fl2va \
  --component-quantizations.transformer convrot_int8 \
  --attention-backend fa \
  --performance-mode memory \
  --layerwise-offload-components dit,text_encoder \
  --dit-offload-prefetch-size 1 \
  --dit-layerwise-resident-layers 0 \
  --enable-torch-compile false \
  --prompt "A cat walking on a sunny beach, gentle waves." \
  --save-output
```

Quantization runs after the model's weight loaders, so MiniMax-H3's grouped
`qkv` reorder is already applied. Layers whose input dim is not divisible by
the group size stay in BF16 instead of failing the load (H3's AdaLN
projections take that path); under TP every row-parallel input shard must also
divide it, or the load stops naming the layer, which
`--quantization-ignored-layers` keeps in BF16. Without offload, loading stages
the BF16 weights on the GPU before quantizing them, so it needs the BF16
checkpoint's worth of free VRAM (38 GiB for Qwen-Image); under layerwise
offload the weights stay on the host and are quantized one layer at a time.
`--quantization-ignored-layers img_mod txt_mod txt_mlp.net.2` keeps the
few-row Qwen-Image GEMMs (AdaLN modulation,
text-stream FFN down-projection) in BF16 at the cost of memory (45.5 GB peak)
for no consistent speed gain, so the default quantizes everything.

Measured against BF16 on GB200 in eager execution with every eligible layer
quantized:

| Model | Backend | Speedup vs BF16 | Peak GPU memory |
| --- | --- | ---: | --- |
| Qwen-Image 1024x1024, 50 steps, CFG 4, 1 GPU | `jit` | 1.19x (1.13x on 2 GPUs, CFG parallel) | 56 -> 37 GB |
| Qwen-Image-Edit 1024x1024, 1 GPU | `jit` | 1.32x | |
| MiniMax-H3 1344x768, 5 s, 50 steps, 1 GPU | `jit` | 1.07x (1.15x on 4 GPUs, Ulysses 4) | 125 -> 107 GiB |
| MiniMax-H3, same | `comfy_kitchen` | 0.86x | 125 -> 107 GiB |

On MiniMax-H3 both backends quantize the same 209 linears and sit in the same
quality class against BF16 over six prompt/seed pairs (video PSNR 23.4 vs 23.8
dB, SSIM 0.80 vs 0.81, audio spectral similarity 0.96 vs 0.97; the same-seed
distance between the two backends equals each one's distance to BF16). Loading
an online-quantized H3 without offload peaks at 115 GiB resident; the
serialized Comfy INT8 checkpoint loads at 96 GiB resident and runs on `jit` at
the same speed.

<Warning>
`convrot_int8` is approximate: same-seed outputs are not bit-exact with BF16 or
between the two backends (both stay within INT8 quantization noise of BF16), so
it is not a consistency ground-truth mode. Quality was validated against BF16 on
MiniMax-H3, Qwen-Image and Qwen-Image-Edit; other DiTs load but are not
quality-validated. Without `convrot_int8` neither backend is loaded and the BF16
path is untouched. See the
[MiniMax-H3 cookbook](/cookbook/diffusion/MiniMax/MiniMax-H3#9-feature-contracts-and-advanced-recipes)
for the 24 GB offload recipe, including why `vae` must stay out of
`--layerwise-offload-components`.
</Warning>

With the `comfy_kitchen` backend, each GEMM is one fused call by default.
`SGLANG_KITCHEN_INT8_MAX_ROWS=N` splits large-M GEMMs (`rows > N` and
`out_features >= SGLANG_KITCHEN_INT8_MIN_SPLIT_N`, default 8192) into N-row
calls, which keeps them on comfy_kitchen's data-parallel CUTLASS config; on
MiniMax-H3 with comfy-kitchen 0.2.37 the extra calls and output copies cost more
than they save.

### Skipping Layers

By default, transformer online quantization quantizes every supported linear
layer in that component. However, `--quantization-ignored-layers` can keep
specific transformer layers in their original precision:

```bash
sglang generate \
  --model-path Tongyi-MAI/Z-Image-Turbo \
  --quantization fp8 \
  --quantization-ignored-layers attention.to_ \
  --prompt "a beautiful sunset" \
  --save-output

sglang generate \
  --model-path Tongyi-MAI/Z-Image-Turbo \
  --quantization mxfp4 \
  --quantization-ignored-layers attention.to_ \
  --prompt "a beautiful sunset" \
  --save-output
```

Each pattern is matched against the full layer prefix (e.g. `layers.0.attention.to_q`). A layer is skipped and left unquantized if its prefix contains any of the given patterns.

### Mixing Formats Per Layer

`--quantization` picks one online format for every linear in the component.
`--quantization-overrides` routes named layers to a different online format, so
most of a transformer can run narrow while the layers that carry the most
quality run wide:

```bash
sglang generate \
  --model-path Wan-AI/Wan2.1-T2V-14B-Diffusers \
  --quantization mxfp4 \
  --quantization-overrides blocks.0=fp8 blocks.1=fp8 '*.ffn.fc_out=fp8' \
  --prompt "a beautiful sunset" \
  --save-output
```

Each entry is `<layer-pattern>=<format>`. A pattern without a glob character is
matched the way `--quantization-ignored-layers` matches, on dotted path
boundaries, so `blocks.1` claims `blocks.1.to_q` but not `blocks.10.to_q`. A
pattern holding `*`, `?` or `[` is matched as a glob against the whole layer
prefix, which is how a rule names a leaf across every block
(`'*.ffn.fc_out=fp8'`).

Some models fuse projections that the checkpoint stores separately, such as
`to_q`, `to_k` and `to_v` into one `to_qkv` layer on Qwen-Image and FLUX.2. A
pattern claims the fused layer when it matches its own name (`attn.to_qkv` or
`'*.attn.to_qkv'`) or every one of its shards (`'*.attn.to_[qkv]'`). A fused
layer takes one format, so a pattern that matches only some of its shards
(`attn.to_q` or `'*.attn.to_q'`) is rejected.

Entries are tried in order and the first match wins, so a specific rule placed
ahead of a broader one overrides it. A layer no rule claims takes the
`--quantization` format, and `--quantization-ignored-layers` outranks every
rule.

Both sides must be formats quantized after load (`fp8`, `mxfp4`,
`convrot_int8`), because a pre-quantized checkpoint fixes each tensor's format
on disk. The resolved plan is logged once per component after the model is
built. It counts the layers each rule claimed, including those the routed
format keeps in BF16 (ignored layers, or layers too small for the format), and
warns about any pattern no layer matched. Malformed entries are rejected when
the arguments are parsed.

## Transformers-managed Quantized Components

Model components that already have a native Transformers loading path delegate
self-describing checkpoints whose standard top-level `quantization_config` is
recognized by the installed Transformers version. Successful loading still
depends on that backend's optional dependencies, platform, and model/checkpoint
compatibility. An available native SGLang implementation remains preferred when
it can restore the same format. For example, replace FLUX's T5 component with
the official BitsAndBytes checkpoint:

```bash Command
sglang serve \
  --model-path black-forest-labs/FLUX.1-dev \
  --component-paths.text_encoder_2 \
    diffusers/FLUX.1-dev-bnb-4bit/text_encoder_2
```

Transformers owns format validation and places the quantized component directly
on its resident device. SGLang rejects component/layerwise offload, FSDP,
nonstandard metadata locations, unsupported upstream formats, and native-only
fallbacks instead of silently changing the checkpoint contract. Diffusion DiT
components declared under the Diffusers library use the separate quantization
backends documented above.

## Validated ModelOpt Checkpoints

This section is the canonical support matrix for the thirteen published
diffusion ModelOpt checkpoints currently wired up in SGLang docs and validation
coverage.

Published checkpoints keep the serialized quantization config as
`quant_method=modelopt`; the FP8 vs NVFP4 split below is a documentation label
derived from `quant_algo`.

Twelve of the thirteen repos live under `lmsys/*`. The FLUX.2 NVFP4 entry keeps
the official `black-forest-labs/FLUX.2-dev-NVFP4` repo.

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <colgroup>
    <col style={{width: "16.67%"}} />
    <col style={{width: "16.67%"}} />
    <col style={{width: "16.67%"}} />
    <col style={{width: "16.67%"}} />
    <col style={{width: "16.67%"}} />
    <col style={{width: "16.67%"}} />
  </colgroup>
  <thead>
    <tr>
      <th>Quant Algo</th>
      <th>Base Model</th>
      <th>Preferred CLI</th>
      <th>HF Repo</th>
      <th>Current Scope</th>
      <th>Notes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>FP8</code></td>
      <td><code>black-forest-labs/FLUX.1-dev</code></td>
      <td><code>{"--transformer-path"}</code></td>
      <td><code>lmsys/flux1-dev-modelopt-fp8-sglang-transformer</code></td>
      <td>single-transformer override, deterministic latent/image comparison, H100 benchmark, torch-profiler trace</td>
      <td>SGLang converter keeps a validated BF16 fallback set for modulation and FF projection layers; use <code>{"--model-id FLUX.1-dev"}</code> for local mirrors</td>
    </tr>
    <tr>
      <td><code>FP8</code></td>
      <td><code>black-forest-labs/FLUX.2-dev</code></td>
      <td><code>{"--transformer-path"}</code></td>
      <td><code>lmsys/flux2-dev-modelopt-fp8-sglang-transformer</code></td>
      <td>single-transformer override load and generation path</td>
      <td>published SGLang-ready transformer override</td>
    </tr>
    <tr>
      <td><code>FP8</code></td>
      <td><code>Wan-AI/Wan2.2-T2V-A14B-Diffusers</code></td>
      <td><code>{"--transformer-path"}</code></td>
      <td><code>lmsys/wan22-t2v-a14b-modelopt-fp8-sglang-transformer</code></td>
      <td>primary <code>transformer</code> quantized, <code>transformer_2</code> kept BF16</td>
      <td>primary-transformer-only path; keep <code>transformer_2</code> on the base checkpoint, and do not describe this as dual-transformer full-model FP8 unless that path is validated separately</td>
    </tr>
    <tr>
      <td><code>FP8</code></td>
      <td><code>hunyuanvideo-community/HunyuanVideo</code></td>
      <td><code>{"--transformer-path"}</code></td>
      <td><code>lmsys/hunyuanvideo-modelopt-fp8-sglang-transformer</code></td>
      <td>single-transformer override, BF16-vs-FP8 video comparison, H100 benchmark, torch-profiler trace</td>
      <td>HunyuanVideo uses different ModelOpt/diffusers and SGLang runtime module names; the converter maps those names before writing FP8 scale tensors and BF16 fallback ignores</td>
    </tr>
    <tr>
      <td><code>FP8</code></td>
      <td><code>Qwen/Qwen-Image</code></td>
      <td><code>{"--transformer-path"}</code></td>
      <td><code>lmsys/qwen-image-modelopt-fp8-sglang-transformer</code></td>
      <td>single-transformer override, BF16-vs-FP8 image comparison, H100 benchmark, torch-profiler trace</td>
      <td>shares the Qwen Image FP8 fallback preset; keep <code>img_in</code>, <code>txt_in</code>, timestep embedder, <code>norm_out.linear</code>, <code>proj_out</code>, <code>img_mod</code>/<code>txt_mod</code>, and <code>img_mlp.net.2</code> in BF16</td>
    </tr>
    <tr>
      <td><code>FP8</code></td>
      <td><code>Qwen/Qwen-Image-Edit-2511</code></td>
      <td><code>{"--transformer-path"}</code></td>
      <td><code>lmsys/qwen-image-edit-modelopt-fp8-sglang-transformer</code></td>
      <td>TI2I edit path, BF16-vs-FP8 image comparison, H100 benchmark</td>
      <td>shares <code>QwenImageTransformer2DModel</code> with Qwen Image and uses the same Qwen Image FP8 fallback preset</td>
    </tr>
    <tr>
      <td><code>NVFP4</code></td>
      <td><code>black-forest-labs/FLUX.1-dev</code></td>
      <td><code>{"--transformer-path"}</code></td>
      <td><code>lmsys/flux1-dev-modelopt-nvfp4-sglang-transformer</code></td>
      <td>mixed BF16+NVFP4 transformer override, correctness validation, 4x RTX 5090 benchmark, torch-profiler trace</td>
      <td>use <code>build_modelopt_nvfp4_transformer.py</code>; validated builder keeps selected FLUX.1 modules in BF16 and sets <code>swap_weight_nibbles=false</code></td>
    </tr>
    <tr>
      <td><code>NVFP4</code></td>
      <td><code>black-forest-labs/FLUX.2-dev</code></td>
      <td><code>{"--transformer-weights-path"}</code></td>
      <td><code>black-forest-labs/FLUX.2-dev-NVFP4</code></td>
      <td>packed-QKV load path</td>
      <td>official raw export repo; validated packed export detection and runtime layout handling</td>
    </tr>
    <tr>
      <td><code>NVFP4</code></td>
      <td><code>Wan-AI/Wan2.2-T2V-A14B-Diffusers</code></td>
      <td><code>{"--transformer-path"}</code></td>
      <td><code>lmsys/wan22-t2v-a14b-modelopt-nvfp4-sglang-transformer</code></td>
      <td>primary <code>transformer</code> quantized with ModelOpt NVFP4, <code>transformer_2</code> kept BF16</td>
      <td>primary-transformer-only path; keep <code>transformer_2</code> on the base checkpoint; the default FP4 GEMM backend is <code>flashinfer_trtllm</code></td>
    </tr>
    <tr>
      <td><code>NVFP4</code></td>
      <td><code>Qwen/Qwen-Image</code></td>
      <td><code>{"--model-path"}</code></td>
      <td><code>lmsys/qwen-image-modelopt-nvfp4-sglang</code></td>
      <td>full ModelOpt NVFP4 Diffusers repo, BF16-vs-NVFP4 B200 image comparison</td>
      <td>full repo loaded directly; exported with ModelOpt PR #1706 SVDQuant NVFP4 (<code>{"--format fp4"}</code>, max calibration, block size 16) and BF16 fallbacks for attention-sensitive modules plus first/last transformer blocks</td>
    </tr>
    <tr>
      <td><code>NVFP4</code></td>
      <td><code>Qwen/Qwen-Image-2512</code></td>
      <td><code>{"--model-path"}</code></td>
      <td><code>lmsys/qwen-image-2512-modelopt-nvfp4-sglang</code></td>
      <td>full ModelOpt NVFP4 Diffusers repo, BF16-vs-NVFP4 B200 image comparison, B200 CI case</td>
      <td>same full-repo loader path as Qwen Image; this is the Qwen Image NVFP4 representative in <code>multimodal-gen-test-1-b200</code></td>
    </tr>
    <tr>
      <td><code>NVFP4</code></td>
      <td><code>Qwen/Qwen-Image-Edit</code></td>
      <td><code>{"--model-path"}</code></td>
      <td><code>lmsys/qwen-image-edit-modelopt-nvfp4-sglang</code></td>
      <td>TI2I edit full ModelOpt NVFP4 Diffusers repo, BF16-vs-NVFP4 B200 image comparison</td>
      <td>full repo loaded directly with normal image-edit inputs; exported with the same ModelOpt PR #1706 NVFP4 recipe</td>
    </tr>
    <tr>
      <td><code>NVFP4</code></td>
      <td><code>Qwen/Qwen-Image-Edit-2511</code></td>
      <td><code>{"--model-path"}</code></td>
      <td><code>lmsys/qwen-image-edit-2511-modelopt-nvfp4-sglang</code></td>
      <td>TI2I edit full ModelOpt NVFP4 Diffusers repo, BF16-vs-NVFP4 B200 image comparison</td>
      <td>full repo loaded directly with normal image-edit inputs; exported with the same ModelOpt PR #1706 NVFP4 recipe</td>
    </tr>
  </tbody>
</table>

These thirteen checkpoints are the intended ModelOpt documentation support
set. The B200 diffusion CI job (`multimodal-gen-test-1-b200`) uses a
representative NVFP4 subset and includes
`lmsys/qwen-image-2512-modelopt-nvfp4-sglang` for Qwen Image coverage.

## LightX2V Qwen-Image FP8 checkpoints

You can load the native LightX2V Qwen-Image rowwise FP8 format without repacking.
The loader detects E4M3 weights and BF16 per-output-channel scales of shape
`[out_features, 1]` when the checkpoint has no quantization declaration. Existing
quantization declarations take precedence. This does not cover every LightX2V
or Qwen-Image FP8 export.

For example, use the merged eight-step
`qwen_image_2512_fp8_e4m3fn_scaled_8steps_v1.0.safetensors` checkpoint with the
base model's text encoder, tokenizer, scheduler, and VAE:

```bash
sglang serve \
  --model-path Qwen/Qwen-Image-2512 \
  --transformer-weights-path /path/to/qwen_image_2512_fp8_e4m3fn_scaled_8steps_v1.0.safetensors \
  --host 127.0.0.1 \
  --port 30000
```

Request eight inference steps for this checkpoint. Its Lightning adapter is
already merged: do not apply the same LoRA again or add an online
`--quantization fp8` override. The format uses the existing rowwise FP8 backend;
the merged checkpoint was validated on NVIDIA H200.

## ModelOpt FP8

### Usage Examples

Converted ModelOpt FP8 transformer repos should be loaded as transformer
component overrides. If the repo or local directory already contains
`config.json`, use `--transformer-path`. Full Diffusers repos such as the
NVIDIA Wan2.2 FP8 checkpoint can be passed directly with `--model-path`.

```bash
sglang generate \
  --model-path black-forest-labs/FLUX.2-dev \
  --transformer-path lmsys/flux2-dev-modelopt-fp8-sglang-transformer \
  --prompt "A Logo With Bold Large Text: SGL Diffusion" \
  --save-output
```

```bash
sglang generate \
  --model-path Wan-AI/Wan2.2-T2V-A14B-Diffusers \
  --transformer-path lmsys/wan22-t2v-a14b-modelopt-fp8-sglang-transformer \
  --prompt "a fox walking through neon rain" \
  --save-output
```

```bash
sglang generate \
  --model-path hunyuanvideo-community/HunyuanVideo \
  --transformer-path lmsys/hunyuanvideo-modelopt-fp8-sglang-transformer \
  --height 544 --width 960 --num-frames 17 \
  --prompt "A cinematic shot of a red sports car driving through rain at night" \
  --save-output
```

```bash
sglang generate \
  --model-path Qwen/Qwen-Image \
  --transformer-path lmsys/qwen-image-modelopt-fp8-sglang-transformer \
  --prompt "A tiny astronaut reading a book under a glass greenhouse" \
  --save-output
```

```bash
sglang generate \
  --model-path Qwen/Qwen-Image-Edit-2511 \
  --transformer-path lmsys/qwen-image-edit-modelopt-fp8-sglang-transformer \
  --image-path /path/to/input.png \
  --prompt "Turn the scene into a warm watercolor illustration" \
  --save-output
```

### Notes

- `--transformer-path` is the primary-DiT convenience spelling for converted
  ModelOpt FP8 component repos or directories that already carry `config.json`.
- If the override repo or local directory contains its own `config.json`,
  SGLang reads the quantization config from that override instead of relying on
  the base model config.
- `--transformer-weights-path` still works when you intentionally point at raw
  weight files or a directory that should be metadata-probed as weights first.
- `dit_layerwise_offload` is supported for ModelOpt FP8 checkpoints.
- `dit_cpu_offload` still stays disabled for ModelOpt FP8 checkpoints.
- The layerwise offload path now preserves the non-contiguous FP8 weight stride
  expected by the runtime FP8 GEMM path.
- On disk, the quantization config stays `quant_method=modelopt` with
  `quant_algo=FP8`; the `modelopt-fp8` label in this document is a support
  family name, not a serialized config key.
- To build the converted checkpoint yourself from a ModelOpt diffusers export,
  use `python -m sglang.multimodal_gen.tools.build_modelopt_fp8_transformer`.

## ModelOpt NVFP4

### Usage Examples

For mixed ModelOpt NVFP4 transformer overrides that already contain
`config.json`, keep the base model and quantized transformer separate and use
`--transformer-path`:

```bash
sglang generate \
  --model-path black-forest-labs/FLUX.1-dev \
  --transformer-path lmsys/flux1-dev-modelopt-nvfp4-sglang-transformer \
  --prompt "A Logo With Bold Large Text: SGL Diffusion" \
  --save-output
```

For raw NVFP4 exports such as the official FLUX.2 release, use
`--transformer-weights-path`:

```bash
sglang generate \
  --model-path black-forest-labs/FLUX.2-dev \
  --transformer-weights-path black-forest-labs/FLUX.2-dev-NVFP4 \
  --prompt "A Logo With Bold Large Text: SGL Diffusion" \
  --save-output
```

SGLang also supports passing the NVFP4 repo or local directory directly as
`--model-path`:

```bash
sglang generate \
  --model-path black-forest-labs/FLUX.2-dev-NVFP4 \
  --prompt "A Logo With Bold Large Text: SGL Diffusion" \
  --save-output
```

For a dual-transformer Wan2.2 export where only the primary `transformer`
was quantized:

```bash
sglang generate \
  --model-path Wan-AI/Wan2.2-T2V-A14B-Diffusers \
  --transformer-path lmsys/wan22-t2v-a14b-modelopt-nvfp4-sglang-transformer \
  --prompt "a fox walking through neon rain" \
  --save-output
```

For full Qwen Image NVFP4 exports, load the published repo directly:

```bash
sglang generate \
  --model-path lmsys/qwen-image-2512-modelopt-nvfp4-sglang \
  --prompt "A tiny astronaut reading a book under a glass greenhouse" \
  --save-output
```

For high-resolution Qwen-Image-family generations on B200, the FlashInfer
CUTLASS FP4 GEMM backend can be faster than the default TensorRT-LLM backend:

```bash
SGLANG_DIFFUSION_FLASHINFER_FP4_GEMM_BACKEND=cutlass \
sglang generate \
  --model-path lmsys/qwen-image-2512-modelopt-nvfp4-sglang \
  --width 2048 --height 2048 \
  --prompt "A tiny astronaut reading a book under a glass greenhouse" \
  --save-output
```

Qwen-Image 2.1 also supports independent NVFP4 DiT and native language-encoder
component directories through `--component-paths.transformer` and
`--component-paths.text_encoder`. Private max-calibrated exports passed B200
generation, editing, transparent RGBA, offload, and TP2 checks. These checks
do not cover arbitrary exports or RTX 5090. See its
[cookbook](/cookbook/diffusion/Qwen-Image/Qwen-Image-2.1#nvfp4-components) for
component-loading instructions and hardware requirements.

### Notes

- Use `--transformer-path` for mixed ModelOpt NVFP4 transformer repos or local
  directories that already include `config.json`.
- Use `--transformer-weights-path` for raw NVFP4 exports, individual
  safetensors files, or repo layouts that should be treated as weights first.
- For dual-transformer pipelines such as `Wan2.2-T2V-A14B-Diffusers`, the
  primary `--transformer-path` override targets only `transformer`. Use a
  per-component override such as `--transformer-2-path` only when you
  intentionally want a non-default `transformer_2`.
- On B200, the diffusion ModelOpt NVFP4 path defaults to FlashInfer
  TensorRT-LLM FP4 GEMM (`flashinfer_trtllm`). On SM120, including RTX 5090,
  the default is `auto`; TensorRT-LLM FP4 GEMM does not support that architecture.
- The published Qwen Image NVFP4 exports keep the `img_mod`/`txt_mod`
  modulation projections and first/last transformer blocks in BF16.
- Qwen-Image NVFP4 does not always improve latency at 1024x1024. On B200, the
  validated ModelOpt exports were faster than BF16 at 2048x2048 with
  `SGLANG_DIFFUSION_FLASHINFER_FP4_GEMM_BACKEND=cutlass`, while 1024x1024
  remained BF16-faster.
- Direct `--model-path` loading is the canonical path for full Qwen Image
  ModelOpt NVFP4 repos and a compatibility path for FLUX.2 NVFP4-style repos
  or local directories.
- If `--transformer-weights-path` is provided explicitly, it takes precedence
  over the compatibility `--model-path` flow.
- For local directories, SGLang first looks for `*-mixed.safetensors`, then
  falls back to loading from the directory.
- To force the diffusion ModelOpt FP4 path onto a different FlashInfer
  backend, set `SGLANG_DIFFUSION_FLASHINFER_FP4_GEMM_BACKEND`. Supported values
  include `flashinfer_cudnn`, `flashinfer_cutlass`, and `flashinfer_trtllm`.
- On disk, the quantization config stays `quant_method=modelopt` with
  `quant_algo=NVFP4`; the `modelopt-nvfp4` label here is again a documentation
  family name rather than a serialized config key.

## ComfyUI FP8 files

ComfyUI distributes many DiTs as one FP8 safetensors file. Files written with
`comfy_quant` metadata are covered by `comfy-fp8` in the table above. Older
files carry no metadata: `fp8_scaled` releases (Comfy-Org's
`wan2.1_t2v_14B_fp8_scaled.safetensors`, Kijai's `*_fp8_e4m3fn_scaled_KJ`) store
one `scale_weight` per layer, and plain `fp8_e4m3fn` files store none. SGLang
recognizes both from the tensor dtypes and names, so no `--quantization` flag is
needed:

```bash
sglang generate \
  --model-path Wan-AI/Wan2.1-T2V-14B-Diffusers \
  --transformer-weights-path \
    Comfy-Org/Wan-2.1/split_files/diffusion_models/wan2.1_t2v_14B_fp8_scaled.safetensors \
  --prompt "A corgi running along a sunny beach" \
  --height 480 --width 832 --num-frames 33 \
  --save-output
```

On 1x RTX PRO 6000 Blackwell, Comfy-Org's Wan2.1 T2V 14B `fp8_scaled` file
(13.3 GiB, 406 FP8 layers) produced 480x832, 33-frame video at 20.1 dB PSNR /
0.78 SSIM against BF16 with the same seed, and Kijai's
`Wan2_1-T2V-14B_fp8_e4m3fn_scaled_KJ` (one-element scales) 17.7 dB / 0.68.
Comfy-Org's `qwen_image_2512_fp8_e4m3fn.safetensors` keeps every tensor in FP8
under the `model.diffusion_model.` prefix; it loads with
`--model-path Qwen/Qwen-Image-2512` at 23.8 dB / 0.88 for a 1024x1024 image.

Linears inside the DiT run the FP8 GEMM with per-tensor weight scales and
dynamic activation scales. Embedders and the final projection, which SGLang
builds unquantized, load as `weight * scale_weight`. `float8_e5m2` files are
rejected; use the e4m3fn release of the same checkpoint.

## GGUF

GGUF loads a community-quantized transformer from a single `.gguf` file while
the rest of the pipeline — VAE, text encoder, scheduler, tokenizer — keeps
loading from the base model.

GGUF primarily reduces checkpoint, host-memory, and resident-weight size. For
example, MiniMax-H3's transformer is 17.5 GiB as Q4_K_M versus 61.7 GiB as
BF16. With full layerwise offload, VAE decode and offload buffers can still
dominate peak GPU memory, but each streamed DiT layer also transfers fewer
bytes.

Packed linears reuse SRT's GGUF type definitions and CUDA dequantization, then
run the native GEMM. SRT's fused MMVQ/MMQ kernels target the low-token LLM
regime and are slower at diffusion sequence lengths. GGUF remains a
capacity-oriented option; latency depends on the quantization type, activation
shape, and placement policy.

Layers the checkpoint stores unquantized (F32/F16/BF16) take the ordinary linear
path rather than the packed one. Their precision is then whatever the model
declares for that layer, exactly as on the safetensors path — a checkpoint
cannot raise a layer above the model's own dtype by storing it wider. For
MiniMax-H3 the two agree: the layers it pins to FP32 are the ones the validated
checkpoint leaves unquantized, and `post_load_weights` fails the load if any of
them ends up narrower.

### Usage

No extra install: `gguf` is already a core SGLang dependency.

`--model-path` stays the base model;
`--component-weights-paths.<component>` takes the GGUF. A local path,
`owner/repo/file.gguf`, or `owner/repo:QUANT_TYPE` all work. The quant-type
shorthand is accepted only when exactly one repository file matches it;
otherwise SGLang lists the candidates and asks for a full path.

```bash
sglang serve \
  --model-path MiniMaxAI/MiniMax-H3 \
  --model-variant fl2va \
  --component-weights-paths.transformer \
    leejet/MiniMax-H3-GGUF/minimax_h3_fl2va-Q4_K_M.gguf \
  --num-gpus 1 \
  --attention-backend fa \
  --performance-mode memory \
  --layerwise-offload-components dit,text_encoder \
  --dit-offload-prefetch-size 1 \
  --dit-layerwise-resident-layers 0 \
  --enable-torch-compile false \
  --port 30010
```

Here `transformer` is H3's registered DiT component name. The
`--transformer-weights-path` alias produces the same result. Note that
`--quantization gguf` is not the selector: the quantization is read from the
file itself, so passing the file is what enables the path.

#### Community GGUF files

Community GGUFs keep the tensor names of the checkpoint they were converted
from: Diffusers names (Qwen-Image, LTX-2), the original repository names (Wan,
HunyuanVideo), BFL names with fused `qkv` projections (FLUX.1, FLUX.2), or
ComfyUI names (Z-Image). SGLang maps each file onto the native DiT before the
model is built, so the same `--model-path` plus
`--transformer-weights-path <file.gguf>` command serves all of them:

```bash
sglang generate \
  --model-path Wan-AI/Wan2.1-T2V-14B-Diffusers \
  --transformer-weights-path city96/Wan2.1-T2V-14B-gguf/wan2.1-t2v-14b-Q4_K_M.gguf \
  --prompt "A corgi running along a sunny beach" \
  --height 480 --width 832 --num-frames 33 \
  --save-output
```

Files that pick a GGML type per tensor (unsloth's dynamic `Q4_K_M`, for
example, mixes Q2_K to Q8_0) load as-is: a fused layer whose shards use
different types keeps every shard packed and dequantizes each with its own
type. A fused BFL projection that the native model keeps as separate layers
(FLUX.1 `qkv`, `linear1`) is split by rows, which preserves the packed blocks.
Layers the native model builds without a quantized method (some embedders and
final projections) are decoded to BF16 at load time.

Two-expert Wan2.2 A14B takes one file per expert:
`--component-weights-paths.transformer <HighNoise.gguf>` and
`--component-weights-paths.transformer_2 <LowNoise.gguf>`.

MiniMax-H3 GGUF checkpoints may use either the original timestep MLP or the
pruned AdaLN curve architecture. Repositories often contain both FL2VA and
Ref2VA files, so use the full Hub file reference instead of an ambiguous
`owner/repo:QUANT_TYPE` selector. The
[H3 compatibility table](/cookbook/diffusion/MiniMax/MiniMax-H3#checkpoint-and-adapter-formats)
links both published layouts without duplicating their commands here.

The pruned architecture keeps its sampled curve and reduced AdaLN projections
in FP32, matching the published checkpoint implementation. This precision
island deliberately bypasses the BF16-only fused modulation kernels.

#### Whether to offload the VAE

Adding `vae` to `--layerwise-offload-components` trades a lot of latency for
some peak VRAM, because the video VAE decoder is re-streamed per decode tile.
Measured on 1× RTX 5090 with this checkpoint, 1344×768 × 107 frames:

| `--layerwise-offload-components` | Peak VRAM | Denoise | VAE decode |
| --- | ---: | ---: | ---: |
| `dit,text_encoder` | 26.3 GiB | 39.0 s | **9.5 s** |
| `dit,text_encoder,vae` | **19.6 GiB** | 39.0 s | 57.2 s |

Denoise is unaffected, and the output is bit-identical either way. Leave the VAE
resident unless the 6.7 GiB matters — on a 24 GB card by this measurement it
does, and the 6× slower decode is the price of fitting.

### Constraints

| Constraint | Reason |
| --- | --- |
| TP shard boundaries must align to GGML blocks | Column-parallel rows shard directly; row-parallel packed columns require each local input partition to contain whole quantization blocks |
| No `--use-fsdp-inference` | FSDP does not preserve the GGUF packed-block layout |
| CUDA only | The reused SRT GGML dequantization kernel currently ships for CUDA |
| Native byte order only | A quantized block embeds its scales, so a non-native file cannot be byte-swapped as a whole |
| No LoRA, and none of the H3 AdaLN cache flags | An adapter cannot be merged into packed blocks, and the AdaLN paths read the transformer's safetensors |
| No `--quantization` | The checkpoint fixes the quantization; the flag would be a second, conflicting selector |

Every constraint above fails at startup with an explanatory error rather than
silently producing wrong output.

Sequence parallelism (`--ulysses-degree` / `--ring-degree`) remains available
because it shards activations rather than packed weights. TP is also available;
startup rejects a degree that cuts a row-parallel matrix inside a GGML block.

### Validated scope

| Model | Checkpoint | Hardware | Result |
| --- | --- | --- | --- |
| MiniMax-H3 `fl2va` | [`leejet/MiniMax-H3-GGUF`](https://huggingface.co/leejet/MiniMax-H3-GGUF) `minimax_h3_fl2va-Q4_K_M.gguf` (17.5 GiB) | 1x RTX 5090 (32 GiB) | t2va 1344x768, 107 frames, video + audio; 19.6-26.3 GiB peak depending on VAE offload |
| MiniMax-H3 `fl2va` | `minimax_h3_fl2va-Q4_K_M.gguf` (17.5 GiB) | 1x H200 (141 GiB) | 2-step t2va 1344x768, 107 frames, H.264 + AAC; 10.13 s and 17.17 GiB peak |
| MiniMax-H3 `fl2va`, pruned AdaLN curve | [`unsloth/MiniMax-H3-GGUF`](https://huggingface.co/unsloth/MiniMax-H3-GGUF) `minimax_h3_fl2va_pruned-Q4_K.gguf` (10.7 GiB loaded DiT) | 1x H200 (141 GiB) | 2-step t2va 1344x768, 107 frames, H.264 + AAC |
| MiniMax-H3 `fl2va`, pruned AdaLN curve | `minimax_h3_fl2va_pruned-Q4_K.gguf` | 1x GB300 (CUDA 13, PyTorch 2.13) | 50-step t2va 1344x768, 107 frames, H.264 + AAC; 105.38 s and 80.88 GB peak |
| MiniMax-H3 `fl2va`, pruned AdaLN curve | `minimax_h3_fl2va_pruned-Q4_K.gguf` | 2x GB300, TP2 (CUDA 13, PyTorch 2.13) | 2-step t2va 1344x768, 107 frames, H.264 + AAC; 7.55 s and 51.90 GB peak per rank |
| Qwen-Image 2.1 | Private native-name Q4_0 exports; DiT 3.91 GiB, encoder 7.03 GiB | 1x B200; separate TP2 check | 1024px/40-step generation, editing, and transparent RGBA; each component and both together; combined offload matched resident pixels |
| Qwen-Image 2.1 | Community ComfyUI-GGUF DiT [`abenzerps/Qwen-Image-2.1-Uncensored-GGUF`](https://huggingface.co/abenzerps/Qwen-Image-2.1-Uncensored-GGUF) `qwen-image-2.1-UC-Q4_K_M.gguf` (4.6 GB) | 1x RTX 5090 (32 GiB) | 1024px/40-step text-to-image; 8.25 GB peak vs 17.0 GB for the BF16 DiT, 0.47 vs 0.43-0.48 s/step |

The most downloaded community file for each model below was checked on 1x RTX
PRO 6000 Blackwell (SM 12.0, the RTX 5090 architecture). Peak is the request's
PyTorch reserved peak; quality is PSNR / SSIM against the BF16 output with the
same prompt and seed. The BF16 references of the larger models ran with DiT
layerwise offload to stay within a 30 GB budget, while every GGUF run kept the
DiT resident.

| Model | Community file | Workload | Peak (GGUF) | PSNR / SSIM vs BF16 |
| --- | --- | --- | ---: | --- |
| Z-Image-Turbo | [`unsloth/Z-Image-Turbo-GGUF`](https://huggingface.co/unsloth/Z-Image-Turbo-GGUF) `Q4_K_M` (3.6 GiB, ComfyUI names) | 1024px, 9 steps | 8.0 GB (BF16 22.3 GB) | 19.9 dB / 0.78 |
| FLUX.2 [klein] 4B | [`unsloth/FLUX.2-klein-4B-GGUF`](https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF) `Q4_K_M` (2.4 GiB, BFL names) | 1024px | 5.0 GB (BF16 18.0 GB) | 20.8 dB / 0.81 |
| FLUX.2-dev | [`unsloth/FLUX.2-dev-GGUF`](https://huggingface.co/unsloth/FLUX.2-dev-GGUF) `Q4_K_M` (18.6 GiB, BFL names) | 1024px, 28 steps | 25.8 GB | 25.4 dB / 0.92 |
| FLUX.1-dev | [`city96/FLUX.1-dev-gguf`](https://huggingface.co/city96/FLUX.1-dev-gguf) `Q4_K_S` (6.8 GiB, BFL names) | 1024px | 17.4 GB | 22.3 dB / 0.81 |
| Qwen-Image-2512 | [`unsloth/Qwen-Image-2512-GGUF`](https://huggingface.co/unsloth/Qwen-Image-2512-GGUF) `Q4_K_M` (12.4 GiB, Q2_K–Q8_0 mix) | 1024px | 20.9 GB | 29.6 dB / 0.96 |
| Qwen-Image-Edit-2511 | [`unsloth/Qwen-Image-Edit-2511-GGUF`](https://huggingface.co/unsloth/Qwen-Image-Edit-2511-GGUF) `Q4_K_M` (12.0 GiB) | 1024px edit | 18.9 GB | 26.2 dB / 0.96 |
| Wan2.2-TI2V-5B | [`QuantStack/Wan2.2-TI2V-5B-GGUF`](https://huggingface.co/QuantStack/Wan2.2-TI2V-5B-GGUF) `Q4_K_M` (3.2 GiB, Wan names) | 480x832, 33 frames | 14.0 GB (BF16 14.0 GB) | 20.1 dB / 0.83 |
| Wan2.2-T2V-A14B | [`QuantStack/Wan2.2-T2V-A14B-GGUF`](https://huggingface.co/QuantStack/Wan2.2-T2V-A14B-GGUF) `HighNoise` + `LowNoise` `Q4_K_M` (9.0 GiB each) | 480x832, 33 frames | 15.0 GB | 24.7 dB / 0.75 |
| Wan2.1-T2V-14B | [`city96/Wan2.1-T2V-14B-gguf`](https://huggingface.co/city96/Wan2.1-T2V-14B-gguf) `Q4_K_M` (9.4 GiB, Wan names) | 480x832, 33 frames | 14.5 GB | 19.7 dB / 0.75 |
| HunyuanVideo | [`city96/HunyuanVideo-gguf`](https://huggingface.co/city96/HunyuanVideo-gguf) `Q4_K_M` (7.3 GiB, original names) | 480x832, 33 frames | 18.1 GB | 27.3 dB / 0.93 |
| LTX-2.3 | [`unsloth/LTX-2.3-GGUF`](https://huggingface.co/unsloth/LTX-2.3-GGUF) `ltx-2.3-22b-dev-Q4_K_M` (13.3 GiB, Diffusers names) | 480x832, 33 frames, 20 steps | 26.8 GB (BF16 36.8 GB with DiT offload) | 21.1 dB / 0.77 |

Every unsloth Z-Image-Turbo level loads and runs, from `Q2_K` (2.2 GiB, 6.5 GB
peak, 13.7 dB) to `Q8_0` (6.9 GiB, 11.0 GB peak, 28.2 dB). For each GGML type in
these files (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1), the CUDA
dequantization matches gguf-py on real tensors within 1e-3 relative, the FP16
rounding of the kernel.

The unpruned MiniMax-H3 DiT loads at 17.5 GiB against 61.7 GiB for the BF16 checkpoint. Weight
fidelity was checked tensor-by-tensor against the BF16 reference: cosine
1.00000 for the F32/BF16 tensors and 0.9973 for Q4_K/Q4_0.

The MiniMax-H3 measurements do not validate other quantization types, the
`ref2va` partition, or a BF16-vs-GGUF output comparison.

Qwen-Image 2.1's Q4_0 exports use the base component configs and native tensor
names. Its [cookbook](/cookbook/diffusion/Qwen-Image/Qwen-Image-2.1#gguf-components)
describes how to load compatible component files and choose precision settings.
These private exports establish loading
and execution compatibility, not general output quality or compatibility with
other GGUF exports.

## Nunchaku (SVDQuant)

### Install

Install the runtime dependency first:

```bash
pip install nunchaku
```

For platform-specific installation methods and troubleshooting, see the
[Nunchaku installation guide](https://nunchaku.tech/docs/nunchaku/installation/installation.html).

### File Naming and Auto-Detection

For Nunchaku checkpoints, `--model-path` should still point to the original
base model, while `--transformer-weights-path` points to the quantized
transformer weights.

If the basename of `--transformer-weights-path` contains the pattern
`svdq-(int4|fp4)_r{rank}`, SGLang will automatically:
- enable SVDQuant
- infer `--quantization-precision`
- infer `--quantization-rank`

Examples:

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <colgroup>
    <col style={{width: "25%"}} />
    <col style={{width: "25%"}} />
    <col style={{width: "25%"}} />
    <col style={{width: "25%"}} />
  </colgroup>
  <thead>
    <tr>
      <th>checkpoint name fragment</th>
      <th>inferred precision</th>
      <th>inferred rank</th>
      <th>notes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>svdq-int4_r32</code></td>
      <td><code>int4</code></td>
      <td><code>32</code></td>
      <td>Standard INT4 checkpoint</td>
    </tr>
    <tr>
      <td><code>svdq-int4_r128</code></td>
      <td><code>int4</code></td>
      <td><code>128</code></td>
      <td>Higher-quality INT4 checkpoint</td>
    </tr>
    <tr>
      <td><code>svdq-fp4_r32</code></td>
      <td><code>nvfp4</code></td>
      <td><code>32</code></td>
      <td><code>fp4</code> in the filename maps to CLI value <code>nvfp4</code></td>
    </tr>
    <tr>
      <td><code>svdq-fp4_r128</code></td>
      <td><code>nvfp4</code></td>
      <td><code>128</code></td>
      <td>Higher-quality NVFP4 checkpoint</td>
    </tr>
  </tbody>
</table>

Common filenames:

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <colgroup>
    <col style={{width: "25%"}} />
    <col style={{width: "25%"}} />
    <col style={{width: "25%"}} />
    <col style={{width: "25%"}} />
  </colgroup>
  <thead>
    <tr>
      <th>filename</th>
      <th>precision</th>
      <th>rank</th>
      <th>typical use</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>svdq-int4_r32-qwen-image.safetensors</code></td>
      <td><code>int4</code></td>
      <td><code>32</code></td>
      <td>Balanced default</td>
    </tr>
    <tr>
      <td><code>svdq-int4_r128-qwen-image.safetensors</code></td>
      <td><code>int4</code></td>
      <td><code>128</code></td>
      <td>Quality-focused</td>
    </tr>
    <tr>
      <td><code>svdq-fp4_r32-qwen-image.safetensors</code></td>
      <td><code>nvfp4</code></td>
      <td><code>32</code></td>
      <td>RTX 50-series / NVFP4 path</td>
    </tr>
    <tr>
      <td><code>svdq-fp4_r128-qwen-image.safetensors</code></td>
      <td><code>nvfp4</code></td>
      <td><code>128</code></td>
      <td>Quality-focused NVFP4</td>
    </tr>
    <tr>
      <td><code>svdq-int4_r32-qwen-image-lightningv1.0-4steps.safetensors</code></td>
      <td><code>int4</code></td>
      <td><code>32</code></td>
      <td>Lightning 4-step</td>
    </tr>
    <tr>
      <td><code>svdq-int4_r128-qwen-image-lightningv1.1-8steps.safetensors</code></td>
      <td><code>int4</code></td>
      <td><code>128</code></td>
      <td>Lightning 8-step</td>
    </tr>
  </tbody>
</table>

If your checkpoint name does not follow this convention, pass
`--enable-svdquant`, `--quantization-precision`, and `--quantization-rank`
explicitly.

### Usage Examples

Recommended auto-detected flow:

```bash
sglang generate \
  --model-path Qwen/Qwen-Image \
  --transformer-weights-path /path/to/svdq-int4_r32-qwen-image.safetensors \
  --prompt "a beautiful sunset" \
  --save-output
```

Manual override when the filename does not encode the quant settings:

```bash
sglang generate \
  --model-path Qwen/Qwen-Image \
  --transformer-weights-path /path/to/custom_nunchaku_checkpoint.safetensors \
  --enable-svdquant \
  --quantization-precision int4 \
  --quantization-rank 128 \
  --prompt "a beautiful sunset" \
  --save-output
```

### Notes

- `--transformer-weights-path` is the primary-DiT convenience spelling used by
  Nunchaku examples. Older config names such as `quantized_model_path` are
  treated as compatibility aliases.
- Auto-detection only happens when the checkpoint basename matches
  `svdq-(int4|fp4)_r{rank}`.
- The CLI values are `int4` and `nvfp4`. In filenames, the NVFP4 variant is
  written as `fp4`.
- Lightning checkpoints usually expect matching `--num-inference-steps`, such
  as `4` or `8`.
- Current runtime validation only allows Nunchaku on NVIDIA CUDA Ampere (SM8x)
  or SM12x GPUs. Hopper (SM90) is currently rejected.

## [ModelSlim](https://gitcode.com/Ascend/msmodelslim)
MindStudio-ModelSlim (msModelSlim) is a model offline quantization compression tool launched by MindStudio and optimized for Ascend hardware.

- **Installation**

    ```bash
    # Clone repo and install msmodelslim:
    git clone https://gitcode.com/Ascend/msmodelslim.git
    cd msmodelslim
    bash install.sh
    ```

- **Multimodal_sd quantization**

    Download the original floating-point weights of the large model. Taking Wan2.2-T2V-A14B as an example, you can go to [Wan2.2-T2V-A14B](https://modelscope.cn/models/Wan-AI/Wan2.2-T2V-A14B) to obtain the original model weights. Then install other dependencies (related to the model, refer to the modelscope model card).
    > Note: You can find pre-quantized validated models on [modelscope/Eco-Tech](https://modelscope.cn/models/Eco-Tech).

  Run quantization using one-click quantization (recommended):

  ```bash
  msmodelslim quant \
    --model_path /path/to/wan2_2_float_weights \
    --save_path /path/to/wan2_2_quantized_weights \
    --device npu \
    --model_type Wan2_2 \
    --quant_type w8a8 \
    --trust_remote_code True
  ```

  For more detailed examples of quantization of models, as well as information about their support, see the [examples](https://gitcode.com/Ascend/msmodelslim/blob/master/example/multimodal_sd/README.md) section in ModelSLim repo.

  > Note: SGLang does not support quantized embeddings, please disable this option when quantizing using msmodelslim.

- **Auto-Detection and different formats**

    For msmodelslim checkpoints, it's enough to specify only ```--model-path```, the detection of quantization occurs automatically for each layer using parsing of      `quant_model_description.json` config.

    In the case of `Wan2.2` only `Diffusers` weights storage format are supported, whereas modelslim saves the quantized model in the original `Wan2.2` format.
    For conversion, use the one-step `wan_repack.py` script:

    ```bash
    python wan_repack.py \
      --model-type Wan2.2-TI2V-5B \
      --original-model-path {path_to_original_diffusers_model} \
      --quant-path {path_to_quantized_model} \
      --output-path {path_to_converted_model}
    ```

    Supported `--model-type` values: `Wan2.2-TI2V-5B` (single-transformer), `Wan2.2-T2V-A14B` and `Wan2.2-I2V-A14B` (Cascade dual-transformer).
    The script automatically handles: copying the base model, converting quantized weights to Diffusers format, and restoring `config.json`.

- **Usage Example**

    With auto-detected flow:

    ```bash
    sglang generate \
      --model-path Eco-Tech/Wan2.2-T2V-A14B-Diffusers-w8a8 \
      --prompt "a beautiful sunset" \
      --save-output
    ```

- **Available Quantization Methods**:
    - [x]  ```W4A4_DYNAMIC``` linear with online quantization of activations
    - [x]  ```W8A8``` linear with offline quantization of activations
    - [x]  ```W8A8_DYNAMIC``` linear with online quantization of activations
    - [x]  ```W8A8_MXFP8``` linear with offline quantization (msmodelslim pre-quantized weights)
    - [x]  ```mxfp8``` linear with online quantization (`--quantization mxfp8`)
    - [x]  ```W4A4_MXFP4``` / ```W4A4_MXFP4_DUALSCALE``` linear with offline quantization (msmodelslim pre-quantized weights)
    - [x]  ```mxfp4_npu``` linear with online quantization (`--quantization mxfp4_npu`)

## MXFP8 Quantization

Self-describing serialized MXFP8 transformers are inferred from their
checkpoint metadata. For online MXFP8 quantization, load the original
FP16/BF16 model and add `--quantization mxfp8`. NVIDIA and ROCm reuse SRT's
dense MXFP8 implementation; Ascend uses `npu_dynamic_mx_quant` and
`npu_quant_matmul` with a block size of 32.

```bash
sglang generate \
  --model-path Wan-AI/Wan2.2-T2V-A14B-Diffusers \
  --quantization mxfp8 \
  --prompt "a fox walking through neon rain" \
  --save-output
```

The selected SRT backend must provide an MXFP8 kernel on NVIDIA or ROCm. On
Ascend, the hardware requirement remains 950PR/DT Series or newer;
`npu_dynamic_mx_quant` is not available on A2/A3 Series.

## MXFP8 Offline Quantization (msmodelslim)

Pre-quantized MXFP8 weights exported by msmodelslim are auto-detected via `quant_model_description.json`
(`W8A8_MXFP8` scheme). Use `wan_repack.py` to convert the quantized weights to Diffusers format,
then load the converted model with `--model-path`:

```bash
sglang generate \
  --model-path Eco-Tech/Wan2.2-T2V-A14B-Diffusers-mxfp8 \
  --prompt "a beautiful sunset" \
  --save-output
```

## MXFP4 Online Quantization

For online MXFP4 quantization on Ascend NPU, load the original FP16/BF16 model and add
`--quantization mxfp4_npu`. The `mxfp4_npu` key is used for Ascend because `mxfp4`
is reserved for the ROCm/aiter backend.

Weights are quantized at load time via `npu_dynamic_dual_level_mx_quant`, and activations
are quantized per-token during inference before `npu_dual_level_quant_matmul`. MXFP4 uses
dual-level block scales with an L1 block size of 32 and an L0 block size of 512.

```bash
sglang generate \
  --model-path Wan-AI/Wan2.2-T2V-A14B-Diffusers \
  --quantization mxfp4_npu \
  --prompt "a fox walking through neon rain" \
  --save-output
```

> **Hardware requirement:** Ascend 950PR/DT Series or newer. `npu_dynamic_dual_level_mx_quant`
> and `npu_dual_level_quant_matmul` are not available on A2/A3 Series.
>
> **Note:** Online MXFP4 weight quantization is experimental. The offline msmodelslim
> flow uses pre-quantized weights and may produce different numerical results.

## MXFP4 Offline Quantization (msmodelslim)

Pre-quantized MXFP4 weights exported by msmodelslim are auto-detected via
`quant_model_description.json` (`W4A4_MXFP4` / `W4A4_MXFP4_DUALSCALE` scheme).
Use `wan_repack.py` to convert the quantized weights to Diffusers format, then load
the converted model with `--model-path`:

```bash
sglang generate \
  --model-path {path_to_converted_mxfp4_model} \
  --prompt "a beautiful sunset" \
  --save-output
```

The offline MXFP4 checkpoint stores weights in an FP8 container and includes dual-level
scales (`weight_scale`, `weight_dual_scale`). If exported with smooth quantization,
`mul_scale` is loaded and applied before activation quantization to keep activations
aligned with the calibrated weights.
