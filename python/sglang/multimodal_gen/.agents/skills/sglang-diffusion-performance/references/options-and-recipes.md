# SGLang Diffusion Performance Options and Recipes

Full option tables and baseline recipes for `sglang-diffusion-performance`. Always start from the model's page under `docs/cookbook/diffusion/` first.

## Section 1: Output-Preserving Options

Deployment choices intended to preserve output quality (separate from request `--quality`). Some paths (notably `torch.compile`) can introduce small floating-point drift; validate on your target model when numerical parity matters.

| Option | CLI Flag / Env Var | What It Does | Speedup | Limitations / Notes |
|---|---|---|---|---|
| **Performance Mode** | `--performance-mode auto\|speed\|memory\|manual` (`--mode` alias) | Applies model-aware residency, FSDP/CFG, and compile defaults without overriding explicit flags (`auto` safe default; `speed` GPU residency; `memory` offload; `manual` explicit). | Fastest way to establish a baseline | `speed` may OOM and enables `torch.compile` only when allowed by model config. Explicit flags win. Use `manual` for controlled A/B benchmarks. |
| **torch.compile** | `--enable-torch-compile` | Applies `torch.compile` to the DiT forward pass (measured comparator, not assumed upgrade). | Model- and shape-dependent | First request is slow; some models time out or drift numerically. Keep eager as ground truth, use a warmup watchdog, and validate. |
| **Breakable CUDA Graph** | `--enable-breakable-cuda-graph`, `--warmup-resolutions <WxH...>`, `--bcg-text-buckets ...` | Captures fixed-resolution DiT segments around eager attention/collectives. | Largest when launch-bound (small models, short sequences); none when GPU-saturated | Mutually exclusive with `torch.compile` and Cache-DiT (BCG takes priority). Default resolution is captured automatically; declare extra production resolutions. Validated models live in `BCG_VALIDATED_CHECKPOINTS` (`runtime/server_args/server_args.py`). Valid runs must log `[Diffusion BCG] captured` with no disable/failure/signature miss. `--warmup-resolutions` covers `WxH` only; video frame/conditioning mismatches fall back to eager. |
| **Warmup** | `--warmup-mode off\|request\|server` | `server` warms at startup with a synthetic request; `request` warms on first real request (benchmark aid for `sglang generate`); `off` skips warmup unless warmup shape flags are set. | Removes first-request latency spike | `sglang serve` defaults to `server`; `--enable-torch-compile` and monolithic BCG serving select `server`. Read the line ending with `(with warmup excluded)`. |
| **Warmup Shapes** | `--warmup-resolutions 256x256 720x720`, `--warmup-num-frames N`, `--warmup-sampling-params <json>` | Warms the listed resolutions (and video frame count) instead of only the model default. | Faster first request per shape | Adds startup time per shape. Under BCG only warmed shapes capture at the warmup request's `quality` (`lossless` by default); other shapes/levels run eager. |
| **Multi-GPU (SP)** | `--num-gpus N --ulysses-degree N` | Sequence parallelism across GPUs (shards tokens, not frames). | Near-linear scaling with N GPUs | Requires NCCL; `ulysses_degree * ring_degree = sp_degree`. For Wan2.2 video, benchmark pure Ulysses before mixed Ulysses/Ring. |
| **Cross-node SP** | `--nnodes`, `--node-rank`, `--dist-init-addr` with total `--num-gpus` | Node-local Ulysses + cross-node Ring across multiple hosts. | Capacity and long-sequence scaling | Prefer Ulysses intra-node and Ring inter-node. Use `--encoder-parallel replicate` today and verify Ring admission and determinism (MiniMax-H3 is the end-to-end validated recipe). |
| **CFG Parallel** | `--enable-cfg-parallel` | Runs conditional and unconditional CFG branches in parallel across GPUs. | Often faster than pure SP for CFG models | Requires `num_gpus >= 2`; halves Ulysses group size (e.g. 8 GPU -> two 4-GPU groups); CFG models only. Benchmark against pure Ulysses on your topology. |
| **Layerwise Offload** | `--dit-layerwise-offload` | Async layer-by-layer H2D prefetch overlapped with compute (~2 DiT layers resident on GPU). | Saves VRAM; near-zero speed cost when copy hides behind compute | Compatible with Cache-DiT (skipped blocks are not streamed). For image models or high-parallel setups with small per-GPU compute, copy may not hide and can slow down. |
| **Offload Prefetch Size** | `--dit-offload-prefetch-size F` | Layers to prefetch ahead: `0.0` = 1 layer (min VRAM), `0.1` = 10% of layers, `>= 1` = absolute count. | Tune when default offload has copy interference | Values `>= 0.5` approach no-offload VRAM with worse speed. Sweep on target setup; disable offload when VRAM allows and latency dominates. |
| **FSDP Inference** | `--use-fsdp-inference` | Shards model weights across GPUs via PyTorch FSDP with prefetch. | Reduces per-GPU VRAM | Mutually exclusive with `--dit-layerwise-offload`; more overhead than SP on high-bandwidth interconnects. |
| **CPU Offload (components)** | `--text-encoder-cpu-offload`, `--image-encoder-cpu-offload`, `--vae-cpu-offload`, `--dit-cpu-offload` | Offloads pipeline components to CPU when idle. | Reduces peak VRAM | Adds H2D latency. Check post-request `Components that can remain on GPU` hint to disable unneeded offload flags. |
| **Pin CPU Memory** | `--pin-cpu-memory` | Page-locked host memory for CPU offload transfers. | Faster H2D transfers | Higher host RAM usage; enabled by default (disable only as CUDA error workaround). |
| **Attention Backend (exact)** | `--attention-backend fa` | Exact native kernel: `fa` (FlashAttention 2/3/4 alias) or `torch_sdpa`. | FA usually faster on long sequences | FA requires Ampere+ GPU. For `--backend diffusers`, backend names differ -- see `docs/docs/sglang-diffusion/attention_backends.mdx`. |
| **Parallel Folding** | *(automatic when SP > 1)* | Reuses SP process group as TP for the T5 text encoder. | Faster T5 text encoding on multi-GPU | Automatic for T5-based pipelines. |

`--component-residency COMPONENT=MODE` sets the same placements per component in one flag (see "Component Residency" in `docs/docs/sglang-diffusion/api/cli.mdx`).

## Section 2: Approximate Options

These options trade output quality for speed or VRAM savings. Results differ from the baseline.

| Option | CLI Flag / Env Var | What It Does | Speedup | Quality Impact / Limitations |
|---|---|---|---|---|
| **Request Quality Fast Paths** | `--quality {exact,lossless,high}` (`lossless` default) | `lossless` mounts request-gated DiT/VAE fusions; `high` adds model-owned approximate paths (Cache-DiT, lower-precision decode). | Model- and shape-specific | Per-model support (may be no-op). Use `exact` as A/B ground truth, then compare `lossless` before `high`. Report aggregate and worst-frame SSIM/PSNR (defaults: 0.95/28 dB images, 0.92/24 dB video). Separate from `--output-quality` (file compression). |
| **Approximate Attention** | Server-wide: `--attention-backend sage_attn\|sage_attn_3\|sliding_tile_attn\|video_sparse_attn\|sparse_video_gen_2_attn\|vmoba_attn\|sla_attn\|sage_sla_attn`. Per-request (dense only): `--attention-backend-override fa\|torch_sdpa\|sage_attn\|sage_attn_3` | Replaces exact attention with quantized Q*K (`sage_attn`) or sparse/tile-skipping patterns. | ~1.5-2x on attention | Per-request override is rejected under BCG, `torch.compile`, sparse server backends, or non-ring-capable targets with ring parallelism. Sparse backends are video-specific and server-level only (may need `--attention-backend-config mask_strategy_file_path=...`). |
| **Cache-DiT** | Native: `--enable-cache-dit true\|false` + `--cache-dit-params <json>` (server defaults: `SGLANG_CACHE_DIT_ENABLED` / `SGLANG_CACHE_DIT_*`). Diffusers: `--backend diffusers --cache-dit-config <yaml\|json>` | Caches intermediate residuals across denoising steps (DBCache, TaylorSeer, optional SCM). | ~1.5-2x on supported models | Compatible with `--dit-layerwise-offload` (skipped blocks not streamed; first block after skip may sync-load). Models with full-stack prepasses (e.g. AdaLN prepass) must disable the prepass while caching. Never pass `--cache-dit-config` for native tuning. |
| **CFG Gating** | Per-request `--cfg-gate-step 0.5` (server default: `SGLANG_DIFFUSION_CFG_GATE_STEP`, 1.0 = off) | After the given step fraction, reuses cached cond-uncond residual instead of running the unconditional branch. | Up to ~2x on gated tail | Lossy; no-op without CFG or with `--enable-cfg-parallel`. Lower values gate earlier and drift more. |
| **TeaCache** | `--enable-teacache` | Reuses residuals when adjacent denoising steps are similar. | Model- and threshold-dependent | Approximate, model-specific; mutually exclusive with Spectrum. Validate temporal consistency, not single frames. |
| **Spectrum** | `--enable-spectrum` + `--spectrum-*` | Forecasts DiT features and skips selected denoising steps. | Tunable accuracy/speed tradeoff | Native `sglang generate` for FLUX.1, Wan, HunyuanVideo, SD3, MiniMax-H3 (not FLUX.2 or server requests). Mutually exclusive with TeaCache. `--debug` is not representative latency. |
| **Progressive Resolution** | `--progressive-mode dct_rewind --progressive-levels N --progressive-delta D` | Runs early steps at lower latent resolution, then spectrally upsamples to target resolution. | Model- and schedule-dependent | Approximate, pipeline-specific. Fix switch schedule and check detail, composition, and temporal stability. |
| **Causal KV-Cache Quantization** | `--kv-cache-quant int4\|int2` + `--kv-cache-quant-*` | Compresses completed causal KV-cache chunks via Quant-VideoGen PRQ while keeping current/recent chunks in BF16. | Long-session memory saving | Limited to LingBot World realtime causal serving (`quant-videogen` required). Start with `int4`; `int2` saves more memory with higher error. |
| **Nunchaku / SVDQuant** | `--enable-svdquant --transformer-weights-path <path>` + optional `--quantization-precision int4\|nvfp4`, `--quantization-rank 32` | W4A4-style quantization via Nunchaku (~4x lower DiT weight memory). | ~1.5-2x compute speedup | Lossy; requires pre-quantized weights; Ampere (SM8x) or SM12x only (no Hopper SM90). |
| **GGUF Transformer** | `--transformer-weights-path <file.gguf\|owner/repo:QUANT>` | Loads a community-quantized DiT from one `.gguf` while other components stay on the base model. | None (small dequant slowdown) | Shrinks download/host-RAM footprint (e.g. MiniMax-H3 17.5 vs 61.7 GiB), NOT peak VRAM (use `convrot_int8` on 24 GB cards when full BF16 fits on disk). Lossy (4-bit ~0.997 cosine); CUDA only, `--tp-size 1`, incompatible with FSDP/LoRA/`--quantization`/`--enable-svdquant`/H3 AdaLN cache. Validated on MiniMax-H3 `fl2va` Q4_K_M, 1 GPU. |
| **Pre-quantized Transformer Override** | `--transformer-path <dir-or-repo>` / `--transformer-weights-path <path>` | Loads a quantized transformer directory (ModelOpt FP8/NVFP4: prefer `--transformer-path`) or raw weights (`--transformer-weights-path`). | ~1.3-1.5x compute | Requires validated quantized override; quality depends on format, fallback layers, and calibration. |
| **Component Precision Override** | `--dit-precision fp16`, `--vae-precision fp16\|bf16` | On-the-fly dtype conversion per component (DiT defaults to BF16; VAE defaults to FP32). | Reduces memory; FP16 can be faster | May hurt numerical stability; lowering VAE below FP32 is lossy. |
| **MiniMax-H3 online FP8 VAE decoder** | `--component-quantizations.video_vae fp8` with `quality="high"` and `vae_decoder="full"` | Temporarily quantizes the 144 decoder linears to W8A8 FP8 and uses fused norm/activation producers. Restores original modules on exit, including failure. | Decode only; include per-request quantization time and temporary dual-weight memory in measurements | Lossy only for high. Exact/lossless remain unchanged, with no persistent FP8 allocations. Requires eager CUDA SM100+, resident fp16-autocast video VAE. This high profile does not enable Cache-DiT. |
| **Fewer Inference Steps** | `--num-inference-steps N` | Reduces denoising step count. | Linear speedup | Degrades quality below model's optimal range. |

## Quick Recipes

Patterns by model class plus baselines for models without a cookbook page yet.

### Maximum speed, image model, single GPU

```bash
sglang generate --model-path <IMAGE_MODEL> \
  --enable-torch-compile --warmup-mode request \
  --dit-layerwise-offload false --dit-cpu-offload false \
  --prompt "..." --save-output
```

For image models, per-layer compute is smaller so layerwise offload may not hide H2D copies; disable DiT offload when VRAM allows.

### Launch-bound fixed-resolution path: Breakable CUDA Graph

```bash
sglang serve --model-path Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers \
  --performance-mode speed --enable-torch-compile false \
  --enable-breakable-cuda-graph --warmup-resolutions 1024x1024 --port 30010
```

Keep `torch.compile` off, declare every served resolution, add `--bcg-text-buckets` only when default buckets cause excessive padding or misses, and verify `[Diffusion BCG] captured` with no disable/failure/signature miss (plus matching frame/conditioning shape for video). For repeated exact/lossless/high Eager/BCG ABBA sweeps with isolated cache cleanup:

```bash
python3 python/sglang/multimodal_gen/.agents/skills/sglang-diffusion-benchmark-profile/scripts/bench_diffusion_denoise.py \
  --model <PRESET> --quality-bcg-matrix \
  --model-cache-root /path/to/task-owned/model-caches --cleanup-model-cache
```

### Compare cumulative request-quality fast paths

```bash
for q in exact lossless high; do
  sglang generate --model-path <MODEL> --quality "$q" --prompt "..." --seed 42 \
    --perf-dump-path "quality-${q}.json" --save-output
done
```

Keep every other flag fixed and compare artifacts plus perf dumps (`high` must retain every fusion mounted under `lossless`).

### Image-edit baselines: JoyAI and FireRed

`${ASSET_DIR}`, `$ENV_PY`, and `cat.png` come from "Prerequisites" in `python/sglang/multimodal_gen/.agents/skills/sglang-diffusion-benchmark-profile/benchmark-and-profile.md`. Compare 2-GPU CFG parallel against 2-GPU Ulysses on your hardware; use `FireRedTeam/FireRed-Image-Edit-1.0` in the same command for FireRed 1.0:

```bash
for model in jdopensource/JoyAI-Image-Edit-Diffusers FireRedTeam/FireRed-Image-Edit-1.1; do
  sglang generate --backend=sglang --model-path "$model" \
    --prompt "Make the cat wear a red hat" --image-path "${ASSET_DIR}/cat.png" \
    --width 1024 --height 1024 --num-inference-steps 40 --guidance-scale 4.0 \
    --num-gpus 2 --enable-cfg-parallel --ulysses-degree 1 \
    --dit-layerwise-offload false --dit-cpu-offload false \
    --enable-torch-compile --warmup-mode request --save-output
done
```

### Hunyuan3D shape baseline

```bash
OUTPUT_DIR=$(python3 "$ENV_PY" print-output-dir --kind benchmarks --mkdir)
CONFIG_DIR="${OUTPUT_DIR}/generated_configs"
mkdir -p "${CONFIG_DIR}"
printf '{"paint_enable": false}\n' > "${CONFIG_DIR}/hunyuan3d-shape.json"

sglang generate --backend=sglang --model-path tencent/Hunyuan3D-2 \
  --prompt "generate 3d mesh" --image-path "${ASSET_DIR}/cat.png" \
  --config "${CONFIG_DIR}/hunyuan3d-shape.json" \
  --num-inference-steps 50 --guidance-scale 5.0 \
  --dit-layerwise-offload false --dit-cpu-offload false \
  --enable-torch-compile --warmup-mode request --save-output
```

Treat `Hunyuan3DShapeDenoisingStage` as the primary latency metric (mesh export and paint stages should not drive DiT decisions).

### Low VRAM, decent speed (single GPU)

```bash
sglang generate --model-path <MODEL> \
  --enable-torch-compile --warmup-mode request \
  --dit-layerwise-offload --dit-offload-prefetch-size 0.1 \
  --text-encoder-cpu-offload true --vae-cpu-offload true \
  --prompt "..." --save-output
```

### Maximum speed, approximate native path (SageAttention + Cache-DiT)

```bash
SGLANG_CACHE_DIT_ENABLED=true sglang generate --model-path <MODEL> \
  --attention-backend sage_attn --dit-layerwise-offload false \
  --enable-torch-compile --warmup-mode request --prompt "..." --save-output
```

Add `SGLANG_CACHE_DIT_SCM_PRESET=medium`, `SGLANG_CACHE_DIT_RDT=0.24`, or `SGLANG_CACHE_DIT_TAYLORSEER=true` only after capturing a BF16 baseline. For an explicit diffusers-backend Cache-DiT YAML/JSON baseline:

```bash
sglang generate --backend diffusers --model-path <MODEL> \
  --cache-dit-config <config.yaml> --dit-layerwise-offload false \
  --prompt "..." --save-output
```
