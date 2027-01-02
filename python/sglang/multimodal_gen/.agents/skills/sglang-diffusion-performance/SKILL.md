---
name: sglang-diffusion-performance
description: Choose SGLang Diffusion performance flags for a model, GPU, and VRAM budget.
---

# SGLang Diffusion Performance Tuning

Use this skill to choose the fastest command line, lower VRAM, or right optimization flags for a specific diffusion model and GPU setup.

Full option tables (15 output-preserving + 13 approximate options) and copy-paste baseline recipes live in [references/options-and-recipes.md](references/options-and-recipes.md).

## Start from the Model's Cookbook Page

Tune from the recommended deployment first: read `docs/cookbook/diffusion/<Family>/` and take its command as the baseline before applying flags below (list `docs/cookbook/diffusion/` for covered families). `test/` configs are pinned CI setups for correctness checks, not deployment advice; note any divergence from the cookbook when using them.

- **Cosmos3 Sim-Bimanual**: warm up the served reference-image geometry, count denoise graph replays on both prompt changes and action changes, and report short-tail signature misses separately from full-chunk hits.
- **Per-model starting points**: see `docs/docs/sglang-diffusion/performance-optimization.mdx`, plus cookbook pages such as `docs/cookbook/diffusion/MiniMax/MiniMax-H3.mdx`, `docs/cookbook/diffusion/Wan/Wan2.1.mdx`, `docs/cookbook/diffusion/Wan/Wan2.2.mdx`, `docs/cookbook/diffusion/LTX/LTX2 & LTX2.3.mdx`, and `docs/cookbook/diffusion/LTX/LTX2.5.mdx`.

### Preflight before running inside the diffusion container

- Derive the repo root, verify write access, and pick idle GPU(s) via `python/sglang/multimodal_gen/.agents/skills/sglang-diffusion-benchmark-profile/scripts/diffusion_skill_env.py`, then `cd` to the resolved repo root.
- Export `HF_TOKEN` for gated repos (`black-forest-labs/FLUX.*`).
- Leave FlashInfer's version check enabled; if mismatched, align `flashinfer-python`, `flashinfer-cubin`, and `flashinfer-jit-cache` to `python/pyproject.toml` instead of disabling the check.
- Use a task-owned model cache (`--model-cache-root` + `--cleanup-model-cache` via `bench_diffusion_denoise.py`), delete only that model's cache after its group finishes, and verify a zero-residual cleanup ledger.
- Hold one idle GPU set for the entire A/B matrix and check for foreign processes at every run boundary.

## Native Backend Gate

- Any log printing `Falling back to diffusers backend`, `Using diffusers backend`, or `Loaded diffusers pipeline` is invalid for native SGLang performance tuning.
- Use `--backend diffusers` only for an explicit diffusers baseline; for native tuning, keep default or `--backend sglang`. Fix pipeline registration/model-path/config issues before rerunning.
- For reproducible tuning, pin `--num-gpus`, `--ulysses-degree`, `--ring-degree`, and `--enable-cfg-parallel` explicitly rather than relying on auto-selected parallelism.

Reference: [SGLang-Diffusion Advanced Optimizations Blog](https://lmsys.org/blog/2026-02-16-sglang-diffusion-advanced-optimizations/).

## Option Selection Overview

See [references/options-and-recipes.md](references/options-and-recipes.md) for every CLI flag, env var, expected speedup, limitation, and recipe.

- **Output-preserving options** (preserve quality; verify numerical parity when enabling `torch.compile`): `--performance-mode auto|speed|memory|manual`, `--enable-torch-compile`, `--enable-breakable-cuda-graph` (`--warmup-resolutions`, `--bcg-text-buckets`), `--warmup-mode off|request|server` + `--warmup-num-frames` + `--warmup-sampling-params`, multi-GPU SP (`--num-gpus`, `--ulysses-degree`, `--ring-degree`), cross-node SP (`--nnodes`, `--node-rank`, `--dist-init-addr`, `--encoder-parallel replicate`), `--enable-cfg-parallel`, `--dit-layerwise-offload` + `--dit-offload-prefetch-size`, `--use-fsdp-inference`, component CPU offload (`--*-cpu-offload` or `--component-residency COMPONENT=MODE`), `--pin-cpu-memory`, exact attention (`--attention-backend fa|torch_sdpa`), and automatic T5 parallel folding.
- **Approximate options** (trade quality for speed/VRAM; validate SSIM/PSNR against `--quality exact` or BF16 baseline): `--quality {exact,lossless,high}` (default `lossless`; separate from `--output-quality`), approximate/sparse attention (`sage_attn`, `sage_attn_3`, `sliding_tile_attn`, `video_sparse_attn`, `sparse_video_gen_2_attn`, `vmoba_attn`, `sla_attn`, `sage_sla_attn`; dense per-request `--attention-backend-override`), Cache-DiT (native `--enable-cache-dit` / `SGLANG_CACHE_DIT_*`; diffusers `--cache-dit-config`), `--cfg-gate-step`, `--enable-teacache`, `--enable-spectrum`, `--progressive-mode dct_rewind`, `--kv-cache-quant int4|int2` (LingBot World), Nunchaku/SVDQuant (`--enable-svdquant`), GGUF transformer (`--transformer-weights-path <file.gguf>`), pre-quantized ModelOpt overrides (`--transformer-path` / `--transformer-weights-path`), `--dit-precision` / `--vae-precision`, and `--num-inference-steps`.

## Offload, Memory, and Single-Card Principles

### Choosing `--layerwise-offload-components`

Layerwise offload pays one H2D transfer **per pass over that component** (counted from code, not pipeline diagrams; e.g. `_decode_temporal_streaming` in `runtime/models/vaes/minimax_h3_video_vae/klvae.py` calls the video decoder once per temporal chunk):

| Component | Passes per request | Placement |
|---|---|---|
| DiT | one per denoising step | Stream it (transfer amortizes and overlaps compute). |
| Video VAE | one per temporal chunk | Declare streamed + keep all blocks resident (`--layerwise-resident-layers video_vae=<N>`). |
| Text / image encoder | one | Resident if it fits; else streamed with all blocks resident. |
| Vocab table | row gather per token | Keep in host memory via `host_resident_table_names`. |

There are **three** placements, not two:
1. **Resident** (omitted from list): transferred once at load, holds VRAM for process lifetime.
2. **Streamed, blocks resident** (in list + `--layerwise-resident-layers <component>=<all blocks>`): transferred once per call, VRAM freed when component finishes -- best for one-shot/chunked components on tight VRAM.
3. **Streamed** (in list, 0 resident layers): transferred every pass -- worth it only for multi-pass components (DiT).

### Prefetch knee, host memory, and single-card rules

- **Prefetch depth is non-monotonic**: deeper `--dit-offload-prefetch-size` hides copy latency but staging buffers crowd activations. Sweep 2-3 values on the target hardware instead of copying from another model; `--dit-layerwise-residency-policy strided` spreads residency across the step.
- **Host memory budget**: pinned memory transfers asynchronously (overlaps compute), while mapped/unpinned memory is synchronous. Pinning one-shot weights can starve the OS page cache serving streamed weights; check host pressure and repeat runs on shared machines.
- **Measure before tuning offload**: residency changes do not change output; verify whether H2D copy is actually exposed before sweeping resident-layer counts.
- **Single card holding the full model**: BCG pays only on launch-bound steps (small models, short sequences; video warmup frame count must match served frames); re-test `--*-cpu-offload` flags and disable unneeded ones when everything fits in VRAM.

## Benchmarking and Tuning Tips

- **Benchmarking**: establish eager first (`--performance-mode manual`, compile/BCG/cache off), use `--warmup-mode request`, and read the line ending with `(with warmup excluded)`. Add compile or BCG as separate labeled controls.
- **PR gate**: repeated same-GPU ABBA measurements on saved-request wall time; require `>= 1.5%` mean e2e improvement, representative baseline/candidate profile, and generated-media A/B.
- **Perf dump**: save with `--perf-dump-path result.json` and compare via `python python/sglang/multimodal_gen/benchmarks/compare_perf.py baseline.json result.json`.
- **Offload hint**: use the post-first-request `Components that can remain on GPU` console hint to turn off unneeded `--*-cpu-offload` flags.
- **Wan2.2-I2V sizing**: explicit `--width`/`--height` on `Wan2.2-I2V-A14B` control target area while preserving condition-image aspect ratio.
- **Mainline fast paths and NVFP4 traces**: before proposing a new kernel or overlap design, check `python/sglang/multimodal_gen/.agents/skills/sglang-diffusion-benchmark-profile/existing-fast-paths.md`. On FLUX.2 NVFP4 and Nunchaku checkpoints, packed QKV (`to_qkv`/`to_added_qkv`) is expected -- a split-QKV trace means the quantized path did not engage.
- **Hotspot workflow split**: use `sglang-diffusion-benchmark-profile` to prove and classify slowdowns with perf dumps + `torch.profiler`, then hand confirmed kernel work off with evidence attached.
