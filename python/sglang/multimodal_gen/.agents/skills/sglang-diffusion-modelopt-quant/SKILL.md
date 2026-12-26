---
name: sglang-diffusion-modelopt-quant
description: Quantize diffusion DiTs with NVIDIA ModelOpt (FP8/NVFP4) and adapt, verify, and benchmark them in sglang.multimodal_gen.
---

# SGLang Diffusion ModelOpt Quant

Use this skill for the ModelOpt-to-SGLang PTQ bridge: quantize a diffusion DiT with NVIDIA ModelOpt, adapt the export for SGLang Diffusion, validate quality, and benchmark fairly against BF16. (Not a generic kernel-tuning skill.)

## Core Rules

- Use NVIDIA ModelOpt's official `examples/diffusers/quantization/quantize.py` as the PTQ source of truth.
- Keep the conversion workflow generic; isolate model-specific fallback rules in small branches, never in the main path.
- Benchmark only when BF16 and quantized runs are identical except for the checkpoint override being tested (prompt, seed, resolution, frames, steps, GPU topology, offload, compile, profiler).
- For diffusion FP8, keep `dit_cpu_offload=false`; `dit_layerwise_offload=true` is valid on the fixed path when lower DiT residency is needed.
- For multi-transformer pipelines, use per-component overrides (`--transformer-path`, `--transformer-2-path`, ...) when components need different checkpoints.
- For B200 NVFP4 validation, keep backend-sensitive env vars explicit: the default is `flashinfer_trtllm`; high-resolution Qwen Image can favor `SGLANG_DIFFUSION_FLASHINFER_FP4_GEMM_BACKEND=cutlass`, while 1024x1024 can stay BF16-faster. Always benchmark the exact shape.
- Refresh the checked-in helper tools (`build_modelopt_fp8_transformer.py`, `build_modelopt_nvfp4_transformer.py`, `compare_diffusion_trajectory_similarity.py`) instead of inventing one-off scripts.
- Update the validated support matrix in `docs/docs/sglang-diffusion/quantization.mdx` (scope, HF repo/path or explicit `unpublished`, caveats) before closing any newly validated quant path.

## Read First

- NVIDIA ModelOpt: `examples/diffusers/README.md`, `examples/diffusers/quantization/quantize.py`, `examples/diffusers/quantization/config.py`.
- SGLang runtime: `runtime/layers/quantization/modelopt/fp8.py`, `runtime/layers/quantization/modelopt/config.py`, `runtime/loader/quantization.py`, `runtime/loader/transformer_load_utils.py` (under `python/sglang/multimodal_gen/`).
- Helper tools:
  - [`build_modelopt_fp8_transformer.py`](../../../tools/build_modelopt_fp8_transformer.py)
  - [`build_modelopt_nvfp4_transformer.py`](../../../tools/build_modelopt_nvfp4_transformer.py)
  - [`compare_diffusion_trajectory_similarity.py`](../../../tools/compare_diffusion_trajectory_similarity.py)
- Command templates, per-model BF16 fallback presets, PR watchlist, and code map: [references/model-presets-and-commands.md](references/model-presets-and-commands.md).

## Support Boundary (FP8 vs NVFP4)

SGLang supports flat `quant_method=modelopt` + `quant_algo=FP8/NVFP4` resolution, ModelOpt FP8/NVFP4 linear loading, FLUX.2 packed-QKV detection, and automatic guards against incompatible FP8 CPU offload.

- **FP8**: requires offline conversion via `build_modelopt_fp8_transformer.py` to write explicit `weight_scale`/`input_scale` and materialize `float8_e4m3fn` weights from `backbone.pt`.
- **NVFP4**: official diffusers exports often ship packed FP4 weights + scale metadata that SGLang rearranges at load time without offline conversion (checkpoint layout and packed-QKV still matter; mixed BF16+NVFP4 models like FLUX.1-dev use `build_modelopt_nvfp4_transformer.py`). Record whether B200 runs used CUTLASS or FlashInfer cuDNN/TRT-LLM FP4 GEMM.
- **Validated families**:
  - FP8: FLUX.1-dev, FLUX.2-dev, Wan2.2, HunyuanVideo, Qwen Image, Qwen Image Edit.
  - NVFP4: FLUX.1-dev, FLUX.2-dev, Wan2.2, Qwen Image, Qwen Image 2512, Qwen Image Edit, Qwen Image Edit 2511.
  - Thirteen published checkpoints live under `lmsys/*` plus `black-forest-labs/FLUX.2-dev-NVFP4` (avoid legacy `BBuf/*` repos). Use `--transformer-path` for a component directory with `config.json`, `--transformer-weights-path` for raw weights, and `--model-path` for full ModelOpt Diffusers repos.
- **Explicit non-ModelOpt boundaries**:
  - Keep online quantization (`--quantization fp8` / `mxfp4`) separate from this PTQ/export workflow.
  - **MiniMax-H3**: uses online `--quantization fp8` (preserving patch projections, timestep MLP, and final heads in FP32), not ModelOpt PTQ -- route requests through `sglang-diffusion-performance` and the MiniMax-H3 cookbook (compare both video and audio against eager BF16/FP32; combining with Cache-DiT compounds approximations).
  - **Ideogram4**: B200 CI has `ideogram4_nvfp4_t2i` (`Comfy-Org/Ideogram-4`), which is not a validated ModelOpt matrix row until documented in `docs/docs/sglang-diffusion/quantization.mdx`.
  - Inspect the active branch's `run_suite.py` before assuming loose B200 BF16-vs-quantized CI checks apply (they catch blank/corrupted output, not exact parity).

## 7-Step Generic Workflow

Exact CLI commands and per-model fallback layer lists live in [references/model-presets-and-commands.md](references/model-presets-and-commands.md).

1. **Verify BF16 baseline**: run the unquantized model in SGLang with fixed prompt, seed, size, steps, and GPU topology; save output and `perf.json`.
2. **Quantize with official ModelOpt**: run `quantize.py` (`--format fp8` or `--format fp4`). For multi-transformer models, quantize each backbone into its own output directory (`backbone.pt` + `hf/<component>`).
3. **Convert exports (when required)**: run `build_modelopt_fp8_transformer` for FP8 (with `--model-type auto` or explicit `flux1`/`hunyuan-video`/`qwen-image` fallback preset) or `build_modelopt_nvfp4_transformer` for mixed BF16+NVFP4 checkpoints.
4. **Load in SGLang**: use `--transformer-path` for single-backbone overrides, `--<component>-path` for multi-backbone overrides, or `--model-path` for full ModelOpt Diffusers repos.
5. **Validate accuracy (two levels)**:
   - *Reduced deterministic*: run `compare_diffusion_trajectory_similarity` with fixed prompt/seed/resolution/steps; check per-step latent cosine similarity, MAE/RMSE, and final-frame PSNR/MAE.
   - *Full output*: visually compare BF16 vs quantized at user-facing generation settings.
6. **Benchmark fairly**: change only the quantized checkpoint path (pin offload flags explicitly so comparisons stay honest). Primary expected speedup is in denoising; do not over-attribute text-encoder or VAE deltas unless they were quantized too.
7. **Isolate new model fallbacks**: if a new family fails generically, add small explicit fallback patterns in the converter only and re-run deterministic trajectory checks after every change.

## FP8 Offload Constraint and Claim Discipline

- **Offload constraint**: `modelopt_fp8` requires CUTLASS-compatible weight layouts; SGLang force-disables `dit_cpu_offload` while fixed `dit_layerwise_offload` preserves non-contiguous strides. Still pin offload flags explicitly in benchmark commands.
- **Claim discipline**: claim only scopes validated end to end; never call a single-transformer FP8 override "full-model FP8", and never call runs with mismatched offload settings a benchmark.
