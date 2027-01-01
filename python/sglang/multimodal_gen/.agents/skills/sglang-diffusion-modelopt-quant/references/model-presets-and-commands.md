# ModelOpt Diffusion Command Templates, Fallback Presets, and Code Map

Detailed commands, per-model BF16 fallback presets, PR history, and code areas for `sglang-diffusion-modelopt-quant`.

## 1. ModelOpt PTQ Command Template

```bash
python quantize.py \
  --model <model-name> \
  --override-model-path <hf-repo-or-local-model> \
  --model-dtype <Half|BFloat16> \
  --format <fp8|fp4> \
  --batch-size 1 \
  --calib-size <calib-size> \
  --n-steps <calib-steps> \
  --quantize-mha \
  --prompts-file <prompt-file> \
  --quantized-torch-ckpt-save-path <out>/ckpt \
  --hf-ckpt-dir <out>/hf
```

Use `--format fp4` for NVFP4 exports unless you verified locally that the checked-out ModelOpt accepts literal `nvfp4`. For multi-transformer models, quantize each backbone separately and keep each `backbone.pt` + `hf/<component>` pair in its own directory.

## 2. Convert Exports for SGLang

### FP8 transformer converter

```bash
PYTHONPATH=python python3 -m sglang.multimodal_gen.tools.build_modelopt_fp8_transformer \
  --modelopt-hf-dir <out>/hf \
  --modelopt-backbone-ckpt <out>/ckpt/backbone.pt \
  --base-transformer-dir <base-model-transformer-dir> \
  --output-dir <out>/sglang_transformer \
  --overwrite
```

Reads `weight_quantizer._amax` / `input_quantizer._amax` from `backbone.pt`, writes `weight_scale` / `input_scale`, materializes eligible weights as `float8_e4m3fn`, preserves ModelOpt `ignore` layers in BF16, and strips stale `_quantizer.*` tensors and fallback-layer scales.

### Validated BF16 fallback presets (`--model-type auto` or explicit)

- **FLUX.1-dev** (`--model-type flux1`, `FluxTransformer2DModel`):
  - `transformer_blocks.*.norm1.linear`, `transformer_blocks.*.norm1_context.linear`
  - `transformer_blocks.*.ff.net.0.proj`, `transformer_blocks.*.ff.net.2`
  - `transformer_blocks.*.ff_context.net.0.proj`, `transformer_blocks.*.ff_context.net.2`
  - `single_transformer_blocks.*.norm.linear`, `single_transformer_blocks.*.proj_mlp`
- **HunyuanVideo** (`--model-type hunyuan-video`, `HunyuanVideoTransformer3DModel`):
  - `context_embedder.*`, `x_embedder.proj`, `norm_out.linear`, `proj_out`
  - `time_text_embed.(timestep_embedder|guidance_embedder|text_embedder).linear_[12]`
  - `transformer_blocks.*.norm1.linear`, `transformer_blocks.*.norm1_context.linear`, `single_transformer_blocks.*.norm.linear`
  - Keep diffusers-to-runtime fused QKV / QKV+MLP name mappings in `build_modelopt_fp8_transformer.py` synced with `runtime/models/dits/hunyuanvideo.py` before trusting converted scales.
- **Qwen Image and Qwen Image Edit** (`--model-type qwen-image`, `QwenImageTransformer2DModel`):
  - `img_in`, `txt_in`, `norm_out.linear`, `proj_out`
  - `time_text_embed.timestep_embedder.linear_1`, `time_text_embed.timestep_embedder.linear_2`
  - `transformer_blocks.*.img_mlp.net.2`, `transformer_blocks.*.img_mod`, `transformer_blocks.*.txt_mod`
  - Canonicalize `.img_mod.1.weight` / `.txt_mod.1.weight` to `.img_mod` / `.txt_mod` before fallback matching. Write explicit BF16 fallback tensors **before** honoring ModelOpt ignored weights so fallback stats never mask retained FP8 tensors.

### Mixed BF16+NVFP4 builder (FLUX.1-dev)

```bash
PYTHONPATH=python python3 -m sglang.multimodal_gen.tools.build_modelopt_nvfp4_transformer \
  --base-transformer-dir <base-model-transformer-dir> \
  --modelopt-hf-dir <out>/hf/transformer \
  --output-dir <out>/transformer-mixed \
  --pattern-preset flux1-nvfp4
```

Preserve `quant_type: NVFP4` and `swap_weight_nibbles: false` in `config.json` for the validated diffusers export.

## 3. Load and Validate in SGLang

```bash
# Single-transformer override
sglang generate --model-path <base-model> --transformer-path <quantized-transformer> \
  --prompt "<prompt>" --seed <seed> --save-output

# Multi-transformer override (preferred CLI form is --<component>-path;
# --component_paths.transformer_2=... resolves to the same internal map)
sglang generate --model-path <base-model> \
  --transformer-path <quantized-transformer> \
  --transformer-2-path <another-transformer-or-bf16-override> \
  --prompt "<prompt>" --seed <seed> --save-output

# Published full ModelOpt Diffusers repo (e.g. Qwen Image NVFP4)
sglang generate --model-path lmsys/qwen-image-2512-modelopt-nvfp4-sglang \
  --prompt "<prompt>" --seed <seed> --save-output

# Reduced deterministic trajectory validation (pass --model-id FLUX.1-dev for local dirs needing native registration)
PYTHONPATH=python python3 -m sglang.multimodal_gen.tools.compare_diffusion_trajectory_similarity \
  --model-path <base-model> --model-id <optional-native-model-id> \
  --prompt "<prompt>" --width <w> --height <h> \
  --num-inference-steps <steps> --guidance-scale <cfg> --seed <seed> \
  --candidate-transformer-path <quantized-transformer> --output-json <report.json>
```

## 4. Related PR Watchlist (Historical Context Only)

Re-check PR state and the active source tree before treating any item as current behavior; never expand the validated matrix solely because a PR exists:
- `#23155` Qwen Image ModelOpt FP8 support.
- `#23199` HunyuanVideo ModelOpt FP8 support.
- `#23373` runtime quantization flag (keep PTQ/export separate from runtime quant).
- `#24024` transformer FP8-cast compatibility mode.
- `#24186` B200 multimodal CI re-enablement with NVFP4 fixes for FLUX.2 and Wan2.2.

## 5. Current Code Areas

| File | Role |
|---|---|
| `python/sglang/multimodal_gen/runtime/layers/quantization/__init__.py` | registers diffusion quant methods |
| `python/sglang/multimodal_gen/runtime/layers/quantization/modelopt/fp8.py` | static per-tensor ModelOpt FP8 path (`quant_method=modelopt`) |
| `python/sglang/multimodal_gen/runtime/layers/quantization/modelopt/config.py` | ModelOpt FP8 and NVFP4 runtime loading |
| `python/sglang/multimodal_gen/runtime/loader/quantization.py` | flat ModelOpt resolution + NVFP4 config reconstruction from metadata |
| `python/sglang/multimodal_gen/runtime/loader/transformer_load_utils.py` | guards incompatible FP8 offload modes |
| `python/sglang/multimodal_gen/runtime/models/dits/flux_2.py` | packed-QKV handling for packed FLUX.2 NVFP4 checkpoints |
| `python/sglang/multimodal_gen/tools/build_modelopt_fp8_transformer.py` | build SGLang-loadable FP8 transformer from ModelOpt export |
| `python/sglang/multimodal_gen/tools/build_modelopt_nvfp4_transformer.py` | build mixed BF16+NVFP4 transformer directories |
| `python/sglang/multimodal_gen/tools/compare_diffusion_trajectory_similarity.py` | reduced deterministic BF16-vs-quantized validation |
| `docs/docs/sglang-diffusion/quantization.mdx` | public ModelOpt support matrix and CLI examples |
| `python/sglang/multimodal_gen/test/server/testcase_configs.py` | reusable ModelOpt testcase constants, thresholds, helpers |
| `python/sglang/multimodal_gen/test/server/gpu_cases.py` | concrete GPU and B200 ModelOpt CI case lists |
