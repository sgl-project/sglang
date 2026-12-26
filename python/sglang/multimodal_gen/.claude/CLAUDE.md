# CLAUDE.md -- sglang-diffusion (multimodal_gen)

SGLang's diffusion and multimodal generation subsystem, separate from the LLM runtime (`srt`). Supports image, video, audio, 3D, and robot action policy models with distributed inference, LoRA, and multiple attention backends.

Before running, deploying, or benchmarking any model, read its page under `docs/cookbook/diffusion/` (see root `.claude/rules/cookbook-first.md`).

## Quick Start

```bash
# One-shot generation
sglang generate --model-path Wan-AI/Wan2.1-T2V-1.3B-Diffusers --prompt "A curious raccoon" --save-output

# Start server
sglang serve --model-path Wan-AI/Wan2.1-T2V-1.3B-Diffusers --num-gpus 4

# Python API
from sglang.multimodal_gen import DiffGenerator
gen = DiffGenerator.from_pretrained(model_path="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
result = gen.generate(sampling_params_kwargs={"prompt": "A curious raccoon"})
```

## Architecture

```
CLI / Python API / HTTP Server (FastAPI + OpenAI-compatible)
  -> (ZMQ) Scheduler (request queue, batching, dispatch)
  -> (multiprocessing pipes) GPU Worker(s)
  -> ComposedPipeline (stages: TextEncode -> Denoise -> Decode)
```

### Key Directories (under `python/sglang/multimodal_gen/`)

- `runtime/entrypoints/` -- CLI (`generate`/`serve`), HTTP server, Python API (`DiffGenerator`)
- `runtime/managers/` -- `scheduler.py`, `gpu_worker.py`
- `runtime/pipelines_core/` -- `ComposedPipelineBase`, `stages/`, `schedule_batch.py` (`Req`/`OutputBatch`)
- `runtime/pipelines/` -- model-specific pipelines (`wan`, `flux`, `hunyuan`, `ltx`, `qwen_image`, ...)
- `runtime/models/` -- `encoders/`, `dits/`, `vaes/`, `schedulers/`
- `runtime/layers/` -- `attention/`, `lora/`, `quantization/`
- `runtime/loader/` -- model loading and weight utils
- `runtime/server_args/` -- `ServerArgs` (CLI/config params)
- `runtime/distributed/` -- multi-GPU (TP, SP: ulysses/ring)
- `configs/` -- `pipeline_configs/`, `sample/` (`SamplingParams`), `models/` (DiT/VAE/Encoder configs)

### Key Classes and Functions

| Symbol | Location | Purpose |
|---|---|---|
| `DiffGenerator` | `runtime/entrypoints/diffusion_generator.py` | Python API entry point |
| `ComposedPipelineBase` | `runtime/pipelines_core/composed_pipeline_base.py` | Pipeline stage orchestrator |
| `Scheduler` | `runtime/managers/scheduler.py` | ZMQ event loop and dispatch |
| `GPUWorker` | `runtime/managers/gpu_worker.py` | GPU inference worker |
| `Req` / `OutputBatch` | `runtime/pipelines_core/schedule_batch.py` | Request/output containers |
| `ServerArgs` | `runtime/server_args/server_args.py` | All CLI/server config params |
| `SamplingParams` | `configs/sample/sampling_params.py` | Per-request generation params |
| `PipelineConfig` | `configs/pipeline_configs/base.py` | Model structure config |
| `build_pipeline()` | `runtime/pipelines_core/__init__.py` | Instantiate pipeline from `model_path` |
| `get_model_info()` | `registry.py` | Resolve pipeline and config classes |
| `launch_server()` | `runtime/entrypoints/launch_server.py` | Start multi-process server |

## Adding a New Model

Follow `docs/docs/sglang-diffusion/support_new_models.mdx` and `python/sglang/multimodal_gen/.agents/skills/add-diffusion-model/SKILL.md`:

1. Create a pipeline in `runtime/pipelines/` extending `ComposedPipelineBase`.
2. Define stages via `create_pipeline_stages()`, reusing native stages before adding custom ones.
3. Add a config in `configs/pipeline_configs/`.
4. Register via `register()` in that config file (discovered automatically at startup).

## Multi-GPU, Testing, and Performance

```bash
# Sequence parallelism (video frames across GPUs)
sglang serve --model-path ... --num-gpus 4 --ulysses-degree 2 --ring-degree 2

# Tensor parallelism (model layers across GPUs)
sglang serve --model-path ... --num-gpus 2 --tp-size 2

# Tests (auto-download models; assumes pip install -e "python[diffusion]")
python -m pytest python/sglang/multimodal_gen/test/
```

- **Performance tuning**: read `python/sglang/multimodal_gen/.agents/skills/sglang-diffusion-performance/SKILL.md` for output-preserving and approximate optimization flags; check `Pixel data generated successfully in xxxx seconds` (or the `warmup excluded` line when warmup is enabled).
- **Benchmarking / profiling**: read `python/sglang/multimodal_gen/.agents/skills/sglang-diffusion-benchmark-profile/SKILL.md`.
- **Cache-DiT / ModelOpt**: read `sglang-diffusion-cache-dit/SKILL.md` and `sglang-diffusion-modelopt-quant/SKILL.md` under `python/sglang/multimodal_gen/.agents/skills/`.

## Env Vars

Defined in `python/sglang/multimodal_gen/envs.py`. Key ones:
- `SGLANG_CACHE_DIT_ENABLED` -- enable Cache-DiT acceleration
- `SGLANG_CLOUD_STORAGE_TYPE` -- cloud output storage (`s3`, etc.)
