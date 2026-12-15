---
title: "Support New Diffusion Models"
description: "A concise implementation guide for adding diffusion model families to SGLang-Diffusion."
---

Use this guide as a triage flow for finding the smallest change that can
support a model. Most new model work should touch a small set of files, even
though the runtime is split into separate folders.

## Read the Code in This Order

The files are split by runtime responsibility. For a new model, read the
request path first:

1. `configs/pipeline_configs/{model}.py` defines model-specific denoising and
   decoding behavior.
2. `runtime/pipelines/{model}.py` wires modules into stages.
3. `runtime/pipelines_core/stages/` runs the shared stage logic.
4. `runtime/models/` contains native model components only when the architecture
   cannot be reused.

That is the dependency direction. Avoid making a model PR that requires readers
to jump between folders in a different order.

`runtime/models/` owns modeling code: checkpoint-defined neural modules,
architecture wrappers, and weight-loading or forward-path details that are
intrinsic to one model family. Reusable serving infrastructure belongs in
SGLang-Diffusion runtime folders such as `runtime/cache/`,
`runtime/distributed/`, `runtime/utils/`, or shared pipeline stages. This
includes cache managers, graph runners, process-group transport, request
utilities, and common action-policy helpers. Model packages may call these
helpers. Keep ownership in shared runtime folders unless the code is truly
architecture-specific.

## Place helpers with their owners

Use the narrowest existing owner before adding a utility module:

| Scope | Location |
| --- | --- |
| Used by one file, or specific to one operation | A private helper in the consuming file; inline short one-off expressions |
| Shared within a domain | A purpose-named module in that domain, such as `runtime/realtime/video.py` or `runtime/layers/attention/mask_strategy.py` |
| Shared across domains, without model or pipeline semantics | An existing focused module under `runtime/utils/`, such as `argparse.py`, `process.py`, or `precision.py` |

Do not create a top-level `utils/` package or grow a catch-all `utils.py` or
`common.py`. Split large mixed-responsibility files along ownership boundaries,
not arbitrary line counts. A helper folder is warranted only when several
cohesive modules need it, not for a single function or hypothetical reuse.

Model code must not import pipeline stages. Put contracts shared by models and
stages in a lower-level domain module; for example, realtime cache keys belong
under `runtime/realtime/`. Keep GPU initialization, monkey patches, and model
loading out of generic utility imports.

When moving internal helpers, update all callers, tests, and cookbook examples
together. Preserve documented registration and serving entry points; do not
add re-export chains just to retain obsolete internal utility paths.

## Out-of-Tree Models and Pipelines

An installed package can register native component models and a pipeline
without modifying SGLang-Diffusion. Register them in the package's
`__init__.py`:

```python
from sglang.multimodal_gen.registry import register_pipeline
from sglang.multimodal_gen.runtime.models.registry import ModelRegistry

from .configs import CustomPipelineConfig, CustomSamplingParams
from .pipeline import CustomPipeline


ModelRegistry.register_model(
    "CustomTransformer2DModel",
    "custom_diffusion.models:CustomTransformer2DModel",
)
register_pipeline(
    CustomPipeline,
    sampling_param_cls=CustomSamplingParams,
    pipeline_config_cls=CustomPipelineConfig,
    hf_model_paths=["my-org/custom-diffusion-model"],
    model_detectors=[lambda value: "custom-diffusion" in value.lower()],
)
```

Install the package in the server environment and set the same environment
variable used by SRT plugins:

```bash
pip install -e /path/to/custom-diffusion
SGLANG_EXTERNAL_MODEL_PACKAGE=custom_diffusion \
  sglang serve --model-path my-org/custom-diffusion-model
```

Notes:

- The string form of `register_model` keeps component imports lazy.
- `hf_model_paths` also supports checkpoints without `model_index.json`. Other
  Diffusers checkpoints can select the pipeline through `_class_name`.
- For a standalone safetensors file, pass `--pipeline CustomPipeline`.
- Set the environment variable before startup. Each process imports the package
  once. Use `overwrite=True` only to intentionally replace a built-in pipeline.

## Start With the Smallest Change

Before adding files, decide which path fits the model.

| Situation | What to do |
| --- | --- |
| A new checkpoint uses an existing native family | Add the Hugging Face path and, if needed, a small `SamplingParams` or `PipelineConfig` variant. Reuse the existing pipeline and modules. |
| The model has a new native DiT/UNet architecture | Add a native SGLang pipeline and the missing model components. Keep denoising and decoding on the shared stages unless measured behavior requires model-specific logic. |
| The model is long-tail or you only need compatibility first | Prefer the Diffusers backend for compatibility-first support. Add native support later if performance or deployment needs justify it. |

Do not add a folder just to mirror the Diffusers repository layout. Add a new
file only when an existing pipeline, stage, module, config, or sampler cannot
express the behavior clearly.

## Minimal File Map

The source tree is split by runtime responsibility. That split is useful for
optimization. Keep new model PRs focused on the files required by model
behavior.

| Area | Add or edit when | Typical file |
| --- | --- | --- |
| Runtime parameters | The request schema differs from existing models | `configs/sample/{model}.py` |
| Pipeline config | Denoising, decoding, precision, position encoding, or CFG hooks differ | `configs/pipeline_configs/{model}.py` |
| Pipeline wiring | The model needs a new stage layout or module list | `runtime/pipelines/{model}.py` |
| DiT/UNet module | The denoising network is new | `runtime/models/dits/{model}.py` |
| dVLA or policy module | The checkpoint defines a new action-policy architecture | `runtime/models/{family}/modeling_*.py` or a task-specific model subfolder |
| Shared runtime infrastructure | Cache, CUDA graph, distributed transfer, request utilities, or action-policy helpers can be reused by future models | `runtime/cache/`, `runtime/distributed/`, `runtime/utils/`, `runtime/pipelines_core/stages/` |
| Model component config | A model component has static architecture config | `configs/models/dits/{model}.py`, `configs/models/vaes/{model}.py` |
| Model-specific stage | A single stage's runtime semantics cannot be expressed by a native stage or a narrow subclass of one | `runtime/pipelines_core/stages/model_specific_stages/{model}.py` |
| Encoder, VAE, scheduler | No existing implementation can be reused | `runtime/models/encoders/`, `runtime/models/vaes/`, `runtime/models/schedulers/` |

For a new native architecture, the common minimum is:

1. `configs/sample/{model}.py`
2. `configs/pipeline_configs/{model}.py`
3. `runtime/pipelines/{model}.py`
4. `runtime/models/dits/{model}.py`

Every extra file should map to model behavior that existing code cannot express
clearly.

For dVLA or other non-image diffusion policies, keep the same ownership rule.
The policy network, VLM/action expert modules, checkpoint mapping, and
model-specific forward code belong under `runtime/models/`. Prefix caches,
request-local contexts, denoising graph runners, OpenPI-compatible transport,
and prefix/action process-group utilities should be shared SGLang-Diffusion
runtime infrastructure when they are useful beyond the first model.

## Read the Reference First

Use the model's Diffusers pipeline, official implementation, or
`model_index.json` as the source of truth. Write down:

- Which modules must be loaded: tokenizer, text encoder, image encoder,
  transformer, scheduler, VAE, processor, and any extra adapters.
- The prompt and image encoding flow.
- Latent shape, packing, scale, shift, dtype, and device rules.
- Timestep and sigma schedule.
- The exact `forward()` kwargs expected by the denoising network.
- VAE decode rules and output post-processing.

If the new model is close to Flux, Qwen-Image, GLM-Image, Wan, HunyuanVideo, or
LTX, extend that implementation before starting from an empty file.

## Video encode hand-off

Reuse `EncodeWhileDecoding` and `streamed_video_output_path` instead of adding a
model-specific ffmpeg writer. Explicit `DecodingStage.decode(..., on_frames=...)`
calls can hand over the completed RGB video for VAEs without callbacks; no decoder
modification is needed. This whole-clip path is not automatically enabled:
ordinary decoders already use GPU-direct saving and may not benefit.
To overlap encoding with existing incremental decoding, a native VAE can declare
`supports_decode_on_frames = True` and accept `decode(..., on_frames=callback)`.
Emit read-only `[1, 3, T, H, W]` runs in presentation order, only after overlap
blending and cropping are final. Concatenating these runs must exactly reproduce
the normal decode. Batched decoders can emit the complete batch once; the shared
MP4 path currently only accepts a single output.

Match the model's existing normalization, dtype, and uint8 conversion order.
Audio must be available before opening the shared encoder. Keep component-use
ordering identical across ranks, including ranks that do not write output.
Encoder failures must retain the regular decode result for saving afterward.

An untiled decoder may emit once at completion, reducing CPU frame materialization
but not overlapping encoding with decode. Do not enable temporal tiling just to
gain overlap: it can change the decoded video. Compare callback-on and callback-off
with identical tiling, audio, encoding settings, and full request timing.

## Conditioning reuse

Use the native `TextEncoder` / `ImageEncoder` base classes (or `EncoderTensorParallelMixin`) and call encoders through `encoder(...)`. This preserves the shared conditioning cache, module hooks, and encoder TP/folding group. A replicated custom encoder can use `ConditioningEncoderMixin`; do not apply it to a module with hidden mutable state or random sampling in `forward()`.

The standard `TextEncodingStage` caches postprocessed embeddings, conditioning masks, sequence lengths, and pooled outputs instead of unused intermediate hidden states. Keep its postprocessing deterministic. When adding a stage-level `cached_encoder_call`, place deterministic preprocessing and component preparation inside the compute callback and give the stage a `namespace`. The namespace avoids a duplicate full encoder entry while preserving nested vision-method caches. Declare conditional component uses with `start_at_stage_entry=False`, so the executor cannot load weights before checking the cache. Keep calling `encoder(...)` inside the callback to preserve hooks and parallel-group handling. After retrieving the conditioning, call `finish_unused_declared_component()` to release weights retained by warmup or the previous request when no encoder use began; an active use remains owned by the residency manager. Batch-DP retains per-copy caches. A gathered group result may skip encoding and the output gather only after hit consensus across the whole replica; a miss keeps every rank in the normal gather path.

For a custom VAE, apply `cached_vae_encode` only to the deterministic encode method returning a tensor or posterior. Keep posterior sampling, normalization, initial noise, scheduler state, and request-specific KV dictionaries outside that boundary. Unsupported outputs bypass caching; explicitly register a tensor-only posterior container with `register_conditioning_container` when needed. Never register an autoregressive cache or a session object as a posterior container.

For integrated models without a separate encoder, use `cached_conditioning` on a pure conditioning method, as in Cosmos3's understanding pathway or SenseNova-U1's reference-image features. Every rank in the current encoder TP group must enter that method together. Do not decorate the noisy-image or denoising path.

Prefer these function boundaries to whole-stage deduplication. A stage may also write per-request metadata, advance RNG state, release materials, or execute collectives; these actions must still run for each request. The executor gives each grouped or batched stage a temporary device-result scope, using the same keys and invalidation as the cross-request cache. Use `share_in_group=True` only for consumed tensors that remain read-only across requests; containers are copied. Other outputs get private tensor snapshots with a bounded temporary budget. The scope ends at stage exit, including exceptions, and remains available with `--disable-conditioning-cache`.

Wrap negative encoding in `prefer_conditioning_cache()` to prioritize reusable conditioning. At a consumed `cached_encoder_call` boundary with a stage namespace and `share_in_group=True`, this keeps a private device snapshot across requests, including library encoders and gathered batch-DP results. Hits skip encoder preparation and postprocessing, with the same rank consensus and invalidation as CPU entries. Device and CPU entries share one byte and entry budget; raw intermediate encoder states remain on the CPU. Avoid adding a separate model-owned negative cache.

Do not put `Req`, scheduler instances, sampled latents, or session state into a cross-request cache. Keep model-specific grouped execution for parallel work distribution and material ownership. Preserve batch shapes and padding when matching batched encoder calls; per-row regrouping needs separate numerical validation.

The common `TextEncodingStage` retains stage deduplication to avoid repeated tokenization and stage bookkeeping. If you override its `forward`, declare a complete stage-output contract or set `deduplicated_output_fields = ()` and use conditioning-result reuse. Do not inherit the common stage's output list when your stage also writes model-specific metadata. Keep request-local containers independent even when their tensors are shared.

Test cache-on versus cache-off with identical seeds, changed prompts/masks/reference pixels (including alpha), downstream in-place mutations, changed weights, and rank-local eviction under supported parallel groups. Also exercise grouped requests through the executor with a zero or undersized cache budget: check encoder call counts, per-request metadata, output ownership, and group cleanup on failure. Include the new model in the [conditioning cache coverage](/docs/sglang-diffusion/caching-acceleration#coverage-and-limits).

Preserve existing grouped-request encoding reuse when cross-request caching is unavailable. Use `cross_request=False` for boundaries that support only group-local reuse, such as library fallback encoders and gathered batch-DP outputs. FSDP scopes allow consumed-output group reuse while bypassing nested encoder caches. A boundary containing collectives needs hit consensus across every participating rank, including FSDP shards and encoder DP copies; an encoder TP group alone may be insufficient. Test these bypass paths and single-rank invalidation before removing stage deduplication.

## Choose a Pipeline Shape

SGLang-Diffusion uses `ComposedPipelineBase` to wire stages together. Most
native pipelines should choose the least invasive stage shape that preserves the
runtime semantics.

| Shape | Use when | Layout |
| --- | --- | --- |
| Native stages | Text/image encoding, latent prep, timestep prep, denoising, and decoding match existing helpers | `add_standard_t2i_stages()`, `add_standard_ti2i_stages()`, or a similar helper |
| Native-stage subclass | One stage has model-specific details, but the stage boundary and batch contract still match an existing native stage | `{Model}TextEncodingStage(TextEncodingStage) -> LatentPreparationStage -> TimestepPreparationStage -> DenoisingStage -> DecodingStage` |
| Custom single-purpose stage | One step has a different state owner or batch-field lifecycle and cannot cleanly inherit from a native stage | Native stages with one `{Model}{Purpose}Stage` inserted or substituted |
| Aggregated custom stage | Several preparation steps are inseparable in the reference pipeline and cannot be split without fragile duplicate state | `{Model}BeforeDenoisingStage -> DenoisingStage -> DecodingStage` |

Prefer this order:

1. **Use native stages directly.** This keeps the model on shared code paths for
   offload, component readiness, profiling, disaggregation, batching, and future
   stage-level optimizations.
2. **Subclass the narrowest native stage.** If only prompt processing differs,
   inherit from `TextEncodingStage`. If only latent setup, timestep setup,
   denoising, or decode differs, inherit from that specific native stage. Preserve
   the existing input/output fields whenever possible.
3. **Add a custom single-purpose stage only when no native stage contract fits.**
   Keep the stage owner narrow: one stage should own one coherent transformation,
   such as a custom condition assembly step or a model-specific policy/action
   bridge.
4. **Use an aggregated `BeforeDenoisingStage` only as a last resort.** This is the
   least preferred shape because it hides multiple runtime responsibilities in
   one stage, increases code size and review cost, and bypasses shared hooks for
   offload, profiling, disaggregation, batching, and future stage-level
   optimizations.

Custom sampling loops must call `self.check_cancelled(batch)` between sampling
steps, including inner steps of chunked generation. For grouped requests, pass
the full request list. Every participating replica rank must reach the same
checkpoints in the same order, outside CUDA graph capture. Progress bars only
report progress; changing their update frequency must not change cancellation.
Executors check between stages, including rank-only stages, and unwind component
residency on cancellation. Do not call collective checks from rank-only helpers
or background output threads.

## Implement the Pieces

### 1. Sampling Params

Create request parameters only for values users can set at runtime.

```python
# python/sglang/multimodal_gen/configs/sample/my_model.py
from dataclasses import dataclass

from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams


@dataclass
class MyModelSamplingParams(SamplingParams):
    guidance_scale: float = 4.0
    num_inference_steps: int = 28
```

### 2. Pipeline Config

`PipelineConfig` is where shared denoising and decoding stages get model-specific
callbacks.

```python
# python/sglang/multimodal_gen/configs/pipeline_configs/my_model.py
from dataclasses import dataclass, field


@dataclass
class MyModelPipelineConfig(ImagePipelineConfig):
    task_type: ModelTaskType = ModelTaskType.T2I
    should_use_guidance: bool = True
    dit_config: DiTConfig = field(default_factory=MyModelDiTConfig)
    vae_config: VAEConfig = field(default_factory=MyModelVAEConfig)

    def prepare_pos_cond_kwargs(self, batch, device, rotary_emb, dtype):
        # Extra DiT forward() kwargs only. DenoisingStage already passes
        # hidden_states, timestep and encoder_hidden_states (from get_pos_prompt_embeds).
        return {}

    def prepare_neg_cond_kwargs(self, batch, device, rotary_emb, dtype):
        return {}
```

Return only the extra kwargs your DiT `forward()` needs beyond `hidden_states`, `timestep` and `encoder_hidden_states`; override `get_pos_prompt_embeds`/`get_neg_prompt_embeds` to change the text embeddings passed.

### 3. Pipeline Wiring

Use the standard helper when the model fits it.

```python
# python/sglang/multimodal_gen/runtime/pipelines/my_model.py
class MyModelPipeline(LoRAPipeline, ComposedPipelineBase):
    pipeline_name = "MyModelPipeline"

    _required_config_modules = [
        "text_encoder",
        "tokenizer",
        "transformer",
        "scheduler",
        "vae",
    ]

    def create_pipeline_stages(self, server_args: ServerArgs):
        self.add_standard_t2i_stages()


EntryClass = [MyModelPipeline]
```

When a standard helper is not enough, first check whether only one native stage
needs model-specific behavior. In that case, subclass that stage and keep the
rest of the pipeline standard. For example, custom tokenization or prompt-window
logic should usually inherit from `TextEncodingStage` directly.

```python
class MyModelPipeline(LoRAPipeline, ComposedPipelineBase):
    pipeline_name = "MyModelPipeline"

    _required_config_modules = [
        "text_encoder",
        "tokenizer",
        "transformer",
        "scheduler",
        "vae",
    ]

    def create_pipeline_stages(self, server_args: ServerArgs):
        self.add_stage(InputValidationStage())
        self.add_stage_factory(
            RoleType.ENCODER,
            lambda: MyModelTextEncodingStage(
                text_encoder=self.get_module("text_encoder"),
                tokenizer=self.get_module("tokenizer"),
            ),
            "my_model_text_encoding_stage",
        )
        self.add_standard_latent_preparation_stage()
        self.add_standard_timestep_preparation_stage()
        self.add_standard_denoising_stage()
        self.add_standard_decoding_stage()


EntryClass = [MyModelPipeline]
```

Use a custom single-purpose stage only when the reference pipeline has one step
that cannot be represented cleanly by a hook or native-stage subclass. Keep the
custom stage narrow and reuse native stages before and after it.

For [declarative disaggregation](/docs/sglang-diffusion/disaggregation/stage-contracts#declaring-stage-boundaries),
expose `stage_specs` with stable stage names and the components each stage needs.
Sequential groups can transfer request context without listing individual
fields; parallel branches require complete input/output field contracts.
Register stage factories so unselected stages are not constructed, and make
custom loaders honor the selected component set.
Use colocation constraints for non-transferable state rather than adding a new
hardcoded role. The standard decoding helper separates VAE decoding from
`PostprocessStage`; keep file writing and HTTP formatting outside model transforms.

```python
class MyModelPipeline(LoRAPipeline, ComposedPipelineBase):
    pipeline_name = "MyModelPipeline"

    _required_config_modules = [
        "text_encoder",
        "tokenizer",
        "transformer",
        "scheduler",
        "vae",
    ]

    def create_pipeline_stages(self, server_args: ServerArgs):
        self.add_stage(InputValidationStage())
        self.add_standard_text_encoding_stage()
        self.add_stage_factory(
            RoleType.ENCODER,
            lambda: MyModelConditioningStage(
                scheduler=self.get_module("scheduler"),
                vae=self.get_module("vae"),
            ),
            "my_model_conditioning_stage",
        )
        self.add_standard_latent_preparation_stage()
        self.add_standard_timestep_preparation_stage()
        self.add_standard_denoising_stage()
        self.add_standard_decoding_stage()


EntryClass = [MyModelPipeline]
```

Use an aggregated `BeforeDenoisingStage` only when the reference pipeline couples
several preparation steps so tightly that splitting them would require fragile
duplicate state or extra synchronization. Do not start with this shape.

```python
class MyModelPipeline(LoRAPipeline, ComposedPipelineBase):
    pipeline_name = "MyModelPipeline"

    _required_config_modules = [
        "text_encoder",
        "tokenizer",
        "transformer",
        "scheduler",
        "vae",
    ]

    def create_pipeline_stages(self, server_args: ServerArgs):
        self.add_stage(InputValidationStage())
        self.add_stage(
            MyModelBeforeDenoisingStage(
                text_encoder=self.get_module("text_encoder"),
                tokenizer=self.get_module("tokenizer"),
                scheduler=self.get_module("scheduler"),
                vae=self.get_module("vae"),
            )
        )
        self.add_standard_denoising_stage()
        self.add_standard_decoding_stage()


EntryClass = [MyModelPipeline]
```

#### Reuse component loaders

Most components should keep the default loader for their role (transformer,
text encoder, VAE, scheduler, or tokenizer). For an auxiliary module that accepts
`model_cls(**config)` and loads an unchanged state dict, select
`PlainStateDictComponentLoader` instead of adding a model-specific loader class:

```python
from sglang.multimodal_gen.runtime.loader.component_loaders.component_loader import (
    PlainStateDictComponentLoader,
)


class MyModelPipeline(ComposedPipelineBase):
    _required_config_modules = ["transformer", "queryformer", "text_projection"]
    component_loaders = {
        "queryformer": PlainStateDictComponentLoader,
        "text_projection": PlainStateDictComponentLoader,
    }

    # Wire the stages as in the examples above.
```

The mapping uses exact pipeline component names, including aliases declared in
`_extra_config_module_map`. It is local to this pipeline; omitted components keep
their existing dispatch. An explicitly selected loader fails on errors instead
of falling back to a different implementation.

Register each module through `EntryClass` in its model file, or
`ModelRegistry.register_model` for an out-of-tree package. The shared loader:

- Resolves the registered class from `config.json`'s `_class_name`, falling back
  to the architecture in `model_index.json`, and passes non-metadata config
  fields to its constructor.
- Loads a single safetensors file or an indexed sharded checkpoint using the
  shared checkpoint selector, with strict key and shape checks.
- Honors exact overrides such as `--component-weights-paths.queryformer PATH`
  and `--component-precisions.queryformer bf16`. Precision defaults to the
  pipeline's `dit_precision`.
- Leaves eval mode and final CPU/GPU placement to the shared loading lifecycle.
  It does not implement TP/FSDP weight sharding, quantization, or direct GPU
  loading. Explicit quantization and direct-GPU-loading overrides are rejected.

Keep a specialized loader when the component needs a config-object constructor,
weight remapping or fusion, sharding, or a non-standard checkpoint format. Such
a loader can also be selected through `component_loaders`; registering a model
alone does not opt it into the plain state-dict protocol.

### 4. Last-Resort Before-Denoising Stage

A `BeforeDenoisingStage` is not a catch-all replacement for the native stages.
Use it when the model has custom latent packing, conditioning assembly, timestep
preparation, or request-local state that does not fit `LatentPreparationStage` or
`TimestepPreparationStage`, and only after checking whether the work can be a
native-stage subclass or a custom single-purpose stage. If the difference is
prompt handling, subclass `TextEncodingStage` instead.

A proper `BeforeDenoisingStage` should populate the batch fields consumed by
`DenoisingStage`.

```python
class MyModelBeforeDenoisingStage(PipelineStage):
    @torch.no_grad()
    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        prompt_embeds, negative_prompt_embeds = self._encode_prompt(batch)
        latents = self._prepare_latents(batch)
        timesteps, sigmas = self._prepare_timesteps(batch)

        batch.prompt_embeds = [prompt_embeds]
        batch.negative_prompt_embeds = [negative_prompt_embeds]
        batch.latents = latents
        batch.timesteps = timesteps
        batch.num_inference_steps = len(timesteps)
        batch.sigmas = sigmas.tolist()
        batch.raw_latent_shape = latents.shape
        return batch
```

Required fields for `DenoisingStage`:

| Field | Notes |
| --- | --- |
| `batch.latents` | Initial latent tensor, including any packing required by the model. |
| `batch.timesteps` | Timestep tensor in the exact order used by the reference pipeline. |
| `batch.sigmas` | Python list when the scheduler expects sigma values. |
| `batch.prompt_embeds` | Positive embeddings, wrapped in a list. |
| `batch.negative_prompt_embeds` | Negative embeddings, wrapped in a list when CFG is used. |
| `batch.num_inference_steps` | Number of denoising iterations. |
| `batch.raw_latent_shape` | Original latent shape before packing, if decode needs it. |
| `batch.generator` | Set by `InputValidationStage`. A pipeline that skips that stage has to create it. |

### 5. Distributed and memory integration

Single-GPU parity is only the first milestone. Complete native support also
requires:

- **Encoder and DiT TP/SP:** use native parallel projections and sharded weight
  loading for TP, and `USPAttention` for SP. Handle masks, RoPE, padding, and
  output gathering without falling back to a replicated full model. TP and SP
  must work together.
- **VAE parallel decode:** subclass `ParallelTiledVAE`, or reuse an existing
  native base with the same contract. Support tiled and `spatial_shard` decode
  through `DecodingStage` and the shared decode group. Reuse
  `runtime/layers/parallel_conv.py` and
  `runtime/models/vaes/parallel/diffusers_spatial.py` where applicable.
- **Layerwise offload:** every loaded neural module must inherit
  `LayerwiseOffloadableModuleMixin` and list all repeated block paths in
  `layer_names`. Set `layerwise_offload_dit_group_enabled = False` for non-DiT
  modules. Component CPU offload is not a substitute.

See `wanvideo.py` and `qwen_image.py` for DiT TP/SP, `gemma_3.py` for encoder TP
and offload, and `autoencoder_kl_qwenimage.py` or `ltx_2_vae.py` for VAE decode.

For a projection over independently sharded inputs, such as concatenated
attention and MLP outputs, use
`RowParallelLinear(attn_dim + mlp_dim, out_dim, input_sizes=[attn_dim, mlp_dim])`.
Pass each segment's **full, pre-TP width**. Each width must be divisible by TP,
and the input must already contain the rank-local segments. The shared loader
selects the matching checkpoint columns; do not replace parameter loaders in
the model. Keep `input_sizes=None` for an ordinary contiguous input shard.

The Diffusers backend is compatibility-first and does not need to meet this
native integration contract.

### 6. Registry

Define a `register()` function in `configs/pipeline_configs/{model}.py`. The
runtime auto-discovers it on startup and calls it to register the sampling
params and pipeline config.

```python
# python/sglang/multimodal_gen/configs/pipeline_configs/my_model.py
def register():
    from sglang.multimodal_gen.registry import register_configs

    register_configs(
        sampling_param_cls=MyModelSamplingParams,
        pipeline_config_cls=MyModelPipelineConfig,
        hf_model_paths=["org/my-model"],
        model_detectors=[lambda hf_id: "my-model" in hf_id.lower()],
    )
```

`model_detectors` matches a model path or `model_index.json` `_class_name` when
the Hugging Face path varies; see `wan.py` or `qwen_image21.py` for real
examples. The pipeline file is discovered through its `EntryClass`; do not add
a second pipeline registry unless the existing registry requires it.

## Verify the Port

Use one deterministic prompt and seed while comparing with the reference
implementation.

1. Run a single-GPU smoke test and check that the output contains coherent
   content.
2. Compare latent scale and shift, timestep order, sigma values, and conditioning
   kwargs against Diffusers or the official implementation.
3. Compare VAE decode separately, including tiled and multi-GPU `spatial_shard`.
4. Run encoder and DiT TP, SP, combined TP x SP, and
   `--layerwise-offload-components all`; compare with the single-GPU resident
   baseline.
5. If the model supports LoRA, CFG parallelism, or disaggregation, test each
   feature explicitly.
6. Document public checkpoint IDs, launch commands, and limitations in the
   [Diffusion Cookbook](/cookbook/diffusion/intro) and update the examples.
   Register new recipes in `docs/docs.json`, then run
   `node docs/scripts/gen_cookbook_model_index.mjs` to refresh the directory.

Common failure points:

- Wrong latent scale or shift.
- Reversed or dtype-mismatched timesteps.
- Missing negative embeddings when CFG is enabled.
- Conditioning kwarg names mismatched with the DiT `forward()`.
- Rotary embedding shape or style mismatch.
- Decoding packed latents without restoring `raw_latent_shape`.

## PR Checklist

- [ ] Reused an existing family, stage, module, scheduler, or VAE wherever
      possible.
- [ ] Kept the new-model touch surface small and justified any extra files.
- [ ] Added `SamplingParams`, `PipelineConfig`, pipeline wiring, DiT module, and
      registry entry when native support is needed.
- [ ] Confirmed `pipeline_name` matches the Diffusers `model_index.json`
      `_class_name` when applicable.
- [ ] Confirmed `_required_config_modules` matches the model repo.
- [ ] Verified image or video quality against a reference output.
- [ ] Completed the distributed and memory integration checks above.
- [ ] Tested CFG parallelism and distributed serving paths when they apply.


## Declare multiple task types

Keep `PipelineConfig.task_type` as the default task. To let one configured
pipeline serve several tasks, declare its capabilities as a class variable:

```python
from dataclasses import dataclass
from typing import ClassVar

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.task_type import ModelTaskType


@dataclass
class MultiTaskPipelineConfig(PipelineConfig):
    task_type: ModelTaskType = ModelTaskType.T2V
    supported_task_types: ClassVar[tuple[ModelTaskType, ...]] = (
        ModelTaskType.T2I,
        ModelTaskType.I2I,
        ModelTaskType.T2V,
        ModelTaskType.I2V,
    )
```

The declaration must be nonempty, contain no duplicates, and include the
configured default. Existing pipelines that omit it retain the singleton
`(task_type,)`. Override `get_supported_task_types()` if capabilities depend
on the loaded checkpoint or configuration, preserving these invariants.
Flat CLI/Python `task_type` arguments select the request. To change the
configured default, use `pipeline_config={"task_type": ModelTaskType.I2V}`
(or its serialized configuration), choosing a supported task.

Capabilities describe implemented execution paths; declaring a task does not
load additional components or implement conditioning and decoding for it.

Requests carry `SamplingParams.task_type`, accepting an enum or its name
(case-insensitive). Admission resolves it to an enum and derives the output
`data_type`. Explicit tasks must belong to the supported set and match the
HTTP endpoint's output type. Without an explicit task, admission filters by
output type and conditioning inputs, prefers a compatible default, then
selects a unique compatible alternative. Python/CLI requests also prefer the
default's output type among alternatives. Ambiguous requests must specify
`task_type`. No request changes the shared configuration.

Use the admitted `batch.task_type` in model stages when behavior depends on
the request. Shared stages use `get_request_task_type(batch, pipeline_config)`
to preserve compatibility with direct callers that have no resolved task.
Audit model-specific frame adjustment, reference loading, latent construction,
and decoding for assumptions about the server default. Declare the union of
components used by all supported tasks in stage residency metadata. Synthetic
warmup uses the default task; provide the pipeline's warmup hook when that task
needs model-specific reference inputs. Dynamic batching compares the admitted
task along with the other sampling fields.

`I2I` and `I2V` require image input; `T2I` and `T2V` reject it. Existing `TI2I`
and `TI2V` retain optional image conditioning. `V2V` and `F2V` require video
input; `F2V` denotes video-prefix conditioning. Models own the details of
prefix length and temporal alignment. Pipelines with explicit capabilities
reject video input for tasks that do not accept it; legacy singleton pipelines
retain their model-owned video checks.

See [request task selection](/docs/sglang-diffusion/api/openai_api#select-a-request-task)
for the HTTP interface. Test task selection, invalid inputs, discovery,
serialization, batching, and alternating tasks on one running server.
