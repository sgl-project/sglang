---
title: CLI reference
sidebarTitle: CLI
description: Run one-off generation tasks and launch the HTTP server from the command line.
---
Use the CLI for one-off generation with `sglang generate` or to start a persistent HTTP server with `sglang serve`.

### Overlay repos for non-diffusers models

If `--model-path` points to a supported non-diffusers source repo, SGLang can resolve it
through a self-hosted overlay repo.

SGLang first checks a built-in overlay registry. Concrete built-in mappings can be added over time without changing the CLI surface.

Override example:

```bash Command
export SGLANG_DIFFUSION_MODEL_OVERLAY_REGISTRY='{
  "Wan-AI/Wan2.2-S2V-14B": {
    "overlay_repo_id": "your-org/Wan2.2-S2V-14B-overlay",
    "overlay_revision": "main"
  }
}'
```

Use a trusted overlay: it can run a custom materializer when preparing the model.
See the [Wan2.2 speech-to-video example](/cookbook/diffusion/Wan/Wan2.2#speech-to-video-offline)
for a pinned overlay and a complete offline generation command.

You can also pass the overlay repo itself as `--model-path` if it contains `_overlay/overlay_manifest.json`.

Notes:
1. `SGLANG_DIFFUSION_MODEL_OVERLAY_REGISTRY` is only an optional override for
development and debugging. It accepts either a JSON object or a path to a JSON
file, and can extend or replace built-in entries for the current process.
2. On the first load, SGLang will:
   - download overlay metadata from the overlay repo
   - download the required files from the original source repo
   - materialize a local standard component repo under `~/.cache/sgl_diffusion/materialized_models/`
3. Later loads reuse the materialized local repo. The materialized repo is what the runtime loads as a normal componentized model directory.


## Quick Start

### Generate

```bash Command
sglang generate \
  --model-path Qwen/Qwen-Image \
  --prompt "A beautiful sunset over the mountains" \
  --save-output
```

### Serve

```bash Command
sglang serve \
  --model-path Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
  --num-gpus 4 \
  --ulysses-degree 2 \
  --ring-degree 2 \
  --port 30010
```

For request and response examples, see [OpenAI-Compatible API](/docs/sglang-diffusion/api/openai_api).

<Tip>
Use `sglang generate --help` and `sglang serve --help` for the full argument list. The CLI help output is the source of truth for exhaustive flags.
</Tip>

## Common Options

### Model and runtime

- `--model-path {MODEL}`: model path or Hugging Face model ID
- `--model-id {ID}`: select the registered configuration for a local checkpoint. Use the full Hugging Face ID (e.g. `Qwen/Qwen-Image`) or a short name that identifies one configuration (e.g. `Qwen-Image`).
- `--served-model-name {NAME}`: stable model name exposed by serving APIs. Defaults to `--model-id` when set, otherwise `--model-path`.
- `--model-variant {NAME}`: semantic checkpoint variant to load when one model repository contains multiple weight partitions. The pipeline maps this stable name to the repository layout before loading; for example, MiniMax-H3 accepts `fl2va` and `ref2va`, `fl2va+ref2va` to keep both transformers in one server and run each request on the one for its task (see [One server for both partitions](/cookbook/diffusion/MiniMax/MiniMax-H3#one-server-for-both-partitions)), or `hybrid` with explicit merged transformer weights to serve all three tasks (see the [H3 cookbook](/cookbook/diffusion/MiniMax/MiniMax-H3#singularity-hybrid-weights)). This is a server/load-time choice, unlike a request's `task`.
- `--minimax-h3-adaln-cache-path {FILE}`: advanced MiniMax-H3-only inference cache. It replaces the checkpoint's AdaLN projection weights with precomputed outputs and only accepts requests whose exact FP32 timestep plan is included in the cache. It requires unquantized weights and the matching model variant.
- `--minimax-h3-adaln-online {true,false}`: rebuild MiniMax-H3 AdaLN outputs from the checkpoint on demand instead of keeping the 24.2 GiB of `adaln_proj` weights resident. Video schedules may vary; image releases retain their fixed PDD schedule. Requires the unquantized native-layout checkpoint. Built plans live in a GPU slab with per-plan LRU eviction; the optional pinned-host cache lets evicted schedules swap back in over PCIe instead of re-reading the checkpoint.
- `--minimax-h3-adaln-plan-width {N}`: widest timestep plan the online slab is sized for (Auto: 4 for video, 2 for image; t2va needs 2, fl2va 3).
- `--minimax-h3-adaln-host-cache-gb {GB}`: pinned host memory per rank caching built AdaLN plans (Auto: 8 GB, or 0 for image releases whose fixed plans all fit on the GPU). Explicit values are preserved; 0 disables the tier. A 50-step schedule needs about 0.9 (t2va) / 1.33 (fl2va) / 1.77 (ref2va) GB; over-capacity plan sets simply recompute. Expert escape hatches (GPU slot count, experimental fp32 rebuild) are the `SGLANG_DIFFUSION_MINIMAX_H3_ADALN_*` environment variables.
- `--model-subfolder {PATH}`: advanced direct override for a component subfolder inside the model repository. Prefer `--model-variant` when the pipeline exposes semantic routing. If both are supplied, they must resolve to the same weight partition.
- `--lora-path {PATH}` and `--lora-nickname {NAME}`: load a LoRA adapter from a local path, Hugging Face repo/subfolder, or exact Hub file URL
- `--lora-weight-name {FILE}`: select one adapter file from a repository that contains multiple LoRA revisions. The Hub download is filtered to that file plus JSON metadata, so unused weights are not downloaded.
- `--lora-alpha {N}`: supply the training alpha when a single-file adapter omits both per-layer alpha tensors and `adapter_config.json`. Do not set it when the adapter already records alpha metadata.
- PEFT `adapter_config.json` semantics are applied automatically for named adapter slots, RSLoRA, and per-layer `alpha_pattern`. Adapters that require unsupported auxiliary parameters or runtime behavior, such as DoRA, fail before weight injection instead of silently using ordinary LoRA math.
- `--lora-paths {NAME=PATH ...}`: adapters a request can select in its `lora` field (see [per-request LoRA](/docs/sglang-diffusion/api/openai_api#per-request-lora)). Each is a local file or Hugging Face repo, loaded the first time a request uses it.
- `--max-device-loras {N}`: adapters kept in device memory at once (default 8). Loading another evicts the least recently used request adapter; the server's own adapters stay.
- `--allow-request-lora-paths`: let a request's `lora` field load any local path or Hugging Face repo, not only registered adapters. Loading an adapter otherwise takes the admin key, so enable it only for trusted clients.
- `--lora-merge-mode {auto|merge|dynamic}`: choose how LoRA is applied. `auto` normally merges regular weights, but keeps FSDP-sharded weights and supported packed weights that cannot merge in place dynamic. It also stays dynamic when an estimate shows that merging would round away more than 50% of the update's norm, including with multiple adapters. `merge` forces merging where supported; `dynamic` applies the active adapters at forward time. See [LoRA management](/docs/sglang-diffusion/api/openai_api#lora-management) to activate multiple adapters through the API.
- `--num-gpus {N}`: number of GPUs to use
- `--numa-node {N} [N ...]`: NUMA node for each GPU worker, the i-th value for the worker on local GPU i. When unset, each worker binds its CPUs and host memory to its GPU's NUMA node on multi-socket hosts, as srt does (CPUs only without `CAP_SYS_NICE`); set `SGLANG_AUTO_NUMA_BIND=0` to turn that off. Unbound workers on a two-socket host (e.g. GB200/GB300) can drift to the other socket, which slows host-bound steps and makes latency vary run to run.
- `--performance-mode {manual|auto|speed|memory}` / `--mode`: preset for latency/throughput and memory defaults. `auto` is the default and dispatches residency from selected-GPU headroom and workload type: image DiTs stay resident above the 45 GiB threshold, while video DiT placement remains model-specific. It uses FSDP only for validated DiT-offload replacement paths. `speed` keeps `torch.compile` disabled unless a model-specific deployment config opts in after validation; pass `--enable-torch-compile true` to enable it explicitly. Use `manual` to keep performance-related server args under explicit user control. Explicit offload, FSDP, and parallelism flags take precedence in all modes.
- `--direct-gpu-weight-loading {true|false}`: opt into direct GPU loading for an unquantized, GPU-resident, TP=1 DiT by materializing its complete checkpoint state dict on GPU. Compatible tensors become parameter storage without another GPU copy, while tensors requiring transforms can still need temporary allocations. It is disabled by default; startup time and peak GPU memory remain model-dependent, so benchmark the target model before deployment. It is incompatible with DiT CPU/layerwise offload and FSDP.
- `--tp-size {N}`: tensor parallelism size. Depending on the pipeline, it can shard the DiT, one or more encoders, or both.
- `--pp-size {N}`: pipeline-parallel stages for the DiT. Each stage builds and loads a contiguous share of the DiT blocks; see [Pipeline parallelism](/docs/sglang-diffusion/parallelism#pipeline-parallelism) for supported models and limits.
- `--sp-degree {N}`: sequence parallelism size
- `--dp-size {N}` (alias `--data-parallel-size`): number of data-parallel replicas. Each replica is a full copy of the engine on `num_gpus / N` GPUs with its own ingress; generation requests round-robin across replicas, realtime sessions stick to the replica holding their state, and control operations (weights, LoRA, memory occupation, shutdown) apply to every replica. Combines with the other parallelism axes (`num_gpus = dp × cfg × tp × sp`); monolithic serving only.
- `--ulysses-degree {N}` and `--ring-degree {N}`: USP parallelism controls
- `--kv-gather-degree {N}`: sequence-parallel degree that splits rows inside attention and exchanges with one K/V all-gather (queries stay local) instead of Ulysses all-to-all. Non-causal attention only; does not compose with `--ulysses-degree`/`--ring-degree` yet. When no SP degree is set explicitly, `sp_degree=2` defaults to `kv_gather_degree=2` (its measured-win zone) and higher degrees default to Ulysses when the DiT's attention heads divide by `sp_degree`, and to K/V gather otherwise; under that auto assignment, attention calls the gather path cannot take fall back to the Ulysses exchange, while an explicit degree fails instead of degrading.
- `--enable-cfg-parallel {true|false}`: enable or explicitly disable CFG parallelism. Requests that disable CFG remain valid on a CFG-parallel server, but extra CFG ranks redundantly recompute the single active branch.
- `--encoder-parallel {auto|fold|dp|replicate}`: how native encoders use the GPUs in each DiT replica. `auto` TP-folds a native text/image encoder wide enough to benefit, selects batch DP for an explicitly supported native text encoder when it can engage, and otherwise keeps the existing encoder TP layout; `fold` shards native text/image encoders across the full replica whenever dimensions allow; `dp` splits a batched encode across supported native text encoder copies and composes with encoder TP; `replicate` disables folding and batch DP. Encoder collectives never cross `--dp-size` replicas. See [Encoder Parallelism](/docs/sglang-diffusion/encoder_parallel).
- `--warmup-mode {off|request|server}`: control startup warmup for `sglang serve`; `off` skips warmup, `request` primes the request path, and `server` runs a full synthetic server warmup before serving traffic
- `--enable-torch-compile {true|false}`: compile native diffusion hot paths. When no warmup mode is configured, this also enables server warmup so first real requests do not pay compile latency.
- `--offload-during-compile {true|false}`: when compile warmup is active, temporarily layerwise-offload DiT weights and move resident non-DiT components off-device so `max-autotune` fits on tighter-memory GPUs; the configured serving residency is restored before real traffic. Skipped under existing layerwise offload, Cache-DiT, or FSDP.
- `--enable-breakable-cuda-graph {true|false}`: capture supported DiT forwards as breakable CUDA graph segments to reduce launch overhead. Each served shape is captured separately at warmup: pass every served resolution in `--warmup-resolutions` (and the frame count in `--warmup-num-frames` for video), otherwise only the model default shape is captured and other shapes run eager. Unset, it is on for `LTX2TwoStagePipeline` on LTX-2/LTX-2.3 when CUDA serving on GPUs with at least 130 GiB keeps the DiTs resident (server warmup; no torch.compile, Cache-DiT, batching, or `--lora-path`; LTX-2.3 in `resident` mode, its default on those GPUs). On a model outside the validated list it stays enabled with a warning; compare outputs against eager. If the startup warmup captures no graph (the model's denoising stage does not use BCG), the server warns that it runs eager. BCG stores independent graphs for each quality level. The primary warmup uses `lossless` by default or the quality chosen with `--warmup-sampling-params`; unmatched requests run eagerly.
- `--bcg-extra-warmup-sampling-params JSON [JSON ...]` runs additional sampling configurations at each explicit `--warmup-resolutions` size before the server becomes ready. Each JSON object independently overrides model defaults. For example, a service using a primary lossless single output can also warm lossless two-output requests and high-quality single outputs with `--bcg-extra-warmup-sampling-params '{"quality":"lossless","num_outputs_per_prompt":2}' '{"quality":"high"}'`. Extra captures consume startup time and graph memory.
- `--bcg-text-buckets {N...}`: prompt-length padding buckets for breakable CUDA graph capture/replay reuse.
- `--attention-backend {BACKEND}`: attention backend for native SGLang and diffusers pipelines
- `--enable-vae-conv3d-winograd {true,false}` controls approximate BF16 Winograd decoding for `quality="high"` on eligible Wan2.2 and Cosmos3 VAEs. When omitted, it is enabled only for single-GPU FastWan 5B on Hopper with at least 128 GiB, outside `memory` mode. It trades extra memory and a slower first decode for lower steady-state latency. `exact` and `lossless` never use Winograd, even when explicitly enabled.
- `--enable-attention-backend-autotune {true|false}`: for SGLang-native pipelines, benchmark compatible attention backends on each layer's first sufficiently large input and keep a backend only when it is both numerically compatible and measurably faster. Disabled by default and currently validated on SM90 and SM12x. Explicit `--attention-backend`, component overrides, and model-required backends are never replaced.
- `--component-attention-backends {MAP}`: per-component attention backend overrides, for example `text_encoder=torch_sdpa,transformer=fa`. A key may carry a `.self` or `.cross` role suffix to override one kind of attention only, for example `transformer.cross=fa`
- `--attention-backend-config {CONFIG}`: attention backend configuration as a JSON/YAML file path, JSON string, or comma-separated `key=value` pairs. See [Attention Backends](/docs/sglang-diffusion/attention_backends#configuration) for backend-specific options.
- `--srt-encoder-url {HTTPADDRESS}`: address of SGLang srt server with AR model for GLM-Image like models. See [Models with AR Stage](/docs/sglang-diffusion/models_with_ar).
- `--srt-encoder-timeout {SECONDS}`: Timeout in seconds for HTTP requests to the SGLang encoder server
- `--srt-encoder-connection-timeout {SECONDS}`: TCP connection timeout in seconds for SGLang encoder server
- `--scheduler-rpc-timeout {SECONDS}`: optional end-to-end deadline for an internal scheduler RPC, including scheduler queue time. It is unset by default so valid long-running and queued video jobs are not failed by the transport layer. Set it only when the deployment requires a bounded request deadline; caller cancellation and server shutdown remain effective without it.
  Local shared-memory reply files are cleaned up when the RPC completes, fails, or is cancelled; timing out does not abort GPU work already in flight. A hard process kill cannot run this cleanup, so isolate `/dev/shm` per deployment rather than sharing it across unrelated services.
- `--request-time-limit {SECONDS|TASK=SECONDS} ...`: mark the server unhealthy when a request executes past its limit, queue time excluded. Off by default. See [Request time limit](#request-time-limit).
- `--sleep-on-idle`: reduce idle scheduler CPU usage by waiting for socket events. Disabled by default, matching SRT, to minimize idle-to-active wake-up latency. Applies only to monolithic serving with one rank per DP replica; TP/SP/CFG multi-rank replicas keep polling. Each wait ends when a message arrives, a pending allocator-cache release is due, or one second elapses. Active generation is unchanged; benchmark low-QPS tail latency before enabling it in latency-sensitive deployments.
- `--enable-trace`: export OpenTelemetry traces for the diffusion scheduler and worker stages.
- `--otlp-traces-endpoint {HOST:PORT}`: OTLP collector endpoint used with `--enable-trace` (default: `localhost:4317`).
- `--otlp-service-name {NAME}`: `service.name` attached to exported traces. Resolution order is this flag, `OTEL_SERVICE_NAME`, then `sglang-diffusion`.
- `--enable-metrics`: expose Prometheus metrics at `/metrics` (default: disabled). Includes request counts, queue time, host-side stage timing and LoRA state, separated by role and DP replica. See [Production metrics](/docs/sglang-diffusion/production_metrics) for metric semantics and disaggregated scraping.
- `--api-key {KEY}`: require `Authorization: Bearer {KEY}` on every endpoint except `/health`, `/health_generate`, and `/metrics` (default: unset, no key needed).
- `--admin-api-key {KEY}`: unlock the admin endpoints (`/update_weights_from_*`, `/get_weights_checksum`, `/release_memory_occupation`, `/resume_memory_occupation`, `/v1/set_lora`, `/v1/merge_lora_weights`, `/v1/unmerge_lora_weights`, `/start_profile`, `/stop_profile`). They answer HTTP 403 until it is set, and `--api-key` does not unlock them. Defaults to `SGLANG_ADMIN_API_KEY`.
- `--pe-server-url {HTTPADDRESS}`: url of SGLang server hosting the PE model (e.g., for ERNIE-Image). See [Models with Prompt Enhancement](/docs/sglang-diffusion/models_with_pe).
- `--prompt-enhancer-config {JSON_FILE}`: configure an independent SRT LLM/VLM for opt-in HTTP prompt rewriting. Requests use `enhance_prompt=true`; no enhancer runs by default. See [Prompt enhancement](/docs/sglang-diffusion/models_with_pe).

Keep internal scheduler ports on a trusted network: they use Python pickle,
not an authenticated public API. On a monolithic scheduler, malformed payloads
in valid request envelopes receive an error without discarding other requests
received in the same poll.
This isolation does not make untrusted pickle safe or recover from GPU failures.

### Disaggregated serving

Experimental [stage deployments](/docs/sglang-diffusion/disaggregation/stage-deployments) place named stage groups from a JSON file instead of the preset roles below. Do not combine the two.

- `--stage-deployment {JSON_PATH}`: stage contracts and named role placement. Without a worker selector, launches the coordinator and existing generation API.
- `--stage-node {NAME}`: launch all worker processes assigned to this node, using their declared server arguments.
- `--stage-role {NAME}` and `--stage-endpoint {TCP_ENDPOINT}`: launch one named worker using its own CLI arguments instead of the node launcher.
- `--disagg-max-slots-per-instance {N}`: retained results per stage worker and coordinator request capacity (default: 8).

- `--disagg-role {monolithic|encoder|prompt_encoder|image_encoder|denoiser|decoder|server}`: select the stages run by this process. `monolithic` is the default; the split `prompt_encoder` and `image_encoder` roles currently support FLUX.3 Image.
- `--disagg-server-addr {TCP_ENDPOINT}`: head scheduler endpoint used by workers for registration and result routing.
- `--encoder-urls {ENDPOINTS}`: combined encoder pool on the head. For split encoding, replace it with both `--prompt-encoder-urls` and `--image-encoder-urls`; do not mix the two topologies.
- `--denoiser-urls {ENDPOINTS}` and `--decoder-urls {ENDPOINTS}`: downstream worker pools on the head. Each pool URL flag accepts a quoted, semicolon-separated list of TCP endpoints.
- `--disagg-p2p-hostname {HOST}` and `--disagg-ib-device {DEVICE}`: worker address and optional RDMA device for tensor transfers. The advertised worker address and scheduler port must match its entry in the head's URL list.
- `--disagg-transfer-pool-size {BYTES}`: transfer buffer per worker (default: 268435456 bytes). Include space for incoming tensors, outgoing tensors, and preallocated receive slots.

See [Disaggregated diffusion](/docs/sglang-diffusion/disaggregation#flux3-split-encoding)
for deployment commands, ports, and the validation scope. Generation and editing
still use the existing image APIs; encoding is not exposed as a standalone API.

### Sampling and output

- `--prompt {PROMPT}` and `--negative-prompt {PROMPT}`
- `--image-path {PATH} [{PATH} ...]`: input image(s) for image-to-video or image-to-image generation
- `--num-inference-steps {STEPS}` and `--seed {SEED}`
- `--num-outputs-per-prompt {N}` / `--num-outputs {N}`: generate multiple outputs for each prompt. A scalar seed expands as `seed + output_index`.
- `--quality {exact,lossless,high}`: cumulative request-level optimization tier. `lossless` (default) runs every fast path that keeps the reference math and the precision of every operand, moving only where the rounding happens; it does not enable quantization, sparsity, caching, or another approximate path. `exact` restricts it to the fast paths that reproduce the reference's rounding exactly, so output is bit-identical in the same environment -- ask for it when a run has to be reproducible. `high` includes the complete `lossless` set and may also enable model-owned approximate optimizations. `extra-high` is accepted as the former name of `lossless`. Separately configured quantization, attention, or caching options still apply. Support and validation constraints are model-specific.
- `skip_softmax_params` (online request only): explicitly enables lossy BLASST/Skip-Softmax attention for compatible FA self-attention layers. See [Attention Backends](../attention_backends#request-scoped-skip-softmax).
- `--height {HEIGHT}`, `--width {WIDTH}`, `--num-frames {N}`, `--fps {FPS}`
- `--output-path {PATH}`, `--output-file-name {NAME}`, `--save-output`, `--return-frames`
  The default image/video filename is independent of the prompt and input media name.
  Set `--output-file-name` when a downstream tool needs a predictable filename.

For frame interpolation and upscaling, see [Post-Processing](/docs/sglang-diffusion/api/post_processing).

### Quantization

Component checkpoint paths are selected separately, so changing DiT precision
never silently changes prompt embeddings. The component-scoped forms are the
canonical interface for any component key from `model_index.json` or a native
pipeline's registered module name:

| Intent | Canonical option | Convenience alias | Behavior |
| --- | --- | --- | --- |
| Replace a component | `--component-paths.<component> {MODEL}` | `--<component>-path {MODEL}` | Load the replacement component's configuration and weights |
| Replace only its weights | `--component-weights-paths.<component> {WEIGHTS}` | `--<component>-weights-path {WEIGHTS}` | Retain the base component configuration and replace its weights |
| Select component precision | `--component-precisions.<component> {DTYPE}` | — | Use a loader-supported exact parameter and execution dtype |
| Direct-load an eligible component | `--component-direct-gpu-weight-loading.<component>` | None | Set `false` to force normal loading or `true` to request direct GPU loading for a resident component. |
| Quantize an unquantized component online | `--component-quantizations.<component> {METHOD}` | `--<component>-quantization {METHOD}` | Apply a method supported by that component's native loader |
| Keep selected component layers unquantized | `--component-quantization-ignored-layers.<component> {PATTERN...}` | None | Pass component-local ignored-layer patterns to its online quantizer |

On a single NVIDIA B200, the native MiniMax-H3 video VAE and Wan2.1 480p
T2V/I2V VAEs automatically load local FP32 weights through a CPU file mapping,
uploading each tensor into its parameter storage. CPU/layerwise offload, FSDP,
component overrides and other devices keep their existing defaults. An explicit
`SGLANG_USE_RUNAI_MODEL_STREAMER=1` leaves automatic mmap loading off.
For another supported resident CUDA VAE, select the same reader explicitly with
`SGLANG_USE_RUNAI_MODEL_STREAMER=0` and
`--component-direct-gpu-weight-loading.vae true` (use the actual component name).

For example, pair any replacement text-encoder configuration with a separate
single-file checkpoint as follows:

```bash
--component-paths.text_encoder COMPONENT_REPO_OR_DIRECTORY \
--component-weights-paths.text_encoder WEIGHTS_FILE_OR_REPO_FILE
```

The transformer-specific `--transformer-weights-path` spelling remains
supported for the primary DiT. Do not mechanically replace it with
`--component-weights-paths.transformer`: the component-scoped form requires an
actual component name, which is pipeline-specific. Use `--quantization` only
to override the method inferred by the transformer loader, and
`--quantization-ignored-layers` to keep matching transformer layers
unquantized during online quantization. `--quantization-overrides
{PATTERN}={METHOD}...` routes matching transformer layers to a different online
method than `--quantization` selects, first matching entry winning; see
[Mixing Formats Per Layer](/docs/sglang-diffusion/quantization#mixing-formats-per-layer).

For a native text encoder:

- `--component-paths.text_encoder {MODEL}` replaces the text-encoder checkpoint; `--text-encoder-path {MODEL}` is its shorter alias
- `--component-quantizations.text_encoder {METHOD}` applies supported online quantization to an unquantized native encoder; pair it with `--component-quantization-ignored-layers.text_encoder {PATTERN...}` when selected layers must remain unquantized
- Quantization metadata is auto-detected from that checkpoint. The native loader accepts compatible serialized formats without a model-name allowlist and rejects implementations that do not construct the required quantized layers.

The same contract applies to every weighted component: path routing is generic,
while quantized materialization is capability-based. Native auxiliary loaders
whose current materializer expects plain state dicts reject unsupported
quantization metadata before model construction. See
[Quantized Component Repositories](/docs/sglang-diffusion/quantization#quantized-component-repositories)
for the current component matrix. A model cookbook is the source of truth for
published, model-specific checkpoint examples; for example, all H3 sources and
their exact overlays are kept in one
[MiniMax-H3 compatibility table](/cookbook/diffusion/MiniMax/MiniMax-H3#checkpoint-and-adapter-formats).

Exact precision overrides are capability-based. Native text and image encoders,
standard VAE components, and native plain-state components support them;
other component loaders reject the option instead of accepting a dtype that
their execution stage would not honor.

Direct-GPU loading is also capability-based. The existing
`--direct-gpu-weight-loading` remains the primary DiT path. The component form
currently supports standard native `vae` and `video_vae` state dicts on CUDA:
it streams each safetensors tensor directly to the resident
module, rather than materializing a complete CPU state dict. It rejects custom
Diffusers `auto_map` classes, quantized checkpoints, tied state entries, and
any component-offload or layerwise-offload placement.

Component overrides accept a local component directory, a standalone Hub
repository, or a Hub component subfolder written as `owner/repo/subfolder`.
For transformer and native encoder loaders, an explicit weight filename keeps
the base component configuration and replaces only its weights; the selected
file format must still be supported by that loader.

For supported realtime causal video models, `--kv-cache-quant {off|int4|int2}`
compresses completed KV-cache chunks independently of transformer weight
quantization. It is lossy and disabled by default.

See [Realtime and Causal Video Models](/docs/sglang-diffusion/realtime_models) for the runtime and
model scope, and [Quantization](/docs/sglang-diffusion/quantization) for supported quantization
families and examples.

### Request logging

Request logging is **off by default**. To enable it, pass `--log-requests`.
`--log-requests-level` controls which fields are included; setting a level alone
does not enable logging. This is independent of the server's `--log-level`.

| Request log level | What is recorded |
| --- | --- |
| `0` (default) | Request IDs, with latency and error status on completion. |
| `1` | Level 0 plus sampling parameters, including the seed, resolution and step count. |
| `2` | Level 1 plus prompt and negative prompt. For text longer than 2,048 characters, only the first and last 1,024 are kept. |
| `3` | Level 2 with full prompt text. |

No level includes raw embeddings. For production, leave request logging off or
use level 0. To record the seed without the prompt on synthetic test requests,
pass `--log-requests --log-requests-level 1`.
Choose `--log-requests-format text|json` (default: `text`) and
`--log-requests-target` (e.g. `stdout` or a log directory) as needed.
With text request logs targeting stdout, the worker also includes the seed
(level 1+) and prompts (level 2+) in its `Sampling params:` summary.

### Private media serving

**What the server enforces.** By default, callers of the same HTTP worker share
its media jobs. For example, two clients of `GET /v1/videos` see the same job
list. This is intended for one trusted service, not unrelated customers.

With `--media-gateway-key-file /run/secrets/media-gateway-key`, each job belongs
to the tenant identified by the gateway. If tenant A creates a video, tenant B
cannot list, retrieve, download or delete it through this API. Looking up A's ID
returns the same 404 as an unknown ID. Clients in the *same* tenant still share
jobs. Records are local to the worker process: route follow-up requests to the
replica that created the job.

**What the deployer must configure.** The worker authenticates the gateway, not
end users. On every HTTP replica and on the gateway, mount the same random
32-byte key encoded as 64 hex digits. The gateway must authenticate the caller,
strip incoming `X-SGLang-Gateway-Key` and `X-SGLang-Tenant` headers, and set its
own key and stable tenant ID (1–128 letters, digits, underscores or hyphens).
Keep the key out of logs, use TLS, restrict worker access to the gateway, and
roll replicas on key rotation.

Only the OpenAI image, video and mesh routes are exposed in this mode, plus
unauthenticated health and liveness probes. Publish only the routes you need;
keep scheduler, admin, profiling, metrics and realtime endpoints private.
The listener accepts sampling options and media uploads, not client-selected
paths, remote media URLs, diagnostics or backend-specific kwargs. Set limits
on upload size, decoded dimensions, runtime and concurrency at ingress.
Tenant checks do not protect direct access to stored files or cloud URLs:
restrict storage access separately. Use separate deployments and credentials
for mutually untrusted workloads unless the other data and control paths are isolated.

**What is retained.** Tenant isolation controls *who* can access a job, not *how
long* its data exists.

- **Synchronous images:** With `--input-save-path "" --output-path ""`, cloud
  upload disabled and `response_format="b64_json"`, the image API returns the
  generated image in the response without saving an output file. Uploaded edit
  inputs may use temporary storage during the request. The worker still keeps
  job metadata in memory.
- **Async video and mesh:** Successful delivery requires a persistent output
  directory or a successful cloud upload. Deleting the API job removes its
  record, not the published files, objects or backups. Configure their lifetimes
  in your storage system.
- **Outside the worker:** Disable request-body capture in gateways, traces and
  error reporting. Keep buckets private. `Cache-Control: private, no-store`
  is not access control or an end-to-end zero-retention guarantee.

## Configuration Files

Use `--config` to load JSON or YAML configuration. Command-line flags override values from the config file.

```bash Command
sglang generate --config config.yaml
```

Example:

```yaml Config
model_path: FastVideo/FastHunyuan-diffusers
prompt: A beautiful woman in a red dress walking down a street
output_path: outputs/
num_gpus: 2
sp_degree: 2
tp_size: 1
num_frames: 45
height: 720
width: 1280
num_inference_steps: 6
seed: 1024
fps: 24
dit_precision: bf16
vae_precision: fp16
vae_tiling: true
vae_sp: true
enable_torch_compile: false
```

HunyuanVideo and FastHunyuan use tiled VAE decode by default so multi-GPU runs
distribute VAE tiles instead of selecting spatial-shard decode. At
HunyuanVideo's supported 960×544×77 shape, spatial-shard decode can consume
99.8 GiB per rank before requesting another 49.61 GiB causal mask. At
FastHunyuan's default 1280×720×125 shape, the mask alone would require
197.75 GiB. You can still override the policy with
`--vae-config.parallel-decode-mode`, but `spatial` and `spatial_shard` should
only be used for smaller validated shapes.

## Generate

`sglang generate` runs a single generation job and exits when the job finishes.

```bash Command
sglang generate \
  --model-path Wan-AI/Wan2.2-T2V-A14B-Diffusers \
  --text-encoder-cpu-offload \
  --pin-cpu-memory \
  --num-gpus 4 \
  --ulysses-degree 2 \
  --ring-degree 2 \
  --prompt "A curious raccoon" \
  --save-output \
  --output-path outputs \
  --output-file-name "a-curious-raccoon.mp4"
```

<Note>
HTTP server-only arguments are ignored by `sglang generate`.
</Note>

For supported native pipelines, set `SGLANG_CACHE_DIT_ENABLED=true` to enable Cache-DiT. It can run with DiT layerwise offload; it cannot run with FSDP. For the diffusers backend, use `--backend diffusers --cache-dit-config ...`. See [Cache-DiT](/docs/sglang-diffusion/cache_dit).

Native conditioning reuse is enabled by default, independently of Cache-DiT:

- `--disable-conditioning-cache`: disable cross-request text/image conditioning reuse and VAE posterior caching. Reuse within a grouped stage remains enabled.
- `--conditioning-cache-max-size-mb {MiB}`: shared CPU and device LRU capacity per executor/rank, default `512`; `0` disables cross-request caching. Consumed negative text conditioning stays on its original device; other entries live on the CPU. The cache bypasses oversized outputs.

See [conditioning cache](/docs/sglang-diffusion/caching-acceleration#conditioning-cache) for model coverage, invalidation, and the distinction between cold and repeated-input latency.

For supported image pipelines, breakable CUDA graph can be enabled with `--enable-breakable-cuda-graph`, but you must declare every served resolution in `--warmup-resolutions` so warmup captures matching graph signatures.

LongCat-Image is supported by this path. Its DiT always consumes a fixed
512-token prompt body, so different prompt lengths reuse the same graph without
model-specific padding. For a 1024x1024 deployment, use:

```bash Command
sglang serve --model-path meituan-longcat/LongCat-Image \
  --enable-breakable-cuda-graph \
  --warmup-resolutions 1024x1024 \
  --enable-torch-compile false \
  --port 30010
```

SANA-Video supports the same path for fixed-shape serving. Its default text
stage emits a fixed 300-token prompt shape, so the runtime reuses one graph
across prompt lengths without padding it to a generic text bucket. BCG also
requires the serving frame count to match warmup; the example captures the
model's default 81-frame signature:

```bash Command
sglang serve \
  --model-path Efficient-Large-Model/SANA-Video_2B_480p_diffusers \
  --enable-breakable-cuda-graph \
  --warmup-resolutions 832x480 \
  --enable-torch-compile false \
  --port 30010
```

### Component Residency

Use `--component-residency COMPONENT=MODE` to assign one runtime residency mode to each native pipeline component:

```bash Command
sglang generate \
  --model-path Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
  --component-residency all=resident text_encoder=layerwise-offload vae=component-offload \
  --prompt "A quiet city street after rain"
```

The available modes are:

- `resident`: keep the complete component on the accelerator.
- `component-offload`: keep the complete component on CPU between uses, moving it to the accelerator before each declared use and back to CPU afterward.
- `snapshot-offload`: retain CPU parameter storage while a complete component runs on GPU. At the end of a use, restore the CPU parameters instead of copying GPU weights back. Mutable buffers still move back to CPU.
- `layerwise-offload`: keep component weights on CPU and stream its declared layers during execution.

Selectors match exact loaded component keys from `model_index.json`, including names such as `transformer_2`, `audio_vae`, and `connectors`. The group selectors `dit`, `text_encoder`, `image_encoder`, and `vae` are also available, together with `all`. An exact key overrides a matching group, and a group overrides `all`. Components without a matching canonical selector retain their explicit legacy setting or automatic/model default.

The existing `--dit-cpu-offload`, `--text-encoder-cpu-offload`, `--image-encoder-cpu-offload`, `--vae-cpu-offload`, and `--cpu-offload-components` options remain supported. New and legacy options may be mixed: `--component-residency` wins only for components it matches, while unmatched legacy settings remain effective. Legacy layerwise selectors take precedence over legacy component-offload selectors for the same component. Explicit `--dit-layerwise-offload false` makes the DiT resident unless another explicit DiT selector, such as `--dit-cpu-offload true` or `--component-residency dit=component-offload`, selects a different mode.

Explicit component placement also applies during warmup and request cleanup. Pipeline
preferences cannot keep or reload an explicitly offloaded component merely to
prepare for the next request. An explicitly `resident` component remains resident.
This applies to matching exact, group, and `all` selectors, as well as legacy
offload options. Components without an explicit placement may still use the
pipeline's warmup retention and request-end preload preferences. Selecting one component does
not disable those preferences for other components. On-demand loading and
prefetch for upcoming uses within a request are unchanged; explicit offload may
therefore add weight-transfer latency to the first real request after warmup.

Layerwise selection is strict. A native weighted component selected for `layerwise-offload` must declare its layer structure; otherwise startup fails with the unsupported component name instead of silently changing modes. Explicit non-resident placement also requires a request-time component-use declaration, so it cannot silently select a module that the pipeline does not manage. FSDP applies only to resident components. The Diffusers backend supports only pipeline-wide `all=resident` and `all=component-offload`.

On NVIDIA CUDA GPUs with separate host and device memory, `component-offload`
preserves existing checkpoint mappings when host headroom cannot accommodate a
weight copy, every parameter is file-backed, and the dtype already matches.
Swap-out restores those CPU views without weight
D2H or a new pinned copy; mutable buffers still return to CPU. Ordinary, partially
mapped, and dtype-converted weights keep the low-host-memory transfer path, without
retaining a CPU weight copy during GPU execution. Shared-memory GPUs are unchanged.
Mapped pages still consume physical RAM when resident and can count toward a
container's memory limit; avoiding a new host allocation does not mean zero RAM use.
When host memory is sufficient, the normal transfer path remains enabled: its
pinned swap-out storage can make subsequent H2D faster than rereading a mapping.
Preserving mappings is a memory-pressure fallback, not an unconditional latency win.

Breakable CUDA graphs require a resident DiT. Explicit DiT offload with
`--enable-breakable-cuda-graph` is rejected; auto-selected DiT offload disables graph
capture with a warning. Offloading an encoder or VAE does not impose this restriction.

#### Snapshot offload

On NVIDIA CUDA GPUs with separate host and device memory, explicitly select
`--component-residency vae=snapshot-offload` to avoid repeated weight D2H transfers.
Use this explicit mode to retain ordinary CPU weights as well as checkpoint mappings.

Snapshot offload retains a full host copy during GPU execution. With
`--pin-cpu-memory` enabled (the default), it shares a per-worker host pin budget
with layerwise offload. The budget divides host headroom among node-local GPU
workers. Layerwise initialization claims its allowance first;
snapshot weights use the remainder. Shared parameter storage is pinned once and
reused across requests; its allowance is returned when the storage is released.
Pinning also checks current host headroom, including the cgroup limit.

Weights that do not fit the budget, or have pinning disabled, retain their
existing CPU storage. Checkpoint mmap stays file-backed unless pinning, dtype
conversion, or weight mutation materializes a copy. Pageable H2D can be slower,
and pinning temporarily needs space for both the original and pinned storage.
This budget limits new pinned weight allocations, not total process RAM or the
CUDA host allocator's cache. Benchmark repeated requests with the actual host
storage and workload; avoiding D2H does not guarantee an end-to-end speedup.

The whole component must still fit on GPU. Unlike layerwise offload with all layers
retained across denoising steps, snapshot offload does not require a layer-structure
declaration and also covers parameters outside transformer blocks. Weight updates,
LoRA merge/unmerge, and sleep restore the CPU weights before mutation or release.
FSDP-managed components, shared-memory GPUs, and snapshot-offloaded DiTs with
breakable CUDA graphs are not supported.

### Layerwise Offload Tuning

Use layerwise offload when a component does not fit comfortably in GPU memory. The compatibility options `--dit-layerwise-offload` and `--layerwise-offload-components` remain available (`--layerwise-offload-modules` is an alias), while new deployments can select the mode directly:

```bash Command
sglang generate \
  --model-path Wan-AI/Wan2.2-T2V-A14B-Diffusers \
  --component-residency transformer=layerwise-offload text_encoder=layerwise-offload \
  --dit-offload-prefetch-size 0 \
  --prompt "A quiet city street after rain"
```

Values passed to the compatibility option `--layerwise-offload-components` must match loaded component keys, such as `transformer`, `text_encoder`, `image_encoder`, `vae`, `condition_image_encoder`, `spatial_upsampler`, or `vocoder`. Its `default` group selects text encoders, image encoders, and VAEs. Use `all` to select every layerwise-offloadable component.

Layerwise tuning options such as `--dit-offload-prefetch-size`, `--dit-layerwise-resident-layers`, `--dit-layerwise-residency-policy`, and `--dit-layerwise-residency-lifetime` continue to control the streamed layer working set. Prefer the smallest component set that solves the memory issue because layerwise offload can increase latency. DiT layerwise offload can run with Cache-DiT: skipped blocks are not streamed, and the first layer after a skip may sync-load. Cache-DiT remains incompatible with FSDP.

Those four set the default for every streamed component. To give one component its own values, use the `component=value` forms, which also accept JSON:

```bash
sglang serve --model-path <MODEL> \
  --layerwise-offload-components dit,text_encoder \
  --layerwise-prefetch-size text_encoder=2 \
  --layerwise-resident-layers transformer=4 \
  --layerwise-residency-policy transformer=strided \
  --layerwise-residency-lifetime transformer=permanent
```

The `component=value` maps take the loaded component's name — `transformer`, `text_encoder`, `video_vae` — not a group alias: `--layerwise-offload-components` understands `dit`, but `--layerwise-resident-layers dit=4` matches no component and is silently ignored.

- `--layerwise-prefetch-size`: how many layers to fetch ahead. Fractional values are a share of the stack, `>= 1` an absolute count. Deeper prefetch overlaps more of the transfer with compute, at the cost of staging buffers.
- `--layerwise-resident-layers`: how many layers stay on the GPU instead of being streamed. Fractional values are a share of the stack. Resident layers pay for a component that runs its layers many times per request — a DiT across the denoise steps, a video VAE across the latent chunks — and do nothing for one that runs them once per request, such as a text encoder.
- `--layerwise-residency-policy`: `leading` keeps the first layers, `strided` spreads them across the stack so the transfers do not arrive as one burst.
- `--layerwise-residency-lifetime`: how long the resident layers stay. `stage` (default) places them when the component's stage starts running its layers for a request and releases them when that stage finishes, so they are transferred once per request and keep a copy in host memory. `permanent` places them at load time, keeps no host copy, and never releases them: one transfer for the life of the server. `forward`, the earlier name of `stage`, is still accepted.

A component without an entry keeps the group default, so adding these options changes nothing until one is set. All of these trade VRAM for transfer. The lifetime decides *whose* VRAM: with `stage`, only the component that is running holds its resident layers, so the peak is the largest single component's set; with `permanent`, every component's resident layers are on the GPU at once, so the peak is their sum. Pick `permanent` when that sum fits alongside the activations — it also frees the pinned host memory the copies would have held — and `stage` when it does not. Measure before raising any of them.

## Serve

`sglang serve` starts the HTTP server and keeps the model loaded for repeated requests.

```bash Command
sglang serve \
  --model-path Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
  --text-encoder-cpu-offload \
  --pin-cpu-memory \
  --num-gpus 4 \
  --ulysses-degree 2 \
  --ring-degree 2 \
  --port 30010
```

### MP4 encoding

MP4 output uses CPU libx264 by default. Set `SGLANG_USE_NVENC=1` before launching
`sglang serve` or `sglang generate` to try hardware H.264 encoding on supported
NVIDIA GPUs with PyNvVideoCodec installed. An explicit `--x264-preset` or
`--output-quality maximum` keeps the x264 path.

`--quality` controls model inference, not file compression. Selecting `high`
does not enable NVENC, and `lossless` does not imply a lossless MP4. Enabling
NVENC can change the decoded pixels and file size even with the same VAE frames.

### Asynchronous output saving

Use `--async-output-save` to overlap output saving with the next request during
native NVIDIA CUDA serving. It is disabled by default. See
[Asynchronous output saving](/docs/sglang-diffusion/performance-optimization#asynchronous-output-saving)
for an example, eligible requests, and the response latency and memory tradeoffs.

### Temporary media

For ephemeral media, set `TMPDIR` to an existing, writable, absolute directory
private to the service instance. The HTTP temporary media helper, remote video
loader and Wan S2V input downloads use that directory or fail; they do not
silently switch volumes. Wan S2V no longer caches downloads between requests.
For repeated offline runs, pass a local file you own. Explicitly configured
input and output directories and cloud objects are persistent, not scratch.

Request cleanup cannot run after a process is killed. Let the supervisor own
the scratch volume; do not sweep a shared directory while another replica
might still be using it. For example, in a systemd template service:

```ini
[Service]
RuntimeDirectory=sgld-media-%i
RuntimeDirectoryMode=0700
RuntimeDirectoryPreserve=no
Environment=TMPDIR=/run/sgld-media-%i
```

[systemd](https://www.freedesktop.org/software/systemd/man/latest/systemd.exec.html#RuntimeDirectoryPreserve=)
removes the directory when the unit stops. On Kubernetes, a per-Pod
[`emptyDir`](https://kubernetes.io/docs/concepts/storage/volumes/#emptydir)
survives container restarts and is removed when the Pod is removed. Neither
mechanism expires objects in external storage or guarantees secure erasure.

### Graceful shutdown

Set `--http-graceful-shutdown-timeout 30` to allow up to 30 seconds for open HTTP
connections and request tasks to finish after shutdown begins. At the deadline,
unfinished HTTP tasks are cancelled, including uploads that have not sent their
complete request body. The default is unset (wait indefinitely); `0` cancels
outstanding HTTP tasks without waiting.

This controls HTTP draining only, not the full process shutdown time or an
inference deadline. Application cleanup and GPU worker teardown can take longer;
allow for them in your orchestrator's termination grace period. It does not make
asynchronous video jobs durable or guarantee that queued jobs finish before
shutdown. Use `--scheduler-rpc-timeout` separately to bound scheduler reply waits.

### Health endpoints

SGLang Diffusion separates process liveness from inference readiness:

| Endpoint | Success condition | Recommended use |
| --- | --- | --- |
| `GET /liveness` | The HTTP server is accepting requests. It remains `200` during server warmup. | Kubernetes liveness probe |
| `GET /health` | Server-based synthetic warmup has completed, tracked local workers are alive, and the local broker and any disaggregation routing loop are running. Returns `503` otherwise. | Startup and readiness probes |
| `GET /health_generate` | Compatibility alias for `/health`. It does not currently issue a generation request in SGLang Diffusion. | Existing integrations only |

With `--warmup-mode off` or `--warmup-mode request`, `/health` returns `200`
once the HTTP server starts, provided its local backend is running; those modes
do not promise that compilation or other first-request work has completed. If
server-based warmup fails, the server terminates instead of reporting ready.

For standard serving (including `--webui`) and locally launched disaggregated
pools, losing any tracked worker makes `/health` return `503`; `/liveness`
continues to report HTTP availability. The same applies when the local offline
broker or disaggregation routing loop exits, even if its process is still alive.
The broker replies to malformed jobs and inference errors without stopping;
an unrecoverable socket receive or send error stops it and makes the server unready.
A local monitor checks these components once per
second, fails outstanding scheduler requests, and rejects new POST requests with
`503`, even without an RPC timeout. Completed job status and content remain
readable until the server stops. Remove the instance from routing and restart
the whole server; workers and in-flight jobs are not automatically recovered.

An allocator OOM during a multi-rank forward terminates the affected worker:
other ranks may still be inside collectives, so continuing the next request is
unsafe. Single-GPU replicas, including independent DP replicas, retain normal
request-level OOM handling. The monitor does not detect arbitrary hangs (see
[Request time limit](#request-time-limit) for requests that stop making progress),
unusable CUDA contexts, or workers on other machines. A standalone disaggregation router
does not own remote worker processes and cannot validate their health through this
check; it only validates its own routing loop and broker.

Do not use `/health` as a liveness probe: a long server warmup can legitimately
keep it at `503` for several minutes.

`/liveness`, `/health`, `/health_generate`, and `/metrics` never need a key, so
probes work unchanged with `--api-key`.

### Request time limit

A hung kernel or collective blocks the workers without logging anything, and the
worker processes stay alive, so `/health` keeps returning `200`. Set
`--request-time-limit 120` to mark the server unhealthy when a request executes
for more than 120 seconds. Time spent queued behind other requests does not
count, and warmup requests are not timed. A `TASK=SECONDS` entry limits one task
of a model that names its request tasks (MiniMax-H3: `t2va`, `fl2va`, `ref2va`)
and can follow a limit for everything else: `--request-time-limit 90 ref2va=120`.
The limit is off by default and is not available with disaggregated roles.

When a request passes its limit, the server logs the request id, task, stage and
denoising step, asks every local worker to write the Python stacks of all its
threads to stderr, and takes the path of a lost worker: `/health` returns `503`,
outstanding scheduler requests fail, and new POST requests are rejected with
`503`. The hung request is not aborted; remove the instance from routing and
restart the whole server. `--scheduler-rpc-timeout` is a different bound: it
fails one caller's wait, queue time included, and leaves `/health` unchanged.

### Client media sources

Requests can name input media by HTTP(S) URL (`image_path`, `video_path`,
`input_reference`, `control_path`, model-specific condition URIs, and so on).
The server downloads them under the same policy and flags as the LLM server
(see [Server Arguments](/docs/advanced_features/server_arguments)):

- A media host that resolves to a private, loopback, or link-local address
  (such as `169.254.169.254`) is rejected, on the first URL and on every
  redirect. Pass `--allow-private-media-hosts` to fetch media from a private
  network.
- `--allowed-media-domains HOST [HOST ...]` restricts media URLs to these exact
  hostnames; an allowlisted host may resolve to a private address.
- `--media-url-max-file-size-mb` caps one download. The default is `512`
  (videos), larger than the LLM server's `64`; `0` disables the limit.
- `--media-url-timeout` is the time budget of one download, redirects and
  body included. A download stops when it runs out, even when the server
  sends the body slowly.

Media downloads connect directly to the checked origin address, never through
a proxy: when the server environment sets an HTTP(S) proxy, include trusted
media origins in `NO_PROXY`, or their downloads fail.

The request-level check covers `image_path`, `video_path`, `video_url`,
`input_reference`, `reference_url`, and `control_path`: other schemes such as
`file:` or `ftp:`, and FFmpeg protocol strings such as `subfile,...:http:...`,
are rejected with HTTP 400. MiniMax-H3 condition URIs also accept local
`file:`, inline data, and tar-member references.

For client-supplied local media, use these Diffusion server flags:

- `--allowed-local-media-paths PATH [PATH ...]` permits individual files or
  directories and their descendants. An explicit empty list denies local files.
- `--no-allow-local-media-files` denies client-supplied local files, including
  files under configured roots. By default local files are enabled. Setting
  `--allowed-media-domains` disables them unless you also specify local roots.
- `--media-url-max-file-size-mb` also caps each client-supplied local file.

The frontend reads an authorized file through the shared media policy and
gives the decoder a request-owned copy. Background video jobs keep their copy
until job cleanup. Configure `TMPDIR` on storage accessible to every process
that consumes these files. Multipart uploads remain available when local files
are disabled. An uploaded file's path grants no access to a subsequent request.
Model assets configured by the operator remain available to the pipeline.

### Cloud Storage

SGLang Diffusion can upload generated images and videos to S3-compatible object storage after generation.

On AWS, assign the serving workload an IAM role scoped to its output bucket.
Leave both SGLang credential variables unset so [Boto3](https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html)
can obtain and refresh the role's temporary credentials.

The video exporter and MiniMax H3 launch their local FFmpeg/FFprobe processes
with executable and library paths, locale, temporary-directory, device and
thread settings. They do not copy arbitrary service environment variables into
these children. Custom codec wrappers should not depend on storage credentials.
This is not a sandbox: use separate identities and filesystem and network
restrictions for workloads that do not trust each other. Third-party libraries
that launch their own processes are outside this guarantee.

```bash Command
export SGLANG_CLOUD_STORAGE_TYPE=s3
export SGLANG_S3_BUCKET_NAME=my-bucket
```

For an S3-compatible service such as MinIO, set `SGLANG_S3_ENDPOINT_URL`.
If the service requires an explicit key pair, supply `SGLANG_S3_ACCESS_KEY_ID`
and `SGLANG_S3_SECRET_ACCESS_KEY` through your deployment's secret manager.
See [Environment Variables](/docs/sglang-diffusion/environment_variables) for all options.

The returned object URL is not presigned. For private outputs, keep the bucket
private and authorize downloads separately from the uploader.

Cancellation waits for active uploads to finish before request cleanup can remove
their source files. Allow for the storage SDK's timeouts and retries in your
shutdown grace period. Cancellation does not roll back objects already uploaded;
use your bucket's lifecycle rules for object retention.

## Light decoders

A light decoder (the TAESD / TAEHV family) decodes latents with a small
network trained to approximate the model's VAE. It is much cheaper than the
VAE and loses fine detail, so it never runs unless asked for.

Load one beside the VAE at startup, then choose per request:

```bash
sglang serve \
  --model-path Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
  --light-decoder-path lightx2v/Autoencoders/lighttaew2_1.safetensors
```

```bash
curl -s http://127.0.0.1:30000/v1/videos -H "Content-Type: application/json" \
  -d '{"prompt": "A lighthouse beside a calm ocean", "vae_decoder": "light"}'
```

- `vae_decoder` is a request field: `"full"` runs the VAE, `"light"` the light
  decoder. Requests that leave it unset get `--default-vae-decoder` (`full`
  unless set). `sglang generate` takes `--vae-decoder`.
- The choice is independent of `quality`. A quality level only governs how a
  decoder's own math may be optimized; it never switches decoders.
- A light request does not make the VAE resident or run it. The VAE stays
  loaded for full requests and for conditioning encodes.
- `--light-decoder-path` takes a local file or a Hugging Face file reference,
  as `.safetensors`, `.pth`, `.pt` or `.bin`, full or decoder-only. Encoder
  weights are ignored, and missing or unexpected decoder weights fail loading.
- `--light-decoder-arch` names the architecture; most models default to the
  one that matches their latent space. The decoder runs in fp16 on GPUs.

| Model | Default `--light-decoder-arch` | Weights |
| --- | --- | --- |
| Wan2.1, Wan2.2 A14B | `taew2_1` | `lightx2v/Autoencoders/taew2_1.safetensors` |
| Wan2.2 TI2V 5B | `taew2_2` | `lightx2v/Autoencoders/taew2_2.safetensors` |
| MiniMax-H3 | `taeh3` | `taeh3.pth` from [madebyollin/taehv](https://github.com/madebyollin/taehv) |
| HunyuanVideo | `taehv` | `taehv.pth` from madebyollin/taehv |
| LTX-2 | `taeltx2` | `taeltx_2.pth` from madebyollin/taehv |
| FLUX.1 | `taef1` | `taef1_decoder.pth` from [madebyollin/taesd](https://github.com/madebyollin/taesd) |
| FLUX.2 | `taef2` | `taef2_decoder.pth` from madebyollin/taesd |

For Wan2.1, LightX2V's `lightx2v/Autoencoders/lighttaew2_1_v2.safetensors`
with `--light-decoder-arch lighttaew2_1` is closer to the VAE than `taew2_1`.
Its checkpoints read the latents before the model's normalization, so they
need their own architecture name; loading one under `taew2_1` decodes garbage.

Other architectures need `--light-decoder-arch`: `taesd`, `taesdxl`, `taesd3`,
`taeqi2_1` and `taehv1_5`. A pipeline whose decoding stage cannot use a light
decoder refuses `--light-decoder-path` at startup.

## Component Path Overrides

Override individual pipeline components such as `vae`, `transformer`, or `text_encoder` with `--<component>-path`.

```bash Command
sglang serve \
  --model-path black-forest-labs/FLUX.2-dev \
  --vae-path fal/FLUX.2-Tiny-AutoEncoder
```

The component key must match a key in the model's `model_index.json` or a native
pipeline's registered module name. The path must be either a Hugging Face repo
ID or a complete component directory.

Path selection and quantized checkpoint support are separate capabilities. A
pre-quantized component repo must carry its quantization metadata, and the
selected loader must support that serialized format. Native plain-state loaders
fail closed; library-managed components inherit the corresponding Transformers
or Diffusers support. The transformer-specific `--quantization` flag does not
select the format of component checkpoints; their own metadata does. See
[Quantized Component Repositories](/docs/sglang-diffusion/quantization#quantized-component-repositories).

## Component Attention Backend Overrides

Use `--component-attention-backends` when one pipeline component needs a different native attention backend from the global `--attention-backend`.

```bash Command
sglang generate \
  --model-path Lightricks/LTX-2.3 \
  --attention-backend fa \
  --component-attention-backends text_encoder=torch_sdpa
```

The component key must match a pipeline module key such as `text_encoder`, `text_encoder_2`, `transformer`, `transformer_2`, or `connectors`. Component overrides take precedence over the global `--attention-backend` while that component is being constructed and fail if the component cannot satisfy them. A native component may explicitly defer backend selection until first use; components with fixed attention reject the override. Sparse self-attention backends use a compatible dense backend for cross-attention layers. The global backend remains strict for DiT components, while auxiliary components may fall back to a compatible backend. The Diffusers backend supports only the global backend passthrough.

You can also pass dotted CLI entries:

```bash Command
sglang generate \
  --model-path <MODEL_PATH_OR_ID> \
  --component-attention-backends.text_encoder torch_sdpa \
  --component-attention-backends.transformer fa
```

A component key may end in `.self` or `.cross` to override one kind of attention
only. This helps when a backend's per-call overhead pays off for self-attention
but not for the lighter cross-attention:

```bash Command
sglang generate \
  --model-path <MODEL_PATH_OR_ID> \
  --component-attention-backends.transformer.self sage_attn \
  --component-attention-backends.transformer.cross fa
```

A role override outranks the component-wide backend for layers of that role and
is equally strict: it fails the load if it never reaches a layer of that role.
See [Attention Backends](/docs/sglang-diffusion/attention_backends#per-role-overrides).

## Diffusers Backend

Use `--backend diffusers` to force vanilla diffusers pipelines when no native SGLang implementation exists or when a model requires a custom pipeline class.

### Key Options

<table>
  <thead>
    <tr>
      <th>Argument</th>
      <th>Values</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>{"--backend"}</code></td>
      <td><code>auto</code>, <code>sglang</code>, <code>diffusers</code></td>
      <td>Choose native SGLang, force native, or force diffusers</td>
    </tr>
    <tr>
      <td><code>{"--attention-backend"}</code></td>
      <td><code>flash</code>, <code>_flash_3_hub</code>, <code>sage</code>, <code>xformers</code>, <code>native</code></td>
      <td>Attention backend for diffusers pipelines</td>
    </tr>
    <tr>
      <td><code>{"--trust-remote-code"}</code></td>
      <td>flag</td>
      <td>Required for models with custom pipeline classes</td>
    </tr>
    <tr>
      <td><code>{"--vae-tiling"}</code> and <code>{"--vae-slicing"}</code></td>
      <td>flag</td>
      <td>Lower memory usage for VAE decode</td>
    </tr>
    <tr>
      <td><code>{"--dit-precision"}</code> and <code>{"--vae-precision"}</code></td>
      <td><code>fp16</code>, <code>bf16</code>, <code>fp32</code></td>
      <td>Precision controls</td>
    </tr>
    <tr>
      <td><code>{"--enable-torch-compile"}</code></td>
      <td>flag</td>
      <td>Enable <code>torch.compile</code></td>
    </tr>
    <tr>
      <td><code>{"--cache-dit-config"}</code></td>
      <td><code>{"{PATH}"}</code></td>
      <td>Cache-DiT config for diffusers pipelines</td>
    </tr>
  </tbody>
</table>

### Example

```bash
sglang generate \
  --model-path AIDC-AI/Ovis-Image-7B \
  --backend diffusers \
  --trust-remote-code \
  --attention-backend flash \
  --prompt "A serene Japanese garden with cherry blossoms" \
  --height 1024 \
  --width 1024 \
  --num-inference-steps 30 \
  --save-output \
  --output-path outputs \
  --output-file-name ovis_garden.png
```

For pipeline-specific arguments not exposed in the CLI, pass `diffusers_kwargs` in a config file.
