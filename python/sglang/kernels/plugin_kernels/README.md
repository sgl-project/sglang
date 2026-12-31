# `plugin_kernels` — plugin kernel backend

The contracts of external kernel libraries that load as SGLang plugins and
replace a model's step with kernels specialized for one model, configuration
and platform. Today they serve small-batch decode and verify steps; prefill or
high-throughput specializations fit here too. `KernelBackend.PLUGIN` records
them; the [kernels README](../README.md) explains how a backend relates to the
operator groups. These are kernel plugins, not the platform plugins that add a
device.

## Layout

The code is split at the kernel/runtime boundary.

```
kernels/plugin_kernels/      # provider contracts and registration
  megakernel/spec.py         #   shared megakernel contract and target-aware registry
  amd/spec.py                #   AMD monokernel contract and registry
  <hardware>/<model>/        #   thin wrappers around the library's kernels
srt/kernel_plugins/          # SGLang's integration
  model_forward.py           #   ROCm model forwards (experimental)
  megakernel/lifecycle.py     #   platform binding interface and shared lifecycle
  megakernel/binding.py      #   model forward integration and resource ownership
  megakernel/views.py        #   pool, attention and step views
  megakernel/dispatch.py     #   graph-aware step dispatch and fallback
  megakernel/validation.py   #   launch and worker requirement checks
  nvidia/settings.py         #   CUDA provider discovery
  nvidia/adapters.py         #   model adapters for SRT graph runners
  amd/binding.py             #   monokernel integration
```

| Hardware | Server flag | Library |
| --- | --- | --- |
| `nvidia/` | `--enable-megakernel` | [sgl-nvidia-mega](https://github.com/sgl-project/sgl-nvidia-mega) |
| `amd/` | `--enable-amd-monokernel` | [sgl-amd-mono](https://github.com/sgl-project/sgl-amd-mono) |
| `amd/` | `--model-forward-backend mono` ([experimental](#model-forwards-on-rocm)) | [sgl-amd-mono](https://github.com/sgl-project/sgl-amd-mono) |
| `xpu/` | `--enable-xpu-monokernel` | [sgl-kernel-xpu](https://github.com/sgl-project/sgl-kernel-xpu) |

## How a plugin runs

A library registers its specs through the `sglang.srt.plugins` entry point.
With the server flag enabled, SRT uses the active platform’s binding to perform the following steps.

- Check the spec against the resolved configuration at argument resolution,
  before the weights load, and stop the server listing every reason it cannot
  serve.
- Build the spec once the model is prepared.
- Dispatch covered steps to the provider. Other steps run the model's own forward.

The kernels stay in their libraries. Megakernel providers import the shared
contract from `sglang.kernels.plugin_kernels.megakernel.spec`. AMD monokernel providers import `sglang.kernels.plugin_kernels.amd.spec`. The
runtime integrations live in `sglang.srt.kernel_plugins.<hardware>`. Unit tests are in
`test/registered/unit/kernel_plugins/<hardware>/`.

## Launch compatibility

The launcher checks the resolved server arguments before loading weights. The
binding supplies conservative defaults for launch options such as pipeline
parallelism and speculative decoding. A provider can override a default by
listing the argument in `Requirements.server_args`. An empty set admits any
resolved value for that key. Use `config_disable_reasons` for constraints
involving multiple settings and `model_disable_reasons` for loaded-model
checks.

API v5 introduced `Requirements.device_targets` for device targeting and replaced
`MegakernelSpec.features` with these argument-level requirements. Use `Requirements.ragged_verify_modes` to declare supported
speculative verify modes.

### Model forwards on ROCm

`--model-forward-backend mono` selects the experimental ROCm binding through
the shared megakernel lifecycle. It runs the target and draft forwards of
`sgl-amd-mono` and cannot be combined with
`--enable-megakernel` or `--enable-amd-monokernel`.

The plugin registers one `MegakernelSpec` per target architecture with
`target="rocm"`:
- `build` runs for the target and again for its draft. It must validate the draft
  itself: the spec's other checks cover only the target, and a spec registered for
  the draft's architecture is never loaded;
- `register_hooks` runs before the weights load and can change SGLang's KV pool or
  attention backend;
- breakable prefill graphs need `prefill_graph=True`, `SupportsPrefillBody` and an
  outer forward that calls the transformer module;
- a target can name a DSpark runtime for its graph runners, and a draft can supply
  `draft_sampler`. SGLang verifies and commits the drafts while the runtime's
  `decode_round` returns `None`.

Startup logs the decode graph batch sizes that run the provider. It fails if:
- the ranks build different widths or entries;
- no decode graph runs the provider, unless a draft with `max_rows` above 0 builds no
  width and offers only entries such as `draft_sampler`;
- a prefill graph would run SGLang's layers, as an EAGLE or DMTP draft's would;
- the spec has a `prepare` hook, or `--use-ray` is set.

### Out-of-tree platform selection

An out-of-tree platform can opt in with `PlatformCapabilities.supports_megakernel`
and return its device target from `get_megakernel_target()`. The method must
return the same target in the launcher, tokenizer, and workers without
initializing the device runtime. A general plugin registers an exact entry
with `register(architecture=..., target=..., path=...)`. Platform defaults
can use `find_target_registration()` to consult registration metadata before
loading a provider.

Pass `--enable-megakernel` to select an exact match and validate it against the
resolved launch settings. Without the flag, SGLang uses the ordinary model
path. An explicit request fails at startup if there is no exact match. The
launcher records the selection so a model worker can verify it against the
registrations loaded at startup.

## Provider lifecycle

`SRTPlatform.get_megakernel_binding(server_args)` chooses a `ProviderBinding`.
An opted-in out-of-tree platform inherits `PlatformBinding`, which uses its
target, pool and whole-step dispatch methods. CUDA loads
`sgl_nvidia_mega.binding.NvidiaBinding`, a `ForwardBinding` that supplies
device queries, SM residency checks and model adapters. CUDA architectures
served by MSA continue through the monokernel pipeline. Both megakernel
bindings produce a `MegakernelBuild` plan for the same installer.

Providers can extend `MegakernelSpec` and `Requirements` in their own packages.
For example, `sgl-nvidia-mega` supplies the binding key, tensor verify entry,
prefill graph support and SM residency requirement. Only the CUDA binding
checks these extra fields.

API v6 removes `resident_blocks` from `Requirements` and `binding`,
`tensor_verify_binding_kind`, `tensor_verify_build` and `prefill_graph` from
`MegakernelSpec`. Declare provider-specific fields on subclasses. The binding
supplies the view passed to `prepare`. Upgrade the NVIDIA provider before
switching to v6. The registry rejects a spec whose declared API version
differs from the host's version.

The installation sequence is shared across providers.

1. The scheduler applies the selected provider's optional `register_hooks()`
   before constructing workers.
2. After loading weights, each worker checks TP size, decode graph backend,
   environment and model configuration, then calls `model_disable_reasons`
   if provided.
3. `install_megakernel` builds the selected spec and checks widths, preparation
   and binding-specific metadata across TP ranks. NVIDIA reports draft entries
   and graph variants. Platform delegates report the selection and pool layout.
   All ranks agree before staging dispatch. Only after staging succeeds on every
   rank does SRT publish the model's installation and any forward replacements.
   Providers that enter collectives during a callback must coordinate their
   own local failures before entering those collectives.
4. Once pools and attention backends exist, the platform path calls the
   optional `spec.prepare(built, view)` with a `PlatformPreparationView`
   containing `token_to_kv_pool`, `req_to_token_pool` and `attn_backend`.
   The delegate's optional `prepare(model_runner)` then initializes its runtime.
   CUDA warmup prepares the same installation with its model-specific view
   after model resources exist, including when recapturing graphs.
5. A platform delegate owns eager input staging and receives the usual
   model forward arguments, including embedding overrides on extend.

## Operators

An external kernel exposed as an operator registers into its logical group
(`ops/<group>/__init__.py`) with `KernelSpec(op="<group>.<name>",
backend=KernelBackend.PLUGIN,
target="sglang.kernels.plugin_kernels.<hardware>.<model>.<module>:<function>")`;
callers import the `ops.<group>` facade.
