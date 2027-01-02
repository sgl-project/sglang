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
  amd/operators.py           #   standalone AMD operator factories
  <hardware>/<model>/        #   thin wrappers around the library's kernels
srt/kernel_plugins/          # SGLang's integration
  model_forward.py           #   ROCm model forwards (experimental)
  nvidia/settings.py         #   NVIDIA provider launch settings
  <hardware>/binding.py      #   startup checks, weight observation, TP agreement,
                             #   CUDA graph coverage, forward dispatch and fallback,
                             #   and the runtime state handed to the plugin
```

| Hardware | Server flag | Library |
| --- | --- | --- |
| `nvidia/` | `--enable-megakernel` | [sgl-nvidia-mega](https://github.com/sgl-project/sgl-nvidia-mega) |
| `amd/` | `--enable-amd-monokernel` | [sgl-amd-mono](https://github.com/sgl-project/sgl-amd-mono) |
| `amd/` | `--model-forward-backend mono` ([experimental](#model-forwards-on-rocm)) | [sgl-amd-mono](https://github.com/sgl-project/sgl-amd-mono) |
| `xpu/` | `--enable-xpu-monokernel` | [sgl-kernel-xpu](https://github.com/sgl-project/sgl-kernel-xpu) |

## How a plugin runs

A library registers its specs through the `sglang.srt.plugins` entry point.
With its server flag set, `srt/kernel_plugins/<hardware>/binding.py`:
- checks the spec against the resolved configuration at argument resolution,
  before the weights load, and stops the server listing every reason it cannot
  serve;
- builds the spec once the model is prepared;
- replaces that model's forward for the steps the spec covers; every other step
  runs the model's own forward.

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

API v5 uses `Requirements.device_targets` for device targeting and replaces
`MegakernelSpec.features` with these argument-level requirements. Use `Requirements.ragged_verify_modes` to declare supported
speculative verify modes.

### Model forwards on ROCm

`--model-forward-backend mono` is experimental and temporary. It will be replaced
by `--enable-megakernel` once ROCm can bind a provider there
([#53207](https://github.com/sgl-project/sglang/pull/53207)). Until then it runs the
target and draft forwards of `sgl-amd-mono`, and cannot be combined with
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
Installation in an out-of-tree model worker requires the platform execution
lifecycle.

## Prepared AMD operators

A provider registers [standalone factories](amd/operators.py) from its
existing `sglang.srt.plugins` entry point. Mono names each operation as
`<model>.<op>` and defines `prepare` in the corresponding operator file. The
factory binds local state once. New variants use the same registration.

```python
# In the provider's plugin entry point
from sgl_amd_mono.common.operators import API
from sglang.kernels.plugin_kernels.amd import operators

operators.register(
    name="example.linear",
    path="sgl_amd_mono.example.ops.linear:prepare",
    devices=SUPPORTED_ISAS,
    api_version=API,
)
```

The standalone operator API starts at **1.0** (`(1, 0)` in Python). It is
independent of the whole-layer API. SGLang checks for the same major, a
sufficient minor and a supported ISA before importing the factory. Mono
dispatches on local tensors and physical rows. Only communication needs a group.

```python
# At model load, for an independent projection
linear = operators.prepare("example.linear", weight, scales, max_rows=max_rows)
if isinstance(linear, str):
    linear = original_linear
else:
    linear.warm_up()
```

A factory returns a `Prepared` handle or a nonempty reason with the original
weights untouched. Its `blocker(...)` checks call metadata without device
work. For shared layouts the runtime must check every required operation with
`operators.unavailable(...)` and agree across ranks before packing in place. On
refusal keep the original layout and backend, such as AITER. Warm accepted
handles before graph capture and log the active routes. After packing or a
partial write, propagate errors. Switching layouts requires reloading the
checkpoint.

Use this registry for stateful, load-time prepared plugin operations (such as
weight packing or graph warmup); expose stateless generic kernels through
`ops/<group>` and `KernelSpec` below.

## Operators

An external kernel exposed as an operator registers into its logical group
(`ops/<group>/__init__.py`) with `KernelSpec(op="<group>.<name>",
backend=KernelBackend.PLUGIN,
target="sglang.kernels.plugin_kernels.<hardware>.<model>.<module>:<function>")`;
callers import the `ops.<group>` facade.
