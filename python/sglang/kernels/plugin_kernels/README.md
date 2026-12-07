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
  nvidia/spec.py             #   NVIDIA settings and compatibility imports
  amd/spec.py                #   AMD monokernel contract and registry
  <hardware>/<model>/        #   thin wrappers around the library's kernels
srt/kernel_plugins/          # SGLang's integration
  <hardware>/binding.py      #   startup checks, weight observation, TP agreement,
                             #   CUDA graph coverage, forward dispatch and fallback,
                             #   and the runtime state handed to the plugin
```

| Hardware | Server flag | Library |
| --- | --- | --- |
| `nvidia/` | `--enable-nvidia-megakernel` | [sgl-nvidia-mega](https://github.com/sgl-project/sgl-nvidia-mega) |
| `amd/` | `--enable-amd-monokernel` | [sgl-amd-mono](https://github.com/sgl-project/sgl-amd-mono) |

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
contract from `sglang.kernels.plugin_kernels.megakernel.spec`. Existing NVIDIA
providers can keep importing `sglang.kernels.plugin_kernels.nvidia.spec`. AMD
monokernel providers import `sglang.kernels.plugin_kernels.amd.spec`. The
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

### Out-of-tree platform selection

An out-of-tree platform can opt in with `PlatformCapabilities.supports_megakernel`
and return its device target from `get_megakernel_target()`. The method must
return the same target in the launcher, tokenizer, and workers without
initializing the device runtime. A general plugin registers an exact entry
with `register(architecture=..., target=..., path=...)`. Platform defaults
can use `find_target_registration()` to consult registration metadata before
loading a provider.

Exact matches are selected automatically and checked against the resolved
launch settings. A platform can implement `requires_megakernel()` for
checkpoints or launch modes that need a provider even when no entry registered.
A platform that sets `accepts_legacy_megakernel_flag` accepts the existing
NVIDIA flag as a deprecated explicit request. The launcher records the selection
for the tokenizer and model workers to verify. After loading weights, SGLang
builds the provider and asks the platform for its whole-step dispatch. An
optional model-scoped layout selects KV and recurrent-state pool classes before
allocation. The dispatch can prepare once those pools and attention backends
exist. It owns input staging when called from the eager runner.

## Operators

An external kernel exposed as an operator registers into its logical group
(`ops/<group>/__init__.py`) with `KernelSpec(op="<group>.<name>",
backend=KernelBackend.PLUGIN,
target="sglang.kernels.plugin_kernels.<hardware>.<model>.<module>:<function>")`;
callers import the `ops.<group>` facade.
