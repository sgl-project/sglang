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
  nvidia/settings.py         #   NVIDIA provider launch settings
  <hardware>/binding.py      #   startup checks, weight observation, TP agreement,
                             #   CUDA graph coverage, forward dispatch and fallback,
                             #   and the runtime state handed to the plugin
```

| Hardware | Server flag | Library |
| --- | --- | --- |
| `nvidia/` | `--enable-megakernel` | [sgl-nvidia-mega](https://github.com/sgl-project/sgl-nvidia-mega) |
| `amd/` | `--enable-amd-monokernel` | [sgl-amd-mono](https://github.com/sgl-project/sgl-amd-mono) |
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

## Operators

An external kernel exposed as an operator registers into its logical group
(`ops/<group>/__init__.py`) with `KernelSpec(op="<group>.<name>",
backend=KernelBackend.PLUGIN,
target="sglang.kernels.plugin_kernels.<hardware>.<model>.<module>:<function>")`;
callers import the `ops.<group>` facade.

### MiniMax M3.1 on AMD

SGLang owns sharding, process groups and tensor layouts. The
[model adapter](amd/minimax_m31.py) checks gfx950 and operator API 2.
Each family loads independently from a flat module under
`sgl_amd_mono/minimax_m31/ops/`. Whole-layer plugins keep their own API.

| Call | What mono needs |
| --- | --- |
| `gemm().linear` | Local M, N, K, dtype and weight layout |
| `attention().SparseDecodePlan(rows)` | Local query geometry, page layout and batch size |
| `comm(group.world_size)` | A supported peer count. The caller supplies rank and group at setup. |
| `draft_prefix()` | Bind `attention().try_verify` once for compatible FP8 pages. A missing reader or a decline before writing uses ordinary verification. |

For example, an improved 32-row sparse decode belongs in the MiniMax attention
module. With unchanged inputs, outputs and workspace ownership, only mono's
implementation, selection rule and tests change. The same local operation
can run wherever those tensors occur. Current IPC kernels require four peers.

Keep compatible variants in flat files beside the model's family module
in mono. The model owns schedules and selects by local layout and padded
rows. The [add-kernel workflow](https://github.com/sgl-project/sgl-amd-mono/pull/380)
covers reference tests, compilation and measurements.

For a new selectable operation, `op_shapes()` reports covered shapes and
`op_blocker(...)` checks the call's host metadata. A stateful
`prepare_op(...)` binds a callable or returns a reason before any mutation.
For example, MiniMax's `prepare_mxfp8_linear` makes a packed copy for
standalone use. The TP4 loader keeps its in-place packing to save memory.
Existing API 2 builds expose `tuned_shapes()` for MXFP8 coverage.

Before packing any weights, check every required family and projection shape
for the serving configuration. If coverage is incomplete, keep the original
SGLang path, including AITER where configured. After packing, propagate
errors. A different backend may interpret the same bytes differently.
