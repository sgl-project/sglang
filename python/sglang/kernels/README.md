# `sglang.kernels` — unified kernel namespace

This package is the public in-tree import surface for callable kernels, per
[RFC #29630](https://github.com/sgl-project/sglang/issues/29630).

```python
from sglang.kernels.ops.activation import silu_and_mul
from sglang.kernels.ops.gemm import fp8_scaled_mm
from sglang.kernels.ops.kvcache import reshape_and_cache_flash
```

## Layout

```
sglang/kernels/
  spec.py        # KernelSpec, KernelBackend, CapabilityRequirement,
                 # PlatformInfo
  registry.py    # process-wide KernelRegistry + register_kernel()
  selector.py    # heuristic select_kernel() and cached get_kernel()
  fused_op.py    # BaseFusedOp: per-operator multi-backend contract
  kernel_api_logging.py  # kernel API crash-debugging decorator
  numerics.py    # shared numerics helpers for bit-exact Triton kernels
  arch/          # current_arch(): cached facts about the local GPU (CUDA,
                 # HIP or a base DeviceArch), shared by kernels and srt
  ops/
    <group>/     # one subpackage per operator group (see list below)
  jit/           # shared JIT build/runtime infra: utils/ (incl. the Helion and
                 # TLX runtime helpers), csrc/, include/, __main__ (KERNEL_PATH)
  aot/           # source tree of the AOT `sgl_kernel` wheel (own API and
                 # packaging; not shipped in the sglang wheel)
  kda_kernels/   # agent-generated kernel backend (Kernel Design Agents)
  cake_kernels/  # agent-generated kernel backend (Cake, shipped by FlashInfer)
  plugin_kernels/  # plugin kernel backend: contracts of external kernel
                   # libraries, as <hardware>/<model>/
```

Operator groups (all populated): `activation`, `attention`, `communication`,
`diffusion`, `elementwise`, `embeddings`, `gemm`, `grammar`, `kv_canary`,
`kvcache`, `layernorm`, `lora`, `lplb`, `mamba`, `memory`, `mm`, `moe`,
`quantization`, `sampling`, `speculative`.

Place model-specific implementations and tuning data inside the corresponding
logical operator group, rather than creating a model-specific top-level group
under `ops/` (a model-named file or subpackage inside a group is fine).

`lora` is its own group because it has a distinct responsibility: the adapter
kernels that only the LoRA runtime in `srt/lora` calls (`dense/` SGMV GEMMs and
their tuning data, `moe/` fused MoE-LoRA, `common/` the routing and A/B kernels
both share). It also keeps the experimental
TRT-LLM LoRA path whole as `dense/trtllm_lora_temp/` and
`moe/trtllm_lora_temp/`; the latter includes the FlashInfer overlay and the
flag-gated routing kernels that `srt/layers/moe/topk.py` reaches.

As of the RFC #29630 finale (#32072) the legacy `sglang.jit_kernel` package has
been **removed**: its shared build/runtime infra moved to `sglang.kernels.jit`
and each JIT-backed operator into its group as
`sglang.kernels.ops.<group>.<op>` (the old `_jit_` filename prefix was removed
in #32148). Tests and benchmarks live under
`test/registered/kernels/` (`ops/<group>/` for tests, `benchmark/<group>/` for
benchmarks); shared test helpers are in `sglang.test.kernels`. Standalone scripts
that are not CI-registered belong in `test/manual/kernels/`, outside the shipped
operator package. Keep vendored upstream trees under their existing maintenance
policy.

Classify an operator by its complete public computation, not by the model
that first used it, and keep a fused operation intact:

- **Collectives win.** Anything that performs a cross-rank collective or
  reads/writes peer memory (all-reduce, all-gather, reduce-scatter, all-to-all,
  multicast/NVLS) belongs in `communication`, whatever compute it fuses (GEMM,
  norm, MoE finalize).
- **Producer + quantization stays with the producer.** Norm + quant is
  `layernorm`, activation + quant is `activation`, a GEMM with a quantizing
  epilogue is `gemm`, MoE dispatch/permute + quant is `moe`. `quantization`
  holds only pure format conversion: quant, dequant, scale-layout conversion,
  repack. A quantized GEMM is still a GEMM.
- **RoPE stays in `attention`**: standalone RoPE, position ids, and QK-norm +
  RoPE fusions.
- **`kvcache` owns KV-cache contents**: ops that read or write the cache
  (store, gather, page copy/move, host transfer, quantize-into-cache, layout
  conversion, clearing cache/state rows). **`attention` owns the metadata**:
  page tables, `cu_seqlens`, `kv_indices`, split/schedule tables, and attention
  index selection. A fused compute + store (e.g. norm + RoPE + quant + store)
  stays with its compute group.
- Otherwise: expert routing is `moe`, matrix multiplication (and its tuning
  data) is `gemm`, normalization is `layernorm`.

Runtime integration that owns process groups, symmetric buffers, workspace
classes, or model dispatch stays in `srt`: the K3, Muse Spark and SP
collective-GEMM communication adapters and workspaces live in
`srt/layers/communication/`, while their callable kernels live in
`kernels/ops/communication/` and take that state as arguments. Likewise the
integration of kernel plugins lives in `srt/kernel_plugins/`, and their
contracts in `kernels/plugin_kernels/` (see below). Reference/test oracles belong in
`sglang.test.kernels`, not in an operator module. Tests of runtime state belong
with the runtime subsystem, even when they need a GPU. Kernel inventory/dispatch
tests belong in `test/registered/unit/kernels/`.

When moving an operator, update its callers, lazy `KernelSpec` targets and op
ids, tests, benchmark imports, and tuning-data paths together. Preserve CI
stage/runner registrations and test cases when splitting files. See the
[kernel organization skill](../../../.agents/skills/kernel-organization/SKILL.md)
for the review checklist.

## Agent-generated kernel backends: `kda_kernels/` and `cake_kernels/`

These two directories hold implementations produced by kernel-generating agents
and will keep growing; they are implementation homes, not operator groups.

- `kda_kernels/` — kernels produced or extended by the Kernel Design Agents
  (Humanize2) workflow, in CUDA, Triton, or CuTe DSL, with their JIT sources in
  `kda_kernels/csrc/`. `KernelBackend.KDA` records that provenance.
- `cake_kernels/` — thin adapters to Cake-generated kernels that FlashInfer
  distributes (generated sources and caches stay in FlashInfer).
  `KernelBackend.CAKE` records that provenance.

Their public ops are registered into the logical groups with
`KernelSpec(op="<group>.<name>", backend=..., target="sglang.kernels.kda_kernels.<mod>:<fn>")`
(or a `cake_kernels` target), and runtime code imports the `ops.<group>`
facade, never these packages. Put a new agent-generated kernel in the matching
directory and register it with that directory's backend (`KDA` or `CAKE`),
whatever language it is written in (see `kda_kernels/README.md`);
`test_kernels_namespace.py` enforces the pairing. List them from the registry
by backend:

```python
import sglang.kernels.ops  # populate the registry
from sglang.kernels import KernelBackend, registry

agent_kernels = [
    spec
    for spec in registry.all_specs()
    if spec.backend in (KernelBackend.KDA, KernelBackend.CAKE)
]
```

## Plugin kernel backend: `plugin_kernels/`

This directory holds the contracts of external kernel libraries that load as
SGLang plugins (the `sglang.srt.plugins` entry point) and replace a model's step
with kernels specialized for one model, configuration and platform: today the
small-batch decode and verify steps, possibly prefill or high-throughput steps
later. `KernelBackend.PLUGIN` records them. These are kernel plugins, not the
platform plugins that add a device. The kernels stay in the libraries, and the
code is split at the kernel/runtime boundary:

- `kernels/plugin_kernels/<hardware>/` holds what a plugin implements and
  registers: its spec (registration, API version, requirements, capability and
  width declarations, the build and forward contract) and any thin wrappers
  around its kernels, under `<hardware>/<model>/`. It imports nothing from
  `srt`.
- `srt/kernel_plugins/<hardware>/binding.py` holds SGLang's integration: it
  reads the server configuration at argument resolution, observes weight
  loading, coordinates TP ranks, plans CUDA graph coverage, installs the
  model-forward dispatch with its fallback, and hands a plugin the runtime
  state it may use.

| Hardware | Server flag | Library |
| --- | --- | --- |
| `nvidia/` | `--enable-nvidia-megakernel` | [sgl-nvidia-mega](https://github.com/sgl-project/sgl-nvidia-mega) |
| `amd/` | `--enable-amd-monokernel` | [sgl-amd-mono](https://github.com/sgl-project/sgl-amd-mono) |

An operator exposed from here registers into its logical group with
`KernelSpec(op="<group>.<name>", backend=KernelBackend.PLUGIN, target="sglang.kernels.plugin_kernels.<hardware>.<model>.<mod>:<fn>")`;
`test_kernels_namespace.py` enforces the pairing. See `plugin_kernels/README.md`.

## TLX kernel backend

`KernelBackend.TLX` records kernels written in TLX (Triton Low-Level
Extensions), which extends Triton with explicit control over GPU execution
(warp groups, asynchronous memory movement, barriers) while keeping Triton's
Python programming model. TLX ships in
[facebookexperimental/triton](https://github.com/facebookexperimental/triton);
on stock Triton, the uTLX plugin
([triton-ext](https://github.com/triton-lang/triton-ext)) provides it, and
`jit/utils/tlx_runtime.py` fills the remaining gaps. Register a TLX kernel,
and an SGLang wrapper whose work runs in TLX kernels, with
`backend=KernelBackend.TLX`, not `TRITON`: a TLX implementation of a contract
then sits beside the Triton one under the same op (as
`gemm.unpool_gemm_norm_residual` does) instead of taking the op's `TRITON`
slot. The TLX backend is not in `DEFAULT_PRIORITY`, because whether TLX is
installed is not a capability; callers opt in.
`test_kernels_namespace.py` checks that every spec whose target is a TLX
kernel is registered as `TLX`.

TLX code lives in the operator groups as `ops/<group>/tlx_<op>.py` (kernels) and
`ops/<group>/tlx.py` (SGLang wrappers). The kernel files below target gfx950
(MI350X/MI355X) and are copied from the `tlx.ops` kernel library
(`third_party/tlx/ops/` in facebookexperimental/triton, MIT license); each
starts with a line naming its upstream path and commit, and the pre-commit
config excludes them so their formatting stays upstream's. To re-sync one, copy the upstream file, re-apply
the header and the import edits listed here, and update its commit.

| File | Upstream (`third_party/tlx/ops/`) | Commit | Local edits |
|---|---|---|---|
| `gemm/tlx_mm.py` | `kernels/mm/gfx950.py` | `2e8256a9b` | `InvalidInput` from `jit/utils/tlx_runtime.py`; `gemm_fixed_split_k` from `gemm/tlx_mm_invariance.py` |
| `gemm/tlx_mm_fp8.py` | `kernels/mm_fp8/gfx950.py` | `9bcff0b9d` | `InvalidInput` from `jit/utils/tlx_runtime.py`; `tl.dot_scaled` for `tlx.dot_scaled`, which uTLX does not provide (same f8f6f4 MFMA, no scales) |
| `gemm/tlx_mm_invariance.py` | `_invariance.py` | `2e8256a9b` | `InvalidInput` from `jit/utils/tlx_runtime.py` |
| `gemm/tlx_router_gemm.py` | `kernels/router_gemm/gfx950.py` | `87abb3f5a` | none |
| `layernorm/tlx_rmsnorm.py` | `kernels/norm/gfx950.py` | `87abb3f5a` | `UnsupportedOp` from `jit/utils/tlx_runtime.py` |
| `layernorm/tlx_norm_residual_norm.py` | `kernels/fused/norm_residual_norm/gfx950.py` | `87abb3f5a` | `norm_residual_norm` takes an optional `stream_bf16` view (any row stride) that also receives the new stream in BF16, for the DFLASH aux capture |
| `attention/tlx_qk_norm_rope_kv_cache.py` | `kernels/fused/qk_norm_rope_kv_cache/gfx950.py` | `87abb3f5a` | none |
| `moe/tlx_moe.py` | `kernels/moe/gfx950.py` | `2e8256a9b` | `_register_matmul_core` from `gemm/tlx_mm.py` |
| `communication/tlx_allreduce.py` | `kernels/allreduce/gfx950.py` | `cd4203881` | `DevicePtr`, `IpcBuffer` and the allocation flags from `communication/tlx_allreduce_ipc.py` |
| `communication/tlx_allreduce_ipc.py` | `kernels/allreduce/_ipc.py` | `cd4203881` | none |
| `communication/tlx_mm_all_reduce_norm_residual_norm.py` | `kernels/collectives/fused/mm_all_reduce_norm_residual_norm/gfx950.py` | `85604097f` | imports from the vendored `tlx_collectives_all_reduce` / `tlx_collectives_hip_ipc` and `InvalidInput` from `jit/utils/tlx_runtime.py`; `UnsupportedBackward` and the envelope check `mm_all_reduce_norm_residual_norm_accepts` copied from `_catalog`; the gated residual's `tl.fma` operands pinned to the row layout (uTLX does not convert them; same bits) |
| `attention/tlx_paged_attn_decode.py` | `kernels/paged_attn/gfx950_decode.py` | `6f4f919e0` | none |
| `communication/tlx_collectives_all_reduce.py` | `kernels/collectives/all_reduce/gfx950.py` | `f1fbbeaaf` (branch of facebookexperimental/triton#5744, not yet merged) | `HipIpcWorkspace`, `_check`, `_hip` from `communication/tlx_collectives_hip_ipc.py` |
| `communication/tlx_collectives_all_gather.py` | `kernels/collectives/all_gather/gfx950.py` | `f1fbbeaaf` (branch of facebookexperimental/triton#5744, not yet merged) | `pull` from `communication/tlx_collectives_pull.py` |
| `communication/tlx_collectives_all_to_all.py` | `kernels/collectives/all_to_all/gfx950.py` | `f1fbbeaaf` (branch of facebookexperimental/triton#5744, not yet merged) | `pull` from `communication/tlx_collectives_pull.py` |
| `communication/tlx_collectives_reduce_scatter.py` | `kernels/collectives/reduce_scatter/gfx950.py` | `f1fbbeaaf` (branch of facebookexperimental/triton#5744, not yet merged) | its `all_reduce` helpers from `communication/tlx_collectives_all_reduce.py` |
| `communication/tlx_collectives_pull.py` | `kernels/collectives/_pull.py` | `f1fbbeaaf` (branch of facebookexperimental/triton#5744, not yet merged) | its `all_reduce` helpers from `communication/tlx_collectives_all_reduce.py` |
| `communication/tlx_collectives_hip_ipc.py` | `kernels/collectives/_hip_ipc.py` | `f1fbbeaaf` (branch of facebookexperimental/triton#5744, not yet merged) | none |

`InvalidInput` and `UnsupportedOp` are the two exception classes of upstream's
`_catalog.py`, whose op table SGLang does not use. Upstream's
`kernels/moe/routing_gfx950.py` (`tlx.ops.moe_routing`) is not vendored: with
triton-utlx 3.9.0.post4 and post5, its `tl.where` on a `tlx.require_layout`
tensor and a plain one fails `arith.select` verification on stock Triton.

## How it works

Each `ops.<group>` function is a thin wrapper that forwards to a chosen
backend, and every backend is described by a `KernelSpec` in the registry so
alternatives can be inventoried and compared:

- `register_kernel(KernelSpec(...))` records metadata only — an operator id
  (`"<group>.<name>"`), a backend, and an import path (`"module:attr"`). Registration
  does not resolve the target or trigger a JIT build.
- Import `register_op` from `sglang.kernels.registry` for group-local
  functions. Calling `register_op("group.name", backend)`
  constructs the target `sglang.kernels.ops.group.name:name`. Pass
  `module="submodule"` when the file and function names differ. Pass
  `target="package.module:attr"` for aliases, bound methods and external targets.
  Import `spec` from `sglang.kernels` for shared capability sets, e.g.
  `register_op("group.name", KernelBackend.JIT, spec.CUDA_ONLY)`.
- For a fused class or instance with a native reference and CUDA variants,
  `register_cuda_fused_op` in `sglang.kernels.fused_op` takes the op id, the
  class or instance target, and the CUDA backends in registration order.
- `select_kernel(op, backend=None)` resolves an op to its fixed call path.
  There is **no** priority ranking or heuristic auto-selection: an op with a
  single backend resolves to it; an op with several backends must be resolved
  by naming one (`backend=...`). The extra backends are inventory only.
- `get_kernel(op, backend)` resolves and caches the callable; the public
  wrappers use it, pinned to the backend whose signature they document.

The public wrappers currently default to the AOT `sgl_kernel` implementation
(the stable wheel boundary, broadest shape support). The JIT CUDA backend is
registered alongside for inventory; where its signature differs, select it
explicitly, e.g.:

```python
from sglang.kernels import select_kernel, KernelBackend
jit_moe_align = select_kernel("moe.moe_align_block_size", backend=KernelBackend.JIT).load()
```

## `BaseFusedOp` — the unified operator contract

`BaseFusedOp` is a standard `torch.nn.Module` (it replaced the former
`sglang.srt.layers.utils.MultiPlatformOp`) that carries one logical operator
with interchangeable implementations along **two independent dimensions**:

- **Kernel backends (provenance)** — one `forward_<backend>` method per
  implementation source, all sharing one signature behind a single
  `forward()`:
  - `forward_native` — **required**; the pure-`torch` correctness reference
    every other implementation is checked against.
  - `forward_torch_compile` — inherited for free as
    `torch.compile(forward_native)`.
  - `forward_triton` / `forward_jit` / `forward_aot` / `forward_cute_dsl` /
    `forward_helion` / `forward_tlx` / `forward_kda` / `forward_cake` / `forward_plugin` /
    `forward_flashinfer` / `forward_deepgemm` / `forward_aiter` / `forward_halops` /
    `forward_torch_npu` — opt-in overrides. A backend is *available* iff its
    method is overridden; it joins **auto-selection** only when also declared
    in `capabilities` (device support is metadata, not guesswork).
- **Platforms / devices** — optional composite per-device paths:
  `forward_cuda`, `forward_hip` (falls back to `forward_cuda`),
  `forward_npu`, `forward_xpu`, `forward_musa` (no implicit CUDA fallback —
  MUSA ops opt into the CUDA path with an explicit `forward_musa`),
  `forward_cpu` (AMX CPUs), plus `forward_<key>` /
  `register_oot_forward()` for out-of-tree platform plugins. CUDA / HIP are
  **not** kernel backends.

Dispatch priority, highest first: explicit `forward(..., backend=...)` →
global forced backend (`SGLANG_FORCE_FUSED_OP_BACKEND`) → OOT platform
override → declared optimized kernel backends by `priority` (filtered by
`backend_eligible()`, a `CapabilityRequirement`-vs-`PlatformInfo` check
extensible with per-call applicability gates) → platform-specific forward →
`forward_native`. A gate only answers whether the kernel covers these operands,
so that falling through is a correct way to compute the same result; operands
that violate the op's contract (mismatched shapes or devices) are a caller bug
that the backend's launcher must raise, not a reason to fall back. The static part of the decision is resolved once and cached
on the instance, so the hot path stays a single indirect call.

`BaseFusedOp` also owns the torch.compile mode protocol
(`enter_torch_compile(num_tokens)` / `leave_torch_compile()`, both
idempotent): while an outer model is compiled, ops switch to their
compile-safe native path by default (TopK and Fused MoE override
`_torch_compile_forward()` to keep their bs>1 behavior).

OOT platforms can separately opt an exact operator class into outer compilation:

```python
BaseFusedOp.register_oot_forward(Op, eager_forward, platform_key)
BaseFusedOp.register_oot_compile_forward(Op, compile_forward, platform_key)
```

Both functions receive the op instance as their first argument and must have
the same signature and behavior. They may be the same function. If no compile
function is registered, `_torch_compile_forward()` selects the implementation.
A registered compile function takes precedence over that method on the active
OOT platform.

Register functions before their first use. `BaseFusedOp` stores each selected
function on the instance. Its `_forward_oot()` and `_forward_oot_compile()`
methods call that function, passing the op instance as `self`. Compiler guard
serialization can look up these methods by name on the instance, even when
the registered function has no `forward_<platform_key>` attribute on the class.

SGLang calls `enter_torch_compile()` before compiling the model and
`leave_torch_compile()` to restore the eager implementation. Registering a
function alone does not change dispatch for an external `torch.compile` call.

Dynamo traces the registered function's body as part of the model compilation.
Unsupported operations fail with `fullgraph=True`; with `fullgraph=False`,
PyTorch may introduce graph breaks. Plugins must provide functions that the
compiler can trace and lower, verify the results against eager execution, and
support device-graph capture when that is required.

The public `ops.<group>` functions stay thin wrappers over
module-level instances, so the import surface is unchanged; each instance also
registers all of its backends as `KernelSpec`s so the registry inventory and
`select_kernel(..., backend=...)` keep working.

An op that is built per layer around the model's own modules (e.g. the Muse
Spark norms) has no module-level instance; its group registers each backend
method as `module:Class.forward_<backend>` for the inventory.

What this buys (see the
[RFC discussion](https://github.com/sgl-project/sglang/issues/29630#issuecomment-4920387930)):

- **Unified correctness testing** — a generic harness enumerates
  `available_backends()` and asserts each one matches `forward_native`
  (`test/registered/kernels/ops/activation/test_fused_op_gpu_parity.py`); new
  backends are picked up automatically.
- **One-switch debugging** — `SGLANG_FORCE_FUSED_OP_BACKEND=torch` (or
  `set_fused_op_backend(KernelBackend.TORCH)`) flips *every* fused op to its
  reference implementation for numerical-bug bisection.
- **Safe fallbacks** — a missing / ineligible optimized kernel degrades to
  `native` instead of scattering `if`/`else` at call sites.
- **Incremental optimization** — land `forward_native` first, add `triton` /
  `cuda_jit` / `cuda_aot` later without touching call sites; alternative
  implementations of the same op live side by side for A/B.
- **Tracing** — `enable_fused_op_trace()` records every call's op, backend,
  and tensor shapes/dtypes, giving an accurate inventory of what a model
  actually exercises.

## Review rule (RFC #29630)

> SGLang runtime code and tests should import callable kernels from
> `sglang.kernels.ops.*`.

Implementation work can still happen in `sglang.kernels.jit` or `sgl_kernel`.
When a PR adds a new callable kernel, add a `sglang.kernels.ops.*` entry point
for it, and avoid growing `sglang.kernels.jit` as a long-term public operator
namespace.
