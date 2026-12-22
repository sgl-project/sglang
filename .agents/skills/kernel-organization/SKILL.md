---
name: kernel-organization
description: Apply the SGLang kernels RFC when adding, moving, splitting, deduplicating, or reviewing kernel APIs, registry metadata, kernel tests, benchmarks, and model-specific implementations, and before optimizing an existing kernel (find the other implementations of its contract first). Use with add-jit-kernel, add-sgl-kernel, and write-sglang-test for placement and migration checks.
---

# Kernel organization

Read `python/sglang/kernels/README.md` and `test/README.md` before choosing a
location. [RFC #29630](https://github.com/sgl-project/sglang/issues/29630)
establishes the namespace; subsequent migrations #32148 and #40922 clarify
logical grouping and remove the old `_jit_` filename prefix.

## Choose the owner

- Put callable SGLang kernel APIs under `sglang.kernels.ops.<group>`. Runtime
  and integration tests import from that namespace, including its submodules.
  The `sgl_kernel` wheel retains its own public API and packaging tests.
- Group by computation, not model or GPU: GEMM and GEMV in `gemm`, expert
  routing in `moe`, attention index selection in `attention`, sampling in
  `sampling`, normalization in `layernorm`.
- Classify a fused operator by its complete contract; do not split a fused
  kernel into separate launches just to separate its parts. Split unrelated
  public entry points that happen to share a source file. Decided rules:
  - Any cross-rank collective or peer-memory access (all-reduce, all-gather,
    reduce-scatter, a2a, multicast/NVLS) puts the op in `communication`,
    whatever compute it fuses.
  - Producer + output quantization stays with the producer (norm + quant in
    `layernorm`, activation + quant in `activation`, GEMM with a quant epilogue
    in `gemm`, MoE dispatch/permute + quant in `moe`). `quantization` holds only
    pure format conversion: quant, dequant, scale-layout conversion, repack.
  - RoPE stays in `attention` (standalone RoPE, position ids, QK-norm + RoPE).
  - `kvcache` owns ops that read/write KV-cache contents; `attention` owns the
    index/shape/schedule tables (page tables, `cu_seqlens`, `kv_indices`, split
    metadata) and index selection. A fused compute + store stays with its
    compute group.
- Model-specific files/subpackages and tuning data are allowed **inside** a
  logical group. Do not add a model bundle or an implementation file directly
  under `ops/`. Propose a new logical group only for a distinct responsibility,
  and update `ops._GROUPS`, the README group list, and tests together
  (`test_kernels_namespace.py` checks the README against `_GROUPS` and the
  README layout against the directories under `kernels/`).
- Agent-generated implementations live in `kernels/kda_kernels/` (Kernel Design
  Agents, `KernelBackend.KDA`) and `kernels/cake_kernels/` (Cake adapters over
  FlashInfer). They are backends, not groups: register their public ops in the
  logical group with a `KernelSpec` whose target points into them, and do not
  reorganize those directories.
- External kernel libraries that load as SGLang plugins and replace a model's
  step (sgl-nvidia-mega behind `--enable-nvidia-megakernel`, sgl-amd-mono behind
  `--enable-amd-monokernel`) are split at the kernel/runtime boundary. Their
  contracts (spec, registration, capability declarations, thin kernel wrappers)
  live in `kernels/plugin_kernels/<hardware>/<model>/` (`KernelBackend.PLUGIN`)
  and import nothing from `srt`. SGLang's integration (config checks, weight
  observation, CUDA graph coverage, forward dispatch, the runtime binding) lives
  in `srt/kernel_plugins/<hardware>/binding.py`. An op exposed from the contract side
  registers in its logical group with a `KernelSpec` that points into it.
- Keep shared build/runtime infrastructure (including the Helion runtime
  helper) in `kernels/jit`; operator wrappers call it from their logical group.
  Keep process groups, communicator state, workspace classes, model dispatch,
  and buffer ownership in `srt` (`srt/layers/communication/` for the K3 and Muse
  Spark adapters); kernels must not import srt runtime modules to inspect
  model objects, so pass flags in. Adapters there need not pretend to be generic
  interfaces.

## One implementation per contract

A contract is what the op computes: inputs and outputs (dtype, layout, scale
format) and the result on edge cases (ties, NaN, empty or fully masked rows).
Implementations of the same contract are duplicates whatever their file,
language or backend.

Before adding a kernel, or optimizing one, find the others:

- Search by computation, not only by name: the registry
  (`registry.all_specs()`, see the kernels README), the owning group, inline
  Triton or torch versions in `srt/layers` and model files, the AOT wheel, and
  library wrappers (FlashInfer, DeepGEMM, TRT-LLM, CUTLASS).
- Measure the candidates on the shapes the callers actually dispatch, including
  CUDA-graph padded sizes, and put each next to its bound
  ([performance-cuda.md](../add-jit-kernel/performance-cuda.md)).

Then decide:

- **Extend** the existing implementation when only a shape, dtype or flag is
  missing.
- **Migrate** when another implementation is already near the bound: move the
  callers to it, show parity, delete the old kernel. Tuning an old kernel that
  a better one already beats leaves two implementations to maintain and gains
  nothing.
- **Optimize** when none is near the bound: work on the one the others can
  converge on (the most general contract, the better structure), not the one
  that happens to be called today.
- **Replace** when you write a better one: it takes over every case it covers,
  and the variants it retires leave in the same PR or a tracked follow-up.
- **Keep more than one** only when one is the only path on some platform,
  architecture or dtype, or is measurably faster on shapes the dispatcher can
  tell apart. Register them under one op (one `BaseFusedOp`, or `KernelSpec`s
  sharing an `op` name) so one dispatcher chooses, and say at the dispatch site
  why each exists.

Every implementation states its coverage (shapes, dtypes, architectures it
serves and what it rejects) at its entry point, so the next author can tell
when it is replaceable. The evidence bar for retiring a variant is in
[code-cleanup](../code-cleanup/patterns.md) B1 and B3: merging copies of one
kernel is checked bit for bit, including ties, NaN and fully masked rows;
moving callers onto a different kernel states its tolerance and shows the new
path ran; either way with per-shape benchmarks, and the default flipped only
where faster. When the search finds other implementations of the contract, a
PR that adds, migrates or optimizes a kernel lists them, the measured time of
each against the bound, and which one survives; when it finds none, the PR
says so in one line.

## Register the public entry point

Every group initializer runs on `import sglang.kernels`, including on CPU.
Keep implementation imports and compilation behind the callable. In the
owning group's `__init__.py`, register a group-local function like this.

```python
from sglang.kernels import spec
from sglang.kernels.registry import register_op
from sglang.kernels.spec import KernelBackend

register_op("elementwise.row_sum", KernelBackend.JIT, spec.CUDA_ONLY)
```

- `group.name` resolves to `sglang.kernels.ops.group.name:name`. Pass
  `module="row_scale"` to change the file while keeping `:name`. For an alias,
  bound method or external callable, pass the full `target="package.module:attr"`
  instead. Keep one registration per `(op, backend)`. The low-level
  `register_kernel(KernelSpec(...))` needs its own imports.
- For a `BaseFusedOp` with an unrestricted native reference followed by CUDA-only
  variants, `register_cuda_fused_op(op, "module:ClassOrInstance", *cuda_backends)`
  in `sglang.kernels.fused_op` expands `BACKEND_METHODS` in order. Preserve
  narrower gates and other devices with individual registrations.
- JIT and AOT describe provenance. Pass a `frozenset` of allowed capabilities
  (any match suffices, empty allows all). Match the runtime gate exactly.
  `spec.CUDA_SM100_OR_SM103` excludes SM101/102. `spec.CUDA_SM100_TO_SM103` includes
  both. `spec.CUDA_SM12X` includes SM121. For SM120 alone, use
  `frozenset({spec.CapabilityRequirement.cuda(min_sm=(12, 0), max_sm=(12, 0))})`.
  A CUDA platform with unknown SM passes the metadata check. Retain runtime
  architecture, shape and dtype checks in the callable.

Torch custom-op registration is separate. Inventory public entry points only.
Exclude private factories, predicates, reference helpers and runtime classes.

## Place and preserve tests

- Kernel numerical tests: `test/registered/kernels/ops/<group>/`.
- CI microbenchmarks: `test/registered/kernels/benchmark/<group>/`.
- Inventory/selector tests: `test/registered/unit/kernels/`.
- Runtime unit tests: `test/registered/unit/<subsystem>/`, following the tested
  runtime module. A CUDA allocation does not make a runtime test a kernel test.
- Non-CI smoke scripts and benchmarks: `test/manual/kernels/`; do not leave
  standalone test/benchmark entry points in production operator modules.
- Shared test helpers and reference oracles: `sglang.test.kernels`. Preserve
  vendored upstream trees and AOT wheel packaging boundaries instead of
  reorganizing them incidentally.

For a move/split, preserve assertions, parametrization, fixtures, platform skips,
execution entry points, and CI stages/runners. Apportion existing time estimates
across split files; do not duplicate the original budget for every output file
or silently drop a registration. Follow `write-sglang-test` for CI registration.

## Verify a migration

1. Search all runtime, test, benchmark, documentation, patch-string, and lazy
   registry references before deleting the old path. Check relative imports and
   package re-exports as well as direct imports. Do not leave forwarding shims.
2. Keep tuning files with the GEMM that loads them and preserve relative lookup
   behavior. Check wheel/package inclusion as well as source-tree execution.
3. Preserve module singleton state: every runtime caller must import the same
   new communication adapter, not a second copy of its buffer registry.
4. Separate relocation commits from semantic changes. Use
   `mechanical-refactor-verify` to reproduce moves, and compare test inventories
   and CI registration coverage before/after. Only delete an experimental path
   after checking its call sites, flags, source, and dedicated tests together.
5. Run the namespace/dispatch CPU tests, the registered-test validation hook,
   pre-commit, and relevant GPU tests when available. State exactly which GPU
   checks ran; import/AST checks do not prove numerical or performance parity.

### Compare registry changes on CPU

From the candidate root, set `base_dir` to a separate baseline checkout.
Run both processes with the same interpreter and dependencies.

```bash
snapshot="$PWD/.agents/skills/kernel-organization/scripts/registry_snapshot.py"
test -d "$base_dir" && ! test "$base_dir" -ef . &&
py=$(python3 -c 'import sys; print(sys.executable)') &&
out=$(mktemp -d) &&
(cd "$base_dir" && PYTHONPATH="$PWD/python" "$py" "$snapshot") > "$out/base" &&
PYTHONPATH="$PWD/python" "$py" "$snapshot" > "$out/head" &&
diff -u "$out/base" "$out/head"
```

The [snapshot](scripts/registry_snapshot.py) checks group reloads and records
exports, backend order, targets, capabilities, explicit selection and simulated
platforms. Inspect any difference. `select_kernel` returns an explicit or sole
backend without filtering, so compare `is_available` separately. Multiple
backends can yield no eligible choice or an ambiguity. The snapshot never
loads a target. Test target resolution and execution on the intended device.

Do not infer violations solely from a model name inside a group, a missing
`_jit_` prefix, use of a runtime utility, or absence of `BaseFusedOp` inheritance.
