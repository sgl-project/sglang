---
name: add-jit-kernel
description: Add a lightweight JIT kernel (CUDA) to sglang.kernels operator groups with header helpers.
---

# Adding a New JIT Kernel to SGLang

Follow [kernel-organization](../kernel-organization/SKILL.md) first for the public operator namespace, logical grouping, lazy registry metadata, test placement, and the "One implementation per contract" search before writing code. For performance work (roofline bounds, SASS, SM100, fair comparisons), read [performance-cuda.md](performance-cuda.md).

**JIT vs AOT**: Prefer JIT (`jit_kernel`) for lightweight kernels without heavy C++ dependencies (including kernels depending on `flashinfer` or CUTLASS via `flashinfer`). Use [add-sgl-kernel](../add-sgl-kernel/SKILL.md) (AOT) for standalone CUTLASS / large C++ projects or wheel-packaged ops; see [kernel-organization](../kernel-organization/SKILL.md) for namespace rules.

---

## Conventions

- **Namespace**: Open `namespace sglang` after includes and close at EOF. Shared `host::`/`device::` helpers resolve unqualified; `load_jit` emits `TVM_FFI_DLL_EXPORT_TYPED_FUNC` inside `namespace sglang`, so `kernel_name` needs no `sglang::` prefix.
- **Tuning policy in Python, not C++**: Prefer making hyperparameters (split factor, block size, vector width, algorithm variant) template parameters chosen by the `@cache_once` module factory over runtime `if`/`switch` dispatch in C++. Assert preconditions with `static_assert`. Keep genuinely per-call runtime knobs as kernel arguments.
- **Cheapest check first (`static_assert` > C++ host check > cached Python > per-call Python)**: Compile-time invariants -> `static_assert`; tensor invariants -> `TensorMatcher` / `CHECK_HOST`; compile-key validation -> `@cache_once` factory; per-call entry point -> only pick module and allocate `out`.
- **State implicit assumptions as `static_assert`** where the code relies on them (tile divides CTA threads, chunks fit in one block).
- **Separate compile-time and runtime branches**: Write `if constexpr (kFlag) { if (cond) { ... } }`, not `if (kFlag && cond)`, unless the body is a single statement.
- **Variant `enum class` crosses by name**: Declare `enum class Mode { A, B };` in a header, mirror in Python as `enum.Enum` with matching member names (docstring naming the header), pass `member.name` to `make_cpp_args`, and bring enumerators in with `using enum <ns>::Mode;` inside `namespace sglang`. No integer casts.
- **No device guard in launchers**: Never add `tvm::ffi::CUDADeviceGuard` or `cudaSetDevice` (engine always calls on current device).
- **Fixed-width integers**: Prefer `int32_t`/`int64_t`/`uint32_t`/`size_t` across FFI. Shapes arrive as `int64_t` (`SymbolicSize::unwrap()`); narrow to `uint32_t` via explicit `static_cast` only where range is known.
- **Comments and charset**: Doxygen (`///` or `/** ... */` with `\brief`/`\param`/`\tparam`/`\return`) in `include/sgl_kernel/` and exported entities; short plain `//` comments inside `csrc/` bodies stating non-local constraints (`.claude/rules/comment-style.md`). Strict ASCII only in C++/CUDA (`grep -nP '[^\x00-\x7F]' <file>`).
- **`namespace details` is private**: Never name `details::` from another module or `using namespace details`; promote shared helpers instead.
- **Read-only pointers**: Use `const T* __restrict__` to enable non-coherent (`LDG`) loads.
- **Register budget & lineinfo**: Target <=64 regs/thread for memory-bound kernels; check with `SGLANG_JIT_LOG_RESOURCE_USAGE=1 SGLANG_JIT_FORCE_RECOMPILE=1`. Use `SGLANG_JIT_ENABLE_LINEINFO=1` for Nsight Compute source view; inspect `build.ninja` / `cuda.cu` in `SGLANG_JIT_CACHE_DIR` (`ninja -t commands`) to rebuild by hand.
- **Enforce alignment**: Vectorized kernels must end `TensorMatcher` validation with `.ensure_alignment(w)` where `w` is the actual vector width (or `LoadStorePattern::get_vec_bytes<...>()`). Strides are not constrained by row size.
- **Reuse the header library**: Check `include/sgl_kernel/` before writing helpers (many have arch-specific fast paths). Promote patterns used in 3+ kernels into `include/sgl_kernel/`.
- **Template only when codegen changes**: Pass arithmetic-only values (scale factors, strides) at runtime so one module serves all values.
- **`TensorMatcher` style**: Never store in a variable (holds spans to initializer lists); one builder call per line with `//` after `TensorMatcher({...})`. Omit `with_strides` for contiguous tensors. Name `SymbolicSize`/`SymbolicDType`/`SymbolicDevice` only when tying 2+ places (use `-1` otherwise). Always state dtype and device.
- **Host checks**: Use `CHECK_HOST(...) << ...` and `CHECK_CUDA(...) << ...` (not legacy `RuntimeCheck`/`RuntimeDeviceCheck`).
- **Inline PTX**: Place one wrapper per instruction in `device::...::ptx`, named after the instruction (`mbar_arrive_expect_tx`), called as `ptx::name(...)`.

---

## Header Library Index (`python/sglang/kernels/jit/include/sgl_kernel/`)

Prefer these over raw CUDA primitives. Full API details and caveats: [references/header-library.md](references/header-library.md).

| Header | Key abstractions |
|---|---|
| `utils.h` | `CHECK_HOST`, `host::Panic`, `host::div_ceil`, `host::irange`, `host::pointer::offset` |
| `once.h` / `logging.h` | `host::init_once`, `SGL_LOG_INFO` / `DEBUG` / `WARNING` |
| `utils.cuh` | `fp16_t`/`bf16_t`/`fp32_t`/`fp8_*`, `SGL_DEVICE`, `SGL_DEVICE_HOST`, `get_lane_id`, `assume_global`/`shared`, `LaunchKernel` (`.enable_pdl`/`.enable_cooperative`), `PDLWaitPrimary`/`PDLTriggerSecondary`, `CHECK_CUDA` |
| `tensor.h` | `TensorMatcher` (`.with_dtype`, `.with_device<kDLGPU>`, `.with_strides`, `.ensure_alignment`, `.verify`), `SymbolicSize`/`DType`/`Device`, `is_type` |
| `ffi.h` | `host::alloc_workspace_tensor` (in `utils.cuh`), `ffi::empty`, `ffi::empty_like`, `ffi::from_blob` |
| `type.cuh` | `DTypeTrait<T>`, `packed_t<T>`, `device::cast`, `device::unpack`, `ReductionOp`/`ReductionTrait` |
| `vec.cuh` | `device::AlignedVector<T, N>`, `device::LoadStoreBytes` |
| `tile.cuh` | `device::tile::Memory<T>::cta` / `warp` / `thread` |
| `bits.h` | `constexpr` `host::is_pow2`, `log2_floor`/`ceil`, `round_up_pow2`/`down_pow2` |
| `math.cuh` | `device::math::*`, `fma_f32_bf16`, `fma_f32x2`, `fast_mod_div_u32_t` |
| `activation.cuh` | `device::activation::sigmoid`/`silu`/`gelu`/`gelu_tanh`/`softplus`/`relu2` (`kFastMath`) |
| `warp.cuh` | `warp::load_bytes`/`store_bytes`, `LoadStorePattern::get_vec_bytes`, `warp::reduce_*`, `inclusive_*`, `broadcast`, `elect_one_lane` |
| `cta.cuh` | `device::cta::reduce_max` |
| `atomic.cuh` | `atomic::max`, `atomic::Event`, ordered `atomic::ptx::*` |
| `runtime.cuh` | `get_blocks_per_sm`, `get_sm_count`, `set_max_dynamic_smem_per_device`, `init_per_device`, `set_prefer_l1_carveout` (do not query arch at runtime; use `SGL_CUDA_ARCH` macros) |
| `ptx/barrier.cuh` | `ptx::mbar_init`, `mbar_arrive`, `mbar_arrive_expect_tx`, `mbar_wait_parity`, `to_shared` |
| `algorithm.cuh` | `device::merge_sort<N>` |
| `gemm/dot_product.cuh` | `device::dot_product_vec` |
| `debug/trace.cuh` | `SGL_TRACE_DECLARE_*` / `SGL_TRACE_SCOPE` (debug only; never commit) |

---

## Workflow

### Step 0 (optional): Generate `.clangd`

```bash
python -m sglang.kernels.jit
python -m sglang.kernels.jit --dep cutlass flashinfer  # if using cutlass/flashinfer
```

### Step 1: Implement CUDA kernel (`python/sglang/kernels/jit/csrc/<group>/<name>.cuh`)

Write the device kernel and TVM-FFI host launcher inside `namespace sglang`, validating every `tvm::ffi::TensorView` with `TensorMatcher` and launching via `LaunchKernel`. See the full worked `scale.cuh` listing in [references/example-scale.md](references/example-scale.md) and real kernels in `csrc/elementwise/{add_constant,rmsnorm,qknorm}.cuh`.

### Step 2: Add Python wrapper (`python/sglang/kernels/ops/<group>/<name>.py`)

Wrappers live in `kernels/ops/<group>/`, never under `kernels/jit/`. Compile and cache modules with `@cache_once` (not `functools.lru_cache`, which breaks `torch.compile`), passing `make_cpp_args(...)` and `is_arch_support_pdl()` to `load_jit`. Keep the public entry point thin and document it with a concise one-line docstring per `.claude/rules/comment-style.md` (no NumPy `Parameters`/`Returns` blocks). See [references/example-scale.md](references/example-scale.md).

### Step 3: Register the public entry point (required)

Add lazy metadata in `python/sglang/kernels/ops/<group>/__init__.py` without importing the implementation:

```python
from sglang.kernels import spec
from sglang.kernels.registry import register_op
from sglang.kernels.spec import KernelBackend

register_op("elementwise.scale", KernelBackend.JIT, spec.CUDA_ONLY)
```

This resolves `sglang.kernels.ops.elementwise.scale:scale`. Match the implementation's actual capabilities and follow [kernel-organization](../kernel-organization/SKILL.md#register-the-public-entry-point) for shared modules, aliases, and `BaseFusedOp`.

### Step 4 (optional): Build flags and architecture gating

Pass `extra_cuda_cflags=["--use_fast_math"]` to `load_jit` when math precision allows (`-O3` is default). Gate unsupported GPUs in Python before `load_jit` using `sglang.kernels.arch.current_arch()` at call time (never import time or raw `torch.cuda.get_device_*`):

```python
from sglang.kernels.arch import current_arch

if not current_arch().is_sm_at_least(9):
    raise RuntimeError("This kernel requires SM90 (Hopper) or later")
```

Match the runtime gate to registered capabilities: `is_sm(12, 0)` is SM120 only (`is_sm(12)` includes SM121); `is_sm(10, 0)` is SM100 only (`is_sm_at_least(10)` admits SM120/121, which lack tcgen05/TMEM).

### Step 5: Write CI tests (required)

Follow [write-sglang-test](../write-sglang-test/SKILL.md) for AST-literal registration, `run_suite.py`, and admission rules. Kernel-specific delta:

- **Placement**: `test/registered/kernels/ops/<group>/test_<name>.py`; shared helpers in `sglang.test.kernels`; never register inside `python/sglang/`.
- **Runners** (`stage="base-b-kernel-unit"`): default `runner_config="1-gpu-small"` (SM120). Add `"1-gpu-large"` (H100) only for SM90-specific paths (wgmma, warp-specialized TMA, FA3, DeepGEMM/FlashMLA SM90) or >32 GB VRAM, and `"4-gpu-b200"` for SM100 paths. Check `PER_COMMIT_SUITES` in `test/run_suite.py` and `.github/workflows/pr-test-jit-kernel.yml`.
- **Full grids on nightly**: Scheduled runs set `SGLANG_JIT_KERNEL_RUN_FULL_TESTS=1`; use `should_run_full_tests` / `get_ci_test_range` from `sglang.kernels.jit.utils.common`.
- **Parallel compile**: Pre-compile template instantiations in a module-scoped autouse fixture (or before benchmark timing) so serial JIT compiles do not dominate runtime:

```python
@pytest.fixture(scope="module", autouse=True)
def _build_all():
    parallel_compile(functools.partial(_jit_scale_module, d) for d in DTYPES)
```

Run like CI: `(cd test && python3 run_suite.py --hw cuda --suite base-b-kernel-unit-test-1-gpu-small)`. Full test example in [references/example-scale.md](references/example-scale.md).

### Step 6: Add a benchmark (required)

Place `bench_<name>.py` under `test/registered/kernels/benchmark/<group>/` with `stage="base-b-kernel-benchmark"` (`1-gpu-large`, `1-gpu-small`, or `1-gpu-b200`) using `sglang.kernels.jit.benchmark.marker`. Every benchmark must defeat L2 cache reuse ([rules/kernel-benchmark.md](../../../.claude/rules/kernel-benchmark.md)). Full `marker` API, CI regression gating, `bench_scale.py`, and baseline commands: [references/benchmark-marker.md](references/benchmark-marker.md).

---

## Troubleshooting

- **`No CI registry found in ...`**: Add module-level `register_cuda_ci(...)` with literal `est_time`, `stage`, and `runner_config` (non-literals break AST collection).
- **JIT compilation fails**: Verify `.cuh` is under `python/sglang/kernels/jit/csrc/` and prune unnecessary template combinations.
- **CUDA crash / illegal memory access**: Run with `CUDA_LAUNCH_BLOCKING=1` and `compute-sanitizer --tool memcheck python ...`.
- **Unstable benchmark / missing GB/s**: Keep all read, in-place, and write tensors in `graph_clone_args` (default `"all"`); pass written tensors via `memory_output=(...)` for in-place kernels returning `None`; check `SGLANG_JIT_BENCHMARK_DISABLE_LOG_BANDWIDTH`.

## References

- [references/header-library.md](references/header-library.md) -- complete `include/sgl_kernel/` API manual
- [references/example-scale.md](references/example-scale.md) -- full `scale.cuh`, `scale.py`, and `test_scale.py` listings
- [references/benchmark-marker.md](references/benchmark-marker.md) -- `marker` benchmark API, CI gating, and baseline comparison
- [performance-cuda.md](performance-cuda.md) -- roofline, SASS, SM100, and in-kernel tracing
- `docs/docs/developer_guide/development_jit_kernel_guide.mdx`
- `python/sglang/kernels/jit/utils/compile/` (`loader.py`, `cpp_args.py`, `parallel.py`), `utils/common.py`, `arch/`

Files touched for a new JIT op `<group>.<name>`:
`kernels/jit/csrc/<group>/<name>.cuh`, `kernels/ops/<group>/<name>.py`, `kernels/ops/<group>/__init__.py`, `test/registered/kernels/ops/<group>/test_<name>.py`, `test/registered/kernels/benchmark/<group>/bench_<name>.py`.
