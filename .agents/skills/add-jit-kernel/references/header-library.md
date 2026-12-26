# Common Abstractions in `python/sglang/kernels/jit/include/sgl_kernel/`

**Always prefer these abstractions over raw CUDA primitives.** They provide safety, readability, and consistency with the rest of the codebase. The only reason to drop to raw primitives is performance the abstraction cannot reach -- a trade you make deliberately, and justify in a comment.

## `utils.h` -- Host-side utilities

```cpp
#include <sgl_kernel/utils.h>
```

- **`CHECK_HOST(cond) << "msg " << value`** -- **Preferred** runtime check: stream-style, throws `PanicError` with file/line info on failure. Zero overhead on the true path -- the message expressions are only evaluated when the check fails.
- **`host::RuntimeCheck(cond, args...)`** -- Function-style alternative to `CHECK_HOST`. Note its message args are always evaluated (even when the check passes), so prefer `CHECK_HOST` -- especially on hot paths.
- **`host::Panic(args...)`** -- Unconditionally throw a `PanicError` with a descriptive message.
- **`host::div_ceil(a, b)`** -- Integer ceiling division `(a + b - 1) / b`.
- **`host::irange(n)`** / **`host::irange(start, end)`** -- Range views for cleaner loops.
- **`host::pointer::offset(ptr, offsets...)`** -- Byte-safe pointer arithmetic on `void*`. Use this instead of raw casts.

## `once.h` / `logging.h` -- One-time host initialization and logging

- **`host::init_once([&] { ... })`** -- `std::call_once` without a caller-owned flag; runs the lambda once per call site and returns a stable reference to its result. **`host::init_once(key, [&] { ... })`** does the same once per `(call site, key)`. Use these instead of hand-rolled `static` caches in launchers. The lambda type must be unique (pass a `Tag` type otherwise), and it must not re-enter the same instantiation.
- **`SGL_LOG_INFO << ...`** / `SGL_LOG_DEBUG` / `SGL_LOG_WARNING` -- host-side stream logging, filtered by `SGLANG_JIT_LOG_LEVEL` (default `WARNING`).

## `utils.cuh` -- Device-side utilities + `LaunchKernel`

```cpp
#include <sgl_kernel/utils.cuh>
```

- **Type aliases**: `fp16_t`, `bf16_t`, `fp32_t`, `fp8_e4m3_t`, `fp8_e5m2_t` and their packed variants `fp16x2_t`, `bf16x2_t`, `fp32x2_t`, etc.
- **`SGL_DEVICE`** -- Expands to `__forceinline__ __device__`. Use on all device functions.
- **`SGL_DEVICE_HOST`** -- `__forceinline__ __device__ __host__`. Use it when a `constexpr` helper must be callable from both the kernel and its launcher, so the two cannot drift.
- **`device::kWarpThreads`** -- Constant `32` (the codebase's *logical* warp width). `kWarpSize` is an alias. Note this is a group size, not the hardware wave: on gfx950 `warpSize` is 64, and `warp::kFullWidth` reflects that.
- **`device::get_lane_id<kNumThreads = kWarpThreads>()`** -- this thread's index within its logical group. **Prefer it over `threadIdx.x % kNumThreads` whenever the value feeds an address.** On CUDA the lane register is one read that folds into the address computation, whereas the modulo is a derived value the compiler re-materializes at *every* address scale -- 8 instructions and 2 registers on a two-tile warp copy, measured on sm_100a. It picks the cheaper form per platform, so callers never need to care. Only equals the true in-warp lane when `blockDim.x` is a multiple of `kNumThreads`.
- **`device::load_as<T>(ptr, offset)`** / **`device::store_as<T>(ptr, val, offset)`** -- Type-safe loads/stores from `void*`.
- **`device::assume_global(ptr)`** / **`device::assume_shared(ptr)`** -- return `ptr` and tell the compiler which address space it points to (no-ops on ROCm). After an asm with a `"memory"` clobber such as `PDLWaitPrimary`, loads through `__grid_constant__` pointer fields become generic `LD.E` (a 32-byte access splits in two); wrap the pointer right before the access. nvcc 13.4 honors the hint on sm_100+ and ignores it on sm_90a.
- **`device::pointer::offset(ptr, offsets...)`** -- Pointer arithmetic on device.
- **`device::enable_smem_spilling()`** -- emits the CUDA 13 `enable_smem_spilling` pragma, so register spills go to shared memory instead of local memory. Spills then no longer show up as stack bytes in the resource log, so check the shared-memory size too.
- **`device::get_tmem_cols(n)`** -- rounds a TMEM column count up to a legal allocation size (32..512, power of two).
- **`host::LaunchKernel(grid, block, device_or_stream [, smem])`** -- RAII kernel launcher that:
  - Resolves the CUDA stream from a `DLDevice` via TVM-FFI automatically.
  - Checks the CUDA error with file/line info after launch via `operator()(kernel, args...)`.
  - Supports `.enable_pdl(bool)` for PDL (Programmatic Dependent Launch, SM90+).
  - Supports `.enable_cooperative(bool)` for grids whose CTAs wait on each other: the launch fails instead of hanging when the grid cannot be co-resident.
- **`device::PDLWaitPrimary<kUsePDL>()`** / **`device::PDLTriggerSecondary<kUsePDL>()`** -- The two halves of PDL, on sm_90+ (no-ops on older archs and ROCm). Their guarantees are **not** symmetric:
  - `PDLTriggerSecondary` (`griddepcontrol.launch_dependents`) only lets the next kernel in the stream *start* early. It carries no memory ordering and publishes nothing -- matching that, the header's asm has no `"memory"` clobber.
  - `PDLWaitPrimary` (`griddepcontrol.wait`) is the ordering point: it waits until the preceding kernel has fully finished and its writes are visible.

  So every read of data the preceding kernel produced must come after `PDLWaitPrimary()`. What overlaps with the primary's tail is whatever you put *before* the wait -- loading parameters, computing indices, touching buffers the primary never wrote -- so a kernel that waits on its first line gains nothing. Neither call is a barrier: threads may reach or skip them independently. See "Programmatic Dependent Launch and Synchronization" in the CUDA C++ Programming Guide.
- **`CHECK_CUDA(expr) << "context"`** -- Stream-style CUDA error check; evaluates `expr` once and throws `PanicError` with `cudaGetErrorString` + file/line info if it is not `cudaSuccess`. Extra streamed context is optional.
- **`host::RuntimeDeviceCheck(cudaError_t)`** -- Function-style alternative to `CHECK_CUDA`. It takes no context message, so prefer `CHECK_CUDA`, which builds its error object only on the failure path.

## `tensor.h` -- Tensor validation (`TensorMatcher`, Symbolic types)

```cpp
#include <sgl_kernel/tensor.h>
```

This is the **primary validation API** for all kernel launchers. Use it to validate every `tvm::ffi::TensorView` argument.

- **`host::SymbolicSize{"name"}`** -- A named symbolic dimension. Call `.set_value(n)` to pin it, `.unwrap()` to extract after verification.
- **`host::SymbolicDType`** -- Symbolic dtype. Use `.set_options<Ts...>()` to restrict allowed types.
- **`host::SymbolicDevice`** -- Symbolic device. Use `.set_options<kDLGPU>()` to restrict to the GPU (`kDLGPU` / `kDLGPUHost` from `sgl_kernel/utils.cuh` resolve to the CUDA or ROCm device type). Options set on the symbol stay in force when it is later passed to `.with_device(device_sym)` without a type list. Keep `kDLCUDA` only in kernels that cannot build on ROCm (inline PTX, cute/cutlass, flashinfer).
- **`host::TensorMatcher({dims...})`** -- Fluent builder for tensor validation:
  - `.with_dtype<T>()` -- require a specific C++ type (e.g. `fp16_t`)
  - `.with_dtype<T1, T2, ...>()` -- allow a set of types
  - `.with_device<kDLGPU>(device_sym)` -- require the GPU and bind the checked device to a `SymbolicDevice`
  - `.with_strides({strides...})` -- validate strides (omit to require contiguous)
  - `.ensure_alignment(bytes)` -- require the data pointer **and every stride except the innermost** to be a multiple of `bytes` (a power of two). Size-1 dimensions are skipped, since their strides are arbitrary. This is how a vectorized kernel states its precondition.
  - `.verify(tensor_view)` -- execute the check; throws `PanicError` with full context on failure; **chainable** (`verify(a).verify(b)` to check multiple tensors with the same shape)
- **`host::is_type<T>(dtype)`** -- whether a `DLDataType` denotes the C++ type `T` (e.g. `fp16_t`).

**Typical pattern:**
```cpp
auto N = SymbolicSize{"num_elements"};
auto device = SymbolicDevice{};
device.set_options<kDLGPU>();
TensorMatcher({N})  //
    .with_dtype<fp16_t>()
    .with_device<kDLGPU>(device)
    .ensure_alignment(16)  // e.g. for 128-bit vectorized load/store
    .verify(dst)
    .verify(src);  // same shape, dtype, device as dst
const int64_t n = N.unwrap();
const DLDevice dev = device.unwrap();
const int64_t last_dim = 128;
TensorMatcher({N, last_dim})  // a fixed dimension can be a plain integer
    .with_dtype<fp16_t>()
    .with_device<kDLGPU>(device)
    .verify(tensor_2d);
```

## `ffi.h` -- Tensor allocation and blob wrapping (`host::ffi::`)

```cpp
#include <sgl_kernel/ffi.h>
```

The counterpart to `tensor.h`: that one validates what came in, this one produces new `tvm::ffi::Tensor` values. Allocation goes through the environment allocator (`TVMFFIEnvTensorAlloc`), so buffers come from PyTorch's caching allocator rather than a raw `cudaMalloc`.

- **`host::alloc_workspace_tensor(nbytes, device)`** (declared in `utils.cuh`) -- **the way to get scratch memory**: a 1-D `uint8` tensor of `nbytes`, or an empty tensor when `nbytes == 0`. Hold the returned `Tensor` in a local across every launch that touches it -- it frees on destruction.
- **`host::ffi::empty(shape, dtype, device)`** -- Uninitialized tensor; `shape` accepts a braced list, so `ffi::empty({rows, sizeof(Plan)}, dtype, device)` works for a typed scratch array.
- **`host::ffi::empty_like(tensor_view)`** -- Same shape, dtype, and device as an existing tensor.
- **`host::ffi::from_blob(data, shape, dtype, device[, deleter, stride, byte_offset])`** / **`from_blob_like(data, tensor_view, ...)`** -- View memory you already own as a `Tensor`, no copy. The default deleter does nothing, so ownership stays with the caller; pass one only when the `Tensor` should own the block. Strides default to contiguous.

## `type.cuh` -- `DTypeTrait<T>`, `packed_t<T>`, and reduction traits

```cpp
#include <sgl_kernel/type.cuh>
```

- **`DTypeTrait<T>`** -- Static trait struct, specialized for integral types, `fp32_t`, `fp16_t`, `bf16_t`, `fp8_e4m3_t`, and their packed x2/x4 variants. Provides:
  - `DTypeTrait<T>::from(value)` -- convert from another type via the right CUDA intrinsic (e.g. `fp32_t` -> `fp16_t`)
  - `DTypeTrait<T>::abs/max/min` -- type-dispatched math (fp32, fp16/bf16 scalar and x2, integrals)
  - `DTypeTrait<T>::sqrt/rsqrt/exp/sin/cos(x)` -- `fp32_t` only
  - Metadata: `packed_t` / `unpacked_t` / `kVecSize` (packed layout), `kFloatMax` (dtype max as float, e.g. 448.0f for fp8-e4m3), `kZeroBits`
- **`packed_t<T>`** -- Two-element packed alias: `packed_t<fp16_t>` = `fp16x2_t`, `packed_t<bf16_t>` = `bf16x2_t`, `packed_t<fp32_t>` = `fp32x2_t`. Use for vectorized loads/stores.
- **`device::cast<To, From>(value)`** -- Type-safe cast using `DTypeTrait`, e.g. `cast<fp32x2_t, fp16x2_t>(v)`.
- **`device::unpack(value)`** -- View a packed value as an `unpacked_t[kVecSize]` array reference (e.g. `fp32x2_t` -> `fp32_t[2]`); element writes propagate back to the packed value.
- **`device::ReductionOp` (`SUM`/`MAX`/`MIN`) and `device::ReductionTrait<Op, T>::reduce(x, y)`** -- One binary reduction step, dispatched through `DTypeTrait` (packed types reduce elementwise). This is the engine behind `warp::reduce`; use it directly when writing custom reductions.

## `vec.cuh` -- Vectorized memory access (`AlignedVector`)

```cpp
#include <sgl_kernel/vec.cuh>
```

- **`device::AlignedVector<T, N>`** -- Aligned storage for N elements of type T. N must be a power of two, `sizeof(T)*N <= 32`. Enables vectorized loads/stores for bandwidth efficiency. In terms of API/codegen constraints, the upper bound is 256-bit; in practice, 128-bit is the portable default, while 256-bit vectorization is typically only viable on `SM100+` and should be gated by an architecture check when needed.
  - `.load(ptr, offset)` -- vectorized load from `ptr[offset]`
  - `.store(ptr, offset)` -- vectorized store to `ptr[offset]`
  - `.fill(value)` -- fill all N elements with `value`
  - `operator[](i)` -- element access
- **`device::LoadStoreBytes`** -- named widths to pass around instead of bare integers: `MAX_GMEM` (arch-dependent, 32 on Blackwell), `MAX_SMEM` (16), `MAX_PORTABLE` (16, safe on CUDA and HIP), `MIN_COALALESCED` (4), and `RAW_1B` .. `RAW_32B`.

## `tile.cuh` -- `tile::Memory` (strided memory access pattern)

```cpp
#include <sgl_kernel/tile.cuh>
```

- `tile::Memory<T>` is fundamentally a **1D cooperative accessor** over a contiguous region.
- **`device::tile::Memory<T>::cta(blockDim.x)`** -- Creates a tile accessor where each thread handles `tid = threadIdx.x` with stride `tsize` (for `cta(blockDim.x)`, this is `blockDim.x`). Common for loops over a 1D array.
- **`device::tile::Memory<T>::warp()`** -- the 32-lane flavor, and what `warp::load_bytes` is built on. It takes its lane index from `get_lane_id()` rather than `threadIdx.x % 32`, for the addressing reason described under `utils.cuh`. Use `warp(int n)` for a narrower sub-group; that overload keeps the modulo, since a hardware lane index is the wrong grouping below 32.
- **`device::tile::Memory<T>::thread()`** -- single-thread accessor, no cooperation.
- **`.load(ptr, offset)`** -- loads `ptr[tid + offset * tsize]`
- **`.store(ptr, val, offset)`** -- stores to `ptr[tid + offset * tsize]`
- **`.in_bound(n, offset)`** -- boundary check

For a **2D tile**, either flatten `(row, col)` into a linear tile index first, or compute the address manually with `ptr[row * stride + col]` using your thread/block coordinates.

## `bits.h` -- Compile-time bit helpers (`host::`)

```cpp
#include <sgl_kernel/bits.h>
```

`constexpr` wrappers over `<bit>`, usable in `static_assert` and in template arguments: `host::is_pow2(x)`, `log2_floor(x)`, `log2_ceil(x)` (both `-1` for `x == 0`), `round_up_pow2(x)`, `round_down_pow2(x)`. They live in `host::` but are constant-expression-only, so device-side `static_assert` can call them.

## `math.cuh` -- Device math (`device::math::`)

```cpp
#include <sgl_kernel/math.cuh>
```

- `device::math::max/min<T>(a, b)` -- type-dispatched binary math via `DTypeTrait`
- `device::math::abs/sqrt/rsqrt/exp/sin/cos<T>(x)` -- type-dispatched unary math via `DTypeTrait`
- `device::math::fma_f32_bf16(a, b, acc)` -- bf16 * bf16 (or bf16 * fp32) -> fp32 FMA. On Blackwell it is one `fma.rn.f32.bf16` with no explicit converts; elsewhere a bit-identical fallback. Use it for mixed-precision dot products so every kernel rounds the same way.
- `device::math::fma_f32x2/mul_f32x2/add_f32x2(a, b[, c])` -- packed fp32 ops (`FFMA2` / `FMUL2` / `FADD2` on SM100+, bit-identical fallback elsewhere). They halve the issue slots, not the FMA throughput, so they help only issue-bound code.
- **`device::math::fast_mod_div_u32_t`** -- division and modulo by a divisor fixed at launch time (a runtime value passed into the kernel, e.g. a head count), via a multiply-high and a shift instead of a software division. Build it on the host (`fast_mod_div_u32_t{d}`) and pass it by value; then `n / d`, `n % d` or `math::div(n, d)` for both. Only exact for divisors below 2^31 and unsigned dividends of at most 32 bits.

## `activation.cuh` -- FP32 activations (`device::activation::`)

```cpp
#include <sgl_kernel/activation.cuh>
```

- `sigmoid/silu/gelu/gelu_tanh/softplus/sqrt_softplus/relu2<kFastMath = true>(x)` -- one implementation per activation, independent of `--use_fast_math`. `kFastMath = true` is approximate PTX without slow-path branches (sigmoid / SiLU as `rcp.approx(1 + ex2.approx(...))`, relative error around 1e-6); `kFastMath = false` reproduces eager PyTorch (ATen formula and order, libdevice transcendentals, IEEE division). Use the precise mode where a test compares against torch bit for bit.
- The fast `gelu_tanh` uses one `tanh.approx`; `1 + tanh` cancels for negative x, so its relative error grows there. Use it only for outputs stored in bf16 / fp8.

## `warp.cuh` -- Warp-level primitives

```cpp
#include <sgl_kernel/warp.cuh>
```

**Vectorized row copy -- reach for this before hand-rolling.** A warp cooperatively moving one contiguous row is the single most common shape in this tree, and it used to be re-implemented per kernel.

- **`warp::load_bytes<kBytes, kPattern>(src)`** / **`warp::store_bytes<kBytes, kPattern>(dst, val)`** -- the whole warp moves `kBytes` from/to one contiguous row. `kBytes` is arbitrary, down to 1; the helper picks the widest vector that divides it and handles the ragged tail. The returned value is opaque and encodes the width, so a load and its matching store **must use the same `<kBytes, kPattern>`**.
- **`warp::LoadStorePattern`** -- the `kPattern` values, and the sign carries the meaning. A **negative** one (`WARP_UNIFORM_16B` and friends: `_GMEM`, `_SMEM`, `_4B`/`_8B`/`_32B`) says *the whole warp splits this row*, so the width is derived from the per-lane share (`gcd(kBytes / 32, |kPattern|)`), falling back to `gcd(kBytes, 4)` when the row is too narrow to give every lane 4 bytes. A **positive** one (a bare `LoadStoreBytes` value) makes no warp-splitting assumption and just caps the per-thread vector at `gcd(kBytes, kPattern)`. `WARP_UNIFORM_16B` is the usual choice for a row copy.
- **`LoadStorePattern::get_vec_bytes<kBytes, kPattern>()`** -- the width actually chosen. `SGL_DEVICE_HOST`, so **the launcher must call this to feed `.ensure_alignment(...)`**. Pass it the same value the kernel passes `load_bytes` -- for a split row that is the *per-warp share*, not the whole row; the full row can resolve to a different width and would under-constrain the strides.

**Reductions.**

- `warp::reduce<Op, kStart, kFinish>(value, active_mask)` -- `Op` is a `device::ReductionOp` (`SUM`/`MAX`/`MIN`). `kStart` and `kFinish` bound a range of lane-index bits: `<N, 1>` reduces within contiguous groups of `N` lanes, `<kFullWidth, N>` reduces *across* groups at the same offset. The operation is **symmetric** -- `<A, B>` and `<B, A>` reduce the same lane set.
- `warp::reduce_sum/reduce_max/reduce_min<kStart, kFinish>(value)` -- wrappers. Work for any type with a `ReductionTrait`: floats, integers, packed x2. This is more widely used in practice than generic `reduce`.
- `warp::inclusive_reduce<Op, kWidth, kStart, kFinish>(val, lane_id, mask)` and `inclusive_sum` / `inclusive_max` / `inclusive_min` -- segmented inclusive scan: every lane keeps its own running total, unlike `reduce`. Forward when `kStart < kFinish`, backward when `kStart > kFinish`. `lane_id` defaults to `get_lane_id<kWidth>()`, which is correct by construction -- only pass it if you already have the **segment-relative** index (`threadIdx.x % kWidth`); a warp-relative one silently corrupts every segment past the first when `kWidth < 32`.
- `warp::broadcast<kWidth>(value, src_lane)` -- `src_lane` is **segment-relative**: each `kWidth` segment reads its own lane, not one warp-wide source.
- `warp::get_lane_id`, `warp::elect_one_lane()` (one elected lane, for gating a single-thread TMA issue; CUDA-only), `warp::kFullMask` and `warp::kFullWidth` (32 on CUDA, 64 on HIP -- note this differs from `kWarpThreads`).

## `cta.cuh` -- CTA-level primitives

```cpp
#include <sgl_kernel/cta.cuh>
```

- `device::cta::reduce_max<T>(value, smem, min_value)` -- CTA-wide max using shared memory + warp reduction. Caller is responsible for a `__syncthreads()` after if the result in `smem[0]` is needed.

## `atomic.cuh` -- Atomic operations

```cpp
#include <sgl_kernel/atomic.cuh>
```

- `device::atomic::max(float* addr, float value)` -- float atomic max (handles negative values correctly via bit tricks).
- `device::atomic::ptx::red_release_add_u32` / `red_relaxed_add_u32` / `atom_acquire_add_u32` / `atom_acquire_cas_b32` / `load_acquire_u32` -- GPU-scope global atomics with explicit memory ordering, for hand-written cross-CTA protocols (a release add after writing a partial, an acquire load before reading the others).
- **`device::atomic::Event`** -- a cross-CTA arrive/wait counter in one 32-bit word. Producers call `arrive()`; consumers call `wait(num_producers)` (exactly one consumer) or `wait_multi<kConsumerBits>(num_producers, num_consumers, n)` (several). The last released consumer resets the word, so one `Event` is reusable across launches with no host re-zero. Preconditions, all of them load-bearing:
  - the word must be **zeroed by the host** before first use, and must live in **global** memory -- a shared or local `Event` is an illegal address;
  - `arrive()` is a release and the waits are acquires, so a producer's writes before `arrive()` are visible after the wait;
  - **generations must be explicitly ordered** -- the word has no phase bit, so overlapping generation N+1 with a consumer still in generation N is undefined behavior (a lagging consumer never exits);
  - `wait()` and `wait_multi()` lay the word out incompatibly; mixing them on one `Event` is undefined behavior.

## `runtime.cuh` -- Occupancy and device info

```cpp
#include <sgl_kernel/runtime.cuh>
```

- `host::runtime::get_blocks_per_sm(kernel, block_dim)` -- max active blocks per SM (occupancy)
- `host::runtime::get_sm_count(device_id [, use_cache])` -- number of SMs on the device. Memoized per device ordinal, so it is cheap enough to call on a launch path; pass `use_cache=false` to force a driver query.
- `host::runtime::get_cc_major` / `get_cc_minor` / `get_sm_version` -- compute capability, same caching.
- `host::runtime::get_max_smem_per_block(device_id, opt_in = true)` -- the per-block shared-memory limit (the opt-in limit by default), cached per device.
- `host::runtime::set_max_dynamic_smem_per_device<kernel>(device, bytes)` -- opt a kernel into more than 48 KB of dynamic shared memory, once per device. Prefer it over calling `cudaFuncSetAttribute` on every launch, which costs host time and races when several modules build in parallel.
- `host::runtime::init_per_device(device, [&] { ... })` -- run an idempotent setup (a function attribute) once per device. The general form behind the helper above.
- `host::runtime::set_prefer_l1_carveout(kernel, block_threads, dyn_smem)` -- prefer the largest L1 carveout that keeps the kernel's default occupancy. It helps kernels that use little shared memory but reuse data through L1. Wrap it in `init_per_device`.

**Do not query the architecture at runtime in C++.** The JIT compiles for the exact local GPU, so the arch is a *compile-time* fact: `SGL_CUDA_ARCH` is injected by `load_jit`, and `SGL_ARCH_HOPPER_OR_GREATER` / `SGL_ARCH_BLACKWELL_OR_GREATER` / `device::kMaxVecBytes` are derived from it. Reach for `get_cc_*` only for something the arch genuinely does not determine. (Python-side gating, before `load_jit`, uses `current_arch()`.) SM *count* is the opposite case -- it varies within an arch (B200 vs B300 vs a MIG slice), so it has to stay a runtime query.

**Persistent kernel pattern** (cap blocks to SM count * occupancy):
```cpp
static const uint32_t max_occ = runtime::get_blocks_per_sm(kernel, kBlockSize);
static const uint32_t num_sm  = runtime::get_sm_count(device.unwrap().device_id);
const auto num_blocks = std::min(num_sm * max_occ, div_ceil(n, kBlockSize));
LaunchKernel(num_blocks, kBlockSize, device.unwrap())(kernel, params);
```

## `ptx/barrier.cuh` -- mbarrier wrappers (`device::ptx::`)

- `ptx::mbar_init(bar, count)`, `ptx::mbar_arrive(bar)`, `ptx::mbar_arrive_expect_tx(bar, bytes)` (arrive plus TMA byte count), `ptx::mbar_wait_parity(bar, parity)`, and `ptx::to_shared(ptr)` for the 32-bit shared address that inline PTX expects.
- Only parity waits are wrapped. The caller owns the phase bit and flips it when the stage ring wraps. Start a consumer-first wait at parity 0 and a producer-first wait (waiting for a slot nobody has used yet) at parity 1; getting this wrong hangs on the second round. The header comment explains the rule.

## `algorithm.cuh` -- Small sorting networks

- `device::merge_sort<N>(a)` -- sorts a register array of `N` keys in descending order with a fully unrolled Batcher merge network built at compile time. It suits small per-thread top-k or sort steps where `N` is a template constant.

## `gemm/dot_product.cuh` -- Shared dot-product kernel

- `device::dot_product_vec(a, b, acc)` -- accumulates `sum a[i] * b[i]` over two `AlignedVector`s of `bf16x2_t` (or bf16 * fp32) into an fp32 `acc`, in element order, one rounding per product. Small-GEMM and GEMV kernels share it, so they agree bitwise where their ranges overlap. Reuse it rather than writing another dot-product loop.

## `debug/trace.cuh` -- In-kernel event tracing (debugging only)

- Per-warp ranges and marks (`SGL_TRACE_DECLARE_*` at namespace scope, `SGL_TRACE_SCOPE` / `MARK` / ... in device code), recorded by `sglang.kernels.jit.debug.trace.capture()`. Every macro is empty unless `SGLANG_JIT_DEBUG_TRACE` is set: `iket` (NVIDIA IKET, `%globaltimer` ns, Hopper or newer) or `naive` (`%clock` cycles, any architecture; `naive-debug` checks its usage rules). Never commit instrumented kernels.
- Usage, rules and costs of both backends: [performance-cuda.md](../performance-cuda.md), "In-kernel tracing".
