# End-to-End Example: `elementwise.scale`

Worked tutorial implementation for [add-jit-kernel](../SKILL.md).

## CUDA kernel (`python/sglang/kernels/jit/csrc/elementwise/scale.cuh`)

```cpp
// NOTE: Comments for headers are not common in practice.
// Shown here for tutorial purposes to highlight the key abstractions.
#include <sgl_kernel/tensor.h>   // TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/type.cuh>   // DTypeTrait, fp16_t, bf16_t, fp32_t
#include <sgl_kernel/utils.h>    // CHECK_HOST, div_ceil
#include <sgl_kernel/utils.cuh>  // LaunchKernel, SGL_DEVICE
#include <sgl_kernel/vec.cuh>    // AlignedVector

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

namespace sglang {

/**
 * \brief Element-wise scale using vectorized 128-bit loads/stores.
 *
 * \tparam T       Element type: fp16_t | bf16_t | fp32_t
 * \tparam kVecN   Elements per vector load (e.g. 8 for fp16)
 * \tparam kUsePDL Whether to emit the PDL wait/trigger pair
 * \param dst      Output buffer, `n_total` elements
 * \param src      Input buffer, `n_total` elements
 * \param factor   Runtime scale factor
 * \param n_total  Number of elements to scale
 */
template <typename T, int kVecN, bool kUsePDL>
__global__ void scale_kernel(T* __restrict__ dst,
                              const T* __restrict__ src,
                              float factor,
                              uint32_t n_total) {
  using vec_t = device::AlignedVector<T, kVecN>;
  const uint32_t n_vecs = n_total / kVecN;

  // If using PDL, wait for primary kernel before any global memory load.
  // This is NOT a synchronization point; some threads can early exit before this.
  device::PDLWaitPrimary<kUsePDL>();

  // --- vectorized body ---
  const uint32_t vec_stride = blockDim.x * gridDim.x;
  for (uint32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
       vi < n_vecs;
       vi += vec_stride) {
    vec_t v;
    v.load(src, vi);
#pragma unroll
    for (int i = 0; i < kVecN; ++i) {
      v[i] = static_cast<T>(static_cast<float>(v[i]) * factor);
    }
    v.store(dst, vi);
  }

  // --- scalar tail ---
  const uint32_t base = n_vecs * kVecN;
  const uint32_t scalar_stride = blockDim.x * gridDim.x;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
       base + i < n_total;
       i += scalar_stride) {
    dst[base + i] = static_cast<T>(static_cast<float>(src[base + i]) * factor);
  }

  // If using PDL, signal secondary kernel to start after all threads finish.
  device::PDLTriggerSecondary<kUsePDL>();
}

/**
 * \brief Validate the tensors, select the vector width, launch `scale_kernel`.
 *
 * \tparam T       Element type: fp16_t | bf16_t | fp32_t
 * \tparam kUsePDL Whether to launch with PDL enabled
 * \param dst      Output tensor; same shape / dtype / device as `src`
 * \param src      Input tensor on GPU
 * \param factor   Runtime scale factor
 */
template <typename T, bool kUsePDL>
void scale(tvm::ffi::TensorView dst, tvm::ffi::TensorView src, float factor) {
  using namespace host;

  SymbolicSize N = {"num_elements"};
  SymbolicDevice device_;
  device_.set_options<kDLGPU>();

  TensorMatcher({N})  //
      .with_dtype<T>()
      .with_device<kDLGPU>(device_)
      .ensure_alignment(16)  // the kernel uses 16-byte vectors
      .verify(dst)
      .verify(src);  // same shape / dtype / device / alignment as dst

  const uint32_t n = static_cast<uint32_t>(N.unwrap());
  const DLDevice device = device_.unwrap();

  CHECK_HOST(n > 0) << "scale: num_elements must be > 0, got " << n;

  // 128-bit loads (16B): fp16/bf16 -> 8 elems, fp32 -> 4 elems.
  // `device::kMaxVecBytes` can opt into 256-bit loads on SM100+ where beneficial.
  constexpr int kVecN = 16 / sizeof(T);
  const uint32_t n_work_items = div_ceil(n, static_cast<uint32_t>(kVecN));

  constexpr uint32_t kBlockSize = 256;
  const uint32_t grid = div_ceil(n_work_items, kBlockSize);

  // PDL is optional; code must remain correct without `enable_pdl`.
  LaunchKernel(grid, kBlockSize, device).enable_pdl(kUsePDL)(
      scale_kernel<T, kVecN, kUsePDL>,
      static_cast<T*>(dst.data_ptr()),
      static_cast<const T*>(src.data_ptr()),
      factor,
      n);
}

}  // namespace sglang
```

**CUDA key points:**

- Include headers from `sgl_kernel/`, not raw CUDA headers for covered utilities.
- Use `TensorMatcher` for all tensor validation; never manually check shape/dtype/device.
- Use `AlignedVector` for vectorized 128-bit loads/stores and `LaunchKernel` for stream resolution + error checks.
- Use `CHECK_HOST(cond) << ...` for runtime assertions (zero overhead on the passing path).
- Pass runtime scalars like `factor` directly unless compile-time specialization changes generated code.
- Use `fp16_t` / `bf16_t` / `fp32_t`, `device::cast<To, From>` / `DTypeTrait<T>::from(val)`, and `device::math::`.
- Place `PDLWaitPrimary()` right before the first read of upstream data, not at the top of the kernel.

## Python wrapper (`python/sglang/kernels/ops/elementwise/scale.py`)

```python
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_scale_module(dtype: torch.dtype) -> Module:
    """Compile and cache the JIT scale module for a given dtype."""
    # Checks on the compile key live here, not in `scale`: `cache_once` keys on
    # `dtype`, so this runs once per specialization instead of once per call.
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise RuntimeError(
            f"Unsupported dtype {dtype}. Supported: float16, bfloat16, float32"
        )
    args = make_cpp_args(dtype, is_arch_support_pdl())
    return load_jit(
        "scale",
        *args,
        cuda_files=["elementwise/scale.cuh"],
        cuda_wrappers=[("scale", f"scale<{args}>")],
    )


def scale(
    src: torch.Tensor, factor: float, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Scale CUDA tensor `src` by `factor` into `out` (fp16, bf16, fp32)."""
    # Keep the entry point thin: tensor invariants belong in the C++ launcher,
    # and compile-key checks belong in `_jit_scale_module`.
    if out is None:
        out = torch.empty_like(src)

    module = _jit_scale_module(src.dtype)
    module.scale(out, src, factor)
    return out
```

**Python key points:**

- Use `cache_once`, never `functools.lru_cache` (incompatible with `torch.compile`).
- `load_jit`'s leading positional args form the unique build marker. The build cache hashes source files and every transitively included header, so a new process recompiles after edits without deleting the cache (restart a running process to pick up `.cuh` edits).
- Keep compile-time specialization knobs in the build marker; keep runtime values like `factor` as runtime arguments.
- `cuda_wrappers`: `(export_name, kernel_symbol)` where `export_name` is the Python method name.
- `make_cpp_args(dtype, ...)` maps `torch.float16` -> `fp16_t`, `torch.bfloat16` -> `bf16_t`, `torch.float32` -> `fp32_t`.
- `is_arch_support_pdl()` queries whether the current architecture supports PDL.

## Unit test (`test/registered/kernels/ops/elementwise/test_scale.py`)

```python
import functools
import sys

import pytest
import torch

from sglang.kernels.jit.utils.compile.parallel import parallel_compile
from sglang.kernels.ops.elementwise.scale import _jit_scale_module, scale
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

DTYPES = [torch.float16, torch.bfloat16, torch.float32]


@pytest.fixture(scope="module", autouse=True)
def _build_all():
    parallel_compile(functools.partial(_jit_scale_module, dtype) for dtype in DTYPES)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("size", [1, 127, 128, 1024, 4097])  # cover tail remainder
@pytest.mark.parametrize("factor", [0.5, 1.0, 2.0, 3.0])
def test_scale_correctness(dtype, size, factor):
    src = torch.randn(size, dtype=dtype, device="cuda")
    out = scale(src, factor)
    expected = src * factor
    rtol, atol = (1e-5, 1e-6) if dtype == torch.float32 else (1e-2, 1e-2)
    torch.testing.assert_close(out, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", DTYPES)
def test_scale_out_param(dtype):
    src = torch.randn(1024, dtype=dtype, device="cuda")
    out = torch.empty_like(src)
    result = scale(src, 2.0, out=out)
    assert result is out
    torch.testing.assert_close(out, src * 2.0, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
```
