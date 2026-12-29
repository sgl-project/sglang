#pragma once

// Vectorized per-row scale for the Inkling log-scaling tau paths:
// out[row, :] = bf16(fp32(x[row, :]) * tau[row]) -- the apply_log_scaling_tau
// contract (fp32 multiply, one bf16 round), replacing the scalar triton
// kernel (per-ELEMENT int64 div/mod + tau load; ~1.7 us at 512 B in-graph,
// ~2.5x off the copy floor at 16k rows) with 16 B vector loads/stores and one
// row divide per vector. x may be row-strided (a slice of the packed qkvr
// projection); out is contiguous.

#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>   // For CHECK_HOST, div_ceil

#include <sgl_kernel/runtime.cuh>  // For get_blocks_per_sm / get_sm_count
#include <sgl_kernel/type.cuh>     // For bf16_t/fp32_t aliases
#include <sgl_kernel/utils.cuh>    // For LaunchKernel, PDL helpers
#include <sgl_kernel/vec.cuh>      // For AlignedVector (16B loads)

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

namespace sglang {

constexpr uint32_t kRsVec = 8;  // bf16x8 = 16 B
constexpr uint32_t kRsBlock = 256;
constexpr int64_t kRsAlignBytes = sizeof(device::AlignedVector<bf16_t, kRsVec>);

// kHasTau=false is the pure row-compaction flavor (tau may be nullptr): same
// vectorized strided-rows -> contiguous copy, no multiply. It replaces the
// TensorIterator copy hidden inside einsum's reshape of the strided r operand
// (measured ~2.3 us slower per call at decode sizes).
template <bool kUsePDL, bool kHasTau>
__global__ __launch_bounds__(kRsBlock, 1) void row_scale_kernel(
    const bf16_t* __restrict__ x,    // [rows, inner], row-strided
    const fp32_t* __restrict__ tau,  // [rows]; unread when !kHasTau
    bf16_t* __restrict__ out,        // [rows, inner] contiguous
    const int64_t x_stride_row,      // elems
    const uint32_t inner,
    const uint32_t rows) {
  using namespace device;
  PDLWaitPrimary<kUsePDL>();
  const uint32_t vrow = inner / kRsVec;
  const uint32_t total = rows * vrow;
  for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
    const uint32_t row = idx / vrow;
    const uint32_t v = idx % vrow;
    AlignedVector<bf16_t, kRsVec> a;
    a.load(x + static_cast<int64_t>(row) * x_stride_row, v);
    if constexpr (kHasTau) {
      const float tv = tau[row];
#pragma unroll
      for (int k = 0; k < static_cast<int>(kRsVec); ++k) {
        a[k] = static_cast<bf16_t>(static_cast<float>(a[k]) * tv);
      }
    }
    a.store(out, idx);
  }
  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL, bool kHasTau>
void row_scale_launch(tvm::ffi::TensorView x, const tvm::ffi::TensorView* tau, tvm::ffi::TensorView out) {
  using namespace host;

  auto R = SymbolicSize{"rows"};
  auto N = SymbolicSize{"inner"};
  auto dev = SymbolicDevice{};
  dev.set_options<kDLGPU>();

  TensorMatcher({R, N})  //
      .with_dtype<bf16_t>()
      .with_device(dev)
      .with_strides({-1, 1})
      .ensure_alignment(kRsAlignBytes)
      .verify(x);
  TensorMatcher({R, N})  //
      .with_dtype<bf16_t>()
      .with_device(dev)
      .ensure_alignment(kRsAlignBytes)
      .verify(out);
  if constexpr (kHasTau) {
    TensorMatcher({R})  //
        .with_dtype<fp32_t>()
        .with_device(dev)
        .verify(*tau);
  }

  const auto rows = static_cast<uint32_t>(R.unwrap());
  const auto inner = static_cast<uint32_t>(N.unwrap());
  CHECK_HOST(inner % kRsVec == 0) << inner;

  const auto kernel = row_scale_kernel<kUsePDL, kHasTau>;
  const auto sm = runtime::get_sm_count(dev.unwrap().device_id);
  const auto bps = std::max(1u, runtime::get_blocks_per_sm(kernel, kRsBlock));
  const auto want = div_ceil(rows * (inner / kRsVec), kRsBlock);
  const auto grid = std::min(sm * bps, std::max(1u, want));
  LaunchKernel(grid, kRsBlock, dev.unwrap())
      .enable_pdl(kUsePDL)(
          kernel,
          static_cast<const bf16_t*>(x.data_ptr()),
          kHasTau ? static_cast<const fp32_t*>(tau->data_ptr()) : nullptr,
          static_cast<bf16_t*>(out.data_ptr()),
          x.stride(0),
          inner,
          rows);
}

template <bool kUsePDL>
void row_scale(tvm::ffi::TensorView x, tvm::ffi::TensorView tau, tvm::ffi::TensorView out) {
  row_scale_launch<kUsePDL, true>(x, &tau, out);
}

// Pure compaction: out = contiguous copy of the row-strided x (no tau).
template <bool kUsePDL>
void row_compact(tvm::ffi::TensorView x, tvm::ffi::TensorView out) {
  row_scale_launch<kUsePDL, false>(x, nullptr, out);
}

}  // namespace sglang
