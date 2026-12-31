#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/quantization/mxfp8.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace device::mxfp8_quant_dual {

using device::mxfp8::ue8m0_scale_from_amax;

// Each CTA owns one 128x128 tile (128 rows x 4 MXFP8 groups), coalescing the
// 512-byte 128x4 swizzled scale tile in SMEM while emitting linear scales.
template <bool kUsePDL>
__global__ void __launch_bounds__(256) mxfp8_quant_dual_kernel(
    const bf16_t* __restrict__ x,
    fp8_e4m3_t* __restrict__ q_out,
    uint32_t* __restrict__ scales_linear_u32,
    uint4* __restrict__ scales_swizzled_u128,
    const uint64_t num_rows,
    const uint64_t hidden,
    const uint64_t n_col_blocks) {
  using InVec = AlignedVector<bf16_t, 8>;
  using OutVec = AlignedVector<fp8x2_e4m3_t, 4>;

  __shared__ alignas(16) uint32_t s_sf[128];

  const uint64_t cb = blockIdx.x;
  const uint64_t row_tile = blockIdx.y;
  const uint64_t row_base = row_tile * 128ull;
  const uint64_t col_vec_base = cb * 16ull;
  const uint64_t hidden_vecs = hidden / 8ull;

  const uint32_t lane_in_warp = threadIdx.x & 31u;
  const uint32_t base_lane = lane_in_warp & ~15u;
  const uint32_t lane16 = threadIdx.x & 15u;
  const uint32_t row_in_iter = threadIdx.x >> 4;

  PDLWaitPrimary<kUsePDL>();

#pragma unroll
  for (uint32_t iter = 0; iter < 8; ++iter) {
    const uint32_t r_in_tile = iter * 16u + row_in_iter;
    const uint64_t row = row_base + r_in_tile;
    const bool valid = row < num_rows;

    float vals[8];
    // Start at NaN so fmaxf ignores a NaN alongside finite values but keeps an
    // all-NaN group NaN, which maps to scale byte 255.
    float local_max = __int_as_float(0x7FC00000);
    if (valid) {
      const uint64_t vec_offset = row * hidden_vecs + col_vec_base + lane16;
      InVec in;
      in.load(x, vec_offset);
#pragma unroll
      for (uint32_t i = 0; i < 8; ++i) {
        vals[i] = static_cast<float>(in[i]);
        local_max = fmaxf(local_max, fabsf(vals[i]));
      }
    }
    const float amax = warp::reduce_max<4>(local_max);
    float inv_scale = 0.0f;
    const uint32_t sf = valid ? static_cast<uint32_t>(ue8m0_scale_from_amax(amax, inv_scale)) : 0u;

    if (valid) {
      OutVec out;
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        out[i] = fp8x2_e4m3_t{fp32x2_t{vals[2 * i] * inv_scale, vals[2 * i + 1] * inv_scale}};
      }
      out.store(q_out, row * hidden_vecs + col_vec_base + lane16);
    }

    const uint32_t sf0 = __shfl_sync(0xffffffffu, sf, base_lane + 0u);
    const uint32_t sf1 = __shfl_sync(0xffffffffu, sf, base_lane + 4u);
    const uint32_t sf2 = __shfl_sync(0xffffffffu, sf, base_lane + 8u);
    const uint32_t sf3 = __shfl_sync(0xffffffffu, sf, base_lane + 12u);
    if (lane16 == 0u) {
      const uint32_t packed = valid ? (sf0 | (sf1 << 8) | (sf2 << 16) | (sf3 << 24)) : 0u;
      s_sf[((r_in_tile & 31u) << 2) + (r_in_tile >> 5)] = packed;
      if (valid) {
        scales_linear_u32[row * n_col_blocks + cb] = packed;
      }
    }
  }

  __syncthreads();
  if (threadIdx.x < 32u) {
    const uint64_t tile = row_tile * n_col_blocks + cb;
    scales_swizzled_u128[tile * 32ull + threadIdx.x] = reinterpret_cast<const uint4*>(s_sf)[threadIdx.x];
  }

  PDLTriggerSecondary<kUsePDL>();
}

}  // namespace device::mxfp8_quant_dual

template <bool kUsePDL>
void mxfp8_quant_dual(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView q_out,
    tvm::ffi::TensorView scales_linear_out,
    tvm::ffi::TensorView scales_swizzled_out) {
  using namespace host;
  using namespace device::mxfp8_quant_dual;

  auto M = SymbolicSize{"num_rows"};
  auto K = SymbolicSize{"hidden"};
  auto LinCols = SymbolicSize{"lin_cols"};
  auto SwizBytes = SymbolicSize{"swiz_bytes"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();

  TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x);
  TensorMatcher({M, K}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(8).verify(q_out);
  TensorMatcher({M, LinCols}).with_dtype<uint8_t>().with_device(device).ensure_alignment(4).verify(scales_linear_out);
  TensorMatcher({SwizBytes}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(scales_swizzled_out);

  const uint64_t num_rows = static_cast<uint64_t>(M.unwrap());
  const uint64_t hidden = static_cast<uint64_t>(K.unwrap());
  CHECK_HOST(hidden % 128 == 0) << "hidden must be a multiple of 128, got " << hidden;
  CHECK_HOST(static_cast<uint64_t>(LinCols.unwrap()) == hidden / 32ull) << "scales_linear cols mismatch";
  const uint64_t num_row_tiles = (num_rows + 127ull) / 128ull;
  const uint64_t padded_rows = num_row_tiles * 128ull;
  const uint64_t n_col_blocks = hidden / 128ull;
  CHECK_HOST(static_cast<uint64_t>(SwizBytes.unwrap()) == padded_rows * n_col_blocks * 4ull)
      << "scales_swizzled size mismatch";
  if (num_rows == 0) return;

  LaunchKernel(dim3{static_cast<uint32_t>(n_col_blocks), static_cast<uint32_t>(num_row_tiles)}, 256u, device.unwrap())
      .enable_pdl(kUsePDL)(
          mxfp8_quant_dual_kernel<kUsePDL>,
          static_cast<const bf16_t*>(x.data_ptr()),
          static_cast<fp8_e4m3_t*>(q_out.data_ptr()),
          static_cast<uint32_t*>(scales_linear_out.data_ptr()),
          static_cast<uint4*>(scales_swizzled_out.data_ptr()),
          num_rows,
          hidden,
          n_col_blocks);
}

}  // namespace sglang
