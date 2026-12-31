#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/quantization/fp8.cuh>
#include <sgl_kernel/quantization/mxfp8.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace device::mxfp8_quant_dual {

using device::mxfp8::ue8m0_scale_from_amax;

struct RowParams {
  const bf16_t* __restrict__ x;
  fp8_e4m3_t* __restrict__ q_out;
  uint32_t* __restrict__ scales_linear_u32;
  uint32_t* __restrict__ scales_swizzled_u32;
  uint32_t num_rows;
  uint32_t hidden;
  uint32_t n_col_blocks;
};

#if SGL_ARCH_BLACKWELL_OR_GREATER
// Blackwell 256-bit row-coalesced path: each thread loads 16 contiguous bf16 elements (32 B LDG.256)
// and stores 16 contiguous fp8 elements (16 B STG.128), with 2 adjacent threads per 32-element MXFP8
// group and 8 adjacent threads packing 4 UE8M0 scales into coalesced uint32 stores for both linear
// and 128x4 swizzled scale outputs. Eliminates the vertical 128x128 tile's SM under-utilization and
// cross-row stride overhead (~1.5x-2.2x faster on B200).
template <bool kUsePDL, uint32_t kBlockThreads>
__global__ void __launch_bounds__(kBlockThreads) mxfp8_quant_dual_v16_kernel(const __grid_constant__ RowParams p) {
  using InVec = AlignedVector<bf16x2_t, 8>;
  using OutVec = AlignedVector<fp8x2_e4m3_t, 8>;

  const uint32_t row = blockIdx.x;
  const uint32_t v = blockIdx.y * kBlockThreads + threadIdx.x;
  const uint32_t total_v = p.hidden >> 4;
  const bool active = v < total_v;
  PDLWaitPrimary<kUsePDL>();

  const bf16_t* row_in = assume_global(p.x) + static_cast<uint64_t>(row) * p.hidden;
  InVec in;
  if (active) {
    in.load(row_in, v);
  } else {
    in.fill(bf16x2_t{});
  }
  const bf16x2_t a0 = math::max(math::abs(in[0]), math::abs(in[1]));
  const bf16x2_t a1 = math::max(math::abs(in[2]), math::abs(in[3]));
  const bf16x2_t a2 = math::max(math::abs(in[4]), math::abs(in[5]));
  const bf16x2_t a3 = math::max(math::abs(in[6]), math::abs(in[7]));
  const bf16x2_t amax2 = math::max(math::max(a0, a1), math::max(a2, a3));
  const auto amax2_f = cast<fp32x2_t>(warp::reduce_max<2>(amax2));
  float inv_scale = 0.0f;
  const uint32_t sf = static_cast<uint32_t>(ue8m0_scale_from_amax(math::max(amax2_f.x, amax2_f.y), inv_scale));
  if (active) {
    OutVec out;
#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
      const auto vf = cast<fp32x2_t>(in[j]);
      out[j] = fp8x2_e4m3_t{fp32x2_t{vf.x * inv_scale, vf.y * inv_scale}};
    }
    out.store(assume_global(p.q_out) + static_cast<uint64_t>(row) * p.hidden, v);
  }
  const uint32_t base_lane = (threadIdx.x & 31u) & ~7u;
  const uint32_t sf0 = __shfl_sync(0xffffffffu, sf, base_lane);
  const uint32_t sf1 = __shfl_sync(0xffffffffu, sf, base_lane + 2u);
  const uint32_t sf2 = __shfl_sync(0xffffffffu, sf, base_lane + 4u);
  const uint32_t sf3 = __shfl_sync(0xffffffffu, sf, base_lane + 6u);
  if (active && (v & 7u) == 0u) {
    const uint64_t cb = v >> 3;
    const uint64_t r = row;
    const uint32_t packed = sf0 | (sf1 << 8) | (sf2 << 16) | (sf3 << 24);
    p.scales_linear_u32[r * p.n_col_blocks + cb] = packed;
    const uint64_t tile = (r >> 7) * p.n_col_blocks + cb;
    const uint64_t word_off = (tile << 7) + ((r & 31ull) << 2) + ((r & 127ull) >> 5);
    p.scales_swizzled_u32[word_off] = packed;
  }
  const uint64_t cta_id = static_cast<uint64_t>(blockIdx.x) * gridDim.y + blockIdx.y;
  device::fp8::zero_padded_mxfp8_scales(
      reinterpret_cast<uint8_t*>(p.scales_swizzled_u32),
      p.num_rows,
      p.n_col_blocks,
      cta_id * kBlockThreads + threadIdx.x,
      static_cast<uint64_t>(gridDim.x) * gridDim.y * kBlockThreads);
  PDLTriggerSecondary<kUsePDL>();
}
#endif

// 128-bit row-coalesced path for small M (< 16) or 16B-aligned / CUDA < 12.9 inputs.
template <bool kUsePDL, uint32_t kBlockThreads>
__global__ void __launch_bounds__(kBlockThreads) mxfp8_quant_dual_v8_kernel(const __grid_constant__ RowParams p) {
  using InVec = AlignedVector<bf16x2_t, 4>;
  using OutVec = AlignedVector<fp8x2_e4m3_t, 4>;

  const uint32_t row = blockIdx.x;
  const uint32_t hvec = blockIdx.y * kBlockThreads + threadIdx.x;
  const uint32_t total_hvecs = p.hidden >> 3;
  const bool active = hvec < total_hvecs;
  PDLWaitPrimary<kUsePDL>();

  InVec in;
  if (active) {
    in.load(assume_global(p.x) + static_cast<uint64_t>(row) * p.hidden, hvec);
  } else {
    in.fill(bf16x2_t{});
  }
  bf16x2_t amax2 = math::max(math::abs(in[0]), math::abs(in[1]));
  amax2 = math::max(amax2, math::max(math::abs(in[2]), math::abs(in[3])));
  const auto amax2_f = cast<fp32x2_t>(warp::reduce_max<4>(amax2));
  float inv_scale = 0.0f;
  const uint32_t sf = static_cast<uint32_t>(ue8m0_scale_from_amax(math::max(amax2_f.x, amax2_f.y), inv_scale));
  if (active) {
    OutVec out;
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const auto vf = cast<fp32x2_t>(in[j]);
      out[j] = fp8x2_e4m3_t{fp32x2_t{vf.x * inv_scale, vf.y * inv_scale}};
    }
    out.store(assume_global(p.q_out) + static_cast<uint64_t>(row) * p.hidden, hvec);
  }
  const uint32_t base_lane = (threadIdx.x & 31u) & ~15u;
  const uint32_t sf0 = __shfl_sync(0xffffffffu, sf, base_lane);
  const uint32_t sf1 = __shfl_sync(0xffffffffu, sf, base_lane + 4u);
  const uint32_t sf2 = __shfl_sync(0xffffffffu, sf, base_lane + 8u);
  const uint32_t sf3 = __shfl_sync(0xffffffffu, sf, base_lane + 12u);
  if (active && (hvec & 15u) == 0u) {
    const uint64_t cb = hvec >> 4;
    const uint64_t r = row;
    const uint32_t packed = sf0 | (sf1 << 8) | (sf2 << 16) | (sf3 << 24);
    p.scales_linear_u32[r * p.n_col_blocks + cb] = packed;
    const uint64_t tile = (r >> 7) * p.n_col_blocks + cb;
    const uint64_t word_off = (tile << 7) + ((r & 31ull) << 2) + ((r & 127ull) >> 5);
    p.scales_swizzled_u32[word_off] = packed;
  }
  const uint64_t cta_id = static_cast<uint64_t>(blockIdx.x) * gridDim.y + blockIdx.y;
  device::fp8::zero_padded_mxfp8_scales(
      reinterpret_cast<uint8_t*>(p.scales_swizzled_u32),
      p.num_rows,
      p.n_col_blocks,
      cta_id * kBlockThreads + threadIdx.x,
      static_cast<uint64_t>(gridDim.x) * gridDim.y * kBlockThreads);
  PDLTriggerSecondary<kUsePDL>();
}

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

  constexpr uint64_t kMaxGridX = 0x7FFFFFFFull;
  constexpr uint64_t kMaxGridY = 65535ull;
  constexpr uint32_t kRowThreads = 256u;
  if (num_rows <= kMaxGridX && hidden <= 0xFFFFFFFFull) {
    const RowParams row_params{
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .q_out = static_cast<fp8_e4m3_t*>(q_out.data_ptr()),
        .scales_linear_u32 = static_cast<uint32_t*>(scales_linear_out.data_ptr()),
        .scales_swizzled_u32 = static_cast<uint32_t*>(scales_swizzled_out.data_ptr()),
        .num_rows = static_cast<uint32_t>(num_rows),
        .hidden = static_cast<uint32_t>(hidden),
        .n_col_blocks = static_cast<uint32_t>(n_col_blocks),
    };
#if SGL_ARCH_BLACKWELL_OR_GREATER
    const bool aligned_v16 = ((reinterpret_cast<uintptr_t>(x.data_ptr()) & 31u) == 0u) &&
                             ((reinterpret_cast<uintptr_t>(q_out.data_ptr()) & 15u) == 0u);
    const uint64_t grid_y_v16 = div_ceil(hidden >> 4, static_cast<uint64_t>(kRowThreads));
    if (num_rows >= 16ull && aligned_v16 && grid_y_v16 <= kMaxGridY) {
      LaunchKernel(
          dim3{static_cast<uint32_t>(num_rows), static_cast<uint32_t>(grid_y_v16)}, kRowThreads, device.unwrap())
          .enable_pdl(kUsePDL)(mxfp8_quant_dual_v16_kernel<kUsePDL, kRowThreads>, row_params);
      return;
    }
#endif
    const uint64_t grid_y_v8 = div_ceil(hidden >> 3, static_cast<uint64_t>(kRowThreads));
    if (num_rows < 512ull && grid_y_v8 <= kMaxGridY) {
      LaunchKernel(
          dim3{static_cast<uint32_t>(num_rows), static_cast<uint32_t>(grid_y_v8)}, kRowThreads, device.unwrap())
          .enable_pdl(kUsePDL)(mxfp8_quant_dual_v8_kernel<kUsePDL, kRowThreads>, row_params);
      return;
    }
  }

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
