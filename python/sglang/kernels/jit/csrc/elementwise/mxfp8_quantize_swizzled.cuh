#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/quantization/fp8.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace device::mxfp8_quantize_swizzled {

struct Params {
  const bf16_t* __restrict__ input;
  fp8_e4m3_t* __restrict__ out;
  uint32_t* __restrict__ scales_u32;
  uint32_t num_tokens;
  uint32_t k;
  uint32_t col_blocks;
};

SGL_DEVICE uint32_t compute_ue8m0_sf(float amax) {
  const float normalized = amax * (1.0f / 448.0f);
  const uint32_t bits = __float_as_uint(normalized);
  const uint32_t exponent = (bits >> 23) & 0xFFu;
  const uint32_t mantissa = bits & 0x7FFFFFu;
  if (exponent == 0xFFu && mantissa != 0u) return 255u;
  const bool bump = (mantissa != 0u) && !((exponent == 0u) && (mantissa <= 0x400000u));
  return (normalized <= 0.0f) ? 0u : min(exponent + static_cast<uint32_t>(bump), 254u);
}

template <bool kUsePDL, uint32_t kBlockThreads>
__global__ void __launch_bounds__(kBlockThreads) mxfp8_quantize_swizzled_v8_kernel(const __grid_constant__ Params p) {
  const uint32_t row = blockIdx.x;
  const uint32_t hvec = blockIdx.y * kBlockThreads + threadIdx.x;
  const uint32_t total_hvecs = p.k >> 3;
  const bool active = hvec < total_hvecs;
  PDLWaitPrimary<kUsePDL>();
  using InVec = AlignedVector<bf16x2_t, 4>;
  using OutVec = AlignedVector<fp8x2_e4m3_t, 4>;
  InVec x;
  if (active) {
    x.load(p.input + static_cast<uint64_t>(row) * p.k, hvec);
  } else {
    x.fill(bf16x2_t{});
  }
  bf16x2_t amax2 = math::abs(x[0]);
#pragma unroll
  for (uint32_t j = 1; j < 4; ++j) {
    amax2 = math::max(amax2, math::abs(x[j]));
  }
  const auto amax2_f = cast<fp32x2_t>(warp::reduce_max<4>(amax2));
  const uint32_t sf = compute_ue8m0_sf(math::max(amax2_f.x, amax2_f.y));
  const float quant_scale = (sf == 0u || sf >= 255u) ? 0.0f : __uint_as_float((254u - sf) << 23);
  if (active) {
    OutVec q;
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const auto vf = cast<fp32x2_t>(x[j]);
      q[j] = fp8x2_e4m3_t{fp32x2_t{vf.x * quant_scale, vf.y * quant_scale}};
    }
    q.store(p.out + static_cast<uint64_t>(row) * p.k, hvec);
  }
  const uint32_t base_lane = (threadIdx.x & 31u) & ~15u;
  const uint32_t sf0 = __shfl_sync(0xffffffffu, sf, base_lane);
  const uint32_t sf1 = __shfl_sync(0xffffffffu, sf, base_lane + 4u);
  const uint32_t sf2 = __shfl_sync(0xffffffffu, sf, base_lane + 8u);
  const uint32_t sf3 = __shfl_sync(0xffffffffu, sf, base_lane + 12u);
  if (active && (hvec & 15u) == 0u) {
    const uint64_t cb = hvec >> 4;
    const uint64_t r = row;
    const uint64_t tile = (r >> 7) * p.col_blocks + cb;
    const uint64_t word_off = (tile << 7) + ((r & 31ull) << 2) + ((r & 127ull) >> 5);
    p.scales_u32[word_off] = sf0 | (sf1 << 8) | (sf2 << 16) | (sf3 << 24);
  }
  const uint64_t cta_id = static_cast<uint64_t>(blockIdx.x) * gridDim.y + blockIdx.y;
  device::fp8::zero_padded_mxfp8_scales(
      reinterpret_cast<uint8_t*>(p.scales_u32),
      p.num_tokens,
      p.col_blocks,
      cta_id * kBlockThreads + threadIdx.x,
      static_cast<uint64_t>(gridDim.x) * gridDim.y * kBlockThreads);
  PDLTriggerSecondary<kUsePDL>();
}

#if SGL_ARCH_BLACKWELL_OR_GREATER
// Blackwell 256-bit coalesced path: each thread loads 16 contiguous bf16 elements (32 B LDG.256)
// and stores 16 contiguous fp8 elements (16 B STG.128), with 2 adjacent threads sharing one
// 32-element MXFP8 group (1 warp shuffle) and 8 adjacent threads packing 4 UE8M0 scales into
// one coalesced 32-bit store. Eliminates v32's stride-64B uncoalesced loads and idle threads
// for medium/prefill batches (512 <= m, m * k <= 16M).
template <bool kUsePDL, uint32_t kBlockThreads>
__global__ void __launch_bounds__(kBlockThreads) mxfp8_quantize_swizzled_v16_kernel(const __grid_constant__ Params p) {
  const uint32_t row = blockIdx.x;
  const uint32_t v = blockIdx.y * kBlockThreads + threadIdx.x;
  const uint32_t total_v = p.k >> 4;
  const bool active = v < total_v;
  PDLWaitPrimary<kUsePDL>();
  using InVec = AlignedVector<bf16x2_t, 8>;
  using OutVec = AlignedVector<fp8x2_e4m3_t, 8>;
  const bf16_t* row_in = assume_global(p.input) + static_cast<uint64_t>(row) * p.k;
  InVec x;
  if (active) {
    x.load(row_in, v);
  } else {
    x.fill(bf16x2_t{});
  }
  const bf16x2_t a0 = math::max(math::abs(x[0]), math::abs(x[1]));
  const bf16x2_t a1 = math::max(math::abs(x[2]), math::abs(x[3]));
  const bf16x2_t a2 = math::max(math::abs(x[4]), math::abs(x[5]));
  const bf16x2_t a3 = math::max(math::abs(x[6]), math::abs(x[7]));
  const bf16x2_t amax2 = math::max(math::max(a0, a1), math::max(a2, a3));
  const auto amax2_f = cast<fp32x2_t>(warp::reduce_max<2>(amax2));
  const uint32_t sf = compute_ue8m0_sf(math::max(amax2_f.x, amax2_f.y));
  const float quant_scale = (sf == 0u || sf >= 255u) ? 0.0f : __uint_as_float((254u - sf) << 23);
  if (active) {
    OutVec q;
#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
      const auto vf = cast<fp32x2_t>(x[j]);
      q[j] = fp8x2_e4m3_t{fp32x2_t{vf.x * quant_scale, vf.y * quant_scale}};
    }
    q.store(assume_global(p.out) + static_cast<uint64_t>(row) * p.k, v);
  }
  const uint32_t base_lane = (threadIdx.x & 31u) & ~7u;
  const uint32_t sf0 = __shfl_sync(0xffffffffu, sf, base_lane);
  const uint32_t sf1 = __shfl_sync(0xffffffffu, sf, base_lane + 2u);
  const uint32_t sf2 = __shfl_sync(0xffffffffu, sf, base_lane + 4u);
  const uint32_t sf3 = __shfl_sync(0xffffffffu, sf, base_lane + 6u);
  if (active && (v & 7u) == 0u) {
    const uint64_t cb = v >> 3;
    const uint64_t r = row;
    const uint64_t tile = (r >> 7) * p.col_blocks + cb;
    const uint64_t word_off = (tile << 7) + ((r & 31ull) << 2) + ((r & 127ull) >> 5);
    p.scales_u32[word_off] = sf0 | (sf1 << 8) | (sf2 << 16) | (sf3 << 24);
  }
  const uint64_t cta_id = static_cast<uint64_t>(blockIdx.x) * gridDim.y + blockIdx.y;
  device::fp8::zero_padded_mxfp8_scales(
      reinterpret_cast<uint8_t*>(p.scales_u32),
      p.num_tokens,
      p.col_blocks,
      cta_id * kBlockThreads + threadIdx.x,
      static_cast<uint64_t>(gridDim.x) * gridDim.y * kBlockThreads);
  PDLTriggerSecondary<kUsePDL>();
}
#endif

template <bool kUsePDL, uint32_t kBlockThreads>
__global__ void __launch_bounds__(kBlockThreads) mxfp8_quantize_swizzled_v32_kernel(const __grid_constant__ Params p) {
  const uint32_t row = blockIdx.x;
  const uint32_t g = blockIdx.y * kBlockThreads + threadIdx.x;
  const uint32_t total_groups = p.k >> 5;
  const bool active = g < total_groups;
  PDLWaitPrimary<kUsePDL>();
  uint32_t sf = 0u;
  if (active) {
    using InVec = AlignedVector<bf16x2_t, 4>;
    using OutVec = AlignedVector<fp8x2_e4m3_t, 8>;
    const bf16_t* row_in = p.input + static_cast<uint64_t>(row) * p.k;
    fp8_e4m3_t* row_out = p.out + static_cast<uint64_t>(row) * p.k;
    InVec x[4];
    bf16x2_t amax2 = {};
#pragma unroll
    for (uint32_t b = 0; b < 4; ++b) {
      x[b].load(row_in, g * 4u + b);
      bf16x2_t cur = math::abs(x[b][0]);
#pragma unroll
      for (uint32_t j = 1; j < 4; ++j) {
        cur = math::max(cur, math::abs(x[b][j]));
      }
      amax2 = (b == 0) ? cur : math::max(amax2, cur);
    }
    const auto amax2_f = cast<fp32x2_t>(amax2);
    sf = compute_ue8m0_sf(math::max(amax2_f.x, amax2_f.y));
    const float quant_scale = (sf == 0u || sf >= 255u) ? 0.0f : __uint_as_float((254u - sf) << 23);
#pragma unroll
    for (uint32_t ob = 0; ob < 2; ++ob) {
      OutVec q;
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const auto vf0 = cast<fp32x2_t>(x[ob * 2 + 0][j]);
        const auto vf1 = cast<fp32x2_t>(x[ob * 2 + 1][j]);
        q[j] = fp8x2_e4m3_t{fp32x2_t{vf0.x * quant_scale, vf0.y * quant_scale}};
        q[j + 4] = fp8x2_e4m3_t{fp32x2_t{vf1.x * quant_scale, vf1.y * quant_scale}};
      }
      q.store(row_out, g * 2u + ob);
    }
  }
  const uint32_t base_lane = (threadIdx.x & 31u) & ~3u;
  const uint32_t sf0 = __shfl_sync(0xffffffffu, sf, base_lane);
  const uint32_t sf1 = __shfl_sync(0xffffffffu, sf, base_lane + 1u);
  const uint32_t sf2 = __shfl_sync(0xffffffffu, sf, base_lane + 2u);
  const uint32_t sf3 = __shfl_sync(0xffffffffu, sf, base_lane + 3u);
  if (active && (g & 3u) == 0u) {
    const uint64_t cb = g >> 2;
    const uint64_t r = row;
    const uint64_t tile = (r >> 7) * p.col_blocks + cb;
    const uint64_t word_off = (tile << 7) + ((r & 31ull) << 2) + ((r & 127ull) >> 5);
    p.scales_u32[word_off] = sf0 | (sf1 << 8) | (sf2 << 16) | (sf3 << 24);
  }
  const uint64_t cta_id = static_cast<uint64_t>(blockIdx.x) * gridDim.y + blockIdx.y;
  device::fp8::zero_padded_mxfp8_scales(
      reinterpret_cast<uint8_t*>(p.scales_u32),
      p.num_tokens,
      p.col_blocks,
      cta_id * kBlockThreads + threadIdx.x,
      static_cast<uint64_t>(gridDim.x) * gridDim.y * kBlockThreads);
  PDLTriggerSecondary<kUsePDL>();
}

}  // namespace device::mxfp8_quantize_swizzled

template <bool kUsePDL>
void mxfp8_quantize_swizzled(
    const tvm::ffi::TensorView input, const tvm::ffi::TensorView out, const tvm::ffi::TensorView scales) {
  using namespace host;
  namespace dev = device::mxfp8_quantize_swizzled;

  auto M = SymbolicSize{"num_tokens"};
  auto K = SymbolicSize{"k"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();

  TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(input);
  TensorMatcher({M, K}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(out);
  TensorMatcher({-1}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(scales);

  const int64_t m64 = M.unwrap();
  const int64_t k64 = K.unwrap();
  constexpr int64_t kMaxGridX = 2147483647ll;
  constexpr int64_t kMaxGridY = 65535ll;
  constexpr uint32_t kThreads = 256u;
  constexpr int64_t kV32MinRows = 512ll;
  CHECK_HOST(m64 >= 0 && m64 <= kMaxGridX) << "num_tokens out of supported range [0, " << kMaxGridX << "]";
  CHECK_HOST(k64 > 0 && k64 % 128 == 0) << "k must be positive and divisible by 128";
  const int64_t elems_per_cta = (m64 >= kV32MinRows ? 32ll : 8ll) * static_cast<int64_t>(kThreads);
  const int64_t max_k = kMaxGridY * elems_per_cta;
  CHECK_HOST(k64 <= max_k) << "k=" << k64 << " exceeds max supported k=" << max_k << " (CUDA grid_y limit)";
  const uint64_t padded_rows = ((static_cast<uint64_t>(m64) + 127ull) / 128ull) * 128ull;
  const uint64_t required_scale_bytes = padded_rows * (static_cast<uint64_t>(k64) / 32ull);
  CHECK_HOST(scales.size(0) >= 0 && static_cast<uint64_t>(scales.size(0)) >= required_scale_bytes);
  if (m64 == 0) return;

  const uint32_t m = static_cast<uint32_t>(m64);
  const uint32_t k = static_cast<uint32_t>(k64);
  const uint32_t col_blocks = k / 128u;
  const dev::Params params{
      .input = static_cast<const bf16_t*>(input.data_ptr()),
      .out = static_cast<fp8_e4m3_t*>(out.data_ptr()),
      .scales_u32 = static_cast<uint32_t*>(scales.data_ptr()),
      .num_tokens = m,
      .k = k,
      .col_blocks = col_blocks,
  };
  const DLDevice d = device.unwrap();
#if SGL_ARCH_BLACKWELL_OR_GREATER
  constexpr uint64_t kV16MaxElems = 16ull * 1024ull * 1024ull;
  const bool aligned32 = (reinterpret_cast<uintptr_t>(input.data_ptr()) & 31u) == 0u;
  const int64_t v16_elems_per_cta = 16ll * static_cast<int64_t>(kThreads);
  if (m >= static_cast<uint32_t>(kV32MinRows) && aligned32 &&
      static_cast<uint64_t>(m64) * static_cast<uint64_t>(k64) <= kV16MaxElems &&
      k64 <= kMaxGridY * v16_elems_per_cta) {
    const uint32_t grid_y = static_cast<uint32_t>(div_ceil(k64, v16_elems_per_cta));
    LaunchKernel(dim3{m, grid_y}, kThreads, d)
        .enable_pdl(kUsePDL)(dev::mxfp8_quantize_swizzled_v16_kernel<kUsePDL, kThreads>, params);
    return;
  }
#endif
  const uint32_t grid_y = static_cast<uint32_t>(div_ceil(k64, elems_per_cta));
  if (m >= static_cast<uint32_t>(kV32MinRows)) {
    LaunchKernel(dim3{m, grid_y}, kThreads, d)
        .enable_pdl(kUsePDL)(dev::mxfp8_quantize_swizzled_v32_kernel<kUsePDL, kThreads>, params);
  } else {
    LaunchKernel(dim3{m, grid_y}, kThreads, d)
        .enable_pdl(kUsePDL)(dev::mxfp8_quantize_swizzled_v8_kernel<kUsePDL, kThreads>, params);
  }
}

}  // namespace sglang
