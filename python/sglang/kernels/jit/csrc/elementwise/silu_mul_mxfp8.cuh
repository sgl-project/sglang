#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/activation.cuh>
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

namespace device::silu_mul_mxfp8 {

using device::mxfp8::swizzle_128x4_offset;
using device::mxfp8::ue8m0_scale_from_amax;

#if SGL_ARCH_BLACKWELL_OR_GREATER
struct V16Params {
  const bf16_t* __restrict__ x;
  fp8_e4m3_t* __restrict__ q;
  uint32_t* __restrict__ scales_u32;
  uint32_t rows;
  uint32_t hidden;
  uint64_t row_stride;
  uint32_t col_blocks;
  device::math::fast_mod_div_u32_t vecs_per_row;
  uint64_t total_vecs;
};

// Blackwell 256-bit persistent path: each thread loads 16 contiguous bf16 gate & up elements
// (two 32 B LDG.256), reuses gate registers in place for the bf16-rounded product, reduces
// amax across 2 adjacent threads per 32-element MXFP8 group, stores 16 contiguous fp8 outputs
// (16 B STG.128), and packs 4 UE8M0 scale bytes across 8 lanes into one coalesced uint32 store.
template <bool kUsePDL, uint32_t kBlockThreads>
__global__ void __launch_bounds__(kBlockThreads) silu_mul_mxfp8_v16_kernel(const __grid_constant__ V16Params p) {
  using InVec = AlignedVector<bf16x2_t, 8>;
  using OutVec = AlignedVector<fp8x2_e4m3_t, 8>;

  PDLWaitPrimary<kUsePDL>();
  const uint32_t base_lane = (threadIdx.x & 31u) & ~7u;
  const bf16_t* x_ptr = assume_global(p.x);
  fp8_e4m3_t* q_ptr = assume_global(p.q);
  const uint32_t vpr = p.hidden >> 4;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
  const uint64_t total_aligned = ((p.total_vecs + kBlockThreads - 1ull) / kBlockThreads) * kBlockThreads;

  for (uint64_t vid = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; vid < total_aligned;
       vid += stride) {
    const bool active = vid < p.total_vecs;
    uint32_t row = 0u;
    uint32_t v_in_row = 0u;
    InVec gate;
    bf16x2_t amax2{};
    if (active) {
      const uint32_t vid32 = static_cast<uint32_t>(vid);
      row = vid32 / p.vecs_per_row;
      v_in_row = vid32 - row * vpr;
      const bf16_t* row_ptr = x_ptr + static_cast<uint64_t>(row) * p.row_stride;
      InVec up;
      gate.load(row_ptr, v_in_row);
      up.load(row_ptr + p.hidden, v_in_row);
#pragma unroll
      for (uint32_t j = 0; j < 8; ++j) {
        const auto gf = cast<fp32x2_t>(gate[j]);
        const auto uf = cast<fp32x2_t>(up[j]);
        // Match the unfused eager chain and the Triton producer (#63530): round
        // silu(g) to bf16 before multiplying by the up projection.
        const bf16_t act0 = cast<bf16_t>(activation::silu<true>(gf.x));
        const bf16_t act1 = cast<bf16_t>(activation::silu<true>(gf.y));
        const bf16_t p0 = cast<bf16_t>(cast<fp32_t>(act0) * uf.x);
        const bf16_t p1 = cast<bf16_t>(cast<fp32_t>(act1) * uf.y);
        gate[j] = __halves2bfloat162(p0, p1);
        const bf16x2_t ap = math::abs(gate[j]);
        amax2 = (j == 0) ? ap : math::max(amax2, ap);
      }
    }
    const auto amax2_f = cast<fp32x2_t>(warp::reduce_max<2>(amax2));
    float inv_scale = 0.0f;
    const uint32_t sf = static_cast<uint32_t>(ue8m0_scale_from_amax(math::max(amax2_f.x, amax2_f.y), inv_scale));
    if (active) {
      OutVec out;
#pragma unroll
      for (uint32_t j = 0; j < 8; ++j) {
        const auto vf = cast<fp32x2_t>(gate[j]);
        out[j] = fp8x2_e4m3_t{fp32x2_t{vf.x * inv_scale, vf.y * inv_scale}};
      }
      out.store(q_ptr, vid);
    }
    const uint32_t sf0 = __shfl_sync(0xffffffffu, sf, base_lane);
    const uint32_t sf1 = __shfl_sync(0xffffffffu, sf, base_lane + 2u);
    const uint32_t sf2 = __shfl_sync(0xffffffffu, sf, base_lane + 4u);
    const uint32_t sf3 = __shfl_sync(0xffffffffu, sf, base_lane + 6u);
    if (active && (threadIdx.x & 7u) == 0u) {
      const uint64_t cb = v_in_row >> 3;
      const uint64_t r = row;
      const uint64_t tile = (r >> 7) * p.col_blocks + cb;
      const uint64_t word_off = (tile << 7) + ((r & 31ull) << 2) + ((r & 127ull) >> 5);
      p.scales_u32[word_off] = sf0 | (sf1 << 8) | (sf2 << 16) | (sf3 << 24);
    }
  }
  device::fp8::zero_padded_mxfp8_scales(
      reinterpret_cast<uint8_t*>(p.scales_u32),
      p.rows,
      p.col_blocks,
      static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x,
      stride);
  PDLTriggerSecondary<kUsePDL>();
}
#endif

}  // namespace device::silu_mul_mxfp8

template <bool kUsePDL>
__global__ void silu_mul_mxfp8_kernel(
    const bf16_t* __restrict__ x,
    fp8_e4m3_t* __restrict__ q,
    uint8_t* __restrict__ scales,
    uint64_t rows,
    uint64_t hidden,
    uint64_t row_stride,
    uint64_t n_groups,
    uint64_t n_col_blocks,
    uint64_t main_blocks) {
  using namespace device;
  using namespace device::silu_mul_mxfp8;

  constexpr uint32_t kVecElems = 8;
  using InVec = AlignedVector<bf16_t, kVecElems>;
  using OutVec = AlignedVector<fp8x2_e4m3_t, kVecElems / 2>;

  const uint64_t vecs_per_row = hidden / kVecElems;
  const uint64_t padded_groups = n_col_blocks * 4;
  const uint64_t padded_rows = ((rows + 127ull) / 128ull) * 128ull;

  if (static_cast<uint64_t>(blockIdx.x) < main_blocks) {
    const uint64_t vec_id = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total_vecs = rows * vecs_per_row;
    const bool valid = vec_id < total_vecs;

    PDLWaitPrimary<kUsePDL>();

    float vals[kVecElems];
    float local_max = 0.0f;
    uint64_t row = 0;
    uint64_t vec_in_row = 0;
    if (valid) {
      row = vec_id / vecs_per_row;
      vec_in_row = vec_id - row * vecs_per_row;
      const bf16_t* row_ptr = assume_global(x) + row * row_stride;
      InVec gate, up;
      gate.load(row_ptr, vec_in_row);
      up.load(row_ptr + hidden, vec_in_row);
#pragma unroll
      for (uint32_t i = 0; i < kVecElems; ++i) {
        const float g = cast<fp32_t>(gate[i]);
        const float u = cast<fp32_t>(up[i]);
        // Match the unfused eager chain and the Triton producer: round the
        // activation to bf16 before multiplying by the up projection.
        const bf16_t act_bf16 = cast<bf16_t>(activation::silu<true>(g));
        const bf16_t prod_bf16 = cast<bf16_t>(cast<fp32_t>(act_bf16) * u);
        const float v = cast<fp32_t>(prod_bf16);
        vals[i] = v;
        local_max = fmaxf(local_max, fabsf(v));
      }
    }

    const float amax = warp::reduce_max<4>(local_max);
    float inv_scale = 0.0f;
    const uint8_t sf = ue8m0_scale_from_amax(amax, inv_scale);

    if (valid) {
      OutVec out;
#pragma unroll
      for (uint32_t i = 0; i < kVecElems / 2; ++i) {
        out[i] = fp8x2_e4m3_t{fp32x2_t{vals[2 * i] * inv_scale, vals[2 * i + 1] * inv_scale}};
      }
      out.store(q, vec_id);
      if ((vec_in_row & 3ull) == 0ull) {
        const uint64_t group = vec_in_row >> 2;
        scales[swizzle_128x4_offset(row, group, n_col_blocks)] = sf;
        if (group + 1 == n_groups) {
          for (uint64_t pg = n_groups; pg < padded_groups; ++pg) {
            scales[swizzle_128x4_offset(row, pg, n_col_blocks)] = 0u;
          }
        }
      }
    }

    PDLTriggerSecondary<kUsePDL>();
  } else {
    const uint64_t tail_id = (static_cast<uint64_t>(blockIdx.x) - main_blocks) * blockDim.x + threadIdx.x;
    const uint64_t tail_rows = padded_rows - rows;
    if (tail_id < tail_rows * padded_groups) {
      const uint64_t r = rows + (tail_id / padded_groups);
      const uint64_t g = tail_id % padded_groups;
      scales[swizzle_128x4_offset(r, g, n_col_blocks)] = 0u;
    }
    PDLTriggerSecondary<kUsePDL>();
  }
}

template <bool kUsePDL>
void silu_mul_mxfp8(tvm::ffi::TensorView x, tvm::ffi::TensorView q, tvm::ffi::TensorView scales) {
  using namespace host;

  auto M = SymbolicSize{"num_rows"};
  auto TwoK = SymbolicSize{"two_hidden"};
  auto K = SymbolicSize{"hidden"};
  auto S = SymbolicSize{"scale_bytes"};
  auto stride_x = SymbolicSize{"stride_x"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();

  TensorMatcher({M, TwoK}).with_dtype<bf16_t>().with_device(device).with_strides({stride_x, 1}).verify(x);
  TensorMatcher({M, K}).with_dtype<fp8_e4m3_t>().with_device(device).verify(q);
  TensorMatcher({S}).with_dtype<uint8_t>().with_device(device).verify(scales);

  const uint64_t rows = static_cast<uint64_t>(M.unwrap());
  const uint64_t hidden = static_cast<uint64_t>(K.unwrap());
  const uint64_t row_stride = static_cast<uint64_t>(x.stride(0));
  CHECK_HOST(static_cast<uint64_t>(TwoK.unwrap()) == hidden * 2);
  CHECK_HOST(hidden % 32 == 0) << "silu_mul_mxfp8: hidden " << hidden << " must be divisible by 32";
  CHECK_HOST(row_stride % 8 == 0) << "silu_mul_mxfp8: row stride must be 16-byte aligned";
  if (rows == 0) return;

  const uint64_t n_groups = hidden / 32;
  const uint64_t n_col_blocks = div_ceil(n_groups, static_cast<uint64_t>(4));
  const uint64_t padded_rows = div_ceil(rows, static_cast<uint64_t>(128)) * 128;
  const uint64_t expected_scales = padded_rows * n_col_blocks * 4;
  CHECK_HOST(static_cast<uint64_t>(S.unwrap()) == expected_scales);

#if SGL_ARCH_BLACKWELL_OR_GREATER
  {
    constexpr uint32_t kV16BlockSize = 128u;
    constexpr uint32_t kV16MaxBlocks = 2368u;
    constexpr uint64_t kV16MinRows = 64ull;
    const uint64_t total_vecs_v16 = rows * (hidden >> 4);
    const bool aligned_v16 = ((reinterpret_cast<uintptr_t>(x.data_ptr()) & 31u) == 0u) &&
                             ((reinterpret_cast<uintptr_t>(q.data_ptr()) & 15u) == 0u) &&
                             ((reinterpret_cast<uintptr_t>(scales.data_ptr()) & 3u) == 0u);
    if (rows >= kV16MinRows && (hidden & 127ull) == 0ull && (row_stride & 15ull) == 0ull && aligned_v16 &&
        rows <= 0xFFFFFFFFull && hidden <= 0xFFFFFFFFull && total_vecs_v16 <= 0xFFFFFFFFull) {
      const uint32_t vpr = static_cast<uint32_t>(hidden >> 4);
      uint64_t grid_v16 = div_ceil(total_vecs_v16, static_cast<uint64_t>(kV16BlockSize));
      if (grid_v16 > kV16MaxBlocks) grid_v16 = kV16MaxBlocks;
      const device::silu_mul_mxfp8::V16Params params{
          .x = static_cast<const bf16_t*>(x.data_ptr()),
          .q = static_cast<fp8_e4m3_t*>(q.data_ptr()),
          .scales_u32 = static_cast<uint32_t*>(scales.data_ptr()),
          .rows = static_cast<uint32_t>(rows),
          .hidden = static_cast<uint32_t>(hidden),
          .row_stride = row_stride,
          .col_blocks = static_cast<uint32_t>(n_col_blocks),
          .vecs_per_row = device::math::fast_mod_div_u32_t(vpr),
          .total_vecs = total_vecs_v16,
      };
      LaunchKernel(static_cast<uint32_t>(grid_v16), kV16BlockSize, device.unwrap())
          .enable_pdl(kUsePDL)(device::silu_mul_mxfp8::silu_mul_mxfp8_v16_kernel<kUsePDL, kV16BlockSize>, params);
      return;
    }
  }
#endif

  constexpr uint32_t kBlockSize = 256;
  const uint64_t total_vecs = rows * (hidden / 8);
  const uint64_t main_blocks = div_ceil(total_vecs, static_cast<uint64_t>(kBlockSize));
  const uint64_t tail_elems = (padded_rows - rows) * (n_col_blocks * 4);
  const uint64_t tail_blocks = div_ceil(tail_elems, static_cast<uint64_t>(kBlockSize));
  const uint64_t grid = main_blocks + tail_blocks;
  CHECK_HOST(grid <= 0x7FFFFFFFull);

  LaunchKernel(static_cast<uint32_t>(grid), kBlockSize, device.unwrap())
      .enable_pdl(kUsePDL)(
          silu_mul_mxfp8_kernel<kUsePDL>,
          static_cast<const bf16_t*>(x.data_ptr()),
          static_cast<fp8_e4m3_t*>(q.data_ptr()),
          static_cast<uint8_t*>(scales.data_ptr()),
          rows,
          hidden,
          row_stride,
          n_groups,
          n_col_blocks,
          main_blocks);
}

}  // namespace sglang
