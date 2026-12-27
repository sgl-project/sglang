#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/cta.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/nvfp4_quant.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cstring>

namespace sglang {

struct SandwichRMSNormNvfp4Params {
  const void* __restrict__ x;
  const void* __restrict__ residual;
  const void* __restrict__ post_weight;
  const void* __restrict__ pre_weight;
  const float* __restrict__ global_scale;
  void* __restrict__ fp4_out;
  void* __restrict__ sf_out;
  void* __restrict__ residual_out;
  int64_t x_stride;
  int64_t residual_stride;
  int64_t hidden_size;
  int64_t num_rows;
  float post_eps;
  float pre_eps;
};

namespace device::sandwich_rmsnorm_nvfp4_quant {

inline constexpr int64_t kNvfp4GroupSize = 16;
inline constexpr int64_t kTilesPerTailCTA = 8;

using nvfp4::BF16Block;
using nvfp4::quantize_block_bf16;
namespace ptx = nvfp4::ptx;

SGL_DEVICE void accumulate_sum_sq(const BF16Block& blk, float& acc0, float& acc1) {
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    acc0 = math::fma_f32_bf16(blk.v[q].x, blk.v[q].x, acc0);
    acc1 = math::fma_f32_bf16(blk.v[q].y, blk.v[q].y, acc1);
  }
}

SGL_DEVICE void apply_post_norm_residual(
    BF16Block& blk, const BF16Block& w, const BF16Block& res, float rstd1, float& acc0, float& acc1) {
  const fp32x2_t rstd_x2{rstd1, rstd1};
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const fp32x2_t x = cast<fp32x2_t>(blk.v[q]);
    const fp32x2_t wg = cast<fp32x2_t>(w.v[q]);
    const bf16x2_t p = cast<bf16x2_t>(math::mul_f32x2(math::mul_f32x2(x, rstd_x2), wg));
    const bf16x2_t c = ptx::add_rn_bf16x2(p, res.v[q]);
    blk.v[q] = c;
    acc0 = math::fma_f32_bf16(c.x, c.x, acc0);
    acc1 = math::fma_f32_bf16(c.y, c.y, acc1);
  }
}

SGL_DEVICE float apply_pre_norm_bf16(BF16Block& blk, const BF16Block& w, float rstd2) {
  const fp32x2_t rstd_x2{rstd2, rstd2};
  bf16x2_t max_x2 = cast<bf16x2_t>(fp32x2_t{0.0f, 0.0f});
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const fp32x2_t c = cast<fp32x2_t>(blk.v[q]);
    const fp32x2_t wg = cast<fp32x2_t>(w.v[q]);
    const bf16x2_t f = cast<bf16x2_t>(math::mul_f32x2(math::mul_f32x2(c, rstd_x2), wg));
    blk.v[q] = f;
    max_x2 = ptx::max_bf16x2(max_x2, ptx::abs_bf16x2(f));
  }
  const fp32x2_t m = cast<fp32x2_t>(max_x2);
  return fmaxf(m.x, m.y);
}

}  // namespace device::sandwich_rmsnorm_nvfp4_quant

template <int kNumThreads, int kPacks, bool kUsePDL, bool kAlign32>
__global__ void __launch_bounds__(kNumThreads)
    sandwich_rmsnorm_nvfp4_quant_kernel(const __grid_constant__ SandwichRMSNormNvfp4Params params) {
  using namespace device;
  using namespace device::sandwich_rmsnorm_nvfp4_quant;

  static_assert(kNumThreads % kWarpThreads == 0 && kNumThreads <= 1024);
  static_assert(kNumThreads % 128 == 0);
  static_assert(kPacks >= 0);

  constexpr int kNumWarps = kNumThreads / kWarpThreads;
  constexpr int kTilesPerStep = kNumThreads / 128;

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t num_rows = params.num_rows;
  const int64_t hidden_size = params.hidden_size;
  const int64_t num_blocks = hidden_size / kNvfp4GroupSize;
  const int64_t num_k_tiles = num_blocks >> 2;

  if (row >= num_rows) {
    // Each 128x4 swizzle tile holds 128 aligned uint32 words; word w = (r_in32 << 2) | r_sub
    // covers the 4 contiguous k-blocks of logical row r_rem = (r_sub << 5) | r_in32.
    const int64_t tail_cta = row - num_rows;
    const int64_t tile_base = tail_cta * kTilesPerTailCTA;
    const int64_t last_tile = num_rows >> 7;
    const int64_t valid_rem = num_rows & 127;
    const uint32_t w = threadIdx.x & 127u;
    const uint32_t sub_tile = threadIdx.x >> 7;
    const int64_t r_in32 = static_cast<int64_t>(w >> 2);
    const int64_t r_sub = static_cast<int64_t>(w & 3u);
    const int64_t r_rem = (r_sub << 5) | r_in32;

    PDLWaitPrimary<kUsePDL>();

    if (r_rem >= valid_rem) {
      auto* sf_u32 = assume_global(static_cast<uint32_t*>(params.sf_out));
      for (int64_t t = static_cast<int64_t>(sub_tile); t < kTilesPerTailCTA; t += kTilesPerStep) {
        const int64_t c_tile = tile_base + t;
        if (c_tile < num_k_tiles) {
          sf_u32[((last_tile * num_k_tiles + c_tile) << 7) + w] = 0u;
        }
      }
    }

    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  // Separate shared buffers avoid an extra barrier between Pass 1 and Pass 2 cta::reduce_sum.
  __shared__ float s_reduce1[kNumWarps];
  __shared__ float s_reduce2[kNumWarps];

  const int64_t tid = static_cast<int64_t>(threadIdx.x);
  const float hidden_f = static_cast<float>(hidden_size);

  PDLWaitPrimary<kUsePDL>();

  const auto* x_row = assume_global(static_cast<const bf16_t*>(params.x) + row * params.x_stride);
  const auto* res_row = assume_global(static_cast<const bf16_t*>(params.residual) + row * params.residual_stride);
  const auto* post_w = assume_global(static_cast<const bf16_t*>(params.post_weight));
  const auto* pre_w = assume_global(static_cast<const bf16_t*>(params.pre_weight));
  auto* res_out_row = assume_global(static_cast<bf16_t*>(params.residual_out) + row * hidden_size);
  auto* fp4_row = assume_global(static_cast<uint64_t*>(params.fp4_out) + row * num_blocks);
  auto* sf_out = assume_global(static_cast<uint8_t*>(params.sf_out));
  const float encode_scale = assume_global(params.global_scale)[0];
  const float rcp_gs = ptx::rcp_approx_ftz(encode_scale);
  const float fp4_max_rcp = ptx::rcp_approx_ftz(6.0f);

  if constexpr (kPacks > 0) {
    BF16Block row_v[kPacks];

    float acc1_0 = 0.0f;
    float acc1_1 = 0.0f;
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int64_t blk = tid + static_cast<int64_t>(p) * kNumThreads;
      if (blk < num_blocks) {
        row_v[p].load<kAlign32>(x_row, blk);
        accumulate_sum_sq(row_v[p], acc1_0, acc1_1);
      }
    }
    const float sum_sq1 = cta::reduce_sum<kNumThreads>(acc1_0 + acc1_1, s_reduce1);
    const float rstd1 = math::rsqrt(sum_sq1 / hidden_f + params.post_eps);

    float acc2_0 = 0.0f;
    float acc2_1 = 0.0f;
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int64_t blk = tid + static_cast<int64_t>(p) * kNumThreads;
      if (blk < num_blocks) {
        BF16Block w1_v, res_v;
        w1_v.load<kAlign32>(post_w, blk);
        res_v.load<kAlign32>(res_row, blk);
        apply_post_norm_residual(row_v[p], w1_v, res_v, rstd1, acc2_0, acc2_1);
        row_v[p].store<kAlign32>(res_out_row, blk);
      }
    }
    const float sum_sq2 = cta::reduce_sum<kNumThreads>(acc2_0 + acc2_1, s_reduce2);
    const float rstd2 = math::rsqrt(sum_sq2 / hidden_f + params.pre_eps);

#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int64_t blk = tid + static_cast<int64_t>(p) * kNumThreads;
      if (blk < num_blocks) {
        BF16Block w2_v;
        w2_v.load<kAlign32>(pre_w, blk);
        const float block_max = apply_pre_norm_bf16(row_v[p], w2_v, rstd2);
        uint8_t sf_byte = 0;
        const uint64_t packed = quantize_block_bf16(row_v[p], block_max, encode_scale, rcp_gs, fp4_max_rcp, sf_byte);
        fp4_row[blk] = packed;
        sf_out[nvfp4::scale_offset(row, blk, num_blocks)] = sf_byte;
      }
    }
  } else {
    float acc1_0 = 0.0f;
    float acc1_1 = 0.0f;
    for (int64_t blk = tid; blk < num_blocks; blk += kNumThreads) {
      BF16Block row_v;
      row_v.load<kAlign32>(x_row, blk);
      accumulate_sum_sq(row_v, acc1_0, acc1_1);
    }
    const float sum_sq1 = cta::reduce_sum<kNumThreads>(acc1_0 + acc1_1, s_reduce1);
    const float rstd1 = math::rsqrt(sum_sq1 / hidden_f + params.post_eps);

    float acc2_0 = 0.0f;
    float acc2_1 = 0.0f;
    for (int64_t blk = tid; blk < num_blocks; blk += kNumThreads) {
      BF16Block row_v, w1_v, res_v;
      row_v.load<kAlign32>(x_row, blk);
      w1_v.load<kAlign32>(post_w, blk);
      res_v.load<kAlign32>(res_row, blk);
      apply_post_norm_residual(row_v, w1_v, res_v, rstd1, acc2_0, acc2_1);
      row_v.store<kAlign32>(res_out_row, blk);
    }
    const float sum_sq2 = cta::reduce_sum<kNumThreads>(acc2_0 + acc2_1, s_reduce2);
    const float rstd2 = math::rsqrt(sum_sq2 / hidden_f + params.pre_eps);

    for (int64_t blk = tid; blk < num_blocks; blk += kNumThreads) {
      BF16Block row_v, w2_v;
      row_v.load<kAlign32>(res_out_row, blk);
      w2_v.load<kAlign32>(pre_w, blk);
      const float block_max = apply_pre_norm_bf16(row_v, w2_v, rstd2);
      uint8_t sf_byte = 0;
      const uint64_t packed = quantize_block_bf16(row_v, block_max, encode_scale, rcp_gs, fp4_max_rcp, sf_byte);
      fp4_row[blk] = packed;
      sf_out[nvfp4::scale_offset(row, blk, num_blocks)] = sf_byte;
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <int kNumThreads, int kPacks, bool kUsePDL>
struct SandwichRMSNormNvfp4Kernel {
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView post_weight,
      const tvm::ffi::TensorView pre_weight,
      const tvm::ffi::TensorView global_scale,
      const tvm::ffi::TensorView fp4_out,
      const tvm::ffi::TensorView sf_out,
      const tvm::ffi::TensorView residual_out,
      double post_eps,
      double pre_eps) {
    using namespace host;

    auto M = SymbolicSize{"num_tokens"};
    auto H = SymbolicSize{"hidden_size"};
    auto H2 = SymbolicSize{"hidden_size_div_2"};
    auto H16 = SymbolicSize{"hidden_size_div_16"};
    auto M_pad = SymbolicSize{"padded_num_tokens"};
    auto device_sym = SymbolicDevice{};
    device_sym.set_options<kDLCUDA>();

    TensorMatcher({M, H})  //
        .with_strides({-1, 1})
        .with_dtype<bf16_t>()
        .with_device(device_sym)
        .ensure_alignment(16)
        .verify(x);
    TensorMatcher({M, H})  //
        .with_strides({-1, 1})
        .with_dtype<bf16_t>()
        .with_device(device_sym)
        .ensure_alignment(16)
        .verify(residual);

    const int64_t num_rows = M.unwrap();
    const int64_t hidden_size = H.unwrap();
    CHECK_HOST(hidden_size > 0 && hidden_size % 64 == 0)
        << "sandwich_rmsnorm_nvfp4_quant: hidden_size must be positive and divisible by 64, got " << hidden_size;

    const int64_t num_blocks = hidden_size / device::sandwich_rmsnorm_nvfp4_quant::kNvfp4GroupSize;
    if constexpr (kPacks > 0) {
      CHECK_HOST(num_blocks <= static_cast<int64_t>(kPacks) * kNumThreads)
          << "sandwich_rmsnorm_nvfp4_quant: hidden_size=" << hidden_size << " exceeds instantiation capacity "
          << (static_cast<int64_t>(kPacks) * kNumThreads * 16);
    }

    const int64_t expected_padded_m = div_ceil(num_rows, int64_t{128}) * 128;
    H2.set_value(hidden_size / 2);
    H16.set_value(num_blocks);
    M_pad.set_value(expected_padded_m);

    TensorMatcher({H})  //
        .with_dtype<bf16_t>()
        .with_device(device_sym)
        .ensure_alignment(16)
        .verify(post_weight)
        .verify(pre_weight);
    TensorMatcher({M, H})  //
        .with_dtype<bf16_t>()
        .with_device(device_sym)
        .ensure_alignment(16)
        .verify(residual_out);
    TensorMatcher({M, H2})  //
        .with_dtype<uint8_t>()
        .with_device(device_sym)
        .ensure_alignment(16)
        .verify(fp4_out);
    TensorMatcher({M_pad, H16})  //
        .with_dtype<uint8_t>()
        .with_device(device_sym)
        .ensure_alignment(4)
        .verify(sf_out);

    const DLDevice dev = device_sym.unwrap();
    CHECK_HOST(global_scale.numel() == 1 && is_type<fp32_t>(global_scale.dtype()))
        << "sandwich_rmsnorm_nvfp4_quant: global_scale must hold a single fp32 element";
    CHECK_HOST(global_scale.device().device_type == dev.device_type && global_scale.device().device_id == dev.device_id)
        << "sandwich_rmsnorm_nvfp4_quant: global_scale must be on the same device as x";

    if (num_rows == 0) {
      return;
    }

    const int64_t x_stride = x.stride(0);
    const int64_t residual_stride = residual.stride(0);
    const auto params = SandwichRMSNormNvfp4Params{
        .x = x.data_ptr(),
        .residual = residual.data_ptr(),
        .post_weight = post_weight.data_ptr(),
        .pre_weight = pre_weight.data_ptr(),
        .global_scale = static_cast<const float*>(global_scale.data_ptr()),
        .fp4_out = fp4_out.data_ptr(),
        .sf_out = sf_out.data_ptr(),
        .residual_out = residual_out.data_ptr(),
        .x_stride = x_stride,
        .residual_stride = residual_stride,
        .hidden_size = hidden_size,
        .num_rows = num_rows,
        .post_eps = static_cast<float>(post_eps),
        .pre_eps = static_cast<float>(pre_eps),
    };

    const int64_t num_k_tiles = num_blocks / 4;
    const int64_t tail_ctas =
        (num_rows & 127) != 0 ? div_ceil(num_k_tiles, device::sandwich_rmsnorm_nvfp4_quant::kTilesPerTailCTA) : 0;
    const uint32_t grid = static_cast<uint32_t>(num_rows + tail_ctas);

    const auto is_aligned_32 = [](const void* ptr) { return (reinterpret_cast<std::uintptr_t>(ptr) & 31u) == 0u; };
    const bool align32 = is_aligned_32(params.x) && is_aligned_32(params.residual) &&
                         is_aligned_32(params.post_weight) && is_aligned_32(params.pre_weight) &&
                         is_aligned_32(params.residual_out) && (x_stride % 16 == 0) && (residual_stride % 16 == 0);

    const auto launch = [&]<bool kAlign32>() {
      LaunchKernel(grid, kNumThreads, dev)  //
          .enable_pdl(kUsePDL)(sandwich_rmsnorm_nvfp4_quant_kernel<kNumThreads, kPacks, kUsePDL, kAlign32>, params);
    };

#if SGL_ARCH_BLACKWELL_OR_GREATER
    if (align32) {
      launch.template operator()<true>();
      return;
    }
#endif
    launch.template operator()<false>();
  }
};

}  // namespace sglang
