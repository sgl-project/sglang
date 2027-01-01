/**
 * \brief Fused (Residual Add +) GemmaRMSNorm + static NVFP4 quantization
 *        and fused Gated RMSNorm (GDN) + static NVFP4 quantization with direct
 *        128x4 swizzled E4M3 scale-factor layout for Blackwell (SM100+) FP4 GEMM.
 *
 * Output tensors match FlashInfer's `fp4_quantize(x, global_scale, sf_vec_size=16,
 * is_sf_swizzled_layout=True)`:
 *   - fp4_out: [M, K/2] uint8 (packed E2M1 pairs, low nibble first)
 *   - sf_out:  [round_up(M, 128), K/16] uint8 (E4M3 bits in 128x4 CUTLASS swizzle,
 *              with padding rows [M, round_up(M, 128)) zeroed in the same launch).
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/cta.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cstdint>

namespace sglang {

struct RmsNormNvfp4QuantParams {
  const void* __restrict__ x;
  void* __restrict__ residual;
  const void* __restrict__ weight;
  void* __restrict__ normed_out;
  void* __restrict__ fp4_out;
  void* __restrict__ sf_out;
  const float* __restrict__ global_scale;
  float eps;
  int num_rows;
  int sf_rows;
};

struct GatedRmsNormNvfp4QuantParams {
  const void* __restrict__ x;
  const void* __restrict__ z;
  const void* __restrict__ weight;
  void* __restrict__ fp4_out;
  void* __restrict__ sf_out;
  const float* __restrict__ global_scale;
  int64_t z_row_stride;
  float eps;
  int num_rows;
  int sf_rows;
};

namespace device::rmsnorm_nvfp4_quant {

inline constexpr int kBlock = 16;

SGL_DEVICE float mul_f32(float a, float b) {
  float r;
  asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

SGL_DEVICE uint32_t cvt_f32_to_e4m3(float a) {
  uint32_t r;
  asm("{\n"
      "  .reg .b16 pair;\n"
      "  cvt.rn.satfinite.e4m3x2.f32 pair, 0f00000000, %1;\n"
      "  cvt.u32.u16 %0, pair;\n"
      "}"
      : "=r"(r)
      : "f"(a));
  return r;
}

SGL_DEVICE float output_scale_static(uint32_t fp8, float block_max, float global_scale) {
  if (block_max == 0.0f) return 0.0f;
  fp8_e4m3_t sf;
  sf.__x = static_cast<uint8_t>(fp8);
  return activation::ptx::rcp_approx_ftz(
      mul_f32(static_cast<float>(sf), activation::ptx::rcp_approx_ftz(global_scale)));
}

SGL_DEVICE uint32_t cvt_e2m1x8(const float* v) {
  uint32_t r;
  asm("{\n"
      "  .reg .b8 b0, b1, b2, b3;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "  mov.b32 %0, {b0, b1, b2, b3};\n"
      "}"
      : "=r"(r)
      : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
  return r;
}

// 128x4 CUTLASS / FlashInfer swizzled block-scale byte offset for (row, col),
// where col in [0, num_cols) and num_cols = K / 16 is a multiple of 4.
SGL_DEVICE int64_t swizzled_sf_offset(int64_t row, int64_t col, int64_t num_col_tiles) {
  const int64_t row_tile = row >> 7;
  const int64_t col_tile = col >> 2;
  const int64_t row_in_tile = row & 127;
  const int64_t row_mod32 = row_in_tile & 31;
  const int64_t row_div32 = row_in_tile >> 5;
  const int64_t col_mod4 = col & 3;
  return ((row_tile * num_col_tiles + col_tile) << 9) + (row_mod32 << 4) + (row_div32 << 2) + col_mod4;
}

SGL_DEVICE void quantize_block16_and_store(
    const bf16x2_t (&normed)[kBlock / 2],
    float encode_scale,
    float fp4_max_rcp,
    uint64_t* __restrict__ fp4_row,
    uint8_t* __restrict__ sf_base,
    int64_t row,
    int64_t blk,
    int64_t num_col_tiles) {
  float f[kBlock];
  float block_max = 0.0f;
#pragma unroll
  for (int q = 0; q < kBlock / 2; ++q) {
    const auto r = cast<fp32x2_t>(normed[q]);
    f[2 * q] = r.x;
    f[2 * q + 1] = r.y;
    block_max = fmaxf(block_max, fmaxf(fabsf(r.x), fabsf(r.y)));
  }
  const float scale_f = mul_f32(encode_scale, mul_f32(block_max, fp4_max_rcp));
  const uint32_t fp8 = cvt_f32_to_e4m3(scale_f) & 0xFFu;
  const float out_scale = output_scale_static(fp8, block_max, encode_scale);
#pragma unroll
  for (int i = 0; i < kBlock; ++i) {
    f[i] = mul_f32(f[i], out_scale);
  }
  const uint64_t packed = (static_cast<uint64_t>(cvt_e2m1x8(f + 8)) << 32) | static_cast<uint64_t>(cvt_e2m1x8(f));
  fp4_row[blk] = packed;
  sf_base[swizzled_sf_offset(row, blk, num_col_tiles)] = static_cast<uint8_t>(fp8);
}

}  // namespace device::rmsnorm_nvfp4_quant

template <int64_t kHidden, int kNumThreads, bool kUsePDL, bool kHasResidual, bool kNormedOut>
__global__ void __launch_bounds__(kNumThreads)
    gemma_rmsnorm_nvfp4_quant_kernel(const __grid_constant__ RmsNormNvfp4QuantParams params) {
  using namespace device;
  using namespace device::rmsnorm_nvfp4_quant;

  constexpr int kBlocks = static_cast<int>(kHidden / kBlock);
  constexpr int kColTiles = kBlocks / 4;
  constexpr int kPacks = (kBlocks + kNumThreads - 1) / kNumThreads;
  constexpr int kNumWarps = kNumThreads / kWarpThreads;
  static_assert(kHidden % 64 == 0, "hidden_size must be a multiple of 64");

  using BF16Vec = AlignedVector<bf16x2_t, 4>;  // 8 bf16 = 16B

  const int64_t row = blockIdx.x;
  auto* __restrict__ sf_base = static_cast<uint8_t*>(params.sf_out);

  PDLWaitPrimary<kUsePDL>();

  // Zero padded scale-factor rows [num_rows, sf_rows) in the same launch.
  if (row >= params.num_rows) {
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int blk = static_cast<int>(threadIdx.x) + p * kNumThreads;
      if (blk < kBlocks) {
        sf_base[swizzled_sf_offset(row, blk, kColTiles)] = 0;
      }
    }
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  const auto* __restrict__ x = static_cast<const bf16_t*>(params.x) + row * kHidden;
  auto* __restrict__ residual = kHasResidual ? (static_cast<bf16_t*>(params.residual) + row * kHidden) : nullptr;
  const auto* __restrict__ weight = static_cast<const bf16_t*>(params.weight);

  __shared__ float smem[kNumWarps == 1 ? 1 : kNumWarps];
  fp32x2_t vals[kPacks][kBlock / 2];

  float sum_sq = 0.0f;
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int blk = static_cast<int>(threadIdx.x) + p * kNumThreads;
    if (blk < kBlocks) {
      BF16Vec x_lo, x_hi;
      x_lo.load(x, blk * 2);
      x_hi.load(x, blk * 2 + 1);
      if constexpr (kHasResidual) {
        BF16Vec r_lo, r_hi;
        r_lo.load(residual, blk * 2);
        r_hi.load(residual, blk * 2 + 1);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const auto xf0 = cast<fp32x2_t>(x_lo[q]);
          const auto rf0 = cast<fp32x2_t>(r_lo[q]);
          const fp32x2_t s0 = {xf0.x + rf0.x, xf0.y + rf0.y};
          r_lo[q] = cast<bf16x2_t>(s0);
          vals[p][q] = s0;

          const auto xf1 = cast<fp32x2_t>(x_hi[q]);
          const auto rf1 = cast<fp32x2_t>(r_hi[q]);
          const fp32x2_t s1 = {xf1.x + rf1.x, xf1.y + rf1.y};
          r_hi[q] = cast<bf16x2_t>(s1);
          vals[p][q + 4] = s1;
        }
        r_lo.store(residual, blk * 2);
        r_hi.store(residual, blk * 2 + 1);
      } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          vals[p][q] = cast<fp32x2_t>(x_lo[q]);
          vals[p][q + 4] = cast<fp32x2_t>(x_hi[q]);
        }
      }
#pragma unroll
      for (int q = 0; q < kBlock / 2; ++q) {
        sum_sq = fmaf(vals[p][q].x, vals[p][q].x, sum_sq);
        sum_sq = fmaf(vals[p][q].y, vals[p][q].y, sum_sq);
      }
    }
  }

  sum_sq = cta::reduce_sum<kNumThreads>(sum_sq, smem);
  const float rstd = math::rsqrt(sum_sq / static_cast<float>(kHidden) + params.eps);
  const float encode_scale = params.global_scale[0];
  const float fp4_max_rcp = activation::ptx::rcp_approx_ftz(6.0f);
  auto* __restrict__ fp4_row = static_cast<uint64_t*>(params.fp4_out) + row * kBlocks;

#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int blk = static_cast<int>(threadIdx.x) + p * kNumThreads;
    if (blk < kBlocks) {
      BF16Vec w_lo, w_hi;
      w_lo.load(weight, blk * 2);
      w_hi.load(weight, blk * 2 + 1);
      bf16x2_t normed[kBlock / 2];
#pragma unroll
      for (int q = 0; q < kBlock / 2; ++q) {
        fp32x2_t v = vals[p][q];
        const auto wf = cast<fp32x2_t>(q < 4 ? w_lo[q] : w_hi[q - 4]);
        v.x = (v.x * rstd) * (1.0f + wf.x);
        v.y = (v.y * rstd) * (1.0f + wf.y);
        normed[q] = cast<bf16x2_t>(v);
      }
      if constexpr (kNormedOut) {
        auto* __restrict__ out = static_cast<bf16_t*>(params.normed_out) + row * kHidden;
        BF16Vec o_lo, o_hi;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          o_lo[q] = normed[q];
          o_hi[q] = normed[q + 4];
        }
        o_lo.store(out, blk * 2);
        o_hi.store(out, blk * 2 + 1);
      }
      quantize_block16_and_store(normed, encode_scale, fp4_max_rcp, fp4_row, sf_base, row, blk, kColTiles);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Per-head gated RMSNorm (norm_before_gate=True, activation="silu") + NVFP4
// swizzled quantization. One CTA per token row; each head of kHeadDim=128 uses
// 8 threads and reduces via 3 warp shuffles (zero shared memory, zero barriers).
template <int64_t kNumHeads, int64_t kHeadDim, int kNumThreads, bool kUsePDL>
__global__ void __launch_bounds__(kNumThreads)
    gated_rmsnorm_nvfp4_quant_kernel(const __grid_constant__ GatedRmsNormNvfp4QuantParams params) {
  using namespace device;
  using namespace device::rmsnorm_nvfp4_quant;

  constexpr int kHidden = static_cast<int>(kNumHeads * kHeadDim);
  constexpr int kBlocks = kHidden / kBlock;
  constexpr int kColTiles = kBlocks / 4;
  constexpr int kHeadBlocks = static_cast<int>(kHeadDim / kBlock);  // 8 for D=128
  constexpr int kHeadsPerCta = kNumThreads / kHeadBlocks;
  static_assert(kHeadDim == 128 && kHeadBlocks == 8, "gated_rmsnorm_nvfp4_quant expects head_dim=128");
  static_assert(kHidden % 64 == 0);
  static_assert(kNumThreads % kHeadBlocks == 0);

  using BF16Vec = AlignedVector<bf16x2_t, 4>;

  const int64_t row = blockIdx.x;
  auto* __restrict__ sf_base = static_cast<uint8_t*>(params.sf_out);

  PDLWaitPrimary<kUsePDL>();

  if (row >= params.num_rows) {
    for (int blk = static_cast<int>(threadIdx.x); blk < kBlocks; blk += kNumThreads) {
      sf_base[swizzled_sf_offset(row, blk, kColTiles)] = 0;
    }
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  const int lane_in_head = static_cast<int>(threadIdx.x) & (kHeadBlocks - 1);
  const int head_in_cta = static_cast<int>(threadIdx.x) / kHeadBlocks;

  const auto* __restrict__ x_row = static_cast<const bf16_t*>(params.x) + row * kHidden;
  const auto* __restrict__ z_row = static_cast<const bf16_t*>(params.z) + row * params.z_row_stride;
  const auto* __restrict__ weight = static_cast<const bf16_t*>(params.weight);
  auto* __restrict__ fp4_row = static_cast<uint64_t*>(params.fp4_out) + row * kBlocks;

  const float encode_scale = params.global_scale[0];
  const float fp4_max_rcp = activation::ptx::rcp_approx_ftz(6.0f);
  constexpr bool kFullWarpHeads = (kNumHeads % (32 / kHeadBlocks)) == 0;
  const unsigned head_mask =
      kFullWarpHeads ? 0xffffffffu : (0xffu << ((static_cast<unsigned>(threadIdx.x) & 31u) & ~7u));

  // Load weight slice [lane_in_head * 16 .. +16) once; shared across all heads.
  BF16Vec w_lo, w_hi;
  w_lo.load(weight, lane_in_head * 2);
  w_hi.load(weight, lane_in_head * 2 + 1);
  fp32x2_t wf[kBlock / 2];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    wf[q] = cast<fp32x2_t>(w_lo[q]);
    wf[q + 4] = cast<fp32x2_t>(w_hi[q]);
  }

#pragma unroll
  for (int h = head_in_cta; h < kNumHeads; h += kHeadsPerCta) {
    const int blk = h * kHeadBlocks + lane_in_head;
    BF16Vec x_lo, x_hi, z_lo, z_hi;
    x_lo.load(x_row, blk * 2);
    x_hi.load(x_row, blk * 2 + 1);
    z_lo.load(z_row, blk * 2);
    z_hi.load(z_row, blk * 2 + 1);

    fp32x2_t xv[kBlock / 2];
    float sum_sq = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      xv[q] = cast<fp32x2_t>(x_lo[q]);
      xv[q + 4] = cast<fp32x2_t>(x_hi[q]);
    }
#pragma unroll
    for (int q = 0; q < kBlock / 2; ++q) {
      sum_sq = fmaf(xv[q].x, xv[q].x, sum_sq);
      sum_sq = fmaf(xv[q].y, xv[q].y, sum_sq);
    }
    // 8-lane sub-warp butterfly reduction (kHeadBlocks == 8); mask only this head's lanes
    // so partially populated tail warps (e.g. 6 local heads at TP8) stay well-defined.
    sum_sq += __shfl_xor_sync(head_mask, sum_sq, 4);
    sum_sq += __shfl_xor_sync(head_mask, sum_sq, 2);
    sum_sq += __shfl_xor_sync(head_mask, sum_sq, 1);
    const float rstd = math::rsqrt(sum_sq / static_cast<float>(kHeadDim) + params.eps);

    bf16x2_t normed[kBlock / 2];
#pragma unroll
    for (int q = 0; q < kBlock / 2; ++q) {
      const auto zv = cast<fp32x2_t>(q < 4 ? z_lo[q] : z_hi[q - 4]);
      const float g0 = zv.x / (1.0f + __expf(-zv.x));
      const float g1 = zv.y / (1.0f + __expf(-zv.y));
      fp32x2_t out;
      out.x = (xv[q].x * rstd) * wf[q].x * g0;
      out.y = (xv[q].y * rstd) * wf[q].y * g1;
      normed[q] = cast<bf16x2_t>(out);
    }
    quantize_block16_and_store(normed, encode_scale, fp4_max_rcp, fp4_row, sf_base, row, blk, kColTiles);
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <int64_t kHidden, int kNumThreads, bool kUsePDL, bool kHasResidual, bool kNormedOut>
struct GemmaRmsNormNvfp4Quant {
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::Optional<tvm::ffi::TensorView> residual,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView global_scale,
      const tvm::ffi::Optional<tvm::ffi::TensorView> normed_out,
      const tvm::ffi::TensorView fp4_out,
      const tvm::ffi::TensorView sf_out,
      double eps) {
    using namespace host;

    auto M = SymbolicSize{"num_tokens"};
    auto sf_M = SymbolicSize{"sf_rows"};
    auto K = SymbolicSize{"hidden_size"};
    auto K2 = SymbolicSize{"hidden_size_div_2"};
    auto K16 = SymbolicSize{"hidden_size_div_16"};
    auto device_ = SymbolicDevice{};
    K.set_value(kHidden);
    K2.set_value(kHidden / 2);
    K16.set_value(kHidden / 16);
    device_.set_options<kDLCUDA>();

    TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device_).verify(x);
    RuntimeCheck(residual.has_value() == kHasResidual, "residual presence mismatch");
    if constexpr (kHasResidual) {
      TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device_).verify(residual.value());
    }
    TensorMatcher({K}).with_dtype<bf16_t>().with_device(device_).verify(weight);
    TensorMatcher({1}).with_dtype<fp32_t>().with_device(device_).verify(global_scale);
    RuntimeCheck(normed_out.has_value() == kNormedOut, "normed_out presence mismatch");
    if constexpr (kNormedOut) {
      TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device_).verify(normed_out.value());
    }
    TensorMatcher({M, K2}).with_dtype<uint8_t>().with_device(device_).verify(fp4_out);
    TensorMatcher({sf_M, K16}).with_dtype<uint8_t>().with_device(device_).verify(sf_out);

    const auto num_rows = static_cast<int>(M.unwrap());
    const auto sf_rows = static_cast<int>(sf_M.unwrap());
    if (num_rows == 0) return;
    RuntimeCheck(sf_rows >= num_rows && (sf_rows % 128 == 0), "sf_out rows must be round_up(M, 128)");

    const auto params = RmsNormNvfp4QuantParams{
        .x = x.data_ptr(),
        .residual = kHasResidual ? residual.value().data_ptr() : nullptr,
        .weight = weight.data_ptr(),
        .normed_out = kNormedOut ? normed_out.value().data_ptr() : nullptr,
        .fp4_out = fp4_out.data_ptr(),
        .sf_out = sf_out.data_ptr(),
        .global_scale = static_cast<const float*>(global_scale.data_ptr()),
        .eps = static_cast<float>(eps),
        .num_rows = num_rows,
        .sf_rows = sf_rows,
    };

    const auto device = device_.unwrap();
    LaunchKernel(static_cast<unsigned>(sf_rows), kNumThreads, device)
        .enable_pdl(kUsePDL)(
            gemma_rmsnorm_nvfp4_quant_kernel<kHidden, kNumThreads, kUsePDL, kHasResidual, kNormedOut>, params);
  }
};

template <int64_t kNumHeads, int64_t kHeadDim, int kNumThreads, bool kUsePDL>
struct GatedRmsNormNvfp4Quant {
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView z,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView global_scale,
      const tvm::ffi::TensorView fp4_out,
      const tvm::ffi::TensorView sf_out,
      int64_t z_row_stride,
      double eps) {
    using namespace host;

    constexpr int64_t kHidden = kNumHeads * kHeadDim;
    auto M = SymbolicSize{"num_tokens"};
    auto sf_M = SymbolicSize{"sf_rows"};
    auto K = SymbolicSize{"hidden_size"};
    auto K2 = SymbolicSize{"hidden_size_div_2"};
    auto K16 = SymbolicSize{"hidden_size_div_16"};
    auto D = SymbolicSize{"head_dim"};
    auto Z_stride = SymbolicSize{"z_row_stride"};
    auto device_ = SymbolicDevice{};
    K.set_value(kHidden);
    K2.set_value(kHidden / 2);
    K16.set_value(kHidden / 16);
    D.set_value(kHeadDim);
    Z_stride.set_value(z_row_stride);
    device_.set_options<kDLCUDA>();

    TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device_).verify(x);
    TensorMatcher({M, K}).with_strides({Z_stride, 1}).with_dtype<bf16_t>().with_device(device_).verify(z);
    TensorMatcher({D}).with_dtype<bf16_t>().with_device(device_).verify(weight);
    TensorMatcher({1}).with_dtype<fp32_t>().with_device(device_).verify(global_scale);
    TensorMatcher({M, K2}).with_dtype<uint8_t>().with_device(device_).verify(fp4_out);
    TensorMatcher({sf_M, K16}).with_dtype<uint8_t>().with_device(device_).verify(sf_out);

    const auto num_rows = static_cast<int>(M.unwrap());
    const auto sf_rows = static_cast<int>(sf_M.unwrap());
    if (num_rows == 0) return;
    RuntimeCheck(sf_rows >= num_rows && (sf_rows % 128 == 0), "sf_out rows must be round_up(M, 128)");

    const auto params = GatedRmsNormNvfp4QuantParams{
        .x = x.data_ptr(),
        .z = z.data_ptr(),
        .weight = weight.data_ptr(),
        .fp4_out = fp4_out.data_ptr(),
        .sf_out = sf_out.data_ptr(),
        .global_scale = static_cast<const float*>(global_scale.data_ptr()),
        .z_row_stride = z_row_stride,
        .eps = static_cast<float>(eps),
        .num_rows = num_rows,
        .sf_rows = sf_rows,
    };

    const auto device = device_.unwrap();
    LaunchKernel(static_cast<unsigned>(sf_rows), kNumThreads, device)
        .enable_pdl(kUsePDL)(gated_rmsnorm_nvfp4_quant_kernel<kNumHeads, kHeadDim, kNumThreads, kUsePDL>, params);
  }
};

}  // namespace sglang
