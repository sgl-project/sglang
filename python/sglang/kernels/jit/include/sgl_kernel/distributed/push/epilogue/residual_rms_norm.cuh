#pragma once

#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/distributed/push/epilogue/common.cuh>
#include <sgl_kernel/quantization/fp8.cuh>

namespace sglang::device::distributed::push {

using tvm::ffi::TensorView, tvm::ffi::Optional;

/// `residual_out = bf16(x + residual)`, `out = rmsnorm(residual_out)`; with `kMxfp8G32`, also `out`'s 1x32 MXFP8
/// quant with 128x4 swizzled UE8M0 scales.
template <uint32_t kHiddenSize, bool kMxfp8G32 = false>
struct ResidualRMSNorm {
 public:
  using Vec = VecStorage<bf16_t>;
  template <uint32_t kClusterSize, uint32_t kNumWarps>
  using Smem = ClusterRowSum<kClusterSize, kNumWarps, 1>;
  static_assert(!kMxfp8G32 || kHiddenSize % 128 == 0, "a 128x4 swizzle tile holds 4 groups of 32 values");

  struct Params {
    bf16_t* out;                // [num_tokens, kHiddenSize]
    const bf16_t* residual;     // [num_tokens, kHiddenSize]
    bf16_t* residual_out;       // [num_tokens, kHiddenSize], may alias `residual`
    const bf16_t* norm_weight;  // [kHiddenSize]
    float eps;
    fp8_e4m3_t* quantized;  // [num_tokens, kHiddenSize] (kMxfp8G32)
    uint8_t* scales;        // 128x4 swizzled UE8M0 (kMxfp8G32)
    uint32_t num_tokens;
  };

  SGL_DEVICE ResidualRMSNorm(const Params& p, uint32_t row, uint32_t col, uint32_t vid)
      : m_params(p), m_row(row), m_col(col), m_vid(vid) {
    m_residual.load(assume_global(p.residual), m_vid);
    m_norm_weight.load(assume_global(p.norm_weight), col);
  }

  template <typename SmemT>
  SGL_DEVICE void store(const Vec& x, SmemT& smem) const {
    smem.wait_peers();
    Vec sum;
#pragma unroll
    for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
      sum[j] = __hadd2(x[j], m_residual[j]);
    }
    sum.store(assume_global(m_params.residual_out), m_vid);
    const Vec normed = smem.rms_norm(sum, m_norm_weight, m_params.eps, 1.0f / kHiddenSize);
    normed.store(assume_global(m_params.out), m_vid);
    if constexpr (kMxfp8G32) quantize_mxfp8(normed);
  }

  static Params make_params(
      CallShape& shape,  //
      TensorView out,
      TensorView residual,
      TensorView residual_out,
      TensorView norm_weight,
      float eps,
      Optional<TensorView> quantized = {},
      Optional<TensorView> scales = {}) {
    CHECK_HOST(quantized.has_value() == kMxfp8G32 && scales.has_value() == kMxfp8G32);
    shape.verify_tensor(out, kHiddenSize);
    shape.verify_tensor(residual, kHiddenSize);
    shape.verify_tensor(residual_out, kHiddenSize);
    shape.verify_weight(norm_weight, kHiddenSize);
    const int64_t num_tokens = shape.get_num_tokens();
    if constexpr (kMxfp8G32) {
      host::TensorMatcher({shape.m_tokens, kHiddenSize})
          .with_dtype<fp8_e4m3_t>()
          .with_device(shape.m_device)
          .ensure_alignment(16)
          .verify(*quantized);
      const int64_t padded_rows = (num_tokens + 127) / 128 * 128;
      const int64_t expected_bytes = padded_rows * (kHiddenSize / 32);
      const auto& sf = *scales;
      CHECK_HOST(sf.dim() == 1 && sf.size(0) == expected_bytes && sf.dtype().code == kDLUInt && sf.dtype().bits == 8)
          << "scales must be 128x4 swizzled uint8 [ceil(T, 128) * (H / 32)]";
    }
    return {
        .out = get_pointer<bf16_t>(out),
        .residual = get_pointer<const bf16_t>(residual),
        .residual_out = get_pointer<bf16_t>(residual_out),
        .norm_weight = get_pointer<const bf16_t>(norm_weight),
        .eps = eps,
        .quantized = get_pointer<fp8_e4m3_t>(quantized),
        .scales = get_pointer<uint8_t>(scales),
        .num_tokens = static_cast<uint32_t>(num_tokens),
    };
  }

 private:
  SGL_DEVICE void quantize_mxfp8(const Vec& value) const {
    constexpr uint32_t kRowVecs = kHiddenSize / 8;
    constexpr uint32_t kColBlocks = kHiddenSize / 128;
    bf16x2_t amax2 = math::abs(value[0]);
#pragma unroll
    for (uint32_t j = 1; j < kVecPairs<bf16_t>; ++j) {
      amax2 = math::max(amax2, math::abs(value[j]));
    }
    const auto amax2_f = cast<fp32x2_t>(warp::reduce_max<4>(amax2));
    const float amax = math::max(amax2_f.x, amax2_f.y);
    const float normalized = amax * (1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(normalized);
    const uint32_t exponent = (bits >> 23) & 0xFFu;
    const uint32_t mantissa = bits & 0x7FFFFFu;
    const bool bump = (mantissa != 0u) && !((exponent == 0u) && (mantissa <= 0x400000u));
    const uint32_t sf = (normalized <= 0.0f) ? 0u : min(exponent + static_cast<uint32_t>(bump), 254u);
    const float quant_scale = (sf == 0u) ? 0.0f : __uint_as_float((254u - sf) << 23);

    AlignedVector<fp8x2_e4m3_t, kVecPairs<bf16_t>> q;
#pragma unroll
    for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
      const auto vf = cast<fp32x2_t>(value[j]);
      q[j] = fp8x2_e4m3_t{fp32x2_t{vf.x * quant_scale, vf.y * quant_scale}};
    }
    q.store(m_params.quantized + static_cast<int64_t>(m_row) * kHiddenSize, m_col);
    const uint32_t base_lane = (m_col & 31u) & ~15u;
    const uint32_t sf0 = __shfl_sync(0xffffffffu, sf, base_lane);
    const uint32_t sf1 = __shfl_sync(0xffffffffu, sf, base_lane + 4u);
    const uint32_t sf2 = __shfl_sync(0xffffffffu, sf, base_lane + 8u);
    const uint32_t sf3 = __shfl_sync(0xffffffffu, sf, base_lane + 12u);
    if ((m_col & 15u) == 0u) {
      const uint64_t g = m_col >> 2;
      const uint64_t r = m_row;
      const uint64_t tile = (r >> 7) * kColBlocks + (g >> 2);
      const uint64_t word_off = (tile << 7) + ((r & 31ull) << 2) + ((r & 127ull) >> 5);
      reinterpret_cast<uint32_t*>(m_params.scales)[word_off] = sf0 | (sf1 << 8) | (sf2 << 16) | (sf3 << 24);
    }
    sglang::device::fp8::zero_padded_mxfp8_scales(
        m_params.scales,
        m_params.num_tokens,
        kColBlocks,
        static_cast<uint64_t>(m_vid),
        static_cast<uint64_t>(m_params.num_tokens) * kRowVecs);
  }

  const Params& m_params;
  uint32_t m_row;
  uint32_t m_col;
  uint32_t m_vid;
  Vec m_residual;
  Vec m_norm_weight;
};

static_assert(Epilogue<ResidualRMSNorm<6144>>);
static_assert(Epilogue<ResidualRMSNorm<6144, true>>);

}  // namespace sglang::device::distributed::push
