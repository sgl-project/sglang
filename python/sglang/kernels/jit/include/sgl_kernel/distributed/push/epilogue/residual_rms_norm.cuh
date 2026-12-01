#pragma once

#include <sgl_kernel/distributed/push/epilogue/common.cuh>
#include <sgl_kernel/distributed/push/epilogue/mxfp8.cuh>

namespace sglang::device::distributed::push {

using tvm::ffi::TensorView;

/// `residual_out = bf16(x + residual)`, `out = rmsnorm(residual_out)`; with `kQuant`, `out` only as MXFP8
/// (`quantized`, `scales`, see `Mxfp8Rows`).
template <uint32_t kHiddenSize, bool kQuant = false>
struct ResidualRMSNorm {
 public:
  using Vec = VecStorage<bf16_t>;
  template <uint32_t kClusterSize, uint32_t kNumWarps>
  using Smem = ClusterRowSum<kClusterSize, kNumWarps, 1>;
  using Mxfp8 = Mxfp8Rows<kHiddenSize>;

  struct Params {
    bf16_t* out;                // [num_tokens, kHiddenSize] (!kQuant)
    const bf16_t* residual;     // [num_tokens, kHiddenSize]
    bf16_t* residual_out;       // [num_tokens, kHiddenSize], may alias `residual`
    const bf16_t* norm_weight;  // [kHiddenSize]
    float eps;
    fp8_e4m3_t* quantized;  // [num_tokens, kHiddenSize] (kQuant)
    uint8_t* scales;        // [Mxfp8::scale_bytes(num_tokens)] (kQuant)
    uint32_t num_tokens;
  };

  SGL_DEVICE ResidualRMSNorm(const Params& p, uint32_t row, uint32_t col, uint32_t vid)
      : m_params(p), m_row(row), m_col(col), m_vid(vid) {
    m_residual.load(assume_global(p.residual), m_vid);
    m_norm_weight.load(assume_global(p.norm_weight), col);
    if constexpr (kQuant) Mxfp8::zero_padding(p.scales, p.num_tokens, row, col);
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
    const auto normed = smem.rms_norm(sum, m_norm_weight, m_params.eps, 1.0f / kHiddenSize);
    if constexpr (kQuant) {
      Mxfp8::quantize(normed, m_params.quantized, m_params.scales, m_row, m_col);
    } else {
      normed.store(assume_global(m_params.out), m_vid);
    }
  }

  static Params make_params(
      CallShape& shape,  //
      TensorView out,
      TensorView residual,
      TensorView residual_out,
      TensorView norm_weight,
      float eps) {
    static_assert(!kQuant);
    shape.verify_tensor(out, kHiddenSize);
    auto params = make_common(shape, residual, residual_out, norm_weight, eps);
    params.out = get_pointer<bf16_t>(out);
    return params;
  }

  static Params make_quant_params(
      CallShape& shape,  //
      TensorView quantized,
      TensorView scales,
      TensorView residual,
      TensorView residual_out,
      TensorView norm_weight,
      float eps) {
    static_assert(kQuant);
    auto params = make_common(shape, residual, residual_out, norm_weight, eps);
    using host::TensorMatcher;
    TensorMatcher({shape.m_tokens, kHiddenSize})  //
        .with_dtype<fp8_e4m3_t>()
        .with_device(shape.m_device)
        .ensure_alignment(8)
        .verify(quantized);
    TensorMatcher({Mxfp8::scale_bytes(params.num_tokens)})  //
        .with_dtype<uint8_t>()
        .with_device(shape.m_device)
        .ensure_alignment(16)
        .verify(scales);
    params.quantized = get_pointer<fp8_e4m3_t>(quantized);
    params.scales = get_pointer<uint8_t>(scales);
    return params;
  }

 private:
  static Params
  make_common(CallShape& shape, TensorView residual, TensorView residual_out, TensorView norm_weight, float eps) {
    shape.verify_tensor(residual, kHiddenSize);
    shape.verify_tensor(residual_out, kHiddenSize);
    shape.verify_weight(norm_weight, kHiddenSize);
    return {
        .out = nullptr,
        .residual = get_pointer<const bf16_t>(residual),
        .residual_out = get_pointer<bf16_t>(residual_out),
        .norm_weight = get_pointer<const bf16_t>(norm_weight),
        .eps = eps,
        .quantized = nullptr,
        .scales = nullptr,
        .num_tokens = shape.get_num_tokens(),
    };
  }

  const Params& m_params;
  uint32_t m_row;
  uint32_t m_col;
  uint32_t m_vid;
  Vec m_residual;
  Vec m_norm_weight;
};

// MiniMax M3
static_assert(Epilogue<ResidualRMSNorm<6144>>);
static_assert(Epilogue<ResidualRMSNorm<6144, true>>);

}  // namespace sglang::device::distributed::push
