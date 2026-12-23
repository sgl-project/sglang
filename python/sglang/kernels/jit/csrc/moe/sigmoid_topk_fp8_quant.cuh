// MoE front in one launch: single-group biased sigmoid top-k routing (the
// AOT-gate numerics of moe_fused_gate's Triton router) on the first
// ceil(M / 8) CTAs, one warp per token; the fp8 per-token-group quant of the
// routed activations (group 128, fp32 column-major scales, the input of the
// trtllm-gen DeepSeek-FP8 MoE) on the rest. Specialized to 256 experts, top-8.
//
// Routing reproduces _router_triton_kernel(AOT_GATE_NUMERICS) bit for bit:
// sigmoid = rcp.rn(1 + ex2.approx.ftz(x * -log2 e)), selection by biased score with
// the lowest expert id winning ties, the weight sum accumulated in selection
// order, renormalized by rcp.rn of that sum, then the routed scale.
// Quant CTAs run per_token_group_quant_flat_block with blockIdx shifted, the
// standalone flat kernel's body; the TU uses its flags (fast-math).

#include "../gemm/per_token_group_quant.cuh"
#include "route_radix.cuh"

namespace sglang {

namespace device::sigmoid_topk_fp8_quant {

using QTrait = QuantTrait<
    bf16_t,
    fp8_e4m3_t,
    /*kGroupSize=*/128,
    /*kUe8m0=*/false,
    /*kPackedScale=*/false,
    /*kRowMajor=*/false,
    /*kAligned=*/true,
    /*kFuseSiluAndMul=*/false>;

inline constexpr uint32_t kBlockSize = QTrait::kBlockSize;
inline constexpr uint32_t kNumExperts = 256;
inline constexpr uint32_t kTopK = 8;
inline constexpr uint32_t kTokensPerCta = kBlockSize / kWarpThreads;

struct RouteParams {
  const void* __restrict__ scores;
  const float* __restrict__ bias;
  float* __restrict__ out_w;
  int32_t* __restrict__ out_i;
  int64_t score_stride;
  float routed_scaling_factor;
  bool renormalize;
  bool apply_scale;
};

struct Params {
  RouteParams route;
  QuantKernelParams quant;
};

template <typename TScore>
SGL_DEVICE void route_token(const RouteParams& p, const uint32_t token, const uint32_t lane) {
  const auto* row = static_cast<const TScore*>(p.scores) + token * p.score_stride;
  float my_w, sum;
  int32_t my_i;
  moe::radix::sigmoid_bias_topk<kNumExperts, kTopK>(row, p.bias, lane, my_w, my_i, sum);

  if (lane < kTopK) {
    if (p.renormalize) my_w = __fmul_rn(my_w, __frcp_rn(sum > 0.0f ? sum : 1.0f));
    if (p.apply_scale) my_w = __fmul_rn(my_w, p.routed_scaling_factor);
    p.out_w[token * kTopK + lane] = my_w;
    p.out_i[token * kTopK + lane] = my_i;
  }
}

template <bool kUsePDL, typename TScore>
__global__ __launch_bounds__(kBlockSize) void sigmoid_topk_fp8_quant_kernel(const __grid_constant__ Params params) {
  const uint32_t num_route_ctas = div_ceil(params.quant.num_tokens, kTokensPerCta);
  if (blockIdx.x >= num_route_ctas) {
    per_token_group_quant_flat_block<QTrait, kUsePDL>(params.quant, blockIdx.x - num_route_ctas);
    return;
  }
  const uint32_t token = blockIdx.x * kTokensPerCta + threadIdx.x / kWarpThreads;
  if (token >= params.quant.num_tokens) return;
  PDLWaitPrimary<kUsePDL>();
  route_token<TScore>(params.route, token, threadIdx.x % kWarpThreads);
  PDLTriggerSecondary<kUsePDL>();
}

}  // namespace device::sigmoid_topk_fp8_quant

template <bool kUsePDL>
struct SigmoidTopkFp8QuantKernel {
  static void
  run(const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView bias,
      const tvm::ffi::TensorView out_w,
      const tvm::ffi::TensorView out_i,
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView out_q,
      const tvm::ffi::TensorView out_s,
      double routed_scaling_factor,
      bool renormalize,
      bool apply_scale) {
    using namespace host;
    namespace dev = device::sigmoid_topk_fp8_quant;

    auto M_ = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    auto score_dtype = SymbolicDType{};
    TensorMatcher({M_, dev::kNumExperts})
        .with_dtype<bf16_t, fp32_t>(score_dtype)
        .with_device(device)
        .with_strides({-1, 1})
        .verify(scores);
    TensorMatcher({dev::kNumExperts}).with_dtype<fp32_t>().with_strides({1}).with_device(device).verify(bias);
    TensorMatcher({M_, dev::kTopK})
        .with_dtype<fp32_t>()
        .with_strides({dev::kTopK, 1})
        .with_device(device)
        .verify(out_w);
    TensorMatcher({M_, dev::kTopK})
        .with_dtype<int32_t>()
        .with_strides({dev::kTopK, 1})
        .with_device(device)
        .verify(out_i);

    const auto quant = build_quant_context<dev::QTrait, /*kMasked=*/false>(x, out_q, out_s).params;
    const auto M = static_cast<uint32_t>(M_.unwrap());
    RuntimeCheck(quant.num_tokens == M, "sigmoid_topk_fp8_quant: scores and activations disagree on token count");
    if (M == 0) return;

    const uint32_t num_route_ctas = div_ceil(M, dev::kTokensPerCta);
    const auto params = dev::Params{
        .route =
            {.scores = scores.data_ptr(),
             .bias = static_cast<const float*>(bias.data_ptr()),
             .out_w = static_cast<float*>(out_w.data_ptr()),
             .out_i = static_cast<int32_t*>(out_i.data_ptr()),
             .score_stride = scores.stride(0),
             .routed_scaling_factor = static_cast<float>(routed_scaling_factor),
             .renormalize = renormalize,
             .apply_scale = apply_scale},
        .quant = quant,
    };
    const auto kernel = score_dtype.is_type<fp32_t>() ? dev::sigmoid_topk_fp8_quant_kernel<kUsePDL, fp32_t>
                                                      : dev::sigmoid_topk_fp8_quant_kernel<kUsePDL, bf16_t>;
    LaunchKernel(num_route_ctas + flat_num_blocks<dev::QTrait>(quant), dev::kBlockSize, device.unwrap())
        .config({.use_pdl = kUsePDL})(kernel, params);
  }
};

}  // namespace sglang
