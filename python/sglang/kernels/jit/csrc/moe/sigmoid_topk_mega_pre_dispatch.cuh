// MegaMoE front in one launch for single-group biased sigmoid routing (GLM-5,
// fp8xfp8 MegaMoE). Replaces _router_triton_kernel(AOT_GATE_NUMERICS) ->
// mask_topk_ids_padded_region -> mega_moe_pre_dispatch_kernel<32, PDL, ...,
// kCopyTopk, !kMaskPadding> and writes the same bytes into the MegaMoE buffer:
//   CTAs [0, R)        route, one warp per token, kRouteTokensPerCta tokens per
//                      CTA (moe::radix::sigmoid_bias_topk), then the
//                      padded-row id mask and the pre-dispatch weight scale;
//   CTAs [R, R + M)    UE8M0 group-32 quant of one token row each, the
//                      pre-dispatch kernel's single-chunk body;
//   CTAs [R + M, ...)  (-1, 0) fill of buf rows [M, padded_max).
// Compiled without fast-math like mega_moe_pre_dispatch (the scale division).

#include <sgl_kernel/deepseek_v4/fp8_utils.cuh>

#include "route_radix.cuh"

namespace sglang {

namespace device::sigmoid_topk_mega_pre_dispatch {

using deepseek_v4::fp8::cast_to_ue8m0;
using deepseek_v4::fp8::pack_fp8;

inline constexpr uint32_t kNumExperts = 256;
inline constexpr uint32_t kTopK = 8;
inline constexpr uint32_t kGroupSize = 32;
inline constexpr uint32_t kPadSlotsPerThread = 4;
inline constexpr uint32_t kMaxBlockThreads = 1024;

struct Params {
  const void* __restrict__ scores;  // [M, 256] fp32 or bf16
  const float* __restrict__ bias;   // [256]
  const bf16_t* __restrict__ x;     // [M, hidden]
  fp8_e4m3_t* __restrict__ buf_x;   // [P, hidden]
  uint32_t* __restrict__ buf_x_sf;  // row-major packed UE8M0 words, row stride buf_x_sf_stride_words
  int64_t* __restrict__ buf_topk_idx;
  float* __restrict__ buf_topk_weights;
  const int32_t* __restrict__ num_token_non_padded;
  int32_t* __restrict__ shared_x_sf;
  int64_t score_stride;
  uint64_t buf_x_sf_stride_words;
  uint64_t shared_x_sf_col_stride;
  uint32_t num_tokens;
  uint32_t padded_max;
  uint32_t hidden;
  uint32_t num_route_ctas;
  uint32_t num_quant_ctas;
  uint32_t route_tokens_per_cta;
  uint32_t shared_block_m;
  float routed_scaling_factor;
  float topk_weight_scale;
  bool renormalize;
  bool apply_scale;
};

template <typename TScore, bool kMaskPadding>
SGL_DEVICE void route_token(const Params& p, const uint32_t token, const uint32_t lane) {
  const auto* row = static_cast<const TScore*>(p.scores) + token * p.score_stride;
  float my_w, sum;
  int32_t my_i;
  moe::radix::sigmoid_bias_topk<kNumExperts, kTopK>(row, p.bias, lane, my_w, my_i, sum);

  if (lane < kTopK) {
    if (p.renormalize) my_w = __fmul_rn(my_w, __frcp_rn(sum > 0.0f ? sum : 1.0f));
    if (p.apply_scale) my_w = __fmul_rn(my_w, p.routed_scaling_factor);
    bool valid = true;
    if constexpr (kMaskPadding) {
      valid = token < static_cast<uint32_t>(p.num_token_non_padded[0]);
    }
    const uint32_t off = token * kTopK + lane;
    p.buf_topk_idx[off] = valid ? static_cast<int64_t>(my_i) : int64_t{-1};
    p.buf_topk_weights[off] = __fmul_rn(my_w, p.topk_weight_scale);
  }
}

template <uint32_t kVecElems>
SGL_DEVICE void quantize_row(const Params& p, const uint32_t token, const uint32_t chunk) {
  constexpr uint32_t kThreadsPerGroup = kGroupSize / kVecElems;
  constexpr uint32_t kPack4Lanes = 4u * kThreadsPerGroup;
  constexpr uint32_t kInPacks = kVecElems / 8;
  constexpr uint32_t kOutPacks = kVecElems <= 16 ? 1u : kVecElems / 16u;
  constexpr uint32_t kOutVecElems = kVecElems / kOutPacks;
  using InputVec = AlignedVector<bf16x2_t, 4>;
  using OutputVec = AlignedVector<fp8x2_e4m3_t, kOutVecElems / 2>;

  const auto token_in = p.x + static_cast<uint64_t>(token) * p.hidden;
  const auto token_out = p.buf_x + static_cast<uint64_t>(token) * p.hidden;

  float local_max = 0.0f;
  float vals[kVecElems];
#pragma unroll
  for (uint32_t b = 0; b < kInPacks; ++b) {
    InputVec in_vec;
    in_vec.load(token_in, chunk * kInPacks + b);
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
      const auto [v0, v1] = cast<fp32x2_t>(in_vec[i]);
      vals[b * 8 + 2 * i + 0] = v0;
      vals[b * 8 + 2 * i + 1] = v1;
      local_max = fmaxf(local_max, fmaxf(fabsf(v0), fabsf(v1)));
    }
  }
  if constexpr (kThreadsPerGroup > 1) {
    local_max = warp::reduce_max<kThreadsPerGroup>(local_max);
  }

  const float absmax = fmaxf(local_max, 1e-10f);
  const float raw_scale = absmax / math::FP8_E4M3_MAX;
  const uint32_t ue8m0_exp = cast_to_ue8m0(raw_scale);
  const float inv_scale = deepseek_v4::fp8::inv_scale_ue8m0(ue8m0_exp);

#pragma unroll
  for (uint32_t b = 0; b < kOutPacks; ++b) {
    OutputVec out_vec;
#pragma unroll
    for (uint32_t i = 0; i < kOutVecElems / 2; ++i) {
      out_vec[i] =
          pack_fp8(vals[b * kOutVecElems + 2 * i + 0] * inv_scale, vals[b * kOutVecElems + 2 * i + 1] * inv_scale);
    }
    out_vec.store(token_out, chunk * kOutPacks + b);
  }

  const uint32_t base_lane = (chunk & 31u) & ~(kPack4Lanes - 1u);
  const uint32_t sf0 = __shfl_sync(0xffffffffu, ue8m0_exp, base_lane);
  const uint32_t sf1 = __shfl_sync(0xffffffffu, ue8m0_exp, base_lane + kThreadsPerGroup);
  const uint32_t sf2 = __shfl_sync(0xffffffffu, ue8m0_exp, base_lane + 2u * kThreadsPerGroup);
  const uint32_t sf3 = __shfl_sync(0xffffffffu, ue8m0_exp, base_lane + 3u * kThreadsPerGroup);
  if (chunk % kPack4Lanes == 0) {
    const uint32_t g4 = chunk / kPack4Lanes;
    const uint32_t packed_sf = sf0 | (sf1 << 8) | (sf2 << 16) | (sf3 << 24);
    p.buf_x_sf[static_cast<uint64_t>(token) * p.buf_x_sf_stride_words + g4] = packed_sf;
    if (p.shared_x_sf != nullptr) {
      const uint32_t m = token % p.shared_block_m;
      const uint32_t shared_row = token / p.shared_block_m * ((p.shared_block_m + 127u) / 128u * 128u) +
                                  m / 128u * 128u + m % 32u * 4u + m % 128u / 32u;
      const uint64_t off = shared_row + static_cast<uint64_t>(g4) * p.shared_x_sf_col_stride;
      p.shared_x_sf[off] = static_cast<int32_t>(packed_sf);
    }
  }
}

template <bool kUsePDL, typename TScore, bool kMaskPadding, uint32_t kVecElems, uint32_t kLaunchThreads>
__global__ __launch_bounds__(kLaunchThreads) void  //
    sigmoid_topk_mega_pre_dispatch_kernel(const __grid_constant__ Params params) {
  const uint32_t bid = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  PDLWaitPrimary<kUsePDL>();
  if (bid < params.num_route_ctas) {
    const uint32_t warp_id = tid / kWarpThreads;
    const uint32_t token = bid * params.route_tokens_per_cta + warp_id;
    if (warp_id < params.route_tokens_per_cta && token < params.num_tokens) {
      route_token<TScore, kMaskPadding>(params, token, tid % kWarpThreads);
    }
  } else if (bid < params.num_route_ctas + params.num_quant_ctas) {
    quantize_row<kVecElems>(params, bid - params.num_route_ctas, tid);
  } else {
    const uint32_t pad_bid = bid - params.num_route_ctas - params.num_quant_ctas;
    const uint32_t pad_base = params.num_tokens * kTopK;
    const uint32_t total_slots = params.padded_max * kTopK;
#pragma unroll
    for (uint32_t c = 0; c < kPadSlotsPerThread; ++c) {
      const uint32_t slot = pad_base + (pad_bid * kPadSlotsPerThread + c) * blockDim.x + tid;
      if (slot < total_slots) {
        params.buf_topk_idx[slot] = -1;
        params.buf_topk_weights[slot] = 0.0f;
      }
    }
  }
  PDLTriggerSecondary<kUsePDL>();
}

}  // namespace device::sigmoid_topk_mega_pre_dispatch

template <bool kUsePDL>
struct SigmoidTopkMegaPreDispatchKernel {
  static void
  run(const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView bias,
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView buf_x,
      const tvm::ffi::TensorView buf_x_sf,
      const tvm::ffi::TensorView buf_topk_idx,
      const tvm::ffi::TensorView buf_topk_weights,
      const tvm::ffi::Optional<tvm::ffi::TensorView> num_token_non_padded,
      const tvm::ffi::Optional<tvm::ffi::TensorView> shared_x_sf,
      int64_t shared_block_m,
      double routed_scaling_factor,
      bool renormalize,
      bool apply_scale,
      double topk_weight_scale,
      bool skip_quant = false) {
    using namespace host;
    namespace dev = device::sigmoid_topk_mega_pre_dispatch;

    auto M = SymbolicSize{"num_tokens"};
    auto P = SymbolicSize{"padded_max"};
    auto H = SymbolicSize{"hidden"};
    auto G4 = SymbolicSize{"num_groups_div_4"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    auto score_dtype = SymbolicDType{};
    TensorMatcher({M, dev::kNumExperts})
        .with_dtype<bf16_t, fp32_t>(score_dtype)
        .with_device(device)
        .with_strides({-1, 1})
        .verify(scores);
    TensorMatcher({dev::kNumExperts}).with_dtype<fp32_t>().with_strides({1}).with_device(device).verify(bias);
    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({P, H}).with_dtype<int8_t, fp8_e4m3_t>().with_device(device).verify(buf_x);
    TensorMatcher({P, G4}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device).verify(buf_x_sf);
    TensorMatcher({P, dev::kTopK}).with_dtype<int64_t>().with_device(device).verify(buf_topk_idx);
    TensorMatcher({P, dev::kTopK}).with_dtype<float>().with_device(device).verify(buf_topk_weights);

    const auto num_tokens = static_cast<uint32_t>(M.unwrap());
    const auto padded_max = static_cast<uint32_t>(P.unwrap());
    const auto hidden = static_cast<uint32_t>(H.unwrap());
    const auto num_groups = hidden / dev::kGroupSize;
    RuntimeCheck(num_tokens <= padded_max, "num_tokens must not exceed padded_max");
    RuntimeCheck(hidden % (8u * device::kWarpThreads) == 0, "hidden must be a multiple of 256");
    RuntimeCheck(hidden <= dev::kMaxBlockThreads * 8u, "hidden must be at most 8192");
    RuntimeCheck(hidden >= 4u * 8u * device::kWarpThreads, "hidden must be at least 1024 (a warp per routed token)");
    RuntimeCheck(num_groups == static_cast<uint32_t>(G4.unwrap()) * 4u, "buf_x_sf width must be hidden / 128");
    const auto buf_x_sf_stride_words = static_cast<uint64_t>(buf_x_sf.stride(0));
    RuntimeCheck((buf_x_sf_stride_words * sizeof(int32_t)) % 16u == 0, "buf_x_sf row stride must be 16B-aligned");
    RuntimeCheck(
        reinterpret_cast<uintptr_t>(buf_x_sf.data_ptr()) % 16u == 0, "buf_x_sf base address must be 16B-aligned");

    const bool aligned16 = (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16u == 0) &&
                           (reinterpret_cast<uintptr_t>(buf_x.data_ptr()) % 16u == 0);
    const bool use_vec32 =
        !skip_quant && (num_tokens >= 256u) && aligned16 && (hidden % (32u * device::kWarpThreads) == 0);
    const bool use_vec16 =
        !skip_quant && !use_vec32 && (num_tokens >= 256u) && aligned16 && (hidden % (16u * device::kWarpThreads) == 0);
    const uint32_t block_size =
        skip_quant ? 256u : (use_vec32 ? hidden / 32u : (use_vec16 ? hidden / 16u : hidden / 8u));
    const uint32_t route_tokens_per_cta = skip_quant ? (block_size / device::kWarpThreads)
                                                     : (num_tokens >= 256u ? (block_size / device::kWarpThreads) : 4u);

    const int32_t* live_count = nullptr;
    if (num_token_non_padded.has_value()) {
      const auto count = num_token_non_padded.value();
      RuntimeCheck(count.numel() == 1, "num_token_non_padded must have one element");
      RuntimeCheck(is_type<int32_t>(count.dtype()), "num_token_non_padded must be int32");
      RuntimeCheck(
          count.device().device_type == kDLCUDA && count.device().device_id == x.device().device_id,
          "num_token_non_padded must be on the input CUDA device");
      live_count = static_cast<const int32_t*>(count.data_ptr());
    }

    int32_t* shared_sf_ptr = nullptr;
    uint64_t shared_sf_stride = 0;
    if (shared_x_sf.has_value()) {
      RuntimeCheck(shared_block_m > 0, "shared_block_m must be positive");
      auto S = SymbolicSize{"shared_sf_rows"};
      const auto sf = shared_x_sf.value();
      TensorMatcher({S, G4}).with_strides({1, -1}).with_dtype<int32_t>().with_device(device).verify(sf);
      const auto rows = (num_tokens + shared_block_m - 1) / shared_block_m * ((shared_block_m + 127) / 128 * 128);
      RuntimeCheck(S.unwrap() >= rows, "shared scale buffer is too small for shared_block_m");
      RuntimeCheck(sf.stride(1) >= S.unwrap(), "shared scale columns must not overlap");
      shared_sf_ptr = static_cast<int32_t*>(sf.data_ptr());
      shared_sf_stride = sf.stride(1);
    }

    const uint32_t num_route_ctas = div_ceil(num_tokens, route_tokens_per_cta);
    const uint32_t num_quant_ctas = skip_quant ? 0u : num_tokens;
    const uint32_t pad_slots = (padded_max - num_tokens) * dev::kTopK;
    const uint32_t num_pad_ctas = div_ceil(pad_slots, block_size * dev::kPadSlotsPerThread);
    const uint32_t num_ctas = num_route_ctas + num_quant_ctas + num_pad_ctas;
    if (num_ctas == 0) return;

    const auto params = dev::Params{
        .scores = scores.data_ptr(),
        .bias = static_cast<const float*>(bias.data_ptr()),
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .buf_x = static_cast<fp8_e4m3_t*>(buf_x.data_ptr()),
        .buf_x_sf = static_cast<uint32_t*>(buf_x_sf.data_ptr()),
        .buf_topk_idx = static_cast<int64_t*>(buf_topk_idx.data_ptr()),
        .buf_topk_weights = static_cast<float*>(buf_topk_weights.data_ptr()),
        .num_token_non_padded = live_count,
        .shared_x_sf = shared_sf_ptr,
        .score_stride = scores.stride(0),
        .buf_x_sf_stride_words = buf_x_sf_stride_words,
        .shared_x_sf_col_stride = shared_sf_stride,
        .num_tokens = num_tokens,
        .padded_max = padded_max,
        .hidden = hidden,
        .num_route_ctas = num_route_ctas,
        .num_quant_ctas = num_quant_ctas,
        .route_tokens_per_cta = route_tokens_per_cta,
        .shared_block_m = static_cast<uint32_t>(shared_block_m),
        .routed_scaling_factor = static_cast<float>(routed_scaling_factor),
        .topk_weight_scale = static_cast<float>(topk_weight_scale),
        .renormalize = renormalize,
        .apply_scale = apply_scale,
    };
    const bool fp32_scores = score_dtype.is_type<fp32_t>();
    auto launch = [&]<uint32_t kVec, uint32_t kMaxT>() {
      RuntimeCheck(block_size <= kMaxT, "block_size exceeds launch bounds");
      const auto kernel =
          live_count != nullptr
              ? (fp32_scores ? dev::sigmoid_topk_mega_pre_dispatch_kernel<kUsePDL, fp32_t, true, kVec, kMaxT>
                             : dev::sigmoid_topk_mega_pre_dispatch_kernel<kUsePDL, bf16_t, true, kVec, kMaxT>)
              : (fp32_scores ? dev::sigmoid_topk_mega_pre_dispatch_kernel<kUsePDL, fp32_t, false, kVec, kMaxT>
                             : dev::sigmoid_topk_mega_pre_dispatch_kernel<kUsePDL, bf16_t, false, kVec, kMaxT>);
      LaunchKernel(num_ctas, block_size, device.unwrap()).enable_pdl(kUsePDL)(kernel, params);
    };
    if (skip_quant || use_vec32) {
      launch.template operator()<32u, 256u>();
    } else if (use_vec16) {
      launch.template operator()<16u, 512u>();
    } else {
      launch.template operator()<8u, dev::kMaxBlockThreads>();
    }
  }
};

}  // namespace sglang
