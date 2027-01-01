// MoE front in one launch for NVFP4 TRT-LLM MoE: single-group biased sigmoid
// top-k routing (the AOT-gate numerics of moe_fused_gate's Triton router) on
// the first ceil(M / 8) CTAs (one warp per token), and linear-layout NVFP4
// activation quantization (SF vec size 16, E4M3 scales, E2M1 packed pairs) on
// the rest. Specialized to 256 experts, top-8, SM100+.
//
// Routing reproduces _router_triton_kernel(AOT_GATE_NUMERICS) bit for bit.
// Quantization reproduces flashinfer.fp4_quantize(..., 16, False, False) bit
// for bit using the same PTX fast-math sequence.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include "route_radix.cuh"
#include <cstdint>
#include <cuda_bf16.h>
#include <limits>

namespace sglang {

namespace device::sigmoid_topk_nvfp4_quant {

inline constexpr uint32_t kBlockSize = 256;
inline constexpr uint32_t kNumExperts = 256;
inline constexpr uint32_t kTopK = 8;
inline constexpr uint32_t kSfVecSize = 16;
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

struct QuantParams {
  const bf16_t* __restrict__ x;
  const float* __restrict__ global_scale;
  uint8_t* __restrict__ out_q;
  uint8_t* __restrict__ out_s;
  int64_t x_stride;
  uint32_t num_tokens;
  uint32_t num_sf_blocks_per_row;
  uint32_t total_sf_blocks;
};

struct Params {
  RouteParams route;
  QuantParams quant;
};

SGL_DEVICE uint32_t cvt_f32_to_e4m3(float a) {
  uint32_t out;
  asm volatile(
      "{\n\t"
      ".reg .b16 fp8_pair;\n\t"
      ".reg .f32 zero;\n\t"
      "mov.f32 zero, 0f00000000;\n\t"
      "cvt.rn.satfinite.e4m3x2.f32 fp8_pair, zero, %1;\n\t"
      "cvt.u32.u16 %0, fp8_pair;\n\t"
      "}\n"
      : "=r"(out)
      : "f"(a));
  return out;
}

SGL_DEVICE float nvfp4_compute_output_scale(uint32_t fp8_val, float global_scale) {
  float out;
  asm volatile(
      "{\n\t"
      ".reg .pred p_zero;\n\t"
      ".reg .b16 fp8_pair;\n\t"
      ".reg .b32 h2_32;\n\t"
      ".reg .b16 h_lo, h_hi;\n\t"
      ".reg .f32 scale_f32, rcp_gs, product, result;\n\t"
      "cvt.u16.u32 fp8_pair, %1;\n\t"
      "cvt.rn.f16x2.e4m3x2 h2_32, fp8_pair;\n\t"
      "mov.b32 {h_lo, h_hi}, h2_32;\n\t"
      "cvt.f32.f16 scale_f32, h_lo;\n\t"
      "rcp.approx.ftz.f32 rcp_gs, %2;\n\t"
      "mul.f32 product, scale_f32, rcp_gs;\n\t"
      "rcp.approx.ftz.f32 result, product;\n\t"
      "setp.eq.f32 p_zero, scale_f32, 0f00000000;\n\t"
      "selp.f32 %0, 0f00000000, result, p_zero;\n\t"
      "}\n"
      : "=f"(out)
      : "r"(fp8_val), "f"(global_scale));
  return out;
}

SGL_DEVICE uint32_t cvt_e2m1x8_f32(float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  uint32_t out;
  asm volatile(
      "{\n\t"
      ".reg .b8 b0, b1, b2, b3;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n\t"
      "mov.b32 %0, {b0, b1, b2, b3};\n\t"
      "}\n"
      : "=r"(out)
      : "f"(v0), "f"(v1), "f"(v2), "f"(v3), "f"(v4), "f"(v5), "f"(v6), "f"(v7));
  return out;
#else
  return 0u;
#endif
}

SGL_DEVICE void quantize_sf_block_bf16(
    const bf16_t* __restrict__ row_in,
    uint8_t* __restrict__ row_out_q,
    uint8_t* __restrict__ row_out_s,
    const uint32_t col_idx,
    const float global_scale) {
  const uint32_t elem_base = col_idx * kSfVecSize;
  const uint4 v0 = *reinterpret_cast<const uint4*>(row_in + elem_base);
  const uint4 v1 = *reinterpret_cast<const uint4*>(row_in + elem_base + 8);

  const __nv_bfloat162 h0 = *reinterpret_cast<const __nv_bfloat162*>(&v0.x);
  const __nv_bfloat162 h1 = *reinterpret_cast<const __nv_bfloat162*>(&v0.y);
  const __nv_bfloat162 h2 = *reinterpret_cast<const __nv_bfloat162*>(&v0.z);
  const __nv_bfloat162 h3 = *reinterpret_cast<const __nv_bfloat162*>(&v0.w);
  const __nv_bfloat162 h4 = *reinterpret_cast<const __nv_bfloat162*>(&v1.x);
  const __nv_bfloat162 h5 = *reinterpret_cast<const __nv_bfloat162*>(&v1.y);
  const __nv_bfloat162 h6 = *reinterpret_cast<const __nv_bfloat162*>(&v1.z);
  const __nv_bfloat162 h7 = *reinterpret_cast<const __nv_bfloat162*>(&v1.w);

  __nv_bfloat162 m01 = __hmax2(__habs2(h0), __habs2(h1));
  __nv_bfloat162 m23 = __hmax2(__habs2(h2), __habs2(h3));
  __nv_bfloat162 m45 = __hmax2(__habs2(h4), __habs2(h5));
  __nv_bfloat162 m67 = __hmax2(__habs2(h6), __habs2(h7));
  __nv_bfloat162 m = __hmax2(__hmax2(m01, m23), __hmax2(m45, m67));
  const float2 mf = __bfloat1622float2(m);
  const float block_max = fmaxf(mf.x, mf.y);

  float fp4_max_rcp;
  asm volatile("rcp.approx.ftz.f32 %0, 0f40C00000;" : "=f"(fp4_max_rcp));
  const float scale_float = global_scale * (block_max * fp4_max_rcp);
  const uint32_t scale_fp8_u32 = cvt_f32_to_e4m3(scale_float);
  const float output_scale = nvfp4_compute_output_scale(scale_fp8_u32, global_scale);

  const float2 f0 = __bfloat1622float2(h0);
  const float2 f1 = __bfloat1622float2(h1);
  const float2 f2 = __bfloat1622float2(h2);
  const float2 f3 = __bfloat1622float2(h3);
  const float2 f4 = __bfloat1622float2(h4);
  const float2 f5 = __bfloat1622float2(h5);
  const float2 f6 = __bfloat1622float2(h6);
  const float2 f7 = __bfloat1622float2(h7);

  const uint32_t packed_lo = cvt_e2m1x8_f32(
      f0.x * output_scale,
      f0.y * output_scale,
      f1.x * output_scale,
      f1.y * output_scale,
      f2.x * output_scale,
      f2.y * output_scale,
      f3.x * output_scale,
      f3.y * output_scale);
  const uint32_t packed_hi = cvt_e2m1x8_f32(
      f4.x * output_scale,
      f4.y * output_scale,
      f5.x * output_scale,
      f5.y * output_scale,
      f6.x * output_scale,
      f6.y * output_scale,
      f7.x * output_scale,
      f7.y * output_scale);

  const uint64_t packed64 = (static_cast<uint64_t>(packed_hi) << 32) | static_cast<uint64_t>(packed_lo);
  row_out_s[col_idx] = static_cast<uint8_t>(scale_fp8_u32 & 0xFFu);
  *reinterpret_cast<uint64_t*>(row_out_q + col_idx * (kSfVecSize / 2)) = packed64;
}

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
__global__ __launch_bounds__(kBlockSize) void sigmoid_topk_nvfp4_quant_kernel(const __grid_constant__ Params params) {
  const uint32_t num_route_ctas = div_ceil(params.quant.num_tokens, kTokensPerCta);
  if (blockIdx.x >= num_route_ctas) {
    PDLWaitPrimary<kUsePDL>();
    const uint32_t q_block = blockIdx.x - num_route_ctas;
    const uint32_t sf_idx = q_block * kBlockSize + threadIdx.x;
    if (sf_idx < params.quant.total_sf_blocks) {
      const float global_scale = params.quant.global_scale[0];
      const uint32_t sf_per_row = params.quant.num_sf_blocks_per_row;
      const uint32_t row_idx = sf_idx / sf_per_row;
      const uint32_t col_idx = sf_idx % sf_per_row;
      const bf16_t* row_in = params.quant.x + static_cast<int64_t>(row_idx) * params.quant.x_stride;
      uint8_t* row_out_q =
          params.quant.out_q + static_cast<int64_t>(row_idx) * (static_cast<int64_t>(sf_per_row) * (kSfVecSize / 2));
      uint8_t* row_out_s = params.quant.out_s + static_cast<int64_t>(row_idx) * sf_per_row;
      quantize_sf_block_bf16(row_in, row_out_q, row_out_s, col_idx, global_scale);
    }
    PDLTriggerSecondary<kUsePDL>();
    return;
  }
  const uint32_t token = blockIdx.x * kTokensPerCta + threadIdx.x / kWarpThreads;
  if (token >= params.quant.num_tokens) return;
  PDLWaitPrimary<kUsePDL>();
  route_token<TScore>(params.route, token, threadIdx.x % kWarpThreads);
  PDLTriggerSecondary<kUsePDL>();
}

}  // namespace device::sigmoid_topk_nvfp4_quant

template <bool kUsePDL>
struct SigmoidTopkNvfp4QuantKernel {
  static void
  run(const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView bias,
      const tvm::ffi::TensorView out_w,
      const tvm::ffi::TensorView out_i,
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView global_scale,
      const tvm::ffi::TensorView out_q,
      const tvm::ffi::TensorView out_s,
      double routed_scaling_factor,
      bool renormalize,
      bool apply_scale) {
    using namespace host;
    namespace dev = device::sigmoid_topk_nvfp4_quant;

    auto M_ = SymbolicSize{"num_tokens"};
    auto H_ = SymbolicSize{"hidden_size"};
    auto x_s0 = SymbolicSize{"x_stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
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
    TensorMatcher({M_, H_})
        .with_dtype<bf16_t>()
        .with_strides({x_s0, 1})
        .with_device(device)
        .ensure_alignment(16)
        .verify(x);
    TensorMatcher({1}).with_dtype<fp32_t>().with_strides({1}).with_device(device).verify(global_scale);

    const int64_t M_raw = M_.unwrap();
    const int64_t H_raw = H_.unwrap();
    constexpr int64_t kMaxUint32 = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
    constexpr int64_t kMaxTotalSfBlocks = kMaxUint32 - static_cast<int64_t>(dev::kBlockSize - 1);
    RuntimeCheck(
        M_raw >= 0 && M_raw <= kMaxUint32 - static_cast<int64_t>(dev::kTokensPerCta - 1),
        "sigmoid_topk_nvfp4_quant: num_tokens exceeds uint32 launch range");
    RuntimeCheck(
        H_raw > 0 && H_raw <= kMaxUint32 && H_raw % dev::kSfVecSize == 0,
        "sigmoid_topk_nvfp4_quant: H must be a positive multiple of 16 within uint32 range");
    RuntimeCheck((x_s0.unwrap() * 2) % 16 == 0, "sigmoid_topk_nvfp4_quant: x row stride must be 16-byte aligned");
    const int64_t sf_per_row_64 = H_raw / dev::kSfVecSize;
    RuntimeCheck(
        M_raw == 0 || sf_per_row_64 <= kMaxTotalSfBlocks / M_raw,
        "sigmoid_topk_nvfp4_quant: total_sf_blocks exceeds uint32 grid/index range");
    const uint32_t M = static_cast<uint32_t>(M_raw);
    const uint32_t sf_per_row = static_cast<uint32_t>(sf_per_row_64);
    TensorMatcher({M_, H_raw / 2})
        .with_dtype<uint8_t>()
        .with_strides({H_raw / 2, 1})
        .with_device(device)
        .ensure_alignment(8)
        .verify(out_q);
    TensorMatcher({M_, sf_per_row_64})
        .with_dtype<uint8_t>()
        .with_strides({sf_per_row_64, 1})
        .with_device(device)
        .verify(out_s);

    if (M == 0) return;
    const int64_t num_route_ctas_64 = (M_raw + static_cast<int64_t>(dev::kTokensPerCta) - 1) / dev::kTokensPerCta;
    const int64_t total_sf_blocks_64 = M_raw * sf_per_row_64;
    const int64_t num_quant_ctas_64 =
        (total_sf_blocks_64 + static_cast<int64_t>(dev::kBlockSize) - 1) / dev::kBlockSize;
    RuntimeCheck(
        num_route_ctas_64 + num_quant_ctas_64 <= kMaxUint32,
        "sigmoid_topk_nvfp4_quant: grid size exceeds uint32 launch range");
    const uint32_t total_sf_blocks = static_cast<uint32_t>(total_sf_blocks_64);
    const uint32_t num_route_ctas = static_cast<uint32_t>(num_route_ctas_64);
    const uint32_t num_quant_ctas = static_cast<uint32_t>(num_quant_ctas_64);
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
        .quant =
            {.x = static_cast<const bf16_t*>(x.data_ptr()),
             .global_scale = static_cast<const float*>(global_scale.data_ptr()),
             .out_q = static_cast<uint8_t*>(out_q.data_ptr()),
             .out_s = static_cast<uint8_t*>(out_s.data_ptr()),
             .x_stride = x_s0.unwrap(),
             .num_tokens = M,
             .num_sf_blocks_per_row = sf_per_row,
             .total_sf_blocks = total_sf_blocks},
    };
    const auto kernel = score_dtype.is_type<fp32_t>() ? dev::sigmoid_topk_nvfp4_quant_kernel<kUsePDL, fp32_t>
                                                      : dev::sigmoid_topk_nvfp4_quant_kernel<kUsePDL, bf16_t>;
    LaunchKernel(num_route_ctas + num_quant_ctas, dev::kBlockSize, device.unwrap())
        .config({.use_pdl = kUsePDL})(kernel, params);
  }
};

}  // namespace sglang
