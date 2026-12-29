// MegaMoE decode front in one launch: the sigmoid + bias top-k of the router
// logits and the NVFP4 staging of the hidden row, both written straight into
// DeepGEMM's MegaMoE symmetric buffer (`x`, `x_sf`, `x_scales`, `topk_idx`,
// `topk_weights`).
//
// It replaces `route_warp` + `mask_topk_ids` + `deep_gemm.mega_moe_pre_dispatch`
// (nvfp4) with the same bytes:
//   - an extra warp of each token's CTA runs `route_warp_token`, the routing body of
//     `route_warp_kernel`, so ids, slot order and weights are bit-identical;
//     padded rows keep their weights and get id -1, as `mask_topk_ids` leaves
//     them;
//   - every thread runs the pre-dispatch quantizer: 8 bf16 per thread, 16-wide
//     groups (2 threads), UE4M3 group scales over a per-token fp32 outer scale.
//     same expressions, IEEE division and reciprocal as the pre-dispatch build
//     (checked byte for byte; this TU has no fast-math, which route_warp needs);
//   - trailing CTAs fill topk rows [num_tokens, pad_rows) with (-1, 0).

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/distributed/ptx.cuh>

#include <tvm/ffi/container/tensor.h>

#include "route_warp.cuh"
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace sglang {

namespace moe::megamoe_stage {

struct StageParams {
  const bf16_t* __restrict__ x;                // [T, H], row stride `x_stride`
  uint32_t* __restrict__ buf_x;                // [P, H / 2] bytes: e2m1 pairs, low nibble = even column
  uint8_t* __restrict__ buf_x_sf;              // [P, H / 16] UE4M3 group scales
  float* __restrict__ buf_x_scales;            // [P] per-token outer scale
  int64_t* __restrict__ buf_topk_idx;          // [P, K]
  float* __restrict__ buf_topk_weights;        // [P, K]
  const int32_t* __restrict__ num_non_padded;  // optional device scalar
  int64_t x_stride;
  uint32_t num_tokens;
  uint32_t pad_rows;  // topk rows to fill with (-1, 0) past num_tokens
};

// E2M1 code of v, rounding at the midpoints with ties to the even code.
SGL_DEVICE uint32_t e2m1_code(float v) {
  const float ax = fminf(fabsf(v), 6.0f);
  uint32_t code =
      (ax > 0.25f) + (ax >= 0.75f) + (ax > 1.25f) + (ax >= 1.75f) + (ax > 2.5f) + (ax >= 3.5f) + (ax > 5.0f);
  if (v < 0.0f && code != 0u) code |= 0x8u;
  return code;
}

template <uint32_t kWidth>
SGL_DEVICE float xor_max(float v) {
#pragma unroll
  for (uint32_t off = kWidth / 2; off > 0; off /= 2) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
}

// Quant threads: 8 bf16 (one 16 B load) each. One more warp routes beside them.
// is_supported() in ops/moe/megamoe_route_stage.py bounds the hidden size with
// the same three numbers (HIDDEN_PER_THREAD, ROUTE_THREADS, MAX_BLOCK_THREADS).
inline constexpr uint32_t kHiddenPerThread = 8;
inline constexpr uint32_t kRouteThreads = 32;
inline constexpr uint32_t kMaxBlockThreads = 1024;
template <uint32_t kHidden>
inline constexpr uint32_t kQuantThreads = kHidden / kHiddenPerThread;
template <uint32_t kHidden>
inline constexpr uint32_t kBlockThreads = kQuantThreads<kHidden> + kRouteThreads;

template <uint32_t E, uint32_t K, uint32_t kHidden, bool kUsePDL>
__global__ __launch_bounds__(kBlockThreads<kHidden>) void megamoe_route_stage_kernel(
    const __grid_constant__ route_warp::Params rp, const __grid_constant__ StageParams sp) {
  using namespace device;
  constexpr uint32_t kThreads = kQuantThreads<kHidden>;
  constexpr uint32_t kNumWarps = kThreads / 32;  // quant warps
  constexpr uint32_t kNumGroups = kHidden / 16;
  constexpr uint32_t kPitch = route_warp::smem_pitch(E / 32);
  static_assert(kHidden % 256 == 0 && kBlockThreads<kHidden> <= kMaxBlockThreads && K <= 32);
  __shared__ float s_val[32 * kPitch];
  __shared__ uint32_t s_key[32 * kPitch];
  __shared__ float s_max[kNumWarps];

  const uint32_t tid = threadIdx.x;
  const uint32_t lane_id = tid % 32;
  const uint32_t warp_id = tid / 32;

  // Before any store too: the previous layer's MegaMoE kernel reads these buffer rows.
  PDLWaitPrimary<kUsePDL>();
  if (blockIdx.x >= sp.num_tokens) {
    const uint64_t slot = static_cast<uint64_t>(sp.num_tokens) * K +
                          static_cast<uint64_t>(blockIdx.x - sp.num_tokens) * kBlockThreads<kHidden> + tid;
    if (slot < static_cast<uint64_t>(sp.pad_rows) * K) {
      sp.buf_topk_idx[slot] = -1;
      sp.buf_topk_weights[slot] = 0.0f;
    }
    return;
  }
  const uint32_t token = blockIdx.x;

  if (warp_id == kNumWarps) {
    // The routing warp: overlaps the quant warps, takes no part in their barrier.
    const auto [expert, w] =
        route_warp::route_warp_token<E, K, 1, 1, route_warp::Scoring::SIGMOID, fp32_t, fp32_t, true, false>(
            rp, static_cast<const fp32_t*>(rp.bias), token, lane_id, s_val, s_key);
    if (lane_id < K) {
      const int32_t* num_non_padded = sp.num_non_padded;
      const bool padded = num_non_padded != nullptr && token >= static_cast<uint32_t>(*assume_global(num_non_padded));
      const uint64_t off = static_cast<uint64_t>(token) * K + lane_id;
      sp.buf_topk_idx[off] = padded ? -1 : static_cast<int64_t>(expert);
      sp.buf_topk_weights[off] = w;
    }
    return;
  }

  // ---- NVFP4: x ~= e2m1 * ue4m3(group scale) * pts, pts = row_absmax / (448 * 6) ----
  // An explicit ld.global: after the PDL wait's memory clobber a load through a
  // `__grid_constant__` pointer field is lowered to a generic LD.E, even from a local
  // copy made before the wait. The inline PTX keeps the 128-bit LDG by construction.
  uint4 in_bits;
  device::ptx::ld_global_16B(in_bits, sp.x + static_cast<int64_t>(token) * sp.x_stride, tid);
  const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&in_bits);
  float vals[8];
  float group_max = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(pairs[i]);
    vals[2 * i] = f.x;
    vals[2 * i + 1] = f.y;
    group_max = fmaxf(group_max, fmaxf(fabsf(f.x), fabsf(f.y)));
  }
  group_max = xor_max<2>(group_max);  // a 16-wide group is a thread pair

  const float warp_max = xor_max<32>(group_max);
  if (lane_id == 0) s_max[warp_id] = warp_max;
  asm volatile("bar.sync 1, %0;" ::"r"(kThreads) : "memory");  // the quant warps only
  const float row_max = fmaxf(xor_max<32>(lane_id < kNumWarps ? s_max[lane_id] : 0.0f), 1e-4f);

  const float pts = row_max / (448.0f * 6.0f);
  const __nv_fp8_storage_t sf = __nv_cvt_float_to_fp8(group_max / (6.0f * pts), __NV_SATFINITE, __NV_E4M3);
  const __half_raw sf_half = __nv_cvt_fp8_to_halfraw(sf, __NV_E4M3);
  const float sf_dec = __half2float(*reinterpret_cast<const __half*>(&sf_half));
  const float inv_scale = sf_dec > 0.0f ? 1.0f / (sf_dec * pts) : 0.0f;

  uint32_t packed = 0;
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t lo = e2m1_code(vals[2 * i] * inv_scale);
    const uint32_t hi = e2m1_code(vals[2 * i + 1] * inv_scale);
    packed |= (lo | (hi << 4)) << (8 * i);
  }
  sp.buf_x[static_cast<uint64_t>(token) * (kHidden / 8) + tid] = packed;
  if (tid % 2 == 0) sp.buf_x_sf[static_cast<uint64_t>(token) * kNumGroups + tid / 2] = static_cast<uint8_t>(sf);
  if (tid == 0) sp.buf_x_scales[token] = pts;
}

template <uint32_t E, uint32_t K, uint32_t kHidden, bool kUsePDL>
struct RouteStageKernel {
  static void
  run(const tvm::ffi::TensorView logits,
      const tvm::ffi::TensorView bias,
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView buf_x,
      const tvm::ffi::TensorView buf_x_sf,
      const tvm::ffi::TensorView buf_x_scales,
      const tvm::ffi::TensorView buf_topk_idx,
      const tvm::ffi::TensorView buf_topk_weights,
      const tvm::ffi::Optional<tvm::ffi::TensorView> num_non_padded,
      const int64_t pad_rows,
      const float routed_scaling_factor,
      const bool renormalize,
      const bool apply_scale) {
    using namespace host;
    auto T_ = SymbolicSize{"num_tokens"};
    auto P_ = SymbolicSize{"buffer_rows"};
    auto device_sym = SymbolicDevice{};
    device_sym.set_options<kDLCUDA>();
    constexpr uint32_t kLaneBytes = route_warp::kVecSize<fp32_t, E / 32> * sizeof(fp32_t);
    TensorMatcher({T_, E})  //
        .with_strides({-1, 1})
        .with_dtype<fp32_t>()
        .with_device(device_sym)
        .ensure_alignment(kLaneBytes)
        .verify(logits);
    TensorMatcher({E})  //
        .with_dtype<fp32_t>()
        .with_device(device_sym)
        .ensure_alignment(kLaneBytes)
        .verify(bias);
    TensorMatcher({T_, kHidden})  //
        .with_strides({-1, 1})
        .with_dtype<bf16_t>()
        .with_device(device_sym)
        .ensure_alignment(16)
        .verify(x);
    TensorMatcher({P_, kHidden / 2})  //
        .with_strides({kHidden / 2, 1})
        .with_dtype<uint8_t>()
        .with_device(device_sym)
        .ensure_alignment(sizeof(uint32_t))
        .verify(buf_x);
    TensorMatcher({P_, kHidden / 16})  //
        .with_strides({kHidden / 16, 1})
        .with_dtype<uint8_t>()
        .with_device(device_sym)
        .verify(buf_x_sf);
    TensorMatcher({P_})  //
        .with_dtype<fp32_t>()
        .with_device(device_sym)
        .verify(buf_x_scales);
    TensorMatcher({P_, K})  //
        .with_strides({K, 1})
        .with_dtype<int64_t>()
        .with_device(device_sym)
        .verify(buf_topk_idx);
    TensorMatcher({P_, K})  //
        .with_strides({K, 1})
        .with_dtype<fp32_t>()
        .with_device(device_sym)
        .verify(buf_topk_weights);
    const auto num_tokens = T_.unwrap();
    const auto buffer_rows = P_.unwrap();
    CHECK_HOST(num_tokens <= pad_rows && pad_rows <= buffer_rows)
        << num_tokens << ' ' << pad_rows << ' ' << buffer_rows;

    auto rp = route_warp::Params{};
    rp.logits = logits.data_ptr();
    rp.bias = bias.data_ptr();
    rp.logits_stride = logits.stride(0);
    rp.num_tokens = static_cast<uint32_t>(num_tokens);
    rp.num_shared = 0;
    rp.scale = routed_scaling_factor;
    rp.shared_weight = 1.0f;
    rp.renorm_eps = 0.0f;
    rp.renormalize = renormalize;
    rp.apply_scale = apply_scale;

    auto sp = StageParams{};
    sp.x = static_cast<const bf16_t*>(x.data_ptr());
    sp.buf_x = static_cast<uint32_t*>(buf_x.data_ptr());
    sp.buf_x_sf = static_cast<uint8_t*>(buf_x_sf.data_ptr());
    sp.buf_x_scales = static_cast<float*>(buf_x_scales.data_ptr());
    sp.buf_topk_idx = static_cast<int64_t*>(buf_topk_idx.data_ptr());
    sp.buf_topk_weights = static_cast<float*>(buf_topk_weights.data_ptr());
    if (num_non_padded.has_value()) {
      const auto& n = num_non_padded.value();
      CHECK_HOST(is_type<int32_t>(n.dtype()) && n.numel() == 1);
      device_sym.verify(n.device());
      sp.num_non_padded = static_cast<const int32_t*>(n.data_ptr());
    }
    sp.x_stride = x.stride(0);
    sp.num_tokens = static_cast<uint32_t>(num_tokens);
    sp.pad_rows = static_cast<uint32_t>(pad_rows);

    constexpr uint32_t kThreads = kBlockThreads<kHidden>;
    const auto num_pad_ctas = div_ceil((pad_rows - num_tokens) * K, kThreads);
    const auto num_blocks = num_tokens + num_pad_ctas;
    if (num_blocks == 0) return;
    LaunchKernel(static_cast<uint32_t>(num_blocks), kThreads, device_sym.unwrap())
        .enable_pdl(kUsePDL)(megamoe_route_stage_kernel<E, K, kHidden, kUsePDL>, rp, sp);
  }
};

}  // namespace moe::megamoe_stage

}  // namespace sglang
