// Bit-exact fused MLA Q/KV preparation kernels for SM90+ (Hopper & Blackwell):
//   1. fused_mla_qka_rmsnorm_kernel<kQDim, kUsePDL>: fuses q_a_layernorm(1024 or 1536) +
//      kv_a_layernorm(512) into 1 launch (2 warps/token, 4 tokens/CTA, 16B on SM90 / 32B on SM100+).
//   2. fused_mla_rope64_kv512_qpad_kernel<kUsePDL>: fuses non-NeoX RoPE(64) +
//      set_mla_kv_buffer(512, 64) + concat_mla_absorb_q(512, 64) into pre-zeroed
//      q_padded[:, :H, :] in 1 launch (0-ULP bit-identical).
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include "../elementwise/rope.cuh"
#include <algorithm>
#include <cstdint>

namespace sglang {

struct FusedMlaQKANormParams {
  const bf16_t* __restrict__ q_in;
  const bf16_t* __restrict__ k_in;
  const bf16_t* __restrict__ q_weight;
  const bf16_t* __restrict__ k_weight;
  bf16_t* __restrict__ q_out;
  bf16_t* __restrict__ k_out;
  int64_t q_in_stride;
  int64_t k_in_stride;
  uint32_t num_tokens;
  float q_eps;
  float k_eps;
};

template <uint32_t kQDim, bool kUsePDL>
__global__
__launch_bounds__(256) void fused_mla_qka_rmsnorm_kernel(const FusedMlaQKANormParams __grid_constant__ params) {
  using namespace device;
  using T2 = packed_t<bf16_t>;
  constexpr uint32_t kVecBytes = kMaxVecBytes;  // 16B on SM90, 32B on SM100+
  constexpr uint32_t kPacks = kVecBytes / sizeof(T2);
  constexpr uint32_t kElemsPerStep = kWarpThreads * (kVecBytes / sizeof(bf16_t));
  static_assert(kQDim % kElemsPerStep == 0, "kQDim must be divisible by warp vector step");
  static_assert(512u % kElemsPerStep == 0, "kKDim=512 must be divisible by warp vector step");
  constexpr uint32_t kQSteps = kQDim / kElemsPerStep;
  constexpr uint32_t kKSteps = 512u / kElemsPerStep;
  using vec_t = AlignedVector<T2, kPacks>;
  constexpr bool kMixedFMA = SGL_ARCH_BLACKWELL_OR_GREATER;

  const uint32_t lane = threadIdx.x % kWarpThreads;
  const uint32_t warp_in_cta = threadIdx.x / kWarpThreads;
  const uint32_t is_k = warp_in_cta & 1u;
  const uint32_t row = blockIdx.x * 4u + (warp_in_cta >> 1);
  if (row >= params.num_tokens) return;

  if (!is_k) {
    vec_t w[kQSteps];
#pragma unroll
    for (uint32_t s = 0; s < kQSteps; ++s) {
      w[s].load(params.q_weight, s * kWarpThreads + lane);
    }

    PDLWaitPrimary<kUsePDL>();

    const auto in_ptr = assume_global(params.q_in + static_cast<int64_t>(row) * params.q_in_stride);
    vec_t x[kQSteps];
#pragma unroll
    for (uint32_t s = 0; s < kQSteps; ++s) {
      x[s].load(in_ptr, s * kWarpThreads + lane);
    }

    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
    for (uint32_t s = 0; s < kQSteps; ++s) {
#pragma unroll
      for (uint32_t j = 0; j < kPacks; ++j) {
        if constexpr (kMixedFMA) {
          const auto& e = unpack(x[s][j]);
          acc0 = math::fma_f32_bf16(e[0], e[0], acc0);
          acc1 = math::fma_f32_bf16(e[1], e[1], acc1);
        } else {
          const auto v = cast<fp32x2_t>(x[s][j]);
          acc0 = fmaf(v.x, v.x, acc0);
          acc1 = fmaf(v.y, v.y, acc1);
        }
      }
    }
    const float sum = warp::reduce_sum<32>(acc0 + acc1);
    const float r = math::rsqrt(sum * (1.0f / static_cast<float>(kQDim)) + params.q_eps);

    const auto out_ptr = assume_global(params.q_out + static_cast<int64_t>(row) * kQDim);
#pragma unroll
    for (uint32_t s = 0; s < kQSteps; ++s) {
      vec_t out_v;
#pragma unroll
      for (uint32_t j = 0; j < kPacks; ++j) {
        if constexpr (kMixedFMA) {
          const auto& e0 = unpack(x[s][j]);
          const auto& g0 = unpack(w[s][j]);
          out_v[j] = cast<T2>(
              fp32x2_t{math::fma_f32_bf16(e0[0], g0[0], -0.0f) * r, math::fma_f32_bf16(e0[1], g0[1], -0.0f) * r});
        } else {
          const auto v0 = cast<fp32x2_t>(x[s][j]);
          const auto gw0 = cast<fp32x2_t>(w[s][j]);
          out_v[j] = cast<T2>(fp32x2_t{v0.x * gw0.x * r, v0.y * gw0.y * r});
        }
      }
      out_v.store(out_ptr, s * kWarpThreads + lane);
    }
  } else {
    vec_t w[kKSteps];
#pragma unroll
    for (uint32_t s = 0; s < kKSteps; ++s) {
      w[s].load(params.k_weight, s * kWarpThreads + lane);
    }

    PDLWaitPrimary<kUsePDL>();

    const auto in_ptr = assume_global(params.k_in + static_cast<int64_t>(row) * params.k_in_stride);
    vec_t x[kKSteps];
#pragma unroll
    for (uint32_t s = 0; s < kKSteps; ++s) {
      x[s].load(in_ptr, s * kWarpThreads + lane);
    }

    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
    for (uint32_t s = 0; s < kKSteps; ++s) {
#pragma unroll
      for (uint32_t j = 0; j < kPacks; ++j) {
        if constexpr (kMixedFMA) {
          const auto& e = unpack(x[s][j]);
          acc0 = math::fma_f32_bf16(e[0], e[0], acc0);
          acc1 = math::fma_f32_bf16(e[1], e[1], acc1);
        } else {
          const auto v = cast<fp32x2_t>(x[s][j]);
          acc0 = fmaf(v.x, v.x, acc0);
          acc1 = fmaf(v.y, v.y, acc1);
        }
      }
    }
    const float sum = warp::reduce_sum<32>(acc0 + acc1);
    const float r = math::rsqrt(sum * (1.0f / 512.0f) + params.k_eps);

    const auto out_ptr = assume_global(params.k_out + static_cast<int64_t>(row) * 512);
#pragma unroll
    for (uint32_t s = 0; s < kKSteps; ++s) {
      vec_t out_v;
#pragma unroll
      for (uint32_t j = 0; j < kPacks; ++j) {
        if constexpr (kMixedFMA) {
          const auto& e0 = unpack(x[s][j]);
          const auto& g0 = unpack(w[s][j]);
          out_v[j] = cast<T2>(
              fp32x2_t{math::fma_f32_bf16(e0[0], g0[0], -0.0f) * r, math::fma_f32_bf16(e0[1], g0[1], -0.0f) * r});
        } else {
          const auto v0 = cast<fp32x2_t>(x[s][j]);
          const auto gw0 = cast<fp32x2_t>(w[s][j]);
          out_v[j] = cast<T2>(fp32x2_t{v0.x * gw0.x * r, v0.y * gw0.y * r});
        }
      }
      out_v.store(out_ptr, s * kWarpThreads + lane);
    }
  }
  PDLTriggerSecondary<kUsePDL>();
}

struct FusedMlaRopeKVQPadParams {
  const bf16_t* __restrict__ q_nope;
  bf16_t* __restrict__ q_pe;
  const bf16_t* __restrict__ k_nope;
  bf16_t* __restrict__ k_pe;
  const float* __restrict__ cos_sin_cache;
  const void* __restrict__ positions;
  const void* __restrict__ out_loc;
  bf16_t* __restrict__ q_out;
  void* __restrict__ kv_buffer;
  int64_t q_nope_s0;
  int64_t q_nope_s1;
  int64_t q_pe_s0;
  int64_t q_pe_s1;
  int64_t k_nope_s0;
  int64_t k_pe_s0;
  int64_t q_out_s0;
  int64_t q_out_s1;
  int64_t stride_kv_bytes;
  int64_t stride_page_bytes;
  int64_t page_size;
  int64_t reserved_skip_index;
  int64_t max_cos_sin_pos;
  int64_t max_kv_slots;
  uint32_t num_tokens;
  uint32_t num_q_heads;
  uint32_t pos_is_i32;
  uint32_t loc_is_i32;
};

template <bool kUsePDL>
__global__ __launch_bounds__(256) void fused_mla_rope64_kv512_qpad_kernel(
    const FusedMlaRopeKVQPadParams __grid_constant__ params) {
  using namespace device;
  using enum warp::LoadStorePattern::type;
  constexpr int64_t kNopeDim = 512;
  constexpr int64_t kRopeDim = 64;
  constexpr int64_t kNopeBytes = kNopeDim * sizeof(bf16_t);
  constexpr int64_t kCosSinStride = kRopeDim;  // floats

  const uint32_t flat_warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / kWarpThreads;
  const uint32_t heads_plus_k = params.num_q_heads + 1u;
  const uint32_t total_warps = params.num_tokens * heads_plus_k;
  if (flat_warp_id >= total_warps) return;

  const uint32_t lane_id = threadIdx.x % kWarpThreads;
  const int64_t token_id = flat_warp_id / heads_plus_k;
  const uint32_t head_id = flat_warp_id % heads_plus_k;

  PDLWaitPrimary<kUsePDL>();

  const int64_t raw_pos = params.pos_is_i32
                              ? static_cast<int64_t>(static_cast<const int32_t*>(params.positions)[token_id])
                              : static_cast<const int64_t*>(params.positions)[token_id];
  const int64_t pos = (raw_pos >= 0 && raw_pos < params.max_cos_sin_pos) ? raw_pos : 0;
  const float* cos_ptr = params.cos_sin_cache + pos * kCosSinStride;
  const float* sin_ptr = cos_ptr + (kRopeDim / 2);

  if (head_id < params.num_q_heads) {
    bf16_t* q_dst_row = params.q_out + token_id * params.q_out_s0 + head_id * params.q_out_s1;
    bf16_t* q_pe_row = params.q_pe + token_id * params.q_pe_s0 + head_id * params.q_pe_s1;
    // Rotate RoPE BEFORE warp::load_bytes<1024> so NVCC keeps identical FMA/register order to rope.cuh.
    if (lane_id < 8u) {
      rope_rotate_head<bf16_t, false, kRopeDim, 4>(q_pe_row, cos_ptr, sin_ptr, lane_id, q_dst_row + kNopeDim);
    }
    const auto nope_val = warp::load_bytes<kNopeBytes, WARP_UNIFORM_16B>(
        params.q_nope + token_id * params.q_nope_s0 + head_id * params.q_nope_s1);
    PDLTriggerSecondary<kUsePDL>();
    warp::store_bytes<kNopeBytes, WARP_UNIFORM_16B>(q_dst_row, nope_val);
  } else {
    const int64_t loc = params.loc_is_i32 ? static_cast<int64_t>(static_cast<const int32_t*>(params.out_loc)[token_id])
                                          : static_cast<const int64_t*>(params.out_loc)[token_id];
    const bool valid_loc = (loc >= 0 && loc != params.reserved_skip_index && loc < params.max_kv_slots);
    void* kv_dst_nope = nullptr;
    void* kv_dst_rope = nullptr;
    if (valid_loc) {
      const int64_t row_off = params.page_size == 1 ? params.stride_kv_bytes * loc
                                                    : params.stride_page_bytes * (loc / params.page_size) +
                                                          params.stride_kv_bytes * (loc % params.page_size);
      kv_dst_nope = pointer::offset(params.kv_buffer, row_off);
      kv_dst_rope = pointer::offset(kv_dst_nope, kNopeBytes);
    }
    bf16_t* k_pe_row = params.k_pe + token_id * params.k_pe_s0;
    if (lane_id < 8u) {
      rope_rotate_head<bf16_t, false, kRopeDim, 4>(k_pe_row, cos_ptr, sin_ptr, lane_id, kv_dst_rope);
    }
    if (valid_loc) {
      const auto k_val = warp::load_bytes<kNopeBytes, WARP_UNIFORM_16B>(params.k_nope + token_id * params.k_nope_s0);
      PDLTriggerSecondary<kUsePDL>();
      warp::store_bytes<kNopeBytes, WARP_UNIFORM_16B>(kv_dst_nope, k_val);
    } else {
      PDLTriggerSecondary<kUsePDL>();
    }
  }
}

template <bool kUsePDL>
struct MlaFusedPrepKernel {
  static void run_qka_norm(
      const tvm::ffi::TensorView q_in,
      const tvm::ffi::TensorView k_in,
      const tvm::ffi::TensorView q_weight,
      const tvm::ffi::TensorView k_weight,
      const tvm::ffi::TensorView q_out,
      const tvm::ffi::TensorView k_out,
      float q_eps,
      float k_eps) {
    using namespace host;
    const auto num_tokens = static_cast<uint32_t>(q_in.size(0));
    if (num_tokens == 0) return;
    FusedMlaQKANormParams params{
        .q_in = static_cast<const bf16_t*>(q_in.data_ptr()),
        .k_in = static_cast<const bf16_t*>(k_in.data_ptr()),
        .q_weight = static_cast<const bf16_t*>(q_weight.data_ptr()),
        .k_weight = static_cast<const bf16_t*>(k_weight.data_ptr()),
        .q_out = static_cast<bf16_t*>(q_out.data_ptr()),
        .k_out = static_cast<bf16_t*>(k_out.data_ptr()),
        .q_in_stride = q_in.stride(0),
        .k_in_stride = k_in.stride(0),
        .num_tokens = num_tokens,
        .q_eps = q_eps,
        .k_eps = k_eps,
    };
    const auto q_dim = q_in.size(1);
    RuntimeCheck(k_in.size(1) == 512, "Unsupported k_dim for fused_mla_qka_rmsnorm: ", k_in.size(1));
    if (q_dim == 1024) {
      LaunchKernel(div_ceil(num_tokens, 4u), 256, q_in.device())
          .enable_pdl(kUsePDL)(fused_mla_qka_rmsnorm_kernel<1024, kUsePDL>, params);
    } else if (q_dim == 1536) {
      LaunchKernel(div_ceil(num_tokens, 4u), 256, q_in.device())
          .enable_pdl(kUsePDL)(fused_mla_qka_rmsnorm_kernel<1536, kUsePDL>, params);
    } else {
      RuntimeCheck(false, "Unsupported q_dim for fused_mla_qka_rmsnorm: ", q_dim);
    }
  }

  static void run_rope_kv_qpad(
      const tvm::ffi::TensorView q_nope,
      const tvm::ffi::TensorView q_pe,
      const tvm::ffi::TensorView k_nope,
      const tvm::ffi::TensorView k_pe,
      const tvm::ffi::TensorView cos_sin_cache,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView out_loc,
      const tvm::ffi::TensorView q_out,
      const tvm::ffi::TensorView kv_buffer,
      int64_t page_size,
      int64_t row_stride,
      int64_t reserved_skip_index) {
    using namespace host;
    const auto num_tokens = static_cast<uint32_t>(q_nope.size(0));
    if (num_tokens == 0) return;
    const auto num_q_heads = static_cast<uint32_t>(q_nope.size(1));
    const int64_t dtype_size = sizeof(bf16_t);
    const int64_t stride_kv_bytes = (page_size == 1 ? kv_buffer.stride(0) : row_stride) * dtype_size;
    const int64_t stride_page_bytes = page_size == 1 ? 0 : kv_buffer.stride(0) * dtype_size;
    const uint32_t pos_is_i32 = is_type<int32_t>(positions.dtype()) ? 1u : 0u;
    const uint32_t loc_is_i32 = is_type<int32_t>(out_loc.dtype()) ? 1u : 0u;

    const int64_t max_cos_sin_pos = cos_sin_cache.size(0);
    const int64_t max_kv_slots = kv_buffer.size(0) * page_size;

    FusedMlaRopeKVQPadParams params{
        .q_nope = static_cast<const bf16_t*>(q_nope.data_ptr()),
        .q_pe = static_cast<bf16_t*>(q_pe.data_ptr()),
        .k_nope = static_cast<const bf16_t*>(k_nope.data_ptr()),
        .k_pe = static_cast<bf16_t*>(k_pe.data_ptr()),
        .cos_sin_cache = static_cast<const float*>(cos_sin_cache.data_ptr()),
        .positions = positions.data_ptr(),
        .out_loc = out_loc.data_ptr(),
        .q_out = static_cast<bf16_t*>(q_out.data_ptr()),
        .kv_buffer = kv_buffer.data_ptr(),
        .q_nope_s0 = q_nope.stride(0),
        .q_nope_s1 = q_nope.stride(1),
        .q_pe_s0 = q_pe.stride(0),
        .q_pe_s1 = q_pe.stride(1),
        .k_nope_s0 = k_nope.stride(0),
        .k_pe_s0 = k_pe.stride(0),
        .q_out_s0 = q_out.stride(0),
        .q_out_s1 = q_out.stride(1),
        .stride_kv_bytes = stride_kv_bytes,
        .stride_page_bytes = stride_page_bytes,
        .page_size = page_size,
        .reserved_skip_index = reserved_skip_index,
        .max_cos_sin_pos = max_cos_sin_pos,
        .max_kv_slots = max_kv_slots,
        .num_tokens = num_tokens,
        .num_q_heads = num_q_heads,
        .pos_is_i32 = pos_is_i32,
        .loc_is_i32 = loc_is_i32,
    };
    const uint32_t total_warps = num_tokens * (num_q_heads + 1u);
    LaunchKernel(div_ceil(total_warps, 8u), 256, q_nope.device())
        .enable_pdl(kUsePDL)(fused_mla_rope64_kv512_qpad_kernel<kUsePDL>, params);
  }
};

}  // namespace sglang
