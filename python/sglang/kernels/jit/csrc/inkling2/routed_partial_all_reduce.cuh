// SPDX-License-Identifier: Apache-2.0
// Fused Inkling-2 EP routed_partial + Lamport push all-reduce -> BF16 output.
//
// Computes, per token, the rank-order FP32 sum of each rank's partial sum over
// its local routed rows [offsets[0], offsets[E]) (each row scaled like the
// NVFP4 GEMM output when kScaled is true and rounded to bfloat16 before
// accumulation), and stores the BF16-rounded sum directly to out without
// materializing an intermediate FP32 [tokens, hidden] tensor.
//
// Runs directly on CustomAllReduceV2's shared PushPlane / PushEpoch with
// zero additional symmetric workspace allocation, supporting both 1-shot push
// (lowest latency for small batches) and 2-shot push with warp-paired 16B BF16
// Phase-2 fan-out (half Phase-2 NVLink traffic and 3/8 slot footprint for
// larger batches).

#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/communicator.cuh>

#include <tvm/ffi/object.h>

#include <algorithm>
#include <cstdint>
#include <cuda_bf16.h>
#include <string>
#include <type_traits>

namespace sglang::inkling2_routed_partial_ar {

using device::distributed::PushEpoch;
using device::distributed::PushWorkSpace;
using host::distributed::CommunicatorRef;

constexpr int kMaxExperts = 256;
constexpr int kMaxTopK = 32;
constexpr int64_t kOneShotBudgetBytes = 2560 * 1024;

template <typename InT, uint32_t kWorldSize>
struct Params {
  const InT* __restrict__ x;
  const float* __restrict__ x_amax;
  const float* __restrict__ w_amax;
  const float* __restrict__ w_denominator;
  const int* __restrict__ offsets;
  const int* __restrict__ src2dst;
  __nv_bfloat16* __restrict__ out;
  uint32_t hidden;
  uint32_t warps_per_tok;
  uint32_t top_k;
  uint32_t experts;
  uint32_t tokens;
  uint32_t rank;
  PushWorkSpace<kWorldSize> ws;
};

__device__ __forceinline__ uint32_t canonicalize_bf16x2_zero(uint32_t u) {
  const uint32_t lo = ((u & 0x7fffu) == 0u) ? 0u : (u & 0xffffu);
  const uint32_t hi = ((u & 0x7fff0000u) == 0u) ? 0u : (u & 0xffff0000u);
  return lo | hi;
}

__device__ __forceinline__ uint4 canonicalize_bf16x8_zero(uint4 v) {
  return make_uint4(
      canonicalize_bf16x2_zero(v.x),
      canonicalize_bf16x2_zero(v.y),
      canonicalize_bf16x2_zero(v.z),
      canonicalize_bf16x2_zero(v.w));
}

__device__ __forceinline__ int find_expert(const int* __restrict__ bounds, int experts, int row) {
  int e = 0;
  for (int step = kMaxExperts; step > 0; step /= 2) {
    if (e + step < experts && bounds[e + step] <= row) {
      e += step;
    }
  }
  return e;
}

template <bool kScaled>
__device__ __forceinline__ uint32_t decode_tok_warp(
    const int* __restrict__ src2dst,
    const int* __restrict__ bounds,
    int experts,
    int lo,
    int hi,
    const float* __restrict__ x_amax,
    const float* __restrict__ w_amax,
    float rcp,
    uint32_t tok,
    uint32_t top_k,
    uint32_t lane_id,
    int& my_row,
    float& my_scale) {
  my_row = -1;
  my_scale = 0.0f;
  if (lane_id < top_k) {
    const int row = src2dst[tok * top_k + lane_id];
    if (row >= lo && row < hi) {
      my_row = row;
      if constexpr (kScaled) {
        const int e = find_expert(bounds, experts, row);
        my_scale = __fmul_rn(__fmul_rn(x_amax[row], w_amax[e]), rcp);
      }
    }
  }
  return __ballot_sync(0xffffffffu, my_row >= 0);
}

template <typename InT, bool kScaled>
__device__ __forceinline__ device::AlignedVector<fp32x2_t, 2> compute_vec4(
    const InT* __restrict__ x, uint32_t hidden, uint32_t col, uint32_t active_mask, int my_row, float my_scale) {
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  uint32_t mask = active_mask;
  while (mask) {
    const int k = __ffs(mask) - 1;
    mask &= mask - 1;
    const int row = __shfl_sync(0xffffffffu, my_row, k);
    if constexpr (std::is_same_v<InT, float>) {
      const float4 v = *reinterpret_cast<const float4*>(x + int64_t(row) * hidden + col);
      if constexpr (kScaled) {
        const float sc = __shfl_sync(0xffffffffu, my_scale, k);
        a0 = __fadd_rn(a0, __bfloat162float(__float2bfloat16_rn(__fmul_rn(v.x, sc))));
        a1 = __fadd_rn(a1, __bfloat162float(__float2bfloat16_rn(__fmul_rn(v.y, sc))));
        a2 = __fadd_rn(a2, __bfloat162float(__float2bfloat16_rn(__fmul_rn(v.z, sc))));
        a3 = __fadd_rn(a3, __bfloat162float(__float2bfloat16_rn(__fmul_rn(v.w, sc))));
      } else {
        a0 = __fadd_rn(a0, __bfloat162float(__float2bfloat16_rn(v.x)));
        a1 = __fadd_rn(a1, __bfloat162float(__float2bfloat16_rn(v.y)));
        a2 = __fadd_rn(a2, __bfloat162float(__float2bfloat16_rn(v.z)));
        a3 = __fadd_rn(a3, __bfloat162float(__float2bfloat16_rn(v.w)));
      }
    } else {
      static_assert(!kScaled);
      const uint2 raw = *reinterpret_cast<const uint2*>(x + int64_t(row) * hidden + col);
      const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
      const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
      const float2 f0 = __bfloat1622float2(b0);
      const float2 f1 = __bfloat1622float2(b1);
      a0 = __fadd_rn(a0, f0.x);
      a1 = __fadd_rn(a1, f0.y);
      a2 = __fadd_rn(a2, f1.x);
      a3 = __fadd_rn(a3, f1.y);
    }
  }
  device::AlignedVector<fp32x2_t, 2> out;
  out[0] = make_float2(a0, a1);
  out[1] = make_float2(a2, a3);
  return out;
}

template <typename InT, uint32_t kWorldSize, bool kScaled, bool kUsePDL>
__global__ __launch_bounds__(1024, 1) void one_shot_kernel(const __grid_constant__ Params<InT, kWorldSize> params) {
  using namespace device;
  using vec_t = AlignedVector<fp32x2_t, 2>;
  using Lamport = distributed::LamportTrait<float, 4, 4>;

  const uint32_t hidden = params.hidden;
  const uint32_t warps_per_tok = params.warps_per_tok;
  const uint32_t top_k = params.top_k;
  const int experts = static_cast<int>(params.experts);

  __shared__ int bounds[kMaxExperts + 1];
  for (int e = threadIdx.x; e <= experts; e += blockDim.x) {
    bounds[e] = params.offsets[e];
  }
  float rcp = 0.0f;
  if constexpr (kScaled) {
    rcp = __frcp_rn(__fmul_rn(1536.0f, *params.w_denominator));
  }
  __syncthreads();

  const int lo = bounds[0];
  const int hi = bounds[experts];
  const uint32_t r = params.rank;
  const uint32_t total_warps = params.tokens * warps_per_tok;
  const uint32_t grid_warps = (blockDim.x / kWarpThreads) * gridDim.x;
  const uint32_t warp_in_block = threadIdx.x / kWarpThreads;
  const uint32_t lane_id = threadIdx.x % kWarpThreads;
  const uint32_t global_warp_id = blockIdx.x + gridDim.x * warp_in_block;

  // Offsets, src2dst, amax, and weight scales come from earlier kernels:
  // decode the first warp's token routes while the preceding w2 GEMM finishes.
  int first_row = -1;
  float first_scale = 0.0f;
  uint32_t first_mask = 0;
  uint32_t first_tok = 0, first_col = 0;
  if (global_warp_id < total_warps) {
    first_tok = global_warp_id / warps_per_tok;
    first_col = (global_warp_id % warps_per_tok) * 128 + lane_id * 4;
    first_mask = decode_tok_warp<kScaled>(
        params.src2dst,
        bounds,
        experts,
        lo,
        hi,
        params.x_amax,
        params.w_amax,
        rcp,
        first_tok,
        top_k,
        lane_id,
        first_row,
        first_scale);
  }

  PDLWaitPrimary<kUsePDL>();
  const auto epoch = PushEpoch<kWorldSize>{params.ws};

  void* push_ptrs[kWorldSize];
  void* poll_ptrs[kWorldSize];
#pragma unroll
  for (uint32_t i = 0; i < kWorldSize; ++i) {
    push_ptrs[i] = epoch.slot_ptr(/*dst=*/i, /*src=*/r);
    poll_ptrs[i] = epoch.slot_ptr(/*dst=*/r, /*src=*/i);
  }
  vec_t pos_zero_vec;
  Lamport::fill_pos_zero(pos_zero_vec.data());

  if (total_warps <= grid_warps) {
    if (global_warp_id < total_warps) {
      const uint32_t vid = global_warp_id * kWarpThreads + lane_id;
      vec_t local_vec = compute_vec4<InT, kScaled>(params.x, hidden, first_col, first_mask, first_row, first_scale);
      Lamport::clear_pos_zero(local_vec.data());

#pragma unroll
      for (uint32_t step = 1; step < kWorldSize; ++step) {
        const uint32_t dst = (r + step) % kWorldSize;
        ptx::st_relaxed_16B(local_vec, push_ptrs[dst], vid);
      }

      vec_t vec[kWorldSize];
      do {
        bool has_zero = false;
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          if (i != r) {
            ptx::ld_relaxed_16B(vec[i], poll_ptrs[i], vid);
          }
        }
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          if (i != r) {
            has_zero |= Lamport::has_pos_zero(vec[i].data());
          }
        }
        if (!has_zero) break;
      } while (true);
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        if (i == r) {
          vec[i] = local_vec;
        }
      }
      const auto sum_vec = reduce_vec(vec);
      const __nv_bfloat162 b0 = __float22bfloat162_rn(sum_vec[0]);
      const __nv_bfloat162 b1 = __float22bfloat162_rn(sum_vec[1]);
      const uint2 packed = make_uint2(
          canonicalize_bf16x2_zero(*reinterpret_cast<const uint32_t*>(&b0)),
          canonicalize_bf16x2_zero(*reinterpret_cast<const uint32_t*>(&b1)));
      *reinterpret_cast<uint2*>(params.out + int64_t(first_tok) * hidden + first_col) = packed;
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        if (i != r) {
          ptx::st_global_16B(pos_zero_vec, poll_ptrs[i], vid);
        }
      }
    }
  } else {
    for (uint32_t w = global_warp_id; w < total_warps; w += grid_warps) {
      const uint32_t tok = (w == global_warp_id) ? first_tok : (w / warps_per_tok);
      const uint32_t col = (w == global_warp_id) ? first_col : ((w % warps_per_tok) * 128 + lane_id * 4);
      const uint32_t vid = w * kWarpThreads + lane_id;
      int my_row = first_row;
      float my_scale = first_scale;
      uint32_t mask = first_mask;
      if (w != global_warp_id) {
        mask = decode_tok_warp<kScaled>(
            params.src2dst,
            bounds,
            experts,
            lo,
            hi,
            params.x_amax,
            params.w_amax,
            rcp,
            tok,
            top_k,
            lane_id,
            my_row,
            my_scale);
      }
      vec_t local_vec = compute_vec4<InT, kScaled>(params.x, hidden, col, mask, my_row, my_scale);
      Lamport::clear_pos_zero(local_vec.data());
#pragma unroll
      for (uint32_t step = 0; step < kWorldSize; ++step) {
        const uint32_t dst = (r + step) % kWorldSize;
        ptx::st_relaxed_16B(local_vec, push_ptrs[dst], vid);
      }
    }
    for (uint32_t w = global_warp_id; w < total_warps; w += grid_warps) {
      const uint32_t tok = w / warps_per_tok;
      const uint32_t col = (w % warps_per_tok) * 128 + lane_id * 4;
      const uint32_t vid = w * kWarpThreads + lane_id;
      vec_t vec[kWorldSize];
      do {
        bool has_zero = false;
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          ptx::ld_relaxed_16B(vec[i], poll_ptrs[i], vid);
        }
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          has_zero |= Lamport::has_pos_zero(vec[i].data());
        }
        if (!has_zero) break;
      } while (true);
      const auto sum_vec = reduce_vec(vec);
      const __nv_bfloat162 b0 = __float22bfloat162_rn(sum_vec[0]);
      const __nv_bfloat162 b1 = __float22bfloat162_rn(sum_vec[1]);
      const uint2 packed = make_uint2(
          canonicalize_bf16x2_zero(*reinterpret_cast<const uint32_t*>(&b0)),
          canonicalize_bf16x2_zero(*reinterpret_cast<const uint32_t*>(&b1)));
      *reinterpret_cast<uint2*>(params.out + int64_t(tok) * hidden + col) = packed;
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        ptx::st_global_16B(pos_zero_vec, poll_ptrs[i], vid);
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  epoch.commit();
}

template <typename InT, uint32_t kWorldSize, bool kScaled, bool kUsePDL>
__global__ __launch_bounds__(1024, 1) void two_shot_kernel(const __grid_constant__ Params<InT, kWorldSize> params) {
  using namespace device;
  using vec_t = AlignedVector<fp32x2_t, 2>;
  using bf16_vec_t = AlignedVector<bf16x2_t, 4>;
  using LamportF32 = distributed::LamportTrait<float, 4, 4>;
  using LamportBF16 = distributed::LamportTrait<bf16_t, 8, 4>;
  constexpr uint32_t kFan = kWorldSize - 1;

  const uint32_t hidden = params.hidden;
  const uint32_t warps_per_tok = params.warps_per_tok;
  const uint32_t top_k = params.top_k;
  const int experts = static_cast<int>(params.experts);

  __shared__ int bounds[kMaxExperts + 1];
  for (int e = threadIdx.x; e <= experts; e += blockDim.x) {
    bounds[e] = params.offsets[e];
  }
  float rcp = 0.0f;
  if constexpr (kScaled) {
    rcp = __frcp_rn(__fmul_rn(1536.0f, *params.w_denominator));
  }
  __syncthreads();

  const int lo = bounds[0];
  const int hi = bounds[experts];
  const uint32_t r = params.rank;
  const uint32_t total_warps = params.tokens * warps_per_tok;
  const uint32_t chunk_warps = div_ceil(total_warps, kWorldSize);
  const uint32_t chunk_vecs = chunk_warps * kWarpThreads;
  const auto get_chunk_warps = [&](uint32_t c) -> uint32_t {
    const uint32_t start = min(total_warps, c * chunk_warps);
    return min(chunk_warps, total_warps - start);
  };

  const uint32_t num_warps = (blockDim.x / kWarpThreads) * gridDim.x;
  const uint32_t warp_in_block = threadIdx.x / kWarpThreads;
  const uint32_t lane_id = threadIdx.x % kWarpThreads;
  const uint32_t global_warp_id = blockIdx.x + gridDim.x * warp_in_block;

  const uint32_t peer = (r + 1 + global_warp_id % kFan) % kWorldSize;
  const uint32_t group_warps = num_warps / kFan + (global_warp_id % kFan < num_warps % kFan ? 1 : 0);
  const uint32_t group_warp_id = global_warp_id / kFan;
  const uint32_t peer_warps = get_chunk_warps(peer);
  const uint32_t my_warps = get_chunk_warps(r);

  int p1_row = -1;
  float p1_scale = 0.0f;
  uint32_t p1_mask = 0;
  uint32_t p1_tok = 0, p1_col = 0;
  if (group_warp_id < peer_warps) {
    const uint32_t w = peer * chunk_warps + group_warp_id;
    p1_tok = w / warps_per_tok;
    p1_col = (w % warps_per_tok) * 128 + lane_id * 4;
    p1_mask = decode_tok_warp<kScaled>(
        params.src2dst,
        bounds,
        experts,
        lo,
        hi,
        params.x_amax,
        params.w_amax,
        rcp,
        p1_tok,
        top_k,
        lane_id,
        p1_row,
        p1_scale);
  }

  PDLWaitPrimary<kUsePDL>();
  const auto epoch = PushEpoch<kWorldSize>{params.ws};

  // Phase 1 (Reduce-Scatter): push 16B FP32 partials to each chunk owner.
  {
    void* push_ptr = epoch.slot_ptr(/*dst=*/peer, /*src=*/r);
    for (uint32_t jw = group_warp_id; jw < peer_warps; jw += group_warps) {
      const uint32_t w = peer * chunk_warps + jw;
      const uint32_t tok = (jw == group_warp_id) ? p1_tok : (w / warps_per_tok);
      const uint32_t col = (jw == group_warp_id) ? p1_col : ((w % warps_per_tok) * 128 + lane_id * 4);
      const uint32_t j = jw * kWarpThreads + lane_id;
      int my_row = p1_row;
      float my_scale = p1_scale;
      uint32_t mask = p1_mask;
      if (jw != group_warp_id) {
        mask = decode_tok_warp<kScaled>(
            params.src2dst,
            bounds,
            experts,
            lo,
            hi,
            params.x_amax,
            params.w_amax,
            rcp,
            tok,
            top_k,
            lane_id,
            my_row,
            my_scale);
      }
      vec_t v = compute_vec4<InT, kScaled>(params.x, hidden, col, mask, my_row, my_scale);
      LamportF32::clear_pos_zero(v.data());
      ptx::st_relaxed_16B(v, push_ptr, j);
    }
  }

  vec_t pos_zero_vec;
  LamportF32::fill_pos_zero(pos_zero_vec.data());

  void* poll_ptrs[kWorldSize];
  void* dst_ptrs[kWorldSize];
#pragma unroll
  for (uint32_t i = 0; i < kWorldSize; ++i) {
    poll_ptrs[i] = epoch.slot_ptr(/*dst=*/r, /*src=*/i);
    dst_ptrs[i] = epoch.slot_ptr(/*dst=*/i, /*src=*/r);
  }

  // Phase 2 (Local Reduce + Warp-Paired 16B BF16 Fan-Out): reduce own chunk in
  // rank order in FP32, convert to BF16, pack adjacent lane pairs into 16B, and
  // push to peers while writing local output.
  for (uint32_t jw = global_warp_id; jw < my_warps; jw += num_warps) {
    const uint32_t w = r * chunk_warps + jw;
    const uint32_t tok = w / warps_per_tok;
    const uint32_t col = (w % warps_per_tok) * 128 + lane_id * 4;
    const uint32_t j = jw * kWarpThreads + lane_id;

    int my_row;
    float my_scale;
    const uint32_t mask = decode_tok_warp<kScaled>(
        params.src2dst,
        bounds,
        experts,
        lo,
        hi,
        params.x_amax,
        params.w_amax,
        rcp,
        tok,
        top_k,
        lane_id,
        my_row,
        my_scale);
    vec_t local_vec = compute_vec4<InT, kScaled>(params.x, hidden, col, mask, my_row, my_scale);

    vec_t vec[kWorldSize];
    do {
      bool has_zero = false;
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        if (i != r) {
          ptx::ld_relaxed_16B(vec[i], poll_ptrs[i], j);
        }
      }
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        if (i != r) {
          has_zero |= LamportF32::has_pos_zero(vec[i].data());
        }
      }
      if (!has_zero) break;
    } while (true);
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      if (i == r) {
        vec[i] = local_vec;
      }
    }
    const auto sum_vec = reduce_vec(vec);

    const __nv_bfloat162 b0 = __float22bfloat162_rn(sum_vec[0]);
    const __nv_bfloat162 b1 = __float22bfloat162_rn(sum_vec[1]);
    const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&b0);
    const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&b1);
    const uint32_t u2 = __shfl_xor_sync(0xffffffffu, u0, 1);
    const uint32_t u3 = __shfl_xor_sync(0xffffffffu, u1, 1);
    if ((lane_id & 1u) == 0u) {
      const uint4 packed = make_uint4(u0, u1, u2, u3);
      bf16_vec_t bf_vec = *reinterpret_cast<const bf16_vec_t*>(&packed);
      LamportBF16::clear_pos_zero(bf_vec.data());
      const uint32_t out_idx = chunk_vecs + (j >> 1);
#pragma unroll
      for (uint32_t step = 1; step < kWorldSize; ++step) {
        const uint32_t dst = (r + step) % kWorldSize;
        ptx::st_relaxed_16B(bf_vec, dst_ptrs[dst], out_idx);
      }
      *reinterpret_cast<uint4*>(params.out + int64_t(tok) * hidden + col) = canonicalize_bf16x8_zero(packed);
    }

#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      if (i != r) {
        ptx::st_global_16B(pos_zero_vec, poll_ptrs[i], j);
      }
    }
  }

  // Phase 3 (All-Gather): poll 16B BF16 reduced chunks from each peer, store to
  // out, and clear the slot back to +0.
  {
    void* poll_ptr = epoch.slot_ptr(/*dst=*/r, /*src=*/peer);
    if (lane_id < 16) {
      for (uint32_t jw = group_warp_id; jw < peer_warps; jw += group_warps) {
        const uint32_t w = peer * chunk_warps + jw;
        const uint32_t tok = w / warps_per_tok;
        const uint32_t col = (w % warps_per_tok) * 128 + lane_id * 8;
        const uint32_t slot_idx = chunk_vecs + jw * 16 + lane_id;
        bf16_vec_t bf_vec;
        do {
          ptx::ld_relaxed_16B(bf_vec, poll_ptr, slot_idx);
        } while (LamportBF16::has_pos_zero(bf_vec.data()));
        *reinterpret_cast<uint4*>(params.out + int64_t(tok) * hidden + col) =
            canonicalize_bf16x8_zero(*reinterpret_cast<const uint4*>(&bf_vec));
        ptx::st_global_16B(pos_zero_vec, poll_ptr, slot_idx);
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  epoch.commit();
}

inline uint32_t choose_block_size(uint32_t need_warps, uint32_t blocks, uint32_t min_warps = 1) {
  const uint32_t target = std::max(need_warps, min_warps);
  for (uint32_t bs : {32u, 64u, 128u, 256u, 512u}) {
    if (blocks * (bs / 32u) >= target) {
      return bs;
    }
  }
  return 1024u;
}

template <typename InT, uint32_t kWorldSize, bool kScaled, bool kUsePDL>
void run(
    const CommunicatorRef comm_ref,
    tvm::ffi::TensorView x,
    int64_t x_amax,
    int64_t w_amax,
    int64_t w_denominator,
    tvm::ffi::TensorView offsets,
    tvm::ffi::TensorView src2dst,
    tvm::ffi::TensorView out,
    int64_t top_k,
    const std::string& algo) {
  static_assert(kWorldSize == 2 || kWorldSize == 4 || kWorldSize == 8);
  const auto& push = comm_ref.get()->get_push_obj();
  host::RuntimeCheck(push.world_size == kWorldSize, "Communicator world_size mismatch");

  const uint32_t tokens = static_cast<uint32_t>(out.size(0));
  const uint32_t hidden = static_cast<uint32_t>(out.size(1));
  const uint32_t experts = static_cast<uint32_t>(offsets.size(0) - 1);
  host::RuntimeCheck(tokens > 0 && hidden > 0 && hidden % 128 == 0, "Unsupported output shape");
  host::RuntimeCheck(experts >= 1 && experts <= kMaxExperts, "Unsupported expert count");
  host::RuntimeCheck(top_k >= 1 && top_k <= kMaxTopK, "Unsupported top_k");
  host::RuntimeCheck(
      x.size(1) == static_cast<int64_t>(hidden) && src2dst.numel() == int64_t(tokens) * top_k, "Input shape mismatch");
  host::RuntimeCheck(
      reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
      "Input and output must be 16-byte aligned");

  const uint32_t warps_per_tok = hidden / 128;
  const uint32_t total_warps = tokens * warps_per_tok;
  const int64_t one_shot_bytes = int64_t(tokens) * hidden * sizeof(float);
  const uint32_t chunk_warps = host::div_ceil(total_warps, kWorldSize);
  const int64_t two_shot_bytes = int64_t(chunk_warps) * 32 * 24;

  bool use_one_shot = false;
  if (algo == "1shot_push") {
    use_one_shot = true;
  } else if (algo == "2shot_push") {
    use_one_shot = false;
  } else if (algo == "auto") {
    constexpr int64_t kOneShotMaxBytes = kOneShotBudgetBytes / kWorldSize;
    use_one_shot = (one_shot_bytes <= kOneShotMaxBytes) && (one_shot_bytes <= push.slot_bytes);
  } else {
    host::RuntimeCheck(false, "Unsupported algorithm: ", algo);
  }

  const int64_t slot_need = use_one_shot ? one_shot_bytes : two_shot_bytes;
  const auto params = Params<InT, kWorldSize>{
      .x = static_cast<const InT*>(x.data_ptr()),
      .x_amax = reinterpret_cast<const float*>(x_amax),
      .w_amax = reinterpret_cast<const float*>(w_amax),
      .w_denominator = reinterpret_cast<const float*>(w_denominator),
      .offsets = static_cast<const int*>(offsets.data_ptr()),
      .src2dst = static_cast<const int*>(src2dst.data_ptr()),
      .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
      .hidden = hidden,
      .warps_per_tok = warps_per_tok,
      .top_k = static_cast<uint32_t>(top_k),
      .experts = experts,
      .tokens = tokens,
      .rank = push.rank,
      .ws = push.get_workspace<kWorldSize>(slot_need),
  };

  const uint32_t blocks = push.default_blocks;
  if (use_one_shot) {
    const uint32_t bs = choose_block_size(total_warps, blocks);
    host::LaunchKernel(blocks, bs, x.device())
        .enable_pdl(kUsePDL)(one_shot_kernel<InT, kWorldSize, kScaled, kUsePDL>, params);
  } else {
    constexpr uint32_t kFan = kWorldSize - 1;
    const uint32_t need_warps = chunk_warps * kFan;
    const uint32_t bs = choose_block_size(need_warps, blocks, kFan);
    host::RuntimeCheck(blocks * (bs / 32u) >= kFan, "Insufficient launch warps for 2-shot peer fan-out");
    host::LaunchKernel(blocks, bs, x.device())
        .enable_pdl(kUsePDL)(two_shot_kernel<InT, kWorldSize, kScaled, kUsePDL>, params);
  }
}

}  // namespace sglang::inkling2_routed_partial_ar
