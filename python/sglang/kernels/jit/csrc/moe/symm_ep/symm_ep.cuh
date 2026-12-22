// SPDX-License-Identifier: Apache-2.0
// Single-launch NVLink P2P + NVLS Symmetric-Memory Expert-Parallel (SymmEP)
// Low-Latency Dispatch (BF16 & Fused FP8 Block-128) and Deterministic Combine.
#pragma once

#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/distributed/communicator.cuh>
#include <sgl_kernel/distributed/ptx.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cuda_fp8.h>

namespace sglang {

namespace device::symm_ep {

inline constexpr uint32_t kMaxTopK = 32;
inline constexpr uint32_t kFp8GroupSize = 128;
inline constexpr uint32_t kSlotAlignBytes = 128;

SGL_DEVICE void store_relaxed_sys_u32(uint32_t* ptr, uint32_t val) {
#ifndef USE_ROCM
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
#else
  __hip_atomic_store(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
}

SGL_DEVICE void store_relaxed_sys_i32(int32_t* ptr, int32_t val) {
  store_relaxed_sys_u32(reinterpret_cast<uint32_t*>(ptr), static_cast<uint32_t>(val));
}

SGL_DEVICE void store_relaxed_sys_f32(float* ptr, float val) {
  store_relaxed_sys_u32(reinterpret_cast<uint32_t*>(ptr), __float_as_uint(val));
}

SGL_DEVICE int32_t load_relaxed_sys_i32(const int32_t* ptr) {
  return static_cast<int32_t>(ptx::load_relaxed_sys(reinterpret_cast<const uint32_t*>(ptr)));
}

SGL_DEVICE float load_relaxed_sys_f32(const float* ptr) {
  return __uint_as_float(ptx::load_relaxed_sys(reinterpret_cast<const uint32_t*>(ptr)));
}

template <uint32_t kWorldSize>
SGL_DEVICE void cta_barrier_rel_acq(
    distributed::Semaphore* const* semaphores,
    distributed::Semaphore* sem_local,
    distributed::Semaphore* sem_mc,
    uint32_t rank) {
  __syncthreads();
  if (sem_mc != nullptr) {
    distributed::McBarrier{sem_local, sem_mc, kWorldSize, blockIdx.x}.arrive_rel_acq();
  } else {
    distributed::Barrier<kWorldSize>{semaphores, rank, blockIdx.x}.arrive_rel_acq();
  }
  __syncthreads();
}

template <uint32_t kWorldSize>
struct DispatchParams {
  const bf16_t* __restrict__ x;
  const int32_t* __restrict__ topk_ids;
  const float* __restrict__ topk_weights;
  void* __restrict__ recv_x;         // bf16_t or fp8_e4m3_t: [EP * M, H]
  float* __restrict__ recv_x_scale;  // FP8 only: [EP * M, H / 128]
  int32_t* __restrict__ recv_topk_ids;
  float* __restrict__ recv_topk_weights;
  uint8_t* __restrict__ recv_active_mask;
  distributed::PushWorkSpace<kWorldSize> push_ws;
  std::array<distributed::Semaphore*, kWorldSize> semaphores;
  distributed::Semaphore* sem_local;
  distributed::Semaphore* sem_mc;
  uint32_t rank;
  uint32_t num_tokens;
  uint32_t hidden_size;
  uint32_t top_k;
  uint32_t num_experts;
  uint32_t experts_per_rank;
  uint32_t chunks_per_token;
  uint32_t groups_per_chunk;
  uint32_t scale_offset;
  uint32_t ids_offset;
  uint32_t weights_offset;
  uint32_t tile_active_offset;
};

template <uint32_t kWorldSize>
struct CombineParams {
  const bf16_t* __restrict__ local_out;       // [EP * M, H]
  const int32_t* __restrict__ orig_topk_ids;  // [M, K]
  const uint8_t* __restrict__ recv_active_mask;
  bf16_t* __restrict__ out;  // [M, H]
  distributed::PushWorkSpace<kWorldSize> push_ws;
  std::array<distributed::Semaphore*, kWorldSize> semaphores;
  distributed::Semaphore* sem_local;
  distributed::Semaphore* sem_mc;
  uint32_t rank;
  uint32_t num_tokens;
  uint32_t hidden_size;
  uint32_t top_k;
  uint32_t num_experts;
  uint32_t experts_per_rank;
  uint32_t chunks_per_token;
  uint32_t vecs_per_chunk;
  float routed_scaling_factor;
};

template <uint32_t kWorldSize>
struct CombineRoutesParams {
  const bf16_t* __restrict__ local_route_out;   // [EP * M, K, H]
  const int32_t* __restrict__ orig_topk_ids;    // [M, K]
  const float* __restrict__ orig_topk_weights;  // [M, K]
  const int32_t* __restrict__ recv_topk_ids;    // [EP * M, K]
  bf16_t* __restrict__ out;                     // [M, H]
  distributed::PushWorkSpace<kWorldSize> push_ws;
  std::array<distributed::Semaphore*, kWorldSize> semaphores;
  distributed::Semaphore* sem_local;
  distributed::Semaphore* sem_mc;
  uint32_t rank;
  uint32_t num_tokens;
  uint32_t hidden_size;
  uint32_t top_k;
  uint32_t num_experts;
  uint32_t experts_per_rank;
  uint32_t chunks_per_token;
  uint32_t vecs_per_chunk;
  float routed_scaling_factor;
};

// Compute destination rank bitmask for one token row (stored in shared memory).
template <uint32_t kWorldSize>
SGL_DEVICE uint32_t load_token_routing(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int32_t* s_ids,
    float* s_weights,
    uint32_t& s_mask,
    uint32_t token_id,
    uint32_t top_k,
    uint32_t num_experts,
    uint32_t experts_per_rank) {
  static_assert(
      kWorldSize >= 2 && kWorldSize <= 32, "SymmEP uses a 32-bit rank bitmask and requires 2 <= kWorldSize <= 32");
  const uint32_t tx = threadIdx.x;
  __syncthreads();
  if (tx < top_k) {
    s_ids[tx] = topk_ids[static_cast<uint64_t>(token_id) * top_k + tx];
    if (topk_weights != nullptr && s_weights != nullptr) {
      s_weights[tx] = topk_weights[static_cast<uint64_t>(token_id) * top_k + tx];
    }
  }
  __syncthreads();
  if (tx == 0) {
    uint32_t mask = 0;
    for (uint32_t k = 0; k < top_k; ++k) {
      const int32_t eid = s_ids[k];
      if (eid >= 0 && static_cast<uint32_t>(eid) < num_experts) {
        const uint32_t dst = static_cast<uint32_t>(eid) / experts_per_rank;
        mask |= (1u << dst);
      }
    }
    s_mask = mask;
  }
  __syncthreads();
  return s_mask;
}

template <uint32_t kWorldSize, uint32_t kBlockSize, bool kFp8, bool kUsePDL>
__global__ __launch_bounds__(kBlockSize, 1) void symm_ep_dispatch_kernel(
    const __grid_constant__ DispatchParams<kWorldSize> params) {
  using bf16_vec_t = AlignedVector<bf16x2_t, 4>;     // 16B = 8 bf16
  using fp8_vec_t = AlignedVector<fp8x2_e4m3_t, 8>;  // 16B = 16 fp8

  __shared__ int32_t s_ids[kMaxTopK];
  __shared__ float s_weights[kMaxTopK];
  __shared__ uint32_t s_flag;
  __shared__ uint32_t s_src_active[kWorldSize];

  const uint32_t tx = threadIdx.x;
  const uint32_t rank = params.rank;
  const uint32_t M = params.num_tokens;
  const uint32_t H = params.hidden_size;
  const uint32_t K = params.top_k;
  const uint32_t num_groups = H / kFp8GroupSize;
  const uint32_t chunks_per_token = params.chunks_per_token;
  const uint32_t num_tiles = M * chunks_per_token;

  PDLWaitPrimary<kUsePDL>();
  const auto epoch = distributed::PushEpoch<kWorldSize>{params.push_ws};

  // Precompute per-peer slot base pointers for the current epoch.
  uint8_t* peer_slots[kWorldSize];
#pragma unroll
  for (uint32_t d = 0; d < kWorldSize; ++d) {
    peer_slots[d] = static_cast<uint8_t*>(epoch.slot_ptr(/*dst=*/d, /*src=*/rank));
  }

  // -------------------------------------------------------------------------
  // Phase 1: Deduplicated Selective Push (with fused BF16 -> FP8-B128 quant)
  // -------------------------------------------------------------------------
  for (uint32_t tile_id = blockIdx.x; tile_id < num_tiles; tile_id += gridDim.x) {
    const uint32_t t = tile_id / chunks_per_token;
    const uint32_t c = tile_id % chunks_per_token;
    const uint32_t g_start = c * params.groups_per_chunk;
    const uint32_t g_end = min(num_groups, g_start + params.groups_per_chunk);

    const uint32_t dst_mask = load_token_routing<kWorldSize>(
        params.topk_ids,
        params.topk_weights,
        s_ids,
        s_weights,
        s_flag,
        t,
        K,
        params.num_experts,
        params.experts_per_rank);

    // Write per-tile active flag and (for c == 0) filtered routing metadata.
    // Self rank writes directly to final output tensors (zero self-copy!).
    if (c == 0) {
      const bool self_active = ((dst_mask >> rank) & 1u) != 0;
      const uint64_t self_row = static_cast<uint64_t>(rank) * M + t;
      if (tx == 0) {
        params.recv_active_mask[self_row] = self_active ? 1u : 0u;
      }
      if (tx < K) {
        const int32_t eid = s_ids[tx];
        const bool match = eid >= 0 && static_cast<uint32_t>(eid) < params.num_experts &&
                           (static_cast<uint32_t>(eid) / params.experts_per_rank == rank);
        params.recv_topk_ids[self_row * K + tx] =
            match ? static_cast<int32_t>(static_cast<uint32_t>(eid) % params.experts_per_rank) : -1;
        params.recv_topk_weights[self_row * K + tx] = match ? s_weights[tx] : 0.0f;
      }
    }

    // Remote peers: write tile_active flag (and metadata when active and c == 0)
    // in rotated peer order to avoid NVLink incast.
#pragma unroll
    for (uint32_t step = 1; step < kWorldSize; ++step) {
      const uint32_t d = (rank + step) % kWorldSize;
      const bool active = ((dst_mask >> d) & 1u) != 0;
      if (tx == 0) {
        auto* flag_ptr = reinterpret_cast<uint32_t*>(peer_slots[d] + params.tile_active_offset);
        store_relaxed_sys_u32(flag_ptr + tile_id, active ? 1u : 0u);
      }
      if (active && c == 0 && tx < K) {
        const int32_t eid = s_ids[tx];
        const bool match = eid >= 0 && static_cast<uint32_t>(eid) < params.num_experts &&
                           (static_cast<uint32_t>(eid) / params.experts_per_rank == d);
        auto* peer_ids = reinterpret_cast<int32_t*>(peer_slots[d] + params.ids_offset);
        auto* peer_w = reinterpret_cast<float*>(peer_slots[d] + params.weights_offset);
        store_relaxed_sys_i32(
            peer_ids + static_cast<uint64_t>(t) * K + tx,
            match ? static_cast<int32_t>(static_cast<uint32_t>(eid) % params.experts_per_rank) : -1);
        store_relaxed_sys_f32(peer_w + static_cast<uint64_t>(t) * K + tx, match ? s_weights[tx] : 0.0f);
      }
    }

    if (dst_mask == 0) {
      continue;
    }

    const bf16_t* x_row = params.x + static_cast<uint64_t>(t) * H;
    const uint64_t self_row = static_cast<uint64_t>(rank) * M + t;

    if constexpr (kFp8) {
      // 8 lanes per 128-element quant group -> each lane handles 16 bf16 (32B) -> 16 fp8 (16B).
      constexpr uint32_t kLanesPerGroup = 8;
      constexpr uint32_t kGroupsPerIter = kBlockSize / kLanesPerGroup;
      const uint32_t g_id = tx / kLanesPerGroup;
      const uint32_t g_lane = tx % kLanesPerGroup;
      const uint32_t subwarp_mask = 0xffu << (tx & 24u);
      constexpr float kFp8Max = DTypeTrait<fp8_e4m3_t>::kFloatMax;
      constexpr float kFp8MaxInv = 1.0f / kFp8Max;

      auto* self_recv_q = static_cast<fp8_e4m3_t*>(params.recv_x) + self_row * H;
      auto* self_recv_s = params.recv_x_scale + self_row * num_groups;

      for (uint32_t g = g_start + g_id; g < g_end; g += kGroupsPerIter) {
        const uint32_t col_base = g * kFp8GroupSize + g_lane * 16;
        bf16_vec_t v0, v1;
        ptx::ld_global_16B(v0, x_row + col_base, 0);
        ptx::ld_global_16B(v1, x_row + col_base, 1);

        bf16x2_t local_amax2 = math::max(math::abs(v0[0]), math::abs(v1[0]));
#pragma unroll
        for (uint32_t i = 1; i < 4; ++i) {
          local_amax2 = math::max(local_amax2, math::abs(v0[i]));
          local_amax2 = math::max(local_amax2, math::abs(v1[i]));
        }
        const auto amax2 = cast<float2>(warp::reduce_max<kLanesPerGroup>(local_amax2, subwarp_mask));
        const float amax = math::max(math::max(amax2.x, amax2.y), 1e-10f);
        const float scale = amax * kFp8MaxInv;
        const float quant_scale = __fdividef(kFp8Max, amax);
        const float2 quant_scale2{quant_scale, quant_scale};

        fp8_vec_t q_vec;
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
          q_vec[i] = fp8x2_e4m3_t{math::mul_f32x2(cast<float2>(v0[i]), quant_scale2)};
          q_vec[i + 4] = fp8x2_e4m3_t{math::mul_f32x2(cast<float2>(v1[i]), quant_scale2)};
        }

        const int64_t fp8_vec_idx = static_cast<int64_t>(g) * kLanesPerGroup + g_lane;
        if ((dst_mask >> rank) & 1u) {
          ptx::st_global_16B(q_vec, self_recv_q, fp8_vec_idx);
          if (g_lane == 0) {
            self_recv_s[g] = scale;
          }
        }
#pragma unroll
        for (uint32_t step = 1; step < kWorldSize; ++step) {
          const uint32_t d = (rank + step) % kWorldSize;
          if ((dst_mask >> d) & 1u) {
            auto* peer_q = peer_slots[d] + static_cast<uint64_t>(t) * H;
            ptx::st_relaxed_16B(q_vec, peer_q, fp8_vec_idx);
            if (g_lane == 0) {
              auto* peer_s = reinterpret_cast<float*>(peer_slots[d] + params.scale_offset);
              store_relaxed_sys_f32(peer_s + static_cast<uint64_t>(t) * num_groups + g, scale);
            }
          }
        }
      }
    } else {
      // BF16 dispatch: 16B = 8 bf16 elements; 1 group (128 bf16) = 16 vectors.
      const uint32_t v_start = g_start * (kFp8GroupSize / 8);
      const uint32_t v_end = g_end * (kFp8GroupSize / 8);
      auto* self_recv = static_cast<bf16_t*>(params.recv_x) + self_row * H;

      for (uint32_t v = v_start + tx; v < v_end; v += kBlockSize) {
        bf16_vec_t vec;
        ptx::ld_global_16B(vec, x_row, v);
        if ((dst_mask >> rank) & 1u) {
          ptx::st_global_16B(vec, self_recv, v);
        }
#pragma unroll
        for (uint32_t step = 1; step < kWorldSize; ++step) {
          const uint32_t d = (rank + step) % kWorldSize;
          if ((dst_mask >> d) & 1u) {
            auto* peer_x = peer_slots[d] + static_cast<uint64_t>(t) * H * sizeof(bf16_t);
            ptx::st_relaxed_16B(vec, peer_x, v);
          }
        }
      }
    }
  }

  // -------------------------------------------------------------------------
  // Phase 2: Per-CTA System-Scope Release-Acquire Barrier (NVLS / P2P)
  // -------------------------------------------------------------------------
  cta_barrier_rel_acq<kWorldSize>(params.semaphores.data(), params.sem_local, params.sem_mc, rank);

  // -------------------------------------------------------------------------
  // Phase 3: Unpack Peer Slots into Fixed Output Tensors (CUDA-Graph Safe)
  // -------------------------------------------------------------------------
  for (uint32_t tile_id = blockIdx.x; tile_id < num_tiles; tile_id += gridDim.x) {
    const uint32_t t = tile_id / chunks_per_token;
    const uint32_t c = tile_id % chunks_per_token;
    const uint32_t g_start = c * params.groups_per_chunk;
    const uint32_t g_end = min(num_groups, g_start + params.groups_per_chunk);

    // Load all peers' tile_active flags in parallel with a single block sync.
    __syncthreads();
    if (tx < kWorldSize && tx != rank) {
      const auto* local_slot = static_cast<const uint8_t*>(epoch.slot_ptr(/*dst=*/rank, /*src=*/tx));
      const auto* flag_ptr = reinterpret_cast<const uint32_t*>(local_slot + params.tile_active_offset);
      s_src_active[tx] = ptx::load_relaxed_sys(flag_ptr + tile_id);
    }
    __syncthreads();

#pragma unroll
    for (uint32_t src = 0; src < kWorldSize; ++src) {
      if (src == rank) {
        continue;
      }
      const uint32_t active = s_src_active[src];
      const auto* local_slot = static_cast<const uint8_t*>(epoch.slot_ptr(/*dst=*/rank, /*src=*/src));
      const uint64_t out_row = static_cast<uint64_t>(src) * M + t;

      if (c == 0) {
        if (tx == 0) {
          params.recv_active_mask[out_row] = static_cast<uint8_t>(active);
        }
        if (tx < K) {
          if (active) {
            const auto* src_ids = reinterpret_cast<const int32_t*>(local_slot + params.ids_offset);
            const auto* src_w = reinterpret_cast<const float*>(local_slot + params.weights_offset);
            params.recv_topk_ids[out_row * K + tx] = load_relaxed_sys_i32(src_ids + static_cast<uint64_t>(t) * K + tx);
            params.recv_topk_weights[out_row * K + tx] =
                load_relaxed_sys_f32(src_w + static_cast<uint64_t>(t) * K + tx);
          } else {
            params.recv_topk_ids[out_row * K + tx] = -1;
            params.recv_topk_weights[out_row * K + tx] = 0.0f;
          }
        }
      }

      if (!active) {
        continue;
      }

      if constexpr (kFp8) {
        const uint32_t v_start = g_start * (kFp8GroupSize / 16);
        const uint32_t v_end = g_end * (kFp8GroupSize / 16);
        const auto* src_q = local_slot + static_cast<uint64_t>(t) * H;
        auto* dst_q = static_cast<fp8_e4m3_t*>(params.recv_x) + out_row * H;
        for (uint32_t v = v_start + tx; v < v_end; v += kBlockSize) {
          fp8_vec_t q_vec;
          ptx::ld_relaxed_16B(q_vec, src_q, v);
          ptx::st_global_16B(q_vec, dst_q, v);
        }
        const auto* src_s = reinterpret_cast<const float*>(local_slot + params.scale_offset);
        auto* dst_s = params.recv_x_scale + out_row * num_groups;
        for (uint32_t g = g_start + tx; g < g_end; g += kBlockSize) {
          dst_s[g] = load_relaxed_sys_f32(src_s + static_cast<uint64_t>(t) * num_groups + g);
        }
      } else {
        const uint32_t v_start = g_start * (kFp8GroupSize / 8);
        const uint32_t v_end = g_end * (kFp8GroupSize / 8);
        const auto* src_x = local_slot + static_cast<uint64_t>(t) * H * sizeof(bf16_t);
        auto* dst_x = static_cast<bf16_t*>(params.recv_x) + out_row * H;
        for (uint32_t v = v_start + tx; v < v_end; v += kBlockSize) {
          bf16_vec_t vec;
          ptx::ld_relaxed_16B(vec, src_x, v);
          ptx::st_global_16B(vec, dst_x, v);
        }
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  epoch.commit();
}

// ---------------------------------------------------------------------------
// Deterministic Rank-Ordered Deduplicated Combine: [EP * M, H] -> [M, H] BF16
// Sums active peer partials in strict ascending rank order p = 0 .. EP - 1
// in FP32 (with optional routed_scaling_factor), rounding once to BF16.
// ---------------------------------------------------------------------------
template <uint32_t kWorldSize, uint32_t kBlockSize, bool kUsePDL>
__global__ __launch_bounds__(kBlockSize, 1) void symm_ep_combine_bf16_kernel(
    const __grid_constant__ CombineParams<kWorldSize> params) {
  using bf16_vec_t = AlignedVector<bf16x2_t, 4>;  // 16B = 8 bf16

  __shared__ int32_t s_ids[kMaxTopK];
  __shared__ uint32_t s_flag;

  const uint32_t tx = threadIdx.x;
  const uint32_t rank = params.rank;
  const uint32_t M = params.num_tokens;
  const uint32_t H = params.hidden_size;
  const uint32_t vecs_per_token = H / 8;
  const uint32_t chunks_per_token = params.chunks_per_token;
  const uint32_t num_tiles = M * chunks_per_token;

  PDLWaitPrimary<kUsePDL>();
  const auto epoch = distributed::PushEpoch<kWorldSize>{params.push_ws};

  uint8_t* peer_slots[kWorldSize];
#pragma unroll
  for (uint32_t d = 0; d < kWorldSize; ++d) {
    peer_slots[d] = static_cast<uint8_t*>(epoch.slot_ptr(/*dst=*/d, /*src=*/rank));
  }

  // Phase 1: Selectively push active local partial rows back to their originators.
  for (uint32_t tile_id = blockIdx.x; tile_id < num_tiles; tile_id += gridDim.x) {
    const uint32_t t = tile_id / chunks_per_token;
    const uint32_t c = tile_id % chunks_per_token;
    const uint32_t v_start = c * params.vecs_per_chunk;
    const uint32_t v_end = min(vecs_per_token, v_start + params.vecs_per_chunk);

#pragma unroll
    for (uint32_t step = 1; step < kWorldSize; ++step) {
      const uint32_t dst = (rank + step) % kWorldSize;
      const uint64_t row = static_cast<uint64_t>(dst) * M + t;
      if (params.recv_active_mask[row] == 0) {
        continue;
      }
      const bf16_t* src_row = params.local_out + row * H;
      auto* peer_row = peer_slots[dst] + static_cast<uint64_t>(t) * H * sizeof(bf16_t);
      for (uint32_t v = v_start + tx; v < v_end; v += kBlockSize) {
        bf16_vec_t vec;
        ptx::ld_global_16B(vec, src_row, v);
        ptx::st_relaxed_16B(vec, peer_row, v);
      }
    }
  }

  // Phase 2: Per-CTA System-Scope Release-Acquire Barrier
  cta_barrier_rel_acq<kWorldSize>(params.semaphores.data(), params.sem_local, params.sem_mc, rank);

  // Phase 3: Strict Ascending Rank-Ordered FP32 Reduction -> Single Round to BF16
  const float scale = params.routed_scaling_factor;
  for (uint32_t tile_id = blockIdx.x; tile_id < num_tiles; tile_id += gridDim.x) {
    const uint32_t t = tile_id / chunks_per_token;
    const uint32_t c = tile_id % chunks_per_token;
    const uint32_t v_start = c * params.vecs_per_chunk;
    const uint32_t v_end = min(vecs_per_token, v_start + params.vecs_per_chunk);

    const uint32_t src_mask = load_token_routing<kWorldSize>(
        params.orig_topk_ids,
        nullptr,
        s_ids,
        nullptr,
        s_flag,
        t,
        params.top_k,
        params.num_experts,
        params.experts_per_rank);

    const bf16_t* self_row = params.local_out + (static_cast<uint64_t>(rank) * M + t) * H;
    bf16_t* out_row = params.out + static_cast<uint64_t>(t) * H;

    for (uint32_t v = v_start + tx; v < v_end; v += kBlockSize) {
      fp32x2_t acc[4] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
      // STRICT ascending rank order p = 0 .. kWorldSize - 1 guarantees 0-ULP determinism.
#pragma unroll
      for (uint32_t p = 0; p < kWorldSize; ++p) {
        if ((src_mask >> p) & 1u) {
          bf16_vec_t vec;
          if (p == rank) {
            ptx::ld_global_16B(vec, self_row, v);
          } else {
            const auto* peer_slot = static_cast<const uint8_t*>(epoch.slot_ptr(/*dst=*/rank, /*src=*/p));
            const auto* peer_row = peer_slot + static_cast<uint64_t>(t) * H * sizeof(bf16_t);
            ptx::ld_relaxed_16B(vec, peer_row, v);
          }
#pragma unroll
          for (uint32_t j = 0; j < 4; ++j) {
            const auto f = cast<fp32x2_t>(vec[j]);
            acc[j].x += f.x;
            acc[j].y += f.y;
          }
        }
      }
      bf16_vec_t out_vec;
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        if (scale != 1.0f) {
          acc[j].x *= scale;
          acc[j].y *= scale;
        }
        out_vec[j] = cast<bf16x2_t>(acc[j]);
      }
      ptx::st_global_16B(out_vec, out_row, v);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  epoch.commit();
}

// ---------------------------------------------------------------------------
// Deterministic Slot-Ordered Weighted Route Combine: [EP * M, K, H] -> [M, H] BF16
// Sums active routes in strict ascending slot order k = 0 .. K - 1 in FP32
// using fmaf(val, weight, acc), optional routed_scaling_factor, single round to BF16.
// ---------------------------------------------------------------------------
template <uint32_t kWorldSize, uint32_t kBlockSize, bool kUsePDL>
__global__ __launch_bounds__(kBlockSize, 1) void symm_ep_combine_routes_bf16_kernel(
    const __grid_constant__ CombineRoutesParams<kWorldSize> params) {
  using bf16_vec_t = AlignedVector<bf16x2_t, 4>;  // 16B = 8 bf16

  __shared__ int32_t s_ids[kMaxTopK];
  __shared__ float s_weights[kMaxTopK];

  const uint32_t tx = threadIdx.x;
  const uint32_t rank = params.rank;
  const uint32_t M = params.num_tokens;
  const uint32_t H = params.hidden_size;
  const uint32_t K = params.top_k;
  const uint32_t vecs_per_token = H / 8;
  const uint32_t chunks_per_token = params.chunks_per_token;
  const uint32_t num_tiles = M * chunks_per_token;

  PDLWaitPrimary<kUsePDL>();
  const auto epoch = distributed::PushEpoch<kWorldSize>{params.push_ws};

  // Phase 1: Push each owned remote route (dst, t, k) to dst's phase slab at (t * K + k).
  // Each (t, k) has a unique owner rank, so there are zero cross-rank write races.
  for (uint32_t tile_id = blockIdx.x; tile_id < num_tiles; tile_id += gridDim.x) {
    const uint32_t t = tile_id / chunks_per_token;
    const uint32_t c = tile_id % chunks_per_token;
    const uint32_t v_start = c * params.vecs_per_chunk;
    const uint32_t v_end = min(vecs_per_token, v_start + params.vecs_per_chunk);

#pragma unroll
    for (uint32_t step = 1; step < kWorldSize; ++step) {
      const uint32_t dst = (rank + step) % kWorldSize;
      const uint64_t row = static_cast<uint64_t>(dst) * M + t;
      if (tx < K) {
        s_ids[tx] = params.recv_topk_ids[row * K + tx];
      }
      __syncthreads();

      auto* dst_phase_base = static_cast<uint8_t*>(epoch.slot_ptr(/*dst=*/dst, /*src=*/0));
      for (uint32_t k = 0; k < K; ++k) {
        if (s_ids[k] < 0) {
          continue;
        }
        const bf16_t* src_route = params.local_route_out + (row * K + k) * H;
        auto* peer_route = dst_phase_base + (static_cast<uint64_t>(t) * K + k) * H * sizeof(bf16_t);
        for (uint32_t v = v_start + tx; v < v_end; v += kBlockSize) {
          bf16_vec_t vec;
          ptx::ld_global_16B(vec, src_route, v);
          ptx::st_relaxed_16B(vec, peer_route, v);
        }
      }
      __syncthreads();
    }
  }

  // Phase 2: Per-CTA System-Scope Release-Acquire Barrier
  cta_barrier_rel_acq<kWorldSize>(params.semaphores.data(), params.sem_local, params.sem_mc, rank);

  // Phase 3: Strict Ascending Slot-Ordered Weighted FP32 Reduction -> Single Round to BF16
  const float scale = params.routed_scaling_factor;
  const auto* local_phase_base = static_cast<const uint8_t*>(epoch.slot_ptr(/*dst=*/rank, /*src=*/0));
  for (uint32_t tile_id = blockIdx.x; tile_id < num_tiles; tile_id += gridDim.x) {
    const uint32_t t = tile_id / chunks_per_token;
    const uint32_t c = tile_id % chunks_per_token;
    const uint32_t v_start = c * params.vecs_per_chunk;
    const uint32_t v_end = min(vecs_per_token, v_start + params.vecs_per_chunk);

    if (tx < K) {
      s_ids[tx] = params.orig_topk_ids[static_cast<uint64_t>(t) * K + tx];
      s_weights[tx] = params.orig_topk_weights[static_cast<uint64_t>(t) * K + tx];
    }
    __syncthreads();

    const uint64_t self_row = static_cast<uint64_t>(rank) * M + t;
    bf16_t* out_row = params.out + static_cast<uint64_t>(t) * H;

    for (uint32_t v = v_start + tx; v < v_end; v += kBlockSize) {
      fp32x2_t acc[4] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
      // STRICT ascending slot order k = 0 .. K - 1 guarantees 0-ULP determinism.
      for (uint32_t k = 0; k < K; ++k) {
        const int32_t eid = s_ids[k];
        if (eid < 0 || static_cast<uint32_t>(eid) >= params.num_experts) {
          continue;
        }
        const uint32_t owner = static_cast<uint32_t>(eid) / params.experts_per_rank;
        const float w = s_weights[k];
        bf16_vec_t vec;
        if (owner == rank) {
          const bf16_t* self_route = params.local_route_out + (self_row * K + k) * H;
          ptx::ld_global_16B(vec, self_route, v);
        } else {
          const auto* peer_route = local_phase_base + (static_cast<uint64_t>(t) * K + k) * H * sizeof(bf16_t);
          ptx::ld_relaxed_16B(vec, peer_route, v);
        }
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          const auto f = cast<fp32x2_t>(vec[j]);
          acc[j].x = fmaf(f.x, w, acc[j].x);
          acc[j].y = fmaf(f.y, w, acc[j].y);
        }
      }
      bf16_vec_t out_vec;
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        if (scale != 1.0f) {
          acc[j].x *= scale;
          acc[j].y *= scale;
        }
        out_vec[j] = cast<bf16x2_t>(acc[j]);
      }
      ptx::st_global_16B(out_vec, out_row, v);
    }
    __syncthreads();
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  epoch.commit();
}

}  // namespace device::symm_ep

namespace host::symm_ep {

using TensorView = tvm::ffi::TensorView;
using CommunicatorRef = host::distributed::CommunicatorRef;

inline uint32_t ceil_align_128(uint32_t nbytes) {
  return (nbytes + device::symm_ep::kSlotAlignBytes - 1) / device::symm_ep::kSlotAlignBytes *
         device::symm_ep::kSlotAlignBytes;
}

struct LaunchConfig {
  uint32_t grid_size;
  uint32_t block_size;
  uint32_t chunks_per_token;
  uint32_t units_per_chunk;  // groups_per_chunk for dispatch, vecs_per_chunk for combine
};

inline uint32_t get_cached_sm_count() {
  static const uint32_t kNumSM = [] {
    int device = 0;
    CHECK_CUDA(cudaGetDevice(&device));
    return host::runtime::get_sm_count(device);
  }();
  return kNumSM;
}

inline LaunchConfig
choose_dispatch_launch(uint32_t num_tokens, uint32_t hidden_size, uint32_t sem_capacity, bool is_fp8) {
  const uint32_t num_groups = hidden_size / device::symm_ep::kFp8GroupSize;
  const uint32_t max_ctas = std::min(get_cached_sm_count(), sem_capacity);
  CHECK_HOST(max_ctas > 0) << "Pull plane has zero semaphore capacity";

  // Split tokens across CTAs up to max_ctas for exact single-wave load balance when M < max_ctas,
  // keeping at least 4 quant groups (512 cols) per chunk so every warp stays full.
  const uint32_t max_chunks_by_width = std::max(1u, num_groups / 4u);
  const uint32_t max_chunks_1wave = std::max(1u, max_ctas / num_tokens);
  const uint32_t chunks_per_token = std::min(max_chunks_by_width, max_chunks_1wave);
  const uint32_t groups_per_chunk = div_ceil(num_groups, chunks_per_token);

  uint32_t block_size = 256u;
  if (groups_per_chunk <= 4u) {
    block_size = is_fp8 ? 32u : 64u;
  } else if (groups_per_chunk <= 8u) {
    block_size = is_fp8 ? 64u : 128u;
  } else if (groups_per_chunk <= 16u) {
    block_size = 128u;
  } else if (num_tokens >= 64u && !is_fp8) {
    block_size = 512u;
  } else {
    block_size = 256u;
  }

  const uint32_t num_tiles = num_tokens * chunks_per_token;
  const uint32_t grid_size = std::max(1u, std::min(max_ctas, num_tiles));
  return {grid_size, block_size, chunks_per_token, groups_per_chunk};
}

inline LaunchConfig choose_combine_launch(uint32_t num_tokens, uint32_t hidden_size, uint32_t sem_capacity) {
  const uint32_t vecs_per_token = hidden_size / 8;
  const uint32_t max_ctas = std::min(get_cached_sm_count(), sem_capacity);
  CHECK_HOST(max_ctas > 0) << "Pull plane has zero semaphore capacity";

  const uint32_t max_chunks_by_width = std::max(1u, vecs_per_token / 64u);
  const uint32_t max_chunks_1wave = std::max(1u, max_ctas / num_tokens);
  const uint32_t chunks_per_token = std::min(max_chunks_by_width, max_chunks_1wave);
  const uint32_t vecs_per_chunk = div_ceil(vecs_per_token, chunks_per_token);

  uint32_t block_size = 256u;
  if (vecs_per_chunk <= 64u) {
    block_size = 64u;
  } else if (vecs_per_chunk <= 256u) {
    block_size = 128u;
  } else if (num_tokens >= 64u) {
    block_size = 512u;
  } else {
    block_size = 256u;
  }

  const uint32_t num_tiles = num_tokens * chunks_per_token;
  const uint32_t grid_size = std::max(1u, std::min(max_ctas, num_tiles));
  return {grid_size, block_size, chunks_per_token, vecs_per_chunk};
}

template <uint32_t kWorldSize, bool kUsePDL>
struct SymmEPKernel {
  static_assert(
      kWorldSize >= 2 && kWorldSize <= 32, "SymmEP uses a 32-bit rank bitmask and requires 2 <= kWorldSize <= 32");

  template <bool kFp8>
  static void run_dispatch(
      CommunicatorRef comm,
      TensorView x,
      TensorView topk_ids,
      TensorView topk_weights,
      TensorView recv_x,
      tvm::ffi::Optional<TensorView> recv_x_scale,
      TensorView recv_topk_ids,
      TensorView recv_topk_weights,
      TensorView recv_active_mask,
      int64_t num_experts) {
    const auto& push = comm->get_push_obj();
    const auto& pull = comm->get_pull_obj();
    CHECK_HOST(push.world_size == kWorldSize) << push.world_size << " != " << kWorldSize;
    CHECK_HOST(pull.world_size == kWorldSize) << pull.world_size << " != " << kWorldSize;

    auto M = SymbolicSize{"num_tokens"};
    auto H = SymbolicSize{"hidden_size"};
    auto K = SymbolicSize{"top_k"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(x);
    TensorMatcher({M, K}).with_dtype<int32_t>().with_device(device_).verify(topk_ids);
    TensorMatcher({M, K}).with_dtype<float>().with_device(device_).verify(topk_weights);

    const uint32_t num_tokens = static_cast<uint32_t>(M.unwrap());
    const uint32_t hidden_size = static_cast<uint32_t>(H.unwrap());
    const uint32_t top_k = static_cast<uint32_t>(K.unwrap());
    const int64_t total_recv = static_cast<int64_t>(kWorldSize) * num_tokens;

    CHECK_HOST(hidden_size > 0 && hidden_size % device::symm_ep::kFp8GroupSize == 0)
        << "hidden_size must be a positive multiple of 128, got " << hidden_size;
    CHECK_HOST(top_k > 0 && top_k <= device::symm_ep::kMaxTopK) << "top_k must be in [1, 32], got " << top_k;
    CHECK_HOST(num_experts > 0 && num_experts % kWorldSize == 0)
        << "num_experts (" << num_experts << ") must be a positive multiple of world_size (" << kWorldSize << ")";

    if constexpr (kFp8) {
      TensorMatcher({total_recv, hidden_size}).with_dtype<fp8_e4m3_t>().with_device(device_).verify(recv_x);
      CHECK_HOST(recv_x_scale.has_value()) << "FP8 dispatch requires recv_x_scale";
      TensorMatcher({total_recv, static_cast<int64_t>(hidden_size / device::symm_ep::kFp8GroupSize)})
          .with_dtype<float>()
          .with_device(device_)
          .verify(recv_x_scale.value());
    } else {
      TensorMatcher({total_recv, hidden_size}).with_dtype<bf16_t>().with_device(device_).verify(recv_x);
    }
    TensorMatcher({total_recv, top_k}).with_dtype<int32_t>().with_device(device_).verify(recv_topk_ids);
    TensorMatcher({total_recv, top_k}).with_dtype<float>().with_device(device_).verify(recv_topk_weights);
    TensorMatcher({total_recv}).with_dtype<uint8_t>().with_device(device_).verify(recv_active_mask);

    if (num_tokens == 0) {
      return;
    }

    const auto cfg = choose_dispatch_launch(num_tokens, hidden_size, pull.capacity, kFp8);
    const uint32_t num_tiles = num_tokens * cfg.chunks_per_token;
    const uint32_t num_groups = hidden_size / device::symm_ep::kFp8GroupSize;

    const uint32_t payload_bytes = kFp8 ? (num_tokens * hidden_size) : (num_tokens * hidden_size * sizeof(bf16_t));
    const uint32_t scale_offset = ceil_align_128(payload_bytes);
    const uint32_t scale_bytes = kFp8 ? (num_tokens * num_groups * sizeof(float)) : 0u;
    const uint32_t ids_offset = ceil_align_128(scale_offset + scale_bytes);
    const uint32_t ids_bytes = num_tokens * top_k * sizeof(int32_t);
    const uint32_t weights_offset = ceil_align_128(ids_offset + ids_bytes);
    const uint32_t weights_bytes = num_tokens * top_k * sizeof(float);
    const uint32_t tile_active_offset = ceil_align_128(weights_offset + weights_bytes);
    const uint32_t total_slot_bytes = ceil_align_128(tile_active_offset + num_tiles * sizeof(uint32_t));

    auto push_ws = push.get_workspace<kWorldSize>(total_slot_bytes);
    std::array<device::distributed::Semaphore*, kWorldSize> sem_ptrs{};
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      sem_ptrs[i] = pull.semaphores[i];
    }

    const auto params = device::symm_ep::DispatchParams<kWorldSize>{
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .topk_weights = static_cast<const float*>(topk_weights.data_ptr()),
        .recv_x = recv_x.data_ptr(),
        .recv_x_scale = kFp8 ? static_cast<float*>(recv_x_scale.value().data_ptr()) : nullptr,
        .recv_topk_ids = static_cast<int32_t*>(recv_topk_ids.data_ptr()),
        .recv_topk_weights = static_cast<float*>(recv_topk_weights.data_ptr()),
        .recv_active_mask = static_cast<uint8_t*>(recv_active_mask.data_ptr()),
        .push_ws = push_ws,
        .semaphores = sem_ptrs,
        .sem_local = pull.semaphores[push.rank],
        .sem_mc = pull.mc_semaphore,
        .rank = push.rank,
        .num_tokens = num_tokens,
        .hidden_size = hidden_size,
        .top_k = top_k,
        .num_experts = static_cast<uint32_t>(num_experts),
        .experts_per_rank = static_cast<uint32_t>(num_experts / kWorldSize),
        .chunks_per_token = cfg.chunks_per_token,
        .groups_per_chunk = cfg.units_per_chunk,
        .scale_offset = scale_offset,
        .ids_offset = ids_offset,
        .weights_offset = weights_offset,
        .tile_active_offset = tile_active_offset,
    };

    const auto dev = device_.unwrap();
    if (cfg.block_size == 32u) {
      LaunchKernel(cfg.grid_size, 32u, dev)
          .enable_pdl(kUsePDL)(device::symm_ep::symm_ep_dispatch_kernel<kWorldSize, 32u, kFp8, kUsePDL>, params);
    } else if (cfg.block_size == 64u) {
      LaunchKernel(cfg.grid_size, 64u, dev)
          .enable_pdl(kUsePDL)(device::symm_ep::symm_ep_dispatch_kernel<kWorldSize, 64u, kFp8, kUsePDL>, params);
    } else if (cfg.block_size == 128u) {
      LaunchKernel(cfg.grid_size, 128u, dev)
          .enable_pdl(kUsePDL)(device::symm_ep::symm_ep_dispatch_kernel<kWorldSize, 128u, kFp8, kUsePDL>, params);
    } else if (cfg.block_size == 256u) {
      LaunchKernel(cfg.grid_size, 256u, dev)
          .enable_pdl(kUsePDL)(device::symm_ep::symm_ep_dispatch_kernel<kWorldSize, 256u, kFp8, kUsePDL>, params);
    } else {
      LaunchKernel(cfg.grid_size, 512u, dev)
          .enable_pdl(kUsePDL)(device::symm_ep::symm_ep_dispatch_kernel<kWorldSize, 512u, kFp8, kUsePDL>, params);
    }
  }

  static void dispatch_bf16(
      CommunicatorRef comm,
      TensorView x,
      TensorView topk_ids,
      TensorView topk_weights,
      TensorView recv_x,
      TensorView recv_topk_ids,
      TensorView recv_topk_weights,
      TensorView recv_active_mask,
      int64_t num_experts) {
    run_dispatch<false>(
        comm,
        x,
        topk_ids,
        topk_weights,
        recv_x,
        std::nullopt,
        recv_topk_ids,
        recv_topk_weights,
        recv_active_mask,
        num_experts);
  }

  static void dispatch_fp8_b128(
      CommunicatorRef comm,
      TensorView x,
      TensorView topk_ids,
      TensorView topk_weights,
      TensorView recv_x,
      TensorView recv_x_scale,
      TensorView recv_topk_ids,
      TensorView recv_topk_weights,
      TensorView recv_active_mask,
      int64_t num_experts) {
    run_dispatch<true>(
        comm,
        x,
        topk_ids,
        topk_weights,
        recv_x,
        recv_x_scale,
        recv_topk_ids,
        recv_topk_weights,
        recv_active_mask,
        num_experts);
  }

  static void combine_bf16(
      CommunicatorRef comm,
      TensorView local_out,
      TensorView orig_topk_ids,
      TensorView recv_active_mask,
      TensorView out,
      int64_t num_experts,
      double routed_scaling_factor) {
    const auto& push = comm->get_push_obj();
    const auto& pull = comm->get_pull_obj();
    CHECK_HOST(push.world_size == kWorldSize) << push.world_size << " != " << kWorldSize;
    CHECK_HOST(pull.world_size == kWorldSize) << pull.world_size << " != " << kWorldSize;

    auto M = SymbolicSize{"num_tokens"};
    auto H = SymbolicSize{"hidden_size"};
    auto K = SymbolicSize{"top_k"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(out);
    TensorMatcher({M, K}).with_dtype<int32_t>().with_device(device_).verify(orig_topk_ids);

    const uint32_t num_tokens = static_cast<uint32_t>(M.unwrap());
    const uint32_t hidden_size = static_cast<uint32_t>(H.unwrap());
    const uint32_t top_k = static_cast<uint32_t>(K.unwrap());
    const int64_t total_recv = static_cast<int64_t>(kWorldSize) * num_tokens;

    CHECK_HOST(hidden_size > 0 && hidden_size % 8 == 0) << "hidden_size must be a multiple of 8";
    CHECK_HOST(top_k > 0 && top_k <= device::symm_ep::kMaxTopK) << "top_k must be in [1, 32]";
    CHECK_HOST(num_experts > 0 && num_experts % kWorldSize == 0)
        << "num_experts must be a positive multiple of world_size";

    TensorMatcher({total_recv, hidden_size}).with_dtype<bf16_t>().with_device(device_).verify(local_out);
    TensorMatcher({total_recv}).with_dtype<uint8_t>().with_device(device_).verify(recv_active_mask);

    if (num_tokens == 0) {
      return;
    }

    const uint32_t total_slot_bytes = ceil_align_128(num_tokens * hidden_size * sizeof(bf16_t));
    auto push_ws = push.get_workspace<kWorldSize>(total_slot_bytes);
    std::array<device::distributed::Semaphore*, kWorldSize> sem_ptrs{};
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      sem_ptrs[i] = pull.semaphores[i];
    }

    const auto cfg = choose_combine_launch(num_tokens, hidden_size, pull.capacity);
    const auto params = device::symm_ep::CombineParams<kWorldSize>{
        .local_out = static_cast<const bf16_t*>(local_out.data_ptr()),
        .orig_topk_ids = static_cast<const int32_t*>(orig_topk_ids.data_ptr()),
        .recv_active_mask = static_cast<const uint8_t*>(recv_active_mask.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .push_ws = push_ws,
        .semaphores = sem_ptrs,
        .sem_local = pull.semaphores[push.rank],
        .sem_mc = pull.mc_semaphore,
        .rank = push.rank,
        .num_tokens = num_tokens,
        .hidden_size = hidden_size,
        .top_k = top_k,
        .num_experts = static_cast<uint32_t>(num_experts),
        .experts_per_rank = static_cast<uint32_t>(num_experts / kWorldSize),
        .chunks_per_token = cfg.chunks_per_token,
        .vecs_per_chunk = cfg.units_per_chunk,
        .routed_scaling_factor = static_cast<float>(routed_scaling_factor),
    };

    const auto dev = device_.unwrap();
    if (cfg.block_size == 64u) {
      LaunchKernel(cfg.grid_size, 64u, dev)
          .enable_pdl(kUsePDL)(device::symm_ep::symm_ep_combine_bf16_kernel<kWorldSize, 64u, kUsePDL>, params);
    } else if (cfg.block_size == 128u) {
      LaunchKernel(cfg.grid_size, 128u, dev)
          .enable_pdl(kUsePDL)(device::symm_ep::symm_ep_combine_bf16_kernel<kWorldSize, 128u, kUsePDL>, params);
    } else if (cfg.block_size == 256u) {
      LaunchKernel(cfg.grid_size, 256u, dev)
          .enable_pdl(kUsePDL)(device::symm_ep::symm_ep_combine_bf16_kernel<kWorldSize, 256u, kUsePDL>, params);
    } else {
      LaunchKernel(cfg.grid_size, 512u, dev)
          .enable_pdl(kUsePDL)(device::symm_ep::symm_ep_combine_bf16_kernel<kWorldSize, 512u, kUsePDL>, params);
    }
  }

  static void combine_routes_bf16(
      CommunicatorRef comm,
      TensorView local_route_out,
      TensorView orig_topk_ids,
      TensorView orig_topk_weights,
      TensorView recv_topk_ids,
      TensorView out,
      int64_t num_experts,
      double routed_scaling_factor) {
    const auto& push = comm->get_push_obj();
    const auto& pull = comm->get_pull_obj();
    CHECK_HOST(push.world_size == kWorldSize) << push.world_size << " != " << kWorldSize;
    CHECK_HOST(pull.world_size == kWorldSize) << pull.world_size << " != " << kWorldSize;

    auto M = SymbolicSize{"num_tokens"};
    auto H = SymbolicSize{"hidden_size"};
    auto K = SymbolicSize{"top_k"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(out);
    TensorMatcher({M, K}).with_dtype<int32_t>().with_device(device_).verify(orig_topk_ids);
    TensorMatcher({M, K}).with_dtype<float>().with_device(device_).verify(orig_topk_weights);

    const uint32_t num_tokens = static_cast<uint32_t>(M.unwrap());
    const uint32_t hidden_size = static_cast<uint32_t>(H.unwrap());
    const uint32_t top_k = static_cast<uint32_t>(K.unwrap());
    const int64_t total_recv = static_cast<int64_t>(kWorldSize) * num_tokens;

    CHECK_HOST(hidden_size > 0 && hidden_size % 8 == 0) << "hidden_size must be a multiple of 8";
    CHECK_HOST(top_k > 0 && top_k <= device::symm_ep::kMaxTopK) << "top_k must be in [1, 32]";
    CHECK_HOST(num_experts > 0 && num_experts % kWorldSize == 0)
        << "num_experts must be a positive multiple of world_size";

    TensorMatcher({total_recv, top_k, hidden_size}).with_dtype<bf16_t>().with_device(device_).verify(local_route_out);
    TensorMatcher({total_recv, top_k}).with_dtype<int32_t>().with_device(device_).verify(recv_topk_ids);

    if (num_tokens == 0) {
      return;
    }

    const int64_t phase_bytes_needed =
        static_cast<int64_t>(num_tokens) * top_k * hidden_size * static_cast<int64_t>(sizeof(bf16_t));
    const int64_t phase_capacity = static_cast<int64_t>(kWorldSize) * push.slot_bytes;
    CHECK_HOST(phase_bytes_needed <= phase_capacity)
        << "combine_routes_bf16 needs " << phase_bytes_needed << " bytes per phase, but lane holds " << phase_capacity;

    auto push_ws = push.get_workspace<kWorldSize>(/*size=*/0);
    std::array<device::distributed::Semaphore*, kWorldSize> sem_ptrs{};
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      sem_ptrs[i] = pull.semaphores[i];
    }

    const auto cfg = choose_combine_launch(num_tokens, hidden_size, pull.capacity);
    const auto params = device::symm_ep::CombineRoutesParams<kWorldSize>{
        .local_route_out = static_cast<const bf16_t*>(local_route_out.data_ptr()),
        .orig_topk_ids = static_cast<const int32_t*>(orig_topk_ids.data_ptr()),
        .orig_topk_weights = static_cast<const float*>(orig_topk_weights.data_ptr()),
        .recv_topk_ids = static_cast<const int32_t*>(recv_topk_ids.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .push_ws = push_ws,
        .semaphores = sem_ptrs,
        .sem_local = pull.semaphores[push.rank],
        .sem_mc = pull.mc_semaphore,
        .rank = push.rank,
        .num_tokens = num_tokens,
        .hidden_size = hidden_size,
        .top_k = top_k,
        .num_experts = static_cast<uint32_t>(num_experts),
        .experts_per_rank = static_cast<uint32_t>(num_experts / kWorldSize),
        .chunks_per_token = cfg.chunks_per_token,
        .vecs_per_chunk = cfg.units_per_chunk,
        .routed_scaling_factor = static_cast<float>(routed_scaling_factor),
    };

    const auto dev = device_.unwrap();
    if (cfg.block_size == 64u) {
      LaunchKernel(cfg.grid_size, 64u, dev)
          .enable_pdl(kUsePDL)(device::symm_ep::symm_ep_combine_routes_bf16_kernel<kWorldSize, 64u, kUsePDL>, params);
    } else if (cfg.block_size == 128u) {
      LaunchKernel(cfg.grid_size, 128u, dev)
          .enable_pdl(kUsePDL)(device::symm_ep::symm_ep_combine_routes_bf16_kernel<kWorldSize, 128u, kUsePDL>, params);
    } else if (cfg.block_size == 256u) {
      LaunchKernel(cfg.grid_size, 256u, dev)
          .enable_pdl(kUsePDL)(device::symm_ep::symm_ep_combine_routes_bf16_kernel<kWorldSize, 256u, kUsePDL>, params);
    } else {
      LaunchKernel(cfg.grid_size, 512u, dev)
          .enable_pdl(kUsePDL)(device::symm_ep::symm_ep_combine_routes_bf16_kernel<kWorldSize, 512u, kUsePDL>, params);
    }
  }
};

}  // namespace host::symm_ep

}  // namespace sglang
