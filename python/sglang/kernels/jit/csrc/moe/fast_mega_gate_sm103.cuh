// SM103a (GB300) adaptive 1-wave LDG.256 MegaGate (N=384, K=5120, BF16->FP32) +
// Blackwell hardware-reduce Top-K with restrained PDL chaining.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>
#include <sgl_kernel/ptx/mma.cuh>
#include <sgl_kernel/ptx/tcgen05.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <optional>

namespace sglang {

namespace device::fast_mega_gate {

inline constexpr uint32_t kNumExperts = 384u;
inline constexpr uint32_t kDraftNumExperts = 128u;
inline constexpr uint32_t kHiddenSize = 5120u;
inline constexpr uint32_t kTileN = 16u;
inline constexpr uint32_t kNumNTiles = kNumExperts / kTileN;
inline constexpr uint32_t kChunkK = 64u;
inline constexpr uint32_t kUmmaBlockK = 64u;
inline constexpr uint32_t kUmmaK = 16u;
inline constexpr uint32_t kUmmaTotalKBlocks = kHiddenSize / kUmmaBlockK;
inline constexpr uint32_t kFusedWarps = 8u;
inline constexpr uint32_t kFusedThreads = kFusedWarps * 32u;
inline constexpr uint32_t kScoreBarrierLineU64 = 16u;
inline constexpr uint32_t kScoreBarrierMaxCtas = 64u;
inline constexpr uint32_t kTopKBlockThreads = 384u;
inline constexpr uint32_t kTopKNumWarps = kTopKBlockThreads / kWarpThreads;
inline constexpr int32_t kLowMMaxTokens = 192;
inline constexpr int32_t kHighMMaxTokens = 1024;
inline constexpr int64_t kEplbReplicaStride = 23333;

using tcgen05 = device::ptx::TCGen05<1>;

struct alignas(32) U32x8 {
  uint32_t v[8];
};

SGL_DEVICE U32x8 ldg256(void const* ptr) {
  U32x8 res;
  asm volatile("ld.global.nc.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
               : "=r"(res.v[0]),
                 "=r"(res.v[1]),
                 "=r"(res.v[2]),
                 "=r"(res.v[3]),
                 "=r"(res.v[4]),
                 "=r"(res.v[5]),
                 "=r"(res.v[6]),
                 "=r"(res.v[7])
               : "l"(ptr));
  return res;
}

SGL_DEVICE uint64_t get_grid_id() {
  uint64_t id;
  asm volatile("mov.u64 %0, %%gridid;" : "=l"(id));
  return id;
}

SGL_DEVICE void st_release_gpu_u64(uint64_t* const ptr, uint64_t const val) {
  asm volatile("st.release.gpu.global.u64 [%0], %1;" ::"l"(ptr), "l"(val) : "memory");
}

SGL_DEVICE uint64_t ld_acquire_gpu_u64(uint64_t const* const ptr) {
  uint64_t val;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
  return val;
}

SGL_DEVICE void red_release_gpu_add_u64(uint64_t* const ptr, uint64_t const val) {
  asm volatile("red.release.gpu.global.add.u64 [%0], %1;" ::"l"(ptr), "l"(val) : "memory");
}

SGL_DEVICE float ds_sqrtsoftplus(float const x) {
  float const sp = (x > 20.0f) ? x : __logf(1.0f + __expf(x));
  return sqrtf(fmaxf(sp, 0.0f));
}

SGL_DEVICE uint32_t float_to_key(float const v) {
  uint32_t const bits = __float_as_uint(v);
  uint32_t const k = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
  return k == 0u ? 1u : k;
}

}  // namespace device::fast_mega_gate

template <uint32_t kNumWarps, uint32_t kClusterSize, uint32_t kMTiles, bool kUsePDL>
__global__ __launch_bounds__(kNumWarps * 32u, kNumWarps <= 8u ? 2 : 1) void fast_mega_gate_mma_kernel(
    bf16_t const* __restrict__ x,
    bf16_t const* __restrict__ w,
    float* __restrict__ out,
    int32_t const num_tokens,
    int64_t const stride_x) {
  using namespace device;
  using namespace device::fast_mega_gate;

  constexpr uint32_t kNumChunks = kHiddenSize / kChunkK;
  constexpr uint32_t kNumSplits = kNumWarps * kClusterSize;
  constexpr uint32_t kMaxChunks = (kNumChunks + kNumSplits - 1u) / kNumSplits;
  constexpr bool kEvenSplit = (kNumChunks % kNumSplits) == 0u;
  constexpr uint32_t kNumTokens = kMTiles * 8u;
  constexpr uint32_t kNumOutputs = kNumTokens * kTileN;
  constexpr uint32_t kSlice = (kNumOutputs + kClusterSize - 1u) / kClusterSize;
  static_assert(kNumSplits <= kNumChunks, "every warp split must process at least one K chunk");

  __shared__ alignas(16) float s_partial[kNumWarps][kNumOutputs];
  __shared__ float s_inbox[kClusterSize][kClusterSize > 1u ? kSlice : 1u];
  __shared__ alignas(8) uint64_t s_bar;

  uint32_t const tid = threadIdx.x;
  uint32_t const warp_id = tid >> 5;
  uint32_t const lane_id = tid & 31u;
  uint32_t const g = lane_id >> 2;
  uint32_t const t = lane_id & 3u;
  uint32_t const rank = blockIdx.x % kClusterSize;
  uint32_t const tile = blockIdx.x / kClusterSize;
  uint32_t const token_begin = blockIdx.y * kNumTokens;
  uint32_t const split = rank * kNumWarps + warp_id;
  uint32_t const chunk_begin = split * kNumChunks / kNumSplits;
  uint32_t const num_chunks = (split + 1u) * kNumChunks / kNumSplits - chunk_begin;

  bf16_t const* const w_row = w + static_cast<int64_t>(tile * kTileN + g) * kHiddenSize +
                              static_cast<int64_t>(chunk_begin) * kChunkK + static_cast<int64_t>(t) * 16;
  U32x8 w_reg[kMaxChunks][2];
#pragma unroll
  for (uint32_t c = 0u; c < kMaxChunks; ++c) {
    if (kEvenSplit || c < num_chunks) {
      w_reg[c][0] = ldg256(w_row + static_cast<int64_t>(c) * kChunkK);
      w_reg[c][1] = ldg256(w_row + static_cast<int64_t>(8) * kHiddenSize + static_cast<int64_t>(c) * kChunkK);
    }
  }

  uint32_t const cluster_slice =
      (kClusterSize > 1u && kNumOutputs > rank * kSlice) ? std::min<uint32_t>(kSlice, kNumOutputs - rank * kSlice) : 0u;
  if constexpr (kClusterSize > 1u) {
    if (tid == 0u) {
      ptx::mbar_init(&s_bar, 1u);
      ptx::mbar_arrive_expect_tx(&s_bar, kClusterSize * cluster_slice * static_cast<uint32_t>(sizeof(float)));
      ptx::fence_barrier_init();
    }
    ptx::bar_cluster_arrive_relaxed();
  }

  PDLWaitPrimary<kUsePDL>();

  bf16_t const* x_row[kMTiles];
#pragma unroll
  for (uint32_t i = 0u; i < kMTiles; ++i) {
    int32_t const m = std::min<int32_t>(static_cast<int32_t>(token_begin + i * 8u + g), num_tokens - 1);
    x_row[i] = x + static_cast<int64_t>(m) * stride_x + static_cast<int64_t>(chunk_begin) * kChunkK +
               static_cast<int64_t>(t) * 16;
  }

  float acc[kMTiles][4];
#pragma unroll
  for (uint32_t i = 0u; i < kMTiles; ++i) {
#pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
      acc[i][r] = 0.0f;
    }
  }
#pragma unroll
  for (uint32_t c = 0u; c < kMaxChunks; ++c) {
    if (kEvenSplit || c < num_chunks) {
      U32x8 x_reg[kMTiles];
#pragma unroll
      for (uint32_t i = 0u; i < kMTiles; ++i) {
        x_reg[i] = ldg256(x_row[i] + static_cast<int64_t>(c) * kChunkK);
      }
#pragma unroll
      for (uint32_t s = 0u; s < 4u; ++s) {
        uint32_t const a[4] = {
            w_reg[c][0].v[2u * s],
            w_reg[c][1].v[2u * s],
            w_reg[c][0].v[2u * s + 1u],
            w_reg[c][1].v[2u * s + 1u],
        };
#pragma unroll
        for (uint32_t i = 0u; i < kMTiles; ++i) {
          uint32_t const b[2] = {x_reg[i].v[2u * s], x_reg[i].v[2u * s + 1u]};
          ptx::mma_m16n8k16_bf16(acc[i], a, b);
        }
      }
    }
  }

#pragma unroll
  for (uint32_t i = 0u; i < kMTiles; ++i) {
    *reinterpret_cast<float4*>(&s_partial[warp_id][(i * 32u + lane_id) * 4u]) =
        make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
  }
  __syncthreads();

  auto const cta_sum = [&](uint32_t const o) -> float {
    float sum = s_partial[0][o];
#pragma unroll
    for (uint32_t w_idx = 1u; w_idx < kNumWarps; ++w_idx) {
      sum += s_partial[w_idx][o];
    }
    return sum;
  };

  float* const out_base = out + static_cast<int64_t>(tile * kTileN);
  auto const store = [&](uint32_t const o, float const val) {
    uint32_t const lane = (o >> 2) & 31u;
    uint32_t const tok = token_begin + (o >> 7) * 8u + (lane & 3u) * 2u + (o & 1u);
    uint32_t const row = (lane >> 2) + ((o & 3u) >> 1) * 8u;
    if (static_cast<int32_t>(tok) < num_tokens) {
      out_base[static_cast<int64_t>(tok) * kNumExperts + row] = val;
    }
  };

  if constexpr (kClusterSize == 1u) {
    PDLTriggerSecondary<kUsePDL>();
    for (uint32_t o = tid; o < kNumOutputs; o += kNumWarps * 32u) {
      store(o, cta_sum(o));
    }
  } else {
    ptx::bar_cluster_wait_acquire();
    uint32_t const inbox = ptx::to_shared(&s_inbox[rank][0]);
    uint32_t const bar = ptx::to_shared(&s_bar);
    for (uint32_t o = tid; o < kNumOutputs; o += kNumWarps * 32u) {
      uint32_t const dst = o / kSlice;
      uint32_t const byte_off = (o % kSlice) * static_cast<uint32_t>(sizeof(float));
      ptx::st_async_4B(ptx::mapa_shared(inbox + byte_off, dst), cta_sum(o), ptx::mapa_shared(bar, dst));
    }
    ptx::mbar_wait_parity_cluster(&s_bar, 0u);
    PDLTriggerSecondary<kUsePDL>();
    for (uint32_t o = tid; o < cluster_slice; o += kNumWarps * 32u) {
      float sum = s_inbox[0][o];
#pragma unroll
      for (uint32_t r = 1u; r < kClusterSize; ++r) {
        sum += s_inbox[r][o];
      }
      store(rank * kSlice + o, sum);
    }
  }
}

template <uint32_t kTopK, typename MapT, bool kUsePDL>
__global__ __launch_bounds__(device::fast_mega_gate::kTopKBlockThreads) void fast_mega_gate_topk_hw_kernel(
    float const* __restrict__ logits,
    float const* __restrict__ bias,
    float const* __restrict__ img_bias,
    bool const* __restrict__ img_mask,
    bool const* __restrict__ valid_mask,
    MapT const* __restrict__ to_phys,
    int32_t const* __restrict__ log_cnt,
    int64_t* __restrict__ topk_idx,
    float* __restrict__ topk_weights,
    int32_t const map_stride,
    int32_t const ep_rank,
    float const scale_factor) {
  using namespace device;
  using namespace device::fast_mega_gate;

  int32_t const row = static_cast<int32_t>(blockIdx.x);
  uint32_t const e = threadIdx.x;
  uint32_t const warp = e >> 5;
  uint32_t const lane = e & 31u;

  float const b_main = (bias != nullptr) ? bias[e] : 0.0f;
  float const b_alt = (img_bias != nullptr) ? img_bias[e] : b_main;

  PDLWaitPrimary<kUsePDL>();

  if (valid_mask != nullptr && !valid_mask[row]) {
    PDLTriggerSecondary<kUsePDL>();
    if (e < kTopK) {
      topk_idx[static_cast<int64_t>(row) * kTopK + e] = -1;
      topk_weights[static_cast<int64_t>(row) * kTopK + e] = 0.0f;
    }
    return;
  }

  float const b = ((img_mask != nullptr) && img_mask[row]) ? b_alt : b_main;
  float const act = ds_sqrtsoftplus(logits[static_cast<int64_t>(row) * kNumExperts + e]);
  uint32_t key = float_to_key(act + b);

  __shared__ uint32_t sm_key[kTopKNumWarps * kTopK];
  __shared__ uint32_t sm_id[kTopKNumWarps * kTopK];
  __shared__ float sm_act[kTopKNumWarps * kTopK];

#pragma unroll
  for (uint32_t k = 0u; k < kTopK; ++k) {
    uint32_t const top = __reduce_max_sync(0xFFFFFFFFu, key);
    uint32_t const eq = __ballot_sync(0xFFFFFFFFu, key == top);
    uint32_t const win_lane = static_cast<uint32_t>(__ffs(static_cast<int32_t>(eq)) - 1);
    if (lane == win_lane) {
      sm_key[warp * kTopK + k] = key;
      sm_id[warp * kTopK + k] = e;
      sm_act[warp * kTopK + k] = act;
      key = 0u;
    }
  }
  __syncthreads();
  if (warp != 0u) {
    return;
  }

  constexpr uint32_t kNumCandidates = kTopKNumWarps * kTopK;
  constexpr uint32_t kSlots = (kNumCandidates + 31u) / 32u;
  uint32_t ck[kSlots];
  uint32_t ci[kSlots];
#pragma unroll
  for (uint32_t j = 0u; j < kSlots; ++j) {
    uint32_t const c = lane + 32u * j;
    ck[j] = (c < kNumCandidates) ? sm_key[c] : 0u;
    ci[j] = (c < kNumCandidates) ? sm_id[c] : kNumExperts;
  }

  float sum = 0.0f;
  float w = 0.0f;
  uint32_t le = 0u;
#pragma unroll
  for (uint32_t k = 0u; k < kTopK; ++k) {
    uint32_t best = ck[0];
#pragma unroll
    for (uint32_t j = 1u; j < kSlots; ++j) {
      best = std::max<uint32_t>(best, ck[j]);
    }
    uint32_t const top = __reduce_max_sync(0xFFFFFFFFu, best);
    uint32_t mine = 0xFFFFFFFFu;
#pragma unroll
    for (uint32_t j = 0u; j < kSlots; ++j) {
      if (ck[j] == top) {
        mine = std::min<uint32_t>(mine, ci[j]);
      }
    }
    uint32_t const id = __reduce_min_sync(0xFFFFFFFFu, mine);
    int32_t slot = -1;
#pragma unroll
    for (uint32_t j = 0u; j < kSlots; ++j) {
      if (ck[j] == top && ci[j] == id) {
        slot = static_cast<int32_t>(lane + 32u * j);
        ck[j] = 0u;
      }
    }
    uint32_t const owner = __ballot_sync(0xFFFFFFFFu, slot >= 0);
    int32_t const src = __shfl_sync(0xFFFFFFFFu, slot, __ffs(static_cast<int32_t>(owner)) - 1);
    float const act_k = sm_act[src];
    sum += act_k;
    if (lane == k) {
      w = act_k;
      le = id;
    }
  }

  // Release dependent mega_moe after reduction so downstream CTAs do not starve gate SMs.
  PDLTriggerSecondary<kUsePDL>();

  if (lane < kTopK) {
    w = w / (sum + 1e-20f) * scale_factor;
    int64_t pe = static_cast<int64_t>(le);
    if (to_phys != nullptr) {
      int32_t const cnt = (log_cnt != nullptr) ? log_cnt[le] : 1;
      int64_t const slot =
          (cnt > 1) ? ((static_cast<int64_t>(ep_rank) + static_cast<int64_t>(row) * kEplbReplicaStride) % cnt) : 0;
      pe = static_cast<int64_t>(to_phys[static_cast<int64_t>(le) * map_stride + slot]);
    }
    topk_idx[static_cast<int64_t>(row) * kTopK + lane] = pe;
    topk_weights[static_cast<int64_t>(row) * kTopK + lane] = w;
  }
}

template <uint32_t kBlockM, uint32_t kStages>
struct FusedUmmaSmem {
  static constexpr uint32_t kUmmaM = 128u;
  static constexpr uint32_t kWTileBytes = kUmmaM * device::fast_mega_gate::kUmmaBlockK * 2u;
  static constexpr uint32_t kXTileBytes = kBlockM * device::fast_mega_gate::kUmmaBlockK * 2u;
  static constexpr uint32_t kTmemCols = (kBlockM <= 32u) ? 32u : ((kBlockM <= 64u) ? 64u : 128u);
  static_assert(kWTileBytes % 1024u == 0u && kXTileBytes % 1024u == 0u);
  static_assert(kBlockM % 16u == 0u && kBlockM <= 128u);

  uint8_t w[kStages][kWTileBytes];
  uint8_t x[kStages][kXTileBytes];
  uint64_t w_full_bar[kStages];
  uint64_t x_full_bar[kStages];
  uint64_t mma_empty_bar[kStages];
  uint64_t acc_full;
  uint32_t tmem_base;
};

template <
    uint32_t kBlockM,
    uint32_t kStages,
    uint32_t kPreloadW,
    uint32_t kSplits,
    uint32_t kExperts,
    uint32_t kTopK,
    typename MapT,
    bool kUsePDL>
__global__ void __launch_bounds__(device::fast_mega_gate::kFusedThreads, 1) fast_mega_gate_fused_umma_kernel(
    __grid_constant__ CUtensorMap const map_w,
    __grid_constant__ CUtensorMap const map_x,
    float* __restrict__ const scratch,
    uint64_t* __restrict__ const score_barriers,
    float const* __restrict__ const bias,
    float const* __restrict__ const img_bias,
    bool const* __restrict__ const img_mask,
    bool const* __restrict__ const valid_mask,
    MapT const* __restrict__ const to_phys,
    int32_t const* __restrict__ const log_cnt,
    int64_t* __restrict__ const topk_idx,
    float* __restrict__ const topk_weights,
    int32_t const num_tokens,
    int32_t const map_stride,
    int32_t const ep_rank,
    float const scale_factor) {
  using namespace device::fast_mega_gate;
  using Smem = FusedUmmaSmem<kBlockM, kStages>;

  static constexpr uint32_t kGridN = kExperts / 128u;
  static constexpr uint32_t kLogicalCtas = kGridN * kSplits;
  static constexpr uint32_t kWaves = kExperts / 128u;
  static_assert(kLogicalCtas < kScoreBarrierMaxCtas);
  static_assert(kPreloadW <= kStages);

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  Smem& smem = *reinterpret_cast<Smem*>(smem_raw);

  uint32_t const tid = static_cast<uint32_t>(threadIdx.x);
  uint32_t const warp_id = tid >> 5;
  uint32_t const lane_id = tid & 31u;

  uint32_t const n_block = static_cast<uint32_t>(blockIdx.x);
  uint32_t const split_idx = static_cast<uint32_t>(blockIdx.y);
  uint32_t const m_block = static_cast<uint32_t>(blockIdx.z);
  int32_t const n_base = static_cast<int32_t>(n_block * 128u);
  int32_t const m_base = static_cast<int32_t>(m_block * kBlockM);
  uint32_t const logical_rank = split_idx * kGridN + n_block;

  uint32_t const kb_start = split_idx * kUmmaTotalKBlocks / kSplits;
  uint32_t const num_k_blocks = (split_idx + 1u) * kUmmaTotalKBlocks / kSplits - kb_start;

  uint64_t* const bar_ptr = score_barriers + static_cast<size_t>(m_block) * kScoreBarrierLineU64;
  uint64_t const bar_base = (get_grid_id() + 1u) * kScoreBarrierMaxCtas;

  if (warp_id == 4u) {
    if (device::warp::elect_one_lane()) {
      device::ptx::prefetch_tensormap(&map_w);
      device::ptx::prefetch_tensormap(&map_x);
#pragma unroll
      for (uint32_t s = 0u; s < kStages; ++s) {
        device::ptx::mbar_init(&smem.w_full_bar[s], 1u);
        device::ptx::mbar_init(&smem.x_full_bar[s], 1u);
        device::ptx::mbar_init(&smem.mma_empty_bar[s], 1u);
      }
      device::ptx::mbar_init(&smem.acc_full, 1u);
      device::ptx::fence_barrier_init();
    }
  } else if (warp_id == 5u) {
    tcgen05::alloc(&smem.tmem_base, Smem::kTmemCols);
    tcgen05::relinquish_alloc_permit();
    tcgen05::fence_before_thread_sync();
  }
  __syncthreads();

  if (warp_id == 4u) {
    if (device::warp::elect_one_lane()) {
      // Bound pre-PDL weight preload so TMA queue stays open for X[0] immediately after PDLWaitPrimary.
      uint64_t const x_policy = device::ptx::createpolicy_evict_first();
      uint32_t const w_preload = std::min<uint32_t>(kPreloadW, num_k_blocks);
      if constexpr (kPreloadW > 0u) {
#pragma unroll
        for (uint32_t kb = 0u; kb < kPreloadW; ++kb) {
          if (kb < w_preload) {
            int32_t const k_coord = static_cast<int32_t>((kb_start + kb) * kUmmaBlockK);
            device::ptx::mbar_arrive_expect_tx(&smem.w_full_bar[kb], Smem::kWTileBytes);
            device::ptx::cp_async_bulk_tensor_2d(smem.w[kb], &map_w, k_coord, n_base, &smem.w_full_bar[kb]);
          }
        }
      }

      device::PDLWaitPrimary<kUsePDL>();

      uint32_t stage = 0u;
      uint32_t phase = 0u;
      for (uint32_t kb = 0u; kb < num_k_blocks; ++kb) {
        if (kb >= kStages) {
          device::ptx::mbar_wait_parity(&smem.mma_empty_bar[stage], phase ^ 1u);
        }
        int32_t const k_coord = static_cast<int32_t>((kb_start + kb) * kUmmaBlockK);
        device::ptx::mbar_arrive_expect_tx(&smem.x_full_bar[stage], Smem::kXTileBytes);
        device::ptx::cp_async_bulk_tensor_2d_hint(
            smem.x[stage], &map_x, k_coord, m_base, &smem.x_full_bar[stage], x_policy);

        if (kb >= w_preload) {
          device::ptx::mbar_arrive_expect_tx(&smem.w_full_bar[stage], Smem::kWTileBytes);
          device::ptx::cp_async_bulk_tensor_2d(smem.w[stage], &map_w, k_coord, n_base, &smem.w_full_bar[stage]);
        }

        if (++stage == kStages) {
          stage = 0u;
          phase ^= 1u;
        }
      }
    }
  } else if (warp_id == 5u) {
    tcgen05::fence_after_thread_sync();
    uint32_t const tmem_base = smem.tmem_base;
    if (device::warp::elect_one_lane()) {
      uint32_t const idesc = tcgen05::make_instr_desc_bf16<128u, kBlockM>().bits;
      auto const desc_w = tcgen05::make_desc_kmajor_sw128(smem.w[0]);
      auto const desc_x = tcgen05::make_desc_kmajor_sw128(smem.x[0]);

      uint32_t stage = 0u;
      uint32_t phase = 0u;
      for (uint32_t kb = 0u; kb < num_k_blocks; ++kb) {
        device::ptx::mbar_wait_parity(&smem.w_full_bar[stage], phase);
        device::ptx::mbar_wait_parity(&smem.x_full_bar[stage], phase);
        tcgen05::fence_after_thread_sync();

#pragma unroll
        for (uint32_t k = 0u; k < kUmmaBlockK / kUmmaK; ++k) {
          auto const dw = desc_w.advance_bytes(stage * Smem::kWTileBytes + k * kUmmaK * 2u);
          auto const dx = desc_x.advance_bytes(stage * Smem::kXTileBytes + k * kUmmaK * 2u);
          uint32_t const accum = ((kb | k) != 0u) ? 1u : 0u;
          tcgen05::mma_f16_ss(tmem_base, dw.bits, dx.bits, idesc, accum);
        }
        tcgen05::commit(&smem.mma_empty_bar[stage]);

        if (++stage == kStages) {
          stage = 0u;
          phase ^= 1u;
        }
      }
      tcgen05::commit(&smem.acc_full);
    }
  } else if (warp_id < 4u) {
    if constexpr (kLogicalCtas > 1u) {
      if (warp_id == 0u && lane_id == 0u) {
        // Gate barrier initialization behind PDLWaitPrimary so back-to-back launches cannot race on bar_ptr.
        device::PDLWaitPrimary<kUsePDL>();
        if (logical_rank == 0u) {
          st_release_gpu_u64(bar_ptr, bar_base);
        } else {
          while (ld_acquire_gpu_u64(bar_ptr) - bar_base >= kLogicalCtas) {
          }
        }
      }
    }

    device::ptx::mbar_wait_parity(&smem.acc_full, 0u);
    tcgen05::fence_after_thread_sync();

    uint32_t const tmem_row = smem.tmem_base + ((warp_id * 32u) << 16);
    uint32_t const expert = static_cast<uint32_t>(n_base) + warp_id * 32u + lane_id;

    static constexpr uint32_t kChunk = 16u;
#pragma unroll
    for (uint32_t t_base = 0u; t_base < kBlockM; t_base += kChunk) {
      if (m_base + static_cast<int32_t>(t_base) < num_tokens) {
        float vals[kChunk];
        tcgen05::ld_32x32b<kChunk>(tmem_row + t_base, vals);
        tcgen05::wait_ld();
#pragma unroll
        for (uint32_t c = 0u; c < kChunk; ++c) {
          int32_t const tok = m_base + static_cast<int32_t>(t_base + c);
          if (tok < num_tokens) {
            int64_t const dst =
                (static_cast<int64_t>(tok) * kSplits + split_idx) * kExperts + static_cast<int64_t>(expert);
            scratch[dst] = vals[c];
          }
        }
      }
    }
    tcgen05::fence_before_thread_sync();
  }

  __syncthreads();
  if (warp_id == 5u) {
    tcgen05::fence_after_thread_sync();
    tcgen05::dealloc(smem.tmem_base, Smem::kTmemCols);
  }
  if constexpr (kLogicalCtas > 1u) {
    if (tid == 0u) {
      red_release_gpu_add_u64(bar_ptr, 1u);
      while (ld_acquire_gpu_u64(bar_ptr) != bar_base + kLogicalCtas) {
      }
    }
    __syncthreads();
  }

  if (tid == 0u) {
    device::PDLTriggerSecondary<kUsePDL>();
  }

  uint32_t const global_warp = logical_rank * kFusedWarps + warp_id;
  uint32_t const total_warps = kLogicalCtas * kFusedWarps;
  if (global_warp >= kBlockM) {
    return;
  }

  for (uint32_t local_tok = global_warp; local_tok < kBlockM; local_tok += total_warps) {
    int32_t const tok = m_base + static_cast<int32_t>(local_tok);
    if (tok >= num_tokens) {
      break;
    }

    if (valid_mask != nullptr && !valid_mask[tok]) {
      if (lane_id < kTopK) {
        topk_idx[static_cast<int64_t>(tok) * kTopK + lane_id] = -1;
        topk_weights[static_cast<int64_t>(tok) * kTopK + lane_id] = 0.0f;
      }
      continue;
    }

    float const* const b_ptr = (img_mask != nullptr && img_mask[tok] && img_bias != nullptr) ? img_bias : bias;
    float const* const tok_base = scratch + static_cast<int64_t>(tok) * kSplits * kExperts;

    float act[kWaves][4];
    uint32_t key[kWaves][4];

#pragma unroll
    for (uint32_t wv = 0u; wv < kWaves; ++wv) {
      uint32_t const e_off = wv * 128u + lane_id * 4u;
      float s0 = 0.0f;
      float s1 = 0.0f;
      float s2 = 0.0f;
      float s3 = 0.0f;
#pragma unroll
      for (uint32_t sp = 0u; sp < kSplits; ++sp) {
        float4 const v = *reinterpret_cast<float4 const*>(tok_base + static_cast<int64_t>(sp) * kExperts + e_off);
        s0 += v.x;
        s1 += v.y;
        s2 += v.z;
        s3 += v.w;
      }

      float4 b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (b_ptr != nullptr) {
        b = *reinterpret_cast<float4 const*>(b_ptr + e_off);
      }

      act[wv][0] = ds_sqrtsoftplus(s0);
      act[wv][1] = ds_sqrtsoftplus(s1);
      act[wv][2] = ds_sqrtsoftplus(s2);
      act[wv][3] = ds_sqrtsoftplus(s3);

      key[wv][0] = float_to_key(act[wv][0] + b.x);
      key[wv][1] = float_to_key(act[wv][1] + b.y);
      key[wv][2] = float_to_key(act[wv][2] + b.z);
      key[wv][3] = float_to_key(act[wv][3] + b.w);
    }

    uint32_t sel_e = 0u;
    float sel_w = 0.0f;
    float sum = 0.0f;

#pragma unroll
    for (uint32_t r = 0u; r < kTopK; ++r) {
      uint32_t best_k = 0u;
      uint32_t best_e = 0xFFFFFFFFu;
      float best_a = 0.0f;
#pragma unroll
      for (uint32_t wv = 0u; wv < kWaves; ++wv) {
        uint32_t const e_base = wv * 128u + lane_id * 4u;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
          if (key[wv][j] > best_k) {
            best_k = key[wv][j];
            best_e = e_base + j;
            best_a = act[wv][j];
          }
        }
      }

      uint32_t const top = __reduce_max_sync(0xFFFFFFFFu, best_k);
      uint32_t const win_e = __reduce_min_sync(0xFFFFFFFFu, (best_k == top) ? best_e : 0xFFFFFFFFu);
      uint32_t const win_lane = (win_e & 127u) >> 2;
      float const win_a = __shfl_sync(0xFFFFFFFFu, best_a, static_cast<int32_t>(win_lane));

      sum += win_a;
      if (lane_id == r) {
        sel_e = win_e;
        sel_w = win_a;
      }

#pragma unroll
      for (uint32_t wv = 0u; wv < kWaves; ++wv) {
        uint32_t const e_base = wv * 128u + lane_id * 4u;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
          if (e_base + j == win_e) {
            key[wv][j] = 0u;
          }
        }
      }
    }

    if (lane_id < kTopK) {
      float const out_w = sel_w / (sum + 1e-20f) * scale_factor;
      int64_t pe = static_cast<int64_t>(sel_e);
      if (to_phys != nullptr) {
        int32_t const cnt = (log_cnt != nullptr) ? log_cnt[sel_e] : 1;
        int64_t const slot =
            (cnt > 1) ? ((static_cast<int64_t>(ep_rank) + static_cast<int64_t>(tok) * kEplbReplicaStride) % cnt) : 0;
        pe = static_cast<int64_t>(to_phys[static_cast<int64_t>(sel_e) * map_stride + slot]);
      }
      topk_idx[static_cast<int64_t>(tok) * kTopK + lane_id] = pe;
      topk_weights[static_cast<int64_t>(tok) * kTopK + lane_id] = out_w;
    }
  }
}

template <bool kUsePDL>
struct FastMegaGateSM103Kernel {
 private:
  template <typename T>
  static T const*
  opt_1d_ptr(tvm::ffi::Optional<tvm::ffi::TensorView> const& opt, int64_t const size, host::SymbolicDevice& dev) {
    if (!opt.has_value()) {
      return nullptr;
    }
    auto const& t = opt.value();
    host::TensorMatcher({size}).with_dtype<T>().with_device(dev).verify(t);
    return static_cast<T const*>(t.data_ptr());
  }

  static bool const* opt_bool_ptr(
      tvm::ffi::Optional<tvm::ffi::TensorView> const& opt, host::SymbolicSize& size, host::SymbolicDevice& dev) {
    if (!opt.has_value()) {
      return nullptr;
    }
    auto const& t = opt.value();
    host::TensorMatcher({size}).with_device(dev).verify(t);
    CHECK_HOST(t.dtype().code == kDLBool && t.dtype().bits == 8) << "mask must be bool";
    return static_cast<bool const*>(t.data_ptr());
  }

  template <uint32_t kBlockM, uint32_t kStages, uint32_t kPreloadW, uint32_t kSplits, uint32_t kExperts>
  static void launch_fused_umma(
      DLDevice const device,
      bf16_t const* const x_ptr,
      bf16_t const* const w_ptr,
      float* const scratch_ptr,
      uint64_t* const bar_ptr,
      float const* const bias_ptr,
      float const* const img_bias_ptr,
      bool const* const img_mask_ptr,
      bool const* const valid_mask_ptr,
      void const* const to_phys_ptr,
      int32_t const* const log_cnt_ptr,
      int64_t* const topk_idx_ptr,
      float* const topk_weights_ptr,
      int32_t const num_tokens,
      int64_t const stride_x,
      int32_t const topk,
      int32_t const map_stride,
      bool const map_i64,
      int32_t const ep_rank,
      float const scale_factor) {
    using namespace host;
    using namespace device::fast_mega_gate;
    using Smem = FusedUmmaSmem<kBlockM, kStages>;
    constexpr std::size_t kSmemBytes = sizeof(Smem);

    uint64_t const x_row_stride_bytes =
        static_cast<uint64_t>((num_tokens == 1) ? static_cast<int64_t>(kHiddenSize) : stride_x) * sizeof(bf16_t);
    CUtensorMap const map_w = host::tma::make_map(
        w_ptr,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        {static_cast<uint64_t>(kHiddenSize), static_cast<uint64_t>(kExperts)},
        {static_cast<uint64_t>(kHiddenSize) * sizeof(bf16_t)},
        {kUmmaBlockK, 128u},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});
    CUtensorMap const map_x = host::tma::make_map(
        x_ptr,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        {static_cast<uint64_t>(kHiddenSize), static_cast<uint64_t>(num_tokens)},
        {x_row_stride_bytes},
        {kUmmaBlockK, kBlockM},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});

    uint32_t const grid_n = kExperts / 128u;
    uint32_t const grid_m = (static_cast<uint32_t>(num_tokens) + kBlockM - 1u) / kBlockM;

    auto const launch = [&]<uint32_t kTopK, typename MapT>() {
      constexpr auto fn =
          fast_mega_gate_fused_umma_kernel<kBlockM, kStages, kPreloadW, kSplits, kExperts, kTopK, MapT, kUsePDL>;
      host::runtime::set_max_dynamic_smem_per_device<fn>(device, kSmemBytes);
      LaunchKernel(dim3(grid_n, kSplits, grid_m), dim3(kFusedThreads), device, kSmemBytes)
          .config({.use_pdl = kUsePDL})(
              fn,
              map_w,
              map_x,
              scratch_ptr,
              bar_ptr,
              bias_ptr,
              img_bias_ptr,
              img_mask_ptr,
              valid_mask_ptr,
              static_cast<MapT const*>(to_phys_ptr),
              log_cnt_ptr,
              topk_idx_ptr,
              topk_weights_ptr,
              num_tokens,
              map_stride,
              ep_rank,
              scale_factor);
    };

    auto const dispatch_topk = [&]<uint32_t kTopK>() {
      if (map_i64) {
        launch.template operator()<kTopK, int64_t>();
      } else {
        launch.template operator()<kTopK, int32_t>();
      }
    };
    if constexpr (kExperts == kDraftNumExperts) {
      if (topk == 3) {
        dispatch_topk.template operator()<3u>();
        return;
      }
    }
    if (topk == 6) {
      dispatch_topk.template operator()<6u>();
    } else {
      CHECK_HOST(topk == 8) << "fast_mega_gate_sm103 unsupported top_k=" << topk << " for experts=" << kExperts;
      dispatch_topk.template operator()<8u>();
    }
  }

 public:
  static void
  run(tvm::ffi::TensorView const x,
      tvm::ffi::TensorView const w,
      tvm::ffi::TensorView const logits,
      tvm::ffi::Optional<tvm::ffi::TensorView> const score_barriers,
      tvm::ffi::Optional<tvm::ffi::TensorView> const bias,
      tvm::ffi::Optional<tvm::ffi::TensorView> const img_bias,
      tvm::ffi::Optional<tvm::ffi::TensorView> const img_mask,
      tvm::ffi::Optional<tvm::ffi::TensorView> const valid_mask,
      tvm::ffi::Optional<tvm::ffi::TensorView> const to_phys,
      tvm::ffi::Optional<tvm::ffi::TensorView> const log_cnt,
      tvm::ffi::TensorView const topk_idx,
      tvm::ffi::TensorView const topk_weights,
      int32_t const ep_rank,
      float const scale_factor) {
    using namespace host;
    using namespace device::fast_mega_gate;

    auto m_sym = SymbolicSize{"num_tokens"};
    auto e_sym = SymbolicSize{"num_experts"};
    auto k_sym = SymbolicSize{"top_k"};
    auto dev_sym = SymbolicDevice{};
    dev_sym.set_options<kDLCUDA>();

    TensorMatcher({m_sym, kHiddenSize})
        .with_strides({-1, 1})
        .with_dtype<bf16_t>()
        .with_device(dev_sym)
        .ensure_alignment(32)
        .verify(x);
    TensorMatcher({e_sym, kHiddenSize}).with_dtype<bf16_t>().with_device(dev_sym).ensure_alignment(32).verify(w);
    TensorMatcher({m_sym, k_sym}).with_dtype<int64_t>().with_device(dev_sym).verify(topk_idx);
    TensorMatcher({m_sym, k_sym}).with_dtype<fp32_t>().with_device(dev_sym).verify(topk_weights);

    int32_t const num_tokens = static_cast<int32_t>(m_sym.unwrap());
    int32_t const num_experts = static_cast<int32_t>(e_sym.unwrap());
    int32_t const topk = static_cast<int32_t>(k_sym.unwrap());
    CHECK_HOST(
        num_experts == static_cast<int32_t>(kNumExperts) || num_experts == static_cast<int32_t>(kDraftNumExperts))
        << "fast_mega_gate_sm103 requires num_experts in {128, 384}, got " << num_experts;
    CHECK_HOST(topk == 3 || topk == 6 || topk == 8) << "fast_mega_gate_sm103 requires top_k in {3, 6, 8}, got " << topk;
    CHECK_HOST(ep_rank >= 0) << "fast_mega_gate_sm103 requires ep_rank >= 0, got " << ep_rank;

    void const* to_phys_ptr = nullptr;
    int32_t map_stride = 0;
    bool map_i64 = false;
    if (to_phys.has_value()) {
      auto const& t = to_phys.value();
      TensorMatcher({num_experts, -1}).with_dtype<int32_t, int64_t>().with_device(dev_sym).verify(t);
      to_phys_ptr = t.data_ptr();
      map_stride = static_cast<int32_t>(t.size(1));
      CHECK_HOST(map_stride > 0) << "fast_mega_gate_sm103: to_phys must have non-zero second dimension";
      map_i64 = host::is_type<int64_t>(t.dtype());
    }

    DLDevice const device = dev_sym.unwrap();
    auto const logits_ptr = static_cast<float*>(logits.data_ptr());
    auto const bias_ptr = opt_1d_ptr<fp32_t>(bias, num_experts, dev_sym);
    auto const img_bias_ptr = opt_1d_ptr<fp32_t>(img_bias, num_experts, dev_sym);
    auto const img_mask_ptr = opt_bool_ptr(img_mask, m_sym, dev_sym);
    auto const valid_mask_ptr = opt_bool_ptr(valid_mask, m_sym, dev_sym);
    auto const log_cnt_ptr = opt_1d_ptr<int32_t>(log_cnt, num_experts, dev_sym);
    if (num_tokens <= 0) {
      return;
    }

    auto const x_ptr = static_cast<bf16_t const*>(x.data_ptr());
    auto const w_ptr = static_cast<bf16_t const*>(w.data_ptr());
    int64_t const stride_x = x.stride(0);
    auto const topk_idx_ptr = static_cast<int64_t*>(topk_idx.data_ptr());
    auto const topk_weights_ptr = static_cast<float*>(topk_weights.data_ptr());

    // Low-M E=384 keeps the verified 1-wave LDG.256 MMA schedule verbatim.
    if (num_experts == static_cast<int32_t>(kNumExperts) && num_tokens <= kLowMMaxTokens && (topk == 6 || topk == 8)) {
      TensorMatcher({m_sym, kNumExperts}).with_dtype<fp32_t>().with_device(dev_sym).verify(logits);

      auto const launch_mma = [&]<uint32_t kNumWarps, uint32_t kClusterSize, uint32_t kMTiles>() {
        uint32_t const grid_y = (static_cast<uint32_t>(num_tokens) + kMTiles * 8u - 1u) / (kMTiles * 8u);
        auto const fn = fast_mega_gate_mma_kernel<kNumWarps, kClusterSize, kMTiles, kUsePDL>;
        if constexpr (kClusterSize > 1u) {
          runtime::init_per_device(device, [fn] {
            CHECK_CUDA(::cudaFuncSetAttribute(fn, ::cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
          });
        }
        auto const cluster =
            kClusterSize > 1u ? std::optional<dim3>{dim3{kClusterSize, 1u, 1u}} : std::optional<dim3>{std::nullopt};
        LaunchKernel(dim3(kNumNTiles * kClusterSize, grid_y, 1u), dim3(kNumWarps * 32u, 1u, 1u), device)
            .config({.use_pdl = kUsePDL, .cluster_dim = cluster})(fn, x_ptr, w_ptr, logits_ptr, num_tokens, stride_x);
      };

      if (num_tokens <= 32) {
        launch_mma.template operator()<8u, 5u, 2u>();
      } else if (num_tokens <= 48) {
        launch_mma.template operator()<8u, 4u, 3u>();
      } else if (num_tokens <= 72) {
        launch_mma.template operator()<16u, 2u, 3u>();
      } else if (num_tokens <= 96) {
        launch_mma.template operator()<16u, 2u, 4u>();
      } else {
        launch_mma.template operator()<16u, 1u, 4u>();
      }

      auto const launch_topk = [&]<uint32_t kTopK, typename MapT>() {
        LaunchKernel(dim3(static_cast<uint32_t>(num_tokens), 1u, 1u), dim3(kTopKBlockThreads, 1u, 1u), device)
            .config({.use_pdl = kUsePDL})(
                fast_mega_gate_topk_hw_kernel<kTopK, MapT, kUsePDL>,
                logits_ptr,
                bias_ptr,
                img_bias_ptr,
                img_mask_ptr,
                valid_mask_ptr,
                static_cast<MapT const*>(to_phys_ptr),
                log_cnt_ptr,
                topk_idx_ptr,
                topk_weights_ptr,
                map_stride,
                ep_rank,
                scale_factor);
      };
      auto const dispatch_topk = [&]<uint32_t kTopK>() {
        if (map_i64) {
          launch_topk.template operator()<kTopK, int64_t>();
        } else {
          launch_topk.template operator()<kTopK, int32_t>();
        }
      };
      if (topk == 6) {
        dispatch_topk.template operator()<6u>();
      } else {
        dispatch_topk.template operator()<8u>();
      }
      return;
    }

    CHECK_HOST(num_tokens <= kHighMMaxTokens)
        << "fast_mega_gate_sm103 fused UMMA requires num_tokens <= " << kHighMMaxTokens << ", got " << num_tokens;
    CHECK_HOST(num_tokens == 1 || (stride_x * static_cast<int64_t>(sizeof(bf16_t))) % 16 == 0)
        << "fast_mega_gate_sm103 fused UMMA requires 16-byte aligned row stride for x";
    CHECK_HOST(logits.ndim() == 1 && host::is_type<fp32_t>(logits.dtype()))
        << "fast_mega_gate_sm103 fused UMMA requires flat fp32 logits workspace";
    CHECK_HOST(reinterpret_cast<uintptr_t>(logits_ptr) % 32 == 0) << "logits workspace must be 32-byte aligned";
    CHECK_HOST(score_barriers.has_value()) << "fast_mega_gate_sm103 fused UMMA requires score_barriers workspace";
    auto const& bar_tv = score_barriers.value();
    CHECK_HOST(bar_tv.ndim() == 1 && host::is_type<int64_t>(bar_tv.dtype()))
        << "fast_mega_gate_sm103 score_barriers must be 1D int64";
    auto const bar_ptr = static_cast<uint64_t*>(bar_tv.data_ptr());
    if (bias_ptr != nullptr) {
      CHECK_HOST(reinterpret_cast<uintptr_t>(bias_ptr) % 16 == 0) << "bias must be 16-byte aligned";
    }
    if (img_bias_ptr != nullptr) {
      CHECK_HOST(reinterpret_cast<uintptr_t>(img_bias_ptr) % 16 == 0) << "img_bias must be 16-byte aligned";
    }

    auto const check_ws = [&](uint32_t const block_m, uint32_t const splits) {
      int64_t const need_logits = static_cast<int64_t>(num_tokens) * splits * num_experts;
      CHECK_HOST(logits.size(0) >= need_logits)
          << "logits workspace too small: need " << need_logits << ", got " << logits.size(0);
      uint32_t const grid_m = (static_cast<uint32_t>(num_tokens) + block_m - 1u) / block_m;
      int64_t const need_bars = static_cast<int64_t>(grid_m) * kScoreBarrierLineU64;
      CHECK_HOST(bar_tv.size(0) >= need_bars)
          << "score_barriers workspace too small: need " << need_bars << ", got " << bar_tv.size(0);
    };

    if (num_experts == static_cast<int32_t>(kNumExperts)) {
      // Goldilocks 168-196 KB SMEM schedules hide cold HBM latency while allowing Early-PDL co-residency with mhc_post.
      if (num_tokens <= 288) {
        check_ws(48u, 8u);
        launch_fused_umma<48u, 8u, 4u, 8u, kNumExperts>(
            device,
            x_ptr,
            w_ptr,
            logits_ptr,
            bar_ptr,
            bias_ptr,
            img_bias_ptr,
            img_mask_ptr,
            valid_mask_ptr,
            to_phys_ptr,
            log_cnt_ptr,
            topk_idx_ptr,
            topk_weights_ptr,
            num_tokens,
            stride_x,
            topk,
            map_stride,
            map_i64,
            ep_rank,
            scale_factor);
      } else if (num_tokens <= 384) {
        check_ws(64u, 8u);
        launch_fused_umma<64u, 7u, 4u, 8u, kNumExperts>(
            device,
            x_ptr,
            w_ptr,
            logits_ptr,
            bar_ptr,
            bias_ptr,
            img_bias_ptr,
            img_mask_ptr,
            valid_mask_ptr,
            to_phys_ptr,
            log_cnt_ptr,
            topk_idx_ptr,
            topk_weights_ptr,
            num_tokens,
            stride_x,
            topk,
            map_stride,
            map_i64,
            ep_rank,
            scale_factor);
      } else if (num_tokens <= 512) {
        check_ws(64u, 6u);
        launch_fused_umma<64u, 7u, 4u, 6u, kNumExperts>(
            device,
            x_ptr,
            w_ptr,
            logits_ptr,
            bar_ptr,
            bias_ptr,
            img_bias_ptr,
            img_mask_ptr,
            valid_mask_ptr,
            to_phys_ptr,
            log_cnt_ptr,
            topk_idx_ptr,
            topk_weights_ptr,
            num_tokens,
            stride_x,
            topk,
            map_stride,
            map_i64,
            ep_rank,
            scale_factor);
      } else if (num_tokens <= 768) {
        check_ws(128u, 8u);
        launch_fused_umma<128u, 6u, 4u, 8u, kNumExperts>(
            device,
            x_ptr,
            w_ptr,
            logits_ptr,
            bar_ptr,
            bias_ptr,
            img_bias_ptr,
            img_mask_ptr,
            valid_mask_ptr,
            to_phys_ptr,
            log_cnt_ptr,
            topk_idx_ptr,
            topk_weights_ptr,
            num_tokens,
            stride_x,
            topk,
            map_stride,
            map_i64,
            ep_rank,
            scale_factor);
      } else if (num_tokens <= 960) {
        check_ws(96u, 5u);
        launch_fused_umma<96u, 7u, 6u, 5u, kNumExperts>(
            device,
            x_ptr,
            w_ptr,
            logits_ptr,
            bar_ptr,
            bias_ptr,
            img_bias_ptr,
            img_mask_ptr,
            valid_mask_ptr,
            to_phys_ptr,
            log_cnt_ptr,
            topk_idx_ptr,
            topk_weights_ptr,
            num_tokens,
            stride_x,
            topk,
            map_stride,
            map_i64,
            ep_rank,
            scale_factor);
      } else {
        check_ws(128u, 6u);
        launch_fused_umma<128u, 6u, 4u, 6u, kNumExperts>(
            device,
            x_ptr,
            w_ptr,
            logits_ptr,
            bar_ptr,
            bias_ptr,
            img_bias_ptr,
            img_mask_ptr,
            valid_mask_ptr,
            to_phys_ptr,
            log_cnt_ptr,
            topk_idx_ptr,
            topk_weights_ptr,
            num_tokens,
            stride_x,
            topk,
            map_stride,
            map_i64,
            ep_rank,
            scale_factor);
      }
      return;
    }

    // Draft (E=128) fused SM103a tcgen05 UMMA schedule.
    if (num_tokens <= 256) {
      check_ws(32u, 10u);
      launch_fused_umma<32u, 8u, 4u, 10u, kDraftNumExperts>(
          device,
          x_ptr,
          w_ptr,
          logits_ptr,
          bar_ptr,
          bias_ptr,
          img_bias_ptr,
          img_mask_ptr,
          valid_mask_ptr,
          to_phys_ptr,
          log_cnt_ptr,
          topk_idx_ptr,
          topk_weights_ptr,
          num_tokens,
          stride_x,
          topk,
          map_stride,
          map_i64,
          ep_rank,
          scale_factor);
    } else if (num_tokens <= 512) {
      check_ws(64u, 10u);
      launch_fused_umma<64u, 7u, 4u, 10u, kDraftNumExperts>(
          device,
          x_ptr,
          w_ptr,
          logits_ptr,
          bar_ptr,
          bias_ptr,
          img_bias_ptr,
          img_mask_ptr,
          valid_mask_ptr,
          to_phys_ptr,
          log_cnt_ptr,
          topk_idx_ptr,
          topk_weights_ptr,
          num_tokens,
          stride_x,
          topk,
          map_stride,
          map_i64,
          ep_rank,
          scale_factor);
    } else {
      check_ws(128u, 16u);
      launch_fused_umma<128u, 6u, 4u, 16u, kDraftNumExperts>(
          device,
          x_ptr,
          w_ptr,
          logits_ptr,
          bar_ptr,
          bias_ptr,
          img_bias_ptr,
          img_mask_ptr,
          valid_mask_ptr,
          to_phys_ptr,
          log_cnt_ptr,
          topk_idx_ptr,
          topk_weights_ptr,
          num_tokens,
          stride_x,
          topk,
          map_stride,
          map_i64,
          ep_rank,
          scale_factor);
    }
  }
};

}  // namespace sglang
