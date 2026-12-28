// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Adapted from DeepGEMM (https://github.com/deepseek-ai/DeepGEMM), sm100_mqa_logits.cuh (sm100_paged_mqa_logits),
// via paged_mqa_logits_one_pass.cuh. DeepGEMM is MIT licensed, Copyright (c) 2025 DeepSeek; the full notice is in
// paged_mqa_logits_one_pass.cuh.
//
// The one-pass paged FP8 MQA logits for ONE request of kRows rows (B = 1 verify / draft extend), structured for
// latency and placement instead of DeepGEMM's static schedule:
//  - no schedule metadata: 128-key tiles, two static per CTA, the rest grabbed from a device counter;
//  - the producer publishes each tile id in shared memory with the tile's TMA barrier; a sentinel ends the list;
//  - two TMEM accumulator stages, each drained by its own pair of math warpgroups (rows split between the pair),
//    TMEM loads double-buffered against the reduction;
//  - griddepcontrol.launch_dependents at entry.
// Every logit is the same UMMA output column (same descriptors, same K order, M = 128 keys, N = kRows * 32
// row-heads) reduced by one thread with the one-pass kernel's fp32 FMA sequence: bit-identical to it and to
// DeepGEMM.
#pragma once

// The host tensor-map helpers and the DeepGEMM headers come with the one-pass kernel.
#include "paged_mqa_logits_one_pass.cuh"
#include <cstdint>

namespace deep_gemm_one_pass_b1 {

using namespace deep_gemm;

using Barrier = cutlass::arch::ClusterTransactionBarrier;

inline constexpr uint32_t kHeads = 32;
inline constexpr uint32_t kHeadDim = 128;
inline constexpr uint32_t kPage = 64;
inline constexpr uint32_t kTileKeys = 128;
inline constexpr uint32_t kMathThreads = 512;
inline constexpr uint32_t kThreads = kMathThreads + 128;
inline constexpr uint32_t UMMA_M = 128, UMMA_K = 32;
inline constexpr uint32_t kTmemCols = 512;
inline constexpr uint32_t kSentinel = 0xffffffffu;
// One arrival per math thread of a pair (2 warpgroups).
inline constexpr uint32_t kConsumerArrivals = 256;

template <uint32_t kRows, uint32_t kKVStages>
struct Traits {
  static constexpr uint32_t UMMA_N = kRows * kHeads;
  static constexpr uint32_t kRowsLo = (kRows + 1) / 2;
  static constexpr uint32_t kQBytes = UMMA_N * kHeadDim;
  static constexpr uint32_t kKVBytes = kTileKeys * kHeadDim;
  static constexpr uint32_t kWBytes = ((kRows * kHeads * 4) + 127) / 128 * 128;
  DG_STATIC_ASSERT(UMMA_N % 16 == 0 and UMMA_N <= 256, "UMMA N");
  DG_STATIC_ASSERT(2 * UMMA_N <= kTmemCols, "two TMEM stages");
  DG_STATIC_ASSERT(kKVStages >= 4, "stages");

  struct Smem {
    alignas(1024) uint8_t q[kQBytes];
    alignas(1024) uint8_t kv[kKVStages][kKVBytes];
    alignas(128) float sf[kKVStages][kTileKeys];
    alignas(128) float w[kWBytes / 4];
    uint32_t tile[kKVStages];
    Barrier full_q;
    Barrier full_kv[kKVStages], empty_kv[kKVStages];
    Barrier full_tmem[2], empty_tmem[2];
    uint32_t tmem_ptr;
  };
};

template <bool kHas2, typename Smem>
CUTLASS_DEVICE void issue_kv(
    Smem& smem,
    uint32_t s,
    uint32_t c0,
    uint32_t c1,
    const cute::TmaDescriptor* tensor_map_kv,
    const cute::TmaDescriptor* tensor_map_sf_kv) {
  constexpr uint32_t kKVBytes = kTileKeys * kHeadDim;
  auto* dst = smem.kv[s];
  tma::copy<kHeadDim, kPage, 0, cutlass::float_e4m3_t, true>(
      tensor_map_kv, &smem.full_kv[s], reinterpret_cast<cutlass::float_e4m3_t*>(dst), 0, 0, 1, c0);
  tma::copy<kPage, 1, 0>(tensor_map_sf_kv, &smem.full_kv[s], smem.sf[s], 0, c0);
  if constexpr (kHas2) {
    tma::copy<kHeadDim, kPage, 0, cutlass::float_e4m3_t, true>(
        tensor_map_kv, &smem.full_kv[s], reinterpret_cast<cutlass::float_e4m3_t*>(dst + kPage * kHeadDim), 0, 0, 1, c1);
    tma::copy<kPage, 1, 0>(tensor_map_sf_kv, &smem.full_kv[s], smem.sf[s] + kPage, 0, c1);
    smem.full_kv[s].arrive_and_expect_tx(kKVBytes + kTileKeys * 4);
  } else {
    smem.full_kv[s].arrive_and_expect_tx(kKVBytes / 2 + kPage * 4);
  }
}

// Pin 16 registers after a tcgen05.wait::ld (the compiler must not read them earlier).
#define SGL_ONE_PASS_PIN16(a, o)  \
  asm volatile(""                 \
               : "+f"(a[o + 0]),  \
                 "+f"(a[o + 1]),  \
                 "+f"(a[o + 2]),  \
                 "+f"(a[o + 3]),  \
                 "+f"(a[o + 4]),  \
                 "+f"(a[o + 5]),  \
                 "+f"(a[o + 6]),  \
                 "+f"(a[o + 7]),  \
                 "+f"(a[o + 8]),  \
                 "+f"(a[o + 9]),  \
                 "+f"(a[o + 10]), \
                 "+f"(a[o + 11]), \
                 "+f"(a[o + 12]), \
                 "+f"(a[o + 13]), \
                 "+f"(a[o + 14]), \
                 "+f"(a[o + 15])::"memory")

CUTLASS_DEVICE void wait_ld(float (&a)[kHeads]) {
  cutlass::arch::fence_view_async_tmem_load();
  SGL_ONE_PASS_PIN16(a, 0);
  SGL_ONE_PASS_PIN16(a, 16);
}

#undef SGL_ONE_PASS_PIN16

// The one-pass kernel's (and DeepGEMM's) fp32 FMA sequence for one logit.
CUTLASS_DEVICE float reduce_row(const float (&accum)[kHeads], const float* w_row, float scale_kv) {
  auto sum_0 = make_float2(0, 0);
  auto sum_1 = make_float2(0, 0);
#pragma unroll
  for (uint32_t j = 0; j < kHeads; j += 4) {
    const float4 wv = ptx::ld_shared(reinterpret_cast<const float4*>(w_row + j));
    {
      auto a_0 = make_float2(accum[j], accum[j + 1]);
      auto a_1 = make_float2(fabsf(accum[j]), fabsf(accum[j + 1]));
      sum_0 = __ffma2_rn(__fadd2_rn(a_0, a_1), make_float2(wv.x, wv.y), sum_0);
    }
    {
      auto a_0 = make_float2(accum[j + 2], accum[j + 3]);
      auto a_1 = make_float2(fabsf(accum[j + 2]), fabsf(accum[j + 3]));
      sum_1 = __ffma2_rn(__fadd2_rn(a_0, a_1), make_float2(wv.z, wv.w), sum_1);
    }
  }
  auto sum = __fadd2_rn(sum_0, sum_1);
  const float reduced = (sum.x + sum.y) / 2;
  return reduced * scale_kv;
}

// Rows [LO, HI) of the tile in TMEM stage ts: double-buffered TMEM loads; releases the stage after the last load.
template <uint32_t kRows, uint32_t LO, uint32_t HI, typename Smem>
CUTLASS_DEVICE void drain_rows(
    Smem& smem, uint32_t ts, const float* w_base, float scale_kv, bool valid, float* out_col, uint32_t logits_stride) {
  constexpr uint32_t UMMA_N = kRows * kHeads;
  float acc[2][kHeads];
  ptx::tmem_load_32dp32b<kHeads>(ts * UMMA_N + LO * kHeads, reinterpret_cast<uint32_t*>(acc[0]));
  wait_ld(acc[0]);
#pragma unroll
  for (uint32_t i = LO; i < HI; ++i) {
    const uint32_t cur = (i - LO) & 1;
    if (i + 1 < HI) {
      ptx::tmem_load_32dp32b<kHeads>(ts * UMMA_N + (i + 1) * kHeads, reinterpret_cast<uint32_t*>(acc[cur ^ 1]));
    } else {
      ptx::tcgen05_before_thread_sync();
      smem.empty_tmem[ts].arrive();
    }
    const float v = reduce_row(acc[cur], w_base + i * kHeads, scale_kv);
    if (valid) out_col[static_cast<uint64_t>(i) * logits_stride] = v;
    if (i + 1 < HI) wait_ld(acc[cur ^ 1]);
  }
}

// One request's kRows rows. 128-key tiles (pages 2f, 2f + 1): CTA c takes tiles c and c + grid statically (their
// block-table entries load with the context length), then grabs pairs of tiles from sched[0], one grab ahead, so a
// CTA placed late (its SM held by a co-running kernel) takes less work. sched: [0] grab counter (tiles past
// 2 * grid), [1] producers done; 0 at launch, and reset to 0 by the CTA whose producer finishes last.
// kPrewait: the context length, block table and static tiles' index K are read before griddepcontrol.wait (only
// when their writers are complete at launch); Q and the weights are read after it.
template <uint32_t kRows, uint32_t kKVStages, bool kPrewait>
__global__ __launch_bounds__(kThreads, 1) void paged_mqa_logits_one_pass_b1_kernel(
    const uint32_t logits_stride,
    const uint32_t block_table_width,
    const uint32_t* context_lens,
    float* logits,
    const uint32_t* block_table,
    uint32_t* sched,
    const __grid_constant__ cute::TmaDescriptor tensor_map_q,
    const __grid_constant__ cute::TmaDescriptor tensor_map_kv,
    const __grid_constant__ cute::TmaDescriptor tensor_map_sf_kv,
    const __grid_constant__ cute::TmaDescriptor tensor_map_weights) {
  using T = Traits<kRows, kKVStages>;
  using Smem = typename T::Smem;
  constexpr uint32_t UMMA_N = T::UMMA_N;
  extern __shared__ __align__(1024) uint8_t smem_buffer[];
  auto& smem = *reinterpret_cast<Smem*>(smem_buffer);
  const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
  const uint32_t lane = ptx::get_lane_idx();
  const uint32_t cta = blockIdx.x, grid = gridDim.x;
  cudaTriggerProgrammaticLaunchCompletion();

  constexpr uint32_t kProd = 16, kMma = 17, kAlloc = 18;
  if (warp_idx == kProd and cute::elect_one_sync()) {
    cute::prefetch_tma_descriptor(&tensor_map_kv);
    cute::prefetch_tma_descriptor(&tensor_map_sf_kv);
    cute::prefetch_tma_descriptor(&tensor_map_q);
    cute::prefetch_tma_descriptor(&tensor_map_weights);
  }
  if (warp_idx == kMma and cute::elect_one_sync()) {
    smem.full_q.init(1);
#pragma unroll
    for (uint32_t i = 0; i < kKVStages; ++i) {
      smem.full_kv[i].init(1);
      smem.empty_kv[i].init(kConsumerArrivals);
    }
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
      smem.full_tmem[i].init(1);
      smem.empty_tmem[i].init(kConsumerArrivals);
    }
    cutlass::arch::fence_barrier_init();
  }
  if (warp_idx == kAlloc) cute::TMEM::Allocator1Sm().allocate(kTmemCols, &smem.tmem_ptr);
  __syncthreads();

  constexpr uint32_t kSpecRegs = 56, kMathRegs = 104;

  if (warp_idx >= kProd) {
    cutlass::arch::warpgroup_reg_dealloc<kSpecRegs>();
    if (warp_idx == kProd) {
      // ---------------- producer ----------------
      if constexpr (not kPrewait) cudaGridDependencySynchronize();
      // lanes 0..3: pages of the static tiles c, c + grid; lane 0: the first grab; all: the length
      const uint32_t sp = lane < 2 ? 2 * cta + lane : 2 * (cta + grid) + (lane - 2);
      const uint32_t len = __ldg(context_lens + (kRows - 1));
      const uint32_t spec = (lane < 4 and sp < block_table_width) ? __ldg(block_table + sp) : 0u;
      uint32_t grab = 0;
      if (lane == 0) grab = atomicAdd(sched, 2u);
      const uint32_t np = (len + kPage - 1) / kPage;
      const uint32_t num_tiles = (len + kTileKeys - 1) / kTileKeys;
      uint32_t k = 0;
      auto put = [&](uint32_t f, uint32_t c0, uint32_t c1, bool wait_empty) {
        const uint32_t s = k % kKVStages, ph = (k / kKVStages) & 1;
        if (cute::elect_one_sync()) {
          if (wait_empty) smem.empty_kv[s].wait(ph ^ 1);
          smem.tile[s] = f;
          if (2 * f + 1 < np)
            issue_kv<true>(smem, s, c0, c1, &tensor_map_kv, &tensor_map_sf_kv);
          else
            issue_kv<false>(smem, s, c0, c1, &tensor_map_kv, &tensor_map_sf_kv);
        }
        __syncwarp();
        ++k;
      };
      auto load_q = [&]() {
        if (cute::elect_one_sync()) {
          tma::copy<kHeadDim, UMMA_N, 0>(
              &tensor_map_q, &smem.full_q, reinterpret_cast<cutlass::float_e4m3_t*>(smem.q), 0, 0);
          tma::copy<kHeads, kRows, 0>(&tensor_map_weights, &smem.full_q, smem.w, 0, 0);
          smem.full_q.arrive_and_expect_tx(T::kQBytes + kRows * kHeads * 4);
        }
        __syncwarp();
      };
      if constexpr (not kPrewait) load_q();
      // static tiles (first ring pass: no empty waits)
#pragma unroll
      for (uint32_t j = 0; j < 2; ++j) {
        const uint32_t f = cta + j * grid;
        const uint32_t c0 = __shfl_sync(0xffffffffu, spec, 2 * j);
        const uint32_t c1 = __shfl_sync(0xffffffffu, spec, 2 * j + 1);
        if (f < num_tiles) put(f, c0, 2 * f + 1 < np ? c1 : 0u, false);
      }
      if constexpr (kPrewait) {
        cudaGridDependencySynchronize();
        load_q();
      }
      // dynamic tiles, grabbed in pairs, one grab ahead
      uint32_t base = __shfl_sync(0xffffffffu, grab, 0);
      while (2 * grid + base < num_tiles) {
        const uint32_t f0 = 2 * grid + base;
        uint32_t nxt = 0;
        if (lane == 0) nxt = atomicAdd(sched, 2u);
        // lanes 0..3: pages 2f0 .. 2f0 + 3
        const uint32_t pg = 2 * f0 + lane;
        const uint32_t cc = (lane < 4 and pg < np) ? __ldg(block_table + pg) : 0u;
#pragma unroll
        for (uint32_t j = 0; j < 2; ++j) {
          const uint32_t f = f0 + j;
          const uint32_t c0 = __shfl_sync(0xffffffffu, cc, 2 * j);
          const uint32_t c1 = __shfl_sync(0xffffffffu, cc, 2 * j + 1);
          if (f < num_tiles) put(f, c0, c1, true);
        }
        base = __shfl_sync(0xffffffffu, nxt, 0);
      }
      // two sentinels (one per math pair; the MMA warp stops at the first)
#pragma unroll
      for (uint32_t j = 0; j < 2; ++j) {
        const uint32_t s = k % kKVStages, ph = (k / kKVStages) & 1;
        if (cute::elect_one_sync()) {
          if (k >= kKVStages) smem.empty_kv[s].wait(ph ^ 1);
          smem.tile[s] = kSentinel;
          smem.full_kv[s].arrive();
        }
        __syncwarp();
        ++k;
      }
      if (lane == 0) {
        __threadfence();
        if (atomicAdd(sched + 1, 1u) == grid - 1) {
          atomicExch(sched, 0u);
          atomicExch(sched + 1, 0u);
        }
      }
    } else if (warp_idx == kMma) {
      // ---------------- MMA issuer ----------------
      cudaGridDependencySynchronize();
      const auto instr_desc = cute::UMMA::make_instr_desc<
          cutlass::float_e4m3_t,
          cutlass::float_e4m3_t,
          float,
          UMMA_M,
          UMMA_N,
          cute::UMMA::Major::K,
          cute::UMMA::Major::K>();
      const auto runtime_instr_desc = cute::UMMA::make_runtime_instr_desc(instr_desc);
      bool have_q = false;
      for (uint32_t k = 0;; ++k) {
        const uint32_t s = k % kKVStages, ph = (k / kKVStages) & 1;
        smem.full_kv[s].wait(ph);
        if (smem.tile[s] == kSentinel) break;
        if (not have_q) {
          smem.full_q.wait(0);
          have_q = true;
        }
        const uint32_t ts = k & 1, tph = (k >> 1) & 1;
        smem.empty_tmem[ts].wait(tph ^ 1);
        ptx::tcgen05_after_thread_sync();
        if (cute::elect_one_sync()) {
#pragma unroll
          for (uint32_t kk = 0; kk < kHeadDim / UMMA_K; ++kk) {
            auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kHeadDim>(
                reinterpret_cast<cutlass::float_e4m3_t*>(smem.kv[s]), 0, kk * UMMA_K);
            auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kHeadDim>(
                reinterpret_cast<cutlass::float_e4m3_t*>(smem.q), 0, kk * UMMA_K);
            ptx::SM100_MMA_F8F6F4_SS::fma(a_desc, b_desc, ts * UMMA_N, kk, runtime_instr_desc);
          }
          ptx::umma_arrive_no_elect(smem.full_tmem[ts]);
        }
        __syncwarp();
      }
    }
  } else {
    // ---------------- math: pair p drains TMEM stage p (tiles k = p, p + 2, ...), half h takes rows ----------------
    cutlass::arch::warpgroup_reg_alloc<kMathRegs>();
    const uint32_t wg = warp_idx / 4, pair = wg / 2, half = wg % 2;
    const uint32_t key = (warp_idx % 4) * 32 + lane;
    cudaGridDependencySynchronize();
    const uint32_t len = __ldg(context_lens + (kRows - 1));
    const uint32_t np = (len + kPage - 1) / kPage;
    bool have_q = false;
    for (uint32_t k = pair;; k += 2) {
      const uint32_t s = k % kKVStages, ph = (k / kKVStages) & 1;
      smem.full_kv[s].wait(ph);
      const uint32_t f = smem.tile[s];
      if (f == kSentinel) break;
      if (not have_q) {
        smem.full_q.wait(0);
        have_q = true;
      }
      const uint32_t ts = pair, tph = (k >> 1) & 1;
      smem.full_tmem[ts].wait(tph);
      ptx::tcgen05_after_thread_sync();
      const float scale_kv = ptx::ld_shared(smem.sf[s] + key);
      cutlass::arch::fence_view_async_shared();
      smem.empty_kv[s].arrive();
      const bool valid = key < kPage or 2 * f + 1 < np;
      float* out_col = logits + static_cast<uint64_t>(f) * kTileKeys + key;
      if (half == 0)
        drain_rows<kRows, 0, T::kRowsLo>(smem, ts, smem.w, scale_kv, valid, out_col, logits_stride);
      else
        drain_rows<kRows, T::kRowsLo, kRows>(smem, ts, smem.w, scale_kv, valid, out_col, logits_stride);
    }
    cutlass::arch::NamedBarrier(kMathThreads, 0).sync();
    if (warp_idx == 0) cute::TMEM::Allocator1Sm().free(0, kTmemCols);
  }
}

}  // namespace deep_gemm_one_pass_b1

namespace sglang {

/// \brief The one-pass paged MQA logits for B = 1: dynamic tiles, no schedule metadata.
/// \tparam kRows rows of the request (5..7).
/// \tparam kPrewait read the context length, block table and first index-K tiles before griddepcontrol.wait;
///         only correct when the stream predecessor writes none of them (Q and weights are read after the wait).
template <uint32_t kRows, uint32_t kKVStages, bool kPrewait, bool kUsePDL>
struct PagedMQALogitsOnePassB1 {
  using Traits = deep_gemm_one_pass_b1::Traits<kRows, kKVStages>;
  static constexpr auto kernel = deep_gemm_one_pass_b1::paged_mqa_logits_one_pass_b1_kernel<kRows, kKVStages, kPrewait>;
  static constexpr uint32_t kSmemBytes = sizeof(typename Traits::Smem);
  static constexpr uint32_t kHeads = 32;
  static constexpr uint32_t kHeadDim = 128;
  static constexpr uint32_t kPageKV = 64;

  /// \param q [kRows, 32, 128] FP8 E4M3 viewed as uint8.
  /// \param kv_cache [pages, 64 * 132] uint8: per page 64 x 128 FP8 keys, then 64 fp32 scales.
  /// \param weights [kRows, 32] fp32.
  /// \param context_lens [1, kRows] int32; the last row's length bounds the tiles.
  /// \param block_table [1, W] int32.
  /// \param tile_counters [2] int32, zero before the first launch; every launch leaves it zero.
  /// \param logits [kRows, L] fp32, L a multiple of 256 covering max_context_len; garbage past a row's length.
  static void
  run(tvm::ffi::TensorView q,
      tvm::ffi::TensorView kv_cache,
      tvm::ffi::TensorView weights,
      tvm::ffi::TensorView context_lens,
      tvm::ffi::TensorView block_table,
      tvm::ffi::TensorView tile_counters,
      tvm::ffi::TensorView logits) {
    using namespace host;
    auto P = SymbolicSize{"num_pages"};
    auto PS = SymbolicSize{"page_stride"};
    auto WS = SymbolicSize{"weights_stride"};
    auto W = SymbolicSize{"block_table_width"};
    auto L = SymbolicSize{"logits_width"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({kRows, kHeads, kHeadDim})  //
        .with_dtype<uint8_t>()
        .with_device(device_)
        .verify(q);
    TensorMatcher({P, kPageKV * (kHeadDim + 4)})  //
        .with_strides({PS, 1})
        .with_dtype<uint8_t>()
        .with_device(device_)
        .verify(kv_cache);
    TensorMatcher({kRows, kHeads})  //
        .with_strides({WS, 1})
        .with_dtype<float>()
        .with_device(device_)
        .verify(weights);
    TensorMatcher({1, kRows})  //
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(context_lens);
    TensorMatcher({1, W})  //
        .with_strides({-1, 1})
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(block_table);
    TensorMatcher({2})  //
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(tile_counters);
    TensorMatcher({kRows, L})  //
        .with_dtype<float>()
        .with_device(device_)
        .verify(logits);
    CHECK_HOST(L.unwrap() % 256 == 0) << "logits width " << L.unwrap() << " % 256";
    const auto [kv_map, sf_map] =
        host::paged_mqa_logits_one_pass::make_kv_maps(kv_cache.data_ptr(), P.unwrap(), PS.unwrap());
    const auto [q_map, w_map] =
        host::paged_mqa_logits_one_pass::make_q_maps(q.data_ptr(), weights.data_ptr(), kRows, WS.unwrap(), kRows);
    const auto device_id = device_.unwrap().device_id;
    runtime::set_max_dynamic_smem_per_device<kernel>(device_.unwrap(), kSmemBytes);
    LaunchKernel(runtime::get_sm_count(device_id), deep_gemm_one_pass_b1::kThreads, device_.unwrap(), kSmemBytes)
        .config({.use_pdl = kUsePDL})(
            kernel,
            static_cast<uint32_t>(L.unwrap()),
            static_cast<uint32_t>(W.unwrap()),
            static_cast<const uint32_t*>(context_lens.data_ptr()),
            static_cast<float*>(logits.data_ptr()),
            static_cast<const uint32_t*>(block_table.data_ptr()),
            static_cast<uint32_t*>(tile_counters.data_ptr()),
            q_map,
            kv_map,
            sf_map,
            w_map);
  }
};

}  // namespace sglang
