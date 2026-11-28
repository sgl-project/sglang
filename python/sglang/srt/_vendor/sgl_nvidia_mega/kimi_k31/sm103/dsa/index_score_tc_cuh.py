# SPDX-License-Identifier: Apache-2.0
"""``index_score_tc.cuh`` of sgl-nvidia-mega dd5c901 (sgl_nvidia_mega/kimi_k31/sm103/dsa/index_score_tc.cuh), verbatim, as a
Python string: SGLang's Python source overlay carries only .py files, so the JIT header ships as text and
``_cuh.materialize`` writes it, content-addressed, under SGLang's JIT cache before ``load_jit`` compiles it.
Vendored in ARIA R4-MV's layout (tasks 4dcca787, fc69eb7c); see ``sglang.srt._vendor.sgl_nvidia_mega``."""

NAME = "index_score_tc.cuh"
SHA256 = "58bee005d7c8661151692cca6a31368fb926ecdf392c2739053877494973723e"

SOURCE = r'''// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Adapted from DeepGEMM (https://github.com/deepseek-ai/DeepGEMM) 0.2.9,
// deep_gemm/include/deep_gemm/legacy/impls/sm100_mqa_logits.cuh (sm100_mqa_logits_core_impl, the FP8 per-key-scale
// path with FP32 logits, and sm100_paged_mqa_logits) as SGLang's image ships it; modified by NVIDIA. Its license:
//
//   MIT License
//
//   Copyright (c) 2025 DeepSeek
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy
//   of this software and associated documentation files (the "Software"), to deal
//   in the Software without restriction, including without limitation the rights
//   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//   copies of the Software, and to permit persons to whom the Software is
//   furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in all
//   copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//   SOFTWARE.
//
// K3.1 sparse verify DSA indexer score (tcgen05 UMMA), in place of DeepGEMM's fp8_paged_mqa_logits on verify steps of
// TC_Q <= 8 query rows per request (32 index heads x 128, FP8 E4M3 index-K pages of 64 keys with an FP32 scale per key,
// FP32 logits). Bit for bit DeepGEMM's logits: every logit is the same UMMA output column (a row-head of B = Q) over the
// same 128-key A tile (K = 128 in four K = 32 steps), reduced by the same thread with the same FP32 FMAs in the same
// order ((a + |a|) * w in head pairs, /2, * key scale). What differs:
//   * one Q block per request: UMMA_N = TC_Q * 32 (DeepGEMM: 128 / heads = 4 rows per Q block, so 5-8 verify rows
//     stream the request's index K twice);
//   * PDL: launched with programmatic stream serialization right behind the index front. Before griddepcontrol.wait
//     the kernel reads only step metadata (contexts, block table: written before the verify graph's first kernel)
//     and the index-K pages that hold no key of this step (every local position below the first row's context - 1:
//     written by earlier steps), into its KV ring; after the wait it loads the front's q8 / w and the remaining pages;
//   * the head weights stay in shared memory (8 rows x 32 heads do not fit registers); FP32 values unchanged;
//   * its own static partition: the (request, 128 x TC_MATH_WG key split) units of the step in request order, split
//     evenly over the grid (one contiguous range per CTA), instead of DeepGEMM's schedule metadata.
// Positions past a row's context inside its last split are written with the same formula over the pages' bytes
// (DeepGEMM clean_logits=False leaves them unspecified as well); consumers read only [0, contexts[r]).
#include <deep_gemm/legacy/impls/sm100_mqa_logits.cuh>

#if !defined(TC_Q) || !defined(TC_MATH_WG) || !defined(TC_KV_STAGES)
#error "define TC_Q, TC_MATH_WG and TC_KV_STAGES"
#endif
#ifndef TC_PRE
#define TC_PRE 1  // stage settled pages before griddepcontrol.wait
#endif

namespace k31_index_score_tc {

using namespace deep_gemm;

constexpr uint32_t kQ = TC_Q;
constexpr uint32_t kHeads = 32, kHeadDim = 128, kPage = 64;
constexpr uint32_t kMathWG = TC_MATH_WG;
constexpr uint32_t kMathThreads = kMathWG * 128, kSpecThreads = 128;
constexpr uint32_t SPLIT_KV = kMathWG * 128;
constexpr uint32_t kPagesPerSplit = SPLIT_KV / kPage;
constexpr uint32_t UMMA_M = 128, UMMA_K = 32;
constexpr uint32_t UMMA_N = kQ * kHeads;
constexpr uint32_t kQStages = 2;
constexpr uint32_t kKVStages = TC_KV_STAGES;
// Accumulator stages: DeepGEMM keeps three; 6-8 rows (192-256 columns) fit two.
constexpr uint32_t kTmemStages = UMMA_N * 3 <= 512 ? 3 : 2;
constexpr uint32_t kMaxRequests = 64;
static_assert(kQ >= 1 && kQ <= 8, "1-8 rows per request");
static_assert(kTmemStages >= kMathWG, "one TMEM stage per math warp group at least");
static_assert(UMMA_N % 16 == 0 && UMMA_N <= 256, "UMMA_N");

constexpr uint32_t kQBytes = UMMA_N * kHeadDim;      // per Q stage
constexpr uint32_t kKVBytes = SPLIT_KV * kHeadDim;    // per KV stage
constexpr uint32_t kSFBytes = SPLIT_KV * 4;           // per KV stage
constexpr uint32_t kWBytes = kQ * kHeads * 4;         // per Q stage

struct SharedStorage {
  alignas(1024) uint8_t q[kQStages][kQBytes];
  alignas(1024) uint8_t kv[kKVStages][kKVBytes];
  alignas(128) float sf[kKVStages][SPLIT_KV];
  alignas(128) float w[kQStages][kQ * kHeads];
  cutlass::arch::ClusterTransactionBarrier full_q[kQStages], empty_q[kQStages];
  cutlass::arch::ClusterTransactionBarrier full_kv[kKVStages], empty_kv[kKVStages];
  cutlass::arch::ClusterTransactionBarrier full_tmem[kTmemStages], empty_tmem[kTmemStages];
  uint32_t tmem_ptr;
  uint32_t unit_prefix[kMaxRequests + 1];  // first unit of each request
  uint32_t fresh_from[kMaxRequests];       // first local position that may hold a key of this step
  uint32_t num_pages[kMaxRequests];        // ceil(last row's context / 64)
};

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

// The contiguous unit range [begin, end) of CTA ``cta`` among ``ctas``.
__device__ __forceinline__ void cta_range(uint32_t total, uint32_t cta, uint32_t ctas, uint32_t& begin,
                                          uint32_t& end) {
  const uint32_t q = total / ctas, r = total % ctas;
  begin = cta * q + (cta < r ? cta : r);
  end = begin + q + (cta < r ? 1u : 0u);
}

// Request of unit ``u`` (prefix in shared memory; at most 64 requests).
__device__ __forceinline__ uint32_t request_of(const SharedStorage& s, uint32_t requests, uint32_t u) {
  uint32_t b = 0;
  while (b + 1 < requests && s.unit_prefix[b + 1] <= u) ++b;
  return b;
}

}  // namespace k31_index_score_tc

using namespace k31_index_score_tc;

extern "C" __global__ void __launch_bounds__(kSpecThreads + kMathThreads, 1)
    k31_index_score_tc_kernel(const uint32_t requests, const uint32_t logits_stride, const uint32_t table_stride,
                       const int32_t* __restrict__ contexts, float* __restrict__ logits,
                       const int32_t* __restrict__ table, const __grid_constant__ cute::TmaDescriptor tm_q,
                       const __grid_constant__ cute::TmaDescriptor tm_w, const __grid_constant__ cute::TmaDescriptor tm_kv,
                       const __grid_constant__ cute::TmaDescriptor tm_sf) {
  extern __shared__ __align__(1024) uint8_t smem_buffer[];
  auto& s = *reinterpret_cast<SharedStorage*>(smem_buffer);
  const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
  const uint32_t lane_idx = ptx::get_lane_idx();
  constexpr uint32_t kSpecWarp = kMathWG * 4;

  if (warp_idx == kSpecWarp && cute::elect_one_sync()) {
    cute::prefetch_tma_descriptor(&tm_q);
    cute::prefetch_tma_descriptor(&tm_w);
    cute::prefetch_tma_descriptor(&tm_kv);
    cute::prefetch_tma_descriptor(&tm_sf);
  }
  if (warp_idx == kSpecWarp + 1 && cute::elect_one_sync()) {
#pragma unroll
    for (uint32_t i = 0; i < kQStages; ++i) {
      s.full_q[i].init(1);
      s.empty_q[i].init(kMathThreads + 32);
    }
#pragma unroll
    for (uint32_t i = 0; i < kKVStages; ++i) {
      s.full_kv[i].init(1);
      s.empty_kv[i].init(kMathThreads);
    }
#pragma unroll
    for (uint32_t i = 0; i < kTmemStages; ++i) {
      s.full_tmem[i].init(1);
      s.empty_tmem[i].init(128);
    }
    cutlass::arch::fence_barrier_init();
  }
  // Step metadata (settled before the verify graph runs): units per request from the last row's context.
  if (warp_idx == kSpecWarp + 3) {
    uint32_t carry = 0;
    for (uint32_t b0 = 0; b0 < requests; b0 += 32) {
      const uint32_t b = b0 + lane_idx;
      uint32_t units = 0, pages = 0, fresh = 0;
      if (b < requests) {
        const int32_t last = contexts[b * kQ + kQ - 1];
        const int32_t first = contexts[b * kQ];
        const uint32_t ctx = last > 0 ? static_cast<uint32_t>(last) : 0u;
        units = (ctx + SPLIT_KV - 1) / SPLIT_KV;
        pages = (ctx + kPage - 1) / kPage;
        fresh = first > 1 ? static_cast<uint32_t>(first - 1) : 0u;
      }
      uint32_t incl = units;
#pragma unroll
      for (uint32_t d = 1; d < 32; d <<= 1) {
        const uint32_t v = __shfl_up_sync(0xffffffffu, incl, d);
        if (lane_idx >= d) incl += v;
      }
      if (b < requests) {
        s.unit_prefix[b] = carry + incl - units;
        s.num_pages[b] = pages;
        s.fresh_from[b] = fresh;
      }
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (lane_idx == 0) s.unit_prefix[requests] = carry;
  }
  if (warp_idx == kSpecWarp + 2) cute::TMEM::Allocator1Sm().allocate(512, &s.tmem_ptr);
  __syncthreads();

  uint32_t begin, end;
  cta_range(s.unit_prefix[requests], blockIdx.x, gridDim.x, begin, end);
  // Let the next kernel's CTAs come resident (they also wait before reading this kernel's logits).
  pdl_trigger();

  // Walks this CTA's units: fn(unit, request, split, first_of_request_in_range).
  const auto for_units = [&](auto&& fn) {
    uint32_t b = begin < end ? request_of(s, requests, begin) : 0;
    for (uint32_t u = begin; u < end; ++u) {
      bool first = (u == begin);
      while (s.unit_prefix[b + 1] <= u) {
        ++b;
        first = true;
      }
      fn(u, b, u - s.unit_prefix[b], first);
    }
  };

  if (warp_idx == kSpecWarp) {
    // Q + head weights of each request in the range (the front's outputs: after the wait).
    cutlass::arch::warpgroup_reg_dealloc<56>();
    pdl_wait();
    if (cute::elect_one_sync()) {
      RingPipeline<kQStages> q_pipe;
      for_units([&](uint32_t, uint32_t b, uint32_t, bool first) {
        if (!first) return;
        CUTE_TIE_DECL(q_pipe.advance(), st, ph);
        s.empty_q[st].wait(ph ^ 1);
        tma::copy<kHeadDim, UMMA_N, 0>(&tm_q, &s.full_q[st], s.q[st], 0, b * kQ * kHeads);
        tma::copy<kHeads, kQ, 0>(&tm_w, &s.full_q[st], s.w[st], 0, b * kQ);
        s.full_q[st].arrive_and_expect_tx(kQBytes + kWBytes);
      });
    }
    __syncwarp();
  } else if (warp_idx == kSpecWarp + 1) {
    // Index-K pages + key scales per split. Settled pages of the first kKVStages units go before the wait.
    cutlass::arch::warpgroup_reg_dealloc<56>();
    RingPipeline<kKVStages> kv_pipe;
    uint32_t staged = 0;            // units whose stage was armed before the wait
    uint32_t pre_mask[kKVStages];   // bit p: page p of that unit already issued
#pragma unroll
    for (uint32_t i = 0; i < kKVStages; ++i) pre_mask[i] = 0;
    const auto page_coord = [&](uint32_t b, uint32_t page) -> int32_t {
      return page < s.num_pages[b] ? table[static_cast<uint64_t>(b) * table_stride + page] : 0;
    };
    const auto issue_page = [&](uint32_t st, uint32_t b, uint32_t split, uint32_t p) {
      const int32_t coord = page_coord(b, split * kPagesPerSplit + p);
      tma::copy<kHeadDim, kPage, 0, uint8_t, true>(&tm_kv, &s.full_kv[st], s.kv[st] + p * kPage * kHeadDim, 0, 0, 1,
                                                   static_cast<uint32_t>(coord));
      tma::copy<kPage, 1, 0>(&tm_sf, &s.full_kv[st], s.sf[st] + p * kPage, 0, static_cast<uint32_t>(coord));
    };
    if (cute::elect_one_sync()) {
#if TC_PRE
      // Before the wait: the first kKVStages units' settled pages (no key of this step).
      for_units([&](uint32_t u, uint32_t b, uint32_t split, bool) {
        if (staged >= kKVStages) return;
        const uint32_t st = staged++;
        s.full_kv[st].arrive_and_expect_tx(kKVBytes + kSFBytes);
        uint32_t mask = 0;
#pragma unroll
        for (uint32_t p = 0; p < kPagesPerSplit; ++p) {
          const uint32_t end_pos = (split * kPagesPerSplit + p + 1) * kPage;
          if (end_pos <= s.fresh_from[b]) {
            issue_page(st, b, split, p);
            mask |= 1u << p;
          }
        }
        pre_mask[st] = mask;
      });
#endif
      pdl_wait();
      uint32_t i = 0;
      for_units([&](uint32_t u, uint32_t b, uint32_t split, bool) {
        CUTE_TIE_DECL(kv_pipe.advance(), st, ph);
        if (i < staged) {
          // Armed before the wait: only its unsettled pages remain.
#pragma unroll
          for (uint32_t p = 0; p < kPagesPerSplit; ++p)
            if (!((pre_mask[st] >> p) & 1u)) issue_page(st, b, split, p);
        } else {
          s.empty_kv[st].wait(ph ^ 1);
          s.full_kv[st].arrive_and_expect_tx(kKVBytes + kSFBytes);
#pragma unroll
          for (uint32_t p = 0; p < kPagesPerSplit; ++p) issue_page(st, b, split, p);
        }
        ++i;
      });
    }
    __syncwarp();
  } else if (warp_idx == kSpecWarp + 2) {
    // MMA issuer: D[key, row-head] = K[key, :] . Q[row-head, :] (FP8 E4M3, FP32 accumulation), one MMA per math WG.
    cutlass::arch::warpgroup_reg_dealloc<56>();
    const uint32_t tmem_base = s.tmem_ptr;
    RingPipeline<kQStages> q_pipe;
    RingPipeline<kKVStages> kv_pipe;
    RingPipeline<kTmemStages> tmem_pipe;
    auto instr_desc = cute::UMMA::make_instr_desc<cutlass::float_e4m3_t, cutlass::float_e4m3_t, float, UMMA_M, UMMA_N,
                                                  cute::UMMA::Major::K, cute::UMMA::Major::K>();
    auto runtime_instr_desc = cute::UMMA::make_runtime_instr_desc(instr_desc);
    // A request's units are contiguous: one Q stage per request in the range.
    uint32_t cur_q = 0;
    bool have_q = false;
    {
      uint32_t b = begin < end ? request_of(s, requests, begin) : 0;
      uint32_t q_stage = 0, q_phase = 0;
      for (uint32_t u = begin; u < end; ++u) {
        bool first = (u == begin);
        while (s.unit_prefix[b + 1] <= u) {
          ++b;
          first = true;
        }
        if (first) {
          if (have_q) {
            // Release the previous request's Q stage once its MMAs completed (counted as the warp's 32 arrivals).
            __syncwarp();
            s.empty_q[cur_q].arrive();
          }
          CUTE_TIE_DECL(q_pipe.advance(), st, ph);
          q_stage = st;
          q_phase = ph;
          s.full_q[q_stage].wait(q_phase);
          ptx::tcgen05_after_thread_sync();
          cur_q = q_stage;
          have_q = true;
        }
        CUTE_TIE_DECL(kv_pipe.advance(), kv_st, kv_ph);
        s.full_kv[kv_st].wait(kv_ph);
        ptx::tcgen05_after_thread_sync();
        if (cute::elect_one_sync()) {
#pragma unroll
          for (uint32_t i = 0; i < kMathWG; ++i) {
            CUTE_TIE_DECL(tmem_pipe.advance(), tm_st, tm_ph);
            s.empty_tmem[tm_st].wait(tm_ph ^ 1);
            ptx::tcgen05_after_thread_sync();
#pragma unroll
            for (uint32_t k = 0; k < kHeadDim / UMMA_K; ++k) {
              auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kHeadDim>(
                  reinterpret_cast<cutlass::float_e4m3_t*>(s.kv[kv_st]), i * UMMA_M, k * UMMA_K);
              auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kHeadDim>(
                  reinterpret_cast<cutlass::float_e4m3_t*>(s.q[q_stage]), 0, k * UMMA_K);
              ptx::SM100_MMA_F8F6F4_SS::fma(a_desc, b_desc, tmem_base + tm_st * UMMA_N, k, runtime_instr_desc);
            }
            ptx::umma_arrive_no_elect(s.full_tmem[tm_st]);
          }
        }
        __syncwarp();
      }
      if (have_q) {
        __syncwarp();
        s.empty_q[cur_q].arrive();
      }
    }
  } else if (warp_idx == kSpecWarp + 3) {
    cutlass::arch::warpgroup_reg_dealloc<56>();
  } else {
    // Math warp groups: thread t of group g owns key g * 128 + t of each split.
    cutlass::arch::warpgroup_reg_alloc<kMathWG == 1 ? 232 : 224>();
    const uint32_t tmem_base = s.tmem_ptr;
    const uint32_t wg = warp_idx / 4;
    const uint32_t math_thread = warp_idx * 32 + lane_idx;  // 0 .. kMathThreads - 1
    RingPipeline<kQStages> q_pipe;
    RingPipeline<kKVStages> kv_pipe;
    RingPipeline<kTmemStages> tmem_pipe;
    tmem_pipe.advance(wg);
    float accum[kHeads];
    uint32_t b = begin < end ? request_of(s, requests, begin) : 0;
    uint32_t q_st = 0;
    bool have_q = false;
    for (uint32_t u = begin; u < end; ++u) {
      bool first = (u == begin);
      while (s.unit_prefix[b + 1] <= u) {
        ++b;
        first = true;
      }
      if (first) {
        if (have_q) {
          cutlass::arch::fence_view_async_shared();
          s.empty_q[q_st].arrive();
        }
        CUTE_TIE_DECL(q_pipe.advance(), st, ph);
        s.full_q[st].wait(ph);
        q_st = st;
        have_q = true;
      }
      const uint32_t split = u - s.unit_prefix[b];
      const uint32_t kv_offset = split * SPLIT_KV + math_thread;
      CUTE_TIE_DECL(kv_pipe.advance(), kv_st, kv_ph);
      s.full_kv[kv_st].wait(kv_ph);
      const float scale_kv = ptx::ld_shared(&s.sf[kv_st][math_thread]);
      CUTE_TIE_DECL(tmem_pipe.advance(kMathWG), tm_st, tm_ph);
      s.full_tmem[tm_st].wait(tm_ph);
      ptx::tcgen05_after_thread_sync();
      // The UMMA committed: the KV stage is free (its scale is in a register).
      cutlass::arch::fence_view_async_shared();
      s.empty_kv[kv_st].arrive();
      const float* w_st = s.w[q_st];
#pragma unroll
      for (uint32_t i = 0; i < kQ; ++i) {
        const uint32_t tmem_addr = tmem_base + tm_st * UMMA_N + i * kHeads;
        ptx::tmem_load_32dp32b<kHeads / 2>(tmem_addr, reinterpret_cast<uint32_t*>(accum));
        cutlass::arch::fence_view_async_tmem_load();
        ptx::tmem_load_32dp32b<kHeads / 2>(tmem_addr + kHeads / 2, reinterpret_cast<uint32_t*>(accum + kHeads / 2));
        cutlass::arch::fence_view_async_tmem_load();
        if (i == kQ - 1) {
          ptx::tcgen05_before_thread_sync();
          s.empty_tmem[tm_st].arrive();
        }
        auto sum_0 = make_float2(0, 0);
        auto sum_1 = make_float2(0, 0);
        const float* wr = w_st + i * kHeads;
#pragma unroll
        for (uint32_t j = 0; j < kHeads; j += 4) {
          const float4 wv = *reinterpret_cast<const float4*>(wr + j);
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
        const auto sum = __fadd2_rn(sum_0, sum_1);
        const float reduced = (sum.x + sum.y) / 2;
        logits[static_cast<uint64_t>(b * kQ + i) * logits_stride + kv_offset] = reduced * scale_kv;
      }
    }
    if (have_q) {
      cutlass::arch::fence_view_async_shared();
      s.empty_q[q_st].arrive();
    }
    cutlass::arch::NamedBarrier(kMathThreads, 0).sync();
    if (warp_idx == 0) cute::TMEM::Allocator1Sm().free(tmem_base, 512);
  }
}

extern "C" __device__ const uint32_t k31_index_score_tc_smem = sizeof(k31_index_score_tc::SharedStorage);
'''
