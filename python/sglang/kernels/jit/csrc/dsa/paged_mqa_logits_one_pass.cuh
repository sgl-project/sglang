// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Adapted from DeepGEMM (https://github.com/deepseek-ai/DeepGEMM),
// deep_gemm/include/deep_gemm/legacy/impls/sm100_mqa_logits.cuh (sm100_mqa_logits_core_impl,
// sm100_paged_mqa_logits) and deep_gemm/legacy/scheduler/sm100_paged_mqa_logits.cuh
// (SM100PagedMQALogitsScheduler); modified by NVIDIA (one Q block of all of a request's rows, two TMEM
// stages, the paged FP8 path only, the weights read from shared memory in the reduction). Its license:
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
// DeepGEMM's paged FP8 MQA logits (fp8_paged_mqa_logits with 2D context lens: E4M3 Q and index K, fp32 per-key
// scales, fp32 weights and logits, no clean), bit for bit, with all of a request's kRows rows in one Q block
// (UMMA_N = rows * 32 heads): DeepGEMM packs 128 / 32 = 4 rows per Q block, so n = 6 verify rows stream the
// request's index K twice (one next_n = 6 request) or six times (six next_n = 1 requests).
// Every logit is the same UMMA output column (a row-head of B, the same K order) reduced by the same thread
// with the same fp32 FMAs (fadd2(a, |a|), ffma2 with w, the halves summed, / 2, * scale): the bits do not change.
// TMEM holds 2 accumulator stages (one per math warpgroup); the weights are read from shared memory in the
// reduction. DeepGEMM's own schedule metadata partitions the work.
//
// The device code sits in a namespace under deep_gemm::legacy so that it resolves DeepGEMM's helpers
// (sched, layout, ptx, tma, mma) the way DeepGEMM's own kernel does.
#pragma once

// Before DeepGEMM: CUTLASS's cuda_host_adapter.hpp (reached through its headers) includes <cudaTypedefs.h>
// inside namespace cutlass, which would leave the driver PFN_* typedefs that sgl_kernel/ptx/async.cuh uses
// (PFN_cuTensorMapEncodeTiled_v12000) in cutlass:: only, behind the header's include guard.
#include <cuda.h>
#include <cudaTypedefs.h>

#include <deep_gemm/legacy/impls/sm100_mqa_logits.cuh>

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/ptx/async.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda.h>

namespace deep_gemm::legacy::sglang_one_pass {

// SM100PagedMQALogitsScheduler with BLOCK_Q a parameter instead of 128 / kNumHeads
template <uint32_t kNextN, uint32_t BLOCK_Q_, uint32_t SPLIT_KV, uint32_t PAGE_KV, uint32_t kSplitsPerChunk>
struct PagedScheduler {
    static constexpr bool kIsPaged = true;
    static constexpr bool kIsVarlenLayout = false;
    static constexpr bool kIsContextLens2DLayout = true;
    static constexpr uint32_t kTokensPerRequest = kNextN;
    static constexpr bool kHasPartialBlock = true;
    static constexpr uint32_t kPageKV = PAGE_KV;
    static constexpr uint32_t kNumPagesPerSplit = SPLIT_KV / PAGE_KV;
    static constexpr uint32_t BLOCK_Q = BLOCK_Q_;

    using Info = sched::RequestInfo<kNextN, true, false, BLOCK_Q, SPLIT_KV, PAGE_KV>;

    const uint32_t* context_lens;
    const uint32_t* block_table;
    uint32_t block_table_stride;
    uint32_t num_q_tokens_total;

    Info cur;
    uint32_t cur_kv_split_base;
    uint32_t cur_q_block_in_request;
    uint32_t end_q_token_idx, end_kv_split_idx;
    bool done;

    uint32_t cur_block_table_row;
    uint32_t cur_q_block_token_base;
    uint32_t cur_num_block_tokens;
    uint32_t cur_request_num_kv_pages;

    CUTLASS_DEVICE PagedScheduler(const uint32_t& sm_idx,
                                  const uint32_t* context_lens,
                                  const uint32_t* schedule_meta,
                                  const uint32_t* block_table,
                                  const uint32_t& block_table_stride,
                                  const uint32_t& num_q_tokens_total) {
        this->context_lens = context_lens;
        this->block_table = block_table;
        this->block_table_stride = block_table_stride;
        this->num_q_tokens_total = num_q_tokens_total;

        const auto start = reinterpret_cast<const uint2*>(schedule_meta)[sm_idx];
        const auto end = reinterpret_cast<const uint2*>(schedule_meta)[sm_idx + 1];
        end_q_token_idx = end.x;
        end_kv_split_idx = end.y;

        cur_kv_split_base = start.y;
        cur_q_block_in_request = 0;
        done = (start.x >= num_q_tokens_total) or
               (start.x == end_q_token_idx and start.y >= end_kv_split_idx);
        if (not done)
            cur = Info::from_q_token(start.x, num_q_tokens_total, context_lens, nullptr);

        cur_block_table_row = 0;
        cur_q_block_token_base = 0;
        cur_num_block_tokens = 1;
        cur_request_num_kv_pages = 0;
    }

    CUTLASS_DEVICE uint32_t get_cur_kv_split_upper() const {
        return (cur.q_token_start == end_q_token_idx) ? end_kv_split_idx : cur.num_kv_splits;
    }

    template <bool kIsCompressedLogits = false>
    CUTLASS_DEVICE bool next_q_block(uint32_t& q_block_idx, uint32_t& kv_split_base, uint32_t& num_kv_splits,
                                     uint32_t* = nullptr, uint32_t* = nullptr) {
        q_block_idx = 0;
        if (done)
            return false;

        const uint32_t upper = get_cur_kv_split_upper();
        cur_block_table_row = cur.get_block_table_row();
        uint32_t q_block_token_offset, q_block_num_tokens;
        cur.get_q_block_span(cur_q_block_in_request, q_block_token_offset, q_block_num_tokens);
        cur_q_block_token_base = cur.q_token_start + q_block_token_offset;
        cur_num_block_tokens = q_block_num_tokens;
        cur_request_num_kv_pages = cur.num_kv_pages;
        kv_split_base = cur_kv_split_base;
        const uint32_t remaining = upper - cur_kv_split_base;
        num_kv_splits = (cur.num_q_blocks == 1) ? remaining
                                               : (remaining < kSplitsPerChunk ? remaining : kSplitsPerChunk);

        ++ cur_q_block_in_request;
        if (cur_q_block_in_request == cur.num_q_blocks) {
            cur_q_block_in_request = 0;
            cur_kv_split_base += num_kv_splits;
            if (cur_kv_split_base >= upper) {
                if (cur.q_token_start == end_q_token_idx) {
                    done = true;
                } else {
                    const uint32_t next_q_token = cur.q_token_start + cur.num_q_tokens;
                    cur_kv_split_base = 0;
                    if (next_q_token >= num_q_tokens_total)
                        done = true;
                    else {
                        cur = Info::from_q_token(next_q_token, num_q_tokens_total, context_lens, nullptr);
                        if (cur.q_token_start == end_q_token_idx and end_kv_split_idx == 0)
                            done = true;
                    }
                }
            }
        }
        return true;
    }

    CUTLASS_DEVICE uint32_t get_num_block_tokens(const uint32_t&) const { return cur_num_block_tokens; }

    CUTLASS_DEVICE uint32_t get_q_tma_token_base(const uint32_t&) const { return cur_q_block_token_base; }

    CUTLASS_DEVICE uint32_t get_kv_page_coord_by_page_offset(const uint32_t& page_offset) const {
        if (page_offset >= cur_request_num_kv_pages)
            return 0;
        const auto block_table_offset = cur_block_table_row * static_cast<uint64_t>(block_table_stride);
        return block_table[block_table_offset + page_offset];
    }

    CUTLASS_DEVICE uint32_t get_logits_row(const uint32_t&, const uint32_t& token_idx) const {
        return cur_q_block_token_base + token_idx;
    }

    CUTLASS_DEVICE uint32_t get_logits_col(const uint32_t& kv_split_base,
                                           const uint32_t& kv_split_idx,
                                           const uint32_t& math_thread_idx) const {
        return (kv_split_base + kv_split_idx) * SPLIT_KV + math_thread_idx;
    }
};

// sm100_mqa_logits_core_impl, paged FP8 / fp32 reduce path, kNumTmemStages a parameter, weights from smem
template <uint32_t kNumHeads, uint32_t kHeadDim,
          uint32_t BLOCK_Q, uint32_t SPLIT_KV,
          uint32_t kNumQStages, uint32_t kNumKVStages, uint32_t kNumTmemStages,
          uint32_t kNumSpecializedThreads, uint32_t kNumMathThreads,
          typename MakeScheduler,
          uint32_t kNumMathWarpGroups = kNumMathThreads / 128>
CUTLASS_DEVICE void paged_core_fp8(const uint32_t logits_stride,
                                   float* logits,
                                   const cute::TmaDescriptor& tensor_map_q,
                                   const cute::TmaDescriptor& tensor_map_kv,
                                   const cute::TmaDescriptor& tensor_map_sf_kv,
                                   const cute::TmaDescriptor& tensor_map_weights,
                                   const MakeScheduler& make_scheduler) {
    using qk_dtype_t = cutlass::float_e4m3_t;
    using reduce_dtype_t = float;
    const auto sm_idx = blockIdx.x;
    using scheduler_t = decltype(make_scheduler(0));
    const auto warp_idx = cutlass::canonical_warp_idx_sync();
    const auto lane_idx = ptx::get_lane_idx();
    constexpr uint32_t kSpecWarpStart = kNumMathWarpGroups * 4;

    if (warp_idx == kSpecWarpStart) {
        cute::prefetch_tma_descriptor(&tensor_map_q);
        cute::prefetch_tma_descriptor(&tensor_map_weights);
        cute::prefetch_tma_descriptor(&tensor_map_kv);
        cute::prefetch_tma_descriptor(&tensor_map_sf_kv);
    }

    static constexpr uint32_t UMMA_M = 128;
    static constexpr uint32_t BLOCK_QH = BLOCK_Q * kNumHeads;
    static constexpr uint32_t UMMA_N = math::constexpr_align(BLOCK_QH, 8u);
    static constexpr uint32_t UMMA_K = 32;
    static constexpr uint32_t kNumQKBytesPerToken = kHeadDim;
    static constexpr uint32_t SMEM_Q_SIZE_PER_STAGE = BLOCK_QH * kNumQKBytesPerToken;
    static constexpr uint32_t SMEM_KV_SIZE_PER_STAGE = SPLIT_KV * kNumQKBytesPerToken;
    static constexpr uint32_t SMEM_SF_KV_SIZE_PER_STAGE = SPLIT_KV * sizeof(float);
    static constexpr uint32_t kNumWeightBytesPerRow = math::constexpr_align(
        kNumHeads * static_cast<uint32_t>(sizeof(reduce_dtype_t)), 16u);
    static constexpr uint32_t kNumWeightElementsPerRow =
        kNumWeightBytesPerRow / static_cast<uint32_t>(sizeof(reduce_dtype_t));
    static constexpr uint32_t SMEM_WEIGHT_SIZE_PER_STAGE = BLOCK_Q * kNumWeightBytesPerRow;

    DG_STATIC_ASSERT(kNumSpecializedThreads == 128 and kNumMathThreads % 128 == 0, "Invalid threads");
    DG_STATIC_ASSERT(SPLIT_KV == kNumMathWarpGroups * UMMA_M, "Invalid `SPLIT_KV`");
    DG_STATIC_ASSERT(kNumMathWarpGroups <= kNumTmemStages, "Math warp groups exceed TMEM stages");

    using SharedStorage = layout::MQALogitsSharedStorage<kNumHeads, kHeadDim, false, BLOCK_Q, SPLIT_KV,
                                                         kNumQStages, kNumKVStages, kNumTmemStages, qk_dtype_t, reduce_dtype_t>;
    extern __shared__ __align__(SharedStorage::kSwizzleAlignment) uint8_t smem_buffer[];
    auto& smem = *reinterpret_cast<SharedStorage*>(smem_buffer);

    constexpr uint32_t kNumAccumTmemCols = UMMA_N * kNumTmemStages;
    constexpr uint32_t kNumTmemCols = utils::get_num_aligned_tmem_cols<kNumAccumTmemCols>();
    DG_STATIC_ASSERT(kNumTmemCols <= 512, "Too many tensor memory");

    if (warp_idx == kSpecWarpStart + 1 and cute::elect_one_sync()) {
        #pragma unroll
        for (uint32_t i = 0; i < kNumQStages; ++ i) {
            smem.full_q_barriers[i].init(1);
            smem.empty_q_barriers[i].init(kNumMathThreads + 32);
        }
        #pragma unroll
        for (uint32_t i = 0; i < kNumKVStages; ++ i) {
            smem.full_kv_barriers[i].init(1);
            smem.empty_kv_barriers[i].init(kNumMathThreads);
        }
        #pragma unroll
        for (uint32_t i = 0; i < kNumTmemStages; ++i) {
            smem.full_tmem_barriers[i].init(1);
            smem.empty_tmem_barriers[i].init(128);
        }
        cutlass::arch::fence_barrier_init();
    }
    __syncwarp();

    if (warp_idx == kSpecWarpStart + 2)
        cute::TMEM::Allocator1Sm().allocate(kNumTmemCols, &smem.tmem_ptr_in_smem);
    __syncthreads();

    RingPipeline<kNumQStages> q_pipeline;
    RingPipeline<kNumKVStages> kv_pipeline;
    RingPipeline<kNumTmemStages> tmem_pipeline;

    constexpr uint32_t kNumSpecializedRegisters = 56;
    constexpr uint32_t kNumEntryRegisters = (512 / (kNumMathWarpGroups + 1) / 8) * 8;
    constexpr uint32_t kNumMathRegisters = kNumMathWarpGroups == 2 ? 224 :
        ((kNumEntryRegisters * (kNumMathWarpGroups + 1) - kNumSpecializedRegisters) / kNumMathWarpGroups / 8) * 8;
    DG_STATIC_ASSERT(kNumMathRegisters * kNumMathWarpGroups + kNumSpecializedRegisters <= 512,
                     "Register reconfiguration exceeds the CTA pool");

    cudaGridDependencySynchronize();

    if (warp_idx == kSpecWarpStart) {
        cutlass::arch::warpgroup_reg_dealloc<kNumSpecializedRegisters>();
        if (cute::elect_one_sync()) {
            auto scheduler = make_scheduler(sm_idx);
            uint32_t q_block_idx, kv_base, num_kv_splits;
            while (scheduler.next_q_block(q_block_idx, kv_base, num_kv_splits)) {
                CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
                smem.empty_q_barriers[q_stage_idx].wait(q_phase ^ 1);

                const uint32_t q_token_base = scheduler.get_q_tma_token_base(q_block_idx);
                tma::copy<kHeadDim, BLOCK_Q * kNumHeads, 0>(
                    &tensor_map_q, &smem.full_q_barriers[q_stage_idx],
                    smem.smem_q[q_stage_idx], 0, q_token_base * kNumHeads);
                tma::copy<kNumWeightElementsPerRow, BLOCK_Q, 0>(&tensor_map_weights, &smem.full_q_barriers[q_stage_idx], smem.smem_weights[q_stage_idx], 0, q_token_base);
                smem.full_q_barriers[q_stage_idx].arrive_and_expect_tx(SMEM_Q_SIZE_PER_STAGE + SMEM_WEIGHT_SIZE_PER_STAGE);
            }
        }
        __syncwarp();
    } else if (warp_idx == kSpecWarpStart + 1) {
        cutlass::arch::warpgroup_reg_dealloc<kNumSpecializedRegisters>();

        auto scheduler = make_scheduler(sm_idx);
        uint32_t cached_kv_page_base = 0;
        uint32_t cached_kv_page_coord = 0;
        uint32_t q_block_idx, kv_base, num_kv_splits;
        while (scheduler.next_q_block(q_block_idx, kv_base, num_kv_splits)) {
            cached_kv_page_base = cute::numeric_limits<uint32_t>::max();
            #pragma unroll 1
            for (uint32_t kv_split_idx = 0; kv_split_idx < num_kv_splits; ++ kv_split_idx) {
                constexpr uint32_t kPageKV = scheduler_t::kPageKV;
                constexpr uint32_t kNumPagesPerSplit = scheduler_t::kNumPagesPerSplit;
                DG_STATIC_ASSERT(kNumPagesPerSplit <= 32, "Split spans more pages than a warp can cache");

                const uint32_t kv_page_base = (kv_base + kv_split_idx) * kNumPagesPerSplit;
                if (kv_page_base < cached_kv_page_base or kv_page_base + kNumPagesPerSplit > cached_kv_page_base + 32) {
                    cached_kv_page_base = (kv_page_base / 32) * 32;
                    cached_kv_page_coord = scheduler.get_kv_page_coord_by_page_offset(cached_kv_page_base + lane_idx);
                }

                CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
                if (cute::elect_one_sync())
                    smem.empty_kv_barriers[kv_stage_idx].wait(kv_phase ^ 1);
                __syncwarp();

                int page_coords[kNumPagesPerSplit];
                #pragma unroll
                for (uint32_t page_idx = 0; page_idx < kNumPagesPerSplit; ++ page_idx) {
                    const auto src_lane = static_cast<int>(kv_page_base - cached_kv_page_base + page_idx);
                    page_coords[page_idx] = __shfl_sync(0xffffffff, cached_kv_page_coord, src_lane);
                }

                if (cute::elect_one_sync()) {
                    #pragma unroll
                    for (uint32_t page_idx = 0; page_idx < kNumPagesPerSplit; ++ page_idx) {
                        tma::copy<kHeadDim, kPageKV, 0, qk_dtype_t, true>(
                            &tensor_map_kv, &smem.full_kv_barriers[kv_stage_idx],
                            smem.smem_kv[kv_stage_idx] + page_idx * kPageKV * kNumQKBytesPerToken,
                            0, 0, 1, page_coords[page_idx]);
                        tma::copy<kPageKV, 1, 0>(&tensor_map_sf_kv, &smem.full_kv_barriers[kv_stage_idx],
                                                 smem.smem_sf_kv[kv_stage_idx] + page_idx * kPageKV,
                                                 0, page_coords[page_idx]);
                    }
                    smem.full_kv_barriers[kv_stage_idx].arrive_and_expect_tx(SMEM_KV_SIZE_PER_STAGE + SMEM_SF_KV_SIZE_PER_STAGE);
                }
                __syncwarp();
            }
        }
    } else if (warp_idx == kSpecWarpStart + 2) {
        cutlass::arch::warpgroup_reg_dealloc<kNumSpecializedRegisters>();
        DG_TRAP_ONLY_DEVICE_ASSERT(ptx::ld_shared(&smem.tmem_ptr_in_smem) == 0);

        auto scheduler = make_scheduler(sm_idx);
        uint32_t q_block_idx, kv_base, num_kv_splits;
        while (scheduler.next_q_block(q_block_idx, kv_base, num_kv_splits)) {
            CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
            smem.full_q_barriers[q_stage_idx].wait(q_phase);

            for (uint32_t kv_split_idx = 0; kv_split_idx < num_kv_splits; ++ kv_split_idx) {
                CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
                smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);

                if (cute::elect_one_sync()) {
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumMathWarpGroups; ++ i) {
                        CUTE_TIE_DECL(tmem_pipeline.advance(), tmem_stage_idx, tmem_phase);
                        uint32_t tmem_addr = tmem_stage_idx * UMMA_N;

                        smem.empty_tmem_barriers[tmem_stage_idx].wait(tmem_phase ^ 1);
                        ptx::tcgen05_after_thread_sync();

                        auto instr_desc = cute::UMMA::make_instr_desc<cutlass::float_e4m3_t, cutlass::float_e4m3_t, float,
                                                                        UMMA_M, UMMA_N, cute::UMMA::Major::K, cute::UMMA::Major::K>();
                        auto runtime_instr_desc = cute::UMMA::make_runtime_instr_desc(instr_desc);
                        #pragma unroll
                        for (uint32_t k = 0; k < kHeadDim / UMMA_K; ++ k) {
                            auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kHeadDim>(
                                smem.smem_kv[kv_stage_idx], i * UMMA_M, k * UMMA_K);
                            auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kHeadDim>(
                                smem.smem_q[q_stage_idx], 0, k * UMMA_K);
                            ptx::SM100_MMA_F8F6F4_SS::fma(a_desc, b_desc, tmem_addr, k, runtime_instr_desc);
                        }

                        ptx::umma_arrive_no_elect(smem.full_tmem_barriers[tmem_stage_idx]);
                    }
                }
                __syncwarp();
            }
            smem.empty_q_barriers[q_stage_idx].arrive();
        }
    } else if (warp_idx == kSpecWarpStart + 3) {
        cutlass::arch::warpgroup_reg_dealloc<kNumSpecializedRegisters>();
    } else if (warp_idx < kSpecWarpStart) {
        cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();

        const auto local_math_warp_idx = warp_idx;
        const auto math_warpgroup_idx = local_math_warp_idx / 4;
        const auto math_thread_idx = local_math_warp_idx * 32 + lane_idx;
        tmem_pipeline.advance(math_warpgroup_idx);

        DG_STATIC_ASSERT(kNumHeads == 32, "32 index heads");
        float accum[kNumHeads];

        auto scheduler = make_scheduler(sm_idx);
        uint32_t q_block_idx, kv_base, num_kv_splits;
        uint32_t seq_k_start[1], seq_k_end[1];
        while (scheduler.template next_q_block<false>(
                q_block_idx, kv_base, num_kv_splits, seq_k_start, seq_k_end)) {
            CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
            smem.full_q_barriers[q_stage_idx].wait(q_phase);

            const auto process_q_block = [&](auto num_valid_tokens_t) {
                constexpr uint32_t kNumValidTokens = decltype(num_valid_tokens_t)::value;

                for (uint32_t kv_split_idx = 0; kv_split_idx < num_kv_splits; ++ kv_split_idx) {
                    auto kv_offset = scheduler.get_logits_col(kv_base, kv_split_idx, math_thread_idx);

                    CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
                    smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);
                    const float scale_kv = ptx::ld_shared(smem.smem_sf_kv[kv_stage_idx] + math_thread_idx);

                    CUTE_TIE_DECL(tmem_pipeline.advance(kNumMathWarpGroups), tmem_stage_idx, tmem_phase);
                    smem.full_tmem_barriers[tmem_stage_idx].wait(tmem_phase);
                    ptx::tcgen05_after_thread_sync();

                    // Release KV smem only after UMMA commits TMEM; earlier release races TMA overwrite
                    cutlass::arch::fence_view_async_shared();
                    smem.empty_kv_barriers[kv_stage_idx].arrive();

                    #pragma unroll
                    for (uint32_t i = 0; i < kNumValidTokens; ++ i) {
                        uint32_t tmem_addr = tmem_stage_idx * UMMA_N + i * kNumHeads;
                        ptx::tmem_load_32dp32b<kNumHeads / 2>(tmem_addr, reinterpret_cast<uint32_t*>(accum));
                        cutlass::arch::fence_view_async_tmem_load();
                        ptx::tmem_load_32dp32b<kNumHeads / 2>(tmem_addr + kNumHeads / 2,
                                                              reinterpret_cast<uint32_t*>(accum + kNumHeads / 2));
                        cutlass::arch::fence_view_async_tmem_load();

                        if (i == kNumValidTokens - 1) {
                            ptx::tcgen05_before_thread_sync();
                            smem.empty_tmem_barriers[tmem_stage_idx].arrive();
                        }

                        const float* w_row = smem.smem_weights[q_stage_idx] + i * kNumWeightElementsPerRow;
                        auto sum_0 = make_float2(0, 0);
                        auto sum_1 = make_float2(0, 0);
                        const auto transform = [&](const uint32_t& j, const float2& sum) {
                            auto a_0 = make_float2(accum[j], accum[j + 1]);
                            auto a_1 = make_float2(fabsf(accum[j]), fabsf(accum[j + 1]));
                            auto b = make_float2(ptx::ld_shared(w_row + j), ptx::ld_shared(w_row + j + 1));
                            return __ffma2_rn(__fadd2_rn(a_0, a_1), b, sum);
                        };

                        #pragma unroll
                        for (uint32_t j = 0; j < kNumHeads; j += 4) {
                            sum_0 = transform(j, sum_0);
                            sum_1 = transform(j + 2, sum_1);
                        }

                        auto sum = __fadd2_rn(sum_0, sum_1);
                        const float reduced = (sum.x + sum.y) / 2;
                        const auto q_offset = scheduler.get_logits_row(q_block_idx, i) * static_cast<uint64_t>(logits_stride);
                        logits[q_offset + kv_offset] = reduced * scale_kv;
                    }
                }
            };

            dispatch_num_block_tokens<BLOCK_Q>(scheduler.get_num_block_tokens(q_block_idx), process_q_block);

            cutlass::arch::fence_view_async_shared();
            smem.empty_q_barriers[q_stage_idx].arrive();
        }

        cutlass::arch::NamedBarrier(kNumMathThreads, 0).sync();
        if (warp_idx == 0)
            cute::TMEM::Allocator1Sm().free(0, kNumTmemCols);
    }
}


inline constexpr uint32_t kHeads = 32;
inline constexpr uint32_t kHeadDim = 128;
inline constexpr uint32_t kPageKV = 64;
inline constexpr uint32_t kSplitKV = 256;
inline constexpr uint32_t kSpecThreads = 128;
inline constexpr uint32_t kMathThreads = 256;
inline constexpr uint32_t kTmemStages = 2;

template <uint32_t kRows, uint32_t kQStages, uint32_t kKVStages>
using Storage = layout::MQALogitsSharedStorage<
    kHeads,
    kHeadDim,
    false,
    kRows,
    kSplitKV,
    kQStages,
    kKVStages,
    kTmemStages,
    cutlass::float_e4m3_t,
    float>;

template <uint32_t kRows, uint32_t kQStages, uint32_t kKVStages>
__global__ __launch_bounds__(kSpecThreads + kMathThreads, 1) void paged_mqa_logits_one_pass_kernel(
    const uint32_t num_q_tokens_total,
    const uint32_t logits_stride,
    const uint32_t block_table_stride,
    const uint32_t* context_lens,
    float* logits,
    const uint32_t* block_table,
    const uint32_t* schedule_meta,
    const __grid_constant__ cute::TmaDescriptor tensor_map_q,
    const __grid_constant__ cute::TmaDescriptor tensor_map_kv,
    const __grid_constant__ cute::TmaDescriptor tensor_map_sf_kv,
    const __grid_constant__ cute::TmaDescriptor tensor_map_weights) {
  DG_STATIC_ASSERT(kRows >= 1 and kRows * kHeads <= 256, "one Q block of at most 256 row-heads");
  const auto make_scheduler = [&](const uint32_t& sm_idx) {
    return PagedScheduler<kRows, kRows, kSplitKV, kPageKV, 16>(
        sm_idx, context_lens, schedule_meta, block_table, block_table_stride, num_q_tokens_total);
  };
  paged_core_fp8<
      kHeads,
      kHeadDim,
      kRows,
      kSplitKV,
      kQStages,
      kKVStages,
      kTmemStages,
      kSpecThreads,
      kMathThreads,
      decltype(make_scheduler)>(
      logits_stride, logits, tensor_map_q, tensor_map_kv, tensor_map_sf_kv, tensor_map_weights, make_scheduler);
}

}  // namespace deep_gemm::legacy::sglang_one_pass

namespace sglang {

namespace host::paged_mqa_logits_one_pass {

inline constexpr uint32_t kHeads = 32;
inline constexpr uint32_t kHeadDim = 128;
inline constexpr uint32_t kPageKV = 64;

/// The index-K pool [pages, 64 * 132] (uint8, any page stride): FP8 keys (3D, 128 B swizzle) and the fp32
/// per-key scales after each page's keys.
inline auto make_kv_maps(const void* base, uint64_t num_pages, uint64_t page_stride) {
  const auto kv = tma::make_map(
      base,
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      {kHeadDim, kPageKV, num_pages},
      {kHeadDim, page_stride},
      {kHeadDim, kPageKV, 1},
      {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});
  const auto sf = tma::make_map(
      static_cast<const uint8_t*>(base) + kPageKV * kHeadDim,
      CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
      {kPageKV, num_pages},
      {page_stride},
      {kPageKV, 1});
  return std::pair{kv, sf};
}

/// Q [tokens * 32, 128] (uint8, 128 B swizzle) and weights [tokens, 32] (fp32), one box per request's rows.
inline auto make_q_maps(const void* q, const void* weights, uint64_t tokens, uint64_t weight_stride, uint32_t rows) {
  const auto q_map = tma::make_map(
      q,
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      {kHeadDim, tokens * kHeads},
      {kHeadDim},
      {kHeadDim, rows * kHeads},
      {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});
  const auto w_map = tma::make_map(
      weights, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, {kHeads, tokens}, {weight_stride * sizeof(float)}, {kHeads, rows});
  return std::pair{q_map, w_map};
}

}  // namespace host::paged_mqa_logits_one_pass

/// \brief DeepGEMM's fp8_paged_mqa_logits(q, kv_cache, weights, context_lens, block_table, schedule_metadata,
/// max_context_len, clean_logits=False) for kRows rows per request, read in one pass over each request's index K.
/// \tparam kRows rows per request (5..7: the verify / draft-extend rows of 4..6 speculative steps).
template <uint32_t kRows, uint32_t kQStages, uint32_t kKVStages, bool kUsePDL>
struct PagedMQALogitsOnePass {
  static constexpr auto kernel =
      deep_gemm::legacy::sglang_one_pass::paged_mqa_logits_one_pass_kernel<kRows, kQStages, kKVStages>;
  static constexpr uint32_t kSmemBytes =
      sizeof(deep_gemm::legacy::sglang_one_pass::Storage<kRows, kQStages, kKVStages>);
  static constexpr uint32_t kThreads =
      deep_gemm::legacy::sglang_one_pass::kSpecThreads + deep_gemm::legacy::sglang_one_pass::kMathThreads;

  /// \param q [B * kRows, 32, 128] FP8 E4M3 viewed as uint8.
  /// \param kv_cache [pages, 64 * 132] uint8: per page 64 x 128 FP8 keys, then 64 fp32 scales.
  /// \param weights [B * kRows, 32] fp32.
  /// \param context_lens [B, kRows] int32, each row's own length.
  /// \param block_table [B, W] int32.
  /// \param schedule_metadata [num_sms + 1, 2] int32, deep_gemm.get_paged_mqa_logits_metadata(context_lens, 64).
  /// \param logits [B * kRows, L] fp32, L a multiple of 256 covering max_context_len; garbage past a row's length.
  static void
  run(tvm::ffi::TensorView q,
      tvm::ffi::TensorView kv_cache,
      tvm::ffi::TensorView weights,
      tvm::ffi::TensorView context_lens,
      tvm::ffi::TensorView block_table,
      tvm::ffi::TensorView schedule_metadata,
      tvm::ffi::TensorView logits) {
    using namespace host;
    using namespace host::paged_mqa_logits_one_pass;
    auto T = SymbolicSize{"num_rows"};
    auto B = SymbolicSize{"batch_size"};
    auto P = SymbolicSize{"num_pages"};
    auto PS = SymbolicSize{"page_stride"};
    auto WS = SymbolicSize{"weights_stride"};
    auto BTS = SymbolicSize{"block_table_stride"};
    auto S = SymbolicSize{"num_sms_plus_1"};
    auto L = SymbolicSize{"logits_width"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({T, kHeads, kHeadDim})  //
        .with_dtype<uint8_t>()
        .with_device(device_)
        .verify(q);
    TensorMatcher({P, kPageKV * (kHeadDim + 4)})  //
        .with_strides({PS, 1})
        .with_dtype<uint8_t>()
        .with_device(device_)
        .verify(kv_cache);
    TensorMatcher({T, kHeads})  //
        .with_strides({WS, 1})
        .with_dtype<float>()
        .with_device(device_)
        .verify(weights);
    TensorMatcher({B, kRows})  //
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(context_lens);
    TensorMatcher({B, -1})  //
        .with_strides({BTS, 1})
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(block_table);
    TensorMatcher({S, 2})  //
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(schedule_metadata);
    TensorMatcher({T, L})  //
        .with_dtype<float>()
        .with_device(device_)
        .verify(logits);
    const auto num_rows = static_cast<uint64_t>(T.unwrap());
    CHECK_HOST(num_rows == static_cast<uint64_t>(B.unwrap()) * kRows) << "num_rows " << num_rows;
    CHECK_HOST(L.unwrap() % 256 == 0) << "logits width " << L.unwrap() << " % 256";
    if (num_rows == 0) return;
    const auto [kv_map, sf_map] = make_kv_maps(kv_cache.data_ptr(), P.unwrap(), PS.unwrap());
    const auto [q_map, w_map] = make_q_maps(q.data_ptr(), weights.data_ptr(), num_rows, WS.unwrap(), kRows);
    runtime::set_max_dynamic_smem_per_device<kernel>(device_.unwrap(), kSmemBytes);
    LaunchKernel(static_cast<uint32_t>(S.unwrap() - 1), kThreads, device_.unwrap(), kSmemBytes)
        .config({.use_pdl = kUsePDL})(
            kernel,
            static_cast<uint32_t>(num_rows),
            static_cast<uint32_t>(L.unwrap()),
            static_cast<uint32_t>(BTS.unwrap()),
            static_cast<const uint32_t*>(context_lens.data_ptr()),
            static_cast<float*>(logits.data_ptr()),
            static_cast<const uint32_t*>(block_table.data_ptr()),
            static_cast<const uint32_t*>(schedule_metadata.data_ptr()),
            q_map,
            kv_map,
            sf_map,
            w_map);
  }
};

}  // namespace sglang
