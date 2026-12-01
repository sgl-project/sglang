// SPDX-License-Identifier: Apache-2.0
// Derived in part from DeepSeek DeepGEMM (MIT License), modified for non-gated
// ReLU2 Ergo MegaMoE ring-size and buffer-offset computation.
//
// Upstream DeepGEMM notice:
//
// MIT License
//
// Copyright (c) 2025 DeepSeek
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

// DeepGEMM defines DG_UNIFIED_ASSERT as `asm("trap;")` whenever __CUDACC__ is
// set, which fails host assembly when a .cu file instantiates MegaMoEBuffer on
// host. Dispatch on __CUDA_ARCH__ so host checks raise cleanly.
#ifndef DG_UNIFIED_ASSERT
#ifdef __CUDA_ARCH__
#define DG_UNIFIED_ASSERT(cond) DG_DEVICE_ASSERT(cond)
#else
#define DG_UNIFIED_ASSERT(cond) CHECK_HOST(cond)
#endif
#endif

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/scheduler/mega_moe.cuh>

#include <algorithm>
#include <cstdint>

namespace sglang::ergo_megamoe {

inline int
get_num_max_live_pool_blocks_nongated(int num_total_m_blocks, int num_sms, int hidden, int intermediate_hidden) {
  constexpr int kMegaMoEBlockN = 128;
  constexpr int kNumCTAsPerCluster = 2;
  const int l1_shape_n = intermediate_hidden;

  CHECK_HOST(l1_shape_n % (kNumCTAsPerCluster * kMegaMoEBlockN) == 0)
      << "intermediate_hidden must be a multiple of 256, got " << intermediate_hidden;
  CHECK_HOST(hidden % (kNumCTAsPerCluster * kMegaMoEBlockN) == 0) << "hidden must be a multiple of 256, got " << hidden;
  CHECK_HOST(num_sms > 0 && num_sms % kNumCTAsPerCluster == 0)
      << "num_sms must be a positive even integer, got " << num_sms;

  const int num_clusters = num_sms / kNumCTAsPerCluster;
  const int num_l1_n_clusters = l1_shape_n / (kNumCTAsPerCluster * kMegaMoEBlockN);
  const int num_l2_n_clusters = hidden / (kNumCTAsPerCluster * kMegaMoEBlockN);
  const int num_l1_clusters = num_total_m_blocks * num_l1_n_clusters;
  const int num_l1_waves = deep_gemm::math::constexpr_ceil_div(num_l1_clusters, num_clusters);
  const int num_min_l1_warmup_waves =
      deep_gemm::sched::get_num_l1_warmup_waves(num_total_m_blocks, num_clusters, num_l1_n_clusters, num_l2_n_clusters);
  const int num_l1_warmup_waves = std::min(num_min_l1_warmup_waves, num_l1_waves);
  const int num_l1_warmup_clusters = std::min(num_l1_warmup_waves * num_clusters, num_l1_clusters);
  const int num_live_blocks_after_warmup =
      deep_gemm::math::constexpr_ceil_div(num_l1_warmup_clusters, num_l1_n_clusters);
  const int frontier_growth = num_l2_n_clusters > num_l1_n_clusters
                                  ? deep_gemm::math::constexpr_ceil_div(
                                        num_total_m_blocks * (num_l2_n_clusters - num_l1_n_clusters), num_l2_n_clusters)
                                  : 0;
  const int wave_margin =
      deep_gemm::math::constexpr_ceil_div(num_clusters, std::min(num_l1_n_clusters, num_l2_n_clusters));
  return std::min(num_total_m_blocks, num_live_blocks_after_warmup + frontier_growth + wave_margin);
}

struct ErgoMegaMoELayout {
  static void compute(
      int64_t num_ranks,
      int64_t num_experts,
      int64_t num_max_tokens_per_rank,
      int64_t num_topk,
      int64_t hidden,
      int64_t intermediate_hidden,
      int64_t num_sms,
      bool use_fp8_combine,
      tvm::ffi::TensorView out_layout) {
    using namespace deep_gemm;
    using namespace sglang::host;

    TensorMatcher({12}).with_dtype<int64_t>().with_device<kDLCPU>().verify(out_layout);
    CHECK_HOST(num_ranks > 0 && num_experts % num_ranks == 0)
        << "num_experts (" << num_experts << ") must be divisible by num_ranks (" << num_ranks << ")";
    CHECK_HOST(hidden % 512 == 0 && intermediate_hidden % 256 == 0)
        << "Unsupported Ergo MegaMoE dims: hidden=" << hidden << ", intermediate=" << intermediate_hidden;
    CHECK_HOST(num_max_tokens_per_rank > 0 && num_max_tokens_per_rank % layout::kLCMCandidateBlockM == 0)
        << "num_max_tokens_per_rank (" << num_max_tokens_per_rank << ") must be a positive multiple of "
        << layout::kLCMCandidateBlockM;

    const int num_experts_per_rank = static_cast<int>(num_experts / num_ranks);
    const int num_active_topk = std::min(static_cast<int>(num_topk), num_experts_per_rank);
    const int num_max_routed_tokens = static_cast<int>(num_max_tokens_per_rank * num_ranks) * num_active_topk;

    int num_ring_tokens = 0;
    for (const int block_m : layout::kCandidateBlockM) {
      const int num_pool_blocks =
          deep_gemm::math::constexpr_ceil_div(num_max_routed_tokens, block_m) + num_experts_per_rank;
      const int num_live_pool_blocks = get_num_max_live_pool_blocks_nongated(
          num_pool_blocks, static_cast<int>(num_sms), static_cast<int>(hidden), static_cast<int>(intermediate_hidden));
      num_ring_tokens = std::max(num_ring_tokens, num_live_pool_blocks * block_m);
    }
    num_ring_tokens = deep_gemm::math::align(num_ring_tokens, layout::kLCMCandidateBlockM);
    if (num_max_tokens_per_rank >= 6144) {
      num_ring_tokens = layout::get_num_max_pool_tokens(
          static_cast<int>(num_ranks),
          static_cast<int>(num_max_tokens_per_rank),
          static_cast<int>(num_topk),
          num_experts_per_rank);
    }

    int num_sf_ring_tokens = 0;
    for (const int block_m : layout::kCandidateBlockM) {
      num_sf_ring_tokens = std::max(num_sf_ring_tokens, layout::get_num_sf_ring_tokens(num_ring_tokens, block_m));
    }

    const auto mega_buffer = layout::MegaMoEBuffer(
        nullptr,
        static_cast<uint32_t>(hidden),
        static_cast<uint32_t>(intermediate_hidden),
        static_cast<uint32_t>(num_ranks),
        static_cast<uint32_t>(num_experts),
        static_cast<uint32_t>(num_max_tokens_per_rank),
        static_cast<uint32_t>(num_topk),
        static_cast<uint32_t>(num_ring_tokens),
        static_cast<uint32_t>(num_sf_ring_tokens),
        MmaKind::MXFP8FP4,
        /*num_shared_experts=*/0u,
        use_fp8_combine);

    auto* out = static_cast<int64_t*>(out_layout.data_ptr());
    out[0] = mega_buffer.get_num_bytes();
    out[1] = static_cast<int64_t>(num_ring_tokens);
    out[2] = static_cast<int64_t>(num_sf_ring_tokens);
    out[3] = reinterpret_cast<int64_t>(mega_buffer.input_token_buffer.base);
    out[4] = reinterpret_cast<int64_t>(mega_buffer.input_sf_buffer.base);
    out[5] = reinterpret_cast<int64_t>(mega_buffer.input_topk_idx_buffer.base);
    out[6] = reinterpret_cast<int64_t>(mega_buffer.input_topk_weights_buffer.base);
    out[7] = reinterpret_cast<int64_t>(mega_buffer.l1_token_buffer.base);
    out[8] = reinterpret_cast<int64_t>(mega_buffer.l1_sf_buffer.base);
    out[9] = reinterpret_cast<int64_t>(mega_buffer.l2_token_buffer.base);
    out[10] = reinterpret_cast<int64_t>(mega_buffer.l2_sf_buffer.base);
    out[11] = reinterpret_cast<int64_t>(mega_buffer.input_x_scales_buffer.base);
  }
};

}  // namespace sglang::ergo_megamoe
