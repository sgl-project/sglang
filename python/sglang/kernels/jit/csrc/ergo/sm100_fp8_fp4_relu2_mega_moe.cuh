// SPDX-License-Identifier: Apache-2.0
// Derived from DeepSeek DeepGEMM `sm100_fp8_fp4_mega_moe.cuh` (MIT License),
// modified for non-gated ReLU2 activation, 2D per-expert post-expert RMSNorm
// scales, and 4-chunk combine.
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

#include <sgl_kernel/once.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/ptx/async.cuh>

#ifndef DG_UNIFIED_ASSERT
#ifdef __CUDA_ARCH__
#define DG_UNIFIED_ASSERT(cond) DG_DEVICE_ASSERT(cond)
#else
#define DG_UNIFIED_ASSERT(cond) CHECK_HOST(cond)
#endif
#endif

#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <deep_gemm/comm/barrier.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/mma/sm100.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>
#include <deep_gemm/ptx/tma.cuh>
#include <deep_gemm/ptx/utils.cuh>
#include <deep_gemm/scheduler/mega_moe.cuh>

#include <cstdint>
#include <type_traits>
#include <vector>

namespace sglang::ergo_megamoe {

using namespace deep_gemm;

// Non-gated L2 K-block dependency: each L1 N-block produces a full BLOCK_N output width.
template <uint32_t L1_SHAPE_N, uint32_t BLOCK_N, uint32_t BLOCK_K, bool kUseMask = (L1_SHAPE_N / BLOCK_N <= 64)>
struct ReLU2L2KBlockDependency;

template <uint32_t L1_SHAPE_N, uint32_t BLOCK_N, uint32_t BLOCK_K>
struct ReLU2L2KBlockDependency<L1_SHAPE_N, BLOCK_N, BLOCK_K, true> {
  static constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
  static constexpr uint32_t kNumL1BlockNsPerL2KBlock = BLOCK_K / BLOCK_N;
  static constexpr uint64_t kFullMask = kNumL1BlockNs == 64 ? ~0ull : (1ull << kNumL1BlockNs) - 1;
  DG_STATIC_ASSERT(kNumL1BlockNs <= 64, "Too many L1 N blocks for the L2 readiness mask");
  DG_STATIC_ASSERT(BLOCK_K % BLOCK_N == 0, "Invalid L1/L2 shape relationship");

  const uint64_t* mask_ptr;
  uint64_t expected_mask, pending_mask = kFullMask;

  CUTLASS_DEVICE ReLU2L2KBlockDependency(const uint64_t* mask_ptr, const uint32_t& generation_idx)
      : mask_ptr(mask_ptr), expected_mask(generation_idx & 1 ? 0ull : kFullMask) {}

  CUTLASS_DEVICE static void arrive(const uint64_t* mask_ptr, const uint32_t& n_block_idx) {
    ptx::red_xor_rel(mask_ptr, 1ull << n_block_idx);
  }

  CUTLASS_DEVICE void wait(const uint32_t& k_block_idx) {
    const auto k_block_mask = ((1ull << kNumL1BlockNsPerL2KBlock) - 1) << (k_block_idx * kNumL1BlockNsPerL2KBlock);
    while (pending_mask & k_block_mask)
      pending_mask = ptx::ld_acq_gpu(mask_ptr) ^ expected_mask;
  }
};

template <uint32_t L1_SHAPE_N, uint32_t BLOCK_N, uint32_t BLOCK_K>
struct ReLU2L2KBlockDependency<L1_SHAPE_N, BLOCK_N, BLOCK_K, false> {
  static constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
  DG_STATIC_ASSERT(BLOCK_K % BLOCK_N == 0, "Invalid L1/L2 shape relationship");

  const uint64_t* count_ptr;
  uint64_t expected_count;
  bool ready = false;

  CUTLASS_DEVICE ReLU2L2KBlockDependency(const uint64_t* count_ptr, const uint32_t& generation_idx)
      : count_ptr(count_ptr), expected_count((static_cast<uint64_t>(generation_idx) + 1) * kNumL1BlockNs) {}

  CUTLASS_DEVICE static void arrive(const uint64_t* count_ptr, const uint32_t&) {
    ptx::red_add_rel(count_ptr, uint64_t{1});
  }

  CUTLASS_DEVICE void wait(const uint32_t&) {
    if (not ready) {
      while (ptx::ld_acq_gpu(count_ptr) < expected_count) {
      }
      ready = true;
    }
  }
};

// SiTU (Kimi-K3 / EB): gate beta * tanh(g / beta) * sigmoid(g); up' linear_beta * tanh(u / linear_beta).
//
// The equal-transform shortcut is exact only for the K3 config: the gate identity
//     sigmoid(g) = (1 + tanh(g/2)) / 2,   tanh(g/2) = 2T / (1 + T^2),   T = tanh(g/4)
//   => 4 * tanh(g/4) * sigmoid(g) = 2T(1+T)^2 / (1 + T^2)
// needs beta == 4, and the tanh-only up branch needs linear_beta == 25. Both helpers fall back to
// the literal definition for any other pair, so a different config stays correct -- just slower.
template <bool kFastMath, float kSituBeta, float kSituLinearBeta>
__forceinline__ __device__ float2 sm100_fp8_fp4_mega_moe_situ_gate(float2 gate) {
  if constexpr (kSituBeta == 4.0f and kSituLinearBeta == 25.0f) {
    const float2 one = {1.0f, 1.0f};
    const float2 q = __fmul2_rn(gate, make_float2(0.25f, 0.25f));
    float2 t;
    if constexpr (kFastMath) {
      t = {__tanhf(q.x), __tanhf(q.y)};
    } else {
      t = {tanhf(q.x), tanhf(q.y)};
    }
    const float2 s = __fadd2_rn(t, one);                              // 1 + T
    const float2 d = __ffma2_rn(t, t, one);                           // 1 + T^2
    const float2 n = __fmul2_rn(__fadd2_rn(t, t), __fmul2_rn(s, s));  // 2T (1+T)^2
    if constexpr (kFastMath) {
      return __ffma2_rn(n, make_float2(math::fast_rcp(d.x), math::fast_rcp(d.y)), make_float2(0.0f, 0.0f));
    } else {
      return {n.x / d.x, n.y / d.y};
    }
  } else {
    float2 t;
    if constexpr (kFastMath) {
      t = {__tanhf(gate.x / kSituBeta), __tanhf(gate.y / kSituBeta)};
    } else {
      t = {tanhf(gate.x / kSituBeta), tanhf(gate.y / kSituBeta)};
    }
    const auto neg_gate_exp =
        make_float2(kFastMath ? __expf(-gate.x) : expf(-gate.x), kFastMath ? __expf(-gate.y) : expf(-gate.y));
    const auto denom = __fadd2_rn({1.0f, 1.0f}, neg_gate_exp);
    float2 sig;
    if constexpr (kFastMath) {
      sig = {math::fast_rcp(denom.x), math::fast_rcp(denom.y)};
    } else {
      sig = {1.0f / denom.x, 1.0f / denom.y};
    }
    return __fmul2_rn(__fmul2_rn(t, make_float2(kSituBeta, kSituBeta)), sig);
  }
}

template <bool kFastMath, float kSituBeta, float kSituLinearBeta>
__forceinline__ __device__ float2 sm100_fp8_fp4_mega_moe_situ_up(float2 up) {
  if constexpr (kSituBeta == 4.0f and kSituLinearBeta == 25.0f) {
    if constexpr (kFastMath) {
      const float2 q = __fmul2_rn(up, make_float2(0.04f, 0.04f));
      const float2 t = {__tanhf(q.x), __tanhf(q.y)};
      return __ffma2_rn(t, make_float2(kSituLinearBeta, kSituLinearBeta), make_float2(0.0f, 0.0f));
    } else {
      return {kSituLinearBeta * tanhf(up.x / kSituLinearBeta), kSituLinearBeta * tanhf(up.y / kSituLinearBeta)};
    }
  } else {
    float2 t;
    if constexpr (kFastMath) {
      t = {__tanhf(up.x / kSituLinearBeta), __tanhf(up.y / kSituLinearBeta)};
    } else {
      t = {tanhf(up.x / kSituLinearBeta), tanhf(up.y / kSituLinearBeta)};
    }
    return __fmul2_rn(t, make_float2(kSituLinearBeta, kSituLinearBeta));
  }
}

template <
    uint32_t kNumMaxTokensPerRank,
    uint32_t kHidden,
    uint32_t kIntermediateHidden,
    uint32_t kNumExperts,
    uint32_t kNumSharedExperts,
    uint32_t kNumTopk,
    uint32_t BLOCK_M,
    uint32_t BLOCK_N,
    uint32_t BLOCK_K,
    uint32_t STORE_BLOCK_M_L1,
    uint32_t STORE_BLOCK_M_L2,
    uint32_t SF_BLOCK_M,
    uint32_t SF_BLOCK_N,
    MmaKind kMmaKind,
    uint32_t kNumRingTokens,
    uint32_t kNumSFRingTokens,
    uint32_t kNumStages,
    uint32_t kNumBytesPerPull,
    uint32_t kNumDispatchThreads,
    uint32_t kNumNonEpilogueThreads,
    uint32_t kNumEpilogueThreads,
    uint32_t kNumSMs,
    uint32_t kNumRanks,
    MegaMoEActivation kActivation,
    bool kFastMath,
    bool kUseXScales,
    bool kWithL1Alphas,
    bool kWithL2Alphas,
    bool kWithL2ActScales,
    // When true, the L2 epilogue ships FP8 E4M3 + a per-(token, N block) UE8M0 SF over
    // NVLink instead of BF16, and the combine reduce dequantizes on the fly. Halves the
    // second all-to-all's bytes per token. Independent of the MMA kind, which only
    // controls the dispatch a2a and the mainloops.
    bool kUseFp8Combine,
    typename weight_dtype_t,
    bool kWithPostExpertNorm = false,
    bool kPostNormWeightFirst = false,
    bool kPostNormHasWeight = false,
    MegaMoEWeightLayout kWeightLayout = MegaMoEWeightLayout::GateUpBlock8,
    // SM107 only: K=64 `kind::mxf8f6f4` MMAs on packed FP4 routed weights (FP8 x FP4)
    bool kUseSM107K64 = false,
    // SIMT dispatch pull (no SMEM send buffer)
    bool kUseSimtPull = false,
    bool kBroadcastY = false,
    bool kPostNormPerExpert = false,
    bool kHasShared = (kNumSharedExperts > 0),
    bool kIsGated = false,
    uint32_t L1_SHAPE_N = kIsGated ? kIntermediateHidden * 2 : kIntermediateHidden,
    uint32_t L1_SHAPE_K = kHidden,
    uint32_t L2_SHAPE_N = kHidden,
    uint32_t L2_SHAPE_K = kIntermediateHidden,
    uint32_t SHARED_L2_SHAPE_K = L2_SHAPE_K * kNumSharedExperts,
    uint32_t kNumDispatchWarps = kNumDispatchThreads / 32,
    uint32_t kNumMMANonEpilogueWarps = kNumNonEpilogueThreads / 32,
    uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32,
    uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4,
    uint32_t kNumThreads = kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads,
    uint32_t kNumTokensPerWarp = 32 / kNumTopk,
    uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks,
    uint32_t kNumRingBlocks = kNumRingTokens / BLOCK_M,
    uint32_t kNumSharedSFTokens = layout::get_num_max_shared_sf_tokens(kNumMaxTokensPerRank),
    typename task_info_t = sched::TaskInfo<kHasShared> >
CUTLASS_GLOBAL __launch_bounds__(kNumThreads, 1) void sm100_fp8_fp4_relu2_mega_moe_impl(
    void* y,
    int* cumulative_local_expert_recv_stats,
    const float* __restrict__ l1_alphas,
    const float* __restrict__ l2_alphas,
    const float* __restrict__ l2_act_scales,
    const float* __restrict__ post_expert_norm_weight,
    const float post_norm_eps,
    const uint32_t num_tokens,
    const __grid_constant__ layout::SymBuffer<kNumRanks> sym_buffer,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_output,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_weights_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_output,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_weights_sf,
    const uint8_t* sm_locality_domains) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)) or defined(__CLION_IDE__)
  constexpr bool kUseShuffledWeights = kWeightLayout == MegaMoEWeightLayout::RowShuffled;
  constexpr bool kUseUpGateBlock16 = kWeightLayout == MegaMoEWeightLayout::UpGateBlock16;
  constexpr bool kUseInterleavedWeights = kWeightLayout == MegaMoEWeightLayout::GateUpInterleaved or kUseUpGateBlock16;
  constexpr bool kUseSitu = kActivation == MegaMoEActivation::SiTU;
  constexpr float kSwiGLUAlpha = kActivation == MegaMoEActivation::SwiGLUOAI ? 1.702f : 0.0f;
  using Barrier = cutlass::arch::ClusterTransactionBarrier;
  using Allocator = ptx::Allocator2Sm;

  // Use one domain when clusters cannot split evenly across device locality domains
  constexpr uint32_t kNumLocalityDomains = L1_SHAPE_N % (BLOCK_N * 2 * kNumDeviceLocalityDomains) == 0 and
                                                   L2_SHAPE_N % (BLOCK_N * 2 * kNumDeviceLocalityDomains) == 0
                                               ? kNumDeviceLocalityDomains
                                               : 1;

  // Template checks
  DG_STATIC_ASSERT(kNumDispatchThreads % 128 == 0, "Invalid number of dispatch threads");
  DG_STATIC_ASSERT(kNumNonEpilogueThreads == 128, "Invalid number of MMA non-epilogue threads");
  DG_STATIC_ASSERT(kNumEpilogueThreads % 128 == 0, "Invalid number of MMA epilogue and combine threads");
  DG_STATIC_ASSERT(kNumExperts % kNumRanks == 0, "Invalid number of experts or ranks");
  DG_STATIC_ASSERT(
      not kWithPostExpertNorm or kNumSharedExperts == 0, "Post-expert norm does not support shared experts");
  DG_STATIC_ASSERT(
      kWithPostExpertNorm or not kPostNormHasWeight, "Post-expert norm weight without the post-expert norm");
  DG_STATIC_ASSERT(
      not kPostNormPerExpert or (kPostNormHasWeight and not kPostNormWeightFirst),
      "Per-expert post-expert norm weight requires post-norm weight without weight-first");
  DG_STATIC_ASSERT(
      not kIsGated and kMmaKind == MmaKind::MXFP8FP4 and not kUseShuffledWeights and not kUseInterleavedWeights,
      "Non-gated ReLU2 MegaMoE requires MXFP8FP4 MMA with plain weights");
  DG_STATIC_ASSERT(
      not kUseShuffledWeights or (kMmaKind == MmaKind::NVFP4 and kNumSharedExperts == 0),
      "TRT weight layout requires routed NVFP4 experts");
  DG_STATIC_ASSERT(
      not kUseInterleavedWeights or
          (kNumSharedExperts == 0 and
           (kMmaKind == MmaKind::NVFP4 or
            (kMmaKind == MmaKind::MXFP8FP4 and cute::is_same_v<weight_dtype_t, cutlass::float_e4m3_t>))),
      "Gate/up interleaved weight layout requires routed NVFP4 or FP8xFP8 experts");

  // Thread indices
  const bool is_leader_cta = cute::block_rank_in_cluster() == 0;
  const uint32_t sm_idx = blockIdx.x;
  const uint32_t thread_idx = threadIdx.x;
  const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
  const uint32_t lane_idx = ptx::get_lane_idx();

  // Prefetch TMA descriptors at the very beginning
  if (warp_idx == 0) {
    cute::prefetch_tma_descriptor(&tensor_map_l1_acts);
    cute::prefetch_tma_descriptor(&tensor_map_l1_acts_sf);
    cute::prefetch_tma_descriptor(&tensor_map_l1_weights);
    cute::prefetch_tma_descriptor(&tensor_map_l1_weights_sf);
    cute::prefetch_tma_descriptor(&tensor_map_l1_output);
    cute::prefetch_tma_descriptor(&tensor_map_l2_acts);
    cute::prefetch_tma_descriptor(&tensor_map_l2_acts_sf);
    cute::prefetch_tma_descriptor(&tensor_map_l2_weights);
    cute::prefetch_tma_descriptor(&tensor_map_l2_weights_sf);
    cute::prefetch_tma_descriptor(&tensor_map_shared_l1_acts);
    cute::prefetch_tma_descriptor(&tensor_map_shared_l1_acts_sf);
    cute::prefetch_tma_descriptor(&tensor_map_shared_l1_weights);
    cute::prefetch_tma_descriptor(&tensor_map_shared_l1_weights_sf);
    cute::prefetch_tma_descriptor(&tensor_map_shared_l1_output);
    cute::prefetch_tma_descriptor(&tensor_map_shared_l2_acts);
    cute::prefetch_tma_descriptor(&tensor_map_shared_l2_acts_sf);
    cute::prefetch_tma_descriptor(&tensor_map_shared_l2_weights);
    cute::prefetch_tma_descriptor(&tensor_map_shared_l2_weights_sf);
  }

  DG_STATIC_ASSERT(
      kMmaKind == MmaKind::NVFP4 or kMmaKind == MmaKind::MXFP4 or kMmaKind == MmaKind::MXFP8FP4, "Invalid MMA kind");
  constexpr bool kIsNVFP4 = kMmaKind == MmaKind::NVFP4;
  constexpr bool kIsMXFP4 = kMmaKind == MmaKind::MXFP4;
  constexpr bool kIsFP4Acts = kIsNVFP4 or kIsMXFP4;

  // Workspaces and Buffer
  const auto buffer = layout::MegaMoEBuffer(
      sym_buffer.get_base_ptr(),
      kHidden,
      kIntermediateHidden,
      kNumRanks,
      kNumExperts,
      kNumMaxTokensPerRank,
      kNumTopk,
      kNumRingTokens,
      kNumSFRingTokens,
      kMmaKind,
      kNumSharedExperts,
      kUseFp8Combine);
  const auto workspace = buffer.workspace;
  constexpr uint32_t kNumMaxPoolTokens =
      layout::get_num_max_pool_tokens<uint32_t>(kNumRanks, kNumMaxTokensPerRank, kNumTopk, kNumExpertsPerRank);
  constexpr bool kRingCoversFullPool = kNumRingTokens >= kNumMaxPoolTokens;
  const auto get_ring_block_idx = [](const uint32_t& pool_block_idx) {
    if constexpr (kRingCoversFullPool)
      return pool_block_idx;
    else
      return pool_block_idx % kNumRingBlocks;
  };
  const auto get_ring_token_idx = [](const uint32_t& pool_token_idx) {
    if constexpr (kRingCoversFullPool)
      return pool_token_idx;
    else
      return pool_token_idx % kNumRingTokens;
  };
  const auto get_ring_wave_idx = [](const uint32_t& pool_block_idx) {
    if constexpr (kRingCoversFullPool)
      return 0u;
    else
      return pool_block_idx / kNumRingBlocks;
  };

  using L2KBlockDependency = ReLU2L2KBlockDependency<L1_SHAPE_N, BLOCK_N, BLOCK_K>;

  // SF and its buffer configs
  constexpr uint32_t kGranK = get_sf_gran_k(kMmaKind);
  constexpr uint32_t kSFChunkK = kGranK * 4;
  constexpr uint32_t kNumUTCCPAlignedElems = 128;
  constexpr uint32_t kNumSFChunksPerBlock = BLOCK_K / kSFChunkK;
  DG_STATIC_ASSERT(SF_BLOCK_M == math::constexpr_align(BLOCK_M, kNumUTCCPAlignedElems), "Invalid SF_BLOCK_M");
  DG_STATIC_ASSERT(SF_BLOCK_N == BLOCK_N, "No padding is needed for SFB");

  // UTCCP 4x32 transpose index mapping within each 128-element group
  const auto transform_sf_token_idx = [](const uint32_t& token_idx_in_expert) {
    const uint32_t idx = token_idx_in_expert % BLOCK_M;
    return token_idx_in_expert / BLOCK_M * SF_BLOCK_M + (idx & ~127u) + (idx & 31u) * 4 + ((idx >> 5) & 3u);
  };

  constexpr uint32_t kCombineGranK = 128;
  DG_STATIC_ASSERT(kHidden % kCombineGranK == 0, "kHidden must be a multiple of 128 for FP8 combine SF");
  // Data types
  // NOTES: MXFP8FP4 uses FP8 (e4m3) activations with FP4 (e2m1) weights unpacked into
  // 8-bit smem containers; NVFP4/MXFP4 use packed FP4 for both. A and B tiles are therefore
  // always addressed in bytes, and only the MMA instruction descriptor sees the real formats.
  // Dense `float_e2m1_t` resolves to `MXF4Format::E2M1`, `float_e2m1_unpacksmem_t` to
  // `MXF8F6F4Format::E2M1` — mixing them up launches but hits `cudaErrorIllegalInstruction`
  constexpr uint32_t kNumElemBits = kIsFP4Acts ? 4 : 8;
  // One-shot full-pool pull reuses the per-warp kNumBytesPerPull SMEM buffer;
  // wider rows fall back to the chunked dispatch loop.
  constexpr bool kUseFullPoolFP8FP4Path = not kHasShared and kRingCoversFullPool and BLOCK_K == BLOCK_N and
                                          (L2_SHAPE_K / BLOCK_K) <= 32 and
                                          (kHidden * kNumElemBits / 8) == kNumBytesPerPull;
  using a_dtype_t = uint8_t;
  using b_dtype_t = uint8_t;
  using shared_b_dtype_t = uint8_t;
  using mma_a_fmt_t = cute::conditional_t<kIsFP4Acts, cutlass::float_e2m1_t, cutlass::float_e4m3_t>;
  using mma_b_fmt_t = cute::conditional_t<kIsFP4Acts, cutlass::float_e2m1_t, weight_dtype_t>;
  constexpr bool kIsWeightFP8 = cute::is_same_v<weight_dtype_t, cutlass::float_e4m3_t>;
  using mma_shared_b_fmt_t = cute::conditional_t<kIsFP4Acts, cutlass::float_e2m1_t, cutlass::float_e4m3_t>;
  using sf_fmt_t = cute::conditional_t<kIsNVFP4, cutlass::float_ue4m3_t, cutlass::float_ue8m0_t>;

  // MMA configs
  // NOTES: always swap A/B, 2-CTA MMA, and matrices are K-major
  constexpr uint32_t LAYOUT_AD_M = 128;
  constexpr uint32_t UMMA_M = LAYOUT_AD_M * 2;
  constexpr uint32_t UMMA_N = BLOCK_M;  // Swap AB
  constexpr uint32_t BLOCK_K_BYTES = BLOCK_K * kNumElemBits / 8;
  constexpr uint32_t UMMA_BLOCK_K_BYTES = 128;
  constexpr uint32_t UMMA_K_BYTES = 32;
  // SM107's K=64 `kind::mxf8f6f4` UMMA consumes two consecutive per-32 SFs and reads E2M1 operands packed
  // (2 per byte), so the routed FP4 weights are loaded packed (`16U4_ALIGN8B`, 64B swizzle) and a weight
  // stage holds half the bytes. The FP8 shared expert then splits each 128-wide K block into two 64-wide
  // halves of the same 64-byte rows: its SF words still cover 128-wide K, and each half picks its two SFs by ID
  constexpr bool kPackedFP4Weights = kUseSM107K64;
  DG_STATIC_ASSERT(
      not kPackedFP4Weights or (kMmaKind == MmaKind::MXFP8FP4 and not kIsWeightFP8 and kGranK == 32 and
                                BLOCK_K == 128 and not kUseShuffledWeights),
      "The K=64 MMA only applies to FP8 x FP4 with per-32 SFs and 128-wide K blocks");
  constexpr uint32_t UMMA_K = kPackedFP4Weights ? 64 : UMMA_K_BYTES * 8 / kNumElemBits;
  constexpr uint32_t UMMA_A_K_BYTES = UMMA_K * kNumElemBits / 8;
  constexpr uint32_t UMMA_B_K_BYTES = kPackedFP4Weights ? UMMA_K / 2 : UMMA_A_K_BYTES;
  constexpr uint32_t kNumMMAsPerSFChunk = kSFChunkK / UMMA_K;
  constexpr uint32_t kNumRoutedBTxTiles = (kIsFP4Acts or kIsWeightFP8 or kPackedFP4Weights) ? 2 : 1;
  constexpr bool kSplitSharedK = kPackedFP4Weights and kHasShared;
  constexpr uint32_t SHARED_BLOCK_K = kSplitSharedK ? BLOCK_K / 2 : BLOCK_K;
  constexpr uint32_t WEIGHT_BLOCK_K_BYTES = kPackedFP4Weights ? BLOCK_K / 2 : BLOCK_K_BYTES;
  constexpr uint32_t LOAD_BLOCK_M = BLOCK_M / 2;  // Multicast on A
  constexpr uint32_t LOAD_BLOCK_N = BLOCK_N;
  DG_STATIC_ASSERT(BLOCK_M % 16 == 0, "Invalid block M");
  DG_STATIC_ASSERT(BLOCK_N == LAYOUT_AD_M, "Invalid block N");
  DG_STATIC_ASSERT(BLOCK_K_BYTES % UMMA_BLOCK_K_BYTES == 0, "Invalid block K");
  DG_STATIC_ASSERT(
      kNumMMAsPerSFChunk == (kPackedFP4Weights ? 2u
                             : kIsNVFP4        ? 1u
                             : kIsMXFP4        ? 2u
                                               : 4u),
      "Invalid SF chunking");

  // Swizzle configs
  constexpr uint32_t kSwizzleAMode = 128;
  constexpr uint32_t kSwizzleBMode = 128;
  constexpr uint32_t kSwizzleCDMode = 128;
  // Packed FP4 routed weights and split shared K blocks are 64-byte rows
  constexpr uint32_t kSwizzleK64Mode = 64;
  DG_STATIC_ASSERT(BLOCK_N % kSwizzleCDMode == 0, "Invalid block N");

  constexpr uint64_t kActsCacheHint = static_cast<uint64_t>(
      BLOCK_M <= 128 ? cute::TMA::CacheHintSm100::EVICT_LAST : cute::TMA::CacheHintSm100::EVICT_NORMAL);

  // Epilogue configs
  constexpr uint32_t kNumEpilogueStages = 2;
  constexpr uint32_t kNumTMAStoreStages = 2;
  // Prefetch so the TMEM stage is released earlier, keeping the epilogue off the critical path
  constexpr uint32_t kNumEpiPrefetchStages = BLOCK_M == 240 ? 1 : 0;
  constexpr uint32_t ATOM_M = 8;

  // Shared memory
  constexpr uint32_t kSharedMemoryAlignment = 1024;
  extern __shared__ __align__(kSharedMemoryAlignment) uint8_t smem_buffer[];

  // Scheduler configs
  constexpr uint32_t kNumScheduleStages = 2;
  constexpr uint32_t kNumScheduleConsumerThreads = 2 * kNumEpilogueThreads;

  // Shared memory sizes
  // NOTES: FP8 CD output for L1 (2 TMA stages; BLOCK_N for non-gated ReLU2), BF16 output for L2 (no TMA, a single
  // stage)
  constexpr uint32_t L1_OUT_BLOCK_N = kIsGated ? (BLOCK_N / 2) : BLOCK_N;
  constexpr uint32_t L1_OUT_BLOCK_N_BYTES = L1_OUT_BLOCK_N * kNumElemBits / 8;
  constexpr uint32_t AMAX_REDUCTION_WARP_BUFFER_SIZE = STORE_BLOCK_M_L1 / 2;  // float2

  struct SharedStorage {
    alignas(kSharedMemoryAlignment) uint32_t expert_token_count[kNumExperts];
    // NOTES: the SIMT pull goes through registers, so it needs no send buffer
    alignas(kSharedMemoryAlignment) uint8_t
        dispatch_send_buffer[kNumDispatchWarps][kUseSimtPull ? 16 : kNumBytesPerPull];
    union {
      alignas(kSharedMemoryAlignment)
          uint8_t l1[kNumEpilogueWarpgroups][kNumTMAStoreStages][STORE_BLOCK_M_L1 * L1_OUT_BLOCK_N_BYTES];
      alignas(kSharedMemoryAlignment) nv_bfloat16 l2[kNumEpilogueWarpgroups][STORE_BLOCK_M_L2 * BLOCK_N];
    } smem_d;
    alignas(kSharedMemoryAlignment) a_dtype_t smem_a[kNumStages][LOAD_BLOCK_M * BLOCK_K_BYTES];
    alignas(kSharedMemoryAlignment) b_dtype_t smem_b[kNumStages][LOAD_BLOCK_N * WEIGHT_BLOCK_K_BYTES];
    uint32_t smem_sfa[kNumStages][SF_BLOCK_M * (BLOCK_K / kSFChunkK)];
    uint32_t smem_sfb[kNumStages][SF_BLOCK_N * (BLOCK_K / kSFChunkK)];
    float2 amax_reduction[kNumEpilogueWarps][AMAX_REDUCTION_WARP_BUFFER_SIZE];
    task_info_t task_infos[kNumScheduleStages];
    Barrier dispatch_barriers[kNumDispatchWarps];
    Barrier full_barriers[kNumStages];
    Barrier empty_barriers[kNumStages];
    Barrier tmem_full_barriers[kNumEpilogueStages];
    Barrier tmem_empty_barriers[kNumEpilogueStages];
    Barrier combine_barriers[kNumEpilogueWarps * 2];
    Barrier task_info_full_barriers[kNumScheduleStages];
    Barrier task_info_empty_barriers[kNumScheduleStages];
    uint32_t tmem_ptr_in_smem;
    float nvfp4_sf_inv_lut[kIsNVFP4 ? math::kNumNVFP4SFInvLutEntries : 1];
  };
  constexpr uint32_t kNumReusableSmemBytes = offsetof(SharedStorage, dispatch_barriers);
  SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buffer);

  // Send buffers
  constexpr auto pull_layout = layout::Data(kNumBytesPerPull);
  const auto smem_send_buffers =
      layout::Buffer(pull_layout, kNumDispatchWarps, 1, static_cast<void*>(shared_storage.dispatch_send_buffer));

  // Tensor memory size
  constexpr uint32_t kNumAccumTmemCols = UMMA_N * kNumEpilogueStages;
  constexpr uint32_t kNumSFATmemCols = SF_BLOCK_M / 32;
  constexpr uint32_t kNumSFBTmemCols = SF_BLOCK_N / 32;
  constexpr uint32_t kNumTmemCols =
      utils::get_num_aligned_tmem_cols<kNumAccumTmemCols + kNumSFATmemCols + kNumSFBTmemCols>();
  constexpr uint32_t kTmemStartColOfSFA = kNumAccumTmemCols;
  constexpr uint32_t kTmemStartColOfSFB = kNumAccumTmemCols + kNumSFATmemCols;
  DG_STATIC_ASSERT(32 <= kNumTmemCols and kNumTmemCols <= 512, "Invalid tensor memory columns");

  // A cluster sync is essential for 2CTA tensor memory allocation
  comm::cluster_sync_with_relaxed_arrive();

  // Initialization
  if (warp_idx == 0) {
    // Clean shared memory
    if (cute::elect_one_sync()) {
      ptx::st_shared_bulk(
          shared_storage.expert_token_count,
          math::constexpr_align<uint32_t>(kNumExperts * sizeof(uint32_t), kSharedMemoryAlignment));
    }
  } else if (warp_idx == 1) {
// Init m-barriers for dispatch
#pragma unroll
    for (uint32_t i = lane_idx; i < kNumDispatchWarps; i += 32)
      shared_storage.dispatch_barriers[i].init(1);
    cutlass::arch::fence_barrier_init();
  } else if (warp_idx == 2) {
    // Init GEMM barriers
    if (cute::elect_one_sync()) {
#pragma unroll
      for (uint32_t i = 0; i < kNumStages; ++i) {
        // Arrive at 2 CTAs, A + B
        shared_storage.full_barriers[i].init(2 * 2);
        shared_storage.empty_barriers[i].init(1);
      }
#pragma unroll
      for (uint32_t i = 0; i < kNumEpilogueStages; ++i) {
        // Arrive at all CTAs
        shared_storage.tmem_full_barriers[i].init(1);
        // Arrive only at the leader CTA
        shared_storage.tmem_empty_barriers[i].init(2 * kNumEpilogueThreads);
      }
#pragma unroll
      for (uint32_t i = 0; i < kNumEpilogueWarps * 2; ++i)
        shared_storage.combine_barriers[i].init(1);
#pragma unroll
      for (uint32_t i = 0; i < kNumScheduleStages; ++i) {
        shared_storage.task_info_full_barriers[i].init(1);
        shared_storage.task_info_empty_barriers[i].init(kNumScheduleConsumerThreads);
      }
    }
    cutlass::arch::fence_barrier_init();
  } else if (warp_idx == 3) {
    // Allocate tensor memory
    Allocator().allocate(kNumTmemCols, &shared_storage.tmem_ptr_in_smem);
  } else if (warp_idx == 4) {
    if constexpr (kIsNVFP4) math::init_nvfp4_sf_inv_lut(shared_storage.nvfp4_sf_inv_lut, lane_idx);
  }
  cute::cluster_sync();

  // Wait for primary kernel completion
  cudaGridDependencySynchronize();
  const uint32_t tmem_base = ptx::ld_shared(&shared_storage.tmem_ptr_in_smem);

  // Task scheduler
  auto scheduler = sched::MegaMoEScheduler<
      BLOCK_M,
      BLOCK_N,
      BLOCK_K,
      L1_SHAPE_N,
      L1_SHAPE_K,
      L2_SHAPE_N,
      L2_SHAPE_K,
      kNumExpertsPerRank,
      kNumSMs,
      kNumRanks,
      kNumRingBlocks,
      kNumLocalityDomains,
      kNumSharedExperts>(
      workspace,
      shared_storage.task_info_full_barriers,
      shared_storage.task_info_empty_barriers,
      shared_storage.task_infos);

  // MMA pipeline and TMA phases
  uint32_t stage_idx = 0, phase = 0;
  auto advance_pipeline = [&](uint32_t& k_block_idx) {
    ++k_block_idx;

    // Flip phases only if reach the next first stage
    stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
    phase ^= stage_idx == 0;
  };

  // Intra-SM Barrier indices
  constexpr uint32_t kDispatchBarrierIdx = 0;
  constexpr uint32_t kDispatchWithEpilogueBarrierIdx = 1;
  constexpr uint32_t kEpilogueFullBarrierIdx = 2;
  constexpr uint32_t kEpilogueWGBarrierStartIdx = 3;

  // NVLink barrier tags
  constexpr uint32_t kBeforeDispatchPullBarrierTag = 1;
  constexpr uint32_t kAfterWorkspaceCleanBarrierTag = 2;

  // Adjust registers
  // NOTES: the SIMT pull keeps a whole token slice per lane in registers, so its dispatch warps keep 96
  // (fewer would spill the slice and serialize the remote loads)
  constexpr bool kUseMoreEpilogueRegisters = kNumExpertsPerRank <= 64;
  constexpr uint32_t kNumDispatchRegisters = (kUseMoreEpilogueRegisters and not kUseSimtPull) ? 48 : 96;
  constexpr uint32_t kNumNonEpilogueRegisters = kUseMoreEpilogueRegisters ? 40 : 72;
  constexpr uint32_t kNumEpilogueRegisters = kUseMoreEpilogueRegisters ? (kUseSimtPull ? 184 : 208) : 168;
  DG_STATIC_ASSERT(
      kNumDispatchRegisters * kNumDispatchThreads + kNumNonEpilogueRegisters * kNumNonEpilogueThreads +
              kNumEpilogueRegisters * kNumEpilogueThreads <=
          64512,
      "Too many registers");

  // Grid sync index assignments (dispatch and epilogue use separate counters to avoid conflicts)
  constexpr uint32_t kDispatchGridSyncIndex = 0;
  constexpr uint32_t kEpilogueGridSyncIndex = 1;

  // Weight-first folds the producing rank's `post_expert_norm_weight` into the sum of
  // squares, so that weight must be identical on every rank.
  // ponytail: BF16 combine only; the FP8 combine would have to fold in its per-tile SF
  constexpr bool kFusedPostNormPartials = kWithPostExpertNorm and not kUseFp8Combine;

  // Different warp roles
  if (warp_idx < kNumDispatchWarps) {
    // Adjust registers
    cutlass::arch::warpgroup_reg_dealloc<kNumDispatchRegisters>();

    // Dispatch warps
    DG_STATIC_ASSERT(kNumTopk <= 32, "Invalid number of topk");
    constexpr uint32_t kNumActivateLanes = kNumTokensPerWarp * kNumTopk;
    const auto read_topk_idx = [&](const auto& process) {
// TODO: figure out better unrolling
// Now, `unroll` is better than `unroll 8`
#pragma unroll
      for (uint32_t i = (sm_idx * kNumDispatchWarps + warp_idx) * kNumTokensPerWarp; i < num_tokens;
           i += kNumSMs * kNumDispatchWarps * kNumTokensPerWarp) {
        // Allocate slots for each token-topk
        int expert_idx = -1;
        if (i + (lane_idx / kNumTopk) < num_tokens and lane_idx < kNumActivateLanes) {
          expert_idx = static_cast<int>(buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[i * kNumTopk + lane_idx]);
          if (expert_idx >= 0) process(i * kNumTopk + lane_idx, expert_idx);
        }
        __syncwarp();
      }
    };

    // Ordered before any adder: locally by the grid sync below, across ranks by the
    // `kBeforeDispatchPullBarrierTag` barrier every rank enters after it.
    if constexpr (kFusedPostNormPartials) {
      const auto sum_sq_ptr = workspace.get_post_norm_sum_sq_ptr();
      for (uint32_t i = sm_idx * kNumDispatchThreads + thread_idx; i < num_tokens * kNumTopk;
           i += kNumSMs * kNumDispatchThreads)
        sum_sq_ptr[i] = 0.0f;
    }

    uint32_t nvl_barrier_counter = 0;
    if (thread_idx == 0) nvl_barrier_counter = *workspace.get_nvl_barrier_counter_ptr();

    // Count experts' tokens
    read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
      atomicAdd_block(shared_storage.expert_token_count + expert_idx, 1);
    });
    ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

    // Get SM offset. An SM without tokens for an expert leaves its counter alone
    constexpr uint32_t kNumExpertsPerDispatchThread = math::constexpr_ceil_div(kNumExperts, kNumDispatchThreads);
    uint32_t expert_send_status[kNumExpertsPerDispatchThread] = {};
    const auto for_each_thread_expert = [&](const auto& process) {
#pragma unroll
      for (uint32_t j = 0; j < kNumExpertsPerDispatchThread; ++j) {
        if (const uint32_t i = j * kNumDispatchThreads + thread_idx; i < kNumExperts) process(j, i);
      }
    };
    for_each_thread_expert([&](const uint32_t& j, const uint32_t& i) {
      if (const uint64_t num_tokens_to_expert = shared_storage.expert_token_count[i]; num_tokens_to_expert != 0)
        expert_send_status[j] =
            static_cast<uint32_t>(ptx::atomic_add(workspace.get_expert_send_count_ptr(i), num_tokens_to_expert));
    });
    for_each_thread_expert(
        [&](const uint32_t& j, const uint32_t& i) { shared_storage.expert_token_count[i] = expert_send_status[j]; });
    ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

    // Write source indices (~2 us with 512 tokens)
    read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
      const auto dst_rank_idx = expert_idx / kNumExpertsPerRank;
      const auto dst_slot_idx = atomicAdd_block(shared_storage.expert_token_count + expert_idx, 1);
      const auto dst_ptr =
          workspace.get_src_token_topk_idx_ptr(expert_idx % kNumExpertsPerRank, sym_buffer.rank_idx, dst_slot_idx);
      *sym_buffer.map(dst_ptr, dst_rank_idx) = token_topk_idx;
    });

    // Grid sync
    comm::grid_sync<kNumSMs, kDispatchGridSyncIndex>(
        workspace, sm_idx, thread_idx, [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); });

    // Write expert count
    if (sm_idx == 0) {
      // Push this launch's grid index to every peer for tagging combine readiness; +1 differs from a zeroed workspace
      DG_STATIC_ASSERT(kNumRanks <= kNumDispatchThreads, "Insufficient threads for the grid index push");
      if (thread_idx < kNumRanks) {
        // Graph replays reuse grid IDs. Clear local readiness before the
        // dispatch NVLink barrier permits this launch's peer notifications.
        *workspace.get_combine_ready_grid_idx_ptr(thread_idx) = 0;
        if constexpr (kBroadcastY) *workspace.get_output_ready_grid_idx_ptr(thread_idx) = 0;
        *sym_buffer.map(workspace.get_peer_grid_idx_ptr(sym_buffer.rank_idx), thread_idx) = ptx::get_grid_idx() + 1;
      }
      __syncwarp();

      for_each_thread_expert([&](const uint32_t& j, const uint32_t& i) {
        expert_send_status[j] = static_cast<uint32_t>(*workspace.get_expert_send_count_ptr(i));
      });
      for_each_thread_expert([&](const uint32_t& j, const uint32_t& i) {
        const auto dst_rank_idx = i / kNumExpertsPerRank;
        const auto dst_local_expert_idx = i % kNumExpertsPerRank;
        // The receiver waits for `kNumSMs` per rank in the upper half. It is a constant here: the grid sync
        // above, not this value, is what orders every SM's count before the read of the send count
        const uint64_t expert_status = (static_cast<uint64_t>(kNumSMs) << 32) | expert_send_status[j];
        *sym_buffer.map(workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, dst_local_expert_idx), dst_rank_idx) =
            expert_send_status[j];
        if constexpr (kUseSimtPull) {
          // NOTES: no return value, so the pushes of all experts are in flight together; the release of the
          // NVLink barrier below orders them before the peers pull
          ptx::red_add_sys(
              sym_buffer.map(workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx), dst_rank_idx),
              expert_status);
        } else {
          ptx::atomic_add_sys(
              sym_buffer.map(workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx), dst_rank_idx),
              expert_status);
        }
      });
    }
    ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

    // Barrier before pulling
    comm::
        nvlink_barrier<kNumRanks, kNumSMs, kNumDispatchThreads, kDispatchGridSyncIndex, kBeforeDispatchPullBarrierTag>(
            workspace,
            sym_buffer,
            sm_idx,
            thread_idx,
            [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
            /* After the grid sync above, there is no more writes by other SMs (except 0) */ false,
            /* After the NVLink barrier, every SM has seen it */ true,
            &nvl_barrier_counter);

    // Ensure the epilogue barrier cannot run with the pull barrier
    ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

    // Pull token data and SF from remote ranks into local L1 buffer
    uint32_t pull_mbarrier_phase = 0;
    const auto pull_buffer = smem_send_buffers.get_rank_buffer(warp_idx).get_data_buffer(0);
    const auto pull_mbarrier = &shared_storage.dispatch_barriers[warp_idx];

    // Per-rank counts for current expert (re-loaded when expert changes)
    constexpr uint32_t kNumRanksPerLane = math::constexpr_ceil_div(kNumRanks, 32u);
    int current_expert_idx = -1;
    uint32_t stored_rank_count[kNumRanksPerLane] = {};
    uint32_t expert_start_idx = 0, expert_end_idx = 0;
    uint32_t expert_pool_block_offset = 0;

    // Wait token data arrival
    scheduler.fetch_expert_recv_count();

    constexpr uint32_t kNumGlobalWarps = kNumSMs * kNumDispatchWarps;
    for (uint32_t token_idx = sm_idx * kNumDispatchWarps + warp_idx;; token_idx += kNumGlobalWarps) {
      // Advance expert until within the range
      int old_expert_idx = current_expert_idx;
      while (token_idx >= expert_end_idx) {
        if (++current_expert_idx >= kNumExpertsPerRank) break;

        // Update pool block offset for the new expert
        expert_pool_block_offset += math::ceil_div(expert_end_idx - expert_start_idx, BLOCK_M);

        // Move start and end to the next expert
        expert_start_idx = expert_end_idx;
        expert_end_idx += scheduler.get_num_tokens(current_expert_idx);
      }

      // Finish all tokens
      if (current_expert_idx >= kNumExpertsPerRank) break;

      // Load per-rank counts when expert changes
      if (old_expert_idx != current_expert_idx) {
        old_expert_idx = current_expert_idx;
#pragma unroll
        for (uint32_t i = 0; i < kNumRanksPerLane; ++i) {
          const uint32_t j = i * 32 + lane_idx;
          // TODO: this is not coalesced
          stored_rank_count[i] =
              j < kNumRanks ? static_cast<uint32_t>(*workspace.get_expert_recv_count_ptr(j, current_expert_idx)) : 0;
        }
      }

      // Round-robin rank selection via iterative min-peeling
      uint32_t current_rank_in_expert_idx;
      uint32_t remaining[kNumRanksPerLane];
#pragma unroll
      for (uint32_t i = 0; i < kNumRanksPerLane; ++i)
        remaining[i] = stored_rank_count[i];
      uint32_t offset = 0;
      uint32_t token_idx_in_expert = token_idx - expert_start_idx;
      uint32_t slot_idx = token_idx_in_expert;
      uint32_t token_idx_in_rank;
      while (true) {
        // Compute active count and min across all ranks
        // NOTES: reduce within each lane first, then warp-reduce once
        uint32_t num_actives_in_lane = 0;
        uint32_t min_in_lane = 0xffffffff;
#pragma unroll
        for (uint32_t i = 0; i < kNumRanksPerLane; ++i) {
          num_actives_in_lane += remaining[i] > 0;
          if (remaining[i] > 0) min_in_lane = cute::min(min_in_lane, remaining[i]);
        }
        const uint32_t num_active_ranks = __reduce_add_sync(0xffffffff, num_actives_in_lane);
        const uint32_t length = __reduce_min_sync(0xffffffff, min_in_lane);

        // Hit in the current round
        const uint32_t num_round_tokens = length * num_active_ranks;
        if (slot_idx < num_round_tokens) {
          const uint32_t slot_idx_in_round = slot_idx % num_active_ranks;
          uint32_t num_seen_ranks = 0;
          current_rank_in_expert_idx = 0;
#pragma unroll
          for (uint32_t i = 0; i < kNumRanksPerLane; ++i) {
            const uint32_t mask = __ballot_sync(0xffffffff, remaining[i] > 0);
            const uint32_t num_active_lanes = __popc(mask);
            if (slot_idx_in_round >= num_seen_ranks and slot_idx_in_round < num_seen_ranks + num_active_lanes)
              current_rank_in_expert_idx = i * 32 + __fns(mask, 0, slot_idx_in_round - num_seen_ranks + 1);
            num_seen_ranks += num_active_lanes;
          }
          token_idx_in_rank = offset + (slot_idx / num_active_ranks);
          break;
        }

        // Move into the next round
        slot_idx -= num_round_tokens;
        offset += length;
#pragma unroll
        for (uint32_t i = 0; i < kNumRanksPerLane; ++i)
          remaining[i] -= cute::min(remaining[i], length);
      }

      // Read source token-topk index (written by remote dispatch via NVLink)
      const uint32_t src_token_topk_idx =
          *workspace.get_src_token_topk_idx_ptr(current_expert_idx, current_rank_in_expert_idx, token_idx_in_rank);
      const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
      const uint32_t src_topk_idx = src_token_topk_idx % kNumTopk;

      // Hidden bytes are divided into chunks
      constexpr uint32_t kNumHiddenTokenBytes = kHidden * kNumElemBits / 8;
      constexpr uint32_t kNumChunks = kNumHiddenTokenBytes / kNumBytesPerPull;
      DG_STATIC_ASSERT(
          kNumChunks * kNumBytesPerPull == kNumHiddenTokenBytes, "kNumBytesPerPull must divide the token bytes");
      const uint32_t pool_token_idx = expert_pool_block_offset * BLOCK_M + token_idx_in_expert;
      const uint32_t pool_block_idx = pool_token_idx / BLOCK_M;

      // Wait for ring buffer slot to be available (previous consumer must have finished all N blocks)
      constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
      if constexpr (not kRingCoversFullPool) {
        const auto l1_empty_count_target = get_ring_wave_idx(pool_block_idx) * kNumL1BlockNs;
        if (l1_empty_count_target > 0) {
          const auto empty_ptr = workspace.get_l1_empty_count_ptr(get_ring_block_idx(pool_block_idx));
          while (ptx::ld_acq(empty_ptr) < l1_empty_count_target)
            ;

          // The SIMT pull overwrites with generic stores a slot the previous wave read by TMA (async proxy)
          if constexpr (kUseSimtPull) asm volatile("fence.proxy.async.global;" ::: "memory");
        }
      }

      const auto src_base_ptr = sym_buffer.map(
          buffer.input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(), current_rank_in_expert_idx);
      const auto dst_base_ptr =
          buffer.l1_token_buffer.get_data_buffer(get_ring_token_idx(pool_token_idx)).get_base_ptr();
      if constexpr (kUseSimtPull) {
        // SIMT pull: each lane loads its 16-byte slices of the token into registers, then stores them, with no
        // SMEM bounce buffer and no TMA round trip. All remote loads of the token (data, SF and top-k weight) are
        // issued before any local store, so they share one remote round trip
        DG_STATIC_ASSERT(kNumHiddenTokenBytes % (16 * 32) == 0, "Invalid hidden for the SIMT pull");
        constexpr uint32_t kNumPullUint4PerLane = kNumHiddenTokenBytes / (16 * 32);
        constexpr uint32_t kNumSFUint32 = kHidden / kSFChunkK;
        constexpr uint32_t kNumSFUint32PerLane = math::constexpr_ceil_div(kNumSFUint32, 32u);
        DG_STATIC_ASSERT(kNumSFUint32 > 0 and kHidden % kSFChunkK == 0, "Invalid SF");
        const auto remote_sf_ptr = sym_buffer.map(
            buffer.input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<uint32_t>(), current_rank_in_expert_idx);
        uint4 pulled[kNumPullUint4PerLane];
#pragma unroll
        for (uint32_t j = 0; j < kNumPullUint4PerLane; ++j)
          pulled[j] = __ldcs(reinterpret_cast<const uint4*>(src_base_ptr) + j * 32 + lane_idx);
        uint32_t pulled_sf[kNumSFUint32PerLane];
#pragma unroll
        for (uint32_t i = 0; i < kNumSFUint32PerLane; ++i) {
          const uint32_t j = i * 32 + lane_idx;
          pulled_sf[i] = j < kNumSFUint32 ? remote_sf_ptr[j] : 0;
        }
        const auto weight = *sym_buffer.map(
            buffer.input_topk_weights_buffer.get_base_ptr<float>() + src_token_topk_idx, current_rank_in_expert_idx);

        // Store SF and the token locally
        const auto local_sf_ptr = buffer.l1_sf_buffer.get_base_ptr<uint32_t>();
        const uint32_t ring_block_idx = get_ring_block_idx(pool_block_idx);
        const uint32_t token_idx_in_block = token_idx_in_expert % BLOCK_M;
        const auto sf_ring_token_idx = ring_block_idx * SF_BLOCK_M + transform_sf_token_idx(token_idx_in_block);
#pragma unroll
        for (uint32_t i = 0; i < kNumSFUint32PerLane; ++i) {
          const uint32_t j = i * 32 + lane_idx;
          if (j < kNumSFUint32) local_sf_ptr[j * kNumSFRingTokens + sf_ring_token_idx] = pulled_sf[i];
        }
#pragma unroll
        for (uint32_t j = 0; j < kNumPullUint4PerLane; ++j)
          reinterpret_cast<uint4*>(dst_base_ptr)[j * 32 + lane_idx] = pulled[j];

        // The token and SF are read by TMA (async proxy) in other CTAs: each lane orders its own stores before
        // the async proxy, and the warp barrier orders every lane's stores before the elected lane's release
        asm volatile("fence.proxy.async.global;" ::: "memory");
        __syncwarp();

        // Store weights and metadata, then publish the token
        if (cute::elect_one_sync()) {
          *buffer.l1_topk_weights_buffer.get_data_buffer(get_ring_token_idx(pool_token_idx))
               .template get_base_ptr<float>() = weight;
          if constexpr (kUseXScales) {
            const auto x_scale = *sym_buffer.map(
                buffer.input_x_scales_buffer.get_base_ptr<float>() + src_token_idx, current_rank_in_expert_idx);
            *buffer.l1_x_scales_buffer.get_data_buffer(get_ring_token_idx(pool_token_idx))
                 .template get_base_ptr<float>() = x_scale;
          }

          // Write source metadata for combine write-back (logical pool token)
          *workspace.get_token_src_metadata_ptr(pool_token_idx) = {
              current_rank_in_expert_idx, src_token_idx, src_topk_idx};
          const bool is_last_token = (token_idx == expert_end_idx - 1);
          ptx::red_add_rel(
              workspace.get_l1_full_count_ptr(get_ring_block_idx(pool_block_idx)),
              is_last_token ? BLOCK_M - (token_idx_in_expert % BLOCK_M) : 1u);
        }
        __syncwarp();
        continue;
      }
      const auto issue_and_wait_pull_store = [&](const uint32_t& i) {
        ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase);
        ptx::tma_store_1d(
            math::advance_ptr(dst_base_ptr, i * kNumBytesPerPull), pull_buffer.get_base_ptr(), kNumBytesPerPull);
        cute::tma_store_arrive();
        ptx::tma_store_wait<0>();
      };
      if constexpr (kUseFullPoolFP8FP4Path) {
        DG_STATIC_ASSERT(
            kNumHiddenTokenBytes <= kNumBytesPerPull, "Full-pool dispatch pull exceeds per-warp shared memory buffer");
        if (cute::elect_one_sync()) {
          ptx::tma_load_1d(pull_buffer.get_base_ptr(), src_base_ptr, pull_mbarrier, kNumHiddenTokenBytes);
        }
      } else {
        if (cute::elect_one_sync()) {
#pragma unroll
          for (uint32_t i = 0; i < kNumChunks; ++i) {
            ptx::tma_load_1d(
                pull_buffer.get_base_ptr(),
                math::advance_ptr(src_base_ptr, i * kNumBytesPerPull),
                pull_mbarrier,
                kNumBytesPerPull);
            ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kNumBytesPerPull);
            i != (kNumChunks - 1) ? issue_and_wait_pull_store(i) : void();
          }
        }
      }
      __syncwarp();

      // Load the weight first, so that its remote latency overlaps with the SF copy below
      const auto weight = *sym_buffer.map(
          buffer.input_topk_weights_buffer.get_base_ptr<float>() + src_token_topk_idx, current_rank_in_expert_idx);

      // Load and store SF (overlaps with last chunk's TMA load from remote)
      constexpr uint32_t kNumSFUint32 = kHidden / kSFChunkK;
      DG_STATIC_ASSERT(kNumSFUint32 > 0 and kHidden % kSFChunkK == 0, "Invalid SF");
      const auto remote_sf_ptr = sym_buffer.map(
          buffer.input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<uint32_t>(), current_rank_in_expert_idx);
      const auto local_sf_ptr = buffer.l1_sf_buffer.get_base_ptr<uint32_t>();
      const uint32_t ring_block_idx = get_ring_block_idx(pool_block_idx);
      const uint32_t token_idx_in_block = token_idx_in_expert % BLOCK_M;
      const auto sf_ring_token_idx = ring_block_idx * SF_BLOCK_M + transform_sf_token_idx(token_idx_in_block);
#pragma unroll
      for (uint32_t i = 0; i < math::constexpr_ceil_div(kNumSFUint32, 32u); ++i) {
        const uint32_t j = i * 32 + lane_idx;
        if (j < kNumSFUint32) local_sf_ptr[j * kNumSFRingTokens + sf_ring_token_idx] = remote_sf_ptr[j];
      }
      __syncwarp();

      // Store weights and metadata
      if (cute::elect_one_sync()) {
        *buffer.l1_topk_weights_buffer.get_data_buffer(get_ring_token_idx(pool_token_idx))
             .template get_base_ptr<float>() = weight;

        if constexpr (kUseXScales) {
          const auto x_scale = *sym_buffer.map(
              buffer.input_x_scales_buffer.get_base_ptr<float>() + src_token_idx, current_rank_in_expert_idx);
          *buffer.l1_x_scales_buffer.get_data_buffer(get_ring_token_idx(pool_token_idx))
               .template get_base_ptr<float>() = x_scale;
        }

        if constexpr (kUseFullPoolFP8FP4Path) {
          // Wait for the one-shot TMA token load to complete
          ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kNumHiddenTokenBytes);
          ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase);

          // Store token to local L1 buffer via TMA
          ptx::tma_store_1d(dst_base_ptr, pull_buffer.get_base_ptr(), kNumHiddenTokenBytes);

          // Write source metadata for combine write-back (logical pool token)
          *workspace.get_token_src_metadata_ptr(pool_token_idx) = {
              current_rank_in_expert_idx, src_token_idx, src_topk_idx};

          cute::tma_store_arrive();
          ptx::tma_store_wait<0>();
          ptx::red_add_rel(
              workspace.get_l1_full_count_ptr(get_ring_block_idx(pool_block_idx)),
              (token_idx == expert_end_idx - 1) ? BLOCK_M - (token_idx_in_expert % BLOCK_M) : 1u);
        } else {
          // Write source metadata for combine write-back (logical pool token)
          *workspace.get_token_src_metadata_ptr(pool_token_idx) = {
              current_rank_in_expert_idx, src_token_idx, src_topk_idx};

          // Complete last chunk's store
          issue_and_wait_pull_store(kNumChunks - 1);
          const bool is_last_token = (token_idx == expert_end_idx - 1);
          uint32_t ready_ring_block_idx = get_ring_block_idx(pool_block_idx);
          if constexpr (kIsNVFP4 and not kRingCoversFullPool and kIntermediateHidden > 4096 and not kUseXScales) {
            // Keep the ready-counter address local to this release. Reusing the
            // empty-counter base across remote pulls spills dispatch registers.
            asm volatile("mov.b32 %0, %1;" : "=r"(ready_ring_block_idx) : "r"(ready_ring_block_idx));
          }
          ptx::red_add_rel(
              workspace.get_l1_full_count_ptr(ready_ring_block_idx),
              is_last_token ? BLOCK_M - (token_idx_in_expert % BLOCK_M) : 1u);
        }
      }
      __syncwarp();
    }

    // Clean workspace for the next usage, and also do cumulative stats
    // NOTES: it is overlapped with combine reduction epilogue
    ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

    DG_STATIC_ASSERT(kNumSMs > 1, "Invalid SM count");
    if (sm_idx == 0) {
// SM 0: clear expert send count and schedule task counters
#pragma unroll
      for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads)
        *workspace.get_expert_send_count_ptr(i) = 0;
      if (warp_idx == 0 and cute::elect_one_sync()) {
#pragma unroll
        for (uint32_t i = 0; i < kNumDeviceLocalityDomains; ++i) {
          workspace.get_l1_task_count_ptr()[i] = workspace.get_l2_task_count_ptr()[i] = 0;
          workspace.get_shared_l1_task_count_ptr()[i] = workspace.get_shared_l2_task_count_ptr()[i] = 0;
        }
      }
      __syncwarp();
      for (uint32_t i = thread_idx; i < workspace.num_shared_l2_pool_blocks; i += kNumDispatchThreads)
        *workspace.get_shared_l2_full_count_ptr(i) = 0;
      __syncwarp();
    } else {
      // Other SMs: clean blocks
      for (uint32_t i = sm_idx - 1; i < kNumExpertsPerRank; i += kNumSMs - 1) {
        // Read expert token count before clearing
        const auto num_recv_tokens = static_cast<uint32_t>(*workspace.get_expert_recv_count_sum_ptr(i));
        const auto num_recv_m_blocks = math::ceil_div(num_recv_tokens, BLOCK_M);

        // Compute expert pool block offset
        expert_pool_block_offset = scheduler.get_pool_block_offset(i);

        // Wait read count ready
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

        // Clean expert token count, and add cumulative results
        DG_STATIC_ASSERT(kNumDispatchWarps >= 2, "Not enough dispatch warps");
        if (warp_idx == 0) {
          *workspace.get_expert_recv_count_sum_ptr(i) = 0;
        } else if (warp_idx == 1) {
          if (cute::elect_one_sync() and cumulative_local_expert_recv_stats != nullptr)
            ptx::red_add(cumulative_local_expert_recv_stats + i, static_cast<int>(num_recv_tokens));
          __syncwarp();
        }

        // Clean per-rank token count
        for (uint32_t j = thread_idx; j < kNumRanks; j += kNumDispatchThreads)
          *workspace.get_expert_recv_count_ptr(j, i) = 0;
        __syncwarp();

        // Clean L1 and L2 full stuffs and ring buffer counts
        for (uint32_t j = thread_idx; j < num_recv_m_blocks; j += kNumDispatchThreads) {
          *workspace.get_l1_full_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
          *workspace.get_l1_empty_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
          *workspace.get_l2_full_mask_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
          *workspace.get_l2_empty_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
        }
        __syncwarp();
      }
    }

    // Wait for all ranks to finish cleaning
    comm::
        nvlink_barrier<kNumRanks, kNumSMs, kNumDispatchThreads, kDispatchGridSyncIndex, kAfterWorkspaceCleanBarrierTag>(
            workspace,
            sym_buffer,
            sm_idx,
            thread_idx,
            [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
            /* Before the NVLink barrier, there is a grid sync; the pull barrier's waiters rely on it */ true,
            /* At the end of kernel does not need to sync */ false);
  } else if (warp_idx == kNumDispatchWarps) {
    // Adjust registers
    cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

    // GEMM TMA load warp for tokens with SFA
    task_info_t task_info;
    while (scheduler.get_next_task(task_info)) {
      const auto tensor_map_a_ptr =
          task_info.block_phase == sched::BlockPhase::Linear1   ? &tensor_map_l1_acts
          : task_info.block_phase == sched::BlockPhase::Linear2 ? &tensor_map_l2_acts
          : task_info.block_phase == sched::BlockPhase::SharedLinear1
              ? &tensor_map_shared_l1_acts
              :
              /*task_info.block_phase == sched::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_acts;
      const auto tensor_map_sfa_ptr =
          task_info.block_phase == sched::BlockPhase::Linear1   ? &tensor_map_l1_acts_sf
          : task_info.block_phase == sched::BlockPhase::Linear2 ? &tensor_map_l2_acts_sf
          : task_info.block_phase == sched::BlockPhase::SharedLinear1
              ? &tensor_map_shared_l1_acts_sf
              :
              /*task_info.block_phase == sched::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_acts_sf;
      const bool is_split_k = kSplitSharedK and task_info.is_shared();
      const auto num_k_blocks = math::ceil_div(task_info.shape_k, is_split_k ? SHARED_BLOCK_K : BLOCK_K);

      // Compute pool block offset for this expert
      const uint32_t pool_block_idx = task_info.pool_block_idx;
      const uint32_t ring_block_idx = get_ring_block_idx(pool_block_idx);
      const uint32_t block_idx = task_info.is_shared() ? pool_block_idx : ring_block_idx;

      // Wait the entire token arrival
      if (task_info.block_phase == sched::BlockPhase::Linear1) {
        const auto ptr = workspace.get_l1_full_count_ptr(block_idx);
        const auto num_expected_tokens = BLOCK_M * (pool_block_idx / kNumRingBlocks + 1);
        while (ptx::ld_acq(ptr) != num_expected_tokens)
          ;
      } else if (task_info.block_phase == sched::BlockPhase::SharedLinear2) {
        const auto ptr = workspace.get_shared_l2_full_count_ptr(block_idx);
        const auto num_expected_blocks = (SHARED_L2_SHAPE_K / BLOCK_N) * 2;
        while (ptx::ld_acq(ptr) != num_expected_blocks)
          ;
      }

      L2KBlockDependency l2_k_block_dependency(
          workspace.get_l2_full_mask_ptr(ring_block_idx), pool_block_idx / kNumRingBlocks);
      for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
        if (task_info.block_phase == sched::BlockPhase::Linear2) l2_k_block_dependency.wait(k_block_idx);

        // Wait consumer release
        shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);

        // Compute token offsets from block index
        // NOTES: split shared K blocks only exist with FP8 activations, so their K bytes equal elements
        uint32_t m_idx = block_idx * BLOCK_M;
        uint32_t k_idx = k_block_idx * (is_split_k ? SHARED_BLOCK_K : BLOCK_K_BYTES);
        const uint32_t sfa_m_idx = block_idx * SF_BLOCK_M;
        uint32_t sfa_k_idx = is_split_k ? k_idx / kSFChunkK : k_block_idx * (BLOCK_K / kSFChunkK);

        // Add 2 CTA offsets for non-leader CTA
        if (not is_leader_cta) m_idx += task_info.get_umma_aligned_valid_m() / 2;

        // TMA copy tokens and SFA, then arrive at full barrier
        if (cute::elect_one_sync()) {
          if (is_split_k) {
            tma::copy<SHARED_BLOCK_K, LOAD_BLOCK_M, kSwizzleK64Mode, a_dtype_t, false, kActsCacheHint>(
                tensor_map_a_ptr,
                &shared_storage.full_barriers[stage_idx],
                shared_storage.smem_a[stage_idx],
                k_idx,
                m_idx,
                2);
          } else {
            tma::copy<BLOCK_K_BYTES, LOAD_BLOCK_M, kSwizzleAMode, a_dtype_t, false, kActsCacheHint>(
                tensor_map_a_ptr,
                &shared_storage.full_barriers[stage_idx],
                shared_storage.smem_a[stage_idx],
                k_idx,
                m_idx,
                2);
          }
          tma::copy<SF_BLOCK_M, 1, 0>(
              tensor_map_sfa_ptr,
              &shared_storage.full_barriers[stage_idx],
              shared_storage.smem_sfa[stage_idx],
              sfa_m_idx,
              sfa_k_idx,
              2);
          if (is_leader_cta) {
            const uint32_t num_a_bytes = is_split_k ? LOAD_BLOCK_M * SHARED_BLOCK_K : sizeof(SharedStorage::smem_a[0]);
            shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                num_a_bytes * 2 + sizeof(SharedStorage::smem_sfa[0]) * 2);
          } else {
            shared_storage.full_barriers[stage_idx].arrive(0u);
          }
        }
        __syncwarp();
      }
    }
  } else if (warp_idx == kNumDispatchWarps + 1) {
    // Adjust registers
    cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

    // GEMM TMA load warp for weights with SF
    task_info_t task_info;
    while (scheduler.get_next_task(task_info)) {
      const auto tensor_map_b_ptr =
          task_info.block_phase == sched::BlockPhase::Linear1   ? &tensor_map_l1_weights
          : task_info.block_phase == sched::BlockPhase::Linear2 ? &tensor_map_l2_weights
          : task_info.block_phase == sched::BlockPhase::SharedLinear1
              ? &tensor_map_shared_l1_weights
              :
              /*task_info.block_phase == sched::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_weights;
      const auto tensor_map_sfb_ptr =
          task_info.block_phase == sched::BlockPhase::Linear1   ? &tensor_map_l1_weights_sf
          : task_info.block_phase == sched::BlockPhase::Linear2 ? &tensor_map_l2_weights_sf
          : task_info.block_phase == sched::BlockPhase::SharedLinear1
              ? &tensor_map_shared_l1_weights_sf
              :
              /*task_info.block_phase == sched::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_weights_sf;

      const auto shape_k = task_info.shape_k;
      const auto shape_n = task_info.shape_n;
      const auto shape_sfb_k = math::ceil_div(shape_k, kSFChunkK);
      const auto n_block_idx = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
      const bool is_split_k = kSplitSharedK and task_info.is_shared();
      const auto num_k_blocks = math::ceil_div(shape_k, is_split_k ? SHARED_BLOCK_K : BLOCK_K);

      const uint32_t half_n = shape_n / 2, n_idx = n_block_idx * BLOCK_N, half_idx = n_idx >= half_n;
      const uint32_t half_n_idx = n_idx - half_idx * half_n,
                     expert_idx = task_info.is_shared() ? 0 : task_info.local_expert_idx;

      for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
        // Wait consumer release
        shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);

        // Compute weight offset
        // NOTES: TMA coordinates of packed FP4 weights are in elements, as for the unpacked ones
        uint32_t k_idx = k_block_idx * (is_split_k ? SHARED_BLOCK_K : BLOCK_K_BYTES);
        uint32_t sfb_n_idx = n_block_idx * BLOCK_N;
        uint32_t sfb_k_idx = task_info.is_shared()
                                 ? (is_split_k ? k_idx / kSFChunkK : k_block_idx * (BLOCK_K / kSFChunkK))
                                 : task_info.local_expert_idx * shape_sfb_k + k_block_idx * (BLOCK_K / kSFChunkK);

        // TMA copy weights with SF
        if constexpr (kUseShuffledWeights) {
          // TRT weights are 2D `[E * N, K]` rows (no shared experts); `localize_rows` homes row half `d` of each expert
          // in domain `d`
          const uint32_t expert_n_idx = task_info.local_expert_idx * shape_n + n_idx;

          // L1's row swap is handled in the epilogue; L2's shuffle in the descriptor.
          if (task_info.block_phase == sched::BlockPhase::Linear1) {
            if (cute::elect_one_sync()) {
              tma::copy<BLOCK_K_BYTES, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t>(
                  tensor_map_b_ptr,
                  &shared_storage.full_barriers[stage_idx],
                  shared_storage.smem_b[stage_idx],
                  k_idx,
                  expert_n_idx,
                  2);
            }
          } else {
#pragma unroll
            for (uint32_t atom = 0; atom < BLOCK_K_BYTES / 128; ++atom) {
              auto* tile = shared_storage.smem_b[stage_idx] + atom * LOAD_BLOCK_N * 128;
              auto* full = reinterpret_cast<uint64_t*>(&shared_storage.full_barriers[stage_idx]);
              const auto cache_hint = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL);
              if (cute::elect_one_sync()) {
                cute::SM100_TMA_2SM_LOAD_4D::copy(
                    tensor_map_b_ptr, full, cache_hint, tile, k_idx + atom * 128, 0, 0, expert_n_idx / 32);
              }
            }
          }
          __syncwarp();
          if (cute::elect_one_sync()) {
            const bool is_l1 = task_info.block_phase == sched::BlockPhase::Linear1;
            auto* full = reinterpret_cast<uint64_t*>(&shared_storage.full_barriers[stage_idx]);
            const auto hint = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL);
            const uint32_t sf_row_block = expert_n_idx / 128;
            const uint32_t sf_k_chunk = k_block_idx * kNumSFChunksPerBlock;
            if (is_l1)
              cute::SM100_TMA_2SM_LOAD_3D::copy(
                  tensor_map_sfb_ptr, full, hint, shared_storage.smem_sfb[stage_idx], 0, sf_k_chunk, sf_row_block);
            else
              cute::SM100_TMA_2SM_LOAD_5D::copy(
                  tensor_map_sfb_ptr,
                  full,
                  hint,
                  shared_storage.smem_sfb[stage_idx],
                  0,
                  0,
                  0,
                  sf_k_chunk,
                  sf_row_block);
            if (is_leader_cta)
              shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                  (sizeof(SharedStorage::smem_b[0]) + sizeof(SharedStorage::smem_sfb[0])) * 2);
            else
              shared_storage.full_barriers[stage_idx].arrive(0u);
          }
        } else if constexpr (kUseInterleavedWeights) {
          // Gate/up interleaved weights: L1 rows reordered into the `megamoe` SMEM order by the
          // descriptor; L2 rows are plain. SFs are CUTLASS 128x4 atoms (TRT SMEM order).
          const uint32_t expert_n_idx = task_info.local_expert_idx * shape_n + n_idx;
          const bool is_l1 = task_info.block_phase == sched::BlockPhase::Linear1;
          const auto cache_hint = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL);
          auto* full = reinterpret_cast<uint64_t*>(&shared_storage.full_barriers[stage_idx]);
          if (is_l1) {
#pragma unroll
            for (uint32_t atom = 0; atom < BLOCK_K_BYTES / 128; ++atom) {
              auto* tile = shared_storage.smem_b[stage_idx] + atom * LOAD_BLOCK_N * 128;
              if (cute::elect_one_sync()) {
                if constexpr (kIsWeightFP8 and not kUseUpGateBlock16) {
                  cute::SM100_TMA_2SM_LOAD_4D::copy(
                      tensor_map_b_ptr, full, cache_hint, tile, k_idx + atom * 128, 0, 0, expert_n_idx / 16);
                } else {
                  cute::SM100_TMA_2SM_LOAD_5D::copy(
                      tensor_map_b_ptr, full, cache_hint, tile, k_idx + atom * 128, 0, 0, 0, expert_n_idx / 32);
                }
              }
            }
          } else if (cute::elect_one_sync()) {
            tma::copy_nd<BLOCK_K_BYTES, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t, 4>(
                tensor_map_b_ptr,
                &shared_storage.full_barriers[stage_idx],
                shared_storage.smem_b[stage_idx],
                2,
                k_idx,
                half_n_idx,
                half_idx,
                expert_idx);
          }
          __syncwarp();
          if (cute::elect_one_sync()) {
            const uint32_t sf_row_block = expert_n_idx / 128;
            const uint32_t sf_k_chunk = k_block_idx * kNumSFChunksPerBlock;
            if (is_l1) {
#pragma unroll
              for (uint32_t i = 0; i < BLOCK_N / 128; ++i)
                cute::SM100_TMA_2SM_LOAD_5D::copy(
                    tensor_map_sfb_ptr,
                    full,
                    cache_hint,
                    shared_storage.smem_sfb[stage_idx] + i * kNumSFChunksPerBlock * kNumUTCCPAlignedElems,
                    0,
                    0,
                    0,
                    0,
                    (sf_row_block + i) * shape_sfb_k + sf_k_chunk);
            } else {
              cute::SM100_TMA_2SM_LOAD_3D::copy(
                  tensor_map_sfb_ptr,
                  full,
                  cache_hint,
                  shared_storage.smem_sfb[stage_idx],
                  0,
                  sf_k_chunk,
                  sf_row_block);
            }
            if (is_leader_cta)
              shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                  (sizeof(SharedStorage::smem_b[0]) + sizeof(SharedStorage::smem_sfb[0])) * 2);
            else
              shared_storage.full_barriers[stage_idx].arrive(0u);
          }
        } else if (cute::elect_one_sync()) {
          if (is_split_k) {
            tma::copy_nd<SHARED_BLOCK_K, LOAD_BLOCK_N, kSwizzleK64Mode, shared_b_dtype_t, 4>(
                tensor_map_b_ptr,
                &shared_storage.full_barriers[stage_idx],
                reinterpret_cast<shared_b_dtype_t*>(shared_storage.smem_b[stage_idx]),
                2,
                k_idx,
                half_n_idx,
                half_idx,
                expert_idx);
            tma::copy<BLOCK_N, 1, 0>(
                tensor_map_sfb_ptr,
                &shared_storage.full_barriers[stage_idx],
                shared_storage.smem_sfb[stage_idx],
                sfb_n_idx,
                sfb_k_idx,
                2);
            if (is_leader_cta) {
              shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                  LOAD_BLOCK_N * SHARED_BLOCK_K * 2 + sizeof(SharedStorage::smem_sfb[0]) * 2);
            } else {
              shared_storage.full_barriers[stage_idx].arrive(0u);
            }
          } else if (task_info.is_shared()) {
            tma::copy_nd<BLOCK_K_BYTES, LOAD_BLOCK_N, kSwizzleBMode, shared_b_dtype_t, 4>(
                tensor_map_b_ptr,
                &shared_storage.full_barriers[stage_idx],
                reinterpret_cast<shared_b_dtype_t*>(shared_storage.smem_b[stage_idx]),
                2,
                k_idx,
                half_n_idx,
                half_idx,
                expert_idx);
            tma::copy<BLOCK_N, 1, 0>(
                tensor_map_sfb_ptr,
                &shared_storage.full_barriers[stage_idx],
                shared_storage.smem_sfb[stage_idx],
                sfb_n_idx,
                sfb_k_idx,
                2);
            if (is_leader_cta) {
              shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                  sizeof(SharedStorage::smem_b[0]) * 2 + sizeof(SharedStorage::smem_sfb[0]) * 2);
            } else {
              shared_storage.full_barriers[stage_idx].arrive(0u);
            }
          } else {
            if constexpr (kPackedFP4Weights) {
              tma::copy_nd<BLOCK_K, LOAD_BLOCK_N, kSwizzleK64Mode, cutlass::float_e2m1_t, 4>(
                  tensor_map_b_ptr,
                  &shared_storage.full_barriers[stage_idx],
                  reinterpret_cast<cutlass::float_e2m1_t*>(shared_storage.smem_b[stage_idx]),
                  2,
                  k_idx,
                  half_n_idx,
                  half_idx,
                  expert_idx);
            } else {
              tma::copy_nd<BLOCK_K_BYTES, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t, 4>(
                  tensor_map_b_ptr,
                  &shared_storage.full_barriers[stage_idx],
                  shared_storage.smem_b[stage_idx],
                  2,
                  k_idx,
                  half_n_idx,
                  half_idx,
                  expert_idx);
            }
            tma::copy<BLOCK_N, 1, 0>(
                tensor_map_sfb_ptr,
                &shared_storage.full_barriers[stage_idx],
                shared_storage.smem_sfb[stage_idx],
                sfb_n_idx,
                sfb_k_idx,
                2);
            if (is_leader_cta) {
              shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                  sizeof(SharedStorage::smem_b[0]) * kNumRoutedBTxTiles + sizeof(SharedStorage::smem_sfb[0]) * 2);
            } else {
              shared_storage.full_barriers[stage_idx].arrive(0u);
            }
          }
        }
        __syncwarp();
      }
    }
  } else if (warp_idx == kNumDispatchWarps + 2) {
    // Adjust registers
    cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

    // GEMM MMA issue warp (only the leader CTA will run)
    if (is_leader_cta) {
      // Make instruction descriptor with block scaling
      // NOTES: always swap A/B
      auto routed_instr_desc = cute::UMMA::make_instr_desc_block_scaled<
          mma_b_fmt_t,
          mma_a_fmt_t,
          float,
          sf_fmt_t,
          UMMA_M,
          UMMA_N,
          cute::UMMA::Major::K,
          cute::UMMA::Major::K>();
      auto shared_instr_desc = cute::UMMA::make_instr_desc_block_scaled<
          mma_shared_b_fmt_t,
          mma_a_fmt_t,
          float,
          sf_fmt_t,
          UMMA_M,
          UMMA_N,
          cute::UMMA::Major::K,
          cute::UMMA::Major::K>();
      auto sf_desc = mma::sm100::make_sf_desc(nullptr);

      DG_STATIC_ASSERT(
          sizeof(weight_dtype_t) == sizeof(shared_b_dtype_t), "Weight SMEM descriptors must use identical addressing");
      DG_STATIC_ASSERT(kNumStages <= 32, "Too many stages");
      auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_M, UMMA_BLOCK_K_BYTES, kSwizzleAMode>(
          shared_storage.smem_a[0], 0, 0);
      auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_N, UMMA_BLOCK_K_BYTES, kSwizzleBMode>(
          shared_storage.smem_b[0], 0, 0);
      const uint32_t a_desc_lo = a_desc.lo;
      const uint32_t b_desc_lo = b_desc.lo;

      // The K=64 path: every weight tile (packed FP4 routed or split FP8 shared) and the split shared A tiles
      // are 64-byte rows with 64B swizzle; routed A tiles keep the descriptors above
      auto k64_a_desc =
          mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_M, kSwizzleK64Mode, kSwizzleK64Mode>(
              shared_storage.smem_a[0], 0, 0);
      auto k64_b_desc =
          mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_N, kSwizzleK64Mode, kSwizzleK64Mode>(
              shared_storage.smem_b[0], 0, 0);
      const uint32_t k64_a_desc_lo = k64_a_desc.lo;
      const uint32_t k64_b_desc_lo = k64_b_desc.lo;
      if constexpr (kPackedFP4Weights) {
        // Bit 31 (`k_size_`) selects the K=64 dense `kind::mxf8f6f4` MMA on SM107
        routed_instr_desc.k_size_ = 1;
        shared_instr_desc.k_size_ = 1;
      }

      // Checks for MMA instructions
      DG_STATIC_ASSERT(
          (UMMA_M == 64 and UMMA_N % 8 == 0 and 8 <= UMMA_N and UMMA_N <= 256) or
              (UMMA_M == 128 and UMMA_N % 16 == 0 and 16 <= UMMA_N and UMMA_N <= 256) or
              (UMMA_M == 256 and UMMA_N % 16 == 0 and 16 <= UMMA_N and UMMA_N <= 256),
          "Invalid MMA instruction shape");

      // Persistently schedule over blocks
      uint32_t current_iter_idx = 0;
      task_info_t task_info;
      while (scheduler.get_next_task(task_info)) {
        const bool is_split_k = kSplitSharedK and task_info.is_shared();
        const auto num_k_blocks = task_info.shape_k / (is_split_k ? SHARED_BLOCK_K : BLOCK_K);

        // Dynamic update of UMMA N based on effective M
        auto& instr_desc = task_info.is_shared() ? shared_instr_desc : routed_instr_desc;
        mma::sm100::update_instr_desc_with_umma_n(instr_desc, task_info.get_umma_aligned_valid_m());

        // Wait tensor memory empty barrier arrival
        const auto accum_stage_idx = current_iter_idx % kNumEpilogueStages;
        const auto accum_phase = (current_iter_idx++ / kNumEpilogueStages) & 1;
        shared_storage.tmem_empty_barriers[accum_stage_idx].wait(accum_phase ^ 1);
        ptx::tcgen05_after_thread_sync();

        // Empty barrier arrival
        auto empty_barrier_arrive = [&](const bool& do_tmem_full_arrive) {
          auto umma_arrive = [](const uint64_t* barrier) {
            constexpr uint16_t kCTAMask = (1 << 2) - 1;
            cutlass::arch::umma_arrive_multicast_2x1SM(barrier, kCTAMask);
          };
          umma_arrive(reinterpret_cast<uint64_t*>(&shared_storage.empty_barriers[stage_idx]));

          // NOTES: the tensor memory accumulator pipeline has nothing to do with multicasting
          if (do_tmem_full_arrive)
            umma_arrive(reinterpret_cast<uint64_t*>(&shared_storage.tmem_full_barriers[accum_stage_idx]));
          __syncwarp();
        };

// Launch MMAs
#pragma unroll 2
        for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
          // Wait TMA load completion
          shared_storage.full_barriers[stage_idx].wait(phase);
          ptx::tcgen05_after_thread_sync();

          const uint32_t a_desc_base_lo = a_desc_lo + stage_idx * sizeof(SharedStorage::smem_a[0]) / 16;
          const uint32_t b_desc_base_lo = b_desc_lo + stage_idx * sizeof(SharedStorage::smem_b[0]) / 16;
          if (cute::elect_one_sync()) {
#pragma unroll
            for (uint32_t sf_chunk_idx = 0; sf_chunk_idx < BLOCK_K / kSFChunkK; ++sf_chunk_idx) {
              // UTCCP copy SFA and SFB to TMEM
              using cute_utccp_t = cute::SM100_UTCCP_4x32dp128bit_2cta;
#pragma unroll
              for (uint32_t i = 0; i < SF_BLOCK_M / kNumUTCCPAlignedElems; ++i) {
                auto smem_ptr =
                    shared_storage.smem_sfa[stage_idx] + sf_chunk_idx * SF_BLOCK_M + i * kNumUTCCPAlignedElems;
                mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
                cute_utccp_t::copy(sf_desc, tmem_base + kTmemStartColOfSFA + i * 4);
              }
#pragma unroll
              for (uint32_t i = 0; i < SF_BLOCK_N / kNumUTCCPAlignedElems; ++i) {
                auto smem_ptr =
                    shared_storage.smem_sfb[stage_idx] +
                    ((kUseShuffledWeights or kUseInterleavedWeights)
                         ? i * (kNumSFChunksPerBlock * kNumUTCCPAlignedElems) + sf_chunk_idx * kNumUTCCPAlignedElems
                         : sf_chunk_idx * SF_BLOCK_N + i * kNumUTCCPAlignedElems);
                mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
                cute_utccp_t::copy(sf_desc, tmem_base + kTmemStartColOfSFB + i * 4);
              }

              // Issue UMMA
              if constexpr (kPackedFP4Weights) {
                // Routed: two K=64 UMMAs, each 64 A bytes in the 128-byte A atom and 32 packed B bytes
                // in the 64-byte B atom. Split shared: one K=64 UMMA over the 64-byte A and B rows,
                // with the two SFs of its half of the SF word
                auto task_a_desc = is_split_k ? k64_a_desc : a_desc;
                const uint32_t task_a_desc_base_lo =
                    (is_split_k ? k64_a_desc_lo : a_desc_lo) + stage_idx * sizeof(SharedStorage::smem_a[0]) / 16;
                const uint32_t task_b_desc_base_lo = k64_b_desc_lo + stage_idx * sizeof(SharedStorage::smem_b[0]) / 16;
#pragma unroll
                for (uint32_t k = 0; k < kNumMMAsPerSFChunk; ++k) {
                  if (is_split_k and k > 0) break;
                  const uint32_t mma_idx = sf_chunk_idx * kNumMMAsPerSFChunk + k;
                  const uint32_t sf_id = is_split_k
                                             ? (k_block_idx % (BLOCK_K / SHARED_BLOCK_K)) * (SHARED_BLOCK_K / kGranK)
                                             : k * (UMMA_K / kGranK);
                  const auto runtime_instr_desc =
                      mma::sm100::make_runtime_instr_desc_with_sf_id(instr_desc, sf_id, sf_id);
                  // NOTES: K-major, so the in-atom K offset is in bytes
                  task_a_desc.lo = task_a_desc_base_lo + mma_idx * UMMA_A_K_BYTES / 16;
                  k64_b_desc.lo = task_b_desc_base_lo + mma_idx * UMMA_B_K_BYTES / 16;
                  ptx::SM100_MMA_MXF8F6F4_2x1SM_SS::fma(
                      k64_b_desc,
                      task_a_desc,
                      tmem_base + accum_stage_idx * UMMA_N,
                      k_block_idx > 0 or mma_idx > 0,
                      runtime_instr_desc,
                      tmem_base + kTmemStartColOfSFB,
                      tmem_base + kTmemStartColOfSFA);
                }
              } else {
#pragma unroll
                for (uint32_t k = 0; k < kNumMMAsPerSFChunk; ++k) {
                  const uint32_t mma_idx = sf_chunk_idx * kNumMMAsPerSFChunk + k;
                  const uint32_t atom_byte_offset = (mma_idx * UMMA_K_BYTES / UMMA_BLOCK_K_BYTES) * UMMA_BLOCK_K_BYTES;
                  const uint32_t in_atom_byte_idx = mma_idx * UMMA_K_BYTES - atom_byte_offset;
                  // `kind::mxf4` uses `scale_vec::2X`
                  const uint32_t sf_id = kIsMXFP4 ? k * 2 : k;
                  const auto runtime_instr_desc =
                      mma::sm100::make_runtime_instr_desc_with_sf_id(instr_desc, sf_id, sf_id);
                  a_desc.lo =
                      mma::sm100::advance_umma_desc_lo<cute::UMMA::Major::K, LOAD_BLOCK_M, kSwizzleAMode, a_dtype_t>(
                          a_desc_base_lo, atom_byte_offset * LOAD_BLOCK_M, in_atom_byte_idx);
                  b_desc.lo =
                      mma::sm100::advance_umma_desc_lo<cute::UMMA::Major::K, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t>(
                          b_desc_base_lo, atom_byte_offset * LOAD_BLOCK_N, in_atom_byte_idx);
                  if constexpr (kIsNVFP4) {
                    ptx::SM100_MMA_MXF4NVF4_2x1SM_SS::fma(
                        b_desc,
                        a_desc,
                        tmem_base + accum_stage_idx * UMMA_N,
                        k_block_idx > 0 or mma_idx > 0,
                        runtime_instr_desc,
                        tmem_base + kTmemStartColOfSFB,
                        tmem_base + kTmemStartColOfSFA);
                  } else if constexpr (kIsMXFP4) {
                    ptx::SM100_MMA_MXF4_2x1SM_SS::fma(
                        b_desc,
                        a_desc,
                        tmem_base + accum_stage_idx * UMMA_N,
                        k_block_idx > 0 or mma_idx > 0,
                        runtime_instr_desc,
                        tmem_base + kTmemStartColOfSFB,
                        tmem_base + kTmemStartColOfSFA);
                  } else {
                    ptx::SM100_MMA_MXF8F6F4_2x1SM_SS::fma(
                        b_desc,
                        a_desc,
                        tmem_base + accum_stage_idx * UMMA_N,
                        k_block_idx > 0 or mma_idx > 0,
                        runtime_instr_desc,
                        tmem_base + kTmemStartColOfSFB,
                        tmem_base + kTmemStartColOfSFA);
                  }
                }
              }
            }
          }
          __syncwarp();

          // Commit to the mbarrier object
          // No explicit `tcgen05.fence::before_thread_sync` is needed, as this is implicitly performed by
          // `tcgen05.commit`
          empty_barrier_arrive(k_block_idx == num_k_blocks - 1);
        }
      }

      // To safely deconstruct barriers, we need another round of waits
      if (current_iter_idx > 0) {
        const auto accum_phase_idx = ((current_iter_idx - 1) / kNumEpilogueStages) & 1;
        shared_storage.tmem_empty_barriers[(current_iter_idx - 1) % kNumEpilogueStages].wait(accum_phase_idx);
      }
    }
  } else if (warp_idx == kNumDispatchWarps + 3) {
    // Adjust registers
    cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

    // Do mainloop by the leader CTA
    if (is_leader_cta) scheduler.mainloop(num_tokens, sm_locality_domains);
  } else if (warp_idx >= kNumDispatchWarps + kNumMMANonEpilogueWarps) {
    // Adjust registers
    cutlass::arch::warpgroup_reg_alloc<kNumEpilogueRegisters>();

    // NOTES: tensor memory addresses are simplified, as the hardware will ignore the warp index bits,
    // i.e., no need for `tmem_ptr |= (epilogue_warp_idx * 32) << 16`.
    // GEMM epilogue warps
    const auto epilogue_warp_idx = warp_idx - (kNumDispatchWarps + kNumMMANonEpilogueWarps);
    const auto epilogue_wg_idx = epilogue_warp_idx / 4;
    const auto epilogue_thread_idx = epilogue_warp_idx * 32 + lane_idx;
    const auto warp_idx_in_wg = epilogue_warp_idx % 4;
    DG_STATIC_ASSERT(
        (kNumDispatchWarps + kNumMMANonEpilogueWarps) % 4 == 0 and kNumEpilogueWarps % 4 == 0,
        "Invalid epilogue warps");

    // TODO: support effective block M
    // NOTES:
    //  - 2 warpgroups divide the whole BM into BM / 2
    //  - 4 warps divide the whole BN into BN / 4
    //  - BM / 2 is further divided into stored blocks, i.e. with `STORE_BLOCK_M_L1` / `STORE_BLOCK_M_L2` size
    //  - Store blocks are further divided into `ATOM_M`
    constexpr uint32_t WG_BLOCK_M = BLOCK_M / kNumEpilogueWarpgroups;
    constexpr uint32_t kNumBankGroupBytes = 16u;
    DG_STATIC_ASSERT(BLOCK_M % kNumEpilogueWarpgroups == 0, "Invalid block M");
    DG_STATIC_ASSERT(
        WG_BLOCK_M % STORE_BLOCK_M_L1 == 0 and WG_BLOCK_M % STORE_BLOCK_M_L2 == 0, "Invalid warpgroup block M");
    DG_STATIC_ASSERT(STORE_BLOCK_M_L1 % ATOM_M == 0 and STORE_BLOCK_M_L2 % ATOM_M == 0, "Invalid store block M");
    DG_STATIC_ASSERT(BLOCK_N == 128, "Invalid block N");

    // Ensure the epilogue barrier cannot run with the pull barrier
    ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

    // Persistently schedule over blocks
    uint32_t current_iter_idx = 0;
    task_info_t task_info;
    while (scheduler.get_next_task(task_info)) {
      // Wait UMMA arrival
      const auto accum_stage_idx = current_iter_idx % kNumEpilogueStages;
      const auto accum_phase = (current_iter_idx++ / kNumEpilogueStages) & 1;
      shared_storage.tmem_full_barriers[accum_stage_idx].wait(accum_phase);
      ptx::tcgen05_after_thread_sync();

      // Now we can release the task
      scheduler.release_task_info();

      // Compute offsets
      // NOTES: use shuffle here to let NVCC know warp divergence won't happen
      const uint32_t valid_m = ptx::exchange(task_info.valid_m, 0);
      const uint32_t wg_start_m = epilogue_wg_idx * WG_BLOCK_M;
      const uint32_t num_valid_wg_rows = valid_m <= wg_start_m ? 0u : cute::min(valid_m - wg_start_m, WG_BLOCK_M);
      const uint32_t pool_block_idx = task_info.pool_block_idx;
      const uint32_t ring_block_idx = get_ring_block_idx(pool_block_idx);
      const uint32_t block_idx = task_info.is_shared() ? pool_block_idx : ring_block_idx;
      const uint32_t ring_m_idx = ring_block_idx * BLOCK_M;  // Ring-buffer offset for reusable data buffers
      const uint32_t m_idx = block_idx * BLOCK_M;
      const uint32_t pool_m_idx = pool_block_idx * BLOCK_M;  // Full-pool offset for non-ring metadata
      const uint32_t n_block_idx = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
      uint32_t n_idx = n_block_idx * BLOCK_N;

      const auto release_tmem = [&]() {
        ptx::tcgen05_before_thread_sync();
        shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
      };
      // Store blocks are loaded from TMEM into a ring of registers ahead of use
      const auto load_epi_block = [&]<uint32_t kNumBuffers, uint32_t kNumAtomsPerStore>(
                                      const uint32_t& s,
                                      uint32_t (&raw_values)[kNumBuffers][kNumAtomsPerStore][ATOM_M]) {
#pragma unroll
        for (uint32_t i = 0; i < kNumAtomsPerStore; ++i) {
          auto& values = raw_values[s % kNumBuffers][i];
          const uint32_t tmem_addr = tmem_base + accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M +
                                     (s * kNumAtomsPerStore + i) * ATOM_M;
          cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr, values[0], values[1], values[2], values[3]);
          cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000, values[4], values[5], values[6], values[7]);
        }
      };
      // Issue the loads of store block `s` if it holds valid tokens; the last valid block is waited for right away and
      // the TMEM stage is released, as nothing else will be read from it
      const auto load_epi_block_if_valid = [&]<uint32_t kNumBuffers, uint32_t kNumAtomsPerStore>(
                                               const uint32_t& s,
                                               const uint32_t& num_valid_store_blocks,
                                               uint32_t (&raw_values)[kNumBuffers][kNumAtomsPerStore][ATOM_M]) {
        if (s < num_valid_store_blocks) {
          load_epi_block(s, raw_values);
          if (s + 1 == num_valid_store_blocks) {
            cutlass::arch::fence_view_async_tmem_load();
            release_tmem();
          }
        }
      };
      // Prefetch the first `kNumPrefetchStages` store blocks (no wait); a warpgroup without valid tokens releases the
      // stage right away
      const auto prefetch_prologue = [&]<uint32_t kNumBuffers, uint32_t kNumAtomsPerStore>(
                                         const uint32_t& num_valid_store_blocks,
                                         uint32_t (&raw_values)[kNumBuffers][kNumAtomsPerStore][ATOM_M]) {
#pragma unroll
        for (uint32_t s = 0; s + 1 < kNumBuffers; ++s)
          load_epi_block_if_valid(s, num_valid_store_blocks, raw_values);
        if (num_valid_store_blocks == 0) release_tmem();
      };
      // Before computing store block `s`: wait for its loads (issued `kNumPrefetchStages` iterations earlier, or right
      // here without prefetch), then issue block `s + kNumPrefetchStages` so that it lands while block `s` is processed
      const auto wait_and_prefetch_next = [&]<uint32_t kNumBuffers, uint32_t kNumAtomsPerStore>(
                                              const uint32_t& s,
                                              const uint32_t& num_valid_store_blocks,
                                              uint32_t (&raw_values)[kNumBuffers][kNumAtomsPerStore][ATOM_M]) {
        constexpr uint32_t kNumPrefetchStages = kNumBuffers - 1;
        if constexpr (kNumPrefetchStages == 0) load_epi_block_if_valid(s, num_valid_store_blocks, raw_values);
        cutlass::arch::fence_view_async_tmem_load();
        if constexpr (kNumPrefetchStages > 0)
          load_epi_block_if_valid(s + kNumPrefetchStages, num_valid_store_blocks, raw_values);
      };

      if (task_info.block_phase == sched::BlockPhase::Linear1 or
          task_info.block_phase == sched::BlockPhase::SharedLinear1) {
        if (not task_info.is_shared()) {
          // Wait L2 block empty
          if constexpr (not kRingCoversFullPool) {
            const auto l2_empty_ptr = workspace.get_l2_empty_count_ptr(ring_block_idx);
            const auto num_expected_blocks = (L2_SHAPE_N / BLOCK_N) * get_ring_wave_idx(pool_block_idx);
            while (ptx::ld_acq(l2_empty_ptr) != num_expected_blocks)
              ;
          }
        }

        // Unified L1 epilogue: SwiGLU in-place using granularity 8 interleaved weights
        // With `SM100_TMEM_LOAD_16dp256b1x`, gate/up pairs are:
        float stored_cached_weight = 1.0f;
        float stored_cached_x_scale = 1.0f;

        float2 l1_alpha = {1.0f, 1.0f};
        if constexpr (kWithL1Alphas) {
          if (not task_info.is_shared())
            l1_alpha = __ldg(reinterpret_cast<const float2*>(l1_alphas) + task_info.local_expert_idx);
        }

        // fc2 input global scale; the caller folds the inverse into `l2_alphas`
        float l2_act_gs = 1.0f;
        if constexpr (kWithL2ActScales) {
          if (not task_info.is_shared()) l2_act_gs = __ldg(l2_act_scales + task_info.local_expert_idx);
        }

        constexpr uint32_t kNumAtomsPerStore = STORE_BLOCK_M_L1 / ATOM_M;
        constexpr uint32_t kNumStoreBlocks = WG_BLOCK_M / STORE_BLOCK_M_L1;
        constexpr uint32_t kNumPrefetchStages = math::constexpr_min(kNumEpiPrefetchStages, kNumStoreBlocks - 1);
        uint32_t raw_values[kNumPrefetchStages + 1][kNumAtomsPerStore][ATOM_M];

        // Store blocks with at least one valid row (the last one may be partial); `<= kNumStoreBlocks` by construction
        const uint32_t num_valid_store_blocks = math::ceil_div(num_valid_wg_rows, STORE_BLOCK_M_L1);
        prefetch_prologue(num_valid_store_blocks, raw_values);

#pragma unroll
        for (uint32_t s = 0; s < kNumStoreBlocks; ++s) {
          if (s >= num_valid_store_blocks) break;
          wait_and_prefetch_next(s, num_valid_store_blocks, raw_values);
          auto& store_block_raw_values = raw_values[s % (kNumPrefetchStages + 1)];

          // Iterate all atoms in the store block
          constexpr uint32_t kNumActPairsPerAtom = kIsGated ? 2u : 4u;
          float2 activation_values[kNumAtomsPerStore][kNumActPairsPerAtom];
          float2 amax_values[kNumAtomsPerStore];
#pragma unroll
          for (uint32_t i = 0; i < kNumAtomsPerStore; ++i) {
            const uint32_t j = s * kNumAtomsPerStore + i;

            // Load weights from global into register cache per 32 tokens
            // NOTES: the post-expert norm applies the top-k weight in the combine
            DG_STATIC_ASSERT(32 % ATOM_M == 0, "Invalid block size");
            if (not kWithPostExpertNorm and not task_info.is_shared() and (j * ATOM_M) % 32 == 0 and
                (WG_BLOCK_M % 32 == 0 or j * ATOM_M + lane_idx < WG_BLOCK_M)) {
              stored_cached_weight =
                  *buffer.l1_topk_weights_buffer
                       .get_data_buffer(ring_m_idx + epilogue_wg_idx * WG_BLOCK_M + j * ATOM_M + lane_idx)
                       .template get_base_ptr<float>();
            }

            // Per-token L1 input outer scales, cached like the topk weights.
            // Routed rows read the ring copy made at dispatch; shared rows
            // read the local input scales directly.
            if constexpr (kUseXScales) {
              if ((j * ATOM_M) % 32 == 0 and (WG_BLOCK_M % 32 == 0 or j * ATOM_M + lane_idx < WG_BLOCK_M)) {
                const uint32_t row = epilogue_wg_idx * WG_BLOCK_M + j * ATOM_M + lane_idx;
                stored_cached_x_scale =
                    task_info.is_shared()
                        ? *buffer.input_x_scales_buffer.get_data_buffer(m_idx + row).template get_base_ptr<float>()
                        : *buffer.l1_x_scales_buffer.get_data_buffer(ring_m_idx + row).template get_base_ptr<float>();
              }
            }
            const float2 x_scales =
                kUseXScales
                    ? float2{ptx::exchange(stored_cached_x_scale, (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 0), ptx::exchange(stored_cached_x_scale, (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 1)}
                    : float2{1.0f, 1.0f};
            const float2 gate_scales = kWithL1Alphas ? __fmul2_rn(x_scales, {l1_alpha.x, l1_alpha.x}) : x_scales;
            const float2 up_scales = kWithL1Alphas ? __fmul2_rn(x_scales, {l1_alpha.y, l1_alpha.y}) : x_scales;

            // Load weights from register cache
            float2 weights = {1.0f, 1.0f};
            if constexpr (not kWithPostExpertNorm) {
              weights = {
                  ptx::exchange(stored_cached_weight, (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 0),
                  ptx::exchange(stored_cached_weight, (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 1)};
            }
            if constexpr (kWithL2ActScales) weights = __fmul2_rn(weights, {l2_act_gs, l2_act_gs});

            // Non-gated squared ReLU: max(bf16(x), 0)^2 rounded to bf16
            auto fp32_values = reinterpret_cast<float2*>(store_block_raw_values[i]);
#pragma unroll
            for (uint32_t k = 0; k < 4; ++k) {
              auto val = __bfloat1622float2(__float22bfloat162_rn(fp32_values[k]));
              val.x = fmaxf(val.x, 0.0f);
              val.y = fmaxf(val.y, 0.0f);
              val = __fmul2_rn(val, val);
              val = __bfloat1622float2(__float22bfloat162_rn(val));
              activation_values[i][k] = __fmul2_rn(val, weights);
            }

            // Amax reduction (thread-level)
            float2 thread_local_amax = {0.f, 0.f};
#pragma unroll
            for (uint32_t k = 0; k < kNumActPairsPerAtom; ++k) {
              thread_local_amax.x = fmaxf(thread_local_amax.x, fabsf(activation_values[i][k].x));
              thread_local_amax.y = fmaxf(thread_local_amax.y, fabsf(activation_values[i][k].y));
            }

            // Amax reduction (warp-level)
            amax_values[i].x = math::warp_reduce<4, true>(thread_local_amax.x, math::ReduceMax<float>());
            amax_values[i].y = math::warp_reduce<4, true>(thread_local_amax.y, math::ReduceMax<float>());

            // Non-gated warps already own full 32-col SF groups (no warp-pair reduction needed)
            if constexpr (kIsGated and not kIsNVFP4) {
              if (lane_idx < 4)
                shared_storage.amax_reduction[epilogue_warp_idx][i * (ATOM_M / 2) + lane_idx] = amax_values[i];
            }
            __syncwarp();
          }

          // Wait shared memory release from previous TMA store
          // And fence `shared_storage.amax_reduction`
          const uint32_t tma_stage_idx = s % kNumTMAStoreStages;
          ptx::tma_store_wait<kNumTMAStoreStages - 1>();
          ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

// Cast into the L1 output dtype and store into shared memory
#pragma unroll
          for (uint32_t i = 0; i < kNumAtomsPerStore; ++i) {
            // Calculate SF
            float2 sf, sf_inv;
            uint2 sf_bits;
            if constexpr (kIsNVFP4) {
              math::get_nvfp4_sf_inv_from_lut(amax_values[i], shared_storage.nvfp4_sf_inv_lut, sf_inv, sf_bits);
            } else {
              if constexpr (kIsGated) {
                const float2 wp_amax =
                    shared_storage.amax_reduction[epilogue_warp_idx ^ 1][i * (ATOM_M / 2) + lane_idx % 4];
                amax_values[i].x = cute::max(amax_values[i].x, wp_amax.x);
                amax_values[i].y = cute::max(amax_values[i].y, wp_amax.y);
              }
              if constexpr (kIsMXFP4)
                math::get_e2m1_sf_and_sf_inv(amax_values[i], sf, sf_inv);
              else
                math::get_e4m3_sf_and_sf_inv(amax_values[i], sf, sf_inv);
              sf_bits = {
                  *reinterpret_cast<const uint32_t*>(&sf.x) >> 23, *reinterpret_cast<const uint32_t*>(&sf.y) >> 23};
            }

            const auto smem_base =
                reinterpret_cast<uint8_t*>(shared_storage.smem_d.l1[epilogue_wg_idx][tma_stage_idx]) +
                i * ATOM_M * L1_OUT_BLOCK_N_BYTES;
            const float2 v0 = __fmul2_rn(activation_values[i][0], sf_inv);
            const float2 v1 = __fmul2_rn(activation_values[i][1], sf_inv);
            const float2 v2 = __fmul2_rn(activation_values[i][2], sf_inv);
            const float2 v3 = __fmul2_rn(activation_values[i][3], sf_inv);
            const auto fp8_lo = __nv_fp8x4_e4m3(make_float4(v0.x, v0.y, v1.x, v1.y));
            const auto fp8_hi = __nv_fp8x4_e4m3(make_float4(v2.x, v2.y, v3.x, v3.y));

            // 128B swizzle: 8 bank groups per row, 2 per warp
            const uint32_t row = lane_idx % 8;
            const uint32_t col = warp_idx_in_wg * 2 + lane_idx / 8;
            const auto smem_ptr = smem_base + row * L1_OUT_BLOCK_N_BYTES + (col ^ row) * kNumBankGroupBytes;
            ptx::SM100_U8x8_STSM_T<__nv_fp8x4_e4m3>::copy(fp8_lo, fp8_hi, smem_ptr);

            // Store SF to `buffer.l2_sf_buffer` (MN-major layout):
            // non-gated warps each own a full 32-col SF group.
            if (lane_idx < 4) {
              const uint32_t k_idx = n_block_idx * 4 + warp_idx_in_wg;
              const uint32_t k_uint_idx = k_idx / 4, byte_idx = k_idx % 4;
              const uint32_t mn_stride =
                  (task_info.is_shared() ? kNumSharedSFTokens : kNumSFRingTokens) * sizeof(uint32_t);
              const auto sf_base_ptr = task_info.is_shared() ? buffer.shared_l2_sf_buffer.get_base_ptr<uint8_t>()
                                                             : buffer.l2_sf_buffer.get_base_ptr<uint8_t>();
              // NOTES: consecutive tokens (t, t + 1) are in the same 32-group, so `sf_idx` differs by 4
              // NOTES: originally there was:
              //   - `const uint32_t token_idx_in_expert = task_info.m_block_idx * BLOCK_M + epilogue_wg_idx *
              //   WG_BLOCK_M + s * STORE_BLOCK_M_L1 + i * ATOM_M + lane_idx * 2
              //   - `task_info.pool_block_idx * SF_BLOCK_M + transform_sf_token_idx(token_idx_in_expert)`
              // We find out that
              //   1. `task_info.m_block_idx * BLOCK_M` mod `BLOCK_M` is 0, and `epilogue_wg_idx * WG_BLOCK_M + s *
              //   STORE_BLOCK_M_L1 + i * ATOM_M + lane_idx * 2` is always < `BLOCK_M`, so we can put
              //   `task_info.m_block_idx * BLOCK_M` outside
              //   2. `lane_idx * 2` controls the lowest 3 bit of `token_idx_in_expert`, and `transform_sf_token_idx` is
              //   a bitwise-independent transformation if the input is less than `BLOCK_M`, so we can put `lane_idx *
              //   2` outside
              // This reduce the number of computation instructions.
              const uint32_t token_base_idx = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M_L1 + i * ATOM_M;
              __builtin_assume(token_base_idx < BLOCK_M);
              const auto sf_token_idx =
                  block_idx * SF_BLOCK_M + transform_sf_token_idx(token_base_idx) + (lane_idx * 2) * 4;
              const auto sf_addr =
                  k_uint_idx * mn_stride + sf_token_idx * static_cast<uint32_t>(sizeof(uint32_t)) + byte_idx;
              sf_base_ptr[sf_addr] = static_cast<uint8_t>(sf_bits.x);
              sf_base_ptr[sf_addr + 4 * static_cast<uint32_t>(sizeof(uint32_t))] = static_cast<uint8_t>(sf_bits.y);
            }
            __syncwarp();
          }
          ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

          // Issue TMA store after all atoms in this store block
          if (warp_idx_in_wg == 0 and cute::elect_one_sync()) {
            uint32_t out_n_idx = n_block_idx * L1_OUT_BLOCK_N_BYTES;
            const auto tensor_map_l1_output_ptr =
                task_info.is_shared() ? &tensor_map_shared_l1_output : &tensor_map_l1_output;
            cute::tma_store_fence();
            cute::SM90_TMA_STORE_2D::copy(
                tensor_map_l1_output_ptr,
                shared_storage.smem_d.l1[epilogue_wg_idx][tma_stage_idx],
                out_n_idx,
                m_idx + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M_L1);
            cute::tma_store_arrive();
          }
          __syncwarp();
        }

        // Notify L2 and increment L1 empty count
        // TODO: less epilogue sync scope
        ptx::tma_store_wait<0>();
        ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
        if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
          if (task_info.is_shared()) {
            ptx::red_add_rel(workspace.get_shared_l2_full_count_ptr(pool_block_idx), 1u);
          } else {
            L2KBlockDependency::arrive(workspace.get_l2_full_mask_ptr(ring_block_idx), n_block_idx);

            // Increment L1 empty count for this physical slot (one per N block)
            ptx::red_add(workspace.get_l1_empty_count_ptr(ring_block_idx), 1u);
          }
        }
        __syncwarp();
      } else {
        // Increment L2 empty count for this physical slot (one per N block)
        if constexpr (not kRingCoversFullPool) {
          if (not task_info.is_shared()) {
            if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
              ptx::red_add(workspace.get_l2_empty_count_ptr(ring_block_idx), 1u);
            }
          }
        }
        __syncwarp();

        constexpr uint32_t kNumAtomsPerStore = STORE_BLOCK_M_L2 / ATOM_M;
        constexpr uint32_t kNumStoreBlocks = WG_BLOCK_M / STORE_BLOCK_M_L2;
        constexpr uint32_t kNumPrefetchStages = math::constexpr_min(kNumEpiPrefetchStages, kNumStoreBlocks - 1);
        uint32_t raw_values[kNumPrefetchStages + 1][kNumAtomsPerStore][ATOM_M];

        // Store blocks with at least one valid row (the last one may be partial); `<= kNumStoreBlocks` by construction
        const uint32_t num_valid_store_blocks = math::ceil_div(num_valid_wg_rows, STORE_BLOCK_M_L2);
        prefetch_prologue(num_valid_store_blocks, raw_values);

        float l2_alpha = 1.0f;
        if constexpr (kWithL2Alphas) {
          if (not task_info.is_shared()) l2_alpha = __ldg(l2_alphas + task_info.local_expert_idx);
        }

// L2 BF16 epilogue: write GEMM output to remote combine buffer via NVLink
#pragma unroll
        for (uint32_t s = 0; s < kNumStoreBlocks; ++s) {
          if (s >= num_valid_store_blocks) break;
          wait_and_prefetch_next(s, num_valid_store_blocks, raw_values);
          auto& store_block_raw_values = raw_values[s % (kNumPrefetchStages + 1)];

          // Read the source metadata of this warp's rows (2 per atom) before the shared memory stores to overlap the
          // latency
          layout::TokenSrcMetadata cached_src_metadata[kNumAtomsPerStore];
#pragma unroll
          for (uint32_t j = 0; j < kNumAtomsPerStore; ++j) {
            const uint32_t m_idx_in_block =
                epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M_L2 + j * ATOM_M + warp_idx_in_wg * 2 + lane_idx / 16;
            if (m_idx_in_block < valid_m)
              cached_src_metadata[j] =
                  task_info.is_shared()
                      ? layout::TokenSrcMetadata(sym_buffer.rank_idx, pool_m_idx + m_idx_in_block, kNumTopk)
                      : *workspace.get_token_src_metadata_ptr(pool_m_idx + m_idx_in_block);
          }
          __syncwarp();

#pragma unroll
          for (uint32_t i = 0; i < kNumAtomsPerStore; ++i) {
            if constexpr (kWithL2Alphas) {
              auto fp32_values = reinterpret_cast<float*>(store_block_raw_values[i]);
#pragma unroll
              for (uint32_t v = 0; v < ATOM_M; ++v)
                fp32_values[v] *= l2_alpha;
            }

            // Wait shared memory release from previous NVLink store
            // NOTES: skip for the first store block since the prior full barrier already ensures completion
            if (i == 0 and s > 0) ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

            // Store into shared memory
            // NOTES: each lane provides its own address for stmatrix; 2 warps share a BF16 swizzle atom
            auto& values = store_block_raw_values[i];
            uint32_t row = lane_idx % 8;
            uint32_t col = (epilogue_warp_idx % 2) * 4 + lane_idx / 8;
            const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l2[epilogue_wg_idx]) +
                                  (warp_idx_in_wg / 2) * STORE_BLOCK_M_L2 * kSwizzleCDMode +
                                  i * ATOM_M * kSwizzleCDMode + row * (kNumBankGroupBytes * 8) +
                                  (col ^ row) * kNumBankGroupBytes;
            ptx::SM90_U32x4_STSM_T<uint32_t>::copy(
                math::cast_into_bf16_and_pack(values[0], values[1]),
                math::cast_into_bf16_and_pack(values[2], values[3]),
                math::cast_into_bf16_and_pack(values[4], values[5]),
                math::cast_into_bf16_and_pack(values[6], values[7]),
                smem_ptr);
          }

          // Wait shared memory ready
          ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

          // Write into remote buffers
          // Each warp writes 2 rows (lane_idx/16 splits the warp into two halves, one per row)
          const uint32_t row_in_atom = (warp_idx_in_wg * 2 + lane_idx / 16) % ATOM_M;
          const uint32_t bank_group_idx = lane_idx % 8;

#pragma unroll
          for (uint32_t j = 0; j < kNumAtomsPerStore; ++j) {
            const uint32_t row_in_store = j * ATOM_M + warp_idx_in_wg * 2 + lane_idx / 16;
            const uint32_t m_idx_in_block = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M_L2 + row_in_store;

            // Skip padding rows beyond the actual token count for this expert
            if (m_idx_in_block >= valid_m) break;

            const auto& [dst_rank_idx, dst_token_idx, dst_topk_idx] = cached_src_metadata[j];

            // Read from shared memory
            const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l2[epilogue_wg_idx]) +
                                  (lane_idx % 16 / 8) * STORE_BLOCK_M_L2 * kSwizzleCDMode +
                                  row_in_store * kSwizzleCDMode + (bank_group_idx ^ row_in_atom) * kNumBankGroupBytes;
            const auto packed = ptx::ld_shared(reinterpret_cast<float4*>(smem_ptr));

            // Write into remote
            if constexpr (kUseFp8Combine) {
              // BF16 (in `packed`) -> FP8 E4M3 + one UE8M0 SF per row tile.
              // 16 lanes (lane_idx & ~15u) cover one row's BLOCK_N=128
              // elements (8 BF16 each), so the per-row amax is a reduction
              // over that 16-lane group.
              const auto bf_pairs = reinterpret_cast<const nv_bfloat162*>(&packed);
              float local_amax = 0.0f;
#pragma unroll
              for (uint32_t q = 0; q < 4; ++q) {
                const float2 vf = __bfloat1622float2(bf_pairs[q]);
                local_amax = cute::max(local_amax, cute::abs(vf.x));
                local_amax = cute::max(local_amax, cute::abs(vf.y));
              }
              // A 16-lane mask, not `0xffffffff`: the `m_idx_in_block >= valid_m`
              // break above can retire the other half-warp on padding rows, and a
              // full-warp shuffle would then wait on lanes that have already exited.
              const uint32_t row_mask = 0x0000ffffu << (16u * (lane_idx / 16));
              local_amax = cute::max(local_amax, __shfl_xor_sync(row_mask, local_amax, 1));
              local_amax = cute::max(local_amax, __shfl_xor_sync(row_mask, local_amax, 2));
              local_amax = cute::max(local_amax, __shfl_xor_sync(row_mask, local_amax, 4));
              local_amax = cute::max(local_amax, __shfl_xor_sync(row_mask, local_amax, 8));

              const int log2_ceil = math::fast_log2_ceil(local_amax * (1.0f / 448.0f));
              const float sf_inv = math::fast_pow2(-log2_ceil);
              const uint8_t sf_byte = static_cast<uint8_t>(log2_ceil + 127);

              float4 lo, hi;
              const auto lo_pair = __bfloat1622float2(bf_pairs[0]);
              const auto lo_pair_b = __bfloat1622float2(bf_pairs[1]);
              const auto hi_pair = __bfloat1622float2(bf_pairs[2]);
              const auto hi_pair_b = __bfloat1622float2(bf_pairs[3]);
              lo.x = lo_pair.x * sf_inv;
              lo.y = lo_pair.y * sf_inv;
              lo.z = lo_pair_b.x * sf_inv;
              lo.w = lo_pair_b.y * sf_inv;
              hi.x = hi_pair.x * sf_inv;
              hi.y = hi_pair.y * sf_inv;
              hi.z = hi_pair_b.x * sf_inv;
              hi.w = hi_pair_b.y * sf_inv;
              const __nv_fp8x4_e4m3 fp8_lo(lo);
              const __nv_fp8x4_e4m3 fp8_hi(hi);
              const uint64_t fp8_uint64 = (uint64_t(fp8_lo.__x)) | (uint64_t(fp8_hi.__x) << 32);

              // Write 8 FP8 bytes (uint64) to remote, replacing
              // the BF16 16-byte write.
              const auto dst_token =
                  buffer.combine_token_buffer.get_rank_buffer(dst_topk_idx).get_data_buffer(dst_token_idx);
              const auto dst_ptr = math::advance_ptr<uint64_t>(
                  dst_token.get_base_ptr(),
                  n_idx * static_cast<uint32_t>(sizeof(uint8_t)) +
                      (lane_idx % 16) * static_cast<uint32_t>(sizeof(uint64_t)));
              *sym_buffer.map(dst_ptr, dst_rank_idx) = fp8_uint64;

              // 1 SF byte per row tile, written by lane 0 of the 16-lane group.
              if ((lane_idx & 15u) == 0) {
                const auto sf_token =
                    buffer.combine_sf_buffer.get_rank_buffer(dst_topk_idx).get_data_buffer(dst_token_idx);
                const auto sf_ptr = math::advance_ptr<uint8_t>(
                    sf_token.get_base_ptr(), n_block_idx * static_cast<uint32_t>(sizeof(uint8_t)));
                *sym_buffer.map(sf_ptr, dst_rank_idx) = sf_byte;
              }
            } else {
              // Default BF16 path (16 bytes/lane = 8 BF16).
              const auto dst_token =
                  buffer.combine_token_buffer.get_rank_buffer(dst_topk_idx).get_data_buffer(dst_token_idx);
              const auto dst_ptr = math::advance_ptr<float4>(
                  dst_token.get_base_ptr(),
                  n_idx * static_cast<uint32_t>(sizeof(nv_bfloat16)) +
                      (lane_idx % 16) * static_cast<uint32_t>(sizeof(float4)));
              *sym_buffer.map(dst_ptr, dst_rank_idx) = packed;

              // Squares the values just stored, so the norm sees what the
              // combine would have read back.
              if constexpr (kFusedPostNormPartials) {
                if (not task_info.is_shared()) {
                  const uint32_t elem_base = n_idx + (lane_idx % 16) * 8;
                  const auto bf_pairs = reinterpret_cast<const nv_bfloat162*>(&packed);
                  float partial = 0.0f;
#pragma unroll
                  for (uint32_t q = 0; q < 4; ++q) {
                    const float2 vf = __bfloat1622float2(bf_pairs[q]);
                    float a = vf.x, b = vf.y;
                    // Weight-first normalizes `w * x`
                    if constexpr (kPostNormHasWeight and kPostNormWeightFirst) {
                      a *= __ldg(post_expert_norm_weight + elem_base + q * 2 + 0);
                      b *= __ldg(post_expert_norm_weight + elem_base + q * 2 + 1);
                    }
                    partial = __fmaf_rn(a, a, partial);
                    partial = __fmaf_rn(b, b, partial);
                  }
                  // 16-lane mask: the `valid_m` break can retire the other half-warp
                  const uint32_t row_mask = 0x0000ffffu << (16u * (lane_idx / 16));
#pragma unroll
                  for (uint32_t d = 1; d < 16; d <<= 1)
                    partial += __shfl_xor_sync(row_mask, partial, d);
                  if ((lane_idx & 15u) == 0) {
                    const auto sum_sq_ptr = workspace.get_post_norm_sum_sq_ptr(dst_token_idx, dst_topk_idx);
                    if constexpr (kNumRanks == 1) {
                      atomicAdd(sum_sq_ptr, partial);
                    } else {
                      // System scope: the accumulator is in a peer's workspace
                      ptx::red_add_sys(sym_buffer.map(sum_sq_ptr, dst_rank_idx), partial);
                    }
                  }
                }
              }
            }
          }
        }

        // Ensure the next epilogue safe to use shared memory
        ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
      }
    }

    // Deallocate tensor memory
    // NOTES: must be called by the same logical warp ID on both CTAs
    if (epilogue_warp_idx == 0) Allocator().free(tmem_base, kNumTmemCols);

    // Combine: reduce top-k results and write back
    // NOTES: reuse shared memory from start up to the barriers
    constexpr uint32_t kNumHiddenBytes = kHidden * sizeof(nv_bfloat16);
    constexpr uint32_t kNumElemsPerUint4 = sizeof(uint4) / sizeof(nv_bfloat162);

    // 3 slots of chunk is needed: 2 load stages and 1 store
    constexpr uint32_t kNumChunkSlots = 3;
    constexpr uint32_t kNumMaxRegistersForBuffer = 64;

    // 1, 2, or 4 chunks based on alignment (512 elems for FP8 combine, 256 for BF16),
    // SMEM, and register budgets (avoids local-memory spills at H=8192).
    constexpr uint32_t kCombineChunkAlignElems = kUseFp8Combine ? 512u : 256u;
    constexpr bool kCombineChunk1Valid =
        (kHidden % kCombineChunkAlignElems == 0) and
        (kNumChunkSlots * kNumEpilogueWarps * kNumHiddenBytes <= kNumReusableSmemBytes);
    constexpr bool kCombineChunk2Valid =
        (kHidden % 2 == 0) and ((kHidden / 2) % kCombineChunkAlignElems == 0) and
        (kNumChunkSlots * kNumEpilogueWarps * (kNumHiddenBytes / 2) <= kNumReusableSmemBytes);
    constexpr bool kCombineChunk4Valid =
        (kHidden % 4 == 0) and ((kHidden / 4) % kCombineChunkAlignElems == 0) and
        (kNumChunkSlots * kNumEpilogueWarps * (kNumHiddenBytes / 4) <= kNumReusableSmemBytes);
    constexpr uint32_t kNumChunks = (kCombineChunk1Valid and kHidden <= 32 * kNumMaxRegistersForBuffer)         ? 1u
                                    : (kCombineChunk2Valid and (kHidden / 2) <= 32 * kNumMaxRegistersForBuffer) ? 2u
                                    : kCombineChunk4Valid                                                       ? 4u
                                    : kCombineChunk2Valid                                                       ? 2u
                                    : kCombineChunk1Valid                                                       ? 1u
                                                                                                                : 0u;
    DG_STATIC_ASSERT(kNumChunks > 0, "No valid combine chunk count (1, 2, or 4) satisfies alignment and SMEM budget");
    constexpr uint32_t kSafeNumChunks = kNumChunks > 0 ? kNumChunks : 1u;
    constexpr uint32_t kNumChunkBytes = kNumHiddenBytes / kSafeNumChunks;
    constexpr uint32_t kNumChunkUint4 = kNumChunkBytes / sizeof(uint4);
    constexpr uint32_t kNumUint4PerLane = kNumChunkUint4 / 32;
    DG_STATIC_ASSERT(kHidden % kSafeNumChunks == 0, "Hidden must be divisible by number of chunks");
    DG_STATIC_ASSERT(
        kNumChunkSlots * kNumEpilogueWarps * kNumHiddenBytes / kSafeNumChunks <= kNumReusableSmemBytes,
        "Hidden is too large");
    DG_STATIC_ASSERT(kNumChunkBytes % 16 == 0, "Combine chunk must be TMA-aligned (16 bytes)");
    DG_STATIC_ASSERT(kNumChunkBytes % sizeof(uint4) == 0, "Combine chunk must be divisible by 16 bytes");
    DG_STATIC_ASSERT(
        kNumChunkUint4 % 32 == 0, "Combine chunk must be a multiple of 32 16-byte elements (one per lane)");
    DG_STATIC_ASSERT(kNumTopk + (kNumSharedExperts > 0 ? 1u : 0u) <= 32u, "Top-k + shared must fit in a single warp");

    constexpr uint32_t kNumElemsPerLoadUint4 = kUseFp8Combine ? 16u : 8u;
    constexpr uint32_t kNumRowLoadBytes = kUseFp8Combine ? kNumHiddenBytes / 2 : kNumHiddenBytes;
    constexpr uint32_t kNumRowLoadUint4PerLane = kNumRowLoadBytes / sizeof(uint4) / 32;
    DG_STATIC_ASSERT(
        not kWithPostExpertNorm or kNumRowLoadUint4PerLane * 32 * sizeof(uint4) == kNumRowLoadBytes,
        "Hidden is not a whole number of 16-byte vectors per lane");

    // Verify combined shared memory budget at runtime
    DG_DEVICE_ASSERT(kNumChunkSlots * kNumEpilogueWarps * kNumChunkBytes <= kNumReusableSmemBytes);

    // Per-warp buffer: 2 stage load buffers + 1 store buffer
    const auto combine_load_buffer = utils::PatternVisitor([&](const uint32_t& i) {
      return math::advance_ptr<uint4>(smem_buffer, (epilogue_warp_idx + i * kNumEpilogueWarps) * kNumChunkBytes);
    });
    const auto combine_store_buffer =
        math::advance_ptr<uint4>(smem_buffer, (epilogue_warp_idx + kNumEpilogueWarps * 2) * kNumChunkBytes);

    // Per-warp barriers
    auto combine_load_barriers = utils::PatternVisitor(
        [&](const uint32_t& i) { return &shared_storage.combine_barriers[i + epilogue_warp_idx * 2]; });

    uint32_t combine_phase = 0;
    uint32_t load_stage_idx = 0;

    // Peers' grid indices for tagging their combine readiness; the load overlaps with the grid sync
    DG_STATIC_ASSERT(kNumRanks <= kNumEpilogueThreads, "Insufficient threads for combine readiness");
    uint64_t peer_grid_idx = 0;
    if (sm_idx == 0 and epilogue_thread_idx < kNumRanks)
      peer_grid_idx = *workspace.get_peer_grid_idx_ptr(epilogue_thread_idx);

    // All local L2 writes are done after this grid sync
    comm::grid_sync<kNumSMs, kEpilogueGridSyncIndex>(workspace, sm_idx, epilogue_thread_idx, [&]() {
      ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
    });

    // Notify remote ranks; ordered before the cleanup barrier by the dispatch/epilogue sync below
    if (sm_idx == 0 and epilogue_thread_idx < kNumRanks)
      ptx::st_rel_sys(
          sym_buffer.map(workspace.get_combine_ready_grid_idx_ptr(sym_buffer.rank_idx), epilogue_thread_idx),
          peer_grid_idx);

    // Barrier with dispatch warps, so that they can do clean workspace
    ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

    // Iterate over all token chunks, 1 token 1 topk latency: ~3 us
    const auto grid_idx = ptx::get_grid_idx() + 1;
    for (uint32_t token_chunk_idx = epilogue_warp_idx * kNumSMs + sm_idx; token_chunk_idx < num_tokens * kSafeNumChunks;
         token_chunk_idx += kNumSMs * kNumEpilogueWarps) {
      const uint32_t token_idx = token_chunk_idx / kSafeNumChunks;
      const uint32_t chunk_idx = token_chunk_idx % kSafeNumChunks;

      // Read top-k slot indices: each lane reads one slot, then broadcast via exchange
      const int stored_topk_slot_idx =
          lane_idx < kNumTopk
              ? static_cast<int>(buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[token_idx * kNumTopk + lane_idx])
              : (kNumSharedExperts > 0 and lane_idx == kNumTopk ? static_cast<int>(kNumTopk) : -1);
      const uint32_t total_mask = __ballot_sync(0xffffffff, stored_topk_slot_idx >= 0);

      // Wait for the ranks of the selected experts to finish their L2 writes
      const bool is_routed = lane_idx < kNumTopk and stored_topk_slot_idx >= 0;
      const auto peer_ready_ptr = workspace.get_combine_ready_grid_idx_ptr(
          is_routed ? static_cast<uint32_t>(stored_topk_slot_idx) / kNumExpertsPerRank : 0);
      // Without the post-expert norm, each slot waits for its own rank right before its load
      constexpr bool kWaitPerSlot = not kWithPostExpertNorm;
      const auto print_peers_timeout = [&]() {
        printf("DeepGEMM combine peers timeout: rank=%u, token=%u\n", sym_buffer.rank_idx, token_idx);
      };
      bool is_lane_ready = not is_routed;
      const auto wait_slot_ready = [&](const uint32_t& slot_idx) {
        comm::wait_until(
            [&]() {
              if (__ballot_sync(0xffffffff, is_lane_ready) >> slot_idx & 1) return true;
              if (not is_lane_ready) is_lane_ready = ptx::ld_acq_sys(peer_ready_ptr) == grid_idx;
              return (__ballot_sync(0xffffffff, is_lane_ready) >> slot_idx & 1) != 0;
            },
            print_peers_timeout);
      };
      if constexpr (not kWaitPerSlot) {
        comm::wait_until(
            [&]() { return __all_sync(0xffffffff, not is_routed or ptx::ld_acq_sys(peer_ready_ptr) == grid_idx); },
            print_peers_timeout);
      }

      // The RMS spans the full hidden dim, of which the L2 epilogue holds only
      // `BLOCK_N`, so it lands here -- and so must the top-k weight, which the
      // scale-invariant norm would otherwise erase.
      float slot_norm_scale = 1.0f;
      if constexpr (kFusedPostNormPartials) {
        // Lane `s` reads slot `s`'s total, already accumulated by the L2 tiles.
        const float my_topk_weight =
            lane_idx < kNumTopk
                ? __ldg(buffer.input_topk_weights_buffer.get_base_ptr<float>() + token_idx * kNumTopk + lane_idx)
                : 0.0f;
        // Not `__ldg`: peers write this over NVLink, the read-only path is not coherent
        float sum_sq = 0.0f;
        if (lane_idx < kNumTopk and (total_mask >> lane_idx & 1))
          sum_sq = *workspace.get_post_norm_sum_sq_ptr(token_idx, lane_idx);
        const float inv_rms = rsqrtf(sum_sq / static_cast<float>(kHidden) + post_norm_eps);
        slot_norm_scale = my_topk_weight * inv_rms;
        __syncwarp();
      } else if constexpr (kWithPostExpertNorm) {
        const float my_topk_weight =
            lane_idx < kNumTopk
                ? __ldg(buffer.input_topk_weights_buffer.get_base_ptr<float>() + token_idx * kNumTopk + lane_idx)
                : 0.0f;
#pragma unroll 1
        for (uint32_t slot_idx = 0; slot_idx < kNumTopk; ++slot_idx) {
          // Warp-uniform: `total_mask` is a ballot result
          if (not(total_mask >> slot_idx & 1)) continue;
          const auto row_ptr =
              buffer.combine_token_buffer.get_rank_buffer(slot_idx).get_data_buffer(token_idx).get_base_ptr<uint4>();
          const uint8_t* sf_row_ptr = nullptr;
          if constexpr (kUseFp8Combine)
            sf_row_ptr =
                buffer.combine_sf_buffer.get_rank_buffer(slot_idx).get_data_buffer(token_idx).get_base_ptr<uint8_t>();

          float sum_sq = 0.0f;
#pragma unroll 4
          for (uint32_t j = 0; j < kNumRowLoadUint4PerLane; ++j) {
            const uint32_t elem_idx = (j * 32 + lane_idx) * kNumElemsPerLoadUint4;
            const uint4 raw = __ldg(row_ptr + j * 32 + lane_idx);
            float values[kNumElemsPerLoadUint4];
            if constexpr (kUseFp8Combine) {
              const auto bytes = reinterpret_cast<const __nv_fp8_e4m3*>(&raw);
#pragma unroll
              for (uint32_t k = 0; k < kNumElemsPerLoadUint4; ++k)
                values[k] = static_cast<float>(bytes[k]);
            } else {
              const auto bf16_values = reinterpret_cast<const nv_bfloat162*>(&raw);
#pragma unroll
              for (uint32_t k = 0; k < kNumElemsPerLoadUint4 / 2; ++k) {
                const float2 pair = __bfloat1622float2(bf16_values[k]);
                values[k * 2 + 0] = pair.x;
                values[k * 2 + 1] = pair.y;
              }
            }

            float partial = 0.0f;
#pragma unroll
            for (uint32_t k = 0; k < kNumElemsPerLoadUint4; ++k) {
              float value = values[k];
              // Weight-first normalizes `w * x`, so `w` is inside the RMS
              if constexpr (kPostNormHasWeight and kPostNormWeightFirst)
                value *= __ldg(post_expert_norm_weight + elem_idx + k);
              partial = __fmaf_rn(value, value, partial);
            }
            if constexpr (kUseFp8Combine) {
              // All 16 elements share one SF, so it factors out of the square
              const float sf = math::fast_pow2(static_cast<int>(__ldg(sf_row_ptr + elem_idx / kCombineGranK)) - 127);
              partial *= sf * sf;
            }
            sum_sq += partial;
          }

          const float inv_rms = rsqrtf(math::warp_reduce_sum(sum_sq) / static_cast<float>(kHidden) + post_norm_eps);
          if (lane_idx == slot_idx) slot_norm_scale = my_topk_weight * inv_rms;
        }
      }

      // Stream B: FP8 path loads kNumChunkBytes / 2 per slot (FP8 = 1 byte/elem)
      // and reads a per-(slot, token, n_block) UE8M0 SF byte to dequant
      // on the fly. Output is BF16 either way → store byte count is
      // kNumChunkBytes regardless.
      constexpr uint32_t kNumLoadBytesPerChunk = kUseFp8Combine ? (kNumChunkBytes / 2) : kNumChunkBytes;
      constexpr uint32_t kNumLoadUint4PerLane = kUseFp8Combine ? (kNumUint4PerLane / 2) : kNumUint4PerLane;
      DG_STATIC_ASSERT(
          not kUseFp8Combine or (kNumUint4PerLane % 2 == 0 and kNumLoadUint4PerLane * 2 == kNumUint4PerLane),
          "FP8 combine requires an even BF16 uint4 count per lane (kHidden / kNumChunks divisible by 512)");
      // Per-uint4 load: BF16 → 8 BF16 = 4 float2 pairs.
      //                 FP8  → 16 FP8 = 8 float2 pairs (dequant'd).
      constexpr uint32_t kNumF32PairsPerLoadUint4 = kUseFp8Combine ? 8u : 4u;
      // Per-element offset in the chunk for SF lookup:
      //   sf_idx = (chunk * kNumLoadElemsPerChunk + elem_in_chunk) / 128
      constexpr uint32_t kNumLoadElemsPerChunk = kHidden / kSafeNumChunks;

      // Process the chunk assigned by the upstream token-chunk scheduler.
      {
        const uint32_t chunk = chunk_idx;
        const uint32_t chunk_byte_offset = chunk * kNumLoadBytesPerChunk;

        // Move mask and load
        uint32_t mask = total_mask;
        const auto move_mask_and_load = [&](const uint32_t& i) -> int {
          if (mask) {
            // Shared slot goes first, then routed slots in top-k order
            const uint32_t slot_idx = (mask >> kNumTopk) ? kNumTopk : __ffs(mask) - 1;
            mask ^= 1 << slot_idx;
            if constexpr (kWaitPerSlot) wait_slot_ready(slot_idx);

            // Load FP8 / BF16 chunk
            if (cute::elect_one_sync()) {
              const auto src_ptr = math::advance_ptr<uint8_t>(
                  buffer.combine_token_buffer.get_rank_buffer(slot_idx).get_data_buffer(token_idx).get_base_ptr(),
                  chunk_byte_offset);
              ptx::tma_load_1d(combine_load_buffer[i], src_ptr, combine_load_barriers[i], kNumLoadBytesPerChunk);
              ptx::mbarrier_arrive_and_set_tx(combine_load_barriers[i], kNumLoadBytesPerChunk);
            }
            __syncwarp();
            return static_cast<int>(slot_idx);
          }
          return -1;
        };

        // Load the first selection
        int active_slot = move_mask_and_load(load_stage_idx);

        // Accumulate all top-k contributions for this chunk in float registers
        float2 reduced[kNumUint4PerLane * kNumElemsPerUint4] = {};
        while (active_slot >= 0) {
          // Prefetch next top-k into the buffer while current is being accumulated.
          int next_slot = move_mask_and_load(load_stage_idx ^ 1);

          // Wait for current slot's load.
          combine_load_barriers[load_stage_idx]->wait(combine_phase);

          float slot_scale = 1.0f;
          if constexpr (kWithPostExpertNorm)
            slot_scale = __shfl_sync(0xffffffff, slot_norm_scale, static_cast<uint32_t>(active_slot));
          const float* expert_norm_w = nullptr;
          if constexpr (kPostNormPerExpert) {
            const int active_expert_id =
                __shfl_sync(0xffffffff, stored_topk_slot_idx, static_cast<uint32_t>(active_slot));
            expert_norm_w = post_expert_norm_weight + static_cast<size_t>(active_expert_id) * kHidden;
          }

          if constexpr (kUseFp8Combine) {
            // Per-slot SF base for this token.
            const uint8_t* sf_token_ptr = buffer.combine_sf_buffer.get_rank_buffer(static_cast<uint32_t>(active_slot))
                                              .get_data_buffer(token_idx)
                                              .get_base_ptr<uint8_t>();
#pragma unroll
            for (uint32_t j = 0; j < kNumLoadUint4PerLane; ++j) {
              const auto uint4_values = combine_load_buffer[load_stage_idx][j * 32 + lane_idx];
              // SF for the 16 elements at offset (chunk_elem_offset + (j*32 + lane)*16);
              // since 16 < 128, all 16 elements share a single SF byte.
              const uint32_t sf_idx = (chunk * kNumLoadElemsPerChunk + (j * 32 + lane_idx) * 16) / kCombineGranK;
              const uint8_t sf_byte = __ldg(sf_token_ptr + sf_idx);
              float sf = math::fast_pow2(static_cast<int>(sf_byte) - 127);
              if constexpr (kWithPostExpertNorm) sf *= slot_scale;
              const uint32_t* w = reinterpret_cast<const uint32_t*>(&uint4_values);
#pragma unroll
              for (uint32_t l = 0; l < 4; ++l) {
                // Each uint32 = 4 FP8 = 2 FP8x2 — convert via FP16 intermediate.
                uint32_t f16_lo, f16_hi;
                asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16_lo) : "h"(uint16_t(w[l] & 0xFFFFu)));
                asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16_hi) : "h"(uint16_t(w[l] >> 16)));
                float vlx, vly, vhx, vhy;
                asm volatile("cvt.f32.f16 %0, %1;" : "=f"(vlx) : "h"(uint16_t(f16_lo & 0xFFFFu)));
                asm volatile("cvt.f32.f16 %0, %1;" : "=f"(vly) : "h"(uint16_t(f16_lo >> 16)));
                asm volatile("cvt.f32.f16 %0, %1;" : "=f"(vhx) : "h"(uint16_t(f16_hi & 0xFFFFu)));
                asm volatile("cvt.f32.f16 %0, %1;" : "=f"(vhy) : "h"(uint16_t(f16_hi >> 16)));
                auto& acc_lo = reduced[j * kNumF32PairsPerLoadUint4 + l * 2 + 0];
                auto& acc_hi = reduced[j * kNumF32PairsPerLoadUint4 + l * 2 + 1];
                if constexpr (kPostNormPerExpert) {
                  const uint32_t base_elem_idx = chunk * kNumLoadElemsPerChunk + (j * 32 + lane_idx) * 16 + l * 4;
                  const float2 w_lo = __ldg(reinterpret_cast<const float2*>(expert_norm_w + base_elem_idx));
                  const float2 w_hi = __ldg(reinterpret_cast<const float2*>(expert_norm_w + base_elem_idx + 2));
                  acc_lo.x = __fmaf_rn(vlx * w_lo.x, sf, acc_lo.x);
                  acc_lo.y = __fmaf_rn(vly * w_lo.y, sf, acc_lo.y);
                  acc_hi.x = __fmaf_rn(vhx * w_hi.x, sf, acc_hi.x);
                  acc_hi.y = __fmaf_rn(vhy * w_hi.y, sf, acc_hi.y);
                } else {
                  acc_lo.x = __fmaf_rn(vlx, sf, acc_lo.x);
                  acc_lo.y = __fmaf_rn(vly, sf, acc_lo.y);
                  acc_hi.x = __fmaf_rn(vhx, sf, acc_hi.x);
                  acc_hi.y = __fmaf_rn(vhy, sf, acc_hi.y);
                }
              }
            }
          } else {
#pragma unroll
            for (uint32_t j = 0; j < kNumUint4PerLane; ++j) {
              const auto uint4_values = combine_load_buffer[load_stage_idx][j * 32 + lane_idx];
              const auto bf16_values = reinterpret_cast<const nv_bfloat162*>(&uint4_values);
#pragma unroll
              for (uint32_t l = 0; l < kNumElemsPerUint4; ++l) {
                auto& acc = reduced[j * kNumElemsPerUint4 + l];
                if constexpr (kWithPostExpertNorm) {
                  const float2 pair = __bfloat1622float2(bf16_values[l]);
                  if constexpr (kPostNormPerExpert) {
                    const uint32_t base_elem_idx =
                        chunk * kNumLoadElemsPerChunk + (j * 32 + lane_idx) * kNumElemsPerLoadUint4;
                    const float2 w_pair = __ldg(reinterpret_cast<const float2*>(expert_norm_w + base_elem_idx + l * 2));
                    acc.x = __fmaf_rn(pair.x * w_pair.x, slot_scale, acc.x);
                    acc.y = __fmaf_rn(pair.y * w_pair.y, slot_scale, acc.y);
                  } else {
                    acc.x = __fmaf_rn(pair.x, slot_scale, acc.x);
                    acc.y = __fmaf_rn(pair.y, slot_scale, acc.y);
                  }
                } else {
                  ptx::accumulate(acc, bf16_values[l]);
                }
              }
            }
          }
          cutlass::arch::fence_view_async_shared();
          combine_phase ^= load_stage_idx;
          load_stage_idx ^= 1;
          active_slot = next_slot;
        }

        // Shared 1D norm weight applies after summing across active slots.
        if constexpr (kPostNormHasWeight and not kPostNormPerExpert) {
#pragma unroll
          for (uint32_t j = 0; j < kNumLoadUint4PerLane; ++j) {
            const uint32_t base_elem_idx = chunk * kNumLoadElemsPerChunk + (j * 32 + lane_idx) * kNumElemsPerLoadUint4;
#pragma unroll
            for (uint32_t l = 0; l < kNumF32PairsPerLoadUint4; ++l) {
              auto& acc = reduced[j * kNumF32PairsPerLoadUint4 + l];
              acc = __fmul2_rn(
                  acc, __ldg(reinterpret_cast<const float2*>(post_expert_norm_weight + base_elem_idx + l * 2)));
            }
          }
        }

        // Cast & write to smem store-buffer.
        // BF16 path: kNumUint4PerLane stores, mapping accumulator[j*4+l] → store-uint4 j.
        // FP8 path: kNumLoadUint4PerLane * 2 stores, mapping accumulator[j*8+l] → store-uint4 (j*2 + (l/4)).
        if constexpr (kUseFp8Combine) {
#pragma unroll
          for (uint32_t j = 0; j < kNumLoadUint4PerLane; ++j) {
            // Lower BF16 uint4 (8 elements: pairs 0..3 of this input uint4).
            uint4 lo, hi;
            auto lo_bf = reinterpret_cast<nv_bfloat162*>(&lo);
            auto hi_bf = reinterpret_cast<nv_bfloat162*>(&hi);
#pragma unroll
            for (uint32_t l = 0; l < 4; ++l) {
              lo_bf[l] = __float22bfloat162_rn(reduced[j * kNumF32PairsPerLoadUint4 + l]);
              hi_bf[l] = __float22bfloat162_rn(reduced[j * kNumF32PairsPerLoadUint4 + 4 + l]);
            }
            if (j == 0) {
              ptx::tma_store_wait<0>();
              __syncwarp();
            }
            // Layout: each input uint4 j (16 elements) → 2 BF16 uint4 at
            //   indices (j * 32 + lane_idx) * 2 + {0, 1}.
            ptx::st_shared(combine_store_buffer + (j * 32 + lane_idx) * 2 + 0, lo.x, lo.y, lo.z, lo.w);
            ptx::st_shared(combine_store_buffer + (j * 32 + lane_idx) * 2 + 1, hi.x, hi.y, hi.z, hi.w);
          }
        } else {
#pragma unroll
          for (uint32_t j = 0; j < kNumUint4PerLane; ++j) {
            uint4 casted;
            auto casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
#pragma unroll
            for (uint32_t l = 0; l < kNumElemsPerUint4; ++l)
              casted_bf16[l] = __float22bfloat162_rn(reduced[j * kNumElemsPerUint4 + l]);
            if (j == 0) {
              ptx::tma_store_wait<0>();
              __syncwarp();
            }
            ptx::st_shared(combine_store_buffer + j * 32 + lane_idx, casted.x, casted.y, casted.z, casted.w);
          }
        }
        __syncwarp();

        // Broadcast: every rank's gathered `y` (in the symmetric buffer) gets this row at
        // `rank_idx * num_tokens + token_idx`, written over NVLink
        if constexpr (kBroadcastY) {
          const auto dst_ptr = math::advance_ptr<uint4>(
              y,
              (static_cast<uint64_t>(sym_buffer.rank_idx) * num_tokens + token_idx) * kNumHiddenBytes +
                  chunk * kNumChunkBytes);
#pragma unroll
          for (uint32_t j = lane_idx; j < kNumChunkUint4; j += 32) {
            const auto value = ptx::ld_shared(combine_store_buffer + j);
#pragma unroll
            for (uint32_t r = 0; r < kNumRanks; ++r)
              *sym_buffer.map(dst_ptr + j, (sym_buffer.rank_idx + r) % kNumRanks) = value;
          }
          __syncwarp();
        } else if (cute::elect_one_sync()) {
          cute::tma_store_fence();
          ptx::tma_store_1d(
              math::advance_ptr(y, static_cast<uint64_t>(token_idx) * kNumHiddenBytes + chunk * kNumChunkBytes),
              combine_store_buffer,
              kNumChunkBytes);
          cute::tma_store_arrive();
        }
        __syncwarp();
      }
    }

    if constexpr (kBroadcastY) {
      // All this rank's broadcast rows are written after the fence and grid sync; then tag every peer
      // and wait until every peer has tagged this rank, so `y` is complete when the kernel finishes
      __threadfence_system();
      comm::grid_sync<kNumSMs, kEpilogueGridSyncIndex>(workspace, sm_idx, epilogue_thread_idx, [&]() {
        ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
      });
      if (sm_idx == 0 and epilogue_thread_idx < kNumRanks) {
        ptx::st_rel_sys(
            sym_buffer.map(workspace.get_output_ready_grid_idx_ptr(sym_buffer.rank_idx), epilogue_thread_idx),
            peer_grid_idx);
        const auto ready_ptr = workspace.get_output_ready_grid_idx_ptr(epilogue_thread_idx);
        comm::wait_until(
            [&]() { return ptx::ld_acq_sys(ready_ptr) == grid_idx; },
            [&]() {
              printf("DeepGEMM broadcast output timeout: rank=%u, peer=%u\n", sym_buffer.rank_idx, epilogue_thread_idx);
            });
      }
    }
  }
#else
  if (blockIdx.x == 0 and threadIdx.x == 0) DG_DEVICE_ASSERT(false and "This kernel only support sm_100f");
#endif
}

// ---- SGLang tvm::ffi host launcher ----------------------------------------------------------------

namespace host_detail {

inline CUtensorMapSwizzle to_tma_swizzle(uint32_t swizzle_bytes) {
  switch (swizzle_bytes) {
    case 0:
    case 16:
      return CU_TENSOR_MAP_SWIZZLE_NONE;
    case 32:
      return CU_TENSOR_MAP_SWIZZLE_32B;
    case 64:
      return CU_TENSOR_MAP_SWIZZLE_64B;
    case 128:
      return CU_TENSOR_MAP_SWIZZLE_128B;
    default:
      CHECK_HOST(false) << "Unsupported TMA swizzle bytes: " << swizzle_bytes;
      return CU_TENSOR_MAP_SWIZZLE_NONE;
  }
}

inline CUtensorMap make_tma_2d(
    const void* base,
    CUtensorMapDataType dtype,
    uint32_t elem_size,
    uint32_t gmem_inner_dim,
    uint32_t gmem_outer_dim,
    uint32_t smem_inner_dim,
    uint32_t smem_outer_dim,
    int64_t gmem_outer_stride,
    uint32_t swizzle_bytes) {
  const uint64_t stride_bytes = static_cast<uint64_t>(gmem_outer_stride) * elem_size;
  CHECK_HOST(reinterpret_cast<std::uintptr_t>(base) % 16u == 0u) << "TMA base pointer must be 16B-aligned";
  CHECK_HOST(stride_bytes % 16u == 0u) << "TMA outer stride bytes must be 16B-aligned, got " << stride_bytes;
  if (swizzle_bytes != 0u) {
    smem_inner_dim = swizzle_bytes / elem_size;
  }
  return sglang::host::tma::make_map(
      base,
      dtype,
      {static_cast<cuuint64_t>(gmem_inner_dim), static_cast<cuuint64_t>(gmem_outer_dim)},
      {static_cast<cuuint64_t>(stride_bytes)},
      {static_cast<cuuint32_t>(smem_inner_dim), static_cast<cuuint32_t>(smem_outer_dim)},
      {.swizzle = to_tma_swizzle(swizzle_bytes)});
}

inline CUtensorMap make_tma_sf(
    const tvm::ffi::TensorView& t,
    uint32_t shape_mn,
    uint32_t shape_k,
    uint32_t block_mn,
    uint32_t num_groups,
    uint32_t smem_outer_dim,
    int64_t sf_k_stride) {
  constexpr uint32_t kGranK = 32u;
  constexpr uint32_t kElemSize = 4u;  // int32 packing 4 UE8M0 bytes
  const uint32_t aligned_mn = deep_gemm::math::align<uint32_t>(shape_mn, 16u / kElemSize);
  const int64_t gmem_outer_stride = sf_k_stride == 0 ? static_cast<int64_t>(aligned_mn) : sf_k_stride;
  CHECK_HOST(gmem_outer_stride >= static_cast<int64_t>(aligned_mn))
      << "SF outer stride " << gmem_outer_stride << " < aligned_mn " << aligned_mn;
  const uint32_t gmem_outer_dim = deep_gemm::math::constexpr_ceil_div(shape_k, kGranK * 4u) * num_groups;
  return make_tma_2d(
      t.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_INT32,
      kElemSize,
      aligned_mn,
      gmem_outer_dim,
      block_mn,
      smem_outer_dim,
      gmem_outer_stride,
      /*swizzle_bytes=*/0u);
}

template <bool kWeightIsFp4>
inline CUtensorMap
make_tma_weights_3d(const tvm::ffi::TensorView& t, uint32_t block_k, uint32_t load_block_n, uint32_t swizzle_bytes) {
  constexpr uint32_t kNumDomains = deep_gemm::kNumDeviceLocalityDomains;
  const bool localized = (t.dim() == 4);
  CHECK_HOST(t.dim() == 3 || t.dim() == 4) << "Expected 3D or localized 4D weights, got dim=" << t.dim();
  if (localized) {
    CHECK_HOST(t.size(0) == static_cast<int64_t>(kNumDomains))
        << "Expected localized dim0 == " << kNumDomains << ", got " << t.size(0);
  }
  const uint32_t num_batches = static_cast<uint32_t>(t.size(localized ? 1 : 0));
  const uint32_t n_per_domain =
      static_cast<uint32_t>(localized ? t.size(2) : t.size(1) / static_cast<int64_t>(kNumDomains));
  const uint32_t k_elems = static_cast<uint32_t>(t.size(t.dim() - 1)) * (kWeightIsFp4 ? 2u : 1u);
  const int64_t row_stride = t.stride(t.dim() - 2);
  const int64_t slice_stride = localized ? t.stride(0) : static_cast<int64_t>(n_per_domain) * row_stride;
  const int64_t batch_stride = t.stride(localized ? 1 : 0);

  // Both packed FP4 (int8) and FP8 (float8_e4m3fn) have 1-byte storage elements.
  CHECK_HOST(reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 16u == 0u)
      << "Weight TMA base pointer must be 16B-aligned";
  CHECK_HOST(row_stride % 16 == 0 && slice_stride % 16 == 0 && batch_stride % 16 == 0)
      << "Weight TMA strides must be 16B-aligned";
  if constexpr (kWeightIsFp4) {
    CHECK_HOST(k_elems % 128u == 0u) << "Packed FP4 inner dim must be a multiple of 128";
  }

  const uint32_t smem_dim_0 = swizzle_bytes != 0u ? swizzle_bytes : block_k;
  const CUtensorMapDataType dtype =
      kWeightIsFp4 ? CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B : CU_TENSOR_MAP_DATA_TYPE_UINT8;
  return sglang::host::tma::make_map(
      t.data_ptr(),
      dtype,
      {static_cast<cuuint64_t>(k_elems),
       static_cast<cuuint64_t>(n_per_domain),
       static_cast<cuuint64_t>(kNumDomains),
       static_cast<cuuint64_t>(num_batches)},
      {static_cast<cuuint64_t>(row_stride),
       static_cast<cuuint64_t>(slice_stride),
       static_cast<cuuint64_t>(batch_stride)},
      {static_cast<cuuint32_t>(smem_dim_0),
       static_cast<cuuint32_t>(load_block_n),
       static_cast<cuuint32_t>(1u),
       static_cast<cuuint32_t>(1u)},
      {.swizzle = to_tma_swizzle(swizzle_bytes)});
}

}  // namespace host_detail

template <
    uint32_t kNumMaxTokensPerRank,
    uint32_t kHidden,
    uint32_t kIntermediateHidden,
    uint32_t kNumExperts,
    uint32_t kNumTopk,
    uint32_t BLOCK_M,
    uint32_t BLOCK_N,
    uint32_t BLOCK_K,
    uint32_t STORE_BLOCK_M_L1,
    uint32_t STORE_BLOCK_M_L2,
    uint32_t SF_BLOCK_M,
    uint32_t SF_BLOCK_N,
    uint32_t kNumRingTokens,
    uint32_t kNumSFRingTokens,
    uint32_t kNumStages,
    uint32_t kSmemSize,
    uint32_t kNumBytesPerPull,
    uint32_t kNumDispatchThreads,
    uint32_t kNumNonEpilogueThreads,
    uint32_t kNumEpilogueThreads,
    uint32_t kNumSMs,
    uint32_t kNumRanks,
    bool kUseFp8Combine,
    bool kWeightIsFp4,
    bool kWithPostExpertNorm,
    bool kPostNormHasWeight,
    bool kPostNormPerExpert,
    bool kUseSimtPull,
    bool kBroadcastY>
struct ErgoMegaMoEKernel {
  using weight_dtype_t =
      std::conditional_t<kWeightIsFp4, cutlass::detail::float_e2m1_unpacksmem_t, cutlass::float_e4m3_t>;

  static constexpr uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks;
  static constexpr uint32_t kLoadBlockM = BLOCK_M / 2;
  static constexpr uint32_t kLoadBlockN = BLOCK_N;
  static constexpr uint32_t kSfSmemOuterDim = BLOCK_K / (32u * 4u);
  static constexpr uint32_t kNumThreads = kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads;

  static constexpr auto kernel_fn = sm100_fp8_fp4_relu2_mega_moe_impl<
      kNumMaxTokensPerRank,
      kHidden,
      kIntermediateHidden,
      kNumExperts,
      /*kNumSharedExperts=*/0u,
      kNumTopk,
      BLOCK_M,
      BLOCK_N,
      BLOCK_K,
      STORE_BLOCK_M_L1,
      STORE_BLOCK_M_L2,
      SF_BLOCK_M,
      SF_BLOCK_N,
      MmaKind::MXFP8FP4,
      kNumRingTokens,
      kNumSFRingTokens,
      kNumStages,
      kNumBytesPerPull,
      kNumDispatchThreads,
      kNumNonEpilogueThreads,
      kNumEpilogueThreads,
      kNumSMs,
      kNumRanks,
      /*kActivation=*/MegaMoEActivation::SwiGLU,
      /*kFastMath=*/false,
      /*kUseXScales=*/false,
      /*kWithL1Alphas=*/false,
      /*kWithL2Alphas=*/false,
      /*kWithL2ActScales=*/false,
      kUseFp8Combine,
      weight_dtype_t,
      kWithPostExpertNorm,
      /*kPostNormWeightFirst=*/false,
      kPostNormHasWeight,
      MegaMoEWeightLayout::GateUpBlock8,
      /*kUseSm107K64=*/false,
      kUseSimtPull,
      kBroadcastY,
      kPostNormPerExpert>;

  static void
  run(const tvm::ffi::TensorView y,
      const tvm::ffi::TensorView l1_weights,
      const tvm::ffi::TensorView l1_weights_sf,
      const tvm::ffi::TensorView l2_weights,
      const tvm::ffi::TensorView l2_weights_sf,
      const tvm::ffi::TensorView sym_buffer,
      const tvm::ffi::TensorView sym_buffer_ptrs,
      const tvm::ffi::TensorView l1_acts,
      const tvm::ffi::TensorView l1_acts_sf,
      const tvm::ffi::TensorView l2_acts,
      const tvm::ffi::TensorView l2_acts_sf,
      const tvm::ffi::Optional<tvm::ffi::TensorView> post_expert_norm_weight,
      const tvm::ffi::TensorView sm_locality_domains,
      const int64_t rank_idx,
      const double post_norm_eps,
      const bool enable_pdl) {
    using namespace sglang::host;

    CHECK_HOST(y.device().device_type == kDLCUDA) << "y must be on CUDA";
    CHECK_HOST(y.dim() == 2 && y.size(1) == static_cast<int64_t>(kHidden) && y.is_contiguous())
        << "y must be contiguous [num_rows, hidden]";
    CHECK_HOST(is_type<bf16_t>(y.dtype())) << "y must be bfloat16";
    CHECK_HOST(rank_idx >= 0 && rank_idx < static_cast<int64_t>(kNumRanks)) << "rank_idx out of range: " << rank_idx;

    const int64_t num_ranks_y = kBroadcastY ? static_cast<int64_t>(kNumRanks) : 1;
    CHECK_HOST(y.size(0) % num_ranks_y == 0)
        << "[rank=" << rank_idx << "] y.size(0) (" << y.size(0) << ") must be divisible by " << num_ranks_y
        << " when broadcast_y=" << kBroadcastY;
    const uint32_t num_tokens = static_cast<uint32_t>(y.size(0) / num_ranks_y);
    CHECK_HOST(num_tokens <= kNumMaxTokensPerRank) << "[rank=" << rank_idx << "] num_tokens (" << num_tokens
                                                   << ") exceeds kNumMaxTokensPerRank (" << kNumMaxTokensPerRank << ")";

    if constexpr (kBroadcastY) {
      const auto y_addr = reinterpret_cast<std::uintptr_t>(y.data_ptr());
      const auto sym_addr = reinterpret_cast<std::uintptr_t>(sym_buffer.data_ptr());
      const auto y_bytes = static_cast<std::size_t>(y.numel()) * sizeof(bf16_t);
      const auto sym_bytes = static_cast<std::size_t>(sym_buffer.numel());
      CHECK_HOST(y_addr >= sym_addr && (y_addr - sym_addr) + y_bytes <= sym_bytes)
          << "[rank=" << rank_idx << "] broadcast_y=True requires y (bytes=" << y_bytes
          << ") to reside inside sym_buffer (bytes=" << sym_bytes << ")";
    }

    TensorMatcher({static_cast<int64_t>(kNumRanks)})
        .with_dtype<int64_t>()
        .with_device<kDLCPU>()
        .verify(sym_buffer_ptrs);
    TensorMatcher({static_cast<int64_t>(kNumRingTokens), static_cast<int64_t>(kHidden)})
        .with_dtype<fp8_e4m3_t, int8_t>()
        .with_device<kDLCUDA>()
        .verify(l1_acts);
    TensorMatcher({static_cast<int64_t>(kNumSFRingTokens), static_cast<int64_t>(kHidden / 128u)})
        .with_strides({1, -1})
        .with_dtype<int32_t>()
        .with_device<kDLCUDA>()
        .verify(l1_acts_sf);
    TensorMatcher({static_cast<int64_t>(kNumRingTokens), static_cast<int64_t>(kIntermediateHidden)})
        .with_dtype<fp8_e4m3_t, int8_t>()
        .with_device<kDLCUDA>()
        .verify(l2_acts);
    TensorMatcher({static_cast<int64_t>(kNumSFRingTokens), static_cast<int64_t>(kIntermediateHidden / 128u)})
        .with_strides({1, -1})
        .with_dtype<int32_t>()
        .with_device<kDLCUDA>()
        .verify(l2_acts_sf);
    CHECK_HOST(sm_locality_domains.device().device_type == kDLCUDA && is_type<uint8_t>(sm_locality_domains.dtype()))
        << "[rank=" << rank_idx << "] sm_locality_domains must be a CUDA uint8 tensor; got device_type="
        << sm_locality_domains.device().device_type;

    if constexpr (kWeightIsFp4) {
      CHECK_HOST(is_type<int8_t>(l1_weights.dtype()) && is_type<int8_t>(l2_weights.dtype()))
          << "[rank=" << rank_idx << "] FP4 weights must be packed int8";
    } else {
      CHECK_HOST(is_type<fp8_e4m3_t>(l1_weights.dtype()) && is_type<fp8_e4m3_t>(l2_weights.dtype()))
          << "[rank=" << rank_idx << "] FP8 weights must be float8_e4m3fn";
    }
    CHECK_HOST(l1_weights.dim() == l2_weights.dim())
        << "[rank=" << rank_idx << "] l1_weights.dim() (" << l1_weights.dim() << ") != l2_weights.dim() ("
        << l2_weights.dim() << ")";
    CHECK_HOST(
        l1_weights_sf.dim() == 3 && is_type<int32_t>(l1_weights_sf.dtype()) &&
        l1_weights_sf.size(0) == static_cast<int64_t>(kNumExpertsPerRank) &&
        l1_weights_sf.size(1) == static_cast<int64_t>(kIntermediateHidden) && l1_weights_sf.stride(1) == 1)
        << "[rank=" << rank_idx << "] Invalid l1_weights_sf layout: expected 3D int32 [" << kNumExpertsPerRank << ", "
        << kIntermediateHidden << ", *] with stride(1)=1; got dim=" << l1_weights_sf.dim() << ", shape=["
        << (l1_weights_sf.dim() > 0 ? l1_weights_sf.size(0) : -1) << ", "
        << (l1_weights_sf.dim() > 1 ? l1_weights_sf.size(1) : -1) << ", "
        << (l1_weights_sf.dim() > 2 ? l1_weights_sf.size(2) : -1)
        << "], stride(1)=" << (l1_weights_sf.dim() > 1 ? l1_weights_sf.stride(1) : -1);
    CHECK_HOST(
        l2_weights_sf.dim() == 3 && is_type<int32_t>(l2_weights_sf.dtype()) &&
        l2_weights_sf.size(0) == static_cast<int64_t>(kNumExpertsPerRank) &&
        l2_weights_sf.size(1) == static_cast<int64_t>(kHidden) && l2_weights_sf.stride(1) == 1)
        << "[rank=" << rank_idx << "] Invalid l2_weights_sf layout: expected 3D int32 [" << kNumExpertsPerRank << ", "
        << kHidden << ", *] with stride(1)=1; got dim=" << l2_weights_sf.dim() << ", shape=["
        << (l2_weights_sf.dim() > 0 ? l2_weights_sf.size(0) : -1) << ", "
        << (l2_weights_sf.dim() > 1 ? l2_weights_sf.size(1) : -1) << ", "
        << (l2_weights_sf.dim() > 2 ? l2_weights_sf.size(2) : -1)
        << "], stride(1)=" << (l2_weights_sf.dim() > 1 ? l2_weights_sf.stride(1) : -1);

    const float* post_norm_w_ptr = nullptr;
    if constexpr (kPostNormHasWeight) {
      CHECK_HOST(post_expert_norm_weight.has_value())
          << "[rank=" << rank_idx << "] post_expert_norm_weight is required";
      const auto& w = post_expert_norm_weight.value();
      CHECK_HOST(w.device().device_type == kDLCUDA && is_type<float>(w.dtype()) && w.is_contiguous())
          << "[rank=" << rank_idx << "] post_expert_norm_weight must be contiguous CUDA float32";
      if constexpr (kPostNormPerExpert) {
        CHECK_HOST(
            w.dim() == 2 && w.size(0) == static_cast<int64_t>(kNumExperts) &&
            w.size(1) == static_cast<int64_t>(kHidden))
            << "[rank=" << rank_idx << "] Expected 2D per-expert post_expert_norm_weight [" << kNumExperts << ", "
            << kHidden << "]; got dim=" << w.dim() << ", shape=[" << (w.dim() > 0 ? w.size(0) : -1) << ", "
            << (w.dim() > 1 ? w.size(1) : -1) << "]";
      } else {
        CHECK_HOST(w.dim() == 1 && w.size(0) == static_cast<int64_t>(kHidden))
            << "[rank=" << rank_idx << "] Expected 1D shared post_expert_norm_weight [" << kHidden
            << "]; got dim=" << w.dim() << ", size(0)=" << (w.dim() > 0 ? w.size(0) : -1);
      }
      post_norm_w_ptr = static_cast<const float*>(w.data_ptr());
    }

    const auto* ptrs_raw = static_cast<const int64_t*>(sym_buffer_ptrs.data_ptr());
    std::vector<int64_t> ptrs_vec(ptrs_raw, ptrs_raw + kNumRanks);
    const auto sym_buf = layout::SymBuffer<kNumRanks>(ptrs_vec, static_cast<uint32_t>(rank_idx));

    const auto tensor_map_l1_acts = host_detail::make_tma_2d(
        l1_acts.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        1u,
        kHidden,
        kNumRingTokens,
        BLOCK_K,
        kLoadBlockM,
        l1_acts.stride(0),
        128u);
    const auto tensor_map_l1_acts_sf = host_detail::make_tma_sf(
        l1_acts_sf, kNumSFRingTokens, kHidden, SF_BLOCK_M, 1u, kSfSmemOuterDim, l1_acts_sf.stride(1));
    const auto tensor_map_l1_weights =
        host_detail::make_tma_weights_3d<kWeightIsFp4>(l1_weights, BLOCK_K, kLoadBlockN, 128u);
    const auto tensor_map_l1_weights_sf = host_detail::make_tma_sf(
        l1_weights_sf,
        kIntermediateHidden,
        kHidden,
        BLOCK_N,
        kNumExpertsPerRank,
        kSfSmemOuterDim,
        l1_weights_sf.stride(2));
    // Non-gated L1 output writes the full BLOCK_N (128B swizzle) directly into l2_acts.
    const auto tensor_map_l1_output = host_detail::make_tma_2d(
        l2_acts.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        1u,
        kIntermediateHidden,
        kNumRingTokens,
        BLOCK_N,
        STORE_BLOCK_M_L1,
        l2_acts.stride(0),
        128u);
    const auto tensor_map_l2_acts = host_detail::make_tma_2d(
        l2_acts.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        1u,
        kIntermediateHidden,
        kNumRingTokens,
        BLOCK_K,
        kLoadBlockM,
        l2_acts.stride(0),
        128u);
    const auto tensor_map_l2_acts_sf = host_detail::make_tma_sf(
        l2_acts_sf, kNumSFRingTokens, kIntermediateHidden, SF_BLOCK_M, 1u, kSfSmemOuterDim, l2_acts_sf.stride(1));
    const auto tensor_map_l2_weights =
        host_detail::make_tma_weights_3d<kWeightIsFp4>(l2_weights, BLOCK_K, kLoadBlockN, 128u);
    const auto tensor_map_l2_weights_sf = host_detail::make_tma_sf(
        l2_weights_sf,
        kHidden,
        kIntermediateHidden,
        BLOCK_N,
        kNumExpertsPerRank,
        kSfSmemOuterDim,
        l2_weights_sf.stride(2));

    const int device_id = y.device().device_id;
    sglang::host::init_once(device_id, [] {
      CHECK_CUDA(
          cudaFuncSetAttribute(kernel_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmemSize)));
    });

    LaunchKernel(dim3(kNumSMs, 1, 1), dim3(kNumThreads, 1, 1), y.device(), kSmemSize)
        .enable_cluster(dim3(2, 1, 1))
        .enable_pdl(enable_pdl)(
            kernel_fn,
            y.data_ptr(),
            static_cast<int*>(nullptr),
            static_cast<const float*>(nullptr),
            static_cast<const float*>(nullptr),
            static_cast<const float*>(nullptr),
            post_norm_w_ptr,
            static_cast<float>(post_norm_eps),
            num_tokens,
            sym_buf,
            tensor_map_l1_acts,
            tensor_map_l1_acts_sf,
            tensor_map_l1_weights,
            tensor_map_l1_weights_sf,
            tensor_map_l1_output,
            tensor_map_l2_acts,
            tensor_map_l2_acts_sf,
            tensor_map_l2_weights,
            tensor_map_l2_weights_sf,
            tensor_map_l1_acts,
            tensor_map_l1_acts_sf,
            tensor_map_l1_weights,
            tensor_map_l1_weights_sf,
            tensor_map_l1_output,
            tensor_map_l2_acts,
            tensor_map_l2_acts_sf,
            tensor_map_l2_weights,
            tensor_map_l2_weights_sf,
            static_cast<const uint8_t*>(sm_locality_domains.data_ptr()));
  }
};

}  // namespace sglang::ergo_megamoe
