/* Copyright 2025 SGLang Team. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// SM90 Q8KV8 FP8 Paged Sparse Decode MLA kernel for DeepSeek-V4.1 (KVLayout.V4).
//
// V6 Architecture (True LDS.128/STS.128 + Hoisted Pow2 + 2-In-Flight Interleaved L/R + Zero-Div Fixup):
//   - Persistent split-KV over FlashMLA's DecodingSchedMeta (num_sm_parts CTAs,
//     e.g. 78 CTAs on 78-SM H20/H20-3e), consuming both primary (SWA) and
//     optional extra (c1/c2 compressed) KVLayout.V4 paged caches directly.
//   - Collaborative 256-thread (WG0 + WG1) BF16->FP8 Q load (1 head / 4-thread
//     group) using native Hopper __nv_bfloat162 __habs2/__hmax2 per-head dynamic
//     scaling directly into swizzled sQ via 32-bit STS.128.
//   - Producer WG2 uses GROUP_SIZE=8 (128B coalesced cp.async, 4 random tokens/warp),
//     hoisted branchless pow2 address math (6 insns/tok, 0 divisions), compact
//     int32 tok_loc[2][4], 2-group-in-flight interleaved L/R pipeline (overlapping
//     all 4 fixups with HBM cp.async and preventing LSU queue stalls), true 32-bit
//     LDS.128/STS.128, 4-insn branchless UE8M0->half2 scaling, and zero-divergence
//     intra-warp Tile-6 / Tile-7 (XOR-swizzled RoPE) passes.
//   - Softmax shifts P by 2^8 = 256 in exp2f so FP8 E4M3 weights stay normal
//     down to 6.1e-5 with zero extra instructions.

#pragma once

#include <cute/tensor.hpp>
#include <cutlass/arch/arch.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/cluster_launch.hpp>

#include "../sparse_mla_q8kv8_prefill_sm90/defines.h"
#include "../sparse_mla_q8kv8_prefill_sm90/helpers.h"
#include "params.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math_constants.h>

#define DSV4_Q8DEC_ASSERT(cond)                                                             \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      fprintf(stderr, "DSV4_Q8DEC_ASSERT failed (%s:%d): %s\n", __FILE__, __LINE__, #cond); \
      exit(1);                                                                              \
    }                                                                                       \
  } while (0)

#define DSV4_Q8DEC_CUDA_CHECK(call)                                                               \
  do {                                                                                            \
    cudaError_t err = (call);                                                                     \
    if (err != cudaSuccess) {                                                                     \
      fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__, cudaGetErrorString(err));   \
      exit(1);                                                                                    \
    }                                                                                             \
  } while (0)

using namespace cute;

#include "../sparse_mla_q8kv8_prefill_sm90/dense_fp8_transpose_v.h"
#include "../sparse_mla_q8kv8_prefill_sm90/dense_fp8_utils.h"

namespace sm90 {
namespace decode_q8kv8 {

// ---------------------------------------------------------------------------
// Explicit 32-bit shared-memory load/store & cp.async helpers (zero LD.E/ST.E)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint4 lds_u128(uint32_t smem_addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(smem_addr));
  return v;
}

__device__ __forceinline__ void sts_u128(uint32_t smem_addr, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n"
               :: "r"(smem_addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ uint64_t lds_u64(uint32_t smem_addr) {
  uint64_t v;
  asm volatile("ld.shared.u64 %0, [%1];\n" : "=l"(v) : "r"(smem_addr));
  return v;
}

__device__ __forceinline__ void
cp_async_cg_16B_u32(const void* src, uint32_t dst_addr, bool pred) {
  asm volatile(
      "cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n" ::"r"(dst_addr),
      "l"(src),
      "r"(pred ? 16 : 0));
}

__device__ __forceinline__ void
cp_async_ca_8B_u32(const void* src, uint32_t dst_addr, bool pred) {
  asm volatile(
      "cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(dst_addr),
      "l"(src),
      "r"(pred ? 8 : 0));
}

// 4-instruction branchless UE8M0 scale byte (2^(s_byte - 127), 255 = NaN) -> __half2
__device__ __forceinline__ __half2 ue8m0_to_half2(uint32_t s_byte) {
  float f = __uint_as_float(s_byte << 23);
  f = (s_byte == 255u) ? CUDART_NAN_F : fminf(f, 65504.0f);
  return __float2half2_rn(f);
}

// Native Hopper half2 rescaling: 3 instructions per 2 FP8 elements
__device__ __forceinline__ uint32_t
rescale_fp8x4_half2(uint32_t in_u32, __half2 h_scale) {
  __nv_fp8x2_storage_t lo_s = static_cast<__nv_fp8x2_storage_t>(in_u32 & 0xFFFFu);
  __nv_fp8x2_storage_t hi_s = static_cast<__nv_fp8x2_storage_t>(in_u32 >> 16);
  __half2_raw h0_raw = __nv_cvt_fp8x2_to_halfraw2(lo_s, __NV_E4M3);
  __half2_raw h1_raw = __nv_cvt_fp8x2_to_halfraw2(hi_s, __NV_E4M3);
  __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&h0_raw), h_scale);
  __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&h1_raw), h_scale);
  uint16_t out0 = __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h0), __NV_SATFINITE, __NV_E4M3);
  uint16_t out1 = __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h1), __NV_SATFINITE, __NV_E4M3);
  return static_cast<uint32_t>(out0) | (static_cast<uint32_t>(out1) << 16);
}

__device__ __forceinline__ uint4
rescale_fp8x16_half2(uint4 in_v, __half2 h_scale) {
  uint4 out_v;
  out_v.x = rescale_fp8x4_half2(in_v.x, h_scale);
  out_v.y = rescale_fp8x4_half2(in_v.y, h_scale);
  out_v.z = rescale_fp8x4_half2(in_v.z, h_scale);
  out_v.w = rescale_fp8x4_half2(in_v.w, h_scale);
  return out_v;
}

// Unit-scale BF16 -> FP8 E4M3 (zero multiplies, satfinite + preserves NaN)
__device__ __forceinline__ uint32_t
bf16x4_to_fp8x4_unit(uint32_t b0_u32, uint32_t b1_u32) {
  float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0_u32));
  float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1_u32));
  uint16_t out0 = __nv_cvt_float2_to_fp8x2(f0, __NV_SATFINITE, __NV_E4M3);
  uint16_t out1 = __nv_cvt_float2_to_fp8x2(f1, __NV_SATFINITE, __NV_E4M3);
  return static_cast<uint32_t>(out0) | (static_cast<uint32_t>(out1) << 16);
}

__device__ __forceinline__ uint4
bf16x16_to_fp8x16_unit(uint4 lo_bf16, uint4 hi_bf16) {
  uint4 out_v;
  out_v.x = bf16x4_to_fp8x4_unit(lo_bf16.x, lo_bf16.y);
  out_v.y = bf16x4_to_fp8x4_unit(lo_bf16.z, lo_bf16.w);
  out_v.z = bf16x4_to_fp8x4_unit(hi_bf16.x, hi_bf16.y);
  out_v.w = bf16x4_to_fp8x4_unit(hi_bf16.z, hi_bf16.w);
  return out_v;
}

// Scaled BF16 -> FP8 E4M3 (for per-head dynamic Q quantization)
__device__ __forceinline__ uint32_t
bf16x4_to_fp8x4_scaled(uint32_t b0_u32, uint32_t b1_u32, float inv_scale) {
  float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0_u32));
  float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1_u32));
  f0.x *= inv_scale;
  f0.y *= inv_scale;
  f1.x *= inv_scale;
  f1.y *= inv_scale;
  uint16_t out0 = __nv_cvt_float2_to_fp8x2(f0, __NV_SATFINITE, __NV_E4M3);
  uint16_t out1 = __nv_cvt_float2_to_fp8x2(f1, __NV_SATFINITE, __NV_E4M3);
  return static_cast<uint32_t>(out0) | (static_cast<uint32_t>(out1) << 16);
}

__device__ __forceinline__ uint4
bf16x16_to_fp8x16_scaled(uint4 lo_bf16, uint4 hi_bf16, float inv_scale) {
  uint4 out_v;
  out_v.x = bf16x4_to_fp8x4_scaled(lo_bf16.x, lo_bf16.y, inv_scale);
  out_v.y = bf16x4_to_fp8x4_scaled(lo_bf16.z, lo_bf16.w, inv_scale);
  out_v.z = bf16x4_to_fp8x4_scaled(hi_bf16.x, hi_bf16.y, inv_scale);
  out_v.w = bf16x4_to_fp8x4_scaled(hi_bf16.z, hi_bf16.w, inv_scale);
  return out_v;
}

__device__ __forceinline__ __nv_bfloat162 bf16x16_max_abs_vec(uint4 lo_bf16, uint4 hi_bf16) {
  auto ab2 = [](uint32_t u) -> __nv_bfloat162 {
    uint32_t masked = u & 0x7FFF7FFFu;
    return *reinterpret_cast<const __nv_bfloat162*>(&masked);
  };
  __nv_bfloat162 m0 = __hmax2(ab2(lo_bf16.x), ab2(lo_bf16.y));
  __nv_bfloat162 m1 = __hmax2(ab2(lo_bf16.z), ab2(lo_bf16.w));
  __nv_bfloat162 m2 = __hmax2(ab2(hi_bf16.x), ab2(hi_bf16.y));
  __nv_bfloat162 m3 = __hmax2(ab2(hi_bf16.z), ab2(hi_bf16.w));
  return __hmax2(__hmax2(m0, m1), __hmax2(m2, m3));
}

__device__ __forceinline__ float bf162_hmax_float(__nv_bfloat162 v) {
  float2 f = __bfloat1622float2(v);
  return fmaxf(f.x, f.y);
}

// ---------------------------------------------------------------------------
// Main persistent split-KV SM90 Q8KV8 Paged Sparse Decode kernel
// ---------------------------------------------------------------------------

template <typename Kernel, typename TMAParamsT>
__global__ void sparse_mla_q8kv8_decode_kernel(
    __grid_constant__ const SparseMlaQ8Kv8DecodeParams params,
    __grid_constant__ const TMAParamsT tma_params);

template <bool HAVE_EXTRA, bool HAVE_ATTN_SINK>
struct SparseMlaQ8Kv8DecodeKernel {
  static constexpr int D_QK = 512;
  static constexpr int D_V = 512;
  static constexpr int D_NOPE = 448;
  static constexpr int D_ROPE = 64;
  static constexpr int V4_DATA_BYTES = 576;
  static constexpr int V4_SCALE_BYTES = 8;

  static constexpr int B_H = 64;
  static constexpr int B_TOPK = 64;
  static constexpr int NUM_THREADS = 128 * 3;
  static constexpr float MAX_INIT_VAL = -1e30f;
  static constexpr float P_LOG2_SHIFT = 8.0f;

  using fp8_t = cutlass::float_e4m3_t;

  // SM90 has 16 hardware barriers: 0..7 for raw bar.sync, 8..15 for CUTLASS
  // NamedBarrier (which internally offsets id by ReservedNamedBarrierCount=8).
  // Raw bar.sync IDs: 0 = CTA req sync (384T), 6 = q_load_done (256T), 7 = WG2 sync (128T).
  enum NamedBarriers : uint32_t {
    wg0_bunch_0_ready = 0,  // hw bar 8
    wg1_bunch_0_ready = 1,  // hw bar 9
    vt0_left_ready = 2,     // hw bar 10
    vt0_right_ready = 3,    // hw bar 11
    sL_ready = 4,           // hw bar 12
    warpgroup0_sync = 5,    // hw bar 13
    warpgroup1_sync = 6,    // hw bar 14
  };
  static constexpr uint32_t vt1_for_wg0 = warpgroup0_sync;
  static constexpr uint32_t vt1_for_wg1 = warpgroup1_sync;
  static constexpr uint32_t s_consumed_ready = sL_ready;

  template <int NUM_TILES>
  using SmemLayoutQTiles_FP8 = decltype(coalesce(
      tile_to_shape(GMMA::Layout_K_SW64_Atom<fp8_t>{}, Shape<Int<B_H>, Int<64 * NUM_TILES>>{}, Step<_1, _2>{}),
      Shape<_1, _1>{}));

  template <int NUM_TILES>
  using SmemLayoutKTiles_FP8 = decltype(coalesce(
      tile_to_shape(GMMA::Layout_K_SW64_Atom<fp8_t>{}, Shape<Int<B_TOPK>, Int<64 * NUM_TILES>>{}, Step<_1, _2>{}),
      Shape<_1, _1>{}));

  template <int NUM_TILES>
  using SmemLayoutVtTiles_FP8 = decltype(coalesce(
      tile_to_shape(GMMA::Layout_K_SW64_Atom<fp8_t>{}, Shape<Int<64 * NUM_TILES>, Int<B_TOPK>>{}, Step<_1, _2>{}),
      Shape<_1, _1>{}));

  template <int NUM_TILES>
  using SmemLayoutOTiles = decltype(coalesce(
      tile_to_shape(GMMA::Layout_K_SW128_Atom<bf16>{}, Shape<Int<B_H>, Int<64 * NUM_TILES>>{}, Step<_1, _2>{}),
      Shape<_1, _1>{}));

  using SmemLayoutQ = SmemLayoutQTiles_FP8<D_QK / 64>;
  using SmemLayoutK = SmemLayoutKTiles_FP8<D_QK / 64>;
  using SmemLayoutVt = SmemLayoutVtTiles_FP8<D_V / 64>;
  using SmemLayoutHalfVt = SmemLayoutVtTiles_FP8<D_V / 64 / 2>;
  using SmemLayoutO = SmemLayoutOTiles<D_V / 64>;

  using SmemTransposeV = SmemTransposeFp8_64x64<B_TOPK, D_V>;

  using TiledMMA_QK = decltype(make_tiled_mma(GMMA::MMA_64x64x32_F32E4M3E4M3_SS_TN<>{}, Layout<Shape<_1, _1, _1>>{}));
  using TiledMMA_PV_LocalP =
      decltype(make_tiled_mma(GMMA::MMA_64x256x32_F32E4M3E4M3_RS_TN<>{}, Layout<Shape<_1, _1, _1>>{}));

  // Total SMEM = ~219.5 KB <= 227 KB (SM90 H20/H20-3e limit)
  struct SharedMemoryPlan {
    union {
      array_aligned<fp8_t, cosize_v<SmemLayoutQ>> q;  // 32 KB
      array_aligned<bf16, cosize_v<SmemLayoutO>> o;   // 64 KB
    } q_o;
    array_aligned<fp8_t, cosize_v<SmemLayoutK>> k[2];            // 64 KB
    array_aligned<fp8_t, cosize_v<SmemLayoutHalfVt>> vt_loc[2];  // 32 KB
    array_aligned<fp8_t, cosize_v<SmemLayoutHalfVt>> vt_rem[2];  // 32 KB
    array_aligned<fp8_t, 128 * 36> s[2];                         // 9.2 KB
    // XOR-swizzled BF16 RoPE staging: 16B chunk c maps to c ^ ((row & 3) << 1)
    alignas(128) uint8_t sRope_bf16[2][B_TOPK * D_ROPE * 2];     // 16 KB
    alignas(16) uint64_t sScales[2][B_TOPK];                     // 1 KB

    bool is_kv_valid[2][2][B_TOPK];
    float sQ_scale[B_H];
    float2 sM[2][32];
    float2 sL[64];

    // Split L/R K barriers: [0] = Left tiles 0..3, [1] = Right tiles 4..7
    transac_bar_t bar_k0_ready[2], bar_k1_ready[2];
    transac_bar_t bar_k0_free, bar_k1_free;
    transac_bar_t bar_vt_free[2];
  };

  struct TmaParams_t {
    CUtensorMap tensor_map_O;
  };

  template <typename TMAParamType>
  static __device__ __forceinline__ void
  devfunc(const SparseMlaQ8Kv8DecodeParams& params, const TMAParamType& tma_params) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)) || (defined(__CLION_IDE__) || defined(__VSCODE_IDE__))
    const int part_idx = blockIdx.x;
    const int q_h_idx = blockIdx.y;
    const int warpgroup_idx = cutlass::canonical_warp_group_idx();
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int idx_in_warpgroup = threadIdx.x % 128;

    const int4 meta0 = reinterpret_cast<const int4*>(params.tile_scheduler_metadata)[2 * part_idx];
    const int4 meta1 = reinterpret_cast<const int4*>(params.tile_scheduler_metadata)[2 * part_idx + 1];
    const int begin_req = meta0.x;
    const int end_req = meta0.y;
    const int begin_blk_first = meta0.z;
    const int end_blk_last = meta0.w;
    const int begin_split_first = meta1.x;
    const int is_first_req_splitted = meta1.y;
    const int is_last_req_splitted = meta1.z;

    if (begin_req > end_req) return;

    extern __shared__ char wksp_buf[];
    SharedMemoryPlan& plan = *reinterpret_cast<SharedMemoryPlan*>(wksp_buf);

    if (warp_idx == 0 && elect_one_sync()) {
      cute::prefetch_tma_descriptor(&tma_params.tensor_map_O);
    }

    auto compute_req_range = [&](int req, int& swa_len, int& num_swa_blks, int& ext_len, int& req_begin_blk,
                                 int& req_end_blk) __attribute__((always_inline)) {
      swa_len = min(max(__ldg(params.swa_topk_length + req), 0), params.topk);
      num_swa_blks = (max(swa_len, 1) + B_TOPK - 1) / B_TOPK;
      ext_len = 0;
      int num_ext_blks = 0;
      if constexpr (HAVE_EXTRA) {
        ext_len = params.extra_topk_length != nullptr
                      ? min(max(__ldg(params.extra_topk_length + req), 0), params.extra_topk)
                      : params.extra_topk;
        num_ext_blks = ext_len > 0 ? (ext_len + B_TOPK - 1) / B_TOPK : 0;
      }
      const int total_blks = num_swa_blks + num_ext_blks;
      req_begin_blk = (req == begin_req) ? begin_blk_first : 0;
      req_end_blk = (req == end_req) ? end_blk_last : total_blks;
    };

    // ==================================================================
    // Consumer WG0 / WG1 (persistent loop STRICTLY inside reg_alloc<216>)
    // ==================================================================
    if (warpgroup_idx == 0 || warpgroup_idx == 1) {
      cutlass::arch::warpgroup_reg_alloc<216>();

      const int q_ig = idx_in_warpgroup & 3;
      const int q_gg = idx_in_warpgroup >> 2;
      const int q_head = warpgroup_idx * 32 + q_gg;
      const uint32_t sQ_head_u32 =
          cute::cast_smem_ptr_to_uint(
              &(make_tensor(make_smem_ptr(plan.q_o.q.data()), SmemLayoutQTiles_FP8<1>{})(q_gg, q_ig * 16))) +
          static_cast<uint32_t>(warpgroup_idx * 32 * 64);

      for (int req = begin_req; req <= end_req; ++req) {
        if (warp_idx == 0 && elect_one_sync()) {
          if (req > begin_req) {
            auto inval_bar = [](const transac_bar_t& bar) __attribute__((always_inline)) {
              transac_bar_t::invalidate(reinterpret_cast<const transac_bar_t::ValueType*>(&bar));
            };
            inval_bar(plan.bar_k0_free);
            inval_bar(plan.bar_k1_free);
            inval_bar(plan.bar_k0_ready[0]);
            inval_bar(plan.bar_k0_ready[1]);
            inval_bar(plan.bar_k1_ready[0]);
            inval_bar(plan.bar_k1_ready[1]);
            inval_bar(plan.bar_vt_free[0]);
            inval_bar(plan.bar_vt_free[1]);
          }
          plan.bar_k0_free.init(128);
          plan.bar_k1_free.init(128);
          plan.bar_k0_ready[0].init(128);
          plan.bar_k0_ready[1].init(128);
          plan.bar_k1_ready[0].init(128);
          plan.bar_k1_ready[1].init(128);
          plan.bar_vt_free[0].init(256);
          plan.bar_vt_free[1].init(256);
          fence_barrier_init();
        }
        asm volatile("bar.sync 0, 384;\n" ::: "memory");

        int swa_len, num_swa_blks, ext_len, req_begin_blk, req_end_blk;
        compute_req_range(req, swa_len, num_swa_blks, ext_len, req_begin_blk, req_end_blk);
        const int num_blocks = max(req_end_blk - req_begin_blk, 0);

        const bool is_split =
            (req == begin_req && is_first_req_splitted != 0) || (req == end_req && is_last_req_splitted != 0);
        const int split_idx =
            is_split ? (__ldg(params.num_splits + req) + ((req == begin_req) ? begin_split_first : 0)) : 0;

        // Collaborative 256-thread 1-pass unrolled BF16->FP8 per-head Q load:
        // Issues all 16 LDG.128 back-to-back in a single HBM burst into WG0/WG1's
        // 216-reg budget (rO/rP not yet live), eliminating 8x serialized HBM stalls
        // and the second Q read pass (~9.0 us -> ~2.0 us cold L2).
        {
          const bf16* gQ_row =
              params.q + req * params.stride_q_b + (q_h_idx * B_H + q_head) * params.stride_q_h + q_ig * 16;

          uint4 q_lo[D_QK / 64];
          uint4 q_hi[D_QK / 64];
          CUTE_UNROLL
          for (int ti = 0; ti < D_QK / 64; ++ti) {
            const bf16* src = gQ_row + ti * 64;
            q_lo[ti] = __ldg(reinterpret_cast<const uint4*>(src));
            q_hi[ti] = __ldg(reinterpret_cast<const uint4*>(src + 8));
          }

          __nv_bfloat162 vmax = __float2bfloat162_rn(0.0f);
          CUTE_UNROLL
          for (int ti = 0; ti < D_QK / 64; ++ti) {
            vmax = __hmax2(vmax, bf16x16_max_abs_vec(q_lo[ti], q_hi[ti]));
          }
          float amax = bf162_hmax_float(vmax);
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

          const bool has_nz = (amax > 1e-30f) && isfinite(amax);
          const float q_scale = has_nz ? (amax * (1.0f / 448.0f)) : 1.0f;
          const float inv_q_scale = has_nz ? (448.0f / amax) : 0.0f;
          if (q_ig == 0) {
            plan.sQ_scale[q_head] = q_scale;
          }

          CUTE_UNROLL
          for (int ti = 0; ti < D_QK / 64; ++ti) {
            sts_u128(sQ_head_u32 + static_cast<uint32_t>(ti * (B_H * 64)),
                     bf16x16_to_fp8x16_scaled(q_lo[ti], q_hi[ti], inv_q_scale));
          }
          fence_view_async_shared();
        }
        asm volatile("bar.sync 6, 256;\n" ::: "memory");

        float qk_row_scale[2];
        qk_row_scale[0] = plan.sQ_scale[get_AorC_row_idx(0, idx_in_warpgroup)] * params.sm_scale_div_log2;
        qk_row_scale[1] = plan.sQ_scale[get_AorC_row_idx(1, idx_in_warpgroup)] * params.sm_scale_div_log2;

        float rM[2] = {MAX_INIT_VAL, MAX_INIT_VAL};
        float rL[2] = {0.0f, 0.0f};
        float peer_scale[2] = {1.0f, 1.0f};

        Tensor rO = partition_fragment_C(TiledMMA_PV_LocalP{}, Shape<Int<B_H>, Int<D_V / 2>>{});
        Tensor rP = partition_fragment_C(TiledMMA_QK{}, Shape<Int<B_H>, Int<B_TOPK>>{});
        cute::fill(rO, 0.0f);

        using rP_fp8_layout_t = decltype(flash::convert_layout_acc_Aregs<TiledMMA_PV_LocalP>(
            partition_fragment_C(TiledMMA_QK{}, Shape<Int<B_H>, Int<B_TOPK>>{}).layout()));
        Tensor rP_fp8_local = make_tensor<fp8_t>(rP_fp8_layout_t{});

        bool cur_bar_wait_phase = false;
        struct Warpgroup0 {};
        struct Warpgroup1 {};

        auto qkt_gemm_one_tile = [&](auto wg_tag, int tile_idx, bool clear_accum) {
          constexpr bool IS_WG1 = std::is_same_v<decltype(wg_tag), Warpgroup1>;
          TiledMMA_QK tiled_mma_QK;
          Tensor sQ_tile =
              make_tensor(make_smem_ptr(plan.q_o.q.data() + tile_idx * B_H * 64), SmemLayoutQTiles_FP8<1>{});
          Tensor sK_tile = make_tensor(
              make_smem_ptr(plan.k[(int)IS_WG1].data() + tile_idx * B_TOPK * 64), SmemLayoutKTiles_FP8<1>{});
          gemm_ss(clear_accum, tiled_mma_QK, sQ_tile, sK_tile, rP, idx_in_warpgroup);
        };

        auto mask_rP = [&](auto wg_tag, int _kv_buf) {
          constexpr bool IS_WG1 = std::is_same_v<decltype(wg_tag), Warpgroup1>;
          CUTE_UNROLL
          for (int row_idx = 0; row_idx < 2; ++row_idx) {
            CUTE_UNROLL
            for (int i = row_idx * 2; i < size(rP); i += 4) {
              int col = 8 * (i / 4) + (idx_in_warpgroup % 4) * 2;
              if (!plan.is_kv_valid[IS_WG1][_kv_buf][col]) rP(i) = -INFINITY;
              if (!plan.is_kv_valid[IS_WG1][_kv_buf][col + 1]) rP(i + 1) = -INFINITY;
            }
          }
        };

        auto online_softmax_and_rescale_o = [&](auto wg_tag, int _par) {
          constexpr bool IS_WG1 = std::is_same_v<decltype(wg_tag), Warpgroup1>;
          float r_sM[2];
          if constexpr (IS_WG1) {
            *(float2*)r_sM = plan.sM[_par][idx_in_warpgroup / 4];
          }
          float new_maxs[2];
          CUTE_UNROLL
          for (int row_idx = 0; row_idx < 2; ++row_idx) {
            const float scale = qk_row_scale[row_idx];
            float cur_max = -INFINITY;
            CUTE_UNROLL
            for (int i = row_idx * 2; i < size(rP); i += 4) {
              cur_max = max(cur_max, max(rP(i), rP(i + 1)));
            }
            cur_max = max(cur_max, __shfl_xor_sync(0xffffffffu, cur_max, 1));
            cur_max = max(cur_max, __shfl_xor_sync(0xffffffffu, cur_max, 2));
            cur_max *= scale;
            new_maxs[row_idx] = max(IS_WG1 ? r_sM[row_idx] : rM[row_idx], cur_max);
            if constexpr (IS_WG1) {
              peer_scale[row_idx] = fmaxf(exp2f(r_sM[row_idx] - new_maxs[row_idx]), exp2f(-30.0f));
            }
            float l_scale = exp2f(rM[row_idx] - new_maxs[row_idx]);
            CUTE_UNROLL
            for (int i = row_idx * 2; i < size(rO); i += 4) {
              rO(i) *= l_scale;
              rO(i + 1) *= l_scale;
            }
            const float shifted_max = new_maxs[row_idx] - P_LOG2_SHIFT;
            float cur_sum = 0.0f;
            CUTE_UNROLL
            for (int i = row_idx * 2; i < size(rP); i += 4) {
              float p0 = exp2f(rP(i) * scale - shifted_max);
              float p1 = exp2f(rP(i + 1) * scale - shifted_max);
              rP(i) = p0;
              rP(i + 1) = p1;
              cur_sum += p0 + p1;
            }
            rL[row_idx] = rL[row_idx] * l_scale + cur_sum;
          }
          __syncwarp();
          if (idx_in_warpgroup % 4 == 0) {
            plan.sM[_par][idx_in_warpgroup / 4] = *(float2*)new_maxs;
          }
          rM[0] = new_maxs[0];
          rM[1] = new_maxs[1];

          flash::permute_Cregs_fp8(rP);
          Tensor rP_acc = make_tensor(rP.data(), flash::convert_layout_acc_Aregs<TiledMMA_PV_LocalP>(rP.layout()));
          flash::convert_type_out(rP_acc, rP_fp8_local);
        };

        auto reduce_L = [&]() {
          rL[0] += __shfl_xor_sync(0xffffffffu, rL[0], 1);
          rL[0] += __shfl_xor_sync(0xffffffffu, rL[0], 2);
          rL[1] += __shfl_xor_sync(0xffffffffu, rL[1], 1);
          rL[1] += __shfl_xor_sync(0xffffffffu, rL[1], 2);
          if (idx_in_warpgroup % 4 == 0) plan.sL[threadIdx.x / 4] = *(float2*)(rL);
          NamedBarrier::arrive_and_wait(256, NamedBarriers::sL_ready);
          float2 peer_L = plan.sL[(threadIdx.x / 4) ^ 32];
          rL[0] += peer_L.x;
          rL[1] += peer_L.y;
        };

        auto store_O = [&]() {
          warpgroup_wait<0>();
          warpgroup_fence_operand(rO);

          if (!is_split) {
            float scale_factors[2];
            CUTE_UNROLL
            for (int i = 0; i < 2; ++i) {
              if (rL[i] == 0.0f) {
                scale_factors[i] = 0.0f;
              } else if constexpr (HAVE_ATTN_SINK) {
                const int attn_sink_idx = q_h_idx * B_H + get_AorC_row_idx(i, idx_in_warpgroup);
                const float sink_log2 = __ldg(params.attn_sink + attn_sink_idx) * CUDART_L2E_F;
                const float m_eff = fmaxf(rM[i], sink_log2);
                const float l_adj = rL[i] * exp2f(rM[i] - m_eff);
                const float s_adj = exp2f(sink_log2 - m_eff + P_LOG2_SHIFT);
                scale_factors[i] = exp2f(rM[i] - m_eff) / (l_adj + s_adj);
              } else {
                scale_factors[i] = 1.0f / rL[i];
              }
            }

            Tensor sO_tile = make_tensor(
                make_smem_ptr(plan.q_o.o.data() + warpgroup_idx * B_H * (D_V / 2)), SmemLayoutOTiles<4>{});
            bf16* stsm_addrs[4];
            int stsm_row = (idx_in_warpgroup / 32) * 16 + (idx_in_warpgroup % 16);
            CUTE_UNROLL
            for (int i = 0; i < 64 / 16; ++i) {
              stsm_addrs[i] = &sO_tile(stsm_row, (idx_in_warpgroup % 32 / 16 * 8) + 16 * i);
            }
            bool s2g_pred = idx_in_warpgroup == 0;

            CUTE_UNROLL
            for (int tile_idx = 0; tile_idx < (D_V / 2) / 64; tile_idx += 1) {
              constexpr int NUM_ELEMS_EACH_TILE = B_H * 64 / 128;
              bf16 cur_rOb[NUM_ELEMS_EACH_TILE];
              CUTE_UNROLL
              for (int i = 0; i < NUM_ELEMS_EACH_TILE; ++i) {
                float out_value = rO(tile_idx * NUM_ELEMS_EACH_TILE + i) * scale_factors[i % 4 >= 2];
                cur_rOb[i] = (bf16)out_value;
              }
              CUTE_UNROLL
              for (int i = 0; i < 64 / 16; ++i) {
                SM90_U32x4_STSM_N::copy(
                    *reinterpret_cast<uint32_t*>(cur_rOb + i * 8 + 0),
                    *reinterpret_cast<uint32_t*>(cur_rOb + i * 8 + 2),
                    *reinterpret_cast<uint32_t*>(cur_rOb + i * 8 + 4),
                    *reinterpret_cast<uint32_t*>(cur_rOb + i * 8 + 6),
                    *reinterpret_cast<uint128_t*>(stsm_addrs[i] + tile_idx * (B_H * 64)));
              }
              cute::tma_store_fence();
              NamedBarrier::arrive_and_wait(
                  128, warpgroup_idx ? NamedBarriers::warpgroup1_sync : NamedBarriers::warpgroup0_sync);
              if (s2g_pred) {
                int g_tile_idx = warpgroup_idx * 4 + tile_idx;
                SM90_TMA_STORE_3D::copy(
                    &tma_params.tensor_map_O,
                    plan.q_o.o.data() + g_tile_idx * (B_H * 64),
                    g_tile_idx * 64,
                    q_h_idx * B_H,
                    req);
              }
            }
            cute::tma_store_arrive();
          } else {
            // Coalesced SMEM-staged FP32 split store into o_accum (128B STG.128):
            // Reuses plan.q_o.o (64 KB = 32 KB/WG) in 2 tiles of 128 cols (64 x 128 float = 32 KB).
            float scale_factors[2];
            CUTE_UNROLL
            for (int i = 0; i < 2; ++i) {
              scale_factors[i] = (rL[i] == 0.0f) ? 0.0f : (1.0f / rL[i]);
            }
            const int r0_local = get_AorC_row_idx(0, idx_in_warpgroup);
            const int r1_local = get_AorC_row_idx(1, idx_in_warpgroup);
            const int col_in_8 = (idx_in_warpgroup % 4) * 2;
            const int wg_col_base = warpgroup_idx * (D_V / 2);
            float* sO_f32 = reinterpret_cast<float*>(plan.q_o.o.data()) + warpgroup_idx * (B_H * 128);
            const uint32_t wg_bar =
                warpgroup_idx ? NamedBarriers::warpgroup1_sync : NamedBarriers::warpgroup0_sync;

            const int st_lane = idx_in_warpgroup & 31;  // 0..31 -> 32 float4 = 128 floats = 1 full row
            const int st_warp = idx_in_warpgroup >> 5;  // 0..3 -> 4 rows/iter x 16 iters = 64 rows

            CUTE_UNROLL
            for (int half_t = 0; half_t < 2; ++half_t) {
              CUTE_UNROLL
              for (int g = 0; g < 16; ++g) {
                const int gg = half_t * 16 + g;
                const int col = g * 8 + col_in_8;
                *reinterpret_cast<float2*>(sO_f32 + r0_local * 128 + col) =
                    make_float2(rO(gg * 4 + 0) * scale_factors[0], rO(gg * 4 + 1) * scale_factors[0]);
                *reinterpret_cast<float2*>(sO_f32 + r1_local * 128 + col) =
                    make_float2(rO(gg * 4 + 2) * scale_factors[1], rO(gg * 4 + 3) * scale_factors[1]);
              }
              NamedBarrier::arrive_and_wait(128, wg_bar);

              const int g_col = wg_col_base + half_t * 128 + st_lane * 4;
              float* g_base = params.o_accum + ((int64_t)split_idx * params.h_q + q_h_idx * B_H) * D_V + g_col;
              CUTE_UNROLL
              for (int r = 0; r < B_H; r += 4) {
                const int row_l = r + st_warp;
                float4 v = *reinterpret_cast<const float4*>(sO_f32 + row_l * 128 + st_lane * 4);
                *reinterpret_cast<float4*>(g_base + (int64_t)row_l * D_V) = v;
              }
              if (half_t == 0) {
                NamedBarrier::arrive_and_wait(128, wg_bar);
              }
            }

            if (warpgroup_idx == 1 && (idx_in_warpgroup % 4 == 0)) {
              float* lse_dst = params.lse_accum + (int64_t)split_idx * params.h_q;
              CUTE_UNROLL
              for (int row = 0; row < 2; ++row) {
                const int real_row = q_h_idx * B_H + get_AorC_row_idx(row, idx_in_warpgroup);
                lse_dst[real_row] =
                    (rL[row] == 0.0f) ? -INFINITY : (logf(rL[row]) + (rM[row] - P_LOG2_SHIFT) * CUDART_LN2_F);
              }
            }
          }
        };

        constexpr int kP_per_thread = 32;
        constexpr int kP_stride = 36;

        auto save_rP_fp8_to_sS = [&](fp8_t* sS_data) {
          uint32_t* dst = reinterpret_cast<uint32_t*>(sS_data + idx_in_warpgroup * kP_stride);
          uint32_t* src = reinterpret_cast<uint32_t*>(&rP_fp8_local(0));
          CUTE_UNROLL
          for (int i = 0; i < kP_per_thread / 4; ++i) dst[i] = src[i];
        };

        auto load_sS_to_rP = [&](fp8_t* sS_data) {
          uint32_t* src = reinterpret_cast<uint32_t*>(sS_data + idx_in_warpgroup * kP_stride);
          uint32_t* dst = reinterpret_cast<uint32_t*>(&rP_fp8_local(0));
          CUTE_UNROLL
          for (int i = 0; i < kP_per_thread / 4; ++i) dst[i] = src[i];
        };

        if (warpgroup_idx == 0) {
          auto pipelined_wait_and_qkt_gemm_l = [&]() __attribute__((always_inline)) {
            plan.bar_k0_ready[0].wait(cur_bar_wait_phase);
            qkt_gemm_one_tile(Warpgroup0{}, 0, true);
            qkt_gemm_one_tile(Warpgroup0{}, 1, false);
            qkt_gemm_one_tile(Warpgroup0{}, 2, false);
            qkt_gemm_one_tile(Warpgroup0{}, 3, false);
            warpgroup_commit_batch();
          };

          auto pipelined_wait_and_qkt_gemm_r = [&]() __attribute__((always_inline)) {
            plan.bar_k0_ready[1].wait(cur_bar_wait_phase);
            qkt_gemm_one_tile(Warpgroup0{}, 4, false);
            qkt_gemm_one_tile(Warpgroup0{}, 5, false);
            qkt_gemm_one_tile(Warpgroup0{}, 6, false);
            qkt_gemm_one_tile(Warpgroup0{}, 7, false);
            warpgroup_commit_batch();
          };

          auto rescale_rO_and_rL = [&](float l_scales[2]) {
            CUTE_UNROLL
            for (int row = 0; row < 2; ++row) {
              CUTE_UNROLL
              for (int i = row * 2; i < size(rO); i += 4) {
                rO(i) *= l_scales[row];
                rO(i + 1) *= l_scales[row];
              }
              rL[row] *= l_scales[row];
            }
          };

          CUTE_NO_UNROLL
          for (int block_idx = 0; block_idx < num_blocks; block_idx += 2) {
            const int _par = (block_idx >> 1) & 1;
            Tensor sVt0l = make_tensor(make_smem_ptr(plan.vt_loc[0].data()), SmemLayoutHalfVt{});

            if (block_idx == 0) {
              pipelined_wait_and_qkt_gemm_l();
              pipelined_wait_and_qkt_gemm_r();
              warpgroup_wait<0>();
              warpgroup_fence_operand(rP);
              plan.bar_k0_free.arrive();
            }

            mask_rP(Warpgroup0{}, _par);
            online_softmax_and_rescale_o(Warpgroup0{}, _par);

            save_rP_fp8_to_sS(plan.s[0].data());
            NamedBarrier::arrive_and_wait(256, NamedBarriers::wg0_bunch_0_ready);

            NamedBarrier::arrive_and_wait(256, NamedBarriers::vt0_left_ready);

            gemm_rs(false, TiledMMA_PV_LocalP{}, rP_fp8_local, sVt0l, rO, idx_in_warpgroup);
            warpgroup_commit_batch();

            NamedBarrier::arrive_and_wait(256, NamedBarriers::wg1_bunch_0_ready);
            float new_rM[2], l_scales[2];
            *(float2*)new_rM = plan.sM[_par][idx_in_warpgroup / 4];
            CUTE_UNROLL
            for (int i = 0; i < 2; ++i) {
              l_scales[i] = exp2f(rM[i] - new_rM[i]);
              rM[i] = new_rM[i];
            }

            warpgroup_wait<0>();
            warpgroup_fence_operand(rO);
            warpgroup_fence_operand(rP_fp8_local);
            plan.bar_vt_free[0].arrive();

            load_sS_to_rP(plan.s[1].data());
            NamedBarrier::arrive_and_wait(256, s_consumed_ready);

            NamedBarrier::arrive_and_wait(256, vt1_for_wg0);

            rescale_rO_and_rL(l_scales);

            if (block_idx + 1 < num_blocks) {
              Tensor sVt1l = make_tensor(make_smem_ptr(plan.vt_rem[0].data()), SmemLayoutHalfVt{});
              gemm_rs(false, TiledMMA_PV_LocalP{}, rP_fp8_local, sVt1l, rO, idx_in_warpgroup);
              warpgroup_commit_batch();
            }

            cur_bar_wait_phase ^= 1;

            if (block_idx + 2 < num_blocks) {
              pipelined_wait_and_qkt_gemm_l();
              warpgroup_wait<1>();
              warpgroup_fence_operand(rO);
              warpgroup_fence_operand(rP_fp8_local);
              plan.bar_vt_free[1].arrive();
              pipelined_wait_and_qkt_gemm_r();
              warpgroup_wait<0>();
              warpgroup_fence_operand(rP);
              plan.bar_k0_free.arrive();
            } else {
              warpgroup_wait<0>();
              warpgroup_fence_operand(rO);
              plan.bar_vt_free[1].arrive();
            }
          }

          reduce_L();
          store_O();

        } else {
          auto pipelined_wait_and_qkt_gemm_r_wg1 = [&]() __attribute__((always_inline)) {
            plan.bar_k1_ready[1].wait(cur_bar_wait_phase);
            qkt_gemm_one_tile(Warpgroup1{}, 4, true);
            qkt_gemm_one_tile(Warpgroup1{}, 5, false);
            qkt_gemm_one_tile(Warpgroup1{}, 6, false);
            qkt_gemm_one_tile(Warpgroup1{}, 7, false);
            warpgroup_commit_batch();
          };

          auto pipelined_wait_and_qkt_gemm_l_wg1 = [&]() __attribute__((always_inline)) {
            plan.bar_k1_ready[0].wait(cur_bar_wait_phase);
            qkt_gemm_one_tile(Warpgroup1{}, 0, false);
            qkt_gemm_one_tile(Warpgroup1{}, 1, false);
            qkt_gemm_one_tile(Warpgroup1{}, 2, false);
            qkt_gemm_one_tile(Warpgroup1{}, 3, false);
            warpgroup_commit_batch();
          };

          CUTE_NO_UNROLL
          for (int block_idx = 0; block_idx < num_blocks; block_idx += 2) {
            const int _par = (block_idx >> 1) & 1;
            Tensor sVt1r = make_tensor(make_smem_ptr(plan.vt_loc[1].data()), SmemLayoutHalfVt{});

            if (block_idx == 0) {
              pipelined_wait_and_qkt_gemm_r_wg1();
              pipelined_wait_and_qkt_gemm_l_wg1();
              warpgroup_wait<0>();
              warpgroup_fence_operand(rP);
              plan.bar_k1_free.arrive();
            }

            mask_rP(Warpgroup1{}, _par);

            NamedBarrier::arrive_and_wait(256, NamedBarriers::wg0_bunch_0_ready);
            online_softmax_and_rescale_o(Warpgroup1{}, _par);

            save_rP_fp8_to_sS(plan.s[1].data());
            NamedBarrier::arrive_and_wait(256, NamedBarriers::wg1_bunch_0_ready);

            NamedBarrier::arrive_and_wait(256, vt1_for_wg1);

            if (block_idx + 1 < num_blocks) {
              gemm_rs(false, TiledMMA_PV_LocalP{}, rP_fp8_local, sVt1r, rO, idx_in_warpgroup);
              warpgroup_commit_batch();
            }

            warpgroup_wait<0>();
            warpgroup_fence_operand(rO);
            warpgroup_fence_operand(rP_fp8_local);
            plan.bar_vt_free[1].arrive();

            CUTE_UNROLL
            for (int row = 0; row < 2; ++row) {
              const float inv = 1.0f / peer_scale[row];
              CUTE_UNROLL
              for (int i = row * 2; i < size(rO); i += 4) {
                rO(i) *= inv;
                rO(i + 1) *= inv;
              }
            }
            load_sS_to_rP(plan.s[0].data());
            NamedBarrier::arrive_and_wait(256, s_consumed_ready);

            NamedBarrier::arrive_and_wait(256, NamedBarriers::vt0_right_ready);

            Tensor sVt0r = make_tensor(make_smem_ptr(plan.vt_rem[1].data()), SmemLayoutHalfVt{});
            gemm_rs(false, TiledMMA_PV_LocalP{}, rP_fp8_local, sVt0r, rO, idx_in_warpgroup);
            warpgroup_commit_batch();

            if (block_idx + 2 < num_blocks) {
              cur_bar_wait_phase ^= 1;
              pipelined_wait_and_qkt_gemm_r_wg1();
              warpgroup_wait<1>();
              warpgroup_fence_operand(rO);
              CUTE_UNROLL
              for (int row = 0; row < 2; ++row) {
                CUTE_UNROLL
                for (int i = row * 2; i < size(rO); i += 4) {
                  rO(i) *= peer_scale[row];
                  rO(i + 1) *= peer_scale[row];
                }
              }
              warpgroup_fence_operand(rP_fp8_local);
              plan.bar_vt_free[0].arrive();
              pipelined_wait_and_qkt_gemm_l_wg1();
              warpgroup_wait<0>();
              warpgroup_fence_operand(rP);
              plan.bar_k1_free.arrive();
            } else {
              warpgroup_wait<0>();
              warpgroup_fence_operand(rO);
              CUTE_UNROLL
              for (int row = 0; row < 2; ++row) {
                CUTE_UNROLL
                for (int i = row * 2; i < size(rO); i += 4) {
                  rO(i) *= peer_scale[row];
                  rO(i + 1) *= peer_scale[row];
                }
              }
              plan.bar_vt_free[0].arrive();
            }
          }

          reduce_L();
          store_O();
        }

        cute::tma_store_wait<0>();
        asm volatile("bar.sync 0, 384;\n" ::: "memory");
      }
      asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");

    } else {
      // ==================================================================
      // Producer WG2 (V6: LDS.128/STS.128, Hoisted Pow2, Zero-Div Fixup,
      //               2-In-Flight Interleaved L/R Pipeline)
      // ==================================================================
      cutlass::arch::warpgroup_reg_dealloc<72>();

      constexpr int GROUP_SIZE = 8;
      constexpr int NUM_GROUPS = 128 / GROUP_SIZE;             // 16
      constexpr int NUM_ROWS_PER_GROUP = B_TOPK / NUM_GROUPS;  // 4
      const int idx_in_group = idx_in_warpgroup & 7;           // 0..7
      const int group_idx = idx_in_warpgroup >> 3;             // 0..15
      const int tile_shift = idx_in_group >> 2;                // 0 or 1
      const int k_ig = idx_in_group & 3;                       // 0..3
      const int col_in_tile = k_ig * 16;                       // 0, 16, 32, 48

      // Precomputed 32-bit shared-memory base addresses (compile to pure LDS/STS!)
      const uint32_t my_sK0_u32 =
          cute::cast_smem_ptr_to_uint(
              &(make_tensor(make_smem_ptr(plan.k[0].data()), SmemLayoutKTiles_FP8<1>{})(group_idx, col_in_tile))) +
          static_cast<uint32_t>(tile_shift * (B_TOPK * 64));
      const uint32_t sRope0_u32 = cute::cast_smem_ptr_to_uint(plan.sRope_bf16[0]);
      const uint32_t sScales0_u32 = cute::cast_smem_ptr_to_uint(plan.sScales[0]);

      // Intra-warp zero-divergence coordinates for Tile 6 & Tile 7 (RoPE):
      // Each warp owns 4 groups (g_w = 4*w + 0..3) x 4 lr = 16 rows.
      // 32 lanes cover 8 rows (4 groups x lr_half) x 4 16B-cols in 2 uniform passes (k=0,1)!
      const int warp_in_wg2 = idx_in_warpgroup >> 5;
      const int lane_in_wg2 = idx_in_warpgroup & 31;
      const int w_c4 = lane_in_wg2 & 3;
      const int w_sub_g = (lane_in_wg2 >> 2) & 3;
      const int w_lr_half = lane_in_wg2 >> 4;
      const int w_g16 = warp_in_wg2 * 4 + w_sub_g;
      const int w_row0 = w_lr_half * NUM_GROUPS + w_g16;
      const int w_swiz_p = w_c4 ^ (w_g16 & 3);
      const uint32_t my_warp_t6_u32 =
          cute::cast_smem_ptr_to_uint(
              &(make_tensor(make_smem_ptr(plan.k[0].data()), SmemLayoutKTiles_FP8<1>{})(w_g16, w_c4 * 16))) +
          static_cast<uint32_t>(6 * (B_TOPK * 64) + w_lr_half * (NUM_GROUPS * 64));

      const int64_t swa_s_off = static_cast<int64_t>(params.swa_page_size) * V4_DATA_BYTES;
      const int64_t ext_s_off =
          HAVE_EXTRA ? (static_cast<int64_t>(params.extra_page_size) * V4_DATA_BYTES) : 0;

      SmemTransposeV smem_transpose_v;
      using SmemLayoutTransposeV_t = typename SmemTransposeV::SmemLayoutTransposeV;
      using SmemTransposeV_half_t = SmemTransposeFp8_64x64<B_TOPK, D_V / 2>;
      using SmemLayoutTransposeVt_half_t = typename SmemTransposeV_half_t::SmemLayoutTransposeVt;

      auto transpose_v_to_half = [&](int smem_k_buf, fp8_t* vt_dst, int tile_start, int tile_end) {
        Tensor sV_src = as_position_independent_swizzle_tensor(
            make_tensor(make_smem_ptr(plan.k[smem_k_buf].data()), SmemLayoutTransposeV_t{}));
        Tensor sVt_dst = as_position_independent_swizzle_tensor(
            make_tensor(make_smem_ptr(vt_dst), SmemLayoutTransposeVt_half_t{}));

        CUTE_UNROLL
        for (int j = tile_start; j < tile_end; j += 2) {
          smem_transpose_v.transpose_pair(
              flatten(sV_src(_, 0, j)),
              flatten(sVt_dst(_, 0, j - tile_start)),
              flatten(sV_src(_, 0, j + 1)),
              flatten(sVt_dst(_, 0, j + 1 - tile_start)));
        }
        asm volatile("" ::: "memory");
      };

      for (int req = begin_req; req <= end_req; ++req) {
        asm volatile("bar.sync 0, 384;\n" ::: "memory");

        int swa_len, num_swa_blks, ext_len, req_begin_blk, req_end_blk;
        compute_req_range(req, swa_len, num_swa_blks, ext_len, req_begin_blk, req_end_blk);
        const int num_blocks = max(req_end_blk - req_begin_blk, 0);

        const int32_t* gSwaIdx = params.swa_indices + req * params.stride_swa_indices_b;
        const int32_t* gExtIdx =
            HAVE_EXTRA ? (params.extra_indices + req * params.stride_extra_indices_b) : nullptr;

        int32_t tok_loc[2][NUM_ROWS_PER_GROUP];
        bool buf_is_swa[2];

        auto load_token_locs = [&](int rel_block_idx) __attribute__((always_inline)) {
          CUTE_UNROLL
          for (int buf_idx = 0; buf_idx < 2; ++buf_idx) {
            const int blk = req_begin_blk + rel_block_idx + buf_idx;
            const bool blk_in_range = (blk < req_end_blk);
            const bool is_swa = (blk < num_swa_blks);
            buf_is_swa[buf_idx] = is_swa;
            const int32_t* idx_base = (HAVE_EXTRA && !is_swa) ? gExtIdx : gSwaIdx;
            const int blk_off = (HAVE_EXTRA && !is_swa) ? ((blk - num_swa_blks) * B_TOPK) : (blk * B_TOPK);
            const int len_lim = (HAVE_EXTRA && !is_swa) ? ext_len : swa_len;
            const int64_t max_tok = (HAVE_EXTRA && !is_swa) ? params.extra_max_tokens : params.swa_max_tokens;
            CUTE_UNROLL
            for (int lr = 0; lr < NUM_ROWS_PER_GROUP; ++lr) {
              const int offs = blk_off + lr * NUM_GROUPS + group_idx;
              int loc_out = -1;
              if (blk_in_range && offs < len_lim) {
                const int loc = __ldg(idx_base + offs);
                if (loc >= 0 && static_cast<int64_t>(loc) < max_tok) {
                  loc_out = loc;
                }
              }
              tok_loc[buf_idx][lr] = loc_out;
            }
          }
        };

        // Branchless pow2 issue_left: hoisted cache params, 6 scalar insns/row, 0 divisions!
        auto issue_left = [&](int buf_idx, int _par, bool load_meta) __attribute__((always_inline)) {
          const uint32_t dst_k_u32 = my_sK0_u32 + static_cast<uint32_t>(buf_idx * cosize_v<SmemLayoutK>);
          const uint32_t dst_sc_u32 = sScales0_u32 + static_cast<uint32_t>(buf_idx * B_TOPK * 8);
          const bool use_ext = HAVE_EXTRA && !buf_is_swa[buf_idx];
          const uint8_t* k_base = use_ext ? params.extra_k_cache : params.swa_k_cache;
          const int64_t p_stride = use_ext ? params.extra_page_stride_bytes : params.swa_page_stride_bytes;
          const int p_shift = use_ext ? params.extra_page_shift : params.swa_page_shift;
          const int p_mask = use_ext ? params.extra_page_mask : params.swa_page_mask;
          const int64_t s_off = use_ext ? ext_s_off : swa_s_off;

          CUTE_UNROLL
          for (int lr = 0; lr < NUM_ROWS_PER_GROUP; ++lr) {
            const int loc = tok_loc[buf_idx][lr];
            const bool valid = (loc >= 0);
            const int safe_loc = valid ? loc : 0;
            const int page = safe_loc >> p_shift;
            const int in_page = safe_loc & p_mask;
            const uint8_t* pbase = k_base + static_cast<int64_t>(page) * p_stride;
            const uint8_t* dptr = pbase + static_cast<int64_t>(in_page) * V4_DATA_BYTES;
            const int row = lr * NUM_GROUPS + group_idx;
            if (load_meta && idx_in_group == 0) {
              plan.is_kv_valid[buf_idx][_par][row] = valid;
              const uint8_t* sptr = pbase + s_off + static_cast<int64_t>(in_page) * V4_SCALE_BYTES;
              cp_async_ca_8B_u32(sptr, dst_sc_u32 + static_cast<uint32_t>(row * 8), valid);
            }
            cp_async_cg_16B_u32(
                dptr + idx_in_group * 16,
                dst_k_u32 + static_cast<uint32_t>(lr * NUM_GROUPS * 64),
                valid);
            cp_async_cg_16B_u32(
                dptr + 128 + idx_in_group * 16,
                dst_k_u32 + static_cast<uint32_t>(2 * (B_TOPK * 64) + lr * NUM_GROUPS * 64),
                valid);
          }
          asm volatile("cp.async.commit_group;\n" ::);
        };

        // Branchless pow2 issue_right: tiles 4..6 + XOR-swizzled 128B BF16 RoPE
        auto issue_right = [&](int buf_idx, int _par, bool load_meta) __attribute__((always_inline)) {
          const uint32_t dst_k_u32 = my_sK0_u32 + static_cast<uint32_t>(buf_idx * cosize_v<SmemLayoutK>);
          const uint32_t dst_rope_u32 = sRope0_u32 + static_cast<uint32_t>(buf_idx * (B_TOPK * D_ROPE * 2));
          const uint32_t dst_sc_u32 = sScales0_u32 + static_cast<uint32_t>(buf_idx * B_TOPK * 8);
          const bool use_ext = HAVE_EXTRA && !buf_is_swa[buf_idx];
          const uint8_t* k_base = use_ext ? params.extra_k_cache : params.swa_k_cache;
          const int64_t p_stride = use_ext ? params.extra_page_stride_bytes : params.swa_page_stride_bytes;
          const int p_shift = use_ext ? params.extra_page_shift : params.swa_page_shift;
          const int p_mask = use_ext ? params.extra_page_mask : params.swa_page_mask;
          const int64_t s_off = use_ext ? ext_s_off : swa_s_off;
          const int row_swiz = (group_idx & 3) << 1;

          CUTE_UNROLL
          for (int lr = 0; lr < NUM_ROWS_PER_GROUP; ++lr) {
            const int loc = tok_loc[buf_idx][lr];
            const bool valid = (loc >= 0);
            const int safe_loc = valid ? loc : 0;
            const int page = safe_loc >> p_shift;
            const int in_page = safe_loc & p_mask;
            const uint8_t* pbase = k_base + static_cast<int64_t>(page) * p_stride;
            const uint8_t* dptr = pbase + static_cast<int64_t>(in_page) * V4_DATA_BYTES;
            const int row = lr * NUM_GROUPS + group_idx;
            if (load_meta && idx_in_group == 0) {
              plan.is_kv_valid[buf_idx][_par][row] = valid;
              const uint8_t* sptr = pbase + s_off + static_cast<int64_t>(in_page) * V4_SCALE_BYTES;
              cp_async_ca_8B_u32(sptr, dst_sc_u32 + static_cast<uint32_t>(row * 8), valid);
            }
            // Tiles 4 & 5: bytes 256..383 (128B coalesced)
            cp_async_cg_16B_u32(
                dptr + 256 + idx_in_group * 16,
                dst_k_u32 + static_cast<uint32_t>(4 * (B_TOPK * 64) + lr * NUM_GROUPS * 64),
                valid);
            // Tile 6 (bytes 384..447) + RoPE lo (bytes 448..511): 128B coalesced!
            const uint32_t dst_384 = (tile_shift == 0)
                                         ? (dst_k_u32 + static_cast<uint32_t>(6 * (B_TOPK * 64) + lr * NUM_GROUPS * 64))
                                         : (dst_rope_u32 + static_cast<uint32_t>(row * (D_ROPE * 2) + (k_ig ^ row_swiz) * 16));
            cp_async_cg_16B_u32(dptr + 384 + idx_in_group * 16, dst_384, valid);
            // RoPE hi (bytes 512..575): tile_shift == 0 (64B coalesced)
            if (tile_shift == 0) {
              const uint32_t dst_512 =
                  dst_rope_u32 + static_cast<uint32_t>(row * (D_ROPE * 2) + ((4 + k_ig) ^ row_swiz) * 16);
              cp_async_cg_16B_u32(dptr + 512 + col_in_tile, dst_512, valid);
            }
          }
          asm volatile("cp.async.commit_group;\n" ::);
        };

        // Branchless LDS.128/STS.128 half2 scale alignment for Left half (tiles 0..3)
        auto fixup_left = [&](int buf_idx) __attribute__((always_inline)) {
          const uint32_t dst_k_u32 = my_sK0_u32 + static_cast<uint32_t>(buf_idx * cosize_v<SmemLayoutK>);
          const uint32_t sc_base_u32 = sScales0_u32 + static_cast<uint32_t>(buf_idx * B_TOPK * 8);
          const int sh0 = tile_shift * 8;
          const int sh2 = (2 + tile_shift) * 8;
          CUTE_UNROLL
          for (int lr = 0; lr < NUM_ROWS_PER_GROUP; ++lr) {
            const int row = lr * NUM_GROUPS + group_idx;
            const uint64_t sc = lds_u64(sc_base_u32 + static_cast<uint32_t>(row * 8));
            const uint32_t a0 = dst_k_u32 + static_cast<uint32_t>(lr * NUM_GROUPS * 64);
            const uint32_t a2 = a0 + static_cast<uint32_t>(2 * (B_TOPK * 64));
            uint4 v0 = lds_u128(a0);
            uint4 v2 = lds_u128(a2);
            const __half2 hs0 = ue8m0_to_half2(static_cast<uint32_t>((sc >> sh0) & 0xFFu));
            const __half2 hs2 = ue8m0_to_half2(static_cast<uint32_t>((sc >> sh2) & 0xFFu));
            sts_u128(a0, rescale_fp8x16_half2(v0, hs0));
            sts_u128(a2, rescale_fp8x16_half2(v2, hs2));
          }
        };

        // Zero-divergence LDS.128/STS.128 Right half fixup:
        //   Pass 1 (all 32 lanes): Tiles 4 & 5 (4 rows/thread)
        //   Pass 2a (all 32 lanes, intra-warp): Tile 6 (2 uniform k-iters)
        //   Pass 2b (all 32 lanes, intra-warp): Tile 7 RoPE BF16->FP8 (2 uniform k-iters)
        auto fixup_right = [&](int buf_idx) __attribute__((always_inline)) {
          const uint32_t buf_k_off = static_cast<uint32_t>(buf_idx * cosize_v<SmemLayoutK>);
          const uint32_t dst_k_u32 = my_sK0_u32 + buf_k_off;
          const uint32_t sc_base_u32 = sScales0_u32 + static_cast<uint32_t>(buf_idx * B_TOPK * 8);
          const uint32_t rope_base_u32 = sRope0_u32 + static_cast<uint32_t>(buf_idx * (B_TOPK * D_ROPE * 2));
          const int sh4 = (4 + tile_shift) * 8;

          // Pass 1: Tiles 4 (tile_shift==0) & 5 (tile_shift==1)
          CUTE_UNROLL
          for (int lr = 0; lr < NUM_ROWS_PER_GROUP; ++lr) {
            const int row = lr * NUM_GROUPS + group_idx;
            const uint64_t sc = lds_u64(sc_base_u32 + static_cast<uint32_t>(row * 8));
            const uint32_t a4 = dst_k_u32 + static_cast<uint32_t>(4 * (B_TOPK * 64) + lr * NUM_GROUPS * 64);
            uint4 v4 = lds_u128(a4);
            const __half2 hs4 = ue8m0_to_half2(static_cast<uint32_t>((sc >> sh4) & 0xFFu));
            sts_u128(a4, rescale_fp8x16_half2(v4, hs4));
          }

          // Pass 2a & 2b: Intra-warp Tile 6 + Tile 7 RoPE (100% 32-lane active, 0 bar.sync!)
          const uint32_t wt6_base = my_warp_t6_u32 + buf_k_off;
          const uint32_t wt7_base = wt6_base + static_cast<uint32_t>(B_TOPK * 64);
          CUTE_UNROLL
          for (int k = 0; k < 2; ++k) {
            const int row = w_row0 + k * (2 * NUM_GROUPS);
            const uint32_t row_off_k = static_cast<uint32_t>(k * (2 * NUM_GROUPS * 64));
            // Tile 6
            const uint64_t sc = lds_u64(sc_base_u32 + static_cast<uint32_t>(row * 8));
            const uint32_t a6 = wt6_base + row_off_k;
            uint4 v6 = lds_u128(a6);
            const __half2 hs6 = ue8m0_to_half2(static_cast<uint32_t>((sc >> 48) & 0xFFu));
            sts_u128(a6, rescale_fp8x16_half2(v6, hs6));
            // Tile 7 (BF16 RoPE -> FP8 E4M3)
            const uint32_t rsrc = rope_base_u32 + static_cast<uint32_t>(row * (D_ROPE * 2) + w_swiz_p * 32);
            uint4 rlo = lds_u128(rsrc);
            uint4 rhi = lds_u128(rsrc + 16u);
            sts_u128(wt7_base + row_off_k, bf16x16_to_fp8x16_unit(rlo, rhi));
          }
        };

        bool cur_bar_wait_phase_prod = true;

        if (num_blocks > 0) {
          load_token_locs(0);
        }

        CUTE_NO_UNROLL
        for (int block_idx = 0; block_idx < num_blocks; block_idx += 2) {
          const int _par = (block_idx >> 1) & 1;
          const bool has_buf1 = (block_idx + 1 < num_blocks);

          plan.bar_k0_free.wait(cur_bar_wait_phase_prod);
          plan.bar_k1_free.wait(cur_bar_wait_phase_prod);

          if (has_buf1) {
            // 2-group-in-flight interleaved pipeline: overlaps all 4 fixups with HBM cp.async!
            issue_left(0, _par, true);    // [0L]
            issue_right(1, _par, true);   // [0L, 1R]

            asm volatile("cp.async.wait_group 1;\n" ::);
            fence_view_async_shared();
            __syncwarp();
            fixup_left(0);
            fence_view_async_shared();
            plan.bar_k0_ready[0].arrive();

            issue_right(0, _par, false);  // [1R, 0R]

            asm volatile("cp.async.wait_group 1;\n" ::);
            fence_view_async_shared();
            __syncwarp();
            fixup_right(1);
            fence_view_async_shared();
            plan.bar_k1_ready[1].arrive();

            issue_left(1, _par, false);   // [0R, 1L]

            asm volatile("cp.async.wait_group 1;\n" ::);
            fence_view_async_shared();
            __syncwarp();
            fixup_right(0);
            fence_view_async_shared();
            plan.bar_k0_ready[1].arrive();

            asm volatile("cp.async.wait_group 0;\n" ::);
            fence_view_async_shared();
            fixup_left(1);
            fence_view_async_shared();
            plan.bar_k1_ready[0].arrive();
          } else {
            // Odd-block tail fast path: skip all cp.async, fixup, and V-transpose on empty buf 1!
            if (idx_in_group == 0) {
              CUTE_UNROLL
              for (int lr = 0; lr < NUM_ROWS_PER_GROUP; ++lr) {
                plan.is_kv_valid[1][_par][lr * NUM_GROUPS + group_idx] = false;
              }
            }
            issue_left(0, _par, true);    // [0L]
            issue_right(0, _par, false);  // [0L, 0R]

            // Release WG1 immediately (all buf 1 tokens masked to -INF in mask_rP)
            plan.bar_k1_ready[1].arrive();
            plan.bar_k1_ready[0].arrive();

            asm volatile("cp.async.wait_group 1;\n" ::);
            fence_view_async_shared();
            __syncwarp();
            fixup_left(0);
            fence_view_async_shared();
            plan.bar_k0_ready[0].arrive();

            asm volatile("cp.async.wait_group 0;\n" ::);
            fence_view_async_shared();
            __syncwarp();
            fixup_right(0);
            fence_view_async_shared();
            plan.bar_k0_ready[1].arrive();
          }

          // Order all fixup STS to sK[0]/sK[1] for cross-thread LDSM in V transpose
          asm volatile("bar.sync 7, 128;\n" ::: "memory");

          if (block_idx + 2 < num_blocks) {
            load_token_locs(block_idx + 2);
          }

          if (block_idx > 0) {
            plan.bar_vt_free[0].wait(cur_bar_wait_phase_prod);
          }
          transpose_v_to_half(0, plan.vt_loc[0].data(), 0, 4);
          fence_view_async_shared();
          NamedBarrier::arrive(256, NamedBarriers::vt0_left_ready);

          if (block_idx > 0) {
            plan.bar_vt_free[1].wait(cur_bar_wait_phase_prod);
          }
          if (has_buf1) {
            transpose_v_to_half(1, plan.vt_rem[0].data(), 0, 4);
            fence_view_async_shared();
          }
          NamedBarrier::arrive(256, vt1_for_wg0);

          transpose_v_to_half(0, plan.vt_rem[1].data(), 4, 8);
          if (has_buf1) {
            transpose_v_to_half(1, plan.vt_loc[1].data(), 4, 8);
          }
          fence_view_async_shared();
          NamedBarrier::arrive(256, NamedBarriers::vt0_right_ready);
          NamedBarrier::arrive(256, vt1_for_wg1);

          asm volatile("bar.sync 7, 128;\n" ::: "memory");

          cur_bar_wait_phase_prod ^= 1;
        }

        asm volatile("bar.sync 0, 384;\n" ::: "memory");
      }
      asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    }
#else
    if (cute::thread0()) {
      CUTE_INVALID_CONTROL_PATH("This kernel only supports sm90");
    }
#endif
  }

  static void run(const SparseMlaQ8Kv8DecodeParams& params) {
    DSV4_Q8DEC_ASSERT(params.h_q % B_H == 0);
    DSV4_Q8DEC_ASSERT(params.num_sm_parts > 0);
    DSV4_Q8DEC_ASSERT(params.swa_page_shift >= 0);
    if constexpr (HAVE_EXTRA) {
      DSV4_Q8DEC_ASSERT(params.extra_page_shift >= 0);
    }
    if (params.batch_size <= 0) return;

    CUtensorMap tensor_map_O;
    {
      uint64_t size[3] = {(uint64_t)D_V, (uint64_t)params.h_q, (uint64_t)params.batch_size};
      uint64_t stride[2] = {D_V * sizeof(bf16), (uint64_t)D_V * (uint64_t)params.h_q * sizeof(bf16)};
      uint32_t box_size[3] = {64, B_H, 1};
      uint32_t elem_stride[3] = {1, 1, 1};
      CUresult res = CUTLASS_CUDA_DRIVER_WRAPPER_CALL(cuTensorMapEncodeTiled)(
          &tensor_map_O,
          CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
          3,
          params.out,
          size,
          stride,
          box_size,
          elem_stride,
          CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
          CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
          CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_NONE,
          CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      DSV4_Q8DEC_ASSERT(res == CUresult::CUDA_SUCCESS);
    }

    TmaParams_t tma_p = {tensor_map_O};

    auto kernel =
        &sparse_mla_q8kv8_decode_kernel<SparseMlaQ8Kv8DecodeKernel<HAVE_EXTRA, HAVE_ATTN_SINK>, TmaParams_t>;

    constexpr size_t smem_size = sizeof(SharedMemoryPlan);
    int dev_id = 0;
    cudaGetDevice(&dev_id);
    ensure_smem_attr(dev_id);

    cutlass::ClusterLaunchParams launch_params = {
        dim3(params.num_sm_parts, params.h_q / B_H, 1),
        dim3(NUM_THREADS, 1, 1),
        dim3(1, 1, 1),
        smem_size,
        params.stream};
    cutlass::launch_kernel_on_cluster(launch_params, (void*)kernel, params, tma_p);
    DSV4_Q8DEC_CUDA_CHECK(cudaGetLastError());
  }

  static void ensure_smem_attr(int dev_id) {
    static uint64_t smem_attr_set_mask = 0;
    const uint64_t dev_bit = (dev_id >= 0 && dev_id < 64) ? (uint64_t{1} << dev_id) : 0;
    if (dev_bit == 0 || (smem_attr_set_mask & dev_bit) == 0) {
      auto kernel =
          &sparse_mla_q8kv8_decode_kernel<SparseMlaQ8Kv8DecodeKernel<HAVE_EXTRA, HAVE_ATTN_SINK>, TmaParams_t>;
      constexpr size_t smem_size = sizeof(SharedMemoryPlan);
      DSV4_Q8DEC_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
      smem_attr_set_mask |= dev_bit;
    }
  }

  static void preload_smem_attr(int dev_id) {
    cudaSetDevice(dev_id);
    ensure_smem_attr(dev_id);
  }
};

template <typename Kernel, typename TMAParamsT>
__global__ void __launch_bounds__(Kernel::NUM_THREADS, 1, 1) sparse_mla_q8kv8_decode_kernel(
    __grid_constant__ const SparseMlaQ8Kv8DecodeParams params,
    __grid_constant__ const TMAParamsT tma_params) {
  Kernel::devfunc(params, tma_params);
}

// ---------------------------------------------------------------------------
// Fast Warp-Per-Head Split-KV Combine Kernel
// ---------------------------------------------------------------------------
// Grid: (batch_size, h_q / 8, 1), Block: (256, 1, 1) (8 warps = 8 heads/CTA).
// Early-exits on instruction 1 when num_splits[req+1] - num_splits[req] <= 1.

template <bool HAVE_ATTN_SINK>
__global__ void __launch_bounds__(256)
    sparse_mla_q8kv8_decode_combine_kernel(const SparseMlaQ8Kv8DecodeParams __grid_constant__ params) {
  const int req = blockIdx.x;
  const int split_start = __ldg(params.num_splits + req);
  const int split_end = __ldg(params.num_splits + req + 1);
  if (split_end - split_start <= 1) return;

  // Hopper PDL: wait for primary decode kernel's o_accum/lse_accum writes only
  // on requests that actually split (unsplit requests exited above with 0 wait!).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int head = blockIdx.y * 8 + warp_id;

  float max_lse = -INFINITY;
  if constexpr (HAVE_ATTN_SINK) {
    max_lse = __ldg(params.attn_sink + head);
  }
  for (int s = split_start; s < split_end; ++s) {
    float ls = __ldg(params.lse_accum + static_cast<int64_t>(s) * params.h_q + head);
    max_lse = fmaxf(max_lse, ls);
  }

  float denom = 0.0f;
  if constexpr (HAVE_ATTN_SINK) {
    const float sink = __ldg(params.attn_sink + head);
    denom = isfinite(max_lse) ? expf(sink - max_lse) : 0.0f;
  }

  float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 acc2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 acc3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  if (isfinite(max_lse)) {
    for (int s = split_start; s < split_end; ++s) {
      const float ls = __ldg(params.lse_accum + static_cast<int64_t>(s) * params.h_q + head);
      if (isfinite(ls)) {
        const float w = expf(ls - max_lse);
        denom += w;
        const float* src =
            params.o_accum + (static_cast<int64_t>(s) * params.h_q + head) * 512 + lane * 4;
        const float4 v0 = __ldg(reinterpret_cast<const float4*>(src + 0));
        const float4 v1 = __ldg(reinterpret_cast<const float4*>(src + 128));
        const float4 v2 = __ldg(reinterpret_cast<const float4*>(src + 256));
        const float4 v3 = __ldg(reinterpret_cast<const float4*>(src + 384));
        acc0.x += w * v0.x;
        acc0.y += w * v0.y;
        acc0.z += w * v0.z;
        acc0.w += w * v0.w;
        acc1.x += w * v1.x;
        acc1.y += w * v1.y;
        acc1.z += w * v1.z;
        acc1.w += w * v1.w;
        acc2.x += w * v2.x;
        acc2.y += w * v2.y;
        acc2.z += w * v2.z;
        acc2.w += w * v2.w;
        acc3.x += w * v3.x;
        acc3.y += w * v3.y;
        acc3.z += w * v3.z;
        acc3.w += w * v3.w;
      }
    }
  }

  const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
  bf16* dst = params.out + (static_cast<int64_t>(req) * params.h_q + head) * 512 + lane * 4;

  auto store4 = [&](bf16* p, float4 a) {
    __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(a.x * inv_denom, a.y * inv_denom));
    __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(a.z * inv_denom, a.w * inv_denom));
    uint2 out2;
    out2.x = *reinterpret_cast<const uint32_t*>(&b0);
    out2.y = *reinterpret_cast<const uint32_t*>(&b1);
    *reinterpret_cast<uint2*>(p) = out2;
  };
  store4(dst + 0, acc0);
  store4(dst + 128, acc1);
  store4(dst + 256, acc2);
  store4(dst + 384, acc3);
}

template <bool HAVE_EXTRA, bool HAVE_ATTN_SINK>
void run_sparse_mla_q8kv8_decode_kernel(const SparseMlaQ8Kv8DecodeParams& params) {
  SparseMlaQ8Kv8DecodeKernel<HAVE_EXTRA, HAVE_ATTN_SINK>::run(params);
  if (params.batch_size > 0) {
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(params.batch_size, params.h_q / 8, 1);
    config.blockDim = dim3(256, 1, 1);
    config.dynamicSmemBytes = 0;
    config.stream = params.stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attr;
    config.numAttrs = 1;
    DSV4_Q8DEC_CUDA_CHECK(cudaLaunchKernelEx(
        &config, sparse_mla_q8kv8_decode_combine_kernel<HAVE_ATTN_SINK>, params));
  }
}

}  // namespace decode_q8kv8
}  // namespace sm90
