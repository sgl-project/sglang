// SPDX-License-Identifier: Apache-2.0
// Compact Hopper SM90 decode MoE GEMM over Marlin-repacked NVFP4 / MXFP8 expert
// weights. Reads Marlin weights directly as mma.m16n8k16 A-fragments without
// shared-memory staging, Stream-K spin-locks, or global C_tmp reductions.
// Supports dynamic 8-row (1x8) and 16-row (2x8, 2x weight reuse) M-blocks per
// active (expert, m_chunk, n_tile) work item and emits coalesced 128-bit BF16
// vectors into compact expert-sorted rows.

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cuda_bf16.h>
#include <type_traits>

namespace sglang::marlin_moe_decode_sm90 {

constexpr int kTileN = 64;
constexpr int kTileK = 16;
constexpr int kRedStride = kTileN + 4;  // 68 floats: zero bank conflicts for 8x4 (g, t) writes

__device__ __forceinline__ uint4 ldg_weight_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
#else
  return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
  __nv_bfloat162 r =
      __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a), *reinterpret_cast<const __nv_bfloat162*>(&b));
  return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// BF16 pair of nibbles at bits 12-15 and 28-31 of q << kShift, at 2^-126 of e2m1.
template <int kShift>
__device__ __forceinline__ uint32_t e2m1_pair(uint32_t q) {
  uint32_t sign = kShift ? (q << kShift) & 0x80008000u : q & 0x80008000u;
  uint32_t magnitude = (kShift <= 6 ? q >> (6 - kShift) : q << (kShift - 6)) & 0x01C001C0u;
  return sign | magnitude;
}

// BF16 pair of bytes at bits 8-15 and 24-31 of q << kShift, at 2^-120 of e4m3.
template <int kShift>
__device__ __forceinline__ uint32_t e4m3_pair(uint32_t q) {
  uint32_t sign = kShift ? (q << kShift) & 0x80008000u : q & 0x80008000u;
  uint32_t magnitude = (kShift <= 4 ? q >> (4 - kShift) : q << (kShift - 4)) & 0x07F007F0u;
  return sign | magnitude;
}

// Zero-guarded Marlin NVFP4 scale byte kByte broadcast to both BF16 halves at scale * 2^118.
template <int kByte>
__device__ __forceinline__ uint32_t nvfp4_scale(uint32_t word) {
  uint32_t raw = (word >> (kByte * 8)) & 0xFFu;
  uint32_t bf16 = raw ? (raw * 16u + 0x6F80u) : 0u;
  return bf16 | (bf16 << 16);
}

__device__ __forceinline__ uint32_t broadcast_lo(uint32_t v) {
  return __byte_perm(v, 0, 0x1010);
}

__device__ __forceinline__ uint32_t broadcast_hi(uint32_t v) {
  return __byte_perm(v, 0, 0x3232);
}

template <bool kNvfp4>
struct Layout {
  static constexpr int kWordsPerLane = kNvfp4 ? 4 : 8;
  static constexpr int kScaleWords = kNvfp4 ? 2 : 4;
  static constexpr int kTileWords = kTileN * kTileK / (kNvfp4 ? 8 : 4);
  static constexpr float kOutScale = kNvfp4 ? 256.0f : 1.0f;
};

template <bool kNvfp4>
__device__ __forceinline__ void dequant_and_mma_1g(
    const uint32_t (&q)[Layout<kNvfp4>::kWordsPerLane],
    const uint32_t (&s)[Layout<kNvfp4>::kScaleWords],
    uint32_t bx0_0,
    uint32_t bx0_1,
    float (&acc0)[4][4]) {
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    uint32_t a[4];
    if constexpr (kNvfp4) {
      uint32_t s_lo, s_hi;
      if (w & 1) {
        s_lo = nvfp4_scale<1>(s[w >> 1]);
        s_hi = nvfp4_scale<3>(s[w >> 1]);
      } else {
        s_lo = nvfp4_scale<0>(s[w >> 1]);
        s_hi = nvfp4_scale<2>(s[w >> 1]);
      }
      a[0] = bf16x2_mul(e2m1_pair<12>(q[w]), s_lo);
      a[1] = bf16x2_mul(e2m1_pair<4>(q[w]), s_hi);
      a[2] = bf16x2_mul(e2m1_pair<8>(q[w]), s_lo);
      a[3] = bf16x2_mul(e2m1_pair<0>(q[w]), s_hi);
    } else {
      const uint32_t s_lo = broadcast_lo(s[w]);
      const uint32_t s_hi = broadcast_hi(s[w]);
      a[0] = bf16x2_mul(e4m3_pair<8>(q[2 * w]), s_lo);
      a[1] = bf16x2_mul(e4m3_pair<8>(q[2 * w + 1]), s_hi);
      a[2] = bf16x2_mul(e4m3_pair<0>(q[2 * w]), s_lo);
      a[3] = bf16x2_mul(e4m3_pair<0>(q[2 * w + 1]), s_hi);
    }
    mma(acc0[w], a, bx0_0, bx0_1);
  }
}

template <bool kNvfp4>
__device__ __forceinline__ void dequant_and_mma_2g(
    const uint32_t (&q)[Layout<kNvfp4>::kWordsPerLane],
    const uint32_t (&s)[Layout<kNvfp4>::kScaleWords],
    uint32_t bx0_0,
    uint32_t bx0_1,
    uint32_t bx1_0,
    uint32_t bx1_1,
    float (&acc0)[4][4],
    float (&acc1)[4][4]) {
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    uint32_t a[4];
    if constexpr (kNvfp4) {
      uint32_t s_lo, s_hi;
      if (w & 1) {
        s_lo = nvfp4_scale<1>(s[w >> 1]);
        s_hi = nvfp4_scale<3>(s[w >> 1]);
      } else {
        s_lo = nvfp4_scale<0>(s[w >> 1]);
        s_hi = nvfp4_scale<2>(s[w >> 1]);
      }
      a[0] = bf16x2_mul(e2m1_pair<12>(q[w]), s_lo);
      a[1] = bf16x2_mul(e2m1_pair<4>(q[w]), s_hi);
      a[2] = bf16x2_mul(e2m1_pair<8>(q[w]), s_lo);
      a[3] = bf16x2_mul(e2m1_pair<0>(q[w]), s_hi);
    } else {
      const uint32_t s_lo = broadcast_lo(s[w]);
      const uint32_t s_hi = broadcast_hi(s[w]);
      a[0] = bf16x2_mul(e4m3_pair<8>(q[2 * w]), s_lo);
      a[1] = bf16x2_mul(e4m3_pair<8>(q[2 * w + 1]), s_hi);
      a[2] = bf16x2_mul(e4m3_pair<0>(q[2 * w]), s_lo);
      a[3] = bf16x2_mul(e4m3_pair<0>(q[2 * w + 1]), s_hi);
    }
    mma(acc0[w], a, bx0_0, bx0_1);
    mma(acc1[w], a, bx1_0, bx1_1);
  }
}

// Persistent grid over active (m_block, n_tile) items. Each m_block holds 1..16
// compact sorted rows of one local expert; blocks with <= 8 rows run the 1-group
// inner loop, and blocks with 9..16 rows reuse each loaded weight tile across
// both 8-row groups.
template <bool kNvfp4, bool kInputSorted, int kN, int kK, int kWarps, bool kUsePDL>
__global__ void __launch_bounds__(kWarps * 32) marlin_decode_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ weight,
    const uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ y,
    const int* __restrict__ m_block_expert,
    const int* __restrict__ m_block_row0,
    const int* __restrict__ m_block_rows,
    const int* __restrict__ num_m_blocks_ptr,
    const int* __restrict__ local_dst2src,
    int top_k) {
  using L = Layout<kNvfp4>;
  constexpr int kNTiles = kN / kTileN;
  constexpr int kKTiles = kK / kTileK;
  constexpr int kPerWarp = kKTiles / kWarps;
  constexpr int64_t kExpertWords = static_cast<int64_t>(kKTiles) * kNTiles * L::kTileWords;
  static_assert(kN % kTileN == 0 && kK % kTileK == 0);
  static_assert(kKTiles % kWarps == 0);
  static_assert(kNvfp4 || (kPerWarp % 2 == 0));

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3
  const int k_first = warp * kPerWarp;

  __shared__ float red[kWarps][8][kRedStride];

  device::PDLWaitPrimary<kUsePDL>();
  device::PDLTriggerSecondary<kUsePDL>();

  const int total_items = num_m_blocks_ptr[0] * kNTiles;

  for (int item = static_cast<int>(blockIdx.x); item < total_items; item += static_cast<int>(gridDim.x)) {
    const int b = item / kNTiles;
    const int n_tile = item - b * kNTiles;

    const int expert = m_block_expert[b];
    const int row0 = m_block_row0[b];
    const int m_rows = m_block_rows[b];
    if (m_rows <= 0) continue;

    const uint32_t* w_base = weight + static_cast<int64_t>(expert) * kExpertWords +
                             (static_cast<int64_t>(k_first) * kNTiles + n_tile) * L::kTileWords +
                             lane * L::kWordsPerLane;
    const uint8_t* s_base =
        kNvfp4
            ? scales + (static_cast<int64_t>(expert) * kKTiles + k_first) * kN + n_tile * kTileN + g * 8
            : scales +
                  ((static_cast<int64_t>(expert) * (kKTiles / 2) + (k_first >> 1)) * kN + n_tile * kTileN + g * 8) * 2;

    const __nv_bfloat16* xrow0 = nullptr;
    if constexpr (kInputSorted) {
      if (g < m_rows) {
        xrow0 = x + static_cast<int64_t>(row0 + g) * kK + k_first * kTileK + 2 * t;
      }
    } else {
      const int r_src0 = (lane < 8 && lane < m_rows) ? local_dst2src[row0 + lane] : -1;
      const int src0 = __shfl_sync(0xFFFFFFFFu, r_src0, g);
      if (src0 >= 0) {
        xrow0 = x + static_cast<int64_t>(src0 / top_k) * kK + k_first * kTileK + 2 * t;
      }
    }

    auto store_group = [&](const float (&acc)[4][4], int m_base, int m_cnt) {
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        red[warp][2 * t + 0][w * 16 + g] = acc[w][0];
        red[warp][2 * t + 1][w * 16 + g] = acc[w][1];
        red[warp][2 * t + 0][w * 16 + g + 8] = acc[w][2];
        red[warp][2 * t + 1][w * 16 + g + 8] = acc[w][3];
      }
      __syncthreads();
      const int tid = static_cast<int>(threadIdx.x);
      for (int idx = tid; idx < m_cnt * 8; idx += kWarps * 32) {
        const int m = idx >> 3;
        const int c8 = (idx & 7) << 3;
        uint4 out_v;
        __nv_bfloat16* out_h = reinterpret_cast<__nv_bfloat16*>(&out_v);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          float sum = red[0][m][c8 + j];
#pragma unroll
          for (int wp = 1; wp < kWarps; ++wp) {
            sum += red[wp][m][c8 + j];
          }
          out_h[j] = __float2bfloat16_rn(sum * L::kOutScale);
        }
        *reinterpret_cast<uint4*>(y + static_cast<int64_t>(row0 + m_base + m) * kN + n_tile * kTileN + c8) = out_v;
      }
      __syncthreads();
    };

    if (m_rows <= 8) {
      float acc0[4][4] = {};
      uint32_t q0[L::kWordsPerLane], q1[L::kWordsPerLane];
      uint32_t s0[L::kScaleWords], s1[L::kScaleWords];
      uint32_t bx0_a[2], bx0_b[2];

      auto load_nvfp4_1g =
          [&](uint32_t (&q)[L::kWordsPerLane], uint32_t (&s)[L::kScaleWords], uint32_t (&bx)[2], int kt) {
            const uint4 qw = ldg_weight_u4(
                reinterpret_cast<const uint4*>(w_base + static_cast<int64_t>(kt) * kNTiles * L::kTileWords));
            q[0] = qw.x;
            q[1] = qw.y;
            q[2] = qw.z;
            q[3] = qw.w;
            const uint2 sv = __ldg(reinterpret_cast<const uint2*>(s_base + static_cast<int64_t>(kt) * kN));
            s[0] = sv.x;
            s[1] = sv.y;
            if (xrow0 != nullptr) {
              bx[0] = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt * kTileK));
              bx[1] = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt * kTileK + 8));
            } else {
              bx[0] = 0u;
              bx[1] = 0u;
            }
          };

      if constexpr (kNvfp4) {
        load_nvfp4_1g(q0, s0, bx0_a, 0);
        int kt = 0;
        for (; kt + 1 < kPerWarp; kt += 2) {
          load_nvfp4_1g(q1, s1, bx0_b, kt + 1);
          dequant_and_mma_1g<true>(q0, s0, bx0_a[0], bx0_a[1], acc0);
          if (kt + 2 < kPerWarp) {
            load_nvfp4_1g(q0, s0, bx0_a, kt + 2);
          }
          dequant_and_mma_1g<true>(q1, s1, bx0_b[0], bx0_b[1], acc0);
        }
        if constexpr (kPerWarp & 1) {
          dequant_and_mma_1g<true>(q0, s0, bx0_a[0], bx0_a[1], acc0);
        }
      } else {
        auto load_mxfp8_q_1g = [&](uint32_t (&q)[L::kWordsPerLane], uint32_t (&bx)[2], int kt) {
          const uint4* wp = reinterpret_cast<const uint4*>(w_base + static_cast<int64_t>(kt) * kNTiles * L::kTileWords);
          const uint4 qw0 = ldg_weight_u4(wp);
          const uint4 qw1 = ldg_weight_u4(wp + 1);
          q[0] = qw0.x;
          q[1] = qw0.y;
          q[2] = qw0.z;
          q[3] = qw0.w;
          q[4] = qw1.x;
          q[5] = qw1.y;
          q[6] = qw1.z;
          q[7] = qw1.w;
          if (xrow0 != nullptr) {
            bx[0] = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt * kTileK));
            bx[1] = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt * kTileK + 8));
          } else {
            bx[0] = 0u;
            bx[1] = 0u;
          }
        };
        auto load_mxfp8_s = [&](uint32_t (&s)[L::kScaleWords], int pair_idx) {
          const uint4 sv = __ldg(reinterpret_cast<const uint4*>(s_base + static_cast<int64_t>(pair_idx) * kN * 2));
          s[0] = sv.x;
          s[1] = sv.y;
          s[2] = sv.z;
          s[3] = sv.w;
        };

        load_mxfp8_q_1g(q0, bx0_a, 0);
        load_mxfp8_s(s0, 0);
        constexpr int kPairs = kPerWarp / 2;
        for (int p = 0; p < kPairs; ++p) {
          load_mxfp8_q_1g(q1, bx0_b, 2 * p + 1);
          dequant_and_mma_1g<false>(q0, s0, bx0_a[0], bx0_a[1], acc0);
          if (p + 1 < kPairs) {
            load_mxfp8_q_1g(q0, bx0_a, 2 * (p + 1));
            load_mxfp8_s(s1, p + 1);
          }
          dequant_and_mma_1g<false>(q1, s0, bx0_b[0], bx0_b[1], acc0);
          if (p + 1 < kPairs) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
              s0[i] = s1[i];
          }
        }
      }

      store_group(acc0, 0, m_rows);
    } else {
      // 9..16 rows: load and dequantize weights once across both 8-row groups.
      const __nv_bfloat16* xrow1 = nullptr;
      if constexpr (kInputSorted) {
        if (8 + g < m_rows) {
          xrow1 = x + static_cast<int64_t>(row0 + 8 + g) * kK + k_first * kTileK + 2 * t;
        }
      } else {
        const int r_src1 = (lane < 8 && 8 + lane < m_rows) ? local_dst2src[row0 + 8 + lane] : -1;
        const int src1 = __shfl_sync(0xFFFFFFFFu, r_src1, g);
        if (src1 >= 0) {
          xrow1 = x + static_cast<int64_t>(src1 / top_k) * kK + k_first * kTileK + 2 * t;
        }
      }

      float acc0[4][4] = {};
      float acc1[4][4] = {};
      uint32_t q0[L::kWordsPerLane], q1[L::kWordsPerLane];
      uint32_t s0[L::kScaleWords], s1[L::kScaleWords];
      uint32_t bx0_a[2], bx0_b[2];
      uint32_t bx1_a[2], bx1_b[2];

      auto load_nvfp4_2g = [&](uint32_t (&q)[L::kWordsPerLane],
                               uint32_t (&s)[L::kScaleWords],
                               uint32_t (&bx0)[2],
                               uint32_t (&bx1)[2],
                               int kt) {
        const uint4 qw =
            ldg_weight_u4(reinterpret_cast<const uint4*>(w_base + static_cast<int64_t>(kt) * kNTiles * L::kTileWords));
        q[0] = qw.x;
        q[1] = qw.y;
        q[2] = qw.z;
        q[3] = qw.w;
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(s_base + static_cast<int64_t>(kt) * kN));
        s[0] = sv.x;
        s[1] = sv.y;
        if (xrow0 != nullptr) {
          bx0[0] = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt * kTileK));
          bx0[1] = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt * kTileK + 8));
        } else {
          bx0[0] = 0u;
          bx0[1] = 0u;
        }
        if (xrow1 != nullptr) {
          bx1[0] = __ldg(reinterpret_cast<const uint32_t*>(xrow1 + kt * kTileK));
          bx1[1] = __ldg(reinterpret_cast<const uint32_t*>(xrow1 + kt * kTileK + 8));
        } else {
          bx1[0] = 0u;
          bx1[1] = 0u;
        }
      };

      if constexpr (kNvfp4) {
        load_nvfp4_2g(q0, s0, bx0_a, bx1_a, 0);
        int kt = 0;
        for (; kt + 1 < kPerWarp; kt += 2) {
          load_nvfp4_2g(q1, s1, bx0_b, bx1_b, kt + 1);
          dequant_and_mma_2g<true>(q0, s0, bx0_a[0], bx0_a[1], bx1_a[0], bx1_a[1], acc0, acc1);
          if (kt + 2 < kPerWarp) {
            load_nvfp4_2g(q0, s0, bx0_a, bx1_a, kt + 2);
          }
          dequant_and_mma_2g<true>(q1, s1, bx0_b[0], bx0_b[1], bx1_b[0], bx1_b[1], acc0, acc1);
        }
        if constexpr (kPerWarp & 1) {
          dequant_and_mma_2g<true>(q0, s0, bx0_a[0], bx0_a[1], bx1_a[0], bx1_a[1], acc0, acc1);
        }
      } else {
        auto load_mxfp8_q_2g = [&](uint32_t (&q)[L::kWordsPerLane], uint32_t (&bx0)[2], uint32_t (&bx1)[2], int kt) {
          const uint4* wp = reinterpret_cast<const uint4*>(w_base + static_cast<int64_t>(kt) * kNTiles * L::kTileWords);
          const uint4 qw0 = ldg_weight_u4(wp);
          const uint4 qw1 = ldg_weight_u4(wp + 1);
          q[0] = qw0.x;
          q[1] = qw0.y;
          q[2] = qw0.z;
          q[3] = qw0.w;
          q[4] = qw1.x;
          q[5] = qw1.y;
          q[6] = qw1.z;
          q[7] = qw1.w;
          if (xrow0 != nullptr) {
            bx0[0] = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt * kTileK));
            bx0[1] = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt * kTileK + 8));
          } else {
            bx0[0] = 0u;
            bx0[1] = 0u;
          }
          if (xrow1 != nullptr) {
            bx1[0] = __ldg(reinterpret_cast<const uint32_t*>(xrow1 + kt * kTileK));
            bx1[1] = __ldg(reinterpret_cast<const uint32_t*>(xrow1 + kt * kTileK + 8));
          } else {
            bx1[0] = 0u;
            bx1[1] = 0u;
          }
        };
        auto load_mxfp8_s = [&](uint32_t (&s)[L::kScaleWords], int pair_idx) {
          const uint4 sv = __ldg(reinterpret_cast<const uint4*>(s_base + static_cast<int64_t>(pair_idx) * kN * 2));
          s[0] = sv.x;
          s[1] = sv.y;
          s[2] = sv.z;
          s[3] = sv.w;
        };

        load_mxfp8_q_2g(q0, bx0_a, bx1_a, 0);
        load_mxfp8_s(s0, 0);
        constexpr int kPairs = kPerWarp / 2;
        for (int p = 0; p < kPairs; ++p) {
          load_mxfp8_q_2g(q1, bx0_b, bx1_b, 2 * p + 1);
          dequant_and_mma_2g<false>(q0, s0, bx0_a[0], bx0_a[1], bx1_a[0], bx1_a[1], acc0, acc1);
          if (p + 1 < kPairs) {
            load_mxfp8_q_2g(q0, bx0_a, bx1_a, 2 * (p + 1));
            load_mxfp8_s(s1, p + 1);
          }
          dequant_and_mma_2g<false>(q1, s0, bx0_b[0], bx0_b[1], bx1_b[0], bx1_b[1], acc0, acc1);
          if (p + 1 < kPairs) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
              s0[i] = s1[i];
          }
        }
      }

      store_group(acc0, 0, 8);
      store_group(acc1, 8, m_rows - 8);
    }
  }
}

template <bool kNvfp4, bool kInputSorted, int kN, int kK, int kWarps, bool kUsePDL>
void run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView scales,
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView m_block_expert,
    tvm::ffi::TensorView m_block_row0,
    tvm::ffi::TensorView m_block_rows,
    tvm::ffi::TensorView num_m_blocks,
    tvm::ffi::TensorView local_dst2src,
    int64_t max_m_blocks,
    int32_t top_k) {
  using namespace host;
  using ScaleT = std::conditional_t<kNvfp4, fp8_e4m3_t, bf16_t>;
  constexpr int64_t kExpertWords = static_cast<int64_t>(kK) * kN / (kNvfp4 ? 8 : 4);
  constexpr int64_t kExpertScales = static_cast<int64_t>(kK) / (kNvfp4 ? 16 : 32) * kN;
  constexpr uintptr_t kScaleAlign = kNvfp4 ? 8 : 16;

  CHECK_HOST(top_k > 0) << top_k;

  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({-1, kK}).with_dtype<bf16_t>().with_device(device).ensure_alignment(4).verify(x);
  TensorMatcher({-1, kN}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(y);
  TensorMatcher({-1, -1, -1}).with_dtype<int32_t>().with_device(device).verify(weight);
  TensorMatcher({-1, -1, -1}).with_dtype<ScaleT>().with_device(device).verify(scales);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(m_block_expert);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(m_block_row0);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(m_block_rows);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(num_m_blocks);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(local_dst2src);

  CHECK_HOST(std::bit_cast<uintptr_t>(weight.data_ptr()) % 16 == 0);
  CHECK_HOST(std::bit_cast<uintptr_t>(scales.data_ptr()) % kScaleAlign == 0);
  CHECK_HOST(weight.size(1) * weight.size(2) == kExpertWords);
  CHECK_HOST(scales.size(0) == weight.size(0) && scales.size(1) * scales.size(2) == kExpertScales);

  const auto x_rows = x.size(0);
  const auto y_rows = y.size(0);
  if constexpr (kInputSorted) {
    CHECK_HOST(x_rows >= y_rows) << x_rows << ' ' << y_rows;
  } else {
    CHECK_HOST(local_dst2src.size(0) >= y_rows) << local_dst2src.size(0) << ' ' << y_rows;
    CHECK_HOST(x_rows * top_k >= y_rows) << x_rows << ' ' << top_k << ' ' << y_rows;
  }

  if (max_m_blocks <= 0) return;
  CHECK_HOST(
      m_block_expert.size(0) >= max_m_blocks && m_block_row0.size(0) >= max_m_blocks &&
      m_block_rows.size(0) >= max_m_blocks)
      << max_m_blocks;
  CHECK_HOST(y_rows > 0 && weight.size(0) > 0) << y_rows << ' ' << weight.size(0);

  constexpr auto kernel = marlin_decode_kernel<kNvfp4, kInputSorted, kN, kK, kWarps, kUsePDL>;
  static const auto bps = runtime::get_blocks_per_sm(kernel, kWarps * 32, 0);
  const auto max_resident_blocks = runtime::get_sm_count(x.device().device_id) * (bps > 0 ? bps : 1u);

  const auto max_items = max_m_blocks * (kN / kTileN);
  const auto grid = static_cast<unsigned>(std::min<int64_t>(max_items, max_resident_blocks));

  host::LaunchKernel(grid, kWarps * 32, x.device())
      .config({.use_pdl = kUsePDL})(
          kernel,
          static_cast<const __nv_bfloat16*>(x.data_ptr()),
          static_cast<const uint32_t*>(weight.data_ptr()),
          static_cast<const uint8_t*>(scales.data_ptr()),
          static_cast<__nv_bfloat16*>(y.data_ptr()),
          static_cast<const int*>(m_block_expert.data_ptr()),
          static_cast<const int*>(m_block_row0.data_ptr()),
          static_cast<const int*>(m_block_rows.data_ptr()),
          static_cast<const int*>(num_m_blocks.data_ptr()),
          static_cast<const int*>(local_dst2src.data_ptr()),
          static_cast<int>(top_k));
}

}  // namespace sglang::marlin_moe_decode_sm90
