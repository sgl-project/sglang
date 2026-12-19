// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>
#include <cuda_bf16.h>
#include <math_constants.h>

namespace sglang::suffix_attention_merge_sm100 {

using device::PDLTriggerSecondary;
using device::PDLWaitPrimary;

inline constexpr int kHeadDim = 128;
inline constexpr int kSmemStride = 136;
inline constexpr int kWarps = 8;
inline constexpr int kThreads = kWarps * 32;
inline constexpr float kLog2E = 1.4426950408889634f;

SGL_DEVICE float ex2_approx_ftz(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1\x3b" : "=f"(y) : "f"(x));
  return y;
}

SGL_DEVICE uint32_t pack_bf16x2_rn(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}

SGL_DEVICE uint4 ld_cs_u4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4]\x3b"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

SGL_DEVICE void st_cs_u4(void* ptr, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4}\x3b"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

SGL_DEVICE float4 ld_cs_f4(const void* ptr) {
  float4 v;
  asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4]\x3b"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(ptr));
  return v;
}

SGL_DEVICE void mma_m16n8k16_bf16(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}\x3b"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int kGPerCta, bool kMultiRow>
struct SuffixSmem {
  static constexpr int kRows = kMultiRow ? 32 : 16;
  static constexpr int kNIter = kMultiRow ? 4 : 2;
  static constexpr int kRowTiles = kMultiRow ? 2 : 1;

  union {
    struct {
      __nv_bfloat16 k[kRows][kSmemStride];
      __nv_bfloat16 v[kRows][kSmemStride];
      __nv_bfloat16 q[kGPerCta][kRows][kSmemStride];
    } kvq;
    float suf_o[kGPerCta][kRows][kHeadDim];
  } main;

  uint32_t s_p_lo[kGPerCta][kRowTiles][kNIter][32];
  uint32_t s_p_hi[kGPerCta][kRowTiles][kNIter][32];
  uint32_t s_mask[kRows];
  float s_smax[kGPerCta][kRows];
  float s_sden[kGPerCta][kRows];
};

// Each CTA handles all w_req <= 32 rows across kGPerCta Q heads sharing one
// KV head (head_dim == 128). Suffix K and V are loaded once per CTA and merged
// across all (row, head) pairs via 16-lane coalesced streaming loads and stores.
template <bool kUsePDL, bool kPartBf16, bool kDualKvDirect, bool kHasDynSplits, int kGPerCta, bool kMultiRow>
__global__ __launch_bounds__(kThreads, 4) void fused_static_mask_suffix_combine_d128_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ v_ptr,
    const uint8_t* __restrict__ mask_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    const float* __restrict__ prefix_lse_ptr,
    const void* __restrict__ out_part_ptr,
    const float* __restrict__ lse_part_ptr,
    const int32_t* __restrict__ num_splits_dyn_ptr,
    float scale,
    int64_t q_st_t,
    int64_t q_st_h,
    int64_t k_st_t,
    int64_t k_st_h,
    int64_t v_st_t,
    int64_t v_st_h,
    int64_t m_st_r,
    int64_t m_st_c,
    int64_t o_st_t,
    int64_t o_st_h,
    int64_t pl_st_b,
    int64_t pl_st_h,
    int64_t pl_st_t,
    int64_t op_st_s,
    int64_t op_st_b,
    int64_t op_st_t,
    int64_t op_st_h,
    int64_t lp_st_s,
    int64_t lp_st_b,
    int64_t lp_st_h,
    int64_t lp_st_t,
    int64_t ns_stride,
    int w_req,
    int gqa_ratio,
    int max_splits) {
  constexpr int kRows = kMultiRow ? 32 : 16;
  constexpr int kRowTiles = kMultiRow ? 2 : 1;
  constexpr int kNIter = kMultiRow ? 4 : 2;
  constexpr int kKSteps = kMultiRow ? 2 : 1;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  auto& smem = *reinterpret_cast<SuffixSmem<kGPerCta, kMultiRow>*>(smem_raw);

  const int b = static_cast<int>(blockIdx.x);
  const int qh0 = static_cast<int>(blockIdx.y) * kGPerCta;
  const int kv_head = qh0 / gqa_ratio;
  const int64_t req_base = static_cast<int64_t>(b) * w_req;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  if (tid < kRows) {
    uint32_t bits = 0u;
    if (tid < w_req) {
      const uint8_t* mrow = mask_ptr + static_cast<int64_t>(tid) * m_st_r;
      for (int c = 0; c < w_req; ++c) {
        if (mrow[static_cast<int64_t>(c) * m_st_c] != 0u) {
          bits |= (1u << c);
        }
      }
    }
    smem.s_mask[tid] = bits;
  }

  const int row0 = tid >> 4;
  const int d0_ld = (tid & 15) * 8;
  const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);

#pragma unroll
  for (int rt = 0; rt < kRowTiles; ++rt) {
    const int r = rt * 16 + row0;
    const bool valid = (r < w_req);
    const int64_t tok = req_base + r;
    if (valid) {
      *reinterpret_cast<uint4*>(&smem.main.kvq.k[r][d0_ld]) =
          __ldg(reinterpret_cast<const uint4*>(k_ptr + tok * k_st_t + static_cast<int64_t>(kv_head) * k_st_h + d0_ld));
      *reinterpret_cast<uint4*>(&smem.main.kvq.v[r][d0_ld]) =
          __ldg(reinterpret_cast<const uint4*>(v_ptr + tok * v_st_t + static_cast<int64_t>(kv_head) * v_st_h + d0_ld));
    } else {
      *reinterpret_cast<uint4*>(&smem.main.kvq.k[r][d0_ld]) = zero_u4;
      *reinterpret_cast<uint4*>(&smem.main.kvq.v[r][d0_ld]) = zero_u4;
    }
#pragma unroll
    for (int h = 0; h < kGPerCta; ++h) {
      if (valid) {
        *reinterpret_cast<uint4*>(&smem.main.kvq.q[h][r][d0_ld]) =
            ld_cs_u4(q_ptr + tok * q_st_t + static_cast<int64_t>(qh0 + h) * q_st_h + d0_ld);
      } else {
        *reinterpret_cast<uint4*>(&smem.main.kvq.q[h][r][d0_ld]) = zero_u4;
      }
    }
  }
  __syncthreads();

  // Compute S = Q @ K^T and softmax across kGPerCta * kRowTiles tiles in parallel.
  constexpr int kQkWarps = kGPerCta * kRowTiles;
  if (warp < kQkWarps) {
    const int h = warp % kGPerCta;
    const int rt = warp / kGPerCta;
    const int r_off = rt * 16;
    float s_acc[kNIter][4] = {{0.0f}};
#pragma unroll
    for (int kk = 0; kk < kHeadDim; kk += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.main.kvq.q[h][r_off + g][kk + 2 * t]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.main.kvq.q[h][r_off + g + 8][kk + 2 * t]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.main.kvq.q[h][r_off + g][kk + 2 * t + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.main.kvq.q[h][r_off + g + 8][kk + 2 * t + 8]);
#pragma unroll
      for (int ni = 0; ni < kNIter; ++ni) {
        const int kn = ni * 8 + g;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.main.kvq.k[kn][kk + 2 * t]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.main.kvq.k[kn][kk + 2 * t + 8]);
        mma_m16n8k16_bf16(s_acc[ni][0], s_acc[ni][1], s_acc[ni][2], s_acc[ni][3], a0, a1, a2, a3, b0, b1);
      }
    }

    const uint32_t m_lo = smem.s_mask[r_off + g];
    const uint32_t m_hi = smem.s_mask[r_off + g + 8];
    float max_lo = -CUDART_INF_F;
    float max_hi = -CUDART_INF_F;
#pragma unroll
    for (int ni = 0; ni < kNIter; ++ni) {
      const int c0 = ni * 8 + 2 * t;
      const int c1 = c0 + 1;
      s_acc[ni][0] = ((m_lo >> c0) & 1u) ? (s_acc[ni][0] * scale) : -CUDART_INF_F;
      s_acc[ni][1] = ((m_lo >> c1) & 1u) ? (s_acc[ni][1] * scale) : -CUDART_INF_F;
      s_acc[ni][2] = ((m_hi >> c0) & 1u) ? (s_acc[ni][2] * scale) : -CUDART_INF_F;
      s_acc[ni][3] = ((m_hi >> c1) & 1u) ? (s_acc[ni][3] * scale) : -CUDART_INF_F;
      max_lo = fmaxf(max_lo, fmaxf(s_acc[ni][0], s_acc[ni][1]));
      max_hi = fmaxf(max_hi, fmaxf(s_acc[ni][2], s_acc[ni][3]));
    }
    max_lo = fmaxf(max_lo, __shfl_xor_sync(0xFFFFFFFFu, max_lo, 1));
    max_lo = fmaxf(max_lo, __shfl_xor_sync(0xFFFFFFFFu, max_lo, 2));
    max_hi = fmaxf(max_hi, __shfl_xor_sync(0xFFFFFFFFu, max_hi, 1));
    max_hi = fmaxf(max_hi, __shfl_xor_sync(0xFFFFFFFFu, max_hi, 2));

    const float safe_lo = (max_lo > -1e30f) ? max_lo : 0.0f;
    const float safe_hi = (max_hi > -1e30f) ? max_hi : 0.0f;
    float sum_lo = 0.0f;
    float sum_hi = 0.0f;
#pragma unroll
    for (int ni = 0; ni < kNIter; ++ni) {
      const float e0 = (s_acc[ni][0] > -1e30f) ? ex2_approx_ftz((s_acc[ni][0] - safe_lo) * kLog2E) : 0.0f;
      const float e1 = (s_acc[ni][1] > -1e30f) ? ex2_approx_ftz((s_acc[ni][1] - safe_lo) * kLog2E) : 0.0f;
      const float e2 = (s_acc[ni][2] > -1e30f) ? ex2_approx_ftz((s_acc[ni][2] - safe_hi) * kLog2E) : 0.0f;
      const float e3 = (s_acc[ni][3] > -1e30f) ? ex2_approx_ftz((s_acc[ni][3] - safe_hi) * kLog2E) : 0.0f;
      sum_lo += e0 + e1;
      sum_hi += e2 + e3;
      smem.s_p_lo[h][rt][ni][lane] = pack_bf16x2_rn(e0, e1);
      smem.s_p_hi[h][rt][ni][lane] = pack_bf16x2_rn(e2, e3);
    }
    sum_lo += __shfl_xor_sync(0xFFFFFFFFu, sum_lo, 1);
    sum_lo += __shfl_xor_sync(0xFFFFFFFFu, sum_lo, 2);
    sum_hi += __shfl_xor_sync(0xFFFFFFFFu, sum_hi, 1);
    sum_hi += __shfl_xor_sync(0xFFFFFFFFu, sum_hi, 2);

    if (t == 0) {
      smem.s_smax[h][r_off + g] = max_lo;
      smem.s_smax[h][r_off + g + 8] = max_hi;
      smem.s_sden[h][r_off + g] = sum_lo;
      smem.s_sden[h][r_off + g + 8] = sum_hi;
    }
  }
  __syncthreads();

  // All 8 warps compute O_suf = P @ V across kGPerCta heads and kRowTiles row tiles,
  // reusing loaded V operands across all heads and row tiles.
  float o_acc[kRowTiles][kGPerCta][2][4];
#pragma unroll
  for (int rt = 0; rt < kRowTiles; ++rt) {
#pragma unroll
    for (int h = 0; h < kGPerCta; ++h) {
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        o_acc[rt][h][sub][0] = 0.0f;
        o_acc[rt][h][sub][1] = 0.0f;
        o_acc[rt][h][sub][2] = 0.0f;
        o_acc[rt][h][sub][3] = 0.0f;
      }
    }
  }
#pragma unroll
  for (int ks = 0; ks < kKSteps; ++ks) {
    const int vk0 = ks * 16 + 2 * t;
    const int vk1 = vk0 + 1;
    const int vk2 = ks * 16 + 2 * t + 8;
    const int vk3 = vk2 + 1;
    uint32_t bv0[2], bv1[2];
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int d = (warp * 2 + sub) * 8 + g;
      const uint16_t v0 = *reinterpret_cast<const uint16_t*>(&smem.main.kvq.v[vk0][d]);
      const uint16_t v1 = *reinterpret_cast<const uint16_t*>(&smem.main.kvq.v[vk1][d]);
      const uint16_t v2 = *reinterpret_cast<const uint16_t*>(&smem.main.kvq.v[vk2][d]);
      const uint16_t v3 = *reinterpret_cast<const uint16_t*>(&smem.main.kvq.v[vk3][d]);
      bv0[sub] = static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16);
      bv1[sub] = static_cast<uint32_t>(v2) | (static_cast<uint32_t>(v3) << 16);
    }
#pragma unroll
    for (int rt = 0; rt < kRowTiles; ++rt) {
#pragma unroll
      for (int h = 0; h < kGPerCta; ++h) {
        const uint32_t a0 = smem.s_p_lo[h][rt][ks * 2][lane];
        const uint32_t a1 = smem.s_p_hi[h][rt][ks * 2][lane];
        const uint32_t a2 = smem.s_p_lo[h][rt][ks * 2 + 1][lane];
        const uint32_t a3 = smem.s_p_hi[h][rt][ks * 2 + 1][lane];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          mma_m16n8k16_bf16(
              o_acc[rt][h][sub][0],
              o_acc[rt][h][sub][1],
              o_acc[rt][h][sub][2],
              o_acc[rt][h][sub][3],
              a0,
              a1,
              a2,
              a3,
              bv0[sub],
              bv1[sub]);
        }
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int rt = 0; rt < kRowTiles; ++rt) {
    const int r_off = rt * 16;
#pragma unroll
    for (int h = 0; h < kGPerCta; ++h) {
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int c0 = (warp * 2 + sub) * 8 + 2 * t;
        smem.main.suf_o[h][r_off + g][c0] = o_acc[rt][h][sub][0];
        smem.main.suf_o[h][r_off + g][c0 + 1] = o_acc[rt][h][sub][1];
        smem.main.suf_o[h][r_off + g + 8][c0] = o_acc[rt][h][sub][2];
        smem.main.suf_o[h][r_off + g + 8][c0 + 1] = o_acc[rt][h][sub][3];
      }
    }
  }
  __syncthreads();

  if constexpr (kUsePDL) {
    PDLWaitPrimary<kUsePDL>();
    PDLTriggerSecondary<kUsePDL>();
  }

  // Merge all (row, head) pairs across 16 16-lane subwarps.
  const int pair_id = tid >> 4;
  const int d_lane = lane & 15;
  const int d0 = d_lane * 8;
  const unsigned sub_mask = (lane < 16) ? 0x0000FFFFu : 0xFFFF0000u;
  const int raw_splits = kHasDynSplits ? num_splits_dyn_ptr[static_cast<int64_t>(b) * ns_stride] : max_splits;
  const int n_splits = (raw_splits < 0) ? 0 : ((raw_splits > max_splits) ? max_splits : raw_splits);
  const int total_pairs = w_req * kGPerCta;

  if (kDualKvDirect && (n_splits <= 1)) {
    for (int base = pair_id; base < total_pairs; base += 32) {
      const int idx0 = base;
      const int idx1 = base + 16;
      const bool v1 = (idx1 < total_pairs);

      const int r0 = idx0 / kGPerCta;
      const int h0 = idx0 - r0 * kGPerCta;
      const int qh_0 = qh0 + h0;
      const float plse0 = __ldg(
          prefix_lse_ptr + static_cast<int64_t>(b) * pl_st_b + static_cast<int64_t>(qh_0) * pl_st_h +
          static_cast<int64_t>(r0) * pl_st_t);
      const float smax0 = smem.s_smax[h0][r0];
      const float sden0 = smem.s_sden[h0][r0];
      const bool hp0 = isfinite(plse0) && (plse0 > -1e30f);
      const float gmax0 = hp0 ? fmaxf(plse0, smax0) : smax0;
      const float pw0 = hp0 ? ex2_approx_ftz((plse0 - gmax0) * kLog2E) : 0.0f;
      const float sw0 = (smax0 > -1e30f) ? ex2_approx_ftz((smax0 - gmax0) * kLog2E) : 0.0f;

      int r1 = 0, h1 = 0, qh_1 = 0;
      float pw1 = 0.0f, sw1 = 0.0f, sden1 = 0.0f;
      if (v1) {
        r1 = idx1 / kGPerCta;
        h1 = idx1 - r1 * kGPerCta;
        qh_1 = qh0 + h1;
        const float plse1 = __ldg(
            prefix_lse_ptr + static_cast<int64_t>(b) * pl_st_b + static_cast<int64_t>(qh_1) * pl_st_h +
            static_cast<int64_t>(r1) * pl_st_t);
        const float smax1 = smem.s_smax[h1][r1];
        sden1 = smem.s_sden[h1][r1];
        const bool hp1 = isfinite(plse1) && (plse1 > -1e30f);
        const float gmax1 = hp1 ? fmaxf(plse1, smax1) : smax1;
        pw1 = hp1 ? ex2_approx_ftz((plse1 - gmax1) * kLog2E) : 0.0f;
        sw1 = (smax1 > -1e30f) ? ex2_approx_ftz((smax1 - gmax1) * kLog2E) : 0.0f;
      }

      __nv_bfloat16* out0_p = out_ptr + (req_base + r0) * o_st_t + static_cast<int64_t>(qh_0) * o_st_h + d0;
      __nv_bfloat16* out1_p =
          v1 ? (out_ptr + (req_base + r1) * o_st_t + static_cast<int64_t>(qh_1) * o_st_h + d0) : nullptr;

      uint4 pv0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 pv1 = make_uint4(0u, 0u, 0u, 0u);
      if (pw0 > 0.0f) pv0 = ld_cs_u4(out0_p);
      if (v1 && pw1 > 0.0f) pv1 = ld_cs_u4(out1_p);

      {
        const float4 so0 = *reinterpret_cast<const float4*>(&smem.main.suf_o[h0][r0][d0]);
        const float4 so1 = *reinterpret_cast<const float4*>(&smem.main.suf_o[h0][r0][d0 + 4]);
        float acc[8] = {
            so0.x * sw0, so0.y * sw0, so0.z * sw0, so0.w * sw0, so1.x * sw0, so1.y * sw0, so1.z * sw0, so1.w * sw0};
        if (pw0 > 0.0f) {
          const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&pv0);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(pb[i]);
            acc[2 * i] = fmaf(f.x, pw0, acc[2 * i]);
            acc[2 * i + 1] = fmaf(f.y, pw0, acc[2 * i + 1]);
          }
        }
        const float denom = pw0 + sden0 * sw0;
        const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        uint4 out_u4;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_u4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          ob[i] = __floats2bfloat162_rn(acc[2 * i] * inv_d, acc[2 * i + 1] * inv_d);
        }
        st_cs_u4(out0_p, out_u4);
      }
      if (v1) {
        const float4 so0 = *reinterpret_cast<const float4*>(&smem.main.suf_o[h1][r1][d0]);
        const float4 so1 = *reinterpret_cast<const float4*>(&smem.main.suf_o[h1][r1][d0 + 4]);
        float acc[8] = {
            so0.x * sw1, so0.y * sw1, so0.z * sw1, so0.w * sw1, so1.x * sw1, so1.y * sw1, so1.z * sw1, so1.w * sw1};
        if (pw1 > 0.0f) {
          const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&pv1);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(pb[i]);
            acc[2 * i] = fmaf(f.x, pw1, acc[2 * i]);
            acc[2 * i + 1] = fmaf(f.y, pw1, acc[2 * i + 1]);
          }
        }
        const float denom = pw1 + sden1 * sw1;
        const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        uint4 out_u4;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_u4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          ob[i] = __floats2bfloat162_rn(acc[2 * i] * inv_d, acc[2 * i + 1] * inv_d);
        }
        st_cs_u4(out1_p, out_u4);
      }
    }
  } else {
    for (int idx = pair_id; idx < total_pairs; idx += 16) {
      const int r = idx / kGPerCta;
      const int h = idx - r * kGPerCta;
      const int qh = qh0 + h;
      const float smax = smem.s_smax[h][r];
      const float sden = smem.s_sden[h][r];
      const bool has_suf = smax > -1e30f;

      const float* lp_base = lse_part_ptr + static_cast<int64_t>(b) * lp_st_b + static_cast<int64_t>(qh) * lp_st_h +
                             static_cast<int64_t>(r) * lp_st_t;
      float lse0 = -CUDART_INF_F;
      float lse1 = -CUDART_INF_F;
      if (d_lane < n_splits) {
        const float v = __ldg(lp_base + static_cast<int64_t>(d_lane) * lp_st_s);
        if (isfinite(v) && v > -1e30f) lse0 = v;
      }
      if (d_lane + 16 < n_splits) {
        const float v = __ldg(lp_base + static_cast<int64_t>(d_lane + 16) * lp_st_s);
        if (isfinite(v) && v > -1e30f) lse1 = v;
      }

      float gmax = fmaxf(smax, fmaxf(lse0, lse1));
      gmax = fmaxf(gmax, __shfl_xor_sync(sub_mask, gmax, 8, 16));
      gmax = fmaxf(gmax, __shfl_xor_sync(sub_mask, gmax, 4, 16));
      gmax = fmaxf(gmax, __shfl_xor_sync(sub_mask, gmax, 2, 16));
      gmax = fmaxf(gmax, __shfl_xor_sync(sub_mask, gmax, 1, 16));

      const float sw = has_suf ? ex2_approx_ftz((smax - gmax) * kLog2E) : 0.0f;
      const float4 so0 = *reinterpret_cast<const float4*>(&smem.main.suf_o[h][r][d0]);
      const float4 so1 = *reinterpret_cast<const float4*>(&smem.main.suf_o[h][r][d0 + 4]);
      float acc[8] = {so0.x * sw, so0.y * sw, so0.z * sw, so0.w * sw, so1.x * sw, so1.y * sw, so1.z * sw, so1.w * sw};
      float denom = sden * sw;

      const float beta0 = (lse0 > -1e30f) ? ex2_approx_ftz((lse0 - gmax) * kLog2E) : 0.0f;
      const float beta1 = (lse1 > -1e30f) ? ex2_approx_ftz((lse1 - gmax) * kLog2E) : 0.0f;
      const int64_t op_base_off = static_cast<int64_t>(b) * op_st_b + static_cast<int64_t>(r) * op_st_t +
                                  static_cast<int64_t>(qh) * op_st_h + d0;

      const int lim0 = (n_splits < 16) ? n_splits : 16;
      if constexpr (kPartBf16) {
        int s = 0;
        for (; s + 1 < lim0; s += 2) {
          const float bs0 = __shfl_sync(sub_mask, beta0, s, 16);
          const float bs1 = __shfl_sync(sub_mask, beta0, s + 1, 16);
          uint4 pv0 = make_uint4(0u, 0u, 0u, 0u);
          uint4 pv1 = make_uint4(0u, 0u, 0u, 0u);
          if (bs0 > 0.0f) {
            pv0 = ld_cs_u4(
                static_cast<const __nv_bfloat16*>(out_part_ptr) + static_cast<int64_t>(s) * op_st_s + op_base_off);
          }
          if (bs1 > 0.0f) {
            pv1 = ld_cs_u4(
                static_cast<const __nv_bfloat16*>(out_part_ptr) + static_cast<int64_t>(s + 1) * op_st_s + op_base_off);
          }
          if (bs0 > 0.0f) {
            denom += bs0;
            const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&pv0);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float2 f = __bfloat1622float2(pb[i]);
              acc[2 * i] = fmaf(f.x, bs0, acc[2 * i]);
              acc[2 * i + 1] = fmaf(f.y, bs0, acc[2 * i + 1]);
            }
          }
          if (bs1 > 0.0f) {
            denom += bs1;
            const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&pv1);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float2 f = __bfloat1622float2(pb[i]);
              acc[2 * i] = fmaf(f.x, bs1, acc[2 * i]);
              acc[2 * i + 1] = fmaf(f.y, bs1, acc[2 * i + 1]);
            }
          }
        }
        if (s < lim0) {
          const float bs = __shfl_sync(sub_mask, beta0, s, 16);
          if (bs > 0.0f) {
            denom += bs;
            const uint4 pv = ld_cs_u4(
                static_cast<const __nv_bfloat16*>(out_part_ptr) + static_cast<int64_t>(s) * op_st_s + op_base_off);
            const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&pv);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float2 f = __bfloat1622float2(pb[i]);
              acc[2 * i] = fmaf(f.x, bs, acc[2 * i]);
              acc[2 * i + 1] = fmaf(f.y, bs, acc[2 * i + 1]);
            }
          }
        }
        for (int s2 = 16; s2 < n_splits; ++s2) {
          const float bs = __shfl_sync(sub_mask, beta1, s2 - 16, 16);
          if (bs > 0.0f) {
            denom += bs;
            const uint4 pv = ld_cs_u4(
                static_cast<const __nv_bfloat16*>(out_part_ptr) + static_cast<int64_t>(s2) * op_st_s + op_base_off);
            const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&pv);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float2 f = __bfloat1622float2(pb[i]);
              acc[2 * i] = fmaf(f.x, bs, acc[2 * i]);
              acc[2 * i + 1] = fmaf(f.y, bs, acc[2 * i + 1]);
            }
          }
        }
      } else {
        for (int s = 0; s < lim0; ++s) {
          const float bs = __shfl_sync(sub_mask, beta0, s, 16);
          if (bs > 0.0f) {
            denom += bs;
            const float* fp = static_cast<const float*>(out_part_ptr) + static_cast<int64_t>(s) * op_st_s + op_base_off;
            const float4 p0 = ld_cs_f4(fp);
            const float4 p1 = ld_cs_f4(fp + 4);
            acc[0] = fmaf(p0.x, bs, acc[0]);
            acc[1] = fmaf(p0.y, bs, acc[1]);
            acc[2] = fmaf(p0.z, bs, acc[2]);
            acc[3] = fmaf(p0.w, bs, acc[3]);
            acc[4] = fmaf(p1.x, bs, acc[4]);
            acc[5] = fmaf(p1.y, bs, acc[5]);
            acc[6] = fmaf(p1.z, bs, acc[6]);
            acc[7] = fmaf(p1.w, bs, acc[7]);
          }
        }
        for (int s = 16; s < n_splits; ++s) {
          const float bs = __shfl_sync(sub_mask, beta1, s - 16, 16);
          if (bs > 0.0f) {
            denom += bs;
            const float* fp = static_cast<const float*>(out_part_ptr) + static_cast<int64_t>(s) * op_st_s + op_base_off;
            const float4 p0 = ld_cs_f4(fp);
            const float4 p1 = ld_cs_f4(fp + 4);
            acc[0] = fmaf(p0.x, bs, acc[0]);
            acc[1] = fmaf(p0.y, bs, acc[1]);
            acc[2] = fmaf(p0.z, bs, acc[2]);
            acc[3] = fmaf(p0.w, bs, acc[3]);
            acc[4] = fmaf(p1.x, bs, acc[4]);
            acc[5] = fmaf(p1.y, bs, acc[5]);
            acc[6] = fmaf(p1.z, bs, acc[6]);
            acc[7] = fmaf(p1.w, bs, acc[7]);
          }
        }
      }

      const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
      uint4 out_u4;
      __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_u4);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        ob[i] = __floats2bfloat162_rn(acc[2 * i] * inv_d, acc[2 * i + 1] * inv_d);
      }
      st_cs_u4(out_ptr + (req_base + r) * o_st_t + static_cast<int64_t>(qh) * o_st_h + d0, out_u4);
    }
  }
}

template <bool kUsePDL>
inline void fused_static_mask_suffix_combine_d128(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView v,
    tvm::ffi::TensorView mask,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView prefix_lse,
    tvm::ffi::TensorView out_part,
    tvm::ffi::TensorView lse_part,
    tvm::ffi::TensorView num_splits_dyn,
    double softmax_scale,
    int64_t bs,
    int64_t w_req,
    int64_t num_q_heads,
    int64_t gqa_ratio,
    int64_t g_per_cta,
    int64_t max_splits,
    int64_t pl_st_b,
    int64_t pl_st_h,
    int64_t pl_st_t,
    bool has_dyn_splits,
    bool dual_kv_direct_out) {
  using namespace host;
  if (bs <= 0 || w_req <= 0) return;
  const auto dev = q.device();
  auto same_dev = [dev](DLDevice d) { return d.device_type == dev.device_type && d.device_id == dev.device_id; };
  auto is_bf16 = [](DLDataType t) { return t.code == kDLBfloat && t.bits == 16 && t.lanes == 1; };
  auto is_f32 = [](DLDataType t) { return t.code == kDLFloat && t.bits == 32 && t.lanes == 1; };
  TVM_FFI_ICHECK(dev.device_type == kDLCUDA) << "q must be CUDA";
  TVM_FFI_ICHECK(
      same_dev(k.device()) && same_dev(v.device()) && same_dev(mask.device()) && same_dev(out.device()) &&
      same_dev(prefix_lse.device()) && same_dev(out_part.device()) && same_dev(lse_part.device()) &&
      same_dev(num_splits_dyn.device()))
      << "all tensors must be on the same CUDA device";
  TVM_FFI_ICHECK(is_bf16(q.dtype()) && is_bf16(k.dtype()) && is_bf16(v.dtype()) && is_bf16(out.dtype()))
      << "q, k, v, out must be bfloat16";
  TVM_FFI_ICHECK(mask.dtype().code == kDLUInt && mask.dtype().bits == 8 && mask.ndim() == 2) << "mask must be 2D uint8";
  TVM_FFI_ICHECK(is_f32(prefix_lse.dtype()) && is_f32(lse_part.dtype())) << "prefix_lse and lse_part must be float32";
  TVM_FFI_ICHECK(is_bf16(out_part.dtype()) || is_f32(out_part.dtype())) << "out_part must be bfloat16 or float32";
  TVM_FFI_ICHECK(
      q.ndim() == 3 && k.ndim() == 3 && v.ndim() == 3 && out.ndim() == 3 && out_part.ndim() == 5 &&
      lse_part.ndim() == 4)
      << "unexpected tensor rank";
  TVM_FFI_ICHECK(
      q.stride(2) == 1 && k.stride(2) == 1 && v.stride(2) == 1 && out.stride(2) == 1 && out_part.stride(4) == 1)
      << "last dim of q, k, v, out, out_part must be contiguous";
  TVM_FFI_ICHECK(
      w_req <= 32 && max_splits >= 1 && max_splits <= 32 && (g_per_cta == 1 || g_per_cta == 2) &&
      num_q_heads % g_per_cta == 0 && out_part.size(0) == max_splits && out_part.size(1) == bs &&
      out_part.size(2) == w_req && out_part.size(3) == num_q_heads && out_part.size(4) == 128 &&
      lse_part.size(0) == max_splits && lse_part.size(1) == bs && lse_part.size(2) == num_q_heads &&
      lse_part.size(3) == w_req)
      << "unsupported shape or g_per_cta";
  if (has_dyn_splits) {
    TVM_FFI_ICHECK(
        num_splits_dyn.ndim() == 1 && num_splits_dyn.size(0) >= bs && num_splits_dyn.dtype().code == kDLInt &&
        num_splits_dyn.dtype().bits == 32 && num_splits_dyn.dtype().lanes == 1)
        << "num_splits_dyn must be 1D int32 with length >= bs";
  }
  const bool part_bf16 = (out_part.dtype().code == kDLBfloat);
  const bool multi_row = (w_req > 16);
  const dim3 grid(static_cast<uint32_t>(bs), static_cast<uint32_t>(num_q_heads / g_per_cta), 1u);

  auto dispatch = [&]<bool kPB, bool kDK, bool kHD, int kG, bool kMR>() {
    constexpr std::size_t kSmemBytes = sizeof(SuffixSmem<kG, kMR>);
    constexpr auto kKernel = fused_static_mask_suffix_combine_d128_kernel<kUsePDL, kPB, kDK, kHD, kG, kMR>;
    if constexpr (kSmemBytes > 48 * 1024) {
      host::runtime::set_max_dynamic_smem_per_device<kKernel>(dev, kSmemBytes);
    }
    LaunchKernel(grid, kThreads, dev, kSmemBytes)
        .enable_pdl(kUsePDL)(
            kKernel,
            static_cast<const __nv_bfloat16*>(q.data_ptr()),
            static_cast<const __nv_bfloat16*>(k.data_ptr()),
            static_cast<const __nv_bfloat16*>(v.data_ptr()),
            static_cast<const uint8_t*>(mask.data_ptr()),
            static_cast<__nv_bfloat16*>(out.data_ptr()),
            static_cast<const float*>(prefix_lse.data_ptr()),
            out_part.data_ptr(),
            static_cast<const float*>(lse_part.data_ptr()),
            static_cast<const int32_t*>(num_splits_dyn.data_ptr()),
            static_cast<float>(softmax_scale),
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            v.stride(0),
            v.stride(1),
            mask.stride(0),
            mask.stride(1),
            out.stride(0),
            out.stride(1),
            pl_st_b,
            pl_st_h,
            pl_st_t,
            out_part.stride(0),
            out_part.stride(1),
            out_part.stride(2),
            out_part.stride(3),
            lse_part.stride(0),
            lse_part.stride(1),
            lse_part.stride(2),
            lse_part.stride(3),
            has_dyn_splits ? num_splits_dyn.stride(0) : int64_t{0},
            static_cast<int>(w_req),
            static_cast<int>(gqa_ratio),
            static_cast<int>(max_splits));
  };

  auto dispatch_mr = [&]<bool kPB, bool kDK, bool kHD, int kG>() {
    if (multi_row)
      dispatch.template operator()<kPB, kDK, kHD, kG, true>();
    else
      dispatch.template operator()<kPB, kDK, kHD, kG, false>();
  };

  auto dispatch_g = [&]<bool kPB, bool kDK, bool kHD>() {
    if (g_per_cta == 2) {
      dispatch_mr.template operator()<kPB, kDK, kHD, 2>();
    } else {
      dispatch_mr.template operator()<kPB, kDK, kHD, 1>();
    }
  };

  if (part_bf16) {
    if (dual_kv_direct_out) {
      if (has_dyn_splits)
        dispatch_g.template operator()<true, true, true>();
      else
        dispatch_g.template operator()<true, true, false>();
    } else {
      if (has_dyn_splits)
        dispatch_g.template operator()<true, false, true>();
      else
        dispatch_g.template operator()<true, false, false>();
    }
  } else {
    if (dual_kv_direct_out) {
      if (has_dyn_splits)
        dispatch_g.template operator()<false, true, true>();
      else
        dispatch_g.template operator()<false, true, false>();
    } else {
      if (has_dyn_splits)
        dispatch_g.template operator()<false, false, true>();
      else
        dispatch_g.template operator()<false, false, false>();
    }
  }
}

}  // namespace sglang::suffix_attention_merge_sm100
