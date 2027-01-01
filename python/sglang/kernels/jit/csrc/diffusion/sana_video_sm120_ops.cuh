// SPDX-License-Identifier: Apache-2.0
// Blackwell SM120 fused LinearAttention (split-FP32 TensorCore scores),
// RMSNorm, and cross-block LayerNorm+Modulate+Residual kernels for SANA-Video 3D DiT.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace sglang {

namespace sana_video_sm120_ops {

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ void
block_reduce_sum2_256(float v1, float v2, float* smem1, float* smem2, float& out1, float& out2) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v1 = warp_reduce_sum(v1);
  v2 = warp_reduce_sum(v2);
  if (lane == 0) {
    smem1[wid] = v1;
    smem2[wid] = v2;
  }
  __syncthreads();
  float s1 = (threadIdx.x < 8) ? smem1[threadIdx.x] : 0.0f;
  float s2 = (threadIdx.x < 8) ? smem2[threadIdx.x] : 0.0f;
  if (wid == 0) {
    s1 = warp_reduce_sum(s1);
    s2 = warp_reduce_sum(s2);
    if (lane == 0) {
      smem1[0] = s1;
      smem2[0] = s2;
    }
  }
  __syncthreads();
  out1 = smem1[0];
  out2 = smem2[0];
}

__device__ __forceinline__ float block_reduce_sum1_256(float v, float* smem) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v = warp_reduce_sum(v);
  if (lane == 0) {
    smem[wid] = v;
  }
  __syncthreads();
  float s = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
  if (wid == 0) {
    s = warp_reduce_sum(s);
    if (lane == 0) {
      smem[0] = s;
    }
  }
  __syncthreads();
  return smem[0];
}

__device__ __forceinline__ void load_bf16x8_ldg(const __nv_bfloat16* ptr, float out[8]) {
  const uint4 v = __ldg(reinterpret_cast<const uint4*>(ptr));
  const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(v2[i]);
    out[2 * i] = f.x;
    out[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ void store_bf16x8(__nv_bfloat16* ptr, const float in[8]) {
  uint4 ov;
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    o2[i] = __floats2bfloat162_rn(in[2 * i], in[2 * i + 1]);
  }
  *reinterpret_cast<uint4*>(ptr) = ov;
}

// ---------------------------------------------------------------------------
// 1. Fused SANA-Video LinearAttention Stage 1:
//    Reads qkv [B, S, 3 * D] BF16 once per token:
//      - Computes q_rstd [B, S] FP32 (full-dim RMSNorm rstd for Q)
//      - Applies full-dim RMSNorm + ReLU + interleaved RoPE to K -> k_rot [B*H, S, HD] BF16
//      - Accumulates deterministic split-S k_sum_part [B, n_splits, D] FP32
//      - Transposes V -> v_out [B*H, S, HD] BF16
// ---------------------------------------------------------------------------

struct SanaVideoKvPrepParams {
  float* q_rstd;             // [B, S]
  __nv_bfloat16* k_rot;      // [B * H, S, HD]
  __nv_bfloat16* v_out;      // [B * H, S, HD]
  float* k_sum_part;         // [B, n_splits, D]
  const __nv_bfloat16* qkv;  // [B, S, 3 * D]
  const __nv_bfloat16* w_k;  // [D]
  const float* cos_half;     // [S, HD / 2]
  const float* sin_half;     // [S, HD / 2]
  int32_t B;
  int32_t S;
  int32_t H;
  int32_t HD;  // multiple of 8 (112 for SANA-Video)
  int32_t n_splits;
  float eps_q;
  float eps_k;
};

__global__ void sana_video_kv_prep_kernel(const SanaVideoKvPrepParams __grid_constant__ p) {
  // Grid: (n_splits, B), Block: 256 threads. Supports D = H * HD <= 4096 (D % 8 == 0).
  const int split_id = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);

  const int D = p.H * p.HD;
  const int D_vec = D >> 3;  // number of uint4 chunks (280 for D=2240)
  const int half_hd = p.HD >> 1;

  const int chunk = (p.S + p.n_splits - 1) / p.n_splits;
  const int s_start = split_id * chunk;
  const int s_end = (s_start + chunk < p.S) ? (s_start + chunk) : p.S;

  __shared__ float smem1[8];
  __shared__ float smem2[8];
  __shared__ float smem_cos[128];  // supports HD <= 256
  __shared__ float smem_sin[128];

  const int c0 = tid * 8;
  const int c1 = (tid + 256) * 8;
  const bool has0 = (tid < D_vec);
  const bool has1 = ((tid + 256) < D_vec);

  float wk0[8], wk1[8];
  float ksum0[8], ksum1[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    ksum0[i] = 0.0f;
    ksum1[i] = 0.0f;
  }
  if (has0) load_bf16x8_ldg(p.w_k + c0, wk0);
  if (has1) load_bf16x8_ldg(p.w_k + c1, wk1);

  const int h0 = has0 ? (c0 / p.HD) : 0;
  const int d0 = has0 ? (c0 - h0 * p.HD) : 0;
  const int h1 = has1 ? (c1 / p.HD) : 0;
  const int d1 = has1 ? (c1 - h1 * p.HD) : 0;

  const float inv_D = 1.0f / static_cast<float>(D);
  const int64_t row_stride = static_cast<int64_t>(3) * D;
  const int64_t bh_base = static_cast<int64_t>(b) * p.H;
  const int64_t head_stride = static_cast<int64_t>(p.S) * p.HD;

  for (int s = s_start; s < s_end; ++s) {
    if (tid < half_hd) {
      smem_cos[tid] = __ldg(p.cos_half + static_cast<int64_t>(s) * half_hd + tid);
      smem_sin[tid] = __ldg(p.sin_half + static_cast<int64_t>(s) * half_hd + tid);
    }

    const __nv_bfloat16* row_qkv = p.qkv + (static_cast<int64_t>(b) * p.S + s) * row_stride;
    const __nv_bfloat16* row_q = row_qkv;
    const __nv_bfloat16* row_k = row_qkv + D;
    const __nv_bfloat16* row_v = row_qkv + 2 * D;

    float sq_q = 0.0f;
    float sq_k = 0.0f;
    float k0[8], k1[8];
    if (has0) {
      float q0[8];
      load_bf16x8_ldg(row_q + c0, q0);
      load_bf16x8_ldg(row_k + c0, k0);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sq_q = __fmaf_rn(q0[i], q0[i], sq_q);
        sq_k = __fmaf_rn(k0[i], k0[i], sq_k);
      }
    }
    if (has1) {
      float q1[8];
      load_bf16x8_ldg(row_q + c1, q1);
      load_bf16x8_ldg(row_k + c1, k1);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sq_q = __fmaf_rn(q1[i], q1[i], sq_q);
        sq_k = __fmaf_rn(k1[i], k1[i], sq_k);
      }
    }

    float tot_q, tot_k;
    block_reduce_sum2_256(sq_q, sq_k, smem1, smem2, tot_q, tot_k);

    if (tid == 0) {
      p.q_rstd[static_cast<int64_t>(b) * p.S + s] = rsqrtf(tot_q * inv_D + p.eps_q);
    }
    const float k_rstd = rsqrtf(tot_k * inv_D + p.eps_k);

    if (has0) {
      float kr[8];
#pragma unroll
      for (int pair = 0; pair < 4; ++pair) {
        const float kp0 = __bfloat162float(__float2bfloat16_rn(fmaxf(k0[2 * pair] * k_rstd * wk0[2 * pair], 0.0f)));
        const float kp1 =
            __bfloat162float(__float2bfloat16_rn(fmaxf(k0[2 * pair + 1] * k_rstd * wk0[2 * pair + 1], 0.0f)));
        ksum0[2 * pair] += kp0;
        ksum0[2 * pair + 1] += kp1;
        const int p_idx = (d0 >> 1) + pair;
        const float cs = smem_cos[p_idx];
        const float sn = smem_sin[p_idx];
        kr[2 * pair] = kp0 * cs - kp1 * sn;
        kr[2 * pair + 1] = kp0 * sn + kp1 * cs;
      }
      const int64_t out_off = (bh_base + h0) * head_stride + static_cast<int64_t>(s) * p.HD + d0;
      store_bf16x8(p.k_rot + out_off, kr);
      *reinterpret_cast<uint4*>(p.v_out + out_off) = __ldg(reinterpret_cast<const uint4*>(row_v + c0));
    }
    if (has1) {
      float kr[8];
#pragma unroll
      for (int pair = 0; pair < 4; ++pair) {
        const float kp0 = __bfloat162float(__float2bfloat16_rn(fmaxf(k1[2 * pair] * k_rstd * wk1[2 * pair], 0.0f)));
        const float kp1 =
            __bfloat162float(__float2bfloat16_rn(fmaxf(k1[2 * pair + 1] * k_rstd * wk1[2 * pair + 1], 0.0f)));
        ksum1[2 * pair] += kp0;
        ksum1[2 * pair + 1] += kp1;
        const int p_idx = (d1 >> 1) + pair;
        const float cs = smem_cos[p_idx];
        const float sn = smem_sin[p_idx];
        kr[2 * pair] = kp0 * cs - kp1 * sn;
        kr[2 * pair + 1] = kp0 * sn + kp1 * cs;
      }
      const int64_t out_off = (bh_base + h1) * head_stride + static_cast<int64_t>(s) * p.HD + d1;
      store_bf16x8(p.k_rot + out_off, kr);
      *reinterpret_cast<uint4*>(p.v_out + out_off) = __ldg(reinterpret_cast<const uint4*>(row_v + c1));
    }
    __syncthreads();
  }

  float* part_row = p.k_sum_part + (static_cast<int64_t>(b) * p.n_splits + split_id) * D;
  if (has0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      part_row[c0 + i] = ksum0[i];
    }
  }
  if (has1) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      part_row[c1 + i] = ksum1[i];
    }
  }
}

__global__ void sana_video_reduce_ksum_kernel(
    float* __restrict__ k_sum, const float* __restrict__ k_sum_part, int32_t B, int32_t n_splits, int32_t D) {
  const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  if (d >= D) return;
  const float* base = k_sum_part + static_cast<int64_t>(b) * n_splits * D + d;
  float acc = 0.0f;
  for (int i = 0; i < n_splits; ++i) {
    acc += base[static_cast<int64_t>(i) * D];
  }
  k_sum[static_cast<int64_t>(b) * D + d] = acc;
}

// ---------------------------------------------------------------------------
// 3. Fused SANA-Video LinearAttention Stage 3 (HD == 112, FULL FP32 scores!):
//    Reads Q directly from qkv[:, :, :D] + q_rstd + w_q + cos/sin + k_sum + scores [B*H, 112, 112] FP32.
//    Computes exact Q_pos = bf16(ReLU(norm_q(Q))), inv_denom = 1 / (k_sum . Q_pos + 1e-15),
//    Q_rot = bf16(RoPE(Q_pos)), out = bf16((scores @ Q_rot) * inv_denom) -> [B, S, D] BF16!
//    SMEM: scores[112][112] (50.2 KB) + qrot[112][65] (29.1 KB, aliased w/ out_bf16) + 1.2 KB = 80.5 KB.
//    Register blocking: 256 threads (16x16) -> 7x4 = 28 FP32 FMAs per 11 LDS, 0 spills, 0 bank conflicts!
// ---------------------------------------------------------------------------

struct SanaVideoQScoresNormOutParams {
  __nv_bfloat16* out;        // [B, S, D]
  const __nv_bfloat16* qkv;  // [B, S, 3 * D]
  const __nv_bfloat16* w_q;  // [D]
  const float* q_rstd;       // [B, S]
  const float* cos_half;     // [S, 56]
  const float* sin_half;     // [S, 56]
  const float* scores;       // [B * H, 112, 112]
  const float* k_sum;        // [B * H, 112]
  int32_t B;
  int32_t S;
  int32_t H;
  int32_t n_seg;
};

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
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
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(256, 1)
    sana_video_q_scores_norm_out_d112_kernel(const SanaVideoQScoresNormOutParams __grid_constant__ p) {
  // Per-warp SM120 BF16 TensorCore (mma.m16n8k16) with 2-component FP32->(s_hi, s_lo)
  // splitting in SMEM (15-bit mantissa on scores, ZERO DRAM overhead, ZERO barriers in tile loop!).
  // Bank-conflict-free stride = 120 BF16s (60 uint32s -> all 32 lanes hit 32 distinct banks!).
  constexpr int HD = 112;
  constexpr int STRIDE_BF16 = 120;
  constexpr int STRIDE_U32 = 60;
  constexpr int BN = 64;

  extern __shared__ __nv_bfloat16 smem_bf16[];
  __nv_bfloat16* smem_s_hi = smem_bf16;                     // [112 * 120] BF16 (26,880 B)
  __nv_bfloat16* smem_s_lo = smem_s_hi + HD * STRIDE_BF16;  // [112 * 120] BF16 (26,880 B)
  __nv_bfloat16* smem_qrot = smem_s_lo + HD * STRIDE_BF16;  // [64  * 120] BF16 (15,360 B)
  float* smem_float = reinterpret_cast<float*>(smem_qrot + BN * STRIDE_BF16);
  float* smem_ksum = smem_float;         // [112] FP32 (448 B)
  float* smem_wq = smem_ksum + HD;       // [112] FP32 (448 B)
  float* smem_inv_denom = smem_wq + HD;  // [64]  FP32 (256 B)

  const int seg_id = static_cast<int>(blockIdx.x);
  const int bh = static_cast<int>(blockIdx.y);
  const int b = bh / p.H;
  const int h = bh - b * p.H;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;

  const int D = p.H * HD;
  const int64_t row_stride = static_cast<int64_t>(3) * D;
  const int head_col = h * HD;

  // Cooperatively split scores[bh] FP32 -> (s_hi, s_lo) BF16 into SMEM ONCE per CTA.
  const float* scores_h = p.scores + static_cast<int64_t>(bh) * HD * HD;
  for (int idx = tid; idx < HD * HD; idx += 256) {
    const int m = idx / HD;
    const int k = idx - m * HD;
    const float v = __ldg(scores_h + idx);
    const __nv_bfloat16 hi = __float2bfloat16_rn(v);
    const __nv_bfloat16 lo = __float2bfloat16_rn(v - __bfloat162float(hi));
    smem_s_hi[m * STRIDE_BF16 + k] = hi;
    smem_s_lo[m * STRIDE_BF16 + k] = lo;
  }
  if (tid < HD) {
    smem_ksum[tid] = __ldg(p.k_sum + static_cast<int64_t>(bh) * HD + tid);
    smem_wq[tid] = __bfloat162float(__ldg(p.w_q + head_col + tid));
  }
  __syncthreads();

  const uint32_t* s_hi_u32 = reinterpret_cast<const uint32_t*>(smem_s_hi);
  const uint32_t* s_lo_u32 = reinterpret_cast<const uint32_t*>(smem_s_lo);
  __nv_bfloat16* warp_buf = smem_qrot + wid * 8 * STRIDE_BF16;
  uint32_t* warp_buf_u32 = reinterpret_cast<uint32_t*>(warp_buf);
  float* warp_inv_denom = smem_inv_denom + wid * 8;

  const int total_tiles = (p.S + BN - 1) / BN;
  const int tiles_per_seg = (total_tiles + p.n_seg - 1) / p.n_seg;
  const int tile_begin = seg_id * tiles_per_seg;
  const int tile_end = (tile_begin + tiles_per_seg < total_tiles) ? (tile_begin + tiles_per_seg) : total_tiles;

  const int group_id = lane >> 2;  // 0..7
  const int tid_in_g = lane & 3;   // 0..3
  const int64_t batch_tok_off = static_cast<int64_t>(b) * p.S;

  for (int tile_idx = tile_begin; tile_idx < tile_end; ++tile_idx) {
    const int s_warp = tile_idx * BN + wid * 8;
    if (s_warp >= p.S) break;
    const int t_count = (s_warp + 8 <= p.S) ? 8 : (p.S - s_warp);

    // Stage A (warp-private, NO __syncthreads!): prepare this warp's 8 tokens.
    for (int local_t = 0; local_t < t_count; ++local_t) {
      const int s = s_warp + local_t;
      float partial_dot = 0.0f;
      if (lane < 28) {
        const int d = lane * 4;
        const __nv_bfloat16* q_ptr = p.qkv + (batch_tok_off + s) * row_stride + head_col + d;
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(q_ptr));
        const __nv_bfloat162* raw2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 qf01 = __bfloat1622float2(raw2[0]);
        const float2 qf23 = __bfloat1622float2(raw2[1]);
        const float rstd = __ldg(p.q_rstd + batch_tok_off + s);

        const float qp0 = __bfloat162float(__float2bfloat16_rn(fmaxf(qf01.x * rstd * smem_wq[d + 0], 0.0f)));
        const float qp1 = __bfloat162float(__float2bfloat16_rn(fmaxf(qf01.y * rstd * smem_wq[d + 1], 0.0f)));
        const float qp2 = __bfloat162float(__float2bfloat16_rn(fmaxf(qf23.x * rstd * smem_wq[d + 2], 0.0f)));
        const float qp3 = __bfloat162float(__float2bfloat16_rn(fmaxf(qf23.y * rstd * smem_wq[d + 3], 0.0f)));

        partial_dot = qp0 * smem_ksum[d + 0] + qp1 * smem_ksum[d + 1] + qp2 * smem_ksum[d + 2] + qp3 * smem_ksum[d + 3];

        const float2 c2 = __ldg(reinterpret_cast<const float2*>(p.cos_half + static_cast<int64_t>(s) * 56) + lane);
        const float2 s2 = __ldg(reinterpret_cast<const float2*>(p.sin_half + static_cast<int64_t>(s) * 56) + lane);

        __nv_bfloat162 r01 = __floats2bfloat162_rn(qp0 * c2.x - qp1 * s2.x, qp0 * s2.x + qp1 * c2.x);
        __nv_bfloat162 r23 = __floats2bfloat162_rn(qp2 * c2.y - qp3 * s2.y, qp2 * s2.y + qp3 * c2.y);

        uint2 packed;
        __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&packed);
        p2[0] = r01;
        p2[1] = r23;
        *reinterpret_cast<uint2*>(warp_buf + local_t * STRIDE_BF16 + d) = packed;
      }
      const float dot = warp_reduce_sum(partial_dot);
      if (lane == 0) {
        warp_inv_denom[local_t] = 1.0f / (dot + 1e-15f);
      }
    }
    if (t_count < 8) {
      for (int local_t = t_count; local_t < 8; ++local_t) {
        if (lane < 28) {
          *reinterpret_cast<uint2*>(warp_buf + local_t * STRIDE_BF16 + lane * 4) = make_uint2(0, 0);
        }
        if (lane == 0) warp_inv_denom[local_t] = 0.0f;
      }
    }
    __syncwarp();

    // Stage B: TensorCore mma.m16n8k16 across all 7 M-tiles x 7 K-tiles (2-split s_hi + s_lo!).
    float acc[7][4];
#pragma unroll
    for (int mt = 0; mt < 7; ++mt) {
      acc[mt][0] = 0.0f;
      acc[mt][1] = 0.0f;
      acc[mt][2] = 0.0f;
      acc[mt][3] = 0.0f;
    }

#pragma unroll
    for (int kt = 0; kt < 7; ++kt) {
      const int ku = kt * 8 + tid_in_g;
      const uint32_t b0 = warp_buf_u32[group_id * STRIDE_U32 + ku];
      const uint32_t b1 = warp_buf_u32[group_id * STRIDE_U32 + ku + 4];

#pragma unroll
      for (int mt = 0; mt < 7; ++mt) {
        const int r0 = (mt * 16 + group_id) * STRIDE_U32 + ku;
        const int r8 = (mt * 16 + group_id + 8) * STRIDE_U32 + ku;

        mma_m16n8k16_bf16_f32(
            acc[mt][0],
            acc[mt][1],
            acc[mt][2],
            acc[mt][3],
            s_hi_u32[r0],
            s_hi_u32[r8],
            s_hi_u32[r0 + 4],
            s_hi_u32[r8 + 4],
            b0,
            b1);
        mma_m16n8k16_bf16_f32(
            acc[mt][0],
            acc[mt][1],
            acc[mt][2],
            acc[mt][3],
            s_lo_u32[r0],
            s_lo_u32[r8],
            s_lo_u32[r0 + 4],
            s_lo_u32[r8 + 4],
            b0,
            b1);
      }
    }
    __syncwarp();

    // Stage C: Normalize & transpose into warp_buf[token, dim] BF16.
    const float id0 = warp_inv_denom[2 * tid_in_g];
    const float id1 = warp_inv_denom[2 * tid_in_g + 1];
#pragma unroll
    for (int mt = 0; mt < 7; ++mt) {
      const int m0 = mt * 16 + group_id;
      const int m8 = m0 + 8;
      warp_buf[(2 * tid_in_g) * STRIDE_BF16 + m0] = __float2bfloat16_rn(acc[mt][0] * id0);
      warp_buf[(2 * tid_in_g + 1) * STRIDE_BF16 + m0] = __float2bfloat16_rn(acc[mt][1] * id1);
      warp_buf[(2 * tid_in_g) * STRIDE_BF16 + m8] = __float2bfloat16_rn(acc[mt][2] * id0);
      warp_buf[(2 * tid_in_g + 1) * STRIDE_BF16 + m8] = __float2bfloat16_rn(acc[mt][3] * id1);
    }
    __syncwarp();

    // Stage D: Coalesced 16B uint4 global stores directly to out[b, s, h*112 : (h+1)*112].
    const int total_vecs = t_count * 14;
    for (int v = lane; v < total_vecs; v += 32) {
      const int local_t = v / 14;
      const int dv = v - local_t * 14;
      const int s = s_warp + local_t;
      *reinterpret_cast<uint4*>(p.out + (batch_tok_off + s) * D + head_col + dv * 8) =
          *reinterpret_cast<const uint4*>(warp_buf + local_t * STRIDE_BF16 + dv * 8);
    }
    __syncwarp();
  }
}

// ---------------------------------------------------------------------------
// 4. 16B Vectorized RMSNorm, RGA, LN+Modulate, Add+LN+Modulate, RGA+LN+Modulate
//    All operate on [B, S, D] BF16 with D % 8 == 0, D <= 4096 (block = 256).
// ---------------------------------------------------------------------------

__global__ void sana_video_rmsnorm_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    int32_t M,
    int32_t D,
    float eps) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int D_vec = D >> 3;
  const int c0 = tid * 8;
  const int c1 = (tid + 256) * 8;
  const bool has0 = (tid < D_vec);
  const bool has1 = ((tid + 256) < D_vec);

  __shared__ float smem[8];
  const __nv_bfloat16* xr = x + static_cast<int64_t>(row) * D;
  __nv_bfloat16* yr = out + static_cast<int64_t>(row) * D;

  float v0[8], v1[8];
  float sq = 0.0f;
  if (has0) {
    load_bf16x8_ldg(xr + c0, v0);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      sq = __fmaf_rn(v0[i], v0[i], sq);
  }
  if (has1) {
    load_bf16x8_ldg(xr + c1, v1);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      sq = __fmaf_rn(v1[i], v1[i], sq);
  }
  const float tot = block_reduce_sum1_256(sq, smem);
  const float rstd = rsqrtf(tot / static_cast<float>(D) + eps);

  if (has0) {
    float w0[8], o0[8];
    load_bf16x8_ldg(w + c0, w0);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      o0[i] = v0[i] * rstd * w0[i];
    store_bf16x8(yr + c0, o0);
  }
  if (has1) {
    float w1[8], o1[8];
    load_bf16x8_ldg(w + c1, w1);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      o1[i] = v1[i] * rstd * w1[i];
    store_bf16x8(yr + c1, o1);
  }
}

__global__ void sana_video_rga_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ gate,  // [B, D]
    int32_t B,
    int32_t S,
    int32_t D) {
  const int D_vec = D >> 3;
  const int64_t total_vecs = static_cast<int64_t>(B) * S * D_vec;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vecs) return;

  const int64_t row = idx / D_vec;
  const int c = static_cast<int>(idx - row * D_vec) * 8;
  const int b = static_cast<int>(row / S);

  float vx[8], vy[8], vg[8], vo[8];
  load_bf16x8_ldg(x + idx * 8, vx);
  load_bf16x8_ldg(y + idx * 8, vy);
  load_bf16x8_ldg(gate + static_cast<int64_t>(b) * D + c, vg);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    vo[i] = __fmaf_rn(vy[i], vg[i], vx[i]);
  }
  store_bf16x8(out + idx * 8, vo);
}

__global__ void sana_video_ln_modulate_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ scale,  // [B, D]
    const __nv_bfloat16* __restrict__ shift,  // [B, D]
    int32_t B,
    int32_t S,
    int32_t D,
    float eps) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= B * S) return;
  const int b = row / S;
  const int tid = static_cast<int>(threadIdx.x);
  const int D_vec = D >> 3;
  const int c0 = tid * 8;
  const int c1 = (tid + 256) * 8;
  const bool has0 = (tid < D_vec);
  const bool has1 = ((tid + 256) < D_vec);

  __shared__ float smem1[8];
  __shared__ float smem2[8];

  const __nv_bfloat16* xr = x + static_cast<int64_t>(row) * D;
  __nv_bfloat16* yr = out + static_cast<int64_t>(row) * D;

  float v0[8], v1[8];
  float s1 = 0.0f, s2 = 0.0f;
  if (has0) {
    load_bf16x8_ldg(xr + c0, v0);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s1 += v0[i];
      s2 = __fmaf_rn(v0[i], v0[i], s2);
    }
  }
  if (has1) {
    load_bf16x8_ldg(xr + c1, v1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s1 += v1[i];
      s2 = __fmaf_rn(v1[i], v1[i], s2);
    }
  }

  float tot1, tot2;
  block_reduce_sum2_256(s1, s2, smem1, smem2, tot1, tot2);
  const float inv_D = 1.0f / static_cast<float>(D);
  const float mean = tot1 * inv_D;
  const float var = fmaxf(tot2 * inv_D - mean * mean, 0.0f);
  const float rstd = rsqrtf(var + eps);

  const __nv_bfloat16* sc_b = scale + static_cast<int64_t>(b) * D;
  const __nv_bfloat16* sh_b = shift + static_cast<int64_t>(b) * D;

  if (has0) {
    float sc0[8], sh0[8], o0[8];
    load_bf16x8_ldg(sc_b + c0, sc0);
    load_bf16x8_ldg(sh_b + c0, sh0);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      o0[i] = __fmaf_rn((v0[i] - mean) * rstd, 1.0f + sc0[i], sh0[i]);
    }
    store_bf16x8(yr + c0, o0);
  }
  if (has1) {
    float sc1[8], sh1[8], o1[8];
    load_bf16x8_ldg(sc_b + c1, sc1);
    load_bf16x8_ldg(sh_b + c1, sh1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      o1[i] = __fmaf_rn((v1[i] - mean) * rstd, 1.0f + sc1[i], sh1[i]);
    }
    store_bf16x8(yr + c1, o1);
  }
}

__global__ void sana_video_add_ln_modulate_bf16_kernel(
    __nv_bfloat16* __restrict__ hs_out,
    __nv_bfloat16* __restrict__ mod_out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ scale,  // [B, D]
    const __nv_bfloat16* __restrict__ shift,  // [B, D]
    int32_t B,
    int32_t S,
    int32_t D,
    float eps) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= B * S) return;
  const int b = row / S;
  const int tid = static_cast<int>(threadIdx.x);
  const int D_vec = D >> 3;
  const int c0 = tid * 8;
  const int c1 = (tid + 256) * 8;
  const bool has0 = (tid < D_vec);
  const bool has1 = ((tid + 256) < D_vec);

  __shared__ float smem1[8];
  __shared__ float smem2[8];

  const int64_t row_off = static_cast<int64_t>(row) * D;
  const __nv_bfloat16* xr = x + row_off;
  const __nv_bfloat16* yr = y + row_off;
  __nv_bfloat16* hr = hs_out + row_off;
  __nv_bfloat16* mr = mod_out + row_off;

  float v0[8], v1[8];
  float s1 = 0.0f, s2 = 0.0f;
  if (has0) {
    float vx[8], vy[8];
    load_bf16x8_ldg(xr + c0, vx);
    load_bf16x8_ldg(yr + c0, vy);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float r = __bfloat162float(__float2bfloat16_rn(vx[i] + vy[i]));
      v0[i] = r;
      s1 += r;
      s2 = __fmaf_rn(r, r, s2);
    }
    store_bf16x8(hr + c0, v0);
  }
  if (has1) {
    float vx[8], vy[8];
    load_bf16x8_ldg(xr + c1, vx);
    load_bf16x8_ldg(yr + c1, vy);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float r = __bfloat162float(__float2bfloat16_rn(vx[i] + vy[i]));
      v1[i] = r;
      s1 += r;
      s2 = __fmaf_rn(r, r, s2);
    }
    store_bf16x8(hr + c1, v1);
  }

  float tot1, tot2;
  block_reduce_sum2_256(s1, s2, smem1, smem2, tot1, tot2);
  const float inv_D = 1.0f / static_cast<float>(D);
  const float mean = tot1 * inv_D;
  const float var = fmaxf(tot2 * inv_D - mean * mean, 0.0f);
  const float rstd = rsqrtf(var + eps);

  const __nv_bfloat16* sc_b = scale + static_cast<int64_t>(b) * D;
  const __nv_bfloat16* sh_b = shift + static_cast<int64_t>(b) * D;

  if (has0) {
    float sc0[8], sh0[8], o0[8];
    load_bf16x8_ldg(sc_b + c0, sc0);
    load_bf16x8_ldg(sh_b + c0, sh0);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      o0[i] = __fmaf_rn((v0[i] - mean) * rstd, 1.0f + sc0[i], sh0[i]);
    }
    store_bf16x8(mr + c0, o0);
  }
  if (has1) {
    float sc1[8], sh1[8], o1[8];
    load_bf16x8_ldg(sc_b + c1, sc1);
    load_bf16x8_ldg(sh_b + c1, sh1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      o1[i] = __fmaf_rn((v1[i] - mean) * rstd, 1.0f + sc1[i], sh1[i]);
    }
    store_bf16x8(mr + c1, o1);
  }
}

__global__ void sana_video_rga_ln_modulate_bf16_kernel(
    __nv_bfloat16* __restrict__ hs_out,
    __nv_bfloat16* __restrict__ mod_out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ gate,   // [B, D]
    const __nv_bfloat16* __restrict__ scale,  // [B, D]
    const __nv_bfloat16* __restrict__ shift,  // [B, D]
    int32_t B,
    int32_t S,
    int32_t D,
    float eps) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= B * S) return;
  const int b = row / S;
  const int tid = static_cast<int>(threadIdx.x);
  const int D_vec = D >> 3;
  const int c0 = tid * 8;
  const int c1 = (tid + 256) * 8;
  const bool has0 = (tid < D_vec);
  const bool has1 = ((tid + 256) < D_vec);

  __shared__ float smem1[8];
  __shared__ float smem2[8];

  const int64_t row_off = static_cast<int64_t>(row) * D;
  const __nv_bfloat16* xr = x + row_off;
  const __nv_bfloat16* yr = y + row_off;
  __nv_bfloat16* hr = hs_out + row_off;
  __nv_bfloat16* mr = mod_out + row_off;
  const __nv_bfloat16* g_b = gate + static_cast<int64_t>(b) * D;

  float v0[8], v1[8];
  float s1 = 0.0f, s2 = 0.0f;
  if (has0) {
    float vx[8], vy[8], vg[8];
    load_bf16x8_ldg(xr + c0, vx);
    load_bf16x8_ldg(yr + c0, vy);
    load_bf16x8_ldg(g_b + c0, vg);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float r = __bfloat162float(__float2bfloat16_rn(__fmaf_rn(vy[i], vg[i], vx[i])));
      v0[i] = r;
      s1 += r;
      s2 = __fmaf_rn(r, r, s2);
    }
    store_bf16x8(hr + c0, v0);
  }
  if (has1) {
    float vx[8], vy[8], vg[8];
    load_bf16x8_ldg(xr + c1, vx);
    load_bf16x8_ldg(yr + c1, vy);
    load_bf16x8_ldg(g_b + c1, vg);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float r = __bfloat162float(__float2bfloat16_rn(__fmaf_rn(vy[i], vg[i], vx[i])));
      v1[i] = r;
      s1 += r;
      s2 = __fmaf_rn(r, r, s2);
    }
    store_bf16x8(hr + c1, v1);
  }

  float tot1, tot2;
  block_reduce_sum2_256(s1, s2, smem1, smem2, tot1, tot2);
  const float inv_D = 1.0f / static_cast<float>(D);
  const float mean = tot1 * inv_D;
  const float var = fmaxf(tot2 * inv_D - mean * mean, 0.0f);
  const float rstd = rsqrtf(var + eps);

  const __nv_bfloat16* sc_b = scale + static_cast<int64_t>(b) * D;
  const __nv_bfloat16* sh_b = shift + static_cast<int64_t>(b) * D;

  if (has0) {
    float sc0[8], sh0[8], o0[8];
    load_bf16x8_ldg(sc_b + c0, sc0);
    load_bf16x8_ldg(sh_b + c0, sh0);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      o0[i] = __fmaf_rn((v0[i] - mean) * rstd, 1.0f + sc0[i], sh0[i]);
    }
    store_bf16x8(mr + c0, o0);
  }
  if (has1) {
    float sc1[8], sh1[8], o1[8];
    load_bf16x8_ldg(sc_b + c1, sc1);
    load_bf16x8_ldg(sh_b + c1, sh1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      o1[i] = __fmaf_rn((v1[i] - mean) * rstd, 1.0f + sc1[i], sh1[i]);
    }
    store_bf16x8(mr + c1, o1);
  }
}

// ---------------------------------------------------------------------------
// Host launchers
// ---------------------------------------------------------------------------

void sana_video_kv_prep(
    tvm::ffi::TensorView q_rstd,
    tvm::ffi::TensorView k_rot,
    tvm::ffi::TensorView v_out,
    tvm::ffi::TensorView k_sum_part,
    tvm::ffi::TensorView k_sum,
    tvm::ffi::TensorView qkv,
    tvm::ffi::TensorView w_k,
    tvm::ffi::TensorView cos_half,
    tvm::ffi::TensorView sin_half,
    double eps_q,
    double eps_k) {
  using namespace host;
  const int32_t B = static_cast<int32_t>(qkv.size(0));
  const int32_t S = static_cast<int32_t>(qkv.size(1));
  const int32_t D = static_cast<int32_t>(w_k.size(0));
  const int32_t HD = static_cast<int32_t>(k_rot.size(2));
  const int32_t H = D / HD;
  const int32_t n_splits = static_cast<int32_t>(k_sum_part.size(1));

  RuntimeCheck(D > 0 && D <= 4096 && (D % 8) == 0, "D must be multiple of 8 and <= 4096");
  RuntimeCheck(HD > 0 && HD <= 256 && (HD % 8) == 0 && (H * HD) == D, "HD must divide D and be multiple of 8");
  RuntimeCheck(qkv.is_contiguous() && k_rot.is_contiguous() && v_out.is_contiguous(), "tensors must be contiguous");

  SanaVideoKvPrepParams p{};
  p.q_rstd = static_cast<float*>(q_rstd.data_ptr());
  p.k_rot = static_cast<__nv_bfloat16*>(k_rot.data_ptr());
  p.v_out = static_cast<__nv_bfloat16*>(v_out.data_ptr());
  p.k_sum_part = static_cast<float*>(k_sum_part.data_ptr());
  p.qkv = static_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.w_k = static_cast<const __nv_bfloat16*>(w_k.data_ptr());
  p.cos_half = static_cast<const float*>(cos_half.data_ptr());
  p.sin_half = static_cast<const float*>(sin_half.data_ptr());
  p.B = B;
  p.S = S;
  p.H = H;
  p.HD = HD;
  p.n_splits = n_splits;
  p.eps_q = static_cast<float>(eps_q);
  p.eps_k = static_cast<float>(eps_k);

  const DLDevice device = qkv.device();
  const cudaStream_t stream = LaunchKernel::resolve_device(device);
  LaunchKernel(dim3(n_splits, B), dim3(256), stream)(sana_video_kv_prep_kernel, p);
  LaunchKernel(dim3((D + 255) / 256, B), dim3(256), stream)(
      sana_video_reduce_ksum_kernel,
      static_cast<float*>(k_sum.data_ptr()),
      static_cast<const float*>(k_sum_part.data_ptr()),
      B,
      n_splits,
      D);
}

void sana_video_q_scores_norm_out_d112(
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView qkv,
    tvm::ffi::TensorView w_q,
    tvm::ffi::TensorView q_rstd,
    tvm::ffi::TensorView cos_half,
    tvm::ffi::TensorView sin_half,
    tvm::ffi::TensorView scores,
    tvm::ffi::TensorView k_sum) {
  using namespace host;
  const int32_t B = static_cast<int32_t>(qkv.size(0));
  const int32_t S = static_cast<int32_t>(qkv.size(1));
  const int32_t D = static_cast<int32_t>(w_q.size(0));
  const int32_t H = D / 112;

  RuntimeCheck(H > 0 && H * 112 == D, "D must be a multiple of 112");
  RuntimeCheck(out.is_contiguous() && qkv.is_contiguous() && scores.is_contiguous(), "tensors must be contiguous");

  const int32_t total_tiles = (S + 63) / 64;
  int32_t target_seg = (180 + B * H - 1) / (B * H);
  if (target_seg < 1) target_seg = 1;
  if (target_seg > total_tiles) target_seg = total_tiles;

  SanaVideoQScoresNormOutParams p{};
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  p.qkv = static_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.w_q = static_cast<const __nv_bfloat16*>(w_q.data_ptr());
  p.q_rstd = static_cast<const float*>(q_rstd.data_ptr());
  p.cos_half = static_cast<const float*>(cos_half.data_ptr());
  p.sin_half = static_cast<const float*>(sin_half.data_ptr());
  p.scores = static_cast<const float*>(scores.data_ptr());
  p.k_sum = static_cast<const float*>(k_sum.data_ptr());
  p.B = B;
  p.S = S;
  p.H = H;
  p.n_seg = target_seg;

  const size_t smem_bytes = (2 * 112 * 120 + 64 * 120) * sizeof(__nv_bfloat16) + (112 + 112 + 64) * sizeof(float);
  static bool smem_configured = false;
  if (!smem_configured) {
    cudaFuncSetAttribute(
        sana_video_q_scores_norm_out_d112_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes));
    smem_configured = true;
  }

  const DLDevice device = qkv.device();
  const cudaStream_t stream = LaunchKernel::resolve_device(device);
  LaunchKernel(dim3(target_seg, B * H), dim3(256), stream, smem_bytes)(sana_video_q_scores_norm_out_d112_kernel, p);
}

void sana_video_rmsnorm_bf16(tvm::ffi::TensorView out, tvm::ffi::TensorView x, tvm::ffi::TensorView w, double eps) {
  using namespace host;
  const int32_t M = static_cast<int32_t>(x.size(0));
  const int32_t D = static_cast<int32_t>(x.size(1));
  RuntimeCheck(D > 0 && D <= 4096 && (D % 8) == 0, "D must be multiple of 8 and <= 4096");
  const DLDevice device = x.device();
  const cudaStream_t stream = LaunchKernel::resolve_device(device);
  LaunchKernel(dim3(M), dim3(256), stream)(
      sana_video_rmsnorm_bf16_kernel,
      static_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<const __nv_bfloat16*>(x.data_ptr()),
      static_cast<const __nv_bfloat16*>(w.data_ptr()),
      M,
      D,
      static_cast<float>(eps));
}

void sana_video_rga_bf16(
    tvm::ffi::TensorView out, tvm::ffi::TensorView x, tvm::ffi::TensorView y, tvm::ffi::TensorView gate) {
  using namespace host;
  const int32_t B = static_cast<int32_t>(x.size(0));
  const int32_t S = static_cast<int32_t>(x.size(1));
  const int32_t D = static_cast<int32_t>(x.size(2));
  RuntimeCheck(D > 0 && (D % 8) == 0, "D must be multiple of 8");
  const int64_t total_vecs = static_cast<int64_t>(B) * S * (D >> 3);
  const DLDevice device = x.device();
  const cudaStream_t stream = LaunchKernel::resolve_device(device);
  LaunchKernel(dim3(static_cast<unsigned int>((total_vecs + 255) / 256)), dim3(256), stream)(
      sana_video_rga_bf16_kernel,
      static_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<const __nv_bfloat16*>(x.data_ptr()),
      static_cast<const __nv_bfloat16*>(y.data_ptr()),
      static_cast<const __nv_bfloat16*>(gate.data_ptr()),
      B,
      S,
      D);
}

void sana_video_ln_modulate_bf16(
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView scale,
    tvm::ffi::TensorView shift,
    double eps) {
  using namespace host;
  const int32_t B = static_cast<int32_t>(x.size(0));
  const int32_t S = static_cast<int32_t>(x.size(1));
  const int32_t D = static_cast<int32_t>(x.size(2));
  RuntimeCheck(D > 0 && D <= 4096 && (D % 8) == 0, "D must be multiple of 8 and <= 4096");
  const DLDevice device = x.device();
  const cudaStream_t stream = LaunchKernel::resolve_device(device);
  LaunchKernel(dim3(B * S), dim3(256), stream)(
      sana_video_ln_modulate_bf16_kernel,
      static_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<const __nv_bfloat16*>(x.data_ptr()),
      static_cast<const __nv_bfloat16*>(scale.data_ptr()),
      static_cast<const __nv_bfloat16*>(shift.data_ptr()),
      B,
      S,
      D,
      static_cast<float>(eps));
}

void sana_video_add_ln_modulate_bf16(
    tvm::ffi::TensorView hs_out,
    tvm::ffi::TensorView mod_out,
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView scale,
    tvm::ffi::TensorView shift,
    double eps) {
  using namespace host;
  const int32_t B = static_cast<int32_t>(x.size(0));
  const int32_t S = static_cast<int32_t>(x.size(1));
  const int32_t D = static_cast<int32_t>(x.size(2));
  RuntimeCheck(D > 0 && D <= 4096 && (D % 8) == 0, "D must be multiple of 8 and <= 4096");
  const DLDevice device = x.device();
  const cudaStream_t stream = LaunchKernel::resolve_device(device);
  LaunchKernel(dim3(B * S), dim3(256), stream)(
      sana_video_add_ln_modulate_bf16_kernel,
      static_cast<__nv_bfloat16*>(hs_out.data_ptr()),
      static_cast<__nv_bfloat16*>(mod_out.data_ptr()),
      static_cast<const __nv_bfloat16*>(x.data_ptr()),
      static_cast<const __nv_bfloat16*>(y.data_ptr()),
      static_cast<const __nv_bfloat16*>(scale.data_ptr()),
      static_cast<const __nv_bfloat16*>(shift.data_ptr()),
      B,
      S,
      D,
      static_cast<float>(eps));
}

void sana_video_rga_ln_modulate_bf16(
    tvm::ffi::TensorView hs_out,
    tvm::ffi::TensorView mod_out,
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView gate,
    tvm::ffi::TensorView scale,
    tvm::ffi::TensorView shift,
    double eps) {
  using namespace host;
  const int32_t B = static_cast<int32_t>(x.size(0));
  const int32_t S = static_cast<int32_t>(x.size(1));
  const int32_t D = static_cast<int32_t>(x.size(2));
  RuntimeCheck(D > 0 && D <= 4096 && (D % 8) == 0, "D must be multiple of 8 and <= 4096");
  const DLDevice device = x.device();
  const cudaStream_t stream = LaunchKernel::resolve_device(device);
  LaunchKernel(dim3(B * S), dim3(256), stream)(
      sana_video_rga_ln_modulate_bf16_kernel,
      static_cast<__nv_bfloat16*>(hs_out.data_ptr()),
      static_cast<__nv_bfloat16*>(mod_out.data_ptr()),
      static_cast<const __nv_bfloat16*>(x.data_ptr()),
      static_cast<const __nv_bfloat16*>(y.data_ptr()),
      static_cast<const __nv_bfloat16*>(gate.data_ptr()),
      static_cast<const __nv_bfloat16*>(scale.data_ptr()),
      static_cast<const __nv_bfloat16*>(shift.data_ptr()),
      B,
      S,
      D,
      static_cast<float>(eps));
}

}  // namespace sana_video_sm120_ops

}  // namespace sglang
