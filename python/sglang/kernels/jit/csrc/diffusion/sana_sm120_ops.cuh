// SPDX-License-Identifier: Apache-2.0
// Blackwell SM120 fused NHWC GLUMBConv DW3x3+Bias+GLU, LinearAttention,
// and cross-block LayerNorm+Modulate+Residual kernels for SANA DiT.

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

namespace sana_sm120_ops {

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

__device__ __forceinline__ float fast_silu(float x) {
  return x / (1.0f + __expf(-x));
}

// ---------------------------------------------------------------------------
// 1. NHWC Fused Depthwise Conv3x3 (pad=1) + Bias + GLU (Zero Register Spill!):
//      in:  [B, H, W, 2 * C_out] BF16 (NHWC)
//      w:   [9, 2 * C_out]       BF16 (packed from [2*C_out, 1, 3, 3])
//      b:   [2 * C_out]          BF16
//      out: [B, H, W, C_out]     BF16 (NHWC)
//    Block: 256 threads, 2 channels/thread (__nv_bfloat162 -> 512 channels/block,
//    100% coalesced 128B sectors), w_tile = 4 horizontal pixels/thread,
//    storing weights packed in __nv_bfloat162 registers (~48 regs/thread, 0 spills!).
// ---------------------------------------------------------------------------

struct NhwcDwConv3x3BiasGluParams {
  __nv_bfloat16* out;
  const __nv_bfloat16* in;
  const __nv_bfloat16* w_packed;  // [9, 2 * C_out]
  const __nv_bfloat16* bias;      // [2 * C_out]
  int32_t B;
  int32_t H;
  int32_t W;
  int32_t C_out;  // multiple of 2 (in SANA, multiple of 8)
};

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

__global__ void nhwc_dwconv3x3_bias_glu_kernel(const NhwcDwConv3x3BiasGluParams __grid_constant__ p) {
  // Block: 128 threads x 8 channels (uint4 = 16B LDG.128/STG.128) = 1024 channels/block!
  // Grid: (ceil(C_out / 1024), ceil(W / 2), B * H)
  // Weights (201 KB total) stream from L1/L2 via __ldg -> ~56 regs/thread, 0 spills!
  const int c_vec = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
  const int c = c_vec * 8;
  if (c >= p.C_out) return;

  const int w_base = static_cast<int>(blockIdx.y) * 2;
  const int bh = static_cast<int>(blockIdx.z);
  const int b = bh / p.H;
  const int h = bh - b * p.H;

  const int C_in = p.C_out * 2;
  const int c_gate = c + p.C_out;

  float ax0[8], ax1[8], ag0[8], ag1[8];
  load_bf16x8_ldg(p.bias + c, ax0);
  load_bf16x8_ldg(p.bias + c_gate, ag0);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    ax1[i] = ax0[i];
    ag1[i] = ag0[i];
  }

  const int64_t batch_in_off = static_cast<int64_t>(b) * p.H * p.W * C_in;
  const int64_t batch_out_off = static_cast<int64_t>(b) * p.H * p.W * p.C_out;
  const bool has_w1 = (w_base + 1 < p.W);

#pragma unroll
  for (int kh = 0; kh < 3; ++kh) {
    const int ih = h + kh - 1;
    if (ih < 0 || ih >= p.H) continue;
    const __nv_bfloat16* row_in = p.in + batch_in_off + static_cast<int64_t>(ih) * p.W * C_in;

    // 4 horizontal columns: w_base-1, w_base, w_base+1, w_base+2
#pragma unroll
    for (int col = 0; col < 4; ++col) {
      const int iw = w_base + col - 1;
      if (iw < 0 || iw >= p.W) continue;
      if (col == 3 && !has_w1) continue;

      const __nv_bfloat16* px = row_in + static_cast<int64_t>(iw) * C_in;
      float vx[8], vg[8];
      load_bf16x8_ldg(px + c, vx);
      load_bf16x8_ldg(px + c_gate, vg);

      // Contribution to output 0 (kw = col, valid for col in 0..2)
      if (col < 3) {
        const __nv_bfloat16* wrow = p.w_packed + static_cast<int64_t>(kh * 3 + col) * C_in;
        float wx[8], wg[8];
        load_bf16x8_ldg(wrow + c, wx);
        load_bf16x8_ldg(wrow + c_gate, wg);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          ax0[i] = __fmaf_rn(vx[i], wx[i], ax0[i]);
          ag0[i] = __fmaf_rn(vg[i], wg[i], ag0[i]);
        }
      }
      // Contribution to output 1 (kw = col - 1, valid for col in 1..3)
      if (has_w1 && col >= 1) {
        const __nv_bfloat16* wrow = p.w_packed + static_cast<int64_t>(kh * 3 + (col - 1)) * C_in;
        float wx[8], wg[8];
        load_bf16x8_ldg(wrow + c, wx);
        load_bf16x8_ldg(wrow + c_gate, wg);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          ax1[i] = __fmaf_rn(vx[i], wx[i], ax1[i]);
          ag1[i] = __fmaf_rn(vg[i], wg[i], ag1[i]);
        }
      }
    }
  }

  __nv_bfloat16* row_out = p.out + batch_out_off + static_cast<int64_t>(h) * p.W * p.C_out;
  {
    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      o2[i] = __floats2bfloat162_rn(ax0[2 * i] * fast_silu(ag0[2 * i]), ax0[2 * i + 1] * fast_silu(ag0[2 * i + 1]));
    }
    *reinterpret_cast<uint4*>(row_out + static_cast<int64_t>(w_base) * p.C_out + c) = ov;
  }
  if (has_w1) {
    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      o2[i] = __floats2bfloat162_rn(ax1[2 * i] * fast_silu(ag1[2 * i]), ax1[2 * i + 1] * fast_silu(ag1[2 * i + 1]));
    }
    *reinterpret_cast<uint4*>(row_out + static_cast<int64_t>(w_base + 1) * p.C_out + c) = ov;
  }
}

// ---------------------------------------------------------------------------
// 2. Deterministic Fused SanaLinearAttention (head_dim == 32):
//    Uses 16-byte vectorized uint4 loads for K/V staging + higher split-S occupancy.
// ---------------------------------------------------------------------------

struct SanaLinAttnReduceParams {
  float* kv_part;            // [B * H, n_splits, 33, 32]
  const __nv_bfloat16* qkv;  // [B, S, 3 * H * 32]
  int32_t B;
  int32_t S;
  int32_t H;
  int32_t n_splits;
};

__global__ void sana_linattn_reduce_kernel(const SanaLinAttnReduceParams __grid_constant__ p) {
  // Grid: (n_splits, B * H), Block: 256 threads (8 warps)
  // Stage 16 tokens per iteration using vectorized uint4 (8 BF16) loads:
  // 16 tokens x 32 dims = 512 BF16 = 64 uint4 loads -> 64 threads load K, 64 threads load V in 1 step!
  const int split_id = static_cast<int>(blockIdx.x);
  const int bh = static_cast<int>(blockIdx.y);
  const int b = bh / p.H;
  const int h = bh - b * p.H;

  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const int chunk = (p.S + p.n_splits - 1) / p.n_splits;
  const int s_start = split_id * chunk;
  const int s_end = (s_start + chunk < p.S) ? (s_start + chunk) : p.S;

  const int64_t D_inner = static_cast<int64_t>(p.H) * 32;
  const int64_t row_stride = 3 * D_inner;
  const __nv_bfloat16* base_k =
      p.qkv + static_cast<int64_t>(b) * p.S * row_stride + D_inner + static_cast<int64_t>(h) * 32;
  const __nv_bfloat16* base_v = base_k + D_inner;

  __shared__ float smem_k[16][32];
  __shared__ float smem_v[16][32];

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float ksum_acc = 0.0f;

  // Thread mapping for staging 16 tokens x 4 uint4s = 64 uint4s for K (tids 0..63), 64 for V (tids 64..127)
  const int load_tok = (threadIdx.x & 63) >> 2;  // 0..15
  const int load_vec = (threadIdx.x & 3);        // 0..3 (8 elems each -> 0..31)
  const bool is_k_loader = (threadIdx.x < 64);
  const bool is_v_loader = (threadIdx.x >= 64 && threadIdx.x < 128);

  for (int s0 = s_start; s0 < s_end; s0 += 16) {
    if (is_k_loader || is_v_loader) {
      const int s = s0 + load_tok;
      const int d0 = load_vec * 8;
      if (s < s_end) {
        const __nv_bfloat16* ptr = (is_k_loader ? base_k : base_v) + static_cast<int64_t>(s) * row_stride + d0;
        const uint4 v = *reinterpret_cast<const uint4*>(ptr);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        float* dst_row = is_k_loader ? smem_k[load_tok] : smem_v[load_tok];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(v2[i]);
          if (is_k_loader) {
            dst_row[d0 + 2 * i] = (f.x > 0.0f) ? f.x : 0.0f;
            dst_row[d0 + 2 * i + 1] = (f.y > 0.0f) ? f.y : 0.0f;
          } else {
            dst_row[d0 + 2 * i] = f.x;
            dst_row[d0 + 2 * i + 1] = f.y;
          }
        }
      } else {
        float* dst_row = is_k_loader ? smem_k[load_tok] : smem_v[load_tok];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          dst_row[d0 + i] = 0.0f;
        }
      }
    }
    __syncthreads();

    const int r0 = wid * 4;
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      const float vj = smem_v[t][lane];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        acc[r] = __fmaf_rn(smem_k[t][r0 + r], vj, acc[r]);
      }
      if (wid == 0) {
        ksum_acc += smem_k[t][lane];
      }
    }
    __syncthreads();
  }

  float* dst = p.kv_part + (static_cast<int64_t>(bh) * p.n_splits + split_id) * (33 * 32);
  const int r0 = wid * 4;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    dst[(r0 + r) * 32 + lane] = acc[r];
  }
  if (wid == 0) {
    dst[32 * 32 + lane] = ksum_acc;
  }
}

struct SanaLinAttnApplyParams {
  __nv_bfloat16* out;        // [B, S, H * 32]
  const __nv_bfloat16* qkv;  // [B, S, 3 * H * 32]
  const float* kv_part;      // [B * H, n_splits, 33, 32]
  int32_t B;
  int32_t S;
  int32_t H;
  int32_t n_splits;
};

__global__ void sana_linattn_apply_kernel(const SanaLinAttnApplyParams __grid_constant__ p) {
  // Grid: (ceil(S / 32), B * H), Block: 256 threads (8 warps; each warp handles 4 tokens)
  __shared__ float smem_kv[32][33];
  __shared__ float smem_ksum[32];

  const int bh = static_cast<int>(blockIdx.y);
  const int b = bh / p.H;
  const int h = bh - b * p.H;

  const float* part_base = p.kv_part + static_cast<int64_t>(bh) * p.n_splits * (33 * 32);
  for (int idx = static_cast<int>(threadIdx.x); idx < 32 * 32; idx += 256) {
    float sum = 0.0f;
    for (int sp = 0; sp < p.n_splits; ++sp) {
      sum += part_base[sp * (33 * 32) + idx];
    }
    smem_kv[idx >> 5][idx & 31] = sum;
  }
  if (threadIdx.x < 32) {
    float sum = 0.0f;
    for (int sp = 0; sp < p.n_splits; ++sp) {
      sum += part_base[sp * (33 * 32) + 32 * 32 + threadIdx.x];
    }
    smem_ksum[threadIdx.x] = sum;
  }
  __syncthreads();

  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int s_base = static_cast<int>(blockIdx.x) * 64 + wid * 8;

  const int64_t D_inner = static_cast<int64_t>(p.H) * 32;
  const int64_t qkv_stride = 3 * D_inner;
  const __nv_bfloat16* base_q = p.qkv + static_cast<int64_t>(b) * p.S * qkv_stride + static_cast<int64_t>(h) * 32;
  __nv_bfloat16* base_out = p.out + static_cast<int64_t>(b) * p.S * D_inner + static_cast<int64_t>(h) * 32;

  const float ksum_lane = smem_ksum[lane];

  // Process 8 tokens per warp in two 4-token register-blocked passes (4x smem_kv reuse + 4x FMA ILP).
#pragma unroll
  for (int blk = 0; blk < 2; ++blk) {
    const int s0 = s_base + blk * 4;
    if (s0 >= p.S) break;
    float qv[4];
    float inv_d[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int s = s0 + t;
      if (s < p.S) {
        const float qr = __bfloat162float(base_q[static_cast<int64_t>(s) * qkv_stride + lane]);
        qv[t] = (qr > 0.0f) ? qr : 0.0f;
        inv_d[t] = 1.0f / fmaxf(warp_reduce_sum(qv[t] * ksum_lane), 1e-6f);
      } else {
        qv[t] = 0.0f;
        inv_d[t] = 1.0f;
      }
    }
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const float kv_val = smem_kv[i][lane];
      acc0 = __fmaf_rn(__shfl_sync(0xffffffffu, qv[0], i), kv_val, acc0);
      acc1 = __fmaf_rn(__shfl_sync(0xffffffffu, qv[1], i), kv_val, acc1);
      acc2 = __fmaf_rn(__shfl_sync(0xffffffffu, qv[2], i), kv_val, acc2);
      acc3 = __fmaf_rn(__shfl_sync(0xffffffffu, qv[3], i), kv_val, acc3);
    }
    if (s0 + 0 < p.S) base_out[static_cast<int64_t>(s0 + 0) * D_inner + lane] = __float2bfloat16_rn(acc0 * inv_d[0]);
    if (s0 + 1 < p.S) base_out[static_cast<int64_t>(s0 + 1) * D_inner + lane] = __float2bfloat16_rn(acc1 * inv_d[1]);
    if (s0 + 2 < p.S) base_out[static_cast<int64_t>(s0 + 2) * D_inner + lane] = __float2bfloat16_rn(acc2 * inv_d[2]);
    if (s0 + 3 < p.S) base_out[static_cast<int64_t>(s0 + 3) * D_inner + lane] = __float2bfloat16_rn(acc3 * inv_d[3]);
  }
}

// ---------------------------------------------------------------------------
// 3. Race-Free Cross-Block Fused Add/ResidualGateAdd + LayerNorm + Modulate
// ---------------------------------------------------------------------------

struct AddLnModulateParams {
  __nv_bfloat16* res_out;
  __nv_bfloat16* norm_out;
  const __nv_bfloat16* res_in;
  const __nv_bfloat16* update;
  const __nv_bfloat16* gate;
  const __nv_bfloat16* scale;
  const __nv_bfloat16* shift;
  int64_t M;
  int64_t S;
  int64_t D;
  float eps;
  bool has_gate;
};

__global__ void add_ln_modulate_kernel(const AddLnModulateParams __grid_constant__ p) {
  __shared__ float smem1[8];
  __shared__ float smem2[8];
  const int64_t m = blockIdx.x;
  if (m >= p.M) return;
  const int64_t b = m / p.S;
  const int n_vec = static_cast<int>(p.D >> 3);

  const uint4* r_u4 = reinterpret_cast<const uint4*>(p.res_in + m * p.D);
  const uint4* u_u4 = reinterpret_cast<const uint4*>(p.update + m * p.D);
  const uint4* g_u4 = p.has_gate ? reinterpret_cast<const uint4*>(p.gate + b * p.D) : nullptr;
  const uint4* sc_u4 = reinterpret_cast<const uint4*>(p.scale + b * p.D);
  const uint4* sh_u4 = reinterpret_cast<const uint4*>(p.shift + b * p.D);
  uint4* res_out_u4 = reinterpret_cast<uint4*>(p.res_out + m * p.D);
  uint4* norm_out_u4 = reinterpret_cast<uint4*>(p.norm_out + m * p.D);

  uint4 reg_res[2];
  float sum1 = 0.0f;
  float sum2 = 0.0f;
  int reg_idx = 0;
  for (int vi = threadIdx.x; vi < n_vec; vi += 256) {
    const uint4 rv = r_u4[vi];
    const uint4 uv = u_u4[vi];
    const uint4 gv = p.has_gate ? g_u4[vi] : uint4{};
    uint4 new_rv;
    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
    __nv_bfloat162* nr2 = reinterpret_cast<__nv_bfloat162*>(&new_rv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 rf = __bfloat1622float2(r2[j]);
      const float2 uf = __bfloat1622float2(u2[j]);
      float a0, a1;
      if (p.has_gate) {
        const float2 gf = __bfloat1622float2(g2[j]);
        a0 = __fmaf_rn(gf.x, uf.x, rf.x);
        a1 = __fmaf_rn(gf.y, uf.y, rf.y);
      } else {
        a0 = rf.x + uf.x;
        a1 = rf.y + uf.y;
      }
      const __nv_bfloat162 added = __floats2bfloat162_rn(a0, a1);
      nr2[j] = added;
      const float2 af = __bfloat1622float2(added);
      sum1 += af.x + af.y;
      sum2 = __fmaf_rn(af.x, af.x, sum2);
      sum2 = __fmaf_rn(af.y, af.y, sum2);
    }
    res_out_u4[vi] = new_rv;
    if (reg_idx < 2) reg_res[reg_idx] = new_rv;
    ++reg_idx;
  }

  float tot1, tot2;
  block_reduce_sum2_256(sum1, sum2, smem1, smem2, tot1, tot2);
  const float inv_d = 1.0f / static_cast<float>(p.D);
  const float mean = tot1 * inv_d;
  const float var = fmaxf(tot2 * inv_d - mean * mean, 0.0f);
  const float inv_std = rsqrtf(var + p.eps);

  reg_idx = 0;
  for (int vi = threadIdx.x; vi < n_vec; vi += 256) {
    const uint4 rv = (reg_idx < 2) ? reg_res[reg_idx] : res_out_u4[vi];
    ++reg_idx;
    const uint4 scv = sc_u4[vi];
    const uint4 shv = sh_u4[vi];
    uint4 ov;
    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
    const __nv_bfloat162* sc2 = reinterpret_cast<const __nv_bfloat162*>(&scv);
    const __nv_bfloat162* sh2 = reinterpret_cast<const __nv_bfloat162*>(&shv);
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 rf = __bfloat1622float2(r2[j]);
      const float2 scf = __bfloat1622float2(sc2[j]);
      const float2 shf = __bfloat1622float2(sh2[j]);
      const float nx = (rf.x - mean) * inv_std;
      const float ny = (rf.y - mean) * inv_std;
      o2[j] = __floats2bfloat162_rn(__fmaf_rn(nx, 1.0f + scf.x, shf.x), __fmaf_rn(ny, 1.0f + scf.y, shf.y));
    }
    norm_out_u4[vi] = ov;
  }
}

struct LnModulateParams {
  __nv_bfloat16* out;
  const __nv_bfloat16* x;
  const __nv_bfloat16* scale;
  const __nv_bfloat16* shift;
  int64_t M;
  int64_t S;
  int64_t D;
  float eps;
};

__global__ void ln_modulate_kernel(const LnModulateParams __grid_constant__ p) {
  __shared__ float smem1[8];
  __shared__ float smem2[8];
  const int64_t m = blockIdx.x;
  if (m >= p.M) return;
  const int64_t b = m / p.S;
  const int n_vec = static_cast<int>(p.D >> 3);

  const uint4* x_u4 = reinterpret_cast<const uint4*>(p.x + m * p.D);
  const uint4* sc_u4 = reinterpret_cast<const uint4*>(p.scale + b * p.D);
  const uint4* sh_u4 = reinterpret_cast<const uint4*>(p.shift + b * p.D);
  uint4* out_u4 = reinterpret_cast<uint4*>(p.out + m * p.D);

  uint4 reg_x[2];
  float sum1 = 0.0f;
  float sum2 = 0.0f;
  int reg_idx = 0;
  for (int vi = threadIdx.x; vi < n_vec; vi += 256) {
    const uint4 xv = x_u4[vi];
    if (reg_idx < 2) reg_x[reg_idx] = xv;
    ++reg_idx;
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(x2[j]);
      sum1 += xf.x + xf.y;
      sum2 = __fmaf_rn(xf.x, xf.x, sum2);
      sum2 = __fmaf_rn(xf.y, xf.y, sum2);
    }
  }

  float tot1, tot2;
  block_reduce_sum2_256(sum1, sum2, smem1, smem2, tot1, tot2);
  const float inv_d = 1.0f / static_cast<float>(p.D);
  const float mean = tot1 * inv_d;
  const float var = fmaxf(tot2 * inv_d - mean * mean, 0.0f);
  const float inv_std = rsqrtf(var + p.eps);

  reg_idx = 0;
  for (int vi = threadIdx.x; vi < n_vec; vi += 256) {
    const uint4 xv = (reg_idx < 2) ? reg_x[reg_idx] : x_u4[vi];
    ++reg_idx;
    const uint4 scv = sc_u4[vi];
    const uint4 shv = sh_u4[vi];
    uint4 ov;
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* sc2 = reinterpret_cast<const __nv_bfloat162*>(&scv);
    const __nv_bfloat162* sh2 = reinterpret_cast<const __nv_bfloat162*>(&shv);
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(x2[j]);
      const float2 scf = __bfloat1622float2(sc2[j]);
      const float2 shf = __bfloat1622float2(sh2[j]);
      const float nx = (xf.x - mean) * inv_std;
      const float ny = (xf.y - mean) * inv_std;
      o2[j] = __floats2bfloat162_rn(__fmaf_rn(nx, 1.0f + scf.x, shf.x), __fmaf_rn(ny, 1.0f + scf.y, shf.y));
    }
    out_u4[vi] = ov;
  }
}

struct Ops {
  static void nhwc_dwconv3x3_bias_glu(
      tvm::ffi::TensorView out, tvm::ffi::TensorView in, tvm::ffi::TensorView w_packed, tvm::ffi::TensorView bias) {
    using namespace host;
    const int32_t B = static_cast<int32_t>(out.size(0));
    const int32_t H = static_cast<int32_t>(out.size(1));
    const int32_t W = static_cast<int32_t>(out.size(2));
    const int32_t C_out = static_cast<int32_t>(out.size(3));
    CHECK_HOST(C_out % 8 == 0) << "C_out must be multiple of 8";

    NhwcDwConv3x3BiasGluParams params{
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        static_cast<const __nv_bfloat16*>(in.data_ptr()),
        static_cast<const __nv_bfloat16*>(w_packed.data_ptr()),
        static_cast<const __nv_bfloat16*>(bias.data_ptr()),
        B,
        H,
        W,
        C_out,
    };
    const dim3 grid(
        static_cast<uint32_t>((C_out + 1023) / 1024), static_cast<uint32_t>((W + 1) / 2), static_cast<uint32_t>(B * H));
    const dim3 block(128);
    LaunchKernel(grid, block, out.device())(nhwc_dwconv3x3_bias_glu_kernel, params);
  }

  static void sana_linear_attn_d32(tvm::ffi::TensorView out, tvm::ffi::TensorView qkv, tvm::ffi::TensorView kv_part) {
    using namespace host;
    const int32_t B = static_cast<int32_t>(out.size(0));
    const int32_t S = static_cast<int32_t>(out.size(1));
    const int32_t D_inner = static_cast<int32_t>(out.size(2));
    CHECK_HOST(D_inner % 32 == 0) << "D_inner must be multiple of 32";
    const int32_t H = D_inner / 32;
    const int32_t n_splits = static_cast<int32_t>(kv_part.size(1));

    SanaLinAttnReduceParams rp{
        static_cast<float*>(kv_part.data_ptr()),
        static_cast<const __nv_bfloat16*>(qkv.data_ptr()),
        B,
        S,
        H,
        n_splits,
    };
    LaunchKernel(dim3(static_cast<uint32_t>(n_splits), static_cast<uint32_t>(B * H)), dim3(256), out.device())(
        sana_linattn_reduce_kernel, rp);

    SanaLinAttnApplyParams ap{
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        static_cast<const __nv_bfloat16*>(qkv.data_ptr()),
        static_cast<const float*>(kv_part.data_ptr()),
        B,
        S,
        H,
        n_splits,
    };
    LaunchKernel(dim3(static_cast<uint32_t>((S + 63) / 64), static_cast<uint32_t>(B * H)), dim3(256), out.device())(
        sana_linattn_apply_kernel, ap);
  }

  static void add_ln_modulate(
      tvm::ffi::TensorView res_out,
      tvm::ffi::TensorView norm_out,
      tvm::ffi::TensorView res_in,
      tvm::ffi::TensorView update,
      tvm::ffi::TensorView gate,
      tvm::ffi::TensorView scale,
      tvm::ffi::TensorView shift,
      int64_t seq_len,
      double eps,
      bool has_gate) {
    using namespace host;
    const int64_t M = res_out.size(0);
    const int64_t D = res_out.size(1);
    CHECK_HOST(D % 8 == 0) << "D must be multiple of 8";
    AddLnModulateParams params{
        static_cast<__nv_bfloat16*>(res_out.data_ptr()),
        static_cast<__nv_bfloat16*>(norm_out.data_ptr()),
        static_cast<const __nv_bfloat16*>(res_in.data_ptr()),
        static_cast<const __nv_bfloat16*>(update.data_ptr()),
        has_gate ? static_cast<const __nv_bfloat16*>(gate.data_ptr()) : nullptr,
        static_cast<const __nv_bfloat16*>(scale.data_ptr()),
        static_cast<const __nv_bfloat16*>(shift.data_ptr()),
        M,
        seq_len,
        D,
        static_cast<float>(eps),
        has_gate,
    };
    LaunchKernel(dim3(static_cast<uint32_t>(M)), dim3(256), res_out.device())(add_ln_modulate_kernel, params);
  }

  static void ln_modulate(
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView scale,
      tvm::ffi::TensorView shift,
      int64_t seq_len,
      double eps) {
    using namespace host;
    const int64_t M = out.size(0);
    const int64_t D = out.size(1);
    CHECK_HOST(D % 8 == 0) << "D must be multiple of 8";
    LnModulateParams params{
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const __nv_bfloat16*>(scale.data_ptr()),
        static_cast<const __nv_bfloat16*>(shift.data_ptr()),
        M,
        seq_len,
        D,
        static_cast<float>(eps),
    };
    LaunchKernel(dim3(static_cast<uint32_t>(M)), dim3(256), out.device())(ln_modulate_kernel, params);
  }
};

}  // namespace sana_sm120_ops

}  // namespace sglang
