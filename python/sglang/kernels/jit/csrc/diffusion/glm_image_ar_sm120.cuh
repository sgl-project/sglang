// SPDX-License-Identifier: Apache-2.0
// Blackwell SM120 single-token autoregressive decode kernels for GLM-Image AR.
//
// All kernels read step/position counters directly from GPU device scalars so
// the entire 40-layer single-token decode step + sampling + counter advance
// captures into a single monolithic CUDA Graph with zero per-token host syncs.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <type_traits>

namespace sglang {

namespace glm_image_ar_sm120 {

constexpr int kWarpSize = 32;
constexpr int kGemvWarps = 4;
constexpr int kGemvThreads = kGemvWarps * kWarpSize;  // 128
constexpr int kFlashSplits = 64;
constexpr int kFlashTileKV = 16;

struct alignas(32) U4Pair {
  uint4 a;
  uint4 b;
};

__device__ __forceinline__ U4Pair ld_cs_32b(const void* ptr) {
  U4Pair out;
  uint64_t r0, r1, r2, r3;
  asm volatile("ld.global.cs.v4.u64 {%0, %1, %2, %3}, [%4];" : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3) : "l"(ptr));
  uint64_t* dst = reinterpret_cast<uint64_t*>(&out);
  dst[0] = r0;
  dst[1] = r1;
  dst[2] = r2;
  dst[3] = r3;
  return out;
}

__device__ __forceinline__ U4Pair ld_nc_32b(const void* ptr) {
  U4Pair out;
  uint64_t r0, r1, r2, r3;
  asm volatile("ld.global.nc.v4.u64 {%0, %1, %2, %3}, [%4];" : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3) : "l"(ptr));
  uint64_t* dst = reinterpret_cast<uint64_t*>(&out);
  dst[0] = r0;
  dst[1] = r1;
  dst[2] = r2;
  dst[3] = r3;
  return out;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v, float* smem_warp) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v = warp_reduce_sum(v);
  if (lane == 0) {
    smem_warp[wid] = v;
  }
  __syncthreads();
  float sum = (threadIdx.x < 8) ? smem_warp[threadIdx.x] : 0.0f;
  if (wid == 0) {
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
      smem_warp[0] = sum;
    }
  }
  __syncthreads();
  return smem_warp[0];
}

__device__ __forceinline__ float dot8_bf16(uint4 w_vec, uint4 x_vec) {
  const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_vec);
  const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_vec);
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 wf = __bfloat1622float2(w2[i]);
    const float2 xf = __bfloat1622float2(x2[i]);
    acc = __fmaf_rn(wf.x, xf.x, acc);
    acc = __fmaf_rn(wf.y, xf.y, acc);
  }
  return acc;
}

inline bool is_aligned_32(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 31u) == 0u;
}

// ---------------------------------------------------------------------------
// 1. Fused Embedding Lookup + Layer-0 Input RMSNorm
// ---------------------------------------------------------------------------

struct EmbedRmsNormParams {
  __nv_bfloat16* out_res;
  __nv_bfloat16* out_norm;
  const __nv_bfloat16* embed_table;
  const __nv_bfloat16* norm_w;
  const int64_t* d_cur_token;
  int64_t hidden_size;
  float eps;
};

__global__ void embed_rmsnorm_kernel(const EmbedRmsNormParams __grid_constant__ p) {
  __shared__ float smem_warp[8];
  const int64_t tok = p.d_cur_token[0];
  const __nv_bfloat16* row = p.embed_table + tok * p.hidden_size;
  const int n_vec = static_cast<int>(p.hidden_size >> 3);

  float sum_sq = 0.0f;
  for (int vi = threadIdx.x; vi < n_vec; vi += 256) {
    const uint4 xv = reinterpret_cast<const uint4*>(row)[vi];
    reinterpret_cast<uint4*>(p.out_res)[vi] = xv;
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(x2[j]);
      sum_sq = __fmaf_rn(xf.x, xf.x, sum_sq);
      sum_sq = __fmaf_rn(xf.y, xf.y, sum_sq);
    }
  }
  const float total_sq = block_reduce_sum_256(sum_sq, smem_warp);
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(p.hidden_size) + p.eps);

  for (int vi = threadIdx.x; vi < n_vec; vi += 256) {
    const uint4 xv = reinterpret_cast<const uint4*>(p.out_res)[vi];
    const uint4 wv = reinterpret_cast<const uint4*>(p.norm_w)[vi];
    uint4 ov;
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(x2[j]);
      const __nv_bfloat162 normed = __floats2bfloat162_rn(xf.x * inv_rms, xf.y * inv_rms);
      o2[j] = __hmul2(normed, w2[j]);
    }
    reinterpret_cast<uint4*>(p.out_norm)[vi] = ov;
  }
}

// ---------------------------------------------------------------------------
// 2. Fused Post-RMSNorm + Residual Add + Next Pre-RMSNorm
// ---------------------------------------------------------------------------

struct PostNormAddPreNormParams {
  __nv_bfloat16* res;
  __nv_bfloat16* out_norm;
  const __nv_bfloat16* in_x;
  const __nv_bfloat16* post_w;
  const __nv_bfloat16* pre_w;
  int64_t hidden_size;
  float eps;
};

__global__ void post_norm_add_pre_norm_kernel(const PostNormAddPreNormParams __grid_constant__ p) {
  __shared__ float smem_warp[8];
  const int n_vec = static_cast<int>(p.hidden_size >> 3);

  float sum_sq1 = 0.0f;
  for (int vi = threadIdx.x; vi < n_vec; vi += 256) {
    const uint4 xv = reinterpret_cast<const uint4*>(p.in_x)[vi];
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(x2[j]);
      sum_sq1 = __fmaf_rn(xf.x, xf.x, sum_sq1);
      sum_sq1 = __fmaf_rn(xf.y, xf.y, sum_sq1);
    }
  }
  const float inv1 = rsqrtf(block_reduce_sum_256(sum_sq1, smem_warp) / static_cast<float>(p.hidden_size) + p.eps);

  float sum_sq2 = 0.0f;
  for (int vi = threadIdx.x; vi < n_vec; vi += 256) {
    const uint4 xv = reinterpret_cast<const uint4*>(p.in_x)[vi];
    const uint4 pwv = reinterpret_cast<const uint4*>(p.post_w)[vi];
    const uint4 rv = reinterpret_cast<const uint4*>(p.res)[vi];
    uint4 new_rv;
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* pw2 = reinterpret_cast<const __nv_bfloat162*>(&pwv);
    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
    __nv_bfloat162* nr2 = reinterpret_cast<__nv_bfloat162*>(&new_rv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(x2[j]);
      const __nv_bfloat162 normed = __floats2bfloat162_rn(xf.x * inv1, xf.y * inv1);
      const __nv_bfloat162 scaled = __hmul2(normed, pw2[j]);
      const __nv_bfloat162 added = __hadd2(r2[j], scaled);
      nr2[j] = added;
      const float2 rf = __bfloat1622float2(added);
      sum_sq2 = __fmaf_rn(rf.x, rf.x, sum_sq2);
      sum_sq2 = __fmaf_rn(rf.y, rf.y, sum_sq2);
    }
    reinterpret_cast<uint4*>(p.res)[vi] = new_rv;
  }
  const float inv2 = rsqrtf(block_reduce_sum_256(sum_sq2, smem_warp) / static_cast<float>(p.hidden_size) + p.eps);

  for (int vi = threadIdx.x; vi < n_vec; vi += 256) {
    const uint4 rv = reinterpret_cast<const uint4*>(p.res)[vi];
    const uint4 wv = reinterpret_cast<const uint4*>(p.pre_w)[vi];
    uint4 ov;
    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 rf = __bfloat1622float2(r2[j]);
      const __nv_bfloat162 normed = __floats2bfloat162_rn(rf.x * inv2, rf.y * inv2);
      o2[j] = __hmul2(normed, w2[j]);
    }
    reinterpret_cast<uint4*>(p.out_norm)[vi] = ov;
  }
}

// ---------------------------------------------------------------------------
// 3. Zero-Copy 3-Pointer SM120 Streaming BF16 QKV GEMV (coalesced 32B loads)
// ---------------------------------------------------------------------------

struct QkvGemvParams {
  __nv_bfloat16* q_out;
  __nv_bfloat16* k_out;
  __nv_bfloat16* v_out;
  const __nv_bfloat16* x;
  const __nv_bfloat16* w_q;
  const __nv_bfloat16* w_k;
  const __nv_bfloat16* w_v;
  const __nv_bfloat16* b_q;
  const __nv_bfloat16* b_k;
  const __nv_bfloat16* b_v;
  int64_t K;
  int64_t N_q;
  int64_t N_k;
  int64_t N_v;
  bool has_bias;
};

template <bool kVec32>
__global__ void bf16_qkv_gemv_kernel(const QkvGemvParams __grid_constant__ p) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kGemvWarps + wid;
  const int64_t n_total = p.N_q + p.N_k + p.N_v;
  if (row >= n_total) return;

  const __nv_bfloat16* w_row = nullptr;
  const __nv_bfloat16* b_ptr = nullptr;
  __nv_bfloat16* out_ptr = nullptr;

  if (row < p.N_q) {
    w_row = p.w_q + row * p.K;
    b_ptr = p.has_bias ? (p.b_q + row) : nullptr;
    out_ptr = p.q_out + row;
  } else if (row < p.N_q + p.N_k) {
    const int64_t local_row = row - p.N_q;
    w_row = p.w_k + local_row * p.K;
    b_ptr = p.has_bias ? (p.b_k + local_row) : nullptr;
    out_ptr = p.k_out + local_row;
  } else {
    const int64_t local_row = row - p.N_q - p.N_k;
    w_row = p.w_v + local_row * p.K;
    b_ptr = p.has_bias ? (p.b_v + local_row) : nullptr;
    out_ptr = p.v_out + local_row;
  }

  float acc = 0.0f;
  if constexpr (kVec32) {
    const int k_vec16 = static_cast<int>(p.K >> 4);
    const U4Pair* x_u = reinterpret_cast<const U4Pair*>(p.x);
    const U4Pair* w_u = reinterpret_cast<const U4Pair*>(w_row);
#pragma unroll 4
    for (int vi = lane; vi < k_vec16; vi += 32) {
      const U4Pair xv = ld_nc_32b(x_u + vi);
      const U4Pair wv = ld_cs_32b(w_u + vi);
      acc += dot8_bf16(wv.a, xv.a) + dot8_bf16(wv.b, xv.b);
    }
  } else {
    const int k_vec8 = static_cast<int>(p.K >> 3);
    const uint4* x_u = reinterpret_cast<const uint4*>(p.x);
    const uint4* w_u = reinterpret_cast<const uint4*>(w_row);
#pragma unroll 4
    for (int vi = lane; vi < k_vec8; vi += 32) {
      acc += dot8_bf16(__ldcs(w_u + vi), __ldg(x_u + vi));
    }
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    if (b_ptr != nullptr) {
      acc += __bfloat162float(*b_ptr);
    }
    *out_ptr = __float2bfloat16_rn(acc);
  }
}

// ---------------------------------------------------------------------------
// 4. Fused SM120 Streaming BF16 Gate+Up SwiGLU GEMV (coalesced 32B loads)
// ---------------------------------------------------------------------------

struct GateUpSwigluGemvParams {
  __nv_bfloat16* out;
  const __nv_bfloat16* x;
  const __nv_bfloat16* w_gate_up;
  int64_t K;
  int64_t N_half;
};

template <bool kVec32>
__global__ void bf16_gate_up_swiglu_gemv_kernel(const GateUpSwigluGemvParams __grid_constant__ p) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kGemvWarps + wid;
  if (row >= p.N_half) return;

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  if constexpr (kVec32) {
    const int k_vec16 = static_cast<int>(p.K >> 4);
    const U4Pair* x_u = reinterpret_cast<const U4Pair*>(p.x);
    const U4Pair* wg_u = reinterpret_cast<const U4Pair*>(p.w_gate_up + row * p.K);
    const U4Pair* wu_u = reinterpret_cast<const U4Pair*>(p.w_gate_up + (row + p.N_half) * p.K);
#pragma unroll 4
    for (int vi = lane; vi < k_vec16; vi += 32) {
      const U4Pair xv = ld_nc_32b(x_u + vi);
      const U4Pair wgv = ld_cs_32b(wg_u + vi);
      const U4Pair wuv = ld_cs_32b(wu_u + vi);
      acc_g += dot8_bf16(wgv.a, xv.a) + dot8_bf16(wgv.b, xv.b);
      acc_u += dot8_bf16(wuv.a, xv.a) + dot8_bf16(wuv.b, xv.b);
    }
  } else {
    const int k_vec8 = static_cast<int>(p.K >> 3);
    const uint4* x_u = reinterpret_cast<const uint4*>(p.x);
    const uint4* wg_u = reinterpret_cast<const uint4*>(p.w_gate_up + row * p.K);
    const uint4* wu_u = reinterpret_cast<const uint4*>(p.w_gate_up + (row + p.N_half) * p.K);
#pragma unroll 4
    for (int vi = lane; vi < k_vec8; vi += 32) {
      const uint4 xv = __ldg(x_u + vi);
      acc_g += dot8_bf16(__ldcs(wg_u + vi), xv);
      acc_u += dot8_bf16(__ldcs(wu_u + vi), xv);
    }
  }
  acc_g = warp_reduce_sum(acc_g);
  acc_u = warp_reduce_sum(acc_u);
  if (lane == 0) {
    const float silu_g = acc_g / (1.0f + __expf(-acc_g));
    p.out[row] = __float2bfloat16_rn(silu_g * acc_u);
  }
}

// ---------------------------------------------------------------------------
// 5. Generic SM120 Streaming BF16 GEMV (o_proj, down_proj, scaled lm_head)
// ---------------------------------------------------------------------------

template <typename OutT>
struct GemvParams {
  OutT* out;
  const __nv_bfloat16* x;
  const __nv_bfloat16* w;
  int64_t K;
  int64_t N;
  float scale;
};

template <typename OutT, bool kVec32>
__global__ void bf16_gemv_kernel(const GemvParams<OutT> __grid_constant__ p) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kGemvWarps + wid;
  if (row >= p.N) return;

  float acc = 0.0f;
  if constexpr (kVec32) {
    const int k_vec16 = static_cast<int>(p.K >> 4);
    const U4Pair* x_u = reinterpret_cast<const U4Pair*>(p.x);
    const U4Pair* w_u = reinterpret_cast<const U4Pair*>(p.w + row * p.K);
#pragma unroll 4
    for (int vi = lane; vi < k_vec16; vi += 32) {
      const U4Pair xv = ld_nc_32b(x_u + vi);
      const U4Pair wv = ld_cs_32b(w_u + vi);
      acc += dot8_bf16(wv.a, xv.a) + dot8_bf16(wv.b, xv.b);
    }
  } else {
    const int k_vec8 = static_cast<int>(p.K >> 3);
    const uint4* x_u = reinterpret_cast<const uint4*>(p.x);
    const uint4* w_u = reinterpret_cast<const uint4*>(p.w + row * p.K);
#pragma unroll 4
    for (int vi = lane; vi < k_vec8; vi += 32) {
      acc += dot8_bf16(__ldcs(w_u + vi), __ldg(x_u + vi));
    }
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    if constexpr (std::is_same_v<OutT, float>) {
      p.out[row] = acc * p.scale;
    } else {
      p.out[row] = __float2bfloat16_rn(acc);
    }
  }
}

// ---------------------------------------------------------------------------
// 6. Partial-Rotary 3D MRoPE + Static KV Cache Append (rotary_dim=64, D=128)
// ---------------------------------------------------------------------------

struct MropeKvAppendParams {
  __nv_bfloat16* q;
  const __nv_bfloat16* k;
  const __nv_bfloat16* v;
  __nv_bfloat16* k_cache;
  __nv_bfloat16* v_cache;
  const __nv_bfloat16* cos_table;
  const __nv_bfloat16* sin_table;
  const int32_t* d_step;
  const int32_t* d_kv_pos;
  int32_t num_q_heads;
  int32_t num_kv_heads;
};

__global__ void mrope_kv_append_kernel(const MropeKvAppendParams __grid_constant__ p) {
  const int bid = blockIdx.x;
  const int lane = threadIdx.x;
  const int step = p.d_step[0];
  const int kv_pos = p.d_kv_pos[0];

  const __nv_bfloat16* cos_row = p.cos_table + static_cast<int64_t>(step) * 64;
  const __nv_bfloat16* sin_row = p.sin_table + static_cast<int64_t>(step) * 64;

  if (bid < p.num_q_heads) {
    __nv_bfloat16* qh = p.q + static_cast<int64_t>(bid) * 128;
    const float q0 = __bfloat162float(qh[lane]);
    const float q1 = __bfloat162float(qh[lane + 32]);
    const float c0 = __bfloat162float(cos_row[lane]);
    const float s0 = __bfloat162float(sin_row[lane]);
    const float c1 = __bfloat162float(cos_row[lane + 32]);
    const float s1 = __bfloat162float(sin_row[lane + 32]);
    qh[lane] = __float2bfloat16_rn(__fmaf_rn(q0, c0, -q1 * s0));
    qh[lane + 32] = __float2bfloat16_rn(__fmaf_rn(q1, c1, q0 * s1));
  } else if (bid < p.num_q_heads + p.num_kv_heads) {
    const int kvh = bid - p.num_q_heads;
    const __nv_bfloat16* kh = p.k + static_cast<int64_t>(kvh) * 128;
    __nv_bfloat16* dst = p.k_cache + (static_cast<int64_t>(kv_pos) * p.num_kv_heads + kvh) * 128;
    const float k0 = __bfloat162float(kh[lane]);
    const float k1 = __bfloat162float(kh[lane + 32]);
    const float c0 = __bfloat162float(cos_row[lane]);
    const float s0 = __bfloat162float(sin_row[lane]);
    const float c1 = __bfloat162float(cos_row[lane + 32]);
    const float s1 = __bfloat162float(sin_row[lane + 32]);
    dst[lane] = __float2bfloat16_rn(__fmaf_rn(k0, c0, -k1 * s0));
    dst[lane + 32] = __float2bfloat16_rn(__fmaf_rn(k1, c1, k0 * s1));
    dst[lane + 64] = kh[lane + 64];
    dst[lane + 96] = kh[lane + 96];
  } else {
    const int kvh = bid - p.num_q_heads - p.num_kv_heads;
    const __nv_bfloat16* vh = p.v + static_cast<int64_t>(kvh) * 128;
    __nv_bfloat16* dst = p.v_cache + (static_cast<int64_t>(kv_pos) * p.num_kv_heads + kvh) * 128;
    dst[lane] = vh[lane];
    dst[lane + 32] = vh[lane + 32];
    dst[lane + 64] = vh[lane + 64];
    dst[lane + 96] = vh[lane + 96];
  }
}

// ---------------------------------------------------------------------------
// 7. Split-KV FlashDecoding GQA Single-Token Attention (H_q=32, H_kv=2, D=128)
// ---------------------------------------------------------------------------

struct FlashDecodeParams {
  __nv_bfloat16* out;
  const __nv_bfloat16* q;
  const __nv_bfloat16* k_cache;
  const __nv_bfloat16* v_cache;
  float* partial_m;
  float* partial_l;
  float* partial_o;
  const int32_t* d_kv_pos;
  float sm_scale;
  int32_t num_kv_heads;
  int32_t group_size;
};

__global__ void gqa_flash_decode_split_kernel(const FlashDecodeParams __grid_constant__ p) {
  const int split_id = blockIdx.x;
  const int kvh = blockIdx.y;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int kv_len = p.d_kv_pos[0] + 1;

  const int tokens_per_split = (kv_len + kFlashSplits - 1) / kFlashSplits;
  const int t_start = split_id * tokens_per_split;
  const int t_end = (t_start + tokens_per_split < kv_len) ? (t_start + tokens_per_split) : kv_len;

  const int qh0 = kvh * p.group_size + wid * 2;
  const int qh1 = qh0 + 1;

  if (t_start >= t_end) {
    if (lane == 0) {
      p.partial_m[qh0 * kFlashSplits + split_id] = -FLT_MAX;
      p.partial_l[qh0 * kFlashSplits + split_id] = 0.0f;
      p.partial_m[qh1 * kFlashSplits + split_id] = -FLT_MAX;
      p.partial_l[qh1 * kFlashSplits + split_id] = 0.0f;
    }
    return;
  }

  const uint2 qv0 = reinterpret_cast<const uint2*>(p.q + static_cast<int64_t>(qh0) * 128)[lane];
  const uint2 qv1 = reinterpret_cast<const uint2*>(p.q + static_cast<int64_t>(qh1) * 128)[lane];
  const __nv_bfloat162* q2_0 = reinterpret_cast<const __nv_bfloat162*>(&qv0);
  const __nv_bfloat162* q2_1 = reinterpret_cast<const __nv_bfloat162*>(&qv1);
  const float2 q0a = __bfloat1622float2(q2_0[0]);
  const float2 q0b = __bfloat1622float2(q2_0[1]);
  const float2 q1a = __bfloat1622float2(q2_1[0]);
  const float2 q1b = __bfloat1622float2(q2_1[1]);
  const float q0[4] = {q0a.x * p.sm_scale, q0a.y * p.sm_scale, q0b.x * p.sm_scale, q0b.y * p.sm_scale};
  const float q1[4] = {q1a.x * p.sm_scale, q1a.y * p.sm_scale, q1b.x * p.sm_scale, q1b.y * p.sm_scale};
  float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float m0 = -FLT_MAX;
  float l0 = 0.0f;
  float m1 = -FLT_MAX;
  float l1 = 0.0f;

  __shared__ __nv_bfloat16 sK[kFlashTileKV][128];
  __shared__ __nv_bfloat16 sV[kFlashTileKV][128];

  for (int tb = t_start; tb < t_end; tb += kFlashTileKV) {
    const int n_tok = (tb + kFlashTileKV <= t_end) ? kFlashTileKV : (t_end - tb);
    const int total_u4 = n_tok * 16;
    if (threadIdx.x < total_u4) {
      const int ti = threadIdx.x >> 4;
      const int ci = threadIdx.x & 15;
      const int64_t cache_idx = (static_cast<int64_t>(tb + ti) * p.num_kv_heads + kvh) * 16 + ci;
      reinterpret_cast<uint4*>(sK[ti])[ci] = __ldcs(reinterpret_cast<const uint4*>(p.k_cache) + cache_idx);
      reinterpret_cast<uint4*>(sV[ti])[ci] = __ldcs(reinterpret_cast<const uint4*>(p.v_cache) + cache_idx);
    }
    __syncthreads();

    for (int ti = 0; ti < n_tok; ++ti) {
      const uint2 kv = reinterpret_cast<const uint2*>(sK[ti])[lane];
      const uint2 vv = reinterpret_cast<const uint2*>(sV[ti])[lane];
      const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
      const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
      const float2 ka = __bfloat1622float2(k2[0]);
      const float2 kb = __bfloat1622float2(k2[1]);
      const float2 va = __bfloat1622float2(v2[0]);
      const float2 vb = __bfloat1622float2(v2[1]);

      float s0 = __fmaf_rn(q0[0], ka.x, __fmaf_rn(q0[1], ka.y, __fmaf_rn(q0[2], kb.x, q0[3] * kb.y)));
      float s1 = __fmaf_rn(q1[0], ka.x, __fmaf_rn(q1[1], ka.y, __fmaf_rn(q1[2], kb.x, q1[3] * kb.y)));
      s0 = warp_reduce_sum(s0);
      s1 = warp_reduce_sum(s1);

      const float new_m0 = fmaxf(m0, s0);
      const float alpha0 = __expf(m0 - new_m0);
      const float p0 = __expf(s0 - new_m0);
      l0 = l0 * alpha0 + p0;
      m0 = new_m0;
      o0[0] = __fmaf_rn(o0[0], alpha0, p0 * va.x);
      o0[1] = __fmaf_rn(o0[1], alpha0, p0 * va.y);
      o0[2] = __fmaf_rn(o0[2], alpha0, p0 * vb.x);
      o0[3] = __fmaf_rn(o0[3], alpha0, p0 * vb.y);

      const float new_m1 = fmaxf(m1, s1);
      const float alpha1 = __expf(m1 - new_m1);
      const float p1 = __expf(s1 - new_m1);
      l1 = l1 * alpha1 + p1;
      m1 = new_m1;
      o1[0] = __fmaf_rn(o1[0], alpha1, p1 * va.x);
      o1[1] = __fmaf_rn(o1[1], alpha1, p1 * va.y);
      o1[2] = __fmaf_rn(o1[2], alpha1, p1 * vb.x);
      o1[3] = __fmaf_rn(o1[3], alpha1, p1 * vb.y);
    }
    __syncthreads();
  }

  if (lane == 0) {
    p.partial_m[qh0 * kFlashSplits + split_id] = m0;
    p.partial_l[qh0 * kFlashSplits + split_id] = l0;
    p.partial_m[qh1 * kFlashSplits + split_id] = m1;
    p.partial_l[qh1 * kFlashSplits + split_id] = l1;
  }
  float* po0 = p.partial_o + (static_cast<int64_t>(qh0) * kFlashSplits + split_id) * 128 + lane * 4;
  float* po1 = p.partial_o + (static_cast<int64_t>(qh1) * kFlashSplits + split_id) * 128 + lane * 4;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    po0[i] = o0[i];
    po1[i] = o1[i];
  }
}

__global__ void gqa_flash_decode_combine_kernel(const FlashDecodeParams __grid_constant__ p) {
  const int qh = blockIdx.x;
  const int d = threadIdx.x;

  float m_max = -FLT_MAX;
  for (int s = 0; s < kFlashSplits; ++s) {
    const float ls = p.partial_l[qh * kFlashSplits + s];
    if (ls > 0.0f) {
      m_max = fmaxf(m_max, p.partial_m[qh * kFlashSplits + s]);
    }
  }
  float l_sum = 0.0f;
  float o_sum = 0.0f;
  for (int s = 0; s < kFlashSplits; ++s) {
    const float ls = p.partial_l[qh * kFlashSplits + s];
    if (ls > 0.0f) {
      const float scale = __expf(p.partial_m[qh * kFlashSplits + s] - m_max);
      l_sum += ls * scale;
      o_sum += p.partial_o[(static_cast<int64_t>(qh) * kFlashSplits + s) * 128 + d] * scale;
    }
  }
  p.out[static_cast<int64_t>(qh) * 128 + d] = __float2bfloat16_rn(o_sum / l_sum);
}

// ---------------------------------------------------------------------------
// 8. Record Sampled Token & Advance GPU Step/KV/RNG Counters
// ---------------------------------------------------------------------------

struct RecordAdvanceParams {
  int64_t* out_tokens;
  int64_t* d_cur_token;
  int32_t* d_step;
  int32_t* d_kv_pos;
  int64_t* d_rng_offset;
  const int32_t* d_sampled_tok;
};

__global__ void record_token_and_advance_kernel(const RecordAdvanceParams __grid_constant__ p) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const int64_t tok = static_cast<int64_t>(p.d_sampled_tok[0]);
    const int32_t step = p.d_step[0];
    p.out_tokens[step] = tok;
    p.d_cur_token[0] = tok;
    p.d_step[0] = step + 1;
    p.d_kv_pos[0] = p.d_kv_pos[0] + 1;
    p.d_rng_offset[0] = p.d_rng_offset[0] + 1;
  }
}

// ---------------------------------------------------------------------------
// TVM-FFI Host Dispatch Wrappers
// ---------------------------------------------------------------------------

struct Ops {
  static void embed_rmsnorm(
      tvm::ffi::TensorView out_res,
      tvm::ffi::TensorView out_norm,
      tvm::ffi::TensorView embed_table,
      tvm::ffi::TensorView norm_w,
      tvm::ffi::TensorView d_cur_token,
      double eps) {
    using namespace host;
    const int64_t D = out_res.size(0);
    CHECK_HOST(D % 8 == 0) << "hidden_size must be multiple of 8";
    const auto params = EmbedRmsNormParams{
        .out_res = static_cast<__nv_bfloat16*>(out_res.data_ptr()),
        .out_norm = static_cast<__nv_bfloat16*>(out_norm.data_ptr()),
        .embed_table = static_cast<const __nv_bfloat16*>(embed_table.data_ptr()),
        .norm_w = static_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
        .d_cur_token = static_cast<const int64_t*>(d_cur_token.data_ptr()),
        .hidden_size = D,
        .eps = static_cast<float>(eps),
    };
    LaunchKernel(1, 256, out_res.device())(embed_rmsnorm_kernel, params);
  }

  static void post_norm_add_pre_norm(
      tvm::ffi::TensorView res,
      tvm::ffi::TensorView out_norm,
      tvm::ffi::TensorView in_x,
      tvm::ffi::TensorView post_w,
      tvm::ffi::TensorView pre_w,
      double eps) {
    using namespace host;
    const int64_t D = res.size(0);
    CHECK_HOST(D % 8 == 0) << "hidden_size must be multiple of 8";
    const auto params = PostNormAddPreNormParams{
        .res = static_cast<__nv_bfloat16*>(res.data_ptr()),
        .out_norm = static_cast<__nv_bfloat16*>(out_norm.data_ptr()),
        .in_x = static_cast<const __nv_bfloat16*>(in_x.data_ptr()),
        .post_w = static_cast<const __nv_bfloat16*>(post_w.data_ptr()),
        .pre_w = static_cast<const __nv_bfloat16*>(pre_w.data_ptr()),
        .hidden_size = D,
        .eps = static_cast<float>(eps),
    };
    LaunchKernel(1, 256, res.device())(post_norm_add_pre_norm_kernel, params);
  }

  static void qkv_gemv(
      tvm::ffi::TensorView q_out,
      tvm::ffi::TensorView k_out,
      tvm::ffi::TensorView v_out,
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView w_q,
      tvm::ffi::TensorView w_k,
      tvm::ffi::TensorView w_v,
      tvm::ffi::TensorView b_q,
      tvm::ffi::TensorView b_k,
      tvm::ffi::TensorView b_v,
      bool has_bias) {
    using namespace host;
    const int64_t K = x.size(0);
    const int64_t N_q = w_q.size(0);
    const int64_t N_k = w_k.size(0);
    const int64_t N_v = w_v.size(0);
    CHECK_HOST(K % 8 == 0) << "K must be multiple of 8";
    const auto params = QkvGemvParams{
        .q_out = static_cast<__nv_bfloat16*>(q_out.data_ptr()),
        .k_out = static_cast<__nv_bfloat16*>(k_out.data_ptr()),
        .v_out = static_cast<__nv_bfloat16*>(v_out.data_ptr()),
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .w_q = static_cast<const __nv_bfloat16*>(w_q.data_ptr()),
        .w_k = static_cast<const __nv_bfloat16*>(w_k.data_ptr()),
        .w_v = static_cast<const __nv_bfloat16*>(w_v.data_ptr()),
        .b_q = has_bias ? static_cast<const __nv_bfloat16*>(b_q.data_ptr()) : nullptr,
        .b_k = has_bias ? static_cast<const __nv_bfloat16*>(b_k.data_ptr()) : nullptr,
        .b_v = has_bias ? static_cast<const __nv_bfloat16*>(b_v.data_ptr()) : nullptr,
        .K = K,
        .N_q = N_q,
        .N_k = N_k,
        .N_v = N_v,
        .has_bias = has_bias,
    };
    const uint32_t blocks = static_cast<uint32_t>((N_q + N_k + N_v + kGemvWarps - 1) / kGemvWarps);
    const bool use_vec32 = (K % 16 == 0) && is_aligned_32(params.x) && is_aligned_32(params.w_q) &&
                           is_aligned_32(params.w_k) && is_aligned_32(params.w_v);
    if (use_vec32) {
      LaunchKernel(blocks, kGemvThreads, x.device())(bf16_qkv_gemv_kernel<true>, params);
    } else {
      LaunchKernel(blocks, kGemvThreads, x.device())(bf16_qkv_gemv_kernel<false>, params);
    }
  }

  static void gate_up_swiglu_gemv(tvm::ffi::TensorView out, tvm::ffi::TensorView x, tvm::ffi::TensorView w_gate_up) {
    using namespace host;
    const int64_t K = x.size(0);
    const int64_t N_half = out.size(0);
    CHECK_HOST(K % 8 == 0 && w_gate_up.size(0) == 2 * N_half) << "invalid gate_up shape";
    const auto params = GateUpSwigluGemvParams{
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .w_gate_up = static_cast<const __nv_bfloat16*>(w_gate_up.data_ptr()),
        .K = K,
        .N_half = N_half,
    };
    const uint32_t blocks = static_cast<uint32_t>((N_half + kGemvWarps - 1) / kGemvWarps);
    const bool use_vec32 = (K % 16 == 0) && is_aligned_32(params.x) && is_aligned_32(params.w_gate_up);
    if (use_vec32) {
      LaunchKernel(blocks, kGemvThreads, x.device())(bf16_gate_up_swiglu_gemv_kernel<true>, params);
    } else {
      LaunchKernel(blocks, kGemvThreads, x.device())(bf16_gate_up_swiglu_gemv_kernel<false>, params);
    }
  }

  static void bf16_gemv(tvm::ffi::TensorView out, tvm::ffi::TensorView x, tvm::ffi::TensorView w) {
    using namespace host;
    const int64_t K = x.size(0);
    const int64_t N = w.size(0);
    CHECK_HOST(K % 8 == 0) << "K must be multiple of 8";
    const auto params = GemvParams<__nv_bfloat16>{
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .w = static_cast<const __nv_bfloat16*>(w.data_ptr()),
        .K = K,
        .N = N,
        .scale = 1.0f,
    };
    const uint32_t blocks = static_cast<uint32_t>((N + kGemvWarps - 1) / kGemvWarps);
    const bool use_vec32 = (K % 16 == 0) && is_aligned_32(params.x) && is_aligned_32(params.w);
    if (use_vec32) {
      LaunchKernel(blocks, kGemvThreads, x.device())(bf16_gemv_kernel<__nv_bfloat16, true>, params);
    } else {
      LaunchKernel(blocks, kGemvThreads, x.device())(bf16_gemv_kernel<__nv_bfloat16, false>, params);
    }
  }

  static void
  lm_head_gemv_fp32(tvm::ffi::TensorView out_fp32, tvm::ffi::TensorView x, tvm::ffi::TensorView w, double inv_temp) {
    using namespace host;
    const int64_t K = x.size(0);
    const int64_t N = w.size(0);
    CHECK_HOST(K % 8 == 0) << "K must be multiple of 8";
    const auto params = GemvParams<float>{
        .out = static_cast<float*>(out_fp32.data_ptr()),
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .w = static_cast<const __nv_bfloat16*>(w.data_ptr()),
        .K = K,
        .N = N,
        .scale = static_cast<float>(inv_temp),
    };
    const uint32_t blocks = static_cast<uint32_t>((N + kGemvWarps - 1) / kGemvWarps);
    const bool use_vec32 = (K % 16 == 0) && is_aligned_32(params.x) && is_aligned_32(params.w);
    if (use_vec32) {
      LaunchKernel(blocks, kGemvThreads, x.device())(bf16_gemv_kernel<float, true>, params);
    } else {
      LaunchKernel(blocks, kGemvThreads, x.device())(bf16_gemv_kernel<float, false>, params);
    }
  }

  static void mrope_kv_append(
      tvm::ffi::TensorView q,
      tvm::ffi::TensorView k,
      tvm::ffi::TensorView v,
      tvm::ffi::TensorView k_cache,
      tvm::ffi::TensorView v_cache,
      tvm::ffi::TensorView cos_table,
      tvm::ffi::TensorView sin_table,
      tvm::ffi::TensorView d_step,
      tvm::ffi::TensorView d_kv_pos) {
    using namespace host;
    const int32_t h_q = static_cast<int32_t>(q.size(0));
    const int32_t h_kv = static_cast<int32_t>(k.size(0));
    const auto params = MropeKvAppendParams{
        .q = static_cast<__nv_bfloat16*>(q.data_ptr()),
        .k = static_cast<const __nv_bfloat16*>(k.data_ptr()),
        .v = static_cast<const __nv_bfloat16*>(v.data_ptr()),
        .k_cache = static_cast<__nv_bfloat16*>(k_cache.data_ptr()),
        .v_cache = static_cast<__nv_bfloat16*>(v_cache.data_ptr()),
        .cos_table = static_cast<const __nv_bfloat16*>(cos_table.data_ptr()),
        .sin_table = static_cast<const __nv_bfloat16*>(sin_table.data_ptr()),
        .d_step = static_cast<const int32_t*>(d_step.data_ptr()),
        .d_kv_pos = static_cast<const int32_t*>(d_kv_pos.data_ptr()),
        .num_q_heads = h_q,
        .num_kv_heads = h_kv,
    };
    LaunchKernel(static_cast<uint32_t>(h_q + 2 * h_kv), 32, q.device())(mrope_kv_append_kernel, params);
  }

  static void gqa_flash_decode(
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView q,
      tvm::ffi::TensorView k_cache,
      tvm::ffi::TensorView v_cache,
      tvm::ffi::TensorView partial_m,
      tvm::ffi::TensorView partial_l,
      tvm::ffi::TensorView partial_o,
      tvm::ffi::TensorView d_kv_pos,
      double sm_scale) {
    using namespace host;
    const int32_t h_q = static_cast<int32_t>(q.size(0));
    const int32_t h_kv = static_cast<int32_t>(k_cache.size(1));
    CHECK_HOST(h_q == 32 && h_kv == 2) << "gqa_flash_decode expects H_q=32, H_kv=2";
    const auto params = FlashDecodeParams{
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .q = static_cast<const __nv_bfloat16*>(q.data_ptr()),
        .k_cache = static_cast<const __nv_bfloat16*>(k_cache.data_ptr()),
        .v_cache = static_cast<const __nv_bfloat16*>(v_cache.data_ptr()),
        .partial_m = static_cast<float*>(partial_m.data_ptr()),
        .partial_l = static_cast<float*>(partial_l.data_ptr()),
        .partial_o = static_cast<float*>(partial_o.data_ptr()),
        .d_kv_pos = static_cast<const int32_t*>(d_kv_pos.data_ptr()),
        .sm_scale = static_cast<float>(sm_scale),
        .num_kv_heads = h_kv,
        .group_size = h_q / h_kv,
    };
    const dim3 grid_split(kFlashSplits, static_cast<uint32_t>(h_kv), 1);
    LaunchKernel(grid_split, 256, q.device())(gqa_flash_decode_split_kernel, params);
    LaunchKernel(static_cast<uint32_t>(h_q), 128, q.device())(gqa_flash_decode_combine_kernel, params);
  }

  static void record_token_and_advance(
      tvm::ffi::TensorView out_tokens,
      tvm::ffi::TensorView d_cur_token,
      tvm::ffi::TensorView d_step,
      tvm::ffi::TensorView d_kv_pos,
      tvm::ffi::TensorView d_rng_offset,
      tvm::ffi::TensorView d_sampled_tok) {
    using namespace host;
    const auto params = RecordAdvanceParams{
        .out_tokens = static_cast<int64_t*>(out_tokens.data_ptr()),
        .d_cur_token = static_cast<int64_t*>(d_cur_token.data_ptr()),
        .d_step = static_cast<int32_t*>(d_step.data_ptr()),
        .d_kv_pos = static_cast<int32_t*>(d_kv_pos.data_ptr()),
        .d_rng_offset = static_cast<int64_t*>(d_rng_offset.data_ptr()),
        .d_sampled_tok = static_cast<const int32_t*>(d_sampled_tok.data_ptr()),
    };
    LaunchKernel(1, 32, out_tokens.device())(record_token_and_advance_kernel, params);
  }
};

}  // namespace glm_image_ar_sm120

}  // namespace sglang
