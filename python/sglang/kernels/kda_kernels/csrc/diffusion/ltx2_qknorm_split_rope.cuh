// KDA provenance: SGLang PR #29708.
// CUDA fast path for LTX2 Q/K RMSNorm + split RoPE.
//
// Developed with MIT HAN Lab Kernel Design Agents:
// https://github.com/mit-han-lab/kernel-design-agents
//
// The original FP32 path rounds only at the final attention input. The
// Hopper variant preserves the eager BF16 RMSNorm and cosine-product rounding.

#pragma once

#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>   // For RuntimeCheck

#include <sgl_kernel/utils.cuh>  // For LaunchKernel and CUDA dtype aliases

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {

namespace ltx2_qknorm_split_rope {

constexpr int kThreads = 128;

inline const char* data_ptr(const tvm::ffi::TensorView& t) {
  return static_cast<const char*>(t.data_ptr()) + t.byte_offset();
}

inline char* mutable_data_ptr(const tvm::ffi::TensorView& t) {
  return static_cast<char*>(t.data_ptr()) + t.byte_offset();
}

SGL_DEVICE float compute_rstd(
    const bf16_t* __restrict__ xrow,
    int64_t hidden_size,
    float eps,
    int tid,
    int lane,
    int warp_id,
    float* warp_sum,
    float* s_rstd) {
  float local = 0.f;
  const int64_t n_vec = hidden_size >> 2;
  for (int64_t i = tid; i < n_vec; i += kThreads) {
    const int64_t base = i << 2;
    const float v0 = __bfloat162float(xrow[base + 0]);
    const float v1 = __bfloat162float(xrow[base + 1]);
    const float v2 = __bfloat162float(xrow[base + 2]);
    const float v3 = __bfloat162float(xrow[base + 3]);
    local = fmaf(v0, v0, local);
    local = fmaf(v1, v1, local);
    local = fmaf(v2, v2, local);
    local = fmaf(v3, v3, local);
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    local += __shfl_down_sync(0xffffffffu, local, offset);
  }
  if (lane == 0) {
    warp_sum[warp_id] = local;
  }
  __syncthreads();

  if (tid == 0) {
    const float total = (warp_sum[0] + warp_sum[2]) + (warp_sum[1] + warp_sum[3]);
    *s_rstd = rsqrtf(total / static_cast<float>(hidden_size) + eps);
  }
  __syncthreads();
  return *s_rstd;
}

template <bool kRoundIntermediates>
SGL_DEVICE float norm_value(float x, float weight, float rstd) {
  const float value = weight * (rstd * x);
  if constexpr (kRoundIntermediates) {
    return __bfloat162float(__float2bfloat16_rn(value));
  }
  return value;
}

template <bool kRoundIntermediates>
SGL_DEVICE void rope_pair(float x0, float x1, float cos, float sin, float& y0, float& y1) {
  float p0 = x0 * cos;
  float p1 = x1 * cos;
  if constexpr (kRoundIntermediates) {
    // Hopper eager stores the BF16 cosine product before its addcmul update.
    p0 = __bfloat162float(__float2bfloat16_rn(p0));
    p1 = __bfloat162float(__float2bfloat16_rn(p1));
  }
  y0 = fmaf(-sin, x1, p0);
  y1 = fmaf(sin, x0, p1);
}

// Single-pass register-cached kernel for aligned 16-byte inputs with hidden_size <= 4096
// (num_vecs <= 2 * kThreads). Reads each xrow element ONCE via 16-byte uint4 loads,
// holds the bf16 vectors in registers across the 4-warp FP32 reduction, and supports
// strided (B, S, D) views directly from packed QKV/KV projections without copies.
template <bool kRoundIntermediates, int kMaxIters>
__global__ __launch_bounds__(kThreads) void ltx2_qknorm_split_rope_reg_kernel(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ cos,
    const bf16_t* __restrict__ sin,
    const bf16_t* __restrict__ weight,
    bf16_t* __restrict__ out,
    float eps,
    int64_t seq_len,
    int64_t num_heads,
    int64_t head_dim,
    int64_t stride_x_b,
    int64_t stride_x_t,
    int64_t stride_cos_b,
    int64_t stride_cos_h,
    int64_t stride_cos_t,
    int64_t stride_sin_b,
    int64_t stride_sin_h,
    int64_t stride_sin_t) {
  constexpr int kWidth = 8;
  const int64_t token = static_cast<int64_t>(blockIdx.x);
  const int64_t batch = static_cast<int64_t>(blockIdx.y);
  const int64_t hidden_size = num_heads * head_dim;
  const int64_t half_dim = head_dim >> 1;
  const int64_t num_vecs = (num_heads * half_dim) / kWidth;
  const auto* __restrict__ xrow = x + batch * stride_x_b + token * stride_x_t;
  auto* __restrict__ outrow = out + (batch * seq_len + token) * hidden_size;
  const int tid = threadIdx.x + (threadIdx.y << 5);
  const int lane = threadIdx.x;
  const int warp_id = threadIdx.y;

  const bool pow2_half = (half_dim & (half_dim - 1)) == 0;
  const int half_shift = pow2_half ? (__ffsll(half_dim) - 1) : 0;
  const int64_t half_mask = half_dim - 1;

  uint4 reg_x0[kMaxIters];
  uint4 reg_x1[kMaxIters];
  int64_t reg_head[kMaxIters];
  int64_t reg_off[kMaxIters];

  float local = 0.f;
#pragma unroll
  for (int it = 0; it < kMaxIters; ++it) {
    const int64_t vec = static_cast<int64_t>(tid) + static_cast<int64_t>(it) * kThreads;
    if (vec < num_vecs) {
      const int64_t pair = vec * kWidth;
      const int64_t head = pow2_half ? (pair >> half_shift) : (pair / half_dim);
      const int64_t offset = pow2_half ? (pair & half_mask) : (pair - head * half_dim);
      reg_head[it] = head;
      reg_off[it] = offset;
      const int64_t idx0 = head * head_dim + offset;
      const int64_t idx1 = idx0 + half_dim;
      const uint4 xv0 = *reinterpret_cast<const uint4*>(xrow + idx0);
      const uint4 xv1 = *reinterpret_cast<const uint4*>(xrow + idx1);
      reg_x0[it] = xv0;
      reg_x1[it] = xv1;
      const bf16_t* x0 = reinterpret_cast<const bf16_t*>(&xv0);
      const bf16_t* x1 = reinterpret_cast<const bf16_t*>(&xv1);
#pragma unroll
      for (int j = 0; j < kWidth; ++j) {
        const float f0 = __bfloat162float(x0[j]);
        const float f1 = __bfloat162float(x1[j]);
        local = fmaf(f0, f0, local);
        local = fmaf(f1, f1, local);
      }
    }
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    local += __shfl_xor_sync(0xffffffffu, local, offset);
  }
  __shared__ float warp_sum[4];
  if (lane == 0) {
    warp_sum[warp_id] = local;
  }
  __syncthreads();
  const float total = (warp_sum[0] + warp_sum[2]) + (warp_sum[1] + warp_sum[3]);
  const float rstd = rsqrtf(total / static_cast<float>(hidden_size) + eps);

#pragma unroll
  for (int it = 0; it < kMaxIters; ++it) {
    const int64_t vec = static_cast<int64_t>(tid) + static_cast<int64_t>(it) * kThreads;
    if (vec < num_vecs) {
      const int64_t head = reg_head[it];
      const int64_t offset = reg_off[it];
      const int64_t idx0 = head * head_dim + offset;
      const int64_t idx1 = idx0 + half_dim;
      const int64_t cos_offset = batch * stride_cos_b + head * stride_cos_h + token * stride_cos_t + offset;
      const int64_t sin_offset = batch * stride_sin_b + head * stride_sin_h + token * stride_sin_t + offset;
      const uint4 wv0 = *reinterpret_cast<const uint4*>(weight + idx0);
      const uint4 wv1 = *reinterpret_cast<const uint4*>(weight + idx1);
      const uint4 cv = *reinterpret_cast<const uint4*>(cos + cos_offset);
      const uint4 sv = *reinterpret_cast<const uint4*>(sin + sin_offset);
      const bf16_t* x0 = reinterpret_cast<const bf16_t*>(&reg_x0[it]);
      const bf16_t* x1 = reinterpret_cast<const bf16_t*>(&reg_x1[it]);
      const bf16_t* w0 = reinterpret_cast<const bf16_t*>(&wv0);
      const bf16_t* w1 = reinterpret_cast<const bf16_t*>(&wv1);
      const bf16_t* cs = reinterpret_cast<const bf16_t*>(&cv);
      const bf16_t* sn = reinterpret_cast<const bf16_t*>(&sv);
      uint4 ov0;
      uint4 ov1;
      bf16_t* o0 = reinterpret_cast<bf16_t*>(&ov0);
      bf16_t* o1 = reinterpret_cast<bf16_t*>(&ov1);
#pragma unroll
      for (int j = 0; j < kWidth; ++j) {
        const float n0 = norm_value<kRoundIntermediates>(__bfloat162float(x0[j]), __bfloat162float(w0[j]), rstd);
        const float n1 = norm_value<kRoundIntermediates>(__bfloat162float(x1[j]), __bfloat162float(w1[j]), rstd);
        float y0;
        float y1;
        rope_pair<kRoundIntermediates>(n0, n1, __bfloat162float(cs[j]), __bfloat162float(sn[j]), y0, y1);
        o0[j] = __float2bfloat16_rn(y0);
        o1[j] = __float2bfloat16_rn(y1);
      }
      *reinterpret_cast<uint4*>(outrow + idx0) = ov0;
      *reinterpret_cast<uint4*>(outrow + idx1) = ov1;
    }
  }
}

// Fused single-launch Q+K register-cached kernel for self-attention where Q and K share
// identical (cos, sin) RoPE tables. Loads cos/sin ONCE for both Q and K (halving RoPE
// HBM traffic) and reads adjacent packed QKV rows in the same CTA for L2 locality.
template <bool kRoundIntermediates, int kMaxIters>
__global__ __launch_bounds__(kThreads) void ltx2_qknorm_split_rope_paired_reg_kernel(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ cos,
    const bf16_t* __restrict__ sin,
    const bf16_t* __restrict__ q_weight,
    const bf16_t* __restrict__ k_weight,
    bf16_t* __restrict__ q_out,
    bf16_t* __restrict__ k_out,
    float eps,
    int64_t seq_len,
    int64_t num_heads,
    int64_t head_dim,
    int64_t stride_q_b,
    int64_t stride_q_t,
    int64_t stride_k_b,
    int64_t stride_k_t,
    int64_t stride_cos_b,
    int64_t stride_cos_h,
    int64_t stride_cos_t,
    int64_t stride_sin_b,
    int64_t stride_sin_h,
    int64_t stride_sin_t) {
  constexpr int kWidth = 8;
  const int64_t token = static_cast<int64_t>(blockIdx.x);
  const int64_t batch = static_cast<int64_t>(blockIdx.y);
  const int64_t hidden_size = num_heads * head_dim;
  const int64_t half_dim = head_dim >> 1;
  const int64_t num_vecs = (num_heads * half_dim) / kWidth;
  const auto* __restrict__ qrow = q + batch * stride_q_b + token * stride_q_t;
  const auto* __restrict__ krow = k + batch * stride_k_b + token * stride_k_t;
  const int64_t out_off = (batch * seq_len + token) * hidden_size;
  auto* __restrict__ q_outrow = q_out + out_off;
  auto* __restrict__ k_outrow = k_out + out_off;
  const int tid = threadIdx.x + (threadIdx.y << 5);
  const int lane = threadIdx.x;
  const int warp_id = threadIdx.y;

  const bool pow2_half = (half_dim & (half_dim - 1)) == 0;
  const int half_shift = pow2_half ? (__ffsll(half_dim) - 1) : 0;
  const int64_t half_mask = half_dim - 1;

  uint4 reg_q0[kMaxIters], reg_q1[kMaxIters];
  uint4 reg_k0[kMaxIters], reg_k1[kMaxIters];
  int64_t reg_head[kMaxIters], reg_off[kMaxIters];

  float local_q = 0.f;
  float local_k = 0.f;
#pragma unroll
  for (int it = 0; it < kMaxIters; ++it) {
    const int64_t vec = static_cast<int64_t>(tid) + static_cast<int64_t>(it) * kThreads;
    if (vec < num_vecs) {
      const int64_t pair = vec * kWidth;
      const int64_t head = pow2_half ? (pair >> half_shift) : (pair / half_dim);
      const int64_t offset = pow2_half ? (pair & half_mask) : (pair - head * half_dim);
      reg_head[it] = head;
      reg_off[it] = offset;
      const int64_t idx0 = head * head_dim + offset;
      const int64_t idx1 = idx0 + half_dim;
      const uint4 qv0 = *reinterpret_cast<const uint4*>(qrow + idx0);
      const uint4 qv1 = *reinterpret_cast<const uint4*>(qrow + idx1);
      const uint4 kv0 = *reinterpret_cast<const uint4*>(krow + idx0);
      const uint4 kv1 = *reinterpret_cast<const uint4*>(krow + idx1);
      reg_q0[it] = qv0;
      reg_q1[it] = qv1;
      reg_k0[it] = kv0;
      reg_k1[it] = kv1;
      const bf16_t* q0 = reinterpret_cast<const bf16_t*>(&qv0);
      const bf16_t* q1 = reinterpret_cast<const bf16_t*>(&qv1);
      const bf16_t* k0 = reinterpret_cast<const bf16_t*>(&kv0);
      const bf16_t* k1 = reinterpret_cast<const bf16_t*>(&kv1);
#pragma unroll
      for (int j = 0; j < kWidth; ++j) {
        const float fq0 = __bfloat162float(q0[j]);
        const float fq1 = __bfloat162float(q1[j]);
        const float fk0 = __bfloat162float(k0[j]);
        const float fk1 = __bfloat162float(k1[j]);
        local_q = fmaf(fq0, fq0, local_q);
        local_q = fmaf(fq1, fq1, local_q);
        local_k = fmaf(fk0, fk0, local_k);
        local_k = fmaf(fk1, fk1, local_k);
      }
    }
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    local_q += __shfl_xor_sync(0xffffffffu, local_q, offset);
    local_k += __shfl_xor_sync(0xffffffffu, local_k, offset);
  }
  __shared__ float warp_sum_q[4];
  __shared__ float warp_sum_k[4];
  if (lane == 0) {
    warp_sum_q[warp_id] = local_q;
    warp_sum_k[warp_id] = local_k;
  }
  __syncthreads();
  const float inv_h = 1.0f / static_cast<float>(hidden_size);
  const float rstd_q = rsqrtf(((warp_sum_q[0] + warp_sum_q[2]) + (warp_sum_q[1] + warp_sum_q[3])) * inv_h + eps);
  const float rstd_k = rsqrtf(((warp_sum_k[0] + warp_sum_k[2]) + (warp_sum_k[1] + warp_sum_k[3])) * inv_h + eps);

#pragma unroll
  for (int it = 0; it < kMaxIters; ++it) {
    const int64_t vec = static_cast<int64_t>(tid) + static_cast<int64_t>(it) * kThreads;
    if (vec < num_vecs) {
      const int64_t head = reg_head[it];
      const int64_t offset = reg_off[it];
      const int64_t idx0 = head * head_dim + offset;
      const int64_t idx1 = idx0 + half_dim;
      const int64_t cos_offset = batch * stride_cos_b + head * stride_cos_h + token * stride_cos_t + offset;
      const int64_t sin_offset = batch * stride_sin_b + head * stride_sin_h + token * stride_sin_t + offset;
      const uint4 cv = *reinterpret_cast<const uint4*>(cos + cos_offset);
      const uint4 sv = *reinterpret_cast<const uint4*>(sin + sin_offset);
      const uint4 qwv0 = *reinterpret_cast<const uint4*>(q_weight + idx0);
      const uint4 qwv1 = *reinterpret_cast<const uint4*>(q_weight + idx1);
      const uint4 kwv0 = *reinterpret_cast<const uint4*>(k_weight + idx0);
      const uint4 kwv1 = *reinterpret_cast<const uint4*>(k_weight + idx1);
      const bf16_t* cs = reinterpret_cast<const bf16_t*>(&cv);
      const bf16_t* sn = reinterpret_cast<const bf16_t*>(&sv);
      const bf16_t* q0 = reinterpret_cast<const bf16_t*>(&reg_q0[it]);
      const bf16_t* q1 = reinterpret_cast<const bf16_t*>(&reg_q1[it]);
      const bf16_t* qw0 = reinterpret_cast<const bf16_t*>(&qwv0);
      const bf16_t* qw1 = reinterpret_cast<const bf16_t*>(&qwv1);
      const bf16_t* k0 = reinterpret_cast<const bf16_t*>(&reg_k0[it]);
      const bf16_t* k1 = reinterpret_cast<const bf16_t*>(&reg_k1[it]);
      const bf16_t* kw0 = reinterpret_cast<const bf16_t*>(&kwv0);
      const bf16_t* kw1 = reinterpret_cast<const bf16_t*>(&kwv1);
      uint4 oq0, oq1, ok0, ok1;
      bf16_t* pq0 = reinterpret_cast<bf16_t*>(&oq0);
      bf16_t* pq1 = reinterpret_cast<bf16_t*>(&oq1);
      bf16_t* pk0 = reinterpret_cast<bf16_t*>(&ok0);
      bf16_t* pk1 = reinterpret_cast<bf16_t*>(&ok1);
#pragma unroll
      for (int j = 0; j < kWidth; ++j) {
        const float cf = __bfloat162float(cs[j]);
        const float sf = __bfloat162float(sn[j]);
        float yq0, yq1, yk0, yk1;
        rope_pair<kRoundIntermediates>(
            norm_value<kRoundIntermediates>(__bfloat162float(q0[j]), __bfloat162float(qw0[j]), rstd_q),
            norm_value<kRoundIntermediates>(__bfloat162float(q1[j]), __bfloat162float(qw1[j]), rstd_q),
            cf,
            sf,
            yq0,
            yq1);
        rope_pair<kRoundIntermediates>(
            norm_value<kRoundIntermediates>(__bfloat162float(k0[j]), __bfloat162float(kw0[j]), rstd_k),
            norm_value<kRoundIntermediates>(__bfloat162float(k1[j]), __bfloat162float(kw1[j]), rstd_k),
            cf,
            sf,
            yk0,
            yk1);
        pq0[j] = __float2bfloat16_rn(yq0);
        pq1[j] = __float2bfloat16_rn(yq1);
        pk0[j] = __float2bfloat16_rn(yk0);
        pk1[j] = __float2bfloat16_rn(yk1);
      }
      *reinterpret_cast<uint4*>(q_outrow + idx0) = oq0;
      *reinterpret_cast<uint4*>(q_outrow + idx1) = oq1;
      *reinterpret_cast<uint4*>(k_outrow + idx0) = ok0;
      *reinterpret_cast<uint4*>(k_outrow + idx1) = ok1;
    }
  }
}

template <bool kRoundIntermediates, bool kVec>
__global__ void ltx2_qknorm_split_rope_kernel(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ cos,
    const bf16_t* __restrict__ sin,
    const bf16_t* __restrict__ weight,
    bf16_t* __restrict__ out,
    float eps,
    int64_t seq_len,
    int64_t num_heads,
    int64_t head_dim,
    int64_t stride_x_b,
    int64_t stride_x_t,
    int64_t stride_cos_b,
    int64_t stride_cos_h,
    int64_t stride_cos_t,
    int64_t stride_sin_b,
    int64_t stride_sin_h,
    int64_t stride_sin_t) {
  const int64_t token = static_cast<int64_t>(blockIdx.x);
  const int64_t batch = static_cast<int64_t>(blockIdx.y);
  const int64_t hidden_size = num_heads * head_dim;
  const int64_t half_dim = head_dim >> 1;
  const auto* __restrict__ xrow = x + batch * stride_x_b + token * stride_x_t;
  auto* __restrict__ outrow = out + (batch * seq_len + token) * hidden_size;
  const int tid = threadIdx.x + threadIdx.y * 32;
  const int lane = threadIdx.x;
  const int warp_id = threadIdx.y;

  __shared__ float warp_sum[4];
  __shared__ float s_rstd;
  const float rstd = compute_rstd(xrow, hidden_size, eps, tid, lane, warp_id, warp_sum, &s_rstd);

  const int64_t num_pairs = num_heads * half_dim;
  if constexpr (kVec) {
    constexpr int kWidth = 8;
    const int64_t num_vecs = num_pairs / kWidth;
    for (int64_t vec = tid; vec < num_vecs; vec += kThreads) {
      const int64_t pair = vec * kWidth;
      const int64_t head = pair / half_dim;
      const int64_t offset = pair - head * half_dim;
      const int64_t idx0 = head * head_dim + offset;
      const int64_t idx1 = idx0 + half_dim;
      const int64_t cos_offset = batch * stride_cos_b + head * stride_cos_h + token * stride_cos_t + offset;
      const int64_t sin_offset = batch * stride_sin_b + head * stride_sin_h + token * stride_sin_t + offset;
      const uint4 xv0 = *reinterpret_cast<const uint4*>(xrow + idx0);
      const uint4 xv1 = *reinterpret_cast<const uint4*>(xrow + idx1);
      const uint4 wv0 = *reinterpret_cast<const uint4*>(weight + idx0);
      const uint4 wv1 = *reinterpret_cast<const uint4*>(weight + idx1);
      const uint4 cv = *reinterpret_cast<const uint4*>(cos + cos_offset);
      const uint4 sv = *reinterpret_cast<const uint4*>(sin + sin_offset);
      const bf16_t* x0 = reinterpret_cast<const bf16_t*>(&xv0);
      const bf16_t* x1 = reinterpret_cast<const bf16_t*>(&xv1);
      const bf16_t* w0 = reinterpret_cast<const bf16_t*>(&wv0);
      const bf16_t* w1 = reinterpret_cast<const bf16_t*>(&wv1);
      const bf16_t* cs = reinterpret_cast<const bf16_t*>(&cv);
      const bf16_t* sn = reinterpret_cast<const bf16_t*>(&sv);
      uint4 ov0;
      uint4 ov1;
      bf16_t* o0 = reinterpret_cast<bf16_t*>(&ov0);
      bf16_t* o1 = reinterpret_cast<bf16_t*>(&ov1);
#pragma unroll
      for (int j = 0; j < kWidth; ++j) {
        const float n0 = norm_value<kRoundIntermediates>(__bfloat162float(x0[j]), __bfloat162float(w0[j]), rstd);
        const float n1 = norm_value<kRoundIntermediates>(__bfloat162float(x1[j]), __bfloat162float(w1[j]), rstd);
        float y0;
        float y1;
        rope_pair<kRoundIntermediates>(n0, n1, __bfloat162float(cs[j]), __bfloat162float(sn[j]), y0, y1);
        o0[j] = __float2bfloat16_rn(y0);
        o1[j] = __float2bfloat16_rn(y1);
      }
      *reinterpret_cast<uint4*>(outrow + idx0) = ov0;
      *reinterpret_cast<uint4*>(outrow + idx1) = ov1;
    }
    return;
  }
  for (int64_t pair = tid; pair < num_pairs; pair += kThreads) {
    const int64_t head = pair / half_dim;
    const int64_t offset = pair - head * half_dim;
    const int64_t idx0 = head * head_dim + offset;
    const int64_t idx1 = idx0 + half_dim;
    const float n0 =
        norm_value<kRoundIntermediates>(__bfloat162float(xrow[idx0]), __bfloat162float(weight[idx0]), rstd);
    const float n1 =
        norm_value<kRoundIntermediates>(__bfloat162float(xrow[idx1]), __bfloat162float(weight[idx1]), rstd);
    const int64_t cos_offset = batch * stride_cos_b + head * stride_cos_h + token * stride_cos_t + offset;
    const int64_t sin_offset = batch * stride_sin_b + head * stride_sin_h + token * stride_sin_t + offset;

    float y0;
    float y1;
    rope_pair<kRoundIntermediates>(
        n0, n1, __bfloat162float(cos[cos_offset]), __bfloat162float(sin[sin_offset]), y0, y1);
    outrow[idx0] = __float2bfloat16_rn(y0);
    outrow[idx1] = __float2bfloat16_rn(y1);
  }
}

template <bool kRoundIntermediates>
inline void launch_one(
    const tvm::ffi::TensorView& x,
    const tvm::ffi::TensorView& cos,
    const tvm::ffi::TensorView& sin,
    const tvm::ffi::TensorView& weight,
    const tvm::ffi::TensorView& out,
    float eps,
    int64_t batch_size,
    int64_t seq_len,
    int64_t num_heads,
    int64_t head_dim,
    int64_t stride_x_b,
    int64_t stride_x_t,
    int64_t stride_cos_b,
    int64_t stride_cos_h,
    int64_t stride_cos_t,
    int64_t stride_sin_b,
    int64_t stride_sin_h,
    int64_t stride_sin_t,
    DLDevice device) {
  if (batch_size == 0 || seq_len == 0) {
    return;
  }
  host::RuntimeCheck(
      seq_len <= static_cast<int64_t>(UINT32_MAX) && batch_size <= 65535, "LTX2 QKNorm split-RoPE grid is too large");
  const int64_t half_dim = head_dim / 2;
  const int64_t num_vecs = (num_heads * half_dim) / 8;
  const bool vec =
      half_dim % 8 == 0 && (batch_size == 1 || stride_x_b % 8 == 0) && (seq_len == 1 || stride_x_t % 8 == 0) &&
      stride_cos_b % 8 == 0 && stride_cos_h % 8 == 0 && stride_cos_t % 8 == 0 && stride_sin_b % 8 == 0 &&
      stride_sin_h % 8 == 0 && stride_sin_t % 8 == 0 && reinterpret_cast<uintptr_t>(data_ptr(x)) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(data_ptr(cos)) % 16 == 0 && reinterpret_cast<uintptr_t>(data_ptr(sin)) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(data_ptr(weight)) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(mutable_data_ptr(out)) % 16 == 0;
  const dim3 grid(static_cast<uint32_t>(seq_len), static_cast<uint32_t>(batch_size));
  if (vec && num_vecs <= 2 * kThreads) {
    if (num_vecs <= kThreads) {
      host::LaunchKernel(grid, dim3(32, 4), device)(
          ltx2_qknorm_split_rope_reg_kernel<kRoundIntermediates, 1>,
          reinterpret_cast<const bf16_t*>(data_ptr(x)),
          reinterpret_cast<const bf16_t*>(data_ptr(cos)),
          reinterpret_cast<const bf16_t*>(data_ptr(sin)),
          reinterpret_cast<const bf16_t*>(data_ptr(weight)),
          reinterpret_cast<bf16_t*>(mutable_data_ptr(out)),
          eps,
          seq_len,
          num_heads,
          head_dim,
          stride_x_b,
          stride_x_t,
          stride_cos_b,
          stride_cos_h,
          stride_cos_t,
          stride_sin_b,
          stride_sin_h,
          stride_sin_t);
    } else {
      host::LaunchKernel(grid, dim3(32, 4), device)(
          ltx2_qknorm_split_rope_reg_kernel<kRoundIntermediates, 2>,
          reinterpret_cast<const bf16_t*>(data_ptr(x)),
          reinterpret_cast<const bf16_t*>(data_ptr(cos)),
          reinterpret_cast<const bf16_t*>(data_ptr(sin)),
          reinterpret_cast<const bf16_t*>(data_ptr(weight)),
          reinterpret_cast<bf16_t*>(mutable_data_ptr(out)),
          eps,
          seq_len,
          num_heads,
          head_dim,
          stride_x_b,
          stride_x_t,
          stride_cos_b,
          stride_cos_h,
          stride_cos_t,
          stride_sin_b,
          stride_sin_h,
          stride_sin_t);
    }
    return;
  }
  host::LaunchKernel(grid, dim3(32, 4), device)(
      vec ? ltx2_qknorm_split_rope_kernel<kRoundIntermediates, true>
          : ltx2_qknorm_split_rope_kernel<kRoundIntermediates, false>,
      reinterpret_cast<const bf16_t*>(data_ptr(x)),
      reinterpret_cast<const bf16_t*>(data_ptr(cos)),
      reinterpret_cast<const bf16_t*>(data_ptr(sin)),
      reinterpret_cast<const bf16_t*>(data_ptr(weight)),
      reinterpret_cast<bf16_t*>(mutable_data_ptr(out)),
      eps,
      seq_len,
      num_heads,
      head_dim,
      stride_x_b,
      stride_x_t,
      stride_cos_b,
      stride_cos_h,
      stride_cos_t,
      stride_sin_b,
      stride_sin_h,
      stride_sin_t);
}

struct LTX2QKNormSplitRopeKernel {
  template <bool kRoundIntermediates>
  static void
  run(tvm::ffi::TensorView q_out,
      tvm::ffi::TensorView k_out,
      tvm::ffi::TensorView q,
      tvm::ffi::TensorView q_cos,
      tvm::ffi::TensorView q_sin,
      tvm::ffi::TensorView q_weight,
      tvm::ffi::TensorView k,
      tvm::ffi::TensorView k_cos,
      tvm::ffi::TensorView k_sin,
      tvm::ffi::TensorView k_weight,
      double eps,
      int64_t num_heads,
      int64_t head_dim) {
    using namespace host;

    RuntimeCheck(num_heads > 0, "num_heads must be positive");
    RuntimeCheck(head_dim > 0, "head_dim must be positive");
    RuntimeCheck(head_dim % 2 == 0, "head_dim must be even");
    const int64_t hidden_size = num_heads * head_dim;
    RuntimeCheck(hidden_size % 4 == 0, "hidden size must be divisible by 4");

    auto batch = SymbolicSize{"batch"};
    auto q_seq_len = SymbolicSize{"q_seq_len"};
    auto k_seq_len = SymbolicSize{"k_seq_len"};
    auto heads = SymbolicSize{"num_heads"};
    auto half_dim = SymbolicSize{"half_dim"};
    auto device = SymbolicDevice{};
    heads.set_value(num_heads);
    half_dim.set_value(head_dim / 2);
    device.set_options<kDLGPU>();

    TensorMatcher({batch, q_seq_len, hidden_size})
        .with_strides({-1, -1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(q);
    TensorMatcher({batch, q_seq_len, hidden_size}).with_dtype<bf16_t>().with_device(device).verify(q_out);
    TensorMatcher({batch, k_seq_len, hidden_size})
        .with_strides({-1, -1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(k);
    TensorMatcher({batch, k_seq_len, hidden_size}).with_dtype<bf16_t>().with_device(device).verify(k_out);
    TensorMatcher({hidden_size}).with_dtype<bf16_t>().with_device(device).verify(q_weight);
    TensorMatcher({hidden_size}).with_dtype<bf16_t>().with_device(device).verify(k_weight);
    TensorMatcher({batch, heads, q_seq_len, half_dim})
        .with_strides({-1, -1, -1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(q_cos);
    TensorMatcher({batch, heads, q_seq_len, half_dim})
        .with_strides({-1, -1, -1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(q_sin);
    TensorMatcher({batch, heads, k_seq_len, half_dim})
        .with_strides({-1, -1, -1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(k_cos);
    TensorMatcher({batch, heads, k_seq_len, half_dim})
        .with_strides({-1, -1, -1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(k_sin);

    const int64_t batch_size = batch.unwrap();
    const int64_t q_seq = q_seq_len.unwrap();
    const int64_t k_seq = k_seq_len.unwrap();
    const DLDevice dl_device = device.unwrap();

    const int64_t hdim_half = head_dim / 2;
    const int64_t num_vecs = (num_heads * hdim_half) / 8;
    const bool shared_rope = batch_size > 0 && q_seq > 0 && q_seq == k_seq && batch_size <= 65535 &&
                             data_ptr(q_cos) == data_ptr(k_cos) && data_ptr(q_sin) == data_ptr(k_sin) &&
                             q_cos.stride(0) == k_cos.stride(0) && q_cos.stride(1) == k_cos.stride(1) &&
                             q_cos.stride(2) == k_cos.stride(2) && q_sin.stride(0) == k_sin.stride(0) &&
                             q_sin.stride(1) == k_sin.stride(1) && q_sin.stride(2) == k_sin.stride(2);
    const bool paired_vec =
        shared_rope && num_vecs <= 2 * kThreads && hdim_half % 8 == 0 &&
        (batch_size == 1 || (q.stride(0) % 8 == 0 && k.stride(0) % 8 == 0)) &&
        (q_seq == 1 || (q.stride(1) % 8 == 0 && k.stride(1) % 8 == 0)) && q_cos.stride(0) % 8 == 0 &&
        q_cos.stride(1) % 8 == 0 && q_cos.stride(2) % 8 == 0 && q_sin.stride(0) % 8 == 0 && q_sin.stride(1) % 8 == 0 &&
        q_sin.stride(2) % 8 == 0 && reinterpret_cast<uintptr_t>(data_ptr(q)) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(data_ptr(k)) % 16 == 0 && reinterpret_cast<uintptr_t>(data_ptr(q_cos)) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(data_ptr(q_sin)) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(data_ptr(q_weight)) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(data_ptr(k_weight)) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(mutable_data_ptr(q_out)) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(mutable_data_ptr(k_out)) % 16 == 0;
    if (paired_vec) {
      const dim3 grid(static_cast<uint32_t>(q_seq), static_cast<uint32_t>(batch_size));
      auto launch_paired = [&](auto max_iters_c) {
        constexpr int kMax = decltype(max_iters_c)::value;
        LaunchKernel(grid, dim3(32, 4), dl_device)(
            ltx2_qknorm_split_rope_paired_reg_kernel<kRoundIntermediates, kMax>,
            reinterpret_cast<const bf16_t*>(data_ptr(q)),
            reinterpret_cast<const bf16_t*>(data_ptr(k)),
            reinterpret_cast<const bf16_t*>(data_ptr(q_cos)),
            reinterpret_cast<const bf16_t*>(data_ptr(q_sin)),
            reinterpret_cast<const bf16_t*>(data_ptr(q_weight)),
            reinterpret_cast<const bf16_t*>(data_ptr(k_weight)),
            reinterpret_cast<bf16_t*>(mutable_data_ptr(q_out)),
            reinterpret_cast<bf16_t*>(mutable_data_ptr(k_out)),
            static_cast<float>(eps),
            q_seq,
            num_heads,
            head_dim,
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            q_cos.stride(0),
            q_cos.stride(1),
            q_cos.stride(2),
            q_sin.stride(0),
            q_sin.stride(1),
            q_sin.stride(2));
      };
      if (num_vecs <= kThreads) {
        launch_paired(std::integral_constant<int, 1>{});
      } else {
        launch_paired(std::integral_constant<int, 2>{});
      }
      return;
    }

    launch_one<kRoundIntermediates>(
        q,
        q_cos,
        q_sin,
        q_weight,
        q_out,
        static_cast<float>(eps),
        batch_size,
        q_seq_len.unwrap(),
        num_heads,
        head_dim,
        q.stride(0),
        q.stride(1),
        q_cos.stride(0),
        q_cos.stride(1),
        q_cos.stride(2),
        q_sin.stride(0),
        q_sin.stride(1),
        q_sin.stride(2),
        dl_device);
    launch_one<kRoundIntermediates>(
        k,
        k_cos,
        k_sin,
        k_weight,
        k_out,
        static_cast<float>(eps),
        batch_size,
        k_seq_len.unwrap(),
        num_heads,
        head_dim,
        k.stride(0),
        k.stride(1),
        k_cos.stride(0),
        k_cos.stride(1),
        k_cos.stride(2),
        k_sin.stride(0),
        k_sin.stride(1),
        k_sin.stride(2),
        dl_device);
  }
};

}  // namespace ltx2_qknorm_split_rope

}  // namespace sglang
