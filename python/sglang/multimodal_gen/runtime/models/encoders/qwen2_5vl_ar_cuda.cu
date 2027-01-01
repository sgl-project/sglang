// SPDX-License-Identifier: Apache-2.0
// Custom CUDA kernels for single-token autoregressive decoding in Qwen2.5-VL.

#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffff, v, offset);
  }
  return v;
}

__device__ __forceinline__ void warp_reduce_argmax(float &val, int32_t &idx) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    float other_val = __shfl_down_sync(0xffffffff, val, offset);
    int32_t other_idx = __shfl_down_sync(0xffffffff, idx, offset);
    if (other_val > val || (other_val == val && other_idx < idx)) {
      val = other_val;
      idx = other_idx;
    }
  }
}

// 1-warp-per-row L1-cached vectorized uint4 BF16 M=1 GEMV (zero SMEM, zero
// block sync, FP32 accumulation). 4 warps/CTA = 4 output rows/CTA.
__global__ void bf16_gemv_1warp_kernel(const __nv_bfloat16 *__restrict__ x,
                                       const __nv_bfloat16 *__restrict__ W,
                                       const __nv_bfloat16 *__restrict__ bias,
                                       __nv_bfloat16 *__restrict__ y, int N,
                                       int K) {
  const int lane = threadIdx.x & 31;
  const int warp_id = threadIdx.x >> 5;
  const int row = blockIdx.x * 4 + warp_id;
  if (row >= N)
    return;

  const int K_vec = K >> 3;
  const uint4 *x_vec = reinterpret_cast<const uint4 *>(x);
  const uint4 *w_row = reinterpret_cast<const uint4 *>(W + (size_t)row * K);

  float acc = 0.0f;
#pragma unroll 4
  for (int k = lane; k < K_vec; k += 32) {
    uint4 wv = __ldg(w_row + k);
    uint4 xv = __ldg(x_vec + k);
    const __nv_bfloat162 *w2 = reinterpret_cast<const __nv_bfloat162 *>(&wv);
    const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 wf = __bfloat1622float2(w2[j]);
      float2 xf = __bfloat1622float2(x2[j]);
      acc = fmaf(wf.x, xf.x, acc);
      acc = fmaf(wf.y, xf.y, acc);
    }
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    if (bias != nullptr)
      acc += __bfloat162float(bias[row]);
    y[row] = __float2bfloat16(acc);
  }
}

// Same 1-warp-per-row BF16 M=1 GEMV writing FP32 logits directly (for lm_head).
__global__ void
bf16_gemv_f32out_1warp_kernel(const __nv_bfloat16 *__restrict__ x,
                              const __nv_bfloat16 *__restrict__ W,
                              const __nv_bfloat16 *__restrict__ bias,
                              float *__restrict__ y, int N, int K) {
  const int lane = threadIdx.x & 31;
  const int warp_id = threadIdx.x >> 5;
  const int row = blockIdx.x * 4 + warp_id;
  if (row >= N)
    return;

  const int K_vec = K >> 3;
  const uint4 *x_vec = reinterpret_cast<const uint4 *>(x);
  const uint4 *w_row = reinterpret_cast<const uint4 *>(W + (size_t)row * K);

  float acc = 0.0f;
#pragma unroll 4
  for (int k = lane; k < K_vec; k += 32) {
    uint4 wv = __ldg(w_row + k);
    uint4 xv = __ldg(x_vec + k);
    const __nv_bfloat162 *w2 = reinterpret_cast<const __nv_bfloat162 *>(&wv);
    const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 wf = __bfloat1622float2(w2[j]);
      float2 xf = __bfloat1622float2(x2[j]);
      acc = fmaf(wf.x, xf.x, acc);
      acc = fmaf(wf.y, xf.y, acc);
    }
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    if (bias != nullptr)
      acc += __bfloat162float(bias[row]);
    y[row] = acc;
  }
}

// Zero-copy 3-pointer QKV BF16 M=1 GEMV (reads separate q/k/v weights directly
// with zero weight duplication).
__global__ void bf16_qkv_gemv_1warp_kernel(
    const __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ Wq,
    const __nv_bfloat16 *__restrict__ bq, const __nv_bfloat16 *__restrict__ Wk,
    const __nv_bfloat16 *__restrict__ bk, const __nv_bfloat16 *__restrict__ Wv,
    const __nv_bfloat16 *__restrict__ bv, __nv_bfloat16 *__restrict__ y, int Nq,
    int Nk, int Nv, int K) {
  const int lane = threadIdx.x & 31;
  const int warp_id = threadIdx.x >> 5;
  const int row = blockIdx.x * 4 + warp_id;
  const int N_total = Nq + Nk + Nv;
  if (row >= N_total)
    return;

  const __nv_bfloat16 *W_ptr;
  const __nv_bfloat16 *b_ptr;
  int local_row;
  if (row < Nq) {
    W_ptr = Wq;
    b_ptr = bq;
    local_row = row;
  } else if (row < Nq + Nk) {
    W_ptr = Wk;
    b_ptr = bk;
    local_row = row - Nq;
  } else {
    W_ptr = Wv;
    b_ptr = bv;
    local_row = row - Nq - Nk;
  }

  const int K_vec = K >> 3;
  const uint4 *x_vec = reinterpret_cast<const uint4 *>(x);
  const uint4 *w_row =
      reinterpret_cast<const uint4 *>(W_ptr + (size_t)local_row * K);

  float acc = 0.0f;
#pragma unroll 4
  for (int k = lane; k < K_vec; k += 32) {
    uint4 wv = __ldg(w_row + k);
    uint4 xv = __ldg(x_vec + k);
    const __nv_bfloat162 *w2 = reinterpret_cast<const __nv_bfloat162 *>(&wv);
    const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 wf = __bfloat1622float2(w2[j]);
      float2 xf = __bfloat1622float2(x2[j]);
      acc = fmaf(wf.x, xf.x, acc);
      acc = fmaf(wf.y, xf.y, acc);
    }
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    if (b_ptr != nullptr)
      acc += __bfloat162float(b_ptr[local_row]);
    y[row] = __float2bfloat16(acc);
  }
}

// Zero-copy 2-pointer dual gate/up BF16 M=1 GEMV + SiLU(gate) * up.
__global__ void
bf16_dual_gate_up_swiglu_1warp_kernel(const __nv_bfloat16 *__restrict__ x,
                                      const __nv_bfloat16 *__restrict__ W_gate,
                                      const __nv_bfloat16 *__restrict__ W_up,
                                      __nv_bfloat16 *__restrict__ y,
                                      int inter_dim, int K) {
  const int lane = threadIdx.x & 31;
  const int warp_id = threadIdx.x >> 5;
  const int row = blockIdx.x * 4 + warp_id;
  if (row >= inter_dim)
    return;

  const int K_vec = K >> 3;
  const uint4 *x_vec = reinterpret_cast<const uint4 *>(x);
  const uint4 *wg_row =
      reinterpret_cast<const uint4 *>(W_gate + (size_t)row * K);
  const uint4 *wu_row = reinterpret_cast<const uint4 *>(W_up + (size_t)row * K);

  float acc_g = 0.0f;
  float acc_u = 0.0f;
#pragma unroll 4
  for (int k = lane; k < K_vec; k += 32) {
    uint4 wgv = __ldg(wg_row + k);
    uint4 wuv = __ldg(wu_row + k);
    uint4 xv = __ldg(x_vec + k);
    const __nv_bfloat162 *wg2 = reinterpret_cast<const __nv_bfloat162 *>(&wgv);
    const __nv_bfloat162 *wu2 = reinterpret_cast<const __nv_bfloat162 *>(&wuv);
    const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 xf = __bfloat1622float2(x2[j]);
      float2 gf = __bfloat1622float2(wg2[j]);
      float2 uf = __bfloat1622float2(wu2[j]);
      acc_g = fmaf(gf.x, xf.x, acc_g);
      acc_g = fmaf(gf.y, xf.y, acc_g);
      acc_u = fmaf(uf.x, xf.x, acc_u);
      acc_u = fmaf(uf.y, xf.y, acc_u);
    }
  }
  acc_g = warp_reduce_sum(acc_g);
  acc_u = warp_reduce_sum(acc_u);
  if (lane == 0) {
    float silu_g = acc_g / (1.0f + expf(-acc_g));
    y[row] = __float2bfloat16(silu_g * acc_u);
  }
}

// Fused token embedding lookup + initial RMSNorm (cast_x_before_out_mul=True).
// Single-pass register fast path when hidden_size == blockDim.x * 8 (e.g.
// 3584).
__global__ void
fused_embed_rmsnorm_kernel(const int64_t *__restrict__ token_id_ptr,
                           const __nv_bfloat16 *__restrict__ embed_weight,
                           const __nv_bfloat16 *__restrict__ w_norm,
                           __nv_bfloat16 *__restrict__ residual_out,
                           __nv_bfloat16 *__restrict__ x_out, int hidden_size,
                           float eps) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int num_warps = blockDim.x >> 5;
  const int64_t tok = token_id_ptr[0];
  const int hidden_vec = hidden_size >> 3;
  const uint4 *emb_row =
      reinterpret_cast<const uint4 *>(embed_weight + (size_t)tok * hidden_size);
  uint4 *res_vec = reinterpret_cast<uint4 *>(residual_out);
  uint4 *out_vec = reinterpret_cast<uint4 *>(x_out);
  const uint4 *w_vec = reinterpret_cast<const uint4 *>(w_norm);
  __shared__ float s_warp[32];

  if (hidden_vec == blockDim.x) {
    const uint4 ev = emb_row[tid];
    const uint4 wv = w_vec[tid];
    res_vec[tid] = ev;
    const __nv_bfloat162 *e2 = reinterpret_cast<const __nv_bfloat162 *>(&ev);
    const __nv_bfloat162 *w2 = reinterpret_cast<const __nv_bfloat162 *>(&wv);
    float ef[8], wf[8];
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 fe = __bfloat1622float2(e2[j]);
      float2 fw = __bfloat1622float2(w2[j]);
      ef[2 * j] = fe.x;
      ef[2 * j + 1] = fe.y;
      wf[2 * j] = fw.x;
      wf[2 * j + 1] = fw.y;
      sq = fmaf(fe.x, fe.x, sq);
      sq = fmaf(fe.y, fe.y, sq);
    }
    sq = warp_reduce_sum(sq);
    if (lane == 0)
      s_warp[warp_id] = sq;
    __syncthreads();
    if (warp_id == 0) {
      float v = (lane < num_warps) ? s_warp[lane] : 0.0f;
      v = warp_reduce_sum(v);
      if (lane == 0)
        s_warp[0] = rsqrtf(v / (float)hidden_size + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];

    uint4 ov;
    __nv_bfloat162 *o2 = reinterpret_cast<__nv_bfloat162 *>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float n0 =
          __bfloat162float(__float2bfloat16(ef[2 * j] * inv_rms)) * wf[2 * j];
      float n1 = __bfloat162float(__float2bfloat16(ef[2 * j + 1] * inv_rms)) *
                 wf[2 * j + 1];
      o2[j] = __floats2bfloat162_rn(n0, n1);
    }
    out_vec[tid] = ov;
    return;
  }

  float sq = 0.0f;
  for (int i = tid; i < hidden_vec; i += blockDim.x) {
    uint4 ev = emb_row[i];
    res_vec[i] = ev;
    const __nv_bfloat162 *e2 = reinterpret_cast<const __nv_bfloat162 *>(&ev);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __bfloat1622float2(e2[j]);
      sq = fmaf(f.x, f.x, sq);
      sq = fmaf(f.y, f.y, sq);
    }
  }
  sq = warp_reduce_sum(sq);
  if (lane == 0)
    s_warp[warp_id] = sq;
  __syncthreads();
  if (warp_id == 0) {
    float v = (lane < num_warps) ? s_warp[lane] : 0.0f;
    v = warp_reduce_sum(v);
    if (lane == 0)
      s_warp[0] = rsqrtf(v / (float)hidden_size + eps);
  }
  __syncthreads();
  const float inv_rms = s_warp[0];

  for (int i = tid; i < hidden_vec; i += blockDim.x) {
    uint4 ev = res_vec[i];
    uint4 wv = w_vec[i];
    const __nv_bfloat162 *e2 = reinterpret_cast<const __nv_bfloat162 *>(&ev);
    const __nv_bfloat162 *w2 = reinterpret_cast<const __nv_bfloat162 *>(&wv);
    uint4 ov;
    __nv_bfloat162 *o2 = reinterpret_cast<__nv_bfloat162 *>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 fe = __bfloat1622float2(e2[j]);
      float2 fw = __bfloat1622float2(w2[j]);
      float n0 = __bfloat162float(__float2bfloat16(fe.x * inv_rms)) * fw.x;
      float n1 = __bfloat162float(__float2bfloat16(fe.y * inv_rms)) * fw.y;
      o2[j] = __floats2bfloat162_rn(n0, n1);
    }
    out_vec[i] = ov;
  }
}

// Fused Residual Add + RMSNorm (cast_x_before_out_mul=True):
//   residual = bf16(residual + x_in)
//   x_out = bf16(bf16(residual * inv_rms) * w_norm)
__global__ void
fused_add_rmsnorm_kernel(const __nv_bfloat16 *__restrict__ x_in,
                         __nv_bfloat16 *__restrict__ residual,
                         const __nv_bfloat16 *__restrict__ w_norm,
                         __nv_bfloat16 *__restrict__ x_out, int hidden_size,
                         float eps) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int num_warps = blockDim.x >> 5;
  const int hidden_vec = hidden_size >> 3;
  __shared__ float s_warp[32];

  if (hidden_vec == blockDim.x) {
    const uint4 xv = reinterpret_cast<const uint4 *>(x_in)[tid];
    const uint4 rv = reinterpret_cast<const uint4 *>(residual)[tid];
    const uint4 wv = reinterpret_cast<const uint4 *>(w_norm)[tid];

    const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(&xv);
    const __nv_bfloat162 *r2 = reinterpret_cast<const __nv_bfloat162 *>(&rv);
    const __nv_bfloat162 *w2 = reinterpret_cast<const __nv_bfloat162 *>(&wv);

    float rnew[8], wf[8];
    float sq = 0.0f;
    uint4 r_out_v;
    __nv_bfloat162 *r_out2 = reinterpret_cast<__nv_bfloat162 *>(&r_out_v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 fx = __bfloat1622float2(x2[j]);
      float2 fr = __bfloat1622float2(r2[j]);
      float2 fw = __bfloat1622float2(w2[j]);
      float rn0 = __bfloat162float(__float2bfloat16(fr.x + fx.x));
      float rn1 = __bfloat162float(__float2bfloat16(fr.y + fx.y));
      rnew[2 * j] = rn0;
      rnew[2 * j + 1] = rn1;
      wf[2 * j] = fw.x;
      wf[2 * j + 1] = fw.y;
      r_out2[j] = __floats2bfloat162_rn(rn0, rn1);
      sq = fmaf(rn0, rn0, sq);
      sq = fmaf(rn1, rn1, sq);
    }
    reinterpret_cast<uint4 *>(residual)[tid] = r_out_v;

    sq = warp_reduce_sum(sq);
    if (lane == 0)
      s_warp[warp_id] = sq;
    __syncthreads();
    if (warp_id == 0) {
      float v = (lane < num_warps) ? s_warp[lane] : 0.0f;
      v = warp_reduce_sum(v);
      if (lane == 0)
        s_warp[0] = rsqrtf(v / (float)hidden_size + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];

    uint4 x_out_v;
    __nv_bfloat162 *x_out2 = reinterpret_cast<__nv_bfloat162 *>(&x_out_v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float o0 =
          __bfloat162float(__float2bfloat16(rnew[2 * j] * inv_rms)) * wf[2 * j];
      float o1 = __bfloat162float(__float2bfloat16(rnew[2 * j + 1] * inv_rms)) *
                 wf[2 * j + 1];
      x_out2[j] = __floats2bfloat162_rn(o0, o1);
    }
    reinterpret_cast<uint4 *>(x_out)[tid] = x_out_v;
    return;
  }

  const uint4 *xv_p = reinterpret_cast<const uint4 *>(x_in);
  uint4 *rv_p = reinterpret_cast<uint4 *>(residual);
  const uint4 *w_p = reinterpret_cast<const uint4 *>(w_norm);
  uint4 *xo_p = reinterpret_cast<uint4 *>(x_out);

  float sq = 0.0f;
  for (int i = tid; i < hidden_vec; i += blockDim.x) {
    uint4 xv = xv_p[i];
    uint4 rv = rv_p[i];
    const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(&xv);
    const __nv_bfloat162 *r2 = reinterpret_cast<const __nv_bfloat162 *>(&rv);
    uint4 r_out_v;
    __nv_bfloat162 *r_out2 = reinterpret_cast<__nv_bfloat162 *>(&r_out_v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 fx = __bfloat1622float2(x2[j]);
      float2 fr = __bfloat1622float2(r2[j]);
      float rn0 = __bfloat162float(__float2bfloat16(fr.x + fx.x));
      float rn1 = __bfloat162float(__float2bfloat16(fr.y + fx.y));
      r_out2[j] = __floats2bfloat162_rn(rn0, rn1);
      sq = fmaf(rn0, rn0, sq);
      sq = fmaf(rn1, rn1, sq);
    }
    rv_p[i] = r_out_v;
  }
  sq = warp_reduce_sum(sq);
  if (lane == 0)
    s_warp[warp_id] = sq;
  __syncthreads();
  if (warp_id == 0) {
    float v = (lane < num_warps) ? s_warp[lane] : 0.0f;
    v = warp_reduce_sum(v);
    if (lane == 0)
      s_warp[0] = rsqrtf(v / (float)hidden_size + eps);
  }
  __syncthreads();
  const float inv_rms = s_warp[0];

  for (int i = tid; i < hidden_vec; i += blockDim.x) {
    uint4 rv = rv_p[i];
    uint4 wv = w_p[i];
    const __nv_bfloat162 *r2 = reinterpret_cast<const __nv_bfloat162 *>(&rv);
    const __nv_bfloat162 *w2 = reinterpret_cast<const __nv_bfloat162 *>(&wv);
    uint4 x_out_v;
    __nv_bfloat162 *x_out2 = reinterpret_cast<__nv_bfloat162 *>(&x_out_v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 fr = __bfloat1622float2(r2[j]);
      float2 fw = __bfloat1622float2(w2[j]);
      float o0 = __bfloat162float(__float2bfloat16(fr.x * inv_rms)) * fw.x;
      float o1 = __bfloat162float(__float2bfloat16(fr.y * inv_rms)) * fw.y;
      x_out2[j] = __floats2bfloat162_rn(o0, o1);
    }
    xo_p[i] = x_out_v;
  }
}

// Fused full-rotary NeoX RoPE + KV cache write (1 CTA per Q or KV head,
// D/2 threads per CTA handling pair (j, j + D/2)).
__global__ void fused_neox_rope_kv_write_kernel(
    const __nv_bfloat16 *__restrict__ qkv,
    const float *__restrict__ cos_sin_cache,
    const int32_t *__restrict__ rope_pos_ptr,
    const int32_t *__restrict__ cache_pos_ptr,
    __nv_bfloat16 *__restrict__ q_out, __nv_bfloat16 *__restrict__ k_cache,
    __nv_bfloat16 *__restrict__ v_cache, int Hq, int Hkv, int D) {
  const int h = blockIdx.x;
  const int j = threadIdx.x;
  const int half_D = D >> 1;
  const int rpos = rope_pos_ptr[0];
  const int cpos = cache_pos_ptr[0];

  const float *cs_row = cos_sin_cache + (size_t)rpos * D;
  const float c = cs_row[j];
  const float s = cs_row[j + half_D];

  if (h < Hq) {
    const __nv_bfloat16 *q_in = qkv + h * D;
    __nv_bfloat16 *qo = q_out + h * D;
    float x1 = __bfloat162float(q_in[j]);
    float x2 = __bfloat162float(q_in[j + half_D]);
    qo[j] = __float2bfloat16(x1 * c - x2 * s);
    qo[j + half_D] = __float2bfloat16(x2 * c + x1 * s);
  } else {
    const int kh = h - Hq;
    const __nv_bfloat16 *k_in = qkv + (Hq + kh) * D;
    const __nv_bfloat16 *v_in = qkv + (Hq + Hkv + kh) * D;
    __nv_bfloat16 *kc = k_cache + ((size_t)cpos * Hkv + kh) * D;
    __nv_bfloat16 *vc = v_cache + ((size_t)cpos * Hkv + kh) * D;
    float x1 = __bfloat162float(k_in[j]);
    float x2 = __bfloat162float(k_in[j + half_D]);
    kc[j] = __float2bfloat16(x1 * c - x2 * s);
    kc[j + half_D] = __float2bfloat16(x2 * c + x1 * s);
    vc[j] = v_in[j];
    vc[j + half_D] = v_in[j + half_D];
  }
}

// Stage 1 of fused repetition penalty + exact tie-breaking argmax over logits.
__global__ void rep_penalty_argmax_stage1_kernel(
    const float *__restrict__ logits, const uint8_t *__restrict__ seen_mask,
    const float *__restrict__ penalty_ptr, float *__restrict__ block_vals,
    int32_t *__restrict__ block_idxs, int vocab_size) {
  const float penalty = penalty_ptr[0];
  const bool apply_pen = (penalty != 1.0f);
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int num_warps = blockDim.x >> 5;

  float best_v = -INFINITY;
  int32_t best_i = vocab_size;
  const int stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + tid; i < vocab_size; i += stride) {
    float v = logits[i];
    if (apply_pen && seen_mask[i] != 0) {
      v = (v < 0.0f) ? (v * penalty) : (v / penalty);
    }
    if (v > best_v || (v == best_v && i < best_i)) {
      best_v = v;
      best_i = i;
    }
  }

  warp_reduce_argmax(best_v, best_i);
  __shared__ float s_vals[32];
  __shared__ int32_t s_idxs[32];
  if (lane == 0) {
    s_vals[warp_id] = best_v;
    s_idxs[warp_id] = best_i;
  }
  __syncthreads();

  if (warp_id == 0) {
    float v = (lane < num_warps) ? s_vals[lane] : -INFINITY;
    int32_t idx = (lane < num_warps) ? s_idxs[lane] : vocab_size;
    warp_reduce_argmax(v, idx);
    if (lane == 0) {
      block_vals[blockIdx.x] = v;
      block_idxs[blockIdx.x] = idx;
    }
  }
}

// Stage 2: reduce block argmax candidates, update seen_mask, record token,
// check EOS, and advance GPU decode counters in one kernel.
__global__ void rep_penalty_argmax_stage2_advance_kernel(
    const float *__restrict__ block_vals,
    const int32_t *__restrict__ block_idxs, int num_blocks, int vocab_size,
    uint8_t *__restrict__ seen_mask, int64_t *__restrict__ cur_token_ptr,
    int64_t *__restrict__ output_ids, int32_t *__restrict__ step_idx_ptr,
    int32_t *__restrict__ cache_pos_ptr, int32_t *__restrict__ rope_pos_ptr,
    int32_t *__restrict__ seqlens_ptr, const int32_t *__restrict__ eos_tokens,
    const int32_t *__restrict__ num_eos_ptr,
    int32_t *__restrict__ eos_step_ptr) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int num_warps = blockDim.x >> 5;

  float best_v = (tid < num_blocks) ? block_vals[tid] : -INFINITY;
  int32_t best_i = (tid < num_blocks) ? block_idxs[tid] : vocab_size;

  warp_reduce_argmax(best_v, best_i);
  __shared__ float s_vals[32];
  __shared__ int32_t s_idxs[32];
  if (lane == 0) {
    s_vals[warp_id] = best_v;
    s_idxs[warp_id] = best_i;
  }
  __syncthreads();

  if (warp_id == 0) {
    float v = (lane < num_warps) ? s_vals[lane] : -INFINITY;
    int32_t idx = (lane < num_warps) ? s_idxs[lane] : vocab_size;
    warp_reduce_argmax(v, idx);
    if (lane == 0) {
      int32_t next_tok = (idx < vocab_size) ? idx : 0;
      seen_mask[next_tok] = 1;
      int32_t step = step_idx_ptr[0];
      output_ids[step] = (int64_t)next_tok;
      cur_token_ptr[0] = (int64_t)next_tok;
      step_idx_ptr[0] = step + 1;
      cache_pos_ptr[0] = cache_pos_ptr[0] + 1;
      rope_pos_ptr[0] = rope_pos_ptr[0] + 1;
      seqlens_ptr[0] = seqlens_ptr[0] + 1;
      if (eos_step_ptr[0] < 0) {
        const int32_t n_eos = num_eos_ptr[0];
        for (int e = 0; e < n_eos; ++e) {
          if (eos_tokens[e] == next_tok) {
            eos_step_ptr[0] = step;
            break;
          }
        }
      }
    }
  }
}

int pick_norm_threads(int hidden_size) {
  int hidden_vec = hidden_size >> 3;
  int threads = ((hidden_vec + 31) / 32) * 32;
  if (threads < 32)
    threads = 32;
  if (threads > 512)
    threads = 512;
  return threads;
}

} // namespace

void bf16_gemv_out(torch::Tensor x, torch::Tensor W,
                   c10::optional<torch::Tensor> bias, torch::Tensor y) {
  TORCH_CHECK(x.is_cuda() && W.is_cuda() && y.is_cuda(), "CUDA required");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 &&
                  W.scalar_type() == torch::kBFloat16 &&
                  y.scalar_type() == torch::kBFloat16,
              "BF16 required");
  TORCH_CHECK(x.is_contiguous() && W.is_contiguous() && y.is_contiguous(),
              "Contiguous tensors required");
  int N = static_cast<int>(W.size(0));
  int K = static_cast<int>(W.size(1));
  TORCH_CHECK((K & 7) == 0, "K must be divisible by 8");
  const __nv_bfloat16 *b_ptr = nullptr;
  if (bias.has_value()) {
    TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() &&
                    bias->scalar_type() == torch::kBFloat16,
                "Bias must be contiguous CUDA BF16");
    b_ptr = reinterpret_cast<const __nv_bfloat16 *>(bias->data_ptr());
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  bf16_gemv_1warp_kernel<<<(N + 3) / 4, 128, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(W.data_ptr()), b_ptr,
      reinterpret_cast<__nv_bfloat16 *>(y.data_ptr()), N, K);
}

void bf16_gemv_f32out(torch::Tensor x, torch::Tensor W,
                      c10::optional<torch::Tensor> bias, torch::Tensor y) {
  TORCH_CHECK(x.is_cuda() && W.is_cuda() && y.is_cuda(), "CUDA required");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 &&
                  W.scalar_type() == torch::kBFloat16 &&
                  y.scalar_type() == torch::kFloat32,
              "BF16 x/W and FP32 y required");
  TORCH_CHECK(x.is_contiguous() && W.is_contiguous() && y.is_contiguous(),
              "Contiguous tensors required");
  int N = static_cast<int>(W.size(0));
  int K = static_cast<int>(W.size(1));
  TORCH_CHECK((K & 7) == 0, "K must be divisible by 8");
  const __nv_bfloat16 *b_ptr = nullptr;
  if (bias.has_value()) {
    TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() &&
                    bias->scalar_type() == torch::kBFloat16,
                "Bias must be contiguous CUDA BF16");
    b_ptr = reinterpret_cast<const __nv_bfloat16 *>(bias->data_ptr());
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  bf16_gemv_f32out_1warp_kernel<<<(N + 3) / 4, 128, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(W.data_ptr()), b_ptr,
      y.data_ptr<float>(), N, K);
}

void bf16_qkv_gemv_out(torch::Tensor x, torch::Tensor Wq,
                       c10::optional<torch::Tensor> bq, torch::Tensor Wk,
                       c10::optional<torch::Tensor> bk, torch::Tensor Wv,
                       c10::optional<torch::Tensor> bv, torch::Tensor y) {
  TORCH_CHECK(x.is_cuda() && Wq.is_cuda() && Wk.is_cuda() && Wv.is_cuda() &&
                  y.is_cuda(),
              "CUDA required");
  TORCH_CHECK(x.is_contiguous() && Wq.is_contiguous() && Wk.is_contiguous() &&
                  Wv.is_contiguous() && y.is_contiguous(),
              "Contiguous tensors required");
  int Nq = static_cast<int>(Wq.size(0));
  int Nk = static_cast<int>(Wk.size(0));
  int Nv = static_cast<int>(Wv.size(0));
  int K = static_cast<int>(Wq.size(1));
  TORCH_CHECK((K & 7) == 0, "K must be divisible by 8");
  int N_tot = Nq + Nk + Nv;
  auto stream = at::cuda::getCurrentCUDAStream();
  bf16_qkv_gemv_1warp_kernel<<<(N_tot + 3) / 4, 128, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(Wq.data_ptr()),
      bq.has_value() ? reinterpret_cast<const __nv_bfloat16 *>(bq->data_ptr())
                     : nullptr,
      reinterpret_cast<const __nv_bfloat16 *>(Wk.data_ptr()),
      bk.has_value() ? reinterpret_cast<const __nv_bfloat16 *>(bk->data_ptr())
                     : nullptr,
      reinterpret_cast<const __nv_bfloat16 *>(Wv.data_ptr()),
      bv.has_value() ? reinterpret_cast<const __nv_bfloat16 *>(bv->data_ptr())
                     : nullptr,
      reinterpret_cast<__nv_bfloat16 *>(y.data_ptr()), Nq, Nk, Nv, K);
}

void bf16_dual_gate_up_swiglu_out(torch::Tensor x, torch::Tensor W_gate,
                                  torch::Tensor W_up, torch::Tensor y) {
  TORCH_CHECK(x.is_cuda() && W_gate.is_cuda() && W_up.is_cuda() && y.is_cuda(),
              "CUDA required");
  TORCH_CHECK(x.is_contiguous() && W_gate.is_contiguous() &&
                  W_up.is_contiguous() && y.is_contiguous(),
              "Contiguous tensors required");
  int inter_dim = static_cast<int>(W_gate.size(0));
  int K = static_cast<int>(W_gate.size(1));
  TORCH_CHECK((K & 7) == 0, "K must be divisible by 8");
  auto stream = at::cuda::getCurrentCUDAStream();
  bf16_dual_gate_up_swiglu_1warp_kernel<<<(inter_dim + 3) / 4, 128, 0,
                                          stream>>>(
      reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(W_gate.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(W_up.data_ptr()),
      reinterpret_cast<__nv_bfloat16 *>(y.data_ptr()), inter_dim, K);
}

void fused_embed_rmsnorm(torch::Tensor token_id, torch::Tensor embed_weight,
                         torch::Tensor w_norm, torch::Tensor residual_out,
                         torch::Tensor x_out, float eps) {
  int hidden_size = static_cast<int>(x_out.numel());
  TORCH_CHECK((hidden_size & 7) == 0, "hidden_size must be divisible by 8");
  int threads = pick_norm_threads(hidden_size);
  auto stream = at::cuda::getCurrentCUDAStream();
  fused_embed_rmsnorm_kernel<<<1, threads, 0, stream>>>(
      token_id.data_ptr<int64_t>(),
      reinterpret_cast<const __nv_bfloat16 *>(embed_weight.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(w_norm.data_ptr()),
      reinterpret_cast<__nv_bfloat16 *>(residual_out.data_ptr()),
      reinterpret_cast<__nv_bfloat16 *>(x_out.data_ptr()), hidden_size, eps);
}

void fused_add_rmsnorm(torch::Tensor x_in, torch::Tensor residual,
                       torch::Tensor w_norm, torch::Tensor x_out, float eps) {
  int hidden_size = static_cast<int>(x_in.numel());
  TORCH_CHECK((hidden_size & 7) == 0, "hidden_size must be divisible by 8");
  int threads = pick_norm_threads(hidden_size);
  auto stream = at::cuda::getCurrentCUDAStream();
  fused_add_rmsnorm_kernel<<<1, threads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16 *>(x_in.data_ptr()),
      reinterpret_cast<__nv_bfloat16 *>(residual.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(w_norm.data_ptr()),
      reinterpret_cast<__nv_bfloat16 *>(x_out.data_ptr()), hidden_size, eps);
}

void fused_neox_rope_kv_write(torch::Tensor qkv, torch::Tensor cos_sin_cache,
                              torch::Tensor rope_pos, torch::Tensor cache_pos,
                              torch::Tensor q_out, torch::Tensor k_cache,
                              torch::Tensor v_cache, int Hq, int Hkv, int D) {
  TORCH_CHECK(D <= 1024 && (D & 1) == 0, "Invalid head_dim");
  TORCH_CHECK(cos_sin_cache.scalar_type() == torch::kFloat32 &&
                  cos_sin_cache.is_contiguous(),
              "cos_sin_cache must be contiguous FP32");
  auto stream = at::cuda::getCurrentCUDAStream();
  int half_D = D >> 1;
  fused_neox_rope_kv_write_kernel<<<Hq + Hkv, half_D, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16 *>(qkv.data_ptr()),
      cos_sin_cache.data_ptr<float>(), rope_pos.data_ptr<int32_t>(),
      cache_pos.data_ptr<int32_t>(),
      reinterpret_cast<__nv_bfloat16 *>(q_out.data_ptr()),
      reinterpret_cast<__nv_bfloat16 *>(k_cache.data_ptr()),
      reinterpret_cast<__nv_bfloat16 *>(v_cache.data_ptr()), Hq, Hkv, D);
}

void fused_rep_penalty_argmax_advance(
    torch::Tensor logits_f32, torch::Tensor seen_mask, torch::Tensor penalty,
    torch::Tensor block_vals, torch::Tensor block_idxs, torch::Tensor cur_token,
    torch::Tensor output_ids, torch::Tensor step_idx, torch::Tensor cache_pos,
    torch::Tensor rope_pos, torch::Tensor seqlens, torch::Tensor eos_tokens,
    torch::Tensor num_eos, torch::Tensor eos_step) {
  int vocab_size = static_cast<int>(logits_f32.numel());
  int num_blocks = static_cast<int>(block_vals.numel());
  TORCH_CHECK(num_blocks > 0 && num_blocks <= 256,
              "num_blocks must be in [1, 256]");
  auto stream = at::cuda::getCurrentCUDAStream();
  rep_penalty_argmax_stage1_kernel<<<num_blocks, 256, 0, stream>>>(
      logits_f32.data_ptr<float>(), seen_mask.data_ptr<uint8_t>(),
      penalty.data_ptr<float>(), block_vals.data_ptr<float>(),
      block_idxs.data_ptr<int32_t>(), vocab_size);
  rep_penalty_argmax_stage2_advance_kernel<<<1, 256, 0, stream>>>(
      block_vals.data_ptr<float>(), block_idxs.data_ptr<int32_t>(), num_blocks,
      vocab_size, seen_mask.data_ptr<uint8_t>(), cur_token.data_ptr<int64_t>(),
      output_ids.data_ptr<int64_t>(), step_idx.data_ptr<int32_t>(),
      cache_pos.data_ptr<int32_t>(), rope_pos.data_ptr<int32_t>(),
      seqlens.data_ptr<int32_t>(), eos_tokens.data_ptr<int32_t>(),
      num_eos.data_ptr<int32_t>(), eos_step.data_ptr<int32_t>());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("bf16_gemv_out", &bf16_gemv_out, "BF16 M=1 GEMV (out)");
  m.def("bf16_gemv_f32out", &bf16_gemv_f32out, "BF16 M=1 GEMV (FP32 out)");
  m.def("bf16_qkv_gemv_out", &bf16_qkv_gemv_out, "Zero-copy BF16 QKV M=1 GEMV");
  m.def("bf16_dual_gate_up_swiglu_out", &bf16_dual_gate_up_swiglu_out,
        "Zero-copy BF16 dual gate/up M=1 GEMV + SwiGLU");
  m.def("fused_embed_rmsnorm", &fused_embed_rmsnorm,
        "Fused embedding lookup + initial RMSNorm");
  m.def("fused_add_rmsnorm", &fused_add_rmsnorm,
        "Fused residual add + RMSNorm");
  m.def("fused_neox_rope_kv_write", &fused_neox_rope_kv_write,
        "Fused NeoX RoPE + KV cache write");
  m.def("fused_rep_penalty_argmax_advance", &fused_rep_penalty_argmax_advance,
        "Fused repetition penalty + exact argmax + decode counter advance");
}
