// SPDX-License-Identifier: Apache-2.0
// Custom CUDA kernels for single-token autoregressive decoding in GLM-Image AR.

#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffff, v, offset);
  }
  return v;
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

// Fused gate_up BF16 M=1 GEMV + SiLU * up (W has shape [2 * inter_dim, K]).
__global__ void bf16_gemv_swiglu_1warp_kernel(
    const __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ W,
    __nv_bfloat16 *__restrict__ y, int inter_dim, int K) {
  const int lane = threadIdx.x & 31;
  const int warp_id = threadIdx.x >> 5;
  const int row = blockIdx.x * 4 + warp_id;
  if (row >= inter_dim)
    return;

  const int K_vec = K >> 3;
  const uint4 *x_vec = reinterpret_cast<const uint4 *>(x);
  const uint4 *wg_row = reinterpret_cast<const uint4 *>(W + (size_t)row * K);
  const uint4 *wu_row =
      reinterpret_cast<const uint4 *>(W + (size_t)(row + inter_dim) * K);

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

// Fused token embedding lookup + initial RMSNorm (writes residual and x_out).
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
  __shared__ float s_warp[32];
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

// Fused Post-RMSNorm + Residual Add + Pre-RMSNorm.
// Single-pass register fast path when hidden_size == blockDim.x * 8 (e.g.
// 4096), general loop path for any hidden_size % 8 == 0.
__global__ void
fused_post_norm_add_pre_norm_kernel(const __nv_bfloat16 *__restrict__ x_in,
                                    __nv_bfloat16 *__restrict__ residual,
                                    const __nv_bfloat16 *__restrict__ w_post,
                                    const __nv_bfloat16 *__restrict__ w_pre,
                                    __nv_bfloat16 *__restrict__ x_out,
                                    int hidden_size, float eps) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int num_warps = blockDim.x >> 5;
  const int hidden_vec = hidden_size >> 3;
  __shared__ float s_warp[32];

  if (hidden_vec == blockDim.x) {
    const uint4 xv = reinterpret_cast<const uint4 *>(x_in)[tid];
    const uint4 rv = reinterpret_cast<const uint4 *>(residual)[tid];
    const uint4 wpv = reinterpret_cast<const uint4 *>(w_post)[tid];
    const uint4 wprv = reinterpret_cast<const uint4 *>(w_pre)[tid];

    const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(&xv);
    const __nv_bfloat162 *r2 = reinterpret_cast<const __nv_bfloat162 *>(&rv);
    const __nv_bfloat162 *wp2 = reinterpret_cast<const __nv_bfloat162 *>(&wpv);
    const __nv_bfloat162 *wpr2 =
        reinterpret_cast<const __nv_bfloat162 *>(&wprv);

    float xf[8], rf[8], wpf[8], wprf[8];
    float sq_post = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 fx = __bfloat1622float2(x2[j]);
      float2 fr = __bfloat1622float2(r2[j]);
      float2 fwp = __bfloat1622float2(wp2[j]);
      float2 fwpr = __bfloat1622float2(wpr2[j]);
      xf[2 * j] = fx.x;
      xf[2 * j + 1] = fx.y;
      rf[2 * j] = fr.x;
      rf[2 * j + 1] = fr.y;
      wpf[2 * j] = fwp.x;
      wpf[2 * j + 1] = fwp.y;
      wprf[2 * j] = fwpr.x;
      wprf[2 * j + 1] = fwpr.y;
      sq_post = fmaf(fx.x, fx.x, sq_post);
      sq_post = fmaf(fx.y, fx.y, sq_post);
    }
    sq_post = warp_reduce_sum(sq_post);
    if (lane == 0)
      s_warp[warp_id] = sq_post;
    __syncthreads();
    if (warp_id == 0) {
      float v = (lane < num_warps) ? s_warp[lane] : 0.0f;
      v = warp_reduce_sum(v);
      if (lane == 0)
        s_warp[0] = rsqrtf(v / (float)hidden_size + eps);
    }
    __syncthreads();
    const float inv_rms_post = s_warp[0];

    float rnew[8];
    float sq_pre = 0.0f;
    uint4 r_out_v;
    __nv_bfloat162 *r_out2 = reinterpret_cast<__nv_bfloat162 *>(&r_out_v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float n0 = __bfloat162float(__float2bfloat16(xf[2 * j] * inv_rms_post)) *
                 wpf[2 * j];
      float n1 =
          __bfloat162float(__float2bfloat16(xf[2 * j + 1] * inv_rms_post)) *
          wpf[2 * j + 1];
      float rn0 = __bfloat162float(__float2bfloat16(rf[2 * j] + n0));
      float rn1 = __bfloat162float(__float2bfloat16(rf[2 * j + 1] + n1));
      rnew[2 * j] = rn0;
      rnew[2 * j + 1] = rn1;
      r_out2[j] = __floats2bfloat162_rn(rn0, rn1);
      sq_pre = fmaf(rn0, rn0, sq_pre);
      sq_pre = fmaf(rn1, rn1, sq_pre);
    }
    reinterpret_cast<uint4 *>(residual)[tid] = r_out_v;

    sq_pre = warp_reduce_sum(sq_pre);
    if (lane == 0)
      s_warp[warp_id] = sq_pre;
    __syncthreads();
    if (warp_id == 0) {
      float v = (lane < num_warps) ? s_warp[lane] : 0.0f;
      v = warp_reduce_sum(v);
      if (lane == 0)
        s_warp[0] = rsqrtf(v / (float)hidden_size + eps);
    }
    __syncthreads();
    const float inv_rms_pre = s_warp[0];

    uint4 x_out_v;
    __nv_bfloat162 *x_out2 = reinterpret_cast<__nv_bfloat162 *>(&x_out_v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float o0 = __bfloat162float(__float2bfloat16(rnew[2 * j] * inv_rms_pre)) *
                 wprf[2 * j];
      float o1 =
          __bfloat162float(__float2bfloat16(rnew[2 * j + 1] * inv_rms_pre)) *
          wprf[2 * j + 1];
      x_out2[j] = __floats2bfloat162_rn(o0, o1);
    }
    reinterpret_cast<uint4 *>(x_out)[tid] = x_out_v;
    return;
  }

  const uint4 *xv_p = reinterpret_cast<const uint4 *>(x_in);
  uint4 *rv_p = reinterpret_cast<uint4 *>(residual);
  const uint4 *wp_p = reinterpret_cast<const uint4 *>(w_post);
  const uint4 *wpr_p = reinterpret_cast<const uint4 *>(w_pre);
  uint4 *xo_p = reinterpret_cast<uint4 *>(x_out);

  float sq_post = 0.0f;
  for (int i = tid; i < hidden_vec; i += blockDim.x) {
    uint4 xv = xv_p[i];
    const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 fx = __bfloat1622float2(x2[j]);
      sq_post = fmaf(fx.x, fx.x, sq_post);
      sq_post = fmaf(fx.y, fx.y, sq_post);
    }
  }
  sq_post = warp_reduce_sum(sq_post);
  if (lane == 0)
    s_warp[warp_id] = sq_post;
  __syncthreads();
  if (warp_id == 0) {
    float v = (lane < num_warps) ? s_warp[lane] : 0.0f;
    v = warp_reduce_sum(v);
    if (lane == 0)
      s_warp[0] = rsqrtf(v / (float)hidden_size + eps);
  }
  __syncthreads();
  const float inv_rms_post = s_warp[0];

  float sq_pre = 0.0f;
  for (int i = tid; i < hidden_vec; i += blockDim.x) {
    uint4 xv = xv_p[i];
    uint4 rv = rv_p[i];
    uint4 wpv = wp_p[i];
    const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(&xv);
    const __nv_bfloat162 *r2 = reinterpret_cast<const __nv_bfloat162 *>(&rv);
    const __nv_bfloat162 *wp2 = reinterpret_cast<const __nv_bfloat162 *>(&wpv);
    uint4 r_out_v;
    __nv_bfloat162 *r_out2 = reinterpret_cast<__nv_bfloat162 *>(&r_out_v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 fx = __bfloat1622float2(x2[j]);
      float2 fr = __bfloat1622float2(r2[j]);
      float2 fwp = __bfloat1622float2(wp2[j]);
      float n0 =
          __bfloat162float(__float2bfloat16(fx.x * inv_rms_post)) * fwp.x;
      float n1 =
          __bfloat162float(__float2bfloat16(fx.y * inv_rms_post)) * fwp.y;
      float rn0 = __bfloat162float(__float2bfloat16(fr.x + n0));
      float rn1 = __bfloat162float(__float2bfloat16(fr.y + n1));
      r_out2[j] = __floats2bfloat162_rn(rn0, rn1);
      sq_pre = fmaf(rn0, rn0, sq_pre);
      sq_pre = fmaf(rn1, rn1, sq_pre);
    }
    rv_p[i] = r_out_v;
  }
  sq_pre = warp_reduce_sum(sq_pre);
  if (lane == 0)
    s_warp[warp_id] = sq_pre;
  __syncthreads();
  if (warp_id == 0) {
    float v = (lane < num_warps) ? s_warp[lane] : 0.0f;
    v = warp_reduce_sum(v);
    if (lane == 0)
      s_warp[0] = rsqrtf(v / (float)hidden_size + eps);
  }
  __syncthreads();
  const float inv_rms_pre = s_warp[0];

  for (int i = tid; i < hidden_vec; i += blockDim.x) {
    uint4 rv = rv_p[i];
    uint4 wprv = wpr_p[i];
    const __nv_bfloat162 *r2 = reinterpret_cast<const __nv_bfloat162 *>(&rv);
    const __nv_bfloat162 *wpr2 =
        reinterpret_cast<const __nv_bfloat162 *>(&wprv);
    uint4 x_out_v;
    __nv_bfloat162 *x_out2 = reinterpret_cast<__nv_bfloat162 *>(&x_out_v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 fr = __bfloat1622float2(r2[j]);
      float2 fwpr = __bfloat1622float2(wpr2[j]);
      float o0 =
          __bfloat162float(__float2bfloat16(fr.x * inv_rms_pre)) * fwpr.x;
      float o1 =
          __bfloat162float(__float2bfloat16(fr.y * inv_rms_pre)) * fwpr.y;
      x_out2[j] = __floats2bfloat162_rn(o0, o1);
    }
    xo_p[i] = x_out_v;
  }
}

// Fused partial-rotary MRoPE + KV cache write (1 CTA per Q or KV head).
__global__ void fused_mrope_kv_write_kernel(
    const __nv_bfloat16 *__restrict__ qkv,
    const __nv_bfloat16 *__restrict__ cos_table,
    const __nv_bfloat16 *__restrict__ sin_table,
    const int32_t *__restrict__ step_idx_ptr,
    const int32_t *__restrict__ cache_pos_ptr,
    __nv_bfloat16 *__restrict__ q_out, __nv_bfloat16 *__restrict__ k_cache,
    __nv_bfloat16 *__restrict__ v_cache, int Hq, int Hkv, int D, int rot_dim) {
  const int h = blockIdx.x;
  const int d = threadIdx.x;
  const int step = step_idx_ptr[0];
  const int pos = cache_pos_ptr[0];
  const int half_rot = rot_dim >> 1;

  const __nv_bfloat16 *cos_row = cos_table + (size_t)step * rot_dim;
  const __nv_bfloat16 *sin_row = sin_table + (size_t)step * rot_dim;

  if (h < Hq) {
    const __nv_bfloat16 *q_in = qkv + h * D;
    __nv_bfloat16 *qo = q_out + h * D;
    if (d < rot_dim) {
      float x = __bfloat162float(q_in[d]);
      float c = __bfloat162float(cos_row[d]);
      float s = __bfloat162float(sin_row[d]);
      int pair_d = (d < half_rot) ? (d + half_rot) : (d - half_rot);
      float xp = __bfloat162float(q_in[pair_d]);
      float rot = (d < half_rot) ? (x * c - xp * s) : (x * c + xp * s);
      qo[d] = __float2bfloat16(rot);
    } else {
      qo[d] = q_in[d];
    }
  } else {
    const int kh = h - Hq;
    const __nv_bfloat16 *k_in = qkv + (Hq + kh) * D;
    const __nv_bfloat16 *v_in = qkv + (Hq + Hkv + kh) * D;
    __nv_bfloat16 *kc = k_cache + ((size_t)pos * Hkv + kh) * D;
    __nv_bfloat16 *vc = v_cache + ((size_t)pos * Hkv + kh) * D;
    if (d < rot_dim) {
      float x = __bfloat162float(k_in[d]);
      float c = __bfloat162float(cos_row[d]);
      float s = __bfloat162float(sin_row[d]);
      int pair_d = (d < half_rot) ? (d + half_rot) : (d - half_rot);
      float xp = __bfloat162float(k_in[pair_d]);
      float rot = (d < half_rot) ? (x * c - xp * s) : (x * c + xp * s);
      kc[d] = __float2bfloat16(rot);
    } else {
      kc[d] = k_in[d];
    }
    vc[d] = v_in[d];
  }
}

// Record sampled token (int32 -> int64) and advance GPU decode counters.
__global__ void record_token_and_advance_kernel(
    const int32_t *__restrict__ sampled_id_ptr,
    int64_t *__restrict__ next_token_ptr, int64_t *__restrict__ output_ids,
    int32_t *__restrict__ step_idx_ptr, int32_t *__restrict__ cache_pos_ptr,
    int32_t *__restrict__ seqlens_ptr, int64_t *__restrict__ offset_ptr) {
  if (threadIdx.x == 0) {
    int32_t step = step_idx_ptr[0];
    int64_t tok = (int64_t)sampled_id_ptr[0];
    next_token_ptr[0] = tok;
    output_ids[step + 1] = tok;
    step_idx_ptr[0] = step + 1;
    cache_pos_ptr[0] = cache_pos_ptr[0] + 1;
    seqlens_ptr[0] = seqlens_ptr[0] + 1;
    offset_ptr[0] = offset_ptr[0] + 1;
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

void bf16_gemv_swiglu_out(torch::Tensor x, torch::Tensor W, torch::Tensor y) {
  TORCH_CHECK(x.is_cuda() && W.is_cuda() && y.is_cuda(), "CUDA required");
  TORCH_CHECK(x.is_contiguous() && W.is_contiguous() && y.is_contiguous(),
              "Contiguous tensors required");
  int inter_dim = static_cast<int>(W.size(0) / 2);
  int K = static_cast<int>(W.size(1));
  TORCH_CHECK((K & 7) == 0, "K must be divisible by 8");
  auto stream = at::cuda::getCurrentCUDAStream();
  bf16_gemv_swiglu_1warp_kernel<<<(inter_dim + 3) / 4, 128, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(W.data_ptr()),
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

void fused_post_norm_add_pre_norm(torch::Tensor x_in, torch::Tensor residual,
                                  torch::Tensor w_post, torch::Tensor w_pre,
                                  torch::Tensor x_out, float eps) {
  int hidden_size = static_cast<int>(x_in.numel());
  TORCH_CHECK((hidden_size & 7) == 0, "hidden_size must be divisible by 8");
  int threads = pick_norm_threads(hidden_size);
  auto stream = at::cuda::getCurrentCUDAStream();
  fused_post_norm_add_pre_norm_kernel<<<1, threads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16 *>(x_in.data_ptr()),
      reinterpret_cast<__nv_bfloat16 *>(residual.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(w_post.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(w_pre.data_ptr()),
      reinterpret_cast<__nv_bfloat16 *>(x_out.data_ptr()), hidden_size, eps);
}

void fused_mrope_kv_write(torch::Tensor qkv, torch::Tensor cos_table,
                          torch::Tensor sin_table, torch::Tensor step_idx,
                          torch::Tensor cache_pos, torch::Tensor q_out,
                          torch::Tensor k_cache, torch::Tensor v_cache, int Hq,
                          int Hkv, int D, int rot_dim) {
  TORCH_CHECK(D <= 1024 && (rot_dim & 1) == 0 && rot_dim <= D,
              "Invalid head_dim/rot_dim");
  auto stream = at::cuda::getCurrentCUDAStream();
  fused_mrope_kv_write_kernel<<<Hq + Hkv, D, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16 *>(qkv.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(cos_table.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(sin_table.data_ptr()),
      step_idx.data_ptr<int32_t>(), cache_pos.data_ptr<int32_t>(),
      reinterpret_cast<__nv_bfloat16 *>(q_out.data_ptr()),
      reinterpret_cast<__nv_bfloat16 *>(k_cache.data_ptr()),
      reinterpret_cast<__nv_bfloat16 *>(v_cache.data_ptr()), Hq, Hkv, D,
      rot_dim);
}

void record_token_and_advance(torch::Tensor sampled_id,
                              torch::Tensor next_token,
                              torch::Tensor output_ids, torch::Tensor step_idx,
                              torch::Tensor cache_pos, torch::Tensor seqlens,
                              torch::Tensor offset) {
  auto stream = at::cuda::getCurrentCUDAStream();
  record_token_and_advance_kernel<<<1, 1, 0, stream>>>(
      sampled_id.data_ptr<int32_t>(), next_token.data_ptr<int64_t>(),
      output_ids.data_ptr<int64_t>(), step_idx.data_ptr<int32_t>(),
      cache_pos.data_ptr<int32_t>(), seqlens.data_ptr<int32_t>(),
      offset.data_ptr<int64_t>());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("bf16_gemv_out", &bf16_gemv_out, "BF16 M=1 GEMV (out)");
  m.def("bf16_qkv_gemv_out", &bf16_qkv_gemv_out, "Zero-copy BF16 QKV M=1 GEMV");
  m.def("bf16_gemv_swiglu_out", &bf16_gemv_swiglu_out,
        "Fused BF16 gate_up M=1 GEMV + SwiGLU");
  m.def("fused_embed_rmsnorm", &fused_embed_rmsnorm,
        "Fused embedding lookup + initial RMSNorm");
  m.def("fused_post_norm_add_pre_norm", &fused_post_norm_add_pre_norm,
        "Fused post-RMSNorm + residual add + pre-RMSNorm");
  m.def("fused_mrope_kv_write", &fused_mrope_kv_write,
        "Fused partial-rotary MRoPE + KV cache write");
  m.def("record_token_and_advance", &record_token_and_advance,
        "Record sampled token and advance decode counters");
}
