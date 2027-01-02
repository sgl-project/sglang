// SPDX-License-Identifier: Apache-2.0
// Blackwell SM120 fused elementwise/norm/RoPE/QKV kernels for LLaDA-Image DiT.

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

namespace llada_sm120_ops {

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

// ---------------------------------------------------------------------------
// 1. Fused Strided QKV Split + QK-RMSNorm + Interleaved RoPE + Contiguous V
//    Reads qkv [M, 3*H*128] once; writes contiguous q_out, k_out, v_out [M, H, 128].
//    freqs_cis_f2: [M, 64] float2 (view_as_real of complex64 freqs_cis).
// ---------------------------------------------------------------------------

struct FusedQkvQkNormRopeVParams {
  __nv_bfloat16* q_out;
  __nv_bfloat16* k_out;
  __nv_bfloat16* v_out;
  const __nv_bfloat16* qkv;
  const __nv_bfloat16* w_q;
  const __nv_bfloat16* w_k;
  const float2* freqs_cis;
  int64_t M;
  int32_t H;
  float eps;
  bool has_qk_norm;
};

__global__ void fused_qkv_qknorm_rope_v_kernel(const FusedQkvQkNormRopeVParams __grid_constant__ p) {
  // Grid: (M, ceil(H / 4)), Block: 128 threads (4 warps, 1 warp per head)
  const int64_t m = blockIdx.x;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;  // 4 dims: [lane*4 .. lane*4+3]
  const int h = static_cast<int>(blockIdx.y) * 4 + wid;
  if (m >= p.M || h >= p.H) return;

  const int64_t D = static_cast<int64_t>(p.H) * 128;
  const __nv_bfloat16* qkv_row = p.qkv + m * (3 * D);
  const __nv_bfloat16* q_src = qkv_row + static_cast<int64_t>(h) * 128;
  const __nv_bfloat16* k_src = qkv_row + D + static_cast<int64_t>(h) * 128;
  const __nv_bfloat16* v_src = qkv_row + 2 * D + static_cast<int64_t>(h) * 128;

  const int64_t dst_off = (m * p.H + h) * 128;
  __nv_bfloat16* q_dst = p.q_out + dst_off;
  __nv_bfloat16* k_dst = p.k_out + dst_off;
  __nv_bfloat16* v_dst = p.v_out + dst_off;

  // Load freqs_cis (2 complex pairs per lane) once for both Q and K.
  const float4 cs4 = reinterpret_cast<const float4*>(p.freqs_cis + m * 64)[lane];
  const float c0 = cs4.x, s0 = cs4.y;
  const float c1 = cs4.z, s1 = cs4.w;

  // --- Q: load, optional RMSNorm, interleaved RoPE, store ---
  const uint2 qv = reinterpret_cast<const uint2*>(q_src)[lane];
  const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
  float2 qa = __bfloat1622float2(q2[0]);
  float2 qb = __bfloat1622float2(q2[1]);
  if (p.has_qk_norm) {
    const float sq = warp_reduce_sum(qa.x * qa.x + qa.y * qa.y + qb.x * qb.x + qb.y * qb.y);
    const float inv = rsqrtf(sq * (1.0f / 128.0f) + p.eps);
    const uint2 wqv = reinterpret_cast<const uint2*>(p.w_q)[lane];
    const __nv_bfloat162* wq2 = reinterpret_cast<const __nv_bfloat162*>(&wqv);
    const float2 wqa = __bfloat1622float2(wq2[0]);
    const float2 wqb = __bfloat1622float2(wq2[1]);
    qa.x = __bfloat162float(__float2bfloat16_rn(qa.x * inv)) * wqa.x;
    qa.y = __bfloat162float(__float2bfloat16_rn(qa.y * inv)) * wqa.y;
    qb.x = __bfloat162float(__float2bfloat16_rn(qb.x * inv)) * wqb.x;
    qb.y = __bfloat162float(__float2bfloat16_rn(qb.y * inv)) * wqb.y;
  }
  uint2 qo;
  __nv_bfloat162* qo2 = reinterpret_cast<__nv_bfloat162*>(&qo);
  qo2[0] = __floats2bfloat162_rn(qa.x * c0 - qa.y * s0, qa.x * s0 + qa.y * c0);
  qo2[1] = __floats2bfloat162_rn(qb.x * c1 - qb.y * s1, qb.x * s1 + qb.y * c1);
  reinterpret_cast<uint2*>(q_dst)[lane] = qo;

  // --- K: load, optional RMSNorm, interleaved RoPE, store ---
  const uint2 kv = reinterpret_cast<const uint2*>(k_src)[lane];
  const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
  float2 ka = __bfloat1622float2(k2[0]);
  float2 kb = __bfloat1622float2(k2[1]);
  if (p.has_qk_norm) {
    const float sq = warp_reduce_sum(ka.x * ka.x + ka.y * ka.y + kb.x * kb.x + kb.y * kb.y);
    const float inv = rsqrtf(sq * (1.0f / 128.0f) + p.eps);
    const uint2 wkv = reinterpret_cast<const uint2*>(p.w_k)[lane];
    const __nv_bfloat162* wk2 = reinterpret_cast<const __nv_bfloat162*>(&wkv);
    const float2 wka = __bfloat1622float2(wk2[0]);
    const float2 wkb = __bfloat1622float2(wk2[1]);
    ka.x = __bfloat162float(__float2bfloat16_rn(ka.x * inv)) * wka.x;
    ka.y = __bfloat162float(__float2bfloat16_rn(ka.y * inv)) * wka.y;
    kb.x = __bfloat162float(__float2bfloat16_rn(kb.x * inv)) * wkb.x;
    kb.y = __bfloat162float(__float2bfloat16_rn(kb.y * inv)) * wkb.y;
  }
  uint2 ko;
  __nv_bfloat162* ko2 = reinterpret_cast<__nv_bfloat162*>(&ko);
  ko2[0] = __floats2bfloat162_rn(ka.x * c0 - ka.y * s0, ka.x * s0 + ka.y * c0);
  ko2[1] = __floats2bfloat162_rn(kb.x * c1 - kb.y * s1, kb.x * s1 + kb.y * c1);
  reinterpret_cast<uint2*>(k_dst)[lane] = ko;

  // --- V: direct contiguous copy ---
  reinterpret_cast<uint2*>(v_dst)[lane] = reinterpret_cast<const uint2*>(v_src)[lane];
}

// ---------------------------------------------------------------------------
// 2. Fused RMSNorm * (1 + scale)  [entry norm of modulated block]
// ---------------------------------------------------------------------------

struct RmsNormScaleParams {
  __nv_bfloat16* out;
  const __nv_bfloat16* x;
  const __nv_bfloat16* w;
  const __nv_bfloat16* scale;
  int64_t M;
  int64_t S;
  int64_t D;
  int64_t scale_row_stride;  // 0 if [B, 1, D], else D if [B, S, D]
  float eps;
};

__global__ void rmsnorm_scale_kernel(const RmsNormScaleParams __grid_constant__ p) {
  __shared__ float smem_warp[8];
  const int64_t m = blockIdx.x;
  if (m >= p.M) return;
  const int64_t b = m / p.S;
  const int64_t s = m - b * p.S;
  const int n_vec = static_cast<int>(p.D >> 3);

  const uint4* x_u4 = reinterpret_cast<const uint4*>(p.x + m * p.D);
  const uint4* w_u4 = reinterpret_cast<const uint4*>(p.w);
  const __nv_bfloat16* sc_base = p.scale + (p.scale_row_stride == 0 ? b * p.D : (b * p.S + s) * p.D);
  const uint4* sc_u4 = reinterpret_cast<const uint4*>(sc_base);
  uint4* out_u4 = reinterpret_cast<uint4*>(p.out + m * p.D);

  uint4 reg_x[2];
  float sum_sq = 0.0f;
  int reg_idx = 0;
  for (int vi = threadIdx.x; vi < n_vec; vi += 256) {
    const uint4 xv = x_u4[vi];
    if (reg_idx < 2) reg_x[reg_idx] = xv;
    ++reg_idx;
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(x2[j]);
      sum_sq = __fmaf_rn(xf.x, xf.x, sum_sq);
      sum_sq = __fmaf_rn(xf.y, xf.y, sum_sq);
    }
  }
  const float inv = rsqrtf(block_reduce_sum_256(sum_sq, smem_warp) / static_cast<float>(p.D) + p.eps);

  reg_idx = 0;
  for (int vi = threadIdx.x; vi < n_vec; vi += 256) {
    const uint4 xv = (reg_idx < 2) ? reg_x[reg_idx] : x_u4[vi];
    ++reg_idx;
    const uint4 wv = w_u4[vi];
    const uint4 sv = sc_u4[vi];
    uint4 ov;
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(x2[j]);
      const float2 wf = __bfloat1622float2(w2[j]);
      const float2 sf = __bfloat1622float2(s2[j]);
      const float nx = __bfloat162float(__float2bfloat16_rn(xf.x * inv)) * wf.x;
      const float ny = __bfloat162float(__float2bfloat16_rn(xf.y * inv)) * wf.y;
      o2[j] = __floats2bfloat162_rn(nx * (1.0f + sf.x), ny * (1.0f + sf.y));
    }
    out_u4[vi] = ov;
  }
}

// ---------------------------------------------------------------------------
// 3. Fused residual + tanh(gate) * RMSNorm(in_x)  [final block exit]
// ---------------------------------------------------------------------------

struct RmsNormTanhAddParams {
  __nv_bfloat16* res_out;
  const __nv_bfloat16* res_in;
  const __nv_bfloat16* in_x;
  const __nv_bfloat16* w_post;
  const __nv_bfloat16* gate;
  int64_t M;
  int64_t S;
  int64_t D;
  int64_t gate_row_stride;
  float eps;
};

__global__ void rmsnorm_tanh_add_kernel(const RmsNormTanhAddParams __grid_constant__ p) {
  __shared__ float smem_warp[8];
  const int64_t m = blockIdx.x;
  if (m >= p.M) return;
  const int64_t b = m / p.S;
  const int64_t s = m - b * p.S;
  const int n_vec = static_cast<int>(p.D >> 3);

  const uint4* x_u4 = reinterpret_cast<const uint4*>(p.in_x + m * p.D);
  const uint4* r_u4 = reinterpret_cast<const uint4*>(p.res_in + m * p.D);
  const uint4* w_u4 = reinterpret_cast<const uint4*>(p.w_post);
  const __nv_bfloat16* g_base = p.gate + (p.gate_row_stride == 0 ? b * p.D : (b * p.S + s) * p.D);
  const uint4* g_u4 = reinterpret_cast<const uint4*>(g_base);
  uint4* out_u4 = reinterpret_cast<uint4*>(p.res_out + m * p.D);

  uint4 reg_x[2];
  float sum_sq = 0.0f;
  int reg_idx = 0;
  for (int vi = threadIdx.x; vi < n_vec; vi += 256) {
    const uint4 xv = x_u4[vi];
    if (reg_idx < 2) reg_x[reg_idx] = xv;
    ++reg_idx;
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(x2[j]);
      sum_sq = __fmaf_rn(xf.x, xf.x, sum_sq);
      sum_sq = __fmaf_rn(xf.y, xf.y, sum_sq);
    }
  }
  const float inv = rsqrtf(block_reduce_sum_256(sum_sq, smem_warp) / static_cast<float>(p.D) + p.eps);

  reg_idx = 0;
  for (int vi = threadIdx.x; vi < n_vec; vi += 256) {
    const uint4 xv = (reg_idx < 2) ? reg_x[reg_idx] : x_u4[vi];
    ++reg_idx;
    const uint4 rv = r_u4[vi];
    const uint4 wv = w_u4[vi];
    const uint4 gv = g_u4[vi];
    uint4 ov;
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(x2[j]);
      const float2 rf = __bfloat1622float2(r2[j]);
      const float2 wf = __bfloat1622float2(w2[j]);
      const float2 gf = __bfloat1622float2(g2[j]);
      const float nx = __bfloat162float(__float2bfloat16_rn(xf.x * inv)) * wf.x;
      const float ny = __bfloat162float(__float2bfloat16_rn(xf.y * inv)) * wf.y;
      o2[j] = __floats2bfloat162_rn(__fmaf_rn(tanhf(gf.x), nx, rf.x), __fmaf_rn(tanhf(gf.y), ny, rf.y));
    }
    out_u4[vi] = ov;
  }
}

// ---------------------------------------------------------------------------
// 4. Cross-Block Fused:
//      res_out = res_in + tanh(gate) * RMSNorm(in_x, w_post)
//      norm_out = RMSNorm(res_out, w_pre) * (1 + scale)
//    Register-resident for D <= 4096 (single read of in_x & res_in, single write).
// ---------------------------------------------------------------------------

struct RmsNormTanhAddRmsNormScaleParams {
  __nv_bfloat16* res_out;
  __nv_bfloat16* norm_out;
  const __nv_bfloat16* res_in;
  const __nv_bfloat16* in_x;
  const __nv_bfloat16* w_post;
  const __nv_bfloat16* gate;
  const __nv_bfloat16* w_pre;
  const __nv_bfloat16* scale;
  int64_t M;
  int64_t S;
  int64_t D;
  int64_t gate_row_stride;
  int64_t scale_row_stride;
  float eps;
};

__global__ void rmsnorm_tanh_add_rmsnorm_scale_kernel(const RmsNormTanhAddRmsNormScaleParams __grid_constant__ p) {
  __shared__ float smem_warp[8];
  const int64_t m = blockIdx.x;
  if (m >= p.M) return;
  const int64_t b = m / p.S;
  const int64_t s = m - b * p.S;
  const int n_vec = static_cast<int>(p.D >> 3);

  const uint4* x_u4 = reinterpret_cast<const uint4*>(p.in_x + m * p.D);
  const uint4* r_u4 = reinterpret_cast<const uint4*>(p.res_in + m * p.D);
  const uint4* wp_u4 = reinterpret_cast<const uint4*>(p.w_post);
  const uint4* wn_u4 = reinterpret_cast<const uint4*>(p.w_pre);
  const __nv_bfloat16* g_base = p.gate + (p.gate_row_stride == 0 ? b * p.D : (b * p.S + s) * p.D);
  const __nv_bfloat16* sc_base = p.scale + (p.scale_row_stride == 0 ? b * p.D : (b * p.S + s) * p.D);
  const uint4* g_u4 = reinterpret_cast<const uint4*>(g_base);
  const uint4* sc_u4 = reinterpret_cast<const uint4*>(sc_base);
  uint4* res_out_u4 = reinterpret_cast<uint4*>(p.res_out + m * p.D);
  uint4* norm_out_u4 = reinterpret_cast<uint4*>(p.norm_out + m * p.D);

  uint4 reg_x[2];
  float sum_sq1 = 0.0f;
  int reg_idx = 0;
  for (int vi = threadIdx.x; vi < n_vec; vi += 256) {
    const uint4 xv = x_u4[vi];
    if (reg_idx < 2) reg_x[reg_idx] = xv;
    ++reg_idx;
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(x2[j]);
      sum_sq1 = __fmaf_rn(xf.x, xf.x, sum_sq1);
      sum_sq1 = __fmaf_rn(xf.y, xf.y, sum_sq1);
    }
  }
  const float inv1 = rsqrtf(block_reduce_sum_256(sum_sq1, smem_warp) / static_cast<float>(p.D) + p.eps);

  uint4 reg_res[2];
  float sum_sq2 = 0.0f;
  reg_idx = 0;
  for (int vi = threadIdx.x; vi < n_vec; vi += 256) {
    const uint4 xv = (reg_idx < 2) ? reg_x[reg_idx] : x_u4[vi];
    const uint4 rv = r_u4[vi];
    const uint4 wpv = wp_u4[vi];
    const uint4 gv = g_u4[vi];
    uint4 new_rv;
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
    const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(&wpv);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
    __nv_bfloat162* nr2 = reinterpret_cast<__nv_bfloat162*>(&new_rv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(x2[j]);
      const float2 rf = __bfloat1622float2(r2[j]);
      const float2 wpf = __bfloat1622float2(wp2[j]);
      const float2 gf = __bfloat1622float2(g2[j]);
      const float nx = __bfloat162float(__float2bfloat16_rn(xf.x * inv1)) * wpf.x;
      const float ny = __bfloat162float(__float2bfloat16_rn(xf.y * inv1)) * wpf.y;
      const __nv_bfloat162 added =
          __floats2bfloat162_rn(__fmaf_rn(tanhf(gf.x), nx, rf.x), __fmaf_rn(tanhf(gf.y), ny, rf.y));
      nr2[j] = added;
      const float2 af = __bfloat1622float2(added);
      sum_sq2 = __fmaf_rn(af.x, af.x, sum_sq2);
      sum_sq2 = __fmaf_rn(af.y, af.y, sum_sq2);
    }
    res_out_u4[vi] = new_rv;
    if (reg_idx < 2) reg_res[reg_idx] = new_rv;
    ++reg_idx;
  }
  const float inv2 = rsqrtf(block_reduce_sum_256(sum_sq2, smem_warp) / static_cast<float>(p.D) + p.eps);

  reg_idx = 0;
  for (int vi = threadIdx.x; vi < n_vec; vi += 256) {
    const uint4 rv = (reg_idx < 2) ? reg_res[reg_idx] : res_out_u4[vi];
    ++reg_idx;
    const uint4 wnv = wn_u4[vi];
    const uint4 sv = sc_u4[vi];
    uint4 ov;
    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
    const __nv_bfloat162* wn2 = reinterpret_cast<const __nv_bfloat162*>(&wnv);
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 rf = __bfloat1622float2(r2[j]);
      const float2 wnf = __bfloat1622float2(wn2[j]);
      const float2 sf = __bfloat1622float2(s2[j]);
      const float nx = __bfloat162float(__float2bfloat16_rn(rf.x * inv2)) * wnf.x;
      const float ny = __bfloat162float(__float2bfloat16_rn(rf.y * inv2)) * wnf.y;
      o2[j] = __floats2bfloat162_rn(nx * (1.0f + sf.x), ny * (1.0f + sf.y));
    }
    norm_out_u4[vi] = ov;
  }
}

// ---------------------------------------------------------------------------
// TVM-FFI Host Dispatch Wrappers
// ---------------------------------------------------------------------------

struct Ops {
  static void fused_qkv_qknorm_rope_v(
      tvm::ffi::TensorView q_out,
      tvm::ffi::TensorView k_out,
      tvm::ffi::TensorView v_out,
      tvm::ffi::TensorView qkv,
      tvm::ffi::TensorView w_q,
      tvm::ffi::TensorView w_k,
      tvm::ffi::TensorView freqs_cis_f2,
      double eps,
      bool has_qk_norm) {
    using namespace host;
    const int64_t M = q_out.size(0);
    const int32_t H = static_cast<int32_t>(q_out.size(1));
    CHECK_HOST(q_out.size(2) == 128) << "fused_qkv_qknorm_rope_v requires head_dim == 128";
    const auto params = FusedQkvQkNormRopeVParams{
        .q_out = static_cast<__nv_bfloat16*>(q_out.data_ptr()),
        .k_out = static_cast<__nv_bfloat16*>(k_out.data_ptr()),
        .v_out = static_cast<__nv_bfloat16*>(v_out.data_ptr()),
        .qkv = static_cast<const __nv_bfloat16*>(qkv.data_ptr()),
        .w_q = has_qk_norm ? static_cast<const __nv_bfloat16*>(w_q.data_ptr()) : nullptr,
        .w_k = has_qk_norm ? static_cast<const __nv_bfloat16*>(w_k.data_ptr()) : nullptr,
        .freqs_cis = static_cast<const float2*>(freqs_cis_f2.data_ptr()),
        .M = M,
        .H = H,
        .eps = static_cast<float>(eps),
        .has_qk_norm = has_qk_norm,
    };
    const dim3 grid(static_cast<uint32_t>(M), static_cast<uint32_t>((H + 3) / 4), 1);
    LaunchKernel(grid, 128, q_out.device())(fused_qkv_qknorm_rope_v_kernel, params);
  }

  static void rmsnorm_scale(
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView w,
      tvm::ffi::TensorView scale,
      int64_t S,
      int64_t scale_row_stride,
      double eps) {
    using namespace host;
    const int64_t M = x.size(0);
    const int64_t D = x.size(1);
    CHECK_HOST(D % 8 == 0) << "D must be multiple of 8";
    const auto params = RmsNormScaleParams{
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .w = static_cast<const __nv_bfloat16*>(w.data_ptr()),
        .scale = static_cast<const __nv_bfloat16*>(scale.data_ptr()),
        .M = M,
        .S = S,
        .D = D,
        .scale_row_stride = scale_row_stride,
        .eps = static_cast<float>(eps),
    };
    LaunchKernel(static_cast<uint32_t>(M), 256, x.device())(rmsnorm_scale_kernel, params);
  }

  static void rmsnorm_tanh_add(
      tvm::ffi::TensorView res_out,
      tvm::ffi::TensorView res_in,
      tvm::ffi::TensorView in_x,
      tvm::ffi::TensorView w_post,
      tvm::ffi::TensorView gate,
      int64_t S,
      int64_t gate_row_stride,
      double eps) {
    using namespace host;
    const int64_t M = in_x.size(0);
    const int64_t D = in_x.size(1);
    CHECK_HOST(D % 8 == 0) << "D must be multiple of 8";
    const auto params = RmsNormTanhAddParams{
        .res_out = static_cast<__nv_bfloat16*>(res_out.data_ptr()),
        .res_in = static_cast<const __nv_bfloat16*>(res_in.data_ptr()),
        .in_x = static_cast<const __nv_bfloat16*>(in_x.data_ptr()),
        .w_post = static_cast<const __nv_bfloat16*>(w_post.data_ptr()),
        .gate = static_cast<const __nv_bfloat16*>(gate.data_ptr()),
        .M = M,
        .S = S,
        .D = D,
        .gate_row_stride = gate_row_stride,
        .eps = static_cast<float>(eps),
    };
    LaunchKernel(static_cast<uint32_t>(M), 256, in_x.device())(rmsnorm_tanh_add_kernel, params);
  }

  static void rmsnorm_tanh_add_rmsnorm_scale(
      tvm::ffi::TensorView res_out,
      tvm::ffi::TensorView norm_out,
      tvm::ffi::TensorView res_in,
      tvm::ffi::TensorView in_x,
      tvm::ffi::TensorView w_post,
      tvm::ffi::TensorView gate,
      tvm::ffi::TensorView w_pre,
      tvm::ffi::TensorView scale,
      int64_t S,
      int64_t gate_row_stride,
      int64_t scale_row_stride,
      double eps) {
    using namespace host;
    const int64_t M = in_x.size(0);
    const int64_t D = in_x.size(1);
    CHECK_HOST(D % 8 == 0) << "D must be multiple of 8";
    const auto params = RmsNormTanhAddRmsNormScaleParams{
        .res_out = static_cast<__nv_bfloat16*>(res_out.data_ptr()),
        .norm_out = static_cast<__nv_bfloat16*>(norm_out.data_ptr()),
        .res_in = static_cast<const __nv_bfloat16*>(res_in.data_ptr()),
        .in_x = static_cast<const __nv_bfloat16*>(in_x.data_ptr()),
        .w_post = static_cast<const __nv_bfloat16*>(w_post.data_ptr()),
        .gate = static_cast<const __nv_bfloat16*>(gate.data_ptr()),
        .w_pre = static_cast<const __nv_bfloat16*>(w_pre.data_ptr()),
        .scale = static_cast<const __nv_bfloat16*>(scale.data_ptr()),
        .M = M,
        .S = S,
        .D = D,
        .gate_row_stride = gate_row_stride,
        .scale_row_stride = scale_row_stride,
        .eps = static_cast<float>(eps),
    };
    LaunchKernel(static_cast<uint32_t>(M), 256, in_x.device())(rmsnorm_tanh_add_rmsnorm_scale_kernel, params);
  }
};

}  // namespace llada_sm120_ops

}  // namespace sglang
