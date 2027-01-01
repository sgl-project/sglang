// SPDX-License-Identifier: Apache-2.0
// Hopper SM90 fused 2x uint4 cross-block LayerNorm-Modulation and single-launch
// half-warp QK-Norm + RoPE kernels for FluxTransformer2DModel (D=3072, H=24, head_dim=128).
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang::flux1_sm90 {

constexpr int kHidden = 3072;
constexpr int kHeadDim = 128;
constexpr int kNumHeads = 24;
constexpr int kHalfHeads = 12;
constexpr int kNormThreads = 192;
constexpr int kNormWarps = 6;
constexpr float kInvHidden = 1.0f / float(kHidden);
constexpr float kInvHeadDim = 1.0f / float(kHeadDim);

__device__ __forceinline__ float cta_reduce_sum_6w(float v, int warp, int lane, float* scratch) {
  v = device::warp::reduce_sum(v);
  if (lane == 0) {
    scratch[warp] = v;
  }
  __syncthreads();
  if (warp == 0) {
    float a = lane < kNormWarps ? scratch[lane] : 0.0f;
    a = device::warp::reduce_sum(a);
    if (lane == 0) {
      scratch[kNormWarps] = a;
    }
  }
  __syncthreads();
  const float out = scratch[kNormWarps];
  __syncthreads();
  return out;
}

__device__ __forceinline__ void load8_bf16(const uint4* ptr, float (&v)[8]) {
  const uint4 u = __ldg(ptr);
  const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(p2[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ uint4 pack8_bf16(const float (&v)[8]) {
  uint4 u;
  __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    p2[i] = __float22bfloat162_rn(make_float2(v[2 * i], v[2 * i + 1]));
  }
  return u;
}

__device__ __forceinline__ void load16_bf16(const __nv_bfloat16* ptr, float (&v)[16]) {
  const uint4* u = reinterpret_cast<const uint4*>(ptr);
  const uint4 a = __ldg(u);
  const uint4 b = __ldg(u + 1);
  const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(a2[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(b2[i]);
    v[8 + 2 * i] = f.x;
    v[8 + 2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ void store16_bf16(__nv_bfloat16* ptr, const float (&v)[16]) {
  uint4 a, b;
  __nv_bfloat162* a2 = reinterpret_cast<__nv_bfloat162*>(&a);
  __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&b);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    a2[i] = __float22bfloat162_rn(make_float2(v[2 * i], v[2 * i + 1]));
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    b2[i] = __float22bfloat162_rn(make_float2(v[8 + 2 * i], v[8 + 2 * i + 1]));
  }
  uint4* u = reinterpret_cast<uint4*>(ptr);
  u[0] = a;
  u[1] = b;
}

template <bool kHasAddGate>
__global__ void __launch_bounds__(kNormThreads) layernorm_mod_d3072_kernel(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ out,
    float eps) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int64_t off = static_cast<int64_t>(row) * kHidden + tid * 16;
  const int eoff = tid * 16;

  __shared__ float scratch[kNormWarps + 1];

  float v[16];
  load16_bf16(residual + off, v);

  if constexpr (kHasAddGate) {
    float dv[16], gv[16];
    load16_bf16(delta + off, dv);
    load16_bf16(gate + eoff, gv);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float updated = v[i] + gv[i] * dv[i];
      v[i] = __bfloat162float(__float2bfloat16_rn(updated));
    }
    store16_bf16(residual + off, v);
  }

  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    sum += v[i];
  }
  const float mean = cta_reduce_sum_6w(sum, warp, lane, scratch) * kInvHidden;

  float var_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float d = v[i] - mean;
    v[i] = d;
    var_sum += d * d;
  }
  const float inv_std = device::math::rsqrt(cta_reduce_sum_6w(var_sum, warp, lane, scratch) * kInvHidden + eps);

  float sc[16], sh[16];
  load16_bf16(scale + eoff, sc);
  load16_bf16(shift + eoff, sh);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    v[i] = (v[i] * inv_std) * (1.0f + sc[i]) + sh[i];
  }
  store16_bf16(out + off, v);
}

__global__ void __launch_bounds__(kNormThreads) add_gate_inplace_d3072_kernel(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ gate) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t off = static_cast<int64_t>(row) * kHidden + tid * 16;
  const int eoff = tid * 16;
  float r[16], d[16], g[16];
  load16_bf16(residual + off, r);
  load16_bf16(delta + off, d);
  load16_bf16(gate + eoff, g);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    r[i] = r[i] + g[i] * d[i];
  }
  store16_bf16(residual + off, r);
}

/// Single-launch half-warp uint4 in-place QK-Norm + RoPE (is_neox=False).
/// kDoubleStream=true selects (w_tq, w_tk) for tok < s_txt and (w_iq, w_ik) for tok >= s_txt.
template <bool kDoubleStream>
__global__ void __launch_bounds__(192) qknorm_rope_inplace_kernel(
    uint4* __restrict__ q_buf,
    uint4* __restrict__ k_buf,
    const uint4* __restrict__ w_tq,
    const uint4* __restrict__ w_tk,
    const uint4* __restrict__ w_iq,
    const uint4* __restrict__ w_ik,
    const float* __restrict__ cos_sin_cache,
    int s_txt,
    float eps) {
  const int tid = static_cast<int>(threadIdx.x);
  const int hw = tid >> 4;  // 0..11 head within 12-head half
  const int hl = tid & 15;  // 0..15 uint4 lane within head_dim=128

  const int tok = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);  // 0: Q h[0..11], 1: Q h[12..23], 2: K h[0..11], 3: K h[12..23]
  const bool is_k = (by >= 2);
  const int head = (by & 1) * kHalfHeads + hw;

  uint4* row_ptr =
      (is_k ? k_buf : q_buf) + static_cast<int64_t>(tok) * (kNumHeads * 16) + static_cast<int64_t>(head) * 16;

  float x[8];
  load8_bf16(row_ptr + hl, x);

  float ssq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    ssq += x[i] * x[i];
  }
  ssq += __shfl_xor_sync(0xffffffff, ssq, 8);
  ssq += __shfl_xor_sync(0xffffffff, ssq, 4);
  ssq += __shfl_xor_sync(0xffffffff, ssq, 2);
  ssq += __shfl_xor_sync(0xffffffff, ssq, 1);

  const float inv_rms = device::math::rsqrt(ssq * kInvHeadDim + eps);

  const uint4* w_ptr;
  if constexpr (kDoubleStream) {
    const bool is_txt = tok < s_txt;
    w_ptr = is_k ? (is_txt ? w_tk : w_ik) : (is_txt ? w_tq : w_iq);
  } else {
    w_ptr = is_k ? w_ik : w_iq;
  }
  float w[8];
  load8_bf16(w_ptr + hl, w);

  const float* cache_row = cos_sin_cache + static_cast<int64_t>(tok) * kHeadDim;
  const float4 c4 = __ldg(reinterpret_cast<const float4*>(cache_row) + hl);
  const float4 s4 = __ldg(reinterpret_cast<const float4*>(cache_row + 64) + hl);
  const float cs[4] = {c4.x, c4.y, c4.z, c4.w};
  const float sn[4] = {s4.x, s4.y, s4.z, s4.w};

  float out[8];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const float a = x[2 * p] * (inv_rms * w[2 * p]);
    const float b = x[2 * p + 1] * (inv_rms * w[2 * p + 1]);
    out[2 * p] = __fmaf_rn(a, cs[p], -__fmul_rn(b, sn[p]));
    out[2 * p + 1] = __fmaf_rn(b, cs[p], __fmul_rn(a, sn[p]));
  }
  row_ptr[hl] = pack8_bf16(out);
}

inline void launch_layernorm_mod_d3072(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView shift,
    tvm::ffi::TensorView scale,
    tvm::ffi::TensorView out,
    double eps) {
  const int rows = static_cast<int>(x.size(0));
  if (rows <= 0) {
    return;
  }
  host::LaunchKernel(rows, kNormThreads, host::LaunchKernel::resolve_device(x.device()))(
      layernorm_mod_d3072_kernel<false>,
      static_cast<__nv_bfloat16*>(x.data_ptr()),
      nullptr,
      nullptr,
      static_cast<const __nv_bfloat16*>(shift.data_ptr()),
      static_cast<const __nv_bfloat16*>(scale.data_ptr()),
      static_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<float>(eps));
}

inline void launch_add_gate_layernorm_mod_d3072(
    tvm::ffi::TensorView residual,
    tvm::ffi::TensorView delta,
    tvm::ffi::TensorView gate,
    tvm::ffi::TensorView shift,
    tvm::ffi::TensorView scale,
    tvm::ffi::TensorView out,
    double eps) {
  const int rows = static_cast<int>(residual.size(0));
  if (rows <= 0) {
    return;
  }
  host::LaunchKernel(rows, kNormThreads, host::LaunchKernel::resolve_device(residual.device()))(
      layernorm_mod_d3072_kernel<true>,
      static_cast<__nv_bfloat16*>(residual.data_ptr()),
      static_cast<const __nv_bfloat16*>(delta.data_ptr()),
      static_cast<const __nv_bfloat16*>(gate.data_ptr()),
      static_cast<const __nv_bfloat16*>(shift.data_ptr()),
      static_cast<const __nv_bfloat16*>(scale.data_ptr()),
      static_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<float>(eps));
}

inline void
launch_add_gate_inplace_d3072(tvm::ffi::TensorView residual, tvm::ffi::TensorView delta, tvm::ffi::TensorView gate) {
  const int rows = static_cast<int>(residual.size(0));
  if (rows <= 0) {
    return;
  }
  host::LaunchKernel(rows, kNormThreads, host::LaunchKernel::resolve_device(residual.device()))(
      add_gate_inplace_d3072_kernel,
      static_cast<__nv_bfloat16*>(residual.data_ptr()),
      static_cast<const __nv_bfloat16*>(delta.data_ptr()),
      static_cast<const __nv_bfloat16*>(gate.data_ptr()));
}

inline void launch_qknorm_rope_double_inplace(
    tvm::ffi::TensorView q_buf,
    tvm::ffi::TensorView k_buf,
    tvm::ffi::TensorView w_tq,
    tvm::ffi::TensorView w_tk,
    tvm::ffi::TensorView w_iq,
    tvm::ffi::TensorView w_ik,
    tvm::ffi::TensorView cos_sin_cache,
    int64_t s_txt,
    double eps) {
  const int total_tok = static_cast<int>(q_buf.size(0));
  if (total_tok <= 0) {
    return;
  }
  host::LaunchKernel(dim3(total_tok, 4), 192, host::LaunchKernel::resolve_device(q_buf.device()))(
      qknorm_rope_inplace_kernel<true>,
      static_cast<uint4*>(q_buf.data_ptr()),
      static_cast<uint4*>(k_buf.data_ptr()),
      static_cast<const uint4*>(w_tq.data_ptr()),
      static_cast<const uint4*>(w_tk.data_ptr()),
      static_cast<const uint4*>(w_iq.data_ptr()),
      static_cast<const uint4*>(w_ik.data_ptr()),
      static_cast<const float*>(cos_sin_cache.data_ptr()),
      static_cast<int>(s_txt),
      static_cast<float>(eps));
}

inline void launch_qknorm_rope_single_inplace(
    tvm::ffi::TensorView q_buf,
    tvm::ffi::TensorView k_buf,
    tvm::ffi::TensorView w_q,
    tvm::ffi::TensorView w_k,
    tvm::ffi::TensorView cos_sin_cache,
    double eps) {
  const int total_tok = static_cast<int>(q_buf.size(0));
  if (total_tok <= 0) {
    return;
  }
  host::LaunchKernel(dim3(total_tok, 4), 192, host::LaunchKernel::resolve_device(q_buf.device()))(
      qknorm_rope_inplace_kernel<false>,
      static_cast<uint4*>(q_buf.data_ptr()),
      static_cast<uint4*>(k_buf.data_ptr()),
      nullptr,
      nullptr,
      static_cast<const uint4*>(w_q.data_ptr()),
      static_cast<const uint4*>(w_k.data_ptr()),
      static_cast<const float*>(cos_sin_cache.data_ptr()),
      0,
      static_cast<float>(eps));
}

}  // namespace sglang::flux1_sm90
