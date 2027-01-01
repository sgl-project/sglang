// SPDX-License-Identifier: Apache-2.0
// Bit-exact Hopper SM90 fused CUDA kernels for Ming-Image DiT.
//
// Kernels:
// 1. ming_qkv_qknorm_rope: Fuses strided QKV split + ATen-ordered FP32-variance
//    cast-before-weight Q/K RMSNorm (head_dim=128) + FlashInfer-exact interleaved
//    RoPE + contiguous V copy in a single launch.
// 2. ming_adaln_prep: Transforms [B, 4*D] raw adaLN modulation outputs into
//    [1+scale_msa, tanh(gate_msa), 1+scale_mlp, tanh(gate_mlp)] in one tiny launch
//    so the large [B, S, D] norm kernels execute zero transcendental SFU ops.
// 3. ming_rmsnorm_scale: Bit-exact ATen-ordered FP32-variance cast-before-weight
//    RMSNorm * scale for D=3840 using shared-memory staging (zero reg spills).
// 4. ming_rmsnorm_res_norm_scale: Fuses residual + MingRMSNorm(update) * gate
//    AND optional next-sublayer MingRMSNorm(x_new) * scale in one
//    shared-memory-staged kernel with zero global round-trip on x_new.

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <cstdint>
#include <cuda_bf16.h>
#include <math.h>

namespace sglang {

namespace ming_hopper {

constexpr int kWarpsPerBlock = 4;
constexpr int kThreads = kWarpsPerBlock * 32;

SGL_DEVICE float bf16_to_f32(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

SGL_DEVICE __nv_bfloat16 f32_to_bf16(float v) {
  return __float2bfloat16_rn(v);
}

SGL_DEVICE float round_bf16_f32(float v) {
  return __bfloat162float(__float2bfloat16_rn(v));
}

SGL_DEVICE float aten_warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = __fadd_rn(val, __shfl_down_sync(0xffffffffu, val, offset));
  }
  return val;
}

// ============================================================================
// Kernel 1: Fused QKV split + MingRMSNorm (head_dim=128) + interleaved RoPE
// ============================================================================
template <bool kHasPositions>
__global__ void __launch_bounds__(256) ming_qkv_qknorm_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    const float* __restrict__ cos_sin_cache,
    const int64_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int num_heads,
    int seq_len,
    float eps) {
  const int tok = blockIdx.x;
  const int kind = blockIdx.y;  // 0 = Q, 1 = K, 2 = V
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  constexpr int kWarps = 8;

  const int64_t qkv_tok_base = static_cast<int64_t>(tok) * (3 * num_heads) * 128;
  const int64_t out_tok_base = static_cast<int64_t>(tok) * num_heads * 128;

  if (kind == 2) {
    const int num_vec = (num_heads * 128) >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(qkv + qkv_tok_base + static_cast<int64_t>(2 * num_heads) * 128);
    uint4* dst = reinterpret_cast<uint4*>(v_out + out_tok_base);
    for (int i = threadIdx.x; i < num_vec; i += 256) {
      dst[i] = src[i];
    }
    return;
  }

  const __nv_bfloat16* w_ptr = (kind == 0) ? q_weight : k_weight;
  const uint2 wraw = __ldg(reinterpret_cast<const uint2*>(w_ptr) + lane);
  const __nv_bfloat162 w01 = *reinterpret_cast<const __nv_bfloat162*>(&wraw.x);
  const __nv_bfloat162 w23 = *reinterpret_cast<const __nv_bfloat162*>(&wraw.y);
  const float wf0 = bf16_to_f32(w01.x);
  const float wf1 = bf16_to_f32(w01.y);
  const float wf2 = bf16_to_f32(w23.x);
  const float wf3 = bf16_to_f32(w23.y);

  const int64_t pos_idx = kHasPositions ? positions[tok] : (tok % seq_len);
  const float* cs = cos_sin_cache + pos_idx * 128;
  const float2 c01 = __ldg(reinterpret_cast<const float2*>(cs) + lane);
  const float2 s01 = __ldg(reinterpret_cast<const float2*>(cs + 64) + lane);

  const __nv_bfloat16* src_base = qkv + qkv_tok_base + static_cast<int64_t>(kind * num_heads) * 128;
  __nv_bfloat16* dst_base = ((kind == 0) ? q_out : k_out) + out_tok_base;

  for (int head = warp_id; head < num_heads; head += kWarps) {
    const uint2 raw = reinterpret_cast<const uint2*>(src_base + head * 128)[lane];
    const __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const float x0 = bf16_to_f32(b01.x);
    const float x1 = bf16_to_f32(b01.y);
    const float x2 = bf16_to_f32(b23.x);
    const float x3 = bf16_to_f32(b23.y);

    const float s0 = __fmul_rn(x0, x0);
    const float s1 = __fmul_rn(x1, x1);
    const float s2 = __fmul_rn(x2, x2);
    const float s3 = __fmul_rn(x3, x3);
    float sum = __fadd_rn(__fadd_rn(__fadd_rn(s0, s1), s2), s3);
    sum = aten_warp_reduce_sum(sum);
    const float mean = __fmul_rn(sum, 1.0f / 128.0f);
    float rstd = rsqrtf(__fadd_rn(mean, eps));
    rstd = __shfl_sync(0xffffffffu, rstd, 0);

    const float y0 = round_bf16_f32(__fmul_rn(round_bf16_f32(__fmul_rn(x0, rstd)), wf0));
    const float y1 = round_bf16_f32(__fmul_rn(round_bf16_f32(__fmul_rn(x1, rstd)), wf1));
    const float y2 = round_bf16_f32(__fmul_rn(round_bf16_f32(__fmul_rn(x2, rstd)), wf2));
    const float y3 = round_bf16_f32(__fmul_rn(round_bf16_f32(__fmul_rn(x3, rstd)), wf3));

    // Exact FlashInfer FMA order: fma(y_even, c, mul(-y_odd, s)) and fma(y_odd, c, mul(y_even, s))
    const float r0 = __fmaf_rn(y0, c01.x, __fmul_rn(-y1, s01.x));
    const float r1 = __fmaf_rn(y1, c01.x, __fmul_rn(y0, s01.x));
    const float r2 = __fmaf_rn(y2, c01.y, __fmul_rn(-y3, s01.y));
    const float r3 = __fmaf_rn(y3, c01.y, __fmul_rn(y2, s01.y));

    uint2 out_val;
    const __nv_bfloat162 o01 = __halves2bfloat162(f32_to_bf16(r0), f32_to_bf16(r1));
    const __nv_bfloat162 o23 = __halves2bfloat162(f32_to_bf16(r2), f32_to_bf16(r3));
    out_val.x = *reinterpret_cast<const uint32_t*>(&o01);
    out_val.y = *reinterpret_cast<const uint32_t*>(&o23);
    reinterpret_cast<uint2*>(dst_base + head * 128)[lane] = out_val;
  }
}

// ============================================================================
// Kernel 2: Tiny adaLN prep [B, 4*D] -> [1+s_msa, tanh(g_msa), 1+s_mlp, tanh(g_mlp)]
// ============================================================================
template <int kHidden>
__global__ void __launch_bounds__(256)
    ming_adaln_prep_kernel(const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t batch) {
  const int64_t total = batch * (4 * kHidden);
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int col = static_cast<int>(idx % (4 * kHidden));
  const int slot = col / kHidden;  // 0: scale_msa, 1: gate_msa, 2: scale_mlp, 3: gate_mlp
  const float v = bf16_to_f32(in[idx]);
  const float res = ((slot & 1) == 0) ? __fadd_rn(1.0f, v) : tanhf(v);
  out[idx] = f32_to_bf16(res);
}

// ============================================================================
// Kernel 3: Shared-memory-staged Bit-exact MingRMSNorm(x, w) * scale
// ============================================================================
template <int kHidden>
__global__ void __launch_bounds__(kThreads) ming_rmsnorm_scale_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ out,
    int64_t total_rows,
    int64_t seq_len,
    int64_t scale_row_stride,
    float eps) {
  static_assert(kHidden % 128 == 0);
  constexpr int kChunks = kHidden / 128;

  __shared__ uint2 smem[kWarpsPerBlock][kChunks * 32];

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp_id;
  if (row >= total_rows) return;

  const uint2* x_row = reinterpret_cast<const uint2*>(x + row * kHidden);
  uint2* row_buf = smem[warp_id];

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll 4
  for (int c = 0; c < kChunks; ++c) {
    const int idx = c * 32 + lane;
    const uint2 raw = x_row[idx];
    row_buf[idx] = raw;
    const __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const float v0 = bf16_to_f32(b01.x);
    const float v1 = bf16_to_f32(b01.y);
    const float v2 = bf16_to_f32(b23.x);
    const float v3 = bf16_to_f32(b23.y);
    acc0 = __fadd_rn(acc0, __fmul_rn(v0, v0));
    acc1 = __fadd_rn(acc1, __fmul_rn(v1, v1));
    acc2 = __fadd_rn(acc2, __fmul_rn(v2, v2));
    acc3 = __fadd_rn(acc3, __fmul_rn(v3, v3));
  }

  float sum = __fadd_rn(__fadd_rn(__fadd_rn(acc0, acc1), acc2), acc3);
  sum = aten_warp_reduce_sum(sum);
  const float mean = __fmul_rn(sum, 1.0f / static_cast<float>(kHidden));
  float rstd = rsqrtf(__fadd_rn(mean, eps));
  rstd = __shfl_sync(0xffffffffu, rstd, 0);

  const int64_t batch_idx = row / seq_len;
  const uint2* w_vec = reinterpret_cast<const uint2*>(weight);
  const uint2* s_vec = reinterpret_cast<const uint2*>(scale + batch_idx * scale_row_stride);
  uint2* out_row = reinterpret_cast<uint2*>(out + row * kHidden);

#pragma unroll 4
  for (int c = 0; c < kChunks; ++c) {
    const int idx = c * 32 + lane;
    const uint2 raw = row_buf[idx];
    const uint2 wraw = __ldg(w_vec + idx);
    const uint2 sraw = __ldg(s_vec + idx);

    const __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const __nv_bfloat162 w01 = *reinterpret_cast<const __nv_bfloat162*>(&wraw.x);
    const __nv_bfloat162 w23 = *reinterpret_cast<const __nv_bfloat162*>(&wraw.y);
    const __nv_bfloat162 s01 = *reinterpret_cast<const __nv_bfloat162*>(&sraw.x);
    const __nv_bfloat162 s23 = *reinterpret_cast<const __nv_bfloat162*>(&sraw.y);

    auto apply_elem = [rstd](__nv_bfloat16 xv, __nv_bfloat16 wv, __nv_bfloat16 sv) -> __nv_bfloat16 {
      const float n = round_bf16_f32(__fmul_rn(bf16_to_f32(xv), rstd));
      const float nw = round_bf16_f32(__fmul_rn(n, bf16_to_f32(wv)));
      return f32_to_bf16(__fmul_rn(nw, bf16_to_f32(sv)));
    };

    const __nv_bfloat162 o01 = __halves2bfloat162(apply_elem(b01.x, w01.x, s01.x), apply_elem(b01.y, w01.y, s01.y));
    const __nv_bfloat162 o23 = __halves2bfloat162(apply_elem(b23.x, w23.x, s23.x), apply_elem(b23.y, w23.y, s23.y));

    uint2 out_val;
    out_val.x = *reinterpret_cast<const uint32_t*>(&o01);
    out_val.y = *reinterpret_cast<const uint32_t*>(&o23);
    out_row[idx] = out_val;
  }
}

// ============================================================================
// Kernel 4: Shared-memory-staged Bit-exact Fused Transition (ZERO tanhf SFU!)
//   x_new = residual + MingRMSNorm(update, w1) * gate
//   [optional kDoNextNorm]:
//   next_in = MingRMSNorm(x_new, w2) * scale
// ============================================================================
template <int kHidden, bool kDoNextNorm>
__global__ void __launch_bounds__(kThreads) ming_rmsnorm_res_norm_scale_kernel(
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ w1,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ w2,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ residual_out,
    __nv_bfloat16* __restrict__ normed_out,
    int64_t total_rows,
    int64_t seq_len,
    int64_t gate_row_stride,
    int64_t scale_row_stride,
    float eps) {
  static_assert(kHidden % 128 == 0);
  constexpr int kChunks = kHidden / 128;

  __shared__ uint2 smem[kWarpsPerBlock][kChunks * 32];

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp_id;
  if (row >= total_rows) return;

  const uint2* u_row = reinterpret_cast<const uint2*>(update + row * kHidden);
  uint2* row_buf = smem[warp_id];

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll 4
  for (int c = 0; c < kChunks; ++c) {
    const int idx = c * 32 + lane;
    const uint2 raw = u_row[idx];
    row_buf[idx] = raw;
    const __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const float v0 = bf16_to_f32(b01.x);
    const float v1 = bf16_to_f32(b01.y);
    const float v2 = bf16_to_f32(b23.x);
    const float v3 = bf16_to_f32(b23.y);
    acc0 = __fadd_rn(acc0, __fmul_rn(v0, v0));
    acc1 = __fadd_rn(acc1, __fmul_rn(v1, v1));
    acc2 = __fadd_rn(acc2, __fmul_rn(v2, v2));
    acc3 = __fadd_rn(acc3, __fmul_rn(v3, v3));
  }

  float sum1 = __fadd_rn(__fadd_rn(__fadd_rn(acc0, acc1), acc2), acc3);
  sum1 = aten_warp_reduce_sum(sum1);
  const float mean1 = __fmul_rn(sum1, 1.0f / static_cast<float>(kHidden));
  float rstd1 = rsqrtf(__fadd_rn(mean1, eps));
  rstd1 = __shfl_sync(0xffffffffu, rstd1, 0);

  const int64_t batch_idx = row / seq_len;
  const uint2* res_row = reinterpret_cast<const uint2*>(residual + row * kHidden);
  const uint2* w1_vec = reinterpret_cast<const uint2*>(w1);
  const uint2* g_vec = reinterpret_cast<const uint2*>(gate + batch_idx * gate_row_stride);
  uint2* res_out_row = reinterpret_cast<uint2*>(residual_out + row * kHidden);

  float acc2_0 = 0.0f, acc2_1 = 0.0f, acc2_2 = 0.0f, acc2_3 = 0.0f;
#pragma unroll 4
  for (int c = 0; c < kChunks; ++c) {
    const int idx = c * 32 + lane;
    const uint2 uraw = row_buf[idx];
    const uint2 rraw = res_row[idx];
    const uint2 wraw = __ldg(w1_vec + idx);
    const uint2 graw = __ldg(g_vec + idx);

    const __nv_bfloat162 u01 = *reinterpret_cast<const __nv_bfloat162*>(&uraw.x);
    const __nv_bfloat162 u23 = *reinterpret_cast<const __nv_bfloat162*>(&uraw.y);
    const __nv_bfloat162 r01 = *reinterpret_cast<const __nv_bfloat162*>(&rraw.x);
    const __nv_bfloat162 r23 = *reinterpret_cast<const __nv_bfloat162*>(&rraw.y);
    const __nv_bfloat162 w01 = *reinterpret_cast<const __nv_bfloat162*>(&wraw.x);
    const __nv_bfloat162 w23 = *reinterpret_cast<const __nv_bfloat162*>(&wraw.y);
    const __nv_bfloat162 g01 = *reinterpret_cast<const __nv_bfloat162*>(&graw.x);
    const __nv_bfloat162 g23 = *reinterpret_cast<const __nv_bfloat162*>(&graw.y);

    auto res_elem = [rstd1](__nv_bfloat16 uv, __nv_bfloat16 wv, __nv_bfloat16 gv, __nv_bfloat16 rv) -> __nv_bfloat16 {
      const float n = round_bf16_f32(__fmul_rn(bf16_to_f32(uv), rstd1));
      const float nw = round_bf16_f32(__fmul_rn(n, bf16_to_f32(wv)));
      const float scaled = round_bf16_f32(__fmul_rn(nw, bf16_to_f32(gv)));
      return f32_to_bf16(__fadd_rn(bf16_to_f32(rv), scaled));
    };

    const __nv_bfloat16 xn0 = res_elem(u01.x, w01.x, g01.x, r01.x);
    const __nv_bfloat16 xn1 = res_elem(u01.y, w01.y, g01.y, r01.y);
    const __nv_bfloat16 xn2 = res_elem(u23.x, w23.x, g23.x, r23.x);
    const __nv_bfloat16 xn3 = res_elem(u23.y, w23.y, g23.y, r23.y);

    const __nv_bfloat162 xn01 = __halves2bfloat162(xn0, xn1);
    const __nv_bfloat162 xn23 = __halves2bfloat162(xn2, xn3);
    uint2 xn_pack;
    xn_pack.x = *reinterpret_cast<const uint32_t*>(&xn01);
    xn_pack.y = *reinterpret_cast<const uint32_t*>(&xn23);
    res_out_row[idx] = xn_pack;

    if constexpr (kDoNextNorm) {
      row_buf[idx] = xn_pack;
      const float f0 = bf16_to_f32(xn0);
      const float f1 = bf16_to_f32(xn1);
      const float f2 = bf16_to_f32(xn2);
      const float f3 = bf16_to_f32(xn3);
      acc2_0 = __fadd_rn(acc2_0, __fmul_rn(f0, f0));
      acc2_1 = __fadd_rn(acc2_1, __fmul_rn(f1, f1));
      acc2_2 = __fadd_rn(acc2_2, __fmul_rn(f2, f2));
      acc2_3 = __fadd_rn(acc2_3, __fmul_rn(f3, f3));
    }
  }

  if constexpr (!kDoNextNorm) return;

  float sum2 = __fadd_rn(__fadd_rn(__fadd_rn(acc2_0, acc2_1), acc2_2), acc2_3);
  sum2 = aten_warp_reduce_sum(sum2);
  const float mean2 = __fmul_rn(sum2, 1.0f / static_cast<float>(kHidden));
  float rstd2 = rsqrtf(__fadd_rn(mean2, eps));
  rstd2 = __shfl_sync(0xffffffffu, rstd2, 0);

  const uint2* w2_vec = reinterpret_cast<const uint2*>(w2);
  const uint2* s_vec = reinterpret_cast<const uint2*>(scale + batch_idx * scale_row_stride);
  uint2* norm_out_row = reinterpret_cast<uint2*>(normed_out + row * kHidden);

#pragma unroll 4
  for (int c = 0; c < kChunks; ++c) {
    const int idx = c * 32 + lane;
    const uint2 xnraw = row_buf[idx];
    const uint2 wraw = __ldg(w2_vec + idx);
    const uint2 sraw = __ldg(s_vec + idx);

    const __nv_bfloat162 x01 = *reinterpret_cast<const __nv_bfloat162*>(&xnraw.x);
    const __nv_bfloat162 x23 = *reinterpret_cast<const __nv_bfloat162*>(&xnraw.y);
    const __nv_bfloat162 w01 = *reinterpret_cast<const __nv_bfloat162*>(&wraw.x);
    const __nv_bfloat162 w23 = *reinterpret_cast<const __nv_bfloat162*>(&wraw.y);
    const __nv_bfloat162 s01 = *reinterpret_cast<const __nv_bfloat162*>(&sraw.x);
    const __nv_bfloat162 s23 = *reinterpret_cast<const __nv_bfloat162*>(&sraw.y);

    auto norm2_elem = [rstd2](__nv_bfloat16 xv, __nv_bfloat16 wv, __nv_bfloat16 sv) -> __nv_bfloat16 {
      const float n = round_bf16_f32(__fmul_rn(bf16_to_f32(xv), rstd2));
      const float nw = round_bf16_f32(__fmul_rn(n, bf16_to_f32(wv)));
      return f32_to_bf16(__fmul_rn(nw, bf16_to_f32(sv)));
    };

    const __nv_bfloat162 o01 = __halves2bfloat162(norm2_elem(x01.x, w01.x, s01.x), norm2_elem(x01.y, w01.y, s01.y));
    const __nv_bfloat162 o23 = __halves2bfloat162(norm2_elem(x23.x, w23.x, s23.x), norm2_elem(x23.y, w23.y, s23.y));

    uint2 out_val;
    out_val.x = *reinterpret_cast<const uint32_t*>(&o01);
    out_val.y = *reinterpret_cast<const uint32_t*>(&o23);
    norm_out_row[idx] = out_val;
  }
}

// ============================================================================
// TVM-FFI Host Wrappers
// ============================================================================
struct QkvQkNormRopeOp {
  static void run_no_pos(
      tvm::ffi::TensorView q_out,
      tvm::ffi::TensorView k_out,
      tvm::ffi::TensorView v_out,
      tvm::ffi::TensorView qkv,
      tvm::ffi::TensorView q_weight,
      tvm::ffi::TensorView k_weight,
      tvm::ffi::TensorView cos_sin_cache,
      double eps) {
    using namespace host;
    const int64_t batch = qkv.size(0);
    const int64_t seq = qkv.size(1);
    const int num_heads = static_cast<int>(q_out.size(2));
    const int64_t total_toks = batch * seq;
    if (total_toks == 0) return;

    const dim3 grid(static_cast<unsigned int>(total_toks), 3);
    const dim3 block(256);
    LaunchKernel(grid, block, qkv.device())(
        ming_qkv_qknorm_rope_kernel<false>,
        reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(q_weight.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(k_weight.data_ptr()),
        reinterpret_cast<const float*>(cos_sin_cache.data_ptr()),
        nullptr,
        reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(v_out.data_ptr()),
        num_heads,
        static_cast<int>(seq),
        static_cast<float>(eps));
  }

  static void run_with_pos(
      tvm::ffi::TensorView q_out,
      tvm::ffi::TensorView k_out,
      tvm::ffi::TensorView v_out,
      tvm::ffi::TensorView qkv,
      tvm::ffi::TensorView q_weight,
      tvm::ffi::TensorView k_weight,
      tvm::ffi::TensorView cos_sin_cache,
      tvm::ffi::TensorView positions,
      double eps) {
    using namespace host;
    const int64_t batch = qkv.size(0);
    const int64_t seq = qkv.size(1);
    const int num_heads = static_cast<int>(q_out.size(2));
    const int64_t total_toks = batch * seq;
    if (total_toks == 0) return;

    const dim3 grid(static_cast<unsigned int>(total_toks), 3);
    const dim3 block(256);
    LaunchKernel(grid, block, qkv.device())(
        ming_qkv_qknorm_rope_kernel<true>,
        reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(q_weight.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(k_weight.data_ptr()),
        reinterpret_cast<const float*>(cos_sin_cache.data_ptr()),
        reinterpret_cast<const int64_t*>(positions.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(v_out.data_ptr()),
        num_heads,
        static_cast<int>(seq),
        static_cast<float>(eps));
  }
};

template <int kHidden>
struct AdaLNPrepOp {
  static void run(tvm::ffi::TensorView out, tvm::ffi::TensorView in) {
    using namespace host;
    const int64_t batch = in.size(0);
    const int64_t total = batch * (4 * kHidden);
    if (total == 0) return;
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
    LaunchKernel(grid, block, in.device())(
        ming_adaln_prep_kernel<kHidden>,
        reinterpret_cast<const __nv_bfloat16*>(in.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        batch);
  }
};

template <int kHidden>
struct RmsNormScaleOp {
  static void
  run(tvm::ffi::TensorView out,
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView weight,
      tvm::ffi::TensorView scale,
      double eps) {
    using namespace host;
    const int64_t batch = x.size(0);
    const int64_t seq = x.size(1);
    const int64_t total_rows = batch * seq;
    if (total_rows == 0) return;

    const int64_t scale_stride = scale.stride(0);
    const dim3 grid(static_cast<unsigned int>((total_rows + kWarpsPerBlock - 1) / kWarpsPerBlock));
    const dim3 block(kThreads);
    LaunchKernel(grid, block, x.device())(
        ming_rmsnorm_scale_kernel<kHidden>,
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(scale.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        total_rows,
        seq,
        scale_stride,
        static_cast<float>(eps));
  }
};

template <int kHidden>
struct TransitionOp {
  static void run_fused(
      tvm::ffi::TensorView residual_out,
      tvm::ffi::TensorView normed_out,
      tvm::ffi::TensorView update,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView w1,
      tvm::ffi::TensorView gate,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView scale,
      double eps) {
    using namespace host;
    const int64_t batch = update.size(0);
    const int64_t seq = update.size(1);
    const int64_t total_rows = batch * seq;
    if (total_rows == 0) return;

    const int64_t gate_stride = gate.stride(0);
    const int64_t scale_stride = scale.stride(0);
    const dim3 grid(static_cast<unsigned int>((total_rows + kWarpsPerBlock - 1) / kWarpsPerBlock));
    const dim3 block(kThreads);
    LaunchKernel(grid, block, update.device())(
        ming_rmsnorm_res_norm_scale_kernel<kHidden, true>,
        reinterpret_cast<const __nv_bfloat16*>(update.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w1.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w2.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(scale.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(residual_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(normed_out.data_ptr()),
        total_rows,
        seq,
        gate_stride,
        scale_stride,
        static_cast<float>(eps));
  }

  static void run_residual_only(
      tvm::ffi::TensorView residual_out,
      tvm::ffi::TensorView update,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView w1,
      tvm::ffi::TensorView gate,
      double eps) {
    using namespace host;
    const int64_t batch = update.size(0);
    const int64_t seq = update.size(1);
    const int64_t total_rows = batch * seq;
    if (total_rows == 0) return;

    const int64_t gate_stride = gate.stride(0);
    const dim3 grid(static_cast<unsigned int>((total_rows + kWarpsPerBlock - 1) / kWarpsPerBlock));
    const dim3 block(kThreads);
    LaunchKernel(grid, block, update.device())(
        ming_rmsnorm_res_norm_scale_kernel<kHidden, false>,
        reinterpret_cast<const __nv_bfloat16*>(update.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w1.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()),
        nullptr,
        nullptr,
        reinterpret_cast<__nv_bfloat16*>(residual_out.data_ptr()),
        nullptr,
        total_rows,
        seq,
        gate_stride,
        0,
        static_cast<float>(eps));
  }
};

}  // namespace ming_hopper

}  // namespace sglang
