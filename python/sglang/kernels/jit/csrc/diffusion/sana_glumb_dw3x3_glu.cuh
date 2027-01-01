// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace sglang::sana_glumb {

// Single-SFU-instruction SiLU on SM75+:
// silu(x) = x / (1 + exp(-x)) = 0.5*x + 0.5*x*tanh(0.5*x) -> 1 MUFU.TANH instead of EX2 + RCP.
__device__ __forceinline__ float silu_fast(float x) {
  float half_x = 0.5f * x;
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(half_x));
  return fmaf(half_x, t, half_x);
}

// Specialized zero-copy CNHW ([2*C_mid, B, 32, 32] -> [C_mid, B, 32, 32]) fused kernel:
//   Bias + SiLU -> 3x3 Depthwise Conv (pad=1, bias) -> GLU (val * SiLU(gate)).
// 1 CTA (128 threads) handles 1 (c, b) channel plane (1024 bf16 = 128 uint4 -> 1 uint4/thread).
// Padded SMEM stride 35 (35 == 3 mod 32) avoids warp bank conflicts across row/col8 lanes.
__global__ void __launch_bounds__(128, 12) sana_cnhw_32x32_bias_silu_dw3x3_glu_kernel(
    const __nv_bfloat16* __restrict__ x,      // [2*C_mid, B, 32, 32]
    const __nv_bfloat16* __restrict__ b_inv,  // [2*C_mid] or nullptr
    const __nv_bfloat16* __restrict__ w_dw,   // [2*C_mid, 9]
    const __nv_bfloat16* __restrict__ b_dw,   // [2*C_mid]
    __nv_bfloat16* __restrict__ out,          // [C_mid, B, 32, 32]
    int B,
    int C_mid) {
  const int c = blockIdx.x;
  const int b = blockIdx.y;
  const int tid = threadIdx.x;  // 0..127
  const int row = tid >> 2;
  const int col8 = (tid & 3) << 3;

  constexpr int PLANE = 32 * 32;
  const int64_t off_v = (static_cast<int64_t>(c) * B + b) * PLANE;
  const int64_t off_g = (static_cast<int64_t>(c + C_mid) * B + b) * PLANE;
  const int64_t off_o = off_v;

  const uint4 raw_v = __ldg(reinterpret_cast<const uint4*>(x + off_v) + tid);
  const uint4 raw_g = __ldg(reinterpret_cast<const uint4*>(x + off_g) + tid);

  const float bv_inv = b_inv ? __bfloat162float(__ldg(b_inv + c)) : 0.0f;
  const float bg_inv = b_inv ? __bfloat162float(__ldg(b_inv + c + C_mid)) : 0.0f;

  __shared__ float sv[34][35];
  __shared__ float sg[34][35];

  if (tid < 34) {
    sv[0][tid] = 0.0f;
    sv[33][tid] = 0.0f;
    sg[0][tid] = 0.0f;
    sg[33][tid] = 0.0f;
  }
  if (tid < 32) {
    sv[tid + 1][0] = 0.0f;
    sv[tid + 1][33] = 0.0f;
    sg[tid + 1][0] = 0.0f;
    sg[tid + 1][33] = 0.0f;
  }

  const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&raw_v);
  const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&raw_g);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 vf = __bfloat1622float2(v2[i]);
    float2 gf = __bfloat1622float2(g2[i]);
    sv[row + 1][col8 + 2 * i + 1] = silu_fast(vf.x + bv_inv);
    sv[row + 1][col8 + 2 * i + 2] = silu_fast(vf.y + bv_inv);
    sg[row + 1][col8 + 2 * i + 1] = silu_fast(gf.x + bg_inv);
    sg[row + 1][col8 + 2 * i + 2] = silu_fast(gf.y + bg_inv);
  }

  __syncthreads();

  float av[8];
  {
    const __nv_bfloat16* pw = w_dw + static_cast<int64_t>(c) * 9;
    float w0 = __bfloat162float(__ldg(pw + 0));
    float w1 = __bfloat162float(__ldg(pw + 1));
    float w2 = __bfloat162float(__ldg(pw + 2));
    float w3 = __bfloat162float(__ldg(pw + 3));
    float w4 = __bfloat162float(__ldg(pw + 4));
    float w5 = __bfloat162float(__ldg(pw + 5));
    float w6 = __bfloat162float(__ldg(pw + 6));
    float w7 = __bfloat162float(__ldg(pw + 7));
    float w8 = __bfloat162float(__ldg(pw + 8));
    const float bdw = __bfloat162float(__ldg(b_dw + c));
    float p0 = sv[row][col8], p1 = sv[row][col8 + 1];
    float m0 = sv[row + 1][col8], m1 = sv[row + 1][col8 + 1];
    float n0 = sv[row + 2][col8], n1 = sv[row + 2][col8 + 1];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float p2 = sv[row][col8 + i + 2];
      float m2 = sv[row + 1][col8 + i + 2];
      float n2 = sv[row + 2][col8 + i + 2];
      float acc = bdw;
      acc = fmaf(p0, w0, acc);
      acc = fmaf(p1, w1, acc);
      acc = fmaf(p2, w2, acc);
      acc = fmaf(m0, w3, acc);
      acc = fmaf(m1, w4, acc);
      acc = fmaf(m2, w5, acc);
      acc = fmaf(n0, w6, acc);
      acc = fmaf(n1, w7, acc);
      acc = fmaf(n2, w8, acc);
      av[i] = acc;
      p0 = p1;
      p1 = p2;
      m0 = m1;
      m1 = m2;
      n0 = n1;
      n1 = n2;
    }
  }

  uint4 out_pack;
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_pack);
  {
    const __nv_bfloat16* pw = w_dw + static_cast<int64_t>(c + C_mid) * 9;
    float w0 = __bfloat162float(__ldg(pw + 0));
    float w1 = __bfloat162float(__ldg(pw + 1));
    float w2 = __bfloat162float(__ldg(pw + 2));
    float w3 = __bfloat162float(__ldg(pw + 3));
    float w4 = __bfloat162float(__ldg(pw + 4));
    float w5 = __bfloat162float(__ldg(pw + 5));
    float w6 = __bfloat162float(__ldg(pw + 6));
    float w7 = __bfloat162float(__ldg(pw + 7));
    float w8 = __bfloat162float(__ldg(pw + 8));
    const float bdw = __bfloat162float(__ldg(b_dw + c + C_mid));
    float p0 = sg[row][col8], p1 = sg[row][col8 + 1];
    float m0 = sg[row + 1][col8], m1 = sg[row + 1][col8 + 1];
    float n0 = sg[row + 2][col8], n1 = sg[row + 2][col8 + 1];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float p2 = sg[row][col8 + 2 * i + 2];
      float m2 = sg[row + 1][col8 + 2 * i + 2];
      float n2 = sg[row + 2][col8 + 2 * i + 2];
      float ag0 = bdw;
      ag0 = fmaf(p0, w0, ag0);
      ag0 = fmaf(p1, w1, ag0);
      ag0 = fmaf(p2, w2, ag0);
      ag0 = fmaf(m0, w3, ag0);
      ag0 = fmaf(m1, w4, ag0);
      ag0 = fmaf(m2, w5, ag0);
      ag0 = fmaf(n0, w6, ag0);
      ag0 = fmaf(n1, w7, ag0);
      ag0 = fmaf(n2, w8, ag0);
      p0 = p1;
      p1 = p2;
      m0 = m1;
      m1 = m2;
      n0 = n1;
      n1 = n2;

      p2 = sg[row][col8 + 2 * i + 3];
      m2 = sg[row + 1][col8 + 2 * i + 3];
      n2 = sg[row + 2][col8 + 2 * i + 3];
      float ag1 = bdw;
      ag1 = fmaf(p0, w0, ag1);
      ag1 = fmaf(p1, w1, ag1);
      ag1 = fmaf(p2, w2, ag1);
      ag1 = fmaf(m0, w3, ag1);
      ag1 = fmaf(m1, w4, ag1);
      ag1 = fmaf(m2, w5, ag1);
      ag1 = fmaf(n0, w6, ag1);
      ag1 = fmaf(n1, w7, ag1);
      ag1 = fmaf(n2, w8, ag1);
      p0 = p1;
      p1 = p2;
      m0 = m1;
      m1 = m2;
      n0 = n1;
      n1 = n2;

      o2[i] = __floats2bfloat162_rn(av[2 * i] * silu_fast(ag0), av[2 * i + 1] * silu_fast(ag1));
    }
  }

  reinterpret_cast<uint4*>(out + off_o)[tid] = out_pack;
}

// Specialized W=64 (e.g. 2048x2048 SANA) 32x64 tiled CNHW kernel (256 threads = 1 uint4/thread).
__global__ void __launch_bounds__(256, 8) sana_cnhw_w64_bias_silu_dw3x3_glu_kernel(
    const __nv_bfloat16* __restrict__ x,      // [2*C_mid, B, H, 64]
    const __nv_bfloat16* __restrict__ b_inv,  // [2*C_mid] or nullptr
    const __nv_bfloat16* __restrict__ w_dw,   // [2*C_mid, 9]
    const __nv_bfloat16* __restrict__ b_dw,   // [2*C_mid]
    __nv_bfloat16* __restrict__ out,          // [C_mid, B, H, 64]
    int B,
    int H,
    int C_mid) {
  const int tile_h = blockIdx.x;
  const int c = blockIdx.y;
  const int b = blockIdx.z;
  const int tid = threadIdx.x;
  const int h0 = tile_h * 32;

  const int64_t plane = static_cast<int64_t>(H) * 64;
  const __nv_bfloat16* xv = x + (static_cast<int64_t>(c) * B + b) * plane;
  const __nv_bfloat16* xg = x + (static_cast<int64_t>(c + C_mid) * B + b) * plane;
  __nv_bfloat16* yo = out + (static_cast<int64_t>(c) * B + b) * plane;

  const float bv_inv = b_inv ? __bfloat162float(__ldg(b_inv + c)) : 0.0f;
  const float bg_inv = b_inv ? __bfloat162float(__ldg(b_inv + c + C_mid)) : 0.0f;

  __shared__ float sv[34][67];
  __shared__ float sg[34][67];

  if (tid < 34) {
    sv[tid][0] = 0.0f;
    sv[tid][65] = 0.0f;
    sg[tid][0] = 0.0f;
    sg[tid][65] = 0.0f;
  }

  {
    const int lr = tid >> 3;
    const int vc = tid & 7;
    const int gr = h0 + lr;
    const int col8 = vc << 3;
    if (gr < H) {
      const uint4 raw_v = __ldg(reinterpret_cast<const uint4*>(xv + static_cast<int64_t>(gr) * 64) + vc);
      const uint4 raw_g = __ldg(reinterpret_cast<const uint4*>(xg + static_cast<int64_t>(gr) * 64) + vc);
      const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&raw_v);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&raw_g);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 vf = __bfloat1622float2(v2[i]);
        float2 gf = __bfloat1622float2(g2[i]);
        sv[lr + 1][col8 + 2 * i + 1] = silu_fast(vf.x + bv_inv);
        sv[lr + 1][col8 + 2 * i + 2] = silu_fast(vf.y + bv_inv);
        sg[lr + 1][col8 + 2 * i + 1] = silu_fast(gf.x + bg_inv);
        sg[lr + 1][col8 + 2 * i + 2] = silu_fast(gf.y + bg_inv);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sv[lr + 1][col8 + i + 1] = 0.0f;
        sg[lr + 1][col8 + i + 1] = 0.0f;
      }
    }
  }
  if (tid < 16) {
    const int is_bot = tid >> 3;
    const int vc = tid & 7;
    const int sr = is_bot ? 33 : 0;
    const int gr = is_bot ? (h0 + 32) : (h0 - 1);
    const int col8 = vc << 3;
    if (gr >= 0 && gr < H) {
      const uint4 raw_v = __ldg(reinterpret_cast<const uint4*>(xv + static_cast<int64_t>(gr) * 64) + vc);
      const uint4 raw_g = __ldg(reinterpret_cast<const uint4*>(xg + static_cast<int64_t>(gr) * 64) + vc);
      const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&raw_v);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&raw_g);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 vf = __bfloat1622float2(v2[i]);
        float2 gf = __bfloat1622float2(g2[i]);
        sv[sr][col8 + 2 * i + 1] = silu_fast(vf.x + bv_inv);
        sv[sr][col8 + 2 * i + 2] = silu_fast(vf.y + bv_inv);
        sg[sr][col8 + 2 * i + 1] = silu_fast(gf.x + bg_inv);
        sg[sr][col8 + 2 * i + 2] = silu_fast(gf.y + bg_inv);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sv[sr][col8 + i + 1] = 0.0f;
        sg[sr][col8 + i + 1] = 0.0f;
      }
    }
  }

  __syncthreads();

  const int lr = tid >> 3;
  const int vc = tid & 7;
  const int gr = h0 + lr;
  if (gr >= H) return;
  const int col8 = vc << 3;

  float av[8];
  {
    const __nv_bfloat16* pw = w_dw + static_cast<int64_t>(c) * 9;
    float w0 = __bfloat162float(__ldg(pw + 0));
    float w1 = __bfloat162float(__ldg(pw + 1));
    float w2 = __bfloat162float(__ldg(pw + 2));
    float w3 = __bfloat162float(__ldg(pw + 3));
    float w4 = __bfloat162float(__ldg(pw + 4));
    float w5 = __bfloat162float(__ldg(pw + 5));
    float w6 = __bfloat162float(__ldg(pw + 6));
    float w7 = __bfloat162float(__ldg(pw + 7));
    float w8 = __bfloat162float(__ldg(pw + 8));
    const float bdw = __bfloat162float(__ldg(b_dw + c));
    float p0 = sv[lr][col8], p1 = sv[lr][col8 + 1];
    float m0 = sv[lr + 1][col8], m1 = sv[lr + 1][col8 + 1];
    float n0 = sv[lr + 2][col8], n1 = sv[lr + 2][col8 + 1];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float p2 = sv[lr][col8 + i + 2];
      float m2 = sv[lr + 1][col8 + i + 2];
      float n2 = sv[lr + 2][col8 + i + 2];
      float acc = bdw;
      acc = fmaf(p0, w0, acc);
      acc = fmaf(p1, w1, acc);
      acc = fmaf(p2, w2, acc);
      acc = fmaf(m0, w3, acc);
      acc = fmaf(m1, w4, acc);
      acc = fmaf(m2, w5, acc);
      acc = fmaf(n0, w6, acc);
      acc = fmaf(n1, w7, acc);
      acc = fmaf(n2, w8, acc);
      av[i] = acc;
      p0 = p1;
      p1 = p2;
      m0 = m1;
      m1 = m2;
      n0 = n1;
      n1 = n2;
    }
  }

  uint4 out_pack;
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_pack);
  {
    const __nv_bfloat16* pw = w_dw + static_cast<int64_t>(c + C_mid) * 9;
    float w0 = __bfloat162float(__ldg(pw + 0));
    float w1 = __bfloat162float(__ldg(pw + 1));
    float w2 = __bfloat162float(__ldg(pw + 2));
    float w3 = __bfloat162float(__ldg(pw + 3));
    float w4 = __bfloat162float(__ldg(pw + 4));
    float w5 = __bfloat162float(__ldg(pw + 5));
    float w6 = __bfloat162float(__ldg(pw + 6));
    float w7 = __bfloat162float(__ldg(pw + 7));
    float w8 = __bfloat162float(__ldg(pw + 8));
    const float bdw = __bfloat162float(__ldg(b_dw + c + C_mid));
    float p0 = sg[lr][col8], p1 = sg[lr][col8 + 1];
    float m0 = sg[lr + 1][col8], m1 = sg[lr + 1][col8 + 1];
    float n0 = sg[lr + 2][col8], n1 = sg[lr + 2][col8 + 1];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float p2 = sg[lr][col8 + 2 * i + 2];
      float m2 = sg[lr + 1][col8 + 2 * i + 2];
      float n2 = sg[lr + 2][col8 + 2 * i + 2];
      float ag0 = bdw;
      ag0 = fmaf(p0, w0, ag0);
      ag0 = fmaf(p1, w1, ag0);
      ag0 = fmaf(p2, w2, ag0);
      ag0 = fmaf(m0, w3, ag0);
      ag0 = fmaf(m1, w4, ag0);
      ag0 = fmaf(m2, w5, ag0);
      ag0 = fmaf(n0, w6, ag0);
      ag0 = fmaf(n1, w7, ag0);
      ag0 = fmaf(n2, w8, ag0);
      p0 = p1;
      p1 = p2;
      m0 = m1;
      m1 = m2;
      n0 = n1;
      n1 = n2;

      p2 = sg[lr][col8 + 2 * i + 3];
      m2 = sg[lr + 1][col8 + 2 * i + 3];
      n2 = sg[lr + 2][col8 + 2 * i + 3];
      float ag1 = bdw;
      ag1 = fmaf(p0, w0, ag1);
      ag1 = fmaf(p1, w1, ag1);
      ag1 = fmaf(p2, w2, ag1);
      ag1 = fmaf(m0, w3, ag1);
      ag1 = fmaf(m1, w4, ag1);
      ag1 = fmaf(m2, w5, ag1);
      ag1 = fmaf(n0, w6, ag1);
      ag1 = fmaf(n1, w7, ag1);
      ag1 = fmaf(n2, w8, ag1);
      p0 = p1;
      p1 = p2;
      m0 = m1;
      m1 = m2;
      n0 = n1;
      n1 = n2;

      o2[i] = __floats2bfloat162_rn(av[2 * i] * silu_fast(ag0), av[2 * i + 1] * silu_fast(ag1));
    }
  }

  reinterpret_cast<uint4*>(yo + static_cast<int64_t>(gr) * 64)[vc] = out_pack;
}

// General 16x16 SMEM-tiled CNHW kernel supporting ANY (H >= 1, W >= 1, B >= 1, C_mid >= 1).
__global__ void __launch_bounds__(256) sana_cnhw_general_bias_silu_dw3x3_glu_kernel(
    const __nv_bfloat16* __restrict__ x,      // [2*C_mid, B, H, W]
    const __nv_bfloat16* __restrict__ b_inv,  // [2*C_mid] or nullptr
    const __nv_bfloat16* __restrict__ w_dw,   // [2*C_mid, 9]
    const __nv_bfloat16* __restrict__ b_dw,   // [2*C_mid]
    __nv_bfloat16* __restrict__ out,          // [C_mid, B, H, W]
    int B,
    int H,
    int W,
    int C_mid) {
  const int n_wtiles = (W + 15) >> 4;
  const int tile_idx = blockIdx.x;
  const int th = tile_idx / n_wtiles;
  const int tw = tile_idx - th * n_wtiles;
  const int c = blockIdx.y;
  const int b = blockIdx.z;

  const int h0 = th * 16;
  const int w0 = tw * 16;
  const int tid = threadIdx.x;

  const int64_t plane = static_cast<int64_t>(H) * W;
  const __nv_bfloat16* xv = x + (static_cast<int64_t>(c) * B + b) * plane;
  const __nv_bfloat16* xg = x + (static_cast<int64_t>(c + C_mid) * B + b) * plane;
  __nv_bfloat16* yo = out + (static_cast<int64_t>(c) * B + b) * plane;

  const float bv_inv = b_inv ? __bfloat162float(__ldg(b_inv + c)) : 0.0f;
  const float bg_inv = b_inv ? __bfloat162float(__ldg(b_inv + c + C_mid)) : 0.0f;

  __shared__ float sv[18][19];
  __shared__ float sg[18][19];

  // Load 18x18 = 324 halo pixels with 256 threads
  for (int idx = tid; idx < 324; idx += 256) {
    const int sh = idx / 18;
    const int sw = idx - sh * 18;
    const int gh = h0 + sh - 1;
    const int gw = w0 + sw - 1;
    if (gh >= 0 && gh < H && gw >= 0 && gw < W) {
      const int64_t off = static_cast<int64_t>(gh) * W + gw;
      sv[sh][sw] = silu_fast(__bfloat162float(__ldg(xv + off)) + bv_inv);
      sg[sh][sw] = silu_fast(__bfloat162float(__ldg(xg + off)) + bg_inv);
    } else {
      sv[sh][sw] = 0.0f;
      sg[sh][sw] = 0.0f;
    }
  }

  __syncthreads();

  const int lh = tid >> 4;
  const int lw = tid & 15;
  const int gh = h0 + lh;
  const int gw = w0 + lw;
  if (gh >= H || gw >= W) return;

  const __nv_bfloat16* pwv = w_dw + static_cast<int64_t>(c) * 9;
  const __nv_bfloat16* pwg = w_dw + static_cast<int64_t>(c + C_mid) * 9;
  float av = __bfloat162float(__ldg(b_dw + c));
  float ag = __bfloat162float(__ldg(b_dw + c + C_mid));
#pragma unroll
  for (int kh = 0; kh < 3; ++kh) {
#pragma unroll
    for (int kw = 0; kw < 3; ++kw) {
      const int k = kh * 3 + kw;
      av = fmaf(sv[lh + kh][lw + kw], __bfloat162float(__ldg(pwv + k)), av);
      ag = fmaf(sg[lh + kh][lw + kw], __bfloat162float(__ldg(pwg + k)), ag);
    }
  }

  yo[static_cast<int64_t>(gh) * W + gw] = __float2bfloat16_rn(av * silu_fast(ag));
}

void sana_cnhw_bias_silu_dw3x3_glu_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView b_inv,
    tvm::ffi::TensorView w_dw,
    tvm::ffi::TensorView b_dw,
    tvm::ffi::TensorView out,
    int B,
    int H,
    int W) {
  const int C_mid = static_cast<int>(out.shape()[0]);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, x.device().device_id));
  const __nv_bfloat16* b_inv_ptr =
      (b_inv.size(0) > 0) ? reinterpret_cast<const __nv_bfloat16*>(b_inv.data_ptr()) : nullptr;

  if (H == 32 && W == 32) {
    const dim3 grid(C_mid, B);
    sana_cnhw_32x32_bias_silu_dw3x3_glu_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        b_inv_ptr,
        reinterpret_cast<const __nv_bfloat16*>(w_dw.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(b_dw.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        B,
        C_mid);
  } else if (W == 64) {
    const dim3 grid((H + 31) / 32, C_mid, B);
    sana_cnhw_w64_bias_silu_dw3x3_glu_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        b_inv_ptr,
        reinterpret_cast<const __nv_bfloat16*>(w_dw.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(b_dw.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        B,
        H,
        C_mid);
  } else {
    const int n_tiles = ((H + 15) / 16) * ((W + 15) / 16);
    const dim3 grid(n_tiles, C_mid, B);
    sana_cnhw_general_bias_silu_dw3x3_glu_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        b_inv_ptr,
        reinterpret_cast<const __nv_bfloat16*>(w_dw.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(b_dw.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        B,
        H,
        W,
        C_mid);
  }
}

}  // namespace sglang::sana_glumb
