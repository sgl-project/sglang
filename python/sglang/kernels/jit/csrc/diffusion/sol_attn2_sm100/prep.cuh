// SPDX-License-Identifier: Apache-2.0
// Adapted from NVlabs/Sana (techniques/sparse_backends/sol_attn2/sm103/core.cu,
// commit 03bd0029455e1295cd9055352c7ea67bc2adfb9d), adding SM100a (B200)
// support, 4-warp Q packing, and dead workspace elimination.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace sglang::sol_attn2_sm100::detail {

// Work on adjacent FP32 channels after the first Walsh butterfly.
__device__ __forceinline__ void prep_butter(float& ax, float& ay, float& bx, float& by) {
  asm("{ .reg .b64 a,b,s,d;"
      " mov.b64 a,{%4,%5}; mov.b64 b,{%6,%7};"
      " add.rn.ftz.f32x2 s,a,b; sub.rn.ftz.f32x2 d,a,b;"
      " mov.b64 {%0,%1},s; mov.b64 {%2,%3},d; }"
      : "=f"(ax), "=f"(ay), "=f"(bx), "=f"(by)
      : "f"(ax), "f"(ay), "f"(bx), "f"(by));
}

template <int kStride>
__device__ __forceinline__ void prep_local(float x[32]) {
#pragma unroll
  for (int base = 0; base < 32; base += 2 * kStride) {
#pragma unroll
    for (int k = 0; k < kStride; k += 2) {
      const int i = base + k;
      prep_butter(x[i], x[i + 1], x[i + kStride], x[i + kStride + 1]);
    }
  }
}

__device__ __forceinline__ float2 prep_rescale(float2 in) {
  float2 out;
  asm("{ .reg .b64 x,s,r; mov.b64 x,{%2,%3}; mov.b64 s,{%4,%4};"
      " mul.rn.ftz.f32x2 r,x,s; mov.b64 {%0,%1},r; }"
      : "=f"(out.x), "=f"(out.y)
      : "f"(in.x), "f"(in.y), "f"(0.7071067811865475f));
  return out;
}

template <int kStride>
__device__ __forceinline__ void prep_split_exchange(float2& own, float2& send, float sign) {
  const float a = __shfl_xor_sync(0xffffffffu, send.x, kStride);
  const float b = __shfl_xor_sync(0xffffffffu, send.y, kStride);
  asm("{ .reg .b64 u,v,p,q,s,t; mov.b64 u,{%4,%5}; mov.b64 v,{%6,%7};"
      " mov.b64 s,{%8,%8}; mov.b64 t,{%9,%9};"
      " fma.rn.ftz.f32x2 p,u,s,v; fma.rn.ftz.f32x2 q,v,t,u;"
      " mov.b64 {%0,%1},p; mov.b64 {%2,%3},q; }"
      : "=f"(own.x), "=f"(own.y), "=f"(send.x), "=f"(send.y)
      : "f"(own.x), "f"(own.y), "f"(a), "f"(b), "f"(sign), "f"(-sign));
}

__device__ __forceinline__ void prep_split_h1(float x[32], float ws1, float ws2, float row_sign) {
#pragma unroll
  for (int i = 0; i < 32; i += 2) {
    const float a = x[i];
    const float b = x[i + 1];
    x[i] = a + b;
    x[i + 1] = a - b;
  }
  prep_local<2>(x);
  prep_local<4>(x);
  prep_local<8>(x);
  // Each lane retains the half matching its XOR-3 peer.
#pragma unroll
  for (int i = 0; i < 16; i += 2) {
    asm("{ .reg .b64 a,b,s,t,p,n; mov.b64 a,{%4,%5}; mov.b64 b,{%6,%7};"
        " mov.b64 s,{%8,%8}; mov.b64 t,{%9,%9};"
        " fma.rn.ftz.f32x2 p,b,s,a; fma.rn.ftz.f32x2 n,b,t,a;"
        " mov.b64 {%0,%1},p; mov.b64 {%2,%3},n; }"
        : "=f"(x[i]), "=f"(x[i + 1]), "=f"(x[i + 16]), "=f"(x[i + 17])
        : "f"(x[i]), "f"(x[i + 1]), "f"(x[i + 16]), "f"(x[i + 17]), "f"(row_sign), "f"(-row_sign));
  }
#pragma unroll
  for (int i = 0; i < 16; i += 2) {
    float2 own = make_float2(x[i], x[i + 1]);
    float2 send = make_float2(x[i + 16], x[i + 17]);
    prep_split_exchange<1>(own, send, ws1);
    prep_split_exchange<3>(own, send, ws2);
    own = prep_rescale(own);
    send = prep_rescale(send);
    x[i] = own.x;
    x[i + 1] = own.y;
    x[i + 16] = send.x;
    x[i + 17] = send.y;
  }
}

// Local channel groups are (2*j + part16) and its XOR-4 peer.
__device__ __forceinline__ uint32_t
prep_split_store(uint8_t* data, int r, int j, int part16, uint4 packed, uint8_t s0, uint8_t s1) {
  const int dst = (r >> 3) * 512 + j * 128 + (r & 7) * 16 + part16 * 8;
  *reinterpret_cast<uint2*>(data + dst) = make_uint2(packed.x, packed.y);
  *reinterpret_cast<uint2*>(data + (dst ^ 256)) = make_uint2(packed.z, packed.w);
  const uint32_t t = static_cast<uint32_t>(s0) + 256u * static_cast<uint32_t>(s1);
  const uint32_t p = t + 65536u * __shfl_xor_sync(0xffffffffu, t, 1);
  const uint32_t other = __shfl_xor_sync(0xffffffffu, p, 2);
  return __byte_perm(p, other, part16 ? 0x7205u : 0x2750u);
}

__device__ __forceinline__ float ue4m3_dec(uint8_t b) {
  if (b == 0u) return 0.0f;
  if (b < 8u) return static_cast<float>(b) * (1.0f / 512.0f);
  return __uint_as_float(static_cast<uint32_t>(b + 960u) << 20);
}

__device__ __forceinline__ uint8_t ceil_ue4m3(float amax) {
  if (__builtin_expect(amax <= 0.0f, 0)) return 0u;
  const float s = amax * (1.0f / 7.0f);
  if (__builtin_expect(s > 0.015625f, 1)) {
    const uint32_t bits = __float_as_uint(fminf(s, 448.0f));
    const int b = static_cast<int>((bits + 0xFFFFFu) >> 20) - 960;
    return static_cast<uint8_t>(min(max(b, 8), 126));
  }
  const int m = static_cast<int>(s * 512.0f + 0.99999f);
  return static_cast<uint8_t>(min(max(m, 1), 8));
}

__device__ __forceinline__ float2 prep_products(float v, float a, float b) {
  float2 r;
  asm("{ .reg .b64 x,y,t; mov.b64 x,{%2,%2}; mov.b64 y,{%3,%4};"
      " mul.rn.ftz.f32x2 t,x,y; mov.b64 {%0,%1},t; }"
      : "=f"(r.x), "=f"(r.y)
      : "f"(v), "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float2 prep_errors(float2 q, float a, float b, float v, float2 sum) {
  float2 r;
  asm("{ .reg .b64 x,y,z,d,s,t; mov.b64 x,{%2,%3}; mov.b64 y,{%4,%5};"
      " mov.b64 z,{%6,%6}; mov.b64 s,{%7,%8};"
      " fma.rn.ftz.f32x2 d,x,y,z; fma.rn.ftz.f32x2 t,d,d,s; mov.b64 {%0,%1},t; }"
      : "=f"(r.x), "=f"(r.y)
      : "f"(q.x), "f"(q.y), "f"(-a), "f"(-b), "f"(v), "f"(sum.x), "f"(sum.y));
  return r;
}

__device__ __forceinline__ float4 prep_nearest_pair(float am, uint8_t& lo, uint8_t& hi) {
  const float step = fabsf(am) * (1.f / 7.f);
  const unsigned h = min(1086u, (__float_as_uint(step) + 0xfffffu) >> 20);
  float a;
  float b;
  if (__builtin_expect(h >= 969u, 1)) {
    hi = static_cast<uint8_t>(h - 960u);
    lo = static_cast<uint8_t>(h - 961u);
    a = __uint_as_float((h - 1u) << 20);
    b = __uint_as_float(h << 20);
  } else {
    hi = static_cast<uint8_t>(max(1, min(8, static_cast<int>(step * 512.f + 0.99999f))));
    lo = static_cast<uint8_t>(max(1, static_cast<int>(hi) - 1));
    a = static_cast<float>(lo) * (1.f / 512.f);
    b = static_cast<float>(hi) * (1.f / 512.f);
  }
  const float ra = __frcp_rn(a);
  const float rb = __frcp_rn(b);
  return make_float4(a, b, ra * (1.f / 512.f), rb * (1.f / 512.f));
}

// RNE steps of 2^-24 on [-7, 7] units, preserving the sign of zero.
__device__ __forceinline__ uint32_t prep_halfdigits(float2 v, float2& decoded) {
  uint32_t bits;
  asm("{ .reg .b32 z,clip; cvt.rn.f16x2.f32 z,%2,%1;"
      " mov.b32 clip,0x00070007; min.xorsign.abs.f16x2 %0,z,clip; }"
      : "=r"(bits)
      : "f"(v.x), "f"(v.y));
  asm("{ .reg .b16 lo,hi; mov.b32 {lo,hi},%2;"
      " cvt.f32.f16 %0,lo; cvt.f32.f16 %1,hi; }"
      : "=f"(decoded.x), "=f"(decoded.y)
      : "r"(bits));
  return bits;
}

__device__ __forceinline__ uint32_t prep_halfword(const uint32_t* p, int selector) {
  const uint32_t a = __byte_perm(p[0], p[2], selector);
  const uint32_t b = __byte_perm(p[4], p[6], selector);
  const uint32_t c = __byte_perm(p[1], p[3], selector);
  const uint32_t d = __byte_perm(p[5], p[7], selector);
  const uint32_t e = __byte_perm(a, b, 0x6420u);
  const uint32_t o = __byte_perm(c, d, 0x6420u);
  const uint32_t es = __byte_perm(a, b, 0x7531u);
  const uint32_t os = __byte_perm(c, d, 0x7531u);
  return e | (es >> 4) | (o << 4) | os;
}

__device__ __forceinline__ uint8_t pack_two_scale16(const float* x, float am, uint32_t& first, uint32_t& second) {
  uint8_t lo;
  uint8_t hi;
  const float4 scales = prep_nearest_pair(am, lo, hi);
  const float a = scales.x;
  const float b = scales.y;
  const float ra = scales.z * (1.f / 32768.f);
  const float rb = scales.w * (1.f / 32768.f);
  float2 error = make_float2(0.f, 0.f);
  uint32_t bits[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float v = x[i];
    const float2 z = prep_products(v, ra, rb);
    float2 q;
    bits[i] = prep_halfdigits(z, q);
    error = prep_errors(q, a * 16777216.f, b * 16777216.f, v, error);
  }
  const bool pick = error.x <= error.y;
  const int selector = pick ? 0x5410 : 0x7632;
  first = prep_halfword(bits, selector);
  second = prep_halfword(bits + 8, selector);
  return pick ? lo : hi;
}

__device__ __forceinline__ uint32_t
enc_nvint4_word8(float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7, float inv_s) {
  const float sc = inv_s * (0.99999f / 16777216.0f);
  const uint32_t scu = __float_as_uint(sc);
  const uint64_t sc64 = (static_cast<uint64_t>(scu) << 32) | static_cast<uint64_t>(scu);
  uint32_t w;
  asm("{\n.reg .b64 p0, p1, p2, p3, r0, r1, r2, r3;\n.reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;\n"
      ".reg .b32 he0, ho0, he1, ho1, te0, to0, te1, to1, ev, od;\n"
      "mov.b64 p0, {%1, %2}; mov.b64 p1, {%3, %4}; mov.b64 p2, {%5, %6}; mov.b64 p3, {%7, %8};\n"
      "mul.rn.f32x2 r0, p0, %9; mul.rn.f32x2 r1, p1, %9; mul.rn.f32x2 r2, p2, %9; mul.rn.f32x2 r3, p3, %9;\n"
      "mov.b64 {f0, f1}, r0; mov.b64 {f2, f3}, r1; mov.b64 {f4, f5}, r2; mov.b64 {f6, f7}, r3;\n"
      "cvt.rn.f16x2.f32 he0, f2, f0; cvt.rn.f16x2.f32 ho0, f3, f1;\n"
      "cvt.rn.f16x2.f32 he1, f6, f4; cvt.rn.f16x2.f32 ho1, f7, f5;\n"
      "shr.u32 te0, he0, 12; lop3.b32 he0, he0, te0, 0x000F000F, 0xA8;\n"
      "shr.u32 to0, ho0, 12; lop3.b32 ho0, ho0, to0, 0x000F000F, 0xA8;\n"
      "shr.u32 te1, he1, 12; lop3.b32 he1, he1, te1, 0x000F000F, 0xA8;\n"
      "shr.u32 to1, ho1, 12; lop3.b32 ho1, ho1, to1, 0x000F000F, 0xA8;\n"
      "prmt.b32 ev, he0, he1, 0x6420; prmt.b32 od, ho0, ho1, 0x6420;\n"
      "mad.lo.u32 %0, od, 16, ev;\n}\n"
      : "=r"(w)
      : "f"(x0), "f"(x1), "f"(x2), "f"(x3), "f"(x4), "f"(x5), "f"(x6), "f"(x7), "l"(sc64));
  return w;
}

__device__ __forceinline__ float2 prep_center_pair(float2 acc, float2 add) {
  return make_float2(__fadd_rn(acc.x, add.x), __fadd_rn(acc.y, add.y));
}

// H1(K) -> KC256 quantized centroids + smooth-K residual K64_DATA (4096 B/blk) + SFK64 (512 B/blk).
__global__ void __launch_bounds__(256, 4) prep_k64_kernel(
    const __nv_bfloat16* __restrict__ K,
    uint8_t* __restrict__ K64_DATA,
    uint8_t* __restrict__ SFK64,
    uint8_t* __restrict__ KC256,
    int T_k,
    int H,
    int NB64,
    int NB256,
    int NB_A256) {
  const int blk = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int r = tid >> 2;
  const int j = tid & 3;
  const int pos = blk * 64 + r;
  const float ws1 = (j & 1) ? -1.0f : 1.0f;
  const float ws2 = (j & 2) ? -1.0f : 1.0f;
  float xv[32];
  if (pos < T_k) {
    const uint4* g = reinterpret_cast<const uint4*>(K + (static_cast<size_t>(pos) * H + h) * 128 + 32 * j);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint4 u = g[c];
      xv[8 * c + 0] = __uint_as_float(u.x << 16);
      xv[8 * c + 1] = __uint_as_float(u.x & 0xffff0000u);
      xv[8 * c + 2] = __uint_as_float(u.y << 16);
      xv[8 * c + 3] = __uint_as_float(u.y & 0xffff0000u);
      xv[8 * c + 4] = __uint_as_float(u.z << 16);
      xv[8 * c + 5] = __uint_as_float(u.z & 0xffff0000u);
      xv[8 * c + 6] = __uint_as_float(u.w << 16);
      xv[8 * c + 7] = __uint_as_float(u.w & 0xffff0000u);
    }
  } else {
#pragma unroll
    for (int i = 0; i < 32; ++i)
      xv[i] = 0.0f;
  }
  const int part16 = (j & 1) ^ (j >> 1);
  prep_split_h1(xv, ws1, ws2, part16 ? -1.f : 1.f);
  // 257 stride avoids shared-memory bank conflicts across both reduction axes.
  __shared__ __align__(16) float sKstrip[16][257][2];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    *reinterpret_cast<float2*>(sKstrip[i][tid]) = make_float2(xv[2 * i], xv[2 * i + 1]);
  }
  __syncthreads();
  __shared__ __align__(16) float sKb[4 * 36];
  __shared__ uint8_t sKcSf[8];
  if (tid < 64) {
    const int len = min(64, max(1, T_k - blk * 64));
    const int ii = 2 * (tid & 15);
    const int jj = tid >> 4;
    const int group = (2 * jj + ((jj & 1) ^ (jj >> 1))) ^ ((ii & 16) >> 2);
    const int channel = 16 * group + (ii & 15);
    float2 sum = make_float2(0.f, 0.f);
    if (__builtin_expect(len == 64, 1)) {
#pragma unroll 32
      for (int rr = 0; rr < 64; ++rr) {
        sum = prep_center_pair(sum, *reinterpret_cast<float2*>(sKstrip[ii / 2][4 * rr + jj]));
      }
    } else {
#pragma unroll 4
      for (int rr = 0; rr < len; ++rr) {
        sum = prep_center_pair(sum, *reinterpret_cast<float2*>(sKstrip[ii / 2][4 * rr + jj]));
      }
    }
    const float inv = __frcp_rn(static_cast<float>(len));
    // Preserve BF16 centroid rounding to match the quantized KC256 contract.
    const float a = __bfloat162float(__float2bfloat16_rn(sum.x * inv));
    const float b = __bfloat162float(__float2bfloat16_rn(sum.y * inv));
    float am = fmaxf(fabsf(a), fabsf(b));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    const uint8_t sb = ceil_ue4m3(am);
    const float sc = ue4m3_dec(sb);
    const float inv_s = sb > 0 ? __frcp_rn(sc) : 0.0f;
    const int p = max(-7, min(7, __float2int_rn(a * inv_s)));
    const int q = max(-7, min(7, __float2int_rn(b * inv_s)));
    *reinterpret_cast<float2*>(sKb + 36 * jj + ii) =
        make_float2(static_cast<float>(p) * sc, static_cast<float>(q) * sc);
    if ((tid & 7) == 0) sKcSf[group] = sb;
    const uint32_t nibble_pair =
        static_cast<uint32_t>(p < 0 ? 8 - p : p) | (static_cast<uint32_t>(q < 0 ? 8 - q : q) << 4);
    const uint32_t w8 = nibble_pair | (__shfl_xor_sync(0xffffffffu, nibble_pair, 1) << 8) |
                        (__shfl_xor_sync(0xffffffffu, nibble_pair, 2) << 16) |
                        (__shfl_xor_sync(0xffffffffu, nibble_pair, 3) << 24);
    const int g = blk >> 8;
    const int r_g = blk & 255;
    uint8_t* k_sw = KC256 + (static_cast<size_t>(h) * NB_A256 + g) * 18432;
    if ((tid & 3) == 0) {
      const int j_kc = channel >> 5;
      const int w_kc = (channel >> 3) & 3;
      *reinterpret_cast<uint32_t*>(k_sw + (((r_g >> 3) * 4 + j_kc) * 128 + (r_g & 7) * 16 + w_kc * 4)) = w8;
    }
  }
  __syncthreads();
  if (tid < 2) {
    const int g = blk >> 8;
    const int r_g = blk & 255;
    const int q4 = r_g >> 6;
    const int r64 = r_g & 63;
    const int r32 = r_g & 31;
    const int r_hi = r64 >> 5;
    const int ho = (q4 >> 1) * 64 + (q4 & 1);
    uint8_t* k_sf = KC256 + (static_cast<size_t>(h) * NB_A256 + g) * 18432 + 16384;
    const uint32_t s4 = static_cast<uint32_t>(sKcSf[tid * 4 + 0]) | (static_cast<uint32_t>(sKcSf[tid * 4 + 1]) << 8) |
                        (static_cast<uint32_t>(sKcSf[tid * 4 + 2]) << 16) |
                        (static_cast<uint32_t>(sKcSf[tid * 4 + 3]) << 24);
    reinterpret_cast<uint32_t*>(k_sf)[(tid * 128 + ho + 2 * r32) * 2 + r_hi] = s4;
  }
  if (pos < T_k) {
#pragma unroll
    for (int i = 0; i < 32; ++i)
      xv[i] -= sKb[36 * j + i];
  }
  float am0 = 0.0f;
  float am1 = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    am0 = fmaxf(am0, fabsf(xv[i]));
    am1 = fmaxf(am1, fabsf(xv[16 + i]));
  }
  uint4 packed;
  const uint8_t s0 = pack_two_scale16(xv, am0, packed.x, packed.y);
  const uint8_t s1 = pack_two_scale16(xv + 16, am1, packed.z, packed.w);
  uint8_t* d_dst = K64_DATA + (static_cast<size_t>(h) * (NB256 * 4) + blk) * 4096;
  const uint32_t pk = prep_split_store(d_dst, r, j, part16, packed, s0, s1);
  if ((j & 1) == 0) {
    const int half_k = j >> 1;
    const int r32 = r & 31;
    const int r_hi = r >> 5;
    uint32_t* sf64 = reinterpret_cast<uint32_t*>(SFK64 + (static_cast<size_t>(h) * NB64 + blk) * 512);
    sf64[half_k * 64 + r32 * 2 + r_hi] = pk;
  }
}

__device__ __forceinline__ int prep_vtile_slot(int r, int c8) {
  return 16 * r + (c8 ^ ((r & 1) << 1) ^ ((r >> 5) << 2));
}

// V -> V64T_PACK (4608 B/blk, padded to NB256*4) + V64_BAR (BF16 block means).
__global__ void __launch_bounds__(256, 4) prep_v64_kernel(
    const __nv_bfloat16* __restrict__ V,
    uint8_t* __restrict__ V64T_PACK,
    __nv_bfloat16* __restrict__ V64_BAR,
    int T_k,
    int H,
    int NB64,
    int NB256) {
  const int blk = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  __shared__ __align__(16) __nv_bfloat16 sV[1024][8];
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int id = tid + it * 256;
    const int r = id >> 4;
    const int c8 = id & 15;
    const int pos = blk * 64 + r;
    const uint4 u = (pos < T_k) ? *reinterpret_cast<const uint4*>(V + (static_cast<size_t>(pos) * H + h) * 128 + c8 * 8)
                                : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&sV[prep_vtile_slot(r, c8)][0]) = u;
  }
  __syncthreads();
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d = 16 * warp + 8 * ((lane >> 1) & 1) + (lane >> 2);
  const int j2 = lane & 1;
  const int d_c8 = d >> 3;
  const int d_lo = d & 7;
  float xv[32];
  float am0 = 0.0f;
  float am1 = 0.0f;
  float sum = 0.0f;
  const int r0 = 2 * (lane >> 3) + 32 * ((lane >> 1) & 1) + (lane & 1);
  const int c0 = 2 * warp + ((lane >> 2) & 1);
  const unsigned start = static_cast<unsigned>(__cvta_generic_to_shared(&sV[prep_vtile_slot(r0, c0)][0]));
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    uint32_t u[4];
    const unsigned addr = start + t * 2048u;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(u[0]), "=r"(u[1]), "=r"(u[2]), "=r"(u[3])
                 : "r"(addr)
                 : "memory");
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      xv[8 * t + 2 * j] = __uint_as_float(u[j] << 16);
      xv[8 * t + 2 * j + 1] = __uint_as_float(u[j] & 0xffff0000u);
    }
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float a = xv[i];
    const float b = xv[16 + i];
    sum += a + b;
    am0 = fmaxf(am0, fabsf(a));
    am1 = fmaxf(am1, fabsf(b));
  }
  const float sum_other = __shfl_xor_sync(0xffffffffu, sum, 1);
  if (j2 == 0 && blk < NB64) {
    const int len = min(64, max(1, T_k - blk * 64));
    V64_BAR[(static_cast<size_t>(h) * NB64 + blk) * 128 + d] =
        __float2bfloat16_rn((sum + sum_other) * __frcp_rn(static_cast<float>(len)));
  }
  uint4 packed;
  const uint8_t s0 = pack_two_scale16(xv, am0, packed.x, packed.y);
  const uint8_t s1 = pack_two_scale16(xv + 16, am1, packed.z, packed.w);
  uint8_t* v_sw = V64T_PACK + (static_cast<size_t>(h) * (NB256 * 4) + blk) * 4608;
  uint8_t* sf_p = v_sw + 4096;
  if (__builtin_expect((__float_as_uint(sum) & 0x7fffffffu) > 0x7f800000u, 0)) {
    uint32_t signs[4] = {};
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int r = j2 * 32 + i;
      const int c = prep_vtile_slot(r, d_c8);
      const uint32_t v = *reinterpret_cast<const volatile uint16_t*>(&sV[c][d_lo]);
      signs[i / 8] |= ((v >> 12) & 8u) << (4 * (i % 8));
    }
    packed.x = (packed.x & 0x77777777u) | signs[0];
    packed.y = (packed.y & 0x77777777u) | signs[1];
    packed.z = (packed.z & 0x77777777u) | signs[2];
    packed.w = (packed.w & 0x77777777u) | signs[3];
  }
  *reinterpret_cast<uint4*>(v_sw + (((d >> 3) * 2 + j2) * 128 + (d & 7) * 16)) = packed;
  const uint32_t sp = static_cast<uint32_t>(s0) | (static_cast<uint32_t>(s1) << 8);
  const uint32_t so = __shfl_xor_sync(0xffffffffu, sp, 1);
  if (j2 == 0) {
    reinterpret_cast<uint32_t*>(sf_p)[(d & 31) * 4 + (d >> 5)] = sp | (so << 16);
  }
}

// H1(Q) -> Q4_PACK (8192 B data + 1024 B scales + 1024 B anchors + 1024 B anchor scales).
// Four warps per CTA process four 8-token slices (4x fewer CTAs than 1-warp launch).
__global__ void __launch_bounds__(128, 7) prep_q4_and_q8bar_kernel(
    const __nv_bfloat16* __restrict__ Q, uint8_t* __restrict__ Q4_PACK, int T_q, int H, int NQ) {
  const int w_id = static_cast<int>(threadIdx.x >> 5);
  const int blk = static_cast<int>(blockIdx.x >> 2);
  const int part = static_cast<int>(blockIdx.x & 3) * 4 + w_id;
  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x & 31);
  uint8_t* base = Q4_PACK + (static_cast<size_t>(h) * NQ + blk) * 11264;
  uint8_t* q_sw = base;
  uint8_t* q_sf = base + 8192;
  uint8_t* a_sw = base + 9216;
  uint8_t* a_sf = base + 10240;
  // Zero the fourteen padding scale words per anchor without racing the two active words.
  if (tid < 16 && (tid & 7)) {
    const int pad = 128 * (tid >> 3) + (tid & 4) * 16 + 4 * part + (tid & 3);
    reinterpret_cast<uint32_t*>(a_sf)[pad] = 0u;
  }
  const int r64 = tid >> 2;
  const int j = tid & 3;
  const float ws1 = (j & 1) ? -1.0f : 1.0f;
  const float ws2 = (j & 2) ? -1.0f : 1.0f;
  const int r = part * 8 + r64;
  const int pos = blk * 128 + r;
  float xv[32];
  if (pos < T_q) {
    const uint4* g = reinterpret_cast<const uint4*>(Q + (static_cast<size_t>(pos) * H + h) * 128 + 32 * j);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint4 u = g[c];
      xv[8 * c + 0] = __uint_as_float(u.x << 16);
      xv[8 * c + 1] = __uint_as_float(u.x & 0xffff0000u);
      xv[8 * c + 2] = __uint_as_float(u.y << 16);
      xv[8 * c + 3] = __uint_as_float(u.y & 0xffff0000u);
      xv[8 * c + 4] = __uint_as_float(u.z << 16);
      xv[8 * c + 5] = __uint_as_float(u.z & 0xffff0000u);
      xv[8 * c + 6] = __uint_as_float(u.w << 16);
      xv[8 * c + 7] = __uint_as_float(u.w & 0xffff0000u);
    }
  } else {
#pragma unroll
    for (int i = 0; i < 32; ++i)
      xv[i] = 0.0f;
  }
  const int part16 = (j & 1) ^ (j >> 1) ^ (r & 1);
  prep_split_h1(xv, ws1, ws2, part16 ? -1.f : 1.f);
  float am0 = 0.0f;
  float am1 = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    am0 = fmaxf(am0, fabsf(xv[i]));
    am1 = fmaxf(am1, fabsf(xv[16 + i]));
  }
  uint4 packed;
  const uint8_t s0 = pack_two_scale16(xv, am0, packed.x, packed.y);
  const uint8_t s1 = pack_two_scale16(xv + 16, am1, packed.z, packed.w);
  const uint32_t pk = prep_split_store(q_sw, r, j, part16, packed, s0, s1);
  if ((j & 1) == 0) {
    reinterpret_cast<uint32_t*>(q_sf + (j >> 1) * 512)[(r & 31) * 4 + (r >> 5)] = pk;
  }
  // Warp reduction over 8 rows x 4 lanes into one 8-channel routing anchor per surviving lane.
  const int qr = r & 7;
  float half_channels[16];
  float z[8];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    half_channels[i] = xv[i] + __shfl_xor_sync(0xffffffffu, xv[i + 16], 6);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float own = (qr & 2) ? half_channels[i + 8] : half_channels[i];
    const float send = (qr & 2) ? half_channels[i] : half_channels[i + 8];
    const float t = own + __shfl_xor_sync(0xffffffffu, send, 8);
    z[i] = t + __shfl_xor_sync(0xffffffffu, t, 16);
  }
  if (qr < 4) {
    const int anc = r >> 3;
    const int n = max(0, min(8, T_q - (blk * 128 + anc * 8)));
    const float inv = n > 0 ? __frcp_rn(static_cast<float>(n)) : 0.f;
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      z[i] *= inv;
      am = fmaxf(am, fabsf(z[i]));
    }
    am = fmaxf(am, __shfl_xor_sync(0x0000ffffu, am, 8));
    const uint8_t sf = ceil_ue4m3(am);
    const float scale = sf ? __frcp_rn(ue4m3_dec(sf)) : 0.f;
    const uint32_t word = enc_nvint4_word8(z[0], z[1], z[2], z[3], z[4], z[5], z[6], z[7], scale);
    const int col = j;
    const int dst_pos = 2 * part16 + (qr >> 1);
    reinterpret_cast<uint32_t*>(a_sw + ((anc >> 3) * 4 + col) * 128 + (anc & 7) * 16)[dst_pos] = word;
    if (qr < 2) a_sf[(col >> 1) * 512 + anc * 16 + (col & 1) * 2 + part16] = sf;
  }
}

// Zero padded KC256 tail (disjoint from concurrent prep_k64 writes) and pack VC4T from V64_BAR.
__global__ void __launch_bounds__(256, 4) prep_kc_vc4t_kernel(
    const __nv_bfloat16* __restrict__ V64_BAR,
    uint8_t* __restrict__ KC256,
    uint8_t* __restrict__ VC4T,
    int NB64,
    int NB_A256,
    int NB_A128) {
  const int g = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (g == NB_A256 - 1 && (NB64 & 255) != 0) {
    uint8_t* k_sw = KC256 + (static_cast<size_t>(h) * NB_A256 + g) * 18432;
    uint8_t* k_sf = k_sw + 16384;
    const int r64 = tid >> 2;
    const int j = tid & 3;
#pragma unroll
    for (int q4 = 0; q4 < 4; ++q4) {
      const int r = q4 * 64 + r64;
      const int blk = g * 256 + r;
      if (blk >= NB64) {
        *reinterpret_cast<uint4*>(k_sw + (((r >> 3) * 4 + j) * 128 + (r & 7) * 16)) = make_uint4(0u, 0u, 0u, 0u);
        if ((j & 1) == 0) {
          const int half_k = j >> 1;
          const int r32 = r & 31;
          const int r_hi = r64 >> 5;
          const int ho = (q4 >> 1) * 64 + (q4 & 1);
          reinterpret_cast<uint32_t*>(k_sf)[(half_k * 128 + ho + 2 * r32) * 2 + r_hi] = 0u;
        }
      }
    }
  }
  __shared__ __nv_bfloat16 sV[64][128];
  const int d = tid >> 1;
  const int j2 = tid & 1;
  const int d_c8 = d >> 3;
  const int d_lo = d & 7;
#pragma unroll 1
  for (int h2 = 0; h2 < 2; ++h2) {
    const int g128 = 2 * g + h2;
    if (g128 >= NB_A128) continue;
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      __syncthreads();
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int id = tid + it * 256;
        const int r = id >> 4;
        const int c8 = id & 15;
        const int blk = g128 * 128 + sub * 64 + r;
        const uint4 u =
            (blk < NB64)
                ? *reinterpret_cast<const uint4*>(V64_BAR + (static_cast<size_t>(h) * NB64 + blk) * 128 + c8 * 8)
                : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sV[r][(c8 ^ (r & 7)) << 3]) = u;
      }
      __syncthreads();
      float xv[32];
      float am0 = 0.0f;
      float am1 = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int ra = j2 * 32 + i;
        const int rb = j2 * 32 + 16 + i;
        const float a = __bfloat162float(sV[ra][((d_c8 ^ (ra & 7)) << 3) | d_lo]);
        const float b = __bfloat162float(sV[rb][((d_c8 ^ (rb & 7)) << 3) | d_lo]);
        xv[i] = a;
        xv[16 + i] = b;
        am0 = fmaxf(am0, fabsf(a));
        am1 = fmaxf(am1, fabsf(b));
      }
      const uint8_t s0 = ceil_ue4m3(am0);
      const uint8_t s1 = ceil_ue4m3(am1);
      const float is0 = (s0 > 0) ? __frcp_rn(ue4m3_dec(s0)) : 0.0f;
      const float is1 = (s1 > 0) ? __frcp_rn(ue4m3_dec(s1)) : 0.0f;
      uint8_t* v_sw = VC4T + (static_cast<size_t>(h) * NB_A128 + g128) * 9216 + sub * 4608;
      uint8_t* sf_p = v_sw + 4096;
      *reinterpret_cast<uint4*>(v_sw + (((d >> 3) * 2 + j2) * 128 + (d & 7) * 16)) = make_uint4(
          enc_nvint4_word8(xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6], xv[7], is0),
          enc_nvint4_word8(xv[8], xv[9], xv[10], xv[11], xv[12], xv[13], xv[14], xv[15], is0),
          enc_nvint4_word8(xv[16], xv[17], xv[18], xv[19], xv[20], xv[21], xv[22], xv[23], is1),
          enc_nvint4_word8(xv[24], xv[25], xv[26], xv[27], xv[28], xv[29], xv[30], xv[31], is1));
      const uint32_t sp = static_cast<uint32_t>(s0) | (static_cast<uint32_t>(s1) << 8);
      const uint32_t so = __shfl_xor_sync(0xffffffffu, sp, 1);
      if (j2 == 0) reinterpret_cast<uint32_t*>(sf_p)[(d & 31) * 4 + (d >> 5)] = sp | (so << 16);
    }
  }
}

__device__ __forceinline__ float prep_weighted(uint32_t code, float step) {
  const float v = static_cast<float>(code & 7u) * step;
  return (code & 8u) ? -v : v;
}

__device__ __forceinline__ void prep_q_accum(uint32_t pair, float step, float& x, float& y) {
  asm("{ .reg .b16 l,h; .reg .f32 a,b; .reg .b64 q,s,scale,v;"
      " mov.b32 {l,h},%2; cvt.f32.f16 a,l; cvt.f32.f16 b,h;"
      " mov.b64 q,{a,b}; mov.b64 scale,{%3,%3}; mov.b64 s,{%4,%5};"
      " fma.rn.f32x2 v,q,scale,s; mov.b64 {%0,%1},v; }"
      : "=f"(x), "=f"(y)
      : "r"(pair), "f"(step), "f"(x), "f"(y));
}

__device__ __forceinline__ uint32_t prep_q_e4pair(uint32_t raw) {
  uint32_t out;
  asm("cvt.rn.f16x2.e4m3x2 %0,%1;" : "=r"(out) : "h"(static_cast<uint16_t>(raw)));
  return out;
}

__device__ __forceinline__ void prep_q_step(uint32_t bits, float step, float (&s)[8]) {
  const uint32_t even = (bits & 0x07070707u) | ((bits << 4) & 0x80808080u);
  const uint32_t odd = ((bits >> 4) & 0x07070707u) | (bits & 0x80808080u);
  prep_q_accum(prep_q_e4pair(even), step * 512.f, s[0], s[2]);
  prep_q_accum(prep_q_e4pair(even >> 16), step * 512.f, s[4], s[6]);
  prep_q_accum(prep_q_e4pair(odd), step * 512.f, s[1], s[3]);
  prep_q_accum(prep_q_e4pair(odd >> 16), step * 512.f, s[5], s[7]);
}

__global__ void decode_groups_mean_kernel(
    const uint8_t* __restrict__ q,
    const uint8_t* __restrict__ k,
    float* __restrict__ qc,
    float* __restrict__ kc,
    int nq,
    int ng,
    int nb,
    int tq) {
  const int tile = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int groups = (nq + 3) / 4;
  if (tile >= groups) {
    const int i = (tile - groups) * 16 + tid / 16;
    if (i >= nb) return;
    const int w = tid & 15;
    const int sg = w >> 1;
    const int r = i & 255;
    const uint8_t* raw = k + (static_cast<size_t>(h) * ng + (i >> 8)) * 18432;
    const int physical = (r & 128) + ((r & 64) >> 5) + 4 * (r & 31) + ((r & 32) >> 5);
    const int sf = 16384 + (sg >> 2) * 1024 + 4 * physical + (sg & 3);
    const int offset = (r >> 3) * 512 + (w >> 2) * 128 + (r & 7) * 16 + (w & 3) * 4;
    const uint32_t bits = *reinterpret_cast<const uint32_t*>(raw + offset);
    const float step = ue4m3_dec(raw[sf]);
    float* dst = kc + (static_cast<size_t>(h) * nb + i) * 128;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const uint32_t a = bits >> (16 * j);
      reinterpret_cast<float4*>(dst)[2 * w + j] = make_float4(
          prep_weighted(a, step),
          prep_weighted(a >> 4, step),
          prep_weighted(a >> 8, step),
          prep_weighted(a >> 12, step));
    }
    return;
  }
  const int block = tile * 4 + tid / 64;
  if (block >= nq) return;
  const int w = ((tid >> 5) & 1) * 8 + (tid & 7);
  const int sg = w >> 1;
  const int g = (tid >> 3) & 3;
  const int valid = min(128, tq - block * 128);
  const size_t qi = static_cast<size_t>(h) * nq + block;
  const uint8_t* raw = q + qi * 11264 + 9216;
  float s[8] = {};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = 4 * i + g;
    const int sf = 1024 + (sg >> 2) * 512 + r * 16 + (sg & 3);
    const int offset = (r >> 3) * 512 + (w >> 2) * 128 + (r & 7) * 16 + (w & 3) * 4;
    const uint32_t bits = *reinterpret_cast<const uint32_t*>(raw + offset);
    const float count = static_cast<float>(min(8, max(0, valid - 8 * r)));
    const float step = ue4m3_dec(raw[sf]) * count;
    prep_q_step(bits, step, s);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float a = s[i];
    s[i] = __fadd_rn(s[i], __shfl_xor_sync(0xffffffffu, a, 8));
    s[i] = __fadd_rn(s[i], __shfl_xor_sync(0xffffffffu, a, 16));
    s[i] = __fadd_rn(s[i], __shfl_xor_sync(0xffffffffu, a, 24));
  }
  if (g == 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s[i] = valid == 128 ? __fmul_rn(s[i], 1.f / 128.f) : __fdiv_rn(s[i], static_cast<float>(valid));
    }
    float4* out = reinterpret_cast<float4*>(qc + qi * 128 + 8 * w);
    out[0] = make_float4(s[0], s[1], s[2], s[3]);
    out[1] = make_float4(s[4], s[5], s[6], s[7]);
  }
}

// Explicit IEEE FP32 ops preserve PyTorch reduction rounding under --use_fast_math.
__device__ __forceinline__ float prep_mul32(float a, float b) {
  float out;
  asm("mul.rn.f32 %0,%1,%2;" : "=f"(out) : "f"(a), "f"(b));
  return out;
}

__device__ __forceinline__ float prep_add32(float a, float b) {
  float out;
  asm("add.rn.f32 %0,%1,%2;" : "=f"(out) : "f"(a), "f"(b));
  return out;
}

__device__ __forceinline__ float prep_sub32(float a, float b) {
  float out;
  asm("sub.rn.f32 %0,%1,%2;" : "=f"(out) : "f"(a), "f"(b));
  return out;
}

__device__ __forceinline__ float prep_dot4(const float* x, const float* y, bool few) {
  const float a = prep_add32(0.f, prep_mul32(x[0], y[0]));
  const float b = prep_add32(0.f, prep_mul32(x[32], y[32]));
  const float c = prep_add32(0.f, prep_mul32(x[64], y[64]));
  const float d = prep_add32(0.f, prep_mul32(x[96], y[96]));
  if (few) return prep_add32(prep_add32(a, c), prep_add32(b, d));
  return prep_add32(prep_add32(prep_add32(a, b), c), d);
}

__global__ void __launch_bounds__(256, 4) prep_moment_dots_kernel(
    const float* __restrict__ q,
    const float* __restrict__ mu,
    const float* __restrict__ qcov,
    float2* __restrict__ out,
    int nq,
    int rows) {
  const int row = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x) / 32;
  if (row >= rows) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const size_t i = static_cast<size_t>(row) * 128 + lane;
  float m = prep_dot4(q + i, mu + static_cast<size_t>(row / nq) * 128 + lane, rows < 16);
  float v = prep_dot4(q + i, qcov + i, rows < 16);
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    m = prep_add32(m, __shfl_down_sync(0xffffffffu, m, offset));
    v = prep_add32(v, __shfl_down_sync(0xffffffffu, v, offset));
  }
  if (!lane) {
    float sd;
    const float positive = v < 0.f ? 0.f : v;
    asm("sqrt.rn.f32 %0,%1;" : "=f"(sd) : "f"(positive));
    out[row] = make_float2(m, sd);
  }
}

__device__ __forceinline__ float prep_four_sums(float value) {
  value = prep_add32(value, __shfl_down_sync(0xffffffffu, value, 16));
  return prep_add32(value, __shfl_down_sync(0xffffffffu, value, 8));
}

template <bool kSplit>
__global__ void __launch_bounds__(kSplit ? 768 : 128, kSplit ? 1 : 4)
    prep_center_keys_kernel(float* __restrict__ k, float* __restrict__ mu, int nb, float factor) {
  __shared__ float partial[kSplit ? 24 : 16][8];
  __shared__ float mean[8];
  const int x = static_cast<int>(threadIdx.x);
  const int y = static_cast<int>(threadIdx.y);
  const int h = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(blockIdx.x) * 8 + x;
  const int stride = kSplit ? static_cast<int>(blockDim.y) : 16;
  constexpr int kCount = kSplit ? 16 : 40;
  float values[kCount];
  float sums[4] = {};
  k += (static_cast<size_t>(h) * nb) * 128 + d;
#pragma unroll
  for (int i = 0; i < kCount; ++i) {
    const int row = y + i * stride;
    const float v = row < nb ? k[static_cast<size_t>(row) * 128] : 0.f;
    values[i] = v;
    constexpr int kMask = kSplit ? 3 : 0;
    sums[i & kMask] = prep_add32(sums[i & kMask], v);
  }
  if constexpr (kSplit) {
    const float p = prep_four_sums(prep_add32(prep_add32(prep_add32(sums[0], sums[1]), sums[2]), sums[3]));
    if ((y & 3) == 0) partial[y / 4][x] = p;
  } else {
    partial[y][x] = sums[0];
  }
  __syncthreads();
  if (y < 4) {
    float total;
    if constexpr (kSplit) {
      total = 0.f;
#pragma unroll
      for (int i = 0; i < 6; ++i) {
        const int p = y + 4 * i;
        if (4 * p < stride) total = prep_add32(total, partial[p][x]);
      }
    } else {
      total = partial[y][x];
#pragma unroll
      for (int i = 1; i < 4; ++i)
        total = prep_add32(total, partial[y + 4 * i][x]);
    }
    const float result = prep_mul32(prep_four_sums(total), factor);
    if (!y) {
      mean[x] = result;
      mu[h * 128 + d] = result;
    }
  }
  __syncthreads();
  const float m = mean[x];
#pragma unroll
  for (int i = 0; i < kCount; ++i) {
    const int row = y + i * stride;
    if (row < nb) k[static_cast<size_t>(row) * 128] = prep_sub32(values[i], m);
  }
}

}  // namespace sglang::sol_attn2_sm100::detail
