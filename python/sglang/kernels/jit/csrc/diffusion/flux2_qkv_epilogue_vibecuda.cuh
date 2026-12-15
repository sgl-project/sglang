#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <cstdint>

namespace sglang {
namespace vibecuda_flux2_qkv_epilogue {

using bf16 = bf16_t;

namespace {

struct SrcRows {
  const bf16* p;
  int tok_stride;
  int head_stride;
};

__device__ __forceinline__ void ld8(const bf16* p, float* f) {
  uint4 u = *reinterpret_cast<const uint4*>(p);
  const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 t = __bfloat1622float2(b[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
  }
}

struct Vec256 {
  uint4 lo;
  uint4 hi;
};

__device__ __forceinline__ Vec256 ld256(const void* p) {
  Vec256 u;
  asm volatile(
      "ld.global.nc.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(u.lo.x), "=r"(u.lo.y), "=r"(u.lo.z), "=r"(u.lo.w), "=r"(u.hi.x), "=r"(u.hi.y), "=r"(u.hi.z), "=r"(u.hi.w)
      : "l"(p));
  return u;
}

__device__ __forceinline__ void st256(void* p, const Vec256& u) {
  asm volatile("st.global.v8.b32 [%8], {%0,%1,%2,%3,%4,%5,%6,%7};" ::"r"(u.lo.x),
               "r"(u.lo.y),
               "r"(u.lo.z),
               "r"(u.lo.w),
               "r"(u.hi.x),
               "r"(u.hi.y),
               "r"(u.hi.z),
               "r"(u.hi.w),
               "l"(p)
               : "memory");
}

__device__ __forceinline__ void ld16(const bf16* p, float* f) {
  const Vec256 u = ld256(p);
  const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float2 t = __bfloat1622float2(b[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
  }
}

__device__ __forceinline__ void ld8f(const float* p, float* f) {
  asm volatile("ld.global.nc.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]), "=f"(f[4]), "=f"(f[5]), "=f"(f[6]), "=f"(f[7])
               : "l"(p));
}

__device__ __forceinline__ float sum4(const float* x) {
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i += 2)
    sum += x[i] * x[i] + x[i + 1] * x[i + 1];
  return sum;
}

// Reproduce the reference 32-lane reduction while each lane holds two rows
// of four values. The final XOR-1 stage is the in-register a + b fold.
__device__ __forceinline__ float reduce_sum_16(const float* x, unsigned mask) {
  float a = sum4(x);
  float b = sum4(x + 4);
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    a += __shfl_xor_sync(mask, a, off);
    b += __shfl_xor_sync(mask, b, off);
  }
  return a + b;
}

// Four partials per lane reproduce the same reduction with eight lanes.
__device__ __forceinline__ float reduce_sum_8(const float* x, unsigned mask) {
  float a = sum4(x);
  float b = sum4(x + 4);
  float c = sum4(x + 8);
  float d = sum4(x + 12);
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) {
    a += __shfl_xor_sync(mask, a, off);
    b += __shfl_xor_sync(mask, b, off);
    c += __shfl_xor_sync(mask, c, off);
    d += __shfl_xor_sync(mask, d, off);
  }
  a += c;
  b += d;
  return a + b;
}

// Each warp handles two rows; each 16-lane half handles one row and each
// lane handles eight consecutive elements. Component 0 is Q, 1 is K with
// RMSNorm + interleaved RoPE, and 2 is a bitwise-exact V copy.
__global__ void flux_epilogue_kernel(
    SrcRows tq,
    SrcRows iq,
    SrcRows tk,
    SrcRows ik,
    SrcRows tv,
    SrcRows iv,
    const bf16* __restrict__ w_tq,
    const bf16* __restrict__ w_iq,
    const bf16* __restrict__ w_tk,
    const bf16* __restrict__ w_ik,
    const float* __restrict__ cos_sin,
    int cs_stride,
    bf16* __restrict__ out_q,
    bf16* __restrict__ out_k,
    bf16* __restrict__ out_v,
    int s_txt,
    int s_img,
    int H,
    float txt_eps,
    float img_eps) {
  const int rows_per_comp = (s_txt + s_img) * H;
  const int comp = blockIdx.y;
  const int warps_per_block = blockDim.x >> 5;
  const int wi = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int half = lane >> 4;
  const int l15 = lane & 15;
  const int r = 2 * wi + half;
  if (r >= rows_per_comp) return;

  const int t = ((H & (H - 1)) == 0) ? (r >> (__ffs(H) - 1)) : (r / H);
  const int h = r - t * H;
  const bool is_txt = (t < s_txt);
  const int s = is_txt ? t : (t - s_txt);

  if (comp == 2) {
    const SrcRows& sr = is_txt ? tv : iv;
    const bf16* src = sr.p + s * sr.tok_stride + h * sr.head_stride + 8 * l15;
    bf16* dst = out_v + (t * H + h) * 128 + 8 * l15;
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    return;
  }

  SrcRows sr;
  const bf16* w;
  float eps;
  bf16* dst;
  if (comp == 0) {
    sr = is_txt ? tq : iq;
    w = is_txt ? w_tq : w_iq;
    eps = is_txt ? txt_eps : img_eps;
    dst = out_q + (t * H + h) * 128 + 8 * l15;
  } else {
    sr = is_txt ? tk : ik;
    w = is_txt ? w_tk : w_ik;
    eps = is_txt ? txt_eps : img_eps;
    dst = out_k + (t * H + h) * 128 + 8 * l15;
  }
  const bf16* src = sr.p + s * sr.tok_stride + h * sr.head_stride + 8 * l15;

  float x[8], wv[8];
  ld8(src, x);
  ld8(w + 8 * l15, wv);

  const float* cs_row = cos_sin + t * cs_stride;
  const float4 c = *reinterpret_cast<const float4*>(cs_row + 4 * l15);
  const float4 sv = *reinterpret_cast<const float4*>(cs_row + 64 + 4 * l15);

  const unsigned half_mask = 0xffffu << (16 * half);
  const float ssq = reduce_sum_16(x, half_mask);
  const float rstd = rsqrtf(ssq * 0.0078125f + eps);

  const float cr[4] = {c.x, c.y, c.z, c.w};
  const float sn[4] = {sv.x, sv.y, sv.z, sv.w};
  bf16 ob[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float n0 = x[2 * j] * (rstd * wv[2 * j]);
    const float n1 = x[2 * j + 1] * (rstd * wv[2 * j + 1]);
    ob[2 * j] = __float2bfloat16_rn(fmaf(n0, cr[j], -n1 * sn[j]));
    ob[2 * j + 1] = __float2bfloat16_rn(fmaf(n1, cr[j], n0 * sn[j]));
  }
  *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(ob);
}

// Four rows per warp and eight lanes per row. Each lane issues two
// independent 16-byte accesses while preserving the reference RMS reduction.
__global__ void flux_epilogue4_kernel(
    SrcRows tq,
    SrcRows iq,
    SrcRows tk,
    SrcRows ik,
    SrcRows tv,
    SrcRows iv,
    const bf16* __restrict__ w_tq,
    const bf16* __restrict__ w_iq,
    const bf16* __restrict__ w_tk,
    const bf16* __restrict__ w_ik,
    const float* __restrict__ cos_sin,
    int cs_stride,
    bf16* __restrict__ out_q,
    bf16* __restrict__ out_k,
    bf16* __restrict__ out_v,
    int s_txt,
    int s_img,
    int H,
    float txt_eps,
    float img_eps) {
  const int rows_per_comp = (s_txt + s_img) * H;
  const int comp = blockIdx.y;
  const int warps_per_block = blockDim.x >> 5;
  const int wi = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int quarter = lane >> 3;
  const int l7 = lane & 7;
  const int r = 4 * wi + quarter;
  if (r >= rows_per_comp) return;

  const int t = ((H & (H - 1)) == 0) ? (r >> (__ffs(H) - 1)) : (r / H);
  const int h = r - t * H;
  const bool is_txt = (t < s_txt);
  const int s = is_txt ? t : (t - s_txt);
  const int e = 16 * l7;

  if (comp == 2) {
    const SrcRows& sr = is_txt ? tv : iv;
    const bf16* src = sr.p + s * sr.tok_stride + h * sr.head_stride + e;
    bf16* dst = out_v + (t * H + h) * 128 + e;
    const uint4 u0 = *reinterpret_cast<const uint4*>(src);
    const uint4 u1 = *reinterpret_cast<const uint4*>(src + 8);
    *reinterpret_cast<uint4*>(dst) = u0;
    *reinterpret_cast<uint4*>(dst + 8) = u1;
    return;
  }

  SrcRows sr;
  const bf16* w;
  float eps;
  bf16* dst;
  if (comp == 0) {
    sr = is_txt ? tq : iq;
    w = is_txt ? w_tq : w_iq;
    eps = is_txt ? txt_eps : img_eps;
    dst = out_q + (t * H + h) * 128 + e;
  } else {
    sr = is_txt ? tk : ik;
    w = is_txt ? w_tk : w_ik;
    eps = is_txt ? txt_eps : img_eps;
    dst = out_k + (t * H + h) * 128 + e;
  }
  const bf16* src = sr.p + s * sr.tok_stride + h * sr.head_stride + e;

  float x[16], wv[16];
  ld8(src, x);
  ld8(src + 8, x + 8);
  ld8(w + e, wv);
  ld8(w + e + 8, wv + 8);

  const unsigned quarter_mask = 0xffu << (8 * quarter);
  const float ssq = reduce_sum_8(x, quarter_mask);
  const float rstd = rsqrtf(ssq * 0.0078125f + eps);

  const float* cs_row = cos_sin + t * cs_stride + 8 * l7;
  const float4 c0 = *reinterpret_cast<const float4*>(cs_row);
  const float4 c1 = *reinterpret_cast<const float4*>(cs_row + 4);
  const float4 s0 = *reinterpret_cast<const float4*>(cs_row + 64);
  const float4 s1 = *reinterpret_cast<const float4*>(cs_row + 68);
  const float cr[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
  const float sn[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};

  alignas(16) bf16 ob[16];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float n0 = x[2 * j] * (rstd * wv[2 * j]);
    const float n1 = x[2 * j + 1] * (rstd * wv[2 * j + 1]);
    ob[2 * j] = __float2bfloat16_rn(fmaf(n0, cr[j], -n1 * sn[j]));
    ob[2 * j + 1] = __float2bfloat16_rn(fmaf(n1, cr[j], n0 * sn[j]));
  }
  *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(ob);
  *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(ob + 8);
}

// SM100: transfer each 16-element lane span with one 256-bit access.
__global__ void flux_epilogue4w_kernel(
    SrcRows tq,
    SrcRows iq,
    SrcRows tk,
    SrcRows ik,
    SrcRows tv,
    SrcRows iv,
    const bf16* __restrict__ w_tq,
    const bf16* __restrict__ w_iq,
    const bf16* __restrict__ w_tk,
    const bf16* __restrict__ w_ik,
    const float* __restrict__ cos_sin,
    int cs_stride,
    bf16* __restrict__ out_q,
    bf16* __restrict__ out_k,
    bf16* __restrict__ out_v,
    int s_txt,
    int s_img,
    int H,
    float txt_eps,
    float img_eps) {
  const int rows_per_comp = (s_txt + s_img) * H;
  const int comp = blockIdx.y;
  const int warps_per_block = blockDim.x >> 5;
  const int wi = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int quarter = lane >> 3;
  const int l7 = lane & 7;
  const int r = 4 * wi + quarter;
  if (r >= rows_per_comp) return;

  const int t = ((H & (H - 1)) == 0) ? (r >> (__ffs(H) - 1)) : (r / H);
  const int h = r - t * H;
  const bool is_txt = (t < s_txt);
  const int s = is_txt ? t : (t - s_txt);
  const int e = 16 * l7;

  if (comp == 2) {
    const SrcRows& sr = is_txt ? tv : iv;
    const bf16* src = sr.p + s * sr.tok_stride + h * sr.head_stride + e;
    bf16* dst = out_v + (t * H + h) * 128 + e;
    st256(dst, ld256(src));
    return;
  }

  SrcRows sr;
  const bf16* w;
  float eps;
  bf16* dst;
  if (comp == 0) {
    sr = is_txt ? tq : iq;
    w = is_txt ? w_tq : w_iq;
    eps = is_txt ? txt_eps : img_eps;
    dst = out_q + (t * H + h) * 128 + e;
  } else {
    sr = is_txt ? tk : ik;
    w = is_txt ? w_tk : w_ik;
    eps = is_txt ? txt_eps : img_eps;
    dst = out_k + (t * H + h) * 128 + e;
  }
  const bf16* src = sr.p + s * sr.tok_stride + h * sr.head_stride + e;
  float x[16], wv[16];
  ld16(src, x);
  ld16(w + e, wv);

  const unsigned quarter_mask = 0xffu << (8 * quarter);
  const float ssq = reduce_sum_8(x, quarter_mask);
  const float rstd = rsqrtf(ssq * 0.0078125f + eps);

  const float* cs_row = cos_sin + t * cs_stride + 8 * l7;
  float cr[8], sn[8];
  ld8f(cs_row, cr);
  ld8f(cs_row + 64, sn);
  alignas(32) bf16 ob[16];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float n0 = x[2 * j] * (rstd * wv[2 * j]);
    const float n1 = x[2 * j + 1] * (rstd * wv[2 * j + 1]);
    ob[2 * j] = __float2bfloat16_rn(fmaf(n0, cr[j], -n1 * sn[j]));
    ob[2 * j + 1] = __float2bfloat16_rn(fmaf(n1, cr[j], n0 * sn[j]));
  }
  st256(dst, *reinterpret_cast<const Vec256*>(ob));
}

// SM103: each half-warp covers two adjacent heads of one token, sharing one
// weight and cos/sin vector. FIXED_H is even, so pairs never cross tokens.
template <int FIXED_H, int MIN_BLOCKS>
__global__ void __launch_bounds__(128, MIN_BLOCKS) flux_epilogue4_sm103_kernel(
    SrcRows tq,
    SrcRows iq,
    SrcRows tk,
    SrcRows ik,
    SrcRows tv,
    SrcRows iv,
    const bf16* __restrict__ w_tq,
    const bf16* __restrict__ w_iq,
    const bf16* __restrict__ w_tk,
    const bf16* __restrict__ w_ik,
    const float* __restrict__ cos_sin,
    int cs_stride,
    bf16* __restrict__ out_q,
    bf16* __restrict__ out_k,
    bf16* __restrict__ out_v,
    int s_txt,
    int s_img,
    int H,
    float txt_eps,
    float img_eps) {
  static_assert(FIXED_H > 0 && (FIXED_H & 1) == 0);
  const int rows_per_comp = (s_txt + s_img) * FIXED_H;
  const int comp = blockIdx.y;
  const int warps_per_block = blockDim.x >> 5;
  const int wi = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int pair = lane >> 4;
  const int l15 = lane & 15;
  const int r0 = 4 * wi + 2 * pair;
  if (r0 >= rows_per_comp) return;

  const int t = r0 / FIXED_H;
  const int h = r0 - t * FIXED_H;
  const bool is_txt = (t < s_txt);
  const int s = is_txt ? t : (t - s_txt);
  const int e = 8 * l15;
  const int out_offset = (t * FIXED_H + h) * 128 + e;

  if (comp == 2) {
    const SrcRows& sr = is_txt ? tv : iv;
    const bf16* src = sr.p + s * sr.tok_stride + h * sr.head_stride + e;
    bf16* dst = out_v + out_offset;
    const uint4 u0 = *reinterpret_cast<const uint4*>(src);
    const uint4 u1 = *reinterpret_cast<const uint4*>(src + sr.head_stride);
    *reinterpret_cast<uint4*>(dst) = u0;
    *reinterpret_cast<uint4*>(dst + 128) = u1;
    return;
  }

  SrcRows sr;
  const bf16* w;
  float eps;
  bf16* dst;
  if (comp == 0) {
    sr = is_txt ? tq : iq;
    w = is_txt ? w_tq : w_iq;
    eps = is_txt ? txt_eps : img_eps;
    dst = out_q + out_offset;
  } else {
    sr = is_txt ? tk : ik;
    w = is_txt ? w_tk : w_ik;
    eps = is_txt ? txt_eps : img_eps;
    dst = out_k + out_offset;
  }
  const bf16* src = sr.p + s * sr.tok_stride + h * sr.head_stride + e;

  float x0[8], x1[8], wv[8];
  ld8(src, x0);
  ld8(src + sr.head_stride, x1);
  ld8(w + e, wv);

  const unsigned half_mask = 0xffffu << (16 * pair);
  const float ssq0 = reduce_sum_16(x0, half_mask);
  const float ssq1 = reduce_sum_16(x1, half_mask);
  const float rstd0 = rsqrtf(ssq0 * 0.0078125f + eps);
  const float rstd1 = rsqrtf(ssq1 * 0.0078125f + eps);

  const float* cs_row = cos_sin + t * cs_stride;
  const float4 c = *reinterpret_cast<const float4*>(cs_row + 4 * l15);
  const float4 sv = *reinterpret_cast<const float4*>(cs_row + 64 + 4 * l15);
  const float cr[4] = {c.x, c.y, c.z, c.w};
  const float sn[4] = {sv.x, sv.y, sv.z, sv.w};

  alignas(16) bf16 ob0[8], ob1[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float n00 = x0[2 * j] * (rstd0 * wv[2 * j]);
    const float n01 = x0[2 * j + 1] * (rstd0 * wv[2 * j + 1]);
    const float n10 = x1[2 * j] * (rstd1 * wv[2 * j]);
    const float n11 = x1[2 * j + 1] * (rstd1 * wv[2 * j + 1]);
    ob0[2 * j] = __float2bfloat16_rn(fmaf(n00, cr[j], -n01 * sn[j]));
    ob0[2 * j + 1] = __float2bfloat16_rn(fmaf(n01, cr[j], n00 * sn[j]));
    ob1[2 * j] = __float2bfloat16_rn(fmaf(n10, cr[j], -n11 * sn[j]));
    ob1[2 * j + 1] = __float2bfloat16_rn(fmaf(n11, cr[j], n10 * sn[j]));
  }
  *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(ob0);
  *reinterpret_cast<uint4*>(dst + 128) = *reinterpret_cast<const uint4*>(ob1);
}

// One CTA owns all Q/K/V heads of one token. Cos/sin and RMS weights are
// staged once in shared memory and reused by every head.
__global__ void __launch_bounds__(128, 10) flux_epilogue_token_kernel(
    SrcRows tq,
    SrcRows iq,
    SrcRows tk,
    SrcRows ik,
    SrcRows tv,
    SrcRows iv,
    const bf16* __restrict__ w_tq,
    const bf16* __restrict__ w_iq,
    const bf16* __restrict__ w_tk,
    const bf16* __restrict__ w_ik,
    const float* __restrict__ cos_sin,
    int cs_stride,
    bf16* __restrict__ out_q,
    bf16* __restrict__ out_k,
    bf16* __restrict__ out_v,
    int s_txt,
    int s_img,
    int H,
    float txt_eps,
    float img_eps) {
  __shared__ alignas(16) float cs[128];
  __shared__ alignas(16) bf16 wq[128];
  __shared__ alignas(16) bf16 wk[128];

  const int t = blockIdx.x;
  const bool is_txt = (t < s_txt);
  const int s = is_txt ? t : (t - s_txt);
  const int tid = threadIdx.x;
  // Rearrange each 32-byte per-lane span into two contiguous 16-byte waves
  // to avoid two-way shared-memory bank conflicts.
  const int cs_u = tid & 63;
  const int cs_j = cs_u & 7;
  const int cs_dst = (tid & 64) + 4 * (cs_u >> 3) + cs_j + (cs_j >= 4 ? 28 : 0);
  cs[cs_dst] = cos_sin[t * cs_stride + tid];
  const int w_j = tid & 15;
  const int w_dst = 8 * (tid >> 4) + w_j + (w_j >= 8 ? 56 : 0);
  wq[w_dst] = (is_txt ? w_tq : w_iq)[tid];
  wk[w_dst] = (is_txt ? w_tk : w_ik)[tid];
  __syncthreads();

  const int lane = tid & 31;
  const int quarter = lane >> 3;
  const int l7 = lane & 7;
  const int e = 16 * l7;
  const int rows_total = 3 * H;
  const int h_shift = __ffs(H) - 1;
  const bool h_pow2 = (H & (H - 1)) == 0;

  for (int base = 4 * (tid >> 5); base < rows_total; base += 16) {
    const int r = base + quarter;
    if (r >= rows_total) continue;
    const int comp = h_pow2 ? (r >> h_shift) : (r / H);
    const int h = r - comp * H;
    const int out_offset = (t * H + h) * 128 + e;

    if (comp == 2) {
      const SrcRows& sr = is_txt ? tv : iv;
      const bf16* src = sr.p + s * sr.tok_stride + h * sr.head_stride + e;
      const uint4 u0 = *reinterpret_cast<const uint4*>(src);
      const uint4 u1 = *reinterpret_cast<const uint4*>(src + 8);
      *reinterpret_cast<uint4*>(out_v + out_offset) = u0;
      *reinterpret_cast<uint4*>(out_v + out_offset + 8) = u1;
      continue;
    }

    SrcRows sr;
    const bf16* w;
    bf16* dst;
    if (comp == 0) {
      sr = is_txt ? tq : iq;
      w = wq;
      dst = out_q + out_offset;
    } else {
      sr = is_txt ? tk : ik;
      w = wk;
      dst = out_k + out_offset;
    }
    const bf16* src = sr.p + s * sr.tok_stride + h * sr.head_stride + e;

    float x[16], wv[16];
    ld8(src, x);
    ld8(src + 8, x + 8);
    ld8(w + 8 * l7, wv);
    ld8(w + 64 + 8 * l7, wv + 8);

    const unsigned quarter_mask = 0xffu << (8 * quarter);
    const float ssq = reduce_sum_8(x, quarter_mask);
    const float rstd = rsqrtf(ssq * 0.0078125f + (is_txt ? txt_eps : img_eps));

    const float4 c0 = *reinterpret_cast<const float4*>(cs + 4 * l7);
    const float4 c1 = *reinterpret_cast<const float4*>(cs + 32 + 4 * l7);
    const float4 s0 = *reinterpret_cast<const float4*>(cs + 64 + 4 * l7);
    const float4 s1 = *reinterpret_cast<const float4*>(cs + 96 + 4 * l7);
    const float cr[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
    const float sn[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};

    alignas(16) bf16 ob[16];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float n0 = x[2 * j] * (rstd * wv[2 * j]);
      const float n1 = x[2 * j + 1] * (rstd * wv[2 * j + 1]);
      ob[2 * j] = __float2bfloat16_rn(fmaf(n0, cr[j], -n1 * sn[j]));
      ob[2 * j + 1] = __float2bfloat16_rn(fmaf(n1, cr[j], n0 * sn[j]));
    }
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(ob);
    *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(ob + 8);
  }
}

inline SrcRows make_src(const tvm::ffi::TensorView& t) {
  return SrcRows{
      static_cast<const bf16*>(t.data_ptr()), static_cast<int32_t>(t.stride(0)), static_cast<int32_t>(t.stride(1))};
}

}  // namespace

struct VibeCUDAFlux2QKVEpilogueKernel {
  static void
  run(tvm::ffi::TensorView out_q,
      tvm::ffi::TensorView out_k,
      tvm::ffi::TensorView out_v,
      tvm::ffi::TensorView img_q,
      tvm::ffi::TensorView img_k,
      tvm::ffi::TensorView img_v,
      tvm::ffi::TensorView txt_q,
      tvm::ffi::TensorView txt_k,
      tvm::ffi::TensorView txt_v,
      tvm::ffi::TensorView img_q_weight,
      tvm::ffi::TensorView img_k_weight,
      tvm::ffi::TensorView txt_q_weight,
      tvm::ffi::TensorView txt_k_weight,
      tvm::ffi::TensorView cos_sin,
      double img_eps,
      double txt_eps) {
    using namespace host;
    static_assert(
        SGL_CUDA_ARCH == 1000 || SGL_CUDA_ARCH == 1030, "vibecuda flux2_qkv_epilogue supports only SM100 and SM103");

    auto NI = SymbolicSize{"img_tokens"};
    auto NT = SymbolicSize{"txt_tokens"};
    auto N = SymbolicSize{"joint_tokens"};
    auto heads = SymbolicSize{"num_heads"};
    auto D = SymbolicSize{"head_dim"};
    auto device = SymbolicDevice{};
    D.set_value(128);
    device.set_options<kDLCUDA>();

    TensorMatcher({NI, heads, D})
        .with_strides({-1, D, 1})
        .with_dtype<bf16_t>()
        .with_device<kDLCUDA>(device)
        .ensure_alignment(16)
        .verify(img_q)
        .verify(img_k)
        .verify(img_v);
    TensorMatcher({NT, heads, D})
        .with_strides({-1, D, 1})
        .with_dtype<bf16_t>()
        .with_device<kDLCUDA>(device)
        .ensure_alignment(16)
        .verify(txt_q)
        .verify(txt_k)
        .verify(txt_v);
    N.set_value(NI.unwrap() + NT.unwrap());
    TensorMatcher({N, heads, D})
        .with_strides({heads.unwrap() * 128, 128, 1})
        .with_dtype<bf16_t>()
        .with_device<kDLCUDA>(device)
        .ensure_alignment(16)
        .verify(out_q)
        .verify(out_k)
        .verify(out_v);
    TensorMatcher({D})
        .with_dtype<bf16_t>()
        .with_device<kDLCUDA>(device)
        .ensure_alignment(16)
        .verify(img_q_weight)
        .verify(img_k_weight)
        .verify(txt_q_weight)
        .verify(txt_k_weight);
    TensorMatcher({-1, D}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(cos_sin);
    CHECK_HOST(cos_sin.size(0) >= N.unwrap()) << "cos_sin_cache is shorter than joint tokens";

    auto w_tq = txt_q_weight;
    auto w_tk = txt_k_weight;
    auto w_iq = img_q_weight;
    auto w_ik = img_k_weight;
    const int64_t s_txt = NT.unwrap();
    const int64_t s_img = NI.unwrap();
    const int64_t H = heads.unwrap();
    const int64_t s_total = s_txt + s_img;
    const int64_t rows_per_comp = s_total * H;
    if (rows_per_comp > 0) {
      constexpr uint32_t threads = 128;
      constexpr bool sm100 = SGL_CUDA_ARCH == 1000;
      if constexpr (sm100) {
        if (s_total >= 16384 && H >= 24) {
          const dim3 grid(static_cast<unsigned int>(s_total), 1, 1);
          LaunchKernel(grid, threads, device.unwrap())(
              flux_epilogue_token_kernel,
              make_src(txt_q),
              make_src(img_q),
              make_src(txt_k),
              make_src(img_k),
              make_src(txt_v),
              make_src(img_v),
              reinterpret_cast<const bf16*>(w_tq.data_ptr()),
              reinterpret_cast<const bf16*>(w_iq.data_ptr()),
              reinterpret_cast<const bf16*>(w_tk.data_ptr()),
              reinterpret_cast<const bf16*>(w_ik.data_ptr()),
              static_cast<const float*>(cos_sin.data_ptr()),
              static_cast<int32_t>(cos_sin.stride(0)),
              reinterpret_cast<bf16*>(out_q.data_ptr()),
              reinterpret_cast<bf16*>(out_k.data_ptr()),
              reinterpret_cast<bf16*>(out_v.data_ptr()),
              static_cast<int32_t>(s_txt),
              static_cast<int32_t>(s_img),
              static_cast<int32_t>(H),
              static_cast<float>(txt_eps),
              static_cast<float>(img_eps));
          return;
        }
        const auto wide_rows = [](const tvm::ffi::TensorView& t) {
          return (reinterpret_cast<uintptr_t>(t.data_ptr()) & 31) == 0 && (t.stride(0) & 15) == 0 &&
                 (t.stride(1) & 15) == 0;
        };
        const bool wide_aligned = wide_rows(txt_q) && wide_rows(img_q) && wide_rows(txt_k) && wide_rows(img_k) &&
                                  wide_rows(txt_v) && wide_rows(img_v) && wide_rows(out_q) && wide_rows(out_k) &&
                                  wide_rows(out_v) && (reinterpret_cast<uintptr_t>(w_tq.data_ptr()) & 31) == 0 &&
                                  (reinterpret_cast<uintptr_t>(w_tk.data_ptr()) & 31) == 0 &&
                                  (reinterpret_cast<uintptr_t>(w_iq.data_ptr()) & 31) == 0 &&
                                  (reinterpret_cast<uintptr_t>(w_ik.data_ptr()) & 31) == 0 &&
                                  (reinterpret_cast<uintptr_t>(cos_sin.data_ptr()) & 31) == 0 &&
                                  (cos_sin.stride(0) & 7) == 0;
        if (rows_per_comp > 4096 && wide_aligned) {
          const int64_t warps = (rows_per_comp + 3) / 4;
          const int64_t blocks = (warps + threads / 32 - 1) / (threads / 32);
          const dim3 grid(static_cast<unsigned int>(blocks), 3, 1);
          LaunchKernel(grid, threads, device.unwrap())(
              flux_epilogue4w_kernel,
              make_src(txt_q),
              make_src(img_q),
              make_src(txt_k),
              make_src(img_k),
              make_src(txt_v),
              make_src(img_v),
              reinterpret_cast<const bf16*>(w_tq.data_ptr()),
              reinterpret_cast<const bf16*>(w_iq.data_ptr()),
              reinterpret_cast<const bf16*>(w_tk.data_ptr()),
              reinterpret_cast<const bf16*>(w_ik.data_ptr()),
              static_cast<const float*>(cos_sin.data_ptr()),
              static_cast<int32_t>(cos_sin.stride(0)),
              reinterpret_cast<bf16*>(out_q.data_ptr()),
              reinterpret_cast<bf16*>(out_k.data_ptr()),
              reinterpret_cast<bf16*>(out_v.data_ptr()),
              static_cast<int32_t>(s_txt),
              static_cast<int32_t>(s_img),
              static_cast<int32_t>(H),
              static_cast<float>(txt_eps),
              static_cast<float>(img_eps));
          return;
        }
      } else {
        if (H == 6 || H == 12 || H == 24 || H == 32) {
          const int64_t warps = (rows_per_comp + 3) / 4;
          const int64_t blocks = (warps + threads / 32 - 1) / (threads / 32);
          const dim3 grid(static_cast<unsigned int>(blocks), 3, 1);
          auto kernel_fn = &flux_epilogue4_sm103_kernel<6, 12>;
          switch (H) {
            case 6:
              break;
            case 12:
              kernel_fn =
                  s_total >= 16384 ? &flux_epilogue4_sm103_kernel<12, 14> : &flux_epilogue4_sm103_kernel<12, 12>;
              break;
            case 24:
              kernel_fn = s_total >= 4096 ? &flux_epilogue4_sm103_kernel<24, 14> : &flux_epilogue4_sm103_kernel<24, 12>;
              break;
            case 32:
              kernel_fn = &flux_epilogue4_sm103_kernel<32, 12>;
              break;
          }
          LaunchKernel(grid, threads, device.unwrap())(
              kernel_fn,
              make_src(txt_q),
              make_src(img_q),
              make_src(txt_k),
              make_src(img_k),
              make_src(txt_v),
              make_src(img_v),
              reinterpret_cast<const bf16*>(w_tq.data_ptr()),
              reinterpret_cast<const bf16*>(w_iq.data_ptr()),
              reinterpret_cast<const bf16*>(w_tk.data_ptr()),
              reinterpret_cast<const bf16*>(w_ik.data_ptr()),
              static_cast<const float*>(cos_sin.data_ptr()),
              static_cast<int32_t>(cos_sin.stride(0)),
              reinterpret_cast<bf16*>(out_q.data_ptr()),
              reinterpret_cast<bf16*>(out_k.data_ptr()),
              reinterpret_cast<bf16*>(out_v.data_ptr()),
              static_cast<int32_t>(s_txt),
              static_cast<int32_t>(s_img),
              static_cast<int32_t>(H),
              static_cast<float>(txt_eps),
              static_cast<float>(img_eps));
          return;
        }
      }
      if (rows_per_comp <= 4096) {
        const int64_t warps = (rows_per_comp + 1) / 2;
        const int64_t blocks = (warps + threads / 32 - 1) / (threads / 32);
        const dim3 grid(static_cast<unsigned int>(blocks), 3, 1);
        LaunchKernel(grid, threads, device.unwrap())(
            flux_epilogue_kernel,
            make_src(txt_q),
            make_src(img_q),
            make_src(txt_k),
            make_src(img_k),
            make_src(txt_v),
            make_src(img_v),
            reinterpret_cast<const bf16*>(w_tq.data_ptr()),
            reinterpret_cast<const bf16*>(w_iq.data_ptr()),
            reinterpret_cast<const bf16*>(w_tk.data_ptr()),
            reinterpret_cast<const bf16*>(w_ik.data_ptr()),
            static_cast<const float*>(cos_sin.data_ptr()),
            static_cast<int32_t>(cos_sin.stride(0)),
            reinterpret_cast<bf16*>(out_q.data_ptr()),
            reinterpret_cast<bf16*>(out_k.data_ptr()),
            reinterpret_cast<bf16*>(out_v.data_ptr()),
            static_cast<int32_t>(s_txt),
            static_cast<int32_t>(s_img),
            static_cast<int32_t>(H),
            static_cast<float>(txt_eps),
            static_cast<float>(img_eps));
      } else {
        const int64_t warps = (rows_per_comp + 3) / 4;
        const int64_t blocks = (warps + threads / 32 - 1) / (threads / 32);
        const dim3 grid(static_cast<unsigned int>(blocks), 3, 1);
        LaunchKernel(grid, threads, device.unwrap())(
            flux_epilogue4_kernel,
            make_src(txt_q),
            make_src(img_q),
            make_src(txt_k),
            make_src(img_k),
            make_src(txt_v),
            make_src(img_v),
            reinterpret_cast<const bf16*>(w_tq.data_ptr()),
            reinterpret_cast<const bf16*>(w_iq.data_ptr()),
            reinterpret_cast<const bf16*>(w_tk.data_ptr()),
            reinterpret_cast<const bf16*>(w_ik.data_ptr()),
            static_cast<const float*>(cos_sin.data_ptr()),
            static_cast<int32_t>(cos_sin.stride(0)),
            reinterpret_cast<bf16*>(out_q.data_ptr()),
            reinterpret_cast<bf16*>(out_k.data_ptr()),
            reinterpret_cast<bf16*>(out_v.data_ptr()),
            static_cast<int32_t>(s_txt),
            static_cast<int32_t>(s_img),
            static_cast<int32_t>(H),
            static_cast<float>(txt_eps),
            static_cast<float>(img_eps));
      }
    }
  }
};

}  // namespace vibecuda_flux2_qkv_epilogue
}  // namespace sglang
