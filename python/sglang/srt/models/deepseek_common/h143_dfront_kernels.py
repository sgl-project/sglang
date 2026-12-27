# SPDX-License-Identifier: Apache-2.0
"""H143 DFRONT: the MTP draft layer's attention front at M = 1 (draft decode d1..d4), two PDL launches.

  FA (front_a): input_layernorm (RMSNorm 4096) folded into the fused q/kv_a GEMV [2048 x 4096] (BF16, replicated).
      NCTA_A CTAs x 256 threads; CTA b owns rows [b*RA, b*RA + RA) (RA = 2048 / NCTA_A), bulk-copied into SMEM before
      griddepcontrol.wait. After the wait every CTA reads the 4096-wide hidden, reduces its sum of squares itself and
      normalizes it in SMEM (bf16, as the served norm writes it), then dots its rows (fp32) -> bf16 latent [2048].
  FB (qprep): q_a_layernorm (1536) + q_b (8 heads x 256 rows x K 1536 on this rank) + the absorbed w_kc bmm
      (per head [256] x [256 x 512]) + the BF16 -> E4M3 q cast, and on one extra CTA kv_a_layernorm (512) + the
      E4M3 KV write. NH x G CTAs + 1; CTA (h, g) owns q_b rows h*256 + g*RB (RB = 256 / G) and w_kc[h] columns
      [g*CB, g*CB + CB) (CB = 512 / G), both bulk-copied into SMEM before the wait. q_nope rows are exchanged inside
      the head as lamport words (tag16 << 16 | bf16) in global memory; tags come from a per-CTA launch counter
      (CUDA-graph replay safe, no resets). The lamport wait needs the G CTAs of a head co-resident (they are: nothing
      they wait for depends on a later kernel).
Numerics: fp32 accumulation in another order than the served FI split-K GEMVs / nvjet bmm / flashinfer norms
(Q2: accumulation order only); bf16 roundings at the served points (normed hidden, latent, normed q/kv, q_nope,
absorbed q); E4M3 casts replicate c10::Float8_e4m3fn (round-to-nearest-even, >= 480 -> NaN) bit for bit.
"""
from __future__ import annotations

import ctypes
import functools

import torch

HID, QA, KVA, DN = 4096, 1536, 512, 256

SOURCE = r"""
typedef unsigned int u32; typedef unsigned long long u64; typedef unsigned short u16; typedef unsigned char u8;
#define HID 4096
#define QA 1536
#define KVA 512
#define DN 256
#define NT 256

struct PA {
  const u16* x; const u16* wn; const u16* w; u16* out; u64* ts; float eps; int donorm;  // donorm 0: x is already normed
};
struct PB {
  const u16* lat;      // [2048] bf16 latent from FA: q_a [0, 1536), kv [1536, 2048)
  const u16* wqn; const u16* wkvn;   // q_a_layernorm [1536], kv_a_layernorm [512]
  const u16* wqb;      // [NH*256, 1536] rows of this rank
  const u16* wkc;      // [NH][512 c][256 k] (c-major copy of w_kc)
  u8* qout;            // [NH * 512] e4m3
  u8* kv;              // KV pool base (e4m3)
  const long long* loc;  // out_cache_loc [1]
  u16* qnope_out;      // optional [NH*256] bf16 (debug / check), may be 0
  u16* kvn_out;        // optional [512] bf16 normed kv (debug), may be 0
  u32* tagw;           // [grid] per-CTA launch counter
  u32* hx;             // [NH*256] lamport words
  u64* ts;
  long long kv_stride; // bytes per token slot
  float eps_q; float eps_kv;
  int nh; int loc_i32;
};
#define TS(P, k) do { if ((P).ts && threadIdx.x == 0) { u64 t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); (P).ts[blockIdx.x * 8 + (k)] = t_; } } while (0)

static __device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float((h & 0xffffu) << 16); }
static __device__ __forceinline__ u32 f2bf(float f) { u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(f)); return (u32)h; }
static __device__ __forceinline__ u32 sa(const void* p) { u64 a; asm("cvta.to.shared.u64 %0, %1;" : "=l"(a) : "l"((u64)p)); return (u32)a; }
static __device__ __forceinline__ float dot2(u32 w, u32 x, float a) {
  a = fmaf(__uint_as_float(x << 16), __uint_as_float(w << 16), a);
  return fmaf(__uint_as_float(x & 0xffff0000u), __uint_as_float(w & 0xffff0000u), a);
}
static __device__ __forceinline__ float dot8(const uint4& w, const uint4& x, float a) {
  a = dot2(w.x, x.x, a); a = dot2(w.y, x.y, a); a = dot2(w.z, x.z, a); return dot2(w.w, x.w, a);
}
static __device__ __forceinline__ uint4 lds128(u32 a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v;
}
static __device__ __forceinline__ uint4 ldg_v4(const void* p) {
  uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory"); return v;
}
static __device__ __forceinline__ uint4 ldg_nc(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
static __device__ __forceinline__ uint4 ldv_v4(const u32* p) {
  uint4 v; asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory"); return v;
}
static __device__ __forceinline__ u32 ld_rlx32(const u32* p) { u32 v; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
static __device__ __forceinline__ void st_rlx32(u32* p, u32 v) { asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
static __device__ __forceinline__ void mbar_init(u32 a, u32 n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }
static __device__ __forceinline__ void mbar_expect(u32 a, u32 b) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(b) : "memory"); }
static __device__ __forceinline__ void mbar_wait(u32 a, u32 ph) {
  u32 ok = 0;
  while (!ok) {
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                 : "=r"(ok) : "r"(a), "r"(ph) : "memory");
  }
}
static __device__ __forceinline__ void bulk(u32 dst, const void* src, u32 bytes, u32 bar) {
  asm volatile("{ .reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0;"
               " cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], pol; }"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
static __device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
static __device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

// c10::detail::fp8e4m3fn_from_fp32_value, bit for bit
static __device__ __forceinline__ u32 f2e4m3(float f) {
  const u32 fp8_max = 1087u << 20;
  const u32 denorm_mask = 141u << 23;
  u32 fb = __float_as_uint(f);
  u32 result;
  const u32 sign = fb & 0x80000000u;
  fb ^= sign;
  if (fb >= fp8_max) {
    result = 0x7f;
  } else if (fb < (121u << 23)) {
    fb = __float_as_uint(__uint_as_float(fb) + __uint_as_float(denorm_mask));
    result = (fb - denorm_mask) & 0xff;
  } else {
    u32 mant_odd = (fb >> 20) & 1;
    fb += ((u32)(7 - 127) << 23) + 0x7FFFF;
    fb += mant_odd;
    result = (fb >> 20) & 0xff;
  }
  return result | (sign >> 24);
}

static __device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
// block-wide sum over NT threads; every thread gets the total (fixed order: warps 0..7)
static __device__ __forceinline__ float block_sum(float v, float* red) {
  v = warp_sum(v);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < NT / 32; ++i) t += red[i];
  return t;
}

// Served rmsnorm_kernel order (sglang jit rmsnorm.cuh, decode schedule, bf16, Blackwell): TPR threads per row,
// VPT 32-byte vectors per thread at element (i*TPR + t)*16; acc0 over even, acc1 over odd elements (i outer, pair j
// inner, fma); xor-butterfly warp sum of acc0 + acc1; warps summed in order from 0; r = rsqrtf(sum * (1/D) + eps);
// out = bf16((x * w) * r). Threads t < TPR of the calling CTA play the served threads; the result is bitwise.
template <int D, int TPR, int VPT>
static __device__ __forceinline__ float served_rstd(const u32 (&xv)[VPT * 8], float eps, float* red) {
  const int t = threadIdx.x;
  float acc0 = 0.f, acc1 = 0.f;
  if (t < TPR) {
#pragma unroll
    for (int i = 0; i < VPT * 8; ++i) {
      const float e0 = bf2f(xv[i]), e1 = bf2f(xv[i] >> 16);
      acc0 = fmaf(e0, e0, acc0); acc1 = fmaf(e1, e1, acc1);
    }
  }
  float sm_ = warp_sum(acc0 + acc1);
  __syncthreads();
  if ((t & 31) == 0 && t < TPR) red[t >> 5] = sm_;
  __syncthreads();
  float sum = 0.f;
#pragma unroll
  for (int w = 0; w < TPR / 32; ++w) sum += red[w];
  return rsqrtf(sum * (1.0f / (float)D) + eps);
}
static __device__ __forceinline__ u32 norm2(u32 x, u32 w, float r) {
  const u32 lo = f2bf((bf2f(x) * bf2f(w)) * r), hi = f2bf((bf2f(x >> 16) * bf2f(w >> 16)) * r);
  return lo | (hi << 16);
}

// ------------------------------------------------------------------ FA
// dyn smem: [RA*HID bf16 weights][HID bf16 xn][32 f32 red][8 B mbar]
extern "C" __global__ void __launch_bounds__(NT, 1) h143_front_a(const PA p) {
  extern __shared__ __align__(128) unsigned char sm[];
  u16* ws = (u16*)sm;
  u16* xn = (u16*)(sm + RA * HID * 2);
  float* red = (float*)(sm + RA * HID * 2 + HID * 2);
  u64* bar = (u64*)(sm + RA * HID * 2 + HID * 2 + 128);
  const int t = threadIdx.x;
  const u32 b = sa(bar);
  if (t == 0) {
    mbar_init(b, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    mbar_expect(b, RA * HID * 2);
    const unsigned char* src = (const unsigned char*)(p.w + (size_t)blockIdx.x * RA * HID);
    for (int c = 0; c < RA * HID * 2; c += 16384) bulk(sa(sm) + c, src + c, 16384, b);
  }
  // served schedule for D = 4096: 128 threads x 2 vectors; thread t < 128 holds elements (i*128 + t)*16 .. +16
  u32 wn[16];
  if (t < 128) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint4 v = ldg_nc(p.wn + (i * 128 + t) * 16), u = ldg_nc(p.wn + (i * 128 + t) * 16 + 8);
      wn[8 * i + 0] = v.x; wn[8 * i + 1] = v.y; wn[8 * i + 2] = v.z; wn[8 * i + 3] = v.w;
      wn[8 * i + 4] = u.x; wn[8 * i + 5] = u.y; wn[8 * i + 6] = u.z; wn[8 * i + 7] = u.w;
    }
  }
#if TRIG_A_EARLY
  pdl_trigger();
#endif
  TS(p, 0);
  pdl_wait();
  TS(p, 1);
  u32 xv[16];
  if (t < 128) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint4 v = ldg_v4(p.x + (i * 128 + t) * 16), u = ldg_v4(p.x + (i * 128 + t) * 16 + 8);
      xv[8 * i + 0] = v.x; xv[8 * i + 1] = v.y; xv[8 * i + 2] = v.z; xv[8 * i + 3] = v.w;
      xv[8 * i + 4] = u.x; xv[8 * i + 5] = u.y; xv[8 * i + 6] = u.z; xv[8 * i + 7] = u.w;
    }
  }
  const float r = p.donorm ? served_rstd<HID, 128, 2>(xv, p.eps, red) : 0.f;
  if (t < 128) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      u32 o[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) o[j] = p.donorm ? norm2(xv[8 * i + j], wn[8 * i + j], r) : xv[8 * i + j];
      uint4* d = (uint4*)(xn + (i * 128 + t) * 16);
      d[0] = make_uint4(o[0], o[1], o[2], o[3]); d[1] = make_uint4(o[4], o[5], o[6], o[7]);
    }
  }
  __syncthreads();
  mbar_wait(b, 0);
  TS(p, 2);
  // RA rows over 8 warps (RA / 8 rows per warp, interleaved), lane l reads 16 B vectors v*32 + l, 4 chains per row
  const int w = t >> 5, l = t & 31;
  constexpr int RW = RA / 8;
  float acc[RW][4];
#pragma unroll
  for (int k = 0; k < RW; ++k) { acc[k][0] = acc[k][1] = acc[k][2] = acc[k][3] = 0.f; }
  const u32 xr = sa(xn);
#pragma unroll
  for (int v = 0; v < HID / 256; ++v) {
    const uint4 xq = lds128(xr + (v * 32 + l) * 16);
#pragma unroll
    for (int k = 0; k < RW; ++k) {
      const uint4 wv = lds128(sa(ws + (w + 8 * k) * HID) + (v * 32 + l) * 16);
      acc[k][v & 3] = dot8(wv, xq, acc[k][v & 3]);
    }
  }
#pragma unroll
  for (int k = 0; k < RW; ++k) {
    float a_ = (acc[k][0] + acc[k][1]) + (acc[k][2] + acc[k][3]);
    a_ = warp_sum(a_);
    if (l == 0) p.out[blockIdx.x * RA + w + 8 * k] = (u16)f2bf(a_);
  }
#if !TRIG_A_EARLY
  pdl_trigger();
#endif
  TS(p, 3);
}

// ------------------------------------------------------------------ FB
// dyn smem: [RB*QA bf16 q_b rows][CB*DN bf16 w_kc cols][QA bf16 qn][DN bf16 qnope][32 f32 red][8 B mbar]
#define SB_W1 (RB * QA * 2)
#define SB_W2 (CB * DN * 2)
#define SB_QN (SB_W1 + SB_W2)
#define SB_QP (SB_QN + QA * 2)
#define SB_RED (SB_QP + DN * 2)
#define SB_BAR (SB_RED + 128)
extern "C" __global__ void __launch_bounds__(NT, 1) h143_qprep(const PB p) {
  extern __shared__ __align__(128) unsigned char sm[];
  const int t = threadIdx.x, w = t >> 5, l = t & 31;
  const int nq = p.nh * G;
  float* red = (float*)(sm + SB_RED);
  // per-CTA launch tag
  __shared__ u32 tag_s;
  if (t == 0) {
    const u32 c = p.tagw[blockIdx.x] + 1u;
    p.tagw[blockIdx.x] = c;
    tag_s = (c % 65535u) + 1u;
  }
  if (blockIdx.x == nq) {
    // ---------------- KV CTA: kv_a_layernorm (512, served schedule 32 threads x 1 vector) + E4M3 KV write
    u32 wk[8];
    if (t < 32) {
      const uint4 v = ldg_nc(p.wkvn + t * 16), u = ldg_nc(p.wkvn + t * 16 + 8);
      wk[0] = v.x; wk[1] = v.y; wk[2] = v.z; wk[3] = v.w; wk[4] = u.x; wk[5] = u.y; wk[6] = u.z; wk[7] = u.w;
    }
#if TRIG_B_EARLY
    pdl_trigger();
#endif
    pdl_wait();
    TS(p, 1);
    u32 xv[8];
    if (t < 32) {
      const uint4 v = ldg_v4(p.lat + QA + t * 16), u = ldg_v4(p.lat + QA + t * 16 + 8);
      xv[0] = v.x; xv[1] = v.y; xv[2] = v.z; xv[3] = v.w; xv[4] = u.x; xv[5] = u.y; xv[6] = u.z; xv[7] = u.w;
    }
    const float r = served_rstd<KVA, 32, 1>(xv, p.eps_kv, red);
    if (t < 32) {
      u32 o[8], e[4];
#pragma unroll
      for (int j = 0; j < 8; ++j) o[j] = norm2(xv[j], wk[j], r);
      if (p.kvn_out) {
        uint4* d = (uint4*)(p.kvn_out + t * 16);
        d[0] = make_uint4(o[0], o[1], o[2], o[3]); d[1] = make_uint4(o[4], o[5], o[6], o[7]);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        e[j] = f2e4m3(bf2f(o[2 * j])) | (f2e4m3(bf2f(o[2 * j] >> 16)) << 8) | (f2e4m3(bf2f(o[2 * j + 1])) << 16) |
               (f2e4m3(bf2f(o[2 * j + 1] >> 16)) << 24);
      }
      const long long slot = p.loc_i32 ? (long long)((const int*)p.loc)[0] : p.loc[0];
      if (slot != 0) *(uint4*)(p.kv + slot * p.kv_stride + t * 16) = make_uint4(e[0], e[1], e[2], e[3]);
    }
#if !TRIG_B_EARLY
    pdl_trigger();
#endif
    TS(p, 3);
    return;
  }
  const int h = blockIdx.x / G, g = blockIdx.x % G;
  u64* bar = (u64*)(sm + SB_BAR);
  const u32 b = sa(bar);
  if (t == 0) {
    mbar_init(b, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    mbar_expect(b, SB_W1 + SB_W2);
    const unsigned char* s1 = (const unsigned char*)(p.wqb + ((size_t)h * DN + g * RB) * QA);
    for (int c = 0; c < SB_W1; c += 12288) bulk(sa(sm) + c, s1 + c, (SB_W1 - c) < 12288 ? (SB_W1 - c) : 12288, b);
    const unsigned char* s2 = (const unsigned char*)(p.wkc + ((size_t)h * 512 + g * CB) * DN);
    for (int c = 0; c < SB_W2; c += 16384) bulk(sa(sm) + SB_W1 + c, s2 + c, (SB_W2 - c) < 16384 ? (SB_W2 - c) : 16384, b);
  }
  // q_a_layernorm, served schedule for 1536: 96 threads x 1 vector
  u32 wq[8];
  if (t < 96) {
    const uint4 v = ldg_nc(p.wqn + t * 16), u = ldg_nc(p.wqn + t * 16 + 8);
    wq[0] = v.x; wq[1] = v.y; wq[2] = v.z; wq[3] = v.w; wq[4] = u.x; wq[5] = u.y; wq[6] = u.z; wq[7] = u.w;
  }
#if TRIG_B_EARLY
  pdl_trigger();
#endif
  TS(p, 0);
  pdl_wait();
  TS(p, 1);
  u32 qv[8];
  if (t < 96) {
    const uint4 v = ldg_v4(p.lat + t * 16), u = ldg_v4(p.lat + t * 16 + 8);
    qv[0] = v.x; qv[1] = v.y; qv[2] = v.z; qv[3] = v.w; qv[4] = u.x; qv[5] = u.y; qv[6] = u.z; qv[7] = u.w;
  }
  const float r = served_rstd<QA, 96, 1>(qv, p.eps_q, red);
  if (t < 96) {
    u32 o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = norm2(qv[j], wq[j], r);
    uint4* d = (uint4*)(sm + SB_QN + t * 32);
    d[0] = make_uint4(o[0], o[1], o[2], o[3]); d[1] = make_uint4(o[4], o[5], o[6], o[7]);
  }
  __syncthreads();
  mbar_wait(b, 0);
  TS(p, 2);
  const u32 tag = tag_s;
  // q_b: RB rows over 8 warps (interleaved), K = 1536 = 6 x 32 lanes x 8, 2 chains per row
  {
    constexpr int RW = RB / 8;
    float acc[RW][2];
#pragma unroll
    for (int k = 0; k < RW; ++k) { acc[k][0] = acc[k][1] = 0.f; }
    const u32 xr = sa(sm + SB_QN);
#pragma unroll
    for (int v = 0; v < QA / 256; ++v) {
      const uint4 xq = lds128(xr + (v * 32 + l) * 16);
#pragma unroll
      for (int k = 0; k < RW; ++k) {
        const uint4 wv = lds128(sa(sm) + (w + 8 * k) * QA * 2 + (v * 32 + l) * 16);
        acc[k][v & 1] = dot8(wv, xq, acc[k][v & 1]);
      }
    }
#pragma unroll
    for (int k = 0; k < RW; ++k) {
      const float a_ = warp_sum(acc[k][0] + acc[k][1]);
      if (l == 0) {
        const int row = w + 8 * k;
        const u32 hb = f2bf(a_);
        st_rlx32(p.hx + h * DN + g * RB + row, (tag << 16) | hb);
        if (p.qnope_out) p.qnope_out[h * DN + g * RB + row] = (u16)hb;
      }
    }
  }
  // gather the head's 256 q_nope: warp 0, 8 words per lane, volatile vector polls with backoff
  if (w == 0) {
    const u32* src = p.hx + h * DN + l * 8;
    uint4 a0, a1;
    for (;;) {
      a0 = ldv_v4(src); a1 = ldv_v4(src + 4);
      const bool ok = ((a0.x >> 16) == tag) & ((a0.y >> 16) == tag) & ((a0.z >> 16) == tag) & ((a0.w >> 16) == tag) &
                      ((a1.x >> 16) == tag) & ((a1.y >> 16) == tag) & ((a1.z >> 16) == tag) & ((a1.w >> 16) == tag);
      if (ok) break;
      __nanosleep(POLL_NS);
    }
    const u32 q0 = (a0.x & 0xffffu) | (a0.y << 16), q1 = (a0.z & 0xffffu) | (a0.w << 16);
    const u32 q2 = (a1.x & 0xffffu) | (a1.y << 16), q3 = (a1.z & 0xffffu) | (a1.w << 16);
    *(uint4*)(sm + SB_QP + l * 16) = make_uint4(q0, q1, q2, q3);
  }
  __syncthreads();
  TS(p, 3);
  // absorbed q: CB columns over 8 warps, K = 256 = 32 lanes x 8
  for (int c = w; c < CB; c += NT / 32) {
    const uint4 wv = lds128(sa(sm) + SB_W1 + c * DN * 2 + l * 16), xv = lds128(sa(sm + SB_QP) + l * 16);
    float acc = dot8(wv, xv, 0.f);
    acc = warp_sum(acc);
    if (l == 0) p.qout[h * 512 + g * CB + c] = (u8)f2e4m3(bf2f(f2bf(acc)));
  }
#if !TRIG_B_EARLY
  pdl_trigger();
#endif
  TS(p, 4);
}

// ------------------------------------------------------------------ FB, clustered (G = 8, one 8-CTA cluster per head)
// grid 8 * (nh + 1), cluster 8. Cluster h < nh, rank r: q_b rows h*256 + r*32 .. +32, the first 16 in REGISTERS
// (warp w rows 2w, 2w+1, lane l vectors l + 32 i, i < 6) and the last 16 in SMEM, plus w_kc[h] cols r*64 .. +64 in
// SMEM, all loaded before the PDL wait (sized to co-reside with FA: ~84 KB SMEM, ~110 regs). q_nope exchanged by DSMEM stores into every rank's qp[256] + one cluster barrier. Cluster nh,
// rank 0: kv norm + E4M3 KV write (no cluster barriers in that cluster).
static __device__ __forceinline__ u32 mapa(u32 a, u32 rank) { u32 r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
static __device__ __forceinline__ void st_cl64(u32 a, u32 x, u32 y) { asm volatile("st.shared::cluster.v2.u32 [%0], {%1, %2};" :: "r"(a), "r"(x), "r"(y) : "memory"); }
static __device__ __forceinline__ void st_cl32(u32 a, u32 x) { asm volatile("st.shared::cluster.u32 [%0], %1;" :: "r"(a), "r"(x) : "memory"); }
static __device__ __forceinline__ void cl_arrive_rlx() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
static __device__ __forceinline__ void cl_arrive_rel() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
static __device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
static __device__ __forceinline__ u32 cl_rank() { u32 r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
#define SC_W2 0
#define SC_W1 (64 * DN * 2)
#define SC_QN (SC_W1 + 16 * QA * 2)
#define SC_QP (SC_QN + QA * 2)
#define SC_RED (SC_QP + DN * 2)
#define SC_BAR (SC_RED + 128)
extern "C" __global__ void __launch_bounds__(NT, 1) h143_qprep_c(const PB p) {
  extern __shared__ __align__(128) unsigned char sm[];
  const int t = threadIdx.x, w = t >> 5, l = t & 31;
  float* red = (float*)(sm + SC_RED);
  const int h = blockIdx.x >> 3;
  const u32 r8 = cl_rank();
  if (h == p.nh) {
    if (r8 != 0) return;
    u32 wk[8];
    if (t < 32) {
      const uint4 v = ldg_nc(p.wkvn + t * 16), u = ldg_nc(p.wkvn + t * 16 + 8);
      wk[0] = v.x; wk[1] = v.y; wk[2] = v.z; wk[3] = v.w; wk[4] = u.x; wk[5] = u.y; wk[6] = u.z; wk[7] = u.w;
    }
#if TRIG_B_EARLY
    pdl_trigger();
#endif
    pdl_wait();
    TS(p, 1);
    u32 xv[8];
    if (t < 32) {
      const uint4 v = ldg_v4(p.lat + QA + t * 16), u = ldg_v4(p.lat + QA + t * 16 + 8);
      xv[0] = v.x; xv[1] = v.y; xv[2] = v.z; xv[3] = v.w; xv[4] = u.x; xv[5] = u.y; xv[6] = u.z; xv[7] = u.w;
    }
    const float r = served_rstd<KVA, 32, 1>(xv, p.eps_kv, red);
    if (t < 32) {
      u32 o[8], e[4];
#pragma unroll
      for (int j = 0; j < 8; ++j) o[j] = norm2(xv[j], wk[j], r);
      if (p.kvn_out) {
        uint4* d = (uint4*)(p.kvn_out + t * 16);
        d[0] = make_uint4(o[0], o[1], o[2], o[3]); d[1] = make_uint4(o[4], o[5], o[6], o[7]);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        e[j] = f2e4m3(bf2f(o[2 * j])) | (f2e4m3(bf2f(o[2 * j] >> 16)) << 8) | (f2e4m3(bf2f(o[2 * j + 1])) << 16) |
               (f2e4m3(bf2f(o[2 * j + 1] >> 16)) << 24);
      }
      const long long slot = p.loc_i32 ? (long long)((const int*)p.loc)[0] : p.loc[0];
      if (slot != 0) *(uint4*)(p.kv + slot * p.kv_stride + t * 16) = make_uint4(e[0], e[1], e[2], e[3]);
    }
#if !TRIG_B_EARLY
    pdl_trigger();
#endif
    TS(p, 3);
    return;
  }
  cl_arrive_rlx();  // start barrier (every rank's SMEM is live before any DSMEM store); waited on before the stores
  u64* bar = (u64*)(sm + SC_BAR);
  const u32 b = sa(bar);
  if (t == 0) {
    mbar_init(b, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    mbar_expect(b, 64 * DN * 2 + 16 * QA * 2);
    const unsigned char* s2 = (const unsigned char*)(p.wkc + ((size_t)h * 512 + r8 * 64) * DN);
    bulk(sa(sm) + SC_W2, s2, 16384, b);
    bulk(sa(sm) + SC_W2 + 16384, s2 + 16384, 16384, b);
    // q_b local rows 16 .. 31 -> SMEM (48 KB)
    const unsigned char* s1 = (const unsigned char*)(p.wqb + ((size_t)h * DN + r8 * 32 + 16) * QA);
    for (int c = 0; c < 16 * QA * 2; c += 12288) bulk(sa(sm) + SC_W1 + c, s1 + c, 12288, b);
  }
  // q_b local rows 0 .. 15 -> registers: warp w rows 2w, 2w + 1; it also owns SMEM rows 16 + 2w, 17 + 2w
  uint4 wr[2][6];
  {
    const u16* base = p.wqb + ((size_t)h * DN + r8 * 32 + 2 * w) * QA;
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int i = 0; i < 6; ++i) wr[j][i] = ldg_nc(base + j * QA + (l + 32 * i) * 8);
  }
  u32 wq[8];
  if (t < 96) {
    const uint4 v = ldg_nc(p.wqn + t * 16), u = ldg_nc(p.wqn + t * 16 + 8);
    wq[0] = v.x; wq[1] = v.y; wq[2] = v.z; wq[3] = v.w; wq[4] = u.x; wq[5] = u.y; wq[6] = u.z; wq[7] = u.w;
  }
#if TRIG_B_EARLY
  pdl_trigger();
#endif
  TS(p, 0);
  pdl_wait();
  TS(p, 1);
  u32 qv[8];
  if (t < 96) {
    const uint4 v = ldg_v4(p.lat + t * 16), u = ldg_v4(p.lat + t * 16 + 8);
    qv[0] = v.x; qv[1] = v.y; qv[2] = v.z; qv[3] = v.w; qv[4] = u.x; qv[5] = u.y; qv[6] = u.z; qv[7] = u.w;
  }
  const float r = served_rstd<QA, 96, 1>(qv, p.eps_q, red);
  if (t < 96) {
    u32 o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = norm2(qv[j], wq[j], r);
    uint4* d = (uint4*)(sm + SC_QN + t * 32);
    d[0] = make_uint4(o[0], o[1], o[2], o[3]); d[1] = make_uint4(o[4], o[5], o[6], o[7]);
  }
  __syncthreads();
  TS(p, 2);
  // q_b dot: 2 register rows + 2 SMEM rows per warp, 2 chains per row
  mbar_wait(b, 0);
  TS(p, 5);
  float acc[4][2];
#pragma unroll
  for (int j = 0; j < 4; ++j) { acc[j][0] = acc[j][1] = 0.f; }
  const u32 xr = sa(sm + SC_QN);
  const u32 wsr = sa(sm + SC_W1) + (2 * w) * QA * 2;
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    const uint4 xq = lds128(xr + (l + 32 * i) * 16);
    acc[0][i & 1] = dot8(wr[0][i], xq, acc[0][i & 1]);
    acc[1][i & 1] = dot8(wr[1][i], xq, acc[1][i & 1]);
    acc[2][i & 1] = dot8(lds128(wsr + (l + 32 * i) * 16), xq, acc[2][i & 1]);
    acc[3][i & 1] = dot8(lds128(wsr + QA * 2 + (l + 32 * i) * 16), xq, acc[3][i & 1]);
  }
  u32 hb[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) hb[j] = f2bf(warp_sum(acc[j][0] + acc[j][1]));
  const u32 lo = hb[0] | (hb[1] << 16), hi = hb[2] | (hb[3] << 16);
  const int ra = r8 * 32 + 2 * w, rb_ = r8 * 32 + 16 + 2 * w;  // rows (in the head) of lo and hi
  if (p.qnope_out && l == 0) {
    *(u32*)(p.qnope_out + h * DN + ra) = lo; *(u32*)(p.qnope_out + h * DN + rb_) = hi;
  }
  TS(p, 6);
  cl_wait();  // start barrier
  if (l < 8) {
    st_cl32(mapa(sa(sm + SC_QP + ra * 2), (u32)l), lo);
    st_cl32(mapa(sa(sm + SC_QP + rb_ * 2), (u32)l), hi);
  }
  cl_arrive_rel();
  cl_wait();
  TS(p, 3);
  // absorbed q: 64 cols; thread t: col t / 4, k quarter t % 4 (8 vectors, bank-staggered order), 2-step reduce
  {
    const int c = t >> 2, q = t & 3;
    const u32 wb = sa(sm) + SC_W2 + c * DN * 2 + q * 128, xb = sa(sm + SC_QP) + q * 128;
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int v = (i + c + 2 * q) & 7;
      const float d = dot8(lds128(wb + v * 16), lds128(xb + v * 16), 0.f);
      if (i & 1) a1 += d; else a0 += d;
    }
    float a_ = a0 + a1;
    a_ += __shfl_xor_sync(0xffffffffu, a_, 1);
    a_ += __shfl_xor_sync(0xffffffffu, a_, 2);
    if (q == 0) p.qout[h * 512 + r8 * 64 + c] = (u8)f2e4m3(bf2f(f2bf(a_)));
  }
#if !TRIG_B_EARLY
  pdl_trigger();
#endif
  TS(p, 4);
}

// ---- FB, clustered, KV in a 9th warp of cluster 0 (for 16 heads: no extra cluster)
static __device__ __forceinline__ void nb_sync() { asm volatile("bar.sync 1, 256;" ::: "memory"); }  // the 8 q warps
// served rstd over NT q-thread CTA part with the named barrier (same order as served_rstd)
template <int D, int TPR, int VPT>
static __device__ __forceinline__ float served_rstd_nb(const u32 (&xv)[VPT * 8], float eps, float* red) {
  const int t = threadIdx.x;
  float acc0 = 0.f, acc1 = 0.f;
  if (t < TPR) {
#pragma unroll
    for (int i = 0; i < VPT * 8; ++i) {
      const float e0 = bf2f(xv[i]), e1 = bf2f(xv[i] >> 16);
      acc0 = fmaf(e0, e0, acc0); acc1 = fmaf(e1, e1, acc1);
    }
  }
  float sm_ = warp_sum(acc0 + acc1);
  nb_sync();
  if ((t & 31) == 0 && t < TPR) red[t >> 5] = sm_;
  nb_sync();
  float sum = 0.f;
#pragma unroll
  for (int w = 0; w < TPR / 32; ++w) sum += red[w];
  return rsqrtf(sum * (1.0f / (float)D) + eps);
}
// 288 threads: warps 0..7 the head's q work; warp 8 of cluster 0 rank 0 does kv norm + the E4M3 KV write (the other
// ranks' warp 8 only joins the cluster barriers). Grid 8 * nh, cluster 8 (no extra cluster: TP4's 16 heads fit 2
// clusters per GPC next to FA).
extern "C" __global__ void __launch_bounds__(NT + 32, 2) h143_qprep_k(const PB p) {  // <= 112 regs: 3 warps per SMSP next to FA
  extern __shared__ __align__(128) unsigned char sm[];
  const int t = threadIdx.x, w = t >> 5, l = t & 31;
  float* red = (float*)(sm + SC_RED);
  const int h = blockIdx.x >> 3;
  const u32 r8 = cl_rank();
  if (w == 8) {
    cl_arrive_rlx();
    if (h == 0 && r8 == 0) {
      u32 wk[8];
      {
        const uint4 v = ldg_nc(p.wkvn + l * 16), u = ldg_nc(p.wkvn + l * 16 + 8);
        wk[0] = v.x; wk[1] = v.y; wk[2] = v.z; wk[3] = v.w; wk[4] = u.x; wk[5] = u.y; wk[6] = u.z; wk[7] = u.w;
      }
#if TRIG_B_EARLY
      pdl_trigger();
#endif
      pdl_wait();
      u32 xv[8];
      {
        const uint4 v = ldg_v4(p.lat + QA + l * 16), u = ldg_v4(p.lat + QA + l * 16 + 8);
        xv[0] = v.x; xv[1] = v.y; xv[2] = v.z; xv[3] = v.w; xv[4] = u.x; xv[5] = u.y; xv[6] = u.z; xv[7] = u.w;
      }
      // served schedule for 512: 32 threads x 1 vector, one warp: sum = warp_sum(acc0 + acc1) (warps 0..0)
      float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float e0 = bf2f(xv[i]), e1 = bf2f(xv[i] >> 16);
        acc0 = fmaf(e0, e0, acc0); acc1 = fmaf(e1, e1, acc1);
      }
      float sum = 0.f;
      sum += warp_sum(acc0 + acc1);
      const float r = rsqrtf(sum * (1.0f / (float)KVA) + p.eps_kv);
      u32 o[8], e[4];
#pragma unroll
      for (int j = 0; j < 8; ++j) o[j] = norm2(xv[j], wk[j], r);
      if (p.kvn_out) {
        uint4* d = (uint4*)(p.kvn_out + l * 16);
        d[0] = make_uint4(o[0], o[1], o[2], o[3]); d[1] = make_uint4(o[4], o[5], o[6], o[7]);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        e[j] = f2e4m3(bf2f(o[2 * j])) | (f2e4m3(bf2f(o[2 * j] >> 16)) << 8) | (f2e4m3(bf2f(o[2 * j + 1])) << 16) |
               (f2e4m3(bf2f(o[2 * j + 1] >> 16)) << 24);
      }
      const long long slot = p.loc_i32 ? (long long)((const int*)p.loc)[0] : p.loc[0];
      if (slot != 0) *(uint4*)(p.kv + slot * p.kv_stride + l * 16) = make_uint4(e[0], e[1], e[2], e[3]);
      if (p.ts && l == 0) { u64 t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); p.ts[blockIdx.x * 8 + 7] = t_; }
    }
    cl_wait();
    cl_arrive_rel();
    cl_wait();
#if !TRIG_B_EARLY
    pdl_trigger();
#endif
    return;
  }
  cl_arrive_rlx();  // start barrier (every rank's SMEM is live before any DSMEM store); waited on before the stores
  u64* bar = (u64*)(sm + SC_BAR);
  const u32 b = sa(bar);
  if (t == 0) {
    mbar_init(b, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    mbar_expect(b, 64 * DN * 2 + 16 * QA * 2);
    const unsigned char* s2 = (const unsigned char*)(p.wkc + ((size_t)h * 512 + r8 * 64) * DN);
    bulk(sa(sm) + SC_W2, s2, 16384, b);
    bulk(sa(sm) + SC_W2 + 16384, s2 + 16384, 16384, b);
    // q_b local rows 16 .. 31 -> SMEM (48 KB)
    const unsigned char* s1 = (const unsigned char*)(p.wqb + ((size_t)h * DN + r8 * 32 + 16) * QA);
    for (int c = 0; c < 16 * QA * 2; c += 12288) bulk(sa(sm) + SC_W1 + c, s1 + c, 12288, b);
  }
  // q_b local rows 0 .. 15 -> registers: warp w rows 2w, 2w + 1; it also owns SMEM rows 16 + 2w, 17 + 2w
  uint4 wr[2][6];
  {
    const u16* base = p.wqb + ((size_t)h * DN + r8 * 32 + 2 * w) * QA;
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int i = 0; i < 6; ++i) wr[j][i] = ldg_nc(base + j * QA + (l + 32 * i) * 8);
  }
  u32 wq[8];
  if (t < 96) {
    const uint4 v = ldg_nc(p.wqn + t * 16), u = ldg_nc(p.wqn + t * 16 + 8);
    wq[0] = v.x; wq[1] = v.y; wq[2] = v.z; wq[3] = v.w; wq[4] = u.x; wq[5] = u.y; wq[6] = u.z; wq[7] = u.w;
  }
#if TRIG_B_EARLY
  pdl_trigger();
#endif
  TS(p, 0);
  pdl_wait();
  TS(p, 1);
  u32 qv[8];
  if (t < 96) {
    const uint4 v = ldg_v4(p.lat + t * 16), u = ldg_v4(p.lat + t * 16 + 8);
    qv[0] = v.x; qv[1] = v.y; qv[2] = v.z; qv[3] = v.w; qv[4] = u.x; qv[5] = u.y; qv[6] = u.z; qv[7] = u.w;
  }
  const float r = served_rstd_nb<QA, 96, 1>(qv, p.eps_q, red);
  if (t < 96) {
    u32 o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = norm2(qv[j], wq[j], r);
    uint4* d = (uint4*)(sm + SC_QN + t * 32);
    d[0] = make_uint4(o[0], o[1], o[2], o[3]); d[1] = make_uint4(o[4], o[5], o[6], o[7]);
  }
  nb_sync();
  TS(p, 2);
  // q_b dot: 2 register rows + 2 SMEM rows per warp, 2 chains per row
  mbar_wait(b, 0);
  TS(p, 5);
  float acc[4][2];
#pragma unroll
  for (int j = 0; j < 4; ++j) { acc[j][0] = acc[j][1] = 0.f; }
  const u32 xr = sa(sm + SC_QN);
  const u32 wsr = sa(sm + SC_W1) + (2 * w) * QA * 2;
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    const uint4 xq = lds128(xr + (l + 32 * i) * 16);
    acc[0][i & 1] = dot8(wr[0][i], xq, acc[0][i & 1]);
    acc[1][i & 1] = dot8(wr[1][i], xq, acc[1][i & 1]);
    acc[2][i & 1] = dot8(lds128(wsr + (l + 32 * i) * 16), xq, acc[2][i & 1]);
    acc[3][i & 1] = dot8(lds128(wsr + QA * 2 + (l + 32 * i) * 16), xq, acc[3][i & 1]);
  }
  u32 hb[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) hb[j] = f2bf(warp_sum(acc[j][0] + acc[j][1]));
  const u32 lo = hb[0] | (hb[1] << 16), hi = hb[2] | (hb[3] << 16);
  const int ra = r8 * 32 + 2 * w, rb_ = r8 * 32 + 16 + 2 * w;  // rows (in the head) of lo and hi
  if (p.qnope_out && l == 0) {
    *(u32*)(p.qnope_out + h * DN + ra) = lo; *(u32*)(p.qnope_out + h * DN + rb_) = hi;
  }
  TS(p, 6);
  cl_wait();  // start barrier
  if (l < 8) {
    st_cl32(mapa(sa(sm + SC_QP + ra * 2), (u32)l), lo);
    st_cl32(mapa(sa(sm + SC_QP + rb_ * 2), (u32)l), hi);
  }
  cl_arrive_rel();
  cl_wait();
  TS(p, 3);
  // absorbed q: 64 cols; thread t: col t / 4, k quarter t % 4 (8 vectors, bank-staggered order), 2-step reduce
  {
    const int c = t >> 2, q = t & 3;
    const u32 wb = sa(sm) + SC_W2 + c * DN * 2 + q * 128, xb = sa(sm + SC_QP) + q * 128;
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int v = (i + c + 2 * q) & 7;
      const float d = dot8(lds128(wb + v * 16), lds128(xb + v * 16), 0.f);
      if (i & 1) a1 += d; else a0 += d;
    }
    float a_ = a0 + a1;
    a_ += __shfl_xor_sync(0xffffffffu, a_, 1);
    a_ += __shfl_xor_sync(0xffffffffu, a_, 2);
    if (q == 0) p.qout[h * 512 + r8 * 64 + c] = (u8)f2e4m3(bf2f(f2bf(a_)));
  }
#if !TRIG_B_EARLY
  pdl_trigger();
#endif
  TS(p, 4);
}

// ------------------------------------------------------------------ bench predecessor (hop-shaped)
extern "C" __global__ void h143_pred(u64* ts, unsigned ns, int trig_early, const uint4* src, uint4* dst, int n16) {
  extern __shared__ __align__(128) unsigned char sm[];
  if (trig_early) pdl_trigger();
  pdl_wait();
  u64 t0, t1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1)); sm[threadIdx.x] = (u8)t1; } while (t1 - t0 < ns);
  if (dst && blockIdx.x == 0) for (int i = threadIdx.x; i < n16; i += blockDim.x) dst[i] = src[i];  // the hop's output
  if (ts && threadIdx.x == 0) ts[blockIdx.x] = t1;
}
"""


@functools.lru_cache(maxsize=None)
def _kernels(nh: int, ncta_a: int, g: int, trig_a_early: int, trig_b_early: int, poll_ns: int = 0, clu: int = 0):
    from sgl_nvidia_mega.common import jit

    ra = 2048 // ncta_a
    rb, cb = DN // g, 512 // g
    assert ra * ncta_a == 2048 and rb * g == DN and cb * g == 512 and (ra * HID * 2) % 16384 == 0
    major, minor = torch.cuda.get_device_capability()
    opts = ("-std=c++17", f"-DRA={ra}", f"-DG={g}", f"-DRB={rb}", f"-DCB={cb}", f"-DPOLL_NS={poll_ns}",
            f"-DTRIG_A_EARLY={trig_a_early}", f"-DTRIG_B_EARLY={trig_b_early}")
    name = f"h143_dfront_v6_a{ncta_a}_g{g}_t{trig_a_early}{trig_b_early}_p{poll_ns}"
    cubin = jit.compile_source(SOURCE, name, f"sm_{major}{minor}a", opts)
    smem_a = ra * HID * 2 + HID * 2 + 128 + 16
    smem_b = rb * QA * 2 + cb * DN * 2 + QA * 2 + DN * 2 + 128 + 16
    ka = jit.load(cubin, "h143_front_a", (256, 1, 1), smem_a)
    if clu:
        # clu 1: auto (KV cluster while 8 * (nh + 1) CTAs fit two clusters per GPC next to FA, i.e. nh <= 8; else
        # KV in a 9th warp); 2: KV cluster; 3: KV warp
        assert g == 8
        kvw = clu == 3 or (clu == 1 and nh > 8)
        sm_c = 64 * DN * 2 + 16 * QA * 2 + QA * 2 + DN * 2 + 128 + 16
        kb = jit.load(cubin, "h143_qprep_k", (288, 1, 1), sm_c) if kvw else jit.load(cubin, "h143_qprep_c", (256, 1, 1), sm_c)
    else:
        kb = jit.load(cubin, "h143_qprep", (256, 1, 1), smem_b)
    kp = jit.load(cubin, "h143_pred", (256, 1, 1), 78 * 1024)
    cu = jit.driver()
    A = cu.CUfunction_attribute
    for k in (ka, kb, kp):  # max shared carveout, so FA / FB / the predecessor can co-reside on one SM
        jit.check(cu.cuFuncSetAttribute(k.function, A.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100), "carveout")
    return ka, kb, kp


class _PA(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("x", "wn", "w", "out", "ts")] + [("eps", ctypes.c_float),
                                                                                 ("donorm", ctypes.c_int)]


class _PB(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in (
        "lat", "wqn", "wkvn", "wqb", "wkc", "qout", "kv", "loc", "qnope_out", "kvn_out", "tagw", "hx", "ts")] + [
        ("kv_stride", ctypes.c_longlong), ("eps_q", ctypes.c_float), ("eps_kv", ctypes.c_float), ("nh", ctypes.c_int),
        ("loc_i32", ctypes.c_int)]


def _p(t):
    return 0 if t is None else t.data_ptr()


class DFront:
    """Holds the weights in the kernels' layouts and the lamport/tag state; one instance per draft layer."""

    def __init__(self, w_in_norm, w_qkva, w_qn, w_kvn, w_qb, w_kc, *, eps=1e-5, eps_q=1e-5, eps_kv=1e-5,
                 ncta_a=128, g=16, trig_a_early=1, trig_b_early=1, poll_ns=0, clu=0):
        # w_qkva [2048, 4096]; w_qb [nh*256, 1536]; w_kc logical [nh, 256 k, 512 c] (any strides)
        dev = w_qkva.device
        self.nh = w_qb.shape[0] // DN
        assert w_qkva.shape == (QA + KVA, HID) and w_qb.shape == (self.nh * DN, QA)
        assert tuple(w_kc.shape) == (self.nh, DN, 512)
        self.w_in_norm = w_in_norm.contiguous()
        self.w_qkva = w_qkva.contiguous()
        self.w_qn, self.w_kvn = w_qn.contiguous(), w_kvn.contiguous()
        self.w_qb = w_qb.contiguous()
        self.w_kc_t = w_kc.transpose(1, 2).contiguous()  # [nh, 512 c, 256 k]
        self.eps, self.eps_q, self.eps_kv = float(eps), float(eps_q), float(eps_kv)
        self.cfg = (self.nh, ncta_a, g, int(trig_a_early), int(trig_b_early), int(poll_ns), int(clu))
        self.clu = int(clu)
        kvw = int(clu) == 3 or (int(clu) == 1 and self.nh > 8)
        self.grid_b = (8 * self.nh if kvw else 8 * (self.nh + 1)) if clu else self.nh * g + 1
        self.ncta_a, self.g = ncta_a, g
        self.tagw = torch.zeros(self.nh * g + 8, dtype=torch.int32, device=dev)
        self.hx = torch.zeros(self.nh * DN, dtype=torch.int32, device=dev)
        self.lat = torch.empty(QA + KVA, dtype=torch.bfloat16, device=dev)
        self.ts_a = None
        self.ts_b = None
        _kernels(*self.cfg)

    def front_a(self, x, stream=None, donorm=True):
        from sgl_nvidia_mega.common import jit

        ka, _, _ = _kernels(*self.cfg)
        s = torch.cuda.current_stream().cuda_stream if stream is None else stream
        assert x.dtype == torch.bfloat16 and x.numel() == HID and x.is_contiguous()
        A = _PA(x=_p(x), wn=_p(self.w_in_norm), w=_p(self.w_qkva), out=_p(self.lat), ts=_p(self.ts_a), eps=self.eps,
                donorm=int(bool(donorm)))
        jit.launch(ka, (self.ncta_a, 1, 1), [A], s)
        return self.lat

    def qprep(self, qout, kv, loc, kv_stride, *, qnope_out=None, kvn_out=None, stream=None):
        from sgl_nvidia_mega.common import jit

        _, kb, _ = _kernels(*self.cfg)
        s = torch.cuda.current_stream().cuda_stream if stream is None else stream
        assert qout.dtype == torch.uint8 and qout.numel() == self.nh * 512 and kv.dtype == torch.uint8
        B = _PB(lat=_p(self.lat), wqn=_p(self.w_qn), wkvn=_p(self.w_kvn), wqb=_p(self.w_qb), wkc=_p(self.w_kc_t),
                qout=_p(qout), kv=_p(kv), loc=_p(loc), qnope_out=_p(qnope_out), kvn_out=_p(kvn_out),
                tagw=_p(self.tagw), hx=_p(self.hx), ts=_p(self.ts_b), kv_stride=int(kv_stride),
                eps_q=self.eps_q, eps_kv=self.eps_kv, nh=self.nh, loc_i32=int(loc.dtype == torch.int32))
        if self.clu:
            jit.launch(kb, (self.grid_b, 1, 1), [B], s, cluster=(8, 1, 1))
        else:
            jit.launch(kb, (self.grid_b, 1, 1), [B], s)

    def __call__(self, x, qout, kv, loc, kv_stride, *, qnope_out=None, kvn_out=None, stream=None):
        lat = self.front_a(x, stream)
        self.qprep(qout, kv, loc, kv_stride, qnope_out=qnope_out, kvn_out=kvn_out, stream=stream)
        return lat


def pred(ns: int, trig_early: int, ts=None, ctas: int = 129, cfg=(8, 128, 16, 1, 1, 0, 0), src=None, dst=None):
    from sgl_nvidia_mega.common import jit

    _, _, kp = _kernels(*cfg)
    s = torch.cuda.current_stream().cuda_stream
    n16 = 0 if dst is None else dst.numel() * dst.element_size() // 16
    jit.launch(kp, (ctas, 1, 1), [ctypes.c_void_p(_p(ts)), ctypes.c_uint(ns), ctypes.c_int(trig_early),
                                  ctypes.c_void_p(_p(src)), ctypes.c_void_p(_p(dst)), ctypes.c_int(n16)], s)


def regs(k):
    from sgl_nvidia_mega.common import jit

    cu = jit.driver()
    A = cu.CUfunction_attribute
    out = []
    for at in (A.CU_FUNC_ATTRIBUTE_NUM_REGS, A.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES):
        r = cu.cuFuncGetAttribute(at, k.function)
        out.append(int(r[1]) if isinstance(r, tuple) else int(r))
    return tuple(out)
