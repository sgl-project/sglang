# SPDX-License-Identifier: Apache-2.0
"""H147: GLM-5.3-Flash dense MLP (layers 0-2, NVFP4 W4A4, TP shard I = 1536 or 768, H = 4096) at M <= 6, one launch.

Stock decode path (5 launches): fp4_quantize(x) -> mm_fp4 gate_up [M, 2I] bf16 -> silu_and_mul_clamp (limit 10)
-> fp4_quantize(h) -> mm_fp4 down [M, H] bf16 (TP partial; the caller's boundary all-reduces it).

This kernel: 128 CTAs x 256 threads (8 warps), 1 CTA/SM, no clusters.
  - before the PDL wait: every CTA bulk-copies its pre-arranged weight slices into SMEM (CTA c < I/16: 16 gate +
    16 up rows over all K, 80 KB; every CTA: 32 down rows over all I, 30 KB). The weights never depend on the input.
  - after the wait, CTA c < I/16: quantizes x [M, H] to NVFP4 exactly as the stock quantizer (amax/6 * global
    scale -> e4m3 satfinite, rcp.approx.ftz output scale, cvt.rn.satfinite.e2m1x2), dequantizes the (fp4, e4m3)
    pairs to fp16 (exact: <= 6 significant bits), and runs mma.sync m16n8k16 f16 x f16 -> fp32 against the
    dequantized fp16 weights (also exact products), K split over the 8 warps, partials summed in warp order;
    * alpha -> bf16 (the stock GEMM output rounding); clamped SwiGLU exactly as SiluAndMulClampKernel (bf16 clamp,
    ex2/rcp approx ftz, bf16 out); quantizes its 16 h of each token (one NVFP4 block) and publishes the 8 fp4 bytes +
    e4m3 scale as lamport words (tag << 32 | data).
  - every CTA gathers the I/16 blocks x M tokens, dequantizes them to fp16 B fragments, runs its 32 down rows (same
    MMA scheme), * alpha -> bf16 out.
Numerics: the two quantizations are meant to be bitwise equal to the stock ones (checked by the bench); the GEMMs
sum the same exact products in another order (fp32 accumulation order only, Q2).
"""
from __future__ import annotations

import ctypes
import functools
import os
from typing import Optional

import torch

THREADS = 512
NCTA = 128
SOURCE = r"""
typedef unsigned int u32; typedef unsigned long long u64; typedef unsigned short u16; typedef unsigned char u8;
#define H 4096
#ifdef H147_TP16
#define I 768
#else
#define I 1536
#endif
#define NGU (I / 16)              // one gate_up CTA per block of 16 h columns
#define DN_PAIRS (I / 192)        // one down warp pair per 12 K16 steps
#define NCTA 128                  // down CTAs (32 rows each)
#define GU_KS (H / 16)            // 256 k16 steps
#define DN_KS (I / 16)
#define GU_CH_W 8192              // per warp: 2 tiles x 8 kgroups x 32 lanes x 16 B
#define GU_CH_S 2048              // per warp: 2 tiles x 8 kgroups x 8 g x 16 B
#define GU_CH (GU_CH_W + GU_CH_S)
#define DN_CH_W 3072              // per warp: 2 tiles x 3 kgroups x 32 x 16 B
#define DN_CH_S 768
#define DN_CH (DN_CH_W + DN_CH_S)
#define OFF_GU 0
#define OFF_DN (OFF_GU + 8 * GU_CH)          // 81920
#define OFF_XB (OFF_DN + DN_PAIRS * DN_CH)
#define OFF_HB (OFF_XB + GU_KS * 32 * 8)     // +65536
#define OFF_RED (OFF_HB + DN_KS * 32 * 8)    // +24576
#define SMEM_BYTES (OFF_RED + 8 * 2 * 32 * 16)
#ifndef SPINMAX
#define SPINMAX (1 << 24)
#endif
#ifndef EVF
#define EVF 1
#endif
#ifndef TRIG
#define TRIG 1
#endif
#ifndef NTH
#define NTH 256                    // 256: each warp both tiles of its K slice; 512: warp pairs split the two tiles
#endif
#define NW (NTH / 32)
#ifndef CL
#define CL 1                       // >1: clusters of CL CTAs; each quantizes 1/CL of x and writes the B fragments to all
#endif
#ifndef XL
#define XL 1                       // debug: 0 = skip the x loads (timing only)
#endif
#ifndef NOCOPY
#define NOCOPY 0                   // debug: 1 = no weight copies (timing only)
#endif
#ifndef CNT
#define CNT 1                      // producers bump a relaxed counter after publishing; consumers wait on it (1 thread)
#endif                             // before the lamport reads (a hint only: the tags still decide)
#ifndef XMC
#define XMC 0                      // 1: x rows by cluster multicast bulk copy; 0: each CTA bulk-copies all rows
#endif
#ifndef QW
#define QW 0                       // 1: each warp (pair at NTH 512) quantizes only its own K slice of x, no CTA barrier
#endif
#ifndef COPYTS
#define COPYTS 0                   // debug: thread 32 stamps when all weight chunks have landed (TS 14 gu, 15 dn)
#endif
#ifndef BACKOFF
#define BACKOFF 16                 // ns between failed lamport poll rounds (0 = spin)
#endif
#ifndef DNSLEEP
#define DNSLEEP 1                  // down-only CTAs sleep before their first poll round
#endif

struct Params {
  const u16* x; u16* out;
  const u8* wgu; const u8* wdn;
  const float* alpha_gu; const float* alpha_dn; const float* gs_x; const float* gs_h;
  u32* tagw; u64* hx; int* err; u64* ts;
  u8* d_xq; u8* d_xsf; u16* d_gu; u16* d_h; u8* d_hq; u8* d_hsf;
  int M;
};
#define TS2(k) do { if (p.ts) { u64 t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); p.ts[blockIdx.x * 16 + (k)] = t_; } } while (0)
#define TS(k) do { if (p.ts && threadIdx.x == 0) { u64 t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); p.ts[blockIdx.x * 16 + (k)] = t_; } } while (0)

static __device__ __forceinline__ u32 sa(const void* q) { u64 a; asm("cvta.to.shared.u64 %0, %1;" : "=l"(a) : "l"((u64)q)); return (u32)a; }
static __device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float((h & 0xffffu) << 16); }
static __device__ __forceinline__ u16 f2bf(float f) { u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
static __device__ __forceinline__ float rcpa(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
static __device__ __forceinline__ float ex2a(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
static __device__ __forceinline__ float mulz(float a, float b) { float y; asm("mul.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }
static __device__ __forceinline__ float addz(float a, float b) { float y; asm("add.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }
static __device__ __forceinline__ float muln(float a, float b) { float y; asm("mul.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }
// 8 floats -> 4 e2m1x2 bytes (element 2i in the low nibble of byte i), cvt.rn.satfinite as the stock fp32_vec_to_e2m1
static __device__ __forceinline__ u32 e2m1x8(const float* v) {
  u32 r;
  asm("{ .reg .b8 b0, b1, b2, b3;\n"
      " cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1; cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      " cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5; cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      " mov.b32 %0, {b0, b1, b2, b3}; }"
      : "=r"(r) : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
  return r;
}
static __device__ __forceinline__ u32 e4m3(float v) {
  u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.f), "f"(v)); return (u32)(r & 0xffu);
}
static __device__ __forceinline__ float e4m3_f(u32 b) {
  u32 hh; u16 bb = (u16)b; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hh) : "h"(bb));
  float f; u16 lo = (u16)(hh & 0xffffu); asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(lo)); return f;
}
// e4m3 scale byte -> fp16x2 (s, s), exact
static __device__ __forceinline__ u32 sc2(u32 sc8) {
  u32 r; u16 ss = (u16)((sc8 & 0xffu) | ((sc8 & 0xffu) << 8)); asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(ss)); return r;
}
// fp16x2 of the low e2m1x2 byte of `bytes` times the fp16x2 scale, exact
static __device__ __forceinline__ u32 deq2(u32 bytes, u32 s2) {
  u32 r;
  asm("{ .reg .b8 b0, b1, b2, b3; .reg .b32 w; mov.b32 {b0, b1, b2, b3}, %1; cvt.rn.f16x2.e2m1x2 w, b0; mul.rn.f16x2 %0, w, %2; }"
      : "=r"(r) : "r"(bytes), "r"(s2));
  return r;
}
// A fragment: weight word (4 e2m1x2 bytes: row g k-pair q, row g+8 pair q, row g pair q+4, row g+8 pair q+4) and
// scale word (s_g, s_g, s_g8, s_g8)
static __device__ __forceinline__ void afrag(u32 wv, u32 sv, u32& a0, u32& a1, u32& a2, u32& a3) {
  asm("{ .reg .b8 b0, b1, b2, b3; .reg .b16 slo, shi; .reg .b32 flo, fhi, w0, w1, w2, w3;\n"
      " mov.b32 {b0, b1, b2, b3}, %4; mov.b32 {slo, shi}, %5;\n"
      " cvt.rn.f16x2.e4m3x2 flo, slo; cvt.rn.f16x2.e4m3x2 fhi, shi;\n"
      " cvt.rn.f16x2.e2m1x2 w0, b0; cvt.rn.f16x2.e2m1x2 w1, b1; cvt.rn.f16x2.e2m1x2 w2, b2; cvt.rn.f16x2.e2m1x2 w3, b3;\n"
      " mul.rn.f16x2 %0, w0, flo; mul.rn.f16x2 %1, w1, fhi; mul.rn.f16x2 %2, w2, flo; mul.rn.f16x2 %3, w3, fhi; }"
      : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wv), "r"(sv));
}
static __device__ __forceinline__ void mma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ uint4 lds128(u32 a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v;
}
static __device__ __forceinline__ uint2 lds64(u32 a) {
  uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a)); return v;
}
static __device__ __forceinline__ void sts64(u32 a, u32 x, u32 y) {
  asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(a), "r"(x), "r"(y) : "memory");
}
static __device__ __forceinline__ void sts128(u32 a, u32 x, u32 y, u32 z, u32 w) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
static __device__ __forceinline__ void stc128(u32 a, u32 x, u32 y, u32 z, u32 w) {
  asm volatile("st.shared::cluster.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
static __device__ __forceinline__ u32 mapa(u32 a, u32 r) { u32 d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(r)); return d; }
static __device__ __forceinline__ u32 crank() { u32 r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
static __device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
static __device__ __forceinline__ void sts128f(u32 a, float x, float y, float z, float w) {
  asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
static __device__ __forceinline__ float ldsf(u32 a) { float v; asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a)); return v; }
static __device__ __forceinline__ u64 ld_rlx64(const u64* q) { u64 v; asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(q) : "memory"); return v; }
static __device__ __forceinline__ u32 ld_rlx32(const u32* q) { u32 v; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(q) : "memory"); return v; }
static __device__ __forceinline__ void st_rlx64(u64* q, u64 v) { asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(q), "l"(v) : "memory"); }
static __device__ __forceinline__ void st_rlx32(u32* q, u32 v) { asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(q), "r"(v) : "memory"); }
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
#if EVF
  asm volatile("{ .reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0;"
               " cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], pol; }"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
#else
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
#endif
}

// stock NVFP4 block quantization (TRT-LLM cvt_warp_fp16_to_fp4 recipe) of 16 floats (from bf16)
static __device__ __forceinline__ void quant16(const float* v, float gs, u32& lo, u32& hi, u32& sfb) {
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
  const float sfv = muln(gs, muln(amax, rcpa(6.0f)));
  sfb = e4m3(sfv);
  const float sff = e4m3_f(sfb);
  const float os = sff != 0.f ? rcpa(muln(sff, rcpa(gs))) : 0.f;
  float sc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) sc[i] = muln(v[i], os);
  lo = e2m1x8(sc); hi = e2m1x8(sc + 8);
}

// ================= v3 layout (cluster 4, x by multicast bulk copy, M <= 6, 512 threads)
#define SLOTS 6                              // token slots in the B fragments (lanes n*4 + q, n < 6)
#define XR_STRIDE 8224                       // raw x row stride in SMEM (8 KB + 32 B: 2-way bank spread)
#define V3_OFF_XB (OFF_DN + DN_PAIRS * DN_CH)  // x B fragments [256 s][24 lanes] u64, h B fragments alias it
#define V3_OFF_XR (V3_OFF_XB + GU_KS * SLOTS * 32)   // 161792: raw x [6][XR_STRIDE]
#define V3_OFF_RED (V3_OFF_XR + SLOTS * XR_STRIDE)    // 211136
#define V3_SMEM (V3_OFF_RED + 8 * 2 * 32 * 16)        // 219328
static __device__ __forceinline__ void bulk_mc(u32 dst, const void* src, u32 bytes, u32 bar, u16 mask) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "h"(mask) : "memory");
}
static __device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
static __device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }

extern "C" __global__ void __launch_bounds__(512, 1) h147_dense_mlp(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) unsigned char dsm[];
  __shared__ __align__(8) u64 bars[17];
  __shared__ __align__(16) u16 s_gu[2][16][8];
  __shared__ __align__(16) u16 s_h[8][16];
  __shared__ u32 s_tag;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int b = blockIdx.x;
  const int M = p.M;
  const bool gu_cta = b < NGU;               // uniform per cluster (NGU % 4 == 0)
  const u32 base = sa(dsm);
  const int kw = warp >> 1, t0 = warp & 1;   // warp pair kw: K slice; t0: tile (gate / up; down rows 0-15 / 16-31)
  TS(0);
  if (tid == 0) {
    for (int k = 0; k < 17; ++k) mbar_init(sa(&bars[k]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (gu_cta) {
      for (int w = 0; w < 8; ++w) {
        mbar_expect(sa(&bars[w]), GU_CH);
        bulk(base + OFF_GU + w * GU_CH, p.wgu + ((u64)b * 8 + w) * GU_CH, GU_CH, sa(&bars[w]));
      }
    }
    for (int w = 0; w < DN_PAIRS; ++w) {
      mbar_expect(sa(&bars[8 + w]), DN_CH);
      bulk(base + OFF_DN + w * DN_CH, p.wdn + ((u64)b * DN_PAIRS + w) * DN_CH, DN_CH, sa(&bars[8 + w]));
    }
  }
  const float gsx = __ldg(p.gs_x), gsh = __ldg(p.gs_h), agu = __ldg(p.alpha_gu), adn = __ldg(p.alpha_dn);
  if (tid == 0) asm volatile("prefetch.global.L2 [%0];" :: "l"(p.tagw + b));
  __syncthreads();
#if XMC
  if (gu_cta) cl_arrive();
#endif                   // this CTA's x barrier is initialised (peers multicast into it)
  asm volatile("griddepcontrol.wait;" ::: "memory");
  TS(1);
#if TRIG
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  if (gu_cta) {
    // ---------------- x rows -> SMEM (XMC: multicast, rank r issues rows n = r, r + 4; else each CTA all rows)
#if XMC
    cl_wait();
#endif
    if (tid == 0) {
      mbar_expect(sa(&bars[16]), (u32)M * 8192u);
#if XMC
      for (int n = (int)crank(); n < M; n += 4)
        bulk_mc(base + V3_OFF_XR + n * XR_STRIDE, p.x + (u64)n * H, 8192u, sa(&bars[16]), (u16)0xF);
#else
      for (int n = 0; n < M; ++n) bulk(base + V3_OFF_XR + n * XR_STRIDE, p.x + (u64)n * H, 8192u, sa(&bars[16]));
#endif
    }
  }
  if (tid == 0) { const u32 t = ld_rlx32(p.tagw + b) + 1u; s_tag = t; st_rlx32(p.tagw + b, t); }
  if (gu_cta) {
    mbar_wait(sa(&bars[16]), 0);
    TS(8);
    // ---------------- NVFP4 quant of this pair's K slice (s in [32 kw + 16 t0, +16), all tokens) -> fp16 B fragments
#pragma unroll
    for (int it = 0; it < 3; ++it) {
      const int idx = it * 32 + lane, sl = idx / 6, n = idx - sl * 6;
      const int s = kw * 32 + t0 * 16 + sl;
      const u32 dst = base + V3_OFF_XB + (u32)(s * SLOTS + n) * 32;
      if (n < M) {
        const u32 src = base + V3_OFF_XR + n * XR_STRIDE + s * 32;
        const uint4 x0 = lds128(src), x1 = lds128(src + 16);
        float v[16];
        const u32 w[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) { v[2 * i] = bf2f(w[i]); v[2 * i + 1] = bf2f(w[i] >> 16); }
        u32 lo, hi, sf;
        quant16(v, gsx, lo, hi, sf);
        if (p.d_xq && b == 0) {
          ((u32*)(p.d_xq + (u64)n * (H / 2) + s * 8))[0] = lo; ((u32*)(p.d_xq + (u64)n * (H / 2) + s * 8))[1] = hi;
          p.d_xsf[(u64)n * (H / 16) + s] = (u8)sf;
        }
        const u32 s2 = sc2(sf);
        sts128(dst, deq2(lo, s2), deq2(hi, s2), deq2(lo >> 8, s2), deq2(hi >> 8, s2));
        sts128(dst + 16, deq2(lo >> 16, s2), deq2(hi >> 16, s2), deq2(lo >> 24, s2), deq2(hi >> 24, s2));
      } else {
        sts128(dst, 0u, 0u, 0u, 0u); sts128(dst + 16, 0u, 0u, 0u, 0u);
      }
    }
    asm volatile("bar.sync %0, 64;" :: "r"(1 + kw) : "memory");
    TS(2);
    // ---------------- gate_up: pair kw = k steps [32 kw, +32), warp t0 = tile t0
    mbar_wait(sa(&bars[kw]), 0);
    TS(3);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    {
      const u32 cw = base + OFF_GU + kw * GU_CH;
      const int g = lane >> 2;
      const bool bl = lane < 4 * SLOTS;
#pragma unroll 2
      for (int kg = 0; kg < 8; ++kg) {
        const uint4 wq = lds128(cw + ((t0 * 8 + kg) * 32 + lane) * 16);
        const uint4 sq = lds128(cw + GU_CH_W + ((t0 * 8 + kg) * 8 + g) * 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int ks = kw * 32 + kg * 4 + j;
          uint2 bv = make_uint2(0u, 0u);
          if (bl) bv = lds64(base + V3_OFF_XB + (u32)(ks * 4 * SLOTS + lane) * 8);
          const u32 wv = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const u32 sv = j == 0 ? sq.x : j == 1 ? sq.y : j == 2 ? sq.z : sq.w;
          u32 a0, a1, a2, a3;
          afrag(wv, sv, a0, a1, a2, a3);
          mma(acc, a0, a1, a2, a3, bv.x, bv.y);
        }
      }
    }
    sts128f(base + V3_OFF_RED + ((kw * 2 + t0) * 32 + lane) * 16, acc[0], acc[1], acc[2], acc[3]);
    TS(4);
    __syncthreads();
    TS(5);
    if (tid < 256) {
      const int t = tid >> 7, l = (tid >> 2) & 31, i = tid & 3;
      float sum = ldsf(base + V3_OFF_RED + ((0 * 2 + t) * 32 + l) * 16 + i * 4);
#pragma unroll
      for (int w = 1; w < 8; ++w) sum += ldsf(base + V3_OFF_RED + ((w * 2 + t) * 32 + l) * 16 + i * 4);
      const int row = (l >> 2) + (i >= 2 ? 8 : 0), n = (l & 3) * 2 + (i & 1);
      const u16 o = f2bf(sum * agu);
      s_gu[t][row][n] = o;
      if (p.d_gu && n < M) p.d_gu[(u64)n * (2 * I) + t * I + b * 16 + row] = o;
    }
    __syncthreads();
    if (tid < 128) {
      const int n = tid >> 4, r = tid & 15;
      if (n < M) {
        u16 gb = s_gu[0][r][n], ub = s_gu[1][r][n];
        const u16 lim = 0x4120, nlim = 0xC120;  // 10.0, -10.0 in bf16
        asm("min.bf16 %0, %0, %1;" : "+h"(gb) : "h"(lim));
        asm("max.bf16 %0, %0, %1;" : "+h"(ub) : "h"(nlim));
        asm("min.bf16 %0, %0, %1;" : "+h"(ub) : "h"(lim));
        const float gf = bf2f(gb), uf = bf2f(ub);
        const float sig = rcpa(addz(1.0f, ex2a(mulz(gf, -1.44269504088896340736f))));
        const float v = mulz(mulz(gf, sig), uf);
        const u16 hb = f2bf(v);
        s_h[n][r] = hb;
        if (p.d_h) p.d_h[(u64)n * I + b * 16 + r] = hb;
      }
    }
    __syncthreads();
    TS(6);
    if (tid < M) {
      float v[16];
#pragma unroll
      for (int r = 0; r < 16; ++r) v[r] = bf2f(s_h[tid][r]);
      u32 lo, hi, sf;
      quant16(v, gsh, lo, hi, sf);
      const u64 tg = ((u64)s_tag) << 32;
      u64* dst = p.hx + ((u64)b * 8 + tid) * 3;
      st_rlx64(dst + 0, tg | lo); st_rlx64(dst + 1, tg | hi); st_rlx64(dst + 2, tg | sf);
      __syncwarp((1u << M) - 1u);
      if (tid == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(p.tagw + NCTA) : "memory");
      if (tid == 0) TS(7);
      if (p.d_hq) {
        ((u32*)(p.d_hq + (u64)tid * (I / 2) + b * 8))[0] = lo; ((u32*)(p.d_hq + (u64)tid * (I / 2) + b * 8))[1] = hi;
        p.d_hsf[(u64)tid * (I / 16) + b] = (u8)sf;
      }
    }
  }
  // ---------------- gather h: counter hint (1 thread), then lamport reads of the NGU x M entries
  {
    if (tid == 0) {
      const u32 want = s_tag * (u32)NGU; int sp = 0;
      while ((int)(ld_rlx32(p.tagw + NCTA) - want) < 0) { __nanosleep(BACKOFF > 0 ? BACKOFF : 32); if (++sp > SPINMAX) break; }
    }
    __syncthreads();
    const u32 tag = s_tag;
    for (int e = tid; e < NGU * SLOTS; e += 512) {
      const int c = e / SLOTS, n = e - c * SLOTS;
      const u32 dst = base + V3_OFF_XB + (u32)(c * SLOTS + n) * 32;
      if (n < M) {
        const u64* src = p.hx + ((u64)c * 8 + n) * 3;
        u64 w0, w1, w2; int spin = 0;
        for (;;) {
          w0 = ld_rlx64(src); w1 = ld_rlx64(src + 1); w2 = ld_rlx64(src + 2);
          if ((u32)(w0 >> 32) == tag && (u32)(w1 >> 32) == tag && (u32)(w2 >> 32) == tag) break;
          if (++spin > SPINMAX) { if (p.err) atomicAdd(p.err, 1); break; }
        }
        const u32 lo = (u32)w0, hi = (u32)w1, s2 = sc2((u32)w2);
        sts128(dst, deq2(lo, s2), deq2(hi, s2), deq2(lo >> 8, s2), deq2(hi >> 8, s2));
        sts128(dst + 16, deq2(lo >> 16, s2), deq2(hi >> 16, s2), deq2(lo >> 24, s2), deq2(hi >> 24, s2));
      } else {
        sts128(dst, 0u, 0u, 0u, 0u); sts128(dst + 16, 0u, 0u, 0u, 0u);
      }
    }
    TS(9);
  }
  __syncthreads();
  TS(10);
  // ---------------- down: rows [32 b + 16 t0, +16); pair kw = k steps [12 kw, +12)
  if (kw < DN_PAIRS) {
    mbar_wait(sa(&bars[8 + kw]), 0);
    TS(11);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const u32 cw = base + OFF_DN + kw * DN_CH;
    const int g = lane >> 2;
    const bool bl = lane < 4 * SLOTS;
#pragma unroll
    for (int kg = 0; kg < 3; ++kg) {
      const uint4 wq = lds128(cw + ((t0 * 3 + kg) * 32 + lane) * 16);
      const uint4 sq = lds128(cw + DN_CH_W + ((t0 * 3 + kg) * 8 + g) * 16);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int ks = kw * 12 + kg * 4 + j;
        uint2 bv = make_uint2(0u, 0u);
        if (bl) bv = lds64(base + V3_OFF_XB + (u32)(ks * 4 * SLOTS + lane) * 8);
        const u32 wv = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
        const u32 sv = j == 0 ? sq.x : j == 1 ? sq.y : j == 2 ? sq.z : sq.w;
        u32 a0, a1, a2, a3;
        afrag(wv, sv, a0, a1, a2, a3);
        mma(acc, a0, a1, a2, a3, bv.x, bv.y);
      }
    }
    sts128f(base + V3_OFF_RED + ((kw * 2 + t0) * 32 + lane) * 16, acc[0], acc[1], acc[2], acc[3]);
  }
  TS(12);
  __syncthreads();
  if (tid < 256) {
    const int t = tid >> 7, l = (tid >> 2) & 31, i = tid & 3;
    const int row = (l >> 2) + (i >= 2 ? 8 : 0), n = (l & 3) * 2 + (i & 1);
    if (n < M) {
      float sum = ldsf(base + V3_OFF_RED + ((0 * 2 + t) * 32 + l) * 16 + i * 4);
#pragma unroll
      for (int w = 1; w < DN_PAIRS; ++w) sum += ldsf(base + V3_OFF_RED + ((w * 2 + t) * 32 + l) * 16 + i * 4);
      p.out[(u64)n * H + b * 32 + t * 16 + row] = f2bf(sum * adn);
    }
  }
  TS(13);
}
"""

SMEM_BYTES = 219328
GU_CH, DN_CH = 10240, 3840


@functools.lru_cache(maxsize=None)
def _kernel(defs: tuple, width: int = 1536):
    from sgl_nvidia_mega.common import jit

    major, minor = torch.cuda.get_device_capability()
    if width not in (768, 1536) or "H147_TP16" in dict(defs):
        raise ValueError("invalid H147 width or reserved build option")
    if width == 768:
        defs += (("H147_TP16", 1),)
    opts = ["-std=c++17"] + [f"-D{k}={v}" for k, v in defs]
    name = "h147_dense_mlp_v3_" + "_".join(f"{k}{v}" for k, v in defs)
    cubin = jit.compile_source(SOURCE, name, f"sm_{major}{minor}a", tuple(opts))
    smem = SMEM_BYTES - (8 - width // 192) * DN_CH
    return jit.load(cubin, "h147_dense_mlp", (THREADS, 1, 1), smem)


class _Params(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in (
        "x", "out", "wgu", "wdn", "alpha_gu", "alpha_dn", "gs_x", "gs_h", "tagw", "hx", "err", "ts",
        "d_xq", "d_xsf", "d_gu", "d_h", "d_hq", "d_hsf")] + [("M", ctypes.c_int)]


def _frag_words(R: torch.Tensor, S: torch.Tensor, nw: int, nkg: int):
    """R [T, 16, K/2] u8 (T tiles of 16 rows), S [T, 16, K/16] u8 -> per warp chunk [nw, W bytes + S bytes].
    k step s = (w * nkg + kg) * 4 + j. Weight word bytes (row g pair q, row g+8 pair q, row g pair q+4, row g+8
    pair q+4); lane = g * 4 + q. Scale word (s_g, s_g, s_g8, s_g8)."""
    T = R.shape[0]
    ks = R.shape[2] // 8
    assert ks == nw * nkg * 4 and S.shape[2] == ks
    r = R.reshape(T, 2, 8, nw, nkg, 4, 2, 4)        # t, half, g, w, kg, j, hi, q
    r = r.permute(3, 0, 4, 2, 7, 5, 6, 1)           # w, t, kg, g, q, j, hi, half
    W = r.reshape(nw, -1)
    s = S.reshape(T, 2, 8, nw, nkg, 4)              # t, half, g, w, kg, j
    s = s.permute(3, 0, 4, 2, 5, 1).unsqueeze(-1).expand(nw, T, nkg, 8, 4, 2, 2)  # w, t, kg, g, j, half, dup
    Sw = s.reshape(nw, -1)
    return torch.cat([W, Sw], dim=1).contiguous()


def prepare_weights(wg, wu, sg, su, wd, sd):
    """Rank-shard NVFP4 tensors (packed u8 rows, raw linear e4m3 scales as u8):
    wg, wu [I, H/2], sg, su [I, H/16]; wd [H, I/2], sd [H, I/16]. Returns packed gate/up and down chunks."""
    Iw, Hh = wg.shape[0], wg.shape[1] * 2
    assert Iw in (1536, 768) and Hh == 4096 and tuple(wd.shape) == (4096, Iw // 2)
    assert wg.shape == wu.shape and sg.shape == su.shape == (Iw, 256) and sd.shape == (4096, Iw // 16)
    wg, wu, sg, su, wd, sd = (t.view(torch.uint8).contiguous() for t in (wg, wu, sg, su, wd, sd))
    ngu = Iw // 16
    R = torch.stack([wg.view(ngu, 16, Hh // 2), wu.view(ngu, 16, Hh // 2)], dim=1)   # c, t, 16, K/2
    S = torch.stack([sg.view(ngu, 16, Hh // 16), su.view(ngu, 16, Hh // 16)], dim=1)
    gu = torch.stack([_frag_words(R[c], S[c], 8, 8) for c in range(ngu)])            # c, w, GU_CH
    assert gu.shape[-1] == GU_CH
    Rd = wd.view(128, 2, 16, Iw // 2)
    Sd = sd.view(128, 2, 16, Iw // 16)
    dn = torch.stack([_frag_words(Rd[c], Sd[c], Iw // 192, 3) for c in range(128)])
    assert dn.shape[-1] == DN_CH
    return gu.reshape(-1).contiguous(), dn.reshape(-1).contiguous()


def unswizzle_scale(swz: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Inverse of ModelOptFp4LinearMethod's 128x4 scale interleave: [Mp, Kp] -> linear [rows, cols] (u8)."""
    Mp, Kp = swz.shape
    t = swz.view(torch.uint8).reshape(Mp // 128, Kp // 4, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(Mp, Kp)
    return t[:rows, :cols].contiguous()


def defs_from_env() -> tuple:
    """SGLANG_OPT_NVFP4_DENSE_MLP_ONE_LAUNCH_BUILD_OPTIONS='K=V,...' compile-time overrides (EVF, TRIG, SPINMAX)."""
    raw = os.environ.get("SGLANG_OPT_NVFP4_DENSE_MLP_ONE_LAUNCH_BUILD_OPTIONS", "")
    return tuple(sorted((kv.split("=")[0], int(kv.split("=")[1])) for kv in raw.split(",") if kv))


class _State:
    def __init__(self, device):
        self.tagw = torch.zeros(NCTA + 32, dtype=torch.int32, device=device)  # [NCTA] = publish counter
        self.hx = torch.zeros(96 * 8 * 3, dtype=torch.int64, device=device)
        self.err = torch.zeros(2, dtype=torch.int32, device=device)


_STATES: dict = {}


def state(device, width: int = 1536) -> _State:
    # Each launch increments the shared publication counter by width / 16.
    k = (torch.device(device).index, width)
    st = _STATES.get(k)
    if st is None:
        st = _STATES[k] = _State(device)
    return st


class H147DenseMlp:
    MAX_M = 6

    def __init__(self, wgu, wdn, alpha_gu, alpha_dn, gs_x, gs_h, defs: tuple = ()):
        self.wgu, self.wdn = wgu, wdn
        f = lambda t: t.detach().to(torch.float32).reshape(1).contiguous()
        self.alpha_gu, self.alpha_dn, self.gs_x, self.gs_h = f(alpha_gu), f(alpha_dn), f(gs_x), f(gs_h)
        self.defs = tuple(sorted(dict(defs).items()))
        width = wgu.numel() // (8 * GU_CH) * 16
        if (
            width not in (768, 1536) or wgu.numel() != width // 16 * 8 * GU_CH
            or wdn.numel() != NCTA * (width // 192) * DN_CH
            or wgu.dtype != torch.uint8 or wdn.dtype != torch.uint8
            or not wgu.is_contiguous() or not wdn.is_contiguous() or wdn.device != wgu.device
        ):
            raise ValueError("invalid H147 packed weights")
        self.st = state(wgu.device, width)
        self.ts = None
        self.kernel = _kernel(self.defs, width)

    def __call__(self, x: torch.Tensor, out: Optional[torch.Tensor] = None, dbg: Optional[dict] = None):
        from sgl_nvidia_mega.common import jit

        M = x.shape[0]
        assert 1 <= M <= self.MAX_M and x.shape[1] == 4096 and x.dtype == torch.bfloat16 and x.is_contiguous()
        if out is None:
            out = torch.empty((M, 4096), dtype=torch.bfloat16, device=x.device)
        P = _Params()
        st = self.st
        for n, t in (("x", x), ("out", out), ("wgu", self.wgu), ("wdn", self.wdn), ("alpha_gu", self.alpha_gu),
                     ("alpha_dn", self.alpha_dn), ("gs_x", self.gs_x), ("gs_h", self.gs_h), ("tagw", st.tagw),
                     ("hx", st.hx), ("err", st.err)):
            setattr(P, n, t.data_ptr())
        P.ts = 0 if self.ts is None else self.ts.data_ptr()
        for n in ("d_xq", "d_xsf", "d_gu", "d_h", "d_hq", "d_hsf"):
            t = None if dbg is None else dbg.get(n)
            setattr(P, n, 0 if t is None else t.data_ptr())
        P.M = M
        jit.launch(self.kernel, (NCTA, 1, 1), [P], torch.cuda.current_stream().cuda_stream,
                   cluster=(4, 1, 1) if dict(self.defs).get("XMC", 0) else None)
        return out
