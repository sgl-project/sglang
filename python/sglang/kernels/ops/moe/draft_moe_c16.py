# SPDX-License-Identifier: Apache-2.0
"""H117: draft (MTP layer 45, BF16 experts) routed MoE at M = 1, TP8 shard (IL = 256), one launch.

128 CTAs x 288 threads (8 compute warps + 1 bulk-copy warp), 16 CTAs per routed slot, no clusters (GB300 has only
7 co-resident 16-CTA clusters; v1 needed 8):
  - router (ROUTER=1): CTA b computes 2-3 of the 288 fp32 logits in tiny_simt's exact order (lane t: elements
    [16t, 16t + 16), fma per element, xor-butterfly in the warp, the 8 warps summed in order: bit-identical to the
    served tiny_gemm_bf16), weights held in registers from before the PDL wait. The logits are exchanged as lamport
    words (tag << 32 | bits); every CTA routes (tanh sigmoid, + bias, top-8, sum by butterfly, w*scale/sum).
    ROUTER=0 reads served fp32 logits instead.
  - the 16 CTAs of slot s take its expert. CTA rank r streams shuffled gate_up rows [32r, 32r + 32) over all K
    (64 x 4 KB bulk copies through an NS x 8 KB ring) and the down rows [256r, 256r + 256) (4 x 32 KB bulk copies,
    held in SMEM), applies the clamped SwiGLU on its 16 (gate, up) pairs, publishes the bf16 activations as lamport
    words (tag16 << 16 | h), gathers the slot's 256, then computes its 256 down rows and stores bf16 gemm2 rows.
Outputs match H82 / trtllm_bf16_moe(do_finalize=False): gemm2 rows [8, 4096] in slot order (identity permuted
indices), bf16 expert weights. Tags come from a per-CTA launch counter (no resets; CUDA-graph replay safe). The
lamport waits need all 128 CTAs co-resident (1 CTA/SM, 152 SMs).
Numerics: fp32 accumulation in another K order than trtllm-gen (accumulation order only); bf16 roundings at the
served points (activation, rows); logits bitwise.
"""
from __future__ import annotations

import ctypes
import functools
import os
from typing import Optional

import torch

HID, NE, TOPK = 4096, 288, 8
IL = 256
Q = 16
THREADS = 288

SOURCE = r"""
typedef unsigned int u32; typedef unsigned long long u64; typedef unsigned short u16;
#define HID 4096
#define NE 288
#define TOPK 8
#define IL 256
#define CPS 16                      // CTAs per slot
#define NCTA (CPS * TOPK)           // 128
#define NT 256
#define GUR (2 * IL / CPS)          // 32 shuffled gate_up rows per CTA
#define GU_KB 64
#ifndef CH_KB
#define CH_KB 2                     // K blocks (4 KB each for this CTA's 32 rows) per ring chunk
#endif
#ifndef TMAT
#define TMAT 0                      // 1: gate_up chunks by one 4D tensor-map copy (box 64 x 32 rows x CH_KB) instead of 4 KB bulk copies
#endif
#define NCH (GU_KB / CH_KB)
#define CH_BYTES (CH_KB * GUR * 128)
#define DNR (HID / CPS)             // 256 down rows per CTA
#define DN_KB (IL / 64)             // 4
#define DN_KB_BYTES (DNR * 128)     // 32 KB
#ifndef NS
#define NS 10
#endif
#ifndef DNA
#define DNA NS
#endif
#ifndef ROUTER
#define ROUTER 1
#endif
#ifndef SIG
#define SIG 1
#endif
#ifndef WSUM
#define WSUM 1
#endif
#ifndef WF
#define WF 1
#endif
#ifndef ACT
#define ACT 0
#endif
#ifndef EVF
#define EVF 0
#endif
#ifndef SPINMAX
#define SPINMAX 0
#endif
#ifndef DKM
#define DKM 0
#endif
#ifndef BIAS_RND
#define BIAS_RND 0
#endif
#ifndef LGB
#define LGB 0
#endif
#define SPIN_GUARD(k) if (SPINMAX && ++spin_ > SPINMAX) { if (p.err) atomicAdd(p.err + (k), 1); break; }
#define OFF_RING (DN_KB * DN_KB_BYTES)
#define OFF_X (OFF_RING + NS * CH_BYTES)
#define DYN_BYTES (OFF_X + HID * 2)

struct Params {
  const u16* x; const u16* gate_w; const float* logits; const void* bias;
  const u16* w13; const u16* w2; const int* gu_tab; const int* dn_rows;
  u16* out; void* wout; int* dbg; float* lg_out; u64* ts;
  u32* tagw;        // [NCTA] per-CTA launch tag (each CTA reads and bumps its own)
  u64* lgx;         // [NE] lamport (tag << 32 | logit bits)
  u32* hx;          // [TOPK][IL] lamport (tag16 << 16 | bf16 h)
  int* err;         // debug (SPINMAX > 0): [2] bounded-spin timeouts (logits, h)
  float scale; float limit;
};
#define TS(k) do { if (p.ts && threadIdx.x == 0) { u64 t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); p.ts[blockIdx.x * 8 + (k)] = t_; } } while (0)

static __device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float((h & 0xffffu) << 16); }
static __device__ __forceinline__ u32 f2bf(float f) { u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(f)); return (u32)h; }
static __device__ __forceinline__ u32 sa(const void* p) { u64 a; asm("cvta.to.shared.u64 %0, %1;" : "=l"(a) : "l"((u64)p)); return (u32)a; }
// one fp32 fma per element, low half first; x first (tiny_simt dot_product_vec order)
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
static __device__ __forceinline__ void sts128(u32 a, const uint4& v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
static __device__ __forceinline__ uint4 ldg_nc(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
static __device__ __forceinline__ u64 ld_rlx64(const u64* p) { u64 v; asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
static __device__ __forceinline__ u32 ld_rlx32(const u32* p) { u32 v; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
static __device__ __forceinline__ void st_rlx64(u64* p, u64 v) { asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
static __device__ __forceinline__ void st_rlx32(u32* p, u32 v) { asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
static __device__ __forceinline__ float sigm(float x) {
#if SIG == 0
  return 1.0f / (1.0f + expf(-x));
#else
  return 0.5f * tanhf(0.5f * x) + 0.5f;
#endif
}
static __device__ __forceinline__ float act_fn(float g, float u, float lim) {
  g = fminf(g, lim); u = fminf(fmaxf(u, -lim), lim);
#if ACT == 0
  return g / (1.0f + __expf(-g)) * u;
#elif ACT == 1
  return g * (1.0f / (1.0f + expf(-g))) * u;
#else
  return __fdividef(g, 1.0f + __expf(-g)) * u;
#endif
}
static __device__ __forceinline__ u32 okey(float v) {
  u32 b = __float_as_uint(v == 0.f ? 0.f : v);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
static __device__ __forceinline__ void mbar_init(u32 a, u32 n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }
static __device__ __forceinline__ void mbar_expect(u32 a, u32 b) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(b) : "memory"); }
static __device__ __forceinline__ void mbar_arrive(u32 a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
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
#define BARC() asm volatile("bar.sync 1, 256;" ::: "memory")

struct __align__(64) TMap { u64 v[16]; };
static __device__ __forceinline__ void tma4(u32 dst, const TMap* tm, int c0, int c1, int c2, int c3, u32 bar) {
#if EVF
  asm volatile("{ .reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0;"
               " cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4, %5}], [%6], pol; }"
               :: "r"(dst), "l"((u64)tm), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(bar) : "memory");
#else
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5}], [%6];"
               :: "r"(dst), "l"((u64)tm), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(bar) : "memory");
#endif
}

extern "C" __global__ void __launch_bounds__(THREADS, 1) h117_draft_moe(const __grid_constant__ Params p, const __grid_constant__ TMap tm) {
  extern __shared__ __align__(1024) unsigned char dsm[];
  __shared__ __align__(8) u64 full[NS], empty[NS], dbar[DN_KB];
  __shared__ float s_part[3][8];
  __shared__ float s_row[GUR];
  __shared__ __align__(16) u16 s_h[IL];
  __shared__ int s_dn[DNR];
  __shared__ int s_tab[16];
  __shared__ int s_id[TOPK];
  __shared__ u32 s_tag;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int b = blockIdx.x, rank = b % CPS, slot = b / CPS;
  const u32 dbase = sa(dsm), ring = dbase + OFF_RING, xsa = dbase + OFF_X;
  // router rows of this CTA: b < 32 -> 3 rows from 3b, else 2 rows from 96 + 2 (b - 32)
  const int nr = b < 32 ? 3 : 2, r0 = b < 32 ? 3 * b : 96 + 2 * (b - 32);
  TS(0);
  // ---------------- before the PDL wait: barriers, tables, bias, router weights (registers)
  if (warp == 8) {
    if (lane == 0) {
      for (int s = 0; s < NS; ++s) { mbar_init(sa(&full[s]), 1); mbar_init(sa(&empty[s]), 8); }
      for (int k = 0; k < DN_KB; ++k) mbar_init(sa(&dbar[k]), 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#if TMAT
      asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tm) : "memory");
#endif
    }
  } else {
    s_dn[tid] = p.dn_rows[rank * DNR + tid];
    if (tid < 16) s_tab[tid] = p.gu_tab[(2 * rank + (tid >> 3)) * 8 + (tid & 7)];
  }
#if ROUTER
  uint4 rw[3][2];
  if (warp < 8) {
#pragma unroll
    for (int i = 0; i < 3; ++i) if (i < nr) {
      rw[i][0] = ldg_nc(p.gate_w + (u64)(r0 + i) * HID + tid * 16);
      rw[i][1] = ldg_nc(p.gate_w + (u64)(r0 + i) * HID + tid * 16 + 8);
    }
  }
#endif
  float bsv[9];
  if (warp == 0) {
#pragma unroll
    for (int qq = 0; qq < 9; ++qq) {
#if BIAS_BF16
      bsv[qq] = bf2f(((const u16*)p.bias)[lane + 32 * qq]);
#elif BIAS_RND
      // trtllm-gen DeepSeek routing: biasVal = OutputT(bias) with OutputT = bf16 (the routing output type)
      bsv[qq] = bf2f(f2bf(((const float*)p.bias)[lane + 32 * qq]));
#else
      bsv[qq] = ((const float*)p.bias)[lane + 32 * qq];
#endif
    }
  }
  __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");
  TS(1);
  uint4 x0, x1;
  if (warp < 8) {
    x0 = ((const uint4*)p.x)[2 * tid]; x1 = ((const uint4*)p.x)[2 * tid + 1];
    sts128(xsa + tid * 32, x0); sts128(xsa + tid * 32 + 16, x1);
  } else if (lane == 0) {
    // this CTA's launch tag (only this CTA touches tagw[b]; the previous launch has completed)
    const u32 t = ld_rlx32(p.tagw + b) + 1u; s_tag = t; st_rlx32(p.tagw + b, t);
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#if ROUTER
  // ---------------- router: nr logits, tiny_simt order (lane t: elements [16t, 16t + 16), warps in order)
  if (warp < 8) {
#pragma unroll
    for (int i = 0; i < 3; ++i) if (i < nr) {
      float acc = 0.f;
      acc = dot8(rw[i][0], x0, acc); acc = dot8(rw[i][1], x1, acc);
#pragma unroll
      for (int m = 16; m >= 1; m >>= 1) acc = acc + __shfl_xor_sync(0xffffffffu, acc, m);
      if (lane == 0) s_part[i][warp] = acc;
    }
  }
  __syncthreads();   // s_part and s_tag
  if (tid < nr) {
    float a0 = s_part[tid][0];
#pragma unroll
    for (int w = 1; w < 8; ++w) a0 += s_part[tid][w];
    st_rlx64(p.lgx + r0 + tid, ((u64)s_tag << 32) | __float_as_uint(a0));
    if (p.lg_out) p.lg_out[r0 + tid] = a0;
  }
  TS(2);
#endif
  // ---------------- routing (warp 0 of every CTA)
  if (warp == 0) {
    float lg[9];
#pragma unroll
    for (int qq = 0; qq < 9; ++qq) {
      const int idx = lane + 32 * qq;
#if !ROUTER
      lg[qq] = p.logits[idx];
#endif
    }
#if ROUTER
    {
      const u32 tag = s_tag;
      u32 pend = 0x1ffu; int spin_ = 0;
      while (pend) {
        u64 v[9];
#pragma unroll
        for (int qq = 0; qq < 9; ++qq) if (pend & (1u << qq)) v[qq] = ld_rlx64(p.lgx + lane + 32 * qq);
#pragma unroll
        for (int qq = 0; qq < 9; ++qq)
          if ((pend & (1u << qq)) && (u32)(v[qq] >> 32) == tag) { lg[qq] = __uint_as_float((u32)v[qq]); pend &= ~(1u << qq); }
        if (pend) { SPIN_GUARD(0) }
      }
    }
#endif
    float sg[9]; u32 key[9];
#if LGB
#pragma unroll
    for (int qq = 0; qq < 9; ++qq) lg[qq] = bf2f(f2bf(lg[qq]));   // probe: logits as bf16 before the sigmoid
#endif
#pragma unroll
    for (int qq = 0; qq < 9; ++qq) { sg[qq] = sigm(lg[qq]); key[qq] = okey(sg[qq] + bsv[qq]); }
    float mysg = 0.f, ssum = 0.f; int myid = 0;
#pragma unroll 1
    for (int kk = 0; kk < TOPK; ++kk) {
      u32 bk = key[0]; int bq = 0; float bsg = sg[0];
#pragma unroll
      for (int qq = 1; qq < 9; ++qq) if (key[qq] > bk) { bk = key[qq]; bq = qq; bsg = sg[qq]; }
      const u32 mk = __reduce_max_sync(0xffffffffu, bk);
      const int bi = (int)__reduce_min_sync(0xffffffffu, bk == mk ? (u32)(lane + 32 * bq) : 0x7fffffffu);
      const float wsg = __shfl_sync(0xffffffffu, bsg, bi & 31);
      if (lane == (bi & 31)) {
#pragma unroll
        for (int qq = 0; qq < 9; ++qq) if (qq == (bi >> 5)) key[qq] = 0u;
      }
      if (lane == kk) { myid = bi; mysg = wsg; }
      ssum += wsg;
    }
#if WSUM == 1
    { float v = lane < TOPK ? mysg : 0.f;
#pragma unroll
      for (int s = 16; s >= 1; s >>= 1) v += __shfl_xor_sync(0xffffffffu, v, s);
      ssum = v; }
#endif
    if (lane < TOPK) {
      s_id[lane] = myid;
      if (b == 0) {
#if WF == 1
        const float w = mysg * p.scale / ssum;
#elif WF == 2
        const float w = __fdividef(mysg * p.scale, ssum + 1e-20f);   // trtllm routing's fast-math division
#else
        const float w = mysg / ssum * p.scale;
#endif
#if WOUT_BF16
        ((u16*)p.wout)[lane] = (u16)f2bf(w);
#else
        ((float*)p.wout)[lane] = w;
#endif
        if (p.dbg) p.dbg[lane] = myid;
      }
    }
  }
  __syncthreads();
  const int e = s_id[slot];
  const u32 tag = s_tag;
  TS(3);
  if (warp == 8) {
    // ---------------- producer: gate_up ring, down rows
    if (lane == 0) {
      const u16* gsrc = p.w13 + ((u64)e * GU_KB * (2 * IL) + (u64)rank * GUR) * 64;
      const u16* dsrc = p.w2 + ((u64)e * DN_KB * HID + (u64)rank * DNR) * 64;
      for (int c = 0; c < NCH; ++c) {
        const int s = c % NS;
        if (c >= NS) mbar_wait(sa(&empty[s]), ((c / NS) - 1) & 1);
        mbar_expect(sa(&full[s]), CH_BYTES);
#if TMAT
        tma4(ring + s * CH_BYTES, &tm, 0, rank * GUR, c * CH_KB, e, sa(&full[s]));
#else
#pragma unroll
        for (int i = 0; i < CH_KB; ++i)
          bulk(ring + s * CH_BYTES + i * GUR * 128, gsrc + (u64)(c * CH_KB + i) * (2 * IL) * 64, GUR * 128, sa(&full[s]));
#endif
        if (c == DNA - 1) {
          for (int k = 0; k < DN_KB; ++k) {
            mbar_expect(sa(&dbar[k]), DN_KB_BYTES);
            bulk(dbase + k * DN_KB_BYTES, dsrc + (u64)k * HID * 64, DN_KB_BYTES, sa(&dbar[k]));
          }
        }
      }
    }
    __syncwarp();
    return;
  }
  // ---------------- gate_up: thread -> (row r, 16 B column sub)
  {
    const int r = tid >> 3, sub = tid & 7;
    float acc = 0.f;
#pragma unroll 4
    for (int c = 0; c < NCH; ++c) {
      const int s = c % NS;
      mbar_wait(sa(&full[s]), (c / NS) & 1);
#pragma unroll
      for (int i = 0; i < CH_KB; ++i) {
        const uint4 w = lds128(ring + s * CH_BYTES + i * GUR * 128 + r * 128 + sub * 16);
        const uint4 xv = lds128(xsa + ((c * CH_KB + i) * 64 + sub * 8) * 2);
        acc = dot8(w, xv, acc);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(sa(&empty[s]));
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    if (sub == 0) s_row[r] = acc;
  }
  BARC();
  TS(4);
  // ---------------- SwiGLU on this CTA's 16 pairs -> lamport h words of the slot
  if (tid < 16) {
    const int ent = s_tab[tid], tt = tid >> 3;
    const int gr = ent & 15, ur = (ent >> 4) & 15, j = ent >> 8;
    const u32 h = f2bf(act_fn(s_row[tt * 16 + gr], s_row[tt * 16 + ur], p.limit));
    st_rlx32(p.hx + slot * IL + j, ((tag & 0xffffu) << 16) | h);
  }
  {
    u32 v; int spin_ = 0;
    const u32 want = tag & 0xffffu;
    while (true) { v = ld_rlx32(p.hx + slot * IL + tid); if ((v >> 16) == want) break; SPIN_GUARD(1) }
    s_h[tid] = (u16)(v & 0xffffu);
  }
  BARC();
  TS(5);
  // ---------------- down: 256 rows x 256 K from SMEM
  {
    const int r = tid >> 3, sub = tid & 7;
    uint4 hv[DN_KB];
#pragma unroll
    for (int k = 0; k < DN_KB; ++k) hv[k] = *(const uint4*)(s_h + k * 64 + sub * 8);
    u16* const orow = p.out + (u64)slot * HID;
#if DKM
    // K-block major: start on each 32 KB block as it lands (same per-row order: k ascending)
    float acc[DNR / 32];
#pragma unroll
    for (int pp = 0; pp < DNR / 32; ++pp) acc[pp] = 0.f;
#pragma unroll
    for (int k = 0; k < DN_KB; ++k) {
      mbar_wait(sa(&dbar[k]), 0);
      if (k == 0) TS(7);
#pragma unroll
      for (int pp = 0; pp < DNR / 32; ++pp)
        acc[pp] = dot8(lds128(dbase + k * DN_KB_BYTES + (pp * 32 + r) * 128 + sub * 16), hv[k], acc[pp]);
    }
#pragma unroll
    for (int pp = 0; pp < DNR / 32; ++pp) {
      float a_ = acc[pp];
      a_ += __shfl_xor_sync(0xffffffffu, a_, 1);
      a_ += __shfl_xor_sync(0xffffffffu, a_, 2);
      a_ += __shfl_xor_sync(0xffffffffu, a_, 4);
      if (sub == 0) orow[s_dn[pp * 32 + r]] = (u16)f2bf(a_);
    }
#else
#pragma unroll
    for (int k = 0; k < DN_KB; ++k) mbar_wait(sa(&dbar[k]), 0);
    TS(7);
#pragma unroll 2
    for (int pp = 0; pp < DNR / 32; ++pp) {
      const int row = pp * 32 + r;
      float acc = 0.f;
#pragma unroll
      for (int k = 0; k < DN_KB; ++k) acc = dot8(lds128(dbase + k * DN_KB_BYTES + row * 128 + sub * 16), hv[k], acc);
      acc += __shfl_xor_sync(0xffffffffu, acc, 1);
      acc += __shfl_xor_sync(0xffffffffu, acc, 2);
      acc += __shfl_xor_sync(0xffffffffu, acc, 4);
      if (sub == 0) orow[s_dn[row]] = (u16)f2bf(acc);
    }
#endif
  }
  TS(6);
}
"""

# FM=1: compile with --use_fast_math, as flashinfer builds trtllm's routing kernel: expert ids and routing weights
# are then bitwise equal to the served trtllm_bf16_moe routing (120000/120000 rows, audit-32 F3).
_DEFAULT_DEFS = dict(NS=5, CH_KB=4, TMAT=1, ROUTER=0, SIG=1, WSUM=1, WF=1, ACT=0, EVF=1, DKM=1, LGB=0, FM=1)


@functools.lru_cache(maxsize=None)
def _kernel(bias_bf16: bool, wout_bf16: bool, defs: tuple):
    from sgl_nvidia_mega.common import jit

    d = dict(_DEFAULT_DEFS)
    d.update(dict(defs))
    d.setdefault("DNA", d["NS"])
    major, minor = torch.cuda.get_device_capability()
    opts = ["-std=c++17", f"-DTHREADS={THREADS}", f"-DBIAS_BF16={int(bias_bf16)}", f"-DWOUT_BF16={int(wout_bf16)}"]
    opts += [f"-D{k}={v}" for k, v in sorted(d.items())]
    if d.get("FM"): opts.append("--use_fast_math")
    name = "h117_draft_moe_v7_b%d%d_%s" % (int(bias_bf16), int(wout_bf16), "_".join(f"{k}{v}" for k, v in sorted(d.items())))
    cubin = jit.compile_source(SOURCE, name, f"sm_{major}{minor}a", tuple(opts))
    dyn = 4 * 32768 + d["NS"] * d["CH_KB"] * 4096 + HID * 2
    k = jit.load(cubin, "h117_draft_moe", (THREADS, 1, 1), dyn)
    cu = jit.driver()
    A = cu.CUfunction_attribute
    jit.check(cu.cuFuncSetAttribute(k.function, A.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, dyn), "smem attr")
    return k, d


def max_active_clusters(kernel, stream: int, q: int = 16) -> int:
    """Probe: co-resident clusters of q CTAs for this kernel's resources (H117 v1 needed 8 of 16; GB300 gives 7)."""
    from sgl_nvidia_mega.common import jit

    cu = jit.driver()
    A = cu.CUfunction_attribute
    jit.check(cu.cuFuncSetAttribute(kernel.function, A.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1), "attr")
    config = cu.CUlaunchConfig()
    config.gridDimX, config.gridDimY, config.gridDimZ = q * 16, 1, 1
    config.blockDimX, config.blockDimY, config.blockDimZ = kernel.block
    config.sharedMemBytes = kernel.shared_memory_bytes
    config.hStream = cu.CUstream(stream)
    dims = cu.CUlaunchAttribute()
    dims.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    dims.value.clusterDim.x, dims.value.clusterDim.y, dims.value.clusterDim.z = q, 1, 1
    config.attrs = [dims]
    config.numAttrs = 1
    return int(jit.check(cu.cuOccupancyMaxActiveClusters(kernel.function, config), "cuOccupancyMaxActiveClusters")[0])


class _Params(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in (
        "x", "gate_w", "logits", "bias", "w13", "w2", "gu_tab", "dn_rows", "out", "wout", "dbg", "lg_out", "ts",
        "tagw", "lgx", "hx", "err")] + [
        ("scale", ctypes.c_float), ("limit", ctypes.c_float)]


def tables(device_index: int, gate_first: bool = False):
    """gu_tab [32 tiles x 8] (gate pos | up pos << 4 | canonical j << 8) and dn_rows [4096] (shuffled -> canonical),
    from FlashInfer's own row permutations (shape-only); same as H82's."""
    from flashinfer.fused_moe.core import _maybe_get_cached_w3_w1_permute_indices, get_w2_permute_indices_with_cache

    il = IL
    dev = torch.device("cuda", device_index)
    cache: dict = {}
    w13 = torch.empty(2 * il, HID * 2, dtype=torch.uint8, device=dev)
    w2 = torch.empty(HID, il * 2, dtype=torch.uint8, device=dev)
    p13 = _maybe_get_cached_w3_w1_permute_indices(cache, w13, 128, is_gated_act_gemm=True).cpu().tolist()
    p2 = get_w2_permute_indices_with_cache(cache, w2, 128).cpu().tolist()
    tab = []
    for t in range(2 * il // 16):
        rows = p13[16 * t: 16 * t + 16]
        pos = {r: i for i, r in enumerate(rows)}
        ent = []
        for i, r in enumerate(rows):
            if (r < il) != gate_first:
                continue
            j = r if r < il else r - il
            partner = j + il if r < il else j
            if partner not in pos:
                raise RuntimeError(f"h117: gate row {r} has no up partner in tile {t}")
            ent.append(i | (pos[partner] << 4) | (j << 8))
        if len(ent) != 8:
            raise RuntimeError(f"h117: tile {t} has {len(ent)} gate rows")
        tab += ent
    return (torch.tensor(tab, dtype=torch.int32, device=dev), torch.tensor(p2, dtype=torch.int32, device=dev))


class DraftMoeC16:
    def __init__(self, device: torch.device, gate_first: bool = False, defs: tuple = ()):
        self.dev = device
        self.gu_tab, self.dn_rows = tables(device.index, gate_first)
        self.perm = torch.arange(TOPK, dtype=torch.int32, device=device)
        self.defs = defs
        self.ts = None
        self.lg_out = None
        # lamport exchange buffers (zero = tag 0; the first launch uses tag 1)
        self.tagw = torch.zeros(TOPK * 16, dtype=torch.int32, device=device)
        self.lgx = torch.zeros(NE, dtype=torch.int64, device=device)
        self.hx = torch.zeros(TOPK * IL, dtype=torch.int32, device=device)
        self.err = torch.zeros(2, dtype=torch.int32, device=device)
        self._tmaps = {}

    def _tmap(self, w13, d):
        """4D tensor map over the trtllm block-layout w13 [E][64 kb][512 rows][64] (box 64 x 32 x CH_KB x 1); a dummy
        64 B blob when TMAT=0 (the kernel never reads it)."""
        key = (w13.data_ptr(), d["CH_KB"], d["TMAT"])
        tm = self._tmaps.get(key)
        if tm is not None:
            return tm
        from sgl_nvidia_mega.common import jit

        cu = jit.driver()
        if not d["TMAT"]:
            tm = (ctypes.c_uint64 * 16)()
        else:
            dims = [cu.cuuint64_t(v) for v in (64, 2 * IL, 64, NE)]
            strides = [cu.cuuint64_t(v) for v in (128, 2 * IL * 128, 64 * 2 * IL * 128)]
            box = [cu.cuuint32_t(v) for v in (64, 2 * IL // 16, d["CH_KB"], 1)]
            es = [cu.cuuint32_t(1)] * 4
            T = cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16
            (tm,) = jit.check(cu.cuTensorMapEncodeTiled(
                T, 4, w13.data_ptr(), dims, strides, box, es,
                cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE,
                cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE), "cuTensorMapEncodeTiled")
        self._tmaps[key] = tm
        return tm

    def kernel(self, bias_bf16=False, wout_bf16=True):
        return _kernel(bias_bf16, wout_bf16, self.defs)

    def __call__(self, x, gate_w, logits, bias, w13, w2, *, scale: float, limit: float, wout_dtype=torch.bfloat16,
                 out: Optional[torch.Tensor] = None, wout: Optional[torch.Tensor] = None, dbg=None):
        from sgl_nvidia_mega.common import jit

        assert x.shape == (1, HID) and x.dtype == torch.bfloat16 and x.is_contiguous()
        k, d = _kernel(bias.dtype == torch.bfloat16, wout_dtype == torch.bfloat16, self.defs)
        if d["ROUTER"]:
            assert gate_w.dtype == torch.bfloat16 and gate_w.shape == (NE, HID) and gate_w.is_contiguous()
        else:
            assert logits.dtype == torch.float32 and logits.numel() == NE and logits.is_contiguous()
        assert w13.numel() == NE * 2 * IL * HID and w2.numel() == NE * HID * IL
        if out is None:
            out = torch.empty((TOPK, HID), dtype=torch.bfloat16, device=x.device)
        if wout is None:
            wout = torch.empty((1, TOPK), dtype=wout_dtype, device=x.device)
        P = _Params()
        for n, t in (("x", x), ("gate_w", gate_w), ("logits", logits), ("bias", bias), ("w13", w13), ("w2", w2),
                     ("gu_tab", self.gu_tab), ("dn_rows", self.dn_rows), ("out", out), ("wout", wout),
                     ("tagw", self.tagw), ("lgx", self.lgx), ("hx", self.hx), ("err", self.err)):
            setattr(P, n, 0 if t is None else t.data_ptr())
        P.dbg = 0 if dbg is None else dbg.data_ptr()
        P.lg_out = 0 if self.lg_out is None else self.lg_out.data_ptr()
        P.ts = 0 if self.ts is None else self.ts.data_ptr()
        P.scale, P.limit = float(scale), float(limit)
        jit.launch(k, (16 * TOPK, 1, 1), [P, self._tmap(w13, d)], torch.cuda.current_stream().cuda_stream)
        return out, wout, self.perm


def defs_from_env() -> tuple:
    """SGLANG_OPT_NEXTN_DRAFT_MOE_BUILD_OPTIONS="ROUTER=1,NS=8,..." overrides (bench / A/B only)."""
    s = os.environ.get("SGLANG_OPT_NEXTN_DRAFT_MOE_BUILD_OPTIONS", "").strip()
    out = []
    for kv in filter(None, (x.strip() for x in s.split(","))):
        k, v = kv.split("=")
        out.append((k.strip(), int(v)))
    return tuple(out)


def router_fused_from_env() -> bool:
    return int(dict(defs_from_env()).get("ROUTER", _DEFAULT_DEFS["ROUTER"])) == 1


_STATE: dict = {}


def get_draft_moe_c16(device: torch.device, router: Optional[bool] = None) -> Optional[DraftMoeC16]:
    """Per-device state, built and compiled on first use outside CUDA-graph capture (None until then).
    router=False forces the logits-input variant (the gate was computed)."""
    defs = defs_from_env()
    if router is False:
        defs = tuple((k, v) for k, v in defs if k != "ROUTER") + (("ROUTER", 0),)
    key = (device.index, defs)
    st = _STATE.get(key)
    if st is not None:
        return st
    if torch.cuda.is_current_stream_capturing():
        return None
    st = DraftMoeC16(device, defs=defs)
    st.kernel(False, True)
    st.kernel(True, True)
    _STATE[key] = st
    return st
