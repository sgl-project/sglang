# SPDX-License-Identifier: Apache-2.0
"""H146 ABS6: the target DSA layers' absorb chain at M <= 8 verify rows in one clustered launch.

Replaces, on the alt stream of a no-RoPE raw-FP8 DSA verify layer (absorb-under-indexer path, QFP8_ON_ALT):
  q_b GEMM [M, 1536] x [NH*256, 1536]^T  ->  q_nope bf16 [M, NH, 256]
  w_kc bmm per head [M, 256] x [256, 512] ->  absorbed q bf16 -> E4M3 [M, NH, 512]
  k_nope (normed bf16 [M, 512]) -> E4M3 -> KV pool rows out_cache_loc[0..M) (slot 0 skipped)
Grid NH * CPH CTAs, one CPH-CTA cluster per head (TP8: 8 x 4 = 32 CTAs). 8 MMA warps + 1 TMA producer warp.
CTA (h, r): q_b rows h*256 + r*RB .. +RB (RB = 256 / CPH) and w_kc[h] columns r*CB .. +CB (CB = 512 / CPH), both
pre-permuted at load into mma.m16n8k16 A-fragment order and streamed by cp.async.bulk through an SMEM ring (the
weights do not depend on the inputs, so the stream starts before griddepcontrol.wait). The verify rows are the
MMA N dimension (8, rows >= M zero). q_nope rows are rounded to bf16 at the served point and scattered by DSMEM
stores into every rank's B-fragment buffer; one cluster barrier; then the w_kc MMA, bf16 rounding, E4M3 cast.
Numerics: fp32 accumulation in another order than the served FI GEMM / nvjet bmm (Q2); bf16 roundings at the
served points (q_nope, absorbed q); E4M3 casts replicate c10::Float8_e4m3fn bit for bit.
"""
from __future__ import annotations

import ctypes
import functools
import os

import torch

from sglang.srt.presets.glm53_flash import C1

QA, KVA, DN = 1536, 512, 256
PAIR_CAST = C1 and os.environ.get("SGLANG_OPT_DSA_ABSORB_PAIR_CAST", "0") == "1"

SOURCE = r"""
typedef unsigned int u32; typedef unsigned long long u64; typedef unsigned short u16; typedef unsigned char u8;
#define QA 1536
#define DN 256
#define NTC 256            // MMA (consumer) threads
#define NT (NTC + 32)      // + producer warp
#define MT (16 / CPH)      // q_b m-tiles per CTA (RB / 16)
#define RB (256 / CPH)
#define CB (512 / CPH)
#define CT (32 / CPH)      // w_kc m-tiles per CTA (CB / 16)
#define KW (8 / MT)        // warps per q_b m-tile (k-split)
#ifndef NCH
#define NCH 4              // independent MMA accumulator chains per warp
#endif
#define CHUNK 16384
#define QB_BYTES (96 * MT * 512)
#define WK_BYTES (16 * CT * 512)
#define NQ (QB_BYTES / CHUNK)
#if WKREG
#define NW 0                // w_kc A fragments by LSU loads into registers, issued at kernel start
#else
#define NW (WK_BYTES / CHUNK)
#endif
#define NC (NQ + NW)
#define KSQ (CHUNK / (MT * 512))
#define KSW (CHUNK / (CT * 512))
#define QROWB 3088           // q staging row stride (3072 + 16: conflict-free B-fragment reads)
#define S_BQ (NST * CHUNK)    // q staging [8 rows][QROWB], rows >= M zeroed
#define S_BN (S_BQ + 8 * QROWB + 128)
#define S_RED (S_BN + 16 * 32 * 8)
#define S_BAR (S_RED + 8 * 32 * 16)
#define SMEM_TOTAL (S_BAR + 2 * NST * 8 + 8)
#ifndef QFIRST
#define QFIRST 1              // 1: the producer waits for the inputs and copies q before any weight chunk
#endif

struct PX {
  const u16* q; long long q_stride;     // [M][1536] bf16 normed q_lora (row stride in elements)
  const u16* kn; long long kn_stride;   // [M][512] bf16 normed k_nope
  const unsigned char* blob;            // [NH*CPH][QB_BYTES + WK_BYTES] permuted weights
  u8* qout;                             // [M][NH][512] e4m3
  u16* qnope_out;                       // optional [M][NH][256] bf16
  u8* kv; long long kv_stride; const long long* loc; int loc_i32;
  u64* ts;
  int m; int nh; int kvw;               // kvw 0: skip the KV write
};
#define TS(P, k) do { if ((P).ts && threadIdx.x == 0) { u64 t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); (P).ts[blockIdx.x * 8 + (k)] = t_; } } while (0)

static __device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float((h & 0xffffu) << 16); }
static __device__ __forceinline__ u32 f2bf(float f) { u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(f)); return (u32)h; }
static __device__ __forceinline__ u32 sa(const void* p) { u64 a; asm("cvta.to.shared.u64 %0, %1;" : "=l"(a) : "l"((u64)p)); return (u32)a; }
static __device__ __forceinline__ uint4 lds128(u32 a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v;
}
static __device__ __forceinline__ uint2 lds64(u32 a) {
  uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a)); return v;
}
static __device__ __forceinline__ uint4 ldg_v4(const void* p) {
  uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory"); return v;
}
static __device__ __forceinline__ u32 ldg_u32(const void* p) { u32 v; asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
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
static __device__ __forceinline__ uint4 ldg_w(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
static __device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
static __device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
static __device__ __forceinline__ u32 mapa(u32 a, u32 rank) { u32 r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
static __device__ __forceinline__ void st_cl16(u32 a, u16 x) { asm volatile("st.shared::cluster.u16 [%0], %1;" :: "r"(a), "h"(x) : "memory"); }
static __device__ __forceinline__ void cl_arrive_rlx() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
static __device__ __forceinline__ void cl_arrive_rel() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
static __device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
static __device__ __forceinline__ u32 cl_rank() { u32 r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
static __device__ __forceinline__ void bar_c() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
static __device__ __forceinline__ void mma(float (&c)[4], const uint4& a, const uint2& b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

// Native SM103 E4M3 conversion. Match CUDA saturation and canonical NaN.
static __device__ __forceinline__ u32 f2e4m3(float f) {
  u16 pair;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pair) : "f"(0.f), "f"(f));
  return (u32)pair & 255u;
}

#if PAIR_CAST
// PTX packs the first operand high and the second operand low. Both
// epilogues receive rounded BF16 values, including in the absorbed Q path.
static __device__ __forceinline__ u32 pack_fp8(u32 lo, u32 hi) {
  u16 pair;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pair) : "f"(bf2f(hi)), "f"(bf2f(lo)));
  return (u32)pair;
}
#endif

// KV rows: CTA b < M writes token b (one warp, 16 elements per lane)
static __device__ __forceinline__ void kv_rows(const PX& p, int M, int l) {
  if (p.kvw && (int)blockIdx.x < M) {
    const int b = blockIdx.x;
    const uint4 v = ldg_v4(p.kn + b * p.kn_stride + l * 16), u = ldg_v4(p.kn + b * p.kn_stride + l * 16 + 8);
    const u32 o[8] = {v.x, v.y, v.z, v.w, u.x, u.y, u.z, u.w};
    u32 e[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#if PAIR_CAST
      e[j] = pack_fp8(o[2*j], o[2*j] >> 16) | (pack_fp8(o[2*j+1], o[2*j+1] >> 16) << 16);
#else
      e[j] = f2e4m3(bf2f(o[2 * j])) | (f2e4m3(bf2f(o[2 * j] >> 16)) << 8) | (f2e4m3(bf2f(o[2 * j + 1])) << 16) |
             (f2e4m3(bf2f(o[2 * j + 1] >> 16)) << 24);
#endif
    const long long slot = p.loc_i32 ? (long long)((const int*)p.loc)[b] : p.loc[b];
    if (slot != 0) *(uint4*)(p.kv + slot * p.kv_stride + l * 16) = make_uint4(e[0], e[1], e[2], e[3]);
  }
}

extern "C" __global__ void __launch_bounds__(NT, 1) h146_abs6(const PX p) {
  extern __shared__ __align__(128) unsigned char sm[];
  const int t = threadIdx.x, w = t >> 5, l = t & 31;
  const int h = blockIdx.x / CPH;
  const u32 rk = cl_rank();
  const u32 ring = sa(sm), bq = sa(sm + S_BQ), bn = sa(sm + S_BN);
  const u32 fullb = sa(sm + S_BAR), emptyb = fullb + NST * 8;
  float4* red = (float4*)(sm + S_RED);
  const u32 qbar = emptyb + NST * 8;
  if (t == 0) {
    for (int i = 0; i < NST; ++i) {
      mbar_init(fullb + 8 * i, 1);
      // Only slots overwritten by the producer require an empty barrier.
      if (i + NST < NC) mbar_init(emptyb + 8 * i, 8);
    }
    mbar_init(qbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();
  TS(p, 0);
  if (p.ts && t == 0) { u32 sid; asm volatile("mov.u32 %0, %%smid;" : "=r"(sid)); p.ts[blockIdx.x * 8 + 5] = sid; }
  cl_arrive_rlx();  // start barrier: every rank's SMEM is live before any DSMEM store (waited on before them)
  if (w == 8) {
    // ---------------- producer: the CTA's weight blob, CHUNK bytes per stage, issued before the PDL wait
    if (l == 0) {
      const unsigned char* src = p.blob + (size_t)blockIdx.x * (QB_BYTES + WK_BYTES);
      const int npre = QFIRST ? 0 : NST;
      for (int j = 0; j < npre; ++j) {
        mbar_expect(fullb + 8 * j, CHUNK);
        bulk(ring + j * CHUNK, src + (size_t)j * CHUNK, CHUNK, fullb + 8 * j);
      }
      pdl_wait();
      mbar_expect(qbar, p.m * 3072);
      for (int n = 0; n < p.m; ++n) bulk(bq + n * QROWB, p.q + n * p.q_stride, 3072, qbar);
      for (int j = npre; j < NC; ++j) {
        const int st = j % NST;
        if (j >= NST) mbar_wait(emptyb + 8 * st, ((j / NST) - 1) & 1);
        mbar_expect(fullb + 8 * st, CHUNK);
        bulk(ring + st * CHUNK, src + (size_t)j * CHUNK, CHUNK, fullb + 8 * st);
      }
    }
    __syncwarp();
    pdl_wait();
    kv_rows(p, p.m, l);   // the producer warp writes the KV rows (off the MMA warps' path)
    cl_wait();
    cl_arrive_rel();
    cl_wait();
    return;
  }
  constexpr int CPW = CT >= 8 ? CT / 8 : 1;   // phase-2 m-tiles per warp
  constexpr int KW2 = CT >= 8 ? 1 : 8 / CT;   // phase-2 warps per m-tile
  const int ct0 = CT >= 8 ? w : w % CT, kg2 = CT >= 8 ? 0 : w / CT;
#if WKREG
  uint4 wkr[CPW][16 / KW2];
  {
    const unsigned char* wsrc = p.blob + (size_t)blockIdx.x * (QB_BYTES + WK_BYTES) + QB_BYTES;
#pragma unroll
    for (int c = 0; c < CPW; ++c)
#pragma unroll
      for (int i = 0; i < 16 / KW2; ++i)
        wkr[c][i] = ldg_w(wsrc + (((kg2 + KW2 * i) * CT + ct0 + 8 * c) * 512 + l * 16));
  }
#endif
  pdl_wait();
  TS(p, 1);
  const int M = p.m;
  // ---------------- q staging rows >= M are zero (the B fragments' padded columns)
  for (int e = t; e < (8 - M) * 768; e += NTC) ((u32*)(sm + S_BQ + M * QROWB))[(e / 768) * (QROWB / 4) + e % 768] = 0u;
  bar_c();
  mbar_wait(qbar, 0);
  TS(p, 6);
  // ---------------- phase 1: q_nope rows of this CTA (MT m-tiles, KW warps per m-tile split over k-steps)
  const int mt = w % MT, kg = w / MT;
  // NCH independent accumulator chains (k-step u of a chunk -> chain u % NCH), summed in a fixed order at the end
  constexpr int UQ = KSQ / KW;   // k-steps per warp per chunk
  float ach[NCH][4];
#pragma unroll
  for (int c = 0; c < NCH; ++c) ach[c][0] = ach[c][1] = ach[c][2] = ach[c][3] = 0.f;
  for (int j = 0; j < NQ; ++j) {
    const int st = j % NST;
    mbar_wait(fullb + 8 * st, (j / NST) & 1);
    if (j == 0) TS(p, 7);
    uint4 a[UQ]; uint2 b[UQ];
#pragma unroll
    for (int u = 0; u < UQ; ++u) {
      const int ss = kg + KW * u;
      a[u] = lds128(ring + st * CHUNK + (ss * MT + mt) * 512 + l * 16);
      const u32 qa_ = bq + (l >> 2) * QROWB + ((j * KSQ + ss) * 16 + 2 * (l & 3)) * 2;
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(b[u].x) : "r"(qa_));
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(b[u].y) : "r"(qa_ + 16));
    }
    if (j + NST < NC) {
      __syncwarp();
      if (l == 0) mbar_arrive(emptyb + 8 * st);
    }
#pragma unroll
    for (int u = 0; u < UQ; ++u) mma(ach[u % NCH], a[u], b[u]);
  }
  float acc[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float v = ach[0][i];
#pragma unroll
    for (int c = 1; c < NCH; ++c) v += ach[c][i];
    acc[i] = v;
  }
  TS(p, 2);
  if (KW > 1) {
    red[w * 32 + l] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    bar_c();
    if (kg == 0) {
#pragma unroll
      for (int g2 = 1; g2 < KW; ++g2) {
        const float4 v = red[(g2 * MT + mt) * 32 + l];
        acc[0] += v.x; acc[1] += v.y; acc[2] += v.z; acc[3] += v.w;
      }
    }
  }
  cl_wait();  // start barrier
  if (kg == 0) {
    const int g = l >> 2, tq = l & 3;
    u32 hbv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = mt * 16 + g + 8 * (i >> 1), n = 2 * tq + (i & 1);
      const int k = rk * RB + row;
      hbv[i] = f2bf(acc[i]);
      if (p.qnope_out && n < M) p.qnope_out[(n * p.nh + h) * DN + k] = (u16)hbv[i];
    }
#if CPH == 4
    // Pack the two adjacent u32 of a phase-2 B fragment. Half of the
    // lanes store to the first two ranks and half to the last two, so
    // no lane is idle during the DSMEM exchange. Each vector is aligned.
    const int b = rk * MT + mt;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const u32 lo = hbv[i], hi = hbv[i + 2];
      const u32 lo2 = __shfl_xor_sync(0xffffffffu, lo, 4);
      const u32 hi2 = __shfl_xor_sync(0xffffffffu, hi, 4);
      const u32 x = (g & 1) ? lo2 | (lo << 16) : lo | (lo2 << 16);
      const u32 y = (g & 1) ? hi2 | (hi << 16) : hi | (hi2 << 16);
      const u32 off = (b * 32 + (2 * tq + i) * 4 + (g >> 1)) * 8;
#pragma unroll
      for (int d = 0; d < 2; ++d) {
        const u32 adr = mapa(bn + off, (g & 1) * 2 + d);
        asm volatile("st.shared::cluster.v2.u32 [%0], {%1,%2};" :: "r"(adr), "r"(x), "r"(y) : "memory");
      }
    }
#else
    // rows g (even) and g + 1 (lane + 4) of one n form one u32 of the B fragment: even-g lanes store the pair
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const u32 nb = __shfl_down_sync(0xffffffffu, hbv[i], 4);
      if ((g & 1) == 0) {
        const int row = mt * 16 + g + 8 * (i >> 1), n = 2 * tq + (i & 1);
        const int k = rk * RB + row, s2 = k >> 4, kk = k & 15;
        const u32 off = (u32)((((s2 * 32 + n * 4 + ((kk & 7) >> 1)) * 2 + (kk >> 3)) * 2) * 2);
        const u32 v = hbv[i] | (nb << 16);
#pragma unroll
        for (int d = 0; d < CPH; ++d) asm volatile("st.shared::cluster.u32 [%0], %1;" :: "r"(mapa(bn + off, (u32)d)), "r"(v) : "memory");
      }
    }
#endif
  }
  cl_arrive_rel();
  cl_wait();
  TS(p, 3);
  // ---------------- phase 2: absorbed q columns of this CTA (CT m-tiles over c, K = 256 = 16 k-steps)
  float a2c[CPW][NCH][4];
#pragma unroll
  for (int c = 0; c < CPW; ++c)
#pragma unroll
    for (int e = 0; e < NCH; ++e) a2c[c][e][0] = a2c[c][e][1] = a2c[c][e][2] = a2c[c][e][3] = 0.f;
#if WKREG
#pragma unroll
  for (int i = 0; i < 16 / KW2; ++i) {
    const uint2 b = lds64(bn + ((kg2 + KW2 * i) * 32 + l) * 8);
#pragma unroll
    for (int c = 0; c < CPW; ++c) mma(a2c[c][i % NCH], wkr[c][i], b);
  }
#endif
  for (int j = NQ; j < NC; ++j) {
    const int st = j % NST;
    mbar_wait(fullb + 8 * st, (j / NST) & 1);
    constexpr int UW = KSW / KW2;
    uint2 b[UW]; uint4 a[UW][CPW];
#pragma unroll
    for (int u = 0; u < UW; ++u) {
      const int ss = kg2 + KW2 * u;
      b[u] = lds64(bn + (((j - NQ) * KSW + ss) * 32 + l) * 8);
#pragma unroll
      for (int c = 0; c < CPW; ++c) a[u][c] = lds128(ring + st * CHUNK + (ss * CT + ct0 + 8 * c) * 512 + l * 16);
    }
    if (j + NST < NC) {
      __syncwarp();
      if (l == 0) mbar_arrive(emptyb + 8 * st);
    }
#pragma unroll
    for (int u = 0; u < UW; ++u)
#pragma unroll
      for (int c = 0; c < CPW; ++c) mma(a2c[c][u % NCH], a[u][c], b[u]);
  }
  float acc2[CPW][4];
#pragma unroll
  for (int c = 0; c < CPW; ++c)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float v = a2c[c][0][i];
#pragma unroll
      for (int e = 1; e < NCH; ++e) v += a2c[c][e][i];
      acc2[c][i] = v;
    }
  if (KW2 > 1) {
    bar_c();  // red is free (phase-1 reads finished before the cluster barrier)
    red[w * 32 + l] = make_float4(acc2[0][0], acc2[0][1], acc2[0][2], acc2[0][3]);
    bar_c();
    if (kg2 == 0) {
#pragma unroll
      for (int g2 = 1; g2 < KW2; ++g2) {
        const float4 v = red[(g2 * CT + ct0) * 32 + l];
        acc2[0][0] += v.x; acc2[0][1] += v.y; acc2[0][2] += v.z; acc2[0][3] += v.w;
      }
    }
  }
  if (kg2 == 0) {
    const int g = l >> 2, tq = l & 3;
#pragma unroll
    for (int c = 0; c < CPW; ++c)
#pragma unroll
#if PAIR_CAST
      for (int i = 0; i < 2; ++i) {
        // One m16n8 fragment puts two columns of the same query in a lane.
        const int col = rk * CB + (ct0 + 8 * c) * 16 + g, n = 2 * tq + i;
        if (n < M) {
          const u32 pair = pack_fp8(f2bf(acc2[c][i]), f2bf(acc2[c][i+2]));
          u8* dst = p.qout + (n * p.nh + h) * 512 + col;
          dst[0] = (u8)pair;
          dst[8] = (u8)(pair >> 8);
        }
      }
#else
      for (int i = 0; i < 4; ++i) {
        const int col = rk * CB + (ct0 + 8 * c) * 16 + g + 8 * (i >> 1), n = 2 * tq + (i & 1);
        if (n < M) p.qout[(n * p.nh + h) * 512 + col] = (u8)f2e4m3(bf2f(f2bf(acc2[c][i])));
      }
#endif
  }
  pdl_trigger();
  TS(p, 4);
}

// L2 prefetch of a byte range (the blob), 1 CTA: thread i issues pieces i, i + NT, ...
extern "C" __global__ void h146_l2pf(const unsigned char* src, long long bytes) {
  for (long long o = (long long)threadIdx.x * 16384; o < bytes; o += (long long)blockDim.x * 16384) {
    const long long n = bytes - o < 16384 ? bytes - o : 16384;
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src + o), "r"((u32)n) : "memory");
  }
}

// ---------------- bench helpers: an SM occupier (1 CTA per SM via SMEM) and a spin predecessor
extern "C" __global__ void h146_occ(u64* ts, unsigned ns) {
  extern __shared__ __align__(128) unsigned char sm[];
  u64 t0, t1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  if (ts && threadIdx.x == 0) ts[2 * blockIdx.x] = t0;
  do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1)); sm[threadIdx.x] = (u8)t1; } while (t1 - t0 < ns);
  if (ts && threadIdx.x == 0) ts[2 * blockIdx.x + 1] = t1;
}
"""


@functools.lru_cache(maxsize=None)
def _kernels(cph: int, nst: int, evf: int = 1, wkreg: int = 0, qfirst: int = 1):
    from sgl_nvidia_mega.common import jit

    major, minor = torch.cuda.get_device_capability()
    opts = ("-std=c++17", f"-DCPH={cph}", f"-DNST={nst}", f"-DEVF={evf}", f"-DWKREG={wkreg}", f"-DQFIRST={qfirst}")
    name = f"h146_abs6_v7sat_c{cph}_s{nst}_e{evf}_w{wkreg}_q{qfirst}"
    if PAIR_CAST:
        name += "_pair"
        opts += ("-DPAIR_CAST=1",)
    cubin = jit.compile_source(SOURCE, name, f"sm_{major}{minor}a", opts)
    mt, ct = 16 // cph, 32 // cph
    smem = nst * 16384 + 8 * 3088 + 128 + 16 * 32 * 8 + 8 * 32 * 16 + 2 * nst * 8 + 8
    k = jit.load(cubin, "h146_abs6", (288, 1, 1), smem)
    ko = jit.load(cubin, "h146_occ", (256, 1, 1), 200 * 1024)
    kp = jit.load(cubin, "h146_l2pf", (256, 1, 1), 0)
    cu = jit.driver()
    A = cu.CUfunction_attribute
    for kk in (k, ko):
        jit.check(cu.cuFuncSetAttribute(kk.function, A.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100), "carveout")
    return k, ko, kp


class _PX(ctypes.Structure):
    _fields_ = [("q", ctypes.c_void_p), ("q_stride", ctypes.c_longlong), ("kn", ctypes.c_void_p),
                ("kn_stride", ctypes.c_longlong), ("blob", ctypes.c_void_p), ("qout", ctypes.c_void_p),
                ("qnope_out", ctypes.c_void_p), ("kv", ctypes.c_void_p), ("kv_stride", ctypes.c_longlong),
                ("loc", ctypes.c_void_p), ("loc_i32", ctypes.c_int), ("ts", ctypes.c_void_p), ("m", ctypes.c_int),
                ("nh", ctypes.c_int), ("kvw", ctypes.c_int)]


def _p(t):
    return 0 if t is None else t.data_ptr()


def _frag_idx(dev):
    L = torch.arange(32, device=dev).view(32, 1, 1)
    j = torch.arange(4, device=dev).view(1, 4, 1)
    e = torch.arange(2, device=dev).view(1, 1, 2)
    I = (L >> 2) + 8 * (j & 1) + 0 * e
    K = 2 * (L & 3) + 8 * (j >> 1) + e
    return I, K


def build_blob(w_qb: torch.Tensor, w_kc: torch.Tensor, cph: int) -> torch.Tensor:
    """w_qb [NH*256, 1536] bf16; w_kc logical [NH, 256 k, 512 c] bf16 (any strides) -> uint8 blob
    [NH*CPH, QB + WK] in the kernel's A-fragment order."""
    nh = w_qb.shape[0] // DN
    rb, cb, mt, ct = DN // cph, 512 // cph, 16 // cph, 32 // cph
    I, K = _frag_idx(w_qb.device)
    parts = []
    for h in range(nh):
        for r in range(cph):
            R = w_qb[h * DN + r * rb: h * DN + (r + 1) * rb]                       # [RB, 1536]
            T = R.reshape(mt, 16, 96, 16).permute(2, 0, 1, 3)                        # [s, mt, i, kk]
            qp = T[:, :, I, K]                                                       # [96, MT, 32, 4, 2]
            R2 = w_kc[h][:, r * cb:(r + 1) * cb].t()                                 # [CB c, 256 k]
            T2 = R2.reshape(ct, 16, 16, 16).permute(2, 0, 1, 3)                      # [s2, ct, i, kk]
            wp = T2[:, :, I, K]                                                      # [16, CT, 32, 4, 2]
            parts.append(torch.cat([qp.reshape(-1), wp.reshape(-1)]))
    return torch.stack(parts).contiguous().view(torch.uint8)


class Abs6:
    """One instance per DSA layer: the permuted weight blob and the launch."""

    def __init__(self, w_qb, w_kc, *, cph=4, nst=11, evf=1, wkreg=0, qfirst=1):
        self.nh = w_qb.shape[0] // DN
        assert w_qb.dtype == torch.bfloat16 and tuple(w_qb.shape) == (self.nh * DN, QA)
        assert tuple(w_kc.shape) == (self.nh, DN, 512)
        mt, ct = 16 // cph, 32 // cph
        assert not wkreg or cph >= 4
        nc = (96 * mt * 512 + (0 if wkreg else 16 * ct * 512)) // 16384
        self.cph, self.nst, self.evf, self.wkreg = cph, min(nst, nc), int(evf), int(wkreg)
        # the producer joins the cluster barriers only after its last issue: every phase-2 chunk must fit the
        # ring without waiting on a phase-2 slot (NST >= NW), or the exchange barrier deadlocks
        assert wkreg or self.nst >= (16 * ct * 512) // 16384, "nst < w_kc chunks: exchange-barrier deadlock"
        self.kcfg = (self.cph, self.nst, self.evf, self.wkreg, int(qfirst))
        self.blob = build_blob(w_qb, w_kc, cph)
        self.ts = None
        _kernels(*self.kcfg)

    def __call__(self, q, kn, qout, kv, loc, kv_stride, *, qnope_out=None, stream=None, kvw=True):
        """q [M, 1536] bf16 (row stride any, inner 1); kn [M, 512] bf16; qout uint8 [M*NH*512]."""
        from sgl_nvidia_mega.common import jit

        k = _kernels(*self.kcfg)[0]
        m = q.shape[0]
        assert 1 <= m <= 8 and q.stride(-1) == 1 and kn.stride(-1) == 1
        s = torch.cuda.current_stream().cuda_stream if stream is None else stream
        P = _PX(q=_p(q), q_stride=q.stride(0), kn=_p(kn), kn_stride=kn.stride(0), blob=_p(self.blob), qout=_p(qout),
                qnope_out=_p(qnope_out), kv=_p(kv), kv_stride=int(kv_stride), loc=_p(loc),
                loc_i32=int(loc is not None and loc.dtype == torch.int32), ts=_p(self.ts), m=m, nh=self.nh,
                kvw=int(bool(kvw) and kv is not None))
        jit.launch(k, (self.nh * self.cph, 1, 1), [P], s, cluster=(self.cph, 1, 1))

    def l2_prefetch(self, stream=None):
        from sgl_nvidia_mega.common import jit

        kp = _kernels(*self.kcfg)[2]
        s = torch.cuda.current_stream().cuda_stream if stream is None else stream
        jit.launch(kp, (1, 1, 1), [ctypes.c_void_p(self.blob.data_ptr()), ctypes.c_longlong(self.blob.numel())], s)


def occupy(nctas: int, ns: int, ts=None, kcfg=(4, 11, 1, 0, 1), stream=None):
    from sgl_nvidia_mega.common import jit

    ko = _kernels(*kcfg)[1]
    s = torch.cuda.current_stream().cuda_stream if stream is None else stream
    jit.launch(ko, (nctas, 1, 1), [ctypes.c_void_p(_p(ts)), ctypes.c_uint(ns)], s)


def regs(k):
    from sgl_nvidia_mega.common import jit

    cu = jit.driver()
    A = cu.CUfunction_attribute
    out = []
    for at in (A.CU_FUNC_ATTRIBUTE_NUM_REGS, A.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES):
        r = cu.cuFuncGetAttribute(at, k.function)
        out.append(int(r[1]) if isinstance(r, tuple) else int(r))
    return tuple(out)
