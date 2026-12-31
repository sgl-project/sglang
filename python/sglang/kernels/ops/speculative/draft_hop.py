# SPDX-License-Identifier: Apache-2.0
"""H98: the NextN draft step boundary ("hop") in one launch (SGLANG_OPT_NEXTN_DRAFT_HOP).

Served TP8 chain between draft step i's LM head and step i+1's decoder layer:
  _draft_topk1_shard_partials -> CA-v2 1-shot push all-reduce -> _draft_topk1_partials_finalize
  -> fused embed + eh_norm (H86) -> replicated eh_proj GEMV (4096 x 8192, 67 MB per rank) -> input_layernorm.
This kernel does everything up to the input_layernorm in one grid of G = 128 GEMV CTAs + 1 reader CTA:
  1. prologue, before griddepcontrol.wait: each GEMV CTA copies its RPC rows of this rank's eh_proj K slice
     (row-parallel: rank r owns columns [r*KS, (r+1)*KS) of [enorm(embed), hnorm(hidden)]) into shared memory
     (a candidate producer issues its copy after its candidate);
  2. full mode (logits given): GEMV CTAs < rows*S reduce one 2048-column split of the LM-head shard to a top-1
     candidate (the served 4 fp32 lanes and NaN mapping) and push its 16 B to every rank's push-plane slot; the reader
     CTA polls the W*S candidates, finalizes as draft_topk1_postprocess_from_partials (leftmost max), writes the
     DraftTopk1Sink (topk_index, topk_p = 1, draft_tokens[:, column], positions += 1) and, on a rank whose slice is in
     the embedding half, publishes the tokens with a release flag (tag = epoch high word + 1) that the GEMV CTAs
     acquire. Front-only mode takes the token ids from ``ids``;
  3. the slice input: enorm(embed[token]) or hnorm(prev_hidden), with eh_norm_sm103's exact reduction order and
     roundings (bit-identical to the served eh_input); the hidden-half ranks do not wait on the token;
  4. GEMV of the slice from shared memory (fp32), the RPC fp32 partials pushed to every rank (one-shot all-reduce
     on the plane, Lamport slots), summed in rank order, rounded once to bf16: eh_proj's output, accumulation
     order only (the served GEMV rounds the same fp32 dot product once, in another K order).
Epoch protocol and slot layout are the CA-v2 push plane's (as H82's topk1_fused): side = epoch & 1, every reader
clears what it read, every CTA commits once; no counters, so it replays in graphs.
"""
from __future__ import annotations

import ctypes
import functools
import logging
import os
from typing import Optional

import torch

from sglang.srt.presets.glm53_flash import C1, TP8_C1, TP16_C1, log_dispatch_once

# H143: early PDL trigger in the hop (after its griddepcontrol.wait) at rows == 1, so the H143 DFRONT front launches
# under the hop and preloads its weights. Only with DFRONT on (its kernels wait on the hop before any read).
_H143_HOP_TRIG = (os.environ.get("SGLANG_OPT_NEXTN_DRAFT_ATTN_FRONT", "0") == "1"
                  and os.environ.get("SGLANG_OPT_NEXTN_DRAFT_HOP_EARLY_TRIGGER", "1") == "1")

# Only used on the contiguous TP4 NextN K shard at M=1. Bit 0 parallelizes
# RMSNorm, bit 1 interleaves the four GEMV rows, bit 2 uses integer top-1.
_TP4_M1 = int(os.environ.get("SGLANG_OPT_NEXTN_DRAFT_HOP_TP4_M1", "0"))
if not 0 <= _TP4_M1 <= 7:
    raise ValueError("SGLANG_OPT_NEXTN_DRAFT_HOP_TP4_M1 must be in [0, 7]")

logger = logging.getLogger(__name__)

NT = 256
HID = 4096
GRID = 128
RPC = HID // GRID
BLK = 2048  # argmax split width (NT * 8)
MAXR = 16
CAND_OFF = 0
AR_OFF = 1 << 16

SOURCE = r"""
typedef unsigned int u32; typedef unsigned long long u64; typedef unsigned short u16;
#define NT 256
#define HID 4096
#define RPC 32
#define BLK 2048
#define MAXR 16
#define CAND_OFF 0
#define AR_OFF 65536
#ifndef SPINMAX
#define SPINMAX 0
#endif
// SPINMAX > 0 (debug): bounded waits; kind k counted in ctl[1 + k]
#define SPIN_GUARD(k) if (SPINMAX && ++spin_ > SPINMAX) { atomicAdd(p.ctl + 1 + (k), 1); break; }
// KS (slice width) and W (world) are -D defines
struct Params {
  const u16* logits; const long long* ids; long long* tidx; float* tp; long long* pos; long long* dtok;
  const u16* emb; const u16* prev; const u16* enw; const u16* hnw; const u16* wsl; u16* out; int* ctl;
  u64 ws[16]; u64* epoch; u64* ts;
  int lstride; int lw; int colbase; int vocab; int rank; int rows; int S; int pstride; int ostride;
  int dtstride; int dtcol; float eps; u32 slot_bytes;
};
#define TS(k) do { if (p.ts && threadIdx.x == 0) { u64 t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); p.ts[blockIdx.x * 16 + (k)] = t_; } } while (0)
static __device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }
static __device__ __forceinline__ u32 nz(u32 w) { return w == 0u ? 0x80000000u : w; }
static __device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float((h & 0xffffu) << 16); }
static __device__ __forceinline__ u32 f2bf(float f) { u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(f)); return (u32)h; }
static __device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
static __device__ __forceinline__ void ld4_sys(u64 a, u32& x0, u32& x1, u32& x2, u32& x3) {
  asm volatile("ld.relaxed.sys.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "l"(a) : "memory");
}
static __device__ __forceinline__ void st4_sys(u64 a, u32 x0, u32 x1, u32 x2, u32 x3) {
  asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(a), "r"(x0), "r"(x1), "r"(x2), "r"(x3) : "memory");
}
static __device__ __forceinline__ void st4_zero(u64 a) {
  asm volatile("st.global.v4.u32 [%0], {%1,%1,%1,%1};" :: "l"(a), "r"(0u) : "memory");
}

// eh_norm_sm103_bf16_kernel<4>'s reduction, one row per warp: lane l plays threads l + 32 m (m = 0..3) of the served
// 128-thread block (vec ids t + 128 i, fma in element order), each m's xor tree is the served warp m's, and the four
// warp sums are added in order 0..3: bit-identical. Then the slice's outputs bf16(x * rstd * w).
static __device__ __forceinline__ void norm_rows(const Params& p, bool ehalf, int koff, const long long* s_tok,
                                                 int rows, u16* xsm, float* s_rstd, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  const u16* const w = ehalf ? p.enw : p.hnw;
#if TP4_M1 & 1
  // One warp per original group of 32 threads. Keep the sequential FMA
  // order and XOR tree for each group and the order of the four sums.
  __shared__ float sums[4];
  if (warp < 4) {
    const u16* const x = ehalf ? p.emb + (u64)s_tok[0] * HID : p.prev;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 a = ((const uint4*)x)[tid + 128 * i];
      const u32 q[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        ss = fmaf(__uint_as_float(q[j] << 16), __uint_as_float(q[j] << 16), ss);
        ss = fmaf(__uint_as_float(q[j] & 0xffff0000u), __uint_as_float(q[j] & 0xffff0000u), ss);
      }
    }
#pragma unroll
    for (int s = 16; s >= 1; s >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, s);
    if (!lane) sums[warp] = ss;
  }
  __syncthreads();
  if (!tid) s_rstd[0] = rsqrtf((sums[0] + sums[1] + sums[2] + sums[3]) * (1.0f / 4096.0f) + p.eps);
#else
  for (int r = warp; r < rows; r += NT / 32) {
    const u16* const x = ehalf ? p.emb + (u64)s_tok[r] * HID : p.prev + (u64)r * p.pstride;
    uint4 v[4][4];
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
      for (int i = 0; i < 4; ++i) v[m][i] = ((const uint4*)x)[lane + 32 * m + 128 * i];
    float wsum[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const u32 q[4] = {v[m][i].x, v[m][i].y, v[m][i].z, v[m][i].w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float a = __uint_as_float(q[j] << 16), b = __uint_as_float(q[j] & 0xffff0000u);
          ss = fmaf(a, a, ss); ss = fmaf(b, b, ss);
        }
      }
      ss += __shfl_xor_sync(0xffffffffu, ss, 16); ss += __shfl_xor_sync(0xffffffffu, ss, 8);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4); ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      wsum[m] = ss;
    }
    const float tot = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    if (lane == 0) s_rstd[r] = rsqrtf(tot * (1.0f / 4096.0f) + p.eps);
  }
#endif
  __syncthreads();
  // the slices, every thread
  for (int j = tid; j < rows * (KS / 8); j += NT) {
    const int r = j / (KS / 8), c = j % (KS / 8);
    const u16* const x = ehalf ? p.emb + (u64)s_tok[r] * HID : p.prev + (u64)r * p.pstride;
    const float rstd = s_rstd[r];
    const uint4 a = ((const uint4*)x)[koff / 8 + c], b = ((const uint4*)w)[koff / 8 + c];
    const u32 qa[4] = {a.x, a.y, a.z, a.w}, qb[4] = {b.x, b.y, b.z, b.w};
    u32 o[4];
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      const float x0 = __uint_as_float(qa[jj] << 16), x1 = __uint_as_float(qa[jj] & 0xffff0000u);
      const float w0 = __uint_as_float(qb[jj] << 16), w1 = __uint_as_float(qb[jj] & 0xffff0000u);
      o[jj] = f2bf(x0 * rstd * w0) | (f2bf(x1 * rstd * w1) << 16);
    }
    ((uint4*)(xsm + r * KS))[c] = make_uint4(o[0], o[1], o[2], o[3]);
  }
  __syncthreads();
}


#define GRID 128
#define MAXC 1024
// The reader CTA: poll the W*S candidates of each row, finalize like draft_topk1_postprocess_from_partials (leftmost
// max), clear the slots, write the sink.
static __device__ __forceinline__ void read_tokens(const Params& p, u64 ebase, u32* s_c, int rows, int tid,
                                                bool publish, u32 tag, long long pos0) {
  const int nc = W * p.S;
  for (int j = tid; j < rows * nc; j += NT) {
    const int row = j / nc, c = j % nc, owner = c / p.S, s = c % p.S;
    const u64 a = p.ws[p.rank] + ebase + (u64)owner * p.slot_bytes + CAND_OFF + (u64)(row * p.S + s) * 16;
    u32 x0, x1, x2, x3; int spin_ = 0;
    do { ld4_sys(a, x0, x1, x2, x3); SPIN_GUARD(0) } while (x0 == 0u || x1 == 0u || x2 == 0u || x3 == 0u);
    st4_zero(a);
    s_c[j * 4 + 0] = x0; s_c[j * 4 + 1] = x1; s_c[j * 4 + 2] = x2; s_c[j * 4 + 3] = x3;
  }
  __syncthreads();
  TS(8);
  // warp w finalizes rows w, w+8: leftmost max over the candidates in (owner, split) = column order
  const int lane = tid & 31;
  for (int row = tid >> 5; row < rows; row += NT / 32) {
    float best = __uint_as_float(0xff800000u); int bj = 0x7fffffff;
    for (int c = lane; c < nc; c += 32) {
      const u32* q = s_c + (row * nc + c) * 4;
      const u32 hi = (u32)__uint_as_float(q[0]), lo = (u32)__uint_as_float(q[1]);
      const float v = __uint_as_float((hi << 16) | lo);
      if (v > best || (v == best && c < bj)) { best = v; bj = c; }
    }
#pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best, s); const int oj = __shfl_xor_sync(0xffffffffu, bj, s);
      if (ov > best || (ov == best && oj < bj)) { best = ov; bj = oj; }
    }
    if (bj == 0x7fffffff) bj = 0;  // every candidate -inf (the served loop keeps index 0)
    if (lane == 0) {
      const long long t = (long long)__uint_as_float(s_c[(row * nc + bj) * 4 + 2]);
      // the GEMV CTAs of an embedding-half rank acquire (tag << 32 | token) per row: one 8 B release, no fence
      if (publish)
        asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(p.ctl + 16 + 2 * row), "l"(((u64)tag << 32) | (u64)t) : "memory");
      p.tidx[row] = t; p.tp[row] = 1.0f;
      if (p.dtok) p.dtok[(u64)row * p.dtstride + p.dtcol] = t;
    }
  }
  if (p.pos && tid < rows) p.pos[tid] = pos0 + 1;  // loaded at the reader's start
  __syncthreads();
}

static __device__ __forceinline__ void prefetch_rows(const Params& p, uint4* smem4, int n0, int tid) {
  const uint4* src = (const uint4*)(p.wsl + (u64)n0 * KS);
  for (int i = tid; i < RPC * KS / 8; i += NT)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_u32(smem4 + i)), "l"(src + i) : "memory");
  asm volatile("cp.async.commit_group;" ::: "memory");
}

extern "C" __global__ void __launch_bounds__(NT, 1) draft_hop(const __grid_constant__ Params p) {
  // CTAs 0..GRID-1: one RPC-row block of the GEMV each (and the top-1 candidates); CTA GRID: the reader (polls the
  // candidates, writes the sink, publishes the tokens to the GEMV CTAs of an embedding-half rank). A dedicated reader:
  // polling from a GEMV CTA queued behind its SM's in-flight weight prefetch (+5 us at TP4).
  extern __shared__ __align__(16) uint4 smem4[];
  u16* const wsm = (u16*)smem4;                 // [RPC][KS]
  u16* const xsm = wsm + RPC * KS;              // [MAXR][KS]
  __shared__ float s_wv[NT / 32]; __shared__ int s_wi[NT / 32], s_wn[NT / 32];
  __shared__ long long s_tok[MAXR];
  __shared__ float s_rstd[MAXR];
  __shared__ float s_part[MAXR][RPC];
  const int cta = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int n0 = cta * RPC;
#if TP4_M1
  static_assert(KS == 2048 && W == 4, "requires the TP4 EH K shard");
  constexpr int rows = 1;
#else
  const int rows = p.rows;
#endif
  const bool reader = cta == GRID;
  TS(0);
  const bool producer = !reader && p.logits != nullptr && cta < rows * p.S;
  // 1. this CTA's weight rows, before the wait (static weights); a candidate producer issues them after its candidate
  // (its logits loads would queue behind its SM's prefetch)
  if (!reader && !producer) prefetch_rows(p, smem4, n0, tid);
  asm volatile("griddepcontrol.wait;" ::: "memory");
#if H143_TRIG
  // H143: let the dependent (the H143 DFRONT front, which itself waits on this grid) launch now and preload its
  // weights under the hop; it does not read anything before its own griddepcontrol.wait.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  TS(1);
  const u32 ehi = ((volatile u32*)p.epoch)[1];
  const u64 ebase = (u64)(ehi & 1u) * W * p.slot_bytes;
  const u32 tag = ehi + 1u;
  const int kglob = p.rank * KS;
  const bool ehalf = kglob < HID;                // this rank's slice is in enorm(embed)
  const int koff = ehalf ? kglob : kglob - HID;
  const bool full = p.logits != nullptr;
  if (reader) {
    if (full) {
      const long long pos0 = (p.pos && tid < rows) ? p.pos[tid] : 0;  // issued before the poll
      read_tokens(p, ebase, (u32*)smem4, rows, tid, ehalf, tag, pos0);  // candidates in the reader's dynamic smem
    }
    TS(9);
  } else {
    // 2a. top-1 candidates of this rank's shard
    if (producer) {
      const int row = cta / p.S, split = cta % p.S;
#if TP4_M1 & 4
      // Sortable 17-bit score, 11-bit reverse position, and zero sign.
      // Signed zeros tie. The only non-BF16 value, NaN mapped to -1e30f,
      // lies strictly between BF16 0xf14a and 0xf149, so gets an odd key.
      constexpr u32 sentinel = 2u * (65536u - 0xf149u) - 1u;
      const int local = split * BLK + tid * 8;
      u32 key = 0;
      int fnan = 0x7fffffff;
      if (local < p.lw) {
        const uint4 a = *(const uint4*)(p.logits + local);
        const u32 q[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const u32 b = (q[j >> 1] >> (16 * (j & 1))) & 65535u;
          const int col = p.colbase + local + j;
          const bool nan = (b & 32767u) > 0x7f80u;
          if (nan && col < p.vocab) fnan = min(fnan, col);
          const u32 mag = (b >> 15) ? 65536u - b : b + 32768u;
          const u32 ord = nan ? sentinel : 2u * mag;
          const u32 candidate = (ord << 12) | ((BLK - 1 - (tid * 8 + j)) << 1) | (b >> 15);
          if (col < p.vocab) key = max(key, candidate);
        }
      }
      key = __reduce_max_sync(0xffffffffu, key);
      fnan = __reduce_min_sync(0xffffffffu, fnan);
      if (!lane) { s_wi[warp] = (int)key; s_wn[warp] = fnan; }
      __syncthreads();
      if (!warp) {
        key = __reduce_max_sync(0xffffffffu, lane < NT / 32 ? (u32)s_wi[lane] : 0u);
        fnan = __reduce_min_sync(0xffffffffu, lane < NT / 32 ? s_wn[lane] : 0x7fffffff);
        if (tid < W) {
          const u32 ord = key >> 12;
          const u32 b = (key & 1) ? (65536u - (ord >> 1)) : ((ord >> 1) - 32768u);
          const u32 bits = !key ? 0xff800000u : ord == sentinel ? __float_as_uint(-1e30f) : b << 16;
          const int bi = !key ? 0x7fffffff : p.colbase + split * BLK + BLK - 1 - ((key >> 1) & (BLK - 1));
          const u32 c0 = nz(__float_as_uint((float)(bits >> 16))), c1 = nz(__float_as_uint((float)(bits & 0xffffu)));
          const u32 c2 = nz(__float_as_uint((float)bi)), c3 = nz(__float_as_uint(fnan < 0x7fffffff ? (float)fnan : -1.0f));
          st4_sys(p.ws[tid] + ebase + (u64)p.rank * p.slot_bytes + CAND_OFF + (u64)split * 16, c0, c1, c2, c3);
        }
      }
#else
      float bv = __uint_as_float(0xff800000u); int bi = 0x7fffffff, fnan = 0x7fffffff;
      const int local = split * BLK + tid * 8;
      const u16* src = p.logits + (u64)row * p.lstride + local;
      float v[8];
      if (local + 8 <= p.lw) {
        const uint4 a = *(const uint4*)src; const u32 q[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) { v[2 * j] = __uint_as_float(q[j] << 16); v[2 * j + 1] = __uint_as_float(q[j] & 0xffff0000u); }
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = local + j < p.lw ? __uint_as_float(((u32)src[j]) << 16) : __uint_as_float(0xff800000u);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = p.colbase + local + j; float x = v[j];
        if (local + j >= p.lw || col >= p.vocab) continue;
        if (x != x) { fnan = min(fnan, col); x = -1e30f; }
        if (better(x, col, bv, bi)) { bv = x; bi = col; }
      }
#pragma unroll
      for (int s = 16; s >= 1; s >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, s); const int oi = __shfl_xor_sync(0xffffffffu, bi, s);
        fnan = min(fnan, __shfl_xor_sync(0xffffffffu, fnan, s));
        if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
      }
      if (lane == 0) { s_wv[warp] = bv; s_wi[warp] = bi; s_wn[warp] = fnan; }
      __syncthreads();
      if (tid < W) {
#pragma unroll
        for (int w = 0; w < NT / 32; ++w) {
          if (better(s_wv[w], s_wi[w], bv, bi)) { bv = s_wv[w]; bi = s_wi[w]; }
          fnan = min(fnan, s_wn[w]);
        }
        const u32 bits = __float_as_uint(bv);
        const u32 c0 = nz(__float_as_uint((float)(bits >> 16))), c1 = nz(__float_as_uint((float)(bits & 0xffffu)));
        const u32 c2 = nz(__float_as_uint((float)bi)), c3 = nz(__float_as_uint(fnan < 0x7fffffff ? (float)fnan : -1.0f));
        st4_sys(p.ws[tid] + ebase + (u64)p.rank * p.slot_bytes + CAND_OFF + (u64)(row * p.S + split) * 16, c0, c1, c2, c3);
      }
#endif
      prefetch_rows(p, smem4, n0, tid);
      __syncthreads();
    }
    TS(2);
    // 2b. tokens (embedding-half ranks only: the hidden-half slice does not depend on them)
    if (ehalf) {
      if (full) {
        if (tid < rows) {
          u64 v; int spin_ = 0;
          do { asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p.ctl + 16 + 2 * tid) : "memory"); SPIN_GUARD(2) } while ((u32)(v >> 32) != tag);
          s_tok[tid] = (long long)(v & 0xffffffffull);
        }
      } else if (tid < rows) {
        s_tok[tid] = p.ids[tid];
      }
    }
    __syncthreads();
    TS(3);
    // 3. slice inputs
    norm_rows(p, ehalf, koff, s_tok, rows, xsm, s_rstd, tid);
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    TS(4);
    // 4. GEMV: warp w takes rows w, w+8, w+16, w+24 of the CTA's RPC; lane takes 16 B pieces lane + 32 j
#if TP4_M1 & 2
    // Every lane accumulates four independent output rows in parallel.
    // The original element order and per-row XOR reduction are unchanged.
    float acc[4] = {};
#pragma unroll
    for (int j = 0; j < KS / 256; ++j) {
      const uint4 xv = ((const uint4*)xsm)[lane + 32 * j];
      const u32 qx[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint4 wr = ((const uint4*)(wsm + (warp + 8 * i) * KS))[lane + 32 * j];
        const u32 qw[4] = {wr.x, wr.y, wr.z, wr.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          acc[i] = fmaf(__uint_as_float(qw[k] << 16), __uint_as_float(qx[k] << 16), acc[i]);
          acc[i] = fmaf(__uint_as_float(qw[k] & 0xffff0000u), __uint_as_float(qx[k] & 0xffff0000u), acc[i]);
        }
      }
    }
#pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], s);
    }
    if (!lane) {
#pragma unroll
      for (int i = 0; i < 4; ++i) s_part[0][warp + 8 * i] = acc[i];
    }
#else
    for (int i = warp; i < RPC; i += NT / 32) {
      uint4 wr[KS / 256];
#pragma unroll
      for (int j = 0; j < KS / 256; ++j) wr[j] = ((const uint4*)(wsm + i * KS))[lane + 32 * j];
      for (int r = 0; r < rows; ++r) {
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < KS / 256; ++j) {
          const uint4 xv = ((const uint4*)(xsm + r * KS))[lane + 32 * j];
          const u32 qw[4] = {wr[j].x, wr[j].y, wr[j].z, wr[j].w}, qx[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            acc = fmaf(__uint_as_float(qw[k] << 16), __uint_as_float(qx[k] << 16), acc);
            acc = fmaf(__uint_as_float(qw[k] & 0xffff0000u), __uint_as_float(qx[k] & 0xffff0000u), acc);
          }
        }
#pragma unroll
        for (int s = 16; s >= 1; s >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, s);
        if (lane == 0) s_part[r][i] = acc;
      }
    }
#endif
    __syncthreads();
    TS(5);
    // 5. one-shot all-reduce of the fp32 partials: push RPC floats per row to every rank, poll every (row, source)
    // at once into the free xsm buffer, sum in rank order
    for (int j = tid; j < rows * W * (RPC / 4); j += NT) {
      const int r = j / (W * (RPC / 4)), d = (j / (RPC / 4)) % W, v = j % (RPC / 4);
      const u64 off = ebase + (u64)p.rank * p.slot_bytes + AR_OFF + ((u64)r * HID + n0) * 4 + v * 16;
      st4_sys(p.ws[d] + off, nz(__float_as_uint(s_part[r][4 * v])), nz(__float_as_uint(s_part[r][4 * v + 1])),
              nz(__float_as_uint(s_part[r][4 * v + 2])), nz(__float_as_uint(s_part[r][4 * v + 3])));
    }
    TS(6);
    float* const s_rx = (float*)xsm;              // [rows][W][RPC] (W * RPC * 4 <= KS * 2)
    for (int j = tid; j < rows * W * (RPC / 4); j += NT) {
      const int r = j / (W * (RPC / 4)), src = (j / (RPC / 4)) % W, v = j % (RPC / 4);
      const u64 a = p.ws[p.rank] + ebase + (u64)src * p.slot_bytes + AR_OFF + ((u64)r * HID + n0) * 4 + v * 16;
      u32 x0, x1, x2, x3; int spin_ = 0;
      do { ld4_sys(a, x0, x1, x2, x3); SPIN_GUARD(1) } while (x0 == 0u || x1 == 0u || x2 == 0u || x3 == 0u);
      st4_zero(a);
      ((uint4*)s_rx)[j] = make_uint4(x0, x1, x2, x3);
    }
    __syncthreads();
    for (int j = tid; j < rows * RPC; j += NT) {
      const int r = j / RPC, k = j % RPC;
      float acc = s_rx[(r * W) * RPC + k];
#pragma unroll
      for (int src = 1; src < W; ++src) acc += s_rx[(r * W + src) * RPC + k];
      p.out[(u64)r * p.ostride + n0 + k] = (u16)f2bf(acc);
    }
  }
  TS(7);
  // 6. EpochCounter::commit: CTA 0 adds 2^32 - (G - 1), the others 1 (the side flips at the last commit, after every
  // CTA has read it)
  if (tid == 0) {
    const u64 add = cta == 0 ? ((u64)1 << 32) - (u64)(gridDim.x - 1) : (u64)1;
    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"(p.epoch), "l"(add) : "memory");
  }
}
"""


class _Params(ctypes.Structure):
    _fields_ = (
        [(n, ctypes.c_void_p) for n in ("logits", "ids", "tidx", "tp", "pos", "dtok", "emb", "prev", "enw", "hnw",
                                        "wsl", "out", "ctl")]
        + [("ws", ctypes.c_uint64 * 16), ("epoch", ctypes.c_void_p), ("ts", ctypes.c_void_p)]
        + [(n, ctypes.c_int) for n in ("lstride", "lw", "colbase", "vocab", "rank", "rows", "S", "pstride",
                                       "ostride", "dtstride", "dtcol")]
        + [("eps", ctypes.c_float), ("slot_bytes", ctypes.c_uint32)]
    )


@functools.lru_cache(maxsize=None)
def _kernel(world: int, h143_trig: int = 0, tp4_m1: int = 0):
    from sgl_nvidia_mega.common import jit

    ks = 2 * HID // world
    major, minor = torch.cuda.get_device_capability()
    cubin = jit.compile_source(SOURCE, f"h98_draft_hop_w{world}_s{os.environ.get('SGLANG_OPT_NEXTN_DRAFT_HOP_SPINMAX', '0')}"
                               + (f"_h143t" if h143_trig else ""), f"sm_{major}{minor}a",
                               ("-std=c++17", f"-DTP4_M1={tp4_m1}", f"-DKS={ks}", f"-DW={world}", f"-DH143_TRIG={int(h143_trig)}",
                                f"-DSPINMAX={int(os.environ.get('SGLANG_OPT_NEXTN_DRAFT_HOP_SPINMAX', '0'))}"))
    smem = (RPC * ks + MAXR * ks) * 2
    return jit.load(cubin, "draft_hop", (NT, 1, 1), smem)


class PushPlane:
    """Raw view of a CA-v2 push plane: every rank's slot base, the local epoch word, the slot stride."""

    def __init__(self, ptrs, epoch: torch.Tensor, slot_bytes: int, rank: int, world: int):
        self.ptrs, self.epoch, self.slot_bytes, self.rank, self.world = list(ptrs), epoch, int(slot_bytes), rank, world


class HopState:
    """Per draft model: this rank's eh_proj K slice, the counter word, the plane."""

    def __init__(
        self, eh_weight: torch.Tensor, plane, rank: int, world: int, *, tp4_shard: bool = False
    ):
        assert eh_weight.dtype == torch.bfloat16
        assert world in (2, 4, 8) and plane.world == world and plane.rank == rank
        ks = 2 * HID // world
        self.world, self.rank, self.ks = world, rank, ks
        if tp4_shard:
            # Mega's RowParallelEhProjModule already owns precisely this rank's K range.
            assert world == 4 and eh_weight.shape == (HID, ks)
            assert eh_weight.is_contiguous() and eh_weight.data_ptr() % 16 == 0
            self.wslice = eh_weight
        else:
            assert eh_weight.shape == (HID, 2 * HID)
            self.wslice = eh_weight[:, rank * ks:(rank + 1) * ks].contiguous()
        self.plane = plane
        self.ctl = torch.zeros(64, dtype=torch.int32, device=eh_weight.device)
        assert AR_OFF + MAXR * HID * 4 <= plane.slot_bytes, plane.slot_bytes
        self.tp4_m1 = _TP4_M1 if tp4_shard else 0
        self.table8 = None
        self.table = None
        for mask in {0, self.tp4_m1}:
            _kernel(world, 0, mask)
            if _H143_HOP_TRIG:
                _kernel(world, 1, mask)

    def prepare_table(self, weight, emb, enorm, eps, vocab):
        from sglang.kernels.ops.speculative.h98_table import ProjectedEmbeddings

        assert self.tp4_m1 == 7 and self.world == 4
        self.table = ProjectedEmbeddings(
            SOURCE, weight, emb, enorm, eps, vocab, self.rank, _H143_HOP_TRIG,
        )

    def prepare_table8(self, weight, emb, enorm, eps, vocab):
        from sglang.kernels.ops.speculative.h98_table8 import ProjectedEmbeddings

        assert self.world == 8
        self.table8 = ProjectedEmbeddings(
            SOURCE, weight, emb, enorm, eps, vocab, self.rank, _H143_HOP_TRIG,
        )


def draft_hop(
    state: HopState,
    *,
    emb: torch.Tensor,
    prev_hidden: torch.Tensor,
    enorm_w: torch.Tensor,
    hnorm_w: torch.Tensor,
    eps: float,
    out: Optional[torch.Tensor] = None,
    ids: Optional[torch.Tensor] = None,
    logits: Optional[torch.Tensor] = None,
    vocab_size: int = 0,
    topk_p: Optional[torch.Tensor] = None,
    topk_index: Optional[torch.Tensor] = None,
    positions: Optional[torch.Tensor] = None,
    draft_tokens: Optional[torch.Tensor] = None,
    draft_token_column: int = 0,
    ts: Optional[torch.Tensor] = None,
    h143_trig: bool = False,
) -> torch.Tensor:
    """eh_proj(eh_norm(embed[token], prev_hidden)) for every row, the token from ``ids`` (front-only) or from the
    LM-head shard ``logits`` through the top-1 exchange (full mode; also writes the sink)."""
    from sgl_nvidia_mega.common import jit

    rows = prev_hidden.shape[0]
    assert 0 < rows <= MAXR and prev_hidden.stride(1) == 1 and prev_hidden.dtype == torch.bfloat16
    if out is None:
        out = torch.empty((rows, HID), dtype=torch.bfloat16, device=prev_hidden.device)
    P = _Params()
    if logits is not None:
        assert logits.dtype == torch.bfloat16 and logits.stride(1) == 1 and logits.shape[0] == rows
        lw = logits.shape[1]
        S = (lw + BLK - 1) // BLK
        assert rows * S <= GRID and state.world * S * rows <= 1024 and state.world * lw < (1 << 24)
        P.logits, P.lstride, P.lw, P.colbase, P.vocab, P.S = (logits.data_ptr(), logits.stride(0), lw,
                                                               state.rank * lw, vocab_size, S)
        P.tidx, P.tp = topk_index.data_ptr(), topk_p.data_ptr()
        P.pos = positions.data_ptr() if positions is not None else 0
        if draft_tokens is not None:
            assert draft_tokens.dtype == torch.long and draft_tokens.stride(1) == 1
            P.dtok, P.dtstride, P.dtcol = draft_tokens.data_ptr(), draft_tokens.stride(0), draft_token_column
    else:
        assert ids is not None and ids.dtype == torch.long and ids.numel() == rows and ids.is_contiguous()
        P.ids = ids.data_ptr()
    P.emb, P.prev, P.enw, P.hnw = emb.data_ptr(), prev_hidden.data_ptr(), enorm_w.data_ptr(), hnorm_w.data_ptr()
    P.wsl, P.out, P.ctl = state.wslice.data_ptr(), out.data_ptr(), state.ctl.data_ptr()
    for i, ptr in enumerate(state.plane.ptrs):
        P.ws[i] = ptr
    P.epoch = state.plane.epoch.data_ptr()
    P.ts = ts.data_ptr() if ts is not None else 0
    P.rank, P.rows, P.pstride, P.ostride = state.rank, rows, prev_hidden.stride(0), out.stride(0)
    P.eps, P.slot_bytes = float(eps), state.plane.slot_bytes
    trig = int(_H143_HOP_TRIG and h143_trig and rows == 1)  # draft decode only (the H143 DFRONT front follows)
    if TP16_C1 and state.world == 16:
        assert rows == 1 and ts is None
        assert logits is None or (
            logits.shape == (1, 9680) and logits.data_ptr() % 16 == 0
            and vocab_size == state.vocab
        )
        state.launch(P, trig)
        log_dispatch_once("h98_table16", __file__, tp=state.world, rows=rows)
        return out
    if (
        TP8_C1 and state.table8 is not None and rows == 1 and ts is None
        and (logits is None or (
            logits.shape[1] == 19360 and logits.data_ptr() % 16 == 0
            and vocab_size == state.table8.vocab
        ))
    ):
        state.table8.launch(P, trig)
        log_dispatch_once("h98_table8", __file__, tp=state.world, rows=rows)
        return out
    mask = state.tp4_m1 if rows == 1 else 0
    if mask and logits is not None and (logits.shape[1] != 38720 or logits.data_ptr() % 16 or vocab_size <= 3 * 38720):
        mask = 0
    if (
        C1 and mask == 7 and state.table is not None and ts is None
        and (logits is None or vocab_size == state.table.vocab)
    ):
        state.table.launch(P, trig)
        log_dispatch_once("h98_table4", __file__, tp=state.world, rows=rows)
        return out
    jit.launch(_kernel(state.world, trig, mask), (GRID + 1, 1, 1), [P], torch.cuda.current_stream().cuda_stream)
    return out
