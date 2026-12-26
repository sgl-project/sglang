# SPDX-License-Identifier: Apache-2.0
"""H98: the NextN draft step boundary ("hop") in one launch (SGLANG_OPT_H98_HOP).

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

// eh_norm_sm103_bf16_kernel<4>'s reduction (128 threads: vec ids t + 128 i, fma in element order, xor warp sum,
// warps 0..3 in order), then the slice's outputs bf16(x * rstd * w). Threads 0..127 take part; xs gets KS values.
static __device__ __forceinline__ void norm_slice(const u16* x, const u16* w, int koff, float eps, u16* xs,
                                                  float* s_ws, int tid) {
  if (tid < 128) {
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 v = ((const uint4*)x)[tid + 128 * i];
      const u32 q[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float a = __uint_as_float(q[j] << 16), b = __uint_as_float(q[j] & 0xffff0000u);
        ss = fmaf(a, a, ss); ss = fmaf(b, b, ss);
      }
    }
    ss += __shfl_xor_sync(0xffffffffu, ss, 16); ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4); ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    if ((tid & 31) == 0) s_ws[tid >> 5] = ss;
  }
  __syncthreads();
  const float tot = s_ws[0] + s_ws[1] + s_ws[2] + s_ws[3];
  const float rstd = rsqrtf(tot * (1.0f / 4096.0f) + eps);
  for (int v = tid; v < KS / 8; v += NT) {
    const uint4 a = ((const uint4*)x)[koff / 8 + v], b = ((const uint4*)w)[koff / 8 + v];
    const u32 qa[4] = {a.x, a.y, a.z, a.w}, qb[4] = {b.x, b.y, b.z, b.w};
    u32 o[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float x0 = __uint_as_float(qa[j] << 16), x1 = __uint_as_float(qa[j] & 0xffff0000u);
      const float w0 = __uint_as_float(qb[j] << 16), w1 = __uint_as_float(qb[j] & 0xffff0000u);
      o[j] = f2bf(x0 * rstd * w0) | (f2bf(x1 * rstd * w1) << 16);
    }
    ((uint4*)xs)[v] = make_uint4(o[0], o[1], o[2], o[3]);
  }
  __syncthreads();
}


#define GRID 128
#define MAXC 1024
// The reader CTA: poll the W*S candidates of each row, finalize like draft_topk1_postprocess_from_partials (leftmost
// max), clear the slots, write the sink.
static __device__ __forceinline__ void read_tokens(const Params& p, u64 ebase, u32* s_c, long long* s_tok, int rows,
                                                int tid) {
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
      s_tok[row] = t;
      p.tidx[row] = t; p.tp[row] = 1.0f;
      if (p.dtok) p.dtok[(u64)row * p.dtstride + p.dtcol] = t;
      if (p.pos) p.pos[row] = p.pos[row] + 1;
    }
  }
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
  __shared__ float s_ws[4];
  __shared__ float s_wv[NT / 32]; __shared__ int s_wi[NT / 32], s_wn[NT / 32];
  __shared__ u32 s_c[MAXC * 4];                 // candidates (rows * W * S <= MAXC)
  __shared__ long long s_tok[MAXR];
  __shared__ float s_part[MAXR][RPC];
  __shared__ float s_in[W][RPC];
  const int cta = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int n0 = cta * RPC, rows = p.rows;
  const bool reader = cta == GRID;
  TS(0);
  const bool producer = !reader && p.logits != nullptr && cta < rows * p.S;
  // 1. this CTA's weight rows, before the wait (static weights); a candidate producer issues them after its candidate
  // (its logits loads would queue behind its SM's prefetch)
  if (!reader && !producer) prefetch_rows(p, smem4, n0, tid);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  TS(1);
  const u32 ehi = ((volatile u32*)p.epoch)[1];
  const u64 ebase = (u64)(ehi & 1u) * W * p.slot_bytes;
  const u32 tag = ehi + 1u;
  const int kglob = p.rank * KS;
  const bool ehalf = kglob < HID;                // this rank's slice is in enorm(embed)
  const int koff = ehalf ? kglob : kglob - HID;
  const bool full = p.logits != nullptr;
  volatile long long* const gtok = (volatile long long*)(p.ctl + 16);
  if (reader) {
    if (full) {
      read_tokens(p, ebase, s_c, s_tok, rows, tid);
      if (ehalf) {
        if (tid < rows) gtok[tid] = s_tok[tid];
        __syncthreads();
        if (tid == 0) { __threadfence(); asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p.ctl + 8), "r"(tag) : "memory"); }
      }
    }
    TS(9);
  } else {
    // 2a. top-1 candidates of this rank's shard
    if (producer) {
      const int row = cta / p.S, split = cta % p.S;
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
      prefetch_rows(p, smem4, n0, tid);
      __syncthreads();
    }
    TS(2);
    // 2b. tokens (embedding-half ranks only: the hidden-half slice does not depend on them)
    if (ehalf) {
      if (full) {
        if (tid == 0) {
          u32 f; int spin_ = 0;
          do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(f) : "l"(p.ctl + 8) : "memory"); SPIN_GUARD(2) } while (f != tag);
        }
        __syncthreads();
        if (tid < rows) s_tok[tid] = gtok[tid];
      } else if (tid < rows) {
        s_tok[tid] = p.ids[tid];
      }
    }
    __syncthreads();
    TS(3);
    // 3. slice inputs
    for (int r = 0; r < rows; ++r) {
      const u16* x = ehalf ? p.emb + (u64)s_tok[r] * HID : p.prev + (u64)r * p.pstride;
      norm_slice(x, ehalf ? p.enw : p.hnw, koff, p.eps, xsm + r * KS, s_ws, tid);
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    TS(4);
    // 4. GEMV: warp w takes rows w, w+8, w+16, w+24 of the CTA's RPC; lane takes 16 B pieces lane + 32 j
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
    __syncthreads();
    TS(5);
    // 5. one-shot all-reduce of the fp32 partials: push RPC floats per row to every rank, poll, sum in rank order
    for (int r = 0; r < rows; ++r) {
      if (tid < W * (RPC / 4)) {
        const int d = tid / (RPC / 4), v = tid % (RPC / 4);
        const u64 off = ebase + (u64)p.rank * p.slot_bytes + AR_OFF + ((u64)r * HID + n0) * 4 + v * 16;
        st4_sys(p.ws[d] + off, nz(__float_as_uint(s_part[r][4 * v])), nz(__float_as_uint(s_part[r][4 * v + 1])),
                nz(__float_as_uint(s_part[r][4 * v + 2])), nz(__float_as_uint(s_part[r][4 * v + 3])));
      }
    }
    TS(6);
    for (int r = 0; r < rows; ++r) {
      if (tid < W * (RPC / 4)) {
        const int s = tid / (RPC / 4), v = tid % (RPC / 4);
        const u64 a = p.ws[p.rank] + ebase + (u64)s * p.slot_bytes + AR_OFF + ((u64)r * HID + n0) * 4 + v * 16;
        u32 x0, x1, x2, x3; int spin_ = 0;
        do { ld4_sys(a, x0, x1, x2, x3); SPIN_GUARD(1) } while (x0 == 0u || x1 == 0u || x2 == 0u || x3 == 0u);
        st4_zero(a);
        s_in[s][4 * v] = __uint_as_float(x0); s_in[s][4 * v + 1] = __uint_as_float(x1);
        s_in[s][4 * v + 2] = __uint_as_float(x2); s_in[s][4 * v + 3] = __uint_as_float(x3);
      }
      __syncthreads();
      if (tid < RPC) {
        float acc = s_in[0][tid];
#pragma unroll
        for (int s = 1; s < W; ++s) acc += s_in[s][tid];
        p.out[(u64)r * p.ostride + n0 + tid] = (u16)f2bf(acc);
      }
      __syncthreads();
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
def _kernel(world: int):
    from sgl_nvidia_mega.common import jit

    ks = 2 * HID // world
    major, minor = torch.cuda.get_device_capability()
    cubin = jit.compile_source(SOURCE, f"h98_draft_hop_w{world}_s{os.environ.get('SGLANG_OPT_H98_SPINMAX', '0')}", f"sm_{major}{minor}a",
                               ("-std=c++17", f"-DKS={ks}", f"-DW={world}",
                                f"-DSPINMAX={int(os.environ.get('SGLANG_OPT_H98_SPINMAX', '0'))}"))
    smem = (RPC * ks + MAXR * ks) * 2
    return jit.load(cubin, "draft_hop", (NT, 1, 1), smem)


class PushPlane:
    """Raw view of a CA-v2 push plane: every rank's slot base, the local epoch word, the slot stride."""

    def __init__(self, ptrs, epoch: torch.Tensor, slot_bytes: int, rank: int, world: int):
        self.ptrs, self.epoch, self.slot_bytes, self.rank, self.world = list(ptrs), epoch, int(slot_bytes), rank, world


class HopState:
    """Per draft model: this rank's eh_proj K slice, the counter word, the plane."""

    def __init__(self, eh_weight: torch.Tensor, plane, rank: int, world: int):
        assert eh_weight.dtype == torch.bfloat16 and eh_weight.shape == (HID, 2 * HID)
        assert world in (2, 4, 8) and plane.world == world and plane.rank == rank
        ks = 2 * HID // world
        self.world, self.rank, self.ks = world, rank, ks
        self.wslice = eh_weight[:, rank * ks:(rank + 1) * ks].contiguous()
        self.plane = plane
        self.ctl = torch.zeros(64, dtype=torch.int32, device=eh_weight.device)
        assert AR_OFF + MAXR * HID * 4 <= plane.slot_bytes, plane.slot_bytes
        _kernel(world)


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
    jit.launch(_kernel(state.world), (GRID + 1, 1, 1), [P], torch.cuda.current_stream().cuda_stream)
    return out
