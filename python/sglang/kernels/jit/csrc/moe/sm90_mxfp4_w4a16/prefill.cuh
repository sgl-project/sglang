/*
 * Copyright 2026 SGLang Team.
 *
 * Adapted from https://github.com/gauravjain14/muse-okc-submissions
 * (muse_moe_w4a16, commit 30a2bcfcee0f0f4b1a10043191a359c725c2f5e1, Apache-2.0)
 * and modified in SGLang; its upstream NOTICE and the changes made here are in
 * THIRD_PARTY_NOTICES in this directory.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SM90 MXFP4 (E2M1 + UE8M0 per-32) W4A16 fused MoE 2-CTA cluster prefill
 * kernel for non-gated unary clamped-ReLU^2 (limit=16.0) routed experts.
 *
 * Shares the exact [E, kc, r_blk, 36864] packed weight layout with decode.cuh
 * (zero dual weight storage). Supports arbitrary E_local <= 512 (Plan in SMEM
 * for E_local <= 128, L2-cached global workspace for E_local > 128), top_k <= 16,
 * and H % 256 == 0, I % 256 == 0.
 */
#ifndef SGLANG_SM90_MXFP4_W4A16_PREFILL_CUH_
#define SGLANG_SM90_MXFP4_W4A16_PREFILL_CUH_

#include "common.cuh"

namespace sglang {
namespace sm90_mxfp4_w4a16_moe {
namespace pf {

#define DEVI SGLANG_SM90_MXFP4_DEVI
#define AS SGLANG_SM90_MXFP4_AS

constexpr int NL = kMaxLocalExperts, NE = NL, TOPK = kTopKSlots, WBLK = kWeightBlockBytes;
constexpr int kUcntStride = NE + 32;  // last word: total routes of the 128-token unit
constexpr int NSLOT = 4, WOFF = 32768, SOFF = 36864, SLOTB = 37888;
constexpr int R2MAX = 128, WOFF_R = 16384, SOFF_R1 = 24576, SOFF_R2 = 32768;
constexpr bool kPlanInGlobal = (NE > 128);
constexpr int MAXLAG = (NE <= 128) ? 32 : 64;
constexpr int MAXSEG = 2 * (NE + 1 + MAXLAG);

// Counter words (all < C_WORDS are zeroed by the last CTA on exit).
constexpr int C_QUEUE = 96, C_CDONE = 97, C_LDONE = 98, C_EXIT = 99, C_PLANDONE = 100;
constexpr int C_DONE = 128;
constexpr int C_READY = 2176;  // 2048 tile counter slots each
constexpr int C_TOT = 4224;
constexpr int C_LB = C_TOT + NE + 32;
constexpr int C_GQUEUE = C_LB + NE + 32;
constexpr int C_WORDS = C_GQUEUE + 64;
constexpr int kCounterWords = C_WORDS + 32;

constexpr int K_G1 = 0, K_G2 = 1, K_CNT = 2, K_CMB = 4, K_PLAN = 5, K_LIST = 7, K_NOP = 8;

constexpr int kSlotSlack = 32 * NE + 64;
constexpr int kSlotPad = kSlotSlack + 64;
// At most TOPK * chunk_tokens + 64 routes -> at most TOPK*chunk_tokens/256 + NE tiles.
constexpr int kMaxChunkTokens = (256 / TOPK) * (C_READY - C_DONE - NE);
static_assert(
    (TOPK * kMaxChunkTokens + kSlotPad - kSlotSlack + 255 * NE) / 256 <= C_READY - C_DONE &&
        C_READY + (C_READY - C_DONE) <= C_TOT,
    "tile counters of the largest chunk overlap");

// item widths: 32 .. 256 step 32; 240 = an expert's last 256-wide tile with >= 16 padding rows
constexpr int NW = 9;
DEVI int widx(int n) {
  return n & 31 ? 8 : (n >> 5) - 1;
}

// Non-gated unary clamped-ReLU^2 problem shape:
// GEMM1: N = kInter, K = kHidden; GEMM2: N = kHidden, K = kInter.
template <int kHidden_, int kInter_>
struct Shape {
  static constexpr int kHidden = kHidden_, kInter = kInter_;
  static_assert(kHidden % 256 == 0 && kInter % 256 == 0, "prefill: hidden % 256, inter % 256");
  static constexpr int kItems1 = kInter / 128, kItems2 = kHidden / 128;  // 128-row blocks (even)
  static constexpr int kNrb1 = kInter / 256, kNrb2 = kHidden / 256;      // 256-row blocks
  static constexpr int kNkc1 = kHidden / 256, kNkc2 = kInter / 256;      // 256-wide K chunks
  // 2-CTA cluster requires an even number of items per tile. When kNrb is odd
  // and >= 3 (e.g. Nano H=768 -> 3, Flash TP4-EP1 I=1792 -> 7), emit
  // (kNrb - 1) RG2 items paired as 2-CTA clusters plus 2 RG1 items for the final
  // 256-col block (total = kNrb + 1, even) so every cluster stays homogeneous.
  static constexpr bool kAllowRG2_1 = (kNrb1 % 2 == 0);
  static constexpr bool kAllowRG2_2 = (kNrb2 % 2 == 0);
  static constexpr int kMixRG2_1 = (kNrb1 % 2 == 1 && kNrb1 >= 3) ? (kNrb1 - 1) : 0;
  static constexpr int kMixRG2_2 = (kNrb2 % 2 == 1 && kNrb2 >= 3) ? (kNrb2 - 1) : 0;
  static constexpr bool kHasRG2_1 = kAllowRG2_1 || (kMixRG2_1 > 0);
  static constexpr bool kHasRG2_2 = kAllowRG2_2 || (kMixRG2_2 > 0);
  static constexpr int kRG2Items1 = kAllowRG2_1 ? kNrb1 : (kMixRG2_1 > 0 ? kMixRG2_1 + 2 : kItems1);
  static constexpr int kRG2Items2 = kAllowRG2_2 ? kNrb2 : (kMixRG2_2 > 0 ? kMixRG2_2 + 2 : kItems2);
  static constexpr bool kAllowDP1 = kHasRG2_1 && (kHidden % 512 == 0);
  static constexpr bool kAllowDP2 = kHasRG2_2 && (kInter % 512 == 0);
  static constexpr bool kPow2 = (kItems1 & (kItems1 - 1)) == 0 && (kItems2 & (kItems2 - 1)) == 0 &&
                                (kRG2Items1 & (kRG2Items1 - 1)) == 0 && (kRG2Items2 & (kRG2Items2 - 1)) == 0;
};

struct alignas(64) Tmap {
  u64 v[16];
};

struct Plan {
  int nwork, nlu, u0, u1;
  int seg0[MAXSEG + 1];
  int cnt[NE], off[NE], cut[NE];
  u16 sege[MAXSEG];
  u16 nt[NE], r[NE], tb[NE];
  u16 ord[NE], rk[NE];
  u8 q[NE], sh[NE];
};

struct Params {
  Tmap wm[6];                         // weight maps: (k blocks, row groups) in {(1, 8), (1, 16), (2, 16)} x {w13, w2}
  const Tmap *tx2, *th2, *txh, *thh;  // activation / intermediate maps (device memory)
  const int* ids;                     // [M, topk] local expert ids
  const u8 *w13, *w2;
  const float *gs13, *gs2;
  u16* xt;  // [cap, kHidden] expert-grouped activation rows
  u16* h;   // [cap, kInter] expert-grouped intermediate activations
  int* ctr;
  int *rev, *ucnt;
  Plan* plan;  // global Plan buffer used when kPlanInGlobal is true
  int lag, M, cap, first, ne, topk;
  const u16* x;  // [M, kHidden]
  u16* recv;     // [topk, M, kHidden] down rows per (slot, token)
  int cl;        // count and list routes in one pass (one launch covers all tokens)
};

template <int V>
struct IntC {
  static constexpr int value = V;
};

constexpr int PSTG = 34816;  // 2 x 34,816 B = 69,632 B (ping-pong publish slots)
constexpr int EW_STRIDE = 32;
constexpr int PLAN_OFF = 288;
constexpr int PLAN_SMEM_BYTES = kPlanInGlobal ? 0 : ((static_cast<int>(sizeof(Plan)) + 15) / 16) * 16;
constexpr int EWS = PLAN_OFF + PLAN_SMEM_BYTES;
constexpr int STG = NSLOT * SLOTB, BAR = STG + 69632;
constexpr int kSmemBytes = BAR + EWS + 8 * EW_STRIDE;
static_assert(kSmemBytes <= 232448, "prefill shared memory exceeds SM90 limit");

constexpr int B_F = 0, B_E = 8 * NSLOT, B_IF = 16 * NSLOT, B_IE = B_IF + 16, B_PF = B_IE + 16, B_PE = B_PF + 16,
              B_PL = B_PE + 16;
constexpr int B_MF = 136, B_ME = 144, B_MBOX = 152;

DEVI void tma_load3(u32 dst, const Tmap* m, int c1, int c2, u32 bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, "
      "{%2, %3, %4}], [%5];" ::"r"(dst),
      "l"(m),
      "r"(0),
      "r"(c1),
      "r"(c2),
      "r"(bar)
      : "memory");
}
DEVI void tma_load4(u32 dst, const Tmap* m, int c1, int c2, int c3, u32 bar) {
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, "
      "{%2, %3, %4, %5}], [%6];" ::"r"(dst),
      "l"(m),
      "r"(0),
      "r"(c1),
      "r"(c2),
      "r"(c3),
      "r"(bar)
      : "memory");
}
DEVI void tmap_acquire(const Tmap* m) {
  asm volatile("fence.proxy.tensormap::generic.acquire.sys [%0], 128;" ::"l"(m) : "memory");
}
DEVI void wait_geq(const int* p, int v) {
  while (ld_acquire(p) < v)
    __nanosleep(128);
  fence_async_global();
}
DEVI uint4 ld_na(const uint4* a) {
  uint4 v;
  asm volatile("ld.global.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(a));
  return v;
}
DEVI float clamped_relu2_scalar(float x) {
  if (x <= 0.f) return 0.f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * 0.0625f));
  float c = 16.f * t;
#else
  float c = 16.f * tanhf(x * 0.0625f);
#endif
  u16 c_bf = f2bf(c);
  float cf = bf_lo((u32)c_bf);
  return cf * cf;
}
DEVI u32 ue8m0_pair_to_bf2(u32 p16) {
  return ((p16 & 0x00FFu) << 7) | ((p16 & 0xFF00u) << 15);
}
DEVI size_t rev_at(const Params& p, int e, int i) {
  return (size_t)e * TOPK * p.M + i;
}
static_assert(TOPK * kMaxChunkTokens + kSlotPad - kSlotSlack <= (1 << 20), "route rank field");

DEVI int tile_of_row(const Plan& pl, int e, int row) {
  const int q = pl.q[e], r = pl.r[e], v = (row + (row >= pl.cut[e] ? pl.sh[e] : 0)) >> 5;
  return pl.tb[e] + (v < r * (q + 1) ? v / (q + 1) : r + (v - r * (q + 1)) / q);
}

DEVI void count_unit(const Params& p, int u, int q, int lane, int ctid, int* hist) {
  for (int e = ctid; e < NE; e += 256)
    hist[e] = 0;
  bar_sync(1, 256);
  const int t = u * 128 + q * 16 + (lane >> 1);
  if (t < p.M) {
    const int j0 = (lane & 1) * 8;
    for (int k = 0; k < 8; ++k) {
      const int j = j0 + k;
      if (j < p.topk) {
        const int e = p.ids[(size_t)t * p.topk + j];
        if (e >= 0 && e < p.ne) atomicAdd(hist + e, 1);
      }
    }
  }
  bar_sync(1, 256);
  int sum_t = 0;
  for (int e = ctid; e < NE; e += 256) {
    const int c = hist[e];
    sum_t += c;
    p.ucnt[u * kUcntStride + e] = c;
    if (c) atomicAdd(p.ctr + C_TOT + e, c);
  }
  for (int o = 16; o; o >>= 1)
    sum_t += shfl_xor(sum_t, o);
  if (lane == 0) hist[NE + q] = sum_t;
  bar_sync(1, 256);
  if (ctid == 0) {
    int tot = 0;
    for (int w = 0; w < 8; ++w)
      tot += hist[NE + w];
    p.ucnt[u * kUcntStride + kUcntStride - 1] = tot;
    if (tot) atomicAdd(p.ctr + C_TOT + NE, tot);
    __threadfence();
    red_release(p.ctr + C_CDONE, 1);
  }
}

DEVI void cp_async4(u32 dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src) : "memory");
}
DEVI u32 tid_x() {
  u32 r;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(r));
  return r;
}
DEVI u32 lds32(u32 a) {
  u32 v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
DEVI void arrive_peer(u32 bar, u32 cta) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(mapa(bar, cta)) : "memory");
}
DEVI void st_peer(u32 addr, u32 cta, int v) {
  asm volatile("st.shared::cluster.u32 [%0], %1;" ::"r"(mapa(addr, cta)), "r"(v) : "memory");
}
DEVI bool mbar_test_cl(u32 b, u32 ph) {
  u32 ok;
  asm volatile(
      "{ .reg .pred p; mbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2; "
      "selp.u32 %0, 1, 0, p; }"
      : "=r"(ok)
      : "r"(b), "r"(ph)
      : "memory");
  return ok != 0;
}
DEVI void mbar_wait_cl(u32 b, u32 ph) {
  asm volatile(
      "{\n.reg .pred P;\nW_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], "
      "%1;\n@!P bra W_%=;\n}\n" ::"r"(b),
      "r"(ph)
      : "memory");
}
DEVI void tma_load_mc(u32 dst, const Tmap* m, int c0, int c1, u32 bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::"
      "cluster [%0], [%1, {%2, %3}], [%4], %5;" ::"r"(dst),
      "l"(m),
      "r"(c0),
      "r"(c1),
      "r"(bar),
      "h"((u16)3)
      : "memory");
}
DEVI void release_slot(u32 bar, u32 crank) {
  mbar_arrive(bar);
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" ::"r"(mapa(bar, crank ^ 1)) : "memory");
}
DEVI u32 word4(const uint4& w, int j) {
  return j == 0 ? w.x : j == 1 ? w.y : j == 2 ? w.z : w.w;
}

DEVI void decode(const uint4& w, int j, u32 R, u32 (&a)[4]) {
  constexpr u32 M = 0x81C081C0u;
  const u32 q = word4(w, j), qp = word4(w, j ^ 1);
  const u32 F = j & 1 ? __byte_perm(qp, q, 0x6341) : __byte_perm(q, qp, 0x6341);
  u32 o1, o2, o3;
  if (!(j & 1)) {
    o1 = ((q << 2) ^ F) & M;
    o2 = (q << 6) & M;
    o3 = rotl(q, 12) & M;
  } else {
    o1 = (q << 4) & M;
    o2 = rotl(q, 10) & M;
    o3 = (rotl(q, 14) ^ F) & M;
  }
  a[0] = bmul2s<0>(q & M, R);
  a[1] = bmul2s<1>(o1, R);
  a[2] = bmul2s<0>(o2, R);
  a[3] = bmul2s<1>(o3, R);
}

template <bool kHasRG2, int kRG2Items, int kFullItems>
DEVI int tile_items(const Plan& pl, int e) {
  const int q = pl.q[e], r = pl.r[e];
  const int p1 = (kHasRG2 && 32 * (q + 1) <= R2MAX) ? kRG2Items : kFullItems;
  const int p0 = (kHasRG2 && 32 * q <= R2MAX) ? kRG2Items : kFullItems;
  return r * p1 + (pl.nt[e] - r) * p0;
}

template <class S>
DEVI void make_plan(const Params& p, Plan& pl, int lane, int u0_in, const int* pre_pos = nullptr) {
  const int npos = NE + 1 + p.lag;
  const int u0 = u0_in, nu = (p.M + 127) >> 7, budget = p.cap - kSlotSlack;
  int u1 = nu;
  int c_arr[kExpGroups];
#pragma unroll
  for (int g = 0; g < kExpGroups; ++g)
    c_arr[g] = 0;
  const int* src = p.ctr + (p.cl ? C_LB : C_TOT);
  if (p.cl || __ldcg(src + NE) <= budget) {
#pragma unroll
    for (int g = 0; g < kExpGroups; ++g)
      c_arr[g] = __ldcg(src + g * 32 + lane);
  } else {
    int run = 0;
    for (int b = u0; b < nu; b += 32) {
      const int inc = wscan(b + lane < nu ? __ldcg(p.ucnt + (b + lane) * kUcntStride + kUcntStride - 1) : 0, lane);
      const u32 over = ballot(b + lane < nu && run + inc > budget);
      if (over) {
        u1 = b + __ffs(over) - 1;
        break;
      }
      run += shfl(inc, 31);
    }
#pragma unroll
    for (int g = 0; g < kExpGroups; ++g) {
      const int e = g * 32 + lane;
      int c = 0;
      for (int u = u0; u < u1; u += 16) {
        int v[16];
        for (int k = 0; k < 16; ++k)
          v[k] = u + k < u1 ? __ldcg(p.ucnt + (u + k) * kUcntStride + e) : 0;
        for (int k = 0; k < 16; ++k)
          if (u + k < u1) c += v[k];
      }
      c_arr[g] = c;
    }
  }
#pragma unroll
  for (int g = 0; g < kExpGroups; ++g)
    pl.cnt[g * 32 + lane] = c_arr[g];
  __syncwarp();
  auto qdiv = [](int u, int nt) {
    int q = 0;
    for (int k = 1; k <= 8; ++k)
      q += u >= k * nt;
    return nt ? q : 0;
  };
  auto shr = [&](int c, int nt, int u) {
    const int q = qdiv(u, nt), r = u - q * nt;
    return (r ? q == 7 : q == 8) ? (32 * u - c) & 16 : 0;
  };
  auto put = [&](int e, int c, int nt, int u, int off, int tb, int pos, int sh) {
    const int q = qdiv(u, nt), r = u - q * nt, s = r ? r - 1 : nt - 1;
    pl.nt[e] = (u16)nt;
    pl.q[e] = (u8)q;
    pl.r[e] = (u16)r;
    pl.off[e] = off - (32 * u - sh);
    pl.tb[e] = (u16)(tb - nt);
    pl.ord[pos] = (u16)e;
    pl.rk[e] = (u16)pos;
    pl.sh[e] = (u8)sh;
    pl.cut[e] = 32 * (s * q + min(s, r)) + 256 - sh;
  };
  int base_off = 0, base_tb = 0;
#pragma unroll
  for (int g = 0; g < kExpGroups; ++g) {
    const int e = g * 32 + lane;
    const int c = c_arr[g];
    const int nt = (c + 255) >> 8, u = (c + 31) >> 5;
    const int sh = shr(c, nt, u);
    const int off_w = wscan(32 * u - sh, lane), tb_w = wscan(nt, lane);
    int pos = 0;
    if (pre_pos != nullptr) {
      pos = pre_pos[e];
    } else {
      for (int k = 0; k < NE; ++k) {
        const int ck = pl.cnt[k];
        pos += ck > c || (ck == c && k < e);
      }
    }
    put(e, c, nt, u, base_off + off_w, base_tb + tb_w, pos, sh);
    base_off += shfl(off_w, 31);
    base_tb += shfl(tb_w, 31);
  }
  if (lane == 0) {
    pl.u0 = u0;
    pl.u1 = u1;
    pl.nlu = p.cl ? 0 : u1 - u0;
  }
  __syncwarp();
  int base = 0;
  for (int i0 = 0; i0 < npos; i0 += 32) {
    const int i = i0 + lane;
    int sz[2] = {0, 0}, ek[2] = {0, 0};
    if (i >= 1 && i - 1 < NE) {
      ek[0] = pl.ord[i - 1];
      sz[0] = tile_items<S::kHasRG2_1, S::kRG2Items1, S::kItems1>(pl, ek[0]);
    }
    if (i >= 1 + p.lag && i - 1 - p.lag < NE) {
      ek[1] = pl.ord[i - 1 - p.lag];
      sz[1] = tile_items<S::kHasRG2_2, S::kRG2Items2, S::kItems2>(pl, ek[1]);
    }
    const int own = sz[0] + sz[1];
    const int tot = wscan(own, lane);
    if (i < npos) {
      int st = base + tot - own;
      for (int k = 0; k < 2; ++k) {
        pl.seg0[2 * i + k] = st;
        pl.sege[2 * i + k] = (u16)(ek[k] | (k << 12));
        st += sz[k];
      }
    }
    base += shfl(tot, 31);
  }
  if (lane == 0) {
    pl.seg0[2 * npos] = base;
    pl.nwork = base;
  }
  __syncwarp();
}

DEVI void prefetch_chunk(const u8* b, int hf) {
  if (hf == 1)
    prefetch_l2(b + 16384, 16384 + 2048);
  else
    prefetch_l2(b, WBLK);
}

template <int KPS, bool RG2>
DEVI void load_item(
    u32 ring,
    u32 bars,
    const Tmap* tx,
    const Tmap* tw,
    const u8* wb,
    int n,
    int row0,
    int blk0,
    int nrb,
    int hf,
    int nkb,
    int& slot,
    u32& ph,
    u32 crank,
    int* queue,
    u32 mph,
    int& nxt) {
  constexpr int WB = RG2 ? 8192 : 4096, SB = RG2 ? 2048 : 1024;
  constexpr int WO = RG2 ? WOFF_R : WOFF, SO = RG2 ? (KPS == 2 ? SOFF_R2 : SOFF_R1) : SOFF;
#pragma unroll 4
  for (int kb = 0; kb < nkb; kb += KPS) {
    const int kk = kb & 3, blk = blk0 + (kb >> 2) * nrb;
    if (kk == 0 && kb < nkb - 4) prefetch_chunk(wb + (size_t)(blk + nrb) * WBLK, hf);
    if (kb == 0 && crank == 0) {
      nxt = atomicAdd(queue, 2);
      mbar_wait_cl(bars + B_ME, mph ^ 1);
      st_peer(bars + B_MBOX, 1, nxt);
      arrive_peer(bars + B_MF, 1);
    }
    if (kb == nkb - 2 && crank == 1 && mbar_test_cl(bars + B_MF, mph)) {
      nxt = lds32(bars + B_MBOX) + 1;
      arrive_peer(bars + B_ME, 0);
    }
    mbar_wait(bars + B_E + 8 * slot, ph ^ 1);
    const u32 fb = bars + B_F + 8 * slot, st = ring + slot * SLOTB;
    mbar_expect(fb, KPS * (n * 128 + WB) + (kk ? 0 : SB));
    if (KPS == 2)
      tma_load3(st, tx, row0, kb, fb);
    else
      tma_load_mc(st + crank * n * 64, tx, kb * 64, row0 + crank * (n >> 1), fb);
    tma_load4(st + WO, tw, kk, RG2 ? 0 : hf * 8, blk, fb);
    if (!kk) bulk_g2s(st + SO, wb + (size_t)blk * WBLK + 32768 + (RG2 ? 0 : hf * 1024), SB, fb);
    advance<NSLOT>(slot, ph);
  }
}

template <class S>
DEVI void producer(const Params& p, u8* sm, const Plan& pl, u32 bars, int* iq, int u0) {
  int slot = 0, seg = 0, stage = 0, nxt = -1;
  u32 ph = 0, qs = 0, qph = 0, mph = 0;
  const u32 crank = cl_rank();
  const int ncu = ((p.M + 127) >> 7) - u0;
  const u32 ring = smem_u32(sm);
  auto qget = [&] {
    mbar_wait(bars + B_IE + 8 * qs, qph ^ 1);
    return iq + 8 * qs;
  };
  auto qput = [&] {
    mbar_arrive(bars + B_IF + 8 * qs);
    advance<2>(qs, qph);
  };
  auto plan = [&] {
    wait_geq(p.ctr + C_CDONE, ncu);
    *qget() = K_PLAN;
    qput();
    mbar_wait(bars + B_PL, 0);
    stage = 1;
  };
  for (;;) {
    int it;
    if (crank == 0) {
      if (nxt >= 0) {
        it = nxt;
        nxt = -1;
      } else {
        it = atomicAdd(p.ctr + C_QUEUE, 2);
        mbar_wait_cl(bars + B_ME, mph ^ 1);
        st_peer(bars + B_MBOX, 1, it);
        arrive_peer(bars + B_MF, 1);
      }
    } else {
      if (nxt >= 0) {
        it = nxt;
        nxt = -1;
      } else {
        mbar_wait_cl(bars + B_MF, mph);
        it = *AS(volatile int, sm + BAR + B_MBOX) + 1;
        arrive_peer(bars + B_ME, 0);
      }
    }
    mph ^= 1;
    int kind = -1, a = 0, b = 0, row0 = 0, n = 0, tile = 0;
    if (it < ncu) {
      kind = K_CNT;
      a = u0 + it;
    } else {
      if (stage < 1) plan();
      int w = it - ncu;
      if (w < pl.nlu) {
        kind = K_LIST;
        a = u0 + w;
      } else {
        if (stage < 2) {
          wait_geq(p.ctr + C_LDONE, pl.nlu);
          stage = 2;
        }
        w -= pl.nlu + ((ncu + pl.nlu) & 1);
        if (w < 0) {
          kind = K_NOP;
        } else if (w < pl.nwork) {
          while (pl.seg0[seg + 1] <= w)
            ++seg;
          const int e = pl.sege[seg] & 0x0FFF, li = w - pl.seg0[seg];
          kind = pl.sege[seg] >> 12;
          a = e;
          const bool has_r2 = (kind == K_G1) ? S::kHasRG2_1 : S::kHasRG2_2;
          const int q = pl.q[e], r = pl.r[e], s1 = kind == K_G1 ? S::kItems1 : S::kItems2;
          const int r2s = kind == K_G1 ? S::kRG2Items1 : S::kRG2Items2;
          const int p1 = (has_r2 && 32 * (q + 1) <= R2MAX) ? r2s : s1;
          const int p0 = (has_r2 && 32 * q <= R2MAX) ? r2s : s1;
          const int r1 = r * p1;
          int tl;
          if constexpr (S::kPow2) {
            const int l1 = __ffs(p1) - 1, l0 = __ffs(p0) - 1;
            tl = li < r1 ? li >> l1 : r + ((li - r1) >> l0);
            b = li < r1 ? li & (p1 - 1) : (li - r1) & (p0 - 1);
          } else {
            tl = li < r1 ? li / p1 : r + (li - r1) / p0;
            b = li < r1 ? li - (li / p1) * p1 : (li - r1) - ((li - r1) / p0) * p0;
          }
          const int sv = r ? r - 1 : pl.nt[e] - 1, shv = pl.sh[e];
          n = 32 * (q + (tl < r)) - (tl == sv ? shv : 0);
          row0 = pl.off[e] + 32 * (tl * q + min(tl, r)) - (tl > sv ? shv : 0);
          tile = pl.tb[e] + tl;
        }
      }
    }
    if (kind == K_NOP) continue;
    if (kind < 0 && stage < 3) {
      stage = 3;
      *qget() = K_CMB;
      qput();
    }
    bool rg2 = false;
    int col_off_256 = b;
    int blk0 = 0, hf = 0;
    if (kind >= 0 && kind <= K_G2) {
      const bool allow_r2 = (kind == K_G1) ? S::kAllowRG2_1 : S::kAllowRG2_2;
      const int mix_r2 = (kind == K_G1) ? S::kMixRG2_1 : S::kMixRG2_2;
      const int nrb = kind ? S::kNrb2 : S::kNrb1, nkc = kind ? S::kNkc2 : S::kNkc1;
      if (allow_r2 && n <= R2MAX) {
        rg2 = true;
        col_off_256 = b * 2;
        blk0 = a * nkc * nrb + b;
        hf = 2;
      } else if (mix_r2 > 0 && n <= R2MAX) {
        rg2 = (b < mix_r2);
        col_off_256 = rg2 ? (b * 2) : (mix_r2 * 2 + (b - mix_r2));
        blk0 = a * nkc * nrb + (rg2 ? b : (mix_r2 + ((b - mix_r2) >> 1)));
        hf = rg2 ? 2 : ((b - mix_r2) & 1);
      } else {
        rg2 = false;
        col_off_256 = b;
        blk0 = a * nkc * nrb + (b >> 1);
        hf = b & 1;
      }
    }
    int* d = qget();
    d[0] = kind;
    d[1] = a;
    d[2] = col_off_256;
    d[3] = row0;
    d[4] = n;
    d[5] = tile;
    d[6] = rg2 ? 1 : 0;
    qput();
    if (kind < 0) break;
    if (kind > K_G2) continue;
    const int e = a;
    const int nrb = kind ? S::kNrb2 : S::kNrb1;
    const int nkb = (kind ? S::kInter : S::kHidden) / 64;
    const u8* wb = kind ? p.w2 : p.w13;
    const Tmap* tw = p.wm + kind;
    prefetch_chunk(wb + (size_t)blk0 * WBLK, hf);
    if (kind == K_G1)
      wait_geq(p.ctr + C_READY + tile, min(n, pl.cnt[e] - (row0 - pl.off[e])));
    else
      wait_geq(p.ctr + C_DONE + tile, S::kItems1);
    const Tmap* txh = (kind ? p.thh : p.txh) + widx(n);
#define LOAD_ITEM(KPS, RG2, TX, TW) \
  load_item<KPS, RG2>(ring, bars, TX, TW, wb, n, row0, blk0, nrb, hf, nkb, slot, ph, crank, p.ctr + C_QUEUE, mph, nxt)
    if ((kind == K_G1 ? S::kAllowDP1 : S::kAllowDP2) && rg2 && n <= 64)
      LOAD_ITEM(2, true, (kind ? p.th2 : p.tx2) + widx(n), tw + 4);
    else if (rg2)
      LOAD_ITEM(1, true, txh, tw + 2);
    else
      LOAD_ITEM(1, false, txh, tw);
#undef LOAD_ITEM
  }
}

template <class S>
DEVI void publisher(const Params& p, u8* sm, u32 bars, const int* pq, const Plan& pl, int lane) {
  const u32 stg = smem_u32(sm + STG);
  int ps = 0;
  u32 ph = 0;
  for (;;) {
    mbar_wait(bars + B_PF + 8 * ps, ph);
    const int* cur = pq + 8 * ps;
    const int kind = cur[0], bi = cur[1], row0 = cur[2], n = cur[3], tile = cur[4], e = cur[5];
    const bool rg2 = cur[6] != 0;
    const bool is_last = cur[7] != 0;
    const u32 stg_cur = stg + ps * PSTG;
    __syncwarp();
    if (kind < 0) break;
    const int rs = rg2 ? 528 : 272;
    const int cb = rg2 ? 512 : 256;
    if (kind == K_G1) {
      const size_t row_bytes = (size_t)S::kInter * 2;
      const size_t col_off = (size_t)bi * 256;
      for (int k = 0; k < 4; ++k) {
        const int i = lane + k * 32;
        if (i < n) {
          bulk_s2g(AS(u8, p.h) + (size_t)(row0 + i) * row_bytes + col_off, stg_cur + i * rs, cb);
        }
      }
      bulk_commit_wait_read();
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(bars + B_PE + 8 * ps);
        if (is_last) {
          bulk_wait();
          fence_async_global();
          red_release(p.ctr + C_DONE + tile, rg2 ? 2 : 1);
        }
      }
      __syncwarp();
    } else {
      const int r0 = row0 - pl.off[e];
      const int rem = pl.cnt[e] - r0;
      const int nr = rem > 0 ? min(n, rem) : 0;
      if (nr > 0) {
        const size_t row_bytes = (size_t)S::kHidden * 2;
        const size_t col_off = (size_t)bi * 256;
        int tjs[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int i = lane + k * 32;
          if (i < nr) tjs[k] = __ldcg(p.rev + rev_at(p, e, r0 + i));
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int i = lane + k * 32;
          if (i < nr) {
            const int tj = tjs[k], t = tj >> 4, s = tj & 15;
            bulk_s2g(AS(u8, p.recv) + ((size_t)s * p.M + t) * row_bytes + col_off, stg_cur + i * rs, cb);
          }
        }
        bulk_commit_wait_read();
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(bars + B_PE + 8 * ps);
    }
    advance<2>(ps, ph);
  }
  bulk_wait();
  fence_async_global();
}

template <class S, int N, bool kAllowR2, bool kUseDP>
DEVI void
item(const Params& p, u8* sm, u32 bars, int* pq, const int* d, int q, int lane, int& slot, u32& ph, int& ps, u32& pph) {
  constexpr bool R2 = kAllowR2 && (N <= R2MAX);
  constexpr int KPS = (kUseDP && R2 && N <= 64) ? 2 : 1, NT = R2 ? 2 : 1;
  constexpr bool DP = KPS == 2;
  const u32 odd = (tid_x() >> 5) & 1, crank = cl_rank();
  float acc[128];
  for (int i = 0; i < N / 2; ++i) {
    acc[i] = 0.f;
    if (R2) acc[64 + i] = 0.f;
  }
  const u8* ew = sm + BAR + EWS + EW_STRIDE * q;
  const u32 ews = smem_u32(ew);
  const int nkb = (d[0] == K_G1 ? S::kHidden : S::kInter) / 64;
  if (lane == 0) {
    const int kind = d[0], e = d[1];
    cp_async4(ews, (kind == K_G1 ? p.gs13 : p.gs2) + e);
  }
  u32 R0 = 0, R1 = 0, R2s = 0, R3 = 0, Rb0 = 0, Rb1 = 0, Rb2 = 0, Rb3 = 0;
  u32 af[DP ? 4 : 2][4];
  int prev = -1;
  constexpr u32 RGS = DP ? 1024 : 512, SO = DP ? SOFF_R2 : R2 ? SOFF_R1 : SOFF;
  const u32 ring = smem_u32(sm), wo = (R2 ? WOFF_R : WOFF) + q * RGS + lane * 16,
            so = SO + (q >> 1) * 256 + (lane >> 1) * 16;
  constexpr int KU = 4 * KPS;
#pragma unroll 1
  for (int kc = 0; kc < nkb / KU; ++kc) {
#pragma unroll
    for (int ku = 0; ku < KU; ++ku) {
      const int kk = ku & 3, kq = KPS == 2 ? (ku & 1) : 0;
      if (kq == 0) mbar_wait(bars + B_F + 8 * slot, ph);
      const u32 st = ring + slot * SLOTB;
      const uint4 wq = lds128(st + wo + kq * 512);
      uint4 wq2 = wq;
      if (R2) wq2 = lds128(st + wo + 8 * RGS + kq * 512);
      if (kk == 0) {
        const uint4 sw = lds128(st + so);
        const u32 lo_w = odd ? sw.z : sw.x;
        const u32 hi_w = odd ? sw.w : sw.y;
        R0 = ue8m0_pair_to_bf2(lo_w);
        R1 = ue8m0_pair_to_bf2(lo_w >> 16);
        R2s = ue8m0_pair_to_bf2(hi_w);
        R3 = ue8m0_pair_to_bf2(hi_w >> 16);
        if (R2) {
          const uint4 sw2 = lds128(st + so + 1024);
          const u32 lo_w2 = odd ? sw2.z : sw2.x;
          const u32 hi_w2 = odd ? sw2.w : sw2.y;
          Rb0 = ue8m0_pair_to_bf2(lo_w2);
          Rb1 = ue8m0_pair_to_bf2(lo_w2 >> 16);
          Rb2 = ue8m0_pair_to_bf2(hi_w2);
          Rb3 = ue8m0_pair_to_bf2(hi_w2 >> 16);
        }
      }
      const u32 R = kk == 0 ? R0 : kk == 1 ? R1 : kk == 2 ? R2s : R3;
      const u32 Rb = !R2 ? 0 : (kk == 0 ? Rb0 : kk == 1 ? Rb1 : kk == 2 ? Rb2 : Rb3);
      const u64 desc = sw128_desc(st + kq * N * 128);
      for (int j = 0; j < 4; ++j) {
        const int b0 = DP ? 2 * (j & 1) : R2 ? 0 : j & 1;
        decode(wq, j, R, af[b0]);
        if constexpr (DP) decode(wq2, j, Rb, af[b0 + 1]);
        wg_fence();
        wgmma_rs<N>(acc, af[b0], desc + 2 * j);
        if constexpr (DP) wgmma_rs<N>(acc + 64, af[b0 + 1], desc + 2 * j);
        wg_commit();
        wg_wait<1>();
        if (j == 0 && kq == 0 && prev >= 0) {
          __syncwarp();
          if (lane == 0) release_slot(bars + B_E + 8 * prev, crank);
        }
        if constexpr (R2 && !DP) {
          decode(wq2, j, Rb, af[1]);
          wg_fence();
          wgmma_rs<N>(acc + 64, af[1], desc + 2 * j);
          wg_commit();
          wg_wait<1>();
        }
      }
      if (kq == KPS - 1) {
        prev = slot;
        advance<NSLOT>(slot, ph);
      }
    }
  }
  wg_wait<0>();
  __syncwarp();
  if (lane == 0) release_slot(bars + B_E + 8 * prev, crank);

  const int kind = d[0], bi = d[2], row0 = d[3], tile = d[5];
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncwarp();
  // MXFP4 exact shift already folded into gs13 / gs2 (matches decode.cuh).
  const float cs = AS(const float, ew)[0];
  const u32 tx = tid_x();
  const int q_ep = (tx >> 5) - 4, lane_ep = tx & 31;
  constexpr int RS = R2 ? 528 : 272;
  constexpr int kJTot = N / 16;
  const int m = lane_ep >> 3, rr = lane_ep & 7, c = 2 * (q_ep & 3) + (m & 1);
  const u32 sb_off = (8 * (m >> 1) + rr) * RS + (q_ep >> 2) * 128 + (c << 4);
  constexpr bool kSplit = R2 ? (N > 64) : (N > 128);
  constexpr int kJ0 = kSplit ? (R2 ? 4 : 8) : kJTot;

  auto emit_chunk = [&](auto jb_c, auto je_c, bool is_last) {
    constexpr int kJB = decltype(jb_c)::value;
    constexpr int kJE = decltype(je_c)::value;
    u8* stg_cur = sm + STG + ps * PSTG;
    const u32 stg_u = smem_u32(stg_cur);
    mbar_wait(bars + B_PE + 8 * ps, pph ^ 1);
#pragma unroll
    for (int T = 0; T < NT; ++T) {
      const int ao = 64 * T;
      const u32 sb = stg_u + sb_off + (R2 ? T * 256 : 0);
#pragma unroll
      for (int j2 = kJB; j2 < kJE; ++j2) {
        u32 r[4];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int ai = ao + 4 * (2 * j2 + u);
          if (kind == K_G1) {
            r[2 * u] = bf2(clamped_relu2_scalar(acc[ai] * cs), clamped_relu2_scalar(acc[ai + 1] * cs));
            r[2 * u + 1] = bf2(clamped_relu2_scalar(acc[ai + 2] * cs), clamped_relu2_scalar(acc[ai + 3] * cs));
          } else {
            r[2 * u] = bf2(acc[ai] * cs, acc[ai + 1] * cs);
            r[2 * u + 1] = bf2(acc[ai + 2] * cs, acc[ai + 3] * cs);
          }
        }
        stmatrix_t(sb + 16 * RS * (j2 - kJB), r);
      }
    }
    fence_async();
    bar_sync(1, 256);
    // W13 rows are pre-permuted at load time (permute_g1_slab=True) so G1's
    // stmatrix output already matches GEMM2's transpose4 layout with zero runtime permute.
    if (q_ep == 0 && lane_ep == 0) {
      int* cur = pq + 8 * ps;
      cur[0] = kind;
      cur[1] = bi;
      cur[2] = row0 + 16 * kJB;
      cur[3] = 16 * (kJE - kJB);
      cur[4] = tile;
      cur[5] = d[1];
      cur[6] = R2 ? 1 : 0;
      cur[7] = is_last ? 1 : 0;
      mbar_arrive(bars + B_PF + 8 * ps);
    }
    advance<2>(ps, pph);
  };
  emit_chunk(IntC<0>{}, IntC<kJ0>{}, !kSplit);
  if constexpr (kSplit) emit_chunk(IntC<kJ0>{}, IntC<kJTot>{}, true);
}

DEVI void transpose4(uint4& v, bool b0, bool b1) {
  u32 s0 = b1 ? v.x : v.z, s1 = b1 ? v.y : v.w;
  s0 = shfl_xor(s0, 2);
  s1 = shfl_xor(s1, 2);
  if (b1) {
    v.x = s0;
    v.y = s1;
  } else {
    v.z = s0;
    v.w = s1;
  }
  s0 = b0 ? v.x : v.y;
  s1 = b0 ? v.z : v.w;
  s0 = shfl_xor(s0, 1);
  s1 = shfl_xor(s1, 1);
  if (b0) {
    v.x = s0;
    v.z = s1;
  } else {
    v.y = s0;
    v.w = s1;
  }
}

DEVI void list_unit(const Params& p, int u, int ctid, int* hist) {
  for (int e = ctid; e < NE; e += 256)
    hist[e] = 0;
  bar_sync(1, 256);
  const int t = 128 * u + ctid;
  int e16[TOPK], lr[TOPK];
  if (ctid < 128 && t < p.M) {
    const int* row = p.ids + (size_t)t * p.topk;
#pragma unroll
    for (int j = 0; j < TOPK; ++j) {
      if (j < p.topk) {
        e16[j] = row[j];
        if (e16[j] >= 0 && e16[j] < p.ne) lr[j] = atomicAdd(hist + e16[j], 1);
      } else {
        e16[j] = -1;
      }
    }
  }
  bar_sync(1, 256);
  for (int e = ctid; e < NE; e += 256)
    hist[NE + e] = hist[e] ? atomicAdd(p.ctr + C_LB + e, hist[e]) : 0;
  bar_sync(1, 256);
  if (ctid < 128 && t < p.M) {
#pragma unroll
    for (int j = 0; j < TOPK; ++j) {
      if (j < p.topk && e16[j] >= 0 && e16[j] < p.ne) {
        const int r = hist[NE + e16[j]] + lr[j];
        p.rev[rev_at(p, e16[j], r)] = (t << 4) | j;
        p.rev[rev_at(p, NE, (t << 4) | j)] = r;
      }
    }
  }
  bar_sync(1, 256);
  if (ctid == 0) {
    __threadfence();
    red_release(p.ctr + (p.cl ? C_CDONE : C_LDONE), 1);
  }
}

template <class S>
DEVI void helper_gather(const Params& p, const Plan& pl, int lane) {
  if (lane == 0) wait_geq(p.ctr + (p.cl ? C_CDONE : C_LDONE), p.cl ? pl.u1 - pl.u0 : pl.nlu);
  __syncwarp();
  const int c = lane & 7, lo = 8 * (lane >> 3);
  int pos = 0, base = 0;
  constexpr int END = -(1 << 30);
  auto locate = [&](int k) {
    while (pos < NE && base + pl.cnt[pl.ord[pos]] <= k)
      base += pl.cnt[pl.ord[pos++]];
    return pos >= NE ? END : ((int)pl.ord[pos] << 20) | (k - base);
  };
  auto claim_k = [&] {
    int k = 0;
    if (lane == 0) k = atomicAdd(p.ctr + C_GQUEUE, 1);
    return shfl(k, 0);
  };
  auto route = [&](int x) {
    int r = 0;
    if (x >= 0) asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(r) : "l"(p.rev + rev_at(p, x >> 20, x & 0xFFFFF)));
    return r;
  };
  constexpr int kCh = S::kHidden / 256;
  int x = locate(claim_k()), tj = route(x);
  while (x != END) {
    const int e = x >> 20, t = tj >> 4;
    const int le = lane < p.topk ? __ldcg(p.ids + (size_t)t * p.topk + lane) : -1;
    int fr = lane < p.topk ? __ldcg(p.rev + rev_at(p, NE, (t << 4) + lane)) : 0;
    const int xn = locate(claim_k());
    const bool v = le >= 0 && le < p.ne;
    if (__reduce_min_sync(~0u, v ? (int)pl.rk[le] * TOPK + lane : NE * TOPK) != (int)pl.rk[e] * TOPK + (tj & 15)) {
      x = xn;
      tj = route(x);
      continue;
    }
    const u32 dm = ballot(v);
    if (!v) fr = 0;
    const int drow = v ? pl.off[le] + fr : 0;
    const uint4* src = AS(const uint4, p.x + (size_t)t * S::kHidden) + lo + 2 * (c & 3) + (c >> 2);
    const int tjn = route(xn);
#pragma unroll 1
    for (int h = 0; h < kCh; h += 4) {
      uint4 w[4];
#pragma unroll
      for (int k2 = 0; k2 < 4; ++k2)
        if (h + k2 < kCh) w[k2] = ld_na(src + 32 * (h + k2));
#pragma unroll
      for (int k2 = 0; k2 < 4; ++k2)
        if (h + k2 < kCh) transpose4(w[k2], lane & 1, lane & 2);
      for (u32 m = dm; m; m &= m - 1) {
        uint4* dst = AS(uint4, p.xt + (size_t)shfl(drow, __ffs(m) - 1) * S::kHidden) + lo + c;
#pragma unroll
        for (int k2 = 0; k2 < 4; ++k2)
          if (h + k2 < kCh) dst[32 * (h + k2)] = w[k2];
      }
    }
    __syncwarp();
    if (v) red_release(p.ctr + C_READY + tile_of_row(pl, le, fr), 1);
    x = xn;
    tj = tjn;
  }
}

template <class S>
DEVI void helper(const Params& p, const Plan& pl, u32 bars, int lane, bool first) {
  if (first) mbar_wait(bars + B_PL, 0);
  helper_gather<S>(p, pl, lane);
}

template <class S>
__global__ void __launch_bounds__(384, 1) moe_prefill_kernel(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  extern __shared__ __align__(1024) u8 sm[];
  const u32 bars = smem_u32(sm + BAR);
  int* iq = AS(int, sm + BAR + 160);
  int* pq = AS(int, sm + BAR + 224);
  Plan& pl = kPlanInGlobal ? *p.plan : *AS(Plan, sm + BAR + PLAN_OFF);
  if constexpr (!kPlanInGlobal) {
    static_assert(PLAN_OFF + sizeof(Plan) <= EWS, "plan overlaps the epilogue inputs");
  }
  const int tid = threadIdx.x;
  pdl_trigger();
  pdl_wait();
  const int u0 = p.first ? 0 : __ldcg(p.ctr + C_WORDS);
  if (u0 >= (p.M + 127) >> 7) return;
  if (tid == 0) {
    if (blockIdx.x == 0) atomicAdd(p.ctr + C_WORDS + 16, 1);
    if constexpr (!kPlanInGlobal) pl.u0 = u0;
    for (int i = 0; i < NSLOT; ++i) {
      mbar_init(bars + B_F + 8 * i, 1);
      mbar_init(bars + B_E + 8 * i, 16);
    }
    mbar_init(bars + B_MF, 1);
    mbar_init(bars + B_ME, 1);
    for (int i = 0; i < 2; ++i) {
      mbar_init(bars + B_IF + 8 * i, 1);
      mbar_init(bars + B_IE + 8 * i, 8);
    }
    for (int b = B_PF; b <= B_PL; b += 8)
      mbar_init(bars + b, 1);
    mbar_init_fence();
    for (int i = 0; i < NW; ++i) {
      tmap_acquire(p.txh + i);
      tmap_acquire(p.thh + i);
      if (i < 2) {
        tmap_acquire(p.tx2 + i);
        tmap_acquire(p.th2 + i);
      }
    }
  }
  cl_sync();
  if (tid < 128) {
    nreg_dec<56>();
    if (tid == 0)
      producer<S>(p, sm, pl, bars, iq, u0);
    else if ((tid >> 5) == 1)
      publisher<S>(p, sm, bars, pq, pl, tid & 31);
    else if (tid >= 64)
      helper<S>(p, pl, bars, tid & 31, true);
  } else {
    nreg_inc<224>();
    const int ctid = tid - 128, q = ctid >> 5, lane = ctid & 31;
    int* hist = AS(int, sm + STG);
    int slot = 0, ps = 0;
    u32 ph = 0, qn = 0, pph = 0;
    for (;;) {
      const u32 qs = qn & 1, qph = (qn >> 1) & 1;
      mbar_wait(bars + B_IF + 8 * qs, qph);
      const int* d = iq + 8 * qs;
      const int kind = d[0];
      if (kind == K_CNT) {
        if (p.cl)
          list_unit(p, d[1], ctid, hist);
        else
          count_unit(p, d[1], q, lane, ctid, hist);
      } else if (kind == K_PLAN) {
        if constexpr (kPlanInGlobal) {
          if (blockIdx.x == 0) {
            const int* src = p.ctr + (p.cl ? C_LB : C_TOT);
            const bool use_fast = (p.cl != 0) || (__ldcg(src + NE) <= p.cap - kSlotSlack);
            if (use_fast) {
              for (int e = ctid; e < NE; e += 256)
                hist[e] = __ldcg(src + e);
              bar_sync(1, 256);
              for (int e = ctid; e < NE; e += 256) {
                const int c = hist[e];
                int pos = 0;
                for (int k = 0; k < NE; ++k) {
                  const int ck = hist[k];
                  pos += ck > c || (ck == c && k < e);
                }
                hist[NE + e] = pos;
              }
              bar_sync(1, 256);
            }
            if (q == 0) {
              make_plan<S>(p, pl, lane, u0, use_fast ? (hist + NE) : nullptr);
              if (lane == 0) {
                __threadfence();
                red_release(p.ctr + C_PLANDONE, 1);
                mbar_arrive(bars + B_PL);
              }
            }
          } else if (q == 0) {
            if (lane == 0) wait_geq(p.ctr + C_PLANDONE, 1);
            __syncwarp();
            if (lane == 0) mbar_arrive(bars + B_PL);
          }
        } else if (q == 0) {
          make_plan<S>(p, pl, lane, u0);
          if (lane == 0) mbar_arrive(bars + B_PL);
        }
      } else if (kind == K_CMB)
        helper<S>(p, pl, bars, lane, false);
      else if (kind == K_LIST)
        list_unit(p, d[1], ctid, hist);
      else if (kind >= 0) {
#define ITEM_CASE(W)                                                                                     \
  case W:                                                                                                \
    if (kind == K_G1) {                                                                                  \
      if constexpr ((W) <= R2MAX && S::kAllowRG2_1) {                                                    \
        item<S, W, true, ((W) <= 64 && S::kAllowDP1)>(p, sm, bars, pq, d, q, lane, slot, ph, ps, pph);   \
      } else if constexpr ((W) <= R2MAX && S::kMixRG2_1 > 0) {                                           \
        if (d[6]) {                                                                                      \
          item<S, W, true, ((W) <= 64 && S::kAllowDP1)>(p, sm, bars, pq, d, q, lane, slot, ph, ps, pph); \
        } else {                                                                                         \
          item<S, W, false, false>(p, sm, bars, pq, d, q, lane, slot, ph, ps, pph);                      \
        }                                                                                                \
      } else {                                                                                           \
        item<S, W, false, false>(p, sm, bars, pq, d, q, lane, slot, ph, ps, pph);                        \
      }                                                                                                  \
    } else {                                                                                             \
      if constexpr ((W) <= R2MAX && S::kAllowRG2_2) {                                                    \
        item<S, W, true, ((W) <= 64 && S::kAllowDP2)>(p, sm, bars, pq, d, q, lane, slot, ph, ps, pph);   \
      } else if constexpr ((W) <= R2MAX && S::kMixRG2_2 > 0) {                                           \
        if (d[6]) {                                                                                      \
          item<S, W, true, ((W) <= 64 && S::kAllowDP2)>(p, sm, bars, pq, d, q, lane, slot, ph, ps, pph); \
        } else {                                                                                         \
          item<S, W, false, false>(p, sm, bars, pq, d, q, lane, slot, ph, ps, pph);                      \
        }                                                                                                \
      } else {                                                                                           \
        item<S, W, false, false>(p, sm, bars, pq, d, q, lane, slot, ph, ps, pph);                        \
      }                                                                                                  \
    }                                                                                                    \
    break;
        switch (d[4]) {
          ITEM_CASE(32)
          ITEM_CASE(64)
          ITEM_CASE(96)
          ITEM_CASE(128)
          ITEM_CASE(160)
          ITEM_CASE(192)
          ITEM_CASE(224)
          ITEM_CASE(256)
          ITEM_CASE(240)
        }
#undef ITEM_CASE
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(bars + B_IE + 8 * qs);
      ++qn;
      if (kind < 0) break;
    }
    if (ctid == 0) {
      mbar_wait(bars + B_PE + 8 * ps, pph ^ 1);
      pq[8 * ps] = -1;
      mbar_arrive(bars + B_PF + 8 * ps);
    }
  }
  asm volatile("barrier.sync 2, 384;" ::: "memory");
  if (tid < 32) {
    int last = 0;
    if (tid == 0) {
      __threadfence();
      last = atomicAdd(p.ctr + C_EXIT, 1) == (int)gridDim.x - 1;
    }
    if (shfl(last, 0)) {
      const int u1_save = pl.u1;
      __threadfence();
      for (int i = tid; i < C_WORDS; i += 32)
        p.ctr[i] = 0;
      if (tid == 0) p.ctr[C_WORDS] = u1_save;
    }
  }
  cl_sync();
#endif
}

// 0-smem register-only FP32-accumulated finalize for top_k weighted reduction.
template <int kHidden, int kFixedTopK>
__global__ void __launch_bounds__(256, 4) moe_finalize_fast_kernel(
    const u16* __restrict__ recv,
    const int* __restrict__ ids,
    const float* __restrict__ tw,
    u16* __restrict__ out,
    int rows,
    int num_experts,
    int topk) {
  static_assert(kHidden % 256 == 0);
  constexpr int kRowVecs = kHidden / 8;
  constexpr int kCtasPerRow = (kRowVecs + 255) / 256;
  const int bid = blockIdx.x;
  const int r = bid / kCtasPerRow;
  const int ch = (bid - r * kCtasPerRow) * 256 + threadIdx.x;
  if constexpr (kRowVecs % 256 != 0) {
    if (ch >= kRowVecs) return;
  }
  const int K = kFixedTopK > 0 ? kFixedTopK : topk;
  const size_t row_off = (size_t)r * kRowVecs + ch;
  const size_t slot_stride = (size_t)rows * kRowVecs;
  const uint4* __restrict__ rbase = AS(const uint4, recv) + row_off;
  const int* __restrict__ id_row = ids + (size_t)r * K;
  const float* __restrict__ tw_row = tw + (size_t)r * K;

  float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
  float o4 = 0.f, o5 = 0.f, o6 = 0.f, o7 = 0.f;

  if constexpr (kFixedTopK > 0) {
    constexpr int kArrN = kFixedTopK > 0 ? kFixedTopK : 1;
    float w[kArrN];
    uint4 v[kArrN];
#pragma unroll
    for (int s = 0; s < kFixedTopK; ++s) {
      const int e = __ldg(id_row + s);
      const bool live = (unsigned)e < (unsigned)num_experts;
      w[s] = live ? __ldg(tw_row + s) : 0.f;
      v[s] = live ? __ldcs(rbase + (size_t)s * slot_stride) : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int s = 0; s < kFixedTopK; ++s) {
      const float c = w[s];
      o0 = fmaf(c, bf_lo(v[s].x), o0);
      o1 = fmaf(c, bf_hi(v[s].x), o1);
      o2 = fmaf(c, bf_lo(v[s].y), o2);
      o3 = fmaf(c, bf_hi(v[s].y), o3);
      o4 = fmaf(c, bf_lo(v[s].z), o4);
      o5 = fmaf(c, bf_hi(v[s].z), o5);
      o6 = fmaf(c, bf_lo(v[s].w), o6);
      o7 = fmaf(c, bf_hi(v[s].w), o7);
    }
  } else {
    for (int s = 0; s < K; ++s) {
      const int e = __ldg(id_row + s);
      if ((unsigned)e < (unsigned)num_experts) {
        const float c = __ldg(tw_row + s);
        const uint4 v = __ldcs(rbase + (size_t)s * slot_stride);
        o0 = fmaf(c, bf_lo(v.x), o0);
        o1 = fmaf(c, bf_hi(v.x), o1);
        o2 = fmaf(c, bf_lo(v.y), o2);
        o3 = fmaf(c, bf_hi(v.y), o3);
        o4 = fmaf(c, bf_lo(v.z), o4);
        o5 = fmaf(c, bf_hi(v.z), o5);
        o6 = fmaf(c, bf_lo(v.w), o6);
        o7 = fmaf(c, bf_hi(v.w), o7);
      }
    }
  }
  AS(uint4, out)[row_off] = make_uint4(bf2(o0, o1), bf2(o2, o3), bf2(o4, o5), bf2(o6, o7));
}

#undef DEVI
#undef AS

}  // namespace pf
}  // namespace sm90_mxfp4_w4a16_moe
}  // namespace sglang

#endif  // SGLANG_SM90_MXFP4_W4A16_PREFILL_CUH_
