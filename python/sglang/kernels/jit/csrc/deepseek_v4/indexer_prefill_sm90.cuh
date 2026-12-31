/**
 * \file indexer_prefill_sm90.cuh
 * \brief Prefill index path of DeepSeek-V4.1 on SM90: FP4 side-attention scores, top-512 per row, two-level candidates.
 *
 * 12 consecutive rows of a request (a group) see the same keys and are scored together. No logits buffer, and no CTA
 * waits for another one: atomics count arrivals and the last one merges.
 * - prep_kernel: FP4 -> E4M3 key tiles (the consumers reuse the source's), query tiles, weights, the plan.
 * - scan_kernel: one persistent CTA per SM on equal parts of the (group, 8 tiles of 64 keys) units. A loader warp fills
 *   an 8-stage ring; three warpgroups score 4 rows each and keep each row's best positions in shared memory. A list
 *   that is nearly full is cut back to the best ~512, which raises the bound a score must beat to enter.
 * - publish_kernel (source): a row's 2047 best blocks of 8 positions and the newest one, merged per group into one
 * block list with a row mask, and the plan of the consumers, which score only listed blocks.
 *
 * FULL has fp16 accumulators: less register-file write-back, two scores per instruction. They are off by up to a few
 * tenths of the 2^-8 rounding step, so the scan keeps everything within `slack` = 2 m of the bound and settle() scores
 * the entries around the cut again in fp32. m = 1.3 * 2^-11 * |(w_h |q_h|)_h| * max |k|, about 11 standard deviations,
 * is a statistical bound, not a proof (the largest error seen near a cut was 0.62 m; one dominant head gives more). If
 * a re-scored entry was off by more than 0.8 m, or too many entries are near the cut, EXACT, the same scan in fp32,
 * does the group again. FULL widens FP4 with ex = 1, as fp16 must not overflow: in a block 10 or more binades below the
 * largest one of its vector, values lose bits and the smallest become 0, in EXACT too. The other modes use relu(x) =
 * (x + |x|) / 2: the linear part (sum_h w q_h) . k is 16 more columns, 4 E4M3 pieces per row (2 are too inaccurate).
 */

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace sglang::dsv41_indexer_prefill_sm90 {
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
#define DSV41_PIDX_INL __device__ __forceinline__
#define DSV41_PIDX_UNROLL _Pragma("unroll")

constexpr int HEADS = 32, DIM = 128, TOPK = 512, TOPB = 2048, BLOCK = 8, PS = 64;
constexpr int WGS = 3, WR = 4, GR = WGS * WR;  // scoring warpgroups, rows of a warpgroup / of a group
constexpr int NP = 4, NCOL = WR * (HEADS + NP),
              NACC = NCOL / 2;  // columns of a query tile: 4 x 32 heads, 4 x 4 pieces of the linear part
constexpr int QT_BYTES = NCOL * DIM,
              QS_BYTES = QT_BYTES + 1024;             // + weights [4, 32], piece scales [4, 4], visible lengths [4]
constexpr int NACCX = WR * HEADS / 2;                 // of the same columns with fp32 accumulators
constexpr int NACCH = WR * HEADS / 4;                 // registers of the 4 x 32 heads with fp16 accumulators
constexpr int WH_OFF = (WR * (HEADS + NP) + WR) * 4;  // then fp16 weights [4, 32]
constexpr int RF_OFF = WH_OFF + WR * HEADS * 2;  // then per row: fp16 weights / weights, size of the rounding errors
constexpr int KT_BYTES = PS * DIM;               // key tile
constexpr float MARGIN = 1.3f;                   // of the fp16 scan, see m above
constexpr int BAND = 192;                        // entries of a row that may be scored again
constexpr int UNIT = 8;                          // tiles of a work unit = ring stages
constexpr int HALF = UNIT / 2;                   // tiles between two checks of the lists
constexpr int CAP = 1088, LIMIT = CAP - HALF * PS, KEEP = 576,
              PART = LIMIT;  // entries of a row's list; cut back to <= KEEP when above LIMIT after half a unit
constexpr int MAXREQ = 16, MAXG = 4096 / GR + MAXREQ;
constexpr u32 BLK_BITS = 20,
              BLK_MASK = (1u << BLK_BITS) - 1;  // candidate list entry: block of the key buffer | row mask << 20
static_assert(QT_BYTES % 1024 == 0 && KT_BYTES % 1024 == 0 && CAP % 32 == 0, "layout");
static_assert(LIMIT >= KEEP && BLK_BITS + GR == 32, "layout");

struct Req {
  int row0, rows;    // rows of the request in the step
  int group0;        // first group
  int tile0, tiles;  // tiles in the widened key buffer
  int len;           // positions visible at the newest token
  int col0;          // first entry of the request in the slot list
  int bmax0;         // first block maximum, 8 * tiles per row
  int bits0;         // first tile word of the candidate bitmaps, tiles per group
  int list0, lcap;   // candidate block lists, lcap entries per group
};
struct Plan {
  int ctas, groups, nreq, rows, ratio, tiles;
  Req req[MAXREQ];
  int pre[MAXG + 1];  // units before each group
};

// ------------------------------------------------------------------------------------------------ ptx helpers
DSV41_PIDX_INL u32 saddr(const void* p) {
  return (u32)__cvta_generic_to_shared(p);
}
DSV41_PIDX_INL void mb_init(u32 b, u32 n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n) : "memory");
}
DSV41_PIDX_INL void mb_expect(u32 b, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(bytes) : "memory");
}
DSV41_PIDX_INL void mb_arrive(u32 b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory");
}
DSV41_PIDX_INL void mb_wait(u32 b, u32 parity) {
  asm volatile(
      "{\n .reg .pred p;\nW_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n" ::"r"(b),
      "r"(parity)
      : "memory");
}
DSV41_PIDX_INL void
mb_arrive_l0(u32 b, u32 lane) {  // lane 0 only; the predicate stays inside the asm so that the block is not split
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, %1, 0;\n @p mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" ::"r"(b),
               "r"(lane)
               : "memory");
}
DSV41_PIDX_INL void bulk_load(u32 dst, const void* src, u32 bytes, u32 bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"((u64)src),
               "r"(bytes),
               "r"(bar)
               : "memory");
}
DSV41_PIDX_INL void wg_sync(int wg) {
  asm volatile("bar.sync %0, 128;" ::"r"(1 + wg) : "memory");
}  // the threads of a warpgroup
DSV41_PIDX_INL u32 prmt(u32 a, u32 b, u32 c) {
  u32 r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}
DSV41_PIDX_INL u32 and_or(u32 a, u32 m, u32 o) {
  u32 r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(m), "r"(o));
  return r;
}
DSV41_PIDX_INL u32 f2e4m3x2(float lo, float hi) {
  u16 r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
DSV41_PIDX_INL float ldsf(u32 a) {
  float v;
  asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a));
  return v;
}
DSV41_PIDX_INL u32 ldsu(u32 a) {
  u32 v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
DSV41_PIDX_INL u32 relu2(u32 a) {
  u32 r;
  asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(0));
  return r;
}
DSV41_PIDX_INL u32 mul2(u32 a, u32 b) {
  u32 r;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
DSV41_PIDX_INL u32 fma2(u32 a, u32 b, u32 c) {
  u32 r;
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}
DSV41_PIDX_INL float sum2(u32 a) {
  float x, y;
  asm("{\n .reg .f16 l, h;\n mov.b32 {l, h}, %2;\n cvt.f32.f16 %0, l;\n cvt.f32.f16 %1, h;\n}\n"
      : "=f"(x), "=f"(y)
      : "r"(a));
  return x + y;
}
DSV41_PIDX_INL u32 half2(float lo, float hi) {
  u32 r;
  asm("{\n .reg .f16 l, h;\n cvt.rn.f16.f32 l, %1;\n cvt.rn.f16.f32 h, %2;\n mov.b32 %0, {l, h};\n}\n"
      : "=r"(r)
      : "f"(lo), "f"(hi));
  return r;
}
DSV41_PIDX_INL u32 desc(u32 a) {
  return ((a & 0x3FFFF) >> 4) | (1u << 16);
}  // K-major, 128 B swizzle: stride 1024 B and layout are in the constant high word

// 8 / 32 accumulators of an asm operand list
#define DSV41_PIDX_OP8(c, i) \
  c(d[i]), c(d[i + 1]), c(d[i + 2]), c(d[i + 3]), c(d[i + 4]), c(d[i + 5]), c(d[i + 6]), c(d[i + 7])
#define DSV41_PIDX_OP32(c, i) \
  DSV41_PIDX_OP8(c, i), DSV41_PIDX_OP8(c, i + 8), DSV41_PIDX_OP8(c, i + 16), DSV41_PIDX_OP8(c, i + 24)
DSV41_PIDX_INL void wgmma_k32(float (&d)[NACC], u32 a, u32 b, int accumulate) {
  asm volatile(
      "{\n .reg .pred p;\n .reg .b64 da, db;\n setp.ne.b32 p, %74, 0;\n mov.b64 da, {%72, %75};\n mov.b64 db, {%73, "
      "%75};\n"
      "wgmma.mma_async.sync.aligned.m64n144k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, "
      "%35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, "
      "%57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71}, da, db, p, 1, 1;\n}\n"
      : DSV41_PIDX_OP32("+f", 0), DSV41_PIDX_OP32("+f", 32), DSV41_PIDX_OP8("+f", 64)
      : "r"(a), "r"(b), "r"(accumulate), "n"((1u << 30) | 64u));
}
DSV41_PIDX_INL void wgmma_k32(float (&d)[NACCX], u32 a, u32 b, int accumulate) {
  asm volatile(
      "{\n .reg .pred p;\n .reg .b64 da, db;\n setp.ne.b32 p, %66, 0;\n mov.b64 da, {%64, %67};\n mov.b64 db, {%65, "
      "%67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, "
      "%35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, "
      "%57, %58, %59, %60, %61, %62, %63}, da, db, p, 1, 1;\n}\n"
      : DSV41_PIDX_OP32("+f", 0), DSV41_PIDX_OP32("+f", 32)
      : "r"(a), "r"(b), "r"(accumulate), "n"((1u << 30) | 64u));
}
DSV41_PIDX_INL void fence_acc(u32 (&d)[NACCH]) {
  DSV41_PIDX_UNROLL for (int i = 0; i < NACCH; ++i) asm volatile("" : "+r"(d[i])::"memory");
}
template <int N>
DSV41_PIDX_INL void fence_acc(float (&d)[N]) {
  DSV41_PIDX_UNROLL for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i])::"memory");
}
DSV41_PIDX_INL void
wgmma_k32(u32 (&d)[NACCH], u32 a, u32 b, int accumulate) {  // fp16 accumulators: columns 2 i, 2 i + 1 share a register
  asm volatile(
      "{\n .reg .pred p;\n .reg .b64 da, db;\n setp.ne.b32 p, %34, 0;\n mov.b64 da, {%32, %35};\n mov.b64 db, {%33, "
      "%35};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, da, db, p, 1, "
      "1;\n}\n"
      : DSV41_PIDX_OP32("+r", 0)
      : "r"(a), "r"(b), "r"(accumulate), "n"((1u << 30) | 64u));
}
template <class T, int N>
DSV41_PIDX_INL void issue(T (&acc)[N], u32 k, u32 q) {
  fence_acc(acc);
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
  DSV41_PIDX_UNROLL for (int i = 0; i < DIM / 32; ++i) wgmma_k32(acc, k + 2 * i, q + 2 * i, i);
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  fence_acc(acc);
}
template <int N>
DSV41_PIDX_INL void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}

DSV41_PIDX_INL u32 sum32(u32 s) {
  DSV41_PIDX_UNROLL for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  return s;
}
DSV41_PIDX_INL u32 key_of(float v) {
  const u32 u = __float_as_uint(v + 0.f);
  return u ^ ((u32)((int)u >> 31) | 0x80000000u);
}  // same order as the floats, never 0
DSV41_PIDX_INL float of_key(u32 k) {
  return __uint_as_float(k & 0x80000000u ? k ^ 0x80000000u : ~k);
}
DSV41_PIDX_INL int req_of_group(const Plan& p, int g) {
  int r = 0;
  for (int i = 1; i < p.nreq; ++i)
    r = g >= p.req[i].group0 ? i : r;
  return r;
}

// 8 FP4 codes (low nibble first) -> 8 E4M3 bytes; lo / hi: E4M3 magnitudes of the codes 0..3 / 4..7
DSV41_PIDX_INL void widen(u32 c, u32 lo, u32 hi, u32& x, u32& y) {
  const u32 t = c << 4, m = c & 0x77777777u;
  x = and_or(prmt(c, t, 0x1504), 0x80808080u, prmt(lo, hi, m));  // sign of nibble i to bit 7 of byte i
  y = and_or(prmt(c, t, 0x3726), 0x80808080u, prmt(lo, hi, m >> 16));
}
DSV41_PIDX_INL float sum_sq(const uint4 c) {  // of the codes of a block
  u32 s = 0;
  DSV41_PIDX_UNROLL for (int i = 0; i < 4; ++i) {
    const u32 x = (&c.x)[i];
    DSV41_PIDX_UNROLL for (int d = 0; d < 8; ++d) {
      const u32 m = (0xC8643210u >> (4 * (x >> (4 * d) & 7u))) & 0xfu;
      s += m * m;
    }
  }
  return 0.25f * (float)(int)s;
}
DSV41_PIDX_INL float block_scale(u32 exps, u32 top, int b, int ex) {
  return __uint_as_float((127u + ex - min(top - ((exps >> (8 * b)) & 0xffu), 19u)) << 23);
}
DSV41_PIDX_INL float quad_sum(float x) {
  x += __shfl_xor_sync(0xffffffffu, x, 1);
  return x + __shfl_xor_sync(0xffffffffu, x, 2);
}
DSV41_PIDX_INL u32 max_exp(u32 e) {
  return max(max(e & 0xffu, (e >> 8) & 0xffu), max((e >> 16) & 0xffu, e >> 24));
}
// Block b of vector n of a tile (vec: its 128 bytes): codes times 2^(ex - distance to the largest exponent)
DSV41_PIDX_INL void
widen_block(const uint4 c, const u32 exps, const u32 top, const int b, const int n, const int ex, u8* vec) {
  const u32 shift = min(top - ((exps >> (8 * b)) & 0xffu), 19u);
  const float s = __uint_as_float((127u + ex - shift) << 23);
  const u32 lo = f2e4m3x2(0.f, 0.5f * s) | (f2e4m3x2(s, 1.5f * s) << 16),
            hi = f2e4m3x2(2.f * s, 3.f * s) | (f2e4m3x2(4.f * s, 6.f * s) << 16);
  uint4 o0, o1;
  widen(c.x, lo, hi, o0.x, o0.y);
  widen(c.y, lo, hi, o0.z, o0.w);
  widen(c.z, lo, hi, o1.x, o1.y);
  widen(c.w, lo, hi, o1.z, o1.w);
  *(uint4*)(vec + (((2 * b) ^ (n & 7)) << 4)) = o0;
  *(uint4*)(vec + (((2 * b + 1) ^ (n & 7)) << 4)) = o1;
}

// ------------------------------------------------------------------------------------------------ 1. prep
struct PrepArgs {
  const u32* q;          // [rows, 32, 16]
  const u32* q_sf;       // [rows, 32]
  const float* w;        // [rows, 32]
  const long long* pos;  // [rows]
  const u8* table;
  const long long* slots;  // index-K slot of every visible position (from col0), a snapshot of the page table
  u8* qs;                  // [groups, 3, QS_BYTES]
  u8* keys;                // [tiles, KT_BYTES]
  float* kscale;           // [tiles, 64]
  Plan* plan_out;
  u32* done;       // zeroed: arrival counters
  int n_done, nk;  // key CTAs come first
  int ex;          // widened values are codes times 2^ex at most
  float* kmax;     // full: [nk] largest norm of a visible key of a key CTA
};
constexpr int NT_PREP = 256, KT = 4;  // key tiles of a CTA

__global__ __launch_bounds__(NT_PREP) void prep_kernel(const PrepArgs a, const Plan plan) {
  __shared__ float part[WR][4][DIM];
  __shared__ float wt[WR][HEADS], wq[WR][HEADS];
  const int tid = threadIdx.x, lane = tid & 31;
  if (blockIdx.x == 0) {
    const u32* src = (const u32*)&plan;
    for (int i = tid; i < (int)(sizeof(Plan) / 4); i += NT_PREP)
      ((u32*)a.plan_out)[i] = src[i];
    for (int i = tid; i < a.n_done; i += NT_PREP)
      a.done[i] = 0;
  }
  if ((int)blockIdx.x < a.nk) {
    const int key = tid >> 2, b = tid & 3;
    uint4 c[KT];
    u32 e[KT];
    long long page[KT];
    int vis[KT];
    DSV41_PIDX_UNROLL for (int i = 0; i < KT; ++i) {
      const int t = blockIdx.x * KT + i;
      page[i] = -1;
      if (t < plan.tiles) {
        int r = 0;
        for (int j = 1; j < plan.nreq; ++j)
          r = t >= plan.req[j].tile0 ? j : r;
        vis[i] = plan.req[r].len - (t - plan.req[r].tile0) * PS;
        // a KV page (256 tokens) holds whole tiles, so the first position gives the page of all 64
        page[i] = a.slots[plan.req[r].col0 + (long long)(t - plan.req[r].tile0) * PS] / PS;
      }
    }
    DSV41_PIDX_UNROLL for (int i = 0; i < KT; ++i) if (page[i] >= 0) {
      const u8* p = a.table + page[i] * (PS * 68);
      c[i] = *(const uint4*)(p + key * 64 + b * 16);
      e[i] = *(const u32*)(p + PS * 64 + key * 4);
    }
    float sq[KT] = {0.f, 0.f, 0.f, 0.f};
    DSV41_PIDX_UNROLL for (int i = 0; i < KT; ++i) if (page[i] >= 0) {
      const long long t = blockIdx.x * KT + i;
      const u32 top = max_exp(e[i]);
      widen_block(c[i], e[i], top, b, key, a.ex, a.keys + t * KT_BYTES + key * DIM);
      if (b == 0) a.kscale[t * PS + key] = ldexpf(1.f, (int)top - 127 - a.ex);
      if (a.kmax) {
        const float f = block_scale(e[i], top, b, a.ex), x = sum_sq(c[i]) * f * f;
        if (key < vis[i]) sq[i] = ldexpf(x, 2 * ((int)top - 127 - a.ex));
      }
    }
    if (a.kmax) {
      float big = 0.f;
      DSV41_PIDX_UNROLL for (int i = 0; i < KT; ++i) big = fmaxf(big, quad_sum(sq[i]));
      DSV41_PIDX_UNROLL for (int o = 16; o > 0; o >>= 1) big = fmaxf(big, __shfl_xor_sync(0xffffffffu, big, o));
      if (lane == 0) part[0][0][tid >> 5] = big;
      __syncthreads();
      if (tid < NT_PREP / 32) {
        big = part[0][0][tid];
        DSV41_PIDX_UNROLL for (int o = 4; o > 0; o >>= 1) big = fmaxf(big, __shfl_xor_sync(0xffu, big, o));
      }
      if (tid == 0) a.kmax[blockIdx.x] = sqrtf(big);
    }
    return;
  }
  // queries: 4 rows of a group
  const int sub = blockIdx.x - a.nk, g = sub / WGS;
  if (g >= plan.groups) return;
  const Req& rq = plan.req[req_of_group(plan, g)];
  const int first = (g - rq.group0) * GR + (sub % WGS) * WR,
            nr = min(WR, rq.rows - first);  // rows of the request; nr <= 0: none
  const int row0 = rq.row0 + first;
  u8* tile = a.qs + (size_t)sub * QS_BYTES;
  float* wout = (float*)(tile + QT_BYTES);
  if (tid < WR)
    ((int*)(wout + WR * (HEADS + NP)))[tid] =
        tid < nr ? (int)max(0ll, min((long long)rq.len, (a.pos[row0 + tid] + 1) / plan.ratio)) : 0;
  DSV41_PIDX_UNROLL for (int half = 0; half < 2; ++half) {
    const int n = half * 64 + (tid >> 2), b = tid & 3, r = (n >> 5) ^ ((n >> 1) & 3),
              h = n & 31;  // columns 32 d + h: row d ^ t, t the lane of a quad that gets head h
    float x = 0.f, y = 0.f;
    if (r < nr) {
      const long long v = (long long)(row0 + r) * HEADS + h;
      const u32 e = a.q_sf[v], top = max_exp(e);
      widen_block(*(const uint4*)(a.q + v * 16 + 4 * b), e, top, b, n, a.ex, tile + n * DIM);
      x = a.w[v] * ldexpf(1.f, (int)top - 127 - a.ex);
      if (a.kmax) {
        y = block_scale(e, top, b, a.ex);
        y *= y * sum_sq(*(const uint4*)(a.q + v * 16 + 4 * b));
      }
    }
    if (b == 0) wout[r * HEADS + h] = 0.5f * x;
    if (a.kmax) {
      y = quad_sum(y);
      if (b == 0) {
        wt[r][h] = x;
        wq[r][h] = y;
      }
    }
  }
  // linear part: 2 warps per row, 4 lane groups of 16 take 8 heads each, a lane 8 dims
  {
    const int r = tid >> 6, hg = (tid >> 4) & 3, word = tid & 15;
    float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (r < nr) {
      DSV41_PIDX_UNROLL for (int i = 0; i < 8; ++i) {
        const long long v = (long long)(row0 + r) * HEADS + hg * 8 + i;
        const u32 c = a.q[v * 16 + word], e = (a.q_sf[v] >> (8 * (word >> 2))) & 0xffu;
        const float f = a.w[v] * ldexpf(0.5f, (int)e - 127);
        DSV41_PIDX_UNROLL for (int d = 0; d < 8; ++d) {
          const u32 x = c >> (4 * d), m = (0xC8643210u >> (4 * (x & 7u))) & 0xfu;  // twice the magnitude
          const float y = (float)(int)m;
          s[d] = fmaf(x & 8u ? -y : y, f, s[d]);
        }
      }
    }
    DSV41_PIDX_UNROLL for (int d = 0; d < 8; ++d) part[r][hg][word * 8 + d] = s[d];
  }
  __syncthreads();
  const int r = tid >> 5;
  if (r >= WR) return;
  if (a.kmax) {  // full: fp16 weights, largest magnitude in [1/8, 1/4): the scale of a row does not matter where only
                 // the order of its scores does
    float x = wt[r][lane], m = fabsf(x);
    DSV41_PIDX_UNROLL for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float f = m > 1e-30f ? ldexpf(1.f, -3 - ilogbf(m)) : 0.f;
    x *= f;
    float c = x * x * wq[r][lane];
    DSV41_PIDX_UNROLL for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
    if (lane == 0) {
      float* rf = (float*)(tile + QT_BYTES + RF_OFF);
      rf[r] = f;
      rf[WR + r] = sqrtf(c);
    }
    const u32 y = half2(x, __shfl_xor_sync(0xffffffffu, x, 1));
    if (!(lane & 1)) ((u32*)(tile + QT_BYTES + WH_OFF))[r * (HEADS / 2) + lane / 2] = y;
  }
  float x[4];
  DSV41_PIDX_UNROLL for (int d = 0; d < 4; ++d) x[d] =
      part[r][0][lane * 4 + d] + part[r][1][lane * 4 + d] + part[r][2][lane * 4 + d] + part[r][3][lane * 4 + d];
  DSV41_PIDX_UNROLL for (int p = 0; p < NP; ++p) {
    float m = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
    DSV41_PIDX_UNROLL for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const bool ok = m > 1e-30f;
    const float sc = ok ? m * (1.f / 16.f) : 0.f, inv = ok ? 16.f / m : 0.f;
    u32 packed = 0;
    DSV41_PIDX_UNROLL for (int j = 0; j < 4; ++j) {
      const __nv_fp8_e4m3 f(rintf(x[j] * inv));
      x[j] = fmaf(-sc, float(f), x[j]);
      packed |= (u32)f.__x << (8 * j);
    }
    const int n = WR * HEADS + 8 * (p >> 1) + 2 * r + (p & 1);  // so that lane r of a quad holds all pieces of row r
    ((u32*)(tile + n * DIM + (((lane >> 2) ^ (n & 7)) << 4)))[lane & 3] = packed;
    if (lane == 0) wout[WR * HEADS + r * NP + p] = 0.5f * sc;
  }
}

// ------------------------------------------------------------------------------------------------ 2. scan
// Too many scores near the cut for the scan's list / for settle(); a re-scored entry was off by more than 0.8 m.
enum Redo { LIST = 1, NEAR = 2, OFF = 4 };
// EXACT: the groups that FULL gave up on, with fp32 accumulators.
enum Mode { FULL = 0, SOURCE = 1, CONSUME = 2, EXACT = 3 };
struct ScanArgs {
  const u8* qs;
  const u8* keys;
  const float* kscale;
  const Plan* plan;
  const u32* list;    // consume: blocks of the key buffer with their row masks
  const int* list_n;  // consume: [groups]
  float* bmax;        // source: [rows, 8 * tiles]
  float* part_s;      // [ctas + groups, GR, PART]
  u32* part_i;
  int* part_n;  // [ctas + groups, GR]
  u32* done;    // [groups, WGS]
  u32* best;    // [groups, GR]: key_of(a score that 512 entries of the row reach), raised by every CTA that has the row
  const float* kmax;  // full: [nk], of the parts of the key buffer
  int nk;
  u32* redo;   // full: [groups] the group needs EXACT, then the number of finished warpgroups
  Plan* next;  // full: plan of EXACT
  int max_ctas;
  const long long* slots;
  int* out_raw;
  int* out_slot;  // may be null
};
struct Seg {
  int g, u0, u1;   // group, units [u0, u1) of it; unit 0 holds the newest tiles
  int tiles;       // tiles of the group
  int c0, c1;      // CTAs [c0, c1] share the group
  int row0, rows;  // rows of the group
  int tile0;       // of the request
  int req, bmax0, bstride, list0;
};
constexpr int NT_SCAN = (WGS + 1) * 128;  // the last warpgroup holds the loader warp
struct ScanSmem {
  u8 k[UNIT][KT_BYTES];
  u8 q[WGS][QS_BYTES];
  float sc[GR][CAP];  // 1 KB aligned: once a full scan has picked, a warpgroup's 4 rows hold its `Again`
  float ks[UNIT][PS];
  u32 ids[UNIT][8];  // consume: candidate list entries of the tiles
  u32 ix[GR][CAP];
  u32 cnt[GR];
  float thr[GR], slack[GR];
  u32 bad[GR], kmax;
  u64 k_full[UNIT], k_empty[UNIT], q_full, q_empty;
  u32 last[WGS];
  int g0, g1;  // groups of the CTA's part of the work
};
static_assert(sizeof(ScanSmem) <= 227 * 1024, "shared memory");

struct Part {
  int lo, hi, ctas;
  long long all;
};  // units [lo, hi) of `all` are this CTA's
DSV41_PIDX_INL Part part_of(const Plan& pl) {
  const int C = pl.ctas;
  const long long W = pl.pre[pl.groups];
  return {(int)(W * blockIdx.x / C), (int)(W * (blockIdx.x + 1) / C), C, W};
}
// The CTA's units of group g; false: none. A CTA may have any number of groups, so every warp derives them on the way.
template <int MODE>
DSV41_PIDX_INL bool segment(const ScanArgs& a, const Plan& pl, const Part& w, const int g, Seg& sg) {
  const int p0 = pl.pre[g], p1 = pl.pre[g + 1];
  if (p0 == p1) return false;
  const int r = req_of_group(pl, g);
  const Req& q = pl.req[r];
  const int first = (g - q.group0) * GR;
  sg.g = g;
  sg.u0 = max(w.lo - p0, 0);
  sg.u1 = min(w.hi, p1) - p0;
  sg.c0 = (int)(((p0 + 1ll) * w.ctas - 1) / w.all);
  sg.c1 = (int)(((long long)p1 * w.ctas - 1) / w.all);
  sg.row0 = q.row0 + first;
  sg.rows = min(GR, q.rows - first);
  sg.tile0 = q.tile0;
  sg.req = r;
  sg.bstride = q.tiles * 8;
  sg.bmax0 = q.bmax0 + first * sg.bstride;
  sg.list0 = q.list0 + (g - q.group0) * q.lcap;
  int m = 0;  // positions the group sees: up to its newest row
  if (MODE == CONSUME) {
    m = a.list_n[g] * BLOCK;
  } else {
    const u8* l = a.qs + (size_t)g * WGS * QS_BYTES + QT_BYTES + WR * (HEADS + NP) * 4;
    DSV41_PIDX_UNROLL for (int i = 0; i < GR; ++i) m = max(m, ((const int*)(l + i / WR * QS_BYTES))[i % WR]);
  }
  sg.tiles = (m + PS - 1) / PS;
  return true;
}

template <int MODE>
DSV41_PIDX_INL void loader(const ScanArgs& a, ScanSmem& sm) {
  const int lane = threadIdx.x & 31, g1 = sm.g1;
  const Plan& pl = *a.plan;
  const Part part = part_of(pl);
  const u32 kf = saddr(sm.k_full), ke = saddr(sm.k_empty), k0 = saddr(sm.k), s0 = saddr(sm.ks);
  u32 round = 0;
  int s = -1;
  for (int g = sm.g0; g < g1; ++g) {
    Seg sg;
    if (!segment<MODE>(a, pl, part, g, sg)) continue;
    ++s;
    if (lane == 0) {
      const u32 qf = saddr(&sm.q_full);
      mb_wait(saddr(&sm.q_empty), (s & 1) ^ 1);
      mb_expect(qf, WGS * QS_BYTES);
      bulk_load(saddr(sm.q), a.qs + (size_t)sg.g * WGS * QS_BYTES, WGS * QS_BYTES, qf);
    }
    if (MODE != CONSUME) {
      if (lane == 0) {
        for (int u = sg.u0; u < sg.u1; ++u, ++round) {
          DSV41_PIDX_UNROLL for (int i = 0; i < UNIT; ++i) {
            const int t = sg.tiles - 1 - (u * UNIT + i);
            mb_wait(ke + 8 * i, (round & 1) ^ 1);
            if (t >= 0) {
              mb_expect(kf + 8 * i, KT_BYTES + PS * 4);
              bulk_load(k0 + i * KT_BYTES, a.keys + (size_t)(sg.tile0 + t) * KT_BYTES, KT_BYTES, kf + 8 * i);
              bulk_load(s0 + i * PS * 4, a.kscale + (size_t)(sg.tile0 + t) * PS, PS * 4, kf + 8 * i);
            } else {
              mb_arrive(kf + 8 * i);
            }
          }
        }
      }
      continue;
    }
    // candidate blocks, read one unit ahead: lanes 8 q + b hold block b of tiles q and q + 4 of the unit
    const u32* list = a.list + sg.list0;
    const int n = a.list_n[sg.g], b = lane & 7;
    auto entry = [&](int u, int h) -> u32 {
      const int e = (sg.tiles - 1 - (u * UNIT + h * 4 + (lane >> 3))) * 8 + b;
      return u < sg.u1 && e >= 0 && e < n ? list[e] : 0u;
    };
    u32 e0 = entry(sg.u0, 0), e1 = entry(sg.u0, 1);
    for (int u = sg.u0; u < sg.u1; ++u, ++round) {
      const u32 now[2] = {e0, e1};
      e0 = entry(u + 1, 0);
      e1 = entry(u + 1, 1);
      DSV41_PIDX_UNROLL for (int h = 0; h < 2; ++h) {
        const u32 e = now[h], have = __ballot_sync(0xffffffffu, e != 0);
        const int i = h * 4 + (lane >> 3);
        if (b == 0) mb_wait(ke + 8 * i, (round & 1) ^ 1);
        __syncwarp();
        sm.ids[i][b] = e;
        __syncwarp();
        if (b == 0) mb_expect(kf + 8 * i, __popc(have >> (lane & 24) & 0xffu) * (1024 + 32));
        __syncwarp();
        if (e) {
          const size_t blk = e & BLK_MASK;
          bulk_load(k0 + i * KT_BYTES + b * 1024, a.keys + blk * 1024, 1024, kf + 8 * i);
          bulk_load(s0 + i * PS * 4 + b * 32, a.kscale + blk * 8, 32, kf + 8 * i);
        }
      }
    }
  }
}

constexpr int M = CAP / 32, MW = 4,
              MB = (M + MW - 1) / MW;  // rounds of a warp over a list; their flags in MW words of MB
static_assert(M <= MW * MB && MB <= 16, "");
DSV41_PIDX_INL void push_ge(u32& bits, u32 v, u32 p) {
  asm("{\n .reg .u32 t;\n sub.cc.u32 t, %1, %2;\n addc.u32 %0, %0, %0;\n}\n" : "+r"(bits) : "r"(v), "r"(p));
}  // carry out: v >= p
// flags of v[i] >= p: bit MB - 1 - i % MB of word i / MB. Four short dependency chains, no predicates.
DSV41_PIDX_INL void ge_bits(const u32 (&v)[M], const u32 p, u32 (&bits)[MW]) {
  DSV41_PIDX_UNROLL for (int k = 0; k < MW; ++k) bits[k] = 0;
  DSV41_PIDX_UNROLL for (int j = 0; j < MB; ++j) DSV41_PIDX_UNROLL for (int k = 0; k < MW; ++k) {
    if (k * MB + j < M)
      push_ge(bits[k], v[k * MB + j], p);
    else
      bits[k] <<= 1;
  }
}
DSV41_PIDX_INL int bits_in(const u32 (&b)[MW]) {
  return __popc(b[0] | b[1] << 16) + __popc(b[2] | b[3] << 16);
}
DSV41_PIDX_INL float lg2(float x) {
  float r;
  asm("lg2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
// Finds lo with 512 <= count(v >= lo) <= max(keep, 512); true: more entries than that tie at lo, `above` are better.
DSV41_PIDX_INL bool find(const u32 (&v)[M], const int n, const int keep, u32& lo, int& above) {
  u32 hi = 0;
  lo = ~0u;
  DSV41_PIDX_UNROLL for (int i = 0; i < M; ++i) {
    lo = min(lo, v[i] - 1);
    hi = max(hi, v[i]);
  }  // empty slots wrap to the top
  DSV41_PIDX_UNROLL for (int o = 16; o > 0; o >>= 1) {
    lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, o));
    hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, o));
  }
  ++lo;
  ++hi;       // count(>= lo) = n > keep >= 512, count(>= hi) = 0
  above = 0;  // count(>= hi)
  const float aim = lg2(0.5f * (TOPK + max(keep, TOPK)));
  float at = lg2((float)n);  // of count(>= lo)
  for (int i = 0; hi - lo > 1; ++i) {
    u32 p = lo + ((hi - lo) >> 1);
    if (i % 3 !=
        2) {  // log(count) is close to linear in the score; every third step halves the range whatever the scores are
      const float x = of_key(lo), y = of_key(hi),
                  s = x + (y - x) * ((at - aim) / (at - lg2(fmaxf((float)above, 0.5f))));
      if (s > x && s < y) p = min(max(key_of(s), lo + 1), hi - 1);
    }
    u32 b[MW];
    ge_bits(v, p, b);
    const u32 c = sum32(bits_in(b));
    if ((int)c >= TOPK) {
      lo = p;
      at = lg2((float)(int)c);
      if ((int)c <= keep) return false;
    } else {
      hi = p;
      above = c;
    }
  }
  return true;
}
// Raises the row's bound to t (512 entries reach it) less slack, also for the CTAs that start on the row later.
DSV41_PIDX_INL void raise(u32* best, float* thr, const float slack, const u32 t) {
  if ((threadIdx.x & 31) == 0) {
    atomicMax(best, t);
    *thr = fmaxf(*thr, of_key(t) - slack);
  }
  __syncwarp();
}
// One warp cuts a row's list to its best 512 to max(keep, 512) entries (any of the ties at the cut); slack > 0: also
// keeps everything down to `slack` below the 512th best or so.
DSV41_PIDX_INL int cut(float* sc, u32* ix, float* thr, const int n, const int keep, const float slack, u32* best) {
  if (n <= keep) return n;
  const int lane = threadIdx.x & 31;
  u32 v[M], id[M];
  DSV41_PIDX_UNROLL for (int i = 0; i < M; ++i) {
    v[i] = 0;
    if (i * 32 + lane < n) {
      v[i] = key_of(sc[i * 32 + lane]);
      id[i] = ix[i * 32 + lane];
    }
  }
  u32 lo;
  int above;
  const bool ties = find(v, n, keep, lo, above) && slack == 0.f;
  raise(best, thr, slack, lo);
  if (slack > 0.f) lo = key_of(of_key(lo) - slack);
  u32 b[MW];
  ge_bits(v, lo, b);
  if (ties) {  // everything above lo stays, and as many entries equal to lo as are missing to 512
    u32 e[MW];
    ge_bits(v, lo + 1, e);
    const u32 eq = bits_in(b) - bits_in(e);
    int quota = TOPK - above - (int)(device::warp::inclusive_sum(eq, lane) - eq);  // left for this lane
    DSV41_PIDX_UNROLL for (int k = 0; k < MW; ++k)
        DSV41_PIDX_UNROLL for (int j = MB - 1; j >= 0; --j) if ((b[k] & ~e[k]) >> j & 1u) {
      if (quota <= 0) b[k] &= ~(1u << j);
      --quota;
    }
  }
  const u32 c = bits_in(b), end = device::warp::inclusive_sum(c, lane), total = device::warp::broadcast(end, 31);
  __syncwarp();
  u32 at = end - c;
  DSV41_PIDX_UNROLL for (int k = 0; k < MW; ++k) {
    DSV41_PIDX_UNROLL for (int j = 0; j < MB; ++j) if (k * MB + j < M) {
      const u32 f = b[k] >> (MB - 1 - j) & 1u, to = saddr(sc) + 4 * (at + __popc(b[k] >> (MB - 1 - j) >> 1));
      asm volatile(
          "{\n .reg .pred p;\n setp.ne.u32 p, %0, 0;\n @p st.shared.f32 [%1], %2;\n @p st.shared.u32 [%3], %4;\n}\n" ::
              "r"(f),
          "r"(to),
          "f"(of_key(v[k * MB + j])),
          "r"(to + (saddr(ix) - saddr(sc))),
          "r"(id[k * MB + j])
          : "memory");
    }
    at += __popc(b[k]);
  }
  __syncwarp();
  return (int)total;
}

struct Lane {  // constants of a thread
  u32 lane, k_full, k_empty, k0, ks, ids, cnt, sc, ix;
};
DSV41_PIDX_INL void put(const Lane& c, float x, u32 pos) {
  u32 s;
  asm volatile("atom.shared.add.u32 %0, [%1], 1;" : "=r"(s) : "r"(c.cnt) : "memory");
  asm volatile("st.shared.f32 [%0], %1;" ::"r"(c.sc + 4 * s), "f"(x) : "memory");
  asm volatile("st.shared.u32 [%0], %1;" ::"r"(c.ix + 4 * s), "r"(pos) : "memory");
}

// Tiles h, .., h + 3 of a unit (h = 0 or 4). A tile's epilogue runs beside the next WGMMA; none crosses the back edge.
template <int MODE>
DSV41_PIDX_INL void tiles4(
    const Lane& c,
    const int h,
    const float (&w)[WR][8],
    const float4 sx,
    const u32 q,
    const u32 parity,
    const float thr,
    const u32 len,
    const u32 pos0,
    const u32 member,
    float* bmax) {
  const u32 kf = c.k_full + 8 * h, ke = c.k_empty + 8 * h, k0 = c.k0 + h * (KT_BYTES >> 4), ks = c.ks + h * PS * 4,
            ids = c.ids + h * 32;
  float acc[NACC];
  mb_wait(kf, parity);
  issue(acc, k0, q);
  DSV41_PIDX_UNROLL for (int i = 0; i < HALF; ++i) {
    const float s0 = ldsf(ks + i * PS * 4), s1 = ldsf(ks + i * PS * 4 + 32);
    u32 e0 = 0, e1 = 0;
    if (MODE == CONSUME) {
      e0 = ldsu(ids + i * 32);
      e1 = ldsu(ids + i * 32 + 4);
    }
    wgmma_wait<0>();
    fence_acc(acc);
    // acc[4 c + 2 x + e]: key 16 warp + l4 + 8 x, column 8 c + 2 t + e; columns 32 r + h are heads, 128.. the pieces
    float v[WR][2];
    DSV41_PIDX_UNROLL for (int j = 0; j < 4; ++j) DSV41_PIDX_UNROLL for (int e = 0; e < 2; ++e)
        DSV41_PIDX_UNROLL for (int r = 0; r < WR; ++r) DSV41_PIDX_UNROLL for (int x = 0; x < 2; ++x) {
      const float y = fabsf(acc[(4 * r + j) * 4 + 2 * x + e]);
      v[r][x] = j + e == 0 ? y * w[r][0] : fmaf(y, w[r][2 * j + e], v[r][x]);
    }
    float lin[2];
    DSV41_PIDX_UNROLL for (int x = 0; x < 2; ++x) lin[x] =
        fmaf(acc[64 + 2 * x], sx.x, fmaf(acc[65 + 2 * x], sx.y, fmaf(acc[68 + 2 * x], sx.z, acc[69 + 2 * x] * sx.w)));
    if (i + 1 < HALF) {
      mb_wait(kf + 8 * (i + 1), parity);
      issue(acc, k0 + (i + 1) * (KT_BYTES >> 4), q);
    }
    mb_arrive_l0(ke + 8 * i, c.lane);
    // v[d] belongs to row d ^ lane % 4: sum over the quad's heads, lane t keeps row t
    float l[2];
    DSV41_PIDX_UNROLL for (int x = 0; x < 2; ++x) l[x] =
        (v[0][x] + lin[x] + __shfl_xor_sync(0xffffffffu, v[1][x], 1)) +
        (__shfl_xor_sync(0xffffffffu, v[2][x], 2) + __shfl_xor_sync(0xffffffffu, v[3][x], 3));
    l[0] *= s0;
    l[1] *= s1;
    if (MODE == CONSUME) {
      const u32 p0 = (e0 & BLK_MASK) * 8 + pos0,
                p1 = (e1 & BLK_MASK) * 8 + pos0;  // wraps to the position in the request
      if (l[0] > thr && (e0 & member) && p0 < len) put(c, l[0], p0);
      if (l[1] > thr && (e1 & member) && p1 < len) put(c, l[1], p1);
    } else {
      const u32 p =
          pos0 - i * PS;  // tiles run from new to old; before the first one p wraps and fails the length check
      if (l[0] > thr && p < len) put(c, l[0], p);
      if (l[1] > thr && p + 8 < len) put(c, l[1], p + 8);
      if (MODE == SOURCE) {
        float m0 = p < len ? l[0] : -INFINITY, m1 = p + 8 < len ? l[1] : -INFINITY;
        DSV41_PIDX_UNROLL for (int o = 4; o < 32; o <<= 1) {
          m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
          m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
        }
        if (c.lane < 4 && bmax && (int)p >= 0) {
          bmax[(int)p >> 3] = m0;
          bmax[((int)p >> 3) + 1] = m1;
        }
      }
    }
  }
}

// The same for the full scan with fp16 accumulators: half the accumulator write-back, two scores per instruction.
DSV41_PIDX_INL void tiles4_half(
    const Lane& c,
    const int h,
    const u32 (&w)[WR][4],
    const u32 q,
    const u32 parity,
    const float thr,
    const u32 len,
    const u32 pos0) {
  const u32 kf = c.k_full + 8 * h, ke = c.k_empty + 8 * h, k0 = c.k0 + h * (KT_BYTES >> 4), ks = c.ks + h * PS * 4;
  u32 acc[NACCH];
  mb_wait(kf, parity);
  issue(acc, k0, q);
  DSV41_PIDX_UNROLL for (int i = 0; i < HALF; ++i) {
    const float s0 = ldsf(ks + i * PS * 4), s1 = ldsf(ks + i * PS * 4 + 32);
    wgmma_wait<0>();
    fence_acc(acc);
    u32 v[WR][2];
    DSV41_PIDX_UNROLL for (int j = 0; j < 4; ++j) DSV41_PIDX_UNROLL for (int r = 0; r < WR; ++r)
        DSV41_PIDX_UNROLL for (int x = 0; x < 2; ++x) {
      const u32 y = relu2(acc[(4 * r + j) * 2 + x]);
      v[r][x] = j == 0 ? mul2(y, w[r][0]) : fma2(y, w[r][j], v[r][x]);
    }
    if (i + 1 < HALF) {
      mb_wait(kf + 8 * (i + 1), parity);
      issue(acc, k0 + (i + 1) * (KT_BYTES >> 4), q);
    }
    mb_arrive_l0(ke + 8 * i, c.lane);
    float l[2];
    DSV41_PIDX_UNROLL for (int x = 0; x < 2; ++x) l[x] =
        (sum2(v[0][x]) + sum2(__shfl_xor_sync(0xffffffffu, v[1][x], 1))) +
        (sum2(__shfl_xor_sync(0xffffffffu, v[2][x], 2)) + sum2(__shfl_xor_sync(0xffffffffu, v[3][x], 3)));
    l[0] *= s0;
    l[1] *= s1;
    const u32 p = pos0 - i * PS;  // tiles run from new to old; before the first one p wraps and fails the length check
    if (l[0] > thr && p < len) put(c, l[0], p);
    if (l[1] > thr && p + 8 < len) put(c, l[1], p + 8);
  }
}

struct Again {  // in the list memory of a warpgroup: entries to score again, what the scan had, what they have
  u32 ix[WR][BAND];
  float a[WR][BAND], e[WR][BAND];
  u8 k[KT_BYTES];
};
static_assert(sizeof(Again) <= WR * CAP * 4 && offsetof(Again, k) % 1024 == 0, "layout");

// The scan's fp16 scores are off by at most m = slack / 2: an entry above t513 + slack is in, one below t512 - slack is
// out, the ones between are scored again with fp32 accumulators. Leaves the row's 512 in sm.ix.
DSV41_PIDX_INL int settle(const ScanArgs& a, ScanSmem& sm, const Seg& sg, const int wg, int n, const u8* q) {
  const int warp = (threadIdx.x >> 5) & 3, lane = threadIdx.x & 31, tid = threadIdx.x & 127, r = wg * WR + warp;
  Again& ag = *(Again*)sm.sc[wg * WR];
  u32* ix = sm.ix[r];
  const float slack = sm.slack[r];
  u32 v[M];
  DSV41_PIDX_UNROLL for (int i = 0; i < M; ++i) v[i] = i * 32 + lane < n ? key_of(sm.sc[r][i * 32 + lane]) : 0;
  wg_sync(wg);
  int sure = n, band = 0;
  u32 bad = sm.bad[r];
  if (n > TOPK) {
    u32 lo;
    int above;
    const bool ties = find(v, n, TOPK, lo, above);
    u32 in = ~0u, out = 0;
    DSV41_PIDX_UNROLL for (int i = 0; i < M; ++i) {
      if (v[i] >= lo)
        in = min(in, v[i]);
      else
        out = max(out, v[i]);
    }
    DSV41_PIDX_UNROLL for (int o = 16; o > 0; o >>= 1) {
      in = min(in, __shfl_xor_sync(0xffffffffu, in, o));
      out = max(out, __shfl_xor_sync(0xffffffffu, out, o));
    }
    if (ties) out = lo;
    const u32 from = key_of(of_key(in) - slack), to = key_of(of_key(out) + slack);
    sure = 0;
    const u32 below = (1u << lane) - 1;
    DSV41_PIDX_UNROLL for (int i = 0; i < M; ++i) {
      const u32 id = i * 32 + lane < n ? ix[i * 32 + lane] : 0;
      __syncwarp();  // the ballots order no memory: every lane has read its entry before one is overwritten
      const bool s = v[i] > to, g = v[i] >= from && !s;
      const u32 bs = __ballot_sync(0xffffffffu, s), bg = __ballot_sync(0xffffffffu, g);
      if (s) ix[sure + __popc(bs & below)] = id;
      const int at = band + __popc(bg & below);
      if (g && at < BAND) {
        ag.ix[warp][at] = id;
        ag.a[warp][at] = of_key(v[i]);
      }
      sure += __popc(bs);
      band += __popc(bg);
      __syncwarp();
    }
    if (band > BAND || sure > TOPK || sure + band < TOPK) bad |= NEAR;
  }
  if (bad) band = 0;
  if (lane == 0) sm.cnt[r] = band;
  wg_sync(wg);
  int o[WR + 1];
  o[0] = 0;
  DSV41_PIDX_UNROLL for (int i = 0; i < WR; ++i) o[i + 1] = o[i] + (int)sm.cnt[wg * WR + i];
  auto row_of = [&](int e) { return (e >= o[1]) + (e >= o[2]) + (e >= o[3]); };
  if (o[WR]) {
    const int t = lane & 3;
    const float* ws = (const float*)(q + QT_BYTES);
    const float* rf = (const float*)(q + QT_BYTES + RF_OFF);
    float w[WR][8];
    DSV41_PIDX_UNROLL for (int d = 0; d < WR; ++d) DSV41_PIDX_UNROLL for (int j = 0; j < 4; ++j)
        DSV41_PIDX_UNROLL for (int e = 0; e < 2; ++e) w[d][2 * j + e] =
            ws[(d ^ t) * HEADS + 8 * j + 2 * t + e] * 2.f * rf[d ^ t];
    const u32 qd = desc(saddr(q)), kd = desc(saddr(ag.k));
    for (int e0 = 0; e0 < o[WR]; e0 += PS) {
      {
        const int k = tid >> 1, e = e0 + k;
        if (e < o[WR]) {
          const int d = row_of(e);
          const u32 p = ag.ix[d][e - o[d]], c = p & 63;
          const uint4* src = (const uint4*)(a.keys + (size_t)(sg.tile0 + (p >> 6)) * KT_BYTES + c * DIM);
          uint4 x[4];
          DSV41_PIDX_UNROLL for (int i = 0; i < 4; ++i) x[i] = src[(2 * i + (tid & 1)) ^ (c & 7)];
          DSV41_PIDX_UNROLL for (int i = 0; i < 4; ++i)((uint4*)(ag.k + k * DIM))[(2 * i + (tid & 1)) ^ (k & 7)] = x[i];
        }
      }
      float sk[2];
      int ex[2];
      DSV41_PIDX_UNROLL for (int x = 0; x < 2; ++x) {
        ex[x] = e0 + 16 * warp + (lane >> 2) + 8 * x;
        sk[x] = 0.f;
        if (ex[x] < o[WR]) {
          const int d = row_of(ex[x]);
          if (d == t) sk[x] = a.kscale[(size_t)sg.tile0 * PS + ag.ix[d][ex[x] - o[d]]];
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // ag.k, written above, is read by WGMMA
      wg_sync(wg);
      float acc[NACCX];
      issue(acc, kd, qd);
      wgmma_wait<0>();
      fence_acc(acc);
      float l[2];
      DSV41_PIDX_UNROLL for (int x = 0; x < 2; ++x) {
        float z[WR];
        DSV41_PIDX_UNROLL for (int d = 0; d < WR; ++d) {
          z[d] = 0.f;
          DSV41_PIDX_UNROLL for (int j = 0; j < 4; ++j) DSV41_PIDX_UNROLL for (int e = 0; e < 2; ++e) z[d] =
              fmaf(fmaxf(acc[(4 * d + j) * 4 + 2 * x + e], 0.f), w[d][2 * j + e], z[d]);
        }
        l[x] = (z[0] + __shfl_xor_sync(0xffffffffu, z[1], 1)) +
               (__shfl_xor_sync(0xffffffffu, z[2], 2) + __shfl_xor_sync(0xffffffffu, z[3], 3));
        if (ex[x] < o[WR]) {
          const int d = row_of(ex[x]);
          if (d == t) ag.e[d][ex[x] - o[d]] = l[x] * sk[x];
        }
      }
      wg_sync(wg);
    }
    bool off = false;
    const int need = TOPK - sure;
    for (int i = lane; i < band; i += 32) {
      const float x = ag.e[warp][i];
      const u32 id = ag.ix[warp][i];
      const float d = fabsf(x - ag.a[warp][i]);
      off |= !(d <= 0.4f * slack);  // 0.8 m: the errors are not of the size m was made for
      int rank = 0;
      for (int j = 0; j < band; ++j) {
        const float y = ag.e[warp][j];
        rank += y > x || (y == x && ag.ix[warp][j] < id);
      }
      if (rank < need) ix[sure + rank] = id;
    }
    if (__ballot_sync(0xffffffffu, off)) bad |= OFF;
  }
  __syncwarp();
  if (lane == 0) sm.bad[r] = bad;
  wg_sync(wg);
  return min(n, TOPK);
}

// Writes the plan of EXACT: the groups marked in redo.
DSV41_PIDX_INL void plan_redo(const ScanArgs& a, const Plan& pl) {
  if ((threadIdx.x & 127) >= 32) return;
  const int lane = threadIdx.x & 31, G = pl.groups, head = offsetof(Plan, pre) / 4;
  u32 at = 0;
  for (int g0 = 0; g0 < G; g0 += 32) {
    const int g = g0 + lane;
    const u32 b = g < G ? ((volatile const u32*)a.redo)[g] : 0, u = b ? pl.pre[g + 1] - pl.pre[g] : 0,
              end = device::warp::inclusive_sum(u, lane);
    if (g < G) a.next->pre[g] = at + end - u;
    at += device::warp::broadcast(end, 31);
  }
  if (lane == 0) a.next->pre[G] = at;
  for (int i = lane; i < head; i += 32)
    ((u32*)a.next)[i] = i == 0 ? (u32)min((int)at, a.max_ctas) : ((const u32*)&pl)[i];
}

template <int MODE>
DSV41_PIDX_INL void finish(const ScanArgs& a, ScanSmem& sm, const Seg& sg, const int wg, const u8* q) {
  const int warp = (threadIdx.x >> 5) & 3, lane = threadIdx.x & 31, r = wg * WR + warp;
  const Plan& pl = *a.plan;
  float* sc = sm.sc[r];
  u32* ix = sm.ix[r];
  u32* best = a.best + (size_t)sg.g * GR + r;
  int n = sm.cnt[r];
  const float slack = sm.slack[r];
  const bool real = r < sg.rows;
  if (sg.c1 > sg.c0) {  // other CTAs have parts of this group: hand over the list, the last one merges
    n = cut(sc, ix, &sm.thr[r], n, KEEP, slack, best);
    if (n > PART) {
      n = 0;
      sm.bad[r] = LIST;
    }
    const size_t at = (size_t)(blockIdx.x + sg.g) * GR + r;
    for (int i = lane; i < n; i += 32) {
      a.part_s[at * PART + i] = sc[i];
      a.part_i[at * PART + i] = ix[i];
    }
    __syncwarp();
    if (lane == 0) a.part_n[at] = sm.bad[r] ? -1 : n;
    wg_sync(wg);
    if (warp == 0 && lane == 0) {
      __threadfence();
      sm.last[wg] = atomicAdd(&a.done[sg.g * WGS + wg], 1u);
      __threadfence();
    }
    wg_sync(wg);
    if ((int)sm.last[wg] != sg.c1 - sg.c0) return;
    if (real) {
      constexpr int B = 4;
      float bound = sm.thr[r];
      u32 bad = sm.bad[r];
      for (int c = sg.c0; c <= sg.c1; ++c) {
        if (c == (int)blockIdx.x) continue;
        const size_t from = (size_t)(c + sg.g) * GR + r;
        const int m = *(volatile const int*)(a.part_n + from);
        if (m < 0) bad |= LIST;
        for (int i0 = 0; i0 < m; i0 += 32 * B) {
          if (n > CAP - 32 * B) {
            n = cut(sc, ix, &sm.thr[r], n, KEEP, slack, best);
            bound = sm.thr[r];
          }
          if (n > CAP - 32 * B) {
            n = 0;
            bad |= LIST;
          }
          float x[B];
          u32 id[B], k = 0;
          DSV41_PIDX_UNROLL for (int j = 0; j < B; ++j) {
            const int i = i0 + 32 * j + lane;
            x[j] = i < m ? *(volatile const float*)(a.part_s + from * PART + i) : -INFINITY;
            id[j] = i < m ? *(volatile const u32*)(a.part_i + from * PART + i) : 0;
          }
          DSV41_PIDX_UNROLL for (int j = 0; j < B; ++j) k += x[j] > bound;
          const u32 end = device::warp::inclusive_sum(k, lane);
          u32 to = n + end - k;
          DSV41_PIDX_UNROLL for (int j = 0; j < B; ++j) if (x[j] > bound) {
            sc[to] = x[j];
            ix[to] = id[j];
            ++to;
          }
          n += device::warp::broadcast(end, 31);
          __syncwarp();
        }
      }
      if (lane == 0) sm.bad[r] = bad;
      __syncwarp();
    }
  }
  if (MODE == FULL)
    n = settle(a, sm, sg, wg, n, q);
  else if (real)
    n = cut(sc, ix, &sm.thr[r], n, TOPK, 0.f, best);
  if (real) {
    const long long* map = a.slots + pl.req[sg.req].col0;
    int* raw = a.out_raw + (size_t)(sg.row0 + r) * TOPK;
    int* slot = a.out_slot ? a.out_slot + (size_t)(sg.row0 + r) * TOPK : nullptr;
    DSV41_PIDX_UNROLL for (int j = 0; j < TOPK / 32; ++j) {
      const int i = j * 32 + lane;
      const int p = i < n ? (int)ix[i] : -1;
      raw[i] = p;
      if (slot) slot[i] = p < 0 ? -1 : (int)map[p];
    }
  }
  if (MODE == FULL) {
    if (sm.bad[r] && real && lane == 0) atomicOr(a.redo + sg.g, sm.bad[r]);
    wg_sync(wg);
    if (warp == 0 && lane == 0) {
      __threadfence();
      sm.last[wg] = atomicAdd(a.redo + pl.groups, 1u);
      __threadfence();
    }
    wg_sync(wg);
    if ((int)sm.last[wg] == pl.groups * WGS - 1) plan_redo(a, pl);
  }
}

template <int MODE>
DSV41_PIDX_INL void scorer(const ScanArgs& a, ScanSmem& sm, const int wg) {
  const int tid = threadIdx.x, warp = (tid >> 5) & 3, lane = tid & 31, t = lane & 3, l4 = lane >> 2, rt = wg * WR + t;
  const int g1 = sm.g1;
  const Plan& pl = *a.plan;
  const Part part = part_of(pl);
  const Lane c = {
      (u32)lane,
      saddr(sm.k_full),
      saddr(sm.k_empty),
      desc(saddr(sm.k)),
      saddr(sm.ks) + (16 * warp + l4) * 4,
      saddr(sm.ids) + 8 * warp,
      saddr(&sm.cnt[rt]),
      saddr(sm.sc[rt]),
      saddr(sm.ix[rt])};
  u32 round = 0;
  int s = -1;
  for (int g = sm.g0; g < g1; ++g) {
    Seg sg;
    if (!segment<MODE>(a, pl, part, g, sg)) continue;
    ++s;
    mb_wait(saddr(&sm.q_full), s & 1);
    const u8* q = sm.q[wg];
    if (warp == 0 && lane < WR) {
      const u32 known = *(volatile const u32*)(a.best + (size_t)sg.g * GR + rt);
      const float slack = MODE == FULL ? *(const float*)(q + QT_BYTES + RF_OFF + (WR + lane) * 4) *
                                             __uint_as_float(sm.kmax) * (2.f * MARGIN / 2048.f)
                                       : 0.f;
      sm.cnt[rt] = 0;
      sm.bad[rt] = 0;
      sm.slack[rt] = slack;
      // Scores that reach `known` pass `> thr`; below +0 that is -FLT_MIN, as -0.0 would turn zeros away.
      sm.thr[rt] =
          known ? (known == 0x80000000u ? __uint_as_float(0x80800000u) : of_key(known - 1)) - slack : -INFINITY;
    }
    wg_sync(wg);
    const float* ws = (const float*)(q + QT_BYTES);
    float w[WR][8];
    DSV41_PIDX_UNROLL for (int r = 0; r < WR; ++r) DSV41_PIDX_UNROLL for (int j = 0; j < 4; ++j) {
      const float2 v = *(const float2*)(ws + (r ^ t) * HEADS + 8 * j + 2 * t);
      w[r][2 * j] = v.x;
      w[r][2 * j + 1] = v.y;
    }
    const float4 sx = *(const float4*)(ws + WR * HEADS + NP * t);
    u32 wh[WR][4];
    DSV41_PIDX_UNROLL for (int r = 0; r < WR; ++r) DSV41_PIDX_UNROLL for (int j = 0; j < 4; ++j) wh[r][j] =
        ((const u32*)(q + QT_BYTES + WH_OFF))[(r ^ t) * (HEADS / 2) + 4 * j + t];
    const u32 len = ((const int*)(ws + WR * (HEADS + NP)))[t];
    const u32 qd = desc(saddr(q));
    const u32 key = 16 * warp + l4;
    float* bmax = MODE == SOURCE && rt < sg.rows ? a.bmax + sg.bmax0 + (size_t)rt * sg.bstride : nullptr;
    float thr = sm.thr[rt];
    for (int u = sg.u0; u < sg.u1; ++u, ++round) {
      for (int h = 0; h < UNIT; h += HALF) {
        const u32 pos0 = MODE == CONSUME ? (u32)(l4 - sg.tile0 * PS) : (u32)((sg.tiles - 1 - u * UNIT - h) * PS) + key;
        if (MODE == FULL)
          tiles4_half(c, h, wh, qd, round & 1, thr, len, pos0);
        else
          tiles4<MODE>(c, h, w, sx, qd, round & 1, thr, len, pos0, 1u << (BLK_BITS + rt), bmax);
        wg_sync(wg);
        const u32 most = max(max(sm.cnt[wg * WR], sm.cnt[wg * WR + 1]), max(sm.cnt[wg * WR + 2], sm.cnt[wg * WR + 3]));
        wg_sync(wg);  // every warp has read the counts before one is cut or counts on
        if (most > LIMIT) {
          const int r = wg * WR + warp, n0 = sm.cnt[r],
                    n = cut(sm.sc[r], sm.ix[r], &sm.thr[r], n0, KEEP, sm.slack[r], a.best + (size_t)sg.g * GR + r);
          if (lane == 0) {
            sm.cnt[r] = n;
            if (MODE == FULL && n > LIMIT) {
              sm.cnt[r] = 0;
              sm.bad[r] = LIST;
              sm.thr[r] = INFINITY;
            }  // too many scores too close to the cut
          }
          wg_sync(wg);
          thr = sm.thr[rt];
        }
      }
    }
    __syncwarp();
    if (MODE != FULL) mb_arrive_l0(saddr(&sm.q_empty), lane);
    finish<MODE>(a, sm, sg, wg, q);
    if (MODE == FULL) mb_arrive_l0(saddr(&sm.q_empty), lane);
    wg_sync(wg);
  }
}

template <int MODE>
__global__ __launch_bounds__(NT_SCAN, 1) void scan_kernel(const ScanArgs a) {
  extern __shared__ __align__(1024) u8 smem_raw[];
  ScanSmem& sm = *(ScanSmem*)smem_raw;
  const int tid = threadIdx.x, cta = blockIdx.x;
  const Plan& pl = *a.plan;
  if (cta >= pl.ctas) return;
  const Part part = part_of(pl);
  if (tid == 0) {
    sm.last[0] = 0;
    sm.kmax = 0;
    DSV41_PIDX_UNROLL for (int i = 0; i < UNIT; ++i) {
      mb_init(saddr(&sm.k_full[i]), 1);
      mb_init(saddr(&sm.k_empty[i]), WGS * 4);
    }
    mb_init(saddr(&sm.q_full), 1);
    mb_init(saddr(&sm.q_empty), WGS * 4);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (MODE == FULL) {
    __syncthreads();
    float x = 0.f;
    for (int i = tid; i < a.nk; i += NT_SCAN)
      x = fmaxf(x, a.kmax[i]);
    DSV41_PIDX_UNROLL for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
    if ((tid & 31) == 0) atomicMax(&sm.kmax, __float_as_uint(x));
  }
  static_assert(MAXG <= 2 * NT_SCAN, "");
  DSV41_PIDX_UNROLL for (int h = 0; h < 2; ++h) {
    const int g = tid + h * NT_SCAN;
    if (g < pl.groups) {
      const int p0 = pl.pre[g], p1 = pl.pre[g + 1];
      if (p0 <= part.lo && part.lo < p1) sm.g0 = g;
      if (p0 < part.hi && part.hi <= p1) sm.g1 = g + 1;
    }
  }
  __syncthreads();
  const int wg = device::warp::broadcast(
      tid >> 7, 0);  // ptxas gives a role its own register budget only when it can see that whole warps take it
  if (wg == WGS) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;");
    if ((tid & 127) < 32) loader<MODE>(a, sm);
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 152;");
  scorer<MODE>(a, sm, wg);
}

// ------------------------------------------------------------------------------------------------ 3. publish
constexpr int NBIN = 2048, LCAP = 256, MAXW = 4096 + 8, ROUND = 2;
struct Cut {
  int bin, need, cnt;
};  // entries of better bins are taken, `need` of the `cnt` entries of this bin too
struct PubSmem {
  u32 bits[MAXW];  // selected blocks
  u32 hist[NBIN + 2];
  u32 lk[LCAP], li[LCAP], ln;
  Cut cut;
  float red[32][2];
  u32 sum[32];
  u32 last;
};
template <int NT>
DSV41_PIDX_INL u32 exscan(PubSmem& sm, const u32 v, u32& total) {  // sum over the threads before this one
  const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
  const u32 s = device::warp::inclusive_sum(v, lane);
  if (lane == 31) sm.sum[wp] = s;
  __syncthreads();
  const u32 x = lane < NT / 32 ? sm.sum[lane] : 0, y = device::warp::inclusive_sum(x, lane);
  total = device::warp::broadcast(y, 31);
  const u32 before = device::warp::broadcast(y - x, wp);
  __syncthreads();
  return before + s - v;
}
struct Bins {  // even value steps over the range of the first round, everything outside in the end bins; 0 = best
  float hi, inv;
  DSV41_PIDX_INL int operator()(float x) const {
    return min(max((int)((hi - x) * inv), 0), NBIN - 1);
  }
};

// More than LCAP entries share the bin of the cut (ties): radix selection over (key, position), 4 bits at a time.
template <int NT>
DSV41_PIDX_INL void pick_slow(PubSmem& sm, const float* src, const int n, const Bins bin) {
  const int tid = threadIdx.x, cb = sm.cut.bin;
  int need = sm.cut.need;
  u32 pk = 0, pi = 0;  // key / inverted-position digits fixed so far
  for (int d = 15; d >= 0; --d) {
    __syncthreads();
    if (tid < 16) sm.hist[tid] = 0;
    __syncthreads();
    const int sh = (d & 7) * 4;
    for (int i = tid; i < n; i += NT) {  // digit d of the entries that still tie with the prefix
      const float x = src[i];
      if (bin(x) != cb) continue;
      const u32 k = key_of(x), q = ~(u32)i;
      if (d >= 8 ? ((u64)(k ^ pk) >> (sh + 4)) != 0 : k != pk || ((u64)(q ^ pi) >> (sh + 4)) != 0) continue;
      atomicAdd(&sm.hist[(d >= 8 ? k : q) >> sh & 15], 1u);
    }
    __syncthreads();
    int g = 15;
    while (g > 0 && (int)sm.hist[g] < need)
      need -= sm.hist[g--];
    if (d >= 8)
      pk |= (u32)g << sh;
    else
      pi |= (u32)g << sh;
  }
  __syncthreads();
  for (int i = tid; i < n; i += NT) {  // take everything down to entry (pk, ~pi)
    const float x = src[i];
    if (bin(x) != cb) continue;
    const u32 k = key_of(x);
    if (k > pk || (k == pk && ~(u32)i >= pi)) atomicOr(&sm.bits[i >> 5], 1u << (i & 31));
  }
}

// Marks the best need < n of the n entries of src in bits; src is 32-byte aligned and readable to a multiple of 8.
template <int NT>
DSV41_PIDX_INL void pick(PubSmem& sm, const float* src, const int n, const int need) {
  const int tid = threadIdx.x, lane = tid & 31, nj = (n + 7) >> 3;
  float v[ROUND][8];
  int b[ROUND][8];
  Bins bin;
  auto load = [&](int j0) {
    DSV41_PIDX_UNROLL for (int q = 0; q < ROUND; ++q) {
      const int j = j0 + q * NT, left = n - j * 8;
      float4 x = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY), y = x;
      if (j < nj) {
        x = ((const float4*)src)[2 * j];
        y = ((const float4*)src)[2 * j + 1];
      }
      v[q][0] = x.x;
      v[q][1] = x.y;
      v[q][2] = x.z;
      v[q][3] = x.w;
      v[q][4] = y.x;
      v[q][5] = y.y;
      v[q][6] = y.z;
      v[q][7] = y.w;
      if (left < 8) DSV41_PIDX_UNROLL for (int e = 0; e < 8; ++e) if (e >= left) v[q][e] = -INFINITY;
    }
  };
  auto bins = [&](int j0) {
    DSV41_PIDX_UNROLL for (int q = 0; q < ROUND; ++q) {
      const int left = n - (j0 + q * NT) * 8;
      DSV41_PIDX_UNROLL for (int e = 0; e < 8; ++e) b[q][e] = e < left ? bin(v[q][e]) : NBIN + 1;
    }
  };
  DSV41_PIDX_UNROLL for (int i = 0; i < NBIN / NT; ++i) sm.hist[tid + i * NT] = 0;
  if (tid == 0) {
    sm.cut = {NBIN, 0, 0};
    sm.ln = 0;
  }
  load(tid);
  float lo = INFINITY, hi = -INFINITY;
  DSV41_PIDX_UNROLL for (int q = 0; q < ROUND; ++q) DSV41_PIDX_UNROLL for (int e = 0; e < 8; ++e) {
    const float x = v[q][e];
    hi = fmaxf(hi, x);
    lo = fminf(lo, x > -INFINITY ? x : INFINITY);
  }
  auto range = [&]() {
    DSV41_PIDX_UNROLL for (int o = 16; o > 0; o >>= 1) {
      lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, o));
      hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, o));
    }
  };
  range();
  if (lane == 0) {
    sm.red[tid >> 5][0] = lo;
    sm.red[tid >> 5][1] = hi;
  }
  __syncthreads();
  lo = sm.red[lane % (NT / 32)][0];
  hi = sm.red[lane % (NT / 32)][1];
  range();
  const float span = hi - lo;
  bin = {hi > -INFINITY ? hi : 0.f, span > 1e-30f && span < 1e30f ? (float)NBIN / span : 0.f};
  bins(tid);
  for (int j = tid; j < nj; j += ROUND * NT) {
    if (j != tid) {
      load(j);
      bins(j);
    }
    DSV41_PIDX_UNROLL for (int q = 0; q < ROUND; ++q) if (j + q * NT < nj)
        DSV41_PIDX_UNROLL for (int e = 0; e < 8; ++e) if (b[q][e] < NBIN) atomicAdd(&sm.hist[b[q][e]], 1u);
  }
  __syncthreads();
  constexpr int PER = NBIN / NT;
  u32 mine = 0, tot;
  DSV41_PIDX_UNROLL for (int i = 0; i < PER; ++i) mine += sm.hist[tid * PER + i];
  int cum = (int)exscan<NT>(sm, mine, tot);
  DSV41_PIDX_UNROLL for (int i = 0; i < PER; ++i) {
    const int h = (int)sm.hist[tid * PER + i];
    if (cum < need && need <= cum + h) sm.cut = {tid * PER + i, need - cum, h};
    cum += h;
  }
  __syncthreads();
  const Cut cut = sm.cut;
  const bool again = nj > ROUND * NT;
  for (int j0 = tid; j0 < nj; j0 += ROUND * NT) {
    if (again) {
      load(j0);
      bins(j0);
    }
    DSV41_PIDX_UNROLL for (int q = 0; q < ROUND; ++q) {
      const int j = j0 + q * NT;
      if (j >= nj) break;
      u32 lt = 0;
      for (int e = 0; e < 8; ++e) {
        lt |= (u32)(b[q][e] < cut.bin) << e;
        if (b[q][e] == cut.bin && cut.cnt <= LCAP) {
          const u32 s = atomicAdd(&sm.ln, 1u);
          sm.lk[s] = key_of(v[q][e]);
          sm.li[s] = j * 8 + e;
        }
      }
      ((u8*)sm.bits)[j] = (u8)lt;
    }
  }
  __syncthreads();
  if (cut.cnt > LCAP) {
    pick_slow<NT>(sm, src, n, bin);
    return;
  }
  if (tid < cut.cnt) {
    const u32 k = sm.lk[tid], i = sm.li[tid];
    int rank = 0;
    for (int s = 0; s < cut.cnt; ++s) {
      const u32 ks = sm.lk[s];
      rank += ks > k || (ks == k && sm.li[s] < i);
    }
    if (rank < cut.need) atomicOr(&sm.bits[i >> 5], 1u << (i & 31));
  }
}

struct PubArgs {
  const Plan* plan;  // of the source call
  const u8* qs;      // for the visible lengths
  const float* bmax;
  u8* bits;  // per group and tile: 16 bytes, one per row, one bit per block
  u32* list;
  int* list_n;  // [groups]
  Plan* next;   // plan of the consumers
  u32* done;    // [groups] rows that have published, then the number of groups that have
};
template <int NT>
__global__ __launch_bounds__(NT) void publish_kernel(const PubArgs a, const int max_ctas) {
  extern __shared__ __align__(1024) u8 smem_raw[];
  PubSmem& sm = *(PubSmem*)smem_raw;
  const int tid = threadIdx.x, row = blockIdx.x;
  const Plan& pl = *a.plan;
  int rq = 0;
  for (int i = 1; i < pl.nreq; ++i)
    rq = row >= pl.req[i].row0 ? i : rq;
  const Req q = pl.req[rq];
  const int j = row - q.row0, g = q.group0 + j / GR, r = j % GR, rows = min(GR, q.rows - (g - q.group0) * GR);
  const int* lens = (const int*)(a.qs + ((size_t)g * WGS + r / WR) * QS_BYTES + QT_BYTES) + WR * (HEADS + NP);
  const int len = lens[r % WR], nb = (len + BLOCK - 1) / BLOCK;
  u8* bits = a.bits + ((size_t)q.bits0 + (size_t)(g - q.group0) * q.tiles) * 16;
  for (int i = tid; i < MAXW; i += NT)
    sm.bits[i] = 0;
  __syncthreads();
  if (nb > TOPB) {
    pick<NT>(sm, a.bmax + q.bmax0 + (size_t)j * q.tiles * 8, nb - 1, TOPB - 1);
    __syncthreads();
    if (tid == 0) sm.bits[(nb - 1) >> 5] |= 1u << ((nb - 1) & 31);
  } else {
    if (tid * 32 < nb) sm.bits[tid] = nb - tid * 32 >= 32 ? ~0u : (1u << (nb - tid * 32)) - 1;
  }
  __syncthreads();
  for (int i = tid; i < q.tiles; i += NT)
    bits[(size_t)i * 16 + r] = ((const u8*)sm.bits)[i];
  __threadfence();
  __syncthreads();
  if (tid == 0) sm.last = atomicAdd(&a.done[g], 1u);
  __syncthreads();
  if ((int)sm.last != rows - 1) return;
  // the last row of the group merges the bitmaps into one list, oldest block first
  __threadfence();
  const int per = (q.tiles + NT - 1) / NT, t0 = tid * per, t1 = min(q.tiles, t0 + per);
  auto transpose = [&](u64 x) -> u64 {  // 8 x 8 bits: byte r, bit b -> byte b, bit r
    u64 y = (x ^ (x >> 7)) & 0x00AA00AA00AA00AAull;
    x ^= y ^ (y << 7);
    y = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCull;
    x ^= y ^ (y << 14);
    y = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ull;
    return x ^ y ^ (y << 28);
  };
  auto masks = [&](int t, u64& lo, u64& hi) {  // byte b: the rows 0..7 / 8.. that have block b of the tile
    const volatile u64* p = (const volatile u64*)(bits + (size_t)t * 16);
    lo = p[0];
    hi = p[1];
    if (rows < 8) lo &= (1ull << (8 * rows)) - 1;
    hi &= rows > 8 ? (1ull << (8 * (rows - 8))) - 1 : 0ull;
    lo = transpose(lo);
    hi = transpose(hi);
  };
  u32 c = 0, tot;
  for (int t = t0; t < t1; ++t) {
    u64 x, y;
    masks(t, x, y);
    x |= y;
    DSV41_PIDX_UNROLL for (int b = 0; b < 8; ++b) c += ((x >> (8 * b)) & 0xffu) != 0;
  }
  u32 at = exscan<NT>(sm, c, tot);
  u32* list = a.list + q.list0 + (size_t)(g - q.group0) * q.lcap;
  for (int t = t0; t < t1; ++t) {
    u64 x, y;
    masks(t, x, y);
    DSV41_PIDX_UNROLL for (int b = 0; b < 8; ++b) {
      const u32 m = ((u32)(x >> (8 * b)) & 0xffu) | ((u32)(y >> (8 * b)) & 0xffu) << 8;
      if (m) list[at++] = (u32)((q.tile0 + t) * 8 + b) | m << BLK_BITS;
    }
  }
  if (tid == 0) a.list_n[g] = (int)tot;
  __threadfence();
  __syncthreads();
  if (tid == 0) sm.last = atomicAdd(&a.done[pl.groups], 1u);
  __syncthreads();
  if ((int)sm.last != pl.groups - 1) return;
  // the last group writes the plan of the consumers
  __threadfence();
  static_assert(MAXG < 2 * 512, "");
  const int G = pl.groups;
  u32 units[2], sum[2];
  DSV41_PIDX_UNROLL for (int h = 0; h < 2; ++h) {
    const int i = tid + h * NT;
    units[h] =
        i < G ? (u32)max(1, (((volatile const int*)a.list_n)[i] + PS * UNIT / BLOCK - 1) / (PS * UNIT / BLOCK)) : 0u;
    sum[h] = exscan<NT>(sm, units[h], tot);
    if (h == 0)
      sm.red[0][0] = __uint_as_float(tot);  // every thread writes the same value
    else {
      __syncthreads();
      sum[1] += __float_as_uint(sm.red[0][0]);
      tot += __float_as_uint(sm.red[0][0]);
    }
    __syncthreads();
  }
  const int head = offsetof(Plan, pre) / 4;
  for (int i = tid; i < head; i += NT)
    ((u32*)a.next)[i] = i == 0 ? (u32)min((int)tot, max_ctas) : ((const u32*)a.plan)[i];
  DSV41_PIDX_UNROLL for (int h = 0; h < 2; ++h) if (tid + h * NT <= G) a.next->pre[tid + h * NT] =
      tid + h * NT == G ? tot : sum[h];
}

// ------------------------------------------------------------------------------------------------ host
struct Layout {  // byte offsets in the two buffers of a batch
  size_t keys, kscale, qs, plan, plan2, kmax, done, part_s, part_i, part_n, bmax,
      tmp_end;                                // per call; the keys stay for the consumers
  size_t bits, list, list_n, next, late_end;  // from the source to the last consumer
};
struct Words {  // the zeroed counters: done and best of the scan, arrivals of publish, redo, done and best of EXACT
  size_t pub, best, redo, done2, best2, end;
};
static Words words_of(const Plan& p) {
  const size_t G = p.groups;
  Words w;
  w.pub = G * WGS;
  w.best = w.pub + G + 1;
  w.redo = w.best + G * GR;
  w.done2 = w.redo + G + 1;
  w.best2 = w.done2 + G * WGS;
  w.end = w.best2 + G * GR;
  return w;
}
static size_t up(size_t x, size_t a) {
  return (x + a - 1) / a * a;
}
static Layout layout_of(const Plan& p, int sms, bool late) {
  Layout l = {};
  size_t blocks = 0, words = 0, entries = 0, o = 0;
  for (int i = 0; i < p.nreq; ++i) {
    const Req& r = p.req[i];
    const size_t g = (r.rows + GR - 1) / GR;
    blocks += (size_t)r.rows * r.tiles * 8;
    words += g * r.tiles;
    entries += g * r.lcap;
  }
  auto take = [&](size_t bytes) {
    const size_t at = o;
    o = up(o + bytes, 1024);
    return at;
  };
  const size_t segs = (size_t)sms + p.groups;
  l.keys = take((size_t)p.tiles * KT_BYTES);
  l.kscale = take((size_t)p.tiles * PS * 4);
  l.qs = take((size_t)p.groups * WGS * QS_BYTES);
  l.plan = take(sizeof(Plan));
  l.plan2 = take(sizeof(Plan));
  l.kmax = take(((size_t)p.tiles + KT) / KT * 4);
  l.done = take(words_of(p).end * 4);
  l.part_s = take(segs * GR * PART * 4);
  l.part_i = take(segs * GR * PART * 4);
  l.part_n = take(segs * GR * 4);
  l.bmax = take(late ? blocks * 4 : 0);
  l.tmp_end = o;
  o = 0;
  if (late) {
    l.bits = take(words * 16);
    l.list = take(entries * 4);
    l.list_n = take((size_t)p.groups * 4);
    l.next = take(sizeof(Plan));
  }
  l.late_end = o;
  return l;
}
inline void verify_plan(const tvm::ffi::TensorView plan) {
  host::TensorMatcher({-1})  // plan
      .with_dtype<uint8_t>()
      .with_device<kDLCPU>()
      .verify(plan);
  CHECK_HOST(plan.size(0) >= static_cast<int64_t>(sizeof(Plan))) << "plan buffer too small";
}

// Plans one batch of consecutive requests on the host; negative: why it cannot. rows, contexts, col0 [requests] int32
// CPU: a request's new rows, its tokens with the cached ones, its first entry in the slot list. late: of SOURCE /
// CONSUME. Written: plan uint8 CPU; sizes [3] int64 CPU, the scratch bytes a call uses, those the source keeps for its
// consumers, and the source's block maxima.
inline int64_t plan(
    const int64_t sms,
    const tvm::ffi::TensorView rows,
    const tvm::ffi::TensorView contexts,
    const tvm::ffi::TensorView col0,
    const int64_t ratio,
    const bool late,
    const tvm::ffi::TensorView plan,
    const tvm::ffi::TensorView sizes) {
  using namespace host;
  auto n = SymbolicSize{"requests"};
  TensorMatcher({n})  // rows, contexts, col0
      .with_dtype<int32_t>()
      .with_device<kDLCPU>()
      .verify(rows)
      .verify(contexts)
      .verify(col0);
  verify_plan(plan);
  TensorMatcher({3})  // sizes
      .with_dtype<int64_t>()
      .with_device<kDLCPU>()
      .verify(sizes);
  const int nreq = static_cast<int>(n.unwrap());
  if (nreq < 1 || nreq > MAXREQ) return -1;
  const int* r_ = static_cast<const int*>(rows.data_ptr());
  const int* c_ = static_cast<const int*>(contexts.data_ptr());
  const int* s_ = static_cast<const int*>(col0.data_ptr());
  Plan& p = *static_cast<Plan*>(plan.data_ptr());
  p.nreq = nreq;
  p.ratio = static_cast<int>(ratio);
  int row = 0, g = 0, tiles = 0, units = 0, bits = 0;
  long long bmax = 0, lists = 0;
  for (int i = 0; i < nreq; ++i) {
    if (r_[i] < 1 || c_[i] < r_[i]) return -2;
    Req& r = p.req[i];
    const int groups = (r_[i] + GR - 1) / GR;
    if (g + groups > MAXG) return -3;
    r.row0 = row;
    r.rows = r_[i];
    r.group0 = g;
    r.len = c_[i] / p.ratio;
    r.col0 = s_[i];
    r.tile0 = tiles;
    r.tiles = (r.len + PS - 1) / PS;
    r.lcap = r.tiles * 8 < GR * TOPB ? r.tiles * 8 : GR * TOPB;
    r.bmax0 = (int)bmax;
    r.bits0 = bits;
    r.list0 = (int)lists;
    for (int j = 0; j < groups; ++j) {  // a group looks back from its newest row
      const int newest = (j + 1) * GR < r_[i] ? (j + 1) * GR : r_[i];
      const int t = ((c_[i] - r_[i] + newest) / p.ratio + PS - 1) / PS, u = (t + UNIT - 1) / UNIT;
      p.pre[g++] = units;
      units += u > 1 ? u : 1;
    }
    row += r_[i];
    tiles += r.tiles;
    bits += groups * r.tiles;
    bmax += (long long)r_[i] * r.tiles * 8;
    lists += (long long)groups * r.lcap;
  }
  if (row > 4096) return -4;
  if (tiles * 8ll > BLK_MASK || lists >= (1ll << 31)) return -5;
  if (bmax >= (1ll << 31)) p.req[0].bmax0 = -1;  // the source cannot run this batch
  p.pre[g] = units;
  p.groups = g;
  p.rows = row;
  p.tiles = tiles;
  p.ctas = units < sms ? units : static_cast<int>(sms);
  const Layout l = layout_of(p, static_cast<int>(sms), late);
  int64_t* out = static_cast<int64_t*>(sizes.data_ptr());
  out[0] = static_cast<int64_t>(l.tmp_end);
  out[1] = static_cast<int64_t>(l.late_end);
  out[2] = bmax;
  return 0;
}

/**
 * \brief One index layer of a planned batch; a CONSUME call takes the plan of its source.
 * \param widen whether to widen the layer's keys; a CONSUME call of a single-batch step reuses the source's
 * \param q [rows, 32, 64] int8 FP4 code pairs; q_sf [rows, 32] int32 packed UE8M0 scales
 * \param w [rows, 32] fp32 head weights; pos [rows] int64; table [pages, 64 * 68] uint8 index-K pages
 * \param slots int64 index-K slot of every visible position of every request (the step's snapshot)
 * \param tmp uint8 scratch of the call; late uint8 scratch the source writes and its consumers read, untouched between
 * \param out_raw [rows, 512] int32 positions, -1 padded; out_slot [rows, 512] int32 their slots
 */
template <int kMode>
void run(
    const bool widen,
    const int64_t sms,
    const tvm::ffi::TensorView plan,
    const tvm::ffi::TensorView q,
    const tvm::ffi::TensorView q_sf,
    const tvm::ffi::TensorView w,
    const tvm::ffi::TensorView pos,
    const tvm::ffi::TensorView table,
    const tvm::ffi::TensorView slots,
    const tvm::ffi::TensorView tmp,
    const tvm::ffi::TensorView late,
    const tvm::ffi::TensorView out_raw,
    const tvm::ffi::Optional<tvm::ffi::TensorView> out_slot) {
  static_assert(kMode == FULL || kMode == SOURCE || kMode == CONSUME);
  using namespace host;
  verify_plan(plan);
  const Plan& p = *static_cast<const Plan*>(plan.data_ptr());
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  const int64_t R = p.rows;
  TensorMatcher({R, HEADS, DIM / 2})  // q
      .with_dtype<int8_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(q);
  TensorMatcher({R, HEADS})  // q_sf
      .with_dtype<int32_t>()
      .with_device(device_)
      .verify(q_sf);
  TensorMatcher({R, HEADS})  // w
      .with_dtype<fp32_t>()
      .with_device(device_)
      .verify(w);
  TensorMatcher({R})  // pos
      .with_dtype<int64_t>()
      .with_device(device_)
      .verify(pos);
  TensorMatcher({-1, PS * 68})  // table
      .with_dtype<uint8_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(table);
  TensorMatcher({-1})  // slots
      .with_dtype<int64_t>()
      .with_device(device_)
      .verify(slots);
  TensorMatcher({-1})  // tmp
      .with_dtype<uint8_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(tmp);
  TensorMatcher({-1})  // late
      .with_dtype<uint8_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(late);
  TensorMatcher({R, TOPK})  // out_raw
      .with_dtype<int32_t>()
      .with_device(device_)
      .verify(out_raw);
  int* slot_ptr = nullptr;
  if (out_slot.has_value()) {
    TensorMatcher({R, TOPK})  // out_slot
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(out_slot.value());
    slot_ptr = static_cast<int*>(out_slot.value().data_ptr());
  }
  CHECK_HOST(kMode != SOURCE || p.req[0].bmax0 >= 0) << "the source cannot run a batch of this many block maxima";
  const int nsm = static_cast<int>(sms);
  const Layout l = layout_of(p, nsm, kMode != FULL);
  CHECK_HOST(tmp.size(0) >= static_cast<int64_t>(l.tmp_end) && late.size(0) >= static_cast<int64_t>(l.late_end))
      << "scratch too small";
  const DLDevice device = device_.unwrap();
  u8* tmp_ = static_cast<u8*>(tmp.data_ptr());
  u8* late_ = static_cast<u8*>(late.data_ptr());
  const Words z = words_of(p);
  u32* done = (u32*)(tmp_ + l.done);
  const int nk = widen ? (p.tiles + KT - 1) / KT : 0;
  const PrepArgs a = {
      static_cast<const u32*>(q.data_ptr()),
      static_cast<const u32*>(q_sf.data_ptr()),
      static_cast<const float*>(w.data_ptr()),
      static_cast<const long long*>(pos.data_ptr()),
      static_cast<const u8*>(table.data_ptr()),
      static_cast<const long long*>(slots.data_ptr()),
      tmp_ + l.qs,
      tmp_ + l.keys,
      (float*)(tmp_ + l.kscale),
      (Plan*)(tmp_ + l.plan),
      done,
      (int)z.end,
      nk,
      kMode == FULL ? 1 : 6,
      kMode == FULL ? (float*)(tmp_ + l.kmax) : nullptr};
  static_assert(sizeof(PrepArgs) + sizeof(Plan) <= 4096, "kernel parameters");
  LaunchKernel(dim3(nk + WGS * p.groups), dim3(NT_PREP), device)(prep_kernel, a, p);
  ScanArgs s = {
      tmp_ + l.qs,
      tmp_ + l.keys,
      (const float*)(tmp_ + l.kscale),
      (const Plan*)(kMode == CONSUME ? late_ + l.next : tmp_ + l.plan),
      (const u32*)(late_ + l.list),
      (const int*)(late_ + l.list_n),
      (float*)(tmp_ + l.bmax),
      (float*)(tmp_ + l.part_s),
      (u32*)(tmp_ + l.part_i),
      (int*)(tmp_ + l.part_n),
      done,
      done + z.best,
      (const float*)(tmp_ + l.kmax),
      nk,
      done + z.redo,
      (Plan*)(tmp_ + l.plan2),
      nsm,
      static_cast<const long long*>(slots.data_ptr()),
      static_cast<int*>(out_raw.data_ptr()),
      slot_ptr};
  if constexpr (kMode == FULL) {
    runtime::set_max_dynamic_smem_per_device<scan_kernel<FULL>>(device, sizeof(ScanSmem));
    runtime::set_max_dynamic_smem_per_device<scan_kernel<EXACT>>(device, sizeof(ScanSmem));
    LaunchKernel(dim3(p.ctas), dim3(NT_SCAN), device, sizeof(ScanSmem))(scan_kernel<FULL>, s);
    s.plan = s.next;
    s.done = done + z.done2;
    s.best = done + z.best2;
    // Returns at once when no group needs the exact scan.
    LaunchKernel(dim3(p.ctas), dim3(NT_SCAN), device, sizeof(ScanSmem))(scan_kernel<EXACT>, s);
  } else if constexpr (kMode == SOURCE) {
    runtime::set_max_dynamic_smem_per_device<scan_kernel<SOURCE>>(device, sizeof(ScanSmem));
    LaunchKernel(dim3(p.ctas), dim3(NT_SCAN), device, sizeof(ScanSmem))(scan_kernel<SOURCE>, s);
    const PubArgs b = {
        (const Plan*)(tmp_ + l.plan),
        tmp_ + l.qs,
        (const float*)(tmp_ + l.bmax),
        late_ + l.bits,
        (u32*)(late_ + l.list),
        (int*)(late_ + l.list_n),
        (Plan*)(late_ + l.next),
        done + z.pub};
    runtime::set_max_dynamic_smem_per_device<publish_kernel<512>>(device, sizeof(PubSmem));
    runtime::set_max_dynamic_smem_per_device<publish_kernel<1024>>(device, sizeof(PubSmem));
    if (p.rows > nsm) {
      LaunchKernel(dim3(p.rows), dim3(512), device, sizeof(PubSmem))(publish_kernel<512>, b, nsm);
    } else {
      LaunchKernel(dim3(p.rows), dim3(1024), device, sizeof(PubSmem))(publish_kernel<1024>, b, nsm);
    }
  } else {
    runtime::set_max_dynamic_smem_per_device<scan_kernel<CONSUME>>(device, sizeof(ScanSmem));
    LaunchKernel(dim3(nsm), dim3(NT_SCAN), device, sizeof(ScanSmem))(scan_kernel<CONSUME>, s);
  }
}

#undef DSV41_PIDX_OP32
#undef DSV41_PIDX_OP8
#undef DSV41_PIDX_INL
#undef DSV41_PIDX_UNROLL

}  // namespace sglang::dsv41_indexer_prefill_sm90
