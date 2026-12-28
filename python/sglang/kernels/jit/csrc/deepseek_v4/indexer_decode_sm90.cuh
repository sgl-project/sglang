/**
 * \file indexer_decode_sm90.cuh
 * \brief DeepSeek-V4.1 index layers of a verify step on SM90: FP4 index scores, block maxima, top-512 selection and
 * the two-level candidate blocks of the ratio-1 consumer layers.
 *
 * Rows come in groups of 4 consecutive verify rows of one request, so one 64-key tile is scored against
 * 4 x 32 = 128 query columns at once. Every call runs three kernels:
 *   prep_kernel    one CTA per group: q (bf16, FP4-rounded) -> E4M3 tile in the layout WGMMA reads, head weights,
 *                  lengths, tiles to score
 *   score_kernel   one persistent CTA per SM. All tiles of the call form one list cut into equal contiguous parts.
 *                  Three loader warps stream the raw FP4 pages (full / source) or the candidate blocks of the
 *                  request (consume) into a ring; three warpgroups widen FP4 to E4M3 in registers, run m64n136k32
 *                  WGMMA, apply relu, weights and head sum, and write the scores and the maximum of every 8 positions
 *   select_kernel  one CTA per row: top blocks by maximum, then the top 512 positions inside the best 512 blocks
 *                  (no position outside them can beat all of these), ties to the smaller position. The source layer
 *                  also publishes the row's 2048 candidate blocks as a bitmap; the last of a group's 4 rows merges
 *                  them into one block list with a 4-bit row mask, which the consumer layers score.
 *
 * relu(x) = (x + |x|) / 2: sum_h w |x| takes one FFMA per accumulator, the linear part (sum_h w q_h) . k is 8 more
 * WGMMA columns (two E4M3 pieces per row). FP4 codes times a power of two are exact in E4M3 as long as the 4
 * exponents of a key differ by at most 11 (at most 5 in served DeepSeek-V4.1-Flash keys); a block 12 or more below the
 * largest counts as 2^-12 of it with its codes +-0.5 as 0, far below one rounding step of the scores.
 *
 * Built with DSV41_INDEXER_DECODE_SPLIT6 for 6 rows per request: every request is then two groups of 4 rows.
 */
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cstdint>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace sglang::dsv41_indexer_decode_sm90 {

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
#define DSV41_IDX_UNROLL _Pragma("unroll")
// Where group g finds its ROWS rows in q, w, pos, req, page_table and out; everything else counts groups and their
// rows.
//   default  4 rows per request: group g is request g
//   DSV41_INDEXER_DECODE_SPLIT6  6 rows per request: every request is two groups, rows 0-3 (even g) and rows 2-5
//            (odd g). Each key is read and scored once per group and rows 2 and 3 are selected twice, with the same
//            result. The scratch and the published tensors are laid out per group, 8 rows per request.
#ifdef DSV41_INDEXER_DECODE_SPLIT6
#define ROW0(T, g) ((T)(((g) >> 1) * 6 + ((g) & 1) * 2))
#define ROW_OF(r) (ROW0(int, (r) / ROWS) + (r) % ROWS)
#else
#define ROW0(T, g) (T) g* ROWS
#define ROW_OF(r) r
#endif

constexpr int ROWS = 4, HEADS = 32, DIM = 128, TOPK = 512, TOPB = 2048, BLOCK = 8;
constexpr int PS = 64,
              PAGE_BYTES =
                  PS * 68;  // keys per tile / index-K page, bytes of a page: 64 x 64 FP4 payload, 64 x 4 exponents
constexpr int NCOL = ROWS * HEADS + 8, NACC = NCOL / 2;
constexpr int QT_BYTES = NCOL * DIM;       // query tile
constexpr int QS_BYTES = QT_BYTES + 1024;  // + weights [4, 32] f32, piece scales [4, 2] f32
constexpr int WGS = 3,
              STAGES = 24;  // STAGES must be an even multiple of WGS: a slot always belongs to the same warpgroup
constexpr int NT_SCORE = (WGS + 1) * 128;
constexpr u32 ID_MASK = 0xFFFFFF;  // candidate list entry: index-K page * 8 + block of the page | row mask << 24
constexpr int UCAP = ROWS * TOPB;  // entries of a request's candidate list
constexpr int MAXG = 64;
static_assert(QT_BYTES % 1024 == 0 && STAGES % (2 * WGS) == 0, "layout");

struct Meta {     // one per request
  int len[ROWS];  // visible keys of every row, in tile coordinates
  int n[ROWS];    // visible positions of every row
  int tiles;      // tiles to score (0: every row takes all its positions)
  int mx;         // max of n
  u32 done;       // rows that have published their candidates
  int entries;    // block maxima per row: blocks of the longest row, or entries of the candidate list
  int pad[4];
};
static_assert(sizeof(Meta) == 64, "");

// ------------------------------------------------------------------------------------------------ ptx helpers
SGL_DEVICE u32 saddr(const void* p) {
  return (u32)__cvta_generic_to_shared(p);
}
SGL_DEVICE void mb_init(u32 b, u32 n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n) : "memory");
}
SGL_DEVICE void mb_expect(u32 b, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(bytes) : "memory");
}
SGL_DEVICE void mb_wait(u32 b, u32 parity) {
  asm volatile(
      "{\n .reg .pred p;\nW_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n" ::"r"(b),
      "r"(parity)
      : "memory");
}
SGL_DEVICE void
mb_arrive_l0(u32 b, u32 lane) {  // lane 0 only; the predicate stays inside the asm so that the block is not split
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, %1, 0;\n @p mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" ::"r"(b),
               "r"(lane)
               : "memory");
}
SGL_DEVICE void bulk_load(u32 dst, const void* src, u32 bytes, u32 bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"((u64)src),
               "r"(bytes),
               "r"(bar)
               : "memory");
}
// The kernels of a call overlap: score starts while prep runs, select on SMs that score has left; each waits for its
// predecessor before it reads.
SGL_DEVICE void pdl_open() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
SGL_DEVICE void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
SGL_DEVICE u32 prmt(u32 a, u32 b, u32 c) {
  u32 r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}
SGL_DEVICE u32 and_or(u32 a, u32 m, u32 o) {
  u32 r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(m), "r"(o));
  return r;
}
SGL_DEVICE u32 f2e4m3x2(float lo, float hi) {
  u16 r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
SGL_DEVICE u32 pack_e4m3(float a, float b, float c, float d) {
  return f2e4m3x2(a, b) | (f2e4m3x2(c, d) << 16);
}
SGL_DEVICE float bf_lo(u32 v) {
  return __uint_as_float(v << 16);
}
SGL_DEVICE float bf_hi(u32 v) {
  return __uint_as_float(v & 0xffff0000u);
}
SGL_DEVICE uint4 ld16(u32 a) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
SGL_DEVICE uint2 ld8(u32 a) {
  uint2 v;
  asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}

// 64 keys (E4M3 in registers) x 136 query columns (shared memory) x 32 K
SGL_DEVICE void wgmma_k32(float (&d)[NACC], const u32 (&a)[4], u32 desc_lo, int accumulate) {
  asm volatile(
      "{\n .reg .pred p;\n .reg .b64 db;\n setp.ne.b32 p, %73, 0;\n mov.b64 db, {%72, %74};\n"
      "wgmma.mma_async.sync.aligned.m64n136k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, "
      "%35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, "
      "%57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67}, {%68, %69, %70, %71}, db, p, 1, 1;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23]),
        "+f"(d[24]),
        "+f"(d[25]),
        "+f"(d[26]),
        "+f"(d[27]),
        "+f"(d[28]),
        "+f"(d[29]),
        "+f"(d[30]),
        "+f"(d[31]),
        "+f"(d[32]),
        "+f"(d[33]),
        "+f"(d[34]),
        "+f"(d[35]),
        "+f"(d[36]),
        "+f"(d[37]),
        "+f"(d[38]),
        "+f"(d[39]),
        "+f"(d[40]),
        "+f"(d[41]),
        "+f"(d[42]),
        "+f"(d[43]),
        "+f"(d[44]),
        "+f"(d[45]),
        "+f"(d[46]),
        "+f"(d[47]),
        "+f"(d[48]),
        "+f"(d[49]),
        "+f"(d[50]),
        "+f"(d[51]),
        "+f"(d[52]),
        "+f"(d[53]),
        "+f"(d[54]),
        "+f"(d[55]),
        "+f"(d[56]),
        "+f"(d[57]),
        "+f"(d[58]),
        "+f"(d[59]),
        "+f"(d[60]),
        "+f"(d[61]),
        "+f"(d[62]),
        "+f"(d[63]),
        "+f"(d[64]),
        "+f"(d[65]),
        "+f"(d[66]),
        "+f"(d[67])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(desc_lo), "r"(accumulate), "n"((1u << 30) | 64u));
}
SGL_DEVICE void fence_acc(float (&d)[NACC]) {
  DSV41_IDX_UNROLL for (int i = 0; i < NACC; ++i) asm volatile("" : "+f"(d[i])::"memory");
}

SGL_DEVICE u32 scan32(u32 s) {  // inclusive, over the lanes of a warp
  DSV41_IDX_UNROLL for (int o = 1; o < 32; o <<= 1) {
    const u32 y = __shfl_up_sync(0xffffffffu, s, o);
    if ((int)(threadIdx.x & 31) >= o) s += y;
  }
  return s;
}

// 8 FP4 codes (low nibble first) -> 8 E4M3 bytes; lo / hi: E4M3 magnitudes of the codes 0..3 / 4..7
SGL_DEVICE void widen(u32 c, u32 lo, u32 hi, u32& x, u32& y) {
  const u32 t = c << 4, m = c & 0x77777777u;
  x = and_or(prmt(c, t, 0x1504), 0x80808080u, prmt(lo, hi, m));  // sign of nibble i to bit 7 of byte i
  y = and_or(prmt(c, t, 0x3726), 0x80808080u, prmt(lo, hi, m >> 16));
}

// ------------------------------------------------------------------------------------------------ 1. prep
// K order inside the tile: step s, lane-of-quad t, half g, byte b holds dim 32 t + 8 s + 4 g + b, so the 32 codes one
// thread has of a key share one exponent.
enum Mode { FULL = 0, SOURCE = 1, CONSUME = 2 };

constexpr int NT_PREP = 512;
__global__ __launch_bounds__(NT_PREP) void prep_kernel(
    const u32* __restrict__ q,
    const u16* __restrict__ w,
    const long long* __restrict__ pos,
    int ratio,
    int mode,
    const int* __restrict__ pub_n,
    u8* __restrict__ qtile,
    Meta* __restrict__ meta) {
  __shared__ float part[16][32][4];
  const int g = blockIdx.x, tid = threadIdx.x;
  pdl_open();
  u8* tile = qtile + (size_t)g * QS_BYTES;
  const u32* qg = q + ROW0(size_t, g) * HEADS * (DIM / 2);
  const u16* wg = w + ROW0(int, g) * HEADS;
  if (tid == 0) {
    Meta m;
    int mx = 0;
    DSV41_IDX_UNROLL for (int i = 0; i < ROWS; ++i) {
      m.n[i] = m.len[i] = (int)((pos[ROW0(int, g) + i] + 1) / ratio);
      mx = max(mx, m.n[i]);
    }
    int keys = mx;
    if (mode == CONSUME) {  // tile coordinates of the candidate list: its last block is the newest one, and rows differ
                            // by less than a block
      const int nu = pub_n[g], shift = BLOCK * (nu - 1) - (mx - 1) / BLOCK * BLOCK;
      DSV41_IDX_UNROLL for (int i = 0; i < ROWS; ++i) m.len[i] += shift;
      keys = nu * BLOCK;
    }
    m.tiles = mx > TOPK ? (keys + PS - 1) / PS : 0;
    m.mx = mx;
    m.done = 0;
    m.entries = (keys + BLOCK - 1) / BLOCK;
    DSV41_IDX_UNROLL for (int i = 0; i < 4; ++i) m.pad[i] = 0;
    meta[g] = m;
  }
  {  // four threads per query vector, one per K step
    const int c = tid >> 2, s4 = tid & 3;
    u32 v[4][4], mx = 0;
    DSV41_IDX_UNROLL for (int t = 0; t < 4; ++t) {
      const uint4 x = *(const uint4*)(qg + c * 64 + 16 * t + 4 * s4);
      v[t][0] = x.x;
      v[t][1] = x.y;
      v[t][2] = x.z;
      v[t][3] = x.w;
    }
    DSV41_IDX_UNROLL for (int t = 0; t < 4; ++t) DSV41_IDX_UNROLL for (int i = 0; i < 4; ++i) mx =
        max(mx, max(v[t][i] & 0x7fffu, (v[t][i] >> 16) & 0x7fffu));
    mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    int e = (int)(mx >> 7);  // biased exponent of the largest element: it goes to [2^7, 2^8)
    e = e < 8 ? 8 : (e > 240 ? 240 : e);
    const float up = __uint_as_float((u32)(127 + 7 + 127 - e) << 23),
                down = __uint_as_float((u32)(e - 8) << 23);  // down includes the 1/2 of relu
    DSV41_IDX_UNROLL for (int gh = 0; gh < 2; ++gh) {
      u32 o[4];
      DSV41_IDX_UNROLL for (int t = 0; t < 4; ++t) {
        const u32 a = v[t][2 * gh], b = v[t][2 * gh + 1];
        o[t] = pack_e4m3(bf_lo(a) * up, bf_hi(a) * up, bf_lo(b) * up, bf_hi(b) * up);
      }
      *(uint4*)(tile + c * DIM + (((2 * s4 + gh) ^ (c & 7)) << 4)) = make_uint4(o[0], o[1], o[2], o[3]);
    }
    if (s4 == 0) ((float*)(tile + QT_BYTES))[c] = bf_lo(wg[c]) * down;
  }
  {  // linear part of row r: sum_h w q_h; four warps per row take 8 heads each, lane l holds dims 4 l .. 4 l + 3
    const int wp = tid >> 5, r = wp >> 2, l = tid & 31;
    float a[4] = {0.f, 0.f, 0.f, 0.f};
    DSV41_IDX_UNROLL for (int i = 0; i < 8; ++i) {
      const int h = wp * 8 + i;
      const float wi = bf_lo(wg[h]);
      const uint2 x = *((const uint2*)(qg + h * 64) + l);
      a[0] = fmaf(wi, bf_lo(x.x), a[0]);
      a[1] = fmaf(wi, bf_hi(x.x), a[1]);
      a[2] = fmaf(wi, bf_lo(x.y), a[2]);
      a[3] = fmaf(wi, bf_hi(x.y), a[3]);
    }
    *(float4*)part[wp][l] = make_float4(a[0], a[1], a[2], a[3]);
    __syncthreads();
    if (wp & 3) return;
    DSV41_IDX_UNROLL for (int k = 1; k < 4; ++k) {
      const float4 x = *(const float4*)part[wp + k][l];
      a[0] += x.x;
      a[1] += x.y;
      a[2] += x.z;
      a[3] += x.w;
    }
    const int t = l >> 3, s4 = (l >> 1) & 3, gh = l & 1;
    DSV41_IDX_UNROLL for (int p = 0; p < 2; ++p) {
      float m = fmaxf(fmaxf(fabsf(a[0]), fabsf(a[1])), fmaxf(fabsf(a[2]), fabsf(a[3])));
      DSV41_IDX_UNROLL for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
      const bool ok = m > 1e-30f;
      const float sc = ok ? m * (1.f / 448.f) : 0.f, inv = ok ? 448.f / m : 0.f;
      u32 packed = 0;
      DSV41_IDX_UNROLL for (int j = 0; j < 4; ++j) {
        const __nv_fp8_e4m3 f(a[j] * inv);
        a[j] = fmaf(-sc, float(f), a[j]);
        packed |= (u32)f.__x << (8 * j);
      }
      const int n = ROWS * HEADS + 2 * r + p;
      ((u32*)(tile + n * DIM + (((2 * s4 + gh) ^ (n & 7)) << 4)))[t] = packed;
      if (l == 0) ((float*)(tile + QT_BYTES))[ROWS * HEADS + 2 * r + p] = 0.5f * sc;
    }
  }
}

// ------------------------------------------------------------------------------------------------ 2. score
struct Seg {
  int g, j0, j1, p0;
};  // request, tiles [j0, j1) of this CTA, request tile of j0
struct ScoreSmem {
  u8 q[2][QS_BYTES];
  u8 ring[STAGES][PAGE_BYTES];
  u8 rows[STAGES][8];  // consume: which rows have a block as candidate, per block of the tile
  u64 q_full[2], q_empty[2], full[STAGES], empty[STAGES];
  int nseg;
  Seg seg[MAXG];
};

struct ScoreArgs {
  const u8* qtile;
  const Meta* meta;
  const u8* table;
  const int* page_table;
  const u32* ids;  // [groups, UCAP] candidate list (consume) or null
  float* scores;   // [rows, stride]
  float* bmax;     // [rows, stride / 8]
  long long pt_cols, stride;
  int groups;
};

// Three loader warps with 4 tiles each per round. The ring holds two rounds, so a slot is always filled by the same
// lane.
constexpr int LW = 3, LR = 4 * LW;
static_assert(STAGES % LR == 0, "a ring slot must stay with one loader warp");
SGL_DEVICE void loader(const ScoreArgs& a, ScoreSmem& sm, const int warp, const int lane) {
  const u32 q0 = saddr(sm.q), ring = saddr(sm.ring), full = saddr(sm.full), empty = saddr(sm.empty),
            qf = saddr(sm.q_full), qe = saddr(sm.q_empty);
  const int nseg = sm.nseg, b = lane & 7;
  for (int s = 0; s < nseg; ++s) {
    const Seg sg = sm.seg[s];
    if (warp == 0 && lane == 0) {
      const u32 x = s & 1;
      if (s >= 2) mb_wait(qe + 8 * x, ((s >> 1) & 1) ^ 1);
      mb_expect(qf + 8 * x, QT_BYTES + 544);
      bulk_load(q0 + x * QS_BYTES, a.qtile + (size_t)sg.g * QS_BYTES, QT_BYTES + 544, qf + 8 * x);
    }
    const int* pt = a.page_table + ROW0(long long, sg.g) * a.pt_cols;
    const int p0 = sg.p0 - sg.j0, at = 4 * warp + (lane >> 3);
    if (a.ids ==
        nullptr) {  // whole pages: lane 8 i + b issues tile i of round b, so page ids are read once per 8 rounds
      for (int m0 = sg.j0 / LR * LR; m0 < sg.j1; m0 += 8 * LR) {
        const int j = m0 + b * LR + at, slot = j % STAGES;
        const bool tile = j >= sg.j0 && j < sg.j1;
        const int page = tile ? pt[p0 + j] : 0;
        DSV41_IDX_UNROLL for (int r = 0; r < 8; ++r) {
          if (b == r && tile) {
            const u32 bar = full + 8 * slot;
            if (j >= STAGES) mb_wait(empty + 8 * slot, ((j / STAGES) & 1) ^ 1);
            mb_expect(bar, PAGE_BYTES);
            bulk_load(ring + slot * PAGE_BYTES, a.table + (long long)page * PAGE_BYTES, PAGE_BYTES, bar);
          }
          __syncwarp();
        }
      }
      continue;
    }
    const u32* ids = a.ids + (size_t)sg.g * UCAP;
    const int nu = a.meta[sg.g].entries;
    auto entry_of = [&](int j) -> u32 {  // candidate blocks: lanes 8 i .. 8 i + 7 hold the 8 blocks of tile i; ~0: none
      const int u = (p0 + j) * 8 + b;
      return j >= sg.j0 && j < sg.j1 && u < nu ? ids[u] : ~0u;
    };
    int m = sg.j0 / LR * LR;
    u32 next = entry_of(m + at);
    for (; m < sg.j1; m += LR) {
      const u32 entry = next, id = entry & ID_MASK;
      next = entry_of(m + LR + at);  // one round ahead
      const int j = m + at, slot = j % STAGES;
      const bool tile = j >= sg.j0 && j < sg.j1, have = entry != ~0u;
      const u32 bar = full + 8 * slot, dst = ring + slot * PAGE_BYTES;
      const u32 first = __shfl_sync(0xffffffffu, id, lane & 24);
      const u32 hv = __ballot_sync(0xffffffffu, have) >> (lane & 24) & 0xff;
      const bool whole = (__ballot_sync(0xffffffffu, have && (first & 7) == 0 && id == first + b) >> (lane & 24) &
                          0xff) == 0xff;  // one whole page
      if (tile && b == 0 && j >= STAGES) mb_wait(empty + 8 * slot, ((j / STAGES) & 1) ^ 1);
      __syncwarp();
      if (tile) sm.rows[slot][b] = have ? (u8)(entry >> 24) : 0;
      __syncwarp();
      // after the row masks: the arrival releases them to the scorers
      if (tile && b == 0) mb_expect(bar, __popc(hv) * 544);
      const u8* src = a.table + (size_t)(id >> 3) * PAGE_BYTES;
      if (whole) {
        if (b == 0) bulk_load(dst, src, PAGE_BYTES, bar);
      } else if (have) {
        bulk_load(dst + b * 512, src + (id & 7) * 512, 512, bar);
        bulk_load(dst + PS * 64 + b * 32, src + PS * 64 + (id & 7) * 32, 32, bar);
      }
      __syncwarp();
    }
  }
}

SGL_DEVICE u32 max_u16x2(u32 a, u32 b) {
  u32 r;
  asm("max.u16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
SGL_DEVICE void st8(float* p, float x, float y) {
  asm volatile("st.global.v2.f32 [%0], {%1, %2};" ::"l"(p), "f"(x), "f"(y) : "memory");
}

struct Keys {
  u32 a[4][4];  // E4M3 codes of this thread's two keys
  u32 info;  // exponent fields of their scales (bits 0-7, 16-23), bit 15: the block is a candidate of this thread's row
};
struct Lane {          // constants of a thread
  u32 key, exp, rows;  // shared-memory addresses in ring slot 0: this thread's first key, its exponents, the row mask
                       // of its block
  u32 own, row, lane;  // byte selector of this thread's exponents, bit of this thread's row, lane
  u32 full;            // barriers: full[STAGES], then empty[STAGES]
};
SGL_DEVICE void keep(u32& x) {
  x = __shfl_xor_sync(0xffffffffu, x, 0);
}  // opaque to ptxas, which otherwise recomputes these from the thread id in every tile

struct Slot {
  u32 bar, parity;
};  // ring position: byte offset of the barrier, parity of the wrap
SGL_DEVICE void advance(Slot& s) {
  s.bar += WGS * 8;
  if (s.bar >= STAGES * 8) {
    s.bar -= STAGES * 8;
    s.parity ^= 1;
  }
}

SGL_DEVICE void take(const Lane& c, const Slot& s, const bool masked, Keys& k) {
  mb_wait(c.full + s.bar, s.parity);
  const u32 mem = s.bar * (PAGE_BYTES / 8);
  const uint4 k0 = ld16(c.key + mem), k1 = ld16(c.key + mem + 64);
  const uint2 ex = ld8(c.exp + mem);
  u32 member = 0x8000u;
  if (masked) {
    u32 r;
    asm volatile("ld.shared.u8 %0, [%1];" : "=r"(r) : "r"(c.rows + s.bar));
    member = r & c.row ? 0x8000u : 0;
  }
  // Lane 0 frees the slot for the warp: all slot reads above are issued before this arrive in the same converged warp,
  // and the slot is refilled only after all 4 warps arrive and the loader issues a new bulk copy.
  mb_arrive_l0(c.full + s.bar + STAGES * 8, c.lane);
  // both keys at once in 16-bit halves: largest exponent of a key, then the distance of this thread's block to it
  const u32 x = max_u16x2(ex.x & 0x00ff00ffu, (ex.x >> 8) & 0x00ff00ffu),
            y = max_u16x2(ex.y & 0x00ff00ffu, (ex.y >> 8) & 0x00ff00ffu);
  const u32 mx = max_u16x2(prmt(x, y, 0x5410), prmt(x, y, 0x7632));
  // code 1.0 of the largest block becomes 2^6; a block 2^12 or more below it counts as 2^-12 of it, codes +-0.5 as 0
  // (real keys: at most 2^5 below)
  // each half is biased by 256 so that it stays positive and cannot borrow from the other key's half
  const u32 f = max_u16x2(0x010c010cu + (prmt(ex.x, ex.y, c.own) & 0x00ff00ffu) - mx, 0x01000100u),
            f0 = (f & 0xffffu) - 256, f1 = (f >> 16) - 256;
  const u32 lo0 = f0 * 0x08080800u + 0x0C080000u, hi0 = f0 * 0x08080808u + 0x1C181410u;
  const u32 lo1 = f1 * 0x08080800u + 0x0C080000u, hi1 = f1 * 0x08080808u + 0x1C181410u;
  k.info = (max_u16x2(mx, 0x00060006u) - 0x00060006u) | member;
  widen(k0.x, lo0, hi0, k.a[0][0], k.a[0][2]);
  widen(k1.x, lo1, hi1, k.a[0][1], k.a[0][3]);
  widen(k0.y, lo0, hi0, k.a[1][0], k.a[1][2]);
  widen(k1.y, lo1, hi1, k.a[1][1], k.a[1][3]);
  widen(k0.z, lo0, hi0, k.a[2][0], k.a[2][2]);
  widen(k1.z, lo1, hi1, k.a[2][1], k.a[2][3]);
  widen(k0.w, lo0, hi0, k.a[3][0], k.a[3][2]);
  widen(k1.w, lo1, hi1, k.a[3][1], k.a[3][3]);
}

SGL_DEVICE void scorer(const ScoreArgs& a, ScoreSmem& sm, const int wg, const int lane) {
  const int warp = (threadIdx.x >> 5) & 3, l4 = lane >> 2, t = lane & 3;
  const int key0 = 16 * warp + 2 * l4;  // this thread's keys: key0 and key0 + 1
  const u32 q0 = saddr(sm.q), ring = saddr(sm.ring), qf = saddr(sm.q_full), qe = saddr(sm.q_empty);
  Lane c = {
      ring + key0 * 64 + t * 16,
      ring + PS * 64 + key0 * 4,
      saddr(sm.rows) + 2 * warp + (l4 >> 2),
      (u32)(t | (4 + t) << 8),
      1u << t,
      (u32)lane,
      saddr(sm.full)};
  keep(c.key);
  keep(c.exp);
  keep(c.rows);
  keep(c.own);
  keep(c.row);
  keep(c.lane);
  keep(c.full);
  const bool masked = a.ids != nullptr;
  const int nseg = sm.nseg;
  for (int s = 0; s < nseg; ++s) {
    const Seg sg = sm.seg[s];
    const u32 qb = s & 1;
    const int j = sg.j0 + (wg + WGS - sg.j0 % WGS) % WGS;  // first tile of this warpgroup
    mb_wait(qf + 8 * qb, (s >> 1) & 1);
    if (j < sg.j1) {
      float w[ROWS][8], sx0, sx1;
      {
        const u32 ws = q0 + qb * QS_BYTES + QT_BYTES;
        DSV41_IDX_UNROLL for (int r = 0; r < ROWS; ++r) DSV41_IDX_UNROLL for (int i = 0; i < 4; ++i) {
          const uint2 v = ld8(ws + (r * HEADS + 8 * i + 2 * t) * 4);
          w[r][2 * i] = __uint_as_float(v.x);
          w[r][2 * i + 1] = __uint_as_float(v.y);
        }
        const uint2 v = ld8(ws + (ROWS * HEADS + 2 * t) * 4);
        sx0 = __uint_as_float(v.x);
        sx1 = __uint_as_float(v.y);
      }
      const u32 desc = (((q0 + qb * QS_BYTES) & 0x3FFFF) >> 4) | (1u << 16);
      const Meta& mt = a.meta[sg.g];
      const int len = mt.len[t] - key0, tail = min(min(mt.len[0], mt.len[1]), min(mt.len[2], mt.len[3])) - PS;
      int k = (sg.p0 + (j - sg.j0)) * PS;  // first key of the tile
      const int last =
          (sg.p0 + (sg.j1 - sg.j0)) * PS - WGS * PS;  // tiles from here on have no successor in this warpgroup
      u32 out = (u32)(sg.g * ROWS + t) * (u32)a.stride + key0;  // [256 rows, 2^20 + 512] words fit
      u32 omax = (u32)(sg.g * ROWS + t) * (u32)(a.stride / BLOCK) + 2 * warp + (l4 >> 2);
      Slot at = {(u32)(j % STAGES) * 8, (u32)(j / STAGES) & 1};
      Keys x, y;
      take(c, at, masked, x);
      // One tile: WGMMA, meanwhile the next tile is widened, then the epilogue. No WGMMA is in flight across a branch
      // back.
      auto tile = [&](const Keys& now, Keys& next) {
        float acc[NACC];
        fence_acc(acc);
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        DSV41_IDX_UNROLL for (int i = 0; i < 4; ++i) wgmma_k32(acc, now.a[i], desc + 2 * i, i);
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        fence_acc(acc);
        if (k < last) {
          advance(at);
          take(c, at, masked, next);
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        fence_acc(acc);
        // acc[4 c + 2 x + e]: key x of this thread, column 8 c + 2 t + e; columns 32 r + h are heads, 128 + 2 r + p the
        // pieces of row r
        float v[ROWS][2];
        DSV41_IDX_UNROLL for (int i = 0; i < 4; ++i) DSV41_IDX_UNROLL for (int e = 0; e < 2; ++e)
            DSV41_IDX_UNROLL for (int r = 0; r < ROWS; ++r) DSV41_IDX_UNROLL for (int z = 0; z < 2; ++z) {
          const float u = fabsf(acc[(4 * r + i) * 4 + 2 * z + e]);
          v[r][z] = i + e == 0 ? u * w[r][0] : fmaf(u, w[r][2 * i + e], v[r][z]);
        }
        // sum over the quad's heads, lane t keeps row t
        const bool b1 = c.lane & 2, b0 = c.lane & 1;
        float z[2][2], l[2];
        DSV41_IDX_UNROLL for (int r = 0; r < 2; ++r) DSV41_IDX_UNROLL for (int i = 0; i < 2; ++i) {
          const float mine = b1 ? v[2 + r][i] : v[r][i], other = b1 ? v[r][i] : v[2 + r][i];
          z[r][i] = mine + __shfl_xor_sync(0xffffffffu, other, 2);
        }
        DSV41_IDX_UNROLL for (int i = 0; i < 2; ++i) {
          const float mine = b0 ? z[1][i] : z[0][i], other = b0 ? z[0][i] : z[1][i];
          l[i] = fmaf(acc[64 + 2 * i], sx0, fmaf(acc[65 + 2 * i], sx1, mine)) + __shfl_xor_sync(0xffffffffu, other, 1);
        }
        l[0] *= __uint_as_float(now.info << 23);
        l[1] *= __uint_as_float(now.info >> 16 << 23);
        if (k > tail) {  // positions the row does not see
          if (k >= len) l[0] = -INFINITY;
          if (k + 1 >= len) l[1] = -INFINITY;
        }
        st8(a.scores + (out + k), l[0], l[1]);
        float m = fmaxf(l[0], l[1]);
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 8));
        if ((c.lane & 12) == 0)
          a.bmax[omax + (k >> 3)] = now.info & 0x8000u ? m : -INFINITY;  // not a candidate of this row: out
        k += WGS * PS;
      };
      while (true) {
        tile(x, y);
        if (k >= last + WGS * PS) break;
        tile(y, x);
        if (k >= last + WGS * PS) break;
      }
    }
    __syncwarp();
    mb_arrive_l0(qe + 8 * qb, lane);
  }
}

__global__ __launch_bounds__(NT_SCORE, 1) void score_kernel(const ScoreArgs a) {
  extern __shared__ __align__(1024) u8 smem_raw[];
  ScoreSmem& sm = *(ScoreSmem*)smem_raw;
  const int tid = threadIdx.x, lane = tid & 31, G = a.groups;
  if (tid == 0) {
    for (int i = 0; i < 2; ++i) {
      mb_init(saddr(&sm.q_full[i]), 1);
      mb_init(saddr(&sm.q_empty[i]), WGS * 4);
    }
    for (int i = 0; i < STAGES; ++i) {
      mb_init(saddr(&sm.full[i]), 1);
      mb_init(saddr(&sm.empty[i]), 4);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // the bulk copies complete on these barriers
  }
  pdl_open();
  pdl_wait();
  if (tid < 32) {  // tiles before each request -> this CTA's part of every request
    const int own[2] = {lane < G ? a.meta[lane].tiles : 0, lane + 32 < G ? a.meta[lane + 32].tiles : 0};
    int end[2];
    DSV41_IDX_UNROLL for (int h = 0; h < 2; ++h) end[h] = scan32(own[h]);
    end[1] += __shfl_sync(0xffffffffu, end[0], 31);
    const long long P = __shfl_sync(0xffffffffu, end[1], 31);
    const int lo = (int)(P * blockIdx.x / gridDim.x), hi = (int)(P * (blockIdx.x + 1) / gridDim.x);
    int n = 0;
    DSV41_IDX_UNROLL for (int h = 0; h < 2; ++h) {
      const int first = end[h] - own[h], x = max(lo, first), y = min(hi, end[h]);
      const u32 m = __ballot_sync(0xffffffffu, x < y);
      if (x < y) sm.seg[n + __popc(m & ((1u << lane) - 1))] = {lane + 32 * h, x - lo, y - lo, x - first};
      n += __popc(m);
    }
    if (lane == 0) sm.nseg = n;
  }
  __syncthreads();
  if (tid >= WGS * 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;");
    if (tid < WGS * 128 + LW * 32) loader(a, sm, (tid >> 5) & 3, lane);
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 160;");
    scorer(a, sm, tid >> 7, lane);
  }
}

// ------------------------------------------------------------------------------------------------ 3. select
constexpr int NW = 32, NBIN = 2048, LCAP = 256, MAXW = 4352, ROUND = 2;
SGL_DEVICE u32 key_of(float v) {
  const u32 u = __float_as_uint(v + 0.f);
  return u ^ ((u32)((int)u >> 31) | 0x80000000u);
}  // same order as the floats

struct Cut {
  int bin, need, cnt;
};  // entries of better bins are taken, `need` of the `cnt` entries of this bin too
struct SelSmem {
  u32 bits[2][MAXW];  // taken entries of the two cuts
  u32 hist[NBIN + 2];
  u32 list[TOPK], sel[TOPK];
  u32 lk[2][LCAP], li[2][LCAP], ln[2];
  Cut cut[2];
  float red[NW][2];
  u32 sum[NW];
  u32 last;
};

template <int NT>
SGL_DEVICE u32 exscan(SelSmem& sm, const u32 v, u32& total) {  // sum over the threads before this one
  const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
  const u32 s = scan32(v);
  if (lane == 31) sm.sum[wp] = s;
  __syncthreads();
  const u32 x = lane < NT / 32 ? sm.sum[lane] : 0, y = scan32(x);
  total = __shfl_sync(0xffffffffu, y, 31);
  const u32 before = __shfl_sync(0xffffffffu, y - x, wp);
  __syncthreads();
  return before + s - v;
}

struct Src {
  const float* v;   // scores (list) or block maxima
  const u32* list;  // blocks of v to look at, or null: v itself
  int n;            // entries
  SGL_DEVICE const float* unit(int j) const {
    return v + (list ? (long long)list[j] * BLOCK : (long long)j * BLOCK);
  }
  SGL_DEVICE float at(int i) const {
    return unit(i >> 3)[i & 7];
  }
};
struct Bins {  // even value steps over the range of the first round, everything outside in the end bins; 0 = best
  float hi, inv;
  SGL_DEVICE int operator()(float x) const {
    return min(max((int)((hi - x) * inv), 0), NBIN - 1);
  }
};

// More than LCAP entries share the bin of a cut (many ties, or a very uneven distribution): radix selection over (key,
// position), 4 bits at a time.
template <int NT>
__device__ __noinline__ void pick_slow(SelSmem& sm, const Src& src, const int c, const int skip, const Bins bin) {
  const int tid = threadIdx.x, cb = sm.cut[c].bin;
  int need = sm.cut[c].need;
  u32 pk = 0, pi = 0;  // key / inverted-position digits fixed so far
  for (int d = 15; d >= 0; --d) {
    __syncthreads();
    if (tid < 16) sm.hist[tid] = 0;
    __syncthreads();
    const int sh = (d & 7) * 4;
    for (int i = tid; i < src.n; i += NT) {  // digit d of the entries that still tie with the prefix
      const float x = src.at(i);
      if (!(x > -INFINITY) || i == skip || bin(x) != cb) continue;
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
  for (int i = tid; i < src.n; i += NT) {  // take everything down to entry (pk, ~pi)
    const float x = src.at(i);
    if (!(x > -INFINITY) || i == skip || bin(x) != cb) continue;
    const u32 k = key_of(x);
    if (k > pk || (k == pk && ~(u32)i >= pi)) atomicOr(&sm.bits[c][i >> 5], 1u << (i & 31));
  }
  __syncthreads();
}

// Marks the best need0 entries in bits[0] and, with CUTS = 2, the best need1 entries other than `skip` in bits[1]. Ties
// go to the smaller position. A thread takes 8 consecutive entries (one byte of the bitmaps) per unit, ROUND units at a
// time.
template <int NT, int CUTS>
__device__ __noinline__ void pick(SelSmem& sm, const Src src, const int need0, const int need1, const int skip) {
  const int tid = threadIdx.x, lane = tid & 31, nj = (src.n + 7) >> 3;
  float v[ROUND][8];
  int b[ROUND][8];
  Bins bin;
  auto load = [&](int j0) {
    DSV41_IDX_UNROLL for (int q = 0; q < ROUND; ++q) {
      const int j = j0 + q * NT;
      if (j - lane >= nj) {  // nothing for the whole warp
        DSV41_IDX_UNROLL for (int e = 0; e < 8; ++e) v[q][e] = -INFINITY;
        continue;
      }
      float4 x = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY), y = x;
      if (j < nj) {
        const float4* s = (const float4*)src.unit(j);
        x = s[0];
        y = s[1];
      }
      v[q][0] = x.x;
      v[q][1] = x.y;
      v[q][2] = x.z;
      v[q][3] = x.w;
      v[q][4] = y.x;
      v[q][5] = y.y;
      v[q][6] = y.z;
      v[q][7] = y.w;
      const int left = src.n - j * 8;
      if (left < 8) DSV41_IDX_UNROLL for (int e = 0; e < 8; ++e) if (e >= left) v[q][e] = -INFINITY;
    }
  };
  auto bins = [&](int j0) {
    DSV41_IDX_UNROLL for (int q = 0; q < ROUND; ++q) if (j0 - lane + q * NT < nj)
        DSV41_IDX_UNROLL for (int e = 0; e < 8; ++e) b[q][e] = v[q][e] > -INFINITY ? bin(v[q][e]) : NBIN + 1;
  };
  DSV41_IDX_UNROLL for (int i = 0; i < NBIN / NT; ++i) sm.hist[tid + i * NT] = 0;
  if (tid == 0) DSV41_IDX_UNROLL for (int c = 0; c < 2; ++c) {
      sm.cut[c] = {NBIN, 0, 0};
      sm.ln[c] = 0;
    }
  load(tid);
  float lo = INFINITY, hi = -INFINITY;
  DSV41_IDX_UNROLL for (int q = 0; q < ROUND; ++q) DSV41_IDX_UNROLL for (int e = 0; e < 8; ++e) {
    const float x = v[q][e];
    hi = fmaxf(hi, x);
    lo = fminf(lo, x > -INFINITY ? x : INFINITY);
  }
  auto range = [&]() {
    DSV41_IDX_UNROLL for (int o = 16; o > 0; o >>= 1) {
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
    DSV41_IDX_UNROLL for (int q = 0; q < ROUND; ++q) if (j + q * NT < nj) DSV41_IDX_UNROLL for (int e = 0; e < 8; ++e)
        atomicAdd(&sm.hist[b[q][e]], 1u);
  }
  __syncthreads();
  constexpr int PER = NBIN / NT;
  int sbin = NBIN;
  if (CUTS == 2) {
    const float x = src.at(skip);
    if (x > -INFINITY) sbin = bin(x);
  }
  u32 part = 0, tot;
  DSV41_IDX_UNROLL for (int i = 0; i < PER; ++i) part += sm.hist[tid * PER + i];
  const u32 before = exscan<NT>(sm, part, tot);
  DSV41_IDX_UNROLL for (int c = 0; c < CUTS; ++c) {
    const int need = c ? need1 : need0;
    int cum = (int)before - (c && sbin < tid * PER);
    DSV41_IDX_UNROLL for (int i = 0; i < PER; ++i) {
      const int x = tid * PER + i, h = (int)sm.hist[x] - (c && x == sbin);
      if (cum < need && need <= cum + h) sm.cut[c] = {x, need - cum, h};
      cum += h;
    }
  }
  __syncthreads();
  const Cut cut[2] = {sm.cut[0], sm.cut[1]};
  const bool again = nj > ROUND * NT;
  for (int j0 = tid; j0 < nj; j0 += ROUND * NT) {
    if (again) {
      load(j0);
      bins(j0);
    }
    DSV41_IDX_UNROLL for (int q = 0; q < ROUND; ++q) {
      const int j = j0 + q * NT;
      if (j >= nj) break;
      u32 same[2] = {0, 0};
      DSV41_IDX_UNROLL for (int c = 0; c < CUTS; ++c) {
        u32 lt = 0, le = 0;
        DSV41_IDX_UNROLL for (int e = 7; e >= 0; --e) {
          const int d = b[q][e] - cut[c].bin;
          lt = __funnelshift_l((u32)d, lt, 1);
          le = __funnelshift_l((u32)(d - 1), le, 1);
        }
        if (c && j == skip >> 3) {
          lt &= ~(1u << (skip & 7));
          le &= ~(1u << (skip & 7));
        }
        ((u8*)sm.bits[c])[j] = (u8)lt;
        if (cut[c].cnt <= LCAP) same[c] = lt ^ le;
      }
      for (u32 m = same[0] | same[1] << 8; m; m &= m - 1) {
        const int f = __ffs(m) - 1, c = f >> 3, i = j * 8 + (f & 7);
        const u32 s = atomicAdd(&sm.ln[c], 1u);
        sm.lk[c][s] = key_of(src.at(i));
        sm.li[c][s] = i;
      }
    }
  }
  if (tid < 32) ((u8*)sm.bits[0])[nj + tid] = 0;  // the last word is read whole
  __syncthreads();
  for (int c = 0; c < CUTS; ++c) {
    const Cut x = cut[c];
    if (x.cnt > LCAP) {
      pick_slow<NT>(sm, src, c, c ? skip : -1, bin);
      continue;
    }
    if (tid < x.cnt) {
      const u32 k = sm.lk[c][tid], i = sm.li[c][tid];
      int rank = 0;
      for (int s = 0; s < x.cnt; ++s) {
        const u32 ks = sm.lk[c][s];
        rank += ks > k || (ks == k && sm.li[c][s] < i);
      }
      if (rank < x.need) atomicOr(&sm.bits[c][i >> 5], 1u << (i & 31));
    }
  }
  __syncthreads();
}

template <int NT>
__device__ __noinline__ int
compact(SelSmem& sm, const int n, u32* list) {  // positions of the set bits of bits[0], ascending
  const u8* by = (const u8*)sm.bits[0];
  const int bytes = (n + 7) >> 3, per = (bytes + NT - 1) / NT, b0 = threadIdx.x * per, b1 = min(bytes, b0 + per);
  u32 c = 0, tot;
  for (int b = b0; b < b1; ++b)
    c += __popc(by[b]);
  u32 at = exscan<NT>(sm, c, tot);
  for (int b = b0; b < b1; ++b) {
    const u32 m = by[b];
    DSV41_IDX_UNROLL for (int e = 0; e < 8; ++e) {
      if (m >> e & 1) list[at] = b * 8 + e;
      at += m >> e & 1;
    }
  }
  __syncthreads();
  return (int)tot;
}

struct SelArgs {
  const float* scores;
  const float* bmax;
  long long stride;
  const long long* req;
  const int* req_to_token;
  long long r2t_cols;
  const int* page_table;
  long long pt_cols;
  int* out;
  Meta* meta;
  u32* ids;      // [groups, UCAP] candidate list: written by the source call, read by the consumers
  int* pub_n;    // [groups] entries of the candidate list, [groups] max of n
  u8* pub_bits;  // [rows, bit_bytes]
  long long bit_bytes;
  int ratio;
};

template <int MODE, int NT>  // NT 1024: one CTA per SM, 512: two
__global__ __launch_bounds__(NT) void select_kernel(const SelArgs a) {
  extern __shared__ __align__(1024) u8 smem_raw[];
  SelSmem& sm = *(SelSmem*)smem_raw;
  const int tid = threadIdx.x, row = blockIdx.x, g = row / ROWS;
  pdl_wait();
  const Meta& mt = a.meta[g];
  const int n = mt.n[row % ROWS], nb = (n + BLOCK - 1) / BLOCK;
  const int* pt = a.page_table + ROW0(size_t, g) * a.pt_cols;
  int* out = a.out + (size_t)ROW_OF(row) * TOPK;
  u32* ids = a.ids + (size_t)g * UCAP;
  if (n <= TOPK) {  // every position
    if (tid < TOPK)
      out[tid] = tid < n ? a.req_to_token[a.req[ROW_OF(row)] * a.r2t_cols + (long long)tid * a.ratio] / a.ratio : -1;
  } else {
    Src src = {a.bmax + (size_t)row * (a.stride / BLOCK), nullptr, MODE == CONSUME ? mt.entries : nb};
    if (MODE == SOURCE && nb > TOPB)
      pick<NT, 2>(sm, src, TOPK, TOPB - 1, nb - 1);
    else
      pick<NT, 1>(sm, src, TOPK, 0, 0);
    const int nl = compact<NT>(sm, src.n, sm.list);
    src = {a.scores + (size_t)row * a.stride, sm.list, nl * BLOCK};
    pick<NT, 1>(sm, src, TOPK, 0, 0);
    const int np = compact<NT>(sm, src.n, sm.sel);
    if (tid < TOPK) {
      int slot = -1;
      if (tid < np) {
        const u32 u = sm.sel[tid], b = sm.list[u >> 3];
        slot = (int)(MODE == CONSUME ? ids[b] & ID_MASK : (u32)pt[b >> 3] * 8 + (b & 7)) * BLOCK + (u & 7);
      }
      out[tid] = slot;
    }
  }
  if (MODE != SOURCE) return;
  // Publish the candidates: all blocks, or the best ones and the newest; one byte per page. Rows of a request differ by
  // at most one page.
  __syncthreads();
  const int pages = (mt.mx + PS - 1) / PS;
  u8* pb = a.pub_bits + (size_t)g * ROWS * a.bit_bytes;
  for (int i = tid; i < ((pages + 3) & ~3); i += NT) {
    const int left = nb - 8 * i;
    u32 b = left >= 8 ? 0xffu : left > 0 ? (1u << left) - 1 : 0u;
    if (nb > TOPB && left > 0) b = ((const u8*)sm.bits[1])[i] | (left <= 8 ? 1u << (left - 1) : 0u);
    pb[(row % ROWS) * a.bit_bytes + i] = (u8)b;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) sm.last = atomicAdd(&a.meta[g].done, 1u);
  __syncthreads();
  if (sm.last != ROWS - 1) return;
  // the last row of the request merges the four bitmaps into one block list
  __threadfence();
  // four pages (one word of every bitmap, zero past the end) at a time; the first KEEP words of a thread stay in
  // registers for the second pass
  constexpr int KEEP = 2;
  const int words = (pages + 3) >> 2, per = (words + NT - 1) / NT, w0 = tid * per, w1 = min(words, w0 + per);
  struct Word {
    u32 x[ROWS];
    uint4 page;
  } kept[KEEP];
  auto read = [&](int w, Word& o) {
    DSV41_IDX_UNROLL for (int r = 0; r < ROWS; ++r) o.x[r] = *(volatile const u32*)(pb + r * a.bit_bytes + 4 * w);
    o.page = *(const uint4*)(pt + 4 * w);
  };
  DSV41_IDX_UNROLL for (int i = 0; i < KEEP; ++i) if (w0 + i < w1) read(w0 + i, kept[i]);
  u32 c = 0, tot;
  auto count = [&](const Word& o) { c += __popc(o.x[0] | o.x[1] | o.x[2] | o.x[3]); };
  DSV41_IDX_UNROLL for (int i = 0; i < KEEP; ++i) if (w0 + i < w1) count(kept[i]);
  for (int w = w0 + KEEP; w < w1; ++w) {
    Word o;
    read(w, o);
    count(o);
  }
  u32 o = exscan<NT>(sm, c, tot);
  auto emit = [&](const Word& v) {
    const u32 page[4] = {v.page.x, v.page.y, v.page.z, v.page.w};
    DSV41_IDX_UNROLL for (int q = 0; q < 4; ++q) {
      u32 m = 0;
      DSV41_IDX_UNROLL for (int r = 0; r < ROWS; ++r) m |= (v.x[r] >> (8 * q) & 0xffu) << (8 * r);
      for (int e = 0; e < 8; ++e) {
        const u32 y = m >> e, who = (y & 1) | (y >> 7 & 2) | (y >> 14 & 4) | (y >> 21 & 8);
        if (who) ids[o++] = (page[q] * 8 + e) | who << 24;
      }
    }
  };
  DSV41_IDX_UNROLL for (int i = 0; i < KEEP; ++i) if (w0 + i < w1) emit(kept[i]);
  for (int w = w0 + KEEP; w < w1; ++w) {
    Word v;
    read(w, v);
    emit(v);
  }
  if (tid == 0) {
    a.pub_n[g] = tot;
    a.pub_n[gridDim.x / ROWS + g] = mt.mx;
  }
}

// ------------------------------------------------------------------------------------------------ launch
template <int MODE, int NT>
inline void launch_select(int rows, DLDevice device, const SelArgs& a) {
  host::runtime::set_max_dynamic_smem_per_device<select_kernel<MODE, NT>>(device, sizeof(SelSmem));
  host::LaunchKernel(dim3(rows), dim3(NT), device, sizeof(SelSmem)).enable_pdl(true)(select_kernel<MODE, NT>, a);
}

/**
 * \brief One index layer of a verify step for the rows of at most MAXG groups.
 * \tparam kMode FULL (ratio-2 full top-k), SOURCE (top-k and published candidates) or CONSUME (top-k among them)
 * \param group_rows rows of the groups: the rows of q, or 8 per request of 6 rows with DSV41_INDEXER_DECODE_SPLIT6
 * \param num_ctas CTAs of the persistent score kernel; select runs two CTAs per SM above this many rows
 * \param q [rows, 32, 128] bf16 index queries; w [rows, 32] bf16 head weights; req, pos [rows] int64
 * \param table [pages, 64 * 68] uint8 index-K pages of the layer; page_table [rows, pages per row] int32
 * \param scores, bmax fp32 scratch of [group_rows, stride] scores and [group_rows, stride / 8] block maxima
 * \param ids, pub_n, pub_bits candidates the SOURCE call writes and the CONSUME calls read; not given for FULL
 * \param out [rows, 512] int32 selected index-K slots in position order, -1 padded
 */
template <Mode kMode>
void run(
    int64_t group_rows,
    int64_t ratio,
    int64_t num_ctas,
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView req,
    tvm::ffi::TensorView pos,
    tvm::ffi::TensorView req_to_token,
    tvm::ffi::TensorView table,
    tvm::ffi::TensorView page_table,
    tvm::ffi::TensorView qtile,
    tvm::ffi::TensorView meta,
    tvm::ffi::TensorView scores,
    tvm::ffi::TensorView bmax,
    int64_t stride,
    tvm::ffi::Optional<tvm::ffi::TensorView> ids,
    tvm::ffi::Optional<tvm::ffi::TensorView> pub_n,
    tvm::ffi::Optional<tvm::ffi::TensorView> pub_bits,
    tvm::ffi::TensorView out) {
  using namespace host;
  auto rows = SymbolicSize{"rows"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  TensorMatcher({rows, HEADS, DIM})  // q
      .with_dtype<bf16_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(q);
  TensorMatcher({rows, HEADS})  // w
      .with_dtype<bf16_t>()
      .with_device(device_)
      .verify(w);
  TensorMatcher({rows})  // req, pos
      .with_dtype<int64_t>()
      .with_device(device_)
      .verify(req)
      .verify(pos);
  TensorMatcher({-1, -1})  // req_to_token
      .with_dtype<int32_t>()
      .with_device(device_)
      .verify(req_to_token);
  TensorMatcher({-1, PAGE_BYTES})  // table
      .with_dtype<uint8_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(table);
  TensorMatcher({rows, -1})  // page_table; only SOURCE reads it 16 bytes at a time, checked below
      .with_dtype<int32_t>()
      .with_device(device_)
      .verify(page_table);
  TensorMatcher({-1})  // qtile
      .with_dtype<uint8_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(qtile);
  TensorMatcher({-1})  // meta
      .with_dtype<uint8_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(meta);
  TensorMatcher({-1})  // scores
      .with_dtype<fp32_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(scores);
  TensorMatcher({-1})  // bmax
      .with_dtype<fp32_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(bmax);
  TensorMatcher({rows, TOPK})  // out
      .with_dtype<int32_t>()
      .with_device(device_)
      .verify(out);
  const int G = static_cast<int>(group_rows / ROWS);
  CHECK_HOST(group_rows % ROWS == 0 && G > 0 && G <= MAXG) << "unsupported group rows " << group_rows;
  CHECK_HOST(stride % PS == 0 && scores.size(0) >= group_rows * stride) << "score scratch too small";
  CHECK_HOST(bmax.size(0) >= group_rows * stride / BLOCK) << "block maximum scratch too small";
  CHECK_HOST(qtile.size(0) >= G * QS_BYTES && meta.size(0) >= G * static_cast<int64_t>(sizeof(Meta)))
      << "query tile or metadata scratch too small";
  CHECK_HOST(
      kMode != SOURCE || (page_table.size(1) % 4 == 0 && page_table.stride(0) % 4 == 0 &&
                          reinterpret_cast<uintptr_t>(page_table.data_ptr()) % 16 == 0))
      << "SOURCE page_table rows must be 16-byte aligned";
  const bool has_pub = kMode != FULL;
  CHECK_HOST(ids.has_value() == has_pub && pub_n.has_value() == has_pub && pub_bits.has_value() == has_pub)
      << "the candidates are given for SOURCE and CONSUME only";
  u32* ids_ptr = nullptr;
  int* pub_n_ptr = nullptr;
  u8* bits_ptr = nullptr;
  int64_t bit_bytes = 0;
  if constexpr (kMode != FULL) {
    TensorMatcher({G, UCAP})  // ids
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(ids.value());
    TensorMatcher({2, G})  // pub_n
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(pub_n.value());
    TensorMatcher({group_rows, -1})  // pub_bits
        .with_dtype<uint8_t>()
        .with_device(device_)
        .ensure_alignment(4)
        .verify(pub_bits.value());
    ids_ptr = static_cast<u32*>(ids.value().data_ptr());
    pub_n_ptr = static_cast<int*>(pub_n.value().data_ptr());
    bits_ptr = static_cast<u8*>(pub_bits.value().data_ptr());
    bit_bytes = pub_bits.value().size(1);
  }
  const DLDevice device = device_.unwrap();
  const int nrows = static_cast<int>(group_rows), ctas = static_cast<int>(num_ctas);
  auto* qtile_ptr = static_cast<u8*>(qtile.data_ptr());
  auto* meta_ptr = static_cast<Meta*>(meta.data_ptr());
  LaunchKernel(dim3(G), dim3(NT_PREP), device)(
      prep_kernel,
      static_cast<const u32*>(q.data_ptr()),
      static_cast<const u16*>(w.data_ptr()),
      static_cast<const long long*>(pos.data_ptr()),
      static_cast<int>(ratio),
      static_cast<int>(kMode),
      static_cast<const int*>(pub_n_ptr),
      qtile_ptr,
      meta_ptr);
  const ScoreArgs s = {
      qtile_ptr,
      meta_ptr,
      static_cast<const u8*>(table.data_ptr()),
      static_cast<const int*>(page_table.data_ptr()),
      kMode == CONSUME ? ids_ptr : nullptr,
      static_cast<float*>(scores.data_ptr()),
      static_cast<float*>(bmax.data_ptr()),
      page_table.stride(0),
      stride,
      G};
  runtime::set_max_dynamic_smem_per_device<score_kernel>(device, sizeof(ScoreSmem));
  LaunchKernel(dim3(ctas), dim3(NT_SCORE), device, sizeof(ScoreSmem)).enable_pdl(true)(score_kernel, s);
  const SelArgs a = {
      static_cast<const float*>(scores.data_ptr()),
      static_cast<const float*>(bmax.data_ptr()),
      stride,
      static_cast<const long long*>(req.data_ptr()),
      static_cast<const int*>(req_to_token.data_ptr()),
      req_to_token.stride(0),
      static_cast<const int*>(page_table.data_ptr()),
      page_table.stride(0),
      static_cast<int*>(out.data_ptr()),
      meta_ptr,
      ids_ptr,
      pub_n_ptr,
      bits_ptr,
      bit_bytes,
      static_cast<int>(ratio)};
  if (nrows > ctas) {
    launch_select<kMode, 512>(nrows, device, a);
  } else {
    launch_select<kMode, 1024>(nrows, device, a);
  }
}

#undef ROW0
#undef ROW_OF
#undef DSV41_IDX_UNROLL

}  // namespace sglang::dsv41_indexer_decode_sm90
