// SPDX-License-Identifier: Apache-2.0
//
// Routed mixture-of-experts layer for SM90: MXFP4 weights, per-row E4M3 activations, clamped SwiGLU.
//
// clang-format off
// Parts derived from humming-kernels 0.1.18 (https://github.com/vllm-project/humming, Apache-2.0), modified:
//   datatype/dequant_fused.cuh, fused_dequant_for_mxfp4 -> lut_of, fp4_to_e4m3 (FP4 x 2^offset -> E4M3 with two
//                                                          prmt tables)
//   mma/wgmma.cuh                                       -> Mma (weights in registers, token rows in shared memory)
//   utils/ptx/{barrier,shared,wgmma}.cuh                -> the ptx helpers
//   kernel/humming_ws.cuh                               -> the split into a loading thread and computing warpgroups
//                                                          around a ring
//
// Expert-parallel variant for one rank of an EP4 group: the gather and the combine are fused into the expert kernels,
// and the gather runs while the experts compute.
//   moe_route   (first kernel, no PDL) sends the ids of this rank's rows to every rank, then counts the ids of all
//               rows, sets the transfer order and the slot, tile and expert tables; ep[1] = ep[0] + 1.
//   moe_comm    own rows -> E4M3 (448 / amax, cvt.rn.satfinite), in the K-permuted 16-byte chunk order, + fp32 amax,
//               into the symmetric gathered buffer of the ranks hosting one of the row's experts; then a per-row
//               flag = epoch on every rank.
//   moe_stream  the expert kernel; its quantiser warps
//               - first copy the gathered rows to their local slots as they arrive (+ slot -> (owner, staging row)
//                 per padded row, ymap), and an up item waits until all rows of its tile part are in place (rdy);
//               - the full tiles interleave down items with up items (Ctl::lag), so that the stores to the other
//                 ranks spread over the launch;
//               - the down epilogue's 16-byte stores of each slot row (bf16, natural channel order: the stage undoes
//                 the down-row permutation of prepare_prefill_weights()) go to the OWNER rank's symmetric
//                 staging[local row][k] over NVLink.
//   moe_sum     after the stream grids, CTA 0 tells every rank this rank's partials are complete; each CTA waits for
//               all 4, then sum_k w[m,k] * staging[row][k] in fixed k order. CTA 0 ends the epoch (ep[0] = ep[1]).
// Flags hold the call number and count from it to 1023 calls past it (a wrapping difference), so the call counter
// may wrap.
// Single-rank structure the variant starts from:
// Kernels of a call: moe_route -> moe_quant_scatter -> moe_stream (one, three or four launches) -> moe_combine. Small
// batches run moe_stream<32> only; large ones run moe_stream<32> for the experts with at most 32 rows and
// moe_stream<256> (full tiles, above MOE_FULL_M rows) then moe_stream<128> for the others at the same time, then
// moe_stream<32> again for the rest of the first group. All modules read the same stored weights. Work is split along
// weight rows and token tiles only, never along K, so there are no partial sums and the result is bitwise repeatable.
//
// Compile-time parameters: MOE_EXPERTS (local experts, <= 512), MOE_TOPK, MOE_HIDDEN (multiple of 512, <= 16384),
// MOE_INTER (multiple of 256), MOE_CLAMP, MOE_FULL_M (rows above which full tiles get their own launch), and the form:
// MOE_TILE token rows x MOE_ROWS weight rows of a CTA:
//   32 x 512   for few rows per expert, where reading the weights is the limit.
//   32 x 256   the same for a few token rows in all, where the number of work items is the limit.
//   128 x 256  clusters of two CTAs per item. For many rows per expert, where unpacking, WGMMA and L2 reads are the
//              limit.
//   256 x 128  clusters of two CTAs that share all token rows of a full tile, each with its own 128 weight rows
//              (one 64-row block per warpgroup).
// The local ids of one token row have to be distinct, and a call has at most 32768 token rows (ranks have 16 bits).
// clang-format on

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long i64;
#define INL __device__ __forceinline__
#define UNROLL _Pragma("unroll")

constexpr int E = MOE_EXPERTS, TOPK = MOE_TOPK, H = MOE_HIDDEN, I = MOE_INTER;
constexpr float CLAMP = MOE_CLAMP;
constexpr int BR = 512;         // weight rows per stored block
constexpr int NMAX = MOE_TILE;  // token rows of a CTA
constexpr bool SHARE =
    NMAX == 256;  // full tiles: both CTAs of a cluster take all 256 token rows, each its own weight rows
constexpr int CL = NMAX > 32 ? 2 : 1;                     // CTAs per item
constexpr int PARTS = SHARE ? 1 : CL, TL = NMAX * PARTS;  // parts per token tile, token rows per tile
constexpr int FT = 256;         // rows of a full tile (clusters: route and scatter put them in a list of their own)
constexpr int ROWS = MOE_ROWS;  // weight rows of a CTA
constexpr int IR = ROWS * CL, PIECES = BR / IR;  // weight rows per item, items per stored block
constexpr int UP_W = 2 * I / IR, DN_W = H / IR;  // items per token tile
constexpr int UP_K = H / 128, DN_K = I / 128;    // K chunks per item
constexpr u32 BLK =
    BR * 64 + BR * 2;  // bytes of a stored block (BR rows x 128 K): FP4 codes, then 4-bit exponent offsets
constexpr u32 WBLK =
    ROWS * 64 +
    (ROWS < 256 ? 512 : ROWS * 2);  // bytes of the part a CTA loads (offsets: a word holds 4 blocks of 64 rows)
constexpr int WGS = 2, MB = ROWS / 64 / WGS;  // math warpgroups, 64-row WGMMA blocks per warpgroup
constexpr int SMALL =
    NMAX == 32 ? 0 : 32;   // clusters: experts with at most this many rows go to a second list, for the 32-row kernel
constexpr int QSTEP = 16;  // token rows a warp quantises at a time
constexpr int STG = 8;     // blocks a warp transposes at a time
constexpr int AMXW = STG * 16;  // floats per warp of the up epilogue's amax exchange (one per token row)
constexpr int VT = H / 16;      // threads that work on one token row
constexpr int MR = MOE_MAXM;    // gathered rows per call
constexpr int GRP = MOE_GRP, HEADS = MOE_HEADS,
              LAG = MOE_LAG;  // full list: tiles per group, single first tiles, see moe_route
static_assert(VT % 32 == 0 && 3 * VT <= 1024 && MR <= 8192, "row kernels");
static_assert(E <= 512 && H % 512 == 0 && H <= 16384 && 2 * I % BR == 0, "unsupported shape");
static_assert(NMAX == 32 || NMAX == 128 || NMAX == 256, "tile");
static_assert(ROWS == 256 || (ROWS == 512 && CL == 1) || (ROWS == 128 && SHARE), "rows");

struct Entry {  // one token tile (the fields describe its expert)
  u32 pad_off;  // first padded row of this expert
  u32 y_off;    // first compact slot row of this expert
  u16 expert;
  u16 cnt;    // local slots of this expert
  u16 first;  // first tile of this expert
  u16 q;      // tiles of this expert
  float res_up, res_dn;
  u32 pad[2];
};
static_assert(sizeof(Entry) == 32, "");
struct Ctl {
  u32 tiles, claim, q_claim, finished[4];  // finished: CTAs of the moe_stream launches (first list only)
  u32 lag;      // the down items of a tile are claimed this many tiles behind its up items (tiles: all up items first)
  u32 s_claim;  // moe_stream: next batch of gathered rows to copy to their slots (first list only)
  u32 c_done;   // moe_comm: CTAs that are done (first list only)
  u32 pad[22];
  struct Part {
    u32 done, quant;
  } part[1];  // finished warpgroup epilogues of its up items, quantised rows of its activation
};

// ------------------------------------------------------------------------------------------------ ptx helpers
INL u32 saddr(const void* p) {
  return (u32)__cvta_generic_to_shared(p);
}
INL void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
INL void pdl_launch() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
INL void mb_init(u64* b, u32 n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(saddr(b)), "r"(n) : "memory");
}
INL void mb_expect(u64* b, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(saddr(b)), "r"(bytes) : "memory");
}
INL void mb_arrive(u64* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(saddr(b)) : "memory");
}
INL void mb_wait(u64* b, u32 parity) {
  asm volatile(
      "{\n .reg .pred p;\n waitLoop:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @p bra done;\n bra "
      "waitLoop;\n done:\n}\n" ::"r"(saddr(b)),
      "r"(parity)
      : "memory");
}
INL void bulk_load(void* dst, const void* src, u32 bytes, u64* b) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(saddr(dst)),
      "l"((u64)src),
      "r"(bytes),
      "r"(saddr(b))
      : "memory");
}
INL u32 cluster_rank() {
  u32 r;
  asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
INL u32 peer_addr(const void* p, u32 cta) {
  u32 r;
  asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(saddr(p)), "r"(cta));
  return r;
}
// Arrivals of thread 0 only. The predicate stays inside the asm: a branch here would split the block in which ptxas
// overlaps unpacking and WGMMA.
INL void mb_arrive_t0(u64* b, u32 t) {
  asm volatile(
      "{\n .reg .pred p;\n setp.eq.u32 p, %1, 0;\n @p mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" ::"r"(saddr(b)),
      "r"(t)
      : "memory");
}
INL void mb_arrive_peer_t0(u64* b, u32 cta, u32 t) {
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, %1, 0;\n @p mbarrier.arrive.shared::cluster.b64 _, [%0];\n}\n" ::"r"(
                   peer_addr(b, cta)),
               "r"(t)
               : "memory");
}
INL void send_peer(u32* dst, u32 v, u64* b, u32 cta) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [%0], %1, [%2];" ::"r"(peer_addr(dst, cta)),
               "r"(v),
               "r"(peer_addr(b, cta))
               : "memory");
}
INL void bulk_load_both(void* dst, const void* src, u32 bytes, u64* b) {  // into both CTAs of the cluster
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], "
      "%4;" ::"r"(saddr(dst)),
      "l"((u64)src),
      "r"(bytes),
      "r"(saddr(b)),
      "h"((u16)3)
      : "memory");
}
INL void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release;\nbarrier.cluster.wait.acquire;" ::: "memory");
}
INL void bar_wg(int id) {
  asm volatile("bar.sync %0, 128;" ::"r"(id) : "memory");
}
INL void bar_cta() {
  asm volatile("bar.sync 3, 256;" ::: "memory");
}  // the two math warpgroups
INL void fence_gpu() {
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
}
INL void fence_sys() {
  asm volatile("fence.acq_rel.sys;" ::: "memory");
}
INL i64 ld_acquire_sys(const i64* p) {
  i64 v;
  asm volatile("ld.acquire.sys.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
INL void st_flag_sys(i64* p, i64 v) {
  asm volatile("st.relaxed.sys.global.b64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
// Flags hold 64-bit call numbers, 0 = never set; flags of calls before e wait.
INL void wait_flag(const i64* f, i64 e) {
  long long c = 0;
  while (ld_acquire_sys(f) < e) {
    if (++c > (1LL << 31)) asm volatile("trap;");
    if (c > 64) __nanosleep(64);
  }
}
INL u32 f2e4m3x2(float lo, float hi) {
  u16 r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
INL u32 pack_e4m3(float a, float b, float c, float d) {
  return f2e4m3x2(a, b) | (f2e4m3x2(c, d) << 16);
}
INL u32 pack_bf16(float lo, float hi) {
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
INL float ex2(float a) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}
INL float rcp(float a) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}
INL float tanh_ap(float a) {
  float r;
  asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}
// clamped SwiGLU of one element, sigmoid via tanh: g * sigmoid(g) = h * (1 + tanh(h)), h = g / 2
INL float swiglu(float u, float g) {
  u = fminf(fmaxf(u, -CLAMP), CLAMP);
  const float h = 0.5f * fminf(g, CLAMP);
  return u * fmaf(h, tanh_ap(h), h);
}
// 16-byte global store (as plain C++ the compiler loses the alignment of these addresses and splits it into four)
INL void st16(void* p, const uint4& v) {
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
INL float bf_lo(u32 v) {
  return __uint_as_float(v << 16);
}
INL float bf_hi(u32 v) {
  return __uint_as_float(v & 0xffff0000u);
}

INL u32 prmt(u32 a, u32 b, u32 c) {
  u32 r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}
INL u32 and_or(u32 a, u32 m, u32 o) {
  u32 r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(m), "r"(o));
  return r;
}
// 8 FP4 codes (magnitudes at nibble c, signs of codes 0..3 at nibbles 0,2,4,6 and of codes 4..7 at nibbles 1,3,5,7)
// times 2^off -> 8 E4M3 K is permuted inside every 128 chunk (lane j of a warp holds scale group j), so one (lo, hi)
// pair serves all 32 codes a thread has of a row.
struct Lut {
  u32 lo, hi;
};
INL Lut lut_of(u32 off) {
  return {off * 0x08080800u + 0x0C080000u, off * 0x08080808u + 0x1C181410u};
}
INL void fp4_to_e4m3(u32 qb, const Lut& l, u32& x, u32& y) {
  const u32 lo = l.lo, hi = l.hi, sel = qb & 0x77777777u;
  x = and_or(qb << 4, 0x80808080u, prmt(lo, hi, sel));
  y = and_or(qb, 0x80808080u, prmt(lo, hi, sel >> 16));
}

// 64 weight rows (registers) x N token rows (shared memory) x 32 K, accumulating
// clang-format off
template <int N>
struct Mma;
// Operand numbers, 16 at a time: the N / 2 accumulators, then the 4 weight registers and the descriptor.
#define R8 "%0, %1, %2, %3, %4, %5, %6, %7"
#define R16 R8 ", %8, %9, %10, %11, %12, %13, %14, %15"
#define R32 R16 ", %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
#define R48 R32 ", %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47"
#define R64 R48 ", %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
#define R80 R64 ", %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79"
#define R96 R80 ", %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95"
#define R112 R96 ", %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111"
#define R128 R112 ", %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127"
#define D8(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), \
              "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), "+f"(d[i + 7])
#define D16(i) D8(i), D8(i + 8)
#define D32(i) D16(i), D16(i + 16)
#define D48(i) D32(i), D16(i + 32)
#define D64(i) D32(i), D32(i + 32)
#define D80(i) D64(i), D16(i + 64)
#define D96(i) D64(i), D32(i + 64)
#define D112(i) D64(i), D48(i + 64)
#define D128(i) D64(i), D64(i + 64)
#define MMA(N, REGS, ACC, IN)                                                                       \
  template <>                                                                                       \
  struct Mma<N> {                                                                                   \
    INL static void fma(u64 desc, const u32 (&a)[4], float (&d)[N / 2]) {                           \
      asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k32.f32.e4m3.e4m3 {" REGS "}, " IN ", 1, 1, 1;" \
                   : ACC(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));               \
    }                                                                                               \
  };
MMA(16, R8, D8, "{%8, %9, %10, %11}, %12")
MMA(32, R16, D16, "{%16, %17, %18, %19}, %20")
MMA(64, R32, D32, "{%32, %33, %34, %35}, %36")
MMA(96, R48, D48, "{%48, %49, %50, %51}, %52")
MMA(128, R64, D64, "{%64, %65, %66, %67}, %68")
MMA(160, R80, D80, "{%80, %81, %82, %83}, %84")
MMA(192, R96, D96, "{%96, %97, %98, %99}, %100")
MMA(224, R112, D112, "{%112, %113, %114, %115}, %116")
MMA(256, R128, D128, "{%128, %129, %130, %131}, %132")
#undef MMA
// clang-format on

// byte offset of the 16-byte word `col16` of token row r in a 128-byte-swizzled [N, 128] E4M3 chunk
INL u32 swz(u32 r, u32 col16) {
  return r * 128 + ((col16 ^ (r & 7)) << 4);
}

// ------------------------------------------------------------------------------------------------ 1. routing
// An expert's slots are cut into tiles of TL rows; only its last tile is shorter. A tile of up to NMAX rows is one
// part, a longer one (only with clusters) is cut into two parts of equal padded size. Parts are numbered tile * CL +
// part. Clusters (route and scatter of the 128-row form): an expert with more than SMALL rows first gives full tiles of
// FT rows to a list of their own (the 256-row form, no padding), its remainder is one tile of the second list.
INL u32 tiles_of(u32 n) {
  return (n + TL - 1) / TL;
}
constexpr u32 TAILF = 128;  // a remainder of more than TAILF rows also goes to the full list, as one tile padded to 32
                            // rows (fewer: CLUSTER)
// on: the batch is long enough for the full list (MOE_FULL_M rows); with fewer rows the extra launch costs more than it
// saves
INL u32 full_tiles(u32 n, bool on) {
  return NMAX == 128 && on && n > SMALL ? n / FT + (n % FT > TAILF) : 0;
}
INL u32 full_rows(u32 n, bool on) {
  return min(n, full_tiles(n, on) * FT);
}  // rows of the expert in the full list
INL u32 full_n(u32 left) {
  return left >= FT ? FT : (left + 31) & ~31u;
}  // padded rows of a full-list tile (the last one may be shorter)
INL u32 part_rows(
    bool small,
    u32 left) {  // padded rows per part of a tile; small: expert of at most SMALL rows, left = rows from this tile on
  if (NMAX == 32 || small) return left <= 16 ? 16 : 32;
  if (SHARE) return full_n(left);
  const u32 n = left <= NMAX ? left : left < TL ? (left + 1) / 2 : NMAX;
  return n <= 64 ? 64 : n <= 96 ? 96 : 128;
}
INL u32 padded(u32 n, bool on) {
  if (!n) return 0;
  const u32 q = full_tiles(n, on), m = n - full_rows(n, on);
  if (!m) return q ? (q - 1) * FT + full_n(n - (q - 1) * FT) : 0;  // the last full-list tile may be a padded remainder
  const u32 f = q * FT;
  const u32 full = (tiles_of(m) - 1) * TL, left = m - full;
  return f + full + part_rows(n <= SMALL, left) * (left > NMAX ? CL : 1);
}

// Flags of the call counter: ep[0] last finished call (stable while a call runs), ep[EP_ROWS] / ep[EP_ROUTE] = this
// call: the row order / all tables of moe_route are written.
constexpr int EP_ROWS = 2, EP_ROUTE = 3, EP_CNT = 4;
// Routing words of all MR rows, each written by its rank; behind them RFL flags per rank, one per CTA of its moe_route.
constexpr int RFL = 16;
constexpr u32 DMS = 24, RMASK = (1u << DMS) - 1;  // rowp: global row | ranks that get it << DMS
constexpr u32 NONE = ~0u;
// slot[]: where a row goes for one of its experts: row in the tile part | padded rows / 16 | first padded row / 16
// (NONE: not local). The moe_stream launches of a call are compiled for different tiles, so moe_route, which cuts the
// tiles, does all the arithmetic.
constexpr u32 D_R = 8, D_N = 5;
// Transfer order: the first rows of all ranks, then the second ones, ... Position of row i of rank o (ranks start at
// rows 0, a1, a2, a3 of M).
INL u32 order_pos(const u32 i, const u32 o, const u32 a1, const u32 a2, const u32 a3, const u32 M) {
  return min(a1, i + (o > 0)) + min(a2 - a1, i + (o > 1)) + min(a3 - a2, i + (o > 2)) + min(M - a3, i);
}
INL u32
slot_dst(const u32 cnt, const u32 f, const u32 pad_off, const u32 rank) {  // f: rows of the expert in the full list
  u32 base, r, N;
  if (rank < f) {
    N = full_n(f - rank / FT * FT);
    base = pad_off + rank / FT * FT;
    r = rank % FT;
  } else {  // with a remainder, all full-list tiles are complete: it starts at f
    const u32 rk = rank - f, k = rk / TL, in = rk % TL;
    N = part_rows(cnt <= SMALL, cnt - f - k * TL);
    const u32 part = in >= N;
    base = pad_off + f + k * TL + part * N;
    r = in - part * N;
  }
  return r | N / 16 << D_R | base / 16 << (D_R + D_N);
}
INL u32 owner_of(u32 m, u32 a1, u32 a2, u32 a3) {
  return (m >= a1) + (m >= a2) + (m >= a3);
}

// First kernel of the call: reads the ids of all gathered rows only. The transfer order: every rank sends its rows with
// an expert of at most SMALL rows (counted over all ranks) first, then the others: the lists of short experts are then
// complete after about a quarter of the transfer. rowp[order_pos(i, o)] = global row | ranks that get it << DMS of the
// i-th row that rank o sends. The slots of an expert are numbered in this order, so its first tiles are complete early
// too (numbering them in any other order costs 2 % of the layer at 8,192 rows). CTA 0 writes the order and the tables,
// the others (if any) number the slots: slot[position * TOPK + k] = destination, see slot_dst. Full list: first one
// tile of each of the HEADS largest experts (their first tiles are the first complete ones), then the other tiles in
// groups of up to GRP tiles of an expert (an entry describes its group). All ranks compute the order from the same ids;
// nothing waits for more than single rows, so different ids (garbage) only give garbage.
extern "C" __global__ __launch_bounds__(1024, 1) void moe_route(
    const int* ids,  // of this rank's rows
    u64* rt0,
    u64* rt1,
    u64* rt2,
    u64* rt3,
    int me,
    int M,
    int lo,
    const float2* res,
    Ctl* ctl,
    Entry* ent,
    Ctl* ctl_s,
    Entry* ent_s,
    Ctl* ctl_f,
    Entry* ent_f,
    u32* slot,
    i64* ep,
    u32* rowp,
    u32* rdy,
    int nrdy,
    u32 a1,
    u32 a2,
    u32 a3) {
  constexpr int NT = 1024, B = 4;
  __shared__ u64 pk[MR];  // ids of a row, 9 bits each (511: none) | ranks that host one of them << 54
  __shared__ u32 all[4 * E + 1], cnt[E], rows[E], q2[E], off[E], fu[E];
  __shared__ u32 bits[MR / 8],
      pre[MR / 8];  // per 32 rows of a rank: the ones with a short expert; how many there are before them
  __shared__ u16 os[MR];
  static_assert(4 * E < 511, "packed ids");
  const int t = threadIdx.x, n = M * TOPK, cta = blockIdx.x;
  const bool on = M > MOE_FULL_M;
  if (t <= 4 * E) all[t] = 0;
  if (t < E) cnt[t] = 0;
  const u32 m0 = a1, m1 = a2 - a1, m2 = a3 - a2, m3 = M - a3, mx = max(max(m0, m1), max(m2, m3));  // rows of the ranks
  const int mw = (mx + 31) / 32;  // warps of rows per rank
  auto start = [&](u32 o) { return o == 0 ? 0u : o == 1 ? a1 : o == 2 ? a2 : a3; };
  auto rows_of = [&](u32 o) { return o == 0 ? m0 : o == 1 ? m1 : o == 2 ? m2 : m3; };
  // This rank's routing words to every rank, then the CTA's flag. All ranks run the same number of CTAs (set by M), and
  // a rank without rows sets its flags too. A call ends on every rank's done flag, so no word is overwritten before
  // every rank has read it.
  u64* const rt[4] = {rt0, rt1, rt2, rt3};
  const i64 call = __ldcg(ep) + 1;
  for (u32 i = cta * NT + t; i < rows_of(me); i += gridDim.x * NT) {
    u64 v = 0;
    u32 dm = 0;
    UNROLL for (int k = 0; k < TOPK; ++k) {
      const int id = ids[i * TOPK + k];
      const u32 e = (u32)id < 4u * E ? id : 511u;
      if (e != 511u) dm |= 1u << (e / E);
      v |= (u64)e << (9 * k);
    }
    v |= (u64)dm << 54;
    UNROLL for (int d = 0; d < 4; ++d) rt[d][start(me) + i] = v;
  }
  __syncthreads();  // the CTA's stores are ordered before the fence of thread 0
  if (t == 0) {
    fence_sys();
    UNROLL for (int d = 0; d < 4; ++d) st_flag_sys((i64*)(rt[d] + MR) + me * RFL + cta, call);
  }
  const u64* const words = rt[me];
  const int nc = gridDim.x;
  if (t < 4 * nc) wait_flag((const i64*)(words + MR) + t / nc * RFL + t % nc, call);
  __syncthreads();
  if (t == 0) pdl_launch();  // not before: the next kernels would hold the SMs while a rank is late
  for (int i0 = t; i0 < M; i0 += NT * B) {
    u64 v[B];
    UNROLL for (int j = 0; j < B; ++j) v[j] = i0 + NT * j < M ? __ldcg(words + i0 + NT * j) : ~0ull;
    UNROLL for (int j = 0; j < B; ++j) {
      if (i0 + NT * j >= M) continue;
      pk[i0 + NT * j] = v[j];
      UNROLL for (int k = 0; k < TOPK; ++k) {
        const u32 e = (u32)(v[j] >> (9 * k)) & 511;
        if (e != 511) atomicAdd(&all[e], 1u);
      }
    }
  }
  __syncthreads();
  if (t < E) {
    const u32 d = all[lo + t];
    rows[t] = padded(d, on);
    q2[t] = full_tiles(d, on) | tiles_of(d - full_rows(d, on)) << 16;
  }
  // Order of a rank's rows: the ones with a short expert from the front, the others from the back. Every CTA computes
  // the same order.
  auto is_cold = [&](u64 v) {
    bool c = false;
    if (SMALL) UNROLL for (int k = 0; k < TOPK; ++k) {
        const u32 e = (u32)(v >> (9 * k)) & 511;
        c |= e != 511 && all[e] <= (u32)SMALL;
      }
    return c;
  };
  for (int w = t >> 5; w < 4 * mw; w += NT / 32) {
    const u32 o = (u32)w / mw, i = ((u32)w % mw) * 32 + (t & 31);
    const u32 b = __ballot_sync(~0u, i < rows_of(o) && is_cold(pk[min(start(o) + i, (u32)MR - 1)]));
    if ((t & 31) == 0) bits[w] = b;
  }
  __syncthreads();
  // Rows of the rank before warp w: a prefix over fewer than mw warps (mw = 256 at 8192 rows).
  for (int w = t; w < 4 * mw; w += NT) {
    u32 sum = 0;
    for (int j = w / mw * mw; j < w; ++j)
      sum += __popc(bits[j]);
    pre[w] = sum;
  }
  __syncthreads();
  for (int w = t >> 5; w < 4 * mw; w += NT / 32) {
    const u32 o = (u32)w / mw, i = ((u32)w % mw) * 32 + (t & 31), b = bits[w], below = (1u << (t & 31)) - 1,
              mo = rows_of(o);
    if (i < mo) {
      const u32 c = pre[w] + __popc(b & below);  // cold rows before this one
      const u32 q = order_pos(b >> (t & 31) & 1 ? c : mo - 1 - (i - c), o, a1, a2, a3, M), m = start(o) + i;
      os[q] = m;
      if (cta == 0) rowp[q] = m | (u32)(pk[m] >> 54) << DMS;
    }
  }
  __syncthreads();
  if (cta == 0) {
    const i64 e1 = __ldcg(ep) + 1;
    if (t == 0) {
      ep[1] = e1;
      fence_gpu();
      st_flag_sys(ep + EP_ROWS, e1);
    }
    for (u32 k = t; k < (u32)(E + n / TL) * CL; k += NT)
      ctl->part[k] = {0, 0};
    if (SMALL && t < E) ctl_s->part[t] = {0, 0};
    if (NMAX == 128)
      for (u32 k = t; k < (u32)(n / FT + E); k += NT)
        ctl_f->part[k] = {0, 0};  // full tiles: at most n / FT + one per expert
    for (int i = t; i < nrdy; i += NT)
      rdy[i] = 0;
  }
  // Places of the experts, by falling size: rows, rows with padding, tiles of the experts before this one; tiles of the
  // lists.
  u32 po = 0, yo = 0, tf = 0, tff = 0, tot = 0, tot_s = 0, tot_f = 0, pos = 0, nf = 0;
  if (t < E) {
    const u32 c = all[lo + t];
    const bool small = c <= SMALL;
    for (int j = 0; j < E; ++j) {
      const u32 d = all[lo + j], qq = q2[j], qf = qq & 0xffff, q = qq >> 16;
      const bool ds = d <= SMALL, before = d > c || (d == c && j < t);
      if (ds)
        tot_s += q;
      else
        tot += q;
      tot_f += qf;
      nf += qf > 0;
      if (before) {
        po += rows[j];
        yo += d;
        tff += qf;
        ++pos;
        if (ds == small) tf += q;
      }
    }
    off[t] = po;
    fu[t] = full_rows(c, on);
  }
  __syncthreads();
  if (cta > 0 || gridDim.x == 1) {
    // Number the slots of an expert in the transfer order (in steps of ST rows), so that its first tiles are complete
    // first. Each CTA counts what comes before its range, then numbers the range.
    constexpr int ST = 256;
    const int nw = max((int)gridDim.x - 1, 1), w = max(cta - 1, 0), len = (M + nw * ST - 1) / (nw * ST) * ST,
              i0 = min(w * len, M), i1 = min(i0 + len, M);
    for (int i = t; i < i0; i += NT) {
      const u64 v = pk[os[i]];
      UNROLL for (int k = 0; k < TOPK; ++k) {
        const u32 e = ((u32)(v >> (9 * k)) & 511) - lo;
        if (e < (u32)E) atomicAdd(&cnt[e], 1u);
      }
    }
    for (int i = i0 + t; i - t < i1; i += ST) {
      __syncthreads();
      if (t >= ST || i >= i1) continue;
      const u64 v = pk[os[i]];
      UNROLL for (int k = 0; k < TOPK; ++k) {
        const u32 e = ((u32)(v >> (9 * k)) & 511) - lo;
        slot[i * TOPK + k] = e < (u32)E ? slot_dst(all[lo + e], fu[e], off[e], atomicAdd(&cnt[e], 1u)) : NONE;
      }
    }
  }
  if (cta == 0 && t < E) {
    const u32 c = all[lo + t];
    const bool small = c <= SMALL;
    if (t == 0) {
      ctl->tiles = tot;
      ctl->claim = ctl->q_claim = 0;
      ctl->lag = tot;
      ctl->s_claim = ctl->c_done = 0;
      UNROLL for (int i = 0; i < 4; ++i) ctl->finished[i] = 0;
      if (SMALL) {
        ctl_s->tiles = tot_s;
        ctl_s->claim = ctl_s->q_claim = 0;
        ctl_s->lag = tot_s;
      }
      if (NMAX == 128) {
        ctl_f->tiles = tot_f;
        ctl_f->claim = ctl_f->q_claim = 0;
        ctl_f->lag = min(tot_f, (u32)(LAG + GRP - 1));
      }
    }
    const u32 qf = full_tiles(c, on), f = full_rows(c, on), fp = qf * FT;
    const float2 r = res[t];
    // experts with full tiles come first in the order (more rows), so pos < nf for them
    const u32 nh = min(nf, (u32)HEADS), h = pos < nh, body = nh + tff - min(pos, nh);
    for (u32 k = 0; k < qf; ++k) {
      const u32 j = k - h, g = k < h ? 0 : h + j / GRP * GRP;  // first tile of the group
      Entry v;
      v.pad_off = po + g * FT;
      v.y_off = yo + g * FT;
      v.expert = t;
      v.cnt = f - g * FT;
      v.first = k < h ? pos : body + g - h;
      v.q = k < h ? 1u : min((u32)GRP, qf - g);
      v.res_up = r.x;
      v.res_dn = r.y;
      v.pad[0] = v.pad[1] = 0;
      ent_f[k < h ? pos : body + j] = v;
    }
    for (u32 k = 0, q = tiles_of(c - f); k < q; ++k) {
      Entry v;
      v.pad_off = po + fp;
      v.y_off = yo + f;
      v.expert = t;
      v.cnt = c - f;
      v.first = tf;
      v.q = q;
      v.res_up = r.x;
      v.res_dn = r.y;
      v.pad[0] = v.pad[1] = 0;
      (small ? ent_s : ent)[tf + k] = v;
    }
  }
  __syncthreads();
  if (t == 0) {  // the last CTA reports the tables (ep[EP_CNT] is 0 between the calls)
    fence_gpu();
    if (gridDim.x == 1 || atomicAdd((u32*)(ep + EP_CNT), 1u) + 1 == gridDim.x) {
      ep[EP_CNT] = 0;
      fence_gpu();
      st_flag_sys(ep + EP_ROUTE, __ldcg(ep) + 1);
    }
  }
}

// ------------------------------------------------------------------------------------------------ 2. push own rows
// Persistent grid of a few CTAs (each fills an SM), launched early behind moe_route; the expert kernels start on the
// other SMs meanwhile. Three lanes of VT threads, each on a row at a time (barrier number 1 + lane), quantise and push
// this rank's rows in the transfer order, BP rows per step: one system fence, then their flags. moe_stream copies the
// rows to their slots as they arrive. Waits only for moe_route of this rank (launched before it). It triggers at once:
// the expert kernels can start only when all its CTAs run, so they never take the SMs it needs.
constexpr int LANES = 3, BP = 2;  // rows per step of a lane
constexpr int PR = VT;            // rows a lane pushes at most
struct CommSmem {
  float mx[LANES][BP][VT / 32];
  u32 push[LANES][PR];
};
struct CommP {
  const u16* x;
  const i64* ep;
  u8* xg[4];
  float* xa[4];
  i64* rf[4];
  int mr, a0, me;
  const u32* rowp;
  u32 a1, a2, a3, M;
};
INL void bar_lane(int l) {
  asm volatile("bar.sync %0, %1;" ::"r"(1 + l), "n"(VT) : "memory");
}  // barrier 0: the whole CTA

INL void push_rows(const CommP& pp, CommSmem& sm, const int l, const int t) {
  const int step = gridDim.x * LANES, q0 = blockIdx.x * LANES + l, nr = q0 < pp.mr ? (pp.mr - q0 + step - 1) / step : 0;
  const i64 e = __ldcg(pp.ep) + 1;
  if (t < PR)
    sm.push[l][t] = t < nr ? __ldcg(pp.rowp + order_pos(q0 + t * step, pp.me, pp.a1, pp.a2, pp.a3, pp.M)) : NONE;
  bar_lane(l);
  for (int s0 = 0; s0 < nr; s0 += BP) {
    u32 g[BP];  // row | ranks that get it << DMS
    float am[BP];
    uint2 in[BP][4];
    UNROLL for (int b = 0; b < BP; ++b) {
      g[b] = s0 + b < nr ? sm.push[l][s0 + b] : NONE;
      if (g[b] == NONE) continue;
      const uint2* p = (const uint2*)(pp.x + (u64)((g[b] & RMASK) - pp.a0) * H + (t >> 3) * 128 +
                                      (t & 7) * 4);  // 4 x 4 values, 32 apart: see Lut
      UNROLL for (int k = 0; k < 4; ++k) in[b][k] = p[8 * k];
    }
    UNROLL for (int b = 0; b < BP; ++b) {
      if (g[b] == NONE) continue;
      float a = 0.f;
      UNROLL for (int k = 0; k < 4; ++k) {
        a = fmaxf(a, fmaxf(fabsf(bf_lo(in[b][k].x)), fabsf(bf_hi(in[b][k].x))));
        a = fmaxf(a, fmaxf(fabsf(bf_lo(in[b][k].y)), fabsf(bf_hi(in[b][k].y))));
      }
      UNROLL for (int s = 16; s; s >>= 1) a = fmaxf(a, __shfl_xor_sync(~0u, a, s));
      if ((t & 31) == 0) sm.mx[l][b][t >> 5] = a;
    }
    bar_lane(l);
    UNROLL for (int b = 0; b < BP; ++b) {
      if (g[b] == NONE) continue;
      float a = sm.mx[l][b][0];
      UNROLL for (int w = 1; w < VT / 32; ++w) a = fmaxf(a, sm.mx[l][b][w]);
      am[b] = a;
      const float q = a > 0.f ? 448.f / a : 1.f;
      uint4 o;
      o.x = pack_e4m3(bf_lo(in[b][0].x) * q, bf_hi(in[b][0].x) * q, bf_lo(in[b][0].y) * q, bf_hi(in[b][0].y) * q);
      o.y = pack_e4m3(bf_lo(in[b][1].x) * q, bf_hi(in[b][1].x) * q, bf_lo(in[b][1].y) * q, bf_hi(in[b][1].y) * q);
      o.z = pack_e4m3(bf_lo(in[b][2].x) * q, bf_hi(in[b][2].x) * q, bf_lo(in[b][2].y) * q, bf_hi(in[b][2].y) * q);
      o.w = pack_e4m3(bf_lo(in[b][3].x) * q, bf_hi(in[b][3].x) * q, bf_lo(in[b][3].y) * q, bf_hi(in[b][3].y) * q);
      const u32 m = g[b] & RMASK;
      UNROLL for (int j = 1; j <= 4; ++j) {  // peers first, own copy last
        const int d = (pp.me + j) & 3;
        if (!(g[b] >> (DMS + d) & 1)) continue;
        st16(pp.xg[d] + (u64)m * H + (u64)t * 16, o);
        if (t == 0) pp.xa[d][m] = am[b];
      }
    }
    bar_lane(l);  // the lane's stores are ordered before the fence of its thread 0
    if (t == 0) {
      // Flags go to every rank, the data only where the row has an expert: a receiver whose ids disagree (garbage
      // inputs) then reads stale data instead of waiting forever.
      fence_sys();
      UNROLL for (int b = 0; b < BP; ++b) if (g[b] != NONE) UNROLL for (int j = 1; j <= 4; ++j)
          st_flag_sys(pp.rf[(pp.me + j) & 3] + (g[b] & RMASK), e);
    }
  }
}

extern "C" __global__ __launch_bounds__(LANES* VT, 1) void moe_comm(
    const u16* x,
    const i64* ep,
    u8* xg0,
    u8* xg1,
    u8* xg2,
    u8* xg3,
    float* xa0,
    float* xa1,
    float* xa2,
    float* xa3,
    i64* rf0,
    i64* rf1,
    i64* rf2,
    i64* rf3,
    int mr,
    int a0,
    int me,
    const u32* rowp,
    Ctl* ctl,
    u32 a1,
    u32 a2,
    u32 a3,
    u32 M) {
  const CommP pp = {
      x, ep, {xg0, xg1, xg2, xg3}, {xa0, xa1, xa2, xa3}, {rf0, rf1, rf2, rf3}, mr, a0, me, rowp, a1, a2, a3, M};
  __shared__ CommSmem sm;
  const int l = threadIdx.x / VT, t = threadIdx.x % VT;
  if (threadIdx.x == 0) pdl_launch();
  if (t == 0) wait_flag(ep + EP_ROWS, __ldcg(ep) + 1);
  bar_lane(l);
  push_rows(pp, sm, l, t);
  __syncthreads();
  if (threadIdx.x == 0) {
    wait_flag(ep + EP_ROUTE, __ldcg(ep) + 1);
    atomicAdd(&ctl->c_done, 1u);
  }  // the last CTA of moe_route has reset ctl
}

// ------------------------------------------------------------------------------------------------ 3. up + act +
// quantise + down, one persistent kernel
struct Info {
  u32 type;            // 0 up, 1 down, 2 stop
  u32 rows, w, tile;   // padded token rows, first weight row / ROWS, number of the part of the token tile
  u32 pad_off, y_off;  // of this part
  u32 n;
  float res;
};
constexpr int S = !SHARE && NMAX > 32 && UP_K > 6 && DN_K > 6 ? 6 : 5;  // ring slots
struct Smem {
  u64 full[S], empty[S], info_bar[2], box_bar[2];
  u32 box[2];  // clusters: item numbers sent by CTA 0
  Info info[2];
  alignas(16) float sx[2][NMAX];            // bulk copy target
  u32 never;                                // always 0, see pin
  alignas(16) u8 stage[4 * WGS][STG][256];  // per math warp: STG blocks of 8 tokens x 16 channels bf16
  float amx[WGS][4][AMXW];                  // up epilogue: per warp, max |act| of the token rows of one stage fill
};
constexpr u32 RING = 227 * 1024 - ((sizeof(Smem) + 1023) / 1024) * 1024;
constexpr u32 ASLOT = NMAX * 128, WOFF = S * ASLOT;
static_assert(UP_K > S && DN_K > S, "info and sx slots are reused every second item");
static_assert(S * (ASLOT + WBLK) <= RING, "ring does not fit in shared memory");
extern __shared__ __align__(1024) u8 smem_raw[];
INL u8* act_slot(u32 s) {
  return smem_raw + s * ASLOT;
}
INL u8* wgt_slot(u32 s) {
  return smem_raw + WOFF + s * WBLK;
}

struct Params {
  const u8 *w13, *w2, *xq;
  const float* sx;
  u32* amax;
  u16* act;
  u8* qact;
  float* qs;
  u16* y;
  Ctl* ctl;
  const Entry* ent;
  const u32* prev;  // see moe_stream
  const u32* ymap;
  u16* stg[4];
  const i64* ep;
  u32* rdy;
  // copies of the gathered rows to their slots
  const u8* xg;
  const float* xa;
  const i64* rf;  // of this rank
  const u32* rowp;
  const u32* slot;
  Ctl* ctl0;  // ctl0: of the first list
  u32 np, a1, a2, a3;
};
INL void wait_route(const Params& p) {
  wait_flag(p.ep + EP_ROUTE, __ldcg(p.ep) + 1);
}
// the owner's staging buffer (selects, not an indexed parameter array: that would go through local memory)
INL u16* stg_of(const Params& p, u32 o) {
  return o == 0 ? p.stg[0] : o == 1 ? p.stg[1] : o == 2 ? p.stg[2] : p.stg[3];
}

// One thread: claims items and keeps the ring filled. The two CTAs of a cluster work on the same item: on the two
// halves of its weight rows if the token tile has one part, else on the two parts of the tile, one half of the weight
// rows after the other. Either way one operand is the same for both, and they take turns reading it from L2 for both.
INL void producer(const Params& p, Smem& sm, const u32 cta) {
  if (!p.prev)
    wait_route(p);  // not the grid before (moe_comm is still running): the tables are ready, the rows of a tile are
                    // waited for below
  pdl_launch();
  const u32 T = p.ctl->tiles, n_up = T * UP_W, total = n_up + T * DN_W;
  u32 slot = 0, used = 0, ph_e = 0, b = 0, items = 0;
  // Items are only ever owned by running CTAs, also the first one, and all up items are claimed before any down item.
  // So a down item never waits for a CTA that has not started, however many SMs this kernel gets.
  auto claim = [&]() {
    const u32 i = items++;
    u32 v;
    if (CL == 1 || cta == 0) {
      v = atomicAdd(&p.ctl->claim, 1u);
      if (CL > 1) send_peer(&sm.box[i & 1], v, &sm.box_bar[i & 1], 1);
    } else {
      mb_wait(&sm.box_bar[i & 1], i >> 1 & 1);
      v = *(volatile u32*)&sm.box[i & 1];
      mb_expect(&sm.box_bar[i & 1], 4);
    }
    return v;
  };
  // Order of the items. Up items in tile order; the down items of tile r follow the up items of tile r + lag, so that
  // the stores to the other ranks spread over the launch. lag >= tiles of a group - 1 (the items of a group go weight
  // rows first): all up items a down item waits for are claimed before it, so by running CTAs.
  const u32 lag = p.ctl->lag, n_lead = lag * UP_W, n_mid = (T - lag) * (UP_W + DN_W);
  auto item_of = [&](u32 i) {
    if (i < n_lead || i >= total) return i;
    i -= n_lead;
    if (i >= n_mid) return n_up + (T - lag) * DN_W + (i - n_mid);
    const u32 r = i / (UP_W + DN_W), v = i % (UP_W + DN_W);
    return v < UP_W ? (lag + r) * UP_W + v : n_up + r * DN_W + (v - UP_W);
  };
  u32 idx = item_of(claim());
  auto tile_of = [&](u32 i) { return i < n_up ? i / UP_W : (i - n_up) / DN_W; };
  Entry en;
  if (idx < total) en = p.ent[tile_of(idx)];
  while (idx < total) {
    u32 nxt = total;
    const Entry e = en;
    const bool down = idx >= n_up;
    const u32 W = down ? DN_W : UP_W, nk = down ? DN_K : UP_K, kw = down ? I : H;
    const u32 rel = (down ? idx - n_up : idx) - e.first * W, w = rel / e.q, k = rel % e.q, left = e.cnt - k * TL,
              N = part_rows(false, left);
    const bool two = !SHARE && CL > 1 && left > NMAX;
    const u32 part = two ? cta : 0, pad = e.pad_off + k * TL + part * N, tile = (e.first + k) * PARTS + part;
    for (u32 pass = 0; pass < (two ? CL : 1); ++pass) {
      // part of the stored block, in units of ROWS
      const u32 half = SHARE ? w % PIECES * CL + cta : PIECES > 1 ? w % PIECES : two ? pass : cta;
      Info& f = sm.info[b];
      f.type = down;
      f.rows = N;
      f.w = SHARE ? w * CL + cta : PIECES > 1 ? w : w * CL + half;
      f.tile = tile;
      f.pad_off = pad;
      f.y_off = e.y_off + k * TL + part * N;
      f.n = min(N, left - part * N);
      f.res = down ? e.res_dn : e.res_up;
      mb_arrive(&sm.info_bar[b]);
      if (down) {
        u32 r;
        do {
          asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(r) : "l"(&p.ctl->part[tile].quant) : "memory");
        } while (r != f.n);
      } else {
        u32 r;  // the rows of the part have arrived and are in place
        do {
          asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(r) : "l"(p.rdy + pad / 16) : "memory");
        } while (r != f.n);
      }
      asm volatile("fence.proxy.async.global;" ::: "memory");  // the rows' generic stores before the bulk loads below
      const u8* ws = down ? p.w2 + ((u64)e.expert * (H / BR) + w / PIECES) * (DN_K * BLK)
                          : p.w13 + ((u64)e.expert * (2 * I / BR) + w / PIECES) * (UP_K * BLK);
      const u8* as = (down ? p.qact : p.xq) + (u64)pad * kw;
      const float* ss = (down ? p.qs : p.sx) + pad;
      for (u32 c = 0; c < nk; ++c) {
        if (used >> slot & 1) {
          mb_wait(&sm.empty[slot], ph_e >> slot & 1);
          ph_e ^= 1u << slot;
        }
        used |= 1u << slot;
        u64* fb = &sm.full[slot];
        mb_expect(fb, WBLK + N * 128 + (c == 0 ? N * 4 : 0));
        if (c == 0) bulk_load(sm.sx[b], ss, N * 4, fb);
        const bool turn = (c & 1) == cta;
        if (ROWS == BR) {
          bulk_load(wgt_slot(slot), ws, WBLK, fb);
        } else if (!two) {
          bulk_load(wgt_slot(slot), ws + half * ROWS * 64, ROWS * 64, fb);
          if (ROWS < 256)
            bulk_load(wgt_slot(slot) + ROWS * 64, ws + BR * 64 + (half >> 1) * 512, 512, fb);
          else
            bulk_load(wgt_slot(slot) + ROWS * 64, ws + BR * 64 + half * ROWS * 2, ROWS * 2, fb);
        } else if (turn) {
          bulk_load_both(wgt_slot(slot), ws + half * ROWS * 64, ROWS * 64, fb);
          bulk_load_both(wgt_slot(slot) + ROWS * 64, ws + BR * 64 + half * ROWS * 2, ROWS * 2, fb);
        }
        if (CL == 1 || two)
          bulk_load(act_slot(slot), as, N * 128, fb);
        else if (turn)
          bulk_load_both(act_slot(slot), as, N * 128, fb);
        ws += BLK;
        as += N * 128;
        if (++slot == S) slot = 0;
        if (pass == 0 &&
            c == nk / 2) {  // early enough to hide the latency, late enough not to hold an item others could start
          nxt = item_of(claim());
          if (nxt < total) en = p.ent[tile_of(nxt)];
        }
      }
      b ^= 1;
    }
    idx = nxt;
  }
  sm.info[b].type = 2;
  mb_arrive(&sm.info_bar[b]);
}

struct Cons {
  u32 slot, ph_f, never, peer;
};
// Never-taken stores that read the unpacked registers. They pin the unpacking before the wait that follows: ptxas
// otherwise moves the ALU work of the next WGMMA group below the wait for the current one, and the two never overlap.
INL void pin(u32 never, const u32 (&a)[4]) {
  if (never)
    asm volatile(
        "st.volatile.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(never), "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3])
        : "memory");
}

// Transpose-reduce of per-token maxima over the 8 lanes g of a warp; ma / mb: the two tokens 2 j, 2 j + 1 of each
// 8-token column. In: ma[c], mb[c] = this lane's maxima of column c. Out: ma[i], mb[i] (i < NC / 8) = maxima over the
// warp of column 8 i + g if NC >= 8, else ma[0], mb[0] = column g % NC (use lanes g < NC). NC: power of 2. Round R
// exchanges over lane bit 2 + R; while columns are left, a lane keeps half of them (the odd ones if its bit is set).
// The pick is a mask, not a select of array elements (that puts the arrays in local memory), and each round is its own
// template (the inner loop bound must be a constant before unrolling).
template <int NC, int R>
INL void amax_round(float (&ma)[NC], float (&mb)[NC], const int L) {
  constexpr int NR = NC >= 8 ? 3 : NC >= 4 ? 2 : NC >= 2 ? 1 : 0, K = NC >> (R + 1);
  if constexpr (R < NR) {
    const u32 hi = 0u - (L >> (2 + R) & 1);
    UNROLL for (int i = 0; i < K; ++i) {
      UNROLL for (int h = 0; h < 2; ++h) {
        float* m = h ? mb : ma;
        const u32 a0 = __float_as_uint(m[2 * i]), a1 = __float_as_uint(m[2 * i + 1]), d = (a0 ^ a1) & hi;
        m[i] = fmaxf(__uint_as_float(a0 ^ d), __shfl_xor_sync(~0u, __uint_as_float(a1 ^ d), 4 << R));
      }
    }
  } else {
    ma[0] = fmaxf(ma[0], __shfl_xor_sync(~0u, ma[0], 4 << R));
    mb[0] = fmaxf(mb[0], __shfl_xor_sync(~0u, mb[0], 4 << R));
  }
}
template <int NC>
INL void amax_reduce(float (&ma)[NC], float (&mb)[NC], const int L) {
  amax_round<NC, 0>(ma, mb, L);
  amax_round<NC, 1>(ma, mb, L);
  amax_round<NC, 2>(ma, mb, L);
}

// Down items: scale and write the rows. prepare_prefill_weights() permutes the down rows: stored row 128 G + 64 q + 16
// w + r is output channel 128 G + 32 w + 16 q + r, so with two 64-row blocks per warpgroup (MB >= 2) a warp holds 32
// contiguous channels: staged as 2 tokens x 64 B per 512-byte swizzled block (16-byte chunk p of token t at p ^ (t >> 1
// & 3)) and stored with 16-byte writes. With one block per warpgroup (full tiles) a warp holds 16 contiguous channels
// and the CTA 128: both warpgroups stage together, see below.
template <int N>
INL void
epilogue_down(const Params& p, Smem& sm, const Info& f, u32 b, const int wg, const int t, float (&acc)[MB][N / 2]) {
  const int wi = t >> 5, L = t & 31, j = L & 3;
  u8* const stage = sm.stage[wg * 4 + wi][0];
  const u32 sb = saddr(stage);
  const float res = f.res;
  if constexpr (MB == 1) {
    // Both warpgroups of the CTA (same item, 64 rows each) stage into all of sm.stage: 64 tokens x 256 B (the CTA's 128
    // contiguous channels), chunk c = 4 w + 2 wg + h of token t at c ^ (t & 7); a token row goes out as two full lines.
    constexpr int CGB = 8;  // 8-token groups per stage fill
    static_assert(CGB * 8 * 256 <= sizeof(sm.stage), "stage");
    u8* const cst = sm.stage[0][0];
    const u32 cb = saddr(cst);
    const int tt = wg * 128 + t;
    const u32 col = f.w * ROWS;  // staging row of each token from ymap (owner rank << 28 | local row * TOPK + k)
    UNROLL for (int cg0 = 0; cg0 < N / 8; cg0 += CGB) {
      UNROLL for (int c2 = 0; c2 < CGB; c2 += 2) {
        if (cg0 + c2 >= N / 8) break;
        u32 r[4];
        UNROLL for (int x = 0; x < 2; ++x) {
          const int cg = cg0 + c2 + x;
          const float2 sx = *(const float2*)&sm.sx[b][8 * cg + 2 * j];
          const float s0 = sx.x * res, s1 = sx.y * res;
          r[2 * x] = pack_bf16(acc[0][cg * 4] * s0, acc[0][cg * 4 + 1] * s1);
          r[2 * x + 1] = pack_bf16(acc[0][cg * 4 + 2] * s0, acc[0][cg * 4 + 3] * s1);
        }
        const int tl = 8 * (c2 + (L >> 4)) + (L & 7), c = 4 * wi + 2 * wg + (L >> 3 & 1);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 [%0], {%1, %2, %3, %4};" ::"r"(
                         cb + tl * 256 + ((c ^ (tl & 7)) << 4)),
                     "r"(r[0]),
                     "r"(r[1]),
                     "r"(r[2]),
                     "r"(r[3])
                     : "memory");
      }
      bar_cta();
      const int rows = (N / 8 - cg0 < CGB ? N / 8 - cg0 : CGB) * 8;
      uint4 o[CGB / 2];
      u32 ym[CGB / 2];
      UNROLL for (int q = 0; q < CGB / 2; ++q) {
        const int tl = q * 16 + (tt >> 4);
        if (tl < rows && 8 * cg0 + tl < f.n) ym[q] = __ldcg(p.ymap + f.pad_off + 8 * cg0 + tl);
      }
      UNROLL for (int q = 0; q < CGB / 2; ++q) {
        const int tl = q * 16 + (tt >> 4);
        if (tl < rows) o[q] = *(const uint4*)(cst + tl * 256 + (tt & 15) * 16);
      }
      // After the last fill no barrier: the next writer of the stage is the next item's epilogue, and neither warpgroup
      // can finish that item's K loop (> S chunks) before the other has used most of its ring slots, i.e. has left this
      // epilogue.
      if (cg0 + CGB < N / 8) bar_cta();
      UNROLL for (int q = 0; q < CGB / 2; ++q) {
        const int tl = q * 16 + (tt >> 4), c = (tt & 15) ^ (tl & 7);
        const u32 tok = 8 * cg0 + tl;
        if (tl < rows && tok < f.n) st16(stg_of(p, ym[q] >> 28) + (u64)(ym[q] & 0xfffffffu) * H + col + c * 8, o[q]);
      }
    }
  } else {
    constexpr int QP = MB / 2 > 0 ? MB / 2 : 1,
                  CG = N / 8 < STG / MB ? N / 8 : STG / MB;             // block pairs, 8-token groups per batch
    const u32 col = f.w * ROWS + wg * MB * 64 + wi * 32 + (L & 3) * 8;  // staging row of each token from ymap, as above
    const int tm = L & 7, tsw = tm >> 1 & 3;
    UNROLL for (int cg0 = 0; cg0 < N / 8; cg0 += CG) {
      UNROLL for (int cg = cg0; cg < cg0 + CG && cg < N / 8; ++cg) {
        const float2 sx = *(const float2*)&sm.sx[b][8 * cg + 2 * j];
        const float sc[2] = {sx.x * res, sx.y * res};
        UNROLL for (int q = 0; q < MB; ++q) {
          float v[4];
          UNROLL for (int i = 0; i < 4; ++i) v[i] = acc[q][cg * 4 + i] * sc[i & 1];
          const u32 r0 = pack_bf16(v[0], v[1]), r1 = pack_bf16(v[2], v[3]);
          const u32 a = sb + ((cg - cg0) * QP + q / 2) * 512 + tm * 64 + ((((q & 1) * 2 + (L >> 3 & 1)) ^ tsw) << 4);
          asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared::cta.b16 [%0], {%1, %2};" ::"r"(a), "r"(r0), "r"(r1)
                       : "memory");
        }
      }
      __syncwarp();
      // lane: token tg of the 8, 16-byte chunk of the pair's 64 B
      const int tg = L >> 2, ch = ((L & 3) ^ (tg >> 1 & 3)) << 4;
      u32 ym[CG];
      UNROLL for (int c = 0; c < CG && cg0 + c < N / 8; ++c) if (8 * (cg0 + c) + tg < f.n) ym[c] =
          __ldcg(p.ymap + f.pad_off + 8 * (cg0 + c) + tg);
      uint4 o[CG][QP];
      UNROLL for (int c = 0; c < CG && cg0 + c < N / 8; ++c) UNROLL for (int k = 0; k < QP; ++k) o[c][k] =
          *(const uint4*)(stage + (c * QP + k) * 512 + tg * 64 + ch);
      __syncwarp();
      UNROLL for (int c = 0; c < CG && cg0 + c < N / 8; ++c) {
        const u32 tok = 8 * (cg0 + c) + tg;
        if (tok < f.n) {
          u16* const d = stg_of(p, ym[c] >> 28) + (u64)(ym[c] & 0xfffffffu) * H + col;
          UNROLL for (int k = 0; k < QP; ++k) st16(d + k * 128, o[c][k]);
        }
      }
    }
  }
}

// Up items: rows come in groups of 16 per warp, 8 up rows then the 8 gate rows of the same channels, so a thread holds
// the up and gate value of each of its elements (WGMMA rows g and g + 8). A 64-row block gives 32 channels. Each
// (block, 8 tokens) is one 8 x 8 bf16 matrix that stmatrix.trans writes token-major. The per-token amax is reduced on
// packed |bf16| (max.u16x2) with a transpose butterfly. Short tiles (N <= 32): each warp alone, through its own stage,
// 16 B per (token, block), one atomic per token and warp; no warpgroup barrier.
template <int N>
INL void
epilogue_up_warp(const Params& p, Smem& sm, const Info& f, u32 b, const int wg, const int t, float (&acc)[MB][N / 2]) {
  constexpr int MT = MB * N / 8,
                NC = N /
                     8;  // matrices of the warp (128 B each, matrix cg * MB + m at 128 (cg * MB + m)), 8-token groups
  static_assert(MT % 4 == 0 && MT * 128 <= STG * 256, "epilogue tiling");
  const int wi = t >> 5, L = t & 31, g = L >> 2, j = L & 3;
  u8* const stage = sm.stage[wg * 4 + wi][0];
  const u32 sb = saddr(stage);
  u16* const dst = p.act + (u64)f.pad_off * I + (f.w * (ROWS / 64) + wg * MB) * 32 + wi * 8;
  const float res = f.res;
  float sc[NC][2];
  UNROLL for (int cg = 0; cg < NC; ++cg) {
    const float2 sx = *(const float2*)&sm.sx[b][8 * cg + 2 * j];
    sc[cg][0] = sx.x * res;
    sc[cg][1] = sx.y * res;
  }
  float ma[NC], mb[NC];
  UNROLL for (int q = 0; q < MT / 4; ++q) {
    u32 r[4];
    UNROLL for (int x = 0; x < 4; ++x) {
      const int mi = q * 4 + x, m = mi % MB, cg = mi / MB;
      const float* a = &acc[m][cg * 4];
      const float v0 = swiglu(a[0] * sc[cg][0], a[2] * sc[cg][0]), v1 = swiglu(a[1] * sc[cg][1], a[3] * sc[cg][1]);
      r[x] = pack_bf16(v0, v1);
      ma[cg] = m == 0 ? fabsf(v0) : fmaxf(ma[cg], fabsf(v0));
      mb[cg] = m == 0 ? fabsf(v1) : fmaxf(mb[cg], fabsf(v1));
    }
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 [%0], {%1, %2, %3, %4};" ::"r"(
                     sb + (q * 4 + (L >> 3)) * 128 + (L & 7) * 16),
                 "r"(r[0]),
                 "r"(r[1]),
                 "r"(r[2]),
                 "r"(r[3])
                 : "memory");
  }
  __syncwarp();
  uint4 o[MT / 4];
  UNROLL for (int q = 0; q < MT / 4; ++q) o[q] = *(const uint4*)(stage + q * 512 + L * 16);
  __syncwarp();
  UNROLL for (int q = 0; q < MT / 4; ++q) {
    const int mi = q * 4 + (L >> 3), m = mi % MB, cg = mi / MB;
    const u32 tok = 8 * cg + (L & 7);
    if (tok < f.n) st16(dst + (u64)tok * I + m * 32, o[q]);
  }
  amax_reduce<NC>(ma, mb, L);
  if (g < NC) {
    u32* am = p.amax + f.pad_off + 8 * (g % NC) + 2 * j;
    atomicMax(am, __float_as_uint(ma[0]));
    atomicMax(am + 1, __float_as_uint(mb[0]));
  }
}

// Longer tiles: the four warps of the warpgroup share their stages (8 KB): row = token, 16 B chunks [block m][warp], so
// that a token row of the warpgroup's 32 * MB channels is contiguous and goes out in full sectors. Chunks are
// XOR-swizzled so that the 8 rows of one matrix hit 8 bank groups. amax: per warp, then over the four warps through
// shared memory, one atomic per token and warpgroup.
template <int N>
INL void
epilogue_up(const Params& p, Smem& sm, const Info& f, u32 b, const int wg, const int t, float (&acc)[MB][N / 2]) {
  constexpr int MT = MB * N / 8, BATCH = STG * 2 < MT ? STG * 2 : MT;  // matrices per warp, per stage fill (128 B each)
  constexpr int CB = BATCH / MB, RC = 4 * MB;  // 8-token groups per fill, 16 B chunks per token row
  static_assert(
      MT % 4 == 0 && BATCH % MB == 0 && 4 * STG * 256 >= CB * 8 * RC * 16 && CB >= 8 && CB * 8 <= AMXW,
      "epilogue tiling");
  const int wi = t >> 5, L = t & 31, g = L >> 2, j = L & 3;
  u8* const stage = sm.stage[wg * 4][0];
  auto chunk = [](int r, int c) {
    return r * RC + (c ^ (MB == 1 ? (r >> 1) & 3 : r & 7));
  };  // 16 B chunk index of (row, logical chunk)
  const u32 sbase = saddr(stage);
  const u32 mg0 = f.w * (ROWS / 64) + wg * MB;  // first 64-row block of this warpgroup among the up rows
  u16* const dst = p.act + (u64)f.pad_off * I + mg0 * 32;
  const float res = f.res;
  UNROLL for (int b0 = 0; b0 < MT; b0 += BATCH) {
    const int nq = (MT - b0 < BATCH ? MT - b0 : BATCH) / 4;  // a constant once unrolled
    float ma[CB], mb[CB];
    UNROLL for (int c = 0; c < CB; ++c) ma[c] = mb[c] = 0.f;
    UNROLL for (int q = 0; q < BATCH / 4; ++q) {
      if (q >= nq) break;
      u32 r[4];
      UNROLL for (int x = 0; x < 4; ++x) {
        const int mi = b0 + q * 4 + x, m = mi % MB, cg = mi / MB, c = cg - b0 / MB;
        const float2 sx = *(const float2*)&sm.sx[b][8 * cg + 2 * j];
        const float s0 = sx.x * res, s1 = sx.y * res;
        const float* a = &acc[m][cg * 4];
        const float v0 = swiglu(a[0] * s0, a[2] * s0), v1 = swiglu(a[1] * s1, a[3] * s1);
        r[x] = pack_bf16(v0, v1);
        ma[c] = fmaxf(ma[c], fabsf(v0));
        mb[c] = fmaxf(mb[c], fabsf(v1));
      }
      // lane L addresses row L & 7 of matrix L >> 3 of this group of four: token 8 c + (L & 7), block m, chunk m * 4 +
      // wi
      const int mi = b0 + q * 4 + (L >> 3), m = mi % MB, c = mi / MB - b0 / MB;
      const u32 a = sbase + chunk(8 * c + (L & 7), m * 4 + wi) * 16;
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 [%0], {%1, %2, %3, %4};" ::"r"(a),
                   "r"(r[0]),
                   "r"(r[1]),
                   "r"(r[2]),
                   "r"(r[3])
                   : "memory");
    }
    amax_reduce<CB>(ma, mb, L);  // column 8 i + g in ma[i], mb[i]
    UNROLL for (int i = 0; i < CB / 8; ++i) * (float2*)&sm.amx[wg][wi][8 * (8 * i + g) + 2 * j] =
        make_float2(ma[i], mb[i]);
    bar_wg(1 + wg);
    constexpr int ROUNDS = CB * 8 * RC / 128;
    const int rows = (nq * 4 / MB) * 8;  // token rows of this fill
    uint4 o[ROUNDS];
    UNROLL for (int q = 0; q < ROUNDS; ++q) {
      const int u = q * 128 + t, r = u / RC, c = u % RC;
      if (r < rows) o[q] = *(const uint4*)(stage + chunk(r, c) * 16);
    }
    float m = 0.f;
    if (t < rows) {
      const float* a = sm.amx[wg][0];
      m = fmaxf(fmaxf(a[t], a[t + AMXW]), fmaxf(a[t + AMXW * 2], a[t + AMXW * 3]));
    }
    if (b0 + BATCH < MT)
      bar_wg(1 + wg);  // stage and amx read (after the last fill: the done barrier of the item, see consumer)
    UNROLL for (int q = 0; q < ROUNDS; ++q) {
      const int u = q * 128 + t, r = u / RC, c = u % RC;
      const u32 tok = 8 * (b0 / MB) + r;
      if (r < rows && tok < f.n) st16(dst + (u64)tok * I + c * 8, o[q]);
    }
    if (t < rows) atomicMax(p.amax + f.pad_off + 8 * (b0 / MB) + t, __float_as_uint(m));
  }
}

// ---- gathered rows -> slots of the tiles, by the warps of the quantiser before they quantise. The activations of a
// tile exist only after its rows are in place, so these warps have nothing else to do. A warp takes CB rows (a thread
// per slot); a batch waits only for moe_comm of some rank.
constexpr int CB = 2, CG = 5,
              CN = VT / 32;  // rows per batch; 16 B pieces of a row a thread holds at a time, and in all
static_assert(CB * TOPK <= 32 && VT % 32 == 0, "a warp copies whole rows");
INL u32 dst_of(
    const Params& p,
    const u32 q0,
    const int t,
    u32& m) {  // slot t of the batch that starts at transfer number q0; NONE: not local
  const u32 q = q0 + t / TOPK;
  m = 0;
  if (t >= CB * TOPK || q >= p.np) return NONE;
  m = __ldcg(p.rowp + q) & RMASK;
  return __ldcg(p.slot + q * TOPK + t % TOPK);
}
INL void copy_slots(const Params& p, const int t) {
  const i64 e = __ldcg(p.ep) + 1;
  auto claim = [&]() {
    u32 c = 0;
    if (t == 0) c = atomicAdd(&p.ctl0->s_claim, 1u);
    return __shfl_sync(~0u, c, 0) * CB;
  };
  u32 q0 = claim(), m, d = dst_of(p, q0, t, m);
  while (q0 < p.np) {
    const u32 has = __ballot_sync(~0u, d != NONE);
    if (t == 0) q0 = atomicAdd(&p.ctl0->s_claim, 1u);
    for (int j = 0; j < CB; ++j) {
      const u32 hr = has >> (j * TOPK) & ((1u << TOPK) - 1);
      if (!hr) continue;  // no local expert: the row is not sent here
      const u32 mj = __shfl_sync(~0u, m, j * TOPK + __ffs(hr) - 1);
      if (t == 0) wait_flag(p.rf + mj, e);
      __syncwarp();
      u32 dk[TOPK];
      UNROLL for (int k = 0; k < TOPK; ++k) dk[k] = __shfl_sync(~0u, d, j * TOPK + k);
      const uint4* s = (const uint4*)(p.xg + (u64)mj * H) + t;
      UNROLL for (int c = 0; c < CN; c += CG) {
        uint4 v[CG];
        UNROLL for (int g = 0; g < CG; ++g) if (c + g < CN) v[g] = __ldcg(s + (c + g) * 32);
        UNROLL for (int k = 0; k < TOPK; ++k) if (hr >> k & 1) {
          const u32 n128 = (dk[k] >> D_R & ((1u << D_N) - 1)) * 2048;  // bytes of 128 columns of the part
          u8* o = (u8*)p.xq + (u64)(dk[k] >> (D_R + D_N)) * (16 * H) + swz(dk[k] & ((1u << D_R) - 1), t & 7) +
                  (t >> 3) * n128;
          UNROLL for (int g = 0; g < CG; ++g) if (c + g < CN) st16(o + (c + g) * 4 * n128, v[g]);
        }
      }
    }
    if (d != NONE) {
      const u32 o = owner_of(m, p.a1, p.a2, p.a3), lr = m - (o == 0 ? 0u : o == 1 ? p.a1 : o == 2 ? p.a2 : p.a3);
      const u32 i = (d >> (D_R + D_N)) * 16 + (d & ((1u << D_R) - 1));
      const float am = __ldcg(p.xa + m);
      ((float*)p.sx)[i] = am > 0.f ? am / 448.f : 1.f;
      p.amax[i] = 0;
      ((u32*)p.ymap)[i] = o << 28 | (lr * TOPK + t % TOPK);
    }
    q0 = __shfl_sync(~0u, q0, 0) * CB;
    u32 m1;
    const u32 nx = dst_of(p, q0, t, m1);
    __syncwarp();  // orders the warp's stores before the release of each thread
    if (d != NONE) {
      fence_gpu();
      atomicAdd(p.rdy + (d >> (D_R + D_N)), 1u);
    }  // one more row of the tile part is in place
    d = nx;
    m = m1;
  }
}

// Runs in the idle warps of the loader warpgroups: act (bf16) -> E4M3 in the layout the down items read, QSTEP token
// rows per warp and step. Steps are claimed from a counter in the order of the parts; a step waits until all up items
// of its part are done.
INL void quantiser(const Params& p, const u32 t) {
  if (!p.prev) wait_route(p);
  copy_slots(p, t);
  const u32 total = p.ctl->tiles * PARTS * (NMAX / QSTEP);
  while (true) {
    u32 i = 0;
    if (t == 0) i = atomicAdd(&p.ctl->q_claim, 1u);
    i = __shfl_sync(~0u, i, 0);
    if (i >= total) return;
    const u32 part = i / (NMAX / QSTEP), r0 = i % (NMAX / QSTEP) * QSTEP, tile = part / PARTS;
    const Entry e = p.ent[tile];
    const u32 k = tile - e.first, left = e.cnt - k * TL, N = part_rows(false, left), pre = part % PARTS * N;
    if (pre + r0 >= left || r0 >= N) continue;
    const u32 n = min(N, left - pre), rows = min((u32)QSTEP, n - r0), pad = e.pad_off + k * TL + pre;
    u32 d;
    do {
      asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(d) : "l"(&p.ctl->part[part].done) : "memory");
    } while (d != 2 * I / ROWS * WGS);
    for (u32 u = t; u < rows * (I / 16); u += 32) {
      const u32 r = r0 + u / (I / 16), c = u % (I / 16);
      const uint2* s = (const uint2*)(p.act + (u64)(pad + r) * I + (c >> 3) * 128 + (c & 7) * 4);
      const uint2 a0 = s[0], a1 = s[8], a2 = s[16], a3 = s[24];
      const float am = __uint_as_float(p.amax[pad + r]), m = am > 0.f ? 448.f / am : 1.f;
      uint4 o;
      o.x = pack_e4m3(bf_lo(a0.x) * m, bf_hi(a0.x) * m, bf_lo(a0.y) * m, bf_hi(a0.y) * m);
      o.y = pack_e4m3(bf_lo(a1.x) * m, bf_hi(a1.x) * m, bf_lo(a1.y) * m, bf_hi(a1.y) * m);
      o.z = pack_e4m3(bf_lo(a2.x) * m, bf_hi(a2.x) * m, bf_lo(a2.y) * m, bf_hi(a2.y) * m);
      o.w = pack_e4m3(bf_lo(a3.x) * m, bf_hi(a3.x) * m, bf_lo(a3.y) * m, bf_hi(a3.y) * m);
      *(uint4*)(p.qact + (u64)pad * I + (c >> 3) * N * 128 + swz(r, c & 7)) = o;
      if (c == 0) p.qs[pad + r] = am > 0.f ? am / 448.f : 1.f;
    }
    __syncwarp();  // the lanes' stores, then lane 0's release covers them (as at the other counters)
    fence_gpu();
    if (t == 0) atomicAdd(&p.ctl->part[part].quant, rows);
  }
}

template <int N>
INL void fence_acc(float (&acc)[MB][N / 2]) {
  UNROLL for (int q = 0; q < MB; ++q)
      UNROLL for (int i = 0; i < N / 2; ++i) asm volatile("" : "+f"(acc[q][i])::"memory");
}

// One item (ROWS weight rows x all K of one expert x one token tile).
// The unpacking of a group of K steps overlaps the WGMMA group before it (two sets of A registers).
template <int N>
INL void consume(const Params& p, Smem& sm, Cons& st, const Info& f, u32 b, const int wg, const int t) {
  float acc[MB][N / 2];
  UNROLL for (int q = 0; q < MB; ++q) UNROLL for (int i = 0; i < N / 2; ++i) acc[q][i] = 0.f;
  // Short tiles: two K steps per WGMMA group, waited for just before the next issue. Long tiles (few free registers):
  // one K step per group, and the next group is queued while one runs.
  constexpr int QUEUE = N >= 64, GP = QUEUE ? 1 : 2;
  u32 a[2][GP][MB][4];
  const u32 nk = f.type ? DN_K : UP_K;
  u32 prev = 0;
  auto wait_group = [&](bool release, bool all) {
    if (all)
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    else
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    if (release) {  // one thread is enough: WGMMA of all four warps used everything of the slot
      mb_arrive_t0(&sm.empty[prev], t);
      if (CL > 1) mb_arrive_peer_t0(&sm.empty[prev], st.peer, t);
    }
  };
  for (u32 c = 0; c < nk; ++c) {
    const u32 slot = st.slot;
    mb_wait(&sm.full[slot], st.ph_f >> slot & 1);
    st.ph_f ^= 1u << slot;
    const u8* wb = wgt_slot(slot);
    const uint4* wv = (const uint4*)(wb + (wg * MB) * 4096) + t;
    // a word holds 4 blocks of 64 rows; 128-row parts take the half f.w & 1 of it
    const u32 sc =
        ((const u32*)(wb + ROWS * 64 + wg * MB / 4 * 512))[t] >> (wg * MB % 4 * 8 + (ROWS == 128 ? (f.w & 1) * 16 : 0));
    Lut l[MB][2];
    UNROLL for (int m = 0; m < MB; ++m) UNROLL for (int h = 0; h < 2; ++h) l[m][h] = lut_of(sc >> (m * 8 + h * 4) & 15);
    const u64 desc0 = (1ull << 62) | (64ull << 32) | ((saddr(act_slot(slot)) >> 4) & 0x3fff);
    uint4 r[MB];
    UNROLL for (int g = 0; g < 4 / GP; ++g) {
      const int cur = g & 1;
      if (QUEUE && (g || c)) wait_group(g == 1 && c, false);
      UNROLL for (int i = 0; i < GP; ++i) {
        const int k = g * GP + i;
        UNROLL for (int m = 0; m < MB; ++m) {
          if ((k & 1) == 0) r[m] = wv[m * 256 + (k >> 1) * 128];
          fp4_to_e4m3(k & 1 ? r[m].z : r[m].x, l[m][0], a[cur][i][m][0], a[cur][i][m][2]);
          fp4_to_e4m3(k & 1 ? r[m].w : r[m].y, l[m][1], a[cur][i][m][1], a[cur][i][m][3]);
        }
      }
      UNROLL for (int i = 0; i < GP * MB; ++i) pin(st.never, a[cur][i / MB][i % MB]);
      if (!QUEUE && (g || c)) wait_group(g == 0, true);
      fence_acc<N>(acc);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      UNROLL for (int i = 0; i < GP; ++i) UNROLL for (int m = 0; m < MB; ++m)
          Mma<N>::fma(desc0 + (g * GP + i) * 2, a[cur][i][m], acc[m]);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      fence_acc<N>(acc);
    }
    prev = slot;
    st.slot = slot + 1 == S ? 0 : slot + 1;
  }
  wait_group(true, true);
  fence_acc<N>(acc);
  if (f.type)
    epilogue_down<N>(p, sm, f, b, wg, t, acc);
  else if constexpr (N <= 32)
    epilogue_up_warp<N>(p, sm, f, b, wg, t, acc);
  else
    epilogue_up<N>(p, sm, f, b, wg, t, acc);
}

INL void consumer(const Params& p, Smem& sm, const int wg, const int t, const u32 cta) {
  Cons st = {0, 0, sm.never, 1 - cta};
  u32 b = 0, ph_i = 0;
  while (true) {
    mb_wait(&sm.info_bar[b], ph_i >> b & 1);
    ph_i ^= 1u << b;
    const Info& f = sm.info[b];
    if (f.type == 2) break;
#if MOE_TILE == 32
    if (f.rows == 16)
      consume<16>(p, sm, st, f, b, wg, t);
    else
      consume<32>(p, sm, st, f, b, wg, t);
#elif MOE_TILE == 256
    if (f.rows == 256)
      consume<256>(p, sm, st, f, b, wg, t);
    else if (f.rows == 224)
      consume<224>(p, sm, st, f, b, wg, t);
    else if (f.rows == 192)
      consume<192>(p, sm, st, f, b, wg, t);
    else
      consume<160>(p, sm, st, f, b, wg, t);
#else
    if (f.rows == 64)
      consume<64>(p, sm, st, f, b, wg, t);
    else if (f.rows == 96)
      consume<96>(p, sm, st, f, b, wg, t);
    else
      consume<128>(p, sm, st, f, b, wg, t);
#endif
    if (f.type == 0) {  // the barrier orders the warpgroup's stores before thread 0's release
      bar_wg(1 + wg);
      if (t == 0) {
        fence_gpu();
        atomicAdd(&p.ctl->part[f.tile].done, 1u);
      }
    }
    b ^= 1;
  }
}

// Several of these can run at the same time, see _call in the python file. finished: counts the CTAs of this launch
// that are done. prev, prev_ctas: the counter and the CTAs of the launch before, or null. A launch with prev does not
// wait for that one (its inputs are ready, as the first launch lets the next one start only after its own wait), so it
// takes the SMs which the one before did not ask for or has left. It ends after the one before.
extern "C" __global__ __launch_bounds__(WGS * 128 + 128, 1) void moe_stream(
    const u8* w13,
    const u8* w2,
    const u8* xq,
    const float* sx,
    u32* amax,
    u16* act,
    u8* qact,
    float* qs,
    u16* y,
    Ctl* ctl,
    const Entry* ent,
    u32* finished,
    const u32* prev,
    u32 prev_ctas,
    const u32* ymap,
    u16* stg0,
    u16* stg1,
    u16* stg2,
    u16* stg3,
    const i64* ep,
    u32* rdy,
    const u8* xg,
    const float* xa,
    const i64* rf,
    const u32* rowp,
    const u32* slot,
    Ctl* ctl0,
    u32 np,
    u32 a1,
    u32 a2,
    u32 a3) {
  const Params p = {w13, w2,  xq, sx, amax, act,  qact, qs,   y,  ctl, ent, prev, ymap, {stg0, stg1, stg2, stg3},
                    ep,  rdy, xg, xa, rf,   rowp, slot, ctl0, np, a1,  a2,  a3};
  Smem& sm = *(Smem*)(smem_raw + RING);
  const int t = threadIdx.x;
  const u32 cta = CL > 1 ? cluster_rank() : 0;
  if (t == 0) {
    sm.never = 0;
    for (int i = 0; i < S; ++i) {
      mb_init(&sm.full[i], 1);
      mb_init(&sm.empty[i], WGS * CL);
    }
    for (int i = 0; i < 2; ++i) {
      mb_init(&sm.info_bar[i], 1);
      mb_init(&sm.box_bar[i], 1);
    }
    if (cta == 1) {
      mb_expect(&sm.box_bar[0], 4);
      mb_expect(&sm.box_bar[1], 4);
    }
  }
  __syncthreads();
  if (CL > 1) cluster_sync();
  if (t >= WGS * 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (t == WGS * 128)
      producer(p, sm, cta);
    else if (t >= WGS * 128 + 32)
      quantiser(p, t & 31);
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
    consumer(p, sm, t >> 7, t & 127, cta);
  }
  if (CL > 1) cluster_sync();  // the peer may still signal into this CTA's shared memory
  fence_gpu();
  __syncthreads();
  if (t == 0) {
    if (prev && blockIdx.x == 0) {  // all CTAs of the launch before have started, so this ends
      u32 n;
      do {
        asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(n) : "l"(prev) : "memory");
      } while (n != prev_ctas);
    }
    atomicAdd(finished, 1u);
  }
}

// ------------------------------------------------------------------------------------------------ 4. out[i] = sum_k
// w[m,k] * staging[i][k], fixed k order
struct SumP {
  const u16* stg;
  const int* ids;
  const float* w;
  u16* out;
  i64* ep;
  const i64* done;
  i64* dn[4];
  int mr, me;
};
extern "C" __global__ __launch_bounds__(VT) void moe_sum(
    const u16* stg,
    const int* ids,  // ids, w: of this rank's rows
    const float* w,
    u16* out,
    i64* ep,
    const i64* done,
    i64* dn0,
    i64* dn1,
    i64* dn2,
    i64* dn3,
    int mr,
    int me,
    const u32* c_done,
    u32 nc) {
  const SumP sp = {stg, ids, w, out, ep, done, {dn0, dn1, dn2, dn3}, mr, me};
  const int t = threadIdx.x;
  pdl_wait();  // the last moe_stream launch has completed (it ends after the ones before): this rank's staging writes
               // are performed
  const i64 e = __ldcg(sp.ep + 1);
  if (blockIdx.x == 0 && t == 0) {  // tell every owner that this rank's partials are in its staging
    __threadfence_system();
    UNROLL for (int j = 1; j <= 4; ++j) st_flag_sys(sp.dn[(sp.me + j) & 3] + sp.me, e);
  }
  if (t == 0)
    for (int r = 0; r < 4; ++r)
      wait_flag(sp.done + r, e);
  __syncthreads();
  // Persistent grid; all loads of a row are issued at once (slots of ids < 0 are read too and dropped), so a row costs
  // one memory latency.
  for (int i = blockIdx.x; i < sp.mr; i += gridDim.x) {
    int id[TOPK];
    float wt[TOPK];
    uint4 in[TOPK][2];
    UNROLL for (int k = 0; k < TOPK; ++k) {
      const uint4* s = (const uint4*)(sp.stg + ((u64)i * TOPK + k) * H) + t;
      in[k][0] = __ldcg(s);
      in[k][1] = __ldcg(s + VT);
    }
    UNROLL for (int k = 0; k < TOPK; ++k) {
      id[k] = sp.ids[i * TOPK + k];
      wt[k] = sp.w[i * TOPK + k];
    }
    float v[16];
    UNROLL for (int j = 0; j < 16; ++j) v[j] = 0.f;
    UNROLL for (int k = 0; k < TOPK; ++k) if (id[k] >= 0) {
      const u32 a[8] = {in[k][0].x, in[k][0].y, in[k][0].z, in[k][0].w, in[k][1].x, in[k][1].y, in[k][1].z, in[k][1].w};
      UNROLL for (int j = 0; j < 8; ++j) {
        v[2 * j] += wt[k] * bf_lo(a[j]);
        v[2 * j + 1] += wt[k] * bf_hi(a[j]);
      }
    }
    uint4* o = (uint4*)(sp.out + (u64)i * H) + t;
    o[0] = make_uint4(pack_bf16(v[0], v[1]), pack_bf16(v[2], v[3]), pack_bf16(v[4], v[5]), pack_bf16(v[6], v[7]));
    o[VT] =
        make_uint4(pack_bf16(v[8], v[9]), pack_bf16(v[10], v[11]), pack_bf16(v[12], v[13]), pack_bf16(v[14], v[15]));
  }
  if (blockIdx.x == 0 && t == 0) {  // ends the call: ep[0] is read by moe_comm (done before the grids above end, but
                                    // nothing says so) and by them
    u32 n;
    do {
      asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(n) : "l"(c_done) : "memory");
    } while (n != nc);
    sp.ep[0] = e;
  }
}
