/**
 * \file fused_comm_moe/decode_sm90.cuh
 * \brief DeepSeek-V4.1-Flash routed experts of one rank of an EP4 group on SM90 (decode rows), with the
 * expert-parallel gather and combine fused into the expert kernels.
 *
 * MXFP4 weights in the layout of prepare_decode_weights() (ops/communication/dsv41_fused_comm_moe.py), E4M3
 * activations quantised per row. ptxas schedules the GEMM loop fragilely (extra code in the consumer costs
 * 5-20 %), so the communication lives in the small kernels around it and in the act warps.
 * Five kernels, PDL-chained:
 *   route_kernel    1 CTA, first: the slot and tile tables from bitmaps, + per slot the address of its down row in
 *                   the owner's staging; then the flag ep[1] = ep[0] + 1, for the kernels that read the tables.
 *   push_kernel     m_r CTAs, next to route: own row -> E4M3 (448 / amax, satfinite RN), in the K-permuted 16-byte
 *                   chunk order, + fp32 amax, into the symmetric gathered buffer of every rank hosting one of the
 *                   row's experts, then one system fence and the row's flag (= call epoch) on all ranks.
 *   scatter_kernel  M CTAs: after route's flag and the row's flag, a gathered row into the K-major operand layout of
 *                   its local slots.
 *   moe_kernel      persistent warp-specialised expert kernel; the down epilogue (router weight applied, bf16) stores
 *                   into a small local ring (p.dnf: NEPI items per CTA), and the act warps, idle by then, copy each
 *                   finished item in whole 128-byte lines to the OWNER ranks' symmetric staging[row][k] over NVLink.
 *   sum_kernel      m_r CTAs: loads what other ranks have already completed while it waits for the moe grid; then
 *                   CTA 0 tells the peers that this rank's partials are complete, each CTA loads the rest, and sums
 *                   the slots of its row in fixed k order, fp32 -> bf16. CTA 0 ends the epoch.
 * Epochs: flags hold the 64-bit call number, 0 = never set; ep[0] = last finished call (sum), ep[1] = last routed
 * call (route). A flag passes from its call on. No atomics on data.
 * Waits: route waits for nothing and is resident before push can launch; push is resident before scatter can
 * launch. Every other flag is set by another rank's progress. Each grid ends after the one before it
 * (griddepcontrol.wait), so the end of sum covers all five.
 * Coverage: sm_90a; 96 local experts of hidden 5120 / intermediate 2304, top-6 with distinct ids per row (-1 = no
 * expert), 4 ranks, at most 2048 rows per call in all.
 */
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace sglang {
namespace dsv41_fused_comm_moe_decode {

constexpr int H = 5120, I = 2304, NE = 96, TOPK = 6;
constexpr int KBU = H / 128, KBD = I / 128;  // K blocks per up / down tile: 40 / 18
constexpr int SUB = 2, CWG = 2 * SUB;        // 128-row blocks per weight tile, consumer warpgroups (64 rows each)
constexpr int TU = 2 * I / (128 * SUB), TD = H / (128 * SUB);  // weight tiles per expert: 18 / 20
constexpr int WBYTES = 8192, OBYTES = 256, BLK = WBYTES + OBYTES;
constexpr int TMAX = 64;                       // token slots per tile
constexpr int MAXM = 2048;                     // rows per call of the chain
constexpr int MAXT = NE + TOPK * MAXM / TMAX;  // tiles per call
constexpr int STAGES = 8;
constexpr int XST = TMAX * 128, WST = SUB * BLK;  // ring stage: token operand, weights
constexpr int NEPI = 3;
static_assert(STAGES <= KBD, "the header slots below are reused every second tile");
constexpr int SM_X = 0, SM_W = SM_X + STAGES * XST, SM_HDR = SM_W + STAGES * WST;  // 2 x 64 per-token factors
constexpr int SM_DESC = SM_HDR + 2 * TMAX * 4, SM_EPI = SM_DESC + STAGES * 16;
constexpr int CW = 4 * CWG, EPI_BYTES = CW * TMAX * 4 + 16;  // per-warp row maxima, descriptor
constexpr int SM_Q = SM_EPI + NEPI * EPI_BYTES;              // act warps: 448 / amax per token
constexpr int SM_FLAG = SM_Q + TMAX * 4, SM_TILES = SM_FLAG + 16, SM_BAR = SM_TILES + MAXT * 16;
constexpr int NBAR = 2 * STAGES + 2 * NEPI;
constexpr int SMEM_BYTES = SM_BAR + NBAR * 8 + 1024;
static_assert(SMEM_BYTES <= 227 * 1024);
constexpr int W_PROD = CW, W_ACT = CW + 1, ACT = 3 * 32, NTHREADS = CW * 32 + 32 + ACT;
constexpr long long SPIN_CAP = 1LL << 26;

struct Tile {
  int e, base, n, grp;
};  // expert, first slot, slots, first tile of the expert | tiles << 16

struct Params {
  const uint8_t* w13;
  const uint8_t* w2;
  const float* r13;
  const float* r2;  // weights, per-expert residual factors
  const __nv_bfloat16* x;
  const int* ids;
  const float* tw;
  __nv_bfloat16* out;
  uint32_t* pos;
  float* rw;
  float* hx;
  float* ha;
  float* amax;
  int* misc;
  int* cnt;
  int* ready;
  Tile* tiles;
  uint8_t* xq;
  __nv_bfloat16* actf;
  uint8_t* actq;
  unsigned long long* sptr;
  int M, id0;
  const uint8_t* xg8;
  const float* xam;
  const int64_t* rflag;
  int64_t* ep;
  __nv_bfloat16* stg0;
  __nv_bfloat16* stg1;
  __nv_bfloat16* stg2;
  __nv_bfloat16* stg3;
  uint8_t* xg[4];
  float* xa[4];
  int64_t* rf[4];
  int mr, a0, a1, a2, a3, me;
  __nv_bfloat16* dnf;
};
// misc: [0] tiles, [1] claim counter

__device__ __forceinline__ uint32_t su(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(n));
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t ph) {
  asm volatile(
      "{\n.reg .pred P1;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra DONE_%=;\nbra "
      "WAIT_%=;\nDONE_%=:\n}" ::"r"(a),
      "r"(ph)
      : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory");
}
__device__ __forceinline__ void mbar_arrive_tx(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk(uint32_t dst, const void* src, uint32_t n, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src),
               "r"(n),
               "r"(bar)
               : "memory");
}
__device__ __forceinline__ void bulk_hint(uint32_t dst, const void* src, uint32_t n, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::
          "r"(dst),
      "l"(src),
      "r"(n),
      "r"(bar),
      "l"(pol)
      : "memory");
}
__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t policy_normal() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_unchanged.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ void bar_sync(int id, int n) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int N>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_release(int* p, int v) {
  asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t prmt(uint32_t lo, uint32_t hi, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(lo), "r"(hi), "r"(sel));
  return r;
}
// K-major shared-memory operand with 128-byte swizzle
__device__ __forceinline__ uint64_t desc128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3FFF) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ uint32_t pack_fp8x4(float a, float b, float c, float d) {
  const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return (uint32_t)lo | ((uint32_t)hi << 16);
}

__device__ __forceinline__ void wgmma_rs(const uint32_t* a, uint64_t db, float (&d)[8], int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, "
      "p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_rs(const uint32_t* a, uint64_t db, float (&d)[16], int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1;\n}\n"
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
        "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_rs(const uint32_t* a, uint64_t db, float (&d)[32], int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, "
      "%35}, %36, p, 1, 1;\n}\n"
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
        "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}

// ------------------------------------------------------------------------------------------------ routing
// Slots of an expert in (row, k) order; experts by descending count (hot ones first, small ones fill the tail).
// One bit per (expert, row): a slot's rank is the number of bits before its own (the ids of a row are distinct).
__global__ void __launch_bounds__(1024, 1) route_kernel(const Params p) {
  constexpr int NT = 1024, NWD = (MAXM + 31) / 32, MAXG = (MAXM * TOPK + NT - 1) / NT;
  __shared__ uint32_t bm[NE][NWD];
  __shared__ uint16_t pre[NE][NWD];
  __shared__ int cnt[NE], base[NE], t0[NE], ts[NE];
  __shared__ float inv[NE];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, numel = p.M * TOPK, nwd = (p.M + 31) >> 5;
  device::PDLTriggerSecondary<true>();  // push reads x and ids, both older than this grid
  int ev[MAXG];
  float tv[MAXG];
#pragma unroll
  for (int g = 0; g < MAXG; ++g) {
    const int f = g * NT + tid;
    ev[g] = f < numel ? __ldg(p.ids + f) - p.id0 : -1;
    tv[g] = f < numel ? __ldg(p.tw + f) : 0.f;
  }
  for (int i = tid; i < NE * NWD; i += NT)
    (&bm[0][0])[i] = 0;
  if (tid < NE) base[tid] = t0[tid] = 0;
  if (tid < MAXT) {
    p.cnt[tid] = 0;
    p.ready[tid] = 0;
  }
  if (tid == 0) p.misc[1] = 0;
  for (int i = tid; i < numel + 4 * NE; i += NT)
    p.amax[i] = 0.f;
  __syncthreads();
#pragma unroll
  for (int g = 0; g < MAXG; ++g) {
    const int row = (g * NT + tid) / TOPK;
    if ((unsigned)ev[g] < (unsigned)NE) atomicOr(&bm[ev[g]][row >> 5], 1u << (row & 31));
  }
  __syncthreads();
#pragma unroll 1
  for (int e = warp; e < NE; e += NT / 32) {
    int run = 0;
#pragma unroll 1
    for (int h = 0; h < nwd; h += 32) {
      const int c = __popc(bm[e][h + lane]), s = device::warp::inclusive_sum(c, lane);
      pre[e][h + lane] = (uint16_t)(run + s - c);
      run += device::warp::broadcast(s, 31);
    }
    if (lane == 0) cnt[e] = run;
  }
  __syncthreads();
  if (tid < 10 * NE) {  // position of expert e in the order by count: 10 threads per expert
    const int part = tid / NE, e = tid - part * NE, c = cnt[e];
    int b = 0, t = 0;
#pragma unroll
    for (int i = 0; i < 10; ++i) {
      const int o = part * 10 + i;
      if (o < NE) {
        const int co = cnt[o];
        if (co > c || (co == c && o < e)) {
          b += (co + 3) & ~3;
          t += (co + TMAX - 1) / TMAX;
        }
      }
    }
    atomicAdd(&base[e], b);
    atomicAdd(&t0[e], t);
    if (part == 0) {
      const int nt = (c + TMAX - 1) / TMAX, sz = nt ? (((c + nt - 1) / nt) + 3) & ~3 : 4;
      ts[e] = sz;
      inv[e] = 1.0f / (float)sz;
    }
  }
  __syncthreads();
  if (tid < NE) {
    const int c = cnt[tid], sz = ts[tid], nt = (c + TMAX - 1) / TMAX, t = t0[tid], b = base[tid];
    for (int j = 0; j < nt; ++j)
      p.tiles[t + j] = Tile{tid, b + j * sz, min(sz, c - j * sz), t | (nt << 16)};
  }
  if (warp == 3) {
    int s = 0;
#pragma unroll
    for (int i = 0; i < 3; ++i)
      s += (cnt[lane * 3 + i] + TMAX - 1) / TMAX;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1)
      s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) p.misc[0] = s;
  }
#pragma unroll
  for (int g = 0; g < MAXG; ++g) {
    const int f = g * NT + tid, m = f / TOPK, e = ev[g];
    if (f >= numel) break;
    uint32_t v = 0xffffffffu;
    if ((unsigned)e < (unsigned)NE) {
      const int r = pre[e][m >> 5] + __popc(bm[e][m >> 5] & ((1u << (m & 31)) - 1u)), sz = ts[e];
      const int j = (int)(((float)r + 0.5f) * inv[e]), row = r - j * sz, n = min(sz, cnt[e] - j * sz),
                b = base[e] + j * sz;
      v = (uint32_t)(b >> 2) | ((uint32_t)row << 16) | ((uint32_t)(n - 1) << 24);
      p.rw[b + row] = tv[g];
      // where the slot's down row goes: the owner rank's staging row (local row * 6 + k)
      const int ow = (m >= p.a1) + (m >= p.a2) + (m >= p.a3), lf = f - TOPK * (ow == 0   ? 0
                                                                               : ow == 1 ? p.a1
                                                                               : ow == 2 ? p.a2
                                                                                         : p.a3);
      p.sptr[b + row] = (unsigned long long)((ow == 0   ? p.stg0
                                              : ow == 1 ? p.stg1
                                              : ow == 2 ? p.stg2
                                                        : p.stg3) +
                                             (size_t)lf * H);
    }
    p.pos[f] = v;
  }
  __syncthreads();
  if (tid == 0) {  // everything this grid wrote is visible before the flag
    const int64_t e = __ldcg(p.ep) + 1;
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(p.ep + 1), "l"(e) : "memory");
  }
}

// ------------------------------------------------------------------------------------------------ gather (push +
// scatter)
__device__ __forceinline__ int64_t ld_acquire_sys(const int64_t* p) {
  int64_t v;
  asm volatile("ld.acquire.sys.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_flag_sys(int64_t* p, int64_t v) {
  asm volatile("st.relaxed.sys.global.b64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
// Flags of calls before e wait.
__device__ __forceinline__ void wait_flag(const int64_t* f, int64_t e) {
  long long c = 0;
  while (ld_acquire_sys(f) < e) {
    if (++c > (1LL << 31)) asm volatile("trap;");
    if (c > 64) __nanosleep(64);
  }
}
__device__ __forceinline__ int64_t ld_relaxed_gpu(const int64_t* p) {
  int64_t v;
  asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int64_t ld_acquire_gpu(const int64_t* p) {
  int64_t v;
  asm volatile("ld.acquire.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
// One thread, before its CTA reads the tables of route_kernel (resident since before its dependents). Returns the call.
__device__ __forceinline__ int64_t wait_route(const int64_t* ep) {
  const int64_t e = __ldcg(ep) + 1;
  int64_t v;
  long long c = 0;
  do {
    v = ld_acquire_gpu(ep + 1);
    if (++c > (1LL << 31)) asm volatile("trap;");
  } while (v != e);
  return e;
}

// push: own row i (global row a0 + i) -> E4M3 (448 / amax, satfinite RN). Gathered row layout: 16-byte chunk c of K
// block kb at kb * 128 + c * 16 = model columns 128 kb + 32 q + 4 c + [0, 4), q < 4 (the K permutation of the weights,
// before the per-slot swizzle).
__global__ void __launch_bounds__(160) push_kernel(const Params p) {
  __shared__ float wm[5];
  device::PDLTriggerSecondary<true>();  // scatter's CTAs may come up
  const int i = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (i >= p.mr) {
    device::PDLWaitPrimary<true>();
    return;
  }
  const size_t g = (size_t)(p.a0 + i);
  int dm = 0;  // ranks hosting one of the row's experts: only they get the row
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    const int id = __ldg(p.ids + g * TOPK + k);
    if (id >= 0) dm |= 1 << (id / NE);
  }
  const uint2* src = reinterpret_cast<const uint2*>(p.x + (size_t)i * H) + (tid >> 3) * 32 + (tid & 7);
  float v[2][16];
  float a = 0.f;
  uint2 raw[2][4];
#pragma unroll
  for (int c = 0; c < 8; ++c)
    raw[c >> 2][c & 3] = __ldg(src + (c >> 2) * 640 + (c & 3) * 8);
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    const uint32_t w[2] = {raw[c >> 2][c & 3].x, raw[c >> 2][c & 3].y};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float f = __uint_as_float((j & 1) ? (w[j >> 1] & 0xffff0000u) : (w[j >> 1] << 16));
      v[c >> 2][(c & 3) * 4 + j] = f;
      a = fmaxf(a, fabsf(f));
    }
  }
#pragma unroll
  for (int o = 1; o < 32; o <<= 1)
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
  if (lane == 0) wm[warp] = a;
  __syncthreads();
  a = fmaxf(fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3])), wm[4]);
  const float q = a > 0.f ? 448.0f / a : 1.0f;
  uint4 o[2];
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      w[j] = pack_fp8x4(v[c][4 * j] * q, v[c][4 * j + 1] * q, v[c][4 * j + 2] * q, v[c][4 * j + 3] * q);
    o[c] = make_uint4(w[0], w[1], w[2], w[3]);
  }
  const size_t off = g * H + (size_t)(tid >> 3) * 128 + (tid & 7) * 16;
#pragma unroll
  for (int j = 1; j <= 4; ++j) {  // peers first
    const int d = (p.me + j) & 3;
    if (dm >> d & 1) {
      *reinterpret_cast<uint4*>(p.xg[d] + off) = o[0];
      *reinterpret_cast<uint4*>(p.xg[d] + off + 20 * 128) = o[1];
      if (tid == 0) p.xa[d][g] = a;
    }
  }
  __syncthreads();
  if (tid == 0) {
    const int64_t e = __ldcg(p.ep) + 1;
    __threadfence_system();  // cumulative: the CTA's row stores (ordered by the barrier) before the flags
#pragma unroll
    for (int j = 1; j <= 4; ++j)
      st_flag_sys(p.rf[(p.me + j) & 3] + g, e);  // every rank (ids may disagree on garbage inputs)
  }
  device::PDLWaitPrimary<true>();  // route: this grid's completion then covers it
}

// scatter: gathered row m, after its flag, -> each of its local slots (K-major, 128-byte swizzle) + the slot's scale
// factor.
__global__ void __launch_bounds__(160) scatter_kernel(const Params p) {
  const int m = blockIdx.x, tid = threadIdx.x;
  const int64_t e = tid == 0 ? wait_route(p.ep) : 0;
  __syncthreads();
  device::PDLTriggerSecondary<true>();  // the moe kernel may start
  uint32_t v[TOPK];
  bool any = false;
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    v[k] = __ldcg(p.pos + m * TOPK + k);
    any |= v[k] != 0xffffffffu;
  }
  if (!any) {
    device::PDLWaitPrimary<true>();
    return;
  }  // rows without a local expert are not sent here
  if (tid == 0) wait_flag(p.rflag + m, e);
  __syncthreads();
  const uint8_t* s = p.xg8 + (size_t)m * H + (size_t)(tid >> 3) * 128 + (tid & 7) * 16;
  const uint4 o0 = __ldcg(reinterpret_cast<const uint4*>(s)), o1 = __ldcg(reinterpret_cast<const uint4*>(s + 20 * 128));
  const float a = __ldcg(p.xam + m), sc = a > 0.f ? a * (1.0f / 448.0f) : 1.0f;
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    if (v[k] == 0xffffffffu) continue;
    const int b = (v[k] & 0xffff) << 2, row = (v[k] >> 16) & 0xff, n = (v[k] >> 24) + 1;
    if (tid == 0) p.hx[b + row] = sc * __ldg(p.r13 + (__ldg(p.ids + m * TOPK + k) - p.id0));
    uint8_t* dst = p.xq + (size_t)b * H + row * 128;
    const int kb = tid >> 3, c = (tid & 7) ^ (row & 7);
    *reinterpret_cast<uint4*>(dst + (size_t)kb * n * 128 + c * 16) = o0;
    *reinterpret_cast<uint4*>(dst + (size_t)(kb + 20) * n * 128 + c * 16) = o1;
  }
  device::PDLWaitPrimary<true>();  // push (and through it route): moe's wait then covers them
}

// ------------------------------------------------------------------------------------------------ the GEMMs
// One K block of 64 weight rows for one thread (lane q = lane % 4 of its row pair): words (j, i) = weights of row r + 8
// i, operand columns 32 j + {4 q + [0, 4), 16 + 4 q + [0, 4)}. The K order inside a block is permuted (operand column
// 16 c + 4 q + e = model column 32 q + 4 c + e) so that the 32 weights a thread holds of one row share one ue8m0 scale.
// Bits: magnitude codes in the low 3 bits of each nibble, signs at bit 7 (low half) / 3 (high half) of the byte they
// end up in. off: the two rows' 4-bit exponent offsets. FP4 x 2^(off - 6) is exact in E4M3.
__device__ __forceinline__ void decode(const uint4& a, const uint4& b, uint32_t off, uint32_t (&o)[16]) {
  const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  const uint32_t f[2] = {off & 15u, off >> 4};
  uint32_t lo[2], hi[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    lo[i] = f[i] * 0x08080800u + 0x0c080000u;
    hi[i] = f[i] * 0x08080808u + 0x1c181410u;
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t m = w[i] & 0x77777777u;
    o[i + (i & ~1)] = prmt(lo[i & 1], hi[i & 1], m) | (w[i] & 0x80808080u);
    o[i + (i & ~1) + 2] = prmt(lo[i & 1], hi[i & 1], m >> 16) | ((w[i] << 4) & 0x80808080u);
  }
}

struct Ring {
  int s;
  uint32_t ph;
  __device__ __forceinline__ void next() {
    if (++s == STAGES) {
      s = 0;
      ph ^= 1;
    }
  }
};

// One loop for the three token widths (16 / 32 / 64, nc = 0 / 1 / 2) on one accumulator array: with a copy of the loop
// per width ptxas does not share registers between them and serialises every WGMMA (C7512).
__device__ __forceinline__ void
mainloop(uint32_t sb, const uint8_t* smem, Ring& rg, int KB, float (&acc)[32], int nc, int w, int wt, int lane) {
  uint32_t A0[16], A1[16];  // decode into one set while the previous K block multiplies from the other
  uint32_t prev = 0;
  auto step = [&](uint32_t (&A)[16], int kb) {
    mbar_wait(sb + SM_BAR + 8 * rg.s, rg.ph);
    const uint8_t* ws = smem + SM_W + rg.s * WST;
    const uint4* wp = reinterpret_cast<const uint4*>(ws + (w >> 1) * BLK + (w & 1) * 4096) + (wt * 2);
    const uint4 a = wp[0], b = wp[1];
    const uint32_t off = (ws + (w >> 1) * BLK + WBYTES)[(w & 1) * 128 + wt];
    decode(a, b, off, A);
#pragma unroll
    for (int i = 0; i < 16; ++i)
      asm volatile("" : "+r"(A[i])::"memory");
    wg_fence();
    const uint64_t db = desc128(sb + SM_X + rg.s * XST);
    if (nc == 0) {
#pragma unroll
      for (int k = 0; k < 4; ++k)
        wgmma_rs(A + 4 * k, db + 2 * k, reinterpret_cast<float (&)[8]>(acc), kb | k);
    } else if (nc == 1) {
#pragma unroll
      for (int k = 0; k < 4; ++k)
        wgmma_rs(A + 4 * k, db + 2 * k, reinterpret_cast<float (&)[16]>(acc), kb | k);
    } else {
#pragma unroll
      for (int k = 0; k < 4; ++k)
        wgmma_rs(A + 4 * k, db + 2 * k, acc, kb | k);
    }
    wg_commit();
    if (kb > 0) {
      wg_wait<1>();
      if (lane == 0) mbar_arrive(prev);
    }
    prev = sb + SM_BAR + 8 * (STAGES + rg.s);
    rg.next();
  };
#pragma unroll 1
  for (int kb = 0; kb < KB; kb += 2) {
    step(A0, kb);
    step(A1, kb + 1);
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < 32; ++i)
    asm volatile("" : "+f"(acc[i])::"memory");
  if (lane == 0) mbar_arrive(prev);
}

template <int NT>
__device__ __forceinline__ void epilogue(
    const Params& p,
    uint32_t sb,
    uint8_t* smem,
    const float (&acc)[32],
    int es,
    uint32_t eph,
    const int4 d,
    int w,
    int wt,
    int lane) {
  // d: type (0 up, 1 down) | header slot << 1, weight tile, tile id, slots | base << 8
  const int wl = wt >> 5, q = lane & 3, pr = lane >> 2, n = d.w & 0xff, base = d.w >> 8;
  const float* hs = reinterpret_cast<const float*>(smem + SM_HDR) + (d.x >> 1) * TMAX;
  const bool down = d.x & 1;
  float sc[NT / 4];
#pragma unroll
  for (int j = 0; j < NT / 4; ++j)
    sc[j] = hs[8 * (j >> 1) + 2 * q + (j & 1)];
  if (!down) {
    // up: rows r / r + 8 of this thread are the gate / up outputs of one channel
    const int ch = d.y * 64 * SUB + 32 * w + 8 * wl + pr;
    float am[NT / 4];
#pragma unroll
    for (int j = 0; j < NT / 4; ++j) {
      const int i = 4 * (j >> 1) + (j & 1), t = 8 * (j >> 1) + 2 * q + (j & 1);
      const float g = fminf(acc[i] * sc[j], 10.0f), u = fminf(fmaxf(acc[i + 2] * sc[j], -10.0f), 10.0f);
      const float v = __fdividef(g, 1.0f + __expf(-g)) * u;
      am[j] = fabsf(v);  // of the unrounded value: a rounded maximum would move every quantisation step of the row
      if (t < n) p.actf[(size_t)(base + t) * I + ch] = __float2bfloat16_rn(v);
    }
#pragma unroll
    for (int o = 4; o < 32; o <<= 1)
#pragma unroll
      for (int j = 0; j < NT / 4; ++j)
        am[j] = fmaxf(am[j], __shfl_xor_sync(0xffffffffu, am[j], o));
    mbar_wait(sb + SM_BAR + 8 * (2 * STAGES + NEPI + es), eph ^ 1);
    float* em = reinterpret_cast<float*>(smem + SM_EPI + es * EPI_BYTES);
    if (lane < 4) {
#pragma unroll
      for (int j = 0; j < NT / 4; ++j)
        em[(w * 4 + wl) * TMAX + 8 * (j >> 1) + 2 * q + (j & 1)] = am[j];
    }
    if (w == 0 && wt == 0) *reinterpret_cast<int4*>(smem + SM_EPI + es * EPI_BYTES + CW * TMAX * 4) = d;
    __syncwarp();
    if (lane == 0) mbar_arrive(sb + SM_BAR + 8 * (2 * STAGES + es));
  } else {
    // down: rows r / r + 8 are two adjacent output columns
    mbar_wait(
        sb + SM_BAR + 8 * (2 * STAGES + NEPI + es), eph ^ 1);  // the act warps have sent this slot's previous item
    const int col = d.y * 128 * SUB + 64 * w + 16 * wl + 2 * pr;
#pragma unroll
    for (int j = 0; j < NT / 4; ++j) {
      const int i = 4 * (j >> 1) + (j & 1), t = 8 * (j >> 1) + 2 * q + (j & 1);
      if (t < n) {
        const __nv_bfloat162 o = __floats2bfloat162_rn(acc[i] * sc[j], acc[i + 2] * sc[j]);
        *reinterpret_cast<__nv_bfloat162*>(
            p.dnf + ((size_t)(blockIdx.x * NEPI + es) * TMAX + t) * (128 * SUB) + (col - d.y * 128 * SUB)) = o;
      }
    }
    if (w == 0 && wt == 0) *reinterpret_cast<int4*>(smem + SM_EPI + es * EPI_BYTES + CW * TMAX * 4) = d;
    __syncwarp();
    if (lane == 0) mbar_arrive(sb + SM_BAR + 8 * (2 * STAGES + es));
  }
}

// Act warps: quantise one finished tile (all up items stored, row maxima complete) for the down GEMM.
__device__ __forceinline__ void quant_tile(const Params& p, uint8_t* smem, const Tile& tl, int tile, int at) {
  float* qs = reinterpret_cast<float*>(smem + SM_Q);
  if (at < tl.n) {
    const float a = __ldcg(p.amax + tl.base + at);
    qs[at] = a > 0.f ? 448.0f / a : 1.0f;
    p.ha[tl.base + at] = (a > 0.f ? a * (1.0f / 448.0f) : 1.0f) * (__ldcg(p.rw + tl.base + at) * __ldg(p.r2 + tl.e));
  }
  bar_sync(1, ACT);
  const int units = KBD * tl.n, c = at & 7;
  constexpr int U = 2;
#pragma unroll 1
  for (int u0 = at >> 3; u0 < units; u0 += (ACT / 8) * U) {
    uint4 v[U][2];
#pragma unroll
    for (int r = 0; r < U; ++r) {
      const int u = u0 + (ACT / 8) * r;
      if (u < units) {
        const int kb = u / tl.n, t = u - kb * tl.n;
        const uint4* s = reinterpret_cast<const uint4*>(p.actf + (size_t)(tl.base + t) * I + kb * 128 + c * 16);
        v[r][0] = __ldcg(s);
        v[r][1] = __ldcg(s + 1);
      }
    }
#pragma unroll
    for (int r = 0; r < U; ++r) {
      const int u = u0 + (ACT / 8) * r;
      if (u < units) {
        const int kb = u / tl.n, t = u - kb * tl.n;
        const float q = qs[t];
        uint32_t w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint4 z = v[r][i >> 1];
          const uint32_t a = (i & 1) ? z.z : z.x, b = (i & 1) ? z.w : z.y;  // two bf16 each
          w[i] = pack_fp8x4(
              __uint_as_float(a << 16) * q,
              __uint_as_float(a & 0xffff0000u) * q,
              __uint_as_float(b << 16) * q,
              __uint_as_float(b & 0xffff0000u) * q);
        }
        *reinterpret_cast<uint4*>(p.actq + (size_t)tl.base * I + (size_t)u * 128 + ((c ^ (t & 7)) << 4)) =
            make_uint4(w[0], w[1], w[2], w[3]);
      }
    }
  }
  bar_sync(1, ACT);
  if (at == 0) {
    asm volatile("fence.proxy.async.global;" ::: "memory");
    __threadfence();
    st_release(p.ready + tile, 1);
  }
}

// Act warps: a finished down item (n slot rows x 256 output columns, local) to the owners, whole 128-byte lines per
// warp and store.
__device__ __forceinline__ void send_down(const Params& p, int es, int wt, int n, int base, int at) {
  constexpr int U = 3;
  const int off = wt * (16 * SUB) + (at & 31);  // 16-byte columns
#pragma unroll 1
  for (int t = at >> 5; t < n; t += 3 * U) {
    uint4 v[U];
    uint4* d[U];
    const uint4* s =
        reinterpret_cast<const uint4*>(p.dnf) + ((size_t)(blockIdx.x * NEPI + es) * TMAX + t) * (16 * SUB) + (at & 31);
#pragma unroll
    for (int r = 0; r < U; ++r)
      if (t + 3 * r < n) {
        d[r] = reinterpret_cast<uint4*>(__ldcg(p.sptr + base + t + 3 * r));
        v[r] = __ldcg(s + 3 * r * (16 * SUB));
      }
#pragma unroll
    for (int r = 0; r < U; ++r)
      if (t + 3 * r < n) d[r][off] = v[r];
  }
}

__device__ __forceinline__ void producer(const Params& p, uint32_t sb, uint8_t* smem, int nt) {
  auto full_bar = [&](int s) { return sb + SM_BAR + 8 * s; };
  auto empty_bar = [&](int s) { return sb + SM_BAR + 8 * (STAGES + s); };
  const Tile* tiles = reinterpret_cast<const Tile*>(smem + SM_TILES);

  const int nup = nt * TU, nitem = nup + nt * TD;
  Ring rg{0, 0};
  bool waited = false;
  const uint64_t pol_w = policy_evict_first(), pol_n = policy_normal();
  int hdr = 0;
  int it = atomicAdd(p.misc + 1, 1);
#pragma unroll 1
  while (it < nitem) {
    const int nxt = atomicAdd(p.misc + 1, 1);
    const bool down = it >= nup;
    const int j = down ? it - nup : it, TW = down ? TD : TU, KB = down ? KBD : KBU;
    const int g = tiles[j / TW].grp, gt = g >> 16, g0 = g & 0xffff, l = j - g0 * TW;
    const int wt = l / gt, tile = g0 + (l - wt * gt);
    const Tile tl = tiles[tile];
    const uint8_t* wsrc = (down ? p.w2 : p.w13) + ((size_t)tl.e * TW + wt) * ((size_t)KB * SUB * BLK);
    const uint8_t* xsrc = down ? p.actq + (size_t)tl.base * I : p.xq + (size_t)tl.base * H;
    const float* hsrc = (down ? p.ha : p.hx) + tl.base;
    const uint32_t hb = (tl.n * 4 + 15) & ~15, xb = tl.n * 128;
    int kb0 = 0;
    if (!waited) {
      device::PDLWaitPrimary<true>();
      waited = true;
    }
    if (down) {
      long long c = 0;
      while (ld_acquire(p.ready + tile) == 0)
        if (++c > SPIN_CAP) asm volatile("trap;");
      asm volatile("fence.proxy.async.global;" ::: "memory");
    }
#pragma unroll 1
    for (int kb = kb0; kb < KB; ++kb) {
      mbar_wait(empty_bar(rg.s), rg.ph ^ 1);
      const uint32_t fb = full_bar(rg.s), ws = sb + SM_W + rg.s * WST;
      uint32_t bytes = SUB * BLK + xb;
      if (kb == 0) {
        *reinterpret_cast<int4*>(smem + SM_DESC + rg.s * 16) =
            make_int4((int)down | (hdr << 1), wt, tile, tl.n | (tl.base << 8));
        bytes += hb;
      }
      mbar_arrive_tx(fb, bytes);
#pragma unroll
      for (int b = 0; b < SUB; ++b)
        bulk_hint(ws + b * BLK, wsrc + ((size_t)b * KB + kb) * BLK, BLK, fb, gt == 1 ? pol_w : pol_n);

      bulk(sb + SM_X + rg.s * XST, xsrc + kb * xb, xb, fb);
      if (kb == 0) bulk(sb + SM_HDR + hdr * TMAX * 4, hsrc, hb, fb);
      rg.next();
    }
    hdr ^= 1;
    it = nxt;
  }
  mbar_wait(empty_bar(rg.s), rg.ph ^ 1);
  reinterpret_cast<int4*>(smem + SM_DESC + rg.s * 16)->x = -1;
  mbar_arrive(full_bar(rg.s));
  if (!waited) device::PDLWaitPrimary<true>();
}

__device__ __forceinline__ void act_warps(const Params& p, uint32_t sb, uint8_t* smem, int at) {
  auto epi_full = [&](int s) { return sb + SM_BAR + 8 * (2 * STAGES + s); };
  auto epi_empty = [&](int s) { return sb + SM_BAR + 8 * (2 * STAGES + NEPI + s); };
  const Tile* tiles = reinterpret_cast<const Tile*>(smem + SM_TILES);
  Ring ep{0, 0};
  volatile int* flag = reinterpret_cast<volatile int*>(smem + SM_FLAG);
#pragma unroll 1
  while (true) {
    mbar_wait(epi_full(ep.s), ep.ph);
    const int4 d = *reinterpret_cast<const int4*>(smem + SM_EPI + ep.s * EPI_BYTES + CW * TMAX * 4);
    if (d.x < 0) break;
    const int n = d.w & 0xff, base = d.w >> 8;
    if (d.x & 1) {
      send_down(p, ep.s, d.y, n, base, at);
      bar_sync(1, ACT);
      if (at == 0) mbar_arrive(epi_empty(ep.s));
      if (++ep.s == NEPI) {
        ep.s = 0;
        ep.ph ^= 1;
      }
      continue;
    }
    if (at < n) {
      const float* em = reinterpret_cast<const float*>(smem + SM_EPI + ep.s * EPI_BYTES);
      float a = 0.f;
#pragma unroll
      for (int w = 0; w < CW; ++w)
        a = fmaxf(a, em[w * TMAX + at]);
      atomicMax(reinterpret_cast<int*>(p.amax) + base + at, __float_as_int(a));
      __threadfence();
    }
    bar_sync(1, ACT);
    if (at == 0) {
      mbar_arrive(epi_empty(ep.s));
      __threadfence();  // the act stores and row maxima of this item
      *flag = atomicAdd(p.cnt + d.z, 1) == TU - 1;
      __threadfence();
    }
    bar_sync(1, ACT);
    if (*flag) quant_tile(p, smem, tiles[d.z], d.z, at);
    bar_sync(1, ACT);
    if (++ep.s == NEPI) {
      ep.s = 0;
      ep.ph ^= 1;
    }
  }
}

__device__ __forceinline__ void consumer(const Params& p, uint32_t sb, uint8_t* smem, int wt, int w, int lane) {
  auto full_bar = [&](int s) { return sb + SM_BAR + 8 * s; };
  auto epi_full = [&](int s) { return sb + SM_BAR + 8 * (2 * STAGES + s); };
  auto epi_empty = [&](int s) { return sb + SM_BAR + 8 * (2 * STAGES + NEPI + s); };
  Ring rg{0, 0}, ep{0, 0};
  float acc[32];
#pragma unroll 1
  while (true) {
    mbar_wait(full_bar(rg.s), rg.ph);
    const int4 d = *reinterpret_cast<const int4*>(smem + SM_DESC + rg.s * 16);
    if (d.x < 0) break;
    const int n = d.w & 0xff;
    const bool down = d.x & 1;
#pragma unroll
    for (int i = 0; i < 32; ++i)
      acc[i] = 0.f;  // ends the live range: the first product overwrites them
    mainloop(sb, smem, rg, down ? KBD : KBU, acc, n <= 16 ? 0 : n <= 32 ? 1 : 2, w, wt, lane);
    if (n <= 16)
      epilogue<16>(p, sb, smem, acc, ep.s, ep.ph, d, w, wt, lane);
    else if (n <= 32)
      epilogue<32>(p, sb, smem, acc, ep.s, ep.ph, d, w, wt, lane);
    else
      epilogue<64>(p, sb, smem, acc, ep.s, ep.ph, d, w, wt, lane);
    if (++ep.s == NEPI) {
      ep.s = 0;
      ep.ph ^= 1;
    }
  }
  mbar_wait(epi_empty(ep.s), ep.ph ^ 1);
  if (w == 0 && wt == 0) reinterpret_cast<int4*>(smem + SM_EPI + ep.s * EPI_BYTES + CW * TMAX * 4)->x = -1;
  __syncwarp();
  if (lane == 0) mbar_arrive(epi_full(ep.s));
}

// Work items, in claim order: [up: tiles of one expert together, 18 weight tiles each] then [down: 20 weight tiles
// each]. No up item waits on anything; a down item waits for its tile's quantisation, which the act warps of the CTA
// that finished the tile's last up item do. So every wait ends, whatever subset of CTAs is running.
__global__ void __launch_bounds__(NTHREADS, 1) moe_kernel(const Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = su(smem);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  auto full_bar = [&](int s) { return sb + SM_BAR + 8 * s; };
  auto empty_bar = [&](int s) { return sb + SM_BAR + 8 * (STAGES + s); };
  auto epi_full = [&](int s) { return sb + SM_BAR + 8 * (2 * STAGES + s); };
  auto epi_empty = [&](int s) { return sb + SM_BAR + 8 * (2 * STAGES + NEPI + s); };
  Tile* tiles = reinterpret_cast<Tile*>(smem + SM_TILES);
  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(full_bar(s), 1);
      mbar_init(empty_bar(s), CW);
    }
    for (int s = 0; s < NEPI; ++s) {
      mbar_init(epi_full(s), CW);
      mbar_init(epi_empty(s), 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    device::PDLTriggerSecondary<true>();
  }
  if (tid == 0) wait_route(p.ep);
  __syncthreads();
  const int nt = __ldcg(p.misc);
  if (tid < nt) {
    const int4 t = __ldcg(reinterpret_cast<const int4*>(p.tiles) + tid);
    tiles[tid] = Tile{t.x, t.y, t.z, t.w};
  }
  __syncthreads();

  if (warp >= W_PROD) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 64;");
    if (warp == W_PROD) {
      if (lane == 0) producer(p, sb, smem, nt);
    } else
      act_warps(p, sb, smem, tid - W_ACT * 32);
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 104;");
    consumer(p, sb, smem, tid & 127, warp >> 2, lane);
  }
}
// ------------------------------------------------------------------------------------------------ combine
struct SumP {
  const __nv_bfloat16* stg;
  const int* ids;
  __nv_bfloat16* out;
  int64_t* ep;
  const int64_t* done;
  int64_t* dn[4];
  int mr, a0, me;
};
__global__ void __launch_bounds__(160) sum_kernel(const SumP p) {
  const int i = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
  int own[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    const int id = i < p.mr ? __ldg(p.ids + (size_t)(p.a0 + i) * TOPK + k) : -1;
    own[k] = id < 0 ? -1 : id / NE;
  }
  uint4 r[TOPK][4];
#pragma unroll
  for (int k = 0; k < TOPK; ++k)
#pragma unroll
    for (int c = 0; c < 4; ++c)
      r[k][c] = make_uint4(0, 0, 0, 0);
  auto load = [&](uint32_t ranks) {
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      if (own[k] < 0 || !(ranks >> own[k] & 1)) continue;
      const uint4* s = reinterpret_cast<const uint4*>(p.stg + (size_t)(i * TOPK + k) * H) + tid;
#pragma unroll
      for (int c = 0; c < 4; ++c)
        r[k][c] = __ldcg(s + c * 160);
    }
  };
  // Peers whose partials of this call are complete already (never waits: this rank has not signalled yet). ep[1] is
  // this call only while it is ep[0] + 1: before route's store (a replay may get here first) and after CTA 0 has ended
  // the call they are equal, and nothing is loaded early. So no flag of an earlier call passes here.
  const int64_t e0 = ld_acquire_gpu(p.ep + 1);
  const bool routed = e0 == ld_relaxed_gpu(p.ep) + 1;  // CTA 0 may be storing ep[0] now: either value is right
  const uint32_t early =
      __ballot_sync(0xffffffffu, lane < 4 && lane != p.me && routed && ld_acquire_sys(p.done + (lane & 3)) >= e0);
  __syncwarp();  // the vote orders no memory: the lanes' reads must follow lanes 0-3's acquires
  load(early);
  device::PDLWaitPrimary<true>();  // the moe grid is complete: its NVLink stores into the owners' staging are performed
  const int64_t e = __ldcg(p.ep + 1);
  if (i == 0 && tid == 0) {
    __threadfence_system();
#pragma unroll
    for (int j = 1; j <= 3; ++j)
      st_flag_sys(p.dn[(p.me + j) & 3] + p.me, e);
  }
  load(1u << p.me);
  if (lane < 4 && lane != p.me) wait_flag(p.done + lane, e);
  __syncwarp();
  load(15u & ~early & ~(1u << p.me));
  if (i < p.mr) {
    float a[4][8];
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
      for (int j = 0; j < 8; ++j)
        a[c][j] = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      if (own[k] < 0) continue;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint32_t w[4] = {r[k][c].x, r[k][c].y, r[k][c].z, r[k][c].w};
#pragma unroll
        for (int j = 0; j < 8; ++j)
          a[c][j] += __uint_as_float((j & 1) ? (w[j >> 1] & 0xffff0000u) : (w[j >> 1] << 16));
      }
    }
    __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)i * H) + 4 * tid;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      union {
        __nv_bfloat162 h[4];
        uint4 u;
      } w;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        w.h[j] = __floats2bfloat162_rn(a[c][2 * j], a[c][2 * j + 1]);
      *reinterpret_cast<uint4*>(o + c * 640) = w.u;
    }
  }
  // Ends the call. Later CTAs of this grid may still read ep[0] for their early load: with e they load nothing early.
  if (i == 0 && tid == 0) asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(p.ep), "l"(e) : "memory");
}

template <class F, class P>
static void launch(F* f, int ctas, int threads, int smem, bool pdl, cudaStream_t stream, const P& p) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)ctas);
  cfg.blockDim = dim3(threads);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  CHECK_CUDA(cudaLaunchKernelEx(&cfg, f, p));
}

}  // namespace dsv41_fused_comm_moe_decode

/// \brief One routed-expert layer call on this rank; returns the bytes `work` needs when `work` is empty.
/// \param x, out this rank's rows. \param ids, tw the routing of all rows.
/// \param ptrs xg[4], xa[4], rf[4], stg[4], dn[4], ep, done (this rank's): device addresses in the symmetric buffers.
/// \param sizes rows per rank; \param me this rank; \param sms SMs of the device.
inline int64_t dsv41_fused_comm_moe_decode_sm90(
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView r13,
    tvm::ffi::TensorView r2,
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView tw,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView work,
    tvm::ffi::Array<int64_t> ptrs,
    tvm::ffi::Array<int64_t> sizes,
    int64_t me,
    int64_t sms) {
  using namespace dsv41_fused_comm_moe_decode;
  using namespace host;
  CHECK_HOST(sizes.size() == 4) << sizes.size();
  int a[5] = {0, 0, 0, 0, 0};
  for (int r = 0; r < 4; ++r)
    a[r + 1] = a[r] + (int)sizes[r];
  const int64_t M = a[4];
  const int64_t slots = M * TOPK + 4 * NE;
  int64_t off = 0;
  uint8_t* base = work.numel() ? static_cast<uint8_t*>(work.data_ptr()) : nullptr;
  auto take = [&](int64_t bytes) {
    uint8_t* q = base + off;
    off += (bytes + 1023) & ~int64_t(1023);
    return q;
  };
  Params p;
  p.misc = (int*)take(64);
  p.cnt = (int*)take(MAXT * 4);
  p.ready = (int*)take(MAXT * 4);
  p.tiles = (Tile*)take(MAXT * 16);
  p.pos = (uint32_t*)take(M * TOPK * 4);
  p.rw = (float*)take(slots * 4);
  p.hx = (float*)take(slots * 4);
  p.ha = (float*)take(slots * 4);
  p.amax = (float*)take(slots * 4);
  p.xq = take(slots * H);
  p.actf = (__nv_bfloat16*)take(slots * I * 2);
  p.actq = take(slots * I);
  p.sptr = (unsigned long long*)take(slots * 8);
  p.dnf = (__nv_bfloat16*)take(sms * NEPI * TMAX * 256 * SUB);
  if (base == nullptr) return off;
  CHECK_HOST(work.numel() >= off && M >= 1 && M <= MAXM && ptrs.size() == 22)
      << M << " rows, " << ptrs.size() << " pointers";
  TensorMatcher({sizes[me], H}).with_dtype<__nv_bfloat16>().with_device<kDLCUDA>().verify(x);
  TensorMatcher({sizes[me], H}).with_dtype<__nv_bfloat16>().with_device<kDLCUDA>().verify(out);
  TensorMatcher({M, TOPK}).with_dtype<int32_t>().with_device<kDLCUDA>().verify(ids);
  TensorMatcher({M, TOPK}).with_dtype<float>().with_device<kDLCUDA>().verify(tw);
  const auto stream = LaunchKernel::resolve_device(ids.device());
  static uint64_t attr_set = 0;  // per device
  const int dev = ids.device().device_id;
  if (!(attr_set >> dev & 1)) {
    CHECK_CUDA(cudaFuncSetAttribute(moe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
    attr_set |= uint64_t(1) << dev;
  }
  auto P8 = [&](int i) { return reinterpret_cast<uint8_t*>(ptrs[i]); };
  const int r = (int)me, mr = (int)sizes[r];
  p.w13 = static_cast<const uint8_t*>(w13.data_ptr());
  p.w2 = static_cast<const uint8_t*>(w2.data_ptr());
  p.r13 = static_cast<const float*>(r13.data_ptr());
  p.r2 = static_cast<const float*>(r2.data_ptr());
  p.x = static_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = static_cast<const int*>(ids.data_ptr());
  p.tw = static_cast<const float*>(tw.data_ptr());
  p.out = nullptr;
  p.M = (int)M;
  p.id0 = r * NE;
  p.xg8 = P8(r);
  p.xam = (const float*)ptrs[4 + r];
  p.rflag = (const int64_t*)ptrs[8 + r];
  p.ep = reinterpret_cast<int64_t*>(ptrs[20]);
  p.stg0 = (__nv_bfloat16*)ptrs[12];
  p.stg1 = (__nv_bfloat16*)ptrs[13];
  p.stg2 = (__nv_bfloat16*)ptrs[14];
  p.stg3 = (__nv_bfloat16*)ptrs[15];
  for (int d = 0; d < 4; ++d) {
    p.xg[d] = P8(d);
    p.xa[d] = (float*)ptrs[4 + d];
    p.rf[d] = (int64_t*)ptrs[8 + d];
  }
  p.mr = mr;
  p.a0 = a[r];
  p.a1 = a[1];
  p.a2 = a[2];
  p.a3 = a[3];
  p.me = r;
  SumP sp;
  sp.stg = (const __nv_bfloat16*)ptrs[12 + r];
  sp.ids = p.ids;
  sp.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  sp.ep = p.ep;
  sp.done = reinterpret_cast<const int64_t*>(ptrs[21]);
  for (int d = 0; d < 4; ++d)
    sp.dn[d] = reinterpret_cast<int64_t*>(ptrs[16 + d]);
  sp.mr = mr;
  sp.a0 = a[r];
  sp.me = r;
  launch(route_kernel, 1, 1024, 0, false, stream, p);  // first kernel: x / ids come from the previous op
  launch(push_kernel, mr > 0 ? mr : 1, 160, 0, true, stream, p);
  launch(scatter_kernel, (int)M, 160, 0, true, stream, p);
  launch(moe_kernel, (int)sms, NTHREADS, SMEM_BYTES, true, stream, p);
  launch(sum_kernel, mr > 0 ? mr : 1, 160, 0, true, stream, sp);
  return off;
}

}  // namespace sglang
