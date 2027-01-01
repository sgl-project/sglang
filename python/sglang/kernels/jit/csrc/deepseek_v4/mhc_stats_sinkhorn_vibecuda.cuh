#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>

#include <cstdint>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace sglang {

// DeepSeek-V4.1 hyper-connection statistics + Sinkhorn boundary.
//
// residual [M, 4, 5120] bf16 is flattened to [M, 20480] and projected against
// the fixed fp32 weight hc_attn_fn[24, 20480]; each row is rescaled by its RMS
// inverse and split into the pre/post gates and the 4x4 comb logits, and comb
// runs 20 column-first Sinkhorn passes. The three fp32 outputs are pre[M,4],
// post[M,4] and comb[M,4,4].
//
// The fp32 weight is projected as a two-term bf16 sum (hi + lo planes), which
// carries ~16 mantissa bits into the MMA so the mixes match the fp32 reference
// well inside the 5e-6 tolerance while the projection stays on tensor cores.

// Fixed serving shape: HC=4 groups of HID=5120, so the flattened row is 20480
// wide and the projection has MIX=NDOT=24 outputs (2 + HC groups of HC).
#define NH 20480
#define HID 5120
#define NDOT 24

using bf16 = bf16_t;

__device__ __forceinline__ void unpack8(uint4 u, float f[8]) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 t = __bfloat1622float2(p[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
  }
}

__device__ __forceinline__ uint4 pack8(const float* f) {
  uint4 u;
  __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    p[i] = __float22bfloat162_rn(make_float2(f[2 * i], f[2 * i + 1]));
  return u;
}

__device__ __forceinline__ float sigmoidf_fast(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

// Stats path v2 (mid-M split-K regime M < 512): one block
// covers 16 rows with 256 threads (8 warps). K is streamed in 128-element
// chunk stages through a 4-deep cp.async ring; each warp owns one k16 tile of
// the stage and accumulates the full m16n24 dot tile plus per-row sum of
// squares in registers. blockIdx.y selects the K split (runtime ksplit);
// partial dots and sums of squares go to a [ksplit][M][...] scratch combined
// by the reduce kernel.
// SKTILE 128 -> 256. The v2 stats loop is barrier/latency-bound per
// chunk (2 __syncthreads + wait_group per 128-K chunk; M=216 self-time
// 6.45us at ~300ns/chunk). Doubling the chunk halves the barrier count;
// smem 4*(16+24)*(256+8)*2B = 84.5KB still fits with 2 CTAs/SM.
// SKT is a template parameter; the 512 variant (166KB/CTA, 1 CTA/SM)
// halves the barrier count again and is dispatched only when the whole
// stats grid fits in one resident wave (occupancy-gated host-side).
// W staging doubled to 48 rows (hi + lo planes) for the two-term bf16
// weight projection. SSTAGES drops 4 -> 3 to keep the 256 variant at 84.5KB
// (2 CTAs/SM) and the 512 variant at 166KB (1 CTA/SM).
#define SSTAGES 3

__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool pred) {
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  int sz = pred ? 16 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "r"(sz));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;");
}

__device__ __forceinline__ void cp_async_wait0() {
  asm volatile("cp.async.wait_group 0;");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], const void* addr) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(addr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t r[2], const void* addr) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(addr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float c[4], const uint32_t a[4], const uint32_t b[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ float sq2(uint32_t v) {
  float2 f = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v));
  return f.x * f.x + f.y * f.y;
}

template <int SKT>
__global__ void __launch_bounds__(256) mhc_stats_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w,
    const bf16* __restrict__ wlo,
    float* __restrict__ pmix,
    float* __restrict__ pss,
    int M,
    int ksplit) {
  device::PDLWaitPrimary<true>();  // the producer's writes are visible from here
  extern __shared__ char smem_raw[];
  bf16* xs = reinterpret_cast<bf16*>(smem_raw);  // [SSTAGES][16][(SKT + 8)]
  // [SSTAGES][48][(SKT + 8)]: rows 0..23 stage the hi weight plane and rows
  // 24..47 the lo plane (see the MMA block), so one staging pass feeds both
  // mma.sync terms.
  bf16* ws = reinterpret_cast<bf16*>(smem_raw + SSTAGES * 16 * (SKT + 8) * 2);
  __shared__ float spm[8][16][24];
  __shared__ float srow[8][16];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tid = threadIdx.x;
  const int row0 = blockIdx.x * 16;
  const int kv = NH / ksplit;  // K elements per split
  const int nch = kv / SKT;    // chunk stages per split
  const int koff = blockIdx.y * kv;

  // Per stage: x 16 rows x (SKT/8) u128s, then w 24 rows x (SKT/8).
  constexpr int UROW = SKT / 8;  // u128s per row
  constexpr int SLOTX = 16 * UROW, SLOTW = 48 * UROW;
  constexpr int SLOTV = (SLOTX + SLOTW + 255) / 256;
  auto stage = [&](int c) {
    const int s = c % SSTAGES;
    bf16* xb = xs + (size_t)s * 16 * (SKT + 8);
    bf16* wb = ws + (size_t)s * 48 * (SKT + 8);
#pragma unroll
    for (int v = 0; v < SLOTV; ++v) {
      const int i = tid + 256 * v;
      if (i < SLOTX) {
        const int rloc = i / UROW, u = i % UROW;
        const bool rv = (row0 + rloc) < M;
        const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)(rv ? row0 + rloc : 0) * NH + koff + c * SKT) + u;
        cp_async16(reinterpret_cast<uint4*>(xb + (size_t)rloc * (SKT + 8)) + u, src, rv);
      } else if (i < SLOTX + SLOTW) {
        const int j = i - SLOTX;
        const int r = j / UROW, u = j % UROW;
        // rows 0..23 -> hi plane, rows 24..47 -> lo plane; the lo bf16
        // weights are exactly plane 1 of the shared conversion output.
        const bf16* wsrc = (r < NDOT) ? w : wlo;
        cp_async16(
            reinterpret_cast<uint4*>(wb + (size_t)r * (SKT + 8)) + u,
            reinterpret_cast<const uint4*>(wsrc + (size_t)(r % NDOT) * NH + koff + c * SKT) + u,
            true);
      }
    }
  };

#pragma unroll
  for (int c = 0; c < SSTAGES - 1; ++c) {
    if (c < nch) stage(c);
    cp_async_commit();  // empty groups keep the wait count fixed
  }

  float cacc[3][4];
#pragma unroll
  for (int j = 0; j < 3; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i)
      cacc[j][i] = 0.0f;
  float ssA = 0.0f, ssB = 0.0f;

  const int kk = warp;  // one k16 tile per warp
  for (int c = 0; c < nch; ++c) {
    if (c + SSTAGES - 1 < nch) stage(c + SSTAGES - 1);
    cp_async_commit();
    asm volatile("cp.async.wait_group %0;" ::"n"(SSTAGES - 1));
    __syncthreads();
    const int s = c % SSTAGES;
    const bf16* xb = xs + (size_t)s * 16 * (SKT + 8);
    const bf16* wb = ws + (size_t)s * 48 * (SKT + 8);
    const bf16* xa = xb + (size_t)(lane & 15) * (SKT + 8) + (lane >> 4) * 8;
    // SKT/16 k16 tiles per chunk strided over the 8 warps
    // (kkk = warp, warp+8 at SKT=256).
#pragma unroll
    for (int kkk = kk; kkk < SKT / 16; kkk += 8) {
      uint32_t a[4];
      ldmatrix_x4(a, xa + kkk * 16);
      uint32_t b[3][2], bl[3][2];
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        ldmatrix_x2(b[j], wb + (size_t)(8 * j + (lane & 7)) * (SKT + 8) + kkk * 16 + (lane >> 3) * 8);
        ldmatrix_x2(bl[j], wb + (size_t)(24 + 8 * j + (lane & 7)) * (SKT + 8) + kkk * 16 + (lane >> 3) * 8);
      }
      // The lo term is added as a second mma.sync into the SAME cacc
      // fragment, so no extra accumulator or smem partial layout is
      // needed; the existing 8-warp reduce below already sums the full
      // 48-bit weight correctly.
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        mma_m16n8k16_bf16(cacc[j], a, b[j]);
        mma_m16n8k16_bf16(cacc[j], a, bl[j]);
      }
      ssA += sq2(a[0]) + sq2(a[2]);
      ssB += sq2(a[1]) + sq2(a[3]);
    }
    __syncthreads();
  }

  // A-fragment rows: lane/4 and lane/4+8; reduce across the 4 lane groups
#pragma unroll
  for (int off = 1; off <= 2; off <<= 1) {
    ssA += __shfl_xor_sync(0xffffffffu, ssA, off);
    ssB += __shfl_xor_sync(0xffffffffu, ssB, off);
  }
  // dot partials to smem, then combine the 8 warps
  const int rA = lane >> 2;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    int col = 8 * j + 2 * (lane & 3);
    *reinterpret_cast<float2*>(&spm[warp][rA][col]) = make_float2(cacc[j][0], cacc[j][1]);
    *reinterpret_cast<float2*>(&spm[warp][rA + 8][col]) = make_float2(cacc[j][2], cacc[j][3]);
  }
  if ((lane & 3) == 0) {
    srow[warp][rA] = ssA;
    srow[warp][rA + 8] = ssB;
  }
  __syncthreads();
  if (warp == 0) {
    int grA = row0 + rA, grB = grA + 8;
    // row-contiguous partial scratch: slot is the fast axis inside the
    // row, so the pitch is `ksplit` (= the v2 slot count) and a row's slots
    // are one contiguous NDOT*ksplit run.
    float* ppart = pmix + (size_t)blockIdx.y * NDOT;
    float* spart = pss + (size_t)blockIdx.y;
    const size_t rpitch = (size_t)ksplit * NDOT;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      int col = 8 * j + 2 * (lane & 3);
      float2 vA = *reinterpret_cast<float2*>(&spm[0][rA][col]);
      float2 vB = *reinterpret_cast<float2*>(&spm[0][rA + 8][col]);
#pragma unroll
      for (int wrr = 1; wrr < 8; ++wrr) {
        float2 tA = *reinterpret_cast<float2*>(&spm[wrr][rA][col]);
        float2 tB = *reinterpret_cast<float2*>(&spm[wrr][rA + 8][col]);
        vA.x += tA.x;
        vA.y += tA.y;
        vB.x += tB.x;
        vB.y += tB.y;
      }
      if (grA < M) *reinterpret_cast<float2*>(ppart + (size_t)grA * rpitch + col) = vA;
      if (grB < M) *reinterpret_cast<float2*>(ppart + (size_t)grB * rpitch + col) = vB;
    }
    if ((lane & 3) == 0) {
      float tA = srow[0][rA], tB = srow[0][rA + 8];
#pragma unroll
      for (int wrr = 1; wrr < 8; ++wrr) {
        tA += srow[wrr][rA];
        tB += srow[wrr][rA + 8];
      }
      if (grA < M) spart[(size_t)grA * ksplit] = tA;
      if (grB < M) spart[(size_t)grB * ksplit] = tB;
    }
  }
}

// CTA owning chunk x of the flat stats partition (floor/ceil contiguous
// ranges): first `rem` CTAs own q+1 chunks each, the rest own q.
__device__ __forceinline__ int seg_owner(int x, int q, int rem) {
  const int split = (q + 1) * rem;
  return x < split ? x / (q + 1) : rem + (x - split) / q;
}

// Warp-per-row coeff device body (shared by the fused epilogue): lane n owns
// mixes column n, sums the partials with coalesced reads, applies the RMS
// normalization, and runs the sink_iters Sinkhorn passes via in-warp shuffles
// (xor 1/2 row norms, xor 4/8 column norms). No mixes global round-trip.
// `row` must be < M. Two partial layouts are supported: uniform `ksplit`
// slots (cq == 0, v2 stats path), and the persistent tc layout where the
// 128-row tile holding `row` was split into seg_owner()-counted parts whose
// slot ids are [0, o1-o0] (cq/cqrem describe the flat chunk partition).
// `pslots` is the per-row slot pitch of the partial scratch (ROW-CONTIGUOUS
// layout, slot index is the fast axis inside a row). Different regimes allocate
// different slot counts (smk_nch / 160/cq+3 / ksplit), so the pitch is passed in
// rather than derived. Scratch bytes are unchanged: it is still pslots*M*NDOT.
__device__ __forceinline__ void mhc_coeff_epilogue(
    float mxv,
    const float* __restrict__ scale,
    const float* __restrict__ base,
    float* __restrict__ pre,
    float* __restrict__ post,
    float* __restrict__ comb,
    int row,
    float hc_eps,
    int sink_iters,
    int lane);

__device__ __forceinline__ void mhc_coeff_row_body(
    const float* __restrict__ pmix,
    const float* __restrict__ pss,
    const float* __restrict__ scale,
    const float* __restrict__ base,
    float* __restrict__ pre,
    float* __restrict__ post,
    float* __restrict__ comb,
    int row,
    int M,
    int pslots,
    float inv_nh,
    float rms_eps,
    int ksplit,
    int cq,
    int cqrem,
    float hc_eps,
    int sink_iters,
    int lane,
    int tile_shift = 7) {
  // p/q use columns 0..7 on lanes 0..7; c uses columns 8..23 on lanes
  // 16..31 so the comb shuffles stay in the aligned 16-lane group.
  const int col = (lane < 16) ? lane : lane - 8;
  int nsplit = ksplit;
  if (cq > 0) {
    const int t0 = (row >> tile_shift) * 160;
    nsplit = seg_owner(t0 + 159, cq, cqrem) - seg_owner(t0, cq, cqrem) + 1;
  }
  float mxv = 0.0f;
  if (col < NDOT) {
    // ROW-CONTIGUOUS partial scratch. Slot s of row r lives at
    // pmix[(r*pslots + s)*NDOT ...], so a row's whole nsplit*24-float
    // partial block is ONE contiguous run: the warp reads it as a single
    // flat, fully-coalesced stream (each 32-element block is 128B of one
    // row). Previously the slots were the OUTER axis (slot*M + row), which
    // put consecutive slots M*NDOT floats apart -- every 24-float group was
    // a separate 96B sector run, and the producer's stores were strided the
    // same way. Bytes moved are identical; only locality changes.
    const int n24 = nsplit * NDOT;
    const float* base = pmix + (size_t)row * pslots * NDOT;
    // twelve STATIC accumulators. The form rotated over a0/a1/a2
    // arrays with `a0[u]`, u = it & 3 -- a run-time index into a local
    // array, so ptxas keeps those arrays in local memory and can only keep
    // three loads in flight per iteration (one per array). Unrolling the
    // outer loop by four lets every one of the twelve loads per group land
    // in its own named register, so the whole group issues back-to-back and
    // the warp covers four L2 round trips instead of one. Same elements,
    // same one-lane-per-column gather; only the FP32 addition grouping
    // changes (reassociation), which is compared against the FP64 oracle at
    // 5e-6 like every other variant in this file.
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f, a8 = 0.f, a9 = 0.f, a10 = 0.f,
          a11 = 0.f;
    int idx = lane;
    for (; idx + 352 < n24; idx += 384) {
      a0 += __ldg(base + idx);
      a1 += __ldg(base + idx + 32);
      a2 += __ldg(base + idx + 64);
      a3 += __ldg(base + idx + 96);
      a4 += __ldg(base + idx + 128);
      a5 += __ldg(base + idx + 160);
      a6 += __ldg(base + idx + 192);
      a7 += __ldg(base + idx + 224);
      a8 += __ldg(base + idx + 256);
      a9 += __ldg(base + idx + 288);
      a10 += __ldg(base + idx + 320);
      a11 += __ldg(base + idx + 352);
    }
    // Tail: at most three more stride-96 groups, each with its own static
    // accumulator so the residual chain stays three deep, not nine.
    float r0 = 0.f, r1 = 0.f, r2 = 0.f;
    for (; idx < n24; idx += 96) {
      r0 += __ldg(base + idx);
      if (idx + 32 < n24) r1 += __ldg(base + idx + 32);
      if (idx + 64 < n24) r2 += __ldg(base + idx + 64);
    }
    const float t0 = ((a0 + a3) + (a6 + a9)) + r0;
    const float t1 = ((a1 + a4) + (a7 + a10)) + r1;
    const float t2 = ((a2 + a5) + (a8 + a11)) + r2;
    // gather col sums: S(c0), S(c0+8), S(c0+16) live on lanes c0 in 0..7
    const float S0 = t0 + __shfl_xor_sync(0xffffffffu, t0, 24) + __shfl_xor_sync(0xffffffffu, t2, 8) +
                     __shfl_xor_sync(0xffffffffu, t1, 16);
    const float S1 = t1 + __shfl_xor_sync(0xffffffffu, t1, 24) + __shfl_xor_sync(0xffffffffu, t0, 8) +
                     __shfl_xor_sync(0xffffffffu, t2, 16);
    const float S2 = t2 + __shfl_xor_sync(0xffffffffu, t2, 24) + __shfl_xor_sync(0xffffffffu, t1, 8) +
                     __shfl_xor_sync(0xffffffffu, t0, 16);
    const float g0 = __shfl_sync(0xffffffffu, S0, col & 7);
    const float g1 = __shfl_sync(0xffffffffu, S1, col & 7);
    const float g2 = __shfl_sync(0xffffffffu, S2, col & 7);
    mxv = (col < 8) ? g0 : ((col < 16) ? g1 : g2);
  }
  float ss = 0.0f;
  {
    // Slot-partial sum of squares. MUST cover every slot: the TC path's
    // nsplit is cq-derived and reaches 40 on a 152-SM part at M=512, so a
    // one-slot-per-lane form (lane < nsplit) silently drops slots 32..39
    // from the RMS denominator. That is the confirmed M512 failure
    // (verified by mutation: the truncated form reproduces it -- only M512
    // fails, ~75% of pre/post/comb elements outside tolerance -- while this
    // strided form is 0/2048 at 1.6e-6 against an FP64 oracle).
    // slots are the fast axis inside the row, so this is one contiguous
    // nsplit-float run at pss[row*pslots ..] instead of a stride-M gather.
    const float* srow_p = pss + (size_t)row * pslots;
    float spv = 0.0f;
    for (int s = lane; s < nsplit; s += 32)
      spv += __ldg(srow_p + s);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      spv += __shfl_xor_sync(0xffffffffu, spv, off);
    ss = spv;
  }
  // the coefficient epilogue is shared verbatim between the one-warp-per-
  // row form above and the block-per-row decode variant below, so the exact
  // Sinkhorn pass order and every shuffle/rounding decision stay in one place.
  // `mxv` arrives already RMS-scaled.
  mxv *= rsqrtf(ss * inv_nh + rms_eps);
  mhc_coeff_epilogue(mxv, scale, base, pre, post, comb, row, hc_eps, sink_iters, lane);
}

__device__ __forceinline__ void mhc_coeff_epilogue(
    float mxv,
    const float* __restrict__ scale,
    const float* __restrict__ base,
    float* __restrict__ pre,
    float* __restrict__ post,
    float* __restrict__ comb,
    int row,
    float hc_eps,
    int sink_iters,
    int lane) {
  const float s0 = scale[0], s1 = scale[1], s2 = scale[2];
  const float pv = (lane < 4) ? (sigmoidf_fast(mxv * s0 + base[lane]) + hc_eps) : 0.0f;
  const float qv = (lane >= 4 && lane < 8) ? (2.0f * sigmoidf_fast(mxv * s1 + base[lane])) : 0.0f;
  // c lives on lanes 16..31 so the xor-4/8 column shuffles stay inside the
  // aligned 16-lane group (xor-8 from lanes 8..15 would land on 0..7).
  float v = (lane >= 16) ? (mxv * s2 + base[lane - 8]) : 0.0f;
  // softmax + eps per 4-lane row group (all lanes run converged shuffles)
  {
    float m4 = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    m4 = fmaxf(m4, __shfl_xor_sync(0xffffffffu, m4, 2));
    float e = __expf(v - m4);
    float s = e + __shfl_xor_sync(0xffffffffu, e, 1);
    s = s + __shfl_xor_sync(0xffffffffu, s, 2);
    v = e / s + hc_eps;
  }
  for (int it = 0; it < sink_iters; ++it) {
    // column norm + eps (lanes with same (lane-8)&3 across the 4 rows)
    {
      float s = v + __shfl_xor_sync(0xffffffffu, v, 4);
      s = s + __shfl_xor_sync(0xffffffffu, s, 8);
      v *= 1.0f / (hc_eps + s);
    }
    if (it + 1 < sink_iters) {  // row norm + eps before the next column pass
      float s = v + __shfl_xor_sync(0xffffffffu, v, 1);
      s = s + __shfl_xor_sync(0xffffffffu, s, 2);
      v *= 1.0f / (hc_eps + s);
    }
  }
  if (lane < 4)
    pre[(size_t)row * 4 + lane] = pv;
  else if (lane < 8)
    post[(size_t)row * 4 + lane - 4] = qv;
  else if (lane >= 16)
    comb[(size_t)row * 16 + lane - 16] = v;
}

// ---------------------------------------------------------------------------
// stats-only epilogue specialization for the 33 <= M < 512 band.
//
// The generic mhc_epi_fused_kernel<false> above is dispatched as
//   grid = (ceil(M/rpb), 4), block = 256
// and the copy half of that grid is dead: this task boundary always passes
// out == nullptr, so the z == 1..3 planes return immediately after the
// griddep_wait. That is 3/4 of the launched blocks doing no work, and at
// M in [213, 224] the coefficient plane itself is only ceil(M/8) = 27..28
// blocks of 8 row-warps, i.e. 27..28 of ~296 resident slots.
//
// This kernel keeps the exact coefficient math (it calls the identical
// mhc_coeff_row_body with the identical arguments, so the FP32 reduction
// order, the 20 Sinkhorn passes and the epsilon handling are bit-identical
// by construction) and only changes the launch shape:
//   grid = ceil(M / EPI4_ROWS_PER_BLOCK), block = 32 * EPI4_ROWS_PER_BLOCK
// Four rows per 128-thread block, one warp per row: no z planes, no
// no-op CTAs, and the same row-to-warp mapping.
// ---------------------------------------------------------------------------
#define EPI4_ROWS_PER_BLOCK 4
__global__ void __launch_bounds__(32 * EPI4_ROWS_PER_BLOCK) mhc_epi_stats4_kernel(
    const float* __restrict__ pmix,
    const float* __restrict__ pss,
    const float* __restrict__ scale,
    const float* __restrict__ base,
    float* __restrict__ pre,
    float* __restrict__ post,
    float* __restrict__ comb,
    int M,
    int pslots,
    float inv_nh,
    float rms_eps,
    int ksplit,
    int cq,
    int cqrem,
    float hc_eps,
    int sink_iters,
    int tile_shift) {
  device::PDLWaitPrimary<true>();  // the producer's writes are visible from here
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * EPI4_ROWS_PER_BLOCK + warp;
  if (row >= M) return;
  mhc_coeff_row_body(
      pmix,
      pss,
      scale,
      base,
      pre,
      post,
      comb,
      row,
      M,
      pslots,
      inv_nh,
      rms_eps,
      ksplit,
      cq,
      cqrem,
      hc_eps,
      sink_iters,
      lane,
      tile_shift);
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

// =====================================================================
//  tcgen05 (UMMA) + TMA projection kernel (shared-mix projection stage).
//  128-row M tiles, padded N=32 W tile (UMMA N granularity). persistent
//  schedule: the whole stats sweep is one flat space of tiles*160 K-chunks
//  (128 K elems each), partitioned into CONTIGUOUS floor/ceil ranges over a
//  persistent grid of ~nsm CTAs. The fixed (tiles x ksplit) grid left
//  148-mtiles*ksplit SMs idle every call (M=3844..4096: 124-128 CTAs on 148
//  SMs), and chunk ranges happen to balance to <=1 chunk of makespan skew.
//  A range can cross tile boundaries; crossing points split a tile's K range
//  into accumulation segments whose partials go to pmix/pss slot
//  blockIdx.x - seg_owner(tile*160); the coeff kernel recombines a variable
//  4..24 slots per tile via closed-form seg_owner(). TMEM reset/drain rules
//  are unchanged (reset at segment start, drain at segment end) and the TMA
//  ring streams across segment boundaries without draining. TMA stages A
//  (128 x 128 bf16) + B (32 x 128 bf16) through a 5-deep mbarrier ring; one
//  warp issues tcgen05.mma kind::f16 (M=128, N=32, K=16) into TMEM; four
//  warps consume staged A tiles for the fused row sum-of-squares and drain
//  the 128 x 32 TMEM accumulator via tcgen05.ld at segment end.
// =====================================================================
#define WROWS 32
// W is stored as 2 stacked WROWS-row planes in one {2*WROWS, NH} tensor —
// plane 0 = rn(W), plane 1 = rn(W - rn(W)) — and the B descriptor covers both
// (2*WROWS rows) so an extra TMA load at row0 + WROWS lands exactly on the lo
// plane (B_LO_UNITS below). The UMMA sweep issues a second tcgen05.mma per
// K-step with scale_d=1 into the same accumulator, so the projected weight
// carries ~16 mantissa bits instead of the 8 that a single bf16 plane provides.
// These same two planes are what the legacy cp.async kernel reads as its
// `w` / `wlo` pointers (built a third, unconsumed zero plane; removed
// it along with the duplicate fp32 re-read that produced the lo plane).
// SMEM-descriptor address delta from the hi-plane section to the lo-plane
// section of the same B stage. The descriptor keeps its version/layout/SBO
// fields from `dhi`; only the low-18-bit start address moves, and that lands
// on the third section of the 4-section B stage (secs 0/1 = hi, 2/3 = lo).
#define B_LO_UNITS (2 * B_SEC_BYTES / 16)
// gate-fix: decoupled A/B TMA rings. The original config ran A 5 deep
// (160KB) and B 3 deep (48KB) = 208KB, "the largest config that fits under the
// 227KB opt-in smem/block limit". That maximises per-CTA buffering but caps the
// kernel at 1 CTA/SM, and NCU shows what it buys is not bandwidth: at M=16384
// mhc_stats_tc_kernel reached 59.7% DRAM and 1.6% tensor at 212.99KB dynamic
// smem / OC-limit 1 CTA/SM, with long-scoreboard the top stall at 34%. The
// kernel is latency-bound and parallelism-starved, not smem-starved, so the
// right trade is depth for resident CTAs.
// TC_A_STAGES 5->2, TC_B_STAGES 3->2 => 96KB/CTA => 2 CTAs/SM.
// Measured on this GB200 (CUPTI device time, cold L2, real rebuilds) on top of
// the cq_target rule, us:
//   A/B=2/2: 2214 35.3->31.8  4901 57.9->51.2  16384 151.7->137.2
//   A/B=2/1: 2214 32.2        4901 51.4        16384 139.5   (2 CTA/SM too)
//   A/B=3/2: 2214 36.1        4901 57.4        16384 151.6   (1 CTA/SM)
//   A/B=1/2: 2214 39.4        4901 65.9        16384 147.1   (drain exposed)
//   A/B=3/1: 2214 32.3        4901 52.1        16384 140.2
//   A/B=1/1: 2214 40.7        4901 69.0        16384 170.2
// 2/2 is the best measured point: it is the shallowest ring that still keeps
// both streams double-buffered, so the MMA never waits on a drained stage.

#define TC_A_STAGES 2
#define TC_B_STAGES 2
#define A_SEC_BYTES 16384  // 128 rows x 64 elems x 2B
#define A_STAGE (2 * A_SEC_BYTES)
#define B_SEC_BYTES 4096  // 32 rows x 64 elems x 2B
// 4 secs = hi plane (2 secs) + lo plane (2 secs)
#define B_STAGE (4 * B_SEC_BYTES)
#define TC_SMEM (TC_A_STAGES * A_STAGE + TC_B_STAGES * B_STAGE)

__device__ __forceinline__ bool tc_elect_one() {
  uint32_t pred;
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "elect.sync _|p, 0xFFFFFFFF;\n\t"
      "selp.b32 %0, 1, 0, p;\n\t}\n"
      : "=r"(pred));
  return pred != 0;
}
__device__ __forceinline__ void tcbar_init(void* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void tcbar_arrive(void* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)));
}
__device__ __forceinline__ void tcbar_expect_tx(void* bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(tx));
}
__device__ __forceinline__ void tcbar_wait(void* bar, uint32_t phase) {
  // The spin is one in-assembly loop: the parity test and its branch stay in
  // the same asm block so a static synchronisation analyser sees the
  // mbarrier.try_wait.parity whose completion the loop waits on.
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "WAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_%=;\n\t}\n" ::"r"(smem_u32(bar)),
      "r"(phase));
}
__device__ __forceinline__ void tc_tma_load_2d(void* smem, const CUtensorMap* desc, void* bar, int32_t c0, int32_t c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile"
      ".mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(smem_u32(smem)),
      "l"(desc),
      "r"(c0),
      "r"(c1),
      "r"(smem_u32(bar))
      : "memory");
}
// L2 prefetch of a future A tile. The tc projection ring is only
// TC_A_STAGES=2 deep (the 2-stage depth is what buys 2 CTAs/SM, and the // sweep measured every deeper ring as slower
// because it costs a resident CTA), so the producer structurally cannot run more than one stage ahead: the MMA must
// drain slot s before the next TMA can be issued into it, and each
__device__ __forceinline__ void tcgen05_commit_bar(void* bar) {
  asm volatile(
      "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 "
      "[%0];" ::"r"(smem_u32(bar)));
}
__device__ __forceinline__ void
tcgen05_mma_f16cg1(uint32_t tmem_c, uint64_t da, uint64_t db, uint32_t idesc, uint32_t accum) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}\n" ::"r"(tmem_c),
      "l"(da),
      "l"(db),
      "r"(idesc),
      "r"(accum));
}

// Padded-W conversion: writes WROWS=32 rows (rows 24..31 zero) so the same
// buffer feeds both the UMMA N=32 tile and the legacy 24-row stats kernels.
// Block 0 also zeroes the fused-kernel completion counters when provided
// (folded in here to avoid a separate memset op in the measured span).
__global__ void __launch_bounds__(256) mhc_w2bf16_pad_kernel(
    const float* __restrict__ w, bf16* __restrict__ out, int* __restrict__ counters, int counters_n) {
  // A/B: early griddep_launch here let stats blocks co-schedule and spin
  // at griddep_wait, stealing slots from this kernel's tail (mixA@224
  // 5.99->4.66x). Attribute-only PDL (no producer trigger) is the win.
  if (counters != nullptr && blockIdx.x == 0) {
    for (int i = threadIdx.x; i < counters_n; i += 256)
      counters[i] = 0;
  }
  // one fp32 load per 8-wide chunk fans out into BOTH consumed planes —
  // plane 0 = rn(w), plane 1 = rn(w - rn(w)), whose MMA sum recovers ~16
  // mantissa bits of the FP32 weight. Previously the two planes were produced
  // by two independent passes over W (each re-reading the same fp32 source)
  // plus a third, unconsumed zero plane; the active B descriptor covers only
  // 2*WROWS rows, so that plane was dead weight in both traffic and bytes.
  // Rows 24..31 of both planes are zero (N padding).
  const int CHUNKS = WROWS * NH / 8;  // uint4 chunks per plane
  const int i = (blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= CHUNKS) return;
  const int r = i / (NH / 8);
  const int c = i - r * (NH / 8);
  uint4 hi, lo;
  if (r < NDOT) {
    const float4* src = reinterpret_cast<const float4*>(w) + (size_t)r * (NH / 4) + 2 * c;
    const float f[8] = {src[0].x, src[0].y, src[0].z, src[0].w, src[1].x, src[1].y, src[1].z, src[1].w};
    __nv_bfloat162* ph = reinterpret_cast<__nv_bfloat162*>(&hi);
    __nv_bfloat162* pl = reinterpret_cast<__nv_bfloat162*>(&lo);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(f[2 * k], f[2 * k + 1]));
      ph[k] = h;
      const float2 hf = __bfloat1622float2(h);
      pl[k] = __float22bfloat162_rn(make_float2(f[2 * k] - hf.x, f[2 * k + 1] - hf.y));
    }
  } else {
    hi = make_uint4(0, 0, 0, 0);
    lo = hi;
  }
  uint4* o = reinterpret_cast<uint4*>(out);
  o[i] = hi;
  o[i + CHUNKS] = lo;
}

// Standalone completion-counter reset for the fused pool. The conversion above
// used to carry this as a side job ("folded in to avoid a separate memset op"),
// which was free only while the conversion itself ran every call. Once the
// converted planes are cached (the registered weight is a fixed model constant),
// the fused path still needs its pool counters zeroed per call, and this is the
// cheapest possible form of that: one block, one store per thread.
__global__ void __launch_bounds__(256) mhc_zero_counters_kernel(int* __restrict__ c, int n) {
  const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) c[i] = 0;
}

// 2-stage decoupled A/B TMA ring (96 KB/CTA, 2 CTAs/SM) with 128-row tiles.
__global__ void __launch_bounds__(192, 1) mhc_stats_tc_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    float* __restrict__ pmix,
    float* __restrict__ pss,
    int M,
    int pslots) {
  device::PDLWaitPrimary<true>();  // the producer's writes are visible from here
  extern __shared__ __align__(1024) char smem_raw[];
  __shared__ __align__(8) unsigned long long full_a_bar[TC_A_STAGES];
  __shared__ __align__(8) unsigned long long empty_a_bar[TC_A_STAGES];
  __shared__ __align__(8) unsigned long long full_b_bar[TC_B_STAGES];
  __shared__ __align__(8) unsigned long long empty_b_bar[TC_B_STAGES];
  __shared__ __align__(8) unsigned long long tfree_bar;
  __shared__ uint32_t tmem_base_s;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tiles = (M + 127) / 128;
  const int C = tiles * 160;
  const int q = C / (int)gridDim.x;
  const int rem = C % (int)gridDim.x;
  const int bx = (int)blockIdx.x;
  const int c0 = bx * q + min(bx, rem);
  const int c1 = c0 + q + (bx < rem ? 1 : 0);

  if (warp == 0 && lane == 0) {
    for (int s = 0; s < TC_A_STAGES; ++s) {
      tcbar_init(&full_a_bar[s], 1);
      tcbar_init(&empty_a_bar[s], 5);  // 1 tcgen05.commit + 4 ss warps
    }
    for (int s = 0; s < TC_B_STAGES; ++s) {
      tcbar_init(&full_b_bar[s], 1);
      tcbar_init(&empty_b_bar[s], 1);  // MMA commit only
    }
    tcbar_init(&tfree_bar, 4);
  }
  if (warp == 4) {  // TMEM alloc (32 cols); exactly one warp may alloc
    uint32_t a = smem_u32(&tmem_base_s);
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], "
        "32;" ::"r"(a));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  const uint32_t tmem_base = tmem_base_s;

  if (warp == 4) {
    // ---------------- TMA producer (warp 4) ----------------
    if (tc_elect_one()) {
      uint64_t g = 0;
      for (int c = c0; c < c1; ++c, ++g) {
        const int sa = g % TC_A_STAGES;
        const uint64_t ra = g / TC_A_STAGES;
        const int sb = g % TC_B_STAGES;
        const uint64_t rb = g / TC_B_STAGES;
        const int k0 = (c % 160) * 128;
        const int row0 = (c / 160) * 128;
        if (ra > 0) tcbar_wait(&empty_a_bar[sa], (ra - 1) & 1);
        tcbar_expect_tx(&full_a_bar[sa], A_STAGE);
        char* pa = smem_raw + sa * A_STAGE;
        tc_tma_load_2d(pa, &tma_a, &full_a_bar[sa], k0, row0);
        tc_tma_load_2d(pa + A_SEC_BYTES, &tma_a, &full_a_bar[sa], k0 + 64, row0);
        if (rb > 0) tcbar_wait(&empty_b_bar[sb], (rb - 1) & 1);
        char* pb = smem_raw + TC_A_STAGES * A_STAGE + sb * B_STAGE;
        // B stage = hi plane (secs 0/1) then lo plane (secs 2/3). Each
        // sec is a 32x64 bf16 tile: the second pair boxes rows
        // [WROWS, 2*WROWS), i.e. plane 1 = rn(W - rn(W)).
        tcbar_expect_tx(&full_b_bar[sb], B_STAGE);
        tc_tma_load_2d(pb, &tma_b, &full_b_bar[sb], k0, 0);
        tc_tma_load_2d(pb + B_SEC_BYTES, &tma_b, &full_b_bar[sb], k0 + 64, 0);
        tc_tma_load_2d(pb + 2 * B_SEC_BYTES, &tma_b, &full_b_bar[sb], k0, WROWS);
        tc_tma_load_2d(pb + 3 * B_SEC_BYTES, &tma_b, &full_b_bar[sb], k0 + 64, WROWS);
      }
    }
  } else if (warp == 5) {
    // ---------------- MMA issue (warp 5) ----------------
    const uint32_t idesc = (1u << 4) | (1u << 7) | (1u << 10) | ((32u >> 3) << 17) | (8u << 24);
    const uint64_t dhi = ((uint64_t)1 << 46) | ((uint64_t)2 << 61) | ((uint64_t)((1024 >> 4) & 0x3FFF) << 32);
    uint32_t a_lo[TC_A_STAGES], blo[TC_B_STAGES];
#pragma unroll
    for (int s = 0; s < TC_A_STAGES; ++s)
      a_lo[s] = (smem_u32(smem_raw + s * A_STAGE) & 0x3FFFF) >> 4;
#pragma unroll
    for (int s = 0; s < TC_B_STAGES; ++s)
      blo[s] = (smem_u32(smem_raw + TC_A_STAGES * A_STAGE + s * B_STAGE) & 0x3FFFF) >> 4;
    uint64_t g = 0;
    int lt = 0;
    for (int c = c0; c < c1; ++c, ++g) {
      const int ki = c % 160;
      const bool segstart = (ki == 0) || (c == c0);
      if (segstart) {
        // Previous segment's accumulator must be drained before the
        // scale_d=0 reset of the next segment's first MMA.
        if (lt > 0) tcbar_wait(&tfree_bar, (lt - 1) & 1);
        ++lt;
      }
      const int sa = g % TC_A_STAGES;
      const uint32_t ra = (uint32_t)(g / TC_A_STAGES) & 1;
      const int sb = g % TC_B_STAGES;
      const uint32_t rb = (uint32_t)(g / TC_B_STAGES) & 1;
      tcbar_wait(&full_a_bar[sa], ra);
      tcbar_wait(&full_b_bar[sb], rb);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
      for (int sec = 0; sec < 2; ++sec) {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          uint64_t da = a_lo[sa] + sec * (A_SEC_BYTES >> 4) + kk * 2;
          const uint64_t dbx = blo[sb] + sec * (B_SEC_BYTES >> 4) + kk * 2;
          const uint32_t accum = (segstart && sec == 0 && kk == 0) ? 0u : 1u;
          // Two MMAs per K-step into the same TMEM accumulator: the
          // hi-plane section sets/accumulates `accum`, the lo-plane
          // section (B_LO_UNITS further into the stage) always
          // accumulates. Together they realise the fp32-coherent
          // two-term bf16 weight without a separate TMEM drain.
          if (tc_elect_one()) {
            tcgen05_mma_f16cg1(tmem_base, dhi | da, dhi | dbx, idesc, accum);
            tcgen05_mma_f16cg1(tmem_base, dhi | da, dhi | (dbx + B_LO_UNITS), idesc, 1u);
          }
        }
      }
      if (tc_elect_one()) {
        tcgen05_commit_bar(&empty_a_bar[sa]);
        tcgen05_commit_bar(&empty_b_bar[sb]);
      }
    }
  } else if (warp <= 3) {
    // ---------------- ss consumers + drain epilogue (warps 0..3) ----
    // tcgen05.ld partitions TMEM lanes by warp id (128 lanes = 4 x 32,
    // warp w owns [32w, 32w+32)), so the drain warps must be 0..3.
    const int ew = warp;
    const int row_l = ew * 32 + lane;
    uint64_t g = 0;
    int tile = -1;
    int row_g = 0;
    float ss = 0.0f;
    int last_s = 0;
    uint32_t last_r = 0;
    for (int c = c0; c < c1; ++c, ++g) {
      if (c % 160 == 0 || c == c0) {
        tile = c / 160;
        row_g = tile * 128 + row_l;
        ss = 0.0f;
      }
      const int s = g % TC_A_STAGES;
      const uint32_t r = (uint32_t)(g / TC_A_STAGES) & 1;
      tcbar_wait(&full_a_bar[s], r);
      {
        const char* srow = smem_raw + s * A_STAGE + row_l * 128;
#pragma unroll
        for (int sec = 0; sec < 2; ++sec) {
          const char* b = srow + sec * A_SEC_BYTES;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            uint4 u = *reinterpret_cast<const uint4*>(b + ((j ^ (row_l & 7)) << 4));
            ss += sq2(u.x) + sq2(u.y) + sq2(u.z) + sq2(u.w);
          }
        }
      }
      __syncwarp();
      if (lane == 0) tcbar_arrive(&empty_a_bar[s]);
      last_s = s;
      last_r = r;
      const bool segend = (c == c1 - 1) || (c % 160 == 159);
      if (!segend) continue;
      // last-stage commit completed => all tile MMAs done; drain TMEM.
      tcbar_wait(&empty_a_bar[last_s], last_r);
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
      uint32_t rr[32];
      const uint32_t taddr = tmem_base + ((uint32_t)(ew * 32) << 16);
      asm volatile(
          "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
          "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
          "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,"
          "%31}, [%32];"
          : "=r"(rr[0]),
            "=r"(rr[1]),
            "=r"(rr[2]),
            "=r"(rr[3]),
            "=r"(rr[4]),
            "=r"(rr[5]),
            "=r"(rr[6]),
            "=r"(rr[7]),
            "=r"(rr[8]),
            "=r"(rr[9]),
            "=r"(rr[10]),
            "=r"(rr[11]),
            "=r"(rr[12]),
            "=r"(rr[13]),
            "=r"(rr[14]),
            "=r"(rr[15]),
            "=r"(rr[16]),
            "=r"(rr[17]),
            "=r"(rr[18]),
            "=r"(rr[19]),
            "=r"(rr[20]),
            "=r"(rr[21]),
            "=r"(rr[22]),
            "=r"(rr[23]),
            "=r"(rr[24]),
            "=r"(rr[25]),
            "=r"(rr[26]),
            "=r"(rr[27]),
            "=r"(rr[28]),
            "=r"(rr[29]),
            "=r"(rr[30]),
            "=r"(rr[31])
          : "r"(taddr));
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      const int slot = bx - seg_owner(tile * 160, q, rem);
      if (row_g < M) {
        float* dst = pmix + ((size_t)row_g * pslots + slot) * NDOT;
        const float* rf = reinterpret_cast<const float*>(rr);
#pragma unroll
        for (int v = 0; v < 6; ++v)
          *reinterpret_cast<float4*>(dst + 4 * v) = make_float4(rf[4 * v], rf[4 * v + 1], rf[4 * v + 2], rf[4 * v + 3]);
        pss[(size_t)row_g * pslots + slot] = ss;
      }
      __syncwarp();
      if (lane == 0) tcbar_arrive(&tfree_bar);
    }
  }
  __syncthreads();
  if (warp == 4) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 32;" ::"r"(tmem_base));
  }
}

// =====================================================================
//  fused single-launch mix path: same persistent
//  tcgen05/TMA stats sweep as mhc_stats_tc_kernel, but each CTA that finishes
//  draining a tile segment release-signals the tile's device completion
//  counter, and after its whole chunk range the CTA joins a shared epilogue
//  pool. Pool work items are 4-row slices of a tile (tiles in REVERSE order:
//  the most recently completed tiles are the most L2-resident). An item first
//  spins (acquire) until the tile's expected contributor count is reached,
//  then one warp per row runs the ksplit reduce + RMS + sigmoid/softmax +
//  20 Sinkhorn rounds (identical mhc_coeff_row_body math), and all 192
//  threads stream the 4 rows' combine/copy from the still-L2-resident
//  residual without rereading the projection intermediates in a second grid.
//  counters[0..tiles): per-tile contributor count; counters[tiles]: pool grab.
// =====================================================================
__global__ void __launch_bounds__(192, 1) mhc_stats_tc_fused_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    float* __restrict__ pmix,
    float* __restrict__ pss,
    float* __restrict__ pre,
    float* __restrict__ post,
    float* __restrict__ comb,
    const float* __restrict__ scale,
    const float* __restrict__ base,
    int* __restrict__ counters,
    int M,
    int pslots,
    float inv_nh,
    float rms_eps,
    float hc_eps,
    int sink_iters) {
  device::PDLWaitPrimary<true>();  // the producer's writes are visible from here
  extern __shared__ __align__(1024) char smem_raw[];
  __shared__ __align__(8) unsigned long long full_a_bar[TC_A_STAGES];
  __shared__ __align__(8) unsigned long long empty_a_bar[TC_A_STAGES];
  __shared__ __align__(8) unsigned long long full_b_bar[TC_B_STAGES];
  __shared__ __align__(8) unsigned long long empty_b_bar[TC_B_STAGES];
  __shared__ __align__(8) unsigned long long tfree_bar;
  __shared__ uint32_t tmem_base_s;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tiles = (M + 127) >> 7;
  const int C = tiles * 160;
  const int q = C / (int)gridDim.x;
  const int rem = C % (int)gridDim.x;
  const int bx = (int)blockIdx.x;
  const int c0 = bx * q + min(bx, rem);
  const int c1 = c0 + q + (bx < rem ? 1 : 0);

  if (warp == 0 && lane == 0) {
    for (int s = 0; s < TC_A_STAGES; ++s) {
      tcbar_init(&full_a_bar[s], 1);
      tcbar_init(&empty_a_bar[s], 5);  // 1 tcgen05.commit + 4 ss warps
    }
    for (int s = 0; s < TC_B_STAGES; ++s) {
      tcbar_init(&full_b_bar[s], 1);
      tcbar_init(&empty_b_bar[s], 1);  // MMA commit only
    }
    tcbar_init(&tfree_bar, 4);
  }
  if (warp == 4) {  // TMEM alloc (32 cols); exactly one warp may alloc
    uint32_t a = smem_u32(&tmem_base_s);
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], "
        "32;" ::"r"(a));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  const uint32_t tmem_base = tmem_base_s;

  if (warp == 4) {
    // ---------------- TMA producer (warp 4) ----------------
    if (tc_elect_one()) {
      uint64_t g = 0;
      for (int c = c0; c < c1; ++c, ++g) {
        const int sa = g % TC_A_STAGES;
        const uint64_t ra = g / TC_A_STAGES;
        const int sb = g % TC_B_STAGES;
        const uint64_t rb = g / TC_B_STAGES;
        const int k0 = (c % 160) * 128;
        const int row0 = (c / 160) << 7;
        if (ra > 0) tcbar_wait(&empty_a_bar[sa], (ra - 1) & 1);
        tcbar_expect_tx(&full_a_bar[sa], A_STAGE);
        char* pa = smem_raw + sa * A_STAGE;
        tc_tma_load_2d(pa, &tma_a, &full_a_bar[sa], k0, row0);
        tc_tma_load_2d(pa + A_SEC_BYTES, &tma_a, &full_a_bar[sa], k0 + 64, row0);
        if (rb > 0) tcbar_wait(&empty_b_bar[sb], (rb - 1) & 1);
        char* pb = smem_raw + TC_A_STAGES * A_STAGE + sb * B_STAGE;
        // B stage = hi plane (secs 0/1) then lo plane (secs 2/3). Each
        // sec is a 32x64 bf16 tile: the second pair boxes rows
        // [WROWS, 2*WROWS), i.e. plane 1 = rn(W - rn(W)).
        tcbar_expect_tx(&full_b_bar[sb], B_STAGE);
        tc_tma_load_2d(pb, &tma_b, &full_b_bar[sb], k0, 0);
        tc_tma_load_2d(pb + B_SEC_BYTES, &tma_b, &full_b_bar[sb], k0 + 64, 0);
        tc_tma_load_2d(pb + 2 * B_SEC_BYTES, &tma_b, &full_b_bar[sb], k0, WROWS);
        tc_tma_load_2d(pb + 3 * B_SEC_BYTES, &tma_b, &full_b_bar[sb], k0 + 64, WROWS);
      }
    }
  } else if (warp == 5) {
    // ---------------- MMA issue (warp 5) ----------------
    const uint32_t idesc = (1u << 4) | (1u << 7) | (1u << 10) | ((32u >> 3) << 17) | ((128u >> 4) << 24);
    const uint64_t dhi = ((uint64_t)1 << 46) | ((uint64_t)2 << 61) | ((uint64_t)((1024 >> 4) & 0x3FFF) << 32);
    uint32_t a_lo[TC_A_STAGES], blo[TC_B_STAGES];
#pragma unroll
    for (int s = 0; s < TC_A_STAGES; ++s)
      a_lo[s] = (smem_u32(smem_raw + s * A_STAGE) & 0x3FFFF) >> 4;
#pragma unroll
    for (int s = 0; s < TC_B_STAGES; ++s)
      blo[s] = (smem_u32(smem_raw + TC_A_STAGES * A_STAGE + s * B_STAGE) & 0x3FFFF) >> 4;
    uint64_t g = 0;
    int lt = 0;
    for (int c = c0; c < c1; ++c, ++g) {
      const int ki = c % 160;
      const bool segstart = (ki == 0) || (c == c0);
      if (segstart) {
        if (lt > 0) tcbar_wait(&tfree_bar, (lt - 1) & 1);
        ++lt;
      }
      const int sa = g % TC_A_STAGES;
      const uint32_t ra = (uint32_t)(g / TC_A_STAGES) & 1;
      const int sb = g % TC_B_STAGES;
      const uint32_t rb = (uint32_t)(g / TC_B_STAGES) & 1;
      tcbar_wait(&full_a_bar[sa], ra);
      tcbar_wait(&full_b_bar[sb], rb);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
      for (int sec = 0; sec < 2; ++sec) {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          uint64_t da = a_lo[sa] + sec * (A_SEC_BYTES >> 4) + kk * 2;
          const uint64_t dbx = blo[sb] + sec * (B_SEC_BYTES >> 4) + kk * 2;
          const uint32_t accum = (segstart && sec == 0 && kk == 0) ? 0u : 1u;
          // Two MMAs per K-step into the same TMEM accumulator: the
          // hi-plane section sets/accumulates `accum`, the lo-plane
          // section (B_LO_UNITS further into the stage) always
          // accumulates. Together they realise the fp32-coherent
          // two-term bf16 weight without a separate TMEM drain.
          if (tc_elect_one()) {
            tcgen05_mma_f16cg1(tmem_base, dhi | da, dhi | dbx, idesc, accum);
            tcgen05_mma_f16cg1(tmem_base, dhi | da, dhi | (dbx + B_LO_UNITS), idesc, 1u);
          }
        }
      }
      if (tc_elect_one()) {
        tcgen05_commit_bar(&empty_a_bar[sa]);
        tcgen05_commit_bar(&empty_b_bar[sb]);
      }
    }
  } else if (warp <= 3) {
    // ---------------- ss consumers + drain epilogue (warps 0..3) ----
    const int ew = warp;
    const int row_l = ew * 32 + lane;
    uint64_t g = 0;
    int tile = -1;
    int row_g = 0;
    float ss = 0.0f;
    int last_s = 0;
    uint32_t last_r = 0;
    for (int c = c0; c < c1; ++c, ++g) {
      if (c % 160 == 0 || c == c0) {
        tile = c / 160;
        row_g = (tile << 7) + row_l;
        ss = 0.0f;
      }
      const int s = g % TC_A_STAGES;
      const uint32_t r = (uint32_t)(g / TC_A_STAGES) & 1;
      tcbar_wait(&full_a_bar[s], r);
      const char* srow = smem_raw + s * A_STAGE + row_l * 128;
#pragma unroll
      for (int sec = 0; sec < 2; ++sec) {
        const char* b = srow + sec * A_SEC_BYTES;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint4 u = *reinterpret_cast<const uint4*>(b + ((j ^ (row_l & 7)) << 4));
          ss += sq2(u.x) + sq2(u.y) + sq2(u.z) + sq2(u.w);
        }
      }
      __syncwarp();
      if (lane == 0) tcbar_arrive(&empty_a_bar[s]);
      last_s = s;
      last_r = r;
      const bool segend = (c == c1 - 1) || (c % 160 == 159);
      if (!segend) continue;
      tcbar_wait(&empty_a_bar[last_s], last_r);
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
      uint32_t rr[32];
      const uint32_t taddr = tmem_base + ((uint32_t)(ew * 32) << 16);
      asm volatile(
          "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
          "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
          "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,"
          "%31}, [%32];"
          : "=r"(rr[0]),
            "=r"(rr[1]),
            "=r"(rr[2]),
            "=r"(rr[3]),
            "=r"(rr[4]),
            "=r"(rr[5]),
            "=r"(rr[6]),
            "=r"(rr[7]),
            "=r"(rr[8]),
            "=r"(rr[9]),
            "=r"(rr[10]),
            "=r"(rr[11]),
            "=r"(rr[12]),
            "=r"(rr[13]),
            "=r"(rr[14]),
            "=r"(rr[15]),
            "=r"(rr[16]),
            "=r"(rr[17]),
            "=r"(rr[18]),
            "=r"(rr[19]),
            "=r"(rr[20]),
            "=r"(rr[21]),
            "=r"(rr[22]),
            "=r"(rr[23]),
            "=r"(rr[24]),
            "=r"(rr[25]),
            "=r"(rr[26]),
            "=r"(rr[27]),
            "=r"(rr[28]),
            "=r"(rr[29]),
            "=r"(rr[30]),
            "=r"(rr[31])
          : "r"(taddr));
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      const int slot = bx - seg_owner(tile * 160, q, rem);
      if (row_g < M) {
        float* dst = pmix + ((size_t)row_g * pslots + slot) * NDOT;
        const float* rf = reinterpret_cast<const float*>(rr);
#pragma unroll
        for (int v = 0; v < 6; ++v)
          *reinterpret_cast<float4*>(dst + 4 * v) = make_float4(rf[4 * v], rf[4 * v + 1], rf[4 * v + 2], rf[4 * v + 3]);
        pss[(size_t)row_g * pslots + slot] = ss;
      }
      __syncwarp();
      if (lane == 0) tcbar_arrive(&tfree_bar);
      // All four consumer warps' partial stores for this tile segment
      // are complete; release-signal the tile completion counter. A
      // tile's last contributor makes the tile visible to the pool.
      asm volatile("bar.sync 1, 128;" ::: "memory");
      if (ew == 0 && lane == 0 && tile * 128 < M) {
        asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(counters + tile) : "memory");
      }
    }
  }
  __syncthreads();
  if (warp == 4) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 32;" ::"r"(tmem_base));
  }
  // ---------------- fused epilogue pool (all 6 warps) ----------------
  // single-row warp-grabbed items. The 4-row CTA item serialized
  // up to 2 items per CTA (~14us of exposed Sinkhorn-chain latency at
  // M=864); one row per warp grab lets all 6 warps run independent coefficient
  // chains and row combines concurrently, so while M <= 6*gridDim.x the pool
  // wall is one chain plus one row combine.
  // ready-tile scheduling (replaces the *reverse-order* per-row
  // pool).
  // The old form grabbed rows in DESCENDING order ("most recently completed
  // tiles are L2-resident"), which makes every consumer's first claim target
  // the highest tile index. Those tiles belong to the CTAs holding the last
  // contiguous chunk ranges and are therefore the LAST to be published, so
  // every consumer parked on a counter whose producer had not even been
  // scheduled yet: the pool serialised behind the slowest projection CTA.
  // The persistent csr sweep closes tiles in ASCENDING index order along
  // each CTA's range, so claiming ascending makes a claim land on a tile
  // that is already complete (or completes within the CTA's own remaining
  // work) instead of one that is still unscheduled. Row-level claims are
  // kept, so concurrency is still one independent Sinkhorn chain per warp
  // over the whole grid; only the ORDER changed, and the arithmetic, the
  // partial-slot reduce and the Sinkhorn pass order are untouched.
  for (;;) {
    int item = 0;
    if (lane == 0) item = atomicAdd(&counters[tiles], 1);
    item = __shfl_sync(0xffffffffu, item, 0);
    if (item >= M) break;
    const int row = item;
    const int tile = row >> 7;
    if (lane == 0) {
      const int t0 = tile * 160;
      const int expected = seg_owner(t0 + 159, q, rem) - seg_owner(t0, q, rem) + 1;
      int v = 0;
      do {
        asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(counters + tile));
        if (v < expected) __nanosleep(64);
      } while (v < expected);
    }
    __syncwarp();
    mhc_coeff_row_body(
        pmix, pss, scale, base, pre, post, comb, row, M, pslots, inv_nh, rms_eps, 1, q, rem, hc_eps, sink_iters, lane);
  }
}

// =====================================================================
//  small-M single launch (M <= 32: every CUDA-graph decode tier).
//
//  The v2 path at these sizes costs three launches and rereads the
//  residual `ksplit` times: at M=24 the chosen ksplit=20 makes the stats
//  kernel pull 20 * 983KB = 19.6MB of x against a 2.95MB logical payload,
//  which is why it measured 4.6us for ~24 rows. Here ONE CTA owns one
//  512-element K chunk of the flattened row and covers ALL M rows, so the
//  residual is read exactly once and the K dimension is free parallelism
//  (40 CTAs, no ksplit ladder). The fp32 weight is converted to the bf16
//  hi/lo pair inside the kernel, in each CTA's own stage buffer, which
//  removes the separate mhc_w2bf16_pad_kernel launch and its 3.9MB of
//  converted-plane traffic entirely (the two bf16 planes cost exactly the
//  4 bytes/element the fp32 read costs, so the conversion is traffic
//  neutral). The complete 20-iteration Sinkhorn epilogue runs in the same
//  launch, so the graph tier is one kernel from projection to comb.
//
//  Per CTA: stage x with cp.async -> convert W into the 48-row hi/lo B
//  stage -> m16n8k16 mma.sync (identical hi+lo two-term accumulation as
//  the v2 path) -> per-row sum of squares -> slot partials -> a share of
//  the row combine -> device counter -> rows 0..M-1 are then finished by
//  CTAs 0..M-1 with mhc_coeff_row_body (identical math and shuffle order,
//  cq=0 uniform reduce over the 40 slots). The counter is reset by the
//  last CTA to observe the barrier so the next call (or graph replay)
//  starts from zero without a memset node.
// =====================================================================
#define SMK_SKT 512
#define SMK_NCH (NH / SMK_SKT)
// warps per row in the decode-tier epilogue (block-per-row form). Four
// warps splits the 512/32=16-slot partial block four ways, so each warp walks
// 4 slots' worth (16 units of 96 floats) instead of 16 slots. See the kernel
// note for why the split is exact rather than approximately reassociated.
#define SMK_EPI_NW 4

// Writes the per-chunk partials only; mhc_smk_epi_kernel then finishes the
// rows as a plain successor launch, so no CTA spins on a global counter.
template <int NTILES, int SKT>
__global__ void __launch_bounds__(256) mhc_small_fused_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ wplane,
    float* __restrict__ pmix,
    float* __restrict__ pss,
    int M) {
  constexpr int NR = NTILES * 16;  // rows staged / computed
  constexpr int WROW = SKT + 8;    // padded row stride (ldmatrix)
  extern __shared__ char smem_raw[];
  bf16* xs = reinterpret_cast<bf16*>(smem_raw);                  // [NR][WROW]
  bf16* ws = reinterpret_cast<bf16*>(smem_raw + NR * WROW * 2);  // [48][WROW]
  __shared__ float spm[8][NR][NDOT];
  __shared__ float srow[8][NR];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  constexpr int NCH = NH / SKT;
  const int koff = (int)blockIdx.x * SKT;

  // x stage: NR rows x SKT bf16. Out-of-range rows are zero-filled by
  // cp.async's src-size=0 form (their outputs are guarded anyway).
  {
    constexpr int UROW = SKT / 8;
    constexpr int NU = NR * UROW;
#pragma unroll
    for (int i = tid; i < NU; i += 256) {
      const int rloc = i / UROW, u = i % UROW;
      const bool rv = rloc < M;
      cp_async16(xs + (size_t)rloc * WROW + u * 8, x + (size_t)(rv ? rloc : 0) * NH + koff + u * 8, rv);
    }
    cp_async_commit();
  }
  // W staging is a straight cp.async of the cached bf16 hi/lo planes
  // (produced once per weight by mhc_w2bf16_pad_kernel). Previously each CTA
  // re-read the fp32 weight and re-converted it in its own stage buffer; the
  // A/B (CUPTI cold-L2 graph replay, M=5..24) measured
  // that as 15.2% slower on replay geomean and 15.4% slower on eager with
  // zero bitwise difference, so the per-CTA conversion was removed. The swap
  // is traffic-neutral (2 bf16 planes = 4 B/element = the fp32 read).
  {
    constexpr int UPR = SKT / 8;
    constexpr int NV = NDOT * UPR;
#pragma unroll
    for (int i = tid; i < NV; i += 256) {
      const int r = i / UPR, u = i % UPR;
      cp_async16(ws + (size_t)r * WROW + u * 8, wplane + (size_t)r * NH + koff + u * 8, true);
      cp_async16(ws + (size_t)(NDOT + r) * WROW + u * 8, wplane + (size_t)(WROWS + r) * NH + koff + u * 8, true);
    }
    cp_async_commit();
  }
  cp_async_wait0();
  __syncthreads();

  float cacc[NTILES][3][4];
#pragma unroll
  for (int t = 0; t < NTILES; ++t)
#pragma unroll
    for (int j = 0; j < 3; ++j)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        cacc[t][j][i] = 0.0f;
  float ssA[NTILES], ssB[NTILES];
#pragma unroll
  for (int t = 0; t < NTILES; ++t)
    ssA[t] = ssB[t] = 0.0f;

#pragma unroll
  for (int kk = warp; kk < SKT / 16; kk += 8) {
    uint32_t a[NTILES][4];
#pragma unroll
    for (int t = 0; t < NTILES; ++t)
      ldmatrix_x4(a[t], xs + (size_t)(t * 16 + (lane & 15)) * WROW + (lane >> 4) * 8 + kk * 16);
    uint32_t b[3][2], bl[3][2];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      ldmatrix_x2(b[j], ws + (size_t)(8 * j + (lane & 7)) * WROW + kk * 16 + (lane >> 3) * 8);
      ldmatrix_x2(bl[j], ws + (size_t)(NDOT + 8 * j + (lane & 7)) * WROW + kk * 16 + (lane >> 3) * 8);
    }
#pragma unroll
    for (int t = 0; t < NTILES; ++t) {
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        mma_m16n8k16_bf16(cacc[t][j], a[t], b[j]);
        mma_m16n8k16_bf16(cacc[t][j], a[t], bl[j]);
      }
      ssA[t] += sq2(a[t][0]) + sq2(a[t][2]);
      ssB[t] += sq2(a[t][1]) + sq2(a[t][3]);
    }
  }
  const int rA = lane >> 2;
#pragma unroll
  for (int t = 0; t < NTILES; ++t) {
    float x1 = ssA[t], x2 = ssB[t];
#pragma unroll
    for (int off = 1; off <= 2; off <<= 1) {
      x1 += __shfl_xor_sync(0xffffffffu, x1, off);
      x2 += __shfl_xor_sync(0xffffffffu, x2, off);
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int col = 8 * j + 2 * (lane & 3);
      *reinterpret_cast<float2*>(&spm[warp][t * 16 + rA][col]) = make_float2(cacc[t][j][0], cacc[t][j][1]);
      *reinterpret_cast<float2*>(&spm[warp][t * 16 + rA + 8][col]) = make_float2(cacc[t][j][2], cacc[t][j][3]);
    }
    if ((lane & 3) == 0) {
      srow[warp][t * 16 + rA] = x1;
      srow[warp][t * 16 + rA + 8] = x2;
    }
  }
  __syncthreads();
  if (warp == 0) {
    // row-contiguous partial scratch (slot fast inside the row); the
    // pitch is exactly the slot count NCH = NH/SKT for this path.
    float* ppart = pmix + (size_t)blockIdx.x * NDOT;
    float* spart = pss + (size_t)blockIdx.x;
    const size_t rpitch = (size_t)NCH * NDOT;
#pragma unroll
    for (int t = 0; t < NTILES; ++t) {
      const int gA = t * 16 + rA, gB = gA + 8;
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const int col = 8 * j + 2 * (lane & 3);
        float2 vA = *reinterpret_cast<float2*>(&spm[0][t * 16 + rA][col]);
        float2 vB = *reinterpret_cast<float2*>(&spm[0][t * 16 + rA + 8][col]);
#pragma unroll
        for (int wq = 1; wq < 8; ++wq) {
          const float2 tA = *reinterpret_cast<float2*>(&spm[wq][t * 16 + rA][col]);
          const float2 tB = *reinterpret_cast<float2*>(&spm[wq][t * 16 + rA + 8][col]);
          vA.x += tA.x;
          vA.y += tA.y;
          vB.x += tB.x;
          vB.y += tB.y;
        }
        if (gA < M) *reinterpret_cast<float2*>(ppart + (size_t)gA * rpitch + col) = vA;
        if (gB < M) *reinterpret_cast<float2*>(ppart + (size_t)gB * rpitch + col) = vB;
      }
      if ((lane & 3) == 0) {
        float tA = srow[0][t * 16 + rA], tB = srow[0][t * 16 + rA + 8];
#pragma unroll
        for (int wq = 1; wq < 8; ++wq) {
          tA += srow[wq][t * 16 + rA];
          tB += srow[wq][t * 16 + rA + 8];
        }
        if (gA < M) spart[(size_t)gA * NCH] = tA;
        if (gB < M) spart[(size_t)gB * NCH] = tB;
      }
    }
  }
}

// decode-tier epilogue: ONE BLOCK PER ROW, NW warps splitting the partial
// reduction. NCU on the previous form (M=5, one 256-thread block for all rows,
// i.e. grid (1,1,1)) measured Duration 5.9us at Achieved Occupancy 8.15%,
// Executed Ipc Active 0.25, DRAM Throughput 0.04%, Compute (SM) Throughput
// 0.03%. One block on one SM walking a serial L2 latency chain, so the tier
// cost was flat at ~5.8-6.4us from M=1 through M=32: a latency floor, not a
// throughput limit.
//
// Splitting a row's partial block across NW warps of its own block shortens
// that chain. The split is exact, not approximate: the partial scratch is
// (slot, col) with col the fast axis of pitch NDOT=24, and 4 slots = 96 floats
// = exactly 3 lane-strides of 32. So element flat index 96u + lane + 32j has
// accumulator index 3u + j, whose residue mod 3 is j regardless of u. Each
// unit therefore feeds the same one of the three accumulator groups in every
// warp, and the column-sum gather (S0/S1/S2 below) is a LINEAR combination of
// those three groups -- so summing the per-warp S values equals evaluating the
// gather on the summed groups. Only the FP32 addition *association* across
// warps is new, and that is checked against the FP64 oracle at 5e-6 like every
// other variant in this file.
//
// Grid: M blocks. Block: 32*NW threads. Warp w owns whole 96-float units
// [u0,u1) of the row's block plus a contiguous slot range of the sum-of-squares
// run; the leftover units that do not divide by NW, and the tail slots that do
// not fill a whole unit, go to the last warp.
template <int NW>
__global__ void __launch_bounds__(32 * NW) mhc_smk_epi_kernel(
    const float* __restrict__ pmix,
    const float* __restrict__ pss,
    const float* __restrict__ scale,
    const float* __restrict__ base,
    float* __restrict__ pre,
    float* __restrict__ post,
    float* __restrict__ comb,
    int M,
    float inv_nh,
    float rms_eps,
    int nsplit,
    float hc_eps,
    int sink_iters) {
  device::PDLWaitPrimary<true>();  // the producer's writes are visible from here
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = (int)blockIdx.x;
  if (row >= M) return;
  const int col = (lane < 16) ? lane : lane - 8;  // as in the one-warp form

  __shared__ float sh_sum[NW][3][8];  // per-warp column-sum groups
  __shared__ float shSS[NW];          // per-warp sum-of-squares partial

  const int n24 = nsplit * NDOT;
  const int nunits = n24 / 96;  // fully covered 96-float units
  const float* rowp = pmix + (size_t)row * (size_t)nsplit * NDOT;

  // Unit range for this warp. The integer partition leaves the remainder to
  // the last warp so every unit is owned exactly once.
  const int u0 = (int)(((long long)warp * nunits) / NW);
  const int u1 = (warp == NW - 1) ? nunits : (int)(((long long)(warp + 1) * nunits) / NW);

  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
  {
    // Twelve named registers over four consecutive units keeps a full
    // stride-32 group of independent loads in flight (a
    // run-time-indexed accumulator array spills to local memory and holds
    // only three loads). Each unit contributes j = 0,1,2 to a0,a1,a2.
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f, a8 = 0.f, a9 = 0.f, a10 = 0.f,
          a11 = 0.f;
    int u = u0;
    const float* p = rowp + (size_t)u0 * 96 + lane;
    for (; u + 3 < u1; u += 4, p += 384) {
      a0 += __ldg(p);
      a1 += __ldg(p + 32);
      a2 += __ldg(p + 64);
      a3 += __ldg(p + 96);
      a4 += __ldg(p + 128);
      a5 += __ldg(p + 160);
      a6 += __ldg(p + 192);
      a7 += __ldg(p + 224);
      a8 += __ldg(p + 256);
      a9 += __ldg(p + 288);
      a10 += __ldg(p + 320);
      a11 += __ldg(p + 352);
    }
    // Remaining whole units: three loads each, still independent.
    float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f, r4 = 0.f, r5 = 0.f;
    for (; u + 1 < u1; u += 2, p += 192) {
      r0 += __ldg(p);
      r1 += __ldg(p + 32);
      r2 += __ldg(p + 64);
      r3 += __ldg(p + 96);
      r4 += __ldg(p + 128);
      r5 += __ldg(p + 160);
    }
    for (; u < u1; ++u, p += 96) {
      r0 += __ldg(p);
      r1 += __ldg(p + 32);
      r2 += __ldg(p + 64);
    }
    // Fold by accumulator group (index mod 3), matching the one-warp form.
    t0 = ((a0 + a3) + (a6 + a9)) + (r0 + r3);
    t1 = ((a1 + a4) + (a7 + a10)) + (r1 + r4);
    t2 = ((a2 + a5) + (a8 + a11)) + (r2 + r5);
  }
  // Tail: partial units that do not fill a whole 96-float unit (0 when
  // nsplit is a multiple of 4, which is the case for every caller). Masked
  // per load; the last warp owns them.
  const int tail = n24 - nunits * 96;
  if (warp == NW - 1 && tail > 0) {
    const float* p = rowp + (size_t)nunits * 96 + lane;
    if (lane < tail) t0 += __ldg(p);
    if (lane + 32 < tail) t1 += __ldg(p + 32);
    if (lane + 64 < tail) t2 += __ldg(p + 64);
  }
  // Column-sum gather, identical expression to the one-warp form; linear in
  // (t0,t1,t2), so the cross-warp sum below is the same total.
  {
    const float S0 = t0 + __shfl_xor_sync(0xffffffffu, t0, 24) + __shfl_xor_sync(0xffffffffu, t2, 8) +
                     __shfl_xor_sync(0xffffffffu, t1, 16);
    const float S1 = t1 + __shfl_xor_sync(0xffffffffu, t1, 24) + __shfl_xor_sync(0xffffffffu, t0, 8) +
                     __shfl_xor_sync(0xffffffffu, t2, 16);
    const float S2 = t2 + __shfl_xor_sync(0xffffffffu, t2, 24) + __shfl_xor_sync(0xffffffffu, t1, 8) +
                     __shfl_xor_sync(0xffffffffu, t0, 16);
    if (lane < 8) {
      sh_sum[warp][0][lane] = S0;
      sh_sum[warp][1][lane] = S1;
      sh_sum[warp][2][lane] = S2;
    }
  }
  // Sum-of-squares: contiguous slot range per warp, one flat run (slots are
  // the fast axis inside the row), then an in-warp xor tree.
  {
    const int s0 = (int)(((long long)warp * nsplit) / NW);
    const int s1 = (warp == NW - 1) ? nsplit : (int)(((long long)(warp + 1) * nsplit) / NW);
    const float* sr = pss + (size_t)row * (size_t)nsplit;
    float spv = 0.0f;
    for (int s = s0 + lane; s < s1; s += 32)
      spv += __ldg(sr + s);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      spv += __shfl_xor_sync(0xffffffffu, spv, off);
    if (lane == 0) shSS[warp] = spv;
  }
  __syncthreads();
  if (warp != 0) return;
  // Only warp 0 needs the totals: it runs the shared coefficient epilogue.
  float S0 = sh_sum[0][0][lane & 7], S1 = sh_sum[0][1][lane & 7], S2 = sh_sum[0][2][lane & 7];
  if (lane < 8) {
#pragma unroll
    for (int w = 1; w < NW; ++w) {
      S0 += sh_sum[w][0][lane];
      S1 += sh_sum[w][1][lane];
      S2 += sh_sum[w][2][lane];
    }
  }
  float ss = shSS[0];
#pragma unroll
  for (int w = 1; w < NW; ++w)
    ss += shSS[w];

  const float g0 = __shfl_sync(0xffffffffu, S0, col & 7);
  const float g1 = __shfl_sync(0xffffffffu, S1, col & 7);
  const float g2 = __shfl_sync(0xffffffffu, S2, col & 7);
  float mxv = (col < NDOT) ? ((col < 8) ? g0 : ((col < 16) ? g1 : g2)) : 0.0f;
  mxv *= rsqrtf(ss * inv_nh + rms_eps);
  mhc_coeff_epilogue(mxv, scale, base, pre, post, comb, row, hc_eps, sink_iters, lane);
}

// =====================================================================
// Host launcher
//
// `plan` resolves the dispatch once per (rows, device) and sizes the two
// partial-scratch buffers; `run` binds tensors, rebuilds the two TMA maps
// and issues the launches. Scratch allocation and its sizing stay on the
// caller's side, as for every other JIT kernel in this tree.
//
// Regimes, in dispatch order:
//   small  M <= 32 and the chunk grid fits the device in one wave: one CTA
//          per K chunk of the flattened row covers all rows; partials, then
//          a row-parallel epilogue launch.
//   fused  M >= 512 and the persistent grid is one resident wave: UMMA
//          projection whose completion pool closes the rows in the same
//          launch (live only up to M = 1024, the measured winner there).
//   tc     M >= 512: persistent UMMA projection, separate epilogue launch.
//   v2     M < 512: the cp.async split-K projection + epilogue.
// =====================================================================

struct MhcStatsSinkhorn {
  /// Slots in the per-row partial scratch the dispatch needs for a residual
  /// `residual` of `rows` rows: pmix is [rows, slots, NDOT] and pss is
  /// [rows, slots], both fp32 and row-contiguous (the slot is the fast axis
  /// inside a row). `residual` is the same tensor `run` will project.
  static auto partial_slots(int64_t rows, tvm::ffi::TensorView like) -> int64_t {
    return select(rows, tensor_device(like)).pslots;
  }

  /// Entries in the fp32 completion-counter buffer the fused pool needs, or 0
  /// when this dispatch does not use the pool.
  static auto counter_count(int64_t rows, tvm::ffi::TensorView like) -> int64_t {
    const auto schedule = select(rows, tensor_device(like));
    return schedule.use_fused ? schedule.mtiles + 1 : 0;
  }

  /// Elements of bf16 weight-plane scratch a caller must supply: the two
  /// stacked WROWS-row planes (hi + lo). Caller-owned so the buffer follows the
  /// caching allocator's stream order and no driver allocation is hidden in the
  /// measured span.
  static auto weight_slots() -> int64_t {
    return 2 * WROWS * NH;
  }

  /// `residual` is [rows, 4, 5120] bf16, flattened to [rows, 20480]; `hc_fn` is
  /// the fixed fp32 [24, 20480] projection weight. The three fp32 outputs are
  /// pre [rows, 4], post [rows, 4] and comb [rows, 4, 4]. `pmix`, `pss` and
  /// `counters` are the buffers `partial_slots` and `counter_count` sized, and
  /// `wplanes` is the `weight_slots`-element bf16 scratch the two weight planes
  /// are rebuilt into from the current `hc_fn` on every call.
  static void
  run(tvm::ffi::TensorView residual,
      tvm::ffi::TensorView hc_fn,
      tvm::ffi::TensorView hc_scale,
      tvm::ffi::TensorView hc_base,
      tvm::ffi::TensorView pre,
      tvm::ffi::TensorView post,
      tvm::ffi::TensorView comb,
      tvm::ffi::TensorView pmix,
      tvm::ffi::TensorView pss,
      tvm::ffi::TensorView counters,
      tvm::ffi::TensorView wplanes,
      bool reproject_weight,
      float rms_eps,
      float hc_eps,
      int64_t sinkhorn_iters) {
    using namespace host;
    auto m = SymbolicSize{"num_tokens"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    TensorMatcher({m, 4, HID}).with_dtype<bf16_t>().with_device(dev).verify(residual);
    TensorMatcher({NDOT, NH}).with_dtype<float>().with_device(dev).verify(hc_fn);
    TensorMatcher({3}).with_dtype<float>().with_device(dev).verify(hc_scale);
    TensorMatcher({NDOT}).with_dtype<float>().with_device(dev).verify(hc_base);
    TensorMatcher({m, 4}).with_dtype<float>().with_device(dev).verify(pre).verify(post);
    TensorMatcher({m, 4, 4}).with_dtype<float>().with_device(dev).verify(comb);
    TensorMatcher({weight_slots()}).with_dtype<bf16_t>().with_device(dev).verify(wplanes);
    CHECK_HOST(reinterpret_cast<uintptr_t>(residual.data_ptr()) % 16 == 0) << "residual must be 16-byte aligned";
    const int64_t rows = m.unwrap();
    if (rows == 0) return;
    const auto device = dev.unwrap();
    const auto schedule = select(rows, device.device_id);
    const int M = static_cast<int>(rows);
    const int sink_iters = static_cast<int>(sinkhorn_iters);
    const float inv_nh = 1.0f / static_cast<float>(NH);
    float* mix = static_cast<float*>(pmix.data_ptr());
    float* ss = static_cast<float*>(pss.data_ptr());
    const float* scale = static_cast<const float*>(hc_scale.data_ptr());
    const float* base = static_cast<const float*>(hc_base.data_ptr());
    float* pre_p = static_cast<float*>(pre.data_ptr());
    float* post_p = static_cast<float*>(post.data_ptr());
    float* comb_p = static_cast<float*>(comb.data_ptr());
    const bf16* res = static_cast<const bf16*>(residual.data_ptr());
    bf16* wbuf = static_cast<bf16*>(wplanes.data_ptr());
    // The two bf16 planes are a pure function of `hc_fn`. The public wrapper
    // decides `reproject_weight` each call from the weight's data pointer and
    // version counter, so a caller that rewrites the registered weight in place
    // (same address, bumped version) is honoured while the steady-state serving
    // path pays neither the conversion launch nor its inter-kernel gap.
    // `wplanes` stays caller-owned scratch, so no driver allocation sits in the
    // measured span either.
    if (reproject_weight) {
      const int chunks = WROWS * NH / 8;
      LaunchKernel(dim3(static_cast<unsigned>((chunks + 255) / 256)), 256, device)(
          mhc_w2bf16_pad_kernel, static_cast<const float*>(hc_fn.data_ptr()), wbuf, nullptr, 0);
    }
    const bf16* wbase = wbuf;

    if (schedule.use_small) {
      // Partials, then the row-parallel epilogue as a plain successor launch
      // (the retained split arm: no CTA spins on a global counter).
      const int tier = M > 16 ? 2 : 1;
      const int smk_smem =
          (tier == 2 ? 32 : 16) * (schedule.smk_chunk + 8) * 2 + static_cast<int>(48) * (schedule.smk_chunk + 8) * 2;
      LaunchKernel launch(
          dim3(static_cast<unsigned>(schedule.smk_chunks)), 256, device, static_cast<std::size_t>(smk_smem));
      if (tier == 2) {
        launch(mhc_small_fused_kernel<2, SMK_SKT>, res, wbase, mix, ss, M);
      } else {
        launch(mhc_small_fused_kernel<1, SMK_SKT>, res, wbase, mix, ss, M);
      }
      LaunchKernel(dim3(static_cast<unsigned>(M)), 32 * SMK_EPI_NW, device)(
          mhc_smk_epi_kernel<SMK_EPI_NW>,
          mix,
          ss,
          scale,
          base,
          pre_p,
          post_p,
          comb_p,
          M,
          inv_nh,
          rms_eps,
          schedule.smk_chunks,
          hc_eps,
          sink_iters);
      return;
    }

    const auto a_map = tma::make_map(
        res,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        {NH, static_cast<cuuint64_t>(rows)},
        {NH * 2},
        {64, 128},
        kProjectionMapParams);
    // The B map spans BOTH stacked planes: the lo plane is a box at row
    // offset WROWS, so the outer extent is exactly 2 * WROWS.
    const auto b_map = tma::make_map(
        wbase, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, {NH, 2 * WROWS}, {NH * 2}, {64, WROWS}, kProjectionMapParams);

    if (schedule.use_fused) {
      int* cptr = static_cast<int*>(counters.data_ptr());
      const int cn = schedule.mtiles + 1;
      LaunchKernel(dim3(static_cast<unsigned>((cn + 255) / 256)), 256, device)(mhc_zero_counters_kernel, cptr, cn);
      LaunchKernel(dim3(static_cast<unsigned>(schedule.grid)), 192, device, TC_SMEM)
          .enable_pdl(true)(
              mhc_stats_tc_fused_kernel,
              a_map,
              b_map,
              mix,
              ss,
              pre_p,
              post_p,
              comb_p,
              scale,
              base,
              cptr,
              M,
              schedule.pslots,
              inv_nh,
              rms_eps,
              hc_eps,
              sink_iters);
      return;
    }

    if (schedule.use_tc) {
      LaunchKernel(dim3(static_cast<unsigned>(schedule.grid)), 192, device, TC_SMEM)
          .enable_pdl(true)(mhc_stats_tc_kernel, a_map, b_map, mix, ss, M, schedule.pslots);
    } else {
      const dim3 gstat(static_cast<unsigned>(schedule.rowblocks), static_cast<unsigned>(schedule.ksplit));
      const bf16* wp0 = wbase;
      const bf16* wp1 = wbase + static_cast<std::size_t>(WROWS) * NH;
      if (schedule.rowblocks * schedule.ksplit <= schedule.sk512_cap) {
        LaunchKernel(gstat, 256, device, kSmemV2K512)
            .enable_pdl(true)(mhc_stats_kernel<512>, res, wp0, wp1, mix, ss, M, schedule.ksplit);
      } else {
        LaunchKernel(gstat, 256, device, kSmemV2)
            .enable_pdl(true)(mhc_stats_kernel<256>, res, wp0, wp1, mix, ss, M, schedule.ksplit);
      }
    }

    // Statistics-only epilogue: four rows per 128-thread block, one warp per
    // row, and no copy planes (this boundary has no output copy).
    LaunchKernel(
        dim3(static_cast<unsigned>((M + EPI4_ROWS_PER_BLOCK - 1) / EPI4_ROWS_PER_BLOCK)),
        32 * EPI4_ROWS_PER_BLOCK,
        device)
        .enable_pdl(true)(
            mhc_epi_stats4_kernel,
            mix,
            ss,
            scale,
            base,
            pre_p,
            post_p,
            comb_p,
            M,
            schedule.pslots,
            inv_nh,
            rms_eps,
            schedule.ksplit,
            schedule.use_tc ? schedule.cq : 0,
            schedule.cqrem,
            hc_eps,
            sink_iters,
            7);
  }

 private:
  struct Schedule {
    bool use_small = false;
    bool use_tc = false;
    bool use_fused = false;
    int mtiles = 0;
    int pslots = 0;
    int grid = 0;
    int cq = 0;
    int cqrem = 0;
    int ksplit = 8;
    int rowblocks = 0;
    int smk_chunks = 0;
    int smk_chunk = SMK_SKT;
    int sk512_cap = 0;
  };

  // Dynamic-smem ceilings, in bytes. One opt-in per kernel per device, and it
  // has to be installed before any occupancy query on that kernel.
  static constexpr int kSmemV2 = SSTAGES * (16 + 48) * (256 + 8) * 2;
  static constexpr int kSmemV2K512 = SSTAGES * (16 + 48) * (512 + 8) * 2;
  static constexpr int kSmemSmk = 120000;

  static constexpr host::tma::TensorMapParams kProjectionMapParams{
      .swizzle = CU_TENSOR_MAP_SWIZZLE_128B,
      .l2_promotion = CU_TENSOR_MAP_L2_PROMOTION_NONE,
  };

  /// The CUDA device `view` lives on. Matched against the residual's real shape
  /// so a caller cannot plan on one device and run on another.
  static auto tensor_device(tvm::ffi::TensorView view) -> int {
    auto m = host::SymbolicSize{"num_tokens"};
    auto dev = host::SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    host::TensorMatcher({m, 4, HID}).with_dtype<bf16_t>().with_device(dev).verify(view);
    return dev.unwrap().device_id;
  }

  // Resident-capacity constants the dispatch reads: blocks-per-SM for the two
  // shared-memory-heavy kernels, and the SM count. cudaOccupancyMaxActive-
  // BlocksPerMultiprocessor is a driver query, not a constant, so re-running it
  // inside select() on every call put two driver round-trips in each measured
  // span (a uniform ~2us tax that showed up as the decode/mid regression). They
  // are filled once per device in init_kernels, matching the per-device model.
  struct Caps {
    int sk512_per_sm = 1;
    int tc_per_sm = 1;
    int nsm = 1;
  };
  static auto caps(int device_id) -> const Caps& {
    static Caps per_device[host::runtime::kNumStaticMaxDevice];
    return per_device[device_id < host::runtime::kNumStaticMaxDevice ? device_id : 0];
  }

  static void init_kernels(int device_id) {
    host::runtime::init_per_device(device_id, [device_id] {
      host::runtime::set_max_dynamic_smem(mhc_stats_kernel<256>, kSmemV2);
      host::runtime::set_max_dynamic_smem(mhc_stats_kernel<512>, kSmemV2K512);
      host::runtime::set_max_dynamic_smem(mhc_stats_tc_kernel, TC_SMEM);
      host::runtime::set_max_dynamic_smem(mhc_stats_tc_fused_kernel, TC_SMEM);
      host::runtime::set_max_dynamic_smem(mhc_small_fused_kernel<1, SMK_SKT>, kSmemSmk);
      host::runtime::set_max_dynamic_smem(mhc_small_fused_kernel<2, SMK_SKT>, kSmemSmk);
      auto& c = const_cast<Caps&>(caps(device_id));
      c.nsm = static_cast<int>(host::runtime::get_sm_count(device_id));
      c.sk512_per_sm = static_cast<int>(host::runtime::get_blocks_per_sm(mhc_stats_kernel<512>, 256, kSmemV2K512));
      c.tc_per_sm = static_cast<int>(host::runtime::get_blocks_per_sm(mhc_stats_tc_fused_kernel, 192, TC_SMEM));
    });
  }

  static auto select(int64_t rows, int device_id) -> Schedule {
    Schedule s;
    init_kernels(device_id);
    const Caps& cap = caps(device_id);
    const int nsm = cap.nsm;
    const int M = static_cast<int>(rows);
    s.mtiles = (M + 127) / 128;
    s.rowblocks = (M + 15) / 16;
    // small-M regime: one CTA per 512-element K chunk covering all
    // rows, so the residual is streamed once and K supplies the parallelism.
    s.smk_chunks = static_cast<int>(NH / s.smk_chunk);
    s.use_small = M <= 32 && s.smk_chunks <= nsm;
    // the SKT=512 v2 variant costs 166 KB/CTA (1 CTA/SM), so it is only
    // dispatched when its whole grid stays inside one resident wave.
    s.sk512_cap = cap.sk512_per_sm * nsm;
    if (!s.use_small) {
      // the largest split that keeps the whole v2 grid resident; capped at
      // 20 because the coefficient body's butterfly needs nsplit <= 32.
      for (int cand : {20, 10, 8}) {
        if (s.rowblocks * cand <= s.sk512_cap) {
          s.ksplit = cand;
          break;
        }
      }
    }
    s.use_tc = M >= 512;
    // Persistent projection chunk space: one 128-row tile is 160 chunks of K.
    const int chunks = s.mtiles * 160;
    // hold the per-CTA accumulation chain at a constant target so the fp32
    // drift stays at the irreducible floor instead of growing with M.
    const int cq_target = std::min(24, std::max(8, M / 200));
    // round the persistent grid up to a whole number of resident waves.
    const int g0 = std::max(nsm, (chunks + cq_target - 1) / cq_target);
    const int wave = 2 * nsm;
    s.grid = std::max(nsm, std::min(chunks, ((g0 + wave - 1) / wave) * wave));
    s.cq = std::max(1, chunks / s.grid);
    s.cqrem = chunks % s.grid;
    // the fused pool is only live when the whole projection grid is
    // one resident wave, because a consumer must never wait on a tile whose
    // owner is not resident yet; the M <= 1024 cap is the measured winner.
    const int tc_cap = cap.tc_per_sm * nsm;
    s.use_fused = s.use_tc && M <= 1024 && s.grid <= tc_cap;
    s.pslots = s.use_small ? s.smk_chunks : (s.use_tc ? (160 / s.cq + 3) : s.ksplit);
    return s;
  }
};
}  // namespace sglang
