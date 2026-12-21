// SM90 paged decode attention over an NVFP4 KV cache stored in a page-major, write-time permuted layout.
//
// Numbers: standard NVFP4 (e2m1 code * e4m3 scale per 16 values * fp32 global scale per layer), the same numbers
// as `--kv-cache-dtype nvfp4`; only the byte order inside a page differs (layout contract:
// sglang/kernels/ops/kvcache/sm90_nvfp4_pages.py). One page = 64 tokens of one KV head = 9216 bytes:
// K codes 4096 | K scales 512 | V codes 4096 | V scales 512.
//
// Kernel structure (one CTA per (split, kv head, request), 288 threads):
//   - warp 8 is a TMA producer: it streams 256-token stages (four pages, codes and scales together) into shared
//     memory, double-buffered with mbarriers; page ids come from the page table one stage ahead;
//   - warps 0-7 are two compute warpgroups, each owning half of a stage (128 tokens) with its own online-softmax
//     state, merged at the end;
//   - operand swap: S^T = K q^T and O^T = V^T P^T with wgmma.m64n8k16, so the decoded K and V^T are the register
//     A operand and never go back to shared memory; query heads are the N = 8 columns (G = 4: four real heads and
//     four zero rows; G = 8: all eight real);
//   - E2M1 -> FP16 by bit placement: code (s e1 e0 m) is written so that (e1 e0 m) sits at FP16 bits 11..9 and s at
//     bit 15, which is the value * 2^-14 (0.5 becomes the FP16 subnormal 2^-15, exact). A 32-bit word holds four
//     pairs (low / high half of an f16x2 register, same relative position in both halves):
//       slot A: value bits 9-11, sign 15      ->  w & 0x8E008E00
//       slot B: value bits 6-8,  sign 12      ->  (w << 3) & 0x8E008E00
//       slot C: value bits 0-2,  sign 13      ->  ((w << 9) & 0x0E000E00) | ((w << 2) & 0x80008000)
//       slot D: value bits 3-5,  sign 14      ->  ((w << 6) & 0x0E000E00) | ((w << 1) & 0x80008000)
//   - E4M3 block scales are applied with HMUL2 after reconstruction (Hopper tensor cores have no block scaling);
//     cvt.rn.f16x2.e4m3x2 turns two scale bytes into an f16x2. The fp32 global scales and the 2^14 go into the
//     closing multiplies (score_mul, out_mul);
//   - the last, partial stage of a sequence is compiled separately and masked (scores -inf, V halves zeroed, so
//     stale page bytes past the end cannot inject NaN);
//   - q is read as bf16 and rounded to fp16 into shared memory by the kernel itself;
//   - split-KV: each split writes a normalized partial O and (m, l) in base 2; the merge kernel combines them. With
//     one split the CTA writes the output itself (one launch).
//
// Register / shared-memory word layouts (K word (lane t, word i), rows g / g+8 loaded separately):
//   A = (dims 32i+2t, +1) = R0 of k-step 2i, B = (32i+2t+8, +9) = R2 of k-step 2i,
//   C = (32i+16+2t, +1) = R0 of k-step 2i+1, D = (32i+24+2t, +1) = R2 of k-step 2i+1.
//   K scales per 256-token stage (2 KB): [wg 2][sub 2][warp 4][g 8][k 4][(grp 2k: row g, row g+8),
//   (grp 2k+1: row g, row g+8)].
//   V word [wg][kh][mt][warp][lane][kk] with A = R0 (dim g; tokens 2t, 2t+1), B = R1 (dim g+8; same),
//   C = R2 (dim g; tokens 2t+8, 2t+9), D = R3 (dim g+8; same).
//   V scales per stage (2 KB): [wg 2][kh 2][mt 2][warp 4][t 4][kk 4][j 2][e 2], token
//   128wg + 16(4kh+kk) + 2t + 8j + e, group 4mt + warp.
//
// Ported from flashinfer-ai/flashinfer#10152 (experimental sm90_nvfp4_decode); design and measurements:
// arXiv 2611.30027.

#pragma once

#include <sgl_kernel/once.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <type_traits>

namespace sglang {

namespace sm90_nvfp4 {

inline constexpr int kHeadDim = 128;
inline constexpr int kPageSize = 64;
inline constexpr int kRowBytes = 64;  // K codes per token
inline constexpr int kStage = 256;    // tokens per pipeline stage (four pages)
inline constexpr int kHalf = 128;     // tokens per compute warpgroup and stage
inline constexpr int kComputeWarps = 8;
inline constexpr int kThreads = kComputeWarps * 32 + 32;  // + one producer warp
inline constexpr int kQRows = 8;                          // wgmma N: query heads per kv head, zero-padded
inline constexpr int kNumStages = 2;                      // shared-memory stages
inline constexpr int kCodeBytes = kStage * kRowBytes;     // 16 KB of K (or V) codes per stage
inline constexpr int kScaleBytes = kStage * 8;            // 2 KB of K (or V) E4M3 scales per stage
inline constexpr int kPageCodeBytes = kCodeBytes / 4;     // 4096
inline constexpr int kPageScaleBytes = kScaleBytes / 4;   // 512
inline constexpr int kPageBytes = 2 * (kPageCodeBytes + kPageScaleBytes);  // 9216 per (page, kv head)
// P is scaled by 2^kPShift before the FP16 round: with a dominant attention sink most p are ~1e-4 and would fall
// into FP16 subnormals. l and O scale together, so O / l and the split merge are unchanged; the merge removes it from
// the log-sum-exp.
inline constexpr float kPShift = 10.f;
// Consumer mbarrier wait: suspend-time hint (ns), so a waiting warp sleeps instead of re-polling.
inline constexpr uint32_t kConsumerSuspendNs = 1000000u;
// Producer wait: sleep between polls; tight polling takes issue slots from the compute warps on the same scheduler.
inline constexpr uint32_t kProducerSleepNs = 128u;

template <int G>
constexpr size_t decode_smem_bytes() {
  return 2 * kNumStages * (kCodeBytes + kScaleBytes) + kQRows * kHeadDim * 2 + 2 * kQRows * kHalf * 2 +
         2 * (16 * G) * 4 + 2 * kNumStages * 8;
}

}  // namespace sm90_nvfp4

namespace device::sm90_nvfp4::ptx {

// mbarrier.try_wait.parity with __nanosleep between polls (the producer side).
SGL_DEVICE void mbar_try_wait_parity_sleep(uint64_t* bar, uint32_t parity, uint32_t sleep_ns) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  uint32_t done = 0;
  while (true) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
                 : "=r"(done)
                 : "r"(addr), "r"(parity)
                 : "memory");
    if (done) break;
    __nanosleep(sleep_ns);
  }
}

SGL_DEVICE void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
SGL_DEVICE void wgmma_commit_group() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int N>
SGL_DEVICE void wgmma_wait_group() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}

// D(64x8, fp32) += A(64x16, fp16, registers) * B(16x8, fp16, shared memory), B K-major.
SGL_DEVICE void wgmma_m64n8k16_f32_f16_rs(float (&d)[4], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %9, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

// cvt.rn.f16x2.e4m3x2: the two E4M3 bytes in the low 16 bits -> f16x2.
SGL_DEVICE uint32_t cvt_rn_f16x2_e4m3x2(uint32_t lo16) {
  uint32_t r;
  asm("{\n .reg .b16 x;\n cvt.u16.u32 x, %1;\n cvt.rn.f16x2.e4m3x2 %0, x;\n}" : "=r"(r) : "r"(lo16));
  return r;
}

SGL_DEVICE uint32_t mul_rn_f16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

// a * (s.lo, s.lo) and a * (s.hi, s.hi), written with mov.b32 {x, x} so ptxas can use HMUL2's .H0_H0 / .H1_H1
// operand selectors instead of a separate PRMT.
SGL_DEVICE uint32_t mul_rn_f16x2_lo(uint32_t a, uint32_t s) {
  uint32_t r;
  asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {l, l};\n mul.rn.f16x2 %0, %1, t;\n}"
      : "=r"(r)
      : "r"(a), "r"(s));
  return r;
}
SGL_DEVICE uint32_t mul_rn_f16x2_hi(uint32_t a, uint32_t s) {
  uint32_t r;
  asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {h, h};\n mul.rn.f16x2 %0, %1, t;\n}"
      : "=r"(r)
      : "r"(a), "r"(s));
  return r;
}

}  // namespace device::sm90_nvfp4::ptx

namespace device::sm90_nvfp4 {

using namespace ::sglang::sm90_nvfp4;

SGL_DEVICE uint32_t fA(uint32_t w) {
  return w & 0x8E008E00u;
}
SGL_DEVICE uint32_t fB(uint32_t w) {
  return (w << 3) & 0x8E008E00u;
}
SGL_DEVICE uint32_t fC(uint32_t w) {
  return ((w << 9) & 0x0E000E00u) | ((w << 2) & 0x80008000u);
}
SGL_DEVICE uint32_t fD(uint32_t w) {
  return ((w << 6) & 0x0E000E00u) | ((w << 1) & 0x80008000u);
}

// No-swizzle K-major descriptor: core matrices of 8 rows x 16 bytes, core matrix kc at byte offset 128 * kc along K
// (LBO = 128); SBO is unused with N = 8 (one 8-row group) and also set to 128. One k-step of 16 is +256 bytes, i.e.
// +16 in the descriptor.
SGL_DEVICE uint64_t make_desc(uint32_t addr) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)(128 >> 4) << 16;
  d |= (uint64_t)(128 >> 4) << 32;
  return d;
}

SGL_DEVICE void fence_operand(float& x) {
  asm volatile("" : "+f"(x)::"memory");
}

// pages (num_pages, num_kv_heads, kPageBytes) uint8; page_table (batch, max_pages) int32 (64-token pages); seq_lens
// (batch) int32 >= 0 (0 gives a zero output and LSE -inf); q (batch, num_kv_heads * G, 128) bf16, rounded to fp16
// into the kernel's zero-padded 8-row layout in shared memory.
// With splits > 1: out_o (batch, num_kv_heads, splits, G, 128) fp32, normalized per split; out_ml (..., G, 2) =
// (base-2 max, sum); splits with no tokens write O = 0, l = 0, m = -inf; merge_kernel finishes.
// With splits == 1 the CTA writes the final bf16 output (batch, num_kv_heads * G, 128) and, if lse is not null, the
// base-2 log-sum-exp itself.
template <int G>
__global__ void __launch_bounds__(kThreads, 2) paged_decode_kernel(
    const __nv_bfloat16* __restrict__ q,
    float* __restrict__ out_o,
    float* __restrict__ out_ml,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse,
    int32_t num_kv_heads,
    float score_mul,
    float out_mul,
    const uint8_t* __restrict__ pages,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ seq_lens,
    int32_t max_pages) {
  static_assert(G == 4 || G == 8, "G must be 4 or 8");
  namespace ptx = ::sglang::device::ptx;
  namespace lptx = ::sglang::device::sm90_nvfp4::ptx;
  constexpr int NST = kNumStages, D = kHeadDim, NPAD = kQRows, HALF = kHalf, STAGE = kStage;
  constexpr int ROW_BYTES = kRowBytes, SCQ = kPageScaleBytes, PAGE_BYTES = kPageBytes;
  constexpr int NCWARPS = kComputeWarps, NTHREADS = kThreads;
  static_assert(NTHREADS == 288 && NST == 2, "the stage loop below assumes two stages and 288 threads");
  extern __shared__ __align__(128) uint8_t smem[];
  // NST * 4 pages, page-major: page j of slot s at s_k + (4 s + j) * PAGE_BYTES
  uint8_t* s_k = smem;
  __half* s_q = reinterpret_cast<__half*>(smem + 2 * NST * (kCodeBytes + kScaleBytes));
  __half* s_p = s_q + NPAD * D;
  float* s_wmax = reinterpret_cast<float*>(s_p + 2 * NPAD * HALF);
  float* s_lc = s_wmax + 16 * G;
  uint64_t* full = reinterpret_cast<uint64_t*>(s_lc + 16 * G);
  uint64_t* empty = full + NST;

  const int split = blockIdx.x, h = blockIdx.y, b = blockIdx.z, splits = gridDim.x;
  const size_t bh = (size_t)b * num_kv_heads + h;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int len = seq_lens[b];
  const int nstb = (len + STAGE - 1) / STAGE, per = (nstb + splits - 1) / splits;
  const int g0 = split * per;  // first stage of this split within the sequence
  const int niter = max(0, min(nstb, g0 + per) - g0);
  if (niter == 0 && splits == 1) {  // seq_len 0 without a merge: zero output, LSE -inf (out_o is not allocated)
    __nv_bfloat16* o = out + (bh * G) * D;
    for (int i = tid; i < G * D; i += NTHREADS)
      o[i] = __float2bfloat16(0.f);
    if (lse != nullptr && tid < G) lse[bh * G + tid] = -INFINITY;
    return;
  }
  if (niter == 0) {  // nothing for this split: a neutral partial for the merge
    float* o = out_o + ((bh * splits + split) * G) * D;
    for (int i = tid; i < G * D; i += NTHREADS)
      o[i] = 0.f;
    if (tid < G) {
      float* ml = out_ml + ((bh * splits + split) * G + tid) * 2;
      ml[0] = -INFINITY, ml[1] = 0.f;
    }
    return;
  }

  // q rows of this kv head (query heads bh * G + n), bf16 -> fp16 (round to nearest); rows G..7 are zero
  for (int i = tid; i < NPAD * D; i += NTHREADS) {
    const int n = i / D, dim = i % D;
    s_q[(dim / 8) * 64 + n * 8 + dim % 8] =
        n < G ? __float2half_rn(__bfloat162float(q[(bh * G + n) * D + dim])) : __float2half(0.f);
  }
  for (int i = tid; i < 2 * NPAD * HALF; i += NTHREADS)
    s_p[i] = __float2half(0.f);
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) {
      ptx::mbar_init(&full[s], 1);
      ptx::mbar_init(&empty[s], NCWARPS);
    }
    ptx::fence_barrier_init();
  }
  ptx::fence_proxy_async_shared();
  __syncthreads();

  // ---- producer warp
  if (warp == NCWARPS) {
    if (lane == 0) {
      int nxt[4];  // page ids of the next stage
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int pj = g0 * 4 + j;
        nxt[j] = pj * kPageSize < len ? page_table[(size_t)b * max_pages + pj] : 0;
      }
      for (int it = 0; it < niter; ++it) {
        const int s = it % NST;
        lptx::mbar_try_wait_parity_sleep(&empty[s], ((it / NST) & 1) ^ 1, kProducerSleepNs);
        const int pg0 = (g0 + it) * 4, nvalid = min(4, (len - pg0 * kPageSize + kPageSize - 1) / kPageSize);
        int ids[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          ids[j] = nxt[j];
        if (it + 1 < niter) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int pj = pg0 + 4 + j;
            nxt[j] = pj * kPageSize < len ? page_table[(size_t)b * max_pages + pj] : 0;
          }
        }
        ptx::mbar_arrive_expect_tx(&full[s], nvalid * PAGE_BYTES);
        for (int j = 0; j < nvalid; ++j)
          ptx::cp_async_bulk_g2s(
              s_k + (s * 4 + j) * PAGE_BYTES,
              pages + ((size_t)ids[j] * num_kv_heads + h) * PAGE_BYTES,
              PAGE_BYTES,
              &full[s]);
      }
    }
    return;
  }

  // ---- compute warpgroups
  const int wg = warp / 4, wi = warp % 4, g = lane / 4, t = lane % 4, hp = t & 1;
  const bool hi = t >= 2;
  constexpr int NR = G == 8 ? 2 : 1;       // token rows per lane in the softmax (g and g + 8 when G = 8)
  const int hb = G == 8 ? 2 * t : 2 * hp;  // this lane's two query heads: hb, hb + 1
  constexpr int RED0 = G == 8 ? 4 : 2;     // first xor offset of the over-token reductions
  const uint64_t desc_q = make_desc(static_cast<uint32_t>(__cvta_generic_to_shared(s_q)));
  __half* Pw = s_p + wg * NPAD * HALF;
  const uint64_t desc_p = make_desc(static_cast<uint32_t>(__cvta_generic_to_shared(Pw)));
  float ma = -INFINITY, mb = -INFINITY, la = 0.f, lb = 0.f;
  float O[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

  // Loop control on niter / len (read from global memory) goes through warp votes, which ptxas knows are uniform.
  auto uni = [](bool c) { return __all_sync(0xffffffffu, c); };
  // The last, partial stage (tail) runs once after the loop, so the hot loop holds exactly the NST full-stage bodies
  // without masking code.
  const bool has_tail = uni((g0 + niter) * STAGE > len);
  const int nfull = niter - (has_tail ? 1 : 0);

  auto stage_body = [&](auto tail_c, const int s, const int it) {
    const int tbase = (g0 + it) * STAGE;  // first token of this stage in the sequence
    using TailT = decltype(tail_c);
    constexpr bool tail = TailT::value;

    // ---- S^T = K q^T
    float sc[2][NR][2];
    float dq[2][4];
    // one subtile's scores from its accumulator (G = 4: lanes t = 2, 3 take row + 8 from lane t - 2)
    auto qk_scores = [&](int sub) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
        fence_operand(dq[sub][i]);
      if constexpr (G == 8) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          sc[sub][r][0] = dq[sub][2 * r] * score_mul;
          sc[sub][r][1] = dq[sub][2 * r + 1] * score_mul;
          if constexpr (tail) {
            if (tbase + wg * HALF + sub * 64 + wi * 16 + g + 8 * r >= len) sc[sub][r][0] = sc[sub][r][1] = -INFINITY;
          }
        }
      } else {
        const float u2 = __shfl_up_sync(0xffffffffu, dq[sub][2], 2);
        const float u3 = __shfl_up_sync(0xffffffffu, dq[sub][3], 2);
        sc[sub][0][0] = (hi ? u2 : dq[sub][0]) * score_mul;
        sc[sub][0][1] = (hi ? u3 : dq[sub][1]) * score_mul;
        if constexpr (tail) {
          if (tbase + wg * HALF + sub * 64 + wi * 16 + g + (hi ? 8 : 0) >= len)
            sc[sub][0][0] = sc[sub][0][1] = -INFINITY;
        }
      }
    };
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      uint32_t A[8][4];
      // rows r0, r0 + 8 of the warpgroup's half lie in page 2 wg + sub of the slot, at row r0 % 64
      const uint8_t* pg = s_k + (s * 4 + wg * 2 + sub) * PAGE_BYTES;
      const uint8_t* krow = pg + (wi * 16 + g) * ROW_BYTES;
      const uint4 w0 = *reinterpret_cast<const uint4*>(krow + t * 16);
      const uint4 w1 = *reinterpret_cast<const uint4*>(krow + 8 * ROW_BYTES + t * 16);
      const uint4 sw = *reinterpret_cast<const uint4*>(pg + kPageCodeBytes + (wi * 8 + g) * 16);
      const uint32_t x0[4] = {w0.x, w0.y, w0.z, w0.w}, x1[4] = {w1.x, w1.y, w1.z, w1.w};
      const uint32_t sv[4] = {sw.x, sw.y, sw.z, sw.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t a = x0[i], c = x1[i];
        // (row g, row g+8) scales for k-steps 2i and 2i+1 (groups 2i, 2i+1)
        const uint32_t s0 = lptx::cvt_rn_f16x2_e4m3x2(sv[i]), s1 = lptx::cvt_rn_f16x2_e4m3x2(sv[i] >> 16);
        A[2 * i][0] = lptx::mul_rn_f16x2_lo(fA(a), s0);  // row g
        A[2 * i][1] = lptx::mul_rn_f16x2_hi(fA(c), s0);  // row g + 8
        A[2 * i][2] = lptx::mul_rn_f16x2_lo(fB(a), s0);
        A[2 * i][3] = lptx::mul_rn_f16x2_hi(fB(c), s0);
        A[2 * i + 1][0] = lptx::mul_rn_f16x2_lo(fC(a), s1);
        A[2 * i + 1][1] = lptx::mul_rn_f16x2_hi(fC(c), s1);
        A[2 * i + 1][2] = lptx::mul_rn_f16x2_lo(fD(a), s1);
        A[2 * i + 1][3] = lptx::mul_rn_f16x2_hi(fD(c), s1);
      }
      lptx::wgmma_fence();
#pragma unroll
      for (int j = 0; j < 8; ++j)
        lptx::wgmma_m64n8k16_f32_f16_rs(dq[sub], A[j], desc_q + 16 * j, j > 0);
      lptx::wgmma_commit_group();
      lptx::wgmma_wait_group<0>();
      qk_scores(sub);
    }

    // ---- per-warpgroup max per head
    float xa = fmaxf(sc[0][0][0], sc[1][0][0]), xb = fmaxf(sc[0][0][1], sc[1][0][1]);
    if constexpr (G == 8) {
      xa = fmaxf(xa, fmaxf(sc[0][1][0], sc[1][1][0]));
      xb = fmaxf(xb, fmaxf(sc[0][1][1], sc[1][1][1]));
    }
#pragma unroll
    for (int off = RED0; off < 32; off <<= 1) {
      xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, off));
      xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, off));
    }
    float* wm = s_wmax + ((s & 1) * 2 + wg) * (4 * G);
    if (g == 0 && (G == 8 || t < 2)) wm[wi * G + hb] = xa, wm[wi * G + hb + 1] = xb;
    ptx::bar_sync(2 + wg, 128);
    xa = fmaxf(fmaxf(wm[hb], wm[G + hb]), fmaxf(wm[2 * G + hb], wm[3 * G + hb]));
    xb = fmaxf(fmaxf(wm[hb + 1], wm[G + hb + 1]), fmaxf(wm[2 * G + hb + 1], wm[3 * G + hb + 1]));
    const float mna = fmaxf(ma, xa), mnb = fmaxf(mb, xb);
    float aa = exp2f(ma - mna), ab = exp2f(mb - mnb);
    if constexpr (tail) {  // a warpgroup whose tokens are all masked so far keeps m = -inf
      if (mna == -INFINITY) aa = 1.f;
      if (mnb == -INFINITY) ab = 1.f;
    }
    ma = mna, mb = mnb;

    // ---- P (fp16, scaled by 2^kPShift) into shared memory
    float pla = 0.f, plb = 0.f;
#pragma unroll
    for (int sub = 0; sub < 2; ++sub)
#pragma unroll
      for (int r = 0; r < NR; ++r) {
        const int tw = sub * 64 + wi * 16 + g + (G == 8 ? 8 * r : (hi ? 8 : 0));
        float pa = exp2f(sc[sub][r][0] - ma + kPShift), pb = exp2f(sc[sub][r][1] - mb + kPShift);
        if constexpr (tail) {
          if (sc[sub][r][0] == -INFINITY) pa = 0.f;
          if (sc[sub][r][1] == -INFINITY) pb = 0.f;
        }
        const int o = (tw >> 3) * 64 + (tw & 7);
        Pw[o + hb * 8] = __float2half_rn(pa);
        Pw[o + (hb + 1) * 8] = __float2half_rn(pb);
        pla += pa, plb += pb;
      }
    la = la * aa + pla, lb = lb * ab + plb;
    ptx::fence_proxy_async_shared();
    ptx::bar_sync(2 + wg, 128);

    // ---- O^T = V^T P^T
    float Os[2][4];
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      uint32_t A[4][2][4];
      // V block (wg, kh) is page 2 wg + kh of the slot
      const uint8_t* vpg = s_k + (s * 4 + wg * 2 + kh) * PAGE_BYTES;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const uint4 w =
            *reinterpret_cast<const uint4*>(vpg + kPageCodeBytes + SCQ + (((mt * 4 + wi) * 32 + lane) * 16));
        const uint4 vs =
            *reinterpret_cast<const uint4*>(vpg + 2 * kPageCodeBytes + SCQ + (((mt * 4 + wi) * 4 + t) * 16));
        const uint32_t x[4] = {w.x, w.y, w.z, w.w}, sv[4] = {vs.x, vs.y, vs.z, vs.w};
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          // tokens (2t, 2t+1) and (2t+8, 2t+9)
          const uint32_t sA = lptx::cvt_rn_f16x2_e4m3x2(sv[kk]), sB = lptx::cvt_rn_f16x2_e4m3x2(sv[kk] >> 16);
          A[kk][mt][0] = lptx::mul_rn_f16x2(fA(x[kk]), sA);
          A[kk][mt][1] = lptx::mul_rn_f16x2(fB(x[kk]), sA);
          A[kk][mt][2] = lptx::mul_rn_f16x2(fC(x[kk]), sB);
          A[kk][mt][3] = lptx::mul_rn_f16x2(fD(x[kk]), sB);
          // tail: zero the halves of tokens past the end (their page bytes may be stale or NaN)
          if constexpr (tail) {
            const int tb = tbase + wg * HALF + 16 * (4 * kh + kk) + 2 * t;
            const uint32_t m01 = (tb < len ? 0x0000FFFFu : 0u) | (tb + 1 < len ? 0xFFFF0000u : 0u);
            const uint32_t m23 = (tb + 8 < len ? 0x0000FFFFu : 0u) | (tb + 9 < len ? 0xFFFF0000u : 0u);
            A[kk][mt][0] &= m01, A[kk][mt][1] &= m01, A[kk][mt][2] &= m23, A[kk][mt][3] &= m23;
          }
        }
      }
      lptx::wgmma_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
          lptx::wgmma_m64n8k16_f32_f16_rs(Os[mt], A[kk][mt], desc_p + 16 * (4 * kh + kk), (kh | kk) != 0);
      lptx::wgmma_commit_group();
      lptx::wgmma_wait_group<0>();
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
        fence_operand(Os[mt][i]);
      O[mt][0] = O[mt][0] * aa + Os[mt][0], O[mt][1] = O[mt][1] * ab + Os[mt][1];
      O[mt][2] = O[mt][2] * aa + Os[mt][2], O[mt][3] = O[mt][3] * ab + Os[mt][3];
    }
    // Release slot s to the producer, whose next bulk copy (async proxy) overwrites the bytes this thread read with
    // generic ld.shared: every thread orders its reads with a proxy fence first (PTX ISA "Proxies"), then the warp's
    // lane 0 arrives.
    ptx::fence_proxy_async_shared();
    __syncwarp();
    if (lane == 0) ptx::mbar_arrive(&empty[s]);
  };

  // The stage loop is unrolled by NST so the stage index s is a compile-time constant (shared-memory addresses become
  // a per-thread base plus an immediate).
  for (int it0 = 0; !uni(it0 >= nfull); it0 += NST) {
    const uint32_t ph = (it0 / NST) & 1;
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      const int it = it0 + s;
      if (uni(it >= nfull)) break;
      ptx::mbar_wait_parity_suspend(&full[s], ph, kConsumerSuspendNs);
      stage_body(std::false_type{}, s, it);
    }
  }
  if (has_tail) {
    const int it = nfull, s = it % NST;
    ptx::mbar_wait_parity_suspend(&full[s], (it / NST) & 1, kConsumerSuspendNs);
    stage_body(std::true_type{}, s, it);
  }

  // ---- l per head over the warpgroup; merge the two warpgroups; write the split's partial
#pragma unroll
  for (int off = RED0; off < 32; off <<= 1) {
    la += __shfl_xor_sync(0xffffffffu, la, off), lb += __shfl_xor_sync(0xffffffffu, lb, off);
  }
  float* lc = s_lc + wg * (8 * G);
  if (g == 0 && (G == 8 || t < 2)) lc[(wi * G + hb) * 2] = la, lc[(wi * G + hb + 1) * 2] = lb;
  ptx::bar_sync(2 + wg, 128);
  float L[2] = {0.f, 0.f};
#pragma unroll
  for (int w = 0; w < 4; ++w)
#pragma unroll
    for (int j = 0; j < 2; ++j)
      L[j] += lc[(w * G + hb + j) * 2];
  float M[2] = {ma, mb};

  ptx::bar_sync(1, NCWARPS * 32);
  float* mrg = reinterpret_cast<float*>(s_k) + (wi * 32 + lane) * 12;
  if (wg == 1) {
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        mrg[mt * 4 + i] = O[mt][i];
    mrg[8] = M[0], mrg[9] = M[1], mrg[10] = L[0], mrg[11] = L[1];
  }
  ptx::bar_sync(1, NCWARPS * 32);
  if (wg == 0 && (G == 8 || t < 2)) {
    float w0[2], w1[2], Lt[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float m1 = mrg[8 + j], l1 = mrg[10 + j], mm = fmaxf(M[j], m1);
      w0[j] = exp2f(M[j] - mm), w1[j] = exp2f(m1 - mm);
      Lt[j] = w0[j] * L[j] + w1[j] * l1;
      M[j] = mm;
    }
    if (splits == 1) {  // no merge needed: final bf16 output and base-2 LSE straight from this CTA
      __nv_bfloat16* o = out + (bh * G) * D;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int dim = 64 * mt + 16 * wi + g;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          o[(2 * t + j) * D + dim] = __float2bfloat16((w0[j] * O[mt][j] + w1[j] * mrg[mt * 4 + j]) * out_mul / Lt[j]);
          o[(2 * t + j) * D + dim + 8] =
              __float2bfloat16((w0[j] * O[mt][2 + j] + w1[j] * mrg[mt * 4 + 2 + j]) * out_mul / Lt[j]);
        }
      }
      if (lse != nullptr && wi == 0 && g == 0) {
        lse[bh * G + 2 * t] = M[0] + log2f(Lt[0]) - kPShift;
        lse[bh * G + 2 * t + 1] = M[1] + log2f(Lt[1]) - kPShift;
      }
      return;
    }
    float* o = out_o + ((bh * splits + split) * G) * D;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int dim = 64 * mt + 16 * wi + g;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        o[(2 * t + j) * D + dim] = (w0[j] * O[mt][j] + w1[j] * mrg[mt * 4 + j]) * out_mul / Lt[j];
        o[(2 * t + j) * D + dim + 8] = (w0[j] * O[mt][2 + j] + w1[j] * mrg[mt * 4 + 2 + j]) * out_mul / Lt[j];
      }
    }
    if (wi == 0 && g == 0) {
      float* ml = out_ml + ((bh * splits + split) * G + 2 * t) * 2;
      ml[0] = M[0], ml[1] = Lt[0], ml[2] = M[1], ml[3] = Lt[1];
    }
  }
}

// Split-KV merge: out_o / out_ml of the decode kernel -> out (batch, num_kv_heads * G, 128) bf16 and, if lse is not
// null, lse (batch, num_kv_heads * G) fp32 in base 2. One 128-thread block per (request, kv head, query head); thread
// = dim.
template <int G>
__global__ void __launch_bounds__(kHeadDim) merge_kernel(
    const float* __restrict__ o,
    const float* __restrict__ ml,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse,
    int32_t splits) {
  const int head = blockIdx.x % G, bh = blockIdx.x / G, d = threadIdx.x;
  const float* m = ml + ((size_t)bh * splits * G + head) * 2;  // split i at m[i * G * 2]
  float mx = -INFINITY;
  for (int i = 0; i < splits; ++i)
    mx = fmaxf(mx, m[i * G * 2]);
  float num = 0.f, den = 0.f;
  for (int i = 0; i < splits; ++i) {
    const float l = m[i * G * 2 + 1];
    if (l == 0.f) continue;  // an empty split (m = -inf) adds nothing
    const float w = exp2f(m[i * G * 2] - mx) * l;
    num += w * o[(((size_t)bh * splits + i) * G + head) * kHeadDim + d];
    den += w;
  }
  // den == 0 only for seq_len 0 (every split empty): zero output, LSE -inf
  out[((size_t)bh * G + head) * kHeadDim + d] = __float2bfloat16(den > 0.f ? num / den : 0.f);
  if (lse != nullptr && d == 0) lse[(size_t)bh * G + head] = den > 0.f ? mx + log2f(den) - kPShift : -INFINITY;
}

}  // namespace device::sm90_nvfp4

/// \brief Paged decode over the SM90 NVFP4 page layout (one or two launches: decode, then the split merge).
///
/// Destination-passing: `out`, the split workspaces and `lse` are allocated by the Python wrapper
/// (sglang/kernels/ops/attention/sm90_nvfp4_decode.py).
/// \tparam G Query heads per KV head handled by the kernel, 4 or 8 (the wrapper zero-pads other group sizes).
/// \param q `[batch, num_kv_heads * G, 128]` BF16, contiguous.
/// \param kv_cache `[num_pages, num_kv_heads, 9216]` uint8 pages of one layer.
/// \param page_table `[batch, max_pages]` int32 page ids (64-token pages).
/// \param seq_lens `[batch]` int32 KV lengths, each in `[1, 64 * max_pages]` (not checked on the device).
/// \param o_partial fp32 workspace of `batch * num_kv_heads * num_splits * G * 128` elements (unused for one split).
/// \param ml_partial fp32 workspace of `batch * num_kv_heads * num_splits * G * 2` elements (unused for one split).
/// \param out `[batch, num_kv_heads * G, 128]` BF16.
/// \param lse `[batch, num_kv_heads * G]` fp32 base-2 log-sum-exp, or an empty tensor for none.
/// \param score_mul `sm_scale * log2(e) * k_global_scale * 2^14`.
/// \param out_mul `v_global_scale * 2^14`.
template <int G>
void sm90_nvfp4_paged_decode(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView kv_cache,
    tvm::ffi::TensorView page_table,
    tvm::ffi::TensorView seq_lens,
    tvm::ffi::TensorView o_partial,
    tvm::ffi::TensorView ml_partial,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView lse,
    double score_mul,
    double out_mul,
    int64_t num_splits) {
  using namespace host;
  using namespace ::sglang::sm90_nvfp4;
  static_assert(G == 4 || G == 8, "G must be 4 or 8");
  auto B = SymbolicSize{"batch"};
  auto HQ = SymbolicSize{"num_qo_heads"};
  auto HK = SymbolicSize{"num_kv_heads"};
  auto P = SymbolicSize{"num_pages"};
  auto MP = SymbolicSize{"max_pages"};
  auto dev_sym = SymbolicDevice{};
  dev_sym.set_options<kDLCUDA>();

  TensorMatcher({B, HQ, int64_t{kHeadDim}})  //
      .with_dtype<bf16_t>()
      .with_device(dev_sym)
      .verify(q)
      .verify(out);
  // TMA bulk copies need a 16-byte-aligned source; the page stride (9216) keeps every page aligned once the base is.
  TensorMatcher({P, HK, int64_t{kPageBytes}})  //
      .with_dtype<uint8_t>()
      .with_device(dev_sym)
      .ensure_alignment(16)
      .verify(kv_cache);
  TensorMatcher({B, MP})  //
      .with_dtype<int32_t>()
      .with_device(dev_sym)
      .verify(page_table);
  TensorMatcher({B})  //
      .with_dtype<int32_t>()
      .with_device(dev_sym)
      .verify(seq_lens);

  const int64_t batch = B.unwrap(), num_qo_heads = HQ.unwrap(), num_kv_heads = HK.unwrap();
  const int64_t max_pages = MP.unwrap();
  CHECK_HOST(num_qo_heads == num_kv_heads * G)
      << "q has " << num_qo_heads << " heads, expected num_kv_heads * " << G << " = " << num_kv_heads * G;
  // The launch puts the batch in grid.z (limit 65535); stage bounds are computed in int32.
  CHECK_HOST(batch <= 65535) << "batch must be at most 65535, got " << batch;
  CHECK_HOST(max_pages <= (int64_t{INT32_MAX} - 256) / kPageSize) << "max_pages too large: " << max_pages;
  CHECK_HOST(num_splits >= 1) << "num_splits must be >= 1, got " << num_splits;
  if (num_splits > 1) {
    TensorMatcher({batch * num_kv_heads * num_splits * G * kHeadDim})  //
        .with_dtype<float>()
        .with_device(dev_sym)
        .verify(o_partial);
    TensorMatcher({batch * num_kv_heads * num_splits * G * 2})  //
        .with_dtype<float>()
        .with_device(dev_sym)
        .verify(ml_partial);
  }
  float* lse_ptr = nullptr;
  if (lse.numel() > 0) {
    TensorMatcher({B, HQ})  //
        .with_dtype<float>()
        .with_device(dev_sym)
        .verify(lse);
    lse_ptr = static_cast<float*>(lse.data_ptr());
  }
  const float score_mul_f = static_cast<float>(score_mul), out_mul_f = static_cast<float>(out_mul);
  CHECK_HOST(std::isfinite(score_mul_f) && score_mul_f > 0.f && std::isfinite(out_mul_f) && out_mul_f > 0.f)
      << "score_mul and out_mul must be positive and finite in fp32";
  if (batch * num_kv_heads == 0) return;

  constexpr size_t kSmem = decode_smem_bytes<G>();
  const auto kernel = device::sm90_nvfp4::paged_decode_kernel<G>;
  const DLDevice dev = dev_sym.unwrap();
  // The opt-in is per device; one call per (instantiation, device).
  host::init_once(dev.device_id, [&] {
    CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem)));
    return 0;
  });
  float* o_ptr = static_cast<float*>(o_partial.data_ptr());
  float* ml_ptr = static_cast<float*>(ml_partial.data_ptr());
  auto* out_ptr = static_cast<__nv_bfloat16*>(out.data_ptr());
  LaunchKernel(
      dim3(static_cast<uint32_t>(num_splits), static_cast<uint32_t>(num_kv_heads), static_cast<uint32_t>(batch)),
      dim3(kThreads),
      dev,
      kSmem)(
      kernel,
      static_cast<const __nv_bfloat16*>(q.data_ptr()),
      o_ptr,
      ml_ptr,
      out_ptr,
      lse_ptr,
      static_cast<int32_t>(num_kv_heads),
      score_mul_f,
      out_mul_f,
      static_cast<const uint8_t*>(kv_cache.data_ptr()),
      static_cast<const int32_t*>(page_table.data_ptr()),
      static_cast<const int32_t*>(seq_lens.data_ptr()),
      static_cast<int32_t>(max_pages));
  if (num_splits == 1) return;
  LaunchKernel(dim3(static_cast<uint32_t>(batch * num_kv_heads * G)), dim3(kHeadDim), dev)(
      device::sm90_nvfp4::merge_kernel<G>, o_ptr, ml_ptr, out_ptr, lse_ptr, static_cast<int32_t>(num_splits));
}

}  // namespace sglang
