# SPDX-License-Identifier: Apache-2.0
"""``index_score.cuh`` of sgl-nvidia-mega 727fd0b (sgl_nvidia_mega/kimi_k31/sm103/dsa/index_score.cuh), verbatim, as a
Python string: SGLang's Python source overlay carries only .py files, so the JIT header ships as text and
``_cuh.materialize`` writes it, content-addressed, under SGLang's JIT cache before ``load_jit`` compiles it.
Vendored in ARIA R4-MV's layout (tasks 4dcca787, fc69eb7c); see ``sglang.srt._vendor.sgl_nvidia_mega``."""

NAME = "index_score.cuh"
SHA256 = "8fd5feb5582d5d43fb37cb393bb072916c351b6e057bed40d1c1fcce7b0b184f"

SOURCE = r'''// SPDX-License-Identifier: Apache-2.0
// K3.1 sparse verify DSA indexer score as one PDL kernel (replaces DeepGEMM fp8_paged_mqa_logits on <= 8 query rows per
// request), launched right behind the index front (FusedIndexFront / FusedIndexQuery / the stock index query) on the
// same stream. Same method as DeepGEMM's paged MQA logits over the FP8 index-K cache:
//   logits[r, t] = kscale[t] * sum_h w[r, h] * relu(sum_d q8[r, h, d] * k8[t, d])
// with q8 / k8 FP8 E4M3 products accumulated in FP32 (mma.sync m16n8k32), the head sum in FP32 (fixed order: the two
// 16-head halves, then a butterfly over the 8 head groups), one multiply by the key's FP32 scale. Only FP32 summation
// orders differ from DeepGEMM. Positions past a row's context are written with the same formula over the page's bytes
// (DeepGEMM clean_logits=False leaves them unspecified as well); consumers read only [0, contexts[r]).
//
// Overlap: the kernel is a PDL secondary. Before griddepcontrol.wait it only reads step metadata (contexts, block table:
// written before the verify graph's first kernel) and index-K pages that hold no token of this step (local positions
// < max context of the request - Q - 1: written by earlier steps), staging them into shared memory with cp.async and
// prefetching later pages of its range into L2. After the wait it loads this step's q8 / w (the front's outputs) and
// the pages that may hold this step's keys (the front stores them), then scores.
//
// Work: the (request, page) units of the step, Sum_b ceil(maxctx_b / 64), split evenly over the grid (one contiguous
// range per CTA, chunks of <= kBuf pages of one request). Warp 2 r + h scores verify row r of the chunk's request over
// the n-tiles h, h + 2, ... (8 keys each) with the row's 32 x 128 q8 in registers.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace k31_index_score {

constexpr int kHeads = 32, kDim = 128, kPage = 64, kMaxQ = 8, kMaxReq = 64;
constexpr int kEarly = 24;  // CTAs that prefetch the step's settled pages into L2 before the wait
constexpr int kRowStride = kDim + 16;                        // padded SMEM row (bytes): conflict-free ldmatrix
constexpr int kScaleOffset = kPage * kDim;                   // planar page: 64 x 128 FP8 bytes, then 64 FP32 scales
constexpr int kPageBytes = kPage * (kDim + 4);               // 8448
constexpr int kSmemQ = kMaxQ * kHeads * kRowStride;          // 36864
constexpr int kSmemW = kMaxQ * kHeads * 4;                   // 1024
constexpr int kSmemPage = kPage * kRowStride + kPage * 4;    // 9472

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void prefetch_l2_bulk(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(p), "r"(bytes) : "memory");
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_addr(p)));
}
__device__ __forceinline__ void mma_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_f16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// Two E4M3 bytes (low 16 bits of x >> shift) -> f16x2 (exact: every E4M3 value is an f16).
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t x, int shift) {
  uint32_t d;
  const uint16_t pair = static_cast<uint16_t>(x >> shift);
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(d) : "h"(pair));
  return d;
}
// One FP8 m16n8k32 product as two exact f16 m16n8k16 products. The thread's FP8 fragments hold dims 4 qd .. 4 qd + 3
// (a0 / a1 / b0) and 16 + 4 qd .. (a2 / a3 / b1); as f16 pairs they feed the k16 slots 2 qd (dims 4 qd, + 1) and
// 8 + 2 qd (dims 4 qd + 2, + 3): the same dims-to-slot map for A and B, so each k16 product sums 16 distinct dims.
__device__ __forceinline__ void mma_e4m3_as_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  mma_f16(d, e4m3x2_to_f16x2(a[0], 0), e4m3x2_to_f16x2(a[1], 0), e4m3x2_to_f16x2(a[0], 16),
          e4m3x2_to_f16x2(a[1], 16), e4m3x2_to_f16x2(b0, 0), e4m3x2_to_f16x2(b0, 16));
  mma_f16(d, e4m3x2_to_f16x2(a[2], 0), e4m3x2_to_f16x2(a[3], 0), e4m3x2_to_f16x2(a[2], 16),
          e4m3x2_to_f16x2(a[3], 16), e4m3x2_to_f16x2(b1, 0), e4m3x2_to_f16x2(b1, 16));
}

struct Params {
  const uint8_t* q8;        // [rows, 32, 128] FP8 E4M3 (rows = requests x q, request-major)
  const float* w;           // [rows, 32] head weights (gate x q scale x 128^-0.5, as DeepGEMM's weights)
  const uint8_t* cache;     // index-K pages [pages, page_stride]: 64 x 128 FP8 bytes, then 64 FP32 scales
  const int32_t* table;     // [requests, table_stride] page ids (this rank's under DCP)
  const int32_t* contexts;  // [requests, q] keys each row reads (this rank's under DCP)
  float* logits;            // [rows, logits_stride]
  int64_t page_stride, table_stride, logits_stride, w_stride, ctx_stride;
  int requests, q, max_pages;
};

struct Plan {
  int prefix[kMaxReq + 1];        // first unit of each request
  int fresh[kMaxReq];             // first page of each request that may hold a key of this step
  int ctx[kMaxReq * kMaxQ];       // the rows' contexts
};

template <int kBuf>
struct Window {
  const uint8_t* src[kBuf];  // the slot's index-K page
  int req[kBuf];             // its request
  int page[kBuf];            // its page within the request
  int fresh[kBuf];           // 1: may hold a key of this step (staged after the wait)
};

template <int kBuf, int kMma>
__global__ void __launch_bounds__(kMaxQ * 64, 1) index_score_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* const sq = smem;                                     // [2 request slots][q][32][kRowStride]
  float* const sw = reinterpret_cast<float*>(smem + 2 * kSmemQ);  // [2][q][32]
  uint8_t* const sk = smem + 2 * (kSmemQ + kSmemW);              // [kBuf][kSmemPage]
  __shared__ Plan plan;
  __shared__ Window<kBuf> win;
  const int tid = threadIdx.x, nthreads = blockDim.x, lane = tid & 31, warp = tid >> 5;
  const int Q = p.q, R = p.requests;

  // Step metadata (written before the graph's first kernel): contexts in parallel, then warp 0 scans the pages.
  for (int i = tid; i < R * Q; i += nthreads) plan.ctx[i] = p.contexts[(i / Q) * p.ctx_stride + i % Q];
  __syncthreads();
  if (warp == 0) {
    int carry = 0;
#pragma unroll
    for (int h = 0; h < kMaxReq / 32; ++h) {
      const int b = lane + 32 * h;
      int maxctx = 0;
      if (b < R)
        for (int j = 0; j < Q; ++j) maxctx = max(maxctx, plan.ctx[b * Q + j]);
      const int n = b < R ? min((maxctx + kPage - 1) / kPage, p.max_pages) : 0;
      // this step's (<= Q) keys sit at local positions >= maxctx - Q (one more for safety)
      if (b < R) plan.fresh[b] = max(0, (maxctx - Q - 1) / kPage);
      int x = n;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, d);
        if (lane >= d) x += y;
      }
      if (b < R) plan.prefix[b] = carry + x - n;
      carry += __shfl_sync(0xffffffffu, x, 31);
    }
    if (lane == 0) plan.prefix[R] = carry;
  }
  __syncthreads();
  const int total = plan.prefix[R];
  const int u_begin = static_cast<int>(static_cast<int64_t>(blockIdx.x) * total / gridDim.x);
  const int u_end = static_cast<int>(static_cast<int64_t>(blockIdx.x + 1) * total / gridDim.x);
  auto request_of = [&](int u) {  // binary search: prefix[b] <= u < prefix[b + 1]
    int lo = 0, hi = R - 1;
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      if (plan.prefix[mid] <= u) lo = mid; else hi = mid - 1;
    }
    return lo;
  };
  auto page_src = [&](int b, int page) {
    const int32_t id = p.table[static_cast<int64_t>(b) * p.table_stride + page];
    return p.cache + static_cast<int64_t>(id) * p.page_stride;
  };

  // Before the wait, the first CTAs (resident while the index query still holds most SMs) prefetch the step's settled
  // pages into L2, an even share each; CTAs that start later then stage from L2.
  {
    const int early = min(static_cast<int>(gridDim.x), kEarly);
    if (static_cast<int>(blockIdx.x) < early) {
      const int v0 = static_cast<int>(static_cast<int64_t>(blockIdx.x) * total / early);
      const int v1 = static_cast<int>(static_cast<int64_t>(blockIdx.x + 1) * total / early);
      for (int v = v0 + tid; v < v1; v += nthreads) {
        const int b = request_of(v), page = v - plan.prefix[b];
        if (page < plan.fresh[b]) prefetch_l2_bulk(page_src(b, page), kPageBytes);
      }
    }
  }

  // Windows of <= kBuf units of at most two requests (q slots b & 1).
  auto open_window = [&](int u) {
    const int b_lo = request_of(u);
    int w_end = min(u_end, u + kBuf);
    if (b_lo + 2 <= R) w_end = min(w_end, plan.prefix[min(b_lo + 2, R)]);
    for (int s = tid; s < w_end - u; s += nthreads) {
      const int b = request_of(u + s), page = u + s - plan.prefix[b];
      win.src[s] = page_src(b, page);
      win.req[s] = b;
      win.page[s] = page;
      win.fresh[s] = page >= plan.fresh[b];
    }
    __syncthreads();
    return w_end;
  };
  // Stage window slots (keys at the padded row stride, then the 64 scales); ``which``: 0 settled, 1 fresh, 2 all.
  auto stage = [&](int slots, int which) {
    constexpr int kChunks = kPage * (kDim / 16) + 16;
    for (int i = tid; i < slots * kChunks; i += nthreads) {
      const int s = i / kChunks, c = i % kChunks;
      if (which != 2 && win.fresh[s] != which) continue;
      const uint8_t* src = win.src[s];
      uint8_t* dst = sk + s * kSmemPage;
      if (c < kPage * (kDim / 16)) {
        const int key = c >> 3, k16 = c & 7;
        cp_async16(dst + key * kRowStride + k16 * 16, src + key * kDim + k16 * 16);
      } else {
        const int k16 = c - kPage * (kDim / 16);
        cp_async16(dst + kPage * kRowStride + k16 * 16, src + kScaleOffset + k16 * 16);
      }
    }
  };
  auto load_q = [&](int b) {  // request b's q8 rows and head weights into q slot b & 1
    uint8_t* dq = sq + (b & 1) * kSmemQ;
    float* dw = sw + (b & 1) * (kMaxQ * kHeads);
    const uint8_t* qsrc = p.q8 + static_cast<int64_t>(b) * Q * kHeads * kDim;
    for (int i = tid; i < Q * kHeads * (kDim / 16); i += nthreads) {
      const int rh = i >> 3, c = i & 7;
      cp_async16(dq + rh * kRowStride + c * 16, qsrc + rh * kDim + c * 16);
    }
    for (int i = tid; i < Q * kHeads; i += nthreads)
      dw[i] = p.w[static_cast<int64_t>(b * Q + i / kHeads) * p.w_stride + i % kHeads];
  };

  int u = u_begin, w_end = u;
  if (u < u_end) {
    w_end = open_window(u);
    stage(w_end - u, 0);
  }
  cp_async_commit();

  pdl_wait();
  pdl_trigger();

  const int row = warp >> 1, half = warp & 1, g = lane >> 2, qd = lane & 3;
  int qb[2] = {-1, -1};  // requests in the q slots
  bool first = true;
  while (u < u_end) {
    if (!first) {
      __syncthreads();  // every warp is done with the previous window
      w_end = open_window(u);
      stage(w_end - u, 2);
    } else {
      stage(w_end - u, 1);
    }
    for (int b = win.req[0]; b <= win.req[w_end - u - 1]; ++b)
      if (qb[b & 1] != b) {
        load_q(b);
        qb[b & 1] = b;
      }
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();
    first = false;

    if (row < Q) {
      uint32_t a[2][4][4];       // FP8 fragments (kMma == 0)
      uint32_t af[2][4][2][4];   // the same as f16 k16 fragments (kMma == 1): converted once per row
      float wt[4];
      int cur = -1;
      int64_t out_row = 0;
      const int ntiles = (w_end - u) * (kPage / 8);
      for (int t = half; t < ntiles; t += 2) {
        const int slot = t >> 3, key0 = (t & 7) * 8;
        const int b = win.req[slot];
        if (b != cur) {
          // A fragments of row (b, row): m-tile mt (heads 16 mt..), k-step ks (dims 32 ks..), (a0, a1, a2, a3) =
          // (heads g / g + 8) x (bytes 4 qd / 16 + 4 qd) via ldmatrix: lane l addresses head (l & 7) + 8 ((l >> 3) & 1),
          // byte 16 (l >> 4) of the k-step.
          const uint8_t* qrow = sq + (b & 1) * kSmemQ + row * kHeads * kRowStride;
#pragma unroll
          for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
              const int head = mt * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
              ldmatrix_x4(a[mt][ks], qrow + head * kRowStride + ks * 32 + 16 * (lane >> 4));
              if constexpr (kMma == 1) {
                // k16 slot 2 qd <- dims 4 qd, + 1 (low pair); slot 8 + 2 qd <- dims 4 qd + 2, + 3 (high pair)
#pragma unroll
                for (int h2 = 0; h2 < 2; ++h2) {
                  af[mt][ks][h2][0] = e4m3x2_to_f16x2(a[mt][ks][2 * h2], 0);
                  af[mt][ks][h2][1] = e4m3x2_to_f16x2(a[mt][ks][2 * h2 + 1], 0);
                  af[mt][ks][h2][2] = e4m3x2_to_f16x2(a[mt][ks][2 * h2], 16);
                  af[mt][ks][h2][3] = e4m3x2_to_f16x2(a[mt][ks][2 * h2 + 1], 16);
                }
              }
            }
          const float* wrow = sw + (b & 1) * (kMaxQ * kHeads) + row * kHeads;
#pragma unroll
          for (int i = 0; i < 4; ++i) wt[i] = wrow[g + 8 * i];
          out_row = static_cast<int64_t>(b * Q + row) * p.logits_stride;
          cur = b;
        }
        const uint8_t* kbase = sk + slot * kSmemPage;
        // B fragments: lane l addresses key key0 + (l & 7), byte 16 (l >> 3) of a 64-byte half
        uint32_t bf[2][4];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh)
          ldmatrix_x4(bf[hh], kbase + (key0 + (lane & 7)) * kRowStride + hh * 64 + 16 * (lane >> 3));
        float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const uint32_t b0 = bf[ks >> 1][2 * (ks & 1)], b1 = bf[ks >> 1][2 * (ks & 1) + 1];
          if constexpr (kMma == 0) {
            mma_e4m3(d0, a[0][ks], b0, b1);
            mma_e4m3(d1, a[1][ks], b0, b1);
          } else {
            const uint32_t c00 = e4m3x2_to_f16x2(b0, 0), c01 = e4m3x2_to_f16x2(b0, 16);
            const uint32_t c10 = e4m3x2_to_f16x2(b1, 0), c11 = e4m3x2_to_f16x2(b1, 16);
            mma_f16(d0, af[0][ks][0][0], af[0][ks][0][1], af[0][ks][0][2], af[0][ks][0][3], c00, c01);
            mma_f16(d1, af[1][ks][0][0], af[1][ks][0][1], af[1][ks][0][2], af[1][ks][0][3], c00, c01);
            mma_f16(d0, af[0][ks][1][0], af[0][ks][1][1], af[0][ks][1][2], af[0][ks][1][3], c10, c11);
            mma_f16(d1, af[1][ks][1][0], af[1][ks][1][1], af[1][ks][1][2], af[1][ks][1][3], c10, c11);
          }
        }
        // d0: heads g (0, 1) / g + 8 (2, 3), keys 2 qd, 2 qd + 1; d1: heads + 16
        float s0 = fmaxf(d0[0], 0.f) * wt[0] + fmaxf(d0[2], 0.f) * wt[1];
        float s1 = fmaxf(d0[1], 0.f) * wt[0] + fmaxf(d0[3], 0.f) * wt[1];
        s0 += fmaxf(d1[0], 0.f) * wt[2] + fmaxf(d1[2], 0.f) * wt[3];
        s1 += fmaxf(d1[1], 0.f) * wt[2] + fmaxf(d1[3], 0.f) * wt[3];
#pragma unroll
        for (int m = 4; m < 32; m <<= 1) {
          s0 += __shfl_xor_sync(0xffffffffu, s0, m);
          s1 += __shfl_xor_sync(0xffffffffu, s1, m);
        }
        if (g == 0) {
          const float* scales = reinterpret_cast<const float*>(kbase + kPage * kRowStride);
          const int key = key0 + 2 * qd;
          const int pos = win.page[slot] * kPage + key;
          *reinterpret_cast<float2*>(p.logits + out_row + pos) =
              make_float2(s0 * scales[key], s1 * scales[key + 1]);
        }
      }
    }
    u = w_end;
  }
}

template <int kBuf, int kMma>
struct Binding {
  static void run(const tvm::ffi::TensorView q8, const tvm::ffi::TensorView w, const tvm::ffi::TensorView cache,
                  const tvm::ffi::TensorView table, const tvm::ffi::TensorView contexts,
                  const tvm::ffi::TensorView logits, const int64_t ctas) {
    using namespace sglang::host;
    RuntimeCheck(contexts.dim() == 2 && contexts.stride(1) == 1, "int32 contexts [requests, q]");
    const int64_t requests = contexts.size(0), q = contexts.size(1);
    RuntimeCheck(q >= 1 && q <= kMaxQ && requests >= 1 && requests <= kMaxReq, "1-8 rows per request, <= 64 requests");
    RuntimeCheck(q8.size(0) >= requests * q && q8.stride(0) == kHeads * kDim, "q8 [rows, 32, 128]");
    RuntimeCheck(w.size(0) >= requests * q && w.size(1) == kHeads && w.stride(1) == 1, "w [rows, 32]");
    RuntimeCheck(table.dim() == 2 && table.size(0) >= requests && table.stride(1) == 1, "int32 table [requests, pages]");
    RuntimeCheck(cache.size(1) == kPageBytes || (cache.dim() == 2 && cache.stride(1) == 1),
                 "uint8 index-K pages [pages, 64 * 132]");
    RuntimeCheck(logits.size(0) >= requests * q && logits.stride(1) == 1 && logits.stride(0) % 2 == 0 &&
                     logits.size(1) >= table.size(1) * kPage,
                 "fp32 logits [rows, >= pages * 64]");
    const int64_t page_stride = cache.size(0) > 1 ? cache.stride(0) : cache.size(1);
    RuntimeCheck(page_stride % 16 == 0, "index-K page stride");
    Params p{static_cast<const uint8_t*>(q8.data_ptr()),
             static_cast<const float*>(w.data_ptr()),
             static_cast<const uint8_t*>(cache.data_ptr()),
             static_cast<const int32_t*>(table.data_ptr()),
             static_cast<const int32_t*>(contexts.data_ptr()),
             static_cast<float*>(logits.data_ptr()),
             page_stride,
             table.stride(0),
             logits.stride(0),
             w.stride(0),
             contexts.stride(0),
             static_cast<int>(requests),
             static_cast<int>(q),
             static_cast<int>(table.size(1))};
    const int bytes = 2 * (kSmemQ + kSmemW) + kBuf * kSmemPage;
    CHECK_CUDA(cudaFuncSetAttribute(index_score_kernel<kBuf, kMma>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    LaunchKernel(static_cast<unsigned>(ctas), static_cast<unsigned>(q * 64), q8.device(), bytes)
        .config({.use_pdl = true})(index_score_kernel<kBuf, kMma>, p);
  }
};

}  // namespace k31_index_score
'''
