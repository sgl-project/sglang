# SPDX-License-Identifier: Apache-2.0
"""``index_front_s.cuh`` of sgl-nvidia-mega 10a574c (sgl_nvidia_mega/kimi_k31/sm103/dsa/index_front_s.cuh), verbatim, as a
Python string: SGLang's Python source overlay carries only .py files, so the JIT header ships as text and
``_cuh.materialize`` writes it, content-addressed, under SGLang's JIT cache before ``load_jit`` compiles it.
Vendored in ARIA R4-MV's layout (tasks 4dcca787, fc69eb7c); see ``sglang.srt._vendor.sgl_nvidia_mega``."""

NAME = "index_front_s.cuh"
SHA256 = "48a0a1bd9081af9e4661529e20020b8825f9aca2e6f2db6bb9256094861e1633"

SOURCE = r'''// SPDX-License-Identifier: Apache-2.0
// K3.1 sparse verify index front for 1-32 rows on 64 CTAs (FusedIndexFront's method with a small footprint), as one PDL
// kernel over the folded MLA projection: the index key's LayerNorm + FP8 store into the index-K cache and the index query
// (rmsnorm, wq_b, act_quant, head gate) with stock's rounding points (see index_front.cuh for the formulas). Only FP32
// summation orders differ from FusedIndexFront (and from stock).
//
// Grid: 32 index heads x 2 CTAs (a cluster of 2 per head); CTA r owns wq_b rows [64 r, 64 r + 64) of its head and
// streams them in 12 K chunks of 128 through a 6-stage cp.async ring, the first 6 chunks before griddepcontrol.wait
// (weights only). After the wait it normalizes the <= 32 verify rows into SMEM once; warp w multiplies wq_b rows
// 16 (w % 4) .. + 15 by every row over its K half of each chunk (mma.sync BF16, FP32 accumulation), the two K halves
// add in fixed order with one BF16 rounding. The head's amax meets through DSMEM. CTA c (< rows) also stores row c's
// index key. 64 CTAs leave the other SMs to the MLA query and the score kernel behind it.
// Layout 1 (default, ``index_front.SMALL_LAYOUT``): the same CTAs and MMA sequence, with each wq_b chunk landing as two
// 64 x 64 TMA tiles (128-B swizzle) on a per-stage mbarrier instead of 1024 16-B cp.async; bit-identical outputs.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace k31_index_front_s {

constexpr int kHeads = 32, kDim = 128, kLora = 1536, kMaxRows = 32;
constexpr int kThreads = 256, kWarps = kThreads / 32, kSplit = 2, kOwn = kDim / kSplit;  // 64 CTAs
constexpr int kChunk = 128, kChunks = kLora / kChunk, kRing = 6;  // wq_b K chunks streamed through a ring
constexpr int kWStride = kChunk * 2 + 16;  // padded SMEM row of a chunk (bytes): conflict-free ldmatrix
constexpr int kStride = kLora * 2 + 16;  // padded SMEM row (bytes): conflict-free fragment loads
constexpr int kKeyDim = 128, kPageBits = 6, kPageTokens = 1 << kPageBits;
constexpr int kScaleOffset = kKeyDim << kPageBits;  // planar page: 64 x 128 FP8 bytes, then 64 FP32 scales

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
  return r;
}
__device__ __forceinline__ void cluster_arrive_release() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cluster_wait_acquire() {
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void st_peer_f32(const void* p, uint32_t rank, float v) {
  uint32_t a;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(a) : "r"(smem_addr(p)), "r"(rank));
  asm volatile("st.relaxed.cluster.shared::cluster.f32 [%0], %1;\n" ::"r"(a), "f"(v) : "memory");
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_addr(p)));
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
  uint16_t pair;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(pair) : "f"(0.f), "f"(x));
  return static_cast<uint8_t>(pair & 0xff);
}
__device__ __forceinline__ float bf16_round(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int d = 16; d; d >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
  return v;
}

// TP-sharded MLA latent (sm103/k3/gemm/latent_push.py): the q_a columns of the projected row arrive from every TP
// rank's projection epilogue as multicast 16 B chunks into a sentinel-armed box (a 32-bit word 0x80000000 is
// unpublished: a pushed BF16 pair never carries -0). kPoll reads them volatile and re-polls a pending chunk; a peer
// that never publishes faults (trap) after deadline_ns (> 0). Without kPoll the loads are the plain ones.
__device__ __forceinline__ uint4 ld_volatile_v4(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}
__device__ __forceinline__ bool latent_pending(const uint4& v) {
  constexpr uint32_t kSentinel = 0x80000000u;
  return v.x == kSentinel || v.y == kSentinel || v.z == kSentinel || v.w == kSentinel;
}
__device__ __forceinline__ int64_t global_timer_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;\n" : "=l"(t));
  return static_cast<int64_t>(t);
}
// Rows base + warp + 8 h (h < kRows) of the projected q_a, kChunks 16 B chunks per lane (rows past ``rows``: zero).
template <bool kPoll, int kRows, int kChunks>
__device__ __forceinline__ void load_qa_rows(uint4 (&xa)[kRows][kChunks], const __nv_bfloat16* projected,
                                             int64_t pitch, int rows, int base, int warp, int lane,
                                             int64_t deadline_ns) {
#pragma unroll
  for (int h = 0; h < kRows; ++h) {
    const int r = base + warp + h * 8;
    const uint4* src = reinterpret_cast<const uint4*>(projected + static_cast<int64_t>(r) * pitch);
#pragma unroll
    for (int i = 0; i < kChunks; ++i) {
      if constexpr (kPoll)
        xa[h][i] = r < rows ? ld_volatile_v4(src + i * 32 + lane) : make_uint4(0, 0, 0, 0);
      else
        xa[h][i] = r < rows ? src[i * 32 + lane] : make_uint4(0, 0, 0, 0);
    }
  }
  if constexpr (kPoll) {
    static_assert(kRows * kChunks <= 32, "pending mask");
    int64_t start = 0;
    while (true) {
      uint32_t pending = 0;
#pragma unroll
      for (int h = 0; h < kRows; ++h)
#pragma unroll
        for (int i = 0; i < kChunks; ++i)
          pending |= static_cast<uint32_t>(latent_pending(xa[h][i])) << (h * kChunks + i);
      if (!pending) break;
      if (start == 0) {
        start = global_timer_ns();
      } else if (deadline_ns > 0 && global_timer_ns() - start > deadline_ns) {
        printf("k31 index front: TP latent chunks never arrived (block %d thread %d)\n", blockIdx.x, threadIdx.x);
        __trap();
      }
#pragma unroll
      for (int h = 0; h < kRows; ++h) {
        const uint4* src =
            reinterpret_cast<const uint4*>(projected + static_cast<int64_t>(base + warp + h * 8) * pitch);
#pragma unroll
        for (int i = 0; i < kChunks; ++i)
          if (pending >> (h * kChunks + i) & 1) xa[h][i] = ld_volatile_v4(src + i * 32 + lane);
      }
    }
  }
}

struct Params {
  const __nv_bfloat16* projected;  // [rows, pitch]: q_a [0, 1536), key [key_col, +128), gate [gate_col, +32)
  const __nv_bfloat16* w_qa;       // [1536] q_a RMSNorm weight
  const __nv_bfloat16* wq_b;       // [4096, 1536]
  uint8_t* q8;                     // [rows, 32, 128] FP8 E4M3
  float* w;                        // [rows, 32]
  const float* key_w;              // [128] index-K LayerNorm weight (FP32)
  const float* key_b;              // [128] index-K LayerNorm bias (FP32)
  uint8_t* cache;                  // index-K pages [pages, page_stride] (64 x 128 FP8, then 64 FP32 scales)
  const int64_t* slots;            // [rows] this rank's cache slot per row, -1: not stored here
  int64_t pitch, key_col, gate_col, page_stride;
  int rows;
  float eps, key_eps;
  int64_t deadline_ns;  // kPoll: a latent wait longer than this faults
};

// One warp: LayerNorm + FP8 quantization of row ``row``'s index key and its store at ``slot`` (stock
// fused_store_index_k_cache's layout and scale rule). Lane l owns columns [4 l, 4 l + 4).
__device__ __forceinline__ void store_index_key(const Params& p, int row, int lane, const float (&kw)[4],
                                                const float (&kb)[4]) {
  const int64_t slot = p.slots[row];
  if (slot < 0) return;  // another DCP rank owns this token (or a padding row)
  const uint2 raw =
      *reinterpret_cast<const uint2*>(p.projected + static_cast<int64_t>(row) * p.pitch + p.key_col + lane * 4);
  const __nv_bfloat16* e = reinterpret_cast<const __nv_bfloat16*>(&raw);
  float v[4];
  float total = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = __bfloat162float(e[i]);
    total += v[i];
  }
  const float mean = warp_sum(total) * (1.0f / kKeyDim);
  float variance = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] -= mean;
    variance += v[i] * v[i];
  }
  variance = warp_sum(variance) * (1.0f / kKeyDim);
  const float inv_std = rsqrtf(variance + p.key_eps);
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = bf16_round(v[i] * inv_std * kw[i] + kb[i]);  // stock LayerNorm returns BF16
    amax = fmaxf(amax, fabsf(v[i]));
  }
  amax = warp_max(amax);
  const float scale = fmaxf(1e-4f, amax) / 448.f;
  const float inv_scale = 1.0f / scale;
  uint32_t packed = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    packed |= static_cast<uint32_t>(to_e4m3(fmaxf(fminf(v[i] * inv_scale, 448.f), -448.f))) << (8 * i);
  uint8_t* page = p.cache + (slot >> kPageBits) * p.page_stride;
  const int offset = static_cast<int>(slot & (kPageTokens - 1));
  *reinterpret_cast<uint32_t*>(page + offset * kKeyDim + lane * 4) = packed;
  if (lane == 0) *reinterpret_cast<float*>(page + kScaleOffset + offset * 4) = scale;
}


struct Smem {
  alignas(16) uint8_t ring[kRing][kOwn][kWStride];  // wq_b chunks; after the MMA: the K-half partials
  alignas(16) uint8_t x[kMaxRows][kLora * 2 + 16];   // the normalized q_a rows (rows past p.rows are zero)
  alignas(16) __nv_bfloat16 wqa[kLora];
  float val[kOwn][kMaxRows];
  float ex_amax[kSplit][kMaxRows];
  float scale[kMaxRows];
};
static_assert(sizeof(float) * 2 * kOwn * kMaxRows <= sizeof(uint8_t) * kRing * kOwn * kWStride, "partials fit");

__device__ __forceinline__ void cp_async_wait_ring() { asm volatile("cp.async.wait_group %0;\n" ::"n"(kRing - 1) : "memory"); }

// Chunk c of this CTA's 64 wq_b rows -> ring stage c % kRing (one commit group per call).
__device__ __forceinline__ void issue_chunk(Smem& s, const Params& p, int row0, int c, int tid) {
  constexpr int kPerRow = kChunk * 2 / 16;  // 16 B pieces per row
  for (int i = tid; i < kOwn * kPerRow; i += kThreads) {
    const int r = i / kPerRow, j = i % kPerRow;
    cp_async16(&s.ring[c % kRing][r][j * 16], p.wq_b + static_cast<int64_t>(row0 + r) * kLora + c * kChunk + j * 8);
  }
}

template <int kN, bool kPoll>  // 8-row blocks of verify rows (1-4); kPoll: load_qa_rows
__global__ void __launch_bounds__(kThreads, 1) index_front_s_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  Smem& s = *reinterpret_cast<Smem*>(smem_raw);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, qd = lane & 3;
  const int head = blockIdx.x / kSplit;
  const uint32_t rank = cluster_rank();
  const int row0 = head * kDim + static_cast<int>(rank) * kOwn;  // first wq_b row of this CTA
  const bool keys = static_cast<int>(blockIdx.x) < p.rows && warp == kWarps - 1;

  cluster_arrive_relaxed();
  // Weights only before the wait: w_qa and the first kRing chunks (group 0 also holds w_qa).
  for (int i = tid; i < kLora / 8; i += kThreads) cp_async16(&s.wqa[i * 8], p.w_qa + i * 8);
#pragma unroll 1
  for (int c = 0; c < kRing; ++c) {
    issue_chunk(s, p, row0, c, tid);
    cp_async_commit();
  }
  float kw[4] = {0.f, 0.f, 0.f, 0.f}, kb[4] = {0.f, 0.f, 0.f, 0.f};
  if (keys) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      kw[i] = p.key_w[lane * 4 + i];
      kb[i] = p.key_b[lane * 4 + i];
    }
  }
  pdl_wait();
  pdl_trigger();

  if (keys) store_index_key(p, blockIdx.x, lane, kw, kb);

  // Normalize the verify rows into SMEM: warp w owns rows w, w + 8, w + 16, w + 24.
  constexpr int kQaChunks = kLora / 8 / 32;  // 16-B pieces per lane and row
  uint4 xa[kN][kQaChunks];
  load_qa_rows<kPoll>(xa, p.projected, p.pitch, p.rows, 0, warp, lane, p.deadline_ns);
  cp_async_wait_ring();  // group 0: w_qa (and chunk 0)
  __syncthreads();
#pragma unroll
  for (int h = 0; h < kN; ++h) {
    const int r = warp + h * 8;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < kQaChunks; ++i) {
      const __nv_bfloat16* e = reinterpret_cast<const __nv_bfloat16*>(&xa[h][i]);
#pragma unroll
      for (int j = 0; j < 8; ++j) ss = fmaf(__bfloat162float(e[j]), __bfloat162float(e[j]), ss);
    }
    ss = warp_sum(ss);
    const float rr = rsqrtf(ss / static_cast<float>(kLora) + p.eps);
#pragma unroll
    for (int i = 0; i < kQaChunks; ++i) {
      const int k0 = (i * 32 + lane) * 8;
      const __nv_bfloat16* e = reinterpret_cast<const __nv_bfloat16*>(&xa[h][i]);
      const uint4 wv = *reinterpret_cast<const uint4*>(&s.wqa[k0]);
      const __nv_bfloat16* wqa = reinterpret_cast<const __nv_bfloat16*>(&wv);
      __align__(16) __nv_bfloat16 o[8];
#pragma unroll
      for (int j = 0; j < 8; ++j)
        o[j] = r < p.rows ? __float2bfloat16_rn(__bfloat162float(e[j]) * rr * __bfloat162float(wqa[j]))
                          : __float2bfloat16_rn(0.f);
      *reinterpret_cast<uint4*>(&s.x[r][k0 * 2]) = *reinterpret_cast<const uint4*>(o);
    }
  }
  // Rows of the last 8-row block's ldmatrix pair that no warp wrote (kN odd): zero.
  if constexpr (kN % 2 == 1) {
    for (int i = tid; i < 8 * (kLora * 2 / 16); i += kThreads) {
      const int r = kN * 8 + i / (kLora * 2 / 16), j = i % (kLora * 2 / 16);
      *reinterpret_cast<uint4*>(&s.x[r][j * 16]) = make_uint4(0, 0, 0, 0);
    }
  }
  __syncthreads();

  // wq_b rows 16 mb .. + 15 x verify rows, K half kh of every chunk.
  const int mb = warp % 4, kh = warp / 4;
  const int lm = lane >> 3, li = lane & 7;
  float acc[kN][4];
#pragma unroll
  for (int n = 0; n < kN; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll 1
  for (int c = 0; c < kChunks; ++c) {
    if (c > 0) {
      cp_async_wait_ring();  // chunk c landed (one group committed per iteration)
      __syncthreads();
    }
    const int st = c % kRing;
#pragma unroll
    for (int ks = 0; ks < kChunk / 16 / 2; ++ks) {
      const int kl = (kh * (kChunk / 2)) + ks * 16;  // K within the chunk
      const int kg = c * kChunk + kl;               // K within q_a
      uint32_t a[4];
      ldmatrix_x4(a, &s.ring[st][16 * mb + li + 8 * (lm & 1)][(kl + 8 * (lm >> 1)) * 2]);
#pragma unroll
      for (int pr = 0; pr < (kN + 1) / 2; ++pr) {
        uint32_t b[4];
        ldmatrix_x4(b, &s.x[16 * pr + li + 8 * (lm >> 1)][(kg + 8 * (lm & 1)) * 2]);
        mma_bf16(acc[2 * pr], a[0], a[1], a[2], a[3], b[0], b[1]);
        if (2 * pr + 1 < kN) mma_bf16(acc[2 * pr + 1], a[0], a[1], a[2], a[3], b[2], b[3]);
      }
    }
    __syncthreads();  // every warp is done with stage st
    if (c + kRing < kChunks) issue_chunk(s, p, row0, c + kRing, tid);
    cp_async_commit();
  }
  // K-half partials -> SMEM (over the ring), then a fixed-order add and one BF16 rounding.
  float* part = reinterpret_cast<float*>(&s.ring[0][0][0]);  // [kh][wq row][verify row]
  auto at = [&](int h, int r, int b) -> float& { return part[(h * kOwn + r) * kMaxRows + b]; };
#pragma unroll
  for (int n = 0; n < kN; ++n) {
    const int r = 16 * mb + g, b = 8 * n + 2 * qd;
    at(kh, r, b) = acc[n][0];
    at(kh, r, b + 1) = acc[n][1];
    at(kh, r + 8, b) = acc[n][2];
    at(kh, r + 8, b + 1) = acc[n][3];
  }
  __syncthreads();
  for (int i = tid; i < kOwn * p.rows; i += kThreads) {
    const int r = i / p.rows, b = i % p.rows;
    s.val[r][b] = bf16_round(at(0, r, b) + at(1, r, b));
  }
  __syncthreads();

  cluster_wait_acquire();  // pairs with the arrive at kernel start: the peer is running
  for (int b = tid; b < p.rows; b += kThreads) {  // this CTA's 64-row amax, to both CTAs of the head's cluster
    float amax = 0.f;
#pragma unroll 8
    for (int r = 0; r < kOwn; ++r) amax = fmaxf(amax, fabsf(s.val[r][b]));
#pragma unroll
    for (int c = 0; c < kSplit; ++c) st_peer_f32(&s.ex_amax[rank][b], c, amax);
  }
  cluster_arrive_release();
  cluster_wait_acquire();
  for (int b = tid; b < p.rows; b += kThreads) {
    float amax = 0.f;
#pragma unroll
    for (int c = 0; c < kSplit; ++c) amax = fmaxf(amax, s.ex_amax[c][b]);
    s.scale[b] = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    if (rank == 0) {
      const float gate = __bfloat162float(p.projected[static_cast<int64_t>(b) * p.pitch + p.gate_col + head]);
      const float g2 = bf16_round(gate * 0.17677669529663687f);         // 32^-0.5
      p.w[b * kHeads + head] = g2 * s.scale[b] * 0.08838834764831845f;  // 128^-0.5
    }
  }
  __syncthreads();
  for (int i = tid; i < kOwn * p.rows; i += kThreads) {
    const int r = i % kOwn, b = i / kOwn;
    const float y = fminf(fmaxf(__fdiv_rn(s.val[r][b], s.scale[b]), -448.f), 448.f);
    p.q8[(static_cast<int64_t>(b) * kHeads + head) * kDim + rank * kOwn + r] = to_e4m3(y);
  }
}


// ---------------------------------------------------------------------------------------------------------------------
// Row layout fed by the tensor-memory accelerator (layout 1). The row layout's CTAs, MMA sequence, rounding points and
// outputs; each 64 x 128 wq_b chunk lands as two 64 x 64 TMA tiles (128-B swizzle; one thread issues them, one mbarrier
// per ring stage counts the bytes) instead of 1024 16-B cp.async per chunk, whose issue bounds the row layout's fill to
// ~50 GB/s per SM. ldmatrix reads the swizzled tiles; the head amax runs on 8 threads per verify row (an exact max).
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_addr(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_init_fence() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_addr(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nLAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" ::"r"(smem_addr(bar)),
      "r"(parity)
      : "memory");
}
struct ParamsTma {
  CUtensorMap wq_b_map;  // wq_b [4096, 1536] BF16, box 64 x 64, 128-B swizzle
  Params p;
};

struct SmemTma {
  alignas(1024) uint8_t ring[kRing][2][kOwn][128];  // chunk = two 64-row x 64-K tiles (K halves), 128-B swizzled rows
  alignas(16) uint8_t x[kMaxRows][kLora * 2 + 16];
  alignas(16) __nv_bfloat16 wqa[kLora];
  float val[kOwn][kMaxRows];
  float ex_amax[kSplit][kMaxRows];
  float scale[kMaxRows];
  alignas(8) uint64_t full[kRing];
};
static_assert(sizeof(float) * 2 * kOwn * kMaxRows <= sizeof(uint8_t) * kRing * 2 * kOwn * 128, "partials fit");

__device__ __forceinline__ void tma_tile(void* dst, const CUtensorMap* map, int k, int row, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::
          "r"(smem_addr(dst)),
      "l"(reinterpret_cast<uint64_t>(map)), "r"(k), "r"(row), "r"(smem_addr(bar))
      : "memory");
}

// Chunk c of this CTA's 64 wq_b rows -> ring stage c % kRing (thread 0).
__device__ __forceinline__ void issue_tma(SmemTma& s, const CUtensorMap* map, int row0, int c) {
  uint64_t* bar = &s.full[c % kRing];
  mbar_expect_tx(bar, kOwn * kChunk * 2);
  tma_tile(&s.ring[c % kRing][0][0][0], map, c * kChunk, row0, bar);
  tma_tile(&s.ring[c % kRing][1][0][0], map, c * kChunk + kChunk / 2, row0, bar);
}

template <int kN, bool kPoll>  // 8-row blocks of verify rows (1-4); kPoll: load_qa_rows
__global__ void __launch_bounds__(kThreads, 1) index_front_s_tma_kernel(const __grid_constant__ ParamsTma q) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  SmemTma& s = *reinterpret_cast<SmemTma*>(smem_raw + ((1024 - (smem_addr(smem_raw) & 1023)) & 1023));
  const Params& p = q.p;
  const CUtensorMap* map = &q.wq_b_map;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, qd = lane & 3;
  const int head = blockIdx.x / kSplit;
  const uint32_t rank = cluster_rank();
  const int row0 = head * kDim + static_cast<int>(rank) * kOwn;  // first wq_b row of this CTA
  const bool keys = static_cast<int>(blockIdx.x) < p.rows && warp == kWarps - 1;

  cluster_arrive_relaxed();
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(map)) : "memory");
#pragma unroll
    for (int i = 0; i < kRing; ++i) mbar_init(&s.full[i], 1);
    mbar_init_fence();
  }
  __syncthreads();
  // Weights only before the wait: the first kRing chunks (TMA, thread 0) and w_qa (cp.async).
  if (tid == 0) {
#pragma unroll 1
    for (int c = 0; c < kRing; ++c) issue_tma(s, map, row0, c);
  }
  for (int i = tid; i < kLora / 8; i += kThreads) cp_async16(&s.wqa[i * 8], p.w_qa + i * 8);
  cp_async_commit();
  float kw[4] = {0.f, 0.f, 0.f, 0.f}, kb[4] = {0.f, 0.f, 0.f, 0.f};
  if (keys) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      kw[i] = p.key_w[lane * 4 + i];
      kb[i] = p.key_b[lane * 4 + i];
    }
  }
  pdl_wait();
  pdl_trigger();

  if (keys) store_index_key(p, blockIdx.x, lane, kw, kb);

  // Normalize the verify rows into SMEM: warp w owns rows w, w + 8, w + 16, w + 24.
  constexpr int kQaChunks = kLora / 8 / 32;  // 16-B pieces per lane and row
  uint4 xa[kN][kQaChunks];
  load_qa_rows<kPoll>(xa, p.projected, p.pitch, p.rows, 0, warp, lane, p.deadline_ns);
  cp_async_wait_all();  // w_qa
  __syncthreads();
#pragma unroll
  for (int h = 0; h < kN; ++h) {
    const int r = warp + h * 8;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < kQaChunks; ++i) {
      const __nv_bfloat16* e = reinterpret_cast<const __nv_bfloat16*>(&xa[h][i]);
#pragma unroll
      for (int j = 0; j < 8; ++j) ss = fmaf(__bfloat162float(e[j]), __bfloat162float(e[j]), ss);
    }
    ss = warp_sum(ss);
    const float rr = rsqrtf(ss / static_cast<float>(kLora) + p.eps);
#pragma unroll
    for (int i = 0; i < kQaChunks; ++i) {
      const int k0 = (i * 32 + lane) * 8;
      const __nv_bfloat16* e = reinterpret_cast<const __nv_bfloat16*>(&xa[h][i]);
      const uint4 wv = *reinterpret_cast<const uint4*>(&s.wqa[k0]);
      const __nv_bfloat16* wqa = reinterpret_cast<const __nv_bfloat16*>(&wv);
      __align__(16) __nv_bfloat16 o[8];
#pragma unroll
      for (int j = 0; j < 8; ++j)
        o[j] = r < p.rows ? __float2bfloat16_rn(__bfloat162float(e[j]) * rr * __bfloat162float(wqa[j]))
                          : __float2bfloat16_rn(0.f);
      *reinterpret_cast<uint4*>(&s.x[r][k0 * 2]) = *reinterpret_cast<const uint4*>(o);
    }
  }
  if constexpr (kN % 2 == 1) {
    for (int i = tid; i < 8 * (kLora * 2 / 16); i += kThreads) {
      const int r = kN * 8 + i / (kLora * 2 / 16), j = i % (kLora * 2 / 16);
      *reinterpret_cast<uint4*>(&s.x[r][j * 16]) = make_uint4(0, 0, 0, 0);
    }
  }
  __syncthreads();

  // wq_b rows 16 mb .. + 15 x verify rows, K half kh of every chunk (= tile kh; the row layout's sequence).
  const int mb = warp % 4, kh = warp / 4;
  const int lm = lane >> 3, li = lane & 7;
  const int ra = 16 * mb + li + 8 * (lm & 1);  // this lane's A row (ldmatrix x4 row address)
  float acc[kN][4];
#pragma unroll
  for (int n = 0; n < kN; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll 1
  for (int c = 0; c < kChunks; ++c) {
    const int st = c % kRing;
    mbar_wait(&s.full[st], static_cast<uint32_t>((c / kRing) & 1));
    const uint8_t* tile = &s.ring[st][kh][ra][0];
#pragma unroll
    for (int ks = 0; ks < kChunk / 16 / 2; ++ks) {
      const int kl = (kh * (kChunk / 2)) + ks * 16;  // K within the chunk
      const int kg = c * kChunk + kl;               // K within q_a
      const int j = 2 * ks + (lm >> 1);              // 16-B piece of the 128-B tile row, before the swizzle
      uint32_t a[4];
      ldmatrix_x4(a, tile + ((j ^ (ra & 7)) << 4));
#pragma unroll
      for (int pr = 0; pr < (kN + 1) / 2; ++pr) {
        uint32_t b[4];
        ldmatrix_x4(b, &s.x[16 * pr + li + 8 * (lm >> 1)][(kg + 8 * (lm & 1)) * 2]);
        mma_bf16(acc[2 * pr], a[0], a[1], a[2], a[3], b[0], b[1]);
        if (2 * pr + 1 < kN) mma_bf16(acc[2 * pr + 1], a[0], a[1], a[2], a[3], b[2], b[3]);
      }
    }
    __syncthreads();  // every warp is done with stage st
    if (tid == 0 && c + kRing < kChunks) issue_tma(s, map, row0, c + kRing);
  }
  // K-half partials -> SMEM (over the ring), then a fixed-order add and one BF16 rounding.
  float* part = reinterpret_cast<float*>(&s.ring[0][0][0][0]);  // [kh][wq row][verify row]
  auto at = [&](int h, int r, int b) -> float& { return part[(h * kOwn + r) * kMaxRows + b]; };
#pragma unroll
  for (int n = 0; n < kN; ++n) {
    const int r = 16 * mb + g, b = 8 * n + 2 * qd;
    at(kh, r, b) = acc[n][0];
    at(kh, r, b + 1) = acc[n][1];
    at(kh, r + 8, b) = acc[n][2];
    at(kh, r + 8, b + 1) = acc[n][3];
  }
  __syncthreads();
  for (int i = tid; i < kOwn * p.rows; i += kThreads) {
    const int r = i / p.rows, b = i % p.rows;
    s.val[r][b] = bf16_round(at(0, r, b) + at(1, r, b));
  }
  __syncthreads();

  cluster_wait_acquire();  // pairs with the arrive at kernel start: the peer is running
  {  // this CTA's 64-row amax per verify row on 8 threads (an exact max), to both CTAs of the head's cluster
    const int b = tid >> 3, part8 = tid & 7;
    float amax = 0.f;
    if (b < p.rows) {
#pragma unroll
      for (int r = part8; r < kOwn; r += 8) amax = fmaxf(amax, fabsf(s.val[r][b]));
    }
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
    if (part8 == 0 && b < p.rows) {
#pragma unroll
      for (int c = 0; c < kSplit; ++c) st_peer_f32(&s.ex_amax[rank][b], c, amax);
    }
  }
  cluster_arrive_release();
  cluster_wait_acquire();
  for (int b = tid; b < p.rows; b += kThreads) {
    float amax = 0.f;
#pragma unroll
    for (int c = 0; c < kSplit; ++c) amax = fmaxf(amax, s.ex_amax[c][b]);
    s.scale[b] = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    if (rank == 0) {
      const float gate = __bfloat162float(p.projected[static_cast<int64_t>(b) * p.pitch + p.gate_col + head]);
      const float g2 = bf16_round(gate * 0.17677669529663687f);         // 32^-0.5
      p.w[b * kHeads + head] = g2 * s.scale[b] * 0.08838834764831845f;  // 128^-0.5
    }
  }
  __syncthreads();
  for (int i = tid; i < kOwn * p.rows; i += kThreads) {
    const int r = i % kOwn, b = i / kOwn;
    const float y = fminf(fmaxf(__fdiv_rn(s.val[r][b], s.scale[b]), -448.f), 448.f);
    p.q8[(static_cast<int64_t>(b) * kHeads + head) * kDim + rank * kOwn + r] = to_e4m3(y);
  }
}

// wq_b's tensor map (encoded on the host per call: the call is a graph capture or an eager step).
inline CUtensorMap wq_b_map(const void* wq_b) {
  static PFN_cuTensorMapEncodeTiled_v12000 encode = [] {
    void* sym = nullptr;
    cudaDriverEntryPointQueryResult status{};
    CHECK_CUDA(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &status));
    sglang::host::RuntimeCheck(status == cudaDriverEntryPointSuccess && sym != nullptr, "cuTensorMapEncodeTiled unavailable");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(sym);
  }();
  CUtensorMap map{};
  const cuuint64_t dims[2] = {static_cast<cuuint64_t>(kLora), static_cast<cuuint64_t>(kHeads * kDim)};
  const cuuint64_t strides[1] = {static_cast<cuuint64_t>(kLora) * 2};
  const cuuint32_t box[2] = {64, static_cast<cuuint32_t>(kOwn)};
  const cuuint32_t elem[2] = {1, 1};
  const CUresult res = encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(wq_b), dims, strides, box,
                              elem, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                              CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  sglang::host::RuntimeCheck(res == CUDA_SUCCESS, "wq_b tensor map: cuTensorMapEncodeTiled failed ", static_cast<int>(res));
  return map;
}

struct Binding {
  static void run(const tvm::ffi::TensorView projected, const tvm::ffi::TensorView w_qa,
                  const tvm::ffi::TensorView wq_b, const tvm::ffi::TensorView q8, const tvm::ffi::TensorView w,
                  const double eps, const int64_t key_col, const int64_t gate_col, const tvm::ffi::TensorView key_w,
                  const tvm::ffi::TensorView key_b, const double key_eps, const tvm::ffi::TensorView cache,
                  const tvm::ffi::TensorView slots, const int64_t poll, const int64_t deadline_ns,
                  const int64_t layout) {
    using namespace sglang::host;
    const int64_t rows = projected.size(0);
    RuntimeCheck(rows >= 1 && rows <= kMaxRows, "small index front serves 1-32 rows");
    RuntimeCheck(projected.stride(1) == 1 && projected.stride(0) % 8 == 0, "16-byte aligned projected rows");
    RuntimeCheck(key_col % 4 == 0 && key_col + kKeyDim <= projected.size(1), "index key columns");
    RuntimeCheck(gate_col >= 0 && gate_col + kHeads <= projected.size(1), "head gate columns");
    RuntimeCheck(wq_b.size(0) == kHeads * kDim && wq_b.size(1) == kLora && wq_b.stride(0) == kLora, "wq_b");
    RuntimeCheck(w_qa.size(0) == kLora, "w_qa");
    RuntimeCheck(key_w.size(0) == kKeyDim && key_b.size(0) == kKeyDim, "index-K LayerNorm parameters");
    RuntimeCheck(q8.size(0) >= rows && w.size(0) >= rows, "outputs");
    RuntimeCheck(slots.size(0) >= rows, "one slot per row");
    RuntimeCheck(cache.dim() == 2 && cache.size(1) == kPageTokens * (kKeyDim + 4) && cache.stride(1) == 1,
                 "uint8 index-K pages [pages, 64 * 132]");
    const int64_t page_stride = cache.size(0) > 1 ? cache.stride(0) : cache.size(1);
    RuntimeCheck(page_stride % 4 == 0, "index-K page stride");
    Params p{static_cast<const __nv_bfloat16*>(projected.data_ptr()),
             static_cast<const __nv_bfloat16*>(w_qa.data_ptr()),
             static_cast<const __nv_bfloat16*>(wq_b.data_ptr()),
             static_cast<uint8_t*>(q8.data_ptr()),
             static_cast<float*>(w.data_ptr()),
             static_cast<const float*>(key_w.data_ptr()),
             static_cast<const float*>(key_b.data_ptr()),
             static_cast<uint8_t*>(cache.data_ptr()),
             static_cast<const int64_t*>(slots.data_ptr()),
             projected.stride(0),
             key_col,
             gate_col,
             page_stride,
             static_cast<int>(rows),
             static_cast<float>(eps),
             static_cast<float>(key_eps),
             deadline_ns};
    RuntimeCheck(layout == 0 || layout == 1, "layout: 0 cp.async ring, 1 TMA tiles");
    const size_t bytes = layout == 1 ? sizeof(SmemTma) + 1024 : sizeof(Smem);
    const int n = static_cast<int>((rows + 7) / 8);
    auto go = [&](auto kernel) {
      CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
      LaunchKernel(kHeads * kSplit, kThreads, projected.device(), bytes)
          .config({.use_pdl = true, .cluster_dim = dim3(kSplit, 1, 1)})(kernel, p);
    };
    if (layout == 1) {
      const ParamsTma q{wq_b_map(wq_b.data_ptr()), p};
      auto go_tma = [&](auto kernel) {
        CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
        LaunchKernel(kHeads * kSplit, kThreads, projected.device(), bytes)
            .config({.use_pdl = true, .cluster_dim = dim3(kSplit, 1, 1)})(kernel, q);
      };
      if (poll) {
        if (n == 1) go_tma(index_front_s_tma_kernel<1, true>);
        else if (n == 2) go_tma(index_front_s_tma_kernel<2, true>);
        else if (n == 3) go_tma(index_front_s_tma_kernel<3, true>);
        else go_tma(index_front_s_tma_kernel<4, true>);
      } else {
        if (n == 1) go_tma(index_front_s_tma_kernel<1, false>);
        else if (n == 2) go_tma(index_front_s_tma_kernel<2, false>);
        else if (n == 3) go_tma(index_front_s_tma_kernel<3, false>);
        else go_tma(index_front_s_tma_kernel<4, false>);
      }
    } else if (poll) {
      if (n == 1) go(index_front_s_kernel<1, true>);
      else if (n == 2) go(index_front_s_kernel<2, true>);
      else if (n == 3) go(index_front_s_kernel<3, true>);
      else go(index_front_s_kernel<4, true>);
    } else {
      if (n == 1) go(index_front_s_kernel<1, false>);
      else if (n == 2) go(index_front_s_kernel<2, false>);
      else if (n == 3) go(index_front_s_kernel<3, false>);
      else go(index_front_s_kernel<4, false>);
    }
  }
};

}  // namespace k31_index_front_s
'''
