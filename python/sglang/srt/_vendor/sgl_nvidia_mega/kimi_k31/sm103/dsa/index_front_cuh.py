# SPDX-License-Identifier: Apache-2.0
"""``index_front.cuh`` of sgl-nvidia-mega 3d7e65a (sgl_nvidia_mega/kimi_k31/sm103/dsa/index_front.cuh), verbatim, as a
Python string: SGLang's Python source overlay carries only .py files, so the JIT header ships as text and
``_cuh.materialize`` writes it, content-addressed, under SGLang's JIT cache before ``load_jit`` compiles it.
Vendored in ARIA R4-MV's layout (tasks 4dcca787, fc69eb7c); see ``sglang.srt._vendor.sgl_nvidia_mega``."""

NAME = "index_front.cuh"
SHA256 = "4ea04b225cedd5dc09db4edfc0cc5eb1ac11685fa0eb4bbbbf09e747328c8a41"

SOURCE = r'''// SPDX-License-Identifier: Apache-2.0
// K3.1 sparse verify index front for 1-64 rows, as one PDL kernel over the folded MLA projection.
//
// The verify's packed projection carries the indexer's wk and weights_proj rows after [qkv-a | gate], so its
// output row holds q_a ([0, 1536)), the pre-LayerNorm index key ([key_col, key_col + 128)) and the head gate
// ([gate_col, gate_col + 32)), each one BF16 rounding of an FP32-accumulated BF16 GEMM, as stock's separate GEMMs.
// This kernel replaces the rest of stock's index chain (LayerNorm -> fused_store_index_k_cache; rmsnorm -> wq_b mm ->
// act_quant + bf16 head gate) with the same method and rounding points:
//   key   = bf16(LayerNorm128(k) * w + b)                    (FP32 math, FP32 affine)
//   kscale = max(amax(key), 1e-4) / 448; cache = e4m3_rn(clamp(key * (1/kscale), +-448)), kscale stored FP32
//   xn    = bf16(x * rsqrt(mean(x^2) + eps) * w_qa)          (x = q_a)
//   q     = bf16(xn @ wq_b^T)                                (FP32 accumulation; one BF16 rounding)
//   scale = max(amax_128(q), 1e-4) * (1/448);  q8 = e4m3_rn(clamp(q / scale, +-448))   (per row and head)
//   w     = float(bf16(gate * 32^-0.5)) * scale * 128^-0.5
// Only FP32 summation orders differ from stock (and the GEMM producing key/gate: the packed split-K projection).
//
// The index-K store is written before this grid completes; the scoring kernel that reads the cache is launched after
// it on the same stream (DeepGEMM: no programmatic launch), so it reads this step's keys.
//
// Grid: 32 index heads x kSplit CTAs (one cluster per head). Each CTA owns 16 rows of its head's wq_b block (staged
// into SMEM before griddepcontrol.wait: weights only) and walks the verify rows in tiles of 16. The head's amax meets
// through DSMEM with one cluster barrier. CTA c (< rows) also normalizes and stores row c's index key.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cstdint>

namespace k31_index_front {

constexpr int kHeads = 32, kDim = 128, kLora = 1536, kMaxRows = 64, kTile = 16;
constexpr int kThreads = 256, kWarps = kThreads / 32, kSplit = 8, kOwn = kDim / kSplit;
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

struct Smem {
  alignas(16) uint8_t wq[kOwn][kStride];
  alignas(16) uint8_t x[kTile][kStride];  // the tile's normalized q_a; then the per-warp K-slice partials
  alignas(16) __nv_bfloat16 wqa[kLora];
  float val[kOwn][kMaxRows];
  float ex_amax[kSplit][kMaxRows];
  float scale[kMaxRows];
};
static_assert(sizeof(float) * kWarps * kOwn * kTile <= sizeof(uint8_t) * kTile * kStride, "partials fit in x");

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

template <bool kPoll>  // kPoll: q_a from the TP-sharded latent box (load_qa_rows)
__global__ void __launch_bounds__(kThreads, 2) index_front_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  Smem& s = *reinterpret_cast<Smem*>(smem_raw);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, qd = lane & 3;
  const int head = blockIdx.x / kSplit;
  const uint32_t rank = cluster_rank();
  const int row0 = head * kDim + static_cast<int>(rank) * kOwn;  // first wq_b row of this CTA
  const bool keys = static_cast<int>(blockIdx.x) < p.rows && warp == kWarps - 1;

  // Every peer has started (its shared memory exists) before anyone stores into it.
  cluster_arrive_relaxed();
  // Weights only before the wait.
  for (int i = tid; i < kOwn * (kLora / 8); i += kThreads) {
    const int r = i / (kLora / 8), c = i % (kLora / 8);
    cp_async16(&s.wq[r][c * 16], p.wq_b + static_cast<int64_t>(row0 + r) * kLora + c * 8);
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

  constexpr int kQaChunks = kLora / 8 / 32;  // 16-B chunks per lane and row
  const int tiles = (p.rows + kTile - 1) / kTile;
  for (int t = 0; t < tiles; ++t) {
    const int base = t * kTile;
    // Warp w normalizes the tile's rows w and w + 8 (rows past p.rows are zero).
    uint4 xa[2][kQaChunks];
    load_qa_rows<kPoll>(xa, p.projected, p.pitch, p.rows, base, warp, lane, p.deadline_ns);
    if (t == 0) {
      cp_async_wait_all();
      __syncthreads();  // w_qa and wq_b staged
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int local = warp + h * 8, r = base + local;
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
        *reinterpret_cast<uint4*>(&s.x[local][k0 * 2]) = *reinterpret_cast<const uint4*>(o);
      }
    }
    __syncthreads();
    // Warp w reduces K columns [192 w, 192 w + 192) of the 16 (wq_b rows) x 16 (tile rows) product.
    // Fragments by ldmatrix (8x8 matrices; lane l addresses row l % 8 of matrix l / 8): A = wq_b rows {0-7, 8-15} x
    // K {k0, k0 + 8} in (a0, a1, a2, a3) order; B = tile rows {0-7, 8-15} x K {k0, k0 + 8} as (b0, b1) per N tile.
    float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
    const int lm = lane >> 3, li = lane & 7;
#pragma unroll
    for (int ks = 0; ks < kLora / kWarps / 16; ++ks) {
      const int k0 = warp * (kLora / kWarps) + ks * 16;
      uint32_t a[4], b[4];
      ldmatrix_x4(a, &s.wq[li + 8 * (lm & 1)][(k0 + 8 * (lm >> 1)) * 2]);
      ldmatrix_x4(b, &s.x[li + 8 * (lm >> 1)][(k0 + 8 * (lm & 1)) * 2]);
      mma_bf16(d0, a[0], a[1], a[2], a[3], b[0], b[1]);
      mma_bf16(d1, a[0], a[1], a[2], a[3], b[2], b[3]);
    }
    __syncthreads();  // every warp has read the tile: its buffer now holds the partials
    float* part = reinterpret_cast<float*>(&s.x[0][0]);  // [warp][wq row][tile row]
    auto at = [&](int w8, int r, int b) -> float& { return part[(w8 * kOwn + r) * kTile + b]; };
    at(warp, g, 2 * qd) = d0[0];
    at(warp, g, 2 * qd + 1) = d0[1];
    at(warp, g + 8, 2 * qd) = d0[2];
    at(warp, g + 8, 2 * qd + 1) = d0[3];
    at(warp, g, 8 + 2 * qd) = d1[0];
    at(warp, g, 8 + 2 * qd + 1) = d1[1];
    at(warp, g + 8, 8 + 2 * qd) = d1[2];
    at(warp, g + 8, 8 + 2 * qd + 1) = d1[3];
    __syncthreads();
    {  // fixed-order sum over the 8 K slices, one BF16 rounding
      const int r = tid / kTile, b = tid % kTile;
      float acc = 0.f;
#pragma unroll
      for (int w8 = 0; w8 < kWarps; ++w8) acc += at(w8, r, b);
      s.val[r][base + b] = bf16_round(acc);
    }
    __syncthreads();  // the next tile rewrites the buffer
  }

  cluster_wait_acquire();  // pairs with the arrive at kernel start: every peer is running
  for (int b = tid; b < p.rows; b += kThreads) {  // this CTA's 16-row amax, to every CTA of the head's cluster
    float amax = 0.f;
#pragma unroll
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

struct Binding {
  static void run(const tvm::ffi::TensorView projected, const tvm::ffi::TensorView w_qa,
                  const tvm::ffi::TensorView wq_b, const tvm::ffi::TensorView q8, const tvm::ffi::TensorView w,
                  const double eps, const int64_t key_col, const int64_t gate_col, const tvm::ffi::TensorView key_w,
                  const tvm::ffi::TensorView key_b, const double key_eps, const tvm::ffi::TensorView cache,
                  const tvm::ffi::TensorView slots, const int64_t poll, const int64_t deadline_ns) {
    using namespace sglang::host;
    const int64_t rows = projected.size(0);
    RuntimeCheck(rows >= 1 && rows <= kMaxRows, "index front serves 1-64 rows");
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
    const size_t bytes = sizeof(Smem);
    auto go = [&](auto kernel) {
      CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
      LaunchKernel(kHeads * kSplit, kThreads, projected.device(), bytes)
          .config({.use_pdl = true, .cluster_dim = dim3(kSplit, 1, 1)})(kernel, p);
    };
    if (poll) go(index_front_kernel<true>);
    else go(index_front_kernel<false>);
  }
};

}  // namespace k31_index_front
'''
