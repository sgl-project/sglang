// SPDX-License-Identifier: Apache-2.0
// Top-16 page selection of the MiniMax-M3 sparse decode indexer, writing the ids
// in the order the Q8KV4 attention kernel reads them.
//
// The selection (one unique u32 key per candidate, forced tail in the last slot)
// is ported from the MSA-v1 indexer's m3_topk (minimax-msa,
// inference/msa_v1/indexer/_common/topk_select; Copyright (c) 2026 NVIDIA
// CORPORATION & AFFILIATES, Apache-2.0) and produces the same 16 ids per row in
// the same slot order. What differs is where a row's ids go: scores arrive as
// [head, query, page] rows, and the ids are stored at [query, head, 16] instead
// of [head, query, 16], so no strided copy is needed before the attention.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>

namespace sglang {
namespace msa_topk {

constexpr int kTopK = 16;
constexpr int kSelK = kTopK - 1;  // ranked slots; the 16th is the forced tail
constexpr int kThreads = 256;
constexpr int kScoreWarps = kThreads / 32;
constexpr int kMaximumColumns = 16384;
constexpr int kBufferedKeysPerThread = 32;

constexpr int kPrefetchKeys = 8;
static_assert(kMaximumColumns <= 65536);
static_assert(kScoreWarps * kTopK == 32 * 4, "the merge warp holds 4 keys per lane");

struct alignas(16) SelectSmem {
  unsigned wsel[kScoreWarps][kTopK];
  int gpart[kScoreWarps][2];
};

namespace topk_sel {

// Descending sort of a register array: Batcher odd-even merge, which is defined
// for EVERY N -- a bitonic network is not, and at a non-power-of-two N it both
// indexes past the array and skips its last merge stage. t[0] ends up the lane
// maximum; callers read only t[0 .. min(N, kSelK) - 1] and ptxas drops the
// comparators that can reach nothing else.
template <int N>
__device__ __forceinline__ void sort_desc_u32(unsigned (&t)[N]) {
#pragma unroll
  for (int p = 1; p < N; p += p)
#pragma unroll
    for (int k = p; k >= 1; k /= 2)
#pragma unroll
      for (int j = k % p; j + k < N; j += 2 * k)
#pragma unroll
        for (int i = 0; i < k && i + j + k < N; ++i)
          if ((i + j) / (p * 2) == (i + j + k) / (p * 2)) {
            const unsigned a = t[i + j], b = t[i + j + k];
            t[i + j] = a > b ? a : b;
            t[i + j + k] = a > b ? b : a;
          }
}

// The unique selection key: 16-bit fixed-point score in [1, 65535] (high half)
// + ~id (low half, so a lower id wins ties). `scale` = 65534/(hi-lo), or 0 for a
// degenerate range, where every score quantizes to 1 and the id decides.
// `bias` = 1.5 - lo*scale folds the shift and the rounding into one fma.
// Callers pack empty slots as 0.
__device__ __forceinline__ unsigned pack_key(float v, float scale, float bias, int id) {
  unsigned q = static_cast<unsigned>(fmaf(v, scale, bias));
  q = q > 65535u ? 65535u : q;
  return (q << 16) | ((~static_cast<unsigned>(id)) & 0xFFFFu);
}

// Pop the round winner: if this thread held the max (w), shift key[1..SH-1] down
// and zero the top. Branchless and static-indexed, so key[] stays in registers.
// SH <= ASZ is the live prefix.
template <int SH, int ASZ>
__device__ __forceinline__ void winner_shift_down(unsigned (&key)[ASZ], bool w) {
#pragma unroll
  for (int j = 0; j < SH - 1; ++j)
    key[j] = w ? key[j + 1] : key[j];
  key[SH - 1] = w ? 0u : key[SH - 1];
}

__device__ __forceinline__ int ordered_int(float value) {
  const int bits = __float_as_int(value);
  return bits ^ ((bits >> 31) & 0x7FFFFFFF);
}

__device__ __forceinline__ float ordered_float(int key) {
  return __int_as_float(key ^ ((key >> 31) & 0x7FFFFFFF));
}

__device__ __forceinline__ void warp_max_min(int& kmax, int& kmin) {
  kmax = __reduce_max_sync(0xFFFFFFFFu, kmax);
  kmin = __reduce_min_sync(0xFFFFFFFFu, kmin);
}

template <int SH, int ASZ>
__device__ __forceinline__ void warp_select_to(unsigned (&key)[ASZ], unsigned* dst) {
  const bool leader = (static_cast<int>(threadIdx.x) & 31) == 0;
#pragma unroll
  for (int r = 0; r < kSelK; ++r) {
    unsigned M;
    asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(M) : "r"(key[0]));
    if (leader) dst[r] = M;
    winner_shift_down<SH>(key, key[0] == M);
  }
}

template <int SH, int ASZ>
__device__ __forceinline__ unsigned warp_select(unsigned (&key)[ASZ]) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  unsigned mine = 0u;
#pragma unroll
  for (int r = 0; r < kSelK; ++r) {
    unsigned M;
    asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(M) : "r"(key[0]));
    mine = (lane == r) ? M : mine;
    winner_shift_down<SH>(key, key[0] == M);
  }
  return mine;
}

// Padding lanes (id >= nvm) get 0. Ends just after the block-reduce barrier.
template <int KPT>
__device__ __forceinline__ void load_quantize_keys(
    int nvm,
    const float* __restrict__ rsc1,
    const float (&pre)[kPrefetchKeys],
    SelectSmem& s,
    unsigned (&key)[KPT],
    float& scale,
    float& bias) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  // (1) KPT scores/thread (raw bits) + per-thread max/min, padding excluded.

  float mymax = -INFINITY, mymin = INFINITY;
#pragma unroll
  for (int i = 0; i < KPT; ++i) {
    const int id = tid + i * kThreads;
    const float v = (id < nvm) ? (i < kPrefetchKeys ? pre[i < kPrefetchKeys ? i : 0] : __ldcg(rsc1 + id)) : -INFINITY;
    key[i] = __float_as_uint(v);
    if (id < nvm) {
      mymax = fmaxf(mymax, v);
      mymin = fminf(mymin, v);
    }
  }
  if constexpr (KPT == kBufferedKeysPerThread) {
#pragma unroll 1
    for (int column = KPT * kThreads + tid; column < nvm; column += kThreads) {
      const float value = __ldcg(rsc1 + column);
      mymax = fmaxf(mymax, value);
      mymin = fminf(mymin, value);
    }
  }

  int kmax = ordered_int(mymax), kmin = ordered_int(mymin);
  warp_max_min(kmax, kmin);
  if (lane == 0) {
    s.gpart[warp][0] = kmax;
    s.gpart[warp][1] = kmin;
  }
  __syncthreads();
  const int2 partial = reinterpret_cast<const int2*>(s.gpart)[lane & (kScoreWarps - 1)];
  kmax = partial.x;
  kmin = partial.y;
  warp_max_min(kmax, kmin);
  const float rmax = ordered_float(kmax), rmin = ordered_float(kmin);
  // (2) quantize.
  scale = (rmax > rmin) ? (65534.0f / (rmax - rmin)) : 0.0f;
  bias = fmaf(-rmin, scale, 1.5f);
#pragma unroll
  for (int i = 0; i < KPT; ++i) {
    const int id = tid + i * kThreads;
    key[i] = (id < nvm) ? pack_key(__uint_as_float(key[i]), scale, bias, id) : 0u;
  }
}

}  // namespace topk_sel

template <int KPT>
__device__ __forceinline__ void block_topk_select(
    int nvm,
    const float* __restrict__ rsc1,
    const float (&pre)[kPrefetchKeys],
    SelectSmem& s,
    int* __restrict__ out_row) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  // A thread contributes at most kSelK entries to the global top-kSelK, so
  // after the sort only the leading min(KPT, kSelK) registers can be selected.
  constexpr int SH = KPT < kSelK ? KPT : kSelK;

  unsigned key[KPT];
  float scale, bias;
  topk_sel::load_quantize_keys<KPT>(nvm, rsc1, pre, s, key, scale, bias);
  topk_sel::sort_desc_u32<KPT>(key);  // key[0] = this thread's max

  if constexpr (KPT == kBufferedKeysPerThread) {
#pragma unroll 1
    for (int column = KPT * kThreads + tid; column < nvm; column += kThreads) {
      unsigned candidate = topk_sel::pack_key(__ldcg(rsc1 + column), scale, bias, column);
#pragma unroll
      for (int slot = 0; slot < kSelK; ++slot) {
        const unsigned retained = key[slot];
        key[slot] = candidate > retained ? candidate : retained;
        candidate = candidate > retained ? retained : candidate;
      }
    }
  }

  if (lane == 0) s.wsel[warp][kSelK] = 0u;
  topk_sel::warp_select_to<SH>(key, s.wsel[warp]);
  __syncthreads();

  if (warp == 0) {
    const uint4 winners = reinterpret_cast<const uint4*>(&s.wsel[0][0])[lane];
    unsigned run[4] = {winners.x, winners.y, winners.z, winners.w};
    const unsigned top = topk_sel::warp_select<4>(run);
    if (lane < kTopK) out_row[lane] = (lane == kSelK) ? nvm : static_cast<int>((~top) & 0xFFFFu);
  }
}

constexpr int kRowsPerBlock = 4;

// KPT rungs the block select is instantiated at, narrowest first.
#ifndef M3_RUNGS
#define M3_RUNGS 2, 4, 8, 12, 16, 20, 24, 28, 32
#endif
constexpr int kRung[] = {M3_RUNGS};
constexpr int kRungs = static_cast<int>(sizeof(kRung) / sizeof(kRung[0]));
static_assert(kRung[kRungs - 1] == kBufferedKeysPerThread);

// ---------------------------------------------------------------------------
// What the two families do identically: read the row's own n, answer it outright
// when it is short, and lay out the 16 output slots. `slot` is the calling
// thread's index inside whatever unit owns the row -- the CTA in the block
// family, the warp in the warp family -- which is what lets one body serve both.
// Every thread of that unit reads the same `n`, so the width branch each family
// takes is uniform over that unit.
// ---------------------------------------------------------------------------

// This row's nvm = n-1, the count the select ranks -- or 0 once the row is
// already written, which is every row of n <= kTopK: fewer columns than slots,
// so the answer is the n ids in order padded with -1, and nothing is ranked.
__device__ __forceinline__ int row_nvm(const int* __restrict__ row_n, int* __restrict__ out_row, int row, int slot) {
  const int n = __ldg(row_n + row);
  if (n > kTopK) return n - 1;  // column n-1 is forced-selected, never ranked
  if (slot < kTopK) out_row[slot] = (slot < n) ? slot : -1;
  return 0;
}

__device__ __forceinline__ const float* row_scores(const float* __restrict__ scores, int row, int row_stride) {
  return scores + static_cast<size_t>(row) * static_cast<size_t>(row_stride);
}

constexpr int kWarpKeys = kThreads / 32;

template <int N>
__device__ __forceinline__ void warp_peel_row(int nvm, const float (&pre)[kWarpKeys], int* __restrict__ out_row) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  constexpr int SH = N < kSelK ? N : kSelK;
  float sc[N];
  float mymax = -INFINITY, mymin = INFINITY;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const int idx = i * 32 + lane;
    const float v = (idx < nvm) ? pre[i] : -INFINITY;
    sc[i] = v;
    if (idx < nvm) {
      mymax = fmaxf(mymax, v);
      mymin = fminf(mymin, v);
    }
  }
  int kmax = topk_sel::ordered_int(mymax), kmin = topk_sel::ordered_int(mymin);
  topk_sel::warp_max_min(kmax, kmin);
  mymax = topk_sel::ordered_float(kmax);
  mymin = topk_sel::ordered_float(kmin);
  const float scale = (mymax > mymin) ? (65534.0f / (mymax - mymin)) : 0.0f;
  const float bias = fmaf(-mymin, scale, 1.5f);
  unsigned key[N];
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const int idx = i * 32 + lane;
    key[i] = (idx < nvm) ? topk_sel::pack_key(sc[i], scale, bias, idx) : 0u;
  }
  topk_sel::sort_desc_u32<N>(key);
  const unsigned top = topk_sel::warp_select<SH>(key);
  // The 15 ranked ids, then the forced tail in the last slot.
  if (lane < kTopK) out_row[lane] = (lane == kSelK) ? nvm : static_cast<int>((~top) & 0xFFFFu);
}

template <int I>
__device__ __forceinline__ void block_rank_row(
    int nvm, const float* __restrict__ p, const float (&pre)[kPrefetchKeys], SelectSmem& s, int* __restrict__ out_row) {
  constexpr int KPT = kRung[I];
  constexpr bool kLast = (I + 1 == kRungs);
  if (kLast || nvm <= KPT * kThreads) {
    block_topk_select<KPT>(nvm, p, pre, s, out_row);
  } else if constexpr (!kLast) {  // discarded at the last rung, so it terminates
    block_rank_row<I + 1>(nvm, p, pre, s, out_row);
  }
}

// One warp per row: take the narrowest width that covers this row's nvm.
__device__ __forceinline__ void warp_rank_row(int nvm, const float (&pre)[kWarpKeys], int* __restrict__ out_row) {
  if (nvm <= 32)
    warp_peel_row<1>(nvm, pre, out_row);
  else if (nvm <= 64)
    warp_peel_row<2>(nvm, pre, out_row);
  else if (nvm <= 128)
    warp_peel_row<4>(nvm, pre, out_row);
  else
    warp_peel_row<8>(nvm, pre, out_row);
}

// FAMILY comes from n_max and is grid-uniform (it fixes the thread -> row
// mapping): n_max-1 <= kThreads is one warp per row, kRowsPerBlock rows per
// CTA; above that one row per CTA. WIDTH comes from the row's own nvm.
// Score row r = head * queries + query; its ids go to row query * heads + head.
__global__ __launch_bounds__(kThreads) void msa_topk_rows_kernel(
    const float* __restrict__ scores,
    const int* __restrict__ row_n,
    int* __restrict__ out_ids,
    int n_max,
    int row_stride,
    int rows,
    int queries,
    int heads) {
  __shared__ SelectSmem s;
  const int tid = static_cast<int>(threadIdx.x);

  if (n_max - 1 <= kThreads) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * kRowsPerBlock + warp;
    // An idle warp or one past the last row must not touch row_n.
    const bool owns_row = (warp < kRowsPerBlock) && (row < rows);
    int* out_row = out_ids + ((row % queries) * heads + row / queries) * kTopK;

    if (n_max <= kTopK) {
      if (owns_row) row_nvm(row_n, out_row, row, lane);
      return;
    }
    const int nvm = owns_row ? row_nvm(row_n, out_row, row, lane) : 0;
    float pre[kWarpKeys];
#pragma unroll
    for (int i = 0; i < kWarpKeys; ++i) {
      const int idx = i * 32 + lane;
      pre[i] = (idx < nvm) ? __ldcg(row_scores(scores, row, row_stride) + idx) : 0.0f;
    }
    if (nvm > 0) warp_rank_row(nvm, pre, out_row);
  } else {
    // One row per CTA: every thread reads the same n, so the branches inside
    // block_rank_row are CTA-uniform and its barriers converge.
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const float* p = row_scores(scores, row, row_stride);
    int* out_row = out_ids + ((row % queries) * heads + row / queries) * kTopK;
    const int nvm = row_nvm(row_n, out_row, row, tid);
    float pre[kPrefetchKeys];
#pragma unroll
    for (int i = 0; i < kPrefetchKeys; ++i) {
      const int id = tid + i * kThreads;
      pre[i] = (id < nvm) ? __ldcg(p + id) : 0.0f;
    }
    if (nvm > 0) block_rank_row<0>(nvm, p, pre, s, out_row);
  }
}

}  // namespace msa_topk

// scores [heads, queries, pages] f32 (contiguous), lengths [heads * queries]
// int32 (valid pages per score row, forced tail included), out
// [queries, heads, 16] int32.
void msa_topk_rows(tvm::ffi::TensorView scores, tvm::ffi::TensorView lengths, tvm::ffi::TensorView out) {
  using namespace host;

  SymbolicSize H = {"heads"};
  SymbolicSize Q = {"queries"};
  SymbolicSize P = {"pages"};
  SymbolicSize R = {"rows"};
  SymbolicSize K = {"topk"};
  SymbolicDevice device_;
  device_.set_options<kDLGPU>();

  TensorMatcher({H, Q, P}).with_dtype<fp32_t>().with_device(device_).verify(scores);
  TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(lengths);
  TensorMatcher({Q, H, K}).with_dtype<int32_t>().with_device(device_).verify(out);

  const int heads = static_cast<int>(H.unwrap());
  const int queries = static_cast<int>(Q.unwrap());
  const int pages = static_cast<int>(P.unwrap());
  const int rows = heads * queries;
  RuntimeCheck(static_cast<int>(R.unwrap()) == rows, "lengths must have heads * queries entries");
  RuntimeCheck(static_cast<int>(K.unwrap()) == msa_topk::kTopK, "out must hold 16 ids per row");
  RuntimeCheck(pages > 0 && pages <= msa_topk::kMaximumColumns, "pages must be in [1, 16384], got ", pages);
  if (rows == 0) return;

  // The MSA Q8KV4 indexer's launch shape: the warp family packs four rows into
  // a 128-thread CTA, the block family gives each row a 256-thread CTA.
  // No PDL: the kernel has no dependency wait, like the launch it replaces.
  const bool warp_family = pages - 1 <= msa_topk::kThreads;
  const unsigned blocks = warp_family ? (rows + msa_topk::kRowsPerBlock - 1) / msa_topk::kRowsPerBlock : rows;
  const unsigned threads = warp_family ? msa_topk::kRowsPerBlock * 32 : msa_topk::kThreads;
  LaunchKernel(blocks, threads, device_.unwrap(), 0)
      .enable_pdl(false)(
          msa_topk::msa_topk_rows_kernel,
          static_cast<const float*>(scores.data_ptr()),
          static_cast<const int32_t*>(lengths.data_ptr()),
          static_cast<int32_t*>(out.data_ptr()),
          pages,
          pages,
          rows,
          queries,
          heads);
}

}  // namespace sglang
