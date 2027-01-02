/**
 * \file topk_v2.cuh
 * \brief TopK kernel for DeepSeek v4.
 * Adapted from
 * 1:
 *   https://github.com/vllm-project/vllm/blob/a8c6ee9b787d273916206a29b77feebadb80c368/csrc/persistent_topk.cuh
 * 2:
 *   https://github.com/flashinfer-ai/flashinfer/blob/c2b4db2b1a84448d802f0e6ac445243312bd6a4c/include/flashinfer/topk.cuh
 * DarkSharpness never took a detailed look at these 2 implementation, but his claude code did.
 * So we add credit to the reference implementations.
 */
#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/deepseek_v4/topk_impl.cuh>

#if SUPPORT_CLUSTER
#include <cooperative_groups.h>
#endif

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <bit>
#include <climits>
#include <cstdint>
#include <iterator>
#include <utility>

#ifdef USE_ROCM
#include <cstring>
#include <mutex>
#include <type_traits>
#endif

namespace sglang {

inline namespace SGL_TOPK_MODE_NAMESPACE {

namespace impl = device::topk;
using impl::score_t;
using impl::score_to_float;
using impl::TopKProblem;

enum class TopKMode {
  INDICES,      ///< raw selected indices into `out`; `page_table` unused
  PAGE_TABLE,   ///< page-table-transformed indices into `out`
  DUAL_OUTPUT,  ///< page-table-transformed indices into `out` and raw indices into `raw_indices`
  KPOOL,
};

using Register2 = impl::TopKRegister<2>;  // <= 8192, register-resident, 1 read
using Register4 = impl::TopKRegister<4>;  // <= 16384, register-resident, 1 read
using Streaming = impl::TopKStreaming;
#if SGL_TOPK_GFX950
using LongStreaming = impl::TopKStreamingOnePass;  // one read of the row (topk_main_kernel only)
#else
using LongStreaming = impl::TopKStreaming;
#endif
#ifdef USE_ROCM
// <= 32768, register-resident (topk_main_kernel only): one threshold round per row
// instead of the one-pass path's one per 16k-score segment.
using Register8 = impl::TopKRegister<8>;
using Register12 = impl::TopKRegister<12>;  // <= 49152
// TopKRegister's loops are unrolled over every slot, so a row far below its path's
// capacity pays for the empty ones: intermediate tiers where captured prefill rows
// sit (16k-24k, 32k-40k). A tier per 4096 columns measured slower on every path.
using Register6 = impl::TopKRegister<6>;
using Register9 = impl::TopKRegister<9>;
using Register10 = impl::TopKRegister<10>;
#endif

constexpr uint32_t kBlockSize = impl::TopKConfig::kBlockSize;
constexpr uint32_t kOccupancy = impl::TopKConfig::kOccupancy;
constexpr uint32_t kMaxTopK = impl::TopKConfig::kMaxTopK;
constexpr uint32_t kReg2MaxSeqLen = Register2::kMaxSeqLen;  // 8192
constexpr uint32_t kReg4MaxSeqLen = Register4::kMaxSeqLen;  // 16384

#ifdef USE_ROCM
// HIP reads the second __launch_bounds__ argument as waves per SIMD, CUDA as
// blocks per SM, so kOccupancy asks ROCm for 2 waves/SIMD -- below the 4 a
// 1024-thread block already forces. Do NOT translate kOccupancy into this:
// "kOccupancy blocks per CU" is 8 waves/SIMD, which caps the allocator at
// 512/8 = 64 VGPRs and spills, and a second resident block is unreachable with
// a grid of batch_size. wave64 is a literal because __AMDGCN_WAVEFRONT_SIZE__
// is gone in ROCm 7 and warpSize is not constexpr.
inline constexpr uint32_t kSimdsPerCu = 4;
inline constexpr uint32_t kWavefrontSize = 64;  // CDNA
inline constexpr uint32_t kWavesPerBlock = kBlockSize / kWavefrontSize;
inline constexpr uint32_t kMinWavesPerSimd = kWavesPerBlock / kSimdsPerCu;
static_assert(kMinWavesPerSimd > 0, "kBlockSize must cover at least one wave per SIMD");
#define TOPK_KERNEL __global__ __launch_bounds__(kBlockSize, kMinWavesPerSimd)
// topk_main_kernel is the exception: its grid is the batch, which for prefill is
// thousands of rows, so a second resident block per CU is reachable there and the
// streaming passes are memory-latency bound with one. Two blocks per CU caps the
// allocator at 64 VGPRs; the spill that costs measured cheaper than the idle CU
// half (16k-row prefill chunk at ~29k columns: 764 -> 555 us on MI355X).
#if SGL_TOPK_GFX950
#define TOPK_MAIN_KERNEL __global__ __launch_bounds__(kBlockSize, 2 * kMinWavesPerSimd)
#else
#define TOPK_MAIN_KERNEL TOPK_KERNEL
#endif
#else
// topk_small_batch_cluster_kernel shadows kOccupancy with its own template
// parameter and CLUSTER_TOPK_KERNEL relies on that, so leave the CUDA spelling.
#define TOPK_KERNEL __global__ __launch_bounds__(kBlockSize, kOccupancy)
#define TOPK_MAIN_KERNEL TOPK_KERNEL
#endif

// SGL_TOPK_TRIGGER_AT_ENTRY: the last paged kernel releases PDL dependents at entry (topk_transform_paged_v2).
template <bool kPDL>
SGL_DEVICE void topk_entry_trigger() {
#ifdef SGL_TOPK_TRIGGER_AT_ENTRY
  device::PDLTriggerSecondary<kPDL>();
#endif
}

/// Metadata tensor rows (each 8 B / 2 int32). Row 0 is the global plan result;
/// rows 1..N are the (batch_id, seq_len) of items routed to the cluster pool.
struct alignas(8) GlobalMetadata {
  uint32_t cluster_threshold;
  uint32_t num_cluster_items;  // N = number of items routed to the cluster pool
};
struct alignas(8) PlanItem {
  uint32_t batch_id;
  uint32_t seq_len;
};
static_assert(sizeof(GlobalMetadata) == 2 * sizeof(int32_t) && sizeof(PlanItem) == sizeof(GlobalMetadata));

struct PageTransform {
  const int32_t* __restrict__ page_table;
  uint32_t page_bits;
  int32_t* __restrict__ raw_out;  // the row's raw output, written in DUAL_OUTPUT only
  int32_t offset = 0;
  uint32_t pool_bits = 0;
  uint32_t tail_count = 0;
  uint32_t out_cols = 0;

  SGL_DEVICE int32_t page_to_indices(uint32_t i) const {
    const uint32_t mask = (1u << page_bits) - 1u;
    return (page_table[i >> page_bits] << page_bits) | (i & mask);
  }
  SGL_DEVICE int32_t kpool_token(uint32_t i) const {
    return page_table != nullptr ? page_to_indices(i) : static_cast<int32_t>(i) + offset;
  }
};

struct TopKPagedParams {
  const score_t* __restrict__ scores;
  const int32_t* __restrict__ seq_lens;
  const int32_t* __restrict__ page_table;
  int32_t* __restrict__ page_indices;
  int32_t* __restrict__ raw_indices;      // DUAL_OUTPUT only, nullptr otherwise
  const PlanItem* __restrict__ metadata;  // [0]=GlobalMetadata, [1+i]=PlanItem
  int64_t score_stride;
  int64_t page_table_stride;
  uint32_t topk;
  uint32_t page_bits;
  uint32_t static_cluster_floor;  // small-batch row cutoff and persistent-pool launch gate
  uint32_t batch_size;
  int64_t out_stride;
  const int32_t* __restrict__ token_seq_lens;
  const int32_t* __restrict__ out_offsets;
  uint32_t pool_bits;
  uint32_t out_cols;

  SGL_DEVICE const GlobalMetadata& global() const {
    return *reinterpret_cast<const GlobalMetadata*>(metadata);
  }
  SGL_DEVICE uint32_t cluster_threshold() const {
    return global().cluster_threshold;
  }
  SGL_DEVICE const PlanItem& item(uint32_t i) const {
    return metadata[1 + i];
  }
  SGL_DEVICE int32_t* get_output_ptr(uint32_t batch_id) const {
    return page_indices + batch_id * out_stride;
  }
  template <TopKMode kMode>
  SGL_DEVICE PageTransform get_transform(uint32_t batch_id) const {
    auto transform = PageTransform{
        page_table == nullptr ? nullptr : page_table + batch_id * page_table_stride,
        page_bits,
        raw_indices == nullptr ? nullptr : raw_indices + batch_id * static_cast<int64_t>(topk)};
    if constexpr (kMode == TopKMode::KPOOL) {
      const uint32_t pool_mask = (1u << pool_bits) - 1u;
      transform.offset = out_offsets == nullptr ? 0 : out_offsets[batch_id];
      transform.pool_bits = pool_bits;
      transform.tail_count =
          token_seq_lens == nullptr ? 0u : static_cast<uint32_t>(token_seq_lens[batch_id]) & pool_mask;
      transform.out_cols = out_cols;
    }
    return transform;
  }
  SGL_DEVICE TopKProblem problem(uint32_t batch_id, uint32_t seq_len) const {
    return TopKProblem{
        .in = scores + batch_id * score_stride,
        .out = page_indices + batch_id * out_stride,
        .topk = topk,
        .seq_len = seq_len,
    };
  }
  SGL_DEVICE TopKProblem problem(uint32_t batch_id) const {
    return this->problem(batch_id, static_cast<uint32_t>(seq_lens[batch_id]));
  }
};

struct TopKRaggedParams {
  score_t* __restrict__ scores;  // NOTE: may write
  const int32_t* __restrict__ seq_lens;
  const int32_t* __restrict__ row_starts;
  const int32_t* __restrict__ out_offsets;
  int32_t* __restrict__ topk_indices;
  int64_t score_stride;
  uint32_t topk;
};

template <typename F>
SGL_DEVICE void for_each_item(uint32_t topk, const F& f) {
  static_assert(kMaxTopK % kBlockSize == 0);
  constexpr uint32_t kNumElems = kMaxTopK / kBlockSize;
#pragma unroll
  for (uint32_t i = 0; i < kNumElems; ++i) {
    if (const auto tx = i * kBlockSize + threadIdx.x; tx < topk) {
      __builtin_assume(tx < kMaxTopK);
      f(tx, i);
    }
  }
}

template <typename F>
SGL_DEVICE void
kpool_expand(uint32_t num_pools, uint32_t topk, int32_t* out, const PageTransform& t, const F& selected) {
  const auto pool_bits = t.pool_bits;
  const uint32_t pool_mask = (1u << pool_bits) - 1u;
  const uint32_t history = min(num_pools, topk) << pool_bits;
  const uint32_t tail_end = history + t.tail_count;
  const uint32_t tail_base = num_pools << pool_bits;
  for (uint32_t col = threadIdx.x; col < t.out_cols; col += kBlockSize) {
    int32_t value = -1;
    if (col < history) {
      const int32_t pool_id = selected(col >> pool_bits);
      if (pool_id >= 0) value = t.kpool_token((static_cast<uint32_t>(pool_id) << pool_bits) | (col & pool_mask));
    } else if (col < tail_end) {
      value = t.kpool_token(tail_base + (col - history));
    }
    out[col] = value;
  }
}

template <bool kPDL, TopKMode kMode>
SGL_DEVICE void trivial_transform(const TopKProblem& problem, const PageTransform& transform) {
  device::PDLWaitPrimary<kPDL>();
  device::PDLTriggerSecondary<kPDL>();
  if constexpr (kMode == TopKMode::KPOOL) {
    return kpool_expand(
        problem.seq_len, problem.topk, problem.out, transform, [](uint32_t r) { return static_cast<int32_t>(r); });
  }
  for_each_item(problem.topk, [&](uint32_t tx, uint32_t) {
    if constexpr (kMode == TopKMode::INDICES) {
      problem.out[tx] = tx < problem.seq_len ? static_cast<int32_t>(tx) : -1;
    } else {
      problem.out[tx] = tx < problem.seq_len ? transform.page_to_indices(tx) : -1;
      if constexpr (kMode == TopKMode::DUAL_OUTPUT) {
        transform.raw_out[tx] = tx < problem.seq_len ? static_cast<int32_t>(tx) : -1;
      }
    }
  });
}

template <TopKMode kMode>
SGL_DEVICE void paged_transform(const TopKProblem& problem, int32_t* out, const PageTransform& transform) {
  static_assert(kMode != TopKMode::INDICES, "paged_transform requires page-table output");
  static_assert(kMaxTopK % kBlockSize == 0);
  if constexpr (kMode == TopKMode::KPOOL) {
    const auto staged = problem.out;
    return kpool_expand(problem.seq_len, problem.topk, out, transform, [staged](uint32_t r) { return staged[r]; });
  }
  constexpr uint32_t kNumElems = kMaxTopK / kBlockSize;
  int32_t indices[kNumElems];
  for_each_item(problem.topk, [&](uint32_t tx, uint32_t i) {
    // load into register at once
    indices[i] = problem.out[tx];
  });
  for_each_item(problem.topk, [&](uint32_t tx, uint32_t i) {
    // safe write to output
    out[tx] = indices[i] >= 0 ? transform.page_to_indices(indices[i]) : -1;
    if constexpr (kMode == TopKMode::DUAL_OUTPUT) transform.raw_out[tx] = indices[i];
  });
}

/// paged_transform of the slots this CTA staged (index >= 0); the slots still -1 belong
/// to another rank of the cluster, which writes them itself.
template <TopKMode kMode>
SGL_DEVICE void paged_transform_owned(const TopKProblem& problem, int32_t* out, const PageTransform& transform) {
  static_assert(kMode == TopKMode::PAGE_TABLE || kMode == TopKMode::DUAL_OUTPUT);
  constexpr uint32_t kNumElems = kMaxTopK / kBlockSize;
  int32_t indices[kNumElems];
  for_each_item(problem.topk, [&](uint32_t tx, uint32_t i) {
    // load into register at once
    indices[i] = problem.out[tx];
  });
  for_each_item(problem.topk, [&](uint32_t tx, uint32_t i) {
    if (indices[i] < 0) return;
    out[tx] = transform.page_to_indices(indices[i]);
    if constexpr (kMode == TopKMode::DUAL_OUTPUT) transform.raw_out[tx] = indices[i];
  });
}

using RaggedSmem = impl::MaxSmem<Register2::Smem, Register4::Smem, Streaming::Smem>;

/**
 * \brief Non-trivial (`seq_len > topk`) selection of the ragged window
 * `score[row_start : row_start + seq_len]`: writes each selected column plus
 * `offset` into `out`. The head mask is explained at `topk_ragged_kernel`.
 */
template <bool kPDL>
SGL_DEVICE void ragged_window_topk(
    score_t* score,
    const uint32_t row_start,
    const uint32_t seq_len,
    const uint32_t topk,
    int32_t* out,
    const int32_t offset,
    RaggedSmem* smem) {
  constexpr uint32_t kVecSize = impl::TopKStreaming::kVecSize;
  const auto rem = row_start % kVecSize;
  if (rem != 0) {
    // The mask has to land after the indexer has retired
    // Otherwise it may be accidentally overwritten by DG upstream
    device::PDLWaitPrimary<kPDL>();
    static_assert(kVecSize <= kBlockSize, "not enough threads ");
    if (const auto tx = threadIdx.x; tx < rem) {
      score[row_start - rem + tx] = static_cast<score_t>(impl::padding_value());
    }
  }
  using device::topk::broadcast;
  const auto problem = TopKProblem{
      .in = score + (row_start - rem),
      .out = out,
      .topk = topk,
      .seq_len = seq_len + rem,
      .bias = broadcast(offset - static_cast<int32_t>(rem)),
      .input_start = broadcast(rem),
  };
  if (problem.seq_len <= Register2::kMaxSeqLen) {
    Register2::forward<kPDL>(problem, smem);
  } else if (problem.seq_len <= Register4::kMaxSeqLen) {
    Register4::forward<kPDL>(problem, smem);
  } else {
    Streaming::forward<kPDL>(problem, smem);
  }
}

/**
 * \brief Ragged (prefill) top-k: select inside a per-row window, emit indices
 * rebased onto the flattened KV.
 *
 * Row `b` selects the top-k of `scores[b][ks : ks + seq_lens[b]]` (`ks =
 * row_starts[b]`) and writes `selected_position + out_offsets[b]`, `-1` padded.
 * No page table and no plan: the DeepGEMM contiguous-KV indexer emits columns
 * that are already absolute positions in the batch's flattened KV, so an add is
 * the whole transform. One block per row -- prefill has thousands of rows, so
 * the cluster path (which exists to split ONE row across blocks) is never worth
 * it here.
 *
 * The window start is an arbitrary token offset, so the 16-byte vectorized load
 * needs the row pointer rounded down to a 4-float boundary. The <= 3 elements
 * that pulls in are columns of a preceding request -- real finite scores that
 * would otherwise win the selection -- so they are masked in place first. That
 * write races with nothing and needs no barrier of its own:
 *   - one block owns the row, and a column of row `b` is read by no other row;
 *   - the score buffer is dead once the top-k has run;
 *   - every forward() below opens with its smem init and a `__syncthreads()`
 *     before it reads any score. That barrier both publishes the mask to
 *     whichever thread loads the head vector and keeps the compiler from
 *     hoisting those loads above the store -- store and loads reach the same row
 *     through two `__restrict__` pointers, which otherwise licenses exactly that
 *     reordering.
 * It must however land after the PDL wait, or the indexer overwrites it.
 */
template <bool kPDL>
TOPK_KERNEL void topk_ragged_kernel(const __grid_constant__ TopKRaggedParams params) {
  device::enable_smem_spilling();
  const auto bx = blockIdx.x;
  // issue all metadata prefetch ahead of time
  const auto seq_len = static_cast<uint32_t>(params.seq_lens[bx]);
  const auto offset = params.out_offsets[bx];
  const auto row_start = params.row_starts == nullptr ? 0u : params.row_starts[bx];
  const auto topk = params.topk;
  const auto out = params.topk_indices + bx * static_cast<int64_t>(topk);

  if (seq_len <= topk) {
    device::PDLWaitPrimary<kPDL>();
    for_each_item(topk, [&](uint32_t tx, uint32_t) {
      out[tx] = tx < seq_len ? static_cast<int32_t>(tx) + offset : -1;  // note: need offset
    });
    return;
  }

  __shared__ RaggedSmem smem;
  const auto score = params.scores + bx * params.score_stride;
  ragged_window_topk<kPDL>(score, row_start, seq_len, topk, out, offset, &smem);
  // PDL trigger secondary at the end the block typically has no use, so ignore it
}

struct TopKRaggedKpoolParams {
  score_t* __restrict__ scores;
  const int32_t* __restrict__ pool_lens;
  const int32_t* __restrict__ row_starts;
  const int32_t* __restrict__ token_seq_lens;
  const int32_t* __restrict__ page_table;
  const int32_t* __restrict__ page_table_row_index;
  const int32_t* __restrict__ out_offsets;
  int32_t* __restrict__ out;
  int64_t score_stride;
  int64_t page_table_stride;
  int64_t out_stride;
  uint32_t topk;
  uint32_t page_bits;
  uint32_t pool_bits;
  uint32_t out_cols;

  SGL_DEVICE PageTransform get_transform(uint32_t bx) const {
    const auto table_row = page_table_row_index == nullptr ? bx : static_cast<uint32_t>(page_table_row_index[bx]);
    const uint32_t pool_mask = (1u << pool_bits) - 1u;
    auto transform = PageTransform{
        page_table == nullptr ? nullptr : page_table + static_cast<int64_t>(table_row) * page_table_stride,
        page_bits,
        nullptr};
    transform.offset = out_offsets == nullptr ? 0 : out_offsets[bx];
    transform.pool_bits = pool_bits;
    transform.tail_count = token_seq_lens == nullptr ? 0u : static_cast<uint32_t>(token_seq_lens[bx]) & pool_mask;
    transform.out_cols = out_cols;
    return transform;
  }
};

// Writes `score` in place: the <= 3 columns ahead of an unaligned window are masked, as in topk_ragged_kernel.
template <bool kPDL, TopKMode kMode>
SGL_DEVICE void ragged_select_transform(
    score_t* score,
    const uint32_t row_start,
    const uint32_t seq_len,
    const uint32_t topk,
    int32_t* out,
    const PageTransform& transform,
    int32_t* s_topk_indices,
    RaggedSmem* smem) {
  auto problem = TopKProblem{
      .in = score + row_start,
      .out = out,
      .topk = topk,
      .seq_len = seq_len,
  };
  if (seq_len <= topk) {
    return trivial_transform<kPDL, kMode>(problem, transform);
  }

  ragged_window_topk<kPDL>(score, row_start, seq_len, topk, s_topk_indices, 0, smem);
  device::PDLTriggerSecondary<kPDL>();
  __syncthreads();
  problem.out = s_topk_indices;  // staged in smem first
  paged_transform<kMode>(problem, out, transform);
}

template <bool kPDL>
TOPK_KERNEL void topk_ragged_kpool_kernel(const __grid_constant__ TopKRaggedKpoolParams params) {
  device::enable_smem_spilling();
  __shared__ RaggedSmem smem;
  __shared__ int32_t s_topk_indices[kMaxTopK];
  const auto bx = blockIdx.x;
  ragged_select_transform<kPDL, TopKMode::KPOOL>(
      params.scores + bx * params.score_stride,
      params.row_starts == nullptr ? 0u : static_cast<uint32_t>(params.row_starts[bx]),
      static_cast<uint32_t>(params.pool_lens[bx]),
      params.topk,
      params.out + bx * params.out_stride,
      params.get_transform(bx),
      s_topk_indices,
      &smem);
}

/// Candidates for a distributed top-k merge (DSA decode context parallel): the
/// row's top-k as (fp32 score bits, global position) int32 pairs, where local
/// position l on rank `dcp_rank` is global position `l * dcp_size + dcp_rank`.
/// With `page_bits` b > 0, pages of 2^b tokens interleave across ranks instead.
struct TopKCandidatesParams {
  score_t* __restrict__ scores;  // NOTE: may write, as for the ragged layout
  const int32_t* __restrict__ seq_lens;
  const int32_t* __restrict__ row_starts;  // null => every window starts at 0
  int32_t* __restrict__ candidates;        // [rows, topk, 2]
  int64_t score_stride;
  uint32_t topk;
  int32_t dcp_size;
  int32_t dcp_rank;
  uint32_t static_cluster_floor;  // paged cluster variant only: longer rows split across a cluster
  int32_t page_bits;
  int32_t* overflow_rows;  // paged cluster variant only, nullable: counts rows redone past the tie buffer

  SGL_DEVICE int32_t global_position(int32_t local) const {
    const auto b = page_bits;
    return (((local >> b) * dcp_size + dcp_rank) << b) | (local & ((1 << b) - 1));
  }
};

/// One candidate of TopKCandidatesParams; a negative local index pads with (0, -1).
SGL_DEVICE int2 make_candidate(float score, int32_t idx, int32_t dcp_size, int32_t dcp_rank) {
  return idx >= 0 ? make_int2(__float_as_int(score), idx * dcp_size + dcp_rank) : make_int2(0, -1);
}

/**
 * \brief Ragged top-k emitting merge candidates (see TopKCandidatesParams).
 * \tparam kPDL whether to use PDL to synchronize with the indexer kernel
 *
 * The selection is `topk_ragged_kernel`'s (same window handling and tie order),
 * staged in shared memory; the epilogue then reads each selected score and
 * writes (score bits, global position), `(0, -1)` padded.
 */
template <bool kPDL>
SGL_DEVICE void
candidates_one_block(const TopKCandidatesParams& params, const uint32_t bx, RaggedSmem* smem, int32_t* s_topk_indices) {
  const auto seq_len = static_cast<uint32_t>(params.seq_lens[bx]);
  const auto row_start = params.row_starts == nullptr ? 0u : params.row_starts[bx];
  const auto topk = params.topk;
  const auto out = reinterpret_cast<int2*>(params.candidates) + bx * static_cast<int64_t>(topk);
  const auto score = params.scores + bx * params.score_stride;
  const auto emit = [&](uint32_t tx, int32_t idx) {
    out[tx] = idx >= 0 ? make_int2(__float_as_int(score_to_float(score[row_start + idx])), params.global_position(idx))
                       : make_int2(0, -1);
  };

  if (seq_len <= topk) {
    device::PDLWaitPrimary<kPDL>();
    device::PDLTriggerSecondary<kPDL>();
    for_each_item(topk, [&](uint32_t tx, uint32_t) { emit(tx, tx < seq_len ? static_cast<int32_t>(tx) : -1); });
    return;
  }

  ragged_window_topk<kPDL>(score, row_start, seq_len, topk, s_topk_indices, 0, smem);
  device::PDLTriggerSecondary<kPDL>();
  __syncthreads();
  for_each_item(topk, [&](uint32_t tx, uint32_t) { emit(tx, s_topk_indices[tx]); });
}

template <bool kPDL>
TOPK_KERNEL void topk_candidates_kernel(const __grid_constant__ TopKCandidatesParams params) {
  device::enable_smem_spilling();
  __shared__ RaggedSmem smem;
  __shared__ int32_t s_topk_indices[kMaxTopK];
  candidates_one_block<kPDL>(params, blockIdx.x, &smem, s_topk_indices);
}

// Packed DSA extend layout.

/**
 * \brief Parameters of the packed (DSA extend) layout.
 *
 * Same addressing as the ragged layout -- every row's window lives inside one
 * batch-global score buffer starting at `row_starts[i]` -- but the selected
 * columns are mapped through a page table before they are written out. Prefill
 * expands one request into many query-token rows, so several score rows share a
 * page-table row; `row_to_batch[i]` says which one.
 */
struct TopKPackedParams {
  // NOTE: may write. The head of the window is masked in place, see the kernel.
  score_t* __restrict__ scores;
  const int32_t* __restrict__ seq_lens;      // per-row window length
  const int32_t* __restrict__ row_starts;    // per-row score column offset
  const int32_t* __restrict__ row_to_batch;  // per-row page-table row; null => identity
  const int32_t* __restrict__ page_table;
  int32_t* __restrict__ page_indices;
  int64_t score_stride;
  int64_t page_table_stride;
  uint32_t topk;
  uint32_t page_bits;

  SGL_DEVICE PageTransform get_transform(uint32_t bx) const {
    const auto table_row = row_to_batch == nullptr ? bx : static_cast<uint32_t>(row_to_batch[bx]);
    return {page_table + static_cast<int64_t>(table_row) * page_table_stride, page_bits, nullptr};
  }
};

/**
 * \brief Top-k over packed rows, emitting page-table indices.
 * \tparam kPDL whether to use PDL to synchronize with the indexer kernel
 *
 * Dispatch mirrors `topk_ragged_kernel`: both are prefill kernels, so the level
 * is picked per row at runtime and only the register and streaming
 * implementations are instantiated (no plan, no cluster path).
 */
template <bool kPDL>
TOPK_KERNEL void topk_packed_kernel(const __grid_constant__ TopKPackedParams params) {
  device::enable_smem_spilling();
  __shared__ RaggedSmem smem;
  __shared__ int32_t s_topk_indices[kMaxTopK];
  const auto bx = blockIdx.x;
  ragged_select_transform<kPDL, TopKMode::PAGE_TABLE>(
      params.scores + bx * params.score_stride,
      static_cast<uint32_t>(params.row_starts[bx]),
      static_cast<uint32_t>(params.seq_lens[bx]),
      params.topk,
      params.page_indices + bx * static_cast<int64_t>(params.topk),
      params.get_transform(bx),
      s_topk_indices,
      &smem);
}

/**
 * \brief Main kernel for the short items and epilogue of long items.
 * \tparam kPDL whether to use PDL to synchronize with the cluster kernel (if any)
 * \tparam kLevel:
 * - Level 0: max_seq_len <= 8192           -> trivial + register<2>
 * - Level 1: max_seq_len <= 16384          -> trivial + register<4>
 * - Level 2: max_seq_len <= cluster_floor  -> trivial + register<4> + streaming
 * - Level 3: max_seq_len > cluster_floor   -> + epilogue process of cluster path
 */
template <bool kPDL, int kLevel, TopKMode kMode>
TOPK_MAIN_KERNEL void topk_main_kernel(const __grid_constant__ TopKPagedParams params) {
  device::enable_smem_spilling();
  topk_entry_trigger<kPDL>();
  constexpr bool kNeedStaging = kMode != TopKMode::INDICES;
  constexpr bool kHandleCluster = (kLevel == 3);
  // Only the cluster path consumes the cluster kernel's output, so only it waits
  // on that kernel (kPDLFinal). Every other path waits at most on the indexer
  // (kPDLEarly) and must not be held on an SM slot until the long-running
  // persistent pool retires -- that would serialize the short items behind it.
  constexpr bool kPDLEarly = kPDL && !kHandleCluster;
  constexpr bool kPDLFinal = kPDL && kHandleCluster;
  __shared__ impl::MaxSmem<Register2::Smem, Register4::Smem, LongStreaming::Smem> smem;
  __shared__ int32_t s_topk_indices[kMaxTopK];

#if SGL_TOPK_GFX950
  // Prefill rows are causal: lengths grow along the batch, and the longest
  // request often comes last. Blocks dispatch roughly in index order, so walk
  // the batch backwards to start the longest rows first (shorter tail).
  const auto bx = gridDim.x - 1 - blockIdx.x;
#else
  const auto bx = blockIdx.x;
#endif
  auto problem = params.problem(bx);
  if (problem.seq_len <= problem.topk) {
    return trivial_transform<kPDLEarly, kMode>(problem, params.get_transform<kMode>(bx));
  }
  if constexpr (kNeedStaging) {
    problem.out = s_topk_indices;  // write into stage buffer in smem first
  }

  // non-trivial path: dispatch based on level and seq_len
  if constexpr (kLevel == 0) {
    __builtin_assume(problem.seq_len <= kReg2MaxSeqLen);
    Register2::forward<kPDL>(problem, &smem);
  } else if constexpr (kLevel == 1) {
    __builtin_assume(problem.seq_len <= kReg4MaxSeqLen);
    Register4::forward<kPDL>(problem, &smem);  // max_seq_len <= 16384 guarantees seq <= 16384
  } else {
    const auto cluster_threshold = kHandleCluster ? params.cluster_threshold() : UINT_MAX;
    static_assert(kLevel == 2 || kLevel == 3, "we only support level = 0,1,2,3 now");
    if (problem.seq_len <= kReg4MaxSeqLen) {
      Register4::forward<kPDLEarly>(problem, &smem);
#if SGL_TOPK_GFX950
    } else if (problem.seq_len <= Register6::kMaxSeqLen && problem.seq_len <= cluster_threshold) {
      Register6::forward<kPDLEarly>(problem, &smem);
    } else if (problem.seq_len <= Register8::kMaxSeqLen && problem.seq_len <= cluster_threshold) {
      Register8::forward<kPDLEarly>(problem, &smem);
    } else if (problem.seq_len <= Register9::kMaxSeqLen && problem.seq_len <= cluster_threshold) {
      Register9::forward<kPDLEarly>(problem, &smem);
    } else if (problem.seq_len <= Register10::kMaxSeqLen && problem.seq_len <= cluster_threshold) {
      Register10::forward<kPDLEarly>(problem, &smem);
    } else if (problem.seq_len <= Register12::kMaxSeqLen && problem.seq_len <= cluster_threshold) {
      Register12::forward<kPDLEarly>(problem, &smem);
#endif
    } else if (problem.seq_len <= cluster_threshold) {
      LongStreaming::forward<kPDLEarly>(problem, &smem);
    } else [[unlikely]] {
      // Cluster path: the pool already selected into our output row; the only
      // work left is the epilogue, so this is the one path that waits for it.
      if constexpr (kNeedStaging) {
        device::PDLWaitPrimary<kPDLFinal>();
        problem.out = params.get_output_ptr(bx);  // in-place transform
        device::PDLTriggerSecondary<kPDL>();
        if constexpr (kMode == TopKMode::KPOOL) {
          for_each_item(problem.topk, [&](uint32_t tx, uint32_t) { s_topk_indices[tx] = problem.out[tx]; });
          __syncthreads();
          const auto out = problem.out;
          problem.out = s_topk_indices;
          return paged_transform<kMode>(problem, out, params.get_transform<kMode>(bx));
        }
        return paged_transform<kMode>(problem, problem.out, params.get_transform<kMode>(bx));
      } else {
        return device::PDLTriggerSecondary<kPDL>();
      }
    }
  }

  device::PDLTriggerSecondary<kPDL>();
  if constexpr (kNeedStaging) {
    __syncthreads();
    paged_transform<kMode>(problem, params.get_output_ptr(bx), params.get_transform<kMode>(bx));
  }
}

#if SUPPORT_CLUSTER

#ifndef SGL_TOPK_V2_MAX_C8_OCC2
#if SGL_ARCH_BLACKWELL_OR_GREATER
#define SGL_TOPK_V2_MAX_C8_OCC2 33  // NOTE: B200
#else
#define SGL_TOPK_V2_MAX_C8_OCC2 30  // NOTE: H200
#endif
#endif

#ifndef SGL_TOPK_V2_MAX_C16_OCC1
// Non-portable clusters require a positive device probe.
#define SGL_TOPK_V2_MAX_C16_OCC1 0
#endif

constexpr uint32_t kNumPersistentClusters = SGL_TOPK_V2_MAX_C8_OCC2;
constexpr uint32_t kMaxCluster16BatchSize = SGL_TOPK_V2_MAX_C16_OCC1;
constexpr uint32_t kClusterMaxBatch = 512;
/// The plan never routes a row of this many columns or fewer to the persistent pool.
constexpr uint32_t kPoolMinSeqLen = 32768;
#define CLUSTER_TOPK_KERNEL TOPK_KERNEL __cluster_dims__(1, kClusterSize, 1)

// Inlined on Blackwell, where calling the cold path puts per-item state on the stack; on Hopper
// inlining it lengthens the collect loops instead.
constexpr bool kPoolInlineCold = SGL_ARCH_BLACKWELL_OR_GREATER;

/// Persistent cluster kernel for the items the plan routed to the pool; topk_main_kernel handles the rest.
template <bool kPDL, uint32_t kClusterSize>
CLUSTER_TOPK_KERNEL void topk_persistent_cluster_kernel(const __grid_constant__ TopKPagedParams params) {
  device::enable_smem_spilling();
  // No topk_entry_trigger: topk_main_kernel<3>'s non-pool rows read the scores without a PDL wait of their own.
  using Cluster = impl::TopKCluster<kClusterSize>;
  __shared__ impl::MaxSmem<typename Cluster::Smem> smem;
  const auto bx = blockIdx.x;
  const auto num_cluster_items = params.global().num_cluster_items;
  Cluster::init(&smem);  // touches no input: overlaps the producer's tail
  device::PDLWaitPrimary<kPDL>();
  if (bx >= params.batch_size) return;
  device::PDLTriggerSecondary<kPDL>();
  // Last plan item first: the producer wrote the highest rows last, so they are the likeliest still in L2.
  // idx goes through redux.sync, whose result is a uniform register: it stays there across
  // forward instead of taking one of the kernel's 32 registers (or a stack slot).
  auto idx = device::warp::reduce_max(static_cast<int32_t>(num_cluster_items - 1 - bx));
#pragma unroll 1
  while (idx >= 0) {
    const auto it = params.item(idx);
    const auto problem = params.problem(it.batch_id, it.seq_len);
    Cluster::template forward</*kUsePDL=*/false, kPoolInlineCold>(problem, &smem);
    idx = device::warp::reduce_max(idx - static_cast<int32_t>(kNumPersistentClusters));
    if (idx >= 0) __syncthreads();
  }
}

template <bool kPDL, TopKMode kMode, uint32_t kClusterSize, uint32_t kOccupancy>
CLUSTER_TOPK_KERNEL void topk_small_batch_cluster_kernel(const __grid_constant__ TopKPagedParams params) {
  topk_entry_trigger<kPDL>();
  constexpr bool kNeedStaging = kMode != TopKMode::INDICES;
  const auto bx = blockIdx.x;
  const auto by = blockIdx.y;
  auto problem = params.problem(bx);
  // The kMaxTopK buffer is dynamic smem: shared memory over 48 KB per block must be dynamic (CUDA Programming Guide);
  // enable_smem_spilling() is omitted, because the PTX ISA forbids it in kernels that use dynamic smem.
  extern __shared__ __align__(16) int32_t s_topk_dyn[];
  int32_t* const s_topk_indices = s_topk_dyn;
  using Cluster = impl::TopKCluster<kClusterSize>;
  __shared__ impl::MaxSmem<Register4::Smem, Streaming::Smem, typename Cluster::Smem> smem;

  // randomly elect one worker rank to avoid workload imbalance
  const auto worker_rank = bx % kClusterSize;
  if (problem.seq_len <= problem.topk) {
    if (by != worker_rank) return;
    return trivial_transform<kPDL, kMode>(problem, params.get_transform<kMode>(bx));
  }

  if constexpr (kNeedStaging) {
    problem.out = s_topk_indices;  // write into stage buffer in smem first
  }
  // for small batch, we will fuse in the cluster case
  if (problem.seq_len <= kReg4MaxSeqLen) {
    if (by != worker_rank) return;
    Register4::forward<kPDL>(problem, &smem);
  } else if (problem.seq_len <= params.static_cluster_floor) {
    if (by != worker_rank) return;
    Streaming::forward<kPDL>(problem, &smem);
  } else {
    // Where each rank's selected slots go. INDICES: straight to the output. PAGE_TABLE /
    // DUAL_OUTPUT: the rank's own buffer, transformed by the rank itself, so the row ends without
    // a cluster barrier (every DSMEM write a rank receives is awaited by its own mbarriers).
    // KPOOL: rank 0's buffer, which expands the whole row after a cluster barrier.
    constexpr bool kOwnTransform = kMode == TopKMode::PAGE_TABLE || kMode == TopKMode::DUAL_OUTPUT;
    auto cluster = cooperative_groups::this_cluster();
    if constexpr (kOwnTransform) {
      for_each_item(problem.topk, [&](uint32_t tx, uint32_t) { s_topk_indices[tx] = -1; });
    } else if constexpr (kNeedStaging) {
      problem.out = cluster.map_shared_rank(s_topk_indices, 0);
    }
    Cluster::init(&smem);
    Cluster::forward<kPDL>(problem, &smem);
    device::PDLTriggerSecondary<kPDL>();
    if constexpr (kOwnTransform) {
      __syncthreads();
      return paged_transform_owned<kMode>(problem, params.get_output_ptr(bx), params.get_transform<kMode>(bx));
    } else if constexpr (kNeedStaging) {
      cluster.sync();
      if (by != 0) return;
      problem.out = s_topk_indices;
      return paged_transform<kMode>(problem, params.get_output_ptr(bx), params.get_transform<kMode>(bx));
    } else {
      return;
    }
  }

  device::PDLTriggerSecondary<kPDL>();
  if constexpr (kNeedStaging) {
    __syncthreads();
    paged_transform<kMode>(problem, params.get_output_ptr(bx), params.get_transform<kMode>(bx));
  }
}

// NOTE(nvpohanh): DCP-only. Splits a long local row of the per-rank candidate top-k (input of dcp_topk_merge) over
// a cluster: a DCP decode batch has too few rows to fill the GPU.
template <bool kPDL, uint32_t kClusterSize>
CLUSTER_TOPK_KERNEL void
topk_candidates_cluster_kernel(const __grid_constant__ TopKCandidatesParams params, const uint32_t cluster_floor) {
  // The kMaxTopK buffer is dynamic smem: shared memory over 48 KB per block must be dynamic (CUDA Programming Guide);
  // enable_smem_spilling() is omitted, because the PTX ISA forbids it in kernels that use dynamic smem.
  extern __shared__ __align__(16) int32_t s_topk_dyn[];
  int32_t* const s_topk_indices = s_topk_dyn;
  using Cluster = impl::TopKCluster<kClusterSize>;
  __shared__ impl::MaxSmem<RaggedSmem, typename Cluster::Smem> smem;

  const auto bx = blockIdx.x;
  const auto seq_len = static_cast<uint32_t>(params.seq_lens[bx]);
  const auto topk = params.topk;
  // Mode 2's cluster tie keys hold a 20-bit row index, so longer rows take one block.
  constexpr uint32_t kMaxClusterLen = impl::kDeterministic ? 1u << impl::kDeterministicIdxBits : UINT32_MAX;
  if (seq_len <= cluster_floor || seq_len <= topk || seq_len > kMaxClusterLen) {
    if (blockIdx.y != bx % kClusterSize) return;
    return candidates_one_block<kPDL>(params, bx, reinterpret_cast<RaggedSmem*>(&smem), s_topk_indices);
  }

  // Every slot is selected by exactly one rank, which stages it in its own buffer
  // and emits its candidate, so the row ends without a cluster barrier.
  for_each_item(topk, [&](uint32_t tx, uint32_t) { s_topk_indices[tx] = -1; });
  const auto score = params.scores + bx * params.score_stride;
  const auto problem = TopKProblem{.in = score, .out = s_topk_indices, .topk = topk, .seq_len = seq_len};
  Cluster::init(&smem);
  Cluster::template forward<kPDL>(problem, &smem);
  device::PDLTriggerSecondary<kPDL>();
  __syncthreads();
  const auto out = reinterpret_cast<int2*>(params.candidates) + bx * static_cast<int64_t>(topk);
  for_each_item(topk, [&](uint32_t tx, uint32_t) {
    if (const auto idx = s_topk_indices[tx]; idx >= 0) {
      out[tx] = make_candidate(score_to_float(score[idx]), idx, params.dcp_size, params.dcp_rank);
    }
  });
}

// --- Plan: choose cluster_threshold from the seq_len distribution -----------
__global__ __launch_bounds__(kBlockSize, 1) void topk_plan_cluster(
    const uint32_t* __restrict__ seq_lens,
    PlanItem* __restrict__ metadata,  // [0]=GlobalMetadata, [1+i]=PlanItem
    const uint32_t batch_size,
    const int32_t static_cluster_threshold) {
  // Candidate (threshold T_j, cap_j) pairs, T strictly increasing. The plan lowers
  // cluster_threshold to T_j while #(items with seq_len > T_j) <= cap_j, so cap_j
  // bounds how many long items go to the persistent pool. The pool runs N items in
  // ceil(N / kNumPersistentClusters) waves; the longer the seq the more waves pay
  // off (streaming a single block over a long item is very slow), so cap_j is the
  // measured cluster-vs-streaming crossover and GROWS with T. (Plan is tunable.)
  constexpr uint32_t kNotCandidate = UINT32_MAX;
  struct Pair {
    uint32_t threshold;
    uint32_t max_batch_size;
    uint32_t max_wave_batch_size = kNotCandidate;
  };
#if SGL_ARCH_BLACKWELL_OR_GREATER
  constexpr uint32_t N = kNumPersistentClusters;
  constexpr bool kWavePolicy = N > 0;
  constexpr Pair kCandidates[] = {
      // Tuned on B300 (second column) and B200 (third) with the exact paths. The third-column
      // caps are in pool waves of N clusters: one wave, just past one, 1.5 and 2 waves, then 4.
      // The kReg4MaxSeqLen row is never chosen; it counts the rows that stream.
      {kReg4MaxSeqLen, kNotCandidate, kNotCandidate},
      {kPoolMinSeqLen, kNotCandidate, N - 1},
      {49152, kNotCandidate, N + 1},
      {65535, kNotCandidate, (3 * N - 3) / 2},
      {90112, kNotCandidate, 2 * N - 2},
      {122880, 48},
      {163840, 66, 2 * N},
      {229376, 99, 4 * N - 4},
  };
#else  // tuned on H200
  constexpr bool kWavePolicy = false;
  constexpr Pair kCandidates[] = {
      {65536, 30},
      {98304, 45},
      {131072, 60},
      {196608, 80},
      {262144, 112},
      {393216, 128},
  };
#endif
  constexpr uint32_t kNumCandidates = std::size(kCandidates);
  // The window starts at 64 rows: measured on B200, B300 (33 clusters) and GB300 (36).
  constexpr uint32_t kWaveMinBatch = 64;
  constexpr uint32_t kWaveMaxBatch = 4 * kNumPersistentClusters - 4;
  // Rows before kFirstDefault only feed the wave policy.
  constexpr uint32_t kFirstDefault = [](const auto& candidates) {
    uint32_t j = 0;
    while (candidates[j].max_batch_size == kNotCandidate)
      ++j;
    return j;
  }(kCandidates);
  static_assert(!kWavePolicy || kCandidates[0].threshold == kReg4MaxSeqLen);

  __shared__ uint32_t s_counts[kNumCandidates];
  __shared__ uint32_t s_threshold;
  __shared__ uint32_t s_count;

  const auto tx = threadIdx.x;

  if (static_cluster_threshold >= 0) {
    if (tx == 0) {
      s_threshold = static_cluster_threshold;
      s_count = UINT32_MAX;
    }
  } else {
    const bool use_wave = kWavePolicy && batch_size >= kWaveMinBatch && batch_size <= kWaveMaxBatch;
    const uint32_t first = use_wave ? 0 : kFirstDefault;
    if (tx < kNumCandidates) s_counts[tx] = 0;
    __syncthreads();
    for (uint32_t i = tx; i < batch_size; i += kBlockSize) {
      const uint32_t seq_len = seq_lens[i];
      uint32_t count = 0;
#pragma unroll
      for (uint32_t j = 0; j < kNumCandidates; ++j) {
        count += (j >= first && seq_len > kCandidates[j].threshold ? 1 : 0);
      }
      if (count > 0) atomicAdd(&s_counts[first + count - 1], 1);
    }
    __syncthreads();
    if (tx == 0) {
#if SGL_ARCH_BLACKWELL_OR_GREATER
      // More long rows than even the largest candidate admits: nothing goes to the pool.
      uint32_t chosen = UINT32_MAX;
#else
      uint32_t chosen = kCandidates[kNumCandidates - 1].threshold;
#endif
      uint32_t accum = 0, chosen_count = 0, wave_chosen = UINT32_MAX, wave_admitted = 0;
      bool fits = true, wave_fits = use_wave;
#pragma unroll
      for (uint32_t i = 0; i < kNumCandidates; ++i) {
        const auto j = kNumCandidates - 1 - i;
        if (j < first) break;
        const auto& c = kCandidates[j];
        accum += s_counts[j];  // # items with seq_len > kCandidates[j].threshold
        fits = fits && accum <= c.max_batch_size;
        wave_fits = wave_fits && accum <= c.max_wave_batch_size;
        if (j == kNumCandidates - 1) chosen_count = accum;  // rows past the Hopper fallback threshold
        if (fits && c.max_batch_size != kNotCandidate) {
          chosen = c.threshold;
          chosen_count = accum;
        }
        if (wave_fits && c.max_wave_batch_size != kNotCandidate) {
          wave_chosen = c.threshold;
          wave_admitted = accum;
        }
      }
      // Measured on B200: pooling the medium rows only the wave column admits is a loss while
      // any row wider than kReg4MaxSeqLen still streams (accum counts them all). At the default
      // thresholds its caps only admit more long rows, a win whatever streams beside them; the
      // smaller threshold keeps a default admission its walk passed over.
      if (use_wave && (wave_chosen >= kCandidates[kFirstDefault].threshold || wave_admitted == accum) &&
          wave_chosen < chosen) {
        chosen = wave_chosen;
        chosen_count = wave_admitted;
      }
      s_threshold = chosen;
      // No row past the chosen threshold: an empty pool, without the scans.
      s_count = chosen == UINT32_MAX || chosen_count == 0 ? 0 : UINT32_MAX;
    }
  }
  __syncthreads();

  const auto cluster_threshold = max(s_threshold, kPoolMinSeqLen);
  auto* g = reinterpret_cast<GlobalMetadata*>(metadata);
  if (s_count == 0) {
    if (tx == 0) *g = {.cluster_threshold = cluster_threshold, .num_cluster_items = 0};
    return;
  }

  // Compact items with seq_len > threshold into metadata[1..N], in batch order within the long and
  // the medium rows: the order decides which cluster runs which row, and so which rows share SMs,
  // so it comes from ballots and scans of the warp counts, not from a shared counter.
  static_assert(kClusterMaxBatch <= kBlockSize && kBlockSize == device::kWarpThreads * device::kWarpThreads);
  __shared__ uint32_t s_warp_offset[device::kWarpThreads];
  __shared__ uint32_t s_warp_offset_long[device::kWarpThreads];
  __shared__ uint32_t s_count_long;
  const uint32_t lane = tx % device::kWarpThreads, warp = tx / device::kWarpThreads;
  const uint32_t seq_len = tx < batch_size ? seq_lens[tx] : 0;
  assert(static_cast<int32_t>(seq_len) >= 0 && "negative seq_len detected");
  const bool pooled = seq_len > cluster_threshold;
  // Rows the default table admits, beside the medium rows only the wave column adds.
  const bool is_long = pooled && seq_len > kCandidates[kFirstDefault].threshold;
  const uint32_t ballot = __ballot_sync(device::warp::kFullMask, pooled && !is_long);
  const uint32_t ballot_long = __ballot_sync(device::warp::kFullMask, is_long);
  if (lane == 0) {
    s_warp_offset[warp] = __popc(ballot);
    s_warp_offset_long[warp] = __popc(ballot_long);
  }
  __syncthreads();
  if (warp == 0) {
    const uint32_t count = s_warp_offset[lane], count_long = s_warp_offset_long[lane];
    // One scan for both: a warp count is at most 32, so either sum fits in 16 bits.
    const uint32_t inclusive_both = device::warp::inclusive_sum(count | count_long << 16, lane);
    const uint32_t inclusive = inclusive_both & 0xffffu, inclusive_long = inclusive_both >> 16;
    s_warp_offset[lane] = inclusive - count;
    s_warp_offset_long[lane] = inclusive_long - count_long;
    if (lane == device::kWarpThreads - 1) {
      s_count = inclusive + inclusive_long;
      s_count_long = inclusive_long;
    }
  }
  __syncthreads();
  if (pooled) {
    const uint32_t below = (1u << lane) - 1;
    const uint32_t rank = s_warp_offset[warp] + __popc(ballot & below);
    const uint32_t rank_long = s_warp_offset_long[warp] + __popc(ballot_long & below);
    const uint32_t num_items = s_count, num_long = s_count_long;
    uint32_t pos = rank + rank_long;
    if (kNumPersistentClusters > 0 && num_items > kNumPersistentClusters) {
      // Cluster c runs items num_items-1-c, num_items-1-c-kNumPersistentClusters, ..., so items
      // [first_light, kNumPersistentClusters) run on the clusters with one item fewer. The long rows
      // take the last of them, the lowest such clusters; the medium rows fill the extra wave.
      const uint32_t first_light = (num_items - 1) % kNumPersistentClusters + 1;
      const uint32_t light_tail = kNumPersistentClusters - min(num_long, kNumPersistentClusters);
      const uint32_t first_long = min(max(first_light, light_tail), num_items - num_long);
      pos = is_long ? first_long + rank_long : rank + (rank < first_long ? 0 : num_long);
    }
    metadata[1 + pos] = {tx, seq_len};
  }
  if (tx == 0) *g = {.cluster_threshold = cluster_threshold, .num_cluster_items = s_count};
}

/**
 * \brief Candidates (see TopKCandidatesParams) for a few long rows starting at column 0:
 * rows longer than `static_cluster_floor` are split across the cluster, the rest run one block.
 * \tparam kBits the cluster pass's coarse bin width (10 / 11 / 12)
 */
template <bool kPDL, uint32_t kClusterSize, uint32_t kOccupancy, uint32_t kBits = 10>
CLUSTER_TOPK_KERNEL void topk_paged_candidates_cluster_kernel(const __grid_constant__ TopKCandidatesParams params) {
  device::enable_smem_spilling();
  const auto bx = blockIdx.x;
  const auto by = blockIdx.y;
  __shared__ int32_t s_topk_indices[kMaxTopK];
  using ClusterN = impl::TopKClusterCoarse<kClusterSize, kBits>;
  __shared__ impl::MaxSmem<Register4::Smem, Streaming::Smem, typename ClusterN::Smem> smem;

  const auto seq_len = static_cast<uint32_t>(params.seq_lens[bx]);
  const auto topk = params.topk;
  const auto out = reinterpret_cast<int2*>(params.candidates) + bx * static_cast<int64_t>(topk);
  const score_t* score = params.scores + bx * params.score_stride;
  const auto emit = [&](uint32_t tx, int32_t idx) {
    out[tx] = idx >= 0 ? make_int2(__float_as_int(score_to_float(score[idx])), params.global_position(idx))
                       : make_int2(0, -1);
  };
  auto problem = TopKProblem{.in = score, .out = s_topk_indices, .topk = topk, .seq_len = seq_len};
  // randomly elect one worker rank to avoid workload imbalance
  const auto worker_rank = bx % kClusterSize;
  if (seq_len <= topk) {
    if (by != worker_rank) return;
    device::PDLWaitPrimary<kPDL>();
    device::PDLTriggerSecondary<kPDL>();
    for_each_item(topk, [&](uint32_t tx, uint32_t) { emit(tx, tx < seq_len ? static_cast<int32_t>(tx) : -1); });
    return;
  }
  if (seq_len <= params.static_cluster_floor) {
    if (by != worker_rank) return;
    if (seq_len <= kReg4MaxSeqLen) {
      Register4::forward<kPDL>(problem, &smem);
    } else {
      Streaming::forward<kPDL>(problem, &smem);
    }
    device::PDLTriggerSecondary<kPDL>();
    __syncthreads();
  } else {
    auto cluster = cooperative_groups::this_cluster();
    problem.out = cluster.map_shared_rank(s_topk_indices, 0);
    ClusterN::template forward<kPDL>(problem, &smem);
    device::PDLTriggerSecondary<kPDL>();
    cluster.sync();
    if (by != 0) return;
    // The merge needs this rank's exact top-k: past kMaxNumTie the cluster path truncated the
    // threshold bin (rank 0's count_eq), so redo the row with the exact streaming path.
    const auto bin_count = reinterpret_cast<typename ClusterN::Smem*>(&smem)->count_eq;
    __syncthreads();
    if (bin_count > impl::TopKConfig::kMaxNumTie) {
      if (threadIdx.x == 0 && params.overflow_rows != nullptr) atomicAdd(params.overflow_rows, 1);
      problem.out = s_topk_indices;
      Streaming::template forward<false>(problem, &smem);
    }
    __syncthreads();
  }
  for_each_item(topk, [&](uint32_t tx, uint32_t) { emit(tx, s_topk_indices[tx]); });
}

#endif  // SUPPORT_CLUSTER

#if defined(USE_ROCM) || !SUPPORT_CLUSTER || (SGL_TOPK_V2_MAX_C8_OCC2 == 0 && SGL_TOPK_V2_MAX_C16_OCC1 == 0)
#define SGL_TOPK_ENABLE_SPLIT 1
#else
#define SGL_TOPK_ENABLE_SPLIT 0
#endif

#if SGL_TOPK_ENABLE_SPLIT
// Split path (ROCm & non-cluster CUDA such as SM80/SM89/SM120): no clusters/DSMEM, so a row spans blocks over two
// launches with the kernel boundary as the barrier: hist accumulates chunk histograms in global memory, select appends
// candidates, and the last block resolves ties.

constexpr uint32_t kSplitMax = 32;  ///< most blocks one row may take
constexpr uint32_t kSplitMin = 4;   ///< fewest that pays for the second launch

/// gfx950: columns one block of a split row should scan: the split grows with the
/// longest row until each rank holds about this many, and stops there, since
/// past it the cross-block epilogue costs more than the shorter scan buys back.
constexpr uint32_t kSplitChunk = 40960;

/// Other ROCm targets: blocks a launch may spread its rows over: the cross-block
/// cost grows with rows * split, while the scan it buys back only shrinks as L / split.
constexpr uint32_t kSplitBlocks = 64;

/// Shortest row worth splitting: the second launch and the once-per-row
/// epilogue have to be covered. Measured on MI355X (gfx950) at 30-48 rows x
/// 25k-670k columns (DeepSeek-V4 decode indexer): rows above 48k are better split
/// than left whole on rank 0, where they would set the launch's critical path.
/// Other targets keep a floor that tracks the batch.
inline constexpr uint32_t split_floor(uint32_t batch_size, bool gfx950 = false) {
  if (gfx950) return batch_size <= 8 ? 40960 : 49152;
  return batch_size <= 8 ? 40960 : batch_size <= 16 ? 49152 : batch_size <= 32 ? 65536 : 114688;
}

/// A cache line each: rows reserve their output slots with atomics on these,
/// and packing four rows into one line makes those atomics serialize across
/// rows that have nothing to do with each other.
struct alignas(128) SplitCounters {
  uint32_t count_gt;
  uint32_t count_eq;
  uint32_t arrive;
  uint32_t tie_nonzero;
};

/// Longest column count one block of the uniform split may be left with: past
/// it the longest row's blocks set the launch's critical path while the shorter
/// rows' blocks idle, and the per-row split (split_assign) is faster. Measured on
/// MI355X at 30-48 rows: uniform wins up to ~56k columns a block (rows of 160k-280k),
/// per-row wins from ~80k (rows of 560k-670k: 42 -> 35 us, 37 -> 29 us).
constexpr uint32_t kSplitPerRowChunk = 65536;

struct SplitWorkspace {
  uint32_t* __restrict__ hist;        ///< [rows][kHistSize], accumulated across chunks
  SplitCounters* __restrict__ ctr;    ///< [rows]
  impl::TieValue* __restrict__ ties;  ///< [rows][kMaxNumTie]
  uint32_t split;                     ///< uniform split over a {rows, split} grid; 0 = per-row split over a flat grid
  uint32_t floor;                     ///< same value the host dispatched on
};

/// One block's share of a split grid. split 0: idle; 1: the row runs whole.
struct SplitSlot {
  uint32_t row, rank, split;
};

/// Uniform split: every row above the floor takes all `split` blocks of its
/// grid column; shorter rows run whole on rank 0.
///
/// Per-row split: rows are not equally long (a decode batch mixes 25k- and
/// 670k-column rows), so one split for every row leaves the longest row's
/// blocks on the critical path. Every row gets one block, and the rest of the
/// flat grid goes to the rows above the floor in proportion to their length,
/// capped at kSplitMax and at kSplitChunk columns a block. Both split kernels
/// derive the same assignment from seq_lens; the host only sizes the grid.
/// One wavefront does it, so the host keeps batch_size <= its width.
/// Two instantiations, so the uniform kernels carry none of the per-row code.
template <bool kPerRow>
SGL_DEVICE SplitSlot split_assign(const TopKPagedParams& params, const SplitWorkspace& ws) {
  if constexpr (!kPerRow) {
    const uint32_t row = blockIdx.x, rank = blockIdx.y;
    const auto len = static_cast<uint32_t>(params.seq_lens[row]);
    return {row, rank, len > ws.floor ? ws.split : (rank == 0 ? 1u : 0u)};
  }
#ifdef USE_ROCM
  __shared__ SplitSlot s_slot;
  constexpr uint32_t kWave = device::warp::kFullWidth;
  const auto tx = threadIdx.x;
  if (tx < kWave) {
    const uint32_t rows = params.batch_size;
    const bool active = tx < rows;
    const uint32_t len = active ? static_cast<uint32_t>(params.seq_lens[tx]) : 0u;
    const bool big = len > ws.floor;
    const uint32_t big_len = device::warp::reduce_sum<kWave>(big ? len : 0u);
    const uint32_t spare = gridDim.x > rows ? gridDim.x - rows : 0u;
    uint32_t split = active ? 1u : 0u;
    if (big) {
      const auto extra = static_cast<uint32_t>(static_cast<uint64_t>(len) * spare / big_len);
      const uint32_t by_len = (len + kSplitChunk - 1) / kSplitChunk;
      split = min(min(1u + extra, kSplitMax), by_len);  // by_len >= 2: len > floor >= kSplitChunk
    }
    // Rank-major order: every row's rank 0 first, then every rank 1, ... so a
    // long row's blocks spread over the whole dispatch order instead of a run.
    const uint32_t b = blockIdx.x;
    const uint64_t below = (tx == 0) ? 0ull : (~0ull >> (64 - tx));
    SplitSlot slot{0u, 0u, 0u};
    uint32_t base = 0;
    for (uint32_t r = 0; r < kSplitMax; ++r) {
      const uint64_t m = __ballot(split > r);
      const auto n = static_cast<uint32_t>(__popcll(m));
      if (n == 0) break;
      if (b < base + n) {
        const uint32_t k = b - base;
        const uint64_t hit = __ballot(split > r && static_cast<uint32_t>(__popcll(m & below)) == k);
        const auto row = static_cast<uint32_t>(__ffsll(static_cast<long long>(hit)) - 1);
        slot = SplitSlot{row, r, static_cast<uint32_t>(__shfl(split, row))};
        break;
      }
      base += n;
    }
    if (tx == 0) s_slot = slot;
  }
  __syncthreads();
  return s_slot;
#else
  static_assert(!kPerRow);
#endif
}

/// 12 histogram bits, the width TopKStreaming uses: a 10-bit threshold bin overflows
/// kMaxNumTie far more often, and each overflowing row costs the epilogue a
/// refine_ties rescan of the whole row in one block.
struct TopKSplit : impl::TopKRadixBase<12> {
  using Base = impl::TopKRadixBase<12>;
  static_assert(kHistSize % kBlockSize == 0, "the histogram is transferred kHistItems bins per thread");
  /// Bins per thread, in the contiguous tx * kHistItems layout the base uses.
  static constexpr uint32_t kHistItems = kHistSize / kBlockSize;
  static constexpr uint32_t kWarp = kBlockSize / impl::TopKConfig::kNumWarps;

  struct Smem : Base::Smem {
    uint32_t base_gt, base_eq, total_gt, total_eq, is_last, local_bin;
    int32_t staged[kMaxTopK];
  };

  struct Chunk {
    uint32_t start, len;
  };

  /// This rank's slice. Chunk starts are rounded up to a whole wavefront of
  /// vector loads so that for_each_input's 16-byte path stays aligned on every
  /// rank, not just the first.
  SGL_DEVICE static Chunk chunk_of(uint32_t seq_len, uint32_t rank, uint32_t split) {
    constexpr uint32_t kAlign = kWarp * kVecSize;
    const uint32_t per = (seq_len + split - 1) / split;
    const uint32_t size = ((per + kAlign - 1) / kAlign) * kAlign;
    const uint32_t start = min(rank * size, seq_len);
    return {start, min(start + size, seq_len) - start};
  }

  SGL_DEVICE static void
  histogram_chunk(const TopKProblem& problem, Chunk chunk, uint32_t* __restrict__ row_hist, Smem* smem) {
    const auto tx = threadIdx.x;
    init_histogram(smem->histogram, tx);
#if SGL_TOPK_GFX950
    if (tx == 0) smem->local_bin = 0;  // stays 0 (flush every bin) for a chunk shorter than topk
#endif
    __syncthreads();
    for_each_input(problem.in + chunk.start, chunk.len, [&](float val, uint32_t) {
      atomicAdd(&smem->histogram[impl::extract_coarse_bin<kHistBits>(val)], 1);
    });
    __syncthreads();
#if SGL_TOPK_GFX950
    // The chunk's own topk-th largest is a lower bound on the row's, so the row's
    // threshold bin is at or above this chunk's. Bins below it are dropped: the
    // select pass counts from the top against the flushed total (find_threshold
    // <true>), so only the bins at and above the row's threshold bin must be exact.
    // A chunk of at least topk scores flushes at least topk, so the total does too.
    find_threshold(problem.topk, chunk.len, smem, [&](uint32_t bin) { smem->local_bin = bin; });
    const auto local_bin = smem->local_bin;
    // One atomic per kept bin per rank, so `split` of them per address at worst.
#pragma unroll
    for (uint32_t i = 0; i < kHistItems; ++i) {
      const auto bin = tx * kHistItems + i;
      const auto n = smem->histogram[bin];
      if (bin >= local_bin && n != 0) atomicAdd(&row_hist[bin], n);
    }
#else
    // One atomic per bin per rank, so `split` of them per address at worst.
#pragma unroll
    for (uint32_t i = 0; i < kHistItems; ++i) {
      const auto bin = tx * kHistItems + i;
      if (const auto n = smem->histogram[bin]; n != 0) atomicAdd(&row_hist[bin], n);
    }
#endif
  }

  /// Hand a row's histogram back zeroed, so the next launch needs no reset.
  SGL_DEVICE static void clear_row(uint32_t* __restrict__ row_hist) {
#pragma unroll
    for (uint32_t i = 0; i < kHistItems; ++i)
      row_hist[threadIdx.x * kHistItems + i] = 0;
  }

  /// Scan this rank's chunk and append what clears the threshold. Staged in LDS
  /// and committed with one global atomic per block: the threshold bin is
  /// unbounded, and per-candidate global atomics serialize on one address.
  SGL_DEVICE static void select_chunk(
      const TopKProblem& problem,
      Chunk chunk,
      const uint32_t* __restrict__ row_hist,
      SplitCounters* __restrict__ ctr,
      impl::TieValue* __restrict__ ties,
      Smem* smem) {
    const auto tx = threadIdx.x;
#pragma unroll
    for (uint32_t i = 0; i < kHistItems; ++i) {
      const auto bin = tx * kHistItems + i;
      smem->histogram[bin] = row_hist[bin];
    }
    if (tx == 0) {
      smem->count_eq = 0;
      smem->count_gt = 0;
      smem->v_hi = impl::padding_value();
      smem->v_lo = impl::padding_value();
    }
    __syncthreads();
#if SGL_TOPK_GFX950
    // The full row's histogram, counted from the top against its own total (the
    // ranks dropped their bins below their chunk's threshold), so every rank picks
    // the same bin and the appends below agree on what "above" means.
    find_threshold<true>(problem.topk, 0u, smem, [&](uint32_t threshold_bin) {
#else
    // The full row's histogram and the full row's seq_len, so every rank picks
    // the same bin and the appends below agree on what "above" means.
    find_threshold(problem.topk, problem.seq_len, smem, [&](uint32_t threshold_bin) {
#endif
      const auto [v_lo, v_hi] = impl::coarse_bin_bounds<kHistBits>(threshold_bin);
      smem->v_hi = v_hi;
      smem->v_lo = v_lo;
    });

    const auto topk = problem.topk;
    const auto v_hi = smem->v_hi;
    const auto v_lo = smem->v_lo;
    const bool zero_bin = impl::kExact && zero_bin_shortcut(v_lo);
    if (zero_bin && tx == 0) smem->tie_nonzero = 0;
    __syncthreads();

    for_each_input(problem.in + chunk.start, chunk.len, [&](float val, uint32_t local) {
      const auto idx = chunk.start + local;
      if (val >= v_hi) {
        const auto pos = atomicAdd(&smem->count_gt, 1u);
        // The whole row has fewer than topk of these, so this rank has too.
        if (pos < topk) [[likely]]
          smem->staged[pos] = static_cast<int32_t>(idx);
      } else if (val >= v_lo) {
        const auto slot = atomicAdd(&smem->count_eq, 1u);
        if (zero_bin && __float_as_uint(val) != 0u) atomicOr(&smem->tie_nonzero, 1u);
        if (slot < kMaxNumTie) [[likely]]
          smem->tie_values[slot] = {val, idx};
      }
    });
    __syncthreads();

    const auto n_gt = min(smem->count_gt, topk);
    const auto n_eq = min(smem->count_eq, kMaxNumTie);
    if (tx == 0) {
      smem->base_gt = atomicAdd(&ctr->count_gt, n_gt);
      // Exact modes leave it uncapped: finish_ties needs the row's bin size to detect overflow and refine.
      smem->base_eq = atomicAdd(&ctr->count_eq, impl::kExact ? smem->count_eq : n_eq);
      if (zero_bin && smem->tie_nonzero != 0) atomicOr(&ctr->tie_nonzero, 1u);
    }
    __syncthreads();
    const auto base_gt = smem->base_gt;
    const auto base_eq = smem->base_eq;

    for (uint32_t t = tx; t < n_gt; t += kBlockSize) {
      if (base_gt + t < topk) problem.emit(base_gt + t, static_cast<uint32_t>(smem->staged[t]));
    }
    for (uint32_t t = tx; t < n_eq; t += kBlockSize) {
      if (base_eq + t < kMaxNumTie) ties[base_eq + t] = smem->tie_values[t];
    }
  }

  /// True in exactly one block per row, once every rank's appends are visible.
  /// Nobody waits: the epilogue simply runs wherever the last arrival lands.
  SGL_DEVICE static bool arrive_last(SplitCounters* __restrict__ ctr, uint32_t split, Smem* smem) {
    __syncthreads();  // this block's appends are done and visible to thread 0
    if (threadIdx.x == 0) {
      // Fences from thread 0 only: a device-scope fence is cross-L2 on a
      // multi-die part, and the __syncthreads above already covers the block.
#if SGL_TOPK_GFX950
      // Release only: a seq_cst __threadfence would also acquire (invalidate
      // this XCD's L2) on every non-last rank, which never reads.
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");  // appends land before the arrival
#else
      __threadfence();  // release: the appends land before the arrival does
#endif
      const bool last = atomicAdd(&ctr->arrive, 1u) == split - 1;
      smem->is_last = last ? 1u : 0u;
      if (last) {
#if SGL_TOPK_GFX950
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");  // acquire the other ranks' appends
#else
        __threadfence();  // acquire the other ranks' appends
#endif
        // Through the atomic path that wrote them: a plain load could be
        // served out of this CU's own stale cache.
        smem->total_gt = atomicAdd(&ctr->count_gt, 0u);
        smem->total_eq = atomicAdd(&ctr->count_eq, 0u);
        if (impl::kExact && zero_bin_shortcut(smem->v_lo)) smem->tie_nonzero = atomicAdd(&ctr->tie_nonzero, 0u);
      }
    }
    __syncthreads();
    return smem->is_last != 0;
  }

  /// Fill the slots the threshold bin has to break ties for, staging the ties
  /// into LDS first since handle_tie's ranking pass is all-to-all. `problem`
  /// must be the whole row: an overflowing bin is re-derived by rescanning it.
  SGL_DEVICE static void finish_ties(const TopKProblem& problem, const impl::TieValue* ties, Smem* smem) {
    const auto tx = threadIdx.x;
    uint32_t above_count, tie_count;
    const bool zero_ties = impl::kExact && zero_bin_shortcut(smem->v_lo) && smem->tie_nonzero == 0;
    if (impl::kExact && smem->total_eq > kMaxNumTie && !zero_ties) [[unlikely]] {
      // The global list holds an arrival-order subset. refine_ties emits after
      // the slots every rank already took, so seed its counter with their total.
      if (tx == 0) smem->count_gt = smem->total_gt;
      __syncthreads();
      refine_ties(problem, smem, smem->v_lo, smem->v_hi, smem->total_eq);
      above_count = smem->count_gt;
      tie_count = min(smem->count_eq, kMaxNumTie);
    } else {
      above_count = smem->total_gt;
      tie_count = min(smem->total_eq, kMaxNumTie);
      for (uint32_t t = tx; t < tie_count; t += kBlockSize)
        smem->tie_values[t] = ties[t];
      __syncthreads();
    }
    const auto remain_topk = above_count < problem.topk ? problem.topk - above_count : 0;
    handle_tie(smem->tie_values, problem, above_count, tie_count, remain_topk, &smem->tie_handle);
  }
};

template <bool kPerRow>
TOPK_KERNEL void topk_split_hist(const __grid_constant__ TopKPagedParams params, const SplitWorkspace ws) {
  device::enable_smem_spilling();
  const auto slot = split_assign<kPerRow>(params, ws);
  if (slot.split <= 1) return;  // idle, or the select pass takes the row whole
  const auto row = slot.row;
  const auto rank = slot.rank;
  const auto tx = threadIdx.x;
  // One launch boundary ahead of the only reader, so no fence is needed.
  if (rank == 0 && tx < sizeof(SplitCounters) / sizeof(uint32_t)) {
    reinterpret_cast<uint32_t*>(&ws.ctr[row])[tx] = 0;
  }

  const auto problem = params.problem(row);
  __shared__ impl::MaxSmem<TopKSplit::Smem> smem;
  const auto chunk = TopKSplit::chunk_of(problem.seq_len, rank, slot.split);
  auto* row_hist = ws.hist + static_cast<size_t>(row) * TopKSplit::kHistSize;
  TopKSplit::histogram_chunk(problem, chunk, row_hist, reinterpret_cast<TopKSplit::Smem*>(&smem));
}

template <TopKMode kMode, bool kPerRow>
TOPK_KERNEL void topk_split_select(const __grid_constant__ TopKPagedParams params, const SplitWorkspace ws) {
  device::enable_smem_spilling();
  constexpr bool kNeedStaging = kMode != TopKMode::INDICES;
  __shared__ impl::MaxSmem<Register4::Smem, Streaming::Smem, TopKSplit::Smem> smem;
  const auto slot = split_assign<kPerRow>(params, ws);
  if (slot.split == 0) return;
  const auto row = slot.row;
  const auto rank = slot.rank;
  auto problem = params.problem(row);

  // Rows given one block were skipped by the histogram pass; they run on the
  // ordinary one-block paths, the same election the cluster kernel makes for
  // its short items.
  if (slot.split == 1) {
    __shared__ int32_t s_topk_indices[kNeedStaging ? kMaxTopK : 1];
    if (problem.seq_len <= problem.topk) {
      return trivial_transform<false, kMode>(problem, params.get_transform<kMode>(row));
    }
    if constexpr (kNeedStaging) problem.out = s_topk_indices;
    // A row given one block is at most split_floor (<= 49152) long, or longer with no spare block
    // under the per-row plan: register-resident up to Register12 (one read), else the streaming select.
    if (problem.seq_len <= kReg4MaxSeqLen) {
      Register4::forward<false>(problem, &smem);
#if SGL_TOPK_GFX950
    } else if (problem.seq_len <= Register8::kMaxSeqLen) {
      Register8::forward<false>(problem, &smem);
    } else if (problem.seq_len <= Register12::kMaxSeqLen) {
      Register12::forward<false>(problem, &smem);
#endif
    } else {
      Streaming::forward<false>(problem, &smem);
    }
    if constexpr (kNeedStaging) {
      __syncthreads();
      paged_transform<kMode>(problem, params.get_output_ptr(row), params.get_transform<kMode>(row));
    }
    return;
  }

  auto* const split_smem = reinterpret_cast<TopKSplit::Smem*>(&smem);
  auto* const ctr = &ws.ctr[row];
  auto* const ties = ws.ties + static_cast<size_t>(row) * TopKSplit::kMaxNumTie;
  const auto chunk = TopKSplit::chunk_of(problem.seq_len, rank, slot.split);
  auto* const row_hist = ws.hist + static_cast<size_t>(row) * TopKSplit::kHistSize;

  TopKSplit::select_chunk(problem, chunk, row_hist, ctr, ties, split_smem);
  if (!TopKSplit::arrive_last(ctr, slot.split, split_smem)) return;

#ifdef USE_ROCM
  TopKSplit::clear_row(row_hist);
#endif
  TopKSplit::finish_ties(problem, ties, split_smem);
  if constexpr (kNeedStaging) {
    // problem.out is already the destination, and paged_transform reads every
    // slot into registers before writing any, so transforming in place is safe.
    __syncthreads();
    paged_transform<kMode>(problem, problem.out, params.get_transform<kMode>(row));
  }
}

#ifdef USE_ROCM
/// Per-device scratch for the split path, sized for the worst case and never
/// freed: HIP graphs bake the address into their kernel arguments. The gate
/// bounds it by the CU count, not the batch -- about 2 MB on a 256-CU part.
struct SplitResources {
  int cu = 0;
  uint32_t max_rows = 0;
  bool gfx950 = false;  ///< the split plan measured on MI355X; other targets keep the generic one
  SplitWorkspace ws{};

  SplitResources() = default;  // the "no split path here" state

  explicit SplitResources(int device_id) {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, device_id) != hipSuccess) {
      (void)hipGetLastError();  // do not leave it for the next launch to trip on
      return;
    }
    cu = prop.multiProcessorCount;
    gfx950 = std::strncmp(prop.gcnArchName, "gfx950", 6) == 0;
    max_rows = std::max<uint32_t>(cu / kSplitMin, 1);

    const size_t hist_bytes = static_cast<size_t>(max_rows) * TopKSplit::kHistSize * sizeof(uint32_t);
    const size_t ctr_bytes = static_cast<size_t>(max_rows) * sizeof(SplitCounters);
    const size_t tie_bytes = static_cast<size_t>(max_rows) * TopKSplit::kMaxNumTie * sizeof(impl::TieValue);

    int prev = 0;
    (void)hipGetDevice(&prev);
    (void)hipSetDevice(device_id);
    void* base = nullptr;
    const auto total = hist_bytes + ctr_bytes + tie_bytes;
    // Zeroed once here; from then on each launch leaves the histogram clean.
    const bool ok = hipMalloc(&base, total) == hipSuccess && hipMemset(base, 0, total) == hipSuccess;
    (void)hipSetDevice(prev);
    if (!ok) {
      (void)hipGetLastError();
      cu = 0;  // the caller falls back to one block per row
      return;
    }
    auto* p = static_cast<char*>(base);
    ws.hist = reinterpret_cast<uint32_t*>(p);
    p += hist_bytes;
    ws.ctr = reinterpret_cast<SplitCounters*>(p);
    p += ctr_bytes;
    ws.ties = reinterpret_cast<impl::TieValue*>(p);
  }
};

inline const SplitResources& split_resources(int device_id) {
  // One slot per device: the buffer is a raw device pointer, so a single shared
  // one would be valid on exactly one of them.
  constexpr int kMaxDevices = 16;
  static std::once_flag once[kMaxDevices];
  static const SplitResources* slots[kMaxDevices] = {};
  static const SplitResources kNone{};
  if (device_id < 0 || device_id >= kMaxDevices) return kNone;
  std::call_once(once[device_id], [device_id] { slots[device_id] = new SplitResources(device_id); });
  return *slots[device_id];
}

/// How many blocks to give each row (zero = one block per row) and their scratch.
/// Both bounds are measured: split_floor for length, kSplitChunk (gfx950) or
/// kSplitBlocks for spread. On gfx950 the spread is also capped at one wave of
/// blocks (rows * split <= CUs): the select kernel holds one 1024-thread block
/// per CU, so a second wave of blocks would double the critical path.
/// Returns the grid ({0, 0}: one block per row) and the scratch. On gfx950 a
/// uniform split whose longest row would keep more than kSplitPerRowChunk columns
/// a block switches to the per-row split over one block per CU.
inline auto split_plan(uint32_t batch_size, uint32_t max_seq_len, DLDevice device) -> std::pair<dim3, SplitWorkspace> {
  const auto& res = split_resources(device.device_id);
  if (res.cu <= 0 || batch_size == 0 || batch_size > res.max_rows) return {dim3{0, 0}, {}};
  const auto by_cu = static_cast<uint32_t>(res.cu) / batch_size;
  const auto by_len = (max_seq_len + kSplitChunk - 1) / kSplitChunk;
  const auto spread = res.gfx950 ? std::min(by_cu, by_len) : kSplitBlocks / batch_size;
  const auto split = std::clamp<uint32_t>(spread, kSplitMin, kSplitMax);
  const auto floor = split_floor(batch_size, res.gfx950);
  if (split < kSplitMin || max_seq_len <= floor) return {dim3{0, 0}, {}};
  auto ws = res.ws;
  ws.floor = floor;
  const bool per_row = res.gfx950 && max_seq_len / split > kSplitPerRowChunk && batch_size <= device::warp::kFullWidth;
  ws.split = per_row ? 0u : split;
  return {per_row ? dim3{static_cast<uint32_t>(res.cu)} : dim3{batch_size, split}, ws};
}
#else
// Separate storage for overlapping launches, including graphs captured on the same stream.
inline auto cuda_split_workspace(uint32_t rows, DLDevice device) {
  const size_t hist_bytes = rows * TopKSplit::kHistSize * sizeof(uint32_t);
  const size_t ctr_bytes = rows * sizeof(SplitCounters);
  const size_t tie_bytes = rows * TopKSplit::kMaxNumTie * sizeof(impl::TieValue);
  auto buffer = host::ffi::alloc_workspace_tensor(hist_bytes + ctr_bytes + tie_bytes, device);
  auto* p = static_cast<char*>(buffer.data_ptr());
  CHECK_CUDA(cudaMemsetAsync(p, 0, hist_bytes, host::LaunchKernel::resolve_device(device)));
  SplitWorkspace ws{
      .hist = reinterpret_cast<uint32_t*>(p),
      .ctr = reinterpret_cast<SplitCounters*>(p + hist_bytes),
      .ties = reinterpret_cast<impl::TieValue*>(p + hist_bytes + ctr_bytes),
      .split = std::clamp<uint32_t>(kSplitBlocks / rows, kSplitMin, kSplitMax),
      .floor = split_floor(rows),
  };
  return std::make_pair(std::move(buffer), ws);
}
#endif
#endif  // SGL_TOPK_ENABLE_SPLIT

template <bool kUsePDL>
struct TopKKernel {
  static void plan(  //
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::TensorView metadata,
      const int32_t static_cluster_threshold) {
    using namespace host;
    auto B = SymbolicSize{"batch_size"};
    auto Bp1 = SymbolicSize{"batch_size_plus_1"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B})  // seq_lens
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(seq_lens);
    TensorMatcher({-1, 2})  // metadata: [0]=GlobalMetadata, [1..N]=PlanItem(batch_id, seq_len)
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(metadata);

    RuntimeCheck(metadata.size(0) == B.unwrap() + 1, "invalid metadata shape");
#if SUPPORT_CLUSTER
    const auto batch_size = static_cast<uint32_t>(B.unwrap());
    // persistent cluster not supported
    if (kNumPersistentClusters == 0) return;
    // will not route to persistent cluster
    if (batch_size <= kNumPersistentClusters || batch_size > kClusterMaxBatch) return;
    const auto device = device_.unwrap();
    LaunchKernel(1, kBlockSize, device)(  //
        topk_plan_cluster,
        static_cast<const uint32_t*>(seq_lens.data_ptr()),
        static_cast<PlanItem*>(metadata.data_ptr()),
        batch_size,
        static_cluster_threshold);
#else
    static_cast<void>(static_cluster_threshold);
#endif
  }

  static uint32_t get_static_cluster_floor(uint32_t batch_size) {
    if constexpr (SGL_ARCH_BLACKWELL_OR_GREATER) {
#if SUPPORT_CLUSTER
      // Past the small-batch kernel this gates the persistent pool, which the plan gives no shorter row.
      if (batch_size > std::max(kNumPersistentClusters, kMaxCluster16BatchSize)) return kPoolMinSeqLen;
#endif
      // Measured on B200, 1-33 rows, all top-k modes: a row one block streams is bound by its SM,
      // so the cluster wins from kReg4MaxSeqLen + 1 columns (24K: ~4.5-6 us vs ~7.5 us).
      return kReg4MaxSeqLen;
    } else if constexpr (SGL_ARCH_HOPPER_OR_GREATER) {
      // NOTE: 15 is exactly 0.5 wave which saturate all cluster-8 SMs on Hopper
      return batch_size <= 15 ? 32768 : 65536;
    } else {
      return UINT_MAX;
    }
  }

  template <TopKMode kMode>
  static void launch(const TopKPagedParams& params, const uint32_t max_seq_len, const DLDevice device) {
    using namespace host;
    const auto batch_size = params.batch_size;
#if SUPPORT_CLUSTER
    // B200/B300, top-k 512, at most two of 33 C8 clusters free: C8 is up to 1.14x Streaming at 16385-20480
    // columns. Once wider scores launch C8, splitting 18432-column rows is 0.77-0.89x Streaming.
    const bool fills_c8 = params.topk <= 512 && batch_size + 2 >= kNumPersistentClusters;
    const uint32_t launch_floor =
        fills_c8 ? std::max(params.static_cluster_floor, 20480u) : params.static_cluster_floor;
    const bool use_cluster = (max_seq_len > launch_floor) && (batch_size <= kClusterMaxBatch);
    if (use_cluster) {
      if constexpr (kMaxCluster16BatchSize > 0) {
        if (batch_size <= kMaxCluster16BatchSize) {
          constexpr uint32_t kClusterSize = 16;
          // Widths above 8 are non-portable; the launch is rejected without this.
          const auto kernel = topk_small_batch_cluster_kernel<kUsePDL, kMode, kClusterSize, 1>;
          const auto kernel_ptr = reinterpret_cast<const void*>(kernel);
          runtime::init_per_device(device, [kernel_ptr] {
            CHECK_CUDA(::cudaFuncSetAttribute(kernel_ptr, ::cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
            CHECK_CUDA(
                ::cudaFuncSetAttribute(
                    kernel_ptr,
                    ::cudaFuncAttributeMaxDynamicSharedMemorySize,
                    static_cast<int>(kMaxTopK * sizeof(int32_t))));
          });
          return LaunchKernel({batch_size, kClusterSize}, kBlockSize, device, kMaxTopK * sizeof(int32_t))
              .config({.use_pdl = kUsePDL, .cluster_dim = dim3{1, kClusterSize}})
              .launch(kernel, params);
        }
      }

      if constexpr (kNumPersistentClusters > 0) {
        if (batch_size <= kNumPersistentClusters) {
          constexpr uint32_t kClusterSize = 8;
          const auto kernel8 = topk_small_batch_cluster_kernel<kUsePDL, kMode, kClusterSize, 2>;
          const auto kernel8_ptr = reinterpret_cast<const void*>(kernel8);
          runtime::init_per_device(device, [kernel8_ptr] {
            CHECK_CUDA(
                ::cudaFuncSetAttribute(
                    kernel8_ptr,
                    ::cudaFuncAttributeMaxDynamicSharedMemorySize,
                    static_cast<int>(kMaxTopK * sizeof(int32_t))));
          });
          return LaunchKernel({batch_size, kClusterSize}, kBlockSize, device, kMaxTopK * sizeof(int32_t))
              .config({.use_pdl = kUsePDL, .cluster_dim = dim3{1, kClusterSize}})
              .launch(kernel8, params);
        } else {
          // TODO(perf): one C8 launch could also run two TopKCluster<4> halves per cluster when the
          // pool has many items (a per-call width bit from the plan). Measured (B300): C4 is
          // 0.65-0.94x C8 for 34-256 rows of 64K-256K, but 1.2-1.7x C8 when only a few rows of
          // 256K-1M go to the pool (one row's latency ~ L / width).
          // TODO(perf): claiming items dynamically (a work counter) helps only when the tail is more
          // than half a wave: 96 x 256K 38.6 vs 44.4 us, 99 x 256K 42.2 vs 53.8; 40 x 512K 36.6 vs 30.8.
          constexpr uint32_t kClusterSize = 8;
          const uint32_t num_clusters = std::min(batch_size, kNumPersistentClusters);
          LaunchKernel({num_clusters, kClusterSize}, kBlockSize, device)
              .config({.use_pdl = kUsePDL, .cluster_dim = dim3{1, kClusterSize}})
              .launch(topk_persistent_cluster_kernel<kUsePDL, kClusterSize>, params);
          LaunchKernel(batch_size, kBlockSize, device)
              .config({.use_pdl = kUsePDL})
              .launch(topk_main_kernel<kUsePDL, /*kLevel=*/3, kMode>, params);
          return void();
        }
      }
    }
#endif
#if SGL_TOPK_ENABLE_SPLIT
    // Split long rows across idle SMs/CUs when the extra launch pays off.
    // PDL stays off: the hist -> select kernel boundary is the barrier.
    if constexpr (kMode != TopKMode::KPOOL) {
#ifdef USE_ROCM
      if (const auto [grid, split_ws] = split_plan(batch_size, max_seq_len, device); grid.x != 0) {
        const auto launch = [&](auto per_row) {
          constexpr bool kPerRow = decltype(per_row)::value;
          LaunchKernel(grid, kBlockSize, device)
              .config({.use_pdl = false})
              .launch(topk_split_hist<kPerRow>, params, split_ws);
          LaunchKernel(grid, kBlockSize, device)
              .config({.use_pdl = false})
              .launch(topk_split_select<kMode, kPerRow>, params, split_ws);
        };
        if (split_ws.split == 0) {
          launch(std::true_type{});
        } else {
          launch(std::false_type{});
        }
#else
      if (batch_size > 0 && max_seq_len > split_floor(batch_size) &&
          batch_size <= runtime::get_sm_count(device.device_id) / kSplitMin) {
        const auto [buffer, split_ws] = cuda_split_workspace(batch_size, device);
        const auto split = split_ws.split;
        LaunchKernel({batch_size, split}, kBlockSize, device)
            .config({.use_pdl = false})
            .launch(topk_split_hist<false>, params, split_ws);
        LaunchKernel({batch_size, split}, kBlockSize, device)
            .config({.use_pdl = false})
            .launch(topk_split_select<kMode, false>, params, split_ws);
#endif
        return;
      }
    }
#endif
    if (max_seq_len <= kReg2MaxSeqLen) {
      LaunchKernel(batch_size, kBlockSize, device)
          .config({.use_pdl = kUsePDL})
          .launch(topk_main_kernel<kUsePDL, /*kLevel=*/0, kMode>, params);
    } else if (max_seq_len <= kReg4MaxSeqLen) {
      LaunchKernel(batch_size, kBlockSize, device)
          .config({.use_pdl = kUsePDL})
          .launch(topk_main_kernel<kUsePDL, /*kLevel=*/1, kMode>, params);
    } else {
      LaunchKernel(batch_size, kBlockSize, device)
          .config({.use_pdl = kUsePDL})
          .launch(topk_main_kernel<kUsePDL, /*kLevel=*/2, kMode>, params);
    }
  }

  static void transform_paged(
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::Optional<tvm::ffi::TensorView> page_table,
      const tvm::ffi::TensorView page_indices,
      const uint32_t page_size,
      const tvm::ffi::TensorView metadata,
      const tvm::ffi::Optional<tvm::ffi::TensorView> raw_indices) {
    using namespace host;
    auto B = SymbolicSize{"batch_size"};
    auto L = SymbolicSize{"max_seq_len"};
    auto S = SymbolicSize{"score_stride"};
    auto K = SymbolicSize{"topk"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, L})  // score
        .with_strides({S, 1})
        .with_dtype<score_t>()
        .with_device(device_)
        .verify(scores);
    // Mode 2: the cluster paths' tie keys hold a 20-bit row index.
    if constexpr (impl::kDeterministic) {
      RuntimeCheck(
          L.unwrap() <= (1u << impl::kDeterministicIdxBits), "deterministic top-k: rows of at most 2^20 scores");
    }
    TensorMatcher({B})  // seq_lens
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(seq_lens);
    // Absent means "no page transform": `page_indices` then receives the raw
    // selected indices and nothing dereferences a page table.
    const int32_t* page_table_ptr = nullptr;
    int64_t page_table_stride = 0;
    if (page_table.has_value()) {
      TensorMatcher({B, -1})  // page_table
          .with_strides({-1, 1})
          .with_dtype<int32_t>()
          .with_device(device_)
          .verify(page_table.value());
      page_table_ptr = static_cast<const int32_t*>(page_table.value().data_ptr());
      page_table_stride = (page_table.value()).stride(0);
    }
    TensorMatcher({B, K})  // page_indices
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(page_indices);
    TensorMatcher({-1, 2})  // metadata: [0]=GlobalMetadata, [1..N]=PlanItem(batch_id, seq_len)
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(metadata);
    // Present means "both outputs": `page_indices` receives the page-table
    // transform and `raw_indices` the selected raw indices, same -1 padding.
    int32_t* raw_indices_ptr = nullptr;
    if (raw_indices.has_value()) {
      RuntimeCheck(page_table.has_value(), "raw_indices requires a page table");
      TensorMatcher({B, K})  // raw_indices
          .with_dtype<int32_t>()
          .with_device(device_)
          .verify(raw_indices.value());
      raw_indices_ptr = static_cast<int32_t*>(raw_indices.value().data_ptr());
    }

    RuntimeCheck(std::has_single_bit(page_size), "page_size must be power of 2");
    RuntimeCheck(S.unwrap() % 4 == 0, "score_stride must be a multiple of 4 (16-byte vectorized load)");
    RuntimeCheck(metadata.size(0) == B.unwrap() + 1, "invalid metadata shape");
    const auto topk = static_cast<uint32_t>(K.unwrap());
    RuntimeCheck(topk > 0 && topk <= kMaxTopK, "topk must be in (0, 2048]");

    const auto page_bits = static_cast<uint32_t>(std::countr_zero(page_size));
    const auto batch_size = static_cast<uint32_t>(B.unwrap());
    const auto max_seq_len = static_cast<uint32_t>(L.unwrap());
    const auto device = device_.unwrap();

    const auto params = TopKPagedParams{
        .scores = static_cast<const score_t*>(scores.data_ptr()),
        .seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
        .page_table = page_table_ptr,
        .page_indices = static_cast<int32_t*>(page_indices.data_ptr()),
        .raw_indices = raw_indices_ptr,
        .metadata = static_cast<const PlanItem*>(metadata.data_ptr()),
        .score_stride = S.unwrap(),
        .page_table_stride = page_table_stride,
        .topk = topk,
        .page_bits = page_bits,
        .static_cluster_floor = get_static_cluster_floor(batch_size),
        // used for persistent cluster kernel and main kernel
        .batch_size = batch_size,
        .out_stride = static_cast<int64_t>(topk),
        .token_seq_lens = nullptr,
        .out_offsets = nullptr,
        .pool_bits = 0,
        .out_cols = topk,
    };

    const auto dispatch = [&]<typename F>(F&& f) {
      const auto mode = raw_indices.has_value()  ? TopKMode::DUAL_OUTPUT
                        : page_table.has_value() ? TopKMode::PAGE_TABLE
                                                 : TopKMode::INDICES;
      switch (mode) {
        case TopKMode::INDICES:
          return f.template operator()<TopKMode::INDICES>();
        case TopKMode::PAGE_TABLE:
          return f.template operator()<TopKMode::PAGE_TABLE>();
        case TopKMode::DUAL_OUTPUT:
          return f.template operator()<TopKMode::DUAL_OUTPUT>();
        default:
          Panic("Invalid mode, this path should be unreachable");
      }
    };
    dispatch([&]<TopKMode kMode>() { launch<kMode>(params, max_seq_len, device); });
  }

  /**
   * \brief GLM k-pool variant of `transform_paged`: top-k over per-pool scores,
   * fused with pool expansion, tail append and the output transform.
   *
   * Row `b` selects the `topk` best of `scores[b, :pool_lens[b]]`, where
   * `topk = (out.size(1) - tail_cols) / pool_size` and `tail_cols` is
   * `pool_size - 1` when `token_seq_lens` is given, else 0. Each selected pool `g`
   * expands to tokens `g * pool_size + [0, pool_size)`; then the
   * `token_seq_lens[b] % pool_size` tokens of the open tail pool follow. Tokens
   * map through `page_table` (page size `page_size`) when given, else get
   * `out_offsets[b]` added (0 when absent); the rest of the row is `-1`.
   *
   * \param scores 16-byte-aligned float32 rows; width and row stride must be multiples of 4.
   * \param pool_lens NON-NEGATIVE; `metadata` must be `plan` over these values.
   * \param metadata Read before the PDL wait, so it must be written before the kernel
   * that produces `scores` is launched, not between that kernel and this one.
   */
  static void transform_kpool(
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView pool_lens,
      const tvm::ffi::Optional<tvm::ffi::TensorView> token_seq_lens,
      const tvm::ffi::Optional<tvm::ffi::TensorView> page_table,
      const tvm::ffi::Optional<tvm::ffi::TensorView> out_offsets,
      const tvm::ffi::TensorView out,
      const uint32_t page_size,
      const uint32_t pool_size,
      const tvm::ffi::TensorView metadata) {
    using namespace host;
    auto B = SymbolicSize{"batch_size"};
    auto L = SymbolicSize{"max_seq_len"};
    auto S = SymbolicSize{"score_stride"};
    auto C = SymbolicSize{"out_cols"};
    auto O = SymbolicSize{"out_stride"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, L})  // score
        .with_strides({S, 1})
        .with_dtype<score_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(scores);
    // Mode 2: the cluster paths' tie keys hold a 20-bit row index.
    if constexpr (impl::kDeterministic) {
      RuntimeCheck(
          L.unwrap() <= (1u << impl::kDeterministicIdxBits), "deterministic top-k: rows of at most 2^20 scores");
    }
    TensorMatcher({B})  // pool_lens
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(pool_lens);
    TensorMatcher({B, C})  // out
        .with_strides({O, 1})
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(out);
    TensorMatcher({-1, 2})  // metadata
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(metadata);
    const int32_t* token_seq_lens_ptr = nullptr;
    if (token_seq_lens.has_value()) {
      TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(token_seq_lens.value());
      token_seq_lens_ptr = static_cast<const int32_t*>(token_seq_lens.value().data_ptr());
    }
    const int32_t* page_table_ptr = nullptr;
    int64_t page_table_stride = 0;
    if (page_table.has_value()) {
      TensorMatcher({B, -1}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device_).verify(
          page_table.value());
      page_table_ptr = static_cast<const int32_t*>(page_table.value().data_ptr());
      page_table_stride = page_table.value().stride(0);
    }
    const int32_t* out_offsets_ptr = nullptr;
    if (out_offsets.has_value()) {
      RuntimeCheck(!page_table.has_value(), "page_table and out_offsets are mutually exclusive");
      TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(out_offsets.value());
      out_offsets_ptr = static_cast<const int32_t*>(out_offsets.value().data_ptr());
    }

    RuntimeCheck(std::has_single_bit(page_size), "page_size must be power of 2");
    RuntimeCheck(pool_size > 1 && std::has_single_bit(pool_size), "pool_size must be a power of 2 > 1");
    RuntimeCheck(S.unwrap() % 4 == 0, "score_stride must be a multiple of 4 (16-byte vectorized load)");
    CHECK_HOST(L.unwrap() % 4 == 0) << "score width must be a multiple of 4 (16-byte vectorized load)";
    RuntimeCheck(metadata.size(0) == B.unwrap() + 1, "invalid metadata shape");
    const auto out_cols = static_cast<uint32_t>(C.unwrap());
    const auto tail_cols = token_seq_lens.has_value() ? pool_size - 1 : 0u;
    RuntimeCheck(out_cols > tail_cols && (out_cols - tail_cols) % pool_size == 0, "invalid out width ", out_cols);
    const auto topk = (out_cols - tail_cols) / pool_size;
    RuntimeCheck(topk > 0 && topk <= kMaxTopK, "pool-level topk must be in (0, 2048]");

    const auto batch_size = static_cast<uint32_t>(B.unwrap());
    const auto params = TopKPagedParams{
        .scores = static_cast<const score_t*>(scores.data_ptr()),
        .seq_lens = static_cast<const int32_t*>(pool_lens.data_ptr()),
        .page_table = page_table_ptr,
        .page_indices = static_cast<int32_t*>(out.data_ptr()),
        .raw_indices = nullptr,
        .metadata = static_cast<const PlanItem*>(metadata.data_ptr()),
        .score_stride = S.unwrap(),
        .page_table_stride = page_table_stride,
        .topk = topk,
        .page_bits = static_cast<uint32_t>(std::countr_zero(page_size)),
        .static_cluster_floor = get_static_cluster_floor(batch_size),
        .batch_size = batch_size,
        .out_stride = O.unwrap(),
        .token_seq_lens = token_seq_lens_ptr,
        .out_offsets = out_offsets_ptr,
        .pool_bits = static_cast<uint32_t>(std::countr_zero(pool_size)),
        .out_cols = out_cols,
    };
    launch<TopKMode::KPOOL>(params, static_cast<uint32_t>(L.unwrap()), device_.unwrap());
  }

  /**
   * \brief Ragged (prefill) variant of `transform`: per-row window, additive
   * output transform, no page table and no plan.
   *
   * `scores` is written in place: the <= 3 columns the 16-byte-aligned read base
   * pulls in ahead of each row's window are masked out (see
   * `topk_ragged_kernel`). They are invalid for that row, and the buffer has no
   * consumer after this call.
   *
   * `row_starts` absent means every window starts at column 0, which is the
   * single-request case; `out_offsets` is added to every selected position and
   * is what rebases them onto the flattened KV.
   */
  static void transform_ragged(
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::Optional<tvm::ffi::TensorView> row_starts,
      const tvm::ffi::TensorView out_offsets,
      const tvm::ffi::TensorView topk_indices) {
    using namespace host;
    auto B = SymbolicSize{"batch_size"};
    auto L = SymbolicSize{"max_seq_len"};
    auto S = SymbolicSize{"score_stride"};
    auto K = SymbolicSize{"topk"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, L})  // score
        .with_strides({S, 1})
        .with_dtype<score_t>()
        .with_device(device_)
        .verify(scores);
    TensorMatcher({B})  // seq_lens
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(seq_lens);
    TensorMatcher({B})  // out_offsets
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(out_offsets);
    TensorMatcher({B, K})  // topk_indices
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(topk_indices);
    const int32_t* row_starts_ptr = nullptr;
    if (row_starts.has_value()) {
      TensorMatcher({B})  // row_starts
          .with_dtype<int32_t>()
          .with_device(device_)
          .verify(row_starts.value());
      row_starts_ptr = static_cast<const int32_t*>(row_starts.value().data_ptr());
    }

    RuntimeCheck(S.unwrap() % 4 == 0, "score_stride must be a multiple of 4 (16-byte vectorized load)");
    const auto topk = static_cast<uint32_t>(K.unwrap());
    RuntimeCheck(topk > 0 && topk <= kMaxTopK, "topk must be in (0, 2048]");

    const auto params = TopKRaggedParams{
        .scores = static_cast<score_t*>(scores.data_ptr()),
        .seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
        .row_starts = row_starts_ptr,
        .out_offsets = static_cast<const int32_t*>(out_offsets.data_ptr()),
        .topk_indices = static_cast<int32_t*>(topk_indices.data_ptr()),
        .score_stride = S.unwrap(),
        .topk = topk,
    };
    LaunchKernel(static_cast<uint32_t>(B.unwrap()), kBlockSize, device_.unwrap())
        .config({.use_pdl = kUsePDL})
        .launch(topk_ragged_kernel<kUsePDL>, params);
  }

  /**
   * \brief Ragged (prefill) variant of `transform_kpool`: per-row window, no plan.
   *
   * Row `b` selects among `scores[b, ks : ks + pool_lens[b]]` (`ks = row_starts[b]`,
   * 0 when absent), with the same expansion, tail and output transform as
   * `transform_kpool`. `page_table_row_index[b]` picks the page-table row when
   * several score rows share one; without it `page_table` needs one row per score row.
   *
   * `scores` is written in place: the <= 3 columns ahead of an unaligned window
   * are masked, as in `transform_ragged`. The buffer must have no other consumer.
   */
  static void transform_kpool_ragged(
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView pool_lens,
      const tvm::ffi::Optional<tvm::ffi::TensorView> row_starts,
      const tvm::ffi::Optional<tvm::ffi::TensorView> token_seq_lens,
      const tvm::ffi::Optional<tvm::ffi::TensorView> page_table,
      const tvm::ffi::Optional<tvm::ffi::TensorView> page_table_row_index,
      const tvm::ffi::Optional<tvm::ffi::TensorView> out_offsets,
      const tvm::ffi::TensorView out,
      const uint32_t page_size,
      const uint32_t pool_size) {
    using namespace host;
    auto B = SymbolicSize{"batch_size"};
    auto S = SymbolicSize{"score_stride"};
    auto C = SymbolicSize{"out_cols"};
    auto O = SymbolicSize{"out_stride"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, -1}).with_strides({S, 1}).with_dtype<score_t>().with_device(device_).ensure_alignment(16).verify(
        scores);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(pool_lens);
    TensorMatcher({B, C}).with_strides({O, 1}).with_dtype<int32_t>().with_device(device_).verify(out);
    const auto optional_rows = [&](const tvm::ffi::Optional<tvm::ffi::TensorView>& t) -> const int32_t* {
      if (!t.has_value()) return nullptr;
      TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(t.value());
      return static_cast<const int32_t*>(t.value().data_ptr());
    };
    const int32_t* page_table_ptr = nullptr;
    int64_t page_table_stride = 0;
    if (page_table.has_value()) {
      TensorMatcher({-1, -1}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device_).verify(
          page_table.value());
      if (!page_table_row_index.has_value()) {
        RuntimeCheck(page_table.value().size(0) == B.unwrap(), "page_table needs one row per score row");
      }
      page_table_ptr = static_cast<const int32_t*>(page_table.value().data_ptr());
      page_table_stride = page_table.value().stride(0);
    }
    RuntimeCheck(!page_table_row_index.has_value() || page_table.has_value(), "page_table_row_index needs page_table");
    RuntimeCheck(!(page_table.has_value() && out_offsets.has_value()), "page_table and out_offsets are exclusive");

    RuntimeCheck(std::has_single_bit(page_size), "page_size must be power of 2");
    RuntimeCheck(pool_size > 1 && std::has_single_bit(pool_size), "pool_size must be a power of 2 > 1");
    RuntimeCheck(S.unwrap() % 4 == 0, "score_stride must be a multiple of 4 (16-byte vectorized load)");
    const auto out_cols = static_cast<uint32_t>(C.unwrap());
    const auto tail_cols = token_seq_lens.has_value() ? pool_size - 1 : 0u;
    RuntimeCheck(out_cols > tail_cols && (out_cols - tail_cols) % pool_size == 0, "invalid out width ", out_cols);
    const auto topk = (out_cols - tail_cols) / pool_size;
    RuntimeCheck(topk > 0 && topk <= kMaxTopK, "pool-level topk must be in (0, 2048]");

    const auto params = TopKRaggedKpoolParams{
        .scores = static_cast<score_t*>(scores.data_ptr()),
        .pool_lens = static_cast<const int32_t*>(pool_lens.data_ptr()),
        .row_starts = optional_rows(row_starts),
        .token_seq_lens = optional_rows(token_seq_lens),
        .page_table = page_table_ptr,
        .page_table_row_index = optional_rows(page_table_row_index),
        .out_offsets = optional_rows(out_offsets),
        .out = static_cast<int32_t*>(out.data_ptr()),
        .score_stride = S.unwrap(),
        .page_table_stride = page_table_stride,
        .out_stride = O.unwrap(),
        .topk = topk,
        .page_bits = static_cast<uint32_t>(std::countr_zero(page_size)),
        .pool_bits = static_cast<uint32_t>(std::countr_zero(pool_size)),
        .out_cols = out_cols,
    };
    LaunchKernel(static_cast<uint32_t>(B.unwrap()), kBlockSize, device_.unwrap())
        .config({.use_pdl = kUsePDL})
        .launch(topk_ragged_kpool_kernel<kUsePDL>, params);
  }

#if SUPPORT_CLUSTER
  /// Launches the cluster candidates kernel at coarse bin width kBits; false when no cluster width fits the batch.
  /// The per-device setup is tagged per width and build: its static flag is shared across same-named JIT modules.
  template <uint32_t kBits>
  static bool
  launch_paged_candidates_cluster(const TopKCandidatesParams& params, uint32_t batch_size, DLDevice device) {
    using namespace host;
    if constexpr (kMaxCluster16BatchSize > 0) {
      if (batch_size <= kMaxCluster16BatchSize) {
        constexpr uint32_t kClusterSize = 16;
        const auto kernel = topk_paged_candidates_cluster_kernel<kUsePDL, kClusterSize, 1, kBits>;
        const auto kernel_ptr = reinterpret_cast<const void*>(kernel);
        using Tag = std::integral_constant<int, static_cast<int>(kBits)>;
        runtime::init_per_device<Tag>(device, [kernel_ptr] {
          CHECK_CUDA(::cudaFuncSetAttribute(kernel_ptr, ::cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        });
        LaunchKernel({batch_size, kClusterSize}, kBlockSize, device)
            .config({.use_pdl = kUsePDL, .cluster_dim = dim3{1, kClusterSize}})
            .launch(kernel, params);
        return true;
      }
    }
    if constexpr (kNumPersistentClusters > 0) {
      if (batch_size <= kNumPersistentClusters) {
        constexpr uint32_t kClusterSize = 8;
        LaunchKernel({batch_size, kClusterSize}, kBlockSize, device)
            .config({.use_pdl = kUsePDL, .cluster_dim = dim3{1, kClusterSize}})
            .launch(topk_paged_candidates_cluster_kernel<kUsePDL, kClusterSize, 2, kBits>, params);
        return true;
      }
    }
    return false;
  }
#endif

  /**
   * \brief `transform_candidates` for a rank's share of the rows split by token
   * (`page_bits` 0) or by page of `2**page_bits` tokens: `candidates` [rows, topk, 2]
   * int32 gets (fp32 score bits, global position) for every selected local
   * position, `(0, -1)` padded. Rows starting at column 0 that are longer than
   * `cluster_floor` (>= 0) run on a cluster at coarse bin width `coarse_bits`;
   * `overflow_rows` counts the rows it redoes past the tie buffer.
   */
  static void transform_candidates_paged(
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::Optional<tvm::ffi::TensorView> row_starts,
      const tvm::ffi::TensorView candidates,
      const int64_t world,
      const int64_t rank,
      const int64_t cluster_floor,
      const int64_t page_bits,
      const tvm::ffi::Optional<tvm::ffi::TensorView> overflow_rows,
      const int64_t coarse_bits) {
    using namespace host;
    auto B = SymbolicSize{"batch_size"};
    auto L = SymbolicSize{"max_seq_len"};
    auto S = SymbolicSize{"score_stride"};
    auto K = SymbolicSize{"topk"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, L})  // score
        .with_strides({S, 1})
        .with_dtype<score_t>()
        .with_device(device_)
        .verify(scores);
    TensorMatcher({B})  // seq_lens
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(seq_lens);
    TensorMatcher({B, K, 2})  // candidates
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(candidates);
    const int32_t* row_starts_ptr = nullptr;
    if (row_starts.has_value()) {
      TensorMatcher({B})  // row_starts
          .with_dtype<int32_t>()
          .with_device(device_)
          .verify(row_starts.value());
      row_starts_ptr = static_cast<const int32_t*>(row_starts.value().data_ptr());
    }

    RuntimeCheck(S.unwrap() % 4 == 0, "score_stride must be a multiple of 4 (16-byte vectorized load)");
    const auto topk = static_cast<uint32_t>(K.unwrap());
    RuntimeCheck(topk > 0 && topk <= kMaxTopK, "topk must be in (0, 2048]");
    RuntimeCheck(world >= 1 && rank >= 0 && rank < world, "invalid world/rank");
    RuntimeCheck(page_bits >= 0 && page_bits < 16, "page_bits must be in [0, 16)");
    RuntimeCheck(coarse_bits >= 10 && coarse_bits <= 12, "coarse_bits must be 10, 11 or 12");
    int32_t* overflow_ptr = nullptr;
    if (overflow_rows.has_value()) {
      TensorMatcher({1}).with_dtype<int32_t>().with_device(device_).verify(overflow_rows.value());
      overflow_ptr = static_cast<int32_t*>(overflow_rows.value().data_ptr());
    }

    const auto params = TopKCandidatesParams{
        .scores = static_cast<score_t*>(scores.data_ptr()),
        .seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
        .row_starts = row_starts_ptr,
        .candidates = static_cast<int32_t*>(candidates.data_ptr()),
        .score_stride = S.unwrap(),
        .topk = topk,
        .dcp_size = static_cast<int32_t>(world),
        .dcp_rank = static_cast<int32_t>(rank),
        .static_cluster_floor = cluster_floor < 0 ? UINT_MAX : static_cast<uint32_t>(cluster_floor),
        .page_bits = static_cast<int32_t>(page_bits),
        .overflow_rows = overflow_ptr,
    };
    const auto batch_size = static_cast<uint32_t>(B.unwrap());
    const auto device = device_.unwrap();
#if SUPPORT_CLUSTER
    const bool use_cluster = cluster_floor >= 0 && row_starts_ptr == nullptr &&
                             static_cast<uint64_t>(L.unwrap()) > params.static_cluster_floor &&
                             batch_size <= kClusterMaxBatch;
    if (use_cluster) {
      const bool launched = coarse_bits == 12   ? launch_paged_candidates_cluster<12>(params, batch_size, device)
                            : coarse_bits == 11 ? launch_paged_candidates_cluster<11>(params, batch_size, device)
                                                : launch_paged_candidates_cluster<10>(params, batch_size, device);
      if (launched) return;
    }
#endif
    LaunchKernel(batch_size, kBlockSize, device)
        .config({.use_pdl = kUsePDL})
        .launch(topk_candidates_kernel<kUsePDL>, params);
  }

  /**
   * \brief Ragged top-k emitting distributed-merge candidates: `candidates`
   * [rows, topk, 2] int32 gets (fp32 score bits, `local * dcp_size + dcp_rank`) for
   * every selected local position, `(0, -1)` padded. `scores` is written in
   * place as for `transform_ragged`.
   */
  static void transform_candidates(
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::Optional<tvm::ffi::TensorView> row_starts,
      const tvm::ffi::TensorView candidates,
      const int64_t dcp_size,
      const int64_t dcp_rank,
      const int64_t cluster_size,
      const int64_t cluster_floor) {
    using namespace host;
    auto B = SymbolicSize{"batch_size"};
    auto L = SymbolicSize{"max_seq_len"};
    auto S = SymbolicSize{"score_stride"};
    auto K = SymbolicSize{"topk"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, L})  // score
        .with_strides({S, 1})
        .with_dtype<score_t>()
        .with_device(device_)
        .verify(scores);
    TensorMatcher({B})  // seq_lens
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(seq_lens);
    TensorMatcher({B, K, 2})  // candidates
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(candidates);
    const int32_t* row_starts_ptr = nullptr;
    if (row_starts.has_value()) {
      TensorMatcher({B})  // row_starts
          .with_dtype<int32_t>()
          .with_device(device_)
          .verify(row_starts.value());
      row_starts_ptr = static_cast<const int32_t*>(row_starts.value().data_ptr());
    }

    RuntimeCheck(S.unwrap() % 4 == 0, "score_stride must be a multiple of 4 (16-byte vectorized load)");
    const auto topk = static_cast<uint32_t>(K.unwrap());
    RuntimeCheck(topk > 0 && topk <= kMaxTopK, "topk must be in (0, 2048]");
    RuntimeCheck(
        dcp_size >= 1 && dcp_rank >= 0 && dcp_rank < dcp_size, "invalid dcp_size/dcp_rank: ", dcp_size, ", ", dcp_rank);

    const auto params = TopKCandidatesParams{
        .scores = static_cast<score_t*>(scores.data_ptr()),
        .seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
        .row_starts = row_starts_ptr,
        .candidates = static_cast<int32_t*>(candidates.data_ptr()),
        .score_stride = S.unwrap(),
        .topk = topk,
        .dcp_size = static_cast<int32_t>(dcp_size),
        .dcp_rank = static_cast<int32_t>(dcp_rank),
    };
    const auto rows = static_cast<uint32_t>(B.unwrap());
#if SUPPORT_CLUSTER
    if (cluster_size != 0 && rows > 0) {
      RuntimeCheck(row_starts_ptr == nullptr, "the cluster candidate top-k takes rows starting at column 0");
      RuntimeCheck(cluster_floor >= 0 && cluster_floor <= UINT32_MAX, "invalid cluster_floor");
      const auto floor = static_cast<uint32_t>(cluster_floor);
      const auto launch = [&]<uint32_t kClusterSize>() {
        const auto kernel = topk_candidates_cluster_kernel<kUsePDL, kClusterSize>;
        const auto kernel_ptr = reinterpret_cast<const void*>(kernel);
        runtime::init_per_device(device_.unwrap(), [kernel_ptr] {
          CHECK_CUDA(
              ::cudaFuncSetAttribute(
                  kernel_ptr,
                  ::cudaFuncAttributeMaxDynamicSharedMemorySize,
                  static_cast<int>(kMaxTopK * sizeof(int32_t))));
        });
        LaunchKernel({rows, kClusterSize}, kBlockSize, device_.unwrap(), kMaxTopK * sizeof(int32_t))
            .config({.use_pdl = kUsePDL, .cluster_dim = dim3{1, kClusterSize}})
            .launch(kernel, params, floor);
      };
      switch (cluster_size) {
        case 2:
          return launch.template operator()<2>();
        case 4:
          return launch.template operator()<4>();
        default:
          RuntimeCheck(false, "cluster_size must be 0, 2 or 4, got ", cluster_size);
      }
    }
#else
    RuntimeCheck(cluster_size == 0, "the cluster candidate top-k needs sm90 / sm100");
    static_cast<void>(cluster_floor);
#endif
    LaunchKernel(rows, kBlockSize, device_.unwrap())
        .config({.use_pdl = kUsePDL})
        .launch(topk_candidates_kernel<kUsePDL>, params);
  }

  /**
   * \brief Packed (DSA extend prefill) variant of `transform_paged`: per-row
   * window inside one batch-global score buffer, page-table output, no plan.
   *
   * `scores` is written in place exactly like `transform_ragged` does, so rows
   * must not overlap and the buffer must have no consumer after this call.
   *
   * `row_to_batch` absent means the page table is indexed by score row; present,
   * it maps each score row onto the table row of the request it belongs to,
   * which is what prefill needs (one request expands into many query rows).
   */
  static void transform_packed(
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::TensorView row_starts,
      const tvm::ffi::TensorView page_table,
      const tvm::ffi::TensorView page_indices,
      const uint32_t page_size,
      const tvm::ffi::Optional<tvm::ffi::TensorView> row_to_batch) {
    using namespace host;
    auto B = SymbolicSize{"batch_size"};
    auto L = SymbolicSize{"max_seq_len"};
    auto S = SymbolicSize{"score_stride"};
    auto R = SymbolicSize{"page_table_rows"};
    auto K = SymbolicSize{"topk"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, L})  // score
        .with_strides({S, 1})
        .with_dtype<score_t>()
        .with_device(device_)
        .verify(scores);
    TensorMatcher({B})  // seq_lens
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(seq_lens);
    TensorMatcher({B})  // row_starts
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(row_starts);
    TensorMatcher({R, -1})  // page_table
        .with_strides({-1, 1})
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(page_table);
    TensorMatcher({B, K})  // page_indices
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(page_indices);
    const int32_t* row_to_batch_ptr = nullptr;
    if (row_to_batch.has_value()) {
      TensorMatcher({B})  // row_to_batch
          .with_dtype<int32_t>()
          .with_device(device_)
          .verify(row_to_batch.value());
      row_to_batch_ptr = static_cast<const int32_t*>(row_to_batch.value().data_ptr());
    } else {
      RuntimeCheck(R.unwrap() == B.unwrap(), "page_table must have one row per score row unless row_to_batch is given");
    }

    RuntimeCheck(std::has_single_bit(page_size), "page_size must be power of 2");
    RuntimeCheck(S.unwrap() % 4 == 0, "score_stride must be a multiple of 4 (16-byte vectorized load)");
    // The kernel masks the head of each window in place, so overlapping rows
    // would clobber each other.
    RuntimeCheck(S.unwrap() >= L.unwrap(), "scores rows must not overlap");
    const auto topk = static_cast<uint32_t>(K.unwrap());
    RuntimeCheck(topk > 0 && topk <= kMaxTopK, "topk must be in (0, 2048]");

    const auto params = TopKPackedParams{
        .scores = static_cast<score_t*>(scores.data_ptr()),
        .seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
        .row_starts = static_cast<const int32_t*>(row_starts.data_ptr()),
        .row_to_batch = row_to_batch_ptr,
        .page_table = static_cast<const int32_t*>(page_table.data_ptr()),
        .page_indices = static_cast<int32_t*>(page_indices.data_ptr()),
        .score_stride = S.unwrap(),
        .page_table_stride = page_table.stride(0),
        .topk = topk,
        .page_bits = static_cast<uint32_t>(std::countr_zero(page_size)),
    };
    LaunchKernel(static_cast<uint32_t>(B.unwrap()), kBlockSize, device_.unwrap())
        .config({.use_pdl = kUsePDL})
        .launch(topk_packed_kernel<kUsePDL>, params);
  }
};

}  // namespace SGL_TOPK_MODE_NAMESPACE

}  // namespace sglang
