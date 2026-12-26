// SM100/SM103 BLOCK_Q=6 (UMMA_N=192) MXFP4 paged MQA logits kernel.
// Eliminates the 2-Q-block KV-reuse pipeline bubble for 5-6 token speculative verify batches.
#pragma once

#include <sgl_kernel/once.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>
#include <sgl_kernel/ptx/tcgen05.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>
#include <cuda.h>
#include <cudaTypedefs.h>

namespace sglang {

namespace device::fp4_paged_mqa_bq6 {

using tcgen05 = device::ptx::TCGen05<1>;

inline constexpr uint32_t kNumHeads = 32u;
inline constexpr uint32_t kHeadDim = 128u;
inline constexpr uint32_t kKeyBytes = kHeadDim / 2u;  // 64B packed E2M1
inline constexpr uint32_t kPageKV = 64u;
inline constexpr uint32_t kBlockQ = 6u;
inline constexpr uint32_t kUmmaM = 128u;
inline constexpr uint32_t kUmmaN = kBlockQ * kNumHeads;  // 192
inline constexpr uint32_t kNumMathWG = 2u;
inline constexpr uint32_t kSplitKV = kNumMathWG * kUmmaM;          // 256
inline constexpr uint32_t kNumPagesPerSplit = kSplitKV / kPageKV;  // 4
inline constexpr uint32_t kNumQStages = 2u;
inline constexpr uint32_t kNumKVStages = 10u;
inline constexpr uint32_t kSplitsPerChunk = kNumKVStages;  // full SMEM+TMEM KV ring reuse if num_q_blocks > 1
inline constexpr uint32_t kNumTmemStages = kNumMathWG;     // 2
inline constexpr uint32_t kNumSpecThreads = 128u;
inline constexpr uint32_t kNumMathThreads = kNumMathWG * 128u;              // 256
inline constexpr uint32_t kNumThreads = kNumSpecThreads + kNumMathThreads;  // 384

inline constexpr uint32_t kUtccpElems = 128u;
inline constexpr uint32_t kNumSFQ = ((kUmmaN + kUtccpElems - 1u) / kUtccpElems) * kUtccpElems;  // 256
inline constexpr uint32_t kNumSFKV = kSplitKV;                                                  // 256
inline constexpr uint32_t kSFQColsPerStage = kNumSFQ / 32u;                                     // 8
inline constexpr uint32_t kSFKVColsPerStage = kNumSFKV / 32u;                                   // 8

// TMEM layout: [0, 384) accum (2 x 192), [384, 400) SF_Q (2 x 8), [400, 480) SF_KV (10 x 8) -> 480 <= 512.
inline constexpr uint32_t kTmemAccumCols = kUmmaN * kNumTmemStages;                     // 384
inline constexpr uint32_t kTmemSFQCol = kTmemAccumCols;                                 // 384
inline constexpr uint32_t kTmemSFKVCol = kTmemSFQCol + kNumQStages * kSFQColsPerStage;  // 400
inline constexpr uint32_t kTmemAllocCols = 512u;
static_assert(kTmemSFKVCol + kNumKVStages * kSFKVColsPerStage <= kTmemAllocCols);

inline constexpr uint32_t kQStageBytes = kUmmaN * kKeyBytes;                                       // 12288 B
inline constexpr uint32_t kKVStageBytes = kSplitKV * kKeyBytes;                                    // 16384 B
inline constexpr uint32_t kWeightElemsPerRow = 32u;                                                // 64B (16B aligned)
inline constexpr uint32_t kWeightStageElems = ((kBlockQ * kWeightElemsPerRow + 63u) / 64u) * 64u;  // 192 -> 256 (512B)

struct alignas(512) SharedStorage {
  alignas(512) uint8_t smem_q[kNumQStages][kQStageBytes];
  alignas(512) uint8_t smem_kv[kNumKVStages][kKVStageBytes];
  alignas(128) uint32_t smem_sf_q[kNumQStages][kNumSFQ];
  alignas(128) uint32_t smem_sf_kv[kNumKVStages][kNumSFKV];
  alignas(128) bf16_t smem_weights[kNumQStages][kWeightStageElems];
  uint64_t full_q_bar[kNumQStages];
  uint64_t full_sf_q_bar[kNumQStages];
  uint64_t empty_q_bar[kNumQStages];
  uint64_t full_kv_bar[kNumKVStages];
  uint64_t full_sf_kv_bar[kNumKVStages];
  uint64_t empty_kv_bar[kNumKVStages];
  uint64_t full_tmem_bar[kNumTmemStages];
  uint64_t empty_tmem_bar[kNumTmemStages];
  uint32_t tmem_base;
};

static_assert(sizeof(SharedStorage) <= 228u * 1024u);

struct PagedMqaBq6Params {
  CUtensorMap tmap_q;
  CUtensorMap tmap_sf_q;
  CUtensorMap tmap_kv;
  CUtensorMap tmap_sf_kv;
  CUtensorMap tmap_weights;
  uint32_t const* __restrict__ context_lens;
  uint32_t const* __restrict__ indices;
  uint32_t const* __restrict__ block_table;
  uint32_t const* __restrict__ schedule_meta;
  bf16_t* __restrict__ logits;
  uint32_t num_q_tokens_total;
  uint32_t logits_stride;
  uint32_t block_table_stride;
};

template <uint32_t kNumRegs>
SGL_DEVICE void setmaxnreg_inc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kNumRegs));
}

template <uint32_t kNumRegs>
SGL_DEVICE void setmaxnreg_dec() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kNumRegs));
}

SGL_DEVICE bf16x2_t cvt_relu_bf16x2_f32(float2 const v) {
  bf16x2_t packed;
  asm volatile("cvt.rn.relu.bf16x2.f32 %0, %1, %2;" : "=r"(*reinterpret_cast<uint32_t*>(&packed)) : "f"(v.y), "f"(v.x));
  return packed;
}

SGL_DEVICE void st_global_low_bf16(bf16_t* const ptr, bf16x2_t const val) {
  uint32_t const bits = *reinterpret_cast<uint32_t const*>(&val);
  uint16_t const lo = static_cast<uint16_t>(bits & 0xFFFFu);
  asm volatile("st.global.u16 [%0], %1;" ::"l"(ptr), "h"(lo) : "memory");
}

SGL_DEVICE void cp_async_bulk_tensor_3d_hint(
    void* const dst,
    CUtensorMap const* const tmap,
    int32_t const x,
    int32_t const y,
    int32_t const z,
    uint64_t* const bar,
    uint64_t const policy) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3, %4}], [%5], %6;" ::"r"(ptx::to_shared(dst)),
      "l"(tmap),
      "r"(x),
      "r"(y),
      "r"(z),
      "r"(ptx::to_shared(bar)),
      "l"(policy)
      : "memory");
}

SGL_DEVICE void tma_gather4_hint(
    void* const dst,
    CUtensorMap const* const tmap,
    int32_t const x,
    int4 const y_coords,
    uint64_t* const bar,
    uint64_t const policy) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;" ::"r"(ptx::to_shared(dst)),
      "l"(tmap),
      "r"(x),
      "r"(y_coords.x),
      "r"(y_coords.y),
      "r"(y_coords.z),
      "r"(y_coords.w),
      "r"(ptx::to_shared(bar)),
      "l"(policy)
      : "memory");
}

SGL_DEVICE void mbar_arrive_count(uint64_t* const bar, uint32_t const count) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" ::"r"(ptx::to_shared(bar)), "r"(count) : "memory");
}

SGL_DEVICE uint32_t ld_shared_u32(void const* const ptr) {
  uint32_t val;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(val) : "r"(ptx::to_shared(ptr)));
  return val;
}

SGL_DEVICE void
st_shared_v4_u32(void* const ptr, uint32_t const a, uint32_t const b, uint32_t const c, uint32_t const d) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(ptx::to_shared(ptr)), "r"(a), "r"(b), "r"(c), "r"(d)
               : "memory");
}

template <uint32_t kNumStages>
struct Ring {
  uint32_t stage = 0u;
  uint32_t phase = 0u;

  SGL_DEVICE void advance(uint32_t const step = 1u) {
    stage += step;
    if (stage >= kNumStages) {
      stage -= kNumStages;
      phase ^= 1u;
    }
  }
};

struct Task {
  uint32_t q_token_base;
  uint32_t num_q_tokens;
  uint32_t kv_token_base;
  uint32_t num_kv_splits;
  bool kv_shared_with_prev;
  bool single_q_block;
};

struct RequestInfo {
  uint32_t q_token_start;
  uint32_t num_q_tokens;
  uint32_t num_q_blocks;
  uint32_t num_kv_splits;
  uint32_t num_kv_pages;

  SGL_DEVICE static RequestInfo from_q_token(
      uint32_t const q_token_idx,
      uint32_t const num_q_tokens_total,
      uint32_t const* const context_lens,
      uint32_t const* const indices) {
    uint32_t const req_id = indices[q_token_idx];
    uint32_t context_len = context_lens[q_token_idx];
    uint32_t q_end = q_token_idx + 1u;
    while (q_end < num_q_tokens_total && indices[q_end] == req_id) {
      context_len = max(context_len, context_lens[q_end]);
      ++q_end;
    }
    uint32_t const nq = q_end - q_token_idx;
    return RequestInfo{
        .q_token_start = q_token_idx,
        .num_q_tokens = nq,
        .num_q_blocks = (nq + kBlockQ - 1u) / kBlockQ,
        .num_kv_splits = (context_len + kSplitKV - 1u) / kSplitKV,
        .num_kv_pages = (context_len + kPageKV - 1u) / kPageKV,
    };
  }

  SGL_DEVICE void get_q_block_span(uint32_t const q_block_idx, uint32_t& tok_off, uint32_t& ntok) const {
    uint32_t const base = num_q_tokens / num_q_blocks;
    uint32_t const rem = num_q_tokens % num_q_blocks;
    tok_off = q_block_idx * base + (q_block_idx < rem ? q_block_idx : rem);
    ntok = base + (q_block_idx < rem ? 1u : 0u);
  }
};

struct Scheduler {
  uint32_t num_q_tokens_total;
  uint32_t const* context_lens;
  uint32_t const* indices;
  uint32_t const* block_table;
  uint32_t block_table_stride;
  uint32_t end_q_token_idx;
  uint32_t end_kv_split_idx;

  RequestInfo current;
  uint32_t current_kv_split_base;
  uint32_t current_q_block;

  uint32_t const* task_bt_row;
  uint32_t task_num_kv_pages;
  uint32_t cached_page_base;
  uint32_t cached_page_coord;

  SGL_DEVICE Scheduler(uint32_t const sm_idx, PagedMqaBq6Params const& p)
      : num_q_tokens_total(p.num_q_tokens_total),
        context_lens(p.context_lens),
        indices(p.indices),
        block_table(p.block_table),
        block_table_stride(p.block_table_stride) {
    uint2 const start = reinterpret_cast<uint2 const*>(p.schedule_meta)[sm_idx];
    uint2 const end = reinterpret_cast<uint2 const*>(p.schedule_meta)[sm_idx + 1u];
    end_q_token_idx = end.x;
    end_kv_split_idx = end.y;
    current.q_token_start = start.x;
    current_kv_split_base = start.y;
    current_q_block = 0u;
    if (has_work()) {
      current = RequestInfo::from_q_token(start.x, num_q_tokens_total, context_lens, indices);
    }
  }

  SGL_DEVICE bool has_work() const {
    return current.q_token_start < num_q_tokens_total &&
           (current.q_token_start != end_q_token_idx || current_kv_split_base < end_kv_split_idx);
  }

  SGL_DEVICE bool next_q_block(Task& task) {
    if (!has_work()) return false;
    uint32_t const upper = (current.q_token_start == end_q_token_idx) ? end_kv_split_idx : current.num_kv_splits;
    uint32_t const remaining = upper - current_kv_split_base;
    uint32_t tok_off = 0u;
    current.get_q_block_span(current_q_block, tok_off, task.num_q_tokens);
    task.q_token_base = current.q_token_start + tok_off;
    task.kv_token_base = current_kv_split_base * kSplitKV;
    task.single_q_block = (current.num_q_blocks == 1u);
    task.num_kv_splits = task.single_q_block ? remaining : (remaining < kSplitsPerChunk ? remaining : kSplitsPerChunk);
    task.kv_shared_with_prev = (current_q_block > 0u);
    task_bt_row = block_table + static_cast<uint64_t>(current.q_token_start) * block_table_stride;
    task_num_kv_pages = current.num_kv_pages;
    cached_page_base = 0xFFFFFFFFu;

    if (++current_q_block == current.num_q_blocks) {
      current_q_block = 0u;
      current_kv_split_base += task.num_kv_splits;
      if (current_kv_split_base >= upper && current.q_token_start != end_q_token_idx) {
        current.q_token_start += current.num_q_tokens;
        current_kv_split_base = 0u;
        if (has_work()) {
          current = RequestInfo::from_q_token(current.q_token_start, num_q_tokens_total, context_lens, indices);
        }
      }
    }
    return true;
  }

  SGL_DEVICE bool next_q_block(Task& task, uint32_t (&seq_k_end)[kBlockQ], uint32_t const lane_id) {
    if (!next_q_block(task)) return false;
    uint32_t const row_idx =
        (task.q_token_base + lane_id < num_q_tokens_total) ? (task.q_token_base + lane_id) : (num_q_tokens_total - 1u);
    uint32_t const lane_end = (lane_id < kBlockQ) ? context_lens[row_idx] : 0u;
#pragma unroll
    for (uint32_t i = 0u; i < kBlockQ; ++i) {
      seq_k_end[i] = __shfl_sync(0xFFFFFFFFu, lane_end, static_cast<int32_t>(i));
    }
    return true;
  }

  SGL_DEVICE void get_kv_page_coords(
      Task const& task,
      uint32_t const kv_split_idx,
      uint32_t const lane_id,
      int32_t (&page_coords)[kNumPagesPerSplit]) {
    uint32_t const page_base = task.kv_token_base / kPageKV + kv_split_idx * kNumPagesPerSplit;
    if (page_base < cached_page_base || page_base + kNumPagesPerSplit > cached_page_base + 32u) {
      uint32_t const page_off = page_base + lane_id;
      cached_page_base = page_base;
      cached_page_coord = (page_off < task_num_kv_pages) ? task_bt_row[page_off] : 0u;
    }
#pragma unroll
    for (uint32_t p = 0u; p < kNumPagesPerSplit; ++p) {
      uint32_t const src_lane = page_base - cached_page_base + p;
      page_coords[p] =
          static_cast<int32_t>(__shfl_sync(0xFFFFFFFFu, cached_page_coord, static_cast<int32_t>(src_lane)));
    }
  }
};

template <uint32_t kNumChunks>
SGL_DEVICE void transpose_sf(uint32_t* const smem_ptr, uint32_t const lane_id) {
#pragma unroll
  for (uint32_t c = 0u; c < kNumChunks; ++c) {
    uint32_t* const base = smem_ptr + c * kUtccpElems;
    uint32_t v0 = ld_shared_u32(base + 0u * 32u + lane_id);
    uint32_t v1 = ld_shared_u32(base + 1u * 32u + lane_id);
    uint32_t v2 = ld_shared_u32(base + 2u * 32u + lane_id);
    uint32_t v3 = ld_shared_u32(base + 3u * 32u + lane_id);
    __syncwarp();
    st_shared_v4_u32(base + lane_id * 4u, v0, v1, v2, v3);
  }
}

template <uint32_t kCandidate, typename Fn>
SGL_DEVICE void dispatch_num_tokens(uint32_t const ntok, Fn&& fn) {
  if constexpr (kCandidate <= 1u) {
    fn(std::integral_constant<uint32_t, 1u>{});
  } else if (ntok >= kCandidate) {
    fn(std::integral_constant<uint32_t, kCandidate>{});
  } else {
    dispatch_num_tokens<kCandidate - 1u>(ntok, static_cast<Fn&&>(fn));
  }
}

// Metadata kernel: single CTA computes request runs, balanced split cost prefix sums, and per-SM start/end boundaries.
template <uint32_t kNumThreadsMeta>
__global__ __launch_bounds__(kNumThreadsMeta, 1) void sm100_fp4_paged_mqa_logits_metadata_bq6_kernel(
    uint32_t const num_q_tokens_total,
    uint32_t const num_sms,
    uint32_t const* __restrict__ context_lens,
    uint32_t const* __restrict__ indices,
    uint32_t* __restrict__ schedule_meta) {
  constexpr uint32_t kNumWarps = kNumThreadsMeta / 32u;
  uint32_t const tid = threadIdx.x;
  uint32_t const lane = tid & 31u;
  uint32_t const wid = tid >> 5u;

  PDLWaitPrimary<true>();
  if (wid == 0u && warp::elect_one_lane()) {
    PDLTriggerSecondary<true>();
  }

  extern __shared__ uint32_t smem[];
  uint32_t* const req_starts = smem;                           // [num_q_tokens_total]
  uint32_t* const req_work = req_starts + num_q_tokens_total;  // [num_q_tokens_total]
  uint32_t* const warp_sums = req_work + num_q_tokens_total;   // [kNumWarps]
  uint32_t* const num_reqs_shared = warp_sums + kNumWarps;     // [1]

  auto const cta_exclusive_sum = [&](uint32_t const val) -> uint32_t {
    uint32_t const w_inc = warp::inclusive_sum(val, lane);
    if (lane == 31u) warp_sums[wid] = w_inc;
    __syncthreads();
    uint32_t const peer = (lane < kNumWarps) ? warp_sums[lane] : 0u;
    uint32_t const w_prefix = warp::reduce_sum(lane < wid ? peer : 0u);
    __syncthreads();
    return w_prefix + w_inc - val;
  };

  uint32_t const toks_per_thread = ((num_q_tokens_total + kNumThreadsMeta * 2u - 1u) / (kNumThreadsMeta * 2u)) * 2u;
  uint32_t const tb = min(tid * toks_per_thread, num_q_tokens_total);
  uint32_t const te = min(tb + toks_per_thread, num_q_tokens_total);

  auto const scan_starts = [&](auto&& on_start) {
    uint32_t prev = (tb > 0u && tb < te) ? indices[tb - 1u] : 0u;
    for (uint32_t t = tb; t < te; ++t) {
      uint32_t const cur = indices[t];
      if (t == 0u || cur != prev) on_start(t);
      prev = cur;
    }
  };

  uint32_t my_cnt = 0u;
  scan_starts([&](uint32_t const) { ++my_cnt; });
  uint32_t r_idx = cta_exclusive_sum(my_cnt);
  scan_starts([&](uint32_t const t) { req_starts[r_idx++] = t; });
  if (tid == kNumThreadsMeta - 1u) {
    *num_reqs_shared = r_idx;
  }
  __syncthreads();
  uint32_t const num_reqs = *num_reqs_shared;

  auto const get_req = [&](uint32_t const r, uint32_t& q_start, uint32_t& nq, uint32_t& context_len) {
    q_start = req_starts[r];
    uint32_t const q_end = (r + 1u < num_reqs) ? req_starts[r + 1u] : num_q_tokens_total;
    nq = q_end - q_start;
    context_len = 0u;
    for (uint32_t t = q_start; t < q_end; ++t) {
      context_len = max(context_len, context_lens[t]);
    }
  };

  auto const split_cost = [](uint32_t const nq) -> uint32_t {
    return 2u * kBlockQ * ((nq + kBlockQ - 1u) / kBlockQ) + nq;
  };

  auto const prefix_scan_smem = [&](uint32_t* const arr, uint32_t const n) {
    uint32_t const per_t = ((n + kNumThreadsMeta - 1u) / kNumThreadsMeta) | 1u;
    uint32_t const lo = min(tid * per_t, n);
    uint32_t const hi = min(lo + per_t, n);
    uint32_t acc = 0u;
    for (uint32_t i = lo; i < hi; ++i) {
      acc += arr[i];
      arr[i] = acc;
    }
    uint32_t const off = cta_exclusive_sum(acc);
    for (uint32_t i = lo; i < hi; ++i) {
      arr[i] += off;
    }
    __syncthreads();
  };

  constexpr uint32_t kOverflowFlag = 0x80000000u;
  bool overflow = false;
  for (uint32_t r = tid; r < num_reqs; r += kNumThreadsMeta) {
    uint32_t qs = 0u, nq = 0u, context_len = 0u;
    get_req(r, qs, nq, context_len);
    uint64_t const c = static_cast<uint64_t>((context_len + kSplitKV - 1u) / kSplitKV) * split_cost(nq);
    req_work[r] = static_cast<uint32_t>(c);
    overflow |= (c > 0xFFFFFFFFull);
  }
  __syncthreads();
  if (num_reqs > 0u) prefix_scan_smem(req_work, num_reqs);
  for (uint32_t r = tid + 1u; r < num_reqs; r += kNumThreadsMeta) {
    overflow |= (req_work[r] < req_work[r - 1u]);
  }
  if (overflow) atomicOr(num_reqs_shared, kOverflowFlag);
  __syncthreads();

  bool const use_tok_cost = ((*num_reqs_shared) & kOverflowFlag) != 0u;
  if (use_tok_cost) {
    for (uint32_t r = tid; r < num_reqs; r += kNumThreadsMeta) {
      uint32_t qs = 0u, nq = 0u, context_len = 0u;
      get_req(r, qs, nq, context_len);
      req_work[r] = ((context_len + kSplitKV - 1u) / kSplitKV) * nq;
    }
    __syncthreads();
    if (num_reqs > 0u) prefix_scan_smem(req_work, num_reqs);
  }

  uint32_t const total_cost = (num_reqs > 0u) ? req_work[num_reqs - 1u] : 0u;
  uint32_t const cost_per_sm = total_cost / num_sms;
  uint32_t const cost_rem = total_cost % num_sms;

  for (uint32_t sm = tid; sm <= num_sms; sm += kNumThreadsMeta) {
    uint32_t const target = sm * cost_per_sm + (sm < cost_rem ? sm : cost_rem);
    uint32_t lo = 0u, hi = num_reqs;
    while (lo < hi) {
      uint32_t const mid = (lo + hi) >> 1u;
      if (req_work[mid] <= target) {
        lo = mid + 1u;
      } else {
        hi = mid;
      }
    }
    uint32_t q_tok = num_q_tokens_total;
    uint32_t kv_split = 0u;
    if (lo < num_reqs) {
      uint32_t const before = (lo == 0u) ? 0u : req_work[lo - 1u];
      uint32_t nq = 0u, context_len = 0u;
      get_req(lo, q_tok, nq, context_len);
      uint32_t const unit = use_tok_cost ? nq : split_cost(nq);
      kv_split = (target - before) / unit;
    }
    reinterpret_cast<uint2*>(schedule_meta)[sm] = make_uint2(q_tok, kv_split);
  }
}

__global__ __launch_bounds__(kNumThreads, 1) void sm100_fp4_paged_mqa_logits_bq6_kernel(
    __grid_constant__ PagedMqaBq6Params const params) {
  uint32_t const sm_idx = blockIdx.x;
  uint32_t const warp_id = threadIdx.x >> 5u;
  uint32_t const lane_id = threadIdx.x & 31u;
  constexpr uint32_t kSpecWarpStart = kNumMathWG * 4u;  // 8

  extern __shared__ uint8_t smem_raw[];
  auto& smem = *reinterpret_cast<SharedStorage*>(smem_raw);

  if (warp_id == kSpecWarpStart && warp::elect_one_lane()) {
    ptx::prefetch_tensormap(&params.tmap_q);
    ptx::prefetch_tensormap(&params.tmap_sf_q);
    ptx::prefetch_tensormap(&params.tmap_weights);
    ptx::prefetch_tensormap(&params.tmap_kv);
    ptx::prefetch_tensormap(&params.tmap_sf_kv);
  }

  if (warp_id == kSpecWarpStart + 1u && warp::elect_one_lane()) {
#pragma unroll
    for (uint32_t i = 0u; i < kNumQStages; ++i) {
      ptx::mbar_init(&smem.full_q_bar[i], 2u);
      ptx::mbar_init(&smem.full_sf_q_bar[i], 1u);
      ptx::mbar_init(&smem.empty_q_bar[i], kNumMathThreads + 32u);
    }
#pragma unroll
    for (uint32_t i = 0u; i < kNumKVStages; ++i) {
      ptx::mbar_init(&smem.full_kv_bar[i], 3u);
      ptx::mbar_init(&smem.full_sf_kv_bar[i], 1u);
      ptx::mbar_init(&smem.empty_kv_bar[i], 1u);
    }
#pragma unroll
    for (uint32_t i = 0u; i < kNumTmemStages; ++i) {
      ptx::mbar_init(&smem.full_tmem_bar[i], 1u);
      ptx::mbar_init(&smem.empty_tmem_bar[i], 128u);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncwarp();

  if (warp_id == kSpecWarpStart + 2u) {
    tcgen05::alloc(&smem.tmem_base, kTmemAllocCols);
  }
  __syncthreads();
  uint32_t const tmem_base = ld_shared_u32(&smem.tmem_base);

  constexpr uint32_t kSpecRegs = 56u;
  constexpr uint32_t kMathRegs = 224u;

  PDLWaitPrimary<true>();

  auto const reuses_kv = [](Task const& t) -> bool { return t.kv_shared_with_prev && t.num_kv_splits == kNumKVStages; };

  auto const produce_kv = [&]<bool kIsSFProducer>() {
    Scheduler sched(sm_idx, params);
    Ring<kNumQStages> q_ring;
    Ring<kNumKVStages> kv_ring;
    uint64_t const evict_first = ptx::createpolicy_evict_first();
    constexpr uint64_t kEvictNormal = 0x1000000000000000ull;

    Task task;
    while (sched.next_q_block(task)) {
      bool const reuse = reuses_kv(task);
      uint64_t const kv_policy = task.single_q_block ? evict_first : kEvictNormal;

      if constexpr (kIsSFProducer) {
        uint32_t const qs = q_ring.stage;
        uint32_t const qp = q_ring.phase;
        q_ring.advance();
        if (warp::elect_one_lane()) {
          ptx::mbar_wait_parity(&smem.empty_q_bar[qs], qp ^ 1u);
          ptx::cp_async_bulk_tensor_2d(
              smem.smem_sf_q[qs],
              &params.tmap_sf_q,
              0,
              static_cast<int32_t>(task.q_token_base),
              &smem.full_sf_q_bar[qs]);
          ptx::mbar_arrive_expect_tx(&smem.full_sf_q_bar[qs], kUmmaN * static_cast<uint32_t>(sizeof(uint32_t)));
          ptx::cp_async_bulk_tensor_2d(
              smem.smem_q[qs],
              &params.tmap_q,
              0,
              static_cast<int32_t>(task.q_token_base * kNumHeads),
              &smem.full_q_bar[qs]);
          ptx::cp_async_bulk_tensor_2d(
              smem.smem_weights[qs],
              &params.tmap_weights,
              0,
              static_cast<int32_t>(task.q_token_base),
              &smem.full_q_bar[qs]);
          ptx::mbar_arrive_expect_tx(
              &smem.full_q_bar[qs],
              kQStageBytes + kBlockQ * kWeightElemsPerRow * static_cast<uint32_t>(sizeof(bf16_t)));
        }
        __syncwarp();
      }

#pragma unroll 1
      for (uint32_t s = 0u; s < task.num_kv_splits; ++s) {
        uint32_t const ks = kv_ring.stage;
        uint32_t const kp = kv_ring.phase;
        kv_ring.advance();

        if (reuse) {
          if (warp::elect_one_lane()) {
            ptx::mbar_wait_parity(&smem.empty_kv_bar[ks], kp ^ 1u);
            if constexpr (kIsSFProducer) {
              ptx::mbar_arrive(&smem.full_sf_kv_bar[ks]);
              ptx::mbar_arrive(&smem.full_kv_bar[ks]);
            } else {
              ptx::mbar_arrive(&smem.full_kv_bar[ks]);
            }
          }
          __syncwarp();
          continue;
        }

        int32_t page_coords[kNumPagesPerSplit];
        sched.get_kv_page_coords(task, s, lane_id, page_coords);
        if (warp::elect_one_lane()) {
          ptx::mbar_wait_parity(&smem.empty_kv_bar[ks], kp ^ 1u);
          if constexpr (kIsSFProducer) {
            int4 const coords = make_int4(page_coords[0], page_coords[1], page_coords[2], page_coords[3]);
            tma_gather4_hint(smem.smem_sf_kv[ks], &params.tmap_sf_kv, 0, coords, &smem.full_sf_kv_bar[ks], kv_policy);
            ptx::mbar_arrive_expect_tx(&smem.full_sf_kv_bar[ks], kNumSFKV * static_cast<uint32_t>(sizeof(uint32_t)));
            // Share KV TMA issue: SF producer issues page 0, KV producer issues pages 1..3.
            cp_async_bulk_tensor_3d_hint(
                smem.smem_kv[ks], &params.tmap_kv, 0, 0, page_coords[0], &smem.full_kv_bar[ks], kv_policy);
            ptx::mbar_arrive_expect_tx(&smem.full_kv_bar[ks], kPageKV * kKeyBytes);
          } else {
            ptx::mbar_arrive_expect_tx(&smem.full_kv_bar[ks], (kNumPagesPerSplit - 1u) * kPageKV * kKeyBytes);
#pragma unroll
            for (uint32_t p = 1u; p < kNumPagesPerSplit; ++p) {
              cp_async_bulk_tensor_3d_hint(
                  smem.smem_kv[ks] + p * kPageKV * kKeyBytes,
                  &params.tmap_kv,
                  0,
                  0,
                  page_coords[p],
                  &smem.full_kv_bar[ks],
                  kv_policy);
            }
          }
        }
        __syncwarp();
      }
    }
  };

  if (warp_id == kSpecWarpStart) {
    setmaxnreg_dec<kSpecRegs>();
    produce_kv.template operator()<true>();
  } else if (warp_id == kSpecWarpStart + 1u) {
    setmaxnreg_dec<kSpecRegs>();
    produce_kv.template operator()<false>();
  } else if (warp_id == kSpecWarpStart + 2u) {
    setmaxnreg_dec<kSpecRegs>();
    Scheduler sched(sm_idx, params);
    Ring<kNumQStages> q_ring;
    Ring<kNumKVStages> kv_ring;
    Task task;
    while (sched.next_q_block(task)) {
      bool const reuse = reuses_kv(task);
      uint32_t const qs = q_ring.stage;
      uint32_t const qp = q_ring.phase;
      q_ring.advance();

      ptx::mbar_wait_parity(&smem.full_sf_q_bar[qs], qp);
      tcgen05::fence_after_thread_sync();
      transpose_sf<kNumSFQ / kUtccpElems>(smem.smem_sf_q[qs], lane_id);
      ptx::fence_proxy_async_shared();
      __syncwarp();
      if (warp::elect_one_lane()) {
#pragma unroll
        for (uint32_t c = 0u; c < kNumSFQ / kUtccpElems; ++c) {
          tcgen05::cp_32x128b_warpx4(
              tmem_base + kTmemSFQCol + qs * kSFQColsPerStage + c * 4u,
              tcgen05::make_desc_sf_chunk(smem.smem_sf_q[qs] + c * kUtccpElems).bits);
        }
        tcgen05::fence_before_thread_sync();
        ptx::mbar_arrive(&smem.full_q_bar[qs]);
      }
      __syncwarp();

#pragma unroll 1
      for (uint32_t s = 0u; s < task.num_kv_splits; ++s) {
        uint32_t const ks = kv_ring.stage;
        uint32_t const kp = kv_ring.phase;
        kv_ring.advance();

        ptx::mbar_wait_parity(&smem.full_sf_kv_bar[ks], kp);
        tcgen05::fence_after_thread_sync();
        if (reuse) {
          if (warp::elect_one_lane()) {
            tcgen05::fence_before_thread_sync();
            ptx::mbar_arrive(&smem.full_kv_bar[ks]);
          }
          __syncwarp();
          continue;
        }
        transpose_sf<kNumSFKV / kUtccpElems>(smem.smem_sf_kv[ks], lane_id);
        ptx::fence_proxy_async_shared();
        __syncwarp();
        if (warp::elect_one_lane()) {
#pragma unroll
          for (uint32_t c = 0u; c < kNumSFKV / kUtccpElems; ++c) {
            tcgen05::cp_32x128b_warpx4(
                tmem_base + kTmemSFKVCol + ks * kSFKVColsPerStage + c * 4u,
                tcgen05::make_desc_sf_chunk(smem.smem_sf_kv[ks] + c * kUtccpElems).bits);
          }
          tcgen05::fence_before_thread_sync();
          ptx::mbar_arrive(&smem.full_kv_bar[ks]);
        }
        __syncwarp();
      }
    }
  } else if (warp_id == kSpecWarpStart + 3u) {
    setmaxnreg_dec<kSpecRegs>();
    if (warp::elect_one_lane()) {
      auto const idesc = tcgen05::make_instr_desc_mxf4<kUmmaM, kUmmaN>();
      uint32_t const idesc_0 = idesc.with_sf_id(0u).bits;
      uint32_t const idesc_1 = idesc.with_sf_id(2u).bits;
      auto const a_desc_0 = tcgen05::make_desc_kmajor_sw64(smem.smem_kv[0]);
      auto const b_desc_0 = tcgen05::make_desc_kmajor_sw64(smem.smem_q[0]);

      Scheduler sched(sm_idx, params);
      Ring<kNumQStages> q_ring;
      Ring<kNumKVStages> kv_ring;
      uint32_t tmem_phase = 0u;

      Task task;
      while (sched.next_q_block(task)) {
        uint32_t const qs = q_ring.stage;
        uint32_t const qp = q_ring.phase;
        q_ring.advance();

        ptx::mbar_wait_parity(&smem.full_q_bar[qs], qp);
        tcgen05::fence_after_thread_sync();
        auto const b_0 = b_desc_0.advance_bytes(qs * kQStageBytes);
        auto const b_1 = b_0.advance_bytes(32u);
        uint32_t const tmem_sfb = tmem_base + kTmemSFQCol + qs * kSFQColsPerStage;

#pragma unroll 1
        for (uint32_t s = 0u; s < task.num_kv_splits; ++s) {
          uint32_t const ks = kv_ring.stage;
          uint32_t const kp = kv_ring.phase;
          kv_ring.advance();

          ptx::mbar_wait_parity(&smem.full_kv_bar[ks], kp);
          auto const a_stage = a_desc_0.advance_bytes(ks * kKVStageBytes);
          uint32_t const tmem_sfa = tmem_base + kTmemSFKVCol + ks * kSFKVColsPerStage;

#pragma unroll
          for (uint32_t wg = 0u; wg < kNumMathWG; ++wg) {
            ptx::mbar_wait_parity(&smem.empty_tmem_bar[wg], tmem_phase ^ 1u);
            tcgen05::fence_after_thread_sync();
            auto const a_0 = a_stage.advance_bytes(wg * kUmmaM * kKeyBytes);
            auto const a_1 = a_0.advance_bytes(32u);
            tcgen05::mma_mxf4_ss(
                tmem_base + wg * kUmmaN, a_0.bits, b_0.bits, idesc_0, tmem_sfa + wg * 4u, tmem_sfb, 0u);
            tcgen05::mma_mxf4_ss(
                tmem_base + wg * kUmmaN, a_1.bits, b_1.bits, idesc_1, tmem_sfa + wg * 4u, tmem_sfb, 1u);
            tcgen05::commit(&smem.full_tmem_bar[wg]);
          }
          tmem_phase ^= 1u;
          tcgen05::commit(&smem.empty_kv_bar[ks]);
        }
        mbar_arrive_count(&smem.empty_q_bar[qs], 32u);
      }
    }
  } else {
    setmaxnreg_inc<kMathRegs>();

    uint32_t const wg_idx = warp_id >> 2u;
    uint32_t const math_tid = warp_id * 32u + lane_id;
    Scheduler sched(sm_idx, params);
    Ring<kNumQStages> q_ring;
    uint32_t tmem_phase = 0u;

    uint32_t seq_k_end[kBlockQ];
    bf16x2_t weights[kBlockQ][kNumHeads / 2u];

    Task task;
    while (sched.next_q_block(task, seq_k_end, lane_id)) {
      uint32_t const qs = q_ring.stage;
      uint32_t const qp = q_ring.phase;
      q_ring.advance();

      ptx::mbar_wait_parity(&smem.full_q_bar[qs], qp);

      auto const process_q_block = [&](auto const ntok_c) {
        constexpr uint32_t kNumValid = decltype(ntok_c)::value;

        bf16_t* out_bases[kBlockQ];
#pragma unroll
        for (uint32_t i = 0u; i < kNumValid; ++i) {
          out_bases[i] = params.logits + static_cast<uint64_t>(task.q_token_base + i) * params.logits_stride;
          asm volatile("" : "+l"(out_bases[i]));
        }

#pragma unroll
        for (uint32_t i = 0u; i < kNumValid; ++i) {
          uint32_t const* const packed_row =
              reinterpret_cast<uint32_t const*>(smem.smem_weights[qs] + i * kWeightElemsPerRow);
#pragma unroll
          for (uint32_t j = 0u; j < kNumHeads / 2u; ++j) {
            uint32_t const packed = ld_shared_u32(packed_row + j);
            weights[i][j] = *reinterpret_cast<bf16x2_t const*>(&packed);
          }
        }

        auto const reduce_4 = [](float const* const chunk, bf16x2_t const* const w, bf16x2_t& s0, bf16x2_t& s1) {
          s0 = __hfma2(cvt_relu_bf16x2_f32(make_float2(chunk[0], chunk[1])), w[0], s0);
          s1 = __hfma2(cvt_relu_bf16x2_f32(make_float2(chunk[2], chunk[3])), w[1], s1);
        };

        auto const store_tok = [&](uint32_t const i, uint32_t const kv_off, bf16x2_t const s0, bf16x2_t const s1) {
          bf16x2_t const sum = __hadd2_rn(s0, s1);
          bf16x2_t const res = __hadd2_rn(__low2bfloat162(sum), __high2bfloat162(sum));
          if (kv_off < seq_k_end[i]) {
            st_global_low_bf16(out_bases[i] + kv_off, res);
          }
        };

        uint32_t const tmem_col0 = tmem_base + wg_idx * kUmmaN;
        uint32_t const warp_in_wg = warp_id & 3u;
        uint32_t const tmem_row_addr = (warp_in_wg * 32u) << 16u;

#pragma unroll 2
        for (uint32_t s = 0u; s < task.num_kv_splits; ++s) {
          uint32_t const kv_off = task.kv_token_base + s * kSplitKV + math_tid;
          ptx::mbar_wait_parity(&smem.full_tmem_bar[wg_idx], tmem_phase);
          tcgen05::fence_after_thread_sync();
          tmem_phase ^= 1u;

          if constexpr (kNumValid % 2u == 0u) {
            // Pair 2 tokens per TMEM wait_ld to halve fence stalls while keeping registers bounded.
#pragma unroll
            for (uint32_t i = 0u; i < kNumValid; i += 2u) {
              bf16x2_t s0_a = __floats2bfloat162_rn(0.0f, 0.0f);
              bf16x2_t s1_a = __floats2bfloat162_rn(0.0f, 0.0f);
              bf16x2_t s0_b = __floats2bfloat162_rn(0.0f, 0.0f);
              bf16x2_t s1_b = __floats2bfloat162_rn(0.0f, 0.0f);
#pragma unroll
              for (uint32_t c = 0u; c < 2u; ++c) {
                float xa[16];
                float xb[16];
                tcgen05::ld_32x32b<16>(tmem_row_addr | (tmem_col0 + i * kNumHeads + c * 16u), xa);
                tcgen05::ld_32x32b<16>(tmem_row_addr | (tmem_col0 + (i + 1u) * kNumHeads + c * 16u), xb);
                tcgen05::wait_ld();
                if (c == 1u && i + 2u == kNumValid) {
                  tcgen05::fence_before_thread_sync();
                  ptx::mbar_arrive(&smem.empty_tmem_bar[wg_idx]);
                }
#pragma unroll
                for (uint32_t h = 0u; h < 16u; h += 4u) {
                  reduce_4(xa + h, weights[i] + c * 8u + h / 2u, s0_a, s1_a);
                  reduce_4(xb + h, weights[i + 1u] + c * 8u + h / 2u, s0_b, s1_b);
                }
              }
              store_tok(i, kv_off, s0_a, s1_a);
              store_tok(i + 1u, kv_off, s0_b, s1_b);
            }
          } else {
#pragma unroll
            for (uint32_t i = 0u; i < kNumValid; ++i) {
              bf16x2_t s0 = __floats2bfloat162_rn(0.0f, 0.0f);
              bf16x2_t s1 = __floats2bfloat162_rn(0.0f, 0.0f);
#pragma unroll
              for (uint32_t c = 0u; c < 2u; ++c) {
                float x[16];
                tcgen05::ld_32x32b<16>(tmem_row_addr | (tmem_col0 + i * kNumHeads + c * 16u), x);
                tcgen05::wait_ld();
                if (c == 1u && i + 1u == kNumValid) {
                  tcgen05::fence_before_thread_sync();
                  ptx::mbar_arrive(&smem.empty_tmem_bar[wg_idx]);
                }
#pragma unroll
                for (uint32_t h = 0u; h < 16u; h += 4u) {
                  reduce_4(x + h, weights[i] + c * 8u + h / 2u, s0, s1);
                }
              }
              store_tok(i, kv_off, s0, s1);
            }
          }
        }
      };

      dispatch_num_tokens<kBlockQ>(task.num_q_tokens, process_q_block);

      ptx::fence_proxy_async_shared();
      ptx::mbar_arrive(&smem.empty_q_bar[qs]);
    }

    asm volatile("bar.sync 0, %0;" ::"n"(kNumMathThreads) : "memory");
    if (warp_id == 0u) {
      if (warp::elect_one_lane()) {
        PDLTriggerSecondary<true>();
      }
      tcgen05::dealloc(tmem_base, kTmemAllocCols);
    }
  }
}

}  // namespace device::fp4_paged_mqa_bq6

struct SM100Fp4PagedMqaBq6Kernel {
  static void metadata(
      tvm::ffi::TensorView const context_lens,
      tvm::ffi::TensorView const indices,
      tvm::ffi::TensorView const schedule_meta,
      uint32_t const num_sms) {
    using namespace host;
    auto M = SymbolicSize{"num_q_tokens"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({M}).with_dtype<int32_t>().with_device(device_).verify(context_lens);
    TensorMatcher({M}).with_dtype<int32_t>().with_device(device_).verify(indices);
    TensorMatcher({static_cast<int64_t>(num_sms + 1u), 2})
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(schedule_meta);

    constexpr uint32_t kThreads = 256u;
    constexpr uint32_t kWarps = kThreads / 32u;
    uint32_t const num_q = static_cast<uint32_t>(M.unwrap());
    uint32_t const smem_bytes = (2u * num_q + kWarps + 1u) * static_cast<uint32_t>(sizeof(uint32_t));
    DLDevice const dev = device_.unwrap();
    auto const kernel = device::fp4_paged_mqa_bq6::sm100_fp4_paged_mqa_logits_metadata_bq6_kernel<kThreads>;
    if (smem_bytes > 48u * 1024u) {
      runtime::set_max_dynamic_smem(kernel, smem_bytes);
    }
    LaunchKernel(1u, kThreads, dev, smem_bytes)
        .config({.use_pdl = true})
        .launch(
            kernel,
            num_q,
            num_sms,
            static_cast<uint32_t const*>(context_lens.data_ptr()),
            static_cast<uint32_t const*>(indices.data_ptr()),
            static_cast<uint32_t*>(schedule_meta.data_ptr()));
  }

  static void
  run(tvm::ffi::TensorView const q_fp4,
      tvm::ffi::TensorView const q_sf,
      tvm::ffi::TensorView const kv_cache,
      tvm::ffi::TensorView const weights,
      tvm::ffi::TensorView const context_lens,
      tvm::ffi::TensorView const block_table,
      tvm::ffi::TensorView const indices,
      tvm::ffi::TensorView const schedule_meta,
      tvm::ffi::TensorView const logits,
      uint32_t const num_sms) {
    using namespace host;
    namespace impl = device::fp4_paged_mqa_bq6;
    auto M = SymbolicSize{"num_q_tokens"};
    auto P = SymbolicSize{"num_pages"};
    auto BT_S = SymbolicSize{"block_table_stride"};
    auto LS = SymbolicSize{"logits_stride"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();

    TensorMatcher({M, impl::kNumHeads, impl::kKeyBytes})
        .with_dtype<int8_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(q_fp4);
    TensorMatcher({M, impl::kNumHeads}).with_dtype<int32_t>().with_device(device_).ensure_alignment(16).verify(q_sf);
    TensorMatcher({P, impl::kPageKV, 1, impl::kKeyBytes + 4u})
        .with_strides({-1, static_cast<int64_t>(impl::kKeyBytes + 4u), static_cast<int64_t>(impl::kKeyBytes + 4u), 1})
        .with_dtype<uint8_t>()
        .with_device(device_)
        .verify(kv_cache);
    TensorMatcher({M, impl::kNumHeads}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(weights);
    TensorMatcher({M}).with_dtype<int32_t>().with_device(device_).verify(context_lens);
    TensorMatcher({M, -1}).with_strides({BT_S, 1}).with_dtype<int32_t>().with_device(device_).verify(block_table);
    TensorMatcher({M}).with_dtype<int32_t>().with_device(device_).verify(indices);
    TensorMatcher({static_cast<int64_t>(num_sms + 1u), 2})
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(schedule_meta);
    TensorMatcher({M, -1}).with_strides({LS, 1}).with_dtype<bf16_t>().with_device(device_).verify(logits);

    uint32_t const num_q = static_cast<uint32_t>(M.unwrap());
    uint64_t const num_pages = static_cast<uint64_t>(P.unwrap());
    uint64_t const page_stride_bytes = static_cast<uint64_t>(kv_cache.stride(0));
    CHECK_HOST(page_stride_bytes >= impl::kPageKV * (impl::kKeyBytes + 4u));
    CHECK_HOST(page_stride_bytes % 16u == 0u);
    CHECK_HOST(LS.unwrap() % impl::kSplitKV == 0);

    uint8_t const* const kv_base = static_cast<uint8_t const*>(kv_cache.data_ptr());
    uint8_t const* const sf_kv_base = kv_base + impl::kPageKV * impl::kKeyBytes;

    impl::PagedMqaBq6Params params{};
    params.tmap_q = tma::make_map(
        q_fp4.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        {impl::kKeyBytes, static_cast<cuuint64_t>(num_q) * impl::kNumHeads},
        {impl::kKeyBytes},
        {impl::kKeyBytes, impl::kUmmaN},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_64B});
    params.tmap_sf_q = tma::make_map(
        q_sf.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_INT32,
        {impl::kNumHeads, num_q},
        {static_cast<cuuint64_t>(q_sf.stride(0)) * sizeof(int32_t)},
        {impl::kNumHeads, impl::kBlockQ});
    params.tmap_weights = tma::make_map(
        weights.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        {impl::kNumHeads, num_q},
        {static_cast<cuuint64_t>(weights.stride(0)) * sizeof(bf16_t)},
        {impl::kNumHeads, impl::kBlockQ});
    params.tmap_kv = tma::make_map(
        kv_base,
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        {impl::kKeyBytes, impl::kPageKV, num_pages},
        {impl::kKeyBytes, page_stride_bytes},
        {impl::kKeyBytes, impl::kPageKV, 1u},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_64B});
    params.tmap_sf_kv = tma::make_map(
        sf_kv_base,
        CU_TENSOR_MAP_DATA_TYPE_INT32,
        {impl::kPageKV, num_pages},
        {page_stride_bytes},
        {impl::kPageKV, 1u});

    params.context_lens = static_cast<uint32_t const*>(context_lens.data_ptr());
    params.indices = static_cast<uint32_t const*>(indices.data_ptr());
    params.block_table = static_cast<uint32_t const*>(block_table.data_ptr());
    params.schedule_meta = static_cast<uint32_t const*>(schedule_meta.data_ptr());
    params.logits = static_cast<bf16_t*>(logits.data_ptr());
    params.num_q_tokens_total = num_q;
    params.logits_stride = static_cast<uint32_t>(LS.unwrap());
    params.block_table_stride = static_cast<uint32_t>(BT_S.unwrap());

    DLDevice const dev = device_.unwrap();
    auto const kernel = impl::sm100_fp4_paged_mqa_logits_bq6_kernel;
    constexpr uint32_t kSmemBytes = static_cast<uint32_t>(sizeof(impl::SharedStorage));
    init_once(dev.device_id, [&] {
      runtime::set_max_dynamic_smem(kernel, kSmemBytes);
      return 0;
    });
    LaunchKernel(num_sms, impl::kNumThreads, dev, kSmemBytes).config({.use_pdl = true}).launch(kernel, params);
  }
};

}  // namespace sglang
