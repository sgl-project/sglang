// Radix top-k core adapted from https://github.com/tile-ai/tilelang/blob/main/examples/deepseek_v32/topk_selector.py.
// This JIT variant adds pool expansion and page-table/ragged-offset transforms.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstddef>
#include <cstdint>
#ifndef USE_ROCM
#include <cuda_fp16.h>
#if SGL_ARCH_BLACKWELL_OR_GREATER
#include <sgl_kernel/warp.cuh>

#include <cooperative_groups.h>
#endif
#else
#include <hip/hip_fp16.h>
#endif

namespace sglang {
namespace {

#ifndef C10_LIKELY
#define C10_LIKELY(expr) (__builtin_expect(static_cast<bool>(expr), 1))
#endif

#ifndef SGL_GROUP_TOPK
#define SGL_GROUP_TOPK 256
#endif

inline constexpr int kGroupTopK = SGL_GROUP_TOPK;
inline constexpr int kThreadsPerBlock = 1024;

// Keep 4K threshold-bin candidates per round; rescan larger bins without clipping.
inline constexpr std::size_t kSmem = 8 * 1024 * sizeof(uint32_t);  // 32KB (bytes)

struct FastTopKParams {
  const float* __restrict__ input;         // [B, input_stride]
  const int32_t* __restrict__ row_starts;  // [B] or nullptr
  int32_t* __restrict__ indices;           // unused here (kept for layout parity)
  const int32_t* __restrict__ lengths;     // [B]
  int64_t input_stride;
};

__device__ __forceinline__ auto convert_to_uint8(float x) -> uint8_t {
  __half h = __float2half_rn(x);
  uint16_t bits = __half_as_ushort(h);
  uint16_t key = (bits & 0x8000) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits | 0x8000);
  return static_cast<uint8_t>(key >> 8);
}

__device__ __forceinline__ auto convert_to_uint32(float x) -> uint32_t {
  uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ auto make_topk_key(float score, int index) -> uint64_t {
  // Unique keys resolve an overfull bin even when all scores are equal.
  return (static_cast<uint64_t>(convert_to_uint32(score)) << 32) | ~static_cast<uint32_t>(index);
}

// Issue kUnroll loads per thread before consuming them so row scans are not
// serialized on one global-load latency per element. Only measured on gfx950.
template <typename F>
__device__ __forceinline__ void for_each_row_element(const float* __restrict__ row, int length, F&& f) {
#ifdef USE_ROCM
  constexpr int kUnroll = 4;
#else
  constexpr int kUnroll = 1;
#endif
  int idx = threadIdx.x;
  for (; idx + (kUnroll - 1) * kThreadsPerBlock < length; idx += kUnroll * kThreadsPerBlock) {
    float v[kUnroll];
#pragma unroll
    for (int u = 0; u < kUnroll; ++u)
      v[u] = row[idx + u * kThreadsPerBlock];
#pragma unroll
    for (int u = 0; u < kUnroll; ++u)
      f(idx + u * kThreadsPerBlock, v[u]);
  }
  for (; idx < length; idx += kThreadsPerBlock)
    f(idx, row[idx]);
}

template <int K>
__device__ void
fast_topk_cuda_tl_impl(const float* __restrict__ input, int* __restrict__ index, int row_start, int length) {
  // We assume length > K here, or it will crash
  int topk = K;
  constexpr auto BLOCK_SIZE = 1024;
  constexpr auto RADIX = 256;
  constexpr auto SMEM_INPUT_SIZE = kSmem / (2 * sizeof(int));

  alignas(128) __shared__ int s_histogram_buf[2][RADIX + 128];
  alignas(128) __shared__ int s_counter;
  alignas(128) __shared__ int s_threshold_bin_id;
  alignas(128) __shared__ int s_num_input[2];
  alignas(128) __shared__ uint64_t s_key_prefix;

  auto& s_histogram = s_histogram_buf[0];
  extern __shared__ int s_input_idx[][SMEM_INPUT_SIZE];

  const int tx = threadIdx.x;
  const float* __restrict__ row = input + row_start;

  if (tx < RADIX + 1) s_histogram[tx] = 0;
  __syncthreads();

  for_each_row_element(row, length, [&](int, float x) { ::atomicAdd(&s_histogram[convert_to_uint8(x)], 1); });
  __syncthreads();

  const auto run_cumsum = [&] {
#pragma unroll 8
    for (int i = 0; i < 8; ++i) {
      static_assert(1 << 8 == RADIX);
      if (C10_LIKELY(tx < RADIX)) {
        const auto j = 1 << i;
        const auto k = i & 1;
        auto value = s_histogram_buf[k][tx];
        if (tx < RADIX - j) {
          value += s_histogram_buf[k][tx + j];
        }
        s_histogram_buf[k ^ 1][tx] = value;
      }
      __syncthreads();
    }
  };

  run_cumsum();
  if (tx < RADIX && s_histogram[tx] > topk && s_histogram[tx + 1] <= topk) {
    s_threshold_bin_id = tx;
    s_num_input[0] = 0;
    s_counter = 0;
  }
  __syncthreads();

  const auto threshold_bin = s_threshold_bin_id;
  topk -= s_histogram[threshold_bin + 1];
  const auto num_threshold_candidates = s_histogram[threshold_bin] - s_histogram[threshold_bin + 1];

  if (topk == 0) {
    for_each_row_element(row, length, [&](int idx, float x) {
      if (static_cast<int>(convert_to_uint8(x)) > threshold_bin) {
        const auto pos = ::atomicAdd(&s_counter, 1);
        index[pos] = idx;
      }
    });
    __syncthreads();
    return;
  } else if (num_threshold_candidates > int(SMEM_INPUT_SIZE)) {
    // Rescan the full row only on overflow. Preserve the unsorted output contract.
    if (tx == 0) s_key_prefix = 0;
    __syncthreads();

#pragma unroll 8
    for (int round = 0; round < 8; ++round) {
      if (tx < RADIX + 1) s_histogram[tx] = 0;
      __syncthreads();
      const auto prefix = s_key_prefix;
      const auto offset = 56 - round * 8;
      for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
        const auto raw_input = input[idx + row_start];
        if (convert_to_uint8(raw_input) != threshold_bin) continue;
        const auto key = make_topk_key(raw_input, idx);
        const bool prefix_matches = round == 0 || (key >> (64 - round * 8)) == prefix;
        if (prefix_matches) ::atomicAdd(&s_histogram[(key >> offset) & 0xFF], 1);
      }
      __syncthreads();
      run_cumsum();
      if (tx < RADIX && s_histogram[tx] > topk && s_histogram[tx + 1] <= topk) s_threshold_bin_id = tx;
      __syncthreads();
      const auto key_bin = s_threshold_bin_id;
      topk -= s_histogram[key_bin + 1];
      if (tx == 0) s_key_prefix = (prefix << 8) | static_cast<uint64_t>(key_bin);
      __syncthreads();

      if (topk == 0) {
        const auto selected_prefix = s_key_prefix;
        const auto prefix_bits = (round + 1) * 8;
        if (tx == 0) s_counter = 0;
        __syncthreads();
        for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
          const auto raw_input = input[idx + row_start];
          const auto coarse_bin = convert_to_uint8(raw_input);
          const auto key_prefix = make_topk_key(raw_input, idx) >> (64 - prefix_bits);
          if (coarse_bin > threshold_bin || (coarse_bin == threshold_bin && key_prefix > selected_prefix)) {
            const auto pos = ::atomicAdd(&s_counter, 1);
            index[pos] = idx;
          }
        }
        __syncthreads();
        return;
      }
    }

    const auto threshold_key = s_key_prefix;
    if (tx == 0) s_counter = 0;
    __syncthreads();
    for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
      if (make_topk_key(input[idx + row_start], idx) >= threshold_key) {
        const auto pos = ::atomicAdd(&s_counter, 1);
        index[pos] = idx;
      }
    }
    __syncthreads();
    return;
  } else {
    __syncthreads();
    if (tx < RADIX + 1) {
      s_histogram[tx] = 0;
    }
    __syncthreads();

    for_each_row_element(row, length, [&](int idx, float raw_input) {
      const auto bin = static_cast<int>(convert_to_uint8(raw_input));
      if (bin > threshold_bin) {
        const auto pos = ::atomicAdd(&s_counter, 1);
        index[pos] = idx;
      } else if (bin == threshold_bin) {
        const auto pos = ::atomicAdd(&s_num_input[0], 1);
        if (C10_LIKELY(pos < SMEM_INPUT_SIZE)) {
          s_input_idx[0][pos] = idx;
          const auto bin = convert_to_uint32(raw_input);
          const auto sub_bin = (bin >> 24) & 0xFF;
          ::atomicAdd(&s_histogram[sub_bin], 1);
        }
      }
    });
    __syncthreads();
  }

#pragma unroll 4
  for (int round = 0; round < 4; ++round) {
    __shared__ int s_last_remain;
    const auto r_idx = round % 2;

    const auto _raw_num_input = s_num_input[r_idx];
    const auto num_input = (_raw_num_input < int(SMEM_INPUT_SIZE)) ? _raw_num_input : int(SMEM_INPUT_SIZE);

    run_cumsum();
    if (tx < RADIX && s_histogram[tx] > topk && s_histogram[tx + 1] <= topk) {
      s_threshold_bin_id = tx;
      s_num_input[r_idx ^ 1] = 0;
      s_last_remain = topk - s_histogram[tx + 1];
    }
    __syncthreads();

    const auto threshold_bin = s_threshold_bin_id;
    topk -= s_histogram[threshold_bin + 1];

    if (topk == 0) {
      for (int i = tx; i < num_input; i += BLOCK_SIZE) {
        const auto idx = s_input_idx[r_idx][i];
        const auto offset = 24 - round * 8;
        const auto bin = (convert_to_uint32(input[idx + row_start]) >> offset) & 0xFF;
        if (bin > threshold_bin) {
          const auto pos = ::atomicAdd(&s_counter, 1);
          index[pos] = idx;
        }
      }
      __syncthreads();
      break;
    } else {
      __syncthreads();
      if (tx < RADIX + 1) {
        s_histogram[tx] = 0;
      }
      __syncthreads();
      for (int i = tx; i < num_input; i += BLOCK_SIZE) {
        const auto idx = s_input_idx[r_idx][i];
        const auto raw_input = input[idx + row_start];
        const auto offset = 24 - round * 8;
        const auto bin = (convert_to_uint32(raw_input) >> offset) & 0xFF;
        if (bin > threshold_bin) {
          const auto pos = ::atomicAdd(&s_counter, 1);
          index[pos] = idx;
        } else if (bin == threshold_bin) {
          if (round == 3) {
            const auto pos = ::atomicAdd(&s_last_remain, -1);
            if (pos > 0) {
              index[K - pos] = idx;
            }
          } else {
            const auto pos = ::atomicAdd(&s_num_input[r_idx ^ 1], 1);
            if (C10_LIKELY(pos < SMEM_INPUT_SIZE)) {
              s_input_idx[r_idx ^ 1][pos] = idx;
              const auto bin = convert_to_uint32(raw_input);
              const auto sub_bin = (bin >> (offset - 8)) & 0xFF;
              ::atomicAdd(&s_histogram[sub_bin], 1);
            }
          }
        }
      }
      __syncthreads();
    }
  }
}

__device__ __forceinline__ int32_t transform_kpool_token(
    int32_t raw_token,
    const int32_t* __restrict__ page_table_entry,
    const int32_t* __restrict__ topk_indices_offset,
    int32_t offset) {
  if (page_table_entry != nullptr) {
    return page_table_entry[raw_token];
  }
  if (topk_indices_offset != nullptr) {
    return raw_token + offset;
  }
  return raw_token;
}

template <int K>
__global__ __launch_bounds__(kThreadsPerBlock) void kpool_topk_transform_kernel(
    const __grid_constant__ FastTopKParams params,
    int32_t* __restrict__ dst_token_indices,
    const int64_t dst_stride,
    const int32_t pool_size,
    const int32_t token_topk,
    const int32_t out_cols,
    const int32_t* __restrict__ page_table,
    const int64_t page_table_stride,
    const int32_t* __restrict__ page_table_row_index,
    const int32_t* __restrict__ topk_indices_offset,
    const int32_t* __restrict__ seq_lens) {
  const auto& [input, row_starts, _, lengths, input_stride] = params;
  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const auto tid = threadIdx.x;
  const auto row_start = row_starts == nullptr ? 0 : row_starts[bid];
  const auto length = lengths[bid];
  const auto score = input + bid * input_stride;
  const auto dst = dst_token_indices + bid * dst_stride;
  const auto page_table_row = page_table_row_index == nullptr ? bid : static_cast<uint64_t>(page_table_row_index[bid]);
  const auto page_table_entry = page_table == nullptr ? nullptr : page_table + page_table_row * page_table_stride;
  const auto offset = topk_indices_offset == nullptr ? 0 : topk_indices_offset[bid];
  const bool append_tail = seq_lens != nullptr;
  const auto full_pool_token_len = length * pool_size;
  const auto history_len = full_pool_token_len < token_topk ? full_pool_token_len : token_topk;
  const auto tail_count = append_tail ? seq_lens[bid] % pool_size : 0;

  if (length <= K) {
    for (int col = tid; col < out_cols; col += kThreadsPerBlock) {
      if (col < history_len) {
        const auto group_rank = col / pool_size;
        const auto slot = col % pool_size;
        const auto raw_token = group_rank * pool_size + slot;
        dst[col] = transform_kpool_token(raw_token, page_table_entry, topk_indices_offset, offset);
      } else if (append_tail && col < history_len + tail_count) {
        const auto raw_token = length * pool_size + (col - history_len);
        dst[col] = transform_kpool_token(raw_token, page_table_entry, topk_indices_offset, offset);
      } else {
        dst[col] = -1;
      }
    }
    return;
  }

  __shared__ int s_indices[K];
  fast_topk_cuda_tl_impl<K>(score, s_indices, row_start, length);
  for (int col = tid; col < out_cols; col += kThreadsPerBlock) {
    if (col < history_len) {
      const auto group_rank = col / pool_size;
      const auto group_id = s_indices[group_rank];
      const auto slot = col % pool_size;
      const auto raw_token = group_id * pool_size + slot;
      dst[col] = transform_kpool_token(raw_token, page_table_entry, topk_indices_offset, offset);
    } else if (append_tail && col < history_len + tail_count) {
      const auto raw_token = length * pool_size + (col - history_len);
      dst[col] = transform_kpool_token(raw_token, page_table_entry, topk_indices_offset, offset);
    } else {
      dst[col] = -1;
    }
  }
}

#if SGL_ARCH_BLACKWELL_OR_GREATER

inline constexpr int kClusterRadix = 256;
inline constexpr int kClusterHistBanks = 4;
inline constexpr int kClusterSmemCand = static_cast<int>(kSmem / (2 * sizeof(int)));

__device__ __forceinline__ void fast_suffix_sum_256(int* s_hist, int* s_warp_sums) {
  const int tx = threadIdx.x;
  const int rev_idx = (kClusterRadix - 1) - tx;
  const int wid = tx >> 5;
  const int lane = tx & 31;
  int incl = 0;
  if (tx < kClusterRadix) {
    incl = device::warp::inclusive_sum(s_hist[rev_idx], lane);
    if (lane == 31) s_warp_sums[wid] = incl;
  }
  __syncthreads();
  if (wid == 0) {
    int wv = (lane < (kClusterRadix / 32)) ? s_warp_sums[lane] : 0;
    wv = device::warp::inclusive_sum(wv, lane);
    if (lane < (kClusterRadix / 32)) s_warp_sums[lane] = wv;
  }
  __syncthreads();
  if (tx < kClusterRadix) {
    const int base = (wid > 0) ? s_warp_sums[wid - 1] : 0;
    s_hist[rev_idx] = base + incl;
    if (tx == 0) s_hist[kClusterRadix] = 0;
  }
  __syncthreads();
}

template <int K, int kClusterSize>
__global__ __cluster_dims__(1, kClusterSize, 1) __launch_bounds__(kThreadsPerBlock) void kpool_topk_cluster_kernel(
    const __grid_constant__ FastTopKParams params,
    int32_t* __restrict__ dst_token_indices,
    const int64_t dst_stride,
    const int32_t pool_size,
    const int32_t token_topk,
    const int32_t out_cols,
    const int32_t* __restrict__ page_table,
    const int64_t page_table_stride,
    const int32_t* __restrict__ page_table_row_index,
    const int32_t* __restrict__ topk_indices_offset,
    const int32_t* __restrict__ seq_lens) {
  namespace cg = cooperative_groups;

  alignas(128) __shared__ int s_hist_rep[kClusterHistBanks][kClusterRadix];
  alignas(128) __shared__ int s_hist[kClusterRadix + 1];
  __shared__ int s_warp_sums[kClusterRadix / 32];
  __shared__ int s_thr_bin;
  __shared__ int s_topk_rem;
  __shared__ int s_num_cand;
  __shared__ int s_counter;
  __shared__ int s_num_in[2];
  __shared__ int s_last_rem;
  __shared__ int s_indices[K];
  __shared__ int s_cand[2][kClusterSmemCand];

  const auto& [input, row_starts, _, lengths, input_stride] = params;
  auto cluster = cg::this_cluster();
  const int rank = (kClusterSize == 1) ? 0 : static_cast<int>(cluster.block_rank());
  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const int tx = threadIdx.x;
  const int bank = (tx >> 5) & (kClusterHistBanks - 1);

  const int row_start = row_starts == nullptr ? 0 : row_starts[bid];
  const int length = lengths[bid];
  const float* __restrict__ row = input + bid * input_stride + row_start;
  int32_t* __restrict__ dst = dst_token_indices + bid * dst_stride;
  const auto page_table_row = page_table_row_index == nullptr ? bid : static_cast<uint64_t>(page_table_row_index[bid]);
  const int32_t* __restrict__ page_table_entry =
      page_table == nullptr ? nullptr : page_table + page_table_row * page_table_stride;
  const int32_t offset = topk_indices_offset == nullptr ? 0 : topk_indices_offset[bid];
  const bool append_tail = seq_lens != nullptr;
  const int full_pool_token_len = length * pool_size;
  const int history_len = full_pool_token_len < token_topk ? full_pool_token_len : token_topk;
  const int tail_count = append_tail ? seq_lens[bid] % pool_size : 0;

  if (length <= K) {
    if (rank == 0) {
      for (int col = tx; col < out_cols; col += kThreadsPerBlock) {
        if (col < history_len) {
          const int group_rank = col / pool_size;
          const int slot = col % pool_size;
          const int raw_token = group_rank * pool_size + slot;
          dst[col] = transform_kpool_token(raw_token, page_table_entry, topk_indices_offset, offset);
        } else if (append_tail && col < history_len + tail_count) {
          const int raw_token = length * pool_size + (col - history_len);
          dst[col] = transform_kpool_token(raw_token, page_table_entry, topk_indices_offset, offset);
        } else {
          dst[col] = -1;
        }
      }
    }
    return;
  }

  const auto cluster_barrier = [&]() {
    if constexpr (kClusterSize > 1) {
      cluster.sync();
    } else {
      __syncthreads();
    }
  };

  // Disjoint slice [start, end) owned by this CTA in the cluster.
  const int start = static_cast<int>((static_cast<int64_t>(length) * rank) / kClusterSize);
  const int end = static_cast<int>((static_cast<int64_t>(length) * (rank + 1)) / kClusterSize);

  // Stage 1: parallel 4-bank replicated coarse histogram (FP16 high byte).
  static_assert(kClusterHistBanks * kClusterRadix == kThreadsPerBlock);
  s_hist_rep[tx >> 8][tx & 255] = 0;
  __syncthreads();

  {
    int idx = start + tx;
    for (; idx + 3 * kThreadsPerBlock < end; idx += 4 * kThreadsPerBlock) {
      const float v0 = row[idx];
      const float v1 = row[idx + kThreadsPerBlock];
      const float v2 = row[idx + 2 * kThreadsPerBlock];
      const float v3 = row[idx + 3 * kThreadsPerBlock];
      ::atomicAdd(&s_hist_rep[bank][convert_to_uint8(v0)], 1);
      ::atomicAdd(&s_hist_rep[bank][convert_to_uint8(v1)], 1);
      ::atomicAdd(&s_hist_rep[bank][convert_to_uint8(v2)], 1);
      ::atomicAdd(&s_hist_rep[bank][convert_to_uint8(v3)], 1);
    }
    for (; idx < end; idx += kThreadsPerBlock) {
      ::atomicAdd(&s_hist_rep[bank][convert_to_uint8(row[idx])], 1);
    }
  }
  __syncthreads();

  if (tx < kClusterRadix) {
    s_hist[tx] = s_hist_rep[0][tx] + s_hist_rep[1][tx] + s_hist_rep[2][tx] + s_hist_rep[3][tx];
  }
  cluster_barrier();

  if (rank == 0) {
    if constexpr (kClusterSize > 1) {
      if (tx < kClusterRadix) {
        int sum = s_hist[tx];
#pragma unroll
        for (int c = 1; c < kClusterSize; ++c) {
          sum += cluster.map_shared_rank(s_hist, c)[tx];
        }
        s_hist[tx] = sum;
      }
      __syncthreads();
    }
    fast_suffix_sum_256(s_hist, s_warp_sums);
    if (tx < kClusterRadix && s_hist[tx] > K && s_hist[tx + 1] <= K) {
      const int thr = tx;
      const int rem = K - s_hist[tx + 1];
      const int ncand = s_hist[tx] - s_hist[tx + 1];
      s_thr_bin = thr;
      s_topk_rem = rem;
      s_num_cand = ncand;
      s_counter = 0;
      s_num_in[0] = 0;
      if constexpr (kClusterSize > 1) {
#pragma unroll
        for (int c = 1; c < kClusterSize; ++c) {
          *cluster.map_shared_rank(&s_thr_bin, c) = thr;
          *cluster.map_shared_rank(&s_topk_rem, c) = rem;
          *cluster.map_shared_rank(&s_num_cand, c) = ncand;
        }
      }
    }
    __syncthreads();
    if (tx < kClusterRadix + 1) s_hist[tx] = 0;
  }
  cluster_barrier();

  const int threshold_bin = s_thr_bin;
  const int topk_rem = s_topk_rem;
  const int num_threshold_candidates = s_num_cand;

  int* r0_counter = (kClusterSize == 1) ? &s_counter : cluster.map_shared_rank(&s_counter, 0);
  int* r0_indices = (kClusterSize == 1) ? s_indices : cluster.map_shared_rank(s_indices, 0);

  if (topk_rem == 0) {
    // Stage-1 exact fill: emit all elements strictly above threshold_bin.
    int idx = start + tx;
    for (; idx + 3 * kThreadsPerBlock < end; idx += 4 * kThreadsPerBlock) {
      const float v0 = row[idx];
      const float v1 = row[idx + kThreadsPerBlock];
      const float v2 = row[idx + 2 * kThreadsPerBlock];
      const float v3 = row[idx + 3 * kThreadsPerBlock];
      if (static_cast<int>(convert_to_uint8(v0)) > threshold_bin) {
        r0_indices[::atomicAdd(r0_counter, 1)] = idx;
      }
      if (static_cast<int>(convert_to_uint8(v1)) > threshold_bin) {
        r0_indices[::atomicAdd(r0_counter, 1)] = idx + kThreadsPerBlock;
      }
      if (static_cast<int>(convert_to_uint8(v2)) > threshold_bin) {
        r0_indices[::atomicAdd(r0_counter, 1)] = idx + 2 * kThreadsPerBlock;
      }
      if (static_cast<int>(convert_to_uint8(v3)) > threshold_bin) {
        r0_indices[::atomicAdd(r0_counter, 1)] = idx + 3 * kThreadsPerBlock;
      }
    }
    for (; idx < end; idx += kThreadsPerBlock) {
      if (static_cast<int>(convert_to_uint8(row[idx])) > threshold_bin) {
        r0_indices[::atomicAdd(r0_counter, 1)] = idx;
      }
    }
    cluster_barrier();
  } else if (num_threshold_candidates > kClusterSmemCand) {
    // Exact cluster-parallel 8-round 64-bit rescan on stash overflow.
    uint64_t key_prefix = 0;
    int rem = topk_rem;
    bool emitted = false;

#pragma unroll 8
    for (int round = 0; round < 8; ++round) {
      s_hist_rep[tx >> 8][tx & 255] = 0;
      __syncthreads();

      const int shift = 56 - round * 8;
      for (int idx = start + tx; idx < end; idx += kThreadsPerBlock) {
        const float raw_input = row[idx];
        if (static_cast<int>(convert_to_uint8(raw_input)) != threshold_bin) continue;
        const uint64_t key = make_topk_key(raw_input, idx);
        const bool prefix_matches = (round == 0) || ((key >> (64 - round * 8)) == key_prefix);
        if (prefix_matches) {
          ::atomicAdd(&s_hist_rep[bank][(key >> shift) & 0xFF], 1);
        }
      }
      __syncthreads();

      if (tx < kClusterRadix) {
        s_hist[tx] = s_hist_rep[0][tx] + s_hist_rep[1][tx] + s_hist_rep[2][tx] + s_hist_rep[3][tx];
      }
      cluster_barrier();

      if (rank == 0) {
        if constexpr (kClusterSize > 1) {
          if (tx < kClusterRadix) {
            int sum = s_hist[tx];
#pragma unroll
            for (int c = 1; c < kClusterSize; ++c) {
              sum += cluster.map_shared_rank(s_hist, c)[tx];
            }
            s_hist[tx] = sum;
          }
          __syncthreads();
        }
        fast_suffix_sum_256(s_hist, s_warp_sums);
        if (tx < kClusterRadix && s_hist[tx] > rem && s_hist[tx + 1] <= rem) {
          const int key_bin = tx;
          const int next_rem = rem - s_hist[tx + 1];
          s_thr_bin = key_bin;
          s_topk_rem = next_rem;
          if constexpr (kClusterSize > 1) {
#pragma unroll
            for (int c = 1; c < kClusterSize; ++c) {
              *cluster.map_shared_rank(&s_thr_bin, c) = key_bin;
              *cluster.map_shared_rank(&s_topk_rem, c) = next_rem;
            }
          }
        }
        __syncthreads();
      }
      cluster_barrier();

      key_prefix = (key_prefix << 8) | static_cast<uint64_t>(s_thr_bin);
      rem = s_topk_rem;

      if (rem == 0) {
        const int prefix_bits = (round + 1) * 8;
        for (int idx = start + tx; idx < end; idx += kThreadsPerBlock) {
          const float raw_input = row[idx];
          const int coarse_bin = static_cast<int>(convert_to_uint8(raw_input));
          const uint64_t kp = make_topk_key(raw_input, idx) >> (64 - prefix_bits);
          if (coarse_bin > threshold_bin || (coarse_bin == threshold_bin && kp > key_prefix)) {
            r0_indices[::atomicAdd(r0_counter, 1)] = idx;
          }
        }
        cluster_barrier();
        emitted = true;
        break;
      }
    }

    if (!emitted) {
      for (int idx = start + tx; idx < end; idx += kThreadsPerBlock) {
        if (make_topk_key(row[idx], idx) >= key_prefix) {
          r0_indices[::atomicAdd(r0_counter, 1)] = idx;
        }
      }
      cluster_barrier();
    }
  } else {
    // Normal path: cluster-parallel filter & stash into Rank 0 DSMEM.
    int* r0_num_in0 = (kClusterSize == 1) ? &s_num_in[0] : cluster.map_shared_rank(&s_num_in[0], 0);
    int* r0_cand0 = (kClusterSize == 1) ? s_cand[0] : cluster.map_shared_rank(s_cand[0], 0);
    int* r0_hist = (kClusterSize == 1) ? s_hist : cluster.map_shared_rank(s_hist, 0);

    const auto filter_elem = [&](int idx, float v) {
      const int b = static_cast<int>(convert_to_uint8(v));
      if (b > threshold_bin) {
        r0_indices[::atomicAdd(r0_counter, 1)] = idx;
      } else if (b == threshold_bin) {
        const int pos = ::atomicAdd(r0_num_in0, 1);
        if (C10_LIKELY(pos < kClusterSmemCand)) {
          r0_cand0[pos] = idx;
          ::atomicAdd(&r0_hist[(convert_to_uint32(v) >> 24) & 0xFF], 1);
        }
      }
    };

    int idx = start + tx;
    for (; idx + 3 * kThreadsPerBlock < end; idx += 4 * kThreadsPerBlock) {
      const float v0 = row[idx];
      const float v1 = row[idx + kThreadsPerBlock];
      const float v2 = row[idx + 2 * kThreadsPerBlock];
      const float v3 = row[idx + 3 * kThreadsPerBlock];
      filter_elem(idx, v0);
      filter_elem(idx + kThreadsPerBlock, v1);
      filter_elem(idx + 2 * kThreadsPerBlock, v2);
      filter_elem(idx + 3 * kThreadsPerBlock, v3);
    }
    for (; idx < end; idx += kThreadsPerBlock) {
      filter_elem(idx, row[idx]);
    }
    cluster_barrier();

    if (rank == 0) {
      int topk = topk_rem;
#pragma unroll 4
      for (int round = 0; round < 4; ++round) {
        const int r_idx = round & 1;
        const int raw_num_in = s_num_in[r_idx];
        const int num_input = raw_num_in < kClusterSmemCand ? raw_num_in : kClusterSmemCand;

        fast_suffix_sum_256(s_hist, s_warp_sums);
        if (tx < kClusterRadix && s_hist[tx] > topk && s_hist[tx + 1] <= topk) {
          s_thr_bin = tx;
          s_num_in[r_idx ^ 1] = 0;
          s_last_rem = topk - s_hist[tx + 1];
        }
        __syncthreads();

        const int tbin = s_thr_bin;
        topk -= s_hist[tbin + 1];
        const int shift = 24 - round * 8;

        if (topk == 0) {
          for (int i = tx; i < num_input; i += kThreadsPerBlock) {
            const int id = s_cand[r_idx][i];
            if (static_cast<int>((convert_to_uint32(row[id]) >> shift) & 0xFF) > tbin) {
              s_indices[::atomicAdd(&s_counter, 1)] = id;
            }
          }
          __syncthreads();
          break;
        } else {
          __syncthreads();
          if (tx < kClusterRadix + 1) s_hist[tx] = 0;
          __syncthreads();
          for (int i = tx; i < num_input; i += kThreadsPerBlock) {
            const int id = s_cand[r_idx][i];
            const float rv = row[id];
            const int sb = static_cast<int>((convert_to_uint32(rv) >> shift) & 0xFF);
            if (sb > tbin) {
              s_indices[::atomicAdd(&s_counter, 1)] = id;
            } else if (sb == tbin) {
              if (round == 3) {
                const int pos = ::atomicAdd(&s_last_rem, -1);
                if (pos > 0) s_indices[K - pos] = id;
              } else {
                const int pos = ::atomicAdd(&s_num_in[r_idx ^ 1], 1);
                if (C10_LIKELY(pos < kClusterSmemCand)) {
                  s_cand[r_idx ^ 1][pos] = id;
                  ::atomicAdd(&s_hist[(convert_to_uint32(rv) >> (shift - 8)) & 0xFF], 1);
                }
              }
            }
          }
          __syncthreads();
        }
      }
    }
  }

  if (rank == 0) {
    for (int col = tx; col < out_cols; col += kThreadsPerBlock) {
      if (col < history_len) {
        const int group_rank = col / pool_size;
        const int group_id = s_indices[group_rank];
        const int slot = col % pool_size;
        const int raw_token = group_id * pool_size + slot;
        dst[col] = transform_kpool_token(raw_token, page_table_entry, topk_indices_offset, offset);
      } else if (append_tail && col < history_len + tail_count) {
        const int raw_token = length * pool_size + (col - history_len);
        dst[col] = transform_kpool_token(raw_token, page_table_entry, topk_indices_offset, offset);
      } else {
        dst[col] = -1;
      }
    }
  }
}

template <int K, int kClusterSize>
inline void launch_kpool_cluster(
    const uint32_t batch_size,
    const DLDevice device,
    const FastTopKParams& params,
    int32_t* dst_ptr,
    const int64_t dst_stride,
    const int32_t pool_size,
    const int32_t token_topk,
    const int32_t out_cols,
    const int32_t* page_table_ptr,
    const int64_t page_table_stride,
    const int32_t* page_table_row_index_ptr,
    const int32_t* topk_indices_offset_ptr,
    const int32_t* seq_lens_ptr) {
  constexpr auto kern = kpool_topk_cluster_kernel<K, kClusterSize>;
  if constexpr (kClusterSize > 8) {
    host::runtime::init_per_device<host::runtime::details::Tag<kern>>(device, [=] {
      int prev_dev = -1;
      CHECK_CUDA(::cudaGetDevice(&prev_dev));
      if (prev_dev != device.device_id) CHECK_CUDA(::cudaSetDevice(device.device_id));
      CHECK_CUDA(
          ::cudaFuncSetAttribute(
              reinterpret_cast<const void*>(kern), cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
      if (prev_dev != device.device_id) CHECK_CUDA(::cudaSetDevice(prev_dev));
    });
  }
  host::LaunchKernel(dim3(batch_size, kClusterSize), kThreadsPerBlock, device)(
      kern,
      params,
      dst_ptr,
      dst_stride,
      pool_size,
      token_topk,
      out_cols,
      page_table_ptr,
      page_table_stride,
      page_table_row_index_ptr,
      topk_indices_offset_ptr,
      seq_lens_ptr);
}

#endif  // SGL_ARCH_BLACKWELL_OR_GREATER

template <typename T>
const T* optional_data_ptr(const tvm::ffi::Optional<tvm::ffi::TensorView>& opt) {
  if (!opt.has_value()) {
    return nullptr;
  }
  return static_cast<const T*>(opt.value().data_ptr());
}

struct KpoolTopKTransformKernel {
  static constexpr auto kernel = kpool_topk_transform_kernel<kGroupTopK>;

  static void transform(
      const tvm::ffi::TensorView score,
      const tvm::ffi::TensorView lengths,
      const tvm::ffi::TensorView dst_token_indices,
      const int64_t pool_size,
      const tvm::ffi::Optional<tvm::ffi::TensorView> page_table_opt,
      const tvm::ffi::Optional<tvm::ffi::TensorView> topk_indices_offset_opt,
      const tvm::ffi::Optional<tvm::ffi::TensorView> row_starts_opt,
      const tvm::ffi::Optional<tvm::ffi::TensorView> seq_lens_opt,
      const tvm::ffi::Optional<tvm::ffi::TensorView> page_table_row_index_opt) {
    using namespace host;

    auto B = SymbolicSize{"batch_size"};
    auto S = SymbolicSize{"score_stride"};
    auto out_cols_sym = SymbolicSize{"out_cols"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();

    TensorMatcher({B, -1}).with_strides({S, 1}).with_dtype<float>().with_device(device).verify(score);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(lengths);
    TensorMatcher({B, out_cols_sym}).with_dtype<int32_t>().with_device(device).verify(dst_token_indices);

    RuntimeCheck(pool_size > 1, "pool_size must be > 1, got ", pool_size);
    RuntimeCheck(
        !(page_table_opt.has_value() && topk_indices_offset_opt.has_value()),
        "page_table and topk_indices_offset are mutually exclusive");
    RuntimeCheck(
        !page_table_row_index_opt.has_value() || page_table_opt.has_value(),
        "page_table_row_index requires page_table");

    const auto out_cols = static_cast<int32_t>(out_cols_sym.unwrap());
    const auto tail_cols = seq_lens_opt.has_value() ? static_cast<int32_t>(pool_size) - 1 : 0;
    RuntimeCheck(out_cols > tail_cols, "dst_token_indices columns ", out_cols, " must exceed tail ", tail_cols);
    const auto token_topk = out_cols - tail_cols;
    RuntimeCheck(token_topk % static_cast<int32_t>(pool_size) == 0, "token_topk must be a multiple of pool_size");
    RuntimeCheck(
        token_topk / static_cast<int32_t>(pool_size) == kGroupTopK,
        "this module is built for group_topk=",
        kGroupTopK,
        " but got ",
        token_topk / static_cast<int32_t>(pool_size));

    const auto batch_size = static_cast<uint32_t>(B.unwrap());
    if (batch_size == 0) return;

    int64_t page_table_stride = 0;
    const int32_t* page_table_ptr = nullptr;
    if (page_table_opt.has_value()) {
      auto P = SymbolicSize{"page_table_stride"};
      if (page_table_row_index_opt.has_value()) {
        auto page_table_rows = SymbolicSize{"page_table_rows"};
        TensorMatcher({page_table_rows, -1})
            .with_strides({P, 1})
            .with_dtype<int32_t>()
            .with_device(device)
            .verify(page_table_opt.value());
      } else {
        TensorMatcher({B, -1}).with_strides({P, 1}).with_dtype<int32_t>().with_device(device).verify(
            page_table_opt.value());
      }
      page_table_ptr = static_cast<const int32_t*>(page_table_opt.value().data_ptr());
      page_table_stride = static_cast<int64_t>(P.unwrap());
    }

    if (topk_indices_offset_opt.has_value()) {
      TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(topk_indices_offset_opt.value());
    }
    if (row_starts_opt.has_value()) {
      TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(row_starts_opt.value());
    }
    if (seq_lens_opt.has_value()) {
      TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(seq_lens_opt.value());
    }
    if (page_table_row_index_opt.has_value()) {
      TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(page_table_row_index_opt.value());
    }

    const auto params = FastTopKParams{
        .input = static_cast<const float*>(score.data_ptr()),
        .row_starts = optional_data_ptr<int32_t>(row_starts_opt),
        .indices = nullptr,
        .lengths = static_cast<const int32_t*>(lengths.data_ptr()),
        .input_stride = static_cast<int64_t>(S.unwrap()),
    };

#if SGL_ARCH_BLACKWELL_OR_GREATER
    const auto score_cols = static_cast<int64_t>(score.size(1));
    const uint32_t sm_count = runtime::get_sm_count(device.unwrap().device_id);
    const auto dst_ptr = static_cast<int32_t*>(dst_token_indices.data_ptr());
    const auto dst_stride = static_cast<int64_t>(dst_token_indices.strides()[0]);
    const auto pt_row_idx_ptr = optional_data_ptr<int32_t>(page_table_row_index_opt);
    const auto topk_off_ptr = optional_data_ptr<int32_t>(topk_indices_offset_opt);
    const auto seq_lens_ptr = optional_data_ptr<int32_t>(seq_lens_opt);

    if (score_cols >= 32768 && static_cast<uint64_t>(batch_size) * 16 <= sm_count / 2) {
      launch_kpool_cluster<kGroupTopK, 16>(
          batch_size,
          device.unwrap(),
          params,
          dst_ptr,
          dst_stride,
          static_cast<int32_t>(pool_size),
          token_topk,
          out_cols,
          page_table_ptr,
          page_table_stride,
          pt_row_idx_ptr,
          topk_off_ptr,
          seq_lens_ptr);
    } else if (
        (score_cols >= 16384 && static_cast<uint64_t>(batch_size) * 8 <= sm_count / 2) ||
        (score_cols >= 65536 && static_cast<uint64_t>(batch_size) * 8 <= sm_count)) {
      launch_kpool_cluster<kGroupTopK, 8>(
          batch_size,
          device.unwrap(),
          params,
          dst_ptr,
          dst_stride,
          static_cast<int32_t>(pool_size),
          token_topk,
          out_cols,
          page_table_ptr,
          page_table_stride,
          pt_row_idx_ptr,
          topk_off_ptr,
          seq_lens_ptr);
    } else if (score_cols >= 16384 && static_cast<uint64_t>(batch_size) * 4 <= sm_count) {
      launch_kpool_cluster<kGroupTopK, 4>(
          batch_size,
          device.unwrap(),
          params,
          dst_ptr,
          dst_stride,
          static_cast<int32_t>(pool_size),
          token_topk,
          out_cols,
          page_table_ptr,
          page_table_stride,
          pt_row_idx_ptr,
          topk_off_ptr,
          seq_lens_ptr);
    } else {
      launch_kpool_cluster<kGroupTopK, 1>(
          batch_size,
          device.unwrap(),
          params,
          dst_ptr,
          dst_stride,
          static_cast<int32_t>(pool_size),
          token_topk,
          out_cols,
          page_table_ptr,
          page_table_stride,
          pt_row_idx_ptr,
          topk_off_ptr,
          seq_lens_ptr);
    }
#else
    runtime::set_max_dynamic_smem_per_device<kernel>(device.unwrap().device_id, kSmem);
    LaunchKernel(batch_size, kThreadsPerBlock, device.unwrap(), kSmem)(
        kernel,
        params,
        static_cast<int32_t*>(dst_token_indices.data_ptr()),
        static_cast<int64_t>(dst_token_indices.strides()[0]),
        static_cast<int32_t>(pool_size),
        token_topk,
        out_cols,
        page_table_ptr,
        page_table_stride,
        optional_data_ptr<int32_t>(page_table_row_index_opt),
        optional_data_ptr<int32_t>(topk_indices_offset_opt),
        optional_data_ptr<int32_t>(seq_lens_opt));
#endif
  }
};

}  // namespace

}  // namespace sglang
