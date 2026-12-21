// Radix-select fast top-k: for each row b, select the kTopK largest scores in
// [row_starts[b], row_starts[b] + lengths[b]) and write their indices relative to row_starts[b].
// Without row_starts, every row starts at 0.
// Default: the AOT fast_topk_v2 semantics; order within a row is unspecified.
// kDeterministic: indices in ascending order, ties at the k-th value keep the lowest indices,
// and the selection stays exact when the threshold bin overflows the candidate buffer.
// Scores are ordered by their bits, so -0.0 ranks below +0.0 and NaNs sort by their bits.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

namespace sglang {

namespace fast_topk_detail {

constexpr uint32_t kThreadsPerBlock = 1024;
// 4K candidate entries per round (2 rounds = 8K entries = 32KB). The default path drops the
// candidates past that (sgl-project/sglang#36807); the deterministic path selects exactly.
constexpr size_t kSmemBytes = 8 * 1024 * sizeof(uint32_t);  // 32KB

struct FastTopKParams {
  const float* __restrict__ input;         // [B, input_stride]
  const int32_t* __restrict__ row_starts;  // [B]
  int32_t* __restrict__ indices;           // [B, kTopK]
  const int32_t* __restrict__ lengths;     // [B]
  int64_t input_stride;
};

SGL_DEVICE auto convert_to_uint8(float x) -> uint8_t {
  const __half h = __float2half_rn(x);
  const uint16_t bits = __half_as_ushort(h);
  const uint16_t key = (bits & 0x8000) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits | 0x8000);
  return static_cast<uint8_t>(key >> 8);
}

SGL_DEVICE auto convert_to_uint32(float x) -> uint32_t {
  const uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// When length <= kTopK, write the indices directly.
template <int kTopK>
SGL_DEVICE void naive_topk(int32_t* __restrict__ indice, int32_t length) {
  const auto tid = threadIdx.x;
  for (int i = tid; i < kTopK; i += kThreadsPerBlock) {
    indice[i] = (i < length) ? i : -1;
  }
}

// Radix-select top-k. Assumes length > kTopK (checked by the caller).
template <int kTopK>
SGL_DEVICE void radix_select_topk(const float* __restrict__ input, int* __restrict__ index, int row_start, int length) {
  int topk = kTopK;
  constexpr auto BLOCK_SIZE = kThreadsPerBlock;
  constexpr auto RADIX = 256;
  constexpr auto SMEM_INPUT_SIZE = kSmemBytes / (2 * sizeof(int));

  alignas(128) __shared__ int s_histogram_buf[2][RADIX + 128];
  alignas(128) __shared__ int s_counter;
  alignas(128) __shared__ int s_threshold_bin_id;
  alignas(128) __shared__ int s_num_input[2];

  auto& s_histogram = s_histogram_buf[0];
  // allocate for two rounds
  extern __shared__ int s_input_idx[][SMEM_INPUT_SIZE];

  const int tx = threadIdx.x;

  // stage 1: 8bit coarse histogram
  if (tx < RADIX + 1) s_histogram[tx] = 0;
  __syncthreads();

  for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
    const auto bin = convert_to_uint8(input[idx + row_start]);
    ::atomicAdd(&s_histogram[bin], 1);
  }
  __syncthreads();

  const auto run_cumsum = [&] {
#pragma unroll 8
    for (int i = 0; i < 8; ++i) {
      static_assert(1 << 8 == RADIX);
      if (tx < RADIX) {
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

  if (topk == 0) {
    for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
      const auto bin = static_cast<int>(convert_to_uint8(input[idx + row_start]));
      if (bin > threshold_bin) {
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

    for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
      const auto raw_input = input[idx + row_start];
      const auto bin = static_cast<int>(convert_to_uint8(raw_input));
      if (bin > threshold_bin) {
        const auto pos = ::atomicAdd(&s_counter, 1);
        index[pos] = idx;
      } else if (bin == threshold_bin) {
        const auto pos = ::atomicAdd(&s_num_input[0], 1);
        // fuse the histogram computation here
        if (pos < int(SMEM_INPUT_SIZE)) {
          s_input_idx[0][pos] = idx;
          const auto bin = convert_to_uint32(raw_input);
          const auto sub_bin = (bin >> 24) & 0xFF;
          ::atomicAdd(&s_histogram[sub_bin], 1);
        }
      }
    }
    __syncthreads();
  }

  // stage 2: refine with 8bit radix passes
#pragma unroll 4
  for (int round = 0; round < 4; ++round) {
    __shared__ int s_last_remain;
    const auto r_idx = round % 2;

    // clip here to prevent overflow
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
              index[kTopK - pos] = idx;
            }
          } else {
            const auto pos = ::atomicAdd(&s_num_input[r_idx ^ 1], 1);
            if (pos < int(SMEM_INPUT_SIZE)) {
              // fuse the histogram computation here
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

// ===== Deterministic path (kDeterministic) =====

constexpr uint32_t kNumWarps = kThreadsPerBlock / 32;
static_assert(kNumWarps == 32, "block_exclusive_sum scans one warp sum per lane");
// Rows up to this long record their selection in shared bitmaps during the radix passes;
// longer rows reread their scores to write the selection.
constexpr int kMaxBitmapLength = 32 * 1024;

// A row's top-k: every entry whose coarse bin is above `coarse` (when use_coarse), and
// among the rest of that bin every key above `key` plus the `remain` lowest-index
// entries whose key equals `key`. With `marked`, the shared bitmaps already hold the
// entries above the threshold (selected) and those equal to it (ties).
struct Threshold {
  int coarse;
  uint32_t key;
  int remain;
  bool use_coarse;
  bool marked;
};

SGL_DEVICE void mark_bit(uint32_t* __restrict__ bits, int idx) {
  ::atomicOr(&bits[idx >> 5], 1u << (idx & 31));
}

// s_histogram[b] = sum of s_histogram[b..RADIX), ping-ponging through s_scratch;
// s_histogram[RADIX] must be zero.
SGL_DEVICE void suffix_sum_256(int* __restrict__ s_histogram, int* __restrict__ s_scratch) {
#pragma unroll 8
  for (int i = 0; i < 8; ++i) {
    int* src = (i & 1) ? s_scratch : s_histogram;
    int* dst = (i & 1) ? s_histogram : s_scratch;
    if (threadIdx.x < 256) {
      const int j = 1 << i;
      dst[threadIdx.x] = src[threadIdx.x] + ((threadIdx.x < 256 - j) ? src[threadIdx.x + j] : 0);
    }
    __syncthreads();
  }
}

// Exact radix select over the full 32-bit keys, read from global memory each pass.
template <int kTopK>
SGL_DEVICE void exact_select_threshold(
    const float* __restrict__ input,
    int row_start,
    int length,
    int* __restrict__ s_histogram,
    int* __restrict__ s_scratch,
    int& s_threshold_bin_id,
    Threshold& thr) {
  const int tx = threadIdx.x;
  uint32_t prefix = 0;
  uint32_t prefix_mask = 0;
  int remain = kTopK;  // still to select among the keys matching prefix
  for (int shift = 24; shift >= 0; shift -= 8) {
    __syncthreads();
    if (tx < 256 + 1) s_histogram[tx] = 0;
    __syncthreads();
    for (int idx = tx; idx < length; idx += kThreadsPerBlock) {
      const auto key = convert_to_uint32(input[idx + row_start]);
      if ((key & prefix_mask) == prefix) {
        ::atomicAdd(&s_histogram[(key >> shift) & 0xFF], 1);
      }
    }
    __syncthreads();
    suffix_sum_256(s_histogram, s_scratch);
    // The digit bin holding the remain-th largest matching key.
    if (tx < 256 && s_histogram[tx] >= remain && s_histogram[tx + 1] < remain) {
      s_threshold_bin_id = tx;
    }
    __syncthreads();
    const int bin = s_threshold_bin_id;
    remain -= s_histogram[bin + 1];
    prefix |= static_cast<uint32_t>(bin) << shift;
    prefix_mask |= 0xFFu << shift;
  }
  if (tx == 0) thr = Threshold{0, prefix, remain, false, false};
  __syncthreads();
}

// Radix-select threshold of a row longer than kTopK (checked by the caller).
template <int kTopK>
SGL_DEVICE void radix_select_threshold(
    const float* __restrict__ input,
    int row_start,
    int length,
    uint32_t* __restrict__ s_selected_bits,
    uint32_t* __restrict__ s_tie_bits,
    Threshold& thr) {
  int topk = kTopK;
  constexpr auto BLOCK_SIZE = kThreadsPerBlock;
  constexpr auto RADIX = 256;
  constexpr auto SMEM_INPUT_SIZE = kSmemBytes / (2 * sizeof(int));

  alignas(128) __shared__ int s_histogram_buf[2][RADIX + 128];
  alignas(128) __shared__ int s_threshold_bin_id;
  alignas(128) __shared__ int s_num_input[2];

  auto& s_histogram = s_histogram_buf[0];
  // allocate for two rounds
  extern __shared__ int s_input_idx[][SMEM_INPUT_SIZE];

  const int tx = threadIdx.x;

  const bool mark = length <= kMaxBitmapLength;
  if (mark) {
    for (int i = tx; i < (length + 31) / 32; i += BLOCK_SIZE) {
      s_selected_bits[i] = 0;
      s_tie_bits[i] = 0;
    }
  }

  // stage 1: 8bit coarse histogram
  if (tx < RADIX + 1) s_histogram[tx] = 0;
  __syncthreads();

  for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
    const auto bin = convert_to_uint8(input[idx + row_start]);
    ::atomicAdd(&s_histogram[bin], 1);
  }
  __syncthreads();

  const auto run_cumsum = [&] {
#pragma unroll 8
    for (int i = 0; i < 8; ++i) {
      static_assert(1 << 8 == RADIX);
      if (tx < RADIX) {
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
  }
  __syncthreads();

  const auto coarse_bin = s_threshold_bin_id;
  topk -= s_histogram[coarse_bin + 1];

  if (topk == 0) {
    // The bins above coarse_bin hold exactly kTopK entries.
    if (mark) {
      for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
        if (static_cast<int>(convert_to_uint8(input[idx + row_start])) > coarse_bin) mark_bit(s_selected_bits, idx);
      }
    }
    if (tx == 0) thr = Threshold{coarse_bin, 0xFFFFFFFFu, 0, true, mark};
    __syncthreads();
    return;
  }
  // The later rounds only keep subsets of this bin, so this is the one count that can
  // overflow the candidate buffer. Dropped candidates would lose true top-k entries.
  if (s_histogram[coarse_bin] - s_histogram[coarse_bin + 1] > int(SMEM_INPUT_SIZE)) {
    exact_select_threshold<kTopK>(
        input, row_start, length, s_histogram_buf[0], s_histogram_buf[1], s_threshold_bin_id, thr);
    return;
  }
  __syncthreads();
  if (tx < RADIX + 1) {
    s_histogram[tx] = 0;
  }
  __syncthreads();

  for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
    const auto raw_input = input[idx + row_start];
    const auto bin = static_cast<int>(convert_to_uint8(raw_input));
    if (mark && bin > coarse_bin) {
      mark_bit(s_selected_bits, idx);
    } else if (bin == coarse_bin) {
      const auto pos = ::atomicAdd(&s_num_input[0], 1);
      // fuse the histogram computation here
      if (pos < int(SMEM_INPUT_SIZE)) {
        s_input_idx[0][pos] = idx;
        const auto bin = convert_to_uint32(raw_input);
        const auto sub_bin = (bin >> 24) & 0xFF;
        ::atomicAdd(&s_histogram[sub_bin], 1);
      }
    }
  }
  __syncthreads();

  // stage 2: refine the coarse bin with 8bit radix passes over the 32-bit keys
  uint32_t prefix = 0;
#pragma unroll 4
  for (int round = 0; round < 4; ++round) {
    const auto r_idx = round % 2;
    const auto offset = 24 - round * 8;
    const auto num_input = s_num_input[r_idx];

    run_cumsum();
    if (tx < RADIX && s_histogram[tx] > topk && s_histogram[tx + 1] <= topk) {
      s_threshold_bin_id = tx;
      s_num_input[r_idx ^ 1] = 0;
    }
    __syncthreads();

    const auto threshold_bin = s_threshold_bin_id;
    topk -= s_histogram[threshold_bin + 1];
    prefix |= static_cast<uint32_t>(threshold_bin) << offset;

    if (topk == 0 || round == 3) {
      if (mark) {
        for (int i = tx; i < num_input; i += BLOCK_SIZE) {
          const auto idx = s_input_idx[r_idx][i];
          const auto bin = static_cast<int>((convert_to_uint32(input[idx + row_start]) >> offset) & 0xFF);
          if (bin > threshold_bin) {
            mark_bit(s_selected_bits, idx);
          } else if (bin == threshold_bin && topk > 0) {
            mark_bit(s_tie_bits, idx);
          }
        }
      }
      // topk == 0: every key above this round's threshold digit is selected, none at or
      // below it. Otherwise all 32 key bits are fixed and `topk` ties are still needed.
      const uint32_t key = topk == 0 ? prefix | ((1u << offset) - 1) : prefix;
      if (tx == 0) thr = Threshold{coarse_bin, key, topk, true, mark};
      __syncthreads();
      return;
    }
    __syncthreads();
    if (tx < RADIX + 1) {
      s_histogram[tx] = 0;
    }
    __syncthreads();
    for (int i = tx; i < num_input; i += BLOCK_SIZE) {
      const auto idx = s_input_idx[r_idx][i];
      const auto raw_input = input[idx + row_start];
      const auto bin = static_cast<int>((convert_to_uint32(raw_input) >> offset) & 0xFF);
      if (mark && bin > threshold_bin) {
        mark_bit(s_selected_bits, idx);
      } else if (bin == threshold_bin) {
        const auto pos = ::atomicAdd(&s_num_input[r_idx ^ 1], 1);
        if (pos < int(SMEM_INPUT_SIZE)) {
          // fuse the histogram computation here
          s_input_idx[r_idx ^ 1][pos] = idx;
          const auto bin = convert_to_uint32(raw_input);
          const auto sub_bin = (bin >> (offset - 8)) & 0xFF;
          ::atomicAdd(&s_histogram[sub_bin], 1);
        }
      }
    }
    __syncthreads();
  }
}

// Exclusive block scan of `value` over threads; `total` gets the block sum. Scans run in
// 32-lane segments, so a 64-lane HIP wave holds two of the 32 warps.
SGL_DEVICE int block_exclusive_sum(int value, int* __restrict__ s_warp_sums, int& total) {
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t warp = threadIdx.x / 32;
  const int inclusive = device::warp::inclusive_sum<32>(value, lane);
  if (lane == 31) s_warp_sums[warp] = inclusive;
  __syncthreads();
  // Every warp scans the warp sums, one per lane.
  const int warp_sum = s_warp_sums[lane];
  const int warp_inclusive = device::warp::inclusive_sum<32>(warp_sum, lane);
  const int warp_exclusive = device::warp::broadcast<32>(warp_inclusive - warp_sum, warp);
  total = device::warp::broadcast<32>(warp_inclusive, 31);
  __syncthreads();
  return inclusive - value + warp_exclusive;
}

// Writes the 32 entries [base, base + 32) given their selected and tie bits, in index order.
template <int kTopK>
SGL_DEVICE void write_word(
    int32_t* __restrict__ indice,
    int base,
    uint32_t selected_bits,
    uint32_t tie_bits,
    int selected_before,
    int ties_before,
    int remain) {
  uint32_t bits = selected_bits | tie_bits;
  while (bits) {
    const int b = __ffs(bits) - 1;
    bits &= bits - 1;
    int pos = kTopK;
    if ((selected_bits >> b) & 1) {
      pos = selected_before + min(ties_before, remain);
      ++selected_before;
    } else {
      if (ties_before < remain) pos = selected_before + ties_before;
      ++ties_before;
    }
    if (pos < kTopK) indice[pos] = base + b;
  }
}

// Writes the row's selection in ascending index order. Order matters to the consumers:
// sparse attention accumulates in index order. Each scan packs (selected << 16 | ties);
// a scan covers at most 32K entries of each.
template <int kTopK>
SGL_DEVICE void write_selected(
    const float* __restrict__ input,
    int32_t* __restrict__ indice,
    int row_start,
    int length,
    const uint32_t* __restrict__ s_selected_bits,
    const uint32_t* __restrict__ s_tie_bits,
    const Threshold thr) {
  __shared__ int s_warp_sums[kNumWarps];
  if (thr.marked) {
    // Thread t holds bitmap word t. Only the warps that hold live words scan them, rounded
    // up to whole hardware warps (a 64-lane HIP wave is two scan warps); one barrier
    // publishes the warp totals.
    extern __shared__ int s_word_before[];
    const int num_words = (length + 31) / 32;
    constexpr int kWidth = device::warp::kFullWidth;
    const int num_scan_warps = (num_words + kWidth - 1) / kWidth * (kWidth / 32);
    const uint32_t lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int word = threadIdx.x;
    const bool dense = length <= 2 * int(kThreadsPerBlock);
    uint32_t sel = 0;
    uint32_t tie = 0;
    int before = 0;
    if (warp < num_scan_warps) {
      if (word < num_words) {
        sel = s_selected_bits[word];
        tie = s_tie_bits[word];
      }
      const int count = (__popc(sel) << 16) | __popc(tie);
      const int inclusive = device::warp::inclusive_sum<32>(count, lane);
      if (lane == 31) s_warp_sums[warp] = inclusive;
      before = inclusive - count;
      if (dense) s_word_before[word] = before;
    }
    __syncthreads();
    if (!dense) {
      // Long rows select sparsely: each thread walks the set bits of its own word.
      if (warp >= num_scan_warps) return;
      const int earlier = int(lane) < warp ? s_warp_sums[lane] : 0;
      before += device::warp::reduce_sum<32>(earlier);
      write_word<kTopK>(indice, word * 32, sel, tie, before >> 16, before & 0xFFFF, thr.remain);
      return;
    }
    // Short rows select densely: spread the writes over all threads. Entry idx lies in
    // word idx / 32 of scan warp idx / 1024; a dense row spans at most scan warps 0 and 1.
    static_assert(kThreadsPerBlock == 32 * 32, "a dense row spans scan warps 0 and 1");
    for (int idx = threadIdx.x; idx < length; idx += kThreadsPerBlock) {
      const int w = idx >> 5;
      const uint32_t bit = 1u << (idx & 31);
      const uint32_t w_sel = s_selected_bits[w];
      const uint32_t w_tie = s_tie_bits[w];
      if ((w_sel | w_tie) & bit) {
        const int warp_base = idx < 32 * 32 ? 0 : s_warp_sums[0];
        const int w_before = warp_base + s_word_before[w];
        const int s_rank = (w_before >> 16) + __popc(w_sel & (bit - 1));
        const int t_rank = (w_before & 0xFFFF) + __popc(w_tie & (bit - 1));
        int pos = kTopK;
        if (w_sel & bit) {
          pos = s_rank + min(t_rank, thr.remain);
        } else if (t_rank < thr.remain) {
          pos = s_rank + t_rank;
        }
        if (pos < kTopK) indice[pos] = idx;
      }
    }
    return;
  }
  // Reread the scores: 32 consecutive entries per thread, one tile of 32K entries per scan.
  int selected_before_tile = 0;
  int ties_before_tile = 0;
  for (int tile = 0; tile < length; tile += 32 * kThreadsPerBlock) {
    const int base = tile + threadIdx.x * 32;
    uint32_t sel = 0;
    uint32_t tie = 0;
    for (int b = 0; b < 32 && base + b < length; ++b) {
      const float x = input[base + b + row_start];
      bool in_bin = true;
      if (thr.use_coarse) {
        const int coarse = convert_to_uint8(x);
        sel |= static_cast<uint32_t>(coarse > thr.coarse) << b;
        in_bin = coarse == thr.coarse;
      }
      if (in_bin) {
        const auto key = convert_to_uint32(x);
        sel |= static_cast<uint32_t>(key > thr.key) << b;
        tie |= static_cast<uint32_t>(key == thr.key) << b;
      }
    }
    int total;
    const int before = block_exclusive_sum((__popc(sel) << 16) | __popc(tie), s_warp_sums, total);
    write_word<kTopK>(
        indice,
        base,
        sel,
        tie,
        selected_before_tile + (before >> 16),
        ties_before_tile + (before & 0xFFFF),
        thr.remain);
    selected_before_tile += total >> 16;
    ties_before_tile += total & 0xFFFF;
  }
}

template <int kTopK, bool kUsePDL, bool kDeterministic>
__global__ __launch_bounds__(fast_topk_detail::kThreadsPerBlock) void fast_topk_kernel(
    const fast_topk_detail::FastTopKParams __grid_constant__ params) {
  using namespace fast_topk_detail;
  device::PDLWaitPrimary<kUsePDL>();

  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const auto row_start = params.row_starts != nullptr ? params.row_starts[bid] : 0;
  const auto length = params.lengths[bid];
  const auto indice = params.indices + bid * kTopK;
  const auto score = params.input + bid * params.input_stride;
  if (length <= kTopK) {
    naive_topk<kTopK>(indice, length);
  } else if constexpr (kDeterministic) {
    __shared__ Threshold s_threshold;
    __shared__ uint32_t s_selected_bits[kMaxBitmapLength / 32];
    __shared__ uint32_t s_tie_bits[kMaxBitmapLength / 32];
    radix_select_threshold<kTopK>(score, row_start, length, s_selected_bits, s_tie_bits, s_threshold);
    write_selected<kTopK>(score, indice, row_start, length, s_selected_bits, s_tie_bits, s_threshold);
  } else {
    radix_select_topk<kTopK>(score, indice, row_start, length);
  }

  device::PDLTriggerSecondary<kUsePDL>();
}

}  // namespace fast_topk_detail

/**
 * \brief Per-row top-k selection over ragged rows of a fp32 score matrix.
 *
 * Row b selects the kTopK largest values in
 * score[b, row_starts[b] : row_starts[b] + lengths[b]) and writes their
 * indices (relative to row_starts[b]) into indices[b]. Unfilled slots are
 * -1 when lengths[b] < kTopK. Without row_starts, every row starts at 0.
 *
 * \tparam kDeterministic Write indices in ascending order, break ties at the
 *         k-th value toward the lowest indices, and stay exact when the threshold
 *         bin overflows the candidate buffer. Otherwise the order within a row is
 *         unspecified (atomic writeout).
 */
template <int kTopK, bool kUsePDL, bool kDeterministic>
struct FastTopKKernel {
  static constexpr auto kernel = fast_topk_detail::fast_topk_kernel<kTopK, kUsePDL, kDeterministic>;

  static void
  run(const tvm::ffi::TensorView score,
      const tvm::ffi::Optional<tvm::ffi::TensorView> row_starts,
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView lengths) {
    using namespace host;
    auto B = SymbolicSize{"batch"};
    auto L = SymbolicSize{"length"};
    auto S = SymbolicSize{"input_stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();

    TensorMatcher({B, L})  // score
        .with_strides({S, 1})
        .with_dtype<fp32_t>()
        .with_device(device)
        .verify(score);
    const int32_t* row_starts_ptr = nullptr;
    if (row_starts.has_value()) {
      TensorMatcher({B})  // row_starts
          .with_dtype<int32_t>()
          .with_device(device)
          .verify(row_starts.value());
      row_starts_ptr = static_cast<const int32_t*>(row_starts.value().data_ptr());
    }
    TensorMatcher({B, kTopK})  // indices
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(indices);
    TensorMatcher({B})  // lengths
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(lengths);

    const auto params = fast_topk_detail::FastTopKParams{
        .input = static_cast<const float*>(score.data_ptr()),
        .row_starts = row_starts_ptr,
        .indices = static_cast<int32_t*>(indices.data_ptr()),
        .lengths = static_cast<const int32_t*>(lengths.data_ptr()),
        .input_stride = S.unwrap(),
    };

    const auto num_rows = static_cast<uint32_t>(B.unwrap());
    LaunchKernel(num_rows, fast_topk_detail::kThreadsPerBlock, device.unwrap(), fast_topk_detail::kSmemBytes)
        .enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
