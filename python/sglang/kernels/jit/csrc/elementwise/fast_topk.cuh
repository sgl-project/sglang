// Radix-select fast top-k with the AOT fast_topk_v2 semantics: for each row b,
// select the kTopK largest scores in [row_starts[b], row_starts[b] + lengths[b])
// and write their indices relative to row_starts[b]; order within a row is unspecified.
// Without row_starts, every row starts at 0.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

namespace sglang {

namespace fast_topk_detail {

constexpr uint32_t kThreadsPerBlock = 1024;
// Each radix pass needs at most ~kTopK candidates in the threshold bin, so
// 4K entries per round (2 rounds = 8K entries = 32KB) is sufficient.
constexpr size_t kSmemBytes = 8 * 1024 * sizeof(uint32_t);  // 32KB
constexpr int kSmemInputSize = kSmemBytes / (2 * sizeof(int));

// Multi-CTA path for small batches with long rows (e.g. decode/verify at long context):
// splits each row across kMultiChunks CTAs so all SMs participate in the 2-pass scan.
constexpr int kMultiChunks = 16;
constexpr uint32_t kMultiThreads = 512;
constexpr int kMultiThreshold = 8192;

struct FastTopKParams {
  const float* __restrict__ input;         // [B, input_stride]
  const int32_t* __restrict__ row_starts;  // [B]
  int32_t* __restrict__ indices;           // [B, kTopK]
  const int32_t* __restrict__ lengths;     // [B]
  int64_t input_stride;
};

struct FastTopKMultiParams {
  const float* __restrict__ input;         // [B, input_stride]
  const int32_t* __restrict__ row_starts;  // [B]
  int32_t* __restrict__ indices;           // [B, kTopK]
  const int32_t* __restrict__ lengths;     // [B]
  int32_t* __restrict__ partial_hist;      // [B, kMultiChunks, 256]
  int32_t* __restrict__ cand_idx;          // [B, kSmemInputSize]
  int32_t* __restrict__ cand_hist;         // [B, kMultiChunks, 256]
  int32_t* __restrict__ row_meta;          // [B, 2] -> (gt_total, eq_total)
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

template <int kTopK>
SGL_DEVICE void radix_refine_4rounds(
    const float* __restrict__ input,
    int* __restrict__ index,
    int row_start,
    int topk,
    int s_histogram_buf[2][256 + 128],
    int& s_counter,
    int& s_threshold_bin_id,
    int s_num_input[2],
    int s_input_idx[][kSmemInputSize]) {
  constexpr auto BLOCK_SIZE = kThreadsPerBlock;
  constexpr auto RADIX = 256;
  auto& s_histogram = s_histogram_buf[0];
  const int tx = threadIdx.x;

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

#pragma unroll 4
  for (int round = 0; round < 4; ++round) {
    __shared__ int s_last_remain;
    const auto r_idx = round % 2;

    const auto _raw_num_input = s_num_input[r_idx];
    const auto num_input = (_raw_num_input < kSmemInputSize) ? _raw_num_input : kSmemInputSize;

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
            if (pos < kSmemInputSize) {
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

// Radix-select top-k. Assumes length > kTopK (checked by the caller).
template <int kTopK>
SGL_DEVICE void radix_select_topk(const float* __restrict__ input, int* __restrict__ index, int row_start, int length) {
  int topk = kTopK;
  constexpr auto BLOCK_SIZE = kThreadsPerBlock;
  constexpr auto RADIX = 256;

  alignas(128) __shared__ int s_histogram_buf[2][RADIX + 128];
  alignas(128) __shared__ int s_counter;
  alignas(128) __shared__ int s_threshold_bin_id;
  alignas(128) __shared__ int s_num_input[2];

  auto& s_histogram = s_histogram_buf[0];
  extern __shared__ int s_input_idx[][kSmemInputSize];

  const int tx = threadIdx.x;

  // stage 1: 8bit coarse histogram
  if (tx < RADIX + 1) s_histogram[tx] = 0;
  __syncthreads();

  for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
    const auto bin = convert_to_uint8(input[idx + row_start]);
    ::atomicAdd(&s_histogram[bin], 1);
  }
  __syncthreads();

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
  }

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
      if (pos < kSmemInputSize) {
        s_input_idx[0][pos] = idx;
        const auto bin = convert_to_uint32(raw_input);
        const auto sub_bin = (bin >> 24) & 0xFF;
        ::atomicAdd(&s_histogram[sub_bin], 1);
      }
    }
  }
  __syncthreads();

  radix_refine_4rounds<kTopK>(
      input, index, row_start, topk, s_histogram_buf, s_counter, s_threshold_bin_id, s_num_input, s_input_idx);
}

template <int kTopK, bool kUsePDL>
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
  } else {
    radix_select_topk<kTopK>(score, indice, row_start, length);
  }

  device::PDLTriggerSecondary<kUsePDL>();
}

// Stage 1 (multi-CTA): per-chunk 8-bit coarse histogram with 4-way replicated smem and float4 loads.
template <bool kUsePDL>
__global__ __launch_bounds__(fast_topk_detail::kMultiThreads) void fast_topk_multi_hist_kernel(
    const fast_topk_detail::FastTopKMultiParams __grid_constant__ params) {
  using namespace fast_topk_detail;
  device::PDLWaitPrimary<kUsePDL>();

  const int p = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  const int length = params.lengths[b];
  if (length <= kMultiThreshold) {
    device::PDLTriggerSecondary<kUsePDL>();
    return;
  }

  const int row_start = params.row_starts != nullptr ? params.row_starts[b] : 0;
  const float* __restrict__ row_ptr = params.input + static_cast<int64_t>(b) * params.input_stride + row_start;
  const int chunk = (length + kMultiChunks - 1) / kMultiChunks;
  const int lo = p * chunk;
  const int hi = min(length, lo + chunk);

  __shared__ int s_hist[4][256];
  const int tx = threadIdx.x;
  for (int i = tx; i < 4 * 256; i += kMultiThreads) {
    (&s_hist[0][0])[i] = 0;
  }
  __syncthreads();

  if (lo < hi) {
    const int bank = tx & 3;
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(row_ptr + lo);
    const int align_mis = static_cast<int>(((16u - (base_addr & 15u)) & 15u) >> 2);
    const int head_end = min(hi, lo + align_mis);
    for (int idx = lo + tx; idx < head_end; idx += kMultiThreads) {
      ::atomicAdd(&s_hist[bank][convert_to_uint8(row_ptr[idx])], 1);
    }
    const int vec_lo = head_end;
    const int vec_count = (hi > vec_lo) ? ((hi - vec_lo) >> 2) : 0;
    const float4* __restrict__ vptr = reinterpret_cast<const float4*>(row_ptr + vec_lo);
    for (int v = tx; v < vec_count; v += kMultiThreads) {
      const float4 f = vptr[v];
      ::atomicAdd(&s_hist[bank][convert_to_uint8(f.x)], 1);
      ::atomicAdd(&s_hist[bank][convert_to_uint8(f.y)], 1);
      ::atomicAdd(&s_hist[bank][convert_to_uint8(f.z)], 1);
      ::atomicAdd(&s_hist[bank][convert_to_uint8(f.w)], 1);
    }
    const int tail_lo = vec_lo + (vec_count << 2);
    for (int idx = tail_lo + tx; idx < hi; idx += kMultiThreads) {
      ::atomicAdd(&s_hist[bank][convert_to_uint8(row_ptr[idx])], 1);
    }
  }
  __syncthreads();

  if (tx < 256) {
    params.partial_hist[(b * kMultiChunks + p) * 256 + tx] =
        s_hist[0][tx] + s_hist[1][tx] + s_hist[2][tx] + s_hist[3][tx];
  }
  device::PDLTriggerSecondary<kUsePDL>();
}

// Stage 2 (multi-CTA): reduce partial histograms, find threshold bin & exact per-chunk offsets,
// write >threshold indices directly into output and ==threshold candidates into cand_idx + cand_hist.
template <int kTopK, bool kUsePDL>
__global__ __launch_bounds__(fast_topk_detail::kMultiThreads) void fast_topk_multi_filter_kernel(
    const fast_topk_detail::FastTopKMultiParams __grid_constant__ params) {
  using namespace fast_topk_detail;
  device::PDLWaitPrimary<kUsePDL>();

  const int p = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  const int length = params.lengths[b];
  if (length <= kMultiThreshold) {
    device::PDLTriggerSecondary<kUsePDL>();
    return;
  }

  constexpr int RADIX = 256;
  alignas(128) __shared__ int s_hist_buf[2][RADIX + 128];
  alignas(128) __shared__ int s_before[RADIX];
  alignas(128) __shared__ int s_sub_hist[RADIX];
  __shared__ int s_thr;
  __shared__ int s_gt_total;
  __shared__ int s_eq_total;
  __shared__ int s_base_gt;
  __shared__ int s_gt_cnt;
  __shared__ int s_eq_cnt;

  const int tx = threadIdx.x;
  if (tx < RADIX) {
    int tot = 0;
    int bef = 0;
#pragma unroll
    for (int q = 0; q < kMultiChunks; ++q) {
      const int v = params.partial_hist[(b * kMultiChunks + q) * RADIX + tx];
      tot += v;
      if (q < p) bef += v;
    }
    s_hist_buf[0][tx] = tot;
    s_before[tx] = bef;
    s_sub_hist[tx] = 0;
  }
  if (tx == RADIX) {
    s_hist_buf[0][RADIX] = 0;
    s_hist_buf[1][RADIX] = 0;
  }
  if (tx == 0) {
    s_base_gt = 0;
    s_gt_cnt = 0;
    s_eq_cnt = 0;
  }
  __syncthreads();

#pragma unroll 8
  for (int i = 0; i < 8; ++i) {
    if (tx < RADIX) {
      const int j = 1 << i;
      const int k = i & 1;
      int value = s_hist_buf[k][tx];
      if (tx < RADIX - j) {
        value += s_hist_buf[k][tx + j];
      }
      s_hist_buf[k ^ 1][tx] = value;
    }
    __syncthreads();
  }

  if (tx < RADIX && s_hist_buf[0][tx] > kTopK && s_hist_buf[0][tx + 1] <= kTopK) {
    s_thr = tx;
    s_gt_total = s_hist_buf[0][tx + 1];
    s_eq_total = s_hist_buf[0][tx] - s_hist_buf[0][tx + 1];
  }
  __syncthreads();

  const int thr = s_thr;
  const int gt_total = s_gt_total;
  const int eq_total = s_eq_total;
  const int remain = kTopK - gt_total;
  if (p == 0 && tx == 0) {
    params.row_meta[b * 2 + 0] = gt_total;
    params.row_meta[b * 2 + 1] = eq_total;
  }
  if (remain > 0 && eq_total > kSmemInputSize) {
    device::PDLTriggerSecondary<kUsePDL>();
    return;
  }

  if (tx < RADIX && tx > thr) {
    const int v = s_before[tx];
    if (v > 0) ::atomicAdd(&s_base_gt, v);
  }
  __syncthreads();

  const int base_gt = s_base_gt;
  const int base_eq = s_before[thr];
  const int row_start = params.row_starts != nullptr ? params.row_starts[b] : 0;
  const float* __restrict__ row_ptr = params.input + static_cast<int64_t>(b) * params.input_stride + row_start;
  int32_t* __restrict__ indice = params.indices + static_cast<int64_t>(b) * kTopK;
  int32_t* __restrict__ cand_row = params.cand_idx + static_cast<int64_t>(b) * kSmemInputSize;

  const int chunk = (length + kMultiChunks - 1) / kMultiChunks;
  const int lo = p * chunk;
  const int hi = min(length, lo + chunk);

  auto process_elem = [&](int idx, float val) {
    const int bin = static_cast<int>(convert_to_uint8(val));
    if (bin > thr) {
      const int pos = ::atomicAdd(&s_gt_cnt, 1);
      indice[base_gt + pos] = idx;
    } else if (remain > 0 && bin == thr) {
      const int pos = ::atomicAdd(&s_eq_cnt, 1);
      cand_row[base_eq + pos] = idx;
      const uint32_t sub = (convert_to_uint32(val) >> 24) & 0xFF;
      ::atomicAdd(&s_sub_hist[sub], 1);
    }
  };

  if (lo < hi) {
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(row_ptr + lo);
    const int align_mis = static_cast<int>(((16u - (base_addr & 15u)) & 15u) >> 2);
    const int head_end = min(hi, lo + align_mis);
    for (int idx = lo + tx; idx < head_end; idx += kMultiThreads) {
      process_elem(idx, row_ptr[idx]);
    }
    const int vec_lo = head_end;
    const int vec_count = (hi > vec_lo) ? ((hi - vec_lo) >> 2) : 0;
    const float4* __restrict__ vptr = reinterpret_cast<const float4*>(row_ptr + vec_lo);
    for (int v = tx; v < vec_count; v += kMultiThreads) {
      const float4 f = vptr[v];
      const int base_idx = vec_lo + (v << 2);
      process_elem(base_idx + 0, f.x);
      process_elem(base_idx + 1, f.y);
      process_elem(base_idx + 2, f.z);
      process_elem(base_idx + 3, f.w);
    }
    const int tail_lo = vec_lo + (vec_count << 2);
    for (int idx = tail_lo + tx; idx < hi; idx += kMultiThreads) {
      process_elem(idx, row_ptr[idx]);
    }
  }
  __syncthreads();

  if (remain > 0 && tx < RADIX) {
    params.cand_hist[(b * kMultiChunks + p) * RADIX + tx] = s_sub_hist[tx];
  }
  device::PDLTriggerSecondary<kUsePDL>();
}

// Stage 3 (1 CTA per row): refine the small threshold-bin candidate set (or handle short/overflow rows).
template <int kTopK, bool kUsePDL>
__global__ __launch_bounds__(fast_topk_detail::kThreadsPerBlock) void fast_topk_multi_refine_kernel(
    const fast_topk_detail::FastTopKMultiParams __grid_constant__ params) {
  using namespace fast_topk_detail;
  device::PDLWaitPrimary<kUsePDL>();

  const int b = static_cast<int>(blockIdx.x);
  const int row_start = params.row_starts != nullptr ? params.row_starts[b] : 0;
  const int length = params.lengths[b];
  int32_t* __restrict__ indice = params.indices + static_cast<int64_t>(b) * kTopK;
  const float* __restrict__ score = params.input + static_cast<int64_t>(b) * params.input_stride;

  if (length <= kTopK) {
    naive_topk<kTopK>(indice, length);
    device::PDLTriggerSecondary<kUsePDL>();
    return;
  }
  if (length <= kMultiThreshold) {
    radix_select_topk<kTopK>(score, indice, row_start, length);
    device::PDLTriggerSecondary<kUsePDL>();
    return;
  }

  const int gt_total = params.row_meta[b * 2 + 0];
  const int eq_total = params.row_meta[b * 2 + 1];
  const int remain = kTopK - gt_total;
  if (remain == 0) {
    device::PDLTriggerSecondary<kUsePDL>();
    return;
  }
  if (eq_total > kSmemInputSize) {
    radix_select_topk<kTopK>(score, indice, row_start, length);
    device::PDLTriggerSecondary<kUsePDL>();
    return;
  }

  constexpr int RADIX = 256;
  alignas(128) __shared__ int s_histogram_buf[2][RADIX + 128];
  alignas(128) __shared__ int s_counter;
  alignas(128) __shared__ int s_threshold_bin_id;
  alignas(128) __shared__ int s_num_input[2];
  extern __shared__ int s_input_idx[][kSmemInputSize];

  const int tx = threadIdx.x;
  if (tx < RADIX) {
    int sum = 0;
#pragma unroll
    for (int q = 0; q < kMultiChunks; ++q) {
      sum += params.cand_hist[(b * kMultiChunks + q) * RADIX + tx];
    }
    s_histogram_buf[0][tx] = sum;
  }
  if (tx == RADIX) {
    s_histogram_buf[0][RADIX] = 0;
    s_histogram_buf[1][RADIX] = 0;
  }
  if (tx == 0) {
    s_counter = gt_total;
    s_num_input[0] = eq_total;
  }
  const int32_t* __restrict__ cand_row = params.cand_idx + static_cast<int64_t>(b) * kSmemInputSize;
  for (int i = tx; i < eq_total; i += kThreadsPerBlock) {
    s_input_idx[0][i] = cand_row[i];
  }
  __syncthreads();

  radix_refine_4rounds<kTopK>(
      score, indice, row_start, remain, s_histogram_buf, s_counter, s_threshold_bin_id, s_num_input, s_input_idx);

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
 */
template <int kTopK, bool kUsePDL>
struct FastTopKKernel {
  static constexpr auto kernel = fast_topk_detail::fast_topk_kernel<kTopK, kUsePDL>;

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

  static void run_multi(
      const tvm::ffi::TensorView score,
      const tvm::ffi::Optional<tvm::ffi::TensorView> row_starts,
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView lengths,
      const tvm::ffi::TensorView partial_hist,
      const tvm::ffi::TensorView cand_idx,
      const tvm::ffi::TensorView cand_hist,
      const tvm::ffi::TensorView row_meta) {
    using namespace host;
    using namespace fast_topk_detail;
    auto B = SymbolicSize{"batch"};
    auto L = SymbolicSize{"length"};
    auto S = SymbolicSize{"input_stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();

    TensorMatcher({B, L}).with_strides({S, 1}).with_dtype<fp32_t>().with_device(device).verify(score);
    const int32_t* row_starts_ptr = nullptr;
    if (row_starts.has_value()) {
      TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(row_starts.value());
      row_starts_ptr = static_cast<const int32_t*>(row_starts.value().data_ptr());
    }
    TensorMatcher({B, kTopK}).with_dtype<int32_t>().with_device(device).verify(indices);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(lengths);
    TensorMatcher({B, kMultiChunks, 256}).with_dtype<int32_t>().with_device(device).verify(partial_hist);
    TensorMatcher({B, kSmemInputSize}).with_dtype<int32_t>().with_device(device).verify(cand_idx);
    TensorMatcher({B, kMultiChunks, 256}).with_dtype<int32_t>().with_device(device).verify(cand_hist);
    TensorMatcher({B, 2}).with_dtype<int32_t>().with_device(device).verify(row_meta);

    const auto params = FastTopKMultiParams{
        .input = static_cast<const float*>(score.data_ptr()),
        .row_starts = row_starts_ptr,
        .indices = static_cast<int32_t*>(indices.data_ptr()),
        .lengths = static_cast<const int32_t*>(lengths.data_ptr()),
        .partial_hist = static_cast<int32_t*>(partial_hist.data_ptr()),
        .cand_idx = static_cast<int32_t*>(cand_idx.data_ptr()),
        .cand_hist = static_cast<int32_t*>(cand_hist.data_ptr()),
        .row_meta = static_cast<int32_t*>(row_meta.data_ptr()),
        .input_stride = S.unwrap(),
    };

    const auto num_rows = static_cast<uint32_t>(B.unwrap());
    const dim3 grid_multi(kMultiChunks, num_rows);
    const auto dev = device.unwrap();
    LaunchKernel(grid_multi, kMultiThreads, dev).enable_pdl(kUsePDL)(fast_topk_multi_hist_kernel<kUsePDL>, params);
    LaunchKernel(grid_multi, kMultiThreads, dev)
        .enable_pdl(kUsePDL)(fast_topk_multi_filter_kernel<kTopK, kUsePDL>, params);
    LaunchKernel(num_rows, kThreadsPerBlock, dev, kSmemBytes)
        .enable_pdl(kUsePDL)(fast_topk_multi_refine_kernel<kTopK, kUsePDL>, params);
  }
};

}  // namespace sglang
