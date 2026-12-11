#pragma once

#include <sgl_kernel/once.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <flashinfer/air_top_p.cuh>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>

namespace sglang {

/**
 * Top-p target probabilities of a speculative verify, from logits, in one host call:
 * temperature softmax, the top-p threshold, and the renormalized kept set.
 *
 * The threshold comes from FlashInfer's deterministic AIR radix kernels, launched here
 * unchanged, so the kept set is the one `top_p_renorm_probs(is_deterministic=True)` keeps
 * on the same probabilities.
 *
 * The softmax normalizes a row with one maximum and one sum, `p = exp(l / T - M) / Z`, so
 * equal logits get equal bits and the threshold keeps or drops a group of tied tokens as a
 * whole. Every float operation that a compiler could fuse or reorder is written with a
 * round-to-nearest intrinsic, and every sum adds its terms in a fixed order (strided per
 * thread, a shuffle tree per warp, warps then slices in index order): the same logits give
 * the same bits on every call and every device of one architecture. The slicing of a row
 * depends on the vocabulary size only, never on the batch or the device.
 *
 * `plain_radix`: AIR's search with float histograms instead of its deterministic one with
 * integer mantissa sums; the first pass is the part that gets cheaper. Atomic float adds
 * have no fixed order, so where the mass crossing top_p is within float rounding the
 * threshold can move from one call to the next, by a few tail tokens or one tie group (the
 * kept set stays whole tie groups); the softmax, and the renorm of a given threshold, keep
 * their fixed bits. For ranks that sample only their own requests.
 */
namespace dspark_top_p {

namespace air = flashinfer::sampling::air_top_p;

inline constexpr uint32_t kThreads = 256;
inline constexpr uint32_t kNumWarps = kThreads / device::kWarpSize;
inline constexpr uint32_t kSliceLen = 4096;
inline constexpr uint32_t kMaxSlices = 64;
static_assert(kMaxSlices <= kThreads);

struct SliceStats {
  float max;  // of the scaled logits in the slice; -inf if none is finite
  float sum;  // of exp(scaled - max) over the slice
};

struct Params {
  const float* logits;        // [rows][logits_stride]
  const float* temperatures;  // one per `rows_per_request` rows
  const float* top_ps;        // one per `rows_per_request` rows; nullptr for the softmax alone
  float* probs;               // [rows][vocab]: softmax, then the renormalized kept set
  float* masked_logits;       // [rows][masked_stride], or nullptr; may be `logits`
  SliceStats* stats;          // [rows][num_slices]
  float* kept;                // [rows][num_slices]
  float* kept_min;            // [rows][num_slices]: smallest kept logit of the slice
  float* logit_thresholds;    // [rows], or nullptr
  float* row_top_p;           // [rows]
  const air::Counter<float>* counters;
  int64_t logits_stride;
  int64_t masked_stride;
  uint32_t vocab;
  uint32_t slice_len;
  uint32_t num_slices;
  uint32_t rows_per_request;
};

/// \brief Sum of one value per thread, in an order fixed by the block shape. Every thread
///        gets the result.
SGL_DEVICE float block_sum(float value, float* s_warp, float* s_block) {
  for (uint32_t offset = device::kWarpSize / 2; offset > 0; offset /= 2) {
    value = __fadd_rn(value, __shfl_xor_sync(0xffffffffu, value, offset));
  }
  if (threadIdx.x % device::kWarpSize == 0) s_warp[threadIdx.x / device::kWarpSize] = value;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0f;
    for (uint32_t w = 0; w < kNumWarps; ++w)
      total = __fadd_rn(total, s_warp[w]);
    *s_block = total;
  }
  __syncthreads();
  return *s_block;
}

SGL_DEVICE float block_max(float value, float* s_warp, float* s_block) {
  for (uint32_t offset = device::kWarpSize / 2; offset > 0; offset /= 2) {
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
  }
  if (threadIdx.x % device::kWarpSize == 0) s_warp[threadIdx.x / device::kWarpSize] = value;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = s_warp[0];
    for (uint32_t w = 1; w < kNumWarps; ++w)
      total = fmaxf(total, s_warp[w]);
    *s_block = total;
  }
  __syncthreads();
  return *s_block;
}

SGL_DEVICE float block_min(float value, float* s_warp, float* s_block) {
  return -block_max(-value, s_warp, s_block);
}

SGL_DEVICE float scaled_exp(float logit, float temperature, float max) {
  return expf(__fsub_rn(__fdiv_rn(logit, temperature), max));
}

/// \brief One block per (slice, row): the slice's maximum and its sum of exponentials.
__global__ __launch_bounds__(kThreads) void slice_stats_kernel(const __grid_constant__ Params p) {
  constexpr float kNegInf = -std::numeric_limits<float>::infinity();
  __shared__ float s_warp[kNumWarps];
  __shared__ float s_block;
  const uint32_t row = blockIdx.y;
  const uint32_t part = blockIdx.x;
  const float temperature = p.temperatures[row / p.rows_per_request];
  const float* logits = p.logits + row * p.logits_stride;
  const uint32_t begin = part * p.slice_len;
  const uint32_t end = min(begin + p.slice_len, p.vocab);

  float thread_max = kNegInf;
  for (uint32_t i = begin + threadIdx.x; i < end; i += kThreads) {
    thread_max = fmaxf(thread_max, __fdiv_rn(logits[i], temperature));
  }
  const float slice_max = block_max(thread_max, s_warp, &s_block);

  float thread_sum = 0.0f;
  // A slice with nothing finite contributes nothing (exp(-inf - -inf) is NaN).
  if (slice_max != kNegInf) {
    for (uint32_t i = begin + threadIdx.x; i < end; i += kThreads) {
      thread_sum = __fadd_rn(thread_sum, scaled_exp(logits[i], temperature, slice_max));
    }
  }
  const float slice_sum = block_sum(thread_sum, s_warp, &s_block);

  if (threadIdx.x == 0) {
    p.stats[row * p.num_slices + part] = {slice_max, slice_sum};
    if (part == 0 && p.top_ps != nullptr) p.row_top_p[row] = p.top_ps[row / p.rows_per_request];
  }
}

/// \brief One block per (slice, row): the row's probabilities for the slice. Each block
///        combines the row's slices the same way, so the row has one maximum and one sum.
__global__ __launch_bounds__(kThreads) void softmax_kernel(const __grid_constant__ Params p) {
  constexpr float kNegInf = -std::numeric_limits<float>::infinity();
  __shared__ float s_terms[kMaxSlices];
  __shared__ float s_row[2];
  const uint32_t row = blockIdx.y;
  const uint32_t part = blockIdx.x;
  const float temperature = p.temperatures[row / p.rows_per_request];
  const SliceStats* stats = p.stats + row * p.num_slices;

  if (threadIdx.x == 0) {
    float row_max = kNegInf;
    for (uint32_t s = 0; s < p.num_slices; ++s)
      row_max = fmaxf(row_max, stats[s].max);
    s_row[0] = row_max;
  }
  __syncthreads();
  const float row_max = s_row[0];
  if (threadIdx.x < p.num_slices) {
    const SliceStats slice = stats[threadIdx.x];
    s_terms[threadIdx.x] = slice.max == kNegInf ? 0.0f : __fmul_rn(slice.sum, expf(__fsub_rn(slice.max, row_max)));
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float row_sum = 0.0f;
    for (uint32_t s = 0; s < p.num_slices; ++s)
      row_sum = __fadd_rn(row_sum, s_terms[s]);
    s_row[1] = row_sum;
  }
  __syncthreads();
  const float row_sum = s_row[1];

  const float* logits = p.logits + row * p.logits_stride;
  float* probs = p.probs + static_cast<uint64_t>(row) * p.vocab;
  const uint32_t begin = part * p.slice_len;
  const uint32_t end = min(begin + p.slice_len, p.vocab);
  for (uint32_t i = begin + threadIdx.x; i < end; i += kThreads) {
    probs[i] = __fdiv_rn(scaled_exp(logits[i], temperature, row_max), row_sum);
  }
}

SGL_DEVICE float row_threshold(const Params& p, uint32_t row) {
  return air::twiddleOut<float>(p.counters[row].kthValueBits, false);
}

/// \brief One block per (slice, row): the slice's probability mass at or above the threshold.
__global__ __launch_bounds__(kThreads) void kept_sum_kernel(const __grid_constant__ Params p) {
  __shared__ float s_warp[kNumWarps];
  __shared__ float s_block;
  const uint32_t row = blockIdx.y;
  const uint32_t part = blockIdx.x;
  const float threshold = row_threshold(p, row);
  const float* probs = p.probs + static_cast<uint64_t>(row) * p.vocab;
  const uint32_t begin = part * p.slice_len;
  const uint32_t end = min(begin + p.slice_len, p.vocab);

  float thread_sum = 0.0f;
  for (uint32_t i = begin + threadIdx.x; i < end; i += kThreads) {
    const float value = probs[i];
    if (value >= threshold) thread_sum = __fadd_rn(thread_sum, value);
  }
  const float slice_sum = block_sum(thread_sum, s_warp, &s_block);
  if (threadIdx.x == 0) p.kept[row * p.num_slices + part] = slice_sum;
  if (p.logit_thresholds != nullptr) {
    const float* logits = p.logits + row * p.logits_stride;
    float thread_min = std::numeric_limits<float>::infinity();
    for (uint32_t i = begin + threadIdx.x; i < end; i += kThreads) {
      if (probs[i] >= threshold) thread_min = fminf(thread_min, logits[i]);
    }
    const float slice_min = block_min(thread_min, s_warp, &s_block);
    if (threadIdx.x == 0) p.kept_min[row * p.num_slices + part] = slice_min;
  }
}

/// \brief One block per (slice, row): rescale what the threshold keeps, zero the rest, in place.
__global__ __launch_bounds__(kThreads) void renorm_kernel(const __grid_constant__ Params p) {
  __shared__ float s_norm;
  const uint32_t row = blockIdx.y;
  const uint32_t part = blockIdx.x;
  if (threadIdx.x == 0) {
    const float* kept = p.kept + row * p.num_slices;
    float total = 0.0f;
    for (uint32_t s = 0; s < p.num_slices; ++s)
      total = __fadd_rn(total, kept[s]);
    // The guard FlashInfer's own renorm applies.
    s_norm = total > 1e-8f ? __fdiv_rn(1.0f, total) : 1.0f;
  }
  __syncthreads();
  const float norm = s_norm;
  const float threshold = row_threshold(p, row);
  float* probs = p.probs + static_cast<uint64_t>(row) * p.vocab;
  const uint32_t begin = part * p.slice_len;
  const uint32_t end = min(begin + p.slice_len, p.vocab);
  for (uint32_t i = begin + threadIdx.x; i < end; i += kThreads) {
    const float value = probs[i];
    probs[i] = value >= threshold ? __fmul_rn(value, norm) : 0.0f;
  }
}

/// \brief One block per (slice, row): the logits the threshold keeps, -inf for the rest.
///        A softmax of the result has the support of the renormalized probabilities.
__global__ __launch_bounds__(kThreads) void mask_logits_kernel(const __grid_constant__ Params p) {
  constexpr float kNegInf = -std::numeric_limits<float>::infinity();
  __shared__ float s_warp[kNumWarps];
  __shared__ float s_block;
  const uint32_t row = blockIdx.y;
  const uint32_t part = blockIdx.x;
  const float threshold = row_threshold(p, row);
  const float* probs = p.probs + static_cast<uint64_t>(row) * p.vocab;
  const float* logits = p.logits + row * p.logits_stride;
  float* masked = p.masked_logits + row * p.masked_stride;
  const uint32_t begin = part * p.slice_len;
  const uint32_t end = min(begin + p.slice_len, p.vocab);
  float thread_min = -kNegInf;
  for (uint32_t i = begin + threadIdx.x; i < end; i += kThreads) {
    const bool keep = probs[i] >= threshold;
    const float logit = logits[i];
    if (keep) thread_min = fminf(thread_min, logit);
    masked[i] = keep ? logit : kNegInf;
  }
  if (p.logit_thresholds != nullptr) {
    const float slice_min = block_min(thread_min, s_warp, &s_block);
    if (threadIdx.x == 0) p.kept_min[row * p.num_slices + part] = slice_min;
  }
}

/// \brief One thread per row: the smallest logit the threshold keeps. A minimum has no
///        order of evaluation, so every rank holding the same logits gets the same bits;
///        `logit >= threshold` is the kept set wherever the softmax is monotone.
__global__ void logit_threshold_kernel(const __grid_constant__ Params p, uint32_t rows) {
  const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  const float* kept_min = p.kept_min + row * p.num_slices;
  float row_min = std::numeric_limits<float>::infinity();
  for (uint32_t s = 0; s < p.num_slices; ++s)
    row_min = fminf(row_min, kept_min[s]);
  p.logit_thresholds[row] = row_min;
}

inline uint32_t num_slices(uint32_t vocab) {
  return std::clamp(host::div_ceil(vocab, kSliceLen), 1u, kMaxSlices);
}

/// \brief Byte offsets of the workspace regions, each aligned for its type.
struct Layout {
  size_t counters, histograms, count_histograms, buf1, buf2, stats, kept, kept_min, row_top_p, total;

  Layout(uint32_t rows, uint32_t vocab) {
    using HistT = air::HisT<true, float>;
    auto take = [offset = size_t{0}](size_t bytes) mutable {
      const auto begin = offset;
      offset += (bytes + 255) / 256 * 256;
      return begin;
    };
    const size_t buf_bytes = sizeof(float) * air::calcBufLen<float>(static_cast<air::IdxT>(vocab)) * rows;
    counters = take(sizeof(air::Counter<float>) * rows);
    histograms = take(sizeof(HistT) * air::NUM_BUCKETS * rows);
    count_histograms = take(sizeof(air::IdxT) * air::NUM_BUCKETS * rows);
    buf1 = take(buf_bytes);
    buf2 = take(buf_bytes);
    stats = take(sizeof(SliceStats) * num_slices(vocab) * rows);
    kept = take(sizeof(float) * num_slices(vocab) * rows);
    kept_min = take(sizeof(float) * num_slices(vocab) * rows);
    row_top_p = take(sizeof(float) * rows);
    total = take(0);
  }
};

}  // namespace dspark_top_p

struct DSparkTopPProbsKernel {
  static int64_t workspace_bytes(int64_t rows, int64_t vocab) {
    return static_cast<int64_t>(dspark_top_p::Layout(static_cast<uint32_t>(rows), static_cast<uint32_t>(vocab)).total);
  }

  /**
   * \brief `probs` gets the renormalized kept set. With `masked_logits`, that tensor gets the
   *        kept logits (-inf elsewhere) instead and `probs` keeps the plain softmax. With
   *        `logit_thresholds`, that tensor also gets each row's smallest kept logit. With
   *        `top_ps` absent, stop after the softmax (what the threshold is then taken on).
   */
  static void
  run(tvm::ffi::TensorView logits,
      tvm::ffi::TensorView temperatures,
      tvm::ffi::Optional<tvm::ffi::TensorView> top_ps,
      tvm::ffi::TensorView probs,
      tvm::ffi::TensorView workspace,
      int64_t rows_per_request,
      tvm::ffi::Optional<tvm::ffi::TensorView> masked_logits,
      tvm::ffi::Optional<tvm::ffi::TensorView> logit_thresholds,
      int64_t plain_radix) {
    using namespace host;
    using namespace dspark_top_p;
    auto R = SymbolicSize{"rows"};
    auto V = SymbolicSize{"vocab"};
    auto B = SymbolicSize{"requests"};
    auto W = SymbolicSize{"workspace_bytes"};
    auto device_ = SymbolicDevice{};
    TensorMatcher({R, V})  //
        .with_strides({-1, 1})
        .with_device<kDLCUDA>(device_)
        .with_dtype<float>()
        .verify(logits);
    TensorMatcher({R, V})  //
        .with_device<kDLCUDA>(device_)
        .with_dtype<float>()
        .verify(probs);
    TensorMatcher({B})  //
        .with_device<kDLCUDA>(device_)
        .with_dtype<float>()
        .verify(temperatures);
    if (top_ps.has_value()) {
      TensorMatcher({B})  //
          .with_device<kDLCUDA>(device_)
          .with_dtype<float>()
          .verify(top_ps.value());
    }
    if (masked_logits.has_value()) {
      CHECK_HOST(top_ps.has_value()) << "dspark_top_p_probs: masked logits need top_ps";
      TensorMatcher({R, V})  //
          .with_strides({-1, 1})
          .with_device<kDLCUDA>(device_)
          .with_dtype<float>()
          .verify(masked_logits.value());
    }
    if (logit_thresholds.has_value()) {
      CHECK_HOST(top_ps.has_value()) << "dspark_top_p_probs: logit thresholds need top_ps";
      TensorMatcher({R})  //
          .with_device<kDLCUDA>(device_)
          .with_dtype<float>()
          .verify(logit_thresholds.value());
    }
    TensorMatcher({W})  //
        .with_device<kDLCUDA>(device_)
        .with_dtype<uint8_t>()
        .verify(workspace);

    constexpr uint32_t kMaxGridDimY = 65535;  // CUDA limit
    const auto rows = static_cast<uint32_t>(R.unwrap());
    const auto vocab = static_cast<uint32_t>(V.unwrap());
    if (rows == 0) return;
    CHECK_HOST(rows <= kMaxGridDimY) << "dspark_top_p_probs: " << rows << " rows exceed one grid";
    CHECK_HOST(vocab > 0 && V.unwrap() <= std::numeric_limits<int32_t>::max());
    CHECK_HOST(rows_per_request > 0 && B.unwrap() * rows_per_request == rows)
        << "dspark_top_p_probs: " << rows << " rows are not " << B.unwrap() << " requests of " << rows_per_request;
    const auto layout = Layout(rows, vocab);
    CHECK_HOST(static_cast<size_t>(W.unwrap()) >= layout.total)
        << "dspark_top_p_probs: workspace holds " << W.unwrap() << " bytes, need " << layout.total;
    auto* const ws = static_cast<uint8_t*>(workspace.data_ptr());
    CHECK_HOST(reinterpret_cast<uintptr_t>(ws) % alignof(air::Counter<float>) == 0);

    using HistT = air::HisT<true, float>;
    auto* const counters = reinterpret_cast<air::Counter<float>*>(ws + layout.counters);
    auto* const histograms = reinterpret_cast<HistT*>(ws + layout.histograms);
    auto* const count_histograms = reinterpret_cast<air::IdxT*>(ws + layout.count_histograms);
    auto* const buf1 = reinterpret_cast<float*>(ws + layout.buf1);
    auto* const buf2 = reinterpret_cast<float*>(ws + layout.buf2);
    const auto slices = num_slices(vocab);
    const auto params = Params{
        .logits = static_cast<const float*>(logits.data_ptr()),
        .temperatures = static_cast<const float*>(temperatures.data_ptr()),
        .top_ps = top_ps.has_value() ? static_cast<const float*>(top_ps.value().data_ptr()) : nullptr,
        .probs = static_cast<float*>(probs.data_ptr()),
        .masked_logits = masked_logits.has_value() ? static_cast<float*>(masked_logits.value().data_ptr()) : nullptr,
        .stats = reinterpret_cast<SliceStats*>(ws + layout.stats),
        .kept = reinterpret_cast<float*>(ws + layout.kept),
        .kept_min = reinterpret_cast<float*>(ws + layout.kept_min),
        .logit_thresholds =
            logit_thresholds.has_value() ? static_cast<float*>(logit_thresholds.value().data_ptr()) : nullptr,
        .row_top_p = reinterpret_cast<float*>(ws + layout.row_top_p),
        .counters = counters,
        .logits_stride = logits.stride(0),
        .masked_stride = masked_logits.has_value() ? masked_logits.value().stride(0) : 0,
        .vocab = vocab,
        .slice_len = div_ceil(vocab, slices),
        .num_slices = slices,
        .rows_per_request = static_cast<uint32_t>(rows_per_request),
    };

    const auto device = device_.unwrap();
    const auto stream = LaunchKernel::resolve_device(device);
    const auto grid = dim3{slices, rows};
    LaunchKernel(grid, kThreads, stream)(slice_stats_kernel, params);
    LaunchKernel(grid, kThreads, stream)(softmax_kernel, params);
    if (!top_ps.has_value()) return;

    // FlashInfer's AIR top-p, as its own launcher runs it, up to the threshold. The
    // workspace's histogram area is sized for the deterministic search's wider bins.
    const auto air_threshold = [&](auto deterministic) {
      constexpr bool kDeterministic = decltype(deterministic)::value;
      using Hist = air::HisT<kDeterministic, float>;
      static_assert(sizeof(Hist) <= sizeof(HistT) && alignof(Hist) <= alignof(HistT));
      const auto radix_blocks = init_once(std::make_tuple(rows, vocab, device.device_id), [&] {
        return air::CalcAirTopPBlockNum<kDeterministic, float>(
            static_cast<int>(rows), static_cast<int>(vocab), static_cast<int>(runtime::get_sm_count(device.device_id)));
      });
      auto* const hist = reinterpret_cast<Hist*>(histograms);
      LaunchKernel(rows, 256, stream)(
          air::AirTopPRenormInitKernel<float, Hist>,
          counters,
          static_cast<int>(vocab),
          static_cast<const float*>(params.probs),
          params.row_top_p,
          0.0f,
          hist,
          count_histograms);
      for (int pass = 0; pass < air::NUM_PASSES<float>; ++pass) {
        LaunchKernel(dim3{radix_blocks, rows}, air::BLOCK_SIZE, stream)(
            air::AirTopPRenormRadixKernel<kDeterministic, float>, counters, hist, count_histograms, pass, buf1, buf2);
      }
    };
    if (plain_radix != 0) {
      air_threshold(std::false_type{});
    } else {
      air_threshold(std::true_type{});
    }

    if (masked_logits.has_value()) {
      LaunchKernel(grid, kThreads, stream)(mask_logits_kernel, params);
    } else {
      LaunchKernel(grid, kThreads, stream)(kept_sum_kernel, params);
      LaunchKernel(grid, kThreads, stream)(renorm_kernel, params);
    }
    if (logit_thresholds.has_value()) {
      LaunchKernel(div_ceil(rows, kThreads), kThreads, stream)(logit_threshold_kernel, params, rows);
    }
  }
};

}  // namespace sglang
