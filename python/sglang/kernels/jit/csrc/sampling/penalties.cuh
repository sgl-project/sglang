#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>

namespace sglang {

/// The division of torch.compile's `apply_scaling_penalties`, which is not IEEE-rounded.
SGL_DEVICE float penalty_div(float x, float y) {
  float result;
  asm("div.full.f32 %0, %1, %2;" : "=f"(result) : "f"(x), "f"(y));
  return result;
}

SGL_DEVICE void penalty_mark_bit(uint32_t* bits, int64_t token, int64_t chunk_begin, uint32_t chunk) {
  const int64_t local = token - chunk_begin;
  if (0 <= local && local < static_cast<int64_t>(chunk)) {
    atomicOr(&bits[local / 32], 1u << (local % 32));
  }
}

struct Penalty {
  float additive;
  float scaling;
};

struct PenaltyCoefficients {
  float frequency;
  float presence;
  float repetition;
};

/// The _rn intrinsics keep the compiler from contracting these into an FMA, to
/// match the eager tables of `_compute_logit_penalties`.
SGL_DEVICE Penalty compute_penalty(
    bool has_frequency,
    bool has_presence,
    bool has_min_new_tokens,
    const PenaltyCoefficients& c,
    int32_t count,
    bool blocked) {
  float additive = 0.0f;
  if (has_frequency) additive = __fadd_rn(additive, -__fmul_rn(static_cast<float>(count), c.frequency));
  if (has_presence) additive = __fadd_rn(additive, -(count > 0 ? c.presence : 0.0f));
  if (has_min_new_tokens) additive = __fadd_rn(additive, blocked ? -INFINITY : 0.0f);
  return {additive, count > 0 ? c.repetition : 1.0f};
}

SGL_DEVICE float scale_logit(float x, float scaling) {
  return x < 0.0f ? __fmul_rn(x, scaling) : penalty_div(x, scaling);
}

/// One logit as non-speculative decoding penalizes it: `logits.add_` rounded to
/// T, then the compiled `apply_scaling_penalties`, rounded on store.
/// Skips `penalty_div` when `active_scale` is false (scaling == 1.0f): when
/// `has_additive` is false, `__fmul_rn(x, 1.0f)` still canonicalizes NaNs and
/// preserves every other bit pattern (including -0.0f), matching `scale_logit(x, 1.0f)`.
template <typename T>
SGL_DEVICE T penalize_logit(T logit, Penalty penalty, bool has_additive, bool has_repetition, bool active_scale) {
  float x = device::cast<float>(logit);
  if (has_additive) {
    x = device::cast<float>(device::cast<T>(__fadd_rn(x, penalty.additive)));
  }
  if (active_scale) {
    x = scale_logit(x, penalty.scaling);
  } else if (!has_additive && has_repetition) {
    x = __fmul_rn(x, 1.0f);
  }
  return device::cast<T>(x);
}

/// `penalize_logit` of two logits converted as a pair; bit i of `active_scale`
/// marks logit i as having scaling != 1.0f.
template <typename T>
SGL_DEVICE packed_t<T> penalize_pair(
    packed_t<T> logits, Penalty first, Penalty second, bool has_additive, bool has_repetition, uint32_t active_scale) {
  if (has_additive) {
    const fp32x2_t x = device::cast<fp32x2_t>(logits);
    logits = device::cast<packed_t<T>>(fp32x2_t{__fadd_rn(x.x, first.additive), __fadd_rn(x.y, second.additive)});
  }
  const bool canonicalize = !has_additive && has_repetition;
  if (active_scale != 0u || canonicalize) {
    fp32x2_t y = device::cast<fp32x2_t>(logits);
    if (active_scale & 1u) {
      y.x = scale_logit(y.x, first.scaling);
    } else if (canonicalize) {
      y.x = __fmul_rn(y.x, 1.0f);
    }
    if (active_scale & 2u) {
      y.y = scale_logit(y.y, second.scaling);
    } else if (canonicalize) {
      y.y = __fmul_rn(y.y, 1.0f);
    }
    logits = device::cast<packed_t<T>>(y);
  }
  return logits;
}

SGL_DEVICE uint32_t penalty_diff_bits(fp32x2_t a, fp32x2_t b) {
  return (__float_as_uint(a.x) ^ __float_as_uint(b.x)) | (__float_as_uint(a.y) ^ __float_as_uint(b.y));
}

SGL_DEVICE uint32_t penalty_diff_bits(fp16x2_t a, fp16x2_t b) {
  return static_cast<uint32_t>(__half_as_ushort(a.x) ^ __half_as_ushort(b.x)) |
         static_cast<uint32_t>(__half_as_ushort(a.y) ^ __half_as_ushort(b.y));
}

SGL_DEVICE uint32_t penalty_diff_bits(bf16x2_t a, bf16x2_t b) {
  return static_cast<uint32_t>(__bfloat16_as_ushort(a.x) ^ __bfloat16_as_ushort(b.x)) |
         static_cast<uint32_t>(__bfloat16_as_ushort(a.y) ^ __bfloat16_as_ushort(b.y));
}

SGL_DEVICE uint32_t penalty_scalar_diff_bits(fp32_t a, fp32_t b) {
  return __float_as_uint(a) ^ __float_as_uint(b);
}

SGL_DEVICE uint32_t penalty_scalar_diff_bits(fp16_t a, fp16_t b) {
  return static_cast<uint32_t>(__half_as_ushort(a) ^ __half_as_ushort(b));
}

SGL_DEVICE uint32_t penalty_scalar_diff_bits(bf16_t a, bf16_t b) {
  return static_cast<uint32_t>(__bfloat16_as_ushort(a) ^ __bfloat16_as_ushort(b));
}

struct PenaltiesParams {
  void* __restrict__ logits;
  int64_t logits_stride;
  const int64_t* __restrict__ batch_indices;
  const int64_t* __restrict__ penalty_indices;
  const int32_t* __restrict__ counts;
  const int32_t* __restrict__ lens;
  // Null when no request of the step uses that penalty.
  const float* __restrict__ frequency;
  const float* __restrict__ presence;
  const float* __restrict__ repetition;
  const int32_t* __restrict__ min_new_tokens;
  const int64_t* __restrict__ stop_token_ids;
  int64_t num_stop_tokens;
  int32_t vocab_size;
  bool counts_vectorized;
  bool logits_vectorized;
};

constexpr uint32_t kPenaltiesThreads = 128;
constexpr uint32_t kPenaltiesVectorBytes = 16;

template <typename T>
struct PenaltiesLayout {
  static constexpr uint32_t kVec = kPenaltiesVectorBytes / sizeof(T);
  static constexpr uint32_t kChunk = kPenaltiesThreads * kVec;
  static constexpr uint32_t kChunkWords = kChunk / 32;
  static_assert(32 % kVec == 0, "a thread's bitmap bits sit in one word");
  static_assert(kChunkWords <= kPenaltiesThreads, "single-step stop_bits zeroing");
};

/// One CTA per (vocab chunk, penalized request). Applies additive, min_new_tokens,
/// and repetition penalties in place to the penalized rows of `logits`, skipping
/// stores for vectors whose bit pattern is unchanged.
template <typename T>
__global__ void apply_penalties_kernel(const __grid_constant__ PenaltiesParams p) {
  using Layout = PenaltiesLayout<T>;
  constexpr uint32_t kVec = Layout::kVec;
  constexpr uint32_t kChunk = Layout::kChunk;
  using LogitVec = device::AlignedVector<packed_t<T>, kVec / 2>;
  using CountVec = device::AlignedVector<int32_t, 4>;

  __shared__ uint32_t stop_bits[Layout::kChunkWords];

  const uint32_t tid = threadIdx.x;
  const int32_t vocab_size = p.vocab_size;
  const int64_t request = blockIdx.y;
  const int64_t batch_index = p.batch_indices[request];
  const int64_t penalty_index = p.penalty_indices[request];
  const int64_t chunk_begin = static_cast<int64_t>(blockIdx.x) * kChunk;
  const uint32_t local = tid * kVec;
  const int64_t v0 = chunk_begin + local;

  const bool has_frequency = p.frequency != nullptr;
  const bool has_presence = p.presence != nullptr;
  const bool has_min_new_tokens = p.min_new_tokens != nullptr;
  const bool has_additive = has_frequency || has_presence || has_min_new_tokens;
  const bool has_repetition = p.repetition != nullptr;

  const PenaltyCoefficients coefficients = {
      .frequency = has_frequency ? p.frequency[penalty_index] : 0.0f,
      .presence = has_presence ? p.presence[penalty_index] : 0.0f,
      .repetition = has_repetition ? p.repetition[penalty_index] : 1.0f,
  };

  const bool apply_stop_mask =
      has_min_new_tokens && p.lens[penalty_index] < p.min_new_tokens[penalty_index] && p.num_stop_tokens > 0;
  uint32_t is_blocked = 0u;
  if (apply_stop_mask) {
    if (tid < Layout::kChunkWords) stop_bits[tid] = 0u;
    __syncthreads();
    const int64_t* stops = p.stop_token_ids + penalty_index * p.num_stop_tokens;
    for (int64_t i = tid; i < p.num_stop_tokens; i += kPenaltiesThreads) {
      const int64_t tok = stops[i];
      if (0 <= tok && tok < vocab_size) {
        penalty_mark_bit(stop_bits, tok, chunk_begin, kChunk);
      }
    }
    __syncthreads();
    constexpr uint32_t kThreadMask = (1u << kVec) - 1u;
    is_blocked = (stop_bits[local / 32] >> (local % 32)) & kThreadMask;
  }

  if (v0 >= vocab_size) return;

  const bool req_needs_counts =
      coefficients.frequency != 0.0f || coefficients.presence != 0.0f || coefficients.repetition != 1.0f;
  const bool req_scales = has_repetition && coefficients.repetition != 1.0f;
  const bool whole_counts = p.counts_vectorized && v0 + kVec <= vocab_size;
  const bool whole_logits = p.logits_vectorized && v0 + kVec <= vocab_size;

  int32_t history_count[kVec];
  if (req_needs_counts) {
    const int32_t* counts = p.counts + penalty_index * vocab_size;
    if (whole_counts) {
#pragma unroll
      for (uint32_t i = 0; i < kVec / 4; ++i) {
        CountVec vec;
        vec.load(counts + v0, i);
#pragma unroll
        for (uint32_t e = 0; e < 4; ++e) {
          history_count[i * 4 + e] = vec[e];
        }
      }
    } else {
#pragma unroll
      for (uint32_t e = 0; e < kVec; ++e) {
        history_count[e] = v0 + e < vocab_size ? counts[v0 + e] : 0;
      }
    }
  } else {
#pragma unroll
    for (uint32_t e = 0; e < kVec; ++e) {
      history_count[e] = 0;
    }
  }

  T* row = static_cast<T*>(p.logits) + batch_index * p.logits_stride + v0;
  if (whole_logits) {
    LogitVec x;
    x.load(row);
    LogitVec y;
    uint32_t diff = 0u;
#pragma unroll
    for (uint32_t i = 0; i < kVec / 2; ++i) {
      const int32_t c0 = history_count[2 * i];
      const int32_t c1 = history_count[2 * i + 1];
      const Penalty p0 = compute_penalty(
          has_frequency, has_presence, has_min_new_tokens, coefficients, c0, (is_blocked >> (2 * i)) & 1u);
      const Penalty p1 = compute_penalty(
          has_frequency, has_presence, has_min_new_tokens, coefficients, c1, (is_blocked >> (2 * i + 1)) & 1u);
      const uint32_t active_scale = req_scales ? ((c0 > 0 ? 1u : 0u) | (c1 > 0 ? 2u : 0u)) : 0u;
      y[i] = penalize_pair<T>(x[i], p0, p1, has_additive, has_repetition, active_scale);
      diff |= penalty_diff_bits(x[i], y[i]);
    }
    if (diff != 0u) {
      y.store(row);
    }
  } else {
#pragma unroll
    for (uint32_t e = 0; e < kVec; ++e) {
      if (v0 + e < vocab_size) {
        const Penalty pen = compute_penalty(
            has_frequency, has_presence, has_min_new_tokens, coefficients, history_count[e], (is_blocked >> e) & 1u);
        const T orig = row[e];
        const T out = penalize_logit<T>(orig, pen, has_additive, has_repetition, req_scales && history_count[e] > 0);
        if (penalty_scalar_diff_bits(orig, out) != 0u) {
          row[e] = out;
        }
      }
    }
  }
}

/// Apply sampling penalties to the penalized rows of `logits` (`[bs, vocab]`)
/// in place; rows outside `batch_indices` are untouched. Shapes: see `penalties.py`.
template <typename T>
void apply_penalties(
    tvm::ffi::TensorView logits,
    tvm::ffi::TensorView batch_indices,
    tvm::ffi::TensorView penalty_indices,
    tvm::ffi::TensorView counts,
    tvm::ffi::TensorView lens,
    tvm::ffi::Optional<tvm::ffi::TensorView> frequency,
    tvm::ffi::Optional<tvm::ffi::TensorView> presence,
    tvm::ffi::Optional<tvm::ffi::TensorView> repetition,
    tvm::ffi::Optional<tvm::ffi::TensorView> min_new_tokens,
    tvm::ffi::Optional<tvm::ffi::TensorView> stop_token_ids) {
  using namespace host;
  using Layout = PenaltiesLayout<T>;
  SymbolicSize bs{"bs"}, vocab{"vocab"}, n{"num_penalized"}, num_rows{"num_history_rows"};
  SymbolicSize logits_stride{"logits_stride"}, counts_stride{"counts_stride"};
  SymbolicDevice device;
  device.set_options<kDLGPU>();

  TensorMatcher({bs, vocab})  //
      .with_strides({logits_stride, 1})
      .with_dtype<T>()
      .with_device(device)
      .verify(logits);
  TensorMatcher({n})  //
      .with_dtype<int64_t>()
      .with_device(device)
      .verify(batch_indices)
      .verify(penalty_indices);
  TensorMatcher({num_rows, vocab})  //
      .with_strides({counts_stride, 1})
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(counts);
  TensorMatcher({num_rows})  //
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(lens);

  auto per_row_float = [&](const tvm::ffi::Optional<tvm::ffi::TensorView>& t) -> const float* {
    if (!t.has_value()) return nullptr;
    TensorMatcher({num_rows})  //
        .with_dtype<float>()
        .with_device(device)
        .verify(t.value());
    return static_cast<const float*>(t.value().data_ptr());
  };
  const float* frequency_ptr = per_row_float(frequency);
  const float* presence_ptr = per_row_float(presence);
  const float* repetition_ptr = per_row_float(repetition);

  CHECK_HOST(min_new_tokens.has_value() == stop_token_ids.has_value())
      << "apply_penalties: min_new_tokens and stop_token_ids go together";
  const int32_t* min_new_tokens_ptr = nullptr;
  const int64_t* stop_token_ids_ptr = nullptr;
  int64_t num_stop_tokens = 0;
  if (min_new_tokens.has_value()) {
    SymbolicSize k{"num_stop_tokens"}, stop_stride{"stop_stride"};
    TensorMatcher({num_rows})  //
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(min_new_tokens.value());
    TensorMatcher({num_rows, k})  //
        .with_strides({stop_stride, 1})
        .with_dtype<int64_t>()
        .with_device(device)
        .verify(stop_token_ids.value());
    num_stop_tokens = k.unwrap();
    CHECK_HOST(num_stop_tokens == 0 || num_rows.unwrap() <= 1 || stop_stride.unwrap() == num_stop_tokens)
        << "apply_penalties: stop_token_ids must be contiguous";
    min_new_tokens_ptr = static_cast<const int32_t*>(min_new_tokens.value().data_ptr());
    stop_token_ids_ptr = static_cast<const int64_t*>(stop_token_ids.value().data_ptr());
  }

  const int64_t num_requests = n.unwrap();
  const int64_t vocab_size = vocab.unwrap();
  if (num_requests == 0 || vocab_size == 0) return;
  CHECK_HOST(bs.unwrap() > 0 && num_rows.unwrap() > 0)
      << "apply_penalties: empty logits or history table with " << num_requests << " requests";
  CHECK_HOST(num_rows.unwrap() == 1 || counts_stride.unwrap() == vocab_size)
      << "apply_penalties: counts must be contiguous";
  CHECK_HOST(vocab_size < (int64_t{1} << 31)) << "apply_penalties: vocab " << vocab_size << " overflows int32";
  CHECK_HOST(num_requests <= 65535) << "apply_penalties: " << num_requests << " requests exceed grid.y";

  const auto is_aligned = [](const void* ptr) { return reinterpret_cast<uintptr_t>(ptr) % kPenaltiesVectorBytes == 0; };
  const bool counts_vectorized = is_aligned(counts.data_ptr()) && (num_rows.unwrap() == 1 || vocab_size % 4 == 0);
  const bool logits_vectorized =
      is_aligned(logits.data_ptr()) && (bs.unwrap() == 1 || logits_stride.unwrap() % Layout::kVec == 0);

  const int64_t num_chunks = div_ceil(vocab_size, int64_t{Layout::kChunk});
  const auto params = PenaltiesParams{
      .logits = logits.data_ptr(),
      .logits_stride = logits_stride.unwrap(),
      .batch_indices = static_cast<const int64_t*>(batch_indices.data_ptr()),
      .penalty_indices = static_cast<const int64_t*>(penalty_indices.data_ptr()),
      .counts = static_cast<const int32_t*>(counts.data_ptr()),
      .lens = static_cast<const int32_t*>(lens.data_ptr()),
      .frequency = frequency_ptr,
      .presence = presence_ptr,
      .repetition = repetition_ptr,
      .min_new_tokens = min_new_tokens_ptr,
      .stop_token_ids = stop_token_ids_ptr,
      .num_stop_tokens = num_stop_tokens,
      .vocab_size = static_cast<int32_t>(vocab_size),
      .counts_vectorized = counts_vectorized,
      .logits_vectorized = logits_vectorized,
  };
  const dim3 grid(static_cast<uint32_t>(num_chunks), static_cast<uint32_t>(num_requests));
  LaunchKernel(grid, kPenaltiesThreads, device.unwrap())(apply_penalties_kernel<T>, params);
}

}  // namespace sglang
