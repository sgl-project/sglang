#pragma once

#include <sgl_kernel/math.cuh>

#include <sgl_kernel/distributed/fusion.cuh>
#include <sgl_kernel/distributed/push/prologue/common.cuh>

#include <tvm/ffi/optional.h>

#include <cstdint>

namespace sglang::device::distributed::push {

using tvm::ffi::Optional, tvm::ffi::TensorView;

/// The top-k sum prologue: `routed_scale * sum_k partial[row, k]` in fp32, rounded to bf16,
/// optionally plus `shared_output[row]` in bf16 (`kMode == ADD`).
template <uint32_t kHiddenSize, uint32_t kTopK, SharedExpertMode kMode = SharedExpertMode::NONE>
struct TopKSum {
  static_assert(kMode != SharedExpertMode::GATED, "TopKSum supports NONE and ADD shared expert modes");

 public:
  using Vec = VecStorage<bf16_t>;

  struct Params {
    const bf16_t* partial;        // [num_tokens, kTopK, kHiddenSize]
    const bf16_t* shared_output;  // [num_tokens, kHiddenSize] (kMode != NONE)
    float routed_scale;
  };

  SGL_DEVICE TopKSum(const Params& p, uint32_t row, uint32_t col, uint32_t vid)
      : m_params(p), m_row(row), m_col(col), m_vid(vid) {}

  SGL_DEVICE Vec load() const {
    using enum SharedExpertMode;
    [[maybe_unused]] Vec shared;
    if constexpr (kMode != NONE) {
      shared.load(assume_global(m_params.shared_output), m_vid);
    }
    Vec in[kTopK];
#pragma unroll
    for (uint32_t k = 0; k < kTopK; ++k) {
      in[k].load(assume_global(m_params.partial) + (static_cast<int64_t>(m_row) * kTopK + k) * kHiddenSize, m_col);
    }
    fp32x2_t acc[kVecPairs<bf16_t>]{};
#pragma unroll
    for (uint32_t k = 0; k < kTopK; ++k) {
#pragma unroll
      for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
        const auto [x, y] = cast<fp32x2_t>(in[k][j]);
        acc[j].x += x;
        acc[j].y += y;
      }
    }
    Vec out;
#pragma unroll
    for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
      const auto x = acc[j].x * m_params.routed_scale;
      const auto y = acc[j].y * m_params.routed_scale;
      const auto routed = cast<bf16x2_t>(fp32x2_t{x, y});
      if constexpr (kMode == NONE) {
        out[j] = routed;
      } else {
        out[j] = __hadd2(routed, shared[j]);
      }
    }
    return out;
  }

  static Params
  make_params(CallShape& shape, TensorView partial, float routed_scale, Optional<TensorView> shared_output = {}) {
    using enum SharedExpertMode;
    CHECK_HOST(shared_output.has_value() == (kMode != NONE));
    host::TensorMatcher({shape.m_tokens, kTopK, kHiddenSize})  //
        .with_dtype<bf16_t>()
        .with_device(shape.m_device)
        .ensure_alignment(16)
        .verify(partial);
    if constexpr (kMode != NONE) shape.verify_tensor(*shared_output, kHiddenSize);
    return {
        .partial = get_pointer<const bf16_t>(partial),
        .shared_output = get_pointer<const bf16_t>(shared_output),
        .routed_scale = routed_scale,
    };
  }

 private:
  const Params& m_params;
  uint32_t m_row;
  uint32_t m_col;
  uint32_t m_vid;
};

// Beam 1.0 & Triton deferred MoE finalize
static_assert(Prologue<TopKSum<5120, 8>>);
static_assert(Prologue<TopKSum<5120, 8, SharedExpertMode::ADD>>);

}  // namespace sglang::device::distributed::push
