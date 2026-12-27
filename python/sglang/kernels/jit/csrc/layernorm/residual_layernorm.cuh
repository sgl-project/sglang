#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cstdint>

namespace sglang {

struct ResidualLayerNormParams {
  fp32_t* __restrict__ residual;
  const bf16_t* __restrict__ delta;
  const fp32_t* __restrict__ weight;
  const fp32_t* __restrict__ bias;
  bf16_t* __restrict__ output;
  uint32_t num_rows;
  float eps;
};

/**
 * \brief One row per warp: residual += delta, then affine LayerNorm to bf16.
 *
 * \tparam kWidth Row width, a multiple of 128 so each lane owns whole fp32x4 vectors.
 * \tparam kRowsPerCTA Warps per CTA.
 * \tparam kHasDelta Add `delta` and write `residual` back.
 */
template <uint32_t kWidth, uint32_t kRowsPerCTA, bool kHasDelta, bool kUsePDL>
__global__ void residual_layernorm_kernel(const __grid_constant__ ResidualLayerNormParams params) {
  using namespace device;
  constexpr uint32_t kVec = 4;
  constexpr uint32_t kLanes = 32;
  static_assert(kWidth % (kLanes * kVec) == 0);
  constexpr uint32_t kPacks = kWidth / (kLanes * kVec);
  static_assert(kPacks <= 16, "a lane holds its share of the row in registers");
  using F32Vec = AlignedVector<fp32_t, kVec>;
  using BF16Vec = AlignedVector<bf16_t, kVec>;

  const uint32_t row = blockIdx.x * kRowsPerCTA + threadIdx.x / kLanes;
  if (row >= params.num_rows) return;
  const uint32_t lane = threadIdx.x % kLanes;
  const int64_t base = static_cast<int64_t>(row) * (kWidth / kVec) + lane;

  PDLWaitPrimary<kUsePDL>();
  F32Vec x[kPacks];
  BF16Vec d[kPacks];
#pragma unroll
  for (uint32_t p = 0; p < kPacks; ++p) {
    x[p].load(params.residual, base + p * kLanes);
    if constexpr (kHasDelta) d[p].load(params.delta, base + p * kLanes);
  }

  float sum = 0.0f;
#pragma unroll
  for (uint32_t p = 0; p < kPacks; ++p) {
    if constexpr (kHasDelta) {
#pragma unroll
      for (uint32_t i = 0; i < kVec; ++i)
        x[p][i] += cast<fp32_t>(d[p][i]);
      x[p].store(params.residual, base + p * kLanes);
    }
    sum += (x[p][0] + x[p][1]) + (x[p][2] + x[p][3]);
  }
  constexpr float kInvWidth = 1.0f / static_cast<float>(kWidth);
  const float mean = warp::reduce_sum(sum) * kInvWidth;

  // Centered second pass: the variance does not cancel when |mean| is large.
  float squares = 0.0f;
#pragma unroll
  for (uint32_t p = 0; p < kPacks; ++p) {
#pragma unroll
    for (uint32_t i = 0; i < kVec; ++i) {
      const float centered = x[p][i] - mean;
      x[p][i] = centered;
      squares = fmaf(centered, centered, squares);
    }
  }
  const float rstd = math::rsqrt(warp::reduce_sum(squares) * kInvWidth + params.eps);

#pragma unroll
  for (uint32_t p = 0; p < kPacks; ++p) {
    F32Vec w, b;
    BF16Vec out;
    w.load(params.weight, lane + p * kLanes);
    b.load(params.bias, lane + p * kLanes);
#pragma unroll
    for (uint32_t i = 0; i < kVec; ++i)
      out[i] = cast<bf16_t>(fmaf(x[p][i] * rstd, w[i], b[i]));
    out.store(params.output, base + p * kLanes);
  }
  PDLTriggerSecondary<kUsePDL>();
}

/**
 * \brief Validate and launch the residual update plus LayerNorm.
 *
 * \param residual fp32 [rows, width], updated in place when `delta` is given
 * \param delta    bf16 [rows, width] or None
 * \param weight   fp32 [width]
 * \param bias     fp32 [width]
 * \param output   bf16 [rows, width]
 */
template <uint32_t kWidth, uint32_t kRowsPerCTA, bool kUsePDL>
void residual_layernorm(
    tvm::ffi::TensorView residual,
    tvm::ffi::Optional<tvm::ffi::TensorView> delta,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView bias,
    tvm::ffi::TensorView output,
    float eps) {
  using namespace host;

  auto rows = SymbolicSize{"rows"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLGPU>();

  TensorMatcher({rows, kWidth})  //
      .with_dtype<fp32_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(residual);
  TensorMatcher({kWidth})  //
      .with_dtype<fp32_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(weight)
      .verify(bias);
  TensorMatcher({rows, kWidth})  //
      .with_dtype<bf16_t>()
      .with_device(device_)
      .ensure_alignment(8)
      .verify(output);
  if (delta.has_value()) {
    TensorMatcher({rows, kWidth})  //
        .with_dtype<bf16_t>()
        .with_device(device_)
        .ensure_alignment(8)
        .verify(delta.value());
  }

  const uint32_t num_rows = static_cast<uint32_t>(rows.unwrap());
  if (num_rows == 0) return;
  const auto params = ResidualLayerNormParams{
      .residual = static_cast<fp32_t*>(residual.data_ptr()),
      .delta = delta.has_value() ? static_cast<const bf16_t*>(delta.value().data_ptr()) : nullptr,
      .weight = static_cast<const fp32_t*>(weight.data_ptr()),
      .bias = static_cast<const fp32_t*>(bias.data_ptr()),
      .output = static_cast<bf16_t*>(output.data_ptr()),
      .num_rows = num_rows,
      .eps = eps,
  };
  const uint32_t grid = div_ceil(num_rows, kRowsPerCTA);
  const auto launch = [&](auto kernel) {
    LaunchKernel(grid, kRowsPerCTA * 32, device_.unwrap()).enable_pdl(kUsePDL)(kernel, params);
  };
  if (delta.has_value()) {
    launch(residual_layernorm_kernel<kWidth, kRowsPerCTA, true, kUsePDL>);
  } else {
    launch(residual_layernorm_kernel<kWidth, kRowsPerCTA, false, kUsePDL>);
  }
}

}  // namespace sglang
