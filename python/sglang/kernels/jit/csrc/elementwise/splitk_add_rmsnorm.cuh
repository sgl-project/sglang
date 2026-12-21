#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

/// \brief Operands of the split-K sum + fused add RMSNorm. Row strides are in elements.
struct SplitKAddRMSNormParams {
  const float* __restrict__ partial;  // [S, T, H] contiguous FP32 split-K partials
  void* __restrict__ residual;        // [T, H], updated in place
  const void* __restrict__ weight;    // [H] the RMSNorm weight
  void* __restrict__ out;             // [T, H] the normalized rows
  int64_t num_tokens;
  int64_t residual_stride;
  int64_t out_stride;
  float eps;
};

namespace splitk_add_rmsnorm {

template <typename T>
SGL_DEVICE T* assume_global(T* ptr) {
  __builtin_assume(__isGlobal(ptr));
  return ptr;
}

}  // namespace splitk_add_rmsnorm

/**
 * \brief One CTA per token, 16 elements per thread. x = T(sum_s partial[s]) in index order with one rounding, as
 * _splitk_sum_kernel; then RMSNorm's JIT fused add (megamoe_epilogue.cuh's body): residual = T(x + residual) and
 * out = T(residual * w * rstd), so both outputs equal the unfused _splitk_sum + fused_add_rmsnorm chain's.
 */
template <int64_t kDim, int64_t kSplit, bool kUsePDL>
__global__
__launch_bounds__(kDim / 16) void splitk_add_rmsnorm_kernel(const SplitKAddRMSNormParams __grid_constant__ params) {
  using namespace device;
  using T2 = packed_t<bf16_t>;
  constexpr uint32_t kPacks = 8;
  using vec_t = AlignedVector<T2, kPacks>;
  using fvec_t = AlignedVector<fp32x2_t, 4>;
  constexpr uint32_t kThreads = kDim / (2 * kPacks);
  constexpr uint32_t kWarps = kThreads / kWarpThreads;
  constexpr float kInvDim = 1.0f / static_cast<float>(kDim);
  constexpr bool kMixedFMA = SGL_ARCH_BLACKWELL_OR_GREATER;
  static_assert(kDim % (2 * kPacks) == 0 && kThreads % kWarpThreads == 0 && kThreads <= 1024 && kSplit >= 2);
  using SumOp = ReductionTrait<ReductionOp::SUM, T2>;
  using splitk_add_rmsnorm::assume_global;

  const uint32_t tid = threadIdx.x;
  const uint32_t lane_id = tid % kWarpThreads;
  const uint32_t warp_id = tid / kWarpThreads;
  const int64_t row = blockIdx.x;
  __shared__ float s_partial[kWarps];

  vec_t weight;
  weight.load(params.weight, tid);

  PDLWaitPrimary<kUsePDL>();

  const float* base = params.partial + row * kDim;
  const int64_t split_stride = params.num_tokens * kDim;
  fvec_t a0, a1;
  a0.load(assume_global(base), 2 * tid);
  a1.load(assume_global(base), 2 * tid + 1);
#pragma unroll
  for (int64_t s = 1; s < kSplit; ++s) {
    fvec_t b0, b1;
    b0.load(assume_global(base + s * split_stride), 2 * tid);
    b1.load(assume_global(base + s * split_stride), 2 * tid + 1);
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      a0[j] = fp32x2_t{__fadd_rn(a0[j].x, b0[j].x), __fadd_rn(a0[j].y, b0[j].y)};
      a1[j] = fp32x2_t{__fadd_rn(a1[j].x, b1[j].x), __fadd_rn(a1[j].y, b1[j].y)};
    }
  }
  vec_t x;
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    x[j] = cast<T2>(a0[j]);
    x[j + 4] = cast<T2>(a1[j]);
  }

  vec_t res;
  const auto residual_ptr = assume_global(pointer::offset<bf16_t>(params.residual, row * params.residual_stride));
  res.load(residual_ptr, tid);
#pragma unroll
  for (uint32_t j = 0; j < kPacks; ++j)
    x[j] = SumOp::reduce(x[j], res[j]);
  x.store(residual_ptr, tid);

  float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
  for (uint32_t j = 0; j < kPacks; ++j) {
    if constexpr (kMixedFMA) {
      const auto& e = unpack(x[j]);
      acc0 = math::fma_f32_bf16(e[0], e[0], acc0);
      acc1 = math::fma_f32_bf16(e[1], e[1], acc1);
    } else {
      const auto v = cast<fp32x2_t>(x[j]);
      acc0 = fmaf(v.x, v.x, acc0);
      acc1 = fmaf(v.y, v.y, acc1);
    }
  }
  float sum = warp::reduce_sum<kWarpThreads>(acc0 + acc1);
  if (lane_id == 0) s_partial[warp_id] = sum;
  __syncthreads();
  sum = 0.0f;
#pragma unroll
  for (uint32_t w = 0; w < kWarps; ++w)
    sum += s_partial[w];
  const float r = math::rsqrt(sum * kInvDim + params.eps);

  vec_t out;
#pragma unroll
  for (uint32_t j = 0; j < kPacks; ++j) {
    if constexpr (kMixedFMA) {
      const auto& e = unpack(x[j]);
      const auto& g = unpack(weight[j]);
      out[j] = cast<T2>(fp32x2_t{math::fma_f32_bf16(e[0], g[0], -0.0f) * r, math::fma_f32_bf16(e[1], g[1], -0.0f) * r});
    } else {
      const auto v = cast<fp32x2_t>(x[j]);
      const auto g = cast<fp32x2_t>(weight[j]);
      out[j] = cast<T2>(fp32x2_t{v.x * g.x * r, v.y * g.y * r});
    }
  }
  out.store(assume_global(pointer::offset<bf16_t>(params.out, row * params.out_stride)), tid);

  PDLTriggerSecondary<kUsePDL>();
}

template <int64_t kDim, int64_t kSplit, bool kUsePDL>
struct SplitKAddRMSNormKernel {
  static constexpr uint32_t kThreads = kDim / 16;
  static constexpr uint32_t kVecBytes = 32;

  /// \brief `residual = T(T(sum_s partial[s]) + residual)` in place and `out` its RMSNorm.
  static void
  run(const tvm::ffi::TensorView partial,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView out,
      float eps) {
    using namespace host;
    auto N = SymbolicSize{"num_tokens"};
    auto device_sym = SymbolicDevice{};
    device_sym.set_options<kDLCUDA>();
    for (const auto& t : {residual, out}) {
      TensorMatcher({N, kDim})  //
          .with_strides({-1, 1})
          .with_dtype<bf16_t>()
          .with_device(device_sym)
          .ensure_alignment(kVecBytes)
          .verify(t);
    }
    TensorMatcher({kSplit, N, kDim})  // partial (contiguous: checked by the caller)
        .with_strides({-1, -1, 1})
        .with_dtype<fp32_t>()
        .with_device(device_sym)
        .ensure_alignment(kVecBytes)
        .verify(partial);
    TensorMatcher({kDim})  // weight
        .with_dtype<bf16_t>()
        .with_device(device_sym)
        .ensure_alignment(kVecBytes)
        .verify(weight);

    const int64_t num_tokens = N.unwrap();
    const auto params = SplitKAddRMSNormParams{
        .partial = static_cast<const float*>(partial.data_ptr()),
        .residual = residual.data_ptr(),
        .weight = weight.data_ptr(),
        .out = out.data_ptr(),
        .num_tokens = num_tokens,
        .residual_stride = residual.stride(0),
        .out_stride = out.stride(0),
        .eps = eps,
    };
    if (num_tokens == 0) return;
    CHECK_HOST(num_tokens <= INT32_MAX) << "too many tokens: " << num_tokens;
    LaunchKernel(static_cast<uint32_t>(num_tokens), kThreads, device_sym.unwrap())  //
        .enable_pdl(kUsePDL)(splitk_add_rmsnorm_kernel<kDim, kSplit, kUsePDL>, params);
  }
};

}  // namespace sglang
