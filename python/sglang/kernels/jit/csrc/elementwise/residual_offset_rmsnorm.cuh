/**
 * \brief Optional residual add followed by offset RMSNorm, one block per row.
 *
 *   residual += delta                                        (FP32, in place, only when delta is given)
 *   out       = residual * rsqrt(mean(residual^2) + eps) * (1 + weight)
 *
 * residual: [rows, H] fp32. delta, out: [rows, H] bf16. weight: [H] fp32, constant.
 */
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/cta.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cstdint>

namespace sglang {

template <uint32_t H, uint32_t kThreads, bool kHasDelta, bool kUsePDL>
__global__ void __launch_bounds__(kThreads) residual_offset_rmsnorm_kernel(
    fp32_t* __restrict__ residual,
    const bf16_t* __restrict__ delta,
    const fp32_t* __restrict__ weight,
    bf16_t* __restrict__ out,
    float eps) {
  using namespace device;
  constexpr uint32_t kVecs = H / 4 / kThreads;
  using fvec_t = AlignedVector<fp32x2_t, 2>;
  using bvec_t = AlignedVector<bf16x2_t, 2>;
  __shared__ float s_sum[kThreads / kWarpThreads];
  const int64_t row = static_cast<int64_t>(blockIdx.x) * H;
  residual += row;
  delta += row;
  out += row;

  fvec_t h[kVecs], g[kVecs];
#pragma unroll
  for (uint32_t i = 0; i < kVecs; ++i)
    g[i].load(weight, threadIdx.x + i * kThreads);
  PDLWaitPrimary<kUsePDL>();
  PDLTriggerSecondary<kUsePDL>();

  float sum = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < kVecs; ++i)
    h[i].load(residual, threadIdx.x + i * kThreads);
  if constexpr (kHasDelta) {
    bvec_t d[kVecs];
#pragma unroll
    for (uint32_t i = 0; i < kVecs; ++i)
      d[i].load(delta, threadIdx.x + i * kThreads);
#pragma unroll
    for (uint32_t i = 0; i < kVecs; ++i) {
#pragma unroll
      for (uint32_t j = 0; j < 2; ++j) {
        const auto df = cast<fp32x2_t>(d[i][j]);
        h[i][j].x += df.x;
        h[i][j].y += df.y;
      }
      h[i].store(residual, threadIdx.x + i * kThreads);
    }
  }
#pragma unroll
  for (uint32_t i = 0; i < kVecs; ++i) {
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) {
      sum = fmaf(h[i][j].x, h[i][j].x, sum);
      sum = fmaf(h[i][j].y, h[i][j].y, sum);
    }
  }
  sum = cta::reduce_sum<kThreads>(sum, s_sum);
  const float scale = 1.0f / sqrtf(sum / static_cast<float>(H) + eps);
#pragma unroll
  for (uint32_t i = 0; i < kVecs; ++i) {
    bvec_t y;
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) {
      y[j] = cast<bf16x2_t>(fp32x2_t{h[i][j].x * scale * (1.0f + g[i][j].x), h[i][j].y * scale * (1.0f + g[i][j].y)});
    }
    y.store(out, threadIdx.x + i * kThreads);
  }
}

template <uint32_t H, uint32_t kThreads, bool kHasDelta, bool kUsePDL>
struct ResidualOffsetRMSNormKernel {
  static_assert(H % (4 * kThreads) == 0, "each thread needs whole vectors of four elements");

  static void
  run(const tvm::ffi::TensorView residual,
      const tvm::ffi::Optional<tvm::ffi::TensorView> delta,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView out,
      double eps) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    auto R = SymbolicSize{"rows"};
    TensorMatcher({R, H}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(residual);
    TensorMatcher({H}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(weight);
    TensorMatcher({R, H}).with_dtype<bf16_t>().with_device(device).ensure_alignment(8).verify(out);
    const bf16_t* delta_ptr = nullptr;
    if constexpr (kHasDelta) {
      CHECK_HOST(delta.has_value()) << "this instance adds delta, and none was given";
      TensorMatcher({R, H}).with_dtype<bf16_t>().with_device(device).ensure_alignment(8).verify(delta.value());
      delta_ptr = static_cast<const bf16_t*>(delta.value().data_ptr());
    }
    const auto rows = static_cast<uint32_t>(R.unwrap());
    if (rows == 0) return;
    LaunchKernel(rows, kThreads, device.unwrap())
        .enable_pdl(kUsePDL)(
            residual_offset_rmsnorm_kernel<H, kThreads, kHasDelta, kUsePDL>,
            static_cast<fp32_t*>(residual.data_ptr()),
            delta_ptr,
            static_cast<const fp32_t*>(weight.data_ptr()),
            static_cast<bf16_t*>(out.data_ptr()),
            static_cast<float>(eps));
  }
};

}  // namespace sglang
