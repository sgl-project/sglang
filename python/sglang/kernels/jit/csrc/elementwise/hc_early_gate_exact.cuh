#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/tile.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

namespace sglang {

struct HcInjectGateParams {
  const void *normed_residual, *inject_weight;
  float* gates;
};

// Preserve hc_combine's 16B stripes, pair sums, and serial eight-warp fold
// so gates match hc_combine bit-for-bit while reading normed_residual L2-hot.
template <int64_t kHcCount, int64_t kHiddenSize, bool kUsePDL, typename Float>
__global__ __launch_bounds__(256) void hc_inject_gate_exact_kernel(
    const HcInjectGateParams __grid_constant__ params) {
  using namespace device;
  using Float2 = packed_t<Float>;
  using Storage = AlignedVector<Float2, 4>;
  constexpr uint32_t kVecLen = 8, kNumThreads = 256, kNumWarps = kNumThreads / kWarpThreads;
  constexpr int64_t kRowSize = kHcCount * kHiddenSize;
  constexpr uint32_t kVecsPerRow = kRowSize / kVecLen;
  constexpr uint32_t kVecsPerThread = kVecsPerRow / kNumThreads;
  const auto gmem = tile::Memory<Storage>::cta(kNumThreads);
  const int64_t m = blockIdx.x;
  const auto n_ptr = pointer::offset<Float>(params.normed_residual, m * kRowSize);
  const auto w_ptr = static_cast<const Float*>(params.inject_weight);

  PDLWaitPrimary<kUsePDL>();
  Storage n_vec[kVecsPerThread];
#pragma unroll
  for (uint32_t j = 0; j < kVecsPerThread; ++j) {
    n_vec[j] = gmem.load(n_ptr, j);
  }
  float acc[kHcCount];
#pragma unroll
  for (int c = 0; c < kHcCount; ++c) {
    const auto wc_ptr = w_ptr + c * kRowSize;
    float sum = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kVecsPerThread; ++j) {
      const Storage w_vec = gmem.load(wc_ptr, j);
#pragma unroll
      for (uint32_t i = 0; i < kVecLen / 2; ++i) {
        const auto [nx, ny] = cast<fp32x2_t>(n_vec[j][i]);
        const auto [wx, wy] = cast<fp32x2_t>(w_vec[i]);
        sum += nx * wx + ny * wy;
      }
    }
    acc[c] = warp::reduce_sum(sum);
  }
  __shared__ float smem[kHcCount][kNumWarps];
  if (threadIdx.x % kWarpThreads == 0) {
#pragma unroll
    for (int c = 0; c < kHcCount; ++c) smem[c][threadIdx.x / kWarpThreads] = acc[c];
  }
  __syncthreads();
  for (uint32_t c = threadIdx.x; c < kHcCount; c += kNumThreads) {
    float total = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kNumWarps; ++w) total += smem[c][w];
    params.gates[m * kHcCount + c] = 2.0f / (1.0f + math::exp(-total / kHcCount));
  }
  PDLTriggerSecondary<kUsePDL>();
}

struct HcEarlyApplyParams {
  const void *block_output, *residual;
  const float* gates;
  void* output;
};

// One branch per CTA with no shared memory or barriers; uses 32B loads on Blackwell
// and 16B x 2 loads on earlier CUDA architectures.
template <int64_t kHcCount, int64_t kHiddenSize, bool kUsePDL, typename Float>
__global__ __launch_bounds__(kHiddenSize / 16) void hc_combine_apply_exact_kernel(
    const HcEarlyApplyParams __grid_constant__ params) {
  using namespace device;
  using Float2 = packed_t<Float>;
#if SGL_ARCH_BLACKWELL_OR_GREATER
  using Storage = AlignedVector<Float2, 8>;
  constexpr uint32_t kNumLoads = 1;
#else
  using Storage = AlignedVector<Float2, 4>;
  constexpr uint32_t kNumLoads = 2;
#endif
  constexpr uint32_t kVecLen = kNumLoads == 1 ? 8 : 4;
  constexpr auto kNumThreads = kHiddenSize / 16;
  const auto gmem = tile::Memory<Storage>::cta(kNumThreads);
  const int64_t bid = blockIdx.x;
  const int64_t m = bid / kHcCount;
  PDLWaitPrimary<kUsePDL>();
  const float a = params.gates[bid];
  const auto r_ptr = assume_global(static_cast<const Float*>(params.residual) + bid * kHiddenSize);
  const auto y_ptr = assume_global(static_cast<const Float*>(params.block_output) + m * kHiddenSize);
  const auto out_ptr = assume_global(static_cast<Float*>(params.output) + bid * kHiddenSize);
#pragma unroll
  for (uint32_t j = 0; j < kNumLoads; ++j) {
    const auto r_vec = gmem.load(r_ptr, j);
    const auto y_vec = gmem.load(y_ptr, j);
    Storage out_vec;
#pragma unroll
    for (uint32_t i = 0; i < kVecLen; ++i) {
      const auto [rx, ry] = cast<fp32x2_t>(r_vec[i]);
      const auto [yx, yy] = cast<fp32x2_t>(y_vec[i]);
      out_vec[i] = cast<Float2>(fp32x2_t{rx + a * yx, ry + a * yy});
    }
    gmem.store(out_ptr, out_vec, j);
  }
  PDLTriggerSecondary<kUsePDL>();
}

template <int64_t kHcCount, int64_t kHiddenSize, bool kUsePDL, typename Float>
struct HcEarlyGateExact {
  static_assert(sizeof(Float) == 2 && kHcCount > 0 && kHiddenSize > 0);
  static_assert(kHiddenSize <= 16384 && kHiddenSize % 512 == 0);
  static constexpr int64_t kWidth = kHcCount * kHiddenSize;
  static_assert(kWidth % 2048 == 0);
  using Tensor = tvm::ffi::TensorView;

  static void gate(Tensor x, Tensor inject, Tensor gates) {
    using namespace host;
    SymbolicSize m{"num_tokens"};
    SymbolicDevice dev;
    dev.set_options<kDLCUDA>();
    TensorMatcher({m, kWidth}).with_dtype<Float>().with_device(dev).verify(x);
    TensorMatcher({kHcCount, kWidth}).with_dtype<Float>().with_device(dev).verify(inject);
    TensorMatcher({m, kHcCount}).with_dtype<fp32_t>().with_device(dev).verify(gates);
    if (!m.unwrap()) return;
    const HcInjectGateParams params{x.data_ptr(), inject.data_ptr(), static_cast<float*>(gates.data_ptr())};
    LaunchKernel(m.unwrap(), 256, dev.unwrap()).enable_pdl(kUsePDL)(
        hc_inject_gate_exact_kernel<kHcCount, kHiddenSize, kUsePDL, Float>, params);
  }

  static void apply(Tensor y, Tensor r, Tensor gates, Tensor out) {
    using namespace host;
    SymbolicSize m{"num_tokens"};
    SymbolicDevice dev;
    dev.set_options<kDLCUDA>();
    TensorMatcher({m, kHiddenSize}).with_dtype<Float>().with_device(dev).verify(y);
    TensorMatcher({m, kWidth}).with_dtype<Float>().with_device(dev).verify(r).verify(out);
    TensorMatcher({m, kHcCount}).with_dtype<fp32_t>().with_device(dev).verify(gates);
    if (!m.unwrap()) return;
    const HcEarlyApplyParams params{y.data_ptr(), r.data_ptr(), static_cast<const float*>(gates.data_ptr()),
                                    out.data_ptr()};
    LaunchKernel(m.unwrap() * kHcCount, kHiddenSize / 16, dev.unwrap()).enable_pdl(kUsePDL)(
        hc_combine_apply_exact_kernel<kHcCount, kHiddenSize, kUsePDL, Float>, params);
  }
};

}  // namespace sglang
