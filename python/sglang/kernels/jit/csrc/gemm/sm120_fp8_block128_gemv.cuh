#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_fp8.h>

namespace sglang {

using namespace device;

// Single-token (M=1) FP8 GEMV for SM120 decode with 1x128 activation and
// 128x128 weight block scales: out[N] = sum_g (W[N, g] . x[g]) * xs[g] * ws[N/128, g].
// One warp owns one output row per K split; each lane reads 4 fp8 values per
// 128-wide group, so a warp covers one group per iteration.

constexpr uint32_t kBlock128 = 128;
constexpr uint32_t kFp8x4PerGroup = kBlock128 / 4;
static_assert(kFp8x4PerGroup == kWarpThreads, "one fp8x4 per lane covers a 128-wide group");

constexpr uint32_t kReduceThreads = 256;

template <uint32_t kNumWarps, uint32_t kGroupsPerSplit>
__global__ void __launch_bounds__(kNumWarps * kWarpThreads) sm120_fp8_block128_gemv_kernel(
    bf16_t* __restrict__ out,
    float* __restrict__ partial,
    const fp8x4_e4m3_t* __restrict__ xq,
    const float* __restrict__ xs,
    const fp8x4_e4m3_t* __restrict__ wq,
    const float* __restrict__ ws,
    uint32_t n,
    uint32_t groups) {
  const uint32_t row = blockIdx.x * kNumWarps + threadIdx.x / kWarpThreads;
  const uint32_t lane = get_lane_id();
  // Whole warps exit together, so the shuffle reduction below stays full-mask.
  if (row >= n) {
    return;
  }
  const fp8x4_e4m3_t* w_row = wq + static_cast<size_t>(row) * groups * kFp8x4PerGroup;
  const float* ws_row = ws + static_cast<size_t>(row / kBlock128) * groups;

  const uint32_t start = blockIdx.y * kGroupsPerSplit;
  const uint32_t end = min(start + kGroupsPerSplit, groups);
  float sum = 0.0f;
  for (uint32_t g = start; g < end; ++g) {
    const uint32_t i = g * kFp8x4PerGroup + lane;
    const float4 x = static_cast<float4>(xq[i]);
    const float4 w = static_cast<float4>(w_row[i]);
    float dot = x.x * w.x;
    dot = fmaf(x.y, w.y, dot);
    dot = fmaf(x.z, w.z, dot);
    dot = fmaf(x.w, w.w, dot);
    sum = fmaf(dot, xs[g] * ws_row[g], sum);
  }
  sum = warp::reduce_sum(sum);

  if (lane == 0) {
    if (gridDim.y == 1) {
      out[row] = cast<bf16_t>(sum);
    } else {
      partial[static_cast<size_t>(blockIdx.y) * n + row] = sum;
    }
  }
}

// Sums the K splits in a fixed order, so the result does not depend on scheduling.
__global__ void __launch_bounds__(kReduceThreads) sm120_fp8_block128_gemv_reduce_kernel(
    bf16_t* __restrict__ out, const float* __restrict__ partial, uint32_t n, uint32_t splits) {
  const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= n) {
    return;
  }
  float sum = 0.0f;
  for (uint32_t s = 0; s < splits; ++s) {
    sum += partial[static_cast<size_t>(s) * n + row];
  }
  out[row] = cast<bf16_t>(sum);
}

/**
 * \brief out[1, N] (bf16) = xq[1, K] @ wq[N, K]^T with 1x128 / 128x128 fp8 block scales.
 *
 * \tparam kNumWarps       Warps per block; each warp computes one output row.
 * \tparam kGroupsPerSplit 128-wide K groups per split; fewer groups than K/128
 *                         launches a second kernel that sums the splits.
 */
template <uint32_t kNumWarps, uint32_t kGroupsPerSplit>
struct Sm120Fp8Block128GemvKernel {
  static_assert(kNumWarps >= 1 && kNumWarps <= 32, "block must hold 1..32 warps");
  static_assert(kGroupsPerSplit >= 1, "a split needs at least one group");

  /**
   * \param xq  fp8 e4m3 activation, [1, K], contiguous.
   * \param xs  fp32 activation scales, [1, K/128], contiguous.
   * \param wq  fp8 e4m3 weight, [N, K], contiguous.
   * \param ws  fp32 weight scales, [N/128, K/128], contiguous.
   * \param out bf16 output, [1, N], contiguous.
   */
  static void
  run(const tvm::ffi::TensorView xq,
      const tvm::ffi::TensorView xs,
      const tvm::ffi::TensorView wq,
      const tvm::ffi::TensorView ws,
      const tvm::ffi::TensorView out) {
    using namespace host;

    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto N = SymbolicSize{"N"};
    auto K = SymbolicSize{"K"};
    auto KB = SymbolicSize{"K/128"};
    // The kernel reads fp8 values four at a time.
    TensorMatcher({1, K})  //
        .with_dtype<fp8_e4m3_t>()
        .with_device(device)
        .ensure_alignment(4)
        .verify(xq);
    TensorMatcher({1, KB})  //
        .with_dtype<fp32_t>()
        .with_device(device)
        .verify(xs);
    TensorMatcher({N, K})  //
        .with_dtype<fp8_e4m3_t>()
        .with_device(device)
        .ensure_alignment(4)
        .verify(wq);
    TensorMatcher({-1, KB})  //
        .with_dtype<fp32_t>()
        .with_device(device)
        .verify(ws);
    TensorMatcher({1, N})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(out);

    const auto n = static_cast<uint32_t>(N.unwrap());
    const auto k = static_cast<uint32_t>(K.unwrap());
    CHECK_HOST(n > 0 && n % kBlock128 == 0) << "N must be a positive multiple of 128, got " << n;
    CHECK_HOST(k > 0 && k % kBlock128 == 0) << "K must be a positive multiple of 128, got " << k;
    const uint32_t groups = k / kBlock128;
    CHECK_HOST(KB.unwrap() == groups) << "scales must have K/128 = " << groups << " columns, got " << KB.unwrap();
    CHECK_HOST(ws.size(0) == n / kBlock128) << "weight scale must have N/128 = " << n / kBlock128 << " rows";

    const uint32_t splits = host::div_ceil(groups, kGroupsPerSplit);
    const DLDevice dev = device.unwrap();
    // Held across both launches; empty when there is a single split.
    auto partial = ffi::alloc_workspace_tensor(splits > 1 ? static_cast<size_t>(splits) * n * sizeof(float) : 0, dev);
    float* partial_ptr = splits > 1 ? static_cast<float*>(partial.data_ptr()) : nullptr;

    LaunchKernel(dim3(host::div_ceil(n, kNumWarps), splits), kNumWarps * kWarpThreads, dev)(
        sm120_fp8_block128_gemv_kernel<kNumWarps, kGroupsPerSplit>,
        static_cast<bf16_t*>(out.data_ptr()),
        partial_ptr,
        static_cast<const fp8x4_e4m3_t*>(xq.data_ptr()),
        static_cast<const float*>(xs.data_ptr()),
        static_cast<const fp8x4_e4m3_t*>(wq.data_ptr()),
        static_cast<const float*>(ws.data_ptr()),
        n,
        groups);
    if (splits > 1) {
      LaunchKernel(host::div_ceil(n, kReduceThreads), kReduceThreads, dev)(
          sm120_fp8_block128_gemv_reduce_kernel, static_cast<bf16_t*>(out.data_ptr()), partial_ptr, n, splits);
    }
  }
};

}  // namespace sglang
