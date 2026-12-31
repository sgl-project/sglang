// SPDX-License-Identifier: Apache-2.0
#include <sgl_kernel/tensor.h>  // For TensorMatcher and SymbolicDevice
#include <sgl_kernel/utils.h>   // For RuntimeCheck

#include <sgl_kernel/utils.cuh>  // For LaunchKernel
#include <sgl_kernel/vec.cuh>    // For AlignedVector

#include <sgl_kernel/distributed/ptx.cuh>  // For NVLS loads and multicast stores

#include <tvm/ffi/container/tensor.h>

namespace sglang {
namespace ling_prefill {

constexpr int kWidth = 4096;
constexpr int kThreads = 64;
constexpr int kVec = 8;
constexpr int kStride = kWidth / kVec;
constexpr int kIters = kStride / kThreads;
using Vec = device::AlignedVector<bf16x2_t, 4>;

// A row has exactly one owner. Read all ranks' partial sums, update the owner's
// residual and multicast normalized activations to a separate buffer. Rank
// barriers on the same stream surround this kernel (see ling_prefill_norm.py).
__global__ void ling_prefill_norm_kernel(
    const void* input_mc, void* output_mc, void* residual, const void* weight, int first, int rows, float eps) {
  const int tid = threadIdx.x;
  __shared__ float sums[2];
  Vec gamma[kIters];
#pragma unroll
  for (int i = 0; i < kIters; ++i) {
    gamma[i].load(weight, tid + i * kThreads);
  }
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    const int local = row * kStride + tid;
    const int global = local + first * kStride;
    Vec partial[kIters], skip[kIters];
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      device::ptx::ld_multimem_16B(partial[i], input_mc, global + i * kThreads);
    }
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      skip[i].load(residual, local + i * kThreads);
    }

    // Mirror FlashInfer's SM90 BF16 fused-add order for H=4096: 64 FP32
    // FMAs per thread, ascending XOR shuffles, then the two warp sums.
    float2 h[kIters][4];
    float square = 0;
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      Vec updated;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 x = __bfloat1622float2(partial[i][j]);
        float2 r = __bfloat1622float2(skip[i][j]);
        float a = x.x + r.x;
        float b = x.y + r.y;
        h[i][j] = make_float2(a, b);
        square = __fmaf_rn(a, a, square);
        square = __fmaf_rn(b, b, square);
        updated[j] = __floats2bfloat162_rn(a, b);
      }
      updated.store(residual, local + i * kThreads);
    }
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
      square += __shfl_xor_sync(0xffffffff, square, delta);
    }
    if ((tid & 31) == 0) sums[tid / 32] = square;
    __syncthreads();
    float inv;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(__fmaf_rn(sums[0] + sums[1], 1.f / kWidth, eps)));
    __syncthreads();

    // Normalize the unrounded FP32 sum. Only the persistent skip is BF16.
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      Vec y;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 w = __bfloat1622float2(gamma[i][j]);
        y[j] = __floats2bfloat162_rn(h[i][j].x * inv * w.x, h[i][j].y * inv * w.y);
      }
      device::ptx::st_multimem_16B(y, output_mc, global + i * kThreads);
    }
  }
}

void run(
    tvm::ffi::TensorView residual,
    tvm::ffi::TensorView weight,
    int64_t input_mc,
    int64_t output_mc,
    int64_t first,
    int64_t total,
    double eps) {
  using namespace host;
  auto dev = SymbolicDevice{};
  auto rows = SymbolicSize{"local_rows"};
  TensorMatcher({rows, kWidth}).with_dtype<bf16_t>().with_device<kDLCUDA>(dev).verify(residual);
  TensorMatcher({kWidth}).with_dtype<bf16_t>().with_device<kDLCUDA>(dev).verify(weight);
  RuntimeCheck(input_mc && output_mc && input_mc != output_mc && (input_mc | output_mc) % 16 == 0);
  RuntimeCheck(reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0);
  RuntimeCheck(reinterpret_cast<uintptr_t>(residual.data_ptr()) % 16 == 0);
  RuntimeCheck(total >= 4096 && total <= 20480 && first >= 0 && first < total);
  RuntimeCheck(rows.unwrap() == (total + 7) / 8 && first % rows.unwrap() == 0);
  int n = std::min<int>(rows.unwrap(), total - first);
  LaunchKernel(48, kThreads, dev.unwrap())(
      ling_prefill_norm_kernel,
      reinterpret_cast<const void*>(input_mc),
      reinterpret_cast<void*>(output_mc),
      residual.data_ptr(),
      weight.data_ptr(),
      int(first),
      n,
      float(eps));
}

}  // namespace ling_prefill
}  // namespace sglang
