// SPDX-License-Identifier: Apache-2.0
#include <sgl_kernel/tensor.h>  // For TensorMatcher and symbolic dimensions

#include <sgl_kernel/utils.cuh>  // For LaunchKernel and BF16 types

#include <algorithm>
#include <cstdint>

namespace sglang {
namespace {

constexpr unsigned kThreads = 256;

__global__ void magi2_swiglu7_kernel(const bf16x2_t* __restrict__ input, bf16_t* __restrict__ output, int64_t size) {
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  for (int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; index < size; index += stride) {
    const float2 pair = __bfloat1622float2(input[index]);
    // Comparisons preserve the NaN and signed-zero semantics of torch.clamp.
    const float gate = pair.x > 7.0f ? 7.0f : pair.x;
    const float limited_up = pair.y > 7.0f ? 7.0f : pair.y;
    const float up = limited_up < -7.0f ? -7.0f : limited_up;
    const float z = __fmul_rn(gate, 1.702f);
    const float sigmoid = 1.0f / (1.0f + expf(-z));
    const float activated = __fmul_rn(gate, sigmoid);
    output[index] = __float2bfloat16_rn(__fmul_rn(activated, up + 1.0f));
  }
}

void magi2_swiglu7(tvm::ffi::TensorView output, tvm::ffi::TensorView input) {
  using namespace host;
  auto rows = SymbolicSize{"rows"};
  auto width = SymbolicSize{"width"};
  auto device = SymbolicDevice{};
  TensorMatcher({rows, width}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(output);
  TensorMatcher({rows, 2 * width.unwrap()}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(input);
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(input.data_ptr()) % alignof(bf16x2_t) == 0, "Interleaved input is unaligned");
  const int64_t count = rows.unwrap() * width.unwrap();
  if (count > 0) {
    const auto blocks = std::min<int64_t>(div_ceil(count, int64_t(kThreads)), 131072);
    LaunchKernel(blocks, kThreads, device.unwrap())(
        magi2_swiglu7_kernel,
        static_cast<const bf16x2_t*>(input.data_ptr()),
        static_cast<bf16_t*>(output.data_ptr()),
        count);
  }
}

}  // namespace

}  // namespace sglang
