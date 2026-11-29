#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/all.h>

#include <ATen/cuda/Atomic.cuh>
#include <cub/cub.cuh>
#include <limits>

#ifdef USE_MUSA
#include <musa_runtime.h>

#include "torch_musa/csrc/core/MUSAGuard.h"
#include "torch_musa/csrc/core/MUSAStream.h"
#endif

#include "gguf_moe_weights.cuh"
#include "utils.h"

template <typename scalar_t, int TOPK>
__global__ void moe_sum_kernel(
    scalar_t* __restrict__ out,          // [num_tokens, d]
    const scalar_t* __restrict__ input,  // [num_tokens, topk, d]
    const int64_t in_token_stride,
    const int64_t in_topk_stride,
    const int64_t out_token_stride,
    const int d) {
  const int64_t token_idx = blockIdx.x;
  const scalar_t* token_in = input + token_idx * in_token_stride;
  scalar_t* token_out = out + token_idx * out_token_stride;
  for (int64_t idx = threadIdx.x; idx < d; idx += blockDim.x) {
    scalar_t x = 0.0;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      x += SGLANG_LDG(&token_in[k * in_topk_stride + idx]);
    }
    token_out[idx] = x;
  }
}

void moe_sum(
    torch::Tensor& input,   // [num_tokens, topk, hidden_size]
    torch::Tensor& output)  // [num_tokens, hidden_size]
{
#ifdef USE_MUSA
  TORCH_CHECK(
      input.device().type() == torch::kMUSA && output.device().type() == torch::kMUSA,
      "input and output must be MUSA tensors");
#else
  TORCH_CHECK(input.is_cuda() && output.is_cuda(), "input and output must be CUDA tensors");
#endif
  TORCH_CHECK(input.device() == output.device(), "input and output must be on the same device");
  TORCH_CHECK(input.dim() == 3, "input must be a 3D tensor [num_tokens, topk, hidden_size]");
  TORCH_CHECK(output.dim() == 2, "output must be a 2D tensor [num_tokens, hidden_size]");
  TORCH_CHECK(input.scalar_type() == output.scalar_type(), "input and output must have the same dtype");
  TORCH_CHECK(input.size(0) == output.size(0), "input and output must have the same num_tokens");
  TORCH_CHECK(input.size(2) == output.size(1), "input and output must have the same hidden_size");

  const int64_t num_tokens = input.size(0);
  const int64_t topk = input.size(1);
  const int64_t hidden_size = input.size(2);
  TORCH_CHECK(hidden_size <= std::numeric_limits<int>::max(), "hidden_size exceeds int32 limit");
  TORCH_CHECK(hidden_size <= 1 || input.stride(2) == 1, "input must be contiguous in the last dimension");
  TORCH_CHECK(hidden_size <= 1 || output.stride(1) == 1, "output must be contiguous in the last dimension");
  TORCH_CHECK(
      input.stride(0) >= 0 && input.stride(1) >= 0 && output.stride(0) >= 0,
      "input and output strides must be non-negative");
  at::assert_no_overlap(output, input);

  if (num_tokens == 0 || hidden_size == 0) {
    return;
  }

  const int64_t in_token_stride = num_tokens > 1 ? input.stride(0) : 0;
  const int64_t in_topk_stride = topk > 1 ? input.stride(1) : 0;
  const int64_t out_token_stride = num_tokens > 1 ? output.stride(0) : 0;
  const int d = static_cast<int>(hidden_size);

  dim3 grid(num_tokens);
  dim3 block(std::min(d, 1024));
  const at::cuda::OptionalCUDAGuard device_guard(device_of(output));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(output.get_device());

  switch (topk) {
    case 2:
      DISPATCH_FLOAT_TYPES(input.scalar_type(), "moe_sum_kernel", [&] {
        moe_sum_kernel<scalar_t, 2><<<grid, block, 0, stream>>>(
            output.data_ptr<scalar_t>(),
            input.data_ptr<scalar_t>(),
            in_token_stride,
            in_topk_stride,
            out_token_stride,
            d);
      });
      break;

    case 3:
      DISPATCH_FLOAT_TYPES(input.scalar_type(), "moe_sum_kernel", [&] {
        moe_sum_kernel<scalar_t, 3><<<grid, block, 0, stream>>>(
            output.data_ptr<scalar_t>(),
            input.data_ptr<scalar_t>(),
            in_token_stride,
            in_topk_stride,
            out_token_stride,
            d);
      });
      break;

    case 4:
      DISPATCH_FLOAT_TYPES(input.scalar_type(), "moe_sum_kernel", [&] {
        moe_sum_kernel<scalar_t, 4><<<grid, block, 0, stream>>>(
            output.data_ptr<scalar_t>(),
            input.data_ptr<scalar_t>(),
            in_token_stride,
            in_topk_stride,
            out_token_stride,
            d);
      });
      break;

    default:
      at::sum_out(output, input, 1);
      break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void apply_gguf_moe_weights(torch::Tensor& outputs, const torch::Tensor& weights, const torch::Tensor& ids) {
#ifdef USE_MUSA
  TORCH_CHECK(outputs.device().type() == torch::kMUSA, "outputs must be a MUSA tensor");
#else
  TORCH_CHECK(outputs.is_cuda(), "outputs must be a CUDA tensor");
#endif
  TORCH_CHECK(weights.device() == outputs.device() && ids.device() == outputs.device(), "tensors must share a device");
  TORCH_CHECK(
      outputs.layout() == at::kStrided && weights.layout() == at::kStrided && ids.layout() == at::kStrided,
      "tensors must have strided layout");
  TORCH_CHECK(outputs.dim() == 2 && outputs.is_contiguous(), "outputs must be contiguous [tokens * topk, hidden_size]");
  TORCH_CHECK(weights.dim() == 2 && ids.dim() == 2, "weights and ids must have shape [tokens, topk]");
  TORCH_CHECK(weights.sizes() == ids.sizes(), "weights and ids shapes must match");
  TORCH_CHECK(outputs.size(0) == weights.numel(), "outputs rows must equal tokens * topk");
  const auto supported_float = [](at::ScalarType dtype) {
    return dtype == at::kHalf || dtype == at::kBFloat16 || dtype == at::kFloat;
  };
  TORCH_CHECK(supported_float(outputs.scalar_type()), "outputs must be float16, bfloat16, or float32");
  TORCH_CHECK(supported_float(weights.scalar_type()), "weights must be float16, bfloat16, or float32");
  TORCH_CHECK(ids.scalar_type() == at::kInt || ids.scalar_type() == at::kLong, "ids must be int32 or int64");
  TORCH_CHECK(
      weights.stride(0) >= 0 && weights.stride(1) >= 0 && ids.stride(0) >= 0 && ids.stride(1) >= 0,
      "weights and ids strides must be nonnegative");
  at::assert_no_overlap(outputs, weights);
  at::assert_no_overlap(outputs, ids);
  const int64_t numel = outputs.numel();
  if (numel == 0) {
    return;
  }
#ifdef USE_MUSA
  const c10::musa::OptionalMUSAGuard device_guard(device_of(outputs));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream();
#else
  const at::cuda::OptionalCUDAGuard device_guard(device_of(outputs));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
#endif
  constexpr int threads = 256;
  // Reuse each route's ID and score across four coalesced column groups.
  constexpr int columns_per_block = threads * 4;
  const dim3 blocks(
      static_cast<unsigned int>(std::min<int64_t>(outputs.size(0), 65535)),
      static_cast<unsigned int>(std::min<int64_t>((outputs.size(1) - 1) / columns_per_block + 1, 65535)));
  DISPATCH_FLOAT_TYPES(outputs.scalar_type(), "apply_gguf_moe_weights_output", [&] {
    using output_t = scalar_t;
    DISPATCH_FLOAT_TYPES(weights.scalar_type(), "apply_gguf_moe_weights_weight", [&] {
      using weight_t = scalar_t;
      const auto launch = [&](auto* id_data) {
        apply_gguf_moe_weights_kernel<<<blocks, threads, 0, stream>>>(
            outputs.data_ptr<output_t>(),
            weights.data_ptr<weight_t>(),
            id_data,
            outputs.size(0),
            outputs.size(1),
            weights.size(1),
            weights.stride(0),
            weights.stride(1),
            ids.stride(0),
            ids.stride(1));
      };
      if (ids.scalar_type() == at::kInt) {
        launch(ids.data_ptr<int32_t>());
      } else {
        launch(ids.data_ptr<int64_t>());
      }
    });
  });
#ifdef USE_MUSA
  const auto error = musaGetLastError();
  TORCH_CHECK(error == musaSuccess, "apply_gguf_moe_weights launch failed: ", musaGetErrorString(error));
#else
  const auto error = cudaGetLastError();
  TORCH_CHECK(error == cudaSuccess, "apply_gguf_moe_weights launch failed: ", cudaGetErrorString(error));
#endif
}
