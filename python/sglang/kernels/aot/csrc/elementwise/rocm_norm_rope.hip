/* Copyright 2025 SGLang Team. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ==============================================================================
 */

// ROCm implementations of rmsnorm, fused_add_rmsnorm, and fused_qk_norm_rope.
//
// These three ops are the only sgl_kernel primitives used by the YuE2 NAR fast
// path.  They are intentionally small, portable HIP kernels; the CUDA versions
// in this tree depend on flashinfer/CUTLASS headers that are not available in
// the ROCm build.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/all.h>

#include <type_traits>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "utils.h"

namespace {

constexpr int kBlockSize = 256;

template <typename T>
__device__ __forceinline__ float to_float(T value) {
  return static_cast<float>(value);
}

template <>
__device__ __forceinline__ float to_float<__hip_bfloat16>(__hip_bfloat16 value) {
  return __bfloat162float(value);
}

template <>
__device__ __forceinline__ float to_float<__half>(__half value) {
  return __half2float(value);
}

template <typename T>
__device__ __forceinline__ T from_float(float value) {
  return static_cast<T>(value);
}

template <>
__device__ __forceinline__ __hip_bfloat16 from_float<__hip_bfloat16>(float value) {
  return __float2bfloat16(value);
}

template <>
__device__ __forceinline__ __half from_float<__half>(float value) {
  return __float2half(value);
}

__device__ __forceinline__ float block_reduce_sum(float value, float* scratch) {
  constexpr int kWarp = WARP_SIZE;
  const int lane = threadIdx.x % kWarp;
  const int warp = threadIdx.x / kWarp;
#pragma unroll
  for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
    value += __shfl_xor(value, offset);
  }
  if (lane == 0) scratch[warp] = value;
  __syncthreads();
  const int warps = blockDim.x / kWarp;
  if (warp == 0) {
    value = lane < warps ? scratch[lane] : 0.0f;
#pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
      value += __shfl_xor(value, offset);
    }
    if (lane == 0) scratch[0] = value;
  }
  __syncthreads();
  return scratch[0];
}

template <typename T>
__global__ void rmsnorm_kernel(
    T* __restrict__ output,
    const T* __restrict__ input,
    const T* __restrict__ weight,
    int hidden,
    float eps) {
  __shared__ float scratch[32];
  const int64_t row = blockIdx.x;
  const T* x = input + row * hidden;
  T* out = output + row * hidden;

  float sum = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float value = to_float(x[i]);
    sum += value * value;
  }
  const float scale = rsqrtf(block_reduce_sum(sum, scratch) / hidden + eps);
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    out[i] = from_float<T>(to_float(x[i]) * scale * to_float(weight[i]));
  }
}

template <typename T>
__global__ void fused_add_rmsnorm_kernel(
    T* __restrict__ input,
    T* __restrict__ residual,
    const T* __restrict__ weight,
    int hidden,
    float eps) {
  __shared__ float scratch[32];
  const int64_t row = blockIdx.x;
  T* x = input + row * hidden;
  T* res = residual + row * hidden;

  float sum = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float value = to_float(x[i]) + to_float(res[i]);
    res[i] = from_float<T>(value);
    sum += value * value;
  }
  const float scale = rsqrtf(block_reduce_sum(sum, scratch) / hidden + eps);
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    x[i] = from_float<T>(to_float(res[i]) * scale * to_float(weight[i]));
  }
}

// One block per token.  A block first builds the cosine/sine table once and
// then walks the Q/K heads with one warp per head.  This keeps the expensive
// trigonometry out of the per-head loop.  Neox-style RoPE only; yarn and
// interleaved RoPE are rejected because no current ROCm model requests them.
template <int kHeadDim>
__global__ void fused_qk_norm_rope_kernel(
    __hip_bfloat16* __restrict__ qkv,
    int num_heads_q,
    int num_heads_k,
    int num_heads_v,
    float eps,
    const __hip_bfloat16* __restrict__ q_weight,
    const __hip_bfloat16* __restrict__ k_weight,
    float base,
    const int* __restrict__ position_ids,
    int num_tokens,
    int rotary_dim) {
  constexpr int kWarp = WARP_SIZE;
  constexpr int kElems = kHeadDim / kWarp;
  constexpr int kHalf = kHeadDim / 2;
  static_assert(kHeadDim % kWarp == 0, "head_dim must be a multiple of the warp size");
  __shared__ float cos_table[kHalf];
  __shared__ float sin_table[kHalf];

  const int token = blockIdx.x;
  const int lane = threadIdx.x % kWarp;
  const int warp = threadIdx.x / kWarp;
  const int num_qk_heads = num_heads_q + num_heads_k;
  const int num_heads = num_qk_heads + num_heads_v;
  const int half_rotary = rotary_dim / 2;
  const float position = static_cast<float>(position_ids[token]);

  for (int dim = threadIdx.x; dim < half_rotary; dim += blockDim.x) {
    const float inv_freq = powf(base, -2.0f * dim / rotary_dim);
    const float theta = position * inv_freq;
    cos_table[dim] = cosf(theta);
    sin_table[dim] = sinf(theta);
  }
  __syncthreads();

  for (int head = warp; head < num_qk_heads; head += blockDim.x / kWarp) {
    const bool is_q = head < num_heads_q;
    const int local_head = is_q ? head : head - num_heads_q;
    const int64_t offset =
        (int64_t)token * num_heads * kHeadDim +
        (int64_t)(is_q ? local_head : num_heads_q + local_head) * kHeadDim;
    __hip_bfloat16* head_ptr = qkv + offset;
    const __hip_bfloat16* weight = is_q ? q_weight : k_weight;

    float values[kElems];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      const int dim = lane * kElems + i;
      values[i] = __bfloat162float(head_ptr[dim]);
      sum += values[i] * values[i];
    }
#pragma unroll
    for (int offset_lane = kWarp / 2; offset_lane > 0; offset_lane >>= 1) {
      sum += __shfl_xor(sum, offset_lane);
    }
    const float scale = rsqrtf(sum / kHeadDim + eps);
    const bool first_half = lane < kWarp / 2;
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      const int dim = lane * kElems + i;
      const float normed = values[i] * scale * __bfloat162float(weight[dim]);
      if (dim < rotary_dim) {
        const int table_dim = dim < half_rotary ? dim : dim - half_rotary;
        const float cos_val = cos_table[table_dim];
        const float sin_val = sin_table[table_dim];
        const float partner = __shfl_xor(normed, kWarp / 2);
        const float rotated = first_half ? normed * cos_val - partner * sin_val
                                         : normed * cos_val + partner * sin_val;
        head_ptr[dim] = __float2bfloat16(rotated);
      } else {
        head_ptr[dim] = __float2bfloat16(normed);
      }
    }
  }
}

}  // namespace

void rmsnorm(
    at::Tensor& output,
    at::Tensor& input,
    at::Tensor& weight,
    double eps,
    bool enable_pdl) {
  (void)enable_pdl;
  TORCH_CHECK(input.is_cuda() && input.is_contiguous(), "input must be a contiguous GPU tensor");
  TORCH_CHECK(output.is_cuda() && output.is_contiguous(), "output must be a contiguous GPU tensor");
  TORCH_CHECK(weight.is_cuda() && weight.is_contiguous(), "weight must be a contiguous GPU tensor");
  TORCH_CHECK(output.scalar_type() == input.scalar_type(), "output dtype must match input");
  TORCH_CHECK(weight.scalar_type() == input.scalar_type(), "weight dtype must match input");
  const int64_t hidden = input.size(-1);
  const int64_t rows = input.numel() / hidden;
  TORCH_CHECK(output.numel() == input.numel(), "output size must match input");
  TORCH_CHECK(weight.numel() == hidden, "weight size must match hidden");
  if (rows == 0) return;

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  DISPATCH_PYTORCH_DTYPE_TO_CTYPE_FLOAT_FP16(input.scalar_type(), c_type, [&] {
    rmsnorm_kernel<c_type><<<rows, kBlockSize, 0, stream>>>(
        static_cast<c_type*>(output.data_ptr()),
        static_cast<c_type*>(input.data_ptr()),
        static_cast<c_type*>(weight.data_ptr()),
        static_cast<int>(hidden),
        static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
  });
}

void sgl_fused_add_rmsnorm(
    torch::Tensor input,
    torch::Tensor residual,
    torch::Tensor weight,
    double eps,
    bool enable_pdl) {
  (void)enable_pdl;
  TORCH_CHECK(input.is_cuda() && input.is_contiguous(), "input must be a contiguous GPU tensor");
  TORCH_CHECK(residual.is_cuda() && residual.is_contiguous(), "residual must be a contiguous GPU tensor");
  TORCH_CHECK(weight.is_cuda() && weight.is_contiguous(), "weight must be a contiguous GPU tensor");
  TORCH_CHECK(input.scalar_type() == residual.scalar_type(), "input dtype must match residual");
  TORCH_CHECK(weight.scalar_type() == input.scalar_type(), "weight dtype must match input");
  TORCH_CHECK(input.sizes().equals(residual.sizes()), "input and residual must have the same shape");
  const int64_t hidden = input.size(-1);
  const int64_t rows = input.numel() / hidden;
  TORCH_CHECK(weight.numel() == hidden, "weight size must match hidden");
  if (rows == 0) return;

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  DISPATCH_PYTORCH_DTYPE_TO_CTYPE_FLOAT_FP16(input.scalar_type(), c_type, [&] {
    fused_add_rmsnorm_kernel<c_type><<<rows, kBlockSize, 0, stream>>>(
        static_cast<c_type*>(input.data_ptr()),
        static_cast<c_type*>(residual.data_ptr()),
        static_cast<c_type*>(weight.data_ptr()),
        static_cast<int>(hidden),
        static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
  });
}

void fused_qk_norm_rope(
    torch::Tensor& qkv,
    int64_t num_heads_q,
    int64_t num_heads_k,
    int64_t num_heads_v,
    int64_t head_dim,
    double eps,
    torch::Tensor& q_weight,
    torch::Tensor& k_weight,
    double base,
    bool is_neox,
    torch::Tensor& position_ids,
    double factor,
    double low,
    double high,
    double attention_factor,
    int64_t rotary_dim) {
  (void)low;
  (void)high;
  TORCH_CHECK(qkv.dim() == 2, "qkv must be 2D");
  TORCH_CHECK(qkv.scalar_type() == at::ScalarType::BFloat16, "qkv must be bfloat16");
  TORCH_CHECK(position_ids.scalar_type() == at::ScalarType::Int, "position_ids must be int32");
  TORCH_CHECK(q_weight.scalar_type() == at::ScalarType::BFloat16, "q_weight must be bfloat16");
  TORCH_CHECK(k_weight.scalar_type() == at::ScalarType::BFloat16, "k_weight must be bfloat16");
  TORCH_CHECK(qkv.is_cuda() && qkv.is_contiguous(), "qkv must be a contiguous GPU tensor");
  TORCH_CHECK(position_ids.is_cuda() && position_ids.is_contiguous(), "position_ids must be a contiguous GPU tensor");
  TORCH_CHECK(q_weight.is_cuda() && q_weight.is_contiguous(), "q_weight must be a contiguous GPU tensor");
  TORCH_CHECK(k_weight.is_cuda() && k_weight.is_contiguous(), "k_weight must be a contiguous GPU tensor");
  TORCH_CHECK(q_weight.numel() == head_dim && k_weight.numel() == head_dim, "norm weights must match head_dim");
  TORCH_CHECK(position_ids.numel() == qkv.size(0), "position_ids must match the number of tokens");
  TORCH_CHECK(is_neox, "only neox-style RoPE is supported");
  TORCH_CHECK(factor == 1.0, "yarn RoPE scaling is not supported");
  TORCH_CHECK(attention_factor == 1.0, "attention_factor is not supported");
  TORCH_CHECK(rotary_dim == head_dim, "only full rotary_dim is supported");
  TORCH_CHECK((head_dim / WARP_SIZE) > 0 && rotary_dim % (head_dim / WARP_SIZE) == 0, "unsupported rotary_dim");
  TORCH_CHECK(
      qkv.size(1) == (num_heads_q + num_heads_k + num_heads_v) * head_dim,
      "qkv shape does not match the head counts");

  const auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t num_tokens = qkv.size(0);
  if (num_tokens == 0) return;
  const int64_t blocks = num_tokens;

  auto launch = [&](auto tag) {
    constexpr int kHeadDim = decltype(tag)::value;
    fused_qk_norm_rope_kernel<kHeadDim><<<blocks, kBlockSize, 0, stream>>>(
        reinterpret_cast<__hip_bfloat16*>(qkv.data_ptr()),
        static_cast<int>(num_heads_q),
        static_cast<int>(num_heads_k),
        static_cast<int>(num_heads_v),
        static_cast<float>(eps),
        reinterpret_cast<__hip_bfloat16*>(q_weight.data_ptr()),
        reinterpret_cast<__hip_bfloat16*>(k_weight.data_ptr()),
        static_cast<float>(base),
        position_ids.data_ptr<int>(),
        static_cast<int>(num_tokens),
        static_cast<int>(rotary_dim));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };

  switch (head_dim) {
    case 64:
      launch(std::integral_constant<int, 64>{});
      break;
    case 128:
      launch(std::integral_constant<int, 128>{});
      break;
    case 256:
      launch(std::integral_constant<int, 256>{});
      break;
    default:
      TORCH_CHECK(false, "unsupported head_dim: ", head_dim);
  }
}
