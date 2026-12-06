#include <ATen/MemoryOverlap.h>
#include <c10/cuda/CUDAGuard.h>
#include <cudaTypedefs.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>
#include <flashinfer/vec_dtypes.cuh>
#include <iostream>
#include <limits>

#include "utils.h"

constexpr uint64_t THREADS_PER_EXPERT = 512;

__global__ void compute_problem_sizes(
    const int* __restrict__ topk_ids,
    int32_t* problem_sizes1,
    int32_t* problem_sizes2,
    int32_t* atomic_buffer,
    const int64_t topk_length,
    const int64_t n,
    const int64_t k) {
  int expert_id = blockIdx.x;

  int occurrences = 0;
  for (int i = threadIdx.x; i < topk_length; i += THREADS_PER_EXPERT) {
    occurrences += (topk_ids[i] == expert_id);
  }
  atomicAdd(&atomic_buffer[expert_id], occurrences);
  __syncthreads();

  if (threadIdx.x == 0) {
    int final_occurrences = atomic_buffer[expert_id];
    problem_sizes1[expert_id * 3] = final_occurrences;
    problem_sizes1[expert_id * 3 + 1] = static_cast<int32_t>(2 * n);
    problem_sizes1[expert_id * 3 + 2] = static_cast<int32_t>(k);
    problem_sizes2[expert_id * 3] = final_occurrences;
    problem_sizes2[expert_id * 3 + 1] = static_cast<int32_t>(k);
    problem_sizes2[expert_id * 3 + 2] = static_cast<int32_t>(n);
  }
}

__global__ void compute_expert_offsets(
    const int32_t* __restrict__ problem_sizes1,
    int32_t* expert_offsets,
    int32_t* atomic_buffer,
    const int64_t num_experts) {
  int32_t tot_offset = 0;
  expert_offsets[0] = 0;
  for (int i = 0; i < num_experts; ++i) {
    atomic_buffer[i] = tot_offset;
    tot_offset += problem_sizes1[i * 3];
    expert_offsets[i + 1] = tot_offset;
  }
}

__global__ void compute_expert_blockscale_offsets(
    const int32_t* __restrict__ problem_sizes1,
    int32_t* expert_offsets,
    int32_t* blockscale_offsets,
    int32_t* atomic_buffer,
    const int64_t num_experts) {
  int32_t tot_offset = 0;
  int32_t tot_rounded_offset = 0;
  expert_offsets[0] = 0;
  blockscale_offsets[0] = 0;
  for (int i = 0; i < num_experts; ++i) {
    atomic_buffer[i] = tot_offset;
    int num_tokens = problem_sizes1[i * 3];
    int rounded_num_tokens = (num_tokens + (128 - 1)) / 128 * 128;
    tot_offset += num_tokens;
    tot_rounded_offset += rounded_num_tokens;
    expert_offsets[i + 1] = tot_offset;
    blockscale_offsets[i + 1] = tot_rounded_offset;
  }
}

__global__ void compute_arg_sorts(
    const int32_t* __restrict__ topk_ids,
    int32_t* input_permutation,
    int32_t* output_permutation,
    int32_t* atomic_buffer,
    const int64_t topk_length,
    const int64_t topk) {
  int expert_id = blockIdx.x;

  for (int i = threadIdx.x; i < topk_length; i += THREADS_PER_EXPERT) {
    if (topk_ids[i] == expert_id) {
      int start = atomicAdd(&atomic_buffer[expert_id], 1);
      input_permutation[start] = i / topk;
      output_permutation[i] = start;
    }
  }
}

void get_moe_prepare_input_caller(
    const torch::Tensor& topk_ids,
    torch::Tensor& expert_offsets,
    const std::optional<torch::Tensor>& blockscale_offsets,
    torch::Tensor& problem_sizes1,
    torch::Tensor& problem_sizes2,
    torch::Tensor& input_permutation,
    torch::Tensor& output_permutation,
    const int64_t num_experts,
    const int64_t n,
    const int64_t k) {
  auto stream = at::cuda::getCurrentCUDAStream(topk_ids.device().index());
  auto options_int32 = torch::TensorOptions().dtype(torch::kInt32).device(topk_ids.device());
  torch::Tensor atomic_buffer = torch::zeros(num_experts, options_int32);

  uint32_t num_threads = static_cast<uint32_t>(min(THREADS_PER_EXPERT, topk_ids.numel()));
  uint32_t num_blocks = static_cast<uint32_t>(num_experts);

  compute_problem_sizes<<<num_blocks, num_threads, 0, stream>>>(
      static_cast<const int32_t*>(topk_ids.data_ptr()),
      static_cast<int32_t*>(problem_sizes1.data_ptr()),
      static_cast<int32_t*>(problem_sizes2.data_ptr()),
      static_cast<int32_t*>(atomic_buffer.data_ptr()),
      topk_ids.numel(),
      n,
      k);
  if (blockscale_offsets.has_value()) {
    compute_expert_blockscale_offsets<<<1, 1, 0, stream>>>(
        static_cast<const int32_t*>(problem_sizes1.data_ptr()),
        static_cast<int32_t*>(expert_offsets.data_ptr()),
        static_cast<int32_t*>(blockscale_offsets.value().data_ptr()),
        static_cast<int32_t*>(atomic_buffer.data_ptr()),
        num_experts);
  } else {
    compute_expert_offsets<<<1, 1, 0, stream>>>(
        static_cast<const int32_t*>(problem_sizes1.data_ptr()),
        static_cast<int32_t*>(expert_offsets.data_ptr()),
        static_cast<int32_t*>(atomic_buffer.data_ptr()),
        num_experts);
  }
  compute_arg_sorts<<<num_blocks, num_threads, 0, stream>>>(
      static_cast<const int32_t*>(topk_ids.data_ptr()),
      static_cast<int32_t*>(input_permutation.data_ptr()),
      static_cast<int32_t*>(output_permutation.data_ptr()),
      static_cast<int32_t*>(atomic_buffer.data_ptr()),
      topk_ids.numel(),
      topk_ids.size(1));
}

void prepare_moe_input(
    const torch::Tensor& topk_ids,
    torch::Tensor& expert_offsets,
    const std::optional<torch::Tensor>& blockscale_offsets,
    torch::Tensor& problem_sizes1,
    torch::Tensor& problem_sizes2,
    torch::Tensor& input_permutation,
    torch::Tensor& output_permutation,
    const int64_t num_experts,
    const int64_t n,
    const int64_t k) {
  TORCH_CHECK(topk_ids.dtype() == torch::kInt32);
  get_moe_prepare_input_caller(
      topk_ids,
      expert_offsets,
      blockscale_offsets,
      problem_sizes1,
      problem_sizes2,
      input_permutation,
      output_permutation,
      num_experts,
      n,
      k);
  return;
}

template <typename ElemBits, bool kVectorized>
__global__ void shuffleRowsKernel(
    const ElemBits* __restrict__ input,
    const int32_t* __restrict__ dst2src_map,
    ElemBits* __restrict__ output,
    int64_t num_dst_rows,
    int64_t num_cols,
    int64_t input_row_stride,
    int64_t output_row_stride,
    int64_t map_stride) {
  int64_t dest_row_idx = blockIdx.x;
  if (dest_row_idx >= num_dst_rows) {
    return;
  }

  int64_t const source_row_idx = dst2src_map[dest_row_idx * map_stride];
  auto const* source_row = input + source_row_idx * input_row_stride;
  auto* dest_row = output + dest_row_idx * output_row_stride;

  if constexpr (kVectorized) {
    constexpr int64_t ELEM_PER_VEC = 16 / sizeof(ElemBits);
    int64_t const num_vecs = num_cols / ELEM_PER_VEC;
    auto const* source_vec = reinterpret_cast<uint4 const*>(source_row);
    auto* dest_vec = reinterpret_cast<uint4*>(dest_row);
    for (int64_t vec_idx = threadIdx.x; vec_idx < num_vecs; vec_idx += blockDim.x) {
      dest_vec[vec_idx] = source_vec[vec_idx];
    }
    for (int64_t col = num_vecs * ELEM_PER_VEC + threadIdx.x; col < num_cols; col += blockDim.x) {
      dest_row[col] = source_row[col];
    }
  } else {
    for (int64_t col = threadIdx.x; col < num_cols; col += blockDim.x) {
      dest_row[col] = source_row[col];
    }
  }
}

template <typename ElemBits>
static void launch_shuffle_rows_typed(
    const void* input,
    const int32_t* dst2src_map,
    void* output,
    int64_t num_dst_rows,
    int64_t num_cols,
    int64_t input_row_stride,
    int64_t output_row_stride,
    int64_t map_stride,
    cudaStream_t stream) {
  uint32_t blocks = static_cast<uint32_t>(num_dst_rows);
  uint32_t threads = 256;
  const bool vec_aligned = (reinterpret_cast<std::uintptr_t>(input) % 16 == 0) &&
                           (reinterpret_cast<std::uintptr_t>(output) % 16 == 0) &&
                           ((static_cast<std::size_t>(input_row_stride) * sizeof(ElemBits)) % 16 == 0) &&
                           ((static_cast<std::size_t>(output_row_stride) * sizeof(ElemBits)) % 16 == 0);
  if (vec_aligned) {
    shuffleRowsKernel<ElemBits, true><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const ElemBits*>(input),
        dst2src_map,
        reinterpret_cast<ElemBits*>(output),
        num_dst_rows,
        num_cols,
        input_row_stride,
        output_row_stride,
        map_stride);
  } else {
    shuffleRowsKernel<ElemBits, false><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const ElemBits*>(input),
        dst2src_map,
        reinterpret_cast<ElemBits*>(output),
        num_dst_rows,
        num_cols,
        input_row_stride,
        output_row_stride,
        map_stride);
  }
}

void shuffle_rows_caller(
    const torch::Tensor& input_tensor, const torch::Tensor& dst2src_map, torch::Tensor& output_tensor) {
  TORCH_CHECK(
      input_tensor.is_cuda() && dst2src_map.is_cuda() && output_tensor.is_cuda(),
      "input_tensor, dst2src_map, and output_tensor must be CUDA tensors");
  TORCH_CHECK(
      input_tensor.device() == output_tensor.device() && input_tensor.device() == dst2src_map.device(),
      "input_tensor, dst2src_map, and output_tensor must be on the same device");
  TORCH_CHECK(input_tensor.dim() == 2 && output_tensor.dim() == 2, "Input and output tensors must be 2D");
  TORCH_CHECK(dst2src_map.dim() == 1, "dst2src_map must be 1D");
  TORCH_CHECK(dst2src_map.scalar_type() == torch::kInt32, "dst2src_map must be int32");
  TORCH_CHECK(
      input_tensor.scalar_type() == output_tensor.scalar_type(),
      "Input and output tensors must have the same data type");
  TORCH_CHECK(
      input_tensor.size(1) == output_tensor.size(1), "Input and output tensors must have the same number of columns");
  TORCH_CHECK(
      dst2src_map.size(0) >= output_tensor.size(0), "dst2src_map must have at least output_tensor.size(0) elements");

  int64_t num_dst_rows = output_tensor.size(0);
  int64_t num_src_rows = input_tensor.size(0);
  int64_t num_cols = input_tensor.size(1);

  TORCH_CHECK(num_cols <= 1 || input_tensor.stride(1) == 1, "input_tensor must be contiguous in the last dimension");
  TORCH_CHECK(num_cols <= 1 || output_tensor.stride(1) == 1, "output_tensor must be contiguous in the last dimension");
  TORCH_CHECK(
      input_tensor.stride(0) >= 0 && output_tensor.stride(0) >= 0 && dst2src_map.stride(0) >= 0,
      "strides must be non-negative");
  at::assert_no_overlap(output_tensor, input_tensor);
  at::assert_no_overlap(output_tensor, dst2src_map);

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input_tensor));
  auto stream = at::cuda::getCurrentCUDAStream().stream();

  int64_t input_row_stride = num_src_rows > 1 ? input_tensor.stride(0) : 0;
  int64_t output_row_stride = num_dst_rows > 1 ? output_tensor.stride(0) : 0;
  int64_t map_stride = num_dst_rows > 1 ? dst2src_map.stride(0) : 0;
  const void* input = input_tensor.data_ptr();
  void* output = output_tensor.data_ptr();
  const int32_t* map_ptr = static_cast<const int32_t*>(dst2src_map.data_ptr());

  switch (input_tensor.scalar_type()) {
    case torch::kFloat16:
    case torch::kBFloat16:
      if (num_dst_rows > 0 && num_cols > 0) {
        launch_shuffle_rows_typed<uint16_t>(
            input, map_ptr, output, num_dst_rows, num_cols, input_row_stride, output_row_stride, map_stride, stream);
      }
      break;
    case torch::kFloat32:
      if (num_dst_rows > 0 && num_cols > 0) {
        launch_shuffle_rows_typed<uint32_t>(
            input, map_ptr, output, num_dst_rows, num_cols, input_row_stride, output_row_stride, map_stride, stream);
      }
      break;
    case torch::kFloat8_e4m3fn:
    case torch::kUInt8:
      if (num_dst_rows > 0 && num_cols > 0) {
        launch_shuffle_rows_typed<uint8_t>(
            input, map_ptr, output, num_dst_rows, num_cols, input_row_stride, output_row_stride, map_stride, stream);
      }
      break;
    default:
      TORCH_CHECK(false, "[moe replicate input] data type dispatch fail!");
  }
  return;
}

void shuffle_rows(const torch::Tensor& input_tensor, const torch::Tensor& dst2src_map, torch::Tensor& output_tensor) {
  shuffle_rows_caller(input_tensor, dst2src_map, output_tensor);
  return;
}

template <typename scalar_t, bool kVectorized>
__global__ void apply_shuffle_mul_sum_kernel(
    const scalar_t* __restrict__ input_tensor,  // [m * topk, num_cols] (expert-major layout)
    scalar_t* __restrict__ output_tensor,       // [m, num_cols] (token-major layout)
    const int32_t* __restrict__ permutation,    // [m * topk] (c_map: token-major-idx -> expert-major-idx)
    int m,
    int topk,
    int64_t num_cols,
    int64_t in_row_stride,
    int64_t out_row_stride,
    int64_t perm_stride,
    const scalar_t* __restrict__ factors,  // optional [m * topk] or [m, topk] (topk_weights, token-major layout)
    int64_t factors_stride0,
    int64_t factors_stride1) {
  int i = blockIdx.x;
  if (i >= m) {
    return;
  }

  using t = float;
  int thread_idx = threadIdx.x;
  int stride = blockDim.x;
  int64_t remainder_start = 0;

  if constexpr (kVectorized) {
    constexpr int64_t vec_size = 16 / sizeof(scalar_t);
    using vec_t = flashinfer::vec_t<t, vec_size>;
    int64_t num_vecs = num_cols / vec_size;
    remainder_start = num_vecs * vec_size;

    for (int64_t d_vec_idx = thread_idx; d_vec_idx < num_vecs; d_vec_idx += stride) {
      int64_t d = d_vec_idx * vec_size;
      vec_t sum_vec;
      sum_vec.fill(0.0f);

      for (int j = 0; j < topk; ++j) {
        int64_t token_major_idx = static_cast<int64_t>(i) * topk + j;
        int64_t src_row = permutation[token_major_idx * perm_stride];

        vec_t val_vec;
        val_vec.cast_load(input_tensor + src_row * in_row_stride + d);

        t factor = 1.0f;
        if (factors != nullptr) {
          factor = static_cast<t>(factors[static_cast<int64_t>(i) * factors_stride0 + j * factors_stride1]);
        }

#pragma unroll
        for (int k = 0; k < vec_size; ++k) {
          sum_vec[k] += factor * val_vec[k];
        }
      }
      sum_vec.cast_store(output_tensor + static_cast<int64_t>(i) * out_row_stride + d);
    }
  }

  // Remainder (or full row when unaligned)
  for (int64_t d = remainder_start + thread_idx; d < num_cols; d += stride) {
    t sum_val = 0.0f;
    for (int j = 0; j < topk; ++j) {
      int64_t token_major_idx = static_cast<int64_t>(i) * topk + j;
      int64_t src_row = permutation[token_major_idx * perm_stride];
      t val = static_cast<t>(input_tensor[src_row * in_row_stride + d]);

      t factor = 1.0f;
      if (factors != nullptr) {
        factor = static_cast<t>(factors[static_cast<int64_t>(i) * factors_stride0 + j * factors_stride1]);
      }
      sum_val += factor * val;
    }
    output_tensor[static_cast<int64_t>(i) * out_row_stride + d] = static_cast<scalar_t>(sum_val);
  }
}

void get_apply_shuffle_mul_sum_caller(
    const torch::Tensor& input_tensor,                // [m * topk, num_cols], bf16/f16/f32
    torch::Tensor& output_tensor,                     // [m, num_cols], bf16/f16/f32
    const torch::Tensor& permutation,                 // [m * topk], int32
    const std::optional<torch::Tensor>& factors_opt)  // optional [m * topk] or [m, topk]
{
  TORCH_CHECK(
      input_tensor.is_cuda() && output_tensor.is_cuda() && permutation.is_cuda(),
      "input_tensor, output_tensor, and permutation must be CUDA tensors");
  TORCH_CHECK(
      input_tensor.device() == output_tensor.device() && input_tensor.device() == permutation.device(),
      "input_tensor, output_tensor, and permutation must be on the same device");
  TORCH_CHECK(input_tensor.dim() == 2, "input_tensor must be 2D [m * topk, num_cols]");
  TORCH_CHECK(output_tensor.dim() == 2, "output_tensor must be 2D [m, num_cols]");
  TORCH_CHECK(permutation.dim() == 1, "permutation must be 1D [m * topk]");
  TORCH_CHECK(permutation.scalar_type() == torch::kInt32, "permutation must be int32");
  TORCH_CHECK(
      input_tensor.scalar_type() == output_tensor.scalar_type(),
      "input_tensor and output_tensor must have the same dtype");
  TORCH_CHECK(
      input_tensor.size(1) == output_tensor.size(1),
      "input_tensor and output_tensor must have the same number of columns");

  int64_t m = output_tensor.size(0);
  int64_t num_cols = output_tensor.size(1);
  TORCH_CHECK(m <= std::numeric_limits<int>::max(), "m exceeds int32 limit");
  TORCH_CHECK(num_cols <= 1 || input_tensor.stride(1) == 1, "input_tensor must be contiguous in the last dimension");
  TORCH_CHECK(num_cols <= 1 || output_tensor.stride(1) == 1, "output_tensor must be contiguous in the last dimension");
  TORCH_CHECK(
      input_tensor.stride(0) >= 0 && output_tensor.stride(0) >= 0 && permutation.stride(0) >= 0,
      "strides must be non-negative");
  at::assert_no_overlap(output_tensor, input_tensor);
  at::assert_no_overlap(output_tensor, permutation);

  if (m == 0) {
    TORCH_CHECK(permutation.size(0) == 0, "permutation size must match m * topk");
    if (factors_opt.has_value()) {
      TORCH_CHECK(factors_opt->numel() == 0, "Factors must have shape [m * topk]");
    }
    return;
  }

  int64_t topk = permutation.size(0) / m;
  TORCH_CHECK(permutation.size(0) == m * topk, "permutation size must match m * topk");
  TORCH_CHECK(topk <= std::numeric_limits<int>::max(), "topk exceeds int32 limit");

  const void* factors_ptr = nullptr;
  int64_t factors_stride0 = 0;
  int64_t factors_stride1 = 0;
  if (factors_opt.has_value()) {
    const auto& factors = *factors_opt;
    TORCH_CHECK(
        factors.is_cuda() && factors.device() == output_tensor.device(),
        "Factors must be on the same CUDA device as output_tensor");
    TORCH_CHECK(factors.dtype() == output_tensor.dtype(), "Factors must match output dtype");
    TORCH_CHECK(factors.numel() == m * topk, "Factors must have shape [m * topk]");
    if (factors.dim() == 1) {
      TORCH_CHECK(factors.stride(0) >= 0, "Factors stride must be non-negative");
      factors_stride1 = (m * topk > 1) ? factors.stride(0) : 0;
      factors_stride0 = topk * factors_stride1;
    } else if (factors.dim() == 2) {
      TORCH_CHECK(factors.size(0) == m && factors.size(1) == topk, "2D factors must have shape [m, topk]");
      TORCH_CHECK(factors.stride(0) >= 0 && factors.stride(1) >= 0, "Factors strides must be non-negative");
      factors_stride0 = m > 1 ? factors.stride(0) : 0;
      factors_stride1 = topk > 1 ? factors.stride(1) : 0;
    } else {
      TORCH_CHECK(factors.is_contiguous(), "Higher-rank factors must be contiguous");
      factors_stride1 = 1;
      factors_stride0 = topk;
    }
    at::assert_no_overlap(output_tensor, factors);
    factors_ptr = factors.data_ptr();
  }

  if (num_cols == 0) {
    return;
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input_tensor));
  auto stream = at::cuda::getCurrentCUDAStream(input_tensor.device().index());
  const int32_t* perm_ptr = permutation.data_ptr<int32_t>();
  int64_t in_row_stride = input_tensor.size(0) > 1 ? input_tensor.stride(0) : 0;
  int64_t out_row_stride = m > 1 ? output_tensor.stride(0) : 0;
  int64_t perm_stride = permutation.numel() > 1 ? permutation.stride(0) : 0;
  dim3 grid(static_cast<uint32_t>(m));

  DISPATCH_PYTORCH_DTYPE_TO_CTYPE_FLOAT_FP16(output_tensor.scalar_type(), scalar_t, [&] {
    constexpr int64_t vec_size = 16 / sizeof(scalar_t);
    const bool vec_aligned = (reinterpret_cast<std::uintptr_t>(input_tensor.data_ptr()) % 16 == 0) &&
                             (reinterpret_cast<std::uintptr_t>(output_tensor.data_ptr()) % 16 == 0) &&
                             ((static_cast<std::size_t>(in_row_stride) * sizeof(scalar_t)) % 16 == 0) &&
                             ((static_cast<std::size_t>(out_row_stride) * sizeof(scalar_t)) % 16 == 0);
    if (vec_aligned) {
      uint32_t block_threads =
          static_cast<uint32_t>(std::min<int64_t>(std::max<int64_t>((num_cols + vec_size - 1) / vec_size, 1), 1024));
      apply_shuffle_mul_sum_kernel<scalar_t, true><<<grid, dim3(block_threads), 0, stream>>>(
          static_cast<const scalar_t*>(input_tensor.data_ptr()),
          static_cast<scalar_t*>(output_tensor.data_ptr()),
          perm_ptr,
          static_cast<int>(m),
          static_cast<int>(topk),
          num_cols,
          in_row_stride,
          out_row_stride,
          perm_stride,
          static_cast<const scalar_t*>(factors_ptr),
          factors_stride0,
          factors_stride1);
    } else {
      uint32_t block_threads = static_cast<uint32_t>(std::min<int64_t>(std::max<int64_t>(num_cols, 1), 1024));
      apply_shuffle_mul_sum_kernel<scalar_t, false><<<grid, dim3(block_threads), 0, stream>>>(
          static_cast<const scalar_t*>(input_tensor.data_ptr()),
          static_cast<scalar_t*>(output_tensor.data_ptr()),
          perm_ptr,
          static_cast<int>(m),
          static_cast<int>(topk),
          num_cols,
          in_row_stride,
          out_row_stride,
          perm_stride,
          static_cast<const scalar_t*>(factors_ptr),
          factors_stride0,
          factors_stride1);
    }
    return true;
  });
}

/**
 * @brief Applies a permutation-based shuffle, element-wise multiplication, and reduction over the second dimension.
 *
 * This function performs the equivalent of the following PyTorch expression:
 *
 *     (c2[c_map].view(m, topk, k) * topk_weights.view(m, topk, 1).to(out_dtype)).sum(dim=1)
 *
 * Specifically:
 * - `input` is shuffled using the `permutation` tensor.
 * - The shuffled tensor is reshaped and multiplied element-wise with `factors` (e.g., top-k weights).
 * - The result is summed along dimension 1 (the top-k dimension), and stored in `output`.
 *
 * @param input        Input tensor of shape (m * topk, k), representing c2.
 * @param output       Output tensor of shape (m, k), where the final reduced results are stored.
 * @param permutation  Index tensor (e.g., c_map) that maps positions in `input` to shuffled layout.
 * @param factors      Optional scaling factors (e.g., top-k weights), shape (m * topk) or (m, topk).
 */
void apply_shuffle_mul_sum(
    const torch::Tensor& input,
    torch::Tensor& output,
    const torch::Tensor& permutation,
    const std::optional<torch::Tensor>& factors) {
  get_apply_shuffle_mul_sum_caller(input, output, permutation, factors);
}
