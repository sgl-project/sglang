#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <flashinfer/vec_dtypes.cuh>

#include "utils.h"

static constexpr int kWarpSize = 32;
static constexpr int DEFAULT_SHARED_MEM_THRESHOLD_KB = 48;  // Default shared memory quota in KB

// ---------------------------------------------------------------------------
// 1. Warp‑local with configurable shared memory
//    • One warp handles one token.
//    • Eight tokens per 256‑thread CTA.
//    • Shared memory usage is configurable via template parameter.
// ---------------------------------------------------------------------------
template <typename T, typename DST_DTYPE, int kTokensPerCTA = 8, int kVecSize = 16, bool USE_SMEM = true>
__global__ void per_token_quant_fp8_kernel(
    const T* __restrict__ input,
    DST_DTYPE* __restrict__ output_q,
    float* __restrict__ output_s,
    const int64_t hidden_dim,
    const int64_t num_tokens,
    const int64_t input_row_stride,
    const int64_t output_q_row_stride,
    const int64_t output_s_row_stride) {
  const int warp_id = threadIdx.x / kWarpSize;        // 0‑7  (8 warps)
  const int lane_id = threadIdx.x & (kWarpSize - 1);  // 0‑31
  const int token_id = blockIdx.x * kTokensPerCTA + warp_id;
  if (token_id >= num_tokens) return;

  // Global tensors for this token
  const T* token_input = input + static_cast<int64_t>(token_id) * input_row_stride;
  DST_DTYPE* token_output = output_q + static_cast<int64_t>(token_id) * output_q_row_stride;
  float* token_scale = output_s + static_cast<int64_t>(token_id) * output_s_row_stride;

  extern __shared__ char smem_buffer[];
  const int smem_padding = 32;  // Pad to bank boundary (32 banks * 4 bytes = 128 bytes)
  const int warp_smem_stride = (hidden_dim * sizeof(T) + smem_padding - 1) / smem_padding * smem_padding;
  const int warp_smem_offset = warp_id * warp_smem_stride;
  T* shared_input = reinterpret_cast<T*>(smem_buffer + warp_smem_offset);

  //
  // Pass-1: Load data and compute max_value
  //
  float max_value = 0.f;
  if constexpr (kVecSize == 1) {
    for (int32_t i = lane_id; i < hidden_dim; i += kWarpSize) {
      const T val = token_input[i];
      if constexpr (USE_SMEM) {
        shared_input[i] = val;
      }
      max_value = fmaxf(max_value, fabsf(static_cast<float>(val)));
    }
  } else {
    using vec_t = flashinfer::vec_t<T, kVecSize>;
    const int32_t num_vec_elems = hidden_dim / kVecSize;

    for (int32_t i = lane_id; i < num_vec_elems; i += kWarpSize) {
      vec_t input_vec;
      input_vec.cast_load(token_input + i * kVecSize);

      // Store to shared memory if USE_SMEM=true
      if constexpr (USE_SMEM) {
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
          shared_input[i * kVecSize + j] = input_vec[j];
        }
      }

      // Compute max value in parallel
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        max_value = fmaxf(max_value, fabsf(static_cast<float>(input_vec[j])));
      }
    }
  }

  // Ensure all threads in the warp have finished writing to shared memory
  if constexpr (USE_SMEM) {
    __syncwarp();
  }

  float warp_max = warpReduceMax(max_value);

  // NOTE: one CTA has multiple warps (each warp handles one token), so `scale`
  // must be per-warp/per-thread (register) instead of a single shared variable.
  const float scale = warp_max / FP8_E4M3_MAX;
  // Broadcast scale
  if (lane_id == 0) {
    token_scale[0] = scale;
  }
  const float scale_inv = (scale == 0.f) ? 0.f : 1.0f / scale;

  //
  // Pass-2: Quantize and write back
  //
  if constexpr (kVecSize == 1) {
    for (int32_t i = lane_id; i < hidden_dim; i += kWarpSize) {
      T raw_val;
      if constexpr (USE_SMEM) {
        raw_val = shared_input[i];
      } else {
        raw_val = token_input[i];
      }
      float val = static_cast<float>(raw_val) * scale_inv;
      val = fmaxf(fminf(val, FP8_E4M3_MAX), -FP8_E4M3_MAX);
#if !defined(USE_ROCM) || defined(HIP_FP8_TYPE_E4M3)
      token_output[i] = static_cast<DST_DTYPE>(val);
#else
      token_output[i] = c10::Float8_e4m3fnuz(
          __hip_cvt_float_to_fp8(val, fp8::fp8_type::__default_saturation, fp8::fp8_type::__default_interpret),
          c10::Float8_e4m3fnuz::from_bits());
#endif
    }
  } else {
    using vec_t = flashinfer::vec_t<T, kVecSize>;
    const int32_t num_vec_elems = hidden_dim / kVecSize;

    for (int i = lane_id; i < num_vec_elems; i += kWarpSize) {
      vec_t input_vec;

      if constexpr (USE_SMEM) {
        // Load from shared memory
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
          input_vec[j] = shared_input[i * kVecSize + j];
        }
      } else {
        // Reload from global memory
        input_vec.cast_load(token_input + i * kVecSize);
      }

      DST_DTYPE output_arr[kVecSize];
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        float val = static_cast<float>(input_vec[j]) * scale_inv;
        val = fmaxf(fminf(val, FP8_E4M3_MAX), -FP8_E4M3_MAX);
#if !defined(USE_ROCM) || defined(HIP_FP8_TYPE_E4M3)
        output_arr[j] = static_cast<DST_DTYPE>(val);
#else
        output_arr[j] = c10::Float8_e4m3fnuz(
            __hip_cvt_float_to_fp8(val, fp8::fp8_type::__default_saturation, fp8::fp8_type::__default_interpret),
            c10::Float8_e4m3fnuz::from_bits());
#endif
      }
      if constexpr (kVecSize == 16) {
        *(uint4*)(token_output + i * kVecSize) = *(uint4*)output_arr;
      } else {
        // Use element-wise copy for vector size 8 and 4 to ensure correctness
        for (int k = 0; k < kVecSize; ++k) {
          token_output[i * kVecSize + k] = output_arr[k];
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 2.  Baseline kernel (1 token / CTA, CUB block reduce)
// ---------------------------------------------------------------------------
template <typename T, typename DST_DTYPE, int kVecSize = 16>
__global__ void per_token_quant_fp8_small_batch_kernel(
    const T* __restrict__ input,
    DST_DTYPE* __restrict__ output_q,
    float* __restrict__ output_s,
    const int64_t hidden_dim,
    const int64_t num_tokens,
    const int64_t input_row_stride,
    const int64_t output_q_row_stride,
    const int64_t output_s_row_stride) {
  const int token_idx = blockIdx.x;
  if (token_idx >= num_tokens) return;

  const int tid = threadIdx.x;
  const int block_dim = blockDim.x;

  const T* token_input = input + static_cast<int64_t>(token_idx) * input_row_stride;
  DST_DTYPE* token_output = output_q + static_cast<int64_t>(token_idx) * output_q_row_stride;

  float max_value = 0.0f;

  if constexpr (kVecSize == 1) {
    for (int32_t i = tid; i < hidden_dim; i += block_dim) {
      float val = static_cast<float>(token_input[i]);
      max_value = fmaxf(max_value, fabsf(val));
    }
  } else {
    using vec_t = flashinfer::vec_t<T, kVecSize>;
    const int32_t num_vec_elems = hidden_dim / kVecSize;

    // Find max using vectorized loads
    for (int32_t i = tid; i < num_vec_elems; i += block_dim) {
      vec_t input_vec;
      input_vec.cast_load(token_input + i * kVecSize);

#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        float val = static_cast<float>(input_vec[j]);
        max_value = fmaxf(max_value, fabsf(val));
      }
    }
  }

  max_value = blockReduceMax(max_value);

  __shared__ float scale;
  if (tid == 0) {
    scale = max_value / FP8_E4M3_MAX;
    output_s[static_cast<int64_t>(token_idx) * output_s_row_stride] = scale;
  }
  __syncthreads();

  const float scale_inv = 1.0f / scale;

  if constexpr (kVecSize == 1) {
    for (int32_t i = tid; i < hidden_dim; i += block_dim) {
      float val = fmaxf(fminf(static_cast<float>(token_input[i]) * scale_inv, FP8_E4M3_MAX), -FP8_E4M3_MAX);
#if !defined(USE_ROCM) || defined(HIP_FP8_TYPE_E4M3)
      token_output[i] = static_cast<DST_DTYPE>(val);
#else
      token_output[i] = c10::Float8_e4m3fnuz(
          __hip_cvt_float_to_fp8(val, fp8::fp8_type::__default_saturation, fp8::fp8_type::__default_interpret),
          c10::Float8_e4m3fnuz::from_bits());
#endif
    }
  } else {
    using vec_t = flashinfer::vec_t<T, kVecSize>;
    const int32_t num_vec_elems = hidden_dim / kVecSize;

    // Quantize using vectorized loads
    for (int32_t i = tid; i < num_vec_elems; i += block_dim) {
      vec_t input_vec;
      input_vec.cast_load(token_input + i * kVecSize);

      DST_DTYPE output_arr[kVecSize];
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        float val = fmaxf(fminf(static_cast<float>(input_vec[j]) * scale_inv, FP8_E4M3_MAX), -FP8_E4M3_MAX);
#if !defined(USE_ROCM) || defined(HIP_FP8_TYPE_E4M3)
        output_arr[j] = static_cast<DST_DTYPE>(val);
#else
        output_arr[j] = c10::Float8_e4m3fnuz(
            __hip_cvt_float_to_fp8(val, fp8::fp8_type::__default_saturation, fp8::fp8_type::__default_interpret),
            c10::Float8_e4m3fnuz::from_bits());
#endif
      }

      if constexpr (kVecSize == 16) {
        *(uint4*)(token_output + i * kVecSize) = *(uint4*)output_arr;
      } else {
        // Use element-wise copy for vector size 8 and 4 to ensure correctness
        for (int k = 0; k < kVecSize; ++k) {
          token_output[i * kVecSize + k] = output_arr[k];
        }
      }
    }
  }
}

template <bool USE_SMEM, typename scalar_t, int TOKENS_PER_CTA>
static inline void launch_per_token_quant_fp8_warp_kernel(
    const dim3& grid,
    const dim3& block,
    size_t dynamicSmemSz,
    cudaStream_t stream,
    int vec_size,
    torch::Tensor input,
    torch::Tensor output_q,
    torch::Tensor output_s,
    const int64_t hidden_dim,
    const int64_t num_tokens,
    const int64_t input_row_stride,
    const int64_t output_q_row_stride,
    const int64_t output_s_row_stride) {
  const size_t smem_size = USE_SMEM ? dynamicSmemSz : 0;

  if (vec_size == 16) {
    per_token_quant_fp8_kernel<scalar_t, __nv_fp8_e4m3, TOKENS_PER_CTA, 16, USE_SMEM>
        <<<grid, block, smem_size, stream>>>(
            static_cast<const scalar_t*>(input.data_ptr()),
            static_cast<__nv_fp8_e4m3*>(output_q.data_ptr()),
            static_cast<float*>(output_s.data_ptr()),
            hidden_dim,
            num_tokens,
            input_row_stride,
            output_q_row_stride,
            output_s_row_stride);
  } else if (vec_size == 8) {
    per_token_quant_fp8_kernel<scalar_t, __nv_fp8_e4m3, TOKENS_PER_CTA, 8, USE_SMEM>
        <<<grid, block, smem_size, stream>>>(
            static_cast<const scalar_t*>(input.data_ptr()),
            static_cast<__nv_fp8_e4m3*>(output_q.data_ptr()),
            static_cast<float*>(output_s.data_ptr()),
            hidden_dim,
            num_tokens,
            input_row_stride,
            output_q_row_stride,
            output_s_row_stride);
  } else if (vec_size == 4) {
    per_token_quant_fp8_kernel<scalar_t, __nv_fp8_e4m3, TOKENS_PER_CTA, 4, USE_SMEM>
        <<<grid, block, smem_size, stream>>>(
            static_cast<const scalar_t*>(input.data_ptr()),
            static_cast<__nv_fp8_e4m3*>(output_q.data_ptr()),
            static_cast<float*>(output_s.data_ptr()),
            hidden_dim,
            num_tokens,
            input_row_stride,
            output_q_row_stride,
            output_s_row_stride);
  } else {
    per_token_quant_fp8_kernel<scalar_t, __nv_fp8_e4m3, TOKENS_PER_CTA, 1, USE_SMEM>
        <<<grid, block, smem_size, stream>>>(
            static_cast<const scalar_t*>(input.data_ptr()),
            static_cast<__nv_fp8_e4m3*>(output_q.data_ptr()),
            static_cast<float*>(output_s.data_ptr()),
            hidden_dim,
            num_tokens,
            input_row_stride,
            output_q_row_stride,
            output_s_row_stride);
  }
}

void sgl_per_token_quant_fp8(torch::Tensor input, torch::Tensor output_q, torch::Tensor output_s) {
  CHECK_CUDA(input);
  CHECK_CUDA(output_q);
  CHECK_CUDA(output_s);
  TORCH_CHECK(
      input.device() == output_q.device() && input.device() == output_s.device(),
      "input, output_q, and output_s must be on the same device");
  TORCH_CHECK(input.dim() == 2 && output_q.dim() == 2, "input and output_q must be 2D tensors");
  TORCH_CHECK(output_s.dim() == 1 || output_s.dim() == 2, "output_s must be a 1D or 2D tensor");
  if (output_s.dim() == 2) {
    TORCH_CHECK(output_s.size(1) == 1, "output_s second dimension must be 1");
  }
  TORCH_CHECK(
      output_q.scalar_type() == c10::CppTypeToScalarType<FP8_TYPE>::value,
      "output_q must have FP8 E4M3 dtype, got ",
      output_q.scalar_type());
  TORCH_CHECK(
      output_s.scalar_type() == at::ScalarType::Float, "output_s must be float32, got ", output_s.scalar_type());

  const auto input_sizes = input.sizes();
  const int64_t num_tokens = input_sizes[0];
  const int64_t hidden_dim = input_sizes[1];
  TORCH_CHECK(
      output_q.size(0) >= num_tokens && output_q.size(1) == hidden_dim,
      "output_q must have shape [>=",
      num_tokens,
      ", ",
      hidden_dim,
      "]");
  TORCH_CHECK(output_s.size(0) >= num_tokens, "output_s must have at least ", num_tokens, " rows");
  TORCH_CHECK(hidden_dim % 4 == 0, "Hidden dimension must be divisible by 4, but got ", hidden_dim);
  TORCH_CHECK(hidden_dim <= 1 || input.stride(1) == 1, "input must be contiguous in the last dimension");
  TORCH_CHECK(hidden_dim <= 1 || output_q.stride(1) == 1, "output_q must be contiguous in the last dimension");
  TORCH_CHECK(
      input.stride(0) >= 0 && output_q.stride(0) >= 0 && output_s.stride(0) >= 0, "strides must be non-negative");
  at::assert_no_overlap(output_q, input);
  at::assert_no_overlap(output_s, input);
  at::assert_no_overlap(output_q, output_s);

  if (num_tokens == 0 || hidden_dim == 0) {
    return;
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int TOKENS_PER_CTA = 8;
  const bool use_warp_kernel = (num_tokens >= sm_count * 2 * TOKENS_PER_CTA);

  const int64_t input_row_stride = num_tokens > 1 ? input.stride(0) : 0;
  const int64_t output_q_row_stride = num_tokens > 1 ? output_q.stride(0) : 0;
  const int64_t output_s_row_stride = num_tokens > 1 ? output_s.stride(0) : 0;

  const int sizeof_T = input.scalar_type() == torch::kFloat16 ? 2 : (input.scalar_type() == torch::kBFloat16 ? 2 : 4);
  const int smem_padding = 32;  // Pad to bank boundary to avoid conflicts
  const int warp_smem_stride = (hidden_dim * sizeof_T + smem_padding - 1) / smem_padding * smem_padding;
  const size_t dynamicSmemSz = warp_smem_stride * TOKENS_PER_CTA;

  bool use_smem = (hidden_dim < 2048);

  if (dynamicSmemSz >= DEFAULT_SHARED_MEM_THRESHOLD_KB) {
    use_smem = false;  // Disable shared memory if >= 48KB to avoid allocation failures
  }

  DISPATCH_PYTORCH_DTYPE_TO_CTYPE_FLOAT_FP16(input.scalar_type(), scalar_t, [&] {
    const auto is_aligned = [](const void* ptr, int64_t row_stride, std::size_t elem_bytes, std::size_t alignment) {
      return (reinterpret_cast<std::uintptr_t>(ptr) % alignment == 0) &&
             ((static_cast<std::size_t>(row_stride) * elem_bytes) % alignment == 0);
    };
    TORCH_CHECK(
        is_aligned(input.data_ptr(), input_row_stride, sizeof(scalar_t), alignof(scalar_t)),
        "input pointer and row stride must be aligned to element size");
    TORCH_CHECK(
        is_aligned(output_s.data_ptr(), output_s_row_stride, sizeof(float), alignof(float)),
        "output_s pointer and row stride must be aligned to float32");

    const bool input_aligned_16 = is_aligned(input.data_ptr(), input_row_stride, sizeof(scalar_t), 16);
    const bool input_aligned_vec4 =
        is_aligned(input.data_ptr(), input_row_stride, sizeof(scalar_t), 4 * sizeof(scalar_t));
    const bool output_aligned_16 = is_aligned(output_q.data_ptr(), output_q_row_stride, sizeof(__nv_fp8_e4m3), 16);

    int vec_size = 1;
    if ((hidden_dim % 16 == 0) && input_aligned_16 && output_aligned_16) {
      vec_size = 16;
    } else if ((hidden_dim % 8 == 0) && input_aligned_16) {
      vec_size = 8;
    } else if ((hidden_dim % 4 == 0) && input_aligned_vec4) {
      vec_size = 4;
    }

    if (use_warp_kernel) {
      // -------- warp‑local ---------------------------------------------------
      constexpr int THREADS = TOKENS_PER_CTA * kWarpSize;
      dim3 grid((num_tokens + TOKENS_PER_CTA - 1) / TOKENS_PER_CTA);
      dim3 block(THREADS);

      if (use_smem) {
        launch_per_token_quant_fp8_warp_kernel</*USE_SMEM=*/true, scalar_t, TOKENS_PER_CTA>(
            grid,
            block,
            dynamicSmemSz,
            stream,
            vec_size,
            input,
            output_q,
            output_s,
            hidden_dim,
            num_tokens,
            input_row_stride,
            output_q_row_stride,
            output_s_row_stride);
      } else {
        launch_per_token_quant_fp8_warp_kernel</*USE_SMEM=*/false, scalar_t, TOKENS_PER_CTA>(
            grid,
            block,
            dynamicSmemSz,
            stream,
            vec_size,
            input,
            output_q,
            output_s,
            hidden_dim,
            num_tokens,
            input_row_stride,
            output_q_row_stride,
            output_s_row_stride);
      }
    } else {
      // -------- baseline -----------------------------------------------------
      constexpr int THREADS = 256;
      dim3 grid(num_tokens);
      dim3 block(THREADS);

      if (vec_size == 16) {
        per_token_quant_fp8_small_batch_kernel<scalar_t, __nv_fp8_e4m3, 16><<<grid, block, 0, stream>>>(
            static_cast<const scalar_t*>(input.data_ptr()),
            static_cast<__nv_fp8_e4m3*>(output_q.data_ptr()),
            static_cast<float*>(output_s.data_ptr()),
            hidden_dim,
            num_tokens,
            input_row_stride,
            output_q_row_stride,
            output_s_row_stride);
      } else if (vec_size == 8) {
        per_token_quant_fp8_small_batch_kernel<scalar_t, __nv_fp8_e4m3, 8><<<grid, block, 0, stream>>>(
            static_cast<const scalar_t*>(input.data_ptr()),
            static_cast<__nv_fp8_e4m3*>(output_q.data_ptr()),
            static_cast<float*>(output_s.data_ptr()),
            hidden_dim,
            num_tokens,
            input_row_stride,
            output_q_row_stride,
            output_s_row_stride);
      } else if (vec_size == 4) {
        per_token_quant_fp8_small_batch_kernel<scalar_t, __nv_fp8_e4m3, 4><<<grid, block, 0, stream>>>(
            static_cast<const scalar_t*>(input.data_ptr()),
            static_cast<__nv_fp8_e4m3*>(output_q.data_ptr()),
            static_cast<float*>(output_s.data_ptr()),
            hidden_dim,
            num_tokens,
            input_row_stride,
            output_q_row_stride,
            output_s_row_stride);
      } else {
        per_token_quant_fp8_small_batch_kernel<scalar_t, __nv_fp8_e4m3, 1><<<grid, block, 0, stream>>>(
            static_cast<const scalar_t*>(input.data_ptr()),
            static_cast<__nv_fp8_e4m3*>(output_q.data_ptr()),
            static_cast<float*>(output_s.data_ptr()),
            hidden_dim,
            num_tokens,
            input_row_stride,
            output_q_row_stride,
            output_s_row_stride);
      }
    }
    return true;
  });
}
