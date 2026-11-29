#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/cta.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <cstdint>

namespace sglang {

constexpr uint32_t kPerTokenQuantWarpSize = 32;
constexpr uint32_t kPerTokenQuantTokensPerCTA = 8;

/** \brief Quantize one token per warp for large token batches. */
template <typename T, int kVecSize>
__global__ void per_token_quant_fp8_warp_kernel(
    const T* __restrict__ input,
    fp8_e4m3_t* __restrict__ output_q,
    float* __restrict__ output_s,
    uint32_t hidden_dim,
    uint32_t num_tokens,
    int64_t input_row_stride,
    int64_t output_q_row_stride,
    int64_t output_s_row_stride) {
  using namespace device;
  using input_vec_t = AlignedVector<T, kVecSize>;
  using output_vec_t = AlignedVector<fp8_e4m3_t, kVecSize>;

  const uint32_t warp_id = threadIdx.x / kPerTokenQuantWarpSize;
  const uint32_t lane_id = threadIdx.x % kPerTokenQuantWarpSize;
  const uint32_t token_id = blockIdx.x * kPerTokenQuantTokensPerCTA + warp_id;
  if (token_id >= num_tokens) {
    return;
  }

  const auto token_input = input + static_cast<int64_t>(token_id) * input_row_stride;
  const auto token_output = output_q + static_cast<int64_t>(token_id) * output_q_row_stride;
  const auto num_vecs = hidden_dim / kVecSize;

  float max_value = 0.0f;
  for (uint32_t i = lane_id; i < num_vecs; i += kPerTokenQuantWarpSize) {
    input_vec_t input_vec;
    input_vec.load(token_input, i);
#pragma unroll
    for (int j = 0; j < kVecSize; ++j) {
      max_value = math::max(max_value, math::abs(static_cast<float>(input_vec[j])));
    }
  }

  const float scale = warp::reduce_max(max_value) / math::FP8_E4M3_MAX;
  if (lane_id == 0) {
    output_s[static_cast<int64_t>(token_id) * output_s_row_stride] = scale;
  }
  const float scale_inv = scale == 0.0f ? 0.0f : 1.0f / scale;

  for (uint32_t i = lane_id; i < num_vecs; i += kPerTokenQuantWarpSize) {
    input_vec_t input_vec;
    output_vec_t output_vec;
    input_vec.load(token_input, i);
#pragma unroll
    for (int j = 0; j < kVecSize; ++j) {
      const float value = static_cast<float>(input_vec[j]) * scale_inv;
      output_vec[j] = static_cast<fp8_e4m3_t>(math::max(math::min(value, math::FP8_E4M3_MAX), -math::FP8_E4M3_MAX));
    }
    output_vec.store(token_output, i);
  }
}

/** \brief Quantize one token per CTA for small token batches. */
template <typename T, int kVecSize>
__global__ void per_token_quant_fp8_cta_kernel(
    const T* __restrict__ input,
    fp8_e4m3_t* __restrict__ output_q,
    float* __restrict__ output_s,
    uint32_t hidden_dim,
    int64_t input_row_stride,
    int64_t output_q_row_stride,
    int64_t output_s_row_stride) {
  using namespace device;
  using input_vec_t = AlignedVector<T, kVecSize>;
  using output_vec_t = AlignedVector<fp8_e4m3_t, kVecSize>;

  const auto token_id = blockIdx.x;
  const auto token_input = input + static_cast<int64_t>(token_id) * input_row_stride;
  const auto token_output = output_q + static_cast<int64_t>(token_id) * output_q_row_stride;
  const auto num_vecs = hidden_dim / kVecSize;

  float max_value = 0.0f;
  for (uint32_t i = threadIdx.x; i < num_vecs; i += blockDim.x) {
    input_vec_t input_vec;
    input_vec.load(token_input, i);
#pragma unroll
    for (int j = 0; j < kVecSize; ++j) {
      max_value = math::max(max_value, math::abs(static_cast<float>(input_vec[j])));
    }
  }

  __shared__ float reduction_smem[kPerTokenQuantWarpSize];
  __shared__ float scale_smem;
  cta::reduce_max(max_value, reduction_smem);
  __syncthreads();
  if (threadIdx.x == 0) {
    scale_smem = reduction_smem[0] / math::FP8_E4M3_MAX;
    output_s[static_cast<int64_t>(token_id) * output_s_row_stride] = scale_smem;
  }
  __syncthreads();
  const float scale_inv = 1.0f / scale_smem;

  for (uint32_t i = threadIdx.x; i < num_vecs; i += blockDim.x) {
    input_vec_t input_vec;
    output_vec_t output_vec;
    input_vec.load(token_input, i);
#pragma unroll
    for (int j = 0; j < kVecSize; ++j) {
      const float value = static_cast<float>(input_vec[j]) * scale_inv;
      output_vec[j] = static_cast<fp8_e4m3_t>(math::max(math::min(value, math::FP8_E4M3_MAX), -math::FP8_E4M3_MAX));
    }
    output_vec.store(token_output, i);
  }
}

template <typename T, int kVecSize>
void launch_per_token_quant_fp8(
    DLDevice device,
    const T* input,
    fp8_e4m3_t* output_q,
    float* output_s,
    uint32_t hidden_dim,
    uint32_t num_tokens,
    int64_t input_row_stride,
    int64_t output_q_row_stride,
    int64_t output_s_row_stride) {
  constexpr uint32_t kBlockSize = 256;
  const uint32_t sm_count = host::runtime::get_sm_count(device.device_id);
  const bool use_warp_kernel = num_tokens >= sm_count * 2 * kPerTokenQuantTokensPerCTA;
  if (use_warp_kernel) {
    const uint32_t grid = host::div_ceil(num_tokens, kPerTokenQuantTokensPerCTA);
    host::LaunchKernel(grid, kBlockSize, device)(
        per_token_quant_fp8_warp_kernel<T, kVecSize>,
        input,
        output_q,
        output_s,
        hidden_dim,
        num_tokens,
        input_row_stride,
        output_q_row_stride,
        output_s_row_stride);
  } else {
    host::LaunchKernel(num_tokens, kBlockSize, device)(
        per_token_quant_fp8_cta_kernel<T, kVecSize>,
        input,
        output_q,
        output_s,
        hidden_dim,
        input_row_stride,
        output_q_row_stride,
        output_s_row_stride);
  }
}

/** \brief Validate and launch dynamic per-token FP8 E4M3 quantization. */
template <typename T>
void per_token_quant_fp8(tvm::ffi::TensorView input, tvm::ffi::TensorView output_q, tvm::ffi::TensorView output_s) {
  using namespace host;
  auto M = SymbolicSize{"num_tokens"};
  auto MOutput = SymbolicSize{"output_num_tokens"};
  auto K = SymbolicSize{"hidden_dim"};
  auto StrideIn = SymbolicSize{"input_row_stride"};
  auto StrideOutQ = SymbolicSize{"output_q_row_stride"};
  auto StrideOutS = SymbolicSize{"output_s_row_stride"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();

  TensorMatcher({M, K}).with_strides({StrideIn, 1}).with_dtype<T>().with_device(device).verify(input);
  TensorMatcher({MOutput, K})
      .with_strides({StrideOutQ, 1})
      .with_dtype<fp8_e4m3_t>()
      .with_device(device)
      .verify(output_q);
  TensorMatcher({MOutput, 1}).with_strides({StrideOutS, -1}).with_dtype<float>().with_device(device).verify(output_s);

  CHECK_HOST(M.unwrap() >= 0) << "per_token_quant_fp8: num_tokens must be non-negative";
  CHECK_HOST(MOutput.unwrap() >= M.unwrap())
      << "per_token_quant_fp8: output buffers must have at least " << M.unwrap() << " rows, got " << MOutput.unwrap();
  CHECK_HOST(K.unwrap() > 0 && K.unwrap() % 4 == 0)
      << "per_token_quant_fp8: hidden_dim must be positive and divisible by 4, got " << K.unwrap();
  CHECK_HOST(M.unwrap() <= UINT32_MAX && K.unwrap() <= UINT32_MAX)
      << "per_token_quant_fp8: dimensions exceed uint32 indexing";
  CHECK_HOST(StrideIn.unwrap() >= 0 && StrideOutQ.unwrap() >= 0 && StrideOutS.unwrap() >= 0)
      << "per_token_quant_fp8: strides must be non-negative";
  if (M.unwrap() == 0) {
    return;
  }

  const uint32_t num_tokens = static_cast<uint32_t>(M.unwrap());
  const uint32_t hidden_dim = static_cast<uint32_t>(K.unwrap());
  const int64_t in_row_stride = num_tokens > 1 ? StrideIn.unwrap() : 0;
  const int64_t out_q_row_stride = num_tokens > 1 ? StrideOutQ.unwrap() : 0;
  const int64_t out_s_row_stride = num_tokens > 1 ? StrideOutS.unwrap() : 0;

  const auto is_aligned = [](const void* ptr, int64_t row_stride, std::size_t elem_bytes, std::size_t alignment) {
    return (std::bit_cast<std::uintptr_t>(ptr) % alignment == 0) &&
           ((static_cast<std::size_t>(row_stride) * elem_bytes) % alignment == 0);
  };
  CHECK_HOST(is_aligned(input.data_ptr(), in_row_stride, sizeof(T), alignof(T)))
      << "per_token_quant_fp8: input must be naturally aligned";
  CHECK_HOST(is_aligned(output_s.data_ptr(), out_s_row_stride, sizeof(float), alignof(float)))
      << "per_token_quant_fp8: output_s must be naturally aligned";

  constexpr uint32_t kMaxVecSize = 16 / sizeof(T);
  const bool can_use_max_vec =
      (hidden_dim % kMaxVecSize == 0) &&
      is_aligned(input.data_ptr(), in_row_stride, sizeof(T), kMaxVecSize * sizeof(T)) &&
      is_aligned(output_q.data_ptr(), out_q_row_stride, sizeof(fp8_e4m3_t), kMaxVecSize * sizeof(fp8_e4m3_t));
  const bool can_use_vec4 =
      is_aligned(input.data_ptr(), in_row_stride, sizeof(T), 4 * sizeof(T)) &&
      is_aligned(output_q.data_ptr(), out_q_row_stride, sizeof(fp8_e4m3_t), 4 * sizeof(fp8_e4m3_t));

  if (can_use_max_vec) {
    launch_per_token_quant_fp8<T, kMaxVecSize>(
        device.unwrap(),
        static_cast<const T*>(input.data_ptr()),
        static_cast<fp8_e4m3_t*>(output_q.data_ptr()),
        static_cast<float*>(output_s.data_ptr()),
        hidden_dim,
        num_tokens,
        in_row_stride,
        out_q_row_stride,
        out_s_row_stride);
  } else if (can_use_vec4) {
    launch_per_token_quant_fp8<T, 4>(
        device.unwrap(),
        static_cast<const T*>(input.data_ptr()),
        static_cast<fp8_e4m3_t*>(output_q.data_ptr()),
        static_cast<float*>(output_s.data_ptr()),
        hidden_dim,
        num_tokens,
        in_row_stride,
        out_q_row_stride,
        out_s_row_stride);
  } else {
    launch_per_token_quant_fp8<T, 1>(
        device.unwrap(),
        static_cast<const T*>(input.data_ptr()),
        static_cast<fp8_e4m3_t*>(output_q.data_ptr()),
        static_cast<float*>(output_s.data_ptr()),
        hidden_dim,
        num_tokens,
        in_row_stride,
        out_q_row_stride,
        out_s_row_stride);
  }
}

}  // namespace sglang
