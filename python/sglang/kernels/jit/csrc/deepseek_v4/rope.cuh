#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

using DType = bf16_t;
constexpr int64_t kRopeDim = 64;
constexpr uint32_t kBlockSize = 128;
constexpr uint32_t kNumWarps = kBlockSize / device::kWarpThreads;

struct FusedQKRopeParams {
  void* __restrict__ q;
  void* __restrict__ k;
  const float* __restrict__ freqs_cis;
  const void* __restrict__ positions;
  int64_t q_stride_batch;
  int64_t k_stride_batch;
  int64_t q_stride_head;
  int64_t k_stride_head;
  uint32_t num_q_heads;
  uint32_t num_k_heads;
  uint32_t batch_size;
};

template <bool kUsePDL, bool kInverse, typename IndexType>
__global__ __launch_bounds__(kBlockSize, 16)  //
    void deepseek_rope_kernel(const __grid_constant__ FusedQKRopeParams param) {
  using namespace device;
  using DType2 = packed_t<DType>;

  const auto warp_id = threadIdx.x / kWarpThreads;
  const auto lane_id = threadIdx.x % kWarpThreads;
  const auto global_warp_id = blockIdx.x * kNumWarps + warp_id;

  const auto& [
    q, k, freqs_cis, positions, //
    q_stride_batch, k_stride_batch, q_stride_head, k_stride_head, //
    num_q_heads, num_k_heads, batch_size
  ] = param;

  const auto num_total_heads = num_q_heads + num_k_heads;
  const auto head_id = global_warp_id % num_total_heads;
  const auto batch_id = global_warp_id / num_total_heads;
  if (batch_id >= batch_size) return;

  const auto position = static_cast<const IndexType*>(positions)[batch_id];
  const auto is_q = head_id < num_q_heads;
  const auto local_head = is_q ? head_id : (head_id - num_q_heads);
  const auto stride_batch = is_q ? q_stride_batch : k_stride_batch;
  const auto stride_head = is_q ? q_stride_head : k_stride_head;
  const auto base_ptr = is_q ? q : k;
  const auto input = static_cast<DType2*>(pointer::offset(base_ptr, batch_id * stride_batch, local_head * stride_head));

  const auto freq_ptr = reinterpret_cast<const fp32x2_t*>(freqs_cis + position * kRopeDim);
  const auto [f_real, f_imag] = freq_ptr[lane_id];
  PDLWaitPrimary<kUsePDL>();

  const auto data = input[lane_id];
  const auto [x_real, x_imag] = cast<fp32x2_t>(data);
  fp32x2_t output;
  if constexpr (kInverse) {
    // (a + bi) * (c - di) = (ac + bd) + (bc - ad)i
    output = {
        x_real * f_real + x_imag * f_imag,
        x_imag * f_real - x_real * f_imag,
    };
  } else {
    // (a + bi) * (c + di) = (ac - bd) + (ad + bc)i
    output = {
        x_real * f_real - x_imag * f_imag,
        x_real * f_imag + x_imag * f_real,
    };
  }
  input[lane_id] = cast<DType2>(output);

  PDLTriggerSecondary<kUsePDL>();
}

// Same rotation as deepseek_rope_kernel, element for element; each thread moves one 16-byte slice
// (4 complex pairs) of a head and keeps kVecItems slices in flight to hide memory latency.
constexpr uint32_t kVecBlockSize = 256;
constexpr int kPairsPerVec = 4;
constexpr int kVecsPerHead = kRopeDim / (2 * kPairsPerVec);
// Launches below this many 16-byte slices take one slice per thread, so they still fill the GPU.
constexpr uint64_t kVecItemsThreshold = 131072;
// Measured on SM107: 2-5% slower than the warp kernel at 6 and 24 tokens of 64 heads,
// faster from 96 tokens (49152 slices) up.
constexpr uint64_t kVecMinSlices = 49152;

template <bool kUsePDL, bool kInverse, typename IndexType, int kVecItems>
__global__
__launch_bounds__(kVecBlockSize) void deepseek_rope_vec_kernel(const __grid_constant__ FusedQKRopeParams param) {
  using namespace device;
  using DType2 = packed_t<DType>;

  const auto& [
    q, k, freqs_cis, positions, //
    q_stride_batch, k_stride_batch, q_stride_head, k_stride_head, //
    num_q_heads, num_k_heads, batch_size
  ] = param;

  const uint32_t num_total_heads = num_q_heads + num_k_heads;
  const uint64_t total = static_cast<uint64_t>(batch_size) * num_total_heads * kVecsPerHead;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kVecBlockSize;
  const uint64_t first = static_cast<uint64_t>(blockIdx.x) * kVecBlockSize + threadIdx.x;

  uint4* ptr[kVecItems];
  float4 freq[kVecItems][2];
#pragma unroll
  for (int j = 0; j < kVecItems; ++j) {
    const uint64_t idx = first + j * stride;
    ptr[j] = nullptr;
    if (idx >= total) continue;
    const uint32_t vec = static_cast<uint32_t>(idx % kVecsPerHead);
    const uint64_t slice = idx / kVecsPerHead;
    const uint32_t head_id = static_cast<uint32_t>(slice % num_total_heads);
    const uint32_t batch_id = static_cast<uint32_t>(slice / num_total_heads);
    const bool is_q = head_id < num_q_heads;
    const uint32_t local_head = is_q ? head_id : head_id - num_q_heads;
    const int64_t stride_batch = is_q ? q_stride_batch : k_stride_batch;
    const int64_t stride_head = is_q ? q_stride_head : k_stride_head;
    void* head = pointer::offset(is_q ? q : k, batch_id * stride_batch, local_head * stride_head);
    ptr[j] = static_cast<uint4*>(head) + vec;
    const auto position = static_cast<const IndexType*>(positions)[batch_id];
    const auto* f = reinterpret_cast<const float4*>(freqs_cis + position * kRopeDim) + vec * 2;
    freq[j][0] = f[0];
    freq[j][1] = f[1];
  }
  PDLWaitPrimary<kUsePDL>();

  uint4 data[kVecItems];
#pragma unroll
  for (int j = 0; j < kVecItems; ++j) {
    if (ptr[j] != nullptr) data[j] = *ptr[j];
  }
#pragma unroll
  for (int j = 0; j < kVecItems; ++j) {
    if (ptr[j] == nullptr) continue;
    auto* pairs = reinterpret_cast<DType2*>(&data[j]);
    const float* f = reinterpret_cast<const float*>(&freq[j][0]);
#pragma unroll
    for (int p = 0; p < kPairsPerVec; ++p) {
      const float f_real = f[2 * p];
      const float f_imag = f[2 * p + 1];
      const auto [x_real, x_imag] = cast<fp32x2_t>(pairs[p]);
      fp32x2_t output;
      if constexpr (kInverse) {
        output = {
            x_real * f_real + x_imag * f_imag,
            x_imag * f_real - x_real * f_imag,
        };
      } else {
        output = {
            x_real * f_real - x_imag * f_imag,
            x_real * f_imag + x_imag * f_real,
        };
      }
      pairs[p] = cast<DType2>(output);
    }
    *ptr[j] = data[j];
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct FusedQKRopeKernel {
  // 4 kernel variants: {forward, inverse} x {int32, int64}
  static constexpr auto kernel_fwd_i32 = deepseek_rope_kernel<kUsePDL, false, int32_t>;
  static constexpr auto kernel_fwd_i64 = deepseek_rope_kernel<kUsePDL, false, int64_t>;
  static constexpr auto kernel_inv_i32 = deepseek_rope_kernel<kUsePDL, true, int32_t>;
  static constexpr auto kernel_inv_i64 = deepseek_rope_kernel<kUsePDL, true, int64_t>;
  template <int kItems>
  static constexpr auto vec_kernel(bool inverse, bool pos_i32) {
    return inverse ? (pos_i32 ? deepseek_rope_vec_kernel<kUsePDL, true, int32_t, kItems>
                              : deepseek_rope_vec_kernel<kUsePDL, true, int64_t, kItems>)
                   : (pos_i32 ? deepseek_rope_vec_kernel<kUsePDL, false, int32_t, kItems>
                              : deepseek_rope_vec_kernel<kUsePDL, false, int64_t, kItems>);
  }

  static void forward(
      const tvm::ffi::TensorView q,
      const tvm::ffi::Optional<tvm::ffi::TensorView> k,
      const tvm::ffi::TensorView freqs_cis,
      const tvm::ffi::TensorView positions,
      bool inverse) {
    run(q, k, freqs_cis, positions, inverse, /*vectorized=*/false);
  }

  static void forward_vec(
      const tvm::ffi::TensorView q,
      const tvm::ffi::Optional<tvm::ffi::TensorView> k,
      const tvm::ffi::TensorView freqs_cis,
      const tvm::ffi::TensorView positions,
      bool inverse) {
    run(q, k, freqs_cis, positions, inverse, /*vectorized=*/true);
  }

  static void
  run(const tvm::ffi::TensorView q,
      const tvm::ffi::Optional<tvm::ffi::TensorView> k,
      const tvm::ffi::TensorView freqs_cis,
      const tvm::ffi::TensorView positions,
      bool inverse,
      bool vectorized) {
    using namespace host;

    auto B = SymbolicSize{"batch_size"};
    auto Q = SymbolicSize{"num_q_heads"};
    auto K = SymbolicSize{"num_k_heads"};
    constexpr auto D = kRopeDim;
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, Q, D})  //
        .with_strides({-1, -1, 1})
        .with_dtype<DType>()
        .with_device(device_)
        .verify(q);
    if (k.has_value()) {
      TensorMatcher({B, K, D})  //
          .with_strides({-1, -1, 1})
          .with_dtype<DType>()
          .with_device(device_)
          .verify(k.value());
    } else {
      K.set_value(0);
    }
    TensorMatcher({-1, D})  //
        .with_dtype<float>()
        .with_device(device_)
        .verify(freqs_cis);

    auto pos_dtype = SymbolicDType{};
    TensorMatcher({B})  //
        .with_dtype<int32_t, int64_t>(pos_dtype)
        .with_device(device_)
        .verify(positions);
    const bool pos_i32 = pos_dtype.is_type<int32_t>();

    const auto batch_size = static_cast<uint32_t>(B.unwrap());
    if (batch_size == 0) return;

    const auto num_q_heads = static_cast<uint32_t>(Q.unwrap());
    const auto num_k_heads = static_cast<uint32_t>(K.unwrap());
    const auto num_total_heads = num_q_heads + num_k_heads;
    const auto total_warps = batch_size * num_total_heads;
    const auto num_blocks = div_ceil(total_warps, kNumWarps);

    const auto elem_size = static_cast<int64_t>(sizeof(DType));
    const auto params = FusedQKRopeParams{
        .q = q.data_ptr(),
        .k = k ? k.value().data_ptr() : nullptr,
        .freqs_cis = static_cast<const float*>(freqs_cis.data_ptr()),
        .positions = positions.data_ptr(),
        .q_stride_batch = q.stride(0) * elem_size,
        .k_stride_batch = k ? k.value().stride(0) * elem_size : 0,
        .q_stride_head = q.stride(1) * elem_size,
        .k_stride_head = k ? k.value().stride(1) * elem_size : 0,
        .num_q_heads = num_q_heads,
        .num_k_heads = num_k_heads,
        .batch_size = batch_size,
    };

    // The vector kernel moves 16-byte slices: every head slice must start 16-byte aligned.
    const auto aligned16 = [](int64_t v) { return v % 16 == 0; };
    const uint64_t total_vecs = static_cast<uint64_t>(batch_size) * num_total_heads * kVecsPerHead;
    const bool can_vec = vectorized && total_vecs >= kVecMinSlices && aligned16(reinterpret_cast<int64_t>(params.q)) &&
                         aligned16(params.q_stride_batch) && aligned16(params.q_stride_head) &&
                         (num_k_heads == 0 || (aligned16(reinterpret_cast<int64_t>(params.k)) &&
                                               aligned16(params.k_stride_batch) && aligned16(params.k_stride_head)));

    // dispatch: {inverse} x {pos_i32}
    using KernelType = decltype(kernel_fwd_i32);
    if (can_vec) {
      const int items = total_vecs >= kVecItemsThreshold ? 4 : 1;
      const KernelType kernel = items == 4 ? vec_kernel<4>(inverse, pos_i32) : vec_kernel<1>(inverse, pos_i32);
      const auto vec_blocks = static_cast<uint32_t>(div_ceil(total_vecs, uint64_t{kVecBlockSize} * items));
      LaunchKernel(vec_blocks, kVecBlockSize, device_.unwrap())  //
          .enable_pdl(kUsePDL)(kernel, params);
      return;
    }
    const KernelType kernel =
        inverse ? (pos_i32 ? kernel_inv_i32 : kernel_inv_i64) : (pos_i32 ? kernel_fwd_i32 : kernel_fwd_i64);
    LaunchKernel(num_blocks, kBlockSize, device_.unwrap())  //
        .enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
