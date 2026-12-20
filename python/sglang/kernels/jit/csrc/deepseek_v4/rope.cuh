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

// The JIT supplies SGL_CUDA_ARCH to both compiler passes. PTX 8.8 (CUDA 12.9)
// introduced 256-bit global loads/stores on SM100 and later.
#if defined(SGL_CUDA_ARCH) && SGL_CUDA_ARCH >= 1000 && !defined(USE_SAIL) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9))
constexpr bool kRopeHasVec256 = true;
#else
constexpr bool kRopeHasVec256 = false;
#endif

struct alignas(32) RopeVec256 {
  uint64_t a, b, c, d;
};

template <typename Vec>
__device__ __forceinline__ Vec load_rope_vec(const Vec* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  if constexpr (kRopeHasVec256 && sizeof(Vec) == 32) {
    Vec x;
    asm volatile("ld.global.v4.u64 {%0,%1,%2,%3}, [%4];"
                 : "=l"(x.a), "=l"(x.b), "=l"(x.c), "=l"(x.d)
                 : "l"(ptr)
                 : "memory");
    return x;
  }
#endif
  return *ptr;
}

template <typename Vec>
__device__ __forceinline__ void store_rope_vec(Vec* ptr, const Vec& x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  if constexpr (kRopeHasVec256 && sizeof(Vec) == 32) {
    asm volatile("st.global.v4.u64 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(ptr), "l"(x.a), "l"(x.b), "l"(x.c), "l"(x.d)
                 : "memory");
    return;
  }
#endif
  *ptr = x;
}

// Each thread keeps kVecItems independent slices in flight. Both widths
// perform the same fp32 rotation and bf16 conversion per complex pair.
constexpr uint32_t kVecBlockSize = 256;
template <typename Vec>
constexpr uint64_t kVecsPerHead = kRopeDim * sizeof(DType) / sizeof(Vec);
// Launches below this many 16-byte slices take one slice per thread, so they still fill the GPU.
constexpr uint64_t kVecItemsThreshold = 131072;
// Measured on SM107: 2-5% slower than the warp kernel at 6 and 24 tokens of 64 heads,
// faster from 96 tokens (49152 slices) up.
constexpr uint64_t kVecMinSlices = 49152;

template <bool kUsePDL, bool kInverse, typename IndexType, int kVecItems, typename Vec>
__global__
__launch_bounds__(kVecBlockSize) void deepseek_rope_vec_kernel(const __grid_constant__ FusedQKRopeParams param) {
  using namespace device;
  using DType2 = packed_t<DType>;
  constexpr int kPairsPerVec = sizeof(Vec) / sizeof(DType2);
  constexpr int kFreqVecs = kPairsPerVec / 2;

  const auto& [
    q, k, freqs_cis, positions, //
    q_stride_batch, k_stride_batch, q_stride_head, k_stride_head, //
    num_q_heads, num_k_heads, batch_size
  ] = param;

  const uint32_t num_total_heads = num_q_heads + num_k_heads;
  const uint64_t total = static_cast<uint64_t>(batch_size) * num_total_heads * kVecsPerHead<Vec>;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kVecBlockSize;
  const uint64_t first = static_cast<uint64_t>(blockIdx.x) * kVecBlockSize + threadIdx.x;

  Vec* ptr[kVecItems];
  float4 freq[kVecItems][kFreqVecs];
#pragma unroll
  for (int j = 0; j < kVecItems; ++j) {
    const uint64_t idx = first + j * stride;
    ptr[j] = nullptr;
    if (idx >= total) continue;
    const uint32_t vec = static_cast<uint32_t>(idx % kVecsPerHead<Vec>);
    const uint64_t slice = idx / kVecsPerHead<Vec>;
    const uint32_t head_id = static_cast<uint32_t>(slice % num_total_heads);
    const uint32_t batch_id = static_cast<uint32_t>(slice / num_total_heads);
    const bool is_q = head_id < num_q_heads;
    const uint32_t local_head = is_q ? head_id : head_id - num_q_heads;
    const int64_t stride_batch = is_q ? q_stride_batch : k_stride_batch;
    const int64_t stride_head = is_q ? q_stride_head : k_stride_head;
    void* head = pointer::offset(is_q ? q : k, batch_id * stride_batch, local_head * stride_head);
    ptr[j] = static_cast<Vec*>(head) + vec;
    const auto position = static_cast<const IndexType*>(positions)[batch_id];
    const auto* f = reinterpret_cast<const float4*>(freqs_cis + position * kRopeDim) + vec * kFreqVecs;
#pragma unroll
    for (int i = 0; i < kFreqVecs; ++i)
      freq[j][i] = f[i];
  }
  PDLWaitPrimary<kUsePDL>();

  Vec data[kVecItems];
#pragma unroll
  for (int j = 0; j < kVecItems; ++j) {
    if (ptr[j] != nullptr) data[j] = load_rope_vec(ptr[j]);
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
    store_rope_vec(ptr[j], data[j]);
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
  template <typename Vec, int kItems>
  static void launch_vec(const FusedQKRopeParams& params, DLDevice device, bool inverse, bool pos_i32) {
    const auto kernel = inverse ? (pos_i32 ? deepseek_rope_vec_kernel<kUsePDL, true, int32_t, kItems, Vec>
                                           : deepseek_rope_vec_kernel<kUsePDL, true, int64_t, kItems, Vec>)
                                : (pos_i32 ? deepseek_rope_vec_kernel<kUsePDL, false, int32_t, kItems, Vec>
                                           : deepseek_rope_vec_kernel<kUsePDL, false, int64_t, kItems, Vec>);
    const uint64_t heads = static_cast<uint64_t>(params.batch_size) * (params.num_q_heads + params.num_k_heads);
    const auto blocks = host::div_ceil(heads * kVecsPerHead<Vec>, uint64_t{kVecBlockSize} * kItems);
    host::LaunchKernel(static_cast<uint32_t>(blocks), kVecBlockSize, device).enable_pdl(kUsePDL)(kernel, params);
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

    // Each participating head's first byte must be aligned to the access width.
    const auto aligned = [&](int bytes) {
      const auto ok = [bytes](const void* p, int64_t batch, int64_t head) {
        return reinterpret_cast<uintptr_t>(p) % bytes == 0 && batch % bytes == 0 && head % bytes == 0;
      };
      return ok(params.q, params.q_stride_batch, params.q_stride_head) &&
             (!num_k_heads || ok(params.k, params.k_stride_batch, params.k_stride_head));
    };
    const uint64_t heads = static_cast<uint64_t>(batch_size) * num_total_heads;
    const uint64_t total_vecs = heads * kVecsPerHead<uint4>;

    // dispatch: {inverse} x {pos_i32}
    using KernelType = decltype(kernel_fwd_i32);
    if (vectorized && total_vecs >= kVecMinSlices && aligned(16)) {
      const auto device = device_.unwrap();
      if constexpr (kRopeHasVec256) {
        // SM107 sweep at 64 Q heads with or without K: ILP 1 wins at
        // 768 tokens, ILP 2 at 1008. Keep smaller launches on uint4.
        if (heads >= 768 * 64 && aligned(32)) {
          if (heads >= 1008 * 64) return launch_vec<RopeVec256, 2>(params, device, inverse, pos_i32);
          return launch_vec<RopeVec256, 1>(params, device, inverse, pos_i32);
        }
      }
      if (total_vecs >= kVecItemsThreshold) return launch_vec<uint4, 4>(params, device, inverse, pos_i32);
      return launch_vec<uint4, 1>(params, device, inverse, pos_i32);
    }
    const KernelType kernel =
        inverse ? (pos_i32 ? kernel_inv_i32 : kernel_inv_i64) : (pos_i32 ? kernel_fwd_i32 : kernel_fwd_i64);
    LaunchKernel(num_blocks, kBlockSize, device_.unwrap())  //
        .enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
