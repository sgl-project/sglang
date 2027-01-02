#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize/DType/Device
#include <sgl_kernel/utils.h>   // For RuntimeCheck, div_ceil, pointer::offset

#include <sgl_kernel/math.cuh>   // For fast_mod_div_u32_t
#include <sgl_kernel/utils.cuh>  // For LaunchKernel, SGL_DEVICE, PDL helpers
#include <sgl_kernel/vec.cuh>    // For AlignedVector

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

struct StoreKVIndexParams {
  const void* __restrict__ input_ptrs[4];
  void* __restrict__ cache_ptrs[4];
  const void* __restrict__ indices;
  int64_t input_stride_bytes[4];  // k stride, v stride, idx_k stride, idx_v stride
  int64_t cache_stride_bytes[4];  // k stride, v stride, idx_k stride, idx_v stride
  uint32_t num_k_heads;
  uint32_t num_total_heads;  // 2 * num_k_heads + 1 + has_index_v
  uint32_t total_jobs;       // batch_size * heads_per_token
};

// kHeadBytes is the cache head size; with kCastFp8 the input head is bf16 (2x).
template <int64_t kHeadBytes, bool kCastFp8, bool kUsePDL>
struct StoreTrait {
  static_assert(kHeadBytes % 16 == 0, "head bytes must be a multiple of 16 (128-bit vector)");
  using vec_t = device::AlignedVector<uint32_t, 4>;  // 16 bytes / thread
  static constexpr int64_t kInHeadBytes = kCastFp8 ? 2 * kHeadBytes : kHeadBytes;
  static constexpr uint32_t kWorkerSize = kInHeadBytes / 16;  // threads per head

  template <typename T>
  SGL_DEVICE static void forward(const StoreKVIndexParams& params) {
    using namespace device;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t work_id = tid / kWorkerSize;  // which (token, head) job
    const uint32_t lane = tid % kWorkerSize;     // which 16-byte chunk of the head
    if (work_id >= params.total_jobs) return;

    const uint32_t num_total_heads = params.num_total_heads;
    const uint32_t token_id = work_id / num_total_heads;
    const uint32_t slot_id = work_id % num_total_heads;
    const uint32_t num_k_heads = params.num_k_heads;

    const auto loc = static_cast<const T*>(params.indices)[token_id];
    uint32_t head_id, which;
    if (slot_id < num_k_heads) {
      head_id = slot_id;
      which = 0;  // K
    } else if (slot_id < 2 * num_k_heads) {
      head_id = slot_id - num_k_heads;
      which = 1;  // V
    } else if (slot_id == 2 * num_k_heads) {
      head_id = 0;
      which = 2;  // idx K
    } else {
      head_id = 0;
      which = 3;  // idx V
    }
    const auto cache_ptr = static_cast<char*>(params.cache_ptrs[which]);
    const auto input_ptr = static_cast<const char*>(params.input_ptrs[which]);
    const auto cache_stride = params.cache_stride_bytes[which];
    const auto input_stride = params.input_stride_bytes[which];
    const auto src = pointer::offset(input_ptr, token_id * input_stride, head_id * kInHeadBytes);
    const auto dst = pointer::offset(cache_ptr, loc * cache_stride, head_id * kHeadBytes);
    PDLWaitPrimary<kUsePDL>();
    vec_t chunk;
    chunk.load(src, lane);
    if constexpr (kCastFp8) {
#ifdef USE_ROCM
      static_assert(!kCastFp8, "the bf16 -> fp8 cast store is CUDA-only");
#else
      uint2 packed;
      auto* out = reinterpret_cast<__nv_fp8x2_storage_t*>(&packed);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out[i] = __nv_cvt_bfloat16raw2_to_fp8x2(
            *reinterpret_cast<const __nv_bfloat162_raw*>(&chunk[i]), __NV_SATFINITE, __NV_E4M3);
      }
      reinterpret_cast<uint2*>(dst)[lane] = packed;
#endif
    } else {
      chunk.store(dst, lane);
    }
    PDLTriggerSecondary<kUsePDL>();
  }
};

template <typename Trait, typename T>
__global__ void store_kv_index_kernel(const __grid_constant__ StoreKVIndexParams params) {
  Trait::template forward<T>(params);
}

#if SGL_ARCH_BLACKWELL_OR_GREATER
struct StoreKVIndexV256Params {
  const void* __restrict__ input_ptrs[4];
  void* __restrict__ cache_ptrs[4];
  const void* __restrict__ indices;
  int64_t input_stride_bytes[4];
  int64_t cache_stride_bytes[4];
  uint32_t num_k_heads;
  device::math::fast_mod_div_u32_t total_heads_div{1u};
  uint32_t total_jobs;
};

// Blackwell 256-bit vectorized path: loads 32B via AlignedVector<uint64_t, 4> (LDG.E.256),
// stores 32B (STG.E.256) or 16B FP8 (STG.E.128), and replaces work_id / num_total_heads
// with fast_mod_div_u32_t.
template <int64_t kHeadBytes, bool kCastFp8, bool kUsePDL, typename IdxT>
__global__ void __launch_bounds__(256)
    store_kv_index_v256_kernel(const __grid_constant__ StoreKVIndexV256Params params) {
  using namespace device;
  constexpr int64_t kInHeadBytes = kCastFp8 ? 2 * kHeadBytes : kHeadBytes;
  static_assert(kInHeadBytes % 32 == 0, "v256 path requires 32-byte multiple input head size");
  constexpr uint32_t kWorkerSize = static_cast<uint32_t>(kInHeadBytes / 32);
  using Vec256 = AlignedVector<uint64_t, 4>;

  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t work_id = tid / kWorkerSize;
  const uint32_t lane = tid % kWorkerSize;
  if (work_id >= params.total_jobs) return;

  const uint32_t token_id = work_id / params.total_heads_div;
  const uint32_t slot_id = work_id - token_id * static_cast<uint32_t>(params.total_heads_div);
  const uint32_t num_k_heads = params.num_k_heads;

  uint32_t head_id, which;
  if (slot_id < num_k_heads) {
    head_id = slot_id;
    which = 0;
  } else if (slot_id < 2u * num_k_heads) {
    head_id = slot_id - num_k_heads;
    which = 1;
  } else if (slot_id == 2u * num_k_heads) {
    head_id = 0;
    which = 2;
  } else {
    head_id = 0;
    which = 3;
  }

  PDLWaitPrimary<kUsePDL>();
  const auto loc = static_cast<int64_t>(__ldg(static_cast<const IdxT*>(params.indices) + token_id));
  const auto src = assume_global(
      pointer::offset(
          static_cast<const char*>(params.input_ptrs[which]),
          static_cast<int64_t>(token_id) * params.input_stride_bytes[which],
          static_cast<int64_t>(head_id) * kInHeadBytes));
  const auto dst = assume_global(
      pointer::offset(
          static_cast<char*>(params.cache_ptrs[which]),
          loc * params.cache_stride_bytes[which],
          static_cast<int64_t>(head_id) * kHeadBytes));

  Vec256 chunk;
  chunk.load(src, lane);
  if constexpr (kCastFp8) {
    AlignedVector<uint64_t, 2> out_raw;
    auto* out = reinterpret_cast<uint16_t*>(&out_raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint64_t w = chunk[i];
      const uint32_t lo32 = static_cast<uint32_t>(w);
      const uint32_t hi32 = static_cast<uint32_t>(w >> 32);
      __nv_bfloat162_raw r0, r1;
      __builtin_memcpy(&r0, &lo32, 4);
      __builtin_memcpy(&r1, &hi32, 4);
      out[2 * i] = __nv_cvt_bfloat16raw2_to_fp8x2(r0, __NV_SATFINITE, __NV_E4M3);
      out[2 * i + 1] = __nv_cvt_bfloat16raw2_to_fp8x2(r1, __NV_SATFINITE, __NV_E4M3);
    }
    out_raw.store(dst, lane);
  } else {
    chunk.store(dst, lane);
  }
  PDLTriggerSecondary<kUsePDL>();
}
#endif

// idx_v / idx_v_cache may be dummies (== idx_k / idx_k_cache) when the layer
// has no index value; the caller signals "no V" via heads_per_token == 2*hkv+1
// so the index-V branch is never taken.
template <int64_t kHeadBytes, bool kCastFp8, bool kUsePDL>
void store_kv_index(
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView v,
    tvm::ffi::TensorView k_cache,
    tvm::ffi::TensorView v_cache,
    tvm::ffi::TensorView idx_k,
    tvm::ffi::TensorView idx_k_cache,
    tvm::ffi::TensorView idx_v,
    tvm::ffi::TensorView idx_v_cache,
    tvm::ffi::TensorView indices,
    int64_t num_kv_heads,
    int64_t heads_per_token) {
  using namespace host;
  auto B = SymbolicSize{"batch"};
  auto Mrow = SymbolicSize{"main_row"};  // num_kv_heads * head_dim
  auto Drow = SymbolicSize{"idx_row"};   // head_dim
  auto dtype = SymbolicDType{};
  auto cache_dtype = SymbolicDType{};
  auto indice_dtype = SymbolicDType{};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();

  // All cache/source tensors share the same store dtype (fast-path precondition).
  TensorMatcher({B, Mrow})  //
      .with_strides({-1, 1})
      .with_dtype(dtype)
      .with_device(device)
      .verify(k)
      .verify(v);
  TensorMatcher({-1, Mrow})  //
      .with_strides({-1, 1})
      .with_dtype(cache_dtype)
      .with_device(device)
      .verify(k_cache)
      .verify(v_cache);
  TensorMatcher({B, Drow})  //
      .with_strides({-1, 1})
      .with_dtype(dtype)
      .with_device(device)
      .verify(idx_k)
      .verify(idx_v);
  TensorMatcher({-1, Drow})  //
      .with_strides({-1, 1})
      .with_dtype(cache_dtype)
      .with_device(device)
      .verify(idx_k_cache)
      .verify(idx_v_cache);
  TensorMatcher({B})  //
      .with_dtype<int32_t, int64_t>(indice_dtype)
      .with_device(device)
      .verify(indices);

  const int64_t dsize = dtype_bytes(dtype.unwrap());
  const int64_t csize = dtype_bytes(cache_dtype.unwrap());
  if constexpr (kCastFp8) {
    RuntimeCheck(dtype.is_type<bf16_t>() && cache_dtype.is_type<fp8_e4m3_t>());
  } else {
    RuntimeCheck(dtype.unwrap() == cache_dtype.unwrap());
  }
  RuntimeCheck(kHeadBytes == Drow.unwrap() * csize);
  RuntimeCheck(Mrow.unwrap() == num_kv_heads * Drow.unwrap());

  const auto params = StoreKVIndexParams{
      .input_ptrs = {k.data_ptr(), v.data_ptr(), idx_k.data_ptr(), idx_v.data_ptr()},
      .cache_ptrs = {k_cache.data_ptr(), v_cache.data_ptr(), idx_k_cache.data_ptr(), idx_v_cache.data_ptr()},
      .indices = indices.data_ptr(),
      .input_stride_bytes =
          {
              k.stride(0) * dsize,
              v.stride(0) * dsize,
              idx_k.stride(0) * dsize,
              idx_v.stride(0) * dsize,
          },
      .cache_stride_bytes =
          {
              k_cache.stride(0) * csize,
              v_cache.stride(0) * csize,
              idx_k_cache.stride(0) * csize,
              idx_v_cache.stride(0) * csize,
          },
      .num_k_heads = static_cast<uint32_t>(num_kv_heads),
      .num_total_heads = static_cast<uint32_t>(heads_per_token),
      .total_jobs = static_cast<uint32_t>(B.unwrap() * heads_per_token),
  };
  if (params.total_jobs == 0) return;

  using Trait = StoreTrait<kHeadBytes, kCastFp8, kUsePDL>;
  constexpr uint32_t kBlockSize = 256u;

#if SGL_ARCH_BLACKWELL_OR_GREATER
  if constexpr (Trait::kInHeadBytes % 32 == 0) {
    constexpr uintptr_t kOutAlign = kCastFp8 ? 16u : 32u;
    const int num_active = (heads_per_token > 2 * num_kv_heads + 1) ? 4 : 3;
    bool aligned_v256 = (params.total_jobs >= 8192u) && (params.total_jobs < (1u << 31)) && (heads_per_token >= 1);
    for (int i = 0; aligned_v256 && i < num_active; ++i) {
      if ((reinterpret_cast<uintptr_t>(params.input_ptrs[i]) % 32u != 0u) || (params.input_stride_bytes[i] % 32 != 0) ||
          (reinterpret_cast<uintptr_t>(params.cache_ptrs[i]) % kOutAlign != 0u) ||
          (params.cache_stride_bytes[i] % static_cast<int64_t>(kOutAlign) != 0)) {
        aligned_v256 = false;
      }
    }
    if (aligned_v256) {
      StoreKVIndexV256Params v256_params{};
      for (int i = 0; i < 4; ++i) {
        v256_params.input_ptrs[i] = params.input_ptrs[i];
        v256_params.cache_ptrs[i] = params.cache_ptrs[i];
        v256_params.input_stride_bytes[i] = params.input_stride_bytes[i];
        v256_params.cache_stride_bytes[i] = params.cache_stride_bytes[i];
      }
      v256_params.indices = params.indices;
      v256_params.num_k_heads = params.num_k_heads;
      v256_params.total_heads_div = device::math::fast_mod_div_u32_t(params.num_total_heads);
      v256_params.total_jobs = params.total_jobs;
      constexpr uint32_t kWorkerV256 = static_cast<uint32_t>(Trait::kInHeadBytes / 32);
      const uint32_t blocks_v256 = div_ceil(params.total_jobs * kWorkerV256, kBlockSize);
      const auto kernel_v256 = indice_dtype.is_type<int32_t>()
                                   ? store_kv_index_v256_kernel<kHeadBytes, kCastFp8, kUsePDL, int32_t>
                                   : store_kv_index_v256_kernel<kHeadBytes, kCastFp8, kUsePDL, int64_t>;
      LaunchKernel(blocks_v256, kBlockSize, device.unwrap()).enable_pdl(kUsePDL)(kernel_v256, v256_params);
      return;
    }
  }
#endif

  const uint32_t num_blocks = div_ceil(params.total_jobs * Trait::kWorkerSize, kBlockSize);
  const auto kernel = indice_dtype.is_type<int32_t>()  //
                          ? store_kv_index_kernel<Trait, int32_t>
                          : store_kv_index_kernel<Trait, int64_t>;
  LaunchKernel(num_blocks, kBlockSize, device.unwrap())  //
      .enable_pdl(kUsePDL)(kernel, params);
}

}  // namespace sglang
