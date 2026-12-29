#pragma once

#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize/DType/Device
#include <sgl_kernel/utils.h>   // For CHECK_HOST, div_ceil, pointer::offset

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

// idx_v / idx_v_cache may be dummies (== idx_k / idx_k_cache) when the layer
// has no index value; has_index_v=false sets num_total_heads=2*hkv+1 so the
// index-V branch is never taken.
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
    int32_t num_kv_heads,
    bool has_index_v) {
  using namespace host;
  using Trait = StoreTrait<kHeadBytes, kCastFp8, kUsePDL>;
  constexpr int64_t kInputAlign = alignof(typename Trait::vec_t);
  constexpr int64_t kCacheAlign = kCastFp8 ? 8 : kInputAlign;

  CHECK_HOST(num_kv_heads > 0) << num_kv_heads;

  auto B = SymbolicSize{"batch"};
  auto Mrow = SymbolicSize{"main_row"};  // num_kv_heads * head_dim
  auto Drow = SymbolicSize{"idx_row"};   // head_dim
  auto MainSlots = SymbolicSize{"main_slots"};
  auto IdxSlots = SymbolicSize{"idx_slots"};
  auto dtype = SymbolicDType{};
  auto cache_dtype = SymbolicDType{};
  auto indice_dtype = SymbolicDType{};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();

  // Separate matchers keep outer row strides independent across k/v and caches.
  for (const auto& t : {k, v}) {
    TensorMatcher({B, Mrow})  //
        .with_strides({-1, 1})
        .with_dtype(dtype)
        .with_device(device)
        .ensure_alignment(kInputAlign)
        .verify(t);
  }
  for (const auto& t : {k_cache, v_cache}) {
    TensorMatcher({MainSlots, Mrow})  //
        .with_strides({-1, 1})
        .with_dtype(cache_dtype)
        .with_device(device)
        .ensure_alignment(kCacheAlign)
        .verify(t);
  }
  for (const auto& t : {idx_k, idx_v}) {
    TensorMatcher({B, Drow})  //
        .with_strides({-1, 1})
        .with_dtype(dtype)
        .with_device(device)
        .ensure_alignment(kInputAlign)
        .verify(t);
  }
  for (const auto& t : {idx_k_cache, idx_v_cache}) {
    TensorMatcher({IdxSlots, Drow})  //
        .with_strides({-1, 1})
        .with_dtype(cache_dtype)
        .with_device(device)
        .ensure_alignment(kCacheAlign)
        .verify(t);
  }
  TensorMatcher({B})  //
      .with_dtype<int32_t, int64_t>(indice_dtype)
      .with_device(device)
      .verify(indices);

  const int64_t dsize = dtype_bytes(dtype.unwrap());
  const int64_t csize = dtype_bytes(cache_dtype.unwrap());
  const auto drow = Drow.unwrap();
  const auto mrow = Mrow.unwrap();
  if constexpr (kCastFp8) {
    CHECK_HOST(dtype.is_type<bf16_t>() && cache_dtype.is_type<fp8_e4m3_t>());
  } else {
    CHECK_HOST(dtype.unwrap() == cache_dtype.unwrap());
  }
  CHECK_HOST(kHeadBytes == drow * csize) << kHeadBytes << ' ' << drow * csize;
  CHECK_HOST(mrow == num_kv_heads * drow) << mrow << ' ' << num_kv_heads << ' ' << drow;

  const auto batch_size = B.unwrap();
  if (batch_size == 0) return;

  CHECK_HOST(MainSlots.unwrap() > 0 && IdxSlots.unwrap() > 0);

  constexpr uint32_t kBlockSize = 256u;
  const auto heads_per_token = 2 * num_kv_heads + 1 + (has_index_v ? 1 : 0);
  const auto total_jobs = batch_size * heads_per_token;
  const auto num_blocks = div_ceil(total_jobs * Trait::kWorkerSize, kBlockSize);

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
      .total_jobs = static_cast<uint32_t>(total_jobs),
  };

  const auto kernel = indice_dtype.is_type<int32_t>()  //
                          ? store_kv_index_kernel<Trait, int32_t>
                          : store_kv_index_kernel<Trait, int64_t>;
  LaunchKernel(static_cast<uint32_t>(num_blocks), kBlockSize, device.unwrap())  //
      .enable_pdl(kUsePDL)(kernel, params);
}

}  // namespace sglang
