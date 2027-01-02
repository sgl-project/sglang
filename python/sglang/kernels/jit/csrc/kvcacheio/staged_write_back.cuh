#pragma once

#include "hicache.cuh"
#include "relayout.cuh"
#include <atomic>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <vector>

namespace sglang {

#if !defined(USE_ROCM) && defined(CUDA_VERSION) && CUDA_VERSION >= 12080
// CUDA 13.0 removed failIdx from cudaMemcpyBatchAsync. Dispatch by the runtime
// version of the libcudart that exports the dlsym'd symbol, not compile-time CUDA_VERSION.
using CudaMemcpyBatchAsyncFnV13 = cudaError_t (*)(
    void* const*, const void* const*, const size_t*, size_t, cudaMemcpyAttributes*, size_t*, size_t, cudaStream_t);
using CudaMemcpyBatchAsyncFnV12 =
    cudaError_t (*)(void**, void**, size_t*, size_t, cudaMemcpyAttributes*, size_t*, size_t, size_t*, cudaStream_t);

struct CudaMemcpyBatchAsyncEntry {
  void* symbol = nullptr;
  int runtime_version = 0;
};

inline auto get_cuda_memcpy_batch_async() -> CudaMemcpyBatchAsyncEntry {
  static const auto entry = []() -> CudaMemcpyBatchAsyncEntry {
    void* symbol = dlsym(RTLD_DEFAULT, "cudaMemcpyBatchAsync");
    Dl_info info{};
    if (symbol == nullptr || dladdr(symbol, &info) == 0 || info.dli_fname == nullptr) {
      return {};
    }

    // The JIT module may link a different libcudart. Query the DSO that owns the copy symbol.
    void* handle = dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
    if (handle == nullptr) {
      return {};
    }
    void* version_symbol = dlsym(handle, "cudaRuntimeGetVersion");
    Dl_info version_info{};
    CudaMemcpyBatchAsyncEntry result;
    if (version_symbol != nullptr && dladdr(version_symbol, &version_info) != 0 &&
        version_info.dli_fbase == info.dli_fbase) {
      auto get_version = reinterpret_cast<decltype(&cudaRuntimeGetVersion)>(version_symbol);
      if (get_version(&result.runtime_version) == cudaSuccess) {
        result.symbol = symbol;
      }
    }
    dlclose(handle);
    return result;
  }();
  return entry;
}

inline auto call_cuda_memcpy_batch_async(
    const CudaMemcpyBatchAsyncEntry& entry,
    void** dsts,
    void** srcs,
    size_t* sizes,
    size_t count,
    cudaMemcpyAttributes* attrs,
    size_t* attrs_idxs,
    size_t num_attrs,
    cudaStream_t stream) -> cudaError_t {
  if (entry.runtime_version >= 13000) {
    auto fn = reinterpret_cast<CudaMemcpyBatchAsyncFnV13>(entry.symbol);
    return fn(dsts, srcs, sizes, count, attrs, attrs_idxs, num_attrs, stream);
  }
  auto fn = reinterpret_cast<CudaMemcpyBatchAsyncFnV12>(entry.symbol);
  size_t fail_idx = std::numeric_limits<size_t>::max();
  return fn(dsts, srcs, sizes, count, attrs, attrs_idxs, num_attrs, &fail_idx, stream);
}
#endif

#if defined(USE_ROCM) && defined(HIP_VERSION) && HIP_VERSION >= 70100000
using HipMemcpyBatchAsyncFn = decltype(&hipMemcpyBatchAsync);

inline auto get_hip_memcpy_batch_async() -> HipMemcpyBatchAsyncFn {
  static HipMemcpyBatchAsyncFn hip_memcpy_batch_async = []() {
    void* symbol = dlsym(RTLD_DEFAULT, "hipMemcpyBatchAsync");
    return reinterpret_cast<HipMemcpyBatchAsyncFn>(symbol);
  }();
  return hip_memcpy_batch_async;
}
#endif

// Calls f(first_page, num_pages) once per run of pages whose destination slots are
// contiguous, so each run is one copy instead of one copy per page.
template <typename F>
inline void for_each_contiguous_page_run(const int64_t* dst, int64_t num_pages, int64_t page_size, F&& f) {
  for (int64_t begin = 0, page = 1; page <= num_pages; ++page)
    if (page == num_pages || dst[page * page_size] != dst[(page - 1) * page_size] + page_size)
      f(begin, page - begin), begin = page;
}

inline void copy_page_first_pages_fallback(
    const std::vector<tvm::ffi::TensorView>& src_ptrs,
    std::vector<tvm::ffi::TensorView> dst_ptrs,
    const int64_t* dst_indices_ptr,
    int64_t num_pages,
    int64_t page_size,
    cudaStream_t stream) {
  using namespace host;

  RuntimeCheck(src_ptrs.size() == dst_ptrs.size(), "Source and destination tensors must have the same count");
  for (const auto tensor_id : irange(src_ptrs.size())) {
    RuntimeCheck(
        src_ptrs[tensor_id].dtype() == dst_ptrs[tensor_id].dtype(),
        "Source and destination tensors must have the same dtype");
    const int64_t elem_size = host::dtype_bytes(src_ptrs[tensor_id].dtype());
    const int64_t src_stride0 = src_ptrs[tensor_id].stride(0);
    const int64_t dst_stride0 = dst_ptrs[tensor_id].stride(0);
    const size_t src_page_bytes = static_cast<size_t>(page_size * src_stride0 * elem_size);
    const size_t dst_page_bytes = static_cast<size_t>(page_size * dst_stride0 * elem_size);
    RuntimeCheck(src_page_bytes == dst_page_bytes, "Source and destination page spans must match");
    for_each_contiguous_page_run(dst_indices_ptr, num_pages, page_size, [&](int64_t page_offset, int64_t run_pages) {
      const char* src_ptr = static_cast<const char*>(src_ptrs[tensor_id].data_ptr()) +
                            static_cast<size_t>(page_offset * page_size * src_stride0 * elem_size);
      char* dst_ptr = static_cast<char*>(dst_ptrs[tensor_id].data_ptr()) +
                      static_cast<size_t>(dst_indices_ptr[page_offset * page_size] * dst_stride0 * elem_size);
      RuntimeDeviceCheck(cudaMemcpyAsync(
          dst_ptr, src_ptr, src_page_bytes * static_cast<size_t>(run_pages), cudaMemcpyDeviceToHost, stream));
    });
  }
}

inline bool try_copy_page_first_pages_batch(
    const std::vector<tvm::ffi::TensorView>& src_ptrs,
    std::vector<tvm::ffi::TensorView> dst_ptrs,
    const int64_t* dst_indices_ptr,
    int64_t num_pages,
    int64_t page_size,
    int device_id,
    cudaStream_t stream) {
#if defined(USE_ROCM) && defined(HIP_VERSION) && HIP_VERSION >= 70100000
  host::RuntimeCheck(src_ptrs.size() == dst_ptrs.size(), "Source and destination tensors must have the same count");
  auto copy_fn = get_hip_memcpy_batch_async();
  if (copy_fn == nullptr) {
    return false;
  }
  thread_local std::vector<void*> batch_srcs;
  thread_local std::vector<void*> batch_dsts;
  thread_local std::vector<size_t> batch_sizes;

  const size_t num_copies = static_cast<size_t>(src_ptrs.size()) * static_cast<size_t>(num_pages);
  batch_srcs.clear();
  batch_dsts.clear();
  batch_sizes.clear();
  batch_srcs.reserve(num_copies);
  batch_dsts.reserve(num_copies);
  batch_sizes.reserve(num_copies);

  for (const auto tensor_id : host::irange(src_ptrs.size())) {
    host::RuntimeCheck(
        src_ptrs[tensor_id].dtype() == dst_ptrs[tensor_id].dtype(),
        "Source and destination tensors must have the same dtype");
    const int64_t elem_size = host::dtype_bytes(src_ptrs[tensor_id].dtype());
    const int64_t src_stride0 = src_ptrs[tensor_id].stride(0);
    const int64_t dst_stride0 = dst_ptrs[tensor_id].stride(0);
    const size_t src_page_bytes = static_cast<size_t>(page_size * src_stride0 * elem_size);
    const size_t dst_page_bytes = static_cast<size_t>(page_size * dst_stride0 * elem_size);
    host::RuntimeCheck(src_page_bytes == dst_page_bytes, "Source and destination page spans must match");
    for_each_contiguous_page_run(dst_indices_ptr, num_pages, page_size, [&](int64_t page_offset, int64_t run_pages) {
      char* src_ptr = static_cast<char*>(src_ptrs[tensor_id].data_ptr()) +
                      static_cast<size_t>(page_offset * page_size * src_stride0 * elem_size);
      char* dst_ptr = static_cast<char*>(dst_ptrs[tensor_id].data_ptr()) +
                      static_cast<size_t>(dst_indices_ptr[page_offset * page_size] * dst_stride0 * elem_size);
      batch_srcs.push_back(src_ptr);
      batch_dsts.push_back(dst_ptr);
      batch_sizes.push_back(src_page_bytes * static_cast<size_t>(run_pages));
    });
  }

  hipMemcpyAttributes attrs{};
  attrs.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  size_t attrs_idx = 0;
  size_t fail_idx = std::numeric_limits<size_t>::max();
  const hipError_t err = copy_fn(
      batch_dsts.data(),
      batch_srcs.data(),
      batch_sizes.data(),
      batch_sizes.size(),
      &attrs,
      &attrs_idx,
      1,
      &fail_idx,
      stream);
  if (err == hipErrorNotSupported && fail_idx == std::numeric_limits<size_t>::max()) {
    (void)hipGetLastError();
    return false;
  }
  host::RuntimeCheck(
      err == hipSuccess, "hipMemcpyBatchAsync failed. failIdx=", fail_idx, " error=", hipGetErrorString(err));
  return true;
#elif defined(USE_ROCM) || !defined(CUDA_VERSION) || (CUDA_VERSION < 12080)
  return false;
#else
  // Skip batch memcpy permanently once the runtime or driver reports it is
  // unimplemented (e.g. PPU/SAIL SDK 2.1.0 returns hggcErrorNotImplemented).
  // cudaErrorNotSupported / cudaErrorInvalidValue stay per-call fallbacks.
  static std::atomic<bool> batch_copy_unavailable{false};
  if (batch_copy_unavailable.load(std::memory_order_relaxed)) {
    return false;
  }

  host::RuntimeCheck(src_ptrs.size() == dst_ptrs.size(), "Source and destination tensors must have the same count");
  // cudaMemcpyBatchAsync forbids the legacy default stream. Use cudaMemcpyAsync on the same stream instead.
  if (stream == nullptr || stream == cudaStreamLegacy) {
    return false;
  }
  constexpr size_t kLargeCopyThresholdBytes = 128 * 1024;
  thread_local std::vector<void*> batch_srcs;
  thread_local std::vector<void*> batch_dsts;
  thread_local std::vector<size_t> batch_sizes;

  int driver_version = 0;
  cudaError_t driver_version_err = cudaDriverGetVersion(&driver_version);
  if (driver_version_err != cudaSuccess || driver_version < 12080) {
    return false;
  }

  const auto copy_fn = get_cuda_memcpy_batch_async();
  if (copy_fn.symbol == nullptr || copy_fn.runtime_version < 12080) {
    return false;
  }

  const size_t num_copies = static_cast<size_t>(src_ptrs.size()) * static_cast<size_t>(num_pages);
  batch_srcs.clear();
  batch_dsts.clear();
  batch_sizes.clear();
  batch_srcs.reserve(num_copies);
  batch_dsts.reserve(num_copies);
  batch_sizes.reserve(num_copies);

  size_t first_page_bytes = 0;
  for (const auto tensor_id : host::irange(src_ptrs.size())) {
    host::RuntimeCheck(
        src_ptrs[tensor_id].dtype() == dst_ptrs[tensor_id].dtype(),
        "Source and destination tensors must have the same dtype");
    const int64_t elem_size = host::dtype_bytes(src_ptrs[tensor_id].dtype());
    const int64_t src_stride0 = src_ptrs[tensor_id].stride(0);
    const int64_t dst_stride0 = dst_ptrs[tensor_id].stride(0);
    const size_t src_page_bytes = static_cast<size_t>(page_size * src_stride0 * elem_size);
    const size_t dst_page_bytes = static_cast<size_t>(page_size * dst_stride0 * elem_size);
    host::RuntimeCheck(src_page_bytes == dst_page_bytes, "Source and destination page spans must match");
    if (tensor_id == 0) {
      first_page_bytes = src_page_bytes;
    }
    for_each_contiguous_page_run(dst_indices_ptr, num_pages, page_size, [&](int64_t page_offset, int64_t run_pages) {
      char* src_ptr = static_cast<char*>(src_ptrs[tensor_id].data_ptr()) +
                      static_cast<size_t>(page_offset * page_size * src_stride0 * elem_size);
      char* dst_ptr = static_cast<char*>(dst_ptrs[tensor_id].data_ptr()) +
                      static_cast<size_t>(dst_indices_ptr[page_offset * page_size] * dst_stride0 * elem_size);
      batch_srcs.push_back(src_ptr);
      batch_dsts.push_back(dst_ptr);
      batch_sizes.push_back(src_page_bytes * static_cast<size_t>(run_pages));
    });
  }
  if (first_page_bytes < kLargeCopyThresholdBytes) {
    return false;
  }

  size_t attrs_idx = 0;
  cudaMemcpyAttributes attrs{};
  attrs.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
  attrs.srcLocHint.type = cudaMemLocationTypeDevice;
  attrs.srcLocHint.id = device_id;
  attrs.dstLocHint.type = cudaMemLocationTypeHost;
  attrs.dstLocHint.id = 0;
  attrs.flags = 0;

  cudaError_t err = call_cuda_memcpy_batch_async(
      copy_fn,
      batch_dsts.data(),
      batch_srcs.data(),
      batch_sizes.data(),
      batch_sizes.size(),
      &attrs,
      &attrs_idx,
      1,
      stream);
  if (err != cudaSuccess) {
    const char* err_name = cudaGetErrorName(err);
    const bool runtime_unimplemented =
        err == cudaErrorCallRequiresNewerDriver ||
        (err_name != nullptr && std::strcmp(err_name, "hggcErrorNotImplemented") == 0);
    if (runtime_unimplemented) {
      batch_copy_unavailable.store(true, std::memory_order_relaxed);
    }
    if (runtime_unimplemented || err == cudaErrorNotSupported || err == cudaErrorInvalidValue) {
      (void)cudaGetLastError();
      return false;
    }
    host::RuntimeCheck(false, "cudaMemcpyBatchAsync failed. error=", cudaGetErrorString(err));
  }
  return true;
#endif
}

template <int64_t kElementSize, uint32_t kUnroll, uint32_t kBlockQuota, uint32_t kBlockSize>
struct HiCacheStagedWriteBackKernel {
 private:
  template <bool kIsMLA>
  static void run_staged_impl(
      const tvm::ffi::TensorView k_cache_dst,
      const tvm::ffi::TensorView v_cache_dst,
      const tvm::ffi::TensorView dst_indices_cpu,
      const tvm::ffi::TensorView staging_k,
      const tvm::ffi::TensorView staging_v,
      const tvm::ffi::TensorView page_indices_src,
      const tvm::ffi::TensorView k_ptr_src,
      const tvm::ffi::TensorView v_ptr_src,
      const int64_t page_size) {
    using namespace host;

    auto T = SymbolicSize{"num_tokens"};
    auto N = SymbolicSize{"num_layers"};
    auto D = SymbolicSize{"element_dim"};
    auto P = SymbolicSize{"num_pages"};
    auto cache_dtype = SymbolicDType{};
    auto indices_dtype = SymbolicDType{};
    auto dst_indices_dtype = SymbolicDType{};
    auto device_ = SymbolicDevice{};

    TensorMatcher({T, N, D})  //
        .with_dtype(cache_dtype)
        .with_device<kDLGPU>(device_)
        .verify(staging_k);
    if constexpr (!kIsMLA) {
      TensorMatcher({T, N, D})  //
          .with_dtype(cache_dtype)
          .with_device<kDLGPU>(device_)
          .verify(staging_v);
    }
    TensorMatcher({-1, N, D})  //
        .with_dtype(cache_dtype)
        .with_device<kDLCPU, kDLGPUHost>()
        .verify(k_cache_dst);
    if constexpr (!kIsMLA) {
      TensorMatcher({-1, N, D})  //
          .with_dtype(cache_dtype)
          .with_device<kDLCPU, kDLGPUHost>()
          .verify(v_cache_dst);
    }
    TensorMatcher({N})  //
        .with_dtype<uint64_t>()
        .with_device<kDLGPU>(device_)
        .verify(k_ptr_src);
    if constexpr (!kIsMLA) {
      TensorMatcher({N})  //
          .with_dtype<uint64_t>()
          .with_device<kDLGPU>(device_)
          .verify(v_ptr_src);
    }
    TensorMatcher({P})  //
        .with_dtype<int32_t, int64_t>(indices_dtype)
        .with_device<kDLGPU>(device_)
        .verify(page_indices_src);
    TensorMatcher({T})  //
        .with_dtype<int64_t>(dst_indices_dtype)
        .with_device<kDLCPU, kDLGPUHost>()
        .verify(dst_indices_cpu);

    RuntimeCheck(page_size > 0, "HiCache staged relayout: page_size must be positive");
    RuntimeCheck(T.unwrap() == P.unwrap() * page_size, "HiCache staged relayout: staging token count mismatch");
    RuntimeCheck(
        kElementSize == D.unwrap() * dtype_bytes(cache_dtype.unwrap()),
        "HiCache staged relayout: element size mismatch");
    RuntimeCheck(kElementSize % 16 == 0, "HiCache staged relayout: element size must be 16-byte aligned");
    if (P.unwrap() == 0 || N.unwrap() == 0) return;

    const auto params = HicacheRelayoutParams{
        .k_cache_dst = staging_k.data_ptr(),
        .v_cache_dst = kIsMLA ? nullptr : staging_v.data_ptr(),
        .indices_src = page_indices_src.data_ptr(),
        .k_ptr_src = k_ptr_src.data_ptr(),
        .v_ptr_src = kIsMLA ? nullptr : v_ptr_src.data_ptr(),
        .num_pages = static_cast<uint32_t>(P.unwrap()),
        .num_layers = static_cast<uint32_t>(N.unwrap()),
        .page_size = static_cast<uint32_t>(page_size),
    };
    const auto device = device_.unwrap();
    const auto use_int32 = indices_dtype.unwrap().bits == 32;
    launch_hicache_relayout_kernel<kElementSize, kIsMLA>(params, P.unwrap(), N.unwrap(), page_size, use_int32, device);

    auto stream = LaunchKernel::resolve_device(device);
    const int64_t* dst_indices_ptr = static_cast<const int64_t*>(dst_indices_cpu.data_ptr());
    if constexpr (kIsMLA) {
      if (!try_copy_page_first_pages_batch(
              {staging_k}, {k_cache_dst}, dst_indices_ptr, P.unwrap(), page_size, device.device_id, stream)) {
        copy_page_first_pages_fallback({staging_k}, {k_cache_dst}, dst_indices_ptr, P.unwrap(), page_size, stream);
      }
    } else {
      if (!try_copy_page_first_pages_batch(
              {staging_k, staging_v},
              {k_cache_dst, v_cache_dst},
              dst_indices_ptr,
              P.unwrap(),
              page_size,
              device.device_id,
              stream)) {
        copy_page_first_pages_fallback(
            {staging_k, staging_v}, {k_cache_dst, v_cache_dst}, dst_indices_ptr, P.unwrap(), page_size, stream);
      }
    }
  }

 public:
  static void run_all_lf_pf_staged(
      const tvm::ffi::TensorView k_cache_dst,
      const tvm::ffi::TensorView v_cache_dst,
      const tvm::ffi::TensorView dst_indices_cpu,
      const tvm::ffi::TensorView staging_k,
      const tvm::ffi::TensorView staging_v,
      const tvm::ffi::TensorView page_indices_src,
      const tvm::ffi::TensorView k_ptr_src,
      const tvm::ffi::TensorView v_ptr_src,
      const int64_t page_size) {
    run_staged_impl<false>(
        k_cache_dst,
        v_cache_dst,
        dst_indices_cpu,
        staging_k,
        staging_v,
        page_indices_src,
        k_ptr_src,
        v_ptr_src,
        page_size);
  }

  static void run_all_mla_lf_pf_staged(
      const tvm::ffi::TensorView cache_dst,
      const tvm::ffi::TensorView dst_indices_cpu,
      const tvm::ffi::TensorView staging,
      const tvm::ffi::TensorView page_indices_src,
      const tvm::ffi::TensorView ptr_src,
      const int64_t page_size) {
    run_staged_impl<true>(
        cache_dst, cache_dst, dst_indices_cpu, staging, staging, page_indices_src, ptr_src, ptr_src, page_size);
  }
};

template <int64_t kGroupBytes, bool kIsMLA>
inline void
launch_page_unified_relayout(const HicachePageUnifiedRelayoutParams& params, const uint8_t index_bits, DLDevice dev) {
  using namespace host;
  // Grid-stride traversal keeps large transfers within CUDA's grid limits.
  constexpr uint32_t kThreads = 256;
  const auto blocks = static_cast<uint32_t>(std::min<uint64_t>(div_ceil(params.total_vecs, uint64_t{kThreads}), 65535));
  const auto kernel = index_bits == 32 ? hicache_page_unified_relayout_kernel<int32_t, kGroupBytes, kIsMLA>
                                       : hicache_page_unified_relayout_kernel<int64_t, kGroupBytes, kIsMLA>;
  LaunchKernel(blocks, kThreads, dev)(kernel, params);
}

template <int64_t kGroupBytes, bool kIsMLA = false>
struct HiCachePageUnifiedWriteBackKernel {
  static void
  run(const tvm::ffi::TensorView dst,
      const tvm::ffi::TensorView staging,
      const tvm::ffi::TensorView k_ptr_src,
      const tvm::ffi::TensorView v_ptr_src,
      const tvm::ffi::TensorView src_pages,
      const tvm::ffi::TensorView dst_pages,
      const int64_t num_groups,
      const int64_t page_size) {
    using namespace host;
    auto P = SymbolicSize{"page count"};
    auto L = SymbolicSize{"layer count"};
    auto B = SymbolicSize{"page elements"};
    auto dtype = SymbolicDType{};
    auto index_dtype = SymbolicDType{};
    auto device = SymbolicDevice{};
    TensorMatcher({L}).with_dtype<uint64_t>().with_device<kDLGPU>(device).verify(k_ptr_src);
    if constexpr (!kIsMLA) {
      TensorMatcher({L}).with_dtype<uint64_t>().with_device<kDLGPU>(device).verify(v_ptr_src);
    }
    TensorMatcher({P}).with_dtype<int32_t, int64_t>(index_dtype).with_device<kDLGPU>(device).verify(src_pages);
    TensorMatcher({P}).with_dtype<int64_t>().with_device<kDLCPU, kDLGPUHost>().verify(dst_pages);
    TensorMatcher({P, B}).with_dtype(dtype).with_device<kDLGPU>(device).verify(staging);
    TensorMatcher({-1, B}).with_dtype(dtype).with_device<kDLCPU, kDLGPUHost>().verify(dst);
    RuntimeCheck(num_groups > 0 && page_size > 0 && L.unwrap() > 0, "Page-unified write-back: invalid dimensions");
    RuntimeCheck(!kIsMLA || num_groups == 1, "Page-unified MLA write-back: expected one latent group");
    constexpr int64_t kComponents = kIsMLA ? 1 : 2;
    RuntimeCheck(
        B.unwrap() * dtype_bytes(dtype.unwrap()) == num_groups * L.unwrap() * kComponents * page_size * kGroupBytes,
        "Page-unified write-back: page byte size mismatch");
    RuntimeCheck(reinterpret_cast<uintptr_t>(staging.data_ptr()) % 16 == 0, "Staging must be 16-byte aligned");
    const auto dst_ids = static_cast<const int64_t*>(dst_pages.data_ptr());
    for (int64_t i = 0; i < P.unwrap(); ++i) {
      RuntimeCheck(
          dst_ids[i] >= 0 && dst_ids[i] < dst.size(0), "Page-unified write-back: destination page out of range");
    }
    if (P.unwrap() == 0) {
      return;
    }
    const auto params = HicachePageUnifiedRelayoutParams{
        .staging = staging.data_ptr(),
        .k_ptr_src = k_ptr_src.data_ptr(),
        .v_ptr_src = kIsMLA ? nullptr : v_ptr_src.data_ptr(),
        .src_pages = src_pages.data_ptr(),
        .total_vecs = static_cast<uint64_t>(P.unwrap()) * B.unwrap() * dtype_bytes(dtype.unwrap()) / 16,
        .num_groups = num_groups,
        .num_layers = L.unwrap(),
        .page_size = page_size,
    };
    const auto dev = device.unwrap();
    launch_page_unified_relayout<kGroupBytes, kIsMLA>(params, index_dtype.unwrap().bits, dev);
    const auto stream = LaunchKernel::resolve_device(dev);
    // The flattened tensors have one row per page (a single latent cache for MLA).
    if (!try_copy_page_first_pages_batch({staging}, {dst}, dst_ids, P.unwrap(), 1, dev.device_id, stream)) {
      copy_page_first_pages_fallback({staging}, {dst}, dst_ids, P.unwrap(), 1, stream);
    }
  }
};

// The relayout alone, into device staging that the direct linker's store reads
// in place: one run per head group of a page instead of one per token.
template <int64_t kGroupBytes, bool kIsMLA = false>
struct HiCachePageUnifiedRelayoutKernel {
  static void
  run(const tvm::ffi::TensorView staging,
      const tvm::ffi::TensorView k_ptr_src,
      const tvm::ffi::TensorView v_ptr_src,
      const tvm::ffi::TensorView src_pages,
      const int64_t num_groups,
      const int64_t page_size) {
    using namespace host;
    auto P = SymbolicSize{"page count"};
    auto L = SymbolicSize{"layer count"};
    auto B = SymbolicSize{"page elements"};
    auto dtype = SymbolicDType{};
    auto index_dtype = SymbolicDType{};
    auto device = SymbolicDevice{};
    TensorMatcher({L}).with_dtype<uint64_t>().with_device<kDLGPU>(device).verify(k_ptr_src);
    if constexpr (!kIsMLA) {
      TensorMatcher({L}).with_dtype<uint64_t>().with_device<kDLGPU>(device).verify(v_ptr_src);
    }
    TensorMatcher({P}).with_dtype<int32_t, int64_t>(index_dtype).with_device<kDLGPU>(device).verify(src_pages);
    TensorMatcher({P, B}).with_dtype(dtype).with_device<kDLGPU>(device).verify(staging);
    RuntimeCheck(num_groups > 0 && page_size > 0 && L.unwrap() > 0, "Page-unified relayout: invalid dimensions");
    RuntimeCheck(!kIsMLA || num_groups == 1, "Page-unified MLA relayout: expected one latent group");
    constexpr int64_t kComponents = kIsMLA ? 1 : 2;
    RuntimeCheck(
        B.unwrap() * dtype_bytes(dtype.unwrap()) == num_groups * L.unwrap() * kComponents * page_size * kGroupBytes,
        "Page-unified relayout: page byte size mismatch");
    RuntimeCheck(reinterpret_cast<uintptr_t>(staging.data_ptr()) % 16 == 0, "Staging must be 16-byte aligned");
    if (P.unwrap() == 0) {
      return;
    }
    const auto params = HicachePageUnifiedRelayoutParams{
        .staging = staging.data_ptr(),
        .k_ptr_src = k_ptr_src.data_ptr(),
        .v_ptr_src = kIsMLA ? nullptr : v_ptr_src.data_ptr(),
        .src_pages = src_pages.data_ptr(),
        .total_vecs = static_cast<uint64_t>(P.unwrap()) * B.unwrap() * dtype_bytes(dtype.unwrap()) / 16,
        .num_groups = num_groups,
        .num_layers = L.unwrap(),
        .page_size = page_size,
    };
    launch_page_unified_relayout<kGroupBytes, kIsMLA>(params, index_dtype.unwrap().bits, device.unwrap());
  }
};

}  // namespace sglang
