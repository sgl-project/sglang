/* Copyright 2026 SGLang Team. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0.
 */

#pragma once

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>

#include <optional>

namespace sglang {

// Stream-ordered device scratch. Prefers the framework allocator so the memory
// returns to its pool, and falls back to the CUDA async pool.
class DeviceScratch {
 public:
  DeviceScratch(size_t bytes, DLDevice device, cudaStream_t stream) : m_stream(stream) {
    if (::TVMFFIEnvGetDLPackManagedTensorAllocator() != nullptr) {
      const int64_t shape[] = {static_cast<int64_t>(bytes)};
      m_owner.emplace(::tvm::ffi::Tensor::FromEnvAlloc(
          ::TVMFFIEnvTensorAlloc, tvm::ffi::ShapeView(shape, 1), DLDataType{kDLUInt, 8, 1}, device));
      m_ptr = m_owner->data_ptr();
    } else {
      CHECK_CUDA(::cudaMallocAsync(&m_ptr, bytes, stream));
      m_cuda_owned = true;
    }
  }

  DeviceScratch(const DeviceScratch&) = delete;
  DeviceScratch& operator=(const DeviceScratch&) = delete;

  ~DeviceScratch() {
    if (m_cuda_owned) ::cudaFreeAsync(m_ptr, m_stream);
  }

  void* ptr() const {
    return m_ptr;
  }

 private:
  std::optional<tvm::ffi::Tensor> m_owner;
  void* m_ptr = nullptr;
  cudaStream_t m_stream;
  bool m_cuda_owned = false;
};

}  // namespace sglang
