/* Copyright 2026 SGLang Team. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0.
 */

#pragma once

#include <sgl_kernel/ffi.h>

namespace sglang {

// Aligned device workspace on the framework allocator. Its memory returns to
// the pool when this object dies, after the kernels and copies that read it
// were enqueued on the allocating stream.
class DeviceScratch {
 public:
  DeviceScratch(size_t bytes, DLDevice device) : m_tensor(host::ffi::alloc_workspace_tensor(bytes, device)) {}

  void* ptr() const {
    return m_tensor.data_ptr();
  }

 private:
  tvm::ffi::Tensor m_tensor;
};

}  // namespace sglang
