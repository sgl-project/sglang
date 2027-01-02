#pragma once

#include <sgl_kernel/utils.cuh>  // For SGL_DEVICE

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {

static_assert(alignof(__nv_bfloat162) == 4 && sizeof(__nv_bfloat162) == 4);

// Return true iff every channel-pair access [..., c0] (even c0) on a
// channel-contiguous bf16 tensor is 4-byte aligned for __nv_bfloat162 loads/stores.
inline bool is_bf16x2_aligned(tvm::ffi::TensorView t) {
  if (reinterpret_cast<uintptr_t>(t.data_ptr()) % alignof(__nv_bfloat162) != 0) {
    return false;
  }
  const int ndim = t.dim();
  for (int i = 0; i < ndim - 1; ++i) {
    if (t.size(i) > 1 && (t.stride(i) & 1) != 0) {
      return false;
    }
  }
  return true;
}

template <bool ALIGNED>
SGL_DEVICE __nv_bfloat162 load_bf16x2(const __nv_bfloat16* ptr) {
  if constexpr (ALIGNED) {
    return *reinterpret_cast<const __nv_bfloat162*>(ptr);
  } else {
    return __halves2bfloat162(ptr[0], ptr[1]);
  }
}

template <bool ALIGNED>
SGL_DEVICE void store_bf16x2(__nv_bfloat16* ptr, __nv_bfloat162 v) {
  if constexpr (ALIGNED) {
    *reinterpret_cast<__nv_bfloat162*>(ptr) = v;
  } else {
    ptr[0] = __low2bfloat16(v);
    ptr[1] = __high2bfloat16(v);
  }
}

}  // namespace sglang
