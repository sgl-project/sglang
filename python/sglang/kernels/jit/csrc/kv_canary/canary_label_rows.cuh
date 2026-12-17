#pragma once

#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicDevice
#include <sgl_kernel/utils.h>   // For CHECK_HOST

#include <sgl_kernel/utils.cuh>  // For kDLGPU

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "canary_common.cuh"
#include <cstdint>

namespace sglang {

namespace canary {

// The label rows of a [pages, page_size, label_bytes] uint8 view, as
// as_label_rows in python/sglang/kernels/ops/kv_canary/label_rows.py builds it.
template <bool PAGED>
inline LabelRows match_label_rows(tvm::ffi::TensorView view, host::SymbolicDevice& device) {
  using namespace host;
  TensorMatcher({-1, -1, -1})  //
      .with_strides({-1, -1, 1})
      .with_dtype<uint8_t>()
      .with_device<kDLGPU>(device)
      .ensure_alignment(sizeof(int64_t))
      .verify(view);
  const int64_t page_size = view.size(1);
  const int64_t page_stride_bytes = view.stride(0);
  // A one-row page steps its rows by pages.
  const int64_t row_stride_bytes = page_size == 1 ? page_stride_bytes : view.stride(1);
  CHECK_HOST(view.size(2) >= static_cast<int64_t>(kCanaryFieldsPerSlot * sizeof(int64_t)))
      << "canary: a label row needs " << kCanaryFieldsPerSlot * sizeof(int64_t) << " bytes, got " << view.size(2);
  const bool packed = page_size == 1 || page_stride_bytes == page_size * row_stride_bytes;
  CHECK_HOST(PAGED != packed) << "canary: PAGED=" << PAGED << " for a label view with page_size=" << page_size
                              << ", page stride " << page_stride_bytes << ", row stride " << row_stride_bytes;
  return LabelRows{static_cast<uint8_t*>(view.data_ptr()), page_size, page_stride_bytes, row_stride_bytes};
}

}  // namespace canary

}  // namespace sglang
