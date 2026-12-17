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
  const int64_t token_stride_bytes = page_size == 1 ? page_stride_bytes : view.stride(1);
  constexpr int64_t kLabelBytes = kCanaryFieldsPerSlot * sizeof(int64_t);
  CHECK_HOST(view.size(2) == kLabelBytes) << "canary: expected " << kLabelBytes << " label bytes, got " << view.size(2);
  const bool packed = page_size == 1 || page_stride_bytes == page_size * token_stride_bytes;
  CHECK_HOST(PAGED != packed) << "canary: PAGED=" << PAGED << " for a label view with page_size=" << page_size
                              << ", page stride " << page_stride_bytes << ", token stride " << token_stride_bytes;
  return LabelRows{static_cast<uint8_t*>(view.data_ptr()), page_size, page_stride_bytes, token_stride_bytes};
}

// The Python wrapper passes four device views and a small CPU parameter table.
// Build only the active handles. The remaining views are one-byte placeholders.
inline void match_real_kv_sources(
    RealKvSourceHandle (&sources)[kMaxRealKvSources],
    const tvm::ffi::TensorView (&buffers)[kMaxRealKvSources],
    tvm::ffi::TensorView params,
    int64_t count,
    host::SymbolicDevice& device) {
  using namespace host;
  CHECK_HOST(count >= 0 && count <= kMaxRealKvSources) << "canary: invalid real KV source count " << count;
  TensorMatcher({kMaxRealKvSources, kRealKvSourceFieldsPerEntry})
      .with_dtype<int32_t>()
      .with_device<kDLCPU>()
      .verify(params);
  const auto* fields = static_cast<const int32_t*>(params.data_ptr());
  for (int i = 0; i < count; ++i) {
    const auto& buffer = buffers[i];
    TensorMatcher({-1, -1})
        .with_strides({-1, 1})
        .with_dtype<uint8_t>()
        .with_device<kDLGPU>(device)
        .ensure_alignment(16)
        .verify(buffer);
    const auto* row = fields + i * kRealKvSourceFieldsPerEntry;
    auto& src = sources[i];
    src.tensor = static_cast<const uint8_t*>(buffer.data_ptr());
    src.page_stride_bytes = buffer.stride(0);
    src.page_size = row[kRealKvSourceFieldPageSize];
    src.token_stride_bytes = row[kRealKvSourceFieldTokenStrideBytes];
    src.read_bytes_per_segment = row[kRealKvSourceFieldReadBytesPerSegment];
    src.num_segments = row[kRealKvSourceFieldNumSegments];
    src.segment_stride_bytes = row[kRealKvSourceFieldSegmentStrideBytes];
  }
}

}  // namespace canary

}  // namespace sglang
