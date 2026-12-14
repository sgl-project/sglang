#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

namespace sglang {

// Each row pointer names one contiguous [page, token, KV head, head bytes]
// pool. A complete head spans all rows in the packed buffer, so each TP
// peer consumes one contiguous byte interval.
struct HeadOuterParams {
  const uint64_t* rows;
  const int32_t* pages;
  uint4* packed;
  int64_t tokens;
  int64_t page_size;
  int64_t heads;
  int64_t first;
  int64_t count;
  int64_t vectors;
};

template <bool kPack>
__global__ __launch_bounds__(256) void head_outer_copy(const __grid_constant__ HeadOuterParams p) {
  constexpr int kLanes = 16;
  constexpr int kTokens = 256 / kLanes;
  __shared__ int64_t indices[kTokens];
  const int tid = threadIdx.x;
  const int64_t base = int64_t(blockIdx.y) * kTokens;
  if (tid < kTokens && base + tid < p.tokens) {
    const int64_t token = base + tid;
    indices[tid] = int64_t(p.pages[token / p.page_size]) * p.page_size + token % p.page_size;
  }
  __syncthreads();
  const int64_t token = base + tid / kLanes;
  if (token >= p.tokens) return;
  const int64_t row = blockIdx.x / p.count;
  const int64_t h = blockIdx.x % p.count;
  const int64_t local = indices[tid / kLanes] * p.heads + p.first + h;
  const int64_t remote = (h * (gridDim.x / p.count) + row) * p.tokens + token;
  auto* pool = reinterpret_cast<uint4*>(p.rows[row]) + local * p.vectors;
  auto* packed = p.packed + remote * p.vectors;
  for (int v = tid % kLanes; v < p.vectors; v += kLanes) {
    if constexpr (kPack) {
      packed[v] = pool[v];
    } else {
      pool[v] = packed[v];
    }
  }
}

template <bool kPack>
struct HeadOuterCopy {
  static void
  run(tvm::ffi::TensorView rows,
      tvm::ffi::TensorView pages,
      tvm::ffi::TensorView packed,
      int64_t page_size,
      int64_t heads,
      int64_t head_bytes,
      int64_t first,
      int64_t count) {
    using namespace host;
    auto device = SymbolicDevice{};
    auto buffers = SymbolicSize{"buffers"};
    auto length = SymbolicSize{"length"};
    auto bytes = SymbolicSize{"bytes"};
    TensorMatcher({buffers}).with_dtype<uint64_t>().with_device<kDLCUDA>(device).verify(rows);
    TensorMatcher({length}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(pages);
    TensorMatcher({bytes}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(packed);
    RuntimeCheck(page_size > 0 && head_bytes > 0 && head_bytes % 16 == 0, "Invalid head or page geometry");
    RuntimeCheck(first >= 0 && count > 0 && count <= heads && first <= heads - count, "Invalid head slice");
    if (length.unwrap() == 0) return;
    RuntimeCheck(buffers.unwrap() > 0 && buffers.unwrap() <= INT32_MAX / count, "Invalid buffer count");
    RuntimeCheck(length.unwrap() <= (65535 * 16) / page_size, "Too many tokens for one grid");
    const int64_t tokens = length.unwrap() * page_size;
    RuntimeCheck(bytes.unwrap() / head_bytes / tokens / count >= buffers.unwrap(), "Packed buffer too small");
    const auto params = HeadOuterParams{
        static_cast<const uint64_t*>(rows.data_ptr()),
        static_cast<const int32_t*>(pages.data_ptr()),
        static_cast<uint4*>(packed.data_ptr()),
        tokens,
        page_size,
        heads,
        first,
        count,
        head_bytes / 16};
    dim3 grid(buffers.unwrap() * count, (tokens + 15) / 16);
    LaunchKernel(grid, 256, device.unwrap())(head_outer_copy<kPack>, params);
  }
};

}  // namespace sglang
