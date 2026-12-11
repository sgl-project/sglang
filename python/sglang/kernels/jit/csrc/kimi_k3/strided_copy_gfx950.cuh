// Fast 128-bit (uint4) non-temporal 3D strided scatter/gather copy kernel for gfx950.
//
// Used by Kimi-K3.1 prefill pipelined all-gather (scatter [world, m, D] -> full[:, a:b])
// and chunked o_proj reduce-scatter (gather shards[:, start:end] -> [world * m, K])
// when SGLANG_ROCM_K3_PREFILL_ZEROCOPY=hip.
//
// Copies src[b, r, 0:D] -> dst[b, r, 0:D] for b in [0, B), r in [0, M) using coalesced
// 16-byte (uint4) non-temporal vector loads/stores to saturate HBM3E without polluting L1/L2.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace kimi_k3_strided_copy_detail {

using vec128_t = uint4;

__device__ __forceinline__ vec128_t load_u4_nt(const vec128_t* __restrict__ ptr) {
  vec128_t v;
  // On CDNA4 (gfx950), __builtin_nontemporal_load emits global_load_dwordx4 with nt/sc1
  // cache bypass so large streaming copies do not evict hot GEMM weights from L1/L2.
  const uint32_t* p = reinterpret_cast<const uint32_t*>(ptr);
  v.x = __builtin_nontemporal_load(p + 0);
  v.y = __builtin_nontemporal_load(p + 1);
  v.z = __builtin_nontemporal_load(p + 2);
  v.w = __builtin_nontemporal_load(p + 3);
  return v;
}

template <bool kNtStore>
__device__ __forceinline__ void store_u4(vec128_t* __restrict__ ptr, vec128_t v) {
  if constexpr (kNtStore) {
    uint32_t* p = reinterpret_cast<uint32_t*>(ptr);
    __builtin_nontemporal_store(v.x, p + 0);
    __builtin_nontemporal_store(v.y, p + 1);
    __builtin_nontemporal_store(v.z, p + 2);
    __builtin_nontemporal_store(v.w, p + 3);
  } else {
    *ptr = v;
  }
}

// Wide-row kernel: each block copies up to kThreads * kUnroll uint4 vectors of one (b, r) row.
// grid = (M, B, ceil(d_vecs / (kThreads * kUnroll))), block = kThreads.
template <int kThreads, int kUnroll, bool kNtStore>
__global__ __launch_bounds__(kThreads) void strided_copy_3d_wide_kernel(
    const vec128_t* __restrict__ src,
    vec128_t* __restrict__ dst,
    uint64_t src_batch_stride_v,
    uint64_t src_row_stride_v,
    uint64_t dst_batch_stride_v,
    uint64_t dst_row_stride_v,
    uint32_t d_vecs) {
  const uint64_t r = blockIdx.x;
  const uint64_t b = blockIdx.y;
  const uint32_t col_base = blockIdx.z * (kThreads * kUnroll) + threadIdx.x;

  const vec128_t* __restrict__ src_row = src + b * src_batch_stride_v + r * src_row_stride_v;
  vec128_t* __restrict__ dst_row = dst + b * dst_batch_stride_v + r * dst_row_stride_v;

  if (col_base + (kUnroll - 1) * kThreads < d_vecs) {
    vec128_t tmp[kUnroll];
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      tmp[u] = load_u4_nt(src_row + col_base + u * kThreads);
    }
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      store_u4<kNtStore>(dst_row + col_base + u * kThreads, tmp[u]);
    }
  } else {
    vec128_t tmp[kUnroll];
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      const uint32_t c = col_base + u * kThreads;
      if (c < d_vecs) tmp[u] = load_u4_nt(src_row + c);
    }
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      const uint32_t c = col_base + u * kThreads;
      if (c < d_vecs) store_u4<kNtStore>(dst_row + c, tmp[u]);
    }
  }
}

// Narrow-row kernel (d_vecs < 64, e.g., KDA beta with D=16 bf16 -> d_vecs=2):
// linearizes across all B * M * d_vecs 16-byte vectors so every lane stays utilized.
template <int kThreads, bool kNtStore>
__global__ __launch_bounds__(kThreads) void strided_copy_3d_narrow_kernel(
    const vec128_t* __restrict__ src,
    vec128_t* __restrict__ dst,
    uint64_t src_batch_stride_v,
    uint64_t src_row_stride_v,
    uint64_t dst_batch_stride_v,
    uint64_t dst_row_stride_v,
    uint32_t m_rows,
    uint32_t d_vecs,
    uint64_t total_vecs) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (idx >= total_vecs) return;
  const uint64_t row_idx = idx / d_vecs;
  const uint32_t c = static_cast<uint32_t>(idx - row_idx * d_vecs);
  const uint64_t b = row_idx / m_rows;
  const uint64_t r = row_idx - b * m_rows;
  const vec128_t v = load_u4_nt(src + b * src_batch_stride_v + r * src_row_stride_v + c);
  store_u4<kNtStore>(dst + b * dst_batch_stride_v + r * dst_row_stride_v + c, v);
}

}  // namespace kimi_k3_strided_copy_detail

struct KimiK3StridedCopyHip {
  static void copy_3d_nt(const tvm::ffi::TensorView src, const tvm::ffi::TensorView dst) {
    copy_3d(src, dst, true);
  }

  static void copy_3d_wb(const tvm::ffi::TensorView src, const tvm::ffi::TensorView dst) {
    copy_3d(src, dst, false);
  }

  static void copy_3d(
      const tvm::ffi::TensorView src,
      const tvm::ffi::TensorView dst,
      const bool nt_store) {
    using namespace host;
    using namespace kimi_k3_strided_copy_detail;

    RuntimeCheck(src.ndim() == 3 && dst.ndim() == 3, "src and dst must be 3D tensors [B, M, D]");
    const int64_t B = src.size(0), M = src.size(1), D = src.size(2);
    RuntimeCheck(
        dst.size(0) == B && dst.size(1) == M && dst.size(2) == D,
        "src and dst shapes must match");
    const size_t elem_bytes = dtype_bytes(src.dtype());
    RuntimeCheck(
        dtype_bytes(dst.dtype()) == elem_bytes && src.dtype().code == dst.dtype().code,
        "src and dst dtypes must match");
    RuntimeCheck(src.stride(2) == 1 && dst.stride(2) == 1, "innermost dimension must be contiguous");

    if (B == 0 || M == 0 || D == 0) return;

    const size_t row_bytes = static_cast<size_t>(D) * elem_bytes;
    const size_t s_b_bytes = static_cast<size_t>(src.stride(0)) * elem_bytes;
    const size_t s_r_bytes = static_cast<size_t>(src.stride(1)) * elem_bytes;
    const size_t d_b_bytes = static_cast<size_t>(dst.stride(0)) * elem_bytes;
    const size_t d_r_bytes = static_cast<size_t>(dst.stride(1)) * elem_bytes;
    const auto src_addr = reinterpret_cast<uintptr_t>(src.data_ptr());
    const auto dst_addr = reinterpret_cast<uintptr_t>(dst.data_ptr());

    RuntimeCheck(
        (row_bytes % 16 == 0) && (s_b_bytes % 16 == 0) && (s_r_bytes % 16 == 0) &&
            (d_b_bytes % 16 == 0) && (d_r_bytes % 16 == 0) &&
            (src_addr % 16 == 0) && (dst_addr % 16 == 0),
        "copy_3d requires 16-byte aligned pointers, row bytes, and strides");

    const uint32_t d_vecs = static_cast<uint32_t>(row_bytes / 16);
    const uint64_t sb_v = s_b_bytes / 16;
    const uint64_t sr_v = s_r_bytes / 16;
    const uint64_t db_v = d_b_bytes / 16;
    const uint64_t dr_v = d_r_bytes / 16;
    const auto* src_ptr = static_cast<const vec128_t*>(src.data_ptr());
    auto* dst_ptr = static_cast<vec128_t*>(dst.data_ptr());

    auto launch = [&](auto kernel_wide_64, auto kernel_wide_256, auto kernel_narrow) {
      if (d_vecs < 64) {
        constexpr uint32_t kThreads = 256;
        const uint64_t total_vecs = static_cast<uint64_t>(B) * static_cast<uint64_t>(M) * d_vecs;
        const uint32_t blocks = static_cast<uint32_t>((total_vecs + kThreads - 1) / kThreads);
        LaunchKernel(blocks, kThreads, src.device())(
            kernel_narrow, src_ptr, dst_ptr, sb_v, sr_v, db_v, dr_v, static_cast<uint32_t>(M), d_vecs, total_vecs);
      } else if (d_vecs <= 256) {
        constexpr uint32_t kThreads = 64;
        constexpr uint32_t kUnroll = 4;
        const uint32_t tz = (d_vecs + kThreads * kUnroll - 1) / (kThreads * kUnroll);
        dim3 grid(static_cast<uint32_t>(M), static_cast<uint32_t>(B), tz);
        LaunchKernel(grid, dim3(kThreads), src.device())(
            kernel_wide_64, src_ptr, dst_ptr, sb_v, sr_v, db_v, dr_v, d_vecs);
      } else {
        constexpr uint32_t kThreads = 256;
        constexpr uint32_t kUnroll = 4;
        const uint32_t tz = (d_vecs + kThreads * kUnroll - 1) / (kThreads * kUnroll);
        dim3 grid(static_cast<uint32_t>(M), static_cast<uint32_t>(B), tz);
        LaunchKernel(grid, dim3(kThreads), src.device())(
            kernel_wide_256, src_ptr, dst_ptr, sb_v, sr_v, db_v, dr_v, d_vecs);
      }
    };

    if (nt_store) {
      launch(
          strided_copy_3d_wide_kernel<64, 4, true>,
          strided_copy_3d_wide_kernel<256, 4, true>,
          strided_copy_3d_narrow_kernel<256, true>);
    } else {
      launch(
          strided_copy_3d_wide_kernel<64, 4, false>,
          strided_copy_3d_wide_kernel<256, 4, false>,
          strided_copy_3d_narrow_kernel<256, false>);
    }
  }
};

}  // namespace sglang
