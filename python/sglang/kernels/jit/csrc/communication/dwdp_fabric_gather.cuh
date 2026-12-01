// SM fabric gather for DWDP weight prefetch (TMA bulk on sm_90+, vectorized fallback).
//
// Gathers a batch of contiguous (dst_ptr, src_ptr, nbytes) slices in one launch.
// Total tiles across all ops are partitioned into contiguous per-CTA ranges so each
// CTA streams linearly (row-buffer & TLB friendly) while the grid spans all peers
// simultaneously with exact load balance for any CTA count.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#if SGL_ARCH_HOPPER_OR_GREATER
#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>
#endif

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

enum class DwdpGatherMode {
  TMA,
  VECTOR,
};

using enum DwdpGatherMode;

inline constexpr int kDwdpMaxOps = 128;
inline constexpr uint32_t kDwdpTmaTileBytes = 49152;  // 48 KB per TMA stage
inline constexpr int kDwdpTmaStages = 4;              // 4 x 48 KB = 192 KB smem
inline constexpr int kDwdpTmaLoadAhead = 2;           // 2 loads (96 KB) + 2 stores (96 KB) in flight

struct DwdpGatherParams {
  uint64_t dst_ptrs[kDwdpMaxOps];
  uint64_t src_ptrs[kDwdpMaxOps];
  uint64_t num_bytes[kDwdpMaxOps];
  uint64_t prefix_tiles[kDwdpMaxOps + 1];
  uint32_t num_ops;
};

#if SGL_ARCH_HOPPER_OR_GREATER

namespace device::ptx {

SGL_DEVICE void dwdp_bulk_s2g(void* dst_gmem, const void* src_smem, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst_gmem),
               "r"(to_shared(src_smem)),
               "r"(bytes)
               : "memory");
}

SGL_DEVICE void dwdp_bulk_commit_group() {
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

template <int kKeep>
SGL_DEVICE void dwdp_bulk_wait_group_read() {
  asm volatile("cp.async.bulk.wait_group.read %0;" ::"n"(kKeep) : "memory");
}

SGL_DEVICE void dwdp_bulk_wait_group_all() {
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}

}  // namespace device::ptx

/**
 * \brief 1D TMA bulk fabric gather (sm_90+).
 *
 * Uses 1 warp (1 active thread) and a 4-stage x 48 KB smem ring per CTA to keep
 * 2 TMA G2S loads (96 KB) and 2 TMA S2G stores (96 KB) in flight per CTA while
 * streaming sequentially within each peer slice.
 */
__global__ void dwdp_fabric_gather_tma_kernel(const __grid_constant__ DwdpGatherParams params) {
  extern __shared__ __align__(128) uint8_t smem_raw[];
  __shared__ __align__(8) uint64_t bars[kDwdpTmaStages];

  if (threadIdx.x != 0) {
    return;
  }

  const uint32_t num_ops = params.num_ops;
  const uint64_t total_tiles = params.prefix_tiles[num_ops];
  const uint64_t bid = static_cast<uint64_t>(blockIdx.x);
  const uint64_t gdim = static_cast<uint64_t>(gridDim.x);
  const uint64_t t_begin = (bid * total_tiles) / gdim;
  const uint64_t t_end = ((bid + 1ULL) * total_tiles) / gdim;
  if (t_begin >= t_end) {
    return;
  }

#pragma unroll
  for (int s = 0; s < kDwdpTmaStages; ++s) {
    device::ptx::mbar_init(&bars[s], 1);
  }

  // Locate initial op for t_begin.
  uint32_t op = 0;
  while (op + 1 < num_ops && params.prefix_tiles[op + 1] <= t_begin) {
    ++op;
  }

  uint64_t ring_dst[kDwdpTmaStages];
  uint32_t ring_bytes[kDwdpTmaStages];

  uint64_t issued = 0;
  uint64_t stored = 0;

  for (uint64_t t = t_begin; t < t_end; ++t) {
    while (t >= params.prefix_tiles[op + 1]) {
      ++op;
    }
    const uint64_t chunk = t - params.prefix_tiles[op];
    const uint64_t byte_off = chunk * kDwdpTmaTileBytes;
    const uint64_t rem = params.num_bytes[op] - byte_off;
    const uint32_t bytes =
        rem < kDwdpTmaTileBytes ? static_cast<uint32_t>(rem) : kDwdpTmaTileBytes;

    if (issued >= kDwdpTmaStages) {
      device::ptx::dwdp_bulk_wait_group_read<kDwdpTmaStages - kDwdpTmaLoadAhead>();
    }

    const int s = static_cast<int>(issued % kDwdpTmaStages);
    uint8_t* stage_ptr = smem_raw + static_cast<size_t>(s) * kDwdpTmaTileBytes;
    const void* src_addr = reinterpret_cast<const void*>(params.src_ptrs[op] + byte_off);
    ring_dst[s] = params.dst_ptrs[op] + byte_off;
    ring_bytes[s] = bytes;

    device::ptx::mbar_arrive_expect_tx(&bars[s], bytes);
    device::ptx::cp_async_bulk_g2s(stage_ptr, src_addr, bytes, &bars[s]);
    ++issued;

    if (issued >= kDwdpTmaLoadAhead) {
      const int ss = static_cast<int>(stored % kDwdpTmaStages);
      const uint32_t phase = static_cast<uint32_t>((stored / kDwdpTmaStages) & 1ULL);
      device::ptx::mbar_wait_parity(&bars[ss], phase);
      const uint8_t* st_ptr = smem_raw + static_cast<size_t>(ss) * kDwdpTmaTileBytes;
      device::ptx::dwdp_bulk_s2g(
          reinterpret_cast<void*>(ring_dst[ss]), st_ptr, ring_bytes[ss]);
      device::ptx::dwdp_bulk_commit_group();
      ++stored;
    }
  }

  while (stored < issued) {
    const int ss = static_cast<int>(stored % kDwdpTmaStages);
    const uint32_t phase = static_cast<uint32_t>((stored / kDwdpTmaStages) & 1ULL);
    device::ptx::mbar_wait_parity(&bars[ss], phase);
    const uint8_t* st_ptr = smem_raw + static_cast<size_t>(ss) * kDwdpTmaTileBytes;
    device::ptx::dwdp_bulk_s2g(
        reinterpret_cast<void*>(ring_dst[ss]), st_ptr, ring_bytes[ss]);
    device::ptx::dwdp_bulk_commit_group();
    ++stored;
  }

  device::ptx::dwdp_bulk_wait_group_all();
}

#endif  // SGL_ARCH_HOPPER_OR_GREATER

/**
 * \brief Vectorized register-staged fabric gather (16B/32B AlignedVector, 4x unrolled).
 */
template <int kVecBytes>
__global__ void dwdp_fabric_gather_vec_kernel(const __grid_constant__ DwdpGatherParams params) {
  static_assert(kVecBytes == 16 || kVecBytes == 32);
  using vec_t = device::AlignedVector<uint32_t, kVecBytes / 4>;

  const uint32_t num_ops = params.num_ops;
  const uint64_t total_tiles = params.prefix_tiles[num_ops];
  const uint64_t bid = static_cast<uint64_t>(blockIdx.x);
  const uint64_t gdim = static_cast<uint64_t>(gridDim.x);
  const uint64_t t_begin = (bid * total_tiles) / gdim;
  const uint64_t t_end = ((bid + 1ULL) * total_tiles) / gdim;
  if (t_begin >= t_end) {
    return;
  }

  uint32_t op = 0;
  while (op + 1 < num_ops && params.prefix_tiles[op + 1] <= t_begin) {
    ++op;
  }

  constexpr uint32_t kUnroll = 4;
  for (uint64_t t = t_begin; t < t_end; ++t) {
    while (t >= params.prefix_tiles[op + 1]) {
      ++op;
    }
    const uint64_t chunk = t - params.prefix_tiles[op];
    const uint64_t byte_off = chunk * kDwdpTmaTileBytes;
    const uint64_t rem = params.num_bytes[op] - byte_off;
    const uint32_t bytes =
        rem < kDwdpTmaTileBytes ? static_cast<uint32_t>(rem) : kDwdpTmaTileBytes;

    const auto* __restrict__ src =
        reinterpret_cast<const uint32_t*>(params.src_ptrs[op] + byte_off);
    auto* __restrict__ dst =
        reinterpret_cast<uint32_t*>(params.dst_ptrs[op] + byte_off);

    const uint32_t n_vecs = bytes / kVecBytes;
    uint32_t vi = threadIdx.x;
    const uint32_t step = blockDim.x * kUnroll;
    for (; vi + blockDim.x * (kUnroll - 1) < n_vecs; vi += step) {
      vec_t v[kUnroll];
#pragma unroll
      for (uint32_t u = 0; u < kUnroll; ++u) {
        v[u].load(src, vi + u * blockDim.x);
      }
#pragma unroll
      for (uint32_t u = 0; u < kUnroll; ++u) {
        v[u].store(dst, vi + u * blockDim.x);
      }
    }
    for (; vi < n_vecs; vi += blockDim.x) {
      vec_t v;
      v.load(src, vi);
      v.store(dst, vi);
    }
    const uint32_t tail_start = n_vecs * (kVecBytes / 4);
    const uint32_t total_u32 = bytes / 4;
    for (uint32_t i = tail_start + threadIdx.x; i < total_u32; i += blockDim.x) {
      dst[i] = src[i];
    }
  }
}

/**
 * \brief Launch a batched SM fabric gather across peer NVLink VMM pointers.
 *
 * \tparam kMode   DwdpGatherMode::TMA (sm_90+) or DwdpGatherMode::VECTOR
 * \param dst_ptrs CPU int64 tensor of destination GPU pointers [num_ops]
 * \param src_ptrs CPU int64 tensor of source GPU pointers [num_ops]
 * \param nbytes   CPU int64 tensor of byte counts [num_ops], each a multiple of 16
 * \param num_ctas Number of CTAs (SM budget) to launch on the current CUDA stream
 * \param device_id CUDA device ordinal
 */
template <DwdpGatherMode kMode>
void dwdp_fabric_gather(
    tvm::ffi::TensorView dst_ptrs,
    tvm::ffi::TensorView src_ptrs,
    tvm::ffi::TensorView nbytes,
    int64_t num_ctas,
    int64_t device_id,
    int64_t stream_ptr) {
  using namespace host;

  SymbolicSize N = {"num_ops"};
  TensorMatcher({N})  //
      .with_dtype<int64_t>()
      .with_device<kDLCPU>()
      .verify(dst_ptrs)
      .verify(src_ptrs)
      .verify(nbytes);

  const int64_t num_ops = N.unwrap();
  CHECK_HOST(num_ops > 0 && num_ops <= kDwdpMaxOps)
      << "dwdp_fabric_gather: num_ops must be in [1, " << kDwdpMaxOps << "], got " << num_ops;
  CHECK_HOST(num_ctas > 0) << "dwdp_fabric_gather: num_ctas must be > 0, got " << num_ctas;

  const auto* dst_p = static_cast<const int64_t*>(dst_ptrs.data_ptr());
  const auto* src_p = static_cast<const int64_t*>(src_ptrs.data_ptr());
  const auto* len_p = static_cast<const int64_t*>(nbytes.data_ptr());

  DwdpGatherParams params{};
  params.num_ops = static_cast<uint32_t>(num_ops);
  params.prefix_tiles[0] = 0;

  bool all_32b = true;
  for (int64_t i = 0; i < num_ops; ++i) {
    const uint64_t d = static_cast<uint64_t>(dst_p[i]);
    const uint64_t s = static_cast<uint64_t>(src_p[i]);
    const uint64_t b = static_cast<uint64_t>(len_p[i]);
    CHECK_HOST((d & 15ULL) == 0 && (s & 15ULL) == 0 && (b & 15ULL) == 0)
        << "dwdp_fabric_gather: op " << i << " must be 16-byte aligned";
    all_32b = all_32b && (((d | s | b) & 31ULL) == 0);
    params.dst_ptrs[i] = d;
    params.src_ptrs[i] = s;
    params.num_bytes[i] = b;
    const uint64_t tiles = div_ceil(b, static_cast<uint64_t>(kDwdpTmaTileBytes));
    params.prefix_tiles[i + 1] = params.prefix_tiles[i] + tiles;
  }
  if (params.prefix_tiles[num_ops] == 0) {
    return;
  }

  const DLDevice dev{kDLCUDA, static_cast<int32_t>(device_id)};
  const auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);

  if constexpr (kMode == DwdpGatherMode::TMA) {
#if SGL_ARCH_HOPPER_OR_GREATER
    constexpr uint32_t kSmemBytes = kDwdpTmaStages * kDwdpTmaTileBytes;
    runtime::set_max_dynamic_smem_per_device<dwdp_fabric_gather_tma_kernel>(dev, kSmemBytes);
    LaunchKernel(static_cast<uint32_t>(num_ctas), 32, stream, kSmemBytes)(
        dwdp_fabric_gather_tma_kernel, params);
#else
    Panic("dwdp_fabric_gather TMA mode requires SM90+");
#endif
  } else {
#if SGL_ARCH_BLACKWELL_OR_GREATER
    if (all_32b) {
      LaunchKernel(static_cast<uint32_t>(num_ctas), 256, stream)(
          dwdp_fabric_gather_vec_kernel<32>, params);
      return;
    }
#endif
    LaunchKernel(static_cast<uint32_t>(num_ctas), 256, stream)(
        dwdp_fabric_gather_vec_kernel<16>, params);
  }
}

}  // namespace sglang
