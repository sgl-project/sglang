// Single-tile MNNVL multicast CP AllGather (bit-exact for arbitrary dtypes: uint8, fp8, int32, bf16).
//
// Uses per-block AliasSafeMcBarrier (stateless relative-balance Semaphore counters with explicit
// PTX `fence.proxy.alias` ordering across multicast-VA writes and unicast-VA reads on both payload
// and semaphore backing memory, 100% CUDA Graph and breakable CUDA Graph replay safe) with one
// symmetric staging slot per stream-exclusive channel:
//   entry AliasSafeMcBarrier -> multimem.st 16B -> fence.proxy.alias -> publish AliasSafeMcBarrier
//   -> copy / fused interleave from unicast slot_uc to dst -> fence.proxy.alias.
//
// Because each channel is stream-exclusive across all ranks with collectively agreed gridDim.x,
// CUDA stream ordering + entry AliasSafeMcBarrier guarantee every peer's prior call has finished
// reading staging_buf before any block writes staging_buf in the next call.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/communicator.cuh>
#include <sgl_kernel/distributed/ptx.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <limits>
#include <numeric>

namespace sglang {

namespace device::cp_mnnvl {

using device::distributed::Semaphore;

inline constexpr uint32_t kThreads = 512;

SGL_DEVICE void fence_proxy_alias() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.proxy.alias;" ::: "memory");
#else
  __threadfence_system();
#endif
}

// Per-block multicast barrier with explicit PTX proxy-alias ordering between multicast
// counter release-add (m_mc) and unicast counter acquire-load (m_local), matching the
// CUDA Programming Guide multicast virtual-memory-management protocol.
struct AliasSafeMcBarrier {
  SGL_DEVICE AliasSafeMcBarrier(Semaphore* local, Semaphore* mc, uint32_t world_size, uint32_t idx = blockIdx.x)
      : m_world_size(world_size), m_idx(idx), m_local(local), m_mc(mc) {}

  SGL_DEVICE void arrive_rel_acq() const {
    if (threadIdx.x != 0) return;
    m_mc[m_idx].put_release_multicast();
    fence_proxy_alias();
    m_local[m_idx].take_acquire(m_world_size);
    fence_proxy_alias();
  }

 private:
  uint32_t m_world_size;
  uint32_t m_idx;
  Semaphore* m_local;
  Semaphore* m_mc;
};

struct Params {
  const uint8_t* __restrict__ src;
  uint8_t* __restrict__ dst;
  uint8_t* __restrict__ slot_uc;  // rank-local VA of symmetric staging slot
  uint8_t* __restrict__ slot_mc;  // multicast VA of symmetric staging slot
  Semaphore* sem_local;           // rank-local VA of [gridDim.x] Semaphore array
  Semaphore* sem_mc;              // multicast VA of [gridDim.x] Semaphore array
  uint64_t shard_bytes;           // local shard bytes per rank (multiple of 16)
  uint64_t row_bytes;             // bytes per row for interleave mode (multiple of 4)
  uint32_t local_rows;            // rows per rank for interleave mode
  uint32_t row_group;             // rows per 16B-aligned group: 16 / gcd(row_bytes, 16)
  uint32_t rank;
};

template <uint32_t kWorldSize>
SGL_DEVICE void copy_rank_major_slice(
    const uint8_t* __restrict__ uc_slot, uint8_t* __restrict__ dst, uint64_t total_vecs, uint64_t b_lo, uint64_t b_hi) {
  using vec_t = device::AlignedVector<uint32_t, 4>;  // 16 B raw bits (zero dtype mutation)
  for (uint32_t r = 0; r < kWorldSize; ++r) {
    const uint64_t off = static_cast<uint64_t>(r) * total_vecs;
    uint64_t v = b_lo + threadIdx.x;
    constexpr uint64_t kStep4 = static_cast<uint64_t>(kThreads) * 4;
    for (; v + 3 * static_cast<uint64_t>(kThreads) < b_hi; v += kStep4) {
      vec_t v0, v1, v2, v3;
      device::ptx::ld_global_16B(v0, uc_slot, off + v);
      device::ptx::ld_global_16B(v1, uc_slot, off + v + kThreads);
      device::ptx::ld_global_16B(v2, uc_slot, off + v + 2 * kThreads);
      device::ptx::ld_global_16B(v3, uc_slot, off + v + 3 * kThreads);
      device::ptx::st_global_16B(v0, dst, off + v);
      device::ptx::st_global_16B(v1, dst, off + v + kThreads);
      device::ptx::st_global_16B(v2, dst, off + v + 2 * kThreads);
      device::ptx::st_global_16B(v3, dst, off + v + 3 * kThreads);
    }
    for (; v < b_hi; v += kThreads) {
      vec_t val;
      device::ptx::ld_global_16B(val, uc_slot, off + v);
      device::ptx::st_global_16B(val, dst, off + v);
    }
  }
}

template <uint32_t kWorldSize>
__global__ void __launch_bounds__(kThreads)
    cp_mnnvl_all_gather_rank_major_kernel(const __grid_constant__ Params params) {
  using vec_t = device::AlignedVector<uint32_t, 4>;

  const auto barrier = AliasSafeMcBarrier(params.sem_local, params.sem_mc, kWorldSize);
  const uint64_t total_vecs = params.shard_bytes >> 4;
  const uint64_t b_lo = (total_vecs * blockIdx.x) / gridDim.x;
  const uint64_t b_hi = (total_vecs * (blockIdx.x + 1)) / gridDim.x;
  const uint64_t mc_bias = static_cast<uint64_t>(params.rank) * total_vecs;

  barrier.arrive_rel_acq();
  __syncthreads();
  fence_proxy_alias();

  for (uint64_t v = b_lo + threadIdx.x; v < b_hi; v += kThreads) {
    vec_t val;
    device::ptx::ld_global_16B(val, params.src, v);
    device::ptx::st_multimem_16B(val, params.slot_mc, mc_bias + v);
  }
  // Order multicast-VA payload stores across the alias proxy before CTA publish.
  fence_proxy_alias();
  __syncthreads();
  barrier.arrive_rel_acq();
  __syncthreads();
  // Order every consumer thread's unicast-VA payload reads across the alias proxy.
  fence_proxy_alias();

  copy_rank_major_slice<kWorldSize>(params.slot_uc, params.dst, total_vecs, b_lo, b_hi);
  // Order unicast-VA payload reads across the alias proxy before the next call's multicast writes.
  fence_proxy_alias();
}

template <uint32_t kWorldSize, bool kRow16Aligned>
SGL_DEVICE void copy_interleaved_slice(
    const uint8_t* __restrict__ uc_slot,
    uint8_t* __restrict__ dst,
    uint64_t row_bytes,
    uint64_t local_rows,
    uint64_t r_lo,
    uint64_t r_hi) {
  const uint64_t shard_bytes = local_rows * row_bytes;
  const uint64_t n_rows = r_hi - r_lo;
  if constexpr (kRow16Aligned) {
    using vec_t = device::AlignedVector<uint32_t, 4>;
    const uint64_t row_vecs = row_bytes >> 4;
    const uint64_t total_work = n_rows * kWorldSize * row_vecs;
    for (uint64_t idx = threadIdx.x; idx < total_work; idx += kThreads) {
      const uint64_t v = idx % row_vecs;
      const uint64_t row_slot = idx / row_vecs;
      const uint32_t src_rank = static_cast<uint32_t>(row_slot % kWorldSize);
      const uint64_t local_r = r_lo + (row_slot / kWorldSize);
      const uint64_t src_vec_off = ((static_cast<uint64_t>(src_rank) * shard_bytes + local_r * row_bytes) >> 4) + v;
      const uint64_t dst_vec_off = (((local_r * kWorldSize + src_rank) * row_bytes) >> 4) + v;
      vec_t val;
      device::ptx::ld_global_16B(val, uc_slot, src_vec_off);
      device::ptx::st_global_16B(val, dst, dst_vec_off);
    }
  } else {
    const uint64_t row_u32 = row_bytes >> 2;
    const uint64_t total_work = n_rows * kWorldSize * row_u32;
    const auto* const src32 = reinterpret_cast<const uint32_t*>(uc_slot);
    auto* const dst32 = reinterpret_cast<uint32_t*>(dst);
    const uint64_t shard_u32 = shard_bytes >> 2;
    for (uint64_t idx = threadIdx.x; idx < total_work; idx += kThreads) {
      const uint64_t w = idx % row_u32;
      const uint64_t row_slot = idx / row_u32;
      const uint32_t src_rank = static_cast<uint32_t>(row_slot % kWorldSize);
      const uint64_t local_r = r_lo + (row_slot / kWorldSize);
      const uint64_t src_off = static_cast<uint64_t>(src_rank) * shard_u32 + local_r * row_u32 + w;
      const uint64_t dst_off = (local_r * kWorldSize + src_rank) * row_u32 + w;
      dst32[dst_off] = src32[src_off];
    }
  }
}

template <uint32_t kWorldSize, bool kRow16Aligned>
__global__ void __launch_bounds__(kThreads)
    cp_mnnvl_all_gather_interleave_kernel(const __grid_constant__ Params params) {
  using vec_t = device::AlignedVector<uint32_t, 4>;

  const auto barrier = AliasSafeMcBarrier(params.sem_local, params.sem_mc, kWorldSize);
  const uint64_t row_bytes = params.row_bytes;
  const uint64_t group_rows = params.row_group;
  const uint64_t group_vecs = (group_rows * row_bytes) >> 4;
  const uint64_t total_groups = params.local_rows / group_rows;
  const uint64_t g_lo = (total_groups * blockIdx.x) / gridDim.x;
  const uint64_t g_hi = (total_groups * (blockIdx.x + 1)) / gridDim.x;
  const uint64_t v_lo = g_lo * group_vecs;
  const uint64_t v_hi = g_hi * group_vecs;
  const uint64_t total_vecs = total_groups * group_vecs;
  const uint64_t mc_bias = static_cast<uint64_t>(params.rank) * total_vecs;

  barrier.arrive_rel_acq();
  __syncthreads();
  fence_proxy_alias();

  for (uint64_t v = v_lo + threadIdx.x; v < v_hi; v += kThreads) {
    vec_t val;
    device::ptx::ld_global_16B(val, params.src, v);
    device::ptx::st_multimem_16B(val, params.slot_mc, mc_bias + v);
  }
  fence_proxy_alias();
  __syncthreads();
  barrier.arrive_rel_acq();
  __syncthreads();
  fence_proxy_alias();

  copy_interleaved_slice<kWorldSize, kRow16Aligned>(
      params.slot_uc, params.dst, row_bytes, params.local_rows, g_lo * group_rows, g_hi * group_rows);
  fence_proxy_alias();
}

}  // namespace device::cp_mnnvl

template <uint32_t kWorldSize>
struct CpMnnvlAllGather {
  using TensorView = tvm::ffi::TensorView;

  static void run_rank_major(
      TensorView src,
      TensorView dst,
      TensorView staging_buf,
      int64_t staging_mc_ptr,
      TensorView sem_buf,
      int64_t sem_mc_ptr,
      int64_t rank,
      int64_t num_blocks) {
    using namespace host;
    namespace d = device::cp_mnnvl;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto shard_bytes_s = SymbolicSize{"shard_bytes"};
    auto dst_bytes_s = SymbolicSize{"dst_bytes"};
    auto buf_bytes_s = SymbolicSize{"buf_bytes"};
    auto sem_bytes_s = SymbolicSize{"sem_bytes"};
    TensorMatcher({shard_bytes_s}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(src);
    TensorMatcher({dst_bytes_s}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(dst);
    TensorMatcher({buf_bytes_s}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(staging_buf);
    TensorMatcher({sem_bytes_s}).with_dtype<uint8_t>().with_device(device).ensure_alignment(128).verify(sem_buf);

    const uint64_t shard_bytes = static_cast<uint64_t>(shard_bytes_s.unwrap());
    const uint64_t dst_bytes = static_cast<uint64_t>(dst_bytes_s.unwrap());
    const uint64_t buf_bytes = static_cast<uint64_t>(buf_bytes_s.unwrap());
    const uint64_t sem_bytes = static_cast<uint64_t>(sem_bytes_s.unwrap());
    CHECK_HOST(shard_bytes > 0 && shard_bytes % 16 == 0) << "shard_bytes must be positive and 16B aligned";
    CHECK_HOST(dst_bytes % kWorldSize == 0 && dst_bytes / kWorldSize == shard_bytes) << "dst_bytes mismatch";
    CHECK_HOST(dst_bytes <= buf_bytes) << "dst_bytes exceeds single-tile staging_buf capacity";
    CHECK_HOST(staging_mc_ptr != 0 && sem_mc_ptr != 0) << "multicast pointers required";
    CHECK_HOST(static_cast<uintptr_t>(staging_mc_ptr) % 16 == 0) << "staging_mc_ptr not 16B aligned";
    CHECK_HOST(static_cast<uintptr_t>(sem_mc_ptr) % 128 == 0) << "sem_mc_ptr not 128B aligned";
    CHECK_HOST(rank >= 0 && rank < static_cast<int64_t>(kWorldSize)) << "invalid rank";
    CHECK_HOST(
        num_blocks > 0 && num_blocks <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) &&
        static_cast<uint64_t>(num_blocks) * sizeof(d::Semaphore) <= sem_bytes)
        << "num_blocks exceeds semaphore buffer";

    const d::Params params{
        .src = static_cast<const uint8_t*>(src.data_ptr()),
        .dst = static_cast<uint8_t*>(dst.data_ptr()),
        .slot_uc = static_cast<uint8_t*>(staging_buf.data_ptr()),
        .slot_mc = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(staging_mc_ptr)),
        .sem_local = static_cast<d::Semaphore*>(sem_buf.data_ptr()),
        .sem_mc = reinterpret_cast<d::Semaphore*>(static_cast<uintptr_t>(sem_mc_ptr)),
        .shard_bytes = shard_bytes,
        .row_bytes = 0,
        .local_rows = 0,
        .row_group = 0,
        .rank = static_cast<uint32_t>(rank),
    };
    LaunchKernel(static_cast<uint32_t>(num_blocks), d::kThreads, device.unwrap())(
        d::cp_mnnvl_all_gather_rank_major_kernel<kWorldSize>, params);
  }

  static void run_interleave(
      TensorView src,
      TensorView dst,
      TensorView staging_buf,
      int64_t staging_mc_ptr,
      TensorView sem_buf,
      int64_t sem_mc_ptr,
      int64_t rank,
      int64_t local_rows,
      int64_t row_bytes,
      int64_t num_blocks) {
    using namespace host;
    namespace d = device::cp_mnnvl;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto shard_bytes_s = SymbolicSize{"shard_bytes"};
    auto dst_bytes_s = SymbolicSize{"dst_bytes"};
    auto buf_bytes_s = SymbolicSize{"buf_bytes"};
    auto sem_bytes_s = SymbolicSize{"sem_bytes"};
    TensorMatcher({shard_bytes_s}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(src);
    TensorMatcher({dst_bytes_s}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(dst);
    TensorMatcher({buf_bytes_s}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(staging_buf);
    TensorMatcher({sem_bytes_s}).with_dtype<uint8_t>().with_device(device).ensure_alignment(128).verify(sem_buf);

    CHECK_HOST(
        local_rows > 0 && local_rows <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) && row_bytes > 0 &&
        row_bytes % 4 == 0)
        << "invalid row geometry";
    const uint64_t shard_bytes = static_cast<uint64_t>(shard_bytes_s.unwrap());
    const uint64_t dst_bytes = static_cast<uint64_t>(dst_bytes_s.unwrap());
    const uint64_t buf_bytes = static_cast<uint64_t>(buf_bytes_s.unwrap());
    const uint64_t sem_bytes = static_cast<uint64_t>(sem_bytes_s.unwrap());
    const uint64_t local_rows_u = static_cast<uint64_t>(local_rows);
    const uint64_t row_bytes_u = static_cast<uint64_t>(row_bytes);
    const uint32_t row_group = static_cast<uint32_t>(16 / std::gcd(row_bytes_u, uint64_t(16)));
    CHECK_HOST(shard_bytes > 0 && shard_bytes % 16 == 0) << "shard_bytes must be positive and 16B aligned";
    CHECK_HOST(local_rows_u % row_group == 0) << "local_rows must be a multiple of row_group";
    // Overflow-free check that shard_bytes == local_rows * row_bytes and dst_bytes == shard_bytes * kWorldSize.
    CHECK_HOST(shard_bytes % local_rows_u == 0 && shard_bytes / local_rows_u == row_bytes_u)
        << "shard_bytes != local_rows * row_bytes";
    CHECK_HOST(dst_bytes % kWorldSize == 0 && dst_bytes / kWorldSize == shard_bytes) << "dst_bytes mismatch";
    CHECK_HOST(dst_bytes <= buf_bytes) << "dst_bytes exceeds single-tile staging_buf capacity";
    CHECK_HOST(staging_mc_ptr != 0 && sem_mc_ptr != 0) << "multicast pointers required";
    CHECK_HOST(static_cast<uintptr_t>(staging_mc_ptr) % 16 == 0) << "staging_mc_ptr not 16B aligned";
    CHECK_HOST(static_cast<uintptr_t>(sem_mc_ptr) % 128 == 0) << "sem_mc_ptr not 128B aligned";
    CHECK_HOST(rank >= 0 && rank < static_cast<int64_t>(kWorldSize)) << "invalid rank";
    CHECK_HOST(
        num_blocks > 0 && num_blocks <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) &&
        static_cast<uint64_t>(num_blocks) * sizeof(d::Semaphore) <= sem_bytes)
        << "num_blocks exceeds semaphore buffer";

    const d::Params params{
        .src = static_cast<const uint8_t*>(src.data_ptr()),
        .dst = static_cast<uint8_t*>(dst.data_ptr()),
        .slot_uc = static_cast<uint8_t*>(staging_buf.data_ptr()),
        .slot_mc = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(staging_mc_ptr)),
        .sem_local = static_cast<d::Semaphore*>(sem_buf.data_ptr()),
        .sem_mc = reinterpret_cast<d::Semaphore*>(static_cast<uintptr_t>(sem_mc_ptr)),
        .shard_bytes = shard_bytes,
        .row_bytes = row_bytes_u,
        .local_rows = static_cast<uint32_t>(local_rows_u),
        .row_group = row_group,
        .rank = static_cast<uint32_t>(rank),
    };
    if (row_bytes_u % 16 == 0) {
      LaunchKernel(static_cast<uint32_t>(num_blocks), d::kThreads, device.unwrap())(
          d::cp_mnnvl_all_gather_interleave_kernel<kWorldSize, true>, params);
    } else {
      LaunchKernel(static_cast<uint32_t>(num_blocks), d::kThreads, device.unwrap())(
          d::cp_mnnvl_all_gather_interleave_kernel<kWorldSize, false>, params);
    }
  }
};

}  // namespace sglang
