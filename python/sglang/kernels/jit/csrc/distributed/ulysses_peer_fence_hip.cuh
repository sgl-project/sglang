// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <hip/hip_runtime.h>

#include <cstdint>

namespace sglang::ulysses_peer {

// One lane per sender. Word zero latches failure across subsequent launches.
__global__ void peer_epoch(uint32_t** inboxes, int rank, uint32_t epoch, uint64_t budget) {
  const int peer = threadIdx.x;
  auto* local = inboxes[rank];
  if (peer == rank || __hip_atomic_load(local, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)) {
    return;
  }
  auto* remote = inboxes[peer];
  __hip_atomic_store(remote + 1 + rank, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  const uint64_t start = wall_clock64();
  // The faster rank can publish the next epoch before we observe this one.
  // Signed distance handles both that case and uint32 rollover.
  while (static_cast<int32_t>(
             __hip_atomic_load(local + 1 + peer, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - epoch) < 0) {
    if (wall_clock64() - start >= budget) {
      __hip_atomic_store(local, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
      __hip_atomic_store(remote, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
      return;
    }
    __builtin_amdgcn_s_sleep(1);
  }
}

inline int64_t ticks_per_ms(int64_t device) {
  int rate = 0;
  host::RuntimeCheck(
      hipDeviceGetAttribute(&rate, hipDeviceAttributeWallClockRate, device) == hipSuccess && rate > 0,
      "Could not query HIP wall clock");
  return rate;
}

inline void fence(tvm::ffi::TensorView inboxes, int64_t rank, int64_t epoch, int64_t budget) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();
  auto peers = SymbolicSize{"ranks"};
  TensorMatcher({peers}).with_dtype<int64_t>().with_device(device).verify(inboxes);
  RuntimeCheck(rank >= 0 && rank < peers.unwrap() && peers.unwrap() <= 16, "Invalid Ulysses rank");
  LaunchKernel(1, peers.unwrap(), device.unwrap())(
      peer_epoch,
      static_cast<uint32_t**>(inboxes.data_ptr()),
      static_cast<int>(rank),
      static_cast<uint32_t>(epoch),
      static_cast<uint64_t>(budget));
}

}  // namespace sglang::ulysses_peer
