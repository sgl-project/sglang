// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cstdint>

namespace sglang::ipc_a2a {

// what an expired spin_wait leaves in the timeout words (peer not recorded);
// wait_peers stores its caller's site code plus the peer (ipc_a2a_multi.py)
constexpr int kSpinWaitTimeout = 400;

__device__ __forceinline__ unsigned long long now_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__global__ void spin_wait_kernel(
    volatile int* flag, const int* target, int* timed_out, int* peer_timed_out, unsigned long long budget_ns) {
  int t = *target;
  unsigned long long start = now_ns();
  while (*flag < t) {
    if (now_ns() - start > budget_ns) {
      // both ranks must retire the transport at the same request boundary
      *timed_out = kSpinWaitTimeout;
      *peer_timed_out = kSpinWaitTimeout;
      __threadfence_system();
      return;
    }
  }
  __threadfence_system();
}

__global__ void bump_signal_kernel(int* seq, volatile int* peer_flag) {
  int v = *seq + 1;
  *seq = v;
  __threadfence_system();
  *peer_flag = v;
}

inline void spin_wait(
    tvm::ffi::TensorView flag,
    tvm::ffi::TensorView target,
    tvm::ffi::TensorView timed_out,
    tvm::ffi::TensorView peer_timed_out,
    int64_t budget_ns) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(flag).verify(target).verify(timed_out).verify(
      peer_timed_out);
  LaunchKernel(1, 1, device.unwrap())(
      spin_wait_kernel,
      static_cast<int*>(flag.data_ptr()),
      static_cast<const int*>(target.data_ptr()),
      static_cast<int*>(timed_out.data_ptr()),
      static_cast<int*>(peer_timed_out.data_ptr()),
      static_cast<unsigned long long>(budget_ns));
}

inline void bump_signal(tvm::ffi::TensorView seq, tvm::ffi::TensorView peer_flag) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(seq).verify(peer_flag);
  LaunchKernel(1, 1, device.unwrap())(
      bump_signal_kernel, static_cast<int*>(seq.data_ptr()), static_cast<int*>(peer_flag.data_ptr()));
}

/// \brief Hold the issuing stream until every member's entry (this rank's
/// excepted) of each row of the local int32 [rows, world] array at address
/// `flags` reaches `target` (cyclic compare, so counters may wrap): one launch
/// in place of a stream wait per peer, and unlike a stream wait it can give up.
/// A wait that expires stores `code + member` into `timed_out` unless an
/// earlier one did; once `timed_out` is set, every wait gives up at once (the
/// request fails at its end, so later waits would only add their budgets).
__global__ void wait_peers_kernel(
    int64_t flags, int* timed_out, int rows, int world, int rank, int target, int code, unsigned long long budget_ns) {
  volatile int* expired = timed_out;
  if (*expired != 0) {
    return;
  }
  volatile int* arrived = reinterpret_cast<volatile int*>(flags);
  const unsigned long long start = now_ns();
  for (int i = 0; i < rows * world; ++i) {
    const int m = i % world;
    if (m == rank) {
      continue;
    }
    while (static_cast<int>(static_cast<unsigned>(arrived[i]) - static_cast<unsigned>(target)) < 0) {
      if (*expired != 0) {
        return;
      }
      if (now_ns() - start > budget_ns) {
        atomicCAS(timed_out, 0, code + m);
        __threadfence_system();
        return;
      }
    }
  }
  __threadfence_system();
}

inline void wait_peers(
    tvm::ffi::TensorView timed_out,
    int64_t flags,
    int64_t rows,
    int64_t world,
    int64_t rank,
    int64_t target,
    int64_t code,
    int64_t budget_ns) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(timed_out);
  LaunchKernel(1, 1, device.unwrap())(
      wait_peers_kernel,
      flags,
      static_cast<int*>(timed_out.data_ptr()),
      static_cast<int>(rows),
      static_cast<int>(world),
      static_cast<int>(rank),
      static_cast<int>(target),
      static_cast<int>(code),
      static_cast<unsigned long long>(budget_ns));
}

/// \brief Vectorized 128B-coalesced uint4 (16B) 2-rank fused Peer+Local input
/// split-copy for Q/K/V (equal or unequal S/H/D, supporting strided packed QKV).
/// Reads each token row once from local HBM and writes peer half over NVLink
/// P2P and local half to local HBM simultaneously.
__global__ void __launch_bounds__(256) split_copy_qkv_2rank_kernel(
    const uint4* __restrict__ q_src,
    int64_t q_sb,
    int64_t q_ss,
    int S_q,
    int hv_q,
    int64_t off_q,
    const uint4* __restrict__ k_src,
    int64_t k_sb,
    int64_t k_ss,
    int S_k,
    int hv_k,
    int64_t off_k,
    const uint4* __restrict__ v_src,
    int64_t v_sb,
    int64_t v_ss,
    int S_v,
    int hv_v,
    int64_t off_v,
    uint4* __restrict__ loc_slot,
    uint4* __restrict__ peer_slot,
    int B,
    int rank) {
  const int rows_q = B * S_q;
  const int rows_k = B * S_k;
  int row_id = static_cast<int>(blockIdx.x);

  const uint4* src;
  int64_t sb, ss, dst_base;
  int S, hv;
  if (row_id < rows_q) {
    src = q_src;
    sb = q_sb;
    ss = q_ss;
    S = S_q;
    hv = hv_q;
    dst_base = off_q;
  } else if (row_id < rows_q + rows_k) {
    row_id -= rows_q;
    src = k_src;
    sb = k_sb;
    ss = k_ss;
    S = S_k;
    hv = hv_k;
    dst_base = off_k;
  } else {
    row_id -= (rows_q + rows_k);
    src = v_src;
    sb = v_sb;
    ss = v_ss;
    S = S_v;
    hv = hv_v;
    dst_base = off_v;
  }

  const int b = row_id / S;
  const int s = row_id - b * S;
  const int64_t src_row = static_cast<int64_t>(b) * sb + static_cast<int64_t>(s) * ss;
  const int64_t dst_row = dst_base + (static_cast<int64_t>(b) * (2 * S) + static_cast<int64_t>(rank) * S + s) * hv;

  const uint4* src_peer = src + src_row + static_cast<int64_t>(1 - rank) * hv;
  const uint4* src_loc = src + src_row + static_cast<int64_t>(rank) * hv;
  uint4* dst_peer = peer_slot + dst_row;
  uint4* dst_loc = loc_slot + dst_row;

  for (int i = static_cast<int>(threadIdx.x); i < hv; i += static_cast<int>(blockDim.x)) {
    const uint4 vp = __ldg(src_peer + i);
    const uint4 vl = __ldg(src_loc + i);
    dst_peer[i] = vp;
    dst_loc[i] = vl;
  }
}

/// \brief Vectorized 128B-coalesced uint4 (16B) 2-rank fused Peer+Local output
/// split-copy: x [B, 2*S_local, H_local, D] -> loc/peer [B, S_local, 2*H_local, D].
__global__ void __launch_bounds__(256) split_copy_output_2rank_kernel(
    const uint4* __restrict__ x,
    int64_t x_sb,
    int64_t x_ss,
    uint4* __restrict__ loc_slot,
    uint4* __restrict__ peer_slot,
    int S_local,
    int hv,
    int rank) {
  const int row_id = static_cast<int>(blockIdx.x);
  const int b = row_id / S_local;
  const int s = row_id - b * S_local;

  const int64_t src_peer_row = static_cast<int64_t>(b) * x_sb + static_cast<int64_t>((1 - rank) * S_local + s) * x_ss;
  const int64_t src_loc_row = static_cast<int64_t>(b) * x_sb + static_cast<int64_t>(rank * S_local + s) * x_ss;
  const int64_t dst_row = static_cast<int64_t>(row_id) * (2 * hv) + static_cast<int64_t>(rank) * hv;

  const uint4* sp_peer = x + src_peer_row;
  const uint4* sp_loc = x + src_loc_row;
  uint4* dp_peer = peer_slot + dst_row;
  uint4* dp_loc = loc_slot + dst_row;

  for (int i = static_cast<int>(threadIdx.x); i < hv; i += static_cast<int>(blockDim.x)) {
    const uint4 vp = __ldg(sp_peer + i);
    const uint4 vl = __ldg(sp_loc + i);
    dp_peer[i] = vp;
    dp_loc[i] = vl;
  }
}

inline void split_copy_qkv_2rank(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView v,
    tvm::ffi::TensorView loc_slot,
    tvm::ffi::TensorView peer_slot,
    int64_t q_sb_vec,
    int64_t q_ss_vec,
    int64_t hv_q,
    int64_t k_sb_vec,
    int64_t k_ss_vec,
    int64_t hv_k,
    int64_t off_k_vec,
    int64_t v_sb_vec,
    int64_t v_ss_vec,
    int64_t hv_v,
    int64_t off_v_vec,
    int64_t rank) {
  using namespace host;
  const int B = static_cast<int>(q.shape()[0]);
  const int S_q = static_cast<int>(q.shape()[1]);
  const int S_k = static_cast<int>(k.shape()[1]);
  const int S_v = static_cast<int>(v.shape()[1]);
  const int grid = B * (S_q + S_k + S_v);
  if (grid <= 0) return;
  LaunchKernel(grid, 256, q.device())(
      split_copy_qkv_2rank_kernel,
      static_cast<const uint4*>(q.data_ptr()),
      q_sb_vec,
      q_ss_vec,
      S_q,
      static_cast<int>(hv_q),
      int64_t{0},
      static_cast<const uint4*>(k.data_ptr()),
      k_sb_vec,
      k_ss_vec,
      S_k,
      static_cast<int>(hv_k),
      off_k_vec,
      static_cast<const uint4*>(v.data_ptr()),
      v_sb_vec,
      v_ss_vec,
      S_v,
      static_cast<int>(hv_v),
      off_v_vec,
      static_cast<uint4*>(loc_slot.data_ptr()),
      static_cast<uint4*>(peer_slot.data_ptr()),
      B,
      static_cast<int>(rank));
}

inline void split_copy_output_2rank(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView loc_slot,
    tvm::ffi::TensorView peer_slot,
    int64_t x_sb_vec,
    int64_t x_ss_vec,
    int64_t hv,
    int64_t rank) {
  using namespace host;
  const int B = static_cast<int>(x.shape()[0]);
  const int S_local = static_cast<int>(x.shape()[1]) / 2;
  const int grid = B * S_local;
  if (grid <= 0) return;
  LaunchKernel(grid, 256, x.device())(
      split_copy_output_2rank_kernel,
      static_cast<const uint4*>(x.data_ptr()),
      x_sb_vec,
      x_ss_vec,
      static_cast<uint4*>(loc_slot.data_ptr()),
      static_cast<uint4*>(peer_slot.data_ptr()),
      S_local,
      static_cast<int>(hv),
      static_cast<int>(rank));
}

}  // namespace sglang::ipc_a2a
