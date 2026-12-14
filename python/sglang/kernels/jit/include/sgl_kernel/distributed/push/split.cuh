// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
#pragma once

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/distributed/communicator.cuh>
#include <sgl_kernel/distributed/push/epilogue/common.cuh>
#include <sgl_kernel/distributed/push/kernel.cuh>
#include <sgl_kernel/distributed/push/port.cuh>

#include <cstdint>

/// The 1-shot push all-reduce split in two grids (Ergo SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE):
///  - `all_reduce_1shot_push_only`: a narrow grid (1 or 2 CTAs, one cluster) that pushes this rank's whole partial into
///    every rank's slot `rank` of the current phase, the 1-shot kernel's push with its Lamport -0 remap. It reads the
///    phase and commits nothing: on the plane it is "a producer whose paired consumer commits" (`EpochCounter`), so it
///    must run after the plane's previous commit and before its consumer, with no other plane grid in between. It polls
///    nothing and waits for no one, so it can run beside a grid that holds every other SM (MegaMoE) and cannot block
///    it.
///  - `fused_all_reduce_1shot_consume`: the 1-shot kernel without its push: one row per cluster, polls the `kWorldSize`
///    partials of the producer's round, sums them in rank order in fp32 and rounds to bf16 (the 1-shot kernel's bits),
///    runs the epilogue, restores the empty markers and commits once per CTA. The caller must order it after its own
///    rank's producer grid (a stream join): before that, its own partial may never arrive (the producer cannot get an
///    SM while the consumer's CTAs spin) and the producer could read the phase after the commit.

namespace sglang::device::distributed::push {

/// The producer's parameters: this rank's partial as `num_vecs` 16-byte vectors.
template <uint32_t kWorldSize>
struct PushOnlyParams {
  const bf16_t* partial;  // [num_tokens, hidden_size] bf16, row-major
  uint32_t num_vecs;      // num_tokens * hidden_size / 8
  PushWorkSpace<kWorldSize> ws;
  uint32_t rank;
  uint32_t delay_ns;  // start the push this long after the grid starts (0 = at once): keeps it off MegaMoE's dispatch
};

/// Grid `kNumCtas` CTAs of `kNumThreads` (launched as one cluster when kNumCtas > 1, so both CTAs land on one TPC);
/// every thread keeps `kUnroll` vectors in flight: loads first, then their pushes. Vector `v` is the same element
/// range as the consumer's `vid` (`row * kRowVecs + col`), so the slot layout is the 1-shot kernel's.
template <uint32_t kWorldSize, uint32_t kNumCtas, uint32_t kNumThreads, uint32_t kUnroll, bool kMulticast>
__global__ __launch_bounds__(kNumThreads, 1) void all_reduce_1shot_push_only(
    const __grid_constant__ PushOnlyParams<kWorldSize> p) {
  using Vec = VecStorage<bf16_t>;
  constexpr uint32_t kStride = kNumCtas * kNumThreads;
  // launched after a full (stream-join) dependency, never with PDL: the phase read sees the plane's previous commit
  const auto epoch = PushEpoch<kWorldSize>{p.ws};
  const auto offset = epoch.slot_offset(p.rank);
  const auto src = assume_global(p.partial);
  const auto push = [&](uint32_t v, const Vec& x) {
    if constexpr (kMulticast) {
      MulticastPushPort<bf16_t>{p.ws.mc_workspace, offset}.store(v, x);
    } else {
      PushPort<bf16_t, kWorldSize>{p.ws.workspaces.data(), offset}.store(v, x);
    }
  };
  if (p.delay_ns != 0) {
    // Hold the push back while MegaMoE (launched right after this grid) dispatches over NVLink: measured on VR L0
    // (8 ranks, 64/128 rows), a push started with MegaMoE grows its p90 by ~3 us/layer, one started 20 us later
    // ~1.3-1.6.
    uint64_t t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
      __nanosleep(256);
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    } while (t - t0 < p.delay_ns);
  }
  uint32_t v = blockIdx.x * kNumThreads + threadIdx.x;
  for (; v + (kUnroll - 1) * kStride < p.num_vecs; v += kUnroll * kStride) {
    Vec x[kUnroll];
#pragma unroll
    for (uint32_t u = 0; u < kUnroll; ++u) {
      x[u].load(src, v + u * kStride);
    }
#pragma unroll
    for (uint32_t u = 0; u < kUnroll; ++u) {
      push(v + u * kStride, x[u]);
    }
  }
  for (; v < p.num_vecs; v += kStride) {
    Vec x;
    x.load(src, v);
    push(v, x);
  }
}

/// The consumer's parameters: the epilogue's tensors and the plane (no prologue: the partials are already pushed).
template <uint32_t kWorldSize, Epilogue EpilogueT>
struct ConsumeParams {
  typename EpilogueT::Params epilogue;
  PushWorkSpace<kWorldSize> ws;
  uint32_t rank;
};

/// Grid `(rows, kClusterSize)`, cluster `(1, kClusterSize)`, as `fused_all_reduce_1shot`. kTriggerEarly releases the
/// dependent grid right after the PDL wait (as the Triton MoE output norm's PDL_EARLY_TRIGGER does today); the
/// dependent still waits for this whole grid (griddepcontrol.wait), so only its launch moves.
template <
    uint32_t kWorldSize,
    uint32_t kHiddenSize,
    uint32_t kClusterSize,
    bool kUsePDL,
    bool kTriggerEarly,
    uint32_t kOccupancy,
    Epilogue EpilogueT>
__global__ __cluster_dims__(1, kClusterSize, 1)
    __launch_bounds__(RowTile<kHiddenSize, kClusterSize>::kNumThreads, kOccupancy) void fused_all_reduce_1shot_consume(
        const __grid_constant__ ConsumeParams<kWorldSize, EpilogueT> p) {
  using Tile = RowTile<kHiddenSize, kClusterSize>;
  __shared__ typename EpilogueT::template Smem<kClusterSize, Tile::kNumWarps> smem;
  smem.init();

  const auto row = blockIdx.x;
  const auto col = blockIdx.y * Tile::kNumThreads + threadIdx.x;
  const auto vid = row * Tile::kRowVecs + col;

  PDLWaitPrimary<kUsePDL>();
  const auto epoch = PushEpoch<kWorldSize>{p.ws};
  if constexpr (kTriggerEarly) PDLTriggerSecondary<kUsePDL>();
  // after the PDL wait: the epilogue's loads (MegaMoE's routed rows) see the preceding grid's output
  const auto epilogue = EpilogueT{p.epilogue, row, col, vid};

  // every rank's partial, summed in rank order and rounded to bf16: the 1-shot kernel's sum
  const auto poll = PollPort<bf16_t, kWorldSize>{p.ws.workspaces[p.rank] + epoch.slot_offset(), p.ws.slot_bytes};
  const auto x = poll.wait_reduce(vid);

  epilogue.store(x, smem);

  if constexpr (!kTriggerEarly) PDLTriggerSecondary<kUsePDL>();

  // restore the empty markers; every thread has read the epoch before the CTA counts itself in
  poll.reset(vid);
  __syncthreads();
  epoch.commit(blockIdx.x * kClusterSize + blockIdx.y, gridDim.x * kClusterSize);
}

}  // namespace sglang::device::distributed::push
