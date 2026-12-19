// Pair layout: logical rank r = pair_ranks[2 * c + h] owns shard [r * shard_vecs, (r + 1) * shard_vecs).
#include "ring_simple.cuh"

namespace sglang {

namespace ring_simple {

struct HierShardParams {
  const void* input;
  void* output;
  uint32_t shard_vecs;  // 16-byte vectors per rank shard
  uint32_t half;
  uint32_t accel;
  uint8_t pair_ranks[host::distributed::kMaxWorldSize];  // [2 * c + h] -> logical rank
  HierRingWorkSpace ws;
};

template <typename T, uint32_t kCrossSize, bool kUsePDL>
__global__ __launch_bounds__(kRingSimpleThreads, 1) __attribute__((
    amdgpu_waves_per_eu(1, 2))) void reduce_scatter_hier_ring_kernel(const __grid_constant__ HierShardParams params) {
  using namespace device;
  static_assert(kCrossSize >= 2, "a hier ring needs at least two accelerators");
  static_assert(kRingSimpleThreads % kWarpThreads == 0, "block threads must be whole warps");
  static_assert(kHierCrossWarps < kRingSimpleThreads / kWarpThreads, "need at least one pair warp");
  constexpr uint32_t kVecSize = 16 / (sizeof(T) * 2);
  constexpr uint32_t kWarpVecs = kWarpThreads * kHierRingUnroll;
  using vec_t = AlignedVector<packed_t<T>, kVecSize>;

  const auto& ws = params.ws;
  const uint32_t h = params.half;
  const uint32_t k = params.accel;
  const uint32_t shard_vecs = params.shard_vecs;
  const uint32_t ch = blockIdx.x;
  const uint32_t num_channels = gridDim.x;
  const uint32_t lane_id = threadIdx.x % kWarpThreads;
  const uint32_t warp_id = threadIdx.x / kWarpThreads;
  const uint32_t num_warps = blockDim.x / kWarpThreads;
  const uint64_t slot_mask = ws.num_slots - 1;
  const uint32_t slot_vecs = ws.slot_bytes / 16;
  const uint64_t fifo_bytes = static_cast<uint64_t>(ws.num_slots) * ws.slot_bytes;
  const uint64_t row = static_cast<uint64_t>(ch) * kNumHierFifos * fifo_bytes;
  const auto slot_of = [&](uint8_t* rows, HierFifo fifo, uint64_t p) {
    return rows + row + static_cast<uint64_t>(fifo) * fifo_bytes + (p & slot_mask) * ws.slot_bytes;
  };
  auto& sem = ws.credits[ch];
  auto& x_prev_sem = ws.x_prev_credits[ch];
  auto& x_next_sem = ws.x_next_credits[ch];
  auto& peer_sem = ws.peer_credits[ch];

  PDLWaitPrimary<kUsePDL>();
  uint64_t x_packet = sem.x_packet;
  uint64_t in_packet = sem.in_packet;
  uint64_t x_ready = 0, x_drained = 0, in_ready = 0, in_drained = 0;
  const auto wait_until = [&](uint64_t& seen, const uint64_t* ptr, uint64_t target) {
    while (seen < target) {
      seen = load_acquire_sys(ptr);
      if (seen < target) __builtin_amdgcn_s_sleep(1);
    }
  };
  const auto free_target = [&](uint64_t p) { return p >= ws.num_slots ? p + 1 - ws.num_slots : 0; };

  const auto copy_packs = [&](auto unroll,
                              auto mode,
                              const uint8_t* x_recv,
                              const uint8_t* p_recv,
                              uint8_t* x_send,
                              uint8_t* p_send,
                              uint64_t in_start,
                              uint64_t out_start,
                              uint32_t j) {
    constexpr uint32_t kUnroll = decltype(unroll)::value;
    constexpr uint32_t kStride = kUnroll == 1 ? 1 : kWarpThreads;
    using M = decltype(mode);
    constexpr uint32_t kTerms = M::kRecvX + M::kRecvP + M::kInput;
    static_assert(kTerms > 0);
    const auto in = static_cast<const vec_t*>(params.input) + in_start + j;
    const auto out = static_cast<vec_t*>(params.output) + out_start + j;
    vec_t terms[kUnroll][kTerms];
#pragma unroll
    for (uint32_t u = 0; u < kUnroll; ++u) {
      if constexpr (M::kInput) terms[u][kTerms - 1] = in[u * kStride];
    }
#pragma unroll
    for (uint32_t u = 0; u < kUnroll; ++u) {
      if constexpr (M::kRecvX) ptx::ld_relaxed_16B(terms[u][0], x_recv, j + u * kStride);
      if constexpr (M::kRecvP) ptx::ld_relaxed_16B(terms[u][M::kRecvX], p_recv, j + u * kStride);
    }
    __builtin_amdgcn_sched_barrier(0);
    vec_t vecs[kUnroll];
#pragma unroll
    for (uint32_t u = 0; u < kUnroll; ++u) {
      if constexpr (kTerms == 1) {
        vecs[u] = terms[u][0];
      } else {
        vecs[u] = reduce_vec(terms[u]);
      }
    }
    if constexpr (M::kStoreOut) {
#pragma unroll
      for (uint32_t u = 0; u < kUnroll; ++u)
        out[u * kStride] = vecs[u];
    }
    const auto store_run = [&](uint8_t* slot) {
      const auto at = reinterpret_cast<vec_t*>(slot) + j;
      if constexpr (kUnroll % 8 == 0) {
        ptx::st_relaxed_run_16B<kStride, kUnroll>(vecs, at);
      } else {
#pragma unroll
        for (uint32_t u = 0; u < kUnroll; ++u)
          ptx::st_relaxed_16B(vecs[u], at, u * kStride);
      }
    };
    if constexpr (M::kSendX) store_run(x_send);
    if constexpr (M::kSendP) store_run(p_send);
  };

  const auto copy = [&](auto mode,
                        const uint8_t* x_recv,
                        const uint8_t* p_recv,
                        uint8_t* x_send,
                        uint8_t* p_send,
                        uint64_t in_start,
                        uint64_t out_start,
                        uint32_t n,
                        uint32_t w,
                        uint32_t count) {
    const uint32_t full = n / kWarpVecs * kWarpVecs;
    for (uint32_t base = w * kWarpVecs; base < full; base += count * kWarpVecs) {
      copy_packs(
          std::integral_constant<uint32_t, kHierRingUnroll>{},
          mode,
          x_recv,
          p_recv,
          x_send,
          p_send,
          in_start,
          out_start,
          base + lane_id);
    }
    for (uint32_t j = full + w * kWarpThreads + lane_id; j < n; j += count * kWarpThreads) {
      copy_packs(std::integral_constant<uint32_t, 1>{}, mode, x_recv, p_recv, x_send, p_send, in_start, out_start, j);
    }
  };

  const auto publish = [&] {
    wait_stores_sys();
    __syncthreads();
  };

  const uint64_t shard_vecs64 = shard_vecs;
  const uint64_t channel_vecs =
      div_ceil(div_ceil(shard_vecs64, static_cast<uint64_t>(num_channels)), static_cast<uint64_t>(kWarpVecs)) *
      static_cast<uint64_t>(kWarpVecs);
  const uint64_t channel_start = min(static_cast<uint64_t>(ch) * channel_vecs, shard_vecs64);
  const uint64_t channel_len = min(channel_vecs, shard_vecs64 - channel_start);

  const auto chunk_at = [&](uint32_t s) { return (k + kCrossSize - 1 - s) % kCrossSize; };
  const auto in_off = [&](uint32_t hh, uint32_t c, uint64_t s0) -> uint64_t {
    const uint32_t owner = params.pair_ranks[2 * c + hh];
    return static_cast<uint64_t>(owner) * shard_vecs64 + s0;
  };

  for (uint64_t base = 0; base < channel_len; base += slot_vecs) {
    const uint32_t n = static_cast<uint32_t>(min(static_cast<uint64_t>(slot_vecs), channel_len - base));
    const uint64_t s0 = channel_start + base;

    if (threadIdx.x == 0) wait_until(in_drained, &sem.in_drained, free_target(in_packet));
    __syncthreads();
    copy(
        HierHop<false, false, true, false, false, true>{},
        nullptr,
        nullptr,
        nullptr,
        slot_of(ws.peer, kPairInFifo, in_packet),
        in_off(h ^ 1, chunk_at(0), s0),
        0,
        n,
        warp_id,
        num_warps);
    publish();
    if (threadIdx.x == 0) ptx::store_relaxed_sys(&peer_sem.in_ready, in_packet + 1);

    for (uint32_t s = 0; s < kCrossSize; ++s) {
      const uint32_t c = chunk_at(s);
      const bool recv_x = s > 0;
      const bool send_x = s + 1 < kCrossSize;
      const bool next_in = s + 1 < kCrossSize;
      const uint64_t x_recv_p = x_packet + s - 1;
      const uint64_t x_send_p = x_packet + s;

      if (threadIdx.x == 0) {
        if (next_in) wait_until(in_drained, &sem.in_drained, free_target(in_packet + 1));
        wait_until(in_ready, &sem.in_ready, in_packet + 1);
        if (recv_x) wait_until(x_ready, &sem.x_ready, x_recv_p + 1);
        if (send_x) wait_until(x_drained, &sem.x_drained, free_target(x_send_p));
      }
      __syncthreads();

      const auto x_recv = slot_of(ws.own, kCrossFifo, x_recv_p);
      const auto p_recv = slot_of(ws.own, kPairInFifo, in_packet);
      const auto x_send = slot_of(ws.x_next, kCrossFifo, x_send_p);
      const uint64_t my_in = in_off(h, c, s0);

      if (!send_x) {
        copy(
            HierHop<true, true, true, true, false, false>{},
            x_recv,
            p_recv,
            nullptr,
            nullptr,
            my_in,
            static_cast<uint64_t>(s0),
            n,
            warp_id,
            num_warps);
      } else if (warp_id < kHierCrossWarps) {
        if (s == 0) {
          copy(
              HierHop<false, true, true, false, true, false>{},
              nullptr,
              p_recv,
              x_send,
              nullptr,
              my_in,
              0,
              n,
              warp_id,
              kHierCrossWarps);
        } else {
          copy(
              HierHop<true, true, true, false, true, false>{},
              x_recv,
              p_recv,
              x_send,
              nullptr,
              my_in,
              0,
              n,
              warp_id,
              kHierCrossWarps);
        }
      } else {
        copy(
            HierHop<false, false, true, false, false, true>{},
            nullptr,
            nullptr,
            nullptr,
            slot_of(ws.peer, kPairInFifo, in_packet + 1),
            in_off(h ^ 1, chunk_at(s + 1), s0),
            0,
            n,
            warp_id - kHierCrossWarps,
            num_warps - kHierCrossWarps);
      }

      publish();
      if (threadIdx.x == 0) {
        if (next_in) ptx::store_relaxed_sys(&peer_sem.in_ready, in_packet + 2);
        ptx::store_relaxed_sys(&peer_sem.in_drained, in_packet + 1);
        if (recv_x) ptx::store_relaxed_sys(&x_prev_sem.x_drained, x_recv_p + 1);
        if (send_x) ptx::store_relaxed_sys(&x_next_sem.x_ready, x_send_p + 1);
      }
      in_packet += 1;
    }
    x_packet += (kCrossSize - 1);
  }

  PDLTriggerSecondary<kUsePDL>();
  if (threadIdx.x == 0) {
    sem.x_packet = x_packet;
    sem.in_packet = in_packet;
  }
}

template <uint32_t kCrossSize, bool kUsePDL>
__global__ __launch_bounds__(kRingSimpleThreads, 1) __attribute__((
    amdgpu_waves_per_eu(1, 2))) void all_gather_hier_ring_kernel(const __grid_constant__ HierShardParams params) {
  using namespace device;
  static_assert(kCrossSize >= 2, "a hier ring needs at least two accelerators");
  static_assert(kRingSimpleThreads % kWarpThreads == 0, "block threads must be whole warps");
  static_assert(kHierCrossWarps < kRingSimpleThreads / kWarpThreads, "need at least one pair warp");
  constexpr uint32_t kWarpVecs = kWarpThreads * kHierRingUnroll;
  using vec_t = AlignedVector<uint32_t, 4>;  // raw 16-byte vector (dtype-agnostic)

  const auto& ws = params.ws;
  const uint32_t h = params.half;
  const uint32_t k = params.accel;
  const uint32_t shard_vecs = params.shard_vecs;
  const uint32_t ch = blockIdx.x;
  const uint32_t num_channels = gridDim.x;
  const uint32_t lane_id = threadIdx.x % kWarpThreads;
  const uint32_t warp_id = threadIdx.x / kWarpThreads;
  const uint32_t num_warps = blockDim.x / kWarpThreads;
  const uint64_t slot_mask = ws.num_slots - 1;
  const uint32_t slot_vecs = ws.slot_bytes / 16;
  const uint64_t fifo_bytes = static_cast<uint64_t>(ws.num_slots) * ws.slot_bytes;
  const uint64_t row = static_cast<uint64_t>(ch) * kNumHierFifos * fifo_bytes;
  const auto slot_of = [&](uint8_t* rows, HierFifo fifo, uint64_t p) {
    return rows + row + static_cast<uint64_t>(fifo) * fifo_bytes + (p & slot_mask) * ws.slot_bytes;
  };
  auto& sem = ws.credits[ch];
  auto& x_prev_sem = ws.x_prev_credits[ch];
  auto& x_next_sem = ws.x_next_credits[ch];
  auto& peer_sem = ws.peer_credits[ch];

  PDLWaitPrimary<kUsePDL>();
  uint64_t x_packet = sem.x_packet;
  uint64_t out_packet = sem.out_packet;
  uint64_t x_ready = 0, x_drained = 0, out_ready = 0, out_drained = 0;
  const auto wait_until = [&](uint64_t& seen, const uint64_t* ptr, uint64_t target) {
    while (seen < target) {
      seen = load_acquire_sys(ptr);
      if (seen < target) __builtin_amdgcn_s_sleep(1);
    }
  };
  const auto free_target = [&](uint64_t p) { return p >= ws.num_slots ? p + 1 - ws.num_slots : 0; };

  const auto copy_packs = [&](auto unroll,
                              auto mode,
                              const uint8_t* src_fifo,
                              uint8_t* x_send,
                              uint8_t* p_send,
                              uint64_t in_start,
                              uint64_t out_start,
                              uint32_t j) {
    constexpr uint32_t kUnroll = decltype(unroll)::value;
    constexpr uint32_t kStride = kUnroll == 1 ? 1 : kWarpThreads;
    using M = decltype(mode);
    const auto in = static_cast<const vec_t*>(params.input) + in_start + j;
    const auto out = static_cast<vec_t*>(params.output) + out_start + j;
    vec_t vecs[kUnroll];
    if constexpr (M::kInput) {
#pragma unroll
      for (uint32_t u = 0; u < kUnroll; ++u)
        vecs[u] = in[u * kStride];
    } else {
#pragma unroll
      for (uint32_t u = 0; u < kUnroll; ++u)
        ptx::ld_relaxed_16B(vecs[u], src_fifo, j + u * kStride);
    }
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (M::kStoreOut) {
#pragma unroll
      for (uint32_t u = 0; u < kUnroll; ++u)
        out[u * kStride] = vecs[u];
    }
    const auto store_run = [&](uint8_t* slot) {
      const auto at = reinterpret_cast<vec_t*>(slot) + j;
      if constexpr (kUnroll % 8 == 0) {
        ptx::st_relaxed_run_16B<kStride, kUnroll>(vecs, at);
      } else {
#pragma unroll
        for (uint32_t u = 0; u < kUnroll; ++u)
          ptx::st_relaxed_16B(vecs[u], at, u * kStride);
      }
    };
    if constexpr (M::kSendX) store_run(x_send);
    if constexpr (M::kSendP) store_run(p_send);
  };

  const auto copy = [&](auto mode,
                        const uint8_t* src_fifo,
                        uint8_t* x_send,
                        uint8_t* p_send,
                        uint64_t in_start,
                        uint64_t out_start,
                        uint32_t n,
                        uint32_t w,
                        uint32_t count) {
    const uint32_t full = n / kWarpVecs * kWarpVecs;
    for (uint32_t base = w * kWarpVecs; base < full; base += count * kWarpVecs) {
      copy_packs(
          std::integral_constant<uint32_t, kHierRingUnroll>{},
          mode,
          src_fifo,
          x_send,
          p_send,
          in_start,
          out_start,
          base + lane_id);
    }
    for (uint32_t j = full + w * kWarpThreads + lane_id; j < n; j += count * kWarpThreads) {
      copy_packs(std::integral_constant<uint32_t, 1>{}, mode, src_fifo, x_send, p_send, in_start, out_start, j);
    }
  };

  const auto publish = [&] {
    wait_stores_sys();
    __syncthreads();
  };

  const uint64_t shard_vecs64 = shard_vecs;
  const uint64_t channel_vecs =
      div_ceil(div_ceil(shard_vecs64, static_cast<uint64_t>(num_channels)), static_cast<uint64_t>(kWarpVecs)) *
      static_cast<uint64_t>(kWarpVecs);
  const uint64_t channel_start = min(static_cast<uint64_t>(ch) * channel_vecs, shard_vecs64);
  const uint64_t channel_len = min(channel_vecs, shard_vecs64 - channel_start);

  const auto chunk_at = [&](uint32_t s) { return (k + kCrossSize - s) % kCrossSize; };
  const auto out_off = [&](uint32_t hh, uint32_t c, uint64_t s0) -> uint64_t {
    const uint32_t owner = params.pair_ranks[2 * c + hh];
    return static_cast<uint64_t>(owner) * shard_vecs64 + s0;
  };

  for (uint64_t base = 0; base < channel_len; base += slot_vecs) {
    const uint32_t n = static_cast<uint32_t>(min(static_cast<uint64_t>(slot_vecs), channel_len - base));
    const uint64_t s0 = channel_start + base;

    for (uint32_t s = 0; s < kCrossSize; ++s) {
      const uint32_t c = chunk_at(s);
      const bool recv_x = s > 0;
      const bool send_x = s + 1 < kCrossSize;
      const bool prev_out = s > 0;
      const uint64_t x_recv_p = x_packet + s - 1;
      const uint64_t x_send_p = x_packet + s;

      if (threadIdx.x == 0) {
        if (recv_x) wait_until(x_ready, &sem.x_ready, x_recv_p + 1);
        if (send_x) wait_until(x_drained, &sem.x_drained, free_target(x_send_p));
        wait_until(out_drained, &sem.out_drained, free_target(out_packet));
        if (prev_out) wait_until(out_ready, &sem.out_ready, out_packet);
      }
      __syncthreads();

      const auto x_recv = slot_of(ws.own, kCrossFifo, x_recv_p);
      const auto x_send = slot_of(ws.x_next, kCrossFifo, x_send_p);
      const auto p_send = slot_of(ws.peer, kPairOutFifo, out_packet);
      const uint64_t my_out = out_off(h, c, s0);

      if (s == 0) {
        copy(
            HierHop<false, false, true, true, true, true>{},
            nullptr,
            x_send,
            p_send,
            static_cast<uint64_t>(s0),
            my_out,
            n,
            warp_id,
            num_warps);
      } else if (warp_id < kHierCrossWarps) {
        if (send_x) {
          copy(
              HierHop<true, false, false, true, true, true>{},
              x_recv,
              x_send,
              p_send,
              0,
              my_out,
              n,
              warp_id,
              kHierCrossWarps);
        } else {
          copy(
              HierHop<true, false, false, true, false, true>{},
              x_recv,
              nullptr,
              p_send,
              0,
              my_out,
              n,
              warp_id,
              kHierCrossWarps);
        }
      } else {
        copy(
            HierHop<false, true, false, true, false, false>{},
            slot_of(ws.own, kPairOutFifo, out_packet - 1),
            nullptr,
            nullptr,
            0,
            out_off(h ^ 1, chunk_at(s - 1), s0),
            n,
            warp_id - kHierCrossWarps,
            num_warps - kHierCrossWarps);
      }

      publish();
      if (threadIdx.x == 0) {
        if (recv_x) ptx::store_relaxed_sys(&x_prev_sem.x_drained, x_recv_p + 1);
        if (send_x) ptx::store_relaxed_sys(&x_next_sem.x_ready, x_send_p + 1);
        ptx::store_relaxed_sys(&peer_sem.out_ready, out_packet + 1);
        if (prev_out) ptx::store_relaxed_sys(&peer_sem.out_drained, out_packet);
      }
      out_packet += 1;
    }

    if (threadIdx.x == 0) wait_until(out_ready, &sem.out_ready, out_packet);
    __syncthreads();
    copy(
        HierHop<false, true, false, true, false, false>{},
        slot_of(ws.own, kPairOutFifo, out_packet - 1),
        nullptr,
        nullptr,
        0,
        out_off(h ^ 1, chunk_at(kCrossSize - 1), s0),
        n,
        warp_id,
        num_warps);
    publish();
    if (threadIdx.x == 0) ptx::store_relaxed_sys(&peer_sem.out_drained, out_packet);
    x_packet += (kCrossSize - 1);
  }

  PDLTriggerSecondary<kUsePDL>();
  if (threadIdx.x == 0) {
    sem.x_packet = x_packet;
    sem.out_packet = out_packet;
  }
}

}  // namespace ring_simple

template <typename T, uint32_t kCrossSize, bool kUsePDL>
struct HierRingReduceScatterKernel {
  using TensorView = tvm::ffi::TensorView;

  static void
  run(const host::distributed::HierRingPlaneRef ring_ref,
      const TensorView in,
      const TensorView out,
      const std::vector<int64_t> pair_ranks) {
    using namespace host;
    const auto& ring = *ring_ref.get();
    CHECK_HOST(ring.num_accels == kCrossSize) << ring.num_accels;
    CHECK_HOST(pair_ranks.size() == ring.world_size) << pair_ranks.size();
    CHECK_HOST(in.IsContiguous() && is_type<T>(in.dtype()) && in.device().device_type == kDLGPU);
    CHECK_HOST(out.IsContiguous() && is_type<T>(out.dtype()) && out.device().device_type == kDLGPU);
    CHECK_HOST(in.device().device_id == ring.device_id && out.device().device_id == ring.device_id)
        << "tensor device mismatch with hier ring plane: " << in.device().device_id << ", " << out.device().device_id
        << " vs " << ring.device_id;
    const int64_t out_bytes = static_cast<int64_t>(out.numel() * sizeof(T));
    const int64_t in_bytes = static_cast<int64_t>(in.numel() * sizeof(T));
    CHECK_HOST(out_bytes > 0 && in_bytes == out_bytes * static_cast<int64_t>(ring.world_size))
        << in_bytes << " vs " << out_bytes;
    const uintptr_t in_addr = reinterpret_cast<uintptr_t>(in.data_ptr());
    const uintptr_t out_addr = reinterpret_cast<uintptr_t>(out.data_ptr());
    CHECK_HOST(in_addr % 16 == 0 && out_addr % 16 == 0);
    CHECK_HOST(
        in_addr + static_cast<uintptr_t>(in_bytes) <= out_addr ||
        out_addr + static_cast<uintptr_t>(out_bytes) <= in_addr)
        << "input and output buffers must not overlap";
    CHECK_HOST(out_bytes % 16 == 0);
    const uint32_t shard_vecs = static_cast<uint32_t>(out_bytes / 16);
    CHECK_HOST(int64_t{shard_vecs} * 16 == out_bytes) << out_bytes;

    ring_simple::HierShardParams params{
        .input = in.data_ptr(),
        .output = out.data_ptr(),
        .shard_vecs = shard_vecs,
        .half = ring.half,
        .accel = ring.accel,
        .pair_ranks = {},
        .ws = ring.get_workspace(),
    };
    uint64_t seen_ranks = 0;
    for (uint32_t i = 0; i < ring.world_size; ++i) {
      const int64_t r = pair_ranks[i];
      CHECK_HOST(r >= 0 && r < static_cast<int64_t>(ring.world_size));
      const uint64_t bit = uint64_t{1} << r;
      CHECK_HOST((seen_ranks & bit) == 0) << "duplicate rank in pair_ranks: " << r;
      seen_ranks |= bit;
      params.pair_ranks[i] = static_cast<uint8_t>(r);
    }
    const auto stream = LaunchKernel::resolve_device(in.device());
    LaunchKernel(ring.num_rings, ring_simple::kRingSimpleThreads, stream)
        .enable_pdl(kUsePDL)(ring_simple::reduce_scatter_hier_ring_kernel<T, kCrossSize, kUsePDL>, params);
  }
};

template <uint32_t kCrossSize, bool kUsePDL>
struct HierRingAllGatherKernel {
  using TensorView = tvm::ffi::TensorView;

  static void
  run(const host::distributed::HierRingPlaneRef ring_ref,
      const TensorView in,
      const TensorView out,
      const std::vector<int64_t> pair_ranks) {
    using namespace host;
    const auto& ring = *ring_ref.get();
    CHECK_HOST(ring.num_accels == kCrossSize) << ring.num_accels;
    CHECK_HOST(pair_ranks.size() == ring.world_size) << pair_ranks.size();
    CHECK_HOST(in.IsContiguous() && in.device().device_type == kDLGPU);
    CHECK_HOST(out.IsContiguous() && out.device().device_type == kDLGPU);
    CHECK_HOST(in.device().device_id == ring.device_id && out.device().device_id == ring.device_id)
        << "tensor device mismatch with hier ring plane: " << in.device().device_id << ", " << out.device().device_id
        << " vs " << ring.device_id;
    const int64_t elem_bytes = (in.dtype().bits * in.dtype().lanes) / 8;
    const int64_t out_elem_bytes = (out.dtype().bits * out.dtype().lanes) / 8;
    const int64_t in_bytes = in.numel() * elem_bytes;
    const int64_t out_bytes = out.numel() * out_elem_bytes;
    CHECK_HOST(in_bytes > 0 && out_bytes == in_bytes * static_cast<int64_t>(ring.world_size))
        << out_bytes << " vs " << in_bytes;
    const uintptr_t in_addr = reinterpret_cast<uintptr_t>(in.data_ptr());
    const uintptr_t out_addr = reinterpret_cast<uintptr_t>(out.data_ptr());
    CHECK_HOST(in_addr % 16 == 0 && out_addr % 16 == 0);
    CHECK_HOST(
        in_addr + static_cast<uintptr_t>(in_bytes) <= out_addr ||
        out_addr + static_cast<uintptr_t>(out_bytes) <= in_addr)
        << "input and output buffers must not overlap";
    CHECK_HOST(in_bytes % 16 == 0);
    const uint32_t shard_vecs = static_cast<uint32_t>(in_bytes / 16);
    CHECK_HOST(int64_t{shard_vecs} * 16 == in_bytes) << in_bytes;

    ring_simple::HierShardParams params{
        .input = in.data_ptr(),
        .output = out.data_ptr(),
        .shard_vecs = shard_vecs,
        .half = ring.half,
        .accel = ring.accel,
        .pair_ranks = {},
        .ws = ring.get_workspace(),
    };
    uint64_t seen_ranks = 0;
    for (uint32_t i = 0; i < ring.world_size; ++i) {
      const int64_t r = pair_ranks[i];
      CHECK_HOST(r >= 0 && r < static_cast<int64_t>(ring.world_size));
      const uint64_t bit = uint64_t{1} << r;
      CHECK_HOST((seen_ranks & bit) == 0) << "duplicate rank in pair_ranks: " << r;
      seen_ranks |= bit;
      params.pair_ranks[i] = static_cast<uint8_t>(r);
    }
    const auto stream = LaunchKernel::resolve_device(in.device());
    LaunchKernel(ring.num_rings, ring_simple::kRingSimpleThreads, stream)
        .enable_pdl(kUsePDL)(ring_simple::all_gather_hier_ring_kernel<kCrossSize, kUsePDL>, params);
  }
};

}  // namespace sglang
