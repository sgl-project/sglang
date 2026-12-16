// DeepSeek-V4.1 DP decode: moe_fused_mul_sum (with topk_ids and a shared add) of every
// rank's row block, each block stored straight into its owner's slot of this rank.
// A warp owns kLaneVecs * 32 consecutive 16-byte vectors of one row.
#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/communicator.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/stl.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace sglang {

namespace device::ptx {

/// CTA arrival count. acq_rel so the CTA that takes the last count also holds
/// every earlier CTA's stores; .sys because those stores go to other devices.
SGL_DEVICE uint32_t atomic_add_acq_rel_sys(uint32_t* ptr, uint32_t val) {
  uint32_t old;
  asm volatile("atom.acq_rel.sys.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(ptr), "r"(val) : "memory");
  return old;
}

SGL_DEVICE void store_relaxed_sys(uint32_t* ptr, uint32_t val) {
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
}

}  // namespace device::ptx

template <uint32_t kWorldSize>
struct MoeFusedMulSumP2pScatterParams {
  const bf16_t* inputs;                      // [kWorldSize * rows, top_k, hidden]
  const float* weights;                      // [kWorldSize * rows, top_k]
  const int32_t* ids;                        // [kWorldSize * rows, top_k]; a negative id drops its term
  const bf16_t* shared;                      // [kWorldSize * rows, hidden]; null: routed sum only
  bf16_t* dst[kWorldSize];                   // rank p's [rows, hidden] slot of this rank
  uint32_t* counter;                         // rank-local, zero between launches
  device::distributed::Semaphore* sem_local; // this rank's slot of the dedicated semaphore
  device::distributed::Semaphore* sem_mc;    // its multicast alias; null on one device
  uint32_t rows;
  uint32_t rank;
  float routed_scaling_factor;
};

inline constexpr uint32_t kMoeScatterMaxThreads = 512;
// Arbitrary; each lane computes this many vectors per weight/id load.
inline constexpr uint32_t kMoeScatterLaneVecs = 4;

struct MoeScatterLaunchBounds {
  uint32_t max_threads;
  uint32_t min_blocks;
};

/// Pick `__launch_bounds__(max_threads, min_blocks)` matching the requested
/// grid occupancy so NVCC keeps register usage within the target CTA/SM budget
/// (e.g. <= 128 regs for 2 CTAs/SM @ 256 threads or 1 CTA/SM @ 512 threads,
/// <= 80 regs for 3 CTAs/SM @ 256 threads, <= 64 regs for 4 CTAs/SM @ 256
/// threads or 2 CTAs/SM @ 512 threads) without spilling under oversubscription.
/// When `prefetch_shared` is enabled, cap `min_blocks <= 2` so the extra live
/// registers from hoisting `sh` across `#pragma unroll` `kMoeScatterLaneVecs=4`
/// do not spill to local memory.
inline constexpr MoeScatterLaunchBounds select_moe_scatter_launch_bounds(
    uint32_t threads,
    uint32_t blocks,
    uint32_t num_sms,
    bool prefetch_shared = false) {
  const uint32_t ctas_per_sm = num_sms > 0 ? (blocks + num_sms - 1) / num_sms : 1u;
  if (ctas_per_sm <= 1u) {
    return {threads <= 256u ? 256u : kMoeScatterMaxThreads, 1u};
  }
  if (threads <= 256u) {
    if (prefetch_shared || ctas_per_sm == 2u) return {256u, 2u};
    if (ctas_per_sm == 3u) return {256u, 3u};
    return {256u, 4u};
  }
  return {kMoeScatterMaxThreads, 2u};
}

/**
 * \brief Row block p's weighted sum plus shared, to rank p's slot, for every p.
 *
 * Per element, in moe_fused_mul_sum_kernel's order: the top-k terms accumulate in
 * fp32 (one fma each with kContract, else a rounded product and an add), the sum
 * rounds to bf16, the shared element (when given) is added in fp32 and the result
 * rounds again.
 *
 * Publication: every thread fences its stores to system scope, then thread 0 of
 * each CTA counts in. No CTA waits on another, so a grid that is not co-resident
 * (a second stream holding SMs) still drains. The CTA that takes the last count
 * resets the counter and alone runs the cross-rank barrier; it never triggers PDL
 * dependents, so the next kernel on the stream starts after every rank released.
 *
 * \tparam TopK Terms per row.
 * \tparam Hidden Row width, a multiple of 8 * 32 * kMoeScatterLaneVecs.
 * \tparam kWorldSize Ranks, and row blocks of the input.
 * \tparam kContract Whether a term is one fma, as the reference kernel compiles it.
 * \tparam kPrefetchShared Issue the read-only shared vector load before the TopK
 *         FMA loop to overlap its HBM latency while keeping bitwise-identical math.
 * \tparam kMaxThreads Launch-bounds thread ceiling (>= runtime blockDim.x).
 * \tparam kMinBlocks Launch-bounds minimum resident CTAs per SM.
 */
template <
    int TopK,
    int Hidden,
    uint32_t kWorldSize,
    bool kContract,
    bool kPrefetchShared = false,
    uint32_t kMaxThreads = kMoeScatterMaxThreads,
    uint32_t kMinBlocks = 1>
__global__ __launch_bounds__(kMaxThreads, kMinBlocks) void moe_fused_mul_sum_p2p_scatter_kernel(
    const __grid_constant__ MoeFusedMulSumP2pScatterParams<kWorldSize> p) {
  using namespace device;
  using V = AlignedVector<bf16x2_t, 4>;
  constexpr uint32_t kVecsPerRow = Hidden / 8;
  constexpr uint32_t kSegVecs = kWarpThreads * kMoeScatterLaneVecs;
  constexpr uint32_t kSegsPerRow = kVecsPerRow / kSegVecs;
  static_assert(Hidden % 8 == 0 && kVecsPerRow % kSegVecs == 0 && TopK > 0);

  const uint32_t lane = threadIdx.x % kWarpThreads;
  const uint32_t num_warps = gridDim.x * (blockDim.x / kWarpThreads);
  // Block-fastest, so neighbouring segments are driven by different CTAs.
  const uint32_t global_warp = blockIdx.x + gridDim.x * (threadIdx.x / kWarpThreads);
  const uint32_t num_units = p.rows * kWorldSize * kSegsPerRow;
  const bool scales = p.routed_scaling_factor != 1.0f;

  PDLWaitPrimary<true>();

  for (uint32_t unit = global_warp; unit < num_units; unit += num_warps) {
    const uint32_t seg = unit % kSegsPerRow;
    const uint32_t q = unit / kSegsPerRow;
    // Consecutive units take consecutive targets, own rows last: every link is busy.
    const uint32_t peer = (p.rank + 1 + q % kWorldSize) % kWorldSize;
    const uint32_t row = q / kWorldSize;
    const int64_t src_row = static_cast<int64_t>(peer) * p.rows + row;

    float w[TopK];
    bool valid[TopK];
#pragma unroll
    for (int n = 0; n < TopK; ++n) {
      float b = p.weights[src_row * TopK + n];
      if (scales) b = __fmul_rn(b, p.routed_scaling_factor);
      valid[n] = p.ids[src_row * TopK + n] >= 0;
      w[n] = valid[n] ? b : 0.f;
    }

#pragma unroll
    for (uint32_t m = 0; m < kMoeScatterLaneVecs; ++m) {
      const uint32_t vid = seg * kSegVecs + m * kWarpThreads + lane;
      V sh{};
      if constexpr (kPrefetchShared) {
        if (p.shared != nullptr) {
          sh.load(p.shared + src_row * Hidden, vid);
        }
      }
      float acc[8] = {};
#pragma unroll
      for (int n = 0; n < TopK; ++n) {
        V a;
        // A dropped term still accumulates 0 * 0: -0 becomes +0 as in the reference.
        a.fill(cast<bf16x2_t>(fp32x2_t{0.f, 0.f}));
        if (valid[n]) a.load(p.inputs + (src_row * TopK + n) * Hidden, vid);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const auto v = cast<fp32x2_t>(a[k]);
          if constexpr (kContract) {
            acc[2 * k] = __fmaf_rn(v.x, w[n], acc[2 * k]);
            acc[2 * k + 1] = __fmaf_rn(v.y, w[n], acc[2 * k + 1]);
          } else {
            acc[2 * k] = __fadd_rn(acc[2 * k], __fmul_rn(v.x, w[n]));
            acc[2 * k + 1] = __fadd_rn(acc[2 * k + 1], __fmul_rn(v.y, w[n]));
          }
        }
      }
      V out;
#pragma unroll
      for (int k = 0; k < 4; ++k)
        out[k] = cast<bf16x2_t>(fp32x2_t{acc[2 * k], acc[2 * k + 1]});
      if (p.shared != nullptr) {
        if constexpr (!kPrefetchShared) {
          sh.load(p.shared + src_row * Hidden, vid);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const auto routed = cast<fp32x2_t>(out[k]);
          const auto s = cast<fp32x2_t>(sh[k]);
          out[k] = cast<bf16x2_t>(fp32x2_t{__fadd_rn(routed.x, s.x), __fadd_rn(routed.y, s.y)});
        }
      }
      ptx::st_relaxed_16B(out, p.dst[peer], static_cast<int64_t>(row) * kVecsPerRow + vid);
    }
  }

  __threadfence_system();
  __syncthreads();
  if (threadIdx.x != 0) return;
  if (ptx::atomic_add_acq_rel_sys(p.counter, 1) != gridDim.x - 1) return;
  ptx::store_relaxed_sys(p.counter, 0);
  // McBarrier's release/acquire on slot 0. The fences are nvlink_comm's: the slots
  // and the semaphore are each reached through two virtual addresses.
#if SGL_ARCH_HOPPER_OR_GREATER
  asm volatile("fence.proxy.alias;" ::: "memory");
#endif
  if (p.sem_mc != nullptr) {
    p.sem_mc[0].put_release_multicast();
  } else {
    // No alias (one device standing in for the group): only this rank is counted
    // in, and the caller owes the semaphore the other kWorldSize - 1 arrivals.
    p.sem_local[0].put_release();
  }
#if SGL_ARCH_HOPPER_OR_GREATER
  asm volatile("fence.proxy.alias;" ::: "memory");
#endif
  p.sem_local[0].take_acquire(kWorldSize);
#if SGL_ARCH_HOPPER_OR_GREATER
  asm volatile("fence.proxy.alias;" ::: "memory");
#endif
}

template <int TopK, int Hidden, uint32_t kWorldSize, bool kContract, bool kPrefetchShared = false>
struct MoeFusedMulSumP2pScatter {
  using TensorView = tvm::ffi::TensorView;

  /// Launch width for `rows` rows per rank: capped by `max_blocks`, and no CTA
  /// without a unit. Shapes and boot-uniform args only, so every rank and every
  /// graph replay agree.
  static uint32_t num_blocks(int64_t rows, uint32_t threads, uint32_t max_blocks) {
    constexpr uint32_t kSegsPerRow = (Hidden / 8) / (device::kWarpThreads * kMoeScatterLaneVecs);
    const auto units = static_cast<uint32_t>(rows) * kWorldSize * kSegsPerRow;
    return std::max(1u, std::min(max_blocks, host::div_ceil(units, threads / device::kWarpThreads)));
  }

  template <uint32_t kMaxThreads, uint32_t kMinBlocks>
  static void launch_with_bounds(
      uint32_t blocks,
      uint32_t threads,
      DLDevice device,
      const MoeFusedMulSumP2pScatterParams<kWorldSize>& params) {
    host::LaunchKernel(blocks, threads, device)
        .enable_pdl(true)(
            moe_fused_mul_sum_p2p_scatter_kernel<
                TopK,
                Hidden,
                kWorldSize,
                kContract,
                kPrefetchShared,
                kMaxThreads,
                kMinBlocks>,
            params);
  }

  /**
   * \brief Scatter the weighted sums; returns once every rank's stores are visible.
   * \param inputs [kWorldSize * rows, TopK, Hidden] bf16 expert outputs.
   * \param weights [kWorldSize * rows, TopK] fp32.
   * \param ids [kWorldSize * rows, TopK] int32; a negative id drops its term.
   * \param shared [kWorldSize * rows, Hidden] bf16, added after the sum is rounded;
   *        None stores the rounded routed sum alone.
   * \param outputs kWorldSize [rows, Hidden] bf16 slots: entry p is in rank p's memory.
   * \param counter [1] int32 on the inputs' device, zero between launches.
   * \param semaphore uint8 [>= 128] on the inputs' device: this rank's Semaphore,
   *        used by no other kernel.
   * \param semaphore_mc_ptr Its multicast alias. 0 is for one device standing in for
   *        the group: this rank arrives by unicast and the caller credits the rest.
   * \param rank This rank.
   * \param routed_scaling_factor Scales every weight before it is masked.
   * \param threads Block size, a multiple of 32 up to kMoeScatterMaxThreads.
   * \param max_blocks Cap on the grid width; 0 means one CTA per SM, > num_sms
   *        allows multiple CTAs/SM (non-co-resident safe via atomic counter).
   */
  static void
  run(TensorView inputs,
      TensorView weights,
      TensorView ids,
      tvm::ffi::Optional<TensorView> shared,
      std::vector<TensorView> outputs,
      TensorView counter,
      TensorView semaphore,
      int64_t semaphore_mc_ptr,
      int64_t rank,
      float routed_scaling_factor,
      int64_t threads,
      int64_t max_blocks) {
    using namespace host;
    using device::distributed::Semaphore;
    auto n = SymbolicSize{"num_tokens"};
    auto r = SymbolicSize{"rows"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    TensorMatcher({n, TopK, Hidden}).with_dtype<bf16_t>().with_device(dev).verify(inputs);
    TensorMatcher({n, TopK}).with_dtype<float>().with_device(dev).verify(weights);
    TensorMatcher({n, TopK}).with_dtype<int32_t>().with_device(dev).verify(ids);
    const bf16_t* shared_ptr = nullptr;
    if (shared.has_value()) {
      const auto sh = shared.value();
      TensorMatcher({n, Hidden}).with_dtype<bf16_t>().with_device(dev).verify(sh);
      CHECK_HOST(reinterpret_cast<uintptr_t>(sh.data_ptr()) % 16 == 0) << "BF16 pointers must be 16-byte aligned";
      shared_ptr = static_cast<const bf16_t*>(sh.data_ptr());
    }
    // The barrier words: on the launch device and dense, or the kernel counts in elsewhere.
    TensorMatcher({1}).with_dtype<int32_t>().with_device(dev).verify(counter);
    auto sem_bytes = SymbolicSize{"semaphore_bytes"};
    TensorMatcher({sem_bytes}).with_dtype<uint8_t>().with_device(dev).verify(semaphore);
    RuntimeCheck(sem_bytes.unwrap() >= static_cast<int64_t>(sizeof(Semaphore)), "semaphore needs 128 bytes");
    RuntimeCheck(outputs.size() == kWorldSize, "one output slot per rank");
    for (const auto& out : outputs) {
      TensorMatcher({r, Hidden}).with_dtype<bf16_t>().with_device(dev).verify(out);
      CHECK_HOST(reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0) << "slots must be 16-byte aligned";
    }
    const int64_t rows = r.unwrap();
    RuntimeCheck(n.unwrap() == rows * kWorldSize, "inputs hold one row block per rank");
    RuntimeCheck(rows > 0 && rows <= (int64_t{1} << 20), "rows per rank out of range");
    CHECK_HOST(reinterpret_cast<uintptr_t>(inputs.data_ptr()) % 16 == 0) << "BF16 pointers must be 16-byte aligned";
    CHECK_HOST(reinterpret_cast<uintptr_t>(counter.data_ptr()) % alignof(uint32_t) == 0);
    CHECK_HOST(reinterpret_cast<uintptr_t>(semaphore.data_ptr()) % alignof(Semaphore) == 0);
    CHECK_HOST(semaphore_mc_ptr % static_cast<int64_t>(alignof(Semaphore)) == 0) << "multicast semaphore alias";
    RuntimeCheck(rank >= 0 && rank < static_cast<int64_t>(kWorldSize), "rank out of range");
    RuntimeCheck(threads > 0 && threads % 32 == 0 && threads <= kMoeScatterMaxThreads, "bad block size");
    RuntimeCheck(max_blocks >= 0 && max_blocks <= (int64_t{1} << 20), "max_blocks out of range");
    if constexpr (kPrefetchShared) {
      if (shared_ptr != nullptr) {
        const auto sh_begin = reinterpret_cast<uintptr_t>(shared_ptr);
        const auto sh_end = sh_begin + static_cast<uintptr_t>(rows) * kWorldSize * Hidden * sizeof(bf16_t);
        const auto out_bytes = static_cast<uintptr_t>(rows) * Hidden * sizeof(bf16_t);
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          const auto out_begin = reinterpret_cast<uintptr_t>(outputs[i].data_ptr());
          const auto out_end = out_begin + out_bytes;
          RuntimeCheck(
              sh_end <= out_begin || out_end <= sh_begin,
              "shared buffer must not alias output slots when prefetch_shared is enabled");
        }
      }
    }

    MoeFusedMulSumP2pScatterParams<kWorldSize> params{};
    params.inputs = static_cast<const bf16_t*>(inputs.data_ptr());
    params.weights = static_cast<const float*>(weights.data_ptr());
    params.ids = static_cast<const int32_t*>(ids.data_ptr());
    params.shared = shared_ptr;
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      params.dst[i] = static_cast<bf16_t*>(outputs[i].data_ptr());
    }
    params.counter = static_cast<uint32_t*>(counter.data_ptr());
    params.sem_local = static_cast<Semaphore*>(semaphore.data_ptr());
    params.sem_mc = reinterpret_cast<Semaphore*>(static_cast<uintptr_t>(semaphore_mc_ptr));
    params.rows = static_cast<uint32_t>(rows);
    params.rank = static_cast<uint32_t>(rank);
    params.routed_scaling_factor = routed_scaling_factor;

    const auto device = dev.unwrap();
    const auto num_sms = static_cast<uint32_t>(runtime::get_sm_count(device.device_id));
    const auto threads_u32 = static_cast<uint32_t>(threads);
    const auto cap = max_blocks > 0 ? static_cast<uint32_t>(max_blocks) : num_sms;
    const auto blocks = num_blocks(rows, threads_u32, cap);
    const auto bounds = select_moe_scatter_launch_bounds(threads_u32, blocks, num_sms, kPrefetchShared);
    if (bounds.max_threads == 256u) {
      if (bounds.min_blocks <= 1u) {
        launch_with_bounds<256u, 1u>(blocks, threads_u32, device, params);
      } else if constexpr (kPrefetchShared) {
        launch_with_bounds<256u, 2u>(blocks, threads_u32, device, params);
      } else if (bounds.min_blocks == 2u) {
        launch_with_bounds<256u, 2u>(blocks, threads_u32, device, params);
      } else if (bounds.min_blocks == 3u) {
        launch_with_bounds<256u, 3u>(blocks, threads_u32, device, params);
      } else {
        launch_with_bounds<256u, 4u>(blocks, threads_u32, device, params);
      }
    } else if (bounds.min_blocks >= 2u) {
      launch_with_bounds<kMoeScatterMaxThreads, 2u>(blocks, threads_u32, device, params);
    } else {
      launch_with_bounds<kMoeScatterMaxThreads, 1u>(blocks, threads_u32, device, params);
    }
  }
};

}  // namespace sglang
