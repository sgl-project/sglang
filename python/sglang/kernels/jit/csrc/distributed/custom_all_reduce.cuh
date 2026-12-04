// Custom all-reduce kernels over the decoupled Communicator storage plane.
//
// Four algorithms are provided behind one entry point:
//   - 1shot_push: lamport-style push of local data to every peer's push
//     workspace, then a local polling reduce (best at small sizes).
//   - 2shot_push: the same lamport push, but each chunk goes only to its
//     owner rank, which reduces it and pushes the sum to every other rank.
//     Same traffic as 2shot_pull, with no barriers and no remote loads.
//   - 1shot_pull: every rank reduces all peers' data (from the symmetric pull
//     workspaces, a CUDA-graph pointer table, or a multicast address).
//   - 2shot_pull: reduce-scatter fused with all-gather; each rank reduces its
//     shard in place so every workspace ends up holding the full result.
//
// Unlike the previous implementation, the kernels carry no storage or IPC
// logic: all pointers arrive via the communication planes (owned by Python)
// and the per-call params. The push and pull families take disjoint params,
// so neither carries the other's pointer table into its grid constants.
//
// The pull family reduces over the pull plane's workspaces, which exist
// because this kernel's callers hand it plain tensors: the host stages the
// input in and copies the result back out. Callers that already allocate
// from symmetric memory (the K3 fused paths) reduce in place instead and
// borrow the plane only to barrier on.
#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/communicator.cuh>

#ifdef USE_ROCM
#include "push_inbox.cuh"
#include "two_shot_push_unrolled.cuh"
#endif

#include <tvm/ffi/extra/stl.h>
#include <tvm/ffi/object.h>

#include <cstdint>
#include <cstring>
#include <string>

// Kept out of sgl_kernel/utils.cuh: every JIT build's cache key covers that
// header's contents, so an edit there rebuilds every CUDA kernel.
#ifdef USE_ROCM
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaGetDevice hipGetDevice
#endif

namespace sglang {

using device::distributed::PullWorkSpace, device::distributed::PushWorkSpace;
using host::distributed::CommunicatorRef;

inline constexpr uint32_t kMaxWorldSize = device::distributed::kMaxWorldSize;

template <uint32_t kWorldSize>
struct AllReducePushParams {
  const void* __restrict__ input;
  void* __restrict__ output;
  uint32_t num_vecs;
  uint32_t rank;
  PushWorkSpace<kWorldSize> ws;
};

template <uint32_t kWorldSize>
struct AllReducePullParams {
  void* __restrict__ output;
  uint32_t num_vecs;
  uint32_t rank;
  void* const* __restrict__ graph_params;
  PullWorkSpace<kWorldSize> ws;
};

/// `vec_offset` is a *vector index* and must stay folded into the base pointers
/// here: a typed 32-bit bias becomes one widening multiply-add off a
/// constant-bank base, which ptxas keeps on the uniform datapath, so the whole
/// peer table lives in uniform registers. Biasing `vid` at each access instead,
/// or using a 64-bit byte bias (the uniform datapath has no 64-bit add), makes
/// all `kWorldSize` addresses thread-varying and costs 2shot ~12 registers per
/// thread and ~10% throughput.
template <typename V, uint32_t kWorldSize, bool kUseGraph>
struct LoadStoreImpl {
 public:
  static constexpr uint32_t size() {
    return kWorldSize;
  }
  SGL_DEVICE LoadStoreImpl(const AllReducePullParams<kWorldSize>& params, uint32_t vec_offset = 0) {
    if constexpr (kUseGraph) {
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        m_data[i] = reinterpret_cast<V*>(params.graph_params[i]) + vec_offset;
      }
    } else {
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        m_data[i] = reinterpret_cast<V*>(params.ws.workspaces[i]) + vec_offset;
      }
    }
  }

  SGL_DEVICE void load_reduce(V& vec, uint32_t vid) const {
    V vecs[kWorldSize];
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      vecs[i].load(m_data[i], vid);
    }
    vec = device::reduce_vec(vecs);
  }

  SGL_DEVICE void store_multi(const V& val, uint32_t vid) const {
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      val.store(m_data[i], vid);
    }
  }

 private:
  V* m_data[kWorldSize];
};

template <typename V, uint32_t kWorldSize, bool kUseGraph>
struct MultiCastImpl {
 public:
  static_assert(kUseGraph == false);
  static constexpr uint32_t size() {
    return kWorldSize;
  }

  SGL_DEVICE MultiCastImpl(const AllReducePullParams<kWorldSize>& params, uint32_t vec_offset = 0)
      : m_multicast_ptr(reinterpret_cast<V*>(params.ws.mc_workspace) + vec_offset) {}

  SGL_DEVICE void load_reduce(V& vec, uint32_t vid) const {
    device::ptx::ld_multimem_16B(vec, m_multicast_ptr, vid);
  }

  SGL_DEVICE void store_multi(const V& val, uint32_t vid) const {
    return device::ptx::st_multimem_16B(val, m_multicast_ptr, vid);
  }

 private:
  V* m_multicast_ptr;
};

#define ALL_REDUCE_KERNEL __global__ __launch_bounds__(1024, 1)

inline constexpr uint32_t kSplitFinishCTASize = 128;

template <typename T, uint32_t kWorldSize, bool kUsePDL, bool kMcBcast = false>
ALL_REDUCE_KERNEL void all_reduce_1shot_push_kernel(const __grid_constant__ AllReducePushParams<kWorldSize> params) {
  using namespace device;
  constexpr uint32_t kVecSize = 16 / (sizeof(T) * 2);
  using vec_t = AlignedVector<packed_t<T>, kVecSize>;
  using Lamport = distributed::LamportTrait<T, kVecSize * 2, /*kAtom=*/4>;
  const auto r = params.rank;
  const auto num_vecs = params.num_vecs;
  const auto num_threads = blockDim.x * gridDim.x;
  // Round-robin warps to blocks rather than giving each block a contiguous run.
  // The grid is the plane's fixed default width, so once `num_vecs` stops filling
  // `gridDim * blockDim` a block-major index leaves the tail CTAs with nothing
  // to do; that happens over a whole 2x band of sizes, between the point where
  // `choose_block_size` gives up on 512 and the point where 1024 threads fill
  // the grid again.
  const auto warp_in_block = threadIdx.x / kWarpThreads;
  const auto lane_id = threadIdx.x % kWarpThreads;
  const auto global_warp_id = blockIdx.x + gridDim.x * warp_in_block;
  const auto global_tid = global_warp_id * kWarpThreads + lane_id;
  PDLWaitPrimary<kUsePDL>();
  const auto epoch = distributed::PushEpoch<kWorldSize>{params.ws};

  // push to peer
  if constexpr (kMcBcast) {
    auto* const mc_push_ptr = params.ws.mc_workspace + epoch.slot_offset(r);
    for (auto vid = global_tid; vid < num_vecs; vid += num_threads) {
      vec_t vec;
      vec.load(params.input, vid);
      Lamport::clear_pos_zero(vec.data());
      ptx::st_multimem_16B(vec, mc_push_ptr, vid);
    }
  } else {
    void* push_ptrs[kWorldSize];
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      push_ptrs[i] = epoch.slot_ptr(/*dst=*/i, /*src=*/r);
    }

    for (auto vid = global_tid; vid < num_vecs; vid += num_threads) {
      vec_t vec;
      vec.load(params.input, vid);
      Lamport::clear_pos_zero(vec.data());
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        ptx::st_relaxed_16B(vec, push_ptrs[i], vid);
      }
    }
  }

  // poll from local: linear in source rank, so one base + slot_vecs stride
  const auto poll_base = epoch.slot_ptr(/*dst=*/r);
  const auto slot_vecs = params.ws.slot_bytes / static_cast<uint32_t>(sizeof(vec_t));
  vec_t pos_zero_vec;
  Lamport::fill_pos_zero(pos_zero_vec.data());

  for (auto vid = global_tid; vid < num_vecs; vid += num_threads) {
    if constexpr (kWorldSize <= 8) {
      vec_t vec[kWorldSize];
      do {
        bool has_zero = false;
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          ptx::ld_relaxed_16B(vec[i], poll_base, i * slot_vecs + vid);
        }
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          has_zero |= Lamport::has_pos_zero(vec[i].data());
        }
        if (!has_zero) break;
      } while (true);
      const auto out_vec = reduce_vec(vec);
      out_vec.store(params.output, vid);
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        ptx::st_global_16B(pos_zero_vec, poll_base, i * slot_vecs + vid);
      }
    } else {
      constexpr uint32_t kGroup = 8;
      constexpr uint32_t kNumGroups = div_ceil(kWorldSize, kGroup);
      fp32x2_t acc[kVecSize];
      vec_t vec[kGroup];
#pragma unroll
      for (uint32_t g = 0; g < kNumGroups; ++g) {
        const auto for_each = [&](auto&& fn) {
#pragma unroll
          for (uint32_t j = 0; j < kGroup; ++j) {
            const auto i = g * kGroup + j;
            if (i >= kWorldSize) continue;
            fn(i, j);
          }
        };
        do {
          bool has_zero = false;
          for_each([&](uint32_t i, uint32_t j) { ptx::ld_relaxed_16B(vec[j], poll_base, i * slot_vecs + vid); });
          for_each([&](uint32_t, uint32_t j) { has_zero |= Lamport::has_pos_zero(vec[j].data()); });
          if (!has_zero) break;
        } while (true);
        for_each([&](uint32_t i, uint32_t j) {
#pragma unroll
          for (uint32_t k = 0; k < kVecSize; ++k) {
            const auto [x, y] = cast<fp32x2_t>(vec[j][k]);
            acc[k].x = i == 0 ? x : acc[k].x + x;
            acc[k].y = i == 0 ? y : acc[k].y + y;
          }
          ptx::st_global_16B(pos_zero_vec, poll_base, i * slot_vecs + vid);
        });
      }
      vec_t out_vec;
#pragma unroll
      for (uint32_t k = 0; k < kVecSize; ++k) {
        out_vec[k] = cast<packed_t<T>>(acc[k]);
      }
      out_vec.store(params.output, vid);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  epoch.commit();
}

/// Chunk c of the flat tensor is owned by rank c. A slot (dst, src) holds two
/// `chunk_vecs` halves: [0, chunk) takes src's partial of chunk dst, and
/// [chunk, 2 * chunk) takes src's reduced chunk src. The (r, r) slot is unused:
/// the owner reads its own partial straight from the input.
template <typename T, uint32_t kWorldSize, bool kUsePDL>
ALL_REDUCE_KERNEL void all_reduce_2shot_push_kernel(const __grid_constant__ AllReducePushParams<kWorldSize> params) {
  using namespace device;
  constexpr uint32_t kVecSize = 16 / (sizeof(T) * 2);
  constexpr uint32_t kFan = kWorldSize - 1;
  using vec_t = AlignedVector<packed_t<T>, kVecSize>;
  using Lamport = distributed::LamportTrait<T, kVecSize * 2, /*kAtom=*/4>;
  const auto r = params.rank;
  const auto num_vecs = params.num_vecs;
  const auto chunk_vecs = div_ceil(num_vecs, kWorldSize);
  const auto get_chunk_len = [&](uint32_t c) {  //
    return min(chunk_vecs, num_vecs - min(num_vecs, c * chunk_vecs));
  };
  const auto num_threads = blockDim.x * gridDim.x;
  const auto num_warps = num_threads / kWarpThreads;
  const auto warp_in_block = threadIdx.x / kWarpThreads;
  const auto lane_id = threadIdx.x % kWarpThreads;
  const auto global_warp_id = blockIdx.x + gridDim.x * warp_in_block;
  const auto global_tid = global_warp_id * kWarpThreads + lane_id;

  // peer will cover 0..kWorldSize - 1, except for local rank `r`
  const auto peer = (r + 1 + global_warp_id % kFan) % kWorldSize;
  const auto group_warps = num_warps / kFan + (global_warp_id % kFan < num_warps % kFan ? 1 : 0);
  const auto group_tid = (global_warp_id / kFan) * kWarpThreads + lane_id;
  const auto group_stride = group_warps * kWarpThreads;
  const auto peer_len = get_chunk_len(peer);

  PDLWaitPrimary<kUsePDL>();
  const auto epoch = distributed::PushEpoch<kWorldSize>{params.ws};

  // reduce-scatter: my partial of the peer's chunk to its owner
  {
    const auto push_ptr = epoch.slot_ptr(/*dst=*/peer, /*src=*/r);
    for (auto j = group_tid; j < peer_len; j += group_stride) {
      vec_t vec;
      vec.load(params.input, peer * chunk_vecs + j);
      Lamport::clear_pos_zero(vec.data());
      ptx::st_relaxed_16B(vec, push_ptr, j);
    }
  }

  vec_t pos_zero_vec;
  Lamport::fill_pos_zero(pos_zero_vec.data());

  const auto poll_base = epoch.slot_ptr(/*dst=*/r);
  const auto slot_vecs = params.ws.slot_bytes / static_cast<uint32_t>(sizeof(vec_t));

  // reduce my chunk, keep it and fan it out
  const auto my_len = get_chunk_len(r);
  for (auto j = global_tid; j < my_len; j += num_threads) {
    const auto vid = r * chunk_vecs + j;
    vec_t vec[kWorldSize];
    vec_t local_vec;
    local_vec.load(params.input, vid);
    do {
      bool has_zero = false;
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        if (i != r) ptx::ld_relaxed_16B(vec[i], poll_base, i * slot_vecs + j);
      }
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        has_zero |= ((i != r) & Lamport::has_pos_zero(vec[i].data()));
      }
      if (!has_zero) break;
    } while (true);
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      if (i == r) vec[i] = local_vec;
    }
    auto out_vec = reduce_vec(vec);
    // remap before the local store too, so every rank holds identical bits
    Lamport::clear_pos_zero(out_vec.data());
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      if (i != r) ptx::st_relaxed_16B(out_vec, epoch.slot_ptr(/*dst=*/i, /*src=*/r), chunk_vecs + j);
    }
    out_vec.store(params.output, vid);
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      if (i != r) ptx::st_global_16B(pos_zero_vec, poll_base, i * slot_vecs + j);
    }
  }

  // all-gather: drain the peer's reduced chunk
  {
    const auto poll_ptr = epoch.slot_ptr(/*dst=*/r, /*src=*/peer);
    for (auto j = group_tid; j < peer_len; j += group_stride) {
      vec_t vec;
      do {
        ptx::ld_relaxed_16B(vec, poll_ptr, chunk_vecs + j);
      } while (Lamport::has_pos_zero(vec.data()));
      vec.store(params.output, peer * chunk_vecs + j);
      ptx::st_global_16B(pos_zero_vec, poll_ptr, chunk_vecs + j);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  epoch.commit();
}

/// Split 2-shot Lamport push, phase 1 (scatter): warps stripe across peers so
/// every peer receives tile 0.. simultaneously. Skips self-chunk (r, r).
/// Immediately triggers PDL secondary so the finish kernel overlaps polling.
template <typename T, uint32_t kWorldSize, bool kUsePDL>
__global__ __launch_bounds__(256) void all_reduce_2shot_push_scatter_kernel(
    const __grid_constant__ AllReducePushParams<kWorldSize> params) {
  using namespace device;
  constexpr uint32_t kVecSize = 16 / (sizeof(T) * 2);
  constexpr uint32_t kFan = kWorldSize - 1;
  using vec_t = AlignedVector<packed_t<T>, kVecSize>;
  using Lamport = distributed::LamportTrait<T, kVecSize * 2, /*kAtom=*/4>;
  PDLWaitPrimary<kUsePDL>();
  PDLTriggerSecondary<kUsePDL>();
  const auto epoch = distributed::PushEpoch<kWorldSize>{params.ws};
  const auto r = params.rank;
  const auto num_vecs = params.num_vecs;
  const auto chunk_vecs = div_ceil(num_vecs, kWorldSize);
  const auto num_threads = blockDim.x * gridDim.x;
  const auto num_warps = num_threads / kWarpThreads;
  const auto warp_in_block = threadIdx.x / kWarpThreads;
  const auto lane_id = threadIdx.x % kWarpThreads;
  const auto global_warp_id = blockIdx.x + gridDim.x * warp_in_block;

  const auto peer = (r + 1 + global_warp_id % kFan) % kWorldSize;
  const auto group_warps = num_warps / kFan + (global_warp_id % kFan < num_warps % kFan ? 1 : 0);
  const auto group_tid = (global_warp_id / kFan) * kWarpThreads + lane_id;
  const auto group_stride = group_warps * kWarpThreads;
  const auto peer_len = min(chunk_vecs, num_vecs - min(num_vecs, peer * chunk_vecs));

  const auto push_ptr = epoch.slot_ptr(/*dst=*/peer, /*src=*/r);
  for (auto j = group_tid; j < peer_len; j += group_stride) {
    vec_t vec;
    vec.load(params.input, peer * chunk_vecs + j);
    Lamport::clear_pos_zero(vec.data());
    ptx::st_relaxed_16B(vec, push_ptr, j);
  }
}

/// Split 2-shot Lamport push, phase 2 (finish): fine-grained 128-thread CTAs,
/// one 16B vector per thread, owner CTAs launched first so reduce+broadcast runs
/// as soon as scatter CTAs free SMs. Polls before PDLWaitPrimary; commits epoch
/// after PDLWaitPrimary.
template <typename T, uint32_t kWorldSize, bool kUsePDL, bool kMcBcast>
__global__ __launch_bounds__(kSplitFinishCTASize) void all_reduce_2shot_push_finish_kernel(
    const __grid_constant__ AllReducePushParams<kWorldSize> params) {
  using namespace device;
  constexpr uint32_t kVecSize = 16 / (sizeof(T) * 2);
  constexpr uint32_t kFan = kWorldSize - 1;
  using vec_t = AlignedVector<packed_t<T>, kVecSize>;
  using Lamport = distributed::LamportTrait<T, kVecSize * 2, /*kAtom=*/4>;
  // Safe to read the epoch before PDLWaitPrimary (despite the general rule on
  // EpochCounter in communicator.cuh): the scatter kernel waits at
  // PDLWaitPrimary before triggering us, so any prior epoch.commit() has finished.
  const auto epoch = distributed::PushEpoch<kWorldSize>{params.ws};
  const auto r = params.rank;
  const auto num_vecs = params.num_vecs;
  const auto chunk_vecs = div_ceil(num_vecs, kWorldSize);
  const auto chunk_tiles = div_ceil(chunk_vecs, kSplitFinishCTASize);

  // Owner CTAs take the lowest block indices so they are dispatched before
  // non-owner CTAs that poll for their broadcast.
  uint32_t owner, tile;
  if (blockIdx.x < chunk_tiles) {
    owner = r;
    tile = blockIdx.x;
  } else {
    const auto rem_b = blockIdx.x - chunk_tiles;
    tile = rem_b / kFan;
    const auto p_idx = rem_b - tile * kFan;
    owner = p_idx + (p_idx >= r ? 1 : 0);
  }

  const auto j = tile * kSplitFinishCTASize + threadIdx.x;
  const auto owner_len = min(chunk_vecs, num_vecs - min(num_vecs, owner * chunk_vecs));
  if (j < owner_len) {
    vec_t pos_zero_vec;
    Lamport::fill_pos_zero(pos_zero_vec.data());
    const auto vid = owner * chunk_vecs + j;
    if (owner == r) {
      const auto poll_base = epoch.slot_ptr(/*dst=*/r);
      const auto slot_vecs = params.ws.slot_bytes / static_cast<uint32_t>(sizeof(vec_t));
      vec_t vec[kWorldSize];
      vec_t local_vec;
      local_vec.load(params.input, vid);
      do {
        bool has_zero = false;
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          if (i != r) ptx::ld_relaxed_16B(vec[i], poll_base, i * slot_vecs + j);
        }
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          if (i != r) has_zero |= Lamport::has_pos_zero(vec[i].data());
        }
        if (!has_zero) break;
      } while (true);
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        if (i == r) vec[i] = local_vec;
      }
      auto out_vec = reduce_vec(vec);
      Lamport::clear_pos_zero(out_vec.data());
      if constexpr (kMcBcast) {
        ptx::st_multimem_16B(out_vec, params.ws.mc_workspace + epoch.slot_offset(r), chunk_vecs + j);
      } else {
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          if (i != r) ptx::st_relaxed_16B(out_vec, epoch.slot_ptr(/*dst=*/i, /*src=*/r), chunk_vecs + j);
        }
      }
      out_vec.store(params.output, vid);
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        if (i != r) ptx::st_global_16B(pos_zero_vec, poll_base, i * slot_vecs + j);
      }
      if constexpr (kMcBcast) {
        vec_t got;
        do {
          ptx::ld_relaxed_16B(got, poll_base, r * slot_vecs + chunk_vecs + j);
        } while (Lamport::has_pos_zero(got.data()));
        ptx::st_global_16B(pos_zero_vec, poll_base, r * slot_vecs + chunk_vecs + j);
      }
    } else {
      auto* const src = epoch.slot_ptr(/*dst=*/r, /*src=*/owner);
      vec_t sum;
      do {
        ptx::ld_relaxed_16B(sum, src, chunk_vecs + j);
      } while (Lamport::has_pos_zero(sum.data()));
      sum.store(params.output, vid);
      ptx::st_global_16B(pos_zero_vec, src, chunk_vecs + j);
    }
  }

  PDLWaitPrimary<kUsePDL>();
  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  epoch.commit();
}

template <typename Impl, typename T, uint32_t kWorldSize, bool kUsePDL>
ALL_REDUCE_KERNEL void all_reduce_1shot_pull_kernel(const __grid_constant__ AllReducePullParams<kWorldSize> params) {
  using namespace device;
  constexpr uint32_t kVecSize = 16 / (sizeof(T) * 2);
  using vec_t = AlignedVector<packed_t<T>, kVecSize>;
  const auto num_vecs = params.num_vecs;
  const auto impl = Impl{params};
  PDLWaitPrimary<kUsePDL>();
  const auto barrier = distributed::Barrier<kWorldSize>{params.ws.semaphores.data(), params.rank};
  barrier.arrive_relaxed();
  __syncthreads();

  const auto num_threads = blockDim.x * gridDim.x;
  const auto global_tid = blockIdx.x * blockDim.x + threadIdx.x;
  for (auto vid = global_tid; vid < num_vecs; vid += num_threads) {
    vec_t vec;
    impl.load_reduce(vec, vid);
    vec.store(params.output, vid);
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  barrier.arrive_relaxed();
}

template <typename Impl, typename T, uint32_t kWorldSize, bool kUsePDL, bool kUseMcBarrier = false>
ALL_REDUCE_KERNEL void all_reduce_2shot_pull_kernel(const __grid_constant__ AllReducePullParams<kWorldSize> params) {
  using namespace device;
  constexpr uint32_t kVecSize = 16 / (sizeof(T) * 2);
  using vec_t = AlignedVector<packed_t<T>, kVecSize>;
  const auto num_total_vecs = params.num_vecs;
  const auto avg_vecs = num_total_vecs / kWorldSize;
  const auto rem_vecs = num_total_vecs % kWorldSize;
  const auto num_vecs = avg_vecs + (params.rank < rem_vecs ? 1 : 0);
  const auto vec_offset = params.rank * avg_vecs + min(params.rank, rem_vecs);
  const auto impl = Impl{params, vec_offset};
  PDLWaitPrimary<kUsePDL>();
  if constexpr (kUseMcBarrier) {
    const auto barrier = distributed::McBarrier{params.ws.semaphores[params.rank], params.ws.mc_semaphore, kWorldSize};
    barrier.arrive_relaxed();
  } else {
    const auto barrier = distributed::Barrier<kWorldSize>{params.ws.semaphores.data(), params.rank};
    barrier.arrive_relaxed();
  }
  __syncthreads();

  const auto num_threads = blockDim.x * gridDim.x;
  const auto global_tid = blockIdx.x * blockDim.x + threadIdx.x;
  for (auto vid = global_tid; vid < num_vecs; vid += num_threads) {
    vec_t vec;
    impl.load_reduce(vec, vid);
    impl.store_multi(vec, vid);
  }

  PDLTriggerSecondary<kUsePDL>();
#ifdef USE_ROCM
  // s_barrier does not drain a wave's outstanding stores and the signalling
  // thread's release covers only its own wave, so each wave publishes its own.
  ptx::fence_release_sys();
#endif
  __syncthreads();
  if constexpr (kUseMcBarrier) {
    const auto barrier = distributed::McBarrier{params.ws.semaphores[params.rank], params.ws.mc_semaphore, kWorldSize};
    barrier.arrive_rel_acq();
  } else {
    const auto barrier = distributed::Barrier<kWorldSize>{params.ws.semaphores.data(), params.rank};
    barrier.arrive_rel_acq();
  }
}

template <uint32_t N>
__global__ void memcpy_kernel(void* __restrict__ dst, const void* __restrict__ src, uint32_t num_vecs) {
  static_assert(N % 4 == 0, "at least 4-bytes aligned for uint32_t load/store");
  using vec_t = device::AlignedVector<uint32_t, N / 4>;
  const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();
  if (tid < num_vecs) {
    vec_t vec;
    vec.load(src, tid);
    vec.store(dst, tid);
  }
}

inline auto choose_block_size(uint32_t num_threads) -> uint32_t {
  static const uint32_t kNumSM = [] {
    int device = 0;
    CHECK_CUDA(cudaGetDevice(&device));
    return host::runtime::get_sm_count(device);
  }();
  for (const uint32_t block_size : {128u, 256u, 512u}) {
    if (host::div_ceil(num_threads, block_size) <= kNumSM) return block_size;
  }
  return 1024u;
}

#ifdef USE_ROCM
inline bool is_gfx1250() {
  static const bool kIsGfx1250 = [] {
    int device = 0;
    CHECK_CUDA(cudaGetDevice(&device));
    hipDeviceProp_t prop;
    CHECK_CUDA(hipGetDeviceProperties(&prop, device));
    return std::strncmp(prop.gcnArchName, "gfx1250", 7) == 0;
  }();
  return kIsGfx1250;
}
#endif

template <typename T, uint32_t kWorldSize, bool kUsePDL>
struct AllReduceKernel {
 private:
  using Tensor = tvm::ffi::Tensor;
  using TensorView = tvm::ffi::TensorView;
  using PushParams = AllReducePushParams<kWorldSize>;
  using PullParams = AllReducePullParams<kWorldSize>;
  using vec_t = device::AlignedVector<packed_t<T>, 16 / (sizeof(T) * 2)>;

 public:
  static Tensor
  run(const CommunicatorRef comm_ref,
      const Tensor in,
      const std::string algo,
      const tvm::ffi::Optional<TensorView> graph_params_opt,
      const bool use_multicast) {
    using namespace host;
    const auto& comm = *comm_ref.get();
    CHECK_HOST(algo == "1shot_pull" || algo == "2shot_pull" || algo == "1shot_push" || algo == "2shot_push") << algo;
    CHECK_HOST(comm.get_world_size() == kWorldSize) << comm.get_world_size();
    CHECK_HOST(in.IsContiguous() && is_type<T>(in.dtype()) && in.device().device_type == kDLGPU);
    const auto num_elems_int64 = in.numel();
    const auto num_elems = static_cast<uint32_t>(num_elems_int64);
    const auto nbytes = static_cast<int64_t>(num_elems_int64 * sizeof(T));
    CHECK_HOST(static_cast<int64_t>(num_elems) == num_elems_int64) << num_elems_int64;
    CHECK_HOST(reinterpret_cast<intptr_t>(in.data_ptr()) % 16 == 0 && nbytes % 16 == 0);
    const auto num_vecs = static_cast<uint32_t>(num_elems / (16 / sizeof(T)));
    const auto stream = LaunchKernel::resolve_device(in.device());
    const auto use_graph = graph_params_opt.has_value();

    if (algo == "1shot_push" || algo == "2shot_push") {
      CHECK_HOST(!use_graph && !use_multicast);
      const auto& push = comm.get_push_obj();
      const auto two_shot = algo == "2shot_push";
      Tensor out = ffi::empty_like(in);
      if (num_vecs == 0) return out;
      const auto chunk_vecs = div_ceil(num_vecs, kWorldSize);
      const auto params = PushParams{
          .input = in.data_ptr(),
          .output = out.data_ptr(),
          .num_vecs = num_vecs,
          .rank = push.rank,
          .ws = push.get_workspace<kWorldSize>(two_shot ? int64_t{2} * chunk_vecs * 16 : nbytes),
      };
#ifndef USE_ROCM
      const bool has_mc = params.ws.mc_workspace != nullptr;
      // Multicast broadcast on the push plane wins for large world sizes (W >= 8);
      // at smaller W (e.g. W = 4) unicast is faster.
      const bool mc_bcast = (kWorldSize >= 8) && has_mc;
      // Split 2-shot push (scatter + owner-first 128-thread finish with PDL overlap)
      // beats monolithic 2-shot push up to 16 MiB at W >= 8 and up to 4 MiB at W < 8.
      // Requires PDL for scatter/finish overlap and >1 block (keeps max_push_blocks=1
      // on the single-block monolithic kernel).
      if constexpr (kUsePDL) {
        if (two_shot && push.default_blocks > 1 && nbytes <= 16 * 1024 * 1024 &&
            (kWorldSize >= 8 || nbytes <= 4 * 1024 * 1024)) {
          constexpr uint32_t kScatterThreads = 256u;
          const auto scatter_blocks =
              std::max(push.default_blocks, div_ceil(kWorldSize - 1, kScatterThreads / device::kWarpThreads));
          LaunchKernel(scatter_blocks, kScatterThreads, stream)
              .enable_pdl(kUsePDL)(all_reduce_2shot_push_scatter_kernel<T, kWorldSize, kUsePDL>, params);
          const auto chunk_tiles = div_ceil(chunk_vecs, kSplitFinishCTASize);
          const auto finish = mc_bcast ? all_reduce_2shot_push_finish_kernel<T, kWorldSize, kUsePDL, true>
                                       : all_reduce_2shot_push_finish_kernel<T, kWorldSize, kUsePDL, false>;
          LaunchKernel(kWorldSize * chunk_tiles, kSplitFinishCTASize, stream).enable_pdl(kUsePDL)(finish, params);
          return out;
        }
      }
      const bool one_shot_mc = !two_shot && mc_bcast && nbytes <= 2 * 1024 * 1024;
      const auto kernel = two_shot ? all_reduce_2shot_push_kernel<T, kWorldSize, kUsePDL>
                                   : (one_shot_mc ? all_reduce_1shot_push_kernel<T, kWorldSize, kUsePDL, true>
                                                  : all_reduce_1shot_push_kernel<T, kWorldSize, kUsePDL, false>);
#else
      const auto kernel = two_shot ? all_reduce_2shot_push_kernel<T, kWorldSize, kUsePDL>
                                   : all_reduce_1shot_push_kernel<T, kWorldSize, kUsePDL, false>;
#endif
      auto block_size = choose_block_size(num_vecs);
#ifdef USE_ROCM
      // MI350X: from 128 KB a full block per CU beats the narrower pick for
      // 1shot_push (TP4/6 -4..-8%, TP8 up to -22%); 2shot_push does not gain
      if (!two_shot && num_vecs >= 8192) block_size = 1024u;
      if constexpr (kWorldSize <= 16) {
        // the unrolled kernel gives every peer a warp; smaller grids take the per-vector kernel
        const bool enough_warps = push.default_blocks * (kTwoShotPushThreads / device::kWarpThreads) >= kWorldSize - 1;
        if (two_shot && is_gfx1250() && enough_warps && nbytes >= kTwoShotPushUnrolledMinBytes<kWorldSize>) {
          // single node: one block per CU for the large two-shot push: fewer blocks leave a late rank exposed, and
          // more than one co-resident block per CU is not guaranteed (the Lamport polls would hang)
          const auto num_blocks = kWorldSize <= 8
                                      ? std::max(push.default_blocks, runtime::get_sm_count(in.device().device_id))
                                      : push.default_blocks;
          LaunchKernel(num_blocks, kTwoShotPushThreads, stream)  //
              .enable_pdl(kUsePDL)(all_reduce_2shot_push_unrolled_kernel<T, kWorldSize, kUsePDL, PushParams>, params);
          return out;
        }
      }
#endif
      if (two_shot) {
        // at least `kWorldSize - 1` warps in all, 1 for each peer
        block_size = std::max(block_size, 32u * div_ceil(kWorldSize - 1, push.default_blocks));
      }
      LaunchKernel(push.default_blocks, block_size, stream)  //
          .enable_pdl(kUsePDL)(kernel, params);
      return out;
    }

    const auto& pull = comm.get_pull_obj();
    const auto graph_params = use_graph ? graph_params_opt.value().data_ptr() : nullptr;
    // only 2shot pull + graph mode forces inplace implementation
    const auto is_inplace = use_graph && algo == "2shot_pull";
    Tensor out = is_inplace ? in : ffi::empty_like(in);
    const auto params = PullParams{
        .output = out.data_ptr(),
        .num_vecs = num_vecs,
        .rank = pull.rank,
        .graph_params = static_cast<void* const*>(graph_params),
        // Graph mode reduces over the caller's own registered buffers and only
        // barriers on this plane; the eager modes stage the input through it.
        .ws = pull.get_workspace<kWorldSize>(use_graph ? 0 : nbytes),
    };
    const auto& ws = params.ws;
    CHECK_HOST(!use_multicast || ws.mc_workspace != nullptr) << "multicast needs a plane with an mc workspace";
#ifndef USE_ROCM
    const bool use_mc_barrier = use_multicast && ws.mc_semaphore != nullptr;
#endif

    const auto cuda_memcpy = [&](void* dst, const void* src) {
      if constexpr (SGL_ARCH_HOPPER_OR_GREATER) {  // PDL memcpy is faster
        // based on micro benchmark, only enable when batch size is small + aligned
        constexpr int64_t threshold_MB = SGL_ARCH_BLACKWELL_OR_GREATER ? 1024 : 8;
        if (nbytes % device::kMaxVecBytes == 0 && nbytes <= threshold_MB * 1024 * 1024) {
          const auto copy_kernel = memcpy_kernel<device::kMaxVecBytes>;
          const uint32_t num_copy_vecs = nbytes / device::kMaxVecBytes;
          const uint32_t num_copy_threads = 128u;
          const uint32_t num_copy_blocks = div_ceil(num_copy_vecs, num_copy_threads);
          LaunchKernel(num_copy_blocks, num_copy_threads, stream)
              .enable_pdl(kUsePDL)(copy_kernel, dst, src, num_copy_vecs);
          return;
        }
      }
      // safe fallback to cudaMemcpyAsync for large size or older architecture
      CHECK_CUDA(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDeviceToDevice, stream));
    };
    const uint32_t num_blocks = comm.get_pull_blocks();
    const auto local_workspace = ws.workspaces[pull.rank];

    using LS = LoadStoreImpl<vec_t, kWorldSize, /*kUseGraph=*/false>;
    using LS_GRAPH = LoadStoreImpl<vec_t, kWorldSize, /*kUseGraph=*/true>;
    using MC = MultiCastImpl<vec_t, kWorldSize, /*kUseGraph=*/false>;
    if (algo == "1shot_pull") {
      // first copy to the workspace
      CHECK_HOST(!use_multicast);
      if (!use_graph) cuda_memcpy(local_workspace, in.data_ptr());
      const auto kernel = use_graph ? all_reduce_1shot_pull_kernel<LS_GRAPH, T, kWorldSize, kUsePDL>
                                    : all_reduce_1shot_pull_kernel<LS, T, kWorldSize, kUsePDL>;
      // then launch kernel to reduce and write to output
      LaunchKernel(num_blocks, choose_block_size(num_vecs), stream)  //
          .enable_pdl(kUsePDL)(kernel, params);
    } else /* algo == "2shot_pull" */ {
      const uint32_t avg_vecs = div_ceil(num_vecs, kWorldSize);
      // first copy to the workspace
      if (!use_graph) cuda_memcpy(local_workspace, in.data_ptr());

      // then launch kernel to reduce in the workspace
      if (use_multicast) {
        CHECK_HOST(!use_graph);
#ifndef USE_ROCM
        const auto kernel = use_mc_barrier ? all_reduce_2shot_pull_kernel<MC, T, kWorldSize, kUsePDL, true>
                                           : all_reduce_2shot_pull_kernel<MC, T, kWorldSize, kUsePDL, false>;
#else
        const auto kernel = all_reduce_2shot_pull_kernel<MC, T, kWorldSize, kUsePDL, false>;
#endif
        // NOTE: too much traffic will degrade performance in multicast impl
        constexpr uint32_t kMulticastNumThreads = 512u;
        const auto num_blocks = comm.get_pull_multicast_blocks();
        LaunchKernel(num_blocks, kMulticastNumThreads, stream)  //
            .enable_pdl(kUsePDL)(kernel, params);
      } else {
        const auto kernel = use_graph ? all_reduce_2shot_pull_kernel<LS_GRAPH, T, kWorldSize, kUsePDL, false>
                                      : all_reduce_2shot_pull_kernel<LS, T, kWorldSize, kUsePDL, false>;
        LaunchKernel(num_blocks, choose_block_size(avg_vecs), stream)  //
            .enable_pdl(kUsePDL)(kernel, params);
      }

      // finally copy from the workspace to output
      if (!use_graph) cuda_memcpy(out.data_ptr(), local_workspace);
    }
    return out;
  }

#ifdef USE_ROCM
  /// All-gather along dim 0 into `out` over the gather inbox (push_inbox.cuh):
  /// `inbox` holds every rank's gather inbox, `slot` the packs of a slot.
  static void run_all_gather_inbox(
      const Tensor in,
      const Tensor out,
      const Tensor rounds,
      const tvm::ffi::Array<int64_t> inbox,
      int64_t slot,
      int64_t rank) {
    using namespace host;
    if constexpr (kWorldSize > 8) {
      CHECK_HOST(false) << "the gather inbox takes at most 8 ranks, got " << kWorldSize;
    } else {
      CHECK_HOST(in.IsContiguous() && out.IsContiguous() && in.device().device_type == kDLGPU);
      CHECK_HOST(static_cast<int64_t>(inbox.size()) == kWorldSize) << inbox.size();
      const auto nbytes = in.numel() * static_cast<int64_t>(sizeof(T));
      CHECK_HOST(out.numel() * static_cast<int64_t>(sizeof(T)) == nbytes * kWorldSize);
      CHECK_HOST(reinterpret_cast<intptr_t>(in.data_ptr()) % 16 == 0 && nbytes % 16 == 0);
      CHECK_HOST(reinterpret_cast<intptr_t>(out.data_ptr()) % 16 == 0);
      const auto num_vecs = static_cast<uint32_t>(nbytes / 16);
      CHECK_HOST(num_vecs <= slot && slot % kInboxWave == 0) << num_vecs << " packs exceed a gather slot of " << slot;
      CHECK_HOST(rounds.numel() * kInboxWave >= slot && is_type<int32_t>(rounds.dtype()));
      if (num_vecs == 0) return;
      uint8_t* w[8] = {};
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        w[i] = reinterpret_cast<uint8_t*>(inbox[i]);
      }
      const auto stream = LaunchKernel::resolve_device(in.device());
      const uint32_t threads = gather_block_size(num_vecs);
      const uint32_t blocks = div_ceil(num_vecs, threads);
      const auto r = static_cast<uint32_t>(rank);
      const auto s = static_cast<uint32_t>(slot);
      const auto rounds_ptr = static_cast<uint32_t*>(rounds.data_ptr());
      const auto launch = [&]<uint32_t kBlock>() {
        const auto kernel = num_vecs <= kGatherBatchMaskPacks ? all_gather_inbox_kernel<kWorldSize, kBlock, true>
                                                              : all_gather_inbox_kernel<kWorldSize, kBlock, false>;
        LaunchKernel(blocks, kBlock, stream)(
            kernel,
            in.data_ptr(),
            out.data_ptr(),
            num_vecs,
            rounds_ptr,
            s,
            r,
            w[0],
            w[1],
            w[2],
            w[3],
            w[4],
            w[5],
            w[6],
            w[7]);
      };
      switch (threads) {
        case 64:
          launch.template operator()<64>();
          break;
        case 256:
          launch.template operator()<256>();
          break;
        case 512:
          launch.template operator()<512>();
          break;
        default:
          CHECK_HOST(false) << "no gather kernel for " << threads << " threads";
      }
    }
  }

  /// gfx1250 one-shot / two-shot over the inbox (push_inbox.cuh). `inbox` holds
  /// every rank's inbox address, `slot` the packs a sender's slot holds.
  static Tensor run_inbox(
      const Tensor in,
      const Tensor rounds,
      const tvm::ffi::Array<int64_t> inbox,
      int64_t slot,
      int64_t rank,
      bool two_shot) {
    using namespace host;
    if constexpr (kWorldSize > 8) {
      CHECK_HOST(false) << "the inbox all-reduce takes at most 8 ranks, got " << kWorldSize;
      return in;
    } else {
      CHECK_HOST(in.IsContiguous() && is_type<T>(in.dtype()) && in.device().device_type == kDLGPU);
      CHECK_HOST(static_cast<int64_t>(inbox.size()) == kWorldSize) << inbox.size();
      const auto nbytes = in.numel() * static_cast<int64_t>(sizeof(T));
      CHECK_HOST(reinterpret_cast<intptr_t>(in.data_ptr()) % 16 == 0 && nbytes % 16 == 0);
      const auto num_vecs = static_cast<uint32_t>(nbytes / 16);
      const uint32_t part = two_shot ? div_ceil(num_vecs, kWorldSize) : num_vecs;
      CHECK_HOST(part <= slot && slot % kInboxWave == 0) << part << " packs exceed an inbox slot of " << slot;
      CHECK_HOST(rounds.numel() * kInboxWave >= slot && is_type<int32_t>(rounds.dtype()));
      Tensor out = ffi::empty_like(in);
      if (num_vecs == 0) return out;
      uint8_t* w[8] = {};
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        w[i] = reinterpret_cast<uint8_t*>(inbox[i]);
      }
      const auto stream = LaunchKernel::resolve_device(in.device());
      const uint32_t threads = inbox_block_size(part);
      const uint32_t blocks = div_ceil(part, threads);
      const auto r = static_cast<uint32_t>(rank);
      const auto s = static_cast<uint32_t>(slot);
      const auto rounds_ptr = static_cast<uint32_t*>(rounds.data_ptr());
      const auto launch = [&]<uint32_t kBlock>() {
        if (two_shot) {
          LaunchKernel(blocks, kBlock, stream)(
              all_reduce_2shot_inbox_kernel<T, kWorldSize, kBlock>,
              in.data_ptr(),
              out.data_ptr(),
              num_vecs,
              part,
              rounds_ptr,
              s,
              r,
              w[0],
              w[1],
              w[2],
              w[3],
              w[4],
              w[5],
              w[6],
              w[7]);
        } else {
          LaunchKernel(blocks, kBlock, stream)(
              all_reduce_1shot_inbox_kernel<T, kWorldSize, kBlock>,
              in.data_ptr(),
              out.data_ptr(),
              num_vecs,
              rounds_ptr,
              s,
              r,
              w[0],
              w[1],
              w[2],
              w[3],
              w[4],
              w[5],
              w[6],
              w[7]);
        }
      };
      switch (threads) {
        case 64:
          launch.template operator()<64>();
          break;
        case 256:
          launch.template operator()<256>();
          break;
        case 512:
          launch.template operator()<512>();
          break;
        default:
          CHECK_HOST(false) << "no inbox kernel for " << threads << " threads";
      }
      return out;
    }
  }
#endif
};

}  // namespace sglang
