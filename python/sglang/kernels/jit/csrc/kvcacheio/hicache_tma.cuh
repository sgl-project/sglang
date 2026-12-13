// HiCache host<->device KV transfer staged through shared memory by the TMA
// bulk-copy engine (sm_90+).
//
// One CTA owns a ring of shared-memory stages. A single loader warp fills
// stages with `cp.async.bulk` (global -> shared, completion counted on an
// mbarrier), which keeps the whole ring in flight with no registers or issue
// slots; the register-staging kernel in hicache.cuh cannot hold enough host
// loads in flight per SM for that. Store warps drain filled stages. Row size is
// a runtime parameter (multiple of 16 B), so one compiled module serves every
// KV shape.
//
// Two hardware facts fix the shape of the kernel (numbers in the PR): every SM
// has a fixed write port to L2, so one CTA cannot exceed it and the block
// quota decides how much of the host link is used; and the TMA unit processes
// bulk ops at a fixed per-op rate, so a source run must move as one op
// (contiguous run -> one 1D bulk copy; strided page run -> one 2D tensor-map
// box), never one op per row. Revisit both if a future part widens the SM
// write port or the TMA op rate.
//
// Work unit ("chunk") = (buffer K|V, layer, run of consecutive positions of the
// index arrays). The loader prefetches the next chunk's indices before blocking
// on the ring so their latency overlaps the wait, and stashes the destination
// indices in smem for the store warps.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/extra/cuda/device_guard.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <limits>
#include <mutex>
#include <vector>

namespace sglang {

namespace device::ptx {

// 2D tiled tensor-map box at element coords (x, y) -> shared::cta.
SGL_DEVICE void bulk_tensor_2d_g2s(void* dst_smem, const CUtensorMap* map, int32_t x, int32_t y, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::
          "r"(to_shared(dst_smem)),
      "l"(map),
      "r"(x),
      "r"(y),
      "r"(to_shared(bar))
      : "memory");
}

// shared::cta -> global, tracked by the issuing thread's bulk group.
SGL_DEVICE void bulk_s2g(void* dst_gmem, const void* src_smem, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst_gmem),
               "r"(to_shared(src_smem)),
               "r"(bytes)
               : "memory");
}

SGL_DEVICE void bulk_commit_group() {
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

// Block until every committed bulk group has finished reading its smem source.
SGL_DEVICE void bulk_wait_group_read_all() {
  asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}

// Same, but the most recent group may still be reading.
SGL_DEVICE void bulk_wait_group_read_one() {
  asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
}

// Block until every committed bulk group has fully landed in global memory.
SGL_DEVICE void bulk_wait_group_all() {
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}

}  // namespace device::ptx

struct HicacheTmaParams {
  // Either a direct base pointer (`*_is_table == false`) or a device array of
  // `num_layers` uint64 base pointers. `v_*` is unused when `has_v == false` (MLA).
  const void* __restrict__ k_src;
  const void* __restrict__ v_src;
  void* __restrict__ k_dst;
  void* __restrict__ v_dst;
  const void* __restrict__ indices_src;
  const void* __restrict__ indices_dst;
  int64_t src_stride;  // bytes between consecutive token rows
  int64_t dst_stride;
  uint32_t row_bytes;            // bytes copied per token row, multiple of 16
  uint32_t length;               // number of token indices
  uint32_t num_layers;           // head groups for the page-unified specialization
  uint64_t units_per_row_magic;  // ceil(2^32 / (row_bytes / 16)); see store loop
  bool src_is_table;
  bool dst_is_table;
  bool has_v;
  // Strided source rows ([K, V] views): one box per chunk instead of one op per row.
  bool has_src_map;
  CUtensorMap src_map[2];
  // Page-unified sources keep a layer's rows contiguous only within each page.
  // The component/layer offset is folded into k_src/v_src by the entry point.
  uint32_t src_page_size = 0;
  int64_t src_page_stride = 0;
  int64_t src_group_stride = 0;
  // Die-spanning placement (null = off). `place` is {next chunk, CTAs kept on
  // die 0, CTAs kept on die 1}, zeroed before each launch; `sm_die` maps %smid
  // to its die.
  uint32_t* place = nullptr;
  const uint8_t* sm_die = nullptr;
  uint32_t ctas_per_die = 0;
};

// Rows of one chunk are spread over the loader lanes; each lane prefetches at
// most this many row indices, which bounds rows per chunk to 32x this.
inline constexpr uint32_t kHicacheTmaRowsPerLane = 4;
inline constexpr uint32_t kHicacheTmaMaxRows = kHicacheTmaRowsPerLane * device::kWarpThreads;
// Tensor-map boxes are limited to 256 elements per dimension; rows are mapped as
// 8-byte elements so this is the widest row a 2D box can cover.
inline constexpr uint32_t kHicacheTmaMaxMapRowBytes = 256 * 8;

// Rows per chunk: largest power of two that fits the stage, so chunks never
// straddle a (power-of-two) page and a page run stays one bulk op.
SGL_DEVICE_HOST constexpr uint32_t hicache_tma_rows_per_chunk(uint32_t stage_bytes, uint32_t row_bytes) {
  uint32_t rows = 1;
  while (rows * 2 <= stage_bytes / row_bytes && rows * 2 <= kHicacheTmaMaxRows)
    rows *= 2;
  return rows;
}

SGL_DEVICE_HOST constexpr uint32_t
hicache_tma_page_unified_rows_per_chunk(uint32_t stage_bytes, uint32_t row_bytes, uint32_t page_size) {
  uint32_t rows = hicache_tma_rows_per_chunk(stage_bytes, row_bytes);
  // Whole-page index runs must not straddle the gaps between layer/component
  // cells, including when a page is smaller than a stage or not a power of two.
  while (page_size % rows != 0)
    rows /= 2;
  return rows;
}

inline constexpr uint32_t kHicacheTmaNoChunk = ~0u;

template <uint32_t kStageBytes, uint32_t kNumStages>
struct HicacheTmaSmem {
  alignas(128) uint8_t stages[kNumStages][kStageBytes];
  int64_t dst_idx[kNumStages][kHicacheTmaMaxRows];  // destination row indices of the staged chunk
  uint32_t dst_run[kNumStages];                     // destination rows form one contiguous span
  uint64_t full[kNumStages];                        // loader -> storers: stage filled (count 1)
  uint64_t empty[kNumStages];                       // storers -> loader: stage drained (count kStoreWarps)
  uint32_t chunk_id[kNumStages];                    // placed mode: chunk staged here; kHicacheTmaNoChunk ends the CTA
  uint32_t keep;                                    // placed mode: this CTA is one of the kept ones
};

template <typename T, uint32_t kStageBytes, uint32_t kNumStages, uint32_t kStoreWarps, bool kPageUnified = false>
__global__ void __launch_bounds__((1 + kStoreWarps) * device::kWarpThreads, 1)
    hicache_tma_transfer_kernel(const __grid_constant__ HicacheTmaParams p) {
#if SGL_ARCH_HOPPER_OR_GREATER
  using namespace device;
  using Smem = HicacheTmaSmem<kStageBytes, kNumStages>;
  extern __shared__ __align__(128) uint8_t smem_raw[];
  auto& smem = *reinterpret_cast<Smem*>(smem_raw);

  const uint32_t warp = threadIdx.x / kWarpThreads;
  const uint32_t lane = threadIdx.x % kWarpThreads;

  if (threadIdx.x == 0) {
    for (uint32_t s = 0; s < kNumStages; ++s) {
      ptx::mbar_init(&smem.full[s], 1);
      ptx::mbar_init(&smem.empty[s], kStoreWarps);
    }
    ptx::fence_barrier_init();
    smem.keep = 1;
    if (p.place != nullptr) {
      // One CTA is launched per SM; the first `ctas_per_die` to start on each die
      // do the transfer and the others return.
      uint32_t smid;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
      smem.keep = atomicAdd(p.place + 1 + (p.sm_die[smid] & 1), 1u) < p.ctas_per_die;
    }
  }
  __syncthreads();
  const bool placed = p.place != nullptr;
  if (!smem.keep) return;

  const uint32_t rows_per_chunk =
      kPageUnified ? hicache_tma_page_unified_rows_per_chunk(kStageBytes, p.row_bytes, p.src_page_size)
                   : hicache_tma_rows_per_chunk(kStageBytes, p.row_bytes);
  const uint32_t token_chunks = div_ceil(p.length, rows_per_chunk);
  const uint32_t num_chunks = (p.has_v ? 2u : 1u) * p.num_layers * token_chunks;
  const T* idx_src = static_cast<const T*>(p.indices_src);
  const T* idx_dst = static_cast<const T*>(p.indices_dst);

  struct ChunkInfo {
    uint32_t t0;     // first index position
    uint32_t rows;   // rows in this chunk
    uint32_t layer;  // head group for page-unified sources
    bool is_v;
  };
  auto describe = [&](uint32_t chunk) {
    const uint32_t tc = chunk % token_chunks;
    const uint32_t rest = chunk / token_chunks;
    const uint32_t t0 = tc * rows_per_chunk;
    return ChunkInfo{t0, min(rows_per_chunk, p.length - t0), rest % p.num_layers, (rest / p.num_layers) != 0};
  };
  auto base_ptr = [&](const void* direct_or_table, bool is_table, uint32_t layer) -> const void* {
    return is_table ? reinterpret_cast<const void*>(static_cast<const uint64_t*>(direct_or_table)[layer])
                    : direct_or_table;
  };
  auto src_offset = [&](T token) -> int64_t {
    const auto index = static_cast<int64_t>(token);
    if constexpr (kPageUnified) {
      return (index / p.src_page_size) * p.src_page_stride + (index % p.src_page_size) * p.row_bytes;
    } else {
      return index * p.src_stride;
    }
  };

  if (warp == 0) {
    // ---- loader: global -> smem ring via TMA bulk copies
    struct Prefetch {
      const void* src_base;
      T src[kHicacheTmaRowsPerLane];  // rows lane, lane + 32, ...
      T dst[kHicacheTmaRowsPerLane];
    };
    auto prefetch = [&](uint32_t chunk) {
      const ChunkInfo c = describe(chunk);
      Prefetch pf;
      if constexpr (kPageUnified) {
        pf.src_base = pointer::offset(c.is_v ? p.v_src : p.k_src, static_cast<int64_t>(c.layer) * p.src_group_stride);
      } else {
        pf.src_base = base_ptr(c.is_v ? p.v_src : p.k_src, p.src_is_table, c.layer);
      }
#pragma unroll
      for (uint32_t k = 0; k < kHicacheTmaRowsPerLane; ++k) {
        const uint32_t r = lane + k * kWarpThreads;
        pf.src[k] = r < c.rows ? idx_src[c.t0 + r] : T{0};
        pf.dst[k] = r < c.rows ? idx_dst[c.t0 + r] : T{0};
      }
      return pf;
    };

    // Placed mode: the kept CTAs take chunks off a shared counter, since which
    // blocks are kept is not known at launch.
    auto claim = [&](uint32_t prev, bool first) -> uint32_t {
      if (!placed) return first ? blockIdx.x : prev + gridDim.x;
      uint32_t got = 0;
      if (lane == 0) got = atomicAdd(p.place, 1u);
      return __shfl_sync(warp::kFullMask, got, 0);
    };
    uint32_t chunk = claim(0, true);
    Prefetch next = chunk < num_chunks ? prefetch(chunk) : Prefetch{};
    for (uint32_t it = 0;; ++it) {
      if (chunk >= num_chunks) {
        if (placed) {
          // Tell the storers, which cannot derive the chunk list, to stop.
          const uint32_t s = it % kNumStages;
          ptx::mbar_wait_parity(&smem.empty[s], ((it / kNumStages) & 1) ^ 1);
          if (lane == 0) {
            smem.chunk_id[s] = kHicacheTmaNoChunk;
            ptx::mbar_arrive(&smem.full[s]);
          }
        }
        break;
      }
      const ChunkInfo c = describe(chunk);
      const Prefetch cur = next;
      const uint32_t this_chunk = chunk;
      chunk = claim(chunk, false);
      if (chunk < num_chunks) next = prefetch(chunk);

      // A run: every row sits at first + r (whole pages in order), on either side.
      const T first = __shfl_sync(warp::kFullMask, cur.src[0], 0);
      const T first_dst = __shfl_sync(warp::kFullMask, cur.dst[0], 0);
      bool run = true, run_dst = true;
#pragma unroll
      for (uint32_t k = 0; k < kHicacheTmaRowsPerLane; ++k) {
        const uint32_t r = lane + k * kWarpThreads;
        run &= r >= c.rows || cur.src[k] == first + static_cast<T>(r);
        run_dst &= r >= c.rows || cur.dst[k] == first_dst + static_cast<T>(r);
      }
      run = __all_sync(warp::kFullMask, run);
      run_dst = __all_sync(warp::kFullMask, run_dst);
      bool contiguous = run && p.src_stride == p.row_bytes;
      if constexpr (kPageUnified) {
        // Arbitrary index lists may start mid-page even though chunk sizes tile
        // pages. Consecutive token ids across a page boundary are not adjacent
        // source rows in this layout.
        const int64_t first_token = static_cast<int64_t>(first);
        contiguous &= first_token / p.src_page_size == (first_token + c.rows - 1) / p.src_page_size;
      }
      const bool boxed = !kPageUnified && run && !contiguous && p.has_src_map;

      const uint32_t s = it % kNumStages;
      ptx::mbar_wait_parity(&smem.empty[s], ((it / kNumStages) & 1) ^ 1);  // fresh ring passes
#pragma unroll
      for (uint32_t k = 0; k < kHicacheTmaRowsPerLane; ++k) {
        const uint32_t r = lane + k * kWarpThreads;
        if (r < c.rows) smem.dst_idx[s][r] = static_cast<int64_t>(cur.dst[k]);
      }
      if (lane == 0) {
        smem.dst_run[s] = run_dst && p.dst_stride == p.row_bytes;
        smem.chunk_id[s] = this_chunk;
      }
      // A box always lands rows_per_chunk rows (out-of-range rows are zero-filled).
      const uint32_t tx_bytes = (boxed ? rows_per_chunk : c.rows) * p.row_bytes;
      if (lane == 0) ptx::mbar_arrive_expect_tx(&smem.full[s], tx_bytes);
      __syncwarp();

      uint8_t* stage = smem.stages[s];
      if (contiguous) {
        if (lane == 0) {
          ptx::cp_async_bulk_g2s(
              stage, pointer::offset(cur.src_base, src_offset(first)), c.rows * p.row_bytes, &smem.full[s]);
        }
      } else if (boxed) {
        if (lane == 0) {
          ptx::bulk_tensor_2d_g2s(stage, &p.src_map[c.is_v ? 1 : 0], 0, static_cast<int32_t>(first), &smem.full[s]);
        }
      } else {
#pragma unroll
        for (uint32_t k = 0; k < kHicacheTmaRowsPerLane; ++k) {
          const uint32_t r = lane + k * kWarpThreads;
          if (r < c.rows) {
            ptx::cp_async_bulk_g2s(
                stage + r * p.row_bytes,
                pointer::offset(cur.src_base, src_offset(cur.src[k])),
                p.row_bytes,
                &smem.full[s]);
          }
        }
      }
    }
  } else {
    // ---- storers: smem ring -> global, 16-byte units interleaved across all
    // store threads. Row addressing comes from the loader-staged dst_idx.
    constexpr uint32_t kUnroll = 4;
    constexpr uint32_t kStoreThreads = kStoreWarps * kWarpThreads;
    constexpr uint32_t kUnitsPerIter = kStoreThreads * kUnroll;
    const uint32_t tid = threadIdx.x - kWarpThreads;
    const uint32_t units_per_row = p.row_bytes / 16;

    // unit -> (row, col) without a hardware divide: magic multiply plus a one-step fixup.
    auto locate = [&](uint32_t u, uint32_t& row, uint32_t& col) {
      row = static_cast<uint32_t>((static_cast<uint64_t>(u) * p.units_per_row_magic) >> 32);
      int32_t rem = static_cast<int32_t>(u - row * units_per_row);
      if (rem < 0) {
        --row;
        rem += units_per_row;
      }
      col = static_cast<uint32_t>(rem);
    };
    auto unit_dst = [&](void* dst_base, const int64_t* dst_idx, uint32_t u) -> uint4* {
      uint32_t row, col;
      locate(u, row, col);
      return static_cast<uint4*>(pointer::offset(dst_base, dst_idx[row] * p.dst_stride, col * 16));
    };

    constexpr uint32_t kNoStage = ~0u;
    uint32_t bulk_pending = kNoStage;  // stage of the last bulk store not yet released (warp 0)
    uint32_t it = 0;
    for (uint32_t chunk = blockIdx.x;; chunk += gridDim.x, ++it) {
      const uint32_t s = it % kNumStages;
      if (placed) {
        ptx::mbar_wait_parity(&smem.full[s], (it / kNumStages) & 1);
        chunk = smem.chunk_id[s];
      }
      if (chunk >= num_chunks) break;
      const ChunkInfo c = describe(chunk);
      void* dst_base;
      if constexpr (kPageUnified) {
        dst_base = pointer::offset(c.is_v ? p.v_dst : p.k_dst, static_cast<int64_t>(c.layer) * p.row_bytes);
      } else {
        dst_base = const_cast<void*>(base_ptr(c.is_v ? p.v_dst : p.k_dst, p.dst_is_table, c.layer));
      }
      const uint32_t n_units = c.rows * units_per_row;
      const uint32_t n_full = n_units - n_units % kUnitsPerIter;
      const uint4* stage = reinterpret_cast<const uint4*>(smem.stages[s]);
      const int64_t* dst_idx = smem.dst_idx[s];

      if (!placed) ptx::mbar_wait_parity(&smem.full[s], (it / kNumStages) & 1);
      if (smem.dst_run[s]) {
        // Contiguous span: one bulk store from store warp 0 runs at the SM's write
        // port; it releases the previous bulk stage once that stage's smem read is
        // done, keeping two stores in flight. The other store warps have nothing
        // to read and release the stage right away.
        if (tid < kWarpThreads) {
          if (lane == 0) {
            ptx::bulk_s2g(pointer::offset(dst_base, dst_idx[0] * p.dst_stride), stage, n_units * 16);
            ptx::bulk_commit_group();
            if (bulk_pending != kNoStage) {
              ptx::bulk_wait_group_read_one();
              ptx::mbar_arrive(&smem.empty[bulk_pending]);
            }
          }
          bulk_pending = s;
        } else if (lane == 0) {
          ptx::mbar_arrive(&smem.empty[s]);
        }
        continue;
      }
      if (tid < kWarpThreads && bulk_pending != kNoStage) {
        if (lane == 0) {
          ptx::bulk_wait_group_read_all();
          ptx::mbar_arrive(&smem.empty[bulk_pending]);
        }
        bulk_pending = kNoStage;
      }
      for (uint32_t u0 = tid; u0 < n_full; u0 += kUnitsPerIter) {
        uint4 v[kUnroll];
        uint4* dst[kUnroll];
#pragma unroll
        for (uint32_t k = 0; k < kUnroll; ++k) {
          v[k] = stage[u0 + k * kStoreThreads];
          dst[k] = unit_dst(dst_base, dst_idx, u0 + k * kStoreThreads);
        }
#pragma unroll
        for (uint32_t k = 0; k < kUnroll; ++k)
          __stcs(dst[k], v[k]);
      }
      for (uint32_t u = n_full + tid; u < n_units; u += kStoreThreads) {
        __stcs(unit_dst(dst_base, dst_idx, u), stage[u]);
      }
      __syncwarp();
      if (lane == 0) ptx::mbar_arrive(&smem.empty[s]);
    }
    if (tid == 0) ptx::bulk_wait_group_all();  // bulk stores must land before the grid completes
    (void)bulk_pending;                        // the final stage is never reused
  }
#endif
}

// Calibration helpers. Both ask for enough shared memory that an SM holds one
// block, so a grid of one block per SM covers every SM. The blocker keeps its SM
// until `release` is set, except on the SMs marked free.
__global__ void hicache_tma_blocker_kernel(const uint32_t* release, const uint8_t* sm_free, uint32_t* started) {
  extern __shared__ uint8_t smem_raw[];
  uint32_t smid;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  smem_raw[0] = 1;
  atomicAdd(started, 1u);
  if (sm_free[smid]) return;
  while (*static_cast<const volatile uint32_t*>(release) == 0)
    __nanosleep(20000);
}

__global__ void hicache_tma_clock_kernel(uint64_t* clock_of_sm) {
  extern __shared__ uint8_t smem_raw[];
  uint32_t smid;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  uint64_t clock;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(clock));
  smem_raw[0] = 1;
  clock_of_sm[smid] = clock;
  for (int i = 0; i < 200; ++i)
    __nanosleep(100000);  // hold the SM until every block has started
}

template <uint32_t kStageBytes, uint32_t kNumStages, uint32_t kStoreWarps, uint32_t kBlockQuota>
struct HiCacheTmaKernel {
  using Smem = HicacheTmaSmem<kStageBytes, kNumStages>;
  static_assert(kStageBytes % 128 == 0, "stage must stay 128-byte aligned for bulk copies");
  static_assert(kNumStages >= 3 && kStoreWarps >= 1, "two bulk stores in flight plus one loading stage");
  static constexpr uint32_t kThreads = (1 + kStoreWarps) * device::kWarpThreads;

  template <typename T, bool kPageUnified = false>
  static constexpr auto kernel = hicache_tma_transfer_kernel<T, kStageBytes, kNumStages, kStoreWarps, kPageUnified>;

  static uint32_t rows_per_chunk(uint32_t row_bytes) {
    return hicache_tma_rows_per_chunk(kStageBytes, row_bytes);
  }

  // Whether the device can hold the smem ring in one CTA; sm_90+ parts with
  // small opt-in shared memory (consumer Blackwell) must keep the register kernel.
  static bool fits_device(int64_t device_id) {
    int max_smem = 0;
    host::RuntimeDeviceCheck(
        cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, static_cast<int>(device_id)));
    return static_cast<std::size_t>(max_smem) >= sizeof(Smem);
  }

  // ceil(2^32 / units_per_row): (u * magic) >> 32 overestimates u / units_per_row
  // by at most one for the unit counts a stage can hold; the kernel fixes that up.
  static uint64_t units_per_row_magic(uint32_t row_bytes) {
    const uint64_t upr = row_bytes / 16;
    return ((uint64_t{1} << 32) + upr - 1) / upr;
  }

  static auto encode_tiled_fn() -> PFN_cuTensorMapEncodeTiled_v12000 {
    static const auto fn = [] {
      void* sym = nullptr;
      cudaDriverEntryPointQueryResult status;
      host::RuntimeDeviceCheck(
          cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &status));
      host::RuntimeCheck(status == cudaDriverEntryPointSuccess && sym != nullptr, "cuTensorMapEncodeTiled unavailable");
      return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(sym);
    }();
    return fn;
  }

  // 2D view of a strided row buffer: [rows][row_bytes / 8] uint64 elements with
  // pitch `stride_bytes`; one box covers rows_per_chunk consecutive rows.
  static void encode_src_map(CUtensorMap* map, const void* base, int64_t num_rows, uint32_t row_bytes, int64_t stride) {
    const cuuint64_t gdim[2] = {row_bytes / 8, static_cast<cuuint64_t>(num_rows)};
    const cuuint64_t gstride[1] = {static_cast<cuuint64_t>(stride)};
    const cuuint32_t box[2] = {row_bytes / 8, rows_per_chunk(row_bytes)};
    const cuuint32_t estride[2] = {1, 1};
    const CUresult res = encode_tiled_fn()(
        map,
        CU_TENSOR_MAP_DATA_TYPE_UINT64,
        2,
        const_cast<void*>(base),
        gdim,
        gstride,
        box,
        estride,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    host::RuntimeCheck(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(res));
  }

  // ---- die-spanning placement
  //
  // Measured on B200 (two dies): the SMs of one die together read strided pinned
  // host rows at ~37-45 GB/s whatever their number, while CTAs on both dies reach
  // the host link (~52 GB/s). The scheduler usually puts the first few CTAs of a
  // launch on one die, so with a placement the launch is spread over both.

  struct Placement {
    uint32_t* ring = nullptr;  // kPlaceSlots x 4 words; one slot per launch
    const uint8_t* sm_die = nullptr;
    uint32_t num_sms = 0;
  };
  // Arbitrary: a slot is reused after this many launches, far more than a stream queues.
  static constexpr uint32_t kPlaceSlots = 4096;

  struct PlacementTable {
    std::mutex mu;
    std::array<Placement, host::runtime::kNumStaticMaxDevice> tab;
    std::array<std::atomic<bool>, host::runtime::kNumStaticMaxDevice> on{};
  };
  static PlacementTable& placement_table() {
    static PlacementTable t;
    return t;
  }

  static Placement placement(DLDevice device) {
    auto& t = placement_table();
    const auto id = static_cast<std::size_t>(device.device_id);
    if (id >= t.tab.size() || !t.on[id].load(std::memory_order_acquire)) return {};
    std::lock_guard<std::mutex> lock(t.mu);
    return t.tab[id];
  }

  // Empty `host_die` turns placement off. Earlier device buffers are kept: a
  // launch in flight may still read them.
  static bool set_placement(int device_id, const std::vector<uint8_t>& host_die) {
    auto& t = placement_table();
    const auto id = static_cast<std::size_t>(device_id);
    if (id >= t.tab.size()) return false;
    Placement made;
    if (!host_die.empty()) {
      // The buffers must live on `device_id`, whichever device is current.
      const tvm::ffi::CUDADeviceGuard guard(device_id);
      void* sm_die = nullptr;
      void* ring = nullptr;
      host::RuntimeDeviceCheck(cudaMalloc(&sm_die, host_die.size()));
      host::RuntimeDeviceCheck(cudaMemcpy(sm_die, host_die.data(), host_die.size(), cudaMemcpyHostToDevice));
      host::RuntimeDeviceCheck(cudaMalloc(&ring, kPlaceSlots * 4 * sizeof(uint32_t)));
      made = Placement{
          static_cast<uint32_t*>(ring), static_cast<const uint8_t*>(sm_die), static_cast<uint32_t>(host_die.size())};
    }
    std::lock_guard<std::mutex> lock(t.mu);
    t.tab[id] = made;
    t.on[id].store(made.ring != nullptr, std::memory_order_release);
    return made.ring != nullptr;
  }

  // Die of each SM, measured with the transfer `params` (empty when it shows no
  // per-die limit). SMs are grouped by their %clock64 counter. The transfer is
  // timed with its CTAs pinned to 2 SMs of the first group plus 2 SMs of another
  // one: a group on the first group's die stays at the rate of 4 SMs of the
  // first group alone.
  static std::vector<uint8_t> measure_dies(int device_id, const HicacheTmaParams& params, bool use_int32) {
    using namespace host;
    using Clock = std::chrono::steady_clock;
    cudaDeviceProp prop;
    RuntimeDeviceCheck(cudaGetDeviceProperties(&prop, device_id));
    int max_smem = 0;
    RuntimeDeviceCheck(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_id));
    const auto num_sms = static_cast<uint32_t>(prop.multiProcessorCount);
    // One blocker per SM, and no room for a transfer CTA beside it.
    const std::size_t blocker_smem =
        std::max<std::size_t>(max_smem / 2 + 1024, static_cast<std::size_t>(max_smem) - sizeof(Smem) + 1024);
    if (blocker_smem > static_cast<std::size_t>(max_smem)) return {};
    runtime::set_max_dynamic_smem(hicache_tma_blocker_kernel, blocker_smem);
    runtime::set_max_dynamic_smem(hicache_tma_clock_kernel, blocker_smem);
    runtime::set_max_dynamic_smem(kernel<int32_t>, sizeof(Smem));
    runtime::set_max_dynamic_smem(kernel<int64_t>, sizeof(Smem));

    cudaStream_t s_blocker, s_copy, s_ctl;
    RuntimeDeviceCheck(cudaStreamCreateWithFlags(&s_blocker, cudaStreamNonBlocking));
    RuntimeDeviceCheck(cudaStreamCreateWithFlags(&s_copy, cudaStreamNonBlocking));
    RuntimeDeviceCheck(cudaStreamCreateWithFlags(&s_ctl, cudaStreamNonBlocking));
    auto dev_alloc = [](std::size_t bytes) {
      void* ptr = nullptr;
      RuntimeDeviceCheck(cudaMalloc(&ptr, bytes));
      RuntimeDeviceCheck(cudaMemset(ptr, 0, bytes));
      return ptr;
    };
    auto* clock_dev = static_cast<uint64_t*>(dev_alloc(num_sms * sizeof(uint64_t)));
    auto* sm_free_dev = static_cast<uint8_t*>(dev_alloc(num_sms));
    auto* flags = static_cast<uint32_t*>(dev_alloc(2 * sizeof(uint32_t)));  // {release, blockers started}

    // Groups: the SMs of a group read the same counter to within a few hundred
    // ticks, and the groups are far apart.
    LaunchKernel(num_sms, 1, s_ctl, blocker_smem)(hicache_tma_clock_kernel, clock_dev);
    std::vector<uint64_t> clock(num_sms);
    RuntimeDeviceCheck(
        cudaMemcpyAsync(clock.data(), clock_dev, num_sms * sizeof(uint64_t), cudaMemcpyDeviceToHost, s_ctl));
    RuntimeDeviceCheck(cudaStreamSynchronize(s_ctl));
    std::vector<uint32_t> order(num_sms);
    for (uint32_t i = 0; i < num_sms; ++i)
      order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return clock[a] < clock[b]; });
    std::vector<std::vector<uint32_t>> groups;
    bool usable = true;
    for (uint32_t i = 0; i < num_sms; ++i) {
      usable &= clock[order[i]] != 0;  // zero: the SM was not reached
      if (i == 0 || clock[order[i]] - clock[order[i - 1]] > (uint64_t{1} << 20)) groups.emplace_back();
      groups.back().push_back(order[i]);
    }
    usable &= groups.size() >= 2;
    for (const auto& g : groups)
      usable &= g.size() >= 4;

    std::vector<uint8_t> sm_die;
    if (usable) {
      const double launch_bytes =
          static_cast<double>(params.length) * params.row_bytes * params.num_layers * (params.has_v ? 2 : 1);
      // Arbitrary: about 0.4 GB per timing, a few milliseconds at link speed.
      const auto launches = static_cast<uint32_t>(std::max(1.0, 0.4e9 / launch_bytes));
      const auto fn = use_int32 ? kernel<int32_t> : kernel<int64_t>;
      auto copy_once = [&] { LaunchKernel(std::min(4u, kBlockQuota), kThreads, s_copy, sizeof(Smem))(fn, params); };
      // The first launch loads the kernel; that must not happen with every SM blocked.
      copy_once();
      RuntimeDeviceCheck(cudaStreamSynchronize(s_copy));

      auto pinned_rate = [&](const std::vector<uint32_t>& free_sms) -> double {
        std::vector<uint8_t> sm_free(num_sms, 0);
        for (uint32_t sm : free_sms)
          sm_free[sm] = 1;
        const uint32_t zero[2] = {0, 0};
        RuntimeDeviceCheck(cudaMemcpyAsync(sm_free_dev, sm_free.data(), num_sms, cudaMemcpyHostToDevice, s_ctl));
        RuntimeDeviceCheck(cudaMemcpyAsync(flags, zero, sizeof(zero), cudaMemcpyHostToDevice, s_ctl));
        RuntimeDeviceCheck(cudaStreamSynchronize(s_ctl));
        LaunchKernel(num_sms, 32, s_blocker, blocker_smem)(hicache_tma_blocker_kernel, flags, sm_free_dev, flags + 1);
        for (uint32_t started = 0; started < num_sms;) {
          RuntimeDeviceCheck(cudaMemcpyAsync(&started, flags + 1, sizeof(started), cudaMemcpyDeviceToHost, s_ctl));
          RuntimeDeviceCheck(cudaStreamSynchronize(s_ctl));
        }
        double best = 0;
        for (int rep = 0; rep < 3; ++rep) {
          const auto t0 = Clock::now();
          for (uint32_t i = 0; i < launches; ++i)
            copy_once();
          RuntimeDeviceCheck(cudaStreamSynchronize(s_copy));
          const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
          best = std::max(best, launches * launch_bytes / sec);
        }
        const uint32_t one = 1;
        RuntimeDeviceCheck(cudaMemcpyAsync(flags, &one, sizeof(one), cudaMemcpyHostToDevice, s_ctl));
        RuntimeDeviceCheck(cudaStreamSynchronize(s_ctl));
        RuntimeDeviceCheck(cudaStreamSynchronize(s_blocker));
        return best;
      };

      const auto& g0 = groups[0];
      const double same = pinned_rate({g0[0], g0[1], g0[2], g0[3]});
      std::vector<double> rate(groups.size(), same);
      double top = same;
      for (std::size_t g = 1; g < groups.size(); ++g) {
        rate[g] = pinned_rate({g0[0], g0[1], groups[g][0], groups[g][1]});
        top = std::max(top, rate[g]);
      }
      // Margin: the two levels measured on B200 are 37-45 and 52 GB/s, each
      // repeatable to 0.5%.
      if (top > 1.08 * same) {
        sm_die.assign(num_sms, 0);
        for (std::size_t g = 1; g < groups.size(); ++g) {
          if (rate[g] > 0.5 * (same + top)) {
            for (uint32_t sm : groups[g])
              sm_die[sm] = 1;
          }
        }
      }
    }

    RuntimeDeviceCheck(cudaFree(clock_dev));
    RuntimeDeviceCheck(cudaFree(sm_free_dev));
    RuntimeDeviceCheck(cudaFree(flags));
    RuntimeDeviceCheck(cudaStreamDestroy(s_blocker));
    RuntimeDeviceCheck(cudaStreamDestroy(s_copy));
    RuntimeDeviceCheck(cudaStreamDestroy(s_ctl));
    return sm_die;
  }

  template <bool kPageUnified = false>
  static void launch(const HicacheTmaParams& params_in, bool use_int32, DLDevice device) {
    using namespace host;
    HicacheTmaParams params = params_in;
    RuntimeCheck(params.row_bytes > 0 && params.row_bytes % 16 == 0, "HiCache TMA: row bytes must be a multiple of 16");
    RuntimeCheck(params.row_bytes <= kStageBytes, "HiCache TMA: row bytes exceed the smem stage");
    RuntimeCheck(
        params.src_stride % 16 == 0 && params.dst_stride % 16 == 0, "HiCache TMA: strides must be multiples of 16");
    if (params.length == 0 || params.num_layers == 0) return;

    const uint32_t chunk_rows =
        kPageUnified ? hicache_tma_page_unified_rows_per_chunk(kStageBytes, params.row_bytes, params.src_page_size)
                     : rows_per_chunk(params.row_bytes);
    const uint32_t chunks = (params.has_v ? 2u : 1u) * params.num_layers * div_ceil(params.length, chunk_rows);
    constexpr std::size_t kSmemBytes = sizeof(Smem);

    runtime::init_per_device(device, [=] {
      runtime::set_max_dynamic_smem(kernel<int32_t, kPageUnified>, kSmemBytes);
      runtime::set_max_dynamic_smem(kernel<int64_t, kPageUnified>, kSmemBytes);
    });
    const auto fn = use_int32 ? kernel<int32_t, kPageUnified> : kernel<int64_t, kPageUnified>;
    if (!kPageUnified && kBlockQuota >= 2 && chunks >= kBlockQuota) {
      const Placement place = placement(device);
      if (place.ring != nullptr) {
        static std::atomic<uint32_t> s_slot{0};
        params.place = place.ring + 4 * (s_slot.fetch_add(1) % kPlaceSlots);
        params.sm_die = place.sm_die;
        params.ctas_per_die = kBlockQuota / 2;
        RuntimeDeviceCheck(
            cudaMemsetAsync(params.place, 0, 4 * sizeof(uint32_t), LaunchKernel::resolve_device(device)));
        LaunchKernel(place.num_sms, kThreads, device, kSmemBytes)(fn, params);
        return;
      }
    }
    LaunchKernel(std::min(chunks, kBlockQuota), kThreads, device, kSmemBytes)(fn, params);
  }

  // Cache operand viewed as [-1, D] rows; binds row dim, stride and dtype.
  static void verify_cache(
      const tvm::ffi::TensorView& t, host::SymbolicSize& D, host::SymbolicSize& stride, host::SymbolicDType& dtype) {
    using namespace host;
    TensorMatcher({-1, D})  //
        .with_strides({stride, 1})
        .with_dtype(dtype)
        .with_device<kDLGPU, kDLGPUHost, kDLCPU>()
        .verify(t);
  }

  static void verify_indices(
      const tvm::ffi::TensorView& a,
      const tvm::ffi::TensorView& b,
      host::SymbolicSize& L,
      host::SymbolicDType& dtype,
      host::SymbolicDevice& device) {
    using namespace host;
    TensorMatcher({L})  //
        .with_dtype<int32_t, int64_t>(dtype)
        .with_device<kDLGPU>(device)
        .verify(a)
        .verify(b);
  }

  // Host layout: [page, head group, layer, K/V, token in page, group row].
  // MLA omits the head-group and K/V axes. Device rows contain all head groups.
  template <bool kIsMLA>
  static void run_one_page_unified(
      const tvm::ffi::TensorView k_cache_dst,
      const tvm::ffi::TensorView v_cache_dst,
      const tvm::ffi::TensorView src,
      const tvm::ffi::TensorView src_indices,
      const tvm::ffi::TensorView dst_indices,
      const int64_t layer_id,
      const int64_t num_layers,
      const int64_t num_groups,
      const int64_t page_size) {
    using namespace host;
    auto B = SymbolicSize{"page elements"};
    auto C = SymbolicSize{"layer elements per token"};
    auto N = SymbolicSize{"indices length"};
    auto cache_dtype = SymbolicDType{};
    auto indices_dtype = SymbolicDType{};
    auto device_ = SymbolicDevice{};

    TensorMatcher({-1, C}).with_dtype(cache_dtype).with_device<kDLGPU>(device_).verify(k_cache_dst);
    if constexpr (!kIsMLA) {
      TensorMatcher({-1, C}).with_dtype(cache_dtype).with_device<kDLGPU>(device_).verify(v_cache_dst);
    }
    TensorMatcher({-1, B}).with_dtype(cache_dtype).with_device<kDLCPU, kDLGPUHost, kDLGPU>().verify(src);
    verify_indices(src_indices, dst_indices, N, indices_dtype, device_);

    constexpr int64_t kComponents = kIsMLA ? 1 : 2;
    RuntimeCheck(num_layers > 0 && num_groups > 0 && page_size > 0, "Page-unified TMA load-back: invalid dimensions");
    RuntimeCheck(layer_id >= 0 && layer_id < num_layers, "Page-unified TMA load-back: layer id out of range");
    RuntimeCheck(!kIsMLA || num_groups == 1, "Page-unified MLA TMA load-back: expected one latent group");
    RuntimeCheck(
        num_groups <= std::numeric_limits<uint32_t>::max() && page_size <= std::numeric_limits<uint32_t>::max() &&
            N.unwrap() <= std::numeric_limits<uint32_t>::max(),
        "Page-unified TMA load-back: dimensions exceed uint32 range");
    const auto dtype_size = dtype_bytes(cache_dtype.unwrap());
    const int64_t dst_stride = C.unwrap() * dtype_size;
    RuntimeCheck(dst_stride % num_groups == 0, "Page-unified TMA load-back: device row must divide into head groups");
    const int64_t group_bytes = dst_stride / num_groups;
    RuntimeCheck(
        group_bytes > 0 && group_bytes % 16 == 0 && group_bytes <= kStageBytes,
        "Page-unified TMA load-back: group row must be 16-byte aligned and fit the smem stage");
    const int64_t group_stride = num_layers * kComponents * page_size * group_bytes;
    RuntimeCheck(
        B.unwrap() * dtype_size == num_groups * group_stride, "Page-unified TMA load-back: page byte size mismatch");
    RuntimeCheck(
        reinterpret_cast<uintptr_t>(src.data_ptr()) % 16 == 0 &&
            reinterpret_cast<uintptr_t>(k_cache_dst.data_ptr()) % 16 == 0 &&
            (kIsMLA || reinterpret_cast<uintptr_t>(v_cache_dst.data_ptr()) % 16 == 0),
        "Page-unified TMA load-back: buffers must be 16-byte aligned");
    if (N.unwrap() == 0) return;

    const auto* raw = static_cast<const uint8_t*>(runtime::get_device_accessible_ptr(src));
    const auto* k_src = raw + layer_id * kComponents * page_size * group_bytes;
    const HicacheTmaParams params{
        .k_src = k_src,
        .v_src = kIsMLA ? nullptr : k_src + page_size * group_bytes,
        .k_dst = k_cache_dst.data_ptr(),
        .v_dst = kIsMLA ? nullptr : v_cache_dst.data_ptr(),
        .indices_src = src_indices.data_ptr(),
        .indices_dst = dst_indices.data_ptr(),
        .src_stride = group_bytes,
        .dst_stride = dst_stride,
        .row_bytes = static_cast<uint32_t>(group_bytes),
        .length = static_cast<uint32_t>(N.unwrap()),
        // The selected layer is folded into the source base. Reuse the chunk's
        // layer axis to visit each head group and offset both destination bases.
        .num_layers = static_cast<uint32_t>(num_groups),
        .units_per_row_magic = units_per_row_magic(static_cast<uint32_t>(group_bytes)),
        .src_is_table = false,
        .dst_is_table = false,
        .has_v = !kIsMLA,
        .has_src_map = false,
        .src_page_size = static_cast<uint32_t>(page_size),
        .src_page_stride = num_groups * group_stride,
        .src_group_stride = group_stride,
    };
    launch<true>(params, indices_dtype.unwrap().bits == 32, device_.unwrap());
  }

  // One layer, direct pointers. `v_*` are ignored when `has_v == false`.
  static bool run_one_impl(
      const tvm::ffi::TensorView k_cache_dst,
      const tvm::ffi::TensorView v_cache_dst,
      const tvm::ffi::TensorView indices_dst,
      const tvm::ffi::TensorView k_cache_src,
      const tvm::ffi::TensorView v_cache_src,
      const tvm::ffi::TensorView indices_src,
      bool has_v,
      bool calibrate_only = false) {
    using namespace host;
    auto D = SymbolicSize{"row dim"};
    auto N = SymbolicSize{"src stride"};
    auto M = SymbolicSize{"dst stride"};
    auto L = SymbolicSize{"indices length"};
    auto cache_dtype = SymbolicDType{};
    auto indices_dtype = SymbolicDType{};
    auto indices_device = SymbolicDevice{};

    verify_cache(k_cache_src, D, N, cache_dtype);
    verify_cache(k_cache_dst, D, M, cache_dtype);
    if (has_v) {
      verify_cache(v_cache_src, D, N, cache_dtype);
      verify_cache(v_cache_dst, D, M, cache_dtype);
    }
    verify_indices(indices_src, indices_dst, L, indices_dtype, indices_device);

    const auto dtype_size = dtype_bytes(cache_dtype.unwrap());
    const auto row_bytes = static_cast<uint32_t>(D.unwrap() * dtype_size);
    const auto src_stride = static_cast<int64_t>(N.unwrap() * dtype_size);
    HicacheTmaParams params{
        .k_src = k_cache_src.data_ptr(),
        .v_src = has_v ? v_cache_src.data_ptr() : nullptr,
        .k_dst = k_cache_dst.data_ptr(),
        .v_dst = has_v ? v_cache_dst.data_ptr() : nullptr,
        .indices_src = indices_src.data_ptr(),
        .indices_dst = indices_dst.data_ptr(),
        .src_stride = src_stride,
        .dst_stride = static_cast<int64_t>(M.unwrap() * dtype_size),
        .row_bytes = row_bytes,
        .length = static_cast<uint32_t>(L.unwrap()),
        .num_layers = 1,
        .units_per_row_magic = units_per_row_magic(row_bytes),
        .src_is_table = false,
        .dst_is_table = false,
        .has_v = has_v,
        .has_src_map = false,
    };
    if (src_stride != row_bytes && row_bytes <= kHicacheTmaMaxMapRowBytes) {
      params.has_src_map = true;
      encode_src_map(&params.src_map[0], params.k_src, k_cache_src.shape()[0], row_bytes, src_stride);
      if (has_v) encode_src_map(&params.src_map[1], params.v_src, v_cache_src.shape()[0], row_bytes, src_stride);
    }
    const DLDevice device = indices_device.unwrap();
    if (calibrate_only) {
      if (kBlockQuota < 2 || params.length == 0) return false;
      // The measurement's streams, buffers and launches use the current device.
      const tvm::ffi::CUDADeviceGuard guard(device.device_id);
      return set_placement(device.device_id, measure_dies(device.device_id, params, indices_dtype.unwrap().bits == 32));
    }
    launch(params, indices_dtype.unwrap().bits == 32, device);
    return false;
  }

  // All layers through device-side pointer tables; strides and row bytes explicit.
  static void run_all_impl(
      const tvm::ffi::TensorView k_ptr_dst,
      const tvm::ffi::TensorView v_ptr_dst,
      const tvm::ffi::TensorView indices_dst,
      const tvm::ffi::TensorView k_ptr_src,
      const tvm::ffi::TensorView v_ptr_src,
      const tvm::ffi::TensorView indices_src,
      int64_t src_stride_bytes,
      int64_t dst_stride_bytes,
      int64_t row_bytes,
      bool has_v) {
    using namespace host;
    auto N = SymbolicSize{"num_layers"};
    auto L = SymbolicSize{"indices length"};
    auto indices_dtype = SymbolicDType{};
    auto device_ = SymbolicDevice{};

    auto verify_table = [&](const tvm::ffi::TensorView& t) {
      TensorMatcher({N}).with_dtype<uint64_t>().with_device<kDLGPU>(device_).verify(t);
    };
    verify_table(k_ptr_src);
    verify_table(k_ptr_dst);
    if (has_v) {
      verify_table(v_ptr_src);
      verify_table(v_ptr_dst);
    }
    verify_indices(indices_src, indices_dst, L, indices_dtype, device_);

    const HicacheTmaParams params{
        .k_src = k_ptr_src.data_ptr(),
        .v_src = has_v ? v_ptr_src.data_ptr() : nullptr,
        .k_dst = k_ptr_dst.data_ptr(),
        .v_dst = has_v ? v_ptr_dst.data_ptr() : nullptr,
        .indices_src = indices_src.data_ptr(),
        .indices_dst = indices_dst.data_ptr(),
        .src_stride = src_stride_bytes,
        .dst_stride = dst_stride_bytes,
        .row_bytes = static_cast<uint32_t>(row_bytes),
        .length = static_cast<uint32_t>(L.unwrap()),
        .num_layers = static_cast<uint32_t>(N.unwrap()),
        .units_per_row_magic = units_per_row_magic(static_cast<uint32_t>(row_bytes)),
        .src_is_table = true,
        .dst_is_table = true,
        .has_v = has_v,
        .has_src_map = false,
    };
    launch(params, indices_dtype.unwrap().bits == 32, device_.unwrap());
  }

  static void run_one(
      const tvm::ffi::TensorView k_cache_dst,
      const tvm::ffi::TensorView v_cache_dst,
      const tvm::ffi::TensorView indices_dst,
      const tvm::ffi::TensorView k_cache_src,
      const tvm::ffi::TensorView v_cache_src,
      const tvm::ffi::TensorView indices_src) {
    run_one_impl(k_cache_dst, v_cache_dst, indices_dst, k_cache_src, v_cache_src, indices_src, true);
  }

  /// \brief Measure which SMs share a die's host-read limit, using this transfer,
  /// and spread the device's later launches over the dies. Takes the arguments of
  /// `run_one` and overwrites the destination rows. Holds every SM while it runs.
  /// \return Whether placement is now on for the device.
  static bool calibrate_one(
      const tvm::ffi::TensorView k_cache_dst,
      const tvm::ffi::TensorView v_cache_dst,
      const tvm::ffi::TensorView indices_dst,
      const tvm::ffi::TensorView k_cache_src,
      const tvm::ffi::TensorView v_cache_src,
      const tvm::ffi::TensorView indices_src) {
    return run_one_impl(k_cache_dst, v_cache_dst, indices_dst, k_cache_src, v_cache_src, indices_src, true, true);
  }

  /// \brief Set the die (0 or 1) of each SM of a device directly; an empty
  /// tensor turns placement off. `sm_die` is a CPU uint8 tensor indexed by %smid.
  static bool set_sm_dies(const int64_t device_id, const tvm::ffi::TensorView sm_die) {
    using namespace host;
    auto S = SymbolicSize{"SMs"};
    TensorMatcher({S}).with_dtype<uint8_t>().with_device<kDLCPU>().verify(sm_die);
    int num_sms = 0;
    RuntimeDeviceCheck(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, static_cast<int>(device_id)));
    RuntimeCheck(S.unwrap() == 0 || S.unwrap() == num_sms, "HiCache TMA: one die entry per SM expected");
    const auto* data = static_cast<const uint8_t*>(sm_die.data_ptr());
    return set_placement(static_cast<int>(device_id), std::vector<uint8_t>(data, data + S.unwrap()));
  }

  static void run_one_mla(
      const tvm::ffi::TensorView cache_dst,
      const tvm::ffi::TensorView indices_dst,
      const tvm::ffi::TensorView cache_src,
      const tvm::ffi::TensorView indices_src) {
    run_one_impl(cache_dst, cache_dst, indices_dst, cache_src, cache_src, indices_src, false);
  }

  static void run_all(
      const tvm::ffi::TensorView k_ptr_dst,
      const tvm::ffi::TensorView v_ptr_dst,
      const tvm::ffi::TensorView indices_dst,
      const tvm::ffi::TensorView k_ptr_src,
      const tvm::ffi::TensorView v_ptr_src,
      const tvm::ffi::TensorView indices_src,
      const int64_t src_stride_bytes,
      const int64_t dst_stride_bytes,
      const int64_t row_bytes) {
    run_all_impl(
        k_ptr_dst,
        v_ptr_dst,
        indices_dst,
        k_ptr_src,
        v_ptr_src,
        indices_src,
        src_stride_bytes,
        dst_stride_bytes,
        row_bytes,
        true);
  }

  static void run_all_mla(
      const tvm::ffi::TensorView ptr_dst,
      const tvm::ffi::TensorView indices_dst,
      const tvm::ffi::TensorView ptr_src,
      const tvm::ffi::TensorView indices_src,
      const int64_t src_stride_bytes,
      const int64_t dst_stride_bytes,
      const int64_t row_bytes) {
    run_all_impl(
        ptr_dst,
        ptr_dst,
        indices_dst,
        ptr_src,
        ptr_src,
        indices_src,
        src_stride_bytes,
        dst_stride_bytes,
        row_bytes,
        false);
  }
};

}  // namespace sglang
