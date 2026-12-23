// Row-block reduce-scatter and all-gather from sgl-kernel's quick all-reduce two-shot, on the JIT copy of its codecs
// (quick_all_reduce/quick_all_reduce_codecs.cuh): the two phases of AllReduceTwoshot as separate kernels, with rank r
// owning the contiguous rows [r * T / W, (r + 1) * T / W) of a (T, H) tensor instead of 1/W of every 32 KB tile. Same
// codecs and flag protocol, but every tile has its own communication slot and flags (not one per workgroup): alone, a
// phase has no second barrier, so a rank looping over tiles could otherwise overwrite a slot a slower rank has not
// read yet. Across calls the same holds only while reduce-scatters and all-gathers alternate (each finishes only after
// every rank has finished the previous one): QuickRsAg rejects two calls of one kind in a row. bf16 data reduced in
// the fp16 kernels.
#pragma once

#ifndef USE_ROCM
#error "quick_rs_ag_hip.cuh is ROCm-only"
#endif

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include "quick_all_reduce/quick_all_reduce_codecs.cuh"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

#define QRSAG_CHECK(err)                                                                             \
  do {                                                                                               \
    hipError_t err_ = (err);                                                                         \
    if (err_ != hipSuccess) {                                                                        \
      std::printf("HIP error %d at %s:%d. %s\n", err_, __FILE__, __LINE__, hipGetErrorString(err_)); \
      throw std::runtime_error("HIP error");                                                         \
    }                                                                                                \
  } while (0)

namespace quickreduce {

using aot::kAtoms;
using aot::kTileSize;

// Bytes of one rank's share of a tile: kRankAtoms atoms of 16 B per thread.
template <class Codec>
constexpr uint32_t kRankTileBytes = kBlockSize * Codec::kRankAtoms * sizeof(int32x4_t);

// A quantized codec scales each 32 values by one shared maximum over kThreadGroupSize threads of 16 B atoms:
// 128 B of contiguous source (two interleaved 32-value blocks, group_abs_max in quick_all_reduce_base.h).
constexpr uint32_t kScaleGroupBytes = kThreadGroupSize * sizeof(int32x4_t);

// AllReduceTwoshot's bf16 <-> fp16 conversion: S = 2^kCastScaleLog2 scales into fp16 range (FP codec), S = 1 for
// the quantized codecs; powers of two, so both multiplies are exact.
template <class Codec, bool cast_bf2half>
__quickreduce_device_inline__ int32x4_t load_cast(BufferResource const& src, uint32_t offset) {
  int32x4_t v = buffer_load_dwordx4(src.descriptor, offset, 0, 0);
  if constexpr (cast_bf2half) {
    constexpr float kInv = 1.0f / static_cast<float>(1 << Codec::kCastScaleLog2);
    const nv_bfloat162* bf = reinterpret_cast<const nv_bfloat162*>(&v);
    half2 h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if constexpr (Codec::kCastScaleLog2 == 0) {
        float2 f = __bfloat1622float2(bf[j]);
        f.x *= kInv;
        f.y *= kInv;
        h[j] = __float22half2_rn(f);
      } else {
        h[j] = aot::scaled_bfloat162_to_half2(bf[j], kInv);
      }
    }
    v = *reinterpret_cast<const int32x4_t*>(h);
  }
  return v;
}

template <class Codec, bool cast_bf2half>
__quickreduce_device_inline__ void store_cast(int32x4_t v, BufferResource const& dst, uint32_t offset) {
  if constexpr (cast_bf2half) {
    constexpr float kScale = static_cast<float>(1 << Codec::kCastScaleLog2);
    const half2* h = reinterpret_cast<const half2*>(&v);
    nv_bfloat162 bf[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __half22float2(h[j]);
      f.x *= kScale;
      f.y *= kScale;
      bf[j] = __float22bfloat162_rn(f);
    }
    v = *reinterpret_cast<const int32x4_t*>(bf);
  }
  buffer_store_dwordx4(v, dst.descriptor, offset, 0, 0);
}

// Phase 1 of AllReduceTwoshot: rank r receives every rank's copy of its own row block and reduces it.
template <typename T, class Codec, bool cast_bf2half>
struct ReduceScatterRows {
  static constexpr int kWorldSize = Codec::kWorldSize;

  __device__ static void
  run(T const* __restrict__ input,
      T* __restrict__ output,
      uint32_t const shard_bytes,
      uint32_t const halo_bytes,
      int const block,
      int const rank,
      uint8_t** __restrict__ buffer_list,
      uint32_t const data_offset,
      uint32_t flag_color) {
    int thread = threadIdx.x + threadIdx.y * kWavefront;
    uint8_t* rank_buffer = buffer_list[rank];
    Codec codec(thread, rank);
    const uint32_t tile = block * kRankTileBytes<Codec> + thread * sizeof(int32x4_t);

    // Rank r's range of this tile: its row block plus halo_bytes of the rows before it (rank 0: after it, so every
    // range has the same length and every rank runs the same tiles). One resource per range, so reads past its end
    // load 0 instead of the next range's rows. The halo rows reduce bitwise like their owner's: shard_bytes and
    // halo_bytes are multiples of kScaleGroupBytes, so every range cuts the rows into the same scale groups, none
    // straddling a range end, and the rank order of the sum is fixed.
    const uint32_t range_bytes = shard_bytes + halo_bytes;
    int32x4_t tA[kAtoms];
    for (int r = 0; r < kWorldSize; r++) {
      const uint32_t base = r == 0 ? 0 : r * shard_bytes - halo_bytes;
      BufferResource src(const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(input)) + base, range_bytes);
      for (int k = 0; k < Codec::kRankAtoms; k++) {
        tA[r * Codec::kRankAtoms + k] = load_cast<Codec, cast_bf2half>(src, tile + k * kAtomStride * sizeof(int32x4_t));
      }
    }

    uint32_t comm_data0_offset = data_offset + block * Codec::kTransmittedTileSize;
    uint32_t comm_flags0_offset = block * (kWorldSize * sizeof(uint32_t));
    for (int r = 0; r < kWorldSize; r++) {
      int32x4_t* send_buffer =
          reinterpret_cast<int32x4_t*>(buffer_list[r] + comm_data0_offset + rank * Codec::kRankTransmittedTileSize);
      codec.send(send_buffer, &tA[r * Codec::kRankAtoms]);
    }
    wait_own_stores();
    __syncthreads();
    if (thread < kWorldSize) {
      uint32_t* flag_ptr =
          reinterpret_cast<uint32_t*>(buffer_list[thread] + comm_flags0_offset + rank * sizeof(uint32_t));
      set_sync_flag(flag_ptr, flag_color);
    }
    int32x4_t tR[Codec::kRankAtoms] = {};
    {
      int32x4_t* recv_buffer = reinterpret_cast<int32x4_t*>(rank_buffer + comm_data0_offset);
      uint32_t* flag_ptr = reinterpret_cast<uint32_t*>(rank_buffer + comm_flags0_offset);
      for (int r = 0; r < kWorldSize; r++) {
        if (thread == 0) {
          wait_sync_flag(&flag_ptr[r], flag_color);
        }
        __syncthreads();
        codec.recv(&recv_buffer, tA);
        for (int i = 0; i < Codec::kRankAtoms; i++) {
          packed_assign_add<T>(&tR[i], &tA[i]);
        }
      }
    }
    BufferResource dst(output, range_bytes);
    for (int k = 0; k < Codec::kRankAtoms; k++) {
      store_cast<Codec, cast_bf2half>(tR[k], dst, tile + k * kAtomStride * sizeof(int32x4_t));
    }
  }
};

// ReduceScatterRows over super-tiles of two consecutive tiles that share the first tile's flag slot and color: one
// flag release (a system-scope L2 writeback, a fixed cost per flag) covers both tiles' stores. Each tile goes through
// the same registers as in ReduceScatterRows and the peers are reduced in the same rank order, so for fp16 elements the
// output is bitwise equal to it. Tiles keep their own data slots; the second tile's flag slot and counter stay unused.
template <typename T, class Codec, bool cast_bf2half>
struct ReduceScatterRowsH {
  static constexpr int kWorldSize = Codec::kWorldSize;
  static constexpr int kTiles = 2;
  // fp16 elements only: the bf16 codec helpers may be FMA-contracted differently here than in ReduceScatterRows.
  static_assert(std::is_same<T, half>::value);

  __device__ static void
  run(T const* __restrict__ input,
      T* __restrict__ output,
      uint32_t const shard_bytes,
      uint32_t const halo_bytes,
      uint32_t const num_blocks,
      int const super,
      int const rank,
      uint8_t** __restrict__ buffer_list,
      uint32_t const data_offset,
      uint32_t flag_color) {
    int thread = threadIdx.x + threadIdx.y * kWavefront;
    uint8_t* rank_buffer = buffer_list[rank];
    Codec codec(thread, rank);
    const uint32_t range_bytes = shard_bytes + halo_bytes;
    const uint32_t first = kTiles * super;
    // The last super-tile of an odd count has one tile: a second one's data slot could lie past phase 1.
    const int tiles = first + 1 < num_blocks ? kTiles : 1;
    int32x4_t tA[kAtoms];
    for (int h = 0; h < tiles; h++) {
      const uint32_t tile = (first + h) * kRankTileBytes<Codec> + thread * sizeof(int32x4_t);
      for (int r = 0; r < kWorldSize; r++) {
        const uint32_t base = r == 0 ? 0 : r * shard_bytes - halo_bytes;
        BufferResource src(const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(input)) + base, range_bytes);
        for (int k = 0; k < Codec::kRankAtoms; k++) {
          tA[r * Codec::kRankAtoms + k] =
              load_cast<Codec, cast_bf2half>(src, tile + k * kAtomStride * sizeof(int32x4_t));
        }
      }
      const uint32_t comm_data0_offset = data_offset + (first + h) * Codec::kTransmittedTileSize;
      for (int r = 0; r < kWorldSize; r++) {
        int32x4_t* send_buffer =
            reinterpret_cast<int32x4_t*>(buffer_list[r] + comm_data0_offset + rank * Codec::kRankTransmittedTileSize);
        codec.send(send_buffer, &tA[r * Codec::kRankAtoms]);
      }
    }
    const uint32_t comm_flags0_offset = first * (kWorldSize * sizeof(uint32_t));
    wait_own_stores();
    __syncthreads();
    if (thread < kWorldSize) {
      uint32_t* flag_ptr =
          reinterpret_cast<uint32_t*>(buffer_list[thread] + comm_flags0_offset + rank * sizeof(uint32_t));
      set_sync_flag(flag_ptr, flag_color);
    }
    int32x4_t tR[kTiles][Codec::kRankAtoms] = {};
    {
      int32x4_t* recv_buffer[kTiles];
      for (int h = 0; h < kTiles; h++) {
        recv_buffer[h] =
            reinterpret_cast<int32x4_t*>(rank_buffer + data_offset + (first + h) * Codec::kTransmittedTileSize);
      }
      uint32_t* flag_ptr = reinterpret_cast<uint32_t*>(rank_buffer + comm_flags0_offset);
      for (int r = 0; r < kWorldSize; r++) {
        if (thread == 0) {
          wait_sync_flag(&flag_ptr[r], flag_color);
        }
        __syncthreads();
        for (int h = 0; h < tiles; h++) {
          codec.recv(&recv_buffer[h], tA);
          for (int i = 0; i < Codec::kRankAtoms; i++) {
            packed_assign_add<T>(&tR[h][i], &tA[i]);
          }
        }
      }
    }
    BufferResource dst(output, range_bytes);
    for (int h = 0; h < tiles; h++) {
      const uint32_t tile = (first + h) * kRankTileBytes<Codec> + thread * sizeof(int32x4_t);
      for (int k = 0; k < Codec::kRankAtoms; k++) {
        store_cast<Codec, cast_bf2half>(tR[h][k], dst, tile + k * kAtomStride * sizeof(int32x4_t));
      }
    }
  }
};

// Phase 2 of AllReduceTwoshot: every rank's row block, encoded once by its owner, to every rank. With seg_bytes <
// shard_bytes the block is shard_bytes / seg_bytes segments and segment s of rank r lands at s * W * seg_bytes +
// r * seg_bytes: a stacked (n, S, H) block per rank gathers into (n, W * S, H) (e.g. q / k / v attention inputs).
template <typename T, class Codec, bool cast_bf2half>
struct AllGatherRows {
  static constexpr int kWorldSize = Codec::kWorldSize;

  __device__ static void
  run(T const* __restrict__ input,
      T* __restrict__ output,
      uint32_t const shard_bytes,
      int const block,
      int const rank,
      uint8_t** __restrict__ buffer_list,
      uint32_t const data_offset,
      uint32_t flag_color,
      int64_t data_size_per_phase,
      uint32_t const seg_bytes) {
    int thread = threadIdx.x + threadIdx.y * kWavefront;
    uint8_t* rank_buffer = buffer_list[rank];
    Codec codec(thread, rank);
    const uint32_t tile = block * kRankTileBytes<Codec> + thread * sizeof(int32x4_t);

    int32x4_t tR[Codec::kRankAtoms];
    BufferResource src(const_cast<T*>(input), shard_bytes);
    for (int k = 0; k < Codec::kRankAtoms; k++) {
      tR[k] = load_cast<Codec, cast_bf2half>(src, tile + k * kAtomStride * sizeof(int32x4_t));
    }

    uint32_t comm_data1_offset = data_size_per_phase + data_offset + block * Codec::kTransmittedTileSize;
    uint32_t comm_flags1_offset = (data_offset / 2) + block * (kWorldSize * sizeof(uint32_t));
    for (int r = 0; r < kWorldSize; r++) {
      int32x4_t* send_buffer =
          reinterpret_cast<int32x4_t*>(buffer_list[r] + comm_data1_offset + rank * Codec::kRankTransmittedTileSize);
      codec.send(send_buffer, tR);
    }
    wait_own_stores();
    __syncthreads();
    if (thread < kWorldSize) {
      uint32_t* flag_ptr =
          reinterpret_cast<uint32_t*>(buffer_list[thread] + comm_flags1_offset + rank * sizeof(uint32_t));
      set_sync_flag(flag_ptr, flag_color);
    }
    int32x4_t tA[kAtoms];
    {
      int32x4_t* recv_buffer = reinterpret_cast<int32x4_t*>(rank_buffer + comm_data1_offset);
      uint32_t* flag_ptr = reinterpret_cast<uint32_t*>(rank_buffer + comm_flags1_offset);
      for (int r = 0; r < kWorldSize; r++) {
        if (thread == 0) {
          wait_sync_flag(&flag_ptr[r], flag_color);
        }
        __syncthreads();
        codec.recv(&recv_buffer, &tA[r * Codec::kRankAtoms]);
      }
    }
    if (seg_bytes >= shard_bytes) {
      for (int r = 0; r < kWorldSize; r++) {
        BufferResource dst(reinterpret_cast<uint8_t*>(output) + r * shard_bytes, shard_bytes);
        for (int k = 0; k < Codec::kRankAtoms; k++) {
          store_cast<Codec, cast_bf2half>(
              tA[r * Codec::kRankAtoms + k], dst, tile + k * kAtomStride * sizeof(int32x4_t));
        }
      }
    } else {
      // One 16 B atom never straddles a segment (seg_bytes % 16 == 0); atoms past the block are dropped explicitly,
      // as the whole-output range no longer does it.
      BufferResource dst(output, kWorldSize * shard_bytes);
      for (int r = 0; r < kWorldSize; r++) {
        for (int k = 0; k < Codec::kRankAtoms; k++) {
          const uint32_t o = tile + k * kAtomStride * sizeof(int32x4_t);
          if (o < shard_bytes) {
            const uint32_t seg = o / seg_bytes;
            store_cast<Codec, cast_bf2half>(
                tA[r * Codec::kRankAtoms + k],
                dst,
                seg * kWorldSize * seg_bytes + r * seg_bytes + (o - seg * seg_bytes));
          }
        }
      }
    }
  }
};

template <class Kernel, typename T>
__global__ __quickreduce_launch_bounds_two_shot__ static void reduce_scatter_rows_kernel(
    T const* A,
    T* B,
    uint32_t shard_bytes,
    uint32_t halo_bytes,
    uint32_t num_blocks,
    int rank,
    uint8_t** dbuffer_list,
    uint32_t data_offset,
    uint32_t* d_flag_counters) {
  // One color per tile (its slot's flags), advanced once per call on device.
  for (int block = blockIdx.x; block < num_blocks; block += gridDim.x) {
    uint32_t flag_color = d_flag_counters[block];
    Kernel::run(A, B, shard_bytes, halo_bytes, block, rank, dbuffer_list, data_offset, flag_color);
    if (threadIdx.x == 0 && threadIdx.y == 0) {
      d_flag_counters[block] = flag_color + 1;
    }
  }
}

// One color per super-tile: its first tile's counter.
template <class Kernel, typename T>
__global__ __quickreduce_launch_bounds_two_shot__ static void reduce_scatter_rows_kernel_h(
    T const* A,
    T* B,
    uint32_t shard_bytes,
    uint32_t halo_bytes,
    uint32_t num_blocks,
    int rank,
    uint8_t** dbuffer_list,
    uint32_t data_offset,
    uint32_t* d_flag_counters) {
  const uint32_t num_supers = divceil(num_blocks, static_cast<uint32_t>(Kernel::kTiles));
  for (int super = blockIdx.x; super < num_supers; super += gridDim.x) {
    uint32_t flag_color = d_flag_counters[Kernel::kTiles * super];
    Kernel::run(A, B, shard_bytes, halo_bytes, num_blocks, super, rank, dbuffer_list, data_offset, flag_color);
    if (threadIdx.x == 0 && threadIdx.y == 0) {
      d_flag_counters[Kernel::kTiles * super] = flag_color + 1;
    }
  }
}

template <class Kernel, typename T>
__global__ __quickreduce_launch_bounds_two_shot__ static void all_gather_rows_kernel(
    T const* A,
    T* B,
    uint32_t shard_bytes,
    uint32_t num_blocks,
    int rank,
    uint8_t** dbuffer_list,
    uint32_t data_offset,
    uint32_t* d_flag_counters,
    int64_t data_size_per_phase,
    uint32_t seg_bytes) {
  for (int block = blockIdx.x; block < num_blocks; block += gridDim.x) {
    uint32_t flag_color = d_flag_counters[block];
    Kernel::run(A, B, shard_bytes, block, rank, dbuffer_list, data_offset, flag_color, data_size_per_phase, seg_bytes);
    if (threadIdx.x == 0 && threadIdx.y == 0) {
      d_flag_counters[block] = flag_color + 1;
    }
  }
}

// Exact (kRaw) all-gather of up to kMaxSegs separately allocated parts of one row block, each landing contiguous in
// its own output: part p of rank r is src[p] (bytes[p] = off[p + 1] - off[p] per rank) and lands at dst[p] + r *
// bytes[p], so an (S, ...) part gathers into (W * S, ...) with no packing before or unpacking after. Same flags, slots
// and counters as AllGatherRows, so it is an all-gather for the alternation rule. bytes[p] % 16 == 0: a 16 B atom
// never straddles two parts.
constexpr int kMaxSegs = 4;
struct SegTable {
  const uint8_t* src[kMaxSegs];
  uint8_t* dst[kMaxSegs];
  uint32_t off[kMaxSegs + 1];  // off[0] = 0, off[n] = block bytes; unused entries repeat off[n]
};

template <class Codec>
struct AllGatherSegs {
  static constexpr int kWorldSize = Codec::kWorldSize;

  __quickreduce_device_inline__ static int seg_of(SegTable const& t, uint32_t o) {
    int s = 0;
#pragma unroll
    for (int p = 1; p < kMaxSegs; p++)
      s += o >= t.off[p] ? 1 : 0;
    return s;
  }

  __device__ static void
  run(SegTable const& t,
      uint32_t const shard_bytes,
      int const block,
      int const rank,
      uint8_t** __restrict__ buffer_list,
      uint32_t const data_offset,
      uint32_t flag_color,
      int64_t data_size_per_phase) {
    int thread = threadIdx.x + threadIdx.y * kWavefront;
    uint8_t* rank_buffer = buffer_list[rank];
    Codec codec(thread, rank);
    const uint32_t tile = block * kRankTileBytes<Codec> + thread * sizeof(int32x4_t);

    int32x4_t tR[Codec::kRankAtoms];
    for (int k = 0; k < Codec::kRankAtoms; k++) {
      const uint32_t o = tile + k * kAtomStride * sizeof(int32x4_t);
      if (o < shard_bytes) {
        const int s = seg_of(t, o);
        BufferResource src(const_cast<uint8_t*>(t.src[s]), t.off[s + 1] - t.off[s]);
        tR[k] = load_cast<Codec, false>(src, o - t.off[s]);
      } else {
        tR[k] = int32x4_t{0, 0, 0, 0};
      }
    }

    uint32_t comm_data1_offset = data_size_per_phase + data_offset + block * Codec::kTransmittedTileSize;
    uint32_t comm_flags1_offset = (data_offset / 2) + block * (kWorldSize * sizeof(uint32_t));
    for (int r = 0; r < kWorldSize; r++) {
      int32x4_t* send_buffer =
          reinterpret_cast<int32x4_t*>(buffer_list[r] + comm_data1_offset + rank * Codec::kRankTransmittedTileSize);
      codec.send(send_buffer, tR);
    }
    wait_own_stores();
    __syncthreads();
    if (thread < kWorldSize) {
      uint32_t* flag_ptr =
          reinterpret_cast<uint32_t*>(buffer_list[thread] + comm_flags1_offset + rank * sizeof(uint32_t));
      set_sync_flag(flag_ptr, flag_color);
    }
    int32x4_t tA[kAtoms];
    {
      int32x4_t* recv_buffer = reinterpret_cast<int32x4_t*>(rank_buffer + comm_data1_offset);
      uint32_t* flag_ptr = reinterpret_cast<uint32_t*>(rank_buffer + comm_flags1_offset);
      for (int r = 0; r < kWorldSize; r++) {
        if (thread == 0) {
          wait_sync_flag(&flag_ptr[r], flag_color);
        }
        __syncthreads();
        codec.recv(&recv_buffer, &tA[r * Codec::kRankAtoms]);
      }
    }
    for (int k = 0; k < Codec::kRankAtoms; k++) {
      const uint32_t o = tile + k * kAtomStride * sizeof(int32x4_t);
      if (o < shard_bytes) {
        const int s = seg_of(t, o);
        const uint32_t bytes = t.off[s + 1] - t.off[s];
        BufferResource dst(t.dst[s], kWorldSize * bytes);
        for (int r = 0; r < kWorldSize; r++) {
          store_cast<Codec, false>(tA[r * Codec::kRankAtoms + k], dst, r * bytes + (o - t.off[s]));
        }
      }
    }
  }
};

template <class Kernel>
__global__ __quickreduce_launch_bounds_two_shot__ static void all_gather_segs_kernel(
    SegTable t,
    uint32_t shard_bytes,
    uint32_t num_blocks,
    int rank,
    uint8_t** dbuffer_list,
    uint32_t data_offset,
    uint32_t* d_flag_counters,
    int64_t data_size_per_phase) {
  for (int block = blockIdx.x; block < num_blocks; block += gridDim.x) {
    uint32_t flag_color = d_flag_counters[block];
    Kernel::run(t, shard_bytes, block, rank, dbuffer_list, data_offset, flag_color, data_size_per_phase);
    if (threadIdx.x == 0 && threadIdx.y == 0) {
      d_flag_counters[block] = flag_color + 1;
    }
  }
}

}  // namespace quickreduce

namespace sglang {
namespace quick_rs_ag_hip {

constexpr int64_t kHandleBytes = sizeof(hipIpcMemHandle_t);
// sgl-kernel's QuickReduceQuantLevel, plus kRaw: an exact byte all-gather (FP codec, no cast; any 2-byte-viewable data)
constexpr int64_t kFP = 0, kInt8 = 1, kInt6 = 2, kInt4 = 3, kRaw = 4;

// Kind of the last call; two calls of one kind in a row may overwrite a slot a slower rank has not read yet.
enum class CallKind { kNone, kReduceScatter, kAllGather };

// One rank's buffers: flags for phase 1 then phase 2 (world_size words per tile), then two data phases of
// phase_bytes each; per-tile color counters for the reduce-scatter (phase 1) and all-gather (phase 2) kernels.
struct Comms {
  int world_size = 0, rank = 0;
  int64_t max_bytes = 0;
  uint32_t max_tiles = 0;
  // Reduce-scatters of at least this many tiles send two per flag release (0: never); every rank must agree.
  uint32_t rs_two_tiles_min = 0;
  // max_tiles whole tiles of the widest codec (a call sends every tile it touches whole, padding included)
  int64_t phase_bytes = 0;
  uint32_t data_offset = 0;
  CallKind last_kind = CallKind::kNone;
  uint8_t* dbuffer = nullptr;
  uint8_t** dbuffer_list = nullptr;
  uint32_t* rs_counters = nullptr;
  uint32_t* ag_counters = nullptr;
  hipIpcMemHandle_t handle;
  std::vector<uint8_t*> peers;
};

// Frees whatever c holds, continuing past a failed call so one error leaks nothing else; returns the first error.
static hipError_t release(Comms* c) {
  hipError_t first = hipSuccess;
  auto keep = [&first](hipError_t err) {
    if (first == hipSuccess) first = err;
  };
  for (int i = 0; i < static_cast<int>(c->peers.size()); i++) {
    if (i != c->rank && c->peers[i] != nullptr) keep(hipIpcCloseMemHandle(c->peers[i]));
  }
  for (void* p :
       {static_cast<void*>(c->rs_counters),
        static_cast<void*>(c->ag_counters),
        static_cast<void*>(c->dbuffer_list),
        static_cast<void*>(c->dbuffer)}) {
    if (p != nullptr) keep(hipFree(p));
  }
  return first;
}

// cast: the bf16 <-> fp16 scaled cast around the codec. An all-gather without it (kRaw) moves the bytes unchanged.
template <class Codec, bool cast = true>
static void launch(
    Comms* c,
    bool reduce,
    const void* a,
    void* b,
    uint32_t shard_bytes,
    uint32_t halo_bytes,
    uint32_t seg_bytes,
    hipStream_t stream) {
  using namespace quickreduce;
  uint32_t num_blocks = divceil(shard_bytes + (reduce ? halo_bytes : 0), kRankTileBytes<Codec>);
  uint32_t grid = std::min<uint32_t>(kMaxNumBlocks, num_blocks);
  if constexpr (cast) {
    if (reduce && c->rs_two_tiles_min != 0 && num_blocks >= c->rs_two_tiles_min) {
      using K = ReduceScatterRowsH<half, Codec, true>;
      const uint32_t num_supers = divceil(num_blocks, static_cast<uint32_t>(K::kTiles));
      hipLaunchKernelGGL(
          (reduce_scatter_rows_kernel_h<K, half>),
          dim3(std::min<uint32_t>(kMaxNumBlocks, num_supers)),
          dim3(kBlockTwoShot),
          0,
          stream,
          static_cast<const half*>(a),
          static_cast<half*>(b),
          shard_bytes,
          halo_bytes,
          num_blocks,
          c->rank,
          c->dbuffer_list,
          c->data_offset,
          c->rs_counters);
      QRSAG_CHECK(hipGetLastError());
      return;
    }
    if (reduce) {
      using K = ReduceScatterRows<half, Codec, true>;
      hipLaunchKernelGGL(
          (reduce_scatter_rows_kernel<K, half>),
          dim3(grid),
          dim3(kBlockTwoShot),
          0,
          stream,
          static_cast<const half*>(a),
          static_cast<half*>(b),
          shard_bytes,
          halo_bytes,
          num_blocks,
          c->rank,
          c->dbuffer_list,
          c->data_offset,
          c->rs_counters);
      QRSAG_CHECK(hipGetLastError());
      return;
    }
  }
  using K = AllGatherRows<half, Codec, cast>;
  hipLaunchKernelGGL(
      (all_gather_rows_kernel<K, half>),
      dim3(grid),
      dim3(kBlockTwoShot),
      0,
      stream,
      static_cast<const half*>(a),
      static_cast<half*>(b),
      shard_bytes,
      num_blocks,
      c->rank,
      c->dbuffer_list,
      c->data_offset,
      c->ag_counters,
      c->phase_bytes,
      seg_bytes);
  QRSAG_CHECK(hipGetLastError());
}

template <int W>
static void dispatch(
    Comms* c,
    int64_t level,
    bool reduce,
    const void* a,
    void* b,
    uint32_t shard_bytes,
    uint32_t halo_bytes,
    uint32_t seg_bytes,
    hipStream_t stream) {
  using namespace quickreduce;
  switch (level) {
    case kInt4:
      launch<aot::CodecQ4<W>>(c, reduce, a, b, shard_bytes, halo_bytes, seg_bytes, stream);
      break;
    case kInt6:
      launch<aot::CodecQ6<W>>(c, reduce, a, b, shard_bytes, halo_bytes, seg_bytes, stream);
      break;
    case kInt8:
      launch<aot::CodecQ8<W>>(c, reduce, a, b, shard_bytes, halo_bytes, seg_bytes, stream);
      break;
    case kRaw:
      launch<aot::CodecFP<W>, false>(c, reduce, a, b, shard_bytes, halo_bytes, seg_bytes, stream);
      break;
    case kFP:
      launch<aot::CodecFP<W>>(c, reduce, a, b, shard_bytes, halo_bytes, seg_bytes, stream);
      break;
    default:
      host::RuntimeCheck(false, "unknown quick reduce level ", level);
  }
}

struct QuickRsAg {
  /// \brief Allocates this rank's buffers; max_bytes bounds the full (T, H) tensor of one call. Reduce-scatters of at
  /// least rs_two_tiles_min tiles send two tiles per flag release (0: never); every rank must pass the same value.
  static int64_t init(int64_t world_size, int64_t rank, int64_t max_bytes, int64_t rs_two_tiles_min) {
    using namespace quickreduce;
    host::RuntimeCheck(world_size == 2 || world_size == 4 || world_size == 8, "world size 2, 4 or 8");
    host::RuntimeCheck(0 <= rank && rank < world_size, "invalid rank");
    // the kernels address the buffer (two phases of about max_bytes) with 32-bit offsets
    host::RuntimeCheck(0 < max_bytes && max_bytes <= (int64_t{1} << 30), "max_bytes in (0, 1 GiB]");
    host::RuntimeCheck(0 <= rs_two_tiles_min && rs_two_tiles_min <= UINT32_MAX, "rs_two_tiles_min in [0, 2^32)");
    auto* c = new Comms();
    try {
      allocate(c, world_size, rank, max_bytes);
      c->rs_two_tiles_min = static_cast<uint32_t>(rs_two_tiles_min);
    } catch (...) {
      release(c);  // the allocation error is the one to report
      delete c;
      throw;
    }
    return reinterpret_cast<int64_t>(c);
  }

  static void get_handle(int64_t comm, const tvm::ffi::TensorView handle) {
    using namespace host;
    TensorMatcher({kHandleBytes}).with_dtype<uint8_t>().with_device<kDLCPU>().verify(handle);
    std::memcpy(handle.data_ptr(), &reinterpret_cast<Comms*>(comm)->handle, kHandleBytes);
  }

  static void open_handles(int64_t comm, const tvm::ffi::TensorView handles) {
    using namespace host;
    auto* c = reinterpret_cast<Comms*>(comm);
    TensorMatcher({int64_t{c->world_size}, kHandleBytes}).with_dtype<uint8_t>().with_device<kDLCPU>().verify(handles);
    std::vector<hipIpcMemHandle_t> ipc(c->world_size);
    std::memcpy(ipc.data(), handles.data_ptr(), ipc.size() * kHandleBytes);
    RuntimeCheck(
        std::none_of(c->peers.begin(), c->peers.end(), [](uint8_t* p) { return p != nullptr; }),
        "handles already opened");
    for (int i = 0; i < c->world_size; i++) {
      if (i == c->rank) {
        c->peers[i] = c->dbuffer;
      } else {
        // Recorded only once opened, so destroy closes exactly the handles a failed call left open.
        void* peer = nullptr;
        QRSAG_CHECK(hipIpcOpenMemHandle(&peer, ipc[i], hipIpcMemLazyEnablePeerAccess));
        c->peers[i] = static_cast<uint8_t*>(peer);
      }
    }
    QRSAG_CHECK(hipMemcpy(c->dbuffer_list, c->peers.data(), c->world_size * sizeof(uint8_t*), hipMemcpyHostToDevice));
  }

  /// \brief shard = this rank's row block of the sum of the bf16 full over the group, plus halo elements before it
  /// (rank 0: after it); full is (W * S) elements, shard S + halo. With a halo, S * 2 and halo * 2 bytes must be
  /// multiples of kScaleGroupBytes (128). Reduce-scatters and all-gathers on one communicator must alternate.
  static void reduce_scatter(
      int64_t comm, const tvm::ffi::TensorView full, const tvm::ffi::TensorView shard, int64_t level, int64_t halo) {
    run(comm, full, shard, level, true, halo, 1);
  }

  /// \brief full = every rank's bf16 row block, rank order; each block encoded once by its owner at level. With
  /// segments n > 1 the block is n equal segments and full is segment-major (segment s of rank r at (s * W + r)).
  static void all_gather(
      int64_t comm,
      const tvm::ffi::TensorView shard,
      const tvm::ffi::TensorView full,
      int64_t level,
      int64_t segments) {
    run(comm, shard, full, level, false, 0, segments);
  }

  /// \brief Exact all-gather of up to 4 separately allocated parts of this rank's row block (AllGatherSegs).
  /// \param table CPU int64 (n, 3): source address, destination address and bytes per rank of each part; part p's
  /// destination holds world_size x bytes[p] (rank r's part at r * bytes[p]).
  /// \param ref any tensor on the GPU of the call (its stream). An all-gather for the alternation rule.
  static void all_gather_segs(int64_t comm, const tvm::ffi::TensorView ref, const tvm::ffi::TensorView table) {
    using namespace host;
    auto* c = reinterpret_cast<Comms*>(comm);
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    auto R = SymbolicSize{"ref_elements"};
    TensorMatcher({R}).with_device(device).verify(ref);
    auto n = SymbolicSize{"parts"};
    TensorMatcher({n, 3}).with_dtype<int64_t>().with_device<kDLCPU>().verify(table);
    const int64_t parts = n.unwrap();
    RuntimeCheck(1 <= parts && parts <= quickreduce::kMaxSegs, "1 to 4 parts");
    const auto* row = static_cast<const int64_t*>(table.data_ptr());
    quickreduce::SegTable t{};
    int64_t total = 0;
    for (int p = 0; p < quickreduce::kMaxSegs; p++) {
      if (p < parts) {
        const int64_t bytes = row[3 * p + 2];
        RuntimeCheck(bytes > 0 && bytes % 16 == 0, "every part: a positive multiple of 16 bytes per rank");
        // the kernel moves 16 B atoms through buffer loads and stores
        RuntimeCheck(row[3 * p] % 16 == 0 && row[3 * p + 1] % 16 == 0, "every part: 16-byte aligned addresses");
        t.src[p] = reinterpret_cast<const uint8_t*>(row[3 * p]);
        t.dst[p] = reinterpret_cast<uint8_t*>(row[3 * p + 1]);
        t.off[p] = static_cast<uint32_t>(total);
        total += bytes;
      } else {
        t.src[p] = t.src[0];
        t.dst[p] = t.dst[0];
        t.off[p] = static_cast<uint32_t>(total);
      }
    }
    t.off[quickreduce::kMaxSegs] = static_cast<uint32_t>(total);
    RuntimeCheck(total * c->world_size <= c->max_bytes, "larger than the communication buffer");
    RuntimeCheck(
        total <= int64_t{c->max_tiles} * quickreduce::kBlockSize * (quickreduce::kAtoms / c->world_size) * 16,
        "more tiles than the flag slots");
    RuntimeCheck(
        c->last_kind != CallKind::kAllGather, "two all-gathers in a row on one communicator: calls must alternate");
    const auto stream = static_cast<hipStream_t>(LaunchKernel::resolve_device(device.unwrap()));
    const uint32_t shard_bytes = static_cast<uint32_t>(total);
    switch (c->world_size) {
      case 2:
        launch_segs<quickreduce::aot::CodecFP<2>>(c, t, shard_bytes, stream);
        break;
      case 4:
        launch_segs<quickreduce::aot::CodecFP<4>>(c, t, shard_bytes, stream);
        break;
      default:
        launch_segs<quickreduce::aot::CodecFP<8>>(c, t, shard_bytes, stream);
        break;
    }
    c->last_kind = CallKind::kAllGather;
  }

  /// \brief Frees everything, past a failed call too; raises the first HIP error after the last free.
  static void destroy(int64_t comm) {
    auto* c = reinterpret_cast<Comms*>(comm);
    const hipError_t err = release(c);
    delete c;
    QRSAG_CHECK(err);
  }

  static int64_t handle_bytes() {
    return kHandleBytes;
  }

 private:
  template <class Codec>
  static void launch_segs(Comms* c, quickreduce::SegTable const& t, uint32_t shard_bytes, hipStream_t stream) {
    using namespace quickreduce;
    using K = AllGatherSegs<Codec>;
    const uint32_t num_blocks = divceil(shard_bytes, kRankTileBytes<Codec>);
    hipLaunchKernelGGL(
        (all_gather_segs_kernel<K>),
        dim3(std::min<uint32_t>(kMaxNumBlocks, num_blocks)),
        dim3(kBlockTwoShot),
        0,
        stream,
        t,
        shard_bytes,
        num_blocks,
        c->rank,
        c->dbuffer_list,
        c->data_offset,
        c->ag_counters,
        c->phase_bytes);
    QRSAG_CHECK(hipGetLastError());
  }

  static void allocate(Comms* c, int64_t world_size, int64_t rank, int64_t max_bytes) {
    using namespace quickreduce;
    c->world_size = static_cast<int>(world_size);
    c->rank = static_cast<int>(rank);
    c->max_bytes = max_bytes;
    // tiles of the smallest per-rank share (INT4 / INT8 / FP alike: kRankAtoms = kAtoms / world_size atoms)
    // + 1 MiB per rank for a reduce-scatter halo
    c->max_tiles =
        static_cast<uint32_t>(divceil(max_bytes / world_size + (1 << 20), kBlockSize * (kAtoms / world_size) * 16));
    // CodecFP sends a whole tile uncompressed (kTileSize); the quantized codecs send less.
    static_assert(
        aot::CodecFP<2>::kTransmittedTileSize == kTileSize && aot::CodecFP<8>::kTransmittedTileSize == kTileSize);
    static_assert(
        aot::CodecQ8<8>::kTransmittedTileSize <= kTileSize && aot::CodecQ6<8>::kTransmittedTileSize <= kTileSize);
    c->phase_bytes = int64_t{c->max_tiles} * kTileSize;
    uint32_t flags_bytes = 2 * world_size * c->max_tiles * sizeof(uint32_t);
    c->data_offset = flags_bytes;
    QRSAG_CHECK(hipExtMallocWithFlags((void**)&c->dbuffer, flags_bytes + 2 * c->phase_bytes, hipDeviceMallocUncached));
    QRSAG_CHECK(hipMemset(c->dbuffer, 0, flags_bytes));
    std::vector<uint32_t> one(c->max_tiles, 1u);  // never the zeroed flags' color
    for (uint32_t** p : {&c->rs_counters, &c->ag_counters}) {
      QRSAG_CHECK(hipMalloc(p, c->max_tiles * sizeof(uint32_t)));
      QRSAG_CHECK(hipMemcpy(*p, one.data(), c->max_tiles * sizeof(uint32_t), hipMemcpyHostToDevice));
    }
    QRSAG_CHECK(hipMalloc(&c->dbuffer_list, world_size * sizeof(uint8_t*)));
    QRSAG_CHECK(hipIpcGetMemHandle(&c->handle, c->dbuffer));
    c->peers.assign(world_size, nullptr);
  }

  static void
  run(int64_t comm,
      const tvm::ffi::TensorView src,
      const tvm::ffi::TensorView dst,
      int64_t level,
      bool reduce,
      int64_t halo,
      int64_t segments) {
    using namespace host;
    auto* c = reinterpret_cast<Comms*>(comm);
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    auto S = SymbolicSize{"shard_elements"};
    auto N = SymbolicSize{"full_elements"};
    const tvm::ffi::TensorView& full = reduce ? src : dst;
    const tvm::ffi::TensorView& shard = reduce ? dst : src;
    // the kernels move 16 B atoms through buffer loads and stores
    TensorMatcher({N}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(full);
    TensorMatcher({S}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(shard);
    const int64_t s = S.unwrap() - halo;
    RuntimeCheck(kFP <= level && level <= kRaw, "unknown quick reduce level ", level);
    RuntimeCheck(!(reduce && level == kRaw), "kRaw is an all-gather level only");
    RuntimeCheck(halo >= 0 && halo <= s, "halo: at most a row block");
    RuntimeCheck(s > 0, "empty input: the row block has no elements");
    RuntimeCheck(N.unwrap() == s * c->world_size, "full must be world_size x (shard - halo)");
    RuntimeCheck((s * 2) % 16 == 0, "a row block must be a multiple of 16 bytes");
    // Halo rows are bitwise with their owner's only if every range cuts the rows into the same scale groups.
    RuntimeCheck(
        halo == 0 || ((s * 2) % quickreduce::kScaleGroupBytes == 0 && (halo * 2) % quickreduce::kScaleGroupBytes == 0),
        "with a halo, the row block and the halo must be multiples of ",
        quickreduce::kScaleGroupBytes,
        " bytes");
    RuntimeCheck(N.unwrap() * 2 <= c->max_bytes, "larger than the communication buffer");
    // Every tile is sent whole, so this also bounds the padded footprint by phase_bytes.
    RuntimeCheck(
        (s + halo) * 2 <= int64_t{c->max_tiles} * quickreduce::kBlockSize * (quickreduce::kAtoms / c->world_size) * 16,
        "more tiles than the flag slots");
    const CallKind kind = reduce ? CallKind::kReduceScatter : CallKind::kAllGather;
    RuntimeCheck(
        c->last_kind != kind,
        reduce ? "two reduce-scatters" : "two all-gathers",
        " in a row on one communicator: calls must alternate");
    const auto stream = static_cast<hipStream_t>(LaunchKernel::resolve_device(device.unwrap()));
    const uint32_t shard_bytes = static_cast<uint32_t>(s * 2);
    RuntimeCheck(
        segments >= 1 && shard_bytes % segments == 0 && (shard_bytes / segments) % 16 == 0,
        "segments must split the block into multiples of 16 bytes");
    const uint32_t seg_bytes = static_cast<uint32_t>(shard_bytes / segments);
    switch (c->world_size) {
      case 2:
        dispatch<2>(c, level, reduce, src.data_ptr(), dst.data_ptr(), shard_bytes, halo * 2, seg_bytes, stream);
        break;
      case 4:
        dispatch<4>(c, level, reduce, src.data_ptr(), dst.data_ptr(), shard_bytes, halo * 2, seg_bytes, stream);
        break;
      default:
        dispatch<8>(c, level, reduce, src.data_ptr(), dst.data_ptr(), shard_bytes, halo * 2, seg_bytes, stream);
        break;
    }
    c->last_kind = kind;
  }
};

}  // namespace quick_rs_ag_hip
}  // namespace sglang
