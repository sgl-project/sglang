// Zero-barrier LL xGMI push-allgather for TP-row-sharded DCP=1 DSA top-2048 on ROCm (wave64).
//
// Each rank owns `slot` rows of [INDEX_TOPK=2048] int32 (8192 bytes/row) already written in
// `buf[rank * slot : (rank + 1) * slot]`. This 1-launch kernel exchanges all ranks' slots into
// `buf[0 : world * slot]` using tagged 16-byte LL lines over uncached HIP IPC peer scratch
// (the meta buffer tail of a dedicated aiter CustomAllreduce), with no global pre/post barrier.
//
// Grid: (slot * kChunksPerRow, kWorld - 1) where kChunksPerRow = 8 (each chunk = 64 uint4 = 256 int32).
// Block: 128 threads = 2 waves:
//   - wave 0 loads this rank's chunk [64 uint4] and pushes 128 tagged 16B LL lines to peer `dst_peer`
//     (slot `rank` in `dst_peer`'s scratch).
//   - wave 1 polls the 128 tagged 16B LL lines from `src_peer` in this rank's scratch and writes
//     64 uint4 directly into `buf[src_peer * slot + s, chunk]`.
// Each (s, chunk, peer_idx) CTA tracks its own monotonic epoch word in device memory so graphs
// replay cleanly forever without host interaction or departure barriers.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include "../kimi_k3/comm/ll_hip.cuh"
#include <cstdint>
#include <custom_all_reduce.cuh>  // AITER csrc/include: CustomAllreduce, Signal

#ifndef USE_ROCM
#error "dsa/dsa_ll_allgather_hip.cuh is a wave64 (ROCm) kernel"
#endif

namespace sglang {
namespace dsa_ll_allgather {

using namespace k3_ll;

inline constexpr int kWave = 64;
inline constexpr int kThreads = 2 * kWave;
inline constexpr int kTopK = 2048;
inline constexpr int kVecsPerRow = kTopK / 4;       // 512 uint4 (8192 B)
inline constexpr int kChunksPerRow = kVecsPerRow / kWave;  // 8 chunks of 64 uint4
inline constexpr int kLinesPerChunk = 2 * kWave;    // 128 16B LL lines per chunk (2 per uint4)

template <int kWorld>
struct Params {
  int32_t* __restrict__ buf;  // [kWorld * slot, kTopK] int32, rank's own rows already populated
  uint4* scratch[kWorld];     // uncached IPC scratch base per rank
  const uint4* self_scratch;  // scratch[rank]
  int32_t* __restrict__ epochs;  // [max_slots * kChunksPerRow * (kWorld - 1)]
  int32_t max_slots;
  int32_t slot;
  int32_t rank;
};

template <int kWorld>
__global__ __launch_bounds__(kThreads) void dsa_ll_allgather_kernel(const __grid_constant__ Params<kWorld> p) {
  const int sc = static_cast<int>(blockIdx.x);  // s * kChunksPerRow + chunk
  const int p_idx = static_cast<int>(blockIdx.y);  // 0 .. kWorld - 2
  const int s = sc / kChunksPerRow;
  const int chunk = sc - s * kChunksPerRow;
  const int peer = p_idx < p.rank ? p_idx : p_idx + 1;

  const int wave = static_cast<int>(threadIdx.x) >> 6;
  const int lane = static_cast<int>(threadIdx.x) & (kWave - 1);

  const int epoch_idx = sc * (kWorld - 1) + p_idx;
  const uint32_t flag = next_flag(p.epochs, epoch_idx);
  const int64_t half_stride =
      static_cast<int64_t>(kWorld) * p.max_slots * kChunksPerRow * kLinesPerChunk;
  const int64_t half_off = static_cast<int64_t>(flag & 1u) * half_stride;
  const int64_t chunk_off =
      (static_cast<int64_t>(s) * kChunksPerRow + chunk) * kLinesPerChunk;

  if (wave == 0) {
    // Push local chunk [64 uint4] into peer's scratch slot for `p.rank`.
    const int64_t src_row = static_cast<int64_t>(p.rank) * p.slot + s;
    const uint4* src_ptr =
        reinterpret_cast<const uint4*>(p.buf + src_row * kTopK) + chunk * kWave;
    const uint4 val = src_ptr[lane];

    // Compile-time constant indexing into p.scratch[] avoids vector load + waitcnt on kernargs.
    uint4* dst_base = nullptr;
#pragma unroll
    for (int r = 0; r < kWorld; ++r) {
      if (r == peer) {
        dst_base = p.scratch[r];
      }
    }
    uint4* dst =
        dst_base + half_off +
        static_cast<int64_t>(p.rank) * p.max_slots * kChunksPerRow * kLinesPerChunk +
        chunk_off;
    ll_push(dst, lane, kWave, val, flag);
  } else {
    // Poll `peer`'s chunk in our own scratch and unpack straight into `p.buf[peer * slot + s]`.
    const uint4* src =
        p.self_scratch + half_off +
        static_cast<int64_t>(peer) * p.max_slots * kChunksPerRow * kLinesPerChunk +
        chunk_off;
    uint4 a, b;
    do {
      a = ll_load(src + lane);
      b = ll_load(src + kWave + lane);
    } while (!ll_ready(a, b, flag));
    const uint4 out_v = ll_payload(a, b);
    const int64_t dst_row = static_cast<int64_t>(peer) * p.slot + s;
    uint4* dst_ptr =
        reinterpret_cast<uint4*>(p.buf + dst_row * kTopK) + chunk * kWave;
    dst_ptr[lane] = out_v;
    if (lane == 0) {
      p.epochs[epoch_idx] = static_cast<int32_t>(flag);
    }
  }
}

template <int kWorld>
struct DsaLLAllGatherKernel {
  static void run(
      int64_t fa_ptr,
      const tvm::ffi::TensorView buf,
      const tvm::ffi::TensorView epochs,
      int64_t slot,
      int64_t max_slots,
      int64_t rank) {
    using namespace host;
    RuntimeCheck(fa_ptr != 0, "fa_ptr must be non-null");
    RuntimeCheck(slot >= 1 && slot <= max_slots, "slot out of range");
    RuntimeCheck(rank >= 0 && rank < kWorld, "rank out of range");
    RuntimeCheck(
        buf.dim() == 2 && buf.size(0) == kWorld * slot && buf.size(1) == kTopK && buf.is_contiguous(),
        "buf must be contiguous [world * slot, 2048] int32");
    RuntimeCheck(
        epochs.numel() >= max_slots * kChunksPerRow * (kWorld - 1),
        "epochs buffer too small");

    auto* fa = reinterpret_cast<aiter::CustomAllreduce*>(fa_ptr);
    RuntimeCheck(fa->world_size_ == kWorld, "DSA LL allgather built for ", kWorld, " ranks");
    Params<kWorld> p{};
    p.buf = static_cast<int32_t*>(buf.data_ptr());
    p.epochs = static_cast<int32_t*>(epochs.data_ptr());
    p.max_slots = static_cast<int32_t>(max_slots);
    p.slot = static_cast<int32_t>(slot);
    p.rank = fa->rank_;
    for (int r = 0; r < kWorld; ++r) {
      p.scratch[r] =
          reinterpret_cast<uint4*>(reinterpret_cast<char*>(fa->sg_.signals[r]) + sizeof(aiter::Signal));
    }
    p.self_scratch = p.scratch[fa->rank_];

    const DLDevice dev = buf.device();
    dim3 grid(static_cast<unsigned>(slot * kChunksPerRow), static_cast<unsigned>(kWorld - 1), 1);
    LaunchKernel(grid, kThreads, dev)(dsa_ll_allgather_kernel<kWorld>, p);
  }
};

}  // namespace dsa_ll_allgather
}  // namespace sglang
