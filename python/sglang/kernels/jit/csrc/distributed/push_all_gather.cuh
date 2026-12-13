// One-shot push all-gather along dim 0: raw 16-byte copies, so any dtype is
// gathered bit for bit (the Lamport push planes canonicalize -0.0 and cannot
// carry integer payloads).
//
// Buffers (symmetric memory, one per rank, owned by Python):
//   data[q]:  [2 phases][kWorldSize slots][slot_bytes], slot r holds rank r's shard
//   flags[q]: [kWorldSize sources][kMaxBlocks] u32 epochs, zeroed once at allocation
//
// Block b of rank r pushes its slice of the shard into slot r of every peer and
// into its own output, then (after a block barrier) thread q stores the epoch
// into flags[q][r][b]. Warp q polls flags[r][q][b] on this rank until it reaches
// the epoch, and the block copies slice b of every peer's slot out of its own
// buffer. Block b only waits on block b of its peers, after its own push, so a
// fully co-resident grid cannot deadlock.
//
// The epoch is a rank-local 64-bit counter: the upper word counts completed
// calls, the lower word counts the blocks of the running call that have not
// committed yet (block 0 adds 2^32 - (grid - 1), the others add 1). Flags carry
// the upper word plus one and are never cleared. Data is double-buffered by its
// parity: a peer can only be two epochs ahead once it has received this rank's
// flags of the next epoch, which this rank sends after it finished reading.
// Every launch on one buffer set must be ordered on one stream.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/distributed/ptx.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

namespace sglang {

namespace device::push_all_gather {

/// `st.relaxed.sys.global.u32`: the epoch flag a peer polls. Ordering comes
/// from the system fence issued before it.
SGL_DEVICE void store_relaxed_sys(uint32_t* ptr, uint32_t val) {
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
}

}  // namespace device::push_all_gather

inline constexpr uint32_t kPushAllGatherThreads = 512;
// Flag slots per source; every launch width is at most this.
inline constexpr uint32_t kPushAllGatherMaxBlocks = 264;

template <int64_t kWorldSize>
struct PushAllGatherParams {
  uint8_t* data[kWorldSize];
  uint32_t* flags[kWorldSize];
  const uint4* __restrict__ input;
  uint4* __restrict__ output;
  uint64_t* epoch;
  int64_t num_vecs;    // 16-byte vectors in this rank's shard
  int64_t slot_bytes;  // bytes of one slot of `data`
  uint32_t rank;
};

template <int64_t kWorldSize, bool kUsePDL>
__global__ __launch_bounds__(kPushAllGatherThreads) void push_all_gather_kernel(
    const __grid_constant__ PushAllGatherParams<kWorldSize> params) {
  using namespace device;
  // warp q polls source q
  static_assert(kWorldSize * kWarpThreads <= kPushAllGatherThreads);

  PDLWaitPrimary<kUsePDL>();
  const uint64_t epoch_word = *params.epoch;
  const uint32_t epoch = static_cast<uint32_t>(epoch_word >> 32) + 1u;
  const int64_t phase_offset = static_cast<int64_t>((epoch_word >> 32) & 1ull) * kWorldSize * params.slot_bytes;
  const int64_t nvec = params.num_vecs;
  const int64_t per_block = (nvec + gridDim.x - 1) / gridDim.x;
  const int64_t begin = static_cast<int64_t>(blockIdx.x) * per_block;
  const int64_t end = begin + per_block < nvec ? begin + per_block : nvec;
  const int64_t count = end > begin ? end - begin : 0;
  const uint32_t tid = threadIdx.x;
  const uint32_t rank = params.rank;

  // A. push this block's slice into slot `rank` of every peer, and into the output
  for (int64_t v = begin + tid; v < begin + count; v += blockDim.x) {
    const uint4 x = params.input[v];
    params.output[static_cast<int64_t>(rank) * nvec + v] = x;
#pragma unroll
    for (int64_t k = 1; k < kWorldSize; ++k) {
      const int64_t q = (rank + k) % kWorldSize;
      ptx::st_global_16B(x, params.data[q] + phase_offset + static_cast<int64_t>(rank) * params.slot_bytes, v);
    }
  }
  __syncthreads();
  // B. release: the system fence after the barrier covers the whole block's stores
  if (tid < kWorldSize && tid != rank) {
    __threadfence_system();
    push_all_gather::store_relaxed_sys(
        params.flags[tid] + static_cast<int64_t>(rank) * kPushAllGatherMaxBlocks + blockIdx.x, epoch);
  }
  // C. acquire: one polling lane per source warp
  {
    const uint32_t source = tid / kWarpThreads;
    if (source < kWorldSize && source != rank && tid % kWarpThreads == 0) {
      const uint32_t* flag = params.flags[rank] + static_cast<int64_t>(source) * kPushAllGatherMaxBlocks + blockIdx.x;
      while (static_cast<int32_t>(ptx::load_acquire_sys(flag) - epoch) < 0) {
      }
    }
  }
  __syncthreads();
  // D. copy every peer's slice of this block out of this rank's buffer
  const uint8_t* mine = params.data[rank] + phase_offset;
  for (int64_t e = tid; e < count * kWorldSize; e += blockDim.x) {
    const int64_t q = e / count;
    if (q == rank) continue;
    const int64_t v = begin + (e - q * count);
    uint4 x;
    ptx::ld_relaxed_16B(x, mine + q * params.slot_bytes, v);
    params.output[q * nvec + v] = x;
  }
  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  if (tid == 0) {
    ptx::red_add_relaxed_gpu(params.epoch, blockIdx.x == 0 ? (1ull << 32) - (gridDim.x - 1) : 1ull);
  }
}

/**
 * \brief Host side of the one-shot push all-gather for `kWorldSize` ranks.
 *
 * \tparam kWorldSize Ranks in the group: 4, 8 or 16
 * \tparam kUsePDL    Whether to launch with PDL
 */
template <int64_t kWorldSize, bool kUsePDL>
struct PushAllGather {
  static_assert(kWorldSize == 4 || kWorldSize == 8 || kWorldSize == 16);
  static constexpr auto kernel = push_all_gather_kernel<kWorldSize, kUsePDL>;

  /**
   * \brief `output[r * n : (r + 1) * n] = input of rank r` for every rank r.
   *
   * \param input      This rank's shard, flat, `n` elements, 16-byte aligned
   * \param output     Flat, `kWorldSize * n` elements of the same dtype
   * \param epoch      Rank-local `[1]` int64 counter, zeroed once
   * \param data       Every rank's data buffer address, by rank
   * \param flags      Every rank's flag buffer address, by rank
   * \param slot_bytes Bytes of one slot; the shard must fit one
   * \param rank       This rank
   * \param num_blocks Launch width, at most `max_resident_blocks()`
   */
  static void
  run(tvm::ffi::TensorView input,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView epoch,
      tvm::ffi::Array<int64_t> data,
      tvm::ffi::Array<int64_t> flags,
      int64_t slot_bytes,
      int64_t rank,
      int64_t num_blocks) {
    using namespace host;
    auto n = SymbolicSize{"num_elements"};
    auto dtype = SymbolicDType{};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({n})  //
        .with_dtype(dtype)
        .with_device(device)
        .ensure_alignment(16)
        .verify(input);
    TensorMatcher({kWorldSize * n.unwrap()})  //
        .with_dtype(dtype)
        .with_device(device)
        .ensure_alignment(16)
        .verify(output);
    TensorMatcher({1})  //
        .with_dtype<int64_t>()
        .with_device(device)
        .verify(epoch);
    CHECK_HOST(static_cast<int64_t>(data.size()) == kWorldSize && static_cast<int64_t>(flags.size()) == kWorldSize)
        << "one buffer per rank, got " << data.size() << " / " << flags.size();
    CHECK_HOST(0 <= rank && rank < kWorldSize) << rank;
    const int64_t nbytes = n.unwrap() * static_cast<int64_t>(dtype_bytes(dtype.unwrap()));
    CHECK_HOST(nbytes > 0 && nbytes % 16 == 0 && nbytes <= slot_bytes)
        << "the shard must be a multiple of 16 bytes and fit a slot of " << slot_bytes << ", got " << nbytes;
    CHECK_HOST(1 <= num_blocks && num_blocks <= kPushAllGatherMaxBlocks) << num_blocks;

    PushAllGatherParams<kWorldSize> params{};
    for (int64_t q = 0; q < kWorldSize; ++q) {
      params.data[q] = reinterpret_cast<uint8_t*>(data[q]);
      params.flags[q] = reinterpret_cast<uint32_t*>(flags[q]);
    }
    params.input = static_cast<const uint4*>(input.data_ptr());
    params.output = static_cast<uint4*>(output.data_ptr());
    params.epoch = static_cast<uint64_t*>(epoch.data_ptr());
    params.num_vecs = nbytes / 16;
    params.slot_bytes = slot_bytes;
    params.rank = static_cast<uint32_t>(rank);
    LaunchKernel(static_cast<uint32_t>(num_blocks), kPushAllGatherThreads, device.unwrap())
        .enable_pdl(kUsePDL)(kernel, params);
  }

  /// The widest grid that is fully co-resident on `device_id`, capped at the
  /// flag slots. Every block of a call must run at once: block b waits on block
  /// b of every peer.
  static int64_t max_resident_blocks(int64_t device_id) {
    using namespace host;
    const auto per_sm = runtime::get_blocks_per_sm(kernel, kPushAllGatherThreads);
    const auto num_sms = runtime::get_sm_count(static_cast<int>(device_id));
    return std::min<int64_t>(static_cast<int64_t>(per_sm) * num_sms, kPushAllGatherMaxBlocks);
  }
};

}  // namespace sglang
