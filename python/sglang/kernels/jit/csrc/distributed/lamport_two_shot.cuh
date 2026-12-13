// CustomAllReduceV2's lamport_two_shot: a bf16 two-shot push all-reduce over a
// symmetric buffer of its own, for wide NVLink domains (16 ranks on GB300 NVL72).
//
// One launch: every rank pushes chunk q of its input to rank q (reduce-scatter),
// the owner reduces the world_size partials in fp32 in rank order 0..W-1 and
// rounds to bf16 once, pushes the reduced chunk to every peer (all-gather), and
// every rank drains the peers' reduced chunks. No barrier: a slot is full once
// none of its bf16 words holds the empty marker, -0.
//
// Buffer layout per rank, `slot_bytes` per slot (the reduce-scatter and
// all-gather slots of phase p are [p][0][src] and [p][1][src]):
//   [2 phases][2 stages][world_size sources][slot_bytes]
// The phase is bit 0 of the upper word of `epoch[0]`; every launch advances
// that word by exactly one once all of its blocks have committed. The layout,
// the -0 marker (input -0 is sent as +0) and the epoch protocol are a public
// contract: CustomAllReduceV2.lamport_two_shot_view() hands them to kernels
// that share this buffer and counter in the same stream.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace device::lamport_two_shot {

inline constexpr uint32_t kMaxWorldSize = 16;

struct Peers {
  uint64_t ptr[kMaxWorldSize];
};

namespace ptx {

SGL_DEVICE void st_relaxed_sys_global_v4(void* addr, uint4 v) {
  asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

SGL_DEVICE uint4 ld_relaxed_sys_global_v4(const void* addr) {
  uint4 v;
  asm volatile("ld.relaxed.sys.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(addr)
               : "memory");
  return v;
}

SGL_DEVICE void red_relaxed_gpu_global_add_u64(uint64_t* addr, uint64_t v) {
  asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" ::"l"(addr), "l"(v) : "memory");
}

}  // namespace ptx

// bf16 -0 in both halves of every word
inline constexpr uint32_t kEmptyWord = 0x80008000u;

SGL_DEVICE uint4 clear_neg_zero(uint4 v) {
  auto w = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t lo = w[i] & 0xffffu, hi = w[i] >> 16;
    if (lo == 0x8000u) lo = 0;
    if (hi == 0x8000u) hi = 0;
    w[i] = lo | (hi << 16);
  }
  return v;
}

SGL_DEVICE bool has_neg_zero(uint4 v) {
  const auto w = reinterpret_cast<const uint32_t*>(&v);
  bool r = false;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    r |= ((w[i] & 0xffffu) == 0x8000u) | ((w[i] >> 16) == 0x8000u);
  }
  return r;
}

// Block 0 adds 2^32 - (grid - 1), every other block 1: the upper word moves by
// one only once the whole grid has committed.
SGL_DEVICE void epoch_commit(uint64_t* epoch) {
  if (threadIdx.x == 0) {
    ptx::red_relaxed_gpu_global_add_u64(epoch, blockIdx.x == 0 ? (uint64_t{1} << 32) - (gridDim.x - 1) : uint64_t{1});
  }
}

// Warp w of block b covers vectors [(b + grid * w) * 32, +32): consecutive
// warps of one block touch distant vectors, spreading every block over all peers.
SGL_DEVICE int64_t round_robin_tid() {
  const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  return (int64_t{blockIdx.x} + int64_t{gridDim.x} * warp) * 32 + lane;
}

/// \brief The lamport_two_shot all-reduce; blockDim == 32 * kWorldSize.
template <uint32_t kWorldSize, bool kUsePDL>
__global__ void __launch_bounds__(32 * kWorldSize) all_reduce_kernel(
    const __grid_constant__ Peers ws,
    const uint4* __restrict__ in,
    uint4* __restrict__ out,
    int64_t num_vecs,
    int64_t slot_bytes,
    uint32_t rank,
    uint64_t* epoch) {
  PDLWaitPrimary<kUsePDL>();
  const uint32_t phase = static_cast<uint32_t>(*epoch >> 32) & 1u;
  const int64_t tid = round_robin_tid(), num_threads = int64_t{gridDim.x} * blockDim.x;
  const int64_t chunk = num_vecs / kWorldSize;
  const int64_t rs_off = int64_t{phase} * 2 * kWorldSize * slot_bytes;
  const int64_t ag_off = rs_off + int64_t{kWorldSize} * slot_bytes;
  // reduce-scatter push: my partial of chunk q -> rank q, source slot `rank`
  for (int64_t v = tid; v < num_vecs; v += num_threads) {
    const auto q = static_cast<uint32_t>(v / chunk);
    if (q == rank) continue;
    const int64_t j = v - int64_t{q} * chunk;
    ptx::st_relaxed_sys_global_v4(
        reinterpret_cast<uint8_t*>(ws.ptr[q]) + rs_off + int64_t{rank} * slot_bytes + j * 16, clear_neg_zero(in[v]));
  }
  const uint4 empty = make_uint4(kEmptyWord, kEmptyWord, kEmptyWord, kEmptyWord);
  const auto mine = reinterpret_cast<uint8_t*>(ws.ptr[rank]);
  // Block transpose: warp q polls source q for 32 consecutive vectors, warp 0
  // reduces them in rank order, warp q pushes the result to rank q.
  __shared__ uint4 partials[kWorldSize][32];
  __shared__ uint4 reduced[32];
  const uint32_t t = threadIdx.x, q = t / 32, jj = t % 32;
  for (int64_t j0 = int64_t{blockIdx.x} * 32; j0 < chunk; j0 += int64_t{gridDim.x} * 32) {
    const int64_t j = j0 + jj;
    if (j < chunk) {
      uint4 x;
      if (q == rank) {
        x = clear_neg_zero(in[int64_t{rank} * chunk + j]);
      } else {
        const auto slot = mine + rs_off + int64_t{q} * slot_bytes + j * 16;
        do {
          x = ptx::ld_relaxed_sys_global_v4(slot);
        } while (has_neg_zero(x));
        *reinterpret_cast<uint4*>(slot) = empty;
      }
      partials[q][jj] = x;
    }
    __syncthreads();
    if (t < 32 && j0 + t < chunk) {
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i)
        acc[i] = 0.f;
#pragma unroll
      for (uint32_t src = 0; src < kWorldSize; ++src) {
        const uint4 x = partials[src][t];
        const auto b = reinterpret_cast<const bf16_t*>(&x);
#pragma unroll
        for (int i = 0; i < 8; ++i)
          acc[i] += __bfloat162float(b[i]);
      }
      uint4 o;
      const auto ob = reinterpret_cast<bf16_t*>(&o);
#pragma unroll
      for (int i = 0; i < 8; ++i)
        ob[i] = __float2bfloat16(acc[i]);
      o = clear_neg_zero(o);
      out[int64_t{rank} * chunk + j0 + t] = o;
      reduced[t] = o;
    }
    __syncthreads();
    if (q != rank && j < chunk) {
      ptx::st_relaxed_sys_global_v4(
          reinterpret_cast<uint8_t*>(ws.ptr[q]) + ag_off + int64_t{rank} * slot_bytes + j * 16, reduced[jj]);
    }
  }
  // drain the peers' reduced chunks, one vector per thread
  for (int64_t e = tid; e < chunk * kWorldSize; e += num_threads) {
    const auto src = static_cast<uint32_t>(e / chunk);
    const int64_t j = e - int64_t{src} * chunk;
    if (src == rank) continue;
    const auto slot = mine + ag_off + int64_t{src} * slot_bytes + j * 16;
    uint4 x;
    do {
      x = ptx::ld_relaxed_sys_global_v4(slot);
    } while (has_neg_zero(x));
    out[int64_t{src} * chunk + j] = x;
    *reinterpret_cast<uint4*>(slot) = empty;
  }
  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();  // every thread has read the phase before this block commits
  epoch_commit(epoch);
}

}  // namespace device::lamport_two_shot

template <uint32_t kWorldSize, bool kUsePDL>
struct LamportTwoShotKernel {
  static_assert(kWorldSize == 8 || kWorldSize == 16, "lamport_two_shot is built for 8 or 16 ranks");
  static constexpr uint32_t kBlockSize = 32 * kWorldSize;

  /// \brief Blocks of `all_reduce` that fit on the device at once: every block
  ///        polls peers' blocks, so the whole grid has to be resident.
  static int64_t max_blocks(int64_t device_id) {
    const auto num_sm = host::runtime::get_sm_count(static_cast<int>(device_id));
    return int64_t{num_sm} * host::runtime::get_blocks_per_sm(
                                 device::lamport_two_shot::all_reduce_kernel<kWorldSize, kUsePDL>, kBlockSize);
  }

  /**
   * \brief All-reduce `in` into `out` (bf16, same shape) over the buffer.
   * \param workspaces Every rank's buffer address, in rank order.
   * \param slot_bytes Bytes per slot; one rank's chunk has to fit.
   * \param epoch      This rank's int64 [2] counter, zero-filled before first use.
   * \param num_blocks Grid size; at most `max_blocks`.
   */
  static void
  run(const tvm::ffi::TensorView in,
      const tvm::ffi::TensorView out,
      const tvm::ffi::Array<int64_t> workspaces,
      int64_t slot_bytes,
      int64_t rank,
      const tvm::ffi::TensorView epoch,
      int64_t num_blocks) {
    using namespace host;
    auto N = SymbolicSize{"num_elements"};
    auto device_sym = SymbolicDevice{};
    device_sym.set_options<kDLCUDA>();
    TensorMatcher({N})  //
        .with_dtype<bf16_t>()
        .with_device<kDLCUDA>(device_sym)
        .ensure_alignment(16)
        .verify(in)
        .verify(out);
    TensorMatcher({2})  //
        .with_dtype<int64_t>()
        .with_device<kDLCUDA>(device_sym)
        .verify(epoch);
    CHECK_HOST(static_cast<int64_t>(workspaces.size()) == kWorldSize) << workspaces.size();
    CHECK_HOST(0 <= rank && rank < kWorldSize) << rank;
    const int64_t nbytes = N.unwrap() * static_cast<int64_t>(sizeof(bf16_t));
    CHECK_HOST(nbytes % (16 * kWorldSize) == 0) << nbytes << " B is not whole 16 B vectors per rank";
    CHECK_HOST(nbytes / kWorldSize <= slot_bytes) << nbytes << " B overflows a slot of " << slot_bytes;
    if (nbytes == 0) return;
    const DLDevice dev = device_sym.unwrap();
    static const int64_t kMaxBlocks = max_blocks(dev.device_id);
    CHECK_HOST(0 < num_blocks && num_blocks <= kMaxBlocks) << num_blocks << " blocks, " << kMaxBlocks << " fit";
    device::lamport_two_shot::Peers peers{};
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      peers.ptr[i] = static_cast<uint64_t>(workspaces[i]);
    }
    LaunchKernel(static_cast<uint32_t>(num_blocks), kBlockSize, dev)
        .enable_pdl(kUsePDL)(
            device::lamport_two_shot::all_reduce_kernel<kWorldSize, kUsePDL>,
            peers,
            static_cast<const uint4*>(in.data_ptr()),
            static_cast<uint4*>(out.data_ptr()),
            nbytes / 16,
            slot_bytes,
            static_cast<uint32_t>(rank),
            static_cast<uint64_t*>(epoch.data_ptr()));
  }
};

}  // namespace sglang
