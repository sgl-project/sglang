// SPDX-License-Identifier: Apache-2.0
// Pinned-host all-reduce for two GPUs on one node without peer access.
//
// Port of vllm-project/vllm#69979 (csrc/pinned_host_all_reduce.cuh, author
// LDD19): the kernels and the protocol are unchanged; only the launch glue is
// rewritten for SGLang's tvm-ffi JIT modules.
//
// Both processes map one host shared-memory segment as mapped pinned memory and
// exchange their inputs through it inside a single kernel (plus a device-to-host
// copy in copy-engine mode), with no host synchronization, so calls can be
// captured in CUDA graphs.
//
// Modes by size:
//  - LL: NCCL's LL lines {data, tag, data, tag}; one store publishes data and
//    flag together and the reader polls the data itself.
//  - flag: plain stores, a system fence, then one flag.
//  - copy engine: cudaMemcpyAsync into this rank's slot, then a kernel raises a
//    flag, waits for the peer's, reads the peer slot and sums. The slot is
//    single-buffered, so the kernel ends with an ack handshake.
//
// The sequence number is 64-bit and never wraps. LL and flag buffers alternate
// by its parity: a rank reaches call s + 2 only after the peer published s + 1,
// which the peer does only after every read of the parity-s buffer.
//
// Both ranks compute float(mine) + float(peer) rounded once, so results are
// identical on both ranks and match NCCL's two-rank sum bit for bit.

#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace sglang::pinned_host_ar {

#define PH_DINLINE __device__ __forceinline__

using Seq = unsigned long long;
constexpr int kLLThreads = 128;
constexpr int kThreads = 512;

struct RankSignals {
  alignas(128) Seq flag;
  alignas(128) Seq ce_ready;
  alignas(128) Seq ce_ack;
};

// Device memory (16 bytes, zero-initialised): the last finished call and a
// block counter for it.
struct State {
  Seq seq;
  unsigned int blocks_done;
};

// Offsets into the shared host buffer:
//   signals  RankSignals[rank]
//   ll       [parity][rank] blocks of 2 * ll_max bytes (8 payload B per 16)
//   flag     [parity][rank] blocks of flag_max bytes
//   ce       [rank] blocks of max_size bytes
struct Layout {
  size_t ll, flag, ce, total;
  static constexpr size_t align(size_t n) {
    return (n + 4095) & ~size_t{4095};
  }
  Layout(size_t ll_max, size_t flag_max, size_t max_size)
      : ll(align(2 * sizeof(RankSignals))),
        flag(ll + align(2 * 2 * 2 * ll_max)),
        ce(flag + align(2 * 2 * flag_max)),
        total(ce + align(2 * max_size)) {}
};

PH_DINLINE void st_volatile_v4(uint4* p, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

PH_DINLINE uint4 ld_volatile_v4(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

PH_DINLINE void st_release(Seq* p, Seq v) {
  asm volatile("st.release.sys.global.u64 [%1], %0;" ::"l"(v), "l"(p) : "memory");
}

PH_DINLINE Seq ld_acquire(const Seq* p) {
  Seq v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

// The peer may already be one call ahead, so wait for >= seq.
PH_DINLINE void wait_flag(const Seq* flag, Seq seq) {
  while (ld_acquire(flag) < seq)
    ;
}

// Never 0, so lines of the zero-filled buffer never match.
PH_DINLINE uint32_t ll_tag(Seq seq) {
  return static_cast<uint32_t>(seq % 0xFFFFFFFFull) + 1;
}

// Elementwise sum of two 32-bit words of packed T in fp32, rounded once.
template <typename T>
PH_DINLINE uint32_t packed_sum(uint32_t a, uint32_t b);

template <>
PH_DINLINE uint32_t packed_sum<float>(uint32_t a, uint32_t b) {
  const float r = __uint_as_float(a) + __uint_as_float(b);
  return __float_as_uint(r);
}

template <>
PH_DINLINE uint32_t packed_sum<__nv_bfloat16>(uint32_t a, uint32_t b) {
  const __nv_bfloat162 x = *reinterpret_cast<__nv_bfloat162*>(&a);
  const __nv_bfloat162 y = *reinterpret_cast<__nv_bfloat162*>(&b);
  const float2 fx = __bfloat1622float2(x), fy = __bfloat1622float2(y);
  __nv_bfloat162 r = __floats2bfloat162_rn(fx.x + fy.x, fx.y + fy.y);
  return *reinterpret_cast<uint32_t*>(&r);
}

template <>
PH_DINLINE uint32_t packed_sum<half>(uint32_t a, uint32_t b) {
  const half2 x = *reinterpret_cast<half2*>(&a);
  const half2 y = *reinterpret_cast<half2*>(&b);
  const float2 fx = __half22float2(x), fy = __half22float2(y);
  half2 r = __floats2half2_rn(fx.x + fy.x, fx.y + fy.y);
  return *reinterpret_cast<uint32_t*>(&r);
}

template <typename T>
PH_DINLINE uint4 packed_sum(uint4 a, uint4 b) {
  return make_uint4(packed_sum<T>(a.x, b.x), packed_sum<T>(a.y, b.y), packed_sum<T>(a.z, b.z), packed_sum<T>(a.w, b.w));
}

PH_DINLINE Seq begin_call(const State* state) {
  __shared__ Seq seq;
  if (threadIdx.x == 0) seq = state->seq + 1;
  __syncthreads();
  return seq;
}

// The last block to finish publishes the call's sequence number for the next
// kernel on the stream.
PH_DINLINE void finish_call(State* state, Seq seq) {
  state->blocks_done = 0;
  *reinterpret_cast<volatile Seq*>(&state->seq) = seq;
}

PH_DINLINE bool last_block(State* state) {
  __threadfence();
  return atomicAdd(&state->blocks_done, 1u) == gridDim.x - 1;
}

template <typename T>
__global__ void __launch_bounds__(kLLThreads) ll_kernel(
    const uint2* __restrict__ input,
    uint2* __restrict__ output,
    uint4* ll,
    size_t ll_lines,
    int rank,
    size_t nlines,
    State* state) {
  const Seq seq = begin_call(state);
  const uint32_t tag = ll_tag(seq);
  const int parity = seq & 1;
  uint4* mine = ll + (parity * 2 + rank) * ll_lines;
  const uint4* peer = ll + (parity * 2 + (rank ^ 1)) * ll_lines;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t t0 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  for (size_t i = t0; i < nlines; i += stride) {
    const uint2 v = input[i];
    st_volatile_v4(mine + i, make_uint4(v.x, tag, v.y, tag));
  }
  // Poll up to four lines at a time so their PCIe round trips overlap.
  for (size_t i = t0; i < nlines; i += 4 * stride) {
    bool pending[4];
#pragma unroll
    for (int u = 0; u < 4; u++)
      pending[u] = i + u * stride < nlines;
    while (pending[0] || pending[1] || pending[2] || pending[3]) {
      uint4 p[4];
#pragma unroll
      for (int u = 0; u < 4; u++)
        if (pending[u]) p[u] = ld_volatile_v4(peer + i + u * stride);
#pragma unroll
      for (int u = 0; u < 4; u++) {
        if (pending[u] && p[u].y == tag && p[u].w == tag) {
          const size_t j = i + u * stride;
          const uint2 v = input[j];
          output[j] = make_uint2(packed_sum<T>(v.x, p[u].x), packed_sum<T>(v.y, p[u].z));
          pending[u] = false;
        }
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 && last_block(state)) finish_call(state, seq);
}

// One block.
template <typename T>
__global__ void __launch_bounds__(kThreads) flag_kernel(
    const uint4* __restrict__ input,
    uint4* __restrict__ output,
    RankSignals* signals,
    uint4* data,
    size_t data_vecs,
    int rank,
    size_t nvec,
    State* state) {
  const Seq seq = begin_call(state);
  const int parity = seq & 1;
  uint4* mine = data + (parity * 2 + rank) * data_vecs;
  const uint4* peer = data + (parity * 2 + (rank ^ 1)) * data_vecs;

  for (size_t i = threadIdx.x; i < nvec; i += blockDim.x)
    mine[i] = input[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    st_release(&signals[rank].flag, seq);
    wait_flag(&signals[rank ^ 1].flag, seq);
  }
  __syncthreads();
  for (size_t i = threadIdx.x; i < nvec; i += blockDim.x)
    output[i] = packed_sum<T>(input[i], ld_volatile_v4(peer + i));
  __syncthreads();
  if (threadIdx.x == 0) finish_call(state, seq);
}

// The copy of this rank's input into its host slot finished before launch.
template <typename T>
__global__ void __launch_bounds__(kThreads) ce_kernel(
    const uint4* __restrict__ input,
    uint4* __restrict__ output,
    RankSignals* signals,
    const uint4* peer,
    int rank,
    size_t nvec,
    State* state) {
  const Seq seq = begin_call(state);
  RankSignals* mine = &signals[rank];
  RankSignals* other = &signals[rank ^ 1];
  if (threadIdx.x == 0) {
    if (blockIdx.x == 0) st_release(&mine->ce_ready, seq);
    wait_flag(&other->ce_ready, seq);
  }
  __syncthreads();
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < nvec; i += stride)
    output[i] = packed_sum<T>(input[i], ld_volatile_v4(peer + i));
  __syncthreads();
  if (threadIdx.x == 0 && last_block(state)) {
    // Every block has read the peer slot: ack, then wait for the peer's ack
    // before the next call's copy may overwrite this rank's slot.
    st_release(&mine->ce_ack, seq);
    wait_flag(&other->ce_ack, seq);
    finish_call(state, seq);
  }
}

// ---- host side -------------------------------------------------------------

int64_t buffer_size(int64_t ll_max, int64_t flag_max, int64_t max_size) {
  return static_cast<int64_t>(Layout(ll_max, flag_max, max_size).total);
}

// Registers `bytes` of shared host memory at `host` (page aligned, zero
// filled, mapped by both ranks) as mapped pinned memory for the current
// device; returns its device address.
int64_t register_host(int64_t host_addr, int64_t bytes) {
  void* h = reinterpret_cast<void*>(host_addr);
  cudaError_t e = cudaHostRegister(h, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
  host::RuntimeCheck(e == cudaSuccess, "cudaHostRegister failed: ", cudaGetErrorString(e));
  void* dev = nullptr;
  e = cudaHostGetDevicePointer(&dev, h, 0);
  if (e != cudaSuccess) cudaHostUnregister(h);
  host::RuntimeCheck(e == cudaSuccess, "cudaHostGetDevicePointer failed: ", cudaGetErrorString(e));
  return reinterpret_cast<int64_t>(dev);
}

void unregister_host(int64_t host_addr) {
  cudaHostUnregister(reinterpret_cast<void*>(host_addr));
}

// out = inp (this rank) + inp (peer). `state` is a 16-byte zero-initialised
// device tensor owned by the caller; all calls on it must be ordered on one
// stream (eager calls and captured graphs on the model stream are).
template <typename T>
void all_reduce(
    tvm::ffi::TensorView inp,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView state,
    int64_t host_addr,
    int64_t device_addr,
    int64_t rank,
    int64_t ll_max,
    int64_t flag_max,
    int64_t max_size) {
  const size_t bytes = static_cast<size_t>(inp.numel()) * sizeof(T);
  host::RuntimeCheck(
      bytes > 0 && bytes % 16 == 0 && bytes <= static_cast<size_t>(max_size),
      "pinned-host all-reduce needs a multiple of 16 bytes up to ",
      max_size);
  host::RuntimeCheck(
      reinterpret_cast<uintptr_t>(inp.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
      "pinned-host all-reduce needs 16-byte aligned tensors");
  const Layout layout(ll_max, flag_max, max_size);
  char* hostp = reinterpret_cast<char*>(host_addr);
  char* device = reinterpret_cast<char*>(device_addr);
  auto* st = static_cast<State*>(state.data_ptr());
  auto* signals = reinterpret_cast<RankSignals*>(device);
  const auto* in = static_cast<const uint4*>(inp.data_ptr());
  auto* o = static_cast<uint4*>(out.data_ptr());
  const int r = static_cast<int>(rank);
  const cudaStream_t stream = host::LaunchKernel::resolve_device(inp.device());
  if (bytes <= static_cast<size_t>(ll_max)) {
    const size_t nlines = bytes / 8;
    const int blocks = static_cast<int>((nlines + kLLThreads - 1) / kLLThreads);
    host::LaunchKernel(blocks, kLLThreads, stream)(
        ll_kernel<T>,
        static_cast<const uint2*>(inp.data_ptr()),
        static_cast<uint2*>(out.data_ptr()),
        reinterpret_cast<uint4*>(device + layout.ll),
        2 * ll_max / 16,
        r,
        nlines,
        st);
  } else if (bytes <= static_cast<size_t>(flag_max)) {
    host::LaunchKernel(1, kThreads, stream)(
        flag_kernel<T>,
        in,
        o,
        signals,
        reinterpret_cast<uint4*>(device + layout.flag),
        flag_max / 16,
        r,
        bytes / 16,
        st);
  } else {
    cudaError_t e =
        cudaMemcpyAsync(hostp + layout.ce + r * max_size, inp.data_ptr(), bytes, cudaMemcpyDeviceToHost, stream);
    host::RuntimeCheck(e == cudaSuccess, "pinned-host all-reduce copy failed: ", cudaGetErrorString(e));
    const int blocks = bytes <= (128 << 10) ? 2 : 4;
    host::LaunchKernel(blocks, kThreads, stream)(
        ce_kernel<T>,
        in,
        o,
        signals,
        reinterpret_cast<const uint4*>(device + layout.ce + (r ^ 1) * max_size),
        r,
        bytes / 16,
        st);
  }
}

// ---- all-gather (two ranks, copy engines) ----------------------------------
//
// out[rank] = this rank's input, out[peer] = the peer's: the input goes to this
// rank's host slot by a device-to-host copy, a one-thread kernel publishes it and
// waits for the peer's, a host-to-device copy brings the peer slot in, and a
// second one-thread kernel acks and waits for the peer's ack before the next
// call may overwrite either slot. Pure data movement (bitwise).

struct GatherSignals {
  alignas(128) Seq ready;
  alignas(128) Seq ack;
};

__global__ void gather_ready_kernel(GatherSignals* signals, int rank, State* state) {
  const Seq seq = state->seq + 1;
  st_release(&signals[rank].ready, seq);
  wait_flag(&signals[rank ^ 1].ready, seq);
}

__global__ void gather_ack_kernel(GatherSignals* signals, int rank, State* state) {
  const Seq seq = state->seq + 1;
  st_release(&signals[rank].ack, seq);
  wait_flag(&signals[rank ^ 1].ack, seq);
  *reinterpret_cast<volatile Seq*>(&state->seq) = seq;
}

int64_t gather_buffer_size(int64_t max_size) {
  return static_cast<int64_t>(Layout::align(2 * sizeof(GatherSignals)) + 2 * Layout::align(max_size));
}

// out: [2 * numel] contiguous, rank-major; inp: [numel] contiguous.
void all_gather(
    tvm::ffi::TensorView inp,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView state,
    int64_t host_addr,
    int64_t device_addr,
    int64_t rank,
    int64_t max_size,
    int64_t nbytes) {
  host::RuntimeCheck(nbytes > 0 && nbytes <= max_size, "pinned-host all-gather: ", nbytes, " bytes > ", max_size);
  const size_t sig = Layout::align(2 * sizeof(GatherSignals));
  const size_t slot = Layout::align(max_size);
  char* hostp = reinterpret_cast<char*>(host_addr);
  auto* signals = reinterpret_cast<GatherSignals*>(device_addr);
  auto* st = static_cast<State*>(state.data_ptr());
  const int r = static_cast<int>(rank);
  char* o = static_cast<char*>(out.data_ptr());
  const cudaStream_t stream = host::LaunchKernel::resolve_device(inp.device());
  cudaError_t e = cudaMemcpyAsync(hostp + sig + r * slot, inp.data_ptr(), nbytes, cudaMemcpyDeviceToHost, stream);
  if (e == cudaSuccess) e = cudaMemcpyAsync(o + r * nbytes, inp.data_ptr(), nbytes, cudaMemcpyDeviceToDevice, stream);
  host::RuntimeCheck(e == cudaSuccess, "pinned-host all-gather copy failed: ", cudaGetErrorString(e));
  host::LaunchKernel(1, 1, stream)(gather_ready_kernel, signals, r, st);
  e = cudaMemcpyAsync(o + (r ^ 1) * nbytes, hostp + sig + (r ^ 1) * slot, nbytes, cudaMemcpyHostToDevice, stream);
  host::RuntimeCheck(e == cudaSuccess, "pinned-host all-gather copy failed: ", cudaGetErrorString(e));
  host::LaunchKernel(1, 1, stream)(gather_ack_kernel, signals, r, st);
}

// out = float(a) + float(b) rounded once, elementwise over 16-byte packs (the two
// halves of an all-gather output): a large two-rank all-reduce as all-gather + add.
template <typename T>
__global__ void __launch_bounds__(kThreads)
    sum2_kernel(const uint4* __restrict__ a, const uint4* __restrict__ b, uint4* __restrict__ out, size_t nvec) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < nvec; i += stride)
    out[i] = packed_sum<T>(a[i], b[i]);
}

// gathered: [2 * numel] rank-major; out = gathered[:numel] + gathered[numel:] in rank order 0 + 1
// (both ranks compute the same sum, as NCCL's two-rank reduction).
template <typename T>
void sum_halves(tvm::ffi::TensorView gathered, tvm::ffi::TensorView out) {
  const size_t bytes = static_cast<size_t>(out.numel()) * sizeof(T);
  host::RuntimeCheck(bytes % 16 == 0, "sum_halves needs a multiple of 16 bytes");
  const auto* g = static_cast<const uint4*>(gathered.data_ptr());
  const size_t nvec = bytes / 16;
  const cudaStream_t stream = host::LaunchKernel::resolve_device(out.device());
  const int blocks = static_cast<int>(std::min<size_t>((nvec + kThreads - 1) / kThreads, 1024));
  host::LaunchKernel(blocks, kThreads, stream)(sum2_kernel<T>, g, g + nvec, static_cast<uint4*>(out.data_ptr()), nvec);
}

}  // namespace sglang::pinned_host_ar
