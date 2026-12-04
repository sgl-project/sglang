// SPDX-License-Identifier: Apache-2.0
// Pinned-host all-reduce for two GPUs on one node without peer access.
//
// Small-message path of vllm-project/vllm#69979 (flag protocol); only the
// launch glue is rewritten for tvm-ffi.
//
// Both processes map one host shared-memory segment as mapped pinned memory and
// exchange their inputs through it inside a single kernel, with no host
// synchronization, so calls can be captured in CUDA graphs. Each rank writes
// its input to its slot, makes it visible with a system fence, raises its flag
// to the call's sequence number, waits for the peer's flag and adds the peer's
// slot to its own input.
//
// The sequence number is 64-bit and never wraps. Slots alternate by its parity:
// a rank reaches call s + 2 only after the peer published s + 1, which the peer
// does only after every read of the parity-s slot.
//
// Both ranks compute float(mine) + float(peer) rounded once, so results are
// identical on both ranks and match NCCL's two-rank sum bit for bit.

#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace sglang::pinned_host_ar {

#define PH_DINLINE __device__ __forceinline__

using Seq = unsigned long long;
constexpr int kThreads = 512;

struct RankSignals {
  alignas(128) Seq flag;
};

// Offsets into the shared host buffer:
//   signals  RankSignals[rank]
//   data     [parity][rank] slots of max_size bytes
struct Layout {
  size_t data, total;
  static constexpr size_t align(size_t n) {
    return (n + 4095) & ~size_t{4095};
  }
  explicit Layout(size_t max_size) : data(align(2 * sizeof(RankSignals))), total(data + align(2 * 2 * max_size)) {}
};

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

// Elementwise sum of two 32-bit words of packed T in fp32, rounded once.
template <typename T>
PH_DINLINE uint32_t packed_sum(uint32_t a, uint32_t b);

template <>
PH_DINLINE uint32_t packed_sum<float>(uint32_t a, uint32_t b) {
  return __float_as_uint(__uint_as_float(a) + __uint_as_float(b));
}

template <>
PH_DINLINE uint32_t packed_sum<__nv_bfloat16>(uint32_t a, uint32_t b) {
  const float2 x = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&a));
  const float2 y = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&b));
  __nv_bfloat162 r = __floats2bfloat162_rn(x.x + y.x, x.y + y.y);
  return *reinterpret_cast<uint32_t*>(&r);
}

template <>
PH_DINLINE uint32_t packed_sum<half>(uint32_t a, uint32_t b) {
  const float2 x = __half22float2(*reinterpret_cast<half2*>(&a));
  const float2 y = __half22float2(*reinterpret_cast<half2*>(&b));
  half2 r = __floats2half2_rn(x.x + y.x, x.y + y.y);
  return *reinterpret_cast<uint32_t*>(&r);
}

template <typename T>
PH_DINLINE uint4 packed_sum(uint4 a, uint4 b) {
  return make_uint4(packed_sum<T>(a.x, b.x), packed_sum<T>(a.y, b.y), packed_sum<T>(a.z, b.z), packed_sum<T>(a.w, b.w));
}

// One block. `last_seq` (device memory, zero-initialised) holds the last
// finished call's sequence number for the next kernel on the stream.
template <typename T>
__global__ void __launch_bounds__(kThreads) all_reduce_kernel(
    const uint4* __restrict__ input,
    uint4* __restrict__ output,
    RankSignals* signals,
    uint4* data,
    size_t slot_vecs,
    int rank,
    size_t nvec,
    Seq* last_seq) {
  __shared__ Seq seq_shared;
  if (threadIdx.x == 0) seq_shared = *last_seq + 1;
  __syncthreads();
  const Seq seq = seq_shared;
  const int parity = seq & 1;
  uint4* mine = data + (parity * 2 + rank) * slot_vecs;
  const uint4* peer = data + (parity * 2 + (rank ^ 1)) * slot_vecs;

  for (size_t i = threadIdx.x; i < nvec; i += blockDim.x)
    mine[i] = input[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    st_release(&signals[rank].flag, seq);
    // The peer may already be one call ahead, so wait for >= seq.
    while (ld_acquire(&signals[rank ^ 1].flag) < seq)
      ;
  }
  __syncthreads();
  for (size_t i = threadIdx.x; i < nvec; i += blockDim.x)
    output[i] = packed_sum<T>(input[i], ld_volatile_v4(peer + i));
  __syncthreads();
  if (threadIdx.x == 0) *reinterpret_cast<volatile Seq*>(last_seq) = seq;
}

// ---- host side -------------------------------------------------------------

int64_t buffer_size(int64_t max_size) {
  return static_cast<int64_t>(Layout(max_size).total);
}

// Registers `bytes` of shared host memory at `host_addr` (page aligned, zero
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

// out = inp (this rank) + inp (peer). `state` is a zero-initialised int64
// device tensor owned by the caller; all calls on it must be ordered on one
// stream (eager calls and captured graphs on the model stream are).
template <typename T>
void all_reduce(
    tvm::ffi::TensorView inp,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView state,
    int64_t device_addr,
    int64_t rank,
    int64_t max_size) {
  const size_t bytes = static_cast<size_t>(inp.numel()) * sizeof(T);
  host::RuntimeCheck(
      bytes > 0 && bytes % 16 == 0 && bytes <= static_cast<size_t>(max_size),
      "pinned-host all-reduce needs a multiple of 16 bytes up to ",
      max_size);
  host::RuntimeCheck(
      reinterpret_cast<uintptr_t>(inp.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
      "pinned-host all-reduce needs 16-byte aligned tensors");
  char* device = reinterpret_cast<char*>(device_addr);
  host::LaunchKernel(1, kThreads, host::LaunchKernel::resolve_device(inp.device()))(
      all_reduce_kernel<T>,
      static_cast<const uint4*>(inp.data_ptr()),
      static_cast<uint4*>(out.data_ptr()),
      reinterpret_cast<RankSignals*>(device),
      reinterpret_cast<uint4*>(device + Layout(max_size).data),
      static_cast<size_t>(max_size) / 16,
      static_cast<int>(rank),
      bytes / 16,
      static_cast<Seq*>(state.data_ptr()));
}

}  // namespace sglang::pinned_host_ar
