// Gathers, for the rows one rank owns, the eight ranks' [rows, N / 8] BF16 slices into
// one [rows, N] matrix by reading every peer's symmetric buffer through its unicast
// address (`table`, one pointer per rank). Used by Muse Spark's narrow attention
// exchange. Two McBarrier arrivals per launch on the caller's own symmetric semaphores:
// the first orders the copy after every rank's producer, the second holds the peers'
// buffers until every rank has read them.
#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/tma_utils.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/distributed/communicator.cuh>

#include <tvm/ffi/container/tensor.h>
namespace sglang {

struct OwnedRowGatherParams {
  device::distributed::Semaphore* sem_local;
  device::distributed::Semaphore* sem_mc;
  void* const* inputs;
  bf16_t* output;
  u32 rows;
};

template <u32 N, u32 World>
__global__ __launch_bounds__(256) void owned_row_gather_kernel(const __grid_constant__ OwnedRowGatherParams p) {
  using namespace device;
  const u32 Local = N / World;
  PDLWaitPrimary<true>();
  const auto barrier = distributed::McBarrier(p.sem_local, p.sem_mc, World);
  barrier.arrive_relaxed();
  __syncthreads();
  for (u32 v = blockIdx.x * 256 + threadIdx.x; v < p.rows * (N / 8); v += gridDim.x * 256) {
    const u32 row = v / (N / 8), column = v % (N / 8), peer = column / (Local / 8),
              source = row * (Local / 8) + column % (Local / 8);
    uint4 raw;
    ptx::ld_relaxed_16B(raw, p.inputs[peer], source);
    *((uint4*)(p.output + v * 8)) = raw;
  }
  PDLTriggerSecondary<true>();
  __syncthreads();
  barrier.arrive_relaxed();
}

template <u32 N, u32 World>
struct OwnedRowGather {
  static void run(TensorView table, TensorView output, TensorView semaphores, i64 semaphore_mc, i64 num_blocks) {
    using namespace host;
    auto M = SymbolicSize{"m"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    SGL_CHECK_TENSOR(bf16_t, output, device, M, N);
    SGL_CHECK_TENSOR(uint64_t, table, device, World);
    RuntimeCheck(semaphore_mc != 0 && num_blocks > 0, "the gather needs multicast semaphores");
    RuntimeCheck(
        semaphores.numel() >= num_blocks * i64(sizeof(device::distributed::Semaphore)), "semaphore block too small");
    OwnedRowGatherParams p{
        static_cast<device::distributed::Semaphore*>(semaphores.data_ptr()),
        reinterpret_cast<device::distributed::Semaphore*>(semaphore_mc),
        static_cast<void* const*>(table.data_ptr()),
        static_cast<bf16_t*>(output.data_ptr()),
        u32(M.unwrap())};
    LaunchKernel(num_blocks, 256, device.unwrap()).enable_pdl(true)(owned_row_gather_kernel<N, World>, p);
  }
};
}  // namespace sglang
