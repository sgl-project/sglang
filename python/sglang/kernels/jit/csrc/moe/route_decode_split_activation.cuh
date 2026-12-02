#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <cmath>
#include <cuda_bf16.h>
namespace sglang::decode_split_activation {
struct Params {
  const void* input;
  void* out;
  const int *sorted, *counts;
  uint32_t hidden, bm;
};
// Apply activation to the selected routed expert rows.
template <bool Large>
__global__ void activate(const __grid_constant__ Params params) {
  using namespace device;
  PDLTriggerSecondary<true>();
  using vec_t = AlignedVector<nv_bfloat16, 8>;
  const uint32_t nv = params.hidden / 8, total = params.counts[0];
  const bool dense = (params.counts[1] & 65536) != 0;
  for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < total * nv; tid += gridDim.x * blockDim.x) {
    const uint32_t sorted_row = tid / nv, valid = params.counts[2 + sorted_row / params.bm];
    if (sorted_row % params.bm >= valid || (dense || valid > 16) != Large) continue;
    const uint32_t token = params.sorted[sorted_row], offset = tid % nv;
    PDLWaitPrimary<true>();
    const auto gate = device::load_as<vec_t>(params.input, token * (2 * nv) + offset);
    const auto up = device::load_as<vec_t>(params.input, token * (2 * nv) + offset + nv);
    vec_t result;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float gf = __bfloat162float(gate[i]), uf = __bfloat162float(up[i]);
      result[i] = __float2bfloat16_rn((gf / (1.0f + expf(-gf))) * uf);
    }
    device::store_as<vec_t>(params.out, result, token * nv + offset);
  }
}
void run_split_activation(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView sorted,
    tvm::ffi::TensorView counts,
    int bm,
    int max_blocks,
    bool large) {
  Params params{
      input.data_ptr(),
      out.data_ptr(),
      static_cast<const int*>(sorted.data_ptr()),
      static_cast<const int*>(counts.data_ptr()),
      static_cast<uint32_t>(out.size(1)),
      static_cast<uint32_t>(bm)};
  host::RuntimeCheck(out.size(1) % 256 == 0, "activation vector rows must span whole warps");
  auto stream = host::LaunchKernel::resolve_device(input.device());
  if (large)
    host::LaunchKernel(max_blocks, 1024, stream).enable_pdl(true)(activate<true>, params);
  else
    host::LaunchKernel(max_blocks, 1024, stream).enable_pdl(true)(activate<false>, params);
}
int overlap_activation_blocks(int device, int reserve_threads, int reserve_registers) {
  cudaFuncAttributes attr, small;
  cudaFuncGetAttributes(&attr, activate<true>);
  cudaFuncGetAttributes(&small, activate<false>);
  if (small.numRegs > attr.numRegs) attr.numRegs = small.numRegs;
  int regs = 0, threads = 0, blocks = 0, sms = 0;
  cudaDeviceGetAttribute(&regs, cudaDevAttrMaxRegistersPerMultiprocessor, device);
  cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerMultiProcessor, device);
  cudaDeviceGetAttribute(&blocks, cudaDevAttrMaxBlocksPerMultiprocessor, device);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  int available = (regs - reserve_registers) / (attr.numRegs * 1024);
  if (available > (threads - reserve_threads) / 1024) available = (threads - reserve_threads) / 1024;
  if (available > blocks - 1) available = blocks - 1;
  return available > 0 ? available * sms : 0;
}
}  // namespace sglang::decode_split_activation
