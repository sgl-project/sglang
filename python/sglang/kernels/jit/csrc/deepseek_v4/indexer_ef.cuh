#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

// 512 low bytes plus 1536 bits: mark high(x[i]) + i. Sorted rows
// make positions strictly increasing even for repeated padding.
__global__ void pack_indexer_ef_kernel(const uint32_t* keys, uint32_t* packed) {
  __shared__ uint32_t bits[48];
  const auto t = threadIdx.x;
  keys += size_t(blockIdx.x) * 512;
  packed += size_t(blockIdx.x) * 176;
  if (t < 48) bits[t] = 0;
  __syncthreads();

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const unsigned i = 128 * j + t;
    // Undo the sign-bit flip used for unsigned sort. Negative inputs
    // are padding; reserve high=1024 for them, including an all-pad row.
    const unsigned x = keys[i] ^ 0x80000000u;
    const bool pad = x >= 0x80000000u;
    reinterpret_cast<uint8_t*>(packed)[i] = pad ? 0 : static_cast<uint8_t>(x);
    // Omit the marker on overflow. CPU readback rejects short rows instead
    // of silently aliasing a valid position or synchronizing the GPU here.
    if (pad || x < 262144) {
      const unsigned pos = (pad ? 1024u : x >> 8) + i;
      atomicOr(&bits[pos >> 5], 1u << (pos & 31));
    }
  }
  __syncthreads();
  if (t < 48) packed[128 + t] = bits[t];
}

inline void pack_indexer_ef(tvm::ffi::TensorView keys, tvm::ffi::TensorView packed) {
  using namespace host;
  SymbolicSize rows{"rows"};
  SymbolicDevice device;
  device.set_options<kDLGPU>();
  TensorMatcher({rows, 512}).with_dtype<int32_t>().with_device(device).verify(keys);
  TensorMatcher({rows, 176}).with_dtype<int32_t>().with_device(device).verify(packed);
  const auto n = rows.unwrap();
  RuntimeCheck(n <= INT32_MAX, "Too many indexer rows");
  if (n == 0) return;
  LaunchKernel(dim3(static_cast<unsigned>(n)), 128, device.unwrap(), 0)(
      pack_indexer_ef_kernel, static_cast<const uint32_t*>(keys.data_ptr()), static_cast<uint32_t*>(packed.data_ptr()));
}

}  // namespace sglang
