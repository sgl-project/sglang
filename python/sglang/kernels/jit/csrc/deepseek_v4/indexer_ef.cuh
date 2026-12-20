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

// The inverse, as indexer_ef::decode computes it on the host. One thread per
// bitmap word: its marks follow those of the words before it.
__global__ void unpack_indexer_ef_kernel(const uint32_t* packed, int32_t* rows) {
  __shared__ uint32_t marks[48];
  const auto t = threadIdx.x;
  packed += size_t(blockIdx.x) * 176;
  rows += size_t(blockIdx.x) * 512;
  const auto word = packed[128 + t];
  marks[t] = __popc(word);
  __syncthreads();

  unsigned i = 0;
  for (unsigned w = 0; w < t; ++w)
    i += marks[w];
  const auto* low = reinterpret_cast<const uint8_t*>(packed);
  // The host rejects a row without exactly 512 marks before it is sent here;
  // the bound only keeps such a row from writing past its own.
  for (auto mask = word; mask && i < 512; mask &= mask - 1, ++i) {
    const int high = static_cast<int>(t * 32 + __ffs(mask) - 1 - i);
    rows[i] = high == 1024 ? -1 : (high << 8) | low[i];
  }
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

inline void unpack_indexer_ef(tvm::ffi::TensorView packed, tvm::ffi::TensorView rows) {
  using namespace host;
  SymbolicSize count{"rows"};
  SymbolicDevice device;
  device.set_options<kDLGPU>();
  TensorMatcher({count, 176}).with_dtype<int32_t>().with_device(device).verify(packed);
  TensorMatcher({count, 512}).with_dtype<int32_t>().with_device(device).verify(rows);
  const auto n = count.unwrap();
  RuntimeCheck(n <= INT32_MAX, "Too many indexer rows");
  if (n == 0) return;
  LaunchKernel(dim3(static_cast<unsigned>(n)), 48, device.unwrap(), 0)(
      unpack_indexer_ef_kernel,
      static_cast<const uint32_t*>(packed.data_ptr()),
      static_cast<int32_t*>(rows.data_ptr()));
}

}  // namespace sglang
