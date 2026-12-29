#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cstdint>

namespace sglang {

namespace device::mxfp8_cp_meta {

template <bool kUsePDL>
__global__ void __launch_bounds__(256) pack_cp_mxfp8_meta_kernel(
    const uint32_t* __restrict__ sf_lin,
    const uint32_t* __restrict__ tw,
    const uint32_t* __restrict__ ti,
    const uint32_t* __restrict__ pk,
    uint32_t* __restrict__ out,
    const uint64_t num_rows,
    const uint32_t sf_words,
    const uint32_t tw_words,
    const uint32_t ti_words,
    const uint32_t pk_words) {
  const uint32_t row_words = sf_words + tw_words + ti_words + pk_words;
  const uint64_t total_words = num_rows * static_cast<uint64_t>(row_words);
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  PDLWaitPrimary<kUsePDL>();
  if (idx < total_words) {
    const uint64_t row = idx / row_words;
    const uint32_t w = static_cast<uint32_t>(idx - row * row_words);
    uint32_t val;
    if (w < sf_words) {
      val = sf_lin[row * sf_words + w];
    } else if (w < sf_words + tw_words) {
      val = tw[row * tw_words + (w - sf_words)];
    } else if (w < sf_words + tw_words + ti_words) {
      val = ti[row * ti_words + (w - sf_words - tw_words)];
    } else {
      val = pk[row * pk_words + (w - sf_words - tw_words - ti_words)];
    }
    out[idx] = val;
  }
  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
__global__ void __launch_bounds__(256) unpack_cp_mxfp8_meta_swizzle_kernel(
    const uint32_t* __restrict__ packed,
    uint32_t* __restrict__ sf_lin,
    uint4* __restrict__ sf_swz_u128,
    uint32_t* __restrict__ tw,
    uint32_t* __restrict__ ti,
    uint32_t* __restrict__ pk,
    const uint32_t sf_words,
    const uint32_t tw_words,
    const uint32_t ti_words,
    const uint32_t pk_words) {
  __shared__ alignas(16) uint32_t s_sf[128];

  const uint32_t cb = blockIdx.x;
  const uint64_t row_tile = blockIdx.y;
  const uint64_t row_base = row_tile * 128ull;
  const uint32_t aux_words = tw_words + ti_words + pk_words;
  const uint32_t row_words = sf_words + aux_words;

  PDLWaitPrimary<kUsePDL>();

  if (cb < sf_words) {
    if (threadIdx.x < 128u) {
      const uint32_t r = threadIdx.x;
      const uint64_t row = row_base + r;
      const uint32_t word = packed[row * row_words + cb];
      sf_lin[row * sf_words + cb] = word;
      s_sf[((r & 31u) << 2) + (r >> 5)] = word;
    }
    __syncthreads();
    if (threadIdx.x < 32u) {
      const uint64_t tile = row_tile * sf_words + cb;
      sf_swz_u128[tile * 32ull + threadIdx.x] = reinterpret_cast<const uint4*>(s_sf)[threadIdx.x];
    }
  } else {
    const uint32_t total_aux = 128u * aux_words;
    for (uint32_t idx = threadIdx.x; idx < total_aux; idx += 256u) {
      const uint32_t r = idx / aux_words;
      const uint32_t w = idx - r * aux_words;
      const uint64_t row = row_base + r;
      const uint32_t val = packed[row * row_words + sf_words + w];
      if (w < tw_words) {
        tw[row * tw_words + w] = val;
      } else if (w < tw_words + ti_words) {
        ti[row * ti_words + (w - tw_words)] = val;
      } else {
        pk[row * pk_words + (w - tw_words - ti_words)] = val;
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

}  // namespace device::mxfp8_cp_meta

template <bool kUsePDL>
void pack_cp_mxfp8_meta(
    tvm::ffi::TensorView sf_lin,
    tvm::ffi::TensorView tw,
    tvm::ffi::TensorView ti,
    tvm::ffi::Optional<tvm::ffi::TensorView> pk,
    tvm::ffi::TensorView out) {
  using namespace host;
  using namespace device::mxfp8_cp_meta;

  auto M = SymbolicSize{"num_rows"};
  auto SfB = SymbolicSize{"sf_bytes"};
  auto TwB = SymbolicSize{"tw_bytes"};
  auto TiB = SymbolicSize{"ti_bytes"};
  auto OutB = SymbolicSize{"out_bytes"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();

  TensorMatcher({M, SfB}).with_dtype<uint8_t>().with_device(device).ensure_alignment(4).verify(sf_lin);
  TensorMatcher({M, TwB}).with_dtype<uint8_t>().with_device(device).ensure_alignment(4).verify(tw);
  TensorMatcher({M, TiB}).with_dtype<uint8_t>().with_device(device).ensure_alignment(4).verify(ti);
  TensorMatcher({M, OutB}).with_dtype<uint8_t>().with_device(device).ensure_alignment(4).verify(out);

  const uint64_t num_rows = static_cast<uint64_t>(M.unwrap());
  const uint64_t sf_bytes = static_cast<uint64_t>(SfB.unwrap());
  const uint64_t tw_bytes = static_cast<uint64_t>(TwB.unwrap());
  const uint64_t ti_bytes = static_cast<uint64_t>(TiB.unwrap());
  uint64_t pk_bytes = 0;
  const uint32_t* pk_ptr = nullptr;
  if (pk.has_value()) {
    auto PkB = SymbolicSize{"pk_bytes"};
    TensorMatcher({M, PkB}).with_dtype<uint8_t>().with_device(device).ensure_alignment(4).verify(pk.value());
    pk_bytes = static_cast<uint64_t>(PkB.unwrap());
    pk_ptr = static_cast<const uint32_t*>(pk.value().data_ptr());
  }
  CHECK_HOST(sf_bytes > 0 && tw_bytes > 0 && ti_bytes > 0);
  if (pk.has_value()) {
    CHECK_HOST(pk_bytes > 0);
  }
  CHECK_HOST(sf_bytes % 4 == 0 && tw_bytes % 4 == 0 && ti_bytes % 4 == 0 && pk_bytes % 4 == 0);
  CHECK_HOST(static_cast<uint64_t>(OutB.unwrap()) == sf_bytes + tw_bytes + ti_bytes + pk_bytes);
  if (num_rows == 0) return;

  const uint32_t sf_words = static_cast<uint32_t>(sf_bytes / 4);
  const uint32_t tw_words = static_cast<uint32_t>(tw_bytes / 4);
  const uint32_t ti_words = static_cast<uint32_t>(ti_bytes / 4);
  const uint32_t pk_words = static_cast<uint32_t>(pk_bytes / 4);
  const uint64_t row_words_u64 = static_cast<uint64_t>(sf_words) + tw_words + ti_words + pk_words;
  CHECK_HOST(row_words_u64 <= 0xFFFFFFFFull);
  const uint64_t total_words = num_rows * row_words_u64;
  const uint64_t grid_u64 = (total_words + 255ull) / 256ull;
  CHECK_HOST(grid_u64 <= 0x7FFFFFFFull) << "pack grid exceeds CUDA gridDim.x limit: " << grid_u64;
  const uint32_t grid = static_cast<uint32_t>(grid_u64);
  LaunchKernel(grid, 256u, device.unwrap())
      .enable_pdl(kUsePDL)(
          pack_cp_mxfp8_meta_kernel<kUsePDL>,
          static_cast<const uint32_t*>(sf_lin.data_ptr()),
          static_cast<const uint32_t*>(tw.data_ptr()),
          static_cast<const uint32_t*>(ti.data_ptr()),
          pk_ptr,
          static_cast<uint32_t*>(out.data_ptr()),
          num_rows,
          sf_words,
          tw_words,
          ti_words,
          pk_words);
}

template <bool kUsePDL>
void unpack_cp_mxfp8_meta_swizzle(
    tvm::ffi::TensorView packed,
    tvm::ffi::TensorView sf_lin,
    tvm::ffi::TensorView sf_swz,
    tvm::ffi::TensorView tw,
    tvm::ffi::TensorView ti,
    tvm::ffi::Optional<tvm::ffi::TensorView> pk) {
  using namespace host;
  using namespace device::mxfp8_cp_meta;

  auto M = SymbolicSize{"num_rows"};
  auto InB = SymbolicSize{"in_bytes"};
  auto SfB = SymbolicSize{"sf_bytes"};
  auto SwzB = SymbolicSize{"swz_bytes"};
  auto TwB = SymbolicSize{"tw_bytes"};
  auto TiB = SymbolicSize{"ti_bytes"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();

  TensorMatcher({M, InB}).with_dtype<uint8_t>().with_device(device).ensure_alignment(4).verify(packed);
  TensorMatcher({M, SfB}).with_dtype<uint8_t>().with_device(device).ensure_alignment(4).verify(sf_lin);
  TensorMatcher({SwzB}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(sf_swz);
  TensorMatcher({M, TwB}).with_dtype<uint8_t>().with_device(device).ensure_alignment(4).verify(tw);
  TensorMatcher({M, TiB}).with_dtype<uint8_t>().with_device(device).ensure_alignment(4).verify(ti);

  const uint64_t num_rows = static_cast<uint64_t>(M.unwrap());
  const uint64_t sf_bytes = static_cast<uint64_t>(SfB.unwrap());
  const uint64_t tw_bytes = static_cast<uint64_t>(TwB.unwrap());
  const uint64_t ti_bytes = static_cast<uint64_t>(TiB.unwrap());
  uint64_t pk_bytes = 0;
  uint32_t* pk_ptr = nullptr;
  if (pk.has_value()) {
    auto PkB = SymbolicSize{"pk_bytes"};
    TensorMatcher({M, PkB}).with_dtype<uint8_t>().with_device(device).ensure_alignment(4).verify(pk.value());
    pk_bytes = static_cast<uint64_t>(PkB.unwrap());
    pk_ptr = static_cast<uint32_t*>(pk.value().data_ptr());
  }
  CHECK_HOST(num_rows % 128 == 0) << "num_rows must be a multiple of 128, got " << num_rows;
  CHECK_HOST(sf_bytes > 0 && tw_bytes > 0 && ti_bytes > 0);
  if (pk.has_value()) {
    CHECK_HOST(pk_bytes > 0);
  }
  CHECK_HOST(sf_bytes % 4 == 0 && tw_bytes % 4 == 0 && ti_bytes % 4 == 0 && pk_bytes % 4 == 0);
  CHECK_HOST(static_cast<uint64_t>(InB.unwrap()) == sf_bytes + tw_bytes + ti_bytes + pk_bytes);
  CHECK_HOST(static_cast<uint64_t>(SwzB.unwrap()) == num_rows * sf_bytes);
  if (num_rows == 0) return;

  const uint32_t sf_words = static_cast<uint32_t>(sf_bytes / 4);
  const uint32_t tw_words = static_cast<uint32_t>(tw_bytes / 4);
  const uint32_t ti_words = static_cast<uint32_t>(ti_bytes / 4);
  const uint32_t pk_words = static_cast<uint32_t>(pk_bytes / 4);
  const uint64_t aux_words_u64 = static_cast<uint64_t>(tw_words) + ti_words + pk_words;
  CHECK_HOST(128ull * aux_words_u64 <= 0xFFFFFF00ull);
  CHECK_HOST(static_cast<uint64_t>(sf_words) + aux_words_u64 <= 0xFFFFFFFFull);
  CHECK_HOST(static_cast<uint64_t>(sf_words) + 1ull <= 0x7FFFFFFFull);
  const uint64_t num_row_tiles_u64 = num_rows / 128ull;
  CHECK_HOST(num_row_tiles_u64 <= 65535ull) << "num_row_tiles exceeds CUDA gridDim.y limit: " << num_row_tiles_u64;
  const uint32_t num_row_tiles = static_cast<uint32_t>(num_row_tiles_u64);
  LaunchKernel(dim3{sf_words + 1u, num_row_tiles}, 256u, device.unwrap())
      .enable_pdl(kUsePDL)(
          unpack_cp_mxfp8_meta_swizzle_kernel<kUsePDL>,
          static_cast<const uint32_t*>(packed.data_ptr()),
          static_cast<uint32_t*>(sf_lin.data_ptr()),
          static_cast<uint4*>(sf_swz.data_ptr()),
          static_cast<uint32_t*>(tw.data_ptr()),
          static_cast<uint32_t*>(ti.data_ptr()),
          pk_ptr,
          sf_words,
          tw_words,
          ti_words,
          pk_words);
}

}  // namespace sglang
