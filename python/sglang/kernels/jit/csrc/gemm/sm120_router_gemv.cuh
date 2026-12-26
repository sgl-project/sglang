// SPDX-License-Identifier: Apache-2.0
// SM120 zero-splitK warp-GEMV for small-M MoE router gates (M <= 16, K = 2048, N = 256).
//
// Each CTA owns kRows consecutive expert rows across the full K with 256 threads
// (8 warps), summing in fixed warp order with FP32 accumulation and zero splitKreduce
// launches. One-to-one row independence for M <= 16; strictly disabled under
// batch-invariant mode (since M > 16 uses GEMM).

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang::sm120_router_gemv {

namespace {

using bf16 = __nv_bfloat16;
using namespace device;

constexpr uint32_t kThreads = 256;
constexpr uint32_t kWarps = kThreads / 32;  // 8
constexpr uint32_t kMaxM = 16;
constexpr uint32_t kRowsPerBlock = 4;
constexpr uint32_t kVec = 8;  // 16-byte BF16 vector load

template <uint32_t kTileM>
__global__ void __launch_bounds__(kThreads) router_nosplitk_gemv_kernel(
    bf16 const* __restrict__ x,
    bf16 const* __restrict__ w,
    bf16* __restrict__ out,
    uint32_t m,
    uint32_t k,
    uint32_t n) {
  __shared__ float s_red[kWarps][kRowsPerBlock][kTileM];

  uint32_t const tid = threadIdx.x;
  uint32_t const warp = tid >> 5;
  uint32_t const lane = tid & 31;
  uint32_t const row0 = blockIdx.x * kRowsPerBlock;

  float acc[kRowsPerBlock][kTileM];
#pragma unroll
  for (uint32_t r = 0; r < kRowsPerBlock; ++r) {
#pragma unroll
    for (uint32_t mi = 0; mi < kTileM; ++mi) {
      acc[r][mi] = 0.0f;
    }
  }

  uint32_t const n_vecs = k / kVec;
  for (uint32_t v = tid; v < n_vecs; v += kThreads) {
    uint32_t const col = v * kVec;
    float wf[kRowsPerBlock][kVec];
#pragma unroll
    for (uint32_t r = 0; r < kRowsPerBlock; ++r) {
      uint32_t const wr = min(row0 + r, n - 1);
      uint4 const wv = __ldcs(reinterpret_cast<uint4 const*>(w + static_cast<size_t>(wr) * k + col));
      bf16 const* wp = reinterpret_cast<bf16 const*>(&wv);
#pragma unroll
      for (uint32_t j = 0; j < kVec; ++j) {
        wf[r][j] = __bfloat162float(wp[j]);
      }
    }
#pragma unroll
    for (uint32_t mi = 0; mi < kTileM; ++mi) {
      uint32_t const xm = min(mi, m - 1);
      uint4 const xv = __ldg(reinterpret_cast<uint4 const*>(x + static_cast<size_t>(xm) * k + col));
      bf16 const* xp = reinterpret_cast<bf16 const*>(&xv);
      float xf[kVec];
#pragma unroll
      for (uint32_t j = 0; j < kVec; ++j) {
        xf[j] = __bfloat162float(xp[j]);
      }
#pragma unroll
      for (uint32_t r = 0; r < kRowsPerBlock; ++r) {
        float p = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < kVec; ++j) {
          p = fmaf(wf[r][j], xf[j], p);
        }
        acc[r][mi] += p;
      }
    }
  }

#pragma unroll
  for (uint32_t r = 0; r < kRowsPerBlock; ++r) {
#pragma unroll
    for (uint32_t mi = 0; mi < kTileM; ++mi) {
#pragma unroll
      for (uint32_t off = 16; off > 0; off >>= 1) {
        acc[r][mi] += __shfl_xor_sync(0xffffffffu, acc[r][mi], off);
      }
      if (lane == 0) {
        s_red[warp][r][mi] = acc[r][mi];
      }
    }
  }
  __syncthreads();

  if (tid < kRowsPerBlock * kTileM) {
    uint32_t const r = tid / kTileM;
    uint32_t const mi = tid % kTileM;
    uint32_t const n_idx = row0 + r;
    if (mi < m && n_idx < n) {
      float sum = 0.0f;
#pragma unroll
      for (uint32_t w_i = 0; w_i < kWarps; ++w_i) {
        sum = __fadd_rn(sum, s_red[w_i][r][mi]);
      }
      out[static_cast<size_t>(mi) * n + n_idx] = __float2bfloat16_rn(sum);
    }
  }
}

}  // namespace

inline void router_gemv(
    tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView out) {
  using host::SymbolicDevice;
  using host::SymbolicSize;
  using host::TensorMatcher;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto M = SymbolicSize{"M"};
  auto K = SymbolicSize{"K"};
  auto N = SymbolicSize{"N"};
  TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x);
  TensorMatcher({N, K}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(w);
  TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device).verify(out);

  uint32_t const m = static_cast<uint32_t>(M.unwrap());
  uint32_t const k = static_cast<uint32_t>(K.unwrap());
  uint32_t const n = static_cast<uint32_t>(N.unwrap());
  host::RuntimeCheck(m >= 1 && m <= kMaxM, "sm120_router_gemv: M must be in 1..16");
  host::RuntimeCheck(k % (kThreads * kVec) == 0, "sm120_router_gemv: K must be a multiple of 2048");
  host::RuntimeCheck(n % kRowsPerBlock == 0, "sm120_router_gemv: N must be a multiple of 4");

  uint32_t const blocks = n / kRowsPerBlock;
  if (m <= 4) {
    host::LaunchKernel(blocks, kThreads, device.unwrap())(
        router_nosplitk_gemv_kernel<4>,
        static_cast<bf16 const*>(x.data_ptr()),
        static_cast<bf16 const*>(w.data_ptr()),
        static_cast<bf16*>(out.data_ptr()),
        m,
        k,
        n);
  } else if (m <= 8) {
    host::LaunchKernel(blocks, kThreads, device.unwrap())(
        router_nosplitk_gemv_kernel<8>,
        static_cast<bf16 const*>(x.data_ptr()),
        static_cast<bf16 const*>(w.data_ptr()),
        static_cast<bf16*>(out.data_ptr()),
        m,
        k,
        n);
  } else {
    host::LaunchKernel(blocks, kThreads, device.unwrap())(
        router_nosplitk_gemv_kernel<16>,
        static_cast<bf16 const*>(x.data_ptr()),
        static_cast<bf16 const*>(w.data_ptr()),
        static_cast<bf16*>(out.data_ptr()),
        m,
        k,
        n);
  }
}

}  // namespace sglang::sm120_router_gemv
