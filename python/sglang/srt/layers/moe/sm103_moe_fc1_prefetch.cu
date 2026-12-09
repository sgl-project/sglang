// SPDX-License-Identifier: Apache-2.0
//
// sm103_moe_fc1_prefetch.cu: Paced side-stream L2 prefetch of FlashInfer CuteDSL SwapAB FC1
// first-wave NVFP4 weight + block-scale tiles overlapped with MoE A2A dispatch.
//
// Bit-exact by construction:
//   - Only issues `cp.async.bulk.prefetch.L2.global` (pure L2 cache hint; writes zero memory).
//   - Never modifies weights, scales, routing metadata, or activations.
//   - Preserves lossless BF16 MoE combine and pure-BF16 draft layers.
//
// Work order (matches SGLANG_SM103_MOE_WS_FC1=clc+mmaj m-tile-major unit schedule):
//   For m_tile m in [m_first, m_first + m_tiles), for local expert e in [0, E):
//     1. Weight tile (e, m): 128 rows x (H / 2) bytes contiguous in w1 [E, 2I, H/2]
//     2. Scale  tile (e, m): 128 rows x (H / 16) bytes contiguous in 128x4-swizzled w1_sf [E, 2I, H/16]
//   Whole tiles are assigned round-robin across `ctas` small 1-warp CTAs (default 16 CTAs).
//   Thread 0 of each CTA issues `chunk`-byte (default 16 KB) bulk prefetches in address order,
//   paced via clock64() at `cyc` cycles/chunk (default ~2.0 TB/s aggregate across 16 CTAs),
//   and exits immediately once `globaltimer` exceeds `budget_ns` (default 11 us) so CTAs vacate
//   their SMs before FC1 launches.

#include <cuda_runtime.h>

#include <cstdint>

#include "tvm_ffi_utils.h"

using tvm::ffi::TensorView;

namespace sm103_moe_fc1_prefetch {

__device__ __forceinline__ unsigned long long read_globaltimer_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__global__ void __launch_bounds__(32, 1)
    prefetch_l2_kernel(const uint8_t* __restrict__ w,
                       const uint8_t* __restrict__ sf,
                       long long w_es,
                       long long sf_es,
                       long long w_tb,
                       long long sf_tb,
                       int n_exp,
                       int m_first,
                       int m_tiles,
                       int chunk,
                       long long cyc,
                       long long budget_ns) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if (threadIdx.x != 0) return;
  // Whole tiles per CTA in m-tile-major order:
  //   tile = (m - m_first) * n_exp + e
  // Each CTA stays inside one contiguous weight run then one contiguous scale run at a time
  // to avoid TMA TLB thrashing across expert strides.
  const int cw = static_cast<int>(w_tb / chunk);
  const int cs = static_cast<int>(sf_tb / chunk);
  const int total_chunks = cw + cs;
  const int tiles = m_tiles * n_exp;
  const unsigned long long t0 = read_globaltimer_ns();
  const long long c0 = clock64();
  long long issued = 0;

  for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    const int mt = tile / n_exp;
    const int e = tile - mt * n_exp;
    const long long m = static_cast<long long>(m_first + mt);
    const uint8_t* const pw = w + static_cast<long long>(e) * w_es + m * w_tb;
    const uint8_t* const ps = sf + static_cast<long long>(e) * sf_es + m * sf_tb;

    for (int c = 0; c < total_chunks; ++c, ++issued) {
      if (cyc > 0) {
        const long long target = c0 + issued * cyc;
        while (clock64() < target) {
        }
      }
      if (budget_ns > 0 && (issued & 3LL) == 0 &&
          static_cast<long long>(read_globaltimer_ns() - t0) > budget_ns) {
        return;
      }
      const uint8_t* p =
          (c < cw) ? (pw + static_cast<long long>(c) * chunk)
                   : (ps + static_cast<long long>(c - cw) * chunk);
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                   :
                   : "l"(p), "r"(chunk)
                   : "memory");
    }
  }
#endif
}

}  // namespace sm103_moe_fc1_prefetch

// w1:    [E, rows, row_bytes]    1-byte contiguous NVFP4 codes (rows = 2 * I, row_bytes = H / 2)
// w1_sf: [E, rows, sf_row_bytes] 1-byte contiguous view of 128x4-swizzled block scales
//                                (128-row m-tile is a contiguous run of 128 * sf_row_bytes bytes;
//                                 identical physical layout to FlashInfer 6D MMA scale storage)
// Prefetches m-tiles [m_first, m_first + m_tiles) across all E local experts using `ctas` CTAs,
// `chunk` bytes per cp.async.bulk.prefetch.L2.global, `cyc` SM cycles pacing per chunk per CTA
// (0 = unpaced), and `budget_ns` globaltimer issue window (0 = unbounded).
void sm103_moe_fc1_prefetch_launch(TensorView w1,
                                   TensorView w1_sf,
                                   int64_t m_first,
                                   int64_t m_tiles,
                                   int64_t ctas,
                                   int64_t chunk,
                                   int64_t cyc,
                                   int64_t budget_ns) {
  TVM_FFI_ICHECK(w1.ndim() == 3 && w1_sf.ndim() == 3)
      << "sm103_moe_fc1_prefetch: w1 / w1_sf must be 3D [E, rows, bytes]";
  TVM_FFI_ICHECK(get_element_size(w1) == 1 && get_element_size(w1_sf) == 1)
      << "sm103_moe_fc1_prefetch: w1 / w1_sf must have 1-byte elements";

  const int64_t E = w1.size(0);
  const int64_t rows = w1.size(1);
  const int64_t row_b = w1.size(2);
  const int64_t sf_row_b = w1_sf.size(2);

  TVM_FFI_ICHECK(w1_sf.size(0) == E && w1_sf.size(1) == rows)
      << "sm103_moe_fc1_prefetch: w1_sf shape mismatch vs w1";
  TVM_FFI_ICHECK(w1.stride(2) == 1 && w1.stride(1) == row_b && w1.stride(0) == rows * row_b)
      << "sm103_moe_fc1_prefetch: w1 must be contiguous";
  TVM_FFI_ICHECK(w1_sf.stride(2) == 1 && w1_sf.stride(1) == sf_row_b &&
                 w1_sf.stride(0) == rows * sf_row_b)
      << "sm103_moe_fc1_prefetch: w1_sf must be contiguous";
  TVM_FFI_ICHECK(rows % 128 == 0) << "sm103_moe_fc1_prefetch: rows must be a multiple of 128";
  TVM_FFI_ICHECK(chunk >= 16 && (chunk % 16) == 0)
      << "sm103_moe_fc1_prefetch: chunk must be a positive multiple of 16";

  const int64_t w_tb = 128 * row_b;
  const int64_t sf_tb = 128 * sf_row_b;
  TVM_FFI_ICHECK((w_tb % chunk) == 0 && (sf_tb % chunk) == 0)
      << "sm103_moe_fc1_prefetch: chunk " << chunk << " must divide tile byte sizes " << w_tb
      << " / " << sf_tb;
  TVM_FFI_ICHECK(m_first >= 0 && m_tiles >= 0 && (m_first + m_tiles) * 128 <= rows)
      << "sm103_moe_fc1_prefetch: m-tile range [" << m_first << ", " << (m_first + m_tiles)
      << ") exceeds rows=" << rows;
  TVM_FFI_ICHECK(ctas >= 1 && ctas <= 1024 && cyc >= 0 && budget_ns >= 0)
      << "sm103_moe_fc1_prefetch: invalid ctas/cyc/budget_ns";
  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(w1.data_ptr()) % 16) == 0 &&
                 (reinterpret_cast<uintptr_t>(w1_sf.data_ptr()) % 16) == 0)
      << "sm103_moe_fc1_prefetch: w1 and w1_sf base pointers must be 16-byte aligned";

  if (m_tiles == 0 || E == 0) return;

  sm103_moe_fc1_prefetch::prefetch_l2_kernel<<<static_cast<int>(ctas), 32, 0,
                                               get_current_stream()>>>(
      static_cast<const uint8_t*>(w1.data_ptr()),
      static_cast<const uint8_t*>(w1_sf.data_ptr()),
      static_cast<long long>(rows * row_b),
      static_cast<long long>(rows * sf_row_b),
      static_cast<long long>(w_tb),
      static_cast<long long>(sf_tb),
      static_cast<int>(E),
      static_cast<int>(m_first),
      static_cast<int>(m_tiles),
      static_cast<int>(chunk),
      static_cast<long long>(cyc),
      static_cast<long long>(budget_ns));

  const cudaError_t err = cudaGetLastError();
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "sm103_moe_fc1_prefetch launch failed: " << cudaGetErrorString(err);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(sm103_moe_fc1_prefetch, sm103_moe_fc1_prefetch_launch);
