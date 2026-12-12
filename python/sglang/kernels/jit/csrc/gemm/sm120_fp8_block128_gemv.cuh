#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda_fp8.h>
#include <limits>

namespace sglang {

using namespace device;

// Small-M (1 <= M <= 8) W8A16 GEMV for 128x128 block-scaled FP8 linears on SM120:
//   out[M, N] (bf16) = x[M, K] (bf16) @ dequant(w[N, K] (e4m3), ws[ceil(N/128), K/128] (fp32))^T
//
// Each warp's 32 lanes split into 4 groups of 8 lanes; each group of 8 lanes streams one
// 128-element K-block (16 FP8 bytes/lane via 128-bit __ldcs) under a single scalar block
// scale ws[n / 128, kb]. Within each 128-element K-block, each lane accumulates
// w_fp8 * x_bf16 in FP32 and scales its two 8-element halves via
// fmaf(p0 + p1, scale, acc[r][m]) (algebraically equivalent to per-block scaling).
// Activations x[M, K] remain in bf16 in dynamic shared memory capped at <= 47 KB so
// dynamic (<= 48,128 B) + driver-reserved static (1,024 B) fits inside the 48 KB default
// limit without cudaFuncSetAttribute opt-in, eliminating activation quantization, M-padding
// fills, and CUTLASS TMA wave underutilization.

constexpr uint32_t kFp8BlockSize = 128;
constexpr uint32_t kMaxM = 8;
constexpr size_t kMaxDynamicSmemBytes = 47 * 1024;

// Coherent, non-.nc global load for producer-written activations x.
// Plain const __restrict__ loads lower to ld.global.nc, which ptxas treats
// as kernel-invariant and may hoist above griddepcontrol.wait under PDL.
__device__ __forceinline__ uint4 load_gmem_u4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

template <uint32_t kM, uint32_t kRowWarps, uint32_t kKSplit, uint32_t kRows, bool kUsePDL>
__global__ void __launch_bounds__(kRowWarps* kKSplit * 32) sm120_fp8_block128_gemv_kernel(
    bf16_t* __restrict__ out,
    const bf16_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ ws,
    const uint32_t N,
    const uint32_t K) {
  constexpr uint32_t kTotalWarps = kRowWarps * kKSplit;
  constexpr uint32_t kThreads = kTotalWarps * 32;
  extern __shared__ __align__(16) uint8_t smem_raw[];

  bf16_t* sx = reinterpret_cast<bf16_t*>(smem_raw);
  const size_t sx_bytes = (static_cast<size_t>(kM) * K * sizeof(bf16_t) + 15) & ~size_t(15);
  float* sred = reinterpret_cast<float*>(smem_raw + sx_bytes);

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31;
  const uint32_t rw = warp / kKSplit;
  const uint32_t ks = warp % kKSplit;
  const uint32_t grp = lane >> 3;  // 0..3: 4 consecutive 128-elem K-blocks per warp step
  const uint32_t sub = lane & 7;   // 0..7: 16-elem chunk inside a 128-elem K-block
  const uint32_t row0 = (blockIdx.x * kRowWarps + rw) * kRows;
  const uint32_t nkb = K >> 7;               // K / 128
  const uint32_t total_vec = (kM * K) >> 3;  // 8 bf16 values per 16B vector load

  PDLWaitPrimary<kUsePDL>();
  const uint4* x_vec = reinterpret_cast<const uint4*>(x);
  uint4* sx_vec = reinterpret_cast<uint4*>(sx);
  for (uint32_t i = tid; i < total_vec; i += kThreads) {
    sx_vec[i] = load_gmem_u4(x_vec + i);
  }
  __syncthreads();

  if (row0 < N) {
    float acc[kRows][kM];
#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r) {
#pragma unroll
      for (uint32_t m = 0; m < kM; ++m) {
        acc[r][m] = 0.0f;
      }
    }

    // Clamp partially out-of-range tail rows within an active warp (row0 < N < row0 + kRows)
    // to N - 1; stores below are guarded by row0 + r < N.
    const uint8_t* w_ptr[kRows];
    const float* ws_row[kRows];
#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r) {
      const uint32_t rr = (row0 + r < N) ? (row0 + r) : (N - 1);
      w_ptr[r] = w + static_cast<size_t>(rr) * K + (sub << 4);
      ws_row[r] = ws + static_cast<size_t>(rr >> 7) * nkb;
    }

    constexpr uint32_t kKbStride = 4 * kKSplit;
    for (uint32_t kb = ks * 4 + grp; kb < nkb; kb += kKbStride) {
      const uint32_t k_off = kb << 7;
      const uint32_t x_col = k_off + (sub << 4);

#pragma unroll
      for (uint32_t r = 0; r < kRows; ++r) {
        const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(w_ptr[r] + k_off));
        const float scale = __ldg(ws_row[r] + kb);
        __nv_fp8x2_e4m3 w2[8];
        std::memcpy(w2, &wv, sizeof(wv));

        // Process the 16-element vector in two 8-element halves so only 4 float2 weight
        // pairs and 1 uint4 SMEM load are live across the m loop (eliminates kM=7 spills).
#pragma unroll
        for (uint32_t half = 0; half < 2; ++half) {
          float2 wf[4];
#pragma unroll
          for (uint32_t i = 0; i < 4; ++i) {
            wf[i] = static_cast<float2>(w2[half * 4 + i]);
          }
#pragma unroll
          for (uint32_t m = 0; m < kM; ++m) {
            const bf16_t* xm = sx + static_cast<size_t>(m) * K + x_col + half * 8;
            const uint4 v = *reinterpret_cast<const uint4*>(xm);
            bf16x2_t b[4];
            std::memcpy(b, &v, sizeof(v));
            float p0 = 0.0f;
            float p1 = 0.0f;
#pragma unroll
            for (uint32_t i = 0; i < 4; ++i) {
              const auto [x0, x1] = cast<fp32x2_t>(b[i]);
              p0 = fmaf(wf[i].x, x0, p0);
              p1 = fmaf(wf[i].y, x1, p1);
            }
            acc[r][m] = fmaf(p0 + p1, scale, acc[r][m]);
          }
        }
      }
    }

#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r) {
#pragma unroll
      for (uint32_t m = 0; m < kM; ++m) {
        float val = acc[r][m];
#pragma unroll
        for (uint32_t off = 16; off > 0; off >>= 1) {
          val += __shfl_down_sync(0xffffffff, val, off);
        }
        acc[r][m] = val;
      }
    }

    if constexpr (kKSplit == 1) {
      if (lane == 0) {
#pragma unroll
        for (uint32_t r = 0; r < kRows; ++r) {
          if (row0 + r < N) {
#pragma unroll
            for (uint32_t m = 0; m < kM; ++m) {
              out[static_cast<size_t>(m) * N + (row0 + r)] = cast<bf16_t>(acc[r][m]);
            }
          }
        }
      }
    } else {
      if (lane == 0) {
#pragma unroll
        for (uint32_t r = 0; r < kRows; ++r) {
#pragma unroll
          for (uint32_t m = 0; m < kM; ++m) {
            sred[((rw * kKSplit + ks) * kRows + r) * kM + m] = acc[r][m];
          }
        }
      }
    }
  }

  // Trigger secondary grids in the epilogue (unconditionally across all threads) to hide tail
  // launch latency without contending with the K-loop for SMs/L2 during multi-wave grids.
  if constexpr (kKSplit == 1) {
    PDLTriggerSecondary<kUsePDL>();
  } else {
    __syncthreads();
    PDLTriggerSecondary<kUsePDL>();
    if (row0 < N && ks == 0 && lane == 0) {
#pragma unroll
      for (uint32_t r = 0; r < kRows; ++r) {
        if (row0 + r < N) {
#pragma unroll
          for (uint32_t m = 0; m < kM; ++m) {
            float sum = 0.0f;
#pragma unroll
            for (uint32_t k = 0; k < kKSplit; ++k) {
              sum += sred[((rw * kKSplit + k) * kRows + r) * kM + m];
            }
            out[static_cast<size_t>(m) * N + (row0 + r)] = cast<bf16_t>(sum);
          }
        }
      }
    }
  }
}

template <uint32_t kRowWarps, uint32_t kKSplit, uint32_t kRows, bool kUsePDL>
struct Sm120Fp8Block128GemvKernel {
  static_assert(kRowWarps >= 1 && kKSplit >= 1 && kRows >= 1, "kernel tiling must be positive");
  static_assert(kRowWarps * kKSplit <= 32, "threads per block must not exceed 1024");
  static_assert(kRows <= 16, "kRows exceeds supported unroll factor");
  static_assert(kMaxM == 8, "update switch(m) when changing kMaxM");

  template <uint32_t kM>
  static void launch_for_m(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView ws,
      const tvm::ffi::TensorView out,
      const uint32_t n,
      const uint32_t k,
      const uint32_t num_blocks,
      const size_t smem_bytes,
      const DLDevice device) {
    using namespace host;

    auto* kernel = sm120_fp8_block128_gemv_kernel<kM, kRowWarps, kKSplit, kRows, kUsePDL>;
    LaunchKernel(num_blocks, kRowWarps * kKSplit * 32, device, smem_bytes)
        .config({.use_pdl = kUsePDL})(
            kernel,
            static_cast<bf16_t*>(out.data_ptr()),
            static_cast<const bf16_t*>(x.data_ptr()),
            static_cast<const uint8_t*>(w.data_ptr()),
            static_cast<const float*>(ws.data_ptr()),
            n,
            k);
  }

  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView ws,
      const tvm::ffi::TensorView out) {
    using namespace host;

    auto M = SymbolicSize{"M"};
    auto N = SymbolicSize{"N"};
    auto K = SymbolicSize{"K"};
    auto NB = SymbolicSize{"NB"};
    auto KB = SymbolicSize{"KB"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M, K})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(x);
    TensorMatcher({N, K})  //
        .with_dtype<fp8_e4m3_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(w);
    TensorMatcher({NB, KB})  //
        .with_dtype<fp32_t>()
        .with_device(device)
        .ensure_alignment(4)
        .verify(ws);
    TensorMatcher({M, N})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(2)
        .verify(out);

    const int64_t m_i64 = M.unwrap();
    const int64_t n_i64 = N.unwrap();
    const int64_t k_i64 = K.unwrap();
    const int64_t nb_i64 = NB.unwrap();
    const int64_t kb_i64 = KB.unwrap();

    constexpr int64_t kBlockI64 = static_cast<int64_t>(kFp8BlockSize);
    constexpr int64_t kRowsPerBlock = static_cast<int64_t>(kRowWarps) * kRows;
    constexpr int64_t kMaxGridX = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    constexpr int64_t kMaxU32 = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());

    CHECK_HOST(m_i64 >= 1 && m_i64 <= static_cast<int64_t>(kMaxM))
        << "M must be in [1, " << kMaxM << "], got " << m_i64;
    CHECK_HOST(n_i64 >= 1 && n_i64 <= kMaxU32 - kBlockI64) << "N out of range: " << n_i64;
    CHECK_HOST(k_i64 >= kBlockI64 && k_i64 <= kMaxU32 && k_i64 % kBlockI64 == 0)
        << "K must be a positive multiple of " << kFp8BlockSize << ", got " << k_i64;
    CHECK_HOST(nb_i64 == (n_i64 + kBlockI64 - 1) / kBlockI64)
        << "weight scale must have ceil(N/128) rows, got " << nb_i64;
    CHECK_HOST(kb_i64 == k_i64 / kBlockI64) << "weight scale must have K/128 columns, got " << kb_i64;

    const int64_t num_blocks_i64 = (n_i64 + kRowsPerBlock - 1) / kRowsPerBlock;
    CHECK_HOST(num_blocks_i64 <= kMaxGridX && num_blocks_i64 * kRowsPerBlock <= kMaxU32)
        << "Grid dimension overflow for N=" << n_i64;

    const uint32_t m = static_cast<uint32_t>(m_i64);
    const uint32_t n = static_cast<uint32_t>(n_i64);
    const uint32_t k = static_cast<uint32_t>(k_i64);
    const uint32_t num_blocks = static_cast<uint32_t>(num_blocks_i64);

    const auto x_begin = reinterpret_cast<uintptr_t>(x.data_ptr());
    const auto out_begin = reinterpret_cast<uintptr_t>(out.data_ptr());
    const size_t x_bytes = static_cast<size_t>(m) * k * sizeof(bf16_t);
    const size_t out_bytes = static_cast<size_t>(m) * n * sizeof(bf16_t);
    const bool disjoint =
        (out_begin >= x_begin) ? (out_begin - x_begin >= x_bytes) : (x_begin - out_begin >= out_bytes);
    CHECK_HOST(disjoint) << "out must not overlap x";

    const size_t sx_bytes = (static_cast<size_t>(m) * k * sizeof(bf16_t) + 15) & ~size_t(15);
    const size_t sred_bytes = (kKSplit > 1) ? static_cast<size_t>(kRowWarps) * kKSplit * kRows * m * sizeof(float) : 0;
    const size_t smem_bytes = sx_bytes + sred_bytes;
    CHECK_HOST(smem_bytes <= kMaxDynamicSmemBytes)
        << "Required dynamic shared memory " << smem_bytes << " exceeds limit " << kMaxDynamicSmemBytes;

    const DLDevice dev = device.unwrap();
    switch (m) {
      case 1:
        launch_for_m<1>(x, w, ws, out, n, k, num_blocks, smem_bytes, dev);
        break;
      case 2:
        launch_for_m<2>(x, w, ws, out, n, k, num_blocks, smem_bytes, dev);
        break;
      case 3:
        launch_for_m<3>(x, w, ws, out, n, k, num_blocks, smem_bytes, dev);
        break;
      case 4:
        launch_for_m<4>(x, w, ws, out, n, k, num_blocks, smem_bytes, dev);
        break;
      case 5:
        launch_for_m<5>(x, w, ws, out, n, k, num_blocks, smem_bytes, dev);
        break;
      case 6:
        launch_for_m<6>(x, w, ws, out, n, k, num_blocks, smem_bytes, dev);
        break;
      case 7:
        launch_for_m<7>(x, w, ws, out, n, k, num_blocks, smem_bytes, dev);
        break;
      case 8:
        launch_for_m<8>(x, w, ws, out, n, k, num_blocks, smem_bytes, dev);
        break;
      default:
        CHECK_HOST(false) << "Unsupported M: " << m;
    }
  }
};

}  // namespace sglang
