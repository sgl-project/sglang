// Few-row BF16 GEMV on SM100 with 512-byte warp-coalesced streaming loads and PDL:
//   out[m, n] = sum_k x[m, k] * w[n, k]
// for 1 <= M <= 8, K % 256 == 0, N % (kNumWarps * kRowsPerWarp) == 0,
// where w is contiguous [N, K] (matching lm_head and NextN eh_proj).
//
// Each warp streams kRowsPerWarp contiguous weight rows with all 32 lanes reading
// consecutive 16-byte `uint4` chunks (512 bytes = 4 full 128-byte cache lines per
// warp load instruction), eliminating cross-row transaction splitting, shared memory,
// `__syncthreads()`, and split-K reduction launches.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {

namespace bf16_gemv_small_m {

inline constexpr uint32_t kStepK = 256;  // 32 lanes * 8 bf16 = 512 bytes = 4 cache lines

SGL_DEVICE uint4 load_weight_16b(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

SGL_DEVICE void accum_vec8(float& acc, uint4 xv, uint4 wv) {
  const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
  const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 xf = __bfloat1622float2(x2[i]);
    const float2 wf = __bfloat1622float2(w2[i]);
    acc = fmaf(xf.x, wf.x, acc);
    acc = fmaf(xf.y, wf.y, acc);
  }
}

template <uint32_t kM, uint32_t kNumWarps, uint32_t kRowsPerWarp, bool kOutFp32, bool kUsePDL>
__global__ void __launch_bounds__(kNumWarps * 32) bf16_gemv_small_m_kernel(
    void* __restrict__ out_raw,
    const int64_t out_s0,
    const bf16_t* __restrict__ x,
    const int64_t x_s0,
    const bf16_t* __restrict__ w,
    const uint32_t K,
    const uint32_t num_steps) {
  static_assert(kM >= 1 && kM <= 8, "1..8 activation rows");
  static_assert(kRowsPerWarp >= 1 && kRowsPerWarp <= 4, "1..4 rows per warp");

  const uint32_t warp = threadIdx.x / 32;
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t row_base = (blockIdx.x * kNumWarps + warp) * kRowsPerWarp;
  const size_t k_stride = static_cast<size_t>(K);

  const bf16_t* w_ptr[kRowsPerWarp];
#pragma unroll
  for (uint32_t r = 0; r < kRowsPerWarp; ++r) {
    w_ptr[r] = w + static_cast<size_t>(row_base + r) * k_stride + lane * 8;
  }

  // Prefetch step 0 weights before PDLWaitPrimary.
  uint4 wv[2][kRowsPerWarp];
#pragma unroll
  for (uint32_t r = 0; r < kRowsPerWarp; ++r) {
    wv[0][r] = load_weight_16b(w_ptr[r]);
  }

  device::PDLWaitPrimary<kUsePDL>();

  const bf16_t* x_ptr[kM];
#pragma unroll
  for (uint32_t m = 0; m < kM; ++m) {
    x_ptr[m] = x + static_cast<int64_t>(m) * x_s0 + lane * 8;
  }

  float acc[kRowsPerWarp][kM];
#pragma unroll
  for (uint32_t r = 0; r < kRowsPerWarp; ++r) {
#pragma unroll
    for (uint32_t m = 0; m < kM; ++m) {
      acc[r][m] = 0.0f;
    }
  }

  for (uint32_t s = 0; s < num_steps; ++s) {
    const uint32_t cur = s & 1;
    const uint32_t nxt = cur ^ 1;
    const uint32_t k_off = s * kStepK;

    uint4 xv[kM];
#pragma unroll
    for (uint32_t m = 0; m < kM; ++m) {
      xv[m] = *reinterpret_cast<const uint4*>(x_ptr[m] + k_off);
    }

    if (s + 1 < num_steps) {
      const uint32_t next_off = k_off + kStepK;
#pragma unroll
      for (uint32_t r = 0; r < kRowsPerWarp; ++r) {
        wv[nxt][r] = load_weight_16b(w_ptr[r] + next_off);
      }
    }

#pragma unroll
    for (uint32_t r = 0; r < kRowsPerWarp; ++r) {
#pragma unroll
      for (uint32_t m = 0; m < kM; ++m) {
        accum_vec8(acc[r][m], xv[m], wv[cur][r]);
      }
    }
  }

  // Warp reduction and direct store (zero shared memory, zero __syncthreads).
#pragma unroll
  for (uint32_t r = 0; r < kRowsPerWarp; ++r) {
#pragma unroll
    for (uint32_t m = 0; m < kM; ++m) {
      float v = acc[r][m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, off);
      }
      if (lane == 0) {
        const int64_t out_idx = static_cast<int64_t>(m) * out_s0 + static_cast<int64_t>(row_base + r);
        if constexpr (kOutFp32) {
          static_cast<float*>(out_raw)[out_idx] = v;
        } else {
          static_cast<bf16_t*>(out_raw)[out_idx] = __float2bfloat16_rn(v);
        }
      }
    }
  }

  device::PDLTriggerSecondary<kUsePDL>();
}

}  // namespace bf16_gemv_small_m

template <uint32_t kM, uint32_t kNumWarps, uint32_t kRowsPerWarp, bool kOutFp32, bool kUsePDL>
struct Bf16GemvSmallM {
  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView w, const tvm::ffi::TensorView out) {
    using namespace host;
    auto N = SymbolicSize{"N"};
    auto K = SymbolicSize{"K"};
    auto x_s0 = SymbolicSize{"x_s0"};
    auto out_s0 = SymbolicSize{"out_s0"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({kM, K}).with_strides({x_s0, 1}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(
        x);
    TensorMatcher({N, K}).with_strides({K, 1}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(w);
    if constexpr (kOutFp32) {
      TensorMatcher({kM, N}).with_strides({out_s0, 1}).with_dtype<float>().with_device(device).verify(out);
    } else {
      TensorMatcher({kM, N}).with_strides({out_s0, 1}).with_dtype<bf16_t>().with_device(device).verify(out);
    }

    const int64_t n = N.unwrap();
    const int64_t k = K.unwrap();
    constexpr int64_t kRowsPerCta = static_cast<int64_t>(kNumWarps) * kRowsPerWarp;
    CHECK_HOST(n % kRowsPerCta == 0) << "N must be a multiple of " << kRowsPerCta << ", got " << n;
    CHECK_HOST(k > 0 && k % bf16_gemv_small_m::kStepK == 0)
        << "K must be a positive multiple of " << bf16_gemv_small_m::kStepK << ", got " << k;
    CHECK_HOST((x_s0.unwrap() * 2) % 16 == 0) << "x row stride must be 16-byte aligned";

    const uint32_t grid = static_cast<uint32_t>(n / kRowsPerCta);
    const uint32_t num_steps = static_cast<uint32_t>(k / bf16_gemv_small_m::kStepK);
    host::LaunchKernel(grid, kNumWarps * 32, x.device())
        .enable_pdl(kUsePDL)(
            bf16_gemv_small_m::bf16_gemv_small_m_kernel<kM, kNumWarps, kRowsPerWarp, kOutFp32, kUsePDL>,
            out.data_ptr(),
            out.stride(0),
            static_cast<const bf16_t*>(x.data_ptr()),
            x.stride(0),
            static_cast<const bf16_t*>(w.data_ptr()),
            static_cast<uint32_t>(k),
            num_steps);
  }
};

}  // namespace sglang
