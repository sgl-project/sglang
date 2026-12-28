// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Single-CTA BF16 amax reduction to compute NVFP4 global scale and alpha.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang::nvfp4_scales {

__global__ __launch_bounds__(1024) void compute_nvfp4_scales_kernel(
    const bf16_t* __restrict__ x,
    const float* __restrict__ w_scale_2,
    float* __restrict__ out_gscale,
    float* __restrict__ out_alpha,
    int64_t num_uint4) {
  const uint4* x4 = reinterpret_cast<const uint4*>(x);
  float m = 0.0f;
  for (int64_t i = threadIdx.x; i < num_uint4; i += blockDim.x) {
    const uint4 v = x4[i];
    const bf16x2_t* p = reinterpret_cast<const bf16x2_t*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(p[j]);
      m = fmaxf(m, fabsf(f.x));
      m = fmaxf(m, fabsf(f.y));
    }
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, mask));
  }
  __shared__ float sm[32];
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0) sm[wid] = m;
  __syncthreads();
  if (wid == 0) {
    float w = sm[lane];
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, mask));
    }
    if (lane == 0) {
      const float amax = fmaxf(w, 1e-6f);
      const float xs2 = amax * (1.0f / (6.0f * 448.0f));
      out_gscale[0] = (6.0f * 448.0f) / amax;
      out_alpha[0] = xs2 * w_scale_2[0];
    }
  }
}

void compute_nvfp4_scales(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w_scale_2,
    tvm::ffi::TensorView out_gscale,
    tvm::ffi::TensorView out_alpha) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();

  auto numel = SymbolicSize{"numel"};
  TensorMatcher({numel}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x);
  TensorMatcher({1}).with_dtype<fp32_t>().with_device(device).verify(w_scale_2);
  TensorMatcher({1}).with_dtype<fp32_t>().with_device(device).verify(out_gscale);
  TensorMatcher({1}).with_dtype<fp32_t>().with_device(device).verify(out_alpha);

  const int64_t n = numel.unwrap();
  CHECK_HOST((n & 7) == 0) << "x.numel() must be a multiple of 8";

  LaunchKernel(1, 1024, device.unwrap())(
      compute_nvfp4_scales_kernel,
      static_cast<const bf16_t*>(x.data_ptr()),
      static_cast<const float*>(w_scale_2.data_ptr()),
      static_cast<float*>(out_gscale.data_ptr()),
      static_cast<float*>(out_alpha.data_ptr()),
      n >> 3);
}

}  // namespace sglang::nvfp4_scales
