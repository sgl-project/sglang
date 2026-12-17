// SPDX-License-Identifier: Apache-2.0
// Fused SwiGLU + block-128 FP8 E4M3 quantization (SM89-SM120, CUDA >= 12).
// One warp owns one complete 128-element scale group with 0-bit-diff rounding.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <limits.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
#error "Native E4M3x2 conversion requires SM89 or later"
#endif

namespace {
using BF = __nv_bfloat16;
using U = unsigned;

__device__ __forceinline__ U pack4(float a, float b, float c, float d) {
  U v;
  asm("{ .reg .b16 lo, hi;\n"
      "  cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n"
      "  cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      "  mov.b32 %0, {lo, hi}; }"
      : "=r"(v) : "f"(a), "f"(b), "f"(c), "f"(d));
  return v;
}

template<int Silu>
__device__ __forceinline__ float activate(float v, float up) {
  float gate;
  if constexpr (Silu == 0) {
    float z;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(z) : "f"(v * -1.4426950408889634f));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(z) : "f"(1.f + z));
    gate = v * z;
  } else {
    gate = v / (1.f + __expf(-v));
  }
  // Reproduce the one BF16 store/load between the two stock kernels.
  return __bfloat162float(__float2bfloat16_rn(gate * up));
}

// Most inputs are 8-byte aligned. A contiguous slice can start at any BF16.
__device__ __forceinline__ void load4(const BF* p, float (&v)[4]) {
  if ((reinterpret_cast<uintptr_t>(p) & 7) == 0) {
    const uint2 a = *reinterpret_cast<const uint2*>(p);
    v[0] = __uint_as_float(a.x << 16);
    v[1] = __uint_as_float(a.x & 0xffff0000u);
    v[2] = __uint_as_float(a.y << 16);
    v[3] = __uint_as_float(a.y & 0xffff0000u);
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(p[i]);
  }
}

template<int Silu, int Quant>
__global__ void fused_silu_mul_quant_fp8_128(
    const BF* __restrict__ x, U* __restrict__ out, float* __restrict__ scales,
    const int* expert_ids, int K, int expert_step, int flags, bool scale_col_major) {
#if __CUDA_ARCH__ >= 900
  if (flags >= 0) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
#endif
  const int64_t row = blockIdx.x;
  if (expert_ids && expert_ids[row / expert_step] == -1) return;
  const int lane = threadIdx.x & 31;
  const int G = K / 128;
  const int64_t base = row * K;
  for (int g = threadIdx.x / 32; g < G; g += blockDim.x / 32) {
    const int col = 128 * g + 4 * lane;
    const BF* p = x + 2 * base + col;
    float f[4], up[4];
    load4(p, f);
    load4(p + K, up);
#pragma unroll
    for (int i = 0; i < 4; ++i) f[i] = activate<Silu>(f[i], up[i]);

    const float local = fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])),
                              fmaxf(fabsf(f[2]), fabsf(f[3])));
    // Nonnegative floats have the same ordering as their unsigned bit patterns.
    const U bits = __reduce_max_sync(0xffffffffu, __float_as_uint(local));
    const float mx = fmaxf(1.e-10f, __uint_as_float(bits));
    const float s = Quant == 0 ? mx * (1.f / 448.f) : __fdiv_rn(mx, 448.f);
    if (lane == 0) {
      scales[scale_col_major ? int64_t(g) * gridDim.x + row : row * G + g] = s;
    }
    if constexpr (Quant == 2) {
#pragma unroll
      for (int i = 0; i < 4; ++i) f[i] = __fdiv_rn(f[i], s);
    } else {
      const float k = Quant == 0 ? __fdividef(448.f, mx) : __fdiv_rn(1.f, s);
#pragma unroll
      for (int i = 0; i < 4; ++i) f[i] *= k;
    }
    out[(base + col) / 4] = pack4(f[0], f[1], f[2], f[3]);
  }
}

cudaError_t launch(const void* x, void* out_fp8, float* scales, const int* expert_ids,
                   int64_t R, int K, int expert_step, int silu_mode, int quant_mode,
                   int flags, cudaStream_t stream, bool scale_col_major) {
  if (R == 0) return cudaSuccess;
  if (R < 0 || R > INT_MAX || K <= 0 || K % 128 || expert_step <= 0 ||
      U(silu_mode) > 1 || U(quant_mode) > 2 || flags < -1 ||
      !x || !out_fp8 || !scales || (reinterpret_cast<uintptr_t>(out_fp8) & 3))
    return cudaErrorInvalidValue;

  const int G = K / 128;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(static_cast<U>(R));
  cfg.blockDim = dim3(32 * (G > 16 ? 16 : G));
  cfg.stream = stream;
  cudaLaunchAttribute attr{};
  if (flags >= 0) {
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
  }
  using Kernel = decltype(&fused_silu_mul_quant_fp8_128<0, 0>);
  static constexpr Kernel kernels[2][3] = {
      {fused_silu_mul_quant_fp8_128<0, 0>, fused_silu_mul_quant_fp8_128<0, 1>,
       fused_silu_mul_quant_fp8_128<0, 2>},
      {fused_silu_mul_quant_fp8_128<1, 0>, fused_silu_mul_quant_fp8_128<1, 1>,
       fused_silu_mul_quant_fp8_128<1, 2>}};
  return cudaLaunchKernelEx(&cfg, kernels[silu_mode][quant_mode],
                            static_cast<const BF*>(x), static_cast<U*>(out_fp8),
                            scales, expert_ids, K, expert_step, flags, scale_col_major);
}
}  // namespace

extern "C" cudaError_t run_fused_silu_mul_quant_fp8(
    const void* x, void* out_fp8, float* scales, const int* expert_ids,
    int64_t R, int K, int expert_step, int silu_mode, int quant_mode,
    int flags, cudaStream_t stream) {
  return launch(x, out_fp8, scales, expert_ids, R, K, expert_step, silu_mode,
                quant_mode, flags, stream, false);
}

// Same ABI, physical [G,R] storage. Keep the PDL flag independent of layout.
extern "C" cudaError_t run_fused_silu_mul_quant_fp8_col_major(
    const void* x, void* out_fp8, float* scales, const int* expert_ids,
    int64_t R, int K, int expert_step, int silu_mode, int quant_mode,
    int flags, cudaStream_t stream) {
  return launch(x, out_fp8, scales, expert_ids, R, K, expert_step, silu_mode,
                quant_mode, flags, stream, true);
}
