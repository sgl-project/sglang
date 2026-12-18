/* Copyright 2026 SGLang Team. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// LayerNorm (no affine) + scale-only adaLN modulation folded in front of the
// packed-pair rotate + quantize kernel of convrot_fp8, for K = 4096 rows on
// CC 10.3: the BF16 tensor bf16(bf16(LN(x)) * bf16(1 + scale)) that
// fused_layernorm_modulate (kda_kernels/layernorm_modulate_triton.py, shift
// None) stores is computed per element and rotated without being written.
// The statistics are that kernel's fp32 chain, which is ATen's
// vectorized_layer_norm_kernel<BFloat16>: 128 threads Welford-push their
// 4-element vectors in order, the lane states fold by shfl.down 16 .. 1 and the
// four warps as (0, 2), (1, 3), (0, 1); rstd = rsqrtf(m2 / K + eps). A row is
// one 128-thread block, so thread t is ATen's thread t. The three BF16
// roundings per element run as one cvt and two BF16 operations, which give
// that kernel's integer rounding except on a NaN; a row that rotates a NaN is
// redone with the integer rounding. The rotation and the quantization are
// those of convrot_fp8_rotate_packed.cuh.

#pragma once

#include "convrot_fp8_rotate_packed.cuh"

namespace sglang {

namespace convrot_fp8::norm {

using packed::u64;

constexpr int kRowWidth = 4096;
constexpr int kWarps = kRowWidth / packed::kElemsPerWarp;
constexpr int kThreads = 32 * kWarps;
constexpr int kVectorsPerThread = kRowWidth / 4 / kThreads;
constexpr int kKernelId = 17;

// ATen reduces a row over 128 threads; a tail of K % 512 elements would leave them unequal counts.
static_assert(kThreads == 128 && kRowWidth % 512 == 0, "the Welford schedule below is ATen's only for these");

// The module is built with --use_fast_math; the reference kernel is IEEE. The
// packed add.rn.f32x2 and mul.rn.f32x2 did not reproduce it on subnormal rows
// (measured on B300), so the prologue's fp32 operations are scalar.
SGL_DEVICE float sub_rn(float a, float b) {
  float d;
  asm("sub.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}
SGL_DEVICE float fma_rn(float a, float b, float c) {
  float d;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
  return d;
}
SGL_DEVICE float div_rn(float a, float b) {
  float d;
  asm("div.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}
SGL_DEVICE float rsqrt_approx(float a) {
  float d;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(d) : "f"(a));
  return d;
}

// CUDA's rsqrtf: MUFU.RSQ, a subnormal argument rescaled by 2^24.
SGL_DEVICE float rsqrtf_ieee(float a) {
  const bool subnormal = fabsf(a) < 1.17549435e-38f;
  const float r = rsqrt_approx(subnormal ? mul_rn(a, 16777216.f) : a);
  return subnormal ? mul_rn(r, 4096.f) : r;
}

// round_bf16_to_fp32 of kernels/numerics.py on fp32 bits: nearest even on the
// bit pattern, which sends the all-ones NaN of a GPU operation to a zero.
SGL_DEVICE uint32_t bf16_round_bits(uint32_t bits) {
  return (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
}

// cuWelfordOnlineSum on the element that brings a thread's count to Count. The
// reference divides by the count through a refined MUFU reciprocal, which is
// the correctly rounded 1 / Count for these counts.
template <int Count>
SGL_DEVICE void welford_push(uint32_t bits, float& mean, float& m2) {
  constexpr float kReciprocal = 1.f / static_cast<float>(Count);
  const float value = __uint_as_float(bits);
  const float delta = sub_rn(value, mean);
  mean = fma_rn(delta, kReciprocal, mean);
  m2 = fma_rn(delta, sub_rn(value, mean), m2);
}

// Thread t pushes the 4-element vectors t, t + 128, ... of its row in order; lane_x is x + 4t.
template <int Vector>
SGL_DEVICE void welford_row(const __nv_bfloat16* lane_x, float& mean, float& m2) {
  if constexpr (Vector < kVectorsPerThread) {
    const uint2 w = *reinterpret_cast<const uint2*>(lane_x + Vector * 4 * kThreads);
    welford_push<4 * Vector + 1>(w.x << 16, mean, m2);
    welford_push<4 * Vector + 2>(w.x & 0xffff0000u, mean, m2);
    welford_push<4 * Vector + 3>(w.y << 16, mean, m2);
    welford_push<4 * Vector + 4>(w.y & 0xffff0000u, mean, m2);
    welford_row<Vector + 1>(lane_x, mean, m2);
  }
}

// cuWelfordCombine of two states of Each elements in its operation order:
// (mean, m2) is the lower lane or warp, other the upper one.
template <int Each>
SGL_DEVICE void welford_combine(float& mean, float& m2, float other_mean, float other_m2) {
  constexpr float kCount = static_cast<float>(Each);
  constexpr float kWeight = (1.f / (kCount + kCount)) * kCount;
  const float delta = sub_rn(mean, other_mean);
  const float t1 = mul_rn(kWeight, mean);
  const float t2 = mul_rn(kCount, mul_rn(delta, delta));
  mean = fma_rn(other_mean, kWeight, t1);
  m2 = fma_rn(kWeight, t2, add_rn(other_m2, m2));
}

// shfl.down fold of the lane states, offsets 16 .. 1: lane 0 ends with its warp's state.
template <int Offset, int Each>
SGL_DEVICE void welford_warp_fold(float& mean, float& m2) {
  if constexpr (Offset > 0) {
    const float other_mean = __shfl_down_sync(0xffffffffu, mean, Offset);
    const float other_m2 = __shfl_down_sync(0xffffffffu, m2, Offset);
    welford_combine<Each>(mean, m2, other_mean, other_m2);
    welford_warp_fold<Offset / 2, 2 * Each>(mean, m2);
  }
}

// Two fp32 -> a BF16 pair (lo in the low half), round to nearest even; the instruction takes the high element first.
SGL_DEVICE uint32_t bf16x2_rn(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
SGL_DEVICE uint32_t add_bf16x2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
SGL_DEVICE uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

// The reference's fp32 chain on one element: fp32 bits of bf16(bf16(rstd * (x - mean)) * bf16(1 + scale))
// from the fp32 bits of BF16 x and scale, every rounding its integer one.
SGL_DEVICE uint32_t norm_scale_bits(uint32_t x, uint32_t scale, float mean, float rstd) {
  const uint32_t normed = bf16_round_bits(__float_as_uint(mul_rn(rstd, sub_rn(__uint_as_float(x), mean))));
  const uint32_t one_plus = bf16_round_bits(__float_as_uint(add_rn(1.f, __uint_as_float(scale))));
  return bf16_round_bits(__float_as_uint(mul_rn(__uint_as_float(normed), __uint_as_float(one_plus))));
}

// The prologue on the BF16 pair words xa and xb (the same two positions of
// groups a and b) with their modulation words sa and sb, in place. Exact is
// the reference's chain. The other form rounds rstd * (x - mean) with one cvt
// per pair and forms 1 + scale and the product as BF16 operations. The product
// of two BF16 values is exact in fp32, so both orders round it once; 1 + scale
// is checked against the reference over every BF16 scale by the registered
// test. The two forms then differ only where one of the three results is NaN,
// which the integer rounding turns into a zero.
template <bool Exact>
SGL_DEVICE void norm_scale_words(uint32_t& xa, uint32_t& xb, uint32_t sa, uint32_t sb, float mean, float rstd) {
  if constexpr (Exact) {
    xa = (norm_scale_bits(xa << 16, sa << 16, mean, rstd) >> 16) |
         norm_scale_bits(xa & 0xffff0000u, sa & 0xffff0000u, mean, rstd);
    xb = (norm_scale_bits(xb << 16, sb << 16, mean, rstd) >> 16) |
         norm_scale_bits(xb & 0xffff0000u, sb & 0xffff0000u, mean, rstd);
  } else {
    constexpr uint32_t kOnes = 0x3f803f80u;
    const float a_lo = mul_rn(rstd, sub_rn(__uint_as_float(xa << 16), mean));
    const float a_hi = mul_rn(rstd, sub_rn(__uint_as_float(xa & 0xffff0000u), mean));
    const float b_lo = mul_rn(rstd, sub_rn(__uint_as_float(xb << 16), mean));
    const float b_hi = mul_rn(rstd, sub_rn(__uint_as_float(xb & 0xffff0000u), mean));
    xa = mul_bf16x2(bf16x2_rn(a_lo, a_hi), add_bf16x2(kOnes, sa));
    xb = mul_bf16x2(bf16x2_rn(b_lo, b_hi), add_bf16x2(kOnes, sb));
  }
}

SGL_DEVICE bool is_nan_bits(float value) {
  return (__float_as_uint(value) & 0x7fffffffu) > 0x7f800000u;
}

// The prologue and the rotation of one unit (half-warp, groups 2 * unit and
// 2 * unit + 1) of a row: bf16(bf16(rstd * (x - mean)) * bf16(1 + scale)) per
// element, then the packed-pair kernel's schedule at P = 1. v ends with the
// rotated values times 1/16; the return value is this thread's maximum of
// them. Without Exact a rotated NaN returns the all-ones pattern instead: a NaN
// of the prologue reaches every rotated value of its group.
template <bool Exact, bool StoreInput>
SGL_DEVICE float norm_scale_rotate(
    const __nv_bfloat16* xrow,
    const __nv_bfloat16* srow,
    __nv_bfloat16* nrow,
    float mean,
    float rstd,
    int unit,
    int t,
    uint8_t* xsm,
    u64 (&v)[16]) {
  const int ga = 2 * unit, gb = ga + 1;
  uint32_t wa[8], wb[8], sa[8], sb[8];
  packed::ldg256(xrow + ga * 256 + 16 * t, wa);
  packed::ldg256(xrow + gb * 256 + 16 * t, wb);
  packed::ldg256(srow + ga * 256 + 16 * t, sa);
  packed::ldg256(srow + gb * 256 + 16 * t, sb);

  // Word k holds positions 16t + 2k (low half) and 16t + 2k + 1; a pair is (group ga, group gb).
#pragma unroll
  for (int k = 0; k < 8; k++) {
    norm_scale_words<Exact>(wa[k], wb[k], sa[k], sb[k], mean, rstd);
    v[2 * k] = packed::pack2(wa[k] << 16, wb[k] << 16);
    v[2 * k + 1] = packed::pack2(wa[k] & 0xffff0000u, wb[k] & 0xffff0000u);
  }
  if constexpr (StoreInput) {
    *reinterpret_cast<uint4*>(nrow + ga * 256 + 16 * t) = make_uint4(wa[0], wa[1], wa[2], wa[3]);
    *reinterpret_cast<uint4*>(nrow + ga * 256 + 16 * t + 8) = make_uint4(wa[4], wa[5], wa[6], wa[7]);
    *reinterpret_cast<uint4*>(nrow + gb * 256 + 16 * t) = make_uint4(wb[0], wb[1], wb[2], wb[3]);
    *reinterpret_cast<uint4*>(nrow + gb * 256 + 16 * t + 8) = make_uint4(wb[4], wb[5], wb[6], wb[7]);
  }

  const u64 minus2 = packed::pack2(__float_as_uint(-2.f), __float_as_uint(-2.f));
  const u64 k16 = packed::pack2(__float_as_uint(0.0625f), __float_as_uint(0.0625f));
  float amax = packed::rotate_unit(v, xsm, t, minus2, k16, 0.f);
  if constexpr (!Exact) {
    float lo, hi;
    packed::unpack2(v[0], lo, hi);
    if (is_nan_bits(lo) || is_nan_bits(hi)) amax = __uint_as_float(0x7fffffffu);
  }
  return amax;
}

// One row per 128-thread block. Row r of x takes modulation row r / rows_per_mod
// of mod_scale (rows at mod_row_stride elements). A row whose rotated values
// hold a NaN is redone with the reference's integer rounding.
// StoreInput also writes the BF16 tensor the prologue computes to `normed`; it
// is test introspection.
// Registers under the module's flags (sm_103a): 110, 119 with StoreInput, of
// the 128 that four 128-thread blocks per SM leave.
template <int MinBlocks, bool StoreInput>
__global__ void __launch_bounds__(kThreads, MinBlocks) convrot_fp8_layernorm_scale_rotate_quantize_kernel(
    const __nv_bfloat16* __restrict__ x,
    fp8_e4m3_t* __restrict__ x_q,
    float* __restrict__ row_scale,
    const __nv_bfloat16* __restrict__ mod_scale,
    int rows_per_mod,
    int mod_row_stride,
    float eps,
    __nv_bfloat16* __restrict__ normed) {
  extern __shared__ __align__(128) uint8_t smem[];  // packed::kWarpSmem per warp
  __shared__ float warp_mean[kWarps];
  __shared__ float warp_m2[kWarps];
  __shared__ float warp_amax[kWarps];
  __shared__ float warp_amax_exact[kWarps];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int row = blockIdx.x;
  const __nv_bfloat16* xrow = x + static_cast<size_t>(row) * kRowWidth;

  float mean = 0.f, m2 = 0.f;
  welford_row<0>(xrow + 4 * threadIdx.x, mean, m2);
  welford_warp_fold<16, kRowWidth / kThreads>(mean, m2);
  if (lane == 0) {
    warp_mean[warp] = mean;
    warp_m2[warp] = m2;
  }
  __syncthreads();
  mean = warp_mean[0];
  m2 = warp_m2[0];
  welford_combine<kRowWidth / kWarps>(mean, m2, warp_mean[2], warp_m2[2]);
  float mean_odd = warp_mean[1], m2_odd = warp_m2[1];
  welford_combine<kRowWidth / kWarps>(mean_odd, m2_odd, warp_mean[3], warp_m2[3]);
  welford_combine<kRowWidth / 2>(mean, m2, mean_odd, m2_odd);
  const float rstd = rsqrtf_ieee(add_rn(div_rn(m2, static_cast<float>(kRowWidth)), eps));

  const int h = lane >> 4;
  const int t = lane & 15;
  const int unit = warp * 2 + h;
  uint8_t* xsm = smem + warp * packed::kWarpSmem + h * packed::kExchBytesPerUnit;
  uint8_t* bsm = smem + warp * packed::kWarpSmem + 2 * packed::kExchBytesPerUnit + h * packed::kByteBufStride;
  const __nv_bfloat16* srow = mod_scale + static_cast<size_t>(row / rows_per_mod) * mod_row_stride;
  __nv_bfloat16* nrow = normed + static_cast<size_t>(row) * kRowWidth;

  u64 v[16];
  float amax = packed::warp_max(norm_scale_rotate<false, StoreInput>(xrow, srow, nrow, mean, rstd, unit, t, xsm, v));
  if (lane == 0) warp_amax[warp] = amax;
  __syncthreads();
  amax = packed::warp_max(lane < kWarps ? warp_amax[lane] : 0.f);
  if (__float_as_uint(amax) > 0x7f800000u) {
    amax = packed::warp_max(norm_scale_rotate<true, StoreInput>(xrow, srow, nrow, mean, rstd, unit, t, xsm, v));
    if (lane == 0) warp_amax_exact[warp] = amax;
    __syncthreads();
    amax = packed::warp_max(lane < kWarps ? warp_amax_exact[lane] : 0.f);
  }
  // Past these barriers no thread reads x or mod_scale again.
  device::PDLTriggerSecondary<true>();
  const float scale = (amax > 0.f) ? (amax / 448.f) : 1.f;
  const float inv_scale = 1.f / scale;
  if (threadIdx.x == 0) row_scale[row] = scale;
  const u64 inv2 = packed::pack2(__float_as_uint(inv_scale), __float_as_uint(inv_scale));
  uint8_t* qrow = reinterpret_cast<uint8_t*>(x_q) + static_cast<size_t>(row) * kRowWidth;
  const int ga = 2 * unit, gb = ga + 1;

  packed::store_code_pairs(v, inv2, bsm, qrow, ga, gb, t);
}

// The one row width the schedule above is written for (Qwen-Image-2.1), at the
// packed-pair kernel's group width.
inline bool takes(int64_t K, int64_t group_size) {
  return K == kRowWidth && group_size == 256;
}

struct Operands {
  const bf16_t* x;  // [M, 4096], 32-byte aligned
  fp8_e4m3_t* x_q;  // [M, 4096]
  float* x_scale;   // [M]
  int32_t M;
  const bf16_t* mod_scale;  // rows of 4096 at mod_row_stride elements, 32-byte aligned
  int32_t rows_per_mod;     // rows of x per modulation row
  int32_t mod_row_stride;
  float eps;
  cudaStream_t stream;
  bf16_t* normed = nullptr;  // [M, 4096] when the prologue's tensor is asked for
};

inline void launch(const Operands& op) {
  const std::size_t smem_bytes = static_cast<std::size_t>(kWarps) * packed::kWarpSmem;
  if (op.normed != nullptr) {
    host::LaunchKernel(dim3(op.M), dim3(kThreads), op.stream, smem_bytes)(
        convrot_fp8_layernorm_scale_rotate_quantize_kernel<4, true>,
        op.x,
        op.x_q,
        op.x_scale,
        op.mod_scale,
        op.rows_per_mod,
        op.mod_row_stride,
        op.eps,
        op.normed);
    return;
  }
  host::LaunchKernel(dim3(op.M), dim3(kThreads), op.stream, smem_bytes)(
      convrot_fp8_layernorm_scale_rotate_quantize_kernel<4, false>,
      op.x,
      op.x_q,
      op.x_scale,
      op.mod_scale,
      op.rows_per_mod,
      op.mod_row_stride,
      op.eps,
      op.normed);
}

}  // namespace convrot_fp8::norm

}  // namespace sglang
