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

// Z-Image's BF16-native RMSNorm with its weight and a per-batch scale folded in
// front of the four-lane rotate + quantize kernel of convrot_fp8, for K = 3840
// rows on CC 10.3: the BF16 tensor that rmsnorm_scale
// (kernels/ops/diffusion/norm/native_bf16_rmsnorm_triton.py) stores is computed
// per element and rotated without being written. Every step of that kernel is
// a BF16 operation, so the row's sum of squares depends on its reduction tree.
// The tree here is the one Triton 3.8 generates for it (read from its PTX and
// SASS on B300): 256 threads hold elements 8t .. 8t + 7 and 2048 + 8t .. of a
// row padded to 4096; a thread sums its squares as packed pairs, pairs two
// apart first; a warp folds its lanes by shfl.bfly 16 .. 1 and the eight warp
// sums fold by bfly 4, 2, 1. A reference warp w therefore reduces rotation
// groups w and w + 8, which are two warps of this kernel: its lanes exchange
// the per-thread partial sums through shared memory, the first warp rebuilds
// the tree and hands the row's sum to the second. The mean is that kernel's
// multiply by the rounded 1 / K. The rotation and the quantization are those
// of convrot_fp8_rotate_quantize_quad_any_width_kernel.

#pragma once

#include "convrot_fp8_rotate_norm.cuh"
#include "convrot_fp8_rotate_quad.cuh"

namespace sglang {

namespace convrot_fp8::rmsnorm {

using norm::add_bf16x2;
using norm::bf16x2_rn;
using norm::mul_bf16x2;
using packed::u64;

constexpr int kRowWidth = 3840;
constexpr int kGroups = kRowWidth / 256;
constexpr int kWarps = 2;
constexpr int kThreads = 32 * kWarps;
constexpr int kKernelId = 18;
// The same kernel forming 1 + scale from a raw modulation (Prologue::kRmsNormOnePlusScale).
constexpr int kKernelIdOnePlus = 19;
// BF16 1.0 in both halves of a pair word.
constexpr uint32_t kOnes2 = 0x3f803f80u;

// The reference's block: next_power_of_2(K) elements over 256 threads of 8 contiguous elements.
constexpr int kReferenceHalf = 2048;
constexpr int kReferenceThreads = 256;
static_assert(
    kRowWidth > kReferenceHalf && kRowWidth <= 2 * kReferenceHalf && 4 * kGroups <= kThreads,
    "the reduction below is the reference's tree only for a row padded to 4096");

// fp32(1 / 3840) rounded to nearest: the reference's div.full.f32 by the constant width is assembled as this multiply.
constexpr uint32_t kReciprocalWidthBits = 0x39888889u;

SGL_DEVICE float rsqrt_approx_ftz(float a) {
  float d;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(d) : "f"(a));
  return d;
}

// The packed sum of the squares of eight consecutive elements held as four
// BF16 pair words: (even positions, odd positions), pairs two apart first.
SGL_DEVICE uint32_t squares8(const uint32_t* w) {
  return add_bf16x2(
      add_bf16x2(mul_bf16x2(w[0], w[0]), mul_bf16x2(w[1], w[1])),
      add_bf16x2(mul_bf16x2(w[2], w[2]), mul_bf16x2(w[3], w[3])));
}

// One row per 64-thread block, on a grid of (rows per scale row, scale rows):
// block (i, b) is row b * rows_per_mod + i of x and takes row b of mod_scale
// (rows at mod_row_stride elements). eps2 is the BF16 epsilon in both halves of
// a pair word.
// StoreInput also writes the BF16 tensor the prologue computes to `normed`; it
// is test introspection.
// OnePlus takes mod_scale as a raw modulation and multiplies by the BF16
// 1 + mod_scale that aten::add would have stored.
// Registers under the module's flags (sm_103a): 100, 98 with StoreInput, of
// the 128 that eight 64-thread blocks per SM leave.
template <int MinBlocks, bool StoreInput, bool OnePlus>
__global__ void __launch_bounds__(kThreads, MinBlocks) convrot_fp8_rmsnorm_scale_rotate_quantize_kernel(
    const __nv_bfloat16* __restrict__ x,
    fp8_e4m3_t* __restrict__ x_q,
    float* __restrict__ row_scale,
    const __nv_bfloat16* __restrict__ norm_weight,
    const __nv_bfloat16* __restrict__ mod_scale,
    int rows_per_mod,
    int mod_row_stride,
    uint32_t eps2,
    __nv_bfloat16* __restrict__ normed) {
  // partial[h][t]: reference thread t's packed sum over its eight elements of half h of the padded row.
  __shared__ __align__(16) uint32_t partial[2][kReferenceThreads];
  __shared__ uint32_t row_sum;
  __shared__ float warp_amax[kWarps];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lane4 = tid & 3;
  const int group = tid >> 2;
  const bool in_row = group < kGroups;
  const int row = blockIdx.y * rows_per_mod + blockIdx.x;
  const size_t row_offset = static_cast<size_t>(row) * kRowWidth;
  const int lane_offset = group * 256 + lane4 * 64;

  // Lanes past the last group hold the zeros the reference pads the row with.
  uint32_t words[4][8] = {};
  if (in_row) {
    const __nv_bfloat16* src = x + row_offset + lane_offset;
#pragma unroll
    for (int s = 0; s < 4; s++)
      quad::ldg256(src + (s ^ lane4) * 16, words[s]);
  }

  // This lane's 64 elements are the eight-element runs of reference threads 8 * lane .. 8 * lane + 7 of its half.
#pragma unroll
  for (int s = 0; s < 4; s++) {
    *reinterpret_cast<uint2*>(&partial[warp][8 * lane + 2 * (s ^ lane4)]) =
        make_uint2(squares8(&words[s][0]), squares8(&words[s][4]));
  }
  __syncthreads();

  // The first warp rebuilds the tree and hands the row's sum to the second:
  // its lane 8q + w takes reference lanes 8q .. 8q + 7 of reference warp w,
  // whose bfly 16 and 8 partners are the lanes 16 and 8 away.
  if (warp == 0) {
    const int first = 32 * (lane & 7) + (lane & 24);
    const uint4 a0 = *reinterpret_cast<const uint4*>(&partial[0][first]);
    const uint4 a1 = *reinterpret_cast<const uint4*>(&partial[0][first + 4]);
    const uint4 b0 = *reinterpret_cast<const uint4*>(&partial[1][first]);
    const uint4 b1 = *reinterpret_cast<const uint4*>(&partial[1][first + 4]);
    const uint32_t halves[8] = {
        add_bf16x2(a0.x, b0.x),
        add_bf16x2(a0.y, b0.y),
        add_bf16x2(a0.z, b0.z),
        add_bf16x2(a0.w, b0.w),
        add_bf16x2(a1.x, b1.x),
        add_bf16x2(a1.y, b1.y),
        add_bf16x2(a1.z, b1.z),
        add_bf16x2(a1.w, b1.w)};
    // A reference thread's sum is even + odd; t[m] pairs the sums of reference lanes 2m and 2m + 1.
    uint32_t t[4];
#pragma unroll
    for (int m = 0; m < 4; m++) {
      const uint32_t even = __byte_perm(halves[2 * m], halves[2 * m + 1], 0x5410);
      const uint32_t odd = __byte_perm(halves[2 * m], halves[2 * m + 1], 0x7632);
      t[m] = add_bf16x2(even, odd);
    }
#pragma unroll
    for (int m = 0; m < 4; m++)
      t[m] = add_bf16x2(t[m], __shfl_xor_sync(0xffffffffu, t[m], 16));
#pragma unroll
    for (int m = 0; m < 4; m++)
      t[m] = add_bf16x2(t[m], __shfl_xor_sync(0xffffffffu, t[m], 8));
    // bfly 4, 2 and 1 pair lanes this thread holds; from here the low half carries the sum.
    uint32_t sum = add_bf16x2(add_bf16x2(t[0], t[2]), add_bf16x2(t[1], t[3]));
    sum = add_bf16x2(sum, sum >> 16);
    // The reference's lane l folds warp sum l % 8 by bfly 4, 2, 1.
    sum = add_bf16x2(sum, __shfl_xor_sync(0xffffffffu, sum, 4));
    sum = add_bf16x2(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
    sum = add_bf16x2(sum, __shfl_xor_sync(0xffffffffu, sum, 1));
    if (lane == 0) row_sum = sum;
  }
  __syncthreads();
  const uint32_t sum = row_sum;

  const float mean_square = mul_rn(__uint_as_float(sum << 16), __uint_as_float(kReciprocalWidthBits));
  const uint32_t biased = add_bf16x2(bf16x2_rn(mean_square, mean_square), eps2);
  const float rstd_fp32 = rsqrt_approx_ftz(__uint_as_float(biased << 16));
  const uint32_t rstd2 = bf16x2_rn(rstd_fp32, rstd_fp32);

  // bf16(bf16(bf16(x * rstd) * weight) * scale) per element, then digit 0 of
  // convrot_fp8_rotate_quantize_quad_any_width_kernel on it, sixteen elements
  // at a time: the words of x leave the registers as the rotated values enter
  // them. A lane past the last group keeps its zeros: a NaN rstd would reach
  // the row maximum.
  const __nv_bfloat16* wsrc = norm_weight + lane_offset;
  const __nv_bfloat16* ssrc = mod_scale + static_cast<size_t>(blockIdx.y) * mod_row_stride + lane_offset;
  const u64 m2 = packed::pack2(__float_as_uint(-2.f), __float_as_uint(-2.f));
  u64 value[4][8];
#pragma unroll
  for (int s = 0; s < 4; s++) {
    if (in_row) {
      uint32_t factor[8];
      quad::ldg256(wsrc + (s ^ lane4) * 16, factor);
#pragma unroll
      for (int k = 0; k < 8; k++)
        words[s][k] = mul_bf16x2(mul_bf16x2(words[s][k], rstd2), factor[k]);
      quad::ldg256(ssrc + (s ^ lane4) * 16, factor);
#pragma unroll
      for (int k = 0; k < 8; k++) {
        // One rounding of the exact sum; equal to aten::add's fp32 sum rounded to BF16 on every
        // BF16 scale (registered test).
        if constexpr (OnePlus) factor[k] = add_bf16x2(kOnes2, factor[k]);
        words[s][k] = mul_bf16x2(words[s][k], factor[k]);
      }
      if constexpr (StoreInput) {
        __nv_bfloat16* dst = normed + row_offset + lane_offset + (s ^ lane4) * 16;
        *reinterpret_cast<uint4*>(dst) = make_uint4(words[s][0], words[s][1], words[s][2], words[s][3]);
        *reinterpret_cast<uint4*>(dst + 8) = make_uint4(words[s][4], words[s][5], words[s][6], words[s][7]);
      }
    }
    quad::first_stage<Prologue::kIdentity>(words[s], words[s], value[s], m2);
  }

  float amax = packed::warp_max(quad::rotate_and_amax(value, m2));
  if (lane == 0) warp_amax[warp] = amax;
  __syncthreads();
  // Past this barrier no thread reads x, norm_weight or mod_scale again.
  device::PDLTriggerSecondary<true>();
  amax = packed::warp_max(lane < kWarps ? warp_amax[lane] : 0.f);
  const float scale = (amax > 0.f) ? (amax / 448.f) : 1.f;
  const float inv_scale = 1.f / scale;
  if (tid == 0) row_scale[row] = scale;
  if (!in_row) return;
  quad::store_codes(value, inv_scale, x_q, row_offset + group * 256, lane4);
}

// The one row width the reduction above is written for (Z-Image), at the four-lane kernel's group width.
inline bool takes(int64_t K, int64_t group_size) {
  return K == kRowWidth && group_size == 256;
}

struct Operands {
  const bf16_t* x;  // [M, 3840], 32-byte aligned
  fp8_e4m3_t* x_q;  // [M, 3840]
  float* x_scale;   // [M]
  int32_t M;
  const bf16_t* norm_weight;  // [3840], 32-byte aligned
  const bf16_t* mod_scale;    // rows of 3840 at mod_row_stride elements, 32-byte aligned
  int32_t rows_per_mod;       // rows of x per scale row
  int32_t mod_row_stride;
  uint16_t eps_bf16;
  cudaStream_t stream;
  bf16_t* normed = nullptr;  // [M, 3840] when the prologue's tensor is asked for
  bool one_plus = false;     // mod_scale is the raw modulation: multiply by BF16 1 + mod_scale
};

template <bool StoreInput, bool OnePlus>
inline void launch_as(const Operands& op) {
  const uint32_t eps2 = static_cast<uint32_t>(op.eps_bf16) * 0x00010001u;
  const dim3 grid(op.rows_per_mod, op.M / op.rows_per_mod);
  host::LaunchKernel(grid, dim3(kThreads), op.stream)(
      convrot_fp8_rmsnorm_scale_rotate_quantize_kernel<8, StoreInput, OnePlus>,
      op.x,
      op.x_q,
      op.x_scale,
      op.norm_weight,
      op.mod_scale,
      op.rows_per_mod,
      op.mod_row_stride,
      eps2,
      op.normed);
}

inline void launch(const Operands& op) {
  if (op.normed != nullptr) {
    op.one_plus ? launch_as<true, true>(op) : launch_as<true, false>(op);
    return;
  }
  op.one_plus ? launch_as<false, true>(op) : launch_as<false, false>(op);
}

}  // namespace convrot_fp8::rmsnorm

}  // namespace sglang
