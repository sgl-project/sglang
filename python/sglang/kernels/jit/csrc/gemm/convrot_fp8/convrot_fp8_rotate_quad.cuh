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

// Group-256 rotate + per-row e4m3 quantize of convrot_fp8 for K = 12288 rows on
// CC 10.3: four lanes own one group, one 192-thread block per row. The fp32
// chain is the one of the register-resident kernel (convrot_fp8_entry.cuh) and
// of the packed-pair kernel; a quartet's sum is formed in a lane-permuted order
// that differs only by commuting the operands of an add. The first three
// radix-4 stages stay in registers, the last exchanges one pair per lane, and
// the row maximum is one redux per warp and one over the six warps. A second
// kernel runs the same schedule with the row width as an argument.

#pragma once

#include "convrot_fp8_rotate_packed.cuh"

namespace sglang {

namespace convrot_fp8::quad {

using packed::u64;

constexpr int kRowWidth = 12288;
constexpr int kThreads = kRowWidth / 256 * 4;
constexpr int kWarps = kThreads / 32;
constexpr int kKernelId = 4;  // lanes per group

// The fewest rows from which a four-lane kernel was the fastest rotate, per
// prologue (indexed by Prologue); kNever where it lost, was level or was not
// measured.
constexpr int32_t kNever = INT32_MAX;
using MinRows = int32_t[4];

// Measured on B300 against the packed-pair kernel, rotate alone: faster at
// M = 256 .. 8192 in the identity form; with the GELU prologue faster at
// M = 2048, 4096 and 8192, slower at 256 and 512 and level at 1024; with the
// SiLU-mul prologue faster at M = 2048, 4096 and 8192, level at 1024 and
// slower at 256 and 512. Its fast-math form was not measured here.
constexpr MinRows kMinRows = {256, 2048, 2048, kNever};

inline bool takes(int32_t M, int32_t K, Prologue prologue) {
  return K == kRowWidth && M >= kMinRows[static_cast<int>(prologue)];
}

// Coherent 256-bit load; the address must be 32-byte aligned.
SGL_DEVICE void ldg256(const void* p, uint32_t (&w)[8]) {
  asm volatile("ld.global.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
               : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]), "=r"(w[4]), "=r"(w[5]), "=r"(w[6]), "=r"(w[7])
               : "l"(p));
}

SGL_DEVICE uint4 select4(bool choose_b, uint4 a, uint4 b) {
  return make_uint4(choose_b ? b.x : a.x, choose_b ? b.y : a.y, choose_b ? b.z : a.z, choose_b ? b.w : a.w);
}

// Digit 0 on the sixteen elements of one 256-bit load, as eight packed pairs;
// up_words is the second input of a gated prologue.
template <Prologue Pre>
SGL_DEVICE void first_stage(const uint32_t (&words)[8], const uint32_t (&up_words)[8], u64 (&value)[8], u64 m2) {
#pragma unroll
  for (int q = 0; q < 4; q++) {
    const uint32_t w0 = words[2 * q];
    const uint32_t w1 = words[2 * q + 1];
    uint32_t b0 = w0 << 16, b1 = w0 & 0xffff0000u, b2 = w1 << 16, b3 = w1 & 0xffff0000u;
    if constexpr (Pre != Prologue::kIdentity) {
      const uint32_t u0 = up_words[2 * q];
      const uint32_t u1 = up_words[2 * q + 1];
      b0 = prologue_bits<Pre>(b0, u0 << 16);
      b1 = prologue_bits<Pre>(b1, u0 & 0xffff0000u);
      b2 = prologue_bits<Pre>(b2, u1 << 16);
      b3 = prologue_bits<Pre>(b3, u1 & 0xffff0000u);
    }
    // Digit 0: the sum is scalar, flush-to-zero under the module's flags like the packed forms.
    const float sum = (__uint_as_float(b0) + __uint_as_float(b1)) + (__uint_as_float(b2) + __uint_as_float(b3));
    const u64 sum2 = packed::pack2(__float_as_uint(sum), __float_as_uint(sum));
    value[2 * q] = packed::fma2(m2, packed::pack2(b3, b2), sum2);
    value[2 * q + 1] = packed::fma2(m2, packed::pack2(b1, b0), sum2);
  }
}

// Digits 1 to 3 (the last one across the four lanes of a group), the 1/16
// scale, and this thread's maximum of its 64 rotated values.
SGL_DEVICE float rotate_and_amax(u64 (&value)[4][8], u64 m2) {
#pragma unroll
  for (int s = 0; s < 4; s++)
#pragma unroll
    for (int b = 0; b < 2; b++)
      packed::quartet(value[s][b], value[s][b + 2], value[s][b + 4], value[s][b + 6], m2);
#pragma unroll
  for (int k = 0; k < 8; k++)
    packed::quartet(value[0][k], value[1][k], value[2][k], value[3][k], m2);

#pragma unroll
  for (int s = 1; s < 4; s++)
#pragma unroll
    for (int k = 0; k < 8; k++)
      value[s][k] = __shfl_xor_sync(0xffffffffu, value[s][k], s);

  const u64 k16 = packed::pack2(__float_as_uint(0.0625f), __float_as_uint(0.0625f));
  float local_max[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < 8; k++) {
    packed::quartet(value[0][k], value[1][k], value[2][k], value[3][k], m2);
#pragma unroll
    for (int s = 0; s < 4; s++) {
      value[s][k] = packed::mul2(value[s][k], k16);
      float lo, hi;
      packed::unpack2(value[s][k], lo, hi);
      local_max[s] = packed::max3_abs(local_max[s], lo, hi);
    }
  }

  const float local_max01 = packed::max3_abs(local_max[0], local_max[1], 0.f);
  const float local_max23 = packed::max3_abs(local_max[2], local_max[3], 0.f);
  return packed::max3_abs(local_max01, local_max23, 0.f);
}

// The e4m3 codes of this thread's 64 values, to its four 16-byte runs of the
// group at group_offset bytes into x_q.
SGL_DEVICE void store_codes(u64 (&value)[4][8], float inv_scale, fp8_e4m3_t* x_q, size_t group_offset, int lane4) {
  const u64 inv2 = packed::pack2(__float_as_uint(inv_scale), __float_as_uint(inv_scale));
  uint4 code[4];
#pragma unroll
  for (int s = 0; s < 4; s++) {
    uint32_t c[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float a_lo, a_hi, b_lo, b_hi;
      packed::unpack2(packed::mul2(value[s][2 * i], inv2), a_lo, a_hi);
      packed::unpack2(packed::mul2(value[s][2 * i + 1], inv2), b_lo, b_hi);
      c[i] = packed::e4m3x2_rn_satfinite(a_lo, a_hi) | (packed::e4m3x2_rn_satfinite(b_lo, b_hi) << 16);
    }
    code[s] = make_uint4(c[0], c[1], c[2], c[3]);
  }

  uint8_t* dst = reinterpret_cast<uint8_t*>(x_q) + group_offset + lane4 * 16;
  const bool bit0 = (lane4 & 1) != 0;
  const uint4 p0 = select4(bit0, code[0], code[1]);
  const uint4 p1 = select4(bit0, code[1], code[0]);
  const uint4 p2 = select4(bit0, code[2], code[3]);
  const uint4 p3 = select4(bit0, code[3], code[2]);
  const bool bit1 = (lane4 & 2) != 0;
  *reinterpret_cast<uint4*>(dst + 0 * 64) = select4(bit1, p0, p2);
  *reinterpret_cast<uint4*>(dst + 1 * 64) = select4(bit1, p1, p3);
  *reinterpret_cast<uint4*>(dst + 2 * 64) = select4(bit1, p2, p0);
  *reinterpret_cast<uint4*>(dst + 3 * 64) = select4(bit1, p3, p1);
}

// EarlyTrigger and Pre as in the packed-pair kernel.
// Registers under the module's flags (sm_103a): 78, 80 with the GELU or a
// gated prologue, of the 85 that four 192-thread blocks per SM leave.
template <int MinBlocks, Prologue Pre, bool EarlyTrigger>
__global__ void __launch_bounds__(kThreads, MinBlocks) convrot_fp8_rotate_quantize_quad_kernel(
    const __nv_bfloat16* __restrict__ x,
    fp8_e4m3_t* __restrict__ x_q,
    float* __restrict__ row_scale,
    const __nv_bfloat16* __restrict__ x_up,
    int in_row_stride) {
  __shared__ float warp_amax[kWarps];
  device::PDLTriggerSecondary<EarlyTrigger>();

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lane4 = tid & 3;
  const int group = tid >> 2;
  const size_t group_offset = static_cast<size_t>(blockIdx.x) * kRowWidth + group * 256;

  const size_t in_offset = is_gated(Pre) ? static_cast<size_t>(blockIdx.x) * in_row_stride + group * 256 + lane4 * 64
                                         : group_offset + lane4 * 64;
  uint32_t words[4][8];
  const __nv_bfloat16* src = x + in_offset;
#pragma unroll
  for (int s = 0; s < 4; s++)
    ldg256(src + (s ^ lane4) * 16, words[s]);
  uint32_t up_words[4][8] = {};
  if constexpr (is_gated(Pre)) {
#pragma unroll
    for (int s = 0; s < 4; s++)
      ldg256(x_up + in_offset + (s ^ lane4) * 16, up_words[s]);
  }

  const u64 m2 = packed::pack2(__float_as_uint(-2.f), __float_as_uint(-2.f));
  u64 value[4][8];
#pragma unroll
  for (int s = 0; s < 4; s++)
    first_stage<Pre>(words[s], up_words[s], value[s], m2);

  float amax = packed::warp_max(rotate_and_amax(value, m2));
  if (lane == 0) warp_amax[warp] = amax;
  __syncthreads();
  if constexpr (!EarlyTrigger) device::PDLTriggerSecondary<true>();
  amax = packed::warp_max(lane < kWarps ? warp_amax[lane] : 0.f);
  const float scale = (amax > 0.f) ? (amax / 448.f) : 1.f;
  const float inv_scale = 1.f / scale;
  if (tid == 0) row_scale[blockIdx.x] = scale;
  store_codes(value, inv_scale, x_q, group_offset, lane4);
}

template <Prologue Pre, bool EarlyTrigger>
void launch(const packed::Operands& op) {
  host::LaunchKernel(dim3(op.M), dim3(kThreads), op.stream)(
      convrot_fp8_rotate_quantize_quad_kernel<4, Pre, EarlyTrigger>,
      op.x,
      op.x_q,
      op.x_scale,
      op.x_up,
      op.in_row_stride);
}

constexpr int kAnyWidthKernelId = 6;  // four lanes per group, the row width an argument
constexpr int kAnyWidthMaxThreads = 384;
constexpr int kAnyWidthMaxWarps = kAnyWidthMaxThreads / 32;

// The fewest rows from which convrot_fp8_rotate_quantize_quad_any_width_kernel
// was the fastest rotate at K.
struct AnyWidthRoute {
  int32_t K;
  MinRows min_rows;
};

// Measured on B300, rotate alone, M = 1 to 32760, against the register-resident
// kernel and against the packed-pair kernel at the K that one takes; kNever
// where this kernel lost or was level at every M. At K = 12288 the kernel
// above is 1 to 4 percent faster. Any other K is not measured. K = 2048, 4096
// and 8192 were measured at M = 512 to 8192 (K = 3072 is level there, the
// GELU prologue slower at all four). K = 5376, 7168 and 14336 were measured
// to M = 37760 or more in the identity form; no model runs the GELU prologue
// there and it stays unrouted. The gated prologues were measured at K = 10240
// (fast-math SiLU-mul: packed-pair wins at every M) and at K = 14336
// (SiLU-mul only: faster from M = 2048, slower at 1024).
constexpr AnyWidthRoute kAnyWidthRoutes[] = {
    {2048, {3072, kNever, kNever, kNever}},
    {3840, {2, 4096, kNever, kNever}},
    {4096, {1536, kNever, kNever, kNever}},
    {5120, {2048, kNever, kNever, kNever}},
    {5376, {1, kNever, kNever, kNever}},
    {6144, {1024, kNever, kNever, kNever}},
    {7168, {1024, kNever, kNever, kNever}},
    {8192, {512, kNever, kNever, kNever}},
    {10240, {512, kNever, kNever, kNever}},
    {13824, {1, 512, kNever, kNever}},
    {14336, {512, kNever, 2048, kNever}},
    {16384, {256, kNever, kNever, kNever}},
    {18432, {1, 2048, kNever, kNever}},
    {24576, {1, 256, kNever, kNever}},
};

constexpr bool any_width_routes_fit_the_launch_bound() {
  for (const AnyWidthRoute& route : kAnyWidthRoutes) {
    if (route.K % 256 != 0 || route.K / 256 * 4 > kAnyWidthMaxThreads) return false;
  }
  return true;
}
static_assert(any_width_routes_fit_the_launch_bound(), "a routed K needs more threads than the kernel may launch");

inline bool takes_any_width(int32_t M, int32_t K, Prologue prologue) {
  for (const AnyWidthRoute& route : kAnyWidthRoutes) {
    if (route.K == K) return M >= route.min_rows[static_cast<int>(prologue)];
  }
  return false;
}

// The kernel above with the row width and its group count as arguments: a row
// is one block of ceil(4 * groups / 32) warps. Lanes past the last group
// rotate zeros (GELU(0) = 0, so they leave the row maximum alone) and store
// nothing.
// Registers under the module's flags (sm_103a): 78, 80 with the GELU or a
// gated prologue, of the 85 that two 384-thread blocks per SM leave.
template <int MinBlocks, Prologue Pre, bool EarlyTrigger>
__global__ void __launch_bounds__(kAnyWidthMaxThreads, MinBlocks) convrot_fp8_rotate_quantize_quad_any_width_kernel(
    const __nv_bfloat16* __restrict__ x,
    fp8_e4m3_t* __restrict__ x_q,
    float* __restrict__ row_scale,
    int K,
    int groups,
    const __nv_bfloat16* __restrict__ x_up,
    int in_row_stride) {
  __shared__ float warp_amax[kAnyWidthMaxWarps];
  device::PDLTriggerSecondary<EarlyTrigger>();

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warps = blockDim.x >> 5;
  const int lane4 = tid & 3;
  const int group = tid >> 2;
  const bool in_row = group < groups;
  const size_t group_offset = static_cast<size_t>(blockIdx.x) * K + group * 256;

  const size_t in_offset = is_gated(Pre) ? static_cast<size_t>(blockIdx.x) * in_row_stride + group * 256 + lane4 * 64
                                         : group_offset + lane4 * 64;
  uint32_t words[4][8] = {};
  uint32_t up_words[4][8] = {};
  if (in_row) {
    const __nv_bfloat16* src = x + in_offset;
#pragma unroll
    for (int s = 0; s < 4; s++)
      ldg256(src + (s ^ lane4) * 16, words[s]);
    if constexpr (is_gated(Pre)) {
#pragma unroll
      for (int s = 0; s < 4; s++)
        ldg256(x_up + in_offset + (s ^ lane4) * 16, up_words[s]);
    }
  }

  const u64 m2 = packed::pack2(__float_as_uint(-2.f), __float_as_uint(-2.f));
  u64 value[4][8];
#pragma unroll
  for (int s = 0; s < 4; s++)
    first_stage<Pre>(words[s], up_words[s], value[s], m2);

  float amax = packed::warp_max(rotate_and_amax(value, m2));
  if (lane == 0) warp_amax[warp] = amax;
  __syncthreads();
  if constexpr (!EarlyTrigger) device::PDLTriggerSecondary<true>();
  amax = packed::warp_max(lane < warps ? warp_amax[lane] : 0.f);
  const float scale = (amax > 0.f) ? (amax / 448.f) : 1.f;
  const float inv_scale = 1.f / scale;
  if (tid == 0) row_scale[blockIdx.x] = scale;
  if (!in_row) return;
  store_codes(value, inv_scale, x_q, group_offset, lane4);
}

template <Prologue Pre, bool EarlyTrigger>
void launch_any_width(const packed::Operands& op) {
  const int groups = op.K / 256;
  const int warps = (4 * groups + 31) / 32;
  host::LaunchKernel(dim3(op.M), dim3(32 * warps), op.stream)(
      convrot_fp8_rotate_quantize_quad_any_width_kernel<2, Pre, EarlyTrigger>,
      op.x,
      op.x_q,
      op.x_scale,
      op.K,
      groups,
      op.x_up,
      op.in_row_stride);
}

}  // namespace convrot_fp8::quad

}  // namespace sglang
