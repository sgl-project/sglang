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

// Group-256 rotate + per-row e4m3 quantize of convrot_fp8 on packed fp32 pairs
// (sm_100+ f32x2 instructions), built for CC 10.3 only. Element for element it
// is the fp32 chain of the register-resident kernel in convrot_fp8_entry.cuh:
// four radix-4 stages (S = (x0 + x1) + (x2 + x3), y_d = fma(-2, x_{3-d}, S),
// lowest digit first), v *= 1/16, scale = amax / 448 (1 for a zero row),
// codes = cvt.rn.satfinite.e4m3x2(v * (1 / scale)). Only the schedule differs:
//  * register pair k holds in-group position p of two groups (ga in the low
//    half, gb in the high half), so each packed op is the scalar op on the
//    same operands;
//  * a half-warp (16 lanes) owns P pairs of groups. Lane t first holds
//    positions 16t + i (digits 0 and 1 in registers); a shared-memory
//    transpose gives it positions t + 16j for digits 2 and 3, so the
//    transform needs no shuffles;
//  * the codes return through a shared-memory byte transpose for 16-byte
//    stores.

#pragma once

#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>

#include "convrot_fp8_prologue.cuh"
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace sglang {

namespace convrot_fp8::packed {

using u64 = unsigned long long;

// Exchange buffer of a half-warp: 16 rows x 16 slots of 8 B, row stride 144 B
// (16 B of padding), slot (row i, col c) at 144 i + 8 c. Writes (fixed row, 16
// lanes) cover 128 contiguous bytes and the 16-B reads of one row by 8 lanes
// hit bank groups (9 row + k) mod 8: both conflict-free.
constexpr int kExchRow = 144;
constexpr int kExchBytesPerUnit = 16 * kExchRow;
// Code buffer of a half-warp: u16 code pairs, row j = positions 16 j .. 16 j + 15
// at 48 j (32 B + 16 B of padding); the second half-warp's buffer is skewed by
// 64 B so the two halves' u16 stores use disjoint banks.
constexpr int kByteRow = 48;
constexpr int kByteBufStride = 16 * kByteRow + 64;
constexpr int kWarpSmem = 2 * kExchBytesPerUnit + 2 * kByteBufStride;
constexpr int kMaxWarpsPerBlock = 16;
constexpr int kElemsPerWarp = 1024;  // P = 1: a warp holds two pairs of 256-groups

SGL_DEVICE u64 pack2(uint32_t lo, uint32_t hi) {
  u64 r;
  asm("mov.b64 %0, {%1, %2};" : "=l"(r) : "r"(lo), "r"(hi));
  return r;
}
SGL_DEVICE void unpack2(u64 v, float& lo, float& hi) {
  asm("mov.b64 {%0, %1}, %2;" : "=f"(lo), "=f"(hi) : "l"(v));
}
// The module is built with --use_fast_math, under which the scalar butterfly,
// 1/16 and 1/scale multiplies of the register-resident kernel are the
// flush-to-zero forms; the packed ops name the same forms, so both kernels
// flush the same operands and agree on subnormal rows as well.
SGL_DEVICE u64 add2(u64 a, u64 b) {
  u64 d;
  asm("add.rn.ftz.f32x2 %0, %1, %2;" : "=l"(d) : "l"(a), "l"(b));
  return d;
}
SGL_DEVICE u64 fma2(u64 a, u64 b, u64 c) {
  u64 d;
  asm("fma.rn.ftz.f32x2 %0, %1, %2, %3;" : "=l"(d) : "l"(a), "l"(b), "l"(c));
  return d;
}
SGL_DEVICE u64 mul2(u64 a, u64 b) {
  u64 d;
  asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(d) : "l"(a), "l"(b));
  return d;
}
SGL_DEVICE float max3_abs(float a, float b, float c) {
  float d;
  asm("max.abs.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
  return d;
}
// A maximum of absolute values is never NaN and orders like its bit pattern.
SGL_DEVICE float warp_max(float a) {
  return __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(a)));
}
// Two fp32 -> two e4m3 bytes (lo in the low byte), round to nearest even,
// saturating; the instruction takes the high element first.
SGL_DEVICE uint32_t e4m3x2_rn_satfinite(float lo, float hi) {
  uint16_t packed;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(hi), "f"(lo));
  return packed;
}
// 32 bytes per instruction: the address must be 32-byte aligned, and the
// non-coherent path needs every producer of x to have completed (the kernel
// is never launched as a programmatic dependent).
SGL_DEVICE void ldg256(const void* p, uint32_t (&w)[8]) {
  asm("ld.global.nc.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]), "=r"(w[4]), "=r"(w[5]), "=r"(w[6]), "=r"(w[7])
      : "l"(p));
}

// One radix-4 butterfly on a quartet of packed pairs (digit values 0..3).
SGL_DEVICE void quartet(u64& a0, u64& a1, u64& a2, u64& a3, u64 m2) {
  const u64 S = add2(add2(a0, a1), add2(a2, a3));
  const u64 y0 = fma2(m2, a3, S);
  const u64 y1 = fma2(m2, a2, S);
  const u64 y2 = fma2(m2, a1, S);
  const u64 y3 = fma2(m2, a0, S);
  a0 = y0;
  a1 = y1;
  a2 = y2;
  a3 = y3;
}

// Stages over index bits {0,1} then {2,3} of a 16-entry array (two consecutive digits).
SGL_DEVICE void two_stages(u64 (&v)[16], u64 m2) {
#pragma unroll
  for (int a = 0; a < 4; a++)
    quartet(v[4 * a], v[4 * a + 1], v[4 * a + 2], v[4 * a + 3], m2);
#pragma unroll
  for (int b = 0; b < 4; b++)
    quartet(v[b], v[b + 4], v[b + 8], v[b + 12], m2);
}

// Digits 0 and 1 of a unit in registers, the shared-memory transpose, digits 2
// and 3 and the 1/16 scale; returns amax folded with this thread's values.
SGL_DEVICE float rotate_unit(u64 (&v)[16], uint8_t* xsm, int t, u64 m2, u64 k16, float amax) {
  two_stages(v, m2);  // digits 0, 1

  // Transpose through shared memory: slot (row i, col t) <- position 16t + i.
  __syncwarp();
#pragma unroll
  for (int i = 0; i < 16; i++) {
    *reinterpret_cast<u64*>(xsm + i * kExchRow + 8 * t) = v[i];
  }
  __syncwarp();
#pragma unroll
  for (int k = 0; k < 8; k++) {
    const ulonglong2 q = *reinterpret_cast<const ulonglong2*>(xsm + t * kExchRow + 16 * k);
    v[2 * k] = q.x;
    v[2 * k + 1] = q.y;
  }
  // Lane t now holds positions t + 16j, j = 0..15.
  two_stages(v, m2);  // digits 2, 3
#pragma unroll
  for (int j = 0; j < 16; j++) {
    v[j] = mul2(v[j], k16);
    float lo, hi;
    unpack2(v[j], lo, hi);
    amax = max3_abs(amax, lo, hi);
  }
  return amax;
}

// The e4m3 codes of a unit through the shared-memory byte transpose, as two 16-byte stores.
SGL_DEVICE void store_code_pairs(u64 (&v)[16], u64 inv2, uint8_t* bsm, uint8_t* qrow, int ga, int gb, int t) {
#pragma unroll
  for (int j = 0; j < 16; j++) {
    float lo, hi;
    unpack2(mul2(v[j], inv2), lo, hi);
    const uint32_t c2 = e4m3x2_rn_satfinite(lo, hi);
    *reinterpret_cast<uint16_t*>(bsm + j * kByteRow + 2 * t) = static_cast<uint16_t>(c2);
  }
  __syncwarp();
  // Lane t gathers positions 16t .. 16t + 15 (row t).
  const uint4 c0 = *reinterpret_cast<const uint4*>(bsm + t * kByteRow);
  const uint4 c1 = *reinterpret_cast<const uint4*>(bsm + t * kByteRow + 16);
  uint4 oa, ob;
  oa.x = __byte_perm(c0.x, c0.y, 0x6420);
  oa.y = __byte_perm(c0.z, c0.w, 0x6420);
  oa.z = __byte_perm(c1.x, c1.y, 0x6420);
  oa.w = __byte_perm(c1.z, c1.w, 0x6420);
  ob.x = __byte_perm(c0.x, c0.y, 0x7531);
  ob.y = __byte_perm(c0.z, c0.w, 0x7531);
  ob.z = __byte_perm(c1.x, c1.y, 0x7531);
  ob.w = __byte_perm(c1.z, c1.w, 0x7531);
  *reinterpret_cast<uint4*>(qrow + ga * 256 + 16 * t) = oa;
  *reinterpret_cast<uint4*>(qrow + gb * 256 + 16 * t) = ob;
}

// Block = 32 * W threads, one row per block: unit (half-warp) u = 2 * warp +
// (lane >> 4) owns group pairs u * P .. u * P + P - 1 of the row, pair q =
// groups (2q, 2q + 1). The launcher only takes K == 1024 * P * W, so every
// group slot lies inside the row and no load or store is guarded.
// EarlyTrigger as in the register-resident kernel: at entry when the op's own
// GEMM follows, else behind the barrier, past which no thread reads x.
// Pre is the prologue of the register-resident kernel; a gated one reads its
// rows of x and x_up at in_row_stride elements.
// Registers under the module's flags (sm_103a) at P = 1, the one value the
// launcher runs: 60, 64 with the GELU or a gated prologue.
template <int P, int MinBlocks, Prologue Pre, bool EarlyTrigger, bool PrefetchWeight = false>
__global__ void __launch_bounds__(512, MinBlocks) convrot_fp8_rotate_quantize_packed_kernel(
    const __nv_bfloat16* __restrict__ x,
    fp8_e4m3_t* __restrict__ x_q,
    float* __restrict__ row_scale,
    int K,
    int rows,
    const fp8_e4m3_t* __restrict__ weight,
    int64_t weight_rows,
    const __nv_bfloat16* __restrict__ x_up,
    int in_row_stride) {
  extern __shared__ __align__(128) uint8_t smem[];  // kWarpSmem per warp
  __shared__ float warp_amax[kMaxWarpsPerBlock];
  device::PDLTriggerSecondary<EarlyTrigger>();

  if constexpr (PrefetchWeight) {
    // CTAs past the rows hint every other row of the GEMM's weight into L2 and leave: every
    // GEMM CTA then finds half of its weight panel there.
    if (blockIdx.x >= rows) {
      const int64_t n_half = weight_rows / 2;
      const int64_t stride = static_cast<int64_t>(gridDim.x - rows) * blockDim.x;
      for (int64_t j = static_cast<int64_t>(blockIdx.x - rows) * blockDim.x + threadIdx.x; j < n_half; j += stride) {
        const uint8_t* row = reinterpret_cast<const uint8_t*>(weight) + (2 * j + 1) * static_cast<int64_t>(K);
        for (int off = 0; off < K; off += 32768) {
          const int n = K - off < 32768 ? K - off : 32768;
          asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(row + off), "r"((uint32_t)n) : "memory");
        }
      }
      return;
    }
  }

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int W = blockDim.x >> 5;
  const int h = lane >> 4;
  const int t = lane & 15;
  uint8_t* xsm = smem + warp * kWarpSmem + h * kExchBytesPerUnit;
  uint8_t* bsm = smem + warp * kWarpSmem + 2 * kExchBytesPerUnit + h * kByteBufStride;
  const int pr0 = (warp * 2 + h) * P;

  const u64 m2 = pack2(__float_as_uint(-2.f), __float_as_uint(-2.f));
  const u64 k16 = pack2(__float_as_uint(0.0625f), __float_as_uint(0.0625f));

  const int row = blockIdx.x;
  const size_t in_row = (size_t)row * (is_gated(Pre) ? in_row_stride : K);
  const __nv_bfloat16* xrow = x + in_row;
  uint32_t wa[P][8], wb[P][8];
  uint32_t ua[P][8] = {}, ub[P][8] = {};
#pragma unroll
  for (int s = 0; s < P; s++) {
    const int ga = 2 * (pr0 + s), gb = ga + 1;
    ldg256(xrow + ga * 256 + 16 * t, wa[s]);
    ldg256(xrow + gb * 256 + 16 * t, wb[s]);
    if constexpr (is_gated(Pre)) {
      ldg256(x_up + in_row + ga * 256 + 16 * t, ua[s]);
      ldg256(x_up + in_row + gb * 256 + 16 * t, ub[s]);
    }
  }

  u64 v[P][16];
  float amax = 0.f;
#pragma unroll
  for (int s = 0; s < P; s++) {
    // bf16 -> fp32 (exact): word k holds positions 16t + 2k (low half) and 16t + 2k + 1.
#pragma unroll
    for (int k = 0; k < 8; k++) {
      uint32_t a0 = wa[s][k] << 16, a1 = wa[s][k] & 0xffff0000u;
      uint32_t b0 = wb[s][k] << 16, b1 = wb[s][k] & 0xffff0000u;
      if constexpr (Pre != Prologue::kIdentity) {
        a0 = prologue_bits<Pre>(a0, ua[s][k] << 16);
        a1 = prologue_bits<Pre>(a1, ua[s][k] & 0xffff0000u);
        b0 = prologue_bits<Pre>(b0, ub[s][k] << 16);
        b1 = prologue_bits<Pre>(b1, ub[s][k] & 0xffff0000u);
      }
      v[s][2 * k] = pack2(a0, b0);
      v[s][2 * k + 1] = pack2(a1, b1);
    }
    amax = rotate_unit(v[s], xsm, t, m2, k16, amax);
  }

  amax = warp_max(amax);
  if (W > 1) {
    if (lane == 0) warp_amax[warp] = amax;
    __syncthreads();
    if constexpr (!EarlyTrigger) device::PDLTriggerSecondary<true>();
    amax = warp_max(lane < W ? warp_amax[lane] : 0.f);
  }
  const float scale = (amax > 0.f) ? (amax / 448.f) : 1.f;
  const float inv_scale = 1.f / scale;
  if (threadIdx.x == 0) row_scale[row] = scale;
  const u64 inv2 = pack2(__float_as_uint(inv_scale), __float_as_uint(inv_scale));
  uint8_t* qrow = reinterpret_cast<uint8_t*>(x_q) + (size_t)row * K;

#pragma unroll
  for (int s = 0; s < P; s++) {
    const int ga = 2 * (pr0 + s), gb = ga + 1;
    // u16 code pair (ga low byte, gb high byte) of position p = t + 16j: row j, slot t.
    if (s > 0) __syncwarp();  // the previous pair's reads of bsm are done
    store_code_pairs(v[s], inv2, bsm, qrow, ga, gb, t);
  }
}

constexpr int kKernelId = 1;
// The same kernel with the CTAs that hint the GEMM's weight into L2 on its grid.
constexpr int kKernelIdWithWeightHint = kKernelId | 8;

// The 256-bit loads of the CC 10.3 rotate kernels fault on an x that is only
// 16-byte aligned.
inline bool aligned32(const void* x) {
  return (reinterpret_cast<uintptr_t>(x) & 31) == 0;
}

// Measured on B300 against the register-resident kernel at exactly these K
// (M = 1 to 4096 or more, identity and GELU forms; the four-lane kernels take
// the rows they are faster on first). Any other K keeps the register-resident
// kernel until it is measured; the launcher has no remainder warp for a K off
// 1024. A gated prologue was measured at the FFN widths of the models that
// have one: SiLU-mul at K = 12288 and 14336 (M = 1 to 64512, faster than the
// register-resident kernel throughout), its fast-math form at K = 10240.
// K = 7168 and 14336 were not measured with the GELU prologue.
inline bool takes(int32_t K, Prologue prologue) {
  if (prologue == Prologue::kSiluMul) return K == 12288 || K == 14336;
  if (prologue == Prologue::kSiluMulFast) return K == 10240;
  if (K == 7168 || K == 14336) return prologue == Prologue::kIdentity;
  switch (K) {
    case 1024:
    case 2048:
    case 3072:
    case 4096:
    case 5120:
    case 6144:
    case 8192:
    case 10240:
    case 12288:
    case 16384:
      return true;
    default:
      return false;
  }
}

struct Operands {
  const bf16_t* x;  // [M, K], 32-byte aligned
  fp8_e4m3_t* x_q;  // [M, K]
  float* x_scale;   // [M]
  int32_t M;
  int32_t K;
  cudaStream_t stream;
  DLDevice device;
  const fp8_e4m3_t* weight = nullptr;  // [weight_rows, K] of the GEMM that follows, or null
  int64_t weight_rows = 0;
  const bf16_t* x_up = nullptr;  // second input of a gated prologue, rows at in_row_stride like x
  int32_t in_row_stride = 0;     // elements; read by a gated prologue only
};

// Measured on B300 at (M, K, N) = (1, 3072, 18432), (8, 3072, 18432) and
// (6, 3072, 12288): few rows of K = 3072 and a weight of 32 MiB or more, in
// front of the op's own GEMM and without the GELU prologue (the one form built).
inline bool prefetches_weight(const Operands& op, Prologue prologue, bool gemm_follows) {
  return prologue == Prologue::kIdentity && gemm_follows && op.weight != nullptr && op.M <= 8 && op.K == 3072 &&
         op.weight_rows * op.K >= (int64_t{32} << 20);
}

// prefetch_weight: prefetches_weight() of the same call.
template <Prologue Pre, bool EarlyTrigger>
void launch(const Operands& op, bool prefetch_weight) {
  constexpr auto kernel = convrot_fp8_rotate_quantize_packed_kernel<1, 2, Pre, EarlyTrigger>;
  const int warps = op.K / kElemsPerWarp;
  const std::size_t smem_bytes = static_cast<std::size_t>(warps) * kWarpSmem;
  // Hardware default: 48 KB of dynamic shared memory without the attribute.
  if (smem_bytes > 48 * 1024) {
    host::runtime::set_max_dynamic_smem_per_device<kernel>(op.device, kMaxWarpsPerBlock * kWarpSmem);
  }
  if constexpr (Pre == Prologue::kIdentity && EarlyTrigger) {
    if (prefetch_weight) {
      const int prefetch_blocks = static_cast<int>(host::runtime::get_sm_count(op.device.device_id));
      host::LaunchKernel(dim3(op.M + prefetch_blocks), dim3(32 * warps), op.stream, smem_bytes)(
          convrot_fp8_rotate_quantize_packed_kernel<1, 2, Prologue::kIdentity, true, true>,
          op.x,
          op.x_q,
          op.x_scale,
          op.K,
          op.M,
          op.weight,
          op.weight_rows,
          op.x_up,
          op.in_row_stride);
      return;
    }
  }
  host::LaunchKernel(dim3(op.M), dim3(32 * warps), op.stream, smem_bytes)(
      kernel, op.x, op.x_q, op.x_scale, op.K, op.M, op.weight, op.weight_rows, op.x_up, op.in_row_stride);
}

}  // namespace convrot_fp8::packed

}  // namespace sglang
