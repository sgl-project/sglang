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

// ConvRot (arXiv:2512.03673) FP8 e4m3 W8A8 linear, quantize side. Activations
// pass through a group-wise Hadamard rotation (Kronecker power of the regular
// 4x4 matrix) and per-row dynamic e4m3 quantization (scale = row absmax / 448);
// weights go through the same row-wise transform at load. The GEMM is the
// CUTLASS tcgen05 kernel of convrot_fp8_gemm.cuh beside this header.

#pragma once

#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <cutlass/cutlass.h>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/cuda/device_guard.h>

#include "convrot_fp8_prologue.cuh"
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#if SGL_CUDA_ARCH != 1000 && SGL_CUDA_ARCH != 1030
#error "convrot_fp8: not compiled for this SGL_CUDA_ARCH (supported: 1000, 1030)"
#endif

#if SGL_CUDA_ARCH == 1030
// Measured on B300 (CC 10.3) only; its f32x2 instructions have not been assembled for sm_100a.
#include "convrot_fp8_rotate_norm.cuh"
#include "convrot_fp8_rotate_packed.cuh"
#include "convrot_fp8_rotate_quad.cuh"
#include "convrot_fp8_rotate_rmsnorm.cuh"
#endif

namespace sglang {

namespace convrot_fp8 {

using namespace host;
using tvm::ffi::TensorView;

// ---------------------------- Rotate + quantize ----------------------------
// Register-resident: a warp holds a 1024-element tile of one row as 32 fp32 per
// lane, so there is no K-proportional shared memory and no smem bound on K. Lanes
// are split into GroupSize/32-lane clusters, one group per cluster (q = lane within
// the cluster, r = register 0..31). In-group index bits held in r are {0,1,2,4,6}
// (G >= 128) or {0..4} (G = 64), the rest come from q: bits 0-2 in r make each
// lane's data four runs of 8 contiguous elements (16-B loads, 8-B e4m3 stores), and
// every radix-4 digit above the first has one bit in r and one in q, so a stage
// costs one shuffle per element and the transform needs no block barrier. A row is
// ceil(K / 1024) warps; up to 32 of them (K <= 32768) keep the rotated row in
// registers across the single abs-max barrier. Wider rows take the two-pass variant
// (rotate for the abs-max, re-read the row from L2 and rotate again to quantize).
constexpr int kRotTileElems = 1024;
constexpr int kRotElemsPerLane = 32;
constexpr int kRotMaxWarps = 32;
constexpr int kRotSmallTiles = 16;  // n_tiles <= 16 (K <= 16384) runs under a 512-thread register cap
constexpr int kRotTargetWarpsPerBlock = 8;
constexpr unsigned kRotFullMask = 0xffffffffu;
constexpr float kE4m3Max = 448.f;

// GELU (tanh approximation) with ATen's fp32 formula.
struct ATenGeluTanh {
  SGL_DEVICE float operator()(float x) const {
    return device::activation::gelu_tanh<false>(x);
  }
};

constexpr bool is_supported_group_size(int64_t group_size) {
  return group_size == 64 || group_size == 128 || group_size == 256 || group_size == 512;
}

template <int GroupSize>
struct RotLayout {
  static_assert(is_supported_group_size(GroupSize), "");
  static constexpr int kLanesPerGroup = GroupSize / 32;
  static constexpr int kGroupsPerTile = 32 / kLanesPerGroup;
  // In-group offset of register run j (registers 8j .. 8j+7) for lane-in-cluster q.
  SGL_DEVICE static int run_offset(int q, int j) {
    if constexpr (GroupSize == 64) {
      return (q << 5) | (j << 3);
    } else {
      return ((q & 1) << 3) | ((j & 1) << 4) | (((q >> 1) & 1) << 5) | ((j >> 1) << 6) | (((q >> 2) & 1) << 7) |
             (((q >> 3) & 1) << 8);
    }
  }
};

// Regular (non-Sylvester) Hadamard, the Kronecker power of
//   H4 = [[1,1,1,-1], [1,1,-1,1], [1,-1,1,1], [-1,1,1,1]]:
// one 4-point stage per base-4 digit of the in-group index, y_d = S - 2 x_{d^3}
// with S the sum of the four elements that differ only in that digit. Every row
// of the product sums to +1, so a group's mean stays spread over the
// coefficients. The Sylvester transform (row 0 all ones) concentrates it into
// one coefficient that becomes the row absmax and coarsens the quantization
// step for the whole row. Same matrix as comfy-kitchen's ConvRot path. Group
// sizes with an odd bit count finish with one 2-point stage on the top bit.
// S is always formed as (own + low-bit partner) + (high-bit partner + both), which
// is the same fp32 expression for the four members of a quartet (a + b == b + a
// bitwise), so the result does not depend on which lane or register holds an
// element. y = S - 2 x is one fmaf(-2, x, S): the same single rounding of the
// exact S - 2x that nvcc's FADD pair (t = x + x; S - t) performs, in one
// instruction. All v[] indices are compile-time constants after unrolling; a
// lane-dependent index would put the array in local memory.

// Both digit bits in the register index (B0 = low bit, B1 = high bit).
template <int B0, int B1>
SGL_DEVICE void rot_stage_regreg(float (&v)[kRotElemsPerLane]) {
  CUTLASS_PRAGMA_UNROLL
  for (int r = 0; r < kRotElemsPerLane; r++) {
    if ((r & (B0 | B1)) == 0) {
      const float a0 = v[r], a1 = v[r | B0], a2 = v[r | B1], a3 = v[r | B0 | B1];
      const float S = (a0 + a1) + (a2 + a3);
      v[r] = fmaf(-2.f, a3, S);
      v[r | B0] = fmaf(-2.f, a2, S);
      v[r | B1] = fmaf(-2.f, a1, S);
      v[r | B0 | B1] = fmaf(-2.f, a0, S);
    }
  }
}

// Low digit bit in the register index (RB), high digit bit in the lane (xor X).
template <int RB, int X>
SGL_DEVICE void rot_stage_split(float (&v)[kRotElemsPerLane]) {
  CUTLASS_PRAGMA_UNROLL
  for (int r = 0; r < kRotElemsPerLane; r++) {
    if ((r & RB) == 0) {
      const float a = v[r], b = v[r | RB];
      const float ap = __shfl_xor_sync(kRotFullMask, a, X);
      const float bp = __shfl_xor_sync(kRotFullMask, b, X);
      const float S = (a + b) + (ap + bp);
      v[r] = fmaf(-2.f, bp, S);
      v[r | RB] = fmaf(-2.f, ap, S);
    }
  }
}

// 2-point stage on a register bit (RB) ...
template <int RB>
SGL_DEVICE void rot_stage_2pt_reg(float (&v)[kRotElemsPerLane]) {
  CUTLASS_PRAGMA_UNROLL
  for (int r = 0; r < kRotElemsPerLane; r++) {
    if ((r & RB) == 0) {
      const float a = v[r], b = v[r | RB];
      v[r] = a + b;
      v[r | RB] = a - b;
    }
  }
}

// ... or on a lane bit (xor X); `hi` = this lane holds the bit-set element.
template <int X>
SGL_DEVICE void rot_stage_2pt_lane(float (&v)[kRotElemsPerLane], bool hi) {
  CUTLASS_PRAGMA_UNROLL
  for (int r = 0; r < kRotElemsPerLane; r++) {
    const float mine = v[r];
    const float p = __shfl_xor_sync(kRotFullMask, mine, X);
    v[r] = hi ? (p - mine) : (mine + p);
  }
}

template <int GroupSize>
SGL_DEVICE void rot_rotate_tile(float (&v)[kRotElemsPerLane], int q) {
  if constexpr (GroupSize == 64) {
    rot_stage_regreg<1, 2>(v);  // digit 0: in-group bits 0,1
    rot_stage_regreg<4, 8>(v);  // digit 1: bits 2,3
    rot_stage_split<16, 1>(v);  // digit 2: bit 4 (reg) / bit 5 (lane)
  } else {
    rot_stage_regreg<1, 2>(v);  // digit 0: bits 0,1
    rot_stage_split<4, 1>(v);   // digit 1: bit 2 (reg) / bit 3 (lane)
    rot_stage_split<8, 2>(v);   // digit 2: bit 4 (reg) / bit 5 (lane)
    if constexpr (GroupSize == 128) {
      rot_stage_2pt_reg<16>(v);  // bit 6 (reg)
    } else {
      rot_stage_split<16, 4>(v);  // digit 3: bit 6 (reg) / bit 7 (lane)
      if constexpr (GroupSize == 512) {
        rot_stage_2pt_lane<8>(v, (q & 8) != 0);  // bit 8 (lane)
      }
    }
  }
}

// Pre fuses the activation that otherwise precedes an FFN down-projection
// (convrot_fp8_prologue.cuh): its result is rounded to BF16 and back before the
// butterfly, so the rotated values are bitwise those of the eager
// store-then-reload path. A gated prologue reads grp_up beside grp.
template <int GroupSize, Prologue Pre>
SGL_DEVICE void rot_load_tile(
    const __nv_bfloat16* __restrict__ grp,
    const __nv_bfloat16* __restrict__ grp_up,
    int q,
    bool active,
    float (&v)[kRotElemsPerLane]) {
  CUTLASS_PRAGMA_UNROLL
  for (int j = 0; j < 4; j++) {
    uint4 pk = make_uint4(0u, 0u, 0u, 0u);
    if (active) pk = *reinterpret_cast<const uint4*>(grp + RotLayout<GroupSize>::run_offset(q, j));
    const uint32_t w[4] = {pk.x, pk.y, pk.z, pk.w};
    if constexpr (is_gated(Pre)) {
      uint4 pu = make_uint4(0u, 0u, 0u, 0u);
      if (active) pu = *reinterpret_cast<const uint4*>(grp_up + RotLayout<GroupSize>::run_offset(q, j));
      const uint32_t u[4] = {pu.x, pu.y, pu.z, pu.w};
      CUTLASS_PRAGMA_UNROLL
      for (int e = 0; e < 4; e++) {
        v[8 * j + 2 * e] = __uint_as_float(prologue_bits<Pre>(w[e] << 16, u[e] << 16));
        v[8 * j + 2 * e + 1] = __uint_as_float(prologue_bits<Pre>(w[e] & 0xffff0000u, u[e] & 0xffff0000u));
      }
    } else {
      CUTLASS_PRAGMA_UNROLL
      for (int e = 0; e < 4; e++) {
        v[8 * j + 2 * e] = __uint_as_float(w[e] << 16);
        v[8 * j + 2 * e + 1] = __uint_as_float(w[e] & 0xffff0000u);
      }
    }
  }
  if constexpr (Pre == Prologue::kGeluTanh) {
    CUTLASS_PRAGMA_UNROLL
    for (int r = 0; r < kRotElemsPerLane; r++) {
      v[r] = __bfloat162float(__float2bfloat16(ATenGeluTanh{}(v[r])));
    }
  }
}

// Two fp32 -> two e4m3 bytes (lo in the low byte), round to nearest even,
// saturating: finite overflow and +-Inf land on +-448, NaN stays NaN (0x7f).
// Same instruction torch's .to(float8_e4m3fn) and CUTLASS's float_e4m3_t(float)
// emit, so the fp32 emulation in the tests agrees byte for byte. The
// instruction takes the high element first.
SGL_DEVICE uint32_t e4m3x2_rn_satfinite(float lo, float hi) {
  uint16_t packed;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(hi), "f"(lo));
  return packed;
}

template <int GroupSize>
SGL_DEVICE void rot_quant_store_tile(
    fp8_e4m3_t* __restrict__ grp_out, int q, bool active, const float (&v)[kRotElemsPerLane], float inv_scale) {
  CUTLASS_PRAGMA_UNROLL
  for (int j = 0; j < 4; j++) {
    uint32_t w[2];
    CUTLASS_PRAGMA_UNROLL
    for (int h = 0; h < 2; h++) {
      const int b = 8 * j + 4 * h;
      const uint32_t lo = e4m3x2_rn_satfinite(v[b] * inv_scale, v[b + 1] * inv_scale);
      const uint32_t hi = e4m3x2_rn_satfinite(v[b + 2] * inv_scale, v[b + 3] * inv_scale);
      w[h] = lo | (hi << 16);
    }
    if (active) *reinterpret_cast<uint2*>(grp_out + RotLayout<GroupSize>::run_offset(q, j)) = make_uint2(w[0], w[1]);
  }
}

// The callers pass a row maximum of absolute values that is never NaN (fmaxf
// from 0), and such a value orders like its bit pattern.
SGL_DEVICE float rot_warp_max(float a) {
#if SGL_CUDA_ARCH == 1030
  // Measured on B300 (CC 10.3) only; CC 10.0 keeps the shuffle chain.
  return __uint_as_float(__reduce_max_sync(kRotFullMask, __float_as_uint(a)));
#else
  CUTLASS_PRAGMA_UNROLL
  for (int off = 16; off > 0; off >>= 1) {
    a = fmaxf(a, __shfl_xor_sync(kRotFullMask, a, off));
  }
  return a;
#endif
}

// Block = dim3(32 * warps_per_row, rows_per_block): threadIdx.y is the row within
// the block, threadIdx.x >> 5 the tile within the row. Resident: warps_per_row ==
// n_tiles and the rotated row stays in registers across the barrier. Two-pass
// (!Resident, K > 32768): 32 warps stride over the tiles.
// Register budget: 50-52 registers resident and 60-64 two-pass (sm_103a); a cap
// at 40 spills the 32-fp32 row tile to local memory.
// EarlyTrigger lets the next kernel on the stream be scheduled as soon as every
// CTA has started; it is instantiated only for the call whose next kernel is the
// op's own GEMM, a programmatic dependent that waits for this grid before its
// first read and stores nothing before its MMAs (convrot_fp8_gemm.cuh).
// A gated prologue reads its rows of x and x_up at in_row_stride elements.
template <int GroupSize, Prologue Pre, int MaxThreads, bool Resident, bool EarlyTrigger>
__global__ void __launch_bounds__(MaxThreads) convrot_fp8_rotate_quantize_activation_kernel(
    const __nv_bfloat16* __restrict__ x,
    fp8_e4m3_t* __restrict__ x_q,
    float* __restrict__ row_scale,
    int M,
    int K,
    const __nv_bfloat16* __restrict__ x_up,
    int in_row_stride) {
  device::PDLTriggerSecondary<EarlyTrigger>();
  using Layout = RotLayout<GroupSize>;
  __shared__ float warp_amax[kRotMaxWarps];

  const int lane = threadIdx.x & 31;
  const int tile0 = threadIdx.x >> 5;
  const int warps_per_row = blockDim.x >> 5;
  const int row_in_block = threadIdx.y;
  const int block_warp = row_in_block * warps_per_row + tile0;
  const int row = blockIdx.x * blockDim.y + row_in_block;
  const bool row_valid = row < M;               // padding rows compute on zeros and still reach the barrier
  const int c = lane / Layout::kLanesPerGroup;  // group within the tile
  const int q = lane % Layout::kLanesPerGroup;  // lane within the group
  const int num_groups = K / GroupSize;
  const int n_tiles = (K + kRotTileElems - 1) / kRotTileElems;
  const int64_t in_row = (int64_t)row * (is_gated(Pre) ? in_row_stride : K);
  const __nv_bfloat16* row_in = x + in_row;
  const __nv_bfloat16* row_up = x_up + in_row;
  fp8_e4m3_t* row_out = x_q + (int64_t)row * K;
  // H / sqrt(GroupSize) on both operands keeps (Ux) . (Uw) == x . w exactly.
  const float inv_sqrt_group = rsqrtf((float)GroupSize);

  float v[kRotElemsPerLane];
  float local_amax = 0.f;
  const int g0 = tile0 * Layout::kGroupsPerTile + c;
  const bool active0 = row_valid && (g0 < num_groups);
  if constexpr (Resident) {
    rot_load_tile<GroupSize, Pre>(row_in + (int64_t)g0 * GroupSize, row_up + (int64_t)g0 * GroupSize, q, active0, v);
    rot_rotate_tile<GroupSize>(v, q);
    CUTLASS_PRAGMA_UNROLL
    for (int r = 0; r < kRotElemsPerLane; r++) {
      v[r] *= inv_sqrt_group;
      local_amax = fmaxf(local_amax, fabsf(v[r]));
    }
  } else {
    CUTLASS_PRAGMA_NO_UNROLL
    for (int t = tile0; t < n_tiles; t += warps_per_row) {
      const int g = t * Layout::kGroupsPerTile + c;
      const bool active = row_valid && (g < num_groups);
      rot_load_tile<GroupSize, Pre>(row_in + (int64_t)g * GroupSize, row_up + (int64_t)g * GroupSize, q, active, v);
      rot_rotate_tile<GroupSize>(v, q);
      CUTLASS_PRAGMA_UNROLL
      for (int r = 0; r < kRotElemsPerLane; r++) {
        local_amax = fmaxf(local_amax, fabsf(v[r] * inv_sqrt_group));
      }
    }
  }

  local_amax = rot_warp_max(local_amax);
  if (lane == 0) warp_amax[block_warp] = local_amax;
  __syncthreads();
#if SGL_CUDA_ARCH == 1030
  // Measured on B300 (CC 10.3) only; CC 10.0 keeps the untriggered kernel.
  // Past the barrier no thread of a resident CTA reads x again, so whatever kernel
  // comes next on the stream may be scheduled while the rows are quantized and
  // stored; the two-pass kernel re-reads x below and leaves the trigger to its exit.
  if constexpr (Resident && !EarlyTrigger) device::PDLTriggerSecondary<true>();
#endif

  // Every thread folds its row's warp partials (max is order-independent), so no
  // second barrier is needed.
  const float amax = rot_warp_max(lane < warps_per_row ? warp_amax[row_in_block * warps_per_row + lane] : 0.f);
  const float scale = (amax > 0.f) ? (amax / kE4m3Max) : 1.f;
  const float inv_scale = 1.f / scale;
  if (row_valid && tile0 == 0 && lane == 0) row_scale[row] = scale;

  if constexpr (Resident) {
    rot_quant_store_tile<GroupSize>(row_out + (int64_t)g0 * GroupSize, q, active0, v, inv_scale);
  } else {
    CUTLASS_PRAGMA_NO_UNROLL
    for (int t = tile0; t < n_tiles; t += warps_per_row) {
      const int g = t * Layout::kGroupsPerTile + c;
      const bool active = row_valid && (g < num_groups);
      rot_load_tile<GroupSize, Pre>(row_in + (int64_t)g * GroupSize, row_up + (int64_t)g * GroupSize, q, active, v);
      rot_rotate_tile<GroupSize>(v, q);
      CUTLASS_PRAGMA_UNROLL
      for (int r = 0; r < kRotElemsPerLane; r++)
        v[r] *= inv_sqrt_group;
      rot_quant_store_tile<GroupSize>(row_out + (int64_t)g * GroupSize, q, active, v, inv_scale);
    }
  }
}

struct RotateOperands {
  const bf16_t* x;  // [M, K]; the gate of a gated prologue, rows at in_row_stride
  fp8_e4m3_t* x_q;  // [M, K]
  float* x_scale;   // [M]
  int32_t M;
  int32_t K;
  bool gemm_follows;  // the caller launches the GEMM of convrot_fp8_gemm.cuh next on this stream
  cudaStream_t stream;
  DLDevice device;
  const fp8_e4m3_t* gemm_weight = nullptr;  // [gemm_weight_rows, K] of that GEMM, when the caller names it
  int64_t gemm_weight_rows = 0;
  const bf16_t* x_up = nullptr;  // second input of a gated prologue, rows at in_row_stride
  int32_t in_row_stride = 0;     // elements; read by a gated prologue only
};

template <int GroupSize, Prologue Pre, bool EarlyTrigger>
void launch_rotate_quantize_kernel(const RotateOperands& op) {
  const int n_tiles = (op.K + kRotTileElems - 1) / kRotTileElems;
  // A gated prologue is built for the 512-thread kernel only; its entry refuses a wider row.
  if (n_tiles <= kRotMaxWarps) {
    const int rows_per_block = std::max(1, std::min(op.M, kRotTargetWarpsPerBlock / n_tiles));
    const dim3 block(32 * n_tiles, rows_per_block);
    const dim3 grid((op.M + rows_per_block - 1) / rows_per_block);
    if (n_tiles <= kRotSmallTiles) {
      LaunchKernel(grid, block, op.stream)(
          convrot_fp8_rotate_quantize_activation_kernel<GroupSize, Pre, 512, true, EarlyTrigger>,
          op.x,
          op.x_q,
          op.x_scale,
          op.M,
          op.K,
          op.x_up,
          op.in_row_stride);
    } else if constexpr (!is_gated(Pre)) {
      LaunchKernel(grid, block, op.stream)(
          convrot_fp8_rotate_quantize_activation_kernel<GroupSize, Pre, 1024, true, EarlyTrigger>,
          op.x,
          op.x_q,
          op.x_scale,
          op.M,
          op.K,
          op.x_up,
          op.in_row_stride);
    }
  } else if constexpr (!is_gated(Pre)) {
    LaunchKernel(dim3(op.M), dim3(32 * kRotMaxWarps, 1), op.stream)(
        convrot_fp8_rotate_quantize_activation_kernel<GroupSize, Pre, 1024, false, EarlyTrigger>,
        op.x,
        op.x_q,
        op.x_scale,
        op.M,
        op.K,
        op.x_up,
        op.in_row_stride);
  }
}

template <int GroupSize, Prologue Pre>
void launch_rotate_quantize_as(const RotateOperands& op) {
#if SGL_CUDA_ARCH == 1030
  // Measured on B300 (CC 10.3) only; CC 10.0 keeps the untriggered kernel.
  if (op.gemm_follows) {
    launch_rotate_quantize_kernel<GroupSize, Pre, true>(op);
    return;
  }
#endif
  launch_rotate_quantize_kernel<GroupSize, Pre, false>(op);
}

template <int GroupSize>
void launch_rotate_quantize(const RotateOperands& op, Prologue prologue) {
  switch (prologue) {
    case Prologue::kIdentity:
      return launch_rotate_quantize_as<GroupSize, Prologue::kIdentity>(op);
    case Prologue::kGeluTanh:
      return launch_rotate_quantize_as<GroupSize, Prologue::kGeluTanh>(op);
#if SGL_CUDA_ARCH == 1030
    // Measured on B300 (CC 10.3) only; CC 10.0 has no gated prologue.
    case Prologue::kSiluMul:
      return launch_rotate_quantize_as<GroupSize, Prologue::kSiluMul>(op);
    case Prologue::kSiluMulFast:
      return launch_rotate_quantize_as<GroupSize, Prologue::kSiluMulFast>(op);
#endif
    default:
      Panic("convrot_fp8: prologue ", static_cast<int>(prologue), " is not built for this target");
  }
}

void check_group_size(int64_t K, int64_t group_size) {
  CHECK_HOST(is_supported_group_size(group_size))
      << "convrot_fp8: unsupported group_size " << group_size << " (supported: 64, 128, 256, 512)";
  CHECK_HOST(K % group_size == 0) << "convrot_fp8: K (" << K << ") must be a multiple of group_size (" << group_size
                                  << ")";
}

#if SGL_CUDA_ARCH == 1030
packed::Operands cc103_operands(const RotateOperands& op) {
  return {
      op.x,
      op.x_q,
      op.x_scale,
      op.M,
      op.K,
      op.stream,
      op.device,
      op.gemm_weight,
      op.gemm_weight_rows,
      op.x_up,
      op.in_row_stride};
}
#endif

// 0: the register-resident kernel above (two-pass beyond K = 32768); 1: the
// packed-pair kernel, 9 when its grid also hints the GEMM's weight into L2;
// 4: the K = 12288 kernel with four lanes per group, 6: the four-lane kernel
// that takes the row width as an argument. All compute the same codes and
// scales bit for bit. The launch below takes its kernel from here.
int rotate_kernel_id(const RotateOperands& op, int64_t group_size, Prologue prologue) {
#if SGL_CUDA_ARCH == 1030
  // The 256-bit loads take 32-byte aligned rows of every input.
  const bool aligned =
      packed::aligned32(op.x) && (!is_gated(prologue) || (packed::aligned32(op.x_up) && op.in_row_stride % 16 == 0));
  if (group_size == 256 && aligned) {
    if (quad::takes(op.M, op.K, prologue)) return quad::kKernelId;
    if (quad::takes_any_width(op.M, op.K, prologue)) return quad::kAnyWidthKernelId;
    if (packed::takes(op.K, prologue)) {
      return packed::prefetches_weight(cc103_operands(op), prologue, op.gemm_follows) ? packed::kKernelIdWithWeightHint
                                                                                      : packed::kKernelId;
    }
  }
#endif
  return 0;
}

#if SGL_CUDA_ARCH == 1030
template <Prologue Pre, bool EarlyTrigger>
void launch_cc103_rotate_kernel(const packed::Operands& op, int kernel_id) {
  if (kernel_id == quad::kKernelId) {
    quad::launch<Pre, EarlyTrigger>(op);
  } else if (kernel_id == quad::kAnyWidthKernelId) {
    quad::launch_any_width<Pre, EarlyTrigger>(op);
  } else {
    packed::launch<Pre, EarlyTrigger>(op, kernel_id == packed::kKernelIdWithWeightHint);
  }
}

template <Prologue Pre>
void launch_cc103_rotate(const RotateOperands& op, int kernel_id) {
  const packed::Operands packed_op = cc103_operands(op);
  op.gemm_follows ? launch_cc103_rotate_kernel<Pre, true>(packed_op, kernel_id)
                  : launch_cc103_rotate_kernel<Pre, false>(packed_op, kernel_id);
}
#endif

void rotate_quantize_rowwise(const RotateOperands& op, int64_t group_size, Prologue prologue) {
#if SGL_CUDA_ARCH == 1030
  if (const int id = rotate_kernel_id(op, group_size, prologue); id != 0) {
    switch (prologue) {
      case Prologue::kIdentity:
        return launch_cc103_rotate<Prologue::kIdentity>(op, id);
      case Prologue::kGeluTanh:
        return launch_cc103_rotate<Prologue::kGeluTanh>(op, id);
      case Prologue::kSiluMul:
        return launch_cc103_rotate<Prologue::kSiluMul>(op, id);
      case Prologue::kSiluMulFast:
        return launch_cc103_rotate<Prologue::kSiluMulFast>(op, id);
    }
  }
#endif
  switch (group_size) {
    case 64:
      launch_rotate_quantize<64>(op, prologue);
      break;
    case 128:
      launch_rotate_quantize<128>(op, prologue);
      break;
    case 256:
      launch_rotate_quantize<256>(op, prologue);
      break;
    case 512:
      launch_rotate_quantize<512>(op, prologue);
      break;
    default:
      Panic("convrot_fp8: unreachable group_size ", group_size);
  }
}

constexpr Prologue unary_prologue(bool gelu_input) {
  return gelu_input ? Prologue::kGeluTanh : Prologue::kIdentity;
}

// A contiguous [M, K] activation with K a multiple of the group size has 16-byte
// aligned rows on its own, so the vectorized loads only need the base pointer
// checked; the shape and group checks come first so a bad K is reported as such.
template <class T>
void verify_activation(
    TensorView view, const char* name, SymbolicSize& M, SymbolicSize& K, SymbolicDevice& device, int64_t group_size) {
  TensorMatcher({M, K}).template with_dtype<T>().template with_device<kDLCUDA>(device).verify(view);
  check_group_size(K.unwrap(), group_size);
  CHECK_HOST((reinterpret_cast<uintptr_t>(view.data_ptr()) & 15) == 0)
      << "convrot_fp8: " << name << " must be 16-byte aligned";
}

// The two inputs of a gated prologue: BF16 [M, K] rows at one stride of S
// elements, which the halves of a packed [M, 2K] tensor are (S = 2K). The rows
// need the 16-byte alignment of the vectorized loads; 32-byte aligned rows
// select the CC 10.3 kernels.
void verify_gated_activation(
    TensorView gate,
    TensorView up,
    SymbolicSize& M,
    SymbolicSize& K,
    SymbolicSize& S,
    SymbolicDevice& device,
    int64_t group_size) {
  TensorMatcher({M, K}).with_strides({S, 1}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(gate).verify(up);
  check_group_size(K.unwrap(), group_size);
  CHECK_HOST(K.unwrap() <= kRotSmallTiles * kRotTileElems)
      << "convrot_fp8: a gated prologue takes K <= " << kRotSmallTiles * kRotTileElems << ", got " << K.unwrap();
  CHECK_HOST(S.unwrap() >= K.unwrap() && S.unwrap() % 8 == 0)
      << "convrot_fp8: gate and up rows must be 16-byte aligned and disjoint, got a row stride of " << S.unwrap()
      << " elements for K = " << K.unwrap();
  CHECK_HOST(
      (reinterpret_cast<uintptr_t>(gate.data_ptr()) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(up.data_ptr()) & 15) == 0)
      << "convrot_fp8: gate and up must be 16-byte aligned";
}

Prologue checked_gated_prologue(int64_t prologue) {
#if SGL_CUDA_ARCH != 1030
  // Measured on B300 (CC 10.3) only; CC 10.0 has no gated prologue.
  Panic("convrot_fp8: the gated prologues are built for CC 10.3 only");
#endif
  CHECK_HOST(
      prologue == static_cast<int64_t>(Prologue::kSiluMul) || prologue == static_cast<int64_t>(Prologue::kSiluMulFast))
      << "convrot_fp8: prologue must be 2 (SiLU-mul) or 3 (fast-math SiLU-mul), got " << prologue;
  return static_cast<Prologue>(prologue);
}

// The weight of the GEMM that follows, as a prefetch hint: a tensor that GEMM
// would refuse is left unhinted here and reported by the GEMM's own checks.
// Hardware constraint: the bulk prefetch takes a 16-byte aligned address.
bool usable_weight_hint(TensorView w, int64_t K, DLDevice device) {
  return w.dim() == 2 && w.size(1) == K && w.is_contiguous() && is_type<fp8_e4m3_t>(w.dtype()) &&
         w.device().device_type == device.device_type && w.device().device_id == device.device_id &&
         (reinterpret_cast<uintptr_t>(w.data_ptr()) & 15) == 0;
}

void name_gemm_weight(RotateOperands& op, TensorView weight_q) {
  if (!usable_weight_hint(weight_q, op.K, op.device)) return;
  op.gemm_weight = static_cast<const fp8_e4m3_t*>(weight_q.data_ptr());
  op.gemm_weight_rows = weight_q.size(0);
}

// The rotate kernel indexes with int32.
int32_t checked_int32(int64_t value, const char* name) {
  CHECK_HOST(value <= INT32_MAX) << "convrot_fp8: " << name << " = " << value << " exceeds int32";
  return static_cast<int32_t>(value);
}

// The rotate convrot_fp8_fused_linear launches in front of its GEMM, and what
// convrot_fp8_rotate_kernel_id reports for it (x_q, x_scale and stream null):
// the one place that announces that GEMM and names its weight.
RotateOperands fused_rotate_operands(
    TensorView x,
    fp8_e4m3_t* x_q,
    float* x_scale,
    int64_t M,
    int64_t K,
    TensorView weight_q,
    cudaStream_t stream,
    DLDevice device) {
  RotateOperands op{
      .x = static_cast<const bf16_t*>(x.data_ptr()),
      .x_q = x_q,
      .x_scale = x_scale,
      .M = checked_int32(M, "M"),
      .K = checked_int32(K, "K"),
      .gemm_follows = true,
      .stream = stream,
      .device = device,
  };
  name_gemm_weight(op, weight_q);
  return op;
}

// `op` reading the second input of a gated prologue.
RotateOperands with_gated_input(RotateOperands op, TensorView up, int64_t in_row_stride) {
  op.x_up = static_cast<const bf16_t*>(up.data_ptr());
  op.in_row_stride = checked_int32(in_row_stride, "the input row stride");
  return op;
}

// The inputs of the LayerNorm-scale prologue: BF16 x [M, K] and its modulation
// rows scale [B, K] at a stride of S elements, B dividing M; row m of x takes
// scale row m / (M / B).
void verify_layernorm_scale_input(
    TensorView x,
    TensorView scale,
    SymbolicSize& M,
    SymbolicSize& K,
    SymbolicSize& B,
    SymbolicSize& S,
    SymbolicDevice& device,
    int64_t group_size) {
  verify_activation<bf16_t>(x, "x", M, K, device, group_size);
  TensorMatcher({B, K}).with_strides({S, 1}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(scale);
  CHECK_HOST(B.unwrap() > 0 && M.unwrap() % B.unwrap() == 0)
      << "convrot_fp8: scale needs a row count that divides the " << M.unwrap() << " rows of x, got " << B.unwrap();
}

// norm::kKernelId when a kernel folds the LayerNorm-scale prologue for these
// operands, else 0. The 256-bit loads take 32-byte aligned rows of x and scale.
int layernorm_scale_kernel_id(TensorView x, TensorView scale, int64_t K, int64_t B, int64_t S, int64_t group_size) {
#if SGL_CUDA_ARCH == 1030
  const bool aligned =
      packed::aligned32(x.data_ptr()) && packed::aligned32(scale.data_ptr()) && (B == 1 || S % 16 == 0);
  if (aligned && norm::takes(K, group_size)) return norm::kKernelId;
#endif
  return 0;
}

// Launches the kernel layernorm_scale_kernel_id names; `normed` may be null.
void rotate_quantize_layernorm_scale(
    TensorView x_q,
    TensorView x_scale,
    TensorView x,
    TensorView scale,
    double eps,
    int64_t group_size,
    bf16_t* normed) {
#if SGL_CUDA_ARCH != 1030
  // Measured on B300 (CC 10.3) only; CC 10.0 has no LayerNorm-scale prologue.
  Panic("convrot_fp8: the LayerNorm-scale prologue is built for CC 10.3 only");
#else
  SymbolicSize M{"M"}, K{"K"}, B{"B"}, S{"scale_row_stride"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  verify_layernorm_scale_input(x, scale, M, K, B, S, device, group_size);
  verify_activation<fp8_e4m3_t>(x_q, "x_q", M, K, device, group_size);
  TensorMatcher({M}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(x_scale);
  CHECK_HOST(layernorm_scale_kernel_id(x, scale, K.unwrap(), B.unwrap(), S.unwrap(), group_size) != 0)
      << "convrot_fp8: the LayerNorm-scale prologue takes K = " << norm::kRowWidth
      << " at group_size 256 and 32-byte aligned rows of x and scale, got K = " << K.unwrap() << ", group_size "
      << group_size;
  if (M.unwrap() == 0) return;
  const DLDevice dev = device.unwrap();
  norm::launch(
      norm::Operands{
          .x = static_cast<const bf16_t*>(x.data_ptr()),
          .x_q = static_cast<fp8_e4m3_t*>(x_q.data_ptr()),
          .x_scale = static_cast<float*>(x_scale.data_ptr()),
          .M = checked_int32(M.unwrap(), "M"),
          .mod_scale = static_cast<const bf16_t*>(scale.data_ptr()),
          .rows_per_mod = checked_int32(M.unwrap() / B.unwrap(), "M / B"),
          .mod_row_stride = checked_int32(S.unwrap(), "the scale row stride"),
          .eps = static_cast<float>(eps),
          .stream = LaunchKernel::resolve_device(dev),
          .normed = normed,
      });
#endif
}

// The inputs of the RMSNorm-scale prologue: BF16 x [M, K], the norm weight [K]
// and its scale rows [B, K] at a stride of S elements, B dividing M; row m of
// x takes scale row m / (M / B).
void verify_rmsnorm_scale_input(
    TensorView x,
    TensorView weight,
    TensorView scale,
    SymbolicSize& M,
    SymbolicSize& K,
    SymbolicSize& B,
    SymbolicSize& S,
    SymbolicDevice& device,
    int64_t group_size) {
  verify_activation<bf16_t>(x, "x", M, K, device, group_size);
  TensorMatcher({K}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(weight);
  TensorMatcher({B, K}).with_strides({S, 1}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(scale);
  CHECK_HOST(B.unwrap() > 0 && M.unwrap() % B.unwrap() == 0)
      << "convrot_fp8: scale needs a row count that divides the " << M.unwrap() << " rows of x, got " << B.unwrap();
}

// Whether `prologue` hands the RMSNorm-scale kernel a raw modulation to form 1 + scale from.
bool rmsnorm_scale_is_one_plus(int64_t prologue) {
  CHECK_HOST(
      prologue == static_cast<int64_t>(Prologue::kRmsNormScale) ||
      prologue == static_cast<int64_t>(Prologue::kRmsNormOnePlusScale))
      << "convrot_fp8: prologue must be 5 (RMSNorm-scale) or 6 (RMSNorm with 1 + scale), got " << prologue;
  return prologue == static_cast<int64_t>(Prologue::kRmsNormOnePlusScale);
}

// rmsnorm::kKernelId (kKernelIdOnePlus with one_plus) when a kernel folds the
// RMSNorm-scale prologue for these operands, else 0. The 256-bit loads take
// 32-byte aligned rows; the scale stride is also the reference kernel's:
// Triton specializes it on pointers and strides that are multiples of 16, and
// the fold reproduces that build.
int rmsnorm_scale_kernel_id(
    TensorView x, TensorView weight, TensorView scale, int64_t K, int64_t S, int64_t group_size, bool one_plus) {
#if SGL_CUDA_ARCH == 1030
  const bool aligned = packed::aligned32(x.data_ptr()) && packed::aligned32(weight.data_ptr()) &&
                       packed::aligned32(scale.data_ptr()) && S % 16 == 0;
  if (aligned && rmsnorm::takes(K, group_size)) return one_plus ? rmsnorm::kKernelIdOnePlus : rmsnorm::kKernelId;
#endif
  return 0;
}

// BF16 bits of eps as the reference kernel's constant: fp32, then nearest even.
uint16_t bf16_bits_of_eps(double eps) {
  const float narrowed = static_cast<float>(eps);
  uint32_t bits;
  std::memcpy(&bits, &narrowed, sizeof(bits));
  return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

// Launches the kernel rmsnorm_scale_kernel_id names; `normed` may be null.
void rotate_quantize_rmsnorm_scale(
    TensorView x_q,
    TensorView x_scale,
    TensorView x,
    TensorView weight,
    TensorView scale,
    double eps,
    int64_t group_size,
    int64_t prologue,
    bf16_t* normed) {
#if SGL_CUDA_ARCH != 1030
  // Measured on B300 (CC 10.3) only; CC 10.0 has no RMSNorm-scale prologue.
  Panic("convrot_fp8: the RMSNorm-scale prologue is built for CC 10.3 only");
#else
  const bool one_plus = rmsnorm_scale_is_one_plus(prologue);
  SymbolicSize M{"M"}, K{"K"}, B{"B"}, S{"scale_row_stride"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  verify_rmsnorm_scale_input(x, weight, scale, M, K, B, S, device, group_size);
  verify_activation<fp8_e4m3_t>(x_q, "x_q", M, K, device, group_size);
  TensorMatcher({M}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(x_scale);
  CHECK_HOST(rmsnorm_scale_kernel_id(x, weight, scale, K.unwrap(), S.unwrap(), group_size, one_plus) != 0)
      << "convrot_fp8: the RMSNorm-scale prologue takes K = " << rmsnorm::kRowWidth
      << " at group_size 256, 32-byte aligned x, weight and scale and a scale row stride that is a multiple of 16,"
      << " got K = " << K.unwrap() << ", group_size " << group_size << ", stride " << S.unwrap();
  CHECK_HOST(eps > 0.0 && eps < 1.0) << "convrot_fp8: the RMSNorm epsilon must be in (0, 1), got " << eps;
  // The scale rows are the second grid dimension.
  CHECK_HOST(B.unwrap() <= 65535) << "convrot_fp8: the RMSNorm-scale prologue takes at most 65535 scale rows, got "
                                  << B.unwrap();
  if (M.unwrap() == 0) return;
  const DLDevice dev = device.unwrap();
  rmsnorm::launch(
      rmsnorm::Operands{
          .x = static_cast<const bf16_t*>(x.data_ptr()),
          .x_q = static_cast<fp8_e4m3_t*>(x_q.data_ptr()),
          .x_scale = static_cast<float*>(x_scale.data_ptr()),
          .M = checked_int32(M.unwrap(), "M"),
          .norm_weight = static_cast<const bf16_t*>(weight.data_ptr()),
          .mod_scale = static_cast<const bf16_t*>(scale.data_ptr()),
          .rows_per_mod = checked_int32(M.unwrap() / B.unwrap(), "M / B"),
          .mod_row_stride = checked_int32(S.unwrap(), "the scale row stride"),
          .eps_bf16 = bf16_bits_of_eps(eps),
          .stream = LaunchKernel::resolve_device(dev),
          .normed = normed,
          .one_plus = one_plus,
      });
#endif
}

}  // namespace convrot_fp8

/**
 * \brief Group-wise Hadamard rotation followed by per-row dynamic FP8 e4m3 quantization.
 *
 * Applies H / sqrt(group_size) to each group_size-wide slice of every row, then
 * quantizes the row symmetrically with scale = absmax / 448 (scale 1 for an
 * all-zero row), round to nearest even, saturating at +-448 (NaN stays NaN).
 * This is the activation half of the ConvRot FP8 linear and also the online
 * transform for the [N, K] weight that yields weight_q / weight_scale. With
 * gelu_input, x is passed through GELU(tanh) first, using ATen's fp32 formula
 * rounded to BF16, so the codes are bitwise those of the eager
 * F.gelu(x, approximate="tanh") followed by this op.
 *
 * \param x_q float8_e4m3fn [M, K] output, contiguous.
 * \param x_scale float32 [M] output.
 * \param x BF16 [M, K], contiguous and 16-byte aligned; K must be a multiple of group_size. A 32-byte
 *        base selects the CC 10.3 rotate kernels (convrot_fp8_rotate_kernel_id), same bits.
 * \param group_size Hadamard group width: 64, 128, 256 or 512.
 * \param gelu_input Apply GELU(tanh) to x before the rotation.
 */
void convrot_fp8_rotate_quantize_activation(
    tvm::ffi::TensorView x_q,
    tvm::ffi::TensorView x_scale,
    tvm::ffi::TensorView x,
    int64_t group_size,
    bool gelu_input) {
  using namespace convrot_fp8;
  SymbolicSize M{"M"}, K{"K"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  verify_activation<bf16_t>(x, "x", M, K, device, group_size);
  verify_activation<fp8_e4m3_t>(x_q, "x_q", M, K, device, group_size);
  TensorMatcher({M}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(x_scale);
  if (M.unwrap() == 0) return;
  const DLDevice dev = device.unwrap();
  // Launches run on the tensors' device, not on whatever device the caller
  // left current.
  rotate_quantize_rowwise(
      RotateOperands{
          .x = static_cast<const bf16_t*>(x.data_ptr()),
          .x_q = static_cast<fp8_e4m3_t*>(x_q.data_ptr()),
          .x_scale = static_cast<float*>(x_scale.data_ptr()),
          .M = checked_int32(M.unwrap(), "M"),
          .K = checked_int32(K.unwrap(), "K"),
          .gemm_follows = false,
          .stream = LaunchKernel::resolve_device(dev),
          .device = dev,
      },
      group_size,
      unary_prologue(gelu_input));
}

/**
 * \brief convrot_fp8_rotate_quantize_activation on a gated activation computed inside the rotate kernel.
 *
 * (x_q, x_scale) are bitwise those of convrot_fp8_rotate_quantize_activation on the BF16 tensor the eager
 * op would have stored. Prologue 2 is F.silu(gate) * up: ATen's fp32 SiLU rounded to BF16, then the
 * product rounded to BF16. Prologue 3 is silu_and_mul of ops/activation on [gate, up]: its fast-math
 * sigmoid and one rounding. Built for CC 10.3 only.
 *
 * \param x_q float8_e4m3fn [M, K] output, contiguous.
 * \param x_scale float32 [M] output.
 * \param gate BF16 [M, K], 16-byte aligned, rows at a stride of S >= K elements with S % 8 == 0;
 *        K <= 16384 and a multiple of group_size.
 * \param up BF16 [M, K] at the same row stride, 16-byte aligned; the halves of a packed [M, 2K] tensor
 *        are such a pair. 32-byte aligned rows of both select the CC 10.3 rotate kernels, same bits.
 * \param group_size Hadamard group width: 64, 128, 256 or 512.
 * \param prologue 2 or 3.
 */
void convrot_fp8_rotate_quantize_gated(
    tvm::ffi::TensorView x_q,
    tvm::ffi::TensorView x_scale,
    tvm::ffi::TensorView gate,
    tvm::ffi::TensorView up,
    int64_t group_size,
    int64_t prologue) {
  using namespace convrot_fp8;
  const Prologue kind = checked_gated_prologue(prologue);
  SymbolicSize M{"M"}, K{"K"}, S{"row_stride"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  verify_gated_activation(gate, up, M, K, S, device, group_size);
  verify_activation<fp8_e4m3_t>(x_q, "x_q", M, K, device, group_size);
  TensorMatcher({M}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(x_scale);
  if (M.unwrap() == 0) return;
  const DLDevice dev = device.unwrap();
  rotate_quantize_rowwise(
      with_gated_input(
          RotateOperands{
              .x = static_cast<const bf16_t*>(gate.data_ptr()),
              .x_q = static_cast<fp8_e4m3_t*>(x_q.data_ptr()),
              .x_scale = static_cast<float*>(x_scale.data_ptr()),
              .M = checked_int32(M.unwrap(), "M"),
              .K = checked_int32(K.unwrap(), "K"),
              .gemm_follows = false,
              .stream = LaunchKernel::resolve_device(dev),
              .device = dev,
          },
          up,
          S.unwrap()),
      group_size,
      kind);
}

/**
 * \brief convrot_fp8_rotate_quantize_activation on LayerNorm(x) * (1 + scale), computed inside the rotate kernel.
 *
 * (x_q, x_scale) are bitwise those of convrot_fp8_rotate_quantize_activation on the BF16 tensor
 * fused_layernorm_modulate(x, scale, None, eps) stores: ATen's BF16 LayerNorm without affine over the last
 * dimension, then the product with 1 + scale, every step rounded to BF16. Built for CC 10.3 only.
 *
 * \param x_q float8_e4m3fn [M, K] output, contiguous.
 * \param x_scale float32 [M] output.
 * \param x BF16 [M, K], contiguous and 32-byte aligned; K = 4096.
 * \param scale BF16 [B, K] modulation rows at one stride (a multiple of 16 elements), 32-byte aligned, B
 *        dividing M: row m of x takes scale row m / (M / B).
 * \param eps The LayerNorm epsilon; it is added in fp32.
 * \param group_size Hadamard group width: 256.
 */
void convrot_fp8_rotate_quantize_layernorm_scale(
    tvm::ffi::TensorView x_q,
    tvm::ffi::TensorView x_scale,
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView scale,
    double eps,
    int64_t group_size) {
  convrot_fp8::rotate_quantize_layernorm_scale(x_q, x_scale, x, scale, eps, group_size, nullptr);
}

/**
 * \brief convrot_fp8_rotate_quantize_activation on RMSNorm(x) * weight * scale, computed inside the rotate kernel.
 *
 * (x_q, x_scale) are bitwise those of convrot_fp8_rotate_quantize_activation on the BF16 tensor rmsnorm_scale
 * (kernels/ops/diffusion/norm/native_bf16_rmsnorm_triton.py) stores: Z-Image's RMSNorm over the last dimension
 * with every step a BF16 operation, then the products with the norm weight and the scale. Built for CC 10.3 only.
 *
 * \param x_q float8_e4m3fn [M, K] output, contiguous.
 * \param x_scale float32 [M] output.
 * \param x BF16 [M, K], contiguous and 32-byte aligned; K = 3840.
 * \param weight BF16 [K] norm weight, 32-byte aligned.
 * \param scale BF16 [B, K] scale rows at one stride (a multiple of 16 elements), 32-byte aligned, B dividing M:
 *        row m of x takes scale row m / (M / B).
 * \param eps The RMSNorm epsilon; it is added as its BF16 rounding.
 * \param group_size Hadamard group width: 256.
 * \param prologue 5 (Prologue::kRmsNormScale), or 6 (kRmsNormOnePlusScale): scale is a raw modulation and the
 *        factor is the BF16 1 + scale that aten::add stores, formed in the kernel.
 */
void convrot_fp8_rotate_quantize_rmsnorm_scale(
    tvm::ffi::TensorView x_q,
    tvm::ffi::TensorView x_scale,
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView scale,
    double eps,
    int64_t group_size,
    int64_t prologue) {
  convrot_fp8::rotate_quantize_rmsnorm_scale(x_q, x_scale, x, weight, scale, eps, group_size, prologue, nullptr);
}

}  // namespace sglang
