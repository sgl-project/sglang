// SPDX-License-Identifier: Apache-2.0
// Coalesced on-the-fly Marlin-to-BF16 expert weight dequantization for Hopper
// large-M grouped GEMMs. Unpacks Marlin-repacked NVFP4 (e2m1 + processed e4m3
// scales, group size 16) and MXFP8 (e4m3 + bias-folded BF16 scales, group size
// 32) expert tensors into contiguous (experts, N, K) BF16 rows via an 8 KB
// bank-conflict-free XOR-swizzled shared-memory transpose tile.

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <bit>
#include <cstdint>
#include <cuda_bf16.h>
#include <type_traits>

namespace sglang::marlin_moe_dequant {

constexpr int kMarlinTileK = 16;
constexpr int kMarlinTileN = 64;
constexpr int kBlockK = 64;
constexpr int kBlockN = 64;
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;

__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
  __nv_bfloat162 r =
      __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a), *reinterpret_cast<const __nv_bfloat162*>(&b));
  return *reinterpret_cast<const uint32_t*>(&r);
}

// BF16 pair of the nibbles at bits 12-15 and 28-31 of q << kShift, at 2^-126
// of the e2m1 values.
template <int kShift>
__device__ __forceinline__ uint32_t e2m1_pair(uint32_t q) {
  uint32_t sign = kShift ? (q << kShift) & 0x80008000u : q & 0x80008000u;
  uint32_t magnitude = (kShift <= 6 ? q >> (6 - kShift) : q << (kShift - 6)) & 0x01C001C0u;
  return sign | magnitude;
}

// BF16 pair of the bytes at bits 8-15 and 24-31 of q << kShift, at 2^-120 of
// the e4m3 values.
template <int kShift>
__device__ __forceinline__ uint32_t e4m3_pair(uint32_t q) {
  uint32_t sign = kShift ? (q << kShift) & 0x80008000u : q & 0x80008000u;
  uint32_t magnitude = (kShift <= 4 ? q >> (4 - kShift) : q << (kShift - 4)) & 0x07F007F0u;
  return sign | magnitude;
}

// Marlin NVFP4 scale byte kByte of word (high byte of fp16(scale * 2^7) << 1)
// broadcast to both halves of a BF16 pair as scale * 2^118 (zero-guarded so
// scale == 0 stays exact 0.0 instead of 2^96).
template <int kByte>
__device__ __forceinline__ uint32_t nvfp4_scale(uint32_t word) {
  uint32_t raw = (word >> (kByte * 8)) & 0xFFu;
  uint32_t bf16 = raw ? (raw * 16u + 0x6F80u) : 0u;
  return bf16 | (bf16 << 16);
}

__device__ __forceinline__ uint32_t broadcast_lo(uint32_t v) {
  return __byte_perm(v, 0, 0x1010);
}

__device__ __forceinline__ uint32_t broadcast_hi(uint32_t v) {
  return __byte_perm(v, 0, 0x3232);
}

// Each CTA unpacks one (64 N x 64 K) tile of one expert into contiguous
// (experts, N, K) BF16 output. Four warps read four consecutive 16-K Marlin
// tiles, dequantize into XOR-swizzled shared memory (zero bank conflicts), and
// store coalesced 128-bit BF16 vectors to global memory.
template <bool kNvfp4, bool kUsePDL>
__global__ void __launch_bounds__(kThreads) marlin_dequant_kernel(
    const uint32_t* __restrict__ weight,
    const uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ out,
    int size_n,
    int size_k) {
  constexpr int kTileWords = kMarlinTileN * kMarlinTileK / (kNvfp4 ? 8 : 4);
  constexpr uint32_t kBf16TwoFiftySix = 0x43804380u;  // {256.0f, 256.0f}

  // 64 N-rows x 32 BF16-pairs (64 K elements) = 8192 bytes.
  // Column k_pair is XOR-swizzled by ((n & 7) << 2), preserving 16-byte (uint4)
  // alignment for Phase 2 reads while eliminating all bank conflicts in both
  // Phase 1 (4-t x 8-g warp writes) and Phase 2 (8-c4 x 4-row warp reads).
  __shared__ alignas(16) uint32_t smem[kBlockN][kBlockK / 2];

  const int k_tiles = size_k / kMarlinTileK;
  const int n_tiles = size_n / kMarlinTileN;

  const int expert = static_cast<int>(blockIdx.z);
  const int n_tile = static_cast<int>(blockIdx.y);
  const int k_block = static_cast<int>(blockIdx.x);

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;  // 0..7: N offset within each 8-row half-block
  const int t = lane & 3;   // 0..3: K pair offset (2*t, 2*t+1) and (+8, +9)

  const int k_tile = k_block * kWarps + warp;

  device::PDLWaitPrimary<kUsePDL>();

  if (k_tile < k_tiles) {
    const int64_t expert_words = static_cast<int64_t>(k_tiles) * n_tiles * kTileWords;
    const uint32_t* w_tile =
        weight + expert * expert_words + (static_cast<int64_t>(k_tile) * n_tiles + n_tile) * kTileWords;

    const int swiz = g << 2;
    const int k_pair_lo = warp * 8 + t;
    const int k_pair_hi = k_pair_lo + 4;
    const int col_lo = k_pair_lo ^ swiz;
    const int col_hi = k_pair_hi ^ swiz;

    if constexpr (kNvfp4) {
      const uint4 qw = __ldg(reinterpret_cast<const uint4*>(w_tile + lane * 4));
      const uint32_t q[4] = {qw.x, qw.y, qw.z, qw.w};

      const int64_t s_off = (static_cast<int64_t>(expert) * k_tiles + k_tile) * size_n + n_tile * kMarlinTileN + g * 8;
      const uint2 sv = __ldg(reinterpret_cast<const uint2*>(scales + s_off));
      const uint32_t s[2] = {sv.x, sv.y};

#pragma unroll
      for (int bw = 0; bw < 4; ++bw) {
        uint32_t s_lo, s_hi;
        if (bw & 1) {
          s_lo = nvfp4_scale<1>(s[bw >> 1]);
          s_hi = nvfp4_scale<3>(s[bw >> 1]);
        } else {
          s_lo = nvfp4_scale<0>(s[bw >> 1]);
          s_hi = nvfp4_scale<2>(s[bw >> 1]);
        }
        const int n0 = bw * 16 + g;
        const int n1 = n0 + 8;
        smem[n0][col_lo] = bf16x2_mul(bf16x2_mul(e2m1_pair<12>(q[bw]), s_lo), kBf16TwoFiftySix);
        smem[n0][col_hi] = bf16x2_mul(bf16x2_mul(e2m1_pair<8>(q[bw]), s_lo), kBf16TwoFiftySix);
        smem[n1][col_lo] = bf16x2_mul(bf16x2_mul(e2m1_pair<4>(q[bw]), s_hi), kBf16TwoFiftySix);
        smem[n1][col_hi] = bf16x2_mul(bf16x2_mul(e2m1_pair<0>(q[bw]), s_hi), kBf16TwoFiftySix);
      }
    } else {
      const uint4 qw0 = __ldg(reinterpret_cast<const uint4*>(w_tile + lane * 8));
      const uint4 qw1 = __ldg(reinterpret_cast<const uint4*>(w_tile + lane * 8 + 4));
      const uint32_t q[8] = {qw0.x, qw0.y, qw0.z, qw0.w, qw1.x, qw1.y, qw1.z, qw1.w};

      const int s_k_tiles = k_tiles / 2;
      const int64_t s_off =
          ((static_cast<int64_t>(expert) * s_k_tiles + (k_tile >> 1)) * size_n + n_tile * kMarlinTileN + g * 8) * 2;
      const uint4 sv = __ldg(reinterpret_cast<const uint4*>(scales + s_off));
      const uint32_t s[4] = {sv.x, sv.y, sv.z, sv.w};

#pragma unroll
      for (int bw = 0; bw < 4; ++bw) {
        const uint32_t s_lo = broadcast_lo(s[bw]);
        const uint32_t s_hi = broadcast_hi(s[bw]);
        const int n0 = bw * 16 + g;
        const int n1 = n0 + 8;
        smem[n0][col_lo] = bf16x2_mul(e4m3_pair<8>(q[2 * bw]), s_lo);
        smem[n0][col_hi] = bf16x2_mul(e4m3_pair<0>(q[2 * bw]), s_lo);
        smem[n1][col_lo] = bf16x2_mul(e4m3_pair<8>(q[2 * bw + 1]), s_hi);
        smem[n1][col_hi] = bf16x2_mul(e4m3_pair<0>(q[2 * bw + 1]), s_hi);
      }
    }
  }

  __syncthreads();

  const int k_base = k_block * kBlockK;
  const int n_base = n_tile * kBlockN;
  const int r_base = threadIdx.x >> 3;  // 0..15
  const int c4 = threadIdx.x & 7;       // 0..7 (8 BF16 = 16 B per thread)
  const int k_col = k_base + c4 * 8;

  if (k_col < size_k) {
    const auto* smem_u4 = reinterpret_cast<const uint4(*)[8]>(smem);
    __nv_bfloat16* out_expert = out + static_cast<int64_t>(expert) * size_n * size_k;

#pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      const int n_row = r_base + iter * 16;
      const uint4 val = smem_u4[n_row][c4 ^ (n_row & 7)];
      *reinterpret_cast<uint4*>(out_expert + static_cast<int64_t>(n_base + n_row) * size_k + k_col) = val;
    }
  }

  device::PDLTriggerSecondary<kUsePDL>();
}

template <bool kNvfp4, bool kUsePDL>
void run(
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView scales,
    tvm::ffi::TensorView out,
    int64_t size_n,
    int64_t size_k) {
  using namespace host;
  using ScaleT = std::conditional_t<kNvfp4, fp8_e4m3_t, bf16_t>;
  constexpr int64_t kAlignK = kNvfp4 ? kMarlinTileK : 2 * kMarlinTileK;
  constexpr uintptr_t kScaleAlign = kNvfp4 ? 8 : 16;

  CHECK_HOST(size_n > 0 && size_n % kMarlinTileN == 0) << size_n;
  CHECK_HOST(size_k > 0 && size_k % kAlignK == 0) << size_k;

  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto E = SymbolicSize{"num_experts"};
  TensorMatcher({E, -1, -1}).with_dtype<int32_t>().with_device(device).verify(weight);
  TensorMatcher({E, -1, -1}).with_dtype<ScaleT>().with_device(device).verify(scales);
  TensorMatcher({E, size_n, size_k}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(out);

  CHECK_HOST(std::bit_cast<uintptr_t>(weight.data_ptr()) % 16 == 0);
  CHECK_HOST(std::bit_cast<uintptr_t>(scales.data_ptr()) % kScaleAlign == 0);

  const auto num_experts = E.unwrap();
  const auto expected_words = size_k * size_n / (kNvfp4 ? 8 : 4);
  const auto expected_scales = size_k / (kNvfp4 ? 16 : 32) * size_n;
  CHECK_HOST(weight.size(1) * weight.size(2) == expected_words) << weight.size(1) << ' ' << weight.size(2);
  CHECK_HOST(scales.size(1) * scales.size(2) == expected_scales) << scales.size(1) << ' ' << scales.size(2);

  if (num_experts == 0) return;

  const auto k_blocks = static_cast<unsigned>((size_k + kBlockK - 1) / kBlockK);
  const auto n_tiles = static_cast<unsigned>(size_n / kBlockN);
  const dim3 grid(k_blocks, n_tiles, static_cast<unsigned>(num_experts));

  host::LaunchKernel(grid, kThreads, weight.device())
      .config({.use_pdl = kUsePDL})(
          marlin_dequant_kernel<kNvfp4, kUsePDL>,
          static_cast<const uint32_t*>(weight.data_ptr()),
          static_cast<const uint8_t*>(scales.data_ptr()),
          static_cast<__nv_bfloat16*>(out.data_ptr()),
          static_cast<int>(size_n),
          static_cast<int>(size_k));
}

}  // namespace sglang::marlin_moe_dequant
