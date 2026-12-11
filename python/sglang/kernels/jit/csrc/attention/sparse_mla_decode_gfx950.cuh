// Native gfx950 (CDNA4) sparse MLA decode over:
//   - fp8_ds_mla KV rows (656 B/token: 512 fp8 e4m3fn NoPE, 4 fp32 scales, 64 bf16 RoPE), and
//   - BF16 MLA KV rows (1152 B/token: 512 bf16 NoPE + 64 bf16 RoPE, e.g. DFlash2 draft).
//
// Key design choices vs the 1,872-line opus/aiter port:
//   1. Fused register-only BF16 -> MXFP8 Q quantization in the prologue: each lane (n, g)
//      already owns exactly 32 contiguous NoPE dims of one head per K-step (one MXFP8 block),
//      so Q is quantized with zero cross-lane shuffles, zero LDS, zero Triton _mxfp8_quant
//      launch, and zero intermediate HBM traffic (~1.6 GB/step saved at c64 across 24 layers).
//   2. Raw 656-B KV rows DMA'd directly into double-buffered s_kv[2][32 * 656] (41.25 KiB LDS)
//      via branch-free raw_ptr_buffer_load_lds with 64-bit KV pool pointers (removes 2 GiB cap).
//   3. Direct FP8 V PV-GEMM via gfx950 ds_read_b64_tr_b8 + v_cvt_scalef32_pk_bf16_fp8 in
//      registers — eliminates the 67.6 KiB BF16 s_v LDS buffer and dequant-to-LDS round-trip,
//      cutting LDS 3.25x (134 -> 41.25 KiB) and unlocking bpsm = 2..3 (0 spills, 0 scratch).
//   4. Head-split kWarps in {2, 3, 4, 6} eliminates 25% wasted warps at H = 96 and eliminates
//      the bpsm=1 second tail wave at R = 288..384 (c48..c64, L=6).
//   5. XCD L2 swizzle (kXcds = 8) maps all head-blocks, splits, and L draft tokens of each
//      request onto the same XCD so their overlapping top-2048 KV rows hit XCD L2.
//   6. Native HIP split-K merge kernel when num_splits > 1 (zero Triton dependency).

#pragma once

#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>   // For RuntimeCheck

#include <sgl_kernel/utils.cuh>  // For LaunchKernel, SGL_DEVICE

#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace sglang::sparse_mla_decode_gfx950 {

typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef __bf16 bf16x4 __attribute__((ext_vector_type(4)));
typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));
typedef float floatx4 __attribute__((ext_vector_type(4)));
typedef int intx2 __attribute__((ext_vector_type(2)));
typedef int i32x4 __attribute__((ext_vector_type(4)));
typedef int i32x8 __attribute__((ext_vector_type(8)));
typedef __attribute__((address_space(3))) intx2 lds_intx2;
typedef __attribute__((address_space(3))) bf16x4 lds_bf16x4;
typedef unsigned uintx2 __attribute__((ext_vector_type(2)));

constexpr int kDv = 512;
constexpr int kDro = 64;
constexpr int kRow = 656;
constexpr int kRowBf16 = 1152;             // 512 bf16 NoPE (1024 B) + 64 bf16 RoPE (128 B)
constexpr int kRopeOffBf16 = 1024;
constexpr int kStrideBf16 = 1168;          // +16 B LDS pad: bank-conflict-optimal for QK & PV
constexpr int kNsRow = 528;                // 512 B fp8 NoPE + 16 B fp32 scales
constexpr int kRopeRow = 128;              // 64 bf16 RoPE
constexpr int kScaleOff = 512;
constexpr int kRopeOff = 528;
constexpr int kKeys = 32;
constexpr int kTileBytes = kKeys * kRow;
constexpr int kTileBytesBf16 = kKeys * kStrideBf16;
constexpr int kNsTileBytes = kKeys * kNsRow;
constexpr int kRopeTileBytes = kKeys * kRopeRow;
constexpr int kRowChunks = kRow / 16;      // 41 16-B chunks per KV row
constexpr int kNsChunks = kNsRow / 16;     // 33 16-B chunks (NoPE + scales)
constexpr int kRopeChunks = kRopeRow / 16; // 8 16-B chunks (RoPE)
constexpr int kStages = 2;
constexpr int kBufferConfig = 0x00020000;  // gfx950 raw buffer descriptor word 3
constexpr int kXcds = 8;

struct Params {
  const __bf16* q_nope;        // [R, H, 512] bf16
  const __bf16* q_rope;        // [R, H, 64] bf16
  const uint8_t* kv;           // [N, 656] fp8_ds_mla rows
  const int32_t* indices;      // [R, topk] int32 slots
  const int32_t* topk_length;  // [R] int32 active key counts
  __bf16* out;                 // [R, H, 512] bf16
  float* lse;                  // [R, H] fp32 natural-log LSE
  float* o_acc;                // [R * S, H, 512] fp32 (S > 1 only)
  float* lse_acc;              // [R * S, H] fp32 (S > 1 only)
  int kv_rows;
  int64_t sqn_r, sqn_h;        // q_nope element strides
  int64_t sqr_r, sqr_h;        // q_rope element strides
  int R;
  int H;
  int topk;
  int num_splits;
  float qk_scale;              // sm_scale * log2(e)
};

__host__ __device__ inline int ceil_div(int a, int b) {
  return (a + b - 1) / b;
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx950__)

SGL_DEVICE float bf16_lo(uint32_t w) {
  return __uint_as_float(w << 16);
}
SGL_DEVICE float bf16_hi(uint32_t w) {
  return __uint_as_float(w & 0xFFFF0000u);
}
SGL_DEVICE float clamp_fp8(float v) {
  return fminf(fmaxf(v, -448.0f), 448.0f);
}

// Smallest power of two >= v, biased by +127 (UE8M0 in [1, 254]).
SGL_DEVICE uint32_t e8m0_ceil(float v) {
  const uint32_t b = __float_as_uint(v);
  int e = static_cast<int>((b >> 23) & 0xFFu) + ((b & 0x7FFFFFu) != 0 ? 1 : 0);
  e = e < 1 ? 1 : (e > 254 ? 254 : e);
  return static_cast<uint32_t>(e);
}

SGL_DEVICE float rcp_pow2_e8m0(uint32_t code) {
  return code <= 253u ? __uint_as_float((254u - code) << 23) : 0x1p-127f;
}

// Quantize 32 contiguous bf16 channels held by one lane into 32 OCP E4M3FN bytes + UE8M0 scale.
SGL_DEVICE void quant32_bf16_to_mxfp8(
    const i32x4& x0,
    const i32x4& x1,
    const i32x4& x2,
    const i32x4& x3,
    i32x8& out_fp8,
    uint32_t& out_code) {
  const uint32_t w[16] = {
      static_cast<uint32_t>(x0[0]), static_cast<uint32_t>(x0[1]),
      static_cast<uint32_t>(x0[2]), static_cast<uint32_t>(x0[3]),
      static_cast<uint32_t>(x1[0]), static_cast<uint32_t>(x1[1]),
      static_cast<uint32_t>(x1[2]), static_cast<uint32_t>(x1[3]),
      static_cast<uint32_t>(x2[0]), static_cast<uint32_t>(x2[1]),
      static_cast<uint32_t>(x2[2]), static_cast<uint32_t>(x2[3]),
      static_cast<uint32_t>(x3[0]), static_cast<uint32_t>(x3[1]),
      static_cast<uint32_t>(x3[2]), static_cast<uint32_t>(x3[3]),
  };
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    amax = fmaxf(amax, fmaxf(fabsf(bf16_lo(w[i])), fabsf(bf16_hi(w[i]))));
  }
  const uint32_t code = e8m0_ceil(fmaxf(amax, 1e-30f) * (1.0f / 448.0f));
  out_code = code;
  const float inv = rcp_pow2_e8m0(code);
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const float a = clamp_fp8(bf16_lo(w[2 * q]) * inv);
    const float b = clamp_fp8(bf16_hi(w[2 * q]) * inv);
    const float c = clamp_fp8(bf16_lo(w[2 * q + 1]) * inv);
    const float d = clamp_fp8(bf16_hi(w[2 * q + 1]) * inv);
    int pk = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(c, d, pk, true);
    out_fp8[q] = pk;
  }
}

SGL_DEVICE bf16x8 cvt_fp8x8(intx2 v) {
  const bf16x2 a = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(v[0], 1.0f, false);
  const bf16x2 b = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(v[0], 1.0f, true);
  const bf16x2 c = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(v[1], 1.0f, false);
  const bf16x2 d = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(v[1], 1.0f, true);
  return bf16x8{a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]};
}

SGL_DEVICE void lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
}

SGL_DEVICE floatx4 mfma_bf16(bf16x8 a, bf16x8 b, floatx4 c) {
  return __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, b, c, 0, 0, 0);
}

template <int EK>
SGL_DEVICE floatx4 mfma_fp8_scale(i32x8 a, i32x8 b, floatx4 c, uint32_t sa, uint32_t sb) {
  return __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(
      a, b, c, 0, 0, EK, static_cast<int>(sa), EK, static_cast<int>(sb));
}

SGL_DEVICE float xmax32(float x) {
  const uintx2 r = __builtin_amdgcn_permlane32_swap(__float_as_uint(x), __float_as_uint(x), false, true);
  return fmaxf(__uint_as_float(r[0]), __uint_as_float(r[1]));
}
SGL_DEVICE float xmax16(float x) {
  const uintx2 r = __builtin_amdgcn_permlane16_swap(__float_as_uint(x), __float_as_uint(x), false, true);
  return fmaxf(__uint_as_float(r[0]), __uint_as_float(r[1]));
}
SGL_DEVICE float xsum32(float x) {
  const uintx2 r = __builtin_amdgcn_permlane32_swap(__float_as_uint(x), __float_as_uint(x), false, true);
  return __uint_as_float(r[0]) + __uint_as_float(r[1]);
}
SGL_DEVICE float xsum16(float x) {
  const uintx2 r = __builtin_amdgcn_permlane16_swap(__float_as_uint(x), __float_as_uint(x), false, true);
  return __uint_as_float(r[0]) + __uint_as_float(r[1]);
}

template <int kWarps, int kMinBlocks, bool kSplitRope = false, bool kKvBf16 = false>
__global__ __launch_bounds__(64 * kWarps, kMinBlocks)
void sparse_mla_decode_kernel(const Params p) {
  static_assert(!(kKvBf16 && kSplitRope), "Split-RoPE applies to fp8_ds_mla only");
  // FP8 unified mode: s_kv[2][32 * 656] (42.2 KiB, 1 barrier/tile, bpsm=2..3).
  // FP8 split-RoPE mode: s_ns[2][32 * 528] + s_rope[1][32 * 128] (37.25 KiB <= 40 KiB, bpsm=4).
  // BF16 mode: s_kv[2][32 * 1168] (73.25 KiB <= 80 KiB, bpsm=2; +16 B stride pad for bank-conflict-free QK & PV).
  constexpr int kStride = kKvBf16 ? kStrideBf16 : (kSplitRope ? kNsRow : kRow);
  constexpr int kMainBytes = kKvBf16 ? kTileBytesBf16 : (kSplitRope ? kNsTileBytes : kTileBytes);
  __shared__ __attribute__((aligned(16))) uint8_t s_kv[kStages][kMainBytes];
  __shared__ __attribute__((aligned(16))) uint8_t s_rope[kSplitRope ? kRopeTileBytes : 16];
  __shared__ __attribute__((aligned(16))) float s_mask[kStages][kKeys];

  constexpr int kHeadTile = 16 * kWarps;
  const int HB = ceil_div(p.H, kHeadTile);
  const int S = p.num_splits;
  const int total_blocks = static_cast<int>(gridDim.x);
  const int b = static_cast<int>(blockIdx.x);
  const int qx = total_blocks / kXcds;
  const int lin = b < qx * kXcds ? (b % kXcds) * qx + b / kXcds : b;
  const int per_row = HB * S;
  const int row = lin / per_row;
  const int rem = lin - row * per_row;
  const int hb = rem / S;
  const int split = rem - hb * S;

  int tid = threadIdx.x;
  asm volatile("" : "+v"(tid));
  const int w = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int l = tid & 63;
  const int n = l & 15;
  const int g = l >> 4;
  const int head = hb * kHeadTile + w * 16 + n;
  const bool head_ok = head < p.H;

  // Split key range for this (row, split), whole 32-key tiles per split.
  const int num_keys = min(max(p.topk_length[row], 0), p.topk);
  const int split_keys = ceil_div(ceil_div(num_keys, kKeys), S) * kKeys;
  const int kv_begin = min(split * split_keys, num_keys);
  const int valid_kv_len = min(kv_begin + split_keys, num_keys) - kv_begin;
  const int ntiles = ceil_div(valid_kv_len, kKeys);
  const int32_t* idx_row = p.indices + static_cast<int64_t>(row) * p.topk + kv_begin;

  // Prologue: strided Q load (native BF16 for kKvBf16, fused MXFP8 quant for fp8_ds_mla).
  std::conditional_t<kKvBf16, bf16x8, i32x8> qn[kKvBf16 ? 16 : 4];
  uint32_t scale_q = 0;
  bf16x8 qr[2];
  const i32x4 z4 = {0, 0, 0, 0};
  const bf16x8 z8 = {};
  {
    if constexpr (kKvBf16) {
      const __bf16* qnp =
          p.q_nope + static_cast<int64_t>(row) * p.sqn_r + static_cast<int64_t>(head) * p.sqn_h + g * 8;
#pragma unroll
      for (int ek = 0; ek < 16; ++ek) {
        qn[ek] = head_ok ? *reinterpret_cast<const bf16x8*>(qnp + ek * 32) : z8;
      }
    } else {
      const __bf16* qnp =
          p.q_nope + static_cast<int64_t>(row) * p.sqn_r + static_cast<int64_t>(head) * p.sqn_h + g * 32;
#pragma unroll
      for (int ek = 0; ek < 4; ++ek) {
        i32x4 x0 = z4, x1 = z4, x2 = z4, x3 = z4;
        if (head_ok) {
          const i32x4* src = reinterpret_cast<const i32x4*>(qnp + ek * 128);
          x0 = src[0];
          x1 = src[1];
          x2 = src[2];
          x3 = src[3];
        }
        uint32_t code;
        i32x8 q_raw;
        quant32_bf16_to_mxfp8(x0, x1, x2, x3, q_raw, code);
        scale_q |= (code << (ek * 8));
        // gfx950 mfma_scale_f32_16x16x128_f8f6f4 maps lane (n, g)'s data to
        // v[0..3] = K[g*16..g*16+15], v[4..7] = K[64+g*16..64+g*16+15], while
        // lane (n, g)'s scale applies to MXFP8 block g = K[g*32..g*32+31].
        // Permute the quantized 32-element block across the 4 lane-groups g=0..3.
        const int src0 = (((g >> 1) << 4) | n) << 2;
        const int src1 = (((2 + (g >> 1)) << 4) | n) << 2;
        const bool take_hi = (g & 1) != 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int lo0 = __builtin_amdgcn_ds_bpermute(src0, q_raw[i]);
          const int hi0 = __builtin_amdgcn_ds_bpermute(src0, q_raw[4 + i]);
          qn[ek][i] = take_hi ? hi0 : lo0;
          const int lo1 = __builtin_amdgcn_ds_bpermute(src1, q_raw[i]);
          const int hi1 = __builtin_amdgcn_ds_bpermute(src1, q_raw[4 + i]);
          qn[ek][4 + i] = take_hi ? hi1 : lo1;
        }
      }
    }
    const __bf16* qrp =
        p.q_rope + static_cast<int64_t>(row) * p.sqr_r + static_cast<int64_t>(head) * p.sqr_h + g * 8;
#pragma unroll
    for (int ekr = 0; ekr < 2; ++ekr) {
      qr[ekr] = head_ok ? *reinterpret_cast<const bf16x8*>(qrp + ekr * 32) : z8;
    }
  }

  float m_i = -INFINITY;
  float l_i = 0.0f;
  floatx4 acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i)
    acc[i] = floatx4{0, 0, 0, 0};

  if (ntiles > 0) {
    // Raw clamped index load without masking so the load result has no immediate consumer
    // and stays in flight while the current tile's QK/PV MFMAs run.
    auto load_raw_idx = [&](int j) -> int {
      const int k = j * kKeys + (l & 31);
      return idx_row[min(k, valid_kv_len - 1)];
    };
    const uint32_t lds_kv_base = static_cast<uint32_t>(
        reinterpret_cast<uintptr_t>((__attribute__((address_space(3))) const void*)&s_kv[0][0]));
    const int voff_dma = l * 16;
    auto issue_one = [&](int stage, int r, int vidx) {
      const int id = __builtin_amdgcn_readlane(vidx, r);
      const bool ok = static_cast<uint32_t>(id) < static_cast<uint32_t>(p.kv_rows);
      const int64_t safe_id = ok ? static_cast<int64_t>(id) : 0;
      if constexpr (kKvBf16) {
        const uint32_t rec = ok ? static_cast<uint32_t>(kRopeOffBf16) : 0u;
        const uint32_t dst = __builtin_amdgcn_readfirstlane(
            lds_kv_base + static_cast<uint32_t>(stage * kTileBytesBf16 + r * kStrideBf16));
        const __amdgpu_buffer_rsrc_t rsrc_row = __builtin_amdgcn_make_buffer_rsrc(
            const_cast<uint8_t*>(p.kv + safe_id * kRowBf16), 0, rec, kBufferConfig);
        // Inline asm prevents LLVM SIInsertWaitcnts from inserting a spurious s_waitcnt vmcnt(1)
        // before tile j's QK ds_read_b128 (which otherwise serializes tile j+1's DMAs).
        asm volatile(
            "s_mov_b32 m0, %1\n\t"
            "s_nop 0\n\t"
            "buffer_load_dwordx4 %0, %2, 0 offen lds"
            :: "v"(voff_dma), "s"(dst), "s"(rsrc_row)
            : "memory");
      } else {
        const uint32_t rec = ok ? static_cast<uint32_t>(kStride) : 0u;
        auto* dst = (__attribute__((address_space(3))) void*)&s_kv[stage][r * kStride];
        const __amdgpu_buffer_rsrc_t rsrc_row = __builtin_amdgcn_make_buffer_rsrc(
            const_cast<uint8_t*>(p.kv + safe_id * kRow), 0, rec, kBufferConfig);
        __builtin_amdgcn_raw_ptr_buffer_load_lds(rsrc_row, dst, 16, l * 16, 0, 0, 0);
      }
    };
    auto issue_one_bf16_rope = [&](int stage, int r, int vidx) {
      const int id = __builtin_amdgcn_readlane(vidx, r);
      const bool ok = static_cast<uint32_t>(id) < static_cast<uint32_t>(p.kv_rows);
      const int64_t safe_id = ok ? static_cast<int64_t>(id) : 0;
      const uint32_t rec = ok ? static_cast<uint32_t>(kRopeRow) : 0u;
      const uint32_t dst = __builtin_amdgcn_readfirstlane(
          lds_kv_base + static_cast<uint32_t>(stage * kTileBytesBf16 + r * kStrideBf16 + kRopeOffBf16));
      const __amdgpu_buffer_rsrc_t rsrc_row = __builtin_amdgcn_make_buffer_rsrc(
          const_cast<uint8_t*>(p.kv + safe_id * kRowBf16 + kRopeOffBf16), 0, rec, kBufferConfig);
      asm volatile(
          "s_mov_b32 m0, %1\n\t"
          "s_nop 0\n\t"
          "buffer_load_dwordx4 %0, %2, 0 offen lds"
          :: "v"(voff_dma), "s"(dst), "s"(rsrc_row)
          : "memory");
    };
    auto issue_one_rope = [&](int r, int vidx) {
      const int id = __builtin_amdgcn_readlane(vidx, r);
      const bool ok = static_cast<uint32_t>(id) < static_cast<uint32_t>(p.kv_rows);
      const int64_t safe_id = ok ? static_cast<int64_t>(id) : 0;
      const uint32_t rec = ok ? static_cast<uint32_t>(kRopeRow) : 0u;
      auto* dst = (__attribute__((address_space(3))) void*)&s_rope[r * kRopeRow];
      const __amdgpu_buffer_rsrc_t rsrc_row = __builtin_amdgcn_make_buffer_rsrc(
          const_cast<uint8_t*>(p.kv + safe_id * kRow + kRopeOff), 0, rec, kBufferConfig);
      __builtin_amdgcn_raw_ptr_buffer_load_lds(rsrc_row, dst, 16, l * 16, 0, 0, 0);
    };
    auto issue_kv = [&](int stage, int vidx_raw, int tile_j) {
      const int k = tile_j * kKeys + (l & 31);
      int vidx = (k < valid_kv_len) ? vidx_raw : -1;
      asm volatile("" : "+v"(vidx));
      if (w == 0 && l < kKeys) s_mask[stage][l] = vidx >= 0 ? 0.0f : -INFINITY;
      constexpr int kFullIters = kKeys / kWarps;
      if constexpr (kKvBf16) {
        // Pass 1: 1024 B NoPE across all 64 lanes (16 B/lane, 0 EXEC masks).
#pragma unroll
        for (int it = 0; it < kFullIters; ++it) {
          issue_one(stage, it * kWarps + w, vidx);
        }
        if constexpr (kKeys % kWarps != 0) {
          const int r = kFullIters * kWarps + w;
          if (r < kKeys) issue_one(stage, r, vidx);
        }
        // Pass 2: 128 B RoPE across lanes 0..7 (single EXEC mask).
        if (l < kRopeChunks) {
#pragma unroll
          for (int it = 0; it < kFullIters; ++it) {
            issue_one_bf16_rope(stage, it * kWarps + w, vidx);
          }
          if constexpr (kKeys % kWarps != 0) {
            const int r = kFullIters * kWarps + w;
            if (r < kKeys) issue_one_bf16_rope(stage, r, vidx);
          }
        }
      } else {
        constexpr int kMainChunks = kSplitRope ? kNsChunks : kRowChunks;
        if (l < kMainChunks) {
#pragma unroll
          for (int it = 0; it < kFullIters; ++it) {
            issue_one(stage, it * kWarps + w, vidx);
          }
          if constexpr (kKeys % kWarps != 0) {
            const int r = kFullIters * kWarps + w;
            if (r < kKeys) issue_one(stage, r, vidx);
          }
        }
      }
    };
    auto issue_rope = [&](int vidx_raw, int tile_j) {
      if constexpr (kSplitRope) {
        const int k = tile_j * kKeys + (l & 31);
        int vidx = (k < valid_kv_len) ? vidx_raw : -1;
        asm volatile("" : "+v"(vidx));
        if (l < kRopeChunks) {
          constexpr int kFullIters = kKeys / kWarps;
#pragma unroll
          for (int it = 0; it < kFullIters; ++it) {
            issue_one_rope(it * kWarps + w, vidx);
          }
          if constexpr (kKeys % kWarps != 0) {
            const int r = kFullIters * kWarps + w;
            if (r < kKeys) issue_one_rope(r, vidx);
          }
        }
      }
    };

    const int v_j = n >> 1;
    const int v_key = v_j < 4 ? g * 4 + v_j : 16 + g * 4 + (v_j - 4);
    const int v_off = kKvBf16 ? ((l >> 2) * kStrideBf16 + (l & 3) * 8)
                              : (v_key * kStride + (n & 1) * 8);

    const int vidx0 = load_raw_idx(0);
    issue_kv(0, vidx0, 0);
    issue_rope(vidx0, 0);
    int vidx_next = load_raw_idx(1);

    for (int j = 0; j < ntiles; ++j) {
      const int stage = j & 1;
      // Tile j's DMAs must have landed; exactly one index load was issued after them.
      asm volatile("s_waitcnt vmcnt(1)" ::: "memory");
      lds_barrier();
      const int vidx_cur_next = vidx_next;
      if (j + 1 < ntiles) {
        issue_kv(stage ^ 1, vidx_cur_next, j + 1);
        if constexpr (!kSplitRope) {
          vidx_next = load_raw_idx(j + 2);
        }
      }

      const uint8_t* kvs = s_kv[stage];
      floatx4 c0 = {0, 0, 0, 0}, c1 = {0, 0, 0, 0};

      if constexpr (kKvBf16) {
        const uint8_t* kp0 = kvs + n * kStrideBf16 + g * 16;
        const uint8_t* kp1 = kp0 + 16 * kStrideBf16;
#pragma unroll
        for (int ek = 0; ek < 16; ++ek) {
          const bf16x8 k0 = *reinterpret_cast<const bf16x8*>(kp0 + ek * 64);
          const bf16x8 k1 = *reinterpret_cast<const bf16x8*>(kp1 + ek * 64);
          c0 = mfma_bf16(k0, qn[ek], c0);
          c1 = mfma_bf16(k1, qn[ek], c1);
        }
        const uint8_t* krp0 = kvs + n * kStrideBf16 + kRopeOffBf16 + g * 16;
        const uint8_t* krp1 = krp0 + 16 * kStrideBf16;
#pragma unroll
        for (int ekr = 0; ekr < 2; ++ekr) {
          const bf16x8 kr0 = *reinterpret_cast<const bf16x8*>(krp0 + ekr * 64);
          const bf16x8 kr1 = *reinterpret_cast<const bf16x8*>(krp1 + ekr * 64);
          c0 = mfma_bf16(kr0, qr[ekr], c0);
          c1 = mfma_bf16(kr1, qr[ekr], c1);
        }
      } else {
        const uint4 s4_0 = *reinterpret_cast<const uint4*>(kvs + n * kStride + kScaleOff);
        const uint4 s4_1 = *reinterpret_cast<const uint4*>(kvs + (16 + n) * kStride + kScaleOff);
        const uint32_t sk0 = ((s4_0.x >> 23) & 0xFFu) | (((s4_0.y >> 23) & 0xFFu) << 8) |
                             (((s4_0.z >> 23) & 0xFFu) << 16) | (((s4_0.w >> 23) & 0xFFu) << 24);
        const uint32_t sk1 = ((s4_1.x >> 23) & 0xFFu) | (((s4_1.y >> 23) & 0xFFu) << 8) |
                             (((s4_1.z >> 23) & 0xFFu) << 16) | (((s4_1.w >> 23) & 0xFFu) << 24);

        const uint8_t* kp0 = kvs + n * kStride + g * 16;
        const uint8_t* kp1 = kp0 + 16 * kStride;
#define QK_STEP(EK)                                                                  \
        {                                                                            \
          const i32x4 a0 = *reinterpret_cast<const i32x4*>(kp0 + (EK) * 128);        \
          const i32x4 a1 = *reinterpret_cast<const i32x4*>(kp0 + (EK) * 128 + 64);   \
          const i32x8 kv0 = __builtin_shufflevector(a0, a1, 0, 1, 2, 3, 4, 5, 6, 7); \
          const i32x4 b0 = *reinterpret_cast<const i32x4*>(kp1 + (EK) * 128);        \
          const i32x4 b1 = *reinterpret_cast<const i32x4*>(kp1 + (EK) * 128 + 64);   \
          const i32x8 kv1 = __builtin_shufflevector(b0, b1, 0, 1, 2, 3, 4, 5, 6, 7); \
          c0 = mfma_fp8_scale<EK>(kv0, qn[EK], c0, sk0, scale_q);                    \
          c1 = mfma_fp8_scale<EK>(kv1, qn[EK], c1, sk1, scale_q);                    \
        }
        QK_STEP(0);
        __builtin_amdgcn_sched_barrier(0);
        QK_STEP(1);
        __builtin_amdgcn_sched_barrier(0);
        QK_STEP(2);
        __builtin_amdgcn_sched_barrier(0);
        QK_STEP(3);
        __builtin_amdgcn_sched_barrier(0);
#undef QK_STEP

        const uint8_t* krp0 = kSplitRope ? (s_rope + n * kRopeRow + g * 16)
                                         : (kvs + n * kRow + kRopeOff + g * 16);
        const uint8_t* krp1 = krp0 + 16 * (kSplitRope ? kRopeRow : kRow);
#pragma unroll
        for (int ekr = 0; ekr < 2; ++ekr) {
          const bf16x8 kr0 = *reinterpret_cast<const bf16x8*>(krp0 + ekr * 64);
          const bf16x8 kr1 = *reinterpret_cast<const bf16x8*>(krp1 + ekr * 64);
          c0 = mfma_bf16(kr0, qr[ekr], c0);
          c1 = mfma_bf16(kr1, qr[ekr], c1);
        }

        if constexpr (kSplitRope) {
          if (j + 1 < ntiles) {
            lds_barrier();
            issue_rope(vidx_cur_next, j + 1);
            vidx_next = load_raw_idx(j + 2);
          }
        }
      }

      // Online softmax (log2 domain, lazy rescale threshold 8.0)
      const floatx4 mk0 = *reinterpret_cast<const floatx4*>(&s_mask[stage][g * 4]);
      const floatx4 mk1 = *reinterpret_cast<const floatx4*>(&s_mask[stage][16 + g * 4]);
      float sv[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        sv[i] = fmaf(c0[i], p.qk_scale, mk0[i]);
        sv[4 + i] = fmaf(c1[i], p.qk_scale, mk1[i]);
      }
      float mloc = fmaxf(
          fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3])),
          fmaxf(fmaxf(sv[4], sv[5]), fmaxf(sv[6], sv[7])));
      mloc = xmax16(xmax32(mloc));
      if (__builtin_amdgcn_ballot_w64(mloc > m_i + 8.0f) != 0) {
        const float m_new = fmaxf(m_i, mloc);
        const float alpha = __builtin_amdgcn_exp2f(m_i - (m_new == -INFINITY ? 0.0f : m_new));
        l_i *= alpha;
#pragma unroll
        for (int i = 0; i < 32; ++i)
          acc[i] *= alpha;
        m_i = m_new;
      }
      const float m_use = m_i == -INFINITY ? 0.0f : m_i;
      float p0[4], p1[4];
      float psum = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        p0[i] = __builtin_amdgcn_exp2f(sv[i] - m_use);
        p1[i] = __builtin_amdgcn_exp2f(sv[4 + i] - m_use);
        psum += p0[i] + p1[i];
      }
      l_i += psum;

      if constexpr (kKvBf16) {
        // Direct BF16 PV via gfx950 ds_read_b64_tr_b16 (zero dequant, zero scales).
        const bf16x8 pb = {
            static_cast<__bf16>(p0[0]), static_cast<__bf16>(p0[1]),
            static_cast<__bf16>(p0[2]), static_cast<__bf16>(p0[3]),
            static_cast<__bf16>(p1[0]), static_cast<__bf16>(p1[1]),
            static_cast<__bf16>(p1[2]), static_cast<__bf16>(p1[3]),
        };
        __builtin_amdgcn_sched_barrier(0);
        bf16x4 v0_cur = __builtin_amdgcn_ds_read_tr16_b64_v4bf16((lds_bf16x4*)(kvs + v_off));
        bf16x4 v1_cur = __builtin_amdgcn_ds_read_tr16_b64_v4bf16((lds_bf16x4*)(kvs + v_off + 16 * kStrideBf16));
#pragma unroll
        for (int nb = 0; nb < 32; ++nb) {
          bf16x4 v0_nxt, v1_nxt;
          if (nb + 1 < 32) {
            const int next_off = v_off + (nb + 1) * 32;
            v0_nxt = __builtin_amdgcn_ds_read_tr16_b64_v4bf16((lds_bf16x4*)(kvs + next_off));
            v1_nxt = __builtin_amdgcn_ds_read_tr16_b64_v4bf16((lds_bf16x4*)(kvs + next_off + 16 * kStrideBf16));
          }
          const bf16x8 v_tile = {
              v0_cur[0], v0_cur[1], v0_cur[2], v0_cur[3],
              v1_cur[0], v1_cur[1], v1_cur[2], v1_cur[3],
          };
          acc[nb] = mfma_bf16(v_tile, pb, acc[nb]);
          if (nb + 1 < 32) {
            v0_cur = v0_nxt;
            v1_cur = v1_nxt;
          }
        }
      } else {
        // PV over all 4 128-dim scale groups directly from FP8 s_kv[stage] via ds_read_b64_tr_b8.
#pragma unroll
        for (int dg = 0; dg < 4; ++dg) {
          __builtin_amdgcn_sched_barrier(0);
          bf16x8 pb;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float s0 = *reinterpret_cast<const float*>(kvs + (g * 4 + i) * kStride + kScaleOff + 4 * dg);
            const float s1 = *reinterpret_cast<const float*>(kvs + (16 + g * 4 + i) * kStride + kScaleOff + 4 * dg);
            pb[i] = static_cast<__bf16>(p0[i] * s0);
            pb[4 + i] = static_cast<__bf16>(p1[i] * s1);
          }
          intx2 v_cur = __builtin_amdgcn_ds_read_tr8_b64_v2i32((lds_intx2*)(kvs + v_off + dg * 128));
#pragma unroll
          for (int nb = 0; nb < 8; ++nb) {
            intx2 v_nxt;
            if (nb + 1 < 8) {
              v_nxt = __builtin_amdgcn_ds_read_tr8_b64_v2i32((lds_intx2*)(kvs + v_off + dg * 128 + (nb + 1) * 16));
            }
            acc[dg * 8 + nb] = mfma_bf16(cvt_fp8x8(v_cur), pb, acc[dg * 8 + nb]);
            if (nb + 1 < 8) v_cur = v_nxt;
          }
        }
      }
    }
  }

  if (!head_ok) return;
  const float l_tot = xsum16(xsum32(l_i));
  const float inv = l_tot > 0.0f ? 1.0f / l_tot : 0.0f;
  constexpr float kLn2 = 0.69314718055994531f;

  if (S == 1) {
    __bf16* op = p.out + (static_cast<int64_t>(row) * p.H + head) * kDv + g * 4;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const bf16x4 o = {
          static_cast<__bf16>(acc[i][0] * inv),
          static_cast<__bf16>(acc[i][1] * inv),
          static_cast<__bf16>(acc[i][2] * inv),
          static_cast<__bf16>(acc[i][3] * inv)};
      *reinterpret_cast<bf16x4*>(op + i * 16) = o;
    }
    if (g == 0) {
      p.lse[static_cast<int64_t>(row) * p.H + head] =
          l_tot > 0.0f ? (m_i + log2f(l_tot)) * kLn2 : -INFINITY;
    }
  } else {
    const int64_t slot = static_cast<int64_t>(row) * S + split;
    float* op = p.o_acc + (slot * p.H + head) * kDv + g * 4;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      *reinterpret_cast<floatx4*>(op + i * 16) = acc[i] * inv;
    }
    if (g == 0) {
      p.lse_acc[slot * p.H + head] =
          l_tot > 0.0f ? (m_i + log2f(l_tot)) * kLn2 : -INFINITY;
    }
  }
}

__global__ __launch_bounds__(128) void sparse_mla_decode_merge_kernel(
    const float* __restrict__ o_acc,
    const float* __restrict__ lse_acc,
    __bf16* __restrict__ out,
    float* __restrict__ lse,
    int H,
    int S) {
  const int pid = static_cast<int>(blockIdx.x);
  const int r = pid / H;
  const int h = pid - r * H;
  const int d = static_cast<int>(threadIdx.x) * 4;
  float lmax = -INFINITY;
  for (int s = 0; s < S; ++s) {
    float v = lse_acc[(static_cast<int64_t>(r) * S + s) * H + h];
    if (v < -1e30f) v = -INFINITY;
    lmax = fmaxf(lmax, v);
  }
  const float lmax_use = (lmax == -INFINITY) ? 0.0f : lmax;
  float denom = 0.0f;
  floatx4 acc = {0, 0, 0, 0};
  for (int s = 0; s < S; ++s) {
    const int64_t slot = (static_cast<int64_t>(r) * S + s) * H + h;
    float v = lse_acc[slot];
    if (v < -1e30f) v = -INFINITY;
    const float w = (v == -INFINITY) ? 0.0f : expf(v - lmax_use);
    denom += w;
    if (w != 0.0f) {
      acc += *reinterpret_cast<const floatx4*>(o_acc + slot * kDv + d) * w;
    }
  }
  const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
  const bf16x4 o = {
      static_cast<__bf16>(acc[0] * inv),
      static_cast<__bf16>(acc[1] * inv),
      static_cast<__bf16>(acc[2] * inv),
      static_cast<__bf16>(acc[3] * inv)};
  *reinterpret_cast<bf16x4*>(out + static_cast<int64_t>(pid) * kDv + d) = o;
  if (threadIdx.x == 0) {
    lse[pid] = denom > 0.0f ? (lmax + logf(denom)) : -INFINITY;
  }
}

#else

template <int kWarps, int kMinBlocks, bool kSplitRope = false, bool kKvBf16 = false>
__global__ void sparse_mla_decode_kernel(const Params) {}

__global__ void sparse_mla_decode_merge_kernel(
    const float*, const float*, __bf16*, float*, int, int) {}

#endif

}  // namespace sglang::sparse_mla_decode_gfx950

namespace sglang {

struct SparseMlaDecodeGfx950Kernel {
  static void run(
      const tvm::ffi::TensorView q_nope,                        // [R, H, 512] bf16
      const tvm::ffi::TensorView q_rope,                        // [R, H, 64] bf16
      const tvm::ffi::TensorView kv,                            // [N, 656] uint8
      const tvm::ffi::TensorView indices,                       // [R, topk] int32
      const tvm::ffi::TensorView topk_length,                   // [R] int32
      const tvm::ffi::Optional<tvm::ffi::TensorView> o_accum,   // [R * S, H, 512] fp32 (S > 1)
      const tvm::ffi::Optional<tvm::ffi::TensorView> lse_accum, // [R * S, H] fp32 (S > 1)
      const tvm::ffi::TensorView out,                           // [R, H, 512] bf16
      const tvm::ffi::TensorView lse,                           // [R, H] fp32
      const double sm_scale,
      const int64_t num_splits,
      const int64_t warps_req) {
    using namespace host;
    using namespace sparse_mla_decode_gfx950;

    const int64_t R = q_nope.size(0);
    const int64_t H = q_nope.size(1);
    RuntimeCheck(
        q_nope.ndim() == 3 && q_nope.size(2) == kDv && q_nope.stride(2) == 1 &&
            (q_nope.stride(0) % 8 == 0) && (q_nope.stride(1) % 8 == 0),
        "q_nope must be [R, H, 512] bf16 with unit last stride and 16-B aligned row/head strides");
    RuntimeCheck(
        q_rope.ndim() == 3 && q_rope.size(0) == R && q_rope.size(1) == H && q_rope.size(2) == kDro &&
            q_rope.stride(2) == 1 && (q_rope.stride(0) % 8 == 0) && (q_rope.stride(1) % 8 == 0),
        "q_rope must be [R, H, 64] bf16 with unit last stride and 16-B aligned row/head strides");
    const int64_t row_bytes = kv.size(1);
    RuntimeCheck(
        kv.ndim() == 2 && (row_bytes == kRow || row_bytes == kRowBf16) &&
            kv.stride(1) == 1 && kv.stride(0) == row_bytes,
        "kv must be [N, 656] (fp8_ds_mla) or [N, 1152] (bf16) uint8");
    const bool kv_bf16 = (row_bytes == kRowBf16);
    RuntimeCheck(kv.size(0) < (int64_t{1} << 31), "kv row count must fit int32");
    RuntimeCheck(
        indices.ndim() == 2 && indices.size(0) == R && indices.stride(1) == 1 &&
            indices.stride(0) == indices.size(1),
        "indices must be contiguous [R, topk] int32");
    RuntimeCheck(topk_length.size(0) >= R, "topk_length must have at least R entries");
    RuntimeCheck(
        out.size(0) == R && out.size(1) == H && out.size(2) == kDv && out.stride(2) == 1 &&
            out.stride(1) == kDv && out.stride(0) == H * kDv && lse.stride(0) == H,
        "out / lse must be dense [R, H, 512] / [R, H]");
    RuntimeCheck(H > 0 && H % 16 == 0 && H <= 128, "H must be a positive multiple of 16, <= 128");
    RuntimeCheck(num_splits >= 1 && (num_splits & (num_splits - 1)) == 0, "num_splits must be a power of two");
    if (R == 0) return;

    float* o_acc_ptr = nullptr;
    float* lse_acc_ptr = nullptr;
    if (num_splits > 1) {
      RuntimeCheck(o_accum.has_value() && lse_accum.has_value(), "o_accum and lse_accum required for num_splits > 1");
      o_acc_ptr = static_cast<float*>(o_accum.value().data_ptr());
      lse_acc_ptr = static_cast<float*>(lse_accum.value().data_ptr());
    }

    int warps = static_cast<int>(warps_req);
    if (warps <= 0) {
      if (kv_bf16) {
        if (H == 96) {
          warps = R <= 128 ? 3 : 6;
        } else if (H % 48 == 0) {
          warps = 3;
        } else if (H % 64 == 0 || H <= 32) {
          warps = 4;
        } else {
          warps = 2;
        }
      } else if (H == 96) {
        if (R <= 128) {
          warps = 3;
        } else if (R <= 256) {
          warps = 6;
        } else if (R <= 341) {
          warps = 2;
        } else {
          warps = 3;
        }
      } else if (H % 48 == 0) {
        warps = 3;
      } else if (H % 64 == 0 || H <= 32) {
        warps = 4;
      } else {
        warps = 2;
      }
    }

    constexpr double kLog2E = 1.4426950408889634;
    Params p{};
    p.q_nope = static_cast<const __bf16*>(q_nope.data_ptr());
    p.q_rope = static_cast<const __bf16*>(q_rope.data_ptr());
    p.kv = static_cast<const uint8_t*>(kv.data_ptr());
    p.indices = static_cast<const int32_t*>(indices.data_ptr());
    p.topk_length = static_cast<const int32_t*>(topk_length.data_ptr());
    p.out = static_cast<__bf16*>(out.data_ptr());
    p.lse = static_cast<float*>(lse.data_ptr());
    p.o_acc = o_acc_ptr;
    p.lse_acc = lse_acc_ptr;
    p.kv_rows = static_cast<int>(kv.size(0));
    p.sqn_r = q_nope.stride(0);
    p.sqn_h = q_nope.stride(1);
    p.sqr_r = q_rope.stride(0);
    p.sqr_h = q_rope.stride(1);
    p.R = static_cast<int>(R);
    p.H = static_cast<int>(H);
    p.topk = static_cast<int>(indices.size(1));
    p.num_splits = static_cast<int>(num_splits);
    p.qk_scale = static_cast<float>(sm_scale * kLog2E);

    auto launch = [&](auto w_tag, auto b_tag, auto sr_tag, auto bf16_tag) {
      constexpr int kW = decltype(w_tag)::value;
      constexpr int kB = decltype(b_tag)::value;
      constexpr bool kSR = decltype(sr_tag)::value;
      constexpr bool kBf16 = decltype(bf16_tag)::value;
      const int hb = ceil_div(p.H, 16 * kW);
      const uint32_t grid = static_cast<uint32_t>(p.R * hb * p.num_splits);
      LaunchKernel(grid, 64 * kW, q_nope.device())(sparse_mla_decode_kernel<kW, kB, kSR, kBf16>, p);
    };

    if (kv_bf16) {
      switch (warps) {
        case 2:
          launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{}, std::bool_constant<false>{}, std::bool_constant<true>{});
          break;
        case 3:
          launch(std::integral_constant<int, 3>{}, std::integral_constant<int, 2>{}, std::bool_constant<false>{}, std::bool_constant<true>{});
          break;
        case 4:
          launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::bool_constant<false>{}, std::bool_constant<true>{});
          break;
        case 6:
          launch(std::integral_constant<int, 6>{}, std::integral_constant<int, 1>{}, std::bool_constant<false>{}, std::bool_constant<true>{});
          break;
        default:
          RuntimeCheck(false, "warps must be 0 (auto) or one of 2, 3, 4, 6");
      }
    } else {
      switch (warps) {
        case 2:
          launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, std::bool_constant<true>{}, std::bool_constant<false>{});
          break;
        case 3:
          launch(std::integral_constant<int, 3>{}, std::integral_constant<int, 2>{}, std::bool_constant<false>{}, std::bool_constant<false>{});
          break;
        case 4:
          launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::bool_constant<false>{}, std::bool_constant<false>{});
          break;
        case 6:
          launch(std::integral_constant<int, 6>{}, std::integral_constant<int, 1>{}, std::bool_constant<false>{}, std::bool_constant<false>{});
          break;
        default:
          RuntimeCheck(false, "warps must be 0 (auto) or one of 2, 3, 4, 6");
      }
    }

    if (num_splits > 1) {
      LaunchKernel(static_cast<uint32_t>(R * H), 128, q_nope.device())(
          sparse_mla_decode_merge_kernel,
          o_acc_ptr,
          lse_acc_ptr,
          p.out,
          p.lse,
          p.H,
          p.num_splits);
    }
  }
};

}  // namespace sglang
