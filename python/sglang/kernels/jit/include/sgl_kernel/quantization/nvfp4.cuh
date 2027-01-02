// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <cstdint>
#include <cstring>

namespace sglang::device::nvfp4 {

using BF16Vec16 = AlignedVector<bf16x2_t, 4>;
#if SGL_ARCH_BLACKWELL_OR_GREATER
using BF16Vec32 = AlignedVector<bf16x2_t, 8>;
#endif

struct BF16Block {
  bf16x2_t v[8];

  template <bool kAlign32>
  SGL_DEVICE void load(const bf16_t* ptr, int64_t blk) {
#if SGL_ARCH_BLACKWELL_OR_GREATER
    if constexpr (kAlign32) {
      BF16Vec32 vec;
      vec.load(ptr, blk);
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        v[q] = vec[q];
      }
    } else
#else
    static_assert(!kAlign32, "32B vector load requires SGL_ARCH_BLACKWELL_OR_GREATER");
#endif
    {
      BF16Vec16 lo, hi;
      lo.load(ptr, blk * 2);
      hi.load(ptr, blk * 2 + 1);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        v[q] = lo[q];
        v[q + 4] = hi[q];
      }
    }
  }

  template <bool kAlign32>
  SGL_DEVICE void store(bf16_t* ptr, int64_t blk) const {
#if SGL_ARCH_BLACKWELL_OR_GREATER
    if constexpr (kAlign32) {
      BF16Vec32 vec;
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        vec[q] = v[q];
      }
      vec.store(ptr, blk);
    } else
#else
    static_assert(!kAlign32, "32B vector store requires SGL_ARCH_BLACKWELL_OR_GREATER");
#endif
    {
      BF16Vec16 lo, hi;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        lo[q] = v[q];
        hi[q] = v[q + 4];
      }
      lo.store(ptr, blk * 2);
      hi.store(ptr, blk * 2 + 1);
    }
  }
};

namespace ptx {

SGL_DEVICE uint32_t bf16x2_to_u32(bf16x2_t v) {
  uint32_t bits;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

SGL_DEVICE bf16x2_t u32_to_bf16x2(uint32_t bits) {
  bf16x2_t v;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

SGL_DEVICE float rcp_approx_ftz(float a) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}

SGL_DEVICE float mul_f32(float a, float b) {
  float r;
  asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

SGL_DEVICE bf16x2_t add_rn_bf16x2(bf16x2_t a, bf16x2_t b) {
  uint32_t r;
  const uint32_t a_bits = bf16x2_to_u32(a);
  const uint32_t b_bits = bf16x2_to_u32(b);
  asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a_bits), "r"(b_bits));
  return u32_to_bf16x2(r);
}

SGL_DEVICE bf16x2_t abs_bf16x2(bf16x2_t a) {
  return u32_to_bf16x2(bf16x2_to_u32(a) & 0x7fff7fffu);
}

SGL_DEVICE bf16x2_t max_bf16x2(bf16x2_t a, bf16x2_t b) {
  uint32_t r;
  const uint32_t a_bits = bf16x2_to_u32(a);
  const uint32_t b_bits = bf16x2_to_u32(b);
  asm("max.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a_bits), "r"(b_bits));
  return u32_to_bf16x2(r);
}

SGL_DEVICE uint32_t cvt_f32_to_e4m3(float a) {
  uint32_t r;
  asm("{\n"
      "  .reg .b16 pair;\n"
      "  cvt.rn.satfinite.e4m3x2.f32 pair, 0f00000000, %1;\n"
      "  cvt.u32.u16 %0, pair;\n"
      "}"
      : "=r"(r)
      : "f"(a));
  return r;
}

SGL_DEVICE uint32_t cvt_e2m1x8(const float* v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint32_t r;
  asm("{\n"
      "  .reg .b8 b0, b1, b2, b3;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "  mov.b32 %0, {b0, b1, b2, b3};\n"
      "}"
      : "=r"(r)
      : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
  return r;
#else
  __trap();
  return 0;
#endif
}

}  // namespace ptx

SGL_DEVICE float output_scale_static(uint32_t fp8, float rcp_global_scale) {
  fp8_e4m3_t sf;
  sf.__x = static_cast<uint8_t>(fp8);
  const float sf_f32 = static_cast<float>(sf);
  if (sf_f32 == 0.0f) {
    return 0.0f;
  }
  return ptx::rcp_approx_ftz(ptx::mul_f32(sf_f32, rcp_global_scale));
}

SGL_DEVICE uint64_t quantize_block_bf16(
    const BF16Block& blk,
    float block_max,
    float encode_scale,
    float rcp_global_scale,
    float fp4_max_rcp,
    uint8_t& sf_byte) {
  const float scale_f = ptx::mul_f32(encode_scale, ptx::mul_f32(block_max, fp4_max_rcp));
  const uint32_t fp8 = ptx::cvt_f32_to_e4m3(scale_f) & 0xFFu;
  sf_byte = static_cast<uint8_t>(fp8);
  const float out_scale = output_scale_static(fp8, rcp_global_scale);
  const fp32x2_t out_scale_x2{out_scale, out_scale};

  float f[8];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const fp32x2_t s = math::mul_f32x2(cast<fp32x2_t>(blk.v[q]), out_scale_x2);
    f[2 * q] = s.x;
    f[2 * q + 1] = s.y;
  }
  const uint32_t lo_packed = ptx::cvt_e2m1x8(f);

#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const fp32x2_t s = math::mul_f32x2(cast<fp32x2_t>(blk.v[q + 4]), out_scale_x2);
    f[2 * q] = s.x;
    f[2 * q + 1] = s.y;
  }
  const uint32_t hi_packed = ptx::cvt_e2m1x8(f);

  return (static_cast<uint64_t>(hi_packed) << 32) | static_cast<uint64_t>(lo_packed);
}

/// Byte address of a block scale in a dense 128 x 4 swizzle tile.
SGL_DEVICE int64_t scale_offset(int64_t row, int64_t block, int64_t blocks) {
  return ((row >> 7) * (blocks >> 2) + (block >> 2)) * 512 + (row & 31) * 16 + ((row >> 5) & 3) * 4 + (block & 3);
}

inline constexpr int64_t kTilesPerTailCTA = 8;

inline constexpr int64_t scale_tail_ctas(int64_t rows, int64_t blocks) {
  return rows % 128 == 0 ? 0 : (blocks / 4 + kTilesPerTailCTA - 1) / kTilesPerTailCTA;
}

template <int kNumThreads>
SGL_DEVICE void zero_scale_tail(void* sf, int64_t rows, int64_t blocks, int64_t tail_cta) {
  static_assert(kNumThreads % 128 == 0);
  // One word stores four adjacent scales. The swizzle puts row bits 5-6 below bits 0-4.
  const uint32_t word = threadIdx.x % 128;
  const uint32_t row_in_tile = (word % 4) * 32 + word / 4;
  if (row_in_tile < rows % 128) return;

  auto* words = assume_global(static_cast<uint32_t*>(sf));
  const int64_t tiles = blocks / 4;
  for (int64_t t = threadIdx.x / 128; t < kTilesPerTailCTA; t += kNumThreads / 128) {
    const int64_t col = tail_cta * kTilesPerTailCTA + t;
    if (col < tiles) {
      words[((rows / 128) * tiles + col) * 128 + word] = 0;
    }
  }
}

}  // namespace sglang::device::nvfp4
