#pragma once

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#ifndef USE_ROCM
#include <cuda_fp8.h>
#elif defined(__gfx950__) || defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1250__)
// Only on the arches that take the hardware branch below. hip_fp8.h is what defines
// HIP_FP8_TYPE_FNUZ, and nothing else in this include tree pulls it in, so gating on
// those macros instead would also flip the software cast's arch constants on gfx942 --
// it picks fn today because the macro is not visible there.
#include <hip/hip_fp8.h>
#define SGL_ROCM_FP8_HW_CVT 1
#endif

// FP8 E4M3 / UE8M0 helpers shared by the quantization kernels.
// All functions are `SGL_DEVICE` (= `__forceinline__ __device__`) so
// including this header in multiple translation units is ODR-safe.

namespace sglang {

namespace device::fp8 {

// Round positive `x` up to the next power of two (UE8M0; exact powers stay). Returns the raw
// 8-bit biased exponent; the actual fp32 scale is `2^(exp - 127)`
// (i.e. `__uint_as_float(exp << 23)`).
SGL_DEVICE int32_t cast_to_ue8m0(float x) {
  uint32_t u = __float_as_uint(x);
  int32_t exp = int32_t((u >> 23) & 0xFF);
  uint32_t mant = u & 0x7FFFFF;
  return exp + (mant != 0);
}

// 1 / 2^(exp - 127) as fp32. Equivalent to `1.0f / __uint_as_float(exp << 23)`.
SGL_DEVICE float inv_scale_ue8m0(int32_t exp) {
  return __uint_as_float((127 + 127 - exp) << 23);
}

#ifndef USE_ROCM
// Pack two fp32 values into a single fp8x2_e4m3. The cvt is .satfinite, which already clamps
// both overflow sides and infinities but passes NaN through; the min only maps NaN (either
// sign) to +448, which is what the full clamp did. Same bytes for every input, one min less.
template <bool kPreserveNaN = false>
SGL_DEVICE fp8x2_e4m3_t pack_fp8(float x, float y) {
  if constexpr (kPreserveNaN) {
    // The saturating CUDA conversion preserves NaN without the min below.
    return fp8x2_e4m3_t{fp32x2_t{x, y}};
  }
  return fp8x2_e4m3_t{fp32x2_t{fminf(x, kFP8E4M3Max), fminf(y, kFP8E4M3Max)}};
}
#else
#ifdef SGL_ROCM_FP8_HW_CVT
// gfx950/gfx12xx do both lanes in one v_cvt_pk_fp8_f32 (RNE), and the flavour it produces
// is the OCP one kFP8E4M3Max already assumes there. Clip first rather than passing
// __HIP_SATFINITE -- the x2 fast path converts the value it was handed, not the clamped
// one (ROCm 7.2).
//
// gfx942 keeps the software cast below, top-segment bug and all -- this instruction does
// not produce the fnuz flavour that arch needs, so it takes a separate fix.
template <bool kPreserveNaN = false>
SGL_DEVICE fp8x2_e4m3_t pack_fp8(float x, float y) {
  // NOSAT does not saturate, so clamp both sides here; min(NaN, max) also maps NaN to +max as on CUDA.
  const fp32x2_t v{
      kPreserveNaN && isnan(x) ? x : fmaxf(fminf(x, kFP8E4M3Max), -kFP8E4M3Max),
      kPreserveNaN && isnan(y) ? y : fmaxf(fminf(y, kFP8E4M3Max), -kFP8E4M3Max)};
  return __hip_cvt_float2_to_fp8x2(v, __HIP_NOSAT, __HIP_E4M3);
}
#else
// Software float -> FP8 E4M3 conversion for the archs the branch above skips: gfx942,
// plus any target with no native fp8 convert.
template <bool kPreserveNaN = false>
SGL_DEVICE uint8_t cvt_float_to_fp8_e4m3(float val) {
  if constexpr (kPreserveNaN) {
    if (isnan(val)) {
#if HIP_FP8_TYPE_FNUZ
      return 0x80;
#else
      return 0x7F;
#endif
    }
  }
  // Saturate to the format's range (kFP8E4M3Max is the fnuz / fn max); NaN maps to +max as on CUDA.
  val = fmaxf(fminf(val, kFP8E4M3Max), -kFP8E4M3Max);
  if (val == 0.0f) return 0;

  uint32_t f32 = __float_as_uint(val);
  uint8_t sign = static_cast<uint8_t>((f32 >> 31) << 7);
  int32_t exp32 = static_cast<int32_t>((f32 >> 23) & 0xFF) - 127;
  uint32_t mant23 = f32 & 0x7FFFFF;

#if HIP_FP8_TYPE_FNUZ
  // E4M3FNUZ: bias=8, max=240, no negative zero, NaN=0x80
  constexpr int32_t kBias = 8;
  constexpr int32_t kMaxExp = 15;
  constexpr int32_t kMinSubnormExp = -10;  // min subnormal exponent
  constexpr int32_t kMinNormExp = -7;      // min normal exponent
  constexpr uint8_t kSaturate = 0x7Fu;     // max normal = 0_1111_111 = 240.0
#else
  // E4M3FN: bias=7, max=448, NaN=0x7F
  constexpr int32_t kBias = 7;
  constexpr int32_t kMaxExp = 15;
  constexpr int32_t kMinSubnormExp = -9;
  constexpr int32_t kMinNormExp = -6;
  constexpr uint8_t kSaturate = 0x7Eu;  // max normal = 0_1111_110 = 448.0
#endif

  int32_t exp8;
  uint8_t mant3;

  if (exp32 < kMinSubnormExp) {
#if HIP_FP8_TYPE_FNUZ
    // E4M3FNUZ (gfx942) has no negative zero: byte 0x80 is NaN, not -0.0.
    // Returning `sign` (0x80) for an underflowing negative injects NaN into the
    // fp8 KV cache -> NaN attention/logits. Flush underflow to +0 instead.
    return 0;
#else
    // E4M3FN (gfx950): 0x80 == -0.0, harmless.
    return sign;
#endif
  } else if (exp32 < kMinNormExp) {
    // Subnormal range
    int32_t shift = -(kBias - 1) - exp32;  // 1..3
    uint32_t subnorm_mant = (0x800000 | mant23) >> (shift + 20);
    uint32_t round_bit = ((0x800000 | mant23) >> (shift + 19)) & 1;
    subnorm_mant += round_bit;
    mant3 = static_cast<uint8_t>(subnorm_mant & 0x07);
    exp8 = 0;
    if (subnorm_mant > 7) {
      exp8 = 1;
      mant3 = 0;
    }
  } else {
    exp8 = exp32 + kBias;
    mant3 = static_cast<uint8_t>(mant23 >> 20);
    uint32_t round_bit = (mant23 >> 19) & 1;
    mant3 += round_bit;
    if (mant3 > 7) {
      mant3 = 0;
      exp8++;
    }
    if (exp8 >= kMaxExp) return sign | kSaturate;
  }
  return sign | (static_cast<uint8_t>(exp8) << 3) | mant3;
}

// Pack two fp32 values into a single fp8x2_e4m3 (uint16_t on HIP).
template <bool kPreserveNaN = false>
SGL_DEVICE fp8x2_e4m3_t pack_fp8(float x, float y) {
  uint8_t x8 = cvt_float_to_fp8_e4m3<kPreserveNaN>(x);
  uint8_t y8 = cvt_float_to_fp8_e4m3<kPreserveNaN>(y);
  return static_cast<uint16_t>(x8) | (static_cast<uint16_t>(y8) << 8);
}
#endif  // SGL_ROCM_FP8_HW_CVT
#endif

SGL_DEVICE void zero_padded_mxfp8_scales(
    uint8_t* scales, uint32_t num_tokens, uint32_t col_blocks, uint64_t global_tid, uint64_t total_threads) {
  const uint32_t rem = num_tokens & 127u;
  if (rem == 0u) return;
  const uint64_t base = ((static_cast<uint64_t>(num_tokens) >> 7) * col_blocks) << 7;
  const uint64_t total_slots = static_cast<uint64_t>(col_blocks) * 128ull;
  auto* scales_u32 = reinterpret_cast<uint32_t*>(scales);
  for (uint64_t idx = global_tid; idx < total_slots; idx += total_threads) {
    const uint32_t r_in_tile = static_cast<uint32_t>(((idx & 3ull) << 5) + ((idx & 127ull) >> 2));
    if (r_in_tile >= rem) scales_u32[base + idx] = 0u;
  }
}

}  // namespace device::fp8

}  // namespace sglang
