#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "common.h"
#include "vec.h"

namespace sglang_cpu {

// Matches sglang::deepseek_v4::KVLayout enum values in kv_layout.cuh.
enum class PagedKVLayout : int64_t {
  V4 = 0,
  V41 = 1,          // block-split MXFP8: 512 E4M3 + 16 UE8M0 (per 32)
  V41_FP4 = 2,      // block-split FP4:   256 E2M1x2 + 32 E4M3 (per 16)
  UNIFORM_FP8 = 3,
  V41_NEW = 4,      // interleaved MXFP8: 528 B/token
  V41_FP4_NEW = 5,  // interleaved FP4:   288 B/token
};

struct PagedKVAddr {
  bool is_fp4;
  bool is_interleaved;
  int64_t data_bytes;
  int64_t scale_bytes;
  int64_t data_stride;
  int64_t scale_base;
  int64_t scale_stride;

  static inline PagedKVAddr from(int64_t layout_id, int64_t page_size) {
    const auto layout = static_cast<PagedKVLayout>(layout_id);
    TORCH_CHECK(
        layout == PagedKVLayout::V41 || layout == PagedKVLayout::V41_FP4 || layout == PagedKVLayout::V41_NEW ||
            layout == PagedKVLayout::V41_FP4_NEW,
        "Unsupported paged KV layout id: ",
        layout_id);
    const bool fp4 = (layout == PagedKVLayout::V41_FP4 || layout == PagedKVLayout::V41_FP4_NEW);
    const bool inter = (layout == PagedKVLayout::V41_NEW || layout == PagedKVLayout::V41_FP4_NEW);
    const int64_t d_bytes = fp4 ? 256 : 512;
    const int64_t s_bytes = fp4 ? 32 : 16;
    const int64_t tok_bytes = d_bytes + s_bytes;
    return PagedKVAddr{
        fp4,
        inter,
        d_bytes,
        s_bytes,
        inter ? tok_bytes : d_bytes,
        inter ? d_bytes : page_size * d_bytes,
        inter ? tok_bytes : s_bytes,
    };
  }
};

inline float ue8m0_to_float(uint8_t exp_u8) {
  const uint32_t bits = (exp_u8 == 0) ? (1u << 22) : (static_cast<uint32_t>(exp_u8) << 23);
  float val;
  std::memcpy(&val, &bits, sizeof(float));
  return val;
}

inline const std::array<float, 256>& e4m3_to_f32_lut() {
  static const std::array<float, 256> kLut = []() {
    std::array<float, 256> lut{};
    for (int i = 0; i < 256; ++i) {
      const float sign = (i & 0x80) ? -1.0f : 1.0f;
      const int exp = (i >> 3) & 0x0F;
      const int mant = i & 0x07;
      if (exp == 0x0F && mant == 0x07) {
        lut[i] = std::numeric_limits<float>::quiet_NaN();
      } else if (exp == 0) {
        lut[i] = sign * std::ldexp(static_cast<float>(mant), -9);
      } else {
        lut[i] = sign * std::ldexp(static_cast<float>(8 + mant), exp - 10);
      }
    }
    return lut;
  }();
  return kLut;
}

inline uint8_t encode_e2m1_nibble(float v) {
  const uint8_t sign = std::signbit(v) ? 8u : 0u;
  const float ax = std::abs(v);
  uint8_t mag = 0u;
  if (ax > 5.0f) {
    mag = 7u;
  } else if (ax >= 3.5f) {
    mag = 6u;
  } else if (ax > 2.5f) {
    mag = 5u;
  } else if (ax >= 1.75f) {
    mag = 4u;
  } else if (ax > 1.25f) {
    mag = 3u;
  } else if (ax >= 0.75f) {
    mag = 2u;
  } else if (ax > 0.25f) {
    mag = 1u;
  }
  return sign | mag;
}

inline float decode_e2m1_nibble(uint8_t code) {
  static constexpr float kLut[16] = {
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  return kLut[code & 0x0Fu];
}

// Bit-exact V4.1 MXFP8 exponent: ceil(log2(max(amax / 448, 1e-4))), floored at 2^-13 (biased 114).
inline uint8_t v41_fp8_scale_ue8m0(float amax) {
  uint32_t bits;
  std::memcpy(&bits, &amax, sizeof(bits));
  int32_t exponent =
      std::max<int32_t>(static_cast<int32_t>(bits >> 23) - 8 + static_cast<int32_t>((bits & 0x7FFFFFu) > 0x600000u), 114);
  exponent = std::min<int32_t>(exponent, 254);
  return static_cast<uint8_t>(exponent);
}

inline float inv_ue8m0_to_float(uint8_t exp_u8) {
  const uint32_t bits = static_cast<uint32_t>(254 - exp_u8) << 23;
  float val;
  std::memcpy(&val, &bits, sizeof(float));
  return val;
}

#if defined(CPU_CAPABILITY_AVX512)
// Encode 16 floats into 16 4-bit E2M1 codes (round-half-to-even, saturating at +-6, preserving sign of -0).
inline __m512i encode_e2m1_16_avx512(__m512 v) {
  const __m512 sign_mask_f = _mm512_set1_ps(-0.0f);
  const __m512 ax = _mm512_andnot_ps(sign_mask_f, v);
  const __m512i sign = _mm512_and_si512(_mm512_srli_epi32(_mm512_castps_si512(v), 28), _mm512_set1_epi32(8));

  const __m512i one = _mm512_set1_epi32(1);
  __m512i mag = _mm512_setzero_si512();
  mag = _mm512_mask_add_epi32(mag, _mm512_cmp_ps_mask(ax, _mm512_set1_ps(0.25f), _CMP_GT_OQ), mag, one);
  mag = _mm512_mask_add_epi32(mag, _mm512_cmp_ps_mask(ax, _mm512_set1_ps(0.75f), _CMP_GE_OQ), mag, one);
  mag = _mm512_mask_add_epi32(mag, _mm512_cmp_ps_mask(ax, _mm512_set1_ps(1.25f), _CMP_GT_OQ), mag, one);
  mag = _mm512_mask_add_epi32(mag, _mm512_cmp_ps_mask(ax, _mm512_set1_ps(1.75f), _CMP_GE_OQ), mag, one);
  mag = _mm512_mask_add_epi32(mag, _mm512_cmp_ps_mask(ax, _mm512_set1_ps(2.5f), _CMP_GT_OQ), mag, one);
  mag = _mm512_mask_add_epi32(mag, _mm512_cmp_ps_mask(ax, _mm512_set1_ps(3.5f), _CMP_GE_OQ), mag, one);
  mag = _mm512_mask_add_epi32(mag, _mm512_cmp_ps_mask(ax, _mm512_set1_ps(5.0f), _CMP_GT_OQ), mag, one);
  return _mm512_or_si512(sign, mag);
}

// Pack 32 floats (v0 = [0..15], v1 = [16..31]) into 16 E2M1x2 bytes (even low nibble, odd high nibble).
inline void pack_e2m1_32_avx512(uint8_t* __restrict__ dst, __m512 v0, __m512 v1) {
  __m128i b0 = _mm512_cvtepi32_epi8(encode_e2m1_16_avx512(v0));
  __m128i b1 = _mm512_cvtepi32_epi8(encode_e2m1_16_avx512(v1));
  __m256i all = _mm256_set_m128i(b1, b0);
  __m256i even = _mm256_and_si256(all, _mm256_set1_epi16(0x00FF));
  __m256i odd = _mm256_srli_epi16(all, 8);
  __m128i packed = _mm256_cvtepi16_epi8(_mm256_or_si256(even, _mm256_slli_epi16(odd, 4)));
  _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), packed);
}

// Dequantize 32 MXFP8 bytes (E4M3FN) + 1 UE8M0 scale -> 32 exact BF16 values in __m512i.
inline __m512i dequant_mxfp8_32_to_bf16_avx512(const uint8_t* __restrict__ data32, uint8_t scale_u8) {
  __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data32));
  __m512i bf = (__m512i)cvt_e4m3_bf16_intrinsic_with_denorm(b8);
  if (scale_u8 >= 10 && scale_u8 <= 245) {
    const __mmask32 nz = _mm512_test_epi16_mask(bf, _mm512_set1_epi16(0x7FFF));
    const int16_t exp_delta = static_cast<int16_t>((static_cast<int32_t>(scale_u8) - 127) << 7);
    return _mm512_mask_add_epi16(bf, nz, bf, _mm512_set1_epi16(exp_delta));
  }
  const __m512 vscale = _mm512_set1_ps(ue8m0_to_float(scale_u8));
  __m512 f0 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_castsi512_si256(bf)), vscale);
  __m512 f1 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti64x4_epi64(bf, 1)), vscale);
#if defined(__AVX512BF16__)
  return (__m512i)_mm512_cvtne2ps_pbh(f1, f0);
#else
  at::BFloat16 tmp[32];
  store_float_vec2(tmp, at::vec::Vectorized<float>(f0), at::vec::Vectorized<float>(f1));
  return _mm512_loadu_si512(tmp);
#endif
}

// Dequantize 16 E2M1x2 bytes (= 32 values) with two per-16 float scales (s0 for [0..15], s1 for [16..31]) -> 32 BF16.
inline __m512i dequant_e2m1_32_to_bf16_avx512(const uint8_t* __restrict__ src16, float s0, float s1) {
  static const __m512 kLut = _mm512_setr_ps(
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f);
  __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src16));
  __m256i u16 = _mm256_cvtepu8_epi16(raw);
  __m256i lo = _mm256_and_si256(u16, _mm256_set1_epi16(0x0F));
  __m256i hi = _mm256_srli_epi16(u16, 4);
  __m256i inter_lo = _mm256_unpacklo_epi16(lo, hi);
  __m256i inter_hi = _mm256_unpackhi_epi16(lo, hi);
  __m256i idx0_16 = _mm256_permute2x128_si256(inter_lo, inter_hi, 0x20);
  __m256i idx1_16 = _mm256_permute2x128_si256(inter_lo, inter_hi, 0x31);
  __m512 f0 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu16_epi32(idx0_16), kLut), _mm512_set1_ps(s0));
  __m512 f1 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu16_epi32(idx1_16), kLut), _mm512_set1_ps(s1));
#if defined(__AVX512BF16__)
  return (__m512i)_mm512_cvtne2ps_pbh(f1, f0);
#else
  at::BFloat16 tmp[32];
  store_float_vec2(tmp, at::vec::Vectorized<float>(f0), at::vec::Vectorized<float>(f1));
  return _mm512_loadu_si512(tmp);
#endif
}

inline __m512i dequant_v41_fp4_32_to_bf16_avx512(const uint8_t* __restrict__ data16, uint8_t s0_e4m3, uint8_t s1_e4m3) {
  const auto& lut = e4m3_to_f32_lut();
  return dequant_e2m1_32_to_bf16_avx512(data16, lut[s0_e4m3], lut[s1_e4m3]);
}

inline __m512i dequant_mxfp4_32_to_bf16_avx512(const uint8_t* __restrict__ data16, uint8_t scale_ue8m0) {
  const float s = ue8m0_to_float(scale_ue8m0);
  return dequant_e2m1_32_to_bf16_avx512(data16, s, s);
}

// Quantize a 512-float row into V41 / V41_NEW MXFP8 (512 E4M3FN + 16 UE8M0 scales per 32 values).
inline void store_row_mxfp8_512(const float* __restrict__ v, uint8_t* __restrict__ data_row, uint8_t* __restrict__ scale_row) {
  const __m512 sign_mask = _mm512_set1_ps(-0.0f);
  const __m512 v_max = _mm512_set1_ps(448.0f);
  const __m512 v_min = _mm512_set1_ps(-448.0f);
  for (int64_t g = 0; g < 16; ++g) {
    __m512 v0 = _mm512_loadu_ps(v + g * 32);
    __m512 v1 = _mm512_loadu_ps(v + g * 32 + 16);
    const float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_andnot_ps(sign_mask, v0), _mm512_andnot_ps(sign_mask, v1)));
    const uint8_t exp_u8 = v41_fp8_scale_ue8m0(amax);
    scale_row[g] = exp_u8;
    const __m512 inv_v = _mm512_set1_ps(inv_ue8m0_to_float(exp_u8));
    __m512 q0 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v0, inv_v), v_min), v_max);
    __m512 q1 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v1, inv_v), v_min), v_max);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(data_row + g * 32), at::vec::cvtfp32_fp8e4m3(q0));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(data_row + g * 32 + 16), at::vec::cvtfp32_fp8e4m3(q1));
  }
}

// Quantize a 512-float row into V41_FP4 / V41_FP4_NEW (256 E2M1x2 + 32 E4M3FN scales per 16 values).
inline void store_row_v41_fp4_512(const float* __restrict__ v, uint8_t* __restrict__ data_row, uint8_t* __restrict__ scale_row) {
  const auto& lut = e4m3_to_f32_lut();
  const __m512 sign_mask = _mm512_set1_ps(-0.0f);
  constexpr float kMinScale = 1.0f / 512.0f;  // 2^-9
  for (int64_t p = 0; p < 16; ++p) {
    __m512 v0 = _mm512_loadu_ps(v + p * 32);
    __m512 v1 = _mm512_loadu_ps(v + p * 32 + 16);
    const float amax0 = _mm512_reduce_max_ps(_mm512_andnot_ps(sign_mask, v0));
    const float amax1 = _mm512_reduce_max_ps(_mm512_andnot_ps(sign_mask, v1));
    const at::Float8_e4m3fn s0_fp8(std::clamp(amax0 / 6.0f, kMinScale, 448.0f));
    const at::Float8_e4m3fn s1_fp8(std::clamp(amax1 / 6.0f, kMinScale, 448.0f));
    scale_row[2 * p] = s0_fp8.x;
    scale_row[2 * p + 1] = s1_fp8.x;
    __m512 q0 = _mm512_div_ps(v0, _mm512_set1_ps(lut[s0_fp8.x]));
    __m512 q1 = _mm512_div_ps(v1, _mm512_set1_ps(lut[s1_fp8.x]));
    pack_e2m1_32_avx512(data_row + p * 16, q0, q1);
  }
}
#else
inline void store_row_mxfp8_512(const float* __restrict__ v, uint8_t* __restrict__ data_row, uint8_t* __restrict__ scale_row) {
  for (int64_t g = 0; g < 16; ++g) {
    float amax = 0.0f;
    for (int64_t i = 0; i < 32; ++i) amax = std::max(amax, std::abs(v[g * 32 + i]));
    const uint8_t exp_u8 = v41_fp8_scale_ue8m0(amax);
    scale_row[g] = exp_u8;
    const float inv_s = inv_ue8m0_to_float(exp_u8);
    for (int64_t i = 0; i < 32; ++i) {
      data_row[g * 32 + i] = static_cast<at::Float8_e4m3fn>(std::clamp(v[g * 32 + i] * inv_s, -448.0f, 448.0f)).x;
    }
  }
}

inline void store_row_v41_fp4_512(const float* __restrict__ v, uint8_t* __restrict__ data_row, uint8_t* __restrict__ scale_row) {
  const auto& lut = e4m3_to_f32_lut();
  constexpr float kMinScale = 1.0f / 512.0f;
  for (int64_t g = 0; g < 32; ++g) {
    float amax = 0.0f;
    for (int64_t i = 0; i < 16; ++i) amax = std::max(amax, std::abs(v[g * 16 + i]));
    const at::Float8_e4m3fn s_fp8(std::clamp(amax / 6.0f, kMinScale, 448.0f));
    scale_row[g] = s_fp8.x;
    const float s = lut[s_fp8.x];
    for (int64_t b = 0; b < 8; ++b) {
      const float x0 = v[g * 16 + 2 * b] / s;
      const float x1 = v[g * 16 + 2 * b + 1] / s;
      data_row[g * 8 + b] = encode_e2m1_nibble(x0) | (encode_e2m1_nibble(x1) << 4);
    }
  }
}
#endif

}  // namespace sglang_cpu
