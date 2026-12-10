#pragma once

#include <limits>

#include "common.h"
#include "vec.h"

constexpr auto FP8_E4M3_MAX = std::numeric_limits<at::Float8_e4m3fn>::max();

// Load 16 elements as FP32; the masked form zero-fills lanes beyond the mask (used for row tails).
template <typename scalar_t>
inline __m512 load_as_fp32(const scalar_t* p);
template <typename scalar_t>
inline __m512 load_as_fp32(const scalar_t* p, __mmask16 mask);

template <>
inline __m512 load_as_fp32<float>(const float* p) {
  return _mm512_loadu_ps(p);
}
template <>
inline __m512 load_as_fp32<float>(const float* p, __mmask16 mask) {
  return _mm512_maskz_loadu_ps(mask, p);
}
template <>
inline __m512 load_as_fp32<at::BFloat16>(const at::BFloat16* p) {
  return CVT_BF16_TO_FP32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
}
template <>
inline __m512 load_as_fp32<at::BFloat16>(const at::BFloat16* p, __mmask16 mask) {
  return CVT_BF16_TO_FP32(_mm256_maskz_loadu_epi16(mask, p));
}
template <>
inline __m512 load_as_fp32<at::Half>(const at::Half* p) {
  return CVT_FP16_TO_FP32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
}
template <>
inline __m512 load_as_fp32<at::Half>(const at::Half* p, __mmask16 mask) {
  return CVT_FP16_TO_FP32(_mm256_maskz_loadu_epi16(mask, p));
}

// out = clamp(input * rscale) in FP8 E4M3.
template <CpuIsa isa, typename scalar_t>
void quantize_row_fp8_scaled(
    at::Float8_e4m3fn* __restrict__ out, float rscale, const scalar_t* __restrict__ input, int size) {
  const float fp8_max = static_cast<float>(FP8_E4M3_MAX);
  const __m512 upper = _mm512_set1_ps(fp8_max);
  const __m512 lower = _mm512_set1_ps(-fp8_max);
  const __m512 rscale_vec = _mm512_set1_ps(rscale);
  auto quant = [&](__m512 values) {
    return CVT_FP32_TO_FP8(_mm512_min_ps(upper, _mm512_max_ps(lower, _mm512_mul_ps(values, rscale_vec))));
  };
  int d = 0;
  for (; d + 32 <= size; d += 32) {
    __m128i quants0 = quant(load_as_fp32<scalar_t>(input + d));
    __m128i quants1 = quant(load_as_fp32<scalar_t>(input + d + 16));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + d), _mm256_set_m128i(quants1, quants0));
  }
  for (; d < size; d += 16) {
    const __mmask16 mask = size - d >= 16 ? 0xFFFF : static_cast<__mmask16>((1u << (size - d)) - 1);
    _mm_mask_storeu_epi8(out + d, mask, quant(load_as_fp32<scalar_t>(input + d, mask)));
  }
}

template <CpuIsa isa, typename scalar_t>
void quantize_row_fp8(at::Float8_e4m3fn* __restrict__ out, float& scale, const scalar_t* __restrict__ input, int size) {
  const float fp8_max = static_cast<float>(FP8_E4M3_MAX);
  const __m512 sign_mask = _mm512_set1_ps(-0.0f);
  __m512 vmax = _mm512_setzero_ps();
  int d = 0;
  for (; d + 32 <= size; d += 32) {
    vmax = _mm512_max_ps(vmax, _mm512_andnot_ps(sign_mask, load_as_fp32<scalar_t>(input + d)));
    vmax = _mm512_max_ps(vmax, _mm512_andnot_ps(sign_mask, load_as_fp32<scalar_t>(input + d + 16)));
  }
  for (; d < size; d += 16) {
    const __mmask16 mask = size - d >= 16 ? 0xFFFF : static_cast<__mmask16>((1u << (size - d)) - 1);
    vmax = _mm512_max_ps(vmax, _mm512_andnot_ps(sign_mask, load_as_fp32<scalar_t>(input + d, mask)));
  }
  float maximum = _mm512_reduce_max_ps(vmax);
  scale = maximum / fp8_max;
  quantize_row_fp8_scaled<isa>(out, scale == 0.f ? 0.f : 1.f / scale, input, size);
}
