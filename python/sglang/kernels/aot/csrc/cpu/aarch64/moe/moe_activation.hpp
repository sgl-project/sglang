// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// Gated activations extracted from vLLM's csrc/cpu/cpu_fused_moe.cpp.
#pragma once

#include <ATen/cpu/vec/functional.h>
#include <arm_neon.h>
#include <c10/macros/Macros.h>
#include <c10/util/Exception.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>

namespace moe_activation {

enum class FusedMOEAct {
  SiluAndMul,
  SwigluOAIAndMul,
  GeluAndMul,
  GeluTanhAndMul,
};

inline FusedMOEAct get_act_type(const std::string& act) {
  if (act == "silu") {
    return FusedMOEAct::SiluAndMul;
  } else if (act == "swigluoai") {
    return FusedMOEAct::SwigluOAIAndMul;
  } else if (act == "gelu") {
    return FusedMOEAct::GeluAndMul;
  } else if (act == "gelu_tanh") {
    return FusedMOEAct::GeluTanhAndMul;
  } else {
    TORCH_CHECK(false, "Invalid act type: " + act);
  }
}

// AdvSIMD expf from Arm Optimized Routines.
// Copyright (c) 2019-2025, Arm Limited.
// Upstream license for this routine: MIT OR Apache-2.0 WITH LLVM-exception
// https://github.com/ARM-software/optimized-routines/blob/1aad38d3b335495df0439d90eb57747b70f6bd3c/math/aarch64/advsimd/expf.c
C10_ALWAYS_INLINE float32x4_t neon_expf(float32x4_t values) {
  const float32x4_t inv_ln2 = vdupq_n_f32(0x1.715476p+0f);
  const float ln2_hi = 0x1.62e4p-1f;
  const float ln2_lo = 0x1.7f7d1cp-20f;
  const float c0 = 0x1.0e4020p-7f;
  const float c2 = 0x1.555e66p-3f;
  const float32x4_t ln2_c02 = {ln2_hi, ln2_lo, c0, c2};
  const uint32x4_t exponent_bias = vdupq_n_u32(0x3f800000);
  const float32x4_t c1 = vdupq_n_f32(0x1.573e2ep-5f);
  const float32x4_t c3 = vdupq_n_f32(0x1.fffdb6p-2f);
  const float32x4_t c4 = vdupq_n_f32(0x1.ffffecp-1f);
  const float32x4_t pos_special_bound = vdupq_n_f32(0x1.5d5e2ap+6f);
  const float32x4_t neg_special_bound = vnegq_f32(pos_special_bound);
  const float32x4_t inf = vdupq_n_f32(std::numeric_limits<float>::infinity());
  const float32x4_t zero = vdupq_n_f32(0.0f);

  float32x4_t n = vrndaq_f32(vmulq_f32(values, inv_ln2));
  float32x4_t r = vfmsq_laneq_f32(values, n, ln2_c02, 0);
  r = vfmsq_laneq_f32(r, n, ln2_c02, 1);
  uint32x4_t e = vshlq_n_u32(vreinterpretq_u32_s32(vcvtq_s32_f32(n)), 23);
  float32x4_t scale = vreinterpretq_f32_u32(vaddq_u32(e, exponent_bias));
  float32x4_t r2 = vmulq_f32(r, r);
  float32x4_t p = vfmaq_laneq_f32(c1, r, ln2_c02, 2);
  float32x4_t q = vfmaq_laneq_f32(c3, r, ln2_c02, 3);
  q = vfmaq_f32(q, p, r2);
  p = vmulq_f32(c4, r);
  float32x4_t poly = vfmaq_f32(p, q, r2);
  poly = vfmaq_f32(scale, poly, scale);
  const uint32x4_t hi_mask = vcgeq_f32(values, pos_special_bound);
  const uint32x4_t lo_mask = vcleq_f32(values, neg_special_bound);
  poly = vbslq_f32(hi_mask, inf, poly);
  return vbslq_f32(lo_mask, zero, poly);
}

template <typename scalar_t>
void swigluoai_and_mul(float* __restrict__ input, scalar_t* __restrict__ output,
                       int32_t m_size, int32_t n_size,
                       int32_t input_stride,
                       int32_t output_stride) {
  using FloatVec = at::vec::Vectorized<float>;
  constexpr int lanes = FloatVec::size();

  const FloatVec upper(7.0f);
  const FloatVec lower(-7.0f);
  const FloatVec alpha(1.702f);
  const FloatVec one(1.0f);

  auto activate = [&](const float* p) {
    const FloatVec first = FloatVec::loadu(p);
    const FloatVec second = FloatVec::loadu(p + lanes);

    // Input order: gate0, up0, gate1, up1, ...
    auto [gate, up] = at::vec::deinterleave2(first, second);
    gate = at::vec::minimum(upper, gate);
    up = at::vec::clamp(up, lower, upper);

    const FloatVec exp_term = neon_expf(gate.neg() * alpha);
    const FloatVec sigmoid = one / (one + exp_term);
    return (one + up) * (gate * sigmoid);
  };

  for (int32_t m = 0; m < m_size; ++m) {
    for (int32_t n = 0; n < n_size; n += 4 * lanes) {
      const FloatVec lo = activate(input + n);
      const FloatVec hi = activate(input + n + 2 * lanes);
      scalar_t* dst = output + n / 2;

      if constexpr (std::is_same_v<scalar_t, float>) {
        lo.store(dst);
        hi.store(dst + lanes);
      } else {
        at::vec::convert_from_float<scalar_t>(lo, hi).store(dst);
      }
    }
    input += input_stride;
    output += output_stride;
  }
}

template <typename scalar_t>
void silu_and_mul(float* __restrict__ input, scalar_t* __restrict__ output,
                  const int32_t m_size, const int32_t n_size,
                  const int32_t input_stride, const int32_t output_stride) {
  using FloatVec = at::vec::Vectorized<float>;
  constexpr int lanes = FloatVec::size();
  const FloatVec one(1.0f);
  const int32_t dim = n_size / 2;

  auto activate = [&](const float* gate_ptr, const float* up_ptr) {
    const FloatVec gate = FloatVec::loadu(gate_ptr);
    const FloatVec up = FloatVec::loadu(up_ptr);
    const FloatVec exp_term = neon_expf(gate.neg());
    const FloatVec sigmoid = one / (one + exp_term);
    return up * (gate * sigmoid);
  };

  for (int32_t m = 0; m < m_size; ++m) {
    const float* gate = input;
    const float* up = input + dim;
    for (int32_t n = 0; n < dim; n += 2 * lanes) {
      const FloatVec lo = activate(gate + n, up + n);
      const FloatVec hi = activate(gate + n + lanes, up + n + lanes);
      if constexpr (std::is_same_v<scalar_t, float>) {
        lo.store(output + n);
        hi.store(output + n + lanes);
      } else {
        at::vec::convert_from_float<scalar_t>(lo, hi).store(output + n);
      }
    }
    input += input_stride;
    output += output_stride;
  }
}

template <typename scalar_t, typename Gelu>
void gelu_and_mul_impl(
    float* __restrict__ input,
    scalar_t* __restrict__ output,
    int32_t m_size,
    int32_t n_size,
    int32_t input_stride,
    int32_t output_stride,
    Gelu gelu) {
  using FloatVec = at::vec::Vectorized<float>;
  constexpr int lanes = FloatVec::size();
  const int32_t dim = n_size / 2;

  for (int32_t m = 0; m < m_size; ++m) {
    const float* gate = input;
    const float* up = input + dim;
    for (int32_t n = 0; n < dim; n += 2 * lanes) {
      const FloatVec lo = FloatVec::loadu(up + n) * gelu(FloatVec::loadu(gate + n));
      const FloatVec hi = FloatVec::loadu(up + n + lanes) * gelu(FloatVec::loadu(gate + n + lanes));
      if constexpr (std::is_same_v<scalar_t, float>) {
        lo.store(output + n);
        hi.store(output + n + lanes);
      } else {
        at::vec::convert_from_float<scalar_t>(lo, hi).store(output + n);
      }
    }
    input += input_stride;
    output += output_stride;
  }
}

template <typename scalar_t>
void gelu_and_mul(float* __restrict__ input, scalar_t* __restrict__ output,
                  const int32_t m_size, const int32_t n_size,
                  const int32_t input_stride, const int32_t output_stride) {
  using FloatVec = at::vec::Vectorized<float>;
  const FloatVec one(1.0f), half(0.5f), inv_sqrt_two(M_SQRT1_2);
  auto gelu = [&](FloatVec gate) {
    const FloatVec erf_value = (gate * inv_sqrt_two).map(std::erf);
    return (gate * half) * (one + erf_value);
  };
  gelu_and_mul_impl(input, output, m_size, n_size, input_stride, output_stride, gelu);
}

template <typename scalar_t>
void gelu_tanh_and_mul(float* __restrict__ input, scalar_t* __restrict__ output,
                       const int32_t m_size, const int32_t n_size,
                       const int32_t input_stride,
                       const int32_t output_stride) {
  using FloatVec = at::vec::Vectorized<float>;
  const FloatVec one(1.0f), half(0.5f);
  const FloatVec sqrt_two_over_pi(0.7978845608028654f), cubic_coeff(0.044715f);
  auto gelu = [&](FloatVec gate) {
    const FloatVec gate_cubed = (gate * gate) * gate;
    const FloatVec inner = sqrt_two_over_pi * (gate + cubic_coeff * gate_cubed);
    // Keep tanh here for diffusiongemma.
    return (gate * half) * (one + inner.tanh());
  };
  gelu_and_mul_impl(input, output, m_size, n_size, input_stride, output_stride, gelu);
}

template <typename scalar_t>
C10_ALWAYS_INLINE void apply_gated_act(const FusedMOEAct act,
                                  float* __restrict__ input,
                                  scalar_t* __restrict__ output,
                                  const int32_t m, const int32_t n,
                                  const int32_t input_stride,
                                  const int32_t output_stride) {
  switch (act) {
    case FusedMOEAct::SwigluOAIAndMul:
      swigluoai_and_mul(input, output, m, n, input_stride, output_stride);
      return;
    case FusedMOEAct::SiluAndMul:
      silu_and_mul(input, output, m, n, input_stride, output_stride);
      return;
    case FusedMOEAct::GeluAndMul:
      gelu_and_mul(input, output, m, n, input_stride, output_stride);
      return;
    case FusedMOEAct::GeluTanhAndMul:
      gelu_tanh_and_mul(input, output, m, n, input_stride, output_stride);
      return;
    default:
      TORCH_CHECK(false, "Unsupported act type.");
  }
}

}  // namespace moe_activation
