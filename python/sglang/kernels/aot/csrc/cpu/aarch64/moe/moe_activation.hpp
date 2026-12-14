// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// Gated activations extracted from vLLM's csrc/cpu/cpu_fused_moe.cpp.
#pragma once

#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

#include <c10/util/Exception.h>

#include "utils.hpp"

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
FORCE_INLINE float32x4_t neon_expf(float32x4_t values) {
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

FORCE_INLINE vec_op::FP32Vec16 fast_exp(const vec_op::FP32Vec16& vec) {
  float32x4x4_t result;
  result.val[0] = neon_expf(vec.reg.val[0]);
  result.val[1] = neon_expf(vec.reg.val[1]);
  result.val[2] = neon_expf(vec.reg.val[2]);
  result.val[3] = neon_expf(vec.reg.val[3]);
  return vec_op::FP32Vec16(result);
}

template <typename scalar_t>
void swigluoai_and_mul(float* __restrict__ input, scalar_t* __restrict__ output,
                       const int32_t m_size, const int32_t n_size,
                       const int32_t input_stride,
                       const int32_t output_stride) {
  using scalar_vec_t = typename cpu_utils::VecTypeTrait<scalar_t>::vec_t;
#if !defined(__aarch64__)
  // For GPT-OSS interleaved gate-up weights
  alignas(64) static int32_t index[16] = {0,  2,  4,  6,  8,  10, 12, 14,
                                          16, 18, 20, 22, 24, 26, 28, 30};
  vec_op::INT32Vec16 index_vec(index);
#endif
  vec_op::FP32Vec16 gate_up_max_vec(7.0);
  vec_op::FP32Vec16 up_min_vec(-7.0);
  vec_op::FP32Vec16 alpha_vec(1.702);
  vec_op::FP32Vec16 one_vec(1.0);

  for (int32_t m = 0; m < m_size; ++m) {
    for (int32_t n = 0; n < n_size; n += 32) {
      // Note: AdvSIMD does not support gather loads
#if defined(__aarch64__)
      vec_op::FP32Vec16 gate_vec(vec_op::uninit);
      vec_op::FP32Vec16 up_vec(vec_op::uninit);
      vec_op::FP32Vec16::load_even_odd(input + n, gate_vec, up_vec);
#else
      vec_op::FP32Vec16 gate_vec(input + n, index_vec);
      vec_op::FP32Vec16 up_vec(input + n + 1, index_vec);
#endif
      gate_vec = gate_vec.min(gate_up_max_vec);
      up_vec = up_vec.clamp(up_min_vec, gate_up_max_vec);
      auto sigmoid_vec = one_vec / (one_vec + fast_exp(-gate_vec * alpha_vec));
      auto glu = gate_vec * sigmoid_vec;
      auto gated_output_fp32 = (one_vec + up_vec) * glu;
      scalar_vec_t gated_output = scalar_vec_t(gated_output_fp32);
      gated_output.save(output + n / 2);
    }
    input += input_stride;
    output += output_stride;
  }
}

template <typename scalar_t>
void silu_and_mul(float* __restrict__ input, scalar_t* __restrict__ output,
                  const int32_t m_size, const int32_t n_size,
                  const int32_t input_stride, const int32_t output_stride) {
  using scalar_vec_t = typename cpu_utils::VecTypeTrait<scalar_t>::vec_t;
  const int32_t dim = n_size / 2;
  float* __restrict__ gate = input;
  float* __restrict__ up = input + dim;
  vec_op::FP32Vec16 one_vec(1.0);

  for (int32_t m = 0; m < m_size; ++m) {
    for (int32_t n = 0; n < dim; n += 16) {
      vec_op::FP32Vec16 gate_vec(gate + n);
      vec_op::FP32Vec16 up_vec(up + n);
      auto sigmoid_vec = one_vec / (one_vec + fast_exp(-gate_vec));
      auto silu = gate_vec * sigmoid_vec;
      auto gated_output_fp32 = up_vec * silu;
      scalar_vec_t gated_output = scalar_vec_t(gated_output_fp32);
      gated_output.save(output + n);
    }
    gate += input_stride;
    up += input_stride;
    output += output_stride;
  }
}

template <typename scalar_t>
void gelu_and_mul(float* __restrict__ input, scalar_t* __restrict__ output,
                  const int32_t m_size, const int32_t n_size,
                  const int32_t input_stride, const int32_t output_stride) {
  using scalar_vec_t = typename cpu_utils::VecTypeTrait<scalar_t>::vec_t;
  const int32_t dim = n_size / 2;
  float* __restrict__ gate = input;
  float* __restrict__ up = input + dim;
  vec_op::FP32Vec16 one_vec(1.0);
  vec_op::FP32Vec16 w1_vec(M_SQRT1_2);
  vec_op::FP32Vec16 w2_vec(0.5);
  alignas(64) float temp[16];

  for (int32_t m = 0; m < m_size; ++m) {
    for (int32_t n = 0; n < dim; n += 16) {
      vec_op::FP32Vec16 gate_vec(gate + n);
      vec_op::FP32Vec16 up_vec(up + n);
      auto er_input_vec = gate_vec * w1_vec;

      er_input_vec.save(temp);
      for (int32_t i = 0; i < 16; ++i) {
        temp[i] = std::erf(temp[i]);
      }
      vec_op::FP32Vec16 er_vec(temp);
      auto gelu = gate_vec * w2_vec * (one_vec + er_vec);
      auto gated_output_fp32 = up_vec * gelu;
      scalar_vec_t gated_output = scalar_vec_t(gated_output_fp32);
      gated_output.save(output + n);
    }
    gate += input_stride;
    up += input_stride;
    output += output_stride;
  }
}

template <typename scalar_t>
void gelu_tanh_and_mul(float* __restrict__ input, scalar_t* __restrict__ output,
                       const int32_t m_size, const int32_t n_size,
                       const int32_t input_stride,
                       const int32_t output_stride) {
  using scalar_vec_t = typename cpu_utils::VecTypeTrait<scalar_t>::vec_t;
  const int32_t dim = n_size / 2;
  float* __restrict__ gate = input;
  float* __restrict__ up = input + dim;
  vec_op::FP32Vec16 one_vec(1.0);
  vec_op::FP32Vec16 w1_vec(0.7978845608028654);
  vec_op::FP32Vec16 w2_vec(0.5);
  vec_op::FP32Vec16 w3_vec(0.044715);

  for (int32_t m = 0; m < m_size; ++m) {
    for (int32_t n = 0; n < dim; n += 16) {
      vec_op::FP32Vec16 gate_vec(gate + n);
      vec_op::FP32Vec16 up_vec(up + n);
      auto gate_pow3_vec = gate_vec * gate_vec * gate_vec;
      auto inner_vec = w1_vec * (gate_vec + w3_vec * gate_pow3_vec);
      // Note: can't use fast_exp form because diffusiongemma will generate
      // wrong results
      auto tanh_vec = inner_vec.tanh();
      auto gelu_tanh = gate_vec * w2_vec * (one_vec + tanh_vec);
      auto gated_output_fp32 = up_vec * gelu_tanh;
      scalar_vec_t gated_output = scalar_vec_t(gated_output_fp32);
      gated_output.save(output + n);
    }
    gate += input_stride;
    up += input_stride;
    output += output_stride;
  }
}

template <typename scalar_t>
FORCE_INLINE void apply_gated_act(const FusedMOEAct act,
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
