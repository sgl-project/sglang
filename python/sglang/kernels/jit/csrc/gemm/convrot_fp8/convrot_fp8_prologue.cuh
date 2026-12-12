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

// Prologues of the convrot_fp8 rotate kernels: the BF16 value the eager op in
// front of a quantized linear stores, computed in the kernel from the BF16
// input(s), so the rotated values are bitwise those of the eager
// store-then-reload path.

#pragma once

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {

namespace convrot_fp8 {

// The values are the `prologue` argument of the ops that take one (2 and 3: the
// gated ops; 5 and 6: the RMSNorm-scale op).
enum class Prologue : int {
  kIdentity = 0,
  kGeluTanh = 1,     // F.gelu(x, approximate="tanh")
  kSiluMul = 2,      // F.silu(gate) * up: the SiLU is rounded to BF16 before the multiply
  kSiluMulFast = 3,  // silu_and_mul(gate_up) of ops/activation: MUFU sigmoid, one rounding
  // LayerNorm(x) * (1 + scale) of fused_layernorm_modulate; a row reduction, so it has its own
  // kernel (convrot_fp8_rotate_norm.cuh) and no prologue_bits form.
  kLayerNormScale = 4,
  // RMSNorm(x) * weight * scale of rmsnorm_scale (Z-Image); a row reduction as well, with its own
  // kernel (convrot_fp8_rotate_rmsnorm.cuh).
  kRmsNormScale = 5,
  // kRmsNormScale on a raw modulation: the kernel forms the BF16 1 + scale that aten::add stores.
  kRmsNormOnePlusScale = 6,
};

// A gated prologue reads a second input (up) beside x (gate).
constexpr bool is_gated(Prologue prologue) {
  return prologue == Prologue::kSiluMul || prologue == Prologue::kSiluMulFast;
}

// The module is built with --use_fast_math, under which a C++ fp32 multiply or
// add flushes subnormals; the eager kernels reproduced here are IEEE.
SGL_DEVICE float mul_rn(float a, float b) {
  float d;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}
SGL_DEVICE float add_rn(float a, float b) {
  float d;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}
SGL_DEVICE float bf16_round(float y) {
  return __bfloat162float(__float2bfloat16(y));
}

// e^-x as 2^(-x log2(e)): one MUFU.EX2.
SGL_DEVICE float exp_neg(float x) {
  return device::activation::ptx::ex2_approx_ftz(mul_rn(x, -device::math::log2e));
}

// device::activation::silu<true> with its multiplies written IEEE, as the
// activation module (built without --use_fast_math) compiles it.
SGL_DEVICE float silu_mufu(float x) {
  return mul_rn(x, device::activation::ptx::rcp_approx_ftz(add_rn(1.0f, exp_neg(x))));
}

// bf16(x / (1 + exp(-x))), ATen's SiLU on a BF16 x. Measured on B300 over all
// 65536 inputs: this MUFU form is within 54 fp32 ulps of the quotient and
// rounds to the same BF16 everywhere. It is not so by construction, so the
// registered test and the layer helper check every input on the device at
// hand. x and the divisor carry a factor 2^-8, exact for every BF16 x, which
// keeps the flushing reciprocal normal: unscaled it returns 0 at x = -87.5,
// -88 and -88.5, where the quotient is still normal.
SGL_DEVICE float silu_bf16(float x) {
  constexpr float kScale = 0.00390625f;
  const float divisor = add_rn(kScale, mul_rn(exp_neg(x), kScale));
  return bf16_round(mul_rn(mul_rn(x, kScale), device::activation::ptx::rcp_approx_ftz(divisor)));
}

// F.silu(gate) * up in BF16, and act_and_mul_kernel with kFastMath = false and
// kRoundActivation: both the SiLU and the product are rounded.
SGL_DEVICE float silu_mul_rounded(float gate, float up) {
  return bf16_round(mul_rn(silu_bf16(gate), up));
}

// act_and_mul_kernel with kFastMath = true: one rounding.
SGL_DEVICE float silu_mul_fast(float gate, float up) {
  return bf16_round(mul_rn(silu_mufu(gate), up));
}

// fp32 bit patterns of BF16 values in and out, as the kernels hold a loaded
// element; `up` is read by the gated prologues only.
template <Prologue Pre>
SGL_DEVICE uint32_t prologue_bits(uint32_t x, uint32_t up) {
  if constexpr (Pre == Prologue::kGeluTanh) {
    return __float_as_uint(bf16_round(device::activation::gelu_tanh<false>(__uint_as_float(x))));
  } else if constexpr (Pre == Prologue::kSiluMul) {
    return __float_as_uint(silu_mul_rounded(__uint_as_float(x), __uint_as_float(up)));
  } else if constexpr (Pre == Prologue::kSiluMulFast) {
    return __float_as_uint(silu_mul_fast(__uint_as_float(x), __uint_as_float(up)));
  } else {
    return x;
  }
}

}  // namespace convrot_fp8

}  // namespace sglang
