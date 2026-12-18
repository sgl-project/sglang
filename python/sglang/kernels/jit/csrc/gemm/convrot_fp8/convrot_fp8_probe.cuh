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

// Test introspection of the convrot_fp8 rotate module: which kernel its dispatch
// picks for given operands, and the row-prologue ops with the BF16 tensor they
// rotate stored beside the codes. A JIT module of its own, built by
// sglang.test.kernels.convrot_fp8 with the rotate module's flags; nothing in
// the serving path loads it.

#pragma once

#include "convrot_fp8_entry.cuh"

namespace sglang {

/**
 * \brief The rotate kernel launched for these arguments by convrot_fp8_rotate_quantize_activation, or by
 *        convrot_fp8_fused_linear when its weight is given.
 *
 * \param x BF16 [M, K], contiguous and 16-byte aligned; K must be a multiple of group_size.
 * \param group_size Hadamard group width: 64, 128, 256 or 512.
 * \param gelu_input As passed to the op.
 * \param fused_weight_q Optional float8_e4m3fn [N, K] weight of convrot_fp8_fused_linear: the rotate is
 *        then the one in front of that op's GEMM. It is never read, and a tensor that is not such a
 *        weight is not hinted.
 * \return 0 for the register-resident kernel; on CC 10.3, for group 256 and a 32-byte aligned x, 4 for
 *         the K = 12288 kernel with four lanes per group, 6 for the four-lane kernel that takes the row
 *         width as an argument, 1 for the packed-pair kernel and 9 for the packed-pair kernel that also
 *         hints fused_weight_q into L2.
 */
int64_t convrot_fp8_rotate_kernel_id(
    tvm::ffi::TensorView x,
    int64_t group_size,
    bool gelu_input,
    tvm::ffi::Optional<tvm::ffi::TensorView> fused_weight_q) {
  using namespace convrot_fp8;
  SymbolicSize M{"M"}, K{"K"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  verify_activation<bf16_t>(x, "x", M, K, device, group_size);
  if (fused_weight_q.has_value()) {
    return rotate_kernel_id(
        fused_rotate_operands(
            x, nullptr, nullptr, M.unwrap(), K.unwrap(), fused_weight_q.value(), nullptr, device.unwrap()),
        group_size,
        unary_prologue(gelu_input));
  }
  return rotate_kernel_id(
      RotateOperands{
          .x = static_cast<const bf16_t*>(x.data_ptr()),
          .x_q = nullptr,
          .x_scale = nullptr,
          .M = checked_int32(M.unwrap(), "M"),
          .K = checked_int32(K.unwrap(), "K"),
          .gemm_follows = false,
          .stream = nullptr,
          .device = device.unwrap(),
      },
      group_size,
      unary_prologue(gelu_input));
}

/**
 * \brief convrot_fp8_rotate_kernel_id for convrot_fp8_rotate_quantize_gated, or for
 *        convrot_fp8_fused_linear_gated when its weight is given.
 *
 * \param gate As passed to the op.
 * \param up As passed to the op.
 * \param group_size Hadamard group width: 64, 128, 256 or 512.
 * \param prologue 2 or 3.
 * \param fused_weight_q Optional float8_e4m3fn [N, K] weight of convrot_fp8_fused_linear_gated.
 * \return 0, 1, 4 or 6 as convrot_fp8_rotate_kernel_id.
 */
int64_t convrot_fp8_gated_rotate_kernel_id(
    tvm::ffi::TensorView gate,
    tvm::ffi::TensorView up,
    int64_t group_size,
    int64_t prologue,
    tvm::ffi::Optional<tvm::ffi::TensorView> fused_weight_q) {
  using namespace convrot_fp8;
  const Prologue kind = checked_gated_prologue(prologue);
  SymbolicSize M{"M"}, K{"K"}, S{"row_stride"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  verify_gated_activation(gate, up, M, K, S, device, group_size);
  if (fused_weight_q.has_value()) {
    return rotate_kernel_id(
        with_gated_input(
            fused_rotate_operands(
                gate, nullptr, nullptr, M.unwrap(), K.unwrap(), fused_weight_q.value(), nullptr, device.unwrap()),
            up,
            S.unwrap()),
        group_size,
        kind);
  }
  return rotate_kernel_id(
      with_gated_input(
          RotateOperands{
              .x = static_cast<const bf16_t*>(gate.data_ptr()),
              .x_q = nullptr,
              .x_scale = nullptr,
              .M = checked_int32(M.unwrap(), "M"),
              .K = checked_int32(K.unwrap(), "K"),
              .gemm_follows = false,
              .stream = nullptr,
              .device = device.unwrap(),
          },
          up,
          S.unwrap()),
      group_size,
      kind);
}

/**
 * \brief convrot_fp8_rotate_quantize_layernorm_scale that also stores the BF16 tensor its prologue rotates.
 *
 * Test introspection: the codes hide most one-ulp differences of that tensor.
 *
 * \param normed BF16 [M, K] output, contiguous and 16-byte aligned.
 * \param x_q, x_scale, x, scale, eps, group_size As convrot_fp8_rotate_quantize_layernorm_scale.
 */
void convrot_fp8_layernorm_scale_probe(
    tvm::ffi::TensorView normed,
    tvm::ffi::TensorView x_q,
    tvm::ffi::TensorView x_scale,
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView scale,
    double eps,
    int64_t group_size) {
  using namespace convrot_fp8;
  SymbolicSize M{"M"}, K{"K"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  verify_activation<bf16_t>(x, "x", M, K, device, group_size);
  verify_activation<bf16_t>(normed, "normed", M, K, device, group_size);
  rotate_quantize_layernorm_scale(x_q, x_scale, x, scale, eps, group_size, static_cast<bf16_t*>(normed.data_ptr()));
}

/**
 * \brief The rotate kernel convrot_fp8_rotate_quantize_layernorm_scale launches for these arguments.
 *
 * \param x, scale, group_size As passed to the op.
 * \return 17 for the packed-pair schedule behind the LayerNorm-scale prologue; 0 when the op has no kernel
 *         for the arguments (another K or group size, rows that are not 32-byte aligned, a CC 10.0 build).
 */
int64_t
convrot_fp8_layernorm_scale_rotate_kernel_id(tvm::ffi::TensorView x, tvm::ffi::TensorView scale, int64_t group_size) {
  using namespace convrot_fp8;
  SymbolicSize M{"M"}, K{"K"}, B{"B"}, S{"scale_row_stride"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  verify_layernorm_scale_input(x, scale, M, K, B, S, device, group_size);
  return layernorm_scale_kernel_id(x, scale, K.unwrap(), B.unwrap(), S.unwrap(), group_size);
}

/**
 * \brief convrot_fp8_rotate_quantize_rmsnorm_scale that also stores the BF16 tensor its prologue rotates.
 *
 * Test introspection: the codes hide most one-ulp differences of that tensor.
 *
 * \param normed BF16 [M, K] output, contiguous and 16-byte aligned.
 * \param x_q, x_scale, x, weight, scale, eps, group_size, prologue As convrot_fp8_rotate_quantize_rmsnorm_scale.
 */
void convrot_fp8_rmsnorm_scale_probe(
    tvm::ffi::TensorView normed,
    tvm::ffi::TensorView x_q,
    tvm::ffi::TensorView x_scale,
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView scale,
    double eps,
    int64_t group_size,
    int64_t prologue) {
  using namespace convrot_fp8;
  SymbolicSize M{"M"}, K{"K"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  verify_activation<bf16_t>(x, "x", M, K, device, group_size);
  verify_activation<bf16_t>(normed, "normed", M, K, device, group_size);
  rotate_quantize_rmsnorm_scale(
      x_q, x_scale, x, weight, scale, eps, group_size, prologue, static_cast<bf16_t*>(normed.data_ptr()));
}

/**
 * \brief The rotate kernel convrot_fp8_rotate_quantize_rmsnorm_scale launches for these arguments.
 *
 * \param x, weight, scale, group_size, prologue As passed to the op.
 * \return 18 for the four-lane schedule behind the RMSNorm-scale prologue, 19 for the one that forms 1 + scale
 *         (prologue 6); 0 when the op has no kernel for the arguments (another K or group size, operands that
 *         are not 32-byte aligned, a scale stride that is not a multiple of 16, a CC 10.0 build).
 */
int64_t convrot_fp8_rmsnorm_scale_rotate_kernel_id(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView scale,
    int64_t group_size,
    int64_t prologue) {
  using namespace convrot_fp8;
  const bool one_plus = rmsnorm_scale_is_one_plus(prologue);
  SymbolicSize M{"M"}, K{"K"}, B{"B"}, S{"scale_row_stride"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  verify_rmsnorm_scale_input(x, weight, scale, M, K, B, S, device, group_size);
  return rmsnorm_scale_kernel_id(x, weight, scale, K.unwrap(), S.unwrap(), group_size, one_plus);
}

}  // namespace sglang
