// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>

#include "moe.h"

#include "../../gemm.h"

at::Tensor fused_experts_cpu(
    at::Tensor& hidden_states,
    at::Tensor& w13,
    at::Tensor& w2,
    at::Tensor& topk_weights,
    at::Tensor& topk_ids,
    bool inplace,
    int64_t moe_comp_method,
    const std::optional<at::Tensor>& w13_scale,
    const std::optional<at::Tensor>& w2_scale,
    const std::optional<at::Tensor>& w13_zero,
    const std::optional<at::Tensor>& w2_zero,
    const std::optional<std::vector<int64_t>> block_size,
    const std::optional<at::Tensor>& w13_bias,
    const std::optional<at::Tensor>& w2_bias,
    const std::optional<double>& alpha,
    const std::optional<double>& limit,
    bool is_vnni,
    const std::optional<std::string>& activation) {
  switch (static_cast<CPUQuantMethod>(moe_comp_method)) {
    case CPUQuantMethod::INT8_W8A8:
      TORCH_CHECK(w13_scale && w2_scale, "Arm dynamic INT8 MoE requires both weight scales");
      return run_int8_dynamic_experts(
          hidden_states, w13, w2, topk_weights, topk_ids, inplace, w13_scale, w2_scale, activation);
    case CPUQuantMethod::BF16:
      TORCH_CHECK(is_vnni, "Arm BF16 MoE requires prepacked weights");
      TORCH_CHECK(
          !w13_scale && !w2_scale && !w13_zero && !w2_zero && !block_size,
          "Unquantized Arm BF16 MoE does not accept quantization parameters");
      return run_bf16_experts(
          hidden_states, w13, w2, topk_weights, topk_ids, inplace, w13_bias, w2_bias, alpha, limit, activation);
    default:
      TORCH_CHECK(false, "Unsupported Arm MoE computation method: ", moe_comp_method);
  }
}
