// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <ATen/ATen.h>

at::Tensor fused_experts_cpu_int8_dynamic(
    const at::Tensor& hidden_states,
    const at::Tensor& w13,
    const at::Tensor& w2,
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids,
    bool inplace,
    const std::optional<at::Tensor>& w13_scale,
    const std::optional<at::Tensor>& w2_scale,
    const std::optional<std::string>& activation);

void prepack_moe_weight(const at::Tensor& weight, at::Tensor& packed_weight, const std::string& isa);

void fused_experts_cpu_bf16(
    at::Tensor& output,
    const at::Tensor& input,
    const at::Tensor& w13,
    const at::Tensor& w2,
    const std::optional<at::Tensor>& w13_bias,
    const std::optional<at::Tensor>& w2_bias,
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids,
    bool skip_weighted,
    const std::string& activation,
    const std::string& isa);
