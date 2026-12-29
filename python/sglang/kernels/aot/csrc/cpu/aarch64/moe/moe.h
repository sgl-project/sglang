// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <ATen/ATen.h>

at::Tensor run_int8_dynamic_experts(
    const at::Tensor& hidden_states,
    const at::Tensor& w13,
    const at::Tensor& w2,
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids,
    bool inplace,
    const std::optional<at::Tensor>& w13_scale,
    const std::optional<at::Tensor>& w2_scale,
    const std::optional<std::string>& activation);

at::Tensor run_bf16_experts(
    at::Tensor& input,
    const at::Tensor& w13,
    const at::Tensor& w2,
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids,
    bool inplace,
    const std::optional<at::Tensor>& w13_bias,
    const std::optional<at::Tensor>& w2_bias,
    const std::optional<double>& alpha,
    const std::optional<double>& limit,
    const std::optional<std::string>& activation);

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
    const std::string& activation);
