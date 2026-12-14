// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>

#include "moe.h"

#include <ATen/cpu/Utils.h>

#include <limits>
#include <mutex>

#include "../../gemm.h"

namespace {

bool has_neon_bf16() {
  static const bool supported = [] {
    const auto caps = at::cpu::get_cpu_capabilities();
    return caps.contains("neon") && caps.at("neon").toBool() && caps.contains("bf16") && caps.at("bf16").toBool();
  }();
  return supported;
}

at::Tensor pack_neon_weight(const at::Tensor& weight) {
  auto packed = at::empty(weight.sizes(), weight.options());
  prepack_moe_weight(weight.contiguous(), packed, "neon");
  return packed;
}

std::optional<at::Tensor> neon_bias(const std::optional<at::Tensor>& bias, int64_t experts, int64_t channels) {
  if (!bias) return std::nullopt;
  CHECK_CPU((*bias));
  TORCH_CHECK(bias->sizes() == at::IntArrayRef({experts, channels}), "Unexpected Arm MoE bias shape");
  return bias->to(at::kBFloat16).contiguous();
}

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
    bool packed,
    const std::optional<std::string>& activation) {
  TORCH_CHECK(has_neon_bf16(), "Arm BF16 MoE requires NEON and BF16 instructions");
  CHECK_CPU(input);
  CHECK_CPU(w13);
  CHECK_CPU(w2);
  CHECK_CPU(topk_weights);
  CHECK_CPU(topk_ids);
  TORCH_CHECK(
      input.scalar_type() == at::kBFloat16 && w13.scalar_type() == at::kBFloat16 && w2.scalar_type() == at::kBFloat16,
      "Arm BF16 MoE requires BF16 inputs and weights");
  CHECK_DIM(2, input);
  CHECK_DIM(3, w13);
  CHECK_DIM(3, w2);
  CHECK_DIM(2, topk_ids);
  TORCH_CHECK(topk_ids.scalar_type() == at::kInt || topk_ids.scalar_type() == at::kLong, "Expected integer expert IDs");
  TORCH_CHECK(
      topk_weights.sizes() == topk_ids.sizes() && topk_ids.size(0) == input.size(0) && topk_ids.size(1) > 0,
      "Expected matching nonempty top-k routes for each token");
  const int64_t experts = w2.size(0), hidden = w2.size(1), intermediate = w2.size(2);
  TORCH_CHECK(
      experts > 0 && hidden > 0 && intermediate > 0 && hidden % 32 == 0 && intermediate % 32 == 0,
      "Arm BF16 MoE requires nonempty experts and projection widths divisible by 32");
  constexpr int64_t max_index = std::numeric_limits<int32_t>::max();
  TORCH_CHECK(w13.numel() <= max_index && w2.numel() <= max_index, "Arm BF16 MoE weights exceed 32-bit indexing");
  TORCH_CHECK(
      input.size(1) == hidden && w13.sizes() == at::IntArrayRef({experts, 2 * intermediate, hidden}),
      "Unexpected Arm BF16 MoE projection shapes");

  std::string act = activation.value_or("silu");
  if (alpha || limit) {
    TORCH_CHECK(
        alpha == 1.702 && limit == 7.0 && (act == "silu" || act == "swiglu" || act == "swigluoai"),
        "Arm clamped SwiGLU requires alpha=1.702 and limit=7");
    act = "swigluoai";
  }

  auto output = at::empty(input.sizes(), input.options());
  if (input.size(0) == 0) return inplace ? input : output;

  // The kernel uses 32-bit row offsets. Bound each call's routed rows and GEMM intermediates.
  const int64_t bytes_per_route = 2 * sizeof(int32_t) + 2 * intermediate + 4 * hidden;
  const int64_t top_k = topk_ids.size(1);
  constexpr int64_t chunk_bytes = int64_t{1} << 30;
  TORCH_CHECK(top_k <= chunk_bytes / bytes_per_route, "One token exceeds the Arm BF16 MoE workspace limit");
  const int64_t chunk_tokens = chunk_bytes / (top_k * bytes_per_route);
  const auto packed_w13 = packed ? w13.contiguous() : pack_neon_weight(w13);
  const auto packed_w2 = packed ? w2.contiguous() : pack_neon_weight(w2);
  const auto bias13 = neon_bias(w13_bias, experts, 2 * intermediate);
  const auto bias2 = neon_bias(w2_bias, experts, hidden);

  for (int64_t start = 0; start < input.size(0); start += chunk_tokens) {
    const int64_t rows = std::min(chunk_tokens, input.size(0) - start);
    auto x = input.narrow(0, start, rows).contiguous();
    auto out = output.narrow(0, start, rows);
    auto ids = topk_ids.narrow(0, start, rows);
    auto weights = topk_weights.narrow(0, start, rows).to(at::kFloat);
    // Missing experts contribute zero. Mask before narrowing int64 IDs to the native index type.
    const auto dropped = ids.lt(0).logical_or(ids.ge(experts));
    ids = ids.masked_fill(dropped, 0).to(at::kInt).contiguous();
    weights = weights.masked_fill(dropped, 0).contiguous();

    // Independent calls share a process-wide scratchpad. Preparation can run concurrently.
    static std::mutex scratchpad_mutex;
    const std::lock_guard<std::mutex> lock(scratchpad_mutex);
    fused_experts_cpu_bf16(out, x, packed_w13, packed_w2, bias13, bias2, weights, ids, false, act, "neon");
  }
  return inplace ? input.copy_(output) : output;
}

}  // namespace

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
      return fused_experts_cpu_int8_dynamic(
          hidden_states, w13, w2, topk_weights, topk_ids, inplace, w13_scale, w2_scale, activation);
    case CPUQuantMethod::BF16:
      TORCH_CHECK(
          !w13_scale && !w2_scale && !w13_zero && !w2_zero && !block_size,
          "Unquantized Arm BF16 MoE does not accept quantization parameters");
      return run_bf16_experts(
          hidden_states,
          w13,
          w2,
          topk_weights,
          topk_ids,
          inplace,
          w13_bias,
          w2_bias,
          alpha,
          limit,
          is_vnni,
          activation);
    default:
      TORCH_CHECK(false, "Unsupported Arm MoE computation method: ", moe_comp_method);
  }
}
