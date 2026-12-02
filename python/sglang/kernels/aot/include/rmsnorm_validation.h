/* Copyright 2025 SGLang Team. All Rights Reserved.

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
#pragma once

#include <ATen/ATen.h>

#include <cstdint>
#include <numeric>

namespace sgl_kernel {

// The imported FlashInfer entry points do not guard empty launches or vector alignment.
// Keep these checks at the registered native boundary so Dynamo cannot bypass them.
template <auto norm, bool fused = false>
void checked_rmsnorm(at::Tensor& first, at::Tensor& second, at::Tensor& weight, double eps, bool enable_pdl) {
  const auto& input = fused ? first : second;
  const auto& other = fused ? second : first;
  const char* other_name = fused ? "residual" : "output";
  TORCH_CHECK(input.dim() == 2, "input must be 2D");
  TORCH_CHECK(weight.dim() == 1, "weight must be 1D");
  TORCH_CHECK(other.sizes() == input.sizes(), other_name, " must have the same shape as input");
  TORCH_CHECK(weight.size(0) == input.size(1), "weight size must match the hidden size");
  TORCH_CHECK(
      input.scalar_type() == at::kHalf || input.scalar_type() == at::kBFloat16,
      "input must have dtype float16 or bfloat16");

  const bool empty = input.numel() == 0;
  const size_t align_bytes = std::gcd<size_t>(16, static_cast<size_t>(input.size(1)) * input.element_size());
  const auto check_tensor = [&](const at::Tensor& tensor, const char* name) {
    TORCH_CHECK(
        tensor.is_cuda() && tensor.device() == input.device(), name, " must be on the same CUDA device as input");
    TORCH_CHECK(tensor.scalar_type() == input.scalar_type(), name, " must have the same dtype as input");
    TORCH_CHECK(tensor.stride(-1) == 1, name, " must be contiguous in the last dimension");
    if (empty) {
      return;
    }
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(tensor.data_ptr()) % align_bytes == 0,
        name,
        " data pointer must be ",
        align_bytes,
        "-byte aligned");
    // Only rows that are actually accessed impose a row-stride alignment requirement.
    if (tensor.dim() == 2 && tensor.size(0) > 1) {
      TORCH_CHECK(
          (tensor.stride(0) * tensor.element_size()) % align_bytes == 0,
          name,
          " row stride must be a multiple of ",
          align_bytes,
          " bytes");
    }
  };
  check_tensor(input, "input");
  check_tensor(weight, "weight");
  check_tensor(other, other_name);
  if (empty) {
    return;
  }
  // Preserve the original kernel, stream handling, and CUDA launch-status checks.
  norm(first, second, weight, eps, enable_pdl);
}

}  // namespace sgl_kernel
