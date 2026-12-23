// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the SGLang project
// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>

#include "../common.h"
#include "op.h"

std::tuple<at::Tensor, at::Tensor> per_token_quant_int8_cpu(at::Tensor& A) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(A);
  CHECK_DIM(2, A);
  TORCH_CHECK(A.scalar_type() == at::kBFloat16, "per_token_quant_int8_cpu: expected BF16 input");

  const int64_t M = A.size(0);
  const int64_t K = A.size(1);
  const int64_t lda = A.stride(0);

  auto Aq = at::empty({M, K}, A.options().dtype(at::kChar));
  auto As = at::empty({M}, A.options().dtype(at::kFloat));

  const auto* input = A.data_ptr<at::BFloat16>();
  auto* int8_input = Aq.data_ptr<int8_t>();
  auto* input_scales = As.data_ptr<float>();

  at::parallel_for(0, M, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      op::quantize_row_int8(int8_input + m * K, input_scales + m, input + m * lda, K);
    }
  });

  return {Aq, As};
}

at::Tensor int8_scaled_mm_cpu(
    at::Tensor& /*mat1*/,
    at::Tensor& /*mat2*/,
    at::Tensor& /*scales1*/,
    at::Tensor& /*scales2*/,
    const std::optional<at::Tensor>& /*bias*/,
    at::ScalarType /*out_dtype*/,
    bool /*is_vnni*/) {
  TORCH_CHECK(false, "not implemented yet");
  return at::Tensor();
}
