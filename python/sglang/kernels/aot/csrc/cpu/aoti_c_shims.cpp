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

#include <ATen/Tensor.h>
#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/csrc/inductor/aoti_torch/utils.h>

#include <optional>
#include <string>
#include <tuple>
#include <vector>

// Declarations of CPU kernel functions implemented in other translation units
void multimodal_rotary_embedding_cpu(
    at::Tensor& positions,
    at::Tensor& query,
    at::Tensor& key,
    int64_t head_size,
    at::Tensor& cos_sin_cache,
    const std::optional<std::vector<int64_t>>& mrope_section,
    bool mrope_interleaved,
    bool is_neox);

at::Tensor fp8_scaled_mm_cpu(
    at::Tensor& mat1,
    at::Tensor& mat2,
    at::Tensor& scales2,
    std::vector<int64_t> block_size,
    const std::optional<at::Tensor>& bias,
    at::ScalarType out_dtype,
    bool is_vnni);

#ifndef SGLANG_CPU_ARM64_SKIP_X86_ONLY_OPS
at::Tensor fused_experts_cpu(
    at::Tensor& hidden_states,
    at::Tensor& w1,
    at::Tensor& w2,
    at::Tensor& topk_weights,
    at::Tensor& topk_ids,
    bool inplace,
    int64_t moe_comp_method,
    const std::optional<at::Tensor>& w1_scale,
    const std::optional<at::Tensor>& w2_scale,
    const std::optional<at::Tensor>& w1_zero,
    const std::optional<at::Tensor>& w2_zero,
    const std::optional<std::vector<int64_t>> block_size,
    const std::optional<at::Tensor>& w1_bias,
    const std::optional<at::Tensor>& w2_bias,
    const std::optional<double>& alpha,
    const std::optional<double>& limit,
    bool is_vnni,
    const std::optional<std::string>& activation);

at::Tensor shared_expert_cpu(
    at::Tensor& hidden_states,
    at::Tensor& w1,
    at::Tensor& w2,
    const std::optional<at::Tensor>& fused_experts_out,
    const std::optional<double> routed_scaling_factor,
    bool inplace,
    bool use_int8_w8a8,
    bool use_fp8_w8a16,
    const std::optional<at::Tensor>& w1_scale,
    const std::optional<at::Tensor>& w2_scale,
    const std::optional<std::vector<int64_t>> block_size,
    bool is_vnni);

std::tuple<at::Tensor, at::Tensor, at::Tensor> qkv_proj_with_rope(
    at::Tensor& hidden_states,
    at::Tensor& q_a_proj_weight,
    at::Tensor& q_b_proj_weight,
    at::Tensor& kv_a_proj_weight,
    at::Tensor& w_kc,
    at::Tensor& q_a_layernorm_weight,
    at::Tensor& kv_a_layernorm_weight,
    at::Tensor& positions,
    at::Tensor& cos_sin_cache,
    double eps,
    bool use_int8_w8a8,
    bool use_fp8_w8a16,
    std::optional<at::Tensor> q_a_proj_scale,
    std::optional<at::Tensor> q_b_proj_scale,
    std::optional<at::Tensor> kv_a_proj_scale,
    std::optional<at::Tensor> w_scale,
    bool is_vnni,
    std::optional<std::vector<int64_t>> block_size);

std::tuple<at::Tensor, at::Tensor, at::Tensor> qkv_proj_with_rope_fused_weight(
    at::Tensor& hidden_states,
    at::Tensor& qkv_a_proj_weight,
    at::Tensor& q_b_proj_weight,
    at::Tensor& w_kc,
    at::Tensor& q_a_layernorm_weight,
    at::Tensor& kv_a_layernorm_weight,
    at::Tensor& positions,
    at::Tensor& cos_sin_cache,
    double eps,
    bool use_int8_w8a8,
    bool use_fp8_w8a16,
    std::optional<at::Tensor> qkv_a_proj_scale,
    std::optional<at::Tensor> q_b_proj_scale,
    std::optional<at::Tensor> w_scale,
    bool is_vnni,
    std::optional<std::vector<int64_t>> block_size,
    int64_t q_lora_rank,
    int64_t kv_lora_rank,
    int64_t qk_rope_head_dim);
#endif

at::Tensor rmsnorm_cpu(at::Tensor& input, at::Tensor& weight, double eps);

void fused_add_rmsnorm_cpu(at::Tensor& input, at::Tensor& residual, at::Tensor& weight, double eps);

at::Tensor silu_and_mul_cpu(at::Tensor& input);

static inline at::Tensor& to_tensor(AtenTensorHandle h) {
  return *torch::aot_inductor::tensor_handle_to_tensor_pointer(h);
}

static inline std::optional<at::Tensor> to_opt_tensor(const AtenTensorHandle* h) {
  if (!h || !*h) return std::nullopt;
  return *torch::aot_inductor::tensor_handle_to_tensor_pointer(*h);
}

static inline std::optional<double> to_opt_double(const double* p) {
  if (!p) return std::nullopt;
  return *p;
}

static inline std::optional<std::string> to_opt_string(const char* const* s) {
  if (!s || !*s) return std::nullopt;
  return std::string(*s);
}

static inline std::optional<std::vector<int64_t>> to_opt_int64_vec(const int64_t* const* p, int64_t len) {
  if (!p || !*p || len <= 0) return std::nullopt;
  return std::vector<int64_t>(*p, *p + len);
}

extern "C" {

int aoti_torch_cpu_multimodal_rotary_embedding_cpu(
    AtenTensorHandle positions,
    AtenTensorHandle query,
    AtenTensorHandle key,
    int64_t head_size,
    AtenTensorHandle cos_sin,
    const int64_t* const* mrope_section,
    int64_t mrope_section_size,
    bool mrope_interleaved,
    bool is_neox,
    void* unused_out) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    multimodal_rotary_embedding_cpu(
        to_tensor(positions),
        to_tensor(query),
        to_tensor(key),
        head_size,
        to_tensor(cos_sin),
        to_opt_int64_vec(mrope_section, mrope_section_size),
        mrope_interleaved,
        is_neox);
  });
}

int aoti_torch_cpu_fp8_scaled_mm_cpu(
    AtenTensorHandle mat1,
    AtenTensorHandle mat2,
    AtenTensorHandle scales2,
    const int64_t* block_size,
    int64_t block_size_len,
    const AtenTensorHandle* bias,
    int32_t out_dtype,
    bool is_vnni,
    AtenTensorHandle* out) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    at::Tensor res = fp8_scaled_mm_cpu(
        to_tensor(mat1),
        to_tensor(mat2),
        to_tensor(scales2),
        std::vector<int64_t>(block_size, block_size + block_size_len),
        to_opt_tensor(bias),
        static_cast<at::ScalarType>(out_dtype),
        is_vnni);
    *out = torch::aot_inductor::new_tensor_handle(std::move(res));
  });
}

#ifndef SGLANG_CPU_ARM64_SKIP_X86_ONLY_OPS
int aoti_torch_cpu_fused_experts_cpu(
    AtenTensorHandle hidden_states,
    AtenTensorHandle w1,
    AtenTensorHandle w2,
    AtenTensorHandle topk_weights,
    AtenTensorHandle topk_ids,
    bool inplace,
    int64_t moe_comp_method,
    const AtenTensorHandle* w1_scale,
    const AtenTensorHandle* w2_scale,
    const AtenTensorHandle* w1_zero,
    const AtenTensorHandle* w2_zero,
    const int64_t* const* block_size,
    int64_t block_size_len,
    const AtenTensorHandle* w1_bias,
    const AtenTensorHandle* w2_bias,
    const double* alpha,
    const double* limit,
    bool is_vnni,
    const char* const* activation,
    AtenTensorHandle* out) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    at::Tensor res = fused_experts_cpu(
        to_tensor(hidden_states),
        to_tensor(w1),
        to_tensor(w2),
        to_tensor(topk_weights),
        to_tensor(topk_ids),
        inplace,
        moe_comp_method,
        to_opt_tensor(w1_scale),
        to_opt_tensor(w2_scale),
        to_opt_tensor(w1_zero),
        to_opt_tensor(w2_zero),
        to_opt_int64_vec(block_size, block_size_len),
        to_opt_tensor(w1_bias),
        to_opt_tensor(w2_bias),
        to_opt_double(alpha),
        to_opt_double(limit),
        is_vnni,
        to_opt_string(activation));
    *out = torch::aot_inductor::new_tensor_handle(std::move(res));
  });
}

int aoti_torch_cpu_shared_expert_cpu(
    AtenTensorHandle hidden_states,
    AtenTensorHandle w1,
    AtenTensorHandle w2,
    const AtenTensorHandle* fused_experts_out,
    const double* routed_scaling_factor,
    bool inplace,
    bool use_int8_w8a8,
    bool use_fp8_w8a16,
    const AtenTensorHandle* w1_scale,
    const AtenTensorHandle* w2_scale,
    const int64_t* const* block_size,
    int64_t block_size_len,
    bool is_vnni,
    AtenTensorHandle* out) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    at::Tensor res = shared_expert_cpu(
        to_tensor(hidden_states),
        to_tensor(w1),
        to_tensor(w2),
        to_opt_tensor(fused_experts_out),
        to_opt_double(routed_scaling_factor),
        inplace,
        use_int8_w8a8,
        use_fp8_w8a16,
        to_opt_tensor(w1_scale),
        to_opt_tensor(w2_scale),
        to_opt_int64_vec(block_size, block_size_len),
        is_vnni);
    *out = torch::aot_inductor::new_tensor_handle(std::move(res));
  });
}

int aoti_torch_cpu_qkv_proj_with_rope(
    AtenTensorHandle hidden_states,
    AtenTensorHandle q_a_proj_weight,
    AtenTensorHandle q_b_proj_weight,
    AtenTensorHandle kv_a_proj_weight,
    AtenTensorHandle w_kc,
    AtenTensorHandle q_a_layernorm_weight,
    AtenTensorHandle kv_a_layernorm_weight,
    AtenTensorHandle positions,
    AtenTensorHandle cos_sin_cache,
    double eps,
    bool use_int8_w8a8,
    bool use_fp8_w8a16,
    const AtenTensorHandle* q_a_proj_scale,
    const AtenTensorHandle* q_b_proj_scale,
    const AtenTensorHandle* kv_a_proj_scale,
    const AtenTensorHandle* w_scale,
    bool is_vnni,
    const int64_t* const* block_size,
    int64_t block_size_len,
    AtenTensorHandle* out0,
    AtenTensorHandle* out1,
    AtenTensorHandle* out2) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    auto [t0, t1, t2] = qkv_proj_with_rope(
        to_tensor(hidden_states),
        to_tensor(q_a_proj_weight),
        to_tensor(q_b_proj_weight),
        to_tensor(kv_a_proj_weight),
        to_tensor(w_kc),
        to_tensor(q_a_layernorm_weight),
        to_tensor(kv_a_layernorm_weight),
        to_tensor(positions),
        to_tensor(cos_sin_cache),
        eps,
        use_int8_w8a8,
        use_fp8_w8a16,
        to_opt_tensor(q_a_proj_scale),
        to_opt_tensor(q_b_proj_scale),
        to_opt_tensor(kv_a_proj_scale),
        to_opt_tensor(w_scale),
        is_vnni,
        to_opt_int64_vec(block_size, block_size_len));
    *out0 = torch::aot_inductor::new_tensor_handle(std::move(t0));
    *out1 = torch::aot_inductor::new_tensor_handle(std::move(t1));
    *out2 = torch::aot_inductor::new_tensor_handle(std::move(t2));
  });
}

int aoti_torch_cpu_qkv_proj_with_rope_fused_weight(
    AtenTensorHandle hidden_states,
    AtenTensorHandle qkv_a_proj_weight,
    AtenTensorHandle q_b_proj_weight,
    AtenTensorHandle w_kc,
    AtenTensorHandle q_a_layernorm_weight,
    AtenTensorHandle kv_a_layernorm_weight,
    AtenTensorHandle positions,
    AtenTensorHandle cos_sin_cache,
    double eps,
    bool use_int8_w8a8,
    bool use_fp8_w8a16,
    const AtenTensorHandle* qkv_a_proj_scale,
    const AtenTensorHandle* q_b_proj_scale,
    const AtenTensorHandle* w_scale,
    bool is_vnni,
    const int64_t* const* block_size,
    int64_t block_size_len,
    int64_t q_lora_rank,
    int64_t kv_lora_rank,
    int64_t qk_rope_head_dim,
    AtenTensorHandle* out0,
    AtenTensorHandle* out1,
    AtenTensorHandle* out2) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    auto [t0, t1, t2] = qkv_proj_with_rope_fused_weight(
        to_tensor(hidden_states),
        to_tensor(qkv_a_proj_weight),
        to_tensor(q_b_proj_weight),
        to_tensor(w_kc),
        to_tensor(q_a_layernorm_weight),
        to_tensor(kv_a_layernorm_weight),
        to_tensor(positions),
        to_tensor(cos_sin_cache),
        eps,
        use_int8_w8a8,
        use_fp8_w8a16,
        to_opt_tensor(qkv_a_proj_scale),
        to_opt_tensor(q_b_proj_scale),
        to_opt_tensor(w_scale),
        is_vnni,
        to_opt_int64_vec(block_size, block_size_len),
        q_lora_rank,
        kv_lora_rank,
        qk_rope_head_dim);
    *out0 = torch::aot_inductor::new_tensor_handle(std::move(t0));
    *out1 = torch::aot_inductor::new_tensor_handle(std::move(t1));
    *out2 = torch::aot_inductor::new_tensor_handle(std::move(t2));
  });
}
#endif

int aoti_torch_cpu_rmsnorm_cpu(AtenTensorHandle input, AtenTensorHandle weight, double eps, AtenTensorHandle* out) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    at::Tensor res = rmsnorm_cpu(to_tensor(input), to_tensor(weight), eps);
    *out = torch::aot_inductor::new_tensor_handle(std::move(res));
  });
}

int aoti_torch_cpu_fused_add_rmsnorm_cpu(
    AtenTensorHandle input, AtenTensorHandle residual, AtenTensorHandle weight, double eps, void* unused_out) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE(
      { fused_add_rmsnorm_cpu(to_tensor(input), to_tensor(residual), to_tensor(weight), eps); });
}

int aoti_torch_cpu_silu_and_mul_cpu(AtenTensorHandle input, AtenTensorHandle* out) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    at::Tensor res = silu_and_mul_cpu(to_tensor(input));
    *out = torch::aot_inductor::new_tensor_handle(std::move(res));
  });
}
}
