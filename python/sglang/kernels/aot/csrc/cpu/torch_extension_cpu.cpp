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

#include <ATen/ATen.h>
#include <torch/all.h>
#include <torch/library.h>

#include "sgl_kernel_ops.h"
#include "shm.h"

// silu_and_mul
at::Tensor silu_and_mul_cpu(at::Tensor& input);
void silu_and_mul_clamp_cpu(const at::Tensor& input, at::Tensor& output, double swiglu_limit);

// gelu_and_mul
at::Tensor gelu_tanh_and_mul_cpu(const at::Tensor& input);
at::Tensor gelu_and_mul_cpu(const at::Tensor& input);

// fused_sigmoid_mul
void fused_sigmoid_mul_cpu(at::Tensor& input, const at::Tensor& gate);

// l2norm
at::Tensor l2norm_cpu(at::Tensor& input, double eps);

// rmsnorm
at::Tensor rmsnorm_cpu(at::Tensor& input, at::Tensor& weight, double eps);
at::Tensor gemma_rmsnorm_cpu(at::Tensor& input, at::Tensor& weight, double eps);
at::Tensor gemma3_rmsnorm_cpu(at::Tensor& input, at::Tensor& weight, double eps);
at::Tensor gemma4_rmsnorm_cpu(at::Tensor& input, at::Tensor& weight, double eps, double scale_shift, bool with_scale);

// layernorm
at::Tensor
layernorm_cpu(const at::Tensor& input, const at::Tensor& weight, const std::optional<at::Tensor>& bias, double eps);

// mhc
std::tuple<at::Tensor, at::Tensor, at::Tensor> mhc_pre_cpu(
    const at::Tensor& residual,
    const at::Tensor& fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    double rms_eps,
    double hc_pre_eps,
    double hc_sinkhorn_eps,
    double hc_post_mult_value,
    int64_t sinkhorn_repeat,
    const std::optional<at::Tensor>& norm_weight,
    const std::optional<double>& norm_eps,
    bool eps_outside_sqrt,
    int64_t n_splits_pre);

at::Tensor mhc_post_cpu(
    const at::Tensor& x, const at::Tensor& residual, const at::Tensor& post_layer_mix, const at::Tensor& comb_res_mix);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> mhc_fused_post_pre_cpu(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& post_layer_mix,
    const at::Tensor& comb_res_mix,
    const at::Tensor& fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    double rms_eps,
    double hc_pre_eps,
    double hc_sinkhorn_eps,
    double hc_post_mult_value,
    int64_t sinkhorn_repeat,
    const std::optional<at::Tensor>& norm_weight,
    const std::optional<double>& norm_eps,
    bool eps_outside_sqrt);

std::tuple<at::Tensor, at::Tensor, at::Tensor> hc_split_sinkhorn_cpu(
    const at::Tensor& mixes, const at::Tensor& hc_scale, const at::Tensor& hc_base, int64_t sinkhorn_iters, double eps);

std::tuple<at::Tensor, at::Tensor, at::Tensor> hc_mix_stats_sinkhorn_cpu(
    const at::Tensor& x_flat,
    const at::Tensor& fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    int64_t sinkhorn_iters,
    double rms_eps,
    double hc_eps);

at::Tensor hc_combine_cpu(const at::Tensor& x_flat, const at::Tensor& pre);

// fused_scale_shift
at::Tensor
fused_scale_shift_cpu(const at::Tensor& input, const at::Tensor& scale, const at::Tensor& shift, double scale_constant);

// fused_norm_scale_shift
at::Tensor fused_norm_scale_shift_cpu(
    const at::Tensor& input,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias,
    const at::Tensor& scale,
    const at::Tensor& shift,
    const std::string& norm_type,
    double eps);

// fused_scale_residual_norm_scale_shift
std::tuple<at::Tensor, at::Tensor> fused_scale_residual_norm_scale_shift_cpu(
    const at::Tensor& residual,
    const at::Tensor& input,
    const std::optional<at::Tensor>& gate,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias,
    const at::Tensor& scale,
    const at::Tensor& shift,
    const std::string& norm_type,
    double eps);

// qwen3_next_rmsnorm_gated
at::Tensor fused_rmsnorm_gated_cpu(
    at::Tensor& input, at::Tensor& weight, at::Tensor& gate, double eps, const std::string& activation);

// mamba2 gated rmsnorm (gate applied before grouped norm)
at::Tensor mamba_gated_rmsnorm_cpu(
    const at::Tensor& input, const at::Tensor& gate, const at::Tensor& weight, int64_t group_size, double eps);

// fused_add_rmsnorm
void fused_add_rmsnorm_cpu(at::Tensor& input, at::Tensor& residual, at::Tensor& weight, double eps);
void gemma_fused_add_rmsnorm_cpu(at::Tensor& input, at::Tensor& residual, at::Tensor& weight, double eps);

std::tuple<at::Tensor, at::Tensor> fused_dual_residual_rmsnorm_cpu(
    const at::Tensor& x, const at::Tensor& residual, const at::Tensor& weight1, const at::Tensor& weight2, double eps);

// fused_add_layernorm
at::Tensor fused_add_layernorm_cpu(
    const at::Tensor& input,
    at::Tensor& residual,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    double eps);

// fused_qk_norm (per-head, in place)
void fused_qk_norm_cpu(
    at::Tensor& q, at::Tensor& k, const at::Tensor& q_weight, const at::Tensor& k_weight, double eps);
void fused_qk_norm_rope_cpu(
    at::Tensor& q,
    at::Tensor& k,
    const at::Tensor& q_weight,
    const at::Tensor& k_weight,
    double eps,
    bool is_neox,
    const at::Tensor& position_ids,
    const at::Tensor& cos_sin_cache,
    int64_t rotary_dim);

// fused_qk_rmsnorm
std::tuple<at::Tensor, at::Tensor> fused_qk_rmsnorm_cpu(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& q_weight, const at::Tensor& k_weight, double eps);
at::Tensor fused_qk_rmsnorm_sumsq_cpu(const at::Tensor& q, const at::Tensor& k);
std::tuple<at::Tensor, at::Tensor> fused_qk_rmsnorm_apply_from_stats_cpu(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& q_weight,
    const at::Tensor& k_weight,
    const at::Tensor& sum_sq,
    int64_t tp_world_size,
    double eps);

// fused_qk_gemma_rmsnorm
std::tuple<at::Tensor, at::Tensor> fused_qk_gemma_rmsnorm_cpu(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& q_weight,
    const at::Tensor& k_weight,
    double eps,
    int64_t head_dim);
std::tuple<at::Tensor, at::Tensor, at::Tensor> fused_qk_gemma_rmsnorm_with_gate_cpu(
    const at::Tensor& q_gate,
    const at::Tensor& k,
    const at::Tensor& q_weight,
    const at::Tensor& k_weight,
    double eps,
    int64_t head_dim,
    int64_t num_head);
// speculative decoding
void verify_tree_greedy_cpu(
    at::Tensor predicts,
    at::Tensor accept_index,
    at::Tensor accept_token_num,
    const at::Tensor& candidates,
    const at::Tensor& retrive_index,
    const at::Tensor& retrive_next_token,
    const at::Tensor& retrive_next_sibling,
    const at::Tensor& target_predict);

void build_tree_kernel_efficient_cpu(
    const at::Tensor& parent_list,
    const at::Tensor& selected_index,
    const at::Tensor& verified_seq_len,
    at::Tensor tree_mask,
    at::Tensor positions,
    at::Tensor retrive_index,
    at::Tensor retrive_next_token,
    at::Tensor retrive_next_sibling,
    int64_t topk,
    int64_t depth,
    int64_t draft_token_num,
    int64_t tree_mask_mode);

void assign_req_to_token_pool_cpu(
    const at::Tensor& req_pool_indices,
    at::Tensor req_to_token,
    const at::Tensor& start_offset,
    const at::Tensor& end_offset,
    const at::Tensor& out_cache_loc,
    int64_t pool_len);

at::Tensor build_draft_decode_metadata_cpu(
    const at::Tensor& req_to_token,
    const at::Tensor& req_pool_indices,
    const at::Tensor& seq_lens,
    int64_t topk,
    int64_t num_steps,
    int64_t pool_len);

void fill_bonus_tokens_cpu(
    const at::Tensor& accept_tokens, const at::Tensor& accept_lens, at::Tensor bonus_tokens, int64_t accept_stride);

void fill_accept_out_cache_loc_cpu(
    const at::Tensor& accept_index, const at::Tensor& out_cache_loc, at::Tensor accept_out_cache_loc);

void assign_draft_cache_locs_contiguous_cpu(
    const at::Tensor& req_pool_indices,
    const at::Tensor& req_to_token,
    const at::Tensor& seq_lens,
    at::Tensor out_cache_loc,
    int64_t pool_len,
    int64_t topk,
    int64_t num_steps);

void assign_extend_cache_locs_cpu(
    const at::Tensor& req_pool_indices,
    const at::Tensor& req_to_token,
    const at::Tensor& start_offset,
    const at::Tensor& end_offset,
    at::Tensor out_cache_loc,
    int64_t pool_len);

void reconstruct_indices_from_tree_mask_cpu(
    const at::Tensor& tree_mask,
    const at::Tensor& verified_seq_len,
    at::Tensor positions,
    at::Tensor retrive_index,
    at::Tensor retrive_next_token,
    at::Tensor retrive_next_sibling,
    int64_t batch_size,
    int64_t draft_token_num);

void rotate_input_ids_cpu(
    at::Tensor input_ids,
    const at::Tensor& extend_start_loc,
    const at::Tensor& extend_seq_lens,
    const at::Tensor& topk_index,
    const std::optional<at::Tensor>& select_index_opt);

// topk
std::tuple<at::Tensor, at::Tensor> topk_sigmoid_cpu(
    at::Tensor& hidden_states,
    at::Tensor& gating_output,
    int64_t topk,
    bool renormalize,
    const std::optional<at::Tensor>& correction_bias);
std::tuple<at::Tensor, at::Tensor> topk_softmax_cpu(
    at::Tensor& hidden_states,
    at::Tensor& gating_output,
    int64_t topk,
    bool renormalize,
    const std::optional<at::Tensor>& correction_bias);
std::tuple<at::Tensor, at::Tensor> fused_moe_router_cpu(
    double moe_softcapping,
    at::Tensor& hidden_states,
    at::Tensor& gating_output,
    int64_t topk,
    bool renormalize,
    const std::optional<at::Tensor>& correction_bias);

std::tuple<at::Tensor, at::Tensor> grouped_topk_cpu(
    at::Tensor& hidden_states,
    at::Tensor& gating_output,
    int64_t topk,
    bool renormalize,
    int64_t num_expert_group,
    int64_t topk_group,
    int64_t num_fused_shared_experts,
    std::optional<double> routed_scaling_factor,
    std::optional<at::Tensor> num_token_non_padded);

std::tuple<at::Tensor, at::Tensor> biased_grouped_topk_cpu(
    at::Tensor& hidden_states,
    at::Tensor& gating_output,
    at::Tensor& correction_bias,
    int64_t topk,
    bool renormalize,
    int64_t num_expert_group,
    int64_t topk_group,
    int64_t num_fused_shared_experts,
    std::optional<double> routed_scaling_factor,
    std::optional<at::Tensor> num_token_non_padded,
    double shared_expert_weight);

std::tuple<at::Tensor, at::Tensor> topk_sqrtsoftplus_cpu(
    const at::Tensor& hidden_states,
    const at::Tensor& gating_output,
    int64_t topk,
    bool renormalize,
    const std::optional<at::Tensor>& correction_bias);

// attention
void decode_attention_cpu(
    at::Tensor& query,
    at::Tensor& k_cache,
    at::Tensor& v_cache,
    double k_cache_scale,
    double v_cache_scale,
    at::Tensor& output,
    const std::optional<at::Tensor>& key,
    const std::optional<at::Tensor>& value,
    at::Tensor& loc,
    at::Tensor& attn_logits,
    at::Tensor& req_to_token,
    at::Tensor& req_pool_indices,
    at::Tensor& seq_lens,
    double sm_scale,
    double logit_cap,
    bool is_cross_attn,
    int64_t slidling_window_size,
    std::optional<at::Tensor> encoder_lens,
    std::optional<at::Tensor> sinks);

void extend_attention_cpu(
    at::Tensor& q_extend,
    const std::optional<at::Tensor>& k_extend,
    const std::optional<at::Tensor>& v_extend,
    at::Tensor& o_extend,
    at::Tensor& k_buffer,
    at::Tensor& v_buffer,
    double k_buf_scale,
    double v_buf_scale,
    at::Tensor& req_to_token,
    at::Tensor& req_pool_indices,
    at::Tensor& seq_lens,
    at::Tensor& extend_seq_lens,
    at::Tensor& extend_start_loc,
    int64_t max_len_extend,
    double sm_scale,
    double logit_cap,
    bool is_cross_attn,
    int64_t sliding_window_size,
    std::optional<at::Tensor> encoder_lens,
    std::optional<at::Tensor> sinks,
    std::optional<at::Tensor> tree_mask,
    bool is_causal = true);

// flash attention (Tri Dao FA2/FA3 compatible signature)
at::Tensor flash_attn_varlen_func(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& cu_seqlens_q,
    const at::Tensor& cu_seqlens_k,
    const std::optional<int64_t>& max_seqlen_q,
    const std::optional<int64_t>& max_seqlen_k,
    const std::optional<at::Tensor>& seqused_q,
    const std::optional<at::Tensor>& seqused_k,
    const std::optional<at::Tensor>& page_table,
    const std::optional<double>& softmax_scale,
    bool causal,
    const std::optional<at::Tensor>& qv,
    const std::optional<at::Tensor>& q_descale,
    const std::optional<at::Tensor>& k_descale,
    const std::optional<at::Tensor>& v_descale,
    const std::optional<at::IntArrayRef>& window_size,
    int64_t attention_chunk,
    double softcap,
    int64_t num_splits,
    const std::optional<bool>& pack_gqa,
    bool only_qv,
    int64_t sm_margin,
    bool return_softmax_lse,
    const std::optional<at::Tensor>& sinks,
    const std::optional<at::Tensor>& out);

// flash mla
std::tuple<at::Tensor, at::Tensor, at::Tensor> flash_mla_sparse_fwd_cpu(
    const at::Tensor& q,
    const at::Tensor& kv,
    const at::Tensor& indices,
    double sm_scale,
    int64_t d_v,
    const std::optional<at::Tensor>& attn_sink,
    const std::optional<at::Tensor>& topk_length);

at::Tensor dequantize_k_cache_paged_dsa_cpu(
    const at::Tensor& quant_k_cache, const at::Tensor& page_table_1_flattened, int64_t group_size);

// linear attention
at::Tensor chunk_gated_delta_rule_cpu(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& g,
    const at::Tensor& beta,
    const at::Tensor& initial_state,
    bool output_final_state,
    const at::Tensor& cu_seqlens,
    bool head_first,
    bool use_qk_l2norm_in_kernel,
    const at::Tensor& initial_state_indices,
    double eps = 1e-6,
    const std::optional<at::Tensor>& out = std::nullopt,
    const std::optional<at::Tensor>& A_log = std::nullopt,
    const std::optional<at::Tensor>& dt_bias = std::nullopt,
    bool beta_is_raw = false);

at::Tensor selective_state_update_cpu(
    at::Tensor& state,
    const at::Tensor& x,
    const at::Tensor& dt,
    const at::Tensor& A,
    const at::Tensor& B,
    const at::Tensor& C,
    const std::optional<at::Tensor>& D,
    const std::optional<at::Tensor>& z,
    const std::optional<at::Tensor>& dt_bias,
    bool dt_softplus,
    const std::optional<at::Tensor>& state_batch_indices,
    int64_t pad_slot_id,
    bool disable_state_update,
    const std::optional<at::Tensor>& out);

std::tuple<at::Tensor, at::Tensor> mamba_chunk_scan_combined_cpu(
    const at::Tensor& x,
    const at::Tensor& dt,
    const at::Tensor& A,
    const at::Tensor& B,
    const at::Tensor& C,
    int64_t chunk_size,
    const std::optional<at::Tensor>& D,
    const std::optional<at::Tensor>& z,
    const std::optional<at::Tensor>& dt_bias,
    const std::optional<at::Tensor>& initial_states,
    bool dt_softplus,
    double dt_min,
    double dt_max,
    const std::optional<at::ScalarType>& state_dtype,
    const std::optional<at::Tensor>& out);

std::tuple<at::Tensor, at::Tensor, at::Tensor> mamba_chunk_scan_combined_varlen_cpu(
    const at::Tensor& x,
    const at::Tensor& dt,
    const at::Tensor& A,
    const at::Tensor& B,
    const at::Tensor& C,
    int64_t chunk_size,
    const std::optional<at::Tensor>& D,
    const std::optional<at::Tensor>& z,
    const std::optional<at::Tensor>& dt_bias,
    const std::optional<at::Tensor>& initial_states,
    const at::Tensor& cu_seqlens,
    const std::optional<at::Tensor>& state_seq_idx,
    const std::optional<at::Tensor>& state_pos,
    bool dt_softplus,
    double dt_min,
    double dt_max,
    const std::optional<at::ScalarType>& state_dtype,
    const std::optional<at::Tensor>& out);

at::Tensor chunk_kda_cpu(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& g,
    const at::Tensor& beta,
    const std::optional<double>& scale,
    at::Tensor& initial_state,
    const at::Tensor& initial_state_indices,
    const at::Tensor& cu_seqlens,
    bool use_qk_l2norm_in_kernel,
    const std::optional<at::Tensor>& A_log,
    const std::optional<at::Tensor>& dt_bias,
    const std::optional<double>& lower_bound,
    bool beta_is_raw,
    const std::optional<at::Tensor>& track_state,
    const std::optional<at::Tensor>& track_chunk_idx,
    double eps = 1e-6,
    const std::optional<at::Tensor>& out = std::nullopt);

// weight prepack
at::Tensor convert_weight_packed(at::Tensor& weight);

// unified weight+scale prepack for mxfp4 (w4a16 / w4a8_int8)
std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>>
convert_mxfp4_weight_packed(at::Tensor& weight, at::Tensor& scale, int64_t quant_method);

// quant
std::tuple<at::Tensor, at::Tensor> per_token_quant_int8_cpu(at::Tensor& A);
std::tuple<at::Tensor, at::Tensor>
sgl_per_token_group_quant_8bit_cpu(const at::Tensor& input, int64_t group_size, double eps);
std::tuple<at::Tensor, at::Tensor> sgl_per_token_quant_fp8_cpu(const at::Tensor& input);
std::tuple<at::Tensor, at::Tensor>
sgl_per_tensor_quant_fp8_cpu(const at::Tensor& input, const std::optional<at::Tensor>& scale);
std::tuple<at::Tensor, at::Tensor> mxfp8_group_quantize_cpu(const at::Tensor& input);

// igemm
at::Tensor int8_scaled_mm_cpu(
    at::Tensor& mat1,
    at::Tensor& mat2,
    at::Tensor& scales1,
    at::Tensor& scales2,
    const std::optional<at::Tensor>& bias,
    at::ScalarType out_dtype,
    bool is_vnni);

// fp8 gemm
at::Tensor fp8_scaled_mm_cpu(
    at::Tensor& mat1,
    at::Tensor& mat2,
    at::Tensor& scales2,
    std::vector<int64_t> block_size,
    const std::optional<at::Tensor>& bias,
    at::ScalarType out_dtype,
    bool is_vnni,
    const std::optional<at::Tensor>& input_scale);

at::Tensor fp8_per_tensor_scaled_mm_cpu(
    at::Tensor& mat1,
    at::Tensor& mat2,
    at::Tensor& scales2,
    const std::optional<at::Tensor>& bias,
    at::ScalarType out_dtype,
    bool is_vnni);

// mxfp4 gemm
at::Tensor mxfp4_scaled_mm_cpu(
    at::Tensor& mat1, at::Tensor& mat2, at::Tensor& scales2, const std::optional<at::Tensor>& bias, bool is_vnni);

at::Tensor mxfp4_w4a8_scaled_mm_cpu(
    at::Tensor& mat1,
    at::Tensor& mat2,
    at::Tensor& scales2,
    at::Tensor& shifts2,
    const std::optional<at::Tensor>& bias);

// quant + igemm
at::Tensor int8_scaled_mm_with_quant(
    at::Tensor& mat1,
    at::Tensor& mat2,
    at::Tensor& scales2,
    const std::optional<at::Tensor>& bias,
    at::ScalarType out_dtype,
    bool is_vnni);

#if !defined(SGLANG_CPU_ARM64_SKIP_X86_ONLY_OPS)
// int4 gemm
at::Tensor int4_scaled_mm_cpu(
    at::Tensor& x, at::Tensor& w, at::Tensor& w_zeros, at::Tensor& w_scales, std::optional<at::Tensor> bias);

// weight prepack for int4 weights
std::tuple<at::Tensor, at::Tensor, at::Tensor> convert_weight_packed_scale_zp(
    at::Tensor qweight,  // awq: (*, K, N / 8)  ||  gptq: (*, K / 8, N) , int32
    at::Tensor qzeros,   // awq: (*, K / group_size, N / 8) ||  gptq: (*, K / group_size, N / 8) , int32
    at::Tensor scales,   // awq: (*, K / group_size, N) ||  gptq: (*, K / group_size, N) , bfloat16
    int64_t quant_method_4bit,
    bool is_symmetric);

std::tuple<at::Tensor, at::Tensor> per_token_quant_fp8_cpu(at::Tensor& input);
#endif

// gemm
at::Tensor weight_packed_linear(
    at::Tensor& mat1,
    at::Tensor& mat2,
    const std::optional<at::Tensor>& bias,
    bool is_vnni,
    std::optional<at::ScalarType> out_dtype);

at::Tensor linear_bf16_fp32_cpu(at::Tensor& mat1, at::Tensor& mat2, const std::optional<at::Tensor>& bias);

// gemm fusion
at::Tensor fused_linear_sigmoid_mul(
    at::Tensor& mat1,
    at::Tensor& mat2,
    const std::optional<at::Tensor>& bias,
    bool is_vnni,
    const at::Tensor& post_mul_mat);

// bmm
void bmm_cpu(at::Tensor& out, at::Tensor& mat1, at::Tensor& mat2, bool is_vnni, const std::optional<at::Tensor>& scale);

// fused moe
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

#if !defined(SGLANG_CPU_ARM64_SKIP_X86_ONLY_OPS)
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
    bool is_vnni,
    const std::optional<double>& limit);

// weight absorption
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

// mamba causal conv1d
at::Tensor causal_conv1d_weight_pack(const at::Tensor& weight);

at::Tensor causal_conv1d_fwd_cpu(
    const at::Tensor& x,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& conv_states,
    const std::optional<at::Tensor>& query_start_loc,
    const std::optional<at::Tensor>& cache_indices,
    const std::optional<at::Tensor>& has_initial_state,
    bool silu_activation,
    int64_t pad_slot_id,
    bool is_vnni);

at::Tensor causal_conv1d_update_cpu(
    const at::Tensor& x,
    const at::Tensor& conv_states,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    bool silu_activation,
    const std::optional<at::Tensor>& cache_seqlens,
    const std::optional<at::Tensor>& conv_state_indices,
    int64_t pad_slot_id,
    bool is_vnni,
    const std::optional<at::Tensor>& intermediate_conv_window,
    const std::optional<at::Tensor>& intermediate_state_indices,
    const std::optional<at::Tensor>& retrieve_next_token,
    const std::optional<at::Tensor>& retrieve_next_sibling,
    const std::optional<at::Tensor>& retrieve_parent_token);
#endif

// conv3d fast path for patch embedding
at::Tensor conv3d_embed_weight_pack(const at::Tensor& weight);

at::Tensor conv3d_embed_cpu(const at::Tensor& input, const at::Tensor& weight, const at::Tensor& bias, bool is_vnni);

// conv1d
at::Tensor conv1d_weight_pack(const at::Tensor& weight);

at::Tensor conv1d_cpu(
    const at::Tensor& input,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    int64_t stride,
    int64_t padding,
    bool is_vnni);

// shared memory init
void initialize(int64_t size, int64_t rank);

// group shared memory init
int64_t shm_group_initialize(const std::string& group_name, int64_t group_size, int64_t group_rank);

// shared memory all_reduce
void shm_allreduce(at::Tensor& data, int64_t op, int64_t handle = -1);

// shared memory all_gather
at::Tensor shm_allgather(at::Tensor& data, int64_t dim, int64_t handle = -1);

// group shared memory all_to_all
void shm_alltoall(at::Tensor& output_tensor, at::Tensor& data, int64_t handle);

// shared memory all_gather_into_tensor
void shm_allgather_into_tensor(at::Tensor& output_tensor, at::Tensor& data, int64_t handle = -1);

// shared memory reduce_scatter_tensor
void shm_reduce_scatter_tensor(at::Tensor& output_tensor, at::Tensor& data, int64_t op, int64_t handle = -1);

// pack qkv
at::Tensor pack_qkv_destination_major_cpu(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, int64_t world_size, at::Tensor& out);

// rope
void rotary_embedding_cpu(
    at::Tensor& positions,
    at::Tensor& query,
    at::Tensor& key,
    int64_t head_size,
    at::Tensor& cos_sin_cache,
    bool is_neox);
void apply_rotary_pos_emb_cpu(
    at::Tensor& query, at::Tensor& key, at::Tensor& cos, at::Tensor& sin, int64_t unsqueeze_dim);
void apply_rotary_emb_cpu(
    at::Tensor& query,
    std::optional<at::Tensor> key,
    const at::Tensor& freqs_cis,
    const at::Tensor& positions,
    const bool inverse);

// multidimensional rope
void apply_multidimensional_rope_cpu(at::Tensor& query, at::Tensor& key, at::Tensor& cos, at::Tensor& sin);

// mrope
void multimodal_rotary_embedding_cpu(
    at::Tensor& positions,
    at::Tensor& query,
    at::Tensor& key,
    int64_t head_size,
    at::Tensor& cos_sin_cache,
    const std::optional<std::vector<int64_t>>& mrope_section,
    bool mrope_interleaved,
    bool is_neox);

// CPU and memory binding
std::string init_cpu_threads_env(const std::string& cpu_ids);

// murmur_hash32
at::Tensor murmur_hash32_cpu(const at::Tensor& seed, const at::Tensor& positions, const at::Tensor& col_indices);
// fused_sigmoid_gating_delta_rule_update
at::Tensor fused_sigmoid_gating_delta_rule_update_cpu(
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& a,
    const at::Tensor& b,
    at::Tensor& initial_state_source,
    const at::Tensor& initial_state_indices,
    const at::Tensor& cu_seqlens,
    bool use_qk_l2norm_in_kernel,
    double softplus_beta,
    double softplus_threshold,
    bool is_kda,
    std::optional<double> lower_bound,
    bool disable_state_update,
    const std::optional<at::Tensor>& intermediate_states_buffer,
    const std::optional<at::Tensor>& intermediate_state_indices,
    std::optional<int64_t> cache_steps,
    const std::optional<at::Tensor>& retrieve_parent_token,
    bool cache_ring,
    const std::optional<at::Tensor>& replayssm_rawv,
    const std::optional<at::Tensor>& replayssm_rawk,
    const std::optional<at::Tensor>& replayssm_g,
    const std::optional<at::Tensor>& replayssm_beta,
    const std::optional<at::Tensor>& ring_indices);
// fused_gdn_gating
std::tuple<at::Tensor, at::Tensor>
fused_gdn_gating_cpu(const at::Tensor& A_log, const at::Tensor& a, const at::Tensor& b, const at::Tensor& dt_bias);

// fused_qkvzba_split_reshape_cat_cpu
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> fused_qkvzba_split_reshape_cat_cpu(
    const at::Tensor& mixed_qkvz,
    const at::Tensor& mixed_ba,
    int64_t num_heads_qk,
    int64_t num_heads_v,
    int64_t head_qk,
    int64_t head_v);

// fused_qkvzba_split_reshape_cat_cpu_contiguous
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> fused_qkvzba_split_reshape_cat_contiguous_cpu(
    const at::Tensor& mixed_qkvz,
    const at::Tensor& mixed_ba,
    int64_t num_heads_qk,
    int64_t num_heads_v,
    int64_t head_qk,
    int64_t head_v);

// fused_input_proj_cpu
std::tuple<at::Tensor, at::Tensor>
fused_input_proj_cpu(at::Tensor& hidden_states, at::Tensor& qkvz_weight, at::Tensor& ba_weight, bool is_vnni);

std::tuple<at::Tensor, at::Tensor>
gemma4_fused_routing_cpu(const at::Tensor& gating_output, const at::Tensor& per_expert_scale, int64_t topk);

std::tuple<at::Tensor, at::Tensor> gemma_routing_post_topk_cpu(
    const at::Tensor& topk_logits, const at::Tensor& topk_ids, const at::Tensor& per_expert_scale);

void gemma_qkv_rmsnorm_cpu(
    at::Tensor q,
    const std::optional<at::Tensor>& k,
    const std::optional<at::Tensor>& v,
    const at::Tensor& q_weight,
    const std::optional<at::Tensor>& k_weight,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    double eps);

at::Tensor gemma_rmsnorm_residual_scalar_cpu(
    const at::Tensor& input,
    const at::Tensor& weight,
    const at::Tensor& residual,
    const at::Tensor& scalar,
    double eps);

at::Tensor gemma_dual_rmsnorm_residual_scalar_cpu(
    const at::Tensor& x1,
    const at::Tensor& weight1,
    const at::Tensor& x2,
    const at::Tensor& weight2,
    const at::Tensor& weight3,
    const at::Tensor& residual,
    const at::Tensor& scalar,
    double eps1,
    double eps2,
    double eps3);

// image preprocessor
std::tuple<at::Tensor, at::Tensor> image_preprocess_cpu(
    at::TensorList images,
    bool do_convert_rgb,
    bool do_resize,
    int64_t shortest_edge,
    int64_t longest_edge,
    const std::string& interpolation,
    bool do_rescale,
    double rescale_factor,
    bool do_normalize,
    c10::ArrayRef<double> image_mean,
    c10::ArrayRef<double> image_std,
    int64_t patch_size,
    int64_t temporal_patch_size,
    int64_t merge_size,
    bool disable_grouping,
    at::ScalarType out_dtype);

// kvcache
void store_cache_cpu(
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    const at::Tensor& indices,
    std::optional<int64_t> row_dim);

void copy_all_layer_kv_cache_cpu(
    const at::Tensor& data_ptrs, const at::Tensor& strides, const at::Tensor& tgt_loc, const at::Tensor& src_loc);
void store_fp4_index_k_cpu(const at::Tensor& input, at::Tensor& cache, const at::Tensor& loc, int64_t page_size);
at::Tensor gather_dequant_fp4_index_k_cpu(const at::Tensor& cache, const at::Tensor& slots, int64_t page_size);
void store_paged_kv_cpu(
    const at::Tensor& input,
    at::Tensor& cache,
    const at::Tensor& indices,
    int64_t page_size,
    int64_t layout,
    const std::optional<at::Tensor>& freqs_cis);
void rmsnorm_rope_store_kv_cpu(
    const at::Tensor& kv,
    const at::Tensor& kv_weight,
    double eps,
    const at::Tensor& freqs_cis,
    const at::Tensor& positions,
    const at::Tensor& out_loc,
    at::Tensor& cache,
    int64_t page_size,
    int64_t layout,
    const std::optional<at::Tensor>& q);
at::Tensor rope_fake_quant_fp4_cpu(
    const at::Tensor& input,
    const at::Tensor& freqs_cis,
    int64_t rope_dim,
    bool compressed_kv,
    const std::optional<at::Tensor>& positions);

#if !defined(SGLANG_CPU_ARM64_SKIP_X86_ONLY_OPS)
std::tuple<at::Tensor, at::Tensor>
fp8_linear_prepack_cpu(at::Tensor& weight, const at::Tensor& scales, std::vector<int64_t> block_size, bool weight_only);
#endif

// [NOTE] When registering kernels, we should accurately describe the in-place information.
// Taking fused_add_rmsnorm_cpu as an example, add `Tensor(a!)` modifier to all tensors that
// will be modified in-place to avoid incorrect fusing and execution order on graph mode.
TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
  // activation
  m.def("silu_and_mul_cpu(Tensor input) -> Tensor");
  m.impl("silu_and_mul_cpu", torch::kCPU, &silu_and_mul_cpu);
  m.def("silu_and_mul_clamp_cpu(Tensor input, Tensor(a!) output, float swiglu_limit) -> ()");
  m.impl("silu_and_mul_clamp_cpu", torch::kCPU, &silu_and_mul_clamp_cpu);
  m.def("gelu_tanh_and_mul_cpu(Tensor input) -> Tensor");
  m.impl("gelu_tanh_and_mul_cpu", torch::kCPU, &gelu_tanh_and_mul_cpu);
  m.def("gelu_and_mul_cpu(Tensor input) -> Tensor");
  m.impl("gelu_and_mul_cpu", torch::kCPU, &gelu_and_mul_cpu);
  m.def("fused_sigmoid_mul_cpu(Tensor(a!) input, Tensor gate) -> ()");
  m.impl("fused_sigmoid_mul_cpu", torch::kCPU, &fused_sigmoid_mul_cpu);

#if !defined(SGLANG_CPU_ARM64_SKIP_X86_ONLY_OPS)
  m.def(
      "fp8_linear_prepack_cpu(Tensor weight, Tensor scales, int[] block_size, bool weight_only=False) -> (Tensor, "
      "Tensor)");
  m.impl("fp8_linear_prepack_cpu", torch::kCPU, &fp8_linear_prepack_cpu);
#endif

  // norm
  m.def("rmsnorm_cpu(Tensor input, Tensor weight, float eps) -> Tensor");
  m.impl("rmsnorm_cpu", torch::kCPU, &rmsnorm_cpu);
  m.def("gemma_rmsnorm_cpu(Tensor input, Tensor weight, float eps) -> Tensor");
  m.impl("gemma_rmsnorm_cpu", torch::kCPU, &gemma_rmsnorm_cpu);
  m.def("gemma3_rmsnorm_cpu(Tensor input, Tensor weight, float eps) -> Tensor");
  m.impl("gemma3_rmsnorm_cpu", torch::kCPU, &gemma3_rmsnorm_cpu);
  m.def("gemma4_rmsnorm_cpu(Tensor input, Tensor weight, float eps, float scale_shift, bool with_scale) -> Tensor");
  m.impl("gemma4_rmsnorm_cpu", torch::kCPU, &gemma4_rmsnorm_cpu);
  m.def("layernorm_cpu(Tensor input, Tensor weight, Tensor? bias, float eps) -> Tensor");
  m.impl("layernorm_cpu", torch::kCPU, &layernorm_cpu);

  // mhc
  m.def(
      "mhc_pre_cpu(Tensor residual, Tensor fn, Tensor hc_scale, Tensor hc_base, "
      "float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult_value, "
      "int sinkhorn_repeat, Tensor? norm_weight=None, float? norm_eps=None, "
      "bool eps_outside_sqrt=False, int n_splits_pre=32) -> (Tensor, Tensor, Tensor)");
  m.impl("mhc_pre_cpu", torch::kCPU, &mhc_pre_cpu);
  m.def("mhc_post_cpu(Tensor x, Tensor residual, Tensor post_layer_mix, Tensor comb_res_mix) -> Tensor");
  m.impl("mhc_post_cpu", torch::kCPU, &mhc_post_cpu);
  m.def(
      "mhc_fused_post_pre_cpu(Tensor x, Tensor residual, Tensor post_layer_mix, Tensor comb_res_mix, "
      "Tensor fn, Tensor hc_scale, Tensor hc_base, "
      "float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult_value, "
      "int sinkhorn_repeat, Tensor? norm_weight=None, float? norm_eps=None, "
      "bool eps_outside_sqrt=False) -> (Tensor, Tensor, Tensor, Tensor)");
  m.impl("mhc_fused_post_pre_cpu", torch::kCPU, &mhc_fused_post_pre_cpu);
  m.def(
      "hc_split_sinkhorn_cpu(Tensor mixes, Tensor hc_scale, Tensor hc_base, "
      "int sinkhorn_iters, float eps) -> (Tensor, Tensor, Tensor)");
  m.impl("hc_split_sinkhorn_cpu", torch::kCPU, &hc_split_sinkhorn_cpu);
  m.def(
      "hc_mix_stats_sinkhorn_cpu(Tensor x_flat, Tensor fn, Tensor hc_scale, Tensor hc_base, "
      "int sinkhorn_iters, float rms_eps, float hc_eps) -> (Tensor, Tensor, Tensor)");
  m.impl("hc_mix_stats_sinkhorn_cpu", torch::kCPU, &hc_mix_stats_sinkhorn_cpu);
  m.def("hc_combine_cpu(Tensor x_flat, Tensor pre) -> Tensor");
  m.impl("hc_combine_cpu", torch::kCPU, &hc_combine_cpu);
  m.def("l2norm_cpu(Tensor input, float eps) -> Tensor");
  m.impl("l2norm_cpu", torch::kCPU, &l2norm_cpu);
  m.def(
      "fused_rmsnorm_gated_cpu(Tensor input, Tensor weight, Tensor gate, float eps, str activation=\"silu\") -> "
      "Tensor");
  m.impl("fused_rmsnorm_gated_cpu", torch::kCPU, &fused_rmsnorm_gated_cpu);
  m.def("mamba_gated_rmsnorm_cpu(Tensor input, Tensor gate, Tensor weight, int group_size, float eps) -> Tensor");
  m.impl("mamba_gated_rmsnorm_cpu", torch::kCPU, &mamba_gated_rmsnorm_cpu);
  m.def("fused_add_rmsnorm_cpu(Tensor(a!) input, Tensor(a!) residual, Tensor weight, float eps) -> ()");
  m.impl("fused_add_rmsnorm_cpu", torch::kCPU, &fused_add_rmsnorm_cpu);
  m.def("gemma_fused_add_rmsnorm_cpu(Tensor(a!) input, Tensor(a!) residual, Tensor weight, float eps) -> ()");
  m.impl("gemma_fused_add_rmsnorm_cpu", torch::kCPU, &gemma_fused_add_rmsnorm_cpu);
  m.def(
      "fused_dual_residual_rmsnorm_cpu(Tensor x, Tensor residual, Tensor w1, Tensor w2, float eps) -> "
      "(Tensor, Tensor)");
  m.impl("fused_dual_residual_rmsnorm_cpu", torch::kCPU, &fused_dual_residual_rmsnorm_cpu);
  m.def(
      "fused_add_layernorm_cpu(Tensor input, Tensor residual, Tensor weight, Tensor? bias, float eps) -> "
      "Tensor");
  m.impl("fused_add_layernorm_cpu", torch::kCPU, &fused_add_layernorm_cpu);
  m.def("fused_qk_norm_cpu(Tensor(a!) q, Tensor(b!) k, Tensor q_weight, Tensor k_weight, float eps) -> ()");
  m.impl("fused_qk_norm_cpu", torch::kCPU, &fused_qk_norm_cpu);
  m.def(
      "fused_qk_norm_rope_cpu(Tensor(a!) q, Tensor(b!) k, Tensor q_weight, Tensor k_weight, float eps, "
      "bool is_neox, Tensor position_ids, Tensor cos_sin_cache, int rotary_dim) -> ()");
  m.impl("fused_qk_norm_rope_cpu", torch::kCPU, &fused_qk_norm_rope_cpu);
  m.def(
      "fused_qk_rmsnorm_cpu(Tensor q, Tensor k, Tensor q_weight, Tensor k_weight, float eps) -> "
      "(Tensor, Tensor)");
  m.impl("fused_qk_rmsnorm_cpu", torch::kCPU, &fused_qk_rmsnorm_cpu);
  m.def("fused_qk_rmsnorm_sumsq_cpu(Tensor q, Tensor k) -> Tensor");
  m.impl("fused_qk_rmsnorm_sumsq_cpu", torch::kCPU, &fused_qk_rmsnorm_sumsq_cpu);
  m.def(
      "fused_qk_rmsnorm_apply_from_stats_cpu(Tensor q, Tensor k, Tensor q_weight, Tensor k_weight, Tensor sum_sq, int "
      "tp_world_size, float eps) -> (Tensor, Tensor)");
  m.impl("fused_qk_rmsnorm_apply_from_stats_cpu", torch::kCPU, &fused_qk_rmsnorm_apply_from_stats_cpu);
  m.def(
      "fused_qk_gemma_rmsnorm_cpu(Tensor q, Tensor k, Tensor q_weight, Tensor k_weight, float eps, int head_dim) -> "
      "(Tensor, Tensor)");
  m.impl("fused_qk_gemma_rmsnorm_cpu", torch::kCPU, &fused_qk_gemma_rmsnorm_cpu);
  m.def(
      "fused_qk_gemma_rmsnorm_with_gate_cpu(Tensor q_gate, Tensor k, Tensor q_weight, Tensor k_weight, float eps, int "
      "head_dim, int num_head) -> "
      "(Tensor, Tensor, Tensor)");
  m.impl("fused_qk_gemma_rmsnorm_with_gate_cpu", torch::kCPU, &fused_qk_gemma_rmsnorm_with_gate_cpu);
  m.def("fused_scale_shift_cpu(Tensor input, Tensor scale, Tensor shift, float scale_constant) -> Tensor");
  m.impl("fused_scale_shift_cpu", torch::kCPU, &fused_scale_shift_cpu);
  m.def(
      "fused_norm_scale_shift_cpu("
      "Tensor input, "
      "Tensor? weight, "
      "Tensor? bias, "
      "Tensor scale, "
      "Tensor shift, "
      "str norm_type, "
      "float eps"
      ") -> Tensor");

  m.impl("fused_norm_scale_shift_cpu", torch::kCPU, &fused_norm_scale_shift_cpu);
  m.def(
      "fused_scale_residual_norm_scale_shift_cpu("
      "Tensor residual, "
      "Tensor input, "
      "Tensor? gate, "
      "Tensor? weight, "
      "Tensor? bias, "
      "Tensor scale, "
      "Tensor shift, "
      "str norm_type, "
      "float eps"
      ") -> (Tensor, Tensor)");

  m.impl("fused_scale_residual_norm_scale_shift_cpu", torch::kCPU, &fused_scale_residual_norm_scale_shift_cpu);

  // speculative decoding
  m.def(
      "verify_tree_greedy_cpu(Tensor(a!) predicts, Tensor(a!) accept_index, "
      "Tensor(a!) accept_token_num, Tensor candidates, Tensor retrive_index, "
      "Tensor retrive_next_token, Tensor retrive_next_sibling, Tensor target_predict) -> ()");
  m.impl("verify_tree_greedy_cpu", torch::kCPU, &verify_tree_greedy_cpu);

  m.def(
      "build_tree_kernel_efficient_cpu(Tensor parent_list, Tensor selected_index, "
      "Tensor verified_seq_len, Tensor(a!) tree_mask, Tensor(a!) positions, "
      "Tensor(a!) retrive_index, Tensor(a!) retrive_next_token, "
      "Tensor(a!) retrive_next_sibling, int topk, int depth, "
      "int draft_token_num, int tree_mask_mode) -> ()");
  m.impl("build_tree_kernel_efficient_cpu", torch::kCPU, &build_tree_kernel_efficient_cpu);

  m.def(
      "assign_req_to_token_pool_cpu(Tensor req_pool_indices, Tensor(a!) req_to_token, "
      "Tensor start_offset, Tensor end_offset, Tensor out_cache_loc, "
      "int pool_len) -> ()");
  m.impl("assign_req_to_token_pool_cpu", torch::kCPU, &assign_req_to_token_pool_cpu);

  m.def(
      "build_draft_decode_metadata_cpu(Tensor req_to_token, Tensor req_pool_indices, "
      "Tensor seq_lens, int topk, int num_steps, int pool_len) -> Tensor");
  m.impl("build_draft_decode_metadata_cpu", torch::kCPU, &build_draft_decode_metadata_cpu);

  m.def(
      "fill_bonus_tokens_cpu(Tensor accept_tokens, Tensor accept_lens, "
      "Tensor(a!) bonus_tokens, int accept_stride) -> ()");
  m.impl("fill_bonus_tokens_cpu", torch::kCPU, &fill_bonus_tokens_cpu);

  m.def(
      "fill_accept_out_cache_loc_cpu(Tensor accept_index, Tensor out_cache_loc, "
      "Tensor(a!) accept_out_cache_loc) -> ()");
  m.impl("fill_accept_out_cache_loc_cpu", torch::kCPU, &fill_accept_out_cache_loc_cpu);

  m.def(
      "assign_draft_cache_locs_contiguous_cpu(Tensor req_pool_indices, Tensor req_to_token, "
      "Tensor seq_lens, Tensor(a!) out_cache_loc, int pool_len, int topk, int num_steps) -> ()");
  m.impl("assign_draft_cache_locs_contiguous_cpu", torch::kCPU, &assign_draft_cache_locs_contiguous_cpu);

  m.def(
      "assign_extend_cache_locs_cpu(Tensor req_pool_indices, Tensor req_to_token, "
      "Tensor start_offset, Tensor end_offset, Tensor(a!) out_cache_loc, int pool_len) -> ()");
  m.impl("assign_extend_cache_locs_cpu", torch::kCPU, &assign_extend_cache_locs_cpu);

  m.def(
      "rotate_input_ids_cpu(Tensor(a!) input_ids, Tensor extend_start_loc, "
      "Tensor extend_seq_lens, Tensor topk_index, Tensor? select_index=None) -> ()");
  m.impl("rotate_input_ids_cpu", torch::kCPU, &rotate_input_ids_cpu);

  m.def(
      "reconstruct_indices_from_tree_mask_cpu(Tensor tree_mask, Tensor verified_seq_len, "
      "Tensor(a!) positions, Tensor(a!) retrive_index, "
      "Tensor(a!) retrive_next_token, Tensor(a!) retrive_next_sibling, "
      "int batch_size, int draft_token_num) -> ()");
  m.impl("reconstruct_indices_from_tree_mask_cpu", torch::kCPU, &reconstruct_indices_from_tree_mask_cpu);

  // topk
  m.def(
      "topk_sigmoid_cpu(Tensor hidden_states, Tensor gating_output, int topk, bool renormalize, "
      "Tensor? correction_bias=None) -> (Tensor, Tensor)");
  m.impl("topk_sigmoid_cpu", torch::kCPU, &topk_sigmoid_cpu);
  m.def(
      "topk_softmax_cpu(Tensor hidden_states, Tensor gating_output, int topk, bool renormalize, "
      "Tensor? correction_bias=None) -> (Tensor, Tensor)");
  m.impl("topk_softmax_cpu", torch::kCPU, &topk_softmax_cpu);
  m.def(
      "fused_moe_router_cpu(float moe_softcapping, Tensor hidden_states, Tensor gating_output, int topk, bool "
      "renormalize, "
      "Tensor? correction_bias=None) -> (Tensor, Tensor)");
  m.impl("fused_moe_router_cpu", torch::kCPU, &fused_moe_router_cpu);
  m.def(
      "grouped_topk_cpu(Tensor hidden_states, Tensor gating_output, int topk, bool renormalize, int num_expert_group, "
      "int topk_group, int num_fused_shared_experts, float? routed_scaling_factor, Tensor? num_token_non_padded) -> "
      "(Tensor, Tensor)");
  m.impl("grouped_topk_cpu", torch::kCPU, &grouped_topk_cpu);

  // biased group topk
  m.def(
      "biased_grouped_topk_cpu(Tensor hidden_states, Tensor gating_output, Tensor correction_bias, int topk, bool "
      "renormalize, int num_expert_group, int topk_group, int num_fused_shared_experts, float? routed_scaling_factor, "
      "Tensor? num_token_non_padded, float shared_expert_weight=1.0) -> (Tensor, Tensor)");
  m.impl("biased_grouped_topk_cpu", torch::kCPU, &biased_grouped_topk_cpu);

  m.def(
      "topk_sqrtsoftplus_cpu(Tensor hidden_states, Tensor gating_output, int topk, bool renormalize, "
      "Tensor? correction_bias=None) -> (Tensor, Tensor)");
  m.impl("topk_sqrtsoftplus_cpu", torch::kCPU, &topk_sqrtsoftplus_cpu);

  // decode
  m.def(
      "decode_attention_cpu(Tensor query, Tensor k_cache, Tensor v_cahce, float k_cache_scale, float "
      "v_cache_scale, Tensor(a!) output, Tensor? key, Tensor? value, "
      "Tensor loc, Tensor attn_logits, Tensor req_to_token, Tensor req_pool_indices, Tensor seq_lens, float sm_scale, "
      "float logit_cap, bool is_cross_attn, int sliding_window_size, Tensor? encoder_lens, Tensor? sinks) -> ()");
  m.impl("decode_attention_cpu", torch::kCPU, &decode_attention_cpu);

  // extend
  m.def(
      "extend_attention_cpu(Tensor q_extend, Tensor? k_extend, Tensor? v_extend, Tensor(a!) o_extend, Tensor k_buffer, "
      "Tensor v_buffer, float k_buf_scale, float v_buf_scale, Tensor req_to_token, Tensor req_pool_indices, Tensor "
      "seq_lens, Tensor extend_seq_lens, Tensor "
      "extend_start_loc, int max_len_extend, float sm_scale, float logit_cap, bool is_cross_attn, int "
      "sliding_window_size, Tensor? "
      "encoder_lens, Tensor? sinks, Tensor? tree_mask=None, bool is_causal=True) -> ()");
  m.impl("extend_attention_cpu", torch::kCPU, &extend_attention_cpu);

  // flash attn (Tri Dao FA2/FA3 compatible signature)
  m.def(
      "flash_attn_varlen_func(Tensor q, Tensor k, Tensor v, Tensor cu_seqlens_q, Tensor cu_seqlens_k, "
      "int? max_seqlen_q=None, int? max_seqlen_k=None, Tensor? seqused_q=None, Tensor? seqused_k=None, "
      "Tensor? page_table=None, float? softmax_scale=None, bool causal=False, Tensor? qv=None, "
      "Tensor? q_descale=None, Tensor? k_descale=None, Tensor? v_descale=None, int[]? window_size=None, "
      "int attention_chunk=0, float softcap=0.0, int num_splits=1, bool? pack_gqa=None, bool only_qv=False, "
      "int sm_margin=0, bool return_softmax_lse=False, Tensor? sinks=None, Tensor(a!)? out=None) -> Tensor(a!)");
  m.impl("flash_attn_varlen_func", torch::kCPU, &flash_attn_varlen_func);

  // flash mla
  m.def(
      "flash_mla_sparse_fwd_cpu(Tensor q, Tensor kv, Tensor indices, float sm_scale, int d_v=512, "
      "Tensor? attn_sink=None, Tensor? topk_length=None) -> (Tensor, Tensor, Tensor)");
  m.impl("flash_mla_sparse_fwd_cpu", torch::kCPU, &flash_mla_sparse_fwd_cpu);

  m.def(
      "dequantize_k_cache_paged_dsa_cpu(Tensor quant_k_cache, Tensor page_table_1_flattened, "
      "int group_size=128) -> Tensor");
  m.impl("dequantize_k_cache_paged_dsa_cpu", torch::kCPU, &dequantize_k_cache_paged_dsa_cpu);

  // linear attn
  m.def(
      "chunk_gated_delta_rule_cpu(Tensor query, Tensor key, Tensor value, Tensor g, Tensor beta, "
      "Tensor(a!) initial_state, bool output_final_state, Tensor cu_seqlens, bool head_first, "
      "bool use_qk_l2norm_in_kernel, Tensor initial_state_indices, float eps=1e-6, "
      "Tensor(b!)? out=None, Tensor? A_log=None, Tensor? dt_bias=None, bool beta_is_raw=False) -> Tensor");
  m.impl("chunk_gated_delta_rule_cpu", torch::kCPU, &chunk_gated_delta_rule_cpu);

  m.def(
      "selective_state_update_cpu(Tensor(a!) state, Tensor x, Tensor dt, Tensor A, Tensor B, Tensor C, "
      "Tensor? D, Tensor? z, Tensor? dt_bias, bool dt_softplus, Tensor? state_batch_indices, "
      "int pad_slot_id, bool disable_state_update, Tensor? out) -> Tensor");
  m.impl("selective_state_update_cpu", torch::kCPU, &selective_state_update_cpu);

  m.def(
      "mamba_chunk_scan_combined_cpu(Tensor x, Tensor dt, Tensor A, Tensor B, Tensor C, int chunk_size, "
      "Tensor? D, Tensor? z, Tensor? dt_bias, Tensor? initial_states, bool dt_softplus, float dt_min, "
      "float dt_max, ScalarType? state_dtype, Tensor? out) -> (Tensor, Tensor)");
  m.impl("mamba_chunk_scan_combined_cpu", torch::kCPU, &mamba_chunk_scan_combined_cpu);

  m.def(
      "mamba_chunk_scan_combined_varlen_cpu(Tensor x, Tensor dt, Tensor A, Tensor B, Tensor C, int chunk_size, "
      "Tensor? D, Tensor? z, Tensor? dt_bias, Tensor? initial_states, Tensor cu_seqlens, Tensor? state_seq_idx, "
      "Tensor? state_pos, bool dt_softplus, float dt_min, float dt_max, ScalarType? state_dtype, Tensor? out) "
      "-> (Tensor, Tensor, Tensor)");
  m.impl("mamba_chunk_scan_combined_varlen_cpu", torch::kCPU, &mamba_chunk_scan_combined_varlen_cpu);

  m.def(
      "chunk_kda_cpu(Tensor query, Tensor key, Tensor value, Tensor g, Tensor beta, "
      "float? scale, Tensor(a!) initial_state, Tensor initial_state_indices, "
      "Tensor cu_seqlens, bool use_qk_l2norm_in_kernel=False, "
      "Tensor? A_log=None, Tensor? dt_bias=None, float? lower_bound=None, "
      "bool beta_is_raw=False, Tensor(b!)? track_state=None, "
      "Tensor? track_chunk_idx=None, float eps=1e-6, Tensor(c!)? out=None) -> Tensor");
  m.impl("chunk_kda_cpu", torch::kCPU, &chunk_kda_cpu);

  // weight prepack
  m.def("convert_weight_packed(Tensor weight) -> Tensor");
  m.impl("convert_weight_packed", torch::kCPU, &convert_weight_packed);

  // unified weight+scale prepack for mxfp4 (w4a16 / w4a8_int8)
  m.def("convert_mxfp4_weight_packed(Tensor weight, Tensor scale, int quant_method) -> (Tensor, Tensor, Tensor?)");
  m.impl("convert_mxfp4_weight_packed", torch::kCPU, &convert_mxfp4_weight_packed);

  // quant
  m.def("per_token_quant_int8_cpu(Tensor A) -> (Tensor, Tensor)");
  m.impl("per_token_quant_int8_cpu", torch::kCPU, &per_token_quant_int8_cpu);
  m.def("sgl_per_token_group_quant_8bit_cpu(Tensor input, int group_size, float eps) -> (Tensor, Tensor)");
  m.impl("sgl_per_token_group_quant_8bit_cpu", torch::kCPU, &sgl_per_token_group_quant_8bit_cpu);
  m.def("sgl_per_token_quant_fp8_cpu(Tensor input) -> (Tensor, Tensor)");
  m.impl("sgl_per_token_quant_fp8_cpu", torch::kCPU, &sgl_per_token_quant_fp8_cpu);
  m.def("sgl_per_tensor_quant_fp8_cpu(Tensor input, Tensor? scale) -> (Tensor, Tensor)");
  m.impl("sgl_per_tensor_quant_fp8_cpu", torch::kCPU, &sgl_per_tensor_quant_fp8_cpu);
  m.def("mxfp8_group_quantize_cpu(Tensor input) -> (Tensor, Tensor)");
  m.impl("mxfp8_group_quantize_cpu", torch::kCPU, &mxfp8_group_quantize_cpu);

#if !defined(SGLANG_CPU_ARM64_SKIP_X86_ONLY_OPS)
  m.def("per_token_quant_fp8_cpu(Tensor input) -> (Tensor, Tensor)");
  m.impl("per_token_quant_fp8_cpu", torch::kCPU, &per_token_quant_fp8_cpu);
#endif

  // igemm
  m.def(
      "int8_scaled_mm_cpu(Tensor mat1, Tensor mat2, Tensor scales1, Tensor scales2, Tensor? bias, ScalarType "
      "out_dtype, bool is_vnni) -> Tensor");
  m.impl("int8_scaled_mm_cpu", torch::kCPU, &int8_scaled_mm_cpu);

  // fp8 gemm
  m.def(
      "fp8_scaled_mm_cpu(Tensor mat1, Tensor mat2, Tensor scales2, int[] block_size, Tensor? bias, ScalarType "
      "out_dtype, bool is_vnni, Tensor? input_scale=None) -> Tensor");
  m.impl("fp8_scaled_mm_cpu", torch::kCPU, &fp8_scaled_mm_cpu);
  m.def(
      "fp8_per_tensor_scaled_mm_cpu(Tensor mat1, Tensor mat2, Tensor scales2, Tensor? bias, ScalarType "
      "out_dtype, bool is_vnni) -> Tensor");
  m.impl("fp8_per_tensor_scaled_mm_cpu", torch::kCPU, &fp8_per_tensor_scaled_mm_cpu);

  // mxfp4 gemm
  m.def("mxfp4_scaled_mm_cpu(Tensor mat1, Tensor mat2, Tensor scales2, Tensor? bias, bool is_vnni) -> Tensor");
  m.impl("mxfp4_scaled_mm_cpu", torch::kCPU, &mxfp4_scaled_mm_cpu);
  m.def("mxfp4_w4a8_scaled_mm_cpu(Tensor mat1, Tensor mat2, Tensor scales2, Tensor shifts2, Tensor? bias) -> Tensor");
  m.impl("mxfp4_w4a8_scaled_mm_cpu", torch::kCPU, &mxfp4_w4a8_scaled_mm_cpu);

  // quant + igemm
  m.def(
      "int8_scaled_mm_with_quant(Tensor mat1, Tensor mat2, Tensor scales2, Tensor? bias, ScalarType out_dtype, bool "
      "is_vnni) -> Tensor");
  m.impl("int8_scaled_mm_with_quant", torch::kCPU, &int8_scaled_mm_with_quant);

#if !defined(SGLANG_CPU_ARM64_SKIP_X86_ONLY_OPS)
  // int4 gemm
  m.def("int4_scaled_mm_cpu(Tensor x, Tensor w, Tensor w_zeros, Tensor w_scales, Tensor? bias) -> Tensor");
  m.impl("int4_scaled_mm_cpu", torch::kCPU, &int4_scaled_mm_cpu);

  // weight prepack for int4 weights
  m.def(
      "convert_weight_packed_scale_zp(Tensor weight, Tensor qzeros, Tensor scales, int quant_method_4bit, "
      "bool is_symmetric=False) -> (Tensor, "
      "Tensor, Tensor)");
  m.impl("convert_weight_packed_scale_zp", torch::kCPU, &convert_weight_packed_scale_zp);
#endif

  // gemm
  m.def(
      "weight_packed_linear(Tensor mat1, Tensor mat2, Tensor? bias, bool is_vnni, ScalarType? out_dtype=None) -> "
      "Tensor");
  m.impl("weight_packed_linear", torch::kCPU, &weight_packed_linear);

  m.def("linear_bf16_fp32_cpu(Tensor mat1, Tensor mat2, Tensor? bias=None) -> Tensor");
  m.impl("linear_bf16_fp32_cpu", torch::kCPU, &linear_bf16_fp32_cpu);

  // gemm fusion
  m.def(
      "fused_linear_sigmoid_mul(Tensor mat1, Tensor mat2, Tensor? bias, bool is_vnni, Tensor post_mul_mat) -> Tensor");
  m.impl("fused_linear_sigmoid_mul", torch::kCPU, &fused_linear_sigmoid_mul);

  // bmm
  m.def("bmm_cpu(Tensor(a!) out, Tensor mat1, Tensor mat2, bool is_vnni, Tensor? scale) -> ()");
  m.impl("bmm_cpu", torch::kCPU, &bmm_cpu);

  // moe
  m.def(
      "fused_experts_cpu(Tensor hidden_states, Tensor w1, Tensor w2, Tensor topk_weights, Tensor topk_ids, bool "
      "inplace, int moe_comp_method, Tensor? w1_scale, Tensor? w2_scale, "
      "Tensor? w1_zero, Tensor? w2_zero, int[]? block_size, Tensor? w1_bias, Tensor? w2_bias, "
      "float? alpha, float? "
      "limit, bool is_vnni, str? activation=None) -> Tensor");
  m.impl("fused_experts_cpu", torch::kCPU, &fused_experts_cpu);

#if !defined(SGLANG_CPU_ARM64_SKIP_X86_ONLY_OPS)
  // weight absorption
  m.def(
      "qkv_proj_with_rope(Tensor hidden_states, Tensor q_a_proj_weight, Tensor q_b_proj_weight, Tensor "
      "kv_a_proj_weight, Tensor w_kc, Tensor q_a_layernorm_weight, Tensor kv_a_layernorm_weight, Tensor positions, "
      "Tensor cos_sin_cache, float eps, bool use_int8_w8a8, bool use_fp8_w8a16, Tensor? q_a_proj_scale, Tensor? "
      "q_b_proj_scale, Tensor? kv_a_proj_scale, Tensor? w_scale, "
      "bool is_vnni, int[]? block_size) -> (Tensor, Tensor, Tensor)");
  m.impl("qkv_proj_with_rope", torch::kCPU, &qkv_proj_with_rope);
  m.def(
      "qkv_proj_with_rope_fused_weight(Tensor hidden_states, Tensor qkv_a_proj_weight, Tensor q_b_proj_weight, "
      "Tensor w_kc, Tensor q_a_layernorm_weight, Tensor kv_a_layernorm_weight, Tensor positions, "
      "Tensor cos_sin_cache, float eps, bool use_int8_w8a8, bool use_fp8_w8a16, Tensor? qkv_a_proj_scale, Tensor? "
      "q_b_proj_scale, Tensor? w_scale,"
      "bool is_vnni, int[]? block_size, int q_lora_rank, int kv_lora_rank,"
      "int qk_rope_head_dim) -> (Tensor, Tensor, Tensor)");
  m.impl("qkv_proj_with_rope_fused_weight", torch::kCPU, &qkv_proj_with_rope_fused_weight);

  // shared expert
  m.def(
      "shared_expert_cpu(Tensor hidden_states, Tensor w1, Tensor w2, Tensor? fused_experts_out, float? "
      "routed_scaling_factor, bool inplace, bool use_int8_w8a8, bool use_fp8_w8a16, Tensor? w1_scale, Tensor? "
      "w2_scale, int[]? block_size, bool is_vnni, float? limit=None) -> Tensor");
  m.impl("shared_expert_cpu", torch::kCPU, &shared_expert_cpu);

  // causal conv1d
  m.def("causal_conv1d_weight_pack(Tensor weight) -> Tensor");
  m.impl("causal_conv1d_weight_pack", torch::kCPU, &causal_conv1d_weight_pack);

  m.def(
      "causal_conv1d_fwd_cpu(Tensor x, Tensor weight, Tensor? bias, Tensor(a!)? conv_states, Tensor? query_start_loc,"
      "Tensor? cache_indices, Tensor? has_initial_state, bool silu_activation, int pad_slot_id, bool is_vnni) -> "
      "Tensor");
  m.impl("causal_conv1d_fwd_cpu", torch::kCPU, &causal_conv1d_fwd_cpu);

  m.def(
      "causal_conv1d_update_cpu(Tensor x, Tensor(a!) conv_states, Tensor weight, Tensor? bias, bool silu_activation,"
      "Tensor? cache_seqlens, Tensor? conv_state_indices, int pad_slot_id, bool is_vnni,"
      "Tensor(b!)? intermediate_conv_window=None, Tensor? intermediate_state_indices=None,"
      "Tensor? retrieve_next_token=None, Tensor? retrieve_next_sibling=None,"
      "Tensor? retrieve_parent_token=None) -> Tensor");
  m.impl("causal_conv1d_update_cpu", torch::kCPU, &causal_conv1d_update_cpu);
#endif

  // conv3d fast path for patch embedding
  m.def("conv3d_embed_weight_pack(Tensor weight) -> Tensor");
  m.impl("conv3d_embed_weight_pack", torch::kCPU, &conv3d_embed_weight_pack);
  m.def("conv3d_embed_cpu(Tensor input, Tensor weight, Tensor bias, bool is_vnni) -> Tensor");
  m.impl("conv3d_embed_cpu", torch::kCPU, &conv3d_embed_cpu);

  // conv1d
  m.def("conv1d_weight_pack(Tensor weight) -> Tensor");
  m.impl("conv1d_weight_pack", torch::kCPU, &conv1d_weight_pack);
  m.def("conv1d_cpu(Tensor input, Tensor weight, Tensor? bias, int stride, int padding, bool is_vnni) -> Tensor");
  m.impl("conv1d_cpu", torch::kCPU, &conv1d_cpu);

  // all reduce
  // shared memory
  m.def("initialize(int size, int rank) -> ()");

  // all_reduce
  m.def("shm_allreduce(Tensor(a!) data, int reduce_op, int handle=-1) -> ()");
  m.impl("shm_allreduce", torch::kCPU, &shm_allreduce);

  // all_gather
  m.def("shm_allgather(Tensor data, int dim, int handle=-1) -> Tensor");
  m.impl("shm_allgather", torch::kCPU, &shm_allgather);

  // all_gather_into_tensor
  m.def("shm_allgather_into_tensor(Tensor(a!) output_tensor, Tensor data, int handle=-1) -> ()");
  m.impl("shm_allgather_into_tensor", torch::kCPU, &shm_allgather_into_tensor);

  // reduce_scatter_tensor
  m.def("shm_reduce_scatter_tensor(Tensor(a!) output_tensor, Tensor data, int reduce_op, int handle=-1) -> ()");
  m.impl("shm_reduce_scatter_tensor", torch::kCPU, &shm_reduce_scatter_tensor);

  // pack qkv
  m.def("pack_qkv_destination_major_cpu(Tensor q, Tensor k, Tensor v, int world_size, Tensor(a!) out) -> Tensor(a!)");
  m.impl("pack_qkv_destination_major_cpu", torch::kCPU, &pack_qkv_destination_major_cpu);
  // explicit group context initialization
  m.def("shm_group_initialize(str group_name, int group_size, int group_rank) -> int");

  // all_to_all
  m.def("shm_alltoall(Tensor(a!) output_tensor, Tensor data, int handle) -> ()");
  m.impl("shm_alltoall", torch::kCPU, &shm_alltoall);

  // rope
  m.def(
      "rotary_embedding_cpu(Tensor positions, Tensor(a!) query, Tensor(b!) key, int head_size, Tensor cos_sin_cache, "
      "bool is_neox) -> ()");
  m.impl("rotary_embedding_cpu", torch::kCPU, &rotary_embedding_cpu);
  m.def(
      "apply_rotary_pos_emb_cpu(Tensor(a!) query, Tensor(b!) key, Tensor cos, Tensor sin, int unsqueeze_dim=1) -> ()");
  m.impl("apply_rotary_pos_emb_cpu", torch::kCPU, &apply_rotary_pos_emb_cpu);
  m.def(
      "apply_rotary_emb_cpu(Tensor(a!) query, Tensor(b!)? key, Tensor freqs_cis, Tensor positions, bool inverse=False) "
      "-> ()");
  m.impl("apply_rotary_emb_cpu", torch::kCPU, &apply_rotary_emb_cpu);

  // multidimensional rope
  m.def("apply_multidimensional_rope_cpu(Tensor(a!) query, Tensor(b!) key, Tensor cos, Tensor sin) -> ()");
  m.impl("apply_multidimensional_rope_cpu", torch::kCPU, &apply_multidimensional_rope_cpu);

  // multimodal rope
  m.def(
      "multimodal_rotary_embedding_cpu(Tensor positions, Tensor(a!) query, Tensor(b!) key, int head_size, Tensor "
      "cos_sin_cache, int[]? mrope_section, bool mrope_interleaved, bool is_neox) -> ()");
  m.impl("multimodal_rotary_embedding_cpu", torch::kCPU, &multimodal_rotary_embedding_cpu);

  // CPU and memory binding
  m.def("init_cpu_threads_env(str cpu_ids) -> str");

  // murmur_hash32
  m.def("murmur_hash32_cpu(Tensor seed, Tensor positions, Tensor col_indices) -> Tensor");
  m.impl("murmur_hash32_cpu", torch::kCPU, &murmur_hash32_cpu);

  // fused_sigmoid_gating_delta_rule_update
  m.def(
      "fused_sigmoid_gating_delta_rule_update_cpu(Tensor A_log, Tensor dt_bias, Tensor q, Tensor k, Tensor v, Tensor "
      "a, Tensor b, Tensor(a!) initial_state_source, Tensor initial_state_indices, Tensor cu_seqlens, bool "
      "use_qk_l2norm_in_kernel, float softplus_beta=1.0, float softplus_threshold=20.0, bool is_kda=False, "
      "float? lower_bound=None, bool disable_state_update=False, Tensor(b!)? intermediate_states_buffer=None, "
      "Tensor? intermediate_state_indices=None, int? cache_steps=None, Tensor? retrieve_parent_token=None, "
      "bool cache_ring=False, Tensor? replayssm_rawv=None, Tensor? replayssm_rawk=None, "
      "Tensor? replayssm_g=None, Tensor? replayssm_beta=None, Tensor? ring_indices=None) -> Tensor");
  m.impl("fused_sigmoid_gating_delta_rule_update_cpu", torch::kCPU, &fused_sigmoid_gating_delta_rule_update_cpu);
  // fused_gdn_gating
  m.def("fused_gdn_gating_cpu(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias) -> (Tensor, Tensor)");
  m.impl("fused_gdn_gating_cpu", torch::kCPU, &fused_gdn_gating_cpu);
  // fused_qkvzba_split_reshape_cat_cpu
  m.def(
      "fused_qkvzba_split_reshape_cat_cpu(Tensor mixed_qkvz, Tensor mixed_ba, int num_heads_qk, int num_heads_v, int "
      "head_qk, int head_v) -> (Tensor, Tensor, Tensor, Tensor)");
  m.impl("fused_qkvzba_split_reshape_cat_cpu", torch::kCPU, &fused_qkvzba_split_reshape_cat_cpu);
  // fused_qkvzba_split_reshape_cat_contiguous_cpu
  m.def(
      "fused_qkvzba_split_reshape_cat_contiguous_cpu(Tensor mixed_qkvz, Tensor mixed_ba, int num_heads_qk, int "
      "num_heads_v, int "
      "head_qk, int head_v) -> (Tensor, Tensor, Tensor, Tensor)");
  m.impl("fused_qkvzba_split_reshape_cat_contiguous_cpu", torch::kCPU, &fused_qkvzba_split_reshape_cat_contiguous_cpu);
  // fused_input_proj_cpu
  m.def(
      "fused_input_proj_cpu(Tensor hidden_states, Tensor qkvz_weight, Tensor ba_weight, bool is_vnni) -> (Tensor, "
      "Tensor)");
  m.impl("fused_input_proj_cpu", torch::kCPU, &fused_input_proj_cpu);

  m.def("gemma4_fused_routing_cpu(Tensor gating_output, Tensor per_expert_scale, int topk) -> (Tensor, Tensor)");
  m.impl("gemma4_fused_routing_cpu", torch::kCPU, &gemma4_fused_routing_cpu);

  m.def(
      "gemma_routing_post_topk_cpu(Tensor topk_logits, Tensor topk_ids, Tensor per_expert_scale) -> (Tensor, Tensor)");
  m.impl("gemma_routing_post_topk_cpu", torch::kCPU, &gemma_routing_post_topk_cpu);

  m.def(
      "gemma_qkv_rmsnorm_cpu(Tensor(a!) q, Tensor(b!)? k, Tensor(c!)? v, Tensor q_weight, Tensor? k_weight, "
      "int num_q_heads, int num_kv_heads, int head_dim, float eps) -> ()");
  m.impl("gemma_qkv_rmsnorm_cpu", torch::kCPU, &gemma_qkv_rmsnorm_cpu);

  m.def(
      "gemma_rmsnorm_residual_scalar_cpu(Tensor input, Tensor weight, Tensor residual, Tensor scalar, float eps) -> "
      "Tensor");
  m.impl("gemma_rmsnorm_residual_scalar_cpu", torch::kCPU, &gemma_rmsnorm_residual_scalar_cpu);

  m.def(
      "gemma_dual_rmsnorm_residual_scalar_cpu(Tensor x1, Tensor weight1, Tensor x2, Tensor weight2, "
      "Tensor weight3, Tensor residual, Tensor scalar, float eps1, float eps2, float eps3) -> Tensor");
  m.impl("gemma_dual_rmsnorm_residual_scalar_cpu", torch::kCPU, &gemma_dual_rmsnorm_residual_scalar_cpu);

  // image preprocessor
  m.def(
      "image_preprocess_cpu(Tensor[] images, bool do_convert_rgb, bool do_resize, int shortest_edge, int longest_edge,"
      "str interpolation, bool do_rescale, float rescale_factor, bool do_normalize, float[] image_mean, float[] "
      "image_std, int patch_size, int temporal_patch_size, int merge_size, bool disable_grouping, ScalarType "
      "out_dtype) -> (Tensor, Tensor)");
  m.impl("image_preprocess_cpu", torch::kCPU, &image_preprocess_cpu);

  // kvcache
  m.def(
      "store_cache_cpu(Tensor k, Tensor v, Tensor(a!) k_cache, Tensor(a!) v_cache, Tensor indices, int? row_dim) -> "
      "()");
  m.impl("store_cache_cpu", torch::kCPU, &store_cache_cpu);

  // The copy mutates the K/V buffers addressed via `data_ptrs` (a table of
  // raw base pointers), which schema-level alias annotations cannot express.
  m.def("copy_all_layer_kv_cache_cpu(Tensor data_ptrs, Tensor strides, Tensor tgt_loc, Tensor src_loc) -> ()");
  m.impl("copy_all_layer_kv_cache_cpu", torch::kCPU, &copy_all_layer_kv_cache_cpu);
  m.def("store_fp4_index_k_cpu(Tensor input, Tensor(a!) cache, Tensor loc, int page_size) -> ()");
  m.impl("store_fp4_index_k_cpu", torch::kCPU, &store_fp4_index_k_cpu);
  m.def("gather_dequant_fp4_index_k_cpu(Tensor cache, Tensor slots, int page_size) -> Tensor");
  m.impl("gather_dequant_fp4_index_k_cpu", torch::kCPU, &gather_dequant_fp4_index_k_cpu);
  m.def(
      "store_paged_kv_cpu(Tensor input, Tensor(a!) cache, Tensor indices, int page_size, int layout, "
      "Tensor? freqs_cis=None) -> ()");
  m.impl("store_paged_kv_cpu", torch::kCPU, &store_paged_kv_cpu);
  m.def(
      "rmsnorm_rope_store_kv_cpu(Tensor kv, Tensor kv_weight, float eps, Tensor freqs_cis, Tensor positions, "
      "Tensor out_loc, Tensor(a!) cache, int page_size, int layout, Tensor(b!)? q=None) -> ()");
  m.impl("rmsnorm_rope_store_kv_cpu", torch::kCPU, &rmsnorm_rope_store_kv_cpu);
  m.def(
      "rope_fake_quant_fp4_cpu(Tensor input, Tensor freqs_cis, int rope_dim, "
      "bool compressed_kv=False, Tensor? positions=None) -> Tensor");
  m.impl("rope_fake_quant_fp4_cpu", torch::kCPU, &rope_fake_quant_fp4_cpu);
}

TORCH_LIBRARY_IMPL(sgl_kernel, CatchAll, m) {
  m.impl("init_cpu_threads_env", init_cpu_threads_env);
  m.impl("initialize", &initialize);
  m.impl("shm_group_initialize", &shm_group_initialize);
}

REGISTER_EXTENSION(common_ops)
