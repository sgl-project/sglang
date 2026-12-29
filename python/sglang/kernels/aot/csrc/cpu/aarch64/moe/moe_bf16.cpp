// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <ATen/cpu/Utils.h>
#include <arm_neon.h>
#include <omp.h>
#include <torch/types.h>

#include <algorithm>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <type_traits>

#include "../../common.h"
#include "cpu_micro_gemm_neon.hpp"
#include "moe.h"
#include "moe_activation.hpp"
#include "utils.hpp"

namespace {
using moe_activation::apply_gated_act;
using moe_activation::FusedMOEAct;
using moe_activation::get_act_type;

bool has_neon_bf16() {
  static const bool supported = [] {
    const auto caps = at::cpu::get_cpu_capabilities();
    return caps.contains("neon") && caps.at("neon").toBool() && caps.contains("bf16") && caps.at("bf16").toBool();
  }();
  return supported;
}

template <typename scalar_t, typename w_t, typename gemm_t>
__attribute__((target("+bf16"))) void fused_moe_impl(
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ input,
    w_t* __restrict__ w13,
    w_t* __restrict__ w2,
    const float* __restrict__ w13_bias,
    const float* __restrict__ w2_bias,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_id,
    FusedMOEAct act_type,
    const int32_t token_num,
    const int32_t expert_num,
    const int32_t topk_num,
    const int32_t input_size_13,
    const int32_t output_size_13,
    const int32_t input_size_2,
    const int32_t output_size_2,
    const bool skip_weighted) {
  static_assert(std::is_same_v<scalar_t, c10::BFloat16>);
  static_assert(gemm_t::PackA);
  constexpr int32_t gemm_n_tile_size = gemm_t::NSize;
  constexpr int32_t gemm_m_tile_size = gemm_t::MaxMSize;
  constexpr int32_t min_w13_n_tile_size = 2 * gemm_n_tile_size;
  static_assert(gemm_n_tile_size % 16 == 0);

  TORCH_CHECK_EQ(output_size_13 % min_w13_n_tile_size, 0);
  TORCH_CHECK_EQ(output_size_2 % gemm_n_tile_size, 0);
  TORCH_CHECK_EQ(output_size_13 / 2, input_size_2);

  const int32_t thread_num = omp_get_max_threads();

  const int32_t w13_input_buffer_size = cpu_utils::round_up<64>(gemm_m_tile_size * input_size_13 * sizeof(scalar_t));

  const int32_t w13_n_tile_size = [&]() {
    const int64_t cache_size = cpu_utils::get_available_l2_size();
    // input buffer + output buffer + weight
    const int32_t n_size_cache_limit =
        (cache_size - w13_input_buffer_size) / (gemm_m_tile_size * sizeof(float) + input_size_13 * sizeof(scalar_t));
    const int32_t n_size_thread_limit = output_size_13 / std::max(1, thread_num / topk_num);
    const int32_t n_size =
        cpu_utils::round_down<min_w13_n_tile_size>(std::min(n_size_cache_limit, n_size_thread_limit));
    return std::max(n_size, min_w13_n_tile_size);
  }();

  const int32_t w2_input_buffer_size = cpu_utils::round_up<64>(gemm_m_tile_size * input_size_2 * sizeof(scalar_t));

  const int32_t w2_n_tile_size = [&]() {
    const int64_t cache_size = cpu_utils::get_available_l2_size();
    // packed input + weight
    const int32_t n_size_cache_limit = (cache_size - w2_input_buffer_size) / (input_size_2 * sizeof(scalar_t));
    const int32_t n_size_thread_limit = output_size_2 / std::max(1, thread_num / topk_num);
    const int32_t n_size = cpu_utils::round_down<gemm_n_tile_size>(std::min(n_size_cache_limit, n_size_thread_limit));
    return std::max(n_size, gemm_n_tile_size);
  }();

  // allocate buffers
  int32_t common_buffer_offset = 0;
  int64_t w13_thread_buffer_offset = 0;

  // common buffers
  const int32_t token_num_per_group_buffer_size = cpu_utils::round_up<64>(expert_num * sizeof(int32_t));
  const int32_t token_num_per_group_buffer_offset = common_buffer_offset;
  common_buffer_offset += token_num_per_group_buffer_size;

  const int32_t cu_token_num_per_group_buffer_size = cpu_utils::round_up<64>((expert_num + 1) * sizeof(int32_t));
  const int32_t cu_token_num_per_group_buffer_offset = common_buffer_offset;
  common_buffer_offset += cu_token_num_per_group_buffer_size;

  const int32_t expand_token_id_buffer_size = cpu_utils::round_up<64>(token_num * topk_num * sizeof(int32_t));
  const int32_t expand_token_id_buffer_offset = common_buffer_offset;
  common_buffer_offset += expand_token_id_buffer_size;

  const int32_t expand_token_id_index_buffer_size = cpu_utils::round_up<64>(token_num * topk_num * sizeof(int32_t));
  const int32_t expand_token_id_index_buffer_offset = common_buffer_offset;
  common_buffer_offset += expand_token_id_index_buffer_size;

  const int32_t w13_gemm_output_buffer_size =
      cpu_utils::round_up<64>(token_num * topk_num * (output_size_13 / 2) * sizeof(scalar_t));
  const int32_t w13_gemm_output_buffer_offset = common_buffer_offset;
  common_buffer_offset += w13_gemm_output_buffer_size;

  const int32_t w2_gemm_output_buffer_size =
      cpu_utils::round_up<64>(token_num * topk_num * output_size_2 * sizeof(float));
  const int32_t w2_gemm_output_buffer_offset = common_buffer_offset;
  common_buffer_offset += w2_gemm_output_buffer_size;

  // w13 GEMM thread buffers
  const int64_t w13_input_buffer_offset = w13_thread_buffer_offset;
  w13_thread_buffer_offset += w13_input_buffer_size;

  const int32_t w13_output_buffer_size = cpu_utils::round_up<64>(gemm_m_tile_size * w13_n_tile_size * sizeof(float));
  const int64_t w13_output_buffer_offset = w13_thread_buffer_offset;
  w13_thread_buffer_offset += w13_output_buffer_size;

  const int64_t w2_input_buffer_offset = w13_thread_buffer_offset;
  w13_thread_buffer_offset += w2_input_buffer_size;

  const int64_t buffer_size = common_buffer_offset + w13_thread_buffer_offset * thread_num;
  cpu_utils::ScratchPadManager::get_scratchpad_manager()->realloc(buffer_size);
  uint8_t* common_buffer_start = cpu_utils::ScratchPadManager::get_scratchpad_manager()->get_data<uint8_t>();
  uint8_t* thread_buffer_start = common_buffer_start + common_buffer_offset;

  int32_t* __restrict__ token_num_per_group_buffer =
      reinterpret_cast<int32_t*>(common_buffer_start + token_num_per_group_buffer_offset);
  int32_t* __restrict__ cu_token_num_per_group_buffer =
      reinterpret_cast<int32_t*>(common_buffer_start + cu_token_num_per_group_buffer_offset);
  int32_t* __restrict__ expand_token_id_buffer =
      reinterpret_cast<int32_t*>(common_buffer_start + expand_token_id_buffer_offset);
  int32_t* __restrict__ expand_token_id_index_buffer =
      reinterpret_cast<int32_t*>(common_buffer_start + expand_token_id_index_buffer_offset);

  // prepare token-expert mappings
  {
    std::memset(token_num_per_group_buffer, 0, expert_num * sizeof(int32_t));
    for (int32_t i = 0; i < token_num * topk_num; ++i) {
      int32_t curr_expert_id = topk_id[i];
      ++token_num_per_group_buffer[curr_expert_id];
    }

    int32_t token_num_sum = 0;
    cu_token_num_per_group_buffer[0] = 0;
    int32_t* token_index_buffer = cu_token_num_per_group_buffer + 1;
    for (int32_t i = 0; i < expert_num; ++i) {
      token_index_buffer[i] = token_num_sum;
      token_num_sum += token_num_per_group_buffer[i];
    }

    for (int32_t i = 0; i < token_num; ++i) {
      int32_t* curr_topk_id = topk_id + i * topk_num;
      int32_t* curr_index_buffer = expand_token_id_index_buffer + i * topk_num;
      for (int32_t j = 0; j < topk_num; ++j) {
        int32_t curr_expert_id = curr_topk_id[j];
        int32_t curr_index = token_index_buffer[curr_expert_id];
        ++token_index_buffer[curr_expert_id];
        expand_token_id_buffer[curr_index] = i;
        curr_index_buffer[j] = curr_index;
      }
    }
  }

  // w13 GEMM + act
  {
    alignas(64) cpu_utils::Counter counter;
    cpu_utils::Counter* counter_ptr = &counter;

#pragma omp parallel for schedule(static, 1)
    for (int32_t thread_id = 0; thread_id < thread_num; ++thread_id) {
      const int32_t task_num_per_expert = (output_size_13 + w13_n_tile_size - 1) / w13_n_tile_size;
      const int32_t task_num = task_num_per_expert * expert_num;

      uint8_t* __restrict__ thread_buffer = thread_buffer_start + thread_id * w13_thread_buffer_offset;
      scalar_t* __restrict__ w13_input_buffer = reinterpret_cast<scalar_t*>(thread_buffer + w13_input_buffer_offset);
      float* __restrict__ w13_output_buffer = reinterpret_cast<float*>(thread_buffer + w13_output_buffer_offset);
      scalar_t* __restrict__ w13_gemm_output_buffer =
          reinterpret_cast<scalar_t*>(common_buffer_start + w13_gemm_output_buffer_offset);

      gemm_t gemm;

      const int32_t w13_n_group_stride = gemm_t::WeightOCGroupSize * input_size_13;
      const int32_t w13_n_tile_stride = gemm_n_tile_size * input_size_13;

      for (;;) {
        int32_t task_id = counter_ptr->acquire_counter();
        if (task_id >= task_num) {
          break;
        }

        const int32_t curr_expert_id = task_id / task_num_per_expert;
        const int32_t curr_output_group_id = task_id % task_num_per_expert;
        const int32_t curr_token_num = token_num_per_group_buffer[curr_expert_id];
        if (curr_token_num == 0) {
          continue;
        }

        const int32_t actual_n_tile_size =
            std::min(w13_n_tile_size, output_size_13 - curr_output_group_id * w13_n_tile_size);
        const int32_t* __restrict__ curr_expand_token_id_buffer =
            expand_token_id_buffer + cu_token_num_per_group_buffer[curr_expert_id];
        scalar_t* __restrict__ curr_w13_gemm_output_buffer =
            w13_gemm_output_buffer + cu_token_num_per_group_buffer[curr_expert_id] * (output_size_13 / 2) +
            curr_output_group_id * w13_n_tile_size / 2;

        w_t* __restrict__ w13_weight_ptr_0 = nullptr;
        w_t* __restrict__ w13_weight_ptr_1 = nullptr;
        const float* __restrict__ w13_bias_ptr_0 = nullptr;
        const float* __restrict__ w13_bias_ptr_1 = nullptr;
        if (act_type == FusedMOEAct::SwigluOAIAndMul) {
          // For SwigluOAIAndMul, up and down weights are interleaved
          w13_weight_ptr_0 = w13 + curr_expert_id * input_size_13 * output_size_13 +
                             curr_output_group_id * w13_n_tile_size * input_size_13;
          w13_weight_ptr_1 = w13_weight_ptr_0 + actual_n_tile_size / 2 * input_size_13;
          if (w13_bias != nullptr) {
            w13_bias_ptr_0 = w13_bias + curr_expert_id * output_size_13 + curr_output_group_id * w13_n_tile_size;
            w13_bias_ptr_1 = w13_bias_ptr_0 + actual_n_tile_size / 2;
          }
        } else {
          w13_weight_ptr_0 = w13 + curr_expert_id * input_size_13 * output_size_13 +
                             curr_output_group_id * (w13_n_tile_size / 2) * input_size_13;
          w13_weight_ptr_1 = w13_weight_ptr_0 + output_size_13 / 2 * input_size_13;
          if (w13_bias != nullptr) {
            w13_bias_ptr_0 = w13_bias + curr_expert_id * output_size_13 + curr_output_group_id * (w13_n_tile_size / 2);
            w13_bias_ptr_1 = w13_bias_ptr_0 + output_size_13 / 2;
          }
        }

        for (int32_t token_idx = 0; token_idx < curr_token_num; token_idx += gemm_m_tile_size) {
          const int32_t actual_token_num = std::min(gemm_m_tile_size, curr_token_num - token_idx);

          const scalar_t* w13_input_rows[gemm_m_tile_size];
          for (int32_t i = 0; i < actual_token_num; ++i) {
            w13_input_rows[i] = input + curr_expand_token_id_buffer[i] * input_size_13;
          }
          gemm_t::pack_input_from_rows(w13_input_rows, w13_input_buffer, actual_token_num, input_size_13);
          curr_expand_token_id_buffer += actual_token_num;

          // gemm + act
          {
            scalar_t* __restrict__ w13_weight_ptr_0_iter = w13_weight_ptr_0;
            scalar_t* __restrict__ w13_weight_ptr_1_iter = w13_weight_ptr_1;
            const float* __restrict__ w13_bias_ptr_0_iter = w13_bias_ptr_0;
            const float* __restrict__ w13_bias_ptr_1_iter = w13_bias_ptr_1;
            float* __restrict__ w13_output_buffer_0_iter = w13_output_buffer;
            float* __restrict__ w13_output_buffer_1_iter = w13_output_buffer + actual_n_tile_size / 2;
            for (int32_t i = 0; i < actual_n_tile_size; i += min_w13_n_tile_size) {
              gemm.gemm(
                  w13_input_buffer,
                  w13_weight_ptr_0_iter,
                  w13_output_buffer_0_iter,
                  actual_token_num,
                  input_size_13,
                  input_size_13,
                  w13_n_group_stride,
                  actual_n_tile_size,
                  false);

              if (w13_bias != nullptr) {
                cpu_micro_gemm::add_bias_epilogue<gemm_n_tile_size>(
                    w13_output_buffer_0_iter,
                    w13_output_buffer_0_iter,
                    w13_bias_ptr_0_iter,
                    actual_token_num,
                    actual_n_tile_size,
                    actual_n_tile_size);
                w13_bias_ptr_0_iter += gemm_n_tile_size;
              }

              gemm.gemm(
                  w13_input_buffer,
                  w13_weight_ptr_1_iter,
                  w13_output_buffer_1_iter,
                  actual_token_num,
                  input_size_13,
                  input_size_13,
                  w13_n_group_stride,
                  actual_n_tile_size,
                  false);

              if (w13_bias != nullptr) {
                cpu_micro_gemm::add_bias_epilogue<gemm_n_tile_size>(
                    w13_output_buffer_1_iter,
                    w13_output_buffer_1_iter,
                    w13_bias_ptr_1_iter,
                    actual_token_num,
                    actual_n_tile_size,
                    actual_n_tile_size);
                w13_bias_ptr_1_iter += gemm_n_tile_size;
              }

              // update
              w13_weight_ptr_0_iter += w13_n_tile_stride;
              w13_weight_ptr_1_iter += w13_n_tile_stride;
              w13_output_buffer_0_iter += gemm_n_tile_size;
              w13_output_buffer_1_iter += gemm_n_tile_size;
            }

            apply_gated_act(
                act_type,
                w13_output_buffer,
                curr_w13_gemm_output_buffer,
                actual_token_num,
                actual_n_tile_size,
                actual_n_tile_size,
                output_size_13 / 2);

            // update
            curr_w13_gemm_output_buffer += gemm_m_tile_size * (output_size_13 / 2);
          }
        }
      }
    }
  }

  // w2 GEMM
  {
    alignas(64) cpu_utils::Counter counter;
    cpu_utils::Counter* counter_ptr = &counter;

#pragma omp parallel for schedule(static, 1)
    for (int32_t thread_id = 0; thread_id < thread_num; ++thread_id) {
      const int32_t task_num_per_expert = (output_size_2 + w2_n_tile_size - 1) / w2_n_tile_size;
      const int32_t task_num = task_num_per_expert * expert_num;
      scalar_t* __restrict__ w13_gemm_output_buffer =
          reinterpret_cast<scalar_t*>(common_buffer_start + w13_gemm_output_buffer_offset);
      float* __restrict__ w2_gemm_output_buffer =
          reinterpret_cast<float*>(common_buffer_start + w2_gemm_output_buffer_offset);

      gemm_t gemm;

      const int32_t w2_n_tile_stride = gemm_n_tile_size * input_size_2;
      const int32_t w2_n_group_stride = gemm_t::WeightOCGroupSize * input_size_2;

      for (;;) {
        int32_t task_id = counter_ptr->acquire_counter();
        if (task_id >= task_num) {
          break;
        }

        const int32_t curr_expert_id = task_id / task_num_per_expert;
        const int32_t curr_output_group_id = task_id % task_num_per_expert;
        const int32_t curr_token_num = token_num_per_group_buffer[curr_expert_id];
        if (curr_token_num == 0) {
          continue;
        }

        const int32_t actual_n_tile_size =
            std::min(w2_n_tile_size, output_size_2 - curr_output_group_id * w2_n_tile_size);
        scalar_t* __restrict__ curr_w13_gemm_output_buffer =
            w13_gemm_output_buffer + cu_token_num_per_group_buffer[curr_expert_id] * input_size_2;
        float* __restrict__ curr_w2_gemm_output_buffer = w2_gemm_output_buffer +
                                                         cu_token_num_per_group_buffer[curr_expert_id] * output_size_2 +
                                                         curr_output_group_id * w2_n_tile_size;
        scalar_t* __restrict__ w2_weight_ptr =
            w2 + curr_expert_id * output_size_2 * input_size_2 + curr_output_group_id * w2_n_tile_size * input_size_2;
        const float* __restrict__ w2_bias_ptr = nullptr;
        if (w2_bias != nullptr) {
          w2_bias_ptr = w2_bias + curr_expert_id * output_size_2 + curr_output_group_id * w2_n_tile_size;
        }

        for (int32_t token_idx = 0; token_idx < curr_token_num; token_idx += gemm_m_tile_size) {
          const int32_t actual_token_num = std::min(gemm_m_tile_size, curr_token_num - token_idx);
          uint8_t* __restrict__ thread_buffer = thread_buffer_start + thread_id * w13_thread_buffer_offset;
          scalar_t* __restrict__ w2_input_buffer = reinterpret_cast<scalar_t*>(thread_buffer + w2_input_buffer_offset);
          const scalar_t* w2_input_rows[gemm_m_tile_size];
          for (int32_t i = 0; i < actual_token_num; ++i) {
            w2_input_rows[i] = curr_w13_gemm_output_buffer + i * input_size_2;
          }
          gemm_t::pack_input_from_rows(w2_input_rows, w2_input_buffer, actual_token_num, input_size_2);

          scalar_t* __restrict__ w2_weight_ptr_iter = w2_weight_ptr;
          const float* __restrict__ w2_bias_ptr_iter = w2_bias_ptr;
          float* __restrict__ curr_w2_gemm_output_buffer_iter = curr_w2_gemm_output_buffer;
          for (int32_t i = 0; i < actual_n_tile_size; i += gemm_n_tile_size) {
            gemm.gemm(
                w2_input_buffer,
                w2_weight_ptr_iter,
                curr_w2_gemm_output_buffer_iter,
                actual_token_num,
                input_size_2,
                input_size_2,
                w2_n_group_stride,
                output_size_2,
                false);

            if (w2_bias != nullptr) {
              cpu_micro_gemm::add_bias_epilogue<gemm_n_tile_size>(
                  curr_w2_gemm_output_buffer_iter,
                  curr_w2_gemm_output_buffer_iter,
                  w2_bias_ptr_iter,
                  actual_token_num,
                  output_size_2,
                  output_size_2);
              w2_bias_ptr_iter += gemm_n_tile_size;
            }

            w2_weight_ptr_iter += w2_n_tile_stride;
            curr_w2_gemm_output_buffer_iter += gemm_n_tile_size;
          }

          // update
          curr_w13_gemm_output_buffer += gemm_m_tile_size * input_size_2;
          curr_w2_gemm_output_buffer += gemm_m_tile_size * output_size_2;
        }
      }
    }
  }

  // weighted sum
  {
    alignas(64) cpu_utils::Counter counter;
    cpu_utils::Counter* counter_ptr = &counter;

#pragma omp parallel for schedule(static, 1)
    for (int32_t thread_id = 0; thread_id < thread_num; ++thread_id) {
      const int32_t task_num = token_num;
      float* __restrict__ w2_gemm_output_buffer =
          reinterpret_cast<float*>(common_buffer_start + w2_gemm_output_buffer_offset);

      for (;;) {
        int32_t task_id = counter_ptr->acquire_counter();
        if (task_id >= task_num) {
          break;
        }

        int32_t token_id = task_id;
        int32_t* __restrict__ curr_expand_token_id_index_buffer = expand_token_id_index_buffer + token_id * topk_num;
        float* __restrict__ curr_weight = topk_weights + token_id * topk_num;
        scalar_t* __restrict__ curr_output_buffer = output + token_id * output_size_2;

        if (skip_weighted) {
          // Only for topk_num == 1
          *curr_weight = 1.0f;
        }

        for (int32_t i = 0; i < output_size_2; i += 16) {
          float32x4_t sum0 = vdupq_n_f32(0.0f);
          float32x4_t sum1 = sum0;
          float32x4_t sum2 = sum0;
          float32x4_t sum3 = sum0;

          for (int32_t idx = 0; idx < topk_num; ++idx) {
            const int32_t row = curr_expand_token_id_index_buffer[idx];
            const float* w2_output = w2_gemm_output_buffer + row * output_size_2 + i;
            const float weight = curr_weight[idx];
            sum0 = vfmaq_n_f32(sum0, vld1q_f32(w2_output), weight);
            sum1 = vfmaq_n_f32(sum1, vld1q_f32(w2_output + 4), weight);
            sum2 = vfmaq_n_f32(sum2, vld1q_f32(w2_output + 8), weight);
            sum3 = vfmaq_n_f32(sum3, vld1q_f32(w2_output + 12), weight);
          }

          auto* dst = reinterpret_cast<bfloat16_t*>(curr_output_buffer + i);
          vst1_bf16(dst, vcvt_bf16_f32(sum0));
          vst1_bf16(dst + 4, vcvt_bf16_f32(sum1));
          vst1_bf16(dst + 8, vcvt_bf16_f32(sum2));
          vst1_bf16(dst + 12, vcvt_bf16_f32(sum3));
        }
      }
    }
  }
}
}  // namespace

void fused_experts_cpu_bf16(
    torch::Tensor& output,                         // [token_num, output_size_2]
    const torch::Tensor& input,                    // [token_num, input_size_13]
    const torch::Tensor& w13,                      // [expert_num, output_size_13, input_size_13], packed
    const torch::Tensor& w2,                       // [expert_num, output_size_2, input_size_2], packed
    const std::optional<torch::Tensor>& w13_bias,  // [expert_num, output_size_13]
    const std::optional<torch::Tensor>& w2_bias,   // [expert_num, output_size_2]
    const torch::Tensor& topk_weights,             // [token_num, k], float32
    const torch::Tensor& topk_id,                  // [token_num, k], int32
    const bool skip_weighted,
    const std::string& act) {
  const int32_t token_num = input.size(0);
  const int32_t input_size_13 = input.size(1);
  const int32_t expert_num = w13.size(0);
  const int32_t output_size_13 = w13.size(1);
  const int32_t input_size_2 = w2.size(2);
  const int32_t output_size_2 = w2.size(1);
  const int32_t topk_num = topk_id.size(1);
  const FusedMOEAct act_type = get_act_type(act);
  TORCH_CHECK(!skip_weighted || topk_num == 1, "skip_weighted is only supported for topk=1 on CPU");

  using scalar_t = c10::BFloat16;
  using gemm_t = cpu_micro_gemm::MicroGemm<scalar_t>;

  fused_moe_impl<scalar_t, scalar_t, gemm_t>(
      output.data_ptr<scalar_t>(),
      input.data_ptr<scalar_t>(),
      w13.data_ptr<scalar_t>(),
      w2.data_ptr<scalar_t>(),
      w13_bias.has_value() ? w13_bias->const_data_ptr<float>() : nullptr,
      w2_bias.has_value() ? w2_bias->const_data_ptr<float>() : nullptr,
      topk_weights.data_ptr<float>(),
      topk_id.data_ptr<int32_t>(),
      act_type,
      token_num,
      expert_num,
      topk_num,
      input_size_13,
      output_size_13,
      input_size_2,
      output_size_2,
      skip_weighted);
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
  if (w13_bias) {
    CHECK_INPUT_SHAPE_DTYPE<false>(*w13_bias, {experts, 2 * intermediate}, at::kFloat);
  }
  if (w2_bias) {
    CHECK_INPUT_SHAPE_DTYPE<false>(*w2_bias, {experts, hidden}, at::kFloat);
  }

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
  const auto packed_w13 = w13.contiguous();
  const auto packed_w2 = w2.contiguous();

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
    fused_experts_cpu_bf16(out, x, packed_w13, packed_w2, w13_bias, w2_bias, weights, ids, false, act);
  }
  return inplace ? input.copy_(output) : output;
}
