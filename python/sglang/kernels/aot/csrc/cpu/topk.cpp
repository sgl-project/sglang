#include "common.h"
#include "vec.h"

namespace {

template <typename scalar_t, int SIZE>
inline void softmax(float* __restrict__ out, const scalar_t* __restrict__ input) {
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;

  constexpr int kVecSize = bVec::size();

  // step 1: get max
  fVec max_fvec = fVec(-std::numeric_limits<float>::infinity());
  if constexpr (std::is_same_v<scalar_t, float>) {
    if constexpr (SIZE < kVecSize) {
      fVec x_fvec = fVec::loadu(input, SIZE);
      x_fvec = fVec::set(max_fvec, x_fvec, SIZE);
      max_fvec = at::vec::maximum(max_fvec, x_fvec);
      x_fvec.store(out, SIZE);
    } else {
      for (int d = 0; d < SIZE; d += kVecSize) {
        fVec x_fvec = fVec::loadu(input + d);
        max_fvec = at::vec::maximum(max_fvec, x_fvec);
        x_fvec.store(out + d);
      }
    }
  } else {
    if constexpr (SIZE < kVecSize) {
      // SIZE = 1, 2, 4, 8, 16; only the top half is used
      bVec x_bvec = bVec::loadu(input, SIZE);
      fVec x_fvec0, x_fvec1;
      std::tie(x_fvec0, x_fvec1) = at::vec::convert_to_float(x_bvec);
      x_fvec0 = fVec::set(max_fvec, x_fvec0, SIZE);
      max_fvec = at::vec::maximum(max_fvec, x_fvec0);
      x_fvec0.store(out, SIZE);
    } else {
      for (int d = 0; d < SIZE; d += kVecSize) {
        bVec x_bvec = bVec::loadu(input + d);
        fVec x_fvec0, x_fvec1;
        std::tie(x_fvec0, x_fvec1) = at::vec::convert_to_float(x_bvec);

        max_fvec = at::vec::maximum(max_fvec, x_fvec0);
        max_fvec = at::vec::maximum(max_fvec, x_fvec1);
        x_fvec0.store(out + d);
        x_fvec1.store(out + d + fVec::size());
      }
    }
  }
  float max_val = vec_reduce_max(max_fvec);
  max_fvec = fVec(max_val);

  // step 2: sum of (x - max).exp()
  fVec sum_fvec = fVec(float(0));
  if constexpr (SIZE < fVec::size()) {
    // SIZE = 1, 2, 4, 8
    fVec x_fvec = (fVec::loadu(out, SIZE) - max_fvec).exp_u20();
    x_fvec = fVec::set(sum_fvec, x_fvec, SIZE);
    sum_fvec += x_fvec;
    x_fvec.store(out, SIZE);
  } else {
    for (int d = 0; d < SIZE; d += fVec::size()) {
      fVec x_fvec = (fVec::loadu(out + d) - max_fvec).exp_u20();
      sum_fvec += x_fvec;
      x_fvec.store(out + d);
    }
  }
  float sum_val = vec_reduce_sum(sum_fvec);

  // step 3: x * (1 / sum)
  sum_fvec = fVec(1.f / sum_val);
  if constexpr (SIZE < fVec::size()) {
    // SIZE = 1, 2, 4, 8
    fVec out_fvec = fVec::loadu(out, SIZE) * sum_fvec;
    out_fvec.store(out, SIZE);
  } else {
    for (int d = 0; d < SIZE; d += fVec::size()) {
      fVec out_fvec = fVec::loadu(out + d) * sum_fvec;
      out_fvec.store(out + d);
    }
  }
}

template <typename scalar_t>
inline void sqrt_softplus(float* __restrict__ out, const scalar_t* __restrict__ input, int64_t size) {
  using fVec = at::vec::Vectorized<float>;
  constexpr int64_t kFVec = fVec::size();
  constexpr int64_t kVecSize = 2 * kFVec;
  const fVec zero_v(0.0f);

  int64_t d = 0;
#pragma GCC unroll 4
  for (; d + kVecSize <= size; d += kVecSize) {
    auto [x0, x1] = load_float_vec2(input + d);
    fVec w0 = (at::vec::maximum(x0, zero_v) + x0.abs().neg().exp().log1p()).sqrt();
    fVec w1 = (at::vec::maximum(x1, zero_v) + x1.abs().neg().exp().log1p()).sqrt();
    w0.store(out + d);
    w1.store(out + d + kFVec);
  }
  for (; d < size; ++d) {
    const float x = static_cast<float>(input[d]);
    out[d] = std::sqrt(std::max(x, 0.0f) + std::log1p(std::exp(-std::abs(x))));
  }
}

template <typename scalar_t, int NUM_EXPERTS>
void grouped_topk_kernel_impl(
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    const scalar_t* __restrict__ gating_output,
    int64_t num_tokens,
    int64_t topk,
    int64_t num_groups,
    int64_t topk_group,
    bool renormalize) {
  const int64_t num_experts_per_group = NUM_EXPERTS / num_groups;
  at::parallel_for(0, num_tokens, 0, [&](int64_t begin, int64_t end) {
    alignas(64) float scores[NUM_EXPERTS];

    using elem_t = std::pair<float, int32_t>;
    std::vector<elem_t> queue(num_groups);
    std::vector<elem_t> queue2(topk_group * num_experts_per_group);

    for (int64_t i = begin; i < end; ++i) {
      // do softmax to get scores
      softmax<scalar_t, NUM_EXPERTS>(scores, gating_output + i * NUM_EXPERTS);

      // find max score per group
      for (int64_t g = 0; g < num_groups; ++g) {
        float gmax = -std::numeric_limits<float>::infinity();
        for (int64_t e = 0; e < num_experts_per_group; ++e) {
          gmax = std::max(gmax, scores[g * num_experts_per_group + e]);
        }
        queue[g] = {gmax, g};
      }

      // find group topk
      std::partial_sort(
          queue.begin(), queue.begin() + topk_group, queue.end(), [](const elem_t& x, const elem_t& y) -> bool {
            return x.first > y.first;
          });

      for (int64_t g = 0; g < topk_group; ++g) {
        int32_t group_idx = queue[g].second;
        for (int64_t e = 0; e < num_experts_per_group; ++e) {
          int32_t expert_idx = group_idx * num_experts_per_group + e;
          queue2[g * num_experts_per_group + e] = {scores[expert_idx], expert_idx};
        }
      }

      // find global topk
      std::partial_sort(
          queue2.begin(), queue2.begin() + topk, queue2.end(), [](const elem_t& x, const elem_t& y) -> bool {
            return x.first > y.first;
          });

      for (int64_t j = 0; j < topk; ++j) {
        topk_weights[i * topk + j] = queue2[j].first;
        topk_ids[i * topk + j] = queue2[j].second;
      }

      if (renormalize) {
        float sum = 0.f;
        for (int64_t j = 0; j < topk; ++j) {
          sum += topk_weights[i * topk + j];
        }
        float scale = 1.f / sum;
        for (int64_t j = 0; j < topk; ++j) {
          topk_weights[i * topk + j] *= scale;
        }
      }
    }
  });
}

template <typename scalar_t, int SIZE, std::enable_if_t<!std::is_same_v<scalar_t, float>, int> = 0>
inline void sigmoid(float* __restrict__ out, const scalar_t* __restrict__ input) {
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;

  const fVec one = fVec(1.f);

  constexpr int kVecSize = bVec::size();
  for (int d = 0; d < SIZE; d += kVecSize) {
    bVec x_bvec = bVec::loadu(input + d);
    fVec x_fvec0, x_fvec1;
    std::tie(x_fvec0, x_fvec1) = at::vec::convert_to_float(x_bvec);

    x_fvec0 = one / (one + x_fvec0.neg().exp_u20());
    x_fvec1 = one / (one + x_fvec1.neg().exp_u20());

    x_fvec0.store(out + d);
    x_fvec1.store(out + d + fVec::size());
  }
}

template <typename scalar_t, int SIZE, std::enable_if_t<std::is_same_v<scalar_t, float>, int> = 0>
inline void sigmoid(float* __restrict__ out, const float* __restrict__ input) {
  using fVec = at::vec::Vectorized<float>;
  const fVec one = fVec(1.f);
  constexpr int kVecSize = fVec::size();
  for (int d = 0; d < SIZE; d += kVecSize) {
    fVec in_fvec = fVec::loadu(input + d);
    in_fvec = one / (one + in_fvec.neg().exp_u20());
    in_fvec.store(out + d);
  }
}

template <typename scalar_t, int NUM_EXPERTS>
void topk_sigmoid_kernel_impl(
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    const scalar_t* __restrict__ gating_output,
    const float* __restrict__ correction_bias,
    int64_t num_tokens,
    int64_t topk,
    bool renormalize) {
  using elem_t = std::pair<float, int32_t>;
  at::parallel_for(0, num_tokens, 0, [&](int64_t begin, int64_t end) {
    alignas(64) float scores[NUM_EXPERTS];
    alignas(64) elem_t queue[NUM_EXPERTS];

    for (int64_t i = begin; i < end; ++i) {
      const scalar_t* token_logits = gating_output + i * NUM_EXPERTS;

      if (correction_bias == nullptr) {
        at::vec::convert<scalar_t, float>(token_logits, scores, NUM_EXPERTS);
        for (int32_t expert = 0; expert < NUM_EXPERTS; ++expert) {
          queue[expert] = {scores[expert], expert};
        }
      } else {
        sigmoid<scalar_t, NUM_EXPERTS>(scores, token_logits);
        for (int32_t expert = 0; expert < NUM_EXPERTS; ++expert) {
          queue[expert] = {scores[expert] + correction_bias[expert], expert};
        }
      }

      std::partial_sort(queue, queue + topk, queue + NUM_EXPERTS, [](const elem_t& x, const elem_t& y) -> bool {
        return x.first > y.first;
      });

      float sum = 0.f;
      for (int64_t j = 0; j < topk; ++j) {
        int32_t expert_idx = queue[j].second;
        float weight = correction_bias == nullptr ? 1.f / (1.f + std::exp(-scores[expert_idx])) : scores[expert_idx];
        topk_weights[i * topk + j] = weight;
        topk_ids[i * topk + j] = expert_idx;
        sum += weight;
      }

      if (renormalize) {
        float scale = 1.f / sum;
        for (int64_t j = 0; j < topk; ++j) {
          topk_weights[i * topk + j] *= scale;
        }
      }
    }
  });
}

template <typename scalar_t, int NUM_EXPERTS>
void topk_softmax_kernel_impl(
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    const scalar_t* __restrict__ gating_output,
    const float* __restrict__ correction_bias,
    int64_t num_tokens,
    int64_t topk,
    bool renormalize) {
  const int64_t num_experts_per_group = NUM_EXPERTS;
  const bool use_correction_bias = correction_bias != nullptr;
  at::parallel_for(0, num_tokens, 0, [&](int64_t begin, int64_t end) {
    alignas(64) float scores[NUM_EXPERTS];
    using elem_t = std::pair<float, int32_t>;
    std::vector<elem_t> queue(num_experts_per_group);

    for (int64_t i = begin; i < end; ++i) {
      softmax<scalar_t, NUM_EXPERTS>(scores, gating_output + i * NUM_EXPERTS);

      for (int64_t e = 0; e < num_experts_per_group; ++e) {
        const float score = use_correction_bias ? scores[e] + correction_bias[e] : scores[e];
        queue[e] = {score, e};
      }

      std::partial_sort(queue.begin(), queue.begin() + topk, queue.end(), [](const elem_t& x, const elem_t& y) -> bool {
        return x.first > y.first;
      });

      for (int64_t j = 0; j < topk; ++j) {
        int32_t expert_idx = queue[j].second;
        topk_weights[i * topk + j] = scores[expert_idx];
        topk_ids[i * topk + j] = expert_idx;
      }

      if (renormalize) {
        float sum = 0.f;
        for (int64_t j = 0; j < topk; ++j) {
          sum += topk_weights[i * topk + j];
        }
        float scale = 1.f / sum;
        for (int64_t j = 0; j < topk; ++j) {
          topk_weights[i * topk + j] *= scale;
        }
      }
    }
  });
}

template <typename scalar_t>
void topk_sqrtsoftplus_kernel_impl(
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    const scalar_t* __restrict__ gating_output,
    const float* __restrict__ correction_bias,
    int64_t num_tokens,
    int64_t num_experts,
    int64_t row_stride,
    int64_t topk,
    bool renormalize) {
  using elem_t = std::pair<float, int32_t>;
  constexpr int64_t kMaxStackE = 512;
  const bool use_correction_bias = correction_bias != nullptr;
  const int64_t num_threads = std::max<int64_t>(1, at::get_num_threads());
  at::Tensor ws_scores, ws_queue;
  if (num_experts > kMaxStackE) {
    ws_scores = at::empty({num_threads, num_experts}, at::TensorOptions().dtype(at::kFloat));
    ws_queue = at::empty(
        {num_threads, num_experts * static_cast<int64_t>(sizeof(elem_t))}, at::TensorOptions().dtype(at::kByte));
  }

  at::parallel_for(0, num_tokens, 0, [&](int64_t begin, int64_t end) {
    alignas(64) float scores_stack[kMaxStackE];
    alignas(64) elem_t queue_stack[kMaxStackE];
    const int tid = at::get_thread_num();
    float* scores = (num_experts > kMaxStackE) ? (ws_scores.data_ptr<float>() + tid * num_experts) : scores_stack;
    elem_t* queue = (num_experts > kMaxStackE)
                        ? reinterpret_cast<elem_t*>(
                              ws_queue.data_ptr<uint8_t>() + tid * num_experts * static_cast<int64_t>(sizeof(elem_t)))
                        : queue_stack;

    for (int64_t i = begin; i < end; ++i) {
      sqrt_softplus<scalar_t>(scores, gating_output + i * row_stride, num_experts);
      for (int64_t e = 0; e < num_experts; ++e) {
        const float score = use_correction_bias ? scores[e] + correction_bias[e] : scores[e];
        queue[e] = {score, static_cast<int32_t>(e)};
      }
      // TODO: support DeepSeek-V4 (sqrtsoftplus_log1p=False) NaN-last ordering (-1e30) to match moe_fused_gate.
      std::partial_sort(queue, queue + topk, queue + num_experts, [](const elem_t& x, const elem_t& y) -> bool {
        const bool x_nan = std::isnan(x.first);
        const bool y_nan = std::isnan(y.first);
        if (x_nan != y_nan) {
          return x_nan;
        }
        if (x_nan) {
          return x.second < y.second;
        }
        return x.first != y.first ? (x.first > y.first) : (x.second < y.second);
      });
      float sum = 0.0f;
      for (int64_t j = 0; j < topk; ++j) {
        const int32_t expert_idx = queue[j].second;
        const float weight = scores[expert_idx];
        topk_ids[i * topk + j] = expert_idx;
        topk_weights[i * topk + j] = weight;
        sum += weight;
      }
      if (renormalize && sum > 0.0f) {
        const float scale = 1.0f / sum;
        for (int64_t j = 0; j < topk; ++j) {
          topk_weights[i * topk + j] *= scale;
        }
      }
    }
  });
}

template <typename scalar_t>
inline float router_dot_fp32_accum(
    const scalar_t* __restrict__ hidden_states, const float* __restrict__ router_weight, int64_t hidden_dim) {
  using fVec = at::vec::Vectorized<float>;
  constexpr int64_t kVecSize = fVec::size() * 2;
  fVec acc0 = fVec(0.f);
  fVec acc1 = fVec(0.f);
  int64_t k = 0;
  for (; k <= hidden_dim - kVecSize; k += kVecSize) {
    auto [x0, x1] = load_float_vec2(hidden_states + k);
    auto [w0, w1] = load_float_vec2(router_weight + k);
    acc0 += x0 * w0;
    acc1 += x1 * w1;
  }
  float acc = vec_reduce_sum(acc0 + acc1);
  for (; k < hidden_dim; ++k) {
    acc += static_cast<float>(hidden_states[k]) * router_weight[k];
  }
  return acc;
}

template <typename scalar_t>
void fused_moe_router_kernel_impl(
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    const scalar_t* __restrict__ hidden_states,
    const float* __restrict__ router_weight,
    const float* __restrict__ correction_bias,
    int64_t num_tokens,
    int64_t hidden_dim,
    int64_t num_experts,
    int64_t topk,
    float moe_softcapping) {
  using elem_t = std::pair<float, int32_t>;
  const bool use_softcap = moe_softcapping != 0.0f;
  const bool use_correction_bias = correction_bias != nullptr;

  constexpr int64_t kMaxExperts = 64;
  TORCH_CHECK(
      num_experts <= kMaxExperts && topk <= kMaxExperts,
      "fused_moe_router_cpu: num_experts/topk exceed stack capacity");

  at::parallel_for(0, num_tokens, 0, [&](int64_t begin, int64_t end) {
    alignas(64) float logits[kMaxExperts];
    alignas(64) elem_t queue[kMaxExperts];

    for (int64_t token = begin; token < end; ++token) {
      float max_logit = -std::numeric_limits<float>::infinity();
      const scalar_t* token_hidden = hidden_states + token * hidden_dim;

      for (int64_t expert = 0; expert < num_experts; ++expert) {
        float logit = router_dot_fp32_accum(token_hidden, router_weight + expert * hidden_dim, hidden_dim);
        if (use_softcap) {
          logit = std::tanh(logit / moe_softcapping) * moe_softcapping;
        }
        if (use_correction_bias) {
          logit += correction_bias[expert];
        }
        logits[expert] = logit;
        queue[expert] = {logit, static_cast<int32_t>(expert)};
        max_logit = std::max(max_logit, logit);
      }

      float inv_sum_exp = 0.0f;
      for (int64_t expert = 0; expert < num_experts; ++expert) {
        inv_sum_exp += std::exp(logits[expert] - max_logit);
      }
      inv_sum_exp = 1.0f / inv_sum_exp;

      std::partial_sort(queue, queue + topk, queue + num_experts, [](const elem_t& x, const elem_t& y) -> bool {
        return x.first > y.first;
      });

      for (int64_t k = 0; k < topk; ++k) {
        const int32_t expert = queue[k].second;
        topk_ids[token * topk + k] = expert;
        topk_weights[token * topk + k] = std::exp(logits[expert] - max_logit) * inv_sum_exp;
      }
    }
  });
}

template <typename param_t, int SIZE>
inline void
apply_bias(float* __restrict__ scores2, const float* __restrict__ scores, const param_t* __restrict__ bias) {
  using fVec = at::vec::Vectorized<float>;
  auto vec_size = fVec::size() * 2;
  int d = 0;
  for (; d <= SIZE - vec_size; d += vec_size) {
    fVec bias0, bias1, x0, x1;
    std::tie(bias0, bias1) = load_float_vec2(bias + d);
    std::tie(x0, x1) = load_float_vec2(scores + d);
    x0 = x0 + bias0;
    x1 = x1 + bias1;
    x0.store(scores2 + d);
    x1.store(scores2 + d + fVec::size());
  }
  for (; d < SIZE; d++) {
    scores2[d] = scores[d] + (float)bias[d];
  }
}

template <typename scalar_t, typename param_t, int NUM_EXPERTS>
void biased_grouped_topk_kernel_impl(
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    scalar_t* __restrict__ gating_output,
    const param_t* __restrict__ bias,
    float scaling_factor_value,
    int64_t num_tokens,
    int64_t num_groups,
    int64_t topk_group,
    int64_t topk,
    int64_t num_fused_shared_experts,
    float shared_expert_weight,
    bool renormalize) {
  using Vec = at::vec::Vectorized<float>;

  bool apply_scaling_factor = scaling_factor_value != 1.0f;
  const int64_t num_experts_per_group = NUM_EXPERTS / num_groups;
  // The fused shared expert (id == NUM_EXPERTS) is appended as the last slot below
  // and excluded from the routed-weight sum that renormalize/scaling reduce over.
  const int64_t routed_count = topk - num_fused_shared_experts;
  at::parallel_for(0, num_tokens, 0, [&](int64_t begin, int64_t end) {
    // scores: sigmoid
    alignas(64) float scores[NUM_EXPERTS];
    // scores for choice: sigmoid + bias
    alignas(64) float scores2[NUM_EXPERTS];

    using elem_t = std::pair<float, int32_t>;
    alignas(64) elem_t queue[NUM_EXPERTS];
    alignas(64) elem_t queue2[NUM_EXPERTS];

    for (int64_t i = begin; i < end; ++i) {
      // do sigmoid to get scores
      sigmoid<scalar_t, NUM_EXPERTS>(scores, gating_output + i * NUM_EXPERTS);
      apply_bias<param_t, NUM_EXPERTS>(scores2, scores, bias);

      for (int64_t g = 0; g < num_groups; ++g) {
        float top1 = -std::numeric_limits<float>::infinity();
        float top2 = -std::numeric_limits<float>::infinity();
        int32_t top1_idx = -1;
        int32_t top2_idx = -1;

        for (int64_t e = 0; e < num_experts_per_group; ++e) {
          int32_t expert_idx = g * num_experts_per_group + e;
          float v = scores2[expert_idx];

          if (v > top1 || (v == top1 && (top1_idx < 0 || expert_idx < top1_idx))) {
            top2 = top1;
            top2_idx = top1_idx;
            top1 = v;
            top1_idx = expert_idx;
          } else if (v > top2 || (v == top2 && (top2_idx < 0 || expert_idx < top2_idx))) {
            top2 = v;
            top2_idx = expert_idx;
          }
        }

        queue[g] = {top1 + top2, g};
      }

      // find group topk
      std::partial_sort(queue, queue + topk_group, queue + num_groups, [](const elem_t& x, const elem_t& y) -> bool {
        if (x.first != y.first) {
          return x.first > y.first;
        }
        return x.second < y.second;
      });

      for (int64_t g = 0; g < topk_group; ++g) {
        int32_t group_idx = queue[g].second;
        for (int64_t e = 0; e < num_experts_per_group; ++e) {
          int32_t expert_idx = group_idx * num_experts_per_group + e;
          queue2[g * num_experts_per_group + e] = {scores2[expert_idx], expert_idx};
        }
      }

      // find global topk
      std::partial_sort(
          queue2,
          queue2 + routed_count,
          queue2 + topk_group * num_experts_per_group,
          [](const elem_t& x, const elem_t& y) -> bool {
            if (x.first != y.first) {
              return x.first > y.first;
            }
            return x.second < y.second;
          });

      for (int64_t j = 0; j < routed_count; ++j) {
        int32_t index = queue2[j].second;
        topk_ids[i * topk + j] = index;
        topk_weights[i * topk + j] = scores[index];
      }

      if (renormalize || apply_scaling_factor) {
        float scale = scaling_factor_value;
        if (renormalize) {
          float sum = at::vec::reduce_all<float>(
              [](const Vec& lhs, const Vec& rhs) { return lhs + rhs; }, topk_weights + i * topk, routed_count);
          scale /= sum;
        }
        const Vec scale_vec(scale);
        at::vec::map<float>(
            [scale_vec](Vec weights) { return weights * scale_vec; },
            topk_weights + i * topk,
            topk_weights + i * topk,
            routed_count);
      }
      if (num_fused_shared_experts > 0) {
        const int64_t shared_pos = i * topk + topk - 1;
        topk_ids[shared_pos] = static_cast<int32_t>(NUM_EXPERTS);
        topk_weights[shared_pos] = shared_expert_weight;
      }
    }
  });
}

#define LAUNCH_GROUPED_TOPK_KERNEL(NE)    \
  grouped_topk_kernel_impl<scalar_t, NE>( \
      topk_weights.data_ptr<float>(),     \
      topk_ids.data_ptr<int32_t>(),       \
      gating_output.data_ptr<scalar_t>(), \
      num_tokens,                         \
      topk,                               \
      num_expert_group,                   \
      topk_group,                         \
      renormalize);

#define LAUNCH_TOPK_SIGMOID_KERNEL(NE)    \
  topk_sigmoid_kernel_impl<scalar_t, NE>( \
      topk_weights.data_ptr<float>(),     \
      topk_ids.data_ptr<int32_t>(),       \
      gating_output.data_ptr<scalar_t>(), \
      correction_bias_ptr,                \
      num_tokens,                         \
      topk,                               \
      renormalize);

#define LAUNCH_TOPK_SOFTMAX_KERNEL(NE)    \
  topk_softmax_kernel_impl<scalar_t, NE>( \
      topk_weights.data_ptr<float>(),     \
      topk_ids.data_ptr<int32_t>(),       \
      gating_output.data_ptr<scalar_t>(), \
      correction_bias_ptr,                \
      num_tokens,                         \
      topk,                               \
      renormalize);

#define LAUNCH_FUSED_MOE_ROUTER_KERNEL()  \
  fused_moe_router_kernel_impl<scalar_t>( \
      topk_weights.data_ptr<float>(),     \
      topk_ids.data_ptr<int32_t>(),       \
      hidden_states.data_ptr<scalar_t>(), \
      gating_output.data_ptr<float>(),    \
      correction_bias_ptr,                \
      num_tokens,                         \
      hidden_dim,                         \
      num_experts,                        \
      topk,                               \
      moe_softcapping);

#define LAUNCH_BIASED_GROUPED_TOPK_KERNEL(NE)             \
  biased_grouped_topk_kernel_impl<scalar_t, param_t, NE>( \
      topk_weights.data_ptr<float>(),                     \
      topk_ids.data_ptr<int32_t>(),                       \
      gating_output.data_ptr<scalar_t>(),                 \
      correction_bias.data_ptr<param_t>(),                \
      scaling_factor_value,                               \
      num_tokens,                                         \
      num_expert_group,                                   \
      topk_group,                                         \
      topk,                                               \
      num_fused_shared_experts,                           \
      shared_expert_weight,                               \
      renormalize);

}  // anonymous namespace

std::tuple<at::Tensor, at::Tensor> topk_sigmoid_cpu(
    at::Tensor& hidden_states,
    at::Tensor& gating_output,
    int64_t topk,
    bool renormalize,
    const std::optional<at::Tensor>& correction_bias) {
  CHECK_INPUT(gating_output);

  const auto st = gating_output.scalar_type();

  int64_t num_tokens = hidden_states.size(0);
  int64_t num_experts = gating_output.size(1);
  TORCH_CHECK(gating_output.size(0) == num_tokens, "Number of tokens mismatch");
  TORCH_CHECK(topk > 0 && topk <= num_experts, "topk must satisfy 0 < topk <= num_experts");
  const float* correction_bias_ptr = nullptr;
  if (correction_bias.has_value()) {
    const auto& correction_bias_tensor = correction_bias.value();
    CHECK_INPUT_SHAPE_DTYPE<false>(correction_bias_tensor, {num_experts}, at::kFloat);
    correction_bias_ptr = correction_bias_tensor.data_ptr<float>();
  }
  at::Tensor topk_weights = at::empty({num_tokens, topk}, hidden_states.options().dtype(at::kFloat));
  at::Tensor topk_ids = at::empty({num_tokens, topk}, hidden_states.options().dtype(at::kInt));

  AT_DISPATCH_REDUCED_FLOATING_TYPES_AND(at::kFloat, st, "topk_sigmoid_kernel", [&] {
    switch (num_experts) {
      case 1:
        LAUNCH_TOPK_SIGMOID_KERNEL(1);
        break;
      case 2:
        LAUNCH_TOPK_SIGMOID_KERNEL(2);
        break;
      case 4:
        LAUNCH_TOPK_SIGMOID_KERNEL(4);
        break;
      case 8:
        LAUNCH_TOPK_SIGMOID_KERNEL(8);
        break;
      case 16:
        LAUNCH_TOPK_SIGMOID_KERNEL(16);
        break;
      case 32:
        LAUNCH_TOPK_SIGMOID_KERNEL(32);
        break;
      case 64:
        LAUNCH_TOPK_SIGMOID_KERNEL(64);
        break;
      case 128:
        LAUNCH_TOPK_SIGMOID_KERNEL(128);
        break;
      case 160:
        LAUNCH_TOPK_SIGMOID_KERNEL(160);
        break;
      case 192:
        LAUNCH_TOPK_SIGMOID_KERNEL(192);
        break;
      case 256:
        LAUNCH_TOPK_SIGMOID_KERNEL(256);
        break;
      case 288:
        LAUNCH_TOPK_SIGMOID_KERNEL(288);
        break;
      case 384:
        LAUNCH_TOPK_SIGMOID_KERNEL(384);
        break;
      case 512:
        LAUNCH_TOPK_SIGMOID_KERNEL(512);
        break;
      default:
        TORCH_CHECK(false, "Unexpected num_experts: ", num_experts);
    }
  });
  return std::make_tuple(topk_weights, topk_ids);
}

std::tuple<at::Tensor, at::Tensor> topk_softmax_cpu(
    at::Tensor& hidden_states,
    at::Tensor& gating_output,
    int64_t topk,
    bool renormalize,
    const std::optional<at::Tensor>& correction_bias) {
  CHECK_INPUT(gating_output);

  const auto st = gating_output.scalar_type();

  int64_t num_tokens = hidden_states.size(0);
  int64_t num_experts = gating_output.size(1);
  TORCH_CHECK(gating_output.size(0) == num_tokens, "Number of tokens mismatch");
  TORCH_CHECK(topk > 0 && topk <= num_experts, "topk must satisfy 0 < topk <= num_experts");
  const float* correction_bias_ptr = nullptr;
  if (correction_bias.has_value()) {
    const auto& correction_bias_tensor = correction_bias.value();
    CHECK_INPUT_SHAPE_DTYPE<false>(correction_bias_tensor, {num_experts}, at::kFloat);
    correction_bias_ptr = correction_bias_tensor.data_ptr<float>();
  }

  at::Tensor topk_weights = at::empty({num_tokens, topk}, hidden_states.options().dtype(at::kFloat));
  at::Tensor topk_ids = at::empty({num_tokens, topk}, hidden_states.options().dtype(at::kInt));

  AT_DISPATCH_REDUCED_FLOATING_TYPES_AND(at::kFloat, st, "topk_softmax_cpu", [&] {
    switch (num_experts) {
      case 1:
        LAUNCH_TOPK_SOFTMAX_KERNEL(1);
        break;
      case 2:
        LAUNCH_TOPK_SOFTMAX_KERNEL(2);
        break;
      case 4:
        LAUNCH_TOPK_SOFTMAX_KERNEL(4);
        break;
      case 8:
        LAUNCH_TOPK_SOFTMAX_KERNEL(8);
        break;
      case 16:
        LAUNCH_TOPK_SOFTMAX_KERNEL(16);
        break;
      case 32:
        LAUNCH_TOPK_SOFTMAX_KERNEL(32);
        break;
      case 64:
        LAUNCH_TOPK_SOFTMAX_KERNEL(64);
        break;
      case 128:
        LAUNCH_TOPK_SOFTMAX_KERNEL(128);
        break;
      case 160:
        LAUNCH_TOPK_SOFTMAX_KERNEL(160);
        break;
      case 192:
        LAUNCH_TOPK_SOFTMAX_KERNEL(192);
        break;
      case 256:
        LAUNCH_TOPK_SOFTMAX_KERNEL(256);
        break;
      case 288:
        LAUNCH_TOPK_SOFTMAX_KERNEL(288);
        break;
      case 384:
        LAUNCH_TOPK_SOFTMAX_KERNEL(384);
        break;
      case 512:
        LAUNCH_TOPK_SOFTMAX_KERNEL(512);
        break;
      case 2560:
        LAUNCH_TOPK_SOFTMAX_KERNEL(2560);
        break;
      default:
        TORCH_CHECK(false, "Unexpected num_experts: ", num_experts);
    }
  });
  return std::make_tuple(topk_weights, topk_ids);
}

std::tuple<at::Tensor, at::Tensor> fused_moe_router_cpu(
    double moe_softcapping,
    at::Tensor& hidden_states,
    at::Tensor& gating_output,
    int64_t topk,
    bool renormalize,
    const std::optional<at::Tensor>& correction_bias) {
  TORCH_CHECK(!renormalize, "fused_moe_router_cpu: renormalize is not supported");
  CHECK_INPUT(hidden_states);
  CHECK_INPUT(gating_output);

  CHECK_DIM(2, hidden_states);
  CHECK_DIM(2, gating_output);
  TORCH_CHECK(gating_output.scalar_type() == at::kFloat, "fused_moe_router_cpu: gating_output must be float32");

  const auto st = hidden_states.scalar_type();
  const int64_t num_tokens = hidden_states.size(0);
  const int64_t hidden_dim = hidden_states.size(1);
  const int64_t num_experts = gating_output.size(0);
  TORCH_CHECK(gating_output.size(1) == hidden_dim, "fused_moe_router_cpu: hidden dimension mismatch");
  TORCH_CHECK(topk > 0 && topk <= num_experts, "fused_moe_router_cpu: topk must satisfy 0 < topk <= num_experts");

  const float* correction_bias_ptr = nullptr;
  if (correction_bias.has_value()) {
    const auto& correction_bias_tensor = correction_bias.value();
    CHECK_INPUT_SHAPE_DTYPE<false>(correction_bias_tensor, {num_experts}, at::kFloat);
    correction_bias_ptr = correction_bias_tensor.data_ptr<float>();
  }

  at::Tensor topk_weights = at::empty({num_tokens, topk}, hidden_states.options().dtype(at::kFloat));
  at::Tensor topk_ids = at::empty({num_tokens, topk}, hidden_states.options().dtype(at::kInt));

  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "fused_moe_router_cpu", [&] { LAUNCH_FUSED_MOE_ROUTER_KERNEL(); });
  return std::make_tuple(topk_weights, topk_ids);
}

// grouped topk for DeepSeek V2
std::tuple<at::Tensor, at::Tensor> grouped_topk_cpu(
    at::Tensor& hidden_states,
    at::Tensor& gating_output,
    int64_t topk,
    bool renormalize,
    int64_t num_expert_group,
    int64_t topk_group,
    int64_t num_fused_shared_experts,
    std::optional<double> routed_scaling_factor,
    std::optional<at::Tensor> num_token_non_padded) {
  // TODO: Will support num_fused_shared_experts, routed_scaling_factor and num_token_non_padded.
  // For now, we just check them as default value.
  TORCH_CHECK(
      num_fused_shared_experts == 0,
      "num_fused_shared_experts must be 0 default value, got: ",
      num_fused_shared_experts);
  TORCH_CHECK(
      !routed_scaling_factor.has_value() || routed_scaling_factor.value() == 1.0f,
      "routed_scaling_factor must be None or 1.0f default value, got: ",
      routed_scaling_factor.value());
  TORCH_CHECK(
      !num_token_non_padded.has_value(),
      "num_token_non_padded must be None default value, got: ",
      num_token_non_padded.value());

  CHECK_INPUT(gating_output);

  const auto st = hidden_states.scalar_type();
  CHECK_EQ(gating_output.scalar_type(), st);

  int64_t num_tokens = hidden_states.size(0);
  int64_t num_experts = gating_output.size(1);
  TORCH_CHECK(gating_output.size(0) == num_tokens, "Number of tokens mismatch");
  at::Tensor topk_weights = at::empty({num_tokens, topk}, hidden_states.options().dtype(at::kFloat));
  at::Tensor topk_ids = at::empty({num_tokens, topk}, hidden_states.options().dtype(at::kInt));

  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "grouped_topk_kernel", [&] {
    switch (num_experts) {
      case 1:
        LAUNCH_GROUPED_TOPK_KERNEL(1);
        break;
      case 2:
        LAUNCH_GROUPED_TOPK_KERNEL(2);
        break;
      case 4:
        LAUNCH_GROUPED_TOPK_KERNEL(4);
        break;
      case 8:
        LAUNCH_GROUPED_TOPK_KERNEL(8);
        break;
      case 16:
        LAUNCH_GROUPED_TOPK_KERNEL(16);
        break;
      case 32:
        LAUNCH_GROUPED_TOPK_KERNEL(32);
        break;
      case 64:
        LAUNCH_GROUPED_TOPK_KERNEL(64);
        break;
      case 128:
        LAUNCH_GROUPED_TOPK_KERNEL(128);
        break;
      case 160:
        LAUNCH_GROUPED_TOPK_KERNEL(160);
        break;
      case 256:
        LAUNCH_GROUPED_TOPK_KERNEL(256);
        break;
      default:
        TORCH_CHECK(false, "Unexpected num_experts: ", num_experts);
    }
  });
  return std::make_tuple(topk_weights, topk_ids);
}

// biased grouped topk DeepSeek V3/R1, GLM-4.5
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
    double shared_expert_weight) {
  // TODO: Will support num_token_non_padded.
  TORCH_CHECK(
      num_fused_shared_experts == 0 || num_fused_shared_experts == 1,
      "num_fused_shared_experts must be 0 or 1, got: ",
      num_fused_shared_experts);
  TORCH_CHECK(
      !num_token_non_padded.has_value(),
      "num_token_non_padded must be None default value, got: ",
      num_token_non_padded.value());

  CHECK_INPUT(gating_output);
  CHECK_INPUT(correction_bias);

  const auto st = gating_output.scalar_type();
  int64_t num_tokens = hidden_states.size(0);
  int64_t num_experts = gating_output.size(1);
  TORCH_CHECK(gating_output.size(0) == num_tokens, "Number of tokens mismatch");
  TORCH_CHECK(correction_bias.numel() == num_experts, "Bias shape mismatch");
  TORCH_CHECK(
      num_expert_group > 0 && num_experts % num_expert_group == 0 && num_experts / num_expert_group >= 2,
      "num_expert_group must divide num_experts with at least two experts per group");
  TORCH_CHECK(
      topk_group > 0 && topk_group <= num_expert_group, "topk_group must satisfy 0 < topk_group <= num_expert_group");
  TORCH_CHECK(topk > num_fused_shared_experts, "topk must be greater than num_fused_shared_experts");
  TORCH_CHECK(
      topk - num_fused_shared_experts <= topk_group * (num_experts / num_expert_group),
      "routed topk exceeds the number of experts in the selected groups");
  at::Tensor topk_weights = at::empty({num_tokens, topk}, hidden_states.options().dtype(at::kFloat));
  at::Tensor topk_ids = at::empty({num_tokens, topk}, hidden_states.options().dtype(at::kInt));
  float scaling_factor_value = routed_scaling_factor.has_value() ? routed_scaling_factor.value() : 1.0f;

  CPU_DISPATCH_FLOATING_TYPES_EXT(st, correction_bias.scalar_type(), "biased_grouped_topk_kernel", [&] {
    switch (num_experts) {
      case 128:
        LAUNCH_BIASED_GROUPED_TOPK_KERNEL(128);
        break;
      case 160:
        LAUNCH_BIASED_GROUPED_TOPK_KERNEL(160);
        break;
      case 192:
        LAUNCH_BIASED_GROUPED_TOPK_KERNEL(192);
        break;
      case 256:
        LAUNCH_BIASED_GROUPED_TOPK_KERNEL(256);
        break;
      case 384:
        LAUNCH_BIASED_GROUPED_TOPK_KERNEL(384);
        break;
      case 512:
        LAUNCH_BIASED_GROUPED_TOPK_KERNEL(512);
        break;
      default:
        TORCH_CHECK(false, "Unexpected num_experts: ", num_experts);
    }
  });
  return std::make_tuple(topk_weights, topk_ids);
}

std::tuple<at::Tensor, at::Tensor> topk_sqrtsoftplus_cpu(
    const at::Tensor& hidden_states,
    const at::Tensor& gating_output,
    int64_t topk,
    bool renormalize,
    const std::optional<at::Tensor>& correction_bias) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(gating_output);
  CHECK_DIM(2, gating_output);
  const int64_t num_tokens = hidden_states.size(0);
  const int64_t num_experts = gating_output.size(1);
  TORCH_CHECK(gating_output.size(0) == num_tokens, "Number of tokens mismatch");
  TORCH_CHECK(topk > 0 && topk <= num_experts, "topk must satisfy 0 < topk <= num_experts");

  at::Tensor topk_weights = at::empty({num_tokens, topk}, hidden_states.options().dtype(at::kFloat));
  at::Tensor topk_ids = at::empty({num_tokens, topk}, hidden_states.options().dtype(at::kInt));

  at::Tensor correction_bias_f;
  const float* correction_bias_ptr = nullptr;
  if (correction_bias.has_value()) {
    CHECK_EQ(correction_bias->numel(), num_experts);
    correction_bias_f = correction_bias->to(at::kFloat).contiguous();
    correction_bias_ptr = correction_bias_f.const_data_ptr<float>();
  }

  AT_DISPATCH_REDUCED_FLOATING_TYPES_AND(at::kFloat, gating_output.scalar_type(), "topk_sqrtsoftplus_cpu", [&] {
    topk_sqrtsoftplus_kernel_impl<scalar_t>(
        topk_weights.data_ptr<float>(),
        topk_ids.data_ptr<int32_t>(),
        gating_output.const_data_ptr<scalar_t>(),
        correction_bias_ptr,
        num_tokens,
        num_experts,
        gating_output.stride(0),
        topk,
        renormalize);
  });

  return std::make_tuple(topk_weights, topk_ids);
}
