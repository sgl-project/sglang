#include "common.h"
#include "vec.h"

// [NB]: CPU MoE Top-K Kernels
//
//  * Routing kernels take runtime num_experts (no switch/template explosion)
//    and dispatch stack scratch capacity across tiers (256 / 512 / 1024, with
//    per-thread heap fallback for E > 1024).
//  * parallel_for(..., threshold) skips OpenMP fork/join on small decode
//    batches without throttling thread count on larger batches.
//  * Small top-k (k <= 16) uses AVX-512 threshold-filtered insertion instead of
//    constructing pair queues + std::partial_sort; sigmoid_with_bias and
//    group_top2_sum fuse passes to reduce L1 traffic.
//  * fused_moe_router_cpu uses register-tiled AVX-512 tinygemm_kernel_nt
//    (ROWS x COLS up to 4x4) for the BF16/FP16 x FP32 router GEMM.

namespace {

using elem_t = std::pair<float, int32_t>;

constexpr int64_t kTopkParallelThreshold = 4096;      // num_tokens * num_experts
constexpr int64_t kRouterParallelThreshold = 131072;  // num_tokens * num_experts * hidden_dim

template <typename T, int64_t kMaxStackE>
struct ScratchBuf {
  alignas(64) T stack[kMaxStackE > 0 ? kMaxStackE : 1];
  std::vector<T> heap;

  inline T* get(int64_t size) {
    if constexpr (kMaxStackE > 0) {
      return stack;
    } else {
      heap.resize(size);
      return heap.data();
    }
  }
};

#define DISPATCH_STACK_SIZE(NUM_EXPERTS, STACK_SIZE, ...) \
  [&] {                                                   \
    if ((NUM_EXPERTS) <= 256) {                           \
      constexpr int64_t STACK_SIZE = 256;                 \
      return __VA_ARGS__();                               \
    } else if ((NUM_EXPERTS) <= 512) {                    \
      constexpr int64_t STACK_SIZE = 512;                 \
      return __VA_ARGS__();                               \
    } else if ((NUM_EXPERTS) <= 1024) {                   \
      constexpr int64_t STACK_SIZE = 1024;                \
      return __VA_ARGS__();                               \
    } else {                                              \
      constexpr int64_t STACK_SIZE = 0;                   \
      return __VA_ARGS__();                               \
    }                                                     \
  }()

// Fast top-k selector for small k (k <= 16): avoids pair-queue construction and
// std::partial_sort via AVX-512 threshold filtering.
struct SmallTopK {
  static constexpr int64_t kMaxK = 16;
  float vals[kMaxK];
  int32_t ids[kMaxK];
  int64_t k;
  int64_t count;
  float thresh;

  inline void init(int64_t topk) {
    k = topk;
    count = 0;
    thresh = -std::numeric_limits<float>::infinity();
  }

  inline void insert(float val, int32_t id) {
    if (count < k) {
      int64_t pos = count++;
      while (pos > 0 && val > vals[pos - 1]) {
        vals[pos] = vals[pos - 1];
        ids[pos] = ids[pos - 1];
        --pos;
      }
      vals[pos] = val;
      ids[pos] = id;
      if (count == k) {
        thresh = vals[k - 1];
      }
    } else if (val > thresh) {
      int64_t pos = k - 1;
      while (pos > 0 && val > vals[pos - 1]) {
        vals[pos] = vals[pos - 1];
        ids[pos] = ids[pos - 1];
        --pos;
      }
      vals[pos] = val;
      ids[pos] = id;
      thresh = vals[k - 1];
    }
  }

  inline void scan_contiguous(const float* __restrict__ scores, int64_t len, int32_t base_id) {
    int64_t e = 0;
    while (count < k && e < len) {
      insert(scores[e], base_id + static_cast<int32_t>(e));
      ++e;
    }
#if defined(CPU_CAPABILITY_AVX512)
    for (; e + 16 <= len; e += 16) {
      __m512 v = _mm512_loadu_ps(scores + e);
      __mmask16 mask = _mm512_cmp_ps_mask(v, _mm512_set1_ps(thresh), _CMP_GT_OQ);
      while (mask) {
        int lane = __builtin_ctz(mask);
        mask &= mask - 1;
        insert(scores[e + lane], base_id + static_cast<int32_t>(e + lane));
      }
    }
#endif
    for (; e < len; ++e) {
      if (scores[e] > thresh) {
        insert(scores[e], base_id + static_cast<int32_t>(e));
      }
    }
  }
};

inline void select_topk_ids(
    int32_t* __restrict__ out_ids,
    const float* __restrict__ scores,
    int64_t num_experts,
    int64_t topk,
    elem_t* __restrict__ queue_buf) {
  if (topk <= SmallTopK::kMaxK) {
    SmallTopK sel;
    sel.init(topk);
    sel.scan_contiguous(scores, num_experts, 0);
    for (int64_t j = 0; j < topk; ++j) {
      out_ids[j] = sel.ids[j];
    }
  } else {
    for (int64_t e = 0; e < num_experts; ++e) {
      queue_buf[e] = {scores[e], static_cast<int32_t>(e)};
    }
    std::partial_sort(
        queue_buf, queue_buf + topk, queue_buf + num_experts, [](const elem_t& x, const elem_t& y) -> bool {
          return x.first > y.first;
        });
    for (int64_t j = 0; j < topk; ++j) {
      out_ids[j] = queue_buf[j].second;
    }
  }
}

inline float group_max(const float* __restrict__ ptr, int64_t len) {
  using fVec = at::vec::Vectorized<float>;
  constexpr int64_t kFVec = fVec::size();
  fVec vmax(-std::numeric_limits<float>::infinity());
  int64_t e = 0;
  for (; e + kFVec <= len; e += kFVec) {
    vmax = at::vec::maximum(vmax, fVec::loadu(ptr + e));
  }
  float gmax = vec_reduce_max(vmax);
  for (; e < len; ++e) {
    gmax = std::max(gmax, ptr[e]);
  }
  return gmax;
}

inline float group_top2_sum(const float* __restrict__ ptr, int64_t len) {
  float max1 = -std::numeric_limits<float>::infinity();
  float max2 = -std::numeric_limits<float>::infinity();
  int64_t e = 0;
#if defined(CPU_CAPABILITY_AVX512)
  for (; e + 16 <= len; e += 16) {
    __m512 v = _mm512_loadu_ps(ptr + e);
    __mmask16 mask = _mm512_cmp_ps_mask(v, _mm512_set1_ps(max2), _CMP_GT_OQ);
    while (mask) {
      int lane = __builtin_ctz(mask);
      mask &= mask - 1;
      const float val = ptr[e + lane];
      if (val > max1) {
        max2 = max1;
        max1 = val;
      } else if (val > max2) {
        max2 = val;
      }
    }
  }
#endif
  for (; e < len; ++e) {
    const float val = ptr[e];
    if (val > max1) {
      max2 = max1;
      max1 = val;
    } else if (val > max2) {
      max2 = val;
    }
  }
  return max1 + max2;
}

template <typename scalar_t>
inline void softmax(float* __restrict__ out, const scalar_t* __restrict__ input, int64_t size) {
  using fVec = at::vec::Vectorized<float>;
  constexpr int64_t kFVec = fVec::size();
  constexpr int64_t kVecSize = 2 * kFVec;

  // step 1: convert to fp32 and get max
  fVec max0(-std::numeric_limits<float>::infinity());
  fVec max1(-std::numeric_limits<float>::infinity());
  int64_t d = 0;
  for (; d + kVecSize <= size; d += kVecSize) {
    auto [x0, x1] = load_float_vec2(input + d);
    max0 = at::vec::maximum(max0, x0);
    max1 = at::vec::maximum(max1, x1);
    x0.store(out + d);
    x1.store(out + d + kFVec);
  }
  float max_val = vec_reduce_max(at::vec::maximum(max0, max1));
  for (; d < size; ++d) {
    const float x = static_cast<float>(input[d]);
    out[d] = x;
    max_val = std::max(max_val, x);
  }

  // step 2: sum of (x - max).exp()
  const fVec max_fvec(max_val);
  fVec sum0(0.f);
  fVec sum1(0.f);
  d = 0;
  for (; d + kVecSize <= size; d += kVecSize) {
    fVec e0 = (fVec::loadu(out + d) - max_fvec).exp_u20();
    fVec e1 = (fVec::loadu(out + d + kFVec) - max_fvec).exp_u20();
    sum0 += e0;
    sum1 += e1;
    e0.store(out + d);
    e1.store(out + d + kFVec);
  }
  float sum_val = vec_reduce_sum(sum0 + sum1);
  for (; d < size; ++d) {
    const float e = std::exp(out[d] - max_val);
    out[d] = e;
    sum_val += e;
  }

  // step 3: x * (1 / sum)
  const float inv_sum = 1.f / sum_val;
  const fVec inv_sum_vec(inv_sum);
  d = 0;
  for (; d + kVecSize <= size; d += kVecSize) {
    (fVec::loadu(out + d) * inv_sum_vec).store(out + d);
    (fVec::loadu(out + d + kFVec) * inv_sum_vec).store(out + d + kFVec);
  }
  for (; d < size; ++d) {
    out[d] *= inv_sum;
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

template <typename scalar_t, int64_t kMaxStackE>
void grouped_topk_kernel_impl(
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    const scalar_t* __restrict__ gating_output,
    int64_t num_tokens,
    int64_t num_experts,
    int64_t row_stride,
    int64_t topk,
    int64_t num_groups,
    int64_t topk_group,
    bool renormalize) {
  const int64_t num_experts_per_group = num_experts / num_groups;
  const int64_t threshold = div_up(kTopkParallelThreshold, num_experts);

  parallel_for(
      num_tokens,
      [&](int64_t begin, int64_t end) {
        ScratchBuf<float, kMaxStackE> scores_buf;
        ScratchBuf<elem_t, kMaxStackE> queue_buf;
        float* scores = scores_buf.get(num_experts);
        elem_t* queue = queue_buf.get(num_experts);

        for (int64_t i = begin; i < end; ++i) {
          softmax<scalar_t>(scores, gating_output + i * row_stride, num_experts);

          int32_t* out_ids = topk_ids + i * topk;
          float* out_weights = topk_weights + i * topk;

          if (num_groups == 1) {
            select_topk_ids(out_ids, scores, num_experts, topk, queue);
          } else {
            int32_t selected_groups_stack[SmallTopK::kMaxK];
            const int32_t* selected_groups = selected_groups_stack;
            if (topk_group <= SmallTopK::kMaxK) {
              SmallTopK gsel;
              gsel.init(topk_group);
              for (int64_t g = 0; g < num_groups; ++g) {
                gsel.insert(
                    group_max(scores + g * num_experts_per_group, num_experts_per_group), static_cast<int32_t>(g));
              }
              for (int64_t g = 0; g < topk_group; ++g) {
                selected_groups_stack[g] = gsel.ids[g];
              }
            } else {
              for (int64_t g = 0; g < num_groups; ++g) {
                queue[g] = {
                    group_max(scores + g * num_experts_per_group, num_experts_per_group), static_cast<int32_t>(g)};
              }
              std::partial_sort(
                  queue, queue + topk_group, queue + num_groups, [](const elem_t& x, const elem_t& y) -> bool {
                    return x.first > y.first;
                  });
            }

            if (topk <= SmallTopK::kMaxK) {
              SmallTopK sel;
              sel.init(topk);
              for (int64_t g = 0; g < topk_group; ++g) {
                const int32_t gidx = (topk_group <= SmallTopK::kMaxK) ? selected_groups[g] : queue[g].second;
                const int32_t base = gidx * static_cast<int32_t>(num_experts_per_group);
                sel.scan_contiguous(scores + base, num_experts_per_group, base);
              }
              for (int64_t j = 0; j < topk; ++j) {
                out_ids[j] = sel.ids[j];
              }
            } else {
              const int64_t cand = topk_group * num_experts_per_group;
              std::vector<int32_t> gids;
              if (topk_group > SmallTopK::kMaxK) {
                gids.resize(topk_group);
                for (int64_t g = 0; g < topk_group; ++g) {
                  gids[g] = queue[g].second;
                }
                selected_groups = gids.data();
              }
              for (int64_t g = 0; g < topk_group; ++g) {
                const int32_t base = selected_groups[g] * static_cast<int32_t>(num_experts_per_group);
                for (int64_t e = 0; e < num_experts_per_group; ++e) {
                  queue[g * num_experts_per_group + e] = {scores[base + e], base + static_cast<int32_t>(e)};
                }
              }
              std::partial_sort(queue, queue + topk, queue + cand, [](const elem_t& x, const elem_t& y) -> bool {
                return x.first > y.first;
              });
              for (int64_t j = 0; j < topk; ++j) {
                out_ids[j] = queue[j].second;
              }
            }
          }

          float sum = 0.f;
          for (int64_t j = 0; j < topk; ++j) {
            const float w = scores[out_ids[j]];
            out_weights[j] = w;
            sum += w;
          }
          if (renormalize) {
            const float scale = 1.f / sum;
            for (int64_t j = 0; j < topk; ++j) {
              out_weights[j] *= scale;
            }
          }
        }
      },
      threshold);
}

template <typename scalar_t, typename param_t>
inline void sigmoid_with_bias(
    float* __restrict__ scores,
    float* __restrict__ scores_biased,
    const scalar_t* __restrict__ input,
    const param_t* __restrict__ bias,
    int64_t size) {
  using fVec = at::vec::Vectorized<float>;
  constexpr int64_t kFVec = fVec::size();
  constexpr int64_t kVecSize = 2 * kFVec;
  const fVec one(1.f);

  int64_t d = 0;
  for (; d + kVecSize <= size; d += kVecSize) {
    auto [x0, x1] = load_float_vec2(input + d);
    auto [b0, b1] = load_float_vec2(bias + d);
    fVec s0 = one / (one + x0.neg().exp_u20());
    fVec s1 = one / (one + x1.neg().exp_u20());
    s0.store(scores + d);
    s1.store(scores + d + kFVec);
    (s0 + b0).store(scores_biased + d);
    (s1 + b1).store(scores_biased + d + kFVec);
  }
  for (; d < size; ++d) {
    const float s = 1.f / (1.f + std::exp(-static_cast<float>(input[d])));
    scores[d] = s;
    scores_biased[d] = s + static_cast<float>(bias[d]);
  }
}

template <typename scalar_t, int64_t kMaxStackE>
void topk_sigmoid_kernel_impl(
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    const scalar_t* __restrict__ gating_output,
    const float* __restrict__ correction_bias,
    int64_t num_tokens,
    int64_t num_experts,
    int64_t row_stride,
    int64_t topk,
    bool renormalize) {
  const bool use_bias = correction_bias != nullptr;
  const int64_t threshold = div_up(kTopkParallelThreshold, num_experts);

  parallel_for(
      num_tokens,
      [&](int64_t begin, int64_t end) {
        ScratchBuf<float, kMaxStackE> scores_buf;
        ScratchBuf<float, kMaxStackE> scores2_buf;
        ScratchBuf<elem_t, kMaxStackE> queue_buf;
        float* scores = scores_buf.get(num_experts);
        float* scores2 = use_bias ? scores2_buf.get(num_experts) : nullptr;
        elem_t* queue = (topk > SmallTopK::kMaxK) ? queue_buf.get(num_experts) : nullptr;

        for (int64_t i = begin; i < end; ++i) {
          const scalar_t* token_logits = gating_output + i * row_stride;
          int32_t* out_ids = topk_ids + i * topk;
          float* out_weights = topk_weights + i * topk;

          if (!use_bias) {
            at::vec::convert<scalar_t, float>(token_logits, scores, num_experts);
            select_topk_ids(out_ids, scores, num_experts, topk, queue);
            float sum = 0.f;
            for (int64_t j = 0; j < topk; ++j) {
              const float w = 1.f / (1.f + std::exp(-scores[out_ids[j]]));
              out_weights[j] = w;
              sum += w;
            }
            if (renormalize) {
              const float scale = 1.f / sum;
              for (int64_t j = 0; j < topk; ++j) {
                out_weights[j] *= scale;
              }
            }
          } else {
            sigmoid_with_bias<scalar_t, float>(scores, scores2, token_logits, correction_bias, num_experts);
            select_topk_ids(out_ids, scores2, num_experts, topk, queue);
            float sum = 0.f;
            for (int64_t j = 0; j < topk; ++j) {
              const float w = scores[out_ids[j]];
              out_weights[j] = w;
              sum += w;
            }
            if (renormalize) {
              const float scale = 1.f / sum;
              for (int64_t j = 0; j < topk; ++j) {
                out_weights[j] *= scale;
              }
            }
          }
        }
      },
      threshold);
}

template <typename scalar_t, int64_t kMaxStackE>
void topk_softmax_kernel_impl(
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    const scalar_t* __restrict__ gating_output,
    const float* __restrict__ correction_bias,
    int64_t num_tokens,
    int64_t num_experts,
    int64_t row_stride,
    int64_t topk,
    bool renormalize) {
  const bool use_bias = correction_bias != nullptr;
  const int64_t threshold = div_up(kTopkParallelThreshold, num_experts);

  parallel_for(
      num_tokens,
      [&](int64_t begin, int64_t end) {
        ScratchBuf<float, kMaxStackE> scores_buf;
        ScratchBuf<float, kMaxStackE> scores2_buf;
        ScratchBuf<elem_t, kMaxStackE> queue_buf;
        float* scores = scores_buf.get(num_experts);
        float* scores2 = use_bias ? scores2_buf.get(num_experts) : nullptr;
        elem_t* queue = (topk > SmallTopK::kMaxK) ? queue_buf.get(num_experts) : nullptr;

        for (int64_t i = begin; i < end; ++i) {
          softmax<scalar_t>(scores, gating_output + i * row_stride, num_experts);

          const float* choice_scores = scores;
          if (use_bias) {
            using fVec = at::vec::Vectorized<float>;
            constexpr int64_t kFVec = fVec::size();
            constexpr int64_t kVecSize = 2 * kFVec;
            int64_t d = 0;
            for (; d + kVecSize <= num_experts; d += kVecSize) {
              (fVec::loadu(scores + d) + fVec::loadu(correction_bias + d)).store(scores2 + d);
              (fVec::loadu(scores + d + kFVec) + fVec::loadu(correction_bias + d + kFVec)).store(scores2 + d + kFVec);
            }
            for (; d < num_experts; ++d) {
              scores2[d] = scores[d] + correction_bias[d];
            }
            choice_scores = scores2;
          }

          int32_t* out_ids = topk_ids + i * topk;
          float* out_weights = topk_weights + i * topk;
          select_topk_ids(out_ids, choice_scores, num_experts, topk, queue);

          float sum = 0.f;
          for (int64_t j = 0; j < topk; ++j) {
            const float w = scores[out_ids[j]];
            out_weights[j] = w;
            sum += w;
          }
          if (renormalize) {
            const float scale = 1.f / sum;
            for (int64_t j = 0; j < topk; ++j) {
              out_weights[j] *= scale;
            }
          }
        }
      },
      threshold);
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

template <typename scalar_t, int BLOCK_M, int BLOCK_N>
struct tinygemm_kernel_nt {
  static inline void apply(
      const scalar_t* __restrict__ A,
      const float* __restrict__ B,
      float* __restrict__ C,
      int64_t K,
      int64_t lda,
      int64_t ldb,
      int64_t ldc) {
    constexpr int ROWS = BLOCK_M;
    constexpr int COLS = BLOCK_N;
#if defined(CPU_CAPABILITY_AVX512)
    __m512 va;
    __m512 vb[COLS];
    __m512 vc[ROWS * COLS];

    auto loadc = [&](auto i) { vc[i] = _mm512_setzero_ps(); };
    Unroll<ROWS * COLS>{}(loadc);

    auto compute = [&](auto i, int64_t k) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;
      if constexpr (col == 0) {
        va = load_float_vec(A + row * lda + k);
      }
      if constexpr (row == 0) {
        vb[col] = _mm512_loadu_ps(B + col * ldb + k);
      }
      vc[i] = _mm512_fmadd_ps(va, vb[col], vc[i]);
    };

    auto compute2 = [&](auto i, int64_t k, __mmask16 mask) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;
      if constexpr (col == 0) {
        __m256i raw = _mm256_maskz_loadu_epi16(mask, A + row * lda + k);
        if constexpr (std::is_same_v<scalar_t, at::BFloat16>) {
          va = CVT_BF16_TO_FP32(raw);
        } else {
          va = CVT_FP16_TO_FP32(raw);
        }
      }
      if constexpr (row == 0) {
        vb[col] = _mm512_maskz_loadu_ps(mask, B + col * ldb + k);
      }
      vc[i] = _mm512_fmadd_ps(va, vb[col], vc[i]);
    };

    int64_t k = 0;
    for (; k <= K - 16; k += 16) {
      Unroll<ROWS * COLS>{}(compute, k);
    }
    int64_t count = K - k;
    if (count > 0) {
      __mmask16 mask = (1U << count) - 1;
      Unroll<ROWS * COLS>{}(compute2, k, mask);
    }

    auto storec = [&](auto i) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;
      C[row * ldc + col] = _mm512_reduce_add_ps(vc[i]);
    };
    Unroll<ROWS * COLS>{}(storec);
#else
    using fVec = at::vec::Vectorized<float>;
    constexpr int64_t kVecSize = fVec::size() * 2;
    for (int row = 0; row < ROWS; ++row) {
      const scalar_t* a_ptr = A + row * lda;
      for (int col = 0; col < COLS; ++col) {
        const float* b_ptr = B + col * ldb;
        fVec acc0(0.f), acc1(0.f);
        int64_t k = 0;
        for (; k <= K - kVecSize; k += kVecSize) {
          auto [x0, x1] = load_float_vec2(a_ptr + k);
          auto [w0, w1] = load_float_vec2(b_ptr + k);
          acc0 += x0 * w0;
          acc1 += x1 * w1;
        }
        float acc = vec_reduce_sum(acc0 + acc1);
        for (; k < K; ++k) {
          acc += static_cast<float>(a_ptr[k]) * b_ptr[k];
        }
        C[row * ldc + col] = acc;
      }
    }
#endif
  }
};

#define LAUNCH_TINYGEMM_KERNEL_NT(MB_SIZE, NB_SIZE)      \
  tinygemm_kernel_nt<scalar_t, MB_SIZE, NB_SIZE>::apply( \
      A + mb_start * lda, B + nb_start * ldb, C + mb_start * ldc + nb_start, K, lda, ldb, ldc);

template <typename scalar_t>
inline void tinygemm_kernel(
    const scalar_t* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t lda,
    int64_t ldb,
    int64_t ldc) {
  constexpr int64_t BLOCK_M = 4;
  constexpr int64_t BLOCK_N = 4;
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);
  for (int64_t nb = 0; nb < NB; ++nb) {
    const int64_t nb_start = nb * BLOCK_N;
    const int64_t nb_size = std::min(BLOCK_N, N - nb_start);
    for (int64_t mb = 0; mb < MB; ++mb) {
      const int64_t mb_start = mb * BLOCK_M;
      const int64_t mb_size = std::min(BLOCK_M, M - mb_start);
      switch ((mb_size << 4) | nb_size) {
        // mb_size = 1
        case 0x11:
          LAUNCH_TINYGEMM_KERNEL_NT(1, 1);
          break;
        case 0x12:
          LAUNCH_TINYGEMM_KERNEL_NT(1, 2);
          break;
        case 0x13:
          LAUNCH_TINYGEMM_KERNEL_NT(1, 3);
          break;
        case 0x14:
          LAUNCH_TINYGEMM_KERNEL_NT(1, 4);
          break;
        // mb_size = 2
        case 0x21:
          LAUNCH_TINYGEMM_KERNEL_NT(2, 1);
          break;
        case 0x22:
          LAUNCH_TINYGEMM_KERNEL_NT(2, 2);
          break;
        case 0x23:
          LAUNCH_TINYGEMM_KERNEL_NT(2, 3);
          break;
        case 0x24:
          LAUNCH_TINYGEMM_KERNEL_NT(2, 4);
          break;
        // mb_size = 3
        case 0x31:
          LAUNCH_TINYGEMM_KERNEL_NT(3, 1);
          break;
        case 0x32:
          LAUNCH_TINYGEMM_KERNEL_NT(3, 2);
          break;
        case 0x33:
          LAUNCH_TINYGEMM_KERNEL_NT(3, 3);
          break;
        case 0x34:
          LAUNCH_TINYGEMM_KERNEL_NT(3, 4);
          break;
        // mb_size = 4
        case 0x41:
          LAUNCH_TINYGEMM_KERNEL_NT(4, 1);
          break;
        case 0x42:
          LAUNCH_TINYGEMM_KERNEL_NT(4, 2);
          break;
        case 0x43:
          LAUNCH_TINYGEMM_KERNEL_NT(4, 3);
          break;
        case 0x44:
          LAUNCH_TINYGEMM_KERNEL_NT(4, 4);
          break;
        default:
          TORCH_CHECK(false, "Unexpected block size, ", mb_size, " x ", nb_size);
      }
    }
  }
}

#undef LAUNCH_TINYGEMM_KERNEL_NT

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
  const bool use_softcap = moe_softcapping != 0.0f;
  const bool use_correction_bias = correction_bias != nullptr;

  constexpr int64_t kMaxExperts = 64;
  constexpr int64_t kTokenBlock = 16;
  TORCH_CHECK(
      num_experts <= kMaxExperts && topk <= kMaxExperts,
      "fused_moe_router_cpu: num_experts/topk exceed stack capacity");

  const int64_t threshold = div_up(kRouterParallelThreshold, num_experts * hidden_dim);

  parallel_for(
      num_tokens,
      [&](int64_t begin, int64_t end) {
        alignas(64) float logits_blk[kTokenBlock * kMaxExperts];
        alignas(64) elem_t queue[kMaxExperts];

        for (int64_t t = begin; t < end; t += kTokenBlock) {
          const int64_t blk = std::min(kTokenBlock, end - t);
          tinygemm_kernel<scalar_t>(
              /* A */ hidden_states + t * hidden_dim,
              /* B */ router_weight,
              /* C */ logits_blk,
              /* M */ blk,
              /* N */ num_experts,
              /* K */ hidden_dim,
              /* lda */ hidden_dim,
              /* ldb */ hidden_dim,
              /* ldc */ num_experts);

          for (int64_t m = 0; m < blk; ++m) {
            const int64_t token = t + m;
            float* logits = logits_blk + m * num_experts;
            float max_logit = -std::numeric_limits<float>::infinity();

            for (int64_t expert = 0; expert < num_experts; ++expert) {
              float logit = logits[expert];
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
        }
      },
      threshold);
}

template <typename scalar_t, typename param_t, int64_t kMaxStackE>
void biased_grouped_topk_kernel_impl(
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    const scalar_t* __restrict__ gating_output,
    const param_t* __restrict__ bias,
    float scaling_factor_value,
    int64_t num_tokens,
    int64_t num_experts,
    int64_t row_stride,
    int64_t num_groups,
    int64_t topk_group,
    int64_t topk,
    int64_t num_fused_shared_experts,
    float shared_expert_weight,
    bool renormalize) {
  const bool apply_scaling_factor = scaling_factor_value != 1.0f;
  const int64_t num_experts_per_group = num_experts / num_groups;
  // The fused shared expert (id == num_experts) is appended as the last slot below
  // and excluded from the routed-weight sum that renormalize/scaling reduce over.
  const int64_t routed_count = topk - num_fused_shared_experts;
  const int64_t threshold = div_up(kTopkParallelThreshold, num_experts);

  parallel_for(
      num_tokens,
      [&](int64_t begin, int64_t end) {
        ScratchBuf<float, kMaxStackE> scores_buf;
        ScratchBuf<float, kMaxStackE> scores2_buf;
        ScratchBuf<elem_t, kMaxStackE> queue_buf;
        float* scores = scores_buf.get(num_experts);
        float* scores2 = scores2_buf.get(num_experts);
        elem_t* queue = queue_buf.get(num_experts);

        for (int64_t i = begin; i < end; ++i) {
          // Single-pass fused sigmoid + bias
          sigmoid_with_bias<scalar_t, param_t>(scores, scores2, gating_output + i * row_stride, bias, num_experts);

          int32_t* out_ids = topk_ids + i * topk;
          float* out_weights = topk_weights + i * topk;

          if (num_groups == 1) {
            select_topk_ids(out_ids, scores2, num_experts, routed_count, queue);
          } else {
            int32_t selected_groups_stack[SmallTopK::kMaxK];
            const int32_t* selected_groups = selected_groups_stack;
            if (topk_group <= SmallTopK::kMaxK) {
              SmallTopK gsel;
              gsel.init(topk_group);
              for (int64_t g = 0; g < num_groups; ++g) {
                gsel.insert(
                    group_top2_sum(scores2 + g * num_experts_per_group, num_experts_per_group),
                    static_cast<int32_t>(g));
              }
              for (int64_t g = 0; g < topk_group; ++g) {
                selected_groups_stack[g] = gsel.ids[g];
              }
            } else {
              for (int64_t g = 0; g < num_groups; ++g) {
                queue[g] = {
                    group_top2_sum(scores2 + g * num_experts_per_group, num_experts_per_group),
                    static_cast<int32_t>(g)};
              }
              std::partial_sort(
                  queue, queue + topk_group, queue + num_groups, [](const elem_t& x, const elem_t& y) -> bool {
                    return x.first > y.first;
                  });
            }

            if (routed_count <= SmallTopK::kMaxK) {
              SmallTopK sel;
              sel.init(routed_count);
              for (int64_t g = 0; g < topk_group; ++g) {
                const int32_t gidx = (topk_group <= SmallTopK::kMaxK) ? selected_groups[g] : queue[g].second;
                const int32_t base = gidx * static_cast<int32_t>(num_experts_per_group);
                sel.scan_contiguous(scores2 + base, num_experts_per_group, base);
              }
              for (int64_t j = 0; j < routed_count; ++j) {
                out_ids[j] = sel.ids[j];
              }
            } else {
              const int64_t cand = topk_group * num_experts_per_group;
              std::vector<int32_t> gids;
              if (topk_group > SmallTopK::kMaxK) {
                gids.resize(topk_group);
                for (int64_t g = 0; g < topk_group; ++g) {
                  gids[g] = queue[g].second;
                }
                selected_groups = gids.data();
              }
              for (int64_t g = 0; g < topk_group; ++g) {
                const int32_t base = selected_groups[g] * static_cast<int32_t>(num_experts_per_group);
                for (int64_t e = 0; e < num_experts_per_group; ++e) {
                  queue[g * num_experts_per_group + e] = {scores2[base + e], base + static_cast<int32_t>(e)};
                }
              }
              std::partial_sort(
                  queue, queue + routed_count, queue + cand, [](const elem_t& x, const elem_t& y) -> bool {
                    return x.first > y.first;
                  });
              for (int64_t j = 0; j < routed_count; ++j) {
                out_ids[j] = queue[j].second;
              }
            }
          }

          float sum = 0.f;
          for (int64_t j = 0; j < routed_count; ++j) {
            const float w = scores[out_ids[j]];
            out_weights[j] = w;
            sum += w;
          }
          if (renormalize || apply_scaling_factor) {
            const float scale = renormalize ? (scaling_factor_value / sum) : scaling_factor_value;
            for (int64_t j = 0; j < routed_count; ++j) {
              out_weights[j] *= scale;
            }
          }
          if (num_fused_shared_experts > 0) {
            out_ids[topk - 1] = static_cast<int32_t>(num_experts);
            out_weights[topk - 1] = shared_expert_weight;
          }
        }
      },
      threshold);
}

}  // anonymous namespace

std::tuple<at::Tensor, at::Tensor> topk_sigmoid_cpu(
    at::Tensor& hidden_states,
    at::Tensor& gating_output,
    int64_t topk,
    bool renormalize,
    const std::optional<at::Tensor>& correction_bias) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(gating_output);
  CHECK_DIM(2, gating_output);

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
  if (num_tokens == 0) {
    return std::make_tuple(topk_weights, topk_ids);
  }

  AT_DISPATCH_REDUCED_FLOATING_TYPES_AND(at::kFloat, st, "topk_sigmoid_kernel", [&] {
    DISPATCH_STACK_SIZE(num_experts, kMaxStackE, [&] {
      topk_sigmoid_kernel_impl<scalar_t, kMaxStackE>(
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
  });
  return std::make_tuple(topk_weights, topk_ids);
}

std::tuple<at::Tensor, at::Tensor> topk_softmax_cpu(
    at::Tensor& hidden_states,
    at::Tensor& gating_output,
    int64_t topk,
    bool renormalize,
    const std::optional<at::Tensor>& correction_bias) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(gating_output);
  CHECK_DIM(2, gating_output);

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
  if (num_tokens == 0) {
    return std::make_tuple(topk_weights, topk_ids);
  }

  AT_DISPATCH_REDUCED_FLOATING_TYPES_AND(at::kFloat, st, "topk_softmax_cpu", [&] {
    DISPATCH_STACK_SIZE(num_experts, kMaxStackE, [&] {
      topk_softmax_kernel_impl<scalar_t, kMaxStackE>(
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
  if (num_tokens == 0) {
    return std::make_tuple(topk_weights, topk_ids);
  }

  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "fused_moe_router_cpu", [&] {
    fused_moe_router_kernel_impl<scalar_t>(
        topk_weights.data_ptr<float>(),
        topk_ids.data_ptr<int32_t>(),
        hidden_states.const_data_ptr<scalar_t>(),
        gating_output.const_data_ptr<float>(),
        correction_bias_ptr,
        num_tokens,
        hidden_dim,
        num_experts,
        topk,
        static_cast<float>(moe_softcapping));
  });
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

  CHECK_LAST_DIM_CONTIGUOUS_INPUT(gating_output);
  CHECK_DIM(2, gating_output);

  const auto st = hidden_states.scalar_type();
  CHECK_EQ(gating_output.scalar_type(), st);

  int64_t num_tokens = hidden_states.size(0);
  int64_t num_experts = gating_output.size(1);
  TORCH_CHECK(gating_output.size(0) == num_tokens, "Number of tokens mismatch");
  TORCH_CHECK(num_expert_group > 0 && num_experts % num_expert_group == 0, "num_expert_group must divide num_experts");
  TORCH_CHECK(
      topk_group > 0 && topk_group <= num_expert_group, "topk_group must satisfy 0 < topk_group <= num_expert_group");
  TORCH_CHECK(
      topk > 0 && topk <= topk_group * (num_experts / num_expert_group),
      "topk must satisfy 0 < topk <= topk_group * (num_experts / num_expert_group)");
  at::Tensor topk_weights = at::empty({num_tokens, topk}, hidden_states.options().dtype(at::kFloat));
  at::Tensor topk_ids = at::empty({num_tokens, topk}, hidden_states.options().dtype(at::kInt));
  if (num_tokens == 0) {
    return std::make_tuple(topk_weights, topk_ids);
  }

  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "grouped_topk_kernel", [&] {
    DISPATCH_STACK_SIZE(num_experts, kMaxStackE, [&] {
      grouped_topk_kernel_impl<scalar_t, kMaxStackE>(
          topk_weights.data_ptr<float>(),
          topk_ids.data_ptr<int32_t>(),
          gating_output.const_data_ptr<scalar_t>(),
          num_tokens,
          num_experts,
          gating_output.stride(0),
          topk,
          num_expert_group,
          topk_group,
          renormalize);
    });
  });
  return std::make_tuple(topk_weights, topk_ids);
}

// biased grouped topk DeepSeek V3/R1, GLM-4.5, GLM-5-Next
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

  CHECK_LAST_DIM_CONTIGUOUS_INPUT(gating_output);
  CHECK_DIM(2, gating_output);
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
  if (num_tokens == 0) {
    return std::make_tuple(topk_weights, topk_ids);
  }
  float scaling_factor_value = routed_scaling_factor.has_value() ? routed_scaling_factor.value() : 1.0f;

  CPU_DISPATCH_FLOATING_TYPES_EXT(st, correction_bias.scalar_type(), "biased_grouped_topk_kernel", [&] {
    DISPATCH_STACK_SIZE(num_experts, kMaxStackE, [&] {
      biased_grouped_topk_kernel_impl<scalar_t, param_t, kMaxStackE>(
          topk_weights.data_ptr<float>(),
          topk_ids.data_ptr<int32_t>(),
          gating_output.const_data_ptr<scalar_t>(),
          correction_bias.const_data_ptr<param_t>(),
          scaling_factor_value,
          num_tokens,
          num_experts,
          gating_output.stride(0),
          num_expert_group,
          topk_group,
          topk,
          num_fused_shared_experts,
          static_cast<float>(shared_expert_weight),
          renormalize);
    });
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
