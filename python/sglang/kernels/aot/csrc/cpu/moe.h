#pragma once
#include "gemm.h"
#include "vec.h"

template <typename scalar_t>
void shared_expert_fp8_w8a8_kernel_impl(
    scalar_t* output,
    scalar_t* ic0,
    scalar_t* silu_tmp,
    at::Float8_e4m3fn* Aq_tmp,
    float* As_tmp,
    const scalar_t* input,
    const at::Float8_e4m3fn* packed_w1,
    const at::Float8_e4m3fn* packed_w2,
    const float* w1s,
    const float* w2s,
    const scalar_t* fused_experts_out,
    float routed_scaling_factor,
    int64_t M,
    int64_t N,
    int64_t K);

template <typename scalar_t>
void fused_experts_fp8_w8a8_kernel_impl(
    scalar_t* output,
    scalar_t* ic0,
    scalar_t* ic1,
    scalar_t* ic2,
    at::Float8_e4m3fn* A_tmp,
    float* C_tmp,
    float* Ukernel_tmp,
    at::Float8_e4m3fn* Aq_tmp,
    float* As_tmp,
    const at::Float8_e4m3fn* input,
    const at::Float8_e4m3fn* packed_w1,
    const at::Float8_e4m3fn* packed_w2,
    const float* As,
    const float* w1s,
    const float* w2s,
    const float* topk_weights,
    const int32_t* sorted_ids,
    const int32_t* expert_ids,
    const int32_t* offsets,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t topk,
    int64_t num_tokens_post_pad);

template <typename scalar_t>
inline void fill_stub(scalar_t* __restrict__ out, scalar_t val, int64_t size) {
  using Vec = at::vec::Vectorized<scalar_t>;
  const Vec data_vec(val);
  at::vec::map<scalar_t>([data_vec](Vec out) { return out = data_vec; }, out, out, size);
}

template <typename scalar_t>
inline void copy_stub(scalar_t* __restrict__ out, const scalar_t* __restrict__ input, int64_t size) {
  using Vec = at::vec::Vectorized<scalar_t>;
  constexpr int kVecSize = Vec::size();
  int64_t d;
#pragma GCC unroll 4
  for (d = 0; d <= size - kVecSize; d += kVecSize) {
    Vec data = Vec::loadu(input + d);
    data.store(out + d);
  }
  for (; d < size; ++d) {
    out[d] = input[d];
  }
}

template <>
inline void copy_stub<uint8_t>(uint8_t* __restrict__ out, const uint8_t* __restrict__ input, int64_t size) {
  // size might be 64x + 32
  std::memcpy(out, input, size * sizeof(uint8_t));
}

template <typename scalar_t, typename input_t>
inline void copy_mul_stub(scalar_t* __restrict__ out, const input_t* __restrict__ input, float weight, int64_t size) {
  static_assert(
      std::is_same_v<input_t, float> || std::is_same_v<input_t, scalar_t>,
      "copy_mul_stub only supports input_t == float or input_t == scalar_t");
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  constexpr int kVecSize = bVec::size();
  const fVec weight_vec = fVec(weight);
  int64_t d;
#pragma GCC unroll 4
  for (d = 0; d <= size - kVecSize; d += kVecSize) {
    auto [x0, x1] = load_float_vec2(input + d);
    bVec out_vec = convert_from_float_ext<scalar_t>(x0 * weight_vec, x1 * weight_vec);
    out_vec.store(out + d);
  }
  for (; d < size; ++d) {
    out[d] = static_cast<scalar_t>(input[d] * weight);
  }
}

// acc from [topk, K] to [K]
template <typename scalar_t>
inline void sum_stub(scalar_t* __restrict__ out, const scalar_t* __restrict__ input, int64_t topk, int64_t K) {
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  constexpr int kVecSize = bVec::size();
  if (topk == 1) {
    // do copy for topk = 1
    copy_stub(out, input, K);
  } else {
    // do sum for topk != 1
    int64_t d;
#pragma GCC unroll 4
    for (d = 0; d <= K - kVecSize; d += kVecSize) {
      fVec sum_fvec0 = fVec(0.f);
      fVec sum_fvec1 = fVec(0.f);
      for (int t = 0; t < topk; ++t) {
        auto [x_fvec0, x_fvec1] = load_float_vec2(input + t * K + d);
        sum_fvec0 += x_fvec0;
        sum_fvec1 += x_fvec1;
      }
      bVec out_bvec = convert_from_float_ext<scalar_t>(sum_fvec0, sum_fvec1);
      out_bvec.store(out + d);
    }
    for (; d < K; ++d) {
      float sum_val = 0.f;
      for (int t = 0; t < topk; ++t) {
        sum_val += static_cast<float>(input[t * K + d]);
      }
      out[d] = static_cast<scalar_t>(sum_val);
    }
  }
}

// out = input + input2 * scale
template <typename scalar_t, typename input_t>
inline void add_mul_stub(
    scalar_t* __restrict__ out,
    const input_t* __restrict__ input,
    const scalar_t* __restrict__ input2,
    float scale,
    int64_t size) {
  static_assert(
      std::is_same_v<input_t, float> || std::is_same_v<input_t, scalar_t>,
      "add_mul_stub only supports input_t == float or input_t == scalar_t");

  // out = input (without scale factor)
  if (input2 == nullptr) {
    copy_stub(out, input, size);
    return;
  }

  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  constexpr int kVecSize = bVec::size();
  const fVec s_vec = fVec(scale);
  int64_t d;
#pragma GCC unroll 4
  for (d = 0; d <= size - kVecSize; d += kVecSize) {
    auto [x0, x1] = load_float_vec2(input + d);
    auto [y0, y1] = load_float_vec2(input2 + d);
    x0 = x0 + y0 * s_vec;
    x1 = x1 + y1 * s_vec;
    bVec out_vec = convert_from_float_ext<scalar_t>(x0, x1);
    out_vec.store(out + d);
  }
  for (; d < size; ++d) {
    out[d] = static_cast<scalar_t>(input[d] + float(input2[d]) * scale);
  }
}

template <typename scalar_t, typename input_t>
inline void silu_and_mul_stub(
    scalar_t* __restrict__ out, const input_t* __restrict__ input, const input_t* __restrict__ input2, int64_t size) {
  static_assert(
      std::is_same_v<input_t, float> || std::is_same_v<input_t, scalar_t>,
      "silu_and_mul_stub only supports input_t == float or input_t == scalar_t");
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;

  // no remainder
#pragma GCC unroll 4
  for (int64_t d = 0; d < size; d += bVec::size()) {
    auto [x0, x1] = load_float_vec2(input + d);
    auto [y0, y1] = load_float_vec2(input2 + d);
    x0 = fast_silu(x0) * y0;
    x1 = fast_silu(x1) * y1;
    bVec out_vec = convert_from_float_ext<scalar_t>(x0, x1);
    out_vec.store(out + d);
  }
}

template <typename scalar_t, typename input_t>
inline void gelu_and_mul_stub(
    scalar_t* __restrict__ out, const input_t* __restrict__ input, const input_t* __restrict__ input2, int64_t size) {
  static_assert(
      std::is_same_v<input_t, float> || std::is_same_v<input_t, scalar_t>,
      "gelu_and_mul_stub only supports input_t == float or input_t == scalar_t");
  using bVec = at::vec::Vectorized<scalar_t>;

  // no remainder
#pragma GCC unroll 4
  for (int64_t d = 0; d < size; d += bVec::size()) {
    auto [x0, x1] = load_float_vec2(input + d);
    auto [y0, y1] = load_float_vec2(input2 + d);
    x0 = fast_gelu(x0) * y0;
    x1 = fast_gelu(x1) * y1;
    bVec out_vec = convert_from_float_ext<scalar_t>(x0, x1);
    out_vec.store(out + d);
  }
}

template <typename scalar_t, typename input_t>
inline void relu2_stub(scalar_t* __restrict__ out, const input_t* __restrict__ input, int64_t size) {
  static_assert(
      std::is_same_v<input_t, float> || std::is_same_v<input_t, scalar_t>,
      "relu2_stub only supports input_t == float or input_t == scalar_t");
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  const fVec zero = fVec(0.f);

  int64_t d = 0;
#pragma GCC unroll 4
  for (; d <= size - bVec::size(); d += bVec::size()) {
    auto [x0, x1] = load_float_vec2(input + d);
    x0 = at::vec::maximum(x0, zero);
    x1 = at::vec::maximum(x1, zero);
    x0 = x0 * x0;
    x1 = x1 * x1;
    bVec out_vec = convert_from_float_ext<scalar_t>(x0, x1);
    out_vec.store(out + d);
  }
  for (; d < size; ++d) {
    float x_val = std::max(static_cast<float>(input[d]), 0.f);
    out[d] = static_cast<scalar_t>(x_val * x_val);
  }
}

template <typename scalar_t, typename input_t>
inline void silu_and_mul_clamp_stub(
    scalar_t* __restrict__ out,
    const input_t* __restrict__ input,
    const input_t* __restrict__ input2,
    int64_t size,
    const float swiglu_limit) {
  static_assert(
      std::is_same_v<input_t, float> || std::is_same_v<input_t, scalar_t>,
      "silu_and_mul_clamp_stub only supports input_t == float or input_t == scalar_t");
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  const fVec limit_v = fVec(swiglu_limit);
  const fVec nlimit_v = fVec(-swiglu_limit);

  int64_t d = 0;
#pragma GCC unroll 4
  for (; d <= size - bVec::size(); d += bVec::size()) {
    auto [x0, x1] = load_float_vec2(input + d);
    auto [y0, y1] = load_float_vec2(input2 + d);
    x0 = at::vec::minimum(x0, limit_v);
    x1 = at::vec::minimum(x1, limit_v);
    y0 = at::vec::minimum(limit_v, at::vec::maximum(nlimit_v, y0));
    y1 = at::vec::minimum(limit_v, at::vec::maximum(nlimit_v, y1));
    x0 = fast_silu(x0) * y0;
    x1 = fast_silu(x1) * y1;
    bVec out_vec = convert_from_float_ext<scalar_t>(x0, x1);
    out_vec.store(out + d);
  }
  for (; d < size; ++d) {
    float x_val = std::min(static_cast<float>(input[d]), swiglu_limit);
    float y_val = std::clamp(static_cast<float>(input2[d]), -swiglu_limit, swiglu_limit);
    out[d] = static_cast<scalar_t>((x_val / (1.f + std::exp(-x_val))) * y_val);
  }
}

template <typename scalar_t, typename input_t>
inline void clamp_sigmoid_and_mul_stub(
    scalar_t* __restrict__ out, const input_t* __restrict__ input, int64_t size, const float alpha, const float limit) {
  static_assert(
      std::is_same_v<input_t, float> || std::is_same_v<input_t, scalar_t>,
      "clamp_sigmoid_and_mul_stub only supports input_t == float or input_t == scalar_t");
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  const fVec one = fVec(1.f);
  const fVec limit_v = fVec(limit);
  const fVec nlimit_v = fVec(-limit);
  const fVec alpha_v = fVec(alpha);

#pragma GCC unroll 4
  for (int64_t d = 0; d < 2 * size; d += bVec::size()) {
    auto [x0_, y0_] = load_float_vec2(input + d);
    auto [x0, y0] = at::vec::deinterleave2<float>(x0_, y0_);

    x0 = at::vec::minimum(x0, limit_v);
    y0 = at::vec::minimum(limit_v, at::vec::maximum(nlimit_v, y0));
    x0 = fast_sigmoid_glu(x0, alpha_v) * (y0 + one);
    store_from_float_ext(out + d / 2, x0);
  }
}

// Per-thread B_tmp element count covering paired Stage 1 (2 * BLOCK_N * K) and Stage 2 (BLOCK_N * N).
template <typename T>
inline int64_t moe_btmp_elems_per_thread(int64_t N, int64_t K) {
  constexpr int64_t BLOCK_N = block_size_n();
  return std::max(
      int64_t(get_cache_blocks<T>(2 * BLOCK_N * K)) * 2 * BLOCK_N * K,
      int64_t(get_cache_blocks<T>(BLOCK_N * N)) * BLOCK_N * N);
}

// Applies gated activation on paired Stage 1 output tiles (C0, C1) and writes into ic1_base [m_size, N].
template <typename scalar_t, typename input_t>
inline void apply_moe_activation_tile(
    scalar_t* __restrict__ ic1_base,
    const input_t* __restrict__ C0,
    const input_t* __restrict__ C1,
    int64_t m_size,
    int64_t N,
    int64_t nb,
    int64_t block_n,
    CPUActMethod act_func,
    float alpha = 0.f,
    float limit = 0.f) {
  if (act_func == CPUActMethod::silu_and_mul) {
    for (int64_t m = 0; m < m_size; ++m) {
      silu_and_mul_stub(ic1_base + m * N + nb * block_n, C0 + m * block_n, C1 + m * block_n, block_n);
    }
  } else if (act_func == CPUActMethod::gelu_and_mul) {
    for (int64_t m = 0; m < m_size; ++m) {
      gelu_and_mul_stub(ic1_base + m * N + nb * block_n, C0 + m * block_n, C1 + m * block_n, block_n);
    }
  } else if (act_func == CPUActMethod::silu_and_mul_clamp) {
    for (int64_t m = 0; m < m_size; ++m) {
      silu_and_mul_clamp_stub(ic1_base + m * N + nb * block_n, C0 + m * block_n, C1 + m * block_n, block_n, limit);
    }
  } else if (act_func == CPUActMethod::swiglu) {
    for (int64_t m = 0; m < m_size; ++m) {
      scalar_t* __restrict__ ic1_row = ic1_base + m * N;
      clamp_sigmoid_and_mul_stub(ic1_row + nb * block_n / 2, C0 + m * block_n, block_n / 2, alpha, limit);
      clamp_sigmoid_and_mul_stub(ic1_row + N / 2 + nb * block_n / 2, C1 + m * block_n, block_n / 2, alpha, limit);
    }
  }
}
