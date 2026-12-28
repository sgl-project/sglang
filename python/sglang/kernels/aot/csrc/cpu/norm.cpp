#include <ATen/record_function.h>

#include "common.h"
#include "vec.h"

namespace {

struct NormParams {
  // Treat all tensors as [B, H, T, D]:
  //   2D -> [B, 1, 1, D]
  //   3D -> [B, 1, T, D]
  //   4D -> [B, H, T, D]
  //
  // Input: last dimension contiguous.
  // Output: contiguous.

  int ndim{0};
  int64_t B{1}, H{1}, T{1}, D{1};
  int64_t i_strideB{0}, i_strideH{0}, i_strideT{0};
  float eps{1e-5f};
  float shift{0.f};

  const void* weight{nullptr};
  const void* bias{nullptr};

  explicit NormParams(const at::Tensor& input, float eps_) : ndim(input.dim()), eps(eps_) {
    TORCH_CHECK(ndim >= 2 && ndim <= 4, "Expected a 2D/3D/4D tensor, got ", ndim, "D.");

    B = input.size(0);
    D = input.size(ndim - 1);
    i_strideB = input.stride(0);
    switch (ndim) {
      case 2:
        break;
      case 3:
        T = input.size(1);
        i_strideT = input.stride(1);
        break;
      case 4:
        H = input.size(1);
        T = input.size(2);
        i_strideH = input.stride(1);
        i_strideT = input.stride(2);
        break;
      default:
        TORCH_INTERNAL_ASSERT(false);
    }
  }

  inline int64_t rows() const {
    return B * H * T;
  }
  inline int64_t input_offset(int64_t b, int64_t h, int64_t t) const {
    return b * i_strideB + h * i_strideH + t * i_strideT;
  }
  inline int64_t output_offset(int64_t b, int64_t h, int64_t t) const {
    return ((b * H + h) * T + t) * D;
  }
};

enum class NormMode {
  L2Norm,               // y = x / sqrt(mean(x^2) + eps)
  RMSNorm,              // y = x * weight / sqrt(mean(x^2) + eps)
  GemmaNorm,            // y = x * (weight + scale_shift) / sqrt(mean(x^2) + eps)
  LayerNorm,            // y = (x - mean(x)) * weight / sqrt(var(x) + eps) + bias
  RMSNormGated,         // y = x * weight / sqrt(mean(x^2) + eps) * SiLU(gate)
  RMSNormGatedSigmoid,  // y = x * weight / sqrt(mean(x^2) + eps) * Sigmoid(gate)
};

struct NormTraitsBase {
  static constexpr bool has_weight = false;
  static constexpr bool has_bias = false;
  static constexpr bool has_shift = false;
  static constexpr bool has_mean = false;
  static constexpr bool has_gate = false;

  template <typename VT>
  static inline VT apply_weight(VT x, VT w) {
    return x * w;
  }
#if defined(CPU_CAPABILITY_AVX512)
  static inline __m512 apply_weight(__m512 x, __m512 w) {
    return _mm512_mul_ps(x, w);
  }
#endif
};

template <NormMode M>
struct NormTraits : NormTraitsBase {};

template <>
struct NormTraits<NormMode::RMSNorm> : NormTraitsBase {
  static constexpr bool has_weight = true;
};

template <>
struct NormTraits<NormMode::GemmaNorm> : NormTraitsBase {
  static constexpr bool has_weight = true;
  static constexpr bool has_shift = true;

  template <typename VT>
  static inline VT apply_shift(VT w, VT shift) {
    return w + shift;
  }
#if defined(CPU_CAPABILITY_AVX512)
  static inline __m512 apply_shift(__m512 w, __m512 shift) {
    return _mm512_add_ps(w, shift);
  }
#endif
};

// LayerNorm: Var(X) = E(X^2) - (E(X))^2, refer to FlashInfer impl:
//   https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/norm.cuh#L552
template <>
struct NormTraits<NormMode::LayerNorm> : NormTraitsBase {
  static constexpr bool has_weight = true;
  static constexpr bool has_bias = true;
  static constexpr bool has_mean = true;

  template <typename VT>
  static inline VT apply_bias(VT x, VT bias) {
    return x + bias;
  }
#if defined(CPU_CAPABILITY_AVX512)
  static inline __m512 apply_bias(__m512 x, __m512 bias) {
    return _mm512_add_ps(x, bias);
  }
#endif
};

template <>
struct NormTraits<NormMode::RMSNormGated> : NormTraitsBase {
  static constexpr bool has_weight = true;
  static constexpr bool has_gate = true;

  static inline float apply_gate(float x, float gate) {
    return x * (gate / (1.f + std::exp(-gate)));
  }
  static inline at::vec::Vectorized<float> apply_gate(at::vec::Vectorized<float> x, at::vec::Vectorized<float> gate) {
    const auto one = at::vec::Vectorized<float>(1.f);
    return x * (gate / (one + gate.neg().exp_u20()));
  }
#if defined(CPU_CAPABILITY_AVX512)
  static inline __m512 apply_gate(__m512 x, __m512 gate) {
    __m512 minus_gate = _mm512_xor_ps(_mm512_set1_ps(-0.f), gate);
    __m512 denom = _mm512_add_ps(_mm512_exp_u20_ps(minus_gate), _mm512_set1_ps(1.0f));
    // NOTE: avoid vdivps -> use reciprocal
    __m512 silu = _mm512_mul_ps(gate, _mm512_rcp14_ps(denom));
    return _mm512_mul_ps(x, silu);
  }
#endif
};

template <>
struct NormTraits<NormMode::RMSNormGatedSigmoid> : NormTraitsBase {
  static constexpr bool has_weight = true;
  static constexpr bool has_gate = true;

  static inline float apply_gate(float x, float gate) {
    return x / (1.f + std::exp(-gate));
  }
  static inline at::vec::Vectorized<float> apply_gate(at::vec::Vectorized<float> x, at::vec::Vectorized<float> gate) {
    const auto one = at::vec::Vectorized<float>(1.f);
    return x / (one + gate.neg().exp_u20());
  }
#if defined(CPU_CAPABILITY_AVX512)
  static inline __m512 apply_gate(__m512 x, __m512 gate) {
    __m512 minus_gate = _mm512_xor_ps(_mm512_set1_ps(-0.f), gate);
    __m512 denom = _mm512_add_ps(_mm512_exp_u20_ps(minus_gate), _mm512_set1_ps(1.0f));
    // NOTE: avoid vdivps -> use reciprocal
    __m512 sigmoid = _mm512_rcp14_ps(denom);
    return _mm512_mul_ps(x, sigmoid);
  }
#endif
};

#if defined(CPU_CAPABILITY_AVX512)
template <NormMode M, typename input_t, typename param_t, int D, bool has_bias>
struct NormReduce {
  static inline void apply(
      input_t* __restrict__ out,
      const input_t* __restrict__ input,
      const input_t* __restrict__ gate,
      const NormParams& params) {
    static_assert(D % 32 == 0);
    static_assert(!has_bias || NormTraits<M>::has_bias);
    constexpr int COLS = D / 32;

    __m512 va0[COLS], va1[COLS];
    __m512 vmean, vrscale;
    const __m512 vshift = _mm512_set1_ps(params.shift);

    __m512 vsum = _mm512_set1_ps(0.f);
    __m512 vsum2 = _mm512_set1_ps(0.f);
    Unroll<COLS>{}([&](auto col) {
      std::tie(va0[col], va1[col]) = load_float_vec2(input + col * 32);
      if constexpr (NormTraits<M>::has_mean) {
        vsum = _mm512_add_ps(vsum, va0[col]);
        vsum = _mm512_add_ps(vsum, va1[col]);
      }
      vsum2 = _mm512_fmadd_ps(va0[col], va0[col], vsum2);
      vsum2 = _mm512_fmadd_ps(va1[col], va1[col], vsum2);
    });

    float sum2 = _mm512_reduce_add_ps(vsum2);
    float variance = sum2 / D;
    if constexpr (NormTraits<M>::has_mean) {
      float sum = _mm512_reduce_add_ps(vsum);
      float mean = sum / D;
      variance -= mean * mean;
      vmean = _mm512_set1_ps(mean);
    }
    float rscale = 1.f / std::sqrt(variance + params.eps);
    vrscale = _mm512_set1_ps(rscale);

    Unroll<COLS>{}([&](auto col) {
      __m512 value0 = va0[col];
      __m512 value1 = va1[col];
      if constexpr (NormTraits<M>::has_mean) {
        value0 = _mm512_sub_ps(value0, vmean);
        value1 = _mm512_sub_ps(value1, vmean);
      }
      value0 = _mm512_mul_ps(value0, vrscale);
      value1 = _mm512_mul_ps(value1, vrscale);
      if constexpr (NormTraits<M>::has_weight) {
        // TODO: need to block B to hide weight reload
        const param_t* weight = static_cast<const param_t*>(params.weight);
        __m512 weight0, weight1;
        std::tie(weight0, weight1) = load_float_vec2(weight + col * 32);
        if constexpr (NormTraits<M>::has_shift) {
          weight0 = NormTraits<M>::apply_shift(weight0, vshift);
          weight1 = NormTraits<M>::apply_shift(weight1, vshift);
        }
        value0 = NormTraits<M>::apply_weight(value0, weight0);
        value1 = NormTraits<M>::apply_weight(value1, weight1);
      }
      if constexpr (has_bias) {
        const param_t* bias = static_cast<const param_t*>(params.bias);
        __m512 bias0, bias1;
        std::tie(bias0, bias1) = load_float_vec2(bias + col * 32);
        value0 = NormTraits<M>::apply_bias(value0, bias0);
        value1 = NormTraits<M>::apply_bias(value1, bias1);
      }
      if constexpr (NormTraits<M>::has_gate) {
        __m512 gate0, gate1;
        std::tie(gate0, gate1) = load_float_vec2(gate + col * 32);
        value0 = NormTraits<M>::apply_gate(value0, gate0);
        value1 = NormTraits<M>::apply_gate(value1, gate1);
      }
      if constexpr (std::is_same_v<input_t, float>) {
        at::vec::Vectorized<float>(value0).store(out + col * 32);
        at::vec::Vectorized<float>(value1).store(out + col * 32 + 16);
      } else {
        convert_from_float_ext<input_t>(value0, value1).store(out + col * 32);
      }
    });
  }
};
#endif

template <
    NormMode M,
    typename input_t,
    bool has_residual,
    typename param_t = input_t,
    bool has_bias = NormTraits<M>::has_bias,
    bool has_post_residual = false>
struct NormReduceGeneric {
  static inline void apply(
      input_t* __restrict__ out,
      const input_t* __restrict__ input,
      const input_t* __restrict__ gate,
      input_t* __restrict__ residual,
      const NormParams& params,
      int D,
      const input_t* __restrict__ post_residual = nullptr) {
    static_assert(!has_bias || NormTraits<M>::has_bias);
    using bVec = at::vec::Vectorized<input_t>;
    using fVec = at::vec::Vectorized<float>;
    constexpr int kVecSize = 2 * fVec::size();

    fVec sum_fvec{0.f}, sum2_fvec{0.f};
    float sum_val{0.f}, sum2_val{0.f};

    int d;
#pragma GCC unroll 4
    for (d = 0; d <= D - kVecSize; d += kVecSize) {
      auto [x_fvec0, x_fvec1] = load_float_vec2(input + d);
      if constexpr (has_residual) {
        auto [r_fvec0, r_fvec1] = load_float_vec2(residual + d);
        x_fvec0 += r_fvec0;
        x_fvec1 += r_fvec1;
      }
      sum2_fvec += x_fvec0 * x_fvec0;
      sum2_fvec += x_fvec1 * x_fvec1;
      if constexpr (NormTraits<M>::has_mean) {
        sum_fvec += x_fvec0;
        sum_fvec += x_fvec1;
      }
    }
#pragma GCC unroll 4
    for (; d < D; ++d) {
      float x_val = static_cast<float>(input[d]);
      if constexpr (has_residual) {
        x_val += static_cast<float>(residual[d]);
      }
      sum2_val += x_val * x_val;
      if constexpr (NormTraits<M>::has_mean) {
        sum_val += x_val;
      }
    }

    float mean = 0.f;
    float variance = sum2_val + vec_reduce_sum(sum2_fvec);
    variance /= D;
    if constexpr (NormTraits<M>::has_mean) {
      sum_val += vec_reduce_sum(sum_fvec);
      mean = sum_val / D;
      variance -= mean * mean;
    }

    float rsqrt_var = float(1) / std::sqrt(variance + params.eps);
    const fVec mean_fvec = fVec(mean);
    const fVec scale_fvec = fVec(rsqrt_var);
    const fVec shift_fvec = fVec(params.shift);

#pragma GCC unroll 4
    for (d = 0; d <= D - kVecSize; d += kVecSize) {
      auto [x_fvec0, x_fvec1] = load_float_vec2(input + d);
      if constexpr (has_residual) {
        auto [r_fvec0, r_fvec1] = load_float_vec2(residual + d);
        x_fvec0 += r_fvec0;
        x_fvec1 += r_fvec1;
        if constexpr (std::is_same_v<input_t, float>) {
          x_fvec0.store(residual + d);
          x_fvec1.store(residual + d + fVec::size());
        } else {
          convert_from_float_ext<input_t>(x_fvec0, x_fvec1).store(residual + d);
        }
      }
      if constexpr (NormTraits<M>::has_mean) {
        x_fvec0 = x_fvec0 - mean_fvec;
        x_fvec1 = x_fvec1 - mean_fvec;
      }
      x_fvec0 = x_fvec0 * scale_fvec;
      x_fvec1 = x_fvec1 * scale_fvec;
      if constexpr (NormTraits<M>::has_weight) {
        auto [w_fvec0, w_fvec1] = load_float_vec2(static_cast<const param_t*>(params.weight) + d);
        if constexpr (NormTraits<M>::has_shift) {
          w_fvec0 = NormTraits<M>::apply_shift(w_fvec0, shift_fvec);
          w_fvec1 = NormTraits<M>::apply_shift(w_fvec1, shift_fvec);
        }
        x_fvec0 = NormTraits<M>::apply_weight(x_fvec0, w_fvec0);
        x_fvec1 = NormTraits<M>::apply_weight(x_fvec1, w_fvec1);
      }
      if constexpr (has_bias) {
        auto [b_fvec0, b_fvec1] = load_float_vec2(static_cast<const param_t*>(params.bias) + d);
        x_fvec0 = NormTraits<M>::apply_bias(x_fvec0, b_fvec0);
        x_fvec1 = NormTraits<M>::apply_bias(x_fvec1, b_fvec1);
      }
      if constexpr (NormTraits<M>::has_gate) {
        auto [g_fvec0, g_fvec1] = load_float_vec2(static_cast<const input_t*>(gate) + d);
        x_fvec0 = NormTraits<M>::apply_gate(x_fvec0, g_fvec0);
        x_fvec1 = NormTraits<M>::apply_gate(x_fvec1, g_fvec1);
      }
      if constexpr (std::is_same_v<input_t, float>) {
        if constexpr (has_post_residual) {
          auto [r_fvec0, r_fvec1] = load_float_vec2(post_residual + d);
          x_fvec0 += r_fvec0;
          x_fvec1 += r_fvec1;
        }
        x_fvec0.store(out + d);
        x_fvec1.store(out + d + fVec::size());
      } else {
        bVec out_bvec = convert_from_float_ext<input_t>(x_fvec0, x_fvec1);
        if constexpr (has_post_residual) {
          // Round-trip through input_t to match CUDA behavior.
          auto [t_fvec0, t_fvec1] = at::vec::convert_to_float(out_bvec);
          auto [r_fvec0, r_fvec1] = load_float_vec2(post_residual + d);
          out_bvec = convert_from_float_ext<input_t>(r_fvec0 + t_fvec0, r_fvec1 + t_fvec1);
        }
        out_bvec.store(out + d);
      }
    }
#pragma GCC unroll 4
    for (; d < D; ++d) {
      float x_val = static_cast<float>(input[d]);
      if constexpr (has_residual) {
        x_val += static_cast<float>(residual[d]);
        residual[d] = static_cast<input_t>(x_val);
      }
      if constexpr (NormTraits<M>::has_mean) {
        x_val -= mean;
      }
      x_val *= rsqrt_var;
      if constexpr (NormTraits<M>::has_weight) {
        float w_val = static_cast<float>(static_cast<const param_t*>(params.weight)[d]);
        if constexpr (NormTraits<M>::has_shift) {
          w_val = NormTraits<M>::apply_shift(w_val, params.shift);
        }
        x_val = NormTraits<M>::apply_weight(x_val, w_val);
      }
      if constexpr (has_bias) {
        float b_val = static_cast<float>(static_cast<const param_t*>(params.bias)[d]);
        x_val = NormTraits<M>::apply_bias(x_val, b_val);
      }
      if constexpr (NormTraits<M>::has_gate) {
        float g_val = static_cast<float>(static_cast<const input_t*>(gate)[d]);
        x_val = NormTraits<M>::apply_gate(x_val, g_val);
      }
      input_t out_val = static_cast<input_t>(x_val);
      if constexpr (has_post_residual) {
        out_val = static_cast<input_t>(static_cast<float>(post_residual[d]) + static_cast<float>(out_val));
      }
      out[d] = out_val;
    }
  }
};

// TODO: add generic avx512-bf16 path here

#define LAUNCH_PARALLEL_LOOP(...)                                    \
  at::parallel_for(0, p.rows(), 0, [&](int64_t begin, int64_t end) { \
    int64_t b{0}, h{0}, t{0};                                        \
    data_index_init(begin, b, p.B, h, p.H, t, p.T);                  \
    for (int64_t i = begin; i < end; ++i) {                          \
      __VA_ARGS__;                                                   \
      data_index_step(b, p.B, h, p.H, t, p.T);                       \
    }                                                                \
  })

#define LAUNCH_PARALLEL_LOOP_HD(DIM)                                                              \
  case DIM:                                                                                       \
    LAUNCH_PARALLEL_LOOP(                                                                         \
        const input_t* __restrict__ gate_ptr{nullptr}; if constexpr (NormTraits<M>::has_gate) {   \
          gate_ptr = gate + p.output_offset(b, h, t);                                             \
        } NormReduce<M, input_t, param_t, DIM, has_bias>::                                        \
            apply(out + p.output_offset(b, h, t), input + p.input_offset(b, h, t), gate_ptr, p)); \
    return

template <NormMode M, typename input_t, typename param_t = input_t, bool has_bias = NormTraits<M>::has_bias>
void norm4d_kernel_impl(
    input_t* __restrict__ out,
    const input_t* __restrict__ input,
    const NormParams& p,
    const input_t* __restrict__ gate = nullptr) {
#if defined(CPU_CAPABILITY_AVX512)
  switch (p.D) {
    LAUNCH_PARALLEL_LOOP_HD(32);
    LAUNCH_PARALLEL_LOOP_HD(64);
    LAUNCH_PARALLEL_LOOP_HD(128);
    LAUNCH_PARALLEL_LOOP_HD(256);
    LAUNCH_PARALLEL_LOOP_HD(512);
    default:
      break;
  }
#endif

  // generic path
  LAUNCH_PARALLEL_LOOP(
      const input_t* __restrict__ gate_ptr{nullptr}; if constexpr (NormTraits<M>::has_gate) {
        gate_ptr = gate + p.output_offset(b, h, t);
      } NormReduceGeneric<M, input_t, false, param_t, has_bias>::
          apply(out + p.output_offset(b, h, t), input + p.input_offset(b, h, t), gate_ptr, nullptr, p, p.D));
}

template <NormMode M, typename scalar_t, bool has_bias = NormTraits<M>::has_bias>
void fused_add_norm4d_kernel_impl(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ input,
    scalar_t* __restrict__ residual,
    const NormParams& p,
    const NormParams& residual_params,
    bool output_uses_input_stride = false) {
  LAUNCH_PARALLEL_LOOP(
      const int64_t out_offset = output_uses_input_stride ? p.input_offset(b, h, t) : p.output_offset(b, h, t);
      scalar_t* __restrict__ residual_ptr = residual + residual_params.input_offset(b, h, t);
      NormReduceGeneric<M, scalar_t, true, scalar_t, has_bias>::apply(
          out + out_offset, input + p.input_offset(b, h, t), nullptr, residual_ptr, p, p.D));
}

template <NormMode M, typename scalar_t, bool copy_gate = false>
void fused_qk_norm4d_kernel_impl(
    scalar_t* __restrict__ q_out,
    scalar_t* __restrict__ k_out,
    scalar_t* __restrict__ gate_out,
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ k,
    const NormParams& params_q,
    const NormParams& params_k) {
  at::parallel_for(0, params_q.B, 0, [&](int64_t begin, int64_t end) {
    for (int64_t b = begin; b < end; ++b) {
      for (int64_t h = 0; h < params_q.H /*num_head*/; ++h) {
        const int64_t q_offset = params_q.input_offset(b, h, /*t*/ 0);
        const int64_t out_offset = params_q.output_offset(b, h, /*t*/ 0);
        NormReduceGeneric<M, scalar_t, false>::apply(
            q_out + out_offset, q + q_offset, nullptr, nullptr, params_q, params_q.D);
        if constexpr (copy_gate) {
          std::memcpy(gate_out + out_offset, q + q_offset + params_q.D, params_q.D * sizeof(scalar_t));
        }
      }
      for (int64_t h = 0; h < params_k.H /*num_head_kv*/; ++h) {
        NormReduceGeneric<M, scalar_t, false>::apply(
            k_out + params_k.output_offset(b, h, /*t*/ 0),
            k + params_k.input_offset(b, h, /*t*/ 0),
            nullptr,
            nullptr,
            params_k,
            params_k.D);
      }
    }
  });
}

template <typename scalar_t>
float sum_squares(const scalar_t* __restrict__ input, int64_t size) {
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  constexpr int kVecSize = bVec::size();

  fVec sum_fvec{0.f};
  float sum_val{0.f};
  int64_t i = 0;
  for (; i <= size - kVecSize; i += kVecSize) {
    auto [input_fvec0, input_fvec1] = load_float_vec2(input + i);
    sum_fvec += input_fvec0 * input_fvec0;
    sum_fvec += input_fvec1 * input_fvec1;
  }
  for (; i < size; ++i) {
    const float input_val = static_cast<float>(input[i]);
    sum_val += input_val * input_val;
  }
  return sum_val + vec_reduce_sum(sum_fvec);
}

template <NormMode M, typename scalar_t>
void fused_dual_residual_norm_kernel_impl(
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ mid,
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ residual,
    const NormParams& x_params,
    const NormParams& r_params,
    const NormParams& mid_params) {
  at::parallel_for(0, x_params.rows(), 0, [&](int64_t begin, int64_t end) {
    int64_t b{0}, h{0}, t{0};
    data_index_init(begin, b, x_params.B, h, x_params.H, t, x_params.T);
    for (int64_t i = begin; i < end; ++i) {
      const scalar_t* __restrict__ x_row = x + x_params.input_offset(b, h, t);
      const scalar_t* __restrict__ r_row = residual + r_params.input_offset(b, h, t);
      scalar_t* __restrict__ mid_row = mid + x_params.output_offset(b, h, t);
      scalar_t* __restrict__ output_row = output + mid_params.output_offset(b, h, t);
      // stage 1: mid = norm(x) + residual
      NormReduceGeneric<M, scalar_t, false, scalar_t, NormTraits<M>::has_bias, true>::apply(
          mid_row, x_row, nullptr, nullptr, x_params, x_params.D, r_row);
      // stage 2: output = norm(mid)
      NormReduceGeneric<M, scalar_t, false>::apply(output_row, mid_row, nullptr, nullptr, mid_params, mid_params.D);
      data_index_step(b, x_params.B, h, x_params.H, t, x_params.T);
    }
  });
}

template <typename scalar_t>
void fused_qk_norm_sumsq_kernel_impl(
    float* __restrict__ sum_sq,
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ k,
    const NormParams& q_params,
    const NormParams& k_params) {
  at::parallel_for(0, q_params.B, 0, [&](int64_t begin, int64_t end) {
    for (int64_t b = begin; b < end; ++b) {
      sum_sq[b * 2] = sum_squares(q + q_params.input_offset(b, 0, 0), q_params.D);
      sum_sq[b * 2 + 1] = sum_squares(k + k_params.input_offset(b, 0, 0), k_params.D);
    }
  });
}

template <NormMode M, typename scalar_t>
void apply_norm_from_stats(
    scalar_t* __restrict__ output,
    const scalar_t* __restrict__ input,
    const NormParams& params,
    int64_t size,
    float sum,
    float sum_sq,
    int64_t tp_world_size) {
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  constexpr int kVecSize = bVec::size();

  const bool use_bias = params.bias != nullptr;
  float mean = 0.f;
  float variance = 0.f;
  const float global_size = static_cast<float>(size * tp_world_size);

  if constexpr (NormTraits<M>::has_mean) {
    mean = sum / global_size;
    variance = (sum_sq / global_size) - (mean * mean);
  } else {
    variance = sum_sq / global_size;
  }
  const float scale = 1.f / std::sqrt(variance + params.eps);
  const fVec scale_fvec{scale};
  const fVec mean_fvec{mean};
  const fVec shift_fvec{params.shift};

  int64_t i = 0;
  for (; i <= size - kVecSize; i += kVecSize) {
    auto [x_fvec0, x_fvec1] = load_float_vec2(input + i);
    if constexpr (NormTraits<M>::has_mean) {
      x_fvec0 = (x_fvec0 - mean_fvec) * scale_fvec;
      x_fvec1 = (x_fvec1 - mean_fvec) * scale_fvec;
    } else {
      x_fvec0 = x_fvec0 * scale_fvec;
      x_fvec1 = x_fvec1 * scale_fvec;
    }
    if constexpr (NormTraits<M>::has_weight) {
      auto [w_fvec0, w_fvec1] = load_float_vec2(static_cast<const scalar_t*>(params.weight) + i);
      if constexpr (NormTraits<M>::has_shift) {
        w_fvec0 = NormTraits<M>::apply_shift(w_fvec0, shift_fvec);
        w_fvec1 = NormTraits<M>::apply_shift(w_fvec1, shift_fvec);
      }
      x_fvec0 = NormTraits<M>::apply_weight(x_fvec0, w_fvec0);
      x_fvec1 = NormTraits<M>::apply_weight(x_fvec1, w_fvec1);
    }
    if constexpr (NormTraits<M>::has_bias) {
      if (use_bias) {
        auto [b_fvec0, b_fvec1] = load_float_vec2(static_cast<const scalar_t*>(params.bias) + i);
        x_fvec0 = NormTraits<M>::apply_bias(x_fvec0, b_fvec0);
        x_fvec1 = NormTraits<M>::apply_bias(x_fvec1, b_fvec1);
      }
    }

    convert_from_float_ext<scalar_t>(x_fvec0, x_fvec1).store(output + i);
  }

  for (; i < size; ++i) {
    float x_val = static_cast<float>(input[i]);
    if constexpr (NormTraits<M>::has_mean) {
      x_val = (x_val - mean) * scale;
    } else {
      x_val = x_val * scale;
    }
    if constexpr (NormTraits<M>::has_weight) {
      float w_val = static_cast<float>(static_cast<const scalar_t*>(params.weight)[i]);
      if constexpr (NormTraits<M>::has_shift) {
        w_val = NormTraits<M>::apply_shift(w_val, params.shift);
      }
      x_val = NormTraits<M>::apply_weight(x_val, w_val);
    }
    if constexpr (NormTraits<M>::has_bias) {
      if (use_bias) {
        const float b_val = static_cast<float>(static_cast<const scalar_t*>(params.bias)[i]);
        x_val = NormTraits<M>::apply_bias(x_val, b_val);
      }
    }
    output[i] = static_cast<scalar_t>(x_val);
  }
}

template <NormMode M, typename scalar_t>
void fused_qk_norm_apply_from_stats_kernel_impl(
    scalar_t* __restrict__ q_out,
    scalar_t* __restrict__ k_out,
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ k,
    const float* __restrict__ sum,
    const float* __restrict__ sum_sq,
    const NormParams& q_params,
    const NormParams& k_params,
    int64_t tp_world_size) {
  if constexpr (NormTraits<M>::has_mean) {
    TORCH_INTERNAL_ASSERT(sum != nullptr);
  }
  at::parallel_for(0, q_params.B, 0, [&](int64_t begin, int64_t end) {
    for (int64_t b = begin; b < end; ++b) {
      float q_sum = 0.f;
      float k_sum = 0.f;
      if constexpr (NormTraits<M>::has_mean) {
        q_sum = sum[b * 2];
        k_sum = sum[b * 2 + 1];
      }
      apply_norm_from_stats<M>(
          q_out + q_params.output_offset(b, 0, 0),
          q + q_params.input_offset(b, 0, 0),
          q_params,
          q_params.D,
          q_sum,
          sum_sq[b * 2],
          tp_world_size);
      apply_norm_from_stats<M>(
          k_out + k_params.output_offset(b, 0, 0),
          k + k_params.input_offset(b, 0, 0),
          k_params,
          k_params.D,
          k_sum,
          sum_sq[b * 2 + 1],
          tp_world_size);
    }
  });
}

#undef LAUNCH_PARALLEL_LOOP
#undef LAUNCH_PARALLEL_LOOP_HD
}  // anonymous namespace

template <int... Dims>
inline void CHECK_INPUT_ND(const at::Tensor& tensor) {
  static_assert(sizeof...(Dims) > 0);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(tensor);
  const int64_t dim = tensor.dim();
  const bool dim_ok = ((dim == Dims) || ...);
  TORCH_CHECK(dim_ok, "Expected input dim to match template constraints, got ", dim);
}

inline void CHECK_NORM_PARAMETER(const at::Tensor& tensor, int64_t hidden_size) {
  TORCH_CHECK(tensor.sizes() == at::IntArrayRef{hidden_size}, "Expected parameter shape [", hidden_size, "]");
  TORCH_CHECK(
      tensor.scalar_type() == at::kHalf || tensor.scalar_type() == at::kBFloat16 || tensor.scalar_type() == at::kFloat,
      "Expected parameter dtype to be float16, bfloat16, or float32, got ",
      tensor.scalar_type());
  CHECK_INPUT(tensor);
}

// input : {batch_size, hidden_size}
at::Tensor l2norm_cpu(at::Tensor& input, double eps) {
  const auto st = input.scalar_type();
  CHECK_INPUT_ND<2>(input);
  NormParams p{input, static_cast<float>(eps)};

  at::Tensor output = at::empty_like(input);
  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "l2norm_kernel", [&] {
    norm4d_kernel_impl<NormMode::L2Norm, scalar_t>(output.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(), p);
  });
  return output;
}

// input : {batch_size, hidden_size} or {batch_size, seq_len, hidden_size}
// weight: {hidden_size}
at::Tensor rmsnorm_cpu(at::Tensor& input, at::Tensor& weight, double eps) {
  const auto st = input.scalar_type();
  CHECK_INPUT_ND<2, 3>(input);
  CHECK_INPUT_SHAPE_DTYPE<false>(weight, {input.size(-1)}, st);

  NormParams p{input, static_cast<float>(eps)};
  p.weight = weight.data_ptr();

  at::Tensor output = at::empty_like(input);
  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "rmsnorm_kernel", [&] {
    norm4d_kernel_impl<NormMode::RMSNorm, scalar_t>(output.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(), p);
  });
  return output;
}

// input : {batch_size, hidden_size}
// weight: {hidden_size}
at::Tensor gemma_rmsnorm_cpu(at::Tensor& input, at::Tensor& weight, double eps) {
  CHECK_INPUT_ND<2>(input);
  const auto st = input.scalar_type();
  CHECK_INPUT_SHAPE_DTYPE<false>(weight, {input.size(-1)}, st);

  NormParams p{input, static_cast<float>(eps)};
  p.weight = weight.data_ptr();
  p.shift = 1.f;

  at::Tensor output = at::empty_like(input);
  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "gemma_rmsnorm_kernel", [&] {
    norm4d_kernel_impl<NormMode::GemmaNorm, scalar_t>(output.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(), p);
  });
  return output;
}

// input : {batch_size, hidden_size} or {batch_size, num_head, seq_len, head_dim}
// weight: {hidden_size}
at::Tensor gemma3_rmsnorm_cpu(at::Tensor& input, at::Tensor& weight, double eps) {
  const auto st = input.scalar_type();
  CHECK_INPUT_ND<2, 4>(input);
  CHECK_INPUT_SHAPE_DTYPE<false>(weight, {input.size(-1)}, st);

  NormParams p{input, static_cast<float>(eps)};
  p.weight = weight.data_ptr();
  p.shift = 1.f;

  at::Tensor output = at::empty_like(input);
  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "gemma3_rmsnorm_kernel", [&] {
    norm4d_kernel_impl<NormMode::GemmaNorm, scalar_t>(output.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(), p);
  });
  return output;
}

// Gemma4RMSNorm: with_scale ? norm(x) * (weight + scale_shift) : norm(x)
// input : {batch_size, hidden_size} or {batch_size, seq_len, hidden_size}
// weight: {hidden_size}
at::Tensor gemma4_rmsnorm_cpu(at::Tensor& input, at::Tensor& weight, double eps, double scale_shift, bool with_scale) {
  const auto st = input.scalar_type();
  CHECK_INPUT_ND<2, 3>(input);
  CHECK_INPUT_SHAPE_DTYPE<false>(weight, {input.size(-1)}, st);

  NormParams p{input, static_cast<float>(eps)};
  p.weight = weight.data_ptr();
  p.shift = static_cast<float>(scale_shift);

  at::Tensor output = at::empty_like(input);
  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "gemma4_rmsnorm_kernel", [&] {
    if (with_scale) {
      norm4d_kernel_impl<NormMode::GemmaNorm, scalar_t>(output.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(), p);
    } else {
      norm4d_kernel_impl<NormMode::L2Norm, scalar_t>(output.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(), p);
    }
  });
  return output;
}

// input : {batch_size, hidden_size} or {batch_size, seq_len, hidden_size}
// weight: {hidden_size}
// bias  : {hidden_size}
at::Tensor
layernorm_cpu(const at::Tensor& input, const at::Tensor& weight, const std::optional<at::Tensor>& bias, double eps) {
  const auto st = input.scalar_type();
  const int64_t hidden_size = input.size(-1);
  CHECK_INPUT_ND<2, 3>(input);
  TORCH_CHECK(
      st == at::kHalf || st == at::kBFloat16 || st == at::kFloat,
      "Expected input dtype to be float16, bfloat16, or float32, got ",
      st);
  CHECK_NORM_PARAMETER(weight, hidden_size);
  if (bias.has_value()) {
    CHECK_NORM_PARAMETER(bias.value(), hidden_size);
    TORCH_CHECK(
        bias.value().scalar_type() == weight.scalar_type(),
        "Expected bias dtype to match weight dtype, got ",
        bias.value().scalar_type(),
        " vs ",
        weight.scalar_type());
  }

  NormParams p{input, static_cast<float>(eps)};
  p.weight = weight.data_ptr();
  p.bias = bias.has_value() ? bias.value().data_ptr() : nullptr;

  at::Tensor output = at::empty_like(input);
  CPU_DISPATCH_FLOATING_TYPES_EXT(st, weight.scalar_type(), "layernorm_kernel", [&] {
    AT_DISPATCH_BOOL(bias.has_value(), has_bias, [&] {
      norm4d_kernel_impl<NormMode::LayerNorm, scalar_t, param_t, has_bias>(
          output.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(), p);
    });
  });
  return output;
}

// input : {batch_size, hidden_size}
// weight: {hidden_size}
// gate: {batch_size, hidden_size}
at::Tensor fused_rmsnorm_gated_cpu(
    at::Tensor& input, at::Tensor& weight, at::Tensor& gate, double eps, const std::string& activation) {
  const auto st = input.scalar_type();
  const int64_t batch_size = input.size(0);
  const int64_t hidden_size = input.size(-1);
  CHECK_INPUT_ND<2>(input);
  CHECK_INPUT_SHAPE_DTYPE<false>(weight, {hidden_size}, st);
  CHECK_INPUT_SHAPE_DTYPE<false>(gate, {batch_size, hidden_size}, st);

  const bool is_sigmoid = (activation == "sigmoid");
  TORCH_CHECK(
      is_sigmoid || activation == "silu" || activation == "swish",
      "Unsupported activation for fused_rmsnorm_gated_cpu: ",
      activation,
      ". Expected 'silu', 'swish', or 'sigmoid'.");

  NormParams p{input, static_cast<float>(eps)};
  p.weight = weight.data_ptr();

  at::Tensor output = at::empty_like(input);
  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "fused_rmsnorm_gated_kernel", [&] {
    if (is_sigmoid) {
      norm4d_kernel_impl<NormMode::RMSNormGatedSigmoid, scalar_t>(
          output.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(), p, gate.data_ptr<scalar_t>());
    } else {
      norm4d_kernel_impl<NormMode::RMSNormGated, scalar_t>(
          output.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(), p, gate.data_ptr<scalar_t>());
    }
  });
  return output;
}

// Mamba2 gated RMSNorm (norm after gate), grouped:
//   y = weight * rmsnorm_group(x * SiLU(gate))
// input : {num_tokens, hidden_size}, last dim contiguous
// gate  : {num_tokens, hidden_size}, last dim contiguous (may be a strided split view)
// weight: {hidden_size}
// group_size must divide hidden_size
at::Tensor mamba_gated_rmsnorm_cpu(
    const at::Tensor& input, const at::Tensor& gate, const at::Tensor& weight, int64_t group_size, double eps) {
  RECORD_FUNCTION("sgl-kernel::mamba_gated_rmsnorm_cpu", std::vector<c10::IValue>({input, gate}));
  CHECK_DIM(2, input);
  CHECK_DIM(2, gate);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(input);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(gate);
  const auto st = input.scalar_type();
  const int64_t M = input.size(0);
  const int64_t hidden = input.size(1);
  CHECK_EQ(gate.size(0), M);
  CHECK_EQ(gate.size(1), hidden);
  CHECK_EQ(gate.scalar_type(), st);
  CHECK_EQ(weight.numel(), hidden);
  TORCH_CHECK(group_size > 0 && hidden % group_size == 0, "group_size must divide hidden_size");
  auto w = weight.to(st).contiguous();
  at::Tensor output = at::empty({M, hidden}, input.options());
  const int64_t ngroups = hidden / group_size;
  const int64_t in_stride = input.stride(0);
  const int64_t g_stride = gate.stride(0);
  const float feps = static_cast<float>(eps);

  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "mamba_gated_rmsnorm_kernel", [&] {
    using bVec = at::vec::Vectorized<scalar_t>;
    using fVec = at::vec::Vectorized<float>;
    constexpr int64_t kVecSize = bVec::size();
    constexpr int64_t kStackBufSize = 4096;
    const scalar_t* in_ptr = input.data_ptr<scalar_t>();
    const scalar_t* g_ptr = gate.data_ptr<scalar_t>();
    const scalar_t* w_ptr = w.data_ptr<scalar_t>();
    scalar_t* out_ptr = output.data_ptr<scalar_t>();

    const int num_threads = at::get_num_threads();
    at::Tensor scratch = group_size > kStackBufSize
                             ? at::empty({num_threads, group_size}, input.options().dtype(at::kFloat))
                             : at::Tensor();
    float* scratch_ptr = scratch.defined() ? scratch.data_ptr<float>() : nullptr;

    at::parallel_for(0, M * ngroups, 0, [&](int64_t begin, int64_t end) {
      alignas(64) float stack_buf[kStackBufSize];
      float* __restrict__ buf = scratch_ptr != nullptr ? scratch_ptr + at::get_thread_num() * group_size : stack_buf;
      for (int64_t i = begin; i < end; ++i) {
        const int64_t m = i / ngroups;
        const int64_t off = (i % ngroups) * group_size;
        const scalar_t* x = in_ptr + m * in_stride + off;
        const scalar_t* g = g_ptr + m * g_stride + off;
        const scalar_t* wp = w_ptr + off;
        scalar_t* y = out_ptr + m * hidden + off;

        // pass 1: v = x * silu(g), accumulate v^2
        fVec acc(0.f);
        float acc_s = 0.f;
        int64_t d = 0;
        for (; d <= group_size - kVecSize; d += kVecSize) {
          auto [x0, x1] = at::vec::convert_to_float<scalar_t>(bVec::loadu(x + d));
          auto [g0, g1] = at::vec::convert_to_float<scalar_t>(bVec::loadu(g + d));
          x0 = x0 * fast_silu(g0);
          x1 = x1 * fast_silu(g1);
          x0.store(buf + d);
          x1.store(buf + d + fVec::size());
          acc = at::vec::fmadd(x0, x0, acc);
          acc = at::vec::fmadd(x1, x1, acc);
        }
        for (; d < group_size; ++d) {
          const float gv = static_cast<float>(g[d]);
          const float v = static_cast<float>(x[d]) * (gv / (1.f + std::exp(-gv)));
          buf[d] = v;
          acc_s += v * v;
        }
        const float var = (acc_s + vec_reduce_sum(acc)) / static_cast<float>(group_size);
        const float rs = 1.f / std::sqrt(var + feps);
        const fVec vrs(rs);

        // pass 2: y = v * rs * w
        d = 0;
        for (; d <= group_size - kVecSize; d += kVecSize) {
          auto [w0, w1] = at::vec::convert_to_float<scalar_t>(bVec::loadu(wp + d));
          fVec v0 = fVec::loadu(buf + d) * vrs * w0;
          fVec v1 = fVec::loadu(buf + d + fVec::size()) * vrs * w1;
          convert_from_float_ext<scalar_t>(v0, v1).store(y + d);
        }
        for (; d < group_size; ++d) {
          y[d] = static_cast<scalar_t>(buf[d] * rs * static_cast<float>(wp[d]));
        }
      }
    });
  });
  return output;
}

// input   : {batch_size, hidden_size} or {batch_size, seq_len, hidden_size}
// residual: {batch_size, hidden_size} or {batch_size, seq_len, hidden_size}
// weight  : {hidden_size}
void fused_add_rmsnorm_cpu(at::Tensor& input, at::Tensor& residual, at::Tensor& weight, double eps) {
  const auto st = input.scalar_type();
  CHECK_INPUT_ND<2, 3>(input);
  CHECK_INPUT_SHAPE_DTYPE<true>(residual, input.sizes(), st);
  CHECK_INPUT_SHAPE_DTYPE<false>(weight, {input.size(-1)}, st);

  NormParams p{input, static_cast<float>(eps)};
  p.weight = weight.data_ptr();

  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "fused_add_rmsnorm_kernel", [&] {
    fused_add_norm4d_kernel_impl<NormMode::RMSNorm, scalar_t>(
        input.data_ptr<scalar_t>(),
        input.data_ptr<scalar_t>(),
        residual.data_ptr<scalar_t>(),
        p,
        NormParams{residual, p.eps},
        /*output_uses_input_stride=*/true);
  });
}

// input   : {batch_size, hidden_size}
// residual: {batch_size, hidden_size}
// weight  : {hidden_size}
void gemma_fused_add_rmsnorm_cpu(at::Tensor& input, at::Tensor& residual, at::Tensor& weight, double eps) {
  const auto st = input.scalar_type();
  CHECK_INPUT_ND<2>(input);
  CHECK_INPUT_SHAPE_DTYPE<true>(residual, input.sizes(), st);
  CHECK_INPUT_SHAPE_DTYPE<false>(weight, {input.size(-1)}, st);

  NormParams p{input, static_cast<float>(eps)};
  p.weight = weight.data_ptr();
  p.shift = 1.f;

  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "gemma_fused_add_rmsnorm_kernel", [&] {
    fused_add_norm4d_kernel_impl<NormMode::GemmaNorm, scalar_t>(
        input.data_ptr<scalar_t>(),
        input.data_ptr<scalar_t>(),
        residual.data_ptr<scalar_t>(),
        p,
        NormParams{residual, p.eps},
        /*output_uses_input_stride=*/true);
  });
}

// x       : {batch_size, hidden_size}
// residual: {batch_size, hidden_size}, read-only - `mid` is returned separately
// weight1 : {hidden_size}
// weight2 : {hidden_size}
std::tuple<at::Tensor, at::Tensor> fused_dual_residual_rmsnorm_cpu(
    const at::Tensor& x, const at::Tensor& residual, const at::Tensor& weight1, const at::Tensor& weight2, double eps) {
  const auto st = x.scalar_type();
  CHECK_INPUT_ND<2>(x);
  CHECK_INPUT_ND<2>(residual);
  CHECK_EQ(x.sizes(), residual.sizes());
  CHECK_EQ(st, residual.scalar_type());
  CHECK_INPUT_SHAPE_DTYPE<false>(weight1, {x.size(-1)}, st);
  CHECK_INPUT_SHAPE_DTYPE<false>(weight2, {x.size(-1)}, st);

  at::Tensor mid = at::empty_like(x);
  at::Tensor output = at::empty_like(x);

  NormParams x_params{x, static_cast<float>(eps)};
  x_params.weight = weight1.data_ptr();
  NormParams r_params{residual, static_cast<float>(eps)};
  NormParams mid_params{mid, static_cast<float>(eps)};
  mid_params.weight = weight2.data_ptr();

  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "fused_dual_residual_rmsnorm_kernel", [&] {
    fused_dual_residual_norm_kernel_impl<NormMode::RMSNorm, scalar_t>(
        output.data_ptr<scalar_t>(),
        mid.data_ptr<scalar_t>(),
        x.data_ptr<scalar_t>(),
        residual.data_ptr<scalar_t>(),
        x_params,
        r_params,
        mid_params);
  });
  return std::make_tuple(output, mid);
}

// input   : {batch_size, hidden_size} or {batch_size, seq_len, hidden_size}
// residual: {batch_size, hidden_size} or {batch_size, seq_len, hidden_size}
// weight  : {hidden_size}
// bias    : {hidden_size}
at::Tensor fused_add_layernorm_cpu(
    const at::Tensor& input,
    at::Tensor& residual,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    double eps) {
  const auto st = input.scalar_type();
  const int64_t hidden_size = input.size(-1);
  CHECK_INPUT_ND<2, 3>(input);
  CHECK_INPUT_SHAPE_DTYPE<true>(residual, input.sizes(), st);
  CHECK_INPUT_SHAPE_DTYPE<false>(weight, {hidden_size}, st);
  if (bias.has_value()) {
    CHECK_INPUT_SHAPE_DTYPE<false>(bias.value(), {hidden_size}, st);
  }

  NormParams p{input, static_cast<float>(eps)};
  p.weight = weight.data_ptr();
  p.bias = bias.has_value() ? bias.value().data_ptr() : nullptr;

  at::Tensor output = at::empty_like(input);
  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "fused_add_layernorm_kernel", [&] {
    AT_DISPATCH_BOOL(bias.has_value(), has_bias, [&] {
      fused_add_norm4d_kernel_impl<NormMode::LayerNorm, scalar_t, has_bias>(
          output.data_ptr<scalar_t>(),
          input.data_ptr<scalar_t>(),
          residual.data_ptr<scalar_t>(),
          p,
          NormParams{residual, p.eps});
    });
  });
  return output;
}

// q: {batch_size, q_hidden_size} 2D
// k: {batch_size, k_hidden_size} 2D
std::tuple<at::Tensor, at::Tensor> fused_qk_rmsnorm_cpu(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& q_weight, const at::Tensor& k_weight, double eps) {
  const auto st = q.scalar_type();
  CHECK_INPUT_ND<2>(q);
  CHECK_INPUT_ND<2>(k);

  CHECK_EQ(k.size(0), q.size(0));
  CHECK_EQ(k.scalar_type(), st);
  CHECK_INPUT_SHAPE_DTYPE<false>(q_weight, {q.size(1)}, st);
  CHECK_INPUT_SHAPE_DTYPE<false>(k_weight, {k.size(1)}, st);

  NormParams q_params{q, static_cast<float>(eps)};
  q_params.weight = q_weight.data_ptr();

  NormParams k_params{k, static_cast<float>(eps)};
  k_params.weight = k_weight.data_ptr();

  at::Tensor q_out = at::empty_like(q);
  at::Tensor k_out = at::empty_like(k);
  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "fused_qk_rmsnorm_kernel", [&] {
    fused_qk_norm4d_kernel_impl<NormMode::RMSNorm, scalar_t, false>(
        q_out.data_ptr<scalar_t>(),
        k_out.data_ptr<scalar_t>(),
        nullptr,
        q.data_ptr<scalar_t>(),
        k.data_ptr<scalar_t>(),
        q_params,
        k_params);
  });
  return std::make_tuple(q_out, k_out);
}

// q: {batch_size, local_q_hidden_size} 2D
// k: {batch_size, local_k_hidden_size} 2D
// output: local Q/K squared sums, {batch_size, 2} FP32
at::Tensor fused_qk_rmsnorm_sumsq_cpu(const at::Tensor& q, const at::Tensor& k) {
  const auto st = q.scalar_type();
  CHECK_INPUT_ND<2>(q);
  CHECK_INPUT_ND<2>(k);
  CHECK_EQ(k.size(0), q.size(0));
  CHECK_EQ(k.scalar_type(), st);

  NormParams q_params{q, 0.f};
  NormParams k_params{k, 0.f};
  at::Tensor sum_sq = at::empty({q.size(0), 2}, q.options().dtype(at::kFloat));
  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "fused_qk_rmsnorm_sumsq_kernel", [&] {
    fused_qk_norm_sumsq_kernel_impl<scalar_t>(
        sum_sq.data_ptr<float>(), q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(), q_params, k_params);
  });
  return sum_sq;
}

// q: {batch_size, local_q_hidden_size} 2D
// k: {batch_size, local_k_hidden_size} 2D
// sum_sq: globally reduced Q/K squared sums, {batch_size, 2} FP32
std::tuple<at::Tensor, at::Tensor> fused_qk_rmsnorm_apply_from_stats_cpu(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& q_weight,
    const at::Tensor& k_weight,
    const at::Tensor& sum_sq,
    int64_t tp_world_size,
    double eps) {
  const auto st = q.scalar_type();
  CHECK_INPUT_ND<2>(q);
  CHECK_INPUT_ND<2>(k);
  CHECK_EQ(k.size(0), q.size(0));
  CHECK_EQ(k.scalar_type(), st);
  CHECK_INPUT_SHAPE_DTYPE<false>(q_weight, {q.size(1)}, st);
  CHECK_INPUT_SHAPE_DTYPE<false>(k_weight, {k.size(1)}, st);
  CHECK_INPUT_SHAPE_DTYPE<true>(sum_sq, {q.size(0), 2}, at::kFloat);
  TORCH_CHECK(tp_world_size > 0, "tp_world_size must be positive, got ", tp_world_size);

  NormParams q_params{q, static_cast<float>(eps)};
  q_params.weight = q_weight.data_ptr();
  NormParams k_params{k, static_cast<float>(eps)};
  k_params.weight = k_weight.data_ptr();
  at::Tensor q_out = at::empty_like(q);
  at::Tensor k_out = at::empty_like(k);
  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "fused_qk_rmsnorm_apply_kernel", [&] {
    fused_qk_norm_apply_from_stats_kernel_impl<NormMode::RMSNorm, scalar_t>(
        q_out.data_ptr<scalar_t>(),
        k_out.data_ptr<scalar_t>(),
        q.data_ptr<scalar_t>(),
        k.data_ptr<scalar_t>(),
        nullptr,
        sum_sq.data_ptr<float>(),
        q_params,
        k_params,
        tp_world_size);
  });
  return std::make_tuple(q_out, k_out);
}

// q : {batch_size, num_head * head_dim} 2D
// k : {batch_size, num_head_kv * head_dim} 2D
std::tuple<at::Tensor, at::Tensor> fused_qk_gemma_rmsnorm_cpu(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& q_weight,
    const at::Tensor& k_weight,
    double eps,
    int64_t head_dim) {
  const auto st = q.scalar_type();
  CHECK_INPUT_ND<2>(q);
  CHECK_INPUT_ND<2>(k);

  int64_t batch_size = q.size(0);
  int64_t num_head = q.size(1) / head_dim;
  int64_t num_head_kv = k.size(1) / head_dim;
  CHECK_EQ(k.size(0), batch_size);
  CHECK_EQ(k.scalar_type(), st);
  CHECK_INPUT_SHAPE_DTYPE<false>(q_weight, {head_dim}, st);
  CHECK_INPUT_SHAPE_DTYPE<false>(k_weight, {head_dim}, st);

  NormParams q_params{q, static_cast<float>(eps)};
  q_params.H = num_head;
  q_params.D = head_dim;
  q_params.i_strideH = head_dim;
  q_params.weight = q_weight.data_ptr();
  q_params.shift = 1.f;

  NormParams k_params{k, static_cast<float>(eps)};
  k_params.H = num_head_kv;
  k_params.D = head_dim;
  k_params.i_strideH = head_dim;
  k_params.weight = k_weight.data_ptr();
  k_params.shift = 1.f;

  at::Tensor q_out = at::empty_like(q);
  at::Tensor k_out = at::empty_like(k);
  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "fused_qk_gemma_rmsnorm_kernel", [&] {
    fused_qk_norm4d_kernel_impl<NormMode::GemmaNorm, scalar_t, false>(
        q_out.data_ptr<scalar_t>(),
        k_out.data_ptr<scalar_t>(),
        nullptr,
        q.data_ptr<scalar_t>(),
        k.data_ptr<scalar_t>(),
        q_params,
        k_params);
  });
  return std::make_tuple(q_out, k_out);
}

// q_gate : {batch_size, num_head * head_dim * 2} 2D, interleaved per head as [q_h, gate_h]
// k      : {batch_size, num_head_kv * head_dim} 2D
std::tuple<at::Tensor, at::Tensor, at::Tensor> fused_qk_gemma_rmsnorm_with_gate_cpu(
    const at::Tensor& q_gate,
    const at::Tensor& k,
    const at::Tensor& q_weight,
    const at::Tensor& k_weight,
    double eps,
    int64_t head_dim,
    int64_t num_head) {
  const auto st = q_gate.scalar_type();
  CHECK_INPUT_ND<2>(q_gate);
  CHECK_INPUT_ND<2>(k);

  int64_t batch_size = q_gate.size(0);
  int64_t num_head_kv = k.size(1) / head_dim;
  CHECK_EQ(q_gate.size(1), num_head * head_dim * 2);
  CHECK_EQ(k.size(0), batch_size);
  CHECK_EQ(k.scalar_type(), st);
  CHECK_INPUT_SHAPE_DTYPE<false>(q_weight, {head_dim}, st);
  CHECK_INPUT_SHAPE_DTYPE<false>(k_weight, {head_dim}, st);

  NormParams q_params{q_gate, static_cast<float>(eps)};
  q_params.H = num_head;
  q_params.D = head_dim;
  q_params.i_strideH = head_dim * 2;
  q_params.weight = q_weight.data_ptr();
  q_params.shift = 1.f;

  NormParams k_params{k, static_cast<float>(eps)};
  k_params.H = num_head_kv;
  k_params.D = head_dim;
  k_params.i_strideH = head_dim;
  k_params.weight = k_weight.data_ptr();
  k_params.shift = 1.f;

  at::Tensor q_out = at::empty({batch_size * num_head, head_dim}, q_gate.options());
  at::Tensor k_out = at::empty({batch_size * num_head_kv, head_dim}, k.options());
  at::Tensor gate_out = at::empty_like(q_out);
  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "fused_qk_gemma_rmsnorm_with_gate_kernel", [&] {
    fused_qk_norm4d_kernel_impl<NormMode::GemmaNorm, scalar_t, true>(
        q_out.data_ptr<scalar_t>(),
        k_out.data_ptr<scalar_t>(),
        gate_out.data_ptr<scalar_t>(),
        q_gate.data_ptr<scalar_t>(),
        k.data_ptr<scalar_t>(),
        q_params,
        k_params);
  });
  return std::make_tuple(q_out, k_out, gate_out);
}

namespace {

template <typename scalar_t>
inline void
fused_qk_norm_per_head(scalar_t* __restrict__ data, const scalar_t* __restrict__ weight, int64_t D, float eps) {
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  constexpr int64_t kVecSize = bVec::size();

  fVec sum2_fvec{0.f};
  float sum2_val{0.f};

  int64_t d = 0;
#pragma GCC unroll 4
  for (; d <= D - kVecSize; d += kVecSize) {
    auto [x_fvec0, x_fvec1] = load_float_vec2(data + d);
    sum2_fvec += x_fvec0 * x_fvec0;
    sum2_fvec += x_fvec1 * x_fvec1;
  }
  for (; d < D; ++d) {
    const float x_val = static_cast<float>(data[d]);
    sum2_val += x_val * x_val;
  }

  const float scale = 1.f / std::sqrt((sum2_val + vec_reduce_sum(sum2_fvec)) / D + eps);
  const fVec scale_fvec{scale};

  d = 0;
#pragma GCC unroll 4
  for (; d <= D - kVecSize; d += kVecSize) {
    auto [x_fvec0, x_fvec1] = load_float_vec2(data + d);
    auto [w_fvec0, w_fvec1] = load_float_vec2(weight + d);
    convert_from_float_ext<scalar_t>(x_fvec0 * scale_fvec * w_fvec0, x_fvec1 * scale_fvec * w_fvec1).store(data + d);
  }
  for (; d < D; ++d) {
    data[d] = static_cast<scalar_t>(static_cast<float>(data[d]) * scale * static_cast<float>(weight[d]));
  }
}

template <typename scalar_t>
void fused_qk_norm_kernel_impl(
    scalar_t* __restrict__ q,
    scalar_t* __restrict__ k,
    const scalar_t* __restrict__ q_weight,
    const scalar_t* __restrict__ k_weight,
    int64_t num_tokens,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t q_stride,
    int64_t k_stride,
    float eps) {
  const int64_t num_qk_heads = num_q_heads + num_kv_heads;

  at::parallel_for(0, num_tokens * num_qk_heads, 0, [&](int64_t begin, int64_t end) {
    for (int64_t work = begin; work < end; ++work) {
      const int64_t token = work / num_qk_heads;
      const int64_t local_head = work % num_qk_heads;
      const bool is_q = local_head < num_q_heads;

      scalar_t* __restrict__ data = is_q ? q + token * q_stride + local_head * head_dim
                                         : k + token * k_stride + (local_head - num_q_heads) * head_dim;
      fused_qk_norm_per_head<scalar_t>(data, is_q ? q_weight : k_weight, head_dim, eps);
    }
  });
}

template <typename scalar_t>
inline void fused_qk_norm_rope_apply_interleaved(
    scalar_t* __restrict__ data, const scalar_t* __restrict__ cache, int64_t rotary_dim) {
  constexpr int64_t kVecSize = at::vec::Vectorized<scalar_t>::size();
  const int64_t half_rotary = rotary_dim / 2;

  int64_t d = 0;
  for (; d <= rotary_dim - kVecSize; d += kVecSize) {
    auto [xy0, xy1] = load_float_vec2(data + d);
    auto [x, y] = at::vec::deinterleave2(xy0, xy1);
    auto cos = load_float_vec(cache + d / 2);
    auto sin = load_float_vec(cache + half_rotary + d / 2);
    auto out0 = x * cos - y * sin;
    auto out1 = y * cos + x * sin;
    std::tie(xy0, xy1) = at::vec::interleave2(out0, out1);
    convert_from_float_ext<scalar_t>(xy0, xy1).store(data + d);
  }
  for (; d < rotary_dim; d += 2) {
    const float x = static_cast<float>(data[d]);
    const float y = static_cast<float>(data[d + 1]);
    const float c = static_cast<float>(cache[d / 2]);
    const float s = static_cast<float>(cache[half_rotary + d / 2]);
    data[d] = static_cast<scalar_t>(x * c - y * s);
    data[d + 1] = static_cast<scalar_t>(y * c + x * s);
  }
}

template <typename scalar_t>
inline void
fused_qk_norm_rope_apply_neox(scalar_t* __restrict__ data, const scalar_t* __restrict__ cache, int64_t rotary_dim) {
  constexpr int64_t kVecSize = at::vec::Vectorized<scalar_t>::size();
  const int64_t half_rotary = rotary_dim / 2;

  int64_t d = 0;
  for (; d <= half_rotary - kVecSize; d += kVecSize) {
    auto [x0, x1] = load_float_vec2(data + d);
    auto [y0, y1] = load_float_vec2(data + half_rotary + d);
    auto [cos0, cos1] = load_float_vec2(cache + d);
    auto [sin0, sin1] = load_float_vec2(cache + half_rotary + d);
    auto out0 = x0 * cos0 - y0 * sin0;
    auto out1 = x1 * cos1 - y1 * sin1;
    auto out2 = y0 * cos0 + x0 * sin0;
    auto out3 = y1 * cos1 + x1 * sin1;
    convert_from_float_ext<scalar_t>(out0, out1).store(data + d);
    convert_from_float_ext<scalar_t>(out2, out3).store(data + half_rotary + d);
  }
  for (; d < half_rotary; ++d) {
    const float x = static_cast<float>(data[d]);
    const float y = static_cast<float>(data[d + half_rotary]);
    const float c = static_cast<float>(cache[d]);
    const float s = static_cast<float>(cache[half_rotary + d]);
    data[d] = static_cast<scalar_t>(x * c - y * s);
    data[d + half_rotary] = static_cast<scalar_t>(y * c + x * s);
  }
}

template <typename scalar_t>
inline void fused_qk_norm_rope_per_head(
    scalar_t* __restrict__ data,
    const scalar_t* __restrict__ weight,
    int64_t head_dim,
    int64_t rotary_dim,
    const scalar_t* __restrict__ cache_row,
    bool is_neox,
    float eps) {
  fused_qk_norm_per_head<scalar_t>(data, weight, head_dim, eps);

  if (is_neox) {
    fused_qk_norm_rope_apply_neox<scalar_t>(data, cache_row, rotary_dim);
  } else {
    fused_qk_norm_rope_apply_interleaved<scalar_t>(data, cache_row, rotary_dim);
  }
}

template <typename scalar_t>
void fused_qk_norm_rope_kernel_impl(
    scalar_t* __restrict__ q,
    scalar_t* __restrict__ k,
    const scalar_t* __restrict__ q_weight,
    const scalar_t* __restrict__ k_weight,
    int64_t num_tokens,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t q_stride,
    int64_t k_stride,
    float eps,
    bool is_neox,
    const int64_t* __restrict__ position_ids,
    const scalar_t* __restrict__ cos_sin_cache,
    int64_t rotary_dim) {
  const int64_t num_qk_heads = num_q_heads + num_kv_heads;
  at::parallel_for(0, num_tokens * num_qk_heads, 0, [&](int64_t begin, int64_t end) {
    for (int64_t work = begin; work < end; ++work) {
      const int64_t token = work / num_qk_heads;
      const int64_t local_head = work % num_qk_heads;
      const bool is_q = local_head < num_q_heads;

      scalar_t* __restrict__ data = is_q ? q + token * q_stride + local_head * head_dim
                                         : k + token * k_stride + (local_head - num_q_heads) * head_dim;
      const scalar_t* __restrict__ cache_row = cos_sin_cache + position_ids[token] * rotary_dim;
      fused_qk_norm_rope_per_head<scalar_t>(
          data, is_q ? q_weight : k_weight, head_dim, rotary_dim, cache_row, is_neox, eps);
    }
  });
}

}  // anonymous namespace

void fused_qk_norm_cpu(
    at::Tensor& q, at::Tensor& k, const at::Tensor& q_weight, const at::Tensor& k_weight, double eps) {
  const auto st = q.scalar_type();
  CHECK_INPUT_ND<2>(q);
  CHECK_INPUT_ND<2>(k);
  CHECK_EQ(k.size(0), q.size(0));
  CHECK_EQ(k.scalar_type(), st);

  const int64_t head_dim = q_weight.numel();
  CHECK_GT(head_dim, 0);
  CHECK_INPUT_SHAPE_DTYPE<false>(q_weight, {head_dim}, st);
  CHECK_INPUT_SHAPE_DTYPE<false>(k_weight, {head_dim}, st);
  CHECK_EQ(q.size(1) % head_dim, 0);
  CHECK_EQ(k.size(1) % head_dim, 0);

  const int64_t num_tokens = q.size(0);
  if (num_tokens == 0) return;

  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "fused_qk_norm_kernel", [&] {
    fused_qk_norm_kernel_impl<scalar_t>(
        q.data_ptr<scalar_t>(),
        k.data_ptr<scalar_t>(),
        q_weight.data_ptr<scalar_t>(),
        k_weight.data_ptr<scalar_t>(),
        num_tokens,
        q.size(1) / head_dim,
        k.size(1) / head_dim,
        head_dim,
        q.stride(0),
        k.stride(0),
        static_cast<float>(eps));
  });
}

void fused_qk_norm_rope_cpu(
    at::Tensor& q,
    at::Tensor& k,
    const at::Tensor& q_weight,
    const at::Tensor& k_weight,
    double eps,
    bool is_neox,
    const at::Tensor& position_ids,
    const at::Tensor& cos_sin_cache,
    int64_t rotary_dim) {
  const auto st = q.scalar_type();
  CHECK_INPUT_ND<2>(q);
  CHECK_INPUT_ND<2>(k);
  CHECK_EQ(k.size(0), q.size(0));
  CHECK_EQ(k.scalar_type(), st);
  CHECK_DIM(1, position_ids);
  CHECK_EQ(position_ids.size(0), q.size(0));
  TORCH_CHECK(
      position_ids.scalar_type() == at::kLong || position_ids.scalar_type() == at::kInt,
      "position_ids must be int32 or int64, got ",
      position_ids.scalar_type());
  CHECK_INPUT_ND<2>(cos_sin_cache);
  CHECK_EQ(cos_sin_cache.scalar_type(), st);
  CHECK_EQ(cos_sin_cache.size(1), rotary_dim);

  const int64_t head_dim = q_weight.numel();
  CHECK_GT(head_dim, 0);
  CHECK_INPUT_SHAPE_DTYPE<false>(q_weight, {head_dim}, st);
  CHECK_INPUT_SHAPE_DTYPE<false>(k_weight, {head_dim}, st);
  CHECK_EQ(q.size(1) % head_dim, 0);
  CHECK_EQ(k.size(1) % head_dim, 0);
  TORCH_CHECK(rotary_dim > 0 && rotary_dim <= head_dim, "rotary_dim must be in (0, head_dim]");
  TORCH_CHECK(rotary_dim % 2 == 0, "rotary_dim must be even, got ", rotary_dim);

  const int64_t num_tokens = q.size(0);
  if (num_tokens == 0) return;

  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "fused_qk_norm_rope_kernel", [&] {
    std::vector<int64_t> position_ids_i64;
    const int64_t* pos_ptr;
    if (position_ids.scalar_type() == at::kInt) {
      position_ids_i64.resize(num_tokens);
      const int* position_ids_i32 = position_ids.data_ptr<int>();
      std::copy(position_ids_i32, position_ids_i32 + num_tokens, position_ids_i64.begin());
      pos_ptr = position_ids_i64.data();
    } else {
      pos_ptr = position_ids.data_ptr<int64_t>();
    }
    fused_qk_norm_rope_kernel_impl<scalar_t>(
        q.data_ptr<scalar_t>(),
        k.data_ptr<scalar_t>(),
        q_weight.data_ptr<scalar_t>(),
        k_weight.data_ptr<scalar_t>(),
        num_tokens,
        q.size(1) / head_dim,
        k.size(1) / head_dim,
        head_dim,
        q.stride(0),
        k.stride(0),
        static_cast<float>(eps),
        is_neox,
        pos_ptr,
        cos_sin_cache.data_ptr<scalar_t>(),
        rotary_dim);
  });
}

namespace {

template <typename scalar_t>
void reduce_sum(scalar_t* __restrict__ out, const char* const* sources, int64_t offset, int64_t size, int world_size) {
  using bVec = at::vec::Vectorized<scalar_t>;
  constexpr int64_t kVecSize = bVec::size();
  const auto* src = reinterpret_cast<const scalar_t*>(sources[0]) + offset;

  int64_t i = 0;
  for (; i <= size - kVecSize; i += kVecSize) {
    auto [sum0, sum1] = load_float_vec2(src + i);
    for (int rank = 1; rank < world_size; ++rank) {
      auto [x0, x1] = load_float_vec2(reinterpret_cast<const scalar_t*>(sources[rank]) + offset + i);
      sum0 += x0;
      sum1 += x1;
    }
    convert_from_float_ext<scalar_t>(sum0, sum1).store(out + i);
  }
  for (; i < size; ++i) {
    float sum = static_cast<float>(src[i]);
    for (int rank = 1; rank < world_size; ++rank) {
      sum += static_cast<float>(reinterpret_cast<const scalar_t*>(sources[rank])[offset + i]);
    }
    out[i] = static_cast<scalar_t>(sum);
  }
}

template <typename scalar_t>
void fused_ar_norm_kernel_impl(
    scalar_t* __restrict__ input,
    scalar_t* __restrict__ residual,
    scalar_t* __restrict__ scratch,
    const NormParams& post,
    const NormParams& pre,
    int64_t row_start,
    int64_t rows,
    const char* const* sources,
    int world_size) {
  const int64_t d = post.D;
  const int64_t scratch_stride = (sources ? 2 : 1) * d;

  at::parallel_for(0, rows, 0, [&](int64_t begin, int64_t end) {
    const int tid = at::get_thread_num();

    scalar_t* post_norm = scratch + tid * scratch_stride;

    for (int64_t i = begin; i < end; ++i) {
      const int64_t offset = (row_start + i) * d;
      const scalar_t* reduced = input + offset;

      if (sources) {
        scalar_t* tmp = post_norm + d;
        reduce_sum(tmp, sources, i * d, d, world_size);
        reduced = tmp;
      }

      NormReduceGeneric<NormMode::RMSNorm, scalar_t, false>::apply(post_norm, reduced, nullptr, nullptr, post, d);

      NormReduceGeneric<NormMode::RMSNorm, scalar_t, true>::apply(
          input + offset, post_norm, nullptr, residual + offset, pre, d);
    }
  });
}

}  // namespace

void gemma4_ar_norm_rows(
    at::Tensor& input,
    at::Tensor& residual,
    const at::Tensor& post_weight,
    const at::Tensor& pre_weight,
    double post_eps,
    double pre_eps,
    int64_t row_start,
    int64_t rows,
    const char* const* sources,
    int world_size) {
  using scalar_t = at::BFloat16;

  if (rows == 0) {
    return;
  }

  NormParams post{input, static_cast<float>(post_eps)};
  post.weight = post_weight.data_ptr();

  NormParams pre{input, static_cast<float>(pre_eps)};
  pre.weight = pre_weight.data_ptr();

  const int64_t scratch_stride = (sources ? 2 : 1) * post.D;

  auto scratch = at::empty({at::get_num_threads(), scratch_stride}, input.options());

  fused_ar_norm_kernel_impl<scalar_t>(
      input.data_ptr<scalar_t>(),
      residual.data_ptr<scalar_t>(),
      scratch.data_ptr<scalar_t>(),
      post,
      pre,
      row_start,
      rows,
      sources,
      world_size);
}
