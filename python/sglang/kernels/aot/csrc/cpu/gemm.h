#pragma once
#include <ATen/native/CPUBlas.h>

#include "common.h"
#include "vec.h"

// amx-bf16
#define TILE_M 16
#define TILE_N 16
#define TILE_K 32

// block size for AMX gemm
constexpr int block_size_m() {
  return 2 * TILE_M;
}
constexpr int block_size_n() {
  return 2 * TILE_N;
}

// define threshold using brgemm (intel AMX)
template <typename T>
inline bool can_use_brgemm(int M);
template <>
inline bool can_use_brgemm<at::BFloat16>(int M) {
  return M > 4;
}
template <>
inline bool can_use_brgemm<at::Half>(int M) {
  return true;
}
// this requires PyTorch 2.7 or above
template <>
inline bool can_use_brgemm<int8_t>(int M) {
  return M > 4;
}

template <>
inline bool can_use_brgemm<uint8_t>(int M) {
  return M > 4;
}

template <>
inline bool can_use_brgemm<at::Float8_e4m3fn>(int M) {
  return M > 4;
}

// work around compiler internal error
#define BLOCK_K 128  // 4 * TILE_K

// adjust leading dimension size for K
template <typename T>
inline int64_t get_row_size(int64_t K) {
  return K;
}

template <>
inline int64_t get_row_size<int8_t>(int64_t K) {
  return K + sizeof(int32_t);
}

// uint8: mxfp4 or int4
template <>
inline int64_t get_row_size<uint8_t>(int64_t K) {
  return K >> 1;
}

inline int64_t get_row_size(int64_t K, bool use_int8_w8a8) {
  return use_int8_w8a8 ? K + sizeof(int32_t) : K;
}

enum class CPUActMethod : int {
  silu_and_mul = 0,
  swiglu = 1,
  gelu_and_mul = 2,
  silu_and_mul_clamp = 3,
  relu2 = 4,
};

// swiglu is selected by its (alpha, limit) parameters rather than by name and
// takes precedence; limit alone selects clamped silu_and_mul.
inline CPUActMethod
act_method_from_string(const std::optional<std::string>& activation, bool has_alpha, bool has_limit) {
  const bool unnamed_or_silu = !activation.has_value() || activation.value() == "silu";
  if (has_alpha && has_limit) {
    TORCH_CHECK(
        unnamed_or_silu || activation.value() == "swiglu",
        "Unsupported activation with clamped swiglu parameters: ",
        activation.value());
    return CPUActMethod::swiglu;
  }
  if (!has_alpha && has_limit) {
    TORCH_CHECK(unnamed_or_silu, "Unsupported activation with clamp limit: ", activation.value());
    return CPUActMethod::silu_and_mul_clamp;
  }
  if (unnamed_or_silu) {
    return CPUActMethod::silu_and_mul;
  }
  if (activation.value() == "gelu") {
    return CPUActMethod::gelu_and_mul;
  }
  if (activation.value() == "relu2") {
    return CPUActMethod::relu2;
  }
  TORCH_CHECK(false, "Unsupported activation: ", activation.value(), ". Supported: silu, gelu, relu2");
}

enum class CPUQuantMethod : int64_t {
  BF16 = 0,
  INT8_W8A8 = 1,
  FP8_W8A16 = 2,
  INT4_W4A8 = 3,
  MXFP4_W4A16 = 4,
  MXFP4_W4A8_INT8 = 5
};

constexpr bool operator==(CPUQuantMethod a, int64_t b) {
  return static_cast<int64_t>(a) == b;
}

constexpr bool operator==(int64_t a, CPUQuantMethod b) {
  return a == static_cast<int64_t>(b);
}

enum class CPUQuantAlgo : int64_t { AWQ = 0, GPTQ = 1 };

constexpr bool operator==(CPUQuantAlgo a, int64_t b) {
  return static_cast<int64_t>(a) == b;
}

constexpr bool operator==(int64_t a, CPUQuantAlgo b) {
  return a == static_cast<int64_t>(b);
}

// Minimum M * K elements before parallelizing activation quantization (avoids OpenMP barrier overhead on small-M
// decode).
constexpr int64_t kActQuantParallelThreshold = 65536;

// K-block group size for MXFP4 W4A8 asymmetric uint8 activation quantization.
// Multiple of 64 (AMX INT8 tile K) and 32 (MXFP4 weight group size).
constexpr int64_t kMxfp4W4A8ActGroupSize = 512;

inline int64_t mxfp4_w4a8_num_act_groups(int64_t K) {
  return div_up(K, kMxfp4W4A8ActGroupSize);
}

// K-block size for INT4 W4A8 weight scale folding and grouped asymmetric uint8 activation quantization.
constexpr int64_t kInt4W4A8KBlock = 512;

inline int64_t int4_w4a8_num_k_blocks(int64_t K) {
  return div_up(K, kInt4W4A8KBlock);
}

// Per-(Nc, group) metadata bytes in packed_qzeros:
//   Symmetric (all qzeros == 8): 64B (32 x int16 fixed-point multipliers, 64B cache-line aligned).
//   Asymmetric: 96B (32B int8 qzeros + 64B int16 fixed-point multipliers).
constexpr int64_t kInt4GroupMetaSymBytes = block_size_n() * 2;
constexpr int64_t kInt4GroupMetaAsymBytes = block_size_n() * 3;

inline bool int4_w4a8_moe_use_brgemm(int64_t M) {
  return M > 8 && can_use_brgemm<int8_t>(M);
}

inline int64_t get_row_size(CPUQuantMethod quant, int64_t K) {
  switch (quant) {
    case CPUQuantMethod::INT8_W8A8:
      return K + sizeof(int32_t);
    case CPUQuantMethod::MXFP4_W4A16:
      return K >> 1;
    case CPUQuantMethod::MXFP4_W4A8_INT8:
      return (K >> 1) + mxfp4_w4a8_num_act_groups(K) * static_cast<int64_t>(sizeof(int32_t));
    default:
      return K;
  }
}

inline int64_t get_act_elem_size(CPUQuantMethod quant) {
  switch (quant) {
    case CPUQuantMethod::INT8_W8A8:
    case CPUQuantMethod::INT4_W4A8:
    case CPUQuantMethod::MXFP4_W4A8_INT8:
      return 1;
    default:
      return 2;
  }
}

template <typename scalar_t>
inline void copy_stub(scalar_t* __restrict__ out, const float* __restrict__ input, int64_t size) {
  using bVec = at::vec::Vectorized<scalar_t>;
  constexpr int kVecSize = bVec::size();

  int64_t d;
#pragma GCC unroll 4
  for (d = 0; d <= size - kVecSize; d += kVecSize) {
    auto [data0, data1] = load_float_vec2(input + d);
    bVec out_vec = convert_from_float_ext<scalar_t>(data0, data1);
    out_vec.store(out + d);
  }
  for (; d < size; ++d) {
    out[d] = static_cast<scalar_t>(input[d]);
  }
}

template <typename scalar_t>
inline void copy_stub(float* __restrict__ out, const scalar_t* __restrict__ input, int64_t size) {
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  constexpr int kVecSize = bVec::size();

  int64_t d;
#pragma GCC unroll 4
  for (d = 0; d <= size - kVecSize; d += kVecSize) {
    auto [data0, data1] = load_float_vec2(input + d);
    data0.store(out + d);
    data1.store(out + d + fVec::size());
  }
  for (; d < size; ++d) {
    out[d] = static_cast<float>(input[d]);
  }
}

template <typename scalar_t>
inline void copy_add_stub(
    scalar_t* __restrict__ out, const float* __restrict__ input, const float* __restrict__ bias, int64_t size) {
  using bVec = at::vec::Vectorized<scalar_t>;
  constexpr int kVecSize = bVec::size();

  int64_t d;
#pragma GCC unroll 4
  for (d = 0; d <= size - kVecSize; d += kVecSize) {
    auto [data0, data1] = load_float_vec2(input + d);
    auto [bias0, bias1] = load_float_vec2(bias + d);
    bVec out_vec = convert_from_float_ext<scalar_t>(data0 + bias0, data1 + bias1);
    out_vec.store(out + d);
  }
  for (; d < size; ++d) {
    out[d] = static_cast<scalar_t>(input[d] + bias[d]);
  }
}

// input = input + input2
inline void add_bias_stub(float* __restrict__ input, const float* __restrict__ input2, int64_t size) {
  using fVec = at::vec::Vectorized<float>;
  constexpr int kVecSize = fVec::size();
  int64_t d;
#pragma GCC unroll 4
  for (d = 0; d <= size - kVecSize; d += kVecSize) {
    fVec x_fvec = fVec::loadu(input + d);
    fVec y_fvec = fVec::loadu(input2 + d);
    x_fvec = x_fvec + y_fvec;
    x_fvec.store(input + d);
  }
  for (; d < size; ++d) {
    input[d] = input[d] + input2[d];
  }
}

enum class PostOpScale {
  None,
  PerChannel,
  PerTensor,
};

// Post-op epilogue for brgemm: converts fp32 `src` (`M x N`, stride `ld_src`) to `out_t` `dst`
// (stride `ld_dst`) with optional scale and bias. Specialized for `out_t == float` (in-place on `dst`).
template <typename out_t, PostOpScale scale_mode, bool has_bias>
struct BrgemmPostOp {
  static inline void apply(
      out_t* __restrict__ dst,
      const float* __restrict__ src,
      const float* __restrict__ scale,
      const float* __restrict__ bias,
      int64_t M,
      int64_t N,
      int64_t ld_dst,
      int64_t ld_src,
      float scale_bias = 1.0f) {
    using bVec = at::vec::Vectorized<out_t>;
    using fVec = at::vec::Vectorized<float>;
    constexpr int kVecSize = bVec::size();
    const float scalar_scale = (scale_mode == PostOpScale::PerTensor) ? scale[0] * scale_bias : 1.0f;
    const fVec vscale(scalar_scale);
    const fVec vscale_bias(scale_bias);

    for (int64_t m = 0; m < M; ++m) {
      out_t* out_row = dst + m * ld_dst;
      const float* in_row = src + m * ld_src;
      int64_t d = 0;
#pragma GCC unroll 4
      for (; d <= N - kVecSize; d += kVecSize) {
        auto [v0, v1] = load_float_vec2(in_row + d);
        if constexpr (scale_mode == PostOpScale::PerChannel) {
          auto [s0, s1] = load_float_vec2(scale + d);
          v0 = v0 * (s0 * vscale_bias);
          v1 = v1 * (s1 * vscale_bias);
        } else if constexpr (scale_mode == PostOpScale::PerTensor) {
          v0 = v0 * vscale;
          v1 = v1 * vscale;
        }
        if constexpr (has_bias) {
          auto [b0, b1] = load_float_vec2(bias + d);
          v0 = v0 + b0;
          v1 = v1 + b1;
        }
        convert_from_float_ext<out_t>(v0, v1).store(out_row + d);
      }
      for (; d < N; ++d) {
        float val = in_row[d];
        if constexpr (scale_mode == PostOpScale::PerChannel) {
          val *= scale[d] * scale_bias;
        } else if constexpr (scale_mode == PostOpScale::PerTensor) {
          val *= scalar_scale;
        }
        if constexpr (has_bias) {
          val += bias[d];
        }
        out_row[d] = static_cast<out_t>(val);
      }
    }
  }
};

template <PostOpScale scale_mode, bool has_bias>
struct BrgemmPostOp<float, scale_mode, has_bias> {
  static inline void apply(
      float* __restrict__ dst,
      const float* __restrict__ /*src*/,
      const float* __restrict__ scale,
      const float* __restrict__ bias,
      int64_t M,
      int64_t N,
      int64_t ld_dst,
      int64_t /*ld_src*/,
      float scale_bias = 1.0f) {
    if constexpr (scale_mode == PostOpScale::None && !has_bias) {
      return;
    }
    using fVec = at::vec::Vectorized<float>;
    constexpr int kVecSize = fVec::size();
    const float scalar_scale = (scale_mode == PostOpScale::PerTensor) ? scale[0] * scale_bias : 1.0f;
    const fVec vscale(scalar_scale);
    const fVec vscale_bias(scale_bias);

    for (int64_t m = 0; m < M; ++m) {
      float* row = dst + m * ld_dst;
      int64_t d = 0;
#pragma GCC unroll 4
      for (; d <= N - kVecSize; d += kVecSize) {
        fVec v = fVec::loadu(row + d);
        if constexpr (scale_mode == PostOpScale::PerChannel) {
          v = v * (fVec::loadu(scale + d) * vscale_bias);
        } else if constexpr (scale_mode == PostOpScale::PerTensor) {
          v = v * vscale;
        }
        if constexpr (has_bias) {
          v = v + fVec::loadu(bias + d);
        }
        v.store(row + d);
      }
      for (; d < N; ++d) {
        float val = row[d];
        if constexpr (scale_mode == PostOpScale::PerChannel) {
          val *= scale[d] * scale_bias;
        } else if constexpr (scale_mode == PostOpScale::PerTensor) {
          val *= scalar_scale;
        }
        if constexpr (has_bias) {
          val += bias[d];
        }
        row[d] = val;
      }
    }
  }
};

template <typename out_t, PostOpScale scale_mode, bool has_bias, typename scalar_t>
inline void brgemm_with_post_op(
    const scalar_t* __restrict__ A,
    const scalar_t* __restrict__ B,
    out_t* __restrict__ C,
    float* __restrict__ Ctmp,
    const float* __restrict__ scale,
    const float* __restrict__ bias,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t lda,
    int64_t ldb,
    int64_t ldc,
    float scale_bias = 1.0f) {
  constexpr int64_t BLOCK_N = block_size_n();
  float* acc = nullptr;
  int64_t ld_acc = BLOCK_N;
  if constexpr (std::is_same_v<out_t, float>) {
    acc = C;
    ld_acc = ldc;
  } else {
    acc = Ctmp;
  }
  at::native::cpublas::brgemm(M, N, K, lda, ldb, ld_acc, /* add_C */ false, A, B, acc);
  BrgemmPostOp<out_t, scale_mode, has_bias>::apply(C, acc, scale, bias, M, N, ldc, ld_acc, scale_bias);
}

// Choose K-split factor for skinny/small-M linear kernels (weight_packed_linear and linear_bf16_fp32_cpu).
template <typename weight_t>
inline int64_t choose_splitk_splits(int64_t M, int64_t N, int64_t K) {
  if constexpr (std::is_same_v<weight_t, at::Half>) {
    return 1;
  }
  constexpr int64_t kBlockM = std::is_same_v<weight_t, float> ? 4 : block_size_m();
  constexpr int64_t kBlockN = block_size_n();
  constexpr int64_t kMinKPerSplit = 4 * TILE_K;  // 128 elements
  constexpr int64_t kTinyWeightElems = std::is_same_v<weight_t, float> ? 16384 : 32768;
  // Skip Split-K (and OpenMP via parallel_2d(1, 1)) for tiny weights where fork/join dominates.
  if (M <= 4 && N * K <= kTinyWeightElems) {
    return 1;
  }
  const int64_t num_threads = at::get_num_threads();
  const int64_t mn_tasks = div_up(M, kBlockM) * div_up(N, kBlockN);
  if (num_threads <= 1 || mn_tasks >= num_threads || K < 2 * kMinKPerSplit) {
    return 1;
  }
  const int64_t target_splits = num_threads / mn_tasks;
  const int64_t max_k_splits = K / kMinKPerSplit;
  return std::min(target_splits, max_k_splits);
}

// Reduce k_splits FP32 partial tiles [k_splits, tile_m, BLOCK_N] into out [mb_size, nb_size] with optional bias.
template <typename out_t, bool has_bias>
inline void reduce_splitk_tile(
    out_t* __restrict__ out,
    const float* __restrict__ tile_partials,
    const float* __restrict__ bias,
    int64_t mb_size,
    int64_t nb_size,
    int64_t k_splits,
    int64_t tile_m,
    int64_t out_strideM) {
  constexpr int64_t BLOCK_N = block_size_n();
  const int64_t split_stride = tile_m * BLOCK_N;
#if defined(CPU_CAPABILITY_AVX512)
  for (int64_t m = 0; m < mb_size; ++m) {
    out_t* out_row = out + m * out_strideM;
    const float* base_row = tile_partials + m * BLOCK_N;
    int64_t n = 0;
    for (; n <= nb_size - 16; n += 16) {
      __m512 acc = has_bias ? _mm512_loadu_ps(bias + n) : _mm512_setzero_ps();
      for (int64_t ks = 0; ks < k_splits; ++ks) {
        acc = _mm512_add_ps(acc, _mm512_loadu_ps(base_row + ks * split_stride + n));
      }
      if constexpr (std::is_same_v<out_t, float>) {
        _mm512_storeu_ps(out_row + n, acc);
      } else if constexpr (std::is_same_v<out_t, at::BFloat16>) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_row + n), (__m256i)(_mm512_cvtneps_pbh(acc)));
      } else {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_row + n), _mm512_cvtps_ph(acc, _MM_FROUND_TO_NEAREST_INT));
      }
    }
    if (n < nb_size) {
      const __mmask16 mask = static_cast<__mmask16>((1U << (nb_size - n)) - 1);
      __m512 acc = has_bias ? _mm512_maskz_loadu_ps(mask, bias + n) : _mm512_setzero_ps();
      for (int64_t ks = 0; ks < k_splits; ++ks) {
        acc = _mm512_add_ps(acc, _mm512_maskz_loadu_ps(mask, base_row + ks * split_stride + n));
      }
      if constexpr (std::is_same_v<out_t, float>) {
        _mm512_mask_storeu_ps(out_row + n, mask, acc);
      } else if constexpr (std::is_same_v<out_t, at::BFloat16>) {
        _mm256_mask_storeu_epi16(reinterpret_cast<__m256i*>(out_row + n), mask, (__m256i)(_mm512_cvtneps_pbh(acc)));
      } else {
        _mm256_mask_storeu_epi16(
            reinterpret_cast<__m256i*>(out_row + n), mask, _mm512_cvtps_ph(acc, _MM_FROUND_TO_NEAREST_INT));
      }
    }
  }
#else
  for (int64_t m = 0; m < mb_size; ++m) {
    out_t* out_row = out + m * out_strideM;
    const float* base_row = tile_partials + m * BLOCK_N;
    for (int64_t n = 0; n < nb_size; ++n) {
      float acc = has_bias ? bias[n] : 0.f;
      for (int64_t ks = 0; ks < k_splits; ++ks) {
        acc += base_row[ks * split_stride + n];
      }
      out_row[n] = static_cast<out_t>(acc);
    }
  }
#endif
}

// pack weight to vnni format
at::Tensor convert_weight_packed(at::Tensor& weight);

at::Tensor weight_packed_linear(
    at::Tensor& mat1,
    at::Tensor& mat2,
    const std::optional<at::Tensor>& bias,
    bool is_vnni,
    std::optional<at::ScalarType> out_dtype = std::nullopt);

at::Tensor
linear_bf16_fp32_cpu(at::Tensor& mat1, at::Tensor& mat2, const std::optional<at::Tensor>& bias = std::nullopt);

// pack mxfp4 e8m0 scales for w4a16
at::Tensor convert_scale_packed(at::Tensor& scale);

// pack weight to vnni format for int4
// GPTQ: symmetric uses zero point 8; asymmetric decodes stored zero + 1.
// AWQ: symmetric is unsupported; asymmetric uses checkpoint zero points.
std::tuple<at::Tensor, at::Tensor, at::Tensor> convert_weight_packed_scale_zp(
    at::Tensor qweight, at::Tensor qzeros, at::Tensor scales, int64_t quant_method_4bit, bool is_symmetric = false);

// unified mxfp4 weight + scale prepack for w4a16 and w4a8_int8
std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>>
convert_mxfp4_weight_packed(at::Tensor& weight, at::Tensor& scale, int64_t quant_method);

// moe implementations for int8 w8a8
template <typename scalar_t>
void fused_experts_int8_kernel_impl(
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ ic1,
    scalar_t* __restrict__ ic2,
    uint8_t* __restrict__ A_tmp,
    uint8_t* __restrict__ Aq_tmp,
    float* __restrict__ As_tmp,
    const scalar_t* __restrict__ input,
    const int8_t* __restrict__ packed_w1,
    const int8_t* __restrict__ packed_w2,
    const float* __restrict__ w1s,
    const float* __restrict__ w2s,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ offsets,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t E,
    int64_t topk,
    int64_t num_tokens_post_pad);

// moe implementation for fp8 w8a16
template <typename scalar_t>
void fused_experts_fp8_kernel_impl(
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ ic1,
    scalar_t* __restrict__ ic2,
    scalar_t* __restrict__ A_tmp,
    scalar_t* __restrict__ B_tmp,
    const scalar_t* __restrict__ input,
    const at::Float8_e4m3fn* __restrict__ packed_w1,
    const at::Float8_e4m3fn* __restrict__ packed_w2,
    const float* __restrict__ w1_bias,
    const float* __restrict__ w2_bias,
    const float* __restrict__ w1s,
    const float* __restrict__ w2s,
    int64_t block_size_N,
    int64_t block_size_K,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ offsets,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t E,
    int64_t topk,
    int64_t num_tokens_post_pad,
    float alpha,
    float limit,
    CPUActMethod act_func,
    bool with_bias);

// moe implementation for mxfp4
template <typename scalar_t>
void fused_experts_fp4_kernel_impl(
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ ic1,
    scalar_t* __restrict__ ic2,
    scalar_t* __restrict__ A_tmp,
    scalar_t* __restrict__ B_tmp,
    const scalar_t* __restrict__ input,
    const uint8_t* __restrict__ packed_w1,
    const uint8_t* __restrict__ packed_w2,
    const float* __restrict__ w1_bias,
    const float* __restrict__ w2_bias,
    const uint8_t* __restrict__ w1s,
    const uint8_t* __restrict__ w2s,
    int64_t block_size_K,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ offsets,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t E,
    int64_t topk,
    int64_t num_tokens_post_pad,
    float alpha,
    float limit,
    CPUActMethod act_func,
    bool with_bias);

// moe implementation for mxfp4 w4a8 int8
template <typename scalar_t>
void fused_experts_fp4_w4a8_int8_kernel_impl(
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ ic1,
    scalar_t* __restrict__ ic2,
    uint8_t* __restrict__ A_tmp,
    uint8_t* __restrict__ Aq_tmp,
    float* __restrict__ As_tmp,
    int32_t* __restrict__ Azp_tmp,
    int8_t* __restrict__ B_tmp,
    const scalar_t* __restrict__ input,
    const uint8_t* __restrict__ packed_w1,
    const uint8_t* __restrict__ packed_w2,
    const float* __restrict__ w1_bias,
    const float* __restrict__ w2_bias,
    const float* __restrict__ w1s,
    const float* __restrict__ w2s,
    const uint8_t* __restrict__ w1_shifts,
    const uint8_t* __restrict__ w2_shifts,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ offsets,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t E,
    int64_t topk,
    int64_t num_tokens_post_pad,
    float alpha,
    float limit,
    CPUActMethod act_func,
    bool with_bias);

// shared expert implementation for int8 w8a8
template <typename scalar_t>
void shared_expert_int8_kernel_impl(
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ ic,
    uint8_t* __restrict__ Aq_tmp,
    float* __restrict__ As_tmp,
    const scalar_t* __restrict__ input,
    const int8_t* __restrict__ packed_w1,
    const int8_t* __restrict__ packed_w2,
    const float* __restrict__ w1s,
    const float* __restrict__ w2s,
    const scalar_t* __restrict__ fused_experts_out,
    float routed_scaling_factor,
    int64_t M,
    int64_t N,
    int64_t K);

template <typename scalar_t>
void fused_experts_int4_w4a8_kernel_impl(
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ ic1,
    scalar_t* __restrict__ ic2,
    uint8_t* __restrict__ A_tmp,
    uint8_t* __restrict__ Aq_tmp,
    float* __restrict__ As_tmp,
    int32_t* __restrict__ Azp_tmp,
    int8_t* __restrict__ dqB_tmp,
    const scalar_t* __restrict__ input,
    const uint8_t* __restrict__ packed_w1,
    const uint8_t* __restrict__ packed_w2,
    const int8_t* __restrict__ w1z,
    const int8_t* __restrict__ w2z,
    const float* __restrict__ w1s,
    const float* __restrict__ w2s,
    int group_size,
    bool w1_is_sym,
    bool w2_is_sym,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ offsets,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t E,
    int64_t topk,
    int64_t num_tokens_post_pad,
    CPUActMethod activation);

template <typename scalar_t>
void shared_expert_fp8_kernel_impl(
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ ic,
    scalar_t* __restrict__ B_tmp,
    const scalar_t* __restrict__ input,
    const at::Float8_e4m3fn* __restrict__ packed_w1,
    const at::Float8_e4m3fn* __restrict__ packed_w2,
    const float* __restrict__ w1s,
    const float* __restrict__ w2s,
    int64_t block_size_N,
    int64_t block_size_K,
    const scalar_t* __restrict__ fused_experts_out,
    float routed_scaling_factor,
    int64_t M,
    int64_t N,
    int64_t K,
    bool has_limit,
    float limit);

// tinygemm interface
template <typename scalar_t>
void tinygemm_kernel(
    const scalar_t* __restrict__ A,
    const scalar_t* __restrict__ B,
    scalar_t* __restrict__ C,
    float* __restrict__ Ctmp,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t lda,
    int64_t ldb,
    int64_t ldc,
    bool brg);

template <typename scalar_t>
void tinygemm_kernel(
    const uint8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    scalar_t* __restrict__ C,
    int32_t* __restrict__ Ctmp,
    const float* __restrict__ As,
    const float* __restrict__ Bs,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t lda,
    int64_t ldb,
    int64_t ldc,
    bool brg);

enum class FP8ScaleMode {
  BlockWise,
  PerChannel,
  PerTensor,
};

// fp8 weight-only quantization (block-wise, per-channel, or per-tensor)
template <FP8ScaleMode scale_mode>
void unpack_fp8_to_bf16(
    at::BFloat16* __restrict__ Btmp,
    const at::Float8_e4m3fn* __restrict__ packed_B,
    const float* __restrict__ scale,
    int64_t N,
    int64_t K,
    int64_t ldb,
    int64_t ldb_tmp);

template <typename scalar_t, typename out_t = scalar_t, FP8ScaleMode scale_mode = FP8ScaleMode::BlockWise>
void tinygemm_kernel(
    const scalar_t* __restrict__ A,
    const at::Float8_e4m3fn* __restrict__ B,
    out_t* __restrict__ C,
    scalar_t* __restrict__ Btmp,
    float* __restrict__ Ctmp,
    const float* __restrict__ Bbias,
    const float* __restrict__ scale,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t lda,
    int64_t ldb,
    int64_t ldc,
    bool brg,
    int64_t block_size_K = BLOCK_K,
    bool do_unpack = true);

// mxfp4
template <typename scalar_t, typename out_t = scalar_t>
void tinygemm_kernel(
    const scalar_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    out_t* __restrict__ C,
    scalar_t* __restrict__ Btmp,
    float* __restrict__ Ctmp,
    const float* __restrict__ Bbias,
    const uint8_t* __restrict__ scale,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t lda,
    int64_t ldb,
    int64_t ldc,
    bool brg,
    int64_t block_size_K,
    bool do_unpack = true);

// mxfp4 w4a8 int8
void unpack_mxfp4_to_int8(
    int8_t* __restrict__ Btmp,
    const uint8_t* __restrict__ packed_B,
    const uint8_t* __restrict__ group_shifts,
    int64_t K);

template <typename out_t, bool has_bias>
void tinygemm_kernel_mxfp4_w4a8(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    out_t* __restrict__ C,
    int8_t* __restrict__ Btmp,
    int32_t* __restrict__ Ctmp,
    const float* __restrict__ As,
    const int32_t* __restrict__ Azp,
    const float* __restrict__ Bs,
    const uint8_t* __restrict__ group_shifts,
    const float* __restrict__ Bbias,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t lda,
    int64_t ldc,
    bool brg,
    bool do_unpack = true);

// int4 w4a8 (K-block=512 scale folding + grouped asymmetric uint8 activation)
template <bool is_sym>
void unpack_int4_to_int8(
    int8_t* __restrict__ Btmp,
    const uint8_t* __restrict__ packed_B,
    const int8_t* __restrict__ Bmeta,
    int64_t K,
    int64_t group_size);

template <typename out_t, bool has_bias, bool is_sym>
void tinygemm_kernel_int4_w4a8(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    out_t* __restrict__ C,
    int8_t* __restrict__ Btmp,
    int32_t* __restrict__ C32,
    const float* __restrict__ As,
    const int32_t* __restrict__ Azp,
    const float* __restrict__ Bs,
    const int8_t* __restrict__ Bmeta,
    const float* __restrict__ Bbias,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t group_size,
    int64_t lda,
    int64_t ldc,
    bool brg,
    bool do_unpack = true);
