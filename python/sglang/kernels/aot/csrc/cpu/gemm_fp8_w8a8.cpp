#include <ATen/native/CPUBlas.h>
#include <c10/util/Unroll.h>
#include <torch/all.h>

#include "common.h"
#include "gemm.h"
#include "quant_fp8.h"
#include "vec.h"

namespace {

#define BLOCK_N 32

#define PER_TENSOR 1
#define PER_ROW 2
#define PER_GROUP 3

bool cpublas_could_pack() {
  // the could_pack check requires AMX support implicitly; a function-local static is initialized thread-safely
  static const bool can_pack = at::native::cpublas::could_pack(at::kFloat8_e4m3fn);
  return can_pack;
}

#if defined(CPU_CAPABILITY_AVX512)
static void cvt_f8e4m3_to_bf16(
    const at::Float8_e4m3fn* __restrict__ in, at::BFloat16* out, int64_t rows, int64_t cols, int64_t stride) {
  if (stride == cols) {
    // A contiguous buffer
    size_t len = rows * cols;
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
      __m256i fp8_vec = _mm256_loadu_si256((__m256i*)&in[i]);
      __m512bh bf16_vec = CVT_FP8_TO_BF16(fp8_vec);
      _mm512_storeu_si512((__m512i*)(out + i), (__m512i)bf16_vec);
    }
    for (; i < len; ++i) {
      out[i] = (at::BFloat16)in[i];
    }
  } else {
    // Non-contiguous. Access each row with stride
    TORCH_CHECK(stride > cols);
    for (int r = 0; r < rows; ++r) {
      size_t i = 0;
      size_t vec_len = cols / 32 * 32;
      for (; i < vec_len; i += 32) {
        __m256i fp8_vec = _mm256_loadu_si256((__m256i*)&in[r * stride + i]);
        __m512bh bf16_vec = CVT_FP8_TO_BF16(fp8_vec);
        _mm512_storeu_si512((__m512i*)(out + r * cols + i), (__m512i)bf16_vec);
      }
      for (; i < cols; ++i) {
        out[r * cols + i] = (at::BFloat16)in[r * stride + i];
      }
    }
  }
}

// accumulate and store result to buffer
// if act/wei are per_group quantized, apply scales
template <bool accum, int64_t N, int act_quant_mode, int wei_quant_mode>
static void _accumulate_result(
    float* __restrict__ output,
    const float* __restrict__ input,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    int M,
    int ldi,
    int ldo,
    int ldsa = 1) {
  float a_scale, b_scale;
  __m512 va_scale;
  __m512 vb_scale;
  for (int m = 0; m < M; ++m) {
    if constexpr (act_quant_mode == PER_GROUP) {
      a_scale = *(scale_a + m * ldsa);
      va_scale = _mm512_set1_ps(a_scale);
    }
    constexpr int N_UNROLL = N / 16;
    c10::ForcedUnroll<N_UNROLL>{}([&](auto i) {
      constexpr int n = i * 16;
      __m512 vc_f = _mm512_loadu_ps(input + m * ldi + n);
      if constexpr (act_quant_mode == PER_GROUP) {
        vc_f = _mm512_mul_ps(vc_f, va_scale);
      }
      if constexpr (wei_quant_mode == PER_GROUP) {
        vb_scale = _mm512_loadu_ps(scale_b + n);
        vc_f = _mm512_mul_ps(vc_f, vb_scale);
      }
      if constexpr (accum) {
        __m512 vo = _mm512_loadu_ps(output + m * ldo + n);
        _mm512_storeu_ps(output + m * ldo + n, _mm512_add_ps(vo, vc_f));
      } else {
        _mm512_storeu_ps(output + m * ldo + n, vc_f);
      }
    });
    constexpr int tail_start = N / 16 * 16;
    for (int n = tail_start; n < N; ++n) {
      float dq_val = input[m * ldi + n];
      if constexpr (act_quant_mode == PER_GROUP) {
        dq_val = dq_val * a_scale;
      }
      if constexpr (wei_quant_mode == PER_GROUP) {
        b_scale = scale_b[n];
        dq_val = dq_val * b_scale;
      }
      if constexpr (accum) {
        output[m * ldo + n] += dq_val;
      } else {
        output[m * ldo + n] = dq_val;
      }
    }
  }
}

// Store result to output buffer with dtype conversion
// If act/wei are per_row or per_tensor quantized, apply scales
// If bias is not null, add bias
template <typename out_dtype, int64_t N, int act_quant_mode, int wei_quant_mode>
inline void store_out(
    const float* y_buf,
    out_dtype* c_ptr,
    int64_t M,
    int64_t lda,
    const float* scales_a,
    const float* scales_b,
    const float* bias) {
  float a_scale = 1.0, b_scale = 1.0;
  __m512 va_scale, vb_scale;
  if constexpr (act_quant_mode == PER_TENSOR) {
    a_scale = *scales_a;
  }
  if constexpr (wei_quant_mode == PER_TENSOR) {
    b_scale = *scales_b;
    vb_scale = _mm512_set1_ps(b_scale);
  }
  for (int i = 0; i < M; ++i) {
    if constexpr (act_quant_mode == PER_ROW) {
      a_scale = *(scales_a + i);
    }
    if constexpr (act_quant_mode != PER_GROUP) {
      va_scale = _mm512_set1_ps(a_scale);
    }
    constexpr int N_UNROLL = N / 16;
    c10::ForcedUnroll<N_UNROLL>{}([&](auto idx) {
      constexpr int j = idx * 16;
      __m512 y_vec = _mm512_loadu_ps(y_buf + i * N + j);
      __m512 bias_vec = bias ? _mm512_loadu_ps(bias + j) : _mm512_setzero_ps();
      if constexpr (act_quant_mode != PER_GROUP) {
        y_vec = _mm512_mul_ps(y_vec, va_scale);
      }
      if constexpr (wei_quant_mode == PER_ROW) {
        vb_scale = _mm512_loadu_ps(scales_b + j);
      }
      if constexpr (wei_quant_mode != PER_GROUP) {
        y_vec = _mm512_mul_ps(y_vec, vb_scale);
      }
      y_vec = _mm512_add_ps(y_vec, bias_vec);
      if constexpr (std::is_same<out_dtype, float>::value) {
        _mm512_storeu_ps(c_ptr + i * lda + j, y_vec);
      } else if constexpr (std::is_same<out_dtype, at::BFloat16>::value) {
        __m256i y_bf16_vec = at::vec::cvtfp32_bf16(y_vec);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_ptr + i * lda + j), y_bf16_vec);
      } else if constexpr (std::is_same<out_dtype, at::Half>::value) {
        __m256i y_fp16_vec = at::vec::cvtfp32_fp16(y_vec);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_ptr + i * lda + j), y_fp16_vec);
      } else {
        TORCH_CHECK(false, "Unsupported output dtype");
      }
    });
    constexpr int tail_start = N / 16 * 16;
    for (int j = tail_start; j < N; ++j) {
      if constexpr (wei_quant_mode == PER_ROW) {
        b_scale = scales_b[j];
      }
      c_ptr[i * lda + j] = static_cast<out_dtype>(y_buf[i * N + j] * a_scale * b_scale + (bias ? bias[j] : 0.f));
    }
  }  // for M
}

#else  // no AVX512

static void cvt_f8e4m3_to_bf16(
    const at::Float8_e4m3fn* __restrict__ in, at::BFloat16* out, int64_t rows, int64_t cols, int64_t stride) {
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      out[r * cols + c] = (at::BFloat16)in[r * stride + c];
    }
  }
}

// Store result to output buffer with dtype conversion
// If act/wei are per_row or per_tensor quantized, apply scales
// If bias is not null, add bias
template <typename out_dtype, int64_t N, int act_quant_mode, int wei_quant_mode>
inline void store_out(
    const float* y_buf,
    out_dtype* c_ptr,
    int64_t M,
    int64_t lda,
    const float* scales_a,
    const float* scales_b,
    const float* bias) {
  float a_scale = 1.0, b_scale = 1.0;
  if constexpr (act_quant_mode == PER_TENSOR) {
    a_scale = *scales_a;
  }
  if constexpr (wei_quant_mode == PER_TENSOR) {
    b_scale = *scales_b;
  }
  for (int i = 0; i < M; ++i) {
    if constexpr (act_quant_mode == PER_ROW) {
      a_scale = *(scales_a + i);
    }
    for (int j = 0; j < N; ++j) {
      if constexpr (wei_quant_mode == PER_ROW) {
        b_scale = scales_b[j];
      }
      c_ptr[i * lda + j] = static_cast<out_dtype>(y_buf[i * N + j] * a_scale * b_scale + (bias ? bias[j] : 0.f));
    }
  }  // for M
}

#endif  // CPU_CAPABILITY_AVX512

template <bool cpublas_can_pack, int64_t N, int act_quant_mode, int wei_quant_mode>
void _micro_gemm(
    float* C,
    const at::Float8_e4m3fn* A,
    const float* scales_a,
    const at::Float8_e4m3fn* B,
    const float* scales_b,
    int64_t M,
    int64_t K,
    int64_t lda,
    int64_t ldc,
    int64_t ldsa,
    float* ukernel_buf,
    at::BFloat16* dqA_buf,
    at::BFloat16* dqB_buf) {
  // If FP8 brgemm is not available, convert A/B to bf16 for computation
  // Compute GEMM fp8 * fp8 -> fp32 (or bf16 * bf16 -> fp32)
  // If per_group quant, apply scales. Otherwise, don't apply scales here
  // Finally accumulate and store results
#if defined(CPU_CAPABILITY_AVX512)
  if constexpr (cpublas_can_pack) {
#ifdef CPUBLAS_BRGEMM_F8F8F32
    at::native::cpublas::brgemm(
        M, N, K, lda /*lda*/, N /*ldb*/, N /*ldc*/, false /* add_C */, A, B, ukernel_buf, true /* is_vnni */);
#else
    cvt_f8e4m3_to_bf16(A, dqA_buf, M, K, lda);
    cvt_f8e4m3_to_bf16(B, dqB_buf, K, N, N);
    at::native::cpublas::brgemm(
        M, N, K, K /*lda*/, N /*ldb*/, N /*ldc*/, false /* add_C */, dqA_buf, dqB_buf, ukernel_buf, true /* is_vnni */);
#endif
    _mm_prefetch(B + N * (K + 128), _MM_HINT_T0);
    _mm_prefetch(A + K + 128, _MM_HINT_T0);
    _accumulate_result<true, N, act_quant_mode, wei_quant_mode>(
        C, ukernel_buf, scales_a, scales_b, M, N /*ldi*/, ldc, ldsa);
  } else
#endif
  {
    for (int64_t i = 0; i < M; ++i) {
      for (int64_t j = 0; j < N; ++j) {
        float sum = 0;
        for (int64_t k = 0; k < K; ++k) {
          sum += ((float)A[i * lda + k] * (float)B[k * N + j]);
        }
        if constexpr (act_quant_mode == PER_GROUP) {
          sum *= scales_a[i * ldsa];
        }
        if constexpr (wei_quant_mode == PER_GROUP) {
          sum *= scales_b[j];
        }
        C[i * ldc + j] += sum;
      }
    }
  }
}

#if defined(CPU_CAPABILITY_AMX_FP8) && defined(CPUBLAS_BRGEMM_F8F8F32) && defined(_tile_dphf8ps)
constexpr int kSmallM = 4;

template <int act_quant_mode, int wei_quant_mode>
void small_m_fp8(
    const at::Float8_e4m3fn* a,
    const at::Float8_e4m3fn* b,
    const float* a_scales,
    const float* b_scales,
    const float* bias,
    at::BFloat16* out,
    int64_t M,
    int64_t N,
    int64_t K) {
  constexpr bool grouped = wei_quant_mode == PER_GROUP;
  const int64_t groups = grouped ? K / 128 : 1;
  const int64_t group_k = grouped ? 128 : K;
  const uint8_t rows = static_cast<uint8_t>(M);
  // Tiles 0/1 accumulate M x 16, tile 2 holds M x 64 activations, tiles 3/4 hold VNNI4 weights.
  struct alignas(64) TileConfig {
    uint8_t palette = 1;
    uint8_t reserved[15] = {};
    uint16_t colsb[16] = {64, 64, 64, 64, 64};
    uint8_t tile_rows[16];
  };
  const TileConfig config{.tile_rows = {rows, rows, rows, 16, 16}};
  parallel_for(N / BLOCK_N, [&](int begin, int end) {
    if (begin >= end) {
      return;
    }
    alignas(64) float partial[kSmallM * BLOCK_N];
    alignas(64) float sum[kSmallM * BLOCK_N];
    _tile_loadconfig(&config);
    for (int nc = begin; nc < end; ++nc) {
      const int64_t n = nc * BLOCK_N;
      const auto* scales = b_scales + n * groups;
      for (int64_t g = 0; g < groups; ++g) {
        _tile_zero(0);
        _tile_zero(1);
        for (int64_t k = g * group_k; k < (g + 1) * group_k; k += 64) {
          const auto* w = b + n * K + k * BLOCK_N;
          _tile_loadd(2, a + k, K);
          _tile_loadd(3, w, 128);
          _tile_loadd(4, w + 64, 128);
          _tile_dphf8ps(0, 2, 3);
          _tile_dphf8ps(1, 2, 4);
        }
        _tile_stored(0, partial, 128);
        _tile_stored(1, partial + 16, 128);
        if constexpr (grouped) {
          const float* scale = scales + g * BLOCK_N;
          if (g == 0) {
            _accumulate_result<false, BLOCK_N, act_quant_mode, PER_GROUP>(
                sum, partial, nullptr, scale, M, BLOCK_N, BLOCK_N);
          } else {
            _accumulate_result<true, BLOCK_N, act_quant_mode, PER_GROUP>(
                sum, partial, nullptr, scale, M, BLOCK_N, BLOCK_N);
          }
        }
      }
      store_out<at::BFloat16, BLOCK_N, act_quant_mode, wei_quant_mode>(
          grouped ? sum : partial, out + n, M, N, a_scales, scales, bias ? bias + n : nullptr);
    }
    _tile_release();
  });
}
#endif

struct Fp8Input {
  const at::Float8_e4m3fn* data;
  const float* scales;
  int64_t num_scales;
  int64_t rows;
  int64_t cols;
};

Fp8Input fp8_input(const at::Tensor& input, const at::Tensor& input_scales) {
  CHECK_INPUT(input);
  CHECK_INPUT(input_scales);
  const int64_t K = input.size(-1);
  return {
      input.data_ptr<at::Float8_e4m3fn>(), input_scales.data_ptr<float>(), input_scales.numel(), input.numel() / K, K};
}

template <typename out_dtype, bool cpublas_can_pack, int act_quant_mode, int wei_quant_mode>
void _float8_linear_impl(
    Fp8Input input,
    const at::Tensor& weight,
    const at::Tensor& weight_scales,
    const std::optional<at::Tensor>& bias,
    at::Tensor& output) {
  CHECK_INPUT(weight);
  CHECK_INPUT(weight_scales);
  const int64_t K = input.cols;
  const int64_t M = input.rows;

  // weight shape = [Nc, Kc, block_k, block_n]
  // scales shape = [Nc, G, block_n]
  int64_t Nc = weight.size(0);
  int64_t Kc = wei_quant_mode != PER_GROUP ? 1 : weight.size(1);
  int64_t block_k = wei_quant_mode != PER_GROUP ? weight.size(1) * weight.size(2) : weight.size(2);
  constexpr int64_t block_n = BLOCK_N;
  TORCH_CHECK(weight.size(3) == block_n, "Float8 linear: unexpected weight shape");
  int64_t N = Nc * block_n;
  TORCH_CHECK(K == Kc * block_k, "Float8 linear: weight and input shapes mismatch");

  // scales shape = [Nc, G, block_n]
  TORCH_CHECK(
      wei_quant_mode == PER_TENSOR || (weight_scales.dim() == 3 && weight_scales.size(0) == Nc &&
                                       weight_scales.size(1) > 0 && weight_scales.size(2) == block_n),
      "Float8 linear: weight scales must have shape [Nc, G, block_n] with positive G");
  int64_t num_groups = wei_quant_mode == PER_TENSOR ? 1 : weight_scales.size(1);
  TORCH_CHECK(K % num_groups == 0, "K should be divisible by num_groups");
  int64_t group_size = K / num_groups;
  TORCH_CHECK(group_size % block_k == 0, "Float8 linear: group_size should be divisible by block_k");
  int64_t block_per_group = group_size / block_k;
  TORCH_CHECK(
      input.num_scales == 1 || input.num_scales == M || input.num_scales == M * num_groups,
      "Float8 linear: unexpected input scales shape");
  auto ldsa = act_quant_mode == PER_TENSOR ? 0 : act_quant_mode == PER_ROW ? 1 : num_groups;

  const auto* a_ptr = input.data;
  const float* a_scales_ptr = input.scales;
  const at::Float8_e4m3fn* b_ptr = weight.data_ptr<at::Float8_e4m3fn>();
  const float* b_scales_ptr = weight_scales.data_ptr<float>();
  out_dtype* c_ptr = output.data_ptr<out_dtype>();
  if (bias.has_value()) {
    TORCH_CHECK(bias.value().dim() == 1 && bias.value().numel() == N, "Float8 linear: bias must have shape [N]");
  }
  const float* bias_ptr = bias.has_value() ? bias.value().data_ptr<float>() : nullptr;

#if defined(CPU_CAPABILITY_AMX_FP8) && defined(CPUBLAS_BRGEMM_F8F8F32) && defined(_tile_dphf8ps)
  if constexpr (
      cpublas_can_pack && std::is_same_v<out_dtype, at::BFloat16> && act_quant_mode != PER_GROUP &&
      wei_quant_mode != PER_TENSOR) {
    // For small decode batches, avoid a BRGEMM call per N block and scale group.
    if (M <= kSmallM && K % 64 == 0 && (wei_quant_mode == PER_ROW || (block_k == 128 && group_size == 128)) &&
        has_amx_fp8()) {
      return small_m_fp8<act_quant_mode, wei_quant_mode>(
          a_ptr, b_ptr, a_scales_ptr, b_scales_ptr, bias_ptr, c_ptr, M, N, K);
    }
  }
#endif

  auto [parallel_on_M, block_m, Mc, Mc_parallel] = get_m_blocking(M);
  int64_t block_size = block_m * block_n;
  int64_t num_thread = at::get_num_threads();
  at::Tensor y_buffer = at::empty({num_thread, block_size}, output.options().dtype(at::kFloat));
  // Create buffer for brgemm output and dqA/dqB (optional)
#if defined(CPU_CAPABILITY_AVX512)
  // buffer for brgemm output in float32
  int64_t buffer_size = block_size * 2;  // float32 = bfloat16 * 2
#ifndef CPUBLAS_BRGEMM_F8F8F32
  // buffers for dqA & dqB in bf16
  buffer_size += (block_k * block_n + block_m * block_k);
#endif
  at::Tensor micro_gemm_buffer = at::empty({num_thread, buffer_size}, output.options().dtype(at::kBFloat16));
#endif

  parallel_2d(Mc, Nc, [&](int64_t mc0, int64_t mc1, int64_t nc0, int64_t nc1) {
    int tid = get_thread_num();
    float* y_buf = y_buffer.data_ptr<float>() + tid * block_size;
    at::BFloat16 *dqA_buffer = nullptr, *dqB_buffer = nullptr;
    float* ukernel_buf = nullptr;
#if defined(CPU_CAPABILITY_AVX512)
    at::BFloat16* micro_gemm_buf = micro_gemm_buffer.data_ptr<at::BFloat16>() + tid * buffer_size;
    ukernel_buf = reinterpret_cast<float*>(micro_gemm_buf);
#ifndef CPUBLAS_BRGEMM_F8F8F32
    dqA_buffer = micro_gemm_buf;
    dqB_buffer = micro_gemm_buf + block_m * block_k;
    ukernel_buf = reinterpret_cast<float*>(micro_gemm_buf + block_m * block_k + block_k * block_n);
#endif
#endif

    loop_2d<at::Float8_e4m3fn>(mc0, mc1, nc0, nc1, block_n * K, [&](int64_t mci, int64_t nc, int64_t) {
      int64_t m_size = mci * block_m + block_m > M ? M - mci * block_m : block_m;
      zero_buffer(y_buf, m_size * block_n);
      for (int kci = 0; kci < Kc; ++kci) {
        auto scales_b = b_scales_ptr + nc * block_n * num_groups + kci / block_per_group * block_n;
        if constexpr (cpublas_can_pack && act_quant_mode != PER_GROUP && wei_quant_mode == PER_GROUP) {
          tinygemm_kernel(
              y_buf,
              a_ptr + mci * block_m * K + kci * block_k,
              a_scales_ptr + (act_quant_mode == PER_ROW ? mci * block_m : 0),
              b_ptr + (nc * Kc + kci) * block_n * block_k,
              scales_b,
              m_size,
              block_k,
              K,
              block_n,
              ldsa,
              ukernel_buf,
              dqA_buffer,
              dqB_buffer);
        } else {
          auto scales_a =
              a_scales_ptr + (act_quant_mode == PER_GROUP ? mci * block_m * num_groups + kci / block_per_group
                              : act_quant_mode == PER_ROW ? mci * block_m
                                                          : 0);
          _micro_gemm<cpublas_can_pack, block_n, act_quant_mode, wei_quant_mode>(
              /* C */ y_buf,
              /* A */ a_ptr + mci * block_m * K + kci * block_k,
              /* scales_a */ scales_a,
              /* B */ b_ptr + (nc * Kc + kci) * block_n * block_k,
              /* scales_b */ scales_b,
              /* M */ m_size,
              /* K */ block_k,
              /* lda */ K,
              /* ldc */ block_n,
              /* ldsa */ ldsa,
              /* ukernel_buf */ ukernel_buf,
              /* dqA_buf */ dqA_buffer,
              /* dqB_buf */ dqB_buffer);
        }
      }
      auto scales_a = act_quant_mode == PER_TENSOR ? a_scales_ptr
                      : act_quant_mode == PER_ROW  ? a_scales_ptr + mci * block_m
                                                   : nullptr;
      auto scales_b = wei_quant_mode == PER_TENSOR ? b_scales_ptr
                      : wei_quant_mode == PER_ROW  ? b_scales_ptr + nc * block_n
                                                   : nullptr;
      auto bias_data = bias_ptr ? bias_ptr + nc * block_n : nullptr;
      store_out<out_dtype, block_n, act_quant_mode, wei_quant_mode>(
          y_buf, c_ptr + mci * block_m * N + nc * block_n, m_size, N /*lda*/, scales_a, scales_b, bias_data);
    });

    if constexpr (cpublas_can_pack) {
      at::native::cpublas::brgemm_release();
    }
  });
}

}  // anonymous namespace

// W8A8 FP8 is only a win with native AMX-FP8; emulated FP8 on other Xeons is slower and less accurate than W8A16.
bool fp8_w8a8_supported_cpu() {
#if defined(__x86_64__) && defined(CPU_CAPABILITY_AVX512) && defined(CPU_CAPABILITY_AMX_FP8) && \
    defined(CPUBLAS_BRGEMM_F8F8F32)
  static const bool supported = has_amx_fp8() && cpublas_could_pack();
  return supported;
#else
  return false;
#endif
}

void tinygemm_kernel(
    float* C,
    const at::Float8_e4m3fn* A,
    const float* scales_a,
    const at::Float8_e4m3fn* B,
    const float* scales_b,
    int64_t M,
    int64_t K,
    int64_t lda,
    int64_t ldc,
    int64_t ldsa,
    float* ukernel_buf,
    at::BFloat16* dqA_buf,
    at::BFloat16* dqB_buf) {
  // cpublas_can_pack = True, act_quant_mode = per row (2), wei_quant_mode = per group (3)
  _micro_gemm<true, BLOCK_N, 2, 3>(C, A, scales_a, B, scales_b, M, K, lda, ldc, ldsa, ukernel_buf, dqA_buf, dqB_buf);
}

#define INSTANTIATE_TINYGEMM_TEMPLATE() \
  void tinygemm_kernel(                 \
      float* C,                         \
      const at::Float8_e4m3fn* A,       \
      const float* scales_a,            \
      const at::Float8_e4m3fn* B,       \
      const float* scales_b,            \
      int64_t M,                        \
      int64_t K,                        \
      int64_t lda,                      \
      int64_t ldc,                      \
      int64_t ldsa,                     \
      float* ukernel_buf,               \
      at::BFloat16* dqA_buf,            \
      at::BFloat16* dqB_buf)

INSTANTIATE_TINYGEMM_TEMPLATE();
/*
return: packed_weight, packed_scales
*/
std::tuple<at::Tensor, at::Tensor> float8_linear_prepack_impl(const at::Tensor& weight, const at::Tensor& scales) {
  // weight shape = [N, K]
  // scales shape = [N, G]
  TORCH_CHECK(weight.dim() == 2, "Float8 linear CPU: Weight should be a 2D tensor for packing");
  TORCH_CHECK(weight.size(1) % 2 == 0, "Float8 linear CPU: Weight should have even number of columns for packing");

  auto new_scales = (scales.dim() == 1 ? scales.unsqueeze(1) : scales).to(at::kFloat);
  int N = weight.size(0);
  int K = weight.size(1);
  int G = new_scales.size(1);
  TORCH_CHECK(K > 0 && G > 0, "Float8 linear CPU: K and the number of scale groups must be positive");
  TORCH_CHECK(K % G == 0, "Float8 linear CPU: K should be divisible by the number of scale groups");
  int group_size = K / G;
  int block_k = group_size > 128 ? 128 : group_size;
  while (K % block_k != 0) {
    block_k /= 2;
  }
  TORCH_CHECK(
      block_k > 0 && block_k <= group_size, "Float8 linear CPU: Invalid block_k size, should be in (0, group_size]");
  constexpr int block_n = BLOCK_N;
  TORCH_CHECK(N % block_n == 0, "Float8 linear CPU: N should be divisible by ", block_n, " for packing");
  TORCH_CHECK(group_size % block_k == 0, "Float8 linear CPU: group_size should be divisible by block_k");
  int Nc = N / block_n;
  int Kc = K / block_k;

  // Reorder weight to [N/block_n, K/block_k, block_k, block_n]
  // Reorder scales to [N/block_n, G, block_n]
  auto weight_view = weight.view({Nc, block_n, Kc, block_k});
  at::Tensor weight_reordered = weight_view.permute({0, 2, 3, 1}).contiguous();
  at::Tensor blocked_weight;
  at::Tensor blocked_scales = new_scales.view({Nc, block_n, G}).permute({0, 2, 1}).contiguous();

#if defined(CPU_CAPABILITY_AVX512)
  if (cpublas_could_pack()) {
#ifdef CPUBLAS_BRGEMM_F8F8F32
    constexpr int vnni_size = 4;  // for fp8
#else
    constexpr int vnni_size = 2;  // for float16
#endif
    TORCH_CHECK(block_k % vnni_size == 0, "Float8 linear CPU: block_k should be divisible by ", vnni_size);
    blocked_weight = at::empty({Nc, Kc, block_k, block_n}, weight.options());
    auto weight_ptr = reinterpret_cast<uint8_t*>(weight_reordered.data_ptr());
    auto blocked_weight_ptr = reinterpret_cast<uint8_t*>(blocked_weight.data_ptr());
    int64_t num_blocks = Nc * Kc;
    at::parallel_for(0, num_blocks, 1, [&](int64_t begin, int64_t end) {
      for (const auto i : c10::irange(begin, end)) {
        auto in_ptr = weight_ptr + i * block_k * block_n;
        auto out_ptr = blocked_weight_ptr + i * block_k * block_n;

        // Reorder weight block to VNNI
        // plain shape = [block_k, block_n]
        // packed shape = [block_k / VNNI_SIZE, block_n, VNNI_SIZE] viewed as [block_k, block_n]
        constexpr int n_group_size = 8;
        constexpr int n_group = block_n / n_group_size;  // 4
        for (int nb = 0; nb < n_group; ++nb) {
          for (int k = 0; k < block_k; k += vnni_size) {
            for (int ni = 0; ni < n_group_size; ++ni) {
              for (int ki = 0; ki < vnni_size; ++ki) {
                int src_idx = nb * n_group_size + ni + (k + ki) * block_n;
                int dst_idx = (nb * n_group_size + ni) * vnni_size + k * block_n + ki;
                *(out_ptr + dst_idx) = *(in_ptr + src_idx);
              }
            }
          }
        }
      }
    });
  } else
#endif
  {
    blocked_weight = weight_reordered;
  }

  return std::make_tuple(std::move(blocked_weight), std::move(blocked_scales));
}

void check_fp8_brgemm_cpu() {
#if defined(CPU_CAPABILITY_AVX512) && defined(CPUBLAS_BRGEMM_F8F8F32)
  static const bool available = at::native::cpublas::could_pack(at::kFloat8_e4m3fn);
  TORCH_CHECK(available, "FP8 W8A8 requires CPU FP8 BRGEMM support.");
#else
  TORCH_CHECK(false, "FP8 W8A8 requires a PyTorch build with CPU FP8 BRGEMM support.");
#endif
}

std::optional<at::Tensor> bias_as_float(const std::optional<at::Tensor>& bias) {
  if (!bias.has_value()) {
    return std::nullopt;
  }
  return bias.value().to(at::kFloat).contiguous();
}

// x is [..., K] (or [N, K]); scales is per tensor or has one value per leading row.
at::Tensor dequant_fp8_rows(const at::Tensor& x, const at::Tensor& scales) {
  auto sizes = x.sizes().vec();
  sizes.back() = 1;
  return x.to(at::kFloat) * (scales.numel() == 1 ? scales.to(at::kFloat) : scales.to(at::kFloat).view(sizes));
}

// Dynamic per-row quantization; shares quantize_row_fp8 with per_token_quant_fp8_cpu.
template <typename scalar_t>
std::tuple<at::Tensor, at::Tensor> quantize_fp8e4m3_per_row(const at::Tensor& t) {
  auto t_contig = t.contiguous();
  int64_t row_size = t_contig.size(-1);
  int64_t num_rows = t_contig.numel() / row_size;
  at::Tensor quant_t = at::empty(t_contig.sizes(), t_contig.options().dtype(at::kFloat8_e4m3fn));
  at::Tensor scale_tensor = at::empty({num_rows}, t_contig.options().dtype(at::kFloat));
  float* scale_data = scale_tensor.data_ptr<float>();
  const scalar_t* src = t_contig.data_ptr<scalar_t>();
  at::Float8_e4m3fn* dst = quant_t.data_ptr<at::Float8_e4m3fn>();

  CPU_DISPATCH_ISA([&] {
    at::parallel_for(0, num_rows, 1, [&](int64_t start, int64_t end) {
      for (int64_t c = start; c < end; ++c) {
        quantize_row_fp8<isa>(dst + c * row_size, scale_data[c], src + c * row_size, static_cast<int>(row_size));
      }
    });
  });
  return std::make_tuple(quant_t, scale_tensor);
}

// Static per-tensor quantization with a given scale (max is taken if it is a tensor).
template <typename scalar_t>
std::tuple<at::Tensor, at::Tensor> quantize_fp8e4m3_with_scale(const at::Tensor& t, const at::Tensor& scale_tensor) {
  auto t_contig = t.contiguous();
  auto scale_contig = scale_tensor.contiguous().to(at::kFloat);
  float scale_val = scale_contig.numel() == 1 ? scale_contig.item<float>() : scale_contig.max().item<float>();
  float scale_reciprocal = scale_val == 0.f ? 0.f : 1.0f / scale_val;
  at::Tensor scale_output = at::tensor({scale_val}, scale_contig.options());

  int64_t row_size = t_contig.size(-1);
  int64_t num_rows = t_contig.numel() / row_size;
  at::Tensor quant_t = at::empty(t_contig.sizes(), t_contig.options().dtype(at::kFloat8_e4m3fn));
  const scalar_t* src = t_contig.data_ptr<scalar_t>();
  at::Float8_e4m3fn* dst = quant_t.data_ptr<at::Float8_e4m3fn>();

  CPU_DISPATCH_ISA([&] {
    at::parallel_for(0, num_rows, 1, [&](int64_t start, int64_t end) {
      for (int64_t c = start; c < end; ++c) {
        quantize_row_fp8_scaled<isa>(
            dst + c * row_size, scale_reciprocal, src + c * row_size, static_cast<int>(row_size));
      }
    });
  });
  return std::make_tuple(quant_t, scale_output);
}

std::tuple<at::Tensor, at::Tensor>
_quantize_fp8e4m3_vec(const at::Tensor& t, bool channelwise, c10::optional<at::Tensor> scale_opt) {
  TORCH_CHECK(t.numel() > 0 && t.dim() >= 1, "FP8 quantization requires a non-empty input.");
  if (!channelwise) {
    TORCH_CHECK(scale_opt.has_value(), "FP8 quantization with a fixed scale requires a scale tensor.");
  }
  switch (t.scalar_type()) {
    case at::kBFloat16:
      return channelwise ? quantize_fp8e4m3_per_row<at::BFloat16>(t)
                         : quantize_fp8e4m3_with_scale<at::BFloat16>(t, scale_opt.value());
    case at::kHalf:
      return channelwise ? quantize_fp8e4m3_per_row<at::Half>(t)
                         : quantize_fp8e4m3_with_scale<at::Half>(t, scale_opt.value());
    case at::kFloat:
      return channelwise ? quantize_fp8e4m3_per_row<float>(t)
                         : quantize_fp8e4m3_with_scale<float>(t, scale_opt.value());
    default:
      TORCH_CHECK(false, "FP8 quantization supports BF16, FP16 and FP32 inputs, got ", t.scalar_type());
  }
}

at::Tensor fp8_scaled_mm_with_quant(
    const at::Tensor& act,
    const std::optional<at::Tensor>& act_scales,
    bool channelwise,
    const at::Tensor& weight,
    const at::Tensor& weight_scales,
    const std::optional<at::Tensor>& bias_in,
    at::ScalarType output_dtype) {
  if (act.numel() == 0) {
    auto sizes = act.sizes().vec();
    TORCH_CHECK(!sizes.empty() && sizes.back() > 0, "FP8 linear requires a positive input feature dimension.");
    TORCH_CHECK(weight.dim() == 2 || weight.dim() == 4, "FP8 linear requires a 2D or packed 4D weight.");
    sizes.back() = weight.dim() == 4 ? weight.size(0) * weight.size(3) : weight.size(0);
    return at::empty(sizes, act.options().dtype(output_dtype));
  }
  const auto bias = bias_as_float(bias_in);
#if defined(CPU_CAPABILITY_AMX_FP8) && defined(CPUBLAS_BRGEMM_F8F8F32) && defined(_tile_dphf8ps)
  // Bound stack use for single-token decode with a static activation scale.
  constexpr int64_t kMaxStackK = 8192;
  if (!channelwise && act_scales && act_scales->numel() == 1 && act_scales->scalar_type() == at::kFloat &&
      act_scales->is_cpu() && act.is_cpu() && act.scalar_type() == at::kBFloat16 && act.is_contiguous() &&
      act.dim() > 0 && act.numel() == act.size(-1) && act.numel() <= kMaxStackK && act.numel() % 64 == 0 &&
      output_dtype == at::kBFloat16 && weight.dim() == 4 && weight_scales.numel() == weight.size(0) * BLOCK_N &&
      fp8_w8a8_supported_cpu()) {
    const int64_t K = act.numel();
    alignas(64) at::Float8_e4m3fn q[kMaxStackK];
    const float scale = *act_scales->data_ptr<float>();
    CPU_DISPATCH_ISA(
        [&] { quantize_row_fp8_scaled<isa>(q, scale == 0.f ? 0.f : 1.f / scale, act.data_ptr<at::BFloat16>(), K); });
    auto sizes = act.sizes().vec();
    sizes.back() = weight.size(0) * BLOCK_N;
    auto output = at::empty(sizes, act.options());
    _float8_linear_impl<at::BFloat16, true, PER_TENSOR, PER_ROW>(
        {q, &scale, 1, 1, K}, weight, weight_scales, bias, output);
    return output;
  }
#endif
  std::tuple<at::Tensor, at::Tensor> quant_act = _quantize_fp8e4m3_vec(act, channelwise, act_scales);
  auto input = std::get<0>(quant_act);
  auto input_scales = std::get<1>(quant_act);
  int64_t N = weight.dim() == 4 ? weight.size(0) * weight.size(-1) : weight.size(0);
  int act_quant_mode = input_scales.numel() == 1                                ? PER_TENSOR
                       : input_scales.numel() == input.numel() / input.size(-1) ? PER_ROW
                                                                                : PER_GROUP;
  int wei_quant_mode = weight_scales.numel() == 1 ? PER_TENSOR : weight_scales.numel() == N ? PER_ROW : PER_GROUP;
  // Case to fall back
  if (weight.dim() == 2) {
    TORCH_CHECK(
        act_quant_mode != PER_GROUP && wei_quant_mode != PER_GROUP,
        "FP8 linear: Per-group quantization is not supported in the fallback path");
    auto y_fp32 = at::linear(dequant_fp8_rows(input, input_scales), dequant_fp8_rows(weight, weight_scales), bias);
    return y_fp32.to(output_dtype);
  }

  static bool cpublas_can_pack = cpublas_could_pack();
  auto out_sizes = input.sizes().vec();
  out_sizes.back() = N;
  auto output = at::empty(out_sizes, input.options().dtype(output_dtype));

#define AT_DISPATCH_FP8_LINEAR_KERNEL(OUT_DTYPE, CAN_PACK, A_QUANT_MODE, B_QUANT_MODE, ...) \
  AT_DISPATCH_BOOL_NO_RETURN(                                                               \
      CAN_PACK,                                                                             \
      "cpublas_can_pack",                                                                   \
      can_pack,                                                                             \
      AT_DISPATCH_QUANT_MODE_NO_RETURN(                                                     \
          A_QUANT_MODE,                                                                     \
          "act_quant_mode",                                                                 \
          a_quant_mode,                                                                     \
          AT_DISPATCH_QUANT_MODE_NO_RETURN(                                                 \
              B_QUANT_MODE,                                                                 \
              "wei_quant_mode",                                                             \
              b_quant_mode,                                                                 \
              AT_DISPATCH_OUT_TYPES(OUT_DTYPE, "out_dtype", __VA_ARGS__))))

  AT_DISPATCH_FP8_LINEAR_KERNEL(output_dtype, cpublas_can_pack, act_quant_mode, wei_quant_mode, [&]() {
    _float8_linear_impl<out_t, can_pack, a_quant_mode, b_quant_mode>(
        fp8_input(input, input_scales), weight, weight_scales, bias, output);
  });
  return output;
}

at::Tensor float8_linear_impl(
    const at::Tensor& input,
    const at::Tensor& input_scales,
    const at::Tensor& weight,
    const at::Tensor& weight_scales,
    const std::optional<at::Tensor>& bias_in,
    at::ScalarType output_dtype) {
  TORCH_CHECK(input.dim() > 0 && input.size(-1) > 0, "FP8 linear requires a positive input feature dimension.");
  const auto bias = bias_as_float(bias_in);
  int64_t N = weight.dim() == 4 ? weight.size(0) * weight.size(-1) : weight.size(0);
  int act_quant_mode = input_scales.numel() == 1                                ? PER_TENSOR
                       : input_scales.numel() == input.numel() / input.size(-1) ? PER_ROW
                                                                                : PER_GROUP;
  int wei_quant_mode = weight_scales.numel() == 1 ? PER_TENSOR : weight_scales.numel() == N ? PER_ROW : PER_GROUP;
  // Case to fall back
  if (weight.dim() == 2) {
    TORCH_CHECK(
        act_quant_mode != PER_GROUP && wei_quant_mode != PER_GROUP,
        "FP8 linear: Per-group quantization is not supported in the fallback path");
    auto y_fp32 = at::linear(dequant_fp8_rows(input, input_scales), dequant_fp8_rows(weight, weight_scales), bias);
    return y_fp32.to(output_dtype);
  }

  static bool cpublas_can_pack = cpublas_could_pack();
  auto out_sizes = input.sizes().vec();
  out_sizes.back() = N;
  auto output = at::empty(out_sizes, input.options().dtype(output_dtype));
  if (output.numel() == 0) {
    return output;
  }

#define AT_DISPATCH_FP8_LINEAR_KERNEL(OUT_DTYPE, CAN_PACK, A_QUANT_MODE, B_QUANT_MODE, ...) \
  AT_DISPATCH_BOOL_NO_RETURN(                                                               \
      CAN_PACK,                                                                             \
      "cpublas_can_pack",                                                                   \
      can_pack,                                                                             \
      AT_DISPATCH_QUANT_MODE_NO_RETURN(                                                     \
          A_QUANT_MODE,                                                                     \
          "act_quant_mode",                                                                 \
          a_quant_mode,                                                                     \
          AT_DISPATCH_QUANT_MODE_NO_RETURN(                                                 \
              B_QUANT_MODE,                                                                 \
              "wei_quant_mode",                                                             \
              b_quant_mode,                                                                 \
              AT_DISPATCH_OUT_TYPES(OUT_DTYPE, "out_dtype", __VA_ARGS__))))

  AT_DISPATCH_FP8_LINEAR_KERNEL(output_dtype, cpublas_can_pack, act_quant_mode, wei_quant_mode, [&]() {
    _float8_linear_impl<out_t, can_pack, a_quant_mode, b_quant_mode>(
        fp8_input(input, input_scales), weight, weight_scales, bias, output);
  });
  return output;
}
