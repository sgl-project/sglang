#include <ATen/native/CPUBlas.h>
#include <c10/util/Unroll.h>
#include <torch/all.h>

#include "common.h"
#include "gemm.h"
#include "quant_fp8.h"
#include "vec.h"

#if defined(CPU_CAPABILITY_AMX_FP8) && defined(CPUBLAS_BRGEMM_F8F8F32)
namespace {

constexpr int BLOCK_N = block_size_n();
enum QuantMode { PER_TENSOR, PER_ROW, PER_GROUP };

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

constexpr int kSmallM = 4;

template <int act_quant_mode, int wei_quant_mode>
__attribute__((target("amx-fp8"))) void small_m_fp8(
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
  parallel_for(N / BLOCK_N, [&](int begin, int end) __attribute__((target("amx-fp8"))) {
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

struct Fp8Input {
  const at::Float8_e4m3fn* data;
  const float* scales;
  int64_t rows;
  int64_t cols;
};

template <typename out_dtype, int act_quant_mode, int wei_quant_mode>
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
      weight_scales.dim() == 3 && weight_scales.size(0) == Nc && weight_scales.size(1) > 0 &&
          weight_scales.size(2) == block_n,
      "Float8 linear: weight scales must have shape [Nc, G, block_n] with positive G");
  int64_t num_groups = weight_scales.size(1);
  TORCH_CHECK(K % num_groups == 0, "K should be divisible by num_groups");
  int64_t group_size = K / num_groups;
  TORCH_CHECK(group_size % block_k == 0, "Float8 linear: group_size should be divisible by block_k");
  int64_t block_per_group = group_size / block_k;

  const auto* a_ptr = input.data;
  const float* a_scales_ptr = input.scales;
  const at::Float8_e4m3fn* b_ptr = weight.data_ptr<at::Float8_e4m3fn>();
  const float* b_scales_ptr = weight_scales.data_ptr<float>();
  out_dtype* c_ptr = output.data_ptr<out_dtype>();
  const float* bias_ptr = bias.has_value() ? bias.value().data_ptr<float>() : nullptr;

  if constexpr (std::is_same_v<out_dtype, at::BFloat16>) {
    if (M <= kSmallM && K % 64 == 0 && (wei_quant_mode == PER_ROW || (block_k == 128 && group_size == 128))) {
      return small_m_fp8<act_quant_mode, wei_quant_mode>(
          a_ptr, b_ptr, a_scales_ptr, b_scales_ptr, bias_ptr, c_ptr, M, N, K);
    }
  }

  constexpr int64_t block_m = block_size_m();
  const int64_t Mc = div_up(M, block_m);
  parallel_2d(Mc, Nc, [&](int64_t mc0, int64_t mc1, int64_t nc0, int64_t nc1) {
    alignas(64) float y_buf[block_m * block_n];
    alignas(64) float partial[block_m * block_n];
    loop_2d<at::Float8_e4m3fn>(mc0, mc1, nc0, nc1, block_n * K, [&](int64_t mci, int64_t nc, int64_t) {
      int64_t m_size = mci * block_m + block_m > M ? M - mci * block_m : block_m;
      zero_buffer(y_buf, m_size * block_n);
      for (int kci = 0; kci < Kc; ++kci) {
        const auto* scales_b = b_scales_ptr + nc * block_n * num_groups + kci / block_per_group * block_n;
        const auto* a = a_ptr + mci * block_m * K + kci * block_k;
        const auto* b = b_ptr + (nc * Kc + kci) * block_n * block_k;
        at::native::cpublas::brgemm(m_size, block_n, block_k, K, block_n, block_n, false, a, b, partial, true);
        if (kci + 2 < Kc) {
          _mm_prefetch(b + 2 * block_n * block_k, _MM_HINT_T0);
          _mm_prefetch(a + 2 * block_k, _MM_HINT_T0);
        }
        _accumulate_result<true, block_n, act_quant_mode, wei_quant_mode>(
            y_buf, partial, nullptr, scales_b, m_size, block_n, block_n);
      }
      auto scales_a = a_scales_ptr + (act_quant_mode == PER_ROW ? mci * block_m : 0);
      auto scales_b = wei_quant_mode == PER_ROW ? b_scales_ptr + nc * block_n : nullptr;
      auto bias_data = bias_ptr ? bias_ptr + nc * block_n : nullptr;
      store_out<out_dtype, block_n, act_quant_mode, wei_quant_mode>(
          y_buf, c_ptr + mci * block_m * N + nc * block_n, m_size, N /*lda*/, scales_a, scales_b, bias_data);
    });

    at::native::cpublas::brgemm_release();
  });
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

  at::parallel_for(0, num_rows, 1, [&](int64_t start, int64_t end) {
    for (int64_t c = start; c < end; ++c) {
      quantize_row_fp8<CpuIsa::AMX_FP8>(
          dst + c * row_size, scale_data[c], src + c * row_size, static_cast<int>(row_size));
    }
  });
  return std::make_tuple(quant_t, scale_tensor);
}

template <typename scalar_t>
std::tuple<at::Tensor, at::Tensor> quantize_fp8e4m3_with_scale(const at::Tensor& t, const at::Tensor& scale_tensor) {
  auto t_contig = t.contiguous();
  auto scale_output = scale_tensor.to(at::kFloat);
  float scale_val = scale_output.item<float>();
  float scale_reciprocal = scale_val == 0.f ? 0.f : 1.0f / scale_val;

  int64_t row_size = t_contig.size(-1);
  int64_t num_rows = t_contig.numel() / row_size;
  at::Tensor quant_t = at::empty(t_contig.sizes(), t_contig.options().dtype(at::kFloat8_e4m3fn));
  const scalar_t* src = t_contig.data_ptr<scalar_t>();
  at::Float8_e4m3fn* dst = quant_t.data_ptr<at::Float8_e4m3fn>();

  at::parallel_for(0, num_rows, 1, [&](int64_t start, int64_t end) {
    for (int64_t c = start; c < end; ++c) {
      quantize_row_fp8_scaled<CpuIsa::AMX_FP8>(
          dst + c * row_size, scale_reciprocal, src + c * row_size, static_cast<int>(row_size));
    }
  });
  return std::make_tuple(quant_t, scale_output);
}

}  // anonymous namespace

at::Tensor fp8_w8a8_gemm(
    const at::Tensor& act,
    const at::Tensor& weight,
    const at::Tensor& weight_scales,
    const std::optional<at::Tensor>& act_scales,
    const std::optional<at::Tensor>& bias,
    at::ScalarType output_dtype) {
  auto sizes = act.sizes().vec();
  sizes.back() = weight.size(0) * BLOCK_N;
  auto output = at::empty(sizes, act.options().dtype(output_dtype));
  if (output.numel() == 0) {
    return output;
  }
  // Bound stack use for single-token decode.
  constexpr int64_t kMaxStackK = 8192;
  if ((!act_scales || act_scales->scalar_type() == at::kFloat) && act.scalar_type() == at::kBFloat16 &&
      act.is_contiguous() && act.numel() == act.size(-1) && act.numel() <= kMaxStackK && act.numel() % 64 == 0 &&
      output_dtype == at::kBFloat16) {
    const int64_t K = act.numel();
    alignas(64) at::Float8_e4m3fn q[kMaxStackK];
    float scale;
    if (act_scales) {
      scale = *act_scales->data_ptr<float>();
      quantize_row_fp8_scaled<CpuIsa::AMX_FP8>(q, scale == 0.f ? 0.f : 1.f / scale, act.data_ptr<at::BFloat16>(), K);
    } else {
      quantize_row_fp8<CpuIsa::AMX_FP8>(q, scale, act.data_ptr<at::BFloat16>(), K);
    }
    AT_DISPATCH_BOOL(weight_scales.size(1) > 1, grouped, [&] {
      _float8_linear_impl<at::BFloat16, PER_TENSOR, grouped ? PER_GROUP : PER_ROW>(
          {q, &scale, 1, K}, weight, weight_scales, bias, output);
    });
    return output;
  }
  auto [input, scales] = AT_DISPATCH_REDUCED_FLOATING_TYPES_AND(at::kFloat, act.scalar_type(), "fp8_quant", [&] {
    return act_scales ? quantize_fp8e4m3_with_scale<scalar_t>(act, *act_scales)
                      : quantize_fp8e4m3_per_row<scalar_t>(act);
  });
  const int64_t k = input.size(-1);
  const Fp8Input data{input.data_ptr<at::Float8_e4m3fn>(), scales.data_ptr<float>(), input.numel() / k, k};
  AT_DISPATCH_REDUCED_FLOATING_TYPES_AND(at::kFloat, output_dtype, "fp8_linear", [&] {
    AT_DISPATCH_BOOL(scales.numel() == 1, per_tensor, [&] {
      AT_DISPATCH_BOOL(weight_scales.size(1) > 1, grouped, [&] {
        _float8_linear_impl<scalar_t, per_tensor ? PER_TENSOR : PER_ROW, grouped ? PER_GROUP : PER_ROW>(
            data, weight, weight_scales, bias, output);
      });
    });
  });
  return output;
}
#endif
