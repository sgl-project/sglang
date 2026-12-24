#include "common.h"
#include "gemm.h"
#include "vec.h"

#if defined(CPU_CAPABILITY_AMX_FP8) && defined(CPUBLAS_BRGEMM_F8F8F32)
#include "quant_fp8.h"
#endif

namespace {

template <typename scalar_t, typename packed_t>
void bmm_kernel_impl(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ mat1,
    const packed_t* __restrict__ mat2,
    int64_t B,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t mat1_strideB,
    int64_t mat1_strideM,
    int64_t out_strideB,
    int64_t out_strideM,
    float scale = 0.f) {
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);

  // mat2 contiguous in [B, N, K]
  int64_t mat2_strideB = N * K;
  int64_t mat2_strideN = K;

  const bool use_brgemm = can_use_brgemm<scalar_t>(M);

  // parallel on [B, MB, NB]
  at::parallel_for(0, B * MB * NB, 0, [&](int64_t begin, int64_t end) {
    int64_t bs{0}, mb{0}, nb{0};
    data_index_init(begin, bs, B, mb, MB, nb, NB);

    // for brgemm, use float32 for accumulate
    alignas(64) float Ctmp[BLOCK_M * BLOCK_N];

    for (int i = begin; i < end; ++i) {
      UNUSED(i);
      int mb_start = mb * BLOCK_M;
      int mb_size = std::min(M - mb_start, BLOCK_M);
      int nb_start = nb * BLOCK_N;
      int nb_size = std::min(N - nb_start, BLOCK_N);

      tinygemm_kernel<scalar_t>(
          /*   A */ mat1 + bs * mat1_strideB + mb_start * mat1_strideM,
          /*   B */ mat2 + bs * mat2_strideB + nb_start * mat2_strideN /* nb * BLOCK_N * K */,
          /*   C */ out + bs * out_strideB + mb_start * out_strideM + nb_start,
          /* Ctmp*/ Ctmp,
          /*   M */ mb_size,
          /*   N */ nb_size,
          /*   K */ K,
          /* lda */ mat1_strideM,
          /* ldb */ nb_size,
          /* ldc */ out_strideM,
          /* brg */ use_brgemm);

      // move to the next index
      data_index_step(bs, B, mb, MB, nb, NB);
    }

    if (use_brgemm) {
      at::native::cpublas::brgemm_release();
    }
  });
}

template <>
void bmm_kernel_impl(
    at::BFloat16* __restrict__ out,
    const at::BFloat16* __restrict__ mat1,
    const at::Float8_e4m3fn* __restrict__ mat2,
    int64_t B,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t mat1_strideB,
    int64_t mat1_strideM,
    int64_t out_strideB,
    int64_t out_strideM,
    float scale) {
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);

  // mat2 contiguous in [B, N, K]
  int64_t mat2_strideB = N * K;
  int64_t mat2_strideN = K;

  const bool use_brgemm = can_use_brgemm<at::BFloat16>(M);
  at::Tensor Btmp;
  if (use_brgemm) {
    Btmp = at::empty({at::get_num_threads(), BLOCK_N * K}, at::TensorOptions().dtype(at::kBFloat16).device(at::kCPU));
  }
  at::BFloat16* Btmp_base = use_brgemm ? Btmp.data_ptr<at::BFloat16>() : nullptr;

  // parallel on [B, MB, NB]
  parallel_2d(B * MB, NB, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
    // for brgemm, use float32 for accumulate
    alignas(64) float Ctmp[BLOCK_M * BLOCK_N];
    // for brgemm when mat2 is float8_e4m3
    at::BFloat16* Btmp_ptr = use_brgemm ? Btmp_base + get_thread_num() * BLOCK_N * K : nullptr;

    loop_2d<at::Float8_e4m3fn>(mb0, mb1, nb0, nb1, BLOCK_N * K, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
      int64_t bs = mb / MB;
      int64_t mb_start = (mb % MB) * BLOCK_M;
      int64_t mb_size = std::min(M - mb_start, BLOCK_M);
      int64_t nb_start = nb * BLOCK_N;
      int64_t nb_size = std::min(N - nb_start, BLOCK_N);

      tinygemm_kernel<at::BFloat16, at::BFloat16, FP8ScaleMode::PerTensor>(
          /*   A */ mat1 + bs * mat1_strideB + mb_start * mat1_strideM,
          /*   B */ mat2 + bs * mat2_strideB + nb_start * mat2_strideN /* nb * BLOCK_N * K */,
          /*   C */ out + bs * out_strideB + mb_start * out_strideM + nb_start,
          /* Btmp*/ Btmp_ptr,
          /* Ctmp*/ Ctmp,
          /* bias*/ nullptr,
          /*scale*/ &scale,
          /*   M */ mb_size,
          /*   N */ nb_size,
          /*   K */ K,
          /* lda */ mat1_strideM,
          /* ldb */ nb_size,
          /* ldc */ out_strideM,
          /* brg */ use_brgemm);
    });

    if (use_brgemm) {
      at::native::cpublas::brgemm_release();
    }
  });
}

#if defined(CPU_CAPABILITY_AMX_FP8) && defined(CPUBLAS_BRGEMM_F8F8F32)
template <bool grouped>
void bmm_fp8_w8a8(at::Tensor& out, const at::Tensor& input, const at::Tensor& weight, const at::Tensor& weight_scales) {
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();
  const int64_t B = input.size(0);
  const int64_t M = input.size(1);
  const int64_t K = input.size(2);
  const int64_t NB = weight.size(1);
  const int64_t N = NB * BLOCK_N;
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t groups = weight_scales.size(2);
  const int64_t block_k = grouped ? weight.size(3) : K;
  const int64_t mat1_strideB = input.stride(0);
  const int64_t mat1_strideM = input.stride(1);
  const int64_t out_strideB = out.stride(0);
  const int64_t out_strideM = out.stride(1);

  auto quant = at::empty({B, M, K}, input.options().dtype(at::kFloat8_e4m3fn));
  auto input_scales = at::empty({B, M}, input.options().dtype(at::kFloat));
  const auto* src = input.data_ptr<at::BFloat16>();
  auto* a = quant.data_ptr<at::Float8_e4m3fn>();
  auto* a_scales = input_scales.data_ptr<float>();
  const auto* b = weight.data_ptr<at::Float8_e4m3fn>();
  const auto* b_scales = weight_scales.data_ptr<float>();
  auto* dst = out.data_ptr<at::BFloat16>();

  at::parallel_for(0, B * M, 1, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      quantize_row_fp8<CpuIsa::AMX_FP8>(
          a + i * K, a_scales[i], src + (i / M) * mat1_strideB + (i % M) * mat1_strideM, K);
    }
  });
  parallel_2d(B * MB, NB, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
    alignas(64) float buffer[BLOCK_M * BLOCK_N];
    alignas(64) float partial[BLOCK_M * BLOCK_N];
    loop_2d<at::Float8_e4m3fn>(mb0, mb1, nb0, nb1, BLOCK_N * K, [&](int64_t mb, int64_t nb, int64_t) {
      const int64_t bs = mb / MB;
      const int64_t row = (mb % MB) * BLOCK_M;
      const int64_t m = std::min(M - row, BLOCK_M);
      tinygemm_kernel<at::BFloat16, false, grouped>(
          a + (bs * M + row) * K,
          b + (bs * N + nb * BLOCK_N) * K,
          dst + bs * out_strideB + row * out_strideM + nb * BLOCK_N,
          buffer,
          partial,
          a_scales + bs * M + row,
          b_scales + (bs * NB + nb) * groups * BLOCK_N,
          nullptr,
          m,
          K,
          out_strideM,
          block_k,
          groups);
    });
    at::native::cpublas::brgemm_release();
  });
}
#endif

}  // anonymous namespace

// mat1 : [B, M, K]
// mat2: 3D VNNI2 weights or 5D VNNI4 FP8 weights.
// out  : [B, M, N]
// scale: scalar for W8A16 or packed 4D scales for FP8 W8A8.
//
void bmm_cpu(
    at::Tensor& out, at::Tensor& mat1, at::Tensor& mat2, bool is_vnni, const std::optional<at::Tensor>& scale) {
  if (mat2.dim() == 5) {
    TORCH_CHECK(use_fp8_brgemm(), "VNNI4 FP8 weights require AMX-FP8 and FP8 BRGEMM");
#if defined(CPU_CAPABILITY_AMX_FP8) && defined(CPUBLAS_BRGEMM_F8F8F32)
    TORCH_CHECK(is_vnni, "FP8 W8A8 bmm requires prepacked weights.");
    TORCH_CHECK(scale.has_value(), "FP8 W8A8 bmm requires packed weight scales.");
    CHECK_LAST_DIM_CONTIGUOUS_INPUT(mat1);
    CHECK_LAST_DIM_CONTIGUOUS_INPUT(out);
    CHECK_INPUT(mat2);
    CHECK_INPUT(scale.value());
    CHECK_DIM(3, out);
    CHECK_DIM(3, mat1);
    CHECK_DIM(4, scale.value());
    TORCH_CHECK(mat1.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16);
    TORCH_CHECK(mat2.scalar_type() == at::kFloat8_e4m3fn && scale->scalar_type() == at::kFloat);

    const int64_t batch = mat1.size(0);
    const int64_t rows = mat1.size(1);
    const int64_t cols = mat2.size(1) * block_size_n();
    const int64_t k = mat1.size(2);
    const int64_t groups = scale->size(2);
    TORCH_CHECK(
        mat2.size(0) == batch && mat2.size(4) == block_size_n() && k > 0 && mat2.size(3) % 4 == 0 &&
            mat2.size(2) * mat2.size(3) == k,
        "FP8 W8A8 bmm: packed weight shape mismatch.");
    TORCH_CHECK(
        scale->size(0) == batch && scale->size(1) == mat2.size(1) && scale->size(3) == block_size_n() && groups > 0 &&
            mat2.size(2) % groups == 0,
        "FP8 W8A8 bmm: packed weight scale shape mismatch.");
    TORCH_CHECK(
        out.size(0) == batch && out.size(1) == rows && out.size(2) == cols, "FP8 W8A8 bmm: output shape mismatch.");

    if (out.numel() != 0) {
      AT_DISPATCH_BOOL(groups > 1, grouped, [&] { bmm_fp8_w8a8<grouped>(out, mat1, mat2, *scale); });
    }
#endif
    return;
  }

  auto packed_w = is_vnni ? mat2 : convert_weight_packed(mat2);

  // input and out could be non-contiguous
  // weight needs to be contiguous in [OC, IC] order
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(mat1);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(out);
  CHECK_INPUT(mat2);
  CHECK_DIM(3, out);
  CHECK_DIM(3, mat1);
  CHECK_DIM(3, mat2);

  int64_t B = mat1.size(0);
  int64_t M = mat1.size(1);
  int64_t N = mat2.size(1);
  int64_t K = mat1.size(2);

  const bool use_fp8_w8a16 = scale.has_value();
  TORCH_CHECK(N % 32 == 0, "tinygemm requires N to be 32x.");

  int64_t mat1_strideB = mat1.stride(0);
  int64_t mat1_strideM = mat1.stride(1);
  int64_t out_strideB = out.stride(0);
  int64_t out_strideM = out.stride(1);

  // check shapes
  TORCH_CHECK(mat2.size(0) == B && mat2.size(2) == K, "bmm: mat2 shape mismatch!");
  TORCH_CHECK(out.size(0) == B && out.size(1) == M, "bmm: out shape mismatch!");
  if (!use_fp8_w8a16) {
    AT_DISPATCH_REDUCED_FLOATING_TYPES(mat1.scalar_type(), "bmm_kernel_impl", [&] {
      bmm_kernel_impl<scalar_t, scalar_t>(
          out.data_ptr<scalar_t>(),
          mat1.data_ptr<scalar_t>(),
          packed_w.data_ptr<scalar_t>(),
          B,
          M,
          N,
          K,
          mat1_strideB,
          mat1_strideM,
          out_strideB,
          out_strideM);
    });
  } else {  // fp8 bmm
    float scale_val = 0.f;

    auto scale_tensor = scale.value();
    TORCH_CHECK(scale_tensor.ndimension() == 0, "bmm: expect scale to be 0-dim tensor.");
    scale_val = scale_tensor.item<float>();

    bmm_kernel_impl<at::BFloat16, at::Float8_e4m3fn>(
        out.data_ptr<at::BFloat16>(),
        mat1.data_ptr<at::BFloat16>(),
        packed_w.data_ptr<at::Float8_e4m3fn>(),
        B,
        M,
        N,
        K,
        mat1_strideB,
        mat1_strideM,
        out_strideB,
        out_strideM,
        scale_val);
  }
}
