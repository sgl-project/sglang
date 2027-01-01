#include "common.h"
#include "gemm.h"
#include "vec.h"
#include "workspace.h"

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

}  // anonymous namespace

// mat1 : [B, M, K]
// mat2 : [B, N, K] or [B, OC, IC]
// out  : [B, M, N]
// scale: [] 0-dim tensor for per tensor quant
//
void bmm_cpu(
    at::Tensor& out, at::Tensor& mat1, at::Tensor& mat2, bool is_vnni, const std::optional<at::Tensor>& scale) {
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

// Batched blockwise FP8 GEMM for grouped projections:
//   mat1   : [M, G, K] bfloat16/float16 (contiguous)
//   mat2   : [G, N, K] float8_e4m3fn (if is_vnni, each [N, K] group is VNNI-packed)
//   scales2: [G, N / block_N, K / block_K] float32 (contiguous)
//   out    : [M, G, N] out_dtype (contiguous)
at::Tensor fp8_scaled_bmm_cpu(
    at::Tensor& mat1,
    at::Tensor& mat2,
    at::Tensor& scales2,
    std::vector<int64_t> block_size,
    at::ScalarType out_dtype,
    bool is_vnni) {
  CHECK_INPUT(mat1);
  CHECK_INPUT(mat2);
  CHECK_INPUT(scales2);
  CHECK_DIM(3, mat1);
  CHECK_DIM(3, mat2);
  CHECK_DIM(3, scales2);

  const int64_t M = mat1.size(0);
  const int64_t G = mat1.size(1);
  const int64_t K = mat1.size(2);
  const int64_t N = mat2.size(1);

  CHECK_EQ(mat2.size(0), G);
  CHECK_EQ(mat2.size(2), K);
  CHECK_EQ(block_size.size(), 2);
  const int64_t block_size_N = block_size[0];
  const int64_t block_size_K = block_size[1];

  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();
  TORCH_CHECK(block_size_N % BLOCK_N == 0, "fp8_scaled_bmm_cpu: expect block_size_N to be a multiple of BLOCK_N.");
  TORCH_CHECK(
      block_size_K > 0 && block_size_K % 32 == 0,
      "fp8_scaled_bmm_cpu: expect block_size_K to be a positive multiple of 32.");
  TORCH_CHECK(N % BLOCK_N == 0, "fp8_scaled_bmm_cpu: expect N to be a multiple of BLOCK_N.");

  const int64_t scale_size_N = div_up(N, block_size_N);
  const int64_t scale_size_K = div_up(K, block_size_K);
  CHECK_EQ(scales2.size(0), G);
  CHECK_EQ(scales2.size(1), scale_size_N);
  CHECK_EQ(scales2.size(2), scale_size_K);

  const auto st = mat1.scalar_type();
  TORCH_CHECK(st == at::kBFloat16 || st == at::kHalf, "fp8_scaled_bmm_cpu: expect mat1 to be bfloat16 or half.");
  TORCH_CHECK(st == out_dtype, "fp8_scaled_bmm_cpu: expect mat1 dtype == out_dtype.");
  TORCH_CHECK(mat2.scalar_type() == at::kFloat8_e4m3fn, "fp8_scaled_bmm_cpu: expect mat2 to be fp8_e4m3.");
  TORCH_CHECK(scales2.scalar_type() == at::kFloat, "fp8_scaled_bmm_cpu: expect scales2 to be float32.");

  at::Tensor packed_w = mat2;
  if (!is_vnni) {
    at::Tensor flat_w = mat2.reshape({G * N, K});
    packed_w = convert_weight_packed(flat_w).view({G, N, K});
  }
  auto out = at::empty({M, G, N}, mat1.options().dtype(out_dtype));
  if (M == 0 || G == 0 || N == 0) {
    return out;
  }

  const bool use_brgemm = can_use_brgemm<at::Float8_e4m3fn>(M);
  const int64_t size_per_thread = MAX_CACHE_BLOCK_SIZE * BLOCK_N * K + BLOCK_M * BLOCK_N * 2;
  cpu::Workspace ws;
  size_t off_buf = 0;
  if (use_brgemm) {
    const int num_threads = at::get_num_threads();
    off_buf = ws.reserve_bytes(static_cast<size_t>(num_threads * size_per_thread) * mat1.element_size());
    ws.allocate();
  }
  const int64_t buffer_size_per_thread = use_brgemm ? size_per_thread : 0;

  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);
  const int64_t total_NB = G * NB;
  const int64_t blocks_n_per_group = block_size_N / BLOCK_N;
  const int64_t lda = G * K;
  const int64_t ldc = G * N;

  AT_DISPATCH_REDUCED_FLOATING_TYPES(out_dtype, "fp8_scaled_bmm_kernel_impl", [&] {
    scalar_t* __restrict__ out_ptr = out.data_ptr<scalar_t>();
    const scalar_t* __restrict__ mat1_ptr = mat1.data_ptr<scalar_t>();
    const at::Float8_e4m3fn* __restrict__ w_ptr = packed_w.data_ptr<at::Float8_e4m3fn>();
    const float* __restrict__ s_ptr = scales2.data_ptr<float>();
    scalar_t* __restrict__ buf_ptr = use_brgemm ? ws.ptr<scalar_t>(off_buf) : nullptr;

    parallel_2d(MB, total_NB, [&](int64_t mb0, int64_t mb1, int64_t gnb0, int64_t gnb1) {
      int tid = get_thread_num();
      scalar_t* __restrict__ Btmp = buf_ptr ? buf_ptr + tid * buffer_size_per_thread : nullptr;
      float* __restrict__ Ctmp = Btmp ? (float*)((void*)(Btmp + MAX_CACHE_BLOCK_SIZE * BLOCK_N * K)) : nullptr;

      loop_2d<at::Float8_e4m3fn>(mb0, mb1, gnb0, gnb1, BLOCK_N * K, [&](int64_t mb, int64_t gnb, int64_t nb_offset) {
        const int64_t g = gnb / NB;
        const int64_t nb = gnb - g * NB;
        const int64_t mb_start = mb * BLOCK_M;
        const int64_t mb_size = std::min(M - mb_start, BLOCK_M);
        const int64_t nb_start = nb * BLOCK_N;
        const int64_t nb_size = std::min(N - nb_start, BLOCK_N);
        const float* scale_ptr = s_ptr + (g * scale_size_N + nb / blocks_n_per_group) * scale_size_K;
        const bool do_unpack = (mb == mb0);

        tinygemm_kernel<scalar_t>(
            /*   A            */ mat1_ptr + mb_start * lda + g * K,
            /*   B            */ w_ptr + (g * N + nb_start) * K,
            /*   C            */ out_ptr + mb_start * ldc + g * N + nb_start,
            /*   Btmp         */ Btmp ? Btmp + nb_offset * BLOCK_N * K : nullptr,
            /*   Ctmp         */ Ctmp,
            /*   Bbias        */ nullptr,
            /*   scale        */ scale_ptr,
            /*   M            */ mb_size,
            /*   N            */ nb_size,
            /*   K            */ K,
            /*   lda          */ lda,
            /*   ldb          */ nb_size,
            /*   ldc          */ ldc,
            /*   brg          */ use_brgemm,
            /*   block_size_K */ block_size_K,
            /*   do_unpack    */ do_unpack);
      });

      if (use_brgemm) {
        at::native::cpublas::brgemm_release();
      }
    });
  });

  return out;
}
