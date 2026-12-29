#include "common.h"
#include "gemm.h"
#include "moe.h"
#include "quant_fp8.h"

template <typename scalar_t>
void fused_experts_fp8_w8a16_kernel_impl(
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
    bool with_bias) {
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();

  TORCH_CHECK(N % BLOCK_N == 0, "fused_experts_fp8_w8a16_kernel_impl: N must be a multiple of ", BLOCK_N);

  // stage 1: fused intermediate_cache1 = activation(hidden_states @ w1)
  const int64_t MB = div_up(num_tokens_post_pad, BLOCK_M);
  const int64_t NB = N / BLOCK_N;
  // block_size_N == 1 selects the per-channel scale layout: one scale value
  // per output row, constant across all of K (w1s/w2s have a trailing dim of 1).
  const bool per_channel = (block_size_N == 1);
  int64_t scale_size_N = div_up(2 * N, block_size_N);
  int64_t scale_size_K = per_channel ? 1 : div_up(K, block_size_K);
  int64_t blocks_n_per_group = per_channel ? 1 : block_size_N / BLOCK_N;

  const int64_t packed_K = get_row_size<at::Float8_e4m3fn>(K);

  const int64_t stride_e = 2 * N * packed_K;
  const int64_t stride_n = packed_K;

  int64_t avg_M = std::max(int64_t(1), M * topk / E);
  const bool use_brgemm = can_use_brgemm<at::Float8_e4m3fn>(avg_M);

  const int64_t B_tmp_size_per_thread = moe_btmp_elems_per_thread<at::Float8_e4m3fn>(N, K);

  AT_DISPATCH_BOOL(per_channel, is_per_channel, [&] {
    constexpr FP8ScaleMode scale_mode = is_per_channel ? FP8ScaleMode::PerChannel : FP8ScaleMode::BlockWise;

    parallel_2d(MB, NB, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
      int tid = get_thread_num();
      scalar_t* __restrict__ A = A_tmp + tid * BLOCK_M * K;
      scalar_t* __restrict__ B_thread = B_tmp + tid * B_tmp_size_per_thread;
      alignas(64) float C0[BLOCK_M * BLOCK_N];
      alignas(64) float C1[BLOCK_M * BLOCK_N];

      loop_2d<at::Float8_e4m3fn>(mb0, mb1, nb0, nb1, 2 * BLOCK_N * K, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
        const int64_t nb_upper = nb;
        const int64_t nb_lower = nb + NB;
        const int64_t n_size = BLOCK_N;

        int32_t expert_id = expert_ids[mb];
        const at::Float8_e4m3fn* __restrict__ B0 = packed_w1 + expert_id * stride_e + nb_upper * BLOCK_N * stride_n;
        const at::Float8_e4m3fn* __restrict__ B1 = packed_w1 + expert_id * stride_e + nb_lower * BLOCK_N * stride_n;
        const float* __restrict__ Bs0 =
            w1s + expert_id * scale_size_N * scale_size_K +
            (is_per_channel ? nb_upper * BLOCK_N : nb_upper / blocks_n_per_group) * scale_size_K;
        const float* __restrict__ Bs1 =
            w1s + expert_id * scale_size_N * scale_size_K +
            (is_per_channel ? nb_lower * BLOCK_N : nb_lower / blocks_n_per_group) * scale_size_K;
        const float* __restrict__ B0_bias = with_bias ? w1_bias + expert_id * 2 * N + nb_upper * BLOCK_N : nullptr;
        const float* __restrict__ B1_bias = with_bias ? w1_bias + expert_id * 2 * N + nb_lower * BLOCK_N : nullptr;

        int64_t m_size = offsets[mb + 1] - offsets[mb];
        if (nb_offset == 0) {
          const int32_t* A_ids = sorted_ids + mb * BLOCK_M;
          for (int64_t m = 0; m < m_size; ++m) {
            int32_t index = A_ids[m] / topk;
            copy_stub(A + m * K, input + index * K, K);
          }
        }

        int32_t pre_expert_id = mb == 0 ? -1 : expert_ids[mb - 1];
        bool do_unpack = (mb == mb0) || (expert_id != pre_expert_id);
        scalar_t* __restrict__ Btmp0 = B_thread + nb_offset * 2 * BLOCK_N * K;
        scalar_t* __restrict__ Btmp1 = Btmp0 + BLOCK_N * K;

        tinygemm_kernel<scalar_t, float, scale_mode>(
            A,
            B0,
            C0,
            Btmp0,
            nullptr,
            B0_bias,
            Bs0,
            m_size,
            n_size,
            K,
            K,
            n_size,
            BLOCK_N,
            use_brgemm,
            block_size_K,
            do_unpack);
        tinygemm_kernel<scalar_t, float, scale_mode>(
            A,
            B1,
            C1,
            Btmp1,
            nullptr,
            B1_bias,
            Bs1,
            m_size,
            n_size,
            K,
            K,
            n_size,
            BLOCK_N,
            use_brgemm,
            block_size_K,
            do_unpack);

        apply_moe_activation_tile(ic1 + offsets[mb] * N, C0, C1, m_size, N, nb, BLOCK_N, act_func, alpha, limit);
      });

      if (use_brgemm) {
        at::native::cpublas::brgemm_release();
      }
    });

    // stage 2: intermediate_cache2 = intermediate_cache1 @ w2
    //   w2 : [E, K, N] as [E, OC, IC]
    const int64_t OC = K;  // rename K as OC
    const int64_t IC = N;  // rename N as IC
    const int64_t MB2 = MB;
    const int64_t NB2 = div_up(OC, BLOCK_N);
    scale_size_N = div_up(K, block_size_N);
    scale_size_K = is_per_channel ? 1 : div_up(N, block_size_K);
    const int64_t packed_IC = get_row_size<at::Float8_e4m3fn>(IC);
    const int64_t stride_e2 = OC * packed_IC;
    const int64_t stride_oc = packed_IC;

    // parallel on [MB2, NB2]
    parallel_2d(MB2, NB2, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
      int tid = get_thread_num();
      alignas(64) float C[BLOCK_M * BLOCK_N];

      loop_2d<at::Float8_e4m3fn>(mb0, mb1, nb0, nb1, BLOCK_N * IC, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
        int64_t m_size = offsets[mb + 1] - offsets[mb];
        int64_t n_size = std::min(OC - nb * BLOCK_N, BLOCK_N);

        // A ptr from ic1 of [M * topk, N] in sorted order
        // so as to avoid copy A to tmp buffer again
        const scalar_t* __restrict__ A = ic1 + offsets[mb] * N;
        const int32_t* A_ids = sorted_ids + mb * BLOCK_M;

        // B shape [IC, n_size] in vnni format
        int32_t expert_id = expert_ids[mb];
        const at::Float8_e4m3fn* __restrict__ B = packed_w2 + expert_id * stride_e2 + nb * BLOCK_N * stride_oc;
        const float* __restrict__ Bs = w2s + expert_id * scale_size_N * scale_size_K +
                                       (is_per_channel ? nb * BLOCK_N : nb / blocks_n_per_group) * scale_size_K;
        const float* __restrict__ B_bias = with_bias ? w2_bias + expert_id * OC + nb * BLOCK_N : nullptr;

        // do unpacking for the first row or a new expert
        int32_t pre_expert_id = mb == 0 ? -1 : expert_ids[mb - 1];
        bool do_unpack = (mb == mb0) || (expert_id != pre_expert_id);

        tinygemm_kernel<scalar_t, float, scale_mode>(
            /*   A            */ A,
            /*   B            */ B,
            /*   C            */ C,
            /*   Btmp         */ B_tmp + tid * B_tmp_size_per_thread + nb_offset * BLOCK_N * IC,
            /*   Ctmp         */ nullptr,
            /*   Bbias        */ B_bias,
            /*   scale        */ Bs,
            /*   M            */ m_size,
            /*   N            */ n_size,
            /*   K            */ IC,
            /*   lda          */ IC,
            /*   ldb          */ n_size,
            /*   ldc          */ BLOCK_N,
            /*   brg          */ use_brgemm,
            /*   block_size_K */ block_size_K,
            /*   do_unpack    */ do_unpack);

        // 2.b copy from C to ic2 in original order
        //   and also mul topk_weights in float32
        for (int64_t m = 0; m < m_size; ++m) {
          int32_t index = A_ids[m];
          float weight = topk_weights[index];
          copy_mul_stub(ic2 + index * K + nb * BLOCK_N, C + m * BLOCK_N, weight, n_size);
        }
      });

      if (use_brgemm) {
        at::native::cpublas::brgemm_release();
      }
    });
  });

  // stage 3: out = intermediate_cache2.sum(dim=1)
  //   from [M, topk, K] to [M, K]
  at::parallel_for(0, M, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      sum_stub(output + m * K, ic2 + m * topk * K, topk, K);
    }
  });
}

#define INSTANTIATE_MOE_FP8_W8A16_TEMPLATE(TYPE)           \
  template void fused_experts_fp8_w8a16_kernel_impl<TYPE>( \
      TYPE* __restrict__ output,                           \
      TYPE* __restrict__ ic1,                              \
      TYPE* __restrict__ ic2,                              \
      TYPE* __restrict__ A_tmp,                            \
      TYPE* __restrict__ B_tmp,                            \
      const TYPE* __restrict__ input,                      \
      const at::Float8_e4m3fn* __restrict__ packed_w1,     \
      const at::Float8_e4m3fn* __restrict__ packed_w2,     \
      const float* __restrict__ w1_bias,                   \
      const float* __restrict__ w2_bias,                   \
      const float* __restrict__ w1s,                       \
      const float* __restrict__ w2s,                       \
      int64_t block_size_N,                                \
      int64_t block_size_K,                                \
      const float* __restrict__ topk_weights,              \
      const int32_t* __restrict__ sorted_ids,              \
      const int32_t* __restrict__ expert_ids,              \
      const int32_t* __restrict__ offsets,                 \
      int64_t M,                                           \
      int64_t N,                                           \
      int64_t K,                                           \
      int64_t E,                                           \
      int64_t topk,                                        \
      int64_t num_tokens_post_pad,                         \
      float alpha,                                         \
      float limit,                                         \
      CPUActMethod act_func,                               \
      bool with_bias)

INSTANTIATE_MOE_FP8_W8A16_TEMPLATE(at::BFloat16);
INSTANTIATE_MOE_FP8_W8A16_TEMPLATE(at::Half);

template <typename scalar_t>
void shared_expert_fp8_w8a16_kernel_impl(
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
    float limit) {
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();

  TORCH_CHECK(N % BLOCK_N == 0, "shared_expert_fp8_w8a16_kernel_impl: N must be a multiple of ", BLOCK_N);

  // stage 1: fused ic = silu(hidden_states @ w1)
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = N / BLOCK_N;
  int64_t scale_size_K = div_up(K, block_size_K);
  int64_t blocks_n_per_group = block_size_N / BLOCK_N;

  const bool use_brgemm = can_use_brgemm<at::Float8_e4m3fn>(M);
  const bool apply_scaling_factor = fused_experts_out != nullptr;

  const int64_t B_tmp_size_per_thread = moe_btmp_elems_per_thread<at::Float8_e4m3fn>(N, K);

  const int n_scale = use_brgemm ? 2 : 0;
  parallel_2d(MB, NB, 0, n_scale, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
    int tid = get_thread_num();
    scalar_t* __restrict__ B_thread = B_tmp + tid * B_tmp_size_per_thread;
    alignas(64) float C0[BLOCK_M * BLOCK_N];
    alignas(64) float C1[BLOCK_M * BLOCK_N];

    loop_2d<at::Float8_e4m3fn>(mb0, mb1, nb0, nb1, 2 * BLOCK_N * K, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
      const int64_t nb_upper = nb;
      const int64_t nb_lower = nb + NB;
      int64_t m_size = std::min(M - mb * BLOCK_M, BLOCK_M);
      const int64_t n_size = BLOCK_N;

      // do unpacking for the first row
      bool do_unpack = (mb == mb0);

      scalar_t* __restrict__ Btmp0 = B_thread + nb_offset * 2 * BLOCK_N * K;
      scalar_t* __restrict__ Btmp1 = Btmp0 + BLOCK_N * K;

      tinygemm_kernel<scalar_t>(
          /*   A            */ input + mb * BLOCK_M * K,
          /*   B            */ packed_w1 + nb_upper * BLOCK_N * K,
          /*   C            */ C0,
          /*   Btmp         */ Btmp0,
          /*   Ctmp         */ nullptr,
          /*   Bbias        */ nullptr,
          /*   scale        */ w1s + (nb_upper / blocks_n_per_group) * scale_size_K,
          /*   M            */ m_size,
          /*   N            */ n_size,
          /*   K            */ K,
          /*   lda          */ K,
          /*   ldb          */ n_size,
          /*   ldc          */ BLOCK_N,
          /*   brg          */ use_brgemm,
          /*   block_size_K */ block_size_K,
          /*   do_unpack    */ do_unpack);
      tinygemm_kernel<scalar_t>(
          /*   A            */ input + mb * BLOCK_M * K,
          /*   B            */ packed_w1 + nb_lower * BLOCK_N * K,
          /*   C            */ C1,
          /*   Btmp         */ Btmp1,
          /*   Ctmp         */ nullptr,
          /*   Bbias        */ nullptr,
          /*   scale        */ w1s + (nb_lower / blocks_n_per_group) * scale_size_K,
          /*   M            */ m_size,
          /*   N            */ n_size,
          /*   K            */ K,
          /*   lda          */ K,
          /*   ldb          */ n_size,
          /*   ldc          */ BLOCK_N,
          /*   brg          */ use_brgemm,
          /*   block_size_K */ block_size_K,
          /*   do_unpack    */ do_unpack);

      apply_moe_activation_tile(
          ic + mb * BLOCK_M * N,
          C0,
          C1,
          m_size,
          N,
          nb,
          BLOCK_N,
          has_limit ? CPUActMethod::silu_and_mul_clamp : CPUActMethod::silu_and_mul,
          0.f,
          limit);
    });

    if (use_brgemm) {
      at::native::cpublas::brgemm_release();
    }
  });

  // stage 2: output = ic @ w2
  //   w2 : [K, N] as [OC, IC]
  const int64_t OC = K;  // rename K as OC
  const int64_t IC = N;  // rename N as IC
  const int64_t MB2 = MB;
  const int64_t NB2 = div_up(K, BLOCK_N);
  scale_size_K = div_up(N, block_size_K);

  // parallel on [MB2, NB2]
  parallel_2d(MB2, NB2, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
    int tid = get_thread_num();
    alignas(64) float C[BLOCK_M * BLOCK_N];

    loop_2d<at::Float8_e4m3fn>(mb0, mb1, nb0, nb1, BLOCK_N * IC, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
      int64_t m_size = std::min(M - mb * BLOCK_M, BLOCK_M);
      int64_t n_size = std::min(OC - nb * BLOCK_N, BLOCK_N);

      // do unpacking for the first row
      bool do_unpack = (mb == mb0);

      // 2.a gemm: C = A @ B
      tinygemm_kernel<scalar_t>(
          /*   A            */ ic + mb * BLOCK_M * N,
          /*   B            */ packed_w2 + nb * BLOCK_N * N,
          /*   C            */ C,
          /*   Btmp         */ B_tmp + tid * B_tmp_size_per_thread + nb_offset * BLOCK_N * IC,
          /*   Ctmp         */ nullptr,
          /*   Bbias        */ nullptr,
          /*   scale        */ w2s + (nb / blocks_n_per_group) * scale_size_K,
          /*   M            */ m_size,
          /*   N            */ n_size,
          /*   K            */ IC,
          /*   lda          */ IC,
          /*   ldb          */ n_size,
          /*   ldc          */ BLOCK_N,
          /*   brg          */ use_brgemm,
          /*   block_size_K */ block_size_K,
          /*   do_unpack    */ do_unpack);

      // 2.b copy from C to output and add fused_experts_out
      scalar_t* __restrict__ out = output + mb * BLOCK_M * K + nb * BLOCK_N;
      const scalar_t* __restrict__ fused_out =
          apply_scaling_factor ? fused_experts_out + mb * BLOCK_M * K + nb * BLOCK_N : nullptr;
      for (int64_t m = 0; m < m_size; ++m) {
        const scalar_t* __restrict__ fused_out_row = apply_scaling_factor ? (fused_out + m * K) : nullptr;
        add_mul_stub(out + m * K, C + m * BLOCK_N, fused_out_row, routed_scaling_factor, n_size);
      }
    });

    if (use_brgemm) {
      at::native::cpublas::brgemm_release();
    }
  });
}

#define INSTANTIATE_SHARED_EXPERT_FP8_W8A16_TEMPLATE(TYPE) \
  template void shared_expert_fp8_w8a16_kernel_impl<TYPE>( \
      TYPE* __restrict__ output,                           \
      TYPE* __restrict__ ic,                               \
      TYPE* __restrict__ B_tmp,                            \
      const TYPE* __restrict__ input,                      \
      const at::Float8_e4m3fn* __restrict__ packed_w1,     \
      const at::Float8_e4m3fn* __restrict__ packed_w2,     \
      const float* __restrict__ w1s,                       \
      const float* __restrict__ w2s,                       \
      int64_t block_size_N,                                \
      int64_t block_size_K,                                \
      const TYPE* __restrict__ fused_experts_out,          \
      float routed_scaling_factor,                         \
      int64_t M,                                           \
      int64_t N,                                           \
      int64_t K,                                           \
      bool has_limit,                                      \
      float limit)

INSTANTIATE_SHARED_EXPERT_FP8_W8A16_TEMPLATE(at::BFloat16);
INSTANTIATE_SHARED_EXPERT_FP8_W8A16_TEMPLATE(at::Half);

namespace {

template <typename scalar_t>
float quantize_fp8_cpu_row(const scalar_t* input, at::Float8_e4m3fn* output, int64_t count) {
  float scale;
  CPU_DISPATCH_ISA([&] { quantize_row_fp8<isa>(output, scale, input, static_cast<int>(count)); });
  return scale;
}

// FP8 quantization magnifies differences from the approximate SiLU used by W8A16.
template <typename scalar_t>
inline void fp8_silu_and_mul(scalar_t* output, const scalar_t* gate, const scalar_t* up, int64_t size) {
  using BVec = at::vec::Vectorized<scalar_t>;
  using FVec = at::vec::Vectorized<float>;
  const FVec one(1.f);
  for (int64_t d = 0; d < size; d += BVec::size()) {
    auto [x0, x1] = load_float_vec2(gate + d);
    auto [y0, y1] = load_float_vec2(up + d);
    x0 = x0 / (one + x0.neg().exp_u20()) * y0;
    x1 = x1 / (one + x1.neg().exp_u20()) * y1;
    convert_from_float_ext<scalar_t>(x0, x1).store(output + d);
  }
}

template <typename scalar_t>
void fp8_silu_and_quantize(
    const scalar_t* input, scalar_t* silu_tmp, at::Float8_e4m3fn* output, float* scales, int64_t rows, int64_t N) {
  at::parallel_for(0, rows, 0, [&](int64_t begin, int64_t end) {
    auto* row_tmp = silu_tmp + get_thread_num() * N;
    for (int64_t row = begin; row < end; ++row) {
      fp8_silu_and_mul(row_tmp, input + row * 2 * N, input + row * 2 * N + N, N);
      scales[row] = quantize_fp8_cpu_row(row_tmp, output + row * N, N);
    }
  });
}

template <typename scalar_t>
void fp8_down(
    scalar_t* ic2,
    const at::Float8_e4m3fn* input,
    const float* scales,
    const at::Float8_e4m3fn* weight,
    const float* weight_scales,
    const float* topk_weights,
    const int32_t* sorted_ids,
    const int32_t* expert_ids,
    const int32_t* offsets,
    float* C_tmp,
    float* Ukernel_tmp,
    int64_t MB,
    int64_t N,
    int64_t K) {
  constexpr int64_t BM = block_size_m();
  constexpr int64_t BN = block_size_n();
  const int64_t NB = K / BN;
  const int64_t KB = N / BLOCK_K;
  at::parallel_for(0, MB * NB, 1, [&](int64_t begin, int64_t end) {
    const int tid = get_thread_num();
    float* C = C_tmp + tid * 2 * BM * BN;
    float* ukernel = Ukernel_tmp + tid * 2 * BM * BN;
    alignas(64) scalar_t down[BM * BN];
    for (int64_t i = begin; i < end; ++i) {
      const int64_t mb = i / NB;
      const int64_t nb = i % NB;
      const int64_t offset = offsets[mb];
      const int64_t rows = offsets[mb + 1] - offset;
      const int64_t expert = expert_ids[mb];
      const at::Float8_e4m3fn* A = input + offset * N;
      const at::Float8_e4m3fn* B = weight + expert * K * N + nb * BN * N;
      const float* Bs = weight_scales + expert * K * KB + nb * BN * KB;
      std::fill_n(C, BM * BN, 0.f);
      for (int64_t kb = 0; kb < KB; ++kb) {
        fp8_moe_gemm_tile(C, A + kb * BLOCK_K, B + kb * BLOCK_K * BN, Bs + kb * BN, rows, BLOCK_K, N, ukernel);
      }
      // Round the down output before applying routing weights.
      store_fp8_moe_result(C, down, rows, BN, scales + offset);
      for (int64_t row = 0; row < rows; ++row) {
        const int32_t index = sorted_ids[mb * BM + row];
        copy_mul_stub(ic2 + index * K + nb * BN, down + row * BN, topk_weights[index], BN);
      }
    }
    at::native::cpublas::brgemm_release();
  });
}

}  // anonymous namespace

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
    int64_t K) {
  constexpr int64_t BM = block_size_m();
  constexpr int64_t BN = block_size_n();
  const int64_t MB = div_up(M, BM);
  const int64_t NB1 = 2 * N / BN;
  const int64_t KB1 = K / BLOCK_K;
  at::parallel_for(0, M, 0, [&](int64_t begin, int64_t end) {
    for (int64_t row = begin; row < end; ++row) {
      As_tmp[row] = quantize_fp8_cpu_row(input + row * K, Aq_tmp + row * K, K);
    }
  });
  at::parallel_for(0, MB * NB1, 0, [&](int64_t begin, int64_t end) {
    alignas(64) float C[BM * BN];
    alignas(64) float ukernel[BM * BN];
    for (int64_t i = begin; i < end; ++i) {
      const int64_t mb = i / NB1;
      const int64_t nb = i % NB1;
      const int64_t rows = std::min(BM, M - mb * BM);
      std::fill_n(C, BM * BN, 0.f);
      for (int64_t kb = 0; kb < KB1; ++kb) {
        fp8_moe_gemm_tile(
            C,
            Aq_tmp + mb * BM * K + kb * BLOCK_K,
            packed_w1 + (nb * KB1 + kb) * BN * BLOCK_K,
            w1s + (nb * KB1 + kb) * BN,
            rows,
            BLOCK_K,
            K,
            ukernel);
      }
      store_fp8_moe_result(C, ic0 + mb * BM * 2 * N + nb * BN, rows, 2 * N, As_tmp + mb * BM);
    }
    at::native::cpublas::brgemm_release();
  });

  // Reuse activation storage and scales only after every gate/up tile is complete.
  fp8_silu_and_quantize(ic0, silu_tmp, Aq_tmp, As_tmp, M, N);

  const int64_t NB2 = K / BN;
  const int64_t KB2 = N / BLOCK_K;
  at::parallel_for(0, MB * NB2, 0, [&](int64_t begin, int64_t end) {
    alignas(64) float C[BM * BN];
    alignas(64) float ukernel[BM * BN];
    alignas(64) scalar_t down[BM * BN];
    for (int64_t i = begin; i < end; ++i) {
      const int64_t mb = i / NB2;
      const int64_t nb = i % NB2;
      const int64_t rows = std::min(BM, M - mb * BM);
      std::fill_n(C, BM * BN, 0.f);
      for (int64_t kb = 0; kb < KB2; ++kb) {
        fp8_moe_gemm_tile(
            C,
            Aq_tmp + mb * BM * N + kb * BLOCK_K,
            packed_w2 + (nb * KB2 + kb) * BN * BLOCK_K,
            w2s + (nb * KB2 + kb) * BN,
            rows,
            BLOCK_K,
            N,
            ukernel);
      }
      store_fp8_moe_result(C, down, rows, BN, As_tmp + mb * BM);
      for (int64_t row = 0; row < rows; ++row) {
        const int64_t offset = (mb * BM + row) * K + nb * BN;
        if (fused_experts_out != nullptr) {
          add_mul_stub(output + offset, down + row * BN, fused_experts_out + offset, routed_scaling_factor, BN);
        } else {
          copy_stub(output + offset, down + row * BN, BN);
        }
      }
    }
    at::native::cpublas::brgemm_release();
  });
}

#define INSTANTIATE_SHARED_EXPERT_FP8_W8A8_TEMPLATE(TYPE) \
  template void shared_expert_fp8_w8a8_kernel_impl<TYPE>( \
      TYPE * output,                                      \
      TYPE * ic0,                                         \
      TYPE * silu_tmp,                                    \
      at::Float8_e4m3fn * Aq_tmp,                         \
      float* As_tmp,                                      \
      const TYPE* input,                                  \
      const at::Float8_e4m3fn* packed_w1,                 \
      const at::Float8_e4m3fn* packed_w2,                 \
      const float* w1s,                                   \
      const float* w2s,                                   \
      const TYPE* fused_experts_out,                      \
      float routed_scaling_factor,                        \
      int64_t M,                                          \
      int64_t N,                                          \
      int64_t K)

INSTANTIATE_SHARED_EXPERT_FP8_W8A8_TEMPLATE(at::BFloat16);
INSTANTIATE_SHARED_EXPERT_FP8_W8A8_TEMPLATE(at::Half);

// act : per channel quant
// weight: per block_N x block_K quant
template <typename scalar_t>
void fused_experts_fp8_w8a8_kernel_impl(
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ ic0,
    scalar_t* __restrict__ ic1,
    scalar_t* __restrict__ ic2,
    at::Float8_e4m3fn* __restrict__ A_tmp,
    float* __restrict__ C_tmp,
    float* __restrict__ Ukernel_tmp,
    at::Float8_e4m3fn* __restrict__ Aq_tmp,
    float* __restrict__ As_tmp,
    const at::Float8_e4m3fn* __restrict__ input,
    const at::Float8_e4m3fn* __restrict__ packed_w1,
    const at::Float8_e4m3fn* __restrict__ packed_w2,
    const float* __restrict__ As,
    const float* __restrict__ w1s,
    const float* __restrict__ w2s,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ offsets,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t topk,
    int64_t num_tokens_post_pad) {
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();
  const int64_t MB = div_up(num_tokens_post_pad, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);
  const int64_t KB = K / BLOCK_K;
  const int64_t stride_e = 2 * N * K;
  at::parallel_for(0, MB * NB, 1, [&](int64_t begin, int64_t end) {
    int tid = get_thread_num();
    at::Float8_e4m3fn* __restrict__ A = A_tmp + tid * BLOCK_M * K;
    float* __restrict__ C0 = C_tmp + tid * 2 * BLOCK_M * BLOCK_N;
    float* __restrict__ C1 = C0 + BLOCK_M * BLOCK_N;
    alignas(64) float As_[BLOCK_M];
    float* __restrict__ ukernel_buf_1 = Ukernel_tmp + tid * 2 * BLOCK_M * BLOCK_N;
    float* __restrict__ ukernel_buf_2 = ukernel_buf_1 + BLOCK_M * BLOCK_N;
    int64_t cached_mb = -1;
    for (int64_t i = begin; i < end; ++i) {
      int64_t mb = i / NB;
      int64_t nb = i % NB;
      int64_t nb1 = nb + NB;
      int32_t expert_id = expert_ids[mb];
      const at::Float8_e4m3fn* __restrict__ B = packed_w1 + expert_id * stride_e;
      const float* __restrict__ Bs = w1s + expert_id * KB * 2 * N;
      const int32_t* A_ids = sorted_ids + mb * BLOCK_M;
      int64_t m_size = offsets[mb + 1] - offsets[mb];

      if (mb != cached_mb) {
        for (int64_t m = 0; m < m_size; ++m) {
          int32_t index = A_ids[m] / topk;
          std::memcpy(A + m * K, input + index * K, K);
          As_[m] = As[index];
        }
        cached_mb = mb;
      }
      const int64_t offset = offsets[mb];
      std::fill_n(C0, BLOCK_M * BLOCK_N, 0.f);
      for (int kci = 0; kci < KB; ++kci) {
        fp8_moe_gemm_tile(
            C0,
            A + kci * BLOCK_K,
            B + (nb * KB + kci) * BLOCK_K * BLOCK_N,
            Bs + nb * BLOCK_N * KB + kci * BLOCK_N,
            m_size,
            BLOCK_K,
            K,
            ukernel_buf_1);
      }
      store_fp8_moe_result(C0, ic0 + offset * 2 * N + nb * BLOCK_N, m_size, 2 * N, As_);
      std::fill_n(C1, BLOCK_M * BLOCK_N, 0.f);
      for (int kci = 0; kci < KB; ++kci) {
        fp8_moe_gemm_tile(
            C1,
            A + kci * BLOCK_K,
            B + (nb1 * KB + kci) * BLOCK_K * BLOCK_N,
            Bs + nb1 * BLOCK_N * KB + kci * BLOCK_N,
            m_size,
            BLOCK_K,
            K,
            ukernel_buf_2);
      }
      store_fp8_moe_result(C1, ic0 + offset * 2 * N + nb1 * BLOCK_N, m_size, 2 * N, As_);
    }
    at::native::cpublas::brgemm_release();
  });

  // Quantizes each SiLU row immediately, reusing per-thread scratch.
  fp8_silu_and_quantize(ic0, ic1, Aq_tmp, As_tmp, M * topk, N);

  // stage 2: intermediate_cache2 = intermediate_cache1 @ w2
  //   w2 : [E, K, N] as [E, OC, IC]
  fp8_down(
      ic2, Aq_tmp, As_tmp, packed_w2, w2s, topk_weights, sorted_ids, expert_ids, offsets, C_tmp, Ukernel_tmp, MB, N, K);

  // stage 3: out = intermediate_cache2.sum(dim=1)
  //   from [M, topk, K] to [M, K]
  at::parallel_for(0, M, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      sum_stub(output + m * K, ic2 + m * topk * K, topk, K);
    }
  });
}

#define INSTANTIATE_MOE_FP8_W8A8_TEMPLATE(TYPE)           \
  template void fused_experts_fp8_w8a8_kernel_impl<TYPE>( \
      TYPE* __restrict__ output,                          \
      TYPE* __restrict__ ic0,                             \
      TYPE* __restrict__ ic1,                             \
      TYPE* __restrict__ ic2,                             \
      at::Float8_e4m3fn* __restrict__ A_tmp,              \
      float* __restrict__ C_tmp,                          \
      float* __restrict__ Ukernel_tmp,                    \
      at::Float8_e4m3fn* __restrict__ Aq_tmp,             \
      float* __restrict__ As_tmp,                         \
      const at::Float8_e4m3fn* __restrict__ input,        \
      const at::Float8_e4m3fn* __restrict__ packed_w1,    \
      const at::Float8_e4m3fn* __restrict__ packed_w2,    \
      const float* __restrict__ As,                       \
      const float* __restrict__ w1s,                      \
      const float* __restrict__ w2s,                      \
      const float* __restrict__ topk_weights,             \
      const int32_t* __restrict__ sorted_ids,             \
      const int32_t* __restrict__ expert_ids,             \
      const int32_t* __restrict__ offsets,                \
      int64_t M,                                          \
      int64_t N,                                          \
      int64_t K,                                          \
      int64_t topk,                                       \
      int64_t num_tokens_post_pad)

INSTANTIATE_MOE_FP8_W8A8_TEMPLATE(at::BFloat16);
INSTANTIATE_MOE_FP8_W8A8_TEMPLATE(at::Half);
