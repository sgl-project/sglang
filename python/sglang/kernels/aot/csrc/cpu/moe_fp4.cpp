#include "common.h"
#include "gemm.h"
#include "moe.h"

template <typename scalar_t>
void fused_experts_fp4_kernel_impl(
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ ic0,
    scalar_t* __restrict__ ic1,
    scalar_t* __restrict__ ic2,
    scalar_t* __restrict__ A_tmp,
    scalar_t* __restrict__ B_tmp,
    float* __restrict__ C_tmp,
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
    bool with_bias) {
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();

  // stage 1: intermediate_cache0 = hidden_states @ w1
  const int64_t MB = div_up(num_tokens_post_pad, BLOCK_M);
  const int64_t NB = div_up(2 * N, BLOCK_N);
  int64_t scale_size_N = 2 * N;
  int64_t scale_size_K = div_up(K, block_size_K);

  const int64_t packed_K = get_row_size<uint8_t>(K);
  const int64_t stride_e = 2 * N * packed_K;
  const int64_t stride_n = packed_K;

  int64_t avg_M = std::max(int64_t(1), M * topk / E);
  const bool use_brgemm = can_use_brgemm<uint8_t>(avg_M);

  int64_t B_tmp_size_per_thread = MAX_CACHE_BLOCK_SIZE * BLOCK_N * std::max(K, N);

  parallel_2d(MB, NB, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
    // get local pointers
    int tid = get_thread_num();
    scalar_t* __restrict__ A = A_tmp + tid * BLOCK_M * K;

    loop_2d<uint8_t>(mb0, mb1, nb0, nb1, BLOCK_N * K, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
      int64_t n_size = std::min(2 * N - nb * BLOCK_N, BLOCK_N);

      // B shape [K, n_size] in vnni format
      int32_t expert_id = expert_ids[mb];
      const uint8_t* __restrict__ B = packed_w1 + expert_id * stride_e + nb * BLOCK_N * stride_n;
      const uint8_t* __restrict__ Bs = w1s + expert_id * scale_size_N * scale_size_K + nb * BLOCK_N * scale_size_K;
      const float* __restrict__ B_bias = with_bias ? w1_bias + expert_id * 2 * N + nb * BLOCK_N : nullptr;

      // do unpacking for the first row or a new expert
      int32_t pre_expert_id = mb == 0 ? -1 : expert_ids[mb - 1];
      bool do_unpack = (mb == mb0) || (expert_id != pre_expert_id);

      int64_t m_size = offsets[mb + 1] - offsets[mb];

      if (nb_offset == 0) {
        // 1.a load A
        const int32_t* A_ids = sorted_ids + mb * BLOCK_M;
        for (int64_t m = 0; m < m_size; ++m) {
          int32_t index = A_ids[m] / topk;
          copy_stub(A + m * K, input + index * K, K);
        }
      }

      const int64_t offset = offsets[mb];
      tinygemm_kernel<scalar_t>(
          /*   A            */ A,
          /*   B            */ B,
          /*   C            */ ic0 + offset * 2 * N + nb * BLOCK_N,
          /*   Btmp         */ B_tmp + tid * B_tmp_size_per_thread + nb_offset * BLOCK_N * K,
          /*   Ctmp         */ C_tmp + tid * 2 * BLOCK_M * BLOCK_N,
          /*   Bbias        */ B_bias,
          /*   scale        */ Bs,
          /*   M            */ m_size,
          /*   N            */ n_size,
          /*   K            */ K,
          /*   lda          */ K,
          /*   ldb          */ n_size,
          /*   ldc          */ 2 * N,
          /*   brg          */ use_brgemm,
          /*   block_size_K */ block_size_K,
          /*   do_unpack    */ do_unpack);
    });

    if (use_brgemm) {
      at::native::cpublas::brgemm_release();
    }
  });

  // stage 1.5: intermediate_cache1 = activation(intermediate_cache0)
  if (act_func == CPUActMethod::silu_and_mul) {
    at::parallel_for(0, M * topk, 0, [&](int64_t begin, int64_t end) {
      for (int64_t m = begin; m < end; ++m) {
        silu_and_mul_stub(ic1 + m * N, ic0 + m * 2 * N, ic0 + m * 2 * N + N, N);
      }
    });
  } else if (act_func == CPUActMethod::gelu_and_mul) {
    at::parallel_for(0, M * topk, 0, [&](int64_t begin, int64_t end) {
      for (int64_t m = begin; m < end; ++m) {
        gelu_and_mul_stub(ic1 + m * N, ic0 + m * 2 * N, ic0 + m * 2 * N + N, N);
      }
    });
  } else if (act_func == CPUActMethod::swiglu) {
    at::parallel_for(0, M * topk, 0, [&](int64_t begin, int64_t end) {
      for (int64_t m = begin; m < end; ++m) {
        clamp_sigmoid_and_mul_stub(ic1 + m * N, ic0 + m * 2 * N, N / 2, alpha, limit);
        clamp_sigmoid_and_mul_stub(ic1 + m * N + N / 2, ic0 + m * 2 * N + N, N / 2, alpha, limit);
      }
    });
  }

  // stage 2: intermediate_cache2 = intermediate_cache1 @ w2
  //   w2 : [E, K, N] as [E, OC, IC]
  const int64_t OC = K;  // rename K as OC
  const int64_t IC = N;  // rename N as IC
  const int64_t MB2 = MB;
  const int64_t NB2 = div_up(OC, BLOCK_N);
  scale_size_N = K;
  scale_size_K = div_up(N, block_size_K);
  const int64_t packed_IC = get_row_size<uint8_t>(IC);
  const int64_t stride_e2 = OC * packed_IC;
  const int64_t stride_oc = packed_IC;

  // parallel on [MB2, NB2]
  parallel_2d(MB2, NB2, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
    int tid = get_thread_num();
    alignas(64) scalar_t C[BLOCK_M * BLOCK_K];

    loop_2d<uint8_t>(mb0, mb1, nb0, nb1, BLOCK_N * IC, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
      int64_t m_size = offsets[mb + 1] - offsets[mb];
      int64_t n_size = std::min(OC - nb * BLOCK_N, BLOCK_N);

      // A ptr from ic1 of [M * topk, N] in sorted order
      // so as to avoid copy A to tmp buffer again
      const scalar_t* __restrict__ A = ic1 + offsets[mb] * N;
      const int32_t* A_ids = sorted_ids + mb * BLOCK_M;

      // B shape [IC, n_size] in vnni format
      int32_t expert_id = expert_ids[mb];
      const uint8_t* __restrict__ B = packed_w2 + expert_id * stride_e2 + nb * BLOCK_N * stride_oc;
      const uint8_t* __restrict__ Bs = w2s + expert_id * scale_size_N * scale_size_K + nb * BLOCK_N * scale_size_K;
      const float* __restrict__ B_bias = with_bias ? w2_bias + expert_id * OC + nb * BLOCK_N : nullptr;

      // do unpacking for the first row or a new expert
      int32_t pre_expert_id = mb == 0 ? -1 : expert_ids[mb - 1];
      bool do_unpack = (mb == mb0) || (expert_id != pre_expert_id);

      tinygemm_kernel<scalar_t>(
          /*   A            */ A,
          /*   B            */ B,
          /*   C            */ C,
          /*   Btmp         */ B_tmp + tid * B_tmp_size_per_thread + nb_offset * BLOCK_N * IC,
          /*   Ctmp         */ C_tmp + tid * 2 * BLOCK_M * BLOCK_N,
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

  // stage 3: out = intermediate_cache2.sum(dim=1)
  //   from [M, topk, K] to [M, K]
  at::parallel_for(0, M, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      sum_stub(output + m * K, ic2 + m * topk * K, topk, K);
    }
  });
}

#define INSTANTIATE_MOE_FP4_TEMPLATE(TYPE)           \
  template void fused_experts_fp4_kernel_impl<TYPE>( \
      TYPE* __restrict__ output,                     \
      TYPE* __restrict__ ic0,                        \
      TYPE* __restrict__ ic1,                        \
      TYPE* __restrict__ ic2,                        \
      TYPE* __restrict__ A_tmp,                      \
      TYPE* __restrict__ B_tmp,                      \
      float* __restrict__ C_tmp,                     \
      const TYPE* __restrict__ input,                \
      const uint8_t* __restrict__ packed_w1,         \
      const uint8_t* __restrict__ packed_w2,         \
      const float* __restrict__ w1_bias,             \
      const float* __restrict__ w2_bias,             \
      const uint8_t* __restrict__ w1s,               \
      const uint8_t* __restrict__ w2s,               \
      int64_t block_size_K,                          \
      const float* __restrict__ topk_weights,        \
      const int32_t* __restrict__ sorted_ids,        \
      const int32_t* __restrict__ expert_ids,        \
      const int32_t* __restrict__ offsets,           \
      int64_t M,                                     \
      int64_t N,                                     \
      int64_t K,                                     \
      int64_t E,                                     \
      int64_t topk,                                  \
      int64_t num_tokens_post_pad,                   \
      float alpha,                                   \
      float limit,                                   \
      CPUActMethod act_func,                         \
      bool with_bias)

INSTANTIATE_MOE_FP4_TEMPLATE(at::BFloat16);
INSTANTIATE_MOE_FP4_TEMPLATE(at::Half);

template <typename scalar_t>
void fused_experts_fp4_w4a8_int8_kernel_impl(
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ ic1,
    scalar_t* __restrict__ ic2,
    uint8_t* __restrict__ A_tmp,
    uint8_t* __restrict__ Aq_tmp,
    float* __restrict__ As_tmp,
    int8_t* __restrict__ B_tmp,
    int32_t* __restrict__ C_tmp,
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
    bool with_bias) {
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();

  TORCH_CHECK(N % BLOCK_N == 0, "fused_experts_fp4_w4a8_int8_kernel_impl: N must be a multiple of ", BLOCK_N);

  // stage 0: quantize input to uint8, [M, K]
  at::parallel_for(0, M, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      quantize_row_int8<scalar_t>(Aq_tmp + m * K, As_tmp[m], input + m * K, K);
    }
  });

  // stage 1: fused intermediate_cache1 = activation(hidden_states @ w1)
  // Parallel over half of 2N (NB = N / BLOCK_N) to fuse activation and eliminate ic0.
  const int64_t MB = div_up(num_tokens_post_pad, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);
  const int64_t G1 = K >> 5;
  const int64_t packed_K = get_row_size(CPUQuantMethod::MXFP4_W4A8_INT8, K);
  const int64_t stride_e1 = 2 * N * packed_K;
  const int64_t stride_n1 = packed_K;
  const int64_t shift_stride_e1 = 2 * N * G1;
  const int64_t cache_blocks_1 = std::min<int64_t>(MAX_CACHE_BLOCK_SIZE, get_cache_blocks<int8_t>(2 * BLOCK_N * K));
  const int64_t cache_blocks_2 = std::min<int64_t>(2 * MAX_CACHE_BLOCK_SIZE, get_cache_blocks<int8_t>(BLOCK_N * N));
  const int64_t B_tmp_size_per_thread = MAX_CACHE_BLOCK_SIZE * 2 * BLOCK_N * std::max(K, N);

  AT_DISPATCH_BOOL(with_bias, has_bias, [&] {
    parallel_2d(MB, NB, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
      int tid = get_thread_num();
      uint8_t* __restrict__ A = A_tmp + tid * BLOCK_M * K;
      int8_t* __restrict__ B_thread = B_tmp + tid * B_tmp_size_per_thread;
      int32_t* __restrict__ C_thread = C_tmp + tid * 2 * BLOCK_M * BLOCK_N;
      alignas(64) float As[BLOCK_M];
      alignas(64) float C0[BLOCK_M * BLOCK_N];
      alignas(64) float C1[BLOCK_M * BLOCK_N];
      bool is_brgemm_used = false;
      int32_t cached_expert[MAX_CACHE_BLOCK_SIZE];
      int64_t cached_nb[MAX_CACHE_BLOCK_SIZE];
      for (int i = 0; i < MAX_CACHE_BLOCK_SIZE; ++i) {
        cached_expert[i] = -1;
        cached_nb[i] = -1;
      }

      for (int64_t nbb = nb0; nbb < nb1; nbb += cache_blocks_1) {
        for (int64_t mb = mb0; mb < mb1; ++mb) {
          for (int64_t nb = nbb; nb < std::min(nbb + cache_blocks_1, nb1); ++nb) {
            int64_t nb_offset = nb - nbb;
            int64_t nb_upper = nb;
            int64_t nb_lower = nb + NB;
            int64_t n_size = std::min(N - nb * BLOCK_N, BLOCK_N);
            int32_t expert_id = expert_ids[mb];
            int64_t m_size = offsets[mb + 1] - offsets[mb];
            const bool use_brgemm = can_use_brgemm<int8_t>(m_size);
            is_brgemm_used = is_brgemm_used || use_brgemm;

            if (nb_offset == 0) {
              const int32_t* A_ids = sorted_ids + mb * BLOCK_M;
              for (int64_t m = 0; m < m_size; ++m) {
                int32_t index = A_ids[m] / topk;
                copy_stub(A + m * K, Aq_tmp + index * K, K);
                As[m] = As_tmp[index];
              }
            }

            const uint8_t* __restrict__ B0 = packed_w1 + expert_id * stride_e1 + nb_upper * BLOCK_N * stride_n1;
            const uint8_t* __restrict__ B1 = packed_w1 + expert_id * stride_e1 + nb_lower * BLOCK_N * stride_n1;
            const float* __restrict__ Bs0 = w1s + expert_id * 2 * N + nb_upper * BLOCK_N;
            const float* __restrict__ Bs1 = w1s + expert_id * 2 * N + nb_lower * BLOCK_N;
            const uint8_t* __restrict__ Bshift0 = w1_shifts + expert_id * shift_stride_e1 + nb_upper * G1 * BLOCK_N;
            const uint8_t* __restrict__ Bshift1 = w1_shifts + expert_id * shift_stride_e1 + nb_lower * G1 * BLOCK_N;
            const float* __restrict__ B0_bias = has_bias ? w1_bias + expert_id * 2 * N + nb_upper * BLOCK_N : nullptr;
            const float* __restrict__ B1_bias = has_bias ? w1_bias + expert_id * 2 * N + nb_lower * BLOCK_N : nullptr;

            bool do_unpack = false;
            if (use_brgemm) {
              do_unpack = (cached_expert[nb_offset] != expert_id) || (cached_nb[nb_offset] != nb);
              if (do_unpack) {
                cached_expert[nb_offset] = expert_id;
                cached_nb[nb_offset] = nb;
              }
            }

            int8_t* Btmp0 = B_thread + nb_offset * 2 * BLOCK_N * K;
            int8_t* Btmp1 = Btmp0 + BLOCK_N * K;

            tinygemm_kernel_mxfp4_w4a8<float, has_bias>(
                A,
                B0,
                C0,
                Btmp0,
                C_thread,
                As,
                Bs0,
                Bshift0,
                B0_bias,
                m_size,
                n_size,
                K,
                K,
                BLOCK_N,
                use_brgemm,
                do_unpack);
            tinygemm_kernel_mxfp4_w4a8<float, has_bias>(
                A,
                B1,
                C1,
                Btmp1,
                C_thread,
                As,
                Bs1,
                Bshift1,
                B1_bias,
                m_size,
                n_size,
                K,
                K,
                BLOCK_N,
                use_brgemm,
                do_unpack);

            const int64_t offset = offsets[mb];
            if (act_func == CPUActMethod::silu_and_mul) {
              for (int64_t m = 0; m < m_size; ++m) {
                silu_and_mul_stub(ic1 + (offset + m) * N + nb * BLOCK_N, C0 + m * BLOCK_N, C1 + m * BLOCK_N, BLOCK_N);
              }
            } else if (act_func == CPUActMethod::gelu_and_mul) {
              for (int64_t m = 0; m < m_size; ++m) {
                gelu_and_mul_stub(ic1 + (offset + m) * N + nb * BLOCK_N, C0 + m * BLOCK_N, C1 + m * BLOCK_N, BLOCK_N);
              }
            } else if (act_func == CPUActMethod::swiglu) {
              for (int64_t m = 0; m < m_size; ++m) {
                scalar_t* __restrict__ ic1_row = ic1 + (offset + m) * N;
                clamp_sigmoid_and_mul_stub(ic1_row + nb * BLOCK_N / 2, C0 + m * BLOCK_N, BLOCK_N / 2, alpha, limit);
                clamp_sigmoid_and_mul_stub(
                    ic1_row + N / 2 + nb * BLOCK_N / 2, C1 + m * BLOCK_N, BLOCK_N / 2, alpha, limit);
              }
            }
          }
        }
      }

      if (is_brgemm_used) {
        at::native::cpublas::brgemm_release();
      }
    });
  });

  // quantize ic1 to uint8, [M * topk, N]
  at::parallel_for(0, M * topk, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      quantize_row_int8<scalar_t>(Aq_tmp + m * N, As_tmp[m], ic1 + m * N, N);
    }
  });

  // stage 2: intermediate_cache2 = intermediate_cache1 @ w2
  const int64_t OC = K;
  const int64_t IC = N;
  const int64_t MB2 = MB;
  const int64_t NB2 = div_up(OC, BLOCK_N);
  const int64_t G2 = IC >> 5;
  const int64_t packed_IC = get_row_size(CPUQuantMethod::MXFP4_W4A8_INT8, IC);
  const int64_t stride_e2 = OC * packed_IC;
  const int64_t stride_oc = packed_IC;
  const int64_t shift_stride_e2 = OC * G2;

  AT_DISPATCH_BOOL(with_bias, has_bias, [&] {
    parallel_2d(MB2, NB2, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
      int tid = get_thread_num();
      int8_t* __restrict__ B_thread = B_tmp + tid * B_tmp_size_per_thread;
      int32_t* __restrict__ C_thread = C_tmp + tid * 2 * BLOCK_M * BLOCK_N;
      alignas(64) float C[BLOCK_M * BLOCK_N];
      bool is_brgemm_used = false;
      int32_t cached_expert[2 * MAX_CACHE_BLOCK_SIZE];
      int64_t cached_nb[2 * MAX_CACHE_BLOCK_SIZE];
      for (int i = 0; i < 2 * MAX_CACHE_BLOCK_SIZE; ++i) {
        cached_expert[i] = -1;
        cached_nb[i] = -1;
      }

      for (int64_t nbb = nb0; nbb < nb1; nbb += cache_blocks_2) {
        for (int64_t mb = mb0; mb < mb1; ++mb) {
          for (int64_t nb = nbb; nb < std::min(nbb + cache_blocks_2, nb1); ++nb) {
            int64_t nb_offset = nb - nbb;
            int64_t m_size = offsets[mb + 1] - offsets[mb];
            int64_t n_size = std::min(OC - nb * BLOCK_N, BLOCK_N);
            const bool use_brgemm = can_use_brgemm<int8_t>(m_size);
            is_brgemm_used = is_brgemm_used || use_brgemm;

            const uint8_t* __restrict__ A = Aq_tmp + offsets[mb] * IC;
            const float* __restrict__ As = As_tmp + offsets[mb];
            const int32_t* A_ids = sorted_ids + mb * BLOCK_M;

            int32_t expert_id = expert_ids[mb];
            const uint8_t* __restrict__ B = packed_w2 + expert_id * stride_e2 + nb * BLOCK_N * stride_oc;
            const float* __restrict__ Bs = w2s + expert_id * OC + nb * BLOCK_N;
            const uint8_t* __restrict__ Bshift = w2_shifts + expert_id * shift_stride_e2 + nb * G2 * BLOCK_N;
            const float* __restrict__ B_bias = has_bias ? w2_bias + expert_id * OC + nb * BLOCK_N : nullptr;

            bool do_unpack = false;
            if (use_brgemm) {
              do_unpack = (cached_expert[nb_offset] != expert_id) || (cached_nb[nb_offset] != nb);
              if (do_unpack) {
                cached_expert[nb_offset] = expert_id;
                cached_nb[nb_offset] = nb;
              }
            }

            tinygemm_kernel_mxfp4_w4a8<float, has_bias>(
                A,
                B,
                C,
                B_thread + nb_offset * BLOCK_N * IC,
                C_thread,
                As,
                Bs,
                Bshift,
                B_bias,
                m_size,
                n_size,
                IC,
                IC,
                BLOCK_N,
                use_brgemm,
                do_unpack);

            for (int64_t m = 0; m < m_size; ++m) {
              int32_t index = A_ids[m];
              float weight = topk_weights[index];
              copy_mul_stub(ic2 + index * K + nb * BLOCK_N, C + m * BLOCK_N, weight, n_size);
            }
          }
        }
      }

      if (is_brgemm_used) {
        at::native::cpublas::brgemm_release();
      }
    });
  });

  // stage 3: out = intermediate_cache2.sum(dim=1)
  at::parallel_for(0, M, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      sum_stub(output + m * K, ic2 + m * topk * K, topk, K);
    }
  });
}

#define INSTANTIATE_MOE_FP4_W4A8_INT8_TEMPLATE(TYPE)           \
  template void fused_experts_fp4_w4a8_int8_kernel_impl<TYPE>( \
      TYPE* __restrict__ output,                               \
      TYPE* __restrict__ ic1,                                  \
      TYPE* __restrict__ ic2,                                  \
      uint8_t* __restrict__ A_tmp,                             \
      uint8_t* __restrict__ Aq_tmp,                            \
      float* __restrict__ As_tmp,                              \
      int8_t* __restrict__ B_tmp,                              \
      int32_t* __restrict__ C_tmp,                             \
      const TYPE* __restrict__ input,                          \
      const uint8_t* __restrict__ packed_w1,                   \
      const uint8_t* __restrict__ packed_w2,                   \
      const float* __restrict__ w1_bias,                       \
      const float* __restrict__ w2_bias,                       \
      const float* __restrict__ w1s,                           \
      const float* __restrict__ w2s,                           \
      const uint8_t* __restrict__ w1_shifts,                   \
      const uint8_t* __restrict__ w2_shifts,                   \
      const float* __restrict__ topk_weights,                  \
      const int32_t* __restrict__ sorted_ids,                  \
      const int32_t* __restrict__ expert_ids,                  \
      const int32_t* __restrict__ offsets,                     \
      int64_t M,                                               \
      int64_t N,                                               \
      int64_t K,                                               \
      int64_t E,                                               \
      int64_t topk,                                            \
      int64_t num_tokens_post_pad,                             \
      float alpha,                                             \
      float limit,                                             \
      CPUActMethod act_func,                                   \
      bool with_bias)

INSTANTIATE_MOE_FP4_W4A8_INT8_TEMPLATE(at::BFloat16);
INSTANTIATE_MOE_FP4_W4A8_INT8_TEMPLATE(at::Half);
