#include "moe.h"

#include "common.h"
#include "gemm.h"
#include "moe_align.h"
#include "workspace.h"

std::tuple<at::Tensor, at::Tensor> per_token_quant_fp8_cpu(at::Tensor& input);

namespace {

// [NOTE]: Fused MoE kernel with AMX
//
//   The functionality is identical to triton kernel, excepts:
//     * fuse silu_and_mul with gemm1, therefore this kernel
//       allocates 2 intermediate_caches instead of 3
//     * add `offsets` in `moe_align_block_size` which keeps track
//       of starting offset for each M block. this is for keeping
//       output of silu_and_mul in sorted order, thus load_A for
//       the 2nd gemm would be contiguous, therefore we can directly
//       load A from intermediate_cache1.
//
//  TODO:
//     1. tune BLOCK_M and BLOCK_N (BLOCK_N * K fit L2)
//     2. add prefetch for load A which is indexed access
//     3. abstract at::native::cpublas::brgemm with WoQ gemm (M = 1 & M != 1)
//

template <typename scalar_t, int BLOCK_M, int BLOCK_N>
struct tinygemm_kernel_nn2 {
  static inline void apply(
      const scalar_t* __restrict__ A,
      const scalar_t* __restrict__ B0,
      const scalar_t* __restrict__ B1,
      scalar_t* __restrict__ C,
      int64_t K,
      int64_t lda,
      int64_t ldb,
      int64_t ldc) {
    TORCH_CHECK(false, "tinygemm_kernel_nn: scalar path not implemented!");
  }
};

#if defined(CPU_CAPABILITY_AVX512)
template <int BLOCK_M, int BLOCK_N>
struct tinygemm_kernel_nn2<at::BFloat16, BLOCK_M, BLOCK_N> {
  static inline void apply(
      const at::BFloat16* __restrict__ A,
      const at::BFloat16* __restrict__ B0,
      const at::BFloat16* __restrict__ B1,
      at::BFloat16* __restrict__ C,
      int64_t K,
      int64_t lda,
      int64_t ldb,
      int64_t ldc) {
    constexpr int ROWS = BLOCK_M;
    constexpr int COLS = BLOCK_N / 16;

    static_assert(COLS % 2 == 0);

    // prefetch distance
    constexpr int PREFETCH_SIZE_K = 0;

    __m512bh va;
    __m512bh vb0[COLS];
    __m512bh vb1[COLS];
    __m512 vc0[ROWS * COLS];
    __m512 vc1[ROWS * COLS];

    auto loadc = [&](auto i) {
      vc0[i] = _mm512_set1_ps(0.f);
      vc1[i] = _mm512_set1_ps(0.f);
    };
    Unroll<ROWS * COLS>{}(loadc);

    const int64_t K2 = K >> 1;
    const int64_t lda2 = lda >> 1;
    const int64_t ldb2 = ldb;  // ldb * 2 >> 1;
    const float* a_ptr = reinterpret_cast<const float*>(A);
    const float* b0_ptr = reinterpret_cast<const float*>(B0);
    const float* b1_ptr = reinterpret_cast<const float*>(B1);

    auto compute = [&](auto i, int64_t k) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;

      if constexpr (col == 0) {
        va = (__m512bh)(_mm512_set1_ps(a_ptr[row * lda2 + k]));
      }
      if constexpr (row == 0) {
        vb0[col] = (__m512bh)(_mm512_loadu_si512(b0_ptr + k * ldb2 + col * 16));
        vb1[col] = (__m512bh)(_mm512_loadu_si512(b1_ptr + k * ldb2 + col * 16));
        if constexpr (PREFETCH_SIZE_K > 0) {
          _mm_prefetch(b0_ptr + (k + PREFETCH_SIZE_K) * ldb2 + col * 16, _MM_HINT_T0);
          _mm_prefetch(b1_ptr + (k + PREFETCH_SIZE_K) * ldb2 + col * 16, _MM_HINT_T0);
        }
      }
      vc0[i] = _mm512_dpbf16_ps(vc0[i], va, vb0[col]);
      vc1[i] = _mm512_dpbf16_ps(vc1[i], va, vb1[col]);
    };
    for (int64_t k = 0; k < K2; ++k) {
      Unroll<ROWS * COLS>{}(compute, k);
    }

    auto storec = [&](auto i) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;
      // for COLS = 2, 4 use 512bit store
      if constexpr (col % 2 == 0) {
        __m512 x0 = vc0[row * COLS + col + 0];
        __m512 x1 = vc0[row * COLS + col + 1];
        __m512 y0 = vc1[row * COLS + col + 0];
        __m512 y1 = vc1[row * COLS + col + 1];
        x0 = _mm512_mul_ps(_mm512_rcp14_silu_ps(x0), y0);
        x1 = _mm512_mul_ps(_mm512_rcp14_silu_ps(x1), y1);

        _mm512_storeu_si512(
            reinterpret_cast<__m512i*>((C + row * ldc + col * 16)),
            (__m512i)(_mm512_cvtne2ps_pbh(__m512(x1), __m512(x0))));
      }
    };
    Unroll<ROWS * COLS>{}(storec);
  }
};
#endif

#define LAUNCH_TINYGEMM_KERNEL_NN(MB_SIZE, NB_SIZE)       \
  tinygemm_kernel_nn2<scalar_t, MB_SIZE, NB_SIZE>::apply( \
      A + mb_start * lda, B0 + nb_start * 2, B1 + nb_start * 2, C + mb_start * ldc + nb_start, K, lda, ldb, ldc);

template <typename scalar_t>
void tinygemm_kernel(
    const scalar_t* __restrict__ A,
    const scalar_t* __restrict__ B0,
    const scalar_t* __restrict__ B1,
    scalar_t* __restrict__ C,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t lda,
    int64_t ldb,
    int64_t ldc) {
  // pattern: 1-(2+2)-(8+8)
  constexpr int64_t BLOCK_M = 4;
  constexpr int64_t BLOCK_N = 32;
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);
  for (int mb = 0; mb < MB; ++mb) {
    int64_t mb_start = mb * BLOCK_M;
    int64_t mb_size = std::min(BLOCK_M, M - mb_start);
    for (int64_t nb = 0; nb < NB; ++nb) {
      int64_t nb_start = nb * BLOCK_N;
      int64_t nb_size = std::min(BLOCK_N, N - nb_start);

      switch (mb_size << 4 | nb_size >> 4) {
        // mb_size = 1
        case 0x12:
          LAUNCH_TINYGEMM_KERNEL_NN(1, 32);
          break;
        // mb_size = 2
        case 0x22:
          LAUNCH_TINYGEMM_KERNEL_NN(2, 32);
          break;
        // mb_size = 3
        case 0x32:
          LAUNCH_TINYGEMM_KERNEL_NN(3, 32);
          break;
        // mb_size = 4
        case 0x42:
          LAUNCH_TINYGEMM_KERNEL_NN(4, 32);
          break;
        default:
          TORCH_CHECK(false, "Unexpected block size, ", mb_size, "x", "nb_size");
      }
    }
  }
}

template <typename scalar_t, int BLOCK_M, int BLOCK_N>
struct tinygemm_kernel_nn {
  static inline void apply(
      const scalar_t* __restrict__ A,
      const scalar_t* __restrict__ B,
      float* __restrict__ C,
      int64_t K,
      int64_t lda,
      int64_t ldb,
      int64_t ldc) {
    TORCH_CHECK(false, "tinygemm_kernel_nn: scalar path not implemented!");
  }
};

#if defined(CPU_CAPABILITY_AVX512)
template <int BLOCK_M, int BLOCK_N>
struct tinygemm_kernel_nn<at::BFloat16, BLOCK_M, BLOCK_N> {
  static inline void apply(
      const at::BFloat16* __restrict__ A,
      const at::BFloat16* __restrict__ B,
      float* __restrict__ C,
      int64_t K,
      int64_t lda,
      int64_t ldb,
      int64_t ldc) {
    constexpr int ROWS = BLOCK_M;
    constexpr int COLS = BLOCK_N / 16;

    static_assert(COLS % 2 == 0);

    // prefetch distance
    constexpr int PREFETCH_SIZE_K = 0;

    __m512bh va;
    __m512bh vb[COLS];
    __m512 vc[ROWS * COLS];

    auto loadc = [&](auto i) { vc[i] = _mm512_set1_ps(0.f); };
    Unroll<ROWS * COLS>{}(loadc);

    const int64_t K2 = K >> 1;
    const int64_t lda2 = lda >> 1;
    const int64_t ldb2 = ldb;  // ldb * 2 >> 1;
    const float* a_ptr = reinterpret_cast<const float*>(A);
    const float* b_ptr = reinterpret_cast<const float*>(B);

    auto compute = [&](auto i, int64_t k) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;

      if constexpr (col == 0) {
        va = (__m512bh)(_mm512_set1_ps(a_ptr[row * lda2 + k]));
      }
      if constexpr (row == 0) {
        vb[col] = (__m512bh)(_mm512_loadu_si512(b_ptr + k * ldb2 + col * 16));
        if constexpr (PREFETCH_SIZE_K > 0) {
          _mm_prefetch(b_ptr + (k + PREFETCH_SIZE_K) * ldb2 + col * 16, _MM_HINT_T0);
        }
      }
      vc[i] = _mm512_dpbf16_ps(vc[i], va, vb[col]);
    };
    for (int64_t k = 0; k < K2; ++k) {
      Unroll<ROWS * COLS>{}(compute, k);
    }

    auto storec = [&](auto i) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;
      _mm512_storeu_ps(reinterpret_cast<__m512*>(C + row * ldc + col * 16), vc[i]);
    };
    Unroll<ROWS * COLS>{}(storec);
  }
};
#endif

#define LAUNCH_TINYGEMM_KERNEL_NN2(MB_SIZE, NB_SIZE)     \
  tinygemm_kernel_nn<scalar_t, MB_SIZE, NB_SIZE>::apply( \
      A + mb_start * lda, B + nb_start * 2, C + mb_start * ldc + nb_start, K, lda, ldb, ldc);

template <typename scalar_t>
void tinygemm_kernel(
    const scalar_t* __restrict__ A,
    const scalar_t* __restrict__ B,
    float* __restrict__ C,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t lda,
    int64_t ldb,
    int64_t ldc) {
  // pattern: 1-2-8
  constexpr int64_t BLOCK_M = 4;
  constexpr int64_t BLOCK_N = 32;
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);
  for (int mb = 0; mb < MB; ++mb) {
    int64_t mb_start = mb * BLOCK_M;
    int64_t mb_size = std::min(BLOCK_M, M - mb_start);
    for (int64_t nb = 0; nb < NB; ++nb) {
      int64_t nb_start = nb * BLOCK_N;
      int64_t nb_size = std::min(BLOCK_N, N - nb_start);

      switch (mb_size << 4 | nb_size >> 4) {
        // mb_size = 1
        case 0x12:
          LAUNCH_TINYGEMM_KERNEL_NN2(1, 32);
          break;
        // mb_size = 2
        case 0x22:
          LAUNCH_TINYGEMM_KERNEL_NN2(2, 32);
          break;
        // mb_size = 3
        case 0x32:
          LAUNCH_TINYGEMM_KERNEL_NN2(3, 32);
          break;
        // mb_size = 4
        case 0x42:
          LAUNCH_TINYGEMM_KERNEL_NN2(4, 32);
          break;
        default:
          TORCH_CHECK(false, "Unexpected block size, ", mb_size, "x", "nb_size");
      }
    }
  }
}

template <typename scalar_t>
void fused_experts_kernel_impl(
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ ic1,
    scalar_t* __restrict__ ic2,
    scalar_t* __restrict__ A_tmp,
    const scalar_t* __restrict__ input,
    const scalar_t* __restrict__ packed_w1,
    const scalar_t* __restrict__ packed_w2,
    const float* __restrict__ w1_bias,
    const float* __restrict__ w2_bias,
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
  // handle 2 tiles per block
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();

  // stage 1: intermediate_cache1 = activation(hidden_states @ w1)
  const int64_t MB = div_up(num_tokens_post_pad, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);

  TORCH_CHECK(N % BLOCK_N == 0, "Fixme when N is not multiples of ", BLOCK_N);

  const bool is_relu2 = act_func == CPUActMethod::relu2;
  const int64_t stride_e = (is_relu2 ? N : 2 * N) * K;
  const int64_t stride_n = K;

  int64_t avg_M = std::max(int64_t(1), M * topk / E);
  const bool use_brgemm = can_use_brgemm<scalar_t>(avg_M);

  // here we only parallel on half of 2N to fuse silu_and_mul with gemm
  parallel_2d(MB, NB, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
    // get local pointers
    int tid = get_thread_num();
    scalar_t* __restrict__ A = A_tmp + tid * BLOCK_M * K;
    alignas(64) float C0[BLOCK_M * BLOCK_N];
    alignas(64) float C1[BLOCK_M * BLOCK_N];

    loop_2d<scalar_t>(
        mb0, mb1, nb0, nb1, BLOCK_N * K * (is_relu2 ? 1 : 2), [&](int64_t mb, int64_t nb, int64_t nb_offset) {
          // nb_upper from top half and nb_lower from bottom half
          int64_t nb_upper = nb, nb_lower = nb + NB;
          int64_t n_size = std::min(N - nb * BLOCK_N, BLOCK_N);

          // B shape [K, n_size] in vnni format
          int32_t expert_id = expert_ids[mb];
          const scalar_t* __restrict__ B0 = packed_w1 + expert_id * stride_e + nb_upper * BLOCK_N * stride_n;
          const scalar_t* __restrict__ B1 =
              is_relu2 ? nullptr : (packed_w1 + expert_id * stride_e + nb_lower * BLOCK_N * stride_n);
          const float* __restrict__ B0_bias =
              with_bias ? (w1_bias + expert_id * (is_relu2 ? N : 2 * N) + nb_upper * BLOCK_N) : nullptr;
          const float* __restrict__ B1_bias =
              (with_bias && !is_relu2) ? (w1_bias + expert_id * 2 * N + nb_lower * BLOCK_N) : nullptr;

          int64_t m_size = offsets[mb + 1] - offsets[mb];

          if (nb_offset == 0) {
            // 1.a load A
            const int32_t* A_ids = sorted_ids + mb * BLOCK_M;
            for (int64_t m = 0; m < m_size; ++m) {
              int32_t index = A_ids[m] / topk;
              copy_stub(A + m * K, input + index * K, K);
            }
          }

          const bool use_fused_tinygemm = !use_brgemm && act_func == CPUActMethod::silu_and_mul && !with_bias;
          if (use_brgemm) {
            // 1.b gemm: C0 = A @ B0
            at::native::cpublas::brgemm(
                /* M     */ m_size,
                /* N     */ n_size,
                /* K     */ K,
                /* lda   */ K,
                /* ldb   */ n_size,
                /* ldc   */ BLOCK_N,
                /* add_C */ false,
                /* A     */ A,
                /* B     */ B0,
                /* C     */ C0);

            if (!is_relu2) {
              // 1.c gemm: C1 = A @ B1
              at::native::cpublas::brgemm(
                  /* M     */ m_size,
                  /* N     */ n_size,
                  /* K     */ K,
                  /* lda   */ K,
                  /* ldb   */ n_size,
                  /* ldc   */ BLOCK_N,
                  /* add_C */ false,
                  /* A     */ A,
                  /* B     */ B1,
                  /* C     */ C1);
            }

          } else if (!use_fused_tinygemm) {
            tinygemm_kernel(
                /* A     */ A,
                /* B     */ B0,
                /* C     */ C0,
                /* M     */ m_size,
                /* N     */ n_size,
                /* K     */ K,
                /* lda   */ K,
                /* ldb   */ n_size,
                /* ldc   */ BLOCK_N);
            if (!is_relu2) {
              tinygemm_kernel(
                  /* A     */ A,
                  /* B     */ B1,
                  /* C     */ C1,
                  /* M     */ m_size,
                  /* N     */ n_size,
                  /* K     */ K,
                  /* lda   */ K,
                  /* ldb   */ n_size,
                  /* ldc   */ BLOCK_N);
            }
          } else {
            // fused 1.bcd: silu_and_mul(A @ B0, A @ B1)
            tinygemm_kernel(
                /* A     */ A,
                /* B0    */ B0,
                /* B1    */ B1,
                /* C     */ ic1 + offsets[mb] * N + nb * BLOCK_N,
                /* M     */ m_size,
                /* N     */ n_size,
                /* K     */ K,
                /* lda   */ K,
                /* ldb   */ n_size,
                /* ldc   */ N);
          }
          if (!use_fused_tinygemm) {
            if (with_bias) {
              for (int64_t m = 0; m < m_size; ++m) {
                add_bias_stub(C0 + m * BLOCK_N, B0_bias, n_size);
                if (!is_relu2) {
                  add_bias_stub(C1 + m * BLOCK_N, B1_bias, n_size);
                }
              }
            }
            if (is_relu2) {
              for (int64_t m = 0; m < m_size; ++m) {
                relu2_stub(ic1 + (offsets[mb] + m) * N + nb * BLOCK_N, C0 + m * BLOCK_N, n_size);
              }
            } else {
              apply_moe_activation_tile(ic1 + offsets[mb] * N, C0, C1, m_size, N, nb, BLOCK_N, act_func, alpha, limit);
            }
          }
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
  const int64_t stride_e2 = OC * IC;
  const int64_t stride_oc = IC;

  // parallel on [MB2, NB2]
  parallel_2d(MB2, NB2, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
    alignas(64) float C[BLOCK_M * BLOCK_N];

    loop_2d<scalar_t>(mb0, mb1, nb0, nb1, BLOCK_N * IC, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
      int64_t m_size = offsets[mb + 1] - offsets[mb];
      int64_t n_size = std::min(OC - nb * BLOCK_N, BLOCK_N);

      // A ptr from ic1 of [M * topk, N] in sorted order
      // so as to avoid copy A to tmp buffer again
      const scalar_t* __restrict__ A = ic1 + offsets[mb] * N;
      const int32_t* A_ids = sorted_ids + mb * BLOCK_M;

      // B shape [IC, n_size] in vnni format
      int32_t expert_id = expert_ids[mb];
      const scalar_t* __restrict__ B = packed_w2 + expert_id * stride_e2 + nb * BLOCK_N * stride_oc;
      const float* __restrict__ B_bias = w2_bias + expert_id * OC + nb * BLOCK_N;

      // 2.a gemm: C = A @ B
      if (use_brgemm) {
        at::native::cpublas::brgemm(
            /* M     */ m_size,
            /* N     */ n_size,
            /* K     */ IC,
            /* lda   */ IC,
            /* ldb   */ n_size,
            /* ldc   */ BLOCK_N,
            /* add_C */ false,
            /* A     */ A,
            /* B     */ B,
            /* C     */ C);
      } else {
        tinygemm_kernel(
            /* A     */ A,
            /* B     */ B,
            /* C     */ C,
            /* M     */ m_size,
            /* N     */ n_size,
            /* K     */ IC,
            /* lda   */ IC,
            /* ldb   */ n_size,
            /* ldc   */ BLOCK_N);
      }

      if (with_bias) {
        for (int64_t m = 0; m < m_size; ++m) {
          add_bias_stub(C + m * BLOCK_N, B_bias, n_size);
        }
      }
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

template <typename scalar_t>
void shared_expert_kernel_impl(
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ ic1,
    scalar_t* __restrict__ input,
    const scalar_t* __restrict__ packed_w1,
    const scalar_t* __restrict__ packed_w2,
    const scalar_t* __restrict__ fused_experts_out,
    float routed_scaling_factor,
    int64_t M,
    int64_t N,
    int64_t K,
    bool has_limit,
    float limit) {
  // handle 2 tiles per block
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();

  // stage 1: intermediate_cache1 = silu(hidden_states @ w1)
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);

  TORCH_CHECK(N % BLOCK_N == 0, "Fixme when N is not multiples of ", BLOCK_N);
  const int64_t stride_n = K;

  const bool use_brgemm = can_use_brgemm<scalar_t>(M);

  const bool apply_scaling_factor = fused_experts_out != nullptr;

  // here we only parallel on half of 2N to fuse silu_and_mul with gemm
  parallel_2d(MB, NB, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
    alignas(64) float C0[BLOCK_M * BLOCK_N];
    alignas(64) float C1[BLOCK_M * BLOCK_N];

    loop_2d<scalar_t>(mb0, mb1, nb0, nb1, BLOCK_N * K * 2, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
      // nb_upper from top half and nb_lower from bottom half
      int64_t nb_upper = nb, nb_lower = nb + NB;
      int64_t n_size = std::min(N - nb * BLOCK_N, BLOCK_N);
      int64_t m_size = std::min(M - mb * BLOCK_M, BLOCK_M);

      // A shape [m_size, K]
      const scalar_t* A = input + mb * BLOCK_M * K;

      // B shape [K, n_size] in vnni format
      const scalar_t* __restrict__ B0 = packed_w1 + nb_upper * BLOCK_N * stride_n;
      const scalar_t* __restrict__ B1 = packed_w1 + nb_lower * BLOCK_N * stride_n;

      if (use_brgemm) {
        // 1.b gemm: C0 = A @ B0
        at::native::cpublas::brgemm(
            /* M     */ m_size,
            /* N     */ n_size,
            /* K     */ K,
            /* lda   */ K,
            /* ldb   */ n_size,
            /* ldc   */ BLOCK_N,
            /* add_C */ false,
            /* A     */ A,
            /* B     */ B0,
            /* C     */ C0);

        // 1.c gemm: C1 = A @ B1
        at::native::cpublas::brgemm(
            /* M     */ m_size,
            /* N     */ n_size,
            /* K     */ K,
            /* lda   */ K,
            /* ldb   */ n_size,
            /* ldc   */ BLOCK_N,
            /* add_C */ false,
            /* A     */ A,
            /* B     */ B1,
            /* C     */ C1);

        // 1.d silu and mul
        if (has_limit) {
          for (int64_t m = 0; m < m_size; ++m) {
            silu_and_mul_clamp_stub(
                ic1 + (mb * BLOCK_M + m) * N + nb * BLOCK_N, C0 + m * BLOCK_N, C1 + m * BLOCK_N, BLOCK_N, limit);
          }
        } else {
          for (int64_t m = 0; m < m_size; ++m) {
            silu_and_mul_stub(ic1 + (mb * BLOCK_M + m) * N + nb * BLOCK_N, C0 + m * BLOCK_N, C1 + m * BLOCK_N, BLOCK_N);
          }
        }
      } else if (has_limit) {
        tinygemm_kernel(
            /* A     */ A,
            /* B     */ B0,
            /* C     */ C0,
            /* M     */ m_size,
            /* N     */ n_size,
            /* K     */ K,
            /* lda   */ K,
            /* ldb   */ n_size,
            /* ldc   */ BLOCK_N);
        tinygemm_kernel(
            /* A     */ A,
            /* B     */ B1,
            /* C     */ C1,
            /* M     */ m_size,
            /* N     */ n_size,
            /* K     */ K,
            /* lda   */ K,
            /* ldb   */ n_size,
            /* ldc   */ BLOCK_N);
        for (int64_t m = 0; m < m_size; ++m) {
          silu_and_mul_clamp_stub(
              ic1 + (mb * BLOCK_M + m) * N + nb * BLOCK_N, C0 + m * BLOCK_N, C1 + m * BLOCK_N, BLOCK_N, limit);
        }
      } else {
        // fused 1.bcd: silu_and_mul(A @ B0, A @ B1)
        tinygemm_kernel(
            /* A     */ A,
            /* B0    */ B0,
            /* B1    */ B1,
            /* C     */ ic1 + mb * BLOCK_M * N + nb * BLOCK_N,
            /* M     */ m_size,
            /* N     */ n_size,
            /* K     */ K,
            /* lda   */ K,
            /* ldb   */ n_size,
            /* ldc   */ N);
      }
    });

    if (use_brgemm) {
      at::native::cpublas::brgemm_release();
    }
  });

  // stage 2: output = intermediate_cache1 @ w2
  //   w2 : [K, N] as [OC, IC]
  const int64_t OC = K;  // rename K as OC
  const int64_t IC = N;  // rename N as IC
  const int64_t MB2 = MB;
  const int64_t NB2 = div_up(OC, BLOCK_N);
  const int64_t stride_oc = IC;

  // parallel on [MB2, NB2]
  parallel_2d(MB2, NB2, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
    alignas(64) float C[BLOCK_M * BLOCK_N];

    loop_2d<scalar_t>(mb0, mb1, nb0, nb1, BLOCK_N * IC, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
      int64_t m_size = std::min(M - mb * BLOCK_M, BLOCK_M);
      int64_t n_size = std::min(OC - nb * BLOCK_N, BLOCK_N);

      // A shape [m_size, IC]
      const scalar_t* __restrict__ A = ic1 + mb * BLOCK_M * N;

      // B shape [IC, n_size] in vnni format
      const scalar_t* __restrict__ B = packed_w2 + nb * BLOCK_N * stride_oc;

      // 2.a gemm: C = A @ B
      if (use_brgemm) {
        at::native::cpublas::brgemm(
            /* M     */ m_size,
            /* N     */ n_size,
            /* K     */ IC,
            /* lda   */ IC,
            /* ldb   */ n_size,
            /* ldc   */ BLOCK_N,
            /* add_C */ false,
            /* A     */ A,
            /* B     */ B,
            /* C     */ C);
      } else {
        tinygemm_kernel(
            /* A     */ A,
            /* B     */ B,
            /* C     */ C,
            /* M     */ m_size,
            /* N     */ n_size,
            /* K     */ IC,
            /* lda   */ IC,
            /* ldb   */ n_size,
            /* ldc   */ BLOCK_N);
      }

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

int64_t btmp_size_per_thread(CPUQuantMethod quant, int64_t N, int64_t K) {
  switch (quant) {
    case CPUQuantMethod::FP8:
      return moe_btmp_elems_per_thread<at::Float8_e4m3fn>(N, K) * static_cast<int64_t>(sizeof(uint16_t));
    case CPUQuantMethod::MXFP4_W4A16:
      return moe_btmp_elems_per_thread<uint8_t>(N, K) * static_cast<int64_t>(sizeof(uint16_t));
    case CPUQuantMethod::MXFP4_W4A8_INT8:
    case CPUQuantMethod::INT4_W4A8:
      return moe_btmp_elems_per_thread<int8_t>(N, K);
    default:
      return 0;
  }
}

struct MoeScratch {
  void* B_tmp = nullptr;
  void* A_tmp = nullptr;
  int32_t* align = nullptr;
  void* ic1 = nullptr;
  void* ic2 = nullptr;
  uint8_t* Aq_tmp = nullptr;
  float* As_tmp = nullptr;
  int32_t* Azp_tmp = nullptr;
  void* ic0 = nullptr;
  float* fp8_gemm_tmp = nullptr;
};

MoeScratch alloc_moe_scratch(
    cpu::Workspace& ws,
    CPUQuantMethod quant,
    bool fp8_w8a8,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t topk,
    int num_threads,
    int64_t align_elems) {
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();

  // M-invariant per-thread scratch first so thread slice addresses stay fixed across dynamic M.
  const int64_t b_bytes = fp8_w8a8 ? 0 : num_threads * btmp_size_per_thread(quant, N, K);
  const size_t off_B = b_bytes > 0 ? ws.reserve_bytes(static_cast<size_t>(b_bytes)) : 0;
  const size_t off_A =
      ws.reserve_bytes(static_cast<size_t>(num_threads * BLOCK_M * K * (fp8_w8a8 ? 1 : get_act_elem_size(quant))));
  const size_t off_fp8_gemm = fp8_w8a8 ? ws.reserve<float>(num_threads * 4 * BLOCK_M * BLOCK_N) : 0;
  const size_t off_fp8_silu = fp8_w8a8 ? ws.reserve<uint16_t>(num_threads * N) : 0;

  // M-dependent scratch second.
  const bool need_act_quant = quant == CPUQuantMethod::INT8_W8A8 || quant == CPUQuantMethod::MXFP4_W4A8_INT8 ||
                              quant == CPUQuantMethod::INT4_W4A8 || fp8_w8a8;
  const bool need_act_zp = quant == CPUQuantMethod::MXFP4_W4A8_INT8 || quant == CPUQuantMethod::INT4_W4A8;
  const int64_t act_groups_k =
      quant == CPUQuantMethod::INT4_W4A8 ? int4_w4a8_num_k_blocks(K) : mxfp4_w4a8_num_act_groups(K);
  const int64_t act_groups_n =
      quant == CPUQuantMethod::INT4_W4A8 ? int4_w4a8_num_k_blocks(N) : mxfp4_w4a8_num_act_groups(N);
  const int64_t act_scale_elems = need_act_zp ? std::max(M * act_groups_k, M * topk * act_groups_n) : M * topk;

  const size_t off_align = ws.reserve<int32_t>(align_elems);
  const size_t off_ic1 = fp8_w8a8 ? off_fp8_silu : ws.reserve<uint16_t>(M * topk * N);
  const size_t off_ic2 = ws.reserve<uint16_t>(M * topk * K);
  const size_t off_ic0 = fp8_w8a8 ? ws.reserve<uint16_t>(M * topk * 2 * N) : 0;
  const size_t off_Aq = need_act_quant ? ws.reserve<uint8_t>(std::max(M * K, M * topk * N)) : 0;
  const size_t off_As = need_act_quant ? ws.reserve<float>(act_scale_elems) : 0;
  const size_t off_Azp = need_act_zp ? ws.reserve<int32_t>(act_scale_elems) : 0;

  ws.allocate();

  return {
      b_bytes > 0 ? ws.ptr<void>(off_B) : nullptr,
      ws.ptr<void>(off_A),
      ws.ptr<int32_t>(off_align),
      ws.ptr<void>(off_ic1),
      ws.ptr<void>(off_ic2),
      need_act_quant ? ws.ptr<uint8_t>(off_Aq) : nullptr,
      need_act_quant ? ws.ptr<float>(off_As) : nullptr,
      need_act_zp ? ws.ptr<int32_t>(off_Azp) : nullptr,
      fp8_w8a8 ? ws.ptr<void>(off_ic0) : nullptr,
      fp8_w8a8 ? ws.ptr<float>(off_fp8_gemm) : nullptr,
  };
}

}  // anonymous namespace

// common checks
template <CPUQuantMethod quant>
static inline void check_moe_scales(
    const std::optional<at::Tensor>& w1_scale,
    const std::optional<at::Tensor>& w2_scale,
    const std::optional<std::vector<int64_t>> block_size) {
  if constexpr (quant == CPUQuantMethod::INT8_W8A8) {
    TORCH_CHECK(w1_scale.has_value(), "missing w1_scale for int8 w8a8.");
    TORCH_CHECK(w2_scale.has_value(), "missing w2_scale for int8 w8a8.");
  } else if constexpr (quant == CPUQuantMethod::FP8) {
    TORCH_CHECK(w1_scale.has_value(), "missing w1_scale for fp8.");
    TORCH_CHECK(w2_scale.has_value(), "missing w2_scale for fp8.");
    TORCH_CHECK(block_size.has_value(), "missing block_size for fp8.");
    TORCH_CHECK(block_size.value().size() == 2, "expect block_size.size() to be 2.");
  } else if constexpr (quant == CPUQuantMethod::MXFP4_W4A16) {
    TORCH_CHECK(w1_scale.has_value(), "missing w1_scale for mxfp4.");
    TORCH_CHECK(w2_scale.has_value(), "missing w2_scale for mxfp4.");
    TORCH_CHECK(w1_scale.value().scalar_type() == at::kByte, "expect w1_scale to be uint8.");
    TORCH_CHECK(w2_scale.value().scalar_type() == at::kByte, "expect w2_scale to be uint8.");
  } else if constexpr (quant == CPUQuantMethod::MXFP4_W4A8_INT8) {
    TORCH_CHECK(w1_scale.has_value(), "missing w1_scale for mxfp4 w4a8 int8.");
    TORCH_CHECK(w2_scale.has_value(), "missing w2_scale for mxfp4 w4a8 int8.");
    TORCH_CHECK(w1_scale.value().scalar_type() == at::kFloat, "expect w1_scale to be float32.");
    TORCH_CHECK(w2_scale.value().scalar_type() == at::kFloat, "expect w2_scale to be float32.");
  }
}

static inline void check_moe_scales(
    int64_t moe_comp_method,
    const std::optional<at::Tensor>& w1_scale,
    const std::optional<at::Tensor>& w2_scale,
    const std::optional<std::vector<int64_t>> block_size) {
  if (moe_comp_method == CPUQuantMethod::INT8_W8A8) {
    check_moe_scales<CPUQuantMethod::INT8_W8A8>(w1_scale, w2_scale, block_size);
  } else if (moe_comp_method == CPUQuantMethod::FP8) {
    check_moe_scales<CPUQuantMethod::FP8>(w1_scale, w2_scale, block_size);
  } else if (moe_comp_method == CPUQuantMethod::MXFP4_W4A16) {
    check_moe_scales<CPUQuantMethod::MXFP4_W4A16>(w1_scale, w2_scale, block_size);
  } else if (moe_comp_method == CPUQuantMethod::MXFP4_W4A8_INT8) {
    check_moe_scales<CPUQuantMethod::MXFP4_W4A8_INT8>(w1_scale, w2_scale, block_size);
  }
}

// block_size_N == 1 selects the per-channel scale layout: one scale value per
// output row, constant across the whole reduction dim, so block_size_K is not
// meaningful (the reduction dim differs between w1 [K] and w2 [N]) and is
// ignored; w1s/w2s are simply expected to have a trailing dim of 1.
#define CHECK_MOE_SCALES_FP8(DIM0, DIM1)                                            \
  auto w1s = w1_scale.value();                                                      \
  auto w2s = w2_scale.value();                                                      \
  auto block_size_val = block_size.value();                                         \
  int64_t block_size_N = block_size_val[0];                                         \
  int64_t block_size_K = block_size_val[1];                                         \
  bool per_channel_scale = (block_size_N == 1);                                     \
  TORCH_CHECK(w1s.size(DIM0) == div_up(2 * N, block_size_N));                       \
  TORCH_CHECK(w2s.size(DIM0) == div_up(K, block_size_N));                           \
  TORCH_CHECK(w1s.size(DIM1) == (per_channel_scale ? 1 : div_up(K, block_size_K))); \
  TORCH_CHECK(w2s.size(DIM1) == (per_channel_scale ? 1 : div_up(N, block_size_K)))

// hidden_states: [M, K]
// w1: [E, 2N, K] or [E, 2N, K / 2] for uint8
// w2: [E, K, N] or [E, K, N / 2] for uint8
// topk_weights: [M, topk]
// topk_ids: [M, topk] (int32_t)
//

at::Tensor fused_experts_cpu(
    at::Tensor& hidden_states,
    at::Tensor& w1,
    at::Tensor& w2,
    at::Tensor& topk_weights,
    at::Tensor& topk_ids,
    bool inplace,
    int64_t moe_comp_method,
    const std::optional<at::Tensor>& w1_scale,
    const std::optional<at::Tensor>& w2_scale,
    const std::optional<at::Tensor>& w1_zero,
    const std::optional<at::Tensor>& w2_zero,
    const std::optional<std::vector<int64_t>> block_size,
    const std::optional<at::Tensor>& w1_bias,
    const std::optional<at::Tensor>& w2_bias,
    const std::optional<double>& alpha,
    const std::optional<double>& limit,
    bool is_vnni,
    const std::optional<std::string>& activation) {
  const CPUActMethod act_func = act_method_from_string(activation, alpha.has_value(), limit.has_value());
  const bool is_relu2 = act_func == CPUActMethod::relu2;
  const bool fp8_w8a8 = moe_comp_method == CPUQuantMethod::FP8 && w1.dim() == 5;
  if (fp8_w8a8) {
    TORCH_CHECK(use_fp8_brgemm(), "FP8 W8A8 MoE requires AMX-FP8 and FP8 BRGEMM");
    TORCH_CHECK(
        hidden_states.scalar_type() == at::kBFloat16 && is_vnni && !inplace && act_func == CPUActMethod::silu_and_mul &&
            !alpha && !limit && !w1_bias && !w2_bias,
        "FP8 W8A8 MoE requires BF16 input, packed weights, SiLU and no bias or clamp");
    TORCH_CHECK(
        block_size && *block_size == std::vector<int64_t>({128, 128}),
        "FP8 W8A8 MoE requires [128, 128] weight blocks");
  }
  // The int8 kernel only supports SiLU; int4 supports SiLU and GELU; relu2 is UNQUANT only.
  TORCH_CHECK(
      !(moe_comp_method == CPUQuantMethod::INT8_W8A8) || act_func == CPUActMethod::silu_and_mul,
      "fused_experts_cpu: INT8_W8A8 supports activation='silu' only");
  TORCH_CHECK(
      moe_comp_method != CPUQuantMethod::INT4_W4A8 || act_func == CPUActMethod::silu_and_mul ||
          act_func == CPUActMethod::gelu_and_mul,
      "fused_experts_cpu: INT4_W4A8 supports activation='silu' or 'gelu'");
  TORCH_CHECK(
      !is_relu2 || moe_comp_method == CPUQuantMethod::BF16,
      "fused_experts_cpu: activation='relu2' is only supported for unquantized weights");

  auto packed_w1 = is_vnni ? w1 : convert_weight_packed(w1);
  auto packed_w2 = is_vnni ? w2 : convert_weight_packed(w2);

  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();

  const auto st = hidden_states.scalar_type();
  // TODO: fused_topk_torch_native (CPU fallback for models like MiniMax)
  // returns int64 topk_ids; fused_experts_cpu requires int32. Remove the typecast after topk kernel is provided
  auto topk_ids_ = topk_ids.scalar_type() == at::kInt ? topk_ids : topk_ids.to(at::kInt);

  CHECK_INPUT(hidden_states);
  CHECK_INPUT(w1);
  CHECK_INPUT(w2);
  CHECK_EQ(topk_weights.sizes(), topk_ids_.sizes());
  CHECK_DIM(2, hidden_states);
  if (fp8_w8a8) {
    CHECK_DIM(5, w1);
    CHECK_DIM(5, w2);
  } else {
    CHECK_DIM(3, w1);
    CHECK_DIM(3, w2);
  }
  CHECK_DIM(2, topk_weights);
  CHECK_DIM(2, topk_ids_);

  CHECK_EQ(topk_ids_.scalar_type(), at::kInt);

  // TODO: support topk_weights to be bf16 or fp16 in the kernel.
  // The topk_weights of llama4 is computed via Llama4MoE:custom_routing_function and is bf16/fp16
  // while the kernel currently only supports it to be float32
  auto topk_weights_ = topk_weights.to(at::kFloat);
  CHECK_EQ(topk_weights_.scalar_type(), at::kFloat);

  int64_t M = hidden_states.size(0);
  int64_t K = hidden_states.size(1);
  int64_t N = fp8_w8a8                                       ? w1.size(1) * w1.size(4) / 2
              : moe_comp_method == CPUQuantMethod::INT4_W4A8 ? w1_scale.value().size(1) * w1_scale.value().size(3) / 2
                                                             : (is_relu2 ? w1.size(1) : w1.size(1) / 2);
  int64_t E = w1.size(0);
  int64_t topk = topk_weights_.size(1);
  if (fp8_w8a8) {
    TORCH_CHECK(topk_weights_.size(0) == M, "FP8 W8A8 MoE routing rows must match input rows");
  }

  // we use int32_t compensation for int8 w8a8
  int64_t packed_K = get_row_size(static_cast<CPUQuantMethod>(moe_comp_method), K);
  int64_t packed_N = get_row_size(static_cast<CPUQuantMethod>(moe_comp_method), N);

  // check weight shapes
  CHECK_EQ(w2.size(0), E);
  if (fp8_w8a8) {
    TORCH_CHECK(
        K > 0 && N > 0 && K % 128 == 0 && N % 128 == 0 && w1.scalar_type() == at::kFloat8_e4m3fn &&
            w2.scalar_type() == at::kFloat8_e4m3fn &&
            w1.sizes() == at::IntArrayRef({E, 2 * N / BLOCK_N, K / 128, 128, BLOCK_N}) &&
            w2.sizes() == at::IntArrayRef({E, K / BLOCK_N, N / 128, 128, BLOCK_N}),
        "Invalid packed FP8 W8A8 MoE weight shapes");
    TORCH_CHECK(
        w1_scale && w2_scale && w1_scale->is_cpu() && w2_scale->is_cpu() && w1_scale->scalar_type() == at::kFloat &&
            w2_scale->scalar_type() == at::kFloat && w1_scale->is_contiguous() && w2_scale->is_contiguous() &&
            w1_scale->sizes() == at::IntArrayRef({E, 2 * N / BLOCK_N, K / 128, BLOCK_N}) &&
            w2_scale->sizes() == at::IntArrayRef({E, K / BLOCK_N, N / 128, BLOCK_N}),
        "Invalid packed FP8 W8A8 MoE scales");
  } else if (moe_comp_method != CPUQuantMethod::INT4_W4A8) {
    CHECK_EQ(w2.size(1), K);
    CHECK_EQ(packed_w1.size(2), packed_K);
    CHECK_EQ(packed_w2.size(2), packed_N);
  }
  // check scales
  check_moe_scales(moe_comp_method, w1_scale, w2_scale, block_size);

  at::Tensor out_hidden_states = inplace ? hidden_states : at::empty_like(hidden_states);
  if (fp8_w8a8 && M == 0) {
    return out_hidden_states;
  }

  int num_threads = at::get_num_threads();
  int64_t max_num_tokens_padded = M * topk + E * (BLOCK_M - 1);
  int64_t max_num_blocks = div_up(max_num_tokens_padded, BLOCK_M);
  const int64_t align_elems =
      max_num_tokens_padded + max_num_blocks + (num_threads + 1) * E + (E + 1) + (max_num_blocks + 1);

  cpu::Workspace ws;
  const MoeScratch buf = alloc_moe_scratch(
      ws, static_cast<CPUQuantMethod>(moe_comp_method), fp8_w8a8, M, N, K, topk, num_threads, align_elems);

  // Keep sorted_ids/expert_ids/total_cnts/cumsums/offsets contiguous; zeroing below spans total_cnts + cumsums.
  int32_t* __restrict__ sorted_ids = buf.align;
  int32_t* __restrict__ expert_ids = sorted_ids + max_num_tokens_padded;
  int32_t* __restrict__ total_cnts = expert_ids + max_num_blocks;
  int32_t* __restrict__ cumsums = total_cnts + (num_threads + 1) * E;
  int32_t* __restrict__ offsets = cumsums + (E + 1);

  // init sorted_ids with `numel` as the padding number
  // init expert_ids with `num_experts`
  int64_t numel = M * topk;
  at::parallel_for(0, max_num_blocks, GRAIN_SIZE / BLOCK_M, [&](int64_t begin, int64_t end) {
    int64_t m_start = begin * BLOCK_M;
    int64_t m_size = std::min((end - begin) * BLOCK_M, max_num_tokens_padded - m_start);
    fill_stub(sorted_ids + m_start, (int32_t)numel, m_size);
    fill_stub(expert_ids + begin, (int32_t)E, end - begin);
  });
  // zero total_cnts and cumsums
  at::parallel_for(0, (num_threads + 1) * E + (E + 1), GRAIN_SIZE, [&](int64_t begin, int64_t end) {
    fill_stub(total_cnts + begin, 0, end - begin);
  });

  // align experts index
  int64_t num_tokens_post_pad = moe_align_block_size<BLOCK_M>(
      sorted_ids, expert_ids, topk_ids_.data_ptr<int32_t>(), total_cnts, cumsums, offsets, E, numel, num_threads);

  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "fused_experts_kernel_impl", [&] {
    static_assert(sizeof(scalar_t) == sizeof(uint16_t));
    scalar_t* __restrict__ intermediate_cache1 = static_cast<scalar_t*>(buf.ic1);
    scalar_t* __restrict__ intermediate_cache2 = static_cast<scalar_t*>(buf.ic2);

    if (moe_comp_method == CPUQuantMethod::INT8_W8A8) {
      auto w1s = w1_scale.value();
      auto w2s = w2_scale.value();
      TORCH_CHECK(w1s.numel() == E * 2 * N);
      TORCH_CHECK(w2s.numel() == E * K);

      fused_experts_int8_kernel_impl<scalar_t>(
          out_hidden_states.data_ptr<scalar_t>(),
          intermediate_cache1,
          intermediate_cache2,
          static_cast<uint8_t*>(buf.A_tmp),
          buf.Aq_tmp,
          buf.As_tmp,
          hidden_states.data_ptr<scalar_t>(),
          packed_w1.data_ptr<int8_t>(),
          packed_w2.data_ptr<int8_t>(),
          w1s.data_ptr<float>(),
          w2s.data_ptr<float>(),
          topk_weights_.data_ptr<float>(),
          sorted_ids,
          expert_ids,
          offsets,
          M,
          N,
          K,
          E,
          topk,
          num_tokens_post_pad);
    } else if (fp8_w8a8) {
      auto [input_q, input_s] = per_token_quant_fp8_cpu(hidden_states);
      fused_experts_fp8_w8a8_kernel_impl<scalar_t>(
          out_hidden_states.data_ptr<scalar_t>(),
          static_cast<scalar_t*>(buf.ic0),
          intermediate_cache1,
          intermediate_cache2,
          static_cast<at::Float8_e4m3fn*>(buf.A_tmp),
          buf.fp8_gemm_tmp,
          buf.fp8_gemm_tmp + num_threads * 2 * BLOCK_M * BLOCK_N,
          reinterpret_cast<at::Float8_e4m3fn*>(buf.Aq_tmp),
          buf.As_tmp,
          input_q.data_ptr<at::Float8_e4m3fn>(),
          packed_w1.data_ptr<at::Float8_e4m3fn>(),
          packed_w2.data_ptr<at::Float8_e4m3fn>(),
          input_s.data_ptr<float>(),
          w1_scale->data_ptr<float>(),
          w2_scale->data_ptr<float>(),
          topk_weights_.data_ptr<float>(),
          sorted_ids,
          expert_ids,
          offsets,
          M,
          N,
          K,
          topk,
          num_tokens_post_pad);
    } else if (moe_comp_method == CPUQuantMethod::FP8) {
      bool with_bias = w1_bias.has_value();
      CHECK_MOE_SCALES_FP8(1, 2);
      fused_experts_fp8_w8a16_kernel_impl<scalar_t>(
          out_hidden_states.data_ptr<scalar_t>(),
          intermediate_cache1,
          intermediate_cache2,
          static_cast<scalar_t*>(buf.A_tmp),
          static_cast<scalar_t*>(buf.B_tmp),
          hidden_states.data_ptr<scalar_t>(),
          packed_w1.data_ptr<at::Float8_e4m3fn>(),
          packed_w2.data_ptr<at::Float8_e4m3fn>(),
          with_bias ? w1_bias.value().data_ptr<float>() : nullptr,
          with_bias ? w2_bias.value().data_ptr<float>() : nullptr,
          w1s.data_ptr<float>(),
          w2s.data_ptr<float>(),
          block_size_N,
          block_size_K,
          topk_weights_.data_ptr<float>(),
          sorted_ids,
          expert_ids,
          offsets,
          M,
          N,
          K,
          E,
          topk,
          num_tokens_post_pad,
          alpha.has_value() ? float(alpha.value()) : 0,
          limit.has_value() ? float(limit.value()) : 0,
          act_func,
          with_bias);
    } else if (moe_comp_method == CPUQuantMethod::MXFP4_W4A16) {
      bool with_bias = w1_bias.has_value();

      // mxfp4 supports only group size of 32 (2^5)
      constexpr int64_t group_size = 32;
      auto w1s = w1_scale.value();
      auto w2s = w2_scale.value();
      TORCH_CHECK(w1s.numel() == (E * 2 * N * K >> 5), "mxfp4 w1_scale must hold one scale per 32 weights.");
      TORCH_CHECK(w2s.numel() == (E * K * N >> 5), "mxfp4 w2_scale must hold one scale per 32 weights.");
      fused_experts_fp4_kernel_impl<scalar_t>(
          out_hidden_states.data_ptr<scalar_t>(),
          intermediate_cache1,
          intermediate_cache2,
          static_cast<scalar_t*>(buf.A_tmp),
          static_cast<scalar_t*>(buf.B_tmp),
          hidden_states.data_ptr<scalar_t>(),
          packed_w1.data_ptr<uint8_t>(),
          packed_w2.data_ptr<uint8_t>(),
          with_bias ? w1_bias.value().data_ptr<float>() : nullptr,
          with_bias ? w2_bias.value().data_ptr<float>() : nullptr,
          w1s.data_ptr<uint8_t>(),
          w2s.data_ptr<uint8_t>(),
          /*block_size_K*/ group_size,
          topk_weights_.data_ptr<float>(),
          sorted_ids,
          expert_ids,
          offsets,
          M,
          N,
          K,
          E,
          topk,
          num_tokens_post_pad,
          alpha.has_value() ? float(alpha.value()) : 0,
          limit.has_value() ? float(limit.value()) : 0,
          act_func,
          with_bias);
    } else if (moe_comp_method == CPUQuantMethod::MXFP4_W4A8_INT8) {
      TORCH_CHECK(is_vnni, "fused_experts_cpu: MXFP4_W4A8_INT8 requires prepacked weights (is_vnni=True).");
      TORCH_CHECK(w1_zero.has_value() && w2_zero.has_value(), "missing group shifts (w1_zero/w2_zero) for mxfp4 w4a8.");
      bool with_bias = w1_bias.has_value();

      auto w1s = w1_scale.value();
      auto w2s = w2_scale.value();
      auto w1_sh = w1_zero.value();
      auto w2_sh = w2_zero.value();
      TORCH_CHECK(w1s.numel() == E * 2 * N, "mxfp4 w4a8 w1_scale must have E * 2 * N elements.");
      TORCH_CHECK(w2s.numel() == E * K, "mxfp4 w4a8 w2_scale must have E * K elements.");
      TORCH_CHECK(w1_sh.scalar_type() == at::kByte && w2_sh.scalar_type() == at::kByte, "expect group shifts uint8.");
      TORCH_CHECK(w1_sh.numel() == (E * 2 * N * K >> 5), "mxfp4 w4a8 w1_shifts must hold one shift per 32 weights.");
      TORCH_CHECK(w2_sh.numel() == (E * K * N >> 5), "mxfp4 w4a8 w2_shifts must hold one shift per 32 weights.");

      fused_experts_fp4_w4a8_int8_kernel_impl<scalar_t>(
          out_hidden_states.data_ptr<scalar_t>(),
          intermediate_cache1,
          intermediate_cache2,
          static_cast<uint8_t*>(buf.A_tmp),
          buf.Aq_tmp,
          buf.As_tmp,
          buf.Azp_tmp,
          static_cast<int8_t*>(buf.B_tmp),
          hidden_states.data_ptr<scalar_t>(),
          packed_w1.data_ptr<uint8_t>(),
          packed_w2.data_ptr<uint8_t>(),
          with_bias ? w1_bias.value().data_ptr<float>() : nullptr,
          with_bias ? w2_bias.value().data_ptr<float>() : nullptr,
          w1s.data_ptr<float>(),
          w2s.data_ptr<float>(),
          w1_sh.data_ptr<uint8_t>(),
          w2_sh.data_ptr<uint8_t>(),
          topk_weights_.data_ptr<float>(),
          sorted_ids,
          expert_ids,
          offsets,
          M,
          N,
          K,
          E,
          topk,
          num_tokens_post_pad,
          alpha.has_value() ? float(alpha.value()) : 0,
          limit.has_value() ? float(limit.value()) : 0,
          act_func,
          with_bias);
    } else if (moe_comp_method == CPUQuantMethod::INT4_W4A8) {
      // packed_w: [E, Nc, (K/2)*BLOCK_N + KB*BLOCK_N*sizeof(int32_t)]
      // w_scale: [E, Nc, KB, BLOCK_N], w_zero (group meta): [E, Nc, G, 64 (sym) or 96 (asym)]
      int64_t num_groups = w1_zero.value().size(2);
      const int group_size = K / num_groups;
      const bool w1_is_sym = w1_zero.value().size(3) == kInt4GroupMetaSymBytes;
      const bool w2_is_sym = w2_zero.value().size(3) == kInt4GroupMetaSymBytes;
      fused_experts_int4_w4a8_kernel_impl<scalar_t>(
          out_hidden_states.data_ptr<scalar_t>(),
          intermediate_cache1,
          intermediate_cache2,
          static_cast<uint8_t*>(buf.A_tmp),
          buf.Aq_tmp,
          buf.As_tmp,
          buf.Azp_tmp,
          static_cast<int8_t*>(buf.B_tmp),
          hidden_states.data_ptr<scalar_t>(),
          packed_w1.data_ptr<uint8_t>(),
          packed_w2.data_ptr<uint8_t>(),
          w1_zero.value().data_ptr<int8_t>(),
          w2_zero.value().data_ptr<int8_t>(),
          w1_scale.value().data_ptr<float>(),
          w2_scale.value().data_ptr<float>(),
          group_size,
          w1_is_sym,
          w2_is_sym,
          topk_weights_.data_ptr<float>(),
          sorted_ids,
          expert_ids,
          offsets,
          M,
          N,
          K,
          E,
          topk,
          num_tokens_post_pad,
          act_func);
    } else {
      bool with_bias = w1_bias.has_value();

      fused_experts_kernel_impl<scalar_t>(
          out_hidden_states.data_ptr<scalar_t>(),
          intermediate_cache1,
          intermediate_cache2,
          static_cast<scalar_t*>(buf.A_tmp),
          hidden_states.data_ptr<scalar_t>(),
          packed_w1.data_ptr<scalar_t>(),
          packed_w2.data_ptr<scalar_t>(),
          with_bias ? w1_bias.value().data_ptr<float>() : nullptr,
          with_bias ? w2_bias.value().data_ptr<float>() : nullptr,
          topk_weights_.data_ptr<float>(),
          sorted_ids,
          expert_ids,
          offsets,
          M,
          N,
          K,
          E,
          topk,
          num_tokens_post_pad,
          alpha.has_value() ? float(alpha.value()) : 0,
          limit.has_value() ? float(limit.value()) : 0,
          act_func,
          with_bias);
    }
  });
  return out_hidden_states;
}

// shared expert kernel
//
// hidden_states: [M, K]
// w1: [2N, K]
// w2: [K, N]
// fused_experts_out
at::Tensor shared_expert_cpu(
    at::Tensor& hidden_states,
    at::Tensor& w1,
    at::Tensor& w2,
    const std::optional<at::Tensor>& fused_experts_out,
    const std::optional<double> routed_scaling_factor,
    bool inplace,
    bool use_int8_w8a8,
    bool use_fp8,
    const std::optional<at::Tensor>& w1_scale,
    const std::optional<at::Tensor>& w2_scale,
    const std::optional<std::vector<int64_t>> block_size,
    bool is_vnni,
    const std::optional<double>& limit) {
  const bool fp8_w8a8 = use_fp8 && w1.dim() == 4;
  if (fp8_w8a8) {
    TORCH_CHECK(use_fp8_brgemm(), "FP8 W8A8 shared expert requires AMX-FP8 and FP8 BRGEMM");
    TORCH_CHECK(
        hidden_states.scalar_type() == at::kBFloat16 && is_vnni && !limit && !use_int8_w8a8 && block_size &&
            *block_size == std::vector<int64_t>({128, 128}),
        "FP8 W8A8 shared expert requires BF16 input, packed weights, [128, 128] blocks and no clamp");
  }
  TORCH_CHECK(!(use_int8_w8a8 && limit.has_value()), "shared_expert_cpu: INT8_W8A8 does not support clamp limit");
  const bool has_limit = limit.has_value();
  const float limit_val = has_limit ? static_cast<float>(limit.value()) : 0.0f;

  auto packed_w1 = is_vnni ? w1 : convert_weight_packed(w1);
  auto packed_w2 = is_vnni ? w2 : convert_weight_packed(w2);

  double routed_scaling_factor_value = 0;
  if (routed_scaling_factor.has_value()) {
    TORCH_CHECK(fused_experts_out.has_value(), "shared_expert_cpu: expect fused_experts_out.");
    const auto fused_experts_out_tensor = fused_experts_out.value();
    routed_scaling_factor_value = routed_scaling_factor.value();
    CHECK_INPUT(fused_experts_out_tensor);
    CHECK_EQ(hidden_states.sizes(), fused_experts_out_tensor.sizes());
  }

  const auto st = hidden_states.scalar_type();
  CHECK_INPUT(hidden_states);
  CHECK_INPUT(w1);
  CHECK_INPUT(w2);
  CHECK_DIM(2, hidden_states);
  if (fp8_w8a8) {
    CHECK_DIM(4, w1);
    CHECK_DIM(4, w2);
  } else {
    CHECK_DIM(2, w1);
    CHECK_DIM(2, w2);
  }
  CHECK_EQ(hidden_states.scalar_type(), st);

  int64_t M = hidden_states.size(0);
  int64_t K = hidden_states.size(1);
  int64_t N = fp8_w8a8 ? w1.size(0) * w1.size(3) / 2 : w1.size(0) / 2;

  // we use int32_t compensation for int8 w8a8
  int64_t packed_K = get_row_size(K, use_int8_w8a8);
  int64_t packed_N = get_row_size(N, use_int8_w8a8);

  // check weight shapes
  if (fp8_w8a8) {
    constexpr int64_t bn = block_size_n();
    TORCH_CHECK(
        K > 0 && N > 0 && K % 128 == 0 && N % 128 == 0 && w1.scalar_type() == at::kFloat8_e4m3fn &&
            w2.scalar_type() == at::kFloat8_e4m3fn && w1.sizes() == at::IntArrayRef({2 * N / bn, K / 128, 128, bn}) &&
            w2.sizes() == at::IntArrayRef({K / bn, N / 128, 128, bn}),
        "Invalid packed FP8 W8A8 shared expert weight shapes");
    TORCH_CHECK(
        w1_scale && w2_scale && w1_scale->is_cpu() && w2_scale->is_cpu() && w1_scale->scalar_type() == at::kFloat &&
            w2_scale->scalar_type() == at::kFloat && w1_scale->is_contiguous() && w2_scale->is_contiguous() &&
            w1_scale->sizes() == at::IntArrayRef({2 * N / bn, K / 128, bn}) &&
            w2_scale->sizes() == at::IntArrayRef({K / bn, N / 128, bn}),
        "Invalid packed FP8 W8A8 shared expert scales");
  } else {
    CHECK_EQ(w2.size(0), K);
    CHECK_EQ(packed_w1.size(1), packed_K);
    CHECK_EQ(packed_w2.size(1), packed_N);
  }

  // check scales
  if (use_int8_w8a8) {
    check_moe_scales<CPUQuantMethod::INT8_W8A8>(w1_scale, w2_scale, block_size);
  } else if (use_fp8) {
    check_moe_scales<CPUQuantMethod::FP8>(w1_scale, w2_scale, block_size);
  }

  at::Tensor out_hidden_states = inplace ? hidden_states : at::empty_like(hidden_states);
  if (fp8_w8a8 && M == 0) {
    return out_hidden_states;
  }

  int num_threads = at::get_num_threads();
  cpu::Workspace ws;
  const size_t off_B =
      use_fp8 && !fp8_w8a8 ? ws.reserve<uint16_t>(num_threads * moe_btmp_elems_per_thread<at::Float8_e4m3fn>(N, K)) : 0;
  const size_t off_silu = fp8_w8a8 ? ws.reserve<uint16_t>(num_threads * N) : 0;
  const size_t off_ic = ws.reserve<uint16_t>(M * (fp8_w8a8 ? 2 * N : N));
  const bool need_act_quant = use_int8_w8a8 || fp8_w8a8;
  const size_t off_Aq = need_act_quant ? ws.reserve<uint8_t>(std::max(M * K, M * N)) : 0;
  const size_t off_As = need_act_quant ? ws.reserve<float>(M) : 0;
  ws.allocate();

  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "share_experts_kernel_impl", [&] {
    static_assert(sizeof(scalar_t) == sizeof(uint16_t));
    scalar_t* __restrict__ ic = ws.ptr<scalar_t>(off_ic);

    if (fp8_w8a8) {
      shared_expert_fp8_w8a8_kernel_impl<scalar_t>(
          out_hidden_states.data_ptr<scalar_t>(),
          ws.ptr<scalar_t>(off_ic),
          ws.ptr<scalar_t>(off_silu),
          ws.ptr<at::Float8_e4m3fn>(off_Aq),
          ws.ptr<float>(off_As),
          hidden_states.data_ptr<scalar_t>(),
          packed_w1.data_ptr<at::Float8_e4m3fn>(),
          packed_w2.data_ptr<at::Float8_e4m3fn>(),
          w1_scale->data_ptr<float>(),
          w2_scale->data_ptr<float>(),
          conditional_data_ptr<scalar_t>(fused_experts_out),
          routed_scaling_factor_value,
          M,
          N,
          K);
    } else if (use_int8_w8a8) {
      auto w1s = w1_scale.value();
      auto w2s = w2_scale.value();
      TORCH_CHECK(w1s.numel() == 2 * N);
      TORCH_CHECK(w2s.numel() == K);

      shared_expert_int8_kernel_impl<scalar_t>(
          out_hidden_states.data_ptr<scalar_t>(),
          ic,
          ws.ptr<uint8_t>(off_Aq),
          ws.ptr<float>(off_As),
          hidden_states.data_ptr<scalar_t>(),
          packed_w1.data_ptr<int8_t>(),
          packed_w2.data_ptr<int8_t>(),
          w1s.data_ptr<float>(),
          w2s.data_ptr<float>(),
          conditional_data_ptr<scalar_t>(fused_experts_out),
          routed_scaling_factor_value,
          M,
          N,
          K);
    } else if (use_fp8) {
      CHECK_MOE_SCALES_FP8(0, 1);
      shared_expert_fp8_w8a16_kernel_impl<scalar_t>(
          out_hidden_states.data_ptr<scalar_t>(),
          ic,
          ws.ptr<scalar_t>(off_B),
          hidden_states.data_ptr<scalar_t>(),
          packed_w1.data_ptr<at::Float8_e4m3fn>(),
          packed_w2.data_ptr<at::Float8_e4m3fn>(),
          w1s.data_ptr<float>(),
          w2s.data_ptr<float>(),
          block_size_N,
          block_size_K,
          conditional_data_ptr<scalar_t>(fused_experts_out),
          routed_scaling_factor_value,
          M,
          N,
          K,
          has_limit,
          limit_val);
    } else {
      shared_expert_kernel_impl<scalar_t>(
          out_hidden_states.data_ptr<scalar_t>(),
          ic,
          hidden_states.data_ptr<scalar_t>(),
          packed_w1.data_ptr<scalar_t>(),
          packed_w2.data_ptr<scalar_t>(),
          conditional_data_ptr<scalar_t>(fused_experts_out),
          routed_scaling_factor_value,
          M,
          N,
          K,
          has_limit,
          limit_val);
    }
  });
  return out_hidden_states;
}
