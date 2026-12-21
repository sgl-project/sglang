#include <c10/util/Unroll.h>

#include <cstring>

#include "common.h"
#include "gemm.h"
#include "vec.h"

#if defined(CPU_CAPABILITY_AMX_FP8) && defined(CPUBLAS_BRGEMM_F8F8F32)
#include "quant_fp8.h"
#endif

namespace {

template <typename scalar_t>
inline void copy_mul_add_stub(
    scalar_t* __restrict__ out,
    const float* __restrict__ input,
    const float* __restrict__ bias,
    int64_t size,
    float scale) {
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  constexpr int kVecSize = bVec::size();
  const fVec vscale = fVec(scale);

  int64_t d;
#pragma GCC unroll 4
  for (d = 0; d <= size - kVecSize; d += kVecSize) {
    auto [data0, data1] = load_float_vec2(input + d);
    auto [bias0, bias1] = load_float_vec2(bias + d);
    bVec out_vec = convert_from_float_ext<scalar_t>(data0 * vscale + bias0, data1 * vscale + bias1);
    out_vec.store(out + d);
  }
  for (; d < size; ++d) {
    out[d] = static_cast<scalar_t>(input[d] * scale + bias[d]);
  }
}

template <typename scalar_t>
inline void copy_mul_stub(scalar_t* __restrict__ out, const float* __restrict__ input, int size, float scale) {
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  constexpr int kVecSize = bVec::size();
  const fVec vscale = fVec(scale);

  int d;
#pragma GCC unroll 4
  for (d = 0; d <= size - kVecSize; d += kVecSize) {
    auto [data0, data1] = load_float_vec2(input + d);
    bVec out_vec = convert_from_float_ext<scalar_t>(data0 * vscale, data1 * vscale);
    out_vec.store(out + d);
  }
  for (; d < size; ++d) {
    out[d] = static_cast<scalar_t>(input[d] * scale);
  }
}

inline void unpack_B(
    at::BFloat16* __restrict__ Btmp,
    const at::Float8_e4m3fn* __restrict__ packed_B,
    int64_t N,
    int64_t K,
    int64_t ldb,
    int64_t ldb_tmp,
    float scale) {
#if defined(CPU_CAPABILITY_AVX512)
  // [K/2, N, 2]
  const int64_t K2 = K >> 1;
  const int64_t ldb2 = ldb;  // ldb * 2 >> 1;
  const uint16_t* b_ptr = reinterpret_cast<const uint16_t*>(packed_B);
  const __m512 vexp = _mm512_castsi512_ps(_mm512_set1_epi32(kFP8_BIAS));
  const __m512 vd = _mm512_mul_ps(_mm512_set1_ps(scale), vexp);

  constexpr int BLOCK_N = block_size_n();
  static_assert(BLOCK_N == 32);

  // prefetch distance
  constexpr int PREFETCH_SIZE_K = 64;

#pragma GCC unroll 4
  for (int64_t k = 0; k < K2; ++k) {
    __m512i b8 = _mm512_loadu_si512(b_ptr + k * ldb2);
    if constexpr (PREFETCH_SIZE_K > 0) {
      _mm_prefetch(b_ptr + (k + PREFETCH_SIZE_K) * ldb2, _MM_HINT_T0);
    }

    __m256i b8_0 = _mm512_extracti32x8_epi32(b8, 0);
    __m256i b8_1 = _mm512_extracti32x8_epi32(b8, 1);

    __m512bh bf16_0 = CVT_FP8_TO_BF16_EXT(b8_0);
    __m512bh bf16_1 = CVT_FP8_TO_BF16_EXT(b8_1);

    // Apply scale
    __m512 f0_lo = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32((__m512i)bf16_0, 0));
    __m512 f0_hi = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32((__m512i)bf16_0, 1));
    __m512 f1_lo = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32((__m512i)bf16_1, 0));
    __m512 f1_hi = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32((__m512i)bf16_1, 1));

    f0_lo = _mm512_mul_ps(f0_lo, vd);
    f0_hi = _mm512_mul_ps(f0_hi, vd);
    f1_lo = _mm512_mul_ps(f1_lo, vd);
    f1_hi = _mm512_mul_ps(f1_hi, vd);

    bf16_0 = _mm512_cvtne2ps_pbh(f0_hi, f0_lo);
    bf16_1 = _mm512_cvtne2ps_pbh(f1_hi, f1_lo);

    _mm512_storeu_si512(Btmp + k * ldb_tmp * 2 + 0, (__m512i)bf16_0);
    _mm512_storeu_si512(Btmp + k * ldb_tmp * 2 + 32, (__m512i)bf16_1);
  }
#else
  TORCH_CHECK(false, "unpack_B: scalar path not implemented!");
#endif
}

inline void unpack_B(
    at::BFloat16* __restrict__ Btmp,
    const at::Float8_e4m3fn* __restrict__ packed_B,
    int N,
    int K,
    int ldb,
    int ldb_tmp) {
#if defined(CPU_CAPABILITY_AVX512)
  // [K/2, N, 2]
  const int K2 = K >> 1;
  const int ldb2 = ldb;  // ldb * 2 >> 1;
  const uint16_t* b_ptr = reinterpret_cast<const uint16_t*>(packed_B);

  // prefetch distance
  constexpr int PREFETCH_SIZE_K = 64;
#pragma GCC unroll 4
  for (int k = 0; k < K2; ++k) {
    __m512i b8 = _mm512_loadu_si512(b_ptr + k * ldb2);
    if constexpr (PREFETCH_SIZE_K > 0) {
      _mm_prefetch(b_ptr + (k + PREFETCH_SIZE_K) * ldb2, _MM_HINT_T0);
    }

    __m256i b8_0 = _mm512_extracti32x8_epi32(b8, 0);
    __m256i b8_1 = _mm512_extracti32x8_epi32(b8, 1);

    __m512bh bf16_0 = CVT_FP8_TO_BF16(b8_0);
    __m512bh bf16_1 = CVT_FP8_TO_BF16(b8_1);
    _mm512_storeu_si512(Btmp + k * ldb_tmp * 2 + 0, (__m512i)bf16_0);
    _mm512_storeu_si512(Btmp + k * ldb_tmp * 2 + 32, (__m512i)bf16_1);
  }
#else
  TORCH_CHECK(false, "unpack_B: scalar path not implemented!");
#endif
}

template <typename scalar_t, typename packed_t, typename param_t, bool has_bias, int BLOCK_M, int BLOCK_N>
struct tinygemm_kernel_nn {
  static inline void apply(
      const scalar_t* __restrict__ A,
      const packed_t* __restrict__ B,
      scalar_t* __restrict__ C,
      const float* __restrict__ bias,
      const param_t* __restrict__ scale,
      int64_t K,
      int64_t lda,
      int64_t ldb,
      int64_t ldc,
      int64_t block_size_K) {
    TORCH_CHECK(false, "tinygemm_kernel_nn: scalar path not implemented!");
  }
};

template <typename scalar_t, typename packed_t, bool has_bias, int BLOCK_M, int BLOCK_N>
struct tinygemm_kernel_nn2 {
  static inline void apply(
      const scalar_t* __restrict__ A,
      const packed_t* __restrict__ B,
      scalar_t* __restrict__ C,
      const float* __restrict__ bias,
      float scale,
      int64_t K,
      int64_t lda,
      int64_t ldb,
      int64_t ldc) {
    TORCH_CHECK(false, "tinygemm_kernel_nn: scalar path not implemented!");
  }
};
#if defined(CPU_CAPABILITY_AVX512)
template <bool has_bias, int BLOCK_M, int BLOCK_N>
struct tinygemm_kernel_nn<at::BFloat16, at::Float8_e4m3fn, float, has_bias, BLOCK_M, BLOCK_N> {
  static inline void apply(
      const at::BFloat16* __restrict__ A,
      const at::Float8_e4m3fn* __restrict__ B,
      at::BFloat16* __restrict__ C,
      const float* __restrict__ bias,
      const float* __restrict__ scale,
      int64_t K,
      int64_t lda,
      int64_t ldb,
      int64_t ldc,
      int64_t block_size_K) {
    constexpr int ROWS = BLOCK_M;
    constexpr int COLS = BLOCK_N / 16;

    const int64_t KB = div_up(K, (int64_t)BLOCK_K);

    // prefetch distance
    constexpr int PREFETCH_SIZE_K = 64;
    constexpr int PREFETCH_SIZE_KB = 1;

    __m512bh va;
    __m512bh vb[COLS];
    __m512 vc[ROWS * COLS];
    __m512 vsum[ROWS * COLS];

    // block quant scale
    __m512 vscale;

    const __m512 vexp = _mm512_castsi512_ps(_mm512_set1_epi32(kFP8_BIAS));

    auto loadc = [&](auto i) {
      constexpr int col = i % COLS;
      if constexpr (has_bias) {
        vc[i] = _mm512_loadu_ps(bias + col * 16);
      } else {
        vc[i] = _mm512_setzero_ps();
      }
    };
    Unroll<ROWS * COLS>{}(loadc);

    const int64_t lda2 = lda >> 1;
    const int64_t ldb2 = ldb;  // ldb * 2 >> 1;
    const float* a_ptr = reinterpret_cast<const float*>(A);
    const uint16_t* b_ptr = reinterpret_cast<const uint16_t*>(B);

    auto compute = [&](auto i, int k) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;

      if constexpr (col == 0) {
        va = (__m512bh)(_mm512_set1_ps(a_ptr[row * lda2 + k]));
        if constexpr (PREFETCH_SIZE_K > 0) {
          _mm_prefetch(a_ptr + row * lda2 + k + PREFETCH_SIZE_K, _MM_HINT_T0);
        }
      }
      if constexpr (row == 0) {
        if constexpr (col % 2 == 0) {
          __m512i b8 = _mm512_loadu_si512(b_ptr + k * ldb2 + col * 16);
          if constexpr (PREFETCH_SIZE_K > 0) {
            _mm_prefetch(b_ptr + (k + PREFETCH_SIZE_K) * ldb2 + col * 16, _MM_HINT_T0);
          }
          vb[col + 0] = CVT_FP8_TO_BF16_EXT(_mm512_extracti32x8_epi32(b8, 0));
          vb[col + 1] = CVT_FP8_TO_BF16_EXT(_mm512_extracti32x8_epi32(b8, 1));
        }
      }
      vsum[i] = _mm512_dpbf16_ps(vsum[i], va, vb[col]);
    };

    constexpr int64_t BLOCK_K2 = BLOCK_K >> 1;
    for (int64_t kb = 0; kb < KB; ++kb) {
      int64_t kb_start = kb * BLOCK_K2;
      int64_t kb_end = std::min(K >> 1, kb_start + BLOCK_K2);
      // 1. load scale vector
      vscale = _mm512_set1_ps(scale[kb]);
      vscale = _mm512_mul_ps(vscale, vexp);
      if constexpr (PREFETCH_SIZE_KB > 0) {
        _mm_prefetch(scale + kb + PREFETCH_SIZE_KB, _MM_HINT_T0);
      }
      // 2. zero vsum for each block
      Unroll<ROWS * COLS>{}([&](auto i) { vsum[i] = _mm512_setzero_ps(); });
      // 3. accumulate across each block
      for (int k = kb_start; k < kb_end; ++k) {
        Unroll<ROWS * COLS>{}(compute, k);
      }
      // 4. apply scale
      Unroll<ROWS * COLS>{}([&](auto i) { vc[i] = _mm512_fmadd_ps(vsum[i], vscale, vc[i]); });
    }

    auto storec = [&](auto i) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;
      // for COLS = 2,4 use 512bit store
      if constexpr (col % 2 == 0) {
        _mm512_storeu_si512(
            reinterpret_cast<__m512i*>((C + row * ldc + col * 16)),
            (__m512i)(_mm512_cvtne2ps_pbh(vc[row * COLS + col + 1], vc[row * COLS + col])));
      }
    };
    Unroll<ROWS * COLS>{}(storec);
  }
};

template <bool has_bias, int BLOCK_M, int BLOCK_N>
struct tinygemm_kernel_nn2<at::BFloat16, at::Float8_e4m3fn, has_bias, BLOCK_M, BLOCK_N> {
  static inline void apply(
      const at::BFloat16* __restrict__ A,
      const at::Float8_e4m3fn* __restrict__ B,
      at::BFloat16* __restrict__ C,
      const float* __restrict__ bias,
      const float scale,
      int64_t K,
      int64_t lda,
      int64_t ldb,
      int64_t ldc) {
    constexpr int ROWS = BLOCK_M;
    constexpr int COLS = BLOCK_N / 16;

    const int64_t KB = div_up(K, (int64_t)BLOCK_K);

    // prefetch distance
    constexpr int PREFETCH_SIZE_K = 64;

    __m512bh va;
    __m512bh vb[COLS];
    __m512 vc[ROWS * COLS];
    __m512 vsum[ROWS * COLS];

    const __m512 vscale = _mm512_set1_ps(scale);

    auto loadc = [&](auto i) {
      constexpr int col = i % COLS;
      if constexpr (has_bias) {
        vc[i] = _mm512_loadu_ps(bias + col * 16);
      } else {
        vc[i] = _mm512_setzero_ps();
      }
    };
    Unroll<ROWS * COLS>{}(loadc);

    const int64_t lda2 = lda >> 1;
    const int64_t ldb2 = ldb;  // ldb * 2 >> 1;
    const float* a_ptr = reinterpret_cast<const float*>(A);
    const uint16_t* b_ptr = reinterpret_cast<const uint16_t*>(B);

    auto compute = [&](auto i, int k) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;

      if constexpr (col == 0) {
        va = (__m512bh)(_mm512_set1_ps(a_ptr[row * lda2 + k]));
        if constexpr (PREFETCH_SIZE_K > 0) {
          _mm_prefetch(a_ptr + row * lda2 + k + PREFETCH_SIZE_K, _MM_HINT_T0);
        }
      }
      if constexpr (row == 0) {
        if constexpr (col % 2 == 0) {
          __m512i b8 = _mm512_loadu_si512(b_ptr + k * ldb2 + col * 16);
          if constexpr (PREFETCH_SIZE_K > 0) {
            _mm_prefetch(b_ptr + (k + PREFETCH_SIZE_K) * ldb2 + col * 16, _MM_HINT_T0);
          }
          vb[col + 0] = CVT_FP8_TO_BF16(_mm512_extracti32x8_epi32(b8, 0));
          vb[col + 1] = CVT_FP8_TO_BF16(_mm512_extracti32x8_epi32(b8, 1));
        }
      }
      vsum[i] = _mm512_dpbf16_ps(vsum[i], va, vb[col]);
    };

    constexpr int64_t BLOCK_K2 = BLOCK_K >> 1;
    for (int64_t kb = 0; kb < KB; ++kb) {
      int64_t kb_start = kb * BLOCK_K2;
      int64_t kb_end = std::min(K >> 1, kb_start + BLOCK_K2);
      // 1. zero vsum for each block
      Unroll<ROWS * COLS>{}([&](auto i) { vsum[i] = _mm512_setzero_ps(); });
      // 2. accumulate across each block
      for (int k = kb_start; k < kb_end; ++k) {
        Unroll<ROWS * COLS>{}(compute, k);
      }
      // 3. apply scale
      Unroll<ROWS * COLS>{}([&](auto i) { vc[i] = _mm512_fmadd_ps(vsum[i], vscale, vc[i]); });
    }

    auto storec = [&](auto i) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;
      // for COLS = 2, 4 use 512bit store
      if constexpr (col % 2 == 0) {
        _mm512_storeu_si512(
            reinterpret_cast<__m512i*>((C + row * ldc + col * 16)),
            (__m512i)(_mm512_cvtne2ps_pbh(vc[row * COLS + col + 1], vc[row * COLS + col])));
      }
    };
    Unroll<ROWS * COLS>{}(storec);
  }
};
#endif

#define LAUNCH_TINYGEMM_KERNEL_NN(MB_SIZE, NB_SIZE)                                   \
  tinygemm_kernel_nn<scalar_t, packed_t, param_t, has_bias, MB_SIZE, NB_SIZE>::apply( \
      A + mb_start * lda,                                                             \
      B + nb_start * 2,                                                               \
      C + mb_start * ldc + nb_start,                                                  \
      has_bias ? bias + nb_start : nullptr,                                           \
      scale,                                                                          \
      K,                                                                              \
      lda,                                                                            \
      ldb,                                                                            \
      ldc,                                                                            \
      block_size_K);

#define LAUNCH_TINYGEMM_KERNEL_NN2(MB_SIZE, NB_SIZE)                          \
  tinygemm_kernel_nn2<scalar_t, packed_t, has_bias, MB_SIZE, NB_SIZE>::apply( \
      A + mb_start * lda,                                                     \
      B + nb_start * 2,                                                       \
      C + mb_start * ldc + nb_start,                                          \
      has_bias ? bias + nb_start : nullptr,                                   \
      scale,                                                                  \
      K,                                                                      \
      lda,                                                                    \
      ldb,                                                                    \
      ldc);

template <typename scalar_t, typename packed_t, typename param_t, bool has_bias>
struct brgemm {
  static inline void apply(
      const scalar_t* __restrict__ A,
      const packed_t* __restrict__ B,
      scalar_t* __restrict__ C,
      scalar_t* __restrict__ Btmp,
      float* __restrict__ Ctmp,
      const float* __restrict__ bias,
      const param_t* __restrict__ scale,
      int M,
      int N,
      int K,
      int lda,
      int ldb,
      int ldc,
      bool do_unpack = true) {
    TORCH_CHECK(false, "struct brgemm: primary template not implemented!");
  }
};

template <typename scalar_t, typename packed_t, bool has_bias>
struct brgemm2 {
  static inline void apply(
      const scalar_t* __restrict__ A,
      const packed_t* __restrict__ B,
      scalar_t* __restrict__ C,
      scalar_t* __restrict__ Btmp,
      float* __restrict__ Ctmp,
      const float* __restrict__ bias,
      const float scale,
      int M,
      int N,
      int K,
      int lda,
      int ldb,
      int ldc,
      bool do_unpack = true) {
    TORCH_CHECK(false, "struct brgemm2: primary template not implemented!");
  }
};

template <bool has_bias>
struct brgemm<at::BFloat16, at::Float8_e4m3fn, float, has_bias> {
  static inline void apply(
      const at::BFloat16* __restrict__ A,
      const at::Float8_e4m3fn* __restrict__ B,
      at::BFloat16* __restrict__ C,
      at::BFloat16* __restrict__ Btmp,
      float* __restrict__ Ctmp,
      const float* __restrict__ bias,
      const float* __restrict__ scale,
      int M,
      int N,
      int K,
      int lda,
      int ldb,
      int ldc,
      bool do_unpack = true) {
    constexpr int BLOCK_N = block_size_n();

    // [K, BLOCK_N] -> [K / 2, BLOCK_N * 2]
    const int ldb_tmp = BLOCK_N;

    if (do_unpack) {
      for (int k = 0; k < K; k += BLOCK_K) {
        int kb_size = std::min(BLOCK_K, K - k);

        int idx = k >> 7;  // k / BLOCK_K where BLOCK_K = 128
        unpack_B(Btmp + k * ldb_tmp, B + k * ldb, N, kb_size, ldb, ldb_tmp, scale[idx]);
      }
    }

    at::native::cpublas::brgemm(M, N, K, lda, ldb_tmp, BLOCK_N, /* add_C */ false, A, Btmp, Ctmp);

    // copy from Ctmp to C
    for (int m = 0; m < M; ++m) {
      if constexpr (has_bias) {
        copy_add_stub(C + m * ldc, Ctmp + m * BLOCK_N, bias, N);
      } else {
        copy_stub(C + m * ldc, Ctmp + m * BLOCK_N, N);
      }
    }
  }
};

template <bool has_bias>
struct brgemm2<at::BFloat16, at::Float8_e4m3fn, has_bias> {
  static inline void apply(
      const at::BFloat16* __restrict__ A,
      const at::Float8_e4m3fn* __restrict__ B,
      at::BFloat16* __restrict__ C,
      at::BFloat16* __restrict__ Btmp,
      float* __restrict__ Ctmp,
      const float* __restrict__ bias,
      const float scale,
      int M,
      int N,
      int K,
      int lda,
      int ldb,
      int ldc,
      bool do_unpack = true) {
    constexpr int BLOCK_N = block_size_n();

    // [BLOCK_K, BLOCK_N] -> [BLOCK_K / 2, BLOCK_N * 2]
    const int ldb_tmp = block_size_n();

    // accumulate across K per BLOCK_K
    for (int k = 0; k < K; k += BLOCK_K) {
      int kb_size = std::min(BLOCK_K, K - k);
      unpack_B(Btmp, B + k * ldb, N, kb_size, ldb, ldb_tmp);

      const bool add_C = (k != 0);
      at::native::cpublas::brgemm(M, N, kb_size, lda, ldb_tmp, BLOCK_N, add_C, A + k, Btmp, Ctmp);
    }

    // copy from Ctmp to C and mul scale
    for (int m = 0; m < M; ++m) {
      if constexpr (has_bias) {
        copy_mul_add_stub(C + m * ldc, Ctmp + m * BLOCK_N, bias, N, scale);
      } else {
        copy_mul_stub(C + m * ldc, Ctmp + m * BLOCK_N, N, scale);
      }
    }
  }
};

template <typename scalar_t, typename packed_t, typename param_t, bool has_bias>
void tinygemm_kernel(
    const scalar_t* __restrict__ A,
    const packed_t* __restrict__ B,
    scalar_t* __restrict__ C,
    scalar_t* __restrict__ Btmp,
    float* __restrict__ Ctmp,
    const param_t* __restrict__ scale,
    const float* __restrict__ bias,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t lda,
    int64_t ldb,
    int64_t ldc,
    bool brg,
    int64_t block_size_K,
    bool do_unpack = true) {
  if (brg) {
    brgemm<scalar_t, packed_t, param_t, has_bias>::apply(
        A, B, C, Btmp, Ctmp, bias, scale, M, N, K, lda, ldb, ldc, do_unpack);
    return;
  }

  // pattern: 1-4-16
  constexpr int64_t BLOCK_M = 4;
  constexpr int64_t BLOCK_N = 64;
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);
  for (int mb = 0; mb < MB; ++mb) {
    int64_t mb_start = mb * BLOCK_M;
    int64_t mb_size = std::min(BLOCK_M, M - mb_start);
    for (int64_t nb = 0; nb < NB; ++nb) {
      int64_t nb_start = nb * BLOCK_N;
      int64_t nb_size = std::min(BLOCK_N, N - nb_start);

      switch (mb_size << 4 | nb_size >> 4) {
        case 0x12:
          LAUNCH_TINYGEMM_KERNEL_NN(1, 32);
          break;
        case 0x22:
          LAUNCH_TINYGEMM_KERNEL_NN(2, 32);
          break;
        case 0x32:
          LAUNCH_TINYGEMM_KERNEL_NN(3, 32);
          break;
        case 0x42:
          LAUNCH_TINYGEMM_KERNEL_NN(4, 32);
          break;
        default:
          TORCH_CHECK(false, "Unexpected block size, ", mb_size, "x", "nb_size");
      }
    }
  }
}

template <typename scalar_t, typename packed_t, bool has_bias>
void tinygemm_kernel2(
    const scalar_t* __restrict__ A,
    const packed_t* __restrict__ B,
    scalar_t* __restrict__ C,
    scalar_t* __restrict__ Btmp,
    float* __restrict__ Ctmp,
    const float scale,
    const float* __restrict__ bias,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t lda,
    int64_t ldb,
    int64_t ldc,
    bool brg,
    bool do_unpack = true) {
  if (brg) {
    brgemm2<scalar_t, packed_t, has_bias>::apply(A, B, C, Btmp, Ctmp, bias, scale, M, N, K, lda, ldb, ldc, do_unpack);
    return;
  }

  // pattern: 1-8-8
  if (M == 1) {
    constexpr int64_t BLOCK_N = 128;
    const int64_t NB = div_up(N, BLOCK_N);
    int64_t mb_start = 0;

    for (int64_t nb = 0; nb < NB; ++nb) {
      int64_t nb_start = nb * BLOCK_N;
      int64_t nb_size = std::min(BLOCK_N, N - nb_start);

      switch (nb_size >> 4) {
        case 2:
          LAUNCH_TINYGEMM_KERNEL_NN2(1, 32);
          break;
        case 4:
          LAUNCH_TINYGEMM_KERNEL_NN2(1, 64);
          break;
        case 6:
          LAUNCH_TINYGEMM_KERNEL_NN2(1, 96);
          break;
        case 8:
          LAUNCH_TINYGEMM_KERNEL_NN2(1, 128);
          break;
        default:
          TORCH_CHECK(false, "Unexpected block size, 1x", nb_size);
      }
    }
    return;
  }

  // pattern: 1-4-16
  constexpr int64_t BLOCK_M = 4;
  constexpr int64_t BLOCK_N = 64;
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);
  for (int64_t mb = 0; mb < MB; ++mb) {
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
        case 0x14:
          LAUNCH_TINYGEMM_KERNEL_NN2(1, 64);
          break;
        // mb_size = 2
        case 0x22:
          LAUNCH_TINYGEMM_KERNEL_NN2(2, 32);
          break;
        case 0x24:
          LAUNCH_TINYGEMM_KERNEL_NN2(2, 64);
          break;
        // mb_size = 3
        case 0x32:
          LAUNCH_TINYGEMM_KERNEL_NN2(3, 32);
          break;
        case 0x34:
          LAUNCH_TINYGEMM_KERNEL_NN2(3, 64);
          break;
        // mb_size = 4
        case 0x42:
          LAUNCH_TINYGEMM_KERNEL_NN2(4, 32);
          break;
        case 0x44:
          LAUNCH_TINYGEMM_KERNEL_NN2(4, 64);
          break;
        default:
          TORCH_CHECK(false, "Unexpected block size, ", mb_size, "x", nb_size);
      }
    }
  }
}

// NB: fp8 scaled mm kernel implementation
template <typename scalar_t, typename packed_t, typename param_t, typename func_t>
void fp8_scaled_mm_kernel_impl(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ mat1,
    const packed_t* __restrict__ mat2,
    const param_t* __restrict__ scales2,
    const float* __restrict__ bias,
    scalar_t* __restrict__ buffer,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t mat1_strideM,
    int64_t out_strideM,
    int64_t block_size_N,
    int64_t block_size_K,
    int64_t buffer_size_per_thread,
    const func_t& scale_offset_per_block) {
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);

  const bool use_brgemm = can_use_brgemm<packed_t>(M);
  const int64_t packed_K = get_row_size<packed_t>(K);

  // parallel on [MB, NB]
  AT_DISPATCH_BOOL(bias != nullptr, has_bias, [&] {
    parallel_2d(MB, NB, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
      int tid = get_thread_num();
      scalar_t* __restrict__ Btmp = buffer + tid * buffer_size_per_thread;
      float* __restrict__ Ctmp = (float*)((void*)(Btmp + MAX_CACHE_BLOCK_SIZE * BLOCK_N * K));

      loop_2d<packed_t>(mb0, mb1, nb0, nb1, BLOCK_N * K, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
        const param_t* scale_ptr = scales2 + scale_offset_per_block(nb);

        int64_t mb_start = mb * BLOCK_M;
        int64_t mb_size = std::min(M - mb_start, BLOCK_M);
        int64_t nb_start = nb * BLOCK_N;
        int64_t nb_size = std::min(N - nb_start, BLOCK_N);

        // only do unpacking for the first row
        bool do_unpack = (mb == mb0);

        tinygemm_kernel<scalar_t, packed_t, param_t, has_bias>(
            /*   A            */ mat1 + mb_start * mat1_strideM,
            /*   B            */ mat2 + nb_start * packed_K,  // nb * BLOCK_N * K
            /*   C            */ out + mb_start * out_strideM + nb_start,
            /*   Btmp         */ Btmp + nb_offset * BLOCK_N * K,
            /*   Ctmp         */ Ctmp,
            /*   scale        */ scale_ptr,
            /*   bias         */ bias + nb_start,
            /*   M            */ mb_size,
            /*   N            */ nb_size,
            /*   K            */ K,
            /*   lda          */ mat1_strideM,
            /*   ldb          */ nb_size,
            /*   ldc          */ out_strideM,
            /*   brg          */ use_brgemm,
            /*   block_size_K */ block_size_K,
            /*   do_unpack    */ do_unpack);
      });

      if (use_brgemm) {
        at::native::cpublas::brgemm_release();
      }
    });
  });
}

template <typename scalar_t, typename packed_t>
void fp8_per_tensor_scaled_mm_kernel_impl(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ mat1,
    const packed_t* __restrict__ mat2,
    const float scale2,
    const float* __restrict__ bias,
    scalar_t* __restrict__ buffer,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t mat1_strideM,
    int64_t out_strideM,
    int64_t buffer_size_per_thread) {
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);

  const bool use_brgemm = can_use_brgemm<packed_t>(M);
  const int64_t packed_K = get_row_size<packed_t>(K);

  // parallel on [MB, NB]
  AT_DISPATCH_BOOL(bias != nullptr, has_bias, [&] {
    parallel_2d(MB, NB, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
      int tid = get_thread_num();
      scalar_t* __restrict__ Btmp = buffer + tid * buffer_size_per_thread;
      float* __restrict__ Ctmp = (float*)((void*)(Btmp + MAX_CACHE_BLOCK_SIZE * BLOCK_N * K));

      loop_2d<packed_t>(mb0, mb1, nb0, nb1, BLOCK_N * K, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
        int64_t mb_start = mb * BLOCK_M;
        int64_t mb_size = std::min(M - mb_start, BLOCK_M);
        int64_t nb_start = nb * BLOCK_N;
        int64_t nb_size = std::min(N - nb_start, BLOCK_N);

        // only do unpacking for the first row
        bool do_unpack = (mb == mb0);

        tinygemm_kernel2<scalar_t, packed_t, has_bias>(
            /*   A         */ mat1 + mb_start * mat1_strideM,
            /*   B         */ mat2 + nb_start * packed_K,
            /*   C         */ out + mb_start * out_strideM + nb_start,
            /*   Btmp      */ Btmp + nb_offset * BLOCK_N * K,
            /*   Ctmp      */ Ctmp,
            /*   scale     */ scale2,
            /*   bias      */ has_bias ? bias + nb_start : nullptr,
            /*   M         */ mb_size,
            /*   N         */ nb_size,
            /*   K         */ K,
            /*   lda       */ mat1_strideM,
            /*   ldb       */ nb_size,
            /*   ldc       */ out_strideM,
            /*   brg       */ use_brgemm,
            /*   do_unpack */ do_unpack);
      });
      if (use_brgemm) {
        at::native::cpublas::brgemm_release();
      }
    });
  });
}

}  // anonymous namespace

// tinygemm interface
template <typename scalar_t>
void tinygemm_kernel(
    const scalar_t* __restrict__ A,
    const at::Float8_e4m3fn* __restrict__ B,
    scalar_t* __restrict__ C,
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
    int64_t block_size_K,
    bool do_unpack) {
  if (Bbias != nullptr) {
    tinygemm_kernel<scalar_t, at::Float8_e4m3fn, float, true>(
        A, B, C, Btmp, Ctmp, scale, Bbias, M, N, K, lda, ldb, ldc, brg, block_size_K, do_unpack);
    return;
  }
  tinygemm_kernel<scalar_t, at::Float8_e4m3fn, float, false>(
      A, B, C, Btmp, Ctmp, scale, nullptr, M, N, K, lda, ldb, ldc, brg, block_size_K, do_unpack);
}

// tinygemm interface: per tensor quantization
template <typename scalar_t>
void tinygemm_kernel(
    const scalar_t* __restrict__ A,
    const at::Float8_e4m3fn* __restrict__ B,
    scalar_t* __restrict__ C,
    scalar_t* __restrict__ Btmp,
    float* __restrict__ Ctmp,
    const float* __restrict__ bias,
    const float scale2,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t lda,
    int64_t ldb,
    int64_t ldc,
    bool brg,
    bool do_unpack) {
  AT_DISPATCH_BOOL(bias != nullptr, has_bias, [&] {
    tinygemm_kernel2<scalar_t, at::Float8_e4m3fn, has_bias>(
        A, B, C, Btmp, Ctmp, scale2, bias, M, N, K, lda, ldb, ldc, brg, do_unpack);
  });
}

#define INSTANTIATE_TINYGEMM_TEMPLATE(TYPE_A, TYPE_B, TYPE_S) \
  template void tinygemm_kernel<TYPE_A>(                      \
      const TYPE_A* __restrict__ A,                           \
      const TYPE_B* __restrict__ B,                           \
      TYPE_A* __restrict__ C,                                 \
      TYPE_A* __restrict__ Btmp,                              \
      float* __restrict__ Ctmp,                               \
      const float* __restrict__ Bbias,                        \
      const TYPE_S* __restrict__ scale,                       \
      int64_t M,                                              \
      int64_t N,                                              \
      int64_t K,                                              \
      int64_t lda,                                            \
      int64_t ldb,                                            \
      int64_t ldc,                                            \
      bool brg,                                               \
      int64_t block_size_K,                                   \
      bool do_unpack)

INSTANTIATE_TINYGEMM_TEMPLATE(at::BFloat16, at::Float8_e4m3fn, float);
INSTANTIATE_TINYGEMM_TEMPLATE(at::Half, at::Float8_e4m3fn, float);

#define INSTANTIATE_TINYGEMM_TEMPLATE_PER_TENSOR(TYPE) \
  template void tinygemm_kernel<TYPE>(                 \
      const TYPE* __restrict__ A,                      \
      const at::Float8_e4m3fn* __restrict__ B,         \
      TYPE* __restrict__ C,                            \
      TYPE* __restrict__ Btmp,                         \
      float* __restrict__ Ctmp,                        \
      const float* __restrict__ bias,                  \
      float scale,                                     \
      int64_t M,                                       \
      int64_t N,                                       \
      int64_t K,                                       \
      int64_t lda,                                     \
      int64_t ldb,                                     \
      int64_t ldc,                                     \
      bool brg,                                        \
      bool do_unpack)

INSTANTIATE_TINYGEMM_TEMPLATE_PER_TENSOR(at::BFloat16);
INSTANTIATE_TINYGEMM_TEMPLATE_PER_TENSOR(at::Half);

at::Tensor fp8_w8a16_scaled_mm_cpu(
    at::Tensor& mat1,
    at::Tensor& mat2,
    at::Tensor& scales2,
    std::vector<int64_t> block_size,
    const std::optional<at::Tensor>& bias,
    at::ScalarType out_dtype,
    bool is_vnni) {
  auto packed_w = is_vnni ? mat2 : convert_weight_packed(mat2);

  CHECK_LAST_DIM_CONTIGUOUS_INPUT(mat1);
  CHECK_INPUT(mat2);
  CHECK_INPUT(scales2);
  TORCH_CHECK(scales2.scalar_type() == at::kFloat, "fp8_scaled_mm_cpu: expect scales2 to be float32.");

  int64_t M = mat1.size(0);
  int64_t N = mat2.size(0);
  int64_t K = mat2.size(1);

  CHECK_EQ(mat1.size(1), K);
  CHECK_DIM(2, mat1);
  CHECK_DIM(2, mat2);

  TORCH_CHECK(block_size.size() == 2, "fp8_scaled_mm_cpu: expect block_size.size() to be 2.");
  int64_t block_size_N = block_size[0];
  int64_t block_size_K = block_size[1];

  constexpr int64_t BLOCK_N = block_size_n();
  TORCH_CHECK(block_size_N % BLOCK_N == 0, "fp8_scaled_mm_cpu: expect block_size_N to be multiples of BLOCK_N");
  TORCH_CHECK(block_size_K == BLOCK_K, "fp8_scaled_mm_cpu: expect block_size_K equals to BLOCK_K");
  CHECK_EQ(scales2.size(0), div_up(N, block_size_N));
  CHECK_EQ(scales2.size(1), div_up(K, block_size_K));

  const auto st = mat1.scalar_type();
  TORCH_CHECK(st == at::kBFloat16 || st == at::kHalf, "fp8_scaled_mm_cpu: expect A to be bfloat16 or half.");
  TORCH_CHECK(st == out_dtype, "fp8_scaled_mm_cpu: expect A has same dtype with out_dtype.");
  TORCH_CHECK(mat2.scalar_type() == at::kFloat8_e4m3fn, "fp8_scaled_mm_cpu: expect mat2 to be fp8_e4m3.");
  TORCH_CHECK(scales2.scalar_type() == at::kFloat, "fp8_scaled_mm_cpu: expect scales to be float32.");
  auto out = at::empty({M, N}, mat1.options().dtype(out_dtype));

  constexpr int64_t BLOCK_M = block_size_m();
  int num_threads = at::get_num_threads();
  int64_t size_per_thread = MAX_CACHE_BLOCK_SIZE * BLOCK_N * K + BLOCK_M * BLOCK_N * 2;
  auto buffer = at::empty({num_threads, size_per_thread}, mat1.options());
  const float* bias_ptr = nullptr;
  if (bias.has_value()) {
    CHECK_EQ(bias.value().size(0), N);
    bias_ptr = bias.value().data_ptr<float>();
  }

  AT_DISPATCH_REDUCED_FLOATING_TYPES(out_dtype, "fp8_scaled_mm_kernel_impl", [&] {
    // used for lambda computing scale offset for each block
    //   fp8 block gemm sale shape: [N/128, K/128]
    //   for each block: [1, K/128]
    const int64_t scale_size_K = div_up(K, block_size_K);
    const int64_t blocks_n_per_group = block_size_N / BLOCK_N;

    fp8_scaled_mm_kernel_impl<scalar_t, at::Float8_e4m3fn, float>(
        out.data_ptr<scalar_t>(),
        mat1.data_ptr<scalar_t>(),
        packed_w.data_ptr<at::Float8_e4m3fn>(),
        scales2.data_ptr<float>(),
        bias_ptr,
        buffer.data_ptr<scalar_t>(),
        M,
        N,
        K,
        mat1.stride(0),
        out.stride(0),
        block_size_N,
        block_size_K,
        buffer.size(-1),
        [&](int64_t nb) { return (nb / blocks_n_per_group) * scale_size_K; });
  });

  return out;
}

static bool use_fp8_brgemm() {
#if defined(CPU_CAPABILITY_AMX_FP8) && defined(CPUBLAS_BRGEMM_F8F8F32)
  return CPU_DISPATCH_ISA([&] {
    if constexpr (isa == CpuIsa::AMX_FP8) {
      static const bool available = at::native::cpublas::could_pack(at::kFloat8_e4m3fn);
      return available;
    }
    return false;
  });
#else
  return false;
#endif
}

std::tuple<at::Tensor, at::Tensor> fp8_linear_prepack_cpu(
    at::Tensor& weight, const at::Tensor& scales, std::vector<int64_t> block_size, bool weight_only) {
  CHECK_INPUT(weight);
  TORCH_CHECK(weight.dim() == 2 && weight.scalar_type() == at::kFloat8_e4m3fn, "Expected a 2D E4M3 weight");
  const auto n = weight.size(0), k = weight.size(1);
  TORCH_CHECK(n >= TILE_N && k > 0 && scales.is_cpu(), "Expected FP8 weight N >= 16, positive K and CPU scales");
  TORCH_CHECK(block_size.empty() || block_size.size() == 2, "Expected [block_n, block_k] or per-tensor scales");
  const int64_t group_n = block_size.empty() ? n : block_size[0];
  const int64_t group_k = block_size.empty() ? k : block_size[1];
  TORCH_CHECK(group_n > 0 && group_k > 0, "FP8 scale group sizes must be positive");
  const int64_t groups = div_up(k, group_k);
  TORCH_CHECK(
      block_size.empty() ? scales.numel() == 1
                         : scales.dim() == 2 && scales.size(0) == div_up(n, group_n) && scales.size(1) == groups,
      "Unexpected FP8 weight scale shape");
  constexpr int64_t bn = block_size_n();
  int64_t bk = std::min<int64_t>(128, group_k);
  while (k % bk != 0) {
    bk /= 2;
  }
  if (weight_only || !use_fp8_brgemm() || n % bn || k % group_k || bk % 4 || group_k % bk) {
    return {convert_weight_packed(weight), scales.to(at::kFloat).contiguous()};
  }

  // Transpose whole VNNI4 lanes instead of copying four individual FP8 values.
  auto aligned = weight.storage_offset() % 4 == 0 ? weight : weight.clone();
  auto packed = aligned.view(at::kInt).view({n / bn, bn, k / 4}).transpose(1, 2).contiguous();
  auto rows = scales.to(at::kFloat).reshape({-1, groups}).repeat_interleave(std::min(group_n, n), 0).narrow(0, 0, n);
  return {
      packed.view(at::kFloat8_e4m3fn).view({n / bn, k / bk, bk, bn}),
      rows.view({n / bn, bn, groups}).transpose(1, 2).contiguous()};
}

at::Tensor fp8_per_tensor_scaled_mm_cpu(
    at::Tensor& mat1,
    at::Tensor& mat2,
    at::Tensor& scales2,
    const std::optional<at::Tensor>& bias,
    at::ScalarType out_dtype,
    bool is_vnni) {
  auto packed_w = is_vnni ? mat2 : convert_weight_packed(mat2);

  CHECK_INPUT(mat1);
  CHECK_INPUT(mat2);
  CHECK_INPUT(scales2);

  const int64_t M = mat1.size(0);
  const int64_t N = mat2.size(0);
  const int64_t K = mat2.size(1);

  CHECK_EQ(mat1.size(1), K);
  CHECK_DIM(2, mat1);
  CHECK_DIM(2, mat2);

  const auto st = mat1.scalar_type();
  // only the bf16 micro-kernels are implemented
  TORCH_CHECK(st == at::kBFloat16 || st == at::kHalf, "fp8_per_tensor_scaled_mm_cpu: expect A to be bfloat16 or half.");
  TORCH_CHECK(st == out_dtype, "fp8_per_tensor_scaled_mm_cpu: expect A has same dtype with out_dtype.");
  TORCH_CHECK(mat2.scalar_type() == at::kFloat8_e4m3fn, "fp8_per_tensor_scaled_mm_cpu: expect mat2 to be fp8_e4m3.");
  TORCH_CHECK(scales2.scalar_type() == at::kFloat, "fp8_per_tensor_scaled_mm_cpu: expect scales2 to be float32.");
  TORCH_CHECK(scales2.numel() == 1, "fp8_per_tensor_scaled_mm_cpu: expect scales2 to have one element.");

  auto out = at::empty({M, N}, mat1.options().dtype(out_dtype));
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();
  int num_threads = at::get_num_threads();
  int64_t size_per_thread = MAX_CACHE_BLOCK_SIZE * BLOCK_N * K + BLOCK_M * BLOCK_N * 2;
  auto buffer = at::empty({num_threads, size_per_thread}, mat1.options());
  const float* bias_ptr = nullptr;
  if (bias.has_value()) {
    CHECK_EQ(bias.value().size(0), N);
    bias_ptr = bias.value().data_ptr<float>();
  }

  const float scale_val = scales2.item<float>();
  AT_DISPATCH_REDUCED_FLOATING_TYPES(out_dtype, "fp8_per_tensor_scaled_mm_kernel_impl", [&] {
    fp8_per_tensor_scaled_mm_kernel_impl<scalar_t, at::Float8_e4m3fn>(
        out.data_ptr<scalar_t>(),
        mat1.data_ptr<scalar_t>(),
        packed_w.data_ptr<at::Float8_e4m3fn>(),
        scale_val,
        bias_ptr,
        buffer.data_ptr<scalar_t>(),
        M,
        N,
        K,
        mat1.stride(0),
        out.stride(0),
        buffer.size(-1));
  });

  return out;
}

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
      std::memset(y_buf, 0, m_size * block_n * sizeof(float));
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

template <typename scalar_t>
std::tuple<at::Tensor, at::Tensor> quantize_fp8_rows(const at::Tensor& input, const std::optional<at::Tensor>& scale) {
  const int64_t row_size = input.size(1);
  const int64_t num_rows = input.size(0);
  const int64_t stride = input.stride(0);
  auto quant = at::empty(input.sizes(), input.options().dtype(at::kFloat8_e4m3fn));
  auto scales = scale ? scale->to(at::kFloat) : at::empty({num_rows}, input.options().dtype(at::kFloat));
  const auto* src = input.data_ptr<scalar_t>();
  auto* dst = quant.data_ptr<at::Float8_e4m3fn>();
  auto* scale_data = scales.data_ptr<float>();
  const float inv_scale = scale && *scale_data != 0.f ? 1.f / *scale_data : 0.f;
  at::parallel_for(0, num_rows, 1, [&](int64_t start, int64_t end) {
    for (int64_t i = start; i < end; ++i) {
      if (scale) {
        quantize_row_fp8_scaled<CpuIsa::AMX_FP8>(dst + i * row_size, inv_scale, src + i * stride, row_size);
      } else {
        quantize_row_fp8<CpuIsa::AMX_FP8>(dst + i * row_size, scale_data[i], src + i * stride, row_size);
      }
    }
  });
  return {quant, scales};
}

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
  auto rows = act.reshape({-1, act.size(-1)});
  if (rows.stride(1) != 1) {
    rows = rows.contiguous();
  }
  auto [input, scales] = AT_DISPATCH_REDUCED_FLOATING_TYPES_AND(
      at::kFloat, act.scalar_type(), "fp8_quant", [&] { return quantize_fp8_rows<scalar_t>(rows, act_scales); });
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
}  // anonymous namespace
#endif

at::Tensor fp8_scaled_mm_cpu(
    at::Tensor& mat1,
    at::Tensor& mat2,
    at::Tensor& scales2,
    std::vector<int64_t> block_size,
    const std::optional<at::Tensor>& bias,
    at::ScalarType out_dtype,
    bool is_vnni,
    const std::optional<at::Tensor>& input_scale) {
  TORCH_CHECK(mat1.dim() > 0 && mat1.size(-1) > 0, "FP8 linear requires a positive input feature dimension.");
  TORCH_CHECK(mat2.dim() == 2 || mat2.dim() == 4, "Expected 2D or packed 4D FP8 weights");
  TORCH_CHECK(
      block_size.empty() || (block_size.size() == 2 && block_size[0] > 0 && block_size[1] > 0),
      "Expected positive FP8 block sizes");
  auto weight = mat2;
  auto scales = scales2;
  if (!is_vnni) {
    std::tie(weight, scales) = fp8_linear_prepack_cpu(mat2, scales2, block_size, false);
  }
  auto sizes = mat1.sizes().vec();
  sizes.back() = weight.dim() == 4 ? weight.size(0) * weight.size(3) : weight.size(0);
  auto bias_f = bias;
  if (bias) {
    TORCH_CHECK(bias->is_cpu() && bias->dim() == 1 && bias->numel() == sizes.back(), "Expected FP8 bias of shape [N]");
    bias_f = bias->to(at::kFloat).contiguous();
  }
  // Fused consumers may require VNNI2 even when AMX-FP8 is available.
  if (weight.dim() == 4) {
#if defined(CPU_CAPABILITY_AMX_FP8) && defined(CPUBLAS_BRGEMM_F8F8F32)
    TORCH_CHECK(use_fp8_brgemm(), "VNNI4 FP8 weights require AMX-FP8 and FP8 BRGEMM");
    TORCH_CHECK(!input_scale || (input_scale->is_cpu() && input_scale->numel() == 1), "Expected one CPU input scale");
    return fp8_w8a8_gemm(mat1, weight, scales, input_scale, bias_f, out_dtype);
#else
    TORCH_CHECK(false, "This build does not support VNNI4 FP8 weights");
#endif
  }
  if (mat1.numel() == 0) {
    return at::empty(sizes, mat1.options().dtype(out_dtype));
  }
  auto input = mat1.reshape({-1, mat1.size(-1)});
  if (block_size.empty()) {
    input = input.contiguous();
    return fp8_per_tensor_scaled_mm_cpu(input, weight, scales, bias_f, out_dtype, true).view(sizes);
  }
  return fp8_w8a16_scaled_mm_cpu(input, weight, scales, block_size, bias_f, out_dtype, true).view(sizes);
}
