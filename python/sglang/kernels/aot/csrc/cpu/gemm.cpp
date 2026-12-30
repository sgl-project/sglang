#include "gemm.h"

#include "common.h"
#include "vec.h"
#include "workspace.h"

namespace {

// packed   layout:
//   quants {N, K}  int8_t
//   comp   {N}     int32_t
template <int BLOCK_N>
inline void s8s8_compensation(int8_t* __restrict__ packed, int K) {
#if defined(CPU_CAPABILITY_AVX512)
  constexpr int COLS = BLOCK_N / 16;
  __m512i vcomp[COLS];

  for (int col = 0; col < COLS; ++col) {
    vcomp[col] = _mm512_setzero_si512();
  }

  const int64_t offset = BLOCK_N * K;
  const __m512i off = _mm512_set1_epi8(static_cast<char>(0x80));
  for (int k = 0; k < K / 4; ++k) {
    for (int col = 0; col < COLS; ++col) {
      __m512i vb = _mm512_loadu_si512((const __m512i*)(packed + k * BLOCK_N * 4 + col * 64));
      vcomp[col] = _mm512_dpbusd_epi32(vcomp[col], off, vb);
    }
  }

  for (int col = 0; col < COLS; ++col) {
    _mm512_storeu_si512((__m512i*)(packed + offset + col * 64), vcomp[col]);
  }
#else
  TORCH_CHECK(false, "s8s8_compensation not implemented!");
#endif
}

// convert to vnni format
// from [N, K] to [K/2, N, 2] for bfloat16 and float16
template <typename packed_t>
inline void pack_vnni(packed_t* __restrict__ packed, const packed_t* __restrict__ weight, int N, int K) {
  const int VNNI_BLK = 2;
  for (int n = 0; n < N; ++n) {
    for (int k = 0; k < K / VNNI_BLK; ++k) {
      for (int d = 0; d < VNNI_BLK; ++d) {
        packed[k * N * VNNI_BLK + n * VNNI_BLK + d] = weight[n * K + k * VNNI_BLK + d];
      }
    }
  }
}

template <>
inline void pack_vnni<int8_t>(int8_t* __restrict__ packed, const int8_t* __restrict__ weight, int N, int K) {
  constexpr int BLOCK_N = block_size_n();
  TORCH_CHECK(N == BLOCK_N);

  const int VNNI_BLK = 4;
  for (int n = 0; n < N; ++n) {
    for (int k = 0; k < K / VNNI_BLK; ++k) {
      for (int d = 0; d < VNNI_BLK; ++d) {
        packed[k * N * VNNI_BLK + n * VNNI_BLK + d] = weight[n * K + k * VNNI_BLK + d];
      }
    }
  }
  s8s8_compensation<BLOCK_N>(packed, K);
}

// uint8_t: mxfp4 or int4
// pack to vnni2 format as they are computed with bfloat16
//
// from [N, K'/2, 2] to [K'/2, N, 2], view 2x int4 as unit8:
// from [N,    K   ] to [K,    N   ] where K = K'/2
//
template <>
inline void pack_vnni<uint8_t>(uint8_t* __restrict__ packed, const uint8_t* __restrict__ weight, int N, int K) {
  constexpr int BLOCK_N = block_size_n();

  uint8_t unpacked[2 * BLOCK_N];

  // 32-way pack (align with BLOCK_N), faster for avx512 unpacking
  //
  // for a range of (64):
  //   {0, 1, 2, ..., 63}
  //
  // original format:
  //   { 1|0,  3|2, ..., 63|62}
  //
  // packed format:
  //   {32|0, 31|1, ..., 63|31}
  //
  for (int k = 0; k < K; ++k) {
    // unpack first
    for (int n = 0; n < N; ++n) {
      uint8_t value = weight[n * K + k];
      unpacked[n * 2 + 0] = value & 0xF;  // lower 4 bits
      unpacked[n * 2 + 1] = value >> 4;   // higher 4 bits
    }
    // re-pack to 32-way
    for (int n = 0; n < N; ++n) {
      packed[k * N + n] = (unpacked[n + BLOCK_N] << 4) | unpacked[n];
    }
  }
}

template <typename scalar_t, bool has_bias>
inline void scalar_sigmoid_and_mul(
    scalar_t* __restrict__ out,
    const float* __restrict__ input,
    const float* __restrict__ bias,
    const scalar_t* __restrict__ mul,
    int SIZE) {
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  // scalar sigmoid
  fVec X;
  if constexpr (has_bias) {
    assert(bias != nullptr);
    X = fVec(input[0] + bias[0]);
  } else {
    X = fVec(input[0]);
  }
  X = fast_sigmoid(X);

  // vec mul
  constexpr int kVecSize = bVec::size();
  for (int d = 0; d < SIZE; d += kVecSize) {
    auto [m_fvec0, m_fvec1] = load_float_vec2(mul + d);
    bVec out_vec = convert_from_float_ext<scalar_t>(m_fvec0 * X, m_fvec1 * X);
    out_vec.store(out + d);
  }
}

template <typename scalar_t, typename out_t, bool has_bias, int BLOCK_M, int BLOCK_N>
struct tinygemm_kernel_nn {
  static inline void apply(
      const scalar_t* __restrict__ A,
      const scalar_t* __restrict__ B,
      out_t* __restrict__ C,
      const float* __restrict__ bias,
      int64_t K,
      int64_t lda,
      int64_t ldb,
      int64_t ldc) {
    TORCH_CHECK(false, "tinygemm_kernel_nn: scalar path not implemented!");
  }
};

template <typename scalar_t, typename out_t, bool has_bias, int BLOCK_M>
struct tinygemm_kernel_nn_remainder {
  static inline void apply(
      const scalar_t* __restrict__ A,
      const scalar_t* __restrict__ B,
      out_t* __restrict__ C,
      const float* __restrict__ bias,
      int64_t N,
      int64_t K,
      int64_t lda,
      int64_t ldb,
      int64_t ldc) {
    TORCH_CHECK(false, "tinygemm_kernel_nn_remainder: scalar path not implemented!");
  }
};

#if defined(CPU_CAPABILITY_AVX512)
template <typename out_t, bool has_bias, int BLOCK_M, int BLOCK_N>
struct tinygemm_kernel_nn<at::BFloat16, out_t, has_bias, BLOCK_M, BLOCK_N> {
  static inline void apply(
      const at::BFloat16* __restrict__ A,
      const at::BFloat16* __restrict__ B,
      out_t* __restrict__ C,
      const float* __restrict__ bias,
      int64_t K,
      int64_t lda,
      int64_t ldb,
      int64_t ldc) {
    constexpr int ROWS = BLOCK_M;
    constexpr int COLS = BLOCK_N / 16;

    // prefetch distance (in K2 steps = 2 BF16 elements)
    constexpr int PREFETCH_SIZE_K = 16;

    __m512bh va;
    __m512bh vb[COLS];
    __m512 vc[ROWS * COLS];

    auto loadc = [&](auto i) {
      constexpr int col = i % COLS;
      if constexpr (has_bias) {
        vc[i] = _mm512_loadu_ps(bias + col * 16);
      } else {
        vc[i] = _mm512_setzero_ps();
      }
    };
    Unroll<ROWS * COLS>{}(loadc);

    const int64_t K2 = K >> 1;
    const int64_t lda2 = lda >> 1;
    const int64_t ldb2 = ldb;  // ldb * 2 >> 1;
    const float* a_ptr = reinterpret_cast<const float*>(A);
    const float* b_ptr = reinterpret_cast<const float*>(B);

    auto compute_acc = [&](__m512* acc, int64_t k) {
      auto step = [&](auto i) {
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
        acc[i] = _mm512_dpbf16_ps(acc[i], va, vb[col]);
      };
      Unroll<ROWS * COLS>{}(step);
    };

    if constexpr (ROWS <= 2) {
      // 2-way K unroll with independent accumulators to hide vdpbf16ps latency for M = 1, 2.
      __m512 vc2[ROWS * COLS];
      auto zero_vc2 = [&](auto i) { vc2[i] = _mm512_setzero_ps(); };
      Unroll<ROWS * COLS>{}(zero_vc2);

      int64_t k = 0;
      for (; k + 1 < K2; k += 2) {
        compute_acc(vc, k);
        compute_acc(vc2, k + 1);
      }
      if (k < K2) {
        compute_acc(vc, k);
      }
      auto merge_vc2 = [&](auto i) { vc[i] = _mm512_add_ps(vc[i], vc2[i]); };
      Unroll<ROWS * COLS>{}(merge_vc2);
    } else {
      for (int64_t k = 0; k < K2; ++k) {
        compute_acc(vc, k);
      }
    }

    auto storec = [&](auto i) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;
      if constexpr (std::is_same_v<out_t, float>) {
        _mm512_storeu_ps(C + row * ldc + col * 16, vc[i]);
      } else if constexpr (COLS % 2 == 0) {
        if constexpr (col % 2 == 0) {
          _mm512_storeu_si512(
              reinterpret_cast<__m512i*>(C + row * ldc + col * 16),
              (__m512i)(_mm512_cvtne2ps_pbh(vc[row * COLS + col + 1], vc[row * COLS + col])));
        }
      } else {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(C + row * ldc + col * 16), (__m256i)(_mm512_cvtneps_pbh(vc[i])));
      }
    };
    Unroll<ROWS * COLS>{}(storec);
  }
};

template <typename out_t, bool has_bias, int BLOCK_M>
struct tinygemm_kernel_nn_remainder<at::BFloat16, out_t, has_bias, BLOCK_M> {
  static inline void apply(
      const at::BFloat16* __restrict__ A,
      const at::BFloat16* __restrict__ B,
      out_t* __restrict__ C,
      const float* __restrict__ bias,
      int64_t N,
      int64_t K,
      int64_t lda,
      int64_t ldb,
      int64_t ldc) {
    // Fast dot-product path when N == 1 and B is contiguous along K (ldb == 1): 32 BF16/iter.
    if (N == 1 && ldb == 1) {
      __m512 vacc[BLOCK_M];
      auto zero = [&](auto row) { vacc[row] = _mm512_setzero_ps(); };
      Unroll<BLOCK_M>{}(zero);
      int64_t k = 0;
      for (; k <= K - 32; k += 32) {
        __m512bh vb = (__m512bh)_mm512_loadu_si512(B + k);
        auto step = [&](auto row) {
          __m512bh va = (__m512bh)_mm512_loadu_si512(A + row * lda + k);
          vacc[row] = _mm512_dpbf16_ps(vacc[row], va, vb);
        };
        Unroll<BLOCK_M>{}(step);
      }
      auto finish = [&](auto row) {
        float sum = _mm512_reduce_add_ps(vacc[row]);
        for (int64_t kk = k; kk < K; ++kk) {
          sum += static_cast<float>(A[row * lda + kk]) * static_cast<float>(B[kk]);
        }
        if constexpr (has_bias) {
          sum += bias[0];
        }
        C[row * ldc] = static_cast<out_t>(sum);
      };
      Unroll<BLOCK_M>{}(finish);
      return;
    }

    const __mmask16 mask = static_cast<__mmask16>((1U << N) - 1);
    __m512 vc[BLOCK_M];

    auto loadc = [&](auto row) {
      if constexpr (has_bias) {
        vc[row] = _mm512_maskz_loadu_ps(mask, bias);
      } else {
        vc[row] = _mm512_setzero_ps();
      }
    };
    Unroll<BLOCK_M>{}(loadc);

    const int64_t K2 = K >> 1;
    const int64_t lda2 = lda >> 1;
    const int64_t ldb2 = ldb;
    const float* a_ptr = reinterpret_cast<const float*>(A);
    const float* b_ptr = reinterpret_cast<const float*>(B);

    for (int64_t k = 0; k < K2; ++k) {
      __m512bh vb = (__m512bh)(_mm512_maskz_loadu_epi32(mask, b_ptr + k * ldb2));
      auto compute = [&](auto row) {
        __m512bh va = (__m512bh)(_mm512_set1_ps(a_ptr[row * lda2 + k]));
        vc[row] = _mm512_dpbf16_ps(vc[row], va, vb);
      };
      Unroll<BLOCK_M>{}(compute);
    }

    auto storec = [&](auto row) {
      if constexpr (std::is_same_v<out_t, float>) {
        _mm512_mask_storeu_ps(C + row * ldc, mask, vc[row]);
      } else {
        _mm256_mask_storeu_epi16(
            reinterpret_cast<__m256i*>(C + row * ldc), mask, (__m256i)(_mm512_cvtneps_pbh(vc[row])));
      }
    };
    Unroll<BLOCK_M>{}(storec);
  }
};
#endif

#define LAUNCH_TINYGEMM_KERNEL_NN(MB_SIZE, NB_SIZE)                       \
  tinygemm_kernel_nn<scalar_t, out_t, has_bias, MB_SIZE, NB_SIZE>::apply( \
      A + mb_start * lda,                                                 \
      B + nb_start * 2,                                                   \
      C + mb_start * ldc + nb_start,                                      \
      has_bias ? bias + nb_start : nullptr,                               \
      K,                                                                  \
      lda,                                                                \
      ldb,                                                                \
      ldc);

#define LAUNCH_TINYGEMM_KERNEL_NN_ROW(MB_SIZE) \
  case ((MB_SIZE) << 4 | 1):                   \
    LAUNCH_TINYGEMM_KERNEL_NN(MB_SIZE, 16);    \
    break;                                     \
  case ((MB_SIZE) << 4 | 2):                   \
    LAUNCH_TINYGEMM_KERNEL_NN(MB_SIZE, 32);    \
    break;                                     \
  case ((MB_SIZE) << 4 | 3):                   \
    LAUNCH_TINYGEMM_KERNEL_NN(MB_SIZE, 48);    \
    break;                                     \
  case ((MB_SIZE) << 4 | 4):                   \
    LAUNCH_TINYGEMM_KERNEL_NN(MB_SIZE, 64);    \
    break;

#define LAUNCH_TINYGEMM_KERNEL_NN_REMAINDER(MB_SIZE)                       \
  tinygemm_kernel_nn_remainder<scalar_t, out_t, has_bias, MB_SIZE>::apply( \
      A + mb_start * lda,                                                  \
      B + (nb_start + n_full) * 2,                                         \
      C + mb_start * ldc + nb_start + n_full,                              \
      has_bias ? bias + nb_start + n_full : nullptr,                       \
      n_rem,                                                               \
      K,                                                                   \
      lda,                                                                 \
      ldb,                                                                 \
      ldc);

// Zero-pad a VNNI-2 tail weight block [K/2, n_tail, 2] into [K/2, pad_n, 2] for AMX brgemm.
template <typename scalar_t>
inline void pad_vnni2_tail_block(
    scalar_t* __restrict__ dst, const scalar_t* __restrict__ src, int64_t n_tail, int64_t pad_n, int64_t K) {
  const int64_t K2 = K >> 1;
  const int64_t copy_elems = n_tail * 2;
  const int64_t zero_elems = (pad_n - n_tail) * 2;
  for (int64_t k = 0; k < K2; ++k) {
    scalar_t* drow = dst + k * pad_n * 2;
    const scalar_t* srow = src + k * n_tail * 2;
    std::memcpy(drow, srow, copy_elems * sizeof(scalar_t));
    std::memset(drow + copy_elems, 0, zero_elems * sizeof(scalar_t));
  }
}

template <typename scalar_t, typename out_t, bool has_bias>
inline void brgemm_padded_tail(
    const scalar_t* __restrict__ A,
    const scalar_t* __restrict__ B_pad,
    out_t* __restrict__ C,
    float* __restrict__ Ctmp,
    const float* __restrict__ bias,
    int64_t M,
    int64_t N,
    int64_t pad_n,
    int64_t K,
    int64_t lda,
    int64_t ldc) {
  constexpr int64_t BLOCK_N = block_size_n();
  at::native::cpublas::brgemm(M, pad_n, K, lda, pad_n, BLOCK_N, /* add_C */ false, A, B_pad, Ctmp);
  if constexpr (std::is_same_v<out_t, float>) {
    for (int64_t m = 0; m < M; ++m) {
      float* dst = C + m * ldc;
      const float* src = Ctmp + m * BLOCK_N;
      if constexpr (has_bias) {
        for (int64_t n = 0; n < N; ++n) {
          dst[n] = src[n] + bias[n];
        }
      } else {
        std::memcpy(dst, src, N * sizeof(float));
      }
    }
  } else {
    BrgemmPostOp<out_t, PostOpScale::None, has_bias>::apply(C, Ctmp, nullptr, bias, M, N, ldc, BLOCK_N);
  }
}

template <typename scalar_t, typename out_t, bool has_bias>
void tinygemm_kernel(
    const scalar_t* __restrict__ A,
    const scalar_t* __restrict__ B,
    out_t* __restrict__ C,
    float* __restrict__ Ctmp,
    const float* __restrict__ bias,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t lda,
    int64_t ldb,
    int64_t ldc,
    bool brg) {
  if (brg) {
    brgemm_with_post_op<out_t, PostOpScale::None, has_bias>(A, B, C, Ctmp, nullptr, bias, M, N, K, lda, ldb, ldc);
    return;
  }

  // pattern: 1-4-16, N = 1..64 (16-col chunks + optional 1..15 masked tail)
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
      int64_t n_full = (nb_size / 16) * 16;
      int64_t n_rem = nb_size - n_full;

      if (n_full > 0) {
        switch ((mb_size << 4) | (n_full >> 4)) {
          LAUNCH_TINYGEMM_KERNEL_NN_ROW(1)
          LAUNCH_TINYGEMM_KERNEL_NN_ROW(2)
          LAUNCH_TINYGEMM_KERNEL_NN_ROW(3)
          LAUNCH_TINYGEMM_KERNEL_NN_ROW(4)
          default:
            TORCH_CHECK(false, "Unexpected block size, ", mb_size, " x ", n_full);
        }
      }

      if (n_rem > 0) {
        switch (mb_size) {
          case 1:
            LAUNCH_TINYGEMM_KERNEL_NN_REMAINDER(1);
            break;
          case 2:
            LAUNCH_TINYGEMM_KERNEL_NN_REMAINDER(2);
            break;
          case 3:
            LAUNCH_TINYGEMM_KERNEL_NN_REMAINDER(3);
            break;
          case 4:
            LAUNCH_TINYGEMM_KERNEL_NN_REMAINDER(4);
            break;
          default:
            TORCH_CHECK(false, "Unexpected remainder block M size, ", mb_size);
        }
      }
    }
  }
}

#undef LAUNCH_TINYGEMM_KERNEL_NN
#undef LAUNCH_TINYGEMM_KERNEL_NN_ROW
#undef LAUNCH_TINYGEMM_KERNEL_NN_REMAINDER

inline int64_t choose_splitk_splits(at::ScalarType dtype, int64_t M, int64_t N, int64_t K) {
  if (dtype != at::kBFloat16) {
    return 1;
  }
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();
  constexpr int64_t kMinKPerSplit = 4 * TILE_K;  // 128 elements
  // Skip Split-K (and OpenMP via parallel_2d(1, 1)) for tiny weights where fork/join dominates.
  if (M <= 4 && N * K <= 32768) {
    return 1;
  }
  const int64_t num_threads = at::get_num_threads();
  const int64_t mn_tasks = div_up(M, BLOCK_M) * div_up(N, BLOCK_N);
  if (num_threads <= 1 || mn_tasks >= num_threads || K < 2 * kMinKPerSplit) {
    return 1;
  }
  const int64_t target_splits = num_threads / mn_tasks;
  const int64_t max_k_splits = K / kMinKPerSplit;
  return std::min(target_splits, max_k_splits);
}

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

template <typename scalar_t, typename out_t>
void weight_packed_linear_kernel_impl(
    out_t* __restrict__ out,
    const scalar_t* __restrict__ mat1,
    const scalar_t* __restrict__ mat2,
    const float* __restrict__ bias,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t mat1_strideM,
    int64_t out_strideM) {
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);

  const bool use_brgemm = can_use_brgemm<scalar_t>(M);
  const bool has_unaligned_tail = use_brgemm && (N % TILE_N != 0);
  // BF16 uses masked tinygemm for small/medium M (avoids tail B padding copy) and pads for AMX brgemm at M >= 256.
  const bool pad_tail_for_brgemm = has_unaligned_tail && (!std::is_same_v<scalar_t, at::BFloat16> || M >= 256);
  const int64_t tail_nb_start = (NB - 1) * BLOCK_N;
  const int64_t tail_n = N - tail_nb_start;
  const int64_t tail_pad_n = div_up(tail_n, int64_t(TILE_N)) * TILE_N;

  cpu::Workspace ws;
  scalar_t* B_tail_pad = nullptr;
  if (pad_tail_for_brgemm) {
    B_tail_pad = ws.alloc<scalar_t>(tail_pad_n * K);
    pad_vnni2_tail_block<scalar_t>(B_tail_pad, mat2 + tail_nb_start * K, tail_n, tail_pad_n, K);
  }

  // parallel on [MB, NB]
  AT_DISPATCH_BOOL(bias != nullptr, has_bias, [&] {
    parallel_2d(MB, NB, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
      // for brgemm, use float32 for accumulate
      alignas(64) float Ctmp[BLOCK_M * BLOCK_N];

      loop_2d<scalar_t>(mb0, mb1, nb0, nb1, BLOCK_N * K, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
        int64_t mb_start = mb * BLOCK_M;
        int64_t mb_size = std::min(M - mb_start, BLOCK_M);
        int64_t nb_start = nb * BLOCK_N;
        int64_t nb_size = std::min(N - nb_start, BLOCK_N);

        if (pad_tail_for_brgemm && nb == NB - 1) {
          brgemm_padded_tail<scalar_t, out_t, has_bias>(
              /*     A */ mat1 + mb_start * mat1_strideM,
              /* B_pad */ B_tail_pad,
              /*     C */ out + mb_start * out_strideM + nb_start,
              /*  Ctmp */ Ctmp,
              /*  bias */ has_bias ? bias + nb_start : nullptr,
              /*     M */ mb_size,
              /*     N */ nb_size,
              /* pad_n */ tail_pad_n,
              /*     K */ K,
              /*   lda */ mat1_strideM,
              /*   ldc */ out_strideM);
        } else {
          const bool tile_brg = use_brgemm && !(has_unaligned_tail && nb == NB - 1);
          tinygemm_kernel<scalar_t, out_t, has_bias>(
              /*   A */ mat1 + mb_start * mat1_strideM,
              /*   B */ mat2 + nb_start * K,
              /*   C */ out + mb_start * out_strideM + nb_start,
              /* Ctmp*/ Ctmp,
              /* bias*/ has_bias ? bias + nb_start : nullptr,
              /*   M */ mb_size,
              /*   N */ nb_size,
              /*   K */ K,
              /* lda */ mat1_strideM,
              /* ldb */ nb_size,
              /* ldc */ out_strideM,
              /* brg */ tile_brg);
        }
      });

      if (use_brgemm) {
        at::native::cpublas::brgemm_release();
      }
    });
  });
}

template <typename scalar_t, typename out_t>
void weight_packed_linear_splitk_kernel_impl(
    out_t* __restrict__ out,
    const scalar_t* __restrict__ mat1,
    const scalar_t* __restrict__ mat2,
    const float* __restrict__ bias,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t mat1_strideM,
    int64_t out_strideM,
    int64_t k_splits) {
  TORCH_CHECK(
      (std::is_same_v<scalar_t, at::BFloat16>), "weight_packed_linear_splitk_kernel_impl: only BFloat16 is supported");
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);
  const int64_t tile_m = std::min(M, BLOCK_M);
  const int64_t tile_stride = tile_m * BLOCK_N;
  const int64_t K_chunks = K / TILE_K;
  const int64_t kq = K_chunks / k_splits;
  const int64_t kr = K_chunks % k_splits;

  const bool use_brgemm = can_use_brgemm<scalar_t>(M);
  const bool has_unaligned_tail = use_brgemm && (N % TILE_N != 0);
  const bool pad_tail_for_brgemm = has_unaligned_tail && M >= 256;
  const int64_t tail_nb_start = (NB - 1) * BLOCK_N;
  const int64_t tail_n = N - tail_nb_start;
  const int64_t tail_pad_n = div_up(tail_n, int64_t(TILE_N)) * TILE_N;

  cpu::Workspace ws;
  const size_t off_partials = ws.reserve<float>(MB * NB * k_splits * tile_stride);
  const size_t off_btail = pad_tail_for_brgemm ? ws.reserve<scalar_t>(tail_pad_n * K) : 0;
  ws.allocate();
  float* partials = ws.ptr<float>(off_partials);
  scalar_t* B_tail_pad = pad_tail_for_brgemm ? ws.ptr<scalar_t>(off_btail) : nullptr;
  if (pad_tail_for_brgemm) {
    pad_vnni2_tail_block<scalar_t>(B_tail_pad, mat2 + tail_nb_start * K, tail_n, tail_pad_n, K);
  }

  // Fuse Split-K compute and reduction into a single OpenMP parallel region with one barrier.
  const int64_t reduce_threshold = (M * N * k_splits < 16384) ? (MB * NB + 1) : 2;
  AT_DISPATCH_BOOL(bias != nullptr, has_bias, [&] {
    parallel_for_2stage(
        MB * NB * k_splits,
        MB * NB,
        reduce_threshold,
        [&](int64_t begin, int64_t end) {
          int64_t mb{0}, nb{0}, ks{0};
          data_index_init(begin, mb, MB, nb, NB, ks, k_splits);

          for (int64_t i = begin; i < end; ++i) {
            UNUSED(i);
            int64_t mb_start = mb * BLOCK_M;
            int64_t mb_size = std::min(M - mb_start, BLOCK_M);
            int64_t nb_start = nb * BLOCK_N;
            int64_t nb_size = std::min(N - nb_start, BLOCK_N);

            int64_t kc0 = ks * kq + std::min(ks, kr);
            int64_t k_start = kc0 * TILE_K;
            int64_t k_size = (kq + (ks < kr ? 1 : 0)) * TILE_K;

            float* partial_ptr = partials + ((mb * NB + nb) * k_splits + ks) * tile_stride;
            const scalar_t* A_ptr = mat1 + mb_start * mat1_strideM + k_start;

            if (pad_tail_for_brgemm && nb == NB - 1) {
              at::native::cpublas::brgemm(
                  mb_size,
                  tail_pad_n,
                  k_size,
                  mat1_strideM,
                  tail_pad_n,
                  BLOCK_N,
                  /* add_C */ false,
                  A_ptr,
                  B_tail_pad + k_start * tail_pad_n,
                  partial_ptr);
            } else if (use_brgemm && !(has_unaligned_tail && nb == NB - 1)) {
              at::native::cpublas::brgemm(
                  mb_size,
                  nb_size,
                  k_size,
                  mat1_strideM,
                  nb_size,
                  BLOCK_N,
                  /* add_C */ false,
                  A_ptr,
                  mat2 + nb_start * K + k_start * nb_size,
                  partial_ptr);
            } else {
              tinygemm_kernel<scalar_t, float, false>(
                  /*    A */ A_ptr,
                  /*    B */ mat2 + nb_start * K + k_start * nb_size,
                  /*    C */ partial_ptr,
                  /* Ctmp */ nullptr,
                  /* bias */ nullptr,
                  /*    M */ mb_size,
                  /*    N */ nb_size,
                  /*    K */ k_size,
                  /*  lda */ mat1_strideM,
                  /*  ldb */ nb_size,
                  /*  ldc */ BLOCK_N,
                  /*  brg */ false);
            }

            data_index_step(mb, MB, nb, NB, ks, k_splits);
          }

          if (use_brgemm) {
            at::native::cpublas::brgemm_release();
          }
        },
        [&](int64_t begin, int64_t end) {
          int64_t mb{0}, nb{0};
          data_index_init(begin, mb, MB, nb, NB);
          for (int64_t i = begin; i < end; ++i) {
            UNUSED(i);
            int64_t mb_start = mb * BLOCK_M;
            int64_t mb_size = std::min(M - mb_start, BLOCK_M);
            int64_t nb_start = nb * BLOCK_N;
            int64_t nb_size = std::min(N - nb_start, BLOCK_N);
            reduce_splitk_tile<out_t, has_bias>(
                out + mb_start * out_strideM + nb_start,
                partials + (mb * NB + nb) * k_splits * tile_stride,
                has_bias ? bias + nb_start : nullptr,
                mb_size,
                nb_size,
                k_splits,
                tile_m,
                out_strideM);
            data_index_step(mb, MB, nb, NB);
          }
        });
  });
}

}  // anonymous namespace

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
    bool brg) {
  tinygemm_kernel<scalar_t, scalar_t, false>(A, B, C, Ctmp, nullptr, M, N, K, lda, ldb, ldc, brg);
}

#define INSTANTIATE_TINYGEMM_TEMPLATE(TYPE) \
  template void tinygemm_kernel<TYPE>(      \
      const TYPE* __restrict__ A,           \
      const TYPE* __restrict__ B,           \
      TYPE* __restrict__ C,                 \
      float* __restrict__ Ctmp,             \
      int64_t M,                            \
      int64_t N,                            \
      int64_t K,                            \
      int64_t lda,                          \
      int64_t ldb,                          \
      int64_t ldc,                          \
      bool brg)

INSTANTIATE_TINYGEMM_TEMPLATE(at::BFloat16);
INSTANTIATE_TINYGEMM_TEMPLATE(at::Half);

at::Tensor convert_weight_packed(at::Tensor& weight) {
  // for 3d moe weights
  // weight : [E, OC, IC]
  //     w1 : [E, 2N,  K]
  //     w2 : [E,  K,  N]
  CHECK_INPUT(weight);

  const int64_t ndim = weight.ndimension();
  TORCH_CHECK(ndim == 2 || ndim == 3, "expect weight to be 2d or 3d, got ", ndim, "d tensor.");

  const auto st = weight.scalar_type();
  const int64_t E = ndim == 3 ? weight.size(0) : 1;
  const int64_t OC = ndim == 3 ? weight.size(1) : weight.size(0);
  const int64_t IC = ndim == 3 ? weight.size(2) : weight.size(1);

  // mxfp4 or int4 are packed with uint8
  const int64_t actual_IC = st == at::kByte ? IC * 2 : IC;

  // Note: for `kByte` (uint8), it represents either `mxfp4` or `int4`.
  TORCH_CHECK(
      st == at::kBFloat16 || st == at::kHalf || st == at::kChar || st == at::kFloat8_e4m3fn || st == at::kByte,
      "expect weight to be bfloat16, float16, int8, fp8_e4m3 or uint8(mxfp4 or int4).");

  const bool allow_any_oc = (ndim == 2) && (st == at::kBFloat16 || st == at::kHalf);
  if (allow_any_oc) {
    TORCH_CHECK(OC > 0, "invalid weight out features ", OC);
  } else {
    // we handle 2 TILE_N at a time.
    TORCH_CHECK(OC % TILE_N == 0, "invalid weight out features ", OC);
  }
  TORCH_CHECK(actual_IC % TILE_K == 0, "invalid weight input features ", actual_IC);

  constexpr int64_t BLOCK_N = block_size_n();
  const int64_t NB = div_up(OC, BLOCK_N);

  // use phony sizes here [E, OC, IC], for each [E], [OC, IC] -> [IC / 2, OC, 2]
  auto packed_weight = at::empty({}, weight.options());
  const int64_t stride = OC * IC;

  CPU_DISPATCH_PACKED_TYPES(st, [&] {
    // adjust most inner dimension size
    const int packed_row_size = get_row_size<packed_t>(actual_IC);
    auto sizes = weight.sizes().vec();
    sizes[ndim - 1] = packed_row_size;
    packed_weight.resize_(sizes);

    const packed_t* w_data = weight.data_ptr<packed_t>();
    packed_t* packed_data = packed_weight.data_ptr<packed_t>();

    // parallel on {E, NB}
    at::parallel_for(0, E * NB, 0, [&](int64_t begin, int64_t end) {
      int64_t e{0}, nb{0};
      data_index_init(begin, e, E, nb, NB);

      for (int64_t i = begin; i < end; ++i) {
        UNUSED(i);

        int64_t n = nb * BLOCK_N;
        int64_t n_size = std::min(BLOCK_N, OC - n);
        pack_vnni<packed_t>(
            packed_data + e * OC * packed_row_size + n * packed_row_size, w_data + e * stride + n * IC, n_size, IC);

        // move to the next index
        data_index_step(e, E, nb, NB);
      }
    });
  });
  return packed_weight;
}

at::Tensor convert_scale_packed(at::Tensor& scale) {
  CHECK_INPUT(scale);

  const int64_t ndim = scale.ndimension();
  TORCH_CHECK(ndim == 2 || ndim == 3, "expect scale to be 2d or 3d, got ", ndim, "d tensor.");
  const auto st = scale.scalar_type();
  const int64_t E = ndim == 3 ? scale.size(0) : 1;
  const int64_t N = ndim == 3 ? scale.size(1) : scale.size(0);
  // number of groups, e.g. K/32
  const int64_t G = ndim == 3 ? scale.size(2) : scale.size(1);

  constexpr int64_t BLOCK_N = block_size_n();
  TORCH_CHECK(N % BLOCK_N == 0, "invalid weight out features ", N);
  const int64_t NB = N / BLOCK_N;

  auto packed_scale = at::empty_like(scale);
  TORCH_CHECK(st == at::kByte, "expect scale to be uint8.");

  const uint8_t* s_data = scale.data_ptr<uint8_t>();
  uint8_t* packed_data = packed_scale.data_ptr<uint8_t>();

  // parallel on src {E, NB, BLOCK_N, G}, dst {E, NB, G, BLOCK_N}
  at::parallel_for(0, E * NB * BLOCK_N * G, 0, [&](int64_t begin, int64_t end) {
    int64_t e{0}, nb{0}, n{0}, g{0};
    data_index_init(begin, e, E, nb, NB, n, BLOCK_N, g, G);

    for (int64_t i = begin; i < end; ++i) {
      packed_data[e * N * G + nb * G * BLOCK_N + g * BLOCK_N + n] = s_data[i];
      // move to the next index
      data_index_step(e, E, nb, NB, n, BLOCK_N, g, G);
    }
  });
  return packed_scale;
}

// mat1 : [*, K]
// mat2 : [N, K]
// bias : [N]
// out  : [*, N]
//
at::Tensor weight_packed_linear(
    at::Tensor& mat1,
    at::Tensor& mat2,
    const std::optional<at::Tensor>& bias,
    bool is_vnni,
    std::optional<at::ScalarType> out_dtype) {
  auto packed_w = is_vnni ? mat2 : convert_weight_packed(mat2);

  CHECK_LAST_DIM_CONTIGUOUS_INPUT(mat1);
  CHECK_INPUT(packed_w);
  CHECK_DIM(2, packed_w);

  const int64_t ndim = mat1.ndimension();
  auto input_sizes = mat1.sizes().vec();
  const int64_t N = packed_w.size(0);
  const int64_t K = packed_w.size(1);
  const int64_t M = mat1.numel() / K;
  CHECK_EQ(mat1.size(ndim - 1), K);

  const auto dispatch_type = mat1.scalar_type();
  TORCH_CHECK(packed_w.scalar_type() == dispatch_type, "weight_packed_linear: mat1 and mat2 dtype mismatch");
  const auto output_type = out_dtype.value_or(dispatch_type);
  TORCH_CHECK(
      output_type == dispatch_type || output_type == at::kFloat,
      "weight_packed_linear: out_dtype must match mat1 dtype or be float32, got ",
      output_type);

  auto out = at::empty({M, N}, mat1.options().dtype(output_type));
  input_sizes[ndim - 1] = N;
  if (M == 0) {
    return out.view(input_sizes);
  }

  const int64_t out_strideM = out.stride(0);
  const int64_t mat1_strideM = mat1.stride(-2);

  const bool has_bias = bias.has_value();
  const float* bias_data = nullptr;
  if (has_bias) {
    CHECK_EQ(bias.value().size(0), N);
    bias_data = bias.value().data_ptr<float>();
  }

  const int64_t k_splits = choose_splitk_splits(dispatch_type, M, N, K);

  CPU_DISPATCH_REDUCED_FLOATING_TYPES_EXT(dispatch_type, output_type, [&] {
    using out_t = param_t;
    if (k_splits > 1) {
      weight_packed_linear_splitk_kernel_impl<scalar_t, out_t>(
          out.data_ptr<out_t>(),
          mat1.data_ptr<scalar_t>(),
          packed_w.data_ptr<scalar_t>(),
          bias_data,
          M,
          N,
          K,
          mat1_strideM,
          out_strideM,
          k_splits);
    } else {
      weight_packed_linear_kernel_impl<scalar_t, out_t>(
          out.data_ptr<out_t>(),
          mat1.data_ptr<scalar_t>(),
          packed_w.data_ptr<scalar_t>(),
          bias_data,
          M,
          N,
          K,
          mat1_strideM,
          out_strideM);
    }
  });

  return out.view(input_sizes);
}

// mat1         : [M, K]
// mat2         : [1, K]
// post_mul_mat : [M, out_strideM]
// bias         : [1]
// out          : [M, out_strideM]
//
at::Tensor fused_linear_sigmoid_mul(
    at::Tensor& mat1,
    at::Tensor& mat2,
    const std::optional<at::Tensor>& bias,
    bool is_vnni,
    const at::Tensor& post_mul_mat) {
  auto packed_w = is_vnni ? mat2 : convert_weight_packed(mat2);

  CHECK_LAST_DIM_CONTIGUOUS_INPUT(mat1);
  CHECK_INPUT(packed_w);
  CHECK_DIM(2, mat1);
  CHECK_DIM(2, packed_w);

  const int64_t M = mat1.size(0);
  const int64_t K = mat1.size(1);
  const int64_t N = packed_w.size(0);
  CHECK_EQ(packed_w.size(1), K);

  const int64_t out_strideM = post_mul_mat.size(1);
  const int64_t mat1_strideM = mat1.stride(0);
  const auto dispatch_type = mat1.scalar_type();
  TORCH_CHECK(packed_w.scalar_type() == dispatch_type, "fused_linear_sigmoid_mul: mat1 and mat2 dtype mismatch");
  auto out = at::empty({M, out_strideM}, mat1.options());

  TORCH_CHECK(
      N == 1 && out_strideM % 32 == 0,
      "post_mul_mat tensor size(1) should be 32 dividable, and the mat2 OC=1 (Mx1 as linear output shape)")

  if (M == 0) {
    return out;
  }

  const bool has_bias = bias.has_value();
  const float* bias_data = nullptr;
  if (has_bias) {
    CHECK_EQ(bias.value().size(0), N);
    bias_data = bias.value().data_ptr<float>();
  }

  cpu::Workspace ws;
  float* gates = ws.alloc<float>(M);
  const int64_t k_splits = choose_splitk_splits(dispatch_type, M, 1, K);

  AT_DISPATCH_REDUCED_FLOATING_TYPES(dispatch_type, "fused_linear_sigmoid_mul", [&] {
    if (k_splits > 1) {
      weight_packed_linear_splitk_kernel_impl<scalar_t, float>(
          gates, mat1.data_ptr<scalar_t>(), packed_w.data_ptr<scalar_t>(), nullptr, M, 1, K, mat1_strideM, 1, k_splits);
    } else {
      weight_packed_linear_kernel_impl<scalar_t, float>(
          gates, mat1.data_ptr<scalar_t>(), packed_w.data_ptr<scalar_t>(), nullptr, M, 1, K, mat1_strideM, 1);
    }

    AT_DISPATCH_BOOL(has_bias, HAS_BIAS, [&] {
      scalar_t* out_data = out.data_ptr<scalar_t>();
      const scalar_t* mul_data = post_mul_mat.data_ptr<scalar_t>();
      at::parallel_for(0, M, 0, [&](int64_t begin, int64_t end) {
        for (int64_t m = begin; m < end; ++m) {
          scalar_sigmoid_and_mul<scalar_t, HAS_BIAS>(
              out_data + m * out_strideM, gates + m, bias_data, mul_data + m * out_strideM, out_strideM);
        }
      });
    });
  });

  return out;
}
