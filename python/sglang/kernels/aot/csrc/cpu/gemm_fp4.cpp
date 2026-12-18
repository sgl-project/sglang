#include "common.h"
#include "gemm.h"
#include "vec.h"
#include "workspace.h"

namespace {

// mxfp4
inline void unpack_B(
    at::BFloat16* __restrict__ Btmp,
    const uint8_t* __restrict__ packed_B,
    int64_t N,
    int64_t K,
    int64_t ldb,
    int64_t ldb_tmp,
    const uint8_t* __restrict__ scale) {
#if defined(CPU_CAPABILITY_AVX512)
  // [K/2, N, 2]
  const int64_t K2 = K >> 1;
  const int64_t ldb2 = ldb;                                           // ldb * 2 >> 1;
  const uint8_t* b_ptr = reinterpret_cast<const uint8_t*>(packed_B);  // 2 * 4 bit = 8 bit

  constexpr int BLOCK_N = block_size_n();
  static_assert(BLOCK_N == 32);

  // prefetch distance
  constexpr int PREFETCH_SIZE_K = 64;

  // exponent bias 127
  const __m512i off = _mm512_set1_epi16(0x7F);

  // load 32 bytes only once for each block
  __m256i s8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scale));
  __m512i s16 = _mm512_slli_epi16(_mm512_sub_epi16(_mm512_cvtepu8_epi16(s8), off), 0x7);

  // holds Nx2(64) scales, interleaved as 2 belongs to K dimension
  // e.g. vs0: { s0,  s0,  s1,  s1, ..., s15, s15}
  //      vs1: {s16, s16, s17, s17, ..., s31, s31}
  auto [vscale0, vscale1] = transpose_2x32_16bit(s16, s16);

#pragma GCC unroll 4
  for (int64_t k = 0; k < K2; ++k) {
    __m256i b4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_ptr + k * ldb2));
    if constexpr (PREFETCH_SIZE_K > 0) {
      _mm_prefetch(b_ptr + (k + PREFETCH_SIZE_K) * ldb2, _MM_HINT_T0);
    }
    auto [vb0, vb1] = CVT_MXFP4_TO_BF16(b4, vscale0, vscale1);

    _mm512_storeu_si512(Btmp + k * ldb_tmp * 2 + 0, (__m512i)vb0);
    _mm512_storeu_si512(Btmp + k * ldb_tmp * 2 + 32, (__m512i)vb1);
  }
#else
  TORCH_CHECK(false, "unpack_B: scalar path not implemented!");
#endif
}

template <typename scalar_t, bool has_bias, int BLOCK_M, int BLOCK_N>
struct tinygemm_kernel_nn {
  template <typename out_t>
  static inline void apply(
      const scalar_t* __restrict__ A,
      const uint8_t* __restrict__ B,
      out_t* __restrict__ C,
      const float* __restrict__ bias,
      const uint8_t* __restrict__ scale,
      int64_t K,
      int64_t lda,
      int64_t ldb,
      int64_t ldc,
      int64_t block_size_K) {
    TORCH_CHECK(false, "tinygemm_kernel_nn: scalar path not implemented!");
  }
};

#if defined(CPU_CAPABILITY_AVX512)
template <bool has_bias, int BLOCK_M, int BLOCK_N>
struct tinygemm_kernel_nn<at::BFloat16, has_bias, BLOCK_M, BLOCK_N> {
  template <typename out_t>
  static inline void apply(
      const at::BFloat16* __restrict__ A,
      const uint8_t* __restrict__ B,
      out_t* __restrict__ C,
      const float* __restrict__ bias,
      const uint8_t* __restrict__ scale,
      int K,
      int lda,
      int ldb,
      int ldc,
      int64_t block_size_K) {
    // mxfp4 supports only group size of 32
    // expect weight packed in 32-way, vnni2 format Nx2(64)
    assert(block_size_K == 32);
    assert(BLOCK_N == 32);

    constexpr int ROWS = BLOCK_M;
    constexpr int COLS = BLOCK_N / 16;

    // prefetch distance
    constexpr int PREFETCH_SIZE_K = 64;

    __m512bh va;
    __m512bh vb[COLS];
    __m512 vc[ROWS * COLS];

    // holds Nx2(64) scales, interleaved as 2 belongs to K dimension
    // e.g. vs0: { s0,  s0,  s1,  s1, ..., s15, s15}
    //      vs1: {s16, s16, s17, s17, ..., s31, s31}
    __m512i vscale[COLS];

    // exponent bias 127
    const __m512i off = _mm512_set1_epi16(0x7F);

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
    const uint8_t* b_ptr = reinterpret_cast<const uint8_t*>(B);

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
        // load 32 * 2 (64) int4 at a time
        if constexpr (col % 2 == 0) {
          __m256i b4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_ptr + k * ldb2 + col * 16));
          if constexpr (PREFETCH_SIZE_K > 0) {
            _mm_prefetch(b_ptr + (k + PREFETCH_SIZE_K) * ldb2 + col * 16, _MM_HINT_T0);
          }
          std::tie(vb[col + 0], vb[col + 1]) = CVT_MXFP4_TO_BF16(b4, vscale[col + 0], vscale[col + 1]);
        }
      }
      vc[i] = _mm512_dpbf16_ps(vc[i], va, vb[col]);
    };

    for (int64_t k = 0; k < K2; ++k) {
      // update scales every 16x2 K
      if ((k & 15) == 0) {
        __m256i s8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scale + (k >> 4) * 32));
        __m512i s16 = _mm512_slli_epi16(_mm512_sub_epi16(_mm512_cvtepu8_epi16(s8), off), 0x7);
        std::tie(vscale[0], vscale[1]) = transpose_2x32_16bit(s16, s16);
      }
      Unroll<ROWS * COLS>{}(compute, k);
    }

    auto storec = [&](auto i) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;
      if constexpr (std::is_same_v<out_t, float>) {
        _mm512_storeu_ps(C + row * ldc + col * 16, vc[row * COLS + col]);
      } else {
        // for COLS = 2,4 use 512bit store
        if constexpr (col % 2 == 0) {
          _mm512_storeu_si512(
              reinterpret_cast<__m512i*>((C + row * ldc + col * 16)),
              (__m512i)(_mm512_cvtne2ps_pbh(vc[row * COLS + col + 1], vc[row * COLS + col])));
        }
      }
    };
    Unroll<ROWS * COLS>{}(storec);
  }
};
#endif

#define LAUNCH_TINYGEMM_KERNEL_NN(MB_SIZE, NB_SIZE)                \
  tinygemm_kernel_nn<scalar_t, has_bias, MB_SIZE, NB_SIZE>::apply( \
      A + mb_start * lda,                                          \
      B + nb_start * 2,                                            \
      C + mb_start * ldc + nb_start,                               \
      has_bias ? bias + nb_start : nullptr,                        \
      scale,                                                       \
      K,                                                           \
      lda,                                                         \
      ldb,                                                         \
      ldc,                                                         \
      block_size_K);

template <typename scalar_t, bool has_bias>
struct brgemm {
  template <typename out_t>
  static inline void apply(
      const scalar_t* __restrict__ A,
      const uint8_t* __restrict__ B,
      out_t* __restrict__ C,
      scalar_t* __restrict__ Btmp,
      float* __restrict__ Ctmp,
      const float* __restrict__ bias,
      const uint8_t* __restrict__ scale,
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

template <bool has_bias>
struct brgemm<at::BFloat16, has_bias> {
  template <typename out_t>
  static inline void apply(
      const at::BFloat16* __restrict__ A,
      const uint8_t* __restrict__ B,
      out_t* __restrict__ C,
      at::BFloat16* __restrict__ Btmp,
      float* __restrict__ Ctmp,
      const float* __restrict__ bias,
      const uint8_t* __restrict__ scale,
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
      // group size 32 for mxfp4
      for (int k = 0; k < K; k += 32) {
        unpack_B(Btmp + k * ldb_tmp, B + k * (ldb >> 1), N, 32, ldb, ldb_tmp, scale + (k >> 5) * BLOCK_N);
      }
    }

    if constexpr (std::is_same_v<out_t, float>) {
      at::native::cpublas::brgemm(M, N, K, lda, ldb_tmp, ldc, /* add_C */ false, A, Btmp, C);
      if constexpr (has_bias) {
        for (int m = 0; m < M; ++m) {
          add_bias_stub(C + m * ldc, bias, N);
        }
      }
    } else {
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
  }
};

template <typename scalar_t, bool has_bias, typename out_t>
void tinygemm_kernel_impl(
    const scalar_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    out_t* __restrict__ C,
    scalar_t* __restrict__ Btmp,
    float* __restrict__ Ctmp,
    const uint8_t* __restrict__ scale,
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
    brgemm<scalar_t, has_bias>::apply(A, B, C, Btmp, Ctmp, bias, scale, M, N, K, lda, ldb, ldc, do_unpack);
    return;
  }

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
          TORCH_CHECK(false, "Unexpected block size, ", mb_size, "x", nb_size);
      }
    }
  }
}

template <typename scalar_t>
void mxfp4_scaled_mm_kernel_impl(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ mat1,
    const uint8_t* __restrict__ mat2,
    const uint8_t* __restrict__ scales2,
    const float* __restrict__ bias,
    scalar_t* __restrict__ buffer,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t mat1_strideM,
    int64_t out_strideM,
    int64_t block_size_K,
    int64_t buffer_size_per_thread) {
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);

  const bool use_brgemm = can_use_brgemm<uint8_t>(M);
  const int64_t packed_K = get_row_size<uint8_t>(K);
  // mxfp4 block gemm scale shape: [N/BLOCK_N, K/32, BLOCK_N]
  const int64_t s_strideN = (K >> 5) * BLOCK_N;

  // parallel on [MB, NB]
  AT_DISPATCH_BOOL(bias != nullptr, has_bias, [&] {
    parallel_2d(
        MB,
        NB,
        [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
          int tid = get_thread_num();
          scalar_t* __restrict__ Btmp = buffer + tid * buffer_size_per_thread;
          alignas(64) float Ctmp[BLOCK_M * BLOCK_N];

          loop_2d<uint8_t>(mb0, mb1, nb0, nb1, BLOCK_N * K, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
            const uint8_t* scale_ptr = scales2 + nb * s_strideN;

            int64_t mb_start = mb * BLOCK_M;
            int64_t mb_size = std::min(M - mb_start, BLOCK_M);
            int64_t nb_start = nb * BLOCK_N;
            int64_t nb_size = std::min(N - nb_start, BLOCK_N);

            // only do unpacking for the first row
            bool do_unpack = (mb == mb0);

            tinygemm_kernel_impl<scalar_t, has_bias>(
                /*   A            */ mat1 + mb_start * mat1_strideM,
                /*   B            */ mat2 + nb_start * packed_K,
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
        },
        /*m_scale=*/0,
        /*n_scale=*/use_brgemm ? 2 : 0);
  });
}

}  // anonymous namespace

// tinygemm interface for mxfp4
template <typename scalar_t, typename out_t>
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
    bool do_unpack) {
  if (Bbias != nullptr) {
    tinygemm_kernel_impl<scalar_t, true>(
        A, B, C, Btmp, Ctmp, scale, Bbias, M, N, K, lda, ldb, ldc, brg, block_size_K, do_unpack);
    return;
  }
  tinygemm_kernel_impl<scalar_t, false>(
      A, B, C, Btmp, Ctmp, scale, nullptr, M, N, K, lda, ldb, ldc, brg, block_size_K, do_unpack);
}

#define INSTANTIATE_TINYGEMM_MXFP4_TEMPLATE(TYPE, OUT_TYPE) \
  template void tinygemm_kernel<TYPE, OUT_TYPE>(            \
      const TYPE* __restrict__ A,                           \
      const uint8_t* __restrict__ B,                        \
      OUT_TYPE* __restrict__ C,                             \
      TYPE* __restrict__ Btmp,                              \
      float* __restrict__ Ctmp,                             \
      const float* __restrict__ Bbias,                      \
      const uint8_t* __restrict__ scale,                    \
      int64_t M,                                            \
      int64_t N,                                            \
      int64_t K,                                            \
      int64_t lda,                                          \
      int64_t ldb,                                          \
      int64_t ldc,                                          \
      bool brg,                                             \
      int64_t block_size_K,                                 \
      bool do_unpack)

INSTANTIATE_TINYGEMM_MXFP4_TEMPLATE(at::BFloat16, at::BFloat16);
INSTANTIATE_TINYGEMM_MXFP4_TEMPLATE(at::BFloat16, float);
INSTANTIATE_TINYGEMM_MXFP4_TEMPLATE(at::Half, at::Half);
INSTANTIATE_TINYGEMM_MXFP4_TEMPLATE(at::Half, float);

// mat1 : [M, K] bfloat16
// mat2 : [N, K / 2] uint8, actual layout: [N / BLOCK_N, K / 2, BLOCK_N, 2]
// scales2: [N, K / G], actual layout: [N / BLOCK_N, K / G, BLOCK_N]
at::Tensor mxfp4_scaled_mm_cpu(
    at::Tensor& mat1, at::Tensor& mat2, at::Tensor& scales2, const std::optional<at::Tensor>& bias, bool is_vnni) {
  auto packed_w = is_vnni ? mat2 : convert_weight_packed(mat2);

  CHECK_INPUT(mat1);
  CHECK_INPUT(mat2);
  CHECK_INPUT(scales2);

  int64_t M = mat1.size(0);
  int64_t N = mat2.size(0);
  int64_t K = mat2.size(1) * 2;

  // mxfp4 supports only group size of 32 (2^5)
  constexpr int64_t group_size = 32;

  CHECK_EQ(mat1.size(1), K);
  CHECK_EQ(scales2.numel(), N * K >> 5);

  const auto st = mat1.scalar_type();
  TORCH_CHECK(st == at::kBFloat16 || st == at::kHalf, "mxfp4_scaled_mm_cpu: expect A to be bfloat16 or half.");
  TORCH_CHECK(mat2.scalar_type() == at::kByte, "mxfp4_scaled_mm_cpu: expect mat2 to be uint8.");
  TORCH_CHECK(scales2.scalar_type() == at::kByte, "mxfp4_scaled_mm_cpu: expect scales to be uint8.");
  auto out = at::empty({M, N}, mat1.options());

  constexpr int64_t BLOCK_N = block_size_n();
  int num_threads = at::get_num_threads();
  int64_t size_per_thread = static_cast<int64_t>(get_cache_blocks<uint8_t>(BLOCK_N * K)) * BLOCK_N * K;
  const float* bias_ptr = nullptr;
  if (bias.has_value()) {
    CHECK_EQ(bias.value().size(0), N);
    bias_ptr = bias.value().data_ptr<float>();
  }

  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "mxfp4_scaled_mm_kernel_impl", [&] {
    cpu::Workspace ws;
    scalar_t* buffer = ws.alloc<scalar_t>(num_threads * size_per_thread);
    mxfp4_scaled_mm_kernel_impl<scalar_t>(
        out.data_ptr<scalar_t>(),
        mat1.data_ptr<scalar_t>(),
        packed_w.data_ptr<uint8_t>(),
        scales2.data_ptr<uint8_t>(),
        bias_ptr,
        buffer,
        M,
        N,
        K,
        mat1.stride(0),
        out.stride(0),
        /* block_size_K */ group_size,
        size_per_thread);
  });

  return out;
}

namespace {

// E2M1 * 2 shifted by 0..3 -> exact signed int8 values in [-96, 96].
alignas(64) constexpr int8_t kMxfp4ToInt8Lut64[64] = {
    0,   1,   2,   3,   4,  6,  8,  12,  0,   -1,  -2, -3, -4, -6, -8,  -12, 0,   2,   4,   6,   8,  12,
    16,  24,  0,   -2,  -4, -6, -8, -12, -16, -24, 0,  4,  8,  12, 16,  24,  32,  48,  0,   -4,  -8, -12,
    -16, -24, -32, -48, 0,  8,  16, 24,  32,  48,  64, 96, 0,  -8, -16, -24, -32, -48, -64, -96,
};

inline uint8_t round_mxfp4_tail_nibble(uint8_t nib, int d) {
  int8_t q = kMxfp4ToInt8Lut64[nib & 0xF];
  if (q == 0 || d >= 5) {
    return 0;
  }
  int abs_q = q < 0 ? -q : q;
  int q_shifted = abs_q >> d;
  int rem = abs_q & ((1 << d) - 1);
  int half = 1 << (d - 1);
  if (rem > half || (rem == half && (q_shifted & 1))) {
    ++q_shifted;
  }
  // For |q| in {1,2,3,4,6,8,12} and d >= 1, rounded |q|/2^d is always in {0,1,2,3,4,6}.
  static constexpr uint8_t kMagToNib[7] = {0, 1, 2, 3, 4, 4, 5};
  uint8_t mag_nib = kMagToNib[q_shifted];
  return (mag_nib == 0) ? 0 : static_cast<uint8_t>((nib & 0x8) | mag_nib);
}

#if defined(CPU_CAPABILITY_AVX512)
struct m512i_pair {
  __m512i lo;
  __m512i hi;
};

#if defined(__AVX512VBMI__)
// Expand 32 per-channel group shifts into two VNNI4 64-byte shift vectors (each byte repeated 4x).
alignas(64) constexpr uint8_t kShiftExpandLo[64] = {
    0,  0,  0,  0,  1,  1,  1,  1,  2,  2,  2,  2,  3,  3,  3,  3,  4,  4,  4,  4,  5,  5,
    5,  5,  6,  6,  6,  6,  7,  7,  7,  7,  8,  8,  8,  8,  9,  9,  9,  9,  10, 10, 10, 10,
    11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15,
};
alignas(64) constexpr uint8_t kShiftExpandHi[64] = {
    16, 16, 16, 16, 17, 17, 17, 17, 18, 18, 18, 18, 19, 19, 19, 19, 20, 20, 20, 20, 21, 21,
    21, 21, 22, 22, 22, 22, 23, 23, 23, 23, 24, 24, 24, 24, 25, 25, 25, 25, 26, 26, 26, 26,
    27, 27, 27, 27, 28, 28, 28, 28, 29, 29, 29, 29, 30, 30, 30, 30, 31, 31, 31, 31,
};
#endif

inline m512i_pair load_group_shifts_vnni4(const uint8_t* __restrict__ gs_ptr) {
#if defined(__AVX512VBMI__)
  __m512i s32 = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(gs_ptr)));
  __m512i idx_lo = _mm512_load_si512(reinterpret_cast<const __m512i*>(kShiftExpandLo));
  __m512i idx_hi = _mm512_load_si512(reinterpret_cast<const __m512i*>(kShiftExpandHi));
  return {_mm512_permutexvar_epi8(idx_lo, s32), _mm512_permutexvar_epi8(idx_hi, s32)};
#else
  const __m512i bcast4_mask = _mm512_set4_epi32(0x0c0c0c0c, 0x08080808, 0x04040404, 0x00000000);
  __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(gs_ptr));
  __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(gs_ptr + 16));
  return {
      _mm512_shuffle_epi8(_mm512_cvtepu8_epi32(s0), bcast4_mask),
      _mm512_shuffle_epi8(_mm512_cvtepu8_epi32(s1), bcast4_mask),
  };
#endif
}

inline m512i_pair
cvt_mxfp4_e2m1_int8_vnni4(__m512i packed, __m512i vshift0, __m512i vshift1, __m512i mask_0f, __m512i lut64) {
#if defined(__AVX512VBMI__)
  // 0xEA = (A & B) | C
  __m512i idx0 = _mm512_ternarylogic_epi32(packed, mask_0f, vshift0, 0xEA);
  __m512i hi_nib = _mm512_srli_epi16(packed, 4);
  __m512i idx1 = _mm512_ternarylogic_epi32(hi_nib, mask_0f, vshift1, 0xEA);
  return {_mm512_permutexvar_epi8(idx0, lut64), _mm512_permutexvar_epi8(idx1, lut64)};
#else
  // Fallback without AVX512VBMI: 16-byte VPSHUFB + 4-way shift selection.
  __m512i lut16 = _mm512_broadcast_i32x4(_mm512_castsi512_si128(lut64));
  __m512i lo = _mm512_and_si512(packed, mask_0f);
  __m512i hi = _mm512_and_si512(_mm512_srli_epi16(packed, 4), mask_0f);
  __m512i q0 = _mm512_shuffle_epi8(lut16, lo);
  __m512i q1 = _mm512_shuffle_epi8(lut16, hi);
  auto apply_shift = [](__m512i q, __m512i vshift) {
    __m512i s1 = _mm512_add_epi8(q, q);
    __m512i s2 = _mm512_add_epi8(s1, s1);
    __m512i s3 = _mm512_add_epi8(s2, s2);
    __mmask64 m1 = _mm512_cmpeq_epi8_mask(vshift, _mm512_set1_epi8(0x10));
    __mmask64 m2 = _mm512_cmpeq_epi8_mask(vshift, _mm512_set1_epi8(0x20));
    __mmask64 m3 = _mm512_cmpeq_epi8_mask(vshift, _mm512_set1_epi8(0x30));
    q = _mm512_mask_blend_epi8(m1, q, s1);
    q = _mm512_mask_blend_epi8(m2, q, s2);
    q = _mm512_mask_blend_epi8(m3, q, s3);
    return q;
  };
  return {apply_shift(q0, vshift0), apply_shift(q1, vshift1)};
#endif
}

inline void unpack_mxfp4_to_int8(
    int8_t* __restrict__ Btmp,
    const uint8_t* __restrict__ packed_B,
    const uint8_t* __restrict__ group_shifts,
    int64_t K) {
  constexpr int BLOCK_N = block_size_n();
  static_assert(BLOCK_N == 32);

  const __m512i lut64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(kMxfp4ToInt8Lut64));
  const __m512i mask_0f = _mm512_set1_epi8(0x0F);

  const int64_t num_groups = K >> 5;
  for (int64_t g = 0; g < num_groups; ++g) {
    auto [vshift0, vshift1] = load_group_shifts_vnni4(group_shifts + g * BLOCK_N);

    const uint8_t* b_group = packed_B + g * 8 * 64;
    int8_t* dst_group = Btmp + g * 8 * 128;
    const bool prefetch_next = (g + 1 < num_groups);
#pragma GCC unroll 8
    for (int sub = 0; sub < 8; ++sub) {
      __m512i packed = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(b_group + sub * 64));
      if (prefetch_next) {
        _mm_prefetch(reinterpret_cast<const char*>(b_group + (sub + 8) * 64), _MM_HINT_T0);
      }
      auto [vb0, vb1] = cvt_mxfp4_e2m1_int8_vnni4(packed, vshift0, vshift1, mask_0f, lut64);
      _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_group + sub * 128 + 0), vb0);
      _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_group + sub * 128 + 64), vb1);
    }
  }
}

template <int BLOCK_N, bool first_kb>
inline void accum_mxfp4_w4a8_C_row(
    float* __restrict__ Cacc,
    const int32_t* __restrict__ Ctmp,
    const int32_t* __restrict__ Bcomp,
    float As,
    int32_t Azp) {
  constexpr int COLS = BLOCK_N / 16;
  static_assert(COLS % 2 == 0);

  __m512 vd0 = _mm512_set1_ps(As);
  __m512i vzp = _mm512_set1_epi32(Azp);

  Unroll<COLS>{}([&](auto col) {
    __m512i vcomp = _mm512_mullo_epi32(_mm512_loadu_si512(Bcomp + col * 16), vzp);
    __m512i vc32 = _mm512_loadu_si512(Ctmp + col * 16);
    __m512 c = _mm512_cvtepi32_ps(_mm512_sub_epi32(vc32, vcomp));
    if constexpr (first_kb) {
      _mm512_storeu_ps(Cacc + col * 16, _mm512_mul_ps(c, vd0));
    } else {
      __m512 prev = _mm512_loadu_ps(Cacc + col * 16);
      _mm512_storeu_ps(Cacc + col * 16, _mm512_fmadd_ps(c, vd0, prev));
    }
  });
}

template <typename out_t, bool has_bias, int BLOCK_N>
inline void finalize_mxfp4_w4a8_C_row(
    out_t* __restrict__ C,
    const float* __restrict__ Cacc,
    const float* __restrict__ bias,
    const float* __restrict__ Bs) {
  constexpr int COLS = BLOCK_N / 16;
  static_assert(COLS % 2 == 0);

  __m512 vc[COLS];
  Unroll<COLS>{}([&](auto col) {
    __m512 acc = _mm512_loadu_ps(Cacc + col * 16);
    __m512 vd1 = _mm512_loadu_ps(Bs + col * 16);
    if constexpr (has_bias) {
      __m512 vbias = _mm512_loadu_ps(bias + col * 16);
      vc[col] = _mm512_fmadd_ps(acc, vd1, vbias);
    } else {
      vc[col] = _mm512_mul_ps(acc, vd1);
    }
  });

  if constexpr (std::is_same_v<out_t, float>) {
    Unroll<COLS>{}([&](auto col) { _mm512_storeu_ps(C + col * 16, vc[col]); });
  } else {
    using bVec = at::vec::Vectorized<out_t>;
    using fVec = at::vec::Vectorized<float>;
    Unroll<COLS>{}([&](auto col) {
      if constexpr (col % 2 == 0) {
        bVec out_vec = convert_from_float_ext<out_t>(fVec(vc[col + 0]), fVec(vc[col + 1]));
        out_vec.store(C + col * 16);
      }
    });
  }
}

template <typename out_t, bool has_bias, int BLOCK_M, int BLOCK_N>
inline void tinygemm_kernel_mxfp4_w4a8_small_m(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    out_t* __restrict__ C,
    const float* __restrict__ As,
    const int32_t* __restrict__ Azp,
    const float* __restrict__ Bs,
    const int32_t* __restrict__ Bcomp,
    const uint8_t* __restrict__ group_shifts,
    const float* __restrict__ bias,
    int64_t K,
    int64_t lda,
    int64_t ldc) {
  static_assert(BLOCK_N == 32);
  constexpr int ROWS = BLOCK_M;
  constexpr int COLS = BLOCK_N / 16;
  constexpr int64_t kGroupsPerActBlock = kMxfp4W4A8ActGroupSize >> 5;

  const __m512i lut64 = _mm512_load_si512(reinterpret_cast<const __m512i*>(kMxfp4ToInt8Lut64));
  const __m512i mask_0f = _mm512_set1_epi8(0x0F);

  __m512i va;
  __m512i vb[COLS];
  __m512i vc[ROWS * COLS];
  __m512 vf_acc[ROWS * COLS];
  Unroll<ROWS * COLS>{}([&](auto i) { vf_acc[i] = _mm512_setzero_ps(); });

  const int64_t lda4 = lda >> 2;
  const int32_t* a_ptr = reinterpret_cast<const int32_t*>(A);
  const int64_t num_groups = K >> 5;
  const int64_t KB = mxfp4_w4a8_num_act_groups(K);

  for (int64_t kb = 0; kb < KB; ++kb) {
    Unroll<ROWS * COLS>{}([&](auto i) { vc[i] = _mm512_setzero_si512(); });
    const int64_t g_start = kb * kGroupsPerActBlock;
    const int64_t g_end = std::min(num_groups, g_start + kGroupsPerActBlock);

    for (int64_t g = g_start; g < g_end; ++g) {
      auto [vshift0, vshift1] = load_group_shifts_vnni4(group_shifts + g * BLOCK_N);
      const bool prefetch_next = (g + 1 < num_groups);

#pragma GCC unroll 8
      for (int sub = 0; sub < 8; ++sub) {
        int64_t k4 = g * 8 + sub;
        __m512i packed = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(B + k4 * 64));
        if (prefetch_next) {
          _mm_prefetch(reinterpret_cast<const char*>(B + (k4 + 8) * 64), _MM_HINT_T0);
        }
        auto [vb0, vb1] = cvt_mxfp4_e2m1_int8_vnni4(packed, vshift0, vshift1, mask_0f, lut64);
        vb[0] = vb0;
        vb[1] = vb1;
        Unroll<ROWS * COLS>{}([&](auto i) {
          constexpr int row = i / COLS;
          constexpr int col = i % COLS;
          if constexpr (col == 0) {
            va = _mm512_set1_epi32(a_ptr[row * lda4 + k4]);
          }
          vc[i] = _mm512_dpbusd_epi32(vc[i], va, vb[col]);
        });
      }
    }

    __m512i vcomp[COLS];
    Unroll<COLS>{}([&](auto col) { vcomp[col] = _mm512_loadu_si512(Bcomp + kb * BLOCK_N + col * 16); });
    Unroll<ROWS>{}([&](auto row) {
      __m512 vd0 = _mm512_set1_ps(As[row * KB + kb]);
      __m512i vzp = _mm512_set1_epi32(Azp[row * KB + kb]);
      Unroll<COLS>{}([&](auto col) {
        __m512i vc_adj = _mm512_sub_epi32(vc[row * COLS + col], _mm512_mullo_epi32(vcomp[col], vzp));
        __m512 c = _mm512_cvtepi32_ps(vc_adj);
        vf_acc[row * COLS + col] = _mm512_fmadd_ps(c, vd0, vf_acc[row * COLS + col]);
      });
    });
  }

  __m512 vd1[COLS];
  __m512 vbias[COLS];
  Unroll<COLS>{}([&](auto col) {
    vd1[col] = _mm512_loadu_ps(Bs + col * 16);
    if constexpr (has_bias) {
      vbias[col] = _mm512_loadu_ps(bias + col * 16);
    }
  });

  Unroll<ROWS>{}([&](auto row) {
    __m512 vf[COLS];
    Unroll<COLS>{}([&](auto col) {
      if constexpr (has_bias) {
        vf[col] = _mm512_fmadd_ps(vf_acc[row * COLS + col], vd1[col], vbias[col]);
      } else {
        vf[col] = _mm512_mul_ps(vf_acc[row * COLS + col], vd1[col]);
      }
    });
    if constexpr (std::is_same_v<out_t, float>) {
      _mm512_storeu_ps(C + row * ldc + 0, vf[0]);
      _mm512_storeu_ps(C + row * ldc + 16, vf[1]);
    } else {
      using bVec = at::vec::Vectorized<out_t>;
      using fVec = at::vec::Vectorized<float>;
      bVec out_vec = convert_from_float_ext<out_t>(fVec(vf[0]), fVec(vf[1]));
      out_vec.store(C + row * ldc);
    }
  });
}
#endif

#define LAUNCH_TINYGEMM_MXFP4_W4A8_KERNEL(MB_SIZE, NB_SIZE)              \
  tinygemm_kernel_mxfp4_w4a8_small_m<out_t, has_bias, MB_SIZE, NB_SIZE>( \
      A + mb_start * lda,                                                \
      B,                                                                 \
      C + mb_start * ldc,                                                \
      As + mb_start * KB,                                                \
      Azp + mb_start * KB,                                               \
      Bs,                                                                \
      Bcomp,                                                             \
      group_shifts,                                                      \
      Bbias,                                                             \
      K,                                                                 \
      lda,                                                               \
      ldc);

}  // anonymous namespace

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
    bool do_unpack) {
#if defined(CPU_CAPABILITY_AVX512)
  constexpr int64_t BLOCK_N = block_size_n();
  static_assert(BLOCK_N == 32);
  TORCH_CHECK(N == BLOCK_N, "tinygemm_kernel_mxfp4_w4a8: expect N == 32, got ", N);

  const int64_t KB = mxfp4_w4a8_num_act_groups(K);
  const int32_t* Bcomp = reinterpret_cast<const int32_t*>(B + (K >> 1) * BLOCK_N);

  if (brg) {
    TORCH_CHECK(M <= block_size_m(), "tinygemm_kernel_mxfp4_w4a8: expect M <= ", block_size_m(), ", got ", M);
    if (do_unpack) {
      unpack_mxfp4_to_int8(Btmp, B, group_shifts, K);
    }
    alignas(64) float Cacc[block_size_m() * BLOCK_N];
    for (int64_t kb = 0; kb < KB; ++kb) {
      const int64_t k0 = kb * kMxfp4W4A8ActGroupSize;
      const int64_t kb_size = std::min(kMxfp4W4A8ActGroupSize, K - k0);
      at::native::cpublas::brgemm(
          M, N, kb_size, lda, BLOCK_N, BLOCK_N, /* add_C */ false, A + k0, Btmp + k0 * BLOCK_N, Ctmp);
      const int32_t* Bcomp_kb = Bcomp + kb * BLOCK_N;
      if (kb == 0) {
        for (int64_t m = 0; m < M; ++m) {
          accum_mxfp4_w4a8_C_row<BLOCK_N, true>(
              Cacc + m * BLOCK_N, Ctmp + m * BLOCK_N, Bcomp_kb, As[m * KB], Azp[m * KB]);
        }
      } else {
        for (int64_t m = 0; m < M; ++m) {
          accum_mxfp4_w4a8_C_row<BLOCK_N, false>(
              Cacc + m * BLOCK_N, Ctmp + m * BLOCK_N, Bcomp_kb, As[m * KB + kb], Azp[m * KB + kb]);
        }
      }
    }
    for (int64_t m = 0; m < M; ++m) {
      finalize_mxfp4_w4a8_C_row<out_t, has_bias, BLOCK_N>(C + m * ldc, Cacc + m * BLOCK_N, Bbias, Bs);
    }
    return;
  }

  constexpr int64_t BLOCK_M = 4;
  const int64_t MB = div_up(M, BLOCK_M);
  for (int64_t mb = 0; mb < MB; ++mb) {
    int64_t mb_start = mb * BLOCK_M;
    int64_t mb_size = std::min(BLOCK_M, M - mb_start);
    switch (mb_size) {
      case 1:
        LAUNCH_TINYGEMM_MXFP4_W4A8_KERNEL(1, 32);
        break;
      case 2:
        LAUNCH_TINYGEMM_MXFP4_W4A8_KERNEL(2, 32);
        break;
      case 3:
        LAUNCH_TINYGEMM_MXFP4_W4A8_KERNEL(3, 32);
        break;
      case 4:
        LAUNCH_TINYGEMM_MXFP4_W4A8_KERNEL(4, 32);
        break;
      default:
        TORCH_CHECK(false, "tinygemm_kernel_mxfp4_w4a8: unexpected mb_size ", mb_size);
    }
  }
#else
  TORCH_CHECK(false, "tinygemm_kernel_mxfp4_w4a8: scalar path not implemented!");
#endif
}

#define INSTANTIATE_TINYGEMM_MXFP4_W4A8_TEMPLATE(TYPE, HAS_BIAS) \
  template void tinygemm_kernel_mxfp4_w4a8<TYPE, HAS_BIAS>(      \
      const uint8_t* __restrict__ A,                             \
      const uint8_t* __restrict__ B,                             \
      TYPE* __restrict__ C,                                      \
      int8_t* __restrict__ Btmp,                                 \
      int32_t* __restrict__ Ctmp,                                \
      const float* __restrict__ As,                              \
      const int32_t* __restrict__ Azp,                           \
      const float* __restrict__ Bs,                              \
      const uint8_t* __restrict__ group_shifts,                  \
      const float* __restrict__ Bbias,                           \
      int64_t M,                                                 \
      int64_t N,                                                 \
      int64_t K,                                                 \
      int64_t lda,                                               \
      int64_t ldc,                                               \
      bool brg,                                                  \
      bool do_unpack)

INSTANTIATE_TINYGEMM_MXFP4_W4A8_TEMPLATE(at::BFloat16, false);
INSTANTIATE_TINYGEMM_MXFP4_W4A8_TEMPLATE(at::BFloat16, true);
INSTANTIATE_TINYGEMM_MXFP4_W4A8_TEMPLATE(at::Half, false);
INSTANTIATE_TINYGEMM_MXFP4_W4A8_TEMPLATE(at::Half, true);
INSTANTIATE_TINYGEMM_MXFP4_W4A8_TEMPLATE(float, false);
INSTANTIATE_TINYGEMM_MXFP4_W4A8_TEMPLATE(float, true);

// Pack MXFP4 weights [E, OC, K/2] (or [OC, K/2]) and UE8M0 scales [E, OC, K/32] (or [OC, K/32])
// into VNNI4 4-bit blocks with per-channel int8 folding (window [e_max - 3, e_max]).
// Returns:
//   packed_weight : [..., OC, K/2 + 4] uint8  (per 32-N block: 16*K weight bytes + 32*int32 comp)
//   ch_scales     : [..., OC] float32         (per-channel base scale 2^(e_floor - 128))
//   group_shifts  : [..., OC/32, K/32, 32] uint8 (pre-shifted (e_g - e_floor) << 4 in {0, 16, 32, 48})
static std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>>
convert_mxfp4_w4a8_int8_weight_packed_impl(at::Tensor& weight, at::Tensor& scale) {
  CHECK_INPUT(weight);
  CHECK_INPUT(scale);
  TORCH_CHECK(weight.scalar_type() == at::kByte, "convert_mxfp4_w4a8_weight_packed: expect uint8 weight.");
  TORCH_CHECK(scale.scalar_type() == at::kByte, "convert_mxfp4_w4a8_weight_packed: expect uint8 scale.");

  const int64_t ndim = weight.ndimension();
  TORCH_CHECK(ndim == 2 || ndim == 3, "convert_mxfp4_w4a8_weight_packed: expect 2d or 3d weight, got ", ndim);
  TORCH_CHECK(scale.ndimension() == ndim, "convert_mxfp4_w4a8_weight_packed: weight and scale ndim mismatch.");

  const int64_t E = ndim == 3 ? weight.size(0) : 1;
  const int64_t OC = ndim == 3 ? weight.size(1) : weight.size(0);
  const int64_t packed_k_in = ndim == 3 ? weight.size(2) : weight.size(1);
  const int64_t K = packed_k_in * 2;
  const int64_t G = K >> 5;

  constexpr int64_t BLOCK_N = block_size_n();
  static_assert(BLOCK_N == 32);
  TORCH_CHECK(OC % BLOCK_N == 0, "convert_mxfp4_w4a8_weight_packed: OC must be a multiple of 32, got ", OC);
  TORCH_CHECK(K % 32 == 0, "convert_mxfp4_w4a8_weight_packed: K must be a multiple of 32, got ", K);
  TORCH_CHECK(
      scale.size(ndim - 2) == OC && scale.size(ndim - 1) == G, "convert_mxfp4_w4a8_weight_packed: bad scale shape.");
  if (ndim == 3) {
    TORCH_CHECK(scale.size(0) == E, "convert_mxfp4_w4a8_weight_packed: expert dim mismatch.");
  }

  const int64_t NB = OC / BLOCK_N;
  const int64_t KB = mxfp4_w4a8_num_act_groups(K);
  const int64_t packed_row_bytes = get_row_size(CPUQuantMethod::MXFP4_W4A8_INT8, K);
  const int64_t block_bytes = BLOCK_N * packed_row_bytes;

  auto packed_weight = ndim == 3 ? at::empty({E, OC, packed_row_bytes}, weight.options())
                                 : at::empty({OC, packed_row_bytes}, weight.options());
  auto ch_scales = ndim == 3 ? at::empty({E, OC}, weight.options().dtype(at::kFloat))
                             : at::empty({OC}, weight.options().dtype(at::kFloat));
  auto group_shifts =
      ndim == 3 ? at::empty({E, NB, G, BLOCK_N}, weight.options()) : at::empty({NB, G, BLOCK_N}, weight.options());

  const uint8_t* w_in = weight.data_ptr<uint8_t>();
  const uint8_t* s_in = scale.data_ptr<uint8_t>();
  uint8_t* w_out = packed_weight.data_ptr<uint8_t>();
  float* ch_s_out = ch_scales.data_ptr<float>();
  uint8_t* gs_out = group_shifts.data_ptr<uint8_t>();

  at::parallel_for(0, E * NB, 0, [&](int64_t begin, int64_t end) {
    int64_t e{0}, nb{0};
    data_index_init(begin, e, E, nb, NB);

    // Scratch buffer for one 32-channel block: 32 channels x K nibbles (in [0..15]).
    std::vector<uint8_t> block_nibs(BLOCK_N * K);
    std::vector<int32_t> comp(KB * BLOCK_N);
    constexpr int64_t kGroupsPerActBlock = kMxfp4W4A8ActGroupSize >> 5;

    for (int64_t idx = begin; idx < end; ++idx) {
      int64_t n_base = nb * BLOCK_N;
      uint8_t* dst_block = w_out + (e * NB + nb) * block_bytes;
      float* dst_ch_s = ch_s_out + e * OC + n_base;
      uint8_t* dst_gs = gs_out + (e * NB + nb) * G * BLOCK_N;
      std::fill(comp.begin(), comp.end(), 0);

      for (int64_t n0 = 0; n0 < BLOCK_N; ++n0) {
        const int64_t n = n_base + n0;
        const uint8_t* w_row = w_in + (e * OC + n) * packed_k_in;
        const uint8_t* s_row = s_in + (e * OC + n) * G;
        uint8_t* nib_row = block_nibs.data() + n0 * K;

        // 1. Find e_max over non-zero groups only (avoid padding/zero-group distortion).
        int e_max = -1;
        for (int64_t g = 0; g < G; ++g) {
          const uint8_t* wg = w_row + g * 16;
          bool nz = false;
          for (int b = 0; b < 16; ++b) {
            if ((wg[b] & 0x77) != 0) {
              nz = true;
              break;
            }
          }
          if (nz && static_cast<int>(s_row[g]) > e_max) {
            e_max = static_cast<int>(s_row[g]);
          }
        }

        if (e_max < 0) {
          dst_ch_s[n0] = 0.0f;
          std::memset(nib_row, 0, K);
          for (int64_t g = 0; g < G; ++g) {
            dst_gs[g * BLOCK_N + n0] = 0;
          }
          continue;
        }

        const int e_floor = std::max(0, e_max - 3);
        dst_ch_s[n0] = std::ldexp(1.0f, e_floor - 128);

        for (int64_t g = 0; g < G; ++g) {
          const uint8_t* wg = w_row + g * 16;
          uint8_t* ng = nib_row + g * 32;
          const int e_g = static_cast<int>(s_row[g]);
          const int64_t kb = g / kGroupsPerActBlock;
          int32_t sum_q_g = 0;

          if (e_g > e_max) {
            // All-zero group whose stored scale exceeds e_max: zero nibbles and shift 0.
            dst_gs[g * BLOCK_N + n0] = 0;
            std::memset(ng, 0, 32);
          } else if (e_g >= e_floor) {
            const int shift = e_g - e_floor;
            dst_gs[g * BLOCK_N + n0] = static_cast<uint8_t>(shift << 4);
            const int8_t* lut = kMxfp4ToInt8Lut64 + shift * 16;
            for (int b = 0; b < 16; ++b) {
              uint8_t lo = wg[b] & 0xF;
              uint8_t hi = wg[b] >> 4;
              ng[2 * b + 0] = lo;
              ng[2 * b + 1] = hi;
              sum_q_g += lut[lo] + lut[hi];
            }
          } else {
            // Tail group below [e_max - 3, e_max]: re-round into e_floor with shift 0.
            const int d = e_floor - e_g;
            dst_gs[g * BLOCK_N + n0] = 0;
            for (int b = 0; b < 16; ++b) {
              uint8_t lo = round_mxfp4_tail_nibble(wg[b] & 0xF, d);
              uint8_t hi = round_mxfp4_tail_nibble(wg[b] >> 4, d);
              ng[2 * b + 0] = lo;
              ng[2 * b + 1] = hi;
              sum_q_g += kMxfp4ToInt8Lut64[lo] + kMxfp4ToInt8Lut64[hi];
            }
          }
          comp[kb * BLOCK_N + n0] += sum_q_g;
        }
      }

      // 2. Pack [BLOCK_N, K] nibbles into VNNI4 64-byte chunks: [K/4, 16, 4] (lo=n0..15, hi=n16..31).
      const int64_t K4 = K >> 2;
      for (int64_t k4 = 0; k4 < K4; ++k4) {
        uint8_t* dst_k4 = dst_block + k4 * 64;
        const int64_t k_base = k4 * 4;
        for (int64_t n0 = 0; n0 < 16; ++n0) {
          const uint8_t* lo_row = block_nibs.data() + n0 * K + k_base;
          const uint8_t* hi_row = block_nibs.data() + (n0 + 16) * K + k_base;
          dst_k4[n0 * 4 + 0] = static_cast<uint8_t>((hi_row[0] << 4) | lo_row[0]);
          dst_k4[n0 * 4 + 1] = static_cast<uint8_t>((hi_row[1] << 4) | lo_row[1]);
          dst_k4[n0 * 4 + 2] = static_cast<uint8_t>((hi_row[2] << 4) | lo_row[2]);
          dst_k4[n0 * 4 + 3] = static_cast<uint8_t>((hi_row[3] << 4) | lo_row[3]);
        }
      }

      // 3. Append [KB, 32] int32 compensations at the end of the 32-N block.
      int32_t* comp_dst = reinterpret_cast<int32_t*>(dst_block + (K >> 1) * BLOCK_N);
      std::memcpy(comp_dst, comp.data(), KB * BLOCK_N * sizeof(int32_t));

      data_index_step(e, E, nb, NB);
    }
  });

  return std::make_tuple(packed_weight, ch_scales, std::optional<at::Tensor>(group_shifts));
}

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>>
convert_mxfp4_weight_packed(at::Tensor& weight, at::Tensor& scale, int64_t quant_method) {
  if (quant_method == CPUQuantMethod::MXFP4_W4A16) {
    return std::make_tuple(convert_weight_packed(weight), convert_scale_packed(scale), std::nullopt);
  } else if (quant_method == CPUQuantMethod::MXFP4_W4A8_INT8) {
    return convert_mxfp4_w4a8_int8_weight_packed_impl(weight, scale);
  } else {
    TORCH_CHECK(false, "convert_mxfp4_weight_packed: unsupported quant_method ", quant_method);
  }
}

at::Tensor mxfp4_w4a8_scaled_mm_cpu(
    at::Tensor& mat1,
    at::Tensor& mat2,
    at::Tensor& scales2,
    at::Tensor& shifts2,
    const std::optional<at::Tensor>& bias) {
  CHECK_INPUT(mat1);
  CHECK_INPUT(mat2);
  CHECK_INPUT(scales2);
  CHECK_INPUT(shifts2);

  const int64_t M = mat1.size(0);
  const int64_t K = mat1.size(1);
  const int64_t N = mat2.size(0);
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();
  const int64_t KB = mxfp4_w4a8_num_act_groups(K);
  const int64_t packed_K = get_row_size(CPUQuantMethod::MXFP4_W4A8_INT8, K);

  TORCH_CHECK(N % BLOCK_N == 0, "mxfp4_w4a8_scaled_mm_cpu: N must be a multiple of 32.");
  TORCH_CHECK(K % 32 == 0, "mxfp4_w4a8_scaled_mm_cpu: K must be a multiple of 32.");
  CHECK_EQ(mat2.size(1), packed_K);
  CHECK_EQ(scales2.numel(), N);
  CHECK_EQ(shifts2.numel(), N * (K >> 5));

  const auto st = mat1.scalar_type();
  TORCH_CHECK(st == at::kBFloat16 || st == at::kHalf, "mxfp4_w4a8_scaled_mm_cpu: expect A to be bfloat16 or half.");
  TORCH_CHECK(mat2.scalar_type() == at::kByte, "mxfp4_w4a8_scaled_mm_cpu: expect mat2 to be uint8.");
  TORCH_CHECK(scales2.scalar_type() == at::kFloat, "mxfp4_w4a8_scaled_mm_cpu: expect scales2 to be float32.");
  TORCH_CHECK(shifts2.scalar_type() == at::kByte, "mxfp4_w4a8_scaled_mm_cpu: expect shifts2 to be uint8.");

  auto out = at::empty({M, N}, mat1.options());

  const float* bias_ptr = nullptr;
  if (bias.has_value()) {
    CHECK_EQ(bias.value().size(0), N);
    bias_ptr = bias.value().data_ptr<float>();
  }

  const bool use_brgemm = can_use_brgemm<int8_t>(M);
  const int num_threads = at::get_num_threads();
  const int64_t cache_blocks_nb = get_cache_blocks<int8_t>(BLOCK_N * K);
  const int64_t btmp_per_thread = cache_blocks_nb * BLOCK_N * K;

  cpu::Workspace ws;
  const size_t off_btmp = use_brgemm ? ws.reserve<int8_t>(num_threads * btmp_per_thread) : 0;
  const size_t off_aq = ws.reserve<uint8_t>(M * K);
  const size_t off_as = ws.reserve<float>(M * KB);
  const size_t off_azp = ws.reserve<int32_t>(M * KB);
  ws.allocate();
  int8_t* btmp_base = use_brgemm ? ws.ptr<int8_t>(off_btmp) : nullptr;
  uint8_t* aq_ptr = ws.ptr<uint8_t>(off_aq);
  float* as_ptr = ws.ptr<float>(off_as);
  int32_t* azp_ptr = ws.ptr<int32_t>(off_azp);

  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "mxfp4_w4a8_scaled_mm_cpu", [&] {
    AT_DISPATCH_BOOL(bias_ptr != nullptr, has_bias, [&] {
      const scalar_t* __restrict__ mat1_ptr = mat1.data_ptr<scalar_t>();
      // Force serial execution when M * K <= kActQuantParallelThreshold to avoid OpenMP barrier overhead on small-M
      // decode.
      at::parallel_for(0, M, div_up<int64_t>(kActQuantParallelThreshold, K), [&](int64_t begin, int64_t end) {
        for (int64_t m = begin; m < end; ++m) {
          quantize_row_uint8_asym_grouped<scalar_t>(
              aq_ptr + m * K, as_ptr + m * KB, azp_ptr + m * KB, mat1_ptr + m * K, K, kMxfp4W4A8ActGroupSize);
        }
      });

      const int64_t MB = div_up(M, BLOCK_M);
      const int64_t NB = N / BLOCK_N;
      const int64_t G = K >> 5;

      parallel_2d(
          MB,
          NB,
          [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
            int tid = get_thread_num();
            int8_t* Btmp = use_brgemm ? btmp_base + tid * btmp_per_thread : nullptr;
            alignas(64) int32_t Ctmp[BLOCK_M * BLOCK_N];

            loop_2d<int8_t>(mb0, mb1, nb0, nb1, BLOCK_N * K, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
              int64_t mb_start = mb * BLOCK_M;
              int64_t mb_size = std::min(M - mb_start, BLOCK_M);
              int64_t nb_start = nb * BLOCK_N;
              bool do_unpack = (mb == mb0);

              tinygemm_kernel_mxfp4_w4a8<scalar_t, has_bias>(
                  aq_ptr + mb_start * K,
                  mat2.data_ptr<uint8_t>() + nb * BLOCK_N * packed_K,
                  out.data_ptr<scalar_t>() + mb_start * out.stride(0) + nb_start,
                  use_brgemm ? Btmp + nb_offset * BLOCK_N * K : nullptr,
                  Ctmp,
                  as_ptr + mb_start * KB,
                  azp_ptr + mb_start * KB,
                  scales2.data_ptr<float>() + nb_start,
                  shifts2.data_ptr<uint8_t>() + nb * G * BLOCK_N,
                  has_bias ? bias_ptr + nb_start : nullptr,
                  mb_size,
                  BLOCK_N,
                  K,
                  K,
                  out.stride(0),
                  use_brgemm,
                  do_unpack);
            });

            if (use_brgemm) {
              at::native::cpublas::brgemm_release();
            }
          },
          /*m_scale=*/0,
          /*n_scale=*/use_brgemm ? 1 : 0);
    });
  });

  return out;
}
