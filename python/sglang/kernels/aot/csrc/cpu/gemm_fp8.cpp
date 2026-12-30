#include "common.h"
#include "gemm.h"
#include "vec.h"
#include "workspace.h"

namespace {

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

    __m512bh bf16_0 = CVT_FP8_TO_BF16(b8_0);
    __m512bh bf16_1 = CVT_FP8_TO_BF16(b8_1);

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

template <typename scalar_t, typename packed_t, FP8ScaleMode scale_mode, bool has_bias, int BLOCK_M, int BLOCK_N>
struct tinygemm_kernel_nn {
  template <typename out_t>
  static inline void apply(
      const scalar_t* __restrict__ A,
      const packed_t* __restrict__ B,
      out_t* __restrict__ C,
      const float* __restrict__ bias,
      const float* __restrict__ scale,
      int64_t K,
      int64_t lda,
      int64_t ldb,
      int64_t ldc,
      int64_t block_size_K) {
    TORCH_CHECK(false, "tinygemm_kernel_nn: scalar path not implemented!");
  }
};

#if defined(CPU_CAPABILITY_AVX512)
template <FP8ScaleMode scale_mode, bool has_bias, int BLOCK_M, int BLOCK_N>
struct tinygemm_kernel_nn<at::BFloat16, at::Float8_e4m3fn, scale_mode, has_bias, BLOCK_M, BLOCK_N> {
  template <typename out_t>
  static inline void apply(
      const at::BFloat16* __restrict__ A,
      const at::Float8_e4m3fn* __restrict__ B,
      out_t* __restrict__ C,
      const float* __restrict__ bias,
      const float* __restrict__ scale,
      int64_t K,
      int64_t lda,
      int64_t ldb,
      int64_t ldc,
      int64_t block_size_K) {
    constexpr int ROWS = BLOCK_M;
    constexpr int COLS = BLOCK_N / 16;

    // prefetch distance
    constexpr int PREFETCH_SIZE_K = 64;
    constexpr int PREFETCH_SIZE_KB = 1;

    __m512bh va;
    __m512bh vb[COLS];
    __m512 vc[ROWS * COLS];
    __m512 vsum[ROWS * COLS];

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
          vb[col + 0] = CVT_FP8_TO_BF16(_mm512_extracti32x8_epi32(b8, 0));
          vb[col + 1] = CVT_FP8_TO_BF16(_mm512_extracti32x8_epi32(b8, 1));
        }
      }
      vsum[i] = _mm512_dpbf16_ps(vsum[i], va, vb[col]);
    };

    if constexpr (scale_mode == FP8ScaleMode::BlockWise) {
      const int64_t KB = div_up(K, (int64_t)BLOCK_K);
      constexpr int64_t BLOCK_K2 = BLOCK_K >> 1;
      for (int64_t kb = 0; kb < KB; ++kb) {
        int64_t kb_start = kb * BLOCK_K2;
        int64_t kb_end = std::min(K >> 1, kb_start + BLOCK_K2);
        __m512 vscale = _mm512_mul_ps(_mm512_set1_ps(scale[kb]), vexp);
        if constexpr (PREFETCH_SIZE_KB > 0) {
          _mm_prefetch(scale + kb + PREFETCH_SIZE_KB, _MM_HINT_T0);
        }
        Unroll<ROWS * COLS>{}([&](auto i) { vsum[i] = _mm512_setzero_ps(); });
        for (int k = kb_start; k < kb_end; ++k) {
          Unroll<ROWS * COLS>{}(compute, k);
        }
        Unroll<ROWS * COLS>{}([&](auto i) { vc[i] = _mm512_fmadd_ps(vsum[i], vscale, vc[i]); });
      }
    } else {
      Unroll<ROWS * COLS>{}([&](auto i) { vsum[i] = _mm512_setzero_ps(); });
      const int64_t K2 = K >> 1;
      for (int64_t k = 0; k < K2; ++k) {
        Unroll<ROWS * COLS>{}(compute, k);
      }
      if constexpr (scale_mode == FP8ScaleMode::PerChannel) {
        Unroll<ROWS * COLS>{}([&](auto i) {
          constexpr int col = i % COLS;
          __m512 vscale = _mm512_mul_ps(_mm512_loadu_ps(scale + col * 16), vexp);
          vc[i] = _mm512_fmadd_ps(vsum[i], vscale, vc[i]);
        });
      } else {
        const __m512 vscale = _mm512_mul_ps(_mm512_set1_ps(scale[0]), vexp);
        Unroll<ROWS * COLS>{}([&](auto i) { vc[i] = _mm512_fmadd_ps(vsum[i], vscale, vc[i]); });
      }
    }

    auto storec = [&](auto i) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;
      if constexpr (std::is_same_v<out_t, float>) {
        _mm512_storeu_ps(C + row * ldc + col * 16, vc[row * COLS + col]);
      } else {
        // for COLS = 2, 4 use 512bit store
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

#define LAUNCH_TINYGEMM_KERNEL_NN(MB_SIZE, NB_SIZE)                                      \
  tinygemm_kernel_nn<scalar_t, packed_t, scale_mode, has_bias, MB_SIZE, NB_SIZE>::apply( \
      A + mb_start * lda,                                                                \
      B + nb_start * 2,                                                                  \
      C + mb_start * ldc + nb_start,                                                     \
      has_bias ? bias + nb_start : nullptr,                                              \
      scale,                                                                             \
      K,                                                                                 \
      lda,                                                                               \
      ldb,                                                                               \
      ldc,                                                                               \
      block_size_K);

template <typename scalar_t, typename packed_t, FP8ScaleMode scale_mode, bool has_bias>
struct brgemm {
  template <typename out_t>
  static inline void apply(
      const scalar_t* __restrict__ A,
      const packed_t* __restrict__ B,
      out_t* __restrict__ C,
      scalar_t* __restrict__ Btmp,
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
    TORCH_CHECK(false, "struct brgemm: primary template not implemented!");
  }
};

template <FP8ScaleMode scale_mode, bool has_bias>
struct brgemm<at::BFloat16, at::Float8_e4m3fn, scale_mode, has_bias> {
  template <typename out_t>
  static inline void apply(
      const at::BFloat16* __restrict__ A,
      const at::Float8_e4m3fn* __restrict__ B,
      out_t* __restrict__ C,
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
    const int ldb_tmp = BLOCK_N;

    if (do_unpack) {
      if constexpr (scale_mode == FP8ScaleMode::BlockWise) {
        for (int k = 0; k < K; k += BLOCK_K) {
          int kb_size = std::min(BLOCK_K, K - k);
          int idx = k >> 7;  // k / BLOCK_K where BLOCK_K = 128
          unpack_B(Btmp + k * ldb_tmp, B + k * ldb, N, kb_size, ldb, ldb_tmp, scale[idx]);
        }
      } else {
        unpack_B(Btmp, B, N, K, ldb, ldb_tmp);
      }
    }

    constexpr PostOpScale post_scale = (scale_mode == FP8ScaleMode::BlockWise)    ? PostOpScale::None
                                       : (scale_mode == FP8ScaleMode::PerChannel) ? PostOpScale::PerChannel
                                                                                  : PostOpScale::PerTensor;
    constexpr float scale_bias = (scale_mode == FP8ScaleMode::BlockWise) ? 1.0f : kFP8_BIAS_F;
    brgemm_with_post_op<out_t, post_scale, has_bias>(
        A, Btmp, C, Ctmp, scale, bias, M, N, K, lda, ldb_tmp, ldc, scale_bias);
  }
};

template <typename scalar_t, typename packed_t, FP8ScaleMode scale_mode, bool has_bias, typename out_t>
void tinygemm_kernel(
    const scalar_t* __restrict__ A,
    const packed_t* __restrict__ B,
    out_t* __restrict__ C,
    scalar_t* __restrict__ Btmp,
    float* __restrict__ Ctmp,
    const float* __restrict__ scale,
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
    brgemm<scalar_t, packed_t, scale_mode, has_bias>::apply(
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
          TORCH_CHECK(false, "Unexpected block size, ", mb_size, "x", nb_size);
      }
    }
  }
}

struct Fp8ThreadGroups {
  int64_t rows = 0;
  int64_t cols = 0;

  int64_t count() const {
    return rows * cols;
  }
};

std::pair<int64_t, int64_t> fp8_tile_range(int64_t tiles, int64_t groups, int64_t index) {
  const int64_t extra = tiles % groups;
  const int64_t begin = index * (tiles / groups) + std::min(index, extra);
  return {begin, begin + tiles / groups + (index < extra)};
}

template <typename func_t>
void parallel_fp8_tiles(int64_t row_tiles, int64_t col_tiles, Fp8ThreadGroups groups, const func_t& run_task) {
  const int64_t tasks = groups.count();
#if defined(_OPENMP)
#pragma omp parallel num_threads(tasks)
#endif
  {
    const int64_t tid = get_thread_num();
#if defined(_OPENMP)
    const int64_t team_size = omp_get_num_threads();
#else
    const int64_t team_size = 1;
#endif
    for (int64_t task = tid; task < tasks; task += team_size) {
      const auto [row_first, row_last] = fp8_tile_range(row_tiles, groups.rows, task / groups.cols);
      const auto [col_first, col_last] = fp8_tile_range(col_tiles, groups.cols, task % groups.cols);
      run_task(task, row_first, row_last, col_first, col_last);
    }
    at::native::cpublas::brgemm_release();
  }
}

// NB: fp8 scaled mm kernel implementation
template <typename scalar_t, typename packed_t, FP8ScaleMode scale_mode, typename func_t>
void fp8_scaled_mm_kernel_impl(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ mat1,
    const packed_t* __restrict__ mat2,
    const float* __restrict__ scales2,
    const float* __restrict__ bias,
    scalar_t* __restrict__ buffer,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t mat1_strideM,
    int64_t out_strideM,
    int64_t block_size_K,
    int64_t buffer_size_per_thread,
    const func_t& scale_offset_per_block,
    Fp8ThreadGroups groups) {
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);

  const bool use_brgemm = buffer != nullptr;
  const int64_t packed_K = get_row_size<packed_t>(K);

  const int m_scale = use_brgemm ? 1 : 0;
  const int n_scale = use_brgemm ? 4 : 0;
  AT_DISPATCH_BOOL(bias != nullptr, has_bias, [&] {
    auto run_range = [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
      int tid = get_thread_num();
      scalar_t* __restrict__ Btmp = use_brgemm ? buffer + tid * buffer_size_per_thread : nullptr;
      alignas(64) float Ctmp[BLOCK_M * BLOCK_N];

      loop_2d<packed_t>(mb0, mb1, nb0, nb1, BLOCK_N * K, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
        const float* scale_ptr = scales2 + scale_offset_per_block(nb);

        int64_t mb_start = mb * BLOCK_M;
        int64_t mb_size = std::min(M - mb_start, BLOCK_M);
        int64_t nb_start = nb * BLOCK_N;
        int64_t nb_size = std::min(N - nb_start, BLOCK_N);

        // only do unpacking for the first row
        bool do_unpack = (mb == mb0);

        tinygemm_kernel<scalar_t, packed_t, scale_mode, has_bias>(
            /*   A            */ mat1 + mb_start * mat1_strideM,
            /*   B            */ mat2 + nb_start * packed_K,  // nb * BLOCK_N * K
            /*   C            */ out + mb_start * out_strideM + nb_start,
            /*   Btmp         */ use_brgemm ? Btmp + nb_offset * BLOCK_N * K : nullptr,
            /*   Ctmp         */ Ctmp,
            /*   scale        */ scale_ptr,
            /*   bias         */ has_bias ? bias + nb_start : nullptr,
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
    };
    if (groups.count() != 0) {
      parallel_fp8_tiles(MB, NB, groups, [&](int64_t, int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
        run_range(mb0, mb1, nb0, nb1);
      });
    } else {
      parallel_2d(MB, NB, m_scale, n_scale, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
        run_range(mb0, mb1, nb0, nb1);
        if (use_brgemm) {
          at::native::cpublas::brgemm_release();
        }
      });
    }
  });
}

struct Fp8GemmPlan {
  int64_t panel_cols = 0;
  std::optional<int64_t> prefill_depth;
  Fp8ThreadGroups groups;
};

#if defined(CPU_CAPABILITY_AVX512)
constexpr int64_t PREFILL_TILE = 64;
constexpr int64_t PREFILL_MIN_ROWS = 16 * PREFILL_TILE;

Fp8GemmPlan plan_fp8_gemm(int64_t rows, int64_t cols, int64_t depth, int64_t threads) {
  constexpr int64_t PACK_N = block_size_n();
  if (rows < PREFILL_MIN_ROWS || cols < 2 * PACK_N || depth < 8 * TILE_K || cols % PACK_N || depth % TILE_K) {
    return {};
  }

  const int64_t half_l2_bytes = get_cache_blocks<char>(1);
  const int64_t l2_bytes = 2 * half_l2_bytes;
  const int64_t row_tiles = div_up(rows, PREFILL_TILE);
  const bool long_depth = depth * (PREFILL_TILE + 4 * PACK_N) * static_cast<int64_t>(sizeof(at::BFloat16)) > l2_bytes;
  const int64_t panel_cols = cols < 4 * PACK_N || (long_depth && row_tiles <= threads) ? 2 * PACK_N : 4 * PACK_N;
  const int64_t col_tiles = div_up(cols, panel_cols);
  const bool use_prefill = long_depth || (rows >= 2 * PREFILL_MIN_ROWS && row_tiles * col_tiles >= 4 * threads);
  const int64_t depth_stride_bytes = (PREFILL_TILE + panel_cols) * sizeof(at::BFloat16);
  const int64_t reuse_groups = div_up<int64_t>(row_tiles, 8);
  const int64_t target_groups =
      row_tiles < threads
          ? reuse_groups
          : std::max<int64_t>(reuse_groups, std::ceil(std::sqrt(static_cast<double>(row_tiles) * threads / col_tiles)));
  const int64_t max_groups = std::min(row_tiles, threads);
  int64_t best_tiles = row_tiles * col_tiles;
  for (int64_t groups = 1; groups <= max_groups; ++groups) {
    const int64_t col_groups = std::min(col_tiles, threads / groups);
    best_tiles = std::min(best_tiles, div_up(row_tiles, groups) * div_up(col_tiles, col_groups));
  }

  Fp8GemmPlan plan;
  int64_t best_score = std::numeric_limits<int64_t>::max();
  for (int64_t groups = 1; groups <= max_groups; ++groups) {
    const int64_t col_groups = std::min(col_tiles, threads / groups);
    const int64_t max_row_tiles = div_up(row_tiles, groups);
    const int64_t max_tiles = max_row_tiles * div_up(col_tiles, col_groups);
    if (max_tiles * 10 > best_tiles * 11) {
      continue;
    }
    std::optional<int64_t> prefill_depth;
    if (use_prefill) {
      const int64_t accum_bytes = max_row_tiles * PREFILL_TILE * panel_cols * sizeof(float);
      const int64_t max_depth_tiles =
          std::min(half_l2_bytes, l2_bytes * 3 / 4 - accum_bytes) / depth_stride_bytes / TILE_K;
      if (max_depth_tiles <= 0) {
        continue;
      }
      const int64_t depth_tiles = depth / TILE_K;
      prefill_depth = div_up(depth_tiles, div_up(depth_tiles, max_depth_tiles)) * TILE_K;
    }
    const int64_t score = long_depth ? groups : std::abs(groups - target_groups) * 4 + threads - groups * col_groups;
    if (score < best_score) {
      best_score = score;
      plan = Fp8GemmPlan{panel_cols, prefill_depth, {groups, col_groups}};
    }
  }
  return plan;
}

template <PostOpScale post_scale>
void fp8_prefill(
    const at::Tensor& input,
    const at::Tensor& weight,
    const float* scale,
    const float* bias,
    at::Tensor& output,
    int64_t tile_cols,
    int64_t tile_depth,
    Fp8ThreadGroups groups) {
  constexpr int64_t PACK_N = block_size_n();
  const int64_t M = input.size(0);
  const int64_t N = weight.size(0);
  const int64_t K = weight.size(1);
  const int64_t lda = input.stride(0);
  const int64_t row_tiles = div_up(M, PREFILL_TILE);
  const int64_t col_tiles = div_up(N, tile_cols);
  const int64_t tasks = groups.count();
  const int64_t accum_rows = div_up(row_tiles, groups.rows) * PREFILL_TILE;
  auto panels = at::empty({tasks, tile_depth * tile_cols}, input.options());
  auto accumulators = at::empty({tasks, accum_rows * tile_cols}, input.options().dtype(at::kFloat));
  const auto* A = input.data_ptr<at::BFloat16>();
  const auto* B = weight.data_ptr<at::Float8_e4m3fn>();
  auto* C = output.data_ptr<at::BFloat16>();
  auto* panels_ptr = panels.data_ptr<at::BFloat16>();
  auto* accumulators_ptr = accumulators.data_ptr<float>();

  AT_DISPATCH_BOOL(bias != nullptr, has_bias, [&] {
    parallel_fp8_tiles(
        row_tiles, col_tiles, groups,
        [&](int64_t task, int64_t row_first, int64_t row_last, int64_t col_first, int64_t col_last) {
        auto* panel = panels_ptr + task * tile_depth * tile_cols;
        auto* acc = accumulators_ptr + task * accum_rows * tile_cols;
        for (int64_t col_tile = col_first; col_tile < col_last; ++col_tile) {
          const int64_t col = col_tile * tile_cols;
          const int64_t width = std::min(tile_cols, N - col);
          for (int64_t kb = 0; kb < K; kb += tile_depth) {
            const int64_t depth = std::min(tile_depth, K - kb);
            for (int64_t offset = 0; offset < width; offset += PACK_N) {
              unpack_B(panel + offset * 2, B + (col + offset) * K + kb * PACK_N, PACK_N, depth, PACK_N, width);
            }
            for (int64_t row_tile = row_first; row_tile < row_last; ++row_tile) {
              const int64_t row = row_tile * PREFILL_TILE;
              const int64_t height = std::min(PREFILL_TILE, M - row);
              auto* partial = acc + (row_tile - row_first) * PREFILL_TILE * tile_cols;
              at::native::cpublas::brgemm(
                  height, width, depth, lda, width, tile_cols, kb != 0, A + row * lda + kb, panel, partial);
              if (kb + depth == K) {
                BrgemmPostOp<at::BFloat16, post_scale, has_bias>::apply(
                  C + row * N + col,
                  partial,
                  post_scale == PostOpScale::PerChannel ? scale + col : scale,
                  has_bias ? bias + col : nullptr,
                  height,
                  width,
                  N,
                  tile_cols,
                  kFP8_BIAS_F);
              }
            }
          }
        }
        });
  });
}
#endif

template <FP8ScaleMode scale_mode, typename func_t>
at::Tensor fp8_scaled_mm_dispatch(
    const at::Tensor& mat1,
    const at::Tensor& packed_w,
    const float* scales_ptr,
    const std::optional<at::Tensor>& bias,
    at::ScalarType out_dtype,
    int64_t block_size_K,
    const func_t& scale_offset_per_block) {
  const int64_t M = mat1.size(0);
  const int64_t N = packed_w.size(0);
  const int64_t K = packed_w.size(1);

  TORCH_CHECK(mat1.scalar_type() == at::kBFloat16, "fp8_scaled_mm_cpu: expect A to be bfloat16.");
  TORCH_CHECK(out_dtype == at::kBFloat16, "fp8_scaled_mm_cpu: expect out_dtype to be bfloat16.");
  TORCH_CHECK(packed_w.scalar_type() == at::kFloat8_e4m3fn, "fp8_scaled_mm_cpu: expect mat2 to be fp8_e4m3.");

  auto out = at::empty({M, N}, mat1.options().dtype(out_dtype));
  const float* bias_ptr = nullptr;
  if (bias.has_value()) {
    CHECK_EQ(bias.value().size(0), N);
    bias_ptr = bias.value().data_ptr<float>();
  }

  const int num_threads = at::get_num_threads();
  Fp8GemmPlan plan;
#if defined(CPU_CAPABILITY_AVX512)
  if constexpr (scale_mode != FP8ScaleMode::BlockWise) {
    plan = plan_fp8_gemm(M, N, K, num_threads);
  }

  if (plan.prefill_depth && N <= K / 2 && *plan.prefill_depth <= K / 3) {
    constexpr auto post_scale =
        scale_mode == FP8ScaleMode::PerChannel ? PostOpScale::PerChannel : PostOpScale::PerTensor;
    fp8_prefill<post_scale>(
        mat1, packed_w, scales_ptr, bias_ptr, out, plan.panel_cols, *plan.prefill_depth, plan.groups);
    return out;
  }
#endif

  constexpr int64_t BLOCK_N = block_size_n();
  constexpr int64_t FULL_K_MIN_COL_TILES_PER_THREAD = 8;
  const bool use_full_k_groups = div_up(N, BLOCK_N) >= FULL_K_MIN_COL_TILES_PER_THREAD * num_threads;
  const bool use_brgemm = can_use_brgemm<at::Float8_e4m3fn>(M);
  const int64_t size_per_thread = static_cast<int64_t>(get_cache_blocks<at::Float8_e4m3fn>(BLOCK_N * K)) * BLOCK_N * K;

  cpu::Workspace ws;
  auto* buffer = use_brgemm ? ws.alloc<at::BFloat16>(num_threads * size_per_thread) : nullptr;
  fp8_scaled_mm_kernel_impl<at::BFloat16, at::Float8_e4m3fn, scale_mode>(
      out.data_ptr<at::BFloat16>(),
      mat1.data_ptr<at::BFloat16>(),
      packed_w.data_ptr<at::Float8_e4m3fn>(),
      scales_ptr,
      bias_ptr,
      buffer,
      M,
      N,
      K,
      mat1.stride(0),
      out.stride(0),
      block_size_K,
      size_per_thread,
      scale_offset_per_block,
      use_full_k_groups ? plan.groups : Fp8ThreadGroups{});

  return out;
}

}  // anonymous namespace

// tinygemm interface
template <typename scalar_t, typename out_t, FP8ScaleMode scale_mode>
void tinygemm_kernel(
    const scalar_t* __restrict__ A,
    const at::Float8_e4m3fn* __restrict__ B,
    out_t* __restrict__ C,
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
    tinygemm_kernel<scalar_t, at::Float8_e4m3fn, scale_mode, true>(
        A, B, C, Btmp, Ctmp, scale, Bbias, M, N, K, lda, ldb, ldc, brg, block_size_K, do_unpack);
    return;
  }
  tinygemm_kernel<scalar_t, at::Float8_e4m3fn, scale_mode, false>(
      A, B, C, Btmp, Ctmp, scale, nullptr, M, N, K, lda, ldb, ldc, brg, block_size_K, do_unpack);
}

#define INSTANTIATE_TINYGEMM_TEMPLATE(TYPE_A, TYPE_OUT, SCALE_MODE) \
  template void tinygemm_kernel<TYPE_A, TYPE_OUT, SCALE_MODE>(      \
      const TYPE_A* __restrict__ A,                                 \
      const at::Float8_e4m3fn* __restrict__ B,                      \
      TYPE_OUT* __restrict__ C,                                     \
      TYPE_A* __restrict__ Btmp,                                    \
      float* __restrict__ Ctmp,                                     \
      const float* __restrict__ Bbias,                              \
      const float* __restrict__ scale,                              \
      int64_t M,                                                    \
      int64_t N,                                                    \
      int64_t K,                                                    \
      int64_t lda,                                                  \
      int64_t ldb,                                                  \
      int64_t ldc,                                                  \
      bool brg,                                                     \
      int64_t block_size_K,                                         \
      bool do_unpack)

INSTANTIATE_TINYGEMM_TEMPLATE(at::BFloat16, at::BFloat16, FP8ScaleMode::BlockWise);
INSTANTIATE_TINYGEMM_TEMPLATE(at::BFloat16, at::BFloat16, FP8ScaleMode::PerTensor);
INSTANTIATE_TINYGEMM_TEMPLATE(at::BFloat16, float, FP8ScaleMode::BlockWise);
INSTANTIATE_TINYGEMM_TEMPLATE(at::BFloat16, float, FP8ScaleMode::PerChannel);
INSTANTIATE_TINYGEMM_TEMPLATE(at::Half, at::Half, FP8ScaleMode::BlockWise);
INSTANTIATE_TINYGEMM_TEMPLATE(at::Half, at::Half, FP8ScaleMode::PerTensor);
INSTANTIATE_TINYGEMM_TEMPLATE(at::Half, float, FP8ScaleMode::BlockWise);
INSTANTIATE_TINYGEMM_TEMPLATE(at::Half, float, FP8ScaleMode::PerChannel);

at::Tensor fp8_scaled_mm_cpu(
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

  const int64_t N = mat2.size(0);
  const int64_t K = mat2.size(1);

  CHECK_EQ(mat1.size(1), K);
  CHECK_DIM(2, mat1);
  CHECK_DIM(2, mat2);

  TORCH_CHECK(block_size.size() == 2, "fp8_scaled_mm_cpu: expect block_size.size() to be 2.");
  const int64_t block_size_N = block_size[0];
  const int64_t block_size_K = block_size[1];

  constexpr int64_t BLOCK_N = block_size_n();
  // block_size_N == 1 selects the per-channel scale layout: one scale value
  // per output row (`scales2` is [N, 1]), constant across the whole of K.
  const bool per_channel = (block_size_N == 1);
  TORCH_CHECK(
      per_channel || block_size_N % BLOCK_N == 0,
      "fp8_scaled_mm_cpu: expect block_size_N to be 1 (per-channel) or a multiple of BLOCK_N");
  TORCH_CHECK(
      per_channel ? block_size_K == K : block_size_K == BLOCK_K,
      "fp8_scaled_mm_cpu: expect block_size_K to equal K for per-channel scales, or BLOCK_K for block quant");
  CHECK_EQ(scales2.size(0), div_up(N, block_size_N));
  CHECK_EQ(scales2.size(1), div_up(K, block_size_K));

  const int64_t scale_size_K = div_up(K, block_size_K);
  if (per_channel) {
    return fp8_scaled_mm_dispatch<FP8ScaleMode::PerChannel>(
        mat1, packed_w, scales2.data_ptr<float>(), bias, out_dtype, block_size_K, [](int64_t nb) {
          return nb * BLOCK_N;
        });
  }
  const int64_t blocks_n_per_group = block_size_N / BLOCK_N;
  return fp8_scaled_mm_dispatch<FP8ScaleMode::BlockWise>(
      mat1, packed_w, scales2.data_ptr<float>(), bias, out_dtype, block_size_K, [=](int64_t nb) {
        return (nb / blocks_n_per_group) * scale_size_K;
      });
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

  CHECK_EQ(mat1.size(1), mat2.size(1));
  CHECK_DIM(2, mat1);
  CHECK_DIM(2, mat2);
  TORCH_CHECK(scales2.scalar_type() == at::kFloat, "fp8_per_tensor_scaled_mm_cpu: expect scales2 to be float32.");
  TORCH_CHECK(scales2.numel() == 1, "fp8_per_tensor_scaled_mm_cpu: expect scales2 to have one element.");

  const float scale_val = scales2.item<float>();
  return fp8_scaled_mm_dispatch<FP8ScaleMode::PerTensor>(
      mat1, packed_w, &scale_val, bias, out_dtype, BLOCK_K, [](int64_t) { return int64_t(0); });
}
