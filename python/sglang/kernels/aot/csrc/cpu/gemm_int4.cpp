#include <torch/all.h>

#include <algorithm>
#include <cmath>
#include <cstring>

#include "gemm.h"
#include "vec.h"
#include "workspace.h"

namespace {

constexpr int64_t BLOCK_M = block_size_m();
constexpr int64_t BLOCK_N = block_size_n();

// Bit-exact scalar reference for VPMULHRSW((d << 8), m_g) saturated to int8.
inline int8_t int4_fold_scalar(int32_t d, int16_t m_g) {
  const int32_t a = d << 8;
  const int32_t prod = a * static_cast<int32_t>(m_g);
  const int32_t q = ((prod >> 14) + 1) >> 1;
  return static_cast<int8_t>(std::clamp(q, -128, 127));
}

#if defined(CPU_CAPABILITY_AVX512)
#if defined(__AVX512VBMI__)
alignas(64) constexpr uint8_t kZpExpandLo[64] = {
    0,  0,  0,  0,  1,  1,  1,  1,  2,  2,  2,  2,  3,  3,  3,  3,  4,  4,  4,  4,  5,  5,
    5,  5,  6,  6,  6,  6,  7,  7,  7,  7,  8,  8,  8,  8,  9,  9,  9,  9,  10, 10, 10, 10,
    11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15,
};
alignas(64) constexpr uint8_t kZpExpandHi[64] = {
    16, 16, 16, 16, 17, 17, 17, 17, 18, 18, 18, 18, 19, 19, 19, 19, 20, 20, 20, 20, 21, 21,
    21, 21, 22, 22, 22, 22, 23, 23, 23, 23, 24, 24, 24, 24, 25, 25, 25, 25, 26, 26, 26, 26,
    27, 27, 27, 27, 28, 28, 28, 28, 29, 29, 29, 29, 30, 30, 30, 30, 31, 31, 31, 31,
};
#endif

// Matches in-lane _mm512_unpacklo_epi8 / _mm512_unpackhi_epi8 + _mm512_packs_epi16 ordering.
alignas(64) constexpr int16_t kMulIdxLo[32] = {
    0, 0, 0, 0, 1, 1, 1, 1, 4, 4, 4, 4, 5, 5, 5, 5, 8, 8, 8, 8, 9, 9, 9, 9, 12, 12, 12, 12, 13, 13, 13, 13,
};
alignas(64) constexpr int16_t kMulIdxHi[32] = {
    2, 2, 2, 2, 3, 3, 3, 3, 6, 6, 6, 6, 7, 7, 7, 7, 10, 10, 10, 10, 11, 11, 11, 11, 14, 14, 14, 14, 15, 15, 15, 15,
};

template <bool is_sym>
inline void load_int4_group_params_vnni4(
    const int8_t* __restrict__ meta_g,
    __m512i& vz0,
    __m512i& vz1,
    __m512i& vm0_lo,
    __m512i& vm0_hi,
    __m512i& vm1_lo,
    __m512i& vm1_hi) {
  if constexpr (!is_sym) {
#if defined(__AVX512VBMI__)
    __m512i z32 = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(meta_g)));
    vz0 = _mm512_permutexvar_epi8(_mm512_load_si512(reinterpret_cast<const __m512i*>(kZpExpandLo)), z32);
    vz1 = _mm512_permutexvar_epi8(_mm512_load_si512(reinterpret_cast<const __m512i*>(kZpExpandHi)), z32);
#else
    const __m512i bcast4_mask = _mm512_set4_epi32(0x0c0c0c0c, 0x08080808, 0x04040404, 0x00000000);
    __m128i z0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(meta_g));
    __m128i z1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(meta_g + 16));
    vz0 = _mm512_shuffle_epi8(_mm512_cvtepu8_epi32(z0), bcast4_mask);
    vz1 = _mm512_shuffle_epi8(_mm512_cvtepu8_epi32(z1), bcast4_mask);
#endif
  }
  const __m512i idx_lo = _mm512_load_si512(reinterpret_cast<const __m512i*>(kMulIdxLo));
  const __m512i idx_hi = _mm512_load_si512(reinterpret_cast<const __m512i*>(kMulIdxHi));
  const int8_t* m_ptr = is_sym ? meta_g : (meta_g + BLOCK_N);
  __m512i m0 = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m_ptr)));
  __m512i m1 = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m_ptr + 32)));
  vm0_lo = _mm512_permutexvar_epi16(idx_lo, m0);
  vm0_hi = _mm512_permutexvar_epi16(idx_hi, m0);
  vm1_lo = _mm512_permutexvar_epi16(idx_lo, m1);
  vm1_hi = _mm512_permutexvar_epi16(idx_hi, m1);
}

inline void cvt_int4_to_int8_vnni4(
    __m512i packed,
    __m512i vz0,
    __m512i vz1,
    __m512i vm0_lo,
    __m512i vm0_hi,
    __m512i vm1_lo,
    __m512i vm1_hi,
    __m512i mask_0f,
    __m512i vzero,
    __m512i& vb0,
    __m512i& vb1) {
  __m512i d0 = _mm512_sub_epi8(_mm512_and_si512(packed, mask_0f), vz0);
  __m512i d1 = _mm512_sub_epi8(_mm512_and_si512(_mm512_srli_epi16(packed, 4), mask_0f), vz1);

  __m512i r0_lo = _mm512_mulhrs_epi16(_mm512_unpacklo_epi8(vzero, d0), vm0_lo);
  __m512i r0_hi = _mm512_mulhrs_epi16(_mm512_unpackhi_epi8(vzero, d0), vm0_hi);
  vb0 = _mm512_packs_epi16(r0_lo, r0_hi);

  __m512i r1_lo = _mm512_mulhrs_epi16(_mm512_unpacklo_epi8(vzero, d1), vm1_lo);
  __m512i r1_hi = _mm512_mulhrs_epi16(_mm512_unpackhi_epi8(vzero, d1), vm1_hi);
  vb1 = _mm512_packs_epi16(r1_lo, r1_hi);
}

template <typename out_t>
inline void store_int4_w4a8_C_row(out_t* __restrict__ C, __m512 r0, __m512 r1) {
  if constexpr (std::is_same_v<out_t, float>) {
    _mm512_storeu_ps(C + 0, r0);
    _mm512_storeu_ps(C + 16, r1);
  } else {
    using bVec = at::vec::Vectorized<out_t>;
    using fVec = at::vec::Vectorized<float>;
    bVec out_vec = convert_from_float_ext<out_t>(fVec(r0), fVec(r1));
    out_vec.store(C);
  }
}

template <typename out_t, bool first_kb, bool last_kb, bool has_bias>
inline void accum_int4_w4a8_C_tile(
    out_t* __restrict__ C,
    float* __restrict__ Ctmp,
    const int32_t* __restrict__ C32,
    const int32_t* __restrict__ Bcomp,
    const float* __restrict__ Bs,
    const float* __restrict__ bias,
    const float* __restrict__ As_kb,
    const int32_t* __restrict__ Azp_kb,
    int64_t m_size,
    int64_t KB,
    int64_t ldc,
    const Int4ResidualParams& residual = {}) {
  static_assert(BLOCK_N == 32);
  const __m512i vbcomp0 = _mm512_loadu_si512(Bcomp + 0);
  const __m512i vbcomp1 = _mm512_loadu_si512(Bcomp + 16);
  const __m512 vbs0 = _mm512_loadu_ps(Bs + 0);
  const __m512 vbs1 = _mm512_loadu_ps(Bs + 16);
  __m512 vbias0, vbias1;
  if constexpr (last_kb && has_bias) {
    vbias0 = _mm512_loadu_ps(bias + 0);
    vbias1 = _mm512_loadu_ps(bias + 16);
  }

  for (int64_t m = 0; m < m_size; ++m) {
    const __m512 vd0 = _mm512_set1_ps(As_kb[m * KB]);
    const __m512i vzp = _mm512_set1_epi32(Azp_kb[m * KB]);
    const __m512 s0 = _mm512_mul_ps(vd0, vbs0);
    const __m512 s1 = _mm512_mul_ps(vd0, vbs1);
    const __m512 c0 = _mm512_cvtepi32_ps(
        _mm512_sub_epi32(_mm512_load_si512(C32 + m * BLOCK_N + 0), _mm512_mullo_epi32(vbcomp0, vzp)));
    const __m512 c1 = _mm512_cvtepi32_ps(
        _mm512_sub_epi32(_mm512_load_si512(C32 + m * BLOCK_N + 16), _mm512_mullo_epi32(vbcomp1, vzp)));
    __m512 r0, r1;
    if constexpr (first_kb) {
      r0 = _mm512_mul_ps(c0, s0);
      r1 = _mm512_mul_ps(c1, s1);
    } else {
      r0 = _mm512_fmadd_ps(c0, s0, _mm512_load_ps(Ctmp + m * BLOCK_N + 0));
      r1 = _mm512_fmadd_ps(c1, s1, _mm512_load_ps(Ctmp + m * BLOCK_N + 16));
    }
    if constexpr (last_kb) {
      if constexpr (has_bias) {
        r0 = _mm512_add_ps(r0, vbias0);
        r1 = _mm512_add_ps(r1, vbias1);
      }
      if (residual.Bresidual != nullptr) {
        const float* __restrict__ Bresidual = residual.Bresidual;
        const float* __restrict__ row_sums = residual.act_group_sums + m * residual.num_groups;
        for (int64_t g = 0; g < residual.num_groups; ++g) {
          const __m512 vs = _mm512_set1_ps(row_sums[g]);
          const float* res_g = Bresidual + g * BLOCK_N;
          r0 = _mm512_fmadd_ps(vs, _mm512_loadu_ps(res_g + 0), r0);
          r1 = _mm512_fmadd_ps(vs, _mm512_loadu_ps(res_g + 16), r1);
        }
      }
      store_int4_w4a8_C_row<out_t>(C + m * ldc, r0, r1);
    } else {
      _mm512_store_ps(Ctmp + m * BLOCK_N + 0, r0);
      _mm512_store_ps(Ctmp + m * BLOCK_N + 16, r1);
    }
  }
}

template <typename out_t, bool has_bias, bool is_sym, int ROWS>
inline void tinygemm_kernel_nn(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    out_t* __restrict__ C,
    const float* __restrict__ As,
    const int32_t* __restrict__ Azp,
    const float* __restrict__ Bs,
    const int32_t* __restrict__ Bcomp,
    const int8_t* __restrict__ Bmeta,
    const float* __restrict__ bias,
    const Int4ResidualParams& residual,
    int64_t K,
    int64_t group_size,
    int64_t lda,
    int64_t ldc) {
  static_assert(BLOCK_N == 32);
  constexpr int COLS = BLOCK_N / 16;
  constexpr int64_t kMetaBytes = is_sym ? kInt4GroupMetaSymBytes : kInt4GroupMetaAsymBytes;

  const __m512i mask_0f = _mm512_set1_epi8(0x0F);
  const __m512i vzero = _mm512_setzero_si512();
  __m512i vz0 = is_sym ? _mm512_set1_epi8(8) : vzero;
  __m512i vz1 = vz0;

  __m512i va;
  __m512i vb[COLS];
  __m512i vc[ROWS * COLS];
  __m512 vf_acc[ROWS <= 4 ? ROWS * COLS : 1];
  alignas(64) float Ctmp[ROWS > 4 ? ROWS * BLOCK_N : 1];
  if constexpr (ROWS <= 4) {
    Unroll<ROWS * COLS>{}([&](auto i) { vf_acc[i] = _mm512_setzero_ps(); });
  }

  const int64_t lda4 = lda >> 2;
  const int32_t* a_ptr = reinterpret_cast<const int32_t*>(A);
  const int64_t KB = int4_w4a8_num_k_blocks(K);

  for (int64_t kb = 0; kb < KB; ++kb) {
    Unroll<ROWS * COLS>{}([&](auto i) { vc[i] = _mm512_setzero_si512(); });
    const int64_t k_start = kb * kInt4W4A8KBlock;
    const int64_t k_end = std::min(K, k_start + kInt4W4A8KBlock);

    for (int64_t k = k_start; k < k_end;) {
      const int64_t g = k / group_size;
      const int64_t seg_end = std::min(k_end, (g + 1) * group_size);
      const int64_t k4_start = k >> 2;
      const int64_t k4_end = seg_end >> 2;

      __m512i vm0_lo, vm0_hi, vm1_lo, vm1_hi;
      load_int4_group_params_vnni4<is_sym>(Bmeta + g * kMetaBytes, vz0, vz1, vm0_lo, vm0_hi, vm1_lo, vm1_hi);
      if (seg_end < K) {
        _mm_prefetch(reinterpret_cast<const char*>(Bmeta + (g + 1) * kMetaBytes), _MM_HINT_T0);
      }
      const bool prefetch_next = (seg_end < K);

      auto step_k4 = [&](int64_t k4) {
        __m512i packed = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(B + k4 * 64));
        if (prefetch_next) {
          _mm_prefetch(reinterpret_cast<const char*>(B + (k4 + 32) * 64), _MM_HINT_T0);
        }
        cvt_int4_to_int8_vnni4(packed, vz0, vz1, vm0_lo, vm0_hi, vm1_lo, vm1_hi, mask_0f, vzero, vb[0], vb[1]);
        Unroll<ROWS * COLS>{}([&](auto i) {
          constexpr int row = i / COLS;
          constexpr int col = i % COLS;
          if constexpr (col == 0) {
            va = _mm512_set1_epi32(a_ptr[row * lda4 + k4]);
          }
          vc[i] = _mm512_dpbusd_epi32(vc[i], va, vb[col]);
        });
      };

      if constexpr (ROWS <= 4) {
        int64_t k4 = k4_start;
        for (; k4 + 1 < k4_end; k4 += 2) {
          step_k4(k4);
          step_k4(k4 + 1);
        }
        for (; k4 < k4_end; ++k4) {
          step_k4(k4);
        }
      } else {
        for (int64_t k4 = k4_start; k4 < k4_end; ++k4) {
          step_k4(k4);
        }
      }
      k = seg_end;
    }

    __m512i vcomp[COLS];
    __m512 vbs[COLS];
    Unroll<COLS>{}([&](auto col) {
      vcomp[col] = _mm512_loadu_si512(Bcomp + kb * BLOCK_N + col * 16);
      vbs[col] = _mm512_loadu_ps(Bs + kb * BLOCK_N + col * 16);
    });
    Unroll<ROWS>{}([&](auto row) {
      __m512 vd0 = _mm512_set1_ps(As[row * KB + kb]);
      __m512i vzp = _mm512_set1_epi32(Azp[row * KB + kb]);
      Unroll<COLS>{}([&](auto col) {
        __m512i vc_adj = _mm512_sub_epi32(vc[row * COLS + col], _mm512_mullo_epi32(vcomp[col], vzp));
        __m512 c = _mm512_cvtepi32_ps(vc_adj);
        __m512 scale = _mm512_mul_ps(vd0, vbs[col]);
        if constexpr (ROWS <= 4) {
          vf_acc[row * COLS + col] = _mm512_fmadd_ps(c, scale, vf_acc[row * COLS + col]);
        } else {
          if (kb == 0) {
            _mm512_store_ps(Ctmp + row * BLOCK_N + col * 16, _mm512_mul_ps(c, scale));
          } else {
            __m512 prev = _mm512_load_ps(Ctmp + row * BLOCK_N + col * 16);
            _mm512_store_ps(Ctmp + row * BLOCK_N + col * 16, _mm512_fmadd_ps(c, scale, prev));
          }
        }
      });
    });
  }

  __m512 vbias[COLS];
  if constexpr (has_bias) {
    Unroll<COLS>{}([&](auto col) { vbias[col] = _mm512_loadu_ps(bias + col * 16); });
  }
  Unroll<ROWS>{}([&](auto row) {
    __m512 vf[COLS];
    Unroll<COLS>{}([&](auto col) {
      __m512 acc = [&] {
        if constexpr (ROWS <= 4) {
          return vf_acc[row * COLS + col];
        } else {
          return _mm512_load_ps(Ctmp + row * BLOCK_N + col * 16);
        }
      }();
      if constexpr (has_bias) {
        vf[col] = _mm512_add_ps(acc, vbias[col]);
      } else {
        vf[col] = acc;
      }
    });
    if (residual.Bresidual != nullptr) {
      const float* __restrict__ Bresidual = residual.Bresidual;
      const float* __restrict__ row_sums = residual.act_group_sums + row * residual.num_groups;
      for (int64_t g = 0; g < residual.num_groups; ++g) {
        const __m512 vs = _mm512_set1_ps(row_sums[g]);
        const float* res_g = Bresidual + g * BLOCK_N;
        Unroll<COLS>{}([&](auto col) { vf[col] = _mm512_fmadd_ps(vs, _mm512_loadu_ps(res_g + col * 16), vf[col]); });
      }
    }
    store_int4_w4a8_C_row<out_t>(C + row * ldc, vf[0], vf[1]);
  });
}

#define LAUNCH_TINYGEMM_KERNEL_NN(MB_SIZE)              \
  tinygemm_kernel_nn<out_t, has_bias, is_sym, MB_SIZE>( \
      A + mb_start * lda,                               \
      B,                                                \
      C + mb_start * ldc,                               \
      As + mb_start * KB,                               \
      Azp + mb_start * KB,                              \
      Bs,                                               \
      Bcomp,                                            \
      Bmeta,                                            \
      Bbias,                                            \
      residual.slice_rows(mb_start),                    \
      K,                                                \
      group_size,                                       \
      lda,                                              \
      ldc);

// Dual-panel (2 * BLOCK_N = 64 cols) tinygemm kernel: halves A broadcasts and doubles DRAM MLP.
template <typename out_t, bool has_bias, bool is_sym, int ROWS>
inline void tinygemm_kernel_nn_2n(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B0,
    const uint8_t* __restrict__ B1,
    out_t* __restrict__ C,
    const float* __restrict__ As,
    const int32_t* __restrict__ Azp,
    const float* __restrict__ Bs0,
    const float* __restrict__ Bs1,
    const int32_t* __restrict__ Bcomp0,
    const int32_t* __restrict__ Bcomp1,
    const int8_t* __restrict__ Bmeta0,
    const int8_t* __restrict__ Bmeta1,
    const float* __restrict__ bias,
    const Int4ResidualParams& residual0,
    const float* __restrict__ Bresidual1,
    int64_t K,
    int64_t group_size,
    int64_t lda,
    int64_t ldc,
    bool prefetch_past_end) {
  static_assert(BLOCK_N == 32 && ROWS >= 1 && ROWS <= 4);
  constexpr int COLS = 4;
  constexpr int64_t kMetaBytes = is_sym ? kInt4GroupMetaSymBytes : kInt4GroupMetaAsymBytes;

  const __m512i mask_0f = _mm512_set1_epi8(0x0F);
  const __m512i vzero = _mm512_setzero_si512();
  __m512i vz0_a = is_sym ? _mm512_set1_epi8(8) : vzero;
  __m512i vz1_a = vz0_a;
  __m512i vz0_b = vz0_a;
  __m512i vz1_b = vz0_a;

  __m512i vc[ROWS * COLS];
  alignas(64) float Ctmp[ROWS * 64];

  const int64_t lda4 = lda >> 2;
  const int32_t* a_ptr = reinterpret_cast<const int32_t*>(A);
  const int64_t KB = int4_w4a8_num_k_blocks(K);

  for (int64_t kb = 0; kb < KB; ++kb) {
    Unroll<ROWS * COLS>{}([&](auto i) { vc[i] = _mm512_setzero_si512(); });
    const int64_t k_start = kb * kInt4W4A8KBlock;
    const int64_t k_end = std::min(K, k_start + kInt4W4A8KBlock);

    for (int64_t k = k_start; k < k_end;) {
      const int64_t g = k / group_size;
      const int64_t seg_end = std::min(k_end, (g + 1) * group_size);
      const int64_t k4_start = k >> 2;
      const int64_t k4_end = seg_end >> 2;

      __m512i vm0_lo_a, vm0_hi_a, vm1_lo_a, vm1_hi_a;
      __m512i vm0_lo_b, vm0_hi_b, vm1_lo_b, vm1_hi_b;
      load_int4_group_params_vnni4<is_sym>(
          Bmeta0 + g * kMetaBytes, vz0_a, vz1_a, vm0_lo_a, vm0_hi_a, vm1_lo_a, vm1_hi_a);
      load_int4_group_params_vnni4<is_sym>(
          Bmeta1 + g * kMetaBytes, vz0_b, vz1_b, vm0_lo_b, vm0_hi_b, vm1_lo_b, vm1_hi_b);
      if (seg_end < K) {
        _mm_prefetch(reinterpret_cast<const char*>(Bmeta0 + (g + 1) * kMetaBytes), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(Bmeta1 + (g + 1) * kMetaBytes), _MM_HINT_T0);
      }
      const bool do_pf = prefetch_past_end || (seg_end < K);

      for (int64_t k4 = k4_start; k4 < k4_end; ++k4) {
        __m512i p0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(B0 + k4 * 64));
        __m512i p1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(B1 + k4 * 64));
        if (do_pf) {
          _mm_prefetch(reinterpret_cast<const char*>(B0 + (k4 + 32) * 64), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(B1 + (k4 + 32) * 64), _MM_HINT_T0);
        }
        __m512i vb0, vb1, vb2, vb3;
        cvt_int4_to_int8_vnni4(p0, vz0_a, vz1_a, vm0_lo_a, vm0_hi_a, vm1_lo_a, vm1_hi_a, mask_0f, vzero, vb0, vb1);
        cvt_int4_to_int8_vnni4(p1, vz0_b, vz1_b, vm0_lo_b, vm0_hi_b, vm1_lo_b, vm1_hi_b, mask_0f, vzero, vb2, vb3);
        Unroll<ROWS>{}([&](auto row) {
          __m512i va = _mm512_set1_epi32(a_ptr[row * lda4 + k4]);
          vc[row * 4 + 0] = _mm512_dpbusd_epi32(vc[row * 4 + 0], va, vb0);
          vc[row * 4 + 1] = _mm512_dpbusd_epi32(vc[row * 4 + 1], va, vb1);
          vc[row * 4 + 2] = _mm512_dpbusd_epi32(vc[row * 4 + 2], va, vb2);
          vc[row * 4 + 3] = _mm512_dpbusd_epi32(vc[row * 4 + 3], va, vb3);
        });
      }
      k = seg_end;
    }

    const __m512i vcomp[4] = {
        _mm512_loadu_si512(Bcomp0 + kb * BLOCK_N + 0),
        _mm512_loadu_si512(Bcomp0 + kb * BLOCK_N + 16),
        _mm512_loadu_si512(Bcomp1 + kb * BLOCK_N + 0),
        _mm512_loadu_si512(Bcomp1 + kb * BLOCK_N + 16),
    };
    const __m512 vbs[4] = {
        _mm512_loadu_ps(Bs0 + kb * BLOCK_N + 0),
        _mm512_loadu_ps(Bs0 + kb * BLOCK_N + 16),
        _mm512_loadu_ps(Bs1 + kb * BLOCK_N + 0),
        _mm512_loadu_ps(Bs1 + kb * BLOCK_N + 16),
    };
    Unroll<ROWS>{}([&](auto row) {
      __m512 vd0 = _mm512_set1_ps(As[row * KB + kb]);
      __m512i vzp = _mm512_set1_epi32(Azp[row * KB + kb]);
      Unroll<4>{}([&](auto col) {
        __m512 c = _mm512_cvtepi32_ps(_mm512_sub_epi32(vc[row * 4 + col], _mm512_mullo_epi32(vcomp[col], vzp)));
        __m512 scale = _mm512_mul_ps(vd0, vbs[col]);
        if (kb == 0) {
          _mm512_store_ps(Ctmp + row * 64 + col * 16, _mm512_mul_ps(c, scale));
        } else {
          _mm512_store_ps(
              Ctmp + row * 64 + col * 16, _mm512_fmadd_ps(c, scale, _mm512_load_ps(Ctmp + row * 64 + col * 16)));
        }
      });
    });
  }

  __m512 vbias[4];
  if constexpr (has_bias) {
    Unroll<4>{}([&](auto col) { vbias[col] = _mm512_loadu_ps(bias + col * 16); });
  }
  Unroll<ROWS>{}([&](auto row) {
    __m512 vf[4];
    Unroll<4>{}([&](auto col) {
      __m512 acc = _mm512_load_ps(Ctmp + row * 64 + col * 16);
      vf[col] = has_bias ? _mm512_add_ps(acc, vbias[col]) : acc;
    });
    if (residual0.Bresidual != nullptr) {
      const float* __restrict__ Bres0 = residual0.Bresidual;
      const float* __restrict__ Bres1 = Bresidual1;
      const float* __restrict__ row_sums = residual0.act_group_sums + row * residual0.num_groups;
      for (int64_t g = 0; g < residual0.num_groups; ++g) {
        const __m512 vs = _mm512_set1_ps(row_sums[g]);
        const float* r0_g = Bres0 + g * BLOCK_N;
        const float* r1_g = Bres1 + g * BLOCK_N;
        vf[0] = _mm512_fmadd_ps(vs, _mm512_loadu_ps(r0_g + 0), vf[0]);
        vf[1] = _mm512_fmadd_ps(vs, _mm512_loadu_ps(r0_g + 16), vf[1]);
        vf[2] = _mm512_fmadd_ps(vs, _mm512_loadu_ps(r1_g + 0), vf[2]);
        vf[3] = _mm512_fmadd_ps(vs, _mm512_loadu_ps(r1_g + 16), vf[3]);
      }
    }
    store_int4_w4a8_C_row<out_t>(C + row * ldc + 0, vf[0], vf[1]);
    store_int4_w4a8_C_row<out_t>(C + row * ldc + 32, vf[2], vf[3]);
  });
}

#define LAUNCH_TINYGEMM_KERNEL_NN_2N(MB_SIZE)                                                                       \
  tinygemm_kernel_nn_2n<out_dtype, has_bias, is_sym, MB_SIZE>(                                                      \
      input,                                                                                                        \
      B0,                                                                                                           \
      B1,                                                                                                           \
      output + nb * BLOCK_N,                                                                                        \
      input_scales,                                                                                                 \
      input_zps,                                                                                                    \
      weight_scales + nb * KB * BLOCK_N,                                                                            \
      weight_scales + (nb + 1) * KB * BLOCK_N,                                                                      \
      reinterpret_cast<const int32_t*>(B0 + (K >> 1) * BLOCK_N),                                                    \
      reinterpret_cast<const int32_t*>(B1 + (K >> 1) * BLOCK_N),                                                    \
      weight_meta + nb * num_groups * kMetaBytes,                                                                   \
      weight_meta + (nb + 1) * num_groups * kMetaBytes,                                                             \
      has_bias ? (bias + nb * BLOCK_N) : nullptr,                                                                   \
      residual.Bresidual != nullptr                                                                                 \
          ? Int4ResidualParams{residual.Bresidual + nb * num_groups * BLOCK_N, residual.act_group_sums, num_groups} \
          : Int4ResidualParams{},                                                                                   \
      residual.Bresidual != nullptr ? (residual.Bresidual + (nb + 1) * num_groups * BLOCK_N) : nullptr,             \
      K,                                                                                                            \
      group_size,                                                                                                   \
      K,                                                                                                            \
      N,                                                                                                            \
      nb + 2 < nb1);
#endif

template <typename scalar_t>
inline void
compute_row_group_sums(float* __restrict__ sums, const scalar_t* __restrict__ row, int64_t K, int64_t group_size) {
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  constexpr int64_t kVecSize = bVec::size();
  const int64_t num_groups = K / group_size;

  for (int64_t g = 0; g < num_groups; ++g) {
    const scalar_t* src = row + g * group_size;
    fVec acc0(0.0f);
    fVec acc1(0.0f);
    int64_t k = 0;
    for (; k + kVecSize <= group_size; k += kVecSize) {
      auto [v0, v1] = at::vec::convert_to_float(bVec::loadu(src + k));
      acc0 = acc0 + v0;
      acc1 = acc1 + v1;
    }
    float total = at::vec::vec_reduce_all([](fVec& x, fVec& y) { return x + y; }, acc0 + acc1);
    for (; k < group_size; ++k) {
      total += static_cast<float>(src[k]);
    }
    sums[g] = total;
  }
}

template <typename out_dtype, bool has_bias, bool is_sym>
void int4_scaled_mm_kernel_impl(
    const uint8_t* __restrict__ input,
    const float* __restrict__ input_scales,
    const int32_t* __restrict__ input_zps,
    const uint8_t* __restrict__ weight,
    const float* __restrict__ weight_scales,
    const int8_t* __restrict__ weight_meta,
    const Int4ResidualParams& residual,
    const float* __restrict__ bias,
    out_dtype* __restrict__ output,
    int8_t* __restrict__ dequant_weight_temp,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t num_groups) {
  constexpr int64_t kMetaBytes = is_sym ? kInt4GroupMetaSymBytes : kInt4GroupMetaAsymBytes;
  const bool use_brgemm = can_use_brgemm<int8_t>(M);
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = N / BLOCK_N;
  const int64_t group_size = K / num_groups;
  const int64_t KB = int4_w4a8_num_k_blocks(K);
  const int64_t packed_nc_bytes = (K >> 1) * BLOCK_N + KB * BLOCK_N * static_cast<int64_t>(sizeof(int32_t));
  const int64_t cache_blocks_nb = use_brgemm ? (MB > 1 ? get_cache_blocks<int8_t>(BLOCK_N * K) : 1) : 0;
  const int64_t dqB_size_per_thread = cache_blocks_nb * BLOCK_N * K;

  parallel_2d(MB, NB, /* m_scale */ 1, /* n_scale */ 2, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
#if defined(CPU_CAPABILITY_AVX512)
    if (!use_brgemm) {
      int64_t nb = nb0;
      for (; nb + 1 < nb1; nb += 2) {
        const uint8_t* B0 = weight + nb * packed_nc_bytes;
        const uint8_t* B1 = weight + (nb + 1) * packed_nc_bytes;
        switch (M) {
          case 1:
            LAUNCH_TINYGEMM_KERNEL_NN_2N(1);
            break;
          case 2:
            LAUNCH_TINYGEMM_KERNEL_NN_2N(2);
            break;
          case 3:
            LAUNCH_TINYGEMM_KERNEL_NN_2N(3);
            break;
          case 4:
            LAUNCH_TINYGEMM_KERNEL_NN_2N(4);
            break;
          default:
            TORCH_CHECK(false, "int4_scaled_mm_kernel_impl: unexpected tinygemm M ", M);
        }
      }
      if (nb < nb1) {
        const Int4ResidualParams tile_residual =
            residual.Bresidual != nullptr
                ? Int4ResidualParams{residual.Bresidual + nb * num_groups * BLOCK_N, residual.act_group_sums, num_groups}
                : Int4ResidualParams{};
        tinygemm_kernel_int4_w4a8<out_dtype, has_bias, is_sym>(
            input,
            weight + nb * packed_nc_bytes,
            output + nb * BLOCK_N,
            nullptr,
            nullptr,
            input_scales,
            input_zps,
            weight_scales + nb * KB * BLOCK_N,
            weight_meta + nb * num_groups * kMetaBytes,
            has_bias ? (bias + nb * BLOCK_N) : nullptr,
            M,
            BLOCK_N,
            K,
            group_size,
            K,
            N,
            false,
            false,
            tile_residual);
      }
      return;
    }
#endif

    int tid = get_thread_num();
    int8_t* dqB_thread = use_brgemm ? (dequant_weight_temp + tid * dqB_size_per_thread) : nullptr;
    alignas(64) int32_t C32[BLOCK_M * BLOCK_N];

    loop_2d<int8_t>(mb0, mb1, nb0, nb1, BLOCK_N * K, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
      const int64_t m_start = mb * BLOCK_M;
      const int64_t m_size = std::min(M - m_start, BLOCK_M);
      const bool do_unpack = use_brgemm && (mb == mb0);
      int8_t* dqB_nb = use_brgemm ? (dqB_thread + (MB > 1 ? nb_offset * BLOCK_N * K : 0)) : nullptr;
      const Int4ResidualParams tile_residual =
          residual.Bresidual != nullptr
              ? Int4ResidualParams{residual.Bresidual + nb * num_groups * BLOCK_N, residual.act_group_sums + m_start * num_groups, num_groups}
              : Int4ResidualParams{};

      tinygemm_kernel_int4_w4a8<out_dtype, has_bias, is_sym>(
          input + m_start * K,
          weight + nb * packed_nc_bytes,
          output + m_start * N + nb * BLOCK_N,
          dqB_nb,
          C32,
          input_scales + m_start * KB,
          input_zps + m_start * KB,
          weight_scales + nb * KB * BLOCK_N,
          weight_meta + nb * num_groups * kMetaBytes,
          has_bias ? (bias + nb * BLOCK_N) : nullptr,
          m_size,
          BLOCK_N,
          K,
          group_size,
          K,
          N,
          use_brgemm,
          do_unpack,
          tile_residual);
    });

    if (use_brgemm) {
      at::native::cpublas::brgemm_release();
    }
  });
}
#if defined(CPU_CAPABILITY_AVX512)
#undef LAUNCH_TINYGEMM_KERNEL_NN_2N
#endif

}  // anonymous namespace

template <bool is_sym>
void unpack_int4_to_int8(
    int8_t* __restrict__ Btmp,
    const uint8_t* __restrict__ packed_B,
    const int8_t* __restrict__ Bmeta,
    int64_t K,
    int64_t group_size) {
#if defined(CPU_CAPABILITY_AVX512)
  static_assert(BLOCK_N == 32);
  constexpr int64_t kMetaBytes = is_sym ? kInt4GroupMetaSymBytes : kInt4GroupMetaAsymBytes;
  const __m512i mask_0f = _mm512_set1_epi8(0x0F);
  const __m512i vzero = _mm512_setzero_si512();
  __m512i vz0 = is_sym ? _mm512_set1_epi8(8) : vzero;
  __m512i vz1 = vz0;
  const int64_t num_groups = K / group_size;
  const int64_t k4_per_group = group_size >> 2;

  for (int64_t g = 0; g < num_groups; ++g) {
    __m512i vm0_lo, vm0_hi, vm1_lo, vm1_hi;
    load_int4_group_params_vnni4<is_sym>(Bmeta + g * kMetaBytes, vz0, vz1, vm0_lo, vm0_hi, vm1_lo, vm1_hi);

    const uint8_t* b_group = packed_B + g * k4_per_group * 64;
    int8_t* dst_group = Btmp + g * k4_per_group * 128;
    const bool prefetch_next = (g + 1 < num_groups);

    for (int64_t sub = 0; sub < k4_per_group; ++sub) {
      __m512i packed = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(b_group + sub * 64));
      if (prefetch_next) {
        _mm_prefetch(reinterpret_cast<const char*>(b_group + (sub + k4_per_group) * 64), _MM_HINT_T0);
      }
      __m512i vb0, vb1;
      cvt_int4_to_int8_vnni4(packed, vz0, vz1, vm0_lo, vm0_hi, vm1_lo, vm1_hi, mask_0f, vzero, vb0, vb1);
      _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_group + sub * 128 + 0), vb0);
      _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_group + sub * 128 + 64), vb1);
    }
  }
#else
  TORCH_CHECK(false, "unpack_int4_to_int8: scalar path not implemented!");
#endif
}

#define INSTANTIATE_UNPACK_INT4_TO_INT8_TEMPLATE(IS_SYM) \
  template void unpack_int4_to_int8<IS_SYM>(             \
      int8_t* __restrict__ Btmp,                         \
      const uint8_t* __restrict__ packed_B,              \
      const int8_t* __restrict__ Bmeta,                  \
      int64_t K,                                         \
      int64_t group_size)

INSTANTIATE_UNPACK_INT4_TO_INT8_TEMPLATE(false);
INSTANTIATE_UNPACK_INT4_TO_INT8_TEMPLATE(true);

template <typename out_t, bool has_bias, bool is_sym>
void tinygemm_kernel_int4_w4a8(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    out_t* __restrict__ C,
    int8_t* __restrict__ Btmp,
    int32_t* __restrict__ C32,
    const float* __restrict__ As,
    const int32_t* __restrict__ Azp,
    const float* __restrict__ Bs,
    const int8_t* __restrict__ Bmeta,
    const float* __restrict__ Bbias,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t group_size,
    int64_t lda,
    int64_t ldc,
    bool brg,
    bool do_unpack,
    const Int4ResidualParams& residual) {
#if defined(CPU_CAPABILITY_AVX512)
  static_assert(BLOCK_N == 32);
  TORCH_CHECK(N == BLOCK_N, "tinygemm_kernel_int4_w4a8: expect N == 32, got ", N);
  if (residual.Bresidual != nullptr) {
    TORCH_CHECK(
        residual.act_group_sums != nullptr && residual.num_groups > 0,
        "tinygemm_kernel_int4_w4a8: residual.Bresidual requires non-null act_group_sums and positive num_groups");
  }

  const int64_t KB = int4_w4a8_num_k_blocks(K);
  const int32_t* Bcomp = reinterpret_cast<const int32_t*>(B + (K >> 1) * BLOCK_N);

  if (brg) {
    TORCH_CHECK(M <= BLOCK_M, "tinygemm_kernel_int4_w4a8: expect M <= ", BLOCK_M, ", got ", M);
    if (do_unpack) {
      unpack_int4_to_int8<is_sym>(Btmp, B, Bmeta, K, group_size);
    }
    alignas(64) float Ctmp_buf[BLOCK_M * BLOCK_N];
    float* Ctmp = Ctmp_buf;
    if constexpr (std::is_same_v<out_t, float>) {
      if (ldc == BLOCK_N && (reinterpret_cast<uintptr_t>(C) & 63) == 0) {
        Ctmp = C;
      }
    }
    for (int64_t kb = 0; kb < KB; ++kb) {
      const int64_t k0 = kb * kInt4W4A8KBlock;
      const int64_t kb_size = std::min(kInt4W4A8KBlock, K - k0);
      at::native::cpublas::brgemm(
          M, N, kb_size, lda, BLOCK_N, BLOCK_N, /* add_C */ false, A + k0, Btmp + k0 * BLOCK_N, C32);
      const int32_t* Bcomp_kb = Bcomp + kb * BLOCK_N;
      const float* Bs_kb = Bs + kb * BLOCK_N;
      if (kb + 1 == KB) {
        if (kb == 0) {
          accum_int4_w4a8_C_tile<out_t, true, true, has_bias>(
              C, Ctmp, C32, Bcomp_kb, Bs_kb, Bbias, As, Azp, M, KB, ldc, residual);
        } else {
          accum_int4_w4a8_C_tile<out_t, false, true, has_bias>(
              C, Ctmp, C32, Bcomp_kb, Bs_kb, Bbias, As + kb, Azp + kb, M, KB, ldc, residual);
        }
      } else if (kb == 0) {
        accum_int4_w4a8_C_tile<out_t, true, false, has_bias>(C, Ctmp, C32, Bcomp_kb, Bs_kb, Bbias, As, Azp, M, KB, ldc);
      } else {
        accum_int4_w4a8_C_tile<out_t, false, false, has_bias>(
            C, Ctmp, C32, Bcomp_kb, Bs_kb, Bbias, As + kb, Azp + kb, M, KB, ldc);
      }
    }
    return;
  }

  constexpr int64_t kSmallM = 8;
  const int64_t MB = div_up(M, kSmallM);
  for (int64_t mb = 0; mb < MB; ++mb) {
    const int64_t mb_start = mb * kSmallM;
    const int64_t mb_size = std::min(kSmallM, M - mb_start);
    switch (mb_size) {
      case 1:
        LAUNCH_TINYGEMM_KERNEL_NN(1);
        break;
      case 2:
        LAUNCH_TINYGEMM_KERNEL_NN(2);
        break;
      case 3:
        LAUNCH_TINYGEMM_KERNEL_NN(3);
        break;
      case 4:
        LAUNCH_TINYGEMM_KERNEL_NN(4);
        break;
      case 5:
        LAUNCH_TINYGEMM_KERNEL_NN(5);
        break;
      case 6:
        LAUNCH_TINYGEMM_KERNEL_NN(6);
        break;
      case 7:
        LAUNCH_TINYGEMM_KERNEL_NN(7);
        break;
      case 8:
        LAUNCH_TINYGEMM_KERNEL_NN(8);
        break;
      default:
        TORCH_CHECK(false, "tinygemm_kernel_int4_w4a8: unexpected mb_size ", mb_size);
    }
  }
#undef LAUNCH_TINYGEMM_KERNEL_NN
#else
  TORCH_CHECK(false, "tinygemm_kernel_int4_w4a8: scalar path not implemented!");
#endif
}

#define INSTANTIATE_TINYGEMM_INT4_W4A8_TEMPLATE(TYPE, HAS_BIAS, IS_SYM) \
  template void tinygemm_kernel_int4_w4a8<TYPE, HAS_BIAS, IS_SYM>(      \
      const uint8_t* __restrict__ A,                                    \
      const uint8_t* __restrict__ B,                                    \
      TYPE* __restrict__ C,                                             \
      int8_t* __restrict__ Btmp,                                        \
      int32_t* __restrict__ C32,                                        \
      const float* __restrict__ As,                                     \
      const int32_t* __restrict__ Azp,                                  \
      const float* __restrict__ Bs,                                     \
      const int8_t* __restrict__ Bmeta,                                 \
      const float* __restrict__ Bbias,                                  \
      int64_t M,                                                        \
      int64_t N,                                                        \
      int64_t K,                                                        \
      int64_t group_size,                                               \
      int64_t lda,                                                      \
      int64_t ldc,                                                      \
      bool brg,                                                         \
      bool do_unpack,                                                   \
      const Int4ResidualParams& residual)

INSTANTIATE_TINYGEMM_INT4_W4A8_TEMPLATE(at::BFloat16, false, false);
INSTANTIATE_TINYGEMM_INT4_W4A8_TEMPLATE(at::BFloat16, false, true);
INSTANTIATE_TINYGEMM_INT4_W4A8_TEMPLATE(at::BFloat16, true, false);
INSTANTIATE_TINYGEMM_INT4_W4A8_TEMPLATE(at::BFloat16, true, true);
INSTANTIATE_TINYGEMM_INT4_W4A8_TEMPLATE(at::Half, false, false);
INSTANTIATE_TINYGEMM_INT4_W4A8_TEMPLATE(at::Half, false, true);
INSTANTIATE_TINYGEMM_INT4_W4A8_TEMPLATE(at::Half, true, false);
INSTANTIATE_TINYGEMM_INT4_W4A8_TEMPLATE(at::Half, true, true);
INSTANTIATE_TINYGEMM_INT4_W4A8_TEMPLATE(float, false, false);
INSTANTIATE_TINYGEMM_INT4_W4A8_TEMPLATE(float, false, true);
INSTANTIATE_TINYGEMM_INT4_W4A8_TEMPLATE(float, true, false);
INSTANTIATE_TINYGEMM_INT4_W4A8_TEMPLATE(float, true, true);

/*
return: packed_weight, packed_scales, packed_meta (64B sym multipliers or 96B asym qzeros + multipliers)
*/
std::tuple<at::Tensor, at::Tensor, at::Tensor> convert_int4_weight_packed_with_compensation(
    const at::Tensor& weight, const at::Tensor& scales, const at::Tensor& qzeros, bool allow_sym = true) {
  // weight shape = [N, K], scales/qzeros shape = [N, G]
  TORCH_CHECK(weight.dim() == 2, "DA8W4 CPU: Weight should be a 2D tensor for packing");
  TORCH_CHECK(weight.size(1) % 4 == 0, "DA8W4 CPU: K must be a multiple of 4 for VNNI4 packing");

  auto new_scales = scales.dim() == 1 ? scales.unsqueeze(1) : scales;
  auto new_qzeros = qzeros.dim() == 1 ? qzeros.unsqueeze(1) : qzeros;
  new_scales = new_scales.to(at::kFloat).contiguous();
  new_qzeros = new_qzeros.to(at::kByte).contiguous();
  auto weight_contig = weight.contiguous();

  const int64_t N = weight_contig.size(0);
  const int64_t K = weight_contig.size(1);
  const int64_t G = new_scales.size(1);
  TORCH_CHECK(N % BLOCK_N == 0, "DA8W4 CPU: N must be a multiple of ", BLOCK_N, ", got ", N);
  TORCH_CHECK(K % G == 0, "DA8W4 CPU: K must be divisible by num_groups, got K=", K, ", G=", G);
  const int64_t group_size = K / G;
  TORCH_CHECK(group_size % 4 == 0, "DA8W4 CPU: group_size must be a multiple of 4, got ", group_size);
  TORCH_CHECK(
      kInt4W4A8KBlock % group_size == 0 || group_size % kInt4W4A8KBlock == 0,
      "DA8W4 CPU: group_size must divide or be a multiple of ",
      kInt4W4A8KBlock,
      ", got ",
      group_size);

  const uint8_t* w_ptr = weight_contig.data_ptr<uint8_t>();
  const float* s_ptr = new_scales.data_ptr<float>();
  const uint8_t* z_ptr = new_qzeros.data_ptr<uint8_t>();

  bool is_sym = allow_sym;
  if (is_sym) {
    const int64_t total_z = N * G;
    for (int64_t i = 0; i < total_z; ++i) {
      if (z_ptr[i] != 8) {
        is_sym = false;
        break;
      }
    }
  }

  const int64_t Nc = N / BLOCK_N;
  const int64_t KB = int4_w4a8_num_k_blocks(K);
  const int64_t packed_nc_bytes = (K >> 1) * BLOCK_N + KB * BLOCK_N * static_cast<int64_t>(sizeof(int32_t));
  const int64_t meta_bytes = is_sym ? kInt4GroupMetaSymBytes : kInt4GroupMetaAsymBytes;
  const int64_t mul_offset = is_sym ? 0 : BLOCK_N;

  auto blocked_weight = at::empty({Nc, packed_nc_bytes}, weight_contig.options());
  auto blocked_scales = at::empty({Nc, KB, BLOCK_N}, new_scales.options());
  auto blocked_meta = at::empty({Nc, G, meta_bytes}, weight_contig.options().dtype(at::kChar));

  uint8_t* bw_ptr = blocked_weight.data_ptr<uint8_t>();
  float* bs_ptr = blocked_scales.data_ptr<float>();
  int8_t* bm_ptr = blocked_meta.data_ptr<int8_t>();

  const int64_t scale_span = std::max<int64_t>(kInt4W4A8KBlock, group_size);

  at::parallel_for(0, Nc, 1, [&](int64_t begin, int64_t end) {
    for (int64_t nc = begin; nc < end; ++nc) {
      uint8_t* dst_w = bw_ptr + nc * packed_nc_bytes;
      int32_t* dst_comp = reinterpret_cast<int32_t*>(dst_w + (K >> 1) * BLOCK_N);
      float* dst_s = bs_ptr + nc * KB * BLOCK_N;
      int8_t* dst_meta = bm_ptr + nc * G * meta_bytes;

      // Pack 4-bit weights to VNNI4: [K/4, 16, 4], low nibble = n0..15, high nibble = n16..31.
      const int64_t K4 = K >> 2;
      for (int64_t k4 = 0; k4 < K4; ++k4) {
        const int64_t k_base = k4 << 2;
        uint8_t* out_k4 = dst_w + k4 * 64;
        for (int64_t ni = 0; ni < 16; ++ni) {
          const uint8_t* w_lo = w_ptr + (nc * BLOCK_N + ni) * K + k_base;
          const uint8_t* w_hi = w_ptr + (nc * BLOCK_N + 16 + ni) * K + k_base;
          out_k4[ni * 4 + 0] = (w_lo[0] & 0x0F) | ((w_hi[0] & 0x0F) << 4);
          out_k4[ni * 4 + 1] = (w_lo[1] & 0x0F) | ((w_hi[1] & 0x0F) << 4);
          out_k4[ni * 4 + 2] = (w_lo[2] & 0x0F) | ((w_hi[2] & 0x0F) << 4);
          out_k4[ni * 4 + 3] = (w_lo[3] & 0x0F) | ((w_hi[3] & 0x0F) << 4);
        }
      }

      // Compute block scales, per-group fixed-point multipliers, and exact int8 compensation.
      for (int64_t n0 = 0; n0 < BLOCK_N; ++n0) {
        const int64_t n = nc * BLOCK_N + n0;
        const uint8_t* w_row = w_ptr + n * K;
        const float* s_row = s_ptr + n * G;
        const uint8_t* z_row = z_ptr + n * G;

        for (int64_t span0 = 0; span0 < K; span0 += scale_span) {
          const int64_t span1 = std::min(K, span0 + scale_span);
          float max_abs = 0.0f;
          int32_t max_abs_d = 1;
          for (int64_t k = span0; k < span1; ++k) {
            const int64_t g = k / group_size;
            const int32_t d = static_cast<int32_t>(w_row[k]) - static_cast<int32_t>(z_row[g]);
            const float val = std::fabs(s_row[g] * static_cast<float>(d));
            if (val > max_abs) {
              max_abs = val;
              max_abs_d = std::abs(d);
            }
          }
          // Pick largest multiple of max_abs_d <= 127 so the dominant group folds to exact integers without tie bias.
          const int32_t target_max = (127 / std::max(max_abs_d, 1)) * std::max(max_abs_d, 1);
          const float s_block = max_abs > 0.0f ? (max_abs / static_cast<float>(target_max)) : 0.0f;
          const float inv_s_block = s_block > 0.0f ? (1.0f / s_block) : 0.0f;

          const int64_t g0 = span0 / group_size;
          const int64_t g1 = div_up(span1, group_size);
          for (int64_t g = g0; g < g1; ++g) {
            int8_t* meta_g = dst_meta + g * meta_bytes;
            if (!is_sym) {
              meta_g[n0] = static_cast<int8_t>(z_row[g]);
            }
            const float alpha = s_row[g] * inv_s_block;
            const float m_f = std::clamp(std::nearbyint(alpha * 128.0f), -16383.0f, 16383.0f);
            const int16_t m_g = static_cast<int16_t>(m_f);
            std::memcpy(meta_g + mul_offset + n0 * sizeof(int16_t), &m_g, sizeof(int16_t));
          }

          const int64_t kb0 = span0 / kInt4W4A8KBlock;
          const int64_t kb1 = div_up(span1, kInt4W4A8KBlock);
          for (int64_t kb = kb0; kb < kb1; ++kb) {
            dst_s[kb * BLOCK_N + n0] = s_block;
            const int64_t k_start = kb * kInt4W4A8KBlock;
            const int64_t k_end = std::min(K, k_start + kInt4W4A8KBlock);
            int32_t sum = 0;
            for (int64_t k = k_start; k < k_end; ++k) {
              const int64_t g = k / group_size;
              int8_t* meta_g = dst_meta + g * meta_bytes;
              int16_t m_g = 0;
              std::memcpy(&m_g, meta_g + mul_offset + n0 * sizeof(int16_t), sizeof(int16_t));
              const int32_t d = static_cast<int32_t>(w_row[k]) - static_cast<int32_t>(z_row[g]);
              sum += static_cast<int32_t>(int4_fold_scalar(d, m_g));
            }
            dst_comp[kb * BLOCK_N + n0] = sum;
          }
        }
      }
    }
  });

  return std::make_tuple(std::move(blocked_weight), std::move(blocked_scales), std::move(blocked_meta));
}

std::tuple<at::Tensor, at::Tensor>
int4pack(at::Tensor qweight, at::Tensor qzeros, int64_t quant_method_4bit, bool is_symmetric) {
  TORCH_CHECK(qweight.scalar_type() == at::kInt, "qweight must be int32");
  TORCH_CHECK(qzeros.scalar_type() == at::kInt, "qzeros must be int32");
  qweight = qweight.contiguous();
  qzeros = qzeros.contiguous();
  if (quant_method_4bit == CPUQuantAlgo::AWQ) {
    // is_symmetric is GPTQ-only: symmetric AWQ/AutoRound checkpoints store their zero point in qzeros, so it is read
    // as-is.
    auto bitshifts = at::tensor({0, 4, 1, 5, 2, 6, 3, 7}, at::kInt) * 4;
    auto qweight_final = (at::bitwise_right_shift(qweight.unsqueeze(-1), bitshifts) & 0xF)
                             .flatten(-2)
                             .transpose(-1, -2)
                             .contiguous()
                             .to(at::kByte);
    auto qzeros_final =
        (at::bitwise_right_shift(qzeros.unsqueeze(-1), bitshifts) & 0xF).flatten(-2).contiguous().to(at::kByte);
    return std::make_tuple(qweight_final, qzeros_final);
  } else if (quant_method_4bit == CPUQuantAlgo::GPTQ) {
    auto bitshifts = at::arange(0, 32, 4, at::kInt);
    auto qweight_final = (at::bitwise_right_shift(qweight.unsqueeze(-2), bitshifts.view({8, 1})) & 0xF)
                             .flatten(-3, -2)
                             .transpose(-1, -2)
                             .contiguous()
                             .to(at::kByte);
    at::Tensor qzeros_final;
    if (is_symmetric) {
      // Symmetric uint4 uses zero point 2^(4-1)=8.
      auto qz_sizes = qzeros.sizes().vec();
      qz_sizes.back() *= 8;
      qzeros_final = at::full(qz_sizes, 1 << (4 - 1), qzeros.options().dtype(at::kByte));
    } else {
      qzeros_final =
          ((at::bitwise_right_shift(qzeros.unsqueeze(-1), bitshifts) & 0xF) + 1).flatten(-2).contiguous().to(at::kByte);
    }
    return std::make_tuple(qweight_final, qzeros_final);
  } else {
    TORCH_CHECK(false, "CPU int4 pack only support AWQ or GPTQ...");
  }
}

static std::tuple<at::Tensor, at::Tensor, at::Tensor> convert_weight_packed_scale_zp_2d(
    at::Tensor qweight,
    at::Tensor qzeros,
    at::Tensor scales,
    int64_t quant_method_4bit,
    bool is_symmetric,
    bool allow_sym) {
  auto res = int4pack(qweight, qzeros, quant_method_4bit, is_symmetric);
  auto _qweight = std::get<0>(res);
  auto _qzeros = std::get<1>(res).transpose(-2, -1).contiguous();
  auto _scales = scales.transpose(-2, -1).contiguous();
  auto packed = convert_int4_weight_packed_with_compensation(_qweight, _scales, _qzeros, allow_sym);
  return std::make_tuple(std::get<0>(packed), std::get<2>(packed), std::get<1>(packed));
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> convert_weight_packed_scale_zp(
    at::Tensor qweight,  // awq: (*, K, N / 8)  ||  gptq: (*, K / 8, N) , int32
    at::Tensor qzeros,   // awq: (*, K / group_size, N / 8) ||  gptq: (*, K / group_size, N / 8) , int32
    at::Tensor scales,   // awq: (*, K / group_size, N) ||  gptq: (*, K / group_size, N) , bfloat16
    int64_t quant_method_4bit,
    bool is_symmetric) {  // GPTQ only: true forces zero point 8; ignored for AWQ
  if (qweight.dim() == 3) {
    // Pack one expert at a time so 3D MoE weights do not materialize multi-GB int32 intermediates at once.
    const int64_t E = qweight.size(0);
    TORCH_CHECK(E > 0, "convert_weight_packed_scale_zp: expected non-empty expert dimension");
    // Ensure all experts use the same metadata width (64B symmetric vs 96B asymmetric).
    const bool all_sym =
        (quant_method_4bit == CPUQuantAlgo::GPTQ && is_symmetric) ||
        (quant_method_4bit == CPUQuantAlgo::AWQ && qzeros.eq(static_cast<int32_t>(0x88888888)).all().item<bool>()) ||
        (quant_method_4bit == CPUQuantAlgo::GPTQ && qzeros.eq(static_cast<int32_t>(0x77777777)).all().item<bool>());
    auto first =
        convert_weight_packed_scale_zp_2d(qweight[0], qzeros[0], scales[0], quant_method_4bit, is_symmetric, all_sym);
    auto make_3d = [E](const at::Tensor& t) {
      auto sizes = t.sizes().vec();
      sizes.insert(sizes.begin(), E);
      auto out = at::empty(sizes, t.options());
      out[0].copy_(t);
      return out;
    };
    auto blocked_weight = make_3d(std::get<0>(first));
    auto blocked_qzeros = make_3d(std::get<1>(first));
    auto blocked_scales = make_3d(std::get<2>(first));
    for (int64_t i = 1; i < E; ++i) {
      auto res =
          convert_weight_packed_scale_zp_2d(qweight[i], qzeros[i], scales[i], quant_method_4bit, is_symmetric, all_sym);
      blocked_weight[i].copy_(std::get<0>(res));
      blocked_qzeros[i].copy_(std::get<1>(res));
      blocked_scales[i].copy_(std::get<2>(res));
    }
    return std::make_tuple(std::move(blocked_weight), std::move(blocked_qzeros), std::move(blocked_scales));
  }

  return convert_weight_packed_scale_zp_2d(qweight, qzeros, scales, quant_method_4bit, is_symmetric, true);
}

at::Tensor int4_scaled_mm_cpu_with_quant(
    const at::Tensor& input,
    const at::Tensor& weight,
    const at::Tensor& weight_scales,
    const at::Tensor& weight_qzeros,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& weight_residual,
    at::ScalarType output_dtype) {
  int64_t M_a = input.size(0);
  int64_t K_a = input.size(1);
  int64_t lda = input.stride(0);

  const auto st = input.scalar_type();
  TORCH_CHECK(
      st == at::kBFloat16 || st == at::kHalf, "int4_scaled_mm_cpu_with_quant: expect A to be bfloat16 or half.");

  auto out_sizes = input.sizes().vec();
  int64_t N = weight_scales.size(0) * weight_scales.size(-1);
  out_sizes.back() = N;
  auto output = at::empty(out_sizes, input.options());

  const int64_t Nc = weight.size(0);
  TORCH_CHECK(N == Nc * BLOCK_N, "DA8W4: weight and input shapes mismatch");
  const int64_t num_groups = weight_qzeros.size(1);
  TORCH_CHECK(
      num_groups > 0 && K_a % num_groups == 0,
      "DA8W4: num_groups must be positive and divide K, got K=",
      K_a,
      ", num_groups=",
      num_groups);
  const int64_t group_size = K_a / num_groups;
  const bool is_sym = weight_qzeros.size(2) == kInt4GroupMetaSymBytes;
  const int64_t KB = int4_w4a8_num_k_blocks(K_a);

  const bool has_residual = weight_residual.has_value();
  if (has_residual) {
    TORCH_CHECK(
        weight_residual->scalar_type() == at::kFloat && weight_residual->is_contiguous() &&
            weight_residual->dim() == 3 && weight_residual->size(0) == Nc && weight_residual->size(1) == num_groups &&
            weight_residual->size(2) == BLOCK_N,
        "DA8W4: weight_residual must be a contiguous fp32 tensor of shape [Nc, num_groups, BLOCK_N]");
  }

  const uint8_t* b_ptr = weight.data_ptr<uint8_t>();
  const float* b_scales_ptr = weight_scales.data_ptr<float>();
  const int8_t* b_meta_ptr = weight_qzeros.data_ptr<int8_t>();
  const float* b_residual_ptr = has_residual ? weight_residual->data_ptr<float>() : nullptr;
  const float* bias_ptr = bias.has_value() ? bias.value().data_ptr<float>() : nullptr;
  int num_threads = at::get_num_threads();
  const bool use_brgemm = can_use_brgemm<int8_t>(M_a);
  const int64_t MB = div_up(M_a, BLOCK_M);
  const int64_t dqB_size_per_thread =
      use_brgemm ? (MB > 1 ? int64_t(get_cache_blocks<int8_t>(BLOCK_N * K_a)) : 1) * BLOCK_N * K_a : 0;

  cpu::Workspace ws;
  const size_t off_dqB = dqB_size_per_thread > 0 ? ws.reserve<int8_t>(num_threads * dqB_size_per_thread) : 0;
  const size_t off_aq = ws.reserve<uint8_t>(M_a * K_a);
  const size_t off_as = ws.reserve<float>(M_a * KB);
  const size_t off_azp = ws.reserve<int32_t>(M_a * KB);
  const size_t off_sums = has_residual ? ws.reserve<float>(M_a * num_groups) : 0;
  ws.allocate();
  int8_t* dqB_temp_ptr = dqB_size_per_thread > 0 ? ws.ptr<int8_t>(off_dqB) : nullptr;
  uint8_t* Aq_data = ws.ptr<uint8_t>(off_aq);
  float* As_data = ws.ptr<float>(off_as);
  int32_t* Azp_data = ws.ptr<int32_t>(off_azp);
  float* act_group_sums_ptr = has_residual ? ws.ptr<float>(off_sums) : nullptr;

  AT_DISPATCH_REDUCED_FLOATING_TYPES(output_dtype, "int4_scaled_mm_cpu_with_quant", [&] {
    const scalar_t* __restrict__ A_data = input.data_ptr<scalar_t>();
    scalar_t* __restrict__ c_ptr = output.data_ptr<scalar_t>();
    // Force serial execution when M_a * K_a <= kActQuantParallelThreshold to avoid OpenMP barrier overhead on small-M
    // decode.
    at::parallel_for(0, M_a, div_up<int64_t>(kActQuantParallelThreshold, K_a), [&](int64_t begin, int64_t end) {
      for (int64_t m = begin; m < end; ++m) {
        quantize_row_uint8_asym_grouped<scalar_t>(
            Aq_data + m * K_a, As_data + m * KB, Azp_data + m * KB, A_data + m * lda, K_a, kInt4W4A8KBlock);
        if (has_residual) {
          compute_row_group_sums<scalar_t>(act_group_sums_ptr + m * num_groups, A_data + m * lda, K_a, group_size);
        }
      }
    });
    const Int4ResidualParams residual =
        has_residual ? Int4ResidualParams{b_residual_ptr, act_group_sums_ptr, num_groups} : Int4ResidualParams{};
    AT_DISPATCH_BOOL(bias.has_value(), has_bias, [&] {
      AT_DISPATCH_BOOL(is_sym, is_sym_val, [&] {
        int4_scaled_mm_kernel_impl<scalar_t, has_bias, is_sym_val>(
            Aq_data,
            As_data,
            Azp_data,
            b_ptr,
            b_scales_ptr,
            b_meta_ptr,
            residual,
            bias_ptr,
            c_ptr,
            dqB_temp_ptr,
            M_a,
            N,
            K_a,
            num_groups);
      });
    });
  });

  return output;
}

// int4 gemm dispatch api register
at::Tensor int4_scaled_mm_cpu(
    at::Tensor& x,
    at::Tensor& w,
    at::Tensor& w_zeros,
    at::Tensor& w_scales,
    std::optional<at::Tensor> bias,
    std::optional<at::Tensor> w_residual) {
  return int4_scaled_mm_cpu_with_quant(x, w, w_scales, w_zeros, bias, w_residual, x.scalar_type());
}
