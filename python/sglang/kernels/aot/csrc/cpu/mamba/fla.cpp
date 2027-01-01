#include <numeric>

#include "common.h"
#include "gemm.h"
#include "vec.h"
#include "vec_pack.h"
#include "workspace.h"

// [NOTE] GDN / KDA Prefill & Decode Optimizations on AMX CPU
//   * Wave-tiling & fusion (GDN & KDA prefill):
//     - Fully fused intra+inter in per-thread L1d/L2 stack buffers (0 MB global temp) when [num_seqs * Hv]
//       achieves high thread utilization (GDN uses adaptive CHUNK_SIZE=32 for Dv-split NV=2/4 to fit state+intra
//       in L1d and halve duplicated intra work, CHUNK_SIZE=64 for NV=1); otherwise wave-tiled via cpu::Workspace
//       (2 MB hugepages, L3-resident) with Dv-split inter when num_seqs * Hv < num_threads.
//     - Optional in-place `out` reuse on both chunk_gated_delta_rule_cpu and chunk_kda_cpu to avoid cold page faults.
//   * Intra-chunk:
//     - GDN: fuse optional gating (softplus+sigmoid, 2D/3D strided a/b), chunk-local cumsum, l2norm(q, k),
//       factored exp(g[i] - g[j]) = exp(g[i] - g_ref) / exp(g[j] - g_ref) decay+mask (zero d_buf, 4 vector exps
//       vs 136 when span <= 152), solve_tril (C=32/64), and recompute_w_u.
//     - KDA: midpoint-referenced BC=64 (1 BRGEMM) / BC=32 (2 BRGEMMs) intra-chunk Aqk/Akk when block gate
//       span <= 152 (BC=16/exact fallback for extreme gates); FP32 forward-substitution solve_tril;
//       fuse qg/k_beta_g/v_beta directly into VNNI2 layout; reuse d_sub in Step 6 & kg_T.
//   * Inter-chunk (unified GDN / KDA):
//     - Fuse state decay into VNNI2 pack_vnni2, fuse v2' = u - w @ S directly into VNNI2 v_packed, and fuse
//       [w; qg] @ S into a single AMX BRGEMM.
//     - Update FP32 state in-place with AMX BF16 BRGEMM: C(FP32) += A(BF16) * B(BF16).
//   * Recurrent decode & MTP verify (GDN & KDA):
//     - Two-pass sequential row-major AVX-512 state update (all BV columns in ZMM registers) eliminating strided
//       passes, single-load dpbf16 L2-norm, _mm512_exp_u20_ps + _mm512_rcp14_nr_ps KDA gate, zero host dtype-cast/
//       contiguous copies, Dv-splitting for small bs * Hv, and 2-step register-fused WY blocks for linear-chain MTP.

#if defined(CPU_CAPABILITY_AVX512)

namespace {

constexpr int kHeadDim = 128;
constexpr int kChunkSize = 64;

// Split Dv across threads (NV in {1, 2, 4}) only when num_tasks < num_threads and splitting
// strictly reduces max per-thread state work.
inline int64_t select_dv_split(int64_t num_tasks, int64_t num_threads) {
  int64_t best_nv = 1;
  if (num_tasks > 0 && num_tasks < num_threads) {
    int64_t best_max = div_up(num_tasks, num_threads);
    const int64_t m2 = div_up(num_tasks * 2, num_threads);
    if (m2 * best_nv < best_max * 2) {
      best_nv = 2;
      best_max = m2;
    }
    const int64_t m4 = div_up(num_tasks * 4, num_threads);
    if (m4 * best_nv < best_max * 4) {
      best_nv = 4;
    }
  }
  return best_nv;
}

// * convert to vnni format, expect contiguous input and output
//     from [K/2, 2, N] FP32 to [K/2, N, 2] BF16
// * update src: GDN multiplies all rows by g_decay[0] (exp(g_last)); KDA multiplies row k by g_decay[k]
template <typename scalar_t, int K, int N, bool IS_KDA = false>
void pack_vnni2(
    scalar_t* __restrict__ dst, float* __restrict__ src, const float* __restrict__ g_decay, int ld_src, int ld_dst) {
  static_assert(K % 32 == 0);
  static_assert(N % 32 == 0);

  const float scalar_scale = IS_KDA ? 1.0f : g_decay[0];
  constexpr int KB = K / 2;
  constexpr int NB = N / 32;

  const __m512 vd_scalar = _mm512_set1_ps(scalar_scale);

  for (int kb = 0; kb < KB; ++kb) {
    const int k0 = kb * 2 + 0;
    const int k1 = kb * 2 + 1;
    const __m512 vd0 = IS_KDA ? _mm512_set1_ps(g_decay[k0]) : vd_scalar;
    const __m512 vd1 = IS_KDA ? _mm512_set1_ps(g_decay[k1]) : vd_scalar;
    float* __restrict__ src0 = src + k0 * ld_src;
    float* __restrict__ src1 = src + k1 * ld_src;
    scalar_t* __restrict__ dst_row = dst + kb * ld_dst * 2;

    Unroll<NB>{}([&](auto nb) {
      __m512 v00 = _mm512_loadu_ps(src0 + nb * 32);
      __m512 v01 = _mm512_loadu_ps(src0 + nb * 32 + 16);
      __m512 v10 = _mm512_loadu_ps(src1 + nb * 32);
      __m512 v11 = _mm512_loadu_ps(src1 + nb * 32 + 16);
      __m512i s0 = (__m512i)_mm512_cvtne2ps_pbh(v01, v00);
      __m512i s1 = (__m512i)_mm512_cvtne2ps_pbh(v11, v10);

      auto [d0, d1] = transpose_2x32_16bit(s0, s1);
      _mm512_storeu_si512(dst_row + nb * 64, d0);
      _mm512_storeu_si512(dst_row + nb * 64 + 32, d1);

      // update src in-place
      _mm512_storeu_ps(src0 + nb * 32, _mm512_mul_ps(v00, vd0));
      _mm512_storeu_ps(src0 + nb * 32 + 16, _mm512_mul_ps(v01, vd0));
      _mm512_storeu_ps(src1 + nb * 32, _mm512_mul_ps(v10, vd1));
      _mm512_storeu_ps(src1 + nb * 32 + 16, _mm512_mul_ps(v11, vd1));
    });
  }
}

template <typename scalar_t, int SIZE>
inline void fill_stub(scalar_t* __restrict__ out, float val) {
  using Vec = at::vec::Vectorized<scalar_t>;
  constexpr int kVecSize = Vec::size();
  static_assert(SIZE % kVecSize == 0);
  const Vec data_vec = Vec(static_cast<scalar_t>(val));
#pragma GCC unroll 8
  for (int d = 0; d < SIZE; d += kVecSize) {
    data_vec.store(out + d);
  }
}

template <typename scalar_t>
inline void fill_stub(scalar_t* __restrict__ out, scalar_t val, int64_t size) {
  using Vec = at::vec::Vectorized<scalar_t>;
  constexpr int64_t kVecSize = Vec::size();
  const Vec data_vec(val);
  int64_t d = 0;
  for (; d <= size - kVecSize; d += kVecSize) {
    data_vec.store(out + d);
  }
  for (; d < size; ++d) {
    out[d] = val;
  }
}

template <typename scalar_t>
inline void copy_stub(scalar_t* __restrict__ out, const scalar_t* __restrict__ src, int64_t size) {
  using Vec = at::vec::Vectorized<scalar_t>;
  constexpr int64_t kVecSize = Vec::size();
  int64_t d = 0;
  for (; d <= size - kVecSize; d += kVecSize) {
    Vec::loadu(src + d).store(out + d);
  }
  for (; d < size; ++d) {
    out[d] = src[d];
  }
}

template <typename scalar_t, int D, bool has_scale>
struct l2norm_kernel;

template <int D, bool has_scale>
struct l2norm_kernel<at::BFloat16, D, has_scale> {
  static inline void apply(
      at::BFloat16* __restrict__ out,
      const at::BFloat16* __restrict__ input,
      float eps,
      float scale = 1.f / std::sqrt(D)) {
    static_assert(D % 32 == 0);
    constexpr int COLS = D / 32;

    __m512bh va[COLS];
    __m512 vrscale;

    __m512 vscale = _mm512_set1_ps(scale);

    // step 1: load input and do reduce with avx512-bf16
    __m512 vsum = _mm512_set1_ps(0.f);
    auto reduce = [&](auto col) {
      va[col] = (__m512bh)(_mm512_loadu_si512(input + col * 32));
      vsum = _mm512_dpbf16_ps(vsum, va[col], va[col]);
    };
    Unroll<COLS>{}(reduce);

    float sqsum = _mm512_reduce_add_ps(vsum);
    float rscale = 1.f / std::sqrt(sqsum + eps);
    vrscale = _mm512_set1_ps(rscale);

    // step 2: apply scale to output
    auto map = [&](auto col) {
      __m512i a16 = (__m512i)va[col];
      __m512 va0 = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(a16, 0));
      __m512 va1 = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(a16, 1));
      va0 = _mm512_mul_ps(va0, vrscale);
      va1 = _mm512_mul_ps(va1, vrscale);
      // keep the mul order same as torch code:
      //   query = l2norm(query) * scale
      if constexpr (has_scale) {
        va0 = _mm512_mul_ps(va0, vscale);
        va1 = _mm512_mul_ps(va1, vscale);
      }
      _mm512_storeu_si512(out + col * 32, (__m512i)(_mm512_cvtne2ps_pbh(va1, va0)));
    };
    Unroll<COLS>{}(map);
  }
};

// Fused GDN decay + causal masking (zero d_buf):
//   Aqk_out[i, j] = attn_qk[i, j] * exp(g[i] - g[j])           (j <= i, BF16)
//   L_f32[i, j]   = -attn_kk[i, j] * beta[i] * exp(g[i] - g[j]) (j < i,  FP32)
// When g_max - g_min <= 152.0f, factors exp(g[i] - g[j]) = exp(g[i] - g_ref) / exp(g[j] - g_ref)
// using 4 vector exps + 4 _mm512_rcp14_nr_ps instead of 136 vector exps.
template <typename scalar_t, int CHUNK_SIZE>
struct gdn_apply_decay_mask_kernel;

template <int CHUNK_SIZE>
struct gdn_apply_decay_mask_kernel<at::BFloat16, CHUNK_SIZE> {
  static inline void apply(
      at::BFloat16* __restrict__ Aqk_out,
      float* __restrict__ L_f32,
      const float* __restrict__ attn_qk,
      const float* __restrict__ attn_kk,
      const float* __restrict__ g,
      const float* __restrict__ beta,
      int size,
      float g_min,
      float g_max) {
    static_assert(CHUNK_SIZE % 16 == 0);
    constexpr int COLS = CHUNK_SIZE / 16;
    const __m512 vzero = _mm512_setzero_ps();
    const __m256i vzero_bf16 = _mm256_setzero_si256();

    if (g_max - g_min <= 152.0f) {
      const float g_ref = 0.5f * (g_min + g_max);
      const __m512 vg_ref = _mm512_set1_ps(g_ref);
      alignas(64) float ep[CHUNK_SIZE];
      __m512 ven[COLS];
      Unroll<COLS>{}([&](auto col) {
        __m512 vep = _mm512_fexp_u20_ps(_mm512_sub_ps(_mm512_loadu_ps(g + col * 16), vg_ref));
        _mm512_storeu_ps(ep + col * 16, vep);
        ven[col] = _mm512_rcp14_nr_ps(vep);
      });

      for (int row = 0; row < size; ++row) {
        const float ep_r = ep[row];
        const __m512 vep_r = _mm512_set1_ps(ep_r);
        const __m512 vneg_beta_ep_r = _mm512_set1_ps(-beta[row] * ep_r);
        const float* __restrict__ qk_row = attn_qk + row * CHUNK_SIZE;
        const float* __restrict__ kk_row = attn_kk + row * CHUNK_SIZE;
        at::BFloat16* __restrict__ aqk_dst = Aqk_out + row * CHUNK_SIZE;
        float* __restrict__ l_dst = L_f32 + row * CHUNK_SIZE;

        Unroll<COLS>{}([&](auto col) {
          const int len_qk = std::max(0, std::min(row + 1 - static_cast<int>(col) * 16, 16));
          if (len_qk == 0) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(aqk_dst + col * 16), vzero_bf16);
            _mm512_storeu_ps(l_dst + col * 16, vzero);
          } else if (len_qk == 16) {
            __m512 vqk = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(qk_row + col * 16), ven[col]), vep_r);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(aqk_dst + col * 16), (__m256i)_mm512_cvtneps_pbh(vqk));
            const int len_kk = std::min(row - static_cast<int>(col) * 16, 16);
            if (len_kk == 16) {
              __m512 vkk = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(kk_row + col * 16), ven[col]), vneg_beta_ep_r);
              _mm512_storeu_ps(l_dst + col * 16, vkk);
            } else {
              const __mmask16 m_kk = static_cast<__mmask16>((1u << len_kk) - 1u);
              __m512 vkk = _mm512_mul_ps(
                  _mm512_mul_ps(_mm512_maskz_loadu_ps(m_kk, kk_row + col * 16), ven[col]), vneg_beta_ep_r);
              _mm512_storeu_ps(l_dst + col * 16, vkk);
            }
          } else {
            const __mmask16 m_qk = static_cast<__mmask16>((1u << len_qk) - 1u);
            __m512 vqk = _mm512_mul_ps(_mm512_mul_ps(_mm512_maskz_loadu_ps(m_qk, qk_row + col * 16), ven[col]), vep_r);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(aqk_dst + col * 16), (__m256i)_mm512_cvtneps_pbh(vqk));
            const int len_kk = len_qk - 1;
            if (len_kk > 0) {
              const __mmask16 m_kk = static_cast<__mmask16>((1u << len_kk) - 1u);
              __m512 vkk = _mm512_mul_ps(
                  _mm512_mul_ps(_mm512_maskz_loadu_ps(m_kk, kk_row + col * 16), ven[col]), vneg_beta_ep_r);
              _mm512_storeu_ps(l_dst + col * 16, vkk);
            } else {
              _mm512_storeu_ps(l_dst + col * 16, vzero);
            }
          }
        });
      }
    } else {
      __m512 vg_cols[COLS];
      Unroll<COLS>{}([&](auto col) { vg_cols[col] = _mm512_loadu_ps(g + col * 16); });
      for (int row = 0; row < size; ++row) {
        const __m512 vg_r = _mm512_set1_ps(g[row]);
        const __m512 vneg_beta = _mm512_set1_ps(-beta[row]);
        const float* __restrict__ qk_row = attn_qk + row * CHUNK_SIZE;
        const float* __restrict__ kk_row = attn_kk + row * CHUNK_SIZE;
        at::BFloat16* __restrict__ aqk_dst = Aqk_out + row * CHUNK_SIZE;
        float* __restrict__ l_dst = L_f32 + row * CHUNK_SIZE;

        Unroll<COLS>{}([&](auto col) {
          const int len_qk = std::max(0, std::min(row + 1 - static_cast<int>(col) * 16, 16));
          if (len_qk == 0) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(aqk_dst + col * 16), vzero_bf16);
            _mm512_storeu_ps(l_dst + col * 16, vzero);
          } else {
            const __mmask16 m_qk = static_cast<__mmask16>((1u << len_qk) - 1u);
            // zero the masked lanes: j > i can overflow to inf, and 0 * inf is NaN
            __m512 vd = _mm512_maskz_mov_ps(m_qk, _mm512_fexp_u20_ps(_mm512_sub_ps(vg_r, vg_cols[col])));
            __m512 vqk = _mm512_mul_ps(_mm512_maskz_loadu_ps(m_qk, qk_row + col * 16), vd);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(aqk_dst + col * 16), (__m256i)_mm512_cvtneps_pbh(vqk));
            const int len_kk = std::max(0, std::min(row - static_cast<int>(col) * 16, 16));
            if (len_kk > 0) {
              const __mmask16 m_kk = static_cast<__mmask16>((1u << len_kk) - 1u);
              __m512 vkk = _mm512_mul_ps(_mm512_mul_ps(_mm512_maskz_loadu_ps(m_kk, kk_row + col * 16), vneg_beta), vd);
              _mm512_storeu_ps(l_dst + col * 16, vkk);
            } else {
              _mm512_storeu_ps(l_dst + col * 16, vzero);
            }
          }
        });
      }
    }
  }
};
// Forward substitution in FP32: solves A = (I + L)^{-1} in-place on L_f32 (strict lower)
// and writes BF16 A (unit diagonal) to attn2. Shared by GDN and KDA.
template <typename scalar_t, int CHUNK_SIZE>
struct solve_tril_fp32_kernel;

template <>
struct solve_tril_fp32_kernel<at::BFloat16, 32> {
  static inline void apply(at::BFloat16* __restrict__ attn2, float* __restrict__ L_f32, int size) {
    constexpr int CHUNK_SIZE = 32;
    const __m512i vzero = _mm512_setzero_si512();
    _mm512_storeu_si512(attn2, vzero);
    attn2[0] = static_cast<at::BFloat16>(1.0f);

    for (int i = 1; i < size; ++i) {
      float* __restrict__ row_i = L_f32 + i * CHUNK_SIZE;
      __m512 s0 = _mm512_loadu_ps(row_i + 0);
      __m512 s1 = _mm512_loadu_ps(row_i + 16);

      const int k1 = std::min(i, 16);
      for (int k = 1; k < k1; ++k) {
        const __m512 va = _mm512_set1_ps(row_i[k]);
        const float* __restrict__ rk = L_f32 + k * CHUNK_SIZE;
        s0 = _mm512_fmadd_ps(va, _mm512_loadu_ps(rk + 0), s0);
      }
      for (int k = 16; k < i; ++k) {
        const __m512 va = _mm512_set1_ps(row_i[k]);
        const float* __restrict__ rk = L_f32 + k * CHUNK_SIZE;
        s0 = _mm512_fmadd_ps(va, _mm512_loadu_ps(rk + 0), s0);
        s1 = _mm512_fmadd_ps(va, _mm512_loadu_ps(rk + 16), s1);
      }

      _mm512_storeu_ps(row_i + 0, s0);
      _mm512_storeu_ps(row_i + 16, s1);

      at::BFloat16* __restrict__ a_dst = attn2 + i * CHUNK_SIZE;
      _mm512_storeu_si512(a_dst, (__m512i)_mm512_cvtne2ps_pbh(s1, s0));
      a_dst[i] = static_cast<at::BFloat16>(1.0f);
    }
  }
};

template <>
struct solve_tril_fp32_kernel<at::BFloat16, 64> {
  static inline void apply(at::BFloat16* __restrict__ attn2, float* __restrict__ L_f32, int size) {
    constexpr int CHUNK_SIZE = 64;

    // Row 0 of A = (I + L)^{-1} is [1, 0, ..., 0]
    const __m512i vzero = _mm512_setzero_si512();
    _mm512_storeu_si512(attn2, vzero);
    _mm512_storeu_si512(attn2 + 32, vzero);
    attn2[0] = static_cast<at::BFloat16>(1.0f);

    // Branchless/maskless k-bands directly in FP32, converting each finished row to BF16
    for (int i = 1; i < size; ++i) {
      float* __restrict__ row_i = L_f32 + i * CHUNK_SIZE;
      __m512 s0 = _mm512_loadu_ps(row_i + 0);
      __m512 s1 = _mm512_loadu_ps(row_i + 16);
      __m512 s2 = _mm512_loadu_ps(row_i + 32);
      __m512 s3 = _mm512_loadu_ps(row_i + 48);

      const int k1 = std::min(i, 16);
      for (int k = 1; k < k1; ++k) {
        const __m512 va = _mm512_set1_ps(row_i[k]);
        const float* __restrict__ rk = L_f32 + k * CHUNK_SIZE;
        s0 = _mm512_fmadd_ps(va, _mm512_loadu_ps(rk + 0), s0);
      }
      const int k2 = std::min(i, 32);
      for (int k = 16; k < k2; ++k) {
        const __m512 va = _mm512_set1_ps(row_i[k]);
        const float* __restrict__ rk = L_f32 + k * CHUNK_SIZE;
        s0 = _mm512_fmadd_ps(va, _mm512_loadu_ps(rk + 0), s0);
        s1 = _mm512_fmadd_ps(va, _mm512_loadu_ps(rk + 16), s1);
      }
      const int k3 = std::min(i, 48);
      for (int k = 32; k < k3; ++k) {
        const __m512 va = _mm512_set1_ps(row_i[k]);
        const float* __restrict__ rk = L_f32 + k * CHUNK_SIZE;
        s0 = _mm512_fmadd_ps(va, _mm512_loadu_ps(rk + 0), s0);
        s1 = _mm512_fmadd_ps(va, _mm512_loadu_ps(rk + 16), s1);
        s2 = _mm512_fmadd_ps(va, _mm512_loadu_ps(rk + 32), s2);
      }
      for (int k = 48; k < i; ++k) {
        const __m512 va = _mm512_set1_ps(row_i[k]);
        const float* __restrict__ rk = L_f32 + k * CHUNK_SIZE;
        s0 = _mm512_fmadd_ps(va, _mm512_loadu_ps(rk + 0), s0);
        s1 = _mm512_fmadd_ps(va, _mm512_loadu_ps(rk + 16), s1);
        s2 = _mm512_fmadd_ps(va, _mm512_loadu_ps(rk + 32), s2);
        s3 = _mm512_fmadd_ps(va, _mm512_loadu_ps(rk + 48), s3);
      }

      _mm512_storeu_ps(row_i + 0, s0);
      _mm512_storeu_ps(row_i + 16, s1);
      _mm512_storeu_ps(row_i + 32, s2);
      _mm512_storeu_ps(row_i + 48, s3);

      at::BFloat16* __restrict__ a_dst = attn2 + i * CHUNK_SIZE;
      _mm512_storeu_si512(a_dst + 0, (__m512i)_mm512_cvtne2ps_pbh(s1, s0));
      _mm512_storeu_si512(a_dst + 32, (__m512i)_mm512_cvtne2ps_pbh(s3, s2));
      a_dst[i] = static_cast<at::BFloat16>(1.0f);
    }
  }
};
template <typename scalar_t, int CHUNK_SIZE, int D, bool has_beta, bool has_exp_g>
struct apply_beta_kernel;

template <int CHUNK_SIZE, int D, bool has_beta, bool has_exp_g>
struct apply_beta_kernel<at::BFloat16, CHUNK_SIZE, D, has_beta, has_exp_g> {
  static inline void apply(
      at::BFloat16* __restrict__ out,
      const at::BFloat16* __restrict__ input,
      const at::BFloat16* __restrict__ beta,
      const float* __restrict__ exp_g,
      int size,
      int ld_src,
      int ld_dst,
      int b_stride) {
    static_assert(D % 32 == 0);
    constexpr int COLS32 = D / 32;

    for (int i = 0; i < size; ++i) {
      float s = 1.0f;
      if constexpr (has_beta) {
        s *= static_cast<float>(beta[i * b_stride]);
      }
      if constexpr (has_exp_g) {
        s *= exp_g[i];
      }
      const __m512 vs = _mm512_set1_ps(s);

      Unroll<COLS32>{}([&](auto col) {
        __m512i a16 = _mm512_loadu_si512(input + i * ld_src + col * 32);
        __m512 va0 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(a16, 0)), vs);
        __m512 va1 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(a16, 1)), vs);
        _mm512_storeu_si512(out + i * ld_dst + col * 32, (__m512i)(_mm512_cvtne2ps_pbh(va1, va0)));
      });
    }
  }
};

// Fused apply_beta + VNNI2 packing: scales input[size, D] by beta (and optional precomputed exp_g)
// and packs directly into VNNI2 layout [padded_size / 2, D, 2], zero-padding rows >= size.
template <typename scalar_t, int CHUNK_SIZE, int D, bool has_beta, bool has_exp_g>
struct apply_beta_pack_vnni2_kernel;

template <int CHUNK_SIZE, int D, bool has_beta, bool has_exp_g>
struct apply_beta_pack_vnni2_kernel<at::BFloat16, CHUNK_SIZE, D, has_beta, has_exp_g> {
  static inline void apply(
      at::BFloat16* __restrict__ out_packed,
      const at::BFloat16* __restrict__ input,
      const float* __restrict__ beta,
      const float* __restrict__ exp_g,
      int size,
      int padded_size,
      int ld_src) {
    static_assert(D % 32 == 0);
    constexpr int COLS32 = D / 32;

    const __m512i vzero = _mm512_setzero_si512();
    for (int kb = 0; kb < padded_size / 2; ++kb) {
      const int r0 = kb * 2;
      const int r1 = r0 + 1;
      const bool valid0 = r0 < size;
      const bool valid1 = r1 < size;
      float s0 = 1.0f;
      float s1 = 1.0f;
      if constexpr (has_beta) {
        if (valid0) {
          s0 *= beta[r0];
        }
        if (valid1) {
          s1 *= beta[r1];
        }
      }
      if constexpr (has_exp_g) {
        if (valid0) {
          s0 *= exp_g[r0];
        }
        if (valid1) {
          s1 *= exp_g[r1];
        }
      }
      const __m512 vs0 = _mm512_set1_ps(s0);
      const __m512 vs1 = _mm512_set1_ps(s1);
      at::BFloat16* __restrict__ dst = out_packed + kb * D * 2;
      if (ld_src > D && r0 + 4 < size) {
        const at::BFloat16* pf0 = input + (r0 + 4) * ld_src;
        const at::BFloat16* pf1 = input + (r1 + 4) * ld_src;
        Unroll<COLS32>{}([&](auto col) {
          _mm_prefetch(reinterpret_cast<const char*>(pf0 + col * 32), _MM_HINT_T0);
          if (r1 + 4 < size) {
            _mm_prefetch(reinterpret_cast<const char*>(pf1 + col * 32), _MM_HINT_T0);
          }
        });
      }

      Unroll<COLS32>{}([&](auto col) {
        __m512i row0 = vzero;
        __m512i row1 = vzero;
        if (valid0) {
          __m512i a16 = _mm512_loadu_si512(input + r0 * ld_src + col * 32);
          __m512 va0 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(a16, 0)), vs0);
          __m512 va1 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(a16, 1)), vs0);
          row0 = (__m512i)_mm512_cvtne2ps_pbh(va1, va0);
        }
        if (valid1) {
          __m512i a16 = _mm512_loadu_si512(input + r1 * ld_src + col * 32);
          __m512 va0 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(a16, 0)), vs1);
          __m512 va1 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(a16, 1)), vs1);
          row1 = (__m512i)_mm512_cvtne2ps_pbh(va1, va0);
        }
        auto [d0, d1] = transpose_2x32_16bit(row0, row1);
        _mm512_storeu_si512(dst + col * 64, d0);
        _mm512_storeu_si512(dst + col * 64 + 32, d1);
      });
    }
  }
};

template <typename scalar_t, int D>
struct update_kernel;

template <int D>
struct update_kernel<at::BFloat16, D> {
  static inline void
  apply(at::BFloat16* __restrict__ out, const float* __restrict__ input, int size, int ld_src, int ld_dst) {
    static_assert(D % 32 == 0);
    constexpr int COLS = D / 16;

    for (int i = 0; i < size; ++i) {
      Unroll<COLS>{}([&](auto col) {
        if constexpr (col % 2 == 0) {
          __m512 va0 = _mm512_loadu_ps(input + i * ld_src + (col + 0) * 16);
          __m512 va1 = _mm512_loadu_ps(input + i * ld_src + (col + 1) * 16);
          __m512i a16 = (__m512i)(_mm512_cvtne2ps_pbh(va1, va0));
          _mm512_storeu_si512(out + i * ld_dst + col * 16, a16);
        }
      });
    }
  }
};

// Fused v2' = u - v' directly into VNNI2 layout [padded_size/2, BV, 2]
template <typename scalar_t, int BV>
struct update_value_pack_vnni2_kernel;

template <int BV>
struct update_value_pack_vnni2_kernel<at::BFloat16, BV> {
  static inline void apply(
      at::BFloat16* __restrict__ v_packed,
      const at::BFloat16* __restrict__ u,
      const float* __restrict__ v_prime,
      int size,
      int padded_size,
      int u_strideT) {
    static_assert(BV % 32 == 0);
    constexpr int NB = BV / 32;
    const __m512i vzero = _mm512_setzero_si512();
    for (int kb = 0; kb < padded_size / 2; ++kb) {
      const int r0 = kb * 2;
      const int r1 = r0 + 1;
      at::BFloat16* __restrict__ dst = v_packed + kb * BV * 2;
      Unroll<NB>{}([&](auto nb) {
        __m512i s0 = vzero;
        __m512i s1 = vzero;
        if (r0 < size) {
          __m512i u16 = _mm512_loadu_si512(u + r0 * u_strideT + nb * 32);
          __m512 a0 = _mm512_sub_ps(
              CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(u16, 0)), _mm512_loadu_ps(v_prime + r0 * BV + nb * 32));
          __m512 a1 = _mm512_sub_ps(
              CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(u16, 1)), _mm512_loadu_ps(v_prime + r0 * BV + nb * 32 + 16));
          s0 = (__m512i)_mm512_cvtne2ps_pbh(a1, a0);
        }
        if (r1 < size) {
          __m512i u16 = _mm512_loadu_si512(u + r1 * u_strideT + nb * 32);
          __m512 a0 = _mm512_sub_ps(
              CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(u16, 0)), _mm512_loadu_ps(v_prime + r1 * BV + nb * 32));
          __m512 a1 = _mm512_sub_ps(
              CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(u16, 1)), _mm512_loadu_ps(v_prime + r1 * BV + nb * 32 + 16));
          s1 = (__m512i)_mm512_cvtne2ps_pbh(a1, a0);
        }
        auto [d0, d1] = transpose_2x32_16bit(s0, s1);
        _mm512_storeu_si512(dst + nb * 64, d0);
        _mm512_storeu_si512(dst + nb * 64 + 32, d1);
      });
    }
  }
};

template <typename scalar_t, int CHUNK_SIZE, int D>
struct update_key_kernel;

template <int CHUNK_SIZE, int D>
struct update_key_kernel<at::BFloat16, CHUNK_SIZE, D> {
  static inline void apply(
      at::BFloat16* __restrict__ k_updated,
      const at::BFloat16* __restrict__ k,
      const float* __restrict__ exp_gl,
      int size,
      int k_strideT) {
    static_assert(D % 32 == 0);
    const int MB = div_up(size, TILE_K) * (TILE_K / 16);
    const int KB = D / 16;

    __m256i va[16];

    // from [C, D](MB, KB) to [D, C](KB, MB)
    // pad size to TILE_K so tail chunks have zero-filled columns for BRGEMM
    for (int mb = 0; mb < MB; ++mb) {
      const int mb_size = std::max(0, std::min(size - mb * 16, 16));
      const float* __restrict__ scale_arr = exp_gl + mb * 16;
      for (int kb = 0; kb < KB; ++kb) {
        const at::BFloat16* __restrict__ k_ptr = k + mb * 16 * k_strideT + kb * 16;
        at::BFloat16* __restrict__ k_updated_ptr = k_updated + kb * 16 * CHUNK_SIZE + mb * 16;
        Unroll<16>{}([&](auto m) {
          if (m < mb_size) {
            __m256i v16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(k_ptr + m * k_strideT));
            __m512 v32 = _mm512_mul_ps(CVT_BF16_TO_FP32(v16), _mm512_set1_ps(scale_arr[m]));
            va[m] = (__m256i)_mm512_cvtneps_pbh(v32);
          } else {
            va[m] = _mm256_setzero_si256();
          }
        });
        transpose_16x16_16bit(va);
        Unroll<16>{}(
            [&](auto k) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(k_updated_ptr + k * CHUNK_SIZE), va[k]); });
      }
    }
  }
};

#define DECL_BUF(type, name, size_expr) alignas(64) type name[(size_expr)]
#define DECL_ZERO_BUF(type, name, size_expr) \
  DECL_BUF(type, name, size_expr);           \
  fill_stub<type, (size_expr)>(name, 0.f)

inline float softplus(float x, double threshold = 20.0) {
  if (x > threshold)
    return x;
  else if (x < -threshold)
    return std::exp(x);
  else
    return std::log1p(std::exp(x));
}

inline at::vec::Vectorized<float> softplus(const at::vec::Vectorized<float>& x, double threshold = 20.0) {
  using Vec = at::vec::Vectorized<float>;
  Vec mask_hi = x > Vec(threshold);
  Vec mask_lo = x < Vec(-threshold);

  Vec expx = x.exp_u20();
  Vec log1pex = (expx + Vec(1.0f)).log();

  return Vec::blendv(Vec::blendv(log1pex, expx, mask_lo), x, mask_hi);
}

struct gdn_gating_params {
  const void* __restrict__ A_log;
  const void* __restrict__ dt_bias;
  int64_t g_strideT;
  int64_t beta_strideT;
  bool A_log_is_fp32;
  bool dt_bias_is_fp32;
  bool beta_is_raw;
};

template <typename scalar_t, int D, int CHUNK_SIZE>
struct gdn_intra_buf {
  alignas(64) scalar_t qk_chunk[2 * CHUNK_SIZE * D];
  alignas(64) scalar_t tmp[CHUNK_SIZE * D];
  alignas(64) float attn_qk_kk[2 * CHUNK_SIZE * CHUNK_SIZE];
  alignas(64) scalar_t attn2[CHUNK_SIZE * CHUNK_SIZE];
  // attn_tril (solve_tril) and tmp3 (w/u BRGEMM) have disjoint lifetimes
  union {
    alignas(64) float attn_tril[CHUNK_SIZE * CHUNK_SIZE];
    alignas(64) float tmp3[CHUNK_SIZE * D];
  };
  alignas(64) float g_buf[CHUNK_SIZE];
  alignas(64) float beta_buf[CHUNK_SIZE];
  alignas(64) float exp_g[CHUNK_SIZE];
  alignas(64) float exp_gl[CHUNK_SIZE];

  void zero_init() {
    fill_stub<scalar_t, 2 * CHUNK_SIZE * D>(qk_chunk, 0.f);
    fill_stub<scalar_t, CHUNK_SIZE * D>(tmp, 0.f);
    fill_stub<float, 2 * CHUNK_SIZE * CHUNK_SIZE>(attn_qk_kk, 0.f);
    fill_stub<scalar_t, CHUNK_SIZE * CHUNK_SIZE>(attn2, 0.f);
    fill_stub<float, CHUNK_SIZE * D>(tmp3, 0.f);
  }
};

// Shared GDN intra step 0+1: L2-norm q, k into L1d qk_chunk and run fused [q; k] @ k^T BRGEMM.
template <typename scalar_t, int D, int CHUNK_SIZE>
inline void gdn_intra_qk_step(
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ k,
    int64_t batch_offset,
    int64_t mb_start,
    int64_t mb_size,
    int64_t h,
    int64_t q_strideT,
    int64_t q_strideH,
    int64_t k_strideT,
    int64_t k_strideH,
    bool use_qk_l2norm,
    float eps,
    float scale,
    gdn_intra_buf<scalar_t, D, CHUNK_SIZE>& sc) {
  scalar_t* __restrict__ q_ptr = sc.qk_chunk;
  scalar_t* __restrict__ k_ptr = sc.qk_chunk + mb_size * D;
  for (int64_t r = 0; r < mb_size; ++r) {
    const int64_t tok = batch_offset + mb_start + r;
    const scalar_t* __restrict__ q_in = q + tok * q_strideT + h * q_strideH;
    const scalar_t* __restrict__ k_in = k + tok * k_strideT + h * k_strideH;
    if (r + 4 < mb_size) {
      const int64_t pf_tok = tok + 4;
      const scalar_t* pf_q = q + pf_tok * q_strideT + h * q_strideH;
      const scalar_t* pf_k = k + pf_tok * k_strideT + h * k_strideH;
      Unroll<D / 32>{}([&](auto col) {
        _mm_prefetch(reinterpret_cast<const char*>(pf_q + col * 32), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(pf_k + col * 32), _MM_HINT_T0);
      });
    }
    if (use_qk_l2norm) {
      l2norm_kernel<scalar_t, D, true>::apply(q_ptr + r * D, q_in, eps, scale);
      l2norm_kernel<scalar_t, D, false>::apply(k_ptr + r * D, k_in, eps);
    } else {
      for (int64_t d_i = 0; d_i < D; ++d_i) {
        q_ptr[r * D + d_i] = static_cast<scalar_t>(static_cast<float>(q_in[d_i]) * scale);
      }
      copy_stub(k_ptr + r * D, k_in, D);
    }
  }

  pack_vnni<scalar_t>(
      /*    dst */ sc.tmp,
      /*    src */ k_ptr,
      /*     N  */ mb_size,
      /*     K  */ D,
      /* ld_src */ D,
      /* ld_dst */ CHUNK_SIZE);

  at::native::cpublas::brgemm(
      /*     M */ 2 * mb_size,
      /*     N */ mb_size,
      /*     K */ D,
      /*   lda */ D,
      /*   ldb */ CHUNK_SIZE,
      /*   ldc */ CHUNK_SIZE,
      /* add_C */ false,
      /*     A */ sc.qk_chunk,
      /*     B */ sc.tmp,
      /*     C */ sc.attn_qk_kk);
}

// Shared GDN intra per-hv step: optional fused gating (softplus + sigmoid), chunk-local cumsum,
// fused decay+mask, solve_tril, and emit [w; qg], u_slice, Aqk, kg_T.
template <typename scalar_t, typename g_t, int D, int BV, int CHUNK_SIZE>
inline void gdn_intra_hv_step(
    scalar_t* __restrict__ w_ptr,
    scalar_t* __restrict__ qg_ptr,
    scalar_t* __restrict__ u_ptr,
    scalar_t* __restrict__ Aqk_ptr,
    scalar_t* __restrict__ kg_T_ptr,
    float* __restrict__ g_last_exp_ptr,
    const scalar_t* __restrict__ v_slice_ptr,
    const g_t* __restrict__ g_raw_ptr,
    const scalar_t* __restrict__ beta_ptr,
    const gdn_gating_params& gp,
    int64_t hv,
    int64_t mb_size,
    int64_t padded_mb_size,
    int64_t v_strideT,
    gdn_intra_buf<scalar_t, D, CHUNK_SIZE>& sc) {
  const scalar_t* __restrict__ q_ptr = sc.qk_chunk;
  const scalar_t* __restrict__ k_ptr = sc.qk_chunk + mb_size * D;
  const float* __restrict__ attn_qk = sc.attn_qk_kk;
  const float* __restrict__ attn_kk = sc.attn_qk_kk + mb_size * CHUNK_SIZE;

  // Gather g and beta for this chunk into L1d buffers, applying optional fused gating (softplus + sigmoid).
  for (int64_t r = 0; r < mb_size; ++r) {
    sc.g_buf[r] = static_cast<float>(g_raw_ptr[r * gp.g_strideT]);
    sc.beta_buf[r] = static_cast<float>(beta_ptr[r * gp.beta_strideT]);
  }
  for (int64_t r = mb_size; r < CHUNK_SIZE; ++r) {
    sc.g_buf[r] = 0.0f;
    sc.beta_buf[r] = 0.0f;
  }

  if (gp.A_log != nullptr) {
    const float A_log_val = gp.A_log_is_fp32 ? static_cast<const float*>(gp.A_log)[hv]
                                             : static_cast<float>(static_cast<const scalar_t*>(gp.A_log)[hv]);
    const float dt_val = gp.dt_bias == nullptr ? 0.0f
                         : gp.dt_bias_is_fp32  ? static_cast<const float*>(gp.dt_bias)[hv]
                                               : static_cast<float>(static_cast<const scalar_t*>(gp.dt_bias)[hv]);
    const at::vec::Vectorized<float> v_neg_A(-std::exp(A_log_val));
    const at::vec::Vectorized<float> v_dt(dt_val);
    Unroll<CHUNK_SIZE / 16>{}([&](auto col) {
      auto vx = at::vec::Vectorized<float>::loadu(sc.g_buf + col * 16) + v_dt;
      (v_neg_A * softplus(vx)).store(sc.g_buf + col * 16);
    });
  }
  if (gp.beta_is_raw) {
    const __m512 v_one = _mm512_set1_ps(1.0f);
    const __m512 v_zero = _mm512_setzero_ps();
    Unroll<CHUNK_SIZE / 16>{}([&](auto col) {
      __m512 vb = _mm512_loadu_ps(sc.beta_buf + col * 16);
      __m512 vexp = _mm512_fexp_u20_ps(_mm512_sub_ps(v_zero, vb));
      _mm512_storeu_ps(sc.beta_buf + col * 16, _mm512_rcp14_nr_ps(_mm512_add_ps(v_one, vexp)));
    });
  }

  // Fused chunk-local cumsum of g into L1d sc.g_buf + track [g_min, g_max]
  float g_acc = 0.0f;
  float g_min = std::numeric_limits<float>::infinity();
  float g_max = -std::numeric_limits<float>::infinity();
  for (int64_t r = 0; r < mb_size; ++r) {
    g_acc += sc.g_buf[r];
    sc.g_buf[r] = g_acc;
    g_min = std::min(g_min, g_acc);
    g_max = std::max(g_max, g_acc);
  }
  const float g_last = sc.g_buf[mb_size - 1];
  for (int64_t r = mb_size; r < CHUNK_SIZE; ++r) {
    sc.g_buf[r] = g_last;
  }

  // Precompute exp(g) and exp(g_last - g) once (4+4 vector exps) for w, qg, and kg_T
  {
    const __m512 vg_last = _mm512_set1_ps(g_last);
    Unroll<CHUNK_SIZE / 16>{}([&](auto col) {
      __m512 vg = _mm512_loadu_ps(sc.g_buf + col * 16);
      _mm512_storeu_ps(sc.exp_g + col * 16, _mm512_fexp_u20_ps(vg));
      _mm512_storeu_ps(sc.exp_gl + col * 16, _mm512_fexp_u20_ps(_mm512_sub_ps(vg_last, vg)));
    });
  }
  *g_last_exp_ptr = sc.exp_g[mb_size - 1];

  // Fused decay + causal mask -> Aqk (BF16) and L (FP32), then solve (I + L)^{-1} -> attn2 (BF16)
  gdn_apply_decay_mask_kernel<scalar_t, CHUNK_SIZE>::apply(
      Aqk_ptr, sc.attn_tril, attn_qk, attn_kk, sc.g_buf, sc.beta_buf, mb_size, g_min, g_max);
  solve_tril_fp32_kernel<scalar_t, CHUNK_SIZE>::apply(sc.attn2, sc.attn_tril, mb_size);

  // w = attn2 @ (k * beta * exp(g))
  apply_beta_pack_vnni2_kernel<scalar_t, CHUNK_SIZE, D, true, true>::apply(
      sc.tmp, k_ptr, sc.beta_buf, sc.exp_g, mb_size, padded_mb_size, D);
  at::native::cpublas::brgemm(mb_size, D, padded_mb_size, CHUNK_SIZE, D, D, false, sc.attn2, sc.tmp, sc.tmp3);
  update_kernel<scalar_t, D>::apply(w_ptr, sc.tmp3, mb_size, D, D);

  // qg = q * exp(g) (adjacent to w for fused [w; qg] @ S in inter)
  apply_beta_kernel<scalar_t, CHUNK_SIZE, D, false, true>::apply(
      qg_ptr, q_ptr, nullptr, sc.exp_g, mb_size, D, D, /*b_stride*/ 0);

  // u_slice = attn2 @ (v_slice * beta)
  apply_beta_pack_vnni2_kernel<scalar_t, CHUNK_SIZE, BV, true, false>::apply(
      sc.tmp, v_slice_ptr, sc.beta_buf, nullptr, mb_size, padded_mb_size, v_strideT);
  at::native::cpublas::brgemm(mb_size, BV, padded_mb_size, CHUNK_SIZE, BV, BV, false, sc.attn2, sc.tmp, sc.tmp3);
  update_kernel<scalar_t, BV>::apply(u_ptr, sc.tmp3, mb_size, BV, BV);

  // kg_T = (k * exp(g_last - g))^T
  update_key_kernel<scalar_t, CHUNK_SIZE, D>::apply(kg_T_ptr, k_ptr, sc.exp_gl, mb_size, D);
}

// wqg : [NT, Hv, 2 * CHUNK_SIZE, D] (chunk-contiguous; w at [0..mb_size), qg at [mb_size..2*mb_size))
// u : [NT, Hv, CHUNK_SIZE, Dv] (chunk-contiguous)
// Aqk : [NT, Hv, CHUNK_SIZE, CHUNK_SIZE] (chunk-contiguous)
// kg_T : [NT, Hv, D, CHUNK_SIZE] (chunk-contiguous)
// g_last_exp : [NT, Hv] (exp(g_last) scalar per chunk/head)
// q : [B, T, H, D]
// k : [B, T, H, D]
// v : [B, T, Hv, Dv]
// g : [B, T, Hv] (raw un-cumsummed gate)
// beta : [B, T, Hv]
// cu_seqlens : [num_seqs + 1]
// chunk_indices : [NT * 2]
template <typename scalar_t, typename g_t, int D, int CHUNK_SIZE>
void chunk_gated_delta_rule_fwd_intra_kernel_impl(
    scalar_t* __restrict__ wqg,
    scalar_t* __restrict__ u,
    scalar_t* __restrict__ Aqk,
    scalar_t* __restrict__ kg_T,
    float* __restrict__ g_last_exp,
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ k,
    const scalar_t* __restrict__ v,
    const g_t* __restrict__ g,
    const scalar_t* __restrict__ beta,
    const gdn_gating_params& gp,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_indices,
    bool use_qk_l2norm,
    float eps,
    int64_t H,
    int64_t Hv,
    int64_t NT,
    int64_t q_strideT,
    int64_t q_strideH,
    int64_t k_strideT,
    int64_t k_strideH,
    int64_t v_strideT,
    int64_t v_strideH) {
  const int64_t HG = Hv / H;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));

  at::parallel_for(0, NT * H, 0, [&](int64_t begin, int64_t end) {
    int64_t nt{0}, h{0};
    data_index_init(begin, nt, NT, h, H);

    gdn_intra_buf<scalar_t, D, CHUNK_SIZE> sc;
    sc.zero_init();

    for (int64_t i = begin; i < end; ++i) {
      const int32_t bs = chunk_indices[nt * 2 + 0];
      const int32_t batch_offset = cu_seqlens[bs];
      const int32_t seqlen = cu_seqlens[bs + 1] - cu_seqlens[bs];
      const int64_t mb_start = static_cast<int64_t>(chunk_indices[nt * 2 + 1]) * CHUNK_SIZE;
      const int64_t mb_size = std::min(seqlen - mb_start, int64_t(CHUNK_SIZE));
      const int64_t padded_mb_size = div_up((int)mb_size, TILE_K) * TILE_K;

      gdn_intra_qk_step<scalar_t, D, CHUNK_SIZE>(
          q,
          k,
          batch_offset,
          mb_start,
          mb_size,
          h,
          q_strideT,
          q_strideH,
          k_strideT,
          k_strideH,
          use_qk_l2norm,
          eps,
          scale,
          sc);

      for (int64_t hv = h * HG; hv < h * HG + HG; ++hv) {
        const int64_t chunk_id = nt * Hv + hv;
        scalar_t* __restrict__ w_ptr = wqg + chunk_id * (2 * CHUNK_SIZE * D);
        scalar_t* __restrict__ qg_ptr = w_ptr + mb_size * D;

        gdn_intra_hv_step<scalar_t, g_t, D, D, CHUNK_SIZE>(
            w_ptr,
            qg_ptr,
            u + chunk_id * (CHUNK_SIZE * D),
            Aqk + chunk_id * (CHUNK_SIZE * CHUNK_SIZE),
            kg_T + chunk_id * (D * CHUNK_SIZE),
            g_last_exp + chunk_id,
            v + (batch_offset + mb_start) * v_strideT + hv * v_strideH,
            g + (batch_offset + mb_start) * gp.g_strideT + hv,
            beta + (batch_offset + mb_start) * gp.beta_strideT + hv,
            gp,
            hv,
            mb_size,
            padded_mb_size,
            v_strideT,
            sc);
      }

      data_index_step(nt, NT, h, H);
    }
    at::native::cpublas::brgemm_release();
  });
}

template <typename scalar_t, int D, int BV, int CHUNK_SIZE>
struct chunk_inter_buf {
  alignas(64) scalar_t s_packed[D * BV];
  alignas(64) float tmp_f32[2 * CHUNK_SIZE * BV];
  alignas(64) scalar_t v_packed[CHUNK_SIZE * BV];
  alignas(64) float local_state[D * BV];

  void zero_init() {
    fill_stub<scalar_t, D * BV>(s_packed, 0.f);
    fill_stub<float, 2 * CHUNK_SIZE * BV>(tmp_f32, 0.f);
    fill_stub<scalar_t, CHUNK_SIZE * BV>(v_packed, 0.f);
  }
};

// Single-chunk inter-chunk step for a BV-wide Dv slice [v_start, v_start + BV).
// Unified pipeline shared by GDN (IS_KDA = false) and KDA (IS_KDA = true), both fused and wave-tiled paths.
// Expects wqg_ptr to hold contiguous [w (mb_size x D); qg (mb_size x D)].
template <typename scalar_t, int D, int BV, int CHUNK_SIZE, bool IS_KDA>
inline void chunk_inter_single_chunk(
    scalar_t* __restrict__ out_slice,
    float* __restrict__ s_slice,
    int64_t s_ld,
    const scalar_t* __restrict__ wqg_ptr,
    const scalar_t* __restrict__ u_slice,
    const scalar_t* __restrict__ Aqk_in,
    const scalar_t* __restrict__ kg_T_in,
    const float* __restrict__ g_decay_in,
    int64_t mb_size,
    int64_t padded_mb_size,
    int64_t o_strideT,
    chunk_inter_buf<scalar_t, D, BV, CHUNK_SIZE>& buf,
    int64_t u_strideT = D) {
  // step 1: pack S[:, v_start:v_start+BV] -> s_packed (VNNI2) and fuse S *= decay_last
  pack_vnni2<scalar_t, D, BV, IS_KDA>(buf.s_packed, s_slice, g_decay_in, s_ld, BV);

  // step 2: fused [w; qg] @ s_packed in a single AMX BRGEMM (reads s_packed once)
  at::native::cpublas::brgemm(2 * mb_size, BV, D, D, BV, BV, false, wqg_ptr, buf.s_packed, buf.tmp_f32);
  float* __restrict__ o_f32 = buf.tmp_f32 + mb_size * BV;

  // step 3: fuse v2' = u_slice - v' directly into VNNI2 buf.v_packed
  update_value_pack_vnni2_kernel<scalar_t, BV>::apply(
      buf.v_packed, u_slice, buf.tmp_f32, mb_size, padded_mb_size, u_strideT);

  // step 4 & 5: run Aqk @ v2' and kg_T @ v2' back-to-back while v_packed is L1d-hot, then write out_slice
  at::native::cpublas::brgemm(mb_size, BV, padded_mb_size, CHUNK_SIZE, BV, BV, true, Aqk_in, buf.v_packed, o_f32);
  at::native::cpublas::brgemm(D, BV, padded_mb_size, CHUNK_SIZE, BV, s_ld, true, kg_T_in, buf.v_packed, s_slice);
  update_kernel<scalar_t, BV>::apply(out_slice, o_f32, mb_size, BV, o_strideT);
}

// Unified wave inter-chunk kernel for GDN (IS_KDA = false) and KDA (IS_KDA = true).
// Parallels over [num_seqs, Hv, NV] (NV = D / BV) to saturate cores even when num_seqs * Hv is small.
template <typename scalar_t, int D, int BV, int CHUNK_SIZE, bool IS_KDA>
void chunk_fwd_inter_wave_kernel_impl(
    scalar_t* __restrict__ out,
    float* __restrict__ state,
    int64_t state_slot_stride,
    const int32_t* __restrict__ indices,
    const scalar_t* __restrict__ wqg,
    const scalar_t* __restrict__ u,
    const scalar_t* __restrict__ Aqk_in,
    const scalar_t* __restrict__ kg_T_in,
    const float* __restrict__ g_last_exp_in,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ wave_chunk_offsets,
    int32_t wave_chunk_start,
    int32_t wave_chunks,
    float* __restrict__ track_state,
    int64_t track_slot_stride,
    const int32_t* __restrict__ track_chunk_idx,
    int64_t Hv,
    int64_t num_seqs,
    int64_t o_strideT,
    int64_t o_strideH) {
  static_assert(D % BV == 0);
  constexpr int64_t NV = D / BV;

  at::parallel_for(0, num_seqs * Hv * NV, 0, [&](int64_t begin, int64_t end) {
    int64_t bs{0}, hv{0}, iv{0};
    data_index_init(begin, bs, num_seqs, hv, Hv, iv, NV);

    chunk_inter_buf<scalar_t, D, BV, CHUNK_SIZE> buf;
    buf.zero_init();

    for (int64_t i = begin; i < end; ++i) {
      const int64_t v_start = iv * BV;
      const int32_t batch_offset = cu_seqlens[bs];
      const int32_t seqlen = cu_seqlens[bs + 1] - cu_seqlens[bs];
      const int32_t seq_chunks = div_up(seqlen, CHUNK_SIZE);
      const int32_t c_end = std::min(seq_chunks, wave_chunk_start + wave_chunks);

      if (wave_chunk_start < c_end) {
        const int64_t state_index = indices[bs];
        float* __restrict__ s_slice = nullptr;
        int64_t s_ld = D;
        if (state_index >= 0) {
          s_slice = state + state_index * state_slot_stride + hv * (D * D) + v_start;
        } else {
          fill_stub<float, D * BV>(buf.local_state, 0.f);
          s_slice = buf.local_state;
          s_ld = BV;
        }

        const int32_t i_track = track_chunk_idx != nullptr ? track_chunk_idx[bs] : -1;
        int64_t nt = wave_chunk_offsets[bs];

        for (int32_t c = wave_chunk_start; c < c_end; ++c, ++nt) {
          if constexpr (IS_KDA) {
            if (track_state != nullptr && c == i_track) {
              float* __restrict__ ts_base = track_state + bs * track_slot_stride + hv * (D * D) + v_start;
              for (int64_t r = 0; r < D; ++r) {
                copy_stub(ts_base + r * D, s_slice + r * s_ld, BV);
              }
            }
          }

          const int64_t mb_start = static_cast<int64_t>(c) * CHUNK_SIZE;
          const int64_t mb_size = std::min(seqlen - mb_start, int64_t(CHUNK_SIZE));
          const int64_t padded_mb_size = div_up((int)mb_size, TILE_K) * TILE_K;
          const int64_t chunk_id = nt * Hv + hv;

          chunk_inter_single_chunk<scalar_t, D, BV, CHUNK_SIZE, IS_KDA>(
              out + (batch_offset + mb_start) * o_strideT + hv * o_strideH + v_start,
              s_slice,
              s_ld,
              wqg + chunk_id * (2 * CHUNK_SIZE * D),
              u + chunk_id * (CHUNK_SIZE * D) + v_start,
              Aqk_in + chunk_id * (CHUNK_SIZE * CHUNK_SIZE),
              kg_T_in + chunk_id * (D * CHUNK_SIZE),
              IS_KDA ? (g_last_exp_in + chunk_id * D) : (g_last_exp_in + chunk_id),
              mb_size,
              padded_mb_size,
              o_strideT,
              buf);
        }
      }

      data_index_step(bs, num_seqs, hv, Hv, iv, NV);
    }
    at::native::cpublas::brgemm_release();
  });
}

template <typename scalar_t, int D, int CHUNK_SIZE, bool IS_KDA>
void dispatch_chunk_fwd_inter_wave(
    scalar_t* __restrict__ out,
    float* __restrict__ state,
    int64_t state_slot_stride,
    const int32_t* __restrict__ indices,
    const scalar_t* __restrict__ wqg,
    const scalar_t* __restrict__ u,
    const scalar_t* __restrict__ Aqk_in,
    const scalar_t* __restrict__ kg_T_in,
    const float* __restrict__ g_last_exp_in,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ wave_chunk_offsets,
    int32_t wave_chunk_start,
    int32_t wave_chunks,
    float* __restrict__ track_state,
    int64_t track_slot_stride,
    const int32_t* __restrict__ track_chunk_idx,
    int64_t Hv,
    int64_t num_seqs,
    int64_t o_strideT,
    int64_t o_strideH) {
#define LAUNCH_INTER_WAVE_KERNEL(BV)                                     \
  chunk_fwd_inter_wave_kernel_impl<scalar_t, D, BV, CHUNK_SIZE, IS_KDA>( \
      out,                                                               \
      state,                                                             \
      state_slot_stride,                                                 \
      indices,                                                           \
      wqg,                                                               \
      u,                                                                 \
      Aqk_in,                                                            \
      kg_T_in,                                                           \
      g_last_exp_in,                                                     \
      cu_seqlens,                                                        \
      wave_chunk_offsets,                                                \
      wave_chunk_start,                                                  \
      wave_chunks,                                                       \
      track_state,                                                       \
      track_slot_stride,                                                 \
      track_chunk_idx,                                                   \
      Hv,                                                                \
      num_seqs,                                                          \
      o_strideT,                                                         \
      o_strideH)

  switch (select_dv_split(num_seqs * Hv, at::get_num_threads())) {
    case 4:
      LAUNCH_INTER_WAVE_KERNEL(D / 4);
      break;
    case 2:
      LAUNCH_INTER_WAVE_KERNEL(D / 2);
      break;
    default:
      LAUNCH_INTER_WAVE_KERNEL(D);
      break;
  }
#undef LAUNCH_INTER_WAVE_KERNEL
}

// Fully fused GDN intra+inter kernel: parallels over [num_seqs, Hv, NV] (NV = D / BV) with 0 MB global temp memory.
// Intermediates stay in per-thread L1d/L2 stack buffers; NV > 1 splits u/state/output along Dv when num_seqs * Hv is
// small.
template <typename scalar_t, typename g_t, int D, int BV, int CHUNK_SIZE>
void chunk_gated_delta_rule_fwd_fused_kernel_impl(
    scalar_t* __restrict__ out,
    float* __restrict__ state,
    int64_t state_slot_stride,
    const int32_t* __restrict__ indices,
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ k,
    const scalar_t* __restrict__ v,
    const g_t* __restrict__ g,
    const scalar_t* __restrict__ beta,
    const gdn_gating_params& gp,
    const int32_t* __restrict__ cu_seqlens,
    bool use_qk_l2norm,
    float eps,
    int64_t H,
    int64_t Hv,
    int64_t num_seqs,
    int64_t q_strideT,
    int64_t q_strideH,
    int64_t k_strideT,
    int64_t k_strideH,
    int64_t v_strideT,
    int64_t v_strideH,
    int64_t o_strideT,
    int64_t o_strideH) {
  static_assert(D % BV == 0);
  constexpr int64_t NV = D / BV;
  const int64_t HG = Hv / H;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));

  at::parallel_for(0, num_seqs * Hv * NV, 0, [&](int64_t begin, int64_t end) {
    int64_t bs{0}, hv{0}, iv{0};
    data_index_init(begin, bs, num_seqs, hv, Hv, iv, NV);

    gdn_intra_buf<scalar_t, D, CHUNK_SIZE> intra_buf;
    intra_buf.zero_init();
    chunk_inter_buf<scalar_t, D, BV, CHUNK_SIZE> inter_buf;
    inter_buf.zero_init();

    DECL_BUF(scalar_t, wqg_buf, 2 * CHUNK_SIZE * D);
    DECL_BUF(scalar_t, u_buf, CHUNK_SIZE * BV);
    DECL_BUF(scalar_t, Aqk_buf, CHUNK_SIZE * CHUNK_SIZE);
    DECL_BUF(scalar_t, kg_T_buf, D * CHUNK_SIZE);
    float g_last_exp_val = 1.0f;

    for (int64_t idx = begin; idx < end; ++idx) {
      const int64_t h = hv / HG;
      const int64_t v_start = iv * BV;
      const int32_t batch_offset = cu_seqlens[bs];
      const int32_t seqlen = cu_seqlens[bs + 1] - cu_seqlens[bs];
      const int64_t state_index = indices[bs];
      float* __restrict__ s_slice = nullptr;
      int64_t s_ld = D;
      if (state_index >= 0) {
        s_slice = state + state_index * state_slot_stride + hv * (D * D) + v_start;
      } else {
        fill_stub<float, D * BV>(inter_buf.local_state, 0.f);
        s_slice = inter_buf.local_state;
        s_ld = BV;
      }
      for (int64_t mb_start = 0; mb_start < seqlen; mb_start += CHUNK_SIZE) {
        const int64_t mb_size = std::min(seqlen - mb_start, int64_t(CHUNK_SIZE));
        const int64_t padded_mb_size = div_up((int)mb_size, TILE_K) * TILE_K;
        scalar_t* __restrict__ w_buf = wqg_buf;
        scalar_t* __restrict__ qg_buf = wqg_buf + mb_size * D;

        gdn_intra_qk_step<scalar_t, D, CHUNK_SIZE>(
            q,
            k,
            batch_offset,
            mb_start,
            mb_size,
            h,
            q_strideT,
            q_strideH,
            k_strideT,
            k_strideH,
            use_qk_l2norm,
            eps,
            scale,
            intra_buf);

        gdn_intra_hv_step<scalar_t, g_t, D, BV, CHUNK_SIZE>(
            w_buf,
            qg_buf,
            u_buf,
            Aqk_buf,
            kg_T_buf,
            &g_last_exp_val,
            v + (batch_offset + mb_start) * v_strideT + hv * v_strideH + v_start,
            g + (batch_offset + mb_start) * gp.g_strideT + hv,
            beta + (batch_offset + mb_start) * gp.beta_strideT + hv,
            gp,
            hv,
            mb_size,
            padded_mb_size,
            v_strideT,
            intra_buf);

        chunk_inter_single_chunk<scalar_t, D, BV, CHUNK_SIZE, false>(
            out + (batch_offset + mb_start) * o_strideT + hv * o_strideH + v_start,
            s_slice,
            s_ld,
            wqg_buf,
            u_buf,
            Aqk_buf,
            kg_T_buf,
            &g_last_exp_val,
            mb_size,
            padded_mb_size,
            o_strideT,
            inter_buf,
            /* u_strideT */ BV);
      }

      data_index_step(bs, num_seqs, hv, Hv, iv, NV);
    }
    at::native::cpublas::brgemm_release();
  });
}

template <typename scalar_t, typename g_t, int D>
void dispatch_chunk_gated_delta_rule_fwd_fused(
    scalar_t* __restrict__ out,
    float* __restrict__ state,
    int64_t state_slot_stride,
    const int32_t* __restrict__ indices,
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ k,
    const scalar_t* __restrict__ v,
    const g_t* __restrict__ g,
    const scalar_t* __restrict__ beta,
    const gdn_gating_params& gp,
    const int32_t* __restrict__ cu_seqlens,
    bool use_qk_l2norm,
    float eps,
    int64_t H,
    int64_t Hv,
    int64_t num_seqs,
    int64_t q_strideT,
    int64_t q_strideH,
    int64_t k_strideT,
    int64_t k_strideH,
    int64_t v_strideT,
    int64_t v_strideH,
    int64_t o_strideT,
    int64_t o_strideH) {
#define LAUNCH_GDN_FUSED_KERNEL(BV, CS)                                   \
  chunk_gated_delta_rule_fwd_fused_kernel_impl<scalar_t, g_t, D, BV, CS>( \
      out,                                                                \
      state,                                                              \
      state_slot_stride,                                                  \
      indices,                                                            \
      q,                                                                  \
      k,                                                                  \
      v,                                                                  \
      g,                                                                  \
      beta,                                                               \
      gp,                                                                 \
      cu_seqlens,                                                         \
      use_qk_l2norm,                                                      \
      eps,                                                                \
      H,                                                                  \
      Hv,                                                                 \
      num_seqs,                                                           \
      q_strideT,                                                          \
      q_strideH,                                                          \
      k_strideT,                                                          \
      k_strideH,                                                          \
      v_strideT,                                                          \
      v_strideH,                                                          \
      o_strideT,                                                          \
      o_strideH)

  const int64_t num_tasks = num_seqs * Hv;
  const int64_t num_threads = at::get_num_threads();
  // Split Dv in fused mode only when every thread still gets at most 1 slice (zero wave-imbalance penalty).
  // When Dv is split (NV=2/4), state slice S is <= 32 KB (L1d-resident) while intra is duplicated across NV threads,
  // so CHUNK_SIZE=32 halves duplicated O(C^2) intra work and cuts solve_tril 4x; NV=1 keeps CHUNK_SIZE=64 to
  // amortize the full 64 KB state pack_vnni2.
  if (num_tasks * 4 <= num_threads) {
    LAUNCH_GDN_FUSED_KERNEL(D / 4, 32);
  } else if (num_tasks * 2 <= num_threads) {
    LAUNCH_GDN_FUSED_KERNEL(D / 2, 32);
  } else {
    LAUNCH_GDN_FUSED_KERNEL(D, 64);
  }
#undef LAUNCH_GDN_FUSED_KERNEL
}

template <typename scalar_t, int BV, bool IS_KDA>
inline void delta_rule_state_update_slice(
    const float* __restrict__ src_state,
    float* __restrict__ dst_state,
    const scalar_t* __restrict__ v_t,
    scalar_t* __restrict__ o_t,
    const float* __restrict__ q_buf,
    const float* __restrict__ k_buf,
    const float* __restrict__ kd_buf,
    const float* __restrict__ decay_buf,
    float g_val_exp,
    float beta_val,
    int64_t v_start) {
  using fVec = at::vec::Vectorized<float>;
  static_assert(BV % 32 == 0);
  constexpr int D = kHeadDim;
  constexpr int Dv = kHeadDim;
  constexpr int COLS = BV / 16;

  __m512 kv[COLS];
  Unroll<COLS>{}([&](auto c) { kv[c] = _mm512_setzero_ps(); });
  if (src_state != nullptr) {
    for (int64_t d = 0; d < D; ++d) {
      const __m512 vkd = _mm512_set1_ps(kd_buf[d]);
      const float* __restrict__ s_row = src_state + d * Dv + v_start;
      Unroll<COLS>{}([&](auto c) { kv[c] = _mm512_fmadd_ps(_mm512_loadu_ps(s_row + c * 16), vkd, kv[c]); });
    }
  }

  __m512 dt[COLS];
  const __m512 vbeta = _mm512_set1_ps(beta_val);
  Unroll<COLS / 2>{}([&](auto c) {
    auto [v0, v1] = load_float_vec2(v_t + v_start + c * 32);
    dt[c * 2 + 0] = _mm512_mul_ps(_mm512_sub_ps(static_cast<__m512>(v0), kv[c * 2 + 0]), vbeta);
    dt[c * 2 + 1] = _mm512_mul_ps(_mm512_sub_ps(static_cast<__m512>(v1), kv[c * 2 + 1]), vbeta);
  });

  __m512 out[COLS];
  Unroll<COLS>{}([&](auto c) { out[c] = _mm512_setzero_ps(); });
  const __m512 vg_exp = _mm512_set1_ps(g_val_exp);

  if (src_state != nullptr && dst_state != nullptr) {
    for (int64_t d = 0; d < D; ++d) {
      const __m512 vk = _mm512_set1_ps(k_buf[d]);
      const __m512 vq = _mm512_set1_ps(q_buf[d]);
      const __m512 vdec = IS_KDA ? _mm512_set1_ps(decay_buf[d]) : vg_exp;
      const float* __restrict__ s_row = src_state + d * Dv + v_start;
      float* __restrict__ d_row = dst_state + d * Dv + v_start;
      Unroll<COLS>{}([&](auto c) {
        __m512 s = _mm512_fmadd_ps(_mm512_loadu_ps(s_row + c * 16), vdec, _mm512_mul_ps(vk, dt[c]));
        out[c] = _mm512_fmadd_ps(s, vq, out[c]);
        _mm512_storeu_ps(d_row + c * 16, s);
      });
    }
  } else {
    for (int64_t d = 0; d < D; ++d) {
      const __m512 vk = _mm512_set1_ps(k_buf[d]);
      const __m512 vq = _mm512_set1_ps(q_buf[d]);
      const __m512 vdec = IS_KDA ? _mm512_set1_ps(decay_buf[d]) : vg_exp;
      const float* __restrict__ s_row = src_state != nullptr ? (src_state + d * Dv + v_start) : nullptr;
      float* __restrict__ d_row = dst_state != nullptr ? (dst_state + d * Dv + v_start) : nullptr;
      Unroll<COLS>{}([&](auto c) {
        __m512 s = _mm512_mul_ps(vk, dt[c]);
        if (s_row != nullptr) {
          s = _mm512_fmadd_ps(_mm512_loadu_ps(s_row + c * 16), vdec, s);
        }
        out[c] = _mm512_fmadd_ps(s, vq, out[c]);
        if (d_row != nullptr) {
          _mm512_storeu_ps(d_row + c * 16, s);
        }
      });
    }
  }

  Unroll<COLS / 2>{}(
      [&](auto c) { store_float_vec2(o_t + v_start + c * 32, fVec(out[c * 2 + 0]), fVec(out[c * 2 + 1])); });
}

template <typename scalar_t, bool IS_KDA>
inline void precompute_delta_rule_step(
    float* __restrict__ q_buf,
    float* __restrict__ k_buf,
    float* __restrict__ kd_buf,
    float* __restrict__ decay_buf,
    float& g_val_exp,
    float& beta_val,
    const scalar_t* __restrict__ q_t,
    const scalar_t* __restrict__ k_t,
    const scalar_t* __restrict__ a_t,
    const void* __restrict__ dt_t,
    bool dt_bias_is_fp32,
    const scalar_t* __restrict__ b_t,
    float A_val,
    float scale,
    bool use_qk_l2norm_in_kernel,
    double softplus_threshold,
    bool has_lower_bound,
    float lower_bound_val) {
  static_assert(std::is_same_v<scalar_t, at::BFloat16>);
  constexpr int64_t D = kHeadDim;
  constexpr int COLS32 = D / 32;
  constexpr float eps = 1e-5f;

  // Single-load q and k (8 ZMM regs) reused for both L2-norm reduction and FP32 scaling.
  __m512i vq_raw[COLS32];
  __m512i vk_raw[COLS32];
  float q_scale = scale;
  float k_scale = 1.0f;
  if (use_qk_l2norm_in_kernel) {
    __m512 vsum_q = _mm512_setzero_ps();
    __m512 vsum_k = _mm512_setzero_ps();
    Unroll<COLS32>{}([&](auto col) {
      vq_raw[col] = _mm512_loadu_si512(q_t + col * 32);
      vk_raw[col] = _mm512_loadu_si512(k_t + col * 32);
      vsum_q = _mm512_dpbf16_ps(vsum_q, (__m512bh)vq_raw[col], (__m512bh)vq_raw[col]);
      vsum_k = _mm512_dpbf16_ps(vsum_k, (__m512bh)vk_raw[col], (__m512bh)vk_raw[col]);
    });
    q_scale = scale / std::sqrt(_mm512_reduce_add_ps(vsum_q) + eps);
    k_scale = 1.0f / std::sqrt(_mm512_reduce_add_ps(vsum_k) + eps);
  } else {
    Unroll<COLS32>{}([&](auto col) {
      vq_raw[col] = _mm512_loadu_si512(q_t + col * 32);
      vk_raw[col] = _mm512_loadu_si512(k_t + col * 32);
    });
  }

  const __m512 vq_scale = _mm512_set1_ps(q_scale);
  const __m512 vk_scale = _mm512_set1_ps(k_scale);
  g_val_exp = 1.0f;
  if constexpr (IS_KDA) {
    const __m512 v_neg_A = _mm512_set1_ps(-A_val);
    const __m512 v_lb = _mm512_set1_ps(lower_bound_val);
    const __m512 v_one = _mm512_set1_ps(1.0f);
    Unroll<COLS32>{}([&](auto col) {
      const int64_t d = col * 32;
      __m512i a16 = _mm512_loadu_si512(a_t + d);
      __m512 a0 = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(a16, 0));
      __m512 a1 = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(a16, 1));
      __m512 dt0, dt1;
      if (dt_bias_is_fp32) {
        const float* dt_f32 = static_cast<const float*>(dt_t);
        dt0 = _mm512_loadu_ps(dt_f32 + d);
        dt1 = _mm512_loadu_ps(dt_f32 + d + 16);
      } else {
        __m512i dt16 = _mm512_loadu_si512(static_cast<const scalar_t*>(dt_t) + d);
        dt0 = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(dt16, 0));
        dt1 = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(dt16, 1));
      }
      __m512 x0 = _mm512_add_ps(a0, dt0);
      __m512 x1 = _mm512_add_ps(a1, dt1);
      __m512 g0, g1;
      if (has_lower_bound) {
        __m512 e0 = _mm512_exp_u20_ps(_mm512_mul_ps(v_neg_A, x0));
        __m512 e1 = _mm512_exp_u20_ps(_mm512_mul_ps(v_neg_A, x1));
        g0 = _mm512_mul_ps(v_lb, _mm512_rcp14_nr_ps(_mm512_add_ps(v_one, e0)));
        g1 = _mm512_mul_ps(v_lb, _mm512_rcp14_nr_ps(_mm512_add_ps(v_one, e1)));
      } else {
        g0 = _mm512_mul_ps(v_neg_A, static_cast<__m512>(softplus(at::vec::Vectorized<float>(x0), softplus_threshold)));
        g1 = _mm512_mul_ps(v_neg_A, static_cast<__m512>(softplus(at::vec::Vectorized<float>(x1), softplus_threshold)));
      }
      __m512 d0 = _mm512_exp_u20_ps(g0);
      __m512 d1 = _mm512_exp_u20_ps(g1);
      _mm512_store_ps(decay_buf + d, d0);
      _mm512_store_ps(decay_buf + d + 16, d1);

      __m512 q0 = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(vq_raw[col], 0));
      __m512 q1 = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(vq_raw[col], 1));
      __m512 kn0 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(vk_raw[col], 0)), vk_scale);
      __m512 kn1 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(vk_raw[col], 1)), vk_scale);
      _mm512_store_ps(q_buf + d, _mm512_mul_ps(q0, vq_scale));
      _mm512_store_ps(q_buf + d + 16, _mm512_mul_ps(q1, vq_scale));
      _mm512_store_ps(k_buf + d, kn0);
      _mm512_store_ps(k_buf + d + 16, kn1);
      _mm512_store_ps(kd_buf + d, _mm512_mul_ps(kn0, d0));
      _mm512_store_ps(kd_buf + d + 16, _mm512_mul_ps(kn1, d1));
    });
  } else {
    const float dt_val =
        dt_bias_is_fp32 ? *static_cast<const float*>(dt_t) : static_cast<float>(*static_cast<const scalar_t*>(dt_t));
    const float x = static_cast<float>(*a_t) + dt_val;
    g_val_exp = std::exp(-A_val * softplus(x, softplus_threshold));
    const __m512 vg_exp = _mm512_set1_ps(g_val_exp);
    Unroll<COLS32>{}([&](auto col) {
      const int64_t d = col * 32;
      __m512 q0 = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(vq_raw[col], 0));
      __m512 q1 = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(vq_raw[col], 1));
      __m512 kn0 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(vk_raw[col], 0)), vk_scale);
      __m512 kn1 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(vk_raw[col], 1)), vk_scale);
      _mm512_store_ps(q_buf + d, _mm512_mul_ps(q0, vq_scale));
      _mm512_store_ps(q_buf + d + 16, _mm512_mul_ps(q1, vq_scale));
      _mm512_store_ps(k_buf + d, kn0);
      _mm512_store_ps(k_buf + d + 16, kn1);
      _mm512_store_ps(kd_buf + d, _mm512_mul_ps(kn0, vg_exp));
      _mm512_store_ps(kd_buf + d + 16, _mm512_mul_ps(kn1, vg_exp));
    });
  }
  beta_val = 1.0f / (1.0f + std::exp(-static_cast<float>(*b_t)));
}

// 2-step register-fused WY block for linear-chain MTP verify (e.g. K=3 runs two 2-step blocks).
// Processes full contiguous 512 B rows (2 * COLS <= 16 ZMM regs) in 2 passes over src_state instead of 4.
template <typename scalar_t, int BV, bool IS_KDA>
inline void delta_rule_chain_wy2(
    const float* __restrict__ src_state,
    float* __restrict__ dst0,
    float* __restrict__ dst1,
    float* __restrict__ commit_state,
    const scalar_t* __restrict__ v0_ptr,
    const scalar_t* __restrict__ v1_ptr,
    scalar_t* __restrict__ o0_ptr,
    scalar_t* __restrict__ o1_ptr,
    const float* __restrict__ q0_buf,
    const float* __restrict__ q1_buf,
    const float* __restrict__ k0_buf,
    const float* __restrict__ k1_buf,
    const float* __restrict__ dec0_buf,
    const float* __restrict__ dec1_buf,
    float g0_exp,
    float g1_exp,
    float beta0,
    float beta1,
    int64_t v_start) {
  static_assert(std::is_same_v<scalar_t, at::BFloat16>);
  using fVec = at::vec::Vectorized<float>;
  constexpr int64_t D = kHeadDim;
  constexpr int64_t Dv = kHeadDim;
  constexpr int COLS = BV / 16;

  // k_eff0[d] = k0[d] * gamma0[d], k_eff1[d] = k1[d] * gamma0[d] * gamma1[d],
  // A10 = sum_d k1[d] * gamma1[d] * k0[d].
  alignas(64) float k_eff0[D];
  alignas(64) float k_eff1[D];
  __m512 va10 = _mm512_setzero_ps();
  if constexpr (IS_KDA) {
    for (int64_t d = 0; d < D; d += 16) {
      __m512 k0 = _mm512_load_ps(k0_buf + d);
      __m512 k1 = _mm512_load_ps(k1_buf + d);
      __m512 g0 = _mm512_load_ps(dec0_buf + d);
      __m512 g1 = _mm512_load_ps(dec1_buf + d);
      __m512 k1g1 = _mm512_mul_ps(k1, g1);
      _mm512_store_ps(k_eff0 + d, _mm512_mul_ps(k0, g0));
      _mm512_store_ps(k_eff1 + d, _mm512_mul_ps(k1g1, g0));
      va10 = _mm512_fmadd_ps(k1g1, k0, va10);
    }
  } else {
    const __m512 vg0 = _mm512_set1_ps(g0_exp);
    const __m512 vg01 = _mm512_set1_ps(g0_exp * g1_exp);
    for (int64_t d = 0; d < D; d += 16) {
      __m512 k0 = _mm512_load_ps(k0_buf + d);
      __m512 k1 = _mm512_load_ps(k1_buf + d);
      _mm512_store_ps(k_eff0 + d, _mm512_mul_ps(k0, vg0));
      _mm512_store_ps(k_eff1 + d, _mm512_mul_ps(k1, vg01));
      va10 = _mm512_fmadd_ps(k1, k0, va10);
    }
  }
  const float A10 = IS_KDA ? _mm512_reduce_add_ps(va10) : (_mm512_reduce_add_ps(va10) * g1_exp);

  // Pass 1: project src_state against k_eff0 and k_eff1 in a single contiguous read pass.
  __m512 kv0[COLS], kv1[COLS];
  Unroll<COLS>{}([&](auto c) {
    kv0[c] = _mm512_setzero_ps();
    kv1[c] = _mm512_setzero_ps();
  });
  if (src_state != nullptr) {
    for (int64_t d = 0; d < D; ++d) {
      const __m512 vk0 = _mm512_set1_ps(k_eff0[d]);
      const __m512 vk1 = _mm512_set1_ps(k_eff1[d]);
      const float* __restrict__ s_row = src_state + d * Dv + v_start;
      Unroll<COLS>{}([&](auto c) {
        __m512 s = _mm512_loadu_ps(s_row + c * 16);
        kv0[c] = _mm512_fmadd_ps(s, vk0, kv0[c]);
        kv1[c] = _mm512_fmadd_ps(s, vk1, kv1[c]);
      });
    }
  }

  // Forward-substitute u0, u1 into L1d buffers.
  alignas(64) float u0_buf[BV];
  alignas(64) float u1_buf[BV];
  const __m512 vb0 = _mm512_set1_ps(beta0);
  const __m512 vb1 = _mm512_set1_ps(beta1);
  const __m512 vA10 = _mm512_set1_ps(A10);
  Unroll<COLS / 2>{}([&](auto c) {
    auto [v0a, v0b] = load_float_vec2(v0_ptr + v_start + c * 32);
    auto [v1a, v1b] = load_float_vec2(v1_ptr + v_start + c * 32);
    __m512 u0a = _mm512_mul_ps(_mm512_sub_ps(static_cast<__m512>(v0a), kv0[c * 2 + 0]), vb0);
    __m512 u0b = _mm512_mul_ps(_mm512_sub_ps(static_cast<__m512>(v0b), kv0[c * 2 + 1]), vb0);
    __m512 u1a =
        _mm512_mul_ps(_mm512_fnmadd_ps(vA10, u0a, _mm512_sub_ps(static_cast<__m512>(v1a), kv1[c * 2 + 0])), vb1);
    __m512 u1b =
        _mm512_mul_ps(_mm512_fnmadd_ps(vA10, u0b, _mm512_sub_ps(static_cast<__m512>(v1b), kv1[c * 2 + 1])), vb1);
    _mm512_store_ps(u0_buf + (c * 2 + 0) * 16, u0a);
    _mm512_store_ps(u0_buf + (c * 2 + 1) * 16, u0b);
    _mm512_store_ps(u1_buf + (c * 2 + 0) * 16, u1a);
    _mm512_store_ps(u1_buf + (c * 2 + 1) * 16, u1b);
  });

  // Pass 2: evolve S_0 -> S_1 -> S_2 in registers, accumulate out0/out1, and write dst0/dst1.
  __m512 out0[COLS], out1[COLS];
  Unroll<COLS>{}([&](auto c) {
    out0[c] = _mm512_setzero_ps();
    out1[c] = _mm512_setzero_ps();
  });
  const __m512 vg0 = _mm512_set1_ps(g0_exp);
  const __m512 vg1 = _mm512_set1_ps(g1_exp);

  if (src_state != nullptr && dst0 != nullptr && dst1 != nullptr && commit_state == nullptr) {
    for (int64_t d = 0; d < D; ++d) {
      const __m512 vk0 = _mm512_set1_ps(k0_buf[d]);
      const __m512 vq0 = _mm512_set1_ps(q0_buf[d]);
      const __m512 vd0 = IS_KDA ? _mm512_set1_ps(dec0_buf[d]) : vg0;
      const float* __restrict__ s_row = src_state + d * Dv + v_start;
      float* __restrict__ d0_row = dst0 + d * Dv + v_start;
      __m512 s_vec[COLS];
      Unroll<COLS>{}([&](auto c) {
        s_vec[c] =
            _mm512_fmadd_ps(_mm512_loadu_ps(s_row + c * 16), vd0, _mm512_mul_ps(vk0, _mm512_load_ps(u0_buf + c * 16)));
        out0[c] = _mm512_fmadd_ps(s_vec[c], vq0, out0[c]);
        _mm512_storeu_ps(d0_row + c * 16, s_vec[c]);
      });

      const __m512 vk1 = _mm512_set1_ps(k1_buf[d]);
      const __m512 vq1 = _mm512_set1_ps(q1_buf[d]);
      const __m512 vd1 = IS_KDA ? _mm512_set1_ps(dec1_buf[d]) : vg1;
      float* __restrict__ d1_row = dst1 + d * Dv + v_start;
      Unroll<COLS>{}([&](auto c) {
        s_vec[c] = _mm512_fmadd_ps(s_vec[c], vd1, _mm512_mul_ps(vk1, _mm512_load_ps(u1_buf + c * 16)));
        out1[c] = _mm512_fmadd_ps(s_vec[c], vq1, out1[c]);
        _mm512_storeu_ps(d1_row + c * 16, s_vec[c]);
      });
    }
  } else {
    for (int64_t d = 0; d < D; ++d) {
      const __m512 vk0 = _mm512_set1_ps(k0_buf[d]);
      const __m512 vq0 = _mm512_set1_ps(q0_buf[d]);
      const __m512 vd0 = IS_KDA ? _mm512_set1_ps(dec0_buf[d]) : vg0;
      const float* __restrict__ s_row = src_state != nullptr ? (src_state + d * Dv + v_start) : nullptr;
      float* __restrict__ d0_row = dst0 != nullptr ? (dst0 + d * Dv + v_start) : nullptr;
      __m512 s_vec[COLS];
      Unroll<COLS>{}([&](auto c) {
        __m512 s = _mm512_mul_ps(vk0, _mm512_load_ps(u0_buf + c * 16));
        if (s_row != nullptr) {
          s = _mm512_fmadd_ps(_mm512_loadu_ps(s_row + c * 16), vd0, s);
        }
        s_vec[c] = s;
        out0[c] = _mm512_fmadd_ps(s, vq0, out0[c]);
        if (d0_row != nullptr) {
          _mm512_storeu_ps(d0_row + c * 16, s);
        }
      });

      const __m512 vk1 = _mm512_set1_ps(k1_buf[d]);
      const __m512 vq1 = _mm512_set1_ps(q1_buf[d]);
      const __m512 vd1 = IS_KDA ? _mm512_set1_ps(dec1_buf[d]) : vg1;
      float* __restrict__ d1_row = dst1 != nullptr ? (dst1 + d * Dv + v_start) : nullptr;
      float* __restrict__ c_row = commit_state != nullptr ? (commit_state + d * Dv + v_start) : nullptr;
      Unroll<COLS>{}([&](auto c) {
        __m512 s = _mm512_fmadd_ps(s_vec[c], vd1, _mm512_mul_ps(vk1, _mm512_load_ps(u1_buf + c * 16)));
        out1[c] = _mm512_fmadd_ps(s, vq1, out1[c]);
        if (d1_row != nullptr) {
          _mm512_storeu_ps(d1_row + c * 16, s);
        }
        if (c_row != nullptr) {
          _mm512_storeu_ps(c_row + c * 16, s);
        }
      });
    }
  }

  Unroll<COLS / 2>{}([&](auto c) {
    store_float_vec2(o0_ptr + v_start + c * 32, fVec(out0[c * 2 + 0]), fVec(out0[c * 2 + 1]));
    store_float_vec2(o1_ptr + v_start + c * 32, fVec(out1[c * 2 + 0]), fVec(out1[c * 2 + 1]));
  });
}

template <typename scalar_t, typename param_t, bool IS_KDA, int BV>
void fused_sigmoid_gating_delta_rule_update_kernel_impl(
    const scalar_t* __restrict__ q_ptr,
    const scalar_t* __restrict__ k_ptr,
    const scalar_t* __restrict__ v_ptr,
    const param_t* __restrict__ A_log_ptr,
    const scalar_t* __restrict__ a_ptr,
    const void* __restrict__ dt_bias_ptr,
    bool dt_bias_is_fp32,
    const scalar_t* __restrict__ b_ptr,
    const int32_t* __restrict__ initial_state_indices,
    const int32_t* __restrict__ cu_seqlens,
    float* __restrict__ state_ptr,
    scalar_t* __restrict__ o_ptr,
    int64_t num_seqs,
    int64_t total_tokens,
    int64_t active_tokens,
    int64_t H,
    int64_t Hv,
    int64_t q_strideT,
    int64_t q_strideH,
    int64_t k_strideT,
    int64_t k_strideH,
    int64_t v_strideT,
    int64_t v_strideH,
    int64_t a_strideT,
    int64_t a_strideH,
    int64_t b_strideT,
    int64_t state_slot_stride,
    bool use_qk_l2norm_in_kernel,
    double softplus_threshold,
    bool has_lower_bound,
    float lower_bound_val,
    bool disable_state_update,
    float* __restrict__ intermediate_states_ptr,
    int64_t intermediate_slot_stride,
    int64_t intermediate_step_stride,
    const int32_t* __restrict__ intermediate_indices_ptr,
    const int32_t* __restrict__ retrieve_parent_ptr,
    int64_t retrieve_stride,
    int64_t cache_steps) {
  static_assert(std::is_same_v<scalar_t, at::BFloat16>);

  constexpr int64_t D = kHeadDim;
  constexpr int64_t Dv = kHeadDim;
  static_assert(Dv % BV == 0);
  constexpr int64_t NV = Dv / BV;
  const int64_t HG = Hv / H;
  constexpr int64_t state_size = D * Dv;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));

  int64_t max_seqlen = 0;
  for (int64_t bs = 0; bs < num_seqs; ++bs) {
    max_seqlen = std::max(max_seqlen, static_cast<int64_t>(cu_seqlens[bs + 1] - cu_seqlens[bs]));
  }

  // Fast path for single-token decode (zero extra stack/code overhead).
  if (max_seqlen <= 1 && intermediate_states_ptr == nullptr) {
    at::parallel_for(0, num_seqs * Hv * NV, 0, [&](int64_t begin, int64_t end) {
      int64_t bs{0}, hv{0}, iv{0};
      data_index_init(begin, bs, num_seqs, hv, Hv, iv, NV);

      DECL_BUF(float, q_buf, D);
      DECL_BUF(float, k_buf, D);
      DECL_BUF(float, kd_buf, D);
      DECL_BUF(float, decay_buf, D);

      for (int64_t i = begin; i < end; ++i) {
        int64_t seqlen = cu_seqlens[bs + 1] - cu_seqlens[bs];
        if (seqlen == 1) {
          const int64_t v_start = iv * BV;
          const int64_t state_index = initial_state_indices[bs];
          float* committed_state =
              state_index >= 0 ? (state_ptr + state_index * state_slot_stride + hv * state_size) : nullptr;
          const int64_t t = cu_seqlens[bs];
          const int64_t h = hv / HG;
          const float A_val = std::exp(static_cast<float>(A_log_ptr[hv]));

          float g_val_exp = 1.0f;
          float beta_val = 0.0f;
          const void* dt_t =
              dt_bias_is_fp32
                  ? static_cast<const void*>(static_cast<const float*>(dt_bias_ptr) + (IS_KDA ? hv * D : hv))
                  : static_cast<const void*>(static_cast<const scalar_t*>(dt_bias_ptr) + (IS_KDA ? hv * D : hv));
          precompute_delta_rule_step<scalar_t, IS_KDA>(
              q_buf,
              k_buf,
              kd_buf,
              decay_buf,
              g_val_exp,
              beta_val,
              q_ptr + t * q_strideT + h * q_strideH,
              k_ptr + t * k_strideT + h * k_strideH,
              IS_KDA ? (a_ptr + t * a_strideT + hv * a_strideH) : (a_ptr + t * a_strideT + hv),
              dt_t,
              dt_bias_is_fp32,
              b_ptr + t * b_strideT + hv,
              A_val,
              scale,
              use_qk_l2norm_in_kernel,
              softplus_threshold,
              has_lower_bound,
              lower_bound_val);

          delta_rule_state_update_slice<scalar_t, BV, IS_KDA>(
              committed_state,
              disable_state_update ? nullptr : committed_state,
              v_ptr + t * v_strideT + hv * v_strideH,
              o_ptr + (t * Hv + hv) * Dv,
              q_buf,
              k_buf,
              kd_buf,
              decay_buf,
              g_val_exp,
              beta_val,
              v_start);
        }
        data_index_step(bs, num_seqs, hv, Hv, iv, NV);
      }
    });

    if (active_tokens < total_tokens) {
      const int64_t pad_elems = (total_tokens - active_tokens) * Hv * Dv;
      fill_stub(o_ptr + active_tokens * Hv * Dv, static_cast<scalar_t>(0), pad_elems);
    }
    return;
  }

  at::parallel_for(0, num_seqs * Hv * NV, 0, [&](int64_t begin, int64_t end) {
    int64_t bs{0}, hv{0}, iv{0};
    data_index_init(begin, bs, num_seqs, hv, Hv, iv, NV);

    alignas(64) float q_buf[2][D];
    alignas(64) float k_buf[2][D];
    alignas(64) float kd_buf[2][D];
    alignas(64) float decay_buf[2][D];

    for (int64_t i = begin; i < end; ++i) {
      const int64_t v_start = iv * BV;
      int64_t state_index = initial_state_indices[bs];
      float* committed_state =
          state_index >= 0 ? (state_ptr + state_index * state_slot_stride + hv * state_size) : nullptr;
      int64_t seq_start_loc = cu_seqlens[bs];
      int64_t seqlen = cu_seqlens[bs + 1] - cu_seqlens[bs];
      int64_t h = hv / HG;
      float A_val = std::exp(static_cast<float>(A_log_ptr[hv]));
      const void* dt_t =
          dt_bias_is_fp32
              ? static_cast<const void*>(static_cast<const float*>(dt_bias_ptr) + (IS_KDA ? hv * D : hv))
              : static_cast<const void*>(static_cast<const scalar_t*>(dt_bias_ptr) + (IS_KDA ? hv * D : hv));

      int64_t cache_idx = intermediate_states_ptr != nullptr ? intermediate_indices_ptr[bs] : -1;

      bool is_linear_chain = (seqlen >= 2) && !(intermediate_states_ptr == nullptr && disable_state_update) &&
                             !(intermediate_states_ptr != nullptr && cache_idx < 0);
      if (is_linear_chain && intermediate_states_ptr != nullptr && retrieve_parent_ptr != nullptr) {
        for (int64_t s = 1; s < seqlen; ++s) {
          if (retrieve_parent_ptr[bs * retrieve_stride + s] != s - 1) {
            is_linear_chain = false;
            break;
          }
        }
      }

      if (is_linear_chain) {
        if (intermediate_states_ptr != nullptr) {
          TORCH_CHECK(seqlen <= cache_steps, "cache_steps is smaller than the number of verify tokens");
        }
        const float* block_src = committed_state;
        int64_t s0 = 0;
        while (s0 < seqlen) {
          const int64_t rem = seqlen - s0;
          if (rem == 1) {
            const int64_t t = seq_start_loc + s0;
            float g_exp_s = 1.0f, beta_s = 0.0f;
            precompute_delta_rule_step<scalar_t, IS_KDA>(
                q_buf[0],
                k_buf[0],
                kd_buf[0],
                decay_buf[0],
                g_exp_s,
                beta_s,
                q_ptr + t * q_strideT + h * q_strideH,
                k_ptr + t * k_strideT + h * k_strideH,
                IS_KDA ? (a_ptr + t * a_strideT + hv * a_strideH) : (a_ptr + t * a_strideT + hv),
                dt_t,
                dt_bias_is_fp32,
                b_ptr + t * b_strideT + hv,
                A_val,
                scale,
                use_qk_l2norm_in_kernel,
                softplus_threshold,
                has_lower_bound,
                lower_bound_val);
            float* dst_state = intermediate_states_ptr != nullptr
                                   ? (intermediate_states_ptr + cache_idx * intermediate_slot_stride +
                                      s0 * intermediate_step_stride + hv * state_size)
                                   : committed_state;
            delta_rule_state_update_slice<scalar_t, BV, IS_KDA>(
                block_src,
                dst_state,
                v_ptr + t * v_strideT + hv * v_strideH,
                o_ptr + (t * Hv + hv) * Dv,
                q_buf[0],
                k_buf[0],
                kd_buf[0],
                decay_buf[0],
                g_exp_s,
                beta_s,
                v_start);
            if (!disable_state_update && intermediate_states_ptr != nullptr && committed_state != nullptr &&
                dst_state != nullptr) {
              for (int64_t d = 0; d < D; ++d) {
                copy_stub(committed_state + d * Dv + v_start, dst_state + d * Dv + v_start, BV);
              }
            }
            break;
          }

          const bool is_last_blk = (s0 + 2 == seqlen);
          float g_exp[2], beta_val[2];
          const scalar_t* v_ptrs[2];
          scalar_t* o_ptrs[2];
          float* dst_states[2] = {nullptr, nullptr};

          for (int64_t m = 0; m < 2; ++m) {
            const int64_t s = s0 + m;
            const int64_t t = seq_start_loc + s;
            precompute_delta_rule_step<scalar_t, IS_KDA>(
                q_buf[m],
                k_buf[m],
                kd_buf[m],
                decay_buf[m],
                g_exp[m],
                beta_val[m],
                q_ptr + t * q_strideT + h * q_strideH,
                k_ptr + t * k_strideT + h * k_strideH,
                IS_KDA ? (a_ptr + t * a_strideT + hv * a_strideH) : (a_ptr + t * a_strideT + hv),
                dt_t,
                dt_bias_is_fp32,
                b_ptr + t * b_strideT + hv,
                A_val,
                scale,
                use_qk_l2norm_in_kernel,
                softplus_threshold,
                has_lower_bound,
                lower_bound_val);
            v_ptrs[m] = v_ptr + t * v_strideT + hv * v_strideH;
            o_ptrs[m] = o_ptr + (t * Hv + hv) * Dv;
            if (intermediate_states_ptr != nullptr) {
              dst_states[m] = intermediate_states_ptr + cache_idx * intermediate_slot_stride +
                              s * intermediate_step_stride + hv * state_size;
            } else if (m == 1) {
              dst_states[m] = committed_state;
            }
          }

          float* commit_state =
              (is_last_blk && !disable_state_update && intermediate_states_ptr != nullptr && committed_state != nullptr)
                  ? committed_state
                  : nullptr;
          delta_rule_chain_wy2<scalar_t, BV, IS_KDA>(
              block_src,
              dst_states[0],
              dst_states[1],
              commit_state,
              v_ptrs[0],
              v_ptrs[1],
              o_ptrs[0],
              o_ptrs[1],
              q_buf[0],
              q_buf[1],
              k_buf[0],
              k_buf[1],
              decay_buf[0],
              decay_buf[1],
              g_exp[0],
              g_exp[1],
              beta_val[0],
              beta_val[1],
              v_start);

          block_src = dst_states[1];
          s0 += 2;
        }
      } else {
        float* last_dst_state = nullptr;
        for (int64_t s = 0; s < seqlen; ++s) {
          int64_t t = seq_start_loc + s;
          const float* src_state = nullptr;
          float* dst_state = nullptr;
          if (intermediate_states_ptr != nullptr) {
            TORCH_CHECK(s < cache_steps, "cache_steps is smaller than the number of verify tokens");
            if (cache_idx >= 0) {
              dst_state = intermediate_states_ptr + cache_idx * intermediate_slot_stride +
                          s * intermediate_step_stride + hv * state_size;
            }
            if (s == 0) {
              src_state = committed_state;
            } else {
              int64_t parent = retrieve_parent_ptr != nullptr ? retrieve_parent_ptr[bs * retrieve_stride + s] : (s - 1);
              TORCH_CHECK(parent >= 0 && parent < s, "retrieve_parent_token must reference an earlier step");
              if (cache_idx >= 0) {
                src_state = intermediate_states_ptr + cache_idx * intermediate_slot_stride +
                            parent * intermediate_step_stride + hv * state_size;
              }
            }
          } else if (!disable_state_update) {
            src_state = committed_state;
            dst_state = committed_state;
          } else {
            TORCH_CHECK(
                seqlen <= 1, "disable_state_update with multi-token sequences requires intermediate_states_buffer");
            src_state = committed_state;
            dst_state = nullptr;
          }
          last_dst_state = dst_state;

          float g_val_exp = 1.0f;
          float beta_val = 0.0f;
          const scalar_t* __restrict__ q_t = q_ptr + t * q_strideT + h * q_strideH;
          const scalar_t* __restrict__ k_t = k_ptr + t * k_strideT + h * k_strideH;
          const scalar_t* __restrict__ a_t =
              IS_KDA ? (a_ptr + t * a_strideT + hv * a_strideH) : (a_ptr + t * a_strideT + hv);
          const scalar_t* __restrict__ b_t = b_ptr + t * b_strideT + hv;
          precompute_delta_rule_step<scalar_t, IS_KDA>(
              q_buf[0],
              k_buf[0],
              kd_buf[0],
              decay_buf[0],
              g_val_exp,
              beta_val,
              q_t,
              k_t,
              a_t,
              dt_t,
              dt_bias_is_fp32,
              b_t,
              A_val,
              scale,
              use_qk_l2norm_in_kernel,
              softplus_threshold,
              has_lower_bound,
              lower_bound_val);

          const scalar_t* __restrict__ v_t = v_ptr + t * v_strideT + hv * v_strideH;
          scalar_t* __restrict__ o_t = o_ptr + (t * Hv + hv) * Dv;

          delta_rule_state_update_slice<scalar_t, BV, IS_KDA>(
              src_state,
              dst_state,
              v_t,
              o_t,
              q_buf[0],
              k_buf[0],
              kd_buf[0],
              decay_buf[0],
              g_val_exp,
              beta_val,
              v_start);
        }

        if (!disable_state_update && intermediate_states_ptr != nullptr && committed_state != nullptr &&
            last_dst_state != nullptr) {
          if constexpr (NV == 1) {
            copy_stub(committed_state, last_dst_state, state_size);
          } else {
            for (int64_t d = 0; d < D; ++d) {
              copy_stub(committed_state + d * Dv + v_start, last_dst_state + d * Dv + v_start, BV);
            }
          }
        }
      }

      data_index_step(bs, num_seqs, hv, Hv, iv, NV);
    }
  });

  if (active_tokens < total_tokens) {
    const int64_t pad_elems = (total_tokens - active_tokens) * Hv * Dv;
    fill_stub(o_ptr + active_tokens * Hv * Dv, static_cast<scalar_t>(0), pad_elems);
  }
}

template <typename scalar_t, typename param_t>
void fused_gdn_gating_kernel_impl(
    const param_t* __restrict__ A_log,
    const scalar_t* __restrict__ a,
    const scalar_t* __restrict__ b,
    const scalar_t* __restrict__ dt_bias,
    float* __restrict__ out,
    scalar_t* __restrict__ beta,
    int64_t batch,
    int64_t num_heads) {
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  constexpr int vec_size = bVec::size();
  constexpr int fvec_size = fVec::size();
  const fVec neg_one(-1.0f);
  at::parallel_for(0, batch, 0, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      int64_t j = 0;
      for (; j < num_heads - (num_heads % vec_size); j += vec_size) {
        auto [A_log_vec0, A_log_vec1] = load_float_vec2(A_log + j);
        auto [dt_bias_vec0, dt_bias_vec1] = load_float_vec2(dt_bias + j);
        auto [a0, a1] = load_float_vec2(a + i * num_heads + j);
        auto [b0, b1] = load_float_vec2(b + i * num_heads + j);

        fVec g0 = neg_one * A_log_vec0.exp_u20() * softplus(a0 + dt_bias_vec0);
        fVec g1 = neg_one * A_log_vec1.exp_u20() * softplus(a1 + dt_bias_vec1);
        fVec beta0 = fast_sigmoid(b0);
        fVec beta1 = fast_sigmoid(b1);

        g0.store(out + i * num_heads + j);
        g1.store(out + i * num_heads + j + fvec_size);
        bVec beta_vec = at::vec::convert_from_float<scalar_t>(beta0, beta1);
        beta_vec.store(beta + i * num_heads + j);
      }
      for (; j < num_heads; ++j) {
        out[i * num_heads + j] =
            -std::exp(static_cast<float>(A_log[j])) * softplus(float(a[i * num_heads + j]) + float(dt_bias[j]));
        beta[i * num_heads + j] = 1 / (1 + std::exp(-b[i * num_heads + j]));
      }
    }
  });
}

template <typename scalar_t, typename g_t>
struct kda_params {
  const scalar_t* __restrict__ q;
  const scalar_t* __restrict__ k;
  const scalar_t* __restrict__ v;
  const g_t* __restrict__ g;
  const void* __restrict__ beta_raw;
  const float* __restrict__ A_log;
  const float* __restrict__ dt_bias;
  const int32_t* __restrict__ cu_seqlens;
  int64_t H;
  int64_t Hv;
  int64_t q_strideT;
  int64_t q_strideH;
  int64_t k_strideT;
  int64_t k_strideH;
  int64_t v_strideT;
  int64_t v_strideH;
  int64_t g_strideT;
  int64_t g_strideH;
  int64_t beta_strideT;
  int64_t beta_strideH;
  float lower_bound;
  float scale;
  float eps;
  bool beta_is_fp32;
  bool beta_is_raw;
  bool has_lower_bound;
  bool use_qk_l2norm;
};

template <typename scalar_t, int D, int CHUNK_SIZE>
struct kda_intra_buf {
  static constexpr int BC = 16;
  static constexpr int BC32 = 32;
  alignas(64) scalar_t q_chunk[CHUNK_SIZE * D];
  alignas(64) scalar_t k_chunk[CHUNK_SIZE * D];
  alignas(64) float g_chunk[CHUNK_SIZE * D];
  alignas(64) float beta_chunk[CHUNK_SIZE];
  // Contiguous [Aqk; Akk] so whole-chunk BRGEMM writes both in a single call with zero memcpy
  alignas(64) float Aqk_Akk_f32[2 * CHUNK_SIZE * CHUNK_SIZE];
  alignas(64) scalar_t attn2[CHUNK_SIZE * CHUNK_SIZE];
  alignas(64) scalar_t B_tmp[CHUNK_SIZE * D];
  alignas(64) scalar_t B_packed[CHUNK_SIZE * D];
  // Per-sub-chunk exp(g[r] - g_ref) saved in Step 3 and reused in Steps 6 & 8
  alignas(64) float d_sub[CHUNK_SIZE * D];
  alignas(64) float g_ref_buf[2][D];
  // Step 3 (off-diag/diag BRGEMM) and Steps 6-7 (w/u GEMM) have disjoint lifetimes
  union {
    struct {
      alignas(64) float B_f32[CHUNK_SIZE * D];
      alignas(64) scalar_t A_blk[2 * BC * D];
      alignas(64) float C_blk[2 * BC * CHUNK_SIZE];
    } s3;
    struct {
      alignas(64) float B_f32[BC32 * D];
      alignas(64) scalar_t A_blk[2 * BC32 * D];
      alignas(64) float C_blk[2 * BC32 * CHUNK_SIZE];
    } s3_32;
    struct {
      alignas(64) scalar_t A_blk[2 * CHUNK_SIZE * D];
    } s3_full;
    struct {
      alignas(64) float tmp_f32[CHUNK_SIZE * D];
    } s6;
  } u;

  void zero_init() {
    fill_stub<float, 2 * CHUNK_SIZE * CHUNK_SIZE>(Aqk_Akk_f32, 0.f);
    fill_stub<scalar_t, CHUNK_SIZE * CHUNK_SIZE>(attn2, 0.f);
    fill_stub<scalar_t, CHUNK_SIZE * D>(B_tmp, 0.f);
    fill_stub<scalar_t, CHUNK_SIZE * D>(B_packed, 0.f);
  }
};

template <typename scalar_t, typename g_t, int D, int CHUNK_SIZE>
struct kda_intra_single_chunk_kernel;

template <int CHUNK_SIZE>
inline void kda_store_diag_block(
    float* __restrict__ Aqk_f32,
    float* __restrict__ Akk_f32,
    const float* __restrict__ C_blk,
    int64_t s_c,
    int64_t L_c) {
  for (int64_t i = 0; i < L_c; ++i) {
    for (int64_t j = 0; j <= i; ++j) {
      Aqk_f32[(s_c + i) * CHUNK_SIZE + (s_c + j)] = C_blk[i * CHUNK_SIZE + j];
    }
    for (int64_t j = 0; j < i; ++j) {
      Akk_f32[(s_c + i) * CHUNK_SIZE + (s_c + j)] = C_blk[(L_c + i) * CHUNK_SIZE + j];
    }
  }
}

template <typename scalar_t, int D, int CHUNK_SIZE>
inline void kda_diag_exact_fallback(
    float* __restrict__ Aqk_f32,
    float* __restrict__ Akk_f32,
    const scalar_t* __restrict__ q_chunk,
    const scalar_t* __restrict__ k_chunk,
    const float* __restrict__ g_chunk,
    int64_t s_c,
    int64_t L_c) {
  constexpr int COLS16 = D / 16;
  constexpr int COLS32 = D / 32;
  for (int64_t i = 0; i < L_c; ++i) {
    const scalar_t* __restrict__ q_i = q_chunk + (s_c + i) * D;
    const scalar_t* __restrict__ k_i = k_chunk + (s_c + i) * D;
    const float* __restrict__ g_i = g_chunk + (s_c + i) * D;

    __m512 vdot = _mm512_setzero_ps();
    Unroll<COLS32>{}([&](auto col) {
      vdot = _mm512_dpbf16_ps(
          vdot, (__m512bh)_mm512_loadu_si512(q_i + col * 32), (__m512bh)_mm512_loadu_si512(k_i + col * 32));
    });
    Aqk_f32[(s_c + i) * CHUNK_SIZE + (s_c + i)] = _mm512_reduce_add_ps(vdot);

    for (int64_t j = 0; j < i; ++j) {
      const scalar_t* __restrict__ k_j = k_chunk + (s_c + j) * D;
      const float* __restrict__ g_j = g_chunk + (s_c + j) * D;
      __m512 vqk = _mm512_setzero_ps();
      __m512 vkk = _mm512_setzero_ps();
      Unroll<COLS16>{}([&](auto col) {
        __m512 dec =
            _mm512_fexp_u20_ps(_mm512_sub_ps(_mm512_loadu_ps(g_i + col * 16), _mm512_loadu_ps(g_j + col * 16)));
        __m512 vkj =
            _mm512_mul_ps(CVT_BF16_TO_FP32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k_j + col * 16))), dec);
        __m512 vqi = CVT_BF16_TO_FP32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_i + col * 16)));
        __m512 vki = CVT_BF16_TO_FP32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k_i + col * 16)));
        vqk = _mm512_fmadd_ps(vqi, vkj, vqk);
        vkk = _mm512_fmadd_ps(vki, vkj, vkk);
      });
      Aqk_f32[(s_c + i) * CHUNK_SIZE + (s_c + j)] = _mm512_reduce_add_ps(vqk);
      Akk_f32[(s_c + i) * CHUNK_SIZE + (s_c + j)] = _mm512_reduce_add_ps(vkk);
    }
  }
}

// Single-chunk KDA intra-chunk computation, shared by both fused (A1) and wave-tiled (A2) paths.
template <typename g_t, int D, int CHUNK_SIZE>
struct kda_intra_single_chunk_kernel<at::BFloat16, g_t, D, CHUNK_SIZE> {
  static inline void apply(
      at::BFloat16* __restrict__ w_out,
      at::BFloat16* __restrict__ u_out,
      at::BFloat16* __restrict__ Aqk_out,
      at::BFloat16* __restrict__ qg_out,
      at::BFloat16* __restrict__ kg_out,
      float* __restrict__ gl_out,
      const kda_params<at::BFloat16, g_t>& p,
      int64_t batch_offset,
      int64_t mb_start,
      int64_t mb_size,
      int64_t padded_mb_size,
      int64_t h,
      int64_t hv,
      kda_intra_buf<at::BFloat16, D, CHUNK_SIZE>& sc) {
    using scalar_t = at::BFloat16;
    static_assert(D % 32 == 0);
    static_assert(CHUNK_SIZE == 64);
    constexpr int BC = 16;
    constexpr int COLS16 = D / 16;
    constexpr int COLS32 = D / 32;
    const __m512 v_one = _mm512_set1_ps(1.0f);
    const __m512 v_lb = _mm512_set1_ps(p.lower_bound);

    // Step 1: Load & L2-norm q, k into contiguous L1d buffers (reusing l2norm_kernel)
    for (int64_t r = 0; r < mb_size; ++r) {
      const int64_t tok = batch_offset + mb_start + r;
      const scalar_t* __restrict__ q_in = p.q + tok * p.q_strideT + h * p.q_strideH;
      const scalar_t* __restrict__ k_in = p.k + tok * p.k_strideT + h * p.k_strideH;
      if (r + 4 < mb_size) {
        const int64_t pf_tok = tok + 4;
        const scalar_t* pf_q = p.q + pf_tok * p.q_strideT + h * p.q_strideH;
        const scalar_t* pf_k = p.k + pf_tok * p.k_strideT + h * p.k_strideH;
        Unroll<COLS32>{}([&](auto col) {
          _mm_prefetch(reinterpret_cast<const char*>(pf_q + col * 32), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(pf_k + col * 32), _MM_HINT_T0);
        });
      }
      if (p.use_qk_l2norm) {
        l2norm_kernel<scalar_t, D, true>::apply(sc.q_chunk + r * D, q_in, p.eps, p.scale);
        l2norm_kernel<scalar_t, D, false>::apply(sc.k_chunk + r * D, k_in, p.eps);
      } else {
        const __m512 vscale = _mm512_set1_ps(p.scale);
        Unroll<COLS32>{}([&](auto col) {
          __m512i a16 = _mm512_loadu_si512(q_in + col * 32);
          __m512 va0 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(a16, 0)), vscale);
          __m512 va1 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(a16, 1)), vscale);
          _mm512_storeu_si512(sc.q_chunk + r * D + col * 32, (__m512i)_mm512_cvtne2ps_pbh(va1, va0));
          _mm512_storeu_si512(sc.k_chunk + r * D + col * 32, _mm512_loadu_si512(k_in + col * 32));
        });
      }
    }

    // Step 2: Gate activation + chunk-local cumsum + optional beta sigmoid
    {
      const float A_val = p.A_log != nullptr ? std::exp(p.A_log[hv]) : 0.0f;
      const __m512 v_neg_A = _mm512_set1_ps(-A_val);
      const float* __restrict__ dt_ptr = p.dt_bias != nullptr ? (p.dt_bias + hv * D) : nullptr;
      __m512 v_dt[COLS16];
      __m512 v_sum[COLS16];
      Unroll<COLS16>{}([&](auto c) {
        v_dt[c] = dt_ptr != nullptr ? _mm512_loadu_ps(dt_ptr + c * 16) : _mm512_setzero_ps();
        v_sum[c] = _mm512_setzero_ps();
      });

      for (int64_t r = 0; r < mb_size; ++r) {
        const int64_t tok = batch_offset + mb_start + r;
        const g_t* __restrict__ g_row = p.g + tok * p.g_strideT + hv * p.g_strideH;
        float* __restrict__ g_dst = sc.g_chunk + r * D;
        if (r + 4 < mb_size) {
          const g_t* pf_g = p.g + (tok + 4) * p.g_strideT + hv * p.g_strideH;
          Unroll<COLS32>{}([&](auto col) {
            _mm_prefetch(reinterpret_cast<const char*>(pf_g + col * 32), _MM_HINT_T0);
            if constexpr (std::is_same_v<g_t, float>) {
              _mm_prefetch(reinterpret_cast<const char*>(pf_g + col * 32 + 16), _MM_HINT_T0);
            }
          });
        }

        Unroll<COLS16>{}([&](auto c) {
          __m512 vg;
          if constexpr (std::is_same_v<g_t, float>) {
            vg = _mm512_loadu_ps(g_row + c * 16);
          } else {
            vg = CVT_BF16_TO_FP32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(g_row + c * 16)));
          }
          if (p.A_log != nullptr) {
            __m512 vx = _mm512_add_ps(vg, v_dt[c]);
            if (p.has_lower_bound) {
              __m512 vexp = _mm512_fexp_u20_ps(_mm512_mul_ps(v_neg_A, vx));
              vg = _mm512_mul_ps(v_lb, _mm512_rcp14_nr_ps(_mm512_add_ps(v_one, vexp)));
            } else {
              at::vec::Vectorized<float> vx_vec(vx);
              at::vec::Vectorized<float> vsp = softplus(vx_vec, 20.0);
              vg = _mm512_mul_ps(v_neg_A, static_cast<__m512>(vsp));
            }
          }
          v_sum[c] = _mm512_add_ps(v_sum[c], vg);
          _mm512_storeu_ps(g_dst + c * 16, v_sum[c]);
        });

        const int64_t b_off = tok * p.beta_strideT + hv * p.beta_strideH;
        float b_val = p.beta_is_fp32 ? static_cast<const float*>(p.beta_raw)[b_off]
                                     : static_cast<float>(static_cast<const scalar_t*>(p.beta_raw)[b_off]);
        if (p.beta_is_raw) {
          b_val = 1.0f / (1.0f + std::exp(-b_val));
        }
        sc.beta_chunk[r] = b_val;
      }
    }

    // Step 3: Intra-chunk Aqk and Akk computation
    //   - Fast path A (whole-chunk BC=64, max_span <= 152.0f): midpoint g_ref = 0.5*(g_min+g_max) keeps
    //     |g - g_ref| <= 76.0f so a SINGLE AMX BRGEMM computes both Aqk and Akk directly into Aqk_Akk_f32.
    //   - Fast path B (2 sub-chunks BC=32, both spans <= 152.0f): 2 AMX BRGEMMs with midpoint recurrence.
    //   - Fallback C (BC=16 / exact): handles extreme gate spans > 152.0f without overflow/NaN.
    constexpr float kMaxDiagSpan = 76.0f;
    constexpr float kMaxMidSpan = 152.0f;
    constexpr int NUM_SUB_MAX = CHUNK_SIZE / BC;
    const int64_t num_sub = div_up((int)mb_size, BC);
    bool sub_has_d[NUM_SUB_MAX] = {false};
    bool sub_fast_diag[NUM_SUB_MAX] = {false};
    const float* d_ref[NUM_SUB_MAX] = {nullptr};

    float* __restrict__ Aqk_f32 = sc.Aqk_Akk_f32;
    float* __restrict__ Akk_f32 = sc.Aqk_Akk_f32 + CHUNK_SIZE * CHUNK_SIZE;

    auto compute_mid_and_span = [&](int64_t r_start, int64_t r_len, float* __restrict__ g_mid_dst) -> float {
      const __m512 vhalf = _mm512_set1_ps(0.5f);
      __m512 vmax_span = _mm512_setzero_ps();
      if (p.A_log != nullptr) {
        // Activated gate is <= 0, so g_chunk is monotonically non-increasing along r
        const float* __restrict__ g_first = sc.g_chunk + r_start * D;
        const float* __restrict__ g_end = sc.g_chunk + (r_start + r_len - 1) * D;
        Unroll<COLS16>{}([&](auto col) {
          __m512 vhi = _mm512_loadu_ps(g_first + col * 16);
          __m512 vlo = _mm512_loadu_ps(g_end + col * 16);
          vmax_span = _mm512_max_ps(vmax_span, _mm512_sub_ps(vhi, vlo));
          _mm512_storeu_ps(g_mid_dst + col * 16, _mm512_mul_ps(_mm512_add_ps(vhi, vlo), vhalf));
        });
      } else {
        __m512 vhi[COLS16];
        __m512 vlo[COLS16];
        const float* __restrict__ g0 = sc.g_chunk + r_start * D;
        Unroll<COLS16>{}([&](auto col) {
          vhi[col] = _mm512_loadu_ps(g0 + col * 16);
          vlo[col] = vhi[col];
        });
        for (int64_t r = 1; r < r_len; ++r) {
          const float* __restrict__ gr = sc.g_chunk + (r_start + r) * D;
          Unroll<COLS16>{}([&](auto col) {
            __m512 v = _mm512_loadu_ps(gr + col * 16);
            vhi[col] = _mm512_max_ps(vhi[col], v);
            vlo[col] = _mm512_min_ps(vlo[col], v);
          });
        }
        Unroll<COLS16>{}([&](auto col) {
          vmax_span = _mm512_max_ps(vmax_span, _mm512_sub_ps(vhi[col], vlo[col]));
          _mm512_storeu_ps(g_mid_dst + col * 16, _mm512_mul_ps(_mm512_add_ps(vhi[col], vlo[col]), vhalf));
        });
      }
      return _mm512_reduce_max_ps(vmax_span);
    };

    const float full_span = compute_mid_and_span(0, mb_size, sc.g_ref_buf[0]);
    if (full_span <= kMaxMidSpan) {
      // Fast path A: whole-chunk single AMX BRGEMM (0 recurrence, 0 B_f32, 0 memcpy)
      Akk_f32 = sc.Aqk_Akk_f32 + mb_size * CHUNK_SIZE;
      const float* __restrict__ g_mid = sc.g_ref_buf[0];
      for (int64_t ci = 0; ci < num_sub; ++ci) {
        sub_has_d[ci] = true;
        sub_fast_diag[ci] = true;
        d_ref[ci] = g_mid;
      }
      for (int64_t r = 0; r < mb_size; ++r) {
        const scalar_t* __restrict__ q_r = sc.q_chunk + r * D;
        const scalar_t* __restrict__ k_r = sc.k_chunk + r * D;
        const float* __restrict__ g_r = sc.g_chunk + r * D;
        scalar_t* __restrict__ qa_dst = sc.u.s3_full.A_blk + r * D;
        scalar_t* __restrict__ ka_dst = sc.u.s3_full.A_blk + (mb_size + r) * D;
        scalar_t* __restrict__ kb_dst = sc.B_tmp + r * D;
        float* __restrict__ ds = sc.d_sub + r * D;

        Unroll<COLS32>{}([&](auto col) {
          __m512 ep0 =
              _mm512_fexp_u20_ps(_mm512_sub_ps(_mm512_loadu_ps(g_r + col * 32), _mm512_loadu_ps(g_mid + col * 32)));
          __m512 ep1 = _mm512_fexp_u20_ps(
              _mm512_sub_ps(_mm512_loadu_ps(g_r + col * 32 + 16), _mm512_loadu_ps(g_mid + col * 32 + 16)));
          _mm512_storeu_ps(ds + col * 32, ep0);
          _mm512_storeu_ps(ds + col * 32 + 16, ep1);
          __m512 en0 = _mm512_rcp14_ps(ep0);
          __m512 en1 = _mm512_rcp14_ps(ep1);

          __m512i q16 = _mm512_loadu_si512(q_r + col * 32);
          __m512 q0 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(q16, 0)), ep0);
          __m512 q1 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(q16, 1)), ep1);
          _mm512_storeu_si512(qa_dst + col * 32, (__m512i)_mm512_cvtne2ps_pbh(q1, q0));

          __m512i k16 = _mm512_loadu_si512(k_r + col * 32);
          __m512 k0_raw = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(k16, 0));
          __m512 k1_raw = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(k16, 1));
          _mm512_storeu_si512(
              ka_dst + col * 32, (__m512i)_mm512_cvtne2ps_pbh(_mm512_mul_ps(k1_raw, ep1), _mm512_mul_ps(k0_raw, ep0)));
          _mm512_storeu_si512(
              kb_dst + col * 32, (__m512i)_mm512_cvtne2ps_pbh(_mm512_mul_ps(k1_raw, en1), _mm512_mul_ps(k0_raw, en0)));
        });
      }
      pack_vnni<scalar_t>(sc.B_packed, sc.B_tmp, mb_size, D, D, CHUNK_SIZE);
      at::native::cpublas::brgemm(
          2 * mb_size, mb_size, D, D, CHUNK_SIZE, CHUNK_SIZE, false, sc.u.s3_full.A_blk, sc.B_packed, sc.Aqk_Akk_f32);
    } else if (
        mb_size > 32 && compute_mid_and_span(0, 32, sc.g_ref_buf[0]) <= kMaxMidSpan &&
        compute_mid_and_span(32, mb_size - 32, sc.g_ref_buf[1]) <= kMaxMidSpan) {
      // Fast path B: 2 sub-chunks (BC = 32) with midpoint reference -> 2 AMX BRGEMMs total
      const float* __restrict__ g_mid0 = sc.g_ref_buf[0];
      const float* __restrict__ g_mid1 = sc.g_ref_buf[1];
      const int64_t L_1 = mb_size - 32;
      sub_has_d[0] = sub_has_d[1] = true;
      sub_fast_diag[0] = sub_fast_diag[1] = true;
      d_ref[0] = d_ref[1] = g_mid0;
      for (int64_t ci = 2; ci < num_sub; ++ci) {
        sub_has_d[ci] = true;
        sub_fast_diag[ci] = true;
        d_ref[ci] = g_mid1;
      }

      // Sub-chunk 0 (rows 0..31)
      for (int64_t r = 0; r < 32; ++r) {
        const scalar_t* __restrict__ q_r = sc.q_chunk + r * D;
        const scalar_t* __restrict__ k_r = sc.k_chunk + r * D;
        const float* __restrict__ g_r = sc.g_chunk + r * D;
        scalar_t* __restrict__ qa_dst = sc.u.s3_32.A_blk + r * D;
        scalar_t* __restrict__ ka_dst = sc.u.s3_32.A_blk + (32 + r) * D;
        scalar_t* __restrict__ kb_dst = sc.B_tmp + r * D;
        float* __restrict__ bf = sc.u.s3_32.B_f32 + r * D;
        float* __restrict__ ds = sc.d_sub + r * D;

        Unroll<COLS32>{}([&](auto col) {
          __m512 ep0 =
              _mm512_fexp_u20_ps(_mm512_sub_ps(_mm512_loadu_ps(g_r + col * 32), _mm512_loadu_ps(g_mid0 + col * 32)));
          __m512 ep1 = _mm512_fexp_u20_ps(
              _mm512_sub_ps(_mm512_loadu_ps(g_r + col * 32 + 16), _mm512_loadu_ps(g_mid0 + col * 32 + 16)));
          _mm512_storeu_ps(ds + col * 32, ep0);
          _mm512_storeu_ps(ds + col * 32 + 16, ep1);
          __m512 en0 = _mm512_rcp14_ps(ep0);
          __m512 en1 = _mm512_rcp14_ps(ep1);

          __m512i q16 = _mm512_loadu_si512(q_r + col * 32);
          __m512 q0 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(q16, 0)), ep0);
          __m512 q1 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(q16, 1)), ep1);
          _mm512_storeu_si512(qa_dst + col * 32, (__m512i)_mm512_cvtne2ps_pbh(q1, q0));

          __m512i k16 = _mm512_loadu_si512(k_r + col * 32);
          __m512 k0_raw = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(k16, 0));
          __m512 k1_raw = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(k16, 1));
          _mm512_storeu_si512(
              ka_dst + col * 32, (__m512i)_mm512_cvtne2ps_pbh(_mm512_mul_ps(k1_raw, ep1), _mm512_mul_ps(k0_raw, ep0)));
          __m512 kb0 = _mm512_mul_ps(k0_raw, en0);
          __m512 kb1 = _mm512_mul_ps(k1_raw, en1);
          _mm512_storeu_ps(bf + col * 32, kb0);
          _mm512_storeu_ps(bf + col * 32 + 16, kb1);
          _mm512_storeu_si512(kb_dst + col * 32, (__m512i)_mm512_cvtne2ps_pbh(kb1, kb0));
        });
      }
      pack_vnni<scalar_t>(sc.B_packed, sc.B_tmp, 32, D, D, CHUNK_SIZE);
      at::native::cpublas::brgemm(
          64, 32, D, D, CHUNK_SIZE, CHUNK_SIZE, false, sc.u.s3_32.A_blk, sc.B_packed, sc.u.s3_32.C_blk);
      kda_store_diag_block<CHUNK_SIZE>(Aqk_f32, Akk_f32, sc.u.s3_32.C_blk, 0, 32);

      // Sub-chunk 1 (rows 32..mb_size-1): rebase B_f32[0..31] from g_mid0 to g_mid1 without writing B_f32 back
      __m512 vmin_d = _mm512_set1_ps(1e30f);
      __m512 vmax_d = _mm512_set1_ps(-1e30f);
      Unroll<COLS16>{}([&](auto c) {
        __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(g_mid1 + c * 16), _mm512_loadu_ps(g_mid0 + c * 16));
        vmin_d = _mm512_min_ps(vmin_d, diff);
        vmax_d = _mm512_max_ps(vmax_d, diff);
      });
      const float min_diff = _mm512_reduce_min_ps(vmin_d);
      const float max_diff = _mm512_reduce_max_ps(vmax_d);
      if (min_diff >= -kMaxDiagSpan && max_diff <= kMaxDiagSpan) {
        __m512 step_dec[COLS16];
        Unroll<COLS16>{}([&](auto c) {
          step_dec[c] =
              _mm512_fexp_u20_ps(_mm512_sub_ps(_mm512_loadu_ps(g_mid1 + c * 16), _mm512_loadu_ps(g_mid0 + c * 16)));
        });
        for (int64_t j = 0; j < 32; ++j) {
          const float* __restrict__ bf = sc.u.s3_32.B_f32 + j * D;
          scalar_t* __restrict__ b_dst = sc.B_tmp + j * D;
          Unroll<COLS32>{}([&](auto col) {
            __m512 v0 = _mm512_mul_ps(_mm512_loadu_ps(bf + col * 32), step_dec[col * 2]);
            __m512 v1 = _mm512_mul_ps(_mm512_loadu_ps(bf + col * 32 + 16), step_dec[col * 2 + 1]);
            _mm512_storeu_si512(b_dst + col * 32, (__m512i)_mm512_cvtne2ps_pbh(v1, v0));
          });
        }
      } else if (min_diff >= -kMaxMidSpan && max_diff <= kMaxMidSpan) {
        const __m512 vhalf = _mm512_set1_ps(0.5f);
        __m512 half_dec[COLS16];
        Unroll<COLS16>{}([&](auto c) {
          __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(g_mid1 + c * 16), _mm512_loadu_ps(g_mid0 + c * 16));
          half_dec[c] = _mm512_fexp_u20_ps(_mm512_mul_ps(diff, vhalf));
        });
        for (int64_t j = 0; j < 32; ++j) {
          const float* __restrict__ bf = sc.u.s3_32.B_f32 + j * D;
          scalar_t* __restrict__ b_dst = sc.B_tmp + j * D;
          Unroll<COLS32>{}([&](auto col) {
            __m512 h0 = half_dec[col * 2];
            __m512 h1 = half_dec[col * 2 + 1];
            __m512 v0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(bf + col * 32), h0), h0);
            __m512 v1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(bf + col * 32 + 16), h1), h1);
            _mm512_storeu_si512(b_dst + col * 32, (__m512i)_mm512_cvtne2ps_pbh(v1, v0));
          });
        }
      } else {
        for (int64_t j = 0; j < 32; ++j) {
          const scalar_t* __restrict__ k_j = sc.k_chunk + j * D;
          const float* __restrict__ g_j = sc.g_chunk + j * D;
          scalar_t* __restrict__ b_dst = sc.B_tmp + j * D;
          Unroll<COLS32>{}([&](auto col) {
            __m512 d0 =
                _mm512_fexp_u20_ps(_mm512_sub_ps(_mm512_loadu_ps(g_mid1 + col * 32), _mm512_loadu_ps(g_j + col * 32)));
            __m512 d1 = _mm512_fexp_u20_ps(
                _mm512_sub_ps(_mm512_loadu_ps(g_mid1 + col * 32 + 16), _mm512_loadu_ps(g_j + col * 32 + 16)));
            __m512i k16 = _mm512_loadu_si512(k_j + col * 32);
            __m512 k0 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(k16, 0)), d0);
            __m512 k1 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(k16, 1)), d1);
            _mm512_storeu_si512(b_dst + col * 32, (__m512i)_mm512_cvtne2ps_pbh(k1, k0));
          });
        }
      }

      for (int64_t r = 0; r < L_1; ++r) {
        const scalar_t* __restrict__ q_r = sc.q_chunk + (32 + r) * D;
        const scalar_t* __restrict__ k_r = sc.k_chunk + (32 + r) * D;
        const float* __restrict__ g_r = sc.g_chunk + (32 + r) * D;
        scalar_t* __restrict__ qa_dst = sc.u.s3_32.A_blk + r * D;
        scalar_t* __restrict__ ka_dst = sc.u.s3_32.A_blk + (L_1 + r) * D;
        scalar_t* __restrict__ kb_dst = sc.B_tmp + (32 + r) * D;
        float* __restrict__ ds = sc.d_sub + (32 + r) * D;

        Unroll<COLS32>{}([&](auto col) {
          __m512 ep0 =
              _mm512_fexp_u20_ps(_mm512_sub_ps(_mm512_loadu_ps(g_r + col * 32), _mm512_loadu_ps(g_mid1 + col * 32)));
          __m512 ep1 = _mm512_fexp_u20_ps(
              _mm512_sub_ps(_mm512_loadu_ps(g_r + col * 32 + 16), _mm512_loadu_ps(g_mid1 + col * 32 + 16)));
          _mm512_storeu_ps(ds + col * 32, ep0);
          _mm512_storeu_ps(ds + col * 32 + 16, ep1);
          __m512 en0 = _mm512_rcp14_ps(ep0);
          __m512 en1 = _mm512_rcp14_ps(ep1);

          __m512i q16 = _mm512_loadu_si512(q_r + col * 32);
          __m512 q0 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(q16, 0)), ep0);
          __m512 q1 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(q16, 1)), ep1);
          _mm512_storeu_si512(qa_dst + col * 32, (__m512i)_mm512_cvtne2ps_pbh(q1, q0));

          __m512i k16 = _mm512_loadu_si512(k_r + col * 32);
          __m512 k0_raw = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(k16, 0));
          __m512 k1_raw = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(k16, 1));
          _mm512_storeu_si512(
              ka_dst + col * 32, (__m512i)_mm512_cvtne2ps_pbh(_mm512_mul_ps(k1_raw, ep1), _mm512_mul_ps(k0_raw, ep0)));
          _mm512_storeu_si512(
              kb_dst + col * 32, (__m512i)_mm512_cvtne2ps_pbh(_mm512_mul_ps(k1_raw, en1), _mm512_mul_ps(k0_raw, en0)));
        });
      }
      pack_vnni<scalar_t>(sc.B_packed, sc.B_tmp, mb_size, D, D, CHUNK_SIZE);
      at::native::cpublas::brgemm(
          2 * L_1, mb_size, D, D, CHUNK_SIZE, CHUNK_SIZE, false, sc.u.s3_32.A_blk, sc.B_packed, sc.u.s3_32.C_blk);
      for (int64_t r = 0; r < L_1; ++r) {
        std::memcpy(Aqk_f32 + (32 + r) * CHUNK_SIZE, sc.u.s3_32.C_blk + r * CHUNK_SIZE, (32 + r + 1) * sizeof(float));
        std::memcpy(
            Akk_f32 + (32 + r) * CHUNK_SIZE, sc.u.s3_32.C_blk + (L_1 + r) * CHUNK_SIZE, (32 + r) * sizeof(float));
      }
    } else {
      // Fallback C: BC = 16 sub-chunked path for extreme gate spans (> 152 across 32 tokens)
      bool prev_fast_diag = false;

      // 3.a Diagonal block c = 0
      {
        const int64_t L_0 = std::min(mb_size, int64_t(BC));
        const float* __restrict__ g_first = sc.g_chunk;
        const float* __restrict__ g_end = sc.g_chunk + (L_0 - 1) * D;
        __m512 vmax = _mm512_setzero_ps();
        Unroll<COLS16>{}([&](auto col) {
          vmax = _mm512_max_ps(
              vmax, _mm512_sub_ps(_mm512_loadu_ps(g_first + col * 16), _mm512_loadu_ps(g_end + col * 16)));
        });
        if (_mm512_reduce_max_ps(vmax) <= kMaxDiagSpan) {
          prev_fast_diag = true;
          sub_has_d[0] = true;
          sub_fast_diag[0] = true;
          d_ref[0] = g_first;
          for (int64_t r = 0; r < L_0; ++r) {
            const scalar_t* __restrict__ q_r = sc.q_chunk + r * D;
            const scalar_t* __restrict__ k_r = sc.k_chunk + r * D;
            const float* __restrict__ g_r = sc.g_chunk + r * D;
            scalar_t* __restrict__ qa_dst = sc.u.s3.A_blk + r * D;
            scalar_t* __restrict__ ka_dst = sc.u.s3.A_blk + (L_0 + r) * D;
            scalar_t* __restrict__ kb_dst = sc.B_tmp + r * D;
            float* __restrict__ bf = sc.u.s3.B_f32 + r * D;
            float* __restrict__ ds = sc.d_sub + r * D;

            Unroll<COLS32>{}([&](auto col) {
              __m512 ep0 = _mm512_fexp_u20_ps(
                  _mm512_sub_ps(_mm512_loadu_ps(g_r + col * 32), _mm512_loadu_ps(g_first + col * 32)));
              __m512 ep1 = _mm512_fexp_u20_ps(
                  _mm512_sub_ps(_mm512_loadu_ps(g_r + col * 32 + 16), _mm512_loadu_ps(g_first + col * 32 + 16)));
              _mm512_storeu_ps(ds + col * 32, ep0);
              _mm512_storeu_ps(ds + col * 32 + 16, ep1);
              __m512 en0 = _mm512_rcp14_ps(ep0);
              __m512 en1 = _mm512_rcp14_ps(ep1);

              __m512i q16 = _mm512_loadu_si512(q_r + col * 32);
              __m512 q0 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(q16, 0)), ep0);
              __m512 q1 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(q16, 1)), ep1);
              _mm512_storeu_si512(qa_dst + col * 32, (__m512i)_mm512_cvtne2ps_pbh(q1, q0));

              __m512i k16 = _mm512_loadu_si512(k_r + col * 32);
              __m512 k0_raw = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(k16, 0));
              __m512 k1_raw = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(k16, 1));
              _mm512_storeu_si512(
                  ka_dst + col * 32,
                  (__m512i)_mm512_cvtne2ps_pbh(_mm512_mul_ps(k1_raw, ep1), _mm512_mul_ps(k0_raw, ep0)));
              __m512 kb0 = _mm512_mul_ps(k0_raw, en0);
              __m512 kb1 = _mm512_mul_ps(k1_raw, en1);
              _mm512_storeu_ps(bf + col * 32, kb0);
              _mm512_storeu_ps(bf + col * 32 + 16, kb1);
              _mm512_storeu_si512(kb_dst + col * 32, (__m512i)_mm512_cvtne2ps_pbh(kb1, kb0));
            });
          }
          pack_vnni<scalar_t>(sc.B_packed, sc.B_tmp, L_0, D, D, CHUNK_SIZE);
          at::native::cpublas::brgemm(
              2 * L_0, L_0, D, D, CHUNK_SIZE, CHUNK_SIZE, false, sc.u.s3.A_blk, sc.B_packed, sc.u.s3.C_blk);
          kda_store_diag_block<CHUNK_SIZE>(Aqk_f32, Akk_f32, sc.u.s3.C_blk, 0, L_0);
        } else {
          kda_diag_exact_fallback<scalar_t, D, CHUNK_SIZE>(
              Aqk_f32, Akk_f32, sc.q_chunk, sc.k_chunk, sc.g_chunk, 0, L_0);
        }
      }

      // 3.b Off-diagonal + diagonal blocks for ci = 1 .. num_sub - 1
      for (int64_t ci = 1; ci < num_sub; ++ci) {
        const int64_t s_i = ci * BC;
        const int64_t L_i = std::min(mb_size - s_i, int64_t(BC));
        const int64_t N_j = s_i;
        const float* __restrict__ g_ref = sc.g_chunk + s_i * D;
        const float* __restrict__ g_end = sc.g_chunk + (s_i + L_i - 1) * D;

        __m512 vmax = _mm512_setzero_ps();
        Unroll<COLS16>{}([&](auto col) {
          vmax =
              _mm512_max_ps(vmax, _mm512_sub_ps(_mm512_loadu_ps(g_ref + col * 16), _mm512_loadu_ps(g_end + col * 16)));
        });
        const bool fast_diag = _mm512_reduce_max_ps(vmax) <= kMaxDiagSpan;
        const bool need_save_bf = fast_diag && (ci + 1 < num_sub);
        sub_has_d[ci] = true;
        sub_fast_diag[ci] = fast_diag;
        d_ref[ci] = g_ref;

        // Update prior sub-chunks via recurrence before overwriting B_f32[s_i..s_i+L_i-1]
        const int64_t prev_end = (ci - 1) * BC;
        const int64_t recur_end = prev_fast_diag ? N_j : prev_end;
        if (recur_end > 0) {
          const float* __restrict__ g_prev_ref = sc.g_chunk + prev_end * D;
          __m512 step_dec[COLS16];
          Unroll<COLS16>{}([&](auto c) {
            step_dec[c] = _mm512_fexp_u20_ps(
                _mm512_sub_ps(_mm512_loadu_ps(g_ref + c * 16), _mm512_loadu_ps(g_prev_ref + c * 16)));
          });
          for (int64_t j = 0; j < recur_end; ++j) {
            float* __restrict__ bf = sc.u.s3.B_f32 + j * D;
            scalar_t* __restrict__ b_dst = sc.B_tmp + j * D;
            Unroll<COLS32>{}([&](auto col) {
              __m512 v0 = _mm512_mul_ps(_mm512_loadu_ps(bf + col * 32), step_dec[col * 2]);
              __m512 v1 = _mm512_mul_ps(_mm512_loadu_ps(bf + col * 32 + 16), step_dec[col * 2 + 1]);
              if (ci + 1 < num_sub) {
                _mm512_storeu_ps(bf + col * 32, v0);
                _mm512_storeu_ps(bf + col * 32 + 16, v1);
              }
              _mm512_storeu_si512(b_dst + col * 32, (__m512i)_mm512_cvtne2ps_pbh(v1, v0));
            });
          }
        }

        // Fallback: compute newest sub-chunk directly only if previous diagonal block skipped fast_diag
        if (!prev_fast_diag) {
          for (int64_t j = prev_end; j < N_j; ++j) {
            const scalar_t* __restrict__ k_j = sc.k_chunk + j * D;
            const float* __restrict__ g_j = sc.g_chunk + j * D;
            float* __restrict__ bf = sc.u.s3.B_f32 + j * D;
            scalar_t* __restrict__ b_dst = sc.B_tmp + j * D;

            Unroll<COLS32>{}([&](auto col) {
              __m512 d0 =
                  _mm512_fexp_u20_ps(_mm512_sub_ps(_mm512_loadu_ps(g_ref + col * 32), _mm512_loadu_ps(g_j + col * 32)));
              __m512 d1 = _mm512_fexp_u20_ps(
                  _mm512_sub_ps(_mm512_loadu_ps(g_ref + col * 32 + 16), _mm512_loadu_ps(g_j + col * 32 + 16)));
              __m512i k16 = _mm512_loadu_si512(k_j + col * 32);
              __m512 k0 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(k16, 0)), d0);
              __m512 k1 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(k16, 1)), d1);
              if (ci + 1 < num_sub) {
                _mm512_storeu_ps(bf + col * 32, k0);
                _mm512_storeu_ps(bf + col * 32 + 16, k1);
              }
              _mm512_storeu_si512(b_dst + col * 32, (__m512i)_mm512_cvtne2ps_pbh(k1, k0));
            });
          }
        }

        // Build A_blk = [q_g; k_g] of shape [2 * L_i, D] and (if fast_diag) append B_diag into B_tmp[s_i..s_i+L_i-1]
        for (int64_t r = 0; r < L_i; ++r) {
          const scalar_t* __restrict__ q_r = sc.q_chunk + (s_i + r) * D;
          const scalar_t* __restrict__ k_r = sc.k_chunk + (s_i + r) * D;
          const float* __restrict__ g_r = sc.g_chunk + (s_i + r) * D;
          scalar_t* __restrict__ qa_dst = sc.u.s3.A_blk + r * D;
          scalar_t* __restrict__ ka_dst = sc.u.s3.A_blk + (L_i + r) * D;
          scalar_t* __restrict__ kb_dst = sc.B_tmp + (s_i + r) * D;
          float* __restrict__ bf = sc.u.s3.B_f32 + (s_i + r) * D;
          float* __restrict__ ds = sc.d_sub + (s_i + r) * D;

          Unroll<COLS32>{}([&](auto col) {
            __m512 d0 =
                _mm512_fexp_u20_ps(_mm512_sub_ps(_mm512_loadu_ps(g_r + col * 32), _mm512_loadu_ps(g_ref + col * 32)));
            __m512 d1 = _mm512_fexp_u20_ps(
                _mm512_sub_ps(_mm512_loadu_ps(g_r + col * 32 + 16), _mm512_loadu_ps(g_ref + col * 32 + 16)));
            _mm512_storeu_ps(ds + col * 32, d0);
            _mm512_storeu_ps(ds + col * 32 + 16, d1);
            __m512i q16 = _mm512_loadu_si512(q_r + col * 32);
            __m512 q0 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(q16, 0)), d0);
            __m512 q1 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(q16, 1)), d1);
            _mm512_storeu_si512(qa_dst + col * 32, (__m512i)_mm512_cvtne2ps_pbh(q1, q0));

            __m512i k16 = _mm512_loadu_si512(k_r + col * 32);
            __m512 k0_raw = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(k16, 0));
            __m512 k1_raw = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(k16, 1));
            _mm512_storeu_si512(
                ka_dst + col * 32, (__m512i)_mm512_cvtne2ps_pbh(_mm512_mul_ps(k1_raw, d1), _mm512_mul_ps(k0_raw, d0)));
            if (fast_diag) {
              __m512 kb0 = _mm512_mul_ps(k0_raw, _mm512_rcp14_ps(d0));
              __m512 kb1 = _mm512_mul_ps(k1_raw, _mm512_rcp14_ps(d1));
              if (need_save_bf) {
                _mm512_storeu_ps(bf + col * 32, kb0);
                _mm512_storeu_ps(bf + col * 32 + 16, kb1);
              }
              _mm512_storeu_si512(kb_dst + col * 32, (__m512i)_mm512_cvtne2ps_pbh(kb1, kb0));
            }
          });
        }

        if (fast_diag) {
          const int64_t N_tot = N_j + L_i;
          pack_vnni<scalar_t>(sc.B_packed, sc.B_tmp, N_tot, D, D, CHUNK_SIZE);
          at::native::cpublas::brgemm(
              2 * L_i, N_tot, D, D, CHUNK_SIZE, CHUNK_SIZE, false, sc.u.s3.A_blk, sc.B_packed, sc.u.s3.C_blk);
          for (int64_t r = 0; r < L_i; ++r) {
            std::memcpy(
                Aqk_f32 + (s_i + r) * CHUNK_SIZE, sc.u.s3.C_blk + r * CHUNK_SIZE, (N_j + r + 1) * sizeof(float));
            std::memcpy(
                Akk_f32 + (s_i + r) * CHUNK_SIZE, sc.u.s3.C_blk + (L_i + r) * CHUNK_SIZE, (N_j + r) * sizeof(float));
          }
        } else {
          pack_vnni<scalar_t>(sc.B_packed, sc.B_tmp, N_j, D, D, CHUNK_SIZE);
          at::native::cpublas::brgemm(
              2 * L_i, N_j, D, D, CHUNK_SIZE, CHUNK_SIZE, false, sc.u.s3.A_blk, sc.B_packed, sc.u.s3.C_blk);
          for (int64_t r = 0; r < L_i; ++r) {
            std::memcpy(Aqk_f32 + (s_i + r) * CHUNK_SIZE, sc.u.s3.C_blk + r * CHUNK_SIZE, N_j * sizeof(float));
            std::memcpy(Akk_f32 + (s_i + r) * CHUNK_SIZE, sc.u.s3.C_blk + (L_i + r) * CHUNK_SIZE, N_j * sizeof(float));
          }
          kda_diag_exact_fallback<scalar_t, D, CHUNK_SIZE>(
              Aqk_f32, Akk_f32, sc.q_chunk, sc.k_chunk, sc.g_chunk, s_i, L_i);
        }
        prev_fast_diag = fast_diag;
      }
    }

    // Step 4 & 5: Convert Aqk -> Aqk_out (lower incl. diag) and solve (I + L)^{-1} in FP32 -> sc.attn2 (BF16)
    {
      constexpr int CCOLS = CHUNK_SIZE / 16;
      static_assert(CCOLS == 4);
      for (int64_t row = 0; row < mb_size; ++row) {
        const __m512 vneg_beta = _mm512_set1_ps(-sc.beta_chunk[row]);
        float* __restrict__ akk_row = Akk_f32 + row * CHUNK_SIZE;
        Unroll<CCOLS>{}([&](auto col) {
          const int len_qk = std::max(0, std::min((int)row + 1 - (int)col * 16, 16));
          const int len_kk = std::max(0, std::min((int)row - (int)col * 16, 16));
          __m512 vqk = _mm512_setzero_ps();
          if (len_qk > 0) {
            const __mmask16 m_qk = static_cast<__mmask16>((1u << len_qk) - 1u);
            vqk = _mm512_maskz_loadu_ps(m_qk, Aqk_f32 + row * CHUNK_SIZE + col * 16);
          }
          _mm256_storeu_si256(
              reinterpret_cast<__m256i*>(Aqk_out + row * CHUNK_SIZE + col * 16), (__m256i)_mm512_cvtneps_pbh(vqk));

          __m512 vkk = _mm512_setzero_ps();
          if (len_kk > 0) {
            const __mmask16 m_kk = static_cast<__mmask16>((1u << len_kk) - 1u);
            vkk = _mm512_mul_ps(_mm512_maskz_loadu_ps(m_kk, akk_row + col * 16), vneg_beta);
          }
          _mm512_storeu_ps(akk_row + col * 16, vkk);
        });
      }

      solve_tril_fp32_kernel<scalar_t, CHUNK_SIZE>::apply(sc.attn2, Akk_f32, mb_size);
    }

    // Emit gl_out = exp(g_last) for inter-chunk state decay
    const float* __restrict__ g_last = sc.g_chunk + (mb_size - 1) * D;
    Unroll<COLS16>{}(
        [&](auto col) { _mm512_storeu_ps(gl_out + col * 16, _mm512_fexp_u20_ps(_mm512_loadu_ps(g_last + col * 16))); });

    // Step 6: Compute qg = q * exp(G) and k_beta_g = k * beta * exp(G) directly into VNNI2 sc.B_packed, then w = A @
    // k_beta_g. Reuses d_sub[r] = exp(G[r] - d_ref[ci]) from Step 3: exp(G[r]) = exp(d_ref[ci]) * d_sub[r].
    {
      const __m512i vzero = _mm512_setzero_si512();
      const int64_t num_sub_pad = padded_mb_size / BC;
      for (int64_t ci = 0; ci < num_sub_pad; ++ci) {
        const int64_t s_i = ci * BC;
        bool has_d = (s_i < mb_size) && sub_has_d[ci];
        __m512 base_exp[COLS16];
        bool all_zero = (s_i >= mb_size);
        if (s_i < mb_size) {
          // Check if the entire sub-chunk has g < -88 (exp == 0)
          const float* __restrict__ g_start = sc.g_chunk + s_i * D;
          __m512 vmax_start = _mm512_set1_ps(-1e30f);
          Unroll<COLS16>{}([&](auto c) { vmax_start = _mm512_max_ps(vmax_start, _mm512_loadu_ps(g_start + c * 16)); });
          if (p.A_log != nullptr && _mm512_reduce_max_ps(vmax_start) < -88.0f) {
            all_zero = true;
          } else if (has_d) {
            const float* __restrict__ g_ref = d_ref[ci];
            __m512 vmin_ref = _mm512_set1_ps(1e30f);
            Unroll<COLS16>{}([&](auto c) {
              __m512 vg = _mm512_loadu_ps(g_ref + c * 16);
              vmin_ref = _mm512_min_ps(vmin_ref, vg);
              base_exp[c] = _mm512_fexp_u20_ps(vg);
            });
            if (_mm512_reduce_min_ps(vmin_ref) < -kMaxDiagSpan) {
              has_d = false;
            }
          }
        }

        if (all_zero) {
          for (int64_t kb = s_i / 2; kb < (s_i + BC) / 2; ++kb) {
            const int64_t r0 = kb * 2;
            const int64_t r1 = r0 + 1;
            scalar_t* __restrict__ b_dst = sc.B_packed + kb * D * 2;
            Unroll<COLS32>{}([&](auto col) {
              if (r0 < mb_size) {
                _mm512_storeu_si512(qg_out + r0 * D + col * 32, vzero);
              }
              if (r1 < mb_size) {
                _mm512_storeu_si512(qg_out + r1 * D + col * 32, vzero);
              }
              _mm512_storeu_si512(b_dst + col * 64, vzero);
              _mm512_storeu_si512(b_dst + col * 64 + 32, vzero);
            });
          }
          continue;
        }

        for (int64_t kb = s_i / 2; kb < (s_i + BC) / 2; ++kb) {
          const int64_t r0 = kb * 2;
          const int64_t r1 = r0 + 1;
          const bool valid0 = r0 < mb_size;
          const bool valid1 = r1 < mb_size;
          const __m512 vb0 = valid0 ? _mm512_set1_ps(sc.beta_chunk[r0]) : _mm512_setzero_ps();
          const __m512 vb1 = valid1 ? _mm512_set1_ps(sc.beta_chunk[r1]) : _mm512_setzero_ps();
          scalar_t* __restrict__ b_dst = sc.B_packed + kb * D * 2;

          Unroll<COLS32>{}([&](auto col) {
            __m512i kb_s0 = vzero;
            __m512i kb_s1 = vzero;
            if (valid0) {
              __m512 eg0 = has_d ? _mm512_mul_ps(base_exp[col * 2], _mm512_loadu_ps(sc.d_sub + r0 * D + col * 32))
                                 : _mm512_fexp_u20_ps(_mm512_loadu_ps(sc.g_chunk + r0 * D + col * 32));
              __m512 eg1 =
                  has_d ? _mm512_mul_ps(base_exp[col * 2 + 1], _mm512_loadu_ps(sc.d_sub + r0 * D + col * 32 + 16))
                        : _mm512_fexp_u20_ps(_mm512_loadu_ps(sc.g_chunk + r0 * D + col * 32 + 16));
              __m512i q16 = _mm512_loadu_si512(sc.q_chunk + r0 * D + col * 32);
              __m512 q0 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(q16, 0)), eg0);
              __m512 q1 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(q16, 1)), eg1);
              _mm512_storeu_si512(qg_out + r0 * D + col * 32, (__m512i)_mm512_cvtne2ps_pbh(q1, q0));

              __m512i k16 = _mm512_loadu_si512(sc.k_chunk + r0 * D + col * 32);
              __m512 k0 = _mm512_mul_ps(_mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(k16, 0)), vb0), eg0);
              __m512 k1 = _mm512_mul_ps(_mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(k16, 1)), vb0), eg1);
              kb_s0 = (__m512i)_mm512_cvtne2ps_pbh(k1, k0);
            }
            if (valid1) {
              __m512 eg0 = has_d ? _mm512_mul_ps(base_exp[col * 2], _mm512_loadu_ps(sc.d_sub + r1 * D + col * 32))
                                 : _mm512_fexp_u20_ps(_mm512_loadu_ps(sc.g_chunk + r1 * D + col * 32));
              __m512 eg1 =
                  has_d ? _mm512_mul_ps(base_exp[col * 2 + 1], _mm512_loadu_ps(sc.d_sub + r1 * D + col * 32 + 16))
                        : _mm512_fexp_u20_ps(_mm512_loadu_ps(sc.g_chunk + r1 * D + col * 32 + 16));
              __m512i q16 = _mm512_loadu_si512(sc.q_chunk + r1 * D + col * 32);
              __m512 q0 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(q16, 0)), eg0);
              __m512 q1 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(q16, 1)), eg1);
              _mm512_storeu_si512(qg_out + r1 * D + col * 32, (__m512i)_mm512_cvtne2ps_pbh(q1, q0));

              __m512i k16 = _mm512_loadu_si512(sc.k_chunk + r1 * D + col * 32);
              __m512 k0 = _mm512_mul_ps(_mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(k16, 0)), vb1), eg0);
              __m512 k1 = _mm512_mul_ps(_mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(k16, 1)), vb1), eg1);
              kb_s1 = (__m512i)_mm512_cvtne2ps_pbh(k1, k0);
            }
            auto [d0, d1] = transpose_2x32_16bit(kb_s0, kb_s1);
            _mm512_storeu_si512(b_dst + col * 64, d0);
            _mm512_storeu_si512(b_dst + col * 64 + 32, d1);
          });
        }
      }
    }
    at::native::cpublas::brgemm(
        mb_size, D, padded_mb_size, CHUNK_SIZE, D, D, false, sc.attn2, sc.B_packed, sc.u.s6.tmp_f32);
    update_kernel<scalar_t, D>::apply(w_out, sc.u.s6.tmp_f32, mb_size, D, D);

    // Step 7: Compute v_beta = v * beta directly into VNNI2 sc.B_packed, then u = A @ v_beta
    {
      const __m512i vzero = _mm512_setzero_si512();
      for (int64_t kb = 0; kb < padded_mb_size / 2; ++kb) {
        const int64_t r0 = kb * 2;
        const int64_t r1 = r0 + 1;
        const bool valid0 = r0 < mb_size;
        const bool valid1 = r1 < mb_size;
        const __m512 vb0 = valid0 ? _mm512_set1_ps(sc.beta_chunk[r0]) : _mm512_setzero_ps();
        const __m512 vb1 = valid1 ? _mm512_set1_ps(sc.beta_chunk[r1]) : _mm512_setzero_ps();
        const scalar_t* __restrict__ v_r0 =
            valid0 ? (p.v + (batch_offset + mb_start + r0) * p.v_strideT + hv * p.v_strideH) : nullptr;
        const scalar_t* __restrict__ v_r1 =
            valid1 ? (p.v + (batch_offset + mb_start + r1) * p.v_strideT + hv * p.v_strideH) : nullptr;
        scalar_t* __restrict__ b_dst = sc.B_packed + kb * D * 2;
        if (p.v_strideT > D && r0 + 4 < mb_size) {
          const scalar_t* pf0 = p.v + (batch_offset + mb_start + r0 + 4) * p.v_strideT + hv * p.v_strideH;
          const scalar_t* pf1 = p.v + (batch_offset + mb_start + r1 + 4) * p.v_strideT + hv * p.v_strideH;
          Unroll<COLS32>{}([&](auto col) {
            _mm_prefetch(reinterpret_cast<const char*>(pf0 + col * 32), _MM_HINT_T0);
            if (r1 + 4 < mb_size) {
              _mm_prefetch(reinterpret_cast<const char*>(pf1 + col * 32), _MM_HINT_T0);
            }
          });
        }

        Unroll<COLS32>{}([&](auto col) {
          __m512i vs0 = vzero;
          __m512i vs1 = vzero;
          if (valid0) {
            __m512i v16 = _mm512_loadu_si512(v_r0 + col * 32);
            __m512 v0 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(v16, 0)), vb0);
            __m512 v1 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(v16, 1)), vb0);
            vs0 = (__m512i)_mm512_cvtne2ps_pbh(v1, v0);
          }
          if (valid1) {
            __m512i v16 = _mm512_loadu_si512(v_r1 + col * 32);
            __m512 v0 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(v16, 0)), vb1);
            __m512 v1 = _mm512_mul_ps(CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(v16, 1)), vb1);
            vs1 = (__m512i)_mm512_cvtne2ps_pbh(v1, v0);
          }
          auto [d0, d1] = transpose_2x32_16bit(vs0, vs1);
          _mm512_storeu_si512(b_dst + col * 64, d0);
          _mm512_storeu_si512(b_dst + col * 64 + 32, d1);
        });
      }
    }
    at::native::cpublas::brgemm(
        mb_size, D, padded_mb_size, CHUNK_SIZE, D, D, false, sc.attn2, sc.B_packed, sc.u.s6.tmp_f32);
    update_kernel<scalar_t, D>::apply(u_out, sc.u.s6.tmp_f32, mb_size, D, D);

    // Step 8: Emit kg_T = (k * exp(G_last - G))^T [D, CHUNK_SIZE]
    // Reuses d_sub[r] = exp(G[r] - d_ref[mb]) from Step 3: exp(G_last - G[r]) = exp(G_last - d_ref[mb]) / d_sub[r].
    const int MB_pad = padded_mb_size / 16;
    __m256i va[16];
    const __m256i vzero256 = _mm256_setzero_si256();
    for (int mb = 0; mb < MB_pad; ++mb) {
      const int64_t s_i = mb * 16;
      if (s_i >= mb_size) {
        for (int kb = 0; kb < COLS16; ++kb) {
          scalar_t* __restrict__ kg_dst = kg_out + kb * 16 * CHUNK_SIZE + s_i;
          Unroll<16>{}(
              [&](auto k_i) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(kg_dst + k_i * CHUNK_SIZE), vzero256); });
        }
        continue;
      }
      const int64_t end_r = std::min<int64_t>(s_i + 15, mb_size - 1);
      __m512 vmax_end = _mm512_set1_ps(-1e30f);
      Unroll<COLS16>{}([&](auto kb) {
        __m512 vgl = _mm512_loadu_ps(g_last + kb * 16);
        vmax_end = _mm512_max_ps(vmax_end, _mm512_sub_ps(vgl, _mm512_loadu_ps(sc.g_chunk + end_r * D + kb * 16)));
      });
      if (p.A_log != nullptr && _mm512_reduce_max_ps(vmax_end) < -88.0f) {
        for (int kb = 0; kb < COLS16; ++kb) {
          scalar_t* __restrict__ kg_dst = kg_out + kb * 16 * CHUNK_SIZE + s_i;
          Unroll<16>{}(
              [&](auto k_i) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(kg_dst + k_i * CHUNK_SIZE), vzero256); });
        }
        continue;
      }
      const float* __restrict__ g_ref = d_ref[mb];
      bool reuse_d = sub_fast_diag[mb] && (g_ref != nullptr);
      if (reuse_d) {
        __m512 vmin_ref = _mm512_set1_ps(1e30f);
        __m512 vmax_ref = _mm512_set1_ps(-1e30f);
        Unroll<COLS16>{}([&](auto kb) {
          __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(g_last + kb * 16), _mm512_loadu_ps(g_ref + kb * 16));
          vmin_ref = _mm512_min_ps(vmin_ref, diff);
          vmax_ref = _mm512_max_ps(vmax_ref, diff);
        });
        reuse_d = (_mm512_reduce_min_ps(vmin_ref) >= -kMaxDiagSpan) && (_mm512_reduce_max_ps(vmax_ref) <= kMaxDiagSpan);
      }
      for (int kb = 0; kb < COLS16; ++kb) {
        const __m512 vgl = _mm512_loadu_ps(g_last + kb * 16);
        const __m512 vbase =
            reuse_d ? _mm512_fexp_u20_ps(_mm512_sub_ps(vgl, _mm512_loadu_ps(g_ref + kb * 16))) : _mm512_setzero_ps();
        scalar_t* __restrict__ kg_dst = kg_out + kb * 16 * CHUNK_SIZE + s_i;
        Unroll<16>{}([&](auto m) {
          const int r = s_i + m;
          if (r < mb_size) {
            __m256i k16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sc.k_chunk + r * D + kb * 16));
            __m512 dec = reuse_d
                             ? _mm512_mul_ps(vbase, _mm512_rcp14_ps(_mm512_loadu_ps(sc.d_sub + r * D + kb * 16)))
                             : _mm512_fexp_u20_ps(_mm512_sub_ps(vgl, _mm512_loadu_ps(sc.g_chunk + r * D + kb * 16)));
            va[m] = (__m256i)_mm512_cvtneps_pbh(_mm512_mul_ps(CVT_BF16_TO_FP32(k16), dec));
          } else {
            va[m] = vzero256;
          }
        });
        transpose_16x16_16bit(va);
        Unroll<16>{}(
            [&](auto k_i) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(kg_dst + k_i * CHUNK_SIZE), va[k_i]); });
      }
    }
  }
};

template <typename scalar_t, typename g_t, int D, int CHUNK_SIZE>
void chunk_kda_fwd_intra_kernel_impl(
    scalar_t* __restrict__ wqg,
    scalar_t* __restrict__ u,
    scalar_t* __restrict__ Aqk,
    scalar_t* __restrict__ kg_T,
    float* __restrict__ g_last_exp,
    const kda_params<scalar_t, g_t>& p,
    const int32_t* __restrict__ chunk_indices,
    int64_t NT) {
  const int64_t HG = p.Hv / p.H;
  at::parallel_for(0, NT * p.Hv, 0, [&](int64_t begin, int64_t end) {
    int64_t nt{0}, hv{0};
    data_index_init(begin, nt, NT, hv, p.Hv);

    kda_intra_buf<scalar_t, D, CHUNK_SIZE> buf;
    buf.zero_init();

    for (int64_t idx = begin; idx < end; ++idx) {
      const int64_t h = hv / HG;
      const int32_t bs = chunk_indices[nt * 2 + 0];
      const int32_t batch_offset = p.cu_seqlens[bs];
      const int32_t seqlen = p.cu_seqlens[bs + 1] - p.cu_seqlens[bs];
      const int64_t mb_start = static_cast<int64_t>(chunk_indices[nt * 2 + 1]) * CHUNK_SIZE;
      const int64_t mb_size = std::min(seqlen - mb_start, int64_t(CHUNK_SIZE));
      const int64_t padded_mb_size = div_up((int)mb_size, TILE_K) * TILE_K;
      const int64_t chunk_id = nt * p.Hv + hv;
      scalar_t* __restrict__ w_ptr = wqg + chunk_id * (2 * CHUNK_SIZE * D);
      scalar_t* __restrict__ qg_ptr = w_ptr + mb_size * D;

      kda_intra_single_chunk_kernel<scalar_t, g_t, D, CHUNK_SIZE>::apply(
          w_ptr,
          u + chunk_id * (CHUNK_SIZE * D),
          Aqk + chunk_id * (CHUNK_SIZE * CHUNK_SIZE),
          qg_ptr,
          kg_T + chunk_id * (D * CHUNK_SIZE),
          g_last_exp + chunk_id * D,
          p,
          batch_offset,
          mb_start,
          mb_size,
          padded_mb_size,
          h,
          hv,
          buf);

      data_index_step(nt, NT, hv, p.Hv);
    }
    at::native::cpublas::brgemm_release();
  });
}

// Fully fused KDA intra+inter kernel: parallels over [num_seqs, Hv] with 0 MB global temp memory.
// Intermediates stay in per-thread L1d/L2 stack buffers.
template <typename scalar_t, typename g_t, int D, int CHUNK_SIZE>
void chunk_kda_fwd_fused_kernel_impl(
    scalar_t* __restrict__ out,
    float* __restrict__ state,
    int64_t state_slot_stride,
    const int32_t* __restrict__ indices,
    const kda_params<scalar_t, g_t>& p,
    float* __restrict__ track_state,
    int64_t track_slot_stride,
    const int32_t* __restrict__ track_chunk_idx,
    int64_t num_seqs,
    int64_t o_strideT,
    int64_t o_strideH) {
  const int64_t HG = p.Hv / p.H;

  at::parallel_for(0, num_seqs * p.Hv, 0, [&](int64_t begin, int64_t end) {
    int64_t bs{0}, hv{0};
    data_index_init(begin, bs, num_seqs, hv, p.Hv);

    kda_intra_buf<scalar_t, D, CHUNK_SIZE> intra_buf;
    intra_buf.zero_init();
    chunk_inter_buf<scalar_t, D, D, CHUNK_SIZE> inter_buf;
    inter_buf.zero_init();

    // Pack w and qg adjacently so chunk_inter_single_chunk fuses [w; qg] @ S into one AMX BRGEMM
    DECL_BUF(scalar_t, wqg_buf, 2 * CHUNK_SIZE * D);
    DECL_BUF(scalar_t, u_buf, CHUNK_SIZE * D);
    DECL_BUF(scalar_t, Aqk_buf, CHUNK_SIZE * CHUNK_SIZE);
    DECL_BUF(scalar_t, kg_T_buf, D * CHUNK_SIZE);
    DECL_BUF(float, gl_buf, D);

    for (int64_t idx = begin; idx < end; ++idx) {
      const int64_t h = hv / HG;
      const int32_t batch_offset = p.cu_seqlens[bs];
      const int32_t seqlen = p.cu_seqlens[bs + 1] - p.cu_seqlens[bs];
      const int64_t state_index = indices[bs];
      float* __restrict__ s_ptr = nullptr;
      if (state_index >= 0) {
        s_ptr = state + state_index * state_slot_stride + hv * (D * D);
      } else {
        fill_stub<float, D * D>(inter_buf.local_state, 0.f);
        s_ptr = inter_buf.local_state;
      }
      const int32_t i_track = track_chunk_idx != nullptr ? track_chunk_idx[bs] : -1;
      int32_t chunk_in_seq = 0;

      for (int64_t mb_start = 0; mb_start < seqlen; mb_start += CHUNK_SIZE, ++chunk_in_seq) {
        if (track_state != nullptr && chunk_in_seq == i_track) {
          copy_stub(track_state + bs * track_slot_stride + hv * (D * D), s_ptr, D * D);
        }
        const int64_t mb_size = std::min(seqlen - mb_start, int64_t(CHUNK_SIZE));
        const int64_t padded_mb_size = div_up((int)mb_size, TILE_K) * TILE_K;
        scalar_t* __restrict__ w_buf = wqg_buf;
        scalar_t* __restrict__ qg_buf = wqg_buf + mb_size * D;

        kda_intra_single_chunk_kernel<scalar_t, g_t, D, CHUNK_SIZE>::apply(
            w_buf,
            u_buf,
            Aqk_buf,
            qg_buf,
            kg_T_buf,
            gl_buf,
            p,
            batch_offset,
            mb_start,
            mb_size,
            padded_mb_size,
            h,
            hv,
            intra_buf);

        chunk_inter_single_chunk<scalar_t, D, D, CHUNK_SIZE, true>(
            out + (batch_offset + mb_start) * o_strideT + hv * o_strideH,
            s_ptr,
            D,
            wqg_buf,
            u_buf,
            Aqk_buf,
            kg_T_buf,
            gl_buf,
            mb_size,
            padded_mb_size,
            o_strideT,
            inter_buf);
      }

      data_index_step(bs, num_seqs, hv, p.Hv);
    }
    at::native::cpublas::brgemm_release();
  });
}

}  // anonymous namespace

template <int CHUNK_SIZE>
int32_t get_max_seq_chunks(const int32_t* cu_seqlens, int64_t num_seqs) {
  int32_t max_c = 0;
  for (int64_t row = 0; row < num_seqs; ++row) {
    max_c = std::max(max_c, div_up(cu_seqlens[row + 1] - cu_seqlens[row], CHUNK_SIZE));
  }
  return max_c;
}

template <int CHUNK_SIZE>
int64_t prepare_wave_chunk_indices(
    const int32_t* cu_seqlens,
    int64_t num_seqs,
    int32_t wave_start,
    int32_t wave_chunks,
    std::vector<int32_t>& wave_indices,
    std::vector<int32_t>& wave_offsets) {
  wave_offsets.resize(num_seqs + 1);
  int32_t total = 0;
  wave_offsets[0] = 0;
  for (int64_t row = 0; row < num_seqs; ++row) {
    int32_t seq_chunks = div_up(cu_seqlens[row + 1] - cu_seqlens[row], CHUNK_SIZE);
    int32_t c_end = std::min(seq_chunks, wave_start + wave_chunks);
    int32_t cnt = c_end > wave_start ? (c_end - wave_start) : 0;
    total += cnt;
    wave_offsets[row + 1] = total;
  }
  wave_indices.resize(static_cast<size_t>(total) * 2);
  int64_t idx = 0;
  for (int32_t row = 0; row < num_seqs; ++row) {
    int32_t seq_chunks = div_up(cu_seqlens[row + 1] - cu_seqlens[row], CHUNK_SIZE);
    int32_t c_end = std::min(seq_chunks, wave_start + wave_chunks);
    for (int32_t col = wave_start; col < c_end; ++col) {
      wave_indices[idx * 2 + 0] = row;
      wave_indices[idx * 2 + 1] = col;
      idx++;
    }
  }
  return total;
}

// [NB]: Support only varlen inputs
//   B: packed batch dim of q/k/v (== 1)
//   num_seqs: number of variable-length sequences
//
//   query: [B, T, H, D] BF16 (D == 128)
//   key: [B, T, H, D] BF16
//   value: [B, T, Hv, Dv] BF16 (Dv == 128)
//   g: [B, T, Hv] or [T, Hv] FP32 (activated) or BF16 (raw `a` when A_log is provided)
//   beta: [B, T, Hv] or [T, Hv] BF16 (raw `b` when beta_is_raw=true, else sigmoid-activated)
//   initial_state: [num_slots, Hv, Dv, D] FP32
//   cu_seqlens: [num_seqs + 1] INT32
at::Tensor chunk_gated_delta_rule_cpu(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& g,
    const at::Tensor& beta,
    const at::Tensor& initial_state,
    bool output_final_state,
    const at::Tensor& cu_seqlens,
    bool head_first,
    bool use_qk_l2norm_in_kernel,
    const at::Tensor& initial_state_indices,
    double eps = 1e-6,
    const std::optional<at::Tensor>& out = std::nullopt,
    const std::optional<at::Tensor>& A_log = std::nullopt,
    const std::optional<at::Tensor>& dt_bias = std::nullopt,
    bool beta_is_raw = false) {
  TORCH_CHECK(!head_first, "chunk_gated_delta_rule_cpu: does not support head first");

  int64_t B = query.size(0);
  int64_t T = query.size(1);
  int64_t H = query.size(2);
  int64_t D = query.size(3);
  int64_t Hv = value.size(2);
  int64_t Dv = value.size(3);
  int64_t num_seqs = initial_state_indices.size(0);

  TORCH_CHECK(B == 1, __func__, ": expect batch size to be 1");
  TORCH_CHECK(Hv % H == 0, __func__, ": expect num_heads_kv multiple of num_heads.");
  TORCH_CHECK(
      D == kHeadDim && Dv == kHeadDim,
      __func__,
      ": expect head_dim == head_dim_v == ",
      kHeadDim,
      ", got ",
      D,
      " / ",
      Dv);
  CHECK_INPUT_SHAPE_DTYPE<true>(query, {B, T, H, D}, at::kBFloat16);
  CHECK_INPUT_SHAPE_DTYPE<true>(key, {B, T, H, D}, at::kBFloat16);
  CHECK_INPUT_SHAPE_DTYPE<true>(value, {B, T, Hv, Dv}, at::kBFloat16);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(g);
  TORCH_CHECK(
      (g.dim() == 3 && g.size(0) == B && g.size(1) == T && g.size(2) == Hv) ||
          (g.dim() == 2 && g.size(0) == T && g.size(1) == Hv),
      __func__,
      ": unexpected g shape");
  TORCH_CHECK(
      g.scalar_type() == at::kFloat || (A_log.has_value() && g.scalar_type() == at::kBFloat16),
      __func__,
      ": expect g dtype to be float32 (or bfloat16 when A_log is provided)");
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(beta);
  TORCH_CHECK(
      (beta.dim() == 3 && beta.size(0) == B && beta.size(1) == T && beta.size(2) == Hv) ||
          (beta.dim() == 2 && beta.size(0) == T && beta.size(1) == Hv),
      __func__,
      ": unexpected beta shape");
  CHECK_EQ(beta.scalar_type(), at::kBFloat16);
  CHECK_INPUT_SHAPE_DTYPE<false>(cu_seqlens, {num_seqs + 1}, at::kInt);
  CHECK_INPUT_SHAPE_DTYPE<false>(initial_state, {initial_state.size(0), Hv, Dv, D}, at::kFloat);
  CHECK_INPUT_SHAPE_DTYPE<false>(initial_state_indices, {num_seqs}, at::kInt);

  const void* A_log_ptr = nullptr;
  bool A_log_is_fp32 = true;
  if (A_log.has_value()) {
    const auto& al = *A_log;
    CHECK_INPUT(al);
    CHECK_EQ(al.numel(), Hv);
    TORCH_CHECK(
        al.scalar_type() == at::kFloat || al.scalar_type() == at::kBFloat16,
        __func__,
        ": expect A_log dtype to be float32 or bfloat16");
    A_log_ptr = al.data_ptr();
    A_log_is_fp32 = al.scalar_type() == at::kFloat;
  }

  const void* dt_bias_ptr = nullptr;
  bool dt_bias_is_fp32 = false;
  if (dt_bias.has_value()) {
    const auto& dtb = *dt_bias;
    CHECK_INPUT(dtb);
    CHECK_EQ(dtb.numel(), Hv);
    TORCH_CHECK(
        dtb.scalar_type() == at::kFloat || dtb.scalar_type() == at::kBFloat16,
        __func__,
        ": expect dt_bias dtype to be float32 or bfloat16");
    dt_bias_ptr = dtb.data_ptr();
    dt_bias_is_fp32 = dtb.scalar_type() == at::kFloat;
  }

  const gdn_gating_params gp{
      A_log_ptr,
      dt_bias_ptr,
      g.dim() == 2 ? g.stride(0) : g.stride(1),
      beta.dim() == 2 ? beta.stride(0) : beta.stride(1),
      A_log_is_fp32,
      dt_bias_is_fp32,
      beta_is_raw};

  at::Tensor o;
  if (out.has_value()) {
    o = *out;
    CHECK_INPUT_SHAPE_DTYPE<true>(o, {B, T, Hv, Dv}, query.scalar_type());
  } else {
    o = at::empty({B, T, Hv, Dv}, query.options());
  }
  const int32_t* cu_seqlens_ptr = cu_seqlens.data_ptr<int32_t>();
  const int32_t max_chunks = get_max_seq_chunks<kChunkSize>(cu_seqlens_ptr, num_seqs);
  if (T == 0 || num_seqs == 0 || max_chunks == 0) {
    return o;
  }

  const int64_t num_threads = at::get_num_threads();
  const int64_t num_tasks = num_seqs * Hv;
  const int64_t fused_max_per_thread = div_up(num_tasks, num_threads);
  // Path A1 (Fully Fused, with Dv-split NV=2/4 when num_tasks*NV <= num_threads):
  // 0 MB global temp, 1 OpenMP region, L1d/L2 resident.
  // Path A2 (Wave-Tiled via cpu::Workspace): fallback only when num_tasks * 4 is still tiny (< 30% of threads).
  const int64_t fused_nv = (num_tasks * 4 <= num_threads) ? 4 : (num_tasks * 2 <= num_threads) ? 2 : 1;
  const int64_t fused_tasks = num_tasks * fused_nv;
  const bool use_fused = (fused_tasks * 10 >= fused_max_per_thread * num_threads * 3) || (max_chunks < 4);

  CPU_DISPATCH_REDUCED_FLOATING_TYPES_EXT(query.scalar_type(), g.scalar_type(), [&] {
    if constexpr (std::is_same_v<scalar_t, at::BFloat16>) {
      if (use_fused) {
        dispatch_chunk_gated_delta_rule_fwd_fused<scalar_t, param_t, kHeadDim>(
            o.data_ptr<scalar_t>(),
            initial_state.data_ptr<float>(),
            initial_state.stride(0),
            initial_state_indices.data_ptr<int32_t>(),
            query.data_ptr<scalar_t>(),
            key.data_ptr<scalar_t>(),
            value.data_ptr<scalar_t>(),
            g.data_ptr<param_t>(),
            beta.data_ptr<scalar_t>(),
            gp,
            cu_seqlens_ptr,
            use_qk_l2norm_in_kernel,
            static_cast<float>(eps),
            H,
            Hv,
            num_seqs,
            query.stride(1),
            query.stride(2),
            key.stride(1),
            key.stride(2),
            value.stride(1),
            value.stride(2),
            o.stride(1),
            o.stride(2));
        return;
      }

      const int64_t h_step = num_threads / std::gcd(num_threads, H);
      const int32_t target_chunks =
          std::max<int32_t>(4, std::min<int32_t>(32, static_cast<int32_t>(512 / std::max<int64_t>(1, Hv))));
      int32_t wave_chunks = target_chunks;
      if (h_step <= 32) {
        wave_chunks =
            std::min<int32_t>(static_cast<int32_t>(div_up<int64_t>(target_chunks, h_step) * h_step), max_chunks);
      }
      std::vector<int32_t> wave_indices;
      std::vector<int32_t> wave_offsets;
      const int64_t first_wave_nt =
          prepare_wave_chunk_indices<kChunkSize>(cu_seqlens_ptr, num_seqs, 0, wave_chunks, wave_indices, wave_offsets);

      cpu::Workspace ws;
      const size_t off_wqg = ws.reserve<scalar_t>(first_wave_nt * Hv * 2 * kChunkSize * kHeadDim);
      const size_t off_u = ws.reserve<scalar_t>(first_wave_nt * Hv * kChunkSize * kHeadDim);
      const size_t off_Aqk = ws.reserve<scalar_t>(first_wave_nt * Hv * kChunkSize * kChunkSize);
      const size_t off_kg_T = ws.reserve<scalar_t>(first_wave_nt * Hv * kHeadDim * kChunkSize);
      const size_t off_g_last_exp = ws.reserve<float>(first_wave_nt * Hv);
      ws.allocate();

      for (int32_t w_start = 0; w_start < max_chunks; w_start += wave_chunks) {
        const int64_t wave_nt = (w_start == 0)
                                    ? first_wave_nt
                                    : prepare_wave_chunk_indices<kChunkSize>(
                                          cu_seqlens_ptr, num_seqs, w_start, wave_chunks, wave_indices, wave_offsets);
        if (wave_nt == 0) {
          continue;
        }

        chunk_gated_delta_rule_fwd_intra_kernel_impl<scalar_t, param_t, kHeadDim, kChunkSize>(
            ws.ptr<scalar_t>(off_wqg),
            ws.ptr<scalar_t>(off_u),
            ws.ptr<scalar_t>(off_Aqk),
            ws.ptr<scalar_t>(off_kg_T),
            ws.ptr<float>(off_g_last_exp),
            query.data_ptr<scalar_t>(),
            key.data_ptr<scalar_t>(),
            value.data_ptr<scalar_t>(),
            g.data_ptr<param_t>(),
            beta.data_ptr<scalar_t>(),
            gp,
            cu_seqlens_ptr,
            wave_indices.data(),
            use_qk_l2norm_in_kernel,
            static_cast<float>(eps),
            H,
            Hv,
            wave_nt,
            query.stride(1),
            query.stride(2),
            key.stride(1),
            key.stride(2),
            value.stride(1),
            value.stride(2));
        dispatch_chunk_fwd_inter_wave<scalar_t, kHeadDim, kChunkSize, false>(
            o.data_ptr<scalar_t>(),
            initial_state.data_ptr<float>(),
            initial_state.stride(0),
            initial_state_indices.data_ptr<int32_t>(),
            ws.ptr<scalar_t>(off_wqg),
            ws.ptr<scalar_t>(off_u),
            ws.ptr<scalar_t>(off_Aqk),
            ws.ptr<scalar_t>(off_kg_T),
            ws.ptr<float>(off_g_last_exp),
            cu_seqlens_ptr,
            wave_offsets.data(),
            w_start,
            wave_chunks,
            nullptr,
            0,
            nullptr,
            Hv,
            num_seqs,
            o.stride(1),
            o.stride(2));
      }
    } else {
      TORCH_CHECK(false, "chunk_gated_delta_rule_cpu: only bfloat16 is supported");
    }
  });

  return o;
}

// [NB]: Support varlen inputs for KDA (Kimi Delta Attention) prefill
//   query: [1, T, H, D] BF16
//   key: [1, T, H, D] BF16
//   value: [1, T, Hv, Dv] BF16
//   g: [1, T, Hv, D] BF16 or FP32 (raw gate when A_log is provided, else activated gate)
//   beta: [1, T, Hv] BF16 or FP32 (raw when beta_is_raw=true, else sigmoid-activated)
//   initial_state: [num_slots, Hv, D, Dv] FP32
//   initial_state_indices: [num_seqs] INT32 (-1 sentinel for padded sequences)
//   cu_seqlens: [num_seqs + 1] INT32
//   track_state (optional): [num_seqs, Hv, D, Dv] FP32
//   track_chunk_idx (optional): [num_seqs] INT32
at::Tensor chunk_kda_cpu(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& g,
    const at::Tensor& beta,
    const std::optional<double>& scale,
    at::Tensor& initial_state,
    const at::Tensor& initial_state_indices,
    const at::Tensor& cu_seqlens,
    bool use_qk_l2norm_in_kernel,
    const std::optional<at::Tensor>& A_log,
    const std::optional<at::Tensor>& dt_bias,
    const std::optional<double>& lower_bound,
    bool beta_is_raw,
    const std::optional<at::Tensor>& track_state,
    const std::optional<at::Tensor>& track_chunk_idx,
    double eps = 1e-6,
    const std::optional<at::Tensor>& out = std::nullopt) {
  const int64_t B = query.size(0);
  const int64_t T = query.size(1);
  const int64_t H = query.size(2);
  const int64_t D = query.size(3);
  const int64_t Hv = value.size(2);
  const int64_t Dv = value.size(3);
  const int64_t num_seqs = cu_seqlens.size(0) - 1;

  TORCH_CHECK(B == 1, __func__, ": expect batch size to be 1");
  TORCH_CHECK(Hv % H == 0, __func__, ": expect num_v_heads multiple of num_heads.");
  TORCH_CHECK(
      D == kHeadDim && Dv == kHeadDim,
      __func__,
      ": expect head_dim == head_dim_v == ",
      kHeadDim,
      ", got ",
      D,
      " / ",
      Dv);
  CHECK_INPUT_SHAPE_DTYPE<true>(query, {B, T, H, D}, at::kBFloat16);
  CHECK_INPUT_SHAPE_DTYPE<true>(key, {B, T, H, D}, at::kBFloat16);
  CHECK_INPUT_SHAPE_DTYPE<true>(value, {B, T, Hv, Dv}, at::kBFloat16);
  CHECK_DIM(4, g);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(g);
  TORCH_CHECK(g.size(0) == B && g.size(1) == T && g.size(2) == Hv && g.size(3) == D, __func__, ": unexpected g shape");
  TORCH_CHECK(
      g.scalar_type() == at::kBFloat16 || g.scalar_type() == at::kFloat,
      __func__,
      ": expect g dtype to be bfloat16 or float32");
  CHECK_DIM(3, beta);
  TORCH_CHECK(beta.size(0) == B && beta.size(1) == T && beta.size(2) == Hv, __func__, ": unexpected beta shape");
  TORCH_CHECK(
      beta.scalar_type() == at::kBFloat16 || beta.scalar_type() == at::kFloat,
      __func__,
      ": expect beta dtype to be bfloat16 or float32");
  CHECK_INPUT_SHAPE_DTYPE<false>(cu_seqlens, {num_seqs + 1}, at::kInt);
  CHECK_INPUT_SHAPE_DTYPE<false>(initial_state_indices, {num_seqs}, at::kInt);
  CHECK_DIM(4, initial_state);
  CHECK_EQ(initial_state.scalar_type(), at::kFloat);
  CHECK_EQ(initial_state.size(1), Hv);
  CHECK_EQ(initial_state.size(2), D);
  CHECK_EQ(initial_state.size(3), Dv);

  at::Tensor o;
  if (out.has_value()) {
    o = *out;
    CHECK_INPUT_SHAPE_DTYPE<true>(o, {B, T, Hv, Dv}, query.scalar_type());
  } else {
    o = at::empty({B, T, Hv, Dv}, query.options());
  }
  if (T == 0 || num_seqs == 0) {
    return o;
  }

  const int32_t* cu_seqlens_ptr = cu_seqlens.data_ptr<int32_t>();
  const int64_t active_tokens = cu_seqlens_ptr[num_seqs];
  CHECK_EQ(cu_seqlens_ptr[0], 0);
  TORCH_CHECK(active_tokens >= 0 && active_tokens <= T, __func__, ": cu_seqlens[-1] out of bounds");

  const int32_t max_chunks = get_max_seq_chunks<kChunkSize>(cu_seqlens_ptr, num_seqs);
  if (max_chunks == 0) {
    o.zero_();
    return o;
  }

  const float* A_log_ptr = nullptr;
  if (A_log.has_value()) {
    const auto& al = *A_log;
    CHECK_INPUT(al);
    CHECK_EQ(al.scalar_type(), at::kFloat);
    CHECK_EQ(al.numel(), Hv);
    A_log_ptr = al.data_ptr<float>();
  }

  const float* dt_bias_ptr = nullptr;
  if (dt_bias.has_value()) {
    const auto& dtb = *dt_bias;
    CHECK_INPUT(dtb);
    CHECK_EQ(dtb.scalar_type(), at::kFloat);
    CHECK_EQ(dtb.numel(), Hv * D);
    dt_bias_ptr = dtb.data_ptr<float>();
  }

  float* track_state_ptr = nullptr;
  int64_t track_slot_stride = 0;
  const int32_t* track_chunk_idx_ptr = nullptr;
  TORCH_CHECK(
      track_state.has_value() == track_chunk_idx.has_value(),
      __func__,
      ": track_state and track_chunk_idx must be passed together");
  if (track_state.has_value()) {
    const auto& ts = *track_state;
    const auto& tc = *track_chunk_idx;
    CHECK_DIM(4, ts);
    CHECK_EQ(ts.scalar_type(), at::kFloat);
    CHECK_GE(ts.size(0), num_seqs);
    CHECK_EQ(ts.size(1), Hv);
    CHECK_EQ(ts.size(2), D);
    CHECK_EQ(ts.size(3), Dv);
    CHECK_INPUT_SHAPE_DTYPE<false>(tc, {num_seqs}, at::kInt);
    track_state_ptr = ts.data_ptr<float>();
    track_slot_stride = ts.stride(0);
    track_chunk_idx_ptr = tc.data_ptr<int32_t>();
  }

  const bool has_lower_bound = lower_bound.has_value();
  const float lower_bound_val = has_lower_bound ? static_cast<float>(*lower_bound) : 0.0f;
  const float scale_val = scale.has_value() ? static_cast<float>(*scale) : (1.0f / std::sqrt(static_cast<float>(D)));
  const bool beta_is_fp32 = beta.scalar_type() == at::kFloat;

  const int64_t num_threads = at::get_num_threads();
  const int64_t num_tasks = num_seqs * Hv;
  const int64_t fused_max_per_thread = div_up(num_tasks, num_threads);
  // Path A1 (Fully Fused): 0 MB global temp memory; ideal when [num_seqs * Hv] achieves >= 90% load balance
  // across threads (e.g. H=64 on 32/64 threads, or batched prefill), or for very short sequences (max_chunks < 4).
  // Path A2 + B (Wave-Tiled via cpu::Workspace + Dv-Split): L3-resident 2 MB hugepage reuse, saturates all threads
  // on intra without duplicating KDA intra work, and splits inter along Dv when num_tasks < num_threads.
  const bool use_fused = (num_tasks * 10 >= fused_max_per_thread * num_threads * 9) ||
                         (max_chunks < 4 && num_tasks * 4 >= num_threads * 3);

  CPU_DISPATCH_REDUCED_FLOATING_TYPES_EXT(query.scalar_type(), g.scalar_type(), [&] {
    if constexpr (std::is_same_v<scalar_t, at::BFloat16>) {
      const kda_params<scalar_t, param_t> p{
          query.data_ptr<scalar_t>(),
          key.data_ptr<scalar_t>(),
          value.data_ptr<scalar_t>(),
          g.data_ptr<param_t>(),
          beta.data_ptr(),
          A_log_ptr,
          dt_bias_ptr,
          cu_seqlens_ptr,
          H,
          Hv,
          query.stride(1),
          query.stride(2),
          key.stride(1),
          key.stride(2),
          value.stride(1),
          value.stride(2),
          g.stride(1),
          g.stride(2),
          beta.stride(1),
          beta.stride(2),
          lower_bound_val,
          scale_val,
          static_cast<float>(eps),
          beta_is_fp32,
          beta_is_raw,
          has_lower_bound,
          use_qk_l2norm_in_kernel};

      if (use_fused) {
        chunk_kda_fwd_fused_kernel_impl<scalar_t, param_t, kHeadDim, kChunkSize>(
            o.data_ptr<scalar_t>(),
            initial_state.data_ptr<float>(),
            initial_state.stride(0),
            initial_state_indices.data_ptr<int32_t>(),
            p,
            track_state_ptr,
            track_slot_stride,
            track_chunk_idx_ptr,
            num_seqs,
            o.stride(1),
            o.stride(2));
      } else {
        const int64_t h_step = num_threads / std::gcd(num_threads, Hv);
        const int32_t target_chunks =
            std::max<int32_t>(4, std::min<int32_t>(32, static_cast<int32_t>(512 / std::max<int64_t>(1, Hv))));
        int32_t wave_chunks = target_chunks;
        if (h_step <= 32) {
          wave_chunks =
              std::min<int32_t>(static_cast<int32_t>(div_up<int64_t>(target_chunks, h_step) * h_step), max_chunks);
        }
        std::vector<int32_t> wave_indices;
        std::vector<int32_t> wave_offsets;
        const int64_t first_wave_nt = prepare_wave_chunk_indices<kChunkSize>(
            cu_seqlens_ptr, num_seqs, 0, wave_chunks, wave_indices, wave_offsets);

        cpu::Workspace ws;
        const size_t off_wqg = ws.reserve<scalar_t>(first_wave_nt * Hv * 2 * kChunkSize * kHeadDim);
        const size_t off_u = ws.reserve<scalar_t>(first_wave_nt * Hv * kChunkSize * kHeadDim);
        const size_t off_Aqk = ws.reserve<scalar_t>(first_wave_nt * Hv * kChunkSize * kChunkSize);
        const size_t off_kg_T = ws.reserve<scalar_t>(first_wave_nt * Hv * kHeadDim * kChunkSize);
        const size_t off_g_last_exp = ws.reserve<float>(first_wave_nt * Hv * kHeadDim);
        ws.allocate();

        for (int32_t w_start = 0; w_start < max_chunks; w_start += wave_chunks) {
          const int64_t wave_nt = (w_start == 0)
                                      ? first_wave_nt
                                      : prepare_wave_chunk_indices<kChunkSize>(
                                            cu_seqlens_ptr, num_seqs, w_start, wave_chunks, wave_indices, wave_offsets);
          if (wave_nt == 0) {
            continue;
          }
          chunk_kda_fwd_intra_kernel_impl<scalar_t, param_t, kHeadDim, kChunkSize>(
              ws.ptr<scalar_t>(off_wqg),
              ws.ptr<scalar_t>(off_u),
              ws.ptr<scalar_t>(off_Aqk),
              ws.ptr<scalar_t>(off_kg_T),
              ws.ptr<float>(off_g_last_exp),
              p,
              wave_indices.data(),
              wave_nt);
          dispatch_chunk_fwd_inter_wave<scalar_t, kHeadDim, kChunkSize, true>(
              o.data_ptr<scalar_t>(),
              initial_state.data_ptr<float>(),
              initial_state.stride(0),
              initial_state_indices.data_ptr<int32_t>(),
              ws.ptr<scalar_t>(off_wqg),
              ws.ptr<scalar_t>(off_u),
              ws.ptr<scalar_t>(off_Aqk),
              ws.ptr<scalar_t>(off_kg_T),
              ws.ptr<float>(off_g_last_exp),
              cu_seqlens_ptr,
              wave_offsets.data(),
              w_start,
              wave_chunks,
              track_state_ptr,
              track_slot_stride,
              track_chunk_idx_ptr,
              Hv,
              num_seqs,
              o.stride(1),
              o.stride(2));
        }
      }
    } else {
      TORCH_CHECK(false, "chunk_kda_cpu: only bfloat16 is supported");
    }
  });

  if (active_tokens < T) {
    o.narrow(1, active_tokens, T - active_tokens).zero_();
  }

  return o;
}

// A_log: [Hv] (or [1, 1, Hv, 1] for KDA)
// dt_bias: [Hv] (GDN) or [Hv, D] / [Hv * D] (KDA)
// query: [B, T, H, D] (one of B, T is 1; total_tokens = B * T)
// key: [B, T, H, D]
// value: [B, T, Hv, Dv]
// a: [total_tokens, Hv] (GDN) or [total_tokens, Hv, D] / [total_tokens, Hv * D] (KDA)
// b: [total_tokens, Hv] (or [1, total_tokens, Hv])
// initial_state_source: [num_slots, Hv, D, Dv] FP32
// initial_state_indices: [num_seqs] INT32
// cu_seqlens: [num_seqs + 1] INT32
// intermediate_states_buffer (optional): [num_scratch_slots, cache_steps, Hv, D, Dv] FP32
// intermediate_state_indices (optional): [num_seqs] INT32
// retrieve_parent_token (optional): [num_seqs, cache_steps] INT32 or INT64
at::Tensor fused_sigmoid_gating_delta_rule_update_cpu(
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& a,
    const at::Tensor& b,
    at::Tensor& initial_state_source,
    const at::Tensor& initial_state_indices,
    const at::Tensor& cu_seqlens,
    bool use_qk_l2norm_in_kernel,
    double softplus_beta,
    double softplus_threshold,
    bool is_kda,
    std::optional<double> lower_bound,
    bool disable_state_update,
    const std::optional<at::Tensor>& intermediate_states_buffer,
    const std::optional<at::Tensor>& intermediate_state_indices,
    std::optional<int64_t> cache_steps,
    const std::optional<at::Tensor>& retrieve_parent_token,
    bool cache_ring,
    const std::optional<at::Tensor>& replayssm_rawv,
    const std::optional<at::Tensor>& replayssm_rawk,
    const std::optional<at::Tensor>& replayssm_g,
    const std::optional<at::Tensor>& replayssm_beta,
    const std::optional<at::Tensor>& ring_indices) {
  TORCH_CHECK(
      !cache_ring && !replayssm_rawv.has_value() && !replayssm_rawk.has_value() && !replayssm_g.has_value() &&
          !replayssm_beta.has_value() && !ring_indices.has_value(),
      "ReplaySSM cache_ring is not supported on CPU");
  CHECK_DIM(4, q);
  CHECK_DIM(4, v);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(q);
  const int64_t B = q.size(0);
  const int64_t T = q.size(1);
  const int64_t H = q.size(2);
  const int64_t D = q.size(3);
  const int64_t Hv = v.size(2);
  const int64_t Dv = v.size(3);
  const int64_t num_seqs = cu_seqlens.size(0) - 1;
  const int64_t total_tokens = B * T;
  TORCH_CHECK(B == 1 || T == 1, __func__, ": expect packed tokens on one axis (B == 1 or T == 1)");
  TORCH_CHECK(
      D == kHeadDim && Dv == kHeadDim,
      __func__,
      ": expect head_dim == head_dim_v == ",
      kHeadDim,
      ", got ",
      D,
      " / ",
      Dv);
  CHECK_EQ(q.scalar_type(), at::kBFloat16);
  CHECK_INPUT_SHAPE_DTYPE<true>(k, {B, T, H, D}, at::kBFloat16);
  CHECK_INPUT_SHAPE_DTYPE<true>(v, {B, T, Hv, Dv}, at::kBFloat16);
  CHECK_DIM(1, initial_state_indices);
  CHECK_EQ(initial_state_indices.scalar_type(), at::kInt);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(initial_state_indices);
  CHECK_GE(initial_state_indices.size(0), num_seqs);
  CHECK_INPUT_SHAPE_DTYPE<true>(cu_seqlens, {num_seqs + 1}, at::kInt);
  CHECK_INPUT_SHAPE_DTYPE<true>(initial_state_source, {initial_state_source.size(0), Hv, D, Dv}, at::kFloat);
  CHECK_EQ(Hv % H, 0);
  CHECK_INPUT(A_log);
  CHECK_INPUT(dt_bias);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(a);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(b);
  CHECK_EQ(A_log.numel(), Hv);
  TORCH_CHECK(
      A_log.scalar_type() == at::kFloat || A_log.scalar_type() == at::kBFloat16,
      __func__,
      ": expect A_log dtype to be float32 or bfloat16");
  CHECK_EQ(a.numel(), total_tokens * Hv * (is_kda ? D : 1));
  CHECK_EQ(b.numel(), total_tokens * Hv);
  CHECK_EQ(dt_bias.numel(), Hv * (is_kda ? D : 1));
  CHECK_EQ(a.scalar_type(), at::kBFloat16);
  CHECK_EQ(b.scalar_type(), at::kBFloat16);
  TORCH_CHECK(
      dt_bias.scalar_type() == at::kFloat || dt_bias.scalar_type() == at::kBFloat16,
      __func__,
      ": expect dt_bias dtype to be float32 or bfloat16");
  const bool dt_bias_is_fp32 = dt_bias.scalar_type() == at::kFloat;

  const int32_t* cu_seqlens_ptr = cu_seqlens.data_ptr<int32_t>();
  const int64_t active_tokens = num_seqs > 0 ? cu_seqlens_ptr[num_seqs] : 0;
  CHECK_EQ(cu_seqlens_ptr[0], 0);
  TORCH_CHECK(active_tokens >= 0 && active_tokens <= total_tokens, "cu_seqlens[-1] out of bounds");

  float* intermediate_ptr = nullptr;
  int64_t intermediate_slot_stride = 0;
  int64_t intermediate_step_stride = 0;
  const int32_t* intermediate_indices_ptr = nullptr;
  int64_t active_cache_steps = 0;
  if (intermediate_states_buffer.has_value()) {
    TORCH_CHECK(
        intermediate_state_indices.has_value() && cache_steps.has_value(),
        "intermediate state verification requires indices and cache_steps");
    const auto& buffer = *intermediate_states_buffer;
    const auto& buffer_indices = *intermediate_state_indices;
    active_cache_steps = *cache_steps;
    CHECK_DIM(5, buffer);
    CHECK_EQ(buffer.scalar_type(), at::kFloat);
    TORCH_CHECK(buffer.size(1) >= active_cache_steps, "intermediate state buffer is smaller than cache_steps");
    CHECK_EQ(buffer.size(2), Hv);
    CHECK_EQ(buffer.size(3), D);
    CHECK_EQ(buffer.size(4), Dv);
    CHECK_DIM(1, buffer_indices);
    CHECK_EQ(buffer_indices.scalar_type(), at::kInt);
    CHECK_LAST_DIM_CONTIGUOUS_INPUT(buffer_indices);
    CHECK_GE(buffer_indices.size(0), num_seqs);
    intermediate_ptr = buffer.data_ptr<float>();
    intermediate_slot_stride = buffer.stride(0);
    intermediate_step_stride = buffer.stride(1);
    intermediate_indices_ptr = buffer_indices.data_ptr<int32_t>();
  } else if (retrieve_parent_token.has_value()) {
    TORCH_CHECK(false, "retrieve_parent_token requires intermediate_states_buffer");
  }

  const int32_t* retrieve_parent_ptr = nullptr;
  int64_t retrieve_stride = 0;
  // Outlives the kernel call: the conv verify kernel fills the table in the
  // dtype of the draft tree links, so an int64 one is converted here
  at::Tensor parents;
  if (retrieve_parent_token.has_value()) {
    const auto& rpt = *retrieve_parent_token;
    const auto rpt_type = rpt.scalar_type();
    TORCH_CHECK(
        rpt_type == at::kInt || rpt_type == at::kLong, "retrieve_parent_token must be int32 or int64, got ", rpt_type);
    CHECK_DIM(2, rpt);
    CHECK_EQ(rpt.size(0), num_seqs);
    TORCH_CHECK(rpt.size(1) >= active_cache_steps, "retrieve_parent_token dim 1 is smaller than cache_steps");
    CHECK_INPUT_SHAPE_DTYPE<true>(rpt, {num_seqs, rpt.size(1)}, rpt_type);
    parents = rpt_type == at::kLong ? rpt.to(at::kInt) : rpt;
    retrieve_parent_ptr = parents.data_ptr<int32_t>();
    retrieve_stride = parents.stride(0);
  }

  const int64_t q_strideT = B == 1 ? q.stride(1) : q.stride(0);
  const int64_t k_strideT = B == 1 ? k.stride(1) : k.stride(0);
  const int64_t v_strideT = B == 1 ? v.stride(1) : v.stride(0);
  int64_t a_strideT = 0;
  int64_t a_strideH = D;
  if (is_kda) {
    if (a.dim() == 2) {
      a_strideT = a.stride(0);
    } else if (a.dim() == 3) {
      if (a.size(2) == D) {
        a_strideT = a.stride(0);
        a_strideH = a.stride(1);
      } else {
        a_strideT = B == 1 ? a.stride(1) : a.stride(0);
      }
    } else {
      CHECK_DIM(4, a);
      a_strideT = B == 1 ? a.stride(1) : a.stride(0);
      a_strideH = a.stride(2);
    }
  } else {
    TORCH_CHECK(a.dim() == 2 || a.dim() == 3, __func__, ": expect 2D or 3D a tensor");
    a_strideT = a.dim() == 2 ? a.stride(0) : (B == 1 ? a.stride(1) : a.stride(0));
  }
  TORCH_CHECK(b.dim() == 2 || b.dim() == 3, __func__, ": expect 2D or 3D b tensor");
  const int64_t b_strideT = b.dim() == 2 ? b.stride(0) : (B == 1 ? b.stride(1) : b.stride(0));

  // KDA matches Triton's [1, total_tokens, Hv, Dv] layout; GDN keeps [T, B, Hv, Dv] for legacy callers.
  at::Tensor core_attn_out = is_kda ? at::empty({B, T, Hv, Dv}, q.options()) : at::empty({T, B, Hv, Dv}, q.options());

  const bool has_lower_bound = lower_bound.has_value();
  const float lower_bound_val = has_lower_bound ? static_cast<float>(*lower_bound) : 0.0f;
  const int64_t nv = select_dv_split(num_seqs * Hv, at::get_num_threads());

#define LAUNCH_DELTA_RULE_UPDATE_KERNEL(BV)                                          \
  fused_sigmoid_gating_delta_rule_update_kernel_impl<scalar_t, param_t, IS_KDA, BV>( \
      q.data_ptr<scalar_t>(),                                                        \
      k.data_ptr<scalar_t>(),                                                        \
      v.data_ptr<scalar_t>(),                                                        \
      A_log.data_ptr<param_t>(),                                                     \
      a.data_ptr<scalar_t>(),                                                        \
      dt_bias.data_ptr(),                                                            \
      dt_bias_is_fp32,                                                               \
      b.data_ptr<scalar_t>(),                                                        \
      initial_state_indices.data_ptr<int32_t>(),                                     \
      cu_seqlens_ptr,                                                                \
      initial_state_source.data_ptr<float>(),                                        \
      core_attn_out.data_ptr<scalar_t>(),                                            \
      num_seqs,                                                                      \
      total_tokens,                                                                  \
      active_tokens,                                                                 \
      H,                                                                             \
      Hv,                                                                            \
      q_strideT,                                                                     \
      q.stride(2),                                                                   \
      k_strideT,                                                                     \
      k.stride(2),                                                                   \
      v_strideT,                                                                     \
      v.stride(2),                                                                   \
      a_strideT,                                                                     \
      a_strideH,                                                                     \
      b_strideT,                                                                     \
      initial_state_source.stride(0),                                                \
      use_qk_l2norm_in_kernel,                                                       \
      softplus_threshold,                                                            \
      has_lower_bound,                                                               \
      lower_bound_val,                                                               \
      disable_state_update,                                                          \
      intermediate_ptr,                                                              \
      intermediate_slot_stride,                                                      \
      intermediate_step_stride,                                                      \
      intermediate_indices_ptr,                                                      \
      retrieve_parent_ptr,                                                           \
      retrieve_stride,                                                               \
      active_cache_steps)

  AT_DISPATCH_BOOL(is_kda, IS_KDA, [&] {
    CPU_DISPATCH_REDUCED_FLOATING_TYPES_EXT(q.scalar_type(), A_log.scalar_type(), [&] {
      if constexpr (std::is_same_v<scalar_t, at::BFloat16>) {
        switch (nv) {
          case 4:
            LAUNCH_DELTA_RULE_UPDATE_KERNEL(32);
            break;
          case 2:
            LAUNCH_DELTA_RULE_UPDATE_KERNEL(64);
            break;
          default:
            LAUNCH_DELTA_RULE_UPDATE_KERNEL(128);
            break;
        }
      } else {
        TORCH_CHECK(false, "fused_sigmoid_gating_delta_rule_update_cpu: only bfloat16 is supported");
      }
    });
  });

#undef LAUNCH_DELTA_RULE_UPDATE_KERNEL

  return core_attn_out;
}

// A_log: [num_v_heads]
// a: [batch, num_v_heads]
// b: [batch, num_v_heads]
// dt_bias: [num_v_heads]
// -A_log.float().exp() * F.softplus(a.float() + dt_bias)
std::tuple<at::Tensor, at::Tensor>
fused_gdn_gating_cpu(const at::Tensor& A_log, const at::Tensor& a, const at::Tensor& b, const at::Tensor& dt_bias) {
  CHECK_DIM(1, A_log);
  CHECK_DIM(2, a);
  CHECK_DIM(2, b);
  CHECK_DIM(1, dt_bias);
  CHECK_INPUT(A_log);
  CHECK_INPUT(a);
  CHECK_INPUT(b);
  CHECK_INPUT(dt_bias);
  CHECK_EQ(a.scalar_type(), at::kBFloat16);
  CHECK_EQ(b.scalar_type(), at::kBFloat16);
  CHECK_EQ(dt_bias.scalar_type(), at::kBFloat16);
  CHECK_EQ(A_log.size(0), a.size(1));
  CHECK_EQ(A_log.size(0), dt_bias.size(0));
  int batch = a.size(0);
  int num_heads = a.size(1);
  CHECK_EQ(b.size(0), batch);
  CHECK_EQ(b.size(1), num_heads);
  at::Tensor out = at::empty({1, batch, num_heads}, a.options().dtype(at::kFloat));
  at::Tensor beta = at::empty({1, batch, num_heads}, b.options());
  CPU_DISPATCH_REDUCED_FLOATING_TYPES_EXT(a.scalar_type(), A_log.scalar_type(), [&] {
    if constexpr (std::is_same_v<scalar_t, at::BFloat16>) {
      fused_gdn_gating_kernel_impl<scalar_t, param_t>(
          A_log.data_ptr<param_t>(),
          a.data_ptr<scalar_t>(),
          b.data_ptr<scalar_t>(),
          dt_bias.data_ptr<scalar_t>(),
          out.data_ptr<float>(),
          beta.data_ptr<scalar_t>(),
          batch,
          num_heads);
    } else {
      TORCH_CHECK(false, "fused_gdn_gating_cpu: only bfloat16 is supported");
    }
  });
  return std::make_tuple(out, beta);
}

#else

at::Tensor chunk_gated_delta_rule_cpu(
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    bool,
    const at::Tensor&,
    bool,
    bool,
    const at::Tensor&,
    double,
    const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&,
    bool) {
  TORCH_CHECK(false, "chunk_gated_delta_rule_cpu: requires CPU_CAPABILITY_AVX512!");
}

at::Tensor chunk_kda_cpu(
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const std::optional<double>&,
    at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    bool,
    const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&,
    const std::optional<double>&,
    bool,
    const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&,
    double,
    const std::optional<at::Tensor>&) {
  TORCH_CHECK(false, "chunk_kda_cpu: requires CPU_CAPABILITY_AVX512!");
}

at::Tensor fused_sigmoid_gating_delta_rule_update_cpu(
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    bool,
    double,
    double,
    bool,
    std::optional<double>,
    bool,
    const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&,
    std::optional<int64_t>,
    const std::optional<at::Tensor>&,
    bool,
    const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&) {
  TORCH_CHECK(false, "fused_sigmoid_gating_delta_rule_update_cpu: requires CPU_CAPABILITY_AVX512!");
}

std::tuple<at::Tensor, at::Tensor>
fused_gdn_gating_cpu(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&) {
  TORCH_CHECK(false, "fused_gdn_gating_cpu: requires CPU_CAPABILITY_AVX512!");
}

#endif
