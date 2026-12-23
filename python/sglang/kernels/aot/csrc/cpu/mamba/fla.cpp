#include <numeric>

#include "common.h"
#include "gemm.h"
#include "vec.h"
#include "vec_pack.h"

namespace {

// [NOTE] GDN / KDA Prefill Optimizations on AMX CPU
//   * Wave-tiling & fusion:
//     - GDN: wave-tiled intra+inter (fuse wave-local l2norm into intra) keeping wave buffers <= ~16 MB (L3-resident,
//       below 32 MB glibc mmap threshold); inter splits along Dv when num_seqs * Hv < num_threads.
//     - KDA: fully fused intra+inter in per-thread L1d/L2 stack buffers (0 MB global temp) when [num_seqs * Hv]
//       achieves >= 90% thread load balance; otherwise wave-tiled (<= 23.7 MB) with Dv-split inter.
//   * Intra-chunk:
//     - GDN: parallel on [NT, H] (reuse key @ key^T across Hv/H); fuse kkt_solve + recompute_w_u without
//       materializing A; compile-time lower-triangular masking in decay_mask and solve_tril.
//     - KDA: BC=16 sub-chunked Aqk/Akk via AMX BRGEMM (fusing off-diag + diag into 4 BRGEMMs/chunk when block
//       gate span <= 76) with B_f32 exp(G) recurrence across sub-chunks; FP32 forward-substitution solve_tril;
//       fuse qg/k_beta_g/v_beta directly into VNNI2 layout; reuse exp(G) in kg_T when min(g_last) >= -76.
//   * Inter-chunk (unified GDN / KDA):
//     - Fuse state decay into VNNI2 pack_vnni2, fuse v2' = u - w @ S directly into VNNI2 v_packed, and fuse
//       [w; qg] @ S into a single AMX BRGEMM when w and qg are contiguous (KDA fused path).
//     - Update FP32 state in-place with AMX BF16 BRGEMM: C(FP32) += A(BF16) * B(BF16).

// * convert to vnni format, expect contiguous input and output
//     from [K/2, 2, N] FP32 to [K/2, N, 2] BF16
// * update src: GDN multiplies all rows by g_decay[0] (exp(g_last)); KDA multiplies row k by g_decay[k]
template <typename scalar_t, int K, int N, bool IS_KDA = false>
void pack_vnni2(
    scalar_t* __restrict__ dst, float* __restrict__ src, const float* __restrict__ g_decay, int ld_src, int ld_dst) {
  static_assert(K % 32 == 0);
  static_assert(N % 32 == 0);

  const float scalar_scale = IS_KDA ? 1.0f : g_decay[0];
#if defined(CPU_CAPABILITY_AVX512)
  constexpr int KB = K / 2;
  constexpr int NB = N / 32;

  __m512i s0, s1, d0, d1;
  __m512 vd_scalar = _mm512_set1_ps(scalar_scale);

  const auto trans = [&](auto i) {
    constexpr int kb = i / NB;
    constexpr int nb = i % NB;

    // [K/2, 2, N/32, 32] -> [K/2, N/32, 32, 2]
    constexpr int k0 = kb * 2 + 0;
    constexpr int k1 = kb * 2 + 1;
    __m512 vd0 = IS_KDA ? _mm512_set1_ps(g_decay[k0]) : vd_scalar;
    __m512 vd1 = IS_KDA ? _mm512_set1_ps(g_decay[k1]) : vd_scalar;

    __m512 v00 = _mm512_loadu_ps(src + k0 * ld_src + nb * 32);
    __m512 v01 = _mm512_loadu_ps(src + k0 * ld_src + nb * 32 + 16);
    __m512 v10 = _mm512_loadu_ps(src + k1 * ld_src + nb * 32);
    __m512 v11 = _mm512_loadu_ps(src + k1 * ld_src + nb * 32 + 16);
    s0 = (__m512i)_mm512_cvtne2ps_pbh(v01, v00);
    s1 = (__m512i)_mm512_cvtne2ps_pbh(v11, v10);

    std::tie(d0, d1) = transpose_2x32_16bit(s0, s1);
    _mm512_storeu_si512(dst + kb * ld_dst * 2 + nb * 32 * 2, d0);
    _mm512_storeu_si512(dst + kb * ld_dst * 2 + nb * 32 * 2 + 32, d1);

    // update src in-place
    _mm512_storeu_ps(src + k0 * ld_src + nb * 32, _mm512_mul_ps(v00, vd0));
    _mm512_storeu_ps(src + k0 * ld_src + nb * 32 + 16, _mm512_mul_ps(v01, vd0));
    _mm512_storeu_ps(src + k1 * ld_src + nb * 32, _mm512_mul_ps(v10, vd1));
    _mm512_storeu_ps(src + k1 * ld_src + nb * 32 + 16, _mm512_mul_ps(v11, vd1));
  };
  Unroll<KB * NB>{}(trans);
#else
  // [K/2, 2, N] -> [K/2, N, 2]
  for (int k = 0; k < K; k += 2) {
    const float d0 = IS_KDA ? g_decay[k + 0] : scalar_scale;
    const float d1 = IS_KDA ? g_decay[k + 1] : scalar_scale;
    for (int n = 0; n < N; ++n) {
      const float v0 = src[(k + 0) * ld_src + n];
      const float v1 = src[(k + 1) * ld_src + n];
      dst[(k >> 1) * ld_dst * 2 + n * 2 + 0] = static_cast<scalar_t>(v0);
      dst[(k >> 1) * ld_dst * 2 + n * 2 + 1] = static_cast<scalar_t>(v1);
      src[(k + 0) * ld_src + n] = v0 * d0;
      src[(k + 1) * ld_src + n] = v1 * d1;
    }
  }
#endif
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
struct l2norm_kernel {
  static inline void
  apply(scalar_t* __restrict__ out, const scalar_t* __restrict__ input, float eps, float scale = 1.f / std::sqrt(D)) {
    TORCH_CHECK(false, "l2norm_kernel: scalar path not implemented!");
  }
};

#if defined(CPU_CAPABILITY_AVX512)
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
#endif

template <typename scalar_t, int CHUNK_SIZE, int BLOCK_H>
struct cumsum_kernel {
  static inline void apply(
      scalar_t* __restrict__ out,
      const scalar_t* __restrict__ input,
      int mb_size,
      int hb_size,
      int ld_src,
      int ld_dst) {
    TORCH_CHECK(false, "cumsum_kernel: scalar path not implemented!");
  }
};

#if defined(CPU_CAPABILITY_AVX512)
template <int CHUNK_SIZE, int BLOCK_H>
struct cumsum_kernel<float, CHUNK_SIZE, BLOCK_H> {
  static inline void
  apply(float* __restrict__ out, const float* __restrict__ input, int mb_size, int hb_size, int ld_src, int ld_dst) {
    // vector length of fp32 for avx512
    static_assert(BLOCK_H == 16);
    TORCH_CHECK(hb_size > 0 && hb_size <= BLOCK_H);
    const __mmask16 vmask = static_cast<__mmask16>((1u << hb_size) - 1u);

    __m512i va[16];
    __m512 vsum = _mm512_set1_ps(0.f);

    for (int i = 0; i < CHUNK_SIZE; i += 16) {
      // load input data
      Unroll<16>{}([&](auto j) {
        __m512 v;
        if (i + j < mb_size) {
          v = _mm512_maskz_loadu_ps(vmask, input + (i + j) * ld_src);
        } else {
          v = _mm512_setzero_ps();
        }
        vsum = _mm512_add_ps(vsum, v);
        va[j] = _mm512_castps_si512(vsum);
      });
      // transpose
      transpose_16x16_32bit(va);
      // store output data
      Unroll<16>{}([&](auto j) {
        if (j < hb_size) {
          _mm512_storeu_si512(out + j * ld_dst + i, va[j]);
        }
      });
    }
  }
};
#endif

template <typename scalar_t, int CHUNK_SIZE>
struct decay_mask_kernel {
  static inline void apply(scalar_t* __restrict__ out, const scalar_t* __restrict__ input) {
    TORCH_CHECK(false, "decay_mask_kernel: scalar path not implemented!");
  }
};

#if defined(CPU_CAPABILITY_AVX512)
template <int CHUNK_SIZE>
struct decay_mask_kernel<float, CHUNK_SIZE> {
  static inline void apply(float* __restrict__ out, const float* __restrict__ input) {
    static_assert(CHUNK_SIZE % 16 == 0);

    constexpr int ROWS = CHUNK_SIZE;
    constexpr int COLS = CHUNK_SIZE / 16;

    __m512 va;
    __m512 vb[COLS];

    // step 1: load g[j]
    auto loadb = [&](auto i) { vb[i] = _mm512_loadu_ps(input + i * 16); };
    Unroll<COLS>{}(loadb);

    // step2: exp(g[i] - g[j])
    auto compute = [&](auto i) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;

      if constexpr (col == 0) {
        va = _mm512_set1_ps(input[row]);
      }

      // mask vb[col] (already loaded in step 1) for the lower-triangular region
      constexpr int len = std::max(0, std::min(row + 1 - col * 16, 16));

      __m512 vc;
      if constexpr (len == 16) {
        vc = _mm512_fexp_u20_ps(va - vb[col]);
      } else if constexpr (len == 0) {
        vc = _mm512_setzero_ps();
      } else {
        vc = _mm512_fexp_u20_ps(va - vb[col]);
        // do mask for vc
        constexpr __mmask16 vmask = (1 << len) - 1;
        vc = _mm512_mask_blend_ps(vmask, _mm512_setzero_ps(), vc);
      }
      _mm512_storeu_ps(out + row * CHUNK_SIZE + col * 16, vc);
    };
    Unroll<ROWS * COLS>{}(compute);
  }
};
#endif

template <typename scalar_t, int CHUNK_SIZE, bool has_beta>
struct apply_mask_kernel {
  static inline void apply(
      scalar_t* __restrict__ attn2,
      const float* __restrict__ attn,
      const scalar_t* __restrict__ beta,
      const float* __restrict__ d,
      int size,
      int b_stride = 0) {
    TORCH_CHECK(false, "apply_mask_kernel: scalar path not implemented!");
  }
};

#if defined(CPU_CAPABILITY_AVX512)
template <int CHUNK_SIZE, bool has_beta>
struct apply_mask_kernel<at::BFloat16, CHUNK_SIZE, has_beta> {
  static inline void apply(
      at::BFloat16* __restrict__ attn2,
      const float* __restrict__ attn,
      const at::BFloat16* __restrict__ beta,
      const float* __restrict__ d,
      int size,
      int b_stride = 0) {
    static_assert(CHUNK_SIZE % 16 == 0);

    constexpr int ROWS = CHUNK_SIZE;
    constexpr int COLS = CHUNK_SIZE / 16;

    __m512 vbeta;

    // has_beta: attn2 = -attn * beta * d  (strict lower)
    // !has_beta: attn2 = attn * d         (lower incl. diagonal)
    auto compute = [&](auto i) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;

      constexpr int len =
          has_beta ? std::max(0, std::min(row - col * 16, 16)) : std::max(0, std::min(row + 1 - col * 16, 16));
      if (row < size) {
        if constexpr (has_beta) {
          if constexpr (col == 0) {
            vbeta = _mm512_set1_ps(-static_cast<float>(beta[row * b_stride]));
          }
        }

        __m512 vc;
        if constexpr (len == 0) {
          vc = _mm512_setzero_ps();
        } else {
          constexpr __mmask16 vmask = (1 << len) - 1;
          __m512 va = _mm512_maskz_loadu_ps(vmask, attn + row * CHUNK_SIZE + col * 16);
          __m512 vd = _mm512_maskz_loadu_ps(vmask, d + row * CHUNK_SIZE + col * 16);
          if constexpr (has_beta) {
            vc = _mm512_mul_ps(_mm512_mul_ps(va, vbeta), vd);
          } else {
            vc = _mm512_mul_ps(va, vd);
          }
        }
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(attn2 + row * CHUNK_SIZE + col * 16), (__m256i)(_mm512_cvtneps_pbh(vc)));
      }
    };
    Unroll<ROWS * COLS>{}(compute);
  }
};
#endif

// Forward substitution in FP32: solves A = (I + L)^{-1} in-place on L_f32 (strict lower)
// and writes BF16 A (unit diagonal) to attn2. Shared by GDN and KDA.
template <typename scalar_t, int CHUNK_SIZE>
struct solve_tril_fp32_kernel {
  static inline void apply(scalar_t* __restrict__ attn2, float* __restrict__ L_f32, int size) {
    TORCH_CHECK(false, "solve_tril_fp32_kernel: scalar path not implemented!");
  }
};

#if defined(CPU_CAPABILITY_AVX512)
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
#endif

// Strict-lower FP32 mask: out_f32 = -attn * beta * d (for feeding solve_tril_fp32_kernel)
template <typename scalar_t, int CHUNK_SIZE>
struct apply_mask_strict_lower_f32_kernel {
  static inline void apply(
      float* __restrict__ out_f32,
      const float* __restrict__ attn,
      const scalar_t* __restrict__ beta,
      const float* __restrict__ d,
      int size,
      int b_stride) {
    TORCH_CHECK(false, "apply_mask_strict_lower_f32_kernel: scalar path not implemented!");
  }
};

#if defined(CPU_CAPABILITY_AVX512)
template <int CHUNK_SIZE>
struct apply_mask_strict_lower_f32_kernel<at::BFloat16, CHUNK_SIZE> {
  static inline void apply(
      float* __restrict__ out_f32,
      const float* __restrict__ attn,
      const at::BFloat16* __restrict__ beta,
      const float* __restrict__ d,
      int size,
      int b_stride) {
    static_assert(CHUNK_SIZE % 16 == 0);
    constexpr int COLS = CHUNK_SIZE / 16;
    for (int row = 0; row < size; ++row) {
      const __m512 vbeta = _mm512_set1_ps(-static_cast<float>(beta[row * b_stride]));
      Unroll<COLS>{}([&](auto col) {
        const int len = std::max(0, std::min(row - static_cast<int>(col) * 16, 16));
        __m512 vc = _mm512_setzero_ps();
        if (len > 0) {
          const __mmask16 vmask = static_cast<__mmask16>((1u << len) - 1u);
          __m512 va = _mm512_maskz_loadu_ps(vmask, attn + row * CHUNK_SIZE + col * 16);
          __m512 vd = _mm512_maskz_loadu_ps(vmask, d + row * CHUNK_SIZE + col * 16);
          vc = _mm512_mul_ps(_mm512_mul_ps(va, vbeta), vd);
        }
        _mm512_storeu_ps(out_f32 + row * CHUNK_SIZE + col * 16, vc);
      });
    }
  }
};
#endif

template <typename scalar_t, int CHUNK_SIZE, int D, bool has_beta, bool has_g>
struct apply_beta_kernel {
  static inline void apply(
      scalar_t* __restrict__ out,
      const scalar_t* __restrict__ input,
      const scalar_t* __restrict__ beta,
      const float* __restrict__ g,
      int size,
      int ld_src,
      int ld_dst,
      int b_stride) {
    TORCH_CHECK(false, "apply_beta_kernel: scalar path not implemented!");
  }
};

#if defined(CPU_CAPABILITY_AVX512)
template <int CHUNK_SIZE, int D, bool has_beta, bool has_g>
struct apply_beta_kernel<at::BFloat16, CHUNK_SIZE, D, has_beta, has_g> {
  static inline void apply(
      at::BFloat16* __restrict__ out,
      const at::BFloat16* __restrict__ input,
      const at::BFloat16* __restrict__ beta,
      const float* __restrict__ g,
      int size,
      int ld_src,
      int ld_dst,
      int b_stride) {
    static_assert(D % 32 == 0);
    constexpr int COLS = D / 16;

    // get g.exp() and g is padded to CHUNK_SIZE
    alignas(64) float g_arr[CHUNK_SIZE];
    if constexpr (has_g) {
      Unroll<CHUNK_SIZE / 16>{}([&](auto col) {
        __m512 vg = _mm512_loadu_ps(g + col * 16);
        __m512 vg_exp = _mm512_fexp_u20_ps(vg);
        _mm512_storeu_ps(g_arr + col * 16, vg_exp);
      });
    }

    for (int i = 0; i < size; ++i) {
      __m512 vbeta;
      if constexpr (has_beta) {
        vbeta = _mm512_set1_ps(static_cast<float>(beta[i * b_stride]));
      }
      __m512 vg;
      if constexpr (has_g) {
        vg = _mm512_set1_ps(g_arr[i]);
      }

      Unroll<COLS>{}([&](auto col) {
        // load for 0, 2, 4, 6
        if constexpr (col % 2 == 0) {
          __m512i a16 = _mm512_loadu_si512(input + i * ld_src + col * 16);
          __m512 va0 = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(a16, 0));
          __m512 va1 = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(a16, 1));
          if constexpr (has_beta) {
            va0 = _mm512_mul_ps(va0, vbeta);
            va1 = _mm512_mul_ps(va1, vbeta);
          }
          if constexpr (has_g) {
            va0 = _mm512_mul_ps(va0, vg);
            va1 = _mm512_mul_ps(va1, vg);
          }
          _mm512_storeu_si512(out + i * ld_dst + col * 16, (__m512i)(_mm512_cvtne2ps_pbh(va1, va0)));
        }
      });
    }
  }
};
#endif

// Fused apply_beta + VNNI2 packing: scales input[size, D] by beta (and optional exp(g))
// and packs directly into VNNI2 layout [padded_size / 2, D, 2], zero-padding rows >= size.
template <typename scalar_t, int CHUNK_SIZE, int D, bool has_beta, bool has_g>
struct apply_beta_pack_vnni2_kernel {
  static inline void apply(
      scalar_t* __restrict__ out_packed,
      const scalar_t* __restrict__ input,
      const scalar_t* __restrict__ beta,
      const float* __restrict__ g,
      int size,
      int padded_size,
      int ld_src,
      int b_stride) {
    TORCH_CHECK(false, "apply_beta_pack_vnni2_kernel: scalar path not implemented!");
  }
};

#if defined(CPU_CAPABILITY_AVX512)
template <int CHUNK_SIZE, int D, bool has_beta, bool has_g>
struct apply_beta_pack_vnni2_kernel<at::BFloat16, CHUNK_SIZE, D, has_beta, has_g> {
  static inline void apply(
      at::BFloat16* __restrict__ out_packed,
      const at::BFloat16* __restrict__ input,
      const at::BFloat16* __restrict__ beta,
      const float* __restrict__ g,
      int size,
      int padded_size,
      int ld_src,
      int b_stride) {
    static_assert(D % 32 == 0);
    constexpr int COLS32 = D / 32;

    alignas(64) float g_arr[CHUNK_SIZE];
    if constexpr (has_g) {
      Unroll<CHUNK_SIZE / 16>{}(
          [&](auto col) { _mm512_storeu_ps(g_arr + col * 16, _mm512_fexp_u20_ps(_mm512_loadu_ps(g + col * 16))); });
    }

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
          s0 *= static_cast<float>(beta[r0 * b_stride]);
        }
        if (valid1) {
          s1 *= static_cast<float>(beta[r1 * b_stride]);
        }
      }
      if constexpr (has_g) {
        if (valid0) {
          s0 *= g_arr[r0];
        }
        if (valid1) {
          s1 *= g_arr[r1];
        }
      }
      const __m512 vs0 = _mm512_set1_ps(s0);
      const __m512 vs1 = _mm512_set1_ps(s1);
      at::BFloat16* __restrict__ dst = out_packed + kb * D * 2;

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
#endif

template <typename scalar_t, int D>
struct update_kernel {
  static inline void
  apply(scalar_t* __restrict__ out, const float* __restrict__ input, int size, int ld_src, int ld_dst) {
    TORCH_CHECK(false, "update_kernel: scalar path not implemented!");
  }
};

#if defined(CPU_CAPABILITY_AVX512)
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
#endif

// Fused v2' = u - v' directly into VNNI2 layout [padded_size/2, BV, 2]
template <typename scalar_t, int BV>
struct update_value_pack_vnni2_kernel {
  static inline void apply(
      scalar_t* __restrict__ v_packed,
      const scalar_t* __restrict__ u,
      const float* __restrict__ v_prime,
      int size,
      int padded_size,
      int u_strideT) {
    TORCH_CHECK(false, "update_value_pack_vnni2_kernel: scalar path not implemented!");
  }
};

#if defined(CPU_CAPABILITY_AVX512)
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
#endif

template <typename scalar_t, int CHUNK_SIZE, int D>
struct update_key_kernel {
  static inline void apply(
      scalar_t* __restrict__ k_updated,
      const scalar_t* __restrict__ k,
      const float* __restrict__ g,
      int size,
      int k_strideT) {
    TORCH_CHECK(false, "update_key_kernel: scalar path not implemented!");
  }
};

#if defined(CPU_CAPABILITY_AVX512)
template <int CHUNK_SIZE, int D>
struct update_key_kernel<at::BFloat16, CHUNK_SIZE, D> {
  static inline void apply(
      at::BFloat16* __restrict__ k_updated,
      const at::BFloat16* __restrict__ k,
      const float* __restrict__ g,
      int size,
      int k_strideT) {
    static_assert(D % 32 == 0);
    const int MB = div_up(size, TILE_K) * (TILE_K / 16);
    const int KB = D / 16;

    const float g_last = g[size - 1];
    const __m512 vg_last = _mm512_set1_ps(g_last);

    float scale_arr[16];
    __m256i va[16];

    // from [C, D](MB, KB) to [D, C](KB, MB)
    // pad size to TILE_K so tail chunks have zero-filled columns for BRGEMM
    for (int mb = 0; mb < MB; ++mb) {
      const int mb_size = std::max(0, std::min(size - mb * 16, 16));
      // prepare exp(g_last - g)
      if (mb_size > 0) {
        __m512 vg = _mm512_loadu_ps(g + mb * 16);
        _mm512_storeu_ps(scale_arr, _mm512_fexp_u20_ps(_mm512_sub_ps(vg_last, vg)));
      }
      for (int kb = 0; kb < KB; ++kb) {
        const at::BFloat16* __restrict__ k_ptr = k + mb * 16 * k_strideT + kb * 16;
        at::BFloat16* __restrict__ k_updated_ptr = k_updated + kb * 16 * CHUNK_SIZE + mb * 16;
        // load 16 regs
        Unroll<16>{}([&](auto m) {
          if (m < mb_size) {
            __m256i v16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(k_ptr + m * k_strideT));
            __m512 v32 = _mm512_mul_ps(CVT_BF16_TO_FP32(v16), _mm512_set1_ps(scale_arr[m]));
            va[m] = (__m256i)_mm512_cvtneps_pbh(v32);
          } else {
            va[m] = _mm256_setzero_si256();
          }
        });
        // transpose 16x16
        transpose_16x16_16bit(va);
        // store 16 regs
        Unroll<16>{}(
            [&](auto k) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(k_updated_ptr + k * CHUNK_SIZE), va[k]); });
      }
    }
  }
};
#endif

// g  : [B, T, Hv]
// g_ : [B, Hv, NT, C] -> [B, NT, HB, BLOCK_H, C]
// cu_seqlens : [num_seqs + 1]
// chunk_indices : [NT * 2]
template <typename scalar_t, int CHUNK_SIZE>
void chunk_local_cumsum_kernel_impl(
    scalar_t* __restrict__ g_,
    const scalar_t* __restrict__ g,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_indices,
    int64_t Hv,
    int64_t NT) {
  constexpr int BLOCK_H = 16;
  int64_t HB = div_up(Hv, int64_t(BLOCK_H));

  // parallel on [NT * HB] to increase parallelism
  at::parallel_for(0, NT * HB, 0, [&](int64_t begin, int64_t end) {
    int64_t nt{0}, hb{0};
    data_index_init(begin, nt, NT, hb, HB);

    for (int64_t i = begin; i < end; ++i) {
      int32_t bs = chunk_indices[nt * 2 + 0];
      int32_t batch_offset = cu_seqlens[bs];
      int32_t seqlen = cu_seqlens[bs + 1] - cu_seqlens[bs];
      int64_t mb_start = chunk_indices[nt * 2 + 1] * CHUNK_SIZE;
      int64_t mb_size = std::min(seqlen - mb_start, int64_t(CHUNK_SIZE));
      int64_t hb_size = std::min(Hv - hb * BLOCK_H, int64_t(BLOCK_H));

      const scalar_t* __restrict__ g_ptr = g + (batch_offset + mb_start) * Hv + hb * BLOCK_H;
      scalar_t* __restrict__ gsum_ptr = g_ + nt * (Hv * CHUNK_SIZE) + hb * (BLOCK_H * CHUNK_SIZE);
      cumsum_kernel<scalar_t, CHUNK_SIZE, BLOCK_H>::apply(gsum_ptr, g_ptr, mb_size, hb_size, Hv, CHUNK_SIZE);

      // move to the next index
      data_index_step(nt, NT, hb, HB);
    }
  });
}

#define DECL_BUF(type, name, size_expr) alignas(64) type name[(size_expr)]
#define DECL_ZERO_BUF(type, name, size_expr) \
  DECL_BUF(type, name, size_expr);           \
  fill_stub<type, (size_expr)>(name, 0.f)

// wqg : [NT, Hv, 2 * CHUNK_SIZE, D] (chunk-contiguous; w at [0..mb_size), qg at [mb_size..2*mb_size))
// u : [NT, Hv, CHUNK_SIZE, Dv] (chunk-contiguous)
// Aqk : [NT, Hv, CHUNK_SIZE, CHUNK_SIZE] (chunk-contiguous)
// kg_T : [NT, Hv, D, CHUNK_SIZE] (chunk-contiguous)
// g_last_exp : [NT, Hv] (exp(g_last) scalar per chunk/head)
// q : [B, T, H, D]
// k : [B, T, H, D]
// v : [B, T, Hv, Dv]
// g : [NT, Hv, CHUNK_SIZE]
// beta : [B, T, Hv]
// cu_seqlens : [num_seqs + 1]
// chunk_indices : [NT * 2]
template <typename scalar_t, int D, int CHUNK_SIZE>
void chunk_gated_delta_rule_fwd_intra_kernel_impl(
    scalar_t* __restrict__ wqg,
    scalar_t* __restrict__ u,
    scalar_t* __restrict__ Aqk,
    scalar_t* __restrict__ kg_T,
    float* __restrict__ g_last_exp,
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ k,
    const scalar_t* __restrict__ v,
    const float* __restrict__ g,
    const scalar_t* __restrict__ beta,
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
  // head group, expect to be 1，2，4 for qwen3.5
  const int64_t HG = Hv / H;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));

  // [NB]: parallel on [NT, H]
  //   * keep l2norm(q, k) and decay_mask in L1d stack buffers (zero global q_wave/k_wave/decay_mask)
  //   * fuse [q; k] @ k^T into one AMX BRGEMM per H (reuses k_packed & eliminates Hv*NV redundant q@k^T in inter)
  //   * emit contiguous [w; qg], u, Aqk, kg_T, g_last_exp so GDN and KDA share the same fused inter kernel
  at::parallel_for(0, NT * H, 0, [&](int64_t begin, int64_t end) {
    int64_t nt{0}, h{0};
    data_index_init(begin, nt, NT, h, H);

    // thread local temp buffer
    DECL_ZERO_BUF(scalar_t, qk_chunk, 2 * CHUNK_SIZE * D);
    DECL_ZERO_BUF(scalar_t, tmp, CHUNK_SIZE * D);
    DECL_ZERO_BUF(float, attn_qk_kk, 2 * CHUNK_SIZE * CHUNK_SIZE);
    DECL_ZERO_BUF(float, d_buf, CHUNK_SIZE* CHUNK_SIZE);
    DECL_ZERO_BUF(float, attn_tril, CHUNK_SIZE* CHUNK_SIZE);
    DECL_ZERO_BUF(scalar_t, attn2, CHUNK_SIZE * CHUNK_SIZE);
    DECL_ZERO_BUF(float, tmp3, CHUNK_SIZE* D);

    // alias
    scalar_t* __restrict__ k_packed = tmp;
    scalar_t* __restrict__ kv_beta_packed = tmp;
    float* __restrict__ kv_updated = tmp3;

    for (int64_t i = begin; i < end; ++i) {
      int32_t bs = chunk_indices[nt * 2 + 0];
      int32_t batch_offset = cu_seqlens[bs];
      int32_t seqlen = cu_seqlens[bs + 1] - cu_seqlens[bs];
      int64_t mb_start = chunk_indices[nt * 2 + 1] * CHUNK_SIZE;
      int64_t mb_size = std::min(seqlen - mb_start, int64_t(CHUNK_SIZE));
      const int64_t padded_mb_size = div_up((int)mb_size, TILE_K) * TILE_K;

      // step 0: L1d l2norm(q, k) -> qk_chunk = [q_chunk; k_chunk]
      scalar_t* __restrict__ q_ptr = qk_chunk;
      scalar_t* __restrict__ k_ptr = qk_chunk + mb_size * D;
      for (int64_t r = 0; r < mb_size; ++r) {
        const int64_t tok = batch_offset + mb_start + r;
        const scalar_t* __restrict__ q_in = q + tok * q_strideT + h * q_strideH;
        const scalar_t* __restrict__ k_in = k + tok * k_strideT + h * k_strideH;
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

      // step 1: fused [q; k] @ k^T in one AMX BRGEMM (reads k_packed once)
      pack_vnni<scalar_t>(
          /*    dst */ k_packed,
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
          /*     A */ qk_chunk,
          /*     B */ k_packed,
          /*     C */ attn_qk_kk);

      const float* __restrict__ attn_qk = attn_qk_kk;
      const float* __restrict__ attn_kk = attn_qk_kk + mb_size * CHUNK_SIZE;

      for (int64_t hv = h * HG; hv < h * HG + HG; ++hv) {
        const int64_t chunk_id = nt * Hv + hv;
        const float* __restrict__ g_ptr = g + nt * (Hv * CHUNK_SIZE) + hv * CHUNK_SIZE;
        const scalar_t* __restrict__ beta_ptr = beta + (batch_offset + mb_start) * Hv + hv;
        const scalar_t* __restrict__ v_ptr = v + (batch_offset + mb_start) * v_strideT + hv * v_strideH;

        // step 2: decay_mask in L1d + emit Aqk = (q @ k^T * d).tril()
        decay_mask_kernel<float, CHUNK_SIZE>::apply(d_buf, g_ptr);
        apply_mask_kernel<scalar_t, CHUNK_SIZE, false>::apply(
            Aqk + chunk_id * (CHUNK_SIZE * CHUNK_SIZE), attn_qk, nullptr, d_buf, mb_size);

        // step 3 & 4: L = -attn_kk * beta * d (strict lower FP32), solve (I + L)^{-1} in FP32 -> BF16 attn2
        apply_mask_strict_lower_f32_kernel<scalar_t, CHUNK_SIZE>::apply(
            attn_tril, attn_kk, beta_ptr, d_buf, mb_size, Hv);
        solve_tril_fp32_kernel<scalar_t, CHUNK_SIZE>::apply(attn2, attn_tril, mb_size);

        // step 5: emit contiguous [w; qg], u, kg_T, g_last_exp
        scalar_t* __restrict__ w_ptr = wqg + chunk_id * (2 * CHUNK_SIZE * D);
        scalar_t* __restrict__ qg_ptr = w_ptr + mb_size * D;

        // 5.a w = attn2 @ (k * beta * exp(g))
        apply_beta_pack_vnni2_kernel<scalar_t, CHUNK_SIZE, D, true, true>::apply(
            kv_beta_packed, k_ptr, beta_ptr, g_ptr, mb_size, padded_mb_size, D, Hv);
        at::native::cpublas::brgemm(
            mb_size, D, padded_mb_size, CHUNK_SIZE, D, D, false, attn2, kv_beta_packed, kv_updated);
        update_kernel<scalar_t, D>::apply(w_ptr, kv_updated, mb_size, D, D);

        // 5.b qg = q * exp(g) (adjacent to w for fused [w; qg] @ S in inter)
        apply_beta_kernel<scalar_t, CHUNK_SIZE, D, false, true>::apply(
            qg_ptr, q_ptr, nullptr, g_ptr, mb_size, D, D, /*b_stride*/ 0);

        // 5.c u = attn2 @ (v * beta)
        apply_beta_pack_vnni2_kernel<scalar_t, CHUNK_SIZE, D, true, false>::apply(
            kv_beta_packed, v_ptr, beta_ptr, nullptr, mb_size, padded_mb_size, v_strideT, Hv);
        at::native::cpublas::brgemm(
            mb_size, D, padded_mb_size, CHUNK_SIZE, D, D, false, attn2, kv_beta_packed, kv_updated);
        update_kernel<scalar_t, D>::apply(u + chunk_id * (CHUNK_SIZE * D), kv_updated, mb_size, D, D);

        // 5.d kg_T = (k * exp(g_last - g))^T and g_last_exp = exp(g_last)
        update_key_kernel<scalar_t, CHUNK_SIZE, D>::apply(kg_T + chunk_id * (D * CHUNK_SIZE), k_ptr, g_ptr, mb_size, D);
        g_last_exp[chunk_id] = std::exp(g_ptr[mb_size - 1]);
      }

      // move to the next index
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
    chunk_inter_buf<scalar_t, D, BV, CHUNK_SIZE>& buf) {
  // step 1: pack S[:, v_start:v_start+BV] -> s_packed (VNNI2) and fuse S *= decay_last
  pack_vnni2<scalar_t, D, BV, IS_KDA>(buf.s_packed, s_slice, g_decay_in, s_ld, BV);

  // step 2: fused [w; qg] @ s_packed in a single AMX BRGEMM (reads s_packed once)
  at::native::cpublas::brgemm(2 * mb_size, BV, D, D, BV, BV, false, wqg_ptr, buf.s_packed, buf.tmp_f32);
  float* __restrict__ o_f32 = buf.tmp_f32 + mb_size * BV;

  // step 3: fuse v2' = u_slice - v' directly into VNNI2 buf.v_packed
  update_value_pack_vnni2_kernel<scalar_t, BV>::apply(buf.v_packed, u_slice, buf.tmp_f32, mb_size, padded_mb_size, D);

  // step 4: attn_inter += Aqk @ v2' and write -> out_slice
  at::native::cpublas::brgemm(mb_size, BV, padded_mb_size, CHUNK_SIZE, BV, BV, true, Aqk_in, buf.v_packed, o_f32);
  update_kernel<scalar_t, BV>::apply(out_slice, o_f32, mb_size, BV, o_strideT);

  // step 5: s_slice += kg_T @ v2'
  at::native::cpublas::brgemm(D, BV, padded_mb_size, CHUNK_SIZE, BV, s_ld, true, kg_T_in, buf.v_packed, s_slice);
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
  const int64_t num_tasks = num_seqs * Hv;
  const int64_t num_threads = at::get_num_threads();
  auto run = [&](auto bv_tag) {
    constexpr int BV = decltype(bv_tag)::value;
    chunk_fwd_inter_wave_kernel_impl<scalar_t, D, BV, CHUNK_SIZE, IS_KDA>(
        out,
        state,
        state_slot_stride,
        indices,
        wqg,
        u,
        Aqk_in,
        kg_T_in,
        g_last_exp_in,
        cu_seqlens,
        wave_chunk_offsets,
        wave_chunk_start,
        wave_chunks,
        track_state,
        track_slot_stride,
        track_chunk_idx,
        Hv,
        num_seqs,
        o_strideT,
        o_strideH);
  };
  // Split Dv only when num_tasks < num_threads (splitting when num_tasks >= num_threads multiplies w/qg/Aqk/kg_T reads)
  int best_nv = 1;
  if (num_tasks < num_threads) {
    int64_t best_max = div_up(num_tasks, num_threads);
    if constexpr (D >= 64) {
      const int64_t m2 = div_up(num_tasks * 2, num_threads);
      if (m2 * best_nv < best_max * 2) {
        best_nv = 2;
        best_max = m2;
      }
    }
    if constexpr (D >= 128) {
      const int64_t m4 = div_up(num_tasks * 4, num_threads);
      if (m4 * best_nv < best_max * 4) {
        best_nv = 4;
        best_max = m4;
      }
    }
  }
  if constexpr (D >= 128) {
    if (best_nv == 4) {
      run(std::integral_constant<int, D / 4>{});
      return;
    }
  }
  if constexpr (D >= 64) {
    if (best_nv == 2) {
      run(std::integral_constant<int, D / 2>{});
      return;
    }
  }
  run(std::integral_constant<int, D>{});
}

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

template <typename scalar_t, typename param_t, bool IS_KDA>
void fused_sigmoid_gating_delta_rule_update_kernel_impl(
    const scalar_t* __restrict__ q_ptr,
    const scalar_t* __restrict__ k_ptr,
    const scalar_t* __restrict__ v_ptr,
    const param_t* __restrict__ A_log_ptr,
    const scalar_t* __restrict__ a_ptr,
    const float* __restrict__ dt_bias_ptr,
    const scalar_t* __restrict__ b_ptr,
    const int32_t* __restrict__ initial_state_indices,
    const int32_t* __restrict__ cu_seqlens,
    float* __restrict__ state_ptr,
    scalar_t* __restrict__ o_ptr,
    int64_t num_seqs,
    int64_t total_tokens,
    int64_t active_tokens,
    int64_t H,
    int64_t D,
    int64_t Hv,
    int64_t Dv,
    int64_t q_strideT,
    int64_t q_strideH,
    int64_t k_strideT,
    int64_t k_strideH,
    int64_t v_strideT,
    int64_t v_strideH,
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
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;

  constexpr int64_t VecSize = bVec::size();
  constexpr int64_t fVecSize = fVec::size();
  constexpr float eps = 1e-5f;
  const int64_t HG = Hv / H;
  const int64_t state_size = D * Dv;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));

  constexpr int64_t SIZE = 256;
  TORCH_CHECK(D <= SIZE, "fused_sigmoid_gating_delta_rule_update_cpu: expect head_dim <= ", SIZE, ", got ", D);

  at::parallel_for(0, num_seqs * Hv, 0, [&](int64_t begin, int64_t end) {
    int64_t bs{0}, hv{0};
    data_index_init(begin, bs, num_seqs, hv, Hv);

    DECL_BUF(float, q_buf, SIZE);
    DECL_BUF(float, k_buf, SIZE);
    DECL_BUF(float, kd_buf, SIZE);
    DECL_BUF(float, decay_buf, SIZE);

    for (int64_t i = begin; i < end; ++i) {
      int64_t state_index = initial_state_indices[bs];
      float* committed_state =
          state_index >= 0 ? (state_ptr + state_index * state_slot_stride + hv * state_size) : nullptr;
      int64_t seq_start_loc = cu_seqlens[bs];
      int64_t seqlen = cu_seqlens[bs + 1] - cu_seqlens[bs];
      int64_t h = hv / HG;
      float A_val = std::exp(static_cast<float>(A_log_ptr[hv]));
      const fVec neg_A_vec(-A_val);
      const fVec lb_vec(lower_bound_val);
      const fVec one_vec(1.0f);

      int64_t cache_idx = intermediate_states_ptr != nullptr ? intermediate_indices_ptr[bs] : -1;
      float* last_dst_state = nullptr;

      for (int64_t s = 0; s < seqlen; ++s) {
        int64_t t = seq_start_loc + s;
        const float* src_state = nullptr;
        float* dst_state = nullptr;
        if (intermediate_states_ptr != nullptr) {
          TORCH_CHECK(s < cache_steps, "cache_steps is smaller than the number of verify tokens");
          if (cache_idx >= 0) {
            dst_state = intermediate_states_ptr + cache_idx * intermediate_slot_stride + s * intermediate_step_stride +
                        hv * state_size;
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

        // Precompute scaled q, normalized k, and per-channel decay once per (token, hv).
        const scalar_t* __restrict__ q_t = q_ptr + t * q_strideT + h * q_strideH;
        const scalar_t* __restrict__ k_t = k_ptr + t * k_strideT + h * k_strideH;
        float q_scale = scale;
        float k_scale = 1.0f;
        if (use_qk_l2norm_in_kernel) {
          fVec sum_q_vec(0.0f);
          fVec sum_k_vec(0.0f);
          float sum_q = 0.0f;
          float sum_k = 0.0f;
          int64_t d = 0;
          for (; d <= D - VecSize; d += VecSize) {
            auto [q0, q1] = load_float_vec2(q_t + d);
            q0.store(q_buf + d);
            q1.store(q_buf + d + fVecSize);
            sum_q_vec = sum_q_vec + q0 * q0 + q1 * q1;
            auto [k0, k1] = load_float_vec2(k_t + d);
            k0.store(k_buf + d);
            k1.store(k_buf + d + fVecSize);
            sum_k_vec = sum_k_vec + k0 * k0 + k1 * k1;
          }
          for (; d < D; ++d) {
            const float qv = static_cast<float>(q_t[d]);
            const float kv = static_cast<float>(k_t[d]);
            q_buf[d] = qv;
            k_buf[d] = kv;
            sum_q += qv * qv;
            sum_k += kv * kv;
          }
          sum_q += vec_reduce_sum(sum_q_vec);
          sum_k += vec_reduce_sum(sum_k_vec);
          q_scale = scale / std::sqrt(sum_q + eps);
          k_scale = 1.0f / std::sqrt(sum_k + eps);
        } else {
          int64_t d = 0;
          for (; d <= D - VecSize; d += VecSize) {
            auto [q0, q1] = load_float_vec2(q_t + d);
            q0.store(q_buf + d);
            q1.store(q_buf + d + fVecSize);
            auto [k0, k1] = load_float_vec2(k_t + d);
            k0.store(k_buf + d);
            k1.store(k_buf + d + fVecSize);
          }
          for (; d < D; ++d) {
            q_buf[d] = static_cast<float>(q_t[d]);
            k_buf[d] = static_cast<float>(k_t[d]);
          }
        }

        const fVec q_scale_vec(q_scale);
        const fVec k_scale_vec(k_scale);
        float g_val_exp = 1.0f;
        if constexpr (IS_KDA) {
          const scalar_t* __restrict__ a_t = a_ptr + (t * Hv + hv) * D;
          const float* __restrict__ dt_t = dt_bias_ptr + hv * D;
          int64_t d = 0;
          for (; d <= D - VecSize; d += VecSize) {
            auto [a0, a1] = load_float_vec2(a_t + d);
            auto [dt0, dt1] = load_float_vec2(dt_t + d);
            const fVec x0 = a0 + dt0;
            const fVec x1 = a1 + dt1;
            fVec g0, g1;
            if (has_lower_bound) {
              g0 = lb_vec / (one_vec + (neg_A_vec * x0).exp_u20());
              g1 = lb_vec / (one_vec + (neg_A_vec * x1).exp_u20());
            } else {
              g0 = neg_A_vec * softplus(x0, softplus_threshold);
              g1 = neg_A_vec * softplus(x1, softplus_threshold);
            }
            const fVec d0 = g0.exp_u20();
            const fVec d1 = g1.exp_u20();
            d0.store(decay_buf + d);
            d1.store(decay_buf + d + fVecSize);

            auto [q0, q1] = load_float_vec2(q_buf + d);
            auto [k0, k1] = load_float_vec2(k_buf + d);
            const fVec kn0 = k0 * k_scale_vec;
            const fVec kn1 = k1 * k_scale_vec;
            (q0 * q_scale_vec).store(q_buf + d);
            (q1 * q_scale_vec).store(q_buf + d + fVecSize);
            kn0.store(k_buf + d);
            kn1.store(k_buf + d + fVecSize);
            (kn0 * d0).store(kd_buf + d);
            (kn1 * d1).store(kd_buf + d + fVecSize);
          }
          for (; d < D; ++d) {
            const float x = static_cast<float>(a_t[d]) + dt_t[d];
            const float g = has_lower_bound ? (lower_bound_val / (1.0f + std::exp(-A_val * x)))
                                            : (-A_val * softplus(x, softplus_threshold));
            const float dec = std::exp(g);
            decay_buf[d] = dec;
            q_buf[d] *= q_scale;
            k_buf[d] *= k_scale;
            kd_buf[d] = k_buf[d] * dec;
          }
        } else {
          const float x = static_cast<float>(a_ptr[t * Hv + hv]) + dt_bias_ptr[hv];
          g_val_exp = std::exp(-A_val * softplus(x, softplus_threshold));
          const fVec g_exp_vec(g_val_exp);
          int64_t d = 0;
          for (; d <= D - VecSize; d += VecSize) {
            auto [q0, q1] = load_float_vec2(q_buf + d);
            auto [k0, k1] = load_float_vec2(k_buf + d);
            const fVec kn0 = k0 * k_scale_vec;
            const fVec kn1 = k1 * k_scale_vec;
            (q0 * q_scale_vec).store(q_buf + d);
            (q1 * q_scale_vec).store(q_buf + d + fVecSize);
            kn0.store(k_buf + d);
            kn1.store(k_buf + d + fVecSize);
            (kn0 * g_exp_vec).store(kd_buf + d);
            (kn1 * g_exp_vec).store(kd_buf + d + fVecSize);
          }
          for (; d < D; ++d) {
            q_buf[d] *= q_scale;
            k_buf[d] *= k_scale;
            kd_buf[d] = k_buf[d] * g_val_exp;
          }
        }

        const scalar_t* __restrict__ v_t = v_ptr + t * v_strideT + hv * v_strideH;
        scalar_t* __restrict__ o_t = o_ptr + (t * Hv + hv) * Dv;
        const float beta_val = 1.0f / (1.0f + std::exp(-static_cast<float>(b_ptr[t * Hv + hv])));
        const fVec beta_vec(beta_val);
        const fVec g_val_exp_vec(g_val_exp);

        int64_t dv = 0;
        for (; dv <= Dv - VecSize; dv += VecSize) {
          fVec kv_mem_vec0(0.0f);
          fVec kv_mem_vec1(0.0f);
          if (src_state != nullptr) {
#pragma GCC unroll 4
            for (int64_t d = 0; d < D; ++d) {
              const fVec kd_vec(kd_buf[d]);
              auto [s0, s1] = load_float_vec2(src_state + d * Dv + dv);
              kv_mem_vec0 = at::vec::fmadd(s0, kd_vec, kv_mem_vec0);
              kv_mem_vec1 = at::vec::fmadd(s1, kd_vec, kv_mem_vec1);
            }
          }
          auto [v_vec0, v_vec1] = load_float_vec2(v_t + dv);
          const fVec dt_vec0 = (v_vec0 - kv_mem_vec0) * beta_vec;
          const fVec dt_vec1 = (v_vec1 - kv_mem_vec1) * beta_vec;

          fVec o_vec0(0.0f);
          fVec o_vec1(0.0f);
#pragma GCC unroll 4
          for (int64_t d = 0; d < D; ++d) {
            const fVec k_vec(k_buf[d]);
            const fVec q_vec(q_buf[d]);
            fVec s0 = k_vec * dt_vec0;
            fVec s1 = k_vec * dt_vec1;
            if (src_state != nullptr) {
              const fVec dec_vec = IS_KDA ? fVec(decay_buf[d]) : g_val_exp_vec;
              auto [p0, p1] = load_float_vec2(src_state + d * Dv + dv);
              s0 = at::vec::fmadd(p0, dec_vec, s0);
              s1 = at::vec::fmadd(p1, dec_vec, s1);
            }
            o_vec0 = at::vec::fmadd(s0, q_vec, o_vec0);
            o_vec1 = at::vec::fmadd(s1, q_vec, o_vec1);
            if (dst_state != nullptr) {
              s0.store(dst_state + d * Dv + dv);
              s1.store(dst_state + d * Dv + dv + fVecSize);
            }
          }
          store_float_vec2(o_t + dv, o_vec0, o_vec1);
        }
        for (; dv < Dv; ++dv) {
          float kv_mem_val = 0.0f;
          if (src_state != nullptr) {
            for (int64_t d = 0; d < D; ++d) {
              kv_mem_val += src_state[d * Dv + dv] * kd_buf[d];
            }
          }
          const float v_val = static_cast<float>(v_t[dv]);
          const float dt_val = (v_val - kv_mem_val) * beta_val;
          float o_val = 0.0f;
          for (int64_t d = 0; d < D; ++d) {
            const float dec = IS_KDA ? decay_buf[d] : g_val_exp;
            const float prev = src_state != nullptr ? src_state[d * Dv + dv] * dec : 0.0f;
            const float next = prev + k_buf[d] * dt_val;
            if (dst_state != nullptr) {
              dst_state[d * Dv + dv] = next;
            }
            o_val += next * q_buf[d];
          }
          o_t[dv] = static_cast<scalar_t>(o_val);
        }
      }

      if (!disable_state_update && intermediate_states_ptr != nullptr && committed_state != nullptr &&
          last_dst_state != nullptr) {
        copy_stub(committed_state, last_dst_state, state_size);
      }

      data_index_step(bs, num_seqs, hv, Hv);
    }
  });

  if (active_tokens < total_tokens) {
    const int64_t pad_elems = (total_tokens - active_tokens) * Hv * Dv;
    fill_stub(o_ptr + active_tokens * Hv * Dv, static_cast<scalar_t>(0), pad_elems);
  }
}

template <typename scalar_t>
void fused_gdn_gating_kernel_impl(
    float* __restrict__ A_log,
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
        out[i * num_heads + j] = -std::exp(A_log[j]) * softplus(float(a[i * num_heads + j]) + float(dt_bias[j]));
        beta[i * num_heads + j] = 1 / (1 + std::exp(-b[i * num_heads + j]));
      }
    }
  });
}

template <typename scalar_t>
void fused_gdn_gating_kernel_impl(
    scalar_t* __restrict__ A_log,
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
        out[i * num_heads + j] = -std::exp(float(A_log[j])) * softplus(float(a[i * num_heads + j]) + float(dt_bias[j]));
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
  alignas(64) scalar_t q_chunk[CHUNK_SIZE * D];
  alignas(64) scalar_t k_chunk[CHUNK_SIZE * D];
  alignas(64) float g_chunk[CHUNK_SIZE * D];
  alignas(64) float beta_chunk[CHUNK_SIZE];
  alignas(64) float Aqk_f32[CHUNK_SIZE * CHUNK_SIZE];
  alignas(64) float Akk_f32[CHUNK_SIZE * CHUNK_SIZE];
  alignas(64) scalar_t attn2[CHUNK_SIZE * CHUNK_SIZE];
  alignas(64) scalar_t B_tmp[CHUNK_SIZE * D];
  alignas(64) scalar_t B_packed[CHUNK_SIZE * D];
  // Per-sub-chunk exp(g[r] - g[s_i]) saved in Step 3 and reused in Steps 6 & 8
  alignas(64) float d_sub[CHUNK_SIZE * D];
  // Step 3 (off-diag/diag BRGEMM) and Steps 6-7 (w/u GEMM) have disjoint lifetimes
  union {
    struct {
      alignas(64) float B_f32[CHUNK_SIZE * D];
      alignas(64) scalar_t A_blk[2 * BC * D];
      alignas(64) float C_blk[2 * BC * CHUNK_SIZE];
    } s3;
    struct {
      alignas(64) float tmp_f32[CHUNK_SIZE * D];
    } s6;
  } u;

  void zero_init() {
    fill_stub<float, CHUNK_SIZE * CHUNK_SIZE>(Aqk_f32, 0.f);
    fill_stub<float, CHUNK_SIZE * CHUNK_SIZE>(Akk_f32, 0.f);
    fill_stub<scalar_t, CHUNK_SIZE * CHUNK_SIZE>(attn2, 0.f);
    fill_stub<scalar_t, CHUNK_SIZE * D>(B_tmp, 0.f);
    fill_stub<scalar_t, CHUNK_SIZE * D>(B_packed, 0.f);
  }
};

template <typename scalar_t, typename g_t, int D, int CHUNK_SIZE>
struct kda_intra_single_chunk_kernel {
  static inline void apply(
      scalar_t* __restrict__ w_out,
      scalar_t* __restrict__ u_out,
      scalar_t* __restrict__ Aqk_out,
      scalar_t* __restrict__ qg_out,
      scalar_t* __restrict__ kg_out,
      float* __restrict__ gl_out,
      const kda_params<scalar_t, g_t>& p,
      int64_t batch_offset,
      int64_t mb_start,
      int64_t mb_size,
      int64_t padded_mb_size,
      int64_t h,
      int64_t hv,
      kda_intra_buf<scalar_t, D, CHUNK_SIZE>& sc) {
    TORCH_CHECK(false, "kda_intra_single_chunk_kernel: scalar path not implemented!");
  }
};

#if defined(CPU_CAPABILITY_AVX512)
// Full-precision (23-bit) reciprocal via rcp14 + 1 Newton-Raphson step (~2x faster than vdivps)
inline __m512 fast_rcp_nr(__m512 x) {
  __m512 r = _mm512_rcp14_ps(x);
  return _mm512_mul_ps(r, _mm512_fnmadd_ps(x, r, _mm512_set1_ps(2.0f)));
}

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
              vg = _mm512_mul_ps(v_lb, fast_rcp_nr(_mm512_add_ps(v_one, vexp)));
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

    // Step 3: Sub-chunked intra-chunk Aqk and Akk computation (BC = 16)
    //   - Diagonal blocks with max_span <= 76.0f use AMX BRGEMM (exp(-76) ~ 9.8e-34 > FLT_MIN, rcp14 ~ 1e33 < FLT_MAX)
    //   - Off-diagonal B_f32 uses recurrence exp(g_ref[ci] - g[j]) = exp(g_ref[ci] - g_ref[ci-1]) * B_f32[j],
    //     reusing B_diag values from iteration ci-1 when fast_diag held
    //   - For ci >= 1 with fast_diag, diagonal and off-diagonal share one fused BRGEMM (4 BRGEMMs total vs 7)
    constexpr float kMaxDiagSpan = 76.0f;
    constexpr int NUM_SUB_MAX = CHUNK_SIZE / BC;
    const int64_t num_sub = div_up((int)mb_size, BC);
    bool prev_fast_diag = false;
    bool sub_has_d[NUM_SUB_MAX] = {false};
    bool sub_fast_diag[NUM_SUB_MAX] = {false};

    // 3.a Diagonal block c = 0
    {
      const int64_t L_0 = std::min(mb_size, int64_t(BC));
      const float* __restrict__ g_first = sc.g_chunk;
      const float* __restrict__ g_end = sc.g_chunk + (L_0 - 1) * D;
      __m512 vmax = _mm512_setzero_ps();
      Unroll<COLS16>{}([&](auto col) {
        vmax =
            _mm512_max_ps(vmax, _mm512_sub_ps(_mm512_loadu_ps(g_first + col * 16), _mm512_loadu_ps(g_end + col * 16)));
      });
      if (_mm512_reduce_max_ps(vmax) <= kMaxDiagSpan) {
        prev_fast_diag = true;
        sub_has_d[0] = true;
        sub_fast_diag[0] = true;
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
            __m512 ep0 =
                _mm512_fexp_u20_ps(_mm512_sub_ps(_mm512_loadu_ps(g_r + col * 32), _mm512_loadu_ps(g_first + col * 32)));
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
        kda_store_diag_block<CHUNK_SIZE>(sc.Aqk_f32, sc.Akk_f32, sc.u.s3.C_blk, 0, L_0);
      } else {
        kda_diag_exact_fallback<scalar_t, D, CHUNK_SIZE>(
            sc.Aqk_f32, sc.Akk_f32, sc.q_chunk, sc.k_chunk, sc.g_chunk, 0, L_0);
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
        vmax = _mm512_max_ps(vmax, _mm512_sub_ps(_mm512_loadu_ps(g_ref + col * 16), _mm512_loadu_ps(g_end + col * 16)));
      });
      const bool fast_diag = _mm512_reduce_max_ps(vmax) <= kMaxDiagSpan;
      const bool need_save_bf = fast_diag && (ci + 1 < num_sub);
      sub_has_d[ci] = true;
      sub_fast_diag[ci] = fast_diag;

      // Update prior sub-chunks via recurrence before overwriting B_f32[s_i..s_i+L_i-1]
      const int64_t prev_end = (ci - 1) * BC;
      const int64_t recur_end = prev_fast_diag ? N_j : prev_end;
      if (recur_end > 0) {
        const float* __restrict__ g_prev_ref = sc.g_chunk + prev_end * D;
        __m512 step_dec[COLS16];
        Unroll<COLS16>{}([&](auto c) {
          step_dec[c] =
              _mm512_fexp_u20_ps(_mm512_sub_ps(_mm512_loadu_ps(g_ref + c * 16), _mm512_loadu_ps(g_prev_ref + c * 16)));
        });
        for (int64_t j = 0; j < recur_end; ++j) {
          float* __restrict__ bf = sc.u.s3.B_f32 + j * D;
          scalar_t* __restrict__ b_dst = sc.B_tmp + j * D;
          Unroll<COLS32>{}([&](auto col) {
            __m512 v0 = _mm512_mul_ps(_mm512_loadu_ps(bf + col * 32), step_dec[col * 2]);
            __m512 v1 = _mm512_mul_ps(_mm512_loadu_ps(bf + col * 32 + 16), step_dec[col * 2 + 1]);
            _mm512_storeu_ps(bf + col * 32, v0);
            _mm512_storeu_ps(bf + col * 32 + 16, v1);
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
            _mm512_storeu_ps(bf + col * 32, k0);
            _mm512_storeu_ps(bf + col * 32 + 16, k1);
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
        // Single fused off-diag + diag BRGEMM
        const int64_t N_tot = N_j + L_i;
        pack_vnni<scalar_t>(sc.B_packed, sc.B_tmp, N_tot, D, D, CHUNK_SIZE);
        at::native::cpublas::brgemm(
            2 * L_i, N_tot, D, D, CHUNK_SIZE, CHUNK_SIZE, false, sc.u.s3.A_blk, sc.B_packed, sc.u.s3.C_blk);
        for (int64_t r = 0; r < L_i; ++r) {
          std::memcpy(
              sc.Aqk_f32 + (s_i + r) * CHUNK_SIZE, sc.u.s3.C_blk + r * CHUNK_SIZE, (N_j + r + 1) * sizeof(float));
          std::memcpy(
              sc.Akk_f32 + (s_i + r) * CHUNK_SIZE, sc.u.s3.C_blk + (L_i + r) * CHUNK_SIZE, (N_j + r) * sizeof(float));
        }
      } else {
        pack_vnni<scalar_t>(sc.B_packed, sc.B_tmp, N_j, D, D, CHUNK_SIZE);
        at::native::cpublas::brgemm(
            2 * L_i, N_j, D, D, CHUNK_SIZE, CHUNK_SIZE, false, sc.u.s3.A_blk, sc.B_packed, sc.u.s3.C_blk);
        for (int64_t r = 0; r < L_i; ++r) {
          std::memcpy(sc.Aqk_f32 + (s_i + r) * CHUNK_SIZE, sc.u.s3.C_blk + r * CHUNK_SIZE, N_j * sizeof(float));
          std::memcpy(sc.Akk_f32 + (s_i + r) * CHUNK_SIZE, sc.u.s3.C_blk + (L_i + r) * CHUNK_SIZE, N_j * sizeof(float));
        }
        kda_diag_exact_fallback<scalar_t, D, CHUNK_SIZE>(
            sc.Aqk_f32, sc.Akk_f32, sc.q_chunk, sc.k_chunk, sc.g_chunk, s_i, L_i);
      }
      prev_fast_diag = fast_diag;
    }

    // Step 4 & 5: Convert Aqk -> Aqk_out (lower incl. diag) and solve (I + L)^{-1} in FP32 -> sc.attn2 (BF16)
    {
      constexpr int CCOLS = CHUNK_SIZE / 16;
      static_assert(CCOLS == 4);
      for (int64_t row = 0; row < mb_size; ++row) {
        const __m512 vneg_beta = _mm512_set1_ps(-sc.beta_chunk[row]);
        float* __restrict__ akk_row = sc.Akk_f32 + row * CHUNK_SIZE;
        Unroll<CCOLS>{}([&](auto col) {
          const int len_qk = std::max(0, std::min((int)row + 1 - (int)col * 16, 16));
          const int len_kk = std::max(0, std::min((int)row - (int)col * 16, 16));
          __m512 vqk = _mm512_setzero_ps();
          if (len_qk > 0) {
            const __mmask16 m_qk = static_cast<__mmask16>((1u << len_qk) - 1u);
            vqk = _mm512_maskz_loadu_ps(m_qk, sc.Aqk_f32 + row * CHUNK_SIZE + col * 16);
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

      solve_tril_fp32_kernel<scalar_t, CHUNK_SIZE>::apply(sc.attn2, sc.Akk_f32, mb_size);
    }

    // Emit gl_out = exp(g_last) for inter-chunk state decay
    const float* __restrict__ g_last = sc.g_chunk + (mb_size - 1) * D;
    Unroll<COLS16>{}(
        [&](auto col) { _mm512_storeu_ps(gl_out + col * 16, _mm512_fexp_u20_ps(_mm512_loadu_ps(g_last + col * 16))); });

    // Step 6: Compute qg = q * exp(G) and k_beta_g = k * beta * exp(G) directly into VNNI2 sc.B_packed, then w = A @
    // k_beta_g. Reuses d_sub[r] = exp(G[r] - G[s_i]) from Step 3: exp(G[r]) = exp(G[s_i]) * d_sub[r].
    {
      const __m512i vzero = _mm512_setzero_si512();
      const int64_t num_sub_pad = padded_mb_size / BC;
      for (int64_t ci = 0; ci < num_sub_pad; ++ci) {
        const int64_t s_i = ci * BC;
        const bool has_d = (s_i < mb_size) && sub_has_d[ci];
        __m512 base_exp[COLS16];
        bool all_zero = (s_i >= mb_size);
        if (has_d) {
          const float* __restrict__ g_ref = sc.g_chunk + s_i * D;
          __m512 vmax_g = _mm512_set1_ps(-1e30f);
          Unroll<COLS16>{}([&](auto c) {
            __m512 vg = _mm512_loadu_ps(g_ref + c * 16);
            vmax_g = _mm512_max_ps(vmax_g, vg);
            base_exp[c] = _mm512_fexp_u20_ps(vg);
          });
          all_zero = (_mm512_reduce_max_ps(vmax_g) < -88.0f);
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
    // Reuses d_sub[r] = exp(G[r] - G[s_i]) from Step 3: exp(G_last - G[r]) = exp(G_last - G[s_i]) / d_sub[r].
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
      __m512 vmin_start = _mm512_setzero_ps();
      Unroll<COLS16>{}([&](auto kb) {
        __m512 vgl = _mm512_loadu_ps(g_last + kb * 16);
        vmax_end = _mm512_max_ps(vmax_end, _mm512_sub_ps(vgl, _mm512_loadu_ps(sc.g_chunk + end_r * D + kb * 16)));
        vmin_start = _mm512_min_ps(vmin_start, _mm512_sub_ps(vgl, _mm512_loadu_ps(sc.g_chunk + s_i * D + kb * 16)));
      });
      if (_mm512_reduce_max_ps(vmax_end) < -88.0f) {
        for (int kb = 0; kb < COLS16; ++kb) {
          scalar_t* __restrict__ kg_dst = kg_out + kb * 16 * CHUNK_SIZE + s_i;
          Unroll<16>{}(
              [&](auto k_i) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(kg_dst + k_i * CHUNK_SIZE), vzero256); });
        }
        continue;
      }
      const bool reuse_d = sub_fast_diag[mb] && (_mm512_reduce_min_ps(vmin_start) >= -kMaxDiagSpan);
      for (int kb = 0; kb < COLS16; ++kb) {
        const __m512 vgl = _mm512_loadu_ps(g_last + kb * 16);
        const __m512 vbase =
            reuse_d ? _mm512_fexp_u20_ps(_mm512_sub_ps(vgl, _mm512_loadu_ps(sc.g_chunk + s_i * D + kb * 16)))
                    : _mm512_setzero_ps();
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
#endif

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

#define DISPATCH_HEAD_DIM_CASE(launch_macro, hd) \
  case hd: {                                     \
    launch_macro(hd);                            \
    break;                                       \
  }

// [NB]: add new head_dim support here
#define DISPATCH_HEAD_DIM(dim, launch_macro)                 \
  switch (dim) {                                             \
    DISPATCH_HEAD_DIM_CASE(launch_macro, 64)                 \
    DISPATCH_HEAD_DIM_CASE(launch_macro, 128)                \
    default:                                                 \
      TORCH_CHECK(false, "Unexpected head dim size, ", dim); \
  }

#define LAUNCH_CHUNK_GATED_DELTA_RULE_FWD_WAVE(HD)                        \
  chunk_gated_delta_rule_fwd_intra_kernel_impl<scalar_t, HD, CHUNK_SIZE>( \
      wqg.data_ptr<scalar_t>(),                                           \
      u.data_ptr<scalar_t>(),                                             \
      Aqk.data_ptr<scalar_t>(),                                           \
      kg_T.data_ptr<scalar_t>(),                                          \
      g_last_exp.data_ptr<float>(),                                       \
      query.data_ptr<scalar_t>(),                                         \
      key.data_ptr<scalar_t>(),                                           \
      value.data_ptr<scalar_t>(),                                         \
      g_.data_ptr<float>(),                                               \
      beta.data_ptr<scalar_t>(),                                          \
      cu_seqlens_ptr,                                                     \
      wave_indices.data(),                                                \
      use_qk_l2norm_in_kernel,                                            \
      static_cast<float>(eps),                                            \
      H,                                                                  \
      Hv,                                                                 \
      wave_nt,                                                            \
      query.stride(1),                                                    \
      query.stride(2),                                                    \
      key.stride(1),                                                      \
      key.stride(2),                                                      \
      value.stride(1),                                                    \
      value.stride(2));                                                   \
  dispatch_chunk_fwd_inter_wave<scalar_t, HD, CHUNK_SIZE, false>(         \
      o.data_ptr<scalar_t>(),                                             \
      initial_state.data_ptr<float>(),                                    \
      initial_state.stride(0),                                            \
      initial_state_indices.data_ptr<int32_t>(),                          \
      wqg.data_ptr<scalar_t>(),                                           \
      u.data_ptr<scalar_t>(),                                             \
      Aqk.data_ptr<scalar_t>(),                                           \
      kg_T.data_ptr<scalar_t>(),                                          \
      g_last_exp.data_ptr<float>(),                                       \
      cu_seqlens_ptr,                                                     \
      wave_offsets.data(),                                                \
      w_start,                                                            \
      wave_chunks,                                                        \
      nullptr,                                                            \
      0,                                                                  \
      nullptr,                                                            \
      Hv,                                                                 \
      num_seqs,                                                           \
      o.stride(1),                                                        \
      o.stride(2));

// [NB]: Support only varlen inputs
//   B: packed batch dim of q/k/v (== 1)
//   num_seqs: number of variable-length sequences
//
//   query: [B, T, H, D]
//   key: [B, T, H, D]
//   value: [B, T, Hv, Dv]
//   g: [B, T, Hv] FP32
//   beta: [B, T, Hv]
//   initial_state: [num_seqs, Hv, Dv, D] FP32
//   cu_seqlens: [num_seqs + 1] INT32
//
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
    double eps = 1e-6) {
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
  TORCH_CHECK(D % 32 == 0, __func__, ": expect head_dim to be multiples of 32.");
  TORCH_CHECK(Dv % 32 == 0, __func__, ": expect head_dim_v to be multiples of 32.");
  TORCH_CHECK(D == Dv, __func__, ": expect head_dim to be equal to head_dim_v.");
  CHECK_INPUT_SHAPE_DTYPE<true>(query, {B, T, H, D}, at::kBFloat16);
  CHECK_INPUT_SHAPE_DTYPE<true>(key, {B, T, H, D}, at::kBFloat16);
  CHECK_INPUT_SHAPE_DTYPE<true>(value, {B, T, Hv, Dv}, at::kBFloat16);
  CHECK_INPUT_SHAPE_DTYPE<false>(g, {B, T, Hv}, at::kFloat);
  CHECK_INPUT_SHAPE_DTYPE<false>(beta, {B, T, Hv}, at::kBFloat16);
  CHECK_INPUT_SHAPE_DTYPE<false>(cu_seqlens, {num_seqs + 1}, at::kInt);
  CHECK_INPUT_SHAPE_DTYPE<false>(initial_state, {initial_state.size(0), Hv, Dv, D}, at::kFloat);
  CHECK_INPUT_SHAPE_DTYPE<false>(initial_state_indices, {num_seqs}, at::kInt);

  constexpr int CHUNK_SIZE = 64;

  at::Tensor o = at::empty({B, T, Hv, Dv}, query.options());
  const int32_t* cu_seqlens_ptr = cu_seqlens.data_ptr<int32_t>();
  const int32_t max_chunks = get_max_seq_chunks<CHUNK_SIZE>(cu_seqlens_ptr, num_seqs);
  if (T == 0 || num_seqs == 0 || max_chunks == 0) {
    return o;
  }

  // Choose wave_chunks aligned with num_threads / gcd(num_threads, H) for 100% intra load balance
  // while keeping temporary wave buffers L3-resident (~28-36 MB).
  const int64_t num_threads = at::get_num_threads();
  const int64_t h_step = num_threads / std::gcd(num_threads, H);
  const int32_t target_chunks =
      std::max<int32_t>(4, std::min<int32_t>(32, static_cast<int32_t>(512 / std::max<int64_t>(1, Hv))));
  int32_t wave_chunks = target_chunks;
  if (h_step <= 32) {
    wave_chunks = std::min<int32_t>(static_cast<int32_t>(div_up<int64_t>(target_chunks, h_step) * h_step), max_chunks);
  }
  std::vector<int32_t> wave_indices;
  std::vector<int32_t> wave_offsets;
  const int64_t first_wave_nt =
      prepare_wave_chunk_indices<CHUNK_SIZE>(cu_seqlens_ptr, num_seqs, 0, wave_chunks, wave_indices, wave_offsets);
  at::Tensor g_ = at::empty({first_wave_nt, Hv, CHUNK_SIZE}, g.options());
  at::Tensor wqg = at::empty({first_wave_nt, Hv, 2 * CHUNK_SIZE, D}, query.options());
  at::Tensor u = at::empty({first_wave_nt, Hv, CHUNK_SIZE, Dv}, query.options());
  at::Tensor Aqk = at::empty({first_wave_nt, Hv, CHUNK_SIZE, CHUNK_SIZE}, query.options());
  at::Tensor kg_T = at::empty({first_wave_nt, Hv, D, CHUNK_SIZE}, query.options());
  at::Tensor g_last_exp = at::empty({first_wave_nt, Hv}, g.options());

  for (int32_t w_start = 0; w_start < max_chunks; w_start += wave_chunks) {
    const int64_t wave_nt = (w_start == 0)
                                ? first_wave_nt
                                : prepare_wave_chunk_indices<CHUNK_SIZE>(
                                      cu_seqlens_ptr, num_seqs, w_start, wave_chunks, wave_indices, wave_offsets);
    if (wave_nt == 0) {
      continue;
    }
    chunk_local_cumsum_kernel_impl<float, CHUNK_SIZE>(
        g_.data_ptr<float>(), g.data_ptr<float>(), cu_seqlens_ptr, wave_indices.data(), Hv, wave_nt);

    AT_DISPATCH_REDUCED_FLOATING_TYPES(query.scalar_type(), "chunk_gated_delta_rule_cpu", [&] {
      DISPATCH_HEAD_DIM(D, LAUNCH_CHUNK_GATED_DELTA_RULE_FWD_WAVE);
    });
  }

  return o;
}

#define MAKE_KDA_PARAMS()                                                                                         \
  const kda_params<scalar_t, param_t> p {                                                                         \
    query.data_ptr<scalar_t>(), key.data_ptr<scalar_t>(), value.data_ptr<scalar_t>(), g.data_ptr<param_t>(),      \
        beta.data_ptr(), A_log_ptr, dt_bias_ptr, cu_seqlens_ptr, H, Hv, query.stride(1), query.stride(2),         \
        key.stride(1), key.stride(2), value.stride(1), value.stride(2), g.stride(1), g.stride(2), beta.stride(1), \
        beta.stride(2), lower_bound_val, scale_val, static_cast<float>(eps), beta_is_fp32, beta_is_raw,           \
        has_lower_bound, use_qk_l2norm_in_kernel                                                                  \
  }

#define LAUNCH_CHUNK_KDA_FWD_FUSED_KERNEL(HD)                         \
  MAKE_KDA_PARAMS();                                                  \
  chunk_kda_fwd_fused_kernel_impl<scalar_t, param_t, HD, CHUNK_SIZE>( \
      o.data_ptr<scalar_t>(),                                         \
      initial_state.data_ptr<float>(),                                \
      initial_state.stride(0),                                        \
      initial_state_indices.data_ptr<int32_t>(),                      \
      p,                                                              \
      track_state_ptr,                                                \
      track_slot_stride,                                              \
      track_chunk_idx_ptr,                                            \
      num_seqs,                                                       \
      o.stride(1),                                                    \
      o.stride(2));

#define LAUNCH_CHUNK_KDA_FWD_WAVE_KERNEL(HD)                          \
  MAKE_KDA_PARAMS();                                                  \
  chunk_kda_fwd_intra_kernel_impl<scalar_t, param_t, HD, CHUNK_SIZE>( \
      wqg.data_ptr<scalar_t>(),                                       \
      u.data_ptr<scalar_t>(),                                         \
      Aqk.data_ptr<scalar_t>(),                                       \
      kg_T.data_ptr<scalar_t>(),                                      \
      g_last_exp.data_ptr<float>(),                                   \
      p,                                                              \
      wave_indices.data(),                                            \
      wave_nt);                                                       \
  dispatch_chunk_fwd_inter_wave<scalar_t, HD, CHUNK_SIZE, true>(      \
      o.data_ptr<scalar_t>(),                                         \
      initial_state.data_ptr<float>(),                                \
      initial_state.stride(0),                                        \
      initial_state_indices.data_ptr<int32_t>(),                      \
      wqg.data_ptr<scalar_t>(),                                       \
      u.data_ptr<scalar_t>(),                                         \
      Aqk.data_ptr<scalar_t>(),                                       \
      kg_T.data_ptr<scalar_t>(),                                      \
      g_last_exp.data_ptr<float>(),                                   \
      cu_seqlens_ptr,                                                 \
      wave_offsets.data(),                                            \
      w_start,                                                        \
      wave_chunks,                                                    \
      track_state_ptr,                                                \
      track_slot_stride,                                              \
      track_chunk_idx_ptr,                                            \
      Hv,                                                             \
      num_seqs,                                                       \
      o.stride(1),                                                    \
      o.stride(2));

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
  TORCH_CHECK(D % 32 == 0, __func__, ": expect head_dim to be multiples of 32.");
  TORCH_CHECK(Dv % 32 == 0, __func__, ": expect head_dim_v to be multiples of 32.");
  TORCH_CHECK(D == Dv, __func__, ": expect head_dim to be equal to head_dim_v.");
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

  constexpr int CHUNK_SIZE = 64;
  const int32_t max_chunks = get_max_seq_chunks<CHUNK_SIZE>(cu_seqlens_ptr, num_seqs);
  if (max_chunks == 0) {
    o.zero_();
    return o;
  }

  at::Tensor A_log_float;
  const float* A_log_ptr = nullptr;
  if (A_log.has_value()) {
    CHECK_EQ(A_log->numel(), Hv);
    A_log_float = A_log->to(at::kFloat).contiguous();
    A_log_ptr = A_log_float.data_ptr<float>();
  }

  at::Tensor dt_bias_float;
  const float* dt_bias_ptr = nullptr;
  if (dt_bias.has_value()) {
    CHECK_EQ(dt_bias->numel(), Hv * D);
    dt_bias_float = dt_bias->to(at::kFloat).contiguous();
    dt_bias_ptr = dt_bias_float.data_ptr<float>();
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
  // Path A2 + B (Wave-Tiled + Dv-Split): caps wave buffer at <= 23.7 MB (below 32 MB glibc mmap threshold &
  // L2/L3-resident), saturates all threads on intra, and splits inter along Dv when that improves load balance.
  const bool use_fused = (num_tasks * 10 >= fused_max_per_thread * num_threads * 9) ||
                         (max_chunks < 4 && num_tasks * 4 >= num_threads * 3);
  if (use_fused) {
    CPU_DISPATCH_REDUCED_FLOATING_TYPES_EXT(
        query.scalar_type(), g.scalar_type(), [&] { DISPATCH_HEAD_DIM(D, LAUNCH_CHUNK_KDA_FWD_FUSED_KERNEL); });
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
    const int64_t first_wave_nt =
        prepare_wave_chunk_indices<CHUNK_SIZE>(cu_seqlens_ptr, num_seqs, 0, wave_chunks, wave_indices, wave_offsets);
    at::Tensor wqg = at::empty({first_wave_nt, Hv, 2 * CHUNK_SIZE, D}, query.options());
    at::Tensor u = at::empty({first_wave_nt, Hv, CHUNK_SIZE, Dv}, query.options());
    at::Tensor Aqk = at::empty({first_wave_nt, Hv, CHUNK_SIZE, CHUNK_SIZE}, query.options());
    at::Tensor kg_T = at::empty({first_wave_nt, Hv, D, CHUNK_SIZE}, query.options());
    at::Tensor g_last_exp = at::empty({first_wave_nt, Hv, D}, query.options().dtype(at::kFloat));

    for (int32_t w_start = 0; w_start < max_chunks; w_start += wave_chunks) {
      const int64_t wave_nt = (w_start == 0)
                                  ? first_wave_nt
                                  : prepare_wave_chunk_indices<CHUNK_SIZE>(
                                        cu_seqlens_ptr, num_seqs, w_start, wave_chunks, wave_indices, wave_offsets);
      if (wave_nt == 0) {
        continue;
      }
      CPU_DISPATCH_REDUCED_FLOATING_TYPES_EXT(
          query.scalar_type(), g.scalar_type(), [&] { DISPATCH_HEAD_DIM(D, LAUNCH_CHUNK_KDA_FWD_WAVE_KERNEL); });
    }
  }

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
  CHECK_INPUT_SHAPE_DTYPE<true>(k, {B, T, H, D}, q.scalar_type());
  CHECK_INPUT_SHAPE_DTYPE<true>(v, {B, T, Hv, Dv}, q.scalar_type());
  CHECK_DIM(1, initial_state_indices);
  CHECK_EQ(initial_state_indices.scalar_type(), at::kInt);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(initial_state_indices);
  CHECK_GE(initial_state_indices.size(0), num_seqs);
  CHECK_INPUT_SHAPE_DTYPE<true>(cu_seqlens, {num_seqs + 1}, at::kInt);
  CHECK_INPUT_SHAPE_DTYPE<true>(initial_state_source, {initial_state_source.size(0), Hv, D, Dv}, at::kFloat);
  CHECK_EQ(Hv % H, 0);
  CHECK_EQ(A_log.numel(), Hv);
  CHECK_EQ(a.numel(), total_tokens * Hv * (is_kda ? D : 1));
  CHECK_EQ(b.numel(), total_tokens * Hv);
  CHECK_EQ(dt_bias.numel(), Hv * (is_kda ? D : 1));
  CHECK_EQ(a.scalar_type(), q.scalar_type());
  CHECK_EQ(b.scalar_type(), q.scalar_type());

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
    const auto parents_type = retrieve_parent_token->scalar_type();
    TORCH_CHECK(
        parents_type == at::kInt || parents_type == at::kLong,
        "retrieve_parent_token must be int32 or int64, got ",
        parents_type);
    parents = retrieve_parent_token->to(at::kInt);
    CHECK_DIM(2, parents);
    CHECK_EQ(parents.size(0), num_seqs);
    TORCH_CHECK(parents.size(1) >= active_cache_steps, "retrieve_parent_token dim 1 is smaller than cache_steps");
    CHECK_INPUT_SHAPE_DTYPE<true>(parents, {num_seqs, parents.size(1)}, at::kInt);
    retrieve_parent_ptr = parents.data_ptr<int32_t>();
    retrieve_stride = parents.stride(0);
  }

  const int64_t q_strideT = B == 1 ? q.stride(1) : q.stride(0);
  const int64_t k_strideT = B == 1 ? k.stride(1) : k.stride(0);
  const int64_t v_strideT = B == 1 ? v.stride(1) : v.stride(0);
  // KDA matches Triton's [1, total_tokens, Hv, Dv] layout; GDN keeps [T, B, Hv, Dv] for legacy callers.
  at::Tensor core_attn_out = is_kda ? at::empty({B, T, Hv, Dv}, q.options()) : at::empty({T, B, Hv, Dv}, q.options());
  at::Tensor A_log_contig = A_log.contiguous();
  at::Tensor a_contig = a.contiguous();
  at::Tensor b_contig = b.contiguous();
  at::Tensor dt_bias_float = dt_bias.to(at::kFloat).contiguous();

  const bool has_lower_bound = lower_bound.has_value();
  const float lower_bound_val = has_lower_bound ? static_cast<float>(*lower_bound) : 0.0f;

  CPU_DISPATCH_REDUCED_FLOATING_TYPES_EXT(
      q.scalar_type(), A_log.scalar_type(), "fused_sigmoid_gating_delta_rule_update_kernel_impl", [&] {
        AT_DISPATCH_BOOL(is_kda, IS_KDA, [&] {
          fused_sigmoid_gating_delta_rule_update_kernel_impl<scalar_t, param_t, IS_KDA>(
              q.data_ptr<scalar_t>(),
              k.data_ptr<scalar_t>(),
              v.data_ptr<scalar_t>(),
              A_log_contig.data_ptr<param_t>(),
              a_contig.data_ptr<scalar_t>(),
              dt_bias_float.data_ptr<float>(),
              b_contig.data_ptr<scalar_t>(),
              initial_state_indices.data_ptr<int32_t>(),
              cu_seqlens_ptr,
              initial_state_source.data_ptr<float>(),
              core_attn_out.data_ptr<scalar_t>(),
              num_seqs,
              total_tokens,
              active_tokens,
              H,
              D,
              Hv,
              Dv,
              q_strideT,
              q.stride(2),
              k_strideT,
              k.stride(2),
              v_strideT,
              v.stride(2),
              initial_state_source.stride(0),
              use_qk_l2norm_in_kernel,
              softplus_threshold,
              has_lower_bound,
              lower_bound_val,
              disable_state_update,
              intermediate_ptr,
              intermediate_slot_stride,
              intermediate_step_stride,
              intermediate_indices_ptr,
              retrieve_parent_ptr,
              retrieve_stride,
              active_cache_steps);
        });
      });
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
  CHECK_CONTIGUOUS(a);
  CHECK_EQ(A_log.size(0), a.size(1));
  CHECK_EQ(A_log.size(0), dt_bias.size(0));
  int batch = a.size(0);
  int num_heads = a.size(1);
  CHECK_EQ(b.size(0), batch);
  CHECK_EQ(b.size(1), num_heads);
  at::Tensor out = at::empty({1, batch, num_heads}, a.options().dtype(at::kFloat));
  at::Tensor beta = at::empty({1, batch, num_heads}, b.options());
  CPU_DISPATCH_REDUCED_FLOATING_TYPES_EXT(a.scalar_type(), A_log.scalar_type(), "fused_gdn_gating_kernel", [&] {
    fused_gdn_gating_kernel_impl<scalar_t>(
        A_log.data_ptr<param_t>(),
        a.data_ptr<scalar_t>(),
        b.data_ptr<scalar_t>(),
        dt_bias.data_ptr<scalar_t>(),
        out.data_ptr<float>(),
        beta.data_ptr<scalar_t>(),
        batch,
        num_heads);
  });
  return std::make_tuple(out, beta);
}
