#include <cmath>
#include <limits>

#include "common.h"
#include "gemm.h"
#include "vec.h"
#include "weight_cache.h"
#include "workspace.h"

// [NB]: CPU mHC (Manifold-Constrained Hyper-Connections) Kernels
//
//  * Specialized for N = hc_mult = 4 (M_out = N * (2 + N) = 24 <= BLOCK_N = 32, NB = 1).
//    All 4x4 Sinkhorn, pre-mix, and post-mix loops are statically unrolled.
//
//  * `mhc_pre_cpu` / `mhc_fused_post_pre_cpu` dispatch across 3 regimes by num_tokens:
//    - Path A (num_tokens >= 128, BF16, AVX-512/AMX):
//        BF16x2 compensated AMX-BF16 BRGEMM using VNNI-2 packed fn (hi + lo parts)
//        to preserve FP32 accuracy. Token-parallel in BLOCK_M=32 tiles with zero barrier;
//        fused path computes cur_residual[tb:tb+m_blk] and feeds it to BRGEMM while L2-hot.
//    - Path B (16 < num_tokens < 128, or FP32):
//        Token-parallel AVX-512 4-token x 4-row register-tiled GEMM reusing fn loads
//        across 4 tokens, with sqrsum fused into the first row block (zero barrier).
//    - Path C (num_tokens <= 16, decode):
//        Split-K (mhc_pre) / Split-H (mhc_fused_post_pre) across threads to utilize all
//        cores at small batch sizes (D = 4 * hidden_size is 16K-24K), followed by
//        per-token partial reduction + Sinkhorn + mix/norm.
//
//  * mhc_post_cpu:
//    - Direct single-thread loop for tiny decode tensors (num_tokens * D <= 65536).
//    - Token-parallel for num_tokens > 16; H-split across threads for small batches.
//

#if defined(CPU_CAPABILITY_AVX512)

namespace {

// Fixed token thresholds decoupled from thread count for deterministic behavior
// and consistent perf across core counts.
constexpr int64_t kHcMult = 4;
constexpr int64_t kHcMult3 = kHcMult * (2 + kHcMult);
constexpr int64_t kSplitKMaxTokens = 16;
constexpr int64_t kAmxMinTokens = 128;

inline void split_range(int64_t n, int64_t n_splits, int64_t sp, int64_t& begin, int64_t& end) {
  const int64_t base = n / n_splits;
  const int64_t rem = n % n_splits;
  begin = sp * base + std::min(sp, rem);
  end = begin + base + (sp < rem ? 1 : 0);
}

inline float fast_sigmoid_scalar(float x) {
  return 1.0f / (1.0f + std::exp(-x));
}

// Compute sum of squares for a single token [0, D).
template <typename scalar_t>
inline float compute_sqrsum_1token(const scalar_t* __restrict__ x, int64_t D) {
  using fVec = at::vec::Vectorized<float>;
  constexpr int64_t kVec = 2 * fVec::size();
  fVec vsum0(0.0f), vsum1(0.0f);
  int64_t k = 0;
  for (; k <= D - kVec; k += kVec) {
    auto [vx0, vx1] = load_float_vec2(x + k);
    vsum0 += vx0 * vx0;
    vsum1 += vx1 * vx1;
  }
  float sq = vec_reduce_sum(vsum0 + vsum1);
  for (; k < D; ++k) {
    float xv = static_cast<float>(x[k]);
    sq += xv * xv;
  }
  return sq;
}

// [NB]: Pack FP32 fn weight into BF16x2 compensated VNNI-2 layout for AMX-BF16 BRGEMM.
//
//   from [M_out, D]                   float32  (M_out = 24, D = 4 * hidden_size, e.g. 16384 / 20480)
//   to   [2, NB, D / 2, BLOCK_N, 2]   bfloat16 (BLOCK_N = 32, NB = div_up(24, 32) = 1, N padded 24 -> 32)
//
//   part 0 (hi): bf16(fn)                -- primary BF16 weight in VNNI-2 format
//   part 1 (lo): bf16(fn - float(hi))    -- error-compensation residual for FP32-like accuracy
//
//   AMX BRGEMM computes C = A @ hi + A @ lo with two bf16 tile accumulations into FP32 C.
inline void
pack_mhc_fn_bf16x2_impl(const float* __restrict__ fn, at::BFloat16* __restrict__ packed, int64_t M_out, int64_t D) {
  constexpr int64_t BLOCK_N = block_size_n();
  const int64_t NB = div_up<int64_t>(M_out, BLOCK_N);
  const int64_t K2 = D / 2;
  const int64_t part_stride = NB * K2 * BLOCK_N * 2;
  at::BFloat16* __restrict__ packed_hi = packed;
  at::BFloat16* __restrict__ packed_lo = packed + part_stride;

  const int64_t total_tasks = NB * K2;
  at::parallel_for(0, total_tasks, 0, [&](int64_t begin, int64_t end) {
    for (int64_t task = begin; task < end; ++task) {
      const int64_t nb = task / K2;
      const int64_t k2 = task % K2;
      const int64_t n_base = nb * BLOCK_N;
      const int64_t n_valid = std::min<int64_t>(BLOCK_N, M_out - n_base);
      const int64_t k = k2 * 2;
      at::BFloat16* dst_hi = packed_hi + (nb * K2 + k2) * BLOCK_N * 2;
      at::BFloat16* dst_lo = packed_lo + (nb * K2 + k2) * BLOCK_N * 2;

      int64_t n = 0;
      for (; n < n_valid; ++n) {
        const float* row = fn + (n_base + n) * D + k;
        Unroll<2>{}([&](auto d) {
          const float v = row[d];
          const at::BFloat16 hi = static_cast<at::BFloat16>(v);
          const at::BFloat16 lo = static_cast<at::BFloat16>(v - static_cast<float>(hi));
          dst_hi[n * 2 + d] = hi;
          dst_lo[n * 2 + d] = lo;
        });
      }
      for (; n < BLOCK_N; ++n) {
        dst_hi[n * 2 + 0] = at::BFloat16(0.0f);
        dst_hi[n * 2 + 1] = at::BFloat16(0.0f);
        dst_lo[n * 2 + 0] = at::BFloat16(0.0f);
        dst_lo[n * 2 + 1] = at::BFloat16(0.0f);
      }
    }
  });
}

// Execute AMX-BF16 BRGEMM for a block of M_blk <= block_size_m() tokens against
// BF16x2 VNNI-packed fn, writing [M_blk, N_pad] fp32 results into Ctmp.
inline void amx_gemm_bf16x2_block(
    const at::BFloat16* __restrict__ A,
    const at::BFloat16* __restrict__ packed,
    float* __restrict__ Ctmp,
    int64_t M_blk,
    int64_t M_out,
    int64_t D,
    int64_t ldc) {
  constexpr int64_t BLOCK_N = block_size_n();
  const int64_t NB = div_up<int64_t>(M_out, BLOCK_N);
  const int64_t nb_stride = (D / 2) * BLOCK_N * 2;
  const int64_t part_stride = NB * nb_stride;
  const at::BFloat16* packed_hi = packed;
  const at::BFloat16* packed_lo = packed + part_stride;

  for (int64_t nb = 0; nb < NB; ++nb) {
    const at::BFloat16* B_hi = packed_hi + nb * nb_stride;
    const at::BFloat16* B_lo = packed_lo + nb * nb_stride;
    float* C_nb = Ctmp + nb * BLOCK_N;
    at::native::cpublas::brgemm(M_blk, BLOCK_N, D, D, BLOCK_N, ldc, /*add_C=*/false, A, B_hi, C_nb);
    at::native::cpublas::brgemm(M_blk, BLOCK_N, D, D, BLOCK_N, ldc, /*add_C=*/true, A, B_lo, C_nb);
  }
}

template <typename scalar_t>
inline __m512 load16_fp32(const scalar_t* ptr) {
  if constexpr (std::is_same_v<scalar_t, at::BFloat16>) {
    return CVT_BF16_TO_FP32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr)));
  } else {
    return _mm512_loadu_ps(ptr);
  }
}

// Compute partial GEMM (x @ fn^T) and sum-of-squares over K-range [k_begin, k_end)
// for a single token.
template <typename scalar_t>
inline void gemm_sqrsum_1token_kslice(
    const scalar_t* __restrict__ x,
    const float* __restrict__ fn,
    int64_t D,
    int64_t M_out,
    int64_t k_begin,
    int64_t k_end,
    float* __restrict__ out_mul,
    float& out_sqrsum) {
  constexpr int64_t kTileK = 512;
  constexpr int64_t kVec32 = 32;
  constexpr int kRows = 6;

  for (int64_t j = 0; j < M_out; ++j) {
    out_mul[j] = 0.0f;
  }
  float sqrsum = 0.0f;

  for (int64_t kb = k_begin; kb < k_end; kb += kTileK) {
    const int64_t ke = std::min(kb + kTileK, k_end);
    int64_t j = 0;

    auto run_row_block = [&](int64_t j_base, auto compute_sq_tag) {
      constexpr bool kDoSq = decltype(compute_sq_tag)::value;
      __m512 vsum2_0 = _mm512_setzero_ps();
      __m512 vsum2_1 = _mm512_setzero_ps();
      __m512 acc0[kRows], acc1[kRows];
      const float* fn_rows[kRows];
      Unroll<kRows>{}([&](auto r) {
        acc0[r] = _mm512_setzero_ps();
        acc1[r] = _mm512_setzero_ps();
        fn_rows[r] = fn + (j_base + r) * D;
      });

      int64_t k = kb;
      for (; k <= ke - kVec32; k += kVec32) {
        auto [vx0, vx1] = load_float_vec2(x + k);
        __m512 x0 = __m512(vx0);
        __m512 x1 = __m512(vx1);
        if constexpr (kDoSq) {
          vsum2_0 = _mm512_fmadd_ps(x0, x0, vsum2_0);
          vsum2_1 = _mm512_fmadd_ps(x1, x1, vsum2_1);
        }
        Unroll<kRows>{}([&](auto r) {
          acc0[r] = _mm512_fmadd_ps(x0, _mm512_loadu_ps(fn_rows[r] + k), acc0[r]);
          acc1[r] = _mm512_fmadd_ps(x1, _mm512_loadu_ps(fn_rows[r] + k + 16), acc1[r]);
        });
      }
      if constexpr (kDoSq) {
        sqrsum += _mm512_reduce_add_ps(_mm512_add_ps(vsum2_0, vsum2_1));
      }
      Unroll<kRows>{}([&](auto r) { out_mul[j_base + r] += _mm512_reduce_add_ps(_mm512_add_ps(acc0[r], acc1[r])); });
      for (; k < ke; ++k) {
        const float xv = static_cast<float>(x[k]);
        if constexpr (kDoSq) {
          sqrsum += xv * xv;
        }
        Unroll<kRows>{}([&](auto r) { out_mul[j_base + r] += xv * fn_rows[r][k]; });
      }
    };

    if (M_out >= kRows) {
      run_row_block(0, std::true_type{});
      j = kRows;
    } else {
      sqrsum += compute_sqrsum_1token(x + kb, ke - kb);
    }

    for (; j <= M_out - kRows; j += kRows) {
      run_row_block(j, std::false_type{});
    }

    for (; j < M_out; ++j) {
      __m512 a0 = _mm512_setzero_ps();
      __m512 a1 = _mm512_setzero_ps();
      const float* fnj = fn + j * D;
      int64_t k = kb;
      for (; k <= ke - kVec32; k += kVec32) {
        auto [vx0, vx1] = load_float_vec2(x + k);
        a0 = _mm512_fmadd_ps(__m512(vx0), _mm512_loadu_ps(fnj + k), a0);
        a1 = _mm512_fmadd_ps(__m512(vx1), _mm512_loadu_ps(fnj + k + 16), a1);
      }
      float s = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
      for (; k < ke; ++k) {
        s += static_cast<float>(x[k]) * fnj[k];
      }
      out_mul[j] += s;
    }
  }
  out_sqrsum = sqrsum;
}

// Compute GEMM (x @ fn^T) and sum-of-squares for 4 consecutive tokens,
// reusing each fn cache line 4x in AVX-512 registers.
template <typename scalar_t>
inline void gemm_sqrsum_4tokens(
    const scalar_t* __restrict__ x_base,
    const float* __restrict__ fn,
    int64_t D,
    int64_t M_out,
    float* __restrict__ out_mul,  // [4, M_out]
    float* __restrict__ out_sqrsum) {
  constexpr int64_t kTileK = 512;
  constexpr int64_t kVec16 = 16;
  constexpr int kB = 4;
  constexpr int kR = 4;

  Unroll<kB>{}([&](auto b) {
    out_sqrsum[b] = 0.0f;
    for (int64_t j = 0; j < M_out; ++j) {
      out_mul[b * M_out + j] = 0.0f;
    }
  });

  const scalar_t* xp[kB];
  Unroll<kB>{}([&](auto b) { xp[b] = x_base + b * D; });

  for (int64_t kb = 0; kb < D; kb += kTileK) {
    const int64_t ke = std::min(kb + kTileK, D);
    int64_t j = 0;

    auto run_4x4 = [&](int64_t j_base, auto compute_sq_tag) {
      constexpr bool kDoSq = decltype(compute_sq_tag)::value;
      __m512 vsq[kB];
      __m512 acc[kB][kR];
      const float* fn_r[kR];
      Unroll<kB>{}([&](auto b) {
        if constexpr (kDoSq) {
          vsq[b] = _mm512_setzero_ps();
        }
        Unroll<kR>{}([&](auto r) { acc[b][r] = _mm512_setzero_ps(); });
      });
      Unroll<kR>{}([&](auto r) { fn_r[r] = fn + (j_base + r) * D; });

      int64_t k = kb;
      for (; k <= ke - kVec16; k += kVec16) {
        __m512 xv[kB];
        Unroll<kB>{}([&](auto b) {
          xv[b] = load16_fp32(xp[b] + k);
          if constexpr (kDoSq) {
            vsq[b] = _mm512_fmadd_ps(xv[b], xv[b], vsq[b]);
          }
        });
        Unroll<kR>{}([&](auto r) {
          __m512 fr = _mm512_loadu_ps(fn_r[r] + k);
          Unroll<kB>{}([&](auto b) { acc[b][r] = _mm512_fmadd_ps(xv[b], fr, acc[b][r]); });
        });
      }
      Unroll<kB>{}([&](auto b) {
        if constexpr (kDoSq) {
          out_sqrsum[b] += _mm512_reduce_add_ps(vsq[b]);
        }
        Unroll<kR>{}([&](auto r) { out_mul[b * M_out + j_base + r] += _mm512_reduce_add_ps(acc[b][r]); });
      });
      for (; k < ke; ++k) {
        float xval[kB];
        Unroll<kB>{}([&](auto b) {
          xval[b] = static_cast<float>(xp[b][k]);
          if constexpr (kDoSq) {
            out_sqrsum[b] += xval[b] * xval[b];
          }
        });
        Unroll<kR>{}([&](auto r) {
          const float fv = fn_r[r][k];
          Unroll<kB>{}([&](auto b) { out_mul[b * M_out + j_base + r] += xval[b] * fv; });
        });
      }
    };

    if (M_out >= kR) {
      run_4x4(0, std::true_type{});
      j = kR;
    } else {
      Unroll<kB>{}([&](auto b) {
        gemm_sqrsum_1token_kslice(x_base + b * D, fn, D, M_out, kb, ke, out_mul + b * M_out, out_sqrsum[b]);
      });
      continue;
    }

    for (; j <= M_out - kR; j += kR) {
      run_4x4(j, std::false_type{});
    }

    for (; j < M_out; ++j) {
      __m512 a[kB];
      Unroll<kB>{}([&](auto b) { a[b] = _mm512_setzero_ps(); });
      const float* fnj = fn + j * D;
      int64_t k = kb;
      for (; k <= ke - kVec16; k += kVec16) {
        __m512 f = _mm512_loadu_ps(fnj + k);
        Unroll<kB>{}([&](auto b) { a[b] = _mm512_fmadd_ps(load16_fp32(xp[b] + k), f, a[b]); });
      }
      Unroll<kB>{}([&](auto b) { out_mul[b * M_out + j] += _mm512_reduce_add_ps(a[b]); });
      for (; k < ke; ++k) {
        const float fv = fnj[k];
        Unroll<kB>{}([&](auto b) { out_mul[b * M_out + j] += static_cast<float>(xp[b][k]) * fv; });
      }
    }
  }
}

template <typename mix_t = float>
inline void split_and_sinkhorn_scaled(
    const mix_t* __restrict__ gemm_out,
    float s0,
    float s1,
    float s2,
    const float* __restrict__ hc_base,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float hc_post_mult_value,
    int64_t sinkhorn_repeat,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out) {
  Unroll<kHcMult>{}([&](auto j) {
    pre_out[j] = fast_sigmoid_scalar(static_cast<float>(gemm_out[j]) * s0 + hc_base[j]) + hc_pre_eps;
    post_out[j] =
        hc_post_mult_value * fast_sigmoid_scalar(static_cast<float>(gemm_out[kHcMult + j]) * s1 + hc_base[kHcMult + j]);
  });

  float cm[kHcMult][kHcMult];
  Unroll<kHcMult>{}([&](auto r) {
    float rmax = -std::numeric_limits<float>::infinity();
    Unroll<kHcMult>{}([&](auto c) {
      const int idx = 2 * kHcMult + r * kHcMult + c;
      cm[r][c] = static_cast<float>(gemm_out[idx]) * s2 + hc_base[idx];
      rmax = std::max(rmax, cm[r][c]);
    });
    float rsum = 0.0f;
    Unroll<kHcMult>{}([&](auto c) {
      cm[r][c] = std::exp(cm[r][c] - rmax);
      rsum += cm[r][c];
    });
    const float inv_rsum = 1.0f / rsum;
    Unroll<kHcMult>{}([&](auto c) { cm[r][c] = cm[r][c] * inv_rsum + hc_sinkhorn_eps; });
  });

  auto col_norm = [&]() {
    Unroll<kHcMult>{}([&](auto c) {
      const float inv_csum = 1.0f / (cm[0][c] + cm[1][c] + cm[2][c] + cm[3][c] + hc_sinkhorn_eps);
      Unroll<kHcMult>{}([&](auto r) { cm[r][c] *= inv_csum; });
    });
  };
  auto row_norm = [&]() {
    Unroll<kHcMult>{}([&](auto r) {
      const float inv_rsum = 1.0f / (cm[r][0] + cm[r][1] + cm[r][2] + cm[r][3] + hc_sinkhorn_eps);
      Unroll<kHcMult>{}([&](auto c) { cm[r][c] *= inv_rsum; });
    });
  };

  col_norm();
  for (int64_t iter = 1; iter < sinkhorn_repeat; ++iter) {
    row_norm();
    col_norm();
  }

  Unroll<kHcMult>{}([&](auto r) { Unroll<kHcMult>{}([&](auto c) { comb_out[r * kHcMult + c] = cm[r][c]; }); });
}

inline void split_and_sinkhorn(
    const float* __restrict__ gemm_out,
    float sqrsum,
    int64_t D,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float rms_eps,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float hc_post_mult_value,
    int64_t sinkhorn_repeat,
    bool eps_outside_sqrt,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out) {
  const float mean_sq = sqrsum / static_cast<float>(D);
  const float inv_rms =
      eps_outside_sqrt ? (1.0f / (std::sqrt(mean_sq) + rms_eps)) : (1.0f / std::sqrt(mean_sq + rms_eps));
  split_and_sinkhorn_scaled(
      gemm_out,
      inv_rms * hc_scale[0],
      inv_rms * hc_scale[1],
      inv_rms * hc_scale[2],
      hc_base,
      hc_pre_eps,
      hc_sinkhorn_eps,
      hc_post_mult_value,
      sinkhorn_repeat,
      pre_out,
      post_out,
      comb_out);
}

template <typename scalar_t, typename norm_w_t, bool HAS_OUT_NORM>
inline void mix_and_out_norm(
    const scalar_t* __restrict__ res_t,
    const float* __restrict__ pre,
    int64_t H,
    const norm_w_t* __restrict__ norm_weight,
    float norm_eps,
    scalar_t* __restrict__ layer_out,
    float* __restrict__ scratch_buf) {
  using fVec = at::vec::Vectorized<float>;
  constexpr int64_t kVec = 2 * fVec::size();

  fVec vsum2_0(0.0f), vsum2_1(0.0f);
  float sum2 = 0.0f;
  int64_t h = 0;

  const fVec p0(pre[0]), p1(pre[1]), p2(pre[2]), p3(pre[3]);
  const scalar_t* r0 = res_t + 0 * H;
  const scalar_t* r1 = res_t + 1 * H;
  const scalar_t* r2 = res_t + 2 * H;
  const scalar_t* r3 = res_t + 3 * H;
  for (; h <= H - kVec; h += kVec) {
    auto [a0, b0] = load_float_vec2(r0 + h);
    auto [a1, b1] = load_float_vec2(r1 + h);
    auto [a2, b2] = load_float_vec2(r2 + h);
    auto [a3, b3] = load_float_vec2(r3 + h);
    fVec y0 = p0 * a0 + p1 * a1 + p2 * a2 + p3 * a3;
    fVec y1 = p0 * b0 + p1 * b1 + p2 * b2 + p3 * b3;
    if constexpr (HAS_OUT_NORM) {
      vsum2_0 += y0 * y0;
      vsum2_1 += y1 * y1;
      y0.store(scratch_buf + h);
      y1.store(scratch_buf + h + fVec::size());
    } else {
      store_float_vec2(layer_out + h, y0, y1);
    }
  }
  if constexpr (HAS_OUT_NORM) {
    sum2 += vec_reduce_sum(vsum2_0 + vsum2_1);
  }
  for (; h < H; ++h) {
    const float y = pre[0] * static_cast<float>(r0[h]) + pre[1] * static_cast<float>(r1[h]) +
                    pre[2] * static_cast<float>(r2[h]) + pre[3] * static_cast<float>(r3[h]);
    if constexpr (HAS_OUT_NORM) {
      sum2 += y * y;
      scratch_buf[h] = y;
    } else {
      layer_out[h] = static_cast<scalar_t>(y);
    }
  }

  if constexpr (HAS_OUT_NORM) {
    const float rsqrt_norm = 1.0f / std::sqrt(sum2 / static_cast<float>(H) + norm_eps);
    const fVec vscale(rsqrt_norm);
    h = 0;
    for (; h <= H - kVec; h += kVec) {
      fVec y0 = fVec::loadu(scratch_buf + h);
      fVec y1 = fVec::loadu(scratch_buf + h + fVec::size());
      auto [w0, w1] = load_float_vec2(norm_weight + h);
      store_float_vec2(layer_out + h, y0 * vscale * w0, y1 * vscale * w1);
    }
    for (; h < H; ++h) {
      layer_out[h] = static_cast<scalar_t>(scratch_buf[h] * rsqrt_norm * static_cast<float>(norm_weight[h]));
    }
  }
}

template <typename scalar_t, bool COMPUTE_SQRSUM = false>
inline float mhc_post_token_slice(
    const scalar_t* __restrict__ x_t,
    const scalar_t* __restrict__ res_t,
    const float* __restrict__ post_t,
    const float* __restrict__ comb_t,
    scalar_t* __restrict__ out_t,
    int64_t H,
    int64_t h_begin,
    int64_t h_end) {
  using fVec = at::vec::Vectorized<float>;
  constexpr int64_t kVec = 2 * fVec::size();

  fVec vsq0(0.0f), vsq1(0.0f);
  float sq_scalar = 0.0f;

  const scalar_t* r[kHcMult];
  scalar_t* o[kHcMult];
  fVec vp[kHcMult];
  fVec c[kHcMult][kHcMult];
  Unroll<kHcMult>{}([&](auto i) {
    r[i] = res_t + i * H;
    o[i] = out_t + i * H;
    vp[i] = fVec(post_t[i]);
    Unroll<kHcMult>{}([&](auto j) { c[i][j] = fVec(comb_t[i * kHcMult + j]); });
  });

  int64_t h = h_begin;
  for (; h <= h_end - kVec; h += kVec) {
    auto [x0, x1] = load_float_vec2(x_t + h);
    fVec ra[kHcMult], rb[kHcMult];
    Unroll<kHcMult>{}([&](auto i) { std::tie(ra[i], rb[i]) = load_float_vec2(r[i] + h); });

    Unroll<kHcMult>{}([&](auto j) {
      fVec y0 = vp[j] * x0 + c[0][j] * ra[0] + c[1][j] * ra[1] + c[2][j] * ra[2] + c[3][j] * ra[3];
      fVec y1 = vp[j] * x1 + c[0][j] * rb[0] + c[1][j] * rb[1] + c[2][j] * rb[2] + c[3][j] * rb[3];
      store_float_vec2(o[j] + h, y0, y1);
      if constexpr (COMPUTE_SQRSUM) {
        // Match unfused precision: compute sqrsum on the written scalar_t values.
        auto [qa, qb] = load_float_vec2(o[j] + h);
        vsq0 += qa * qa;
        vsq1 += qb * qb;
      }
    });
  }

  if constexpr (COMPUTE_SQRSUM) {
    sq_scalar += vec_reduce_sum(vsq0 + vsq1);
  }

  for (; h < h_end; ++h) {
    const float xv = static_cast<float>(x_t[h]);
    float rv[kHcMult];
    Unroll<kHcMult>{}([&](auto i) { rv[i] = static_cast<float>(r[i][h]); });
    Unroll<kHcMult>{}([&](auto j) {
      const scalar_t q = static_cast<scalar_t>(
          post_t[j] * xv + comb_t[0 * kHcMult + j] * rv[0] + comb_t[1 * kHcMult + j] * rv[1] +
          comb_t[2 * kHcMult + j] * rv[2] + comb_t[3 * kHcMult + j] * rv[3]);
      o[j][h] = q;
      if constexpr (COMPUTE_SQRSUM) {
        const float qf = static_cast<float>(q);
        sq_scalar += qf * qf;
      }
    });
  }
  return sq_scalar;
}

template <typename scalar_t, typename norm_w_t, bool HAS_OUT_NORM, bool DO_COMBINE = true>
void mhc_pre_kernel_impl(
    const scalar_t* __restrict__ residual,
    const float* __restrict__ fn,
    const at::BFloat16* __restrict__ fn_packed,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    const norm_w_t* __restrict__ norm_weight,
    float* __restrict__ pre_mix,
    float* __restrict__ post_mix,
    float* __restrict__ comb_mix,
    scalar_t* __restrict__ layer_input,
    int64_t num_tokens,
    int64_t H,
    float rms_eps,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float hc_post_mult_value,
    int64_t sinkhorn_repeat,
    float norm_eps,
    bool eps_outside_sqrt) {
  const int64_t D = kHcMult * H;
  const int64_t nth = at::get_num_threads();
  const int64_t scratch_stride = div_up<int64_t>(H, 16) * 16;

  // Path A: Large-batch AMX-BF16 (BF16x2 compensated weights, zero barrier).
  if constexpr (std::is_same_v<scalar_t, at::BFloat16>) {
    if (fn_packed != nullptr && num_tokens >= kAmxMinTokens && (D % 2 == 0)) {
      constexpr int64_t BLOCK_M = block_size_m();
      constexpr int64_t BLOCK_N = block_size_n();
      static_assert(kHcMult3 <= BLOCK_N);

      cpu::Workspace ws;
      float* scratch_base = nullptr;
      if constexpr (DO_COMBINE && HAS_OUT_NORM) {
        scratch_base = ws.alloc<float>(nth * scratch_stride);
      }

      at::parallel_for(0, num_tokens, 0, [&](int64_t t_begin, int64_t t_end) {
        alignas(64) float c_buf[BLOCK_M * BLOCK_N];
        float pre_buf[kHcMult];
        float* scratch_ptr =
            (DO_COMBINE && HAS_OUT_NORM) ? (scratch_base + get_thread_num() * scratch_stride) : nullptr;

        for (int64_t tb = t_begin; tb < t_end; tb += BLOCK_M) {
          const int64_t m_blk = std::min<int64_t>(BLOCK_M, t_end - tb);
          amx_gemm_bf16x2_block(residual + tb * D, fn_packed, c_buf, m_blk, kHcMult3, D, BLOCK_N);
          for (int64_t b = 0; b < m_blk; ++b) {
            const int64_t t = tb + b;
            const float sqrsum = compute_sqrsum_1token(residual + t * D, D);
            float* pre_dst = DO_COMBINE ? pre_buf : (pre_mix + t * kHcMult);
            split_and_sinkhorn(
                c_buf + b * BLOCK_N,
                sqrsum,
                D,
                hc_scale,
                hc_base,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
                eps_outside_sqrt,
                pre_dst,
                post_mix + t * kHcMult,
                comb_mix + t * kHcMult * kHcMult);
            if constexpr (DO_COMBINE) {
              mix_and_out_norm<scalar_t, norm_w_t, HAS_OUT_NORM>(
                  residual + t * D, pre_dst, H, norm_weight, norm_eps, layer_input + t * H, scratch_ptr);
            }
          }
        }
        at::native::cpublas::brgemm_release();
      });
      return;
    }
  }

  // Path B: Medium/large batch AVX-512 token-parallel (zero barrier, 4-token weight reuse).
  if (num_tokens > kSplitKMaxTokens || D < 512 || nth == 1) {
    cpu::Workspace ws;
    float* scratch_base = nullptr;
    if constexpr (DO_COMBINE && HAS_OUT_NORM) {
      scratch_base = ws.alloc<float>(nth * scratch_stride);
    }

    at::parallel_for(0, num_tokens, 0, [&](int64_t t_begin, int64_t t_end) {
      float gemm_buf[4 * kHcMult3];
      float pre_buf[kHcMult];
      float* scratch_ptr = (DO_COMBINE && HAS_OUT_NORM) ? (scratch_base + get_thread_num() * scratch_stride) : nullptr;

      int64_t t = t_begin;
      for (; t <= t_end - 4; t += 4) {
        float sqrsums[4];
        gemm_sqrsum_4tokens(residual + t * D, fn, D, kHcMult3, gemm_buf, sqrsums);
        Unroll<4>{}([&](auto b) {
          const int64_t tb = t + b;
          float* pre_dst = DO_COMBINE ? pre_buf : (pre_mix + tb * kHcMult);
          split_and_sinkhorn(
              gemm_buf + b * kHcMult3,
              sqrsums[b],
              D,
              hc_scale,
              hc_base,
              rms_eps,
              hc_pre_eps,
              hc_sinkhorn_eps,
              hc_post_mult_value,
              sinkhorn_repeat,
              eps_outside_sqrt,
              pre_dst,
              post_mix + tb * kHcMult,
              comb_mix + tb * kHcMult * kHcMult);
          if constexpr (DO_COMBINE) {
            mix_and_out_norm<scalar_t, norm_w_t, HAS_OUT_NORM>(
                residual + tb * D, pre_dst, H, norm_weight, norm_eps, layer_input + tb * H, scratch_ptr);
          }
        });
      }

      for (; t < t_end; ++t) {
        float sqrsum = 0.0f;
        gemm_sqrsum_1token_kslice(residual + t * D, fn, D, kHcMult3, 0, D, gemm_buf, sqrsum);
        float* pre_dst = DO_COMBINE ? pre_buf : (pre_mix + t * kHcMult);
        split_and_sinkhorn(
            gemm_buf,
            sqrsum,
            D,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            eps_outside_sqrt,
            pre_dst,
            post_mix + t * kHcMult,
            comb_mix + t * kHcMult * kHcMult);
        if constexpr (DO_COMBINE) {
          mix_and_out_norm<scalar_t, norm_w_t, HAS_OUT_NORM>(
              residual + t * D, pre_dst, H, norm_weight, norm_eps, layer_input + t * H, scratch_ptr);
        }
      }
    });
    return;
  }

  // Path C: Small-batch decode (num_tokens <= kSplitKMaxTokens): Split-K reduction.
  const int64_t max_splits = std::max<int64_t>(1, D / 256);
  const int64_t n_splits = std::min(max_splits, div_up(nth, num_tokens));
  const int64_t total_tasks = num_tokens * n_splits;
  const int64_t partial_stride = div_up<int64_t>(kHcMult3 + 1, 16) * 16;
  const int64_t num_k32 = div_up<int64_t>(D, 32);

  cpu::Workspace ws;
  size_t off_scratch = 0;
  if constexpr (DO_COMBINE && HAS_OUT_NORM) {
    off_scratch = ws.reserve<float>(nth * scratch_stride);
  }
  const size_t off_partials = ws.reserve<float>(total_tasks * partial_stride);
  ws.allocate();
  float* scratch_base = (DO_COMBINE && HAS_OUT_NORM) ? ws.ptr<float>(off_scratch) : nullptr;
  float* partials_ptr = ws.ptr<float>(off_partials);

  at::parallel_for(0, total_tasks, 0, [&](int64_t task_begin, int64_t task_end) {
    for (int64_t task = task_begin; task < task_end; ++task) {
      const int64_t t = task / n_splits;
      const int64_t sp = task % n_splits;
      int64_t c_begin = 0, c_end = 0;
      split_range(num_k32, n_splits, sp, c_begin, c_end);
      const int64_t k_begin = std::min(c_begin * 32, D);
      const int64_t k_end = std::min(c_end * 32, D);
      float* dst = partials_ptr + task * partial_stride;
      float sq = 0.0f;
      gemm_sqrsum_1token_kslice(residual + t * D, fn, D, kHcMult3, k_begin, k_end, dst, sq);
      dst[kHcMult3] = sq;
    }
  });

  at::parallel_for(0, num_tokens, 0, [&](int64_t t_begin, int64_t t_end) {
    float gemm_sum[kHcMult3];
    float pre_buf[kHcMult];
    float* scratch_ptr = (DO_COMBINE && HAS_OUT_NORM) ? (scratch_base + get_thread_num() * scratch_stride) : nullptr;

    for (int64_t t = t_begin; t < t_end; ++t) {
      float sqrsum = 0.0f;
      for (int64_t j = 0; j < kHcMult3; ++j) {
        gemm_sum[j] = 0.0f;
      }
      for (int64_t sp = 0; sp < n_splits; ++sp) {
        const float* src = partials_ptr + (t * n_splits + sp) * partial_stride;
        for (int64_t j = 0; j < kHcMult3; ++j) {
          gemm_sum[j] += src[j];
        }
        sqrsum += src[kHcMult3];
      }
      float* pre_dst = DO_COMBINE ? pre_buf : (pre_mix + t * kHcMult);
      split_and_sinkhorn(
          gemm_sum,
          sqrsum,
          D,
          hc_scale,
          hc_base,
          rms_eps,
          hc_pre_eps,
          hc_sinkhorn_eps,
          hc_post_mult_value,
          sinkhorn_repeat,
          eps_outside_sqrt,
          pre_dst,
          post_mix + t * kHcMult,
          comb_mix + t * kHcMult * kHcMult);
      if constexpr (DO_COMBINE) {
        mix_and_out_norm<scalar_t, norm_w_t, HAS_OUT_NORM>(
            residual + t * D, pre_dst, H, norm_weight, norm_eps, layer_input + t * H, scratch_ptr);
      }
    }
  });
}

template <typename scalar_t, typename norm_w_t, bool HAS_OUT_NORM>
void mhc_fused_post_pre_kernel_impl(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ residual,
    const float* __restrict__ post_prev,
    const float* __restrict__ comb_prev,
    const float* __restrict__ fn,
    const at::BFloat16* __restrict__ fn_packed,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    const norm_w_t* __restrict__ norm_weight,
    scalar_t* __restrict__ cur_residual,
    float* __restrict__ post_mix,
    float* __restrict__ comb_mix,
    scalar_t* __restrict__ layer_input,
    int64_t num_tokens,
    int64_t H,
    float rms_eps,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float hc_post_mult_value,
    int64_t sinkhorn_repeat,
    float norm_eps,
    bool eps_outside_sqrt) {
  const int64_t D = kHcMult * H;
  const int64_t nth = at::get_num_threads();
  const int64_t scratch_stride = div_up<int64_t>(H, 16) * 16;

  // Path A: Large-batch L2-tiled post + AMX-BF16 GEMM + Sinkhorn + mix/norm (zero barrier).
  if constexpr (std::is_same_v<scalar_t, at::BFloat16>) {
    if (fn_packed != nullptr && num_tokens >= kAmxMinTokens && (D % 2 == 0)) {
      constexpr int64_t BLOCK_M = block_size_m();
      constexpr int64_t BLOCK_N = block_size_n();
      static_assert(kHcMult3 <= BLOCK_N);

      cpu::Workspace ws;
      float* scratch_base = nullptr;
      if constexpr (HAS_OUT_NORM) {
        scratch_base = ws.alloc<float>(nth * scratch_stride);
      }

      at::parallel_for(0, num_tokens, 0, [&](int64_t t_begin, int64_t t_end) {
        alignas(64) float c_buf[BLOCK_M * BLOCK_N];
        float sqrsums[BLOCK_M];
        float pre_buf[kHcMult];
        float* scratch_ptr = HAS_OUT_NORM ? (scratch_base + get_thread_num() * scratch_stride) : nullptr;

        for (int64_t tb = t_begin; tb < t_end; tb += BLOCK_M) {
          const int64_t m_blk = std::min<int64_t>(BLOCK_M, t_end - tb);
          // 1) Compute cur_residual[tb : tb + m_blk] + sqrsum while hot in L2 (<= 1 MB).
          for (int64_t b = 0; b < m_blk; ++b) {
            const int64_t t = tb + b;
            sqrsums[b] = mhc_post_token_slice<scalar_t, /*COMPUTE_SQRSUM=*/true>(
                x + t * H,
                residual + t * D,
                post_prev + t * kHcMult,
                comb_prev + t * kHcMult * kHcMult,
                cur_residual + t * D,
                H,
                0,
                H);
          }
          // 2) AMX-BF16 GEMM directly consuming L2-resident cur_residual.
          amx_gemm_bf16x2_block(cur_residual + tb * D, fn_packed, c_buf, m_blk, kHcMult3, D, BLOCK_N);
          // 3) Sinkhorn + mix + optional out_norm.
          for (int64_t b = 0; b < m_blk; ++b) {
            const int64_t t = tb + b;
            split_and_sinkhorn(
                c_buf + b * BLOCK_N,
                sqrsums[b],
                D,
                hc_scale,
                hc_base,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
                eps_outside_sqrt,
                pre_buf,
                post_mix + t * kHcMult,
                comb_mix + t * kHcMult * kHcMult);
            mix_and_out_norm<scalar_t, norm_w_t, HAS_OUT_NORM>(
                cur_residual + t * D, pre_buf, H, norm_weight, norm_eps, layer_input + t * H, scratch_ptr);
          }
        }
        at::native::cpublas::brgemm_release();
      });
      return;
    }
  }

  // Path B: Medium batch (num_tokens > kSplitKMaxTokens): zero-barrier 4-token L2 fusion.
  if (num_tokens > kSplitKMaxTokens || H < 128 || nth == 1) {
    cpu::Workspace ws;
    float* scratch_base = nullptr;
    if constexpr (HAS_OUT_NORM) {
      scratch_base = ws.alloc<float>(nth * scratch_stride);
    }

    at::parallel_for(0, num_tokens, 0, [&](int64_t t_begin, int64_t t_end) {
      float gemm_buf[4 * kHcMult3];
      float pre_buf[kHcMult];
      float* scratch_ptr = HAS_OUT_NORM ? (scratch_base + get_thread_num() * scratch_stride) : nullptr;

      int64_t t = t_begin;
      for (; t <= t_end - 4; t += 4) {
        Unroll<4>{}([&](auto b) {
          const int64_t tb = t + b;
          mhc_post_token_slice<scalar_t>(
              x + tb * H,
              residual + tb * D,
              post_prev + tb * kHcMult,
              comb_prev + tb * kHcMult * kHcMult,
              cur_residual + tb * D,
              H,
              0,
              H);
        });
        float sqrsums[4];
        gemm_sqrsum_4tokens(cur_residual + t * D, fn, D, kHcMult3, gemm_buf, sqrsums);
        Unroll<4>{}([&](auto b) {
          const int64_t tb = t + b;
          split_and_sinkhorn(
              gemm_buf + b * kHcMult3,
              sqrsums[b],
              D,
              hc_scale,
              hc_base,
              rms_eps,
              hc_pre_eps,
              hc_sinkhorn_eps,
              hc_post_mult_value,
              sinkhorn_repeat,
              eps_outside_sqrt,
              pre_buf,
              post_mix + tb * kHcMult,
              comb_mix + tb * kHcMult * kHcMult);
          mix_and_out_norm<scalar_t, norm_w_t, HAS_OUT_NORM>(
              cur_residual + tb * D, pre_buf, H, norm_weight, norm_eps, layer_input + tb * H, scratch_ptr);
        });
      }

      for (; t < t_end; ++t) {
        mhc_post_token_slice<scalar_t>(
            x + t * H,
            residual + t * D,
            post_prev + t * kHcMult,
            comb_prev + t * kHcMult * kHcMult,
            cur_residual + t * D,
            H,
            0,
            H);
        float sqrsum = 0.0f;
        gemm_sqrsum_1token_kslice(cur_residual + t * D, fn, D, kHcMult3, 0, D, gemm_buf, sqrsum);
        split_and_sinkhorn(
            gemm_buf,
            sqrsum,
            D,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            eps_outside_sqrt,
            pre_buf,
            post_mix + t * kHcMult,
            comb_mix + t * kHcMult * kHcMult);
        mix_and_out_norm<scalar_t, norm_w_t, HAS_OUT_NORM>(
            cur_residual + t * D, pre_buf, H, norm_weight, norm_eps, layer_input + t * H, scratch_ptr);
      }
    });
    return;
  }

  // Path C: Small-batch decode (num_tokens <= kSplitKMaxTokens):
  // Split along H so each thread computes cur_residual[t, :, h_slice] and immediately
  // accumulates partial sqrsum + fn GEMM from L1-resident cur_residual.
  const int64_t max_h_splits = std::max<int64_t>(1, H / 64);
  const int64_t n_splits = std::min(max_h_splits, div_up(nth, num_tokens));
  const int64_t total_tasks = num_tokens * n_splits;
  const int64_t partial_stride = div_up<int64_t>(kHcMult3 + 1, 16) * 16;
  const int64_t num_h32 = div_up<int64_t>(H, 32);

  cpu::Workspace ws;
  size_t off_scratch = 0;
  if constexpr (HAS_OUT_NORM) {
    off_scratch = ws.reserve<float>(nth * scratch_stride);
  }
  const size_t off_partials = ws.reserve<float>(total_tasks * partial_stride);
  ws.allocate();
  float* scratch_base = HAS_OUT_NORM ? ws.ptr<float>(off_scratch) : nullptr;
  float* partials_ptr = ws.ptr<float>(off_partials);

  at::parallel_for(0, total_tasks, 0, [&](int64_t task_begin, int64_t task_end) {
    float local_mul[kHcMult3];

    for (int64_t task = task_begin; task < task_end; ++task) {
      const int64_t t = task / n_splits;
      const int64_t sp = task % n_splits;
      int64_t c_begin = 0, c_end = 0;
      split_range(num_h32, n_splits, sp, c_begin, c_end);
      const int64_t h_begin = std::min(c_begin * 32, H);
      const int64_t h_end = std::min(c_end * 32, H);
      float* dst = partials_ptr + task * partial_stride;
      for (int64_t j = 0; j < kHcMult3; ++j) {
        dst[j] = 0.0f;
      }
      float sq_total = 0.0f;
      if (h_begin < h_end) {
        mhc_post_token_slice<scalar_t>(
            x + t * H,
            residual + t * D,
            post_prev + t * kHcMult,
            comb_prev + t * kHcMult * kHcMult,
            cur_residual + t * D,
            H,
            h_begin,
            h_end);
        for (int64_t s = 0; s < kHcMult; ++s) {
          float sq_s = 0.0f;
          gemm_sqrsum_1token_kslice(
              cur_residual + t * D, fn, D, kHcMult3, s * H + h_begin, s * H + h_end, local_mul, sq_s);
          sq_total += sq_s;
          for (int64_t j = 0; j < kHcMult3; ++j) {
            dst[j] += local_mul[j];
          }
        }
      }
      dst[kHcMult3] = sq_total;
    }
  });

  at::parallel_for(0, num_tokens, 0, [&](int64_t t_begin, int64_t t_end) {
    float gemm_sum[kHcMult3];
    float pre_buf[kHcMult];
    float* scratch_ptr = HAS_OUT_NORM ? (scratch_base + get_thread_num() * scratch_stride) : nullptr;

    for (int64_t t = t_begin; t < t_end; ++t) {
      float sqrsum = 0.0f;
      for (int64_t j = 0; j < kHcMult3; ++j) {
        gemm_sum[j] = 0.0f;
      }
      for (int64_t sp = 0; sp < n_splits; ++sp) {
        const float* src = partials_ptr + (t * n_splits + sp) * partial_stride;
        for (int64_t j = 0; j < kHcMult3; ++j) {
          gemm_sum[j] += src[j];
        }
        sqrsum += src[kHcMult3];
      }
      split_and_sinkhorn(
          gemm_sum,
          sqrsum,
          D,
          hc_scale,
          hc_base,
          rms_eps,
          hc_pre_eps,
          hc_sinkhorn_eps,
          hc_post_mult_value,
          sinkhorn_repeat,
          eps_outside_sqrt,
          pre_buf,
          post_mix + t * kHcMult,
          comb_mix + t * kHcMult * kHcMult);
      mix_and_out_norm<scalar_t, norm_w_t, HAS_OUT_NORM>(
          cur_residual + t * D, pre_buf, H, norm_weight, norm_eps, layer_input + t * H, scratch_ptr);
    }
  });
}

template <typename scalar_t>
void mhc_post_kernel_impl(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    scalar_t* __restrict__ out,
    int64_t num_tokens,
    int64_t H) {
  const int64_t D = kHcMult * H;
  const int64_t nth = at::get_num_threads();

  // For tiny decode tensors (<= 64K elements, e.g. S <= 4 at N=4, H=4096),
  // direct execution avoids OpenMP fork/join overhead.
  if (num_tokens * D <= 65536 || nth == 1) {
    for (int64_t t = 0; t < num_tokens; ++t) {
      mhc_post_token_slice<scalar_t>(
          x + t * H, residual + t * D, post_mix + t * kHcMult, comb_mix + t * kHcMult * kHcMult, out + t * D, H, 0, H);
    }
    return;
  }

  if (num_tokens > kSplitKMaxTokens || H < 128) {
    at::parallel_for(0, num_tokens, 0, [&](int64_t t_begin, int64_t t_end) {
      for (int64_t t = t_begin; t < t_end; ++t) {
        mhc_post_token_slice<scalar_t>(
            x + t * H,
            residual + t * D,
            post_mix + t * kHcMult,
            comb_mix + t * kHcMult * kHcMult,
            out + t * D,
            H,
            0,
            H);
      }
    });
  } else {
    const int64_t max_h_blocks = std::max<int64_t>(1, H / 64);
    const int64_t h_blocks = std::min(max_h_blocks, div_up(nth, num_tokens));
    const int64_t num_h32 = div_up<int64_t>(H, 32);
    const int64_t total_tasks = num_tokens * h_blocks;

    at::parallel_for(0, total_tasks, 0, [&](int64_t task_begin, int64_t task_end) {
      for (int64_t task = task_begin; task < task_end; ++task) {
        const int64_t t = task / h_blocks;
        const int64_t hb = task % h_blocks;
        int64_t c_begin = 0, c_end = 0;
        split_range(num_h32, h_blocks, hb, c_begin, c_end);
        const int64_t h_begin = std::min(c_begin * 32, H);
        const int64_t h_end = std::min(c_end * 32, H);
        if (h_begin < h_end) {
          mhc_post_token_slice<scalar_t>(
              x + t * H,
              residual + t * D,
              post_mix + t * kHcMult,
              comb_mix + t * kHcMult * kHcMult,
              out + t * D,
              H,
              h_begin,
              h_end);
        }
      }
    });
  }
}

// [NB]: Prepack & cache fn lazily on the first BF16 call (regardless of num_tokens)
// instead of prepacking during model weight loading:
//   a) fn is small (~2.0-2.5 MB per weight), so packing adds negligible memory/compute cost.
//   b) mHC models handle fn inconsistently across architectures (e.g. DeepSeek-V4.1,
//      GLM5-Next, Ernie 5.5); caching at kernel entry keeps op and model interfaces clean.
//   c) Prepack is triggered on the first BF16 call during sglang serve warmup,
//      so real serving and benchmark requests incur zero packing overhead.
inline const at::BFloat16* resolve_amx_fn_packed(
    const at::Tensor& residual, const at::Tensor& fn, int64_t num_tokens, int64_t D, at::Tensor& packed_storage) {
  if (residual.scalar_type() != at::kBFloat16 || (D % 2 != 0)) {
    return nullptr;
  }
  static cpu::WeightCache fn_packed_cache;
  packed_storage = fn_packed_cache.get_or_pack(fn, [D](const at::Tensor& w) {
    constexpr int64_t BLOCK_N = block_size_n();
    const int64_t NB = div_up<int64_t>(kHcMult3, BLOCK_N);
    at::Tensor packed = at::empty({2, NB, D / 2, BLOCK_N, 2}, w.options().dtype(at::kBFloat16));
    pack_mhc_fn_bf16x2_impl(w.data_ptr<float>(), packed.data_ptr<at::BFloat16>(), kHcMult3, D);
    return packed;
  });
  return (num_tokens >= kAmxMinTokens) ? packed_storage.data_ptr<at::BFloat16>() : nullptr;
}

}  // anonymous namespace

#define MHC_DISPATCH_BF16_AND_FLOAT(TYPE, NAME, ...) \
  AT_DISPATCH_SWITCH(                                \
      TYPE,                                          \
      NAME,                                          \
      AT_DISPATCH_CASE(at::ScalarType::BFloat16, __VA_ARGS__) AT_DISPATCH_CASE(at::ScalarType::Float, __VA_ARGS__))

#define MHC_DISPATCH_BF16_AND_FLOAT_WITH_PARAM(TYPE1, TYPE2, NAME, ...)    \
  MHC_DISPATCH_BF16_AND_FLOAT(TYPE1, NAME, [&] {                           \
    if (TYPE2 == at::ScalarType::BFloat16) {                               \
      using param_t = at::BFloat16;                                        \
      __VA_ARGS__();                                                       \
    } else if (TYPE2 == at::ScalarType::Float) {                           \
      using param_t = float;                                               \
      __VA_ARGS__();                                                       \
    } else {                                                               \
      TORCH_CHECK(false, NAME, ": unsupported norm_weight dtype ", TYPE2); \
    }                                                                      \
  })

// residual   : {num_tokens, 4, hidden_size}
// fn         : {24, 4 * hidden_size}, float32
// hc_scale   : {3}, float32
// hc_base    : {24}, float32
// norm_weight: {hidden_size}, optional
std::tuple<at::Tensor, at::Tensor, at::Tensor> mhc_pre_cpu(
    const at::Tensor& residual,
    const at::Tensor& fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    double rms_eps,
    double hc_pre_eps,
    double hc_sinkhorn_eps,
    double hc_post_mult_value,
    int64_t sinkhorn_repeat,
    const std::optional<at::Tensor>& norm_weight,
    const std::optional<double>& norm_eps,
    bool eps_outside_sqrt,
    int64_t n_splits_pre) {
  UNUSED(n_splits_pre);
  CHECK_INPUT(residual);
  CHECK_DIM(3, residual);

  const int64_t num_tokens = residual.size(0);
  const int64_t hc_mult = residual.size(1);
  const int64_t hidden_size = residual.size(2);
  CHECK_EQ(hc_mult, kHcMult);
  const int64_t hc_hidden_size = kHcMult * hidden_size;

  CHECK_INPUT_SHAPE_DTYPE<false>(fn, {kHcMult3, hc_hidden_size}, at::kFloat);
  CHECK_INPUT_SHAPE_DTYPE<false>(hc_scale, {3}, at::kFloat);
  CHECK_INPUT_SHAPE_DTYPE<false>(hc_base, {kHcMult3}, at::kFloat);
  CHECK_GE(sinkhorn_repeat, 1);

  const bool has_out_norm = norm_weight.has_value();
  if (has_out_norm) {
    CHECK_INPUT((*norm_weight));
    CHECK_DIM(1, (*norm_weight));
    CHECK_EQ(norm_weight->size(0), hidden_size);
  }

  at::Tensor post_mix = at::empty({num_tokens, kHcMult, 1}, residual.options().dtype(at::kFloat));
  at::Tensor comb_mix = at::empty({num_tokens, kHcMult, kHcMult}, residual.options().dtype(at::kFloat));
  at::Tensor layer_input = at::empty({num_tokens, hidden_size}, residual.options());
  if (num_tokens == 0) {
    return std::make_tuple(post_mix, comb_mix, layer_input);
  }

  at::Tensor packed_storage;
  const at::BFloat16* fn_packed_ptr = resolve_amx_fn_packed(residual, fn, num_tokens, hc_hidden_size, packed_storage);

  const at::ScalarType param_dtype = has_out_norm ? norm_weight->scalar_type() : residual.scalar_type();
  MHC_DISPATCH_BF16_AND_FLOAT_WITH_PARAM(residual.scalar_type(), param_dtype, "mhc_pre_cpu", [&] {
    AT_DISPATCH_BOOL(has_out_norm, kHasNorm, [&] {
      const param_t* norm_w_ptr = kHasNorm ? norm_weight->data_ptr<param_t>() : nullptr;
      mhc_pre_kernel_impl<scalar_t, param_t, kHasNorm, /*DO_COMBINE=*/true>(
          residual.data_ptr<scalar_t>(),
          fn.data_ptr<float>(),
          fn_packed_ptr,
          hc_scale.data_ptr<float>(),
          hc_base.data_ptr<float>(),
          norm_w_ptr,
          /*pre_mix=*/nullptr,
          post_mix.data_ptr<float>(),
          comb_mix.data_ptr<float>(),
          layer_input.data_ptr<scalar_t>(),
          num_tokens,
          hidden_size,
          static_cast<float>(rms_eps),
          static_cast<float>(hc_pre_eps),
          static_cast<float>(hc_sinkhorn_eps),
          static_cast<float>(hc_post_mult_value),
          sinkhorn_repeat,
          static_cast<float>(norm_eps.value_or(1e-6)),
          eps_outside_sqrt);
    });
  });

  return std::make_tuple(post_mix, comb_mix, layer_input);
}

// x             : {num_tokens, hidden_size}
// residual      : {num_tokens, 4, hidden_size}
// post_layer_mix: {num_tokens, 4, 1} or {num_tokens, 4}, float32
// comb_res_mix  : {num_tokens, 4, 4}, float32
at::Tensor mhc_post_cpu(
    const at::Tensor& x, const at::Tensor& residual, const at::Tensor& post_layer_mix, const at::Tensor& comb_res_mix) {
  CHECK_INPUT(residual);
  CHECK_DIM(3, residual);

  const int64_t num_tokens = residual.size(0);
  const int64_t hc_mult = residual.size(1);
  const int64_t hidden_size = residual.size(2);
  CHECK_EQ(hc_mult, kHcMult);

  CHECK_INPUT_SHAPE_DTYPE<false>(x, {num_tokens, hidden_size}, residual.scalar_type());
  CHECK_INPUT(post_layer_mix);
  TORCH_CHECK(post_layer_mix.scalar_type() == at::kFloat, "mhc_post_cpu: post_layer_mix must be float32");
  CHECK_EQ(post_layer_mix.numel(), num_tokens * kHcMult);
  CHECK_INPUT_SHAPE_DTYPE<false>(comb_res_mix, {num_tokens, kHcMult, kHcMult}, at::kFloat);

  at::Tensor out = at::empty_like(residual);
  if (num_tokens == 0) {
    return out;
  }

  MHC_DISPATCH_BF16_AND_FLOAT(residual.scalar_type(), "mhc_post_cpu", [&] {
    mhc_post_kernel_impl<scalar_t>(
        x.data_ptr<scalar_t>(),
        residual.data_ptr<scalar_t>(),
        post_layer_mix.data_ptr<float>(),
        comb_res_mix.data_ptr<float>(),
        out.data_ptr<scalar_t>(),
        num_tokens,
        hidden_size);
  });

  return out;
}

// x             : {num_tokens, hidden_size}
// residual      : {num_tokens, 4, hidden_size}
// post_layer_mix: {num_tokens, 4, 1} or {num_tokens, 4}, float32
// comb_res_mix  : {num_tokens, 4, 4}, float32
// fn            : {24, 4 * hidden_size}, float32
// hc_scale      : {3}, float32
// hc_base       : {24}, float32
// norm_weight   : {hidden_size}, optional
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> mhc_fused_post_pre_cpu(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& post_layer_mix,
    const at::Tensor& comb_res_mix,
    const at::Tensor& fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    double rms_eps,
    double hc_pre_eps,
    double hc_sinkhorn_eps,
    double hc_post_mult_value,
    int64_t sinkhorn_repeat,
    const std::optional<at::Tensor>& norm_weight,
    const std::optional<double>& norm_eps,
    bool eps_outside_sqrt) {
  CHECK_INPUT(residual);
  CHECK_DIM(3, residual);

  const int64_t num_tokens = residual.size(0);
  const int64_t hc_mult = residual.size(1);
  const int64_t hidden_size = residual.size(2);
  CHECK_EQ(hc_mult, kHcMult);
  const int64_t hc_hidden_size = kHcMult * hidden_size;

  CHECK_INPUT_SHAPE_DTYPE<false>(x, {num_tokens, hidden_size}, residual.scalar_type());
  CHECK_INPUT(post_layer_mix);
  TORCH_CHECK(post_layer_mix.scalar_type() == at::kFloat, "mhc_fused_post_pre_cpu: post_layer_mix must be float32");
  CHECK_EQ(post_layer_mix.numel(), num_tokens * kHcMult);
  CHECK_INPUT_SHAPE_DTYPE<false>(comb_res_mix, {num_tokens, kHcMult, kHcMult}, at::kFloat);
  CHECK_INPUT_SHAPE_DTYPE<false>(fn, {kHcMult3, hc_hidden_size}, at::kFloat);
  CHECK_INPUT_SHAPE_DTYPE<false>(hc_scale, {3}, at::kFloat);
  CHECK_INPUT_SHAPE_DTYPE<false>(hc_base, {kHcMult3}, at::kFloat);
  CHECK_GE(sinkhorn_repeat, 1);

  const bool has_out_norm = norm_weight.has_value();
  if (has_out_norm) {
    CHECK_INPUT((*norm_weight));
    CHECK_DIM(1, (*norm_weight));
    CHECK_EQ(norm_weight->size(0), hidden_size);
  }

  at::Tensor cur_residual = at::empty_like(residual);
  at::Tensor post_mix = at::empty({num_tokens, kHcMult, 1}, residual.options().dtype(at::kFloat));
  at::Tensor comb_mix = at::empty({num_tokens, kHcMult, kHcMult}, residual.options().dtype(at::kFloat));
  at::Tensor layer_input = at::empty({num_tokens, hidden_size}, residual.options());
  if (num_tokens == 0) {
    return std::make_tuple(cur_residual, post_mix, comb_mix, layer_input);
  }

  at::Tensor packed_storage;
  const at::BFloat16* fn_packed_ptr = resolve_amx_fn_packed(residual, fn, num_tokens, hc_hidden_size, packed_storage);

  const at::ScalarType param_dtype = has_out_norm ? norm_weight->scalar_type() : residual.scalar_type();
  MHC_DISPATCH_BF16_AND_FLOAT_WITH_PARAM(residual.scalar_type(), param_dtype, "mhc_fused_post_pre_cpu", [&] {
    AT_DISPATCH_BOOL(has_out_norm, kHasNorm, [&] {
      const param_t* norm_w_ptr = kHasNorm ? norm_weight->data_ptr<param_t>() : nullptr;
      mhc_fused_post_pre_kernel_impl<scalar_t, param_t, kHasNorm>(
          x.data_ptr<scalar_t>(),
          residual.data_ptr<scalar_t>(),
          post_layer_mix.data_ptr<float>(),
          comb_res_mix.data_ptr<float>(),
          fn.data_ptr<float>(),
          fn_packed_ptr,
          hc_scale.data_ptr<float>(),
          hc_base.data_ptr<float>(),
          norm_w_ptr,
          cur_residual.data_ptr<scalar_t>(),
          post_mix.data_ptr<float>(),
          comb_mix.data_ptr<float>(),
          layer_input.data_ptr<scalar_t>(),
          num_tokens,
          hidden_size,
          static_cast<float>(rms_eps),
          static_cast<float>(hc_pre_eps),
          static_cast<float>(hc_sinkhorn_eps),
          static_cast<float>(hc_post_mult_value),
          sinkhorn_repeat,
          static_cast<float>(norm_eps.value_or(1e-6)),
          eps_outside_sqrt);
    });
  });

  return std::make_tuple(cur_residual, post_mix, comb_mix, layer_input);
}

// mixes   : {B, S, 24}
// hc_scale: {3}, float32
// hc_base : {24}, float32
std::tuple<at::Tensor, at::Tensor, at::Tensor> hc_split_sinkhorn_cpu(
    const at::Tensor& mixes,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    int64_t sinkhorn_iters,
    double eps) {
  CHECK_INPUT(mixes);
  CHECK_DIM(3, mixes);
  CHECK_EQ(mixes.size(2), kHcMult3);
  CHECK_INPUT_SHAPE_DTYPE<false>(hc_scale, {3}, at::kFloat);
  CHECK_INPUT_SHAPE_DTYPE<false>(hc_base, {kHcMult3}, at::kFloat);
  CHECK_GE(sinkhorn_iters, 1);

  const int64_t B = mixes.size(0);
  const int64_t S = mixes.size(1);
  const int64_t num_tokens = B * S;
  at::Tensor pre = at::empty({B, S, kHcMult}, mixes.options().dtype(at::kFloat));
  at::Tensor post = at::empty({B, S, kHcMult}, mixes.options().dtype(at::kFloat));
  at::Tensor comb = at::empty({B, S, kHcMult, kHcMult}, mixes.options().dtype(at::kFloat));
  if (num_tokens == 0) {
    return std::make_tuple(pre, post, comb);
  }

  const float* scale_ptr = hc_scale.data_ptr<float>();
  const float* base_ptr = hc_base.data_ptr<float>();
  const float eps_f = static_cast<float>(eps);
  MHC_DISPATCH_BF16_AND_FLOAT(mixes.scalar_type(), "hc_split_sinkhorn_cpu", [&] {
    const scalar_t* mixes_ptr = mixes.data_ptr<scalar_t>();
    float* pre_ptr = pre.data_ptr<float>();
    float* post_ptr = post.data_ptr<float>();
    float* comb_ptr = comb.data_ptr<float>();
    at::parallel_for(0, num_tokens, 0, [&](int64_t begin, int64_t end) {
      for (int64_t t = begin; t < end; ++t) {
        split_and_sinkhorn_scaled(
            mixes_ptr + t * kHcMult3,
            scale_ptr[0],
            scale_ptr[1],
            scale_ptr[2],
            base_ptr,
            eps_f,
            eps_f,
            2.0f,
            sinkhorn_iters,
            pre_ptr + t * kHcMult,
            post_ptr + t * kHcMult,
            comb_ptr + t * kHcMult * kHcMult);
      }
    });
  });

  return std::make_tuple(pre, post, comb);
}

// x_flat   : {num_tokens, 4 * hidden_size}
// fn       : {24, 4 * hidden_size}, float32
// hc_scale : {3}, float32
// hc_base  : {24}, float32
std::tuple<at::Tensor, at::Tensor, at::Tensor> hc_mix_stats_sinkhorn_cpu(
    const at::Tensor& x_flat,
    const at::Tensor& fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    int64_t sinkhorn_iters,
    double rms_eps,
    double hc_eps) {
  CHECK_INPUT(x_flat);
  CHECK_DIM(2, x_flat);

  const int64_t num_tokens = x_flat.size(0);
  const int64_t hc_hidden_size = x_flat.size(1);
  TORCH_CHECK(hc_hidden_size % kHcMult == 0, "hc_mix_stats_sinkhorn_cpu: x_flat.size(1) must be divisible by 4");
  const int64_t hidden_size = hc_hidden_size / kHcMult;

  CHECK_INPUT_SHAPE_DTYPE<false>(fn, {kHcMult3, hc_hidden_size}, at::kFloat);
  CHECK_INPUT_SHAPE_DTYPE<false>(hc_scale, {3}, at::kFloat);
  CHECK_INPUT_SHAPE_DTYPE<false>(hc_base, {kHcMult3}, at::kFloat);
  CHECK_GE(sinkhorn_iters, 1);

  at::Tensor pre = at::empty({num_tokens, kHcMult}, x_flat.options().dtype(at::kFloat));
  at::Tensor post = at::empty({num_tokens, kHcMult}, x_flat.options().dtype(at::kFloat));
  at::Tensor comb = at::empty({num_tokens, kHcMult, kHcMult}, x_flat.options().dtype(at::kFloat));
  if (num_tokens == 0) {
    return std::make_tuple(pre, post, comb);
  }

  at::Tensor packed_storage;
  const at::BFloat16* fn_packed_ptr = resolve_amx_fn_packed(x_flat, fn, num_tokens, hc_hidden_size, packed_storage);

  MHC_DISPATCH_BF16_AND_FLOAT(x_flat.scalar_type(), "hc_mix_stats_sinkhorn_cpu", [&] {
    mhc_pre_kernel_impl<scalar_t, scalar_t, /*HAS_OUT_NORM=*/false, /*DO_COMBINE=*/false>(
        x_flat.data_ptr<scalar_t>(),
        fn.data_ptr<float>(),
        fn_packed_ptr,
        hc_scale.data_ptr<float>(),
        hc_base.data_ptr<float>(),
        /*norm_weight=*/nullptr,
        pre.data_ptr<float>(),
        post.data_ptr<float>(),
        comb.data_ptr<float>(),
        /*layer_input=*/nullptr,
        num_tokens,
        hidden_size,
        static_cast<float>(rms_eps),
        static_cast<float>(hc_eps),
        static_cast<float>(hc_eps),
        2.0f,
        sinkhorn_iters,
        /*norm_eps=*/0.0f,
        /*eps_outside_sqrt=*/false);
  });

  return std::make_tuple(pre, post, comb);
}

// x_flat: {num_tokens, 4 * hidden_size}
// pre   : {num_tokens, 4}, float32
at::Tensor hc_combine_cpu(const at::Tensor& x_flat, const at::Tensor& pre) {
  CHECK_INPUT(x_flat);
  CHECK_DIM(2, x_flat);

  const int64_t num_tokens = x_flat.size(0);
  const int64_t hc_hidden_size = x_flat.size(1);
  TORCH_CHECK(hc_hidden_size % kHcMult == 0, "hc_combine_cpu: x_flat.size(1) must be divisible by 4");
  const int64_t hidden_size = hc_hidden_size / kHcMult;

  CHECK_INPUT_SHAPE_DTYPE<false>(pre, {num_tokens, kHcMult}, at::kFloat);

  at::Tensor out = at::empty({num_tokens, hidden_size}, x_flat.options());
  if (num_tokens == 0) {
    return out;
  }

  MHC_DISPATCH_BF16_AND_FLOAT(x_flat.scalar_type(), "hc_combine_cpu", [&] {
    const scalar_t* x_ptr = x_flat.data_ptr<scalar_t>();
    const float* pre_ptr = pre.data_ptr<float>();
    scalar_t* out_ptr = out.data_ptr<scalar_t>();
    at::parallel_for(0, num_tokens, 0, [&](int64_t begin, int64_t end) {
      for (int64_t t = begin; t < end; ++t) {
        mix_and_out_norm<scalar_t, scalar_t, /*HAS_OUT_NORM=*/false>(
            x_ptr + t * hc_hidden_size,
            pre_ptr + t * kHcMult,
            hidden_size,
            /*norm_weight=*/nullptr,
            /*norm_eps=*/0.0f,
            out_ptr + t * hidden_size,
            /*scratch_buf=*/nullptr);
      }
    });
  });

  return out;
}

#else

std::tuple<at::Tensor, at::Tensor, at::Tensor> mhc_pre_cpu(
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    double,
    double,
    double,
    double,
    int64_t,
    const std::optional<at::Tensor>&,
    const std::optional<double>&,
    bool,
    int64_t) {
  TORCH_CHECK(false, "mhc_pre_cpu: requires CPU_CAPABILITY_AVX512!");
}

at::Tensor mhc_post_cpu(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&) {
  TORCH_CHECK(false, "mhc_post_cpu: requires CPU_CAPABILITY_AVX512!");
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> mhc_fused_post_pre_cpu(
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    double,
    double,
    double,
    double,
    int64_t,
    const std::optional<at::Tensor>&,
    const std::optional<double>&,
    bool) {
  TORCH_CHECK(false, "mhc_fused_post_pre_cpu: requires CPU_CAPABILITY_AVX512!");
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
hc_split_sinkhorn_cpu(const at::Tensor&, const at::Tensor&, const at::Tensor&, int64_t, double) {
  TORCH_CHECK(false, "hc_split_sinkhorn_cpu: requires CPU_CAPABILITY_AVX512!");
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> hc_mix_stats_sinkhorn_cpu(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, int64_t, double, double) {
  TORCH_CHECK(false, "hc_mix_stats_sinkhorn_cpu: requires CPU_CAPABILITY_AVX512!");
}

at::Tensor hc_combine_cpu(const at::Tensor&, const at::Tensor&) {
  TORCH_CHECK(false, "hc_combine_cpu: requires CPU_CAPABILITY_AVX512!");
}

#endif
