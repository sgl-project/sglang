#include "common.h"
#include "vec.h"

namespace {

template <typename scalar_t>
void hc_combine_kernel_impl(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ x_flat,
    const float* __restrict__ pre,
    int64_t M,
    int64_t K,
    int64_t H) {
  using fVec = at::vec::Vectorized<float>;
  constexpr int64_t kVecSize = 2 * fVec::size();

  at::parallel_for(0, M, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      const scalar_t* __restrict__ x_m = x_flat + m * K * H;
      const float* __restrict__ pre_m = pre + m * K;
      scalar_t* __restrict__ out_m = out + m * H;

      int64_t d = 0;
#pragma GCC unroll 4
      for (; d + kVecSize <= H; d += kVecSize) {
        fVec acc0(0.0f), acc1(0.0f);
        for (int64_t k = 0; k < K; ++k) {
          const fVec w(pre_m[k]);
          auto [v0, v1] = load_float_vec2(x_m + k * H + d);
          acc0 = at::vec::fmadd(v0, w, acc0);
          acc1 = at::vec::fmadd(v1, w, acc1);
        }
        store_float_vec2(out_m + d, acc0, acc1);
      }
      for (; d < H; ++d) {
        float acc = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
          acc += pre_m[k] * static_cast<float>(x_m[k * H + d]);
        }
        out_m[d] = static_cast<scalar_t>(acc);
      }
    }
  });
}

// out[m, j, d] = sum_i comb[m, i, j] * residual[m, i, d] + post_mix[m, j] * x[m, d]
template <typename scalar_t>
void hc_post_kernel_impl(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb,
    int64_t M,
    int64_t K,
    int64_t H) {
  using fVec = at::vec::Vectorized<float>;
  constexpr int64_t kVecSize = 2 * fVec::size();

  at::parallel_for(0, M, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      const scalar_t* __restrict__ x_m = x + m * H;
      const scalar_t* __restrict__ res_m = residual + m * K * H;
      const float* __restrict__ post_m = post_mix + m * K;
      const float* __restrict__ comb_m = comb + m * K * K;
      scalar_t* __restrict__ out_m = out + m * K * H;

      int64_t d = 0;
      if (K == 4) {
#pragma GCC unroll 4
        for (; d + kVecSize <= H; d += kVecSize) {
          auto [x0, x1] = load_float_vec2(x_m + d);
          auto [r0_a, r0_b] = load_float_vec2(res_m + 0 * H + d);
          auto [r1_a, r1_b] = load_float_vec2(res_m + 1 * H + d);
          auto [r2_a, r2_b] = load_float_vec2(res_m + 2 * H + d);
          auto [r3_a, r3_b] = load_float_vec2(res_m + 3 * H + d);
          for (int64_t j = 0; j < 4; ++j) {
            const fVec p_vec(post_m[j]);
            const fVec c0(comb_m[0 * 4 + j]);
            const fVec c1(comb_m[1 * 4 + j]);
            const fVec c2(comb_m[2 * 4 + j]);
            const fVec c3(comb_m[3 * 4 + j]);
            fVec acc0 = at::vec::fmadd(r0_a, c0, x0 * p_vec);
            fVec acc1 = at::vec::fmadd(r0_b, c0, x1 * p_vec);
            acc0 = at::vec::fmadd(r1_a, c1, acc0);
            acc1 = at::vec::fmadd(r1_b, c1, acc1);
            acc0 = at::vec::fmadd(r2_a, c2, acc0);
            acc1 = at::vec::fmadd(r2_b, c2, acc1);
            acc0 = at::vec::fmadd(r3_a, c3, acc0);
            acc1 = at::vec::fmadd(r3_b, c3, acc1);
            store_float_vec2(out_m + j * H + d, acc0, acc1);
          }
        }
      }
      for (; d + kVecSize <= H; d += kVecSize) {
        auto [x0, x1] = load_float_vec2(x_m + d);
        for (int64_t j = 0; j < K; ++j) {
          const fVec p_vec(post_m[j]);
          fVec acc0 = x0 * p_vec;
          fVec acc1 = x1 * p_vec;
          for (int64_t i = 0; i < K; ++i) {
            const fVec c_vec(comb_m[i * K + j]);
            auto [r0, r1] = load_float_vec2(res_m + i * H + d);
            acc0 = at::vec::fmadd(r0, c_vec, acc0);
            acc1 = at::vec::fmadd(r1, c_vec, acc1);
          }
          store_float_vec2(out_m + j * H + d, acc0, acc1);
        }
      }
      for (; d < H; ++d) {
        const float xv = static_cast<float>(x_m[d]);
        for (int64_t j = 0; j < K; ++j) {
          float acc = post_m[j] * xv;
          for (int64_t i = 0; i < K; ++i) {
            acc += comb_m[i * K + j] * static_cast<float>(res_m[i * H + d]);
          }
          out_m[j * H + d] = static_cast<scalar_t>(acc);
        }
      }
    }
  });
}

template <typename mix_t>
inline void sinkhorn_row_impl(
    const mix_t* __restrict__ m_row,
    const float s_pre,
    const float s_post,
    const float s_comb,
    const float* __restrict__ base_ptr,
    float* __restrict__ p_pre,
    float* __restrict__ p_post,
    float* __restrict__ c,
    int64_t K,
    int64_t sinkhorn_iters,
    float eps_f) {
  constexpr float kPostMult = 2.0f;

  for (int64_t k = 0; k < K; ++k) {
    float zp = static_cast<float>(m_row[k]) * s_pre + base_ptr[k];
    p_pre[k] = 1.0f / (1.0f + std::exp(-zp)) + eps_f;

    float zq = static_cast<float>(m_row[K + k]) * s_post + base_ptr[K + k];
    p_post[k] = (1.0f / (1.0f + std::exp(-zq))) * kPostMult;
  }

  for (int64_t i = 0; i < K; ++i) {
    float max_v = -std::numeric_limits<float>::infinity();
    for (int64_t j = 0; j < K; ++j) {
      int64_t idx = 2 * K + i * K + j;
      float z = static_cast<float>(m_row[idx]) * s_comb + base_ptr[idx];
      c[i * K + j] = z;
      max_v = std::max(max_v, z);
    }
    float row_sum = 0.0f;
    for (int64_t j = 0; j < K; ++j) {
      float e = std::exp(c[i * K + j] - max_v);
      c[i * K + j] = e;
      row_sum += e;
    }
    for (int64_t j = 0; j < K; ++j) {
      c[i * K + j] = c[i * K + j] / row_sum + eps_f;
    }
  }

  for (int64_t j = 0; j < K; ++j) {
    float col_sum = 0.0f;
    for (int64_t i = 0; i < K; ++i) {
      col_sum += c[i * K + j];
    }
    float inv = 1.0f / (col_sum + eps_f);
    for (int64_t i = 0; i < K; ++i) {
      c[i * K + j] *= inv;
    }
  }

  for (int64_t it = 1; it < sinkhorn_iters; ++it) {
    for (int64_t i = 0; i < K; ++i) {
      float row_sum = 0.0f;
      for (int64_t j = 0; j < K; ++j) {
        row_sum += c[i * K + j];
      }
      float inv = 1.0f / (row_sum + eps_f);
      for (int64_t j = 0; j < K; ++j) {
        c[i * K + j] *= inv;
      }
    }
    for (int64_t j = 0; j < K; ++j) {
      float col_sum = 0.0f;
      for (int64_t i = 0; i < K; ++i) {
        col_sum += c[i * K + j];
      }
      float inv = 1.0f / (col_sum + eps_f);
      for (int64_t i = 0; i < K; ++i) {
        c[i * K + j] *= inv;
      }
    }
  }
}

#if defined(CPU_CAPABILITY_AVX512)
inline __m512 load_bf16_16_as_f32(const at::BFloat16* p) {
  __m256i v16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
  return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v16), 16));
}

void hc_mix_stats_sinkhorn_bf16_avx512(
    const at::BFloat16* __restrict__ x_ptr,
    const float* __restrict__ fn_ptr,
    const float s_pre,
    const float s_post,
    const float s_comb,
    const float* __restrict__ base_ptr,
    float* __restrict__ pre_ptr,
    float* __restrict__ post_ptr,
    float* __restrict__ comb_ptr,
    int64_t M,
    int64_t D,
    int64_t K,
    int64_t mix_hc,
    int64_t sinkhorn_iters,
    float rms_eps_f,
    float eps_f) {
  const float inv_D = 1.0f / static_cast<float>(D);
  constexpr int64_t kMaxStackMixHc = 64;

  if (M <= 4) {
    alignas(64) float dots_stack[4 * kMaxStackMixHc];
    at::Tensor dots_buf;
    float* dots = dots_stack;
    if (mix_hc > kMaxStackMixHc) {
      dots_buf = at::empty({M * mix_hc}, at::TensorOptions().dtype(at::kFloat));
      dots = dots_buf.data_ptr<float>();
    }
    float sum_sq[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    at::parallel_for(0, mix_hc + 1, 1, [&](int64_t begin, int64_t end) {
      for (int64_t task = begin; task < end; ++task) {
        if (task == mix_hc) {
          for (int64_t m = 0; m < M; ++m) {
            const at::BFloat16* xm = x_ptr + m * D;
            __m512 sq0 = _mm512_setzero_ps();
            __m512 sq1 = _mm512_setzero_ps();
            __m512 sq2 = _mm512_setzero_ps();
            __m512 sq3 = _mm512_setzero_ps();
            int64_t d = 0;
            for (; d + 64 <= D; d += 64) {
              __m512 x0 = load_bf16_16_as_f32(xm + d);
              __m512 x1 = load_bf16_16_as_f32(xm + d + 16);
              __m512 x2 = load_bf16_16_as_f32(xm + d + 32);
              __m512 x3 = load_bf16_16_as_f32(xm + d + 48);
              sq0 = _mm512_fmadd_ps(x0, x0, sq0);
              sq1 = _mm512_fmadd_ps(x1, x1, sq1);
              sq2 = _mm512_fmadd_ps(x2, x2, sq2);
              sq3 = _mm512_fmadd_ps(x3, x3, sq3);
            }
            sq0 = _mm512_add_ps(_mm512_add_ps(sq0, sq1), _mm512_add_ps(sq2, sq3));
            for (; d + 16 <= D; d += 16) {
              __m512 x0 = load_bf16_16_as_f32(xm + d);
              sq0 = _mm512_fmadd_ps(x0, x0, sq0);
            }
            float s = _mm512_reduce_add_ps(sq0);
            for (; d < D; ++d) {
              float v = static_cast<float>(xm[d]);
              s += v * v;
            }
            sum_sq[m] = s;
          }
        } else {
          const int64_t r = task;
          const float* fr = fn_ptr + r * D;
          if (M == 1) {
            __m512 a0 = _mm512_setzero_ps();
            __m512 a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps();
            __m512 a3 = _mm512_setzero_ps();
            int64_t d = 0;
            for (; d + 64 <= D; d += 64) {
              a0 = _mm512_fmadd_ps(load_bf16_16_as_f32(x_ptr + d), _mm512_loadu_ps(fr + d), a0);
              a1 = _mm512_fmadd_ps(load_bf16_16_as_f32(x_ptr + d + 16), _mm512_loadu_ps(fr + d + 16), a1);
              a2 = _mm512_fmadd_ps(load_bf16_16_as_f32(x_ptr + d + 32), _mm512_loadu_ps(fr + d + 32), a2);
              a3 = _mm512_fmadd_ps(load_bf16_16_as_f32(x_ptr + d + 48), _mm512_loadu_ps(fr + d + 48), a3);
            }
            a0 = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
            for (; d + 16 <= D; d += 16) {
              a0 = _mm512_fmadd_ps(load_bf16_16_as_f32(x_ptr + d), _mm512_loadu_ps(fr + d), a0);
            }
            float acc = _mm512_reduce_add_ps(a0);
            for (; d < D; ++d) {
              acc += static_cast<float>(x_ptr[d]) * fr[d];
            }
            dots[r] = acc;
          } else {
            __m512 a[4];
            for (int64_t m = 0; m < M; ++m) {
              a[m] = _mm512_setzero_ps();
            }
            int64_t d = 0;
            for (; d + 16 <= D; d += 16) {
              __m512 fv = _mm512_loadu_ps(fr + d);
              for (int64_t m = 0; m < M; ++m) {
                a[m] = _mm512_fmadd_ps(load_bf16_16_as_f32(x_ptr + m * D + d), fv, a[m]);
              }
            }
            for (int64_t m = 0; m < M; ++m) {
              float acc = _mm512_reduce_add_ps(a[m]);
              for (int64_t dt = d; dt < D; ++dt) {
                acc += static_cast<float>(x_ptr[m * D + dt]) * fr[dt];
              }
              dots[m * mix_hc + r] = acc;
            }
          }
        }
      }
    });

    for (int64_t m = 0; m < M; ++m) {
      const float rsqrt = 1.0f / std::sqrt(sum_sq[m] * inv_D + rms_eps_f);
      float* m_row = dots + m * mix_hc;
      for (int64_t r = 0; r < mix_hc; ++r) {
        m_row[r] *= rsqrt;
      }
      sinkhorn_row_impl(
          m_row,
          s_pre,
          s_post,
          s_comb,
          base_ptr,
          pre_ptr + m * K,
          post_ptr + m * K,
          comb_ptr + m * K * K,
          K,
          sinkhorn_iters,
          eps_f);
    }
    return;
  }

  constexpr int64_t kTileM = 4;
  const int64_t num_tiles = (M + kTileM - 1) / kTileM;
  at::Tensor tile_mix_buf;
  if (mix_hc > kMaxStackMixHc) {
    const int64_t num_threads = std::max<int64_t>(1, at::get_num_threads());
    tile_mix_buf = at::empty({num_threads, kTileM * mix_hc}, at::TensorOptions().dtype(at::kFloat));
  }
  at::parallel_for(0, num_tiles, 1, [&](int64_t tb_begin, int64_t tb_end) {
    alignas(64) float tile_mix_stack[kTileM * kMaxStackMixHc];
    float* tile_mix = (mix_hc > kMaxStackMixHc)
                          ? (tile_mix_buf.data_ptr<float>() + at::get_thread_num() * (kTileM * mix_hc))
                          : tile_mix_stack;
    for (int64_t tb = tb_begin; tb < tb_end; ++tb) {
      const int64_t m0 = tb * kTileM;
      const int64_t bm = std::min(kTileM, M - m0);
      float sum_sq[kTileM] = {0.0f, 0.0f, 0.0f, 0.0f};

      int64_t r0 = 0;
      if (bm == 4) {
        const at::BFloat16* x0 = x_ptr + (m0 + 0) * D;
        const at::BFloat16* x1 = x_ptr + (m0 + 1) * D;
        const at::BFloat16* x2 = x_ptr + (m0 + 2) * D;
        const at::BFloat16* x3 = x_ptr + (m0 + 3) * D;

        for (; r0 + 4 <= mix_hc; r0 += 4) {
          const float* f0 = fn_ptr + (r0 + 0) * D;
          const float* f1 = fn_ptr + (r0 + 1) * D;
          const float* f2 = fn_ptr + (r0 + 2) * D;
          const float* f3 = fn_ptr + (r0 + 3) * D;

          __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c02 = _mm512_setzero_ps(),
                 c03 = _mm512_setzero_ps();
          __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps(),
                 c13 = _mm512_setzero_ps();
          __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps(), c22 = _mm512_setzero_ps(),
                 c23 = _mm512_setzero_ps();
          __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps(), c32 = _mm512_setzero_ps(),
                 c33 = _mm512_setzero_ps();
          __m512 sq0 = _mm512_setzero_ps(), sq1 = _mm512_setzero_ps(), sq2 = _mm512_setzero_ps(),
                 sq3 = _mm512_setzero_ps();

          int64_t d = 0;
          if (r0 == 0) {
            for (; d + 16 <= D; d += 16) {
              __m512 vx0 = load_bf16_16_as_f32(x0 + d);
              __m512 vx1 = load_bf16_16_as_f32(x1 + d);
              __m512 vx2 = load_bf16_16_as_f32(x2 + d);
              __m512 vx3 = load_bf16_16_as_f32(x3 + d);
              sq0 = _mm512_fmadd_ps(vx0, vx0, sq0);
              sq1 = _mm512_fmadd_ps(vx1, vx1, sq1);
              sq2 = _mm512_fmadd_ps(vx2, vx2, sq2);
              sq3 = _mm512_fmadd_ps(vx3, vx3, sq3);

              __m512 vf0 = _mm512_loadu_ps(f0 + d);
              c00 = _mm512_fmadd_ps(vx0, vf0, c00);
              c10 = _mm512_fmadd_ps(vx1, vf0, c10);
              c20 = _mm512_fmadd_ps(vx2, vf0, c20);
              c30 = _mm512_fmadd_ps(vx3, vf0, c30);

              __m512 vf1 = _mm512_loadu_ps(f1 + d);
              c01 = _mm512_fmadd_ps(vx0, vf1, c01);
              c11 = _mm512_fmadd_ps(vx1, vf1, c11);
              c21 = _mm512_fmadd_ps(vx2, vf1, c21);
              c31 = _mm512_fmadd_ps(vx3, vf1, c31);

              __m512 vf2 = _mm512_loadu_ps(f2 + d);
              c02 = _mm512_fmadd_ps(vx0, vf2, c02);
              c12 = _mm512_fmadd_ps(vx1, vf2, c12);
              c22 = _mm512_fmadd_ps(vx2, vf2, c22);
              c32 = _mm512_fmadd_ps(vx3, vf2, c32);

              __m512 vf3 = _mm512_loadu_ps(f3 + d);
              c03 = _mm512_fmadd_ps(vx0, vf3, c03);
              c13 = _mm512_fmadd_ps(vx1, vf3, c13);
              c23 = _mm512_fmadd_ps(vx2, vf3, c23);
              c33 = _mm512_fmadd_ps(vx3, vf3, c33);
            }
            sum_sq[0] = _mm512_reduce_add_ps(sq0);
            sum_sq[1] = _mm512_reduce_add_ps(sq1);
            sum_sq[2] = _mm512_reduce_add_ps(sq2);
            sum_sq[3] = _mm512_reduce_add_ps(sq3);
          } else {
            for (; d + 16 <= D; d += 16) {
              __m512 vx0 = load_bf16_16_as_f32(x0 + d);
              __m512 vx1 = load_bf16_16_as_f32(x1 + d);
              __m512 vx2 = load_bf16_16_as_f32(x2 + d);
              __m512 vx3 = load_bf16_16_as_f32(x3 + d);

              __m512 vf0 = _mm512_loadu_ps(f0 + d);
              c00 = _mm512_fmadd_ps(vx0, vf0, c00);
              c10 = _mm512_fmadd_ps(vx1, vf0, c10);
              c20 = _mm512_fmadd_ps(vx2, vf0, c20);
              c30 = _mm512_fmadd_ps(vx3, vf0, c30);

              __m512 vf1 = _mm512_loadu_ps(f1 + d);
              c01 = _mm512_fmadd_ps(vx0, vf1, c01);
              c11 = _mm512_fmadd_ps(vx1, vf1, c11);
              c21 = _mm512_fmadd_ps(vx2, vf1, c21);
              c31 = _mm512_fmadd_ps(vx3, vf1, c31);

              __m512 vf2 = _mm512_loadu_ps(f2 + d);
              c02 = _mm512_fmadd_ps(vx0, vf2, c02);
              c12 = _mm512_fmadd_ps(vx1, vf2, c12);
              c22 = _mm512_fmadd_ps(vx2, vf2, c22);
              c32 = _mm512_fmadd_ps(vx3, vf2, c32);

              __m512 vf3 = _mm512_loadu_ps(f3 + d);
              c03 = _mm512_fmadd_ps(vx0, vf3, c03);
              c13 = _mm512_fmadd_ps(vx1, vf3, c13);
              c23 = _mm512_fmadd_ps(vx2, vf3, c23);
              c33 = _mm512_fmadd_ps(vx3, vf3, c33);
            }
          }

          float vals[4][4] = {
              {_mm512_reduce_add_ps(c00), _mm512_reduce_add_ps(c01), _mm512_reduce_add_ps(c02),
               _mm512_reduce_add_ps(c03)},
              {_mm512_reduce_add_ps(c10), _mm512_reduce_add_ps(c11), _mm512_reduce_add_ps(c12),
               _mm512_reduce_add_ps(c13)},
              {_mm512_reduce_add_ps(c20), _mm512_reduce_add_ps(c21), _mm512_reduce_add_ps(c22),
               _mm512_reduce_add_ps(c23)},
              {_mm512_reduce_add_ps(c30), _mm512_reduce_add_ps(c31), _mm512_reduce_add_ps(c32),
               _mm512_reduce_add_ps(c33)},
          };
          for (int64_t dt = d; dt < D; ++dt) {
            const float xv[4] = {
                static_cast<float>(x0[dt]),
                static_cast<float>(x1[dt]),
                static_cast<float>(x2[dt]),
                static_cast<float>(x3[dt]),
            };
            if (r0 == 0) {
              for (int i = 0; i < 4; ++i) sum_sq[i] += xv[i] * xv[i];
            }
            const float fv[4] = {f0[dt], f1[dt], f2[dt], f3[dt]};
            for (int i = 0; i < 4; ++i) {
              for (int j = 0; j < 4; ++j) vals[i][j] += xv[i] * fv[j];
            }
          }
          for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
              tile_mix[i * mix_hc + r0 + j] = vals[i][j];
            }
          }
        }
      }

      if (r0 == 0) {
        for (int64_t i = 0; i < bm; ++i) {
          const at::BFloat16* xm = x_ptr + (m0 + i) * D;
          __m512 sq = _mm512_setzero_ps();
          int64_t d = 0;
          for (; d + 16 <= D; d += 16) {
            __m512 vx = load_bf16_16_as_f32(xm + d);
            sq = _mm512_fmadd_ps(vx, vx, sq);
          }
          float s = _mm512_reduce_add_ps(sq);
          for (; d < D; ++d) {
            float v = static_cast<float>(xm[d]);
            s += v * v;
          }
          sum_sq[i] = s;
        }
      }
      for (int64_t r = r0; r < mix_hc; ++r) {
        const float* fr = fn_ptr + r * D;
        for (int64_t i = 0; i < bm; ++i) {
          const at::BFloat16* xm = x_ptr + (m0 + i) * D;
          __m512 acc = _mm512_setzero_ps();
          int64_t d = 0;
          for (; d + 16 <= D; d += 16) {
            acc = _mm512_fmadd_ps(load_bf16_16_as_f32(xm + d), _mm512_loadu_ps(fr + d), acc);
          }
          float s = _mm512_reduce_add_ps(acc);
          for (; d < D; ++d) {
            s += static_cast<float>(xm[d]) * fr[d];
          }
          tile_mix[i * mix_hc + r] = s;
        }
      }

      for (int64_t i = 0; i < bm; ++i) {
        const int64_t m = m0 + i;
        const float rsqrt = 1.0f / std::sqrt(sum_sq[i] * inv_D + rms_eps_f);
        float* m_row = tile_mix + i * mix_hc;
        for (int64_t r = 0; r < mix_hc; ++r) {
          m_row[r] *= rsqrt;
        }
        sinkhorn_row_impl(
            m_row,
            s_pre,
            s_post,
            s_comb,
            base_ptr,
            pre_ptr + m * K,
            post_ptr + m * K,
            comb_ptr + m * K * K,
            K,
            sinkhorn_iters,
            eps_f);
      }
    }
  });
}
#endif

}  // anonymous namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> hc_split_sinkhorn_cpu(
    const at::Tensor& mixes,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    int64_t hc_mult,
    int64_t sinkhorn_iters,
    double eps) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(mixes);
  TORCH_CHECK(mixes.dim() >= 1, "mixes must be at least 1D");
  const int64_t D = mixes.size(-1);
  const int64_t K = hc_mult;
  TORCH_CHECK(K > 0 && 2 * K + K * K == D, "Invalid mixes last dim: ", D, " for hc_mult: ", K);
  CHECK_EQ(hc_scale.numel(), 3);
  CHECK_EQ(hc_base.numel(), D);

  auto lead_sizes = mixes.sizes().slice(0, mixes.dim() - 1).vec();
  auto pre_sizes = lead_sizes;
  pre_sizes.push_back(K);
  auto comb_sizes = lead_sizes;
  comb_sizes.push_back(K);
  comb_sizes.push_back(K);

  auto opts = mixes.options().dtype(at::kFloat);
  at::Tensor pre = at::empty(pre_sizes, opts);
  at::Tensor post = at::empty(pre_sizes, opts);
  at::Tensor comb = at::empty(comb_sizes, opts);

  const int64_t M = mixes.numel() / D;
  if (M == 0) {
    return std::make_tuple(pre, post, comb);
  }

  at::Tensor scale_f = hc_scale.to(at::kFloat).contiguous();
  at::Tensor base_f = hc_base.to(at::kFloat).contiguous();
  const float* scale_ptr = scale_f.const_data_ptr<float>();
  const float* base_ptr = base_f.const_data_ptr<float>();
  const float eps_f = static_cast<float>(eps);

  float* pre_ptr = pre.data_ptr<float>();
  float* post_ptr = post.data_ptr<float>();
  float* comb_ptr = comb.data_ptr<float>();

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kBFloat16, at::kHalf, mixes.scalar_type(), "hc_split_sinkhorn_cpu", [&] {
        const scalar_t* mix_ptr = mixes.const_data_ptr<scalar_t>();
        at::parallel_for(0, M, 0, [&](int64_t begin, int64_t end) {
          for (int64_t m = begin; m < end; ++m) {
            sinkhorn_row_impl(
                mix_ptr + m * D,
                scale_ptr[0],
                scale_ptr[1],
                scale_ptr[2],
                base_ptr,
                pre_ptr + m * K,
                post_ptr + m * K,
                comb_ptr + m * K * K,
                K,
                sinkhorn_iters,
                eps_f);
          }
        });
      });

  return std::make_tuple(pre, post, comb);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> hc_mix_stats_sinkhorn_cpu(
    const at::Tensor& x_flat,
    const at::Tensor& hc_fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    int64_t hc_mult,
    int64_t sinkhorn_iters,
    double rms_eps,
    double eps) {
  CHECK_INPUT(x_flat);
  CHECK_INPUT(hc_fn);
  CHECK_DIM(2, x_flat);
  CHECK_DIM(2, hc_fn);

  const int64_t M = x_flat.size(0);
  const int64_t D = x_flat.size(1);
  const int64_t K = hc_mult;
  const int64_t mix_hc = hc_fn.size(0);
  TORCH_CHECK(K > 0 && 2 * K + K * K == mix_hc, "Invalid hc_fn rows: ", mix_hc, " for hc_mult: ", K);
  CHECK_EQ(hc_fn.size(1), D);
  CHECK_EQ(hc_scale.numel(), 3);
  CHECK_EQ(hc_base.numel(), mix_hc);

  auto opts = x_flat.options().dtype(at::kFloat);
  at::Tensor pre = at::empty({M, K}, opts);
  at::Tensor post = at::empty({M, K}, opts);
  at::Tensor comb = at::empty({M, K, K}, opts);
  if (M == 0) {
    return std::make_tuple(pre, post, comb);
  }

  at::Tensor fn_f = hc_fn.to(at::kFloat).contiguous();
  at::Tensor scale_f = hc_scale.to(at::kFloat).contiguous();
  at::Tensor base_f = hc_base.to(at::kFloat).contiguous();
  const float* scale_ptr = scale_f.const_data_ptr<float>();
  const float* base_ptr = base_f.const_data_ptr<float>();

#if defined(CPU_CAPABILITY_AVX512)
  if (x_flat.scalar_type() == at::kBFloat16) {
    hc_mix_stats_sinkhorn_bf16_avx512(
        x_flat.const_data_ptr<at::BFloat16>(),
        fn_f.const_data_ptr<float>(),
        scale_ptr[0],
        scale_ptr[1],
        scale_ptr[2],
        base_ptr,
        pre.data_ptr<float>(),
        post.data_ptr<float>(),
        comb.data_ptr<float>(),
        M,
        D,
        K,
        mix_hc,
        sinkhorn_iters,
        static_cast<float>(rms_eps),
        static_cast<float>(eps));
    return std::make_tuple(pre, post, comb);
  }
#endif

  at::Tensor x_f = x_flat.to(at::kFloat);
  at::Tensor rsqrt = at::rsqrt(x_f.square().mean(-1, true) + rms_eps);
  at::Tensor mixes = at::mm(x_f, fn_f.t()) * rsqrt;
  return hc_split_sinkhorn_cpu(mixes, scale_f, base_f, hc_mult, sinkhorn_iters, eps);
}

at::Tensor hc_combine_cpu(const at::Tensor& x_flat, const at::Tensor& pre, int64_t hc) {
  CHECK_INPUT(x_flat);
  CHECK_DIM(2, x_flat);
  TORCH_CHECK(hc > 0 && x_flat.size(1) % hc == 0, "x_flat dim 1 must be divisible by hc");

  const int64_t M = x_flat.size(0);
  const int64_t H = x_flat.size(1) / hc;
  CHECK_EQ(pre.numel(), M * hc);

  at::Tensor out = at::empty({M, H}, x_flat.options());
  if (M == 0) {
    return out;
  }

  at::Tensor pre_f = pre.to(at::kFloat).contiguous();
  if (x_flat.scalar_type() == at::kFloat) {
    return (x_flat.view({M, hc, H}) * pre_f.view({M, hc, 1})).sum(1);
  }

  AT_DISPATCH_REDUCED_FLOATING_TYPES(x_flat.scalar_type(), "hc_combine_cpu", [&] {
    hc_combine_kernel_impl<scalar_t>(
        out.data_ptr<scalar_t>(), x_flat.const_data_ptr<scalar_t>(), pre_f.const_data_ptr<float>(), M, hc, H);
  });
  return out;
}

at::Tensor
mhc_post_cpu(const at::Tensor& x, const at::Tensor& residual, const at::Tensor& post_mix, const at::Tensor& comb) {
  CHECK_EQ(x.scalar_type(), residual.scalar_type());
  CHECK_DIM(2, x);
  at::Tensor x_c = x.contiguous();
  at::Tensor res_c = residual.contiguous();

  const int64_t M = x_c.size(0);
  const int64_t H = x_c.size(1);
  at::Tensor out = at::empty_like(residual);
  if (M == 0) {
    return out;
  }

  TORCH_CHECK(residual.numel() % (M * H) == 0, "residual shape mismatch with x");
  const int64_t K = residual.numel() / (M * H);
  CHECK_EQ(post_mix.numel(), M * K);
  CHECK_EQ(comb.numel(), M * K * K);

  at::Tensor post_f = post_mix.to(at::kFloat).contiguous();
  at::Tensor comb_f = comb.to(at::kFloat).contiguous();

  if (x.scalar_type() == at::kFloat) {
    auto res_3d = res_c.view({M, K, H});
    auto comb_3d = comb_f.view({M, K, K});
    auto post_3d = post_f.view({M, K, 1});
    return (at::bmm(comb_3d.transpose(1, 2), res_3d) + post_3d * x_c.unsqueeze(1)).reshape(residual.sizes());
  }

  AT_DISPATCH_REDUCED_FLOATING_TYPES(x.scalar_type(), "mhc_post_cpu", [&] {
    hc_post_kernel_impl<scalar_t>(
        out.data_ptr<scalar_t>(),
        x_c.const_data_ptr<scalar_t>(),
        res_c.const_data_ptr<scalar_t>(),
        post_f.const_data_ptr<float>(),
        comb_f.const_data_ptr<float>(),
        M,
        K,
        H);
  });
  return out;
}
