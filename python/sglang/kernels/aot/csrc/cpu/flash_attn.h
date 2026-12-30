#pragma once
#include "common.h"
#include "vec.h"
#include "vec_pack.h"

template <typename scalar_t>
inline void fill_stub(scalar_t* __restrict__ out, float val, int size) {
  using Vec = at::vec::Vectorized<scalar_t>;
  constexpr int kVecSize = Vec::size();
  const Vec data_vec = Vec(static_cast<scalar_t>(val));
  int d = 0;
#pragma GCC unroll 4
  for (; d <= size - kVecSize; d += kVecSize) {
    data_vec.store(out + d);
  }
  if (size - d > 0) {
    data_vec.store(out + d, size - d);
  }
}

template <typename scalar_t, int BLOCK_N>
inline void copy_stub(scalar_t* __restrict__ out, const float* __restrict__ input) {
  static_assert(BLOCK_N % 32 == 0);
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;

  constexpr int COLS = BLOCK_N / 16;
  auto store = [&](auto i) {
    constexpr int col = i % COLS;
    // for COLS = 2, 4 use 512bit store
    if constexpr (col % 2 == 0) {
      auto [a_fvec0, a_fvec1] = load_float_vec2(input + col * 16);
      bVec out_bvec = convert_from_float_ext<scalar_t>(a_fvec0, a_fvec1);
      out_bvec.store(out + col * 16);
    }
  };
  Unroll<COLS>{}(store);
}

template <typename scalar_t>
inline void copy_stub(scalar_t* __restrict__ out, const float* __restrict__ acc, float s, int size) {
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  constexpr int kVecSize = bVec::size();
  const fVec s_fvec = fVec(s);
  int d = 0;
#pragma GCC unroll 4
  for (; d <= size - kVecSize; d += kVecSize) {
    auto [a_fvec0, a_fvec1] = load_float_vec2(acc + d);
    a_fvec0 = a_fvec0 * s_fvec;
    a_fvec1 = a_fvec1 * s_fvec;
    bVec out_bvec = convert_from_float_ext<scalar_t>(a_fvec0, a_fvec1);
    out_bvec.store(out + d);
  }
  for (; d < size; ++d) {
    out[d] = static_cast<scalar_t>(acc[d] * s);
  }
}

#if defined(CPU_CAPABILITY_AVX512)
template <>
inline void copy_stub<at::BFloat16>(at::BFloat16* __restrict__ out, const float* __restrict__ acc, float s, int size) {
  const __m512 vscale = _mm512_set1_ps(s);
  int d = 0;
#pragma GCC unroll 4
  for (; d <= size - 32; d += 32) {
    __m512 va0 = _mm512_mul_ps(_mm512_loadu_ps(acc + d), vscale);
    __m512 va1 = _mm512_mul_ps(_mm512_loadu_ps(acc + d + 16), vscale);
    __m512i vb = (__m512i)(_mm512_cvtne2ps_pbh(va1, va0));
    _mm512_storeu_si512(out + d, vb);
  }
  int remainder = size - d;
  if (remainder > 0) {
    if (remainder <= 16) {
      const __mmask16 vmask = (1ULL << remainder) - 1;
      __m512 va = _mm512_mul_ps(_mm512_maskz_loadu_ps(vmask, acc + d), vscale);
      __m256i vb = (__m256i)(_mm512_cvtneps_pbh(va));
      _mm256_mask_storeu_epi16(reinterpret_cast<__m256i*>(out + d), vmask, vb);
    } else {  // remainder > 16
      const __mmask16 vmask = (1ULL << (remainder - 16)) - 1;
      __m512 va0 = _mm512_mul_ps(_mm512_loadu_ps(acc + d), vscale);
      __m512 va1 = _mm512_mul_ps(_mm512_maskz_loadu_ps(vmask, acc + d + 16), vscale);
      __m512i vb = (__m512i)(_mm512_cvtne2ps_pbh(va1, va0));
      const __mmask32 vmask2 = (1ULL << remainder) - 1;
      _mm512_mask_storeu_epi16(reinterpret_cast<__m512i*>(out + d), vmask2, vb);
    }
  }
}
#endif

template <typename scalar_t, int BLOCK_M, int BLOCK_N>
struct flash_attn_softmax {
  static inline void apply(
      float* __restrict__ s_i,
      scalar_t* __restrict__ s_delta2,
      float* __restrict__ v_prime,
      float* __restrict__ s_prime,
      float* __restrict__ m_prime,
      int m_size,
      int n_size,
      int padded_n_size,
      int head_size_v,
      const float sm_scale,
      int row,
      bool is_first = false) {
    using Vec = at::vec::Vectorized<float>;
    const Vec scale_vec = Vec(sm_scale);
    float* __restrict__ s_row = s_i + row * BLOCK_N;
    scalar_t* __restrict__ s_delta_row = s_delta2 + row * BLOCK_N;
    if (n_size == 0) {
      fill_stub(s_delta_row, 0.f, padded_n_size);
      return;
    }
    // s_i <- s_i * scale
    at::vec::map<float>([scale_vec](Vec x) { return x * scale_vec; }, s_row, s_row, n_size);

    // m_i: max value per row
    float m_i = at::vec::reduce_all<float>([](Vec& x, Vec& y) { return at::vec::maximum(x, y); }, s_row, n_size);
    m_i = std::max(m_i, m_prime[row]);
    if (m_i == -std::numeric_limits<float>::infinity()) {
      fill_stub(s_delta_row, 0.f, padded_n_size);
      return;
    }

    // s_i <- exp(s_i - m_i)
    at::vec::map<float>([m_i](Vec x) { return (x - Vec(m_i)).fexp_u20(); }, s_row, s_row, n_size);
    float row_sum = at::vec::reduce_all<float>([](Vec& x, Vec& y) { return x + y; }, s_row, n_size);

    if (is_first) {
      s_prime[row] = row_sum;
      m_prime[row] = m_i;
    } else if (m_i == m_prime[row]) {
      s_prime[row] += row_sum;
    } else {
      float m_delta = std::exp(m_prime[row] - m_i);
      s_prime[row] = s_prime[row] * m_delta + row_sum;
      m_prime[row] = m_i;
      at::vec::map<float>(
          [m_delta](Vec x) { return x * Vec(m_delta); },
          v_prime + row * head_size_v,
          v_prime + row * head_size_v,
          head_size_v);
    }

    // Keep s_delta row-major for the following brgemm(P @ V), and only
    // convert the columns that brgemm will consume.
    fill_stub(s_row + n_size, 0.f, padded_n_size - n_size);
    copy_stub<scalar_t>(s_delta_row, s_row, 1.f, padded_n_size);
  }
};

#if defined(CPU_CAPABILITY_AVX512)
// Fast 2^x for softmax inputs (x <= 0): clamp x >= -126 so vscalefps stays strictly normal
// (avoiding subnormal/underflow microcode assists), and zero lanes < -126 via maskz.
static inline __m512 fexp2_u20_ps(const __m512 vec_src_in) {
  const __m512 vec_c0 = _mm512_set1_ps(0.99981192f);
  const __m512 vec_c1 = _mm512_set1_ps(0.69683878f);
  const __m512 vec_c2 = _mm512_set1_ps(0.22412627f);
  const __m512 vec_c3 = _mm512_set1_ps(0.07901990f);
  const __m512 vec_min = _mm512_set1_ps(-126.f);

  const __mmask16 in_range = _mm512_cmp_ps_mask(vec_src_in, vec_min, _CMP_GE_OS);
  const __m512 x = _mm512_max_ps(vec_src_in, vec_min);
  const __m512 n = _mm512_roundscale_ps(x, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
  const __m512 f = _mm512_sub_ps(x, n);

  __m512 p = _mm512_fmadd_ps(f, vec_c3, vec_c2);
  p = _mm512_fmadd_ps(f, p, vec_c1);
  p = _mm512_fmadd_ps(f, p, vec_c0);
  return _mm512_maskz_scalef_ps(in_range, p, n);
}

template <int BLOCK_M, int BLOCK_N>
struct flash_attn_softmax<at::BFloat16, BLOCK_M, BLOCK_N> {
  static inline void apply(
      float* __restrict__ s_i,
      at::BFloat16* __restrict__ s_delta2,
      float* __restrict__ v_prime,
      float* __restrict__ s_prime,
      float* __restrict__ m_prime,
      int m_size,
      int n_size,
      int padded_n_size,
      int head_size_v,
      const float sm_scale,
      int row,
      bool is_first = false) {
    const float* __restrict__ s_row = s_i + row * BLOCK_N;
    at::BFloat16* __restrict__ s_delta_row = s_delta2 + row * BLOCK_N;
    if (n_size == 0) {
      fill_stub(s_delta_row, 0.f, padded_n_size);
      return;
    }

    constexpr float NEG_INF = -std::numeric_limits<float>::infinity();
    const __m512 vneg_inf = _mm512_set1_ps(NEG_INF);
    const __m512 vscale = _mm512_set1_ps(sm_scale);

    const int n_remainder = n_size & 15;
    const __mmask16 vmask = static_cast<__mmask16>((1ULL << n_remainder) - 1);

    // Pass 1: 2-way max reduction without touching s_i (when sm_scale > 0, max(s*scale) == max(s)*scale).
    float row_max;
    if (sm_scale > 0.f) {
      __m512 vmax0 = vneg_inf;
      __m512 vmax1 = vneg_inf;
      int n = 0;
      for (; n <= n_size - 32; n += 32) {
        vmax0 = _mm512_max_ps(vmax0, _mm512_loadu_ps(s_row + n));
        vmax1 = _mm512_max_ps(vmax1, _mm512_loadu_ps(s_row + n + 16));
      }
      for (; n <= n_size - 16; n += 16) {
        vmax0 = _mm512_max_ps(vmax0, _mm512_loadu_ps(s_row + n));
      }
      if (n_remainder > 0) {
        vmax0 = _mm512_max_ps(vmax0, _mm512_mask_loadu_ps(vneg_inf, vmask, s_row + n));
      }
      row_max = _mm512_reduce_max_ps(_mm512_max_ps(vmax0, vmax1)) * sm_scale;
    } else {
      __m512 vmax0 = vneg_inf;
      __m512 vmax1 = vneg_inf;
      int n = 0;
      for (; n <= n_size - 32; n += 32) {
        vmax0 = _mm512_max_ps(vmax0, _mm512_mul_ps(_mm512_loadu_ps(s_row + n), vscale));
        vmax1 = _mm512_max_ps(vmax1, _mm512_mul_ps(_mm512_loadu_ps(s_row + n + 16), vscale));
      }
      for (; n <= n_size - 16; n += 16) {
        vmax0 = _mm512_max_ps(vmax0, _mm512_mul_ps(_mm512_loadu_ps(s_row + n), vscale));
      }
      if (n_remainder > 0) {
        vmax0 = _mm512_max_ps(vmax0, _mm512_mul_ps(_mm512_mask_loadu_ps(vneg_inf, vmask, s_row + n), vscale));
      }
      row_max = _mm512_reduce_max_ps(_mm512_max_ps(vmax0, vmax1));
    }

    const float prev_m = m_prime[row];
    const float m_i = std::max(row_max, prev_m);
    if (m_i == NEG_INF) {
      fill_stub(s_delta_row, 0.f, padded_n_size);
      return;
    }

    // Pass 2: 4-way fused exp2(s * (sm_scale*log2e) - m_i*log2e) -> sum + 512-bit BF16 store.
    constexpr float kLog2e = 1.4426950408889634074f;
    const __m512 vscale_log2e = _mm512_set1_ps(sm_scale * kLog2e);
    const __m512 vneg_mi_log2e = _mm512_set1_ps(-m_i * kLog2e);
    __m512 vsum0 = _mm512_setzero_ps();
    __m512 vsum1 = _mm512_setzero_ps();
    __m512 vsum2 = _mm512_setzero_ps();
    __m512 vsum3 = _mm512_setzero_ps();
    int n = 0;
    for (; n <= n_size - 64; n += 64) {
      __m512 va0 = fexp2_u20_ps(_mm512_fmadd_ps(_mm512_loadu_ps(s_row + n), vscale_log2e, vneg_mi_log2e));
      __m512 va1 = fexp2_u20_ps(_mm512_fmadd_ps(_mm512_loadu_ps(s_row + n + 16), vscale_log2e, vneg_mi_log2e));
      __m512 va2 = fexp2_u20_ps(_mm512_fmadd_ps(_mm512_loadu_ps(s_row + n + 32), vscale_log2e, vneg_mi_log2e));
      __m512 va3 = fexp2_u20_ps(_mm512_fmadd_ps(_mm512_loadu_ps(s_row + n + 48), vscale_log2e, vneg_mi_log2e));
      vsum0 = _mm512_add_ps(vsum0, va0);
      vsum1 = _mm512_add_ps(vsum1, va1);
      vsum2 = _mm512_add_ps(vsum2, va2);
      vsum3 = _mm512_add_ps(vsum3, va3);
      _mm512_storeu_si512(s_delta_row + n, (__m512i)(_mm512_cvtne2ps_pbh(va1, va0)));
      _mm512_storeu_si512(s_delta_row + n + 32, (__m512i)(_mm512_cvtne2ps_pbh(va3, va2)));
    }
    for (; n <= n_size - 32; n += 32) {
      __m512 va0 = fexp2_u20_ps(_mm512_fmadd_ps(_mm512_loadu_ps(s_row + n), vscale_log2e, vneg_mi_log2e));
      __m512 va1 = fexp2_u20_ps(_mm512_fmadd_ps(_mm512_loadu_ps(s_row + n + 16), vscale_log2e, vneg_mi_log2e));
      vsum0 = _mm512_add_ps(vsum0, va0);
      vsum1 = _mm512_add_ps(vsum1, va1);
      _mm512_storeu_si512(s_delta_row + n, (__m512i)(_mm512_cvtne2ps_pbh(va1, va0)));
    }
    for (; n <= n_size - 16; n += 16) {
      __m512 va = fexp2_u20_ps(_mm512_fmadd_ps(_mm512_loadu_ps(s_row + n), vscale_log2e, vneg_mi_log2e));
      vsum0 = _mm512_add_ps(vsum0, va);
      __m256i vb = (__m256i)(_mm512_cvtneps_pbh(va));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(s_delta_row + n), vb);
    }
    if (n_remainder > 0) {
      __m512 va =
          fexp2_u20_ps(_mm512_fmadd_ps(_mm512_mask_loadu_ps(vneg_inf, vmask, s_row + n), vscale_log2e, vneg_mi_log2e));
      vsum0 = _mm512_add_ps(vsum0, va);
      __m256i vb = (__m256i)(_mm512_cvtneps_pbh(va));
      _mm256_mask_storeu_epi16(reinterpret_cast<__m256i*>(s_delta_row + n), vmask, vb);
    }

    // Zero-pad s_delta[n_size .. padded_n_size) (handles both 16-alignment tail and causal mask tail).
    const int pad_size = padded_n_size - n_size;
    if (pad_size > 0) {
      if (pad_size <= 32) {
        const __m512i vzero = _mm512_setzero_si512();
        const __mmask32 vmask2 = static_cast<__mmask32>((1ULL << pad_size) - 1);
        _mm512_mask_storeu_epi16(reinterpret_cast<__m512i*>(s_delta_row + n_size), vmask2, vzero);
      } else {
        fill_stub(s_delta_row + n_size, 0.f, pad_size);
      }
    }

    const float row_sum = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(vsum0, vsum1), _mm512_add_ps(vsum2, vsum3)));
    if (is_first) {
      s_prime[row] = row_sum;
      m_prime[row] = m_i;
    } else if (m_i == prev_m) {
      s_prime[row] += row_sum;
    } else {
      const float m_delta = std::exp(prev_m - m_i);
      s_prime[row] = s_prime[row] * m_delta + row_sum;
      m_prime[row] = m_i;

      // v' <- v' * m_delta
      const __m512 vmdelta = _mm512_set1_ps(m_delta);
      float* __restrict__ v_row = v_prime + row * head_size_v;
      const int v_remainder = head_size_v & 15;
      const __mmask16 vmask1 = static_cast<__mmask16>((1ULL << v_remainder) - 1);
      int k = 0;
      for (; k <= head_size_v - 16; k += 16) {
        _mm512_storeu_ps(v_row + k, _mm512_mul_ps(_mm512_loadu_ps(v_row + k), vmdelta));
      }
      if (v_remainder > 0) {
        _mm512_mask_storeu_ps(v_row + k, vmask1, _mm512_mul_ps(_mm512_maskz_loadu_ps(vmask1, v_row + k), vmdelta));
      }
    }
  }
};
#endif

// Partition [0, total_tasks) across threads by FLOP prefix sum,
// preserving contiguous task ranges per thread for L2 KV reuse.
template <typename func_t>
inline void parallel_for_cost(
    int num_heads, int total_q_blocks, const int64_t* __restrict__ q_prefix_cost, int total_tasks, const func_t& f) {
  const int64_t head_cost = (q_prefix_cost != nullptr && total_q_blocks > 0) ? q_prefix_cost[total_q_blocks] : 0;
  const int64_t total_cost = static_cast<int64_t>(num_heads) * head_cost;
  if (total_cost <= 0) {
    parallel_for(total_tasks, f);
    return;
  }

  const int num_threads = at::get_num_threads();
  auto task_at_cost = [&](int64_t target) -> int {
    if (target <= 0) {
      return 0;
    }
    if (target >= total_cost) {
      return total_tasks;
    }
    const int64_t h = target / head_cost;
    const int64_t rem = target % head_cost;
    int qb = static_cast<int>(std::lower_bound(q_prefix_cost, q_prefix_cost + total_q_blocks + 1, rem) - q_prefix_cost);
    if (qb > 0 && (q_prefix_cost[qb] - rem) > (rem - q_prefix_cost[qb - 1])) {
      --qb;
    }
    return std::min<int>(static_cast<int>(h) * total_q_blocks + qb, total_tasks);
  };

  parallel_for(num_threads, [&](int raw_begin, int raw_end) {
    const int begin = (raw_begin == 0) ? 0 : task_at_cost((total_cost * raw_begin) / num_threads);
    const int end = (raw_end == num_threads) ? total_tasks : task_at_cost((total_cost * raw_end) / num_threads);
    if (begin < end) {
      f(begin, end);
    }
  });
}
