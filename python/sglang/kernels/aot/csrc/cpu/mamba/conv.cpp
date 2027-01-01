#include "common.h"
#include "gemm.h"
#include "vec.h"

namespace {

template <typename scalar_t>
inline void copy_stub(scalar_t* __restrict__ y, const scalar_t* __restrict__ x, int64_t size) {
  using Vec = at::vec::Vectorized<scalar_t>;
  const bool is_padding = (x == nullptr);
  for (int64_t d = 0; d < size; d += Vec::size()) {
    Vec data_vec = is_padding ? Vec(0.f) : Vec::loadu(x + d);
    data_vec.store(y + d);
  }
}

// no remainder
template <typename scalar_t>
void inline update_conv_state(
    scalar_t* __restrict__ conv_states,
    const scalar_t* __restrict__ input,
    int64_t width,
    int64_t dim,
    int64_t seqlen,
    bool has_initial_states) {
  // width for `conv_states`
  int64_t width1 = width - 1;
  int64_t w = 0;
  for (; w < width1 - seqlen; ++w) {
    scalar_t* y = conv_states + w * dim;
    const scalar_t* x = has_initial_states ? conv_states + (w + seqlen) * dim : nullptr;
    copy_stub(y, x, dim);
  }
  for (; w < width1; ++w) {
    scalar_t* y = conv_states + w * dim;
    const scalar_t* x = input + (w + seqlen - width1) * dim;
    copy_stub(y, x, dim);
  }
}

// A : [M, BLOCK_N]
// B : [BLOCK_N, K], prepacked as [K/2, BLOCK_N, 2] (BF16) or [K, BLOCK_N] (FP32)
// C : [M, BLOCK_N]
// bias : [BLOCK_N]
//
// lda : leading dimension of `input` and `out`
//
template <typename scalar_t, typename weight_t, int K, int BLOCK_N, bool has_bias, bool has_silu>
struct tinygemm_kernel {
  static inline void apply(
      const scalar_t* __restrict__ A,
      const weight_t* __restrict__ B,
      scalar_t* __restrict__ C,
      const weight_t* __restrict__ bias,
      const scalar_t* __restrict__ conv_states,
      bool has_initial_state,
      int64_t M,
      int64_t lda,
      bool is_first_token) {
    TORCH_CHECK(false, "tinygemm_kernel: scalar path not implemented!");
  }
};

#if defined(CPU_CAPABILITY_AVX512)
template <int K, int BLOCK_N, bool has_bias, bool has_silu>
struct tinygemm_kernel<at::BFloat16, at::BFloat16, K, BLOCK_N, has_bias, has_silu> {
  static inline void apply(
      const at::BFloat16* __restrict__ A,
      const at::BFloat16* __restrict__ B,
      at::BFloat16* __restrict__ C,
      const at::BFloat16* __restrict__ bias,
      const at::BFloat16* __restrict__ conv_states,
      bool has_initial_state,
      int64_t M,
      int64_t lda,
      bool is_first_token) {
    assert(K == 4);
    constexpr int ROWS = K;
    constexpr int COLS = BLOCK_N / block_size_n();

    // leading dimension size for b for next block [K/2, 32, 2]
    constexpr int ldb = block_size_n() * K;

    __m512bh va[ROWS * COLS];
    __m512bh vb[ROWS * COLS];
    __m512 vc[COLS * 2];

    // k: {-3, -2, -1} -> {0, 1, 2}
    auto set_conv_states = [&](int k, int col) -> __m512i {
      return has_initial_state ? _mm512_loadu_si512(conv_states + (k + K - 1) * lda + col * 32)
                               : _mm512_setzero_si512();
    };

#define MM512_LOAD_A(idx)                                                 \
  ((idx) < 0 && is_first_token) ? (__m512bh)(set_conv_states((idx), col)) \
                                : (__m512bh)(_mm512_loadu_si512(A + (idx) * lda + col * 32))

#define MM512_PACK_A(ap, bp, a, b)                       \
  do {                                                   \
    __m512i r0 = (__m512i)(a);                           \
    __m512i r1 = (__m512i)(b);                           \
    __m512i d0 = _mm512_unpacklo_epi16(r0, r1);          \
    __m512i d1 = _mm512_unpackhi_epi16(r0, r1);          \
    r0 = _mm512_shuffle_i32x4(d0, d1, 0x88);             \
    r1 = _mm512_shuffle_i32x4(d0, d1, 0xdd);             \
    (ap) = (__m512bh)_mm512_shuffle_i32x4(r0, r1, 0x88); \
    (bp) = (__m512bh)_mm512_shuffle_i32x4(r0, r1, 0xdd); \
  } while (0)

    // step 0 : preload a at time step [-3][-2][-1]
    auto preloada = [&](auto i) {
      constexpr int col = i;
      int64_t m = 0;
      va[1 * COLS + col] = MM512_LOAD_A(m - 3);
      va[2 * COLS + col] = MM512_LOAD_A(m - 2);
      va[3 * COLS + col] = MM512_LOAD_A(m - 1);
    };
    Unroll<COLS>{}(preloada);

    auto loada = [&](auto i, int64_t m) {
      constexpr int col = i;
      // update previous time step
      va[0 * COLS + col] = va[1 * COLS + col];
      va[1 * COLS + col] = va[2 * COLS + col];
      va[2 * COLS + col] = va[3 * COLS + col];
      // load current time step
      va[3 * COLS + col] = MM512_LOAD_A(m);
    };

    // step 1 : load weight for just once
    auto loadb = [&](auto i) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;
      vb[row * COLS + col] = (__m512bh)(_mm512_loadu_si512(B + col * ldb + row * 32));
    };
    Unroll<ROWS * COLS>{}(loadb);

    // [NB] accumulates 4x32 bfloat16 blocks
    //
    //   +------------+------------+
    //   |    col0    |    col1    |
    //   +------------+------------+
    //   |  va0  va1  |  va0  va1  |
    //   |  va2  va3  |  va2  va3  |
    //   +------------+------------+
    //   |  vc0  vc1  |  vc0  vc1  |
    //   +------------+------------+
    //
    //  * va and vb shares the same memory layout
    //  * block_n 32 with 4 rows equals to 4 registers
    //  * 37 uops with avx512bf16 v.s. 57 uops with avx512f
    //
    auto compute = [&](auto i) {
      constexpr int col = i;

      // init accumulators
      if constexpr (has_bias) {
        __m512i b16 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(bias + col * 32));
        vc[col * 2 + 0] = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(b16, 0));
        vc[col * 2 + 1] = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(b16, 1));
      } else {
        vc[col * 2 + 0] = _mm512_set1_ps(0.f);
        vc[col * 2 + 1] = _mm512_set1_ps(0.f);
      }

      // convert to vnni2 format
      __m512bh va0, va1, va2, va3;
      MM512_PACK_A(va0, va1, va[0 * COLS + col], va[1 * COLS + col]);
      MM512_PACK_A(va2, va3, va[2 * COLS + col], va[3 * COLS + col]);

      // accumulate
      vc[col * 2 + 0] = _mm512_dpbf16_ps(vc[col * 2 + 0], va0, vb[0 * COLS + col]);
      vc[col * 2 + 0] = _mm512_dpbf16_ps(vc[col * 2 + 0], va2, vb[2 * COLS + col]);
      vc[col * 2 + 1] = _mm512_dpbf16_ps(vc[col * 2 + 1], va1, vb[1 * COLS + col]);
      vc[col * 2 + 1] = _mm512_dpbf16_ps(vc[col * 2 + 1], va3, vb[3 * COLS + col]);
    };

    using fVec = at::vec::Vectorized<float>;
    using bVec = at::vec::Vectorized<at::BFloat16>;
    auto storec = [&](auto i, int64_t m) {
      constexpr int col = i;
      fVec x0 = fVec(vc[col * 2 + 0]);
      fVec x1 = fVec(vc[col * 2 + 1]);
      if constexpr (has_silu) {
        x0 = fast_silu(x0);
        x1 = fast_silu(x1);
      }
      bVec out_vec = convert_from_float_ext<at::BFloat16>(x0, x1);
      out_vec.store(C + m * lda + col * 32);
    };

    for (int64_t m = 0; m < M; ++m) {
      // step 3.a : load a at current time step
      Unroll<COLS>{}(loada, m);
      // step 3.b : accumulate for window size (4)
      Unroll<COLS>{}(compute);
      // step 3.c : store c at current time step
      Unroll<COLS>{}(storec, m);
    }
  }
};

// BF16 activation with FP32 weight packed as [BLOCK_N/32, K, 32]
template <int K, int BLOCK_N, bool has_bias, bool has_silu>
struct tinygemm_kernel<at::BFloat16, float, K, BLOCK_N, has_bias, has_silu> {
  static inline void apply(
      const at::BFloat16* __restrict__ A,
      const float* __restrict__ B,
      at::BFloat16* __restrict__ C,
      const float* __restrict__ bias,
      const at::BFloat16* __restrict__ conv_states,
      bool has_initial_state,
      int64_t M,
      int64_t lda,
      bool is_first_token) {
    assert(K == 4);
    constexpr int ROWS = K;
    constexpr int COLS = BLOCK_N / block_size_n();
    constexpr int ldb = block_size_n() * K;

    __m512i va[ROWS * COLS];
    __m512 vb0[ROWS * COLS];
    __m512 vb1[ROWS * COLS];
    __m512 vc[COLS * 2];

    auto load_a = [&](int64_t idx, int col) -> __m512i {
      if (idx < 0 && is_first_token) {
        return has_initial_state ? _mm512_loadu_si512(conv_states + (idx + K - 1) * lda + col * 32)
                                 : _mm512_setzero_si512();
      }
      return _mm512_loadu_si512(A + idx * lda + col * 32);
    };

    Unroll<COLS>{}([&](auto col) {
      va[1 * COLS + col] = load_a(-3, col);
      va[2 * COLS + col] = load_a(-2, col);
      va[3 * COLS + col] = load_a(-1, col);
    });

    Unroll<ROWS * COLS>{}([&](auto i) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;
      vb0[row * COLS + col] = _mm512_loadu_ps(B + col * ldb + row * 32);
      vb1[row * COLS + col] = _mm512_loadu_ps(B + col * ldb + row * 32 + 16);
    });

    using fVec = at::vec::Vectorized<float>;
    using bVec = at::vec::Vectorized<at::BFloat16>;

    for (int64_t m = 0; m < M; ++m) {
      Unroll<COLS>{}([&](auto col) {
        va[0 * COLS + col] = va[1 * COLS + col];
        va[1 * COLS + col] = va[2 * COLS + col];
        va[2 * COLS + col] = va[3 * COLS + col];
        va[3 * COLS + col] = load_a(m, col);
      });

      Unroll<COLS>{}([&](auto col) {
        if constexpr (has_bias) {
          vc[col * 2 + 0] = _mm512_loadu_ps(bias + col * 32);
          vc[col * 2 + 1] = _mm512_loadu_ps(bias + col * 32 + 16);
        } else {
          vc[col * 2 + 0] = _mm512_setzero_ps();
          vc[col * 2 + 1] = _mm512_setzero_ps();
        }
        Unroll<ROWS>{}([&](auto row) {
          __m512i a16 = va[row * COLS + col];
          vc[col * 2 + 0] = _mm512_fmadd_ps(
              CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(a16, 0)), vb0[row * COLS + col], vc[col * 2 + 0]);
          vc[col * 2 + 1] = _mm512_fmadd_ps(
              CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(a16, 1)), vb1[row * COLS + col], vc[col * 2 + 1]);
        });
      });

      Unroll<COLS>{}([&](auto col) {
        fVec x0(vc[col * 2 + 0]);
        fVec x1(vc[col * 2 + 1]);
        if constexpr (has_silu) {
          x0 = fast_silu(x0);
          x1 = fast_silu(x1);
        }
        bVec out_vec = convert_from_float_ext<at::BFloat16>(x0, x1);
        out_vec.store(C + m * lda + col * 32);
      });
    }
  }
};
#endif

#define LAUNCH_TINYGEMM_KERNEL(K, NB_SIZE)                                                            \
  tinygemm_kernel<scalar_t, weight_t, K, NB_SIZE, has_bias, has_silu>::apply(                         \
      input + bs * seqlen * dim + mb_start * dim + nb_start,                                          \
      weight + nb_start * width,                                                                      \
      out + bs * seqlen * dim + mb_start * dim + nb_start,                                            \
      has_bias ? bias + nb_start : nullptr,                                                           \
      has_initial_states_value ? conv_states + conv_state_index * (K - 1) * dim + nb_start : nullptr, \
      has_initial_states_value,                                                                       \
      mb_size,                                                                                        \
      dim,                                                                                            \
      mb_start == 0);

template <typename scalar_t, typename weight_t>
void causal_conv1d_fwd_kernel_impl(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ input,
    const weight_t* __restrict__ weight,
    const weight_t* __restrict__ bias,
    scalar_t* __restrict__ conv_states,
    const int32_t* __restrict__ conv_indices,
    const bool* __restrict__ has_initial_state,
    bool silu_activation,
    int64_t batch,
    int64_t dim,
    int64_t seqlen,
    int64_t width,
    int64_t num_seq_blocks,
    int64_t pad_slot_id) {
  // handle 32 x 64 per block
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n() * 2;
  const int64_t NB = div_up(dim, BLOCK_N);

  const int64_t num_blocks_per_seq = div_up(seqlen, BLOCK_M);
  const bool has_conv_states = conv_states != nullptr;
  const bool has_conv_indices = conv_indices != nullptr;

  // parallel on [batch, seq, NB]
  AT_DISPATCH_BOOL2(bias != nullptr, has_bias, silu_activation, has_silu, [&] {
    at::parallel_for(0, num_seq_blocks * NB, 0, [&](int64_t begin, int64_t end) {
      int64_t mb{0}, nb{0};
      data_index_init(begin, mb, num_seq_blocks, nb, NB);

      for (int64_t i = begin; i < end; ++i) {
        int64_t bs = mb / num_blocks_per_seq;

        int64_t mb_start = (mb % num_blocks_per_seq) * BLOCK_M;
        int64_t mb_size = std::min(seqlen - mb_start, BLOCK_M);
        int64_t nb_start = nb * BLOCK_N;
        int64_t nb_size = std::min(dim - nb_start, BLOCK_N);

        int32_t conv_state_index = has_conv_indices ? conv_indices[bs] : bs;
        if (has_conv_indices && conv_state_index == pad_slot_id) {
          for (int64_t m = 0; m < mb_size; ++m) {
            std::memset(out + bs * seqlen * dim + (mb_start + m) * dim + nb_start, 0, nb_size * sizeof(scalar_t));
          }
          data_index_step(mb, num_seq_blocks, nb, NB);
          continue;
        }
        const bool has_initial_states_value = has_conv_states && has_initial_state != nullptr && has_initial_state[bs];

        switch (width << 4 | nb_size >> 4) {
          case 0x42:
            LAUNCH_TINYGEMM_KERNEL(4, 32);
            break;
          case 0x44:
            LAUNCH_TINYGEMM_KERNEL(4, 64);
            break;
          default:
            TORCH_CHECK(false, "Unexpected block size, ", width, " x ", nb_size);
        }

        // move to the next index
        data_index_step(mb, num_seq_blocks, nb, NB);
      }
    });
  });

  // update conv_states if necessary
  if (has_conv_states) {
    at::parallel_for(0, batch, 0, [&](int64_t begin, int64_t end) {
      for (int64_t bs = begin; bs < end; ++bs) {
        int32_t conv_state_index = has_conv_indices ? conv_indices[bs] : bs;
        if (has_conv_indices && conv_state_index == pad_slot_id) {
          continue;
        }
        const bool has_init = has_initial_state != nullptr && has_initial_state[bs];
        update_conv_state(
            conv_states + conv_state_index * (width - 1) * dim,
            input + bs * seqlen * dim,
            width,
            dim,
            seqlen,
            has_init);
      }
    });
  }
}

#define LAUNCH_TINYGEMM_VARLEN_KERNEL(K, NB_SIZE)                                                     \
  tinygemm_kernel<scalar_t, weight_t, K, NB_SIZE, has_bias, has_silu>::apply(                         \
      input + batch_offset * dim + mb_start * dim + nb_start,                                         \
      weight + nb_start * width,                                                                      \
      out + batch_offset * dim + mb_start * dim + nb_start,                                           \
      has_bias ? bias + nb_start : nullptr,                                                           \
      has_initial_states_value ? conv_states + conv_state_index * (K - 1) * dim + nb_start : nullptr, \
      has_initial_states_value,                                                                       \
      mb_size,                                                                                        \
      dim,                                                                                            \
      mb_start == 0);

template <typename scalar_t, typename weight_t>
void causal_conv1d_fwd_varlen_kernel_impl(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ input,
    const weight_t* __restrict__ weight,
    const weight_t* __restrict__ bias,
    scalar_t* __restrict__ conv_states,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ conv_indices,
    const bool* __restrict__ has_initial_state,
    const int32_t* __restrict__ block_indices,
    bool silu_activation,
    int64_t batch,
    int64_t dim,
    int64_t width,
    int64_t num_seq_blocks,
    int64_t pad_slot_id) {
  // handle 32 x 64 per block
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n() * 2;
  const int64_t NB = div_up(dim, BLOCK_N);

  const bool has_conv_states = conv_states != nullptr;
  const bool has_conv_indices = conv_indices != nullptr;

  // parallel on [batch, seq, NB]
  AT_DISPATCH_BOOL2(bias != nullptr, has_bias, silu_activation, has_silu, [&] {
    at::parallel_for(0, num_seq_blocks * NB, 0, [&](int64_t begin, int64_t end) {
      int64_t mb{0}, nb{0};
      data_index_init(begin, mb, num_seq_blocks, nb, NB);

      for (int64_t i = begin; i < end; ++i) {
        int32_t bs = block_indices[mb * 2 + 0];
        int32_t batch_offset = query_start_loc[bs];
        int32_t seqlen = query_start_loc[bs + 1] - query_start_loc[bs];

        int64_t mb_start = block_indices[mb * 2 + 1] * BLOCK_M;
        int64_t mb_size = std::min(seqlen - mb_start, BLOCK_M);
        int64_t nb_start = nb * BLOCK_N;
        int64_t nb_size = std::min(dim - nb_start, BLOCK_N);

        int32_t conv_state_index = has_conv_indices ? conv_indices[bs] : bs;
        if (has_conv_indices && conv_state_index == pad_slot_id) {
          for (int64_t m = 0; m < mb_size; ++m) {
            std::memset(out + batch_offset * dim + (mb_start + m) * dim + nb_start, 0, nb_size * sizeof(scalar_t));
          }
          data_index_step(mb, num_seq_blocks, nb, NB);
          continue;
        }
        const bool has_initial_states_value = has_conv_states && has_initial_state != nullptr && has_initial_state[bs];

        switch (width << 4 | nb_size >> 4) {
          case 0x42:
            LAUNCH_TINYGEMM_VARLEN_KERNEL(4, 32);
            break;
          case 0x44:
            LAUNCH_TINYGEMM_VARLEN_KERNEL(4, 64);
            break;
          default:
            TORCH_CHECK(false, "Unexpected block size, ", width, " x ", nb_size);
        }

        // move to the next index
        data_index_step(mb, num_seq_blocks, nb, NB);
      }
    });
  });

  // update conv_states if necessary
  if (has_conv_states) {
    at::parallel_for(0, batch, 0, [&](int64_t begin, int64_t end) {
      for (int64_t bs = begin; bs < end; ++bs) {
        int32_t conv_state_index = has_conv_indices ? conv_indices[bs] : bs;
        if (has_conv_indices && conv_state_index == pad_slot_id) {
          continue;
        }
        int32_t seqlen = query_start_loc[bs + 1] - query_start_loc[bs];
        int32_t batch_offset = query_start_loc[bs];
        const bool has_init = has_initial_state != nullptr && has_initial_state[bs];
        update_conv_state(
            conv_states + conv_state_index * (width - 1) * dim,
            input + batch_offset * dim,
            width,
            dim,
            seqlen,
            has_init);
      }
    });
  }
}

template <typename scalar_t, typename weight_t>
void causal_conv1d_update_kernel_impl(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ input,
    scalar_t* __restrict__ conv_states,
    const weight_t* __restrict__ weight,
    const weight_t* __restrict__ bias,
    const int32_t* __restrict__ conv_indices,
    bool silu_activation,
    int64_t batch,
    int64_t dim,
    int64_t seqlen,
    int64_t width,
    int64_t pad_slot_id) {
  // handle 32 x 64 per block
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n() * 2;
  const int64_t NB = div_up(dim, BLOCK_N);

  const bool has_conv_indices = conv_indices != nullptr;

  // parallel on [batch, NB]
  AT_DISPATCH_BOOL2(bias != nullptr, has_bias, silu_activation, has_silu, [&] {
    at::parallel_for(0, batch * NB, 0, [&](int64_t begin, int64_t end) {
      int64_t bs{0}, nb{0};
      data_index_init(begin, bs, batch, nb, NB);

      for (int64_t i = begin; i < end; ++i) {
        int64_t mb_start = 0;
        int64_t mb_size = 1;
        int64_t nb_start = nb * BLOCK_N;
        int64_t nb_size = std::min(dim - nb_start, BLOCK_N);

        const bool has_initial_states_value = true;
        int32_t conv_state_index = has_conv_indices ? conv_indices[bs] : bs;
        if (has_conv_indices && conv_state_index == pad_slot_id) {
          std::memset(out + bs * dim + nb_start, 0, nb_size * sizeof(scalar_t));
          data_index_step(bs, batch, nb, NB);
          continue;
        }

        switch (width << 4 | nb_size >> 4) {
          case 0x42:
            LAUNCH_TINYGEMM_KERNEL(4, 32);
            break;
          case 0x44:
            LAUNCH_TINYGEMM_KERNEL(4, 64);
            break;
          default:
            TORCH_CHECK(false, "Unexpected block size, ", width, " x ", nb_size);
        }

        // move to the next index
        data_index_step(bs, batch, nb, NB);
      }
    });
  });

#define CONV_STATE_INDEXR(w) conv_states + conv_state_index*(width - 1) * dim + (w) * dim

  // update conv_states
  at::parallel_for(0, batch, 0, [&](int64_t begin, int64_t end) {
    for (int64_t bs = begin; bs < end; ++bs) {
      // update old states, range [1, width - 1)
      int32_t conv_state_index = has_conv_indices ? conv_indices[bs] : bs;
      if (has_conv_indices && conv_state_index == pad_slot_id) {
        continue;
      }
      for (int64_t w = 1; w < width - 1; ++w) {
        std::memcpy(CONV_STATE_INDEXR(w - 1), CONV_STATE_INDEXR(w), dim * sizeof(scalar_t));
      }
      // copy new states
      std::memcpy(CONV_STATE_INDEXR(width - 2), input + bs * dim, dim * sizeof(scalar_t));
    }
  });
}

inline void
validate_conv_state_indices(const int32_t* conv_indices, int64_t batch, int64_t num_cache_lines, int64_t pad_slot_id) {
  if (conv_indices == nullptr) {
    TORCH_CHECK(
        batch <= num_cache_lines,
        "conv state index out of range: batch=",
        batch,
        " > num_cache_lines=",
        num_cache_lines);
    return;
  }
  for (int64_t bs = 0; bs < batch; ++bs) {
    int32_t idx = conv_indices[bs];
    if (idx == pad_slot_id) {
      continue;
    }
    TORCH_CHECK(
        idx >= 0 && idx < num_cache_lines,
        "conv state index out of range: ",
        idx,
        " not in [0, ",
        num_cache_lines,
        ")");
  }
}

}  // anonymous namespace

// from [dim, width] or [N, K]
// to [N/BLOCK_N, K/2, BLOCK_N, 2] (BF16/FP16) or [N/BLOCK_N, K, BLOCK_N] (FP32)
at::Tensor causal_conv1d_weight_pack(const at::Tensor& weight) {
  CHECK_INPUT(weight);

  int64_t dim = weight.size(0);
  int64_t width = weight.size(1);
  constexpr int64_t BLOCK_N = block_size_n();
  TORCH_CHECK(width == 4, "causal_conv1d_weight_pack: support only width of 4");
  TORCH_CHECK(dim % BLOCK_N == 0, "causal_conv1d_weight_pack: invalid dim size ", dim);

  const int64_t N = dim;
  const int64_t NB = div_up(N, BLOCK_N);

  auto packed_weight = at::empty_like(weight);
  if (weight.scalar_type() == at::kFloat) {
    const float* w_data = weight.data_ptr<float>();
    float* packed_data = packed_weight.data_ptr<float>();
    at::parallel_for(0, NB * width * BLOCK_N, 0, [&](int64_t begin, int64_t end) {
      int64_t nb{0}, k{0}, n{0};
      data_index_init(begin, nb, NB, k, width, n, BLOCK_N);
      for (int64_t i = begin; i < end; ++i) {
        packed_data[i] = w_data[(nb * BLOCK_N + n) * width + k];
        data_index_step(nb, NB, k, width, n, BLOCK_N);
      }
    });
    return packed_weight;
  }

  const int64_t K2 = width >> 1;
  AT_DISPATCH_REDUCED_FLOATING_TYPES(weight.scalar_type(), "causal_conv1d_weight_pack", [&] {
    // cast to float32 as vnni size is 2
    const float* w_data = reinterpret_cast<float*>(weight.data_ptr<scalar_t>());
    float* packed_data = reinterpret_cast<float*>(packed_weight.data_ptr<scalar_t>());

    at::parallel_for(0, NB * K2 * BLOCK_N, 0, [&](int64_t begin, int64_t end) {
      int64_t nb{0}, k2{0}, n{0};
      data_index_init(begin, nb, NB, k2, K2, n, BLOCK_N);

      // TODO: optimize this if we need to online prepacking.
      for (int64_t i = begin; i < end; ++i) {
        packed_data[i] = w_data[nb * BLOCK_N * K2 + n * K2 + k2];

        // move to the next index
        data_index_step(nb, NB, k2, K2, n, BLOCK_N);
      }
    });
  });
  return packed_weight;
}

#define CHECK_OPTIONAL_SHAPE_DTYPE(OPT, SIZE, DTYPE) \
  if (OPT.has_value()) {                             \
    const auto tensor = OPT.value();                 \
    CHECK_CONTIGUOUS(tensor);                        \
    CHECK_EQ(tensor.size(0), SIZE);                  \
    CHECK_EQ(tensor.scalar_type(), DTYPE);           \
  }

template <int BLOCK_M>
int64_t get_block_count(const std::optional<at::Tensor>& offsets, int64_t batch, int64_t seqlen) {
  if (offsets.has_value()) {
    const int32_t* offsets_data = offsets.value().data_ptr<int32_t>();
    int32_t num_seq_blocks = 0;
    for (int64_t row = 0; row < batch; ++row) {
      num_seq_blocks += div_up(offsets_data[row + 1] - offsets_data[row], BLOCK_M);
    }
    return num_seq_blocks;
  }
  return batch * div_up(seqlen, int64_t(BLOCK_M));
}

template <int BLOCK_M>
at::Tensor get_block_indices(const std::optional<at::Tensor>& offsets, int64_t num_seq_blocks) {
  if (!offsets.has_value()) {
    return at::Tensor();
  }

  const at::Tensor& offsets_ = offsets.value();
  at::Tensor indices = at::empty({num_seq_blocks, 2}, offsets_.options());

  int64_t batch = offsets_.size(0) - 1;

  const int32_t* offsets_data = offsets_.data_ptr<int32_t>();
  int32_t* indices_data = indices.data_ptr<int32_t>();

  int64_t idx = 0;
  for (int32_t row = 0; row < batch; ++row) {
    int32_t blocks = div_up(offsets_data[row + 1] - offsets_data[row], BLOCK_M);

    for (int32_t col = 0; col < blocks; ++col) {
      indices_data[idx * 2 + 0] = row;
      indices_data[idx * 2 + 1] = col;
      idx++;
    }
  }
  return indices;
}

// API aligned with GPUs
//
//   x: (batch, dim, seqlen) or (dim, cu_seq_len) for varlen
//   weight: (dim, width)
//   bias: (dim,)
//   query_start_loc: (batch + 1) int32
//   cache_indices: (batch)  int32
//   has_initial_state: (batch) bool
//   conv_states: (..., dim, width - 1) itype
//   activation: either None or "silu" or "swish"
//   pad_slot_id: int
//
at::Tensor causal_conv1d_fwd_cpu(
    const at::Tensor& x,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& conv_states,
    const std::optional<at::Tensor>& query_start_loc,
    const std::optional<at::Tensor>& conv_state_indices,
    const std::optional<at::Tensor>& has_initial_state,
    bool silu_activation,
    int64_t pad_slot_id,
    bool is_vnni) {
  CHECK_CONTIGUOUS(weight);
  auto packed_w = is_vnni ? weight : causal_conv1d_weight_pack(weight);

  const bool is_var_seqlen = query_start_loc.has_value();
  const int64_t input_ndim = is_var_seqlen ? 2 : 3;
  TORCH_CHECK(x.dim() == input_ndim, "causal_conv1d_fwd_cpu: expect x to be ", input_ndim, "D tensor.");
  TORCH_CHECK(x.stride(-2) == 1 && x.stride(-1) == x.size(-2), "causal_conv1d_fwd_cpu: expect x to be transposed.");

  const int64_t batch = is_var_seqlen ? query_start_loc.value().size(0) - 1 : x.size(0);
  const int64_t dim = x.size(-2);
  const int64_t seqlen = x.size(-1);
  const int64_t width = weight.size(-1);

  const auto scalar_type = x.scalar_type();
  const auto weight_type = weight.scalar_type();
  TORCH_CHECK(
      weight_type == scalar_type || weight_type == at::kFloat,
      "causal_conv1d_fwd_cpu: expect weight dtype to match x or be float32");
  CHECK_OPTIONAL_SHAPE_DTYPE(bias, dim, weight_type);
  CHECK_OPTIONAL_SHAPE_DTYPE(query_start_loc, batch + 1, at::kInt);
  CHECK_OPTIONAL_SHAPE_DTYPE(conv_state_indices, batch, at::kInt);
  CHECK_OPTIONAL_SHAPE_DTYPE(has_initial_state, batch, at::kBool);

  if (conv_states.has_value()) {
    auto& conv_states_val = conv_states.value();
    int64_t num_cache_lines = conv_states_val.size(0);
    CHECK_EQ(conv_states_val.scalar_type(), scalar_type);
    if (!conv_state_indices.has_value()) {
      CHECK_GE(num_cache_lines, batch);
    }
    CHECK_EQ(conv_states_val.size(1), dim);
    CHECK_EQ(conv_states_val.size(2), width - 1);

    validate_conv_state_indices(conditional_data_ptr<int32_t>(conv_state_indices), batch, num_cache_lines, pad_slot_id);

    // adjust `conv_states` to be contiguous on `dim`
    // should happen only once
    if (conv_states_val.stride(-2) != 1) {
      auto conv_states_copy = conv_states_val.clone();
      conv_states_val.as_strided_({num_cache_lines, dim, width - 1}, {(width - 1) * dim, 1, dim});
      conv_states_val.copy_(conv_states_copy);
    }
  }

  // block size for sequence blocks, 32
  constexpr int64_t BLOCK_M = block_size_m();

  // total number of sequence blocks
  int64_t num_seq_blocks = get_block_count<BLOCK_M>(query_start_loc, batch, seqlen);

  at::Tensor out = at::empty_like(x);
  CPU_DISPATCH_REDUCED_FLOATING_TYPES_EXT(scalar_type, weight_type, [&] {
    if (is_var_seqlen) {
      // record seq blocks in Coordinate format, aka [num_seq_blocks, 2]
      at::Tensor block_indices = get_block_indices<BLOCK_M>(query_start_loc, num_seq_blocks);

      causal_conv1d_fwd_varlen_kernel_impl<scalar_t, param_t>(
          out.data_ptr<scalar_t>(),
          x.data_ptr<scalar_t>(),
          packed_w.data_ptr<param_t>(),
          conditional_data_ptr<param_t>(bias),
          conditional_data_ptr<scalar_t>(conv_states),
          conditional_data_ptr<int32_t>(query_start_loc),
          conditional_data_ptr<int32_t>(conv_state_indices),
          conditional_data_ptr<bool>(has_initial_state),
          block_indices.data_ptr<int32_t>(),
          silu_activation,
          batch,
          dim,
          width,
          num_seq_blocks,
          pad_slot_id);
    } else {
      causal_conv1d_fwd_kernel_impl<scalar_t, param_t>(
          out.data_ptr<scalar_t>(),
          x.data_ptr<scalar_t>(),
          packed_w.data_ptr<param_t>(),
          conditional_data_ptr<param_t>(bias),
          conditional_data_ptr<scalar_t>(conv_states),
          conditional_data_ptr<int32_t>(conv_state_indices),
          conditional_data_ptr<bool>(has_initial_state),
          silu_activation,
          batch,
          dim,
          seqlen,
          width,
          num_seq_blocks,
          pad_slot_id);
    }
  });
  return out;
}

namespace {

// Parent of each draft token, from the first-child and next-sibling links of
// the draft tree. The root keeps parent 0, as in the Triton kernel, and the
// table is also handed back for the linear-attention verify kernel to follow.
template <typename index_t>
void build_parent_table(
    int32_t* parents,
    const index_t* retrieve_next_token,
    const index_t* retrieve_next_sibling,
    index_t* retrieve_parent_token,
    int64_t batch,
    int64_t seqlen,
    int64_t rnt_s0,
    int64_t rns_s0,
    int64_t rpt_s0) {
  for (int64_t bs = 0; bs < batch; ++bs) {
    int32_t* p = parents + bs * seqlen;
    const index_t* next_tok = retrieve_next_token + bs * rnt_s0;
    const index_t* sib_tok = retrieve_next_sibling + bs * rns_s0;
    for (int64_t t = 0; t < seqlen; ++t) {
      const int64_t nt = next_tok[t];
      if (nt >= 0 && nt < seqlen) {
        p[nt] = static_cast<int32_t>(t);
      }
      const int64_t st = sib_tok[t];
      if (st >= 0 && st < seqlen) {
        p[st] = p[t];
      }
    }
    if (retrieve_parent_token != nullptr) {
      std::copy_n(p, seqlen, retrieve_parent_token + bs * rpt_s0);
    }
  }
}

}  // anonymous namespace

// API aligned with GPUs
//
//   x: (batch, dim) or (batch, dim, seqlen)
//   conv_state: (..., dim, state_len), where state_len >= width - 1
//   weight: (dim, width)
//   bias: (dim,)
//   cache_seqlens: (batch,), dtype int32.
//   conv_state_indices: (batch,), dtype int32
//   pad_slot_id: int
template <typename scalar_t, typename weight_t>
void causal_conv1d_update_verify_kernel_impl(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ input,
    scalar_t* __restrict__ conv_states,
    const weight_t* __restrict__ weight,
    const weight_t* __restrict__ bias,
    const int32_t* __restrict__ conv_indices,
    scalar_t* __restrict__ intermediate_conv_window,
    const int32_t* __restrict__ intermediate_indices,
    const int32_t* __restrict__ parents,
    bool silu_activation,
    bool is_vnni,
    int64_t batch,
    int64_t dim,
    int64_t seqlen,
    int64_t width,
    int64_t num_cache_lines,
    int64_t num_inter_slots,
    int64_t pad_slot_id,
    int64_t x_s0,
    int64_t x_s1,
    int64_t x_s2,
    int64_t o_s0,
    int64_t o_s1,
    int64_t o_s2,
    int64_t cs_s0,
    int64_t cs_s1,
    int64_t cs_s2,
    int64_t iw_s0,
    int64_t iw_s1,
    int64_t iw_s2,
    int64_t iw_s3) {
  const int64_t state_len = width - 1;
  const bool has_tree = parents != nullptr;
  const bool save_intermediate = intermediate_conv_window != nullptr;
  constexpr int64_t BLOCK_N = block_size_n();
  const int64_t NB = div_up(dim, BLOCK_N);
  const int64_t K2 = width >> 1;

  at::parallel_for(0, batch * NB, 0, [&](int64_t begin, int64_t end) {
    int64_t bs{0}, nb{0};
    data_index_init(begin, bs, batch, nb, NB);

    std::vector<float> hist(state_len);
    std::vector<float> x_seq(seqlen);
    std::vector<float> w_local(width);

    for (int64_t idx = begin; idx < end; ++idx) {
      int32_t cs_idx = conv_indices != nullptr ? conv_indices[bs] : static_cast<int32_t>(bs);
      if (cs_idx != pad_slot_id) {
        TORCH_CHECK(cs_idx >= 0 && cs_idx < num_cache_lines, "conv_state_indices out of bounds");
        int32_t inter_idx = 0;
        if (save_intermediate) {
          inter_idx = intermediate_indices[bs];
          TORCH_CHECK(inter_idx >= 0 && inter_idx < num_inter_slots, "intermediate_state_indices out of bounds");
        }
        const int32_t* parent_ptr = has_tree ? (parents + bs * seqlen) : nullptr;
        const int64_t d_start = nb * BLOCK_N;
        const int64_t d_end = std::min(dim, d_start + BLOCK_N);

        for (int64_t d = d_start; d < d_end; ++d) {
          if (is_vnni) {
            const int64_t n_local = d - d_start;
            for (int64_t k = 0; k < width; ++k) {
              int64_t k2 = k >> 1;
              int64_t krem = k & 1;
              w_local[k] = static_cast<float>(weight[nb * K2 * BLOCK_N * 2 + k2 * BLOCK_N * 2 + n_local * 2 + krem]);
            }
          } else {
            for (int64_t k = 0; k < width; ++k) {
              w_local[k] = static_cast<float>(weight[d * width + k]);
            }
          }

          for (int64_t w = 0; w < state_len; ++w) {
            hist[w] = static_cast<float>(conv_states[cs_idx * cs_s0 + d * cs_s1 + w * cs_s2]);
          }
          for (int64_t t = 0; t < seqlen; ++t) {
            x_seq[t] = static_cast<float>(input[bs * x_s0 + d * x_s1 + t * x_s2]);
          }

          // Shift conv_states left by seqlen and append the newest tokens.
          for (int64_t w = 0; w < state_len; ++w) {
            int64_t src_pos = w + seqlen;
            float val = (src_pos < state_len) ? hist[src_pos] : x_seq[src_pos - state_len];
            conv_states[cs_idx * cs_s0 + d * cs_s1 + w * cs_s2] = static_cast<scalar_t>(val);
          }

          const float bias_val = bias != nullptr ? static_cast<float>(bias[d]) : 0.0f;
          for (int64_t t = 0; t < seqlen; ++t) {
            float acc = bias_val;
            int64_t cur = t;
            for (int64_t j = 0; j < width; ++j) {
              float tap = 0.0f;
              if (cur >= 0) {
                tap = x_seq[cur];
              } else if (state_len + cur >= 0) {
                tap = hist[state_len + cur];
              }
              if (save_intermediate && (width - 2 - j) >= 0) {
                intermediate_conv_window[inter_idx * iw_s0 + t * iw_s1 + d * iw_s2 + (width - 2 - j) * iw_s3] =
                    static_cast<scalar_t>(tap);
              }
              acc += tap * w_local[width - 1 - j];
              if (cur > 0) {
                cur = has_tree ? parent_ptr[cur] : (cur - 1);
              } else {
                cur = cur - 1;
              }
            }
            if (silu_activation) {
              acc = acc / (1.0f + std::exp(-acc));
            }
            out[bs * o_s0 + d * o_s1 + t * o_s2] = static_cast<scalar_t>(acc);
          }
        }
      }
      data_index_step(bs, batch, nb, NB);
    }
  });
}

// API aligned with GPUs
//
//   x: (batch, dim) or (batch, dim, seqlen)
//   conv_state: (..., dim, state_len), where state_len >= width - 1
//   weight: (dim, width)
//   bias: (dim,)
//   cache_seqlens: (batch,), dtype int32.
//   conv_state_indices: (batch,), dtype int32
//   pad_slot_id: int
//   out: (batch, dim) or (batch, dim, seqlen)
//
at::Tensor causal_conv1d_update_cpu(
    const at::Tensor& x,
    const at::Tensor& conv_states,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    bool silu_activation,
    const std::optional<at::Tensor>& cache_seqlens,
    const std::optional<at::Tensor>& conv_state_indices,
    int64_t pad_slot_id,
    bool is_vnni,
    const std::optional<at::Tensor>& intermediate_conv_window,
    const std::optional<at::Tensor>& intermediate_state_indices,
    const std::optional<at::Tensor>& retrieve_next_token,
    const std::optional<at::Tensor>& retrieve_next_sibling,
    const std::optional<at::Tensor>& retrieve_parent_token) {
  CHECK_CPU(x);
  CHECK_CONTIGUOUS(weight);
  TORCH_CHECK(x.dim() == 2 || x.dim() == 3, "causal_conv1d_update_cpu: expect x to be 2D or 3D tensor.");
  TORCH_CHECK(!cache_seqlens.has_value(), "causal_conv1d_update_cpu: don't support cache_seqlens.");
  TORCH_CHECK(
      !retrieve_parent_token.has_value() || retrieve_next_token.has_value(),
      "causal_conv1d_update_cpu: retrieve_parent_token requires retrieve_next_token");

  int64_t batch = x.size(0);
  int64_t dim = x.size(1);
  int64_t seqlen = x.dim() == 3 ? x.size(2) : 1;
  int64_t width = weight.size(-1);

  const auto scalar_type = x.scalar_type();
  const auto weight_type = weight.scalar_type();
  TORCH_CHECK(
      weight_type == scalar_type || weight_type == at::kFloat,
      "causal_conv1d_update_cpu: expect weight dtype to match x or be float32");
  CHECK_OPTIONAL_SHAPE_DTYPE(bias, dim, weight_type);
  if (conv_state_indices.has_value()) {
    const auto& cs_idx = *conv_state_indices;
    CHECK_CPU(cs_idx);
    CHECK_CONTIGUOUS(cs_idx);
    CHECK_EQ(cs_idx.dim(), 1);
    CHECK_GE(cs_idx.size(0), batch);
    CHECK_EQ(cs_idx.scalar_type(), at::kInt);
  }

  CHECK_CPU(conv_states);
  CHECK_EQ(conv_states.dim(), 3);
  CHECK_EQ(conv_states.scalar_type(), scalar_type);
  CHECK_EQ(conv_states.size(1), dim);
  CHECK_EQ(conv_states.size(2), width - 1);

  validate_conv_state_indices(
      conditional_data_ptr<int32_t>(conv_state_indices), batch, conv_states.size(0), pad_slot_id);

  const bool is_verify_or_3d = x.dim() == 3 || intermediate_conv_window.has_value() || retrieve_next_token.has_value();

  if (!is_verify_or_3d) {
    CHECK_CONTIGUOUS(x);
    auto packed_w = is_vnni ? weight : causal_conv1d_weight_pack(weight);
    // adjust `conv_states` to be contiguous on `dim`
    if (conv_states.stride(-2) != 1) {
      int64_t num_cache_lines = conv_states.size(0);
      auto conv_states_copy = conv_states.clone();
      conv_states.as_strided_({num_cache_lines, dim, width - 1}, {(width - 1) * dim, 1, dim});
      conv_states.copy_(conv_states_copy);
    }

    at::Tensor out = at::empty_like(x);
    CPU_DISPATCH_REDUCED_FLOATING_TYPES_EXT(scalar_type, weight_type, [&] {
      causal_conv1d_update_kernel_impl<scalar_t, param_t>(
          out.data_ptr<scalar_t>(),
          x.data_ptr<scalar_t>(),
          conv_states.data_ptr<scalar_t>(),
          packed_w.data_ptr<param_t>(),
          conditional_data_ptr<param_t>(bias),
          conditional_data_ptr<int32_t>(conv_state_indices),
          silu_activation,
          batch,
          dim,
          seqlen,
          width,
          pad_slot_id);
    });
    return out;
  }

  if (intermediate_conv_window.has_value()) {
    TORCH_CHECK(
        intermediate_state_indices.has_value(),
        "causal_conv1d_update_cpu: intermediate_conv_window requires intermediate_state_indices");
    const auto& iw = *intermediate_conv_window;
    const auto& iw_idx = *intermediate_state_indices;
    CHECK_CPU(iw);
    CHECK_EQ(iw.dim(), 4);
    CHECK_EQ(iw.scalar_type(), scalar_type);
    CHECK_GE(iw.size(1), seqlen);
    CHECK_EQ(iw.size(2), dim);
    CHECK_EQ(iw.size(3), width - 1);
    CHECK_CPU(iw_idx);
    CHECK_CONTIGUOUS(iw_idx);
    CHECK_EQ(iw_idx.dim(), 1);
    CHECK_GE(iw_idx.size(0), batch);
    CHECK_EQ(iw_idx.scalar_type(), at::kInt);
  }
  std::vector<int32_t> parents;
  if (retrieve_next_token.has_value()) {
    TORCH_CHECK(
        retrieve_next_sibling.has_value(),
        "causal_conv1d_update_cpu: retrieve_next_token requires retrieve_next_sibling");
    const auto& rnt = *retrieve_next_token;
    const auto& rns = *retrieve_next_sibling;
    CHECK_CPU(rnt);
    CHECK_CPU(rns);
    CHECK_EQ(rnt.dim(), 2);
    CHECK_EQ(rns.dim(), 2);
    CHECK_GE(rnt.size(0), batch);
    CHECK_GE(rnt.size(1), seqlen);
    CHECK_GE(rns.size(0), batch);
    CHECK_GE(rns.size(1), seqlen);
    CHECK_EQ(rns.scalar_type(), rnt.scalar_type());
    TORCH_CHECK(rnt.stride(1) == 1 && rns.stride(1) == 1, "retrieve_next_token/sibling must be contiguous in dim 1");
    if (retrieve_parent_token.has_value()) {
      const auto& rpt = *retrieve_parent_token;
      CHECK_CPU(rpt);
      CHECK_EQ(rpt.dim(), 2);
      CHECK_GE(rpt.size(0), batch);
      CHECK_GE(rpt.size(1), seqlen);
      CHECK_EQ(rpt.scalar_type(), rnt.scalar_type());
      TORCH_CHECK(rpt.stride(1) == 1, "retrieve_parent_token must be contiguous in dim 1");
    }
    parents.assign(batch * seqlen, 0);
    AT_DISPATCH_INDEX_TYPES(rnt.scalar_type(), "causal_conv1d_update_tree_indices", [&] {
      build_parent_table<index_t>(
          parents.data(),
          rnt.data_ptr<index_t>(),
          rns.data_ptr<index_t>(),
          conditional_data_ptr<index_t>(retrieve_parent_token),
          batch,
          seqlen,
          rnt.stride(0),
          rns.stride(0),
          retrieve_parent_token.has_value() ? retrieve_parent_token->stride(0) : 0);
    });
  }

  at::Tensor out = x.dim() == 3 ? at::empty({batch, seqlen, dim}, x.options()).transpose(1, 2) : at::empty_like(x);
  const int64_t x_s0 = x.stride(0);
  const int64_t x_s1 = x.stride(1);
  const int64_t x_s2 = x.dim() == 3 ? x.stride(2) : 0;
  const int64_t o_s0 = out.stride(0);
  const int64_t o_s1 = out.stride(1);
  const int64_t o_s2 = out.dim() == 3 ? out.stride(2) : 0;
  const int64_t iw_s0 = intermediate_conv_window.has_value() ? intermediate_conv_window->stride(0) : 0;
  const int64_t iw_s1 = intermediate_conv_window.has_value() ? intermediate_conv_window->stride(1) : 0;
  const int64_t iw_s2 = intermediate_conv_window.has_value() ? intermediate_conv_window->stride(2) : 0;
  const int64_t iw_s3 = intermediate_conv_window.has_value() ? intermediate_conv_window->stride(3) : 0;
  const int64_t num_inter_slots = intermediate_conv_window.has_value() ? intermediate_conv_window->size(0) : 0;

  CPU_DISPATCH_REDUCED_FLOATING_TYPES_EXT(scalar_type, weight_type, [&] {
    causal_conv1d_update_verify_kernel_impl<scalar_t, param_t>(
        out.data_ptr<scalar_t>(),
        x.data_ptr<scalar_t>(),
        conv_states.data_ptr<scalar_t>(),
        weight.data_ptr<param_t>(),
        conditional_data_ptr<param_t>(bias),
        conditional_data_ptr<int32_t>(conv_state_indices),
        intermediate_conv_window.has_value() ? intermediate_conv_window->data_ptr<scalar_t>() : nullptr,
        conditional_data_ptr<int32_t>(intermediate_state_indices),
        retrieve_next_token.has_value() ? parents.data() : nullptr,
        silu_activation,
        is_vnni,
        batch,
        dim,
        seqlen,
        width,
        conv_states.size(0),
        num_inter_slots,
        pad_slot_id,
        x_s0,
        x_s1,
        x_s2,
        o_s0,
        o_s1,
        o_s2,
        conv_states.stride(0),
        conv_states.stride(1),
        conv_states.stride(2),
        iw_s0,
        iw_s1,
        iw_s2,
        iw_s3);
  });
  return out;
}
