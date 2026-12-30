#include "common.h"
#include "gemm.h"
#include "vec.h"
#include "weight_cache.h"
#include "workspace.h"

/* NOTE: Mixed-precision BF16/FP16 x FP32 -> FP32 linear (e.g. FP32-weight MoE routers).
 *
 *  * Weight layout is row-major [N, K] float32 (not prepacked by caller).
 *  * Dispatches across 3 regimes:
 *    - Path A (M >= 64, amx_tiles >= 8, BF16, K % 32 == 0, AVX-512/AMX):
 *        Lazily packs [N, K] fp32 into BF16x2 compensated VNNI-2 [2, NB, K/2, 32, 2] via
 *        cpu::WeightCache and runs two AMX-BF16 BRGEMMs (hi + lo) into FP32 output.
 *    - Path B (small M with MN tasks < num_threads):
 *        AVX-512 FP32 register-tiled tinygemm_kernel_nt + Split-K via parallel_for_2stage.
 *    - Path C (otherwise):
 *        parallel_2d + AVX-512 FP32 register-tiled tinygemm_kernel_nt.
 */

namespace {

constexpr int64_t kFp32AmxMinM = 64;
constexpr int64_t kFp32AmxMinTiles = 8;

template <typename scalar_t, bool has_bias, int BLOCK_M, int BLOCK_N>
struct tinygemm_kernel_nt {
  static inline void apply(
      const scalar_t* __restrict__ A,
      const float* __restrict__ B,
      float* __restrict__ C,
      const float* __restrict__ bias,
      int64_t K,
      int64_t lda,
      int64_t ldb,
      int64_t ldc) {
    constexpr int ROWS = BLOCK_M;
    constexpr int COLS = BLOCK_N;
#if defined(CPU_CAPABILITY_AVX512)
    __m512 va;
    __m512 vb[COLS];
    __m512 vc[ROWS * COLS];

    auto loadc = [&](auto i) { vc[i] = _mm512_setzero_ps(); };
    Unroll<ROWS * COLS>{}(loadc);

    auto compute = [&](__m512* acc, int64_t k) {
      auto step = [&](auto i) {
        constexpr int row = i / COLS;
        constexpr int col = i % COLS;
        if constexpr (col == 0) {
          va = load_float_vec(A + row * lda + k);
        }
        if constexpr (row == 0) {
          vb[col] = _mm512_loadu_ps(B + col * ldb + k);
        }
        acc[i] = _mm512_fmadd_ps(va, vb[col], acc[i]);
      };
      Unroll<ROWS * COLS>{}(step);
    };

    int64_t k = 0;
    if constexpr (ROWS == 1) {
      // 2-way K unroll with independent accumulators to hide FMA latency for M = 1.
      __m512 vc2[COLS];
      auto zero_vc2 = [&](auto col) { vc2[col] = _mm512_setzero_ps(); };
      Unroll<COLS>{}(zero_vc2);

      for (; k <= K - 32; k += 32) {
        compute(vc, k);
        compute(vc2, k + 16);
      }
      auto merge_vc2 = [&](auto col) { vc[col] = _mm512_add_ps(vc[col], vc2[col]); };
      Unroll<COLS>{}(merge_vc2);
    }

    for (; k <= K - 16; k += 16) {
      compute(vc, k);
    }

    int64_t count = K - k;
    if (count > 0) {
      const __mmask16 mask = static_cast<__mmask16>((1U << count) - 1);
      auto tail = [&](auto i) {
        constexpr int row = i / COLS;
        constexpr int col = i % COLS;
        if constexpr (col == 0) {
          __m256i raw = _mm256_maskz_loadu_epi16(mask, A + row * lda + k);
          if constexpr (std::is_same_v<scalar_t, at::BFloat16>) {
            va = CVT_BF16_TO_FP32(raw);
          } else {
            va = CVT_FP16_TO_FP32(raw);
          }
        }
        if constexpr (row == 0) {
          vb[col] = _mm512_maskz_loadu_ps(mask, B + col * ldb + k);
        }
        vc[i] = _mm512_fmadd_ps(va, vb[col], vc[i]);
      };
      Unroll<ROWS * COLS>{}(tail);
    }

    auto storec = [&](auto i) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;
      float val = _mm512_reduce_add_ps(vc[i]);
      if constexpr (has_bias) {
        val += bias[col];
      }
      C[row * ldc + col] = val;
    };
    Unroll<ROWS * COLS>{}(storec);
#else
    using fVec = at::vec::Vectorized<float>;
    constexpr int64_t kVecSize = fVec::size() * 2;
    for (int row = 0; row < ROWS; ++row) {
      const scalar_t* a_ptr = A + row * lda;
      for (int col = 0; col < COLS; ++col) {
        const float* b_ptr = B + col * ldb;
        fVec acc0(0.f), acc1(0.f);
        int64_t k = 0;
        for (; k <= K - kVecSize; k += kVecSize) {
          auto [x0, x1] = load_float_vec2(a_ptr + k);
          auto [w0, w1] = load_float_vec2(b_ptr + k);
          acc0 += x0 * w0;
          acc1 += x1 * w1;
        }
        float acc = vec_reduce_sum(acc0 + acc1);
        for (; k < K; ++k) {
          acc += static_cast<float>(a_ptr[k]) * b_ptr[k];
        }
        if constexpr (has_bias) {
          acc += bias[col];
        }
        C[row * ldc + col] = acc;
      }
    }
#endif
  }
};

#define LAUNCH_TINYGEMM_KERNEL_NT(MB_SIZE, NB_SIZE)                \
  tinygemm_kernel_nt<scalar_t, has_bias, MB_SIZE, NB_SIZE>::apply( \
      A + mb_start * lda,                                          \
      B + nb_start * ldb,                                          \
      C + mb_start * ldc + nb_start,                               \
      has_bias ? bias + nb_start : nullptr,                        \
      K,                                                           \
      lda,                                                         \
      ldb,                                                         \
      ldc);

#define LAUNCH_TINYGEMM_KERNEL_NT_ROW(MB_SIZE) \
  case ((MB_SIZE) << 4 | 1):                   \
    LAUNCH_TINYGEMM_KERNEL_NT(MB_SIZE, 1);     \
    break;                                     \
  case ((MB_SIZE) << 4 | 2):                   \
    LAUNCH_TINYGEMM_KERNEL_NT(MB_SIZE, 2);     \
    break;                                     \
  case ((MB_SIZE) << 4 | 3):                   \
    LAUNCH_TINYGEMM_KERNEL_NT(MB_SIZE, 3);     \
    break;                                     \
  case ((MB_SIZE) << 4 | 4):                   \
    LAUNCH_TINYGEMM_KERNEL_NT(MB_SIZE, 4);     \
    break;

template <typename scalar_t, bool has_bias>
inline void tinygemm_nt_tile(
    const scalar_t* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    const float* __restrict__ bias,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t lda,
    int64_t ldb,
    int64_t ldc) {
  constexpr int64_t BLOCK_M = 4;
  constexpr int64_t BLOCK_N = 4;
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);
  for (int64_t nb = 0; nb < NB; ++nb) {
    const int64_t nb_start = nb * BLOCK_N;
    const int64_t nb_size = std::min(BLOCK_N, N - nb_start);
    for (int64_t mb = 0; mb < MB; ++mb) {
      const int64_t mb_start = mb * BLOCK_M;
      const int64_t mb_size = std::min(BLOCK_M, M - mb_start);
      switch ((mb_size << 4) | nb_size) {
        LAUNCH_TINYGEMM_KERNEL_NT_ROW(1)
        LAUNCH_TINYGEMM_KERNEL_NT_ROW(2)
        LAUNCH_TINYGEMM_KERNEL_NT_ROW(3)
        LAUNCH_TINYGEMM_KERNEL_NT_ROW(4)
        default:
          TORCH_CHECK(false, "Unexpected block size, ", mb_size, " x ", nb_size);
      }
    }
  }
}

#undef LAUNCH_TINYGEMM_KERNEL_NT
#undef LAUNCH_TINYGEMM_KERNEL_NT_ROW

#if defined(CPU_CAPABILITY_AVX512)
// Pack [N, K] fp32 into [2, NB, K/2, BLOCK_N, 2] bf16 (hi = bf16(w), lo = bf16(w - float(hi))).
at::Tensor pack_fp32_weight_bf16x2(const at::Tensor& weight) {
  constexpr int64_t BLOCK_N = block_size_n();
  const int64_t N = weight.size(0);
  const int64_t K = weight.size(1);
  const int64_t NB = div_up(N, BLOCK_N);
  const int64_t K2 = K / 2;
  const int64_t part_stride = NB * K2 * BLOCK_N * 2;

  auto packed = at::empty({2, NB, K2, BLOCK_N, 2}, weight.options().dtype(at::kBFloat16));
  const float* w_data = weight.data_ptr<float>();
  at::BFloat16* packed_hi = packed.data_ptr<at::BFloat16>();
  at::BFloat16* packed_lo = packed_hi + part_stride;

  parallel_for(NB * K2, [&](int64_t begin, int64_t end) {
    int64_t nb{0}, k2{0};
    data_index_init(begin, nb, NB, k2, K2);
    for (int64_t i = begin; i < end; ++i) {
      UNUSED(i);
      const int64_t n_base = nb * BLOCK_N;
      const int64_t n_valid = std::min(BLOCK_N, N - n_base);
      const int64_t k = k2 * 2;
      at::BFloat16* dst_hi = packed_hi + (nb * K2 + k2) * BLOCK_N * 2;
      at::BFloat16* dst_lo = packed_lo + (nb * K2 + k2) * BLOCK_N * 2;

      int64_t n = 0;
      for (; n < n_valid; ++n) {
        const float* row = w_data + (n_base + n) * K + k;
        for (int d = 0; d < 2; ++d) {
          const float v = row[d];
          const at::BFloat16 hi = static_cast<at::BFloat16>(v);
          const at::BFloat16 lo = static_cast<at::BFloat16>(v - static_cast<float>(hi));
          dst_hi[n * 2 + d] = hi;
          dst_lo[n * 2 + d] = lo;
        }
      }
      if (n_valid < BLOCK_N) {
        std::memset(dst_hi + n_valid * 2, 0, (BLOCK_N - n_valid) * 2 * sizeof(at::BFloat16));
        std::memset(dst_lo + n_valid * 2, 0, (BLOCK_N - n_valid) * 2 * sizeof(at::BFloat16));
      }
      data_index_step(nb, NB, k2, K2);
    }
  });
  return packed;
}

at::Tensor get_packed_fp32_weight_bf16x2(const at::Tensor& weight) {
  static cpu::WeightCache weight_cache;
  return weight_cache.get_or_pack(weight, pack_fp32_weight_bf16x2);
}

void linear_bf16_fp32_amx_kernel_impl(
    float* __restrict__ out,
    const at::BFloat16* __restrict__ mat1,
    const at::Tensor& packed,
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
  const int64_t nb_stride = K * BLOCK_N;
  const int64_t part_stride = NB * nb_stride;
  const at::BFloat16* packed_hi = packed.data_ptr<at::BFloat16>();
  const at::BFloat16* packed_lo = packed_hi + part_stride;

  AT_DISPATCH_BOOL(bias != nullptr, has_bias, [&] {
    parallel_2d(MB, NB, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
      alignas(64) float Ctmp[BLOCK_M * BLOCK_N];

      loop_2d<at::BFloat16>(mb0, mb1, nb0, nb1, BLOCK_N * K * 2, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
        UNUSED(nb_offset);
        const int64_t mb_start = mb * BLOCK_M;
        const int64_t mb_size = std::min(M - mb_start, BLOCK_M);
        const int64_t nb_start = nb * BLOCK_N;
        const int64_t nb_size = std::min(N - nb_start, BLOCK_N);

        const at::BFloat16* A_ptr = mat1 + mb_start * mat1_strideM;
        const at::BFloat16* B_hi = packed_hi + nb * nb_stride;
        const at::BFloat16* B_lo = packed_lo + nb * nb_stride;
        float* C_ptr = out + mb_start * out_strideM + nb_start;

        const bool full_n = (nb_size == BLOCK_N);
        float* acc = full_n ? C_ptr : Ctmp;
        const int64_t ld_acc = full_n ? out_strideM : BLOCK_N;
        at::native::cpublas::brgemm(
            mb_size, BLOCK_N, K, mat1_strideM, BLOCK_N, ld_acc, /* add_C */ false, A_ptr, B_hi, acc);
        at::native::cpublas::brgemm(
            mb_size, BLOCK_N, K, mat1_strideM, BLOCK_N, ld_acc, /* add_C */ true, A_ptr, B_lo, acc);

        if (full_n) {
          if constexpr (has_bias) {
            BrgemmPostOp<float, PostOpScale::None, true>::apply(
                C_ptr, C_ptr, nullptr, bias + nb_start, mb_size, BLOCK_N, out_strideM, out_strideM);
          }
        } else {
          for (int64_t m = 0; m < mb_size; ++m) {
            float* dst = C_ptr + m * out_strideM;
            const float* src = Ctmp + m * BLOCK_N;
            if constexpr (has_bias) {
              for (int64_t n = 0; n < nb_size; ++n) {
                dst[n] = src[n] + bias[nb_start + n];
              }
            } else {
              std::memcpy(dst, src, nb_size * sizeof(float));
            }
          }
        }
      });

      at::native::cpublas::brgemm_release();
    });
  });
}
#endif

constexpr int64_t kFp32BlockM = 4;
constexpr int64_t kFp32BlockN = block_size_n();

template <typename scalar_t>
void linear_bf16_fp32_splitk_kernel_impl(
    float* __restrict__ out,
    const scalar_t* __restrict__ mat1,
    const float* __restrict__ mat2,
    const float* __restrict__ bias,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t mat1_strideM,
    int64_t out_strideM,
    int64_t k_splits) {
  const int64_t MB = div_up(M, kFp32BlockM);
  const int64_t NB = div_up(N, kFp32BlockN);
  const int64_t tile_m = std::min(M, kFp32BlockM);
  const int64_t tile_stride = tile_m * kFp32BlockN;

  // Split K along 16-element AVX-512 vectors when possible.
  constexpr int64_t kVec = 16;
  const int64_t K_vecs = div_up(K, kVec);
  const int64_t kq = K_vecs / k_splits;
  const int64_t kr = K_vecs % k_splits;

  cpu::Workspace ws;
  float* partials = ws.alloc<float>(MB * NB * k_splits * tile_stride);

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
            const int64_t mb_start = mb * kFp32BlockM;
            const int64_t mb_size = std::min(M - mb_start, kFp32BlockM);
            const int64_t nb_start = nb * kFp32BlockN;
            const int64_t nb_size = std::min(N - nb_start, kFp32BlockN);

            const int64_t kv0 = ks * kq + std::min(ks, kr);
            const int64_t kv1 = kv0 + kq + (ks < kr ? 1 : 0);
            const int64_t k_start = kv0 * kVec;
            const int64_t k_end = std::min(kv1 * kVec, K);
            const int64_t k_size = k_end - k_start;

            float* partial_ptr = partials + ((mb * NB + nb) * k_splits + ks) * tile_stride;
            tinygemm_nt_tile<scalar_t, false>(
                /*    A */ mat1 + mb_start * mat1_strideM + k_start,
                /*    B */ mat2 + nb_start * K + k_start,
                /*    C */ partial_ptr,
                /* bias */ nullptr,
                /*    M */ mb_size,
                /*    N */ nb_size,
                /*    K */ k_size,
                /*  lda */ mat1_strideM,
                /*  ldb */ K,
                /*  ldc */ kFp32BlockN);

            data_index_step(mb, MB, nb, NB, ks, k_splits);
          }
        },
        [&](int64_t begin, int64_t end) {
          int64_t mb{0}, nb{0};
          data_index_init(begin, mb, MB, nb, NB);
          for (int64_t i = begin; i < end; ++i) {
            UNUSED(i);
            const int64_t mb_start = mb * kFp32BlockM;
            const int64_t mb_size = std::min(M - mb_start, kFp32BlockM);
            const int64_t nb_start = nb * kFp32BlockN;
            const int64_t nb_size = std::min(N - nb_start, kFp32BlockN);
            reduce_splitk_tile<float, has_bias>(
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

template <typename scalar_t>
void linear_bf16_fp32_kernel_impl(
    float* __restrict__ out,
    const scalar_t* __restrict__ mat1,
    const float* __restrict__ mat2,
    const float* __restrict__ bias,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t mat1_strideM,
    int64_t out_strideM) {
  const int64_t MB = div_up(M, kFp32BlockM);
  const int64_t NB = div_up(N, kFp32BlockN);

  AT_DISPATCH_BOOL(bias != nullptr, has_bias, [&] {
    parallel_2d(MB, NB, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
      for (int64_t nb = nb0; nb < nb1; ++nb) {
        const int64_t nb_start = nb * kFp32BlockN;
        const int64_t nb_size = std::min(N - nb_start, kFp32BlockN);
        for (int64_t mb = mb0; mb < mb1; ++mb) {
          const int64_t mb_start = mb * kFp32BlockM;
          const int64_t mb_size = std::min(M - mb_start, kFp32BlockM);
          tinygemm_nt_tile<scalar_t, has_bias>(
              /*    A */ mat1 + mb_start * mat1_strideM,
              /*    B */ mat2 + nb_start * K,
              /*    C */ out + mb_start * out_strideM + nb_start,
              /* bias */ has_bias ? bias + nb_start : nullptr,
              /*    M */ mb_size,
              /*    N */ nb_size,
              /*    K */ K,
              /*  lda */ mat1_strideM,
              /*  ldb */ K,
              /*  ldc */ out_strideM);
        }
      }
    });
  });
}

}  // anonymous namespace

// mat1 : [*, K] bfloat16 / float16
// mat2 : [N, K] float32 (row-major)
// bias : [N]    float32 (optional)
// out  : [*, N] float32
at::Tensor linear_bf16_fp32_cpu(at::Tensor& mat1, at::Tensor& mat2, const std::optional<at::Tensor>& bias) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(mat1);
  CHECK_INPUT(mat2);
  CHECK_DIM(2, mat2);
  TORCH_CHECK(mat2.scalar_type() == at::kFloat, "linear_bf16_fp32_cpu: mat2 must be float32");

  const int64_t ndim = mat1.ndimension();
  auto input_sizes = mat1.sizes().vec();
  const int64_t N = mat2.size(0);
  const int64_t K = mat2.size(1);
  const int64_t M = mat1.numel() / K;
  CHECK_EQ(mat1.size(ndim - 1), K);

  auto out = at::empty({M, N}, mat1.options().dtype(at::kFloat));
  input_sizes[ndim - 1] = N;
  if (M == 0 || N == 0) {
    return out.view(input_sizes);
  }

  const int64_t out_strideM = out.stride(0);
  const int64_t mat1_strideM = mat1.stride(-2);

  if (bias.has_value()) {
    CHECK_INPUT_SHAPE_DTYPE<false>(bias.value(), {N}, at::kFloat);
  }
  const float* bias_data = conditional_data_ptr<float>(bias);

  const auto dispatch_type = mat1.scalar_type();
#if defined(CPU_CAPABILITY_AVX512)
  if (dispatch_type == at::kBFloat16 && K % TILE_K == 0) {
    // Populate WeightCache on any BF16 call (including short-prefill warmup) so the
    // first long prefill hits the cached BF16x2 VNNI-2 weight without packing overhead.
    at::Tensor packed = get_packed_fp32_weight_bf16x2(mat2);
    const int64_t amx_tiles = div_up(M, int64_t(block_size_m())) * div_up(N, int64_t(block_size_n()));
    if (M >= kFp32AmxMinM && amx_tiles >= kFp32AmxMinTiles) {
      linear_bf16_fp32_amx_kernel_impl(
          out.data_ptr<float>(), mat1.data_ptr<at::BFloat16>(), packed, bias_data, M, N, K, mat1_strideM, out_strideM);
      return out.view(input_sizes);
    }
  }
#endif

  const int64_t k_splits = choose_splitk_splits<float>(M, N, K);
  AT_DISPATCH_REDUCED_FLOATING_TYPES(dispatch_type, "linear_bf16_fp32_cpu", [&] {
    if (k_splits > 1) {
      linear_bf16_fp32_splitk_kernel_impl<scalar_t>(
          out.data_ptr<float>(),
          mat1.data_ptr<scalar_t>(),
          mat2.data_ptr<float>(),
          bias_data,
          M,
          N,
          K,
          mat1_strideM,
          out_strideM,
          k_splits);
    } else {
      linear_bf16_fp32_kernel_impl<scalar_t>(
          out.data_ptr<float>(),
          mat1.data_ptr<scalar_t>(),
          mat2.data_ptr<float>(),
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
