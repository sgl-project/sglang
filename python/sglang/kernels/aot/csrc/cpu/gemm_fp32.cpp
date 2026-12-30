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
 *        Lazily packs [N, K] fp32 into BF16x2 compensated VNNI-2 [NB, 2, K/2, 32, 2] via
 *        cpu::WeightCache and runs two AMX-BF16 BRGEMMs (hi + lo) into FP32 output
 *        (using Split-K via parallel_for_2stage when MB * NB < num_threads).
 *    - Path B (small M with MN tasks < num_threads):
 *        AVX-512 FP32 register-tiled tinygemm_kernel_nt + Split-K via parallel_for_2stage.
 *    - Path C (otherwise):
 *        parallel_2d + AVX-512 FP32 register-tiled tinygemm_kernel_nt.
 */

namespace {

// Dispatch thresholds (measured on Xeon 40-core):
// - BF16x2 AMX beats AVX-512 FP32 once M >= 64 with >= 8 (MB x NB) tiles.
// - AMX Split-K helps when MB * NB < num_threads and K >= 2560 (>= 512 per split).
constexpr int64_t kAmxMinM = 64;
constexpr int64_t kAmxMinTiles = 8;
constexpr int64_t kAmxMinKPerSplit = 512;
constexpr int64_t kAmxMinKForSplit = 2560;
// Below this M * N * k_splits work size, run Split-K stage-2 reduction on the main thread.
constexpr int64_t kSplitKReduceThreshold = 16384;
// Below this num_tokens * num_experts * hidden_dim work size, run fused_moe_router_cpu single-threaded.
constexpr int64_t kRouterParallelThreshold = 131072;

// Tile sizes for AVX-512 FP32 paths (AMX path uses block_size_m() x BLOCK_N).
constexpr int64_t BLOCK_M = 4;
constexpr int64_t BLOCK_N = block_size_n();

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
    if constexpr (ROWS <= 2) {
      // 2-way K unroll with independent accumulators to hide FMA latency for M = 1..2.
      __m512 vc2[ROWS * COLS];
      auto zero_vc2 = [&](auto i) { vc2[i] = _mm512_setzero_ps(); };
      Unroll<ROWS * COLS>{}(zero_vc2);

      for (; k <= K - 32; k += 32) {
        compute(vc, k);
        compute(vc2, k + 16);
      }
      auto merge_vc2 = [&](auto i) { vc[i] = _mm512_add_ps(vc[i], vc2[i]); };
      Unroll<ROWS * COLS>{}(merge_vc2);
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

#define LAUNCH_TINYGEMM_KERNEL_NT_CASE(MB_SIZE, NB_SIZE) \
  case (((MB_SIZE) << 4) | (NB_SIZE)):                   \
    LAUNCH_TINYGEMM_KERNEL_NT(MB_SIZE, NB_SIZE);         \
    break;

#define LAUNCH_TINYGEMM_KERNEL_NT_ROW(MB_SIZE) \
  LAUNCH_TINYGEMM_KERNEL_NT_CASE(MB_SIZE, 1)   \
  LAUNCH_TINYGEMM_KERNEL_NT_CASE(MB_SIZE, 2)   \
  LAUNCH_TINYGEMM_KERNEL_NT_CASE(MB_SIZE, 3)   \
  LAUNCH_TINYGEMM_KERNEL_NT_CASE(MB_SIZE, 4)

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
  const int64_t MB = div_up(M, BLOCK_M);
  for (int64_t mb = 0; mb < MB; ++mb) {
    const int64_t mb_start = mb * BLOCK_M;
    const int64_t mb_size = std::min(BLOCK_M, M - mb_start);
    const int64_t block_n = (mb_size == 1) ? 8 : 4;
    const int64_t NB = div_up(N, block_n);
    for (int64_t nb = 0; nb < NB; ++nb) {
      const int64_t nb_start = nb * block_n;
      const int64_t nb_size = std::min(block_n, N - nb_start);
      switch ((mb_size << 4) | nb_size) {
        LAUNCH_TINYGEMM_KERNEL_NT_ROW(1)
        LAUNCH_TINYGEMM_KERNEL_NT_CASE(1, 5)
        LAUNCH_TINYGEMM_KERNEL_NT_CASE(1, 6)
        LAUNCH_TINYGEMM_KERNEL_NT_CASE(1, 7)
        LAUNCH_TINYGEMM_KERNEL_NT_CASE(1, 8)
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
#undef LAUNCH_TINYGEMM_KERNEL_NT_CASE
#undef LAUNCH_TINYGEMM_KERNEL_NT_ROW

#if defined(CPU_CAPABILITY_AVX512)
// Pack [N, K] fp32 into [NB, 2, K/2, BLOCK_N, 2] bf16 (hi = bf16(w), lo = bf16(w - float(hi))).
// Keeping hi and lo adjacent per nb avoids power-of-two L2 cache set aliasing (e.g. 256 x 2048).
at::Tensor pack_fp32_weight_bf16x2(const at::Tensor& weight) {
  constexpr int64_t kChunkK = 256;
  const int64_t N = weight.size(0);
  const int64_t K = weight.size(1);
  const int64_t NB = div_up(N, BLOCK_N);
  const int64_t K2 = K / 2;
  const int64_t KB = div_up(K, kChunkK);
  const int64_t nb_stride_u32 = K2 * BLOCK_N;

  auto packed = at::empty({NB, 2, K2, BLOCK_N, 2}, weight.options().dtype(at::kBFloat16));
  const float* w_data = weight.data_ptr<float>();
  uint32_t* packed_u32 = reinterpret_cast<uint32_t*>(packed.data_ptr<at::BFloat16>());

  parallel_for(NB * KB, [&](int64_t begin, int64_t end) {
    alignas(64) uint32_t buf_hi[BLOCK_N][8];
    alignas(64) uint32_t buf_lo[BLOCK_N][8];

    int64_t nb{0}, kb{0};
    data_index_init(begin, nb, NB, kb, KB);
    for (int64_t i = begin; i < end; ++i) {
      UNUSED(i);
      const int64_t n_base = nb * BLOCK_N;
      const int64_t n_valid = std::min(BLOCK_N, N - n_base);
      const int64_t k_start = kb * kChunkK;
      const int64_t k_end = std::min(k_start + kChunkK, K);
      uint32_t* base_hi = packed_u32 + (nb * 2) * nb_stride_u32;
      uint32_t* base_lo = base_hi + nb_stride_u32;

      for (int64_t k = k_start; k < k_end; k += 16) {
        for (int64_t n = 0; n < n_valid; ++n) {
          __m512 v = _mm512_loadu_ps(w_data + (n_base + n) * K + k);
          __m256i hi = (__m256i)_mm512_cvtneps_pbh(v);
          __m512 v_rem = _mm512_sub_ps(v, CVT_BF16_TO_FP32(hi));
          __m256i lo = (__m256i)_mm512_cvtneps_pbh(v_rem);
          _mm256_store_si256(reinterpret_cast<__m256i*>(buf_hi[n]), hi);
          _mm256_store_si256(reinterpret_cast<__m256i*>(buf_lo[n]), lo);
        }
        if (n_valid < BLOCK_N) {
          std::memset(buf_hi[n_valid], 0, (BLOCK_N - n_valid) * 8 * sizeof(uint32_t));
          std::memset(buf_lo[n_valid], 0, (BLOCK_N - n_valid) * 8 * sizeof(uint32_t));
        }
        const int64_t k2 = k / 2;
        for (int64_t d = 0; d < 8; ++d) {
          uint32_t* dst_hi = base_hi + (k2 + d) * BLOCK_N;
          uint32_t* dst_lo = base_lo + (k2 + d) * BLOCK_N;
          for (int64_t n = 0; n < BLOCK_N; ++n) {
            dst_hi[n] = buf_hi[n][d];
            dst_lo[n] = buf_lo[n][d];
          }
        }
      }
      data_index_step(nb, NB, kb, KB);
    }
  });
  return packed;
}

at::Tensor get_packed_fp32_weight_bf16x2(const at::Tensor& weight) {
  static cpu::WeightCache weight_cache;
  return weight_cache.get_or_pack(weight, pack_fp32_weight_bf16x2);
}

inline void brgemm_bf16x2(
    int64_t M,
    int64_t K,
    int64_t lda,
    int64_t ldc,
    const at::BFloat16* A,
    const at::BFloat16* B_hi,
    const at::BFloat16* B_lo,
    float* C) {
  at::native::cpublas::brgemm(M, BLOCK_N, K, lda, BLOCK_N, ldc, /* add_C */ false, A, B_hi, C);
  at::native::cpublas::brgemm(M, BLOCK_N, K, lda, BLOCK_N, ldc, /* add_C */ true, A, B_lo, C);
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
  constexpr int64_t AMX_BLOCK_M = block_size_m();
  const int64_t MB = div_up(M, AMX_BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);
  const int64_t mn_tiles = MB * NB;
  const int64_t nb_stride = K * BLOCK_N;
  const at::BFloat16* packed_ptr = packed.data_ptr<at::BFloat16>();

  const int64_t num_threads = at::get_num_threads();
  int64_t k_splits = 1;
  if (num_threads > 1 && mn_tiles < num_threads && K >= kAmxMinKForSplit) {
    k_splits = std::min(num_threads / mn_tiles, K / kAmxMinKPerSplit);
  }

  AT_DISPATCH_BOOL(bias != nullptr, has_bias, [&] {
    if (k_splits > 1) {
      const int64_t K_chunks = K / TILE_K;
      const int64_t kq = K_chunks / k_splits;
      const int64_t kr = K_chunks % k_splits;
      const int64_t tile_stride = AMX_BLOCK_M * BLOCK_N;

      cpu::Workspace ws;
      float* partials = ws.alloc<float>(mn_tiles * k_splits * tile_stride);

      parallel_for_2stage(
          mn_tiles * k_splits,
          mn_tiles,
          /*threshold2=*/2,
          [&](int64_t begin, int64_t end) {
            int64_t mb{0}, nb{0}, ks{0};
            data_index_init(begin, mb, MB, nb, NB, ks, k_splits);
            for (int64_t i = begin; i < end; ++i) {
              UNUSED(i);
              const int64_t mb_start = mb * AMX_BLOCK_M;
              const int64_t mb_size = std::min(M - mb_start, AMX_BLOCK_M);
              const int64_t kc0 = ks * kq + std::min(ks, kr);
              const int64_t kc1 = kc0 + kq + (ks < kr ? 1 : 0);
              const int64_t k_start = kc0 * TILE_K;
              const int64_t k_size = (kc1 - kc0) * TILE_K;

              const at::BFloat16* B_hi = packed_ptr + (nb * 2) * nb_stride + k_start * BLOCK_N;
              brgemm_bf16x2(
                  mb_size,
                  k_size,
                  mat1_strideM,
                  BLOCK_N,
                  mat1 + mb_start * mat1_strideM + k_start,
                  B_hi,
                  B_hi + nb_stride,
                  partials + ((mb * NB + nb) * k_splits + ks) * tile_stride);
              data_index_step(mb, MB, nb, NB, ks, k_splits);
            }
            at::native::cpublas::brgemm_release();
          },
          [&](int64_t begin, int64_t end) {
            int64_t mb{0}, nb{0};
            data_index_init(begin, mb, MB, nb, NB);
            for (int64_t i = begin; i < end; ++i) {
              UNUSED(i);
              const int64_t mb_start = mb * AMX_BLOCK_M;
              const int64_t mb_size = std::min(M - mb_start, AMX_BLOCK_M);
              const int64_t nb_start = nb * BLOCK_N;
              const int64_t nb_size = std::min(N - nb_start, BLOCK_N);
              reduce_splitk_tile<float, has_bias>(
                  out + mb_start * out_strideM + nb_start,
                  partials + (mb * NB + nb) * k_splits * tile_stride,
                  has_bias ? bias + nb_start : nullptr,
                  mb_size,
                  nb_size,
                  k_splits,
                  AMX_BLOCK_M,
                  out_strideM);
              data_index_step(mb, MB, nb, NB);
            }
          });
      return;
    }

    parallel_2d(MB, NB, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
      alignas(64) float Ctmp[AMX_BLOCK_M * BLOCK_N];

      loop_2d<at::BFloat16>(mb0, mb1, nb0, nb1, BLOCK_N * K * 2, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
        UNUSED(nb_offset);
        const int64_t mb_start = mb * AMX_BLOCK_M;
        const int64_t mb_size = std::min(M - mb_start, AMX_BLOCK_M);
        const int64_t nb_start = nb * BLOCK_N;
        const int64_t nb_size = std::min(N - nb_start, BLOCK_N);

        const at::BFloat16* B_hi = packed_ptr + (nb * 2) * nb_stride;
        float* C_ptr = out + mb_start * out_strideM + nb_start;
        const bool full_n = (nb_size == BLOCK_N);
        brgemm_bf16x2(
            mb_size,
            K,
            mat1_strideM,
            full_n ? out_strideM : BLOCK_N,
            mat1 + mb_start * mat1_strideM,
            B_hi,
            B_hi + nb_stride,
            full_n ? C_ptr : Ctmp);

        if (!full_n) {
          for (int64_t m = 0; m < mb_size; ++m) {
            std::memcpy(C_ptr + m * out_strideM, Ctmp + m * BLOCK_N, nb_size * sizeof(float));
          }
        }
        if constexpr (has_bias) {
          BrgemmPostOp<float, PostOpScale::None, true>::apply(
              C_ptr, C_ptr, nullptr, bias + nb_start, mb_size, nb_size, out_strideM, out_strideM);
        }
      });

      at::native::cpublas::brgemm_release();
    });
  });
}
#endif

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
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);
  const int64_t tile_m = std::min(M, BLOCK_M);
  const int64_t tile_stride = tile_m * BLOCK_N;

  // Split K along 16-element AVX-512 vectors when possible.
  constexpr int64_t kVec = 16;
  const int64_t K_vecs = div_up(K, kVec);
  const int64_t kq = K_vecs / k_splits;
  const int64_t kr = K_vecs % k_splits;

  cpu::Workspace ws;
  float* partials = ws.alloc<float>(MB * NB * k_splits * tile_stride);

  const int64_t reduce_threshold = (M * N * k_splits < kSplitKReduceThreshold) ? (MB * NB + 1) : 2;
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
            const int64_t mb_start = mb * BLOCK_M;
            const int64_t mb_size = std::min(M - mb_start, BLOCK_M);
            const int64_t nb_start = nb * BLOCK_N;
            const int64_t nb_size = std::min(N - nb_start, BLOCK_N);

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
                /*  ldc */ BLOCK_N);

            data_index_step(mb, MB, nb, NB, ks, k_splits);
          }
        },
        [&](int64_t begin, int64_t end) {
          int64_t mb{0}, nb{0};
          data_index_init(begin, mb, MB, nb, NB);
          for (int64_t i = begin; i < end; ++i) {
            UNUSED(i);
            const int64_t mb_start = mb * BLOCK_M;
            const int64_t mb_size = std::min(M - mb_start, BLOCK_M);
            const int64_t nb_start = nb * BLOCK_N;
            const int64_t nb_size = std::min(N - nb_start, BLOCK_N);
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
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);

  AT_DISPATCH_BOOL(bias != nullptr, has_bias, [&] {
    parallel_2d(MB, NB, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
      for (int64_t nb = nb0; nb < nb1; ++nb) {
        const int64_t nb_start = nb * BLOCK_N;
        const int64_t nb_size = std::min(N - nb_start, BLOCK_N);
        for (int64_t mb = mb0; mb < mb1; ++mb) {
          const int64_t mb_start = mb * BLOCK_M;
          const int64_t mb_size = std::min(M - mb_start, BLOCK_M);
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

template <typename scalar_t>
void fused_moe_router_kernel_impl(
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    const scalar_t* __restrict__ hidden_states,
    const float* __restrict__ router_weight,
    const float* __restrict__ correction_bias,
    int64_t num_tokens,
    int64_t hidden_dim,
    int64_t num_experts,
    int64_t topk,
    float moe_softcapping) {
  using elem_t = std::pair<float, int32_t>;
  const bool use_softcap = moe_softcapping != 0.0f;
  const bool use_correction_bias = correction_bias != nullptr;

  constexpr int64_t kMaxExperts = 64;
  constexpr int64_t kTokenBlock = 16;
  TORCH_CHECK(
      num_experts <= kMaxExperts && topk <= kMaxExperts,
      "fused_moe_router_cpu: num_experts/topk exceed stack capacity");

  const int64_t threshold = div_up(kRouterParallelThreshold, num_experts * hidden_dim);

  parallel_for(num_tokens, threshold, [&](int64_t begin, int64_t end) {
    alignas(64) float logits_blk[kTokenBlock * kMaxExperts];
    alignas(64) elem_t queue[kMaxExperts];

    for (int64_t t = begin; t < end; t += kTokenBlock) {
      const int64_t blk = std::min(kTokenBlock, end - t);
      tinygemm_nt_tile<scalar_t, false>(
          /*    A */ hidden_states + t * hidden_dim,
          /*    B */ router_weight,
          /*    C */ logits_blk,
          /* bias */ nullptr,
          /*    M */ blk,
          /*    N */ num_experts,
          /*    K */ hidden_dim,
          /*  lda */ hidden_dim,
          /*  ldb */ hidden_dim,
          /*  ldc */ num_experts);

      for (int64_t m = 0; m < blk; ++m) {
        const int64_t token = t + m;
        float* logits = logits_blk + m * num_experts;
        float max_logit = -std::numeric_limits<float>::infinity();

        for (int64_t expert = 0; expert < num_experts; ++expert) {
          float logit = logits[expert];
          if (use_softcap) {
            logit = std::tanh(logit / moe_softcapping) * moe_softcapping;
          }
          if (use_correction_bias) {
            logit += correction_bias[expert];
          }
          logits[expert] = logit;
          queue[expert] = {logit, static_cast<int32_t>(expert)};
          max_logit = std::max(max_logit, logit);
        }

        float inv_sum_exp = 0.0f;
        for (int64_t expert = 0; expert < num_experts; ++expert) {
          inv_sum_exp += std::exp(logits[expert] - max_logit);
        }
        inv_sum_exp = 1.0f / inv_sum_exp;

        std::partial_sort(queue, queue + topk, queue + num_experts, [](const elem_t& x, const elem_t& y) -> bool {
          return x.first > y.first;
        });

        for (int64_t k = 0; k < topk; ++k) {
          const int32_t expert = queue[k].second;
          topk_ids[token * topk + k] = expert;
          topk_weights[token * topk + k] = std::exp(logits[expert] - max_logit) * inv_sum_exp;
        }
      }
    }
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
    const int64_t amx_tiles = div_up(M, int64_t(block_size_m())) * div_up(N, BLOCK_N);
    if (M >= kAmxMinM && amx_tiles >= kAmxMinTiles) {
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

std::tuple<at::Tensor, at::Tensor> fused_moe_router_cpu(
    double moe_softcapping,
    at::Tensor& hidden_states,
    at::Tensor& gating_output,
    int64_t topk,
    bool renormalize,
    const std::optional<at::Tensor>& correction_bias) {
  TORCH_CHECK(!renormalize, "fused_moe_router_cpu: renormalize is not supported");
  CHECK_INPUT(hidden_states);
  CHECK_INPUT(gating_output);
  CHECK_DIM(2, hidden_states);
  CHECK_DIM(2, gating_output);
  TORCH_CHECK(gating_output.scalar_type() == at::kFloat, "fused_moe_router_cpu: gating_output must be float32");

  const auto st = hidden_states.scalar_type();
  const int64_t num_tokens = hidden_states.size(0);
  const int64_t hidden_dim = hidden_states.size(1);
  const int64_t num_experts = gating_output.size(0);
  TORCH_CHECK(gating_output.size(1) == hidden_dim, "fused_moe_router_cpu: hidden dimension mismatch");
  TORCH_CHECK(topk > 0 && topk <= num_experts, "fused_moe_router_cpu: topk must satisfy 0 < topk <= num_experts");

  if (correction_bias.has_value()) {
    CHECK_INPUT_SHAPE_DTYPE<false>(correction_bias.value(), {num_experts}, at::kFloat);
  }
  const float* correction_bias_ptr = conditional_data_ptr<float>(correction_bias);

  at::Tensor topk_weights = at::empty({num_tokens, topk}, hidden_states.options().dtype(at::kFloat));
  at::Tensor topk_ids = at::empty({num_tokens, topk}, hidden_states.options().dtype(at::kInt));
  if (num_tokens == 0) {
    return std::make_tuple(topk_weights, topk_ids);
  }

  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "fused_moe_router_cpu", [&] {
    fused_moe_router_kernel_impl<scalar_t>(
        topk_weights.data_ptr<float>(),
        topk_ids.data_ptr<int32_t>(),
        hidden_states.const_data_ptr<scalar_t>(),
        gating_output.const_data_ptr<float>(),
        correction_bias_ptr,
        num_tokens,
        hidden_dim,
        num_experts,
        topk,
        static_cast<float>(moe_softcapping));
  });
  return std::make_tuple(topk_weights, topk_ids);
}
