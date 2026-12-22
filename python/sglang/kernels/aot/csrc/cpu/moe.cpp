#include "moe.h"

#include "common.h"
#include "gemm.h"
#include "moe_align.h"
#include "workspace.h"

namespace {
inline int64_t moe_cache_budget_bytes() {
  return int64_t(get_cache_blocks<at::BFloat16>(1)) * sizeof(at::BFloat16);
}

struct MoeMRange {
  int64_t begin;
  int64_t end;

  int64_t size() const {
    return end - begin;
  }
};

// Contiguous ranges cover [0, MB). Only the exclusive ends need storage.
// The preceding end (or zero) is the next range's begin.
struct MoeMRanges {
  const int32_t* ends = nullptr;
  int64_t count = 0;

  int64_t size() const {
    return count;
  }

  bool empty() const {
    return count == 0;
  }

  MoeMRange operator[](int64_t i) const {
    return {i == 0 ? 0 : ends[i - 1], ends[i]};
  }
};

struct MoeBlockingConfig {
  int64_t merge_mb = 1;
  int64_t chunk_mb = 1;
  int64_t macro_n = block_size_n();
};

struct MoeBlockingPlan {
  MoeBlockingConfig stage1;
  int64_t stage2_merge_mb = 1;
  MoeMRanges expert_ranges;
  // Reused for Stage 1 and Stage 2; both parallel regions are synchronous.
  int32_t* chunk_ends = nullptr;

  bool enabled() const {
    return !expert_ranges.empty();
  }

  int64_t a_elements(int64_t k) const {
    return stage1.chunk_mb * block_size_m() * k;
  }

  int64_t stage1_c_elements() const {
    return block_size_m() * stage1.merge_mb * stage1.macro_n;
  }

  int64_t scratch_c_elements() const {
    return std::max(2 * stage1_c_elements(), block_size_m() * stage2_merge_mb * block_size_n());
  }
};

// Alignment produces contiguous runs of blocks with the same expert ID.
// Never merge across experts, or across an arbitrary thread boundary.
MoeMRanges get_expert_ranges(const int32_t* expert_ids, int64_t mb_count, int32_t* range_ends) {
  int64_t count = 0;
  for (int64_t begin = 0; begin < mb_count;) {
    int64_t end = begin + 1;
    while (end < mb_count && expert_ids[end] == expert_ids[begin]) {
      ++end;
    }
    range_ends[count++] = static_cast<int32_t>(end);
    begin = end;
  }
  return {range_ends, count};
}

MoeMRanges make_m_chunks(const MoeMRanges& ranges, int64_t chunk_mb, int32_t* chunk_ends) {
  TORCH_CHECK(chunk_mb > 0, "M chunk size must be positive");
  int64_t count = 0;
  for (int64_t i = 0; i < ranges.size(); ++i) {
    const auto range = ranges[i];
    for (int64_t begin = range.begin; begin < range.end; begin += chunk_mb) {
      chunk_ends[count++] = static_cast<int32_t>(std::min(range.end, begin + chunk_mb));
    }
  }
  return {chunk_ends, count};
}

// Conservative regression-recovery policy.
constexpr int64_t kStage1MergeLimit = 2;
constexpr int64_t kStage2MergeLimit = 4;

MoeBlockingConfig
select_moe_blocking(const MoeMRanges& ranges, int64_t gemm_k, int64_t output_n, int64_t num_threads, bool stage1) {
  constexpr int64_t BM = block_size_m();
  constexpr int64_t PN = block_size_n();
  constexpr int64_t scalar_bytes = sizeof(at::BFloat16);
  const int64_t num_weights = stage1 ? 2 : 1;
  const int64_t budget = moe_cache_budget_bytes();
  const int64_t packed_nb = div_up(output_n, PN);

  const int64_t a_block_bytes = BM * gemm_k * scalar_bytes;
  const int64_t b_block_bytes = PN * gemm_k * scalar_bytes * num_weights;
  const int64_t c_block_bytes = BM * PN * sizeof(float) * num_weights;
  if (ranges.empty()) {
    return {};
  }

  int64_t max_expert_mb = 0;
  for (int64_t i = 0; i < ranges.size(); ++i) {
    max_expert_mb = std::max(max_expert_mb, ranges[i].size());
  }
  const int64_t max_merge = std::min({
      max_expert_mb,
      stage1 ? kStage1MergeLimit : kStage2MergeLimit,
      (budget - b_block_bytes) / (a_block_bytes + c_block_bytes),
  });

  const auto chunk_count = [&](int64_t chunk) {
    int64_t count = 0;
    for (int64_t i = 0; i < ranges.size(); ++i) {
      count += div_up(ranges[i].size(), chunk);
    }
    return count;
  };
  const int64_t target_tasks = std::min(std::max<int64_t>(1, num_threads), chunk_count(1) * packed_nb);
  const auto enough_tasks = [&](int64_t chunk, int64_t nb) { return chunk_count(chunk) * nb >= target_tasks; };

  for (int64_t merge = max_merge; merge >= 1; --merge) {
    if (!enough_tasks(merge, packed_nb)) {
      continue;
    }
    if (!stage1) {
      return {merge, merge, PN};
    }
    // Gather chunks are multiples of compute-M groups.
    const int64_t max_chunk = std::min(max_expert_mb, (budget - b_block_bytes - merge * c_block_bytes) / a_block_bytes);
    for (int64_t chunk = max_chunk / merge * merge; chunk >= merge; chunk -= merge) {
      const int64_t chunks = chunk_count(chunk);
      const int64_t required_nb = div_up(target_tasks, chunks);
      // ceil(packed_nb / n_blocks) >= required_nb. Solve directly for
      // the largest N group instead of searching every candidate.
      const int64_t parallel_n_limit = required_nb <= 1 ? packed_nb : (packed_nb - 1) / (required_nb - 1);
      const int64_t n_blocks =
          std::min(parallel_n_limit, (budget - chunk * a_block_bytes) / (b_block_bytes + merge * c_block_bytes));
      if (n_blocks < 1) {
        continue;
      }

      const int64_t macro_nb = div_up(packed_nb, n_blocks);
      // Preserve the separate gather-budget policy for wide weights.
      if (merge > 1 && macro_nb > 1 && packed_nb * b_block_bytes + merge * (a_block_bytes + c_block_bytes) > budget) {
        const int64_t gather_limit = std::min(max_expert_mb, budget / a_block_bytes);
        for (int64_t candidate = gather_limit / merge * merge; candidate > chunk; candidate -= merge) {
          if (enough_tasks(candidate, macro_nb)) {
            return {merge, candidate, n_blocks * PN};
          }
        }
      }
      return {merge, chunk, n_blocks * PN};
    }
  }
  // Baseline packed block when no larger cache-fitting configuration exists.
  return {};
}

// [NOTE]: Fused MoE kernel with AMX
//
//   The functionality is identical to triton kernel, excepts:
//     * fuse silu_and_mul with gemm1, therefore this kernel
//       allocates 2 intermediate_caches instead of 3
//     * add `offsets` in `moe_align_block_size` which keeps track
//       of starting offset for each M block. this is for keeping
//       output of silu_and_mul in sorted order, thus load_A for
//       the 2nd gemm would be contiguous, therefore we can directly
//       load A from intermediate_cache1.
//
//  TODO:
//     1. tune BLOCK_M and BLOCK_N (BLOCK_N * K fit L2)
//     2. add prefetch for load A which is indexed access
//     3. abstract at::native::cpublas::brgemm with WoQ gemm (M = 1 & M != 1)
//

template <typename scalar_t, int BLOCK_M, int BLOCK_N>
struct tinygemm_kernel_nn2 {
  static inline void apply(
      const scalar_t* __restrict__ A,
      const scalar_t* __restrict__ B0,
      const scalar_t* __restrict__ B1,
      scalar_t* __restrict__ C,
      int64_t K,
      int64_t lda,
      int64_t ldb,
      int64_t ldc) {
    TORCH_CHECK(false, "tinygemm_kernel_nn: scalar path not implemented!");
  }
};

#if defined(CPU_CAPABILITY_AVX512)
template <int BLOCK_M, int BLOCK_N>
struct tinygemm_kernel_nn2<at::BFloat16, BLOCK_M, BLOCK_N> {
  static inline void apply(
      const at::BFloat16* __restrict__ A,
      const at::BFloat16* __restrict__ B0,
      const at::BFloat16* __restrict__ B1,
      at::BFloat16* __restrict__ C,
      int64_t K,
      int64_t lda,
      int64_t ldb,
      int64_t ldc) {
    constexpr int ROWS = BLOCK_M;
    constexpr int COLS = BLOCK_N / 16;

    static_assert(COLS % 2 == 0);

    // prefetch distance
    constexpr int PREFETCH_SIZE_K = 0;

    __m512bh va;
    __m512bh vb0[COLS];
    __m512bh vb1[COLS];
    __m512 vc0[ROWS * COLS];
    __m512 vc1[ROWS * COLS];

    auto loadc = [&](auto i) {
      vc0[i] = _mm512_set1_ps(0.f);
      vc1[i] = _mm512_set1_ps(0.f);
    };
    Unroll<ROWS * COLS>{}(loadc);

    const int64_t K2 = K >> 1;
    const int64_t lda2 = lda >> 1;
    const int64_t ldb2 = ldb;  // ldb * 2 >> 1;
    const float* a_ptr = reinterpret_cast<const float*>(A);
    const float* b0_ptr = reinterpret_cast<const float*>(B0);
    const float* b1_ptr = reinterpret_cast<const float*>(B1);

    auto compute = [&](auto i, int64_t k) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;

      if constexpr (col == 0) {
        va = (__m512bh)(_mm512_set1_ps(a_ptr[row * lda2 + k]));
      }
      if constexpr (row == 0) {
        vb0[col] = (__m512bh)(_mm512_loadu_si512(b0_ptr + k * ldb2 + col * 16));
        vb1[col] = (__m512bh)(_mm512_loadu_si512(b1_ptr + k * ldb2 + col * 16));
        if constexpr (PREFETCH_SIZE_K > 0) {
          _mm_prefetch(b0_ptr + (k + PREFETCH_SIZE_K) * ldb2 + col * 16, _MM_HINT_T0);
          _mm_prefetch(b1_ptr + (k + PREFETCH_SIZE_K) * ldb2 + col * 16, _MM_HINT_T0);
        }
      }
      vc0[i] = _mm512_dpbf16_ps(vc0[i], va, vb0[col]);
      vc1[i] = _mm512_dpbf16_ps(vc1[i], va, vb1[col]);
    };
    for (int64_t k = 0; k < K2; ++k) {
      Unroll<ROWS * COLS>{}(compute, k);
    }

    auto storec = [&](auto i) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;
      // for COLS = 2, 4 use 512bit store
      if constexpr (col % 2 == 0) {
        __m512 x0 = vc0[row * COLS + col + 0];
        __m512 x1 = vc0[row * COLS + col + 1];
        __m512 y0 = vc1[row * COLS + col + 0];
        __m512 y1 = vc1[row * COLS + col + 1];
        x0 = _mm512_mul_ps(_mm512_rcp14_silu_ps(x0), y0);
        x1 = _mm512_mul_ps(_mm512_rcp14_silu_ps(x1), y1);

        _mm512_storeu_si512(
            reinterpret_cast<__m512i*>((C + row * ldc + col * 16)),
            (__m512i)(_mm512_cvtne2ps_pbh(__m512(x1), __m512(x0))));
      }
    };
    Unroll<ROWS * COLS>{}(storec);
  }
};
#endif

#define LAUNCH_TINYGEMM_KERNEL_NN(MB_SIZE, NB_SIZE)       \
  tinygemm_kernel_nn2<scalar_t, MB_SIZE, NB_SIZE>::apply( \
      A + mb_start * lda, B0 + nb_start * 2, B1 + nb_start * 2, C + mb_start * ldc + nb_start, K, lda, ldb, ldc);

template <typename scalar_t>
void tinygemm_kernel(
    const scalar_t* __restrict__ A,
    const scalar_t* __restrict__ B0,
    const scalar_t* __restrict__ B1,
    scalar_t* __restrict__ C,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t lda,
    int64_t ldb,
    int64_t ldc) {
  // pattern: 1-(2+2)-(8+8)
  constexpr int64_t BLOCK_M = 4;
  constexpr int64_t BLOCK_N = 32;
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);
  for (int mb = 0; mb < MB; ++mb) {
    int64_t mb_start = mb * BLOCK_M;
    int64_t mb_size = std::min(BLOCK_M, M - mb_start);
    for (int64_t nb = 0; nb < NB; ++nb) {
      int64_t nb_start = nb * BLOCK_N;
      int64_t nb_size = std::min(BLOCK_N, N - nb_start);

      switch (mb_size << 4 | nb_size >> 4) {
        // mb_size = 1
        case 0x12:
          LAUNCH_TINYGEMM_KERNEL_NN(1, 32);
          break;
        // mb_size = 2
        case 0x22:
          LAUNCH_TINYGEMM_KERNEL_NN(2, 32);
          break;
        // mb_size = 3
        case 0x32:
          LAUNCH_TINYGEMM_KERNEL_NN(3, 32);
          break;
        // mb_size = 4
        case 0x42:
          LAUNCH_TINYGEMM_KERNEL_NN(4, 32);
          break;
        default:
          TORCH_CHECK(false, "Unexpected block size, ", mb_size, "x", "nb_size");
      }
    }
  }
}

template <typename scalar_t, int BLOCK_M, int BLOCK_N>
struct tinygemm_kernel_nn {
  static inline void apply(
      const scalar_t* __restrict__ A,
      const scalar_t* __restrict__ B,
      float* __restrict__ C,
      int64_t K,
      int64_t lda,
      int64_t ldb,
      int64_t ldc) {
    TORCH_CHECK(false, "tinygemm_kernel_nn: scalar path not implemented!");
  }
};

#if defined(CPU_CAPABILITY_AVX512)
template <int BLOCK_M, int BLOCK_N>
struct tinygemm_kernel_nn<at::BFloat16, BLOCK_M, BLOCK_N> {
  static inline void apply(
      const at::BFloat16* __restrict__ A,
      const at::BFloat16* __restrict__ B,
      float* __restrict__ C,
      int64_t K,
      int64_t lda,
      int64_t ldb,
      int64_t ldc) {
    constexpr int ROWS = BLOCK_M;
    constexpr int COLS = BLOCK_N / 16;

    static_assert(COLS % 2 == 0);

    // prefetch distance
    constexpr int PREFETCH_SIZE_K = 0;

    __m512bh va;
    __m512bh vb[COLS];
    __m512 vc[ROWS * COLS];

    auto loadc = [&](auto i) { vc[i] = _mm512_set1_ps(0.f); };
    Unroll<ROWS * COLS>{}(loadc);

    const int64_t K2 = K >> 1;
    const int64_t lda2 = lda >> 1;
    const int64_t ldb2 = ldb;  // ldb * 2 >> 1;
    const float* a_ptr = reinterpret_cast<const float*>(A);
    const float* b_ptr = reinterpret_cast<const float*>(B);

    auto compute = [&](auto i, int64_t k) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;

      if constexpr (col == 0) {
        va = (__m512bh)(_mm512_set1_ps(a_ptr[row * lda2 + k]));
      }
      if constexpr (row == 0) {
        vb[col] = (__m512bh)(_mm512_loadu_si512(b_ptr + k * ldb2 + col * 16));
        if constexpr (PREFETCH_SIZE_K > 0) {
          _mm_prefetch(b_ptr + (k + PREFETCH_SIZE_K) * ldb2 + col * 16, _MM_HINT_T0);
        }
      }
      vc[i] = _mm512_dpbf16_ps(vc[i], va, vb[col]);
    };
    for (int64_t k = 0; k < K2; ++k) {
      Unroll<ROWS * COLS>{}(compute, k);
    }

    auto storec = [&](auto i) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;
      _mm512_storeu_ps(reinterpret_cast<__m512*>(C + row * ldc + col * 16), vc[i]);
    };
    Unroll<ROWS * COLS>{}(storec);
  }
};
#endif

#define LAUNCH_TINYGEMM_KERNEL_NN2(MB_SIZE, NB_SIZE)     \
  tinygemm_kernel_nn<scalar_t, MB_SIZE, NB_SIZE>::apply( \
      A + mb_start * lda, B + nb_start * 2, C + mb_start * ldc + nb_start, K, lda, ldb, ldc);

template <typename scalar_t>
void tinygemm_kernel(
    const scalar_t* __restrict__ A,
    const scalar_t* __restrict__ B,
    float* __restrict__ C,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t lda,
    int64_t ldb,
    int64_t ldc) {
  // pattern: 1-2-8
  constexpr int64_t BLOCK_M = 4;
  constexpr int64_t BLOCK_N = 32;
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);
  for (int mb = 0; mb < MB; ++mb) {
    int64_t mb_start = mb * BLOCK_M;
    int64_t mb_size = std::min(BLOCK_M, M - mb_start);
    for (int64_t nb = 0; nb < NB; ++nb) {
      int64_t nb_start = nb * BLOCK_N;
      int64_t nb_size = std::min(BLOCK_N, N - nb_start);

      switch (mb_size << 4 | nb_size >> 4) {
        // mb_size = 1
        case 0x12:
          LAUNCH_TINYGEMM_KERNEL_NN2(1, 32);
          break;
        // mb_size = 2
        case 0x22:
          LAUNCH_TINYGEMM_KERNEL_NN2(2, 32);
          break;
        // mb_size = 3
        case 0x32:
          LAUNCH_TINYGEMM_KERNEL_NN2(3, 32);
          break;
        // mb_size = 4
        case 0x42:
          LAUNCH_TINYGEMM_KERNEL_NN2(4, 32);
          break;
        default:
          TORCH_CHECK(false, "Unexpected block size, ", mb_size, "x", "nb_size");
      }
    }
  }
}

template <typename scalar_t>
void fused_experts_kernel_impl(
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ ic1,
    scalar_t* __restrict__ ic2,
    scalar_t* __restrict__ A_tmp,
    float* __restrict__ C_tmp,
    const scalar_t* __restrict__ input,
    const scalar_t* __restrict__ packed_w1,
    const scalar_t* __restrict__ packed_w2,
    const float* __restrict__ w1_bias,
    const float* __restrict__ w2_bias,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ offsets,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t E,
    int64_t topk,
    int64_t num_tokens_post_pad,
    const MoeBlockingPlan& plan,
    float alpha,
    float limit,
    CPUActMethod act_func,
    bool with_bias) {
  // handle 2 tiles per block
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t PACKED_BLOCK_N = block_size_n();
  const auto& stage1 = plan.stage1;
  const int64_t macro_n1 = stage1.macro_n;
  const int64_t stage1_c_elements = plan.stage1_c_elements();
  const int64_t scratch_c_elements = plan.scratch_c_elements();
  const int64_t a_stride = plan.a_elements(K);

  // stage 1: intermediate_cache1 = silu(hidden_states @ w1)
  const int64_t MB = div_up(num_tokens_post_pad, BLOCK_M);
  const int64_t NB = div_up(N, macro_n1);

  // strides for w1: [E, 2N, K]
  TORCH_CHECK(N % PACKED_BLOCK_N == 0, "Fixme when N is not multiples of ", PACKED_BLOCK_N);

  // Each VNNI weight block is packed independently.
  const int64_t stride_e = 2 * N * K;
  const int64_t stride_n = K;

  int64_t avg_M = std::max(int64_t(1), M * topk / E);
  const bool use_brgemm = can_use_brgemm<scalar_t>(avg_M);
  TORCH_CHECK(!plan.enabled() || use_brgemm, "Dynamic MoE blocking requires BRGEMM");
  TORCH_CHECK(stage1.merge_mb > 0 && stage1.chunk_mb >= stage1.merge_mb, "Invalid Stage 1 M blocking configuration");
  TORCH_CHECK(
      macro_n1 > 0 && macro_n1 % PACKED_BLOCK_N == 0,
      "Stage 1 macro N must be a positive multiple of the packed block size");
  TORCH_CHECK(
      use_brgemm ||
          (stage1.merge_mb == 1 && stage1.chunk_mb == 1 && macro_n1 == PACKED_BLOCK_N && plan.stage2_merge_mb == 1),
      "TinyGEMM requires the baseline MoE blocking configuration");
  const auto gather_block = [&](int64_t mb, scalar_t* A) {
    const int32_t* ids = sorted_ids + mb * BLOCK_M;
    const int64_t rows = offsets[mb + 1] - offsets[mb];
    for (int64_t m = 0; m < rows; ++m) {
      copy_stub(A + m * K, input + (ids[m] / topk) * K, K);
    }
  };
  const auto run_stage1_tile = [&](int64_t mb, int64_t mb_end, int64_t nb, const scalar_t* A, int tid) {
    float* __restrict__ C0 = C_tmp + tid * scratch_c_elements;
    float* __restrict__ C1 = C0 + stage1_c_elements;
    const int64_t n_size = std::min(N - nb * macro_n1, macro_n1);

    const int32_t expert_id = expert_ids[mb];
    const int64_t output_n = nb * macro_n1;

    const int64_t output_m = offsets[mb];
    const int64_t m_size = offsets[mb_end] - output_m;

    const scalar_t* __restrict__ B0 = packed_w1 + expert_id * stride_e + output_n * stride_n;
    const scalar_t* __restrict__ B1 = B0 + N * stride_n;

    // TinyGEMM reads one packed N block. Keep the fused SiLU path unchanged.
    if (!use_brgemm && act_func == CPUActMethod::silu_and_mul && !with_bias) {
      tinygemm_kernel(
          /* A     */ A,
          /* B0    */ B0,
          /* B1    */ B1,
          /* C     */ ic1 + output_m * N + output_n,
          /* M     */ m_size,
          /* N     */ n_size,
          /* K     */ K,
          /* lda   */ K,
          /* ldb   */ n_size,
          /* ldc   */ N);
      return;
    }

    if (use_brgemm) {
      for (int64_t packed_n = 0; packed_n < n_size; packed_n += PACKED_BLOCK_N) {
        const int64_t packed_n_size = std::min(PACKED_BLOCK_N, n_size - packed_n);

        at::native::cpublas::brgemm(
            /* M     */ m_size,
            /* N     */ packed_n_size,
            /* K     */ K,
            /* lda   */ K,
            /* ldb   */ packed_n_size,
            /* ldc   */ macro_n1,
            /* add_C */ false,
            /* A     */ A,
            /* B     */ B0 + packed_n * stride_n,
            /* C     */ C0 + packed_n);

        at::native::cpublas::brgemm(
            /* M     */ m_size,
            /* N     */ packed_n_size,
            /* K     */ K,
            /* lda   */ K,
            /* ldb   */ packed_n_size,
            /* ldc   */ macro_n1,
            /* add_C */ false,
            /* A     */ A,
            /* B     */ B1 + packed_n * stride_n,
            /* C     */ C1 + packed_n);
      }
    } else {
      tinygemm_kernel(
          /* A     */ A,
          /* B     */ B0,
          /* C     */ C0,
          /* M     */ m_size,
          /* N     */ n_size,
          /* K     */ K,
          /* lda   */ K,
          /* ldb   */ n_size,
          /* ldc   */ macro_n1);
      tinygemm_kernel(
          /* A     */ A,
          /* B     */ B1,
          /* C     */ C1,
          /* M     */ m_size,
          /* N     */ n_size,
          /* K     */ K,
          /* lda   */ K,
          /* ldb   */ n_size,
          /* ldc   */ macro_n1);
    }
    if (with_bias) {
      const float* __restrict__ B0_bias = w1_bias + expert_id * 2 * N + output_n;
      const float* __restrict__ B1_bias = w1_bias + expert_id * 2 * N + N + output_n;
      for (int64_t m = 0; m < m_size; ++m) {
        add_bias_stub(C0 + m * macro_n1, B0_bias, n_size);
        add_bias_stub(C1 + m * macro_n1, B1_bias, n_size);
      }
    }
    // 1.d activation and mul
    if (act_func == CPUActMethod::silu_and_mul) {
      for (int64_t m = 0; m < m_size; ++m) {
        silu_and_mul_stub(ic1 + (output_m + m) * N + output_n, C0 + m * macro_n1, C1 + m * macro_n1, n_size);
      }
    } else if (act_func == CPUActMethod::gelu_and_mul) {
      for (int64_t m = 0; m < m_size; ++m) {
        gelu_and_mul_stub(ic1 + (output_m + m) * N + output_n, C0 + m * macro_n1, C1 + m * macro_n1, n_size);
      }
    } else if (act_func == CPUActMethod::swiglu) {
      for (int64_t m = 0; m < m_size; ++m) {
        scalar_t* __restrict__ ic1_row = ic1 + (output_m + m) * N;
        clamp_sigmoid_and_mul_stub(ic1_row + output_n / 2, C0 + m * macro_n1, n_size / 2, alpha, limit);
        clamp_sigmoid_and_mul_stub(ic1_row + N / 2 + output_n / 2, C1 + m * macro_n1, n_size / 2, alpha, limit);
      }
    }
  };

  if (MB == 0) {
    return;
  }
  if (stage1.chunk_mb > 1) {
    const auto chunks = make_m_chunks(plan.expert_ranges, stage1.chunk_mb, plan.chunk_ends);
    parallel_2d(chunks.size(), NB, [&](int64_t group0, int64_t group1, int64_t nb0, int64_t nb1) {
      if (group0 >= group1 || nb0 >= nb1) {
        return;
      }
      const int tid = get_thread_num();
      scalar_t* A_chunk = A_tmp + tid * a_stride;
      // Each expert-local super chunk is gathered once per thread's N range.
      // Traverse N first inside the chunk, reusing each weight tile across
      // compute-M groups without re-gathering the activation.
      for (int64_t group = group0; group < group1; ++group) {
        const auto range = chunks[group];
        const int64_t mb_begin = range.begin;
        const int64_t mb_end = range.end;

        for (int64_t mb = mb_begin; mb < mb_end; ++mb) {
          gather_block(mb, A_chunk + (offsets[mb] - offsets[mb_begin]) * K);
        }

        for (int64_t nb = nb0; nb < nb1; ++nb) {
          for (int64_t mb = mb_begin; mb < mb_end;) {
            // make_m_chunks already guarantees an expert-local range.
            const int64_t merge_end = std::min(mb_end, mb + stage1.merge_mb);
            const scalar_t* A = A_chunk + (offsets[mb] - offsets[mb_begin]) * K;
            run_stage1_tile(mb, merge_end, nb, A, tid);
            mb = merge_end;
          }
        }
      }

      at::native::cpublas::brgemm_release();
    });
  } else {
    parallel_2d(MB, NB, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
      const int tid = get_thread_num();
      scalar_t* A = A_tmp + tid * a_stride;
      loop_2d<scalar_t>(mb0, mb1, nb0, nb1, macro_n1 * K * 2, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
        if (nb_offset == 0) {
          gather_block(mb, A);
        }
        run_stage1_tile(mb, mb + 1, nb, A, tid);
      });

      if (use_brgemm) {
        at::native::cpublas::brgemm_release();
      }
    });
  }

  // stage 2: intermediate_cache2 = intermediate_cache1 @ w2
  //   w2 : [E, K, N] as [E, OC, IC]
  const int64_t OC = K;  // rename K as OC
  const int64_t IC = N;  // rename N as IC
  const int64_t NB2 = div_up(OC, PACKED_BLOCK_N);
  const int64_t stride_e2 = OC * IC;

  // A and C are contiguous in expert-sorted order; routing IDs are block-padded.
  const auto run_stage2_tile = [&](int64_t mb_begin, int64_t mb_end, int64_t nb, float* C) {
    const int64_t expert_id = expert_ids[mb_begin];
    const int64_t m_start = offsets[mb_begin];
    const int64_t m_size = offsets[mb_end] - m_start;
    const int64_t output_n = nb * PACKED_BLOCK_N;
    const int64_t n_size = std::min(OC - output_n, PACKED_BLOCK_N);
    const scalar_t* __restrict__ A = ic1 + m_start * IC;
    const scalar_t* __restrict__ B = packed_w2 + expert_id * stride_e2 + output_n * IC;

    if (use_brgemm) {
      at::native::cpublas::brgemm(
          /* M     */ m_size,
          /* N     */ n_size,
          /* K     */ IC,
          /* lda   */ IC,
          /* ldb   */ n_size,
          /* ldc   */ PACKED_BLOCK_N,
          /* add_C */ false,
          /* A     */ A,
          /* B     */ B,
          /* C     */ C);
    } else {
      tinygemm_kernel(
          /* A     */ A,
          /* B     */ B,
          /* C     */ C,
          /* M     */ m_size,
          /* N     */ n_size,
          /* K     */ IC,
          /* lda   */ IC,
          /* ldb   */ n_size,
          /* ldc   */ PACKED_BLOCK_N);
    }

    if (with_bias) {
      const float* B_bias = w2_bias + expert_id * OC + output_n;
      for (int64_t m = 0; m < m_size; ++m) {
        add_bias_stub(C + m * PACKED_BLOCK_N, B_bias, n_size);
      }
    }
    for (int64_t mb = mb_begin; mb < mb_end; ++mb) {
      const int32_t* ids = sorted_ids + mb * BLOCK_M;
      const int64_t row0 = offsets[mb] - m_start;
      const int64_t rows = offsets[mb + 1] - offsets[mb];
      for (int64_t m = 0; m < rows; ++m) {
        const int32_t index = ids[m];
        copy_mul_stub(ic2 + index * K + output_n, C + (row0 + m) * PACKED_BLOCK_N, topk_weights[index], n_size);
      }
    }
  };

  if (plan.enabled()) {
    const int64_t merge = plan.stage2_merge_mb;
    const auto chunks = merge > 1 ? make_m_chunks(plan.expert_ranges, merge, plan.chunk_ends) : MoeMRanges{};
    const int64_t groups = chunks.empty() ? MB : chunks.size();
    const int64_t max_m = BLOCK_M * merge;
    const int64_t a_bytes = max_m * IC * sizeof(scalar_t);
    const int64_t b_bytes = PACKED_BLOCK_N * IC * sizeof(scalar_t);
    const int64_t c_bytes = max_m * PACKED_BLOCK_N * sizeof(float);
    const int64_t cache_blocks_nb = std::max<int64_t>(1, (moe_cache_budget_bytes() - a_bytes - c_bytes) / b_bytes);

    // Reuse a group of packed weights across M groups, but only accumulate one N block at a time.
    parallel_2d(groups, NB2, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
      float* C = C_tmp + get_thread_num() * scratch_c_elements;
      for (int64_t nbb = nb0; nbb < nb1; nbb += cache_blocks_nb) {
        const int64_t nb_end = std::min(nbb + cache_blocks_nb, nb1);
        for (int64_t group = mb0; group < mb1; ++group) {
          const MoeMRange range = chunks.empty() ? MoeMRange{group, group + 1} : chunks[group];
          for (int64_t nb = nbb; nb < nb_end; ++nb) {
            run_stage2_tile(range.begin, range.end, nb, C);
          }
        }
      }
      at::native::cpublas::brgemm_release();
    });
  } else {
    // Keep the original loop order and cache blocking for the non-optimized path.
    parallel_2d(MB, NB2, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
      float* C = C_tmp + get_thread_num() * scratch_c_elements;
      loop_2d<scalar_t>(mb0, mb1, nb0, nb1, PACKED_BLOCK_N * IC, [&](int64_t mb, int64_t nb, int64_t /* nb_offset */) {
        run_stage2_tile(mb, mb + 1, nb, C);
      });
      if (use_brgemm) {
        at::native::cpublas::brgemm_release();
      }
    });
  }

  // stage 3: out = intermediate_cache2.sum(dim=1)
  //   from [M, topk, K] to [M, K]
  at::parallel_for(0, M, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      sum_stub(output + m * K, ic2 + m * topk * K, topk, K);
    }
  });
}

template <typename scalar_t>
void shared_expert_kernel_impl(
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ ic1,
    scalar_t* __restrict__ input,
    const scalar_t* __restrict__ packed_w1,
    const scalar_t* __restrict__ packed_w2,
    const scalar_t* __restrict__ fused_experts_out,
    float routed_scaling_factor,
    int64_t M,
    int64_t N,
    int64_t K) {
  // handle 2 tiles per block
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();

  // stage 1: intermediate_cache1 = silu(hidden_states @ w1)
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);

  TORCH_CHECK(N % BLOCK_N == 0, "Fixme when N is not multiples of ", BLOCK_N);
  const int64_t stride_n = K;

  const bool use_brgemm = can_use_brgemm<scalar_t>(M);

  const bool apply_scaling_factor = fused_experts_out != nullptr;

  // here we only parallel on half of 2N to fuse silu_and_mul with gemm
  parallel_2d(MB, NB, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
    alignas(64) float C0[BLOCK_M * BLOCK_N];
    alignas(64) float C1[BLOCK_M * BLOCK_N];

    loop_2d<scalar_t>(mb0, mb1, nb0, nb1, BLOCK_N * K * 2, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
      // nb_upper from top half and nb_lower from bottom half
      int64_t nb_upper = nb, nb_lower = nb + NB;
      int64_t n_size = std::min(N - nb * BLOCK_N, BLOCK_N);
      int64_t m_size = std::min(M - mb * BLOCK_M, BLOCK_M);

      // A shape [m_size, K]
      const scalar_t* A = input + mb * BLOCK_M * K;

      // B shape [K, n_size] in vnni format
      const scalar_t* __restrict__ B0 = packed_w1 + nb_upper * BLOCK_N * stride_n;
      const scalar_t* __restrict__ B1 = packed_w1 + nb_lower * BLOCK_N * stride_n;

      if (use_brgemm) {
        // 1.b gemm: C0 = A @ B0
        at::native::cpublas::brgemm(
            /* M     */ m_size,
            /* N     */ n_size,
            /* K     */ K,
            /* lda   */ K,
            /* ldb   */ n_size,
            /* ldc   */ BLOCK_N,
            /* add_C */ false,
            /* A     */ A,
            /* B     */ B0,
            /* C     */ C0);

        // 1.c gemm: C1 = A @ B1
        at::native::cpublas::brgemm(
            /* M     */ m_size,
            /* N     */ n_size,
            /* K     */ K,
            /* lda   */ K,
            /* ldb   */ n_size,
            /* ldc   */ BLOCK_N,
            /* add_C */ false,
            /* A     */ A,
            /* B     */ B1,
            /* C     */ C1);

        // 1.d silu and mul
        for (int64_t m = 0; m < m_size; ++m) {
          silu_and_mul_stub(ic1 + (mb * BLOCK_M + m) * N + nb * BLOCK_N, C0 + m * BLOCK_N, C1 + m * BLOCK_N, BLOCK_N);
        }
      } else {
        // fused 1.bcd: silu_and_mul(A @ B0, A @ B1)
        tinygemm_kernel(
            /* A     */ A,
            /* B0    */ B0,
            /* B1    */ B1,
            /* C     */ ic1 + mb * BLOCK_M * N + nb * BLOCK_N,
            /* M     */ m_size,
            /* N     */ n_size,
            /* K     */ K,
            /* lda   */ K,
            /* ldb   */ n_size,
            /* ldc   */ N);
      }
    });

    if (use_brgemm) {
      at::native::cpublas::brgemm_release();
    }
  });

  // stage 2: output = intermediate_cache1 @ w2
  //   w2 : [K, N] as [OC, IC]
  const int64_t OC = K;  // rename K as OC
  const int64_t IC = N;  // rename N as IC
  const int64_t MB2 = MB;
  const int64_t NB2 = div_up(OC, BLOCK_N);
  const int64_t stride_oc = IC;

  // parallel on [MB2, NB2]
  parallel_2d(MB2, NB2, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
    alignas(64) float C[BLOCK_M * BLOCK_N];

    loop_2d<scalar_t>(mb0, mb1, nb0, nb1, BLOCK_N * IC, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
      int64_t m_size = std::min(M - mb * BLOCK_M, BLOCK_M);
      int64_t n_size = std::min(OC - nb * BLOCK_N, BLOCK_N);

      // A shape [m_size, IC]
      const scalar_t* __restrict__ A = ic1 + mb * BLOCK_M * N;

      // B shape [IC, n_size] in vnni format
      const scalar_t* __restrict__ B = packed_w2 + nb * BLOCK_N * stride_oc;

      // 2.a gemm: C = A @ B
      if (use_brgemm) {
        at::native::cpublas::brgemm(
            /* M     */ m_size,
            /* N     */ n_size,
            /* K     */ IC,
            /* lda   */ IC,
            /* ldb   */ n_size,
            /* ldc   */ BLOCK_N,
            /* add_C */ false,
            /* A     */ A,
            /* B     */ B,
            /* C     */ C);
      } else {
        tinygemm_kernel(
            /* A     */ A,
            /* B     */ B,
            /* C     */ C,
            /* M     */ m_size,
            /* N     */ n_size,
            /* K     */ IC,
            /* lda   */ IC,
            /* ldb   */ n_size,
            /* ldc   */ BLOCK_N);
      }

      // 2.b copy from C to output and add fused_experts_out
      scalar_t* __restrict__ out = output + mb * BLOCK_M * K + nb * BLOCK_N;
      const scalar_t* __restrict__ fused_out =
          apply_scaling_factor ? fused_experts_out + mb * BLOCK_M * K + nb * BLOCK_N : nullptr;
      for (int64_t m = 0; m < m_size; ++m) {
        const scalar_t* __restrict__ fused_out_row = apply_scaling_factor ? (fused_out + m * K) : nullptr;
        add_mul_stub(out + m * K, C + m * BLOCK_N, fused_out_row, routed_scaling_factor, n_size);
      }
    });

    if (use_brgemm) {
      at::native::cpublas::brgemm_release();
    }
  });
}

int64_t btmp_size_per_thread(CPUQuantMethod quant, int64_t N, int64_t K) {
  switch (quant) {
    case CPUQuantMethod::FP8_W8A16:
      return moe_btmp_elems_per_thread<at::Float8_e4m3fn>(N, K) * static_cast<int64_t>(sizeof(uint16_t));
    case CPUQuantMethod::MXFP4_W4A16:
      return moe_btmp_elems_per_thread<uint8_t>(N, K) * static_cast<int64_t>(sizeof(uint16_t));
    case CPUQuantMethod::MXFP4_W4A8_INT8:
    case CPUQuantMethod::INT4_W4A8:
      return moe_btmp_elems_per_thread<int8_t>(N, K);
    default:
      return 0;
  }
}

struct MoeScratch {
  void* B_tmp = nullptr;
  void* A_tmp = nullptr;
  int32_t* align = nullptr;
  void* ic1 = nullptr;
  void* ic2 = nullptr;
  uint8_t* Aq_tmp = nullptr;
  float* As_tmp = nullptr;
  int32_t* Azp_tmp = nullptr;
};

MoeScratch alloc_moe_scratch(
    cpu::Workspace& ws,
    CPUQuantMethod quant,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t topk,
    int num_threads,
    int64_t align_elems) {
  constexpr int64_t BLOCK_M = block_size_m();

  // M-invariant per-thread scratch first so thread slice addresses stay fixed across dynamic M.
  const int64_t b_bytes = num_threads * btmp_size_per_thread(quant, N, K);
  const size_t off_B = b_bytes > 0 ? ws.reserve_bytes(static_cast<size_t>(b_bytes)) : 0;
  const size_t off_A = ws.reserve_bytes(static_cast<size_t>(num_threads * BLOCK_M * K * get_act_elem_size(quant)));

  // M-dependent scratch second.
  const bool need_act_quant = quant == CPUQuantMethod::INT8_W8A8 || quant == CPUQuantMethod::MXFP4_W4A8_INT8 ||
                              quant == CPUQuantMethod::INT4_W4A8;
  const bool need_act_zp = quant == CPUQuantMethod::MXFP4_W4A8_INT8 || quant == CPUQuantMethod::INT4_W4A8;
  const int64_t act_groups_k =
      quant == CPUQuantMethod::INT4_W4A8 ? int4_w4a8_num_k_blocks(K) : mxfp4_w4a8_num_act_groups(K);
  const int64_t act_groups_n =
      quant == CPUQuantMethod::INT4_W4A8 ? int4_w4a8_num_k_blocks(N) : mxfp4_w4a8_num_act_groups(N);
  const int64_t act_scale_elems = need_act_zp ? std::max(M * act_groups_k, M * topk * act_groups_n) : M * topk;

  const size_t off_align = ws.reserve<int32_t>(align_elems);
  const size_t off_ic1 = ws.reserve<uint16_t>(M * topk * N);
  const size_t off_ic2 = ws.reserve<uint16_t>(M * topk * K);
  const size_t off_Aq = need_act_quant ? ws.reserve<uint8_t>(std::max(M * K, M * topk * N)) : 0;
  const size_t off_As = need_act_quant ? ws.reserve<float>(act_scale_elems) : 0;
  const size_t off_Azp = need_act_zp ? ws.reserve<int32_t>(act_scale_elems) : 0;

  ws.allocate();

  return {
      b_bytes > 0 ? ws.ptr<void>(off_B) : nullptr,
      ws.ptr<void>(off_A),
      ws.ptr<int32_t>(off_align),
      ws.ptr<void>(off_ic1),
      ws.ptr<void>(off_ic2),
      need_act_quant ? ws.ptr<uint8_t>(off_Aq) : nullptr,
      need_act_quant ? ws.ptr<float>(off_As) : nullptr,
      need_act_zp ? ws.ptr<int32_t>(off_Azp) : nullptr,
  };
}

}  // anonymous namespace

// common checks
template <CPUQuantMethod quant>
static inline void check_moe_scales(
    const std::optional<at::Tensor>& w1_scale,
    const std::optional<at::Tensor>& w2_scale,
    const std::optional<std::vector<int64_t>> block_size) {
  if constexpr (quant == CPUQuantMethod::INT8_W8A8) {
    TORCH_CHECK(w1_scale.has_value(), "missing w1_scale for int8 w8a8.");
    TORCH_CHECK(w2_scale.has_value(), "missing w2_scale for int8 w8a8.");
  } else if constexpr (quant == CPUQuantMethod::FP8_W8A16) {
    TORCH_CHECK(w1_scale.has_value(), "missing w1_scale for fp8 w8a16.");
    TORCH_CHECK(w2_scale.has_value(), "missing w2_scale for fp8 w8a16.");
    TORCH_CHECK(block_size.has_value(), "missing block_size for fp8 w8a16.");
    TORCH_CHECK(block_size.value().size() == 2, "expect block_size.size() to be 2.");
  } else if constexpr (quant == CPUQuantMethod::MXFP4_W4A16) {
    TORCH_CHECK(w1_scale.has_value(), "missing w1_scale for mxfp4.");
    TORCH_CHECK(w2_scale.has_value(), "missing w2_scale for mxfp4.");
    TORCH_CHECK(w1_scale.value().scalar_type() == at::kByte, "expect w1_scale to be uint8.");
    TORCH_CHECK(w2_scale.value().scalar_type() == at::kByte, "expect w2_scale to be uint8.");
  } else if constexpr (quant == CPUQuantMethod::MXFP4_W4A8_INT8) {
    TORCH_CHECK(w1_scale.has_value(), "missing w1_scale for mxfp4 w4a8 int8.");
    TORCH_CHECK(w2_scale.has_value(), "missing w2_scale for mxfp4 w4a8 int8.");
    TORCH_CHECK(w1_scale.value().scalar_type() == at::kFloat, "expect w1_scale to be float32.");
    TORCH_CHECK(w2_scale.value().scalar_type() == at::kFloat, "expect w2_scale to be float32.");
  }
}

static inline void check_moe_scales(
    int64_t moe_comp_method,
    const std::optional<at::Tensor>& w1_scale,
    const std::optional<at::Tensor>& w2_scale,
    const std::optional<std::vector<int64_t>> block_size) {
  if (moe_comp_method == CPUQuantMethod::INT8_W8A8) {
    check_moe_scales<CPUQuantMethod::INT8_W8A8>(w1_scale, w2_scale, block_size);
  } else if (moe_comp_method == CPUQuantMethod::FP8_W8A16) {
    check_moe_scales<CPUQuantMethod::FP8_W8A16>(w1_scale, w2_scale, block_size);
  } else if (moe_comp_method == CPUQuantMethod::MXFP4_W4A16) {
    check_moe_scales<CPUQuantMethod::MXFP4_W4A16>(w1_scale, w2_scale, block_size);
  } else if (moe_comp_method == CPUQuantMethod::MXFP4_W4A8_INT8) {
    check_moe_scales<CPUQuantMethod::MXFP4_W4A8_INT8>(w1_scale, w2_scale, block_size);
  }
}

// block_size_N == 1 selects the per-channel scale layout: one scale value per
// output row, constant across the whole reduction dim, so block_size_K is not
// meaningful (the reduction dim differs between w1 [K] and w2 [N]) and is
// ignored; w1s/w2s are simply expected to have a trailing dim of 1.
#define CHECK_MOE_SCALES_FP8(DIM0, DIM1)                                            \
  auto w1s = w1_scale.value();                                                      \
  auto w2s = w2_scale.value();                                                      \
  auto block_size_val = block_size.value();                                         \
  int64_t block_size_N = block_size_val[0];                                         \
  int64_t block_size_K = block_size_val[1];                                         \
  bool per_channel_scale = (block_size_N == 1);                                     \
  TORCH_CHECK(w1s.size(DIM0) == div_up(2 * N, block_size_N));                       \
  TORCH_CHECK(w2s.size(DIM0) == div_up(K, block_size_N));                           \
  TORCH_CHECK(w1s.size(DIM1) == (per_channel_scale ? 1 : div_up(K, block_size_K))); \
  TORCH_CHECK(w2s.size(DIM1) == (per_channel_scale ? 1 : div_up(N, block_size_K)))

// hidden_states: [M, K]
// w1: [E, 2N, K] or [E, 2N, K / 2] for uint8
// w2: [E, K, N] or [E, K, N / 2] for uint8
// topk_weights: [M, topk]
// topk_ids: [M, topk] (int32_t)
//

at::Tensor fused_experts_cpu(
    at::Tensor& hidden_states,
    at::Tensor& w1,
    at::Tensor& w2,
    at::Tensor& topk_weights,
    at::Tensor& topk_ids,
    bool inplace,
    int64_t moe_comp_method,
    const std::optional<at::Tensor>& w1_scale,
    const std::optional<at::Tensor>& w2_scale,
    const std::optional<at::Tensor>& w1_zero,
    const std::optional<at::Tensor>& w2_zero,
    const std::optional<std::vector<int64_t>> block_size,
    const std::optional<at::Tensor>& w1_bias,
    const std::optional<at::Tensor>& w2_bias,
    const std::optional<double>& alpha,
    const std::optional<double>& limit,
    bool is_vnni,
    const std::optional<std::string>& activation) {
  const CPUActMethod act_func = act_method_from_string(activation, alpha.has_value() && limit.has_value());
  // The int8 kernel only supports SiLU; int4 supports SiLU and GELU.
  TORCH_CHECK(
      !(moe_comp_method == CPUQuantMethod::INT8_W8A8) || act_func == CPUActMethod::silu_and_mul,
      "fused_experts_cpu: INT8_W8A8 supports activation='silu' only");
  TORCH_CHECK(
      moe_comp_method != CPUQuantMethod::INT4_W4A8 || act_func == CPUActMethod::silu_and_mul ||
          act_func == CPUActMethod::gelu_and_mul,
      "fused_experts_cpu: INT4_W4A8 supports activation='silu' or 'gelu'");

  auto packed_w1 = is_vnni ? w1 : convert_weight_packed(w1);
  auto packed_w2 = is_vnni ? w2 : convert_weight_packed(w2);

  constexpr int64_t BLOCK_M = block_size_m();

  const auto st = hidden_states.scalar_type();
  // TODO: fused_topk_torch_native (CPU fallback for models like MiniMax)
  // returns int64 topk_ids; fused_experts_cpu requires int32. Remove the typecast after topk kernel is provided
  auto topk_ids_ = topk_ids.scalar_type() == at::kInt ? topk_ids : topk_ids.to(at::kInt);

  CHECK_INPUT(hidden_states);
  CHECK_INPUT(w1);
  CHECK_INPUT(w2);
  CHECK_EQ(topk_weights.sizes(), topk_ids_.sizes());
  CHECK_DIM(2, hidden_states);
  CHECK_DIM(3, w1);
  CHECK_DIM(3, w2);
  CHECK_DIM(2, topk_weights);
  CHECK_DIM(2, topk_ids_);

  CHECK_EQ(topk_ids_.scalar_type(), at::kInt);

  // TODO: support topk_weights to be bf16 or fp16 in the kernel.
  // The topk_weights of llama4 is computed via Llama4MoE:custom_routing_function and is bf16/fp16
  // while the kernel currently only supports it to be float32
  auto topk_weights_ = topk_weights.to(at::kFloat);
  CHECK_EQ(topk_weights_.scalar_type(), at::kFloat);

  int64_t M = hidden_states.size(0);
  int64_t K = hidden_states.size(1);
  int64_t N = moe_comp_method == CPUQuantMethod::INT4_W4A8 ? w1_scale.value().size(1) * w1_scale.value().size(3) / 2
                                                           : w1.size(1) / 2;
  int64_t E = w1.size(0);
  int64_t topk = topk_weights_.size(1);

  // we use int32_t compensation for int8 w8a8
  int64_t packed_K = get_row_size(static_cast<CPUQuantMethod>(moe_comp_method), K);
  int64_t packed_N = get_row_size(static_cast<CPUQuantMethod>(moe_comp_method), N);

  // check weight shapes
  CHECK_EQ(w2.size(0), E);
  if (moe_comp_method != CPUQuantMethod::INT4_W4A8) {
    CHECK_EQ(w2.size(1), K);
    CHECK_EQ(packed_w1.size(2), packed_K);
    CHECK_EQ(packed_w2.size(2), packed_N);
  }
  // check scales
  check_moe_scales(moe_comp_method, w1_scale, w2_scale, block_size);

  at::Tensor out_hidden_states = inplace ? hidden_states : at::empty_like(hidden_states);

  const int64_t avg_M = std::max(int64_t(1), M * topk / E);
  const bool enable_blocking =
      moe_comp_method == CPUQuantMethod::BF16 && st == at::kBFloat16 && can_use_brgemm<at::BFloat16>(avg_M);
  int num_threads = at::get_num_threads();
  int64_t max_num_tokens_padded = M * topk + E * (BLOCK_M - 1);
  int64_t max_num_blocks = div_up(max_num_tokens_padded, BLOCK_M);
  const int64_t align_elems =
      max_num_tokens_padded + max_num_blocks + (num_threads + 1) * E + (E + 1) + (max_num_blocks + 1) +
      (enable_blocking ? 2 * max_num_blocks : 0);

  cpu::Workspace ws;
  const MoeScratch buf =
      alloc_moe_scratch(ws, static_cast<CPUQuantMethod>(moe_comp_method), M, N, K, topk, num_threads, align_elems);

  // Keep sorted_ids/expert_ids/total_cnts/cumsums/offsets contiguous; zeroing below spans total_cnts + cumsums.
  int32_t* __restrict__ sorted_ids = buf.align;
  int32_t* __restrict__ expert_ids = sorted_ids + max_num_tokens_padded;
  int32_t* __restrict__ total_cnts = expert_ids + max_num_blocks;
  int32_t* __restrict__ cumsums = total_cnts + (num_threads + 1) * E;
  int32_t* __restrict__ offsets = cumsums + (E + 1);

  // init sorted_ids with `numel` as the padding number
  // init expert_ids with `num_experts`
  int64_t numel = M * topk;
  at::parallel_for(0, max_num_blocks, GRAIN_SIZE / BLOCK_M, [&](int64_t begin, int64_t end) {
    int64_t m_start = begin * BLOCK_M;
    int64_t m_size = std::min((end - begin) * BLOCK_M, max_num_tokens_padded - m_start);
    fill_stub(sorted_ids + m_start, (int32_t)numel, m_size);
    fill_stub(expert_ids + begin, (int32_t)E, end - begin);
  });
  // zero total_cnts and cumsums
  at::parallel_for(0, (num_threads + 1) * E + (E + 1), GRAIN_SIZE, [&](int64_t begin, int64_t end) {
    fill_stub(total_cnts + begin, 0, end - begin);
  });

  // align experts index
  int64_t num_tokens_post_pad = moe_align_block_size<BLOCK_M>(
      sorted_ids, expert_ids, topk_ids_.data_ptr<int32_t>(), total_cnts, cumsums, offsets, E, numel, num_threads);

  MoeBlockingPlan plan;
  if (enable_blocking) {
    const int64_t mb_count = div_up(num_tokens_post_pad, BLOCK_M);
    TORCH_CHECK(
        mb_count <= max_num_blocks && mb_count <= INT32_MAX, "Too many MoE M blocks for the routing scratch buffer");
    // A range or chunk contains at least one block, so MB entries suffice.
    int32_t* range_ends = offsets + max_num_blocks + 1;
    plan.chunk_ends = range_ends + max_num_blocks;
    plan.expert_ranges = get_expert_ranges(expert_ids, mb_count, range_ends);
    plan.stage1 = select_moe_blocking(plan.expert_ranges, K, N, num_threads, /*stage1=*/true);
    plan.stage2_merge_mb = select_moe_blocking(plan.expert_ranges, N, K, num_threads, /*stage1=*/false).merge_mb;
  }
  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "fused_experts_kernel_impl", [&] {
    static_assert(sizeof(scalar_t) == sizeof(uint16_t));
    scalar_t* __restrict__ intermediate_cache1 = static_cast<scalar_t*>(buf.ic1);
    scalar_t* __restrict__ intermediate_cache2 = static_cast<scalar_t*>(buf.ic2);

    if (moe_comp_method == CPUQuantMethod::INT8_W8A8) {
      auto w1s = w1_scale.value();
      auto w2s = w2_scale.value();
      TORCH_CHECK(w1s.numel() == E * 2 * N);
      TORCH_CHECK(w2s.numel() == E * K);

      fused_experts_int8_kernel_impl<scalar_t>(
          out_hidden_states.data_ptr<scalar_t>(),
          intermediate_cache1,
          intermediate_cache2,
          static_cast<uint8_t*>(buf.A_tmp),
          buf.Aq_tmp,
          buf.As_tmp,
          hidden_states.data_ptr<scalar_t>(),
          packed_w1.data_ptr<int8_t>(),
          packed_w2.data_ptr<int8_t>(),
          w1s.data_ptr<float>(),
          w2s.data_ptr<float>(),
          topk_weights_.data_ptr<float>(),
          sorted_ids,
          expert_ids,
          offsets,
          M,
          N,
          K,
          E,
          topk,
          num_tokens_post_pad);
    } else if (moe_comp_method == CPUQuantMethod::FP8_W8A16) {
      bool with_bias = w1_bias.has_value();

      CHECK_MOE_SCALES_FP8(1, 2);
      fused_experts_fp8_kernel_impl<scalar_t>(
          out_hidden_states.data_ptr<scalar_t>(),
          intermediate_cache1,
          intermediate_cache2,
          static_cast<scalar_t*>(buf.A_tmp),
          static_cast<scalar_t*>(buf.B_tmp),
          hidden_states.data_ptr<scalar_t>(),
          packed_w1.data_ptr<at::Float8_e4m3fn>(),
          packed_w2.data_ptr<at::Float8_e4m3fn>(),
          with_bias ? w1_bias.value().data_ptr<float>() : nullptr,
          with_bias ? w2_bias.value().data_ptr<float>() : nullptr,
          w1s.data_ptr<float>(),
          w2s.data_ptr<float>(),
          block_size_N,
          block_size_K,
          topk_weights_.data_ptr<float>(),
          sorted_ids,
          expert_ids,
          offsets,
          M,
          N,
          K,
          E,
          topk,
          num_tokens_post_pad,
          alpha.has_value() ? float(alpha.value()) : 0,
          limit.has_value() ? float(limit.value()) : 0,
          act_func,
          with_bias);
    } else if (moe_comp_method == CPUQuantMethod::MXFP4_W4A16) {
      bool with_bias = w1_bias.has_value();

      // mxfp4 supports only group size of 32 (2^5)
      constexpr int64_t group_size = 32;
      auto w1s = w1_scale.value();
      auto w2s = w2_scale.value();
      TORCH_CHECK(w1s.numel() == (E * 2 * N * K >> 5), "mxfp4 w1_scale must hold one scale per 32 weights.");
      TORCH_CHECK(w2s.numel() == (E * K * N >> 5), "mxfp4 w2_scale must hold one scale per 32 weights.");
      fused_experts_fp4_kernel_impl<scalar_t>(
          out_hidden_states.data_ptr<scalar_t>(),
          intermediate_cache1,
          intermediate_cache2,
          static_cast<scalar_t*>(buf.A_tmp),
          static_cast<scalar_t*>(buf.B_tmp),
          hidden_states.data_ptr<scalar_t>(),
          packed_w1.data_ptr<uint8_t>(),
          packed_w2.data_ptr<uint8_t>(),
          with_bias ? w1_bias.value().data_ptr<float>() : nullptr,
          with_bias ? w2_bias.value().data_ptr<float>() : nullptr,
          w1s.data_ptr<uint8_t>(),
          w2s.data_ptr<uint8_t>(),
          /*block_size_K*/ group_size,
          topk_weights_.data_ptr<float>(),
          sorted_ids,
          expert_ids,
          offsets,
          M,
          N,
          K,
          E,
          topk,
          num_tokens_post_pad,
          alpha.has_value() ? float(alpha.value()) : 0,
          limit.has_value() ? float(limit.value()) : 0,
          act_func,
          with_bias);
    } else if (moe_comp_method == CPUQuantMethod::MXFP4_W4A8_INT8) {
      TORCH_CHECK(is_vnni, "fused_experts_cpu: MXFP4_W4A8_INT8 requires prepacked weights (is_vnni=True).");
      TORCH_CHECK(w1_zero.has_value() && w2_zero.has_value(), "missing group shifts (w1_zero/w2_zero) for mxfp4 w4a8.");
      bool with_bias = w1_bias.has_value();

      auto w1s = w1_scale.value();
      auto w2s = w2_scale.value();
      auto w1_sh = w1_zero.value();
      auto w2_sh = w2_zero.value();
      TORCH_CHECK(w1s.numel() == E * 2 * N, "mxfp4 w4a8 w1_scale must have E * 2 * N elements.");
      TORCH_CHECK(w2s.numel() == E * K, "mxfp4 w4a8 w2_scale must have E * K elements.");
      TORCH_CHECK(w1_sh.scalar_type() == at::kByte && w2_sh.scalar_type() == at::kByte, "expect group shifts uint8.");
      TORCH_CHECK(w1_sh.numel() == (E * 2 * N * K >> 5), "mxfp4 w4a8 w1_shifts must hold one shift per 32 weights.");
      TORCH_CHECK(w2_sh.numel() == (E * K * N >> 5), "mxfp4 w4a8 w2_shifts must hold one shift per 32 weights.");

      fused_experts_fp4_w4a8_int8_kernel_impl<scalar_t>(
          out_hidden_states.data_ptr<scalar_t>(),
          intermediate_cache1,
          intermediate_cache2,
          static_cast<uint8_t*>(buf.A_tmp),
          buf.Aq_tmp,
          buf.As_tmp,
          buf.Azp_tmp,
          static_cast<int8_t*>(buf.B_tmp),
          hidden_states.data_ptr<scalar_t>(),
          packed_w1.data_ptr<uint8_t>(),
          packed_w2.data_ptr<uint8_t>(),
          with_bias ? w1_bias.value().data_ptr<float>() : nullptr,
          with_bias ? w2_bias.value().data_ptr<float>() : nullptr,
          w1s.data_ptr<float>(),
          w2s.data_ptr<float>(),
          w1_sh.data_ptr<uint8_t>(),
          w2_sh.data_ptr<uint8_t>(),
          topk_weights_.data_ptr<float>(),
          sorted_ids,
          expert_ids,
          offsets,
          M,
          N,
          K,
          E,
          topk,
          num_tokens_post_pad,
          alpha.has_value() ? float(alpha.value()) : 0,
          limit.has_value() ? float(limit.value()) : 0,
          act_func,
          with_bias);
    } else if (moe_comp_method == CPUQuantMethod::INT4_W4A8) {
      // packed_w: [E, Nc, (K/2)*BLOCK_N + KB*BLOCK_N*sizeof(int32_t)]
      // w_scale: [E, Nc, KB, BLOCK_N], w_zero (group meta): [E, Nc, G, 64 (sym) or 96 (asym)]
      int64_t num_groups = w1_zero.value().size(2);
      const int group_size = K / num_groups;
      const bool w1_is_sym = w1_zero.value().size(3) == kInt4GroupMetaSymBytes;
      const bool w2_is_sym = w2_zero.value().size(3) == kInt4GroupMetaSymBytes;
      fused_experts_int4_w4a8_kernel_impl<scalar_t>(
          out_hidden_states.data_ptr<scalar_t>(),
          intermediate_cache1,
          intermediate_cache2,
          static_cast<uint8_t*>(buf.A_tmp),
          buf.Aq_tmp,
          buf.As_tmp,
          buf.Azp_tmp,
          static_cast<int8_t*>(buf.B_tmp),
          hidden_states.data_ptr<scalar_t>(),
          packed_w1.data_ptr<uint8_t>(),
          packed_w2.data_ptr<uint8_t>(),
          w1_zero.value().data_ptr<int8_t>(),
          w2_zero.value().data_ptr<int8_t>(),
          w1_scale.value().data_ptr<float>(),
          w2_scale.value().data_ptr<float>(),
          group_size,
          w1_is_sym,
          w2_is_sym,
          topk_weights_.data_ptr<float>(),
          sorted_ids,
          expert_ids,
          offsets,
          M,
          N,
          K,
          E,
          topk,
          num_tokens_post_pad,
          act_func);
    } else {
      bool with_bias = w1_bias.has_value();
      cpu::Workspace blocking_ws;
      const bool need_blocking_a = plan.stage1.chunk_mb > 1;
      const size_t off_blocking_a =
          need_blocking_a ? blocking_ws.reserve<uint16_t>(num_threads * plan.a_elements(K)) : 0;
      const size_t off_c = blocking_ws.reserve<float>(num_threads * plan.scratch_c_elements());
      blocking_ws.allocate();

      fused_experts_kernel_impl<scalar_t>(
          out_hidden_states.data_ptr<scalar_t>(),
          intermediate_cache1,
          intermediate_cache2,
          need_blocking_a ? blocking_ws.ptr<scalar_t>(off_blocking_a) : static_cast<scalar_t*>(buf.A_tmp),
          blocking_ws.ptr<float>(off_c),
          hidden_states.data_ptr<scalar_t>(),
          packed_w1.data_ptr<scalar_t>(),
          packed_w2.data_ptr<scalar_t>(),
          with_bias ? w1_bias.value().data_ptr<float>() : nullptr,
          with_bias ? w2_bias.value().data_ptr<float>() : nullptr,
          topk_weights_.data_ptr<float>(),
          sorted_ids,
          expert_ids,
          offsets,
          M,
          N,
          K,
          E,
          topk,
          num_tokens_post_pad,
          plan,
          alpha.has_value() ? float(alpha.value()) : 0,
          limit.has_value() ? float(limit.value()) : 0,
          act_func,
          with_bias);
    }
  });
  return out_hidden_states;
}

// shared expert kernel
//
// hidden_states: [M, K]
// w1: [2N, K]
// w2: [K, N]
// fused_experts_out
at::Tensor shared_expert_cpu(
    at::Tensor& hidden_states,
    at::Tensor& w1,
    at::Tensor& w2,
    const std::optional<at::Tensor>& fused_experts_out,
    const std::optional<double> routed_scaling_factor,
    bool inplace,
    bool use_int8_w8a8,
    bool use_fp8_w8a16,
    const std::optional<at::Tensor>& w1_scale,
    const std::optional<at::Tensor>& w2_scale,
    const std::optional<std::vector<int64_t>> block_size,
    bool is_vnni) {
  auto packed_w1 = is_vnni ? w1 : convert_weight_packed(w1);
  auto packed_w2 = is_vnni ? w2 : convert_weight_packed(w2);

  double routed_scaling_factor_value = 0;
  if (routed_scaling_factor.has_value()) {
    TORCH_CHECK(fused_experts_out.has_value(), "shared_expert_cpu: expect fused_experts_out.");
    const auto fused_experts_out_tensor = fused_experts_out.value();
    routed_scaling_factor_value = routed_scaling_factor.value();
    CHECK_INPUT(fused_experts_out_tensor);
    CHECK_EQ(hidden_states.sizes(), fused_experts_out_tensor.sizes());
  }

  const auto st = hidden_states.scalar_type();
  CHECK_INPUT(hidden_states);
  CHECK_INPUT(w1);
  CHECK_INPUT(w2);
  CHECK_DIM(2, hidden_states);
  CHECK_DIM(2, w1);
  CHECK_DIM(2, w2);
  CHECK_EQ(hidden_states.scalar_type(), st);

  int64_t M = hidden_states.size(0);
  int64_t K = hidden_states.size(1);
  int64_t N = w1.size(0) / 2;

  // we use int32_t compensation for int8 w8a8
  int64_t packed_K = get_row_size(K, use_int8_w8a8);
  int64_t packed_N = get_row_size(N, use_int8_w8a8);

  // check weight shapes
  CHECK_EQ(w2.size(0), K);
  CHECK_EQ(packed_w1.size(1), packed_K);
  CHECK_EQ(packed_w2.size(1), packed_N);

  // check scales
  if (use_int8_w8a8) {
    check_moe_scales<CPUQuantMethod::INT8_W8A8>(w1_scale, w2_scale, block_size);
  } else if (use_fp8_w8a16) {
    check_moe_scales<CPUQuantMethod::FP8_W8A16>(w1_scale, w2_scale, block_size);
  }

  at::Tensor out_hidden_states = inplace ? hidden_states : at::empty_like(hidden_states);

  int num_threads = at::get_num_threads();
  cpu::Workspace ws;
  const size_t off_B =
      use_fp8_w8a16 ? ws.reserve<uint16_t>(num_threads * moe_btmp_elems_per_thread<at::Float8_e4m3fn>(N, K)) : 0;
  const size_t off_ic = ws.reserve<uint16_t>(M * N);
  const size_t off_Aq = use_int8_w8a8 ? ws.reserve<uint8_t>(std::max(M * K, M * N)) : 0;
  const size_t off_As = use_int8_w8a8 ? ws.reserve<float>(M) : 0;
  ws.allocate();

  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "share_experts_kernel_impl", [&] {
    static_assert(sizeof(scalar_t) == sizeof(uint16_t));
    scalar_t* __restrict__ ic = ws.ptr<scalar_t>(off_ic);

    if (use_int8_w8a8) {
      auto w1s = w1_scale.value();
      auto w2s = w2_scale.value();
      TORCH_CHECK(w1s.numel() == 2 * N);
      TORCH_CHECK(w2s.numel() == K);

      shared_expert_int8_kernel_impl<scalar_t>(
          out_hidden_states.data_ptr<scalar_t>(),
          ic,
          ws.ptr<uint8_t>(off_Aq),
          ws.ptr<float>(off_As),
          hidden_states.data_ptr<scalar_t>(),
          packed_w1.data_ptr<int8_t>(),
          packed_w2.data_ptr<int8_t>(),
          w1s.data_ptr<float>(),
          w2s.data_ptr<float>(),
          conditional_data_ptr<scalar_t>(fused_experts_out),
          routed_scaling_factor_value,
          M,
          N,
          K);
    } else if (use_fp8_w8a16) {
      CHECK_MOE_SCALES_FP8(0, 1);
      shared_expert_fp8_kernel_impl<scalar_t>(
          out_hidden_states.data_ptr<scalar_t>(),
          ic,
          ws.ptr<scalar_t>(off_B),
          hidden_states.data_ptr<scalar_t>(),
          packed_w1.data_ptr<at::Float8_e4m3fn>(),
          packed_w2.data_ptr<at::Float8_e4m3fn>(),
          w1s.data_ptr<float>(),
          w2s.data_ptr<float>(),
          block_size_N,
          block_size_K,
          conditional_data_ptr<scalar_t>(fused_experts_out),
          routed_scaling_factor_value,
          M,
          N,
          K);
    } else {
      shared_expert_kernel_impl<scalar_t>(
          out_hidden_states.data_ptr<scalar_t>(),
          ic,
          hidden_states.data_ptr<scalar_t>(),
          packed_w1.data_ptr<scalar_t>(),
          packed_w2.data_ptr<scalar_t>(),
          conditional_data_ptr<scalar_t>(fused_experts_out),
          routed_scaling_factor_value,
          M,
          N,
          K);
    }
  });
  return out_hidden_states;
}
