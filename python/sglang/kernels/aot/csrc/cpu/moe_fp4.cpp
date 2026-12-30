#include "common.h"
#include "gemm.h"
#include "moe.h"

// [NB]: CPU MXFP4 Fused MoE Kernels (W4A16 BF16 & W4A8 INT8)
//
//  * W4A16: unpacks MXFP4 E2M1 + E8M0 scales to BF16/FP16 per-thread B_tmp and
//    runs AMX-BF16 BRGEMM (prefill) or AVX-512 tinygemm (decode).
//  * W4A8_INT8: quantizes activations to grouped asymmetric uint8 (K-block=512);
//    Stage 1 uses parallel_2d(num_ranges, NB) + loop_2d_experts for load-balanced
//    single-unpack per expert, and Stage 2 reuses B_tmp to pre-unpack active
//    BRGEMM w2 experts on prefill to avoid store-to-AMX-load stalls.

template <typename scalar_t>
void fused_experts_fp4_kernel_impl(
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ ic1,
    scalar_t* __restrict__ ic2,
    scalar_t* __restrict__ A_tmp,
    scalar_t* __restrict__ B_tmp,
    const scalar_t* __restrict__ input,
    const uint8_t* __restrict__ packed_w1,
    const uint8_t* __restrict__ packed_w2,
    const float* __restrict__ w1_bias,
    const float* __restrict__ w2_bias,
    const uint8_t* __restrict__ w1s,
    const uint8_t* __restrict__ w2s,
    int64_t block_size_K,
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
    float alpha,
    float limit,
    CPUActMethod act_func,
    bool with_bias) {
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();

  TORCH_CHECK(N % BLOCK_N == 0, "fused_experts_fp4_kernel_impl: N must be a multiple of ", BLOCK_N);

  // stage 1: fused intermediate_cache1 = activation(hidden_states @ w1)
  const int64_t MB = div_up(num_tokens_post_pad, BLOCK_M);
  const int64_t NB = N / BLOCK_N;
  int64_t scale_size_N = 2 * N;
  int64_t scale_size_K = div_up(K, block_size_K);

  const int64_t packed_K = get_row_size<uint8_t>(K);
  const int64_t stride_e = 2 * N * packed_K;
  const int64_t stride_n = packed_K;

  int64_t avg_M = std::max(int64_t(1), M * topk / E);
  const bool use_brgemm = can_use_brgemm<uint8_t>(avg_M);

  const int64_t B_tmp_size_per_thread = moe_btmp_elems_per_thread<uint8_t>(N, K);

  parallel_2d(MB, NB, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
    int tid = get_thread_num();
    scalar_t* __restrict__ A = A_tmp + tid * BLOCK_M * K;
    scalar_t* __restrict__ B_thread = B_tmp + tid * B_tmp_size_per_thread;
    alignas(64) float C0[BLOCK_M * BLOCK_N];
    alignas(64) float C1[BLOCK_M * BLOCK_N];

    loop_2d<uint8_t>(mb0, mb1, nb0, nb1, 2 * BLOCK_N * K, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
      const int64_t nb_upper = nb;
      const int64_t nb_lower = nb + NB;
      const int64_t n_size = BLOCK_N;

      int32_t expert_id = expert_ids[mb];
      const uint8_t* __restrict__ B0 = packed_w1 + expert_id * stride_e + nb_upper * BLOCK_N * stride_n;
      const uint8_t* __restrict__ B1 = packed_w1 + expert_id * stride_e + nb_lower * BLOCK_N * stride_n;
      const uint8_t* __restrict__ Bs0 =
          w1s + expert_id * scale_size_N * scale_size_K + nb_upper * BLOCK_N * scale_size_K;
      const uint8_t* __restrict__ Bs1 =
          w1s + expert_id * scale_size_N * scale_size_K + nb_lower * BLOCK_N * scale_size_K;
      const float* __restrict__ B0_bias = with_bias ? w1_bias + expert_id * 2 * N + nb_upper * BLOCK_N : nullptr;
      const float* __restrict__ B1_bias = with_bias ? w1_bias + expert_id * 2 * N + nb_lower * BLOCK_N : nullptr;

      int64_t m_size = offsets[mb + 1] - offsets[mb];
      if (nb_offset == 0) {
        const int32_t* A_ids = sorted_ids + mb * BLOCK_M;
        for (int64_t m = 0; m < m_size; ++m) {
          int32_t index = A_ids[m] / topk;
          copy_stub(A + m * K, input + index * K, K);
        }
      }

      int32_t pre_expert_id = mb == 0 ? -1 : expert_ids[mb - 1];
      bool do_unpack = (mb == mb0) || (expert_id != pre_expert_id);
      scalar_t* __restrict__ Btmp0 = B_thread + nb_offset * 2 * BLOCK_N * K;
      scalar_t* __restrict__ Btmp1 = Btmp0 + BLOCK_N * K;

      tinygemm_kernel<scalar_t>(
          A,
          B0,
          C0,
          Btmp0,
          nullptr,
          B0_bias,
          Bs0,
          m_size,
          n_size,
          K,
          K,
          n_size,
          BLOCK_N,
          use_brgemm,
          block_size_K,
          do_unpack);
      tinygemm_kernel<scalar_t>(
          A,
          B1,
          C1,
          Btmp1,
          nullptr,
          B1_bias,
          Bs1,
          m_size,
          n_size,
          K,
          K,
          n_size,
          BLOCK_N,
          use_brgemm,
          block_size_K,
          do_unpack);

      apply_moe_activation_tile(ic1 + offsets[mb] * N, C0, C1, m_size, N, nb, BLOCK_N, act_func, alpha, limit);
    });

    if (use_brgemm) {
      at::native::cpublas::brgemm_release();
    }
  });

  // stage 2: intermediate_cache2 = intermediate_cache1 @ w2
  //   w2 : [E, K, N] as [E, OC, IC]
  const int64_t OC = K;  // rename K as OC
  const int64_t IC = N;  // rename N as IC
  const int64_t MB2 = MB;
  const int64_t NB2 = div_up(OC, BLOCK_N);
  scale_size_N = K;
  scale_size_K = div_up(N, block_size_K);
  const int64_t packed_IC = get_row_size<uint8_t>(IC);
  const int64_t stride_e2 = OC * packed_IC;
  const int64_t stride_oc = packed_IC;

  // parallel on [MB2, NB2]
  parallel_2d(MB2, NB2, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
    int tid = get_thread_num();
    alignas(64) float C[BLOCK_M * BLOCK_N];

    loop_2d<uint8_t>(mb0, mb1, nb0, nb1, BLOCK_N * IC, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
      int64_t m_size = offsets[mb + 1] - offsets[mb];
      int64_t n_size = std::min(OC - nb * BLOCK_N, BLOCK_N);

      // A ptr from ic1 of [M * topk, N] in sorted order
      // so as to avoid copy A to tmp buffer again
      const scalar_t* __restrict__ A = ic1 + offsets[mb] * N;
      const int32_t* A_ids = sorted_ids + mb * BLOCK_M;

      // B shape [IC, n_size] in vnni format
      int32_t expert_id = expert_ids[mb];
      const uint8_t* __restrict__ B = packed_w2 + expert_id * stride_e2 + nb * BLOCK_N * stride_oc;
      const uint8_t* __restrict__ Bs = w2s + expert_id * scale_size_N * scale_size_K + nb * BLOCK_N * scale_size_K;
      const float* __restrict__ B_bias = with_bias ? w2_bias + expert_id * OC + nb * BLOCK_N : nullptr;

      // do unpacking for the first row or a new expert
      int32_t pre_expert_id = mb == 0 ? -1 : expert_ids[mb - 1];
      bool do_unpack = (mb == mb0) || (expert_id != pre_expert_id);

      tinygemm_kernel<scalar_t>(
          /*   A            */ A,
          /*   B            */ B,
          /*   C            */ C,
          /*   Btmp         */ B_tmp + tid * B_tmp_size_per_thread + nb_offset * BLOCK_N * IC,
          /*   Ctmp         */ nullptr,
          /*   Bbias        */ B_bias,
          /*   scale        */ Bs,
          /*   M            */ m_size,
          /*   N            */ n_size,
          /*   K            */ IC,
          /*   lda          */ IC,
          /*   ldb          */ n_size,
          /*   ldc          */ BLOCK_N,
          /*   brg          */ use_brgemm,
          /*   block_size_K */ block_size_K,
          /*   do_unpack    */ do_unpack);

      // 2.b copy from C to ic2 in original order
      //   and also mul topk_weights in float32
      for (int64_t m = 0; m < m_size; ++m) {
        int32_t index = A_ids[m];
        float weight = topk_weights[index];
        copy_mul_stub(ic2 + index * K + nb * BLOCK_N, C + m * BLOCK_N, weight, n_size);
      }
    });

    if (use_brgemm) {
      at::native::cpublas::brgemm_release();
    }
  });

  // stage 3: out = intermediate_cache2.sum(dim=1)
  //   from [M, topk, K] to [M, K]
  at::parallel_for(0, M, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      sum_stub(output + m * K, ic2 + m * topk * K, topk, K);
    }
  });
}

#define INSTANTIATE_MOE_FP4_TEMPLATE(TYPE)           \
  template void fused_experts_fp4_kernel_impl<TYPE>( \
      TYPE* __restrict__ output,                     \
      TYPE* __restrict__ ic1,                        \
      TYPE* __restrict__ ic2,                        \
      TYPE* __restrict__ A_tmp,                      \
      TYPE* __restrict__ B_tmp,                      \
      const TYPE* __restrict__ input,                \
      const uint8_t* __restrict__ packed_w1,         \
      const uint8_t* __restrict__ packed_w2,         \
      const float* __restrict__ w1_bias,             \
      const float* __restrict__ w2_bias,             \
      const uint8_t* __restrict__ w1s,               \
      const uint8_t* __restrict__ w2s,               \
      int64_t block_size_K,                          \
      const float* __restrict__ topk_weights,        \
      const int32_t* __restrict__ sorted_ids,        \
      const int32_t* __restrict__ expert_ids,        \
      const int32_t* __restrict__ offsets,           \
      int64_t M,                                     \
      int64_t N,                                     \
      int64_t K,                                     \
      int64_t E,                                     \
      int64_t topk,                                  \
      int64_t num_tokens_post_pad,                   \
      float alpha,                                   \
      float limit,                                   \
      CPUActMethod act_func,                         \
      bool with_bias)

INSTANTIATE_MOE_FP4_TEMPLATE(at::BFloat16);
INSTANTIATE_MOE_FP4_TEMPLATE(at::Half);

template <typename scalar_t>
void fused_experts_fp4_w4a8_int8_kernel_impl(
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ ic1,
    scalar_t* __restrict__ ic2,
    uint8_t* __restrict__ A_tmp,
    uint8_t* __restrict__ Aq_tmp,
    float* __restrict__ As_tmp,
    int32_t* __restrict__ Azp_tmp,
    int8_t* __restrict__ B_tmp,
    const scalar_t* __restrict__ input,
    const uint8_t* __restrict__ packed_w1,
    const uint8_t* __restrict__ packed_w2,
    const float* __restrict__ w1_bias,
    const float* __restrict__ w2_bias,
    const float* __restrict__ w1s,
    const float* __restrict__ w2s,
    const uint8_t* __restrict__ w1_shifts,
    const uint8_t* __restrict__ w2_shifts,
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
    float alpha,
    float limit,
    CPUActMethod act_func,
    bool with_bias) {
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();
  constexpr int64_t kStackMaxKB = 32;

  TORCH_CHECK(N % BLOCK_N == 0, "fused_experts_fp4_w4a8_int8_kernel_impl: N must be a multiple of ", BLOCK_N);

  const int64_t KB1 = mxfp4_w4a8_num_act_groups(K);

  // stage 0: quantize input to uint8, [M, K]
  // Force serial execution when M * K <= kActQuantParallelThreshold to avoid OpenMP barrier overhead on small-M decode.
  at::parallel_for(0, M, div_up<int64_t>(kActQuantParallelThreshold, K), [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      quantize_row_uint8_asym_grouped<scalar_t>(
          Aq_tmp + m * K, As_tmp + m * KB1, Azp_tmp + m * KB1, input + m * K, K, kMxfp4W4A8ActGroupSize);
    }
  });

  // stage 1: fused intermediate_cache1 = activation(hidden_states @ w1)
  // Parallel over half of 2N (NB = N / BLOCK_N) to fuse activation and eliminate ic0.
  const int64_t MB = div_up(num_tokens_post_pad, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);
  const int64_t G1 = K >> 5;
  const int64_t packed_K = get_row_size(CPUQuantMethod::MXFP4_W4A8_INT8, K);
  const int64_t stride_e1 = 2 * N * packed_K;
  const int64_t stride_n1 = packed_K;
  const int64_t shift_stride_e1 = 2 * N * G1;
  const int64_t B_tmp_size_per_thread = moe_btmp_elems_per_thread<int8_t>(N, K);

  // Group contiguous MB blocks by expert (with hot-expert chunking & LPT snake balancing)
  // so parallel_2d balances compute-bound and bandwidth-bound experts without splitting unpacks.
  const auto exp_ranges = moe_build_expert_ranges(expert_ids, offsets, MB, E);
  const int64_t num_ranges = static_cast<int64_t>(exp_ranges.size());

  AT_DISPATCH_BOOL(with_bias, has_bias, [&] {
    parallel_2d(num_ranges, NB, [&](int64_t ei0, int64_t ei_end, int64_t nb0, int64_t nb1) {
      int tid = get_thread_num();
      uint8_t* __restrict__ A = A_tmp + tid * BLOCK_M * K;
      int8_t* __restrict__ B_thread = B_tmp + tid * B_tmp_size_per_thread;
      alignas(64) int32_t C32[BLOCK_M * BLOCK_N];
      alignas(64) float As_stack[BLOCK_M * kStackMaxKB];
      alignas(64) int32_t Azp_stack[BLOCK_M * kStackMaxKB];
      std::vector<float> As_heap;
      std::vector<int32_t> Azp_heap;
      float* As = As_stack;
      int32_t* Azp = Azp_stack;
      if (KB1 > kStackMaxKB) {
        As_heap.resize(BLOCK_M * KB1);
        Azp_heap.resize(BLOCK_M * KB1);
        As = As_heap.data();
        Azp = Azp_heap.data();
      }
      alignas(64) float C0[BLOCK_M * BLOCK_N];
      alignas(64) float C1[BLOCK_M * BLOCK_N];
      bool is_brgemm_used = false;

      loop_2d_experts<int8_t>(
          ei0,
          ei_end,
          nb0,
          nb1,
          2 * BLOCK_N * K,
          exp_ranges,
          [&](int64_t mb, int64_t nb, int64_t nb_offset, bool is_first_mb) {
            int64_t nb_upper = nb;
            int64_t nb_lower = nb + NB;
            int64_t n_size = std::min(N - nb * BLOCK_N, BLOCK_N);
            int32_t expert_id = expert_ids[mb];
            int64_t m_size = offsets[mb + 1] - offsets[mb];
            const bool use_brgemm = can_use_brgemm<int8_t>(m_size);
            is_brgemm_used = is_brgemm_used || use_brgemm;

            if (nb_offset == 0) {
              const int32_t* A_ids = sorted_ids + mb * BLOCK_M;
              for (int64_t m = 0; m < m_size; ++m) {
                int32_t index = A_ids[m] / topk;
                copy_stub(A + m * K, Aq_tmp + index * K, K);
                std::memcpy(As + m * KB1, As_tmp + index * KB1, KB1 * sizeof(float));
                std::memcpy(Azp + m * KB1, Azp_tmp + index * KB1, KB1 * sizeof(int32_t));
              }
            }

            const uint8_t* __restrict__ B0 = packed_w1 + expert_id * stride_e1 + nb_upper * BLOCK_N * stride_n1;
            const uint8_t* __restrict__ B1 = packed_w1 + expert_id * stride_e1 + nb_lower * BLOCK_N * stride_n1;
            const float* __restrict__ Bs0 = w1s + expert_id * 2 * N + nb_upper * BLOCK_N;
            const float* __restrict__ Bs1 = w1s + expert_id * 2 * N + nb_lower * BLOCK_N;
            const uint8_t* __restrict__ Bshift0 = w1_shifts + expert_id * shift_stride_e1 + nb_upper * G1 * BLOCK_N;
            const uint8_t* __restrict__ Bshift1 = w1_shifts + expert_id * shift_stride_e1 + nb_lower * G1 * BLOCK_N;
            const float* __restrict__ B0_bias = has_bias ? w1_bias + expert_id * 2 * N + nb_upper * BLOCK_N : nullptr;
            const float* __restrict__ B1_bias = has_bias ? w1_bias + expert_id * 2 * N + nb_lower * BLOCK_N : nullptr;

            // Non-last blocks of an expert always have m_size == BLOCK_M (> 4), so is_first_mb == false implies
            // unpacked.
            const bool do_unpack = use_brgemm && is_first_mb;

            int8_t* Btmp0 = B_thread + nb_offset * 2 * BLOCK_N * K;
            int8_t* Btmp1 = Btmp0 + BLOCK_N * K;

            tinygemm_kernel_mxfp4_w4a8<float, has_bias>(
                A,
                B0,
                C0,
                Btmp0,
                C32,
                As,
                Azp,
                Bs0,
                Bshift0,
                B0_bias,
                m_size,
                n_size,
                K,
                K,
                BLOCK_N,
                use_brgemm,
                do_unpack);
            tinygemm_kernel_mxfp4_w4a8<float, has_bias>(
                A,
                B1,
                C1,
                Btmp1,
                C32,
                As,
                Azp,
                Bs1,
                Bshift1,
                B1_bias,
                m_size,
                n_size,
                K,
                K,
                BLOCK_N,
                use_brgemm,
                do_unpack);

            apply_moe_activation_tile(ic1 + offsets[mb] * N, C0, C1, m_size, N, nb, BLOCK_N, act_func, alpha, limit);
          });

      if (is_brgemm_used) {
        at::native::cpublas::brgemm_release();
      }
    });
  });

  const int64_t KB2 = mxfp4_w4a8_num_act_groups(N);

  // quantize ic1 to uint8, [M * topk, N]
  at::parallel_for(0, M * topk, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      quantize_row_uint8_asym_grouped<scalar_t>(
          Aq_tmp + m * N, As_tmp + m * KB2, Azp_tmp + m * KB2, ic1 + m * N, N, kMxfp4W4A8ActGroupSize);
    }
  });

  // stage 2: intermediate_cache2 = intermediate_cache1 @ w2
  const int64_t OC = K;
  const int64_t IC = N;
  const int64_t MB2 = MB;
  const int64_t NB2 = div_up(OC, BLOCK_N);
  const int64_t G2 = IC >> 5;
  const int64_t packed_IC = get_row_size(CPUQuantMethod::MXFP4_W4A8_INT8, IC);
  const int64_t stride_e2 = OC * packed_IC;
  const int64_t stride_oc = packed_IC;
  const int64_t shift_stride_e2 = OC * G2;
  const int64_t b2_nc_elems = IC * BLOCK_N;
  const int64_t b2_e_elems = NB2 * b2_nc_elems;

  // On prefill, reuse B_tmp (Stage 1 is complete) to pre-unpack active BRGEMM w2 experts
  // once into a read-only buffer, avoiding repeated store-to-AMX-load stalls in per-thread cache.
  std::vector<int32_t> active_brg_experts;
  std::vector<int32_t> expert_to_b2_slot;
  bool use_preunpack_s2 = false;
  if (moe_b2_unpacked_bytes(CPUQuantMethod::MXFP4_W4A8_INT8, M, N, K, E, topk, at::get_num_threads()) > 0) {
    active_brg_experts.reserve(E);
    expert_to_b2_slot.assign(E, -1);
    for (int64_t mb = 0; mb < MB; ++mb) {
      if (mb == 0 || expert_ids[mb] != expert_ids[mb - 1]) {
        if (can_use_brgemm<int8_t>(offsets[mb + 1] - offsets[mb])) {
          const int32_t eid = expert_ids[mb];
          expert_to_b2_slot[eid] = static_cast<int32_t>(active_brg_experts.size());
          active_brg_experts.push_back(eid);
        }
      }
    }
    use_preunpack_s2 = !active_brg_experts.empty();
  }

  AT_DISPATCH_BOOL(with_bias, has_bias, [&] {
    if (use_preunpack_s2) {
      const int64_t num_active = static_cast<int64_t>(active_brg_experts.size());
      at::parallel_for(0, num_active * NB2, 0, [&](int64_t begin, int64_t end) {
        for (int64_t idx = begin; idx < end; ++idx) {
          const int64_t slot = idx / NB2;
          const int64_t nb = idx % NB2;
          const int32_t eid = active_brg_experts[slot];
          unpack_mxfp4_to_int8(
              B_tmp + slot * b2_e_elems + nb * b2_nc_elems,
              packed_w2 + eid * stride_e2 + nb * BLOCK_N * stride_oc,
              w2_shifts + eid * shift_stride_e2 + nb * G2 * BLOCK_N,
              IC);
        }
      });
    }

    parallel_2d(MB2, NB2, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
      int tid = get_thread_num();
      int8_t* __restrict__ B_thread = B_tmp + tid * B_tmp_size_per_thread;
      alignas(64) int32_t C32[BLOCK_M * BLOCK_N];
      alignas(64) float C[BLOCK_M * BLOCK_N];
      bool is_brgemm_used = false;

      loop_2d<int8_t>(mb0, mb1, nb0, nb1, BLOCK_N * IC, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
        int64_t m_size = offsets[mb + 1] - offsets[mb];
        int64_t n_size = std::min(OC - nb * BLOCK_N, BLOCK_N);
        const bool use_brgemm = can_use_brgemm<int8_t>(m_size);
        is_brgemm_used = is_brgemm_used || use_brgemm;

        const uint8_t* __restrict__ A = Aq_tmp + offsets[mb] * IC;
        const float* __restrict__ As = As_tmp + offsets[mb] * KB2;
        const int32_t* __restrict__ Azp = Azp_tmp + offsets[mb] * KB2;
        const int32_t* A_ids = sorted_ids + mb * BLOCK_M;

        int32_t expert_id = expert_ids[mb];
        const int32_t b2_slot = use_preunpack_s2 ? expert_to_b2_slot[expert_id] : -1;
        const uint8_t* __restrict__ B = packed_w2 + expert_id * stride_e2 + nb * BLOCK_N * stride_oc;
        const float* __restrict__ Bs = w2s + expert_id * OC + nb * BLOCK_N;
        const uint8_t* __restrict__ Bshift = w2_shifts + expert_id * shift_stride_e2 + nb * G2 * BLOCK_N;
        const float* __restrict__ B_bias = has_bias ? w2_bias + expert_id * OC + nb * BLOCK_N : nullptr;

        const bool do_unpack = (b2_slot < 0) && use_brgemm && (mb == mb0 || expert_id != expert_ids[mb - 1]);
        int8_t* Btmp_nb = b2_slot >= 0 ? (B_tmp + b2_slot * b2_e_elems + nb * b2_nc_elems)
                                       : (use_preunpack_s2 ? nullptr : (B_thread + nb_offset * BLOCK_N * IC));

        tinygemm_kernel_mxfp4_w4a8<float, has_bias>(
            A, B, C, Btmp_nb, C32, As, Azp, Bs, Bshift, B_bias, m_size, n_size, IC, IC, BLOCK_N, use_brgemm, do_unpack);

        for (int64_t m = 0; m < m_size; ++m) {
          int32_t index = A_ids[m];
          float weight = topk_weights[index];
          copy_mul_stub(ic2 + index * K + nb * BLOCK_N, C + m * BLOCK_N, weight, n_size);
        }
      });

      if (is_brgemm_used) {
        at::native::cpublas::brgemm_release();
      }
    });
  });

  // stage 3: out = intermediate_cache2.sum(dim=1)
  at::parallel_for(0, M, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      sum_stub(output + m * K, ic2 + m * topk * K, topk, K);
    }
  });
}

#define INSTANTIATE_MOE_FP4_W4A8_INT8_TEMPLATE(TYPE)           \
  template void fused_experts_fp4_w4a8_int8_kernel_impl<TYPE>( \
      TYPE* __restrict__ output,                               \
      TYPE* __restrict__ ic1,                                  \
      TYPE* __restrict__ ic2,                                  \
      uint8_t* __restrict__ A_tmp,                             \
      uint8_t* __restrict__ Aq_tmp,                            \
      float* __restrict__ As_tmp,                              \
      int32_t* __restrict__ Azp_tmp,                           \
      int8_t* __restrict__ B_tmp,                              \
      const TYPE* __restrict__ input,                          \
      const uint8_t* __restrict__ packed_w1,                   \
      const uint8_t* __restrict__ packed_w2,                   \
      const float* __restrict__ w1_bias,                       \
      const float* __restrict__ w2_bias,                       \
      const float* __restrict__ w1s,                           \
      const float* __restrict__ w2s,                           \
      const uint8_t* __restrict__ w1_shifts,                   \
      const uint8_t* __restrict__ w2_shifts,                   \
      const float* __restrict__ topk_weights,                  \
      const int32_t* __restrict__ sorted_ids,                  \
      const int32_t* __restrict__ expert_ids,                  \
      const int32_t* __restrict__ offsets,                     \
      int64_t M,                                               \
      int64_t N,                                               \
      int64_t K,                                               \
      int64_t E,                                               \
      int64_t topk,                                            \
      int64_t num_tokens_post_pad,                             \
      float alpha,                                             \
      float limit,                                             \
      CPUActMethod act_func,                                   \
      bool with_bias)

INSTANTIATE_MOE_FP4_W4A8_INT8_TEMPLATE(at::BFloat16);
INSTANTIATE_MOE_FP4_W4A8_INT8_TEMPLATE(at::Half);
