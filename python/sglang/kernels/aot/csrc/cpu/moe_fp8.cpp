#include "common.h"
#include "gemm.h"
#include "moe.h"

// [NB]: CPU FP8 W8A16 Fused MoE Kernel (AMX-BF16 BRGEMM + AVX-512 tinygemm)
//
//  * Stage 1: parallel_2d(num_ranges, NB) + loop_2d_experts keeps each expert's
//    blocks intact per L2 N-chunk so FP8->BF16 w1 unpacking happens once per
//    expert range while LPT snake-fold balances skewed routing.
//  * Stage 2: on BF16 prefill (M * topk >= 8 * E), reuses B_tmp to pre-unpack
//    active w2 experts once in parallel into a read-only BF16 buffer, avoiding
//    repeated AVX-512 store -> AMX tileload stalls in per-thread scratch.

template <typename scalar_t>
void fused_experts_fp8_kernel_impl(
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ ic1,
    scalar_t* __restrict__ ic2,
    scalar_t* __restrict__ A_tmp,
    scalar_t* __restrict__ B_tmp,
    const scalar_t* __restrict__ input,
    const at::Float8_e4m3fn* __restrict__ packed_w1,
    const at::Float8_e4m3fn* __restrict__ packed_w2,
    const float* __restrict__ w1_bias,
    const float* __restrict__ w2_bias,
    const float* __restrict__ w1s,
    const float* __restrict__ w2s,
    int64_t block_size_N,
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

  TORCH_CHECK(N % BLOCK_N == 0, "fused_experts_fp8_kernel_impl: N must be a multiple of ", BLOCK_N);

  // stage 1: fused intermediate_cache1 = activation(hidden_states @ w1)
  const int64_t MB = div_up(num_tokens_post_pad, BLOCK_M);
  const int64_t NB = N / BLOCK_N;
  // block_size_N == 1 selects the per-channel scale layout: one scale value
  // per output row, constant across all of K (w1s/w2s have a trailing dim of 1).
  const bool per_channel = (block_size_N == 1);
  int64_t scale_size_N = div_up(2 * N, block_size_N);
  int64_t scale_size_K = per_channel ? 1 : div_up(K, block_size_K);
  int64_t blocks_n_per_group = per_channel ? 1 : block_size_N / BLOCK_N;

  const int64_t packed_K = get_row_size<at::Float8_e4m3fn>(K);

  const int64_t stride_e = 2 * N * packed_K;
  const int64_t stride_n = packed_K;

  int64_t avg_M = std::max(int64_t(1), M * topk / E);
  const bool use_brgemm = can_use_brgemm<at::Float8_e4m3fn>(avg_M);

  const int64_t B_tmp_size_per_thread = moe_btmp_elems_per_thread<at::Float8_e4m3fn>(N, K);

  // Group contiguous MB blocks by expert (with hot-expert chunking & LPT snake balancing)
  // so parallel_2d balances compute-bound and bandwidth-bound experts without splitting unpacks.
  const auto exp_ranges = moe_build_expert_ranges(expert_ids, offsets, MB, E);
  const int64_t num_ranges = static_cast<int64_t>(exp_ranges.size());

  AT_DISPATCH_BOOL(per_channel, is_per_channel, [&] {
    constexpr FP8ScaleMode scale_mode = is_per_channel ? FP8ScaleMode::PerChannel : FP8ScaleMode::BlockWise;

    parallel_2d(num_ranges, NB, [&](int64_t ei0, int64_t ei1, int64_t nb0, int64_t nb1) {
      int tid = get_thread_num();
      scalar_t* __restrict__ A = A_tmp + tid * BLOCK_M * K;
      scalar_t* __restrict__ B_thread = B_tmp + tid * B_tmp_size_per_thread;
      alignas(64) float C0[BLOCK_M * BLOCK_N];
      alignas(64) float C1[BLOCK_M * BLOCK_N];

      loop_2d_experts<at::Float8_e4m3fn>(
          ei0,
          ei1,
          nb0,
          nb1,
          2 * BLOCK_N * K,
          exp_ranges,
          [&](int64_t mb, int64_t nb, int64_t nb_offset, bool is_first_mb) {
            const int64_t nb_upper = nb;
            const int64_t nb_lower = nb + NB;
            const int64_t n_size = BLOCK_N;

            int32_t expert_id = expert_ids[mb];
            const at::Float8_e4m3fn* __restrict__ B0 = packed_w1 + expert_id * stride_e + nb_upper * BLOCK_N * stride_n;
            const at::Float8_e4m3fn* __restrict__ B1 = packed_w1 + expert_id * stride_e + nb_lower * BLOCK_N * stride_n;
            const float* __restrict__ Bs0 =
                w1s + expert_id * scale_size_N * scale_size_K +
                (is_per_channel ? nb_upper * BLOCK_N : nb_upper / blocks_n_per_group) * scale_size_K;
            const float* __restrict__ Bs1 =
                w1s + expert_id * scale_size_N * scale_size_K +
                (is_per_channel ? nb_lower * BLOCK_N : nb_lower / blocks_n_per_group) * scale_size_K;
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

            const bool do_unpack = use_brgemm && is_first_mb;
            scalar_t* __restrict__ Btmp0 = B_thread + nb_offset * 2 * BLOCK_N * K;
            scalar_t* __restrict__ Btmp1 = Btmp0 + BLOCK_N * K;

            tinygemm_kernel<scalar_t, float, scale_mode>(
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
            tinygemm_kernel<scalar_t, float, scale_mode>(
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
    const int64_t NB2 = div_up(OC, BLOCK_N);
    scale_size_N = div_up(K, block_size_N);
    scale_size_K = is_per_channel ? 1 : div_up(N, block_size_K);
    const int64_t packed_IC = get_row_size<at::Float8_e4m3fn>(IC);
    const int64_t stride_e2 = OC * packed_IC;
    const int64_t stride_oc = packed_IC;
    const int64_t b2_nc_elems = IC * BLOCK_N;
    const int64_t b2_e_elems = NB2 * b2_nc_elems;

    // On prefill, reuse B_tmp (Stage 1 is complete) to pre-unpack active w2 experts into a
    // read-only BF16 buffer, avoiding repeated store-to-AMX-load stalls in per-thread cache.
    std::vector<int32_t> active_experts;
    std::vector<int32_t> expert_to_b2_slot;
    bool use_preunpack_s2 = false;
    if constexpr (std::is_same_v<scalar_t, at::BFloat16>) {
      if (use_brgemm && moe_b2_unpacked_bytes(CPUQuantMethod::FP8_W8A16, M, N, K, E, topk, at::get_num_threads()) > 0) {
        active_experts.reserve(E);
        expert_to_b2_slot.assign(E, -1);
        for (int64_t mb = 0; mb < MB; ++mb) {
          if (mb == 0 || expert_ids[mb] != expert_ids[mb - 1]) {
            const int32_t eid = expert_ids[mb];
            expert_to_b2_slot[eid] = static_cast<int32_t>(active_experts.size());
            active_experts.push_back(eid);
          }
        }
        use_preunpack_s2 = !active_experts.empty();
      }
      if (use_preunpack_s2) {
        const int64_t num_active = static_cast<int64_t>(active_experts.size());
        at::parallel_for(0, num_active * NB2, 0, [&](int64_t begin, int64_t end) {
          for (int64_t idx = begin; idx < end; ++idx) {
            const int64_t slot = idx / NB2;
            const int64_t nb = idx % NB2;
            const int32_t eid = active_experts[slot];
            const int64_t n_size = std::min(OC - nb * BLOCK_N, BLOCK_N);
            const at::Float8_e4m3fn* __restrict__ B = packed_w2 + eid * stride_e2 + nb * BLOCK_N * stride_oc;
            const float* __restrict__ Bs = w2s + eid * scale_size_N * scale_size_K +
                                           (is_per_channel ? nb * BLOCK_N : nb / blocks_n_per_group) * scale_size_K;
            unpack_fp8_to_bf16<scale_mode>(
                B_tmp + slot * b2_e_elems + nb * b2_nc_elems, B, Bs, n_size, IC, n_size, BLOCK_N);
          }
        });
      }
    }

    // parallel on [MB2, NB2]
    const int64_t MB2 = MB;
    parallel_2d(MB2, NB2, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
      int tid = get_thread_num();
      alignas(64) float C[BLOCK_M * BLOCK_N];

      loop_2d<at::Float8_e4m3fn>(mb0, mb1, nb0, nb1, BLOCK_N * IC, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
        int64_t m_size = offsets[mb + 1] - offsets[mb];
        int64_t n_size = std::min(OC - nb * BLOCK_N, BLOCK_N);

        // A ptr from ic1 of [M * topk, N] in sorted order
        // so as to avoid copy A to tmp buffer again
        const scalar_t* __restrict__ A = ic1 + offsets[mb] * N;
        const int32_t* A_ids = sorted_ids + mb * BLOCK_M;

        // B shape [IC, n_size] in vnni format
        int32_t expert_id = expert_ids[mb];
        const int32_t b2_slot = use_preunpack_s2 ? expert_to_b2_slot[expert_id] : -1;
        const at::Float8_e4m3fn* __restrict__ B = packed_w2 + expert_id * stride_e2 + nb * BLOCK_N * stride_oc;
        const float* __restrict__ Bs = w2s + expert_id * scale_size_N * scale_size_K +
                                       (is_per_channel ? nb * BLOCK_N : nb / blocks_n_per_group) * scale_size_K;
        const float* __restrict__ B_bias = with_bias ? w2_bias + expert_id * OC + nb * BLOCK_N : nullptr;

        const bool do_unpack = (b2_slot < 0) && use_brgemm && (mb == mb0 || expert_id != expert_ids[mb - 1]);
        scalar_t* __restrict__ Btmp_nb =
            b2_slot >= 0
                ? (B_tmp + b2_slot * b2_e_elems + nb * b2_nc_elems)
                : (use_preunpack_s2 ? nullptr : (B_tmp + tid * B_tmp_size_per_thread + nb_offset * BLOCK_N * IC));

        tinygemm_kernel<scalar_t, float, scale_mode>(
            /*   A            */ A,
            /*   B            */ B,
            /*   C            */ C,
            /*   Btmp         */ Btmp_nb,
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
  });

  // stage 3: out = intermediate_cache2.sum(dim=1)
  //   from [M, topk, K] to [M, K]
  at::parallel_for(0, M, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      sum_stub(output + m * K, ic2 + m * topk * K, topk, K);
    }
  });
}

#define INSTANTIATE_MOE_FP8_TEMPLATE(TYPE)             \
  template void fused_experts_fp8_kernel_impl<TYPE>(   \
      TYPE* __restrict__ output,                       \
      TYPE* __restrict__ ic1,                          \
      TYPE* __restrict__ ic2,                          \
      TYPE* __restrict__ A_tmp,                        \
      TYPE* __restrict__ B_tmp,                        \
      const TYPE* __restrict__ input,                  \
      const at::Float8_e4m3fn* __restrict__ packed_w1, \
      const at::Float8_e4m3fn* __restrict__ packed_w2, \
      const float* __restrict__ w1_bias,               \
      const float* __restrict__ w2_bias,               \
      const float* __restrict__ w1s,                   \
      const float* __restrict__ w2s,                   \
      int64_t block_size_N,                            \
      int64_t block_size_K,                            \
      const float* __restrict__ topk_weights,          \
      const int32_t* __restrict__ sorted_ids,          \
      const int32_t* __restrict__ expert_ids,          \
      const int32_t* __restrict__ offsets,             \
      int64_t M,                                       \
      int64_t N,                                       \
      int64_t K,                                       \
      int64_t E,                                       \
      int64_t topk,                                    \
      int64_t num_tokens_post_pad,                     \
      float alpha,                                     \
      float limit,                                     \
      CPUActMethod act_func,                           \
      bool with_bias)

INSTANTIATE_MOE_FP8_TEMPLATE(at::BFloat16);
INSTANTIATE_MOE_FP8_TEMPLATE(at::Half);

template <typename scalar_t>
void shared_expert_fp8_kernel_impl(
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ ic,
    scalar_t* __restrict__ B_tmp,
    const scalar_t* __restrict__ input,
    const at::Float8_e4m3fn* __restrict__ packed_w1,
    const at::Float8_e4m3fn* __restrict__ packed_w2,
    const float* __restrict__ w1s,
    const float* __restrict__ w2s,
    int64_t block_size_N,
    int64_t block_size_K,
    const scalar_t* __restrict__ fused_experts_out,
    float routed_scaling_factor,
    int64_t M,
    int64_t N,
    int64_t K,
    bool has_limit,
    float limit) {
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();

  TORCH_CHECK(N % BLOCK_N == 0, "shared_expert_fp8_kernel_impl: N must be a multiple of ", BLOCK_N);

  // stage 1: fused ic = silu(hidden_states @ w1)
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = N / BLOCK_N;
  int64_t scale_size_K = div_up(K, block_size_K);
  int64_t blocks_n_per_group = block_size_N / BLOCK_N;

  const bool use_brgemm = can_use_brgemm<at::Float8_e4m3fn>(M);
  const bool apply_scaling_factor = fused_experts_out != nullptr;

  const int64_t B_tmp_size_per_thread = moe_btmp_elems_per_thread<at::Float8_e4m3fn>(N, K);

  const int n_scale = use_brgemm ? 2 : 0;
  parallel_2d(MB, NB, 0, n_scale, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
    int tid = get_thread_num();
    scalar_t* __restrict__ B_thread = B_tmp + tid * B_tmp_size_per_thread;
    alignas(64) float C0[BLOCK_M * BLOCK_N];
    alignas(64) float C1[BLOCK_M * BLOCK_N];

    loop_2d<at::Float8_e4m3fn>(mb0, mb1, nb0, nb1, 2 * BLOCK_N * K, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
      const int64_t nb_upper = nb;
      const int64_t nb_lower = nb + NB;
      int64_t m_size = std::min(M - mb * BLOCK_M, BLOCK_M);
      const int64_t n_size = BLOCK_N;

      // do unpacking for the first row
      bool do_unpack = (mb == mb0);

      scalar_t* __restrict__ Btmp0 = B_thread + nb_offset * 2 * BLOCK_N * K;
      scalar_t* __restrict__ Btmp1 = Btmp0 + BLOCK_N * K;

      tinygemm_kernel<scalar_t>(
          /*   A            */ input + mb * BLOCK_M * K,
          /*   B            */ packed_w1 + nb_upper * BLOCK_N * K,
          /*   C            */ C0,
          /*   Btmp         */ Btmp0,
          /*   Ctmp         */ nullptr,
          /*   Bbias        */ nullptr,
          /*   scale        */ w1s + (nb_upper / blocks_n_per_group) * scale_size_K,
          /*   M            */ m_size,
          /*   N            */ n_size,
          /*   K            */ K,
          /*   lda          */ K,
          /*   ldb          */ n_size,
          /*   ldc          */ BLOCK_N,
          /*   brg          */ use_brgemm,
          /*   block_size_K */ block_size_K,
          /*   do_unpack    */ do_unpack);
      tinygemm_kernel<scalar_t>(
          /*   A            */ input + mb * BLOCK_M * K,
          /*   B            */ packed_w1 + nb_lower * BLOCK_N * K,
          /*   C            */ C1,
          /*   Btmp         */ Btmp1,
          /*   Ctmp         */ nullptr,
          /*   Bbias        */ nullptr,
          /*   scale        */ w1s + (nb_lower / blocks_n_per_group) * scale_size_K,
          /*   M            */ m_size,
          /*   N            */ n_size,
          /*   K            */ K,
          /*   lda          */ K,
          /*   ldb          */ n_size,
          /*   ldc          */ BLOCK_N,
          /*   brg          */ use_brgemm,
          /*   block_size_K */ block_size_K,
          /*   do_unpack    */ do_unpack);

      apply_moe_activation_tile(
          ic + mb * BLOCK_M * N,
          C0,
          C1,
          m_size,
          N,
          nb,
          BLOCK_N,
          has_limit ? CPUActMethod::silu_and_mul_clamp : CPUActMethod::silu_and_mul,
          0.f,
          limit);
    });

    if (use_brgemm) {
      at::native::cpublas::brgemm_release();
    }
  });

  // stage 2: output = ic @ w2
  //   w2 : [K, N] as [OC, IC]
  const int64_t OC = K;  // rename K as OC
  const int64_t IC = N;  // rename N as IC
  const int64_t MB2 = MB;
  const int64_t NB2 = div_up(K, BLOCK_N);
  scale_size_K = div_up(N, block_size_K);

  // parallel on [MB2, NB2]
  parallel_2d(MB2, NB2, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
    int tid = get_thread_num();
    alignas(64) float C[BLOCK_M * BLOCK_N];

    loop_2d<at::Float8_e4m3fn>(mb0, mb1, nb0, nb1, BLOCK_N * IC, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
      int64_t m_size = std::min(M - mb * BLOCK_M, BLOCK_M);
      int64_t n_size = std::min(OC - nb * BLOCK_N, BLOCK_N);

      // do unpacking for the first row
      bool do_unpack = (mb == mb0);

      // 2.a gemm: C = A @ B
      tinygemm_kernel<scalar_t>(
          /*   A            */ ic + mb * BLOCK_M * N,
          /*   B            */ packed_w2 + nb * BLOCK_N * N,
          /*   C            */ C,
          /*   Btmp         */ B_tmp + tid * B_tmp_size_per_thread + nb_offset * BLOCK_N * IC,
          /*   Ctmp         */ nullptr,
          /*   Bbias        */ nullptr,
          /*   scale        */ w2s + (nb / blocks_n_per_group) * scale_size_K,
          /*   M            */ m_size,
          /*   N            */ n_size,
          /*   K            */ IC,
          /*   lda          */ IC,
          /*   ldb          */ n_size,
          /*   ldc          */ BLOCK_N,
          /*   brg          */ use_brgemm,
          /*   block_size_K */ block_size_K,
          /*   do_unpack    */ do_unpack);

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

#define INSTANTIATE_SHARED_EXPERT_FP8_TEMPLATE(TYPE)   \
  template void shared_expert_fp8_kernel_impl<TYPE>(   \
      TYPE* __restrict__ output,                       \
      TYPE* __restrict__ ic,                           \
      TYPE* __restrict__ B_tmp,                        \
      const TYPE* __restrict__ input,                  \
      const at::Float8_e4m3fn* __restrict__ packed_w1, \
      const at::Float8_e4m3fn* __restrict__ packed_w2, \
      const float* __restrict__ w1s,                   \
      const float* __restrict__ w2s,                   \
      int64_t block_size_N,                            \
      int64_t block_size_K,                            \
      const TYPE* __restrict__ fused_experts_out,      \
      float routed_scaling_factor,                     \
      int64_t M,                                       \
      int64_t N,                                       \
      int64_t K,                                       \
      bool has_limit,                                  \
      float limit)

INSTANTIATE_SHARED_EXPERT_FP8_TEMPLATE(at::BFloat16);
INSTANTIATE_SHARED_EXPERT_FP8_TEMPLATE(at::Half);
