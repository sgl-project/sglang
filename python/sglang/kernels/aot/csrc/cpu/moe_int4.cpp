#include <cstring>
#include <vector>

#include "common.h"
#include "gemm.h"
#include "moe.h"

// [NB]: CPU INT4 W4A8 Fused MoE Kernel (AMX-INT8 BRGEMM + AVX-512 VNNI)
//
//  * Stage 0/1.5: grouped asymmetric uint8 activation quantization (K-block=512),
//    serial on small-M decode when M * K <= kActQuantParallelThreshold.
//  * Stage 1: parallel_2d(num_ranges, NB) + loop_2d_experts keeps each expert's
//    blocks intact per L2 N-chunk so w1 is unpacked once and reused across all
//    blocks (including partial tail blocks m_size in [5..8]).
//  * Stage 2: on prefill (M * topk >= 8 * E), reuses dqB_tmp to pre-unpack
//    active BRGEMM w2 experts into a read-only buffer, avoiding repeated
//    AVX-512 store -> AMX tileload stalls in per-thread scratch.
//  * Epilogue: accum_int4_w4a8_C_tile hoists Bcomp/Bs loads out of M and writes
//    C0/C1/C2 in-place (skipping Ctmp entirely when KB == 1, e.g., Stage 2).

template <typename scalar_t>
void fused_experts_int4_w4a8_kernel_impl(
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ ic1,
    scalar_t* __restrict__ ic2,
    uint8_t* __restrict__ A_tmp,
    uint8_t* __restrict__ Aq_tmp,
    float* __restrict__ As_tmp,
    int32_t* __restrict__ Azp_tmp,
    int8_t* __restrict__ dqB_tmp,
    const scalar_t* __restrict__ input,
    const uint8_t* __restrict__ packed_w1,
    const uint8_t* __restrict__ packed_w2,
    const int8_t* __restrict__ w1z,
    const int8_t* __restrict__ w2z,
    const float* __restrict__ w1s,
    const float* __restrict__ w2s,
    int group_size,
    bool w1_is_sym,
    bool w2_is_sym,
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
    CPUActMethod activation) {
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();
  constexpr int64_t kStackMaxKB = 32;

  TORCH_CHECK(N % BLOCK_N == 0, "fused_experts_int4_w4a8_kernel_impl: N must be a multiple of ", BLOCK_N);

  const int64_t KB1 = int4_w4a8_num_k_blocks(K);

  // stage 0: quantize input to uint8, [M, K]
  // Force serial execution when M * K <= kActQuantParallelThreshold to avoid OpenMP barrier overhead on small-M decode.
  at::parallel_for(0, M, div_up<int64_t>(kActQuantParallelThreshold, K), [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      quantize_row_uint8_asym_grouped<scalar_t>(
          Aq_tmp + m * K, As_tmp + m * KB1, Azp_tmp + m * KB1, input + m * K, K, kInt4W4A8KBlock);
    }
  });

  // stage 1: fused intermediate_cache1 = activation(hidden_states @ w1)
  const int64_t MB = div_up(num_tokens_post_pad, BLOCK_M);
  const int64_t NB = N / BLOCK_N;
  const int64_t G1 = K / group_size;
  const int64_t nc_bytes1 = (K >> 1) * BLOCK_N + KB1 * BLOCK_N * static_cast<int64_t>(sizeof(int32_t));
  const int64_t stride_e1 = 2 * NB * nc_bytes1;
  const int64_t meta_bytes1 = w1_is_sym ? kInt4GroupMetaSymBytes : kInt4GroupMetaAsymBytes;
  const int64_t meta_stride_nc1 = G1 * meta_bytes1;
  const int64_t meta_stride_e1 = 2 * NB * meta_stride_nc1;
  const int64_t scale_stride_nc1 = KB1 * BLOCK_N;
  const int64_t scale_stride_e1 = 2 * NB * scale_stride_nc1;
  const int64_t cache_size_per_thread = moe_btmp_elems_per_thread<int8_t>(N, K);

  // Group contiguous MB blocks by expert (with hot-expert chunking & LPT snake balancing)
  // so parallel_2d balances compute-bound and bandwidth-bound experts without splitting unpacks.
  const auto exp_ranges = moe_build_expert_ranges(expert_ids, offsets, MB, E);
  const int64_t num_ranges = static_cast<int64_t>(exp_ranges.size());

  AT_DISPATCH_BOOL(w1_is_sym, is_sym1, [&] {
    parallel_2d(num_ranges, NB, [&](int64_t ei0, int64_t ei_end, int64_t nb0, int64_t nb_end) {
      int tid = get_thread_num();
      int8_t* thread_weight_cache = dqB_tmp + tid * cache_size_per_thread;
      uint8_t* __restrict__ A = A_tmp + tid * BLOCK_M * K;
      alignas(64) int32_t C32[BLOCK_M * BLOCK_N];
      alignas(64) float C0[BLOCK_M * BLOCK_N];
      alignas(64) float C1[BLOCK_M * BLOCK_N];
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
      bool is_brgemm_used = false;

      loop_2d_experts<int8_t>(
          ei0,
          ei_end,
          nb0,
          nb_end,
          2 * BLOCK_N * K,
          exp_ranges,
          [&](int64_t mb, int64_t nb, int64_t nb_offset, bool is_first_mb) {
            const int64_t nb1 = nb + NB;
            const int32_t expert_id = expert_ids[mb];
            const int64_t m_size = offsets[mb + 1] - offsets[mb];
            // Full blocks (m_size == BLOCK_M) precede any partial tail block, so is_first_mb == false implies unpacked.
            const bool use_brgemm = is_first_mb ? int4_w4a8_moe_use_brgemm(m_size) : can_use_brgemm<int8_t>(m_size);
            is_brgemm_used = is_brgemm_used || use_brgemm;
            const bool do_unpack = use_brgemm && is_first_mb;

            if (nb_offset == 0) {
              const int32_t* A_ids = sorted_ids + mb * BLOCK_M;
              for (int64_t m = 0; m < m_size; ++m) {
                int32_t index = A_ids[m] / topk;
                copy_stub(A + m * K, Aq_tmp + index * K, K);
                std::memcpy(As + m * KB1, As_tmp + index * KB1, KB1 * sizeof(float));
                std::memcpy(Azp + m * KB1, Azp_tmp + index * KB1, KB1 * sizeof(int32_t));
              }
            }

            const uint8_t* __restrict__ B_e = packed_w1 + expert_id * stride_e1;
            const int8_t* __restrict__ Bmeta_e = w1z + expert_id * meta_stride_e1;
            const float* __restrict__ Bs_e = w1s + expert_id * scale_stride_e1;

            int8_t* dqB_tmp1 = thread_weight_cache + nb_offset * 2 * K * BLOCK_N;
            int8_t* dqB_tmp2 = dqB_tmp1 + K * BLOCK_N;

            tinygemm_kernel_int4_w4a8<float, false, is_sym1>(
                A,
                B_e + nb * nc_bytes1,
                C0,
                dqB_tmp1,
                C32,
                As,
                Azp,
                Bs_e + nb * scale_stride_nc1,
                Bmeta_e + nb * meta_stride_nc1,
                nullptr,
                m_size,
                BLOCK_N,
                K,
                group_size,
                K,
                BLOCK_N,
                use_brgemm,
                do_unpack);
            tinygemm_kernel_int4_w4a8<float, false, is_sym1>(
                A,
                B_e + nb1 * nc_bytes1,
                C1,
                dqB_tmp2,
                C32,
                As,
                Azp,
                Bs_e + nb1 * scale_stride_nc1,
                Bmeta_e + nb1 * meta_stride_nc1,
                nullptr,
                m_size,
                BLOCK_N,
                K,
                group_size,
                K,
                BLOCK_N,
                use_brgemm,
                do_unpack);

            apply_moe_activation_tile(ic1 + offsets[mb] * N, C0, C1, m_size, N, nb, BLOCK_N, activation);
          });

      if (is_brgemm_used) {
        at::native::cpublas::brgemm_release();
      }
    });
  });

  const int64_t KB2 = int4_w4a8_num_k_blocks(N);

  // stage 1.5: quantize ic1 to uint8, [M * topk, N]
  at::parallel_for(0, M * topk, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      quantize_row_uint8_asym_grouped<scalar_t>(
          Aq_tmp + m * N, As_tmp + m * KB2, Azp_tmp + m * KB2, ic1 + m * N, N, kInt4W4A8KBlock);
    }
  });

  // stage 2: intermediate_cache2 = intermediate_cache1 @ w2
  const int64_t OC = K;
  const int64_t IC = N;
  const int64_t MB2 = MB;
  const int64_t NB2 = div_up(OC, BLOCK_N);
  const int64_t G2 = IC / group_size;
  const int64_t nc_bytes2 = (IC >> 1) * BLOCK_N + KB2 * BLOCK_N * static_cast<int64_t>(sizeof(int32_t));
  const int64_t stride_e2 = NB2 * nc_bytes2;
  const int64_t meta_bytes2 = w2_is_sym ? kInt4GroupMetaSymBytes : kInt4GroupMetaAsymBytes;
  const int64_t meta_stride_nc2 = G2 * meta_bytes2;
  const int64_t meta_stride_e2 = NB2 * meta_stride_nc2;
  const int64_t scale_stride_nc2 = KB2 * BLOCK_N;
  const int64_t scale_stride_e2 = NB2 * scale_stride_nc2;
  const int64_t b2_nc_elems = IC * BLOCK_N;
  const int64_t b2_e_elems = NB2 * b2_nc_elems;

  // On prefill, reuse dqB_tmp (Stage 1 is complete) to pre-unpack active BRGEMM w2 experts
  // once into a read-only buffer, avoiding repeated store-to-AMX-load stalls in per-thread cache.
  std::vector<int32_t> active_brg_experts;
  std::vector<int32_t> expert_to_b2_slot;
  bool use_preunpack_s2 = false;
  if (moe_b2_unpacked_bytes(CPUQuantMethod::INT4_W4A8, M, N, K, E, topk, at::get_num_threads()) > 0) {
    active_brg_experts.reserve(E);
    expert_to_b2_slot.assign(E, -1);
    for (int64_t mb = 0; mb < MB; ++mb) {
      if (mb == 0 || expert_ids[mb] != expert_ids[mb - 1]) {
        // Full BLOCK_M blocks precede any tail block, so the first block has the expert's maximum m_size.
        if (int4_w4a8_moe_use_brgemm(offsets[mb + 1] - offsets[mb])) {
          const int32_t eid = expert_ids[mb];
          expert_to_b2_slot[eid] = static_cast<int32_t>(active_brg_experts.size());
          active_brg_experts.push_back(eid);
        }
      }
    }
    use_preunpack_s2 = !active_brg_experts.empty();
  }

  AT_DISPATCH_BOOL(w2_is_sym, is_sym2, [&] {
    if (use_preunpack_s2) {
      const int64_t num_active = static_cast<int64_t>(active_brg_experts.size());
      at::parallel_for(0, num_active * NB2, 0, [&](int64_t begin, int64_t end) {
        for (int64_t idx = begin; idx < end; ++idx) {
          const int64_t slot = idx / NB2;
          const int64_t nb = idx % NB2;
          const int32_t eid = active_brg_experts[slot];
          unpack_int4_to_int8<is_sym2>(
              dqB_tmp + slot * b2_e_elems + nb * b2_nc_elems,
              packed_w2 + eid * stride_e2 + nb * nc_bytes2,
              w2z + eid * meta_stride_e2 + nb * meta_stride_nc2,
              IC,
              group_size);
        }
      });
    }

    parallel_2d(MB2, NB2, [&](int64_t mb0, int64_t mb_end, int64_t nb0, int64_t nb_end) {
      int tid = get_thread_num();
      int8_t* thread_weight_cache = dqB_tmp + tid * cache_size_per_thread;
      alignas(64) int32_t C32[BLOCK_M * BLOCK_N];
      alignas(64) float C2[BLOCK_M * BLOCK_N];
      bool is_brgemm_used = false;

      loop_2d<int8_t>(mb0, mb_end, nb0, nb_end, BLOCK_N * IC, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
        const int64_t m_size = offsets[mb + 1] - offsets[mb];
        const int64_t n_size = std::min(OC - nb * BLOCK_N, BLOCK_N);
        const int32_t* A_ids = sorted_ids + mb * BLOCK_M;
        const int32_t expert_id = expert_ids[mb];
        const int32_t b2_slot = use_preunpack_s2 ? expert_to_b2_slot[expert_id] : -1;
        const bool use_brgemm = b2_slot >= 0 ? can_use_brgemm<int8_t>(m_size) : int4_w4a8_moe_use_brgemm(m_size);
        is_brgemm_used = is_brgemm_used || use_brgemm;
        const bool do_unpack = (b2_slot < 0) && use_brgemm && (mb == mb0 || expert_id != expert_ids[mb - 1]);
        int8_t* dqB_tmp1 = b2_slot >= 0
                               ? (dqB_tmp + b2_slot * b2_e_elems + nb * b2_nc_elems)
                               : (use_preunpack_s2 ? nullptr : (thread_weight_cache + nb_offset * IC * BLOCK_N));

        const uint8_t* __restrict__ B_e = packed_w2 + expert_id * stride_e2;
        const int8_t* __restrict__ Bmeta_e = w2z + expert_id * meta_stride_e2;
        const float* __restrict__ Bs_e = w2s + expert_id * scale_stride_e2;

        const uint8_t* __restrict__ A = Aq_tmp + offsets[mb] * IC;
        const float* __restrict__ As = As_tmp + offsets[mb] * KB2;
        const int32_t* __restrict__ Azp = Azp_tmp + offsets[mb] * KB2;

        tinygemm_kernel_int4_w4a8<float, false, is_sym2>(
            A,
            B_e + nb * nc_bytes2,
            C2,
            dqB_tmp1,
            C32,
            As,
            Azp,
            Bs_e + nb * scale_stride_nc2,
            Bmeta_e + nb * meta_stride_nc2,
            nullptr,
            m_size,
            BLOCK_N,
            IC,
            group_size,
            IC,
            BLOCK_N,
            use_brgemm,
            do_unpack);

        for (int64_t m = 0; m < m_size; ++m) {
          int32_t index = A_ids[m];
          float weight = topk_weights[index];
          copy_mul_stub(ic2 + index * K + nb * BLOCK_N, C2 + m * BLOCK_N, weight, n_size);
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

#define INSTANTIATE_MOE_INT4_W4A8_TEMPLATE(TYPE)           \
  template void fused_experts_int4_w4a8_kernel_impl<TYPE>( \
      TYPE* __restrict__ output,                           \
      TYPE* __restrict__ ic1,                              \
      TYPE* __restrict__ ic2,                              \
      uint8_t* __restrict__ A_tmp,                         \
      uint8_t* __restrict__ Aq_tmp,                        \
      float* __restrict__ As_tmp,                          \
      int32_t* __restrict__ Azp_tmp,                       \
      int8_t* __restrict__ dqB_tmp,                        \
      const TYPE* __restrict__ input,                      \
      const uint8_t* __restrict__ packed_w1,               \
      const uint8_t* __restrict__ packed_w2,               \
      const int8_t* __restrict__ w1z,                      \
      const int8_t* __restrict__ w2z,                      \
      const float* __restrict__ w1s,                       \
      const float* __restrict__ w2s,                       \
      int group_size,                                      \
      bool w1_is_sym,                                      \
      bool w2_is_sym,                                      \
      const float* __restrict__ topk_weights,              \
      const int32_t* __restrict__ sorted_ids,              \
      const int32_t* __restrict__ expert_ids,              \
      const int32_t* __restrict__ offsets,                 \
      int64_t M,                                           \
      int64_t N,                                           \
      int64_t K,                                           \
      int64_t E,                                           \
      int64_t topk,                                        \
      int64_t num_tokens_post_pad,                         \
      CPUActMethod activation)

INSTANTIATE_MOE_INT4_W4A8_TEMPLATE(at::BFloat16);
INSTANTIATE_MOE_INT4_W4A8_TEMPLATE(at::Half);
