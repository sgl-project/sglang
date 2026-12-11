#include "common.h"
#include "gemm.h"
#include "moe.h"

template <typename scalar_t>
void fused_experts_int4_w4a8_kernel_impl(
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ ic0,
    scalar_t* __restrict__ ic1,
    scalar_t* __restrict__ ic2,
    uint8_t* __restrict__ A_tmp,
    uint8_t* __restrict__ Aq_tmp,
    float* __restrict__ As_tmp,
    float* __restrict__ C_tmp,
    int8_t* __restrict__ dqB_tmp,
    const scalar_t* __restrict__ input,
    const uint8_t* __restrict__ packed_w1,
    const uint8_t* __restrict__ packed_w2,
    const int8_t* __restrict__ w1z,
    const int8_t* __restrict__ w2z,
    const float* __restrict__ w1s,
    const float* __restrict__ w2s,
    int group_size,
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

  // stage 0: quantize input to uint8, [M, K]
  at::parallel_for(0, M, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      quantize_row_int8<scalar_t>(Aq_tmp + m * K, As_tmp[m], input + m * K, K);
    }
  });
  int64_t _block_k = get_4bit_block_k_size(group_size);
  // stage 1: intermediate_cache0 = hidden_states @ w1
  const int64_t MB = div_up(num_tokens_post_pad, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);

  int64_t block_per_group = group_size / _block_k;
  int64_t Kc = K / _block_k;
  int64_t num_groups = K / group_size;

  const int64_t block_stride = BLOCK_N * (_block_k / 2 + sizeof(int32_t));
  const int64_t stride_e = 2 * NB * Kc * block_stride;
  const int64_t cache_size_per_thread = std::max(
      int64_t(get_cache_blocks<int8_t>(2 * BLOCK_N * K)) * 2 * BLOCK_N * K,
      int64_t(get_cache_blocks<int8_t>(BLOCK_N * N)) * BLOCK_N * N);
  // weight + compensation shape = [E, Nc, Kc, block_n * _block_k / 2 + block_n*sizeof(int32_t)]
  // scales/qzeros shape = [E, Nc, G, block_n]

  // The two output halves are kept separate for the gated activation.
  parallel_2d(MB, NB, [&](int64_t mb0, int64_t mb_end, int64_t nb0, int64_t nb_end) {
    // get local pointers
    int tid = get_thread_num();
    int8_t* thread_weight_cache = dqB_tmp + tid * cache_size_per_thread;
    alignas(64) float As[BLOCK_M];
    uint8_t* __restrict__ A = A_tmp + tid * BLOCK_M * K;
    float* __restrict__ C0 = C_tmp + tid * 2 * BLOCK_M * BLOCK_N;
    float* __restrict__ C1 = C0 + BLOCK_M * BLOCK_N;
    bool is_brgemm_used = false;
    loop_2d<int8_t>(mb0, mb_end, nb0, nb_end, 2 * BLOCK_N * K, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
      int64_t nb1 = nb + NB;
      int32_t expert_id = expert_ids[mb];
      const uint8_t* __restrict__ B = packed_w1 + expert_id * stride_e;
      // Bz and Bs: [E, K/gs, 2N]
      const int8_t* __restrict__ Bz = w1z + expert_id * num_groups * (2 * N);
      const float* __restrict__ Bs = w1s + expert_id * num_groups * (2 * N);

      int64_t m_size = offsets[mb + 1] - offsets[mb];
      const bool use_brgemm = can_use_brgemm<int8_t>(m_size);
      is_brgemm_used = is_brgemm_used || use_brgemm;
      const bool do_dequant = mb == mb0 || expert_id != expert_ids[mb - 1];
      int8_t* dqB_tmp1 = thread_weight_cache + nb_offset * 2 * K * BLOCK_N;
      int8_t* dqB_tmp2 = dqB_tmp1 + K * BLOCK_N;

      if (nb_offset == 0) {
        // 1.a load A [m_size, K]
        const int32_t* A_ids = sorted_ids + mb * BLOCK_M;
        for (int64_t m = 0; m < m_size; ++m) {
          int32_t index = A_ids[m] / topk;
          copy_stub(A + m * K, Aq_tmp + index * K, K);
          As[m] = As_tmp[index];
        }
      }
      const int64_t offset = offsets[mb];
      fill_stub(C0, 0.f, m_size * BLOCK_N);
      fill_stub(C1, 0.f, m_size * BLOCK_N);
      for (int kci = 0; kci < Kc; ++kci) {
        int32_t* compensation_ptr =
            (int32_t*)(void*)(B + (nb * Kc + kci) * (BLOCK_N * (_block_k / 2 + sizeof(int32_t))) +
                              _block_k * BLOCK_N / 2) /*Bcomp*/;
        tinygemm_kernel<scalar_t>(
            ic0 + offset * 2 * N + nb * BLOCK_N,
            C0,
            A + kci * _block_k,
            As,
            B + (nb * Kc + kci) * (BLOCK_N * (_block_k / 2 + sizeof(int32_t))) /*B*/,
            Bs + nb * BLOCK_N * num_groups + kci / block_per_group * BLOCK_N /*scales_b*/,
            Bz + nb * BLOCK_N * num_groups + kci / block_per_group * BLOCK_N /*qzeros_b*/,
            compensation_ptr,
            dqB_tmp1 + kci * _block_k * BLOCK_N,
            m_size,
            _block_k,
            K,
            BLOCK_N,
            2 * N,
            kci == Kc - 1,
            use_brgemm,
            do_dequant);
      }

      for (int kci = 0; kci < Kc; ++kci) {
        int32_t* compensation_ptr =
            (int32_t*)(void*)(B + (nb1 * Kc + kci) * (BLOCK_N * (_block_k / 2 + sizeof(int32_t))) +
                              _block_k * BLOCK_N / 2) /*Bcomp*/;
        tinygemm_kernel<scalar_t>(
            ic0 + offset * 2 * N + nb1 * BLOCK_N,
            C1,
            A + kci * _block_k,
            As,
            B + (nb1 * Kc + kci) * (BLOCK_N * (_block_k / 2 + sizeof(int32_t))) /*B*/,
            Bs + nb1 * BLOCK_N * num_groups + kci / block_per_group * BLOCK_N /*scales_b*/,
            Bz + nb1 * BLOCK_N * num_groups + kci / block_per_group * BLOCK_N /*qzeros_b*/,
            compensation_ptr,
            dqB_tmp2 + kci * _block_k * BLOCK_N,
            m_size,
            _block_k,
            K,
            BLOCK_N,
            2 * N,
            kci == Kc - 1,
            use_brgemm,
            do_dequant);
      }
    });

    if (is_brgemm_used) {
      at::native::cpublas::brgemm_release();
    }
  });

  // stage 1.5: intermediate_cache1 = activation(gate) * up
  at::parallel_for(0, M * topk, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      if (activation == CPUActMethod::silu_and_mul) {
        silu_and_mul_stub(ic1 + m * N, ic0 + m * 2 * N, ic0 + m * 2 * N + N, N);
      } else {
        gelu_and_mul_stub(ic1 + m * N, ic0 + m * 2 * N, ic0 + m * 2 * N + N, N);
      }
    }
  });

  // stage 1.5: quantize ic1 to uint8, [M * topk, N]
  at::parallel_for(0, M * topk, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      quantize_row_int8<scalar_t>(Aq_tmp + m * N, As_tmp[m], ic1 + m * N, N);
    }
  });
  // stage 2: intermediate_cache2 = intermediate_cache1 @ w2
  //   w2 : [E, K, N] as [E, OC, IC]
  const int64_t OC = K;  // rename K as OC
  const int64_t IC = N;  // rename N as IC
  const int64_t MB2 = MB;
  const int64_t NB2 = div_up(OC, BLOCK_N);
  num_groups = IC / group_size;
  Kc = IC / _block_k;
  const int64_t stride_e2 = NB2 * Kc * block_stride;
  // parallel on [MB2, NB2]
  parallel_2d(MB2, NB2, [&](int64_t mb0, int64_t mb_end, int64_t nb0, int64_t nb_end) {
    int tid = get_thread_num();
    int8_t* thread_weight_cache = dqB_tmp + tid * cache_size_per_thread;
    float* __restrict__ C2 = C_tmp + tid * 2 * BLOCK_M * BLOCK_N;
    bool is_brgemm_used = false;
    loop_2d<int8_t>(mb0, mb_end, nb0, nb_end, BLOCK_N * IC, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
      int64_t m_size = offsets[mb + 1] - offsets[mb];
      int64_t n_size = std::min(OC - nb * BLOCK_N, BLOCK_N);
      const bool use_brgemm = can_use_brgemm<int8_t>(m_size);
      is_brgemm_used = is_brgemm_used || use_brgemm;
      const int32_t* A_ids = sorted_ids + mb * BLOCK_M;

      // B shape [IC, n_size] in vnni format
      int32_t expert_id = expert_ids[mb];
      const bool do_dequant = mb == mb0 || expert_id != expert_ids[mb - 1];
      int8_t* dqB_tmp1 = thread_weight_cache + nb_offset * IC * BLOCK_N;
      const uint8_t* __restrict__ B = packed_w2 + expert_id * stride_e2;

      // Bz and Bs: [E, IC/gs, OC]
      const int8_t* __restrict__ Bz = w2z + expert_id * (num_groups)*OC;
      const float* __restrict__ Bs = w2s + expert_id * (num_groups)*OC;

      // A ptr from ic1 of [M * topk, N] in sorted order
      // so as to avoid copy A to tmp buffer again
      const uint8_t* __restrict__ A = Aq_tmp + offsets[mb] * IC;
      const float* __restrict__ As = As_tmp + offsets[mb];
      fill_stub(C2, 0.f, m_size * BLOCK_N);
      for (int kci = 0; kci < Kc; ++kci) {
        int32_t* compensation_ptr =
            (int32_t*)(void*)(B + (nb * Kc + kci) * (BLOCK_N * (_block_k / 2 + sizeof(int32_t))) +
                              _block_k * BLOCK_N / 2) /*Bcomp*/;
        tinygemm_kernel<scalar_t>(
            nullptr, /*store_out is false*/
            C2,
            A + kci * _block_k,
            As,
            B + (nb * Kc + kci) * (BLOCK_N * (_block_k / 2 + sizeof(int32_t))),
            Bs + nb * BLOCK_N * num_groups + kci / block_per_group * BLOCK_N /*scales_b*/,
            Bz + nb * BLOCK_N * num_groups + kci / block_per_group * BLOCK_N /*zeros_b*/,
            compensation_ptr,
            dqB_tmp1 + kci * _block_k * BLOCK_N,
            m_size,
            _block_k,
            IC,
            BLOCK_N,
            BLOCK_N,
            false,
            use_brgemm,
            do_dequant);
      }

      // 2.b copy from C to ic2 in original order
      //   and also mul topk_weights in float32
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

  // stage 3: out = intermediate_cache2.sum(dim=1)
  //   from [M, topk, K] to [M, K]
  at::parallel_for(0, M, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      sum_stub(output + m * K, ic2 + m * topk * K, topk, K);
    }
  });
}

// W4A16 MoE: no activation quantization and no per-group epilogue. Weights are dequantized to bf16 (scale folded in)
// once per (expert, N block) and a single bf16 brgemm covers the whole K.
void fused_experts_int4_w4a16_kernel_impl(
    at::BFloat16* __restrict__ output,
    at::BFloat16* __restrict__ ic0,
    at::BFloat16* __restrict__ ic1,
    at::BFloat16* __restrict__ ic2,
    at::BFloat16* __restrict__ A_tmp,
    float* __restrict__ C_tmp,
    at::BFloat16* __restrict__ dqB_tmp,
    const at::BFloat16* __restrict__ input,
    const uint8_t* __restrict__ packed_w1,
    const uint8_t* __restrict__ packed_w2,
    const int8_t* __restrict__ w1z,
    const int8_t* __restrict__ w2z,
    const float* __restrict__ w1s,
    const float* __restrict__ w2s,
    int group_size,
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
  using bf16 = at::BFloat16;
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();

  const int64_t _block_k = get_4bit_block_k_size(group_size);
  const int64_t block_per_group = group_size / _block_k;
  const int64_t block_stride = BLOCK_N * (_block_k / 2 + sizeof(int32_t));
  const int64_t cache_elems_per_thread = moe_int4_w4a16_cache_elems(N, K);
  const int64_t MB = div_up(num_tokens_post_pad, BLOCK_M);

  // stage 1: ic0 = input @ w1 -> [gate | up], rows in sorted order
  {
    const int64_t NB = div_up(N, BLOCK_N);
    const int64_t Kc = K / _block_k;
    const int64_t num_groups = K / group_size;
    const int64_t stride_e = 2 * NB * Kc * block_stride;
    parallel_2d(MB, NB, [&](int64_t mb0, int64_t mb_end, int64_t nb0, int64_t nb_end) {
      int tid = get_thread_num();
      bf16* thread_weight_cache = dqB_tmp + tid * cache_elems_per_thread;
      bf16* __restrict__ A = A_tmp + tid * BLOCK_M * K;
      float* __restrict__ C0 = C_tmp + tid * 2 * BLOCK_M * BLOCK_N;
      float* __restrict__ C1 = C0 + BLOCK_M * BLOCK_N;
      bool is_brgemm_used = false;
      loop_2d<bf16>(mb0, mb_end, nb0, nb_end, 2 * BLOCK_N * K, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
        const int64_t nb1 = nb + NB;
        const int32_t expert_id = expert_ids[mb];
        const uint8_t* __restrict__ B = packed_w1 + expert_id * stride_e;
        const int8_t* __restrict__ Bz = w1z + expert_id * num_groups * (2 * N);
        const float* __restrict__ Bs = w1s + expert_id * num_groups * (2 * N);
        const int64_t m_size = offsets[mb + 1] - offsets[mb];
        is_brgemm_used = true;
        const bool do_dequant = mb == mb0 || expert_id != expert_ids[mb - 1];
        bf16* dqB1 = thread_weight_cache + nb_offset * 2 * K * BLOCK_N;
        bf16* dqB2 = dqB1 + K * BLOCK_N;

        if (nb_offset == 0) {
          const int32_t* A_ids = sorted_ids + mb * BLOCK_M;
          for (int64_t m = 0; m < m_size; ++m) {
            copy_stub(A + m * K, input + (A_ids[m] / topk) * K, K);
          }
        }
        if (do_dequant) {
          dequant_int4_nb_to_bf16(
              B + nb * Kc * block_stride,
              Bz + nb * BLOCK_N * num_groups,
              Bs + nb * BLOCK_N * num_groups,
              dqB1,
              Kc,
              _block_k,
              block_per_group);
          dequant_int4_nb_to_bf16(
              B + nb1 * Kc * block_stride,
              Bz + nb1 * BLOCK_N * num_groups,
              Bs + nb1 * BLOCK_N * num_groups,
              dqB2,
              Kc,
              _block_k,
              block_per_group);
        }
        at::native::cpublas::brgemm(m_size, BLOCK_N, K, K, BLOCK_N, BLOCK_N, false, A, dqB1, C0);
        at::native::cpublas::brgemm(m_size, BLOCK_N, K, K, BLOCK_N, BLOCK_N, false, A, dqB2, C1);
        const int64_t offset = offsets[mb];
        for (int64_t m = 0; m < m_size; ++m) {
          copy_stub(ic0 + (offset + m) * 2 * N + nb * BLOCK_N, C0 + m * BLOCK_N, BLOCK_N);
          copy_stub(ic0 + (offset + m) * 2 * N + nb1 * BLOCK_N, C1 + m * BLOCK_N, BLOCK_N);
        }
      });
      if (is_brgemm_used) {
        at::native::cpublas::brgemm_release();
      }
    });
  }

  // stage 1.5: ic1 = activation(gate) * up
  at::parallel_for(0, M * topk, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      if (activation == CPUActMethod::silu_and_mul) {
        silu_and_mul_stub(ic1 + m * N, ic0 + m * 2 * N, ic0 + m * 2 * N + N, N);
      } else {
        gelu_and_mul_stub(ic1 + m * N, ic0 + m * 2 * N, ic0 + m * 2 * N + N, N);
      }
    }
  });

  // stage 2: ic2 = ic1 @ w2, scaled by topk weights, scattered back to the original order
  {
    const int64_t OC = K;
    const int64_t IC = N;
    const int64_t NB2 = div_up(OC, BLOCK_N);
    const int64_t num_groups = IC / group_size;
    const int64_t Kc = IC / _block_k;
    const int64_t stride_e2 = NB2 * Kc * block_stride;
    parallel_2d(MB, NB2, [&](int64_t mb0, int64_t mb_end, int64_t nb0, int64_t nb_end) {
      int tid = get_thread_num();
      bf16* thread_weight_cache = dqB_tmp + tid * cache_elems_per_thread;
      float* __restrict__ C2 = C_tmp + tid * 2 * BLOCK_M * BLOCK_N;
      bool is_brgemm_used = false;
      loop_2d<bf16>(mb0, mb_end, nb0, nb_end, BLOCK_N * IC, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
        const int64_t m_size = offsets[mb + 1] - offsets[mb];
        const int64_t n_size = std::min(OC - nb * BLOCK_N, BLOCK_N);
        is_brgemm_used = true;
        const int32_t* A_ids = sorted_ids + mb * BLOCK_M;
        const int32_t expert_id = expert_ids[mb];
        const bool do_dequant = mb == mb0 || expert_id != expert_ids[mb - 1];
        bf16* dqB = thread_weight_cache + nb_offset * IC * BLOCK_N;
        const uint8_t* __restrict__ B = packed_w2 + expert_id * stride_e2;
        const int8_t* __restrict__ Bz = w2z + expert_id * num_groups * OC;
        const float* __restrict__ Bs = w2s + expert_id * num_groups * OC;
        const bf16* __restrict__ A = ic1 + offsets[mb] * IC;
        if (do_dequant) {
          dequant_int4_nb_to_bf16(
              B + nb * Kc * block_stride,
              Bz + nb * BLOCK_N * num_groups,
              Bs + nb * BLOCK_N * num_groups,
              dqB,
              Kc,
              _block_k,
              block_per_group);
        }
        at::native::cpublas::brgemm(m_size, BLOCK_N, IC, IC, BLOCK_N, BLOCK_N, false, A, dqB, C2);
        for (int64_t m = 0; m < m_size; ++m) {
          const int32_t index = A_ids[m];
          copy_mul_stub(ic2 + index * K + nb * BLOCK_N, C2 + m * BLOCK_N, topk_weights[index], n_size);
        }
      });
      if (is_brgemm_used) {
        at::native::cpublas::brgemm_release();
      }
    });
  }

  // stage 3: out = ic2.sum(dim=1)
  at::parallel_for(0, M, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      sum_stub(output + m * K, ic2 + m * topk * K, topk, K);
    }
  });
}

#define INSTANTIATE_MOE_INT4_W4A8_TEMPLATE(TYPE)           \
  template void fused_experts_int4_w4a8_kernel_impl<TYPE>( \
      TYPE* __restrict__ output,                           \
      TYPE* __restrict__ ic0,                              \
      TYPE* __restrict__ ic1,                              \
      TYPE* __restrict__ ic2,                              \
      uint8_t* __restrict__ A_tmp,                         \
      uint8_t* __restrict__ Aq_tmp,                        \
      float* __restrict__ As_tmp,                          \
      float* __restrict__ C_tmp,                           \
      int8_t* __restrict__ dqB_tmp,                        \
      const TYPE* __restrict__ input,                      \
      const uint8_t* __restrict__ packed_w1,               \
      const uint8_t* __restrict__ packed_w2,               \
      const int8_t* __restrict__ w1z,                      \
      const int8_t* __restrict__ w2z,                      \
      const float* __restrict__ w1s,                       \
      const float* __restrict__ w2s,                       \
      int group_size,                                      \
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
