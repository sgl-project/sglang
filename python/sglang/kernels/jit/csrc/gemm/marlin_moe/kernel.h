
#include <sgl_kernel/scalar_type.hpp>

#include "../marlin/marlin.cuh"
#include "../marlin/marlin_dtypes.cuh"

#define MARLIN_KERNEL_PARAMS                                                                                         \
  const int4 *__restrict__ A, const int4 *__restrict__ B, int4 *__restrict__ C, int4 *__restrict__ C_tmp,            \
      const int4 *__restrict__ b_bias_ptr, const int4 *__restrict__ scales_ptr,                                      \
      const uint16_t *__restrict__ scale2_ptr, const int4 *__restrict__ zp_ptr, const int *__restrict__ g_idx,       \
      const int32_t *__restrict__ sorted_token_ids_ptr, const int32_t *__restrict__ expert_ids_ptr,                  \
      const int32_t *__restrict__ num_tokens_past_padded_ptr, const float *__restrict__ topk_weights_ptr, int top_k, \
      bool mul_topk_weights, bool is_ep, int num_groups, int prob_m, int prob_n, int prob_k, int *locks,             \
      bool has_bias, bool use_atomic_add, bool use_fp32_reduce, int max_shared_mem

#ifdef SGL_MARLIN_MOE_HOST_COPY
// Paged experts, fused host copy: the kernel also takes the host tables and the step's plan.
#define MARLIN_PAGED_EXPERT_PARAMS                                                           \
  int64_t B_host_delta, int64_t scales_host_delta, const uint16_t *__restrict__ scale2_host, \
      const int32_t *__restrict__ expert_slot_ptr, int host_ids_start,                       \
      const int32_t *__restrict__ missing_expert_count_ptr
#endif
namespace sglang {

namespace device::marlin_moe {
// Size in int4 words of the tables at the start of shared memory: output row, input row and router weight,
// 4 bytes a route each, padded to 256 bytes. Shared by the kernel's layout and get_kernel_cache_size.
constexpr int route_tables_int4(int moe_block_size) {
  return (3 * (moe_block_size / 4) + 15) / 16 * 16;
}

template <
    typename scalar_t,                   // compute dtype, half or nv_float16
    const host::ScalarTypeId w_type_id,  // weight ScalarType id
    const host::ScalarTypeId s_type_id,  // weight scale ScalarType id
    const int threads,                   // number of threads in a threadblock
    const int thread_m_blocks,           // number of 16x16 blocks in the m
                                         // dimension (batchsize) of the
                                         // threadblock
    const int thread_n_blocks,           // same for n dimension (output)
    const int thread_k_blocks,           // same for k dimension (reduction)
    const bool m_block_size_8,           // whether m_block_size == 8
                                         // only works when thread_m_blocks == 1
    const int stages,                    // number of stages for the async global->shared
                                         // fetch pipeline
    const int group_blocks,              // number of consecutive 16x16 blocks
                                         // with a separate quantization scale
    const bool is_zp_float,              // is zero point of float16 type?
    const bool kIsEP,                    // expert parallelism
    const bool kHasBias,                 // has per-expert bias
    const bool kExpertIdsAreSorted,      // sorted block expert IDs
    const bool kZeroInactiveOutput,      // zero rows in inactive routing blocks
    const bool kHasInactivePrefixCount   // producer-published padded-token/prefix pair
    >
#ifdef SGL_MARLIN_MOE_HOST_COPY
__global__ void Marlin(MARLIN_KERNEL_PARAMS, MARLIN_PAGED_EXPERT_PARAMS);
#else
__global__ void Marlin(MARLIN_KERNEL_PARAMS);
#endif

}  // namespace device::marlin_moe

}  // namespace sglang
