/*
 * Copyright (c) 2025 by SGLang team.
 * Copyright (c) 2024-2025 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

#pragma once

#include <flashinfer/sampling.cuh>

namespace sglang {
namespace speculative_sampling {

using namespace flashinfer;
using namespace flashinfer::sampling;
using namespace cub;

template <
    uint32_t BLOCK_THREADS,
    BlockScanAlgorithm SCAN_ALGORITHM,
    BlockReduceAlgorithm REDUCE_ALGORITHM,
    uint32_t VEC_SIZE,
    bool DETERMINISTIC,
    typename DType,
    typename IdType,
    typename IdType2>
__global__ void TreeSpeculativeSamplingTargetOnly(
    IdType* predicts,          // mutable
    IdType* accept_index,      // mutable
    IdType* accept_token_num,  // mutable
    IdType2* candidates,
    IdType2* retrive_index,
    IdType2* retrive_next_token,
    IdType2* retrive_next_sibling,
    DType* uniform_samples,
    DType* uniform_samples_for_final_sampling,
    DType* target_probs,
    DType* draft_probs,
    uint32_t batch_size,
    uint32_t num_speculative_tokens,
    uint32_t num_draft_tokens,
    uint32_t d,
    DType threshold_single,
    DType threshold_acc) {
  const uint32_t bx = blockIdx.x, tx = threadIdx.x;

  extern __shared__ __align__(alignof(SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>))
      uint8_t smem_sampling[];
  auto& temp_storage =
      reinterpret_cast<SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>&>(smem_sampling);

  DType prob_acc = 0.0;
  int64_t cur_prob_offset = int64_t(bx) * num_draft_tokens * d;
  DType coin = uniform_samples[bx * num_draft_tokens];
  IdType2 last_accepted_retrive_idx = retrive_index[bx * num_draft_tokens];
  accept_index[bx * num_speculative_tokens] = last_accepted_retrive_idx;
  uint32_t num_accepted_tokens = 0;
  IdType2 cur_index = 0;
  IdType2 reject_first_child = -1;

  for (uint32_t j = 1; j < num_speculative_tokens; ++j) {
    IdType2 first_child = retrive_next_token[bx * num_draft_tokens + cur_index];
    cur_index = first_child;
    while (cur_index != -1) {
      IdType2 draft_index = retrive_index[bx * num_draft_tokens + cur_index];
      IdType2 draft_token_id = candidates[bx * num_draft_tokens + cur_index];
      DType target_prob_single = target_probs[cur_prob_offset + draft_token_id];
      prob_acc += target_prob_single;

      const bool has_target_mass = target_prob_single > DType(0);
      if (has_target_mass && (coin < prob_acc / threshold_acc || target_prob_single >= threshold_single)) {
        // accept token
        prob_acc = 0.;
        cur_prob_offset = (int64_t(bx) * num_draft_tokens + cur_index) * d;
        coin = uniform_samples[bx * num_draft_tokens + cur_index];
        predicts[last_accepted_retrive_idx] = draft_token_id;
        ++num_accepted_tokens;
        accept_index[bx * num_speculative_tokens + num_accepted_tokens] = draft_index;
        last_accepted_retrive_idx = draft_index;
        break;
      } else {
        if (draft_probs != nullptr) {
          draft_probs[cur_prob_offset + draft_token_id] = target_prob_single;
        }
        cur_index = retrive_next_sibling[bx * num_draft_tokens + cur_index];
      }
    }
    if (cur_index == -1) {
      reject_first_child = first_child;
      break;
    }
  }
  accept_token_num[bx] = num_accepted_tokens;
  if (draft_probs == nullptr && num_accepted_tokens != num_speculative_tokens - 1 && reject_first_child != -1) {
    if (tx == 0) {
      for (IdType2 c = reject_first_child; c != -1; c = retrive_next_sibling[bx * num_draft_tokens + c]) {
        target_probs[cur_prob_offset + candidates[bx * num_draft_tokens + c]] = DType(0);
      }
    }
    __syncthreads();
  }

  // we need a different coin for the final sampling
  coin = uniform_samples_for_final_sampling[bx];

  // sample from relu(target_probs - draft_probs)
  DType sum_relu_q_minus_p(0);
  vec_t<DType, VEC_SIZE> q_vec, p_vec;
  DType relu_q_minus_p[VEC_SIZE];
  for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
    q_vec.fill(DType(0));
    p_vec.fill(DType(0));
    if ((i * BLOCK_THREADS + tx) * VEC_SIZE < d) {
      q_vec.load(target_probs + cur_prob_offset + i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
      if (draft_probs != nullptr && num_accepted_tokens != num_speculative_tokens - 1) {
        // there is no draft_probs for the bonus token
        p_vec.load(draft_probs + cur_prob_offset + i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
      }
    }
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      relu_q_minus_p[j] = max(q_vec[j] - p_vec[j], DType(0));
    }
    sum_relu_q_minus_p += BlockReduce<DType, BLOCK_THREADS, REDUCE_ALGORITHM>(temp_storage.block_prim.reduce)
                              .Sum<VEC_SIZE>(relu_q_minus_p);
    __syncthreads();
  }
  if (tx == 0) {
    temp_storage.block_aggregate.value = sum_relu_q_minus_p;
  }

  temp_storage.sampled_id = d;
  temp_storage.last_valid_id = -1;
  __syncthreads();
  sum_relu_q_minus_p = temp_storage.block_aggregate.value;
  __syncthreads();

  // The residual relu(q - p) can be empty: every token the target gives mass to was a
  // rejected draft (so p == q there). That happens when the coin equals the target's
  // renormalized mass (e.g. a one-token nucleus of 1 - 2^-24 and coin == 1 - 2^-24,
  // the largest float32 torch.rand can return): the draft is rejected by the half-open
  // CDF test and nothing is left to sample from, so the fallback below would emit
  // token id d - 1 - a token with zero target probability. Sample from the target
  // distribution itself in that case.
  const bool residual_empty = !(sum_relu_q_minus_p > DType(0));
  DType sampling_mass = sum_relu_q_minus_p;
  if (residual_empty) {
    // sum_relu_q_minus_p was broadcast from block_aggregate, so this branch is uniform
    // across the block and the block-wide reductions inside it are safe. The target
    // mass is only needed on this (rare) path; keeping it here leaves the common
    // nonempty-residual and bonus paths with a single reduction per tile.
    DType sum_q(0);
    DType q_arr[VEC_SIZE];
    for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
      q_vec.fill(DType(0));
      if ((i * BLOCK_THREADS + tx) * VEC_SIZE < d) {
        q_vec.load(target_probs + cur_prob_offset + i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
      }
#pragma unroll
      for (uint32_t j = 0; j < VEC_SIZE; ++j) {
        q_arr[j] = q_vec[j];
      }
      sum_q += BlockReduce<DType, BLOCK_THREADS, REDUCE_ALGORITHM>(temp_storage.block_prim.reduce).Sum<VEC_SIZE>(q_arr);
      __syncthreads();
    }
    if (tx == 0) {
      temp_storage.block_aggregate.value = sum_q;
    }
    __syncthreads();
    sampling_mass = temp_storage.block_aggregate.value;
    // Complete the broadcast before the sampling scan below reuses shared storage.
    __syncthreads();
  }
  DType u = coin * sampling_mass;

  DType aggregate_relu_q_minus_p(0);
#if !defined(USE_MUSA) && !defined(USE_SAIL)
  // Each thread's fallback candidate; FlashInfer reduces it only if the scan selects nothing.
  int last_valid_index = -1;
#endif
  for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
    q_vec.fill(DType(0));
    p_vec.fill(DType(0));
    if ((i * BLOCK_THREADS + tx) * VEC_SIZE < d) {
      q_vec.load(target_probs + cur_prob_offset + i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
      if (draft_probs != nullptr && num_accepted_tokens != num_speculative_tokens - 1) {
        // there is no draft_probs for the bonus token
        p_vec.load(draft_probs + cur_prob_offset + i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
      }
    }

    vec_t<DType, VEC_SIZE> relu_q_minus_p_vec;
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      relu_q_minus_p_vec[j] = residual_empty ? q_vec[j] : max(q_vec[j] - p_vec[j], DType(0));
    }

#if defined(USE_MUSA) || defined(USE_SAIL)
    // The MUSA and SAIL FlashInfer revisions store the fallback index in temp_storage
    // and expose a 7-argument DeviceSamplingFromProb (no last_valid_index out-param).
    DeviceSamplingFromProb<VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM, DETERMINISTIC>(
        i, d, [&](DType x) { return x > 0; }, u, relu_q_minus_p_vec, aggregate_relu_q_minus_p, &temp_storage);
#else
    DeviceSamplingFromProb<VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM, DETERMINISTIC>(
        i,
        d,
        [&](DType x) { return x > 0; },
        u,
        relu_q_minus_p_vec,
        aggregate_relu_q_minus_p,
        last_valid_index,
        &temp_storage);
#endif
    if (aggregate_relu_q_minus_p > u) {
      break;
    }
  }
  __syncthreads();
  // This would happen when u is very close to 1
  // and the sum of probabilities is smaller than u
  // In this case, we use the last valid index as the sampled id
  int sampled_id = temp_storage.sampled_id;
  if (sampled_id == d) {
    if (temp_storage.last_valid_id == -1) {
      sampled_id = d - 1;
    } else {
      sampled_id = temp_storage.last_valid_id;
    }
  }
  // set the first rejected token
  predicts[last_accepted_retrive_idx] = sampled_id;
  // value at not used indices are undefined
}

}  // namespace speculative_sampling
}  // namespace sglang
