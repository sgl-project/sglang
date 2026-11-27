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
// TreeSpeculativeSamplingTargetOnly (sgl_kernel/speculative/sampling.cuh) split into three
// kernels with identical outputs: the acceptance walk, per-chunk sums of relu(q - p) over the
// final row on (chunks, requests) CTAs, and a per-request select that runs FlashInfer's
// DeviceSamplingFromProb on the one chunk the single-CTA scan would have stopped in.
#pragma once

#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <flashinfer/sampling.cuh>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>

namespace sglang {
namespace speculative_sampling {

// The same using-directives as the single-CTA kernel, so `max` and `ceil_div` resolve alike.
using namespace flashinfer;
using namespace flashinfer::sampling;
using namespace cub;

// Where the acceptance walk left a request.
struct TreeWalkResult {
  // Element offset of the final row in target_probs / draft_probs.
  uint32_t row_offset;
  // 0 when every draft was accepted: the bonus row has no draft probabilities.
  uint32_t subtract_draft;
  // The predicts slot the final sampled token goes to.
  int64_t bonus_slot;
};

// The acceptance walk of TreeSpeculativeSamplingTargetOnly, one CTA per request. The tree and
// each node's target probability (read in its parent's row, where the walk reads it) are staged
// in shared memory first, so the sequential walk on thread 0 waits on no global load.
template <typename DType, typename IdType, typename IdType2>
__global__ void TreeAcceptWalk(
    IdType* predicts,          // mutable
    IdType* accept_index,      // mutable
    IdType* accept_token_num,  // mutable
    const IdType2* candidates,
    const IdType2* retrive_index,
    const IdType2* retrive_next_token,
    const IdType2* retrive_next_sibling,
    const DType* uniform_samples,
    const DType* target_probs,
    DType* draft_probs,  // mutable
    TreeWalkResult* walk_results,
    uint32_t num_speculative_tokens,
    uint32_t num_draft_tokens,
    uint32_t d,
    DType threshold_single,
    DType threshold_acc) {
  extern __shared__ __align__(alignof(IdType2)) uint8_t smem_walk[];
  const uint32_t bx = blockIdx.x, tx = threadIdx.x;
  const uint32_t n = num_draft_tokens;
  auto* s_next_token = reinterpret_cast<IdType2*>(smem_walk);
  auto* s_next_sibling = s_next_token + n;
  auto* s_retrive_index = s_next_sibling + n;
  auto* s_candidates = s_retrive_index + n;
  auto* s_coins = reinterpret_cast<DType*>(s_candidates + n);
  auto* s_child_probs = s_coins + n;
  auto* s_parents = reinterpret_cast<uint32_t*>(s_child_probs + n);

  const uint32_t base = bx * n;
  for (uint32_t i = tx; i < n; i += blockDim.x) {
    s_next_token[i] = retrive_next_token[base + i];
    s_next_sibling[i] = retrive_next_sibling[base + i];
    s_retrive_index[i] = retrive_index[base + i];
    s_candidates[i] = candidates[base + i];
    s_coins[i] = uniform_samples[base + i];
    s_parents[i] = n;  // n: not a child of any node
  }
  __syncthreads();
  // At most n children per node; the bounds only keep a malformed tree inside the arrays.
  for (uint32_t parent = tx; parent < n; parent += blockDim.x) {
    IdType2 child = s_next_token[parent];
    for (uint32_t k = 0; k < n && child >= 0 && child < n; ++k) {
      s_parents[child] = parent;
      child = s_next_sibling[child];
    }
  }
  __syncthreads();
  // Stages every node some child list reaches, so every node the walk visits; nodes with an
  // out-of-vocabulary candidate are skipped, keeping each staged read in bounds.
  for (uint32_t child = tx; child < n; child += blockDim.x) {
    const uint32_t parent = s_parents[child];
    const IdType2 token = s_candidates[child];
    if (parent < n && token >= 0 && token < d) {
      const uint32_t parent_offset = (base + parent) * d;
      s_child_probs[child] = target_probs[parent_offset + token];
    }
  }
  __syncthreads();
  if (tx != 0) return;

  // From here on, the single-CTA walk statement for statement, on the staged values.
  DType prob_acc = 0.0;
  uint32_t cur_prob_offset = bx * num_draft_tokens * d;
  DType coin = s_coins[0];
  IdType2 last_accept_slot = s_retrive_index[0];
  accept_index[bx * num_speculative_tokens] = last_accept_slot;
  uint32_t num_correct_drafts = 0;
  IdType2 cur_index = 0;

  for (uint32_t j = 1; j < num_speculative_tokens; ++j) {
    cur_index = s_next_token[cur_index];
    while (cur_index != -1) {
      IdType2 draft_index = s_retrive_index[cur_index];
      IdType2 draft_token_id = s_candidates[cur_index];
      DType target_prob_single = s_child_probs[cur_index];
      prob_acc += target_prob_single;

      const bool has_target_mass = target_prob_single > DType(0);
      if (has_target_mass && (coin < prob_acc / threshold_acc || target_prob_single >= threshold_single)) {
        prob_acc = 0.;
        cur_prob_offset = (bx * num_draft_tokens + cur_index) * d;
        coin = s_coins[cur_index];
        predicts[last_accept_slot] = draft_token_id;
        ++num_correct_drafts;
        accept_index[bx * num_speculative_tokens + num_correct_drafts] = draft_index;
        last_accept_slot = draft_index;
        break;
      } else {
        draft_probs[cur_prob_offset + draft_token_id] = target_prob_single;
        cur_index = s_next_sibling[cur_index];
      }
    }
    if (cur_index == -1) break;
  }
  accept_token_num[bx] = num_correct_drafts;
  walk_results[bx] = {cur_prob_offset, num_correct_drafts != num_speculative_tokens - 1, last_accept_slot};
}

// Chunk i of the final row, laid out as in the single-CTA kernel's loops: thread tx holds the
// VEC_SIZE elements from (i * BLOCK_THREADS + tx) * VEC_SIZE, zeros past the row.
template <uint32_t BLOCK_THREADS, uint32_t VEC_SIZE, typename DType>
__device__ __forceinline__ void LoadFinalChunk(
    const DType* target_probs,
    const DType* draft_probs,
    const TreeWalkResult& walk,
    uint32_t i,
    uint32_t d,
    vec_t<DType, VEC_SIZE>& q_vec,
    vec_t<DType, VEC_SIZE>& p_vec) {
  const uint32_t tx = threadIdx.x;
  q_vec.fill(DType(0));
  p_vec.fill(DType(0));
  if ((i * BLOCK_THREADS + tx) * VEC_SIZE < d) {
    q_vec.load(target_probs + walk.row_offset + i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
    if (walk.subtract_draft) {
      p_vec.load(draft_probs + walk.row_offset + i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
    }
  }
}

// Each chunk's sum of relu(q - p), reduced as the single-CTA kernel's first pass reduces it,
// and its largest index with relu(q - p) > 0 (-1 if none), CHUNKS_PER_CTA chunks per CTA.
template <
    uint32_t BLOCK_THREADS,
    BlockReduceAlgorithm REDUCE_ALGORITHM,
    uint32_t VEC_SIZE,
    uint32_t CHUNKS_PER_CTA,
    typename DType>
__global__ void __launch_bounds__(BLOCK_THREADS) TreeFinalChunkSums(
    const DType* target_probs,
    const DType* draft_probs,
    const TreeWalkResult* walk_results,
    DType* chunk_sums,
    int* chunk_last_valid,
    uint32_t d,
    uint32_t num_chunks) {
  __shared__ typename BlockReduce<DType, BLOCK_THREADS, REDUCE_ALGORITHM>::TempStorage reduce_storage;
  __shared__ typename BlockReduce<int, BLOCK_THREADS, REDUCE_ALGORITHM>::TempStorage reduce_int_storage;
  const uint32_t bx = blockIdx.y, tx = threadIdx.x;
  const TreeWalkResult walk = walk_results[bx];
  const uint32_t first_chunk = blockIdx.x * CHUNKS_PER_CTA;

  vec_t<DType, VEC_SIZE> q_vec[CHUNKS_PER_CTA], p_vec[CHUNKS_PER_CTA];
#pragma unroll
  for (uint32_t k = 0; k < CHUNKS_PER_CTA; ++k) {
    LoadFinalChunk<BLOCK_THREADS, VEC_SIZE>(target_probs, draft_probs, walk, first_chunk + k, d, q_vec[k], p_vec[k]);
  }

#pragma unroll
  for (uint32_t k = 0; k < CHUNKS_PER_CTA; ++k) {
    const uint32_t i = first_chunk + k;
    if (i >= num_chunks) break;
    DType relu_q_minus_p[VEC_SIZE];
    int last_valid_index = -1;
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      relu_q_minus_p[j] = max(q_vec[k][j] - p_vec[k][j], DType(0));
      // DeviceSamplingFromProb's `valid`, under the predicate x > 0 the final sample uses.
      if (relu_q_minus_p[j] > 0 && (i * BLOCK_THREADS + tx) * VEC_SIZE + j < d) {
        last_valid_index = (i * BLOCK_THREADS + tx) * VEC_SIZE + j;
      }
    }
    const DType chunk_sum =
        BlockReduce<DType, BLOCK_THREADS, REDUCE_ALGORITHM>(reduce_storage).template Sum<VEC_SIZE>(relu_q_minus_p);
    const int chunk_valid =
        BlockReduce<int, BLOCK_THREADS, REDUCE_ALGORITHM>(reduce_int_storage).Reduce(last_valid_index, MaxReduceOp{});
    if (tx == 0) {
      chunk_sums[bx * num_chunks + i] = chunk_sum;
      chunk_last_valid[bx * num_chunks + i] = chunk_valid;
    }
    __syncthreads();
  }
}

// Where the single-CTA scan stops, and what it carries into that chunk.
template <typename DType>
struct FinalChunk {
  uint32_t index;
  DType aggregate;  // sum of the chunks before it, accumulated in order
  DType u;
  int last_valid_index;  // largest valid index of the chunks before it, or -1
};

// TreeFinalSelect's dynamic shared memory: SamplingTempStorage, the FinalChunk broadcast slot
// (each padded to 16 B), then num_chunks chunk sums and num_chunks last valid indices.
template <
    uint32_t BLOCK_THREADS,
    BlockScanAlgorithm SCAN_ALGORITHM,
    BlockReduceAlgorithm REDUCE_ALGORITHM,
    typename DType>
struct SelectSmemLayout {
  static constexpr size_t kTempStorageBytes =
      (sizeof(SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>) + 15) / 16 * 16;
  static constexpr size_t kHeaderBytes = kTempStorageBytes + (sizeof(FinalChunk<DType>) + 15) / 16 * 16;

  static constexpr size_t bytes(uint32_t num_chunks) {
    return kHeaderBytes + num_chunks * (sizeof(DType) + sizeof(int));
  }
};

// The single-CTA kernel accumulates the total in chunk order and draws u = coin * total; its
// scan then runs in the first chunk with aggregate + chunk_sum > u (the break that follows uses
// the same sum), or reaches the last chunk, whose fallback reduction it also runs.
template <typename DType>
__device__ __forceinline__ FinalChunk<DType>
FindFinalChunk(const DType* s_chunk_sums, const int* s_chunk_last_valid, uint32_t num_chunks, DType coin) {
  DType sum_relu_q_minus_p(0);
  for (uint32_t i = 0; i < num_chunks; ++i) {
    sum_relu_q_minus_p += s_chunk_sums[i];
  }
  const DType u = coin * sum_relu_q_minus_p;
  DType aggregate(0);
  int last_valid_index = -1;
  uint32_t i = 0;
  while (i + 1 < num_chunks && !(aggregate + s_chunk_sums[i] > u)) {
    aggregate += s_chunk_sums[i];
    if (s_chunk_last_valid[i] > last_valid_index) last_valid_index = s_chunk_last_valid[i];
    ++i;
  }
  return {i, aggregate, u, last_valid_index};
}

// One CTA per request: locate the chunk from the chunk sums, then run the single-CTA kernel's
// DeviceSamplingFromProb call on that chunk alone, with the aggregate and fallback candidate
// it would have carried in.
template <
    uint32_t BLOCK_THREADS,
    BlockScanAlgorithm SCAN_ALGORITHM,
    BlockReduceAlgorithm REDUCE_ALGORITHM,
    uint32_t VEC_SIZE,
    bool DETERMINISTIC,
    typename DType,
    typename IdType>
__global__ void __launch_bounds__(BLOCK_THREADS) TreeFinalSelect(
    IdType* predicts,  // mutable
    const TreeWalkResult* walk_results,
    const DType* uniform_samples_for_final_sampling,
    const DType* target_probs,
    const DType* draft_probs,
    const DType* chunk_sums,
    const int* chunk_last_valid,
    uint32_t d,
    uint32_t num_chunks) {
  using TempStorage = SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>;
  using Layout = SelectSmemLayout<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM, DType>;
  extern __shared__ __align__(alignof(TempStorage)) uint8_t smem_select[];
  auto& temp_storage = reinterpret_cast<TempStorage&>(smem_select);
  auto& s_final = *reinterpret_cast<FinalChunk<DType>*>(smem_select + Layout::kTempStorageBytes);
  auto* s_chunk_sums = reinterpret_cast<DType*>(smem_select + Layout::kHeaderBytes);
  auto* s_chunk_last_valid = reinterpret_cast<int*>(s_chunk_sums + num_chunks);

  const uint32_t bx = blockIdx.x, tx = threadIdx.x;
  for (uint32_t i = tx; i < num_chunks; i += BLOCK_THREADS) {
    s_chunk_sums[i] = chunk_sums[bx * num_chunks + i];
    s_chunk_last_valid[i] = chunk_last_valid[bx * num_chunks + i];
  }
  const TreeWalkResult walk = walk_results[bx];
  __syncthreads();
  if (tx == 0) {
    s_final = FindFinalChunk(s_chunk_sums, s_chunk_last_valid, num_chunks, uniform_samples_for_final_sampling[bx]);
    temp_storage.sampled_id = d;
    temp_storage.last_valid_id = -1;
  }
  __syncthreads();
  const FinalChunk<DType> final_chunk = s_final;

  vec_t<DType, VEC_SIZE> q_vec, p_vec, relu_q_minus_p_vec;
  LoadFinalChunk<BLOCK_THREADS, VEC_SIZE>(target_probs, draft_probs, walk, final_chunk.index, d, q_vec, p_vec);
#pragma unroll
  for (uint32_t j = 0; j < VEC_SIZE; ++j) {
    relu_q_minus_p_vec[j] = max(q_vec[j] - p_vec[j], DType(0));
  }
  DType aggregate_relu_q_minus_p = final_chunk.aggregate;
  // Every thread's candidate starts at the earlier chunks' maximum, so the block maximum
  // DeviceSamplingFromProb takes equals the single-CTA one over all chunks so far.
  int last_valid_index = final_chunk.last_valid_index;
  DeviceSamplingFromProb<VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM, DETERMINISTIC>(
      final_chunk.index,
      d,
      [&](DType x) { return x > 0; },
      final_chunk.u,
      relu_q_minus_p_vec,
      aggregate_relu_q_minus_p,
      last_valid_index,
      &temp_storage);
  __syncthreads();

  int sampled_id = temp_storage.sampled_id;
  if (sampled_id == d) {
    if (temp_storage.last_valid_id == -1) {
      sampled_id = d - 1;
    } else {
      sampled_id = temp_storage.last_valid_id;
    }
  }
  if (tx == 0) predicts[walk.bonus_slot] = sampled_id;
}

// The single-CTA kernel's operands, as raw pointers and sizes.
struct TreeSampleOperands {
  int32_t* predicts;
  int32_t* accept_index;
  int32_t* accept_token_num;
  const int64_t* candidates;
  const int64_t* retrive_index;
  const int64_t* retrive_next_token;
  const int64_t* retrive_next_sibling;
  const float* uniform_samples;
  const float* uniform_samples_for_final_sampling;
  const float* target_probs;
  float* draft_probs;
  uint32_t bs;
  uint32_t num_speculative_tokens;
  uint32_t num_draft_tokens;
  uint32_t d;
  float threshold_single;
  float threshold_acc;
};

// [bs] walk results, [bs, num_chunks] chunk sums, [bs, num_chunks] chunk last valid indices.
struct TreeSampleWorkspace {
  TreeWalkResult* walk_results;
  float* chunk_sums;
  int* chunk_last_valid;
};

inline void
LaunchTreeAcceptWalk(const TreeSampleOperands& op, TreeWalkResult* walk_results, DLDevice device, size_t max_smem) {
  using namespace host;
  // One warp per request; it only stages the tree, so its width is not tuned.
  constexpr uint32_t kWalkThreads = 32;
  constexpr auto kernel = TreeAcceptWalk<float, int32_t, int64_t>;
  const size_t smem = op.num_draft_tokens * (4 * sizeof(int64_t) + 2 * sizeof(float) + sizeof(uint32_t));
  CHECK_HOST(smem <= max_smem) << "multi-CTA tree sampling: " << op.num_draft_tokens
                               << " draft tokens exceed shared memory";
  // No static shared memory in this kernel, so the whole opt-in limit is valid as its dynamic limit.
  runtime::set_max_dynamic_smem_per_device<kernel>(device.device_id, max_smem);
  LaunchKernel(op.bs, kWalkThreads, device, smem)(
      kernel,
      op.predicts,
      op.accept_index,
      op.accept_token_num,
      op.candidates,
      op.retrive_index,
      op.retrive_next_token,
      op.retrive_next_sibling,
      op.uniform_samples,
      op.target_probs,
      op.draft_probs,
      walk_results,
      op.num_speculative_tokens,
      op.num_draft_tokens,
      op.d,
      op.threshold_single,
      op.threshold_acc);
}

template <uint32_t VecSize, bool Deterministic, uint32_t ChunksPerCta>
void LaunchTreeFinalSample(
    const TreeSampleOperands& op,
    const TreeSampleWorkspace& ws,
    uint32_t num_chunks,
    DLDevice device,
    size_t max_smem) {
  using namespace host;
  constexpr uint32_t kBlockThreads = 1024;
  constexpr auto chunk_kernel = TreeFinalChunkSums<kBlockThreads, REDUCE_ALGO, VecSize, ChunksPerCta, float>;
  LaunchKernel(dim3(div_ceil(num_chunks, ChunksPerCta), op.bs), kBlockThreads, device)(
      chunk_kernel,
      op.target_probs,
      op.draft_probs,
      ws.walk_results,
      ws.chunk_sums,
      ws.chunk_last_valid,
      op.d,
      num_chunks);

  constexpr auto select_kernel =
      TreeFinalSelect<kBlockThreads, SCAN_ALGO, REDUCE_ALGO, VecSize, Deterministic, float, int32_t>;
  const size_t smem = SelectSmemLayout<kBlockThreads, SCAN_ALGO, REDUCE_ALGO, float>::bytes(num_chunks);
  CHECK_HOST(smem <= max_smem) << "multi-CTA tree sampling: vocabulary " << op.d << " exceeds shared memory";
  // No static shared memory in this kernel, so the whole opt-in limit is valid as its dynamic limit.
  runtime::set_max_dynamic_smem_per_device<select_kernel>(device.device_id, max_smem);
  LaunchKernel(op.bs, kBlockThreads, device, smem)(
      select_kernel,
      op.predicts,
      ws.walk_results,
      op.uniform_samples_for_final_sampling,
      op.target_probs,
      op.draft_probs,
      ws.chunk_sums,
      ws.chunk_last_valid,
      op.d,
      num_chunks);
}

}  // namespace speculative_sampling

/// \brief `tree_speculative_sampling_target_only` with the final sample over many CTAs; the
///        same operands, checks and outputs (predicts, accept_index, accept_token_num and the
///        draft_probs writes), bit for bit.
template <uint32_t VecSize, bool Deterministic, uint32_t ChunksPerCta>
void tree_speculative_sampling_target_only_multi_cta(
    tvm::ffi::TensorView predicts,
    tvm::ffi::TensorView accept_index,
    tvm::ffi::TensorView accept_token_num,
    tvm::ffi::TensorView candidates,
    tvm::ffi::TensorView retrive_index,
    tvm::ffi::TensorView retrive_next_token,
    tvm::ffi::TensorView retrive_next_sibling,
    tvm::ffi::TensorView uniform_samples,
    tvm::ffi::TensorView uniform_samples_for_final_sampling,
    tvm::ffi::TensorView target_probs,
    tvm::ffi::TensorView draft_probs,
    double threshold_single,
    double threshold_acc) {
  using namespace host;
  using speculative_sampling::TreeSampleOperands;
  using speculative_sampling::TreeSampleWorkspace;
  using speculative_sampling::TreeWalkResult;
  static_assert(VecSize == 1 || VecSize == 2 || VecSize == 4);
  static_assert(ChunksPerCta > 0);
  SymbolicSize batch_size{"batch_size"}, draft_tokens{"draft_tokens"}, spec_tokens{"spec_tokens"},
      vocab_size{"vocab_size"};
  SymbolicDevice device;
  TensorMatcher({batch_size, draft_tokens})
      .with_dtype<int64_t>()
      .with_device<kDLCUDA>(device)
      .verify(candidates)
      .verify(retrive_index)
      .verify(retrive_next_token)
      .verify(retrive_next_sibling);
  TensorMatcher({batch_size, spec_tokens}).with_dtype<int32_t>().with_device(device).verify(accept_index);
  TensorMatcher({batch_size}).with_dtype<int32_t>().with_device(device).verify(accept_token_num);
  TensorMatcher({batch_size.unwrap() * draft_tokens.unwrap()})
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(predicts);
  TensorMatcher({batch_size, draft_tokens}).with_dtype<float>().with_device(device).verify(uniform_samples);
  TensorMatcher({batch_size}).with_dtype<float>().with_device(device).verify(uniform_samples_for_final_sampling);
  TensorMatcher({batch_size, draft_tokens, vocab_size})
      .with_dtype<float>()
      .with_device(device)
      .verify(target_probs)
      .verify(draft_probs);
  CHECK_HOST(draft_tokens.unwrap() > 0 && spec_tokens.unwrap() > 0 && vocab_size.unwrap() > 0);
  CHECK_HOST(std::gcd(int64_t{4}, vocab_size.unwrap()) == VecSize);
  CHECK_HOST(threshold_single >= 0 && threshold_single <= 1);
  CHECK_HOST(threshold_acc >= 0 && threshold_acc <= 1);
  if (batch_size.unwrap() == 0) return;

  const TreeSampleOperands op{
      static_cast<int32_t*>(predicts.data_ptr()),
      static_cast<int32_t*>(accept_index.data_ptr()),
      static_cast<int32_t*>(accept_token_num.data_ptr()),
      static_cast<const int64_t*>(candidates.data_ptr()),
      static_cast<const int64_t*>(retrive_index.data_ptr()),
      static_cast<const int64_t*>(retrive_next_token.data_ptr()),
      static_cast<const int64_t*>(retrive_next_sibling.data_ptr()),
      static_cast<const float*>(uniform_samples.data_ptr()),
      static_cast<const float*>(uniform_samples_for_final_sampling.data_ptr()),
      static_cast<const float*>(target_probs.data_ptr()),
      static_cast<float*>(draft_probs.data_ptr()),
      static_cast<uint32_t>(batch_size.unwrap()),
      static_cast<uint32_t>(spec_tokens.unwrap()),
      static_cast<uint32_t>(draft_tokens.unwrap()),
      static_cast<uint32_t>(vocab_size.unwrap()),
      static_cast<float>(threshold_single),
      std::max(static_cast<float>(threshold_acc), 1e-9f),
  };
  const uint32_t num_chunks = div_ceil(op.d, 1024u * VecSize);
  const DLDevice dev = device.unwrap();
  const size_t max_smem = runtime::get_max_smem_per_block(dev.device_id);

  const size_t walk_bytes = div_ceil(op.bs * sizeof(TreeWalkResult), size_t{16}) * 16;
  const size_t sums_bytes = div_ceil(size_t{op.bs} * num_chunks * sizeof(float), size_t{16}) * 16;
  const size_t valid_bytes = size_t{op.bs} * num_chunks * sizeof(int);
  auto workspace = host::ffi::alloc_workspace_tensor(walk_bytes + sums_bytes + valid_bytes, dev);
  auto* bytes = static_cast<uint8_t*>(workspace.data_ptr());
  const TreeSampleWorkspace ws{
      reinterpret_cast<TreeWalkResult*>(bytes),
      reinterpret_cast<float*>(bytes + walk_bytes),
      reinterpret_cast<int*>(bytes + walk_bytes + sums_bytes),
  };

  speculative_sampling::LaunchTreeAcceptWalk(op, ws.walk_results, dev, max_smem);
  speculative_sampling::LaunchTreeFinalSample<VecSize, Deterministic, ChunksPerCta>(op, ws, num_chunks, dev, max_smem);
}

}  // namespace sglang
