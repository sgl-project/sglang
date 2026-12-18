/*
 * Copyright (c) 2025 by SGLang team.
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

#include <cstdint>
#include <cstdio>

namespace sglang {
namespace speculative {

typedef enum { FULL_MASK = 0, QLEN_ONLY = 1, QLEN_ONLY_BITPACKING = 2 } TreeMaskMode;

// parent_list [bs, topk * (depth - 1) + 1)]
// selected_index [bs, draft_token_num - 1]
// verified_seq_len [bs]
// tree_mask [draft_token*(seq_len[0]+draft_token) | draft_token*(seq_len[1]+draft_token) | ..] =
// [sum(verified_seq_len)*draft_token+bs*draft_token*draft_token] positions [bs * draft_token] retrive_index [b,
// draft_token] retrive_next_token [b, draft_token] retrive_next_sibling [b, draft_token]
__global__ void build_tree_efficient(
    int64_t* parent_list,
    int64_t* selected_index,
    int64_t* verified_seq_len,
    bool* tree_mask,
    int64_t* positions,
    int64_t* retrive_index,
    int64_t* retrive_next_token,
    int64_t* retrive_next_sibling,
    int topk,
    int depth,
    int draft_token_num,
    int tree_mask_mode) {
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;

  if (tid >= draft_token_num) {
    return;
  }
  const int sel_stride = draft_token_num - 1;
  // parent_list is [bs, 0] when depth == 1 (there is no non-root parent), so the
  // stride is zero and parent_tb_idx must never be dereferenced.
  const int parent_stride = (depth > 1) ? (topk * (depth - 1) + 1) : 0;
  const int64_t max_valid_sel = (depth > 1) ? (static_cast<int64_t>(parent_stride) * topk) : static_cast<int64_t>(topk);

  // row/column indices of the tree_mask can exceed 2^31 once the mask passes
  // 2 GiB, so memory offsets stay 64-bit while loop counters stay 32-bit.
  const int64_t dtn = draft_token_num;
  const int64_t seq_len = verified_seq_len[bid];
  int64_t token_tree_idx;
  if (tree_mask_mode == FULL_MASK) {
    int64_t prefix_seq_len = 0;
    for (int i = 0; i < bid; ++i) {
      prefix_seq_len += verified_seq_len[i];
    }
    const int64_t seq_tree_idx = dtn * dtn * bid + prefix_seq_len * dtn;
    token_tree_idx = seq_tree_idx + (seq_len + dtn) * tid + seq_len + 1;
  } else {
    token_tree_idx = dtn * dtn * bid + dtn * tid + 1;
  }
  bool* token_tree_mask = tree_mask + token_tree_idx;
  token_tree_mask[-1] = true;
  for (int i = 0; i < sel_stride; ++i) {
    token_tree_mask[i] = false;
  }

  const int64_t req_token_offset = dtn * bid;
  const int64_t* req_selected = selected_index + static_cast<int64_t>(bid) * sel_stride;
  const int64_t* req_parent = parent_list + static_cast<int64_t>(bid) * parent_stride;

  int position = 0;
  if (tid == 0) {
    positions[req_token_offset] = seq_len;

    int64_t* req_retrive_index = retrive_index + req_token_offset;
    int64_t* req_retrive_next_token = retrive_next_token + req_token_offset;
    int64_t* req_retrive_next_sibling = retrive_next_sibling + req_token_offset;
    for (int i = draft_token_num - 1; i > 0; --i) {
      req_retrive_index[i] = req_token_offset + i;
      int64_t sel_val = req_selected[i - 1];
      // A negative selected_index must not truncate toward zero and alias the
      // root (parent_tb_idx == 0); clamp out-of-range values to -1 instead.
      int parent_tb_idx = (sel_val >= 0 && sel_val < max_valid_sel) ? (static_cast<int>(sel_val) / topk) : -1;
      bool found = (parent_tb_idx == 0);
      int parent_position = 0;
      if (parent_tb_idx > 0 && parent_tb_idx < parent_stride) {
        int64_t parent_token_idx = req_parent[parent_tb_idx];
        for (int pp = 0; pp < sel_stride; ++pp) {
          if (req_selected[pp] == parent_token_idx) {
            parent_position = pp + 1;
            found = true;
            break;
          }
        }
      }
      if (!found) {
        printf(
            "WARNING: invalid eagle tree!!! Detected a token with no parent token selected. "
            "Please check if the logprob has nan. The token will be ignored to keep proceeding.\n");
        continue;
      }

      if (req_retrive_next_token[parent_position] == -1) {
        req_retrive_next_token[parent_position] = i;
      } else {
        int64_t origin_next_token = req_retrive_next_token[parent_position];
        req_retrive_next_token[parent_position] = i;
        req_retrive_next_sibling[i] = origin_next_token;
      }
    }
    req_retrive_index[0] = req_token_offset;
  } else {
    // cur_position stays in [0, sel_stride): it starts at tid - 1 and is only
    // ever replaced by a match inside the same range.
    int cur_position = tid - 1;
    // A valid root-ward walk is at most `depth` steps. The bound turns a cyclic
    // or unresolvable parent_list into a warning-free stop instead of a hang.
    while (position < depth) {
      position += 1;
      token_tree_mask[cur_position] = true;
      int64_t sel_val = req_selected[cur_position];
      int parent_tb_idx = (sel_val >= 0 && sel_val < max_valid_sel) ? (static_cast<int>(sel_val) / topk) : -1;
      if (parent_tb_idx <= 0 || parent_tb_idx >= parent_stride) {
        break;
      }

      int64_t token_idx = req_parent[parent_tb_idx];
      int next_position = -1;
      for (int cp = 0; cp < sel_stride; ++cp) {
        if (req_selected[cp] == token_idx) {
          next_position = cp;
          break;
        }
      }
      if (next_position < 0) {
        break;
      }
      cur_position = next_position;
    }
    positions[req_token_offset + tid] = position + seq_len;
  }
}

// parent_list [bs, topk * (depth - 1) + 1)]
// selected_index [bs, draft_token_num - 1]
// verified_seq_len [bs]
// tree_mask: [draft_token*num_bytes_per_item | .. ] = [bs*draft_token*num_bytes_per_item]
// positions [bs * draft_token]
// retrive_index [bs, draft_token]
// retrive_next_token [bs, draft_token]
// retrive_next_sibling [bs, draft_token]
__global__ void build_tree_efficient_partial_packed(
    int64_t* parent_list,
    int64_t* selected_index,
    int64_t* verified_seq_len,
    uint8_t* tree_mask,
    int64_t* positions,
    int64_t* retrive_index,
    int64_t* retrive_next_token,
    int64_t* retrive_next_sibling,
    int topk,
    int depth,
    int draft_token_num,
    size_t num_bytes_per_item) {
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;

  if (tid >= draft_token_num) {
    return;
  }
  const int sel_stride = draft_token_num - 1;
  const int parent_stride = (depth > 1) ? (topk * (depth - 1) + 1) : 0;
  const int64_t max_valid_sel = (depth > 1) ? (static_cast<int64_t>(parent_stride) * topk) : static_cast<int64_t>(topk);

  const int64_t dtn = draft_token_num;
  const int64_t req_token_offset = dtn * bid;
  const int64_t seq_len = verified_seq_len[bid];
  const int64_t token_tree_idx = (req_token_offset + tid) * static_cast<int64_t>(num_bytes_per_item);
  uint8_t* token_tree_mask = tree_mask + token_tree_idx;
  token_tree_mask[0] = 1;  // little endian

  const int64_t* req_selected = selected_index + static_cast<int64_t>(bid) * sel_stride;
  const int64_t* req_parent = parent_list + static_cast<int64_t>(bid) * parent_stride;

  int position = 0;
  if (tid == 0) {
    positions[req_token_offset] = seq_len;

    int64_t* req_retrive_index = retrive_index + req_token_offset;
    int64_t* req_retrive_next_token = retrive_next_token + req_token_offset;
    int64_t* req_retrive_next_sibling = retrive_next_sibling + req_token_offset;
    for (int i = draft_token_num - 1; i > 0; --i) {
      req_retrive_index[i] = req_token_offset + i;
      int64_t sel_val = req_selected[i - 1];
      int parent_tb_idx = (sel_val >= 0 && sel_val < max_valid_sel) ? (static_cast<int>(sel_val) / topk) : -1;
      bool found = (parent_tb_idx == 0);
      int parent_position = 0;
      if (parent_tb_idx > 0 && parent_tb_idx < parent_stride) {
        int64_t parent_token_idx = req_parent[parent_tb_idx];
        for (int pp = 0; pp < sel_stride; ++pp) {
          if (req_selected[pp] == parent_token_idx) {
            parent_position = pp + 1;
            found = true;
            break;
          }
        }
      }
      if (!found) {
        printf(
            "WARNING: invalid eagle tree!!! Detected a token with no parent token selected. "
            "Please check if the logprob has nan. The token will be ignored to keep proceeding.\n");
        continue;
      }

      if (req_retrive_next_token[parent_position] == -1) {
        req_retrive_next_token[parent_position] = i;
      } else {
        int64_t origin_next_token = req_retrive_next_token[parent_position];
        req_retrive_next_token[parent_position] = i;
        req_retrive_next_sibling[i] = origin_next_token;
      }
    }
    req_retrive_index[0] = req_token_offset;
  } else {
    int cur_position = tid - 1;
    while (position < depth) {
      position += 1;
      int byte_idx = (cur_position + 1) / 8;
      int bit_idx = (cur_position + 1) % 8;
      token_tree_mask[byte_idx] |= (1 << bit_idx);
      int64_t sel_val = req_selected[cur_position];
      int parent_tb_idx = (sel_val >= 0 && sel_val < max_valid_sel) ? (static_cast<int>(sel_val) / topk) : -1;
      if (parent_tb_idx <= 0 || parent_tb_idx >= parent_stride) {
        break;
      }

      int64_t token_idx = req_parent[parent_tb_idx];
      int next_position = -1;
      for (int cp = 0; cp < sel_stride; ++cp) {
        if (req_selected[cp] == token_idx) {
          next_position = cp;
          break;
        }
      }
      if (next_position < 0) {
        break;
      }
      cur_position = next_position;
    }
    positions[req_token_offset + tid] = position + seq_len;
  }
}
template <typename IdType, typename IdType2>
__global__ void VerifyTreeGreedy(
    IdType* predicts,
    IdType* accept_index,
    IdType* accept_token_num,  // mutable
    IdType2* candidates,
    IdType2* retrive_index,
    IdType2* retrive_next_token,
    IdType2* retrive_next_sibling,
    IdType2* target_predict,
    uint32_t batch_size,
    uint32_t num_speculative_tokens,
    uint32_t num_draft_tokens) {
  uint32_t bx = blockIdx.x;

  IdType2 last_accepted_retrive_idx = retrive_index[bx * num_draft_tokens];
  accept_index[bx * num_speculative_tokens] = last_accepted_retrive_idx;
  uint32_t num_accepted_tokens = 0;
  IdType2 cur_index = 0;

  for (uint32_t j = 1; j < num_speculative_tokens; ++j) {
    cur_index = retrive_next_token[bx * num_draft_tokens + cur_index];
    while (cur_index != -1) {
      IdType2 draft_index = retrive_index[bx * num_draft_tokens + cur_index];
      IdType2 draft_token_id = candidates[bx * num_draft_tokens + cur_index];
      IdType2 target_token_id = target_predict[last_accepted_retrive_idx];

      if (draft_token_id == target_token_id) {
        // accept token
        predicts[last_accepted_retrive_idx] = target_token_id;
        ++num_accepted_tokens;
        accept_index[bx * num_speculative_tokens + num_accepted_tokens] = draft_index;
        last_accepted_retrive_idx = draft_index;
        break;
      } else {
        cur_index = retrive_next_sibling[bx * num_draft_tokens + cur_index];
      }
    }
    if (cur_index == -1) break;
  }
  accept_token_num[bx] = num_accepted_tokens;
  predicts[last_accepted_retrive_idx] = target_predict[last_accepted_retrive_idx];
}

}  // namespace speculative
}  // namespace sglang
