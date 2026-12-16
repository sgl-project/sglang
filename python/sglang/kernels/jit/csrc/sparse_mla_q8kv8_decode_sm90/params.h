/* Copyright 2025 SGLang Team. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include "cutlass/bfloat16.h"
#include <cstdint>
#include <cuda_runtime.h>

struct SparseMlaQ8Kv8DecodeParams {
  int batch_size;
  int h_q;
  int topk;
  int extra_topk;
  int num_sm_parts;

  float sm_scale_div_log2;

  // Query: [batch_size, 1, h_q, 512] bfloat16
  const cutlass::bfloat16_t* __restrict__ q;
  int64_t stride_q_b;
  int64_t stride_q_h;

  // Primary (SWA) KVLayout.V4 paged cache:
  // [num_pages, swa_page_size, 1, 584] uint8 with dim-0 byte stride swa_page_stride_bytes.
  const uint8_t* __restrict__ swa_k_cache;
  int64_t swa_page_stride_bytes;
  int swa_page_size;
  int swa_page_shift;  // >= 0 if power of 2, else -1
  int swa_page_mask;
  int64_t swa_max_tokens;
  const int32_t* __restrict__ swa_indices;  // [batch_size, 1, topk]
  int64_t stride_swa_indices_b;
  const int32_t* __restrict__ swa_topk_length;  // [batch_size]

  // Optional extra (c1/c2 compressed) KVLayout.V4 paged cache:
  const uint8_t* __restrict__ extra_k_cache;
  int64_t extra_page_stride_bytes;
  int extra_page_size;
  int extra_page_shift;  // >= 0 if power of 2, else -1
  int extra_page_mask;
  int64_t extra_max_tokens;
  const int32_t* __restrict__ extra_indices;  // [batch_size, 1, extra_topk]
  int64_t stride_extra_indices_b;
  const int32_t* __restrict__ extra_topk_length;  // [batch_size] or nullptr

  // Attention sink: [h_q] float32 (natural-log units) or nullptr
  const float* __restrict__ attn_sink;

  // FlashMLA DecodingSchedMeta: [num_sm_parts, 8] int32 and [batch_size + 1] int32
  const int32_t* __restrict__ tile_scheduler_metadata;
  const int32_t* __restrict__ num_splits;

  // Split-KV scratch buffers:
  float* __restrict__ o_accum;
  float* __restrict__ lse_accum;

  // Final output: [batch_size, 1, h_q, 512] bfloat16 (contiguous)
  cutlass::bfloat16_t* __restrict__ out;

  cudaStream_t stream;
};
