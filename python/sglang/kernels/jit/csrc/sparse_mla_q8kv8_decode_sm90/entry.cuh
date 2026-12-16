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

// JIT dispatch entry for SM90 Q8KV8 Paged Sparse Decode MLA (KVLayout.V4).
#pragma once

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "kernel.cuh"
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace sglang {

static inline void _compute_pow2_shift_mask(int val, int& shift, int& mask) {
  if (val > 0 && (val & (val - 1)) == 0) {
    shift = __builtin_ctz(static_cast<unsigned int>(val));
    mask = val - 1;
  } else {
    shift = -1;
    mask = 0;
  }
}

static inline SparseMlaQ8Kv8DecodeParams _make_decode_params(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView swa_k_cache,
    tvm::ffi::TensorView swa_indices,
    tvm::ffi::TensorView swa_topk_length,
    tvm::ffi::TensorView attn_sink,
    tvm::ffi::TensorView tile_scheduler_metadata,
    tvm::ffi::TensorView num_splits,
    tvm::ffi::TensorView o_accum,
    tvm::ffi::TensorView lse_accum,
    tvm::ffi::TensorView out,
    int64_t batch_size,
    int64_t h_q,
    int64_t stride_q_b,
    int64_t stride_q_h,
    int64_t swa_page_stride_bytes,
    int64_t swa_page_size,
    int64_t swa_max_tokens,
    int64_t topk,
    int64_t stride_swa_indices_b,
    int64_t num_sm_parts,
    double sm_scale,
    int64_t has_attn_sink,
    int64_t cuda_stream) {
  SparseMlaQ8Kv8DecodeParams params{};
  params.batch_size = static_cast<int>(batch_size);
  params.h_q = static_cast<int>(h_q);
  params.topk = static_cast<int>(topk);
  params.extra_topk = 0;
  params.num_sm_parts = static_cast<int>(num_sm_parts);
  params.sm_scale_div_log2 = static_cast<float>(sm_scale) * static_cast<float>(M_LOG2E);

  params.q = reinterpret_cast<const cutlass::bfloat16_t*>(q.data_ptr());
  params.stride_q_b = stride_q_b;
  params.stride_q_h = stride_q_h;

  params.swa_k_cache = reinterpret_cast<const uint8_t*>(swa_k_cache.data_ptr());
  params.swa_page_stride_bytes = swa_page_stride_bytes;
  params.swa_page_size = static_cast<int>(swa_page_size);
  _compute_pow2_shift_mask(params.swa_page_size, params.swa_page_shift, params.swa_page_mask);
  params.swa_max_tokens = swa_max_tokens;
  params.swa_indices = static_cast<const int32_t*>(swa_indices.data_ptr());
  params.stride_swa_indices_b = stride_swa_indices_b;
  params.swa_topk_length = static_cast<const int32_t*>(swa_topk_length.data_ptr());

  params.extra_k_cache = nullptr;
  params.extra_page_stride_bytes = 0;
  params.extra_page_size = 0;
  params.extra_page_shift = -1;
  params.extra_page_mask = 0;
  params.extra_max_tokens = 0;
  params.extra_indices = nullptr;
  params.stride_extra_indices_b = 0;
  params.extra_topk_length = nullptr;

  params.attn_sink = has_attn_sink ? static_cast<const float*>(attn_sink.data_ptr()) : nullptr;

  params.tile_scheduler_metadata = static_cast<const int32_t*>(tile_scheduler_metadata.data_ptr());
  params.num_splits = static_cast<const int32_t*>(num_splits.data_ptr());
  params.o_accum = static_cast<float*>(o_accum.data_ptr());
  params.lse_accum = static_cast<float*>(lse_accum.data_ptr());
  params.out = reinterpret_cast<cutlass::bfloat16_t*>(out.data_ptr());

  DLDevice dev = q.device();
  cudaSetDevice(dev.device_id);
  params.stream = reinterpret_cast<cudaStream_t>(cuda_stream);
  return params;
}

void sparse_decode_q8kv8_dispatch_swa(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView swa_k_cache,
    tvm::ffi::TensorView swa_indices,
    tvm::ffi::TensorView swa_topk_length,
    tvm::ffi::TensorView attn_sink,
    tvm::ffi::TensorView tile_scheduler_metadata,
    tvm::ffi::TensorView num_splits,
    tvm::ffi::TensorView o_accum,
    tvm::ffi::TensorView lse_accum,
    tvm::ffi::TensorView out,
    int64_t batch_size,
    int64_t h_q,
    int64_t stride_q_b,
    int64_t stride_q_h,
    int64_t swa_page_stride_bytes,
    int64_t swa_page_size,
    int64_t swa_max_tokens,
    int64_t topk,
    int64_t stride_swa_indices_b,
    int64_t num_sm_parts,
    double sm_scale,
    int64_t has_attn_sink,
    int64_t cuda_stream) {
  auto params = _make_decode_params(
      q,
      swa_k_cache,
      swa_indices,
      swa_topk_length,
      attn_sink,
      tile_scheduler_metadata,
      num_splits,
      o_accum,
      lse_accum,
      out,
      batch_size,
      h_q,
      stride_q_b,
      stride_q_h,
      swa_page_stride_bytes,
      swa_page_size,
      swa_max_tokens,
      topk,
      stride_swa_indices_b,
      num_sm_parts,
      sm_scale,
      has_attn_sink,
      cuda_stream);
  if (has_attn_sink) {
    sm90::decode_q8kv8::run_sparse_mla_q8kv8_decode_kernel<false, true>(params);
  } else {
    sm90::decode_q8kv8::run_sparse_mla_q8kv8_decode_kernel<false, false>(params);
  }
}

void sparse_decode_q8kv8_dispatch_dual(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView swa_k_cache,
    tvm::ffi::TensorView swa_indices,
    tvm::ffi::TensorView swa_topk_length,
    tvm::ffi::TensorView extra_k_cache,
    tvm::ffi::TensorView extra_indices,
    tvm::ffi::TensorView extra_topk_length,
    tvm::ffi::TensorView attn_sink,
    tvm::ffi::TensorView tile_scheduler_metadata,
    tvm::ffi::TensorView num_splits,
    tvm::ffi::TensorView o_accum,
    tvm::ffi::TensorView lse_accum,
    tvm::ffi::TensorView out,
    int64_t batch_size,
    int64_t h_q,
    int64_t stride_q_b,
    int64_t stride_q_h,
    int64_t swa_page_stride_bytes,
    int64_t swa_page_size,
    int64_t swa_max_tokens,
    int64_t topk,
    int64_t stride_swa_indices_b,
    int64_t extra_page_stride_bytes,
    int64_t extra_page_size,
    int64_t extra_max_tokens,
    int64_t extra_topk,
    int64_t stride_extra_indices_b,
    int64_t has_extra_len,
    int64_t num_sm_parts,
    double sm_scale,
    int64_t has_attn_sink,
    int64_t cuda_stream) {
  auto params = _make_decode_params(
      q,
      swa_k_cache,
      swa_indices,
      swa_topk_length,
      attn_sink,
      tile_scheduler_metadata,
      num_splits,
      o_accum,
      lse_accum,
      out,
      batch_size,
      h_q,
      stride_q_b,
      stride_q_h,
      swa_page_stride_bytes,
      swa_page_size,
      swa_max_tokens,
      topk,
      stride_swa_indices_b,
      num_sm_parts,
      sm_scale,
      has_attn_sink,
      cuda_stream);
  params.extra_k_cache = reinterpret_cast<const uint8_t*>(extra_k_cache.data_ptr());
  params.extra_page_stride_bytes = extra_page_stride_bytes;
  params.extra_page_size = static_cast<int>(extra_page_size);
  _compute_pow2_shift_mask(params.extra_page_size, params.extra_page_shift, params.extra_page_mask);
  params.extra_max_tokens = extra_max_tokens;
  params.extra_topk = static_cast<int>(extra_topk);
  params.extra_indices = static_cast<const int32_t*>(extra_indices.data_ptr());
  params.stride_extra_indices_b = stride_extra_indices_b;
  params.extra_topk_length =
      has_extra_len ? static_cast<const int32_t*>(extra_topk_length.data_ptr()) : nullptr;

  if (has_attn_sink) {
    sm90::decode_q8kv8::run_sparse_mla_q8kv8_decode_kernel<true, true>(params);
  } else {
    sm90::decode_q8kv8::run_sparse_mla_q8kv8_decode_kernel<true, false>(params);
  }
}

void sparse_decode_q8kv8_preload(int64_t device_id) {
  int dev = static_cast<int>(device_id);
  sm90::decode_q8kv8::SparseMlaQ8Kv8DecodeKernel<false, false>::preload_smem_attr(dev);
  sm90::decode_q8kv8::SparseMlaQ8Kv8DecodeKernel<false, true>::preload_smem_attr(dev);
  sm90::decode_q8kv8::SparseMlaQ8Kv8DecodeKernel<true, false>::preload_smem_attr(dev);
  sm90::decode_q8kv8::SparseMlaQ8Kv8DecodeKernel<true, true>::preload_smem_attr(dev);
}

}  // namespace sglang
