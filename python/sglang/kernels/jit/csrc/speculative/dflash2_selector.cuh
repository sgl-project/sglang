/*
 * Copyright (c) 2026 by SGLang team.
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

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>
#include <math.h>

namespace sglang {

namespace dflash2 {

__global__ void __launch_bounds__(256) score_edges_bf16_kernel(
    const __nv_bfloat16* __restrict__ pred_tbl,
    const __nv_bfloat16* __restrict__ succ_tbl,
    const int64_t* __restrict__ cand_ids,
    const float* __restrict__ unary_logits,
    const __nv_bfloat16* __restrict__ hidden,
    const int64_t* __restrict__ anchor_ids,
    float* __restrict__ out_scores,
    int64_t vocab_size) {
  const int b = blockIdx.x;
  const int slot = blockIdx.y;
  const int slots = gridDim.y;
  const int tid = threadIdx.x;
  const int64_t bs_slot = static_cast<int64_t>(b) * slots + slot;

  __shared__ __nv_bfloat162 sh_hid2[64];
  __shared__ alignas(16) __nv_bfloat162 sh_pred[16][64];
  __shared__ alignas(16) __nv_bfloat162 sh_key[16][64];
  __shared__ float sh_unary[16];
  __shared__ int64_t sh_cids[16];
  __shared__ int64_t sh_pids[16];

  if (tid < 16) {
    sh_cids[tid] = cand_ids[bs_slot * 16 + tid];
    sh_pids[tid] = (slot == 0) ? anchor_ids[b] : cand_ids[(bs_slot - 1) * 16 + tid];
    sh_unary[tid] = unary_logits[bs_slot * 16 + tid];
  }
  if (tid < 64) {
    sh_hid2[tid] = *reinterpret_cast<const __nv_bfloat162*>(hidden + bs_slot * 128 + tid * 2);
  }
  __syncthreads();

  const int row = tid >> 4;
  const int chunk = tid & 15;
  const int64_t pid = sh_pids[row];
  const int64_t cid = sh_cids[row];
  int4 pred_vec = make_int4(0, 0, 0, 0);
  if (pid >= 0 && pid < vocab_size) {
    pred_vec = *(reinterpret_cast<const int4*>(pred_tbl + pid * 128) + chunk);
  }
  *reinterpret_cast<int4*>(&sh_pred[row][chunk * 4]) = pred_vec;
  int4 key_vec = make_int4(0, 0, 0, 0);
  if (cid >= 0 && cid < vocab_size) {
    key_vec = *(reinterpret_cast<const int4*>(succ_tbl + cid * 128) + chunk);
  }
  *reinterpret_cast<int4*>(&sh_key[row][chunk * 4]) = key_vec;
  __syncthreads();

  const int p = tid >> 4;
  const int c = tid & 15;
  float acc = 0.0f;
#pragma unroll
  for (int r = 0; r < 64; ++r) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat162 ph = __hmul2(sh_pred[p][r], sh_hid2[r]);
    const float2 pf = __bfloat1622float2(ph);
#else
    const float2 pred_f = __bfloat1622float2(sh_pred[p][r]);
    const float2 hid_f = __bfloat1622float2(sh_hid2[r]);
    const float2 pf = make_float2(
        __bfloat162float(__float2bfloat16(pred_f.x * hid_f.x)), __bfloat162float(__float2bfloat16(pred_f.y * hid_f.y)));
#endif
    const float2 kf = __bfloat1622float2(sh_key[c][r]);
    acc = fmaf(pf.x, kf.x, acc);
    acc = fmaf(pf.y, kf.y, acc);
  }
  out_scores[bs_slot * 256 + tid] = sh_unary[c] + acc;
}

__global__ void __launch_bounds__(32) walk_k16_kernel(
    const float* __restrict__ scores,
    const int64_t* __restrict__ cids,
    const float* __restrict__ uniforms,
    const float* __restrict__ temps,
    const uint8_t* __restrict__ greedy,
    int64_t* __restrict__ out_tokens,
    float* __restrict__ out_q,
    int slots) {
  const int b = blockIdx.x;
  const int lane = threadIdx.x;
  const bool is_greedy = greedy[b] != 0;
  const float temp = temps[b];
  int prev = 0;
  for (int s = 0; s < slots; ++s) {
    const int64_t slot_idx = static_cast<int64_t>(b) * slots + s;
    const int64_t base = slot_idx * 16;
    const float sc = (lane < 16) ? scores[(base + prev) * 16 + lane] : -INFINITY;
    const unsigned nan_mask = __ballot_sync(0xffffffffu, (lane < 16) && isnan(sc));
    float prob = 0.0f;
    int idx = 0;
    if (is_greedy) {
      if (nan_mask != 0u) {
        idx = __ffs(nan_mask) - 1;
      } else {
        float mx = sc;
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        }
        const unsigned hit = __ballot_sync(0xffffffffu, (lane < 16) && (sc == mx));
        idx = __ffs(hit) - 1;
      }
      if (lane < 16) {
        prob = (lane == idx) ? 1.0f : 0.0f;
      }
    } else {
      const float scaled = (lane < 16) ? (sc / temp) : -INFINITY;
      float mx = scaled;
#pragma unroll
      for (int off = 8; off >= 1; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
      }
      const float e = (lane < 16) ? expf(scaled - mx) : 0.0f;
      float sum = e;
#pragma unroll
      for (int off = 8; off >= 1; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
      }
      prob = (lane < 16) ? (e / sum) : 0.0f;
      float incl = prob;
#pragma unroll
      for (int off = 1; off <= 8; off <<= 1) {
        const float up = __shfl_up_sync(0xffffffffu, incl, off);
        if (lane >= off && lane < 16) {
          incl += up;
        }
      }
      const float u = uniforms[slot_idx];
      const unsigned ge_mask = __ballot_sync(0xffffffffu, (lane < 16) && (u >= incl));
      idx = min(__popc(ge_mask), 15);
    }
    if (lane < 16) {
      out_q[base + lane] = prob;
    }
    if (lane == 0) {
      out_tokens[slot_idx] = cids[base + idx];
    }
    prev = idx;
  }
}

}  // namespace dflash2

/// \brief Score DFlash2 16x16 candidate transitions for rank-128 bf16 codebooks.
inline void dflash2_score_edges_bf16(
    tvm::ffi::TensorView pred_tbl,
    tvm::ffi::TensorView succ_tbl,
    tvm::ffi::TensorView cand_ids,
    tvm::ffi::TensorView unary_logits,
    tvm::ffi::TensorView hidden,
    tvm::ffi::TensorView anchor_ids,
    tvm::ffi::TensorView out_scores) {
  using namespace host;
  SymbolicSize bs{"batch"}, slots{"slots"}, vocab{"vocab"};
  SymbolicDevice device;
  TensorMatcher({vocab, 128}).with_dtype<bf16_t>().with_device<kDLGPU>(device).verify(pred_tbl).verify(succ_tbl);
  TensorMatcher({bs, slots, 16}).with_dtype<int64_t>().with_device(device).verify(cand_ids);
  TensorMatcher({bs, slots, 16}).with_dtype<fp32_t>().with_device(device).verify(unary_logits);
  TensorMatcher({bs, slots, 128}).with_dtype<bf16_t>().with_device(device).verify(hidden);
  TensorMatcher({bs}).with_dtype<int64_t>().with_device(device).verify(anchor_ids);
  TensorMatcher({bs, slots, 16, 16}).with_dtype<fp32_t>().with_device(device).verify(out_scores);
  const int64_t b = bs.unwrap();
  const int64_t sl = slots.unwrap();
  if (b == 0 || sl == 0) return;
  CHECK_HOST(vocab.unwrap() > 0);
  CHECK_HOST(sl <= 65535);
  CHECK_HOST((reinterpret_cast<uintptr_t>(pred_tbl.data_ptr()) & 15) == 0);
  CHECK_HOST((reinterpret_cast<uintptr_t>(succ_tbl.data_ptr()) & 15) == 0);
  CHECK_HOST((reinterpret_cast<uintptr_t>(hidden.data_ptr()) & 3) == 0);
  LaunchKernel(dim3(static_cast<uint32_t>(b), static_cast<uint32_t>(sl)), 256, device.unwrap())(
      dflash2::score_edges_bf16_kernel,
      reinterpret_cast<const __nv_bfloat16*>(pred_tbl.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(succ_tbl.data_ptr()),
      static_cast<const int64_t*>(cand_ids.data_ptr()),
      static_cast<const float*>(unary_logits.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(hidden.data_ptr()),
      static_cast<const int64_t*>(anchor_ids.data_ptr()),
      static_cast<float*>(out_scores.data_ptr()),
      vocab.unwrap());
}

/// \brief Warp-level greedy/stochastic walk over a top_k=16 DFlash2 transition lattice.
inline void dflash2_walk(
    tvm::ffi::TensorView scores,
    tvm::ffi::TensorView cand_ids,
    tvm::ffi::TensorView uniforms,
    tvm::ffi::TensorView temps,
    tvm::ffi::TensorView greedy_u8,
    tvm::ffi::TensorView out_tokens,
    tvm::ffi::TensorView out_q) {
  using namespace host;
  SymbolicSize bs{"batch"}, slots{"slots"};
  SymbolicDevice device;
  TensorMatcher({bs, slots, 16, 16}).with_dtype<fp32_t>().with_device<kDLGPU>(device).verify(scores);
  TensorMatcher({bs, slots, 16}).with_dtype<int64_t>().with_device(device).verify(cand_ids);
  TensorMatcher({bs, slots}).with_dtype<fp32_t>().with_device(device).verify(uniforms);
  TensorMatcher({bs}).with_dtype<fp32_t>().with_device(device).verify(temps);
  TensorMatcher({bs}).with_dtype<uint8_t>().with_device(device).verify(greedy_u8);
  TensorMatcher({bs, slots}).with_dtype<int64_t>().with_device(device).verify(out_tokens);
  TensorMatcher({bs, slots, 16}).with_dtype<fp32_t>().with_device(device).verify(out_q);
  const int64_t b = bs.unwrap();
  const int64_t sl = slots.unwrap();
  if (b == 0 || sl == 0) return;
  CHECK_HOST(sl <= INT32_MAX);
  LaunchKernel(static_cast<uint32_t>(b), 32, device.unwrap())(
      dflash2::walk_k16_kernel,
      static_cast<const float*>(scores.data_ptr()),
      static_cast<const int64_t*>(cand_ids.data_ptr()),
      static_cast<const float*>(uniforms.data_ptr()),
      static_cast<const float*>(temps.data_ptr()),
      static_cast<const uint8_t*>(greedy_u8.data_ptr()),
      static_cast<int64_t*>(out_tokens.data_ptr()),
      static_cast<float*>(out_q.data_ptr()),
      static_cast<int>(sl));
}

}  // namespace sglang
