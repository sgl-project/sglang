/*
 * Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
// Adapted from
// https://github.com/NVIDIA/TensorRT-LLM/blob/main/cpp/tensorrt_llm/kernels/fusedQKNormRopeKernel.cu

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <limits>

namespace sglang {

// ---------------------------------------------------------------------------
// YaRN-aware frequency computation
//
// When factor == 1.0, reduces to standard RoPE: base^(-2*half_dim/rotary_dim)
// When factor != 1.0, blends interpolated and extrapolated frequencies.
// ---------------------------------------------------------------------------

template <bool yarn>
__device__ inline float compute_freq(float base, int rotary_dim, int half_dim, float factor, float low, float high) {
  float freq = powf(base, -2.0f * half_dim / static_cast<float>(rotary_dim));

  if constexpr (yarn) {
    float inv_freq_extrapolation = freq;
    float inv_freq_interpolation = freq / factor;

    float high_adj = high;
    if (fabsf(low - high_adj) <= 1e-6f) {
      high_adj += 0.001f;
    }

    float linear_func = (static_cast<float>(half_dim) - low) / (high_adj - low);
    float ramp_func = fminf(fmaxf(linear_func, 0.0f), 1.0f);
    float inv_freq_extrapolation_factor = 1.0f - ramp_func;

    freq = inv_freq_interpolation * (1.0f - inv_freq_extrapolation_factor) +
           inv_freq_extrapolation * inv_freq_extrapolation_factor;
  }

  return freq;
}

// ---------------------------------------------------------------------------
// Fused QK-Norm + RoPE kernel
//
// Each warp processes one (token, head) pair.
//   head_dim:   compile-time head dimension (64, 128, or 256)
//   interleave: true  → interleave / GPT-J style RoPE (!is_neox)
//               false → NeoX style RoPE (is_neox)
// ---------------------------------------------------------------------------

// interleave (GPT-J) pairs (2k,2k+1) share the same freq/theta,
//   so sin/cos is computed once per pair and copied to the odd element,
//   halving powf + __sincosf calls vs a naive per-element approach.
template <int head_dim, bool interleave, bool yarn>
__global__ void fusedQKNormRopeKernel(
    __nv_bfloat16* qkv,  // [num_tokens, (nq+nk+nv)*head_dim], in-place
    int const num_heads_q,
    int const num_heads_k,
    int const num_heads_v,
    float const eps,
    __nv_bfloat16 const* q_weight,  // [head_dim]
    __nv_bfloat16 const* k_weight,  // [head_dim]
    float const base,
    int const* position_ids,  // [num_tokens]
    int const num_tokens,
    float factor,
    float low,
    float high,
    float attention_factor,
    int const rotary_dim) {
  int const warpsPerBlock = blockDim.x / 32;
  int const warpId = threadIdx.x / 32;
  int const laneId = threadIdx.x % 32;

  int const globalWarpIdx = blockIdx.x * warpsPerBlock + warpId;
  int const total_qk_heads = num_heads_q + num_heads_k;

  int const tokenIdx = globalWarpIdx / total_qk_heads;
  int const localHeadIdx = globalWarpIdx % total_qk_heads;

  if (tokenIdx >= num_tokens) return;

  bool const isQ = localHeadIdx < num_heads_q;
  int const headIdx = isQ ? localHeadIdx : localHeadIdx - num_heads_q;
  int const num_heads = num_heads_q + num_heads_k + num_heads_v;

  static_assert(head_dim % (32 * 2) == 0, "head_dim must be divisible by 64 (each warp handles one head)");
  constexpr int numElemsPerThread = head_dim / 32;
  float elements[numElemsPerThread];
  using vec_T = device::AlignedVector<bf16_t, numElemsPerThread>;

  // Compute flat offset of this warp's head in qkv
  int offsetWarp;
  if (isQ) {
    offsetWarp = tokenIdx * num_heads * head_dim + headIdx * head_dim;
  } else {
    offsetWarp = tokenIdx * num_heads * head_dim + num_heads_q * head_dim + headIdx * head_dim;
  }
  int offsetThread = offsetWarp + laneId * numElemsPerThread;

  // -------------------------------------------------------------------
  // Load and compute sum-of-squares for RMSNorm
  // -------------------------------------------------------------------
  float sumOfSquares = 0.0f;
  {
    vec_T vec;
    vec.load(qkv + offsetThread);
    for (int i = 0; i < numElemsPerThread; i++) {
      float val = device::cast<float>(vec[i]);
      sumOfSquares += val * val;
      elements[i] = val;
    }
  }

  sumOfSquares = device::warp::reduce_sum(sumOfSquares);

  // -------------------------------------------------------------------
  // Apply RMSNorm
  // -------------------------------------------------------------------
  float rms_rcp = rsqrtf(sumOfSquares / static_cast<float>(head_dim) + eps);
  {
    vec_T wvec;
    wvec.load((isQ ? q_weight : k_weight) + offsetThread - offsetWarp);
    for (int i = 0; i < numElemsPerThread; i++) {
      elements[i] *= rms_rcp * device::cast<float>(wvec[i]);
    }
  }

  // -------------------------------------------------------------------
  // Apply RoPE to the first rotary_dim elements
  // -------------------------------------------------------------------
  float pos_id = static_cast<float>(position_ids[tokenIdx]);
  int const rotary_lanes = rotary_dim / numElemsPerThread;
  bool const applyRotary = (laneId < rotary_lanes);

  if (applyRotary) {
    if constexpr (interleave) {
      // Pairs (2k, 2k+1) share the same half_dim → same freq/theta.
      // numElemsPerThread is always even (head_dim/32, head_dim in {64,128,256}),
      // so we step by 2 and handle both elements of each pair per iteration.
      //
      // freq follows a geometric series across pairs: freq[k] = freq[0] * ratio^k,
      // where ratio = base^(-2/rotary_dim). Pre-compute both outside the loop to
      // replace all but the first powf call with a single multiply per iteration.
      //
      // sin/cos are applied immediately to e0/e1, eliminating the elements2,
      // cos_vals, sin_vals intermediate arrays and reducing register pressure.
      int const half_dim_start = laneId * numElemsPerThread / 2;
      float freq = powf(base, -2.0f * static_cast<float>(half_dim_start) / static_cast<float>(rotary_dim));
      float const freq_ratio = powf(base, -2.0f / static_cast<float>(rotary_dim));

      for (int i = 0; i < numElemsPerThread; i += 2) {
        float e0 = elements[i];
        float e1 = elements[i + 1];

        float f = freq;
        if constexpr (yarn) {
          int half_dim = half_dim_start + i / 2;
          float inv_freq_interpolation = freq / factor;
          float high_adj = (fabsf(low - high) <= 1e-6f) ? high + 0.001f : high;
          float linear_func = (static_cast<float>(half_dim) - low) / (high_adj - low);
          float ramp_func = fminf(fmaxf(linear_func, 0.0f), 1.0f);
          float extrap_factor = 1.0f - ramp_func;
          f = inv_freq_interpolation * (1.0f - extrap_factor) + freq * extrap_factor;
        }

        float s, c;
        __sincosf(pos_id * f, &s, &c);
        elements[i] = (e0 * c - e1 * s) * attention_factor;
        elements[i + 1] = (e1 * c + e0 * s) * attention_factor;

        freq *= freq_ratio;
      }
    } else {
      // NeoX style: first and second halves of the rotary region are paired
      float elements2[numElemsPerThread];
      float cos_vals[numElemsPerThread];
      float sin_vals[numElemsPerThread];

      __syncwarp();
      int const half_rotary_lanes = rotary_lanes / 2;
      // Avoid UB from (1u << 32) when rotary_lanes == 32
      unsigned int active_mask = 0xffffffffu >> (32 - rotary_lanes);
      for (int i = 0; i < numElemsPerThread; i++) {
        elements2[i] = __shfl_xor_sync(active_mask, elements[i], half_rotary_lanes);
        if (laneId < half_rotary_lanes) {
          elements2[i] = -elements2[i];
        }

        int dim_idx = laneId * numElemsPerThread + i;
        // Remap so that both halves use the same set of frequencies
        dim_idx = (dim_idx * 2) % rotary_dim;
        int half_dim = dim_idx / 2;
        float freq = compute_freq<yarn>(base, rotary_dim, half_dim, factor, low, high);
        float theta = pos_id * freq;
        __sincosf(theta, &sin_vals[i], &cos_vals[i]);
      }
      __syncwarp();

      for (int i = 0; i < numElemsPerThread; i++) {
        elements[i] = (elements[i] * cos_vals[i] + elements2[i] * sin_vals[i]) * attention_factor;
      }
    }
  }

  // -------------------------------------------------------------------
  // Store (all elements: rotated + pass-through normalized)
  // -------------------------------------------------------------------
  {
    vec_T vec;
    for (int i = 0; i < numElemsPerThread; i++) {
      vec[i] = device::cast<bf16_t>(elements[i]);
    }
    vec.store(qkv + offsetThread);
  }
}

#if SGL_ARCH_BLACKWELL_OR_GREATER
template <bool yarn>
SGL_DEVICE float
compute_freq_fast(float neg_two_log2_base_over_rd, int half_dim, float factor, float low, float high_adj) {
  float freq = exp2f(neg_two_log2_base_over_rd * static_cast<float>(half_dim));
  if constexpr (yarn) {
    float inv_freq_interpolation = freq / factor;
    float linear_func = (static_cast<float>(half_dim) - low) / (high_adj - low);
    float ramp_func = fminf(fmaxf(linear_func, 0.0f), 1.0f);
    float extrap_factor = 1.0f - ramp_func;
    freq = inv_freq_interpolation * (1.0f - extrap_factor) + freq * extrap_factor;
  }
  return freq;
}

// Blackwell 256-bit vectorized path for head_dim in {128, 256}:
// Assigns kWorker = head_dim / 32 threads per head (4T for HD=128, 8T for HD=256),
// each issuing 2x 32B (LDG.E.256 / STG.E.256) loads/stores (or 16B+16B+32B for
// partial NeoX with rotary_dim == head_dim / 2), eliminating RoPE warp shuffles,
// replacing per-element powf with exp2f, and using fast_mod_div_u32_t.
template <int head_dim, bool interleave, bool yarn, bool kHalfRotary>
__global__ void __launch_bounds__(128) fusedQKNormRopeV256Kernel(
    bf16_t* __restrict__ qkv,
    uint32_t num_heads_q,
    uint32_t total_heads,
    device::math::fast_mod_div_u32_t total_qk_div,
    float eps,
    const bf16_t* __restrict__ q_weight,
    const bf16_t* __restrict__ k_weight,
    float neg_two_log2_base_over_rd,
    const int* __restrict__ position_ids,
    uint32_t total_jobs,
    float factor,
    float low,
    float high_adj,
    float attention_factor,
    int rotary_dim) {
  using namespace device;
  static_assert(head_dim == 128 || head_dim == 256);
  constexpr uint32_t kWorker = head_dim / 32;  // 4 for HD=128, 8 for HD=256
  using Vec32 = AlignedVector<bf16_t, 16>;     // 32B (LDG.E.256 / STG.E.256)
  using Vec16 = AlignedVector<bf16_t, 8>;      // 16B

  const uint32_t tid = blockIdx.x * 128u + threadIdx.x;
  const uint32_t work_id = tid / kWorker;
  const uint32_t lane = tid % kWorker;
  if (work_id >= total_jobs) return;

  const uint32_t token_id = work_id / total_qk_div;
  const uint32_t local_head = work_id - token_id * static_cast<uint32_t>(total_qk_div);
  const bool is_q = local_head < num_heads_q;
  const int64_t head_offset = static_cast<int64_t>(token_id) * static_cast<int64_t>(total_heads) * head_dim +
                              static_cast<int64_t>(local_head) * head_dim;

  bf16_t* row = qkv + head_offset;
  const bf16_t* weight = is_q ? q_weight : k_weight;
  const float pos = static_cast<float>(__ldg(position_ids + token_id));

  if constexpr (interleave) {
    // Lane owns contiguous 32 elements: [lane * 32, lane * 32 + 32) via 2 x 32B.
    const int base_dim = static_cast<int>(lane) * 32;
    Vec32 x0, x1, w0, w1;
    x0.load(row + base_dim);
    x1.load(row + base_dim + 16);
    w0.load(weight + base_dim);
    w1.load(weight + base_dim + 16);

    float f0[16], f1[16];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      f0[i] = cast<float>(x0[i]);
      f1[i] = cast<float>(x1[i]);
      ss += f0[i] * f0[i] + f1[i] * f1[i];
    }
    ss = warp::reduce_sum<kWorker>(ss);
    const float inv_rms = rsqrtf(ss / static_cast<float>(head_dim) + eps);

#pragma unroll
    for (int i = 0; i < 16; ++i) {
      f0[i] *= inv_rms * cast<float>(w0[i]);
      f1[i] *= inv_rms * cast<float>(w1[i]);
    }

    if (base_dim < rotary_dim) {
      const int half_base0 = base_dim >> 1;
#pragma unroll
      for (int i = 0; i < 16; i += 2) {
        const float freq =
            compute_freq_fast<yarn>(neg_two_log2_base_over_rd, half_base0 + (i >> 1), factor, low, high_adj);
        float s, c;
        __sincosf(pos * freq, &s, &c);
        const float e0 = f0[i];
        const float e1 = f0[i + 1];
        f0[i] = (e0 * c - e1 * s) * attention_factor;
        f0[i + 1] = (e1 * c + e0 * s) * attention_factor;
      }
    }
    if (base_dim + 16 < rotary_dim) {
      const int half_base1 = (base_dim + 16) >> 1;
#pragma unroll
      for (int i = 0; i < 16; i += 2) {
        const float freq =
            compute_freq_fast<yarn>(neg_two_log2_base_over_rd, half_base1 + (i >> 1), factor, low, high_adj);
        float s, c;
        __sincosf(pos * freq, &s, &c);
        const float e0 = f1[i];
        const float e1 = f1[i + 1];
        f1[i] = (e0 * c - e1 * s) * attention_factor;
        f1[i + 1] = (e1 * c + e0 * s) * attention_factor;
      }
    }

    Vec32 o0, o1;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      o0[i] = cast<bf16_t>(f0[i]);
      o1[i] = cast<bf16_t>(f1[i]);
    }
    o0.store(row + base_dim);
    o1.store(row + base_dim + 16);
  } else if constexpr (!kHalfRotary) {
    // Full NeoX (rotary_dim == head_dim): lane owns 16 elements in first half + 16 in second half.
    constexpr int kHalfDim = head_dim / 2;
    Vec32 x0, x1, w0, w1;
    x0.load(row, lane);
    x1.load(row + kHalfDim, lane);
    w0.load(weight, lane);
    w1.load(weight + kHalfDim, lane);

    float f0[16], f1[16];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      f0[i] = cast<float>(x0[i]);
      f1[i] = cast<float>(x1[i]);
      ss += f0[i] * f0[i] + f1[i] * f1[i];
    }
    ss = warp::reduce_sum<kWorker>(ss);
    const float inv_rms = rsqrtf(ss / static_cast<float>(head_dim) + eps);

    const int half_start = static_cast<int>(lane) * 16;
    Vec32 o0, o1;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float e0 = f0[i] * inv_rms * cast<float>(w0[i]);
      const float e1 = f1[i] * inv_rms * cast<float>(w1[i]);
      const float freq = compute_freq_fast<yarn>(neg_two_log2_base_over_rd, half_start + i, factor, low, high_adj);
      float s, c;
      __sincosf(pos * freq, &s, &c);
      o0[i] = cast<bf16_t>((e0 * c - e1 * s) * attention_factor);
      o1[i] = cast<bf16_t>((e1 * c + e0 * s) * attention_factor);
    }
    o0.store(row, lane);
    o1.store(row + kHalfDim, lane);
  } else {
    // Partial NeoX with rotary_dim == head_dim / 2:
    // Lane owns 8 elems in [0, head_dim/4), 8 in [head_dim/4, head_dim/2), 16 in [head_dim/2, head_dim).
    constexpr int kQuarter = head_dim / 4;
    constexpr int kHalf = head_dim / 2;
    Vec16 x0, x1, w0, w1;
    Vec32 x2, w2;
    x0.load(row, lane);
    x1.load(row + kQuarter, lane);
    x2.load(row + kHalf, lane);
    w0.load(weight, lane);
    w1.load(weight + kQuarter, lane);
    w2.load(weight + kHalf, lane);

    float f0[8], f1[8], f2[16];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      f0[i] = cast<float>(x0[i]);
      f1[i] = cast<float>(x1[i]);
      ss += f0[i] * f0[i] + f1[i] * f1[i];
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      f2[i] = cast<float>(x2[i]);
      ss += f2[i] * f2[i];
    }
    ss = warp::reduce_sum<kWorker>(ss);
    const float inv_rms = rsqrtf(ss / static_cast<float>(head_dim) + eps);

    const int half_start = static_cast<int>(lane) * 8;
    Vec16 o0, o1;
    Vec32 o2;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float e0 = f0[i] * inv_rms * cast<float>(w0[i]);
      const float e1 = f1[i] * inv_rms * cast<float>(w1[i]);
      const float freq = compute_freq_fast<yarn>(neg_two_log2_base_over_rd, half_start + i, factor, low, high_adj);
      float s, c;
      __sincosf(pos * freq, &s, &c);
      o0[i] = cast<bf16_t>((e0 * c - e1 * s) * attention_factor);
      o1[i] = cast<bf16_t>((e1 * c + e0 * s) * attention_factor);
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      o2[i] = cast<bf16_t>(f2[i] * inv_rms * cast<float>(w2[i]));
    }
    o0.store(row, lane);
    o1.store(row + kQuarter, lane);
    o2.store(row + kHalf, lane);
  }
}
#endif

// ---------------------------------------------------------------------------
// Host-side tvm-ffi entry point
// ---------------------------------------------------------------------------

void fused_qk_norm_rope(
    tvm::ffi::TensorView qkv,           // [num_tokens, (nq+nk+nv)*head_dim] bf16
    tvm::ffi::TensorView q_weight,      // [head_dim] bf16
    tvm::ffi::TensorView k_weight,      // [head_dim] bf16
    tvm::ffi::TensorView position_ids,  // [num_tokens] int32
    int num_heads_q,
    int num_heads_k,
    int num_heads_v,
    int head_dim,
    float eps,
    float base,
    int is_neox,  // 0 = interleave style, 1 = NeoX style
    float factor,
    float low,
    float high,
    float attention_factor,
    int rotary_dim) {
  using namespace host;

  RuntimeCheck(qkv.device().device_type == kDLGPU, "qkv must be a CUDA tensor");
  RuntimeCheck(qkv.is_contiguous(), "qkv must be contiguous");
  RuntimeCheck(qkv.dtype().code == kDLBfloat && qkv.dtype().bits == 16, "qkv must be bfloat16");
  RuntimeCheck(qkv.ndim() == 2, "qkv must be 2D: [num_tokens, (nq+nk+nv)*head_dim]");

  RuntimeCheck(q_weight.is_contiguous(), "q_weight must be contiguous");
  RuntimeCheck(q_weight.dtype().code == kDLBfloat && q_weight.dtype().bits == 16, "q_weight must be bfloat16");
  RuntimeCheck(
      q_weight.ndim() == 1 && static_cast<int>(q_weight.size(0)) == head_dim, "q_weight must be 1D of size head_dim");

  RuntimeCheck(k_weight.is_contiguous(), "k_weight must be contiguous");
  RuntimeCheck(k_weight.dtype().code == kDLBfloat && k_weight.dtype().bits == 16, "k_weight must be bfloat16");
  RuntimeCheck(
      k_weight.ndim() == 1 && static_cast<int>(k_weight.size(0)) == head_dim, "k_weight must be 1D of size head_dim");

  RuntimeCheck(position_ids.device().device_type == kDLGPU, "position_ids must be a CUDA tensor");
  RuntimeCheck(position_ids.is_contiguous(), "position_ids must be contiguous");
  RuntimeCheck(position_ids.dtype().code == kDLInt && position_ids.dtype().bits == 32, "position_ids must be int32");
  RuntimeCheck(position_ids.ndim() == 1, "position_ids must be 1D: [num_tokens]");

  int num_tokens = static_cast<int>(qkv.size(0));
  int total_heads = num_heads_q + num_heads_k + num_heads_v;
  RuntimeCheck(
      static_cast<int>(qkv.size(1)) == total_heads * head_dim, "qkv.size(1) must equal (nq + nk + nv) * head_dim");
  RuntimeCheck(static_cast<int>(position_ids.size(0)) == num_tokens, "position_ids must have num_tokens elements");

  static_assert(
      JIT_HEAD_DIM == 64 || JIT_HEAD_DIM == 128 || JIT_HEAD_DIM == 256, "JIT_HEAD_DIM must be 64, 128, or 256");
  static_assert(JIT_INTERLEAVE == 0 || JIT_INTERLEAVE == 1, "JIT_INTERLEAVE must be 0 or 1");
  static_assert(JIT_YARN == 0 || JIT_YARN == 1, "JIT_YARN must be 0 or 1");
  RuntimeCheck(head_dim == JIT_HEAD_DIM, "head_dim mismatch with JIT-compiled kernel");

  int numElemsPerThread = head_dim / 32;
  RuntimeCheck(rotary_dim % numElemsPerThread == 0, "rotary_dim must be divisible by (head_dim / 32)");

  bool neox = static_cast<bool>(is_neox);
  if (neox) {
    // NeoX uses __shfl_xor_sync which requires half_rotary_lanes to be a power of 2
    int rotary_lanes = rotary_dim / numElemsPerThread;
    int half_rotary_lanes = rotary_lanes / 2;
    bool is_pow2 = (half_rotary_lanes >= 1) && ((half_rotary_lanes & (half_rotary_lanes - 1)) == 0);
    RuntimeCheck(is_pow2, "half_rotary_lanes must be a power of 2 for NeoX style RoPE");
  }

  bool interleave = !neox;
  RuntimeCheck(interleave == static_cast<bool>(JIT_INTERLEAVE), "interleave mismatch with JIT-compiled kernel");
  bool use_yarn = (factor != 1.0f);
  RuntimeCheck(use_yarn == static_cast<bool>(JIT_YARN), "yarn mismatch with JIT-compiled kernel");

  cudaStream_t stream = LaunchKernel::resolve_device(qkv.device());

  int totalQKHeads = num_heads_q + num_heads_k;
  if (num_tokens == 0 || totalQKHeads == 0) return;

#if SGL_ARCH_BLACKWELL_OR_GREATER
  if constexpr (JIT_HEAD_DIM == 128 || JIT_HEAD_DIM == 256) {
    constexpr uint32_t kWorker = JIT_HEAD_DIM / 32;
    const uint64_t total_jobs_u64 = static_cast<uint64_t>(num_tokens) * static_cast<uint64_t>(totalQKHeads);
    const bool aligned_32b = (reinterpret_cast<uintptr_t>(qkv.data_ptr()) % 32u == 0u) &&
                             (reinterpret_cast<uintptr_t>(q_weight.data_ptr()) % 32u == 0u) &&
                             (reinterpret_cast<uintptr_t>(k_weight.data_ptr()) % 32u == 0u);
    const bool supported_rotary =
        (rotary_dim > 0) &&
        (JIT_INTERLEAVE ? (rotary_dim % 16 == 0) : (rotary_dim == JIT_HEAD_DIM || rotary_dim == JIT_HEAD_DIM / 2));
    if (aligned_32b && supported_rotary && total_jobs_u64 >= 256u &&
        total_jobs_u64 * kWorker < std::numeric_limits<uint32_t>::max()) {
      const uint32_t total_jobs = static_cast<uint32_t>(total_jobs_u64);
      const float neg_two_log2_base_over_rd =
          static_cast<float>(-2.0 * std::log2(static_cast<double>(base)) / static_cast<double>(rotary_dim));
      const float high_adj = (std::fabs(low - high) <= 1e-6f) ? (high + 0.001f) : high;
      const uint32_t grid_v256 = div_ceil(total_jobs * kWorker, 128u);
      const auto total_qk_div = device::math::fast_mod_div_u32_t(static_cast<uint32_t>(totalQKHeads));
      auto* qkv_b = static_cast<bf16_t*>(qkv.data_ptr());
      const auto* qw_b = static_cast<const bf16_t*>(q_weight.data_ptr());
      const auto* kw_b = static_cast<const bf16_t*>(k_weight.data_ptr());
      const auto* pos_i = static_cast<const int*>(position_ids.data_ptr());
      if constexpr (static_cast<bool>(JIT_INTERLEAVE)) {
        fusedQKNormRopeV256Kernel<JIT_HEAD_DIM, true, static_cast<bool>(JIT_YARN), false>
            <<<grid_v256, 128, 0, stream>>>(
                qkv_b,
                static_cast<uint32_t>(num_heads_q),
                static_cast<uint32_t>(total_heads),
                total_qk_div,
                eps,
                qw_b,
                kw_b,
                neg_two_log2_base_over_rd,
                pos_i,
                total_jobs,
                factor,
                low,
                high_adj,
                attention_factor,
                rotary_dim);
      } else if (rotary_dim == JIT_HEAD_DIM) {
        fusedQKNormRopeV256Kernel<JIT_HEAD_DIM, false, static_cast<bool>(JIT_YARN), false>
            <<<grid_v256, 128, 0, stream>>>(
                qkv_b,
                static_cast<uint32_t>(num_heads_q),
                static_cast<uint32_t>(total_heads),
                total_qk_div,
                eps,
                qw_b,
                kw_b,
                neg_two_log2_base_over_rd,
                pos_i,
                total_jobs,
                factor,
                low,
                high_adj,
                attention_factor,
                rotary_dim);
      } else {
        fusedQKNormRopeV256Kernel<JIT_HEAD_DIM, false, static_cast<bool>(JIT_YARN), true>
            <<<grid_v256, 128, 0, stream>>>(
                qkv_b,
                static_cast<uint32_t>(num_heads_q),
                static_cast<uint32_t>(total_heads),
                total_qk_div,
                eps,
                qw_b,
                kw_b,
                neg_two_log2_base_over_rd,
                pos_i,
                total_jobs,
                factor,
                low,
                high_adj,
                attention_factor,
                rotary_dim);
      }
      return;
    }
  }
#endif

  constexpr int blockSize = 256;
  int warpsPerBlock = blockSize / 32;
  int totalWarps = num_tokens * totalQKHeads;
  int gridSize = div_ceil(totalWarps, warpsPerBlock);

  auto* qkv_ptr = reinterpret_cast<__nv_bfloat16*>(qkv.data_ptr());
  auto const* qw_ptr = reinterpret_cast<__nv_bfloat16 const*>(q_weight.data_ptr());
  auto const* kw_ptr = reinterpret_cast<__nv_bfloat16 const*>(k_weight.data_ptr());
  auto const* pos_ptr = reinterpret_cast<int const*>(position_ids.data_ptr());

  fusedQKNormRopeKernel<JIT_HEAD_DIM, static_cast<bool>(JIT_INTERLEAVE), static_cast<bool>(JIT_YARN)>
      <<<gridSize, blockSize, 0, stream>>>(
          qkv_ptr,
          num_heads_q,
          num_heads_k,
          num_heads_v,
          eps,
          qw_ptr,
          kw_ptr,
          base,
          pos_ptr,
          num_tokens,
          factor,
          low,
          high,
          attention_factor,
          rotary_dim);
}

}  // namespace sglang
