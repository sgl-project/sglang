// Fused single-launch HIP kernel for Domino candidate-pool scoring + softmax draw.
// Replaces separate corrector_cand_scores_bf16 + corrector_draw launches:
//   Phase 1: gridDim.y splits of K compute score[b, k] = unary[b, k] + dot(cand_w[b, k], corr[b])
//            in parallel across CUs (corr cached once in LDS, 128B-coalesced bf16x8 cand_w loads).
//   Phase 2: last-arriving CTA per request (zero-spin, self-resetting atomic counter -> no deadlock,
//            no memset) reads scores from L2 into registers, runs exact tie_break_left argmax +
//            softmax/exponential-race draw, and writes tokens[b] and q_out[b, 0..K-1].
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <climits>
#include <cstdint>

namespace sglang {
namespace corrector_cand_scores_draw_hip {

constexpr int kThreads = 256;       // 4 waves = 1 wave/SIMD on CDNA4
constexpr int kWaves = kThreads / 64;
constexpr int kLanesPerCand = 8;    // 8 lanes/candidate -> 32 candidates/iter
constexpr int kCandsPerIter = kThreads / kLanesPerCand;
constexpr int kMaxEmbLds = 1024;
constexpr int kRegMax = 8;          // 256 * 8 = 2048 candidates fully register-resident
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kTiny = 1.1754943508222875e-38f;

struct Params {
  const void* unary;            // [bs, K] bf16 or fp32, row stride unary_s0
  const __bf16* cand_w;         // [bs, K, emb] bf16 contiguous
  const float* corr;            // [bs, emb] fp32 contiguous
  const float* noise;           // [bs, K] fp32 contiguous
  const float* temperatures;    // [bs] fp32 contiguous
  const uint8_t* greedy_mask;   // [bs] uint8 contiguous
  const int64_t* candidate_ids; // [bs, K] int64 contiguous
  float* scores_buf;            // [bs, K] fp32 persistent scratch
  int32_t* arr_buf;             // [bs] int32 zero-init persistent scratch
  int64_t* tokens_out;          // [bs] int64 contiguous
  float* q_out;                 // [bs, K] fp32 contiguous
  int64_t unary_s0;
  int64_t tokens_s0;
  int64_t q_s0;
  int K;
  int emb;
  int unary_is_bf16;
};

struct ValIdx {
  float val;
  int idx;
};

__device__ __forceinline__ ValIdx better_left(ValIdx a, ValIdx b) {
  if (b.val > a.val || (b.val == a.val && b.idx < a.idx)) {
    return b;
  }
  return a;
}

__device__ __forceinline__ float fast_exp2(float x) {
#ifdef __HIP_PLATFORM_AMD__
  return __builtin_amdgcn_exp2f(x);
#else
  return exp2f(x);
#endif
}

__device__ __forceinline__ float subgrp8_sum(float v) {
  v += __shfl_xor(v, 4, 8);
  v += __shfl_xor(v, 2, 8);
  v += __shfl_xor(v, 1, 8);
  return v;
}

__device__ __forceinline__ float block_max(float v, float* s_wave) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 63;
  const int wave = tid >> 6;
#pragma unroll
  for (int off = 32; off >= 1; off >>= 1) {
    v = fmaxf(v, __shfl_xor(v, off, 64));
  }
  if (lane == 0) s_wave[wave] = v;
  __syncthreads();
  float g = fmaxf(fmaxf(s_wave[0], s_wave[1]), fmaxf(s_wave[2], s_wave[3]));
  __syncthreads();
  return g;
}

__device__ __forceinline__ float block_sum(float v, float* s_wave) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 63;
  const int wave = tid >> 6;
#pragma unroll
  for (int off = 32; off >= 1; off >>= 1) {
    v += __shfl_xor(v, off, 64);
  }
  if (lane == 0) s_wave[wave] = v;
  __syncthreads();
  float g = (s_wave[0] + s_wave[1]) + (s_wave[2] + s_wave[3]);
  __syncthreads();
  return g;
}

__device__ __forceinline__ ValIdx block_argmax_left(ValIdx best, float* s_val, int* s_idx) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 63;
  const int wave = tid >> 6;
#pragma unroll
  for (int off = 32; off >= 1; off >>= 1) {
    ValIdx o{__shfl_xor(best.val, off, 64), __shfl_xor(best.idx, off, 64)};
    best = better_left(best, o);
  }
  if (lane == 0) {
    s_val[wave] = best.val;
    s_idx[wave] = best.idx;
  }
  __syncthreads();
  ValIdx g{s_val[0], s_idx[0]};
#pragma unroll
  for (int w = 1; w < kWaves; ++w) {
    g = better_left(g, ValIdx{s_val[w], s_idx[w]});
  }
  __syncthreads();
  return g;
}

__device__ __forceinline__ float dot_bf16x8_corr(const __bf16* w_ptr, const float* c_ptr) {
  const uint4 w = *reinterpret_cast<const uint4*>(w_ptr);
  const float4 c0 = *reinterpret_cast<const float4*>(c_ptr);
  const float4 c1 = *reinterpret_cast<const float4*>(c_ptr + 4);
  float acc = __uint_as_float(w.x << 16) * c0.x;
  acc = fmaf(__uint_as_float(w.x & 0xFFFF0000u), c0.y, acc);
  acc = fmaf(__uint_as_float(w.y << 16), c0.z, acc);
  acc = fmaf(__uint_as_float(w.y & 0xFFFF0000u), c0.w, acc);
  acc = fmaf(__uint_as_float(w.z << 16), c1.x, acc);
  acc = fmaf(__uint_as_float(w.z & 0xFFFF0000u), c1.y, acc);
  acc = fmaf(__uint_as_float(w.w << 16), c1.z, acc);
  acc = fmaf(__uint_as_float(w.w & 0xFFFF0000u), c1.w, acc);
  return acc;
}

__device__ __forceinline__ float load_unary(const void* ptr, int64_t idx, int is_bf16) {
  if (is_bf16) {
    const uint16_t bits = static_cast<const uint16_t*>(ptr)[idx];
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
  }
  return static_cast<const float*>(ptr)[idx];
}

__global__ __launch_bounds__(kThreads) void cand_scores_draw_kernel(const Params p) {
  __shared__ float s_corr[kMaxEmbLds];
  __shared__ float s_wave[kWaves];
  __shared__ int s_widx[kWaves];
  __shared__ int s_is_last;

  const int b = static_cast<int>(blockIdx.x);
  const int s = static_cast<int>(blockIdx.y);
  const int n_splits = static_cast<int>(gridDim.y);
  const int tid = static_cast<int>(threadIdx.x);

  // Cache corr[b, 0..emb-1] once in LDS.
  const float* corr_row = p.corr + static_cast<int64_t>(b) * p.emb;
  for (int e = tid; e < p.emb; e += kThreads) {
    s_corr[e] = corr_row[e];
  }
  __syncthreads();

  // Phase 1: score this CTA's slice [k_begin, k_end).
  const int k_begin = (p.K * s) / n_splits;
  const int k_end = (p.K * (s + 1)) / n_splits;
  const int c_sub = tid >> 3;  // 0..31
  const int d8 = tid & 7;      // 0..7
  const int64_t row_base = static_cast<int64_t>(b) * p.K;
  const __bf16* w_req = p.cand_w + row_base * p.emb;
  const int64_t u_base = static_cast<int64_t>(b) * p.unary_s0;

  const bool fast_emb64 = (p.emb & 63) == 0;
  for (int k = k_begin + c_sub; k < k_end; k += kCandsPerIter) {
    const __bf16* w_row = w_req + static_cast<int64_t>(k) * p.emb;
    float acc = 0.0f;
    if (fast_emb64) {
      for (int e_base = 0; e_base < p.emb; e_base += 64) {
        const int e = e_base + d8 * 8;
        acc += dot_bf16x8_corr(w_row + e, s_corr + e);
      }
    } else {
      for (int e = d8; e < p.emb; e += 8) {
        const uint16_t bits = reinterpret_cast<const uint16_t*>(w_row)[e];
        acc = fmaf(__uint_as_float(static_cast<uint32_t>(bits) << 16), s_corr[e], acc);
      }
    }
    const float dot = subgrp8_sum(acc);
    if (d8 == 0) {
      const float sc = load_unary(p.unary, u_base + k, p.unary_is_bf16) + dot;
#ifdef __HIP_PLATFORM_AMD__
      __hip_atomic_store(
          p.scores_buf + row_base + k, sc, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
      p.scores_buf[row_base + k] = sc;
#endif
    }
  }

  __syncthreads();
  if (n_splits > 1) {
    if (tid == 0) {
#ifdef __HIP_PLATFORM_AMD__
      const int prev = __hip_atomic_fetch_add(
          p.arr_buf + b, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
      const int last = (prev == n_splits - 1) ? 1 : 0;
      s_is_last = last;
      if (last) {
        __hip_atomic_store(p.arr_buf + b, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
#else
      __threadfence();
      const int prev = atomicAdd(p.arr_buf + b, 1);
      const int last = (prev == n_splits - 1) ? 1 : 0;
      s_is_last = last;
      if (last) p.arr_buf[b] = 0;
#endif
    }
    __syncthreads();
    if (!s_is_last) return;
  }

  // Phase 2 (single winning CTA per request): exact softmax + exponential-race draw.
  const float T = p.temperatures[b];
  const float inv_T = (T > 0.0f) ? (1.0f / T) : 1.0f;
  const bool greedy = (p.greedy_mask[b] != 0);
  const float* sc_row = p.scores_buf + row_base;
  const float* noise_row = p.noise + row_base;
  float* q_row = p.q_out + static_cast<int64_t>(b) * p.q_s0;

  auto load_score = [&](int k) __attribute__((always_inline)) -> float {
#ifdef __HIP_PLATFORM_AMD__
    return __hip_atomic_load(sc_row + k, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    return sc_row[k];
#endif
  };

  if (p.K <= kThreads * kRegMax) {
    float r_sc[kRegMax];
    ValIdx best_top{-INFINITY, INT_MAX};
    float max_scaled = -INFINITY;
#pragma unroll
    for (int r = 0; r < kRegMax; ++r) {
      const int k = tid + r * kThreads;
      if (k < p.K) {
        const float sc = load_score(k);
        r_sc[r] = sc;
        best_top = better_left(best_top, ValIdx{sc, k});
        max_scaled = fmaxf(max_scaled, sc * inv_T);
      } else {
        r_sc[r] = -INFINITY;
      }
    }
    const ValIdx g_top = block_argmax_left(best_top, s_wave, s_widx);
    const float g_max_scaled = block_max(max_scaled, s_wave);

    float r_w[kRegMax];
    float sum_w = 0.0f;
#pragma unroll
    for (int r = 0; r < kRegMax; ++r) {
      const int k = tid + r * kThreads;
      if (k < p.K) {
        const float w = fast_exp2((r_sc[r] * inv_T - g_max_scaled) * kLog2E);
        r_w[r] = w;
        sum_w += w;
      } else {
        r_w[r] = 0.0f;
      }
    }
    const float g_sum_w = block_sum(sum_w, s_wave);
    const float inv_sum_w = (g_sum_w > 0.0f) ? (1.0f / g_sum_w) : 0.0f;

    ValIdx best_draw{-INFINITY, INT_MAX};
#pragma unroll
    for (int r = 0; r < kRegMax; ++r) {
      const int k = tid + r * kThreads;
      if (k < p.K) {
        const float qv = r_w[r] * inv_sum_w;
        const float nv = fmaxf(noise_row[k], kTiny);
        best_draw = better_left(best_draw, ValIdx{qv / nv, k});
        q_row[k] = greedy ? ((k == g_top.idx) ? 1.0f : 0.0f) : qv;
      }
    }
    const ValIdx g_draw = block_argmax_left(best_draw, s_wave, s_widx);
    if (tid == 0) {
      const int choice = greedy ? g_top.idx : g_draw.idx;
      p.tokens_out[static_cast<int64_t>(b) * p.tokens_s0] = p.candidate_ids[row_base + choice];
    }
  } else {
    // General fallback for 2048 < K <= 8192 (still 1 launch, 3 L2 passes).
    ValIdx best_top{-INFINITY, INT_MAX};
    float max_scaled = -INFINITY;
    for (int k = tid; k < p.K; k += kThreads) {
      const float sc = load_score(k);
      best_top = better_left(best_top, ValIdx{sc, k});
      max_scaled = fmaxf(max_scaled, sc * inv_T);
    }
    const ValIdx g_top = block_argmax_left(best_top, s_wave, s_widx);
    const float g_max_scaled = block_max(max_scaled, s_wave);

    float sum_w = 0.0f;
    for (int k = tid; k < p.K; k += kThreads) {
      const float sc = load_score(k);
      sum_w += fast_exp2((sc * inv_T - g_max_scaled) * kLog2E);
    }
    const float g_sum_w = block_sum(sum_w, s_wave);
    const float inv_sum_w = (g_sum_w > 0.0f) ? (1.0f / g_sum_w) : 0.0f;

    ValIdx best_draw{-INFINITY, INT_MAX};
    for (int k = tid; k < p.K; k += kThreads) {
      const float sc = load_score(k);
      const float qv = fast_exp2((sc * inv_T - g_max_scaled) * kLog2E) * inv_sum_w;
      const float nv = fmaxf(noise_row[k], kTiny);
      best_draw = better_left(best_draw, ValIdx{qv / nv, k});
      q_row[k] = greedy ? ((k == g_top.idx) ? 1.0f : 0.0f) : qv;
    }
    const ValIdx g_draw = block_argmax_left(best_draw, s_wave, s_widx);
    if (tid == 0) {
      const int choice = greedy ? g_top.idx : g_draw.idx;
      p.tokens_out[static_cast<int64_t>(b) * p.tokens_s0] = p.candidate_ids[row_base + choice];
    }
  }
}

}  // namespace corrector_cand_scores_draw_hip

struct CorrectorCandScoresDrawHipKernel {
  static void run(
      const tvm::ffi::TensorView unary,          // [bs, K] bf16 or fp32
      const tvm::ffi::TensorView cand_w,         // [bs, K, emb] bf16
      const tvm::ffi::TensorView corr,           // [bs, emb] fp32
      const tvm::ffi::TensorView noise,          // [bs, K] fp32
      const tvm::ffi::TensorView temperatures,   // [bs] fp32
      const tvm::ffi::TensorView greedy_mask,    // [bs] uint8
      const tvm::ffi::TensorView candidate_ids,  // [bs, K] int64
      const tvm::ffi::TensorView scores_buf,     // [>= bs * K] fp32
      const tvm::ffi::TensorView arr_buf,        // [>= bs] int32 (zero-init)
      const tvm::ffi::TensorView tokens_out,     // [bs] int64
      const tvm::ffi::TensorView q_out) {        // [bs, K] fp32
    using namespace host;
    namespace k = corrector_cand_scores_draw_hip;
    const int64_t bs = cand_w.size(0);
    const int64_t K = cand_w.size(1);
    const int64_t emb = cand_w.size(2);
    RuntimeCheck(emb > 0 && emb <= k::kMaxEmbLds, "emb must be in (0, 1024]");
    RuntimeCheck(K > 0, "K must be positive");
    RuntimeCheck(unary.stride(1) == 1, "unary unit last stride");
    RuntimeCheck(cand_w.is_contiguous() && corr.is_contiguous() && noise.is_contiguous(), "contiguous");
    RuntimeCheck(
        temperatures.is_contiguous() && greedy_mask.is_contiguous() && candidate_ids.is_contiguous(),
        "sampling inputs contiguous");
    RuntimeCheck(q_out.stride(1) == 1, "q_out unit last stride");
    RuntimeCheck(scores_buf.numel() >= bs * K && arr_buf.numel() >= bs, "scratch too small");
    if (bs == 0) return;

    k::Params p{};
    p.unary = unary.data_ptr();
    p.cand_w = static_cast<const __bf16*>(cand_w.data_ptr());
    p.corr = static_cast<const float*>(corr.data_ptr());
    p.noise = static_cast<const float*>(noise.data_ptr());
    p.temperatures = static_cast<const float*>(temperatures.data_ptr());
    p.greedy_mask = static_cast<const uint8_t*>(greedy_mask.data_ptr());
    p.candidate_ids = static_cast<const int64_t*>(candidate_ids.data_ptr());
    p.scores_buf = static_cast<float*>(scores_buf.data_ptr());
    p.arr_buf = static_cast<int32_t*>(arr_buf.data_ptr());
    p.tokens_out = static_cast<int64_t*>(tokens_out.data_ptr());
    p.q_out = static_cast<float*>(q_out.data_ptr());
    p.unary_s0 = unary.stride(0);
    p.tokens_s0 = tokens_out.stride(0);
    p.q_s0 = q_out.stride(0);
    p.K = static_cast<int>(K);
    p.emb = static_cast<int>(emb);
    p.unary_is_bf16 = (unary.dtype().bits == 16) ? 1 : 0;

    int n_splits = 1;
    if (K >= 256) {
      int target = static_cast<int>(256 / (bs > 0 ? bs : 1));
      if (target > 32) target = 32;
      if (target < 1) target = 1;
      int max_by_k = static_cast<int>(K / 64);
      if (max_by_k < 1) max_by_k = 1;
      n_splits = target < max_by_k ? target : max_by_k;
    }
    const dim3 grid(static_cast<uint32_t>(bs), static_cast<uint32_t>(n_splits));
    LaunchKernel(grid, k::kThreads, cand_w.device())(k::cand_scores_draw_kernel, p);
  }
};

}  // namespace sglang
