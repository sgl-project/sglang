// SPDX-License-Identifier: Apache-2.0
// SM103 CUDA kernel for KDA ReplaySSM exact state fold across all layers.
//
// Design:
//   - Replaces the 1-warp-per-V-tile Triton fold with 1 CTA per (req, hv, layer),
//     eliminating redundant rawk/gk/beta loads and L2-norm/exp recomputation
//     across V tiles.
//   - Compact 12 KiB static shared-memory fast path (kMaxSteps=8; fallback 16)
//     for high CTA residency and non-camping grid(B, HV, num_layers) launch order.
//   - Vectorized 64-bit BF16/FP16 and 128-bit FP32 loads/stores, interleaved
//     warp-butterfly dot reductions, compile-time dead-code elimination when
//     track snapshots are absent, and support for separate ring_indices.
//
// Numerical contract (exact IS_KDA recurrent fold):
//   for t in 0..n_commit-1:
//     k_t = float(rawk[t])
//     if USE_QK_L2NORM: k_t = k_t / sqrtf(sum(k_t^2) + 1e-6f)
//     g_t = expf(gk[t])
//     h[v, :] *= g_t
//     dot_v   = sum_k(h[v, k] * k_t[k])
//     dv      = (float(rawv[t, v]) - dot_v) * beta[t]
//     h[v, :] = fmaf(k_t, dv, h[v, :])
//     if HAS_TRACK && t == track_step && track_idx > null_block_id:
//       h0[layer, track_idx, hv, v, :] = h[v, :]
//   h0[layer, state_idx, hv, v, :] = h[v, :]

#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace {

constexpr int kDimK = 128;
constexpr int kDimV = 128;

template <typename T>
__device__ __forceinline__ float4 load4_to_fp32(const T* ptr);

template <>
__device__ __forceinline__ float4 load4_to_fp32<float>(const float* ptr) {
  return *reinterpret_cast<const float4*>(ptr);
}

template <>
__device__ __forceinline__ float4 load4_to_fp32<__nv_bfloat16>(const __nv_bfloat16* ptr) {
  uint2 raw = *reinterpret_cast<const uint2*>(ptr);
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
  float2 f0 = __bfloat1622float2(b2[0]);
  float2 f1 = __bfloat1622float2(b2[1]);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

template <>
__device__ __forceinline__ float4 load4_to_fp32<__half>(const __half* ptr) {
  uint2 raw = *reinterpret_cast<const uint2*>(ptr);
  const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
  float2 f0 = __half22float2(h2[0]);
  float2 f1 = __half22float2(h2[1]);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

__device__ __forceinline__ float subwarp8_reduce_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

template <bool kStreaming>
__device__ __forceinline__ float4 ld_h_f4(const float* ptr) {
  if constexpr (kStreaming) {
    float4 out;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(out.x), "=f"(out.y), "=f"(out.z), "=f"(out.w)
                 : "l"(ptr));
    return out;
  } else {
    return *reinterpret_cast<const float4*>(ptr);
  }
}

template <bool kStreaming>
__device__ __forceinline__ void st_h_f4(float* ptr, float4 val) {
  if constexpr (kStreaming) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w));
  } else {
    *reinterpret_cast<float4*>(ptr) = val;
  }
}

template <typename IdxT>
__device__ __forceinline__ int64_t load_idx(const void* ptr, int64_t off) {
  return static_cast<int64_t>(reinterpret_cast<const IdxT*>(ptr)[off]);
}

// ---------------------------------------------------------------------------
// Kernel A: Full-warp (32 threads/row) fold kernel
//   kMode:
//     0 = standard (shared-memory k/g, kRowsPerIter rows/iter)
//     1 = register-pinned k_reg[6]/g_reg[6] for n_commit <= 6
//     2 = double-buffered h_next prefetch across V iterations
//     3 = streaming cs loads/stores + __expf
// ---------------------------------------------------------------------------
template <
    typename KV_T,
    typename IdxT,
    int kMaxSteps,
    int kNumWarps,
    int kRowsPerIter,
    int kMode,
    bool kHasTrack>
__global__ __launch_bounds__(kNumWarps * 32) void kda_fold_warp32_sm103_kernel(
    float* __restrict__ h0,
    const KV_T* __restrict__ rawv_cache,
    const KV_T* __restrict__ rawk_cache,
    const float* __restrict__ gk_cache,
    const float* __restrict__ beta_cache,
    const void* __restrict__ ssm_state_indices,
    const void* __restrict__ accept_lens,
    const void* __restrict__ track_indices,
    const void* __restrict__ steps_to_track,
    const void* __restrict__ ring_indices,
    int64_t stride_state_slot,
    int64_t stride_rawv_slot,
    int64_t stride_rawk_slot,
    int64_t stride_gk_slot,
    int64_t stride_beta_slot,
    int64_t stride_state_layer,
    int64_t stride_rawv_layer,
    int64_t stride_rawk_layer,
    int64_t stride_gk_layer,
    int64_t stride_beta_layer,
    int64_t stride_indices,
    int64_t stride_accept,
    int64_t stride_track,
    int64_t stride_steps,
    int64_t stride_ring,
    int H,
    int HV,
    int max_cache_len,
    int64_t null_block_id,
    bool use_l2norm,
    bool separate_ring) {
  static_assert(kDimV % (kNumWarps * kRowsPerIter) == 0);
  constexpr int kIters = kDimV / (kNumWarps * kRowsPerIter);
  constexpr bool kStreaming = (kMode == 3);

  // Non-camping launch order: blockIdx.x = req, blockIdx.y = hv, blockIdx.z = layer
  const int i_n = static_cast<int>(blockIdx.x);
  const int i_hv = static_cast<int>(blockIdx.y);
  const int64_t i_layer = static_cast<int64_t>(blockIdx.z);

  const int64_t state_idx = load_idx<IdxT>(ssm_state_indices, i_n * stride_indices);
  if (state_idx <= null_block_id) return;

  int64_t ring_idx = state_idx;
  if (separate_ring) {
    ring_idx = load_idx<IdxT>(ring_indices, i_n * stride_ring);
    if (ring_idx < 0) return;
  }

  const int n_commit = static_cast<int>(load_idx<IdxT>(accept_lens, i_n * stride_accept));
  if (n_commit <= 0) return;

  int64_t track_idx = null_block_id;
  int track_step = -1;
  if constexpr (kHasTrack) {
    track_idx = load_idx<IdxT>(track_indices, i_n * stride_track);
    track_step = static_cast<int>(load_idx<IdxT>(steps_to_track, i_n * stride_steps));
  }

  const int i_h = i_hv / (HV / H);
  const int warp_id = static_cast<int>(threadIdx.x >> 5);
  const int lane_id = static_cast<int>(threadIdx.x & 31);
  const int k_base = lane_id * 4;

  // Static SMEM: kMaxSteps=8 -> 3 * 8 * 128 * 4 + 32 = 12,320 B (12.0 KiB)
  __shared__ float smem_k[kMaxSteps][kDimK];
  __shared__ float smem_g[kMaxSteps][kDimK];
  __shared__ float smem_v[kMaxSteps][kDimV];
  __shared__ float smem_beta[kMaxSteps];

  const KV_T* rawk_base =
      rawk_cache + i_layer * stride_rawk_layer + ring_idx * stride_rawk_slot +
      static_cast<int64_t>(i_h) * max_cache_len * kDimK;
  const KV_T* rawv_base =
      rawv_cache + i_layer * stride_rawv_layer + ring_idx * stride_rawv_slot +
      static_cast<int64_t>(i_hv) * max_cache_len * kDimV;
  const float* gk_base =
      gk_cache + i_layer * stride_gk_layer + ring_idx * stride_gk_slot +
      static_cast<int64_t>(i_hv) * max_cache_len * kDimK;
  const float* beta_base =
      beta_cache + i_layer * stride_beta_layer + ring_idx * stride_beta_slot +
      static_cast<int64_t>(i_hv) * max_cache_len;

  // Cooperative staging with vectorized 64-bit BF16/FP16 or 128-bit FP32 loads
  for (int t = warp_id; t < n_commit; t += kNumWarps) {
    float4 kv = load4_to_fp32<KV_T>(&rawk_base[t * kDimK + k_base]);
    if (use_l2norm) {
      float sq = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
      sq = warp_reduce_sum(sq);
      float denom = sqrtf(sq + 1e-6f);
      kv.x /= denom;
      kv.y /= denom;
      kv.z /= denom;
      kv.w /= denom;
    }
    *reinterpret_cast<float4*>(&smem_k[t][k_base]) = kv;

    float4 gv = *reinterpret_cast<const float4*>(&gk_base[t * kDimK + k_base]);
    if constexpr (kStreaming) {
      gv.x = __expf(gv.x);
      gv.y = __expf(gv.y);
      gv.z = __expf(gv.z);
      gv.w = __expf(gv.w);
    } else {
      gv.x = expf(gv.x);
      gv.y = expf(gv.y);
      gv.z = expf(gv.z);
      gv.w = expf(gv.w);
    }
    *reinterpret_cast<float4*>(&smem_g[t][k_base]) = gv;

    float4 vv = load4_to_fp32<KV_T>(&rawv_base[t * kDimV + k_base]);
    *reinterpret_cast<float4*>(&smem_v[t][k_base]) = vv;

    if (lane_id == 0) {
      smem_beta[t] = beta_base[t];
    }
  }

  __syncthreads();

  float* h0_head =
      h0 + i_layer * stride_state_layer + state_idx * stride_state_slot +
      static_cast<int64_t>(i_hv) * (kDimV * kDimK);

  float* track_head = nullptr;
  const bool do_track =
      kHasTrack && (track_idx > null_block_id) && (track_step >= 0) && (track_step < n_commit);
  if constexpr (kHasTrack) {
    if (do_track) {
      track_head =
          h0 + i_layer * stride_state_layer + track_idx * stride_state_slot +
          static_cast<int64_t>(i_hv) * (kDimV * kDimK);
    }
  }

  if constexpr (kMode == 1) {
    // Register-pinned k_reg[6], g_reg[6], beta_reg[6] for n_commit <= 6
    if (n_commit <= 6) {
      float4 k_reg[6];
      float4 g_reg[6];
      float b_reg[6];
      #pragma unroll
      for (int t = 0; t < 6; ++t) {
        if (t < n_commit) {
          k_reg[t] = *reinterpret_cast<const float4*>(&smem_k[t][k_base]);
          g_reg[t] = *reinterpret_cast<const float4*>(&smem_g[t][k_base]);
          b_reg[t] = smem_beta[t];
        }
      }

      #pragma unroll
      for (int it = 0; it < kIters; ++it) {
        const int lv_base = (it * kNumWarps + warp_id) * kRowsPerIter;
        float4 h[kRowsPerIter];
        #pragma unroll
        for (int r = 0; r < kRowsPerIter; ++r) {
          h[r] = ld_h_f4<false>(&h0_head[(lv_base + r) * kDimK + k_base]);
        }

        #pragma unroll
        for (int t = 0; t < 6; ++t) {
          if (t < n_commit) {
            const float4 kv = k_reg[t];
            const float4 gv = g_reg[t];
            const float beta_t = b_reg[t];

            float dots[kRowsPerIter];
            #pragma unroll
            for (int r = 0; r < kRowsPerIter; ++r) {
              h[r].x *= gv.x;
              h[r].y *= gv.y;
              h[r].z *= gv.z;
              h[r].w *= gv.w;
              dots[r] = fmaf(h[r].x, kv.x, fmaf(h[r].y, kv.y, fmaf(h[r].z, kv.z, h[r].w * kv.w)));
            }

            #pragma unroll
            for (int offset = 16; offset >= 1; offset >>= 1) {
              #pragma unroll
              for (int r = 0; r < kRowsPerIter; ++r) {
                dots[r] += __shfl_xor_sync(0xffffffffu, dots[r], offset);
              }
            }

            #pragma unroll
            for (int r = 0; r < kRowsPerIter; ++r) {
              const float dv = (smem_v[t][lv_base + r] - dots[r]) * beta_t;
              h[r].x = fmaf(kv.x, dv, h[r].x);
              h[r].y = fmaf(kv.y, dv, h[r].y);
              h[r].z = fmaf(kv.z, dv, h[r].z);
              h[r].w = fmaf(kv.w, dv, h[r].w);
            }

            if constexpr (kHasTrack) {
              if (do_track && t == track_step) {
                #pragma unroll
                for (int r = 0; r < kRowsPerIter; ++r) {
                  st_h_f4<false>(&track_head[(lv_base + r) * kDimK + k_base], h[r]);
                }
              }
            }
          }
        }

        #pragma unroll
        for (int r = 0; r < kRowsPerIter; ++r) {
          st_h_f4<false>(&h0_head[(lv_base + r) * kDimK + k_base], h[r]);
        }
      }
      return;
    }
  }

  if constexpr (kMode == 2 && kIters > 1) {
    // Double-buffered h_next prefetch across V iterations
    float4 h_cur[kRowsPerIter];
    {
      const int lv0 = warp_id * kRowsPerIter;
      #pragma unroll
      for (int r = 0; r < kRowsPerIter; ++r) {
        h_cur[r] = ld_h_f4<false>(&h0_head[(lv0 + r) * kDimK + k_base]);
      }
    }

    #pragma unroll
    for (int it = 0; it < kIters; ++it) {
      const int lv_base = (it * kNumWarps + warp_id) * kRowsPerIter;
      float4 h_next[kRowsPerIter];
      if (it + 1 < kIters) {
        const int lv_nxt = ((it + 1) * kNumWarps + warp_id) * kRowsPerIter;
        #pragma unroll
        for (int r = 0; r < kRowsPerIter; ++r) {
          h_next[r] = ld_h_f4<false>(&h0_head[(lv_nxt + r) * kDimK + k_base]);
        }
      }

      for (int t = 0; t < n_commit; ++t) {
        const float4 kv = *reinterpret_cast<const float4*>(&smem_k[t][k_base]);
        const float4 gv = *reinterpret_cast<const float4*>(&smem_g[t][k_base]);
        const float beta_t = smem_beta[t];

        float dots[kRowsPerIter];
        #pragma unroll
        for (int r = 0; r < kRowsPerIter; ++r) {
          h_cur[r].x *= gv.x;
          h_cur[r].y *= gv.y;
          h_cur[r].z *= gv.z;
          h_cur[r].w *= gv.w;
          dots[r] = fmaf(h_cur[r].x, kv.x, fmaf(h_cur[r].y, kv.y, fmaf(h_cur[r].z, kv.z, h_cur[r].w * kv.w)));
        }

        #pragma unroll
        for (int offset = 16; offset >= 1; offset >>= 1) {
          #pragma unroll
          for (int r = 0; r < kRowsPerIter; ++r) {
            dots[r] += __shfl_xor_sync(0xffffffffu, dots[r], offset);
          }
        }

        #pragma unroll
        for (int r = 0; r < kRowsPerIter; ++r) {
          const float dv = (smem_v[t][lv_base + r] - dots[r]) * beta_t;
          h_cur[r].x = fmaf(kv.x, dv, h_cur[r].x);
          h_cur[r].y = fmaf(kv.y, dv, h_cur[r].y);
          h_cur[r].z = fmaf(kv.z, dv, h_cur[r].z);
          h_cur[r].w = fmaf(kv.w, dv, h_cur[r].w);
        }

        if constexpr (kHasTrack) {
          if (do_track && t == track_step) {
            #pragma unroll
            for (int r = 0; r < kRowsPerIter; ++r) {
              st_h_f4<false>(&track_head[(lv_base + r) * kDimK + k_base], h_cur[r]);
            }
          }
        }
      }

      #pragma unroll
      for (int r = 0; r < kRowsPerIter; ++r) {
        st_h_f4<false>(&h0_head[(lv_base + r) * kDimK + k_base], h_cur[r]);
        if (it + 1 < kIters) {
          h_cur[r] = h_next[r];
        }
      }
    }
    return;
  }

  // Standard / Streaming path (kMode == 0 or 3, or fallback n_commit > 6)
  #pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int lv_base = (it * kNumWarps + warp_id) * kRowsPerIter;
    float4 h[kRowsPerIter];
    #pragma unroll
    for (int r = 0; r < kRowsPerIter; ++r) {
      h[r] = ld_h_f4<kStreaming>(&h0_head[(lv_base + r) * kDimK + k_base]);
    }

    for (int t = 0; t < n_commit; ++t) {
      const float4 kv = *reinterpret_cast<const float4*>(&smem_k[t][k_base]);
      const float4 gv = *reinterpret_cast<const float4*>(&smem_g[t][k_base]);
      const float beta_t = smem_beta[t];

      float dots[kRowsPerIter];
      #pragma unroll
      for (int r = 0; r < kRowsPerIter; ++r) {
        h[r].x *= gv.x;
        h[r].y *= gv.y;
        h[r].z *= gv.z;
        h[r].w *= gv.w;
        dots[r] = fmaf(h[r].x, kv.x, fmaf(h[r].y, kv.y, fmaf(h[r].z, kv.z, h[r].w * kv.w)));
      }

      #pragma unroll
      for (int offset = 16; offset >= 1; offset >>= 1) {
        #pragma unroll
        for (int r = 0; r < kRowsPerIter; ++r) {
          dots[r] += __shfl_xor_sync(0xffffffffu, dots[r], offset);
        }
      }

      #pragma unroll
      for (int r = 0; r < kRowsPerIter; ++r) {
        const float dv = (smem_v[t][lv_base + r] - dots[r]) * beta_t;
        h[r].x = fmaf(kv.x, dv, h[r].x);
        h[r].y = fmaf(kv.y, dv, h[r].y);
        h[r].z = fmaf(kv.z, dv, h[r].z);
        h[r].w = fmaf(kv.w, dv, h[r].w);
      }

      if constexpr (kHasTrack) {
        if (do_track && t == track_step) {
          #pragma unroll
          for (int r = 0; r < kRowsPerIter; ++r) {
            st_h_f4<kStreaming>(&track_head[(lv_base + r) * kDimK + k_base], h[r]);
          }
        }
      }
    }

    #pragma unroll
    for (int r = 0; r < kRowsPerIter; ++r) {
      st_h_f4<kStreaming>(&h0_head[(lv_base + r) * kDimK + k_base], h[r]);
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel B: 12 KiB SMEM 8-threads/row sub-warp kernel
// ---------------------------------------------------------------------------
template <
    typename KV_T,
    typename IdxT,
    int kMaxSteps,
    int kNumWarps,
    bool kHasTrack>
__global__ __launch_bounds__(kNumWarps * 32) void kda_fold_subwarp8_sm103_kernel(
    float* __restrict__ h0,
    const KV_T* __restrict__ rawv_cache,
    const KV_T* __restrict__ rawk_cache,
    const float* __restrict__ gk_cache,
    const float* __restrict__ beta_cache,
    const void* __restrict__ ssm_state_indices,
    const void* __restrict__ accept_lens,
    const void* __restrict__ track_indices,
    const void* __restrict__ steps_to_track,
    const void* __restrict__ ring_indices,
    int64_t stride_state_slot,
    int64_t stride_rawv_slot,
    int64_t stride_rawk_slot,
    int64_t stride_gk_slot,
    int64_t stride_beta_slot,
    int64_t stride_state_layer,
    int64_t stride_rawv_layer,
    int64_t stride_rawk_layer,
    int64_t stride_gk_layer,
    int64_t stride_beta_layer,
    int64_t stride_indices,
    int64_t stride_accept,
    int64_t stride_track,
    int64_t stride_steps,
    int64_t stride_ring,
    int H,
    int HV,
    int max_cache_len,
    int64_t null_block_id,
    bool use_l2norm,
    bool separate_ring) {
  constexpr int kRowsPerIter = kNumWarps * 4;
  constexpr int kIters = kDimV / kRowsPerIter;

  const int i_n = static_cast<int>(blockIdx.x);
  const int i_hv = static_cast<int>(blockIdx.y);
  const int64_t i_layer = static_cast<int64_t>(blockIdx.z);

  const int64_t state_idx = load_idx<IdxT>(ssm_state_indices, i_n * stride_indices);
  if (state_idx <= null_block_id) return;

  int64_t ring_idx = state_idx;
  if (separate_ring) {
    ring_idx = load_idx<IdxT>(ring_indices, i_n * stride_ring);
    if (ring_idx < 0) return;
  }

  const int n_commit = static_cast<int>(load_idx<IdxT>(accept_lens, i_n * stride_accept));
  if (n_commit <= 0) return;

  int64_t track_idx = null_block_id;
  int track_step = -1;
  if constexpr (kHasTrack) {
    track_idx = load_idx<IdxT>(track_indices, i_n * stride_track);
    track_step = static_cast<int>(load_idx<IdxT>(steps_to_track, i_n * stride_steps));
  }

  const int i_h = i_hv / (HV / H);
  const int warp_id = static_cast<int>(threadIdx.x >> 5);
  const int lane_id = static_cast<int>(threadIdx.x & 31);
  const int k_stage_base = lane_id * 4;

  __shared__ float smem_k[kMaxSteps][kDimK];
  __shared__ float smem_g[kMaxSteps][kDimK];
  __shared__ float smem_v[kMaxSteps][kDimV];
  __shared__ float smem_beta[kMaxSteps];

  const KV_T* rawk_base =
      rawk_cache + i_layer * stride_rawk_layer + ring_idx * stride_rawk_slot +
      static_cast<int64_t>(i_h) * max_cache_len * kDimK;
  const KV_T* rawv_base =
      rawv_cache + i_layer * stride_rawv_layer + ring_idx * stride_rawv_slot +
      static_cast<int64_t>(i_hv) * max_cache_len * kDimV;
  const float* gk_base =
      gk_cache + i_layer * stride_gk_layer + ring_idx * stride_gk_slot +
      static_cast<int64_t>(i_hv) * max_cache_len * kDimK;
  const float* beta_base =
      beta_cache + i_layer * stride_beta_layer + ring_idx * stride_beta_slot +
      static_cast<int64_t>(i_hv) * max_cache_len;

  for (int t = warp_id; t < n_commit; t += kNumWarps) {
    float4 kv = load4_to_fp32<KV_T>(&rawk_base[t * kDimK + k_stage_base]);
    if (use_l2norm) {
      float sq = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
      sq = warp_reduce_sum(sq);
      float denom = sqrtf(sq + 1e-6f);
      kv.x /= denom;
      kv.y /= denom;
      kv.z /= denom;
      kv.w /= denom;
    }
    *reinterpret_cast<float4*>(&smem_k[t][k_stage_base]) = kv;

    float4 gv = *reinterpret_cast<const float4*>(&gk_base[t * kDimK + k_stage_base]);
    gv.x = expf(gv.x);
    gv.y = expf(gv.y);
    gv.z = expf(gv.z);
    gv.w = expf(gv.w);
    *reinterpret_cast<float4*>(&smem_g[t][k_stage_base]) = gv;

    float4 vv = load4_to_fp32<KV_T>(&rawv_base[t * kDimV + k_stage_base]);
    *reinterpret_cast<float4*>(&smem_v[t][k_stage_base]) = vv;

    if (lane_id == 0) smem_beta[t] = beta_base[t];
  }
  __syncthreads();

  float* h0_head =
      h0 + i_layer * stride_state_layer + state_idx * stride_state_slot +
      static_cast<int64_t>(i_hv) * (kDimV * kDimK);

  float* track_head = nullptr;
  const bool do_track =
      kHasTrack && (track_idx > null_block_id) && (track_step >= 0) && (track_step < n_commit);
  if constexpr (kHasTrack) {
    if (do_track) {
      track_head =
          h0 + i_layer * stride_state_layer + track_idx * stride_state_slot +
          static_cast<int64_t>(i_hv) * (kDimV * kDimK);
    }
  }

  const int g_lane = lane_id & 7;
  const int g_row = lane_id >> 3;
  const int row_base = warp_id * 4 + g_row;

  #pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int v_row = it * kRowsPerIter + row_base;
    float* row_ptr = h0_head + static_cast<int64_t>(v_row) * kDimK;
    float4 h0v = *reinterpret_cast<const float4*>(row_ptr + (0 * 8 + g_lane) * 4);
    float4 h1v = *reinterpret_cast<const float4*>(row_ptr + (1 * 8 + g_lane) * 4);
    float4 h2v = *reinterpret_cast<const float4*>(row_ptr + (2 * 8 + g_lane) * 4);
    float4 h3v = *reinterpret_cast<const float4*>(row_ptr + (3 * 8 + g_lane) * 4);

    for (int t = 0; t < n_commit; ++t) {
      const float4 k0 = *reinterpret_cast<const float4*>(&smem_k[t][(0 * 8 + g_lane) * 4]);
      const float4 g0 = *reinterpret_cast<const float4*>(&smem_g[t][(0 * 8 + g_lane) * 4]);
      const float4 k1 = *reinterpret_cast<const float4*>(&smem_k[t][(1 * 8 + g_lane) * 4]);
      const float4 g1 = *reinterpret_cast<const float4*>(&smem_g[t][(1 * 8 + g_lane) * 4]);
      const float4 k2 = *reinterpret_cast<const float4*>(&smem_k[t][(2 * 8 + g_lane) * 4]);
      const float4 g2 = *reinterpret_cast<const float4*>(&smem_g[t][(2 * 8 + g_lane) * 4]);
      const float4 k3 = *reinterpret_cast<const float4*>(&smem_k[t][(3 * 8 + g_lane) * 4]);
      const float4 g3 = *reinterpret_cast<const float4*>(&smem_g[t][(3 * 8 + g_lane) * 4]);

      h0v.x *= g0.x; h0v.y *= g0.y; h0v.z *= g0.z; h0v.w *= g0.w;
      h1v.x *= g1.x; h1v.y *= g1.y; h1v.z *= g1.z; h1v.w *= g1.w;
      h2v.x *= g2.x; h2v.y *= g2.y; h2v.z *= g2.z; h2v.w *= g2.w;
      h3v.x *= g3.x; h3v.y *= g3.y; h3v.z *= g3.z; h3v.w *= g3.w;

      float dot = fmaf(h0v.x, k0.x, fmaf(h0v.y, k0.y, fmaf(h0v.z, k0.z, h0v.w * k0.w)));
      dot = fmaf(h1v.x, k1.x, fmaf(h1v.y, k1.y, fmaf(h1v.z, k1.z, fmaf(h1v.w, k1.w, dot))));
      dot = fmaf(h2v.x, k2.x, fmaf(h2v.y, k2.y, fmaf(h2v.z, k2.z, fmaf(h2v.w, k2.w, dot))));
      dot = fmaf(h3v.x, k3.x, fmaf(h3v.y, k3.y, fmaf(h3v.z, k3.z, fmaf(h3v.w, k3.w, dot))));

      dot = subwarp8_reduce_sum(dot);
      const float dv = (smem_v[t][v_row] - dot) * smem_beta[t];

      h0v.x = fmaf(k0.x, dv, h0v.x); h0v.y = fmaf(k0.y, dv, h0v.y); h0v.z = fmaf(k0.z, dv, h0v.z); h0v.w = fmaf(k0.w, dv, h0v.w);
      h1v.x = fmaf(k1.x, dv, h1v.x); h1v.y = fmaf(k1.y, dv, h1v.y); h1v.z = fmaf(k1.z, dv, h1v.z); h1v.w = fmaf(k1.w, dv, h1v.w);
      h2v.x = fmaf(k2.x, dv, h2v.x); h2v.y = fmaf(k2.y, dv, h2v.y); h2v.z = fmaf(k2.z, dv, h2v.z); h2v.w = fmaf(k2.w, dv, h2v.w);
      h3v.x = fmaf(k3.x, dv, h3v.x); h3v.y = fmaf(k3.y, dv, h3v.y); h3v.z = fmaf(k3.z, dv, h3v.z); h3v.w = fmaf(k3.w, dv, h3v.w);

      if constexpr (kHasTrack) {
        if (do_track && t == track_step) {
          float* trk_ptr = track_head + static_cast<int64_t>(v_row) * kDimK;
          *reinterpret_cast<float4*>(trk_ptr + (0 * 8 + g_lane) * 4) = h0v;
          *reinterpret_cast<float4*>(trk_ptr + (1 * 8 + g_lane) * 4) = h1v;
          *reinterpret_cast<float4*>(trk_ptr + (2 * 8 + g_lane) * 4) = h2v;
          *reinterpret_cast<float4*>(trk_ptr + (3 * 8 + g_lane) * 4) = h3v;
        }
      }
    }

    *reinterpret_cast<float4*>(row_ptr + (0 * 8 + g_lane) * 4) = h0v;
    *reinterpret_cast<float4*>(row_ptr + (1 * 8 + g_lane) * 4) = h1v;
    *reinterpret_cast<float4*>(row_ptr + (2 * 8 + g_lane) * 4) = h2v;
    *reinterpret_cast<float4*>(row_ptr + (3 * 8 + g_lane) * 4) = h3v;
  }
}

template <typename KV_T, typename IdxT, int kMaxSteps>
void dispatch_variant_ms(
    int variant,
    float* h0,
    const KV_T* rawv,
    const KV_T* rawk,
    const float* gk,
    const float* beta,
    const void* ssm_idx,
    const void* acc_lens,
    const void* track_idx,
    const void* track_steps,
    const void* ring_idx,
    int64_t stride_state_slot,
    int64_t stride_rawv_slot,
    int64_t stride_rawk_slot,
    int64_t stride_gk_slot,
    int64_t stride_beta_slot,
    int64_t stride_state_layer,
    int64_t stride_rawv_layer,
    int64_t stride_rawk_layer,
    int64_t stride_gk_layer,
    int64_t stride_beta_layer,
    int64_t stride_indices,
    int64_t stride_accept,
    int64_t stride_track,
    int64_t stride_steps,
    int64_t stride_ring,
    int num_layers,
    int B,
    int H,
    int HV,
    int max_cache_len,
    int64_t null_block_id,
    bool use_l2norm,
    bool has_track,
    bool separate_ring,
    cudaStream_t stream) {
  dim3 grid(B, HV, num_layers);

  auto launch_w32 = [&](auto warps_c, auto rows_c, auto mode_c) {
    constexpr int W = decltype(warps_c)::value;
    constexpr int R = decltype(rows_c)::value;
    constexpr int M = decltype(mode_c)::value;
    dim3 block(W * 32);
    if (has_track) {
      kda_fold_warp32_sm103_kernel<KV_T, IdxT, kMaxSteps, W, R, M, true>
          <<<grid, block, 0, stream>>>(
              h0, rawv, rawk, gk, beta, ssm_idx, acc_lens, track_idx, track_steps, ring_idx,
              stride_state_slot, stride_rawv_slot, stride_rawk_slot, stride_gk_slot, stride_beta_slot,
              stride_state_layer, stride_rawv_layer, stride_rawk_layer, stride_gk_layer, stride_beta_layer,
              stride_indices, stride_accept, stride_track, stride_steps, stride_ring,
              H, HV, max_cache_len, null_block_id, use_l2norm, separate_ring);
    } else {
      kda_fold_warp32_sm103_kernel<KV_T, IdxT, kMaxSteps, W, R, M, false>
          <<<grid, block, 0, stream>>>(
              h0, rawv, rawk, gk, beta, ssm_idx, acc_lens, track_idx, track_steps, ring_idx,
              stride_state_slot, stride_rawv_slot, stride_rawk_slot, stride_gk_slot, stride_beta_slot,
              stride_state_layer, stride_rawv_layer, stride_rawk_layer, stride_gk_layer, stride_beta_layer,
              stride_indices, stride_accept, stride_track, stride_steps, stride_ring,
              H, HV, max_cache_len, null_block_id, use_l2norm, separate_ring);
    }
  };

  auto launch_sub8 = [&](auto warps_c) {
    constexpr int W = decltype(warps_c)::value;
    dim3 block(W * 32);
    if (has_track) {
      kda_fold_subwarp8_sm103_kernel<KV_T, IdxT, kMaxSteps, W, true>
          <<<grid, block, 0, stream>>>(
              h0, rawv, rawk, gk, beta, ssm_idx, acc_lens, track_idx, track_steps, ring_idx,
              stride_state_slot, stride_rawv_slot, stride_rawk_slot, stride_gk_slot, stride_beta_slot,
              stride_state_layer, stride_rawv_layer, stride_rawk_layer, stride_gk_layer, stride_beta_layer,
              stride_indices, stride_accept, stride_track, stride_steps, stride_ring,
              H, HV, max_cache_len, null_block_id, use_l2norm, separate_ring);
    } else {
      kda_fold_subwarp8_sm103_kernel<KV_T, IdxT, kMaxSteps, W, false>
          <<<grid, block, 0, stream>>>(
              h0, rawv, rawk, gk, beta, ssm_idx, acc_lens, track_idx, track_steps, ring_idx,
              stride_state_slot, stride_rawv_slot, stride_rawk_slot, stride_gk_slot, stride_beta_slot,
              stride_state_layer, stride_rawv_layer, stride_rawk_layer, stride_gk_layer, stride_beta_layer,
              stride_indices, stride_accept, stride_track, stride_steps, stride_ring,
              H, HV, max_cache_len, null_block_id, use_l2norm, separate_ring);
    }
  };

  // Variants (all using 12 KiB SMEM for max_cache_len <= 8, grid(B, HV, L)):
  //   0: 32t/row, 8 warps, 2 rows/iter, standard
  //   1: 32t/row, 8 warps, 4 rows/iter, standard
  //   2: 32t/row, 4 warps, 2 rows/iter, standard
  //   3: 32t/row, 4 warps, 4 rows/iter, standard
  //   4: 32t/row, 4 warps, 4 rows/iter, streaming cs loads/stores + __expf (default)
  //   5: 8t/row sub-warp, 8 warps, 12 KiB SMEM
  //   6: 32t/row, 8 warps, 4 rows/iter, streaming cs loads/stores + __expf
  if constexpr (kMaxSteps == 16) {
    launch_w32(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 0>{});
    return;
  }
  switch (variant) {
    case 0: launch_w32(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 0>{}); break;
    case 1: launch_w32(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 0>{}); break;
    case 2: launch_w32(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 0>{}); break;
    case 3: launch_w32(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 0>{}); break;
    case 4: launch_w32(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 3>{}); break;
    case 5: launch_sub8(std::integral_constant<int, 8>{}); break;
    case 6: launch_w32(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 3>{}); break;
    default: launch_w32(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 0>{}); break;
  }
}

}  // namespace

void kda_replayssm_fold_sm103_run(
    torch::Tensor checkpoint_state,
    torch::Tensor rawv_cache,
    torch::Tensor rawk_cache,
    torch::Tensor gk_cache,
    torch::Tensor beta_cache,
    torch::Tensor ssm_state_indices,
    torch::Tensor accept_lens,
    c10::optional<torch::Tensor> mamba_track_indices,
    c10::optional<torch::Tensor> mamba_steps_to_track,
    c10::optional<torch::Tensor> ring_indices,
    int64_t max_cache_len,
    int64_t num_k_heads,
    int64_t null_block_id,
    bool use_qk_l2norm,
    int64_t variant) {
  TORCH_CHECK(checkpoint_state.is_cuda(), "checkpoint_state must be CUDA");
  TORCH_CHECK(checkpoint_state.scalar_type() == torch::kFloat32, "checkpoint_state must be fp32");
  TORCH_CHECK(gk_cache.scalar_type() == torch::kFloat32, "gk_cache must be fp32");
  TORCH_CHECK(beta_cache.scalar_type() == torch::kFloat32, "beta_cache must be fp32");
  TORCH_CHECK(rawv_cache.scalar_type() == rawk_cache.scalar_type(), "rawv/rawk dtype mismatch");
  TORCH_CHECK(max_cache_len <= 16, "max_cache_len > 16 not supported");

  const int num_layers = static_cast<int>(checkpoint_state.size(0));
  const int HV = static_cast<int>(checkpoint_state.size(2));
  const int V = static_cast<int>(checkpoint_state.size(3));
  const int K = static_cast<int>(checkpoint_state.size(4));
  const int B = static_cast<int>(ssm_state_indices.size(0));
  TORCH_CHECK(K == kDimK && V == kDimV, "Expected K=V=128");
  if (B == 0 || num_layers == 0) return;

  const bool has_track =
      mamba_track_indices.has_value() && mamba_steps_to_track.has_value() &&
      mamba_track_indices.value().defined() && mamba_steps_to_track.value().defined();
  const bool separate_ring = ring_indices.has_value() && ring_indices.value().defined();

  const void* track_ptr = has_track ? mamba_track_indices.value().data_ptr() : nullptr;
  const void* steps_ptr = has_track ? mamba_steps_to_track.value().data_ptr() : nullptr;
  const void* ring_ptr = separate_ring ? ring_indices.value().data_ptr() : nullptr;

  const int64_t stride_track = has_track ? mamba_track_indices.value().stride(0) : 0;
  const int64_t stride_steps = has_track ? mamba_steps_to_track.value().stride(0) : 0;
  const int64_t stride_ring = separate_ring ? ring_indices.value().stride(0) : 0;

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(checkpoint_state.device().index());
  float* h0_ptr = checkpoint_state.data_ptr<float>();
  const float* gk_ptr = gk_cache.data_ptr<float>();
  const float* beta_ptr = beta_cache.data_ptr<float>();

  const bool idx_is_i64 = (ssm_state_indices.scalar_type() == torch::kInt64);
  if (idx_is_i64) {
    TORCH_CHECK(accept_lens.scalar_type() == torch::kInt64);
  } else {
    TORCH_CHECK(ssm_state_indices.scalar_type() == torch::kInt32);
    TORCH_CHECK(accept_lens.scalar_type() == torch::kInt32);
  }

  auto launch_all = [&](auto kv_tag, auto idx_tag) {
    using KV_T = decltype(kv_tag);
    using IdxT = decltype(idx_tag);
    const KV_T* rawv_ptr = reinterpret_cast<const KV_T*>(rawv_cache.data_ptr());
    const KV_T* rawk_ptr = reinterpret_cast<const KV_T*>(rawk_cache.data_ptr());
    if (max_cache_len <= 8) {
      dispatch_variant_ms<KV_T, IdxT, 8>(
          static_cast<int>(variant), h0_ptr, rawv_ptr, rawk_ptr, gk_ptr, beta_ptr,
          ssm_state_indices.data_ptr(), accept_lens.data_ptr(), track_ptr, steps_ptr, ring_ptr,
          checkpoint_state.stride(1), rawv_cache.stride(1), rawk_cache.stride(1),
          gk_cache.stride(1), beta_cache.stride(1),
          checkpoint_state.stride(0), rawv_cache.stride(0), rawk_cache.stride(0),
          gk_cache.stride(0), beta_cache.stride(0),
          ssm_state_indices.stride(0), accept_lens.stride(0), stride_track, stride_steps, stride_ring,
          num_layers, B, static_cast<int>(num_k_heads), HV, static_cast<int>(max_cache_len),
          null_block_id, use_qk_l2norm, has_track, separate_ring, stream);
    } else {
      dispatch_variant_ms<KV_T, IdxT, 16>(
          static_cast<int>(variant), h0_ptr, rawv_ptr, rawk_ptr, gk_ptr, beta_ptr,
          ssm_state_indices.data_ptr(), accept_lens.data_ptr(), track_ptr, steps_ptr, ring_ptr,
          checkpoint_state.stride(1), rawv_cache.stride(1), rawk_cache.stride(1),
          gk_cache.stride(1), beta_cache.stride(1),
          checkpoint_state.stride(0), rawv_cache.stride(0), rawk_cache.stride(0),
          gk_cache.stride(0), beta_cache.stride(0),
          ssm_state_indices.stride(0), accept_lens.stride(0), stride_track, stride_steps, stride_ring,
          num_layers, B, static_cast<int>(num_k_heads), HV, static_cast<int>(max_cache_len),
          null_block_id, use_qk_l2norm, has_track, separate_ring, stream);
    }
  };

  auto dispatch_kv = [&](auto kv_tag) {
    if (idx_is_i64) launch_all(kv_tag, int64_t{});
    else launch_all(kv_tag, int32_t{});
  };

  if (rawv_cache.scalar_type() == torch::kBFloat16) {
    dispatch_kv(__nv_bfloat16{});
  } else if (rawv_cache.scalar_type() == torch::kFloat16) {
    dispatch_kv(__half{});
  } else if (rawv_cache.scalar_type() == torch::kFloat32) {
    dispatch_kv(float{});
  } else {
    TORCH_CHECK(false, "Unsupported rawv/rawk dtype");
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def(
      "kda_replayssm_fold_sm103_run",
      &kda_replayssm_fold_sm103_run,
      "SM103 CUDA KDA ReplaySSM exact fold across all layers");
}
