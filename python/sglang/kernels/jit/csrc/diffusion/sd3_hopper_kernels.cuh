// SPDX-License-Identifier: Apache-2.0
// Fused CUDA kernels for Stable Diffusion 3 / 3.5 MMDiT blocks:
// 1. sd3_layernorm_mod: LayerNorm(x, eps) * (1 + scale) + shift
// 2. sd3_layernorm_dual_mod: single-read LayerNorm -> dual adaLN outputs (SD3.5 dual attention)
// 3. sd3_gated_res_layernorm_mod: res = x + gate * y (+ gate2 * y2), out = LayerNorm(res) * (1 + scale) + shift
// 4. sd3_gated_res_add: out = x + gate * y
// 5. sd3_fused_qkv_rmsnorm_cat: fused QKV split + head RMSNorm + [img, txt] concat into BSHD layout

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace sd3_hopper {

template <typename T>
SGL_DEVICE float to_float(T v);

template <>
SGL_DEVICE float to_float<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

template <>
SGL_DEVICE float to_float<__half>(__half v) {
  return __half2float(v);
}

template <typename T>
SGL_DEVICE T from_float(float v);

template <>
SGL_DEVICE __nv_bfloat16 from_float<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

template <>
SGL_DEVICE __half from_float<__half>(float v) {
  return __float2half_rn(v);
}

struct alignas(16) Vec8 {
  uint4 raw;
};

template <typename T>
SGL_DEVICE void unpack8(const Vec8& v, float out[8]) {
  const T* p = reinterpret_cast<const T*>(&v.raw);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    out[i] = to_float<T>(p[i]);
  }
}

template <typename T>
SGL_DEVICE Vec8 pack8(const float in[8]) {
  Vec8 v;
  T* p = reinterpret_cast<T*>(&v.raw);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    p[i] = from_float<T>(in[i]);
  }
  return v;
}

SGL_DEVICE float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffff, val, offset);
  }
  return val;
}

template <int kThreads>
SGL_DEVICE float block_reduce_sum(float val, float* smem) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  val = warp_reduce_sum(val);
  if (lane == 0) {
    smem[wid] = val;
  }
  __syncthreads();
  constexpr int kWarps = kThreads / 32;
  val = (threadIdx.x < kWarps) ? smem[threadIdx.x] : 0.0f;
  if (wid == 0) {
    val = warp_reduce_sum(val);
  }
  if (threadIdx.x == 0) {
    smem[0] = val;
  }
  __syncthreads();
  const float out = smem[0];
  __syncthreads();
  return out;
}

// ============================================================================
// 1. Fused LayerNorm(x, eps) * (1 + scale) + shift  (and dual-mod variant)
// Supports any D divisible by 8; caches up to 4096 elements in registers (zero 2nd read).
// ============================================================================
template <typename T, int kThreads, bool kDual>
__global__ void sd3_layernorm_mod_kernel(
    const T* __restrict__ x,
    const T* __restrict__ shift1,
    const T* __restrict__ scale1,
    const T* __restrict__ shift2,
    const T* __restrict__ scale2,
    T* __restrict__ out1,
    T* __restrict__ out2,
    int L,
    int D,
    float eps) {
  const int row = blockIdx.x;
  const int b = row / L;
  const int vec_d = D >> 3;
  const Vec8* x_row = reinterpret_cast<const Vec8*>(x + static_cast<int64_t>(row) * D);
  const Vec8* sh1_row = reinterpret_cast<const Vec8*>(shift1 + static_cast<int64_t>(b) * D);
  const Vec8* sc1_row = reinterpret_cast<const Vec8*>(scale1 + static_cast<int64_t>(b) * D);
  Vec8* o1_row = reinterpret_cast<Vec8*>(out1 + static_cast<int64_t>(row) * D);

  const Vec8* sh2_row = kDual ? reinterpret_cast<const Vec8*>(shift2 + static_cast<int64_t>(b) * D) : nullptr;
  const Vec8* sc2_row = kDual ? reinterpret_cast<const Vec8*>(scale2 + static_cast<int64_t>(b) * D) : nullptr;
  Vec8* o2_row = kDual ? reinterpret_cast<Vec8*>(out2 + static_cast<int64_t>(row) * D) : nullptr;

  __shared__ float smem[kThreads / 32];

  if (vec_d <= kThreads * 2) {
    float r0[8], r1[8];
    const int i0 = threadIdx.x;
    const int i1 = threadIdx.x + kThreads;
    float sum = 0.0f;
    if (i0 < vec_d) {
      unpack8<T>(x_row[i0], r0);
#pragma unroll
      for (int k = 0; k < 8; ++k)
        sum += r0[k];
    }
    if (i1 < vec_d) {
      unpack8<T>(x_row[i1], r1);
#pragma unroll
      for (int k = 0; k < 8; ++k)
        sum += r1[k];
    }
    const float mean = block_reduce_sum<kThreads>(sum, smem) / static_cast<float>(D);

    float var_sum = 0.0f;
    if (i0 < vec_d) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float d = r0[k] - mean;
        r0[k] = d;
        var_sum += d * d;
      }
    }
    if (i1 < vec_d) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float d = r1[k] - mean;
        r1[k] = d;
        var_sum += d * d;
      }
    }
    const float inv_std = 1.0f / sqrtf(block_reduce_sum<kThreads>(var_sum, smem) / static_cast<float>(D) + eps);

    auto write_vec = [&](int idx, const float diff[8]) {
      float ln[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        ln[k] = diff[k] * inv_std;
      }
      float sh1[8], sc1[8], y1[8];
      unpack8<T>(sh1_row[idx], sh1);
      unpack8<T>(sc1_row[idx], sc1);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        y1[k] = ln[k] * to_float<T>(from_float<T>(1.0f + sc1[k])) + sh1[k];
      }
      o1_row[idx] = pack8<T>(y1);
      if constexpr (kDual) {
        float sh2[8], sc2[8], y2[8];
        unpack8<T>(sh2_row[idx], sh2);
        unpack8<T>(sc2_row[idx], sc2);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          y2[k] = ln[k] * to_float<T>(from_float<T>(1.0f + sc2[k])) + sh2[k];
        }
        o2_row[idx] = pack8<T>(y2);
      }
    };

    if (i0 < vec_d) write_vec(i0, r0);
    if (i1 < vec_d) write_vec(i1, r1);
    return;
  }

  float sum = 0.0f;
  for (int i = threadIdx.x; i < vec_d; i += kThreads) {
    float v[8];
    unpack8<T>(x_row[i], v);
#pragma unroll
    for (int k = 0; k < 8; ++k)
      sum += v[k];
  }
  const float mean = block_reduce_sum<kThreads>(sum, smem) / static_cast<float>(D);

  float var_sum = 0.0f;
  for (int i = threadIdx.x; i < vec_d; i += kThreads) {
    float v[8];
    unpack8<T>(x_row[i], v);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float d = v[k] - mean;
      var_sum += d * d;
    }
  }
  const float inv_std = 1.0f / sqrtf(block_reduce_sum<kThreads>(var_sum, smem) / static_cast<float>(D) + eps);

  for (int i = threadIdx.x; i < vec_d; i += kThreads) {
    float v[8], sh1[8], sc1[8], y1[8];
    unpack8<T>(x_row[i], v);
    unpack8<T>(sh1_row[i], sh1);
    unpack8<T>(sc1_row[i], sc1);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float ln = (v[k] - mean) * inv_std;
      y1[k] = ln * to_float<T>(from_float<T>(1.0f + sc1[k])) + sh1[k];
    }
    o1_row[i] = pack8<T>(y1);
    if constexpr (kDual) {
      float sh2[8], sc2[8], y2[8];
      unpack8<T>(sh2_row[i], sh2);
      unpack8<T>(sc2_row[i], sc2);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float ln = (v[k] - mean) * inv_std;
        y2[k] = ln * to_float<T>(from_float<T>(1.0f + sc2[k])) + sh2[k];
      }
      o2_row[i] = pack8<T>(y2);
    }
  }
}

// ============================================================================
// 2. Fused Gated Residual + LayerNorm + adaLN Modulation
// ============================================================================
template <typename T, int kThreads, bool kDualAttn>
__global__ void sd3_gated_res_layernorm_mod_kernel(
    const T* __restrict__ x,
    const T* __restrict__ y1,
    const T* __restrict__ gate1,
    const T* __restrict__ y2,
    const T* __restrict__ gate2,
    const T* __restrict__ shift_mlp,
    const T* __restrict__ scale_mlp,
    T* __restrict__ res_out,
    T* __restrict__ norm_out,
    int L,
    int D,
    float eps) {
  const int row = blockIdx.x;
  const int b = row / L;
  const int vec_d = D >> 3;

  const Vec8* x_row = reinterpret_cast<const Vec8*>(x + static_cast<int64_t>(row) * D);
  const Vec8* y1_row = reinterpret_cast<const Vec8*>(y1 + static_cast<int64_t>(row) * D);
  const Vec8* g1_row = reinterpret_cast<const Vec8*>(gate1 + static_cast<int64_t>(b) * D);
  const Vec8* y2_row = kDualAttn ? reinterpret_cast<const Vec8*>(y2 + static_cast<int64_t>(row) * D) : nullptr;
  const Vec8* g2_row = kDualAttn ? reinterpret_cast<const Vec8*>(gate2 + static_cast<int64_t>(b) * D) : nullptr;
  const Vec8* sh_row = reinterpret_cast<const Vec8*>(shift_mlp + static_cast<int64_t>(b) * D);
  const Vec8* sc_row = reinterpret_cast<const Vec8*>(scale_mlp + static_cast<int64_t>(b) * D);

  Vec8* res_row = reinterpret_cast<Vec8*>(res_out + static_cast<int64_t>(row) * D);
  Vec8* out_row = reinterpret_cast<Vec8*>(norm_out + static_cast<int64_t>(row) * D);

  __shared__ float smem[kThreads / 32];

  auto compute_res_vec = [&](int idx, float res_f[8]) {
    float xv[8], y1v[8], g1v[8];
    unpack8<T>(x_row[idx], xv);
    unpack8<T>(y1_row[idx], y1v);
    unpack8<T>(g1_row[idx], g1v);
    float tmp[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float t1 = to_float<T>(from_float<T>(g1v[k] * y1v[k]));
      tmp[k] = to_float<T>(from_float<T>(xv[k] + t1));
    }
    if constexpr (kDualAttn) {
      float y2v[8], g2v[8];
      unpack8<T>(y2_row[idx], y2v);
      unpack8<T>(g2_row[idx], g2v);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float t2 = to_float<T>(from_float<T>(g2v[k] * y2v[k]));
        tmp[k] = to_float<T>(from_float<T>(tmp[k] + t2));
      }
    }
    Vec8 packed = pack8<T>(tmp);
    res_row[idx] = packed;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      res_f[k] = tmp[k];
    }
  };

  if (vec_d <= kThreads * 2) {
    float r0[8], r1[8];
    const int i0 = threadIdx.x;
    const int i1 = threadIdx.x + kThreads;
    float sum = 0.0f;
    if (i0 < vec_d) {
      compute_res_vec(i0, r0);
#pragma unroll
      for (int k = 0; k < 8; ++k)
        sum += r0[k];
    }
    if (i1 < vec_d) {
      compute_res_vec(i1, r1);
#pragma unroll
      for (int k = 0; k < 8; ++k)
        sum += r1[k];
    }
    const float mean = block_reduce_sum<kThreads>(sum, smem) / static_cast<float>(D);

    float var_sum = 0.0f;
    if (i0 < vec_d) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float d = r0[k] - mean;
        r0[k] = d;
        var_sum += d * d;
      }
    }
    if (i1 < vec_d) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float d = r1[k] - mean;
        r1[k] = d;
        var_sum += d * d;
      }
    }
    const float inv_std = 1.0f / sqrtf(block_reduce_sum<kThreads>(var_sum, smem) / static_cast<float>(D) + eps);

    auto write_norm = [&](int idx, const float diff[8]) {
      float sh[8], sc[8], outv[8];
      unpack8<T>(sh_row[idx], sh);
      unpack8<T>(sc_row[idx], sc);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float ln = diff[k] * inv_std;
        outv[k] = ln * to_float<T>(from_float<T>(1.0f + sc[k])) + sh[k];
      }
      out_row[idx] = pack8<T>(outv);
    };

    if (i0 < vec_d) write_norm(i0, r0);
    if (i1 < vec_d) write_norm(i1, r1);
    return;
  }

  float sum = 0.0f;
  for (int i = threadIdx.x; i < vec_d; i += kThreads) {
    float rv[8];
    compute_res_vec(i, rv);
#pragma unroll
    for (int k = 0; k < 8; ++k)
      sum += rv[k];
  }
  const float mean = block_reduce_sum<kThreads>(sum, smem) / static_cast<float>(D);

  float var_sum = 0.0f;
  for (int i = threadIdx.x; i < vec_d; i += kThreads) {
    float rv[8];
    unpack8<T>(res_row[i], rv);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float d = rv[k] - mean;
      var_sum += d * d;
    }
  }
  const float inv_std = 1.0f / sqrtf(block_reduce_sum<kThreads>(var_sum, smem) / static_cast<float>(D) + eps);

  for (int i = threadIdx.x; i < vec_d; i += kThreads) {
    float rv[8], sh[8], sc[8], outv[8];
    unpack8<T>(res_row[i], rv);
    unpack8<T>(sh_row[i], sh);
    unpack8<T>(sc_row[i], sc);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float ln = (rv[k] - mean) * inv_std;
      outv[k] = ln * to_float<T>(from_float<T>(1.0f + sc[k])) + sh[k];
    }
    out_row[i] = pack8<T>(outv);
  }
}

// ============================================================================
// 3. Fused Gated Residual Add: out[b, l, d] = x[b, l, d] + gate[b, d] * y[b, l, d]
// ============================================================================
template <typename T>
__global__ void sd3_gated_res_add_kernel(
    const T* __restrict__ x,
    const T* __restrict__ y,
    const T* __restrict__ gate,
    T* __restrict__ out,
    int L,
    int vec_d,
    int64_t total_vecs) {
  const Vec8* xv = reinterpret_cast<const Vec8*>(x);
  const Vec8* yv = reinterpret_cast<const Vec8*>(y);
  const Vec8* gv = reinterpret_cast<const Vec8*>(gate);
  Vec8* ov = reinterpret_cast<Vec8*>(out);

  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total_vecs;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int d_idx = static_cast<int>(idx % vec_d);
    const int row = static_cast<int>(idx / vec_d);
    const int b = row / L;
    float a[8], c[8], g[8], r[8];
    unpack8<T>(xv[idx], a);
    unpack8<T>(yv[idx], c);
    unpack8<T>(gv[static_cast<int64_t>(b) * vec_d + d_idx], g);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float term = to_float<T>(from_float<T>(g[k] * c[k]));
      r[k] = a[k] + term;
    }
    ov[idx] = pack8<T>(r);
  }
}

// ============================================================================
// 4. Fused QKV Split + Per-Head RMSNorm + [img, txt] Concat into BSHD layout
// ============================================================================
template <typename T, int kHeadDim, bool kHasNorm>
__global__ void sd3_fused_qkv_rmsnorm_cat_kernel(
    const T* __restrict__ img_qkv,
    const T* __restrict__ txt_qkv,
    const T* __restrict__ norm_q_w,
    const T* __restrict__ norm_k_w,
    const T* __restrict__ norm_add_q_w,
    const T* __restrict__ norm_add_k_w,
    T* __restrict__ q_out,
    T* __restrict__ k_out,
    T* __restrict__ v_out,
    int L_img,
    int L_txt,
    int H,
    float eps) {
  constexpr int kWarpsPerBlock = 4;
  constexpr int kElemsPerLane = kHeadDim / 32;

  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int h = static_cast<int>(blockIdx.y) * kWarpsPerBlock + wid;
  if (h >= H) return;

  const int L_tot = L_img + L_txt;
  const int tok = static_cast<int>(blockIdx.x);
  const int b = tok / L_tot;
  const int s = tok - b * L_tot;

  const int D = H * kHeadDim;
  const bool is_img = (s < L_img);
  const T* src_base = is_img ? (img_qkv + (static_cast<int64_t>(b) * L_img + s) * (3 * D))
                             : (txt_qkv + (static_cast<int64_t>(b) * L_txt + (s - L_img)) * (3 * D));

  const T* wq = kHasNorm ? (is_img ? norm_q_w : norm_add_q_w) : nullptr;
  const T* wk = kHasNorm ? (is_img ? norm_k_w : norm_add_k_w) : nullptr;

  const int head_off = h * kHeadDim + lane * kElemsPerLane;
  const int64_t out_off = static_cast<int64_t>(tok) * D + head_off;

  float qf[kElemsPerLane];
  const T* q_src = src_base + head_off;
#pragma unroll
  for (int i = 0; i < kElemsPerLane; ++i) {
    qf[i] = to_float<T>(q_src[i]);
  }
  if constexpr (kHasNorm) {
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i)
      sq += qf[i] * qf[i];
    const float inv_rms = 1.0f / sqrtf(warp_reduce_sum(sq) * (1.0f / static_cast<float>(kHeadDim)) + eps);
    T* q_dst = q_out + out_off;
    const T* wq_p = wq + lane * kElemsPerLane;
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
      float normed = to_float<T>(from_float<T>(qf[i] * inv_rms));
      q_dst[i] = from_float<T>(normed * to_float<T>(wq_p[i]));
    }
  } else {
    T* q_dst = q_out + out_off;
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i)
      q_dst[i] = q_src[i];
  }

  float kf[kElemsPerLane];
  const T* k_src = src_base + D + head_off;
#pragma unroll
  for (int i = 0; i < kElemsPerLane; ++i) {
    kf[i] = to_float<T>(k_src[i]);
  }
  if constexpr (kHasNorm) {
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i)
      sq += kf[i] * kf[i];
    const float inv_rms = 1.0f / sqrtf(warp_reduce_sum(sq) * (1.0f / static_cast<float>(kHeadDim)) + eps);
    T* k_dst = k_out + out_off;
    const T* wk_p = wk + lane * kElemsPerLane;
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
      float normed = to_float<T>(from_float<T>(kf[i] * inv_rms));
      k_dst[i] = from_float<T>(normed * to_float<T>(wk_p[i]));
    }
  } else {
    T* k_dst = k_out + out_off;
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i)
      k_dst[i] = k_src[i];
  }

  const T* v_src = src_base + 2 * D + head_off;
  T* v_dst = v_out + out_off;
#pragma unroll
  for (int i = 0; i < kElemsPerLane; ++i) {
    v_dst[i] = v_src[i];
  }
}

// ============================================================================
// TVM-FFI Entrypoints
// ============================================================================

inline void layernorm_mod_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView shift,
    tvm::ffi::TensorView scale,
    tvm::ffi::TensorView out,
    double eps) {
  const int B = static_cast<int>(x.size(0));
  const int L = static_cast<int>(x.size(1));
  const int D = static_cast<int>(x.size(2));
  const int rows = B * L;
  if (rows == 0) return;
  const cudaStream_t stream = sglang::host::LaunchKernel::resolve_device(x.device());
  constexpr int kThreads = 256;
  if (x.dtype().code == kDLBfloat) {
    sd3_layernorm_mod_kernel<__nv_bfloat16, kThreads, false><<<rows, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const __nv_bfloat16*>(shift.data_ptr()),
        static_cast<const __nv_bfloat16*>(scale.data_ptr()),
        nullptr,
        nullptr,
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        nullptr,
        L,
        D,
        static_cast<float>(eps));
  } else {
    sd3_layernorm_mod_kernel<__half, kThreads, false><<<rows, kThreads, 0, stream>>>(
        static_cast<const __half*>(x.data_ptr()),
        static_cast<const __half*>(shift.data_ptr()),
        static_cast<const __half*>(scale.data_ptr()),
        nullptr,
        nullptr,
        static_cast<__half*>(out.data_ptr()),
        nullptr,
        L,
        D,
        static_cast<float>(eps));
  }
}

inline void layernorm_dual_mod_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView shift1,
    tvm::ffi::TensorView scale1,
    tvm::ffi::TensorView shift2,
    tvm::ffi::TensorView scale2,
    tvm::ffi::TensorView out1,
    tvm::ffi::TensorView out2,
    double eps) {
  const int B = static_cast<int>(x.size(0));
  const int L = static_cast<int>(x.size(1));
  const int D = static_cast<int>(x.size(2));
  const int rows = B * L;
  if (rows == 0) return;
  const cudaStream_t stream = sglang::host::LaunchKernel::resolve_device(x.device());
  constexpr int kThreads = 256;
  if (x.dtype().code == kDLBfloat) {
    sd3_layernorm_mod_kernel<__nv_bfloat16, kThreads, true><<<rows, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const __nv_bfloat16*>(shift1.data_ptr()),
        static_cast<const __nv_bfloat16*>(scale1.data_ptr()),
        static_cast<const __nv_bfloat16*>(shift2.data_ptr()),
        static_cast<const __nv_bfloat16*>(scale2.data_ptr()),
        static_cast<__nv_bfloat16*>(out1.data_ptr()),
        static_cast<__nv_bfloat16*>(out2.data_ptr()),
        L,
        D,
        static_cast<float>(eps));
  } else {
    sd3_layernorm_mod_kernel<__half, kThreads, true><<<rows, kThreads, 0, stream>>>(
        static_cast<const __half*>(x.data_ptr()),
        static_cast<const __half*>(shift1.data_ptr()),
        static_cast<const __half*>(scale1.data_ptr()),
        static_cast<const __half*>(shift2.data_ptr()),
        static_cast<const __half*>(scale2.data_ptr()),
        static_cast<__half*>(out1.data_ptr()),
        static_cast<__half*>(out2.data_ptr()),
        L,
        D,
        static_cast<float>(eps));
  }
}

inline void gated_res_layernorm_mod_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView y1,
    tvm::ffi::TensorView gate1,
    tvm::ffi::TensorView shift_mlp,
    tvm::ffi::TensorView scale_mlp,
    tvm::ffi::TensorView res_out,
    tvm::ffi::TensorView norm_out,
    double eps) {
  const int B = static_cast<int>(x.size(0));
  const int L = static_cast<int>(x.size(1));
  const int D = static_cast<int>(x.size(2));
  const int rows = B * L;
  if (rows == 0) return;
  const cudaStream_t stream = sglang::host::LaunchKernel::resolve_device(x.device());
  constexpr int kThreads = 256;
  if (x.dtype().code == kDLBfloat) {
    sd3_gated_res_layernorm_mod_kernel<__nv_bfloat16, kThreads, false><<<rows, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const __nv_bfloat16*>(y1.data_ptr()),
        static_cast<const __nv_bfloat16*>(gate1.data_ptr()),
        nullptr,
        nullptr,
        static_cast<const __nv_bfloat16*>(shift_mlp.data_ptr()),
        static_cast<const __nv_bfloat16*>(scale_mlp.data_ptr()),
        static_cast<__nv_bfloat16*>(res_out.data_ptr()),
        static_cast<__nv_bfloat16*>(norm_out.data_ptr()),
        L,
        D,
        static_cast<float>(eps));
  } else {
    sd3_gated_res_layernorm_mod_kernel<__half, kThreads, false><<<rows, kThreads, 0, stream>>>(
        static_cast<const __half*>(x.data_ptr()),
        static_cast<const __half*>(y1.data_ptr()),
        static_cast<const __half*>(gate1.data_ptr()),
        nullptr,
        nullptr,
        static_cast<const __half*>(shift_mlp.data_ptr()),
        static_cast<const __half*>(scale_mlp.data_ptr()),
        static_cast<__half*>(res_out.data_ptr()),
        static_cast<__half*>(norm_out.data_ptr()),
        L,
        D,
        static_cast<float>(eps));
  }
}

inline void dual_gated_res_layernorm_mod_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView y1,
    tvm::ffi::TensorView gate1,
    tvm::ffi::TensorView y2,
    tvm::ffi::TensorView gate2,
    tvm::ffi::TensorView shift_mlp,
    tvm::ffi::TensorView scale_mlp,
    tvm::ffi::TensorView res_out,
    tvm::ffi::TensorView norm_out,
    double eps) {
  const int B = static_cast<int>(x.size(0));
  const int L = static_cast<int>(x.size(1));
  const int D = static_cast<int>(x.size(2));
  const int rows = B * L;
  if (rows == 0) return;
  const cudaStream_t stream = sglang::host::LaunchKernel::resolve_device(x.device());
  constexpr int kThreads = 256;
  if (x.dtype().code == kDLBfloat) {
    sd3_gated_res_layernorm_mod_kernel<__nv_bfloat16, kThreads, true><<<rows, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const __nv_bfloat16*>(y1.data_ptr()),
        static_cast<const __nv_bfloat16*>(gate1.data_ptr()),
        static_cast<const __nv_bfloat16*>(y2.data_ptr()),
        static_cast<const __nv_bfloat16*>(gate2.data_ptr()),
        static_cast<const __nv_bfloat16*>(shift_mlp.data_ptr()),
        static_cast<const __nv_bfloat16*>(scale_mlp.data_ptr()),
        static_cast<__nv_bfloat16*>(res_out.data_ptr()),
        static_cast<__nv_bfloat16*>(norm_out.data_ptr()),
        L,
        D,
        static_cast<float>(eps));
  } else {
    sd3_gated_res_layernorm_mod_kernel<__half, kThreads, true><<<rows, kThreads, 0, stream>>>(
        static_cast<const __half*>(x.data_ptr()),
        static_cast<const __half*>(y1.data_ptr()),
        static_cast<const __half*>(gate1.data_ptr()),
        static_cast<const __half*>(y2.data_ptr()),
        static_cast<const __half*>(gate2.data_ptr()),
        static_cast<const __half*>(shift_mlp.data_ptr()),
        static_cast<const __half*>(scale_mlp.data_ptr()),
        static_cast<__half*>(res_out.data_ptr()),
        static_cast<__half*>(norm_out.data_ptr()),
        L,
        D,
        static_cast<float>(eps));
  }
}

inline void
gated_res_add_run(tvm::ffi::TensorView x, tvm::ffi::TensorView y, tvm::ffi::TensorView gate, tvm::ffi::TensorView out) {
  const int B = static_cast<int>(x.size(0));
  const int L = static_cast<int>(x.size(1));
  const int D = static_cast<int>(x.size(2));
  const int vec_d = D >> 3;
  const int64_t total_vecs = static_cast<int64_t>(B) * L * vec_d;
  if (total_vecs == 0) return;
  const cudaStream_t stream = sglang::host::LaunchKernel::resolve_device(x.device());
  constexpr int kThreads = 256;
  const int64_t raw_blocks = (total_vecs + kThreads - 1) / kThreads;
  const int blocks = static_cast<int>(raw_blocks < 65535 ? raw_blocks : 65535);
  if (x.dtype().code == kDLBfloat) {
    sd3_gated_res_add_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const __nv_bfloat16*>(y.data_ptr()),
        static_cast<const __nv_bfloat16*>(gate.data_ptr()),
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        L,
        vec_d,
        total_vecs);
  } else {
    sd3_gated_res_add_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __half*>(x.data_ptr()),
        static_cast<const __half*>(y.data_ptr()),
        static_cast<const __half*>(gate.data_ptr()),
        static_cast<__half*>(out.data_ptr()),
        L,
        vec_d,
        total_vecs);
  }
}

template <typename T>
inline void launch_qkv_rmsnorm_cat(
    const T* img_qkv,
    const T* txt_qkv,
    const T* norm_q_w,
    const T* norm_k_w,
    const T* norm_add_q_w,
    const T* norm_add_k_w,
    T* q_out,
    T* k_out,
    T* v_out,
    int B,
    int L_img,
    int L_txt,
    int H,
    int head_dim,
    bool has_norm,
    float eps,
    cudaStream_t stream) {
  const int total_toks = B * (L_img + L_txt);
  if (total_toks == 0) return;
  constexpr int kWarpsPerBlock = 4;
  const dim3 grid(total_toks, (H + kWarpsPerBlock - 1) / kWarpsPerBlock);
  const dim3 block(kWarpsPerBlock * 32);
  if (head_dim == 64) {
    if (has_norm) {
      sd3_fused_qkv_rmsnorm_cat_kernel<T, 64, true><<<grid, block, 0, stream>>>(
          img_qkv, txt_qkv, norm_q_w, norm_k_w, norm_add_q_w, norm_add_k_w, q_out, k_out, v_out, L_img, L_txt, H, eps);
    } else {
      sd3_fused_qkv_rmsnorm_cat_kernel<T, 64, false><<<grid, block, 0, stream>>>(
          img_qkv, txt_qkv, nullptr, nullptr, nullptr, nullptr, q_out, k_out, v_out, L_img, L_txt, H, eps);
    }
  } else if (head_dim == 128) {
    if (has_norm) {
      sd3_fused_qkv_rmsnorm_cat_kernel<T, 128, true><<<grid, block, 0, stream>>>(
          img_qkv, txt_qkv, norm_q_w, norm_k_w, norm_add_q_w, norm_add_k_w, q_out, k_out, v_out, L_img, L_txt, H, eps);
    } else {
      sd3_fused_qkv_rmsnorm_cat_kernel<T, 128, false><<<grid, block, 0, stream>>>(
          img_qkv, txt_qkv, nullptr, nullptr, nullptr, nullptr, q_out, k_out, v_out, L_img, L_txt, H, eps);
    }
  }
}

inline void qkv_rmsnorm_cat_run(
    tvm::ffi::TensorView img_qkv,
    tvm::ffi::TensorView txt_qkv,
    tvm::ffi::TensorView norm_q_w,
    tvm::ffi::TensorView norm_k_w,
    tvm::ffi::TensorView norm_add_q_w,
    tvm::ffi::TensorView norm_add_k_w,
    tvm::ffi::TensorView q_out,
    tvm::ffi::TensorView k_out,
    tvm::ffi::TensorView v_out,
    int64_t num_heads,
    int64_t head_dim,
    double eps) {
  const int B = static_cast<int>(img_qkv.size(0));
  const int L_img = static_cast<int>(img_qkv.size(1));
  const int L_txt = static_cast<int>(txt_qkv.size(1));
  const bool has_norm = (norm_q_w.size(0) > 0);
  const cudaStream_t stream = sglang::host::LaunchKernel::resolve_device(img_qkv.device());
  if (img_qkv.dtype().code == kDLBfloat) {
    launch_qkv_rmsnorm_cat<__nv_bfloat16>(
        static_cast<const __nv_bfloat16*>(img_qkv.data_ptr()),
        L_txt > 0 ? static_cast<const __nv_bfloat16*>(txt_qkv.data_ptr()) : nullptr,
        has_norm ? static_cast<const __nv_bfloat16*>(norm_q_w.data_ptr()) : nullptr,
        has_norm ? static_cast<const __nv_bfloat16*>(norm_k_w.data_ptr()) : nullptr,
        has_norm && L_txt > 0 ? static_cast<const __nv_bfloat16*>(norm_add_q_w.data_ptr()) : nullptr,
        has_norm && L_txt > 0 ? static_cast<const __nv_bfloat16*>(norm_add_k_w.data_ptr()) : nullptr,
        static_cast<__nv_bfloat16*>(q_out.data_ptr()),
        static_cast<__nv_bfloat16*>(k_out.data_ptr()),
        static_cast<__nv_bfloat16*>(v_out.data_ptr()),
        B,
        L_img,
        L_txt,
        static_cast<int>(num_heads),
        static_cast<int>(head_dim),
        has_norm,
        static_cast<float>(eps),
        stream);
  } else {
    launch_qkv_rmsnorm_cat<__half>(
        static_cast<const __half*>(img_qkv.data_ptr()),
        L_txt > 0 ? static_cast<const __half*>(txt_qkv.data_ptr()) : nullptr,
        has_norm ? static_cast<const __half*>(norm_q_w.data_ptr()) : nullptr,
        has_norm ? static_cast<const __half*>(norm_k_w.data_ptr()) : nullptr,
        has_norm && L_txt > 0 ? static_cast<const __half*>(norm_add_q_w.data_ptr()) : nullptr,
        has_norm && L_txt > 0 ? static_cast<const __half*>(norm_add_k_w.data_ptr()) : nullptr,
        static_cast<__half*>(q_out.data_ptr()),
        static_cast<__half*>(k_out.data_ptr()),
        static_cast<__half*>(v_out.data_ptr()),
        B,
        L_img,
        L_txt,
        static_cast<int>(num_heads),
        static_cast<int>(head_dim),
        has_norm,
        static_cast<float>(eps),
        stream);
  }
}

}  // namespace sd3_hopper
