#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

namespace sglang::tidar_reject_vocab {

using device::PDLTriggerSecondary;
using device::PDLWaitPrimary;

constexpr int kThreads = 256;
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;

SGL_DEVICE float ex2_approx_ftz(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1\x3b" : "=f"(y) : "f"(x));
  return y;
}

SGL_DEVICE float lg2_approx_ftz(float x) {
  float y;
  asm("lg2.approx.ftz.f32 %0, %1\x3b" : "=f"(y) : "f"(x));
  return y;
}

SGL_DEVICE float fast_gumbel(uint32_t seed, uint32_t idx) {
  uint32_t h = (idx ^ seed) * 0x9E3779B1u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  h ^= h >> 16;
  const float u = fminf(fmaxf(static_cast<float>(h) * (1.0f / 4294967296.0f), 1e-10f), 1.0f - 1e-7f);
  return -lg2_approx_ftz(-lg2_approx_ftz(u) * kLn2) * kLn2;
}

SGL_DEVICE uint4 pack8_bf16_u4(const float vals[8]) {
  uint4 raw;
  __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    p[k] = __floats2bfloat162_rn(vals[2 * k], vals[2 * k + 1]);
  }
  return raw;
}

SGL_DEVICE void st_cs_u4(void* ptr, uint4 val) {
  asm volatile(
      "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4}\x3b" ::"l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
      : "memory");
}

template <typename T>
SGL_DEVICE float to_f32(T v);

template <>
SGL_DEVICE float to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

template <>
SGL_DEVICE float to_f32<__half>(__half v) {
  return __half2float(v);
}

template <typename T>
SGL_DEVICE void unpack8_f32(uint4 raw, float out[8]);

template <>
SGL_DEVICE void unpack8_f32<__nv_bfloat16>(uint4 raw, float out[8]) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float2 f = __bfloat1622float2(p[k]);
    out[2 * k] = f.x;
    out[2 * k + 1] = f.y;
  }
}

template <>
SGL_DEVICE void unpack8_f32<__half>(uint4 raw, float out[8]) {
  const __half2* p = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float2 f = __half22float2(p[k]);
    out[2 * k] = f.x;
    out[2 * k + 1] = f.y;
  }
}

SGL_DEVICE int64_t load_slot(const void* ptr, int64_t idx, bool is_i64) {
  return is_i64 ? static_cast<const int64_t*>(ptr)[idx] : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[idx]);
}

template <typename T, bool kUsePDL>
__global__ __launch_bounds__(kThreads) void row_stats_argmax_kernel(
    const T* __restrict__ logits,
    const float* __restrict__ temps,
    float* __restrict__ stats_m,
    float* __restrict__ stats_z,
    int32_t* __restrict__ stats_idx,
    const void* __restrict__ slots_ptr,
    int vocab,
    int rows_per_req,
    int64_t stride_b,
    int64_t row_stride,
    int splits,
    bool has_slots,
    bool slots_is_i64,
    bool compute_argmax) {
  const int row = blockIdx.x;
  const int s = blockIdx.y;
  const int req = row / rows_per_req;

  PDLWaitPrimary<kUsePDL>();

  const float temp = temps[req];
  const bool is_sampled = temp > 0.0f;
  const float inv_t = is_sampled ? __fdiv_rn(1.0f, temp) : 1.0f;

  int64_t base_off = 0;
  if (has_slots) {
    const int step = row - req * rows_per_req;
    const int64_t slot = load_slot(slots_ptr, req, slots_is_i64);
    base_off = slot * stride_b + static_cast<int64_t>(step) * row_stride;
  } else {
    base_off = static_cast<int64_t>(row) * row_stride;
  }
  const T* __restrict__ base = logits + base_off;

  const int chunk = (vocab + splits - 1) / splits;
  const int start = s * chunk;
  const int end = min(start + chunk, vocab);

  const int tid = threadIdx.x;
  float m = -CUDART_INF_F;
  float z = 0.0f;
  int32_t best_idx = start;

  auto update_scalar = [&](int i) {
    const float x = __fmul_rn(to_f32(base[i]), inv_t);
    if (x > m) {
      if (is_sampled) {
        const float dm = (m == x) ? 0.0f : (m - x);
        z = (m == -CUDART_INF_F ? 0.0f : z * ex2_approx_ftz(dm * kLog2E)) + 1.0f;
      }
      m = x;
      best_idx = i;
    } else if (is_sampled && m > -CUDART_INF_F) {
      const float dx = (x == m) ? 0.0f : (x - m);
      z += ex2_approx_ftz(dx * kLog2E);
    }
  };
  auto update_vec8 = [&](int pos, uint4 raw) {
    float vals[8];
    unpack8_f32<T>(raw, vals);
    float local_m = __fmul_rn(vals[0], inv_t);
    int local_k = 0;
    vals[0] = local_m;
#pragma unroll
    for (int k = 1; k < 8; ++k) {
      const float x = __fmul_rn(vals[k], inv_t);
      vals[k] = x;
      if (x > local_m) {
        local_m = x;
        local_k = k;
      }
    }
    const bool updated = local_m > m;
    const float m_new = updated ? local_m : m;
    if (updated) best_idx = pos + local_k;
    if (is_sampled && m_new > -CUDART_INF_F) {
      if (updated) {
        const float dm = (m == m_new) ? 0.0f : (m - m_new);
        z = (m == -CUDART_INF_F) ? 0.0f : (z * ex2_approx_ftz(dm * kLog2E));
      }
      float sum_e = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float d0 = (vals[k] == m_new) ? 0.0f : (vals[k] - m_new);
        sum_e += ex2_approx_ftz(d0 * kLog2E);
      }
      z += sum_e;
    }
    m = m_new;
  };
  const bool ptr_aligned = (reinterpret_cast<uintptr_t>(base) & 15) == 0;
  if (ptr_aligned && end > start) {
    const int v_vec_start = (start + 7) & ~7;
    const int v_vec_end = end & ~7;
    for (int i = start + tid; i < min(v_vec_start, end); i += kThreads)
      update_scalar(i);
    const int stride16 = kThreads * 16;
    const int v_vec2_end = v_vec_start + ((v_vec_end - v_vec_start) / stride16) * stride16;
    for (int i = v_vec_start + tid * 8; i < v_vec2_end; i += stride16) {
      const int i1 = i + kThreads * 8;
      const uint4 raw0 = __ldcs(reinterpret_cast<const uint4*>(base + i));
      const uint4 raw1 = __ldcs(reinterpret_cast<const uint4*>(base + i1));
      update_vec8(i, raw0);
      update_vec8(i1, raw1);
    }
    for (int i = v_vec2_end + tid * 8; i < v_vec_end; i += kThreads * 8) {
      update_vec8(i, __ldcs(reinterpret_cast<const uint4*>(base + i)));
    }
    for (int i = max(v_vec_end, v_vec_start) + tid; i < end; i += kThreads)
      update_scalar(i);
  } else {
    for (int i = start + tid; i < end; i += kThreads)
      update_scalar(i);
  }

  auto reduce_warp_stats = [&](int init_off) {
    for (int off = init_off; off > 0; off >>= 1) {
      const float om = __shfl_xor_sync(0xffffffff, m, off);
      const float oz = __shfl_xor_sync(0xffffffff, z, off);
      const int32_t oi = __shfl_xor_sync(0xffffffff, best_idx, off);
      const float mn = fmaxf(m, om);
      if (om > m || (om == m && oi < best_idx)) best_idx = oi;
      if (is_sampled) {
        const float dm0 = (m == mn) ? 0.0f : (m - mn);
        const float dm1 = (om == mn) ? 0.0f : (om - mn);
        z = (m == -CUDART_INF_F ? 0.0f : z * ex2_approx_ftz(dm0 * kLog2E)) +
            (om == -CUDART_INF_F ? 0.0f : oz * ex2_approx_ftz(dm1 * kLog2E));
      }
      m = mn;
    }
  };
  const int lane = tid & 31;
  const int warp = tid >> 5;
  reduce_warp_stats(16);

  constexpr int kNumWarps = kThreads / 32;
  __shared__ float sm[kNumWarps];
  __shared__ float sz[kNumWarps];
  __shared__ int32_t si[kNumWarps];
  if (lane == 0) {
    sm[warp] = m;
    sz[warp] = z;
    si[warp] = best_idx;
  }
  __syncthreads();

  if (warp == 0) {
    m = (lane < kNumWarps) ? sm[lane] : -CUDART_INF_F;
    z = (lane < kNumWarps) ? sz[lane] : 0.0f;
    best_idx = (lane < kNumWarps) ? si[lane] : start;
    reduce_warp_stats(kNumWarps / 2);
    if (lane == 0) {
      const int out_off = row * splits + s;
      stats_m[out_off] = m;
      stats_z[out_off] = z;
      if (compute_argmax) {
        stats_idx[out_off] = best_idx;
      }
    }
  }
  PDLTriggerSecondary<kUsePDL>();
}

template <typename Tp, typename Tq>
SGL_DEVICE float reduce_block_residual_mass(
    const Tp* __restrict__ p_base,
    const Tq* __restrict__ q_base,
    float inv_t,
    float inv_t_q,
    float t_m,
    float d_m,
    float t_shift_log2,
    float d_shift_log2,
    int start,
    int end) {
  const int tid = threadIdx.x;
  float acc = 0.0f;
  auto accum_pair = [&](float pv, float qv) {
    const float xp = __fmul_rn(pv, inv_t);
    const float xq = __fmul_rn(qv, inv_t_q);
    const float a = fmaf((xp == t_m) ? 0.0f : (xp - t_m), kLog2E, t_shift_log2);
    const float bv = fmaf((xq == d_m) ? 0.0f : (xq - d_m), kLog2E, d_shift_log2);
    if (a > bv) acc += ex2_approx_ftz(a) - ex2_approx_ftz(bv);
  };
  const bool aligned = ((reinterpret_cast<uintptr_t>(p_base) | reinterpret_cast<uintptr_t>(q_base)) & 15) == 0;
  if (aligned && end > start) {
    const int v_vec_start = (start + 7) & ~7;
    const int v_vec_end = end & ~7;
    for (int i = start + tid; i < min(v_vec_start, end); i += kThreads)
      accum_pair(to_f32(p_base[i]), to_f32(q_base[i]));
    const int stride16 = kThreads * 16;
    const int v_vec2_end = v_vec_start + ((v_vec_end - v_vec_start) / stride16) * stride16;
    for (int i = v_vec_start + tid * 8; i < v_vec2_end; i += stride16) {
      const uint4 rp0 = __ldcs(reinterpret_cast<const uint4*>(p_base + i));
      const uint4 rq0 = __ldcs(reinterpret_cast<const uint4*>(q_base + i));
      const int i1 = i + kThreads * 8;
      const uint4 rp1 = __ldcs(reinterpret_cast<const uint4*>(p_base + i1));
      const uint4 rq1 = __ldcs(reinterpret_cast<const uint4*>(q_base + i1));
      float fp0[8], fq0[8], fp1[8], fq1[8];
      unpack8_f32<Tp>(rp0, fp0);
      unpack8_f32<Tq>(rq0, fq0);
      unpack8_f32<Tp>(rp1, fp1);
      unpack8_f32<Tq>(rq1, fq1);
#pragma unroll
      for (int k = 0; k < 8; ++k)
        accum_pair(fp0[k], fq0[k]);
#pragma unroll
      for (int k = 0; k < 8; ++k)
        accum_pair(fp1[k], fq1[k]);
    }
    for (int i = v_vec2_end + tid * 8; i < v_vec_end; i += kThreads * 8) {
      const uint4 rp = __ldcs(reinterpret_cast<const uint4*>(p_base + i));
      const uint4 rq = __ldcs(reinterpret_cast<const uint4*>(q_base + i));
      float fp[8], fq[8];
      unpack8_f32<Tp>(rp, fp);
      unpack8_f32<Tq>(rq, fq);
#pragma unroll
      for (int k = 0; k < 8; ++k)
        accum_pair(fp[k], fq[k]);
    }
    for (int i = max(v_vec_end, v_vec_start) + tid; i < end; i += kThreads)
      accum_pair(to_f32(p_base[i]), to_f32(q_base[i]));
  } else {
    for (int i = start + tid; i < end; i += kThreads)
      accum_pair(to_f32(p_base[i]), to_f32(q_base[i]));
  }
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    acc += __shfl_xor_sync(0xffffffff, acc, off);
  constexpr int kNumWarps = kThreads / 32;
  __shared__ float sa[kNumWarps];
  if (lane == 0) sa[warp] = acc;
  __syncthreads();
  if (warp == 0) {
    acc = (lane < kNumWarps) ? sa[lane] : 0.0f;
#pragma unroll
    for (int off = kNumWarps / 2; off > 0; off >>= 1)
      acc += __shfl_xor_sync(0xffffffff, acc, off);
  }
  return acc;
}

template <bool kSel0, typename Tp, typename Tq, bool kUsePDL>
__global__ __launch_bounds__(kThreads) void block_residual_kernel(
    float* __restrict__ part_sel0,
    float* __restrict__ part_mass,
    const int32_t* __restrict__ accept_drafts,
    const Tp* __restrict__ target_logits,
    const Tq* __restrict__ draft_logits,
    const void* __restrict__ draft_slots,
    const float* __restrict__ temps,
    float draft_temp_scale,
    const float* __restrict__ p_lse,
    const float* __restrict__ q_lse,
    const float* __restrict__ cum_log_rho,
    const uint8_t* __restrict__ need_mass,
    int vocab,
    int64_t stride_tl_row,
    int64_t stride_dl_b,
    int64_t stride_dl_s,
    int verify_len,
    int gamma,
    int splits,
    bool has_draft_slots,
    bool slots_is_i64,
    bool has_need_mass) {
  const int s = blockIdx.y;
  PDLWaitPrimary<kUsePDL>();

  int b = 0;
  int step = 0;
  int row_id = 0;
  if constexpr (kSel0) {
    b = blockIdx.x;
    const float temp = temps[b];
    step = accept_drafts[b];
    bool need_compute = (temp > 0.0f) && (step == 0);
    if (temp > 0.0f && step > 0 && step < gamma && has_need_mass) {
      row_id = b * (gamma - 1) + (step - 1);
      need_compute = (need_mass[row_id] == 0);
    }
    if (!need_compute) {
      PDLTriggerSecondary<kUsePDL>();
      return;
    }
  } else {
    row_id = blockIdx.x;
    const int num_step_rows = gamma - 1;
    b = row_id / num_step_rows;
    step = (row_id - b * num_step_rows) + 1;
    if (has_need_mass && need_mass[row_id] == 0) {
      PDLTriggerSecondary<kUsePDL>();
      return;
    }
    if (temps[b] <= 0.0f) {
      if (threadIdx.x == 0) part_mass[row_id * splits + s] = 0.0f;
      PDLTriggerSecondary<kUsePDL>();
      return;
    }
  }

  const float inv_t = __fdiv_rn(1.0f, temps[b]);
  const float q_temp = __fmul_rn(temps[b], draft_temp_scale);
  const float inv_t_q = (q_temp > 0.0f) ? __fdiv_rn(1.0f, q_temp) : 1.0f;
  const int64_t d_slot = has_draft_slots ? load_slot(draft_slots, b, slots_is_i64) : static_cast<int64_t>(b);
  const int p_row = b * verify_len + step;
  const int q_off = (b * gamma + step) * 2;
  const float t_m = p_lse[p_row * 2];
  const float t_log_z = p_lse[p_row * 2 + 1];
  const float d_m = q_lse[q_off];
  const float d_log_z = q_lse[q_off + 1];
  const float log_rho_prev = (step > 0) ? cum_log_rho[b * gamma + (step - 1)] : 0.0f;
  const float t_shift_log2 = (log_rho_prev - t_log_z) * kLog2E;
  const float d_shift_log2 = (-d_log_z) * kLog2E;

  const int chunk = (vocab + splits - 1) / splits;
  const int start = s * chunk;
  const int end = min(start + chunk, vocab);
  const Tp* __restrict__ p_base = target_logits + static_cast<int64_t>(p_row) * stride_tl_row;
  const Tq* __restrict__ q_base = draft_logits + d_slot * stride_dl_b + static_cast<int64_t>(step) * stride_dl_s;

  const float acc = reduce_block_residual_mass<Tp, Tq>(
      p_base, q_base, inv_t, inv_t_q, t_m, d_m, t_shift_log2, d_shift_log2, start, end);
  if (threadIdx.x == 0) {
    if constexpr (kSel0) {
      if (step == 0)
        part_sel0[b * splits + s] = acc;
      else
        part_mass[(b * (gamma - 1) + (step - 1)) * splits + s] = acc;
    } else {
      part_mass[row_id * splits + s] = acc;
    }
  }
  PDLTriggerSecondary<kUsePDL>();
}

inline bool same_device(DLDevice a, DLDevice b) {
  return a.device_type == b.device_type && a.device_id == b.device_id;
}
inline void check_cuda_f32(tvm::ffi::TensorView tv, DLDevice dev, int64_t min_n, const char* tag) {
  CHECK_HOST(
      same_device(tv.device(), dev) && tv.dtype().code == kDLFloat && tv.dtype().bits == 32 && tv.numel() >= min_n)
      << tag;
}
inline void check_cuda_i32(tvm::ffi::TensorView tv, DLDevice dev, int64_t min_n, const char* tag) {
  CHECK_HOST(same_device(tv.device(), dev) && tv.dtype().code == kDLInt && tv.dtype().bits == 32 && tv.numel() >= min_n)
      << tag;
}
inline void check_cuda_slots(tvm::ffi::TensorView tv, DLDevice dev, int64_t min_n, const char* tag) {
  CHECK_HOST(
      same_device(tv.device(), dev) && tv.dtype().code == kDLInt && (tv.dtype().bits == 32 || tv.dtype().bits == 64) &&
      tv.numel() >= min_n)
      << tag;
}
inline void check_cuda_fp16_bf16(tvm::ffi::TensorView tv, DLDevice dev, const char* tag) {
  CHECK_HOST(
      same_device(tv.device(), dev) && (tv.dtype().code == kDLBfloat || tv.dtype().code == kDLFloat) &&
      tv.dtype().bits == 16)
      << tag;
}
inline void check_block_residual_common(
    tvm::ffi::TensorView target_logits,
    tvm::ffi::TensorView draft_logits,
    tvm::ffi::TensorView draft_slots,
    tvm::ffi::TensorView temps,
    tvm::ffi::TensorView p_lse,
    tvm::ffi::TensorView q_lse,
    tvm::ffi::TensorView cum_log_rho,
    tvm::ffi::TensorView need_mass,
    DLDevice dev,
    int64_t bs,
    int64_t vocab,
    int64_t verify_len,
    int64_t gamma,
    bool has_draft_slots,
    bool has_need_mass,
    const char* tag) {
  check_cuda_fp16_bf16(target_logits, dev, tag);
  CHECK_HOST(target_logits.ndim() == 2 && target_logits.size(0) >= bs * verify_len && target_logits.size(1) >= vocab)
      << tag;
  check_cuda_fp16_bf16(draft_logits, dev, tag);
  CHECK_HOST(
      draft_logits.ndim() == 3 && draft_logits.size(1) >= gamma && draft_logits.size(2) >= vocab &&
      (has_draft_slots || draft_logits.size(0) >= bs))
      << tag;
  check_cuda_f32(temps, dev, bs, tag);
  check_cuda_f32(p_lse, dev, bs * verify_len * 2, tag);
  check_cuda_f32(q_lse, dev, bs * gamma * 2, tag);
  check_cuda_f32(cum_log_rho, dev, bs * gamma, tag);
  if (has_draft_slots) check_cuda_slots(draft_slots, dev, bs, tag);
  if (has_need_mass) CHECK_HOST(same_device(need_mass.device(), dev) && need_mass.numel() >= bs * (gamma - 1)) << tag;
}

template <bool kUsePDL>
inline void row_stats_argmax(
    tvm::ffi::TensorView logits,
    tvm::ffi::TensorView temps,
    tvm::ffi::TensorView stats_m,
    tvm::ffi::TensorView stats_z,
    tvm::ffi::TensorView stats_idx,
    tvm::ffi::TensorView slots,
    int64_t rows,
    int64_t vocab,
    int64_t rows_per_req,
    int64_t stride_b,
    int64_t row_stride,
    int64_t splits,
    bool has_slots,
    bool compute_argmax) {
  using namespace host;
  if (rows <= 0 || splits <= 0) return;
  CHECK_HOST(vocab > 0 && rows_per_req > 0) << "row_stats_argmax: invalid dims";
  const int64_t bs = (rows + rows_per_req - 1) / rows_per_req;
  const auto dev = logits.device();
  CHECK_HOST(dev.device_type == kDLCUDA) << "row_stats_argmax: CUDA required";
  check_cuda_fp16_bf16(logits, dev, "row_stats_argmax: logits");
  CHECK_HOST(
      logits.ndim() == (has_slots ? 3 : 2) && logits.size(logits.ndim() - 1) >= vocab &&
      (has_slots ? logits.size(1) >= rows_per_req : logits.size(0) >= rows))
      << "row_stats_argmax: logits shape";
  check_cuda_f32(temps, dev, bs, "row_stats_argmax: temps");
  check_cuda_f32(stats_m, dev, rows * splits, "row_stats_argmax: stats_m");
  check_cuda_f32(stats_z, dev, rows * splits, "row_stats_argmax: stats_z");
  if (compute_argmax) check_cuda_i32(stats_idx, dev, rows * splits, "row_stats_argmax: stats_idx");
  if (has_slots) check_cuda_slots(slots, dev, bs, "row_stats_argmax: slots");
  const bool slots_is_i64 = slots.dtype().bits == 64;
  const dim3 grid(static_cast<uint32_t>(rows), static_cast<uint32_t>(splits), 1);
  auto launch = [&]<typename T>() {
    LaunchKernel(grid, kThreads, dev)
        .enable_pdl(kUsePDL)(
            row_stats_argmax_kernel<T, kUsePDL>,
            static_cast<const T*>(logits.data_ptr()),
            static_cast<const float*>(temps.data_ptr()),
            static_cast<float*>(stats_m.data_ptr()),
            static_cast<float*>(stats_z.data_ptr()),
            static_cast<int32_t*>(stats_idx.data_ptr()),
            slots.data_ptr(),
            static_cast<int>(vocab),
            static_cast<int>(rows_per_req),
            stride_b,
            row_stride,
            static_cast<int>(splits),
            has_slots,
            slots_is_i64,
            compute_argmax);
  };
  if (logits.dtype().code == kDLBfloat)
    launch.template operator()<__nv_bfloat16>();
  else
    launch.template operator()<__half>();
}

template <bool kSel0, bool kUsePDL>
inline void launch_block_residual(
    float* part_sel0_ptr,
    float* part_mass_ptr,
    const int32_t* accept_drafts_ptr,
    tvm::ffi::TensorView target_logits,
    tvm::ffi::TensorView draft_logits,
    tvm::ffi::TensorView draft_slots,
    tvm::ffi::TensorView temps,
    double draft_temp_scale,
    tvm::ffi::TensorView p_lse,
    tvm::ffi::TensorView q_lse,
    tvm::ffi::TensorView cum_log_rho,
    tvm::ffi::TensorView need_mass,
    DLDevice dev,
    int64_t grid_x,
    int64_t bs,
    int64_t vocab,
    int64_t stride_tl_row,
    int64_t stride_dl_b,
    int64_t stride_dl_s,
    int64_t verify_len,
    int64_t gamma,
    int64_t splits,
    bool has_draft_slots,
    bool has_need_mass,
    const char* tag) {
  using namespace host;
  check_block_residual_common(
      target_logits,
      draft_logits,
      draft_slots,
      temps,
      p_lse,
      q_lse,
      cum_log_rho,
      need_mass,
      dev,
      bs,
      vocab,
      verify_len,
      gamma,
      has_draft_slots,
      has_need_mass,
      tag);
  const bool slots_is_i64 = draft_slots.dtype().bits == 64;
  const bool p_bf16 = target_logits.dtype().code == kDLBfloat;
  const bool q_bf16 = draft_logits.dtype().code == kDLBfloat;
  const dim3 grid(static_cast<uint32_t>(grid_x), static_cast<uint32_t>(splits), 1);
  auto launch = [&]<typename Tp, typename Tq>() {
    LaunchKernel(grid, kThreads, dev)
        .enable_pdl(kUsePDL)(
            block_residual_kernel<kSel0, Tp, Tq, kUsePDL>,
            part_sel0_ptr,
            part_mass_ptr,
            accept_drafts_ptr,
            static_cast<const Tp*>(target_logits.data_ptr()),
            static_cast<const Tq*>(draft_logits.data_ptr()),
            draft_slots.data_ptr(),
            static_cast<const float*>(temps.data_ptr()),
            static_cast<float>(draft_temp_scale),
            static_cast<const float*>(p_lse.data_ptr()),
            static_cast<const float*>(q_lse.data_ptr()),
            static_cast<const float*>(cum_log_rho.data_ptr()),
            static_cast<const uint8_t*>(need_mass.data_ptr()),
            static_cast<int>(vocab),
            stride_tl_row,
            stride_dl_b,
            stride_dl_s,
            static_cast<int>(verify_len),
            static_cast<int>(gamma),
            static_cast<int>(splits),
            has_draft_slots,
            slots_is_i64,
            has_need_mass);
  };
  if (p_bf16 && q_bf16)
    launch.template operator()<__nv_bfloat16, __nv_bfloat16>();
  else if (p_bf16 && !q_bf16)
    launch.template operator()<__nv_bfloat16, __half>();
  else if (!p_bf16 && q_bf16)
    launch.template operator()<__half, __nv_bfloat16>();
  else
    launch.template operator()<__half, __half>();
}

template <bool kUsePDL>
inline void block_residual_mass(
    tvm::ffi::TensorView part_mass,
    tvm::ffi::TensorView target_logits,
    tvm::ffi::TensorView draft_logits,
    tvm::ffi::TensorView draft_slots,
    tvm::ffi::TensorView temps,
    double draft_temp_scale,
    tvm::ffi::TensorView p_lse,
    tvm::ffi::TensorView q_lse,
    tvm::ffi::TensorView cum_log_rho,
    tvm::ffi::TensorView need_mass,
    int64_t m_rows,
    int64_t vocab,
    int64_t stride_tl_row,
    int64_t stride_dl_b,
    int64_t stride_dl_s,
    int64_t verify_len,
    int64_t gamma,
    int64_t splits,
    bool has_draft_slots,
    bool has_need_mass) {
  if (m_rows <= 0 || splits <= 0) return;
  CHECK_HOST(vocab > 0 && verify_len >= 2 && gamma >= 2 && m_rows % (gamma - 1) == 0) << "block_residual_mass: dims";
  const int64_t bs = m_rows / (gamma - 1);
  const auto dev = target_logits.device();
  CHECK_HOST(dev.device_type == kDLCUDA) << "block_residual_mass: CUDA required";
  check_cuda_f32(part_mass, dev, m_rows * splits, "block_residual_mass: part_mass");
  launch_block_residual<false, kUsePDL>(
      nullptr,
      static_cast<float*>(part_mass.data_ptr()),
      nullptr,
      target_logits,
      draft_logits,
      draft_slots,
      temps,
      draft_temp_scale,
      p_lse,
      q_lse,
      cum_log_rho,
      need_mass,
      dev,
      m_rows,
      bs,
      vocab,
      stride_tl_row,
      stride_dl_b,
      stride_dl_s,
      verify_len,
      gamma,
      splits,
      has_draft_slots,
      has_need_mass,
      "block_residual_mass");
}

template <bool kUsePDL>
inline void block_residual_part_sel0(
    tvm::ffi::TensorView part_sel0,
    tvm::ffi::TensorView part_mass,
    tvm::ffi::TensorView accept_drafts,
    tvm::ffi::TensorView target_logits,
    tvm::ffi::TensorView draft_logits,
    tvm::ffi::TensorView draft_slots,
    tvm::ffi::TensorView temps,
    double draft_temp_scale,
    tvm::ffi::TensorView p_lse,
    tvm::ffi::TensorView q_lse,
    tvm::ffi::TensorView cum_log_rho,
    tvm::ffi::TensorView need_mass,
    int64_t bs,
    int64_t vocab,
    int64_t stride_tl_row,
    int64_t stride_dl_b,
    int64_t stride_dl_s,
    int64_t verify_len,
    int64_t gamma,
    int64_t splits,
    bool has_draft_slots,
    bool has_need_mass) {
  if (bs <= 0 || splits <= 0) return;
  CHECK_HOST(vocab > 0 && verify_len >= 2 && gamma >= 1) << "block_residual_part_sel0: dims";
  const auto dev = target_logits.device();
  CHECK_HOST(dev.device_type == kDLCUDA) << "block_residual_part_sel0: CUDA required";
  check_cuda_f32(part_sel0, dev, bs * splits, "block_residual_part_sel0: part_sel0");
  if (gamma > 1) check_cuda_f32(part_mass, dev, bs * (gamma - 1) * splits, "block_residual_part_sel0: part_mass");
  check_cuda_i32(accept_drafts, dev, bs, "block_residual_part_sel0: accept_drafts");
  launch_block_residual<true, kUsePDL>(
      static_cast<float*>(part_sel0.data_ptr()),
      static_cast<float*>(part_mass.data_ptr()),
      static_cast<const int32_t*>(accept_drafts.data_ptr()),
      target_logits,
      draft_logits,
      draft_slots,
      temps,
      draft_temp_scale,
      p_lse,
      q_lse,
      cum_log_rho,
      need_mass,
      dev,
      bs,
      bs,
      vocab,
      stride_tl_row,
      stride_dl_b,
      stride_dl_s,
      verify_len,
      gamma,
      splits,
      has_draft_slots,
      has_need_mass,
      "block_residual_part_sel0");
}

template <bool kUsePDL>
__global__ __launch_bounds__(kThreads, 4) void markov_bf16_sample_part_kernel(
    const __nv_bfloat16* __restrict__ base_ptr,
    const __nv_bfloat16* __restrict__ bias_ptr,
    __nv_bfloat16* __restrict__ corr_ptr,
    const void* __restrict__ corr_slots_ptr,
    const float* __restrict__ temps_ptr,
    const void* __restrict__ prng_ctr_ptr,
    float* __restrict__ part_score,
    int32_t* __restrict__ part_tok,
    float* __restrict__ part_m,
    float* __restrict__ part_z,
    int64_t s_base_b,
    int64_t s_bias_b,
    int64_t s_corr_b,
    int64_t s_corr_s,
    int vocab,
    int splits,
    int step_idx,
    int32_t prng_seed,
    float bias_scale,
    bool has_base,
    bool write_corr,
    bool has_corr_slots,
    bool compute_q_stats,
    bool all_greedy,
    bool slots_is_i64,
    bool ctr_is_i64) {
  const int b = blockIdx.x;
  const int s = blockIdx.y;
  const int tid = threadIdx.x;

  PDLWaitPrimary<kUsePDL>();

  const int chunk = (((vocab + splits - 1) / splits) + 7) & ~7;
  const int start = s * chunk;
  const int end = min(start + chunk, vocab);
  const int out_off = b * splits + s;

  if (start >= vocab) {
    if (tid == 0) {
      part_score[out_off] = -CUDART_INF_F;
      part_tok[out_off] = 0;
      if (!all_greedy) part_m[out_off] = -CUDART_INF_F;
      if (compute_q_stats) part_z[out_off] = 0.0f;
    }
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  bool is_sampled = false;
  float inv_t = 1.0f;
  uint32_t seed_b = 0;
  __nv_bfloat16* __restrict__ corr_row = nullptr;
  const bool scale_bias = (!has_base) && (bias_scale != 1.0f);
  if (!all_greedy) {
    const float temp = temps_ptr[b];
    is_sampled = (temp > 0.0f);
    const float eff_temp = (scale_bias && is_sampled) ? __fmul_rn(temp, bias_scale) : temp;
    inv_t = (is_sampled && eff_temp > 0.0f) ? __fdiv_rn(1.0f, eff_temp) : 1.0f;
    const uint32_t ctr = ctr_is_i64 ? static_cast<uint32_t>(static_cast<const int64_t*>(prng_ctr_ptr)[0])
                                    : static_cast<uint32_t>(static_cast<const int32_t*>(prng_ctr_ptr)[0]);
    seed_b = static_cast<uint32_t>(prng_seed) ^ (ctr * 2654435769u) ^ (static_cast<uint32_t>(b) * 2246822507u) ^
             (static_cast<uint32_t>(step_idx) * 668265263u);
    if (write_corr && is_sampled) {
      const int64_t c_slot = has_corr_slots ? load_slot(corr_slots_ptr, b, slots_is_i64) : static_cast<int64_t>(b);
      corr_row = corr_ptr + c_slot * s_corr_b + static_cast<int64_t>(step_idx) * s_corr_s;
    }
  }

  const __nv_bfloat16* __restrict__ bias_row = bias_ptr + static_cast<int64_t>(b) * s_bias_b;
  const __nv_bfloat16* __restrict__ base_row = has_base ? (base_ptr + static_cast<int64_t>(b) * s_base_b) : nullptr;
  const bool do_q = compute_q_stats && is_sampled;
  const bool do_scale_bias = scale_bias && is_sampled;

  float best_sc = -CUDART_INF_F;
  int32_t best_tok = start;
  float m_acc = -CUDART_INF_F;
  float z_acc = 0.0f;
  auto raise_max = [&](float lm) {
    if (lm > m_acc) {
      if (m_acc > -CUDART_INF_F) {
        const float dm = (m_acc == lm) ? 0.0f : (m_acc - lm);
        if (best_sc > -CUDART_INF_F) best_sc += dm;
        if (do_q) z_acc *= ex2_approx_ftz(dm * kLog2E);
      } else {
        best_sc = -CUDART_INF_F;
        if (do_q) z_acc = 0.0f;
      }
      m_acc = lm;
    }
  };

  auto process_vec8 = [&](int pos, uint4 bv, uint4 fv) {
    float xv[8];
    uint4 ov;
    if (has_base) {
      float bf[8], ff[8];
      unpack8_f32<__nv_bfloat16>(bv, bf);
      unpack8_f32<__nv_bfloat16>(fv, ff);
#pragma unroll
      for (int i = 0; i < 8; ++i)
        xv[i] = ff[i] + bf[i];
      ov = pack8_bf16_u4(xv);
      unpack8_f32<__nv_bfloat16>(ov, xv);
    } else if (do_scale_bias) {
      unpack8_f32<__nv_bfloat16>(bv, xv);
#pragma unroll
      for (int i = 0; i < 8; ++i)
        xv[i] *= bias_scale;
      ov = pack8_bf16_u4(xv);
      unpack8_f32<__nv_bfloat16>(ov, xv);
    } else {
      ov = bv;
      unpack8_f32<__nv_bfloat16>(bv, xv);
    }
    if (corr_row != nullptr) st_cs_u4(corr_row + pos, ov);
    if (is_sampled) {
      float xs[8];
#pragma unroll
      for (int i = 0; i < 8; ++i)
        xs[i] = __fmul_rn(xv[i], inv_t);
      const float lm =
          fmaxf(fmaxf(fmaxf(xs[0], xs[1]), fmaxf(xs[2], xs[3])), fmaxf(fmaxf(xs[4], xs[5]), fmaxf(xs[6], xs[7])));
      raise_max(lm);
      if (do_q && m_acc > -CUDART_INF_F) {
        float s8 = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i)
          s8 += ex2_approx_ftz(((xs[i] == m_acc) ? 0.0f : (xs[i] - m_acc)) * kLog2E);
        z_acc += s8;
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float sc =
            ((xs[i] == m_acc) ? 0.0f : (xs[i] - m_acc)) + fast_gumbel(seed_b, static_cast<uint32_t>(pos + i));
        if (sc > best_sc) {
          best_sc = sc;
          best_tok = pos + i;
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (xv[i] > best_sc) {
          best_sc = xv[i];
          best_tok = pos + i;
        }
      }
    }
  };

  const int vec_end = end & ~7;
  const int stride16 = kThreads * 16;
  const int vec2_end = start + ((vec_end - start) / stride16) * stride16;
  for (int v0 = start + tid * 8; v0 < vec2_end; v0 += stride16) {
    const int v1 = v0 + kThreads * 8;
    const uint4 bv0 = __ldcs(reinterpret_cast<const uint4*>(bias_row + v0));
    const uint4 bv1 = __ldcs(reinterpret_cast<const uint4*>(bias_row + v1));
    uint4 fv0 = make_uint4(0, 0, 0, 0);
    uint4 fv1 = make_uint4(0, 0, 0, 0);
    if (has_base) {
      fv0 = __ldcs(reinterpret_cast<const uint4*>(base_row + v0));
      fv1 = __ldcs(reinterpret_cast<const uint4*>(base_row + v1));
    }
    process_vec8(v0, bv0, fv0);
    process_vec8(v1, bv1, fv1);
  }
  for (int v0 = vec2_end + tid * 8; v0 < vec_end; v0 += kThreads * 8) {
    const uint4 bv = __ldcs(reinterpret_cast<const uint4*>(bias_row + v0));
    const uint4 fv = has_base ? __ldcs(reinterpret_cast<const uint4*>(base_row + v0)) : make_uint4(0, 0, 0, 0);
    process_vec8(v0, bv, fv);
  }
  for (int v = vec_end + tid; v < end; v += kThreads) {
    float val = to_f32(bias_row[v]);
    if (has_base) {
      val += to_f32(base_row[v]);
    } else if (do_scale_bias) {
      val *= bias_scale;
    }
    const __nv_bfloat16 lg = __float2bfloat16_rn(val);
    if (corr_row != nullptr) {
      corr_row[v] = lg;
    }
    const float x = __bfloat162float(lg);
    if (is_sampled) {
      const float xs = __fmul_rn(x, inv_t);
      raise_max(xs);
      const float dx = (xs == m_acc) ? 0.0f : (xs - m_acc);
      if (do_q && m_acc > -CUDART_INF_F) z_acc += ex2_approx_ftz(dx * kLog2E);
      const float sc = dx + fast_gumbel(seed_b, static_cast<uint32_t>(v));
      if (sc > best_sc) {
        best_sc = sc;
        best_tok = v;
      }
    } else if (x > best_sc) {
      best_sc = x;
      best_tok = v;
    }
  }

  auto reduce_warp_sample = [&](int init_off) {
    for (int off = init_off; off > 0; off >>= 1) {
      const float osc = __shfl_xor_sync(0xffffffffu, best_sc, off);
      const int32_t otok = __shfl_xor_sync(0xffffffffu, best_tok, off);
      if (is_sampled) {
        const float om = __shfl_xor_sync(0xffffffffu, m_acc, off);
        const float oz = do_q ? __shfl_xor_sync(0xffffffffu, z_acc, off) : 0.0f;
        const float mn = fmaxf(m_acc, om);
        const float dm0 = (m_acc == mn) ? 0.0f : (m_acc - mn);
        const float dm1 = (om == mn) ? 0.0f : (om - mn);
        const float s0 = (m_acc > -CUDART_INF_F && best_sc > -CUDART_INF_F) ? (best_sc + dm0) : -CUDART_INF_F;
        const float s1 = (om > -CUDART_INF_F && osc > -CUDART_INF_F) ? (osc + dm1) : -CUDART_INF_F;
        if (s1 > s0 || (s1 == s0 && otok < best_tok)) {
          best_sc = s1;
          best_tok = otok;
        } else {
          best_sc = s0;
        }
        if (do_q && mn > -CUDART_INF_F) {
          const float w0 = (m_acc > -CUDART_INF_F) ? ex2_approx_ftz(dm0 * kLog2E) : 0.0f;
          const float w1 = (om > -CUDART_INF_F) ? ex2_approx_ftz(dm1 * kLog2E) : 0.0f;
          z_acc = z_acc * w0 + oz * w1;
        }
        m_acc = mn;
      } else if (osc > best_sc || (osc == best_sc && otok < best_tok)) {
        best_sc = osc;
        best_tok = otok;
      }
    }
  };
  const int lane = tid & 31;
  const int warp = tid >> 5;
  reduce_warp_sample(16);

  constexpr int kNumWarps = kThreads / 32;
  __shared__ float s_sc[kNumWarps];
  __shared__ int32_t s_tk[kNumWarps];
  __shared__ float s_m[kNumWarps];
  __shared__ float s_z[kNumWarps];
  if (lane == 0) {
    s_sc[warp] = best_sc;
    s_tk[warp] = best_tok;
    s_m[warp] = m_acc;
    s_z[warp] = z_acc;
  }
  __syncthreads();

  if (warp == 0) {
    best_sc = (lane < kNumWarps) ? s_sc[lane] : -CUDART_INF_F;
    best_tok = (lane < kNumWarps) ? s_tk[lane] : start;
    m_acc = (lane < kNumWarps) ? s_m[lane] : -CUDART_INF_F;
    z_acc = (lane < kNumWarps) ? s_z[lane] : 0.0f;
    reduce_warp_sample(kNumWarps / 2);
    if (lane == 0) {
      part_score[out_off] = best_sc;
      part_tok[out_off] = best_tok;
      if (!all_greedy) part_m[out_off] = m_acc;
      if (compute_q_stats) part_z[out_off] = z_acc;
    }
  }
  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
inline void markov_bf16_sample_part(
    tvm::ffi::TensorView base,
    tvm::ffi::TensorView bias,
    tvm::ffi::TensorView corr,
    tvm::ffi::TensorView corr_slots,
    tvm::ffi::TensorView temps,
    tvm::ffi::TensorView prng_ctr,
    tvm::ffi::TensorView part_score,
    tvm::ffi::TensorView part_tok,
    tvm::ffi::TensorView part_m,
    tvm::ffi::TensorView part_z,
    int64_t bs,
    int64_t vocab,
    int64_t splits,
    int64_t step_idx,
    int64_t prng_seed,
    double bias_scale,
    int64_t s_base_b,
    int64_t s_bias_b,
    int64_t s_corr_b,
    int64_t s_corr_s,
    bool has_base,
    bool write_corr,
    bool has_corr_slots,
    bool compute_q_stats,
    bool all_greedy) {
  using namespace host;
  if (bs <= 0 || splits <= 0) return;
  CHECK_HOST(vocab > 0 && step_idx >= 0) << "markov_bf16_sample_part: dims";
  const auto dev = bias.device();
  CHECK_HOST(
      dev.device_type == kDLCUDA && bias.dtype().code == kDLBfloat && bias.dtype().bits == 16 && bias.ndim() == 2 &&
      bias.size(0) >= bs && bias.size(1) >= vocab);
  if (has_base) {
    CHECK_HOST(
        same_device(base.device(), dev) && base.dtype().code == kDLBfloat && base.dtype().bits == 16 &&
        base.ndim() == 2 && base.size(0) >= bs && base.size(1) >= vocab);
  }
  if (write_corr) {
    CHECK_HOST(
        same_device(corr.device(), dev) && corr.dtype().code == kDLBfloat && corr.dtype().bits == 16 &&
        corr.ndim() == 3 && step_idx < corr.size(1) && corr.size(2) >= vocab && (has_corr_slots || corr.size(0) >= bs));
  }
  if (has_corr_slots) check_cuda_slots(corr_slots, dev, bs, "markov_bf16_sample_part: corr_slots");
  if (!all_greedy) {
    check_cuda_f32(temps, dev, bs, "markov_bf16_sample_part: temps");
    check_cuda_slots(prng_ctr, dev, 1, "markov_bf16_sample_part: prng_ctr");
  }
  check_cuda_f32(part_score, dev, bs * splits, "markov_bf16_sample_part: part_score");
  check_cuda_i32(part_tok, dev, bs * splits, "markov_bf16_sample_part: part_tok");
  if (!all_greedy) check_cuda_f32(part_m, dev, bs * splits, "markov_bf16_sample_part: part_m");
  if (compute_q_stats) check_cuda_f32(part_z, dev, bs * splits, "markov_bf16_sample_part: part_z");
  const bool slots_is_i64 = corr_slots.dtype().bits == 64;
  const bool ctr_is_i64 = prng_ctr.dtype().bits == 64;
  const dim3 grid(static_cast<uint32_t>(bs), static_cast<uint32_t>(splits), 1);
  LaunchKernel(grid, kThreads, dev)
      .enable_pdl(kUsePDL)(
          markov_bf16_sample_part_kernel<kUsePDL>,
          static_cast<const __nv_bfloat16*>(base.data_ptr()),
          static_cast<const __nv_bfloat16*>(bias.data_ptr()),
          static_cast<__nv_bfloat16*>(corr.data_ptr()),
          corr_slots.data_ptr(),
          static_cast<const float*>(temps.data_ptr()),
          prng_ctr.data_ptr(),
          static_cast<float*>(part_score.data_ptr()),
          static_cast<int32_t*>(part_tok.data_ptr()),
          static_cast<float*>(part_m.data_ptr()),
          static_cast<float*>(part_z.data_ptr()),
          s_base_b,
          s_bias_b,
          s_corr_b,
          s_corr_s,
          static_cast<int>(vocab),
          static_cast<int>(splits),
          static_cast<int>(step_idx),
          static_cast<int32_t>(prng_seed),
          static_cast<float>(bias_scale),
          has_base,
          write_corr,
          has_corr_slots,
          compute_q_stats,
          all_greedy,
          slots_is_i64,
          ctr_is_i64);
}

}  // namespace sglang::tidar_reject_vocab
