#pragma once

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>

#include "hicache.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace sglang {

constexpr int kBlockSize = 1024;
constexpr int kInt8BlockSize = 256;
constexpr int kInt8ReduceRows = 8;  // row-stripes cooperating on Pass-1 amax reduction
#ifdef USE_ROCM
// Match MLA/MHA HiCache ROCm quotas (16 CUs out of 256 on MI355X = 6.25%):
// 2 CUs hit the per-CU HBM read/write ceiling (~54 GB/s read, ~24 GB/s write)
// before compressed BF16/Int8 transfers can saturate PCIe Gen5 x16.
constexpr int kBlockQuotaBackup = 16;
constexpr int kBlockQuotaLoad = 16;
#else
constexpr int kBlockQuotaBackup = 2;
constexpr int kBlockQuotaLoad = 2;
#endif

constexpr int kBytesPerThreadPerStep = 16;
constexpr int kBytesPerBlockPerStep = kBlockSize * kBytesPerThreadPerStep;

// Fast LDS-cached int8 quant/dequant path processes one (item, layer, head) per
// block so only d_k FP32 scales are cached in LDS (512 B for Kimi-K3.1 d_k=128).
constexpr int kMaxInt8FastHeadKDim = 512;
constexpr float kInt8ScaleEps = 1e-8f;
constexpr float kInt8QMax = 127.0f;

namespace details {

SGL_DEVICE uint16_t fp32_to_bf16_bits(float f) {
  const bf16_t b = device::cast<bf16_t>(f);
  uint16_t out;
  memcpy(&out, &b, sizeof(uint16_t));
  return out;
}

SGL_DEVICE uint32_t fp32x2_to_bf16x2_bits(float a, float b) {
  const bf16x2_t v = device::cast<bf16x2_t>(fp32x2_t{a, b});
  uint32_t out;
  memcpy(&out, &v, sizeof(uint32_t));
  return out;
}

SGL_DEVICE uint4 fp32x8_to_bf16x8(uint4 in_lo, uint4 in_hi) {
  return uint4{
      fp32x2_to_bf16x2_bits(__uint_as_float(in_lo.x), __uint_as_float(in_lo.y)),
      fp32x2_to_bf16x2_bits(__uint_as_float(in_lo.z), __uint_as_float(in_lo.w)),
      fp32x2_to_bf16x2_bits(__uint_as_float(in_hi.x), __uint_as_float(in_hi.y)),
      fp32x2_to_bf16x2_bits(__uint_as_float(in_hi.z), __uint_as_float(in_hi.w))};
}

SGL_DEVICE void bf16x8_to_fp32x8(uint4 packed, uint4& out_lo, uint4& out_hi) {
  out_lo = uint4{
      packed.x << 16,
      packed.x & 0xffff0000u,
      packed.y << 16,
      packed.y & 0xffff0000u};
  out_hi = uint4{
      packed.z << 16,
      packed.z & 0xffff0000u,
      packed.w << 16,
      packed.w & 0xffff0000u};
}

SGL_DEVICE float bf16_bits_to_fp32(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

SGL_DEVICE uint8_t quant_fp32_to_i8_bits_inv(float val, float inv_scale) {
  float q = rintf(val * inv_scale);
  q = fminf(fmaxf(q, -kInt8QMax), kInt8QMax);
  return static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(q)));
}

SGL_DEVICE uint32_t quant_fp32x4_to_i8x4_inv(float4 v, float4 inv_s) {
  const uint32_t b0 = quant_fp32_to_i8_bits_inv(v.x, inv_s.x);
  const uint32_t b1 = quant_fp32_to_i8_bits_inv(v.y, inv_s.y);
  const uint32_t b2 = quant_fp32_to_i8_bits_inv(v.z, inv_s.z);
  const uint32_t b3 = quant_fp32_to_i8_bits_inv(v.w, inv_s.w);
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

SGL_DEVICE uint4 dequant_i8x4_to_fp32x4_u4(uint32_t packed, float4 s) {
  const int8_t b0 = static_cast<int8_t>(packed & 0xffu);
  const int8_t b1 = static_cast<int8_t>((packed >> 8) & 0xffu);
  const int8_t b2 = static_cast<int8_t>((packed >> 16) & 0xffu);
  const int8_t b3 = static_cast<int8_t>((packed >> 24) & 0xffu);
  return uint4{
      __float_as_uint(static_cast<float>(b0) * s.x),
      __float_as_uint(static_cast<float>(b1) * s.y),
      __float_as_uint(static_cast<float>(b2) * s.z),
      __float_as_uint(static_cast<float>(b3) * s.w)};
}

}  // namespace details

struct MambaTransferParams {
  const char* __restrict__ src_base;
  char* __restrict__ dst_base;

  const uintptr_t* __restrict__ layer_ptrs;
  const int64_t* __restrict__ src_indices;
  const int64_t* __restrict__ dst_indices;
  int64_t item_size;
  int64_t src_layout_dim;
  int64_t dst_layout_dim;
  int64_t layer_id;
  int64_t num_items;
  int64_t num_layers;
};

struct MambaInt8TransferParams {
  const char* __restrict__ src_base;
  const float* __restrict__ scale_src_base;
  char* __restrict__ dst_base;
  float* __restrict__ scale_dst_base;

  const uintptr_t* __restrict__ layer_ptrs;
  const int64_t* __restrict__ src_indices;
  const int64_t* __restrict__ dst_indices;
  int64_t num_heads;
  int64_t head_v_dim;
  int64_t head_k_dim;
  int64_t data_layout_elems;
  int64_t scale_layout_elems;
  int64_t layer_id;
  int64_t num_items;
  int64_t num_layers;
};

__global__
__launch_bounds__(kBlockSize, 1) void transfer_mamba_load_bf16_to_fp32_kernel(
    const __grid_constant__ MambaTransferParams params) {
  // item_size stores num_elems; src_layout_dim stores host slot stride in bytes.
  // Flatten (item_id, vec_id) across the grid so even single-slot loads use all
  // CUs in the quota rather than stalling on a single CU.
  const int64_t num_elems = params.item_size;
  const int64_t src_item_bytes = num_elems * static_cast<int64_t>(sizeof(uint16_t));
  const int64_t dst_item_bytes = num_elems * static_cast<int64_t>(sizeof(float));
  constexpr int64_t kElemsPerThread = 8;
  const int64_t vecs_per_item = num_elems / kElemsPerThread;
  const int64_t vec_elems = vecs_per_item * kElemsPerThread;

  const bool base_aligned = (vecs_per_item > 0) &&
                            ((reinterpret_cast<uintptr_t>(params.src_base) & 15u) == 0) &&
                            ((reinterpret_cast<uintptr_t>(params.dst_base) & 15u) == 0) &&
                            ((params.src_layout_dim & 15) == 0) &&
                            ((src_item_bytes & 15) == 0) &&
                            ((dst_item_bytes & 15) == 0);

  if (base_aligned) {
    const int64_t total_vecs = params.num_items * vecs_per_item;
    const int64_t gtid = static_cast<int64_t>(blockIdx.x) * kBlockSize + threadIdx.x;
    const int64_t gstride = static_cast<int64_t>(gridDim.x) * kBlockSize;

    auto addr_src = [&](int64_t global_vec) -> const uint4* {
      const int64_t item_id = global_vec / vecs_per_item;
      const int64_t v = global_vec - item_id * vecs_per_item;
      const int64_t src_page = params.src_indices[item_id];
      return reinterpret_cast<const uint4*>(
          params.src_base + src_page * params.src_layout_dim + params.layer_id * src_item_bytes + v * 16);
    };
    auto addr_dst = [&](int64_t global_vec) -> uint4* {
      const int64_t item_id = global_vec / vecs_per_item;
      const int64_t v = global_vec - item_id * vecs_per_item;
      const int64_t dst_page = params.dst_indices[item_id];
      return reinterpret_cast<uint4*>(params.dst_base + dst_page * dst_item_bytes + v * 32);
    };

    if (gtid < total_vecs) {
      uint4 v_cur = device::details::load_nc(addr_src(gtid));
      int64_t gv;
      for (gv = gtid + gstride; gv < total_vecs; gv += gstride) {
        uint4 v_next = device::details::load_nc(addr_src(gv));
        uint4 out_lo, out_hi;
        details::bf16x8_to_fp32x8(v_cur, out_lo, out_hi);
        uint4* dst_u4 = addr_dst(gv - gstride);
        device::details::store_nc(dst_u4, out_lo);
        device::details::store_nc(dst_u4 + 1, out_hi);
        v_cur = v_next;
      }
      uint4 out_lo, out_hi;
      details::bf16x8_to_fp32x8(v_cur, out_lo, out_hi);
      uint4* dst_u4 = addr_dst(gv - gstride);
      device::details::store_nc(dst_u4, out_lo);
      device::details::store_nc(dst_u4 + 1, out_hi);
    }
    if (vec_elems == num_elems) return;
  }

  // Scalar tail (or unaligned fallback).
  const int tid = threadIdx.x;
  const int64_t tail_start = base_aligned ? vec_elems : 0;
  for (int64_t item_id = static_cast<int64_t>(blockIdx.x); item_id < params.num_items; item_id += gridDim.x) {
    const int64_t src_page = params.src_indices[item_id];
    const int64_t dst_page = params.dst_indices[item_id];
    const auto* src_u16 = reinterpret_cast<const uint16_t*>(
        params.src_base + src_page * params.src_layout_dim + params.layer_id * src_item_bytes);
    auto* dst_f32 = reinterpret_cast<float*>(params.dst_base + dst_page * dst_item_bytes);
    for (int64_t elem = tail_start + tid; elem < num_elems; elem += kBlockSize) {
      dst_f32[elem] = details::bf16_bits_to_fp32(src_u16[elem]);
    }
  }
}

__global__
__launch_bounds__(kBlockSize, 1) void transfer_mamba_backup_fp32_to_bf16_kernel(
    const __grid_constant__ MambaTransferParams params) {
  // item_size stores num_elems; dst_layout_dim stores host slot stride in bytes.
  const int tid = threadIdx.x;
  const int64_t num_elems = params.item_size;
  const int64_t src_item_bytes = num_elems * static_cast<int64_t>(sizeof(float));
  const int64_t dst_item_bytes = num_elems * static_cast<int64_t>(sizeof(uint16_t));
  constexpr int64_t kElemsPerThread = 8;
  constexpr int64_t kElemsPerBlock = kBlockSize * kElemsPerThread;
  const int64_t vec_elems = (num_elems / kElemsPerThread) * kElemsPerThread;
  const int64_t total_work = params.num_items * params.num_layers;

  for (int64_t work_id = static_cast<int64_t>(blockIdx.x); work_id < total_work; work_id += gridDim.x) {
    const int64_t layer_id = work_id % params.num_layers;
    const int64_t item_id = work_id / params.num_layers;

    const int64_t src_page = params.src_indices[item_id];
    const int64_t dst_page = params.dst_indices[item_id];

    const char* src = reinterpret_cast<const char*>(params.layer_ptrs[layer_id]) + src_page * src_item_bytes;
    char* dst = params.dst_base + dst_page * params.dst_layout_dim + layer_id * dst_item_bytes;

    const bool aligned = (vec_elems > 0) &&
                         ((reinterpret_cast<uintptr_t>(src) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0);
    int64_t tail_start = 0;
    if (aligned) {
      tail_start = vec_elems;
      const int64_t base = static_cast<int64_t>(tid) * kElemsPerThread;
      if (base < vec_elems) {
        uint4 lo_cur = device::details::load_nc(reinterpret_cast<const uint4*>(src + base * 4));
        uint4 hi_cur = device::details::load_nc(reinterpret_cast<const uint4*>(src + base * 4 + 16));
        int64_t elem;
        for (elem = base + kElemsPerBlock; elem < vec_elems; elem += kElemsPerBlock) {
          uint4 lo_next = device::details::load_nc(reinterpret_cast<const uint4*>(src + elem * 4));
          uint4 hi_next = device::details::load_nc(reinterpret_cast<const uint4*>(src + elem * 4 + 16));
          uint4 packed = details::fp32x8_to_bf16x8(lo_cur, hi_cur);
          device::details::store_nc(reinterpret_cast<uint4*>(dst + (elem - kElemsPerBlock) * 2), packed);
          lo_cur = lo_next;
          hi_cur = hi_next;
        }
        uint4 packed = details::fp32x8_to_bf16x8(lo_cur, hi_cur);
        device::details::store_nc(reinterpret_cast<uint4*>(dst + (elem - kElemsPerBlock) * 2), packed);
      }
    }
    const auto* src_f32 = reinterpret_cast<const float*>(src);
    auto* dst_u16 = reinterpret_cast<uint16_t*>(dst);
    for (int64_t elem = tail_start + tid; elem < num_elems; elem += kBlockSize) {
      dst_u16[elem] = details::fp32_to_bf16_bits(src_f32[elem]);
    }
  }
}

__global__
__launch_bounds__(kInt8BlockSize, 2) void transfer_mamba_backup_quant_int8_fast_kernel(
    const __grid_constant__ MambaInt8TransferParams params) {
  // Fast LDS-cached per-(item, layer, head) path:
  //   - head_k_dim % 16 == 0 and head_k_dim <= kMaxInt8FastHeadKDim (512)
  //   - Pass 1 splits d_v across row-stripes with 16B float4 loads (warming L1/L2)
  //   - Pass 2 multiplies by cached 1/scale (zero fdiv!) and issues 16B store_nc(uint4)
  __shared__ alignas(16) float s_partial[kInt8ReduceRows][kMaxInt8FastHeadKDim];
  __shared__ alignas(16) float s_scale[kMaxInt8FastHeadKDim];
  __shared__ alignas(16) float s_inv_scale[kMaxInt8FastHeadKDim];

  const int tid = threadIdx.x;
  const int64_t H = params.num_heads;
  const int64_t d_v = params.head_v_dim;
  const int64_t d_k = params.head_k_dim;
  const int64_t k_f4 = d_k / 4;
  const int64_t k_vecs_per_row = d_k / 16;
  const int64_t num_cols = H * d_k;
  const int64_t plane_size = d_v * d_k;
  const int64_t num_elems = H * plane_size;
  const int64_t head_vecs = plane_size / 16;
  const int64_t total_heads = params.num_items * params.num_layers * H;

  // Map threads to (stripe, k4) for Pass-1 vectorized reduction across d_v.
  const int64_t raw_stripes = kInt8BlockSize / k_f4;
  const int active_stripes =
      static_cast<int>(raw_stripes < 1 ? 1 : (raw_stripes > kInt8ReduceRows ? kInt8ReduceRows : raw_stripes));
  const int stripe_id = tid / static_cast<int>(k_f4);
  const int k4_id = tid - stripe_id * static_cast<int>(k_f4);

  for (int64_t work_id = static_cast<int64_t>(blockIdx.x); work_id < total_heads; work_id += gridDim.x) {
    const int64_t h = work_id % H;
    const int64_t il = work_id / H;
    const int64_t layer_id = il % params.num_layers;
    const int64_t item_id = il / params.num_layers;

    const int64_t src_page = params.src_indices[item_id];
    const int64_t dst_page = params.dst_indices[item_id];

    const float* head_src =
        reinterpret_cast<const float*>(params.layer_ptrs[layer_id]) + src_page * num_elems + h * plane_size;
    char* head_dst_q =
        params.dst_base + dst_page * params.data_layout_elems + layer_id * num_elems + h * plane_size;
    float* head_dst_s =
        params.scale_dst_base + dst_page * params.scale_layout_elems + layer_id * num_cols + h * d_k;

    const bool src_aligned = (reinterpret_cast<uintptr_t>(head_src) & 15u) == 0;

    // Pass 1: vectorized float4 absmax over d_v across active_stripes.
    if (stripe_id < active_stripes) {
      float4 amax4{0.0f, 0.0f, 0.0f, 0.0f};
      if (src_aligned) {
        const float4* src_f4 = reinterpret_cast<const float4*>(head_src);
        for (int64_t v = stripe_id; v < d_v; v += active_stripes) {
          const float4 val = src_f4[v * k_f4 + k4_id];
          amax4.x = fmaxf(amax4.x, fabsf(val.x));
          amax4.y = fmaxf(amax4.y, fabsf(val.y));
          amax4.z = fmaxf(amax4.z, fabsf(val.z));
          amax4.w = fmaxf(amax4.w, fabsf(val.w));
        }
      } else {
        for (int64_t v = stripe_id; v < d_v; v += active_stripes) {
          const float* p = head_src + v * d_k + k4_id * 4;
          amax4.x = fmaxf(amax4.x, fabsf(p[0]));
          amax4.y = fmaxf(amax4.y, fabsf(p[1]));
          amax4.z = fmaxf(amax4.z, fabsf(p[2]));
          amax4.w = fmaxf(amax4.w, fabsf(p[3]));
        }
      }
      reinterpret_cast<float4*>(s_partial[stripe_id])[k4_id] = amax4;
    }
    __syncthreads();

    // Finalize per-k scale and inv_scale across the active_stripes partial maxima.
    for (int64_t k = tid; k < d_k; k += kInt8BlockSize) {
      float amax = s_partial[0][k];
#pragma unroll
      for (int s = 1; s < kInt8ReduceRows; ++s) {
        if (s < active_stripes) {
          amax = fmaxf(amax, s_partial[s][k]);
        }
      }
      const float scale = fmaxf(amax, kInt8ScaleEps) / kInt8QMax;
      s_scale[k] = scale;
      s_inv_scale[k] = 1.0f / scale;
    }
    __syncthreads();

    // Stream FP32 scales to host pinned memory (16B vectorized).
    for (int64_t sv = tid; sv < k_f4; sv += kInt8BlockSize) {
      device::details::store_nc(
          reinterpret_cast<uint4*>(head_dst_s) + sv, reinterpret_cast<const uint4*>(s_scale)[sv]);
    }

    // Pass 2: L1/L2-warm FP32 read -> fast mul quant -> 16B store_nc(uint4) to host.
    for (int64_t vec_id = tid; vec_id < head_vecs; vec_id += kInt8BlockSize) {
      const int64_t k_vec = vec_id % k_vecs_per_row;
      float4 f0, f1, f2, f3;
      if (src_aligned) {
        const float4* src_v4 = reinterpret_cast<const float4*>(head_src + vec_id * 16);
        f0 = src_v4[0];
        f1 = src_v4[1];
        f2 = src_v4[2];
        f3 = src_v4[3];
      } else {
        const float* p = head_src + vec_id * 16;
        f0 = float4{p[0], p[1], p[2], p[3]};
        f1 = float4{p[4], p[5], p[6], p[7]};
        f2 = float4{p[8], p[9], p[10], p[11]};
        f3 = float4{p[12], p[13], p[14], p[15]};
      }
      const float4* inv_v4 = reinterpret_cast<const float4*>(s_inv_scale + k_vec * 16);
      const uint4 q_packed{
          details::quant_fp32x4_to_i8x4_inv(f0, inv_v4[0]),
          details::quant_fp32x4_to_i8x4_inv(f1, inv_v4[1]),
          details::quant_fp32x4_to_i8x4_inv(f2, inv_v4[2]),
          details::quant_fp32x4_to_i8x4_inv(f3, inv_v4[3])};
      device::details::store_nc(reinterpret_cast<uint4*>(head_dst_q) + vec_id, q_packed);
    }
    __syncthreads();
  }
}

__global__
__launch_bounds__(kBlockSize, 1) void transfer_mamba_backup_quant_int8_generic_kernel(
    const __grid_constant__ MambaInt8TransferParams params) {
  const int tid = threadIdx.x;
  const int64_t H = params.num_heads;
  const int64_t d_v = params.head_v_dim;
  const int64_t d_k = params.head_k_dim;
  const int64_t num_cols = H * d_k;
  const int64_t plane_size = d_v * d_k;
  const int64_t num_elems = H * plane_size;
  const int64_t total_work = params.num_items * params.num_layers;

  for (int64_t work_id = static_cast<int64_t>(blockIdx.x); work_id < total_work; work_id += gridDim.x) {
    const int64_t layer_id = work_id % params.num_layers;
    const int64_t item_id = work_id / params.num_layers;

    const int64_t src_page = params.src_indices[item_id];
    const int64_t dst_page = params.dst_indices[item_id];

    const float* src_f = reinterpret_cast<const float*>(params.layer_ptrs[layer_id]) + src_page * num_elems;
    int8_t* dst_q = reinterpret_cast<int8_t*>(params.dst_base) + dst_page * params.data_layout_elems + layer_id * num_elems;
    float* dst_s = params.scale_dst_base + dst_page * params.scale_layout_elems + layer_id * num_cols;

    for (int64_t col = tid; col < num_cols; col += kBlockSize) {
      const int64_t h = col / d_k;
      const int64_t k = col - h * d_k;
      const float* col_src = src_f + h * plane_size + k;
      int8_t* col_dst = dst_q + h * plane_size + k;
      float amax = 0.0f;
      for (int64_t v = 0; v < d_v; ++v) {
        amax = fmaxf(amax, fabsf(col_src[v * d_k]));
      }
      const float scale = fmaxf(amax, kInt8ScaleEps) / kInt8QMax;
      const float inv_scale = 1.0f / scale;
      dst_s[col] = scale;
      for (int64_t v = 0; v < d_v; ++v) {
        col_dst[v * d_k] = static_cast<int8_t>(details::quant_fp32_to_i8_bits_inv(col_src[v * d_k], inv_scale));
      }
    }
  }
}

__global__
__launch_bounds__(kInt8BlockSize, 2) void transfer_mamba_load_dequant_int8_fast_kernel(
    const __grid_constant__ MambaInt8TransferParams params) {
  // Per-(item, head) block mapping: even single-slot loads parallelize across
  // all H heads (e.g. 12 CUs on Kimi-K3.1) with only d_k * 4 B of LDS per block.
  __shared__ alignas(16) float s_scale[kMaxInt8FastHeadKDim];

  const int tid = threadIdx.x;
  const int64_t H = params.num_heads;
  const int64_t d_v = params.head_v_dim;
  const int64_t d_k = params.head_k_dim;
  const int64_t num_cols = H * d_k;
  const int64_t plane_size = d_v * d_k;
  const int64_t num_elems = H * plane_size;
  const int64_t head_vecs = plane_size / 16;
  const int64_t k_vecs_per_row = d_k / 16;
  const int64_t scale_vecs = d_k / 4;
  const int64_t total_heads = params.num_items * H;

  for (int64_t work_id = static_cast<int64_t>(blockIdx.x); work_id < total_heads; work_id += gridDim.x) {
    const int64_t h = work_id % H;
    const int64_t item_id = work_id / H;
    const int64_t src_page = params.src_indices[item_id];
    const int64_t dst_page = params.dst_indices[item_id];

    const char* head_src_q =
        params.src_base + src_page * params.data_layout_elems + params.layer_id * num_elems + h * plane_size;
    const float* head_src_s =
        params.scale_src_base + src_page * params.scale_layout_elems + params.layer_id * num_cols + h * d_k;
    char* head_dst_f =
        params.dst_base + (dst_page * num_elems + h * plane_size) * static_cast<int64_t>(sizeof(float));

    // Step 1: fetch this head's d_k FP32 scales once over PCIe into LDS.
    for (int64_t sv = tid; sv < scale_vecs; sv += kInt8BlockSize) {
      reinterpret_cast<uint4*>(s_scale)[sv] =
          device::details::load_nc(reinterpret_cast<const uint4*>(head_src_s) + sv);
    }
    __syncthreads();

    // Step 2: double-buffered uint4 int8 PCIe load -> FP32 dequant -> 4x uint4 HBM store.
    auto store_dequant_16 = [&](int64_t vec_id, uint4 q_val) {
      const int64_t k_vec = vec_id % k_vecs_per_row;
      const float4* sc_v4 = reinterpret_cast<const float4*>(s_scale + k_vec * 16);
      uint4* dst_u4 = reinterpret_cast<uint4*>(head_dst_f + vec_id * 64);
      device::details::store_nc(dst_u4 + 0, details::dequant_i8x4_to_fp32x4_u4(q_val.x, sc_v4[0]));
      device::details::store_nc(dst_u4 + 1, details::dequant_i8x4_to_fp32x4_u4(q_val.y, sc_v4[1]));
      device::details::store_nc(dst_u4 + 2, details::dequant_i8x4_to_fp32x4_u4(q_val.z, sc_v4[2]));
      device::details::store_nc(dst_u4 + 3, details::dequant_i8x4_to_fp32x4_u4(q_val.w, sc_v4[3]));
    };

    const int64_t base = static_cast<int64_t>(tid);
    if (base < head_vecs) {
      uint4 q_cur = device::details::load_nc(reinterpret_cast<const uint4*>(head_src_q) + base);
      int64_t vec_id;
      for (vec_id = base + kInt8BlockSize; vec_id < head_vecs; vec_id += kInt8BlockSize) {
        uint4 q_next = device::details::load_nc(reinterpret_cast<const uint4*>(head_src_q) + vec_id);
        store_dequant_16(vec_id - kInt8BlockSize, q_cur);
        q_cur = q_next;
      }
      store_dequant_16(vec_id - kInt8BlockSize, q_cur);
    }
    __syncthreads();
  }
}

__global__
__launch_bounds__(kBlockSize, 1) void transfer_mamba_load_dequant_int8_generic_kernel(
    const __grid_constant__ MambaInt8TransferParams params) {
  const int tid = threadIdx.x;
  const int64_t H = params.num_heads;
  const int64_t d_v = params.head_v_dim;
  const int64_t d_k = params.head_k_dim;
  const int64_t num_cols = H * d_k;
  const int64_t plane_size = d_v * d_k;
  const int64_t num_elems = H * plane_size;

  for (int64_t item_id = static_cast<int64_t>(blockIdx.x); item_id < params.num_items; item_id += gridDim.x) {
    const int64_t src_page = params.src_indices[item_id];
    const int64_t dst_page = params.dst_indices[item_id];

    const int8_t* src_q =
        reinterpret_cast<const int8_t*>(params.src_base) + src_page * params.data_layout_elems + params.layer_id * num_elems;
    const float* src_s = params.scale_src_base + src_page * params.scale_layout_elems + params.layer_id * num_cols;
    float* dst_f = reinterpret_cast<float*>(params.dst_base) + dst_page * num_elems;

    for (int64_t col = tid; col < num_cols; col += kBlockSize) {
      const int64_t h = col / d_k;
      const int64_t k = col - h * d_k;
      const float scale = src_s[col];
      const int8_t* col_src = src_q + h * plane_size + k;
      float* col_dst = dst_f + h * plane_size + k;
      for (int64_t v = 0; v < d_v; ++v) {
        col_dst[v * d_k] = static_cast<float>(col_src[v * d_k]) * scale;
      }
    }
  }
}

__global__
__launch_bounds__(kBlockSize, 1) void transfer_mamba_load_kernel(const __grid_constant__ MambaTransferParams params) {
  // Flatten (item_id, vec_id) across the grid so single-slot loads use multiple
  // CUs on ROCm instead of stalling on 1 block.
  const int64_t vecs_per_item = params.item_size / kBytesPerThreadPerStep;
  const int64_t total_vecs = params.num_items * vecs_per_item;
  const int64_t gtid = static_cast<int64_t>(blockIdx.x) * kBlockSize + threadIdx.x;
  const int64_t gstride = static_cast<int64_t>(gridDim.x) * kBlockSize;

  auto addr_src = [&](int64_t gv) -> const uint4* {
    const int64_t item_id = gv / vecs_per_item;
    const int64_t v = gv - item_id * vecs_per_item;
    const int64_t src_page = params.src_indices[item_id];
    return reinterpret_cast<const uint4*>(
        params.src_base + src_page * params.src_layout_dim + params.layer_id * params.item_size + v * 16);
  };
  auto addr_dst = [&](int64_t gv) -> uint4* {
    const int64_t item_id = gv / vecs_per_item;
    const int64_t v = gv - item_id * vecs_per_item;
    const int64_t dst_page = params.dst_indices[item_id];
    return reinterpret_cast<uint4*>(params.dst_base + dst_page * params.item_size + v * 16);
  };

  if (gtid < total_vecs) {
    uint4 v_cur = device::details::load_nc(addr_src(gtid));
    int64_t gv;
    for (gv = gtid + gstride; gv < total_vecs; gv += gstride) {
      uint4 v_next = device::details::load_nc(addr_src(gv));
      device::details::store_nc(addr_dst(gv - gstride), v_cur);
      v_cur = v_next;
    }
    device::details::store_nc(addr_dst(gv - gstride), v_cur);
  }
}

__global__
__launch_bounds__(kBlockSize, 1) void transfer_mamba_backup_kernel(const __grid_constant__ MambaTransferParams params) {
  const int tid = threadIdx.x;
  const int64_t total_work = params.num_items * params.num_layers;

  for (int64_t work_id = static_cast<int64_t>(blockIdx.x); work_id < total_work; work_id += gridDim.x) {
    const int64_t layer_id = work_id % params.num_layers;
    const int64_t item_id = work_id / params.num_layers;

    const int64_t src_page = params.src_indices[item_id];
    const int64_t dst_page = params.dst_indices[item_id];

    const char* src = reinterpret_cast<const char*>(params.layer_ptrs[layer_id]) + src_page * params.item_size;

    char* dst = params.dst_base + dst_page * params.dst_layout_dim + layer_id * params.item_size;

    const int64_t base = static_cast<int64_t>(tid) * kBytesPerThreadPerStep;
    if (base < params.item_size) {
      uint4 v_cur = device::details::load_nc(reinterpret_cast<const uint4*>(src + base));
      int64_t off;
      for (off = base + kBytesPerBlockPerStep; off < params.item_size; off += kBytesPerBlockPerStep) {
        uint4 v_next = device::details::load_nc(reinterpret_cast<const uint4*>(src + off));
        device::details::store_nc(reinterpret_cast<uint4*>(dst + off - kBytesPerBlockPerStep), v_cur);
        v_cur = v_next;
      }
      device::details::store_nc(reinterpret_cast<uint4*>(dst + off - kBytesPerBlockPerStep), v_cur);
    }
  }
}

struct TransferMambaKernel {
  // Load: page_first -> layer_first (single layer at a time)
  static void run_pf_lf(
      const tvm::ffi::TensorView src,
      const tvm::ffi::TensorView dst,
      const tvm::ffi::TensorView src_indices,
      const tvm::ffi::TensorView dst_indices,
      const int64_t layer_id,
      const int64_t item_size,
      const int64_t src_layout_dim) {
    using namespace host;

    auto L = SymbolicSize{"num_indices"};
    auto device_ = SymbolicDevice{};

    TensorMatcher({L})  //
        .with_dtype<int64_t>()
        .with_device<kDLGPU>(device_)
        .verify(src_indices)
        .verify(dst_indices);

    RuntimeCheck(item_size > 0, "transfer_mamba: item_size must be positive");
    RuntimeCheck(item_size % 16 == 0, "transfer_mamba: item_size must be 16-byte aligned (uint4)");
    const auto num_items = L.unwrap();
    if (num_items == 0) return;

    const auto device = device_.unwrap();
    const int64_t total_vecs = num_items * (item_size / kBytesPerThreadPerStep);
    const int64_t blocks_needed = std::max<int64_t>(1, (total_vecs + kBlockSize - 1) / kBlockSize);
    const int grid_x = static_cast<int>(std::min(static_cast<int64_t>(kBlockQuotaLoad), blocks_needed));
    dim3 grid(grid_x);

    const auto params = MambaTransferParams{
        .src_base = static_cast<const char*>(runtime::get_device_accessible_ptr(src)),
        .dst_base = static_cast<char*>(runtime::get_device_accessible_ptr(dst)),
        .layer_ptrs = nullptr,
        .src_indices = static_cast<const int64_t*>(src_indices.data_ptr()),
        .dst_indices = static_cast<const int64_t*>(dst_indices.data_ptr()),
        .item_size = item_size,
        .src_layout_dim = src_layout_dim,
        .dst_layout_dim = 0,
        .layer_id = layer_id,
        .num_items = num_items,
        .num_layers = 1,
    };

    LaunchKernel(grid, kBlockSize, device)(transfer_mamba_load_kernel, params);
  }

  // Backup: layer_first -> page_first (all layers at once)
  static void run_lf_pf(
      const tvm::ffi::TensorView src_ptrs,
      const tvm::ffi::TensorView dst,
      const tvm::ffi::TensorView src_indices,
      const tvm::ffi::TensorView dst_indices,
      const int64_t item_size,
      const int64_t dst_layout_dim,
      const int64_t num_layers) {
    using namespace host;

    auto L = SymbolicSize{"num_indices"};
    auto device_ = SymbolicDevice{};

    TensorMatcher({L})  //
        .with_dtype<int64_t>()
        .with_device<kDLGPU>(device_)
        .verify(src_indices)
        .verify(dst_indices);
    // src_ptrs is a 1D tensor of device pointers (uint64) on CUDA
    TensorMatcher({static_cast<int64_t>(num_layers)})  //
        .with_dtype<uint64_t>()
        .with_device<kDLGPU>(device_)
        .verify(src_ptrs);

    RuntimeCheck(item_size > 0, "transfer_mamba: item_size must be positive");
    RuntimeCheck(item_size % 16 == 0, "transfer_mamba: item_size must be 16-byte aligned (uint4)");
    RuntimeCheck(num_layers > 0, "transfer_mamba: num_layers must be positive");
    const auto num_items = L.unwrap();
    if (num_items == 0) return;

    const auto device = device_.unwrap();
    const int64_t total_work = num_items * num_layers;
    const int grid_x = static_cast<int>(std::min(static_cast<int64_t>(kBlockQuotaBackup), total_work));
    dim3 grid(grid_x);

    const auto params = MambaTransferParams{
        .src_base = nullptr,
        .dst_base = static_cast<char*>(runtime::get_device_accessible_ptr(dst)),
        .layer_ptrs = static_cast<const uintptr_t*>(src_ptrs.data_ptr()),
        .src_indices = static_cast<const int64_t*>(src_indices.data_ptr()),
        .dst_indices = static_cast<const int64_t*>(dst_indices.data_ptr()),
        .item_size = item_size,
        .src_layout_dim = 0,
        .dst_layout_dim = dst_layout_dim,
        .layer_id = 0,
        .num_items = num_items,
        .num_layers = num_layers,
    };

    LaunchKernel(grid, kBlockSize, device)(transfer_mamba_backup_kernel, params);
  }

  // Load (BF16 host -> FP32 device): page_first -> layer_first (single layer)
  static void run_pf_lf_bf16_to_fp32(
      const tvm::ffi::TensorView src,
      const tvm::ffi::TensorView dst,
      const tvm::ffi::TensorView src_indices,
      const tvm::ffi::TensorView dst_indices,
      const int64_t layer_id,
      const int64_t num_elems,
      const int64_t src_layout_dim) {
    using namespace host;

    auto L = SymbolicSize{"num_indices"};
    auto device_ = SymbolicDevice{};

    TensorMatcher({L})  //
        .with_dtype<int64_t>()
        .with_device<kDLGPU>(device_)
        .verify(src_indices)
        .verify(dst_indices);

    RuntimeCheck(num_elems > 0, "transfer_mamba_bf16: num_elems must be positive");
    RuntimeCheck(
        src.dtype().code == kDLBfloat && src.dtype().bits == 16,
        "transfer_mamba_bf16: src must be bfloat16");
    RuntimeCheck(
        dst.dtype().code == kDLFloat && dst.dtype().bits == 32,
        "transfer_mamba_bf16: dst must be float32");
    const auto num_items = L.unwrap();
    if (num_items == 0) return;

    const auto device = device_.unwrap();
    const int64_t total_vecs = num_items * std::max<int64_t>(1, num_elems / 8);
    const int64_t blocks_needed = std::max<int64_t>(1, (total_vecs + kBlockSize - 1) / kBlockSize);
    const int grid_x = static_cast<int>(std::min(static_cast<int64_t>(kBlockQuotaLoad), blocks_needed));
    dim3 grid(grid_x);

    const auto params = MambaTransferParams{
        .src_base = static_cast<const char*>(runtime::get_device_accessible_ptr(src)),
        .dst_base = static_cast<char*>(runtime::get_device_accessible_ptr(dst)),
        .layer_ptrs = nullptr,
        .src_indices = static_cast<const int64_t*>(src_indices.data_ptr()),
        .dst_indices = static_cast<const int64_t*>(dst_indices.data_ptr()),
        .item_size = num_elems,
        .src_layout_dim = src_layout_dim,
        .dst_layout_dim = 0,
        .layer_id = layer_id,
        .num_items = num_items,
        .num_layers = 1,
    };

    LaunchKernel(grid, kBlockSize, device)(transfer_mamba_load_bf16_to_fp32_kernel, params);
  }

  // Backup (FP32 device -> BF16 host): layer_first -> page_first (all layers)
  static void run_lf_pf_fp32_to_bf16(
      const tvm::ffi::TensorView src_ptrs,
      const tvm::ffi::TensorView dst,
      const tvm::ffi::TensorView src_indices,
      const tvm::ffi::TensorView dst_indices,
      const int64_t num_elems,
      const int64_t dst_layout_dim,
      const int64_t num_layers) {
    using namespace host;

    auto L = SymbolicSize{"num_indices"};
    auto device_ = SymbolicDevice{};

    TensorMatcher({L})  //
        .with_dtype<int64_t>()
        .with_device<kDLGPU>(device_)
        .verify(src_indices)
        .verify(dst_indices);
    TensorMatcher({static_cast<int64_t>(num_layers)})  //
        .with_dtype<uint64_t>()
        .with_device<kDLGPU>(device_)
        .verify(src_ptrs);

    RuntimeCheck(num_elems > 0, "transfer_mamba_bf16: num_elems must be positive");
    RuntimeCheck(num_layers > 0, "transfer_mamba_bf16: num_layers must be positive");
    RuntimeCheck(
        dst.dtype().code == kDLBfloat && dst.dtype().bits == 16,
        "transfer_mamba_bf16: dst must be bfloat16");
    const auto num_items = L.unwrap();
    if (num_items == 0) return;

    const auto device = device_.unwrap();
    const int64_t total_work = num_items * num_layers;
    const int grid_x = static_cast<int>(std::min(static_cast<int64_t>(kBlockQuotaBackup), total_work));
    dim3 grid(grid_x);

    const auto params = MambaTransferParams{
        .src_base = nullptr,
        .dst_base = static_cast<char*>(runtime::get_device_accessible_ptr(dst)),
        .layer_ptrs = static_cast<const uintptr_t*>(src_ptrs.data_ptr()),
        .src_indices = static_cast<const int64_t*>(src_indices.data_ptr()),
        .dst_indices = static_cast<const int64_t*>(dst_indices.data_ptr()),
        .item_size = num_elems,
        .src_layout_dim = 0,
        .dst_layout_dim = dst_layout_dim,
        .layer_id = 0,
        .num_items = num_items,
        .num_layers = num_layers,
    };

    LaunchKernel(grid, kBlockSize, device)(transfer_mamba_backup_fp32_to_bf16_kernel, params);
  }

  // Load (Int8+FP32-scale host -> FP32 device): page_first -> layer_first (single layer)
  static void run_pf_lf_dequant_int8(
      const tvm::ffi::TensorView src,
      const tvm::ffi::TensorView scale_src,
      const tvm::ffi::TensorView dst,
      const tvm::ffi::TensorView src_indices,
      const tvm::ffi::TensorView dst_indices,
      const int64_t layer_id,
      const int64_t num_heads,
      const int64_t head_v_dim,
      const int64_t head_k_dim,
      const int64_t data_layout_elems,
      const int64_t scale_layout_elems) {
    using namespace host;

    auto L = SymbolicSize{"num_indices"};
    auto device_ = SymbolicDevice{};

    TensorMatcher({L})  //
        .with_dtype<int64_t>()
        .with_device<kDLGPU>(device_)
        .verify(src_indices)
        .verify(dst_indices);

    RuntimeCheck(
        num_heads > 0 && head_v_dim > 0 && head_k_dim > 0,
        "transfer_mamba_int8: head dimensions must be positive");
    RuntimeCheck(
        src.dtype().code == kDLInt && src.dtype().bits == 8,
        "transfer_mamba_int8: src must be int8");
    RuntimeCheck(
        scale_src.dtype().code == kDLFloat && scale_src.dtype().bits == 32,
        "transfer_mamba_int8: scale_src must be float32");
    RuntimeCheck(
        dst.dtype().code == kDLFloat && dst.dtype().bits == 32,
        "transfer_mamba_int8: dst must be float32");
    const auto num_items = L.unwrap();
    if (num_items == 0) return;

    const auto device = device_.unwrap();
    const int grid_x = static_cast<int>(std::min(static_cast<int64_t>(kBlockQuotaLoad), num_items));
    dim3 grid(grid_x);

    const auto* src_ptr = static_cast<const char*>(runtime::get_device_accessible_ptr(src));
    const auto* scale_ptr = static_cast<const float*>(runtime::get_device_accessible_ptr(scale_src));
    auto* dst_ptr = static_cast<char*>(runtime::get_device_accessible_ptr(dst));

    const auto params = MambaInt8TransferParams{
        .src_base = src_ptr,
        .scale_src_base = scale_ptr,
        .dst_base = dst_ptr,
        .scale_dst_base = nullptr,
        .layer_ptrs = nullptr,
        .src_indices = static_cast<const int64_t*>(src_indices.data_ptr()),
        .dst_indices = static_cast<const int64_t*>(dst_indices.data_ptr()),
        .num_heads = num_heads,
        .head_v_dim = head_v_dim,
        .head_k_dim = head_k_dim,
        .data_layout_elems = data_layout_elems,
        .scale_layout_elems = scale_layout_elems,
        .layer_id = layer_id,
        .num_items = num_items,
        .num_layers = 1,
    };

    const bool use_fast = (head_k_dim % 16 == 0) && (head_k_dim <= kMaxInt8FastHeadKDim) &&
                          ((reinterpret_cast<uintptr_t>(src_ptr) & 15u) == 0) &&
                          ((reinterpret_cast<uintptr_t>(scale_ptr) & 15u) == 0) &&
                          ((reinterpret_cast<uintptr_t>(dst_ptr) & 15u) == 0) && (data_layout_elems % 16 == 0) &&
                          (scale_layout_elems % 4 == 0);
    if (use_fast) {
      // Each fast int8 block uses kInt8BlockSize (256) threads = 1/4 of kBlockSize (1024),
      // so allowing 2x blocks keeps total threads at half of the FP32/BF16 quota while
      // maintaining full per-CU occupancy to saturate PCIe Gen5 x16.
      const int64_t total_heads = num_items * num_heads;
      const int fast_grid_x =
          static_cast<int>(std::min(static_cast<int64_t>(kBlockQuotaLoad) * 2, total_heads));
      LaunchKernel(dim3(fast_grid_x), kInt8BlockSize, device)(transfer_mamba_load_dequant_int8_fast_kernel, params);
    } else {
      LaunchKernel(grid, kBlockSize, device)(transfer_mamba_load_dequant_int8_generic_kernel, params);
    }
  }

  // Backup (FP32 device -> Int8+FP32-scale host): layer_first -> page_first (all layers)
  static void run_lf_pf_quant_int8(
      const tvm::ffi::TensorView src_ptrs,
      const tvm::ffi::TensorView dst,
      const tvm::ffi::TensorView scale_dst,
      const tvm::ffi::TensorView src_indices,
      const tvm::ffi::TensorView dst_indices,
      const int64_t num_heads,
      const int64_t head_v_dim,
      const int64_t head_k_dim,
      const int64_t data_layout_elems,
      const int64_t scale_layout_elems,
      const int64_t num_layers) {
    using namespace host;

    auto L = SymbolicSize{"num_indices"};
    auto device_ = SymbolicDevice{};

    TensorMatcher({L})  //
        .with_dtype<int64_t>()
        .with_device<kDLGPU>(device_)
        .verify(src_indices)
        .verify(dst_indices);
    TensorMatcher({static_cast<int64_t>(num_layers)})  //
        .with_dtype<uint64_t>()
        .with_device<kDLGPU>(device_)
        .verify(src_ptrs);

    RuntimeCheck(
        num_heads > 0 && head_v_dim > 0 && head_k_dim > 0 && num_layers > 0,
        "transfer_mamba_int8: head dimensions and num_layers must be positive");
    RuntimeCheck(
        dst.dtype().code == kDLInt && dst.dtype().bits == 8,
        "transfer_mamba_int8: dst must be int8");
    RuntimeCheck(
        scale_dst.dtype().code == kDLFloat && scale_dst.dtype().bits == 32,
        "transfer_mamba_int8: scale_dst must be float32");
    const auto num_items = L.unwrap();
    if (num_items == 0) return;

    const auto device = device_.unwrap();
    const int64_t total_work = num_items * num_layers;
    const int grid_x = static_cast<int>(std::min(static_cast<int64_t>(kBlockQuotaBackup), total_work));
    dim3 grid(grid_x);

    auto* dst_ptr = static_cast<char*>(runtime::get_device_accessible_ptr(dst));
    auto* scale_ptr = static_cast<float*>(runtime::get_device_accessible_ptr(scale_dst));

    const auto params = MambaInt8TransferParams{
        .src_base = nullptr,
        .scale_src_base = nullptr,
        .dst_base = dst_ptr,
        .scale_dst_base = scale_ptr,
        .layer_ptrs = static_cast<const uintptr_t*>(src_ptrs.data_ptr()),
        .src_indices = static_cast<const int64_t*>(src_indices.data_ptr()),
        .dst_indices = static_cast<const int64_t*>(dst_indices.data_ptr()),
        .num_heads = num_heads,
        .head_v_dim = head_v_dim,
        .head_k_dim = head_k_dim,
        .data_layout_elems = data_layout_elems,
        .scale_layout_elems = scale_layout_elems,
        .layer_id = 0,
        .num_items = num_items,
        .num_layers = num_layers,
    };

    const bool use_fast = (head_k_dim % 16 == 0) && (head_k_dim <= kMaxInt8FastHeadKDim) &&
                          ((reinterpret_cast<uintptr_t>(dst_ptr) & 15u) == 0) &&
                          ((reinterpret_cast<uintptr_t>(scale_ptr) & 15u) == 0) && (data_layout_elems % 16 == 0) &&
                          (scale_layout_elems % 4 == 0);
    if (use_fast) {
      const int64_t total_heads = num_items * num_layers * num_heads;
      const int fast_grid_x =
          static_cast<int>(std::min(static_cast<int64_t>(kBlockQuotaBackup) * 2, total_heads));
      LaunchKernel(dim3(fast_grid_x), kInt8BlockSize, device)(transfer_mamba_backup_quant_int8_fast_kernel, params);
    } else {
      LaunchKernel(grid, kBlockSize, device)(transfer_mamba_backup_quant_int8_generic_kernel, params);
    }
  }
};

}  // namespace sglang
