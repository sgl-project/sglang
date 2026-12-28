// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// SM89+ PTX m16n8k32 FP8 MQA indexer scoring kernels for QSA (Qwen Sparse Attention).
// Covers both paged decode/verify (KCache [num_pages, 16, 1, 128]) and
// request-relative packed prefill (flat K [keys, 128]).

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang::qsa_mqa {

SGL_DEVICE void mma_m16n8k32_fp8_f32(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0;
  (void)d1;
  (void)d2;
  (void)d3;
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;
  (void)b0;
  (void)b1;
#endif
}

template <int kGroupRows, int kWarpsPerCta>
__global__ void qsa_mqa_decode_grouped_fp8_kernel(
    const uint8_t* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ context_lens,
    float* __restrict__ logits,
    int batch,
    int64_t q_row_stride,
    int max_pages,
    int max_model_len,
    int min_scored_len,
    float inv_scale) {
  const int req = blockIdx.x;
  const int cta = blockIdx.y;
  const int ctas_per_req = gridDim.y;
  const int row_base = req * kGroupRows;
  if (row_base >= batch || max_pages <= 0) return;

  const int table_row = min(row_base + kGroupRows - 1, batch - 1);
  const int max_ctx = context_lens[table_row];
  if (max_ctx <= min_scored_len) return;

  const int num_pages = min((max_ctx + 15) >> 4, max_pages);
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group_id = lane >> 2;
  const int tid = lane & 3;

  constexpr int kNumNTiles = (kGroupRows * 4 + 7) / 8;
  uint32_t b0[kNumNTiles][4];
  uint32_t b1[kNumNTiles][4];
#pragma unroll
  for (int nt = 0; nt < kNumNTiles; ++nt) {
    const int vec_idx = nt * 8 + group_id;
    const int qi = vec_idx >> 2;
    const int hi = vec_idx & 3;
    const int row_idx = row_base + qi;
    if (qi < kGroupRows && row_idx < batch) {
      const uint8_t* q_ptr = q + static_cast<int64_t>(row_idx) * q_row_stride + hi * 128;
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        b0[nt][kc] = *reinterpret_cast<const uint32_t*>(q_ptr + kc * 32 + tid * 4);
        b1[nt][kc] = *reinterpret_cast<const uint32_t*>(q_ptr + kc * 32 + 16 + tid * 4);
      }
    } else {
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        b0[nt][kc] = 0u;
        b1[nt][kc] = 0u;
      }
    }
  }

  int row_ctx[kGroupRows];
#pragma unroll
  for (int qi = 0; qi < kGroupRows; ++qi) {
    const int r = row_base + qi;
    row_ctx[qi] = (r < batch) ? context_lens[r] : 0;
  }

  __shared__ __align__(16) uint8_t s_k[kWarpsPerCta][16][144];
  uint8_t* my_sk = &s_k[warp_id][0][0];

  const int32_t* pt_row = page_table + static_cast<int64_t>(table_row) * max_pages;
  const int page_stride = ctas_per_req * kWarpsPerCta;
  const int u4_row = lane >> 3;
  const int u4_col_byte = (lane & 7) << 4;

  for (int p = cta * kWarpsPerCta + warp_id; p < num_pages; p += page_stride) {
    const int phys_page = __ldg(pt_row + p);
    const uint8_t* k_page = k_cache + static_cast<int64_t>(phys_page) * (16 * 128);

#pragma unroll
    for (int r4 = 0; r4 < 4; ++r4) {
      const int r = r4 * 4 + u4_row;
      const uint4 val = *reinterpret_cast<const uint4*>(k_page + r * 128 + u4_col_byte);
      *reinterpret_cast<uint4*>(my_sk + r * 144 + u4_col_byte) = val;
    }
    __syncwarp();

    float d[kNumNTiles][4];
#pragma unroll
    for (int nt = 0; nt < kNumNTiles; ++nt) {
      d[nt][0] = 0.f;
      d[nt][1] = 0.f;
      d[nt][2] = 0.f;
      d[nt][3] = 0.f;
    }

    const uint8_t* r0_ptr = my_sk + group_id * 144;
    const uint8_t* r8_ptr = my_sk + (group_id + 8) * 144;

#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
      const int off0 = kc * 32 + tid * 4;
      const int off1 = off0 + 16;
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(r0_ptr + off0);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(r8_ptr + off0);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(r0_ptr + off1);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(r8_ptr + off1);
#pragma unroll
      for (int nt = 0; nt < kNumNTiles; ++nt) {
        mma_m16n8k32_fp8_f32(d[nt][0], d[nt][1], d[nt][2], d[nt][3], a0, a1, a2, a3, b0[nt][kc], b1[nt][kc]);
      }
    }

    const int pos0 = p * 16 + group_id;
    const int pos8 = pos0 + 8;
#pragma unroll
    for (int nt = 0; nt < kNumNTiles; ++nt) {
      float s0 = fmaxf(d[nt][0], 0.f) + fmaxf(d[nt][1], 0.f);
      float s8 = fmaxf(d[nt][2], 0.f) + fmaxf(d[nt][3], 0.f);
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
      s8 += __shfl_xor_sync(0xffffffffu, s8, 1);
      if ((tid & 1) == 0) {
        const int qi = nt * 2 + (tid >> 1);
        if (qi < kGroupRows) {
          const int ctx_len = row_ctx[qi];
          if (ctx_len > min_scored_len) {
            float* out_row = logits + static_cast<int64_t>(row_base + qi) * max_model_len;
            if (pos0 < ctx_len && pos0 < max_model_len) out_row[pos0] = s0 * inv_scale;
            if (pos8 < ctx_len && pos8 < max_model_len) out_row[pos8] = s8 * inv_scale;
          }
        }
      }
    }
  }
}

__global__ void __launch_bounds__(256, 3) qsa_mqa_prefill_relative_fp8_q32_kernel(
    const uint8_t* __restrict__ q,
    const uint8_t* __restrict__ k,
    const int32_t* __restrict__ starts,
    const int32_t* __restrict__ ends,
    float* __restrict__ logits,
    int rows,
    int keys,
    int width,
    int key_splits,
    float inv_scale) {
  constexpr int kQTile = 32;
  constexpr int kKTile = 64;
  constexpr int kWarps = 8;
  constexpr int kRowsPerWarp = 4;
  constexpr int kNumNTiles = 2;

  const int cta_row_base = blockIdx.x * kQTile;
  if (cta_row_base >= rows) return;

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group_id = lane >> 2;
  const int tid = lane & 3;

  __shared__ int s_start_min;
  __shared__ int s_end_max;
  __shared__ int s_starts[kQTile];
  __shared__ int s_ends[kQTile];

  if (threadIdx.x < kQTile) {
    const int r = cta_row_base + threadIdx.x;
    int st = (r < rows) ? starts[r] : keys;
    int en = (r < rows) ? ends[r] : 0;
    st = max(0, min(st, keys));
    en = max(0, min(en, keys));
    s_starts[threadIdx.x] = st;
    s_ends[threadIdx.x] = en;
  }
  __syncthreads();

  if (warp_id == 0) {
    int mn = (cta_row_base + lane < rows) ? s_starts[lane] : keys;
    int mx = (cta_row_base + lane < rows) ? s_ends[lane] : 0;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      mn = min(mn, __shfl_down_sync(0xffffffffu, mn, off));
      mx = max(mx, __shfl_down_sync(0xffffffffu, mx, off));
    }
    if (lane == 0) {
      s_start_min = mn;
      s_end_max = mx;
    }
  }
  __syncthreads();

  const int start_min = s_start_min;
  const int end_max = s_end_max;
  if (end_max <= start_min) return;

  const int total_tiles = (end_max - start_min + kKTile - 1) / kKTile;
  const int tiles_per_split = (total_tiles + key_splits - 1) / key_splits;
  const int tile_begin = blockIdx.y * tiles_per_split;
  const int tile_end = min(total_tiles, tile_begin + tiles_per_split);
  if (tile_begin >= tile_end) return;

  const int warp_row_base = cta_row_base + warp_id * kRowsPerWarp;
  int my_starts[kRowsPerWarp];
  int my_ends[kRowsPerWarp];
#pragma unroll
  for (int qi = 0; qi < kRowsPerWarp; ++qi) {
    my_starts[qi] = s_starts[warp_id * kRowsPerWarp + qi];
    my_ends[qi] = s_ends[warp_id * kRowsPerWarp + qi];
  }

  uint32_t b0[kNumNTiles][4];
  uint32_t b1[kNumNTiles][4];
#pragma unroll
  for (int nt = 0; nt < kNumNTiles; ++nt) {
    const int vec_idx = nt * 8 + group_id;
    const int qi = vec_idx >> 2;
    const int hi = vec_idx & 3;
    const int r = warp_row_base + qi;
    if (r < rows) {
      const uint8_t* q_ptr = q + static_cast<int64_t>(r) * 512 + hi * 128;
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        b0[nt][kc] = *reinterpret_cast<const uint32_t*>(q_ptr + kc * 32 + tid * 4);
        b1[nt][kc] = *reinterpret_cast<const uint32_t*>(q_ptr + kc * 32 + 16 + tid * 4);
      }
    } else {
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        b0[nt][kc] = 0u;
        b1[nt][kc] = 0u;
      }
    }
  }

  __shared__ __align__(16) uint8_t s_k[kKTile][144];
  __shared__ __align__(16) float s_out[kWarps][kRowsPerWarp][kKTile];

  const int ld_col_byte = (threadIdx.x & 7) << 4;
  const int ld_row_base = threadIdx.x >> 3;

  for (int ti = tile_begin; ti < tile_end; ++ti) {
    const int key_base = start_min + ti * kKTile;

#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
      const int kr = iter * 32 + ld_row_base;
      const int gk = key_base + kr;
      const uint4 val = (gk < keys)
                            ? __ldg(reinterpret_cast<const uint4*>(k + static_cast<int64_t>(gk) * 128 + ld_col_byte))
                            : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&s_k[kr][ld_col_byte]) = val;
    }
    __syncthreads();

#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      float d[kNumNTiles][4];
#pragma unroll
      for (int nt = 0; nt < kNumNTiles; ++nt) {
        d[nt][0] = 0.f;
        d[nt][1] = 0.f;
        d[nt][2] = 0.f;
        d[nt][3] = 0.f;
      }
      const uint8_t* r0_ptr = &s_k[kb * 16 + group_id][0];
      const uint8_t* r8_ptr = &s_k[kb * 16 + group_id + 8][0];

#pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        const int off0 = kc * 32 + tid * 4;
        const int off1 = off0 + 16;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(r0_ptr + off0);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(r8_ptr + off0);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(r0_ptr + off1);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(r8_ptr + off1);
#pragma unroll
        for (int nt = 0; nt < kNumNTiles; ++nt) {
          mma_m16n8k32_fp8_f32(d[nt][0], d[nt][1], d[nt][2], d[nt][3], a0, a1, a2, a3, b0[nt][kc], b1[nt][kc]);
        }
      }

      const int k0 = kb * 16 + group_id;
      const int k8 = k0 + 8;
#pragma unroll
      for (int nt = 0; nt < kNumNTiles; ++nt) {
        float s0 = fmaxf(d[nt][0], 0.f) + fmaxf(d[nt][1], 0.f);
        float s8 = fmaxf(d[nt][2], 0.f) + fmaxf(d[nt][3], 0.f);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
        s8 += __shfl_xor_sync(0xffffffffu, s8, 1);
        if ((tid & 1) == 0) {
          const int qi = nt * 2 + (tid >> 1);
          s_out[warp_id][qi][k0] = s0 * inv_scale;
          s_out[warp_id][qi][k8] = s8 * inv_scale;
        }
      }
    }
    __syncwarp();

#pragma unroll
    for (int qi = 0; qi < kRowsPerWarp; ++qi) {
      const int r = warp_row_base + qi;
      if (r >= rows) continue;
      const int st = my_starts[qi];
      const int en = my_ends[qi];
      const int col_base = key_base - st;
      const int row_len = en - st;
      const int max_col = min(width, row_len);
      if (col_base + kKTile <= 0 || col_base >= max_col) continue;

      float* out_row = logits + static_cast<int64_t>(r) * width;
      if (col_base >= 0 && col_base + kKTile <= max_col &&
          ((reinterpret_cast<uintptr_t>(out_row + col_base)) & 15) == 0) {
        if (lane < 16) {
          const float4 v4 = *reinterpret_cast<const float4*>(&s_out[warp_id][qi][lane * 4]);
          *reinterpret_cast<float4*>(out_row + col_base + lane * 4) = v4;
        }
      } else {
        const int c0 = col_base + lane;
        if (c0 >= 0 && c0 < max_col) out_row[c0] = s_out[warp_id][qi][lane];
        const int c1 = col_base + lane + 32;
        if (c1 >= 0 && c1 < max_col) out_row[c1] = s_out[warp_id][qi][lane + 32];
      }
    }
    __syncthreads();
  }
}

template <int kGroupRows>
void launch_decode(
    const dim3& grid,
    DLDevice dev,
    const uint8_t* q_ptr,
    const uint8_t* k_ptr,
    const int32_t* pt_ptr,
    const int32_t* cl_ptr,
    float* out_ptr,
    int batch,
    int64_t q_row_stride,
    int max_pages,
    int max_model_len,
    int min_scored_len,
    float inv_scale) {
  host::LaunchKernel(grid, dim3(128), dev)(
      qsa_mqa_decode_grouped_fp8_kernel<kGroupRows, 4>,
      q_ptr,
      k_ptr,
      pt_ptr,
      cl_ptr,
      out_ptr,
      batch,
      q_row_stride,
      max_pages,
      max_model_len,
      min_scored_len,
      inv_scale);
}

void qsa_mqa_decode_fp8(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k_cache,
    tvm::ffi::TensorView page_table,
    tvm::ffi::TensorView context_lens,
    tvm::ffi::TensorView logits,
    int64_t group_rows,
    int64_t ctas_per_req,
    int64_t min_scored_len,
    double score_scale) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();

  auto batch = SymbolicSize{"batch"};
  auto q_heads = SymbolicSize{"q_heads"};
  auto num_pages = SymbolicSize{"num_pages"};
  auto max_pages = SymbolicSize{"max_pages"};
  auto max_model_len = SymbolicSize{"max_model_len"};

  TensorMatcher({batch, q_heads, 128}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(4).verify(q);
  TensorMatcher({num_pages, 16, 1, 128})
      .with_dtype<fp8_e4m3_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(k_cache);
  TensorMatcher({batch, max_pages}).with_dtype<int32_t>().with_device(device).verify(page_table);
  TensorMatcher({batch}).with_dtype<int32_t>().with_device(device).verify(context_lens);
  TensorMatcher({batch, max_model_len}).with_dtype<fp32_t>().with_device(device).verify(logits);

  const int64_t batch_size = batch.unwrap();
  const int64_t max_pages_val = max_pages.unwrap();
  const int64_t max_len_val = max_model_len.unwrap();
  CHECK_HOST(q_heads.unwrap() >= 4) << "qsa_mqa_decode_fp8 requires q_heads >= 4";
  CHECK_HOST(ctas_per_req >= 1) << "qsa_mqa_decode_fp8 requires ctas_per_req >= 1";
  if (batch_size <= 0 || max_pages_val <= 0 || max_len_val <= 0) return;

  const int64_t q_row_stride = q.stride(0);
  const uint32_t num_reqs = static_cast<uint32_t>(div_ceil(batch_size, group_rows));
  const dim3 grid(num_reqs, static_cast<uint32_t>(ctas_per_req));
  const float inv_scale = 1.0f / static_cast<float>(score_scale);
  const DLDevice dev = device.unwrap();

  const auto* q_ptr = static_cast<const uint8_t*>(q.data_ptr());
  const auto* k_ptr = static_cast<const uint8_t*>(k_cache.data_ptr());
  const auto* pt_ptr = static_cast<const int32_t*>(page_table.data_ptr());
  const auto* cl_ptr = static_cast<const int32_t*>(context_lens.data_ptr());
  auto* out_ptr = static_cast<float*>(logits.data_ptr());

  switch (group_rows) {
    case 1:
      launch_decode<1>(
          grid,
          dev,
          q_ptr,
          k_ptr,
          pt_ptr,
          cl_ptr,
          out_ptr,
          static_cast<int>(batch_size),
          q_row_stride,
          static_cast<int>(max_pages_val),
          static_cast<int>(max_len_val),
          static_cast<int>(min_scored_len),
          inv_scale);
      break;
    case 2:
      launch_decode<2>(
          grid,
          dev,
          q_ptr,
          k_ptr,
          pt_ptr,
          cl_ptr,
          out_ptr,
          static_cast<int>(batch_size),
          q_row_stride,
          static_cast<int>(max_pages_val),
          static_cast<int>(max_len_val),
          static_cast<int>(min_scored_len),
          inv_scale);
      break;
    case 3:
      launch_decode<3>(
          grid,
          dev,
          q_ptr,
          k_ptr,
          pt_ptr,
          cl_ptr,
          out_ptr,
          static_cast<int>(batch_size),
          q_row_stride,
          static_cast<int>(max_pages_val),
          static_cast<int>(max_len_val),
          static_cast<int>(min_scored_len),
          inv_scale);
      break;
    case 4:
      launch_decode<4>(
          grid,
          dev,
          q_ptr,
          k_ptr,
          pt_ptr,
          cl_ptr,
          out_ptr,
          static_cast<int>(batch_size),
          q_row_stride,
          static_cast<int>(max_pages_val),
          static_cast<int>(max_len_val),
          static_cast<int>(min_scored_len),
          inv_scale);
      break;
    default:
      CHECK_HOST(false) << "Unsupported group_rows for qsa_mqa_decode_fp8: " << group_rows;
  }
}

void qsa_mqa_prefill_relative_fp8(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView row_starts,
    tvm::ffi::TensorView row_ends,
    tvm::ffi::TensorView logits,
    double score_scale,
    int64_t key_splits) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();

  auto rows = SymbolicSize{"rows"};
  auto keys = SymbolicSize{"keys"};
  auto width = SymbolicSize{"width"};

  TensorMatcher({rows, 4, 128}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(4).verify(q);
  TensorMatcher({keys, 128}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(k);
  TensorMatcher({rows}).with_dtype<int32_t>().with_device(device).verify(row_starts);
  TensorMatcher({rows}).with_dtype<int32_t>().with_device(device).verify(row_ends);
  TensorMatcher({rows, width}).with_dtype<fp32_t>().with_device(device).verify(logits);

  const int64_t num_rows = rows.unwrap();
  const int64_t num_keys = keys.unwrap();
  const int64_t width_val = width.unwrap();
  if (num_rows <= 0 || num_keys <= 0 || width_val <= 0) return;

  const int splits = static_cast<int>(key_splits > 1 ? key_splits : 1);
  const dim3 grid(static_cast<uint32_t>(div_ceil(num_rows, int64_t{32})), static_cast<uint32_t>(splits));
  const float inv_scale = 1.0f / static_cast<float>(score_scale);

  LaunchKernel(grid, dim3(256), device.unwrap())(
      qsa_mqa_prefill_relative_fp8_q32_kernel,
      static_cast<const uint8_t*>(q.data_ptr()),
      static_cast<const uint8_t*>(k.data_ptr()),
      static_cast<const int32_t*>(row_starts.data_ptr()),
      static_cast<const int32_t*>(row_ends.data_ptr()),
      static_cast<float*>(logits.data_ptr()),
      static_cast<int>(num_rows),
      static_cast<int>(num_keys),
      static_cast<int>(width_val),
      splits,
      inv_scale);
}

}  // namespace sglang::qsa_mqa
