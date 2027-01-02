// SPDX-License-Identifier: Apache-2.0
// Direct token-major NVFP4 QSA sparse paged decode/verify attention (head_dim 256).
//
// Reads SGLang token-major NVFP4 KV pools ([slots, H_kv, 128] uint8 E2M1x2 codes
// + [slots, H_kv, 16] uint8 E4M3 block-16 scales) directly via req_to_token[req, pos]
// and seq_lens[row], eliminating KV gather copies, scratch buffers, FP8 Q/O casts,
// and the separate sigmoid output gate kernel.
//
// Uses exact 2^120 / 2^-120 prmt NVFP4->BF16 dequantization and mma.sync.m16n8k16
// BF16->FP32 accumulation; portable across SM80, SM89, SM90a, SM100, SM103, and SM120.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <limits>

namespace sglang::qsa_nvfp4_sparse_decode {

inline constexpr uint32_t kHeadDim = 256;
inline constexpr uint32_t kCodeBytes = kHeadDim / 2;             // 128 B
inline constexpr uint32_t kScaleBytes = kHeadDim / 16;           //  16 B
inline constexpr uint32_t kRowBytes = kCodeBytes + kScaleBytes;  // 144 B (bank-conflict-free!)
inline constexpr uint32_t kTileTokens = 64;
inline constexpr uint32_t kNumWarps = 4;
inline constexpr uint32_t kNumThreads = kNumWarps * 32;           // 128
inline constexpr uint32_t kWarpTokens = kTileTokens / kNumWarps;  // 16
inline constexpr uint32_t kQkTiles = kWarpTokens / 8;             //  2
inline constexpr uint32_t kMergeWarps = 8;
inline constexpr int kMergeDepth = 8;
inline constexpr float kMaskedScore = -1.0e20f;
inline constexpr float kNegInf = -std::numeric_limits<float>::infinity();
inline constexpr uint32_t kLog2eBits = 0x3FB8AA3Bu;

struct Params {
  const __nv_bfloat16* q;       // [rows, H_q, 256]
  const uint8_t* k_data;        // [slots, H_kv, 128]
  const uint8_t* v_data;        // [slots, H_kv, 128]
  const uint8_t* k_sf;          // [slots, H_kv, 16]
  const uint8_t* v_sf;          // [slots, H_kv, 16]
  const int32_t* req_to_token;  // [max_reqs, req_stride]
  const int32_t* row_req;       // [rows]
  const int32_t* indices;       // [rows, topk]
  const int32_t* seq_lens;      // [rows]
  const __nv_bfloat16* gate;    // optional strided [rows, H_q, 256] or nullptr
  __nv_bfloat16* out;           // [rows, H_q, 256]
  float* partial_out;           // [num_splits, rows, H_q, 256]
  float* partial_lse;           // [num_splits, rows, H_q]
  int64_t q_stride_row;
  int64_t q_stride_head;
  int64_t data_stride_slot;
  int64_t data_stride_head;
  int64_t sf_stride_slot;
  int64_t sf_stride_head;
  int64_t req_stride;
  int64_t indices_stride_row;
  int64_t gate_stride_row;
  int64_t gate_stride_head;
  int64_t out_stride_row;
  int64_t out_stride_head;
  float score_scale;  // scale * log2(e)
  int32_t num_rows;
  int32_t num_qo_heads;
  int32_t group_size;
  int32_t num_slots;
  int32_t num_requests;
  int32_t table_width;
  int32_t topk;
  int32_t num_splits;
  int32_t num_tiles;
};

struct MergeParams {
  const __nv_bfloat16* gate;
  __nv_bfloat16* out;
  const float* partial_out;
  const float* partial_lse;
  int64_t gate_stride_row;
  int64_t gate_stride_head;
  int64_t out_stride_row;
  int64_t out_stride_head;
  int32_t num_rows;
  int32_t num_qo_heads;
  int32_t num_splits;
};

struct alignas(16) SharedStorage {
  uint8_t k[2][kTileTokens][kRowBytes];
  uint8_t v[2][kTileTokens][kRowBytes];
  uint4 q[kHeadDim / 16][32];
  uint4 p[kTileTokens / 16][32];
  float row_max[kNumWarps][16];
  float row_sum[kNumWarps][16];
};

__device__ __forceinline__ float ptx_exp2(float x) {
  float y;
  asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float ptx_log2(float x) {
  float y;
  asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}

__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
  __nv_bfloat162 x = *reinterpret_cast<const __nv_bfloat162*>(&a);
  __nv_bfloat162 y = *reinterpret_cast<const __nv_bfloat162*>(&b);
  __nv_bfloat162 z = __hmul2(x, y);
  return *reinterpret_cast<const uint32_t*>(&z);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t packed;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(hi), "f"(lo));
  return packed;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n16k16_bf16(float* c, const uint4& a, const uint32_t* b) {
  mma_m16n8k16_bf16(c, a, b[0], b[1]);
  mma_m16n8k16_bf16(c + 4, a, b[2], b[3]);
}

__device__ __forceinline__ uint32_t qk_dim(uint32_t step, uint32_t t) {
  return 64 * t + 4 * step;
}

// Exact E2M1 x8 -> BF16 x8 times 2^120 via byte-permute LUTs.
// Nibble 2k -> low bf16 of d[k], nibble 2k+1 -> high bf16 of d[k].
__device__ __forceinline__ void e2m1x8_to_bf16x8_exact(uint32_t packed, uint32_t* d) {
  constexpr uint32_t kHi0 = 0x7B7B7B00u, kHi1 = 0x7C7C7C7Cu;
  constexpr uint32_t kLo0 = 0xC0800000u, kLo1 = 0xC0804000u;
  const uint32_t mag = packed & 0x77777777u;
  const uint32_t mag_b = prmt(mag, mag, 0x3232u);
  uint32_t hi_a = prmt(kHi0, kHi1, mag);
  uint32_t hi_b = prmt(kHi0, kHi1, mag_b);
  const uint32_t lo_a = prmt(kLo0, kLo1, mag);
  const uint32_t lo_b = prmt(kLo0, kLo1, mag_b);
  hi_a |= prmt(packed << 4, packed, 0x5140u) & 0x80808080u;
  hi_b |= prmt(packed << 4, packed, 0x7362u) & 0x80808080u;
  d[0] = prmt(lo_a, hi_a, 0x5140u);
  d[1] = prmt(lo_a, hi_a, 0x7362u);
  d[2] = prmt(lo_b, hi_b, 0x5140u);
  d[3] = prmt(lo_b, hi_b, 0x7362u);
}

// Paired for PV: nibbles (0,4), (1,5), (2,6), (3,7) paired -> each output holds 1 dim of 2 tokens!
__device__ __forceinline__ void e2m1x8_pairs_to_bf16x8_exact(uint32_t packed, uint32_t* d) {
  constexpr uint32_t kHi0 = 0x7B7B7B00u, kHi1 = 0x7C7C7C7Cu;
  constexpr uint32_t kLo0 = 0xC0800000u, kLo1 = 0xC0804000u;
  const uint32_t mag = packed & 0x77777777u;
  const uint32_t mag_b = prmt(mag, mag, 0x3232u);
  uint32_t hi_a = prmt(kHi0, kHi1, mag);
  uint32_t hi_b = prmt(kHi0, kHi1, mag_b);
  const uint32_t lo_a = prmt(kLo0, kLo1, mag);
  const uint32_t lo_b = prmt(kLo0, kLo1, mag_b);
  hi_a |= prmt(packed << 4, packed, 0x5140u) & 0x80808080u;
  hi_b |= prmt(packed << 4, packed, 0x7362u) & 0x80808080u;
  // packed has byte0 = tok0(d0,d1), byte1 = tok1(d0,d1), byte2 = tok0(d2,d3), byte3 = tok1(d2,d3)
  // So nib0=tok0_d0, nib1=tok0_d1, nib2=tok1_d0, nib3=tok1_d1!
  //   d[0] = (tok1_d0, tok0_d0) = {hi_a[2], lo_a[2], hi_a[0], lo_a[0]} -> prmt(lo_a, hi_a, 0x6240u)!
  //   d[1] = (tok1_d1, tok0_d1) = {hi_a[3], lo_a[3], hi_a[1], lo_a[1]} -> prmt(lo_a, hi_a, 0x7351u)!
  //   d[2] = (tok1_d2, tok0_d2) -> prmt(lo_b, hi_b, 0x6240u)!
  //   d[3] = (tok1_d3, tok0_d3) -> prmt(lo_b, hi_b, 0x7351u)!
  d[0] = prmt(lo_a, hi_a, 0x6240u);
  d[1] = prmt(lo_a, hi_a, 0x7351u);
  d[2] = prmt(lo_b, hi_b, 0x6240u);
  d[3] = prmt(lo_b, hi_b, 0x7351u);
}

// Exact E4M3 x4 -> BF16 x4 times 2^-120
// Input q has bytes (b3, b2, b1, b0):
//   returns make_uint2(bf16x2(b1, b0), bf16x2(b3, b2))
__device__ __forceinline__ uint2 e4m3x4_to_bf16x4_x2m120(uint32_t q) {
  q = __byte_perm(q, q, 0x1302u);
  return make_uint2(
      (q & 0x80008000u) | ((q & 0x7F007F00u) >> 4), ((q << 8) & 0x80008000u) | (((q << 8) & 0x7F007F00u) >> 4));
}

struct Nvfp4Sources {
  int64_t data[4];
  int64_t sf;
  uint32_t valid;
};

__device__ __forceinline__ Nvfp4Sources
gather_nvfp4(int64_t data_offset, int64_t sf_offset, uint32_t valid, uint32_t lane) {
  Nvfp4Sources s;
  s.valid = 0;
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t token = (lane >> 3) + 4 * i;
    s.data[i] = __shfl_sync(0xffffffffu, data_offset, token) + 16 * (lane & 7);
    s.valid |= ((valid >> token) & 1u) << i;
  }
  s.sf = __shfl_sync(0xffffffffu, sf_offset, lane & 15);
  s.valid |= (lane < 16 ? (valid >> lane) & 1u : 0u) << 4;
  return s;
}

__device__ __forceinline__ void pred_load_128b_evict_first(void* smem, const void* gmem, bool pred) {
  const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" ::"r"(dst),
               "l"(gmem),
               "r"(pred ? 16 : 0),
               "l"(0x12F0000000000000ull)
               : "memory");
}

__device__ __forceinline__ void
copy_nvfp4(uint8_t* rows, const uint8_t* data, const uint8_t* sf, const Nvfp4Sources& s, uint32_t lane) {
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    pred_load_128b_evict_first(
        rows + ((lane >> 3) + 4 * i) * kRowBytes + 16 * (lane & 7), data + s.data[i], (s.valid >> i) & 1u);
  }
  if (lane < 16) {
    pred_load_128b_evict_first(rows + lane * kRowBytes + kCodeBytes, sf + s.sf, (s.valid >> 4) & 1u);
  }
}

__global__ void __launch_bounds__(kNumThreads) qsa_nvfp4_sparse_decode_kernel(const Params p) {
  extern __shared__ __align__(16) uint8_t smem_buffer[];
  SharedStorage& smem = *reinterpret_cast<SharedStorage*>(smem_buffer);

  const int kv_head = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int split = static_cast<int>(blockIdx.z);
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3;
  const int stride = p.num_splits;
  const int64_t indices_row = static_cast<int64_t>(row) * p.indices_stride_row;

  const int seq_len = p.seq_lens[row];
  const int request = p.row_req[row];
  const bool request_ok = (request >= 0 && request < p.num_requests && seq_len > 0);
  const int64_t table_row = static_cast<int64_t>(min(max(request, 0), p.num_requests - 1)) * p.req_stride;
  const int max_pos = min(seq_len, p.table_width);
  const int first_head = kv_head * p.group_size;

  const int owned_column = static_cast<int>(kWarpTokens * warp + lane);
  auto load_index = [&](int tile) -> int {
    const int column = tile * static_cast<int>(kTileTokens) + owned_column;
    if (lane < kWarpTokens && tile < p.num_tiles && column < p.topk) {
      int pos = p.indices[indices_row + column];
      return (pos >= 0 && pos < max_pos) ? pos : -1;
    }
    return -1;
  };

  int index0 = load_index(split);
  int index1 = load_index(split + stride);
  int index2 = load_index(split + 2 * stride);
  int index3 = load_index(split + 3 * stride);

  // Load Q into registers first so index/slot lookups never stall on Q SMEM writes.
  constexpr uint32_t kQLoads = (kHeadDim / 16) * 32 / kNumThreads;  // 4
  uint2 q_lo[kQLoads], q_hi[kQLoads];
#pragma unroll
  for (uint32_t i = 0; i < kQLoads; ++i) {
    const uint32_t e = threadIdx.x + i * kNumThreads;
    const uint32_t s = e >> 5;
    const uint32_t eg = (e & 31) >> 2;
    const uint32_t et = e & 3;
    const __nv_bfloat16* src = p.q + static_cast<int64_t>(row) * p.q_stride_row +
                               (first_head + static_cast<int>(eg)) * p.q_stride_head + qk_dim(s, et);
    q_lo[i] = static_cast<int>(eg) < p.group_size ? *reinterpret_cast<const uint2*>(src) : make_uint2(0, 0);
    q_hi[i] = static_cast<int>(eg) + 8 < p.group_size ? *reinterpret_cast<const uint2*>(src + 8 * p.q_stride_head)
                                                      : make_uint2(0, 0);
  }

  auto lookup_slot = [&](int pos) -> int { return (request_ok && pos >= 0) ? p.req_to_token[table_row + pos] : -1; };
  auto locate = [&](int slot, int64_t& data_offset, int64_t& sf_offset) -> uint32_t {
    const bool ok = (slot >= 0 && slot < p.num_slots);
    const int64_t s64 = ok ? static_cast<int64_t>(slot) : 0;
    data_offset = s64 * p.data_stride_slot + kv_head * p.data_stride_head;
    sf_offset = s64 * p.sf_stride_slot + kv_head * p.sf_stride_head;
    return __ballot_sync(0xffffffffu, ok);
  };

  int slot0 = lookup_slot(index0);
  int slot1 = lookup_slot(index1);
  int64_t data_offset, sf_offset;
  uint8_t* const k_rows = &smem.k[0][kWarpTokens * warp][0];
  uint8_t* const v_rows = &smem.v[0][kWarpTokens * warp][0];
  constexpr uint32_t kStageBytes = kTileTokens * kRowBytes;

  uint32_t valid = locate(slot0, data_offset, sf_offset);
  Nvfp4Sources src = gather_nvfp4(data_offset, sf_offset, valid, lane);
  if (split < p.num_tiles) copy_nvfp4(k_rows, p.k_data, p.k_sf, src, lane);
  asm volatile("cp.async.commit_group;" ::: "memory");
  if (split < p.num_tiles) copy_nvfp4(v_rows, p.v_data, p.v_sf, src, lane);
  asm volatile("cp.async.commit_group;" ::: "memory");

  uint32_t next_valid = locate(slot1, data_offset, sf_offset);
  Nvfp4Sources next_src = gather_nvfp4(data_offset, sf_offset, next_valid, lane);
  int next_slot = lookup_slot(index2);
  int ahead_index = index3;

#pragma unroll
  for (uint32_t i = 0; i < kQLoads; ++i) {
    const uint32_t e = threadIdx.x + i * kNumThreads;
    smem.q[e >> 5][e & 31] = make_uint4(q_lo[i].x, q_hi[i].x, q_lo[i].y, q_hi[i].y);
  }

  float o[4][8] = {};
  float m[2] = {kMaskedScore, kMaskedScore};
  float l[2] = {0.0f, 0.0f};
  __syncthreads();

  uint32_t stage = 0;
  for (int tile = split; tile < p.num_tiles; tile += stride, stage ^= 1) {
    const bool has_next = (tile + stride < p.num_tiles);
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncwarp();
    if (has_next) {
      copy_nvfp4(k_rows + (stage ^ 1) * kStageBytes, p.k_data, p.k_sf, next_src, lane);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");

    // QK: s[4*i + j]
    float s[4 * kQkTiles] = {};
    const uint8_t* k0 = k_rows + stage * kStageBytes + g * kRowBytes;
    const uint8_t* k1 = k0 + 8 * kRowBytes;
    const uint32_t sf0_all = *reinterpret_cast<const uint32_t*>(k0 + kCodeBytes + 4 * t);
    const uint32_t sf1_all = *reinterpret_cast<const uint32_t*>(k1 + kCodeBytes + 4 * t);
    const uint2 sf0 = e4m3x4_to_bf16x4_x2m120(sf0_all);
    const uint2 sf1 = e4m3x4_to_bf16x4_x2m120(sf1_all);
#pragma unroll
    for (uint32_t pair = 0; pair < 8; ++pair) {
      const uint32_t dim_byte = 32 * t + 4 * pair;
      const uint32_t raw0 = *reinterpret_cast<const uint32_t*>(k0 + dim_byte);
      const uint32_t raw1 = *reinterpret_cast<const uint32_t*>(k1 + dim_byte);
      uint32_t d0[4], d1[4];
      e2m1x8_to_bf16x8_exact(raw0, d0);
      e2m1x8_to_bf16x8_exact(raw1, d1);
      const uint32_t sb = pair >> 1;  // 0..3 -> 4 scale blocks per 64 dims
      const uint32_t scale0_pair = (sb < 2) ? sf0.x : sf0.y;
      const uint32_t scale1_pair = (sb < 2) ? sf1.x : sf1.y;
      const uint32_t scale0 = prmt(scale0_pair, scale0_pair, (sb & 1) ? 0x3232u : 0x1010u);
      const uint32_t scale1 = prmt(scale1_pair, scale1_pair, (sb & 1) ? 0x3232u : 0x1010u);
#pragma unroll
      for (uint32_t k = 0; k < 4; ++k) {
        d0[k] = mul_bf16x2(d0[k], scale0);
        d1[k] = mul_bf16x2(d1[k], scale1);
      }
      uint4 a = smem.q[2 * pair][lane];
      uint32_t b[4] = {d0[0], d0[1], d1[0], d1[1]};
      mma_m16n16k16_bf16(s, a, b);
      a = smem.q[2 * pair + 1][lane];
      uint32_t b2[4] = {d0[2], d0[3], d1[2], d1[3]};
      mma_m16n16k16_bf16(s, a, b2);
    }

    bool ok[4 * kQkTiles];
    float row_max[2] = {kMaskedScore, kMaskedScore};
#pragma unroll
    for (uint32_t j = 0; j < 4 * kQkTiles; ++j) {
      ok[j] = ((valid >> (8 * (j / 4) + 2 * t + (j & 1))) & 1u) != 0;
      s[j] = ok[j] ? s[j] * p.score_scale : kMaskedScore;
      row_max[(j / 2) & 1] = fmaxf(row_max[(j / 2) & 1], s[j]);
    }
#pragma unroll
    for (uint32_t r = 0; r < 2; ++r) {
      row_max[r] = fmaxf(row_max[r], __shfl_xor_sync(0xffffffffu, row_max[r], 1));
      row_max[r] = fmaxf(row_max[r], __shfl_xor_sync(0xffffffffu, row_max[r], 2));
      if (t == 0) smem.row_max[warp][g + 8 * r] = row_max[r];
    }
    __syncthreads();
    if (has_next) {
      copy_nvfp4(v_rows + (stage ^ 1) * kStageBytes, p.v_data, p.v_sf, next_src, lane);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");

    float m_new[2], row_sum[2] = {0.0f, 0.0f};
#pragma unroll
    for (uint32_t r = 0; r < 2; ++r) {
      m_new[r] = m[r];
#pragma unroll
      for (uint32_t w = 0; w < kNumWarps; ++w)
        m_new[r] = fmaxf(m_new[r], smem.row_max[w][g + 8 * r]);
    }
#pragma unroll
    for (uint32_t j = 0; j < 4 * kQkTiles; ++j) {
      s[j] = ok[j] ? ptx_exp2(s[j] - m_new[(j / 2) & 1]) : 0.0f;
      row_sum[(j / 2) & 1] += s[j];
    }
#pragma unroll
    for (uint32_t r = 0; r < 2; ++r) {
      row_sum[r] += __shfl_xor_sync(0xffffffffu, row_sum[r], 1);
      row_sum[r] += __shfl_xor_sync(0xffffffffu, row_sum[r], 2);
      if (t == 0) smem.row_sum[warp][g + 8 * r] = row_sum[r];
    }
#pragma unroll
    for (uint32_t i = 0; i < kQkTiles; ++i) {
      const uint32_t token = kWarpTokens * warp + 8 * i;
      reinterpret_cast<uint2*>(&smem.p[token / 16][lane])[(token / 8) & 1] =
          make_uint2(pack_bf16x2(s[4 * i], s[4 * i + 1]), pack_bf16x2(s[4 * i + 2], s[4 * i + 3]));
    }
    asm volatile("cp.async.wait_group 2;" ::: "memory");
    __syncthreads();

#pragma unroll
    for (uint32_t r = 0; r < 2; ++r) {
      const float alpha = ptx_exp2(m[r] - m_new[r]);
      float tile_sum = 0.0f;
#pragma unroll
      for (uint32_t w = 0; w < kNumWarps; ++w)
        tile_sum += smem.row_sum[w][g + 8 * r];
      l[r] = l[r] * alpha + tile_sum;
      m[r] = m_new[r];
#pragma unroll
      for (uint32_t c = 0; c < 4; ++c) {
        o[c][2 * r] *= alpha;
        o[c][2 * r + 1] *= alpha;
        o[c][2 * r + 4] *= alpha;
        o[c][2 * r + 5] *= alpha;
      }
    }

    // PV
    const uint8_t* v_tile = &smem.v[stage][0][0];
#pragma unroll
    for (uint32_t kk = 0; kk < kTileTokens / 16; ++kk) {
      uint4 a = smem.p[kk][lane];
      uint32_t d[4][4];
      uint32_t w[4], sf_packed = 0;
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const uint8_t* v_row = v_tile + (16 * kk + 2 * t + (j & 1) + 8 * (j >> 1)) * kRowBytes;
        w[j] = *reinterpret_cast<const uint32_t*>(v_row + 32 * warp + 4 * g);
        sf_packed |= static_cast<uint32_t>(v_row[kCodeBytes + 4 * warp + (g >> 1)]) << (8 * j);
      }
      const uint2 sf = e4m3x4_to_bf16x4_x2m120(sf_packed);
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        e2m1x8_pairs_to_bf16x8_exact(
            __byte_perm(w[(i >> 1) * 2], w[(i >> 1) * 2 + 1], (i & 1) ? 0x7362u : 0x5140u), d[i]);
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k)
          d[i][k] = mul_bf16x2(d[i][k], i < 2 ? sf.x : sf.y);
      }
#pragma unroll
      for (uint32_t c = 0; c < 4; ++c) {
        const uint32_t h = c >> 1, k = 2 * (c & 1);
        uint32_t b[4] = {d[h][k], d[2 + h][k], d[h][k + 1], d[2 + h][k + 1]};
        mma_m16n16k16_bf16(o[c], a, b);
      }
    }

    valid = next_valid;
    next_valid = locate(next_slot, data_offset, sf_offset);
    next_src = gather_nvfp4(data_offset, sf_offset, next_valid, lane);
    next_slot = lookup_slot(ahead_index);
    ahead_index = load_index(tile + 4 * stride);
  }

  const uint32_t dim0 = 64 * warp + 16 * t;
#pragma unroll
  for (uint32_t r = 0; r < 2; ++r) {
    const int head = static_cast<int>(g + 8 * r);
    if (head >= p.group_size) continue;
    const bool has_values = (l[r] > 0.0f);
    const float inv = 1.0f / fmaxf(l[r], 1.0e-20f);
    float v[16];
#pragma unroll
    for (uint32_t c = 0; c < 4; ++c) {
      v[2 * c] = o[c][2 * r];
      v[2 * c + 1] = o[c][2 * r + 4];
      v[8 + 2 * c] = o[c][2 * r + 1];
      v[9 + 2 * c] = o[c][2 * r + 5];
    }
#pragma unroll
    for (uint32_t j = 0; j < 16; ++j)
      v[j] = has_values ? v[j] * inv : 0.0f;
    const int qo_head = first_head + head;
    if (p.num_splits == 1) {
      __nv_bfloat16* out_ptr =
          p.out + static_cast<int64_t>(row) * p.out_stride_row + qo_head * p.out_stride_head + dim0;
      const __nv_bfloat16* gate_ptr =
          p.gate ? (p.gate + static_cast<int64_t>(row) * p.gate_stride_row + qo_head * p.gate_stride_head + dim0)
                 : nullptr;
#pragma unroll
      for (uint32_t h = 0; h < 2; ++h) {
        uint4 out8;
        __nv_bfloat16* ov = reinterpret_cast<__nv_bfloat16*>(&out8);
        if (gate_ptr != nullptr) {
          uint4 gate8 = reinterpret_cast<const uint4*>(gate_ptr)[h];
          const __nv_bfloat16* gv = reinterpret_cast<const __nv_bfloat16*>(&gate8);
#pragma unroll
          for (uint32_t j = 0; j < 8; ++j) {
            const float attn = __bfloat162float(__float2bfloat16(v[8 * h + j]));
            ov[j] = __float2bfloat16(attn * sigmoid_f32(__bfloat162float(gv[j])));
          }
        } else {
#pragma unroll
          for (uint32_t j = 0; j < 8; ++j)
            ov[j] = __float2bfloat16(v[8 * h + j]);
        }
        reinterpret_cast<uint4*>(out_ptr)[h] = out8;
      }
    } else {
      const int64_t partial_row = (static_cast<int64_t>(split) * p.num_rows + row) * p.num_qo_heads + qo_head;
      float4* partial = reinterpret_cast<float4*>(p.partial_out + partial_row * kHeadDim + dim0);
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        partial[j] = make_float4(v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3]);
      }
      if (warp == 0 && t == 0) {
        p.partial_lse[partial_row] = has_values ? m[r] + ptx_log2(l[r]) : kNegInf;
      }
    }
  }
}

template <bool kOneWarp>
__global__ void __launch_bounds__(kOneWarp ? 32 : 32 * kMergeWarps) qsa_nvfp4_merge_kernel(const MergeParams p) {
  const int row = static_cast<int>(blockIdx.x);
  const int head = static_cast<int>(blockIdx.y);
  const uint32_t num_warps = kOneWarp ? 1u : (blockDim.x >> 5);
  const uint32_t warp = kOneWarp ? 0u : (threadIdx.x >> 5);
  const uint32_t lane = threadIdx.x & 31;
  const uint32_t dim = 8 * lane;
  const int64_t row_head = static_cast<int64_t>(row) * p.num_qo_heads + head;
  const int64_t split_pitch = static_cast<int64_t>(p.num_rows) * p.num_qo_heads;
  const int chunk = (p.num_splits + static_cast<int>(num_warps) - 1) / static_cast<int>(num_warps);
  const int first = static_cast<int>(warp) * chunk;
  const int last = min(first + chunk, p.num_splits);

  uint4 gate8 = make_uint4(0, 0, 0, 0);
  if (warp == 0 && p.gate != nullptr) {
    gate8 = *reinterpret_cast<const uint4*>(
        p.gate + static_cast<int64_t>(row) * p.gate_stride_row + head * p.gate_stride_head + dim);
  }

  float m = kNegInf, den = 0.0f, acc[8] = {};
  for (int base = first; base < last; base += kMergeDepth) {
    const int depth = kOneWarp ? (last - base) : kMergeDepth;
    float lse[kMergeDepth];
    float4 part[kMergeDepth][2];
#pragma unroll
    for (int k = 0; k < kMergeDepth; ++k) {
      const int sp = base + k;
      if (sp < last) {
        const int64_t idx = static_cast<int64_t>(sp) * split_pitch + row_head;
        lse[k] = p.partial_lse[idx];
        const float4* src = reinterpret_cast<const float4*>(p.partial_out + idx * kHeadDim + dim);
        part[k][0] = src[0];
        part[k][1] = src[1];
      } else {
        lse[k] = kNegInf;
      }
    }
    for (int k = 0; k < depth; ++k) {
      if (lse[k] == kNegInf) continue;
      const float m_new = fmaxf(m, lse[k]);
      const float old_s = (m == kNegInf) ? 0.0f : ptx_exp2(m - m_new);
      const float new_s = ptx_exp2(lse[k] - m_new);
      m = m_new;
      den = den * old_s + new_s;
      const float* pv = reinterpret_cast<const float*>(&part[k][0]);
#pragma unroll
      for (uint32_t j = 0; j < 8; ++j)
        acc[j] = acc[j] * old_s + pv[j] * new_s;
    }
  }

  auto store = [&](float total_den, const float merged[8]) {
    const float inv = (total_den > 0.0f) ? (1.0f / total_den) : 0.0f;
    uint4 out8;
    __nv_bfloat16* ov = reinterpret_cast<__nv_bfloat16*>(&out8);
    if (p.gate != nullptr) {
      const __nv_bfloat16* gv = reinterpret_cast<const __nv_bfloat16*>(&gate8);
#pragma unroll
      for (uint32_t j = 0; j < 8; ++j) {
        const float attn = __bfloat162float(__float2bfloat16(merged[j] * inv));
        ov[j] = __float2bfloat16(attn * sigmoid_f32(__bfloat162float(gv[j])));
      }
    } else {
#pragma unroll
      for (uint32_t j = 0; j < 8; ++j)
        ov[j] = __float2bfloat16(merged[j] * inv);
    }
    *reinterpret_cast<uint4*>(p.out + static_cast<int64_t>(row) * p.out_stride_row + head * p.out_stride_head + dim) =
        out8;
  };

  if constexpr (kOneWarp) {
    store(den, acc);
    return;
  }

  __shared__ float warp_m[kMergeWarps], warp_den[kMergeWarps];
  __shared__ float4 warp_acc[kMergeWarps][kHeadDim / 4];
  if (lane == 0) {
    warp_m[warp] = m;
    warp_den[warp] = den;
  }
  warp_acc[warp][2 * lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  warp_acc[warp][2 * lane + 1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
  __syncthreads();
  if (warp != 0) return;

  float max_m = kNegInf;
  for (uint32_t w = 0; w < num_warps; ++w)
    max_m = fmaxf(max_m, warp_m[w]);
  float total = 0.0f, merged[8] = {};
  if (max_m > kNegInf) {
    for (uint32_t w = 0; w < num_warps; ++w) {
      if (warp_m[w] == kNegInf) continue;
      const float sc = ptx_exp2(warp_m[w] - max_m);
      const float* v = reinterpret_cast<const float*>(&warp_acc[w][2 * lane]);
      total += sc * warp_den[w];
#pragma unroll
      for (uint32_t j = 0; j < 8; ++j)
        merged[j] += sc * v[j];
    }
  }
  store(total, merged);
}

inline void
run(tvm::ffi::TensorView q,
    tvm::ffi::TensorView k_data,
    tvm::ffi::TensorView v_data,
    tvm::ffi::TensorView k_sf,
    tvm::ffi::TensorView v_sf,
    tvm::ffi::TensorView req_to_token,
    tvm::ffi::TensorView row_req,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView seq_lens,
    tvm::ffi::TensorView gate,
    bool has_gate,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView partial_out,
    tvm::ffi::TensorView partial_lse,
    double scale,
    int64_t num_splits) {
  using host::RuntimeCheck;
  const int32_t num_rows = static_cast<int32_t>(q.size(0));
  if (num_rows == 0) return;
  const int32_t num_qo_heads = static_cast<int32_t>(q.size(1));
  const int32_t num_kv_heads = static_cast<int32_t>(k_data.size(1));
  const int32_t group_size = num_qo_heads / num_kv_heads;
  const int32_t topk = static_cast<int32_t>(indices.size(1));
  const int32_t num_tiles = (topk + static_cast<int32_t>(kTileTokens) - 1) / static_cast<int32_t>(kTileTokens);
  const int32_t sp =
      std::max<int32_t>(1, std::min<int32_t>(static_cast<int32_t>(num_splits), std::max<int32_t>(1, num_tiles)));

  RuntimeCheck(
      q.size(2) == kHeadDim && k_data.size(2) == kCodeBytes && k_sf.size(2) == kScaleBytes,
      "qsa_nvfp4_sparse_decode requires head_dim=256 NVFP4 block-16 KV");
  RuntimeCheck(
      group_size >= 1 && group_size <= 16 && num_qo_heads == num_kv_heads * group_size,
      "qsa_nvfp4_sparse_decode requires 1 <= G <= 16");
  if (sp > 1) {
    RuntimeCheck(
        partial_out.size(0) >= sp && partial_out.size(1) >= num_rows && partial_out.size(2) == num_qo_heads &&
            partial_out.size(3) == kHeadDim,
        "partial_out workspace too small");
    RuntimeCheck(
        partial_lse.size(0) >= sp && partial_lse.size(1) >= num_rows && partial_lse.size(2) == num_qo_heads,
        "partial_lse workspace too small");
  }

  constexpr size_t kSmemBytes = sizeof(SharedStorage);
  static bool smem_configured = false;
  if (!smem_configured) {
    cudaFuncSetAttribute(qsa_nvfp4_sparse_decode_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
    smem_configured = true;
  }

  const float log2e = 1.4426950408889634f;
  const Params base_p{
      .q = static_cast<const __nv_bfloat16*>(q.data_ptr()),
      .k_data = static_cast<const uint8_t*>(k_data.data_ptr()),
      .v_data = static_cast<const uint8_t*>(v_data.data_ptr()),
      .k_sf = static_cast<const uint8_t*>(k_sf.data_ptr()),
      .v_sf = static_cast<const uint8_t*>(v_sf.data_ptr()),
      .req_to_token = static_cast<const int32_t*>(req_to_token.data_ptr()),
      .row_req = static_cast<const int32_t*>(row_req.data_ptr()),
      .indices = static_cast<const int32_t*>(indices.data_ptr()),
      .seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
      .gate = has_gate ? static_cast<const __nv_bfloat16*>(gate.data_ptr()) : nullptr,
      .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
      .partial_out = sp > 1 ? static_cast<float*>(partial_out.data_ptr()) : nullptr,
      .partial_lse = sp > 1 ? static_cast<float*>(partial_lse.data_ptr()) : nullptr,
      .q_stride_row = q.stride(0),
      .q_stride_head = q.stride(1),
      .data_stride_slot = k_data.stride(0),
      .data_stride_head = k_data.stride(1),
      .sf_stride_slot = k_sf.stride(0),
      .sf_stride_head = k_sf.stride(1),
      .req_stride = req_to_token.stride(0),
      .indices_stride_row = indices.stride(0),
      .gate_stride_row = has_gate ? gate.stride(0) : 0,
      .gate_stride_head = has_gate ? gate.stride(1) : 0,
      .out_stride_row = out.stride(0),
      .out_stride_head = out.stride(1),
      .score_scale = static_cast<float>(scale) * log2e,
      .num_rows = num_rows,
      .num_qo_heads = num_qo_heads,
      .group_size = group_size,
      .num_slots = static_cast<int32_t>(k_data.size(0)),
      .num_requests = static_cast<int32_t>(req_to_token.size(0)),
      .table_width = static_cast<int32_t>(req_to_token.size(1)),
      .topk = topk,
      .num_splits = sp,
      .num_tiles = num_tiles,
  };

  host::LaunchKernel(
      dim3(static_cast<unsigned>(num_kv_heads), static_cast<unsigned>(num_rows), static_cast<unsigned>(sp)),
      dim3(kNumThreads),
      q.device(),
      kSmemBytes)
      .enable_pdl(false)(qsa_nvfp4_sparse_decode_kernel, base_p);

  if (sp > 1) {
    const MergeParams mp{
        .gate = base_p.gate,
        .out = base_p.out,
        .partial_out = base_p.partial_out,
        .partial_lse = base_p.partial_lse,
        .gate_stride_row = base_p.gate_stride_row,
        .gate_stride_head = base_p.gate_stride_head,
        .out_stride_row = base_p.out_stride_row,
        .out_stride_head = base_p.out_stride_head,
        .num_rows = num_rows,
        .num_qo_heads = num_qo_heads,
        .num_splits = sp,
    };
    const int warps = std::min<int>(static_cast<int>(kMergeWarps), (sp + kMergeDepth - 1) / kMergeDepth);
    const dim3 mgrid(static_cast<unsigned>(num_rows), static_cast<unsigned>(num_qo_heads));
    if (warps == 1) {
      host::LaunchKernel(mgrid, dim3(32), q.device()).enable_pdl(false)(qsa_nvfp4_merge_kernel<true>, mp);
    } else {
      host::LaunchKernel(mgrid, dim3(32 * warps), q.device()).enable_pdl(false)(qsa_nvfp4_merge_kernel<false>, mp);
    }
  }
}

}  // namespace sglang::qsa_nvfp4_sparse_decode
