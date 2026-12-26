// SPDX-License-Identifier: Apache-2.0
// Blackwell (SM100/SM103/SM120) direct paged NVFP4 QSA sparse prefill attention
// (16 query heads, 2 KV heads, head_dim 256) with hardware cvt.rn.f16x2.e2m1x2
// dequantization and optional fused strided-3D sigmoid output gate.
//
// Reads directly from SGLang token-major NVFP4 KV pools via req_to_token,
// eliminating pack_qsa_prefill_kv (temporary BF16 KV materialization) and
// the separate fused_sigmoid_mul kernel. Supports fresh, chunked/prefix, and
// variable-length batched prefills.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <limits>

namespace sglang::qsa_nvfp4_prefill_sm100 {

inline constexpr int kQueryHeads = 16;
inline constexpr int kKvHeads = 2;
inline constexpr int kGroup = 8;
inline constexpr int kDim = 256;
inline constexpr int kScaleBlocks = 16;
inline constexpr int kCodeBytes = 128;
inline constexpr int kRowBytes = 144;
inline constexpr int kBlock = 32;
inline constexpr int kSub = 2;
inline constexpr int kMinBlocks = 12;
inline constexpr int kAhead = 2;
inline constexpr uint32_t kLog2eBits = 0x3FB8AA3Bu;

struct Params {
  const __nv_bfloat16* q;
  const uint8_t* k_codes;
  const uint8_t* v_codes;
  const uint8_t* k_scales;
  const uint8_t* v_scales;
  const __nv_bfloat16* gate;
  __nv_bfloat16* out;
  const int32_t* indices;
  const int32_t* req_to_token;
  const int32_t* req_indices;
  const int32_t* cu_q;
  const int32_t* kv_lens;
  int64_t req_stride;
  int64_t gate_stride_row;
  int64_t gate_stride_head;
  float scale;
  int32_t topk;
  int32_t idx_stride;
  int32_t num_slots;
  int32_t table_width;
};

__device__ __forceinline__ float bf16_bits_to_float(uint32_t bits) {
  return __uint_as_float(bits << 16);
}
__device__ __forceinline__ uint32_t pack_bf16(float hi, float lo) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t pack_f16(float hi, float lo) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float exp2_approx(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float div_full(float a, float b) {
  float y;
  asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}
__device__ __forceinline__ void
mma_f16(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t cvt_e2m1x2_to_f16x2(uint32_t byte_val) {
  uint32_t r;
  asm("{\n\t.reg .b8 b;\n\tcvt.u8.u32 b, %1;\n\tcvt.rn.f16x2.e2m1x2 %0, b;\n\t}" : "=r"(r) : "r"(byte_val));
  return r;
}
__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint32_t pair_bytes) {
  uint32_t r;
  asm("{\n\t.reg .b16 h;\n\tcvt.u16.u32 h, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, h;\n\t}" : "=r"(r) : "r"(pair_bytes));
  return r;
}
__device__ __forceinline__ uint32_t mul_f16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ void copy_async_16_ca(uint32_t dst, const void* src, uint32_t bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}

__global__ void __launch_bounds__(32, kMinBlocks) nvfp4_prefill_sm100_kernel(const Params p) {
  constexpr int kSlotBytes = kBlock * kRowBytes;  // 4608 B
  constexpr int kRing = kAhead + 1;               // 3
  __shared__ __align__(16) uint8_t smem[kRing * kSlotBytes];

  const int lane = threadIdx.x & 31;
  const int quad = lane >> 2;
  const int pair = lane & 3;

  const int query_rel = static_cast<int>(blockIdx.x);
  const int group = static_cast<int>(blockIdx.y) % kKvHeads;
  const int seq = static_cast<int>(blockIdx.y) / kKvHeads;

  const int q_start = p.cu_q[seq];
  const int q_len = p.cu_q[seq + 1] - q_start;
  if (query_rel >= q_len) return;
  const int64_t query = static_cast<int64_t>(q_start) + query_rel;
  const int kv_len = min(p.kv_lens[seq], p.table_width);
  const int visible = max(0, query_rel + p.kv_lens[seq] - q_len + 1);
  const int row_topk = min(p.topk, visible);
  const int row_limit = min(p.topk, ((row_topk + kBlock - 1) / kBlock) * kBlock);
  const int blocks = (kv_len > 0) ? ((row_limit + kBlock - 1) / kBlock) : 0;

  const int ha = group * kGroup + 2 * pair;
  const int hb = ha + 1;
  uint32_t* const out_a = reinterpret_cast<uint32_t*>(p.out + (query * kQueryHeads + ha) * kDim);
  uint32_t* const out_b = reinterpret_cast<uint32_t*>(p.out + (query * kQueryHeads + hb) * kDim);

  if (blocks <= 0) {
#pragma unroll
    for (int g = 0; g < 4; ++g) {
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        int idx32 = 32 * g + 4 * quad + m;
        out_a[idx32] = 0u;
        out_b[idx32] = 0u;
      }
    }
    return;
  }

  uint32_t q_frag[kScaleBlocks * 2];
  {
    const __nv_bfloat16* q_row = p.q + (query * kQueryHeads + group * kGroup + quad) * kDim;
    const float s_log2e = p.scale * __uint_as_float(kLog2eBits);
#pragma unroll
    for (int b = 0; b < kScaleBlocks; ++b) {
      const uint2 raw = *reinterpret_cast<const uint2*>(q_row + 16 * b + 4 * pair);
      const float f0 = __fmul_rn(bf16_bits_to_float(raw.x & 0xffffu), s_log2e);
      const float f1 = __fmul_rn(bf16_bits_to_float(raw.x >> 16), s_log2e);
      const float f2 = __fmul_rn(bf16_bits_to_float(raw.y & 0xffffu), s_log2e);
      const float f3 = __fmul_rn(bf16_bits_to_float(raw.y >> 16), s_log2e);
      q_frag[2 * b + 0] = pack_f16(f1, f0);
      q_frag[2 * b + 1] = pack_f16(f3, f2);
    }
  }

  const int req_id = p.req_indices[seq];
  const int32_t* const slot_row = p.req_to_token + static_cast<int64_t>(req_id) * p.req_stride;
  const int32_t* const idx_row = p.indices + query * p.idx_stride;
  const uint8_t* const k_code_base = p.k_codes + group * kCodeBytes;
  const uint8_t* const v_code_base = p.v_codes + group * kCodeBytes;
  const uint8_t* const k_sf_base = p.k_scales + group * kScaleBlocks;
  const uint8_t* const v_sf_base = p.v_scales + group * kScaleBlocks;
  const uint32_t smem_base_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));

  const int copy_chunk = lane & 7;
  const int tok_grp = lane >> 3;
  int64_t slots_c[8];
  int64_t slot_sf = -1;
  uint32_t valid_mask[4] = {0, 0, 0, 0};
  int issued = 0, write_slot = 0;
  const int total_stages = blocks * 2;

  auto issue = [&]() {
    const int st = issued++;
    if (st < total_stages) {
      const int blk = st >> 1;
      const int is_v = st & 1;
      if (!is_v) {
        const int col = blk * kBlock + lane;
        const int pos = (col < p.topk) ? idx_row[col] : -1;
        int32_t s_lane = (pos >= 0 && pos < kv_len) ? slot_row[pos] : -1;
        if (s_lane < 0 || s_lane >= p.num_slots) s_lane = -1;
        valid_mask[blk & 3] = __ballot_sync(0xffffffffu, s_lane >= 0);
        slot_sf = static_cast<int64_t>(s_lane);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          slots_c[i] = static_cast<int64_t>(__shfl_sync(0xffffffffu, s_lane, tok_grp + 4 * i));
        }
      }
      const uint8_t* const code_base = is_v ? v_code_base : k_code_base;
      const uint8_t* const sf_base = is_v ? v_sf_base : k_sf_base;
      const uint32_t dst_base = smem_base_addr + write_slot * kSlotBytes;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int tok = tok_grp + 4 * i;
        const int64_t sl = slots_c[i];
        const bool ok = sl >= 0;
        copy_async_16_ca(
            dst_base + tok * kRowBytes + copy_chunk * 16,
            code_base + (ok ? sl : 0) * (kKvHeads * kCodeBytes) + copy_chunk * 16,
            ok ? 16u : 0u);
      }
      const bool ok_sf = slot_sf >= 0;
      copy_async_16_ca(
          dst_base + lane * kRowBytes + kCodeBytes,
          sf_base + (ok_sf ? slot_sf : 0) * (kKvHeads * kScaleBlocks),
          ok_sf ? 16u : 0u);
    }
    write_slot = (write_slot == kRing - 1) ? 0 : (write_slot + 1);
    asm volatile("cp.async.commit_group;" ::: "memory");
  };

  float acc[kScaleBlocks][4];
#pragma unroll
  for (int b = 0; b < kScaleBlocks; ++b)
    acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.0f;
  float max_a = -INFINITY, max_b = -INFINITY;
  float norm_a = 0.0f, norm_b = 0.0f;

#pragma unroll
  for (int i = 0; i < kAhead; ++i)
    issue();

  int read_slot = 0;
  for (int blk = 0; blk < blocks; ++blk) {
    issue();
    asm volatile("cp.async.wait_group %0;" ::"n"(kAhead) : "memory");
    __syncwarp();

    const uint8_t* const k_tile = smem + read_slot * kSlotBytes;
    float score[kSub][4];
#pragma unroll
    for (int sub = 0; sub < kSub; ++sub) {
      score[sub][0] = score[sub][1] = score[sub][2] = score[sub][3] = 0.0f;
      const uint8_t* const k_lo = k_tile + (sub * 16 + quad) * kRowBytes;
      const uint8_t* const k_hi = k_tile + (sub * 16 + quad + 8) * kRowBytes;
      const uint4 sfl_v = *reinterpret_cast<const uint4*>(k_lo + kCodeBytes);
      const uint4 sfh_v = *reinterpret_cast<const uint4*>(k_hi + kCodeBytes);
      const uint32_t sfl_w[4] = {sfl_v.x, sfl_v.y, sfl_v.z, sfl_v.w};
      const uint32_t sfh_w[4] = {sfh_v.x, sfh_v.y, sfh_v.z, sfh_v.w};

#pragma unroll
      for (int q4 = 0; q4 < 4; ++q4) {
        const uint32_t sf_lo01 = cvt_e4m3x2_to_f16x2(sfl_w[q4]);
        const uint32_t sf_lo23 = cvt_e4m3x2_to_f16x2(sfl_w[q4] >> 16);
        const uint32_t sf_hi01 = cvt_e4m3x2_to_f16x2(sfh_w[q4]);
        const uint32_t sf_hi23 = cvt_e4m3x2_to_f16x2(sfh_w[q4] >> 16);
        uint32_t s_lo[4], s_hi[4];
        asm("prmt.b32 %0, %1, %1, 0x1010;" : "=r"(s_lo[0]) : "r"(sf_lo01));
        asm("prmt.b32 %0, %1, %1, 0x3232;" : "=r"(s_lo[1]) : "r"(sf_lo01));
        asm("prmt.b32 %0, %1, %1, 0x1010;" : "=r"(s_lo[2]) : "r"(sf_lo23));
        asm("prmt.b32 %0, %1, %1, 0x3232;" : "=r"(s_lo[3]) : "r"(sf_lo23));
        asm("prmt.b32 %0, %1, %1, 0x1010;" : "=r"(s_hi[0]) : "r"(sf_hi01));
        asm("prmt.b32 %0, %1, %1, 0x3232;" : "=r"(s_hi[1]) : "r"(sf_hi01));
        asm("prmt.b32 %0, %1, %1, 0x1010;" : "=r"(s_hi[2]) : "r"(sf_hi23));
        asm("prmt.b32 %0, %1, %1, 0x3232;" : "=r"(s_hi[3]) : "r"(sf_hi23));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int b = 4 * q4 + j;
          const uint32_t lo16 = *reinterpret_cast<const uint16_t*>(k_lo + 8 * b + 2 * pair);
          const uint32_t hi16 = *reinterpret_cast<const uint16_t*>(k_hi + 8 * b + 2 * pair);
          const uint32_t a0 = mul_f16x2(cvt_e2m1x2_to_f16x2(lo16), s_lo[j]);
          const uint32_t a2 = mul_f16x2(cvt_e2m1x2_to_f16x2(lo16 >> 8), s_lo[j]);
          const uint32_t a1 = mul_f16x2(cvt_e2m1x2_to_f16x2(hi16), s_hi[j]);
          const uint32_t a3 = mul_f16x2(cvt_e2m1x2_to_f16x2(hi16 >> 8), s_hi[j]);
          mma_f16(score[sub], a0, a1, a2, a3, q_frag[2 * b + 0], q_frag[2 * b + 1]);
        }
      }
    }
    __syncwarp();
    read_slot = (read_slot == kRing - 1) ? 0 : (read_slot + 1);

    const uint32_t vm = valid_mask[blk & 3];
    float bmax_a = -INFINITY, bmax_b = -INFINITY;
#pragma unroll
    for (int sub = 0; sub < kSub; ++sub) {
      const bool low = ((vm >> (sub * 16 + quad)) & 1u) != 0;
      const bool high = ((vm >> (sub * 16 + quad + 8)) & 1u) != 0;
      score[sub][0] = low ? score[sub][0] : -INFINITY;
      score[sub][1] = low ? score[sub][1] : -INFINITY;
      score[sub][2] = high ? score[sub][2] : -INFINITY;
      score[sub][3] = high ? score[sub][3] : -INFINITY;
      bmax_a = fmaxf(bmax_a, fmaxf(score[sub][0], score[sub][2]));
      bmax_b = fmaxf(bmax_b, fmaxf(score[sub][1], score[sub][3]));
    }
    bmax_a = fmaxf(bmax_a, __shfl_xor_sync(0xffffffffu, bmax_a, 4));
    bmax_b = fmaxf(bmax_b, __shfl_xor_sync(0xffffffffu, bmax_b, 4));
    bmax_a = fmaxf(bmax_a, __shfl_xor_sync(0xffffffffu, bmax_a, 8));
    bmax_b = fmaxf(bmax_b, __shfl_xor_sync(0xffffffffu, bmax_b, 8));
    bmax_a = fmaxf(bmax_a, __shfl_xor_sync(0xffffffffu, bmax_a, 16));
    bmax_b = fmaxf(bmax_b, __shfl_xor_sync(0xffffffffu, bmax_b, 16));

    const float next_a = fmaxf(max_a, bmax_a);
    const float next_b = fmaxf(max_b, bmax_b);
    const bool ch_a = (next_a > max_a) && (max_a != -INFINITY);
    const bool ch_b = (next_b > max_b) && (max_b != -INFINITY);
    const float alpha_a = ch_a ? exp2_approx(__fsub_rn(max_a, next_a)) : 1.0f;
    const float alpha_b = ch_b ? exp2_approx(__fsub_rn(max_b, next_b)) : 1.0f;
    max_a = next_a;
    max_b = next_b;

    float sum_a = 0.0f, sum_b = 0.0f;
    uint32_t p_lo[kSub], p_hi[kSub];
    const int src_p = quad >> 1;
#pragma unroll
    for (int sub = 0; sub < kSub; ++sub) {
      const float pa0 = (next_a == -INFINITY) ? 0.0f : exp2_approx(__fsub_rn(score[sub][0], next_a));
      const float pb0 = (next_b == -INFINITY) ? 0.0f : exp2_approx(__fsub_rn(score[sub][1], next_b));
      const float pa1 = (next_a == -INFINITY) ? 0.0f : exp2_approx(__fsub_rn(score[sub][2], next_a));
      const float pb1 = (next_b == -INFINITY) ? 0.0f : exp2_approx(__fsub_rn(score[sub][3], next_b));
      sum_a += pa0 + pa1;
      sum_b += pb0 + pb1;
      const uint32_t pk_a = pack_f16(pa1, pa0);
      const uint32_t pk_b = pack_f16(pb1, pb0);
      const uint32_t e_a = __shfl_sync(0xffffffffu, pk_a, (2 * pair) * 4 + src_p);
      const uint32_t e_b = __shfl_sync(0xffffffffu, pk_b, (2 * pair) * 4 + src_p);
      const uint32_t o_a = __shfl_sync(0xffffffffu, pk_a, (2 * pair + 1) * 4 + src_p);
      const uint32_t o_b = __shfl_sync(0xffffffffu, pk_b, (2 * pair + 1) * 4 + src_p);
      const uint32_t ev = (quad & 1) ? e_b : e_a;
      const uint32_t od = (quad & 1) ? o_b : o_a;
      asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(p_lo[sub]) : "r"(ev), "r"(od));
      asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(p_hi[sub]) : "r"(ev), "r"(od));
    }
    sum_a += __shfl_xor_sync(0xffffffffu, sum_a, 4);
    sum_b += __shfl_xor_sync(0xffffffffu, sum_b, 4);
    sum_a += __shfl_xor_sync(0xffffffffu, sum_a, 8);
    sum_b += __shfl_xor_sync(0xffffffffu, sum_b, 8);
    sum_a += __shfl_xor_sync(0xffffffffu, sum_a, 16);
    sum_b += __shfl_xor_sync(0xffffffffu, sum_b, 16);
    norm_a = fmaf(norm_a, alpha_a, sum_a);
    norm_b = fmaf(norm_b, alpha_b, sum_b);

    if (__any_sync(0xffffffffu, ch_a || ch_b)) {
#pragma unroll
      for (int b = 0; b < kScaleBlocks; ++b) {
        acc[b][0] = __fmul_rn(acc[b][0], alpha_a);
        acc[b][1] = __fmul_rn(acc[b][1], alpha_b);
        acc[b][2] = __fmul_rn(acc[b][2], alpha_a);
        acc[b][3] = __fmul_rn(acc[b][3], alpha_b);
      }
    }

    issue();
    asm volatile("cp.async.wait_group %0;" ::"n"(kAhead) : "memory");
    __syncwarp();

    const uint8_t* const v_tile = smem + read_slot * kSlotBytes;
    const int blk_in_g = quad >> 1;
#pragma unroll
    for (int sub = 0; sub < kSub; ++sub) {
      const uint8_t* const v0 = v_tile + (sub * 16 + 2 * pair) * kRowBytes;
      const uint8_t* const v1 = v_tile + (sub * 16 + 2 * pair + 1) * kRowBytes;
      const uint8_t* const v2 = v_tile + (sub * 16 + 2 * pair + 8) * kRowBytes;
      const uint8_t* const v3 = v_tile + (sub * 16 + 2 * pair + 9) * kRowBytes;

      const uint4 sf0_v = *reinterpret_cast<const uint4*>(v0 + kCodeBytes);
      const uint4 sf1_v = *reinterpret_cast<const uint4*>(v1 + kCodeBytes);
      const uint4 sf2_v = *reinterpret_cast<const uint4*>(v2 + kCodeBytes);
      const uint4 sf3_v = *reinterpret_cast<const uint4*>(v3 + kCodeBytes);
      const uint32_t sf0_w[4] = {sf0_v.x, sf0_v.y, sf0_v.z, sf0_v.w};
      const uint32_t sf1_w[4] = {sf1_v.x, sf1_v.y, sf1_v.z, sf1_v.w};
      const uint32_t sf2_w[4] = {sf2_v.x, sf2_v.y, sf2_v.z, sf2_v.w};
      const uint32_t sf3_w[4] = {sf3_v.x, sf3_v.y, sf3_v.z, sf3_v.w};

      const uint32_t* const v0_w = reinterpret_cast<const uint32_t*>(v0);
      const uint32_t* const v1_w = reinterpret_cast<const uint32_t*>(v1);
      const uint32_t* const v2_w = reinterpret_cast<const uint32_t*>(v2);
      const uint32_t* const v3_w = reinterpret_cast<const uint32_t*>(v3);

#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const uint32_t c0 = v0_w[8 * g + quad];
        const uint32_t c1 = v1_w[8 * g + quad];
        const uint32_t c2 = v2_w[8 * g + quad];
        const uint32_t c3 = v3_w[8 * g + quad];
        const uint32_t s0 = (sf0_w[g] >> (8 * blk_in_g)) & 0xffu;
        const uint32_t s1 = (sf1_w[g] >> (8 * blk_in_g)) & 0xffu;
        const uint32_t s2 = (sf2_w[g] >> (8 * blk_in_g)) & 0xffu;
        const uint32_t s3 = (sf3_w[g] >> (8 * blk_in_g)) & 0xffu;
        const uint32_t sf01 = cvt_e4m3x2_to_f16x2(s0 | (s1 << 8));
        const uint32_t sf23 = cvt_e4m3x2_to_f16x2(s2 | (s3 << 8));
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const uint32_t shift = 8 * m;
          const uint32_t t0 = cvt_e2m1x2_to_f16x2(c0 >> shift);
          const uint32_t t1 = cvt_e2m1x2_to_f16x2(c1 >> shift);
          const uint32_t t2 = cvt_e2m1x2_to_f16x2(c2 >> shift);
          const uint32_t t3 = cvt_e2m1x2_to_f16x2(c3 >> shift);
          uint32_t ev01, od01, ev23, od23;
          asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(ev01) : "r"(t0), "r"(t1));
          asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(od01) : "r"(t0), "r"(t1));
          asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(ev23) : "r"(t2), "r"(t3));
          asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(od23) : "r"(t2), "r"(t3));
          mma_f16(
              acc[4 * g + m],
              mul_f16x2(ev01, sf01),
              mul_f16x2(od01, sf01),
              mul_f16x2(ev23, sf23),
              mul_f16x2(od23, sf23),
              p_lo[sub],
              p_hi[sub]);
        }
      }
    }
    __syncwarp();
    read_slot = (read_slot == kRing - 1) ? 0 : (read_slot + 1);
  }

  const float inv_a = norm_a > 0.0f ? div_full(1.0f, norm_a) : 0.0f;
  const float inv_b = norm_b > 0.0f ? div_full(1.0f, norm_b) : 0.0f;
  const uint32_t* const gate_a =
      p.gate ? reinterpret_cast<const uint32_t*>(p.gate + query * p.gate_stride_row + ha * p.gate_stride_head)
             : nullptr;
  const uint32_t* const gate_b =
      p.gate ? reinterpret_cast<const uint32_t*>(p.gate + query * p.gate_stride_row + hb * p.gate_stride_head)
             : nullptr;

#pragma unroll
  for (int g = 0; g < 4; ++g) {
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int idx32 = 32 * g + 4 * quad + m;
      float oa0 = acc[4 * g + m][0] * inv_a, oa1 = acc[4 * g + m][2] * inv_a;
      float ob0 = acc[4 * g + m][1] * inv_b, ob1 = acc[4 * g + m][3] * inv_b;
      if (gate_a != nullptr) {
        const uint32_t ga = gate_a[idx32], gb = gate_b[idx32];
        const float sa0 = 1.0f / (1.0f + expf(-bf16_bits_to_float(ga & 0xffffu)));
        const float sa1 = 1.0f / (1.0f + expf(-bf16_bits_to_float(ga >> 16)));
        const float sb0 = 1.0f / (1.0f + expf(-bf16_bits_to_float(gb & 0xffffu)));
        const float sb1 = 1.0f / (1.0f + expf(-bf16_bits_to_float(gb >> 16)));
        oa0 = __bfloat162float(__float2bfloat16_rn(oa0)) * sa0;
        oa1 = __bfloat162float(__float2bfloat16_rn(oa1)) * sa1;
        ob0 = __bfloat162float(__float2bfloat16_rn(ob0)) * sb0;
        ob1 = __bfloat162float(__float2bfloat16_rn(ob1)) * sb1;
      }
      out_a[idx32] = pack_bf16(oa1, oa0);
      out_b[idx32] = pack_bf16(ob1, ob0);
    }
  }
}

inline void
run(tvm::ffi::TensorView q,
    tvm::ffi::TensorView k_codes,
    tvm::ffi::TensorView v_codes,
    tvm::ffi::TensorView k_scales,
    tvm::ffi::TensorView v_scales,
    tvm::ffi::TensorView gate,
    bool has_gate,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView req_to_token,
    tvm::ffi::TensorView req_indices,
    tvm::ffi::TensorView cu_q,
    tvm::ffi::TensorView kv_lens,
    double scale,
    int64_t max_q) {
  using host::RuntimeCheck;
  const int64_t rows = q.size(0);
  if (rows == 0 || max_q <= 0) return;
  const int64_t num_seqs = cu_q.size(0) - 1;
  RuntimeCheck(num_seqs > 0 && num_seqs <= 65535 / kKvHeads, "Unsupported batch size");
  RuntimeCheck(q.size(1) == kQueryHeads && q.size(2) == kDim, "Requires Q [T, 16, 256]");
  RuntimeCheck(k_codes.size(1) == kKvHeads && k_codes.size(2) == kCodeBytes, "Requires NVFP4 KV codes");
  RuntimeCheck(k_scales.size(1) == kKvHeads && k_scales.size(2) == kScaleBlocks, "Requires NVFP4 KV scales");

  const Params params{
      .q = static_cast<const __nv_bfloat16*>(q.data_ptr()),
      .k_codes = static_cast<const uint8_t*>(k_codes.data_ptr()),
      .v_codes = static_cast<const uint8_t*>(v_codes.data_ptr()),
      .k_scales = static_cast<const uint8_t*>(k_scales.data_ptr()),
      .v_scales = static_cast<const uint8_t*>(v_scales.data_ptr()),
      .gate = has_gate ? static_cast<const __nv_bfloat16*>(gate.data_ptr()) : nullptr,
      .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
      .indices = static_cast<const int32_t*>(indices.data_ptr()),
      .req_to_token = static_cast<const int32_t*>(req_to_token.data_ptr()),
      .req_indices = static_cast<const int32_t*>(req_indices.data_ptr()),
      .cu_q = static_cast<const int32_t*>(cu_q.data_ptr()),
      .kv_lens = static_cast<const int32_t*>(kv_lens.data_ptr()),
      .req_stride = req_to_token.stride(0),
      .gate_stride_row = has_gate ? gate.stride(0) : 0,
      .gate_stride_head = has_gate ? gate.stride(1) : 0,
      .scale = static_cast<float>(scale),
      .topk = static_cast<int32_t>(indices.size(1)),
      .idx_stride = static_cast<int32_t>(indices.stride(0)),
      .num_slots = static_cast<int32_t>(k_codes.size(0)),
      .table_width = static_cast<int32_t>(req_to_token.size(1)),
  };
  host::LaunchKernel(
      dim3(static_cast<unsigned>(max_q), static_cast<unsigned>(num_seqs * kKvHeads)), dim3(32), q.device())
      .enable_pdl(false)(nvfp4_prefill_sm100_kernel, params);
}

}  // namespace sglang::qsa_nvfp4_prefill_sm100
