#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <cub/block/block_scan.cuh>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>
#include <cuda_fp8.h>

namespace sglang {
namespace msa_v1::attn::compact_q8k8::dequant {

namespace {

constexpr int32_t kHeadDim = 128;
constexpr int32_t kPackedHeadDim = kHeadDim / 2;
constexpr int32_t kScaleGroups = kHeadDim / 16;
constexpr int32_t kPageSize = 128;
constexpr int32_t kTopK = 16;
constexpr int32_t kGatherThreads = 256;
constexpr int32_t kGatherTokensPerTile = 64;  // 4 lanes/token -> half-page (64 tokens) per CTA tile
constexpr int32_t kFullPageThreads = 128;
constexpr int32_t kFullPageWarps = kFullPageThreads / 32;
constexpr int32_t kFullPageRowsPerWarp = 8;  // 4 lanes/row -> 8 rows/warp = 32 rows/block
constexpr int32_t kFullPageRowsPerBlock = kFullPageWarps * kFullPageRowsPerWarp;
constexpr int64_t kMaxFullPageBatch = 4096;

// ptxas rejects the QMUL4 PTX (mul.e4m3x4.e2m1x4.e4m3x4) for sm_107a; msa_v1_compact_dequant.py defines
// SGLANG_MSA_V1_FORCE_FP16_DEQUANT on SM107 so the FP16 fallback below is compiled instead.
#if !defined(SGLANG_MSA_V1_FORCE_FP16_DEQUANT) && \
    ((__CUDACC_VER_MAJOR__ > 13) || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
#define SGLANG_MSA_V1_HAS_QMUL4 1
#else
#define SGLANG_MSA_V1_HAS_QMUL4 0
#endif

#if SGLANG_MSA_V1_HAS_QMUL4
SGL_DEVICE uint4 convert_group_qmul4(uint2 packed, uint32_t scale_e4m3x4) {
  uint4 output;
  const uint16_t packed_0 = static_cast<uint16_t>(packed.x);
  const uint16_t packed_1 = static_cast<uint16_t>(packed.x >> 16);
  const uint16_t packed_2 = static_cast<uint16_t>(packed.y);
  const uint16_t packed_3 = static_cast<uint16_t>(packed.y >> 16);
  asm volatile(
      "mul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %0, %4, %8;\n"
      "mul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %1, %5, %8;\n"
      "mul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %2, %6, %8;\n"
      "mul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %3, %7, %8;"
      : "=r"(output.x), "=r"(output.y), "=r"(output.z), "=r"(output.w)
      : "h"(packed_0), "h"(packed_1), "h"(packed_2), "h"(packed_3), "r"(scale_e4m3x4));
  return output;
}
#endif

SGL_DEVICE void convert_e2m1x8_unscaled(uint32_t& output_0, uint32_t& output_1, uint32_t packed, uint32_t scale_f16x2) {
  asm("{\n"
      ".reg .b8 b0, b1, b2, b3;\n"
      ".reg .b32 h0, h1, h2, h3;\n"
      ".reg .b16 e0, e1, e2, e3;\n"
      "mov.b32 {b0, b1, b2, b3}, %2;\n"
      "cvt.rn.f16x2.e2m1x2 h0, b0;\n"
      "cvt.rn.f16x2.e2m1x2 h1, b1;\n"
      "cvt.rn.f16x2.e2m1x2 h2, b2;\n"
      "cvt.rn.f16x2.e2m1x2 h3, b3;\n"
      "mul.rn.f16x2 h0, h0, %3;\n"
      "mul.rn.f16x2 h1, h1, %3;\n"
      "mul.rn.f16x2 h2, h2, %3;\n"
      "mul.rn.f16x2 h3, h3, %3;\n"
      "cvt.rn.satfinite.e4m3x2.f16x2 e0, h0;\n"
      "cvt.rn.satfinite.e4m3x2.f16x2 e1, h1;\n"
      "cvt.rn.satfinite.e4m3x2.f16x2 e2, h2;\n"
      "cvt.rn.satfinite.e4m3x2.f16x2 e3, h3;\n"
      "mov.b32 %0, {e0, e1};\n"
      "mov.b32 %1, {e2, e3};\n"
      "}"
      : "=r"(output_0), "=r"(output_1)
      : "r"(packed), "r"(scale_f16x2));
}

// Native SM100+ E2M1 -> FP16x2 (exact for all 16 E2M1 values including -0.0) -> FP32x2 -> mul.rn.f32x2 -> E4M3x2.
// Bit-identical to scalar E2M1 LUT * (decode_e4m3(scale) * global_scale) -> __nv_cvt_float2_to_fp8x2.
SGL_DEVICE void convert_e2m1x8_scaled(uint32_t& output_0, uint32_t& output_1, uint32_t packed, fp32x2_t scale2) {
  uint32_t h0, h1, h2, h3;
  asm("{\n"
      ".reg .b8 b0, b1, b2, b3;\n"
      "mov.b32 {b0, b1, b2, b3}, %4;\n"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
      "}"
      : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
      : "r"(packed));
  const fp32x2_t f0 = device::math::mul_f32x2(__half22float2(*reinterpret_cast<const __half2*>(&h0)), scale2);
  const fp32x2_t f1 = device::math::mul_f32x2(__half22float2(*reinterpret_cast<const __half2*>(&h1)), scale2);
  const fp32x2_t f2 = device::math::mul_f32x2(__half22float2(*reinterpret_cast<const __half2*>(&h2)), scale2);
  const fp32x2_t f3 = device::math::mul_f32x2(__half22float2(*reinterpret_cast<const __half2*>(&h3)), scale2);
  const uint32_t e0 = __nv_cvt_float2_to_fp8x2(f0, __NV_SATFINITE, __NV_E4M3);
  const uint32_t e1 = __nv_cvt_float2_to_fp8x2(f1, __NV_SATFINITE, __NV_E4M3);
  const uint32_t e2 = __nv_cvt_float2_to_fp8x2(f2, __NV_SATFINITE, __NV_E4M3);
  const uint32_t e3 = __nv_cvt_float2_to_fp8x2(f3, __NV_SATFINITE, __NV_E4M3);
  output_0 = e0 | (e1 << 16);
  output_1 = e2 | (e3 << 16);
}

SGL_DEVICE uint4 load_packed_pair(const uint8_t* ptr, bool aligned16) {
  if (aligned16) {
    return *reinterpret_cast<const uint4*>(ptr);
  }
  const uint2 lo = *reinterpret_cast<const uint2*>(ptr);
  const uint2 hi = *reinterpret_cast<const uint2*>(ptr + 8);
  return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

SGL_DEVICE uint16_t load_scale_pair(const uint8_t* ptr, bool aligned2) {
  if (aligned2) {
    return *reinterpret_cast<const uint16_t*>(ptr);
  }
  return static_cast<uint16_t>(ptr[0]) | (static_cast<uint16_t>(ptr[1]) << 8);
}

SGL_DEVICE void store_fp8_32b(uint8_t* ptr, uint4 lo, uint4 hi, bool aligned32) {
#if SGL_ARCH_BLACKWELL_OR_GREATER
  if (aligned32) {
    device::AlignedVector<uint32_t, 8> out;
    out[0] = lo.x;
    out[1] = lo.y;
    out[2] = lo.z;
    out[3] = lo.w;
    out[4] = hi.x;
    out[5] = hi.y;
    out[6] = hi.z;
    out[7] = hi.w;
    out.store(ptr, 0);
    return;
  }
#else
  (void)aligned32;
#endif
  *reinterpret_cast<uint4*>(ptr) = lo;
  *reinterpret_cast<uint4*>(ptr + 16) = hi;
}

SGL_DEVICE void store_zero_32b(uint8_t* ptr, bool aligned32) {
#if SGL_ARCH_BLACKWELL_OR_GREATER
  if (aligned32) {
    device::AlignedVector<uint32_t, 8> zero;
    zero.fill(0u);
    zero.store(ptr, 0);
    return;
  }
#else
  (void)aligned32;
#endif
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  *reinterpret_cast<uint4*>(ptr) = zero4;
  *reinterpret_cast<uint4*>(ptr + 16) = zero4;
}

// Converts two adjacent 16-element NVFP4 scale groups (16B packed + 2B E4M3 scales) to 32B FP8 E4M3.
SGL_DEVICE void
convert_group_pair(uint4 packed, uint16_t scale_pair, float global_scale, bool is_scaled, uint4& out0, uint4& out1) {
  if (is_scaled) {
    uint32_t scale_f16x2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(scale_f16x2) : "h"(scale_pair));
    const fp32x2_t scales = device::math::mul_f32x2(
        __half22float2(*reinterpret_cast<const __half2*>(&scale_f16x2)), make_float2(global_scale, global_scale));
    const fp32x2_t s0 = make_float2(scales.x, scales.x);
    const fp32x2_t s1 = make_float2(scales.y, scales.y);
    convert_e2m1x8_scaled(out0.x, out0.y, packed.x, s0);
    convert_e2m1x8_scaled(out0.z, out0.w, packed.y, s0);
    convert_e2m1x8_scaled(out1.x, out1.y, packed.z, s1);
    convert_e2m1x8_scaled(out1.z, out1.w, packed.w, s1);
    return;
  }
#if SGLANG_MSA_V1_HAS_QMUL4
  const uint32_t s0_x4 = (static_cast<uint32_t>(scale_pair) & 0xffu) * 0x01010101u;
  const uint32_t s1_x4 = (static_cast<uint32_t>(scale_pair) >> 8) * 0x01010101u;
  out0 = convert_group_qmul4(make_uint2(packed.x, packed.y), s0_x4);
  out1 = convert_group_qmul4(make_uint2(packed.z, packed.w), s1_x4);
#else
  uint32_t scale_f16x2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(scale_f16x2) : "h"(scale_pair));
  const uint32_t s0_f16x2 = __byte_perm(scale_f16x2, scale_f16x2, 0x1010u);
  const uint32_t s1_f16x2 = __byte_perm(scale_f16x2, scale_f16x2, 0x3232u);
  convert_e2m1x8_unscaled(out0.x, out0.y, packed.x, s0_f16x2);
  convert_e2m1x8_unscaled(out0.z, out0.w, packed.y, s0_f16x2);
  convert_e2m1x8_unscaled(out1.x, out1.y, packed.z, s1_f16x2);
  convert_e2m1x8_unscaled(out1.z, out1.w, packed.w, s1_f16x2);
#endif
}

// Tile-granular CTA scheduling: each CTA iteration processes one full page (kTilesPerPage == 1, 128 tokens = 2 passes)
// or one half-page (kTilesPerPage == 2, 64 tokens = 1 pass, used when total_pages < 2 * sm_count to saturate all SMs).
// All 256 threads in the CTA share uniform page metadata (zero per-token divisions, 64x-128x fewer metadata loads) and
// map 4 lanes per token (16B packed loads + 2B scale loads -> 32B FP8 stores).
template <int32_t kTilesPerPage>
__global__ __launch_bounds__(kGatherThreads) void gather_dequant_pair_kernel(
    const uint8_t* __restrict__ packed_k,
    const uint8_t* __restrict__ packed_v,
    const uint8_t* __restrict__ scale_k,
    const uint8_t* __restrict__ scale_v,
    const float* __restrict__ global_scale_ptr,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ topk,
    const int32_t* __restrict__ query_seq_lens,
    uint8_t* __restrict__ output_k,
    uint8_t* __restrict__ output_v,
    int64_t total_tiles,
    int64_t payload_page_stride,
    int64_t scale_page_stride,
    int32_t num_query_rows,
    int32_t num_kv_heads,
    int32_t max_pages,
    int32_t q_len_per_req) {
  static_assert(kTilesPerPage == 1 || kTilesPerPage == 2);
  constexpr int32_t kPassesPerTile = (kPageSize / kGatherTokensPerTile) / kTilesPerPage;

  const float global_scale = *global_scale_ptr;
  const bool is_scaled = (global_scale != 1.0f);
  const bool pk_aligned16 =
      ((reinterpret_cast<uintptr_t>(packed_k) | static_cast<uintptr_t>(payload_page_stride)) & 15u) == 0u;
  const bool pv_aligned16 =
      ((reinterpret_cast<uintptr_t>(packed_v) | static_cast<uintptr_t>(payload_page_stride)) & 15u) == 0u;
  const bool sk_aligned2 =
      ((reinterpret_cast<uintptr_t>(scale_k) | static_cast<uintptr_t>(scale_page_stride)) & 1u) == 0u;
  const bool sv_aligned2 =
      ((reinterpret_cast<uintptr_t>(scale_v) | static_cast<uintptr_t>(scale_page_stride)) & 1u) == 0u;
  const bool out_aligned32 =
      ((reinterpret_cast<uintptr_t>(output_k) | reinterpret_cast<uintptr_t>(output_v)) & 31u) == 0u;

  const int32_t tx = static_cast<int32_t>(threadIdx.x);
  const int32_t tok_in_pass = tx >> 2;  // 0..63
  const int32_t grp2 = tx & 3;          // 0..3 (2 scale groups = 32 elements per thread)

  for (int64_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int64_t page_idx = (kTilesPerPage == 2) ? (tile >> 1) : tile;
    const int32_t tile_tok_base = (kTilesPerPage == 2) ? static_cast<int32_t>((tile & 1) * kGatherTokensPerTile) : 0;
    const int64_t qh = page_idx >> 4;
    const int32_t head = static_cast<int32_t>(qh % num_kv_heads);
    const int32_t query = static_cast<int32_t>(qh / num_kv_heads);
    const int32_t logical_page = topk[page_idx];
    const int32_t seq_len = query < num_query_rows ? query_seq_lens[query] : 0;
    const bool page_ok = (query < num_query_rows) && (logical_page >= 0) && (logical_page < max_pages);
    const int32_t valid_toks = page_ok ? max(0, min(kPageSize, seq_len - logical_page * kPageSize)) : 0;

    const int64_t out_page_base = page_idx * kPageSize * kHeadDim + grp2 * 32;
    if (valid_toks <= tile_tok_base) {
#pragma unroll
      for (int32_t pass = 0; pass < kPassesPerTile; ++pass) {
        const int32_t tok = tile_tok_base + pass * kGatherTokensPerTile + tok_in_pass;
        const int64_t out_offset = out_page_base + static_cast<int64_t>(tok) * kHeadDim;
        store_zero_32b(output_k + out_offset, out_aligned32);
        store_zero_32b(output_v + out_offset, out_aligned32);
      }
      continue;
    }

    const int32_t request = query / q_len_per_req;
    const int32_t physical_page = page_table[static_cast<int64_t>(request) * max_pages + logical_page];
    // Payload and scale pages may sit inside wider per-page rows, so each keeps its own stride.
    const int64_t pay_base = static_cast<int64_t>(physical_page) * payload_page_stride +
                             static_cast<int64_t>(head) * kPageSize * kPackedHeadDim + grp2 * 16;
    const int64_t scl_base = static_cast<int64_t>(physical_page) * scale_page_stride +
                             static_cast<int64_t>(head) * kPageSize * kScaleGroups + grp2 * 2;

#pragma unroll
    for (int32_t pass = 0; pass < kPassesPerTile; ++pass) {
      const int32_t tok = tile_tok_base + pass * kGatherTokensPerTile + tok_in_pass;
      const int64_t out_offset = out_page_base + static_cast<int64_t>(tok) * kHeadDim;
      if (tok < valid_toks) {
        const int64_t payload_offset = pay_base + static_cast<int64_t>(tok) * kPackedHeadDim;
        const int64_t scale_offset = scl_base + static_cast<int64_t>(tok) * kScaleGroups;
        const uint4 pk = load_packed_pair(packed_k + payload_offset, pk_aligned16);
        const uint4 pv = load_packed_pair(packed_v + payload_offset, pv_aligned16);
        const uint16_t sk = load_scale_pair(scale_k + scale_offset, sk_aligned2);
        const uint16_t sv = load_scale_pair(scale_v + scale_offset, sv_aligned2);
        uint4 ok0, ok1, ov0, ov1;
        convert_group_pair(pk, sk, global_scale, is_scaled, ok0, ok1);
        convert_group_pair(pv, sv, global_scale, is_scaled, ov0, ov1);
        store_fp8_32b(output_k + out_offset, ok0, ok1, out_aligned32);
        store_fp8_32b(output_v + out_offset, ov0, ov1, out_aligned32);
      } else {
        store_zero_32b(output_k + out_offset, out_aligned32);
        store_zero_32b(output_v + out_offset, out_aligned32);
      }
    }
  }
}

// Rows are numbered over live tokens only: row_offsets is the exclusive prefix sum of min(seq_len, max_pages * 128).
// Uses 4 lanes per row (16B packed loads + 2B scale loads -> 32B FP8 stores) and shares request binary search +
// page_table lookup across the 4-lane subgroup via warp shuffle.
__global__ __launch_bounds__(kFullPageThreads) void full_page_dequant_kernel(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scale,
    const float* __restrict__ global_scale_ptr,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ seq_lens,
    uint8_t* __restrict__ output,
    int32_t batch,
    int64_t payload_page_stride,
    int64_t scale_page_stride,
    int32_t max_pages) {
  using BlockScan = cub::BlockScan<int64_t, kFullPageThreads>;
  __shared__ typename BlockScan::TempStorage scan_storage;
  extern __shared__ int64_t row_offsets[];

  const int32_t max_rows = max_pages * kPageSize;
  const int32_t per_thread = (batch + kFullPageThreads - 1) / kFullPageThreads;
  const int32_t first = min(static_cast<int32_t>(threadIdx.x) * per_thread, batch);
  const int32_t last = min(first + per_thread, batch);
  int64_t live_rows = 0;
  for (int32_t request = first; request < last; ++request) {
    live_rows += max(0, min(seq_lens[request], max_rows));
  }
  int64_t offset;
  BlockScan(scan_storage).ExclusiveSum(live_rows, offset);
  for (int32_t request = first; request < last; ++request) {
    row_offsets[request] = offset;
    offset += max(0, min(seq_lens[request], max_rows));
  }
  if (first < last && last == batch) {
    row_offsets[batch] = offset;
  }
  __syncthreads();

  const float global_scale = *global_scale_ptr;
  const bool is_scaled = (global_scale != 1.0f);
  const bool packed_aligned16 =
      ((reinterpret_cast<uintptr_t>(packed) | static_cast<uintptr_t>(payload_page_stride)) & 15u) == 0u;
  const bool scale_aligned2 =
      ((reinterpret_cast<uintptr_t>(scale) | static_cast<uintptr_t>(scale_page_stride)) & 1u) == 0u;
  const bool out_aligned32 = (reinterpret_cast<uintptr_t>(output) & 31u) == 0u;

  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t row_in_warp = lane >> 2;
  const int32_t grp2 = lane & 3;
  const int32_t source_lane = row_in_warp << 2;
  const uint32_t subgroup_mask = 0xfu << source_lane;

  // Each block takes one contiguous slice of the live rows, so lane 0 of each 4-lane subgroup searches for its
  // request only when it crosses into a later one and broadcasts (physical_page, token) to its 3 peer lanes.
  const int64_t total_rows = row_offsets[batch];
  const int64_t block_rows = static_cast<int64_t>(gridDim.x) * kFullPageRowsPerBlock;
  const int64_t slice = (total_rows + block_rows - 1) / block_rows * kFullPageRowsPerBlock;
  const int64_t end = min(static_cast<int64_t>(blockIdx.x + 1) * slice, total_rows);
  int32_t request = 0;
  for (int64_t row = static_cast<int64_t>(blockIdx.x) * slice + warp * kFullPageRowsPerWarp + row_in_warp; row < end;
       row += kFullPageRowsPerBlock) {
    int32_t physical_page = 0;
    int32_t token = 0;
    if (grp2 == 0) {
      if (row >= row_offsets[request + 1]) {
        int32_t high = batch - 1;
        while (request < high) {
          const int32_t mid = (request + high + 1) >> 1;
          if (row_offsets[mid] <= row) {
            request = mid;
          } else {
            high = mid - 1;
          }
        }
      }
      const int32_t logical_token = static_cast<int32_t>(row - row_offsets[request]);
      physical_page = page_table[static_cast<int64_t>(request) * max_pages + (logical_token >> 7)];
      token = logical_token & (kPageSize - 1);
    }
    physical_page = __shfl_sync(subgroup_mask, physical_page, source_lane);
    token = __shfl_sync(subgroup_mask, token, source_lane);

    const int64_t physical_row = static_cast<int64_t>(physical_page) * kPageSize + token;
    const int64_t payload_offset =
        static_cast<int64_t>(physical_page) * payload_page_stride + token * kPackedHeadDim + grp2 * 16;
    const int64_t scale_offset =
        static_cast<int64_t>(physical_page) * scale_page_stride + token * kScaleGroups + grp2 * 2;

    const uint4 values = load_packed_pair(packed + payload_offset, packed_aligned16);
    const uint16_t scales = load_scale_pair(scale + scale_offset, scale_aligned2);
    uint4 out0, out1;
    convert_group_pair(values, scales, global_scale, is_scaled, out0, out1);
    store_fp8_32b(output + physical_row * kHeadDim + grp2 * 32, out0, out1, out_aligned32);
  }
}

}  // namespace

inline void gather_dequant_pair(
    const tvm::ffi::TensorView packed_k,
    const tvm::ffi::TensorView packed_v,
    const tvm::ffi::TensorView scale_k,
    const tvm::ffi::TensorView scale_v,
    const tvm::ffi::TensorView global_scale,
    const tvm::ffi::TensorView page_table,
    const tvm::ffi::TensorView topk,
    const tvm::ffi::TensorView query_seq_lens,
    const tvm::ffi::TensorView output_k,
    const tvm::ffi::TensorView output_v,
    const int64_t q_len_per_req_arg) {
  using namespace host;
  auto P = SymbolicSize{"pages"};
  auto B = SymbolicSize{"batch"};
  auto M = SymbolicSize{"max_pages"};
  auto Q = SymbolicSize{"query_rows"};
  auto H = SymbolicSize{"kv_heads"};
  auto PS = SymbolicSize{"payload_page_stride"};
  auto SS = SymbolicSize{"scale_page_stride"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();

  TensorMatcher({P, H, kPageSize, kPackedHeadDim})
      .with_strides({PS, kPageSize * kPackedHeadDim, kPackedHeadDim, 1})
      .with_dtype<uint8_t>()
      .with_device<kDLCUDA>(device)
      .verify(packed_k)
      .verify(packed_v);
  TensorMatcher({P, H, kPageSize, kScaleGroups})
      .with_strides({SS, kPageSize * kScaleGroups, kScaleGroups, 1})
      .with_dtype<uint8_t>()
      .with_device<kDLCUDA>(device)
      .verify(scale_k)
      .verify(scale_v);
  TensorMatcher({1}).with_dtype<float>().with_device<kDLCUDA>(device).verify(global_scale);
  TensorMatcher({B, M}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(page_table);
  TensorMatcher({Q, H, kTopK}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(topk);
  TensorMatcher({Q}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(query_seq_lens);
  TensorMatcher({Q, H, kTopK, kPageSize, kHeadDim}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).verify(output_k);
  TensorMatcher({Q, H, kTopK, kPageSize, kHeadDim}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).verify(output_v);

  const int32_t q_len_per_req = static_cast<int32_t>(q_len_per_req_arg);
  CHECK_HOST(q_len_per_req > 0);
  CHECK_HOST(B.unwrap() * q_len_per_req == Q.unwrap()) << "batch * q_len_per_req must equal query_rows";
  const int64_t total_pages = Q.unwrap() * H.unwrap() * kTopK;
  if (total_pages == 0) {
    return;
  }
  int32_t sm_count = 0;
  CHECK_CUDA(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device.unwrap().device_id));
  const bool use_half_page = total_pages < static_cast<int64_t>(sm_count) * 2;
  const int64_t total_tiles = use_half_page ? (total_pages * 2) : total_pages;
  const int32_t grid = static_cast<int32_t>(std::min(total_tiles, static_cast<int64_t>(sm_count) * 8));
  auto launch_gather = [&](auto kernel) {
    LaunchKernel(grid, kGatherThreads, device.unwrap())(  //
        kernel,
        static_cast<const uint8_t*>(packed_k.data_ptr()),
        static_cast<const uint8_t*>(packed_v.data_ptr()),
        static_cast<const uint8_t*>(scale_k.data_ptr()),
        static_cast<const uint8_t*>(scale_v.data_ptr()),
        static_cast<const float*>(global_scale.data_ptr()),
        static_cast<const int32_t*>(page_table.data_ptr()),
        static_cast<const int32_t*>(topk.data_ptr()),
        static_cast<const int32_t*>(query_seq_lens.data_ptr()),
        static_cast<uint8_t*>(output_k.data_ptr()),
        static_cast<uint8_t*>(output_v.data_ptr()),
        total_tiles,
        PS.unwrap(),
        SS.unwrap(),
        static_cast<int32_t>(Q.unwrap()),
        static_cast<int32_t>(H.unwrap()),
        static_cast<int32_t>(M.unwrap()),
        q_len_per_req);
  };
  if (use_half_page) {
    launch_gather(gather_dequant_pair_kernel<2>);
  } else {
    launch_gather(gather_dequant_pair_kernel<1>);
  }
}

inline void full_page_dequant(
    const tvm::ffi::TensorView packed,
    const tvm::ffi::TensorView scale,
    const tvm::ffi::TensorView global_scale,
    const tvm::ffi::TensorView page_table,
    const tvm::ffi::TensorView seq_lens,
    const tvm::ffi::TensorView output) {
  using namespace host;
  auto P = SymbolicSize{"pages"};
  auto B = SymbolicSize{"batch"};
  auto M = SymbolicSize{"max_pages"};
  auto PS = SymbolicSize{"payload_page_stride"};
  auto SS = SymbolicSize{"scale_page_stride"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();

  TensorMatcher({P, kPageSize, kPackedHeadDim})
      .with_strides({PS, kPackedHeadDim, 1})
      .with_dtype<uint8_t>()
      .with_device<kDLCUDA>(device)
      .verify(packed);
  TensorMatcher({P, kPageSize, kScaleGroups})
      .with_strides({SS, kScaleGroups, 1})
      .with_dtype<uint8_t>()
      .with_device<kDLCUDA>(device)
      .verify(scale);
  TensorMatcher({1}).with_dtype<float>().with_device<kDLCUDA>(device).verify(global_scale);
  TensorMatcher({B, M}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(page_table);
  TensorMatcher({B}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(seq_lens);
  TensorMatcher({P, kPageSize, kHeadDim}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).verify(output);

  const int64_t batch = B.unwrap();
  CHECK_HOST(batch > 0 && batch <= kMaxFullPageBatch)
      << "full_page_dequant supports 1 to " << kMaxFullPageBatch << " requests, got " << batch;
  const int64_t rows = batch * M.unwrap() * kPageSize;
  CHECK_HOST(rows > 0);
  const int64_t required_blocks = host::div_ceil(rows, int64_t{kFullPageRowsPerBlock});
  int32_t sm_count = 0;
  CHECK_CUDA(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device.unwrap().device_id));
  const std::size_t row_offset_bytes = static_cast<std::size_t>(batch + 1) * sizeof(int64_t);
  // One wave: the row offsets take shared memory, which can cut the blocks that fit on an SM.
  int32_t blocks_per_sm = 0;
  CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks_per_sm, full_page_dequant_kernel, kFullPageThreads, row_offset_bytes));
  const int32_t grid =
      static_cast<int32_t>(std::min(required_blocks, static_cast<int64_t>(sm_count) * std::max(blocks_per_sm, 1)));
  LaunchKernel(grid, kFullPageThreads, device.unwrap(), row_offset_bytes)(  //
      full_page_dequant_kernel,
      static_cast<const uint8_t*>(packed.data_ptr()),
      static_cast<const uint8_t*>(scale.data_ptr()),
      static_cast<const float*>(global_scale.data_ptr()),
      static_cast<const int32_t*>(page_table.data_ptr()),
      static_cast<const int32_t*>(seq_lens.data_ptr()),
      static_cast<uint8_t*>(output.data_ptr()),
      static_cast<int32_t>(batch),
      PS.unwrap(),
      SS.unwrap(),
      static_cast<int32_t>(M.unwrap()));
}

}  // namespace msa_v1::attn::compact_q8k8::dequant
}  // namespace sglang
