// SPDX-License-Identifier: Apache-2.0
// SM120 direct candidate-block FP4 sparse MQA logits for DeepSeek-V4.1 indexers.
//
// Scores each query row against its published size-8 candidate blocks directly out
// of the paged FP4 index-K pool using SM120 hardware block-scaled e2m1 Tensor Cores
// (`mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64`).
//
// Each warp keeps one query row's 32 or 64 heads (packed e2m1 + ue8m0 scales + bf16
// head weights) resident in registers with 0 B shared memory, and streams pairs of
// 8-token candidate blocks (16 keys = one M=16 MMA tile) via coalesced 512-byte
// vectorized global loads and an in-quad 4x4 register butterfly transpose.

#pragma once

#if defined(SGL_CUDA_ARCH) && SGL_CUDA_ARCH != 1200 && SGL_CUDA_ARCH != 1210
#error "deepseek_v4/fp4_sparse_mqa_logits_sm120.cuh requires SM120 or SM121"
#endif

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>

namespace sglang::fp4_sparse_mqa_sm120 {

inline constexpr uint32_t kBlockTokens = 8;
inline constexpr uint32_t kKeyBytes = 64;
inline constexpr uint32_t kHeadDim = 128;
inline constexpr uint32_t kWarpsPerCTA = 4;
inline constexpr uint32_t kThreadsPerCTA = kWarpsPerCTA * 32;
inline constexpr uint32_t kSchedBlockSize = 256;

struct ScheduleBuildParams {
  const int32_t* __restrict__ blocks;
  const int32_t* __restrict__ seq_lens;
  const int32_t* __restrict__ page_table;
  int32_t* __restrict__ schedule;
  int64_t blocks_stride;
  int64_t page_table_stride;
  int64_t schedule_stride;
  uint32_t topk_blocks;
  uint32_t page_bits;
};

struct SparseLogitsParams {
  const uint8_t* __restrict__ q_fp4;
  const uint32_t* __restrict__ q_sf;
  const uint8_t* __restrict__ k_cache;
  const __nv_bfloat16* __restrict__ weights;
  const int32_t* __restrict__ schedule;
  __nv_bfloat16* __restrict__ logits;
  int64_t q_row_stride;
  int64_t q_sf_row_stride;
  int64_t k_page_stride;
  int64_t w_row_stride;
  int64_t sched_row_stride;
  int64_t logits_row_stride;
  uint32_t num_rows;
  uint32_t topk_blocks;
  uint32_t page_size;
  uint32_t page_bits;
  uint32_t split_b;
};

SGL_DEVICE uint4 ldg_nc_v4(const void* ptr) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
  return r;
}

SGL_DEVICE uint32_t ldg_nc_u32(const uint32_t* ptr) {
  uint32_t r;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(ptr));
  return r;
}

SGL_DEVICE void
fp4_mma_m16n8k64(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint16_t sfa, uint16_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
      "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]),
        "r"(a[1]),
        "r"(a[2]),
        "r"(a[3]),
        "r"(b0),
        "r"(b1),
        "r"(static_cast<uint32_t>(sfa)),
        "n"(static_cast<uint16_t>(0)),
        "n"(static_cast<uint16_t>(0)),
        "r"(static_cast<uint32_t>(sfb)),
        "n"(static_cast<uint16_t>(0)),
        "n"(static_cast<uint16_t>(0)));
}

// In-register 4x4 uint32 transpose within each 4-lane quad (t = lane & 3).
// Input on lane t: row t = (v.x, v.y, v.z, v.w). Output on lane t: column t = (c0, c1, c2, c3).
SGL_DEVICE void transpose_quad_4x4(const uint4& v, uint32_t t, uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3) {
  uint32_t t0 = (t & 1u) ? v.x : v.y;
  uint32_t t1 = (t & 1u) ? v.z : v.w;
  t0 = __shfl_xor_sync(0xffffffffu, t0, 1);
  t1 = __shfl_xor_sync(0xffffffffu, t1, 1);
  const uint32_t a0 = (t & 1u) ? t0 : v.x;
  const uint32_t a1 = (t & 1u) ? v.y : t0;
  const uint32_t a2 = (t & 1u) ? t1 : v.z;
  const uint32_t a3 = (t & 1u) ? v.w : t1;

  uint32_t s0 = (t & 2u) ? a0 : a2;
  uint32_t s1 = (t & 2u) ? a1 : a3;
  s0 = __shfl_xor_sync(0xffffffffu, s0, 2);
  s1 = __shfl_xor_sync(0xffffffffu, s1, 2);
  c0 = (t & 2u) ? s0 : a0;
  c1 = (t & 2u) ? s1 : a1;
  c2 = (t & 2u) ? a2 : s0;
  c3 = (t & 2u) ? a3 : s1;
}

template <bool kUsePDL>
__global__
__launch_bounds__(kSchedBlockSize, 4) void build_schedule_kernel(const __grid_constant__ ScheduleBuildParams params) {
  device::PDLWaitPrimary<kUsePDL>();
  const uint32_t row = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const int32_t raw_len = params.seq_lens[row];
  const uint32_t seq_len = raw_len > 0 ? static_cast<uint32_t>(raw_len) : 0u;
  const uint32_t nblocks = (seq_len + kBlockTokens - 1u) / kBlockTokens;
  const uint32_t n_valid = nblocks < params.topk_blocks ? nblocks : params.topk_blocks;

  int32_t* __restrict__ dst = params.schedule + static_cast<int64_t>(row) * params.schedule_stride;
  if (tid == 0) {
    dst[0] = static_cast<int32_t>(n_valid);
  }
  const int32_t* __restrict__ src_blocks = params.blocks + static_cast<int64_t>(row) * params.blocks_stride;
  const int32_t* __restrict__ pt = params.page_table + static_cast<int64_t>(row) * params.page_table_stride;
  const uint32_t bpp_mask = (1u << params.page_bits) - 1u;

  for (uint32_t j = tid; j < n_valid; j += kSchedBlockSize) {
    const uint32_t id = static_cast<uint32_t>(src_blocks[j]);
    dst[1u + j] = (pt[id >> params.page_bits] << params.page_bits) | static_cast<int32_t>(id & bpp_mask);
  }
  device::PDLTriggerSecondary<kUsePDL>();
}

template <uint32_t kNTilesPerQ>
SGL_DEVICE void score_block_pair(
    const uint4& v0,
    uint32_t sf0,
    const uint4& v1,
    uint32_t sf1,
    bool has_b1,
    uint32_t g,
    uint32_t t,
    const uint32_t (&q_b0)[kNTilesPerQ][2],
    const uint32_t (&q_b1)[kNTilesPerQ][2],
    const uint32_t (&q_sfb)[kNTilesPerQ],
    const float (&q_w0)[kNTilesPerQ],
    const float (&q_w1)[kNTilesPerQ],
    __nv_bfloat16* __restrict__ out_row,
    uint32_t b_idx0) {
  uint32_t a_k0[4], a_k1[4];
  transpose_quad_4x4(v0, t, a_k0[0], a_k0[2], a_k1[0], a_k1[2]);
  transpose_quad_4x4(v1, t, a_k0[1], a_k0[3], a_k1[1], a_k1[3]);

  const uint32_t sf_kv = (t & 1u) ? sf1 : sf0;
  const uint16_t sfa_0 = static_cast<uint16_t>(sf_kv & 0xFFFFu);
  const uint16_t sfa_1 = static_cast<uint16_t>(sf_kv >> 16);

  float partial_0 = 0.0f;
  float partial_1 = 0.0f;
#pragma unroll
  for (uint32_t nt = 0; nt < kNTilesPerQ; ++nt) {
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    fp4_mma_m16n8k64(d, a_k0, q_b0[nt][0], q_b0[nt][1], sfa_0, static_cast<uint16_t>(q_sfb[nt] & 0xFFFFu));
    fp4_mma_m16n8k64(d, a_k1, q_b1[nt][0], q_b1[nt][1], sfa_1, static_cast<uint16_t>(q_sfb[nt] >> 16));
    partial_0 += fmaxf(d[0], 0.0f) * q_w0[nt] + fmaxf(d[1], 0.0f) * q_w1[nt];
    partial_1 += fmaxf(d[2], 0.0f) * q_w0[nt] + fmaxf(d[3], 0.0f) * q_w1[nt];
  }

  partial_0 += __shfl_xor_sync(0xffffffffu, partial_0, 1);
  partial_1 += __shfl_xor_sync(0xffffffffu, partial_1, 1);
  partial_0 += __shfl_xor_sync(0xffffffffu, partial_0, 2);
  partial_1 += __shfl_xor_sync(0xffffffffu, partial_1, 2);

  if (t == 0u) {
    out_row[b_idx0 * kBlockTokens + g] = __float2bfloat16_rn(partial_0);
    if (has_b1) {
      out_row[(b_idx0 + 1u) * kBlockTokens + g] = __float2bfloat16_rn(partial_1);
    }
  }
}

template <bool kUsePDL, uint32_t kNumHeads>
__global__ __launch_bounds__(kThreadsPerCTA, kNumHeads == 32 ? 6 : 4) void fp4_paged_sparse_mqa_logits_kernel(
    const __grid_constant__ SparseLogitsParams params) {
  static_assert(kNumHeads == 32 || kNumHeads == 64);
  constexpr uint32_t kNTilesPerQ = kNumHeads / 8u;

  device::PDLWaitPrimary<kUsePDL>();

  const uint32_t warp_in_cta = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;
  const uint32_t bpp_mask = (1u << params.page_bits) - 1u;
  const uint32_t scale_offset_bytes = params.page_size * kKeyBytes;
  const uint32_t total_warps = params.num_rows * params.split_b;
  const uint32_t grid_warps = gridDim.x * kWarpsPerCTA;

  for (uint32_t gw = blockIdx.x * kWarpsPerCTA + warp_in_cta; gw < total_warps; gw += grid_warps) {
    const uint32_t row = gw / params.split_b;
    const uint32_t split_idx = gw % params.split_b;

    const int32_t* __restrict__ sched_row = params.schedule + static_cast<int64_t>(row) * params.sched_row_stride;
    const uint32_t n_valid = static_cast<uint32_t>(sched_row[0]);
    const uint32_t num_pairs = (n_valid + 1u) >> 1;
    const uint32_t pair_start = (num_pairs * split_idx) / params.split_b;
    const uint32_t pair_end = (num_pairs * (split_idx + 1u)) / params.split_b;
    if (pair_start >= pair_end) {
      continue;
    }

    // Load this query row's heads, scales, and bf16 weights into registers once.
    const uint32_t* __restrict__ q_row_u32 =
        reinterpret_cast<const uint32_t*>(params.q_fp4 + static_cast<int64_t>(row) * params.q_row_stride);
    const uint32_t* __restrict__ q_sf_row = params.q_sf + static_cast<int64_t>(row) * params.q_sf_row_stride;
    const __nv_bfloat16* __restrict__ w_row = params.weights + static_cast<int64_t>(row) * params.w_row_stride;

    uint32_t q_b0[kNTilesPerQ][2];
    uint32_t q_b1[kNTilesPerQ][2];
    uint32_t q_sfb[kNTilesPerQ];
    float q_w0[kNTilesPerQ];
    float q_w1[kNTilesPerQ];

#pragma unroll
    for (uint32_t nt = 0; nt < kNTilesPerQ; ++nt) {
      const uint32_t head = nt * 8u + g;
      const uint32_t* h_ptr = q_row_u32 + head * 16u;
      q_b0[nt][0] = h_ptr[0u + t];
      q_b0[nt][1] = h_ptr[4u + t];
      q_b1[nt][0] = h_ptr[8u + t];
      q_b1[nt][1] = h_ptr[12u + t];
      q_sfb[nt] = q_sf_row[head];
      const uint32_t h_w = nt * 8u + t * 2u;
      q_w0[nt] = __bfloat162float(w_row[h_w]);
      q_w1[nt] = __bfloat162float(w_row[h_w + 1u]);
    }

    __nv_bfloat16* __restrict__ out_row = params.logits + static_cast<int64_t>(row) * params.logits_row_stride;

    const auto load_block = [&](uint32_t phys, uint4& v_out, uint32_t& sf_out) {
      const uint32_t page = phys >> params.page_bits;
      const uint32_t slot0 = (phys & bpp_mask) * kBlockTokens;
      const uint8_t* page_ptr = params.k_cache + static_cast<int64_t>(page) * params.k_page_stride;
      v_out = ldg_nc_v4(page_ptr + slot0 * kKeyBytes + lane * 16u);
      sf_out = ldg_nc_u32(reinterpret_cast<const uint32_t*>(page_ptr + scale_offset_bytes) + slot0 + g);
    };

    uint32_t p = pair_start;
    // 2-pair unrolled main loop: issues 4 block loads up front to hide L2 latency.
    for (; p + 1u < pair_end; p += 2u) {
      const uint32_t b0_a = 2u * p;
      const uint32_t b0_b = 2u * (p + 1u);
      const bool has_b1_b = (b0_b + 1u) < n_valid;

      const uint32_t phys0_a = static_cast<uint32_t>(sched_row[1u + b0_a]);
      const uint32_t phys1_a = static_cast<uint32_t>(sched_row[2u + b0_a]);
      const uint32_t phys0_b = static_cast<uint32_t>(sched_row[1u + b0_b]);

      uint4 v0_a, v1_a, v0_b, v1_b = {0u, 0u, 0u, 0u};
      uint32_t sf0_a, sf1_a, sf0_b, sf1_b = 0x7F7F7F7Fu;
      load_block(phys0_a, v0_a, sf0_a);
      load_block(phys1_a, v1_a, sf1_a);
      load_block(phys0_b, v0_b, sf0_b);
      if (has_b1_b) {
        const uint32_t phys1_b = static_cast<uint32_t>(sched_row[2u + b0_b]);
        load_block(phys1_b, v1_b, sf1_b);
      }

      score_block_pair<kNTilesPerQ>(v0_a, sf0_a, v1_a, sf1_a, true, g, t, q_b0, q_b1, q_sfb, q_w0, q_w1, out_row, b0_a);
      score_block_pair<kNTilesPerQ>(
          v0_b, sf0_b, v1_b, sf1_b, has_b1_b, g, t, q_b0, q_b1, q_sfb, q_w0, q_w1, out_row, b0_b);
    }

    if (p < pair_end) {
      const uint32_t b0 = 2u * p;
      const bool has_b1 = (b0 + 1u) < n_valid;
      uint4 v0, v1 = {0u, 0u, 0u, 0u};
      uint32_t sf0, sf1 = 0x7F7F7F7Fu;
      load_block(static_cast<uint32_t>(sched_row[1u + b0]), v0, sf0);
      if (has_b1) {
        load_block(static_cast<uint32_t>(sched_row[2u + b0]), v1, sf1);
      }
      score_block_pair<kNTilesPerQ>(v0, sf0, v1, sf1, has_b1, g, t, q_b0, q_b1, q_sfb, q_w0, q_w1, out_row, b0);
    }
  }

  device::PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct Fp4SparseMqaSm120Kernel {
  static void build_schedule(
      const tvm::ffi::TensorView blocks,
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::TensorView page_table,
      const tvm::ffi::TensorView schedule,
      const uint32_t page_size) {
    using namespace host;
    auto B = SymbolicSize{"num_rows"};
    auto K = SymbolicSize{"topk_blocks"};
    auto Sb = SymbolicSize{"blocks_stride"};
    auto Ss = SymbolicSize{"sched_bytes"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, K}).with_strides({Sb, 1}).with_dtype<int32_t>().with_device(device_).verify(blocks);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(seq_lens);
    TensorMatcher({B, -1}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device_).verify(page_table);
    TensorMatcher({B, Ss}).with_strides({Ss, 1}).with_dtype<uint8_t>().with_device(device_).verify(schedule);

    const auto rows = static_cast<uint32_t>(B.unwrap());
    const auto topk_blocks = static_cast<uint32_t>(K.unwrap());
    RuntimeCheck(std::has_single_bit(page_size) && page_size >= kBlockTokens, "page_size must be a power of two >= 8");
    RuntimeCheck(
        Ss.unwrap() == static_cast<int64_t>(1u + topk_blocks) * 4,
        "schedule row bytes must equal (1 + topk_blocks) * 4");
    RuntimeCheck(reinterpret_cast<uintptr_t>(schedule.data_ptr()) % 4 == 0, "schedule must be 4B aligned");
    if (rows == 0) {
      return;
    }

    const auto params = ScheduleBuildParams{
        .blocks = static_cast<const int32_t*>(blocks.data_ptr()),
        .seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
        .page_table = static_cast<const int32_t*>(page_table.data_ptr()),
        .schedule = static_cast<int32_t*>(schedule.data_ptr()),
        .blocks_stride = Sb.unwrap(),
        .page_table_stride = page_table.stride(0),
        .schedule_stride = static_cast<int64_t>(1u + topk_blocks),
        .topk_blocks = topk_blocks,
        .page_bits = static_cast<uint32_t>(std::countr_zero(page_size / kBlockTokens)),
    };
    LaunchKernel(rows, kSchedBlockSize, device_.unwrap())
        .config({.use_pdl = kUsePDL})
        .launch(build_schedule_kernel<kUsePDL>, params);
  }

  template <uint32_t kNumHeads>
  static void sparse_logits(
      const tvm::ffi::TensorView q_fp4,
      const tvm::ffi::TensorView q_sf,
      const tvm::ffi::TensorView k_cache,
      const tvm::ffi::TensorView weights,
      const tvm::ffi::TensorView schedule,
      const tvm::ffi::TensorView logits,
      const uint32_t topk_blocks) {
    using namespace host;
    auto B = SymbolicSize{"num_rows"};
    auto P = SymbolicSize{"num_pages"};
    auto PS = SymbolicSize{"page_size"};
    auto L = SymbolicSize{"logits_cols"};
    auto Sl = SymbolicSize{"logits_stride"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, 1, static_cast<int64_t>(kNumHeads), static_cast<int64_t>(kKeyBytes)})
        .with_strides({-1, -1, static_cast<int64_t>(kKeyBytes), 1})
        .with_dtype<int8_t>()
        .with_device(device_)
        .verify(q_fp4);
    TensorMatcher({B, 1, static_cast<int64_t>(kNumHeads)})
        .with_strides({-1, -1, 1})
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(q_sf);
    TensorMatcher({P, PS, 1, 68})
        .with_strides({-1, 68, 68, 1})
        .with_dtype<uint8_t>()
        .with_device(device_)
        .verify(k_cache);
    TensorMatcher({B, static_cast<int64_t>(kNumHeads)})
        .with_strides({-1, 1})
        .with_dtype<bf16_t>()
        .with_device(device_)
        .verify(weights);
    TensorMatcher({-1, -1}).with_strides({-1, 1}).with_dtype<uint8_t>().with_device(device_).verify(schedule);
    TensorMatcher({B, L}).with_strides({Sl, 1}).with_dtype<bf16_t>().with_device(device_).verify(logits);

    const auto rows = static_cast<uint32_t>(B.unwrap());
    const auto page_size = static_cast<uint32_t>(PS.unwrap());
    RuntimeCheck(std::has_single_bit(page_size) && page_size >= kBlockTokens, "page_size must be a power of two >= 8");
    RuntimeCheck(L.unwrap() == static_cast<int64_t>(topk_blocks) * kBlockTokens, "logits width mismatch");
    RuntimeCheck(schedule.size(0) >= static_cast<int64_t>(rows), "schedule has fewer rows than queries");
    RuntimeCheck(
        schedule.size(1) >= static_cast<int64_t>(1u + topk_blocks) * 4 && schedule.stride(0) % 4 == 0,
        "invalid schedule row width");
    RuntimeCheck(
        reinterpret_cast<uintptr_t>(q_fp4.data_ptr()) % 4 == 0 && q_fp4.stride(0) % 4 == 0,
        "q_fp4 rows must be 4B aligned");
    RuntimeCheck(
        reinterpret_cast<uintptr_t>(k_cache.data_ptr()) % 16 == 0 && k_cache.stride(0) % 16 == 0,
        "k_cache pages must be 16B aligned");
    RuntimeCheck(reinterpret_cast<uintptr_t>(schedule.data_ptr()) % 4 == 0, "schedule must be 4B aligned");
    if (rows == 0 || topk_blocks == 0) {
      return;
    }

    const auto dev = device_.unwrap();
    const uint32_t num_sms = static_cast<uint32_t>(runtime::get_sm_count(dev.device_id));
    const uint32_t target_warps = num_sms * 8u;
    const uint32_t max_pairs = (topk_blocks + 1u) >> 1;
    const uint32_t max_split = std::max(1u, max_pairs / 8u);
    const uint32_t split_b = rows >= target_warps ? 1u : std::min(max_split, (target_warps + rows - 1u) / rows);
    const uint32_t total_warps = rows * split_b;
    const uint32_t num_ctas = std::min((total_warps + kWarpsPerCTA - 1u) / kWarpsPerCTA, num_sms * 8u);

    const auto params = SparseLogitsParams{
        .q_fp4 = static_cast<const uint8_t*>(q_fp4.data_ptr()),
        .q_sf = static_cast<const uint32_t*>(q_sf.data_ptr()),
        .k_cache = static_cast<const uint8_t*>(k_cache.data_ptr()),
        .weights = static_cast<const __nv_bfloat16*>(weights.data_ptr()),
        .schedule = static_cast<const int32_t*>(schedule.data_ptr()),
        .logits = static_cast<__nv_bfloat16*>(logits.data_ptr()),
        .q_row_stride = q_fp4.stride(0),
        .q_sf_row_stride = q_sf.stride(0),
        .k_page_stride = k_cache.stride(0),
        .w_row_stride = weights.stride(0),
        .sched_row_stride = schedule.stride(0) / 4,
        .logits_row_stride = Sl.unwrap(),
        .num_rows = rows,
        .topk_blocks = topk_blocks,
        .page_size = page_size,
        .page_bits = static_cast<uint32_t>(std::countr_zero(page_size / kBlockTokens)),
        .split_b = split_b,
    };
    LaunchKernel(num_ctas, kThreadsPerCTA, dev)
        .config({.use_pdl = kUsePDL})
        .launch(fp4_paged_sparse_mqa_logits_kernel<kUsePDL, kNumHeads>, params);
  }
};

}  // namespace sglang::fp4_sparse_mqa_sm120
