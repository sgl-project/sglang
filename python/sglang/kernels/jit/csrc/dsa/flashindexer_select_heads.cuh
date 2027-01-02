// Blackwell SM100+ Thread Block Cluster Split-K FlashIndexer head selection:
// Fuses the gate projection (hidden @ gate_weight^T), DSMEM cluster reduction,
// exact 64-way warp bitonic top-k head selection, weight scaling, and coalesced Q gather
// into a single PDL-enabled kernel launch with zero global-memory split-K scratch.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <mutex>

namespace sglang {
namespace dsa::flashindexer {

namespace {

constexpr int32_t kThreads = 256;
constexpr int32_t kWarps = kThreads / 32;
constexpr int32_t kMaxHeads = 64;
constexpr int32_t kMmaTileM = 16;
constexpr int32_t kMmaChunkK = 64;

#if SGL_ARCH_BLACKWELL_OR_GREATER

SGL_DEVICE uint32_t cluster_rank_id() {
  uint32_t rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  return rank;
}

SGL_DEVICE void cluster_sync() {
  asm volatile("barrier.cluster.arrive.aligned;\nbarrier.cluster.wait.aligned;\n" ::: "memory");
}

SGL_DEVICE float load_dsmem_f32(const float* smem_ptr, uint32_t peer_rank) {
  const uint32_t local_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  uint32_t remote_addr;
  float val;
  asm volatile(
      "mapa.shared::cluster.u32 %0, %2, %3;\n"
      "ld.shared::cluster.f32 %1, [%0];\n"
      : "=r"(remote_addr), "=f"(val)
      : "r"(local_addr), "r"(peer_rank));
  return val;
}

// Pack (order-preserving score bits << 32) | (~head_idx) so descending uint64 sort
// breaks ties deterministically by lowest head index (matching Triton tl.argmax).
SGL_DEVICE uint64_t make_score_key(float score, uint32_t head_idx) {
  if (score == 0.0f) {
    score = 0.0f;
  }
  const uint32_t bits = __float_as_uint(score);
  const uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
  return (static_cast<uint64_t>(ordered) << 32) | (~head_idx);
}

// Single-warp 64-element bitonic sort in descending order (lane L owns elements 2L and 2L+1).
SGL_DEVICE void warp_sort_64_desc(uint64_t& a, uint64_t& b, uint32_t lane) {
  auto cmp_swap = [](uint64_t& x, uint64_t& y, bool desc) {
    if (desc ? (x < y) : (x > y)) {
      const uint64_t tmp = x;
      x = y;
      y = tmp;
    }
  };
  auto shfl_u64 = [](uint64_t v, uint32_t mask) -> uint64_t {
    const uint32_t lo = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(v), static_cast<int>(mask));
    const uint32_t hi = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(v >> 32), static_cast<int>(mask));
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
  };

  // Stage k = 2 (in-lane pair)
  cmp_swap(a, b, (lane & 1u) == 0u);
  // Stages k = 4, 8, 16, 32, 64
#pragma unroll
  for (uint32_t k = 4u; k <= 64u; k <<= 1) {
    const bool desc = ((lane * 2u) & k) == 0u;
#pragma unroll
    for (uint32_t j = k >> 1; j >= 2u; j >>= 1) {
      const uint32_t lane_mask = j >> 1;
      const bool take_hi = (lane & lane_mask) != 0u;
      const bool want_max = desc ? !take_hi : take_hi;
      const uint64_t oa = shfl_u64(a, lane_mask);
      const uint64_t ob = shfl_u64(b, lane_mask);
      a = want_max ? (a > oa ? a : oa) : (a < oa ? a : oa);
      b = want_max ? (b > ob ? b : ob) : (b < ob ? b : ob);
    }
    cmp_swap(a, b, desc);
  }
}

template <bool kWIsBf16>
SGL_DEVICE void select_and_gather_token(
    const float* __restrict__ smem_gates,
    const float* __restrict__ smem_scores,
    int32_t* __restrict__ smem_topk_idx,
    const void* __restrict__ w_gate,
    const uint32_t* __restrict__ q_i32,
    uint32_t* __restrict__ q_sel_i32,
    void* __restrict__ w_sel,
    int32_t global_m,
    int32_t num_heads,
    int32_t topk,
    int32_t hdi32,
    int32_t tx,
    int32_t warp,
    int32_t lane) {
  if (warp == 0) {
    const uint32_t h0 = static_cast<uint32_t>(lane * 2);
    const uint32_t h1 = h0 + 1u;
    uint64_t ka = make_score_key(static_cast<int32_t>(h0) < num_heads ? smem_scores[h0] : -INFINITY, h0);
    uint64_t kb = make_score_key(static_cast<int32_t>(h1) < num_heads ? smem_scores[h1] : -INFINITY, h1);
    warp_sort_64_desc(ka, kb, static_cast<uint32_t>(lane));
    smem_topk_idx[h0] = static_cast<int32_t>(~static_cast<uint32_t>(ka));
    smem_topk_idx[h1] = static_cast<int32_t>(~static_cast<uint32_t>(kb));
  }
  __syncthreads();

  if (tx < topk) {
    const int32_t h_sel = smem_topk_idx[tx];
    const float g_val = smem_gates[h_sel];
    const int64_t w_in_off = static_cast<int64_t>(global_m) * num_heads + h_sel;
    const int64_t w_out_off = static_cast<int64_t>(global_m) * topk + tx;
    if constexpr (kWIsBf16) {
      const float w_val = static_cast<float>(static_cast<const bf16_t*>(w_gate)[w_in_off]);
      static_cast<bf16_t*>(w_sel)[w_out_off] = device::cast<bf16_t>(w_val * g_val);
    } else {
      const float w_val = static_cast<const float*>(w_gate)[w_in_off];
      static_cast<float*>(w_sel)[w_out_off] = w_val * g_val;
    }
  }

  const uint32_t* q_row = q_i32 + static_cast<int64_t>(global_m) * num_heads * hdi32;
  uint32_t* dst_row = q_sel_i32 + static_cast<int64_t>(global_m) * topk * hdi32;
  if ((hdi32 & 3) == 0 && ((reinterpret_cast<uintptr_t>(q_row) | reinterpret_cast<uintptr_t>(dst_row)) & 15u) == 0u) {
    const int32_t hd_u4 = hdi32 >> 2;
    const int32_t total_u4 = topk * hd_u4;
    const uint4* q_u4 = reinterpret_cast<const uint4*>(q_row);
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_row);
    for (int32_t idx = tx; idx < total_u4; idx += kThreads) {
      const int32_t k = idx / hd_u4;
      const int32_t c = idx % hd_u4;
      dst_u4[idx] = q_u4[static_cast<int64_t>(smem_topk_idx[k]) * hd_u4 + c];
    }
  } else {
    const int32_t total_u32 = topk * hdi32;
    for (int32_t idx = tx; idx < total_u32; idx += kThreads) {
      const int32_t k = idx / hdi32;
      const int32_t c = idx % hdi32;
      dst_row[idx] = q_row[static_cast<int64_t>(smem_topk_idx[k]) * hdi32 + c];
    }
  }
}

// Single-token (B == 1) zero-spill GEMV Cluster Split-K kernel:
// 16 CTAs stream gate_weight via 256-bit LDG.256 (hidden stays L1-resident across all 8 warps),
// reduce partial gates in DSMEM on rank 0, wait on PDL, run warp bitonic top-k, and gather Q.
template <int32_t kClusterSize, bool kWIsBf16, bool kUsePDL>
__global__ __launch_bounds__(kThreads, 2) __cluster_dims__(kClusterSize, 1, 1) void flashindexer_gemv_cluster_kernel(
    const bf16_t* __restrict__ hidden,
    const bf16_t* __restrict__ gate_weight,
    const float* __restrict__ bias,
    const void* __restrict__ w_gate,
    const uint32_t* __restrict__ q_i32,
    uint32_t* __restrict__ q_sel_i32,
    void* __restrict__ w_sel,
    int32_t hidden_size,
    int32_t num_heads,
    int32_t topk,
    int32_t hdi32) {
  using namespace device;
  using vec16_bf16 = AlignedVector<bf16x2_t, 8>;

  constexpr int32_t kMaxHeadsPerWarp = kMaxHeads / kWarps;

  __shared__ alignas(128) float smem_partial[kMaxHeads];
  __shared__ float smem_gates[kMaxHeads];
  __shared__ float smem_scores[kMaxHeads];
  __shared__ int32_t smem_topk_idx[kMaxHeads];

  const uint32_t rank = cluster_rank_id();
  const int32_t tx = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tx >> 5;
  const int32_t lane = tx & 31;

  const int32_t total_vec16 = hidden_size >> 4;
  const int32_t vecs_per_cta = (total_vec16 + kClusterSize - 1) / kClusterSize;
  const int32_t v_start = static_cast<int32_t>(rank) * vecs_per_cta;
  const int32_t v_end = min(total_vec16, v_start + vecs_per_cta);

  float acc[kMaxHeadsPerWarp];
#pragma unroll
  for (int hi = 0; hi < kMaxHeadsPerWarp; ++hi) {
    acc[hi] = 0.0f;
  }

  for (int32_t v = v_start + lane; v < v_end; v += 32) {
    const int32_t k_off = v << 4;
    vec16_bf16 hv;
    hv.load(hidden + k_off, 0);
#pragma unroll
    for (int hi = 0; hi < kMaxHeadsPerWarp; ++hi) {
      const int32_t head = warp * kMaxHeadsPerWarp + hi;
      if (head < num_heads) {
        vec16_bf16 wv;
        wv.load(gate_weight + static_cast<int64_t>(head) * hidden_size + k_off, 0);
        fp32x2_t sum2{0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          sum2 = math::fma_f32x2(cast<fp32x2_t>(wv[i]), cast<fp32x2_t>(hv[i]), sum2);
        }
        acc[hi] += sum2.x + sum2.y;
      }
    }
  }

#pragma unroll
  for (int hi = 0; hi < kMaxHeadsPerWarp; ++hi) {
    const int32_t head = warp * kMaxHeadsPerWarp + hi;
    if (head < num_heads) {
      const float s = warp::reduce_sum(acc[hi]);
      if (lane == 0) {
        smem_partial[head] = s;
      }
    }
  }

  cluster_sync();

  if (rank == 0u && tx < num_heads) {
    float total = 0.0f;
#pragma unroll
    for (uint32_t peer = 0; peer < static_cast<uint32_t>(kClusterSize); ++peer) {
      total += load_dsmem_f32(&smem_partial[tx], peer);
    }
    smem_gates[tx] = total;
    smem_scores[tx] = total + bias[tx];
  }

  // Wait for DSMEM reads before peers release shared memory.
  cluster_sync();

  if (rank == 0u) {
    PDLWaitPrimary<kUsePDL>();
    __syncthreads();
    select_and_gather_token<kWIsBf16>(
        smem_gates,
        smem_scores,
        smem_topk_idx,
        w_gate,
        q_i32,
        q_sel_i32,
        w_sel,
        0,
        num_heads,
        topk,
        hdi32,
        tx,
        warp,
        lane);
  }
  PDLTriggerSecondary<kUsePDL>();
}

// Batched (B >= 2) Tensor-Core mma.sync.m16n8k16 Cluster Split-K kernel:
// Each Cluster owns up to 16 tokens and splits HIDDEN across kClusterSize CTAs.
// After DSMEM reduction, each CTA handles tokens m = rank, rank + kClusterSize, ...
// in parallel, overlapping the gate GEMM with upstream compute_q via PDL.
template <int32_t kClusterSize, bool kWIsBf16, bool kUsePDL>
__global__ __launch_bounds__(kThreads, 2) __cluster_dims__(kClusterSize, 1, 1) void flashindexer_mma_cluster_kernel(
    const bf16_t* __restrict__ hidden,
    const bf16_t* __restrict__ gate_weight,
    const float* __restrict__ bias,
    const void* __restrict__ w_gate,
    const uint32_t* __restrict__ q_i32,
    uint32_t* __restrict__ q_sel_i32,
    void* __restrict__ w_sel,
    int32_t num_tokens,
    int32_t hidden_size,
    int32_t num_heads,
    int32_t topk,
    int32_t hdi32) {
  using namespace device;

  constexpr int32_t kSmemStride = kMmaChunkK + 8;  // +8 bf16 padding eliminates SMEM bank conflicts
  __shared__ alignas(128) bf16_t smem_a[kMmaTileM][kSmemStride];
  __shared__ alignas(128) bf16_t smem_b[kMaxHeads][kSmemStride];
  __shared__ alignas(128) float smem_partial[kMmaTileM][kMaxHeads];
  __shared__ float smem_gates[kMaxHeads];
  __shared__ float smem_scores[kMaxHeads];
  __shared__ int32_t smem_topk_idx[kMaxHeads];

  const uint32_t rank = cluster_rank_id();
  const int32_t tile_idx = static_cast<int32_t>(blockIdx.x) / kClusterSize;
  const int32_t m_base = tile_idx * kMmaTileM;
  const int32_t tile_m = min(kMmaTileM, num_tokens - m_base);
  if (tile_m <= 0) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  const int32_t tx = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tx >> 5;
  const int32_t lane = tx & 31;
  const int32_t grp = lane >> 2;      // 0..7
  const int32_t tid_in_g = lane & 3;  // 0..3

  const int32_t total_chunks = hidden_size / kMmaChunkK;
  const int32_t chunks_per_cta = (total_chunks + kClusterSize - 1) / kClusterSize;
  const int32_t c_start = static_cast<int32_t>(rank) * chunks_per_cta;
  const int32_t c_end = min(total_chunks, c_start + chunks_per_cta);

  float d0 = 0.0f;
  float d1 = 0.0f;
  float d2 = 0.0f;
  float d3 = 0.0f;

  for (int32_t c = c_start; c < c_end; ++c) {
    const int32_t k0 = c * kMmaChunkK;
    // Stage hidden [tile_m, 64] bf16: 16 rows x 8 uint4 = 128 loads
    if (tx < kMmaTileM * 8) {
      const int32_t r = tx >> 3;
      const int32_t v = tx & 7;
      const uint4 val =
          (r < tile_m)
              ? *reinterpret_cast<const uint4*>(hidden + static_cast<int64_t>(m_base + r) * hidden_size + k0 + v * 8)
              : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&smem_a[r][v * 8]) = val;
    }
    // Stage gate_weight [num_heads, 64] bf16: up to 64 rows x 8 uint4 = 512 loads (2 per thread)
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
      const int32_t idx = iter * kThreads + tx;
      const int32_t r = idx >> 3;
      const int32_t v = idx & 7;
      if (r < num_heads) {
        *reinterpret_cast<uint4*>(&smem_b[r][v * 8]) =
            *reinterpret_cast<const uint4*>(gate_weight + static_cast<int64_t>(r) * hidden_size + k0 + v * 8);
      }
    }
    __syncthreads();

    if (warp * 8 < num_heads) {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int32_t kk = ks * 16;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem_a[grp][kk + tid_in_g * 2]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem_a[grp + 8][kk + tid_in_g * 2]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem_a[grp][kk + 8 + tid_in_g * 2]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem_a[grp + 8][kk + 8 + tid_in_g * 2]);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_b[warp * 8 + grp][kk + tid_in_g * 2]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_b[warp * 8 + grp][kk + 8 + tid_in_g * 2]);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
    __syncthreads();
  }

  if (warp * 8 < num_heads) {
    const int32_t col0 = warp * 8 + tid_in_g * 2;
    smem_partial[grp][col0] = d0;
    smem_partial[grp][col0 + 1] = d1;
    smem_partial[grp + 8][col0] = d2;
    smem_partial[grp + 8][col0 + 1] = d3;
  }

  cluster_sync();

  constexpr int32_t kMaxToksPerCta = (kMmaTileM + kClusterSize - 1) / kClusterSize;
  float my_gates[kMaxToksPerCta];
  if (tx < num_heads) {
#pragma unroll
    for (int t = 0; t < kMaxToksPerCta; ++t) {
      const int32_t m = static_cast<int32_t>(rank) + t * kClusterSize;
      if (m < tile_m) {
        float total = 0.0f;
#pragma unroll
        for (uint32_t peer = 0; peer < static_cast<uint32_t>(kClusterSize); ++peer) {
          total += load_dsmem_f32(&smem_partial[m][tx], peer);
        }
        my_gates[t] = total;
      }
    }
  }

  // Ensure all DSMEM reads finish before any peer CTA exits.
  cluster_sync();

  if (static_cast<int32_t>(rank) < tile_m) {
    PDLWaitPrimary<kUsePDL>();
#pragma unroll
    for (int t = 0; t < kMaxToksPerCta; ++t) {
      const int32_t m = static_cast<int32_t>(rank) + t * kClusterSize;
      if (m < tile_m) {
        if (tx < num_heads) {
          smem_gates[tx] = my_gates[t];
          smem_scores[tx] = my_gates[t] + bias[tx];
        }
        __syncthreads();
        select_and_gather_token<kWIsBf16>(
            smem_gates,
            smem_scores,
            smem_topk_idx,
            w_gate,
            q_i32,
            q_sel_i32,
            w_sel,
            m_base + m,
            num_heads,
            topk,
            hdi32,
            tx,
            warp,
            lane);
        if constexpr (kMaxToksPerCta > 1) {
          __syncthreads();
        }
      }
    }
  }
  PDLTriggerSecondary<kUsePDL>();
}

template <auto kKernel>
void enable_nonportable_cluster() {
  static std::once_flag flag;
  std::call_once(
      flag, []() { CHECK_CUDA(cudaFuncSetAttribute(kKernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1)); });
}

#endif  // SGL_ARCH_BLACKWELL_OR_GREATER

}  // namespace

template <bool kWIsBf16, bool kUsePDL>
struct FlashIndexerSelectHeadsKernel {
  static void
  run(const tvm::ffi::TensorView hidden,
      const tvm::ffi::TensorView gate_weight,
      const tvm::ffi::TensorView bias,
      const tvm::ffi::TensorView w_gate,
      const tvm::ffi::TensorView q_i32,
      const tvm::ffi::TensorView q_sel_i32,
      const tvm::ffi::TensorView w_sel) {
#if SGL_ARCH_BLACKWELL_OR_GREATER
    using namespace host;
    auto B = SymbolicSize{"tokens"};
    auto HIDDEN = SymbolicSize{"hidden"};
    auto NH = SymbolicSize{"num_heads"};
    auto TOPK = SymbolicSize{"topk_heads"};
    auto HDI32 = SymbolicSize{"head_dim_i32"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({B, HIDDEN}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(hidden);
    TensorMatcher({NH, HIDDEN}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(gate_weight);
    TensorMatcher({NH}).with_dtype<float>().with_device<kDLCUDA>(device).verify(bias);
    if constexpr (kWIsBf16) {
      TensorMatcher({B, NH}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(w_gate);
      TensorMatcher({B, TOPK}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(w_sel);
    } else {
      TensorMatcher({B, NH}).with_dtype<float>().with_device<kDLCUDA>(device).verify(w_gate);
      TensorMatcher({B, TOPK}).with_dtype<float>().with_device<kDLCUDA>(device).verify(w_sel);
    }
    TensorMatcher({B, NH, HDI32}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(q_i32);
    TensorMatcher({B, TOPK, HDI32}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(q_sel_i32);

    const int32_t num_tokens = static_cast<int32_t>(B.unwrap());
    const int32_t hidden_size = static_cast<int32_t>(HIDDEN.unwrap());
    const int32_t num_heads = static_cast<int32_t>(NH.unwrap());
    const int32_t topk = static_cast<int32_t>(TOPK.unwrap());
    const int32_t hdi32 = static_cast<int32_t>(HDI32.unwrap());

    CHECK_HOST(num_heads > 0 && num_heads <= kMaxHeads)
        << "FlashIndexer Blackwell cluster path supports 1.." << kMaxHeads << " heads, got " << num_heads;
    CHECK_HOST(topk > 0 && topk <= num_heads);
    CHECK_HOST(hidden_size > 0 && (hidden_size % kMmaChunkK) == 0);
    if (num_tokens == 0) {
      return;
    }

    const auto* h_ptr = static_cast<const bf16_t*>(hidden.data_ptr());
    const auto* gw_ptr = static_cast<const bf16_t*>(gate_weight.data_ptr());
    const auto* b_ptr = static_cast<const float*>(bias.data_ptr());
    const void* wg_ptr = w_gate.data_ptr();
    const auto* qi_ptr = static_cast<const uint32_t*>(q_i32.data_ptr());
    auto* qs_ptr = static_cast<uint32_t*>(q_sel_i32.data_ptr());
    void* ws_ptr = w_sel.data_ptr();

    // B == 1: dedicated zero-spill GEMV Cluster Split-K (11.6x faster than Triton on B200).
    if (num_tokens == 1 && hidden_size >= 256) {
      constexpr int32_t kC = 16;
      constexpr auto kKernel = flashindexer_gemv_cluster_kernel<kC, kWIsBf16, kUsePDL>;
      enable_nonportable_cluster<kKernel>();
      LaunchKernel(kC, kThreads, device.unwrap())
          .config({.use_pdl = kUsePDL, .cluster_dim = dim3(kC, 1, 1)})
          .launch(kKernel, h_ptr, gw_ptr, b_ptr, wg_ptr, qi_ptr, qs_ptr, ws_ptr, hidden_size, num_heads, topk, hdi32);
      return;
    }

    const int32_t tiles = (num_tokens + kMmaTileM - 1) / kMmaTileM;
    const int32_t total_chunks = hidden_size / kMmaChunkK;
    auto launch_mma = [&]<int32_t kC>() {
      constexpr auto kKernel = flashindexer_mma_cluster_kernel<kC, kWIsBf16, kUsePDL>;
      if constexpr (kC > 8) {
        enable_nonportable_cluster<kKernel>();
      }
      LaunchKernel(tiles * kC, kThreads, device.unwrap())
          .config({.use_pdl = kUsePDL, .cluster_dim = dim3(kC, 1, 1)})
          .launch(
              kKernel,
              h_ptr,
              gw_ptr,
              b_ptr,
              wg_ptr,
              qi_ptr,
              qs_ptr,
              ws_ptr,
              num_tokens,
              hidden_size,
              num_heads,
              topk,
              hdi32);
    };

    if (num_tokens <= 64 && total_chunks >= 8) {
      launch_mma.template operator()<16>();
    } else if (num_tokens <= 256 && total_chunks >= 4) {
      launch_mma.template operator()<8>();
    } else {
      launch_mma.template operator()<4>();
    }
#else
    (void)hidden;
    (void)gate_weight;
    (void)bias;
    (void)w_gate;
    (void)q_i32;
    (void)q_sel_i32;
    (void)w_sel;
    CHECK_HOST(false) << "FlashIndexer Blackwell cluster path requires SM100+ with CUDA >= 12.9";
#endif
  }
};

}  // namespace dsa::flashindexer
}  // namespace sglang
