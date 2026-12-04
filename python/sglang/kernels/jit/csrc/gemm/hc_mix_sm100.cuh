// SM100/SM103 (Blackwell) tcgen05 + TMA + TMEM + PDL fused HyperConnection kernels.
//
// Two tcgen05 GEMM kernels form a zero-HBM-materialization, zero-spill,
// PDL-overlapped chain covering BOTH decode and 16k prefill:
//   1. hc_down_silu_sm100:
//        X[M, K] @ W_down_inject[384, K]^T -> lowrank[M, R] (silu(x / HC))
//                                           + inject_logits[M, HC] (fp32)
//      - Decode / mid-M (M <= 4096): parallel Split-K (1 N-tile/CTA, 2 CTAs/SM)
//        + fast PDL-chained parallel reduction+SiLU kernel (1 CTA/token row).
//      - Large prefill (M > 4096): SPLIT_K=1 with all 3 N-tiles in one CTA
//        (BM=64 or BM=128) so X[M, 10240] is read once from HBM.
//   2. hc_up_gate_mix_sm100 (persistent grid, TMA W/T/X, double-buffered):
//        T[M, R] @ W_up_interleaved[HC*H, R]^T -> sigmoid(bf16(acc)) * X[M, HC, H]
//                                              -> mean over HC -> out[M, H]
//      - Decode / small-M (M <= 192 or H % 64 != 0): W_up pinned in SMEM,
//        ordered (n_tile outer, m_tile inner), 2-stage TMA T + TMA 3D X.
//      - Mid-M / prefill (M > 192, H % 64 == 0): transposed 128x256 tcgen05.mma
//        with T pinned in SMEM, 2-stage W ring, dedicated TMA-X warp (4x
//        SWIZZLE_128B TMA 3D), and 8 bank-conflict-free epilogue warps.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>
#include <sgl_kernel/ptx/tcgen05.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstddef>
#include <cstdint>

namespace sglang {

namespace hc_sm100 {

using tcgen05 = device::ptx::TCGen05<1>;

inline constexpr std::size_t kMaxDynamicSmemBytes = 227 * 1024;

// Single-instruction hardware MUFU.TANH fast sigmoid: 0.5 * tanh(0.5 * x) + 0.5.
// Max error vs 1/(1+exp(-x)) is < 1e-6 (well below bf16 ULP ~ 4e-3).
SGL_DEVICE float fast_sigmoid(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * 0.5f));
  return __fmaf_rn(0.5f, t, 0.5f);
}

// ============================================================================
// Kernel 1A: hc_down_silu_prefill_sm100 (SPLIT_K = 1, 3 N-tiles in 1 CTA)
// ============================================================================

template <uint32_t kNumNTiles, uint32_t kCtaM, uint32_t kStages>
struct HcDownPrefillSmem {
  static constexpr uint32_t kTileN = 128;
  static constexpr uint32_t kTileK = 64;
  alignas(128) bf16_t w[kStages][kNumNTiles][kTileN * kTileK];
  alignas(128) bf16_t x[kStages][kCtaM * kTileK];
  uint64_t bar_w_full[kStages];
  uint64_t bar_x_full[kStages];
  uint64_t bar_stage_empty[kStages];
  uint64_t bar_mma_done;
  uint32_t tmem_base;
};

template <uint32_t kNumNTiles, uint32_t kCtaM, bool kUsePDL>
__global__ __launch_bounds__(192, 1) void hc_down_silu_prefill_sm100_kernel(
    const __grid_constant__ CUtensorMap tmap_w,
    const __grid_constant__ CUtensorMap tmap_x,
    bf16_t* __restrict__ lowrank_out,
    float* __restrict__ inject_out,
    uint32_t M,
    uint32_t k_tiles_total,
    uint32_t lowrank,
    uint32_t hc_count,
    float inv_hc) {
  using namespace device;
  constexpr uint32_t kStages = 3;
  constexpr uint32_t kTileN = 128;
  constexpr uint32_t kTileK = 64;
  constexpr uint32_t kWBytes = kNumNTiles * kTileN * kTileK * sizeof(bf16_t);
  constexpr uint32_t kXBytes = kCtaM * kTileK * sizeof(bf16_t);
  constexpr uint32_t kTmemCols = (kNumNTiles * kCtaM <= 256) ? 256u : 512u;
  static_assert(kNumNTiles * kCtaM <= kTmemCols);
  static_assert(sizeof(HcDownPrefillSmem<kNumNTiles, kCtaM, kStages>) <= kMaxDynamicSmemBytes);

  extern __shared__ __align__(128) uint8_t raw_smem[];
  auto& smem = *reinterpret_cast<HcDownPrefillSmem<kNumNTiles, kCtaM, kStages>*>(raw_smem);

  const uint32_t tx = threadIdx.x;
  const uint32_t warp_id = tx / kWarpThreads;
  const uint32_t lane_id = get_lane_id();

  const uint32_t m_tile = blockIdx.x;
  const uint32_t m0 = m_tile * kCtaM;

  if (warp_id == 0) {
    if (lane_id == 0) {
#pragma unroll
      for (uint32_t s = 0; s < kStages; ++s) {
        ptx::mbar_init(&smem.bar_w_full[s], 1);
        ptx::mbar_init(&smem.bar_x_full[s], 1);
        ptx::mbar_init(&smem.bar_stage_empty[s], 1);
      }
      ptx::mbar_init(&smem.bar_mma_done, 1);
      ptx::fence_barrier_init();
    }
    tcgen05::alloc(&smem.tmem_base, kTmemCols);
    tcgen05::relinquish_alloc_permit();
    tcgen05::fence_before_thread_sync();
  }
  __syncthreads();

  const uint32_t tmem_base = smem.tmem_base;

  if (warp_id == 4) {
    if (warp::elect_one_lane()) {
      ptx::prefetch_tensormap(&tmap_w);
      ptx::prefetch_tensormap(&tmap_x);

      // Preload static W stage 0 before waiting on upstream via PDL.
      ptx::mbar_arrive_expect_tx(&smem.bar_w_full[0], kWBytes);
#pragma unroll
      for (uint32_t nt = 0; nt < kNumNTiles; ++nt) {
        ptx::cp_async_bulk_tensor_2d(
            ptx::to_shared(smem.w[0][nt]), &tmap_w, 0, static_cast<int32_t>(nt * kTileN), &smem.bar_w_full[0]);
      }

      PDLWaitPrimary<kUsePDL>();

      ptx::mbar_arrive_expect_tx(&smem.bar_x_full[0], kXBytes);
      ptx::cp_async_bulk_tensor_2d(
          ptx::to_shared(smem.x[0]), &tmap_x, 0, static_cast<int32_t>(m0), &smem.bar_x_full[0]);

#pragma unroll 1
      for (uint32_t step = 1; step < k_tiles_total; ++step) {
        const uint32_t s = step % kStages;
        const uint32_t ph = (step / kStages) & 1u;
        if (step >= kStages) {
          ptx::mbar_wait_parity(&smem.bar_stage_empty[s], ph ^ 1u);
        }
        const int32_t k_elem = static_cast<int32_t>(step * kTileK);
        ptx::mbar_arrive_expect_tx(&smem.bar_w_full[s], kWBytes);
#pragma unroll
        for (uint32_t nt = 0; nt < kNumNTiles; ++nt) {
          ptx::cp_async_bulk_tensor_2d(
              ptx::to_shared(smem.w[s][nt]), &tmap_w, k_elem, static_cast<int32_t>(nt * kTileN), &smem.bar_w_full[s]);
        }
        ptx::mbar_arrive_expect_tx(&smem.bar_x_full[s], kXBytes);
        ptx::cp_async_bulk_tensor_2d(
            ptx::to_shared(smem.x[s]), &tmap_x, k_elem, static_cast<int32_t>(m0), &smem.bar_x_full[s]);
      }
    }
  } else if (warp_id == 5) {
    if (warp::elect_one_lane()) {
      tcgen05::fence_after_thread_sync();
      const auto idesc = tcgen05::make_instr_desc_bf16<kTileN, kCtaM>();

#pragma unroll 1
      for (uint32_t step = 0; step < k_tiles_total; ++step) {
        const uint32_t s = step % kStages;
        const uint32_t ph = (step / kStages) & 1u;
        ptx::mbar_wait_parity(&smem.bar_w_full[s], ph);
        ptx::mbar_wait_parity(&smem.bar_x_full[s], ph);
        const auto x_desc = tcgen05::make_desc_kmajor_sw128(smem.x[s]);
#pragma unroll
        for (uint32_t nt = 0; nt < kNumNTiles; ++nt) {
          const auto w_desc = tcgen05::make_desc_kmajor_sw128(smem.w[s][nt]);
          const uint32_t taddr = tmem_base + nt * kCtaM;
#pragma unroll
          for (uint32_t ks = 0; ks < 4; ++ks) {
            const uint32_t accum = (step > 0 || ks > 0) ? 1u : 0u;
            tcgen05::mma_f16_ss(
                taddr,
                w_desc.advance_bytes(ks * 32u).bits,
                x_desc.advance_bytes(ks * 32u).bits,
                idesc.bits,
                accum);
          }
        }
        tcgen05::commit(&smem.bar_stage_empty[s]);
      }
      tcgen05::commit(&smem.bar_mma_done);
    }
  } else {
    // Register-only epilogue: fully unrolled 8-column TMEM loads (STACK:0).
    ptx::mbar_wait_parity(&smem.bar_mma_done, 0);
    tcgen05::fence_after_thread_sync();

    const uint32_t tmem_lane = (warp_id * kWarpThreads) << 16;
    const uint32_t local_n = warp_id * kWarpThreads + lane_id;
    const uint32_t valid_m = (m0 < M) ? ((M - m0 < kCtaM) ? (M - m0) : kCtaM) : 0u;
    const uint32_t total_out_cols = lowrank + (inject_out != nullptr ? hc_count : 0u);
    constexpr uint32_t kLdChunk = 8;
    constexpr uint32_t kNumChunks = kCtaM / kLdChunk;

#pragma unroll
    for (uint32_t nt = 0; nt < kNumNTiles; ++nt) {
      const uint32_t n_col = nt * kTileN + local_n;
      const bool is_lowrank = (n_col < lowrank);
      const bool is_inject = (!is_lowrank && inject_out != nullptr && n_col < total_out_cols);
      const uint32_t inj_c = n_col - lowrank;
      for (uint32_t ch = 0; ch < kNumChunks; ++ch) {
        const uint32_t m_off = ch * kLdChunk;
        float acc[kLdChunk];
        tcgen05::ld_32x32b<kLdChunk>(tmem_base + tmem_lane + nt * kCtaM + m_off, acc);
        tcgen05::wait_ld();
        if (m_off >= valid_m) continue;
        const uint32_t ch_valid = (valid_m - m_off < kLdChunk) ? (valid_m - m_off) : kLdChunk;
        if (is_lowrank) {
          bf16_t* dst = lowrank_out + static_cast<int64_t>(m0 + m_off) * lowrank + n_col;
          if (ch_valid == kLdChunk) {
#pragma unroll
            for (uint32_t i = 0; i < kLdChunk; ++i) {
              const float v = acc[i] * inv_hc;
              dst[static_cast<int64_t>(i) * lowrank] = __float2bfloat16(v * fast_sigmoid(v));
            }
          } else {
#pragma unroll
            for (uint32_t i = 0; i < kLdChunk; ++i) {
              if (i < ch_valid) {
                const float v = acc[i] * inv_hc;
                dst[static_cast<int64_t>(i) * lowrank] = __float2bfloat16(v * fast_sigmoid(v));
              }
            }
          }
        } else if (is_inject) {
          float* dst = inject_out + static_cast<int64_t>(m0 + m_off) * hc_count + inj_c;
#pragma unroll
          for (uint32_t i = 0; i < kLdChunk; ++i) {
            if (i < ch_valid) {
              dst[static_cast<int64_t>(i) * hc_count] = acc[i];
            }
          }
        }
      }
    }
    tcgen05::fence_before_thread_sync();
    PDLTriggerSecondary<kUsePDL>();
  }

  __syncthreads();
  if (warp_id == 0) {
    tcgen05::fence_after_thread_sync();
    tcgen05::dealloc(tmem_base, kTmemCols);
  }
}

// ============================================================================
// Kernel 1B: hc_down_splitk_decode_sm100 + parallel reduce+SiLU (M <= 4096)
// ============================================================================

template <uint32_t kCtaM, uint32_t kStages>
struct HcDownDecodeSmem {
  static constexpr uint32_t kTileN = 128;
  static constexpr uint32_t kTileK = 64;
  alignas(128) bf16_t w[kStages][kTileN * kTileK];  // 48 KiB
  alignas(128) bf16_t x[kStages][kCtaM * kTileK];   // 24 KiB -> 72 KiB (2 CTAs/SM)
  uint64_t bar_w_full[kStages];
  uint64_t bar_x_full[kStages];
  uint64_t bar_stage_empty[kStages];
  uint64_t bar_mma_done;
  uint32_t tmem_base;
};

template <uint32_t kCtaM, bool kUsePDL>
__global__ __launch_bounds__(192, 2) void hc_down_splitk_decode_sm100_kernel(
    const __grid_constant__ CUtensorMap tmap_w,
    const __grid_constant__ CUtensorMap tmap_x,
    float* __restrict__ partials,
    uint32_t M,
    uint32_t k_tiles_per_split,
    uint32_t total_out_cols,
    uint32_t partials_row_stride) {
  using namespace device;
  constexpr uint32_t kStages = 3;
  constexpr uint32_t kTileN = 128;
  constexpr uint32_t kTileK = 64;
  constexpr uint32_t kWBytes = kTileN * kTileK * sizeof(bf16_t);
  constexpr uint32_t kXBytes = kCtaM * kTileK * sizeof(bf16_t);
  constexpr uint32_t kTmemCols = kCtaM;  // 64
  static_assert(sizeof(HcDownDecodeSmem<kCtaM, kStages>) <= kMaxDynamicSmemBytes);

  extern __shared__ __align__(128) uint8_t raw_smem[];
  auto& smem = *reinterpret_cast<HcDownDecodeSmem<kCtaM, kStages>*>(raw_smem);

  const uint32_t tx = threadIdx.x;
  const uint32_t warp_id = tx / kWarpThreads;
  const uint32_t lane_id = get_lane_id();

  const uint32_t m_tile = blockIdx.x;
  const uint32_t n_tile = blockIdx.y;
  const uint32_t split_id = blockIdx.z;
  const uint32_t m0 = m_tile * kCtaM;
  const uint32_t n0 = n_tile * kTileN;
  const uint32_t k_tile_start = split_id * k_tiles_per_split;

  if (warp_id == 0) {
    if (lane_id == 0) {
#pragma unroll
      for (uint32_t s = 0; s < kStages; ++s) {
        ptx::mbar_init(&smem.bar_w_full[s], 1);
        ptx::mbar_init(&smem.bar_x_full[s], 1);
        ptx::mbar_init(&smem.bar_stage_empty[s], 1);
      }
      ptx::mbar_init(&smem.bar_mma_done, 1);
      ptx::fence_barrier_init();
    }
    tcgen05::alloc(&smem.tmem_base, kTmemCols);
    tcgen05::relinquish_alloc_permit();
    tcgen05::fence_before_thread_sync();
  }
  __syncthreads();

  const uint32_t tmem_base = smem.tmem_base;

  if (warp_id == 4) {
    if (warp::elect_one_lane()) {
      const int32_t k0 = static_cast<int32_t>(k_tile_start * kTileK);
      ptx::mbar_arrive_expect_tx(&smem.bar_w_full[0], kWBytes);
      ptx::cp_async_bulk_tensor_2d(
          ptx::to_shared(smem.w[0]), &tmap_w, k0, static_cast<int32_t>(n0), &smem.bar_w_full[0]);

      PDLWaitPrimary<kUsePDL>();

      ptx::mbar_arrive_expect_tx(&smem.bar_x_full[0], kXBytes);
      ptx::cp_async_bulk_tensor_2d(
          ptx::to_shared(smem.x[0]), &tmap_x, k0, static_cast<int32_t>(m0), &smem.bar_x_full[0]);

#pragma unroll 1
      for (uint32_t step = 1; step < k_tiles_per_split; ++step) {
        const uint32_t s = step % kStages;
        const uint32_t ph = (step / kStages) & 1u;
        if (step >= kStages) {
          ptx::mbar_wait_parity(&smem.bar_stage_empty[s], ph ^ 1u);
        }
        const int32_t k_elem = static_cast<int32_t>((k_tile_start + step) * kTileK);
        ptx::mbar_arrive_expect_tx(&smem.bar_w_full[s], kWBytes);
        ptx::cp_async_bulk_tensor_2d(
            ptx::to_shared(smem.w[s]), &tmap_w, k_elem, static_cast<int32_t>(n0), &smem.bar_w_full[s]);
        ptx::mbar_arrive_expect_tx(&smem.bar_x_full[s], kXBytes);
        ptx::cp_async_bulk_tensor_2d(
            ptx::to_shared(smem.x[s]), &tmap_x, k_elem, static_cast<int32_t>(m0), &smem.bar_x_full[s]);
      }
    }
  } else if (warp_id == 5) {
    if (warp::elect_one_lane()) {
      tcgen05::fence_after_thread_sync();
      const auto idesc = tcgen05::make_instr_desc_bf16<kTileN, kCtaM>();
#pragma unroll 1
      for (uint32_t step = 0; step < k_tiles_per_split; ++step) {
        const uint32_t s = step % kStages;
        const uint32_t ph = (step / kStages) & 1u;
        ptx::mbar_wait_parity(&smem.bar_w_full[s], ph);
        ptx::mbar_wait_parity(&smem.bar_x_full[s], ph);
        const auto w_desc = tcgen05::make_desc_kmajor_sw128(smem.w[s]);
        const auto x_desc = tcgen05::make_desc_kmajor_sw128(smem.x[s]);
#pragma unroll
        for (uint32_t ks = 0; ks < 4; ++ks) {
          const uint32_t accum = (step > 0 || ks > 0) ? 1u : 0u;
          tcgen05::mma_f16_ss(
              tmem_base,
              w_desc.advance_bytes(ks * 32u).bits,
              x_desc.advance_bytes(ks * 32u).bits,
              idesc.bits,
              accum);
        }
        tcgen05::commit(&smem.bar_stage_empty[s]);
      }
      tcgen05::commit(&smem.bar_mma_done);
    }
  } else {
    ptx::mbar_wait_parity(&smem.bar_mma_done, 0);
    tcgen05::fence_after_thread_sync();

    const uint32_t tmem_lane = (warp_id * kWarpThreads) << 16;
    const uint32_t n_col = n0 + warp_id * kWarpThreads + lane_id;
    const uint32_t valid_m = (m0 < M) ? ((M - m0 < kCtaM) ? (M - m0) : kCtaM) : 0u;
    constexpr uint32_t kLdChunk = 8;
    constexpr uint32_t kNumChunks = kCtaM / kLdChunk;
    const int64_t split_base = static_cast<int64_t>(split_id) * M * partials_row_stride;

    for (uint32_t ch = 0; ch < kNumChunks; ++ch) {
      const uint32_t m_off = ch * kLdChunk;
      float acc[kLdChunk];
      tcgen05::ld_32x32b<kLdChunk>(tmem_base + tmem_lane + m_off, acc);
      tcgen05::wait_ld();
      if (n_col < total_out_cols && m_off < valid_m) {
        const uint32_t ch_valid = (valid_m - m_off < kLdChunk) ? (valid_m - m_off) : kLdChunk;
        float* dst = partials + split_base + static_cast<int64_t>(m0 + m_off) * partials_row_stride + n_col;
        if (ch_valid == kLdChunk) {
#pragma unroll
          for (uint32_t i = 0; i < kLdChunk; ++i) {
            dst[static_cast<int64_t>(i) * partials_row_stride] = acc[i];
          }
        } else {
#pragma unroll
          for (uint32_t i = 0; i < kLdChunk; ++i) {
            if (i < ch_valid) {
              dst[static_cast<int64_t>(i) * partials_row_stride] = acc[i];
            }
          }
        }
      }
    }
    tcgen05::fence_before_thread_sync();
    PDLTriggerSecondary<kUsePDL>();
  }

  __syncthreads();
  if (warp_id == 0) {
    tcgen05::fence_after_thread_sync();
    tcgen05::dealloc(tmem_base, kTmemCols);
  }
}

template <bool kUsePDL>
__global__ __launch_bounds__(384) void hc_down_splitk_reduce_silu_kernel(
    const float* __restrict__ partials,
    bf16_t* __restrict__ lowrank_out,
    float* __restrict__ inject_out,
    uint32_t M,
    uint32_t split_k,
    uint32_t lowrank,
    uint32_t hc_count,
    uint32_t partials_row_stride,
    float inv_hc) {
  using namespace device;
  const uint32_t m = blockIdx.x;
  const uint32_t n_col = threadIdx.x;
  const uint32_t total_out_cols = lowrank + (inject_out != nullptr ? hc_count : 0u);
  if (m >= M || n_col >= total_out_cols) return;

  PDLWaitPrimary<kUsePDL>();

  const int64_t split_stride = static_cast<int64_t>(M) * partials_row_stride;
  const float* p = partials + static_cast<int64_t>(m) * partials_row_stride + n_col;
  float sum = 0.0f;
  for (uint32_t sk = 0; sk < split_k; ++sk) {
    sum += p[static_cast<int64_t>(sk) * split_stride];
  }

  if (n_col < lowrank) {
    const float v = sum * inv_hc;
    lowrank_out[static_cast<int64_t>(m) * lowrank + n_col] = __float2bfloat16(v * fast_sigmoid(v));
  } else {
    inject_out[static_cast<int64_t>(m) * hc_count + (n_col - lowrank)] = sum;
  }

  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// Kernel 2A: hc_up_gate_mix_sm100 (M <= 192 or H % 64 != 0)
//   - Persistent grid (up to max_ctas) ordered (n_tile outer, m_tile inner)
//   - W_up pinned in SMEM (reloaded only when n_tile transitions)
//   - 2-stage double-buffered TMA T + TMA 3D X + 2-stage TMEM + 2-stage out_tile
//   - Register-only ILP-4 epilogue (STACK:0) with hardware MUFU.TANH
// ============================================================================

template <uint32_t kCtaM, uint32_t kKChunks>
struct HcUpPersistentSmem {
  static constexpr uint32_t kTileN = 128;  // 32 hidden cols x 4 HC branches
  static constexpr uint32_t kTileK = 64;
  static constexpr uint32_t kColsPerCta = 32;
  static constexpr uint32_t kStages = 2;
  alignas(128) bf16_t w[kKChunks][kTileN * kTileK];         // up to 80 KiB (kKChunks=5, pinned)
  alignas(128) bf16_t t[kStages][kKChunks][kCtaM * kTileK]; // up to 80 KiB (2-stage)
  alignas(128) bf16_t x[kStages][kCtaM][4][kColsPerCta];    // 32 KiB (2-stage TMA 3D)
  alignas(128) bf16_t out[kStages][kCtaM][kColsPerCta];     //  8 KiB (2-stage)
  uint64_t bar_w_full;
  uint64_t bar_w_empty;
  uint64_t bar_t_full[kStages];
  uint64_t bar_t_empty[kStages];
  uint64_t bar_x_full[kStages];
  uint64_t bar_x_empty[kStages];
  uint64_t bar_tmem_full[kStages];
  uint64_t bar_tmem_empty[kStages];
  uint32_t tmem_base;
};

template <uint32_t kCtaM, uint32_t kKChunks, bool kUsePDL>
__global__ __launch_bounds__(192, 1) void hc_up_gate_mix_sm100_kernel(
    const __grid_constant__ CUtensorMap tmap_w,
    const __grid_constant__ CUtensorMap tmap_t,
    const __grid_constant__ CUtensorMap tmap_x,
    bf16_t* __restrict__ out,
    uint32_t M,
    uint32_t H,
    uint32_t num_m_tiles,
    uint32_t total_tiles) {
  using namespace device;
  static_assert(kKChunks >= 1u && kKChunks <= 5u, "kKChunks must be in [1, 5]");
  static_assert(sizeof(HcUpPersistentSmem<kCtaM, kKChunks>) <= kMaxDynamicSmemBytes);
  constexpr uint32_t kTileN = 128;
  constexpr uint32_t kTileK = 64;
  constexpr uint32_t kColsPerCta = 32;
  constexpr uint32_t kStages = 2;
  constexpr uint32_t kWTotalBytes = kKChunks * kTileN * kTileK * sizeof(bf16_t);
  constexpr uint32_t kTTotalBytes = kKChunks * kCtaM * kTileK * sizeof(bf16_t);
  constexpr uint32_t kXTotalBytes = kCtaM * 4u * kColsPerCta * sizeof(bf16_t);
  constexpr uint32_t kTmemCols = kStages * kCtaM;  // 128

  const uint32_t cid = blockIdx.x;
  const uint32_t base_tiles = total_tiles / gridDim.x;
  const uint32_t rem_tiles = total_tiles % gridDim.x;
  const uint32_t t_begin = cid * base_tiles + (cid < rem_tiles ? cid : rem_tiles);
  const uint32_t num_iters = base_tiles + (cid < rem_tiles ? 1u : 0u);
  if (num_iters == 0u) return;

  extern __shared__ __align__(128) uint8_t raw_smem[];
  auto& smem = *reinterpret_cast<HcUpPersistentSmem<kCtaM, kKChunks>*>(raw_smem);

  const uint32_t tx = threadIdx.x;
  const uint32_t warp_id = tx / kWarpThreads;
  const uint32_t lane_id = get_lane_id();

  if (warp_id == 0) {
    if (lane_id == 0) {
#pragma unroll
      for (uint32_t s = 0; s < kStages; ++s) {
        ptx::mbar_init(&smem.bar_t_full[s], 1);
        ptx::mbar_init(&smem.bar_t_empty[s], 1);
        ptx::mbar_init(&smem.bar_x_full[s], 1);
        ptx::mbar_init(&smem.bar_x_empty[s], 1);
        ptx::mbar_init(&smem.bar_tmem_full[s], 1);
        ptx::mbar_init(&smem.bar_tmem_empty[s], 1);
      }
      ptx::mbar_init(&smem.bar_w_full, 1);
      ptx::mbar_init(&smem.bar_w_empty, 1);
      ptx::fence_barrier_init();
    }
    tcgen05::alloc(&smem.tmem_base, kTmemCols);
    tcgen05::relinquish_alloc_permit();
    tcgen05::fence_before_thread_sync();
  }
  __syncthreads();

  const uint32_t tmem_base = smem.tmem_base;

  if (warp_id == 4) {
    if (warp::elect_one_lane()) {
      ptx::prefetch_tensormap(&tmap_w);
      ptx::prefetch_tensormap(&tmap_t);
      ptx::prefetch_tensormap(&tmap_x);

      // Preload initial W_up (80 KiB) BEFORE waiting on upstream via PDL.
      uint32_t cur_n = t_begin / num_m_tiles;
      uint32_t w_loads = 1u;
      ptx::mbar_arrive_expect_tx(&smem.bar_w_full, kWTotalBytes);
#pragma unroll
      for (uint32_t kc = 0; kc < kKChunks; ++kc) {
        ptx::cp_async_bulk_tensor_2d(
            ptx::to_shared(smem.w[kc]),
            &tmap_w,
            static_cast<int32_t>(kc * kTileK),
            static_cast<int32_t>(cur_n * kTileN),
            &smem.bar_w_full);
      }

      PDLWaitPrimary<kUsePDL>();

#pragma unroll 1
      for (uint32_t iter = 0; iter < num_iters; ++iter) {
        const uint32_t tile_id = t_begin + iter;
        const uint32_t n_tile = tile_id / num_m_tiles;
        const uint32_t m_tile = tile_id - n_tile * num_m_tiles;
        const uint32_t s = iter & 1u;
        const uint32_t ph = (iter >> 1) & 1u;

        if (n_tile != cur_n) {
          ptx::mbar_wait_parity(&smem.bar_w_empty, (w_loads - 1u) & 1u);
          ptx::mbar_arrive_expect_tx(&smem.bar_w_full, kWTotalBytes);
#pragma unroll
          for (uint32_t kc = 0; kc < kKChunks; ++kc) {
            ptx::cp_async_bulk_tensor_2d(
                ptx::to_shared(smem.w[kc]),
                &tmap_w,
                static_cast<int32_t>(kc * kTileK),
                static_cast<int32_t>(n_tile * kTileN),
                &smem.bar_w_full);
          }
          cur_n = n_tile;
          ++w_loads;
        }

        if (iter >= kStages) {
          ptx::mbar_wait_parity(&smem.bar_t_empty[s], ph ^ 1u);
          ptx::mbar_wait_parity(&smem.bar_x_empty[s], ph ^ 1u);
        }

        const int32_t m0 = static_cast<int32_t>(m_tile * kCtaM);
        const int32_t j0 = static_cast<int32_t>(n_tile * kColsPerCta);

        ptx::mbar_arrive_expect_tx(&smem.bar_t_full[s], kTTotalBytes);
#pragma unroll
        for (uint32_t kc = 0; kc < kKChunks; ++kc) {
          ptx::cp_async_bulk_tensor_2d(
              ptx::to_shared(smem.t[s][kc]), &tmap_t, static_cast<int32_t>(kc * kTileK), m0, &smem.bar_t_full[s]);
        }

        ptx::mbar_arrive_expect_tx(&smem.bar_x_full[s], kXTotalBytes);
        ptx::cp_async_bulk_tensor_3d(ptx::to_shared(smem.x[s]), &tmap_x, j0, 0, m0, &smem.bar_x_full[s]);
      }
    }
  } else if (warp_id == 5) {
    if (warp::elect_one_lane()) {
      tcgen05::fence_after_thread_sync();
      const auto idesc = tcgen05::make_instr_desc_bf16<kTileN, kCtaM>();
      tcgen05::SmemDesc w_desc[kKChunks];
#pragma unroll
      for (uint32_t kc = 0; kc < kKChunks; ++kc) {
        w_desc[kc] = tcgen05::make_desc_kmajor_sw128(smem.w[kc]);
      }

      uint32_t cur_n = ~0u;
      uint32_t w_loads = 0u;

#pragma unroll 1
      for (uint32_t iter = 0; iter < num_iters; ++iter) {
        const uint32_t tile_id = t_begin + iter;
        const uint32_t n_tile = tile_id / num_m_tiles;
        const uint32_t s = iter & 1u;
        const uint32_t ph = (iter >> 1) & 1u;

        if (n_tile != cur_n) {
          ptx::mbar_wait_parity(&smem.bar_w_full, w_loads & 1u);
          cur_n = n_tile;
          ++w_loads;
        }
        if (iter >= kStages) {
          ptx::mbar_wait_parity(&smem.bar_tmem_empty[s], ph ^ 1u);
          tcgen05::fence_after_thread_sync();
        }
        ptx::mbar_wait_parity(&smem.bar_t_full[s], ph);

        const uint32_t taddr = tmem_base + s * kCtaM;
#pragma unroll
        for (uint32_t kc = 0; kc < kKChunks; ++kc) {
          const auto t_desc = tcgen05::make_desc_kmajor_sw128(smem.t[s][kc]);
#pragma unroll
          for (uint32_t ks = 0; ks < 4; ++ks) {
            const uint32_t accum = (kc > 0 || ks > 0) ? 1u : 0u;
            tcgen05::mma_f16_ss(
                taddr,
                w_desc[kc].advance_bytes(ks * 32u).bits,
                t_desc.advance_bytes(ks * 32u).bits,
                idesc.bits,
                accum);
          }
        }
        tcgen05::commit(&smem.bar_t_empty[s]);
        tcgen05::commit(&smem.bar_tmem_full[s]);
        if (iter + 1u < num_iters && ((tile_id + 1u) / num_m_tiles) != cur_n) {
          tcgen05::commit(&smem.bar_w_empty);
        }
      }
    }
  } else {
    // Epilogue warps 0..3 (128 threads): register-only ILP-4 gate-mix + coalesced store.
    const uint32_t tmem_lane = (warp_id * kWarpThreads) << 16;
    const uint32_t r = warp_id * kWarpThreads + lane_id;
    const uint32_t j_local = r >> 2;  // 0..31
    const uint32_t branch = r & 3u;   // 0..3
    constexpr uint32_t kLdChunk = 8;
    constexpr uint32_t kNumChunks = kCtaM / kLdChunk;
    constexpr uint32_t kOutVecs = kCtaM * 4u;  // 256 int4 = 2 per thread

#pragma unroll 1
    for (uint32_t iter = 0; iter < num_iters; ++iter) {
      const uint32_t tile_id = t_begin + iter;
      const uint32_t n_tile = tile_id / num_m_tiles;
      const uint32_t m_tile = tile_id - n_tile * num_m_tiles;
      const uint32_t s = iter & 1u;
      const uint32_t ph = (iter >> 1) & 1u;
      const uint32_t m0 = m_tile * kCtaM;
      const uint32_t j0 = n_tile * kColsPerCta;
      const uint32_t valid_m = (m0 < M) ? ((M - m0 < kCtaM) ? (M - m0) : kCtaM) : 0u;

      ptx::mbar_wait_parity(&smem.bar_tmem_full[s], ph);
      ptx::mbar_wait_parity(&smem.bar_x_full[s], ph);
      tcgen05::fence_after_thread_sync();

      for (uint32_t ch = 0; ch < kNumChunks; ++ch) {
        const uint32_t m_off = ch * kLdChunk;
        float acc[kLdChunk];
        tcgen05::ld_32x32b<kLdChunk>(tmem_base + tmem_lane + s * kCtaM + m_off, acc);
        tcgen05::wait_ld();
        if (m_off >= valid_m) continue;
        const uint32_t ch_valid = (valid_m - m_off < kLdChunk) ? (valid_m - m_off) : kLdChunk;

        if (ch_valid == kLdChunk) {
          // Fast full-chunk ILP-4 path: overlaps MUFU.TANH, LDS, and SHFL across 4 rows.
#pragma unroll
          for (uint32_t g = 0; g < kLdChunk; g += 4) {
            float prod[4];
#pragma unroll
            for (uint32_t k = 0; k < 4; ++k) {
              const float g_bf16 = __bfloat162float(__float2bfloat16(acc[g + k]));
              const float gate = fast_sigmoid(g_bf16);
              const float xv = __bfloat162float(smem.x[s][m_off + g + k][branch][j_local]);
              prod[k] = gate * xv;
            }
#pragma unroll
            for (uint32_t k = 0; k < 4; ++k) {
              prod[k] += __shfl_xor_sync(0xffffffffu, prod[k], 1);
            }
#pragma unroll
            for (uint32_t k = 0; k < 4; ++k) {
              prod[k] += __shfl_xor_sync(0xffffffffu, prod[k], 2);
            }
            if (branch == 0) {
#pragma unroll
              for (uint32_t k = 0; k < 4; ++k) {
                smem.out[s][m_off + g + k][j_local] = __float2bfloat16(prod[k] * 0.25f);
              }
            }
          }
        } else {
#pragma unroll
          for (uint32_t k = 0; k < kLdChunk; ++k) {
            if (k < ch_valid) {
              const float g_bf16 = __bfloat162float(__float2bfloat16(acc[k]));
              const float gate = fast_sigmoid(g_bf16);
              const float xv = __bfloat162float(smem.x[s][m_off + k][branch][j_local]);
              float sum = gate * xv;
              sum += __shfl_xor_sync(0xffffffffu, sum, 1);
              sum += __shfl_xor_sync(0xffffffffu, sum, 2);
              if (branch == 0) {
                smem.out[s][m_off + k][j_local] = __float2bfloat16(sum * 0.25f);
              }
            }
          }
        }
      }

      // Single barrier releases TMEM + X ring slot s AND synchronizes smem.out[s].
      tcgen05::fence_before_thread_sync();
      ptx::bar_sync(1, 128);
      if (tx == 0) {
        ptx::mbar_arrive(&smem.bar_tmem_empty[s]);
        ptx::mbar_arrive(&smem.bar_x_empty[s]);
      }

      // Coalesced 16B stores (2 int4 per thread for kCtaM=64).
#pragma unroll
      for (uint32_t idx = tx; idx < kOutVecs; idx += 128u) {
        const uint32_t v_col = idx & 3u;
        const uint32_t m = idx >> 2;
        if (m < valid_m) {
          bf16_t* dst = out + static_cast<int64_t>(m0 + m) * H + j0 + v_col * 8u;
          *reinterpret_cast<int4*>(dst) = *reinterpret_cast<const int4*>(&smem.out[s][m][v_col * 8u]);
        }
      }
    }

    PDLTriggerSecondary<kUsePDL>();
  }

  __syncthreads();
  if (warp_id == 0) {
    tcgen05::fence_after_thread_sync();
    tcgen05::dealloc(tmem_base, kTmemCols);
  }
}

// ============================================================================
// Kernel 2B: hc_up_gate_mix_prefill_sm100 (M > 192, H % 64 == 0)
//   - Transposed tcgen05.mma 128x256x16: A = T[128, R] (up to 80 KiB SMEM,
//     pinned per m_tile), B = W_up[256, R] (2-stage 64 KiB ring) -> 2-stage
//     512-col TMEM.
//   - Dedicated TMA-X warp (warp 10) streams X via 4x SWIZZLE_128B TMA 3D
//     loads (64 KiB, full 128B cachelines, exact L2_128B, zero bank conflicts)
//     concurrently with warp 8 (TMA T/W) and warp 9 (UMMA).
//   - 8 epilogue warps (256 threads): zero warp shuffles, zero bank conflicts,
//     register-local 4-branch gate-mix into SWIZZLE_128B smem.out (16 KiB)
//     followed by 100% coalesced 128B-line STG.128 (up to 224 KiB SMEM total).
// ============================================================================

template <uint32_t kKChunks>
struct HcUpPrefillSmem {
  static constexpr uint32_t kCtaM = 128;
  static constexpr uint32_t kTileN = 256;    // 64 H-cols x 4 HC branches
  static constexpr uint32_t kTileK = 64;
  static constexpr uint32_t kColsPerCta = 64;
  static constexpr uint32_t kStagesW = 2;
  alignas(128) bf16_t t[kKChunks][kCtaM * kTileK];        // up to 80 KiB (kKChunks=5, pinned)
  alignas(128) bf16_t w[kStagesW][kTileN * kTileK];       // 64 KiB (2-stage K-chunk ring)
  alignas(128) bf16_t x[4][kCtaM][kColsPerCta];           // 64 KiB (4x 128B-swizzled TMA 3D)
  alignas(128) bf16_t out[kCtaM][kColsPerCta];            // 16 KiB (128B-swizzled coalesced out)
  uint64_t bar_t_full;
  uint64_t bar_t_empty;
  uint64_t bar_w_full[kStagesW];
  uint64_t bar_w_empty[kStagesW];
  uint64_t bar_x_full;
  uint64_t bar_x_empty;
  uint64_t bar_tmem_full[2];
  uint64_t bar_tmem_empty[2];
  uint32_t tmem_base;
};

template <uint32_t kKChunks, bool kUsePDL>
__global__ __launch_bounds__(352, 1) void hc_up_gate_mix_prefill_sm100_kernel(
    const __grid_constant__ CUtensorMap tmap_t,
    const __grid_constant__ CUtensorMap tmap_w,
    const __grid_constant__ CUtensorMap tmap_x,
    bf16_t* __restrict__ out,
    uint32_t M,
    uint32_t H,
    uint32_t num_n_tiles,
    uint32_t total_tiles) {
  using namespace device;
  static_assert(kKChunks >= 1u && kKChunks <= 5u, "kKChunks must be in [1, 5]");
  static_assert(sizeof(HcUpPrefillSmem<kKChunks>) <= kMaxDynamicSmemBytes);
  constexpr uint32_t kCtaM = 128;
  constexpr uint32_t kTileN = 256;
  constexpr uint32_t kHalfN = 128;
  constexpr uint32_t kTileK = 64;
  constexpr uint32_t kColsPerCta = 64;
  constexpr uint32_t kStagesW = 2;
  constexpr uint32_t kTTotalBytes = kKChunks * kCtaM * kTileK * sizeof(bf16_t);
  constexpr uint32_t kWStageBytes = kTileN * kTileK * sizeof(bf16_t);
  constexpr uint32_t kXTotalBytes = 4u * kCtaM * kColsPerCta * sizeof(bf16_t);
  constexpr uint32_t kTmemCols = 512;  // 2 stages x 256 cols

  const uint32_t cid = blockIdx.x;
  const uint32_t base_tiles = total_tiles / gridDim.x;
  const uint32_t rem_tiles = total_tiles % gridDim.x;
  const uint32_t t_begin = cid * base_tiles + (cid < rem_tiles ? cid : rem_tiles);
  const uint32_t num_iters = base_tiles + (cid < rem_tiles ? 1u : 0u);
  if (num_iters == 0u) return;

  extern __shared__ __align__(128) uint8_t raw_smem[];
  auto& smem = *reinterpret_cast<HcUpPrefillSmem<kKChunks>*>(raw_smem);

  const uint32_t tx = threadIdx.x;
  const uint32_t warp_id = tx / kWarpThreads;
  const uint32_t lane_id = get_lane_id();

  if (warp_id == 0) {
    if (lane_id == 0) {
#pragma unroll
      for (uint32_t s = 0; s < kStagesW; ++s) {
        ptx::mbar_init(&smem.bar_w_full[s], 1);
        ptx::mbar_init(&smem.bar_w_empty[s], 1);
      }
#pragma unroll
      for (uint32_t s = 0; s < 2u; ++s) {
        ptx::mbar_init(&smem.bar_tmem_full[s], 1);
        ptx::mbar_init(&smem.bar_tmem_empty[s], 1);
      }
      ptx::mbar_init(&smem.bar_t_full, 1);
      ptx::mbar_init(&smem.bar_t_empty, 1);
      ptx::mbar_init(&smem.bar_x_full, 1);
      ptx::mbar_init(&smem.bar_x_empty, 1);
      ptx::fence_barrier_init();
    }
    tcgen05::alloc(&smem.tmem_base, kTmemCols);
    tcgen05::relinquish_alloc_permit();
    tcgen05::fence_before_thread_sync();
  }
  __syncthreads();

  const uint32_t tmem_base = smem.tmem_base;

  if (warp_id == 8) {
    // TMA T/W producer warp: never stalls on X or epilogue.
    if (warp::elect_one_lane()) {
      ptx::prefetch_tensormap(&tmap_t);
      ptx::prefetch_tensormap(&tmap_w);

      const uint32_t n0 = t_begin % num_n_tiles;
      const int32_t w_row0 = static_cast<int32_t>(n0 * kTileN);
      ptx::mbar_arrive_expect_tx(&smem.bar_w_full[0], kWStageBytes);
      ptx::cp_async_bulk_tensor_2d(ptx::to_shared(smem.w[0]), &tmap_w, 0, w_row0, &smem.bar_w_full[0]);
      ptx::cp_async_bulk_tensor_2d(
          ptx::to_shared(smem.w[0] + kHalfN * kTileK),
          &tmap_w,
          0,
          w_row0 + static_cast<int32_t>(kHalfN),
          &smem.bar_w_full[0]);

      PDLWaitPrimary<kUsePDL>();

      uint32_t cur_m = ~0u;
      uint32_t t_loads = 0u;

#pragma unroll 1
      for (uint32_t iter = 0; iter < num_iters; ++iter) {
        const uint32_t tile_id = t_begin + iter;
        const uint32_t m_tile = tile_id / num_n_tiles;
        const uint32_t n_tile = tile_id - m_tile * num_n_tiles;

        if (m_tile != cur_m) {
          if (t_loads > 0u) {
            ptx::mbar_wait_parity(&smem.bar_t_empty, (t_loads - 1u) & 1u);
          }
          const int32_t m0 = static_cast<int32_t>(m_tile * kCtaM);
          ptx::mbar_arrive_expect_tx(&smem.bar_t_full, kTTotalBytes);
#pragma unroll
          for (uint32_t kc = 0; kc < kKChunks; ++kc) {
            ptx::cp_async_bulk_tensor_2d(
                ptx::to_shared(smem.t[kc]), &tmap_t, static_cast<int32_t>(kc * kTileK), m0, &smem.bar_t_full);
          }
          cur_m = m_tile;
          ++t_loads;
        }

        const int32_t w_row = static_cast<int32_t>(n_tile * kTileN);
#pragma unroll
        for (uint32_t kc = 0; kc < kKChunks; ++kc) {
          const uint32_t gstep = iter * kKChunks + kc;
          if (gstep == 0u) continue;
          const uint32_t ws = gstep & 1u;
          const uint32_t wph = (gstep >> 1) & 1u;
          if (gstep >= kStagesW) {
            ptx::mbar_wait_parity(&smem.bar_w_empty[ws], wph ^ 1u);
          }
          const int32_t k_off = static_cast<int32_t>(kc * kTileK);
          ptx::mbar_arrive_expect_tx(&smem.bar_w_full[ws], kWStageBytes);
          ptx::cp_async_bulk_tensor_2d(ptx::to_shared(smem.w[ws]), &tmap_w, k_off, w_row, &smem.bar_w_full[ws]);
          ptx::cp_async_bulk_tensor_2d(
              ptx::to_shared(smem.w[ws] + kHalfN * kTileK),
              &tmap_w,
              k_off,
              w_row + static_cast<int32_t>(kHalfN),
              &smem.bar_w_full[ws]);
        }
      }
    }
  } else if (warp_id == 9) {
    // UMMA issuer warp: full-width 128x256x16 tcgen05.mma!
    if (warp::elect_one_lane()) {
      tcgen05::fence_after_thread_sync();
      const auto idesc = tcgen05::make_instr_desc_bf16<kCtaM, kTileN>();

      uint32_t cur_m = ~0u;
      uint32_t t_loads = 0u;

#pragma unroll 1
      for (uint32_t iter = 0; iter < num_iters; ++iter) {
        const uint32_t tile_id = t_begin + iter;
        const uint32_t m_tile = tile_id / num_n_tiles;
        const uint32_t ts = iter & 1u;
        const uint32_t tph = (iter >> 1) & 1u;

        if (m_tile != cur_m) {
          ptx::mbar_wait_parity(&smem.bar_t_full, t_loads & 1u);
          cur_m = m_tile;
          ++t_loads;
        }
        if (iter >= 2u) {
          ptx::mbar_wait_parity(&smem.bar_tmem_empty[ts], tph ^ 1u);
          tcgen05::fence_after_thread_sync();
        }
        const uint32_t taddr = tmem_base + ts * kTileN;

#pragma unroll
        for (uint32_t kc = 0; kc < kKChunks; ++kc) {
          const uint32_t gstep = iter * kKChunks + kc;
          const uint32_t ws = gstep & 1u;
          const uint32_t wph = (gstep >> 1) & 1u;
          ptx::mbar_wait_parity(&smem.bar_w_full[ws], wph);
          const auto t_desc = tcgen05::make_desc_kmajor_sw128(smem.t[kc]);
          const auto w_desc = tcgen05::make_desc_kmajor_sw128(smem.w[ws]);
#pragma unroll
          for (uint32_t sub = 0; sub < 4; ++sub) {
            const uint32_t accum = (kc > 0 || sub > 0) ? 1u : 0u;
            tcgen05::mma_f16_ss(
                taddr,
                t_desc.advance_bytes(sub * 32u).bits,
                w_desc.advance_bytes(sub * 32u).bits,
                idesc.bits,
                accum);
          }
          tcgen05::commit(&smem.bar_w_empty[ws]);
        }
        tcgen05::commit(&smem.bar_tmem_full[ts]);
        if (iter + 1u < num_iters && ((tile_id + 1u) / num_n_tiles) != cur_m) {
          tcgen05::commit(&smem.bar_t_empty);
        }
      }
    }
  } else if (warp_id == 10) {
    // Dedicated TMA-X producer warp: streams 4x 128B-swizzled X tiles overlapped
    // with UMMA and epilogue global stores!
    if (warp::elect_one_lane()) {
      ptx::prefetch_tensormap(&tmap_x);
      PDLWaitPrimary<kUsePDL>();

#pragma unroll 1
      for (uint32_t iter = 0; iter < num_iters; ++iter) {
        if (iter >= 1u) {
          ptx::mbar_wait_parity(&smem.bar_x_empty, (iter - 1u) & 1u);
        }
        const uint32_t tile_id = t_begin + iter;
        const uint32_t m_tile = tile_id / num_n_tiles;
        const uint32_t n_tile = tile_id - m_tile * num_n_tiles;
        const int32_t m0 = static_cast<int32_t>(m_tile * kCtaM);
        const int32_t j0 = static_cast<int32_t>(n_tile * kColsPerCta);

        ptx::mbar_arrive_expect_tx(&smem.bar_x_full, kXTotalBytes);
#pragma unroll
        for (uint32_t b = 0; b < 4; ++b) {
          ptx::cp_async_bulk_tensor_3d(
              ptx::to_shared(smem.x[b]), &tmap_x, j0, static_cast<int32_t>(b), m0, &smem.bar_x_full);
        }
      }
    }
  } else {
    // 8 Epilogue warps (256 threads): bank-conflict-free SWIZZLE_128B SMEM loads
    // of X, register-only 4-branch gate-mix, SWIZZLE_128B smem.out + 128B-line STG.128.
    using Vec8 = AlignedVector<bf16x2_t, 4>;  // 8 bf16 = 16 bytes
    const uint32_t half_n = warp_id >> 2;  // 0 or 1
    const uint32_t q = warp_id & 3u;       // 0..3
    const uint32_t m_local = q * kWarpThreads + lane_id;  // 0..127
    const uint32_t m_sw = m_local & 7u;
    const uint32_t tmem_lane = (q * kWarpThreads) << 16;
    const int64_t h_stride = static_cast<int64_t>(H);
    constexpr uint32_t kOutVecs = kCtaM * 8u;  // 1024 int4 -> 4 per thread

#pragma unroll 1
    for (uint32_t iter = 0; iter < num_iters; ++iter) {
      const uint32_t tile_id = t_begin + iter;
      const uint32_t m_tile = tile_id / num_n_tiles;
      const uint32_t n_tile = tile_id - m_tile * num_n_tiles;
      const uint32_t ts = iter & 1u;
      const uint32_t tph = (iter >> 1) & 1u;
      const uint32_t m0 = m_tile * kCtaM;
      const uint32_t j0 = n_tile * kColsPerCta;
      const uint32_t valid_m = (m0 < M) ? ((M - m0 < kCtaM) ? (M - m0) : kCtaM) : 0u;

      ptx::mbar_wait_parity(&smem.bar_tmem_full[ts], tph);
      ptx::mbar_wait_parity(&smem.bar_x_full, iter & 1u);
      tcgen05::fence_after_thread_sync();

      const uint32_t tmem_col_base = tmem_base + tmem_lane + ts * kTileN + half_n * kHalfN;

#pragma unroll
      for (uint32_t ch = 0; ch < 4; ++ch) {
        float acc[32];
        tcgen05::ld_32x32b<32>(tmem_col_base + ch * 32u, acc);

        const uint32_t c = half_n * 4u + ch;
        const uint32_t c_sw_elem = (c ^ m_sw) << 3;
        Vec8 xb[4];
#pragma unroll
        for (uint32_t b = 0; b < 4; ++b) {
          xb[b].load(&smem.x[b][m_local][c_sw_elem], 0);
        }

        tcgen05::wait_ld();

        Vec8 out_v;
#pragma unroll
        for (uint32_t p = 0; p < 4; ++p) {
          const auto [x0a, x0b] = cast<fp32x2_t>(xb[0][p]);
          const auto [x1a, x1b] = cast<fp32x2_t>(xb[1][p]);
          const auto [x2a, x2b] = cast<fp32x2_t>(xb[2][p]);
          const auto [x3a, x3b] = cast<fp32x2_t>(xb[3][p]);

          const uint32_t base_a = (p * 2u) * 4u;
          const uint32_t base_b = (p * 2u + 1u) * 4u;
          float sa = fast_sigmoid(__bfloat162float(__float2bfloat16(acc[base_a + 0]))) * x0a;
          sa = __fmaf_rn(fast_sigmoid(__bfloat162float(__float2bfloat16(acc[base_a + 1]))), x1a, sa);
          sa = __fmaf_rn(fast_sigmoid(__bfloat162float(__float2bfloat16(acc[base_a + 2]))), x2a, sa);
          sa = __fmaf_rn(fast_sigmoid(__bfloat162float(__float2bfloat16(acc[base_a + 3]))), x3a, sa);

          float sb = fast_sigmoid(__bfloat162float(__float2bfloat16(acc[base_b + 0]))) * x0b;
          sb = __fmaf_rn(fast_sigmoid(__bfloat162float(__float2bfloat16(acc[base_b + 1]))), x1b, sb);
          sb = __fmaf_rn(fast_sigmoid(__bfloat162float(__float2bfloat16(acc[base_b + 2]))), x2b, sb);
          sb = __fmaf_rn(fast_sigmoid(__bfloat162float(__float2bfloat16(acc[base_b + 3]))), x3b, sb);

          out_v[p] = cast<bf16x2_t>(fp32x2_t{sa * 0.25f, sb * 0.25f});
        }
        out_v.store(&smem.out[m_local][c_sw_elem], 0);
      }

      // Release BOTH TMEM slot ts and smem.x BEFORE global stores so warp 10
      // immediately overlaps X(iter+1) TMA with our coalesced STG.128 writes!
      tcgen05::fence_before_thread_sync();
      ptx::bar_sync(1, 256);
      if (tx == 0) {
        ptx::mbar_arrive(&smem.bar_tmem_empty[ts]);
        ptx::mbar_arrive(&smem.bar_x_empty);
      }

      // 100% coalesced 128B-cacheline STG.128 writes (4 per thread).
#pragma unroll
      for (uint32_t idx = tx; idx < kOutVecs; idx += 256u) {
        const uint32_t c = idx & 7u;
        const uint32_t m = idx >> 3;
        if (m < valid_m) {
          const uint32_t c_sw_elem = (c ^ (m & 7u)) << 3;
          bf16_t* dst = out + static_cast<int64_t>(m0 + m) * h_stride + j0 + (c << 3);
          *reinterpret_cast<int4*>(dst) = *reinterpret_cast<const int4*>(&smem.out[m][c_sw_elem]);
        }
      }

      if (iter + 1u < num_iters) {
        ptx::bar_sync(1, 256);
      }
    }

    PDLTriggerSecondary<kUsePDL>();
  }

  __syncthreads();
  if (warp_id == 0) {
    tcgen05::fence_after_thread_sync();
    tcgen05::dealloc(tmem_base, kTmemCols);
  }
}

// ============================================================================
// Host Launchers
// ============================================================================

template <uint32_t kCtaM, bool kUsePDL>
inline void launch_hc_down_prefill(
    const void* w_ptr,
    const void* x_ptr,
    bf16_t* lowrank_out,
    float* inject_out,
    uint32_t M,
    uint32_t K,
    uint32_t npad,
    uint32_t lowrank,
    uint32_t hc_count,
    float inv_hc,
    DLDevice device) {
  constexpr auto kKernel = hc_down_silu_prefill_sm100_kernel<3, kCtaM, kUsePDL>;
  constexpr std::size_t kSmemBytes = sizeof(HcDownPrefillSmem<3, kCtaM, 3>);
  static_assert(kSmemBytes <= kMaxDynamicSmemBytes);
  host::runtime::set_max_dynamic_smem_per_device<kKernel>(device, kSmemBytes);

  const CUtensorMap tmap_w = host::tma::make_map(
      w_ptr,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      {static_cast<cuuint64_t>(K), static_cast<cuuint64_t>(npad)},
      {static_cast<cuuint64_t>(K * sizeof(bf16_t))},
      {64u, 128u},
      {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});
  const CUtensorMap tmap_x = host::tma::make_map(
      x_ptr,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      {static_cast<cuuint64_t>(K), static_cast<cuuint64_t>(M)},
      {static_cast<cuuint64_t>(K * sizeof(bf16_t))},
      {64u, kCtaM},
      {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});

  const uint32_t grid_m = host::div_ceil(M, kCtaM);
  host::LaunchKernel(dim3(grid_m, 1, 1), dim3(192, 1, 1), device, kSmemBytes)
      .config({.use_pdl = kUsePDL})(
          kKernel, tmap_w, tmap_x, lowrank_out, inject_out, M, K / 64u, lowrank, hc_count, inv_hc);
}

template <bool kUsePDL>
struct HcDownSiluSm100Kernel {
  static void run(
      const tvm::ffi::TensorView x_normed,
      const tvm::ffi::TensorView w_down_padded,
      const tvm::ffi::TensorView lowrank_out,
      const tvm::ffi::TensorView inject_out,
      const tvm::ffi::TensorView partials,
      int64_t lowrank,
      int64_t hc_count,
      int64_t split_k) {
    using namespace host;
    auto M = SymbolicSize{"M"};
    auto K = SymbolicSize{"K"};
    auto Npad = SymbolicSize{"Npad"};
    auto R = SymbolicSize{"R"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x_normed);
    TensorMatcher({Npad, K}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(w_down_padded);
    TensorMatcher({M, R}).with_dtype<bf16_t>().with_device(device).verify(lowrank_out);

    const int64_t m_i64 = M.unwrap();
    const int64_t k_i64 = K.unwrap();
    const int64_t npad_i64 = Npad.unwrap();
    const int64_t r_i64 = R.unwrap();
    CHECK_HOST(m_i64 >= 0) << "M must be non-negative, got " << m_i64;
    CHECK_HOST(k_i64 > 0 && k_i64 % 64 == 0) << "K must be positive and divisible by 64, got " << k_i64;
    CHECK_HOST(r_i64 > 0 && r_i64 == lowrank) << "R=" << r_i64 << " must be positive and equal lowrank=" << lowrank;
    CHECK_HOST(hc_count > 0) << "hc_count must be positive, got " << hc_count;
    CHECK_HOST(npad_i64 == 384) << "w_down_padded must have 384 rows, got " << npad_i64;

    const uint32_t m_val = static_cast<uint32_t>(m_i64);
    const uint32_t k_val = static_cast<uint32_t>(k_i64);
    const uint32_t npad_val = static_cast<uint32_t>(npad_i64);
    const uint32_t r_val = static_cast<uint32_t>(r_i64);
    const uint32_t k_tiles_total = k_val / 64u;
    CHECK_HOST(
        split_k >= 1 && split_k <= static_cast<int64_t>(k_tiles_total) &&
        k_tiles_total % static_cast<uint32_t>(split_k) == 0u)
        << "split_k=" << split_k << " must divide K/64=" << k_tiles_total;

    float* inject_ptr = nullptr;
    if (inject_out.numel() > 0) {
      TensorMatcher({M, hc_count}).with_dtype<fp32_t>().with_device(device).verify(inject_out);
      inject_ptr = static_cast<float*>(inject_out.data_ptr());
    }
    if (partials.numel() > 0) {
      auto P = SymbolicSize{"P"};
      TensorMatcher({P}).with_dtype<fp32_t>().with_device(device).verify(partials);
    }

    const uint32_t total_out_cols = r_val + (inject_ptr != nullptr ? static_cast<uint32_t>(hc_count) : 0u);
    CHECK_HOST(total_out_cols <= npad_val)
        << "lowrank (" << r_val << ") + inject cols exceeds w_down_padded rows (" << npad_val << ")";

    if (m_val == 0u) return;

    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    auto* out_ptr = static_cast<bf16_t*>(lowrank_out.data_ptr());
    const DLDevice dev = device.unwrap();

    if (split_k == 1) {
      if (m_val > 9472u) {
        launch_hc_down_prefill<128, kUsePDL>(
            w_down_padded.data_ptr(), x_normed.data_ptr(), out_ptr, inject_ptr, m_val, k_val, npad_val, r_val,
            static_cast<uint32_t>(hc_count), inv_hc, dev);
      } else {
        launch_hc_down_prefill<64, kUsePDL>(
            w_down_padded.data_ptr(), x_normed.data_ptr(), out_ptr, inject_ptr, m_val, k_val, npad_val, r_val,
            static_cast<uint32_t>(hc_count), inv_hc, dev);
      }
      return;
    }

    constexpr uint32_t kCtaM = 64;
    constexpr auto kSplitKernel = hc_down_splitk_decode_sm100_kernel<kCtaM, kUsePDL>;
    constexpr std::size_t kSplitSmem = sizeof(HcDownDecodeSmem<kCtaM, 3>);
    static_assert(kSplitSmem <= kMaxDynamicSmemBytes);
    host::runtime::set_max_dynamic_smem_per_device<kSplitKernel>(dev, kSplitSmem);

    const uint32_t row_stride = 384u;
    const int64_t needed_partials = static_cast<int64_t>(split_k) * m_val * row_stride;
    CHECK_HOST(partials.numel() >= needed_partials)
        << "partials numel " << partials.numel() << " < required " << needed_partials;

    const CUtensorMap tmap_w = host::tma::make_map(
        w_down_padded.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        {static_cast<cuuint64_t>(k_val), static_cast<cuuint64_t>(npad_val)},
        {static_cast<cuuint64_t>(k_val * sizeof(bf16_t))},
        {64u, 128u},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});
    const CUtensorMap tmap_x = host::tma::make_map(
        x_normed.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        {static_cast<cuuint64_t>(k_val), static_cast<cuuint64_t>(m_val)},
        {static_cast<cuuint64_t>(k_val * sizeof(bf16_t))},
        {64u, kCtaM},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});

    auto* partials_ptr = static_cast<float*>(partials.data_ptr());
    const uint32_t grid_m = host::div_ceil(m_val, kCtaM);
    const uint32_t k_tiles_per_split = k_tiles_total / static_cast<uint32_t>(split_k);

    host::LaunchKernel(dim3(grid_m, 3u, static_cast<uint32_t>(split_k)), dim3(192, 1, 1), dev, kSplitSmem)
        .config({.use_pdl = kUsePDL})(
            kSplitKernel, tmap_w, tmap_x, partials_ptr, m_val, k_tiles_per_split, total_out_cols, row_stride);

    constexpr auto kRedKernel = hc_down_splitk_reduce_silu_kernel<kUsePDL>;
    host::LaunchKernel(dim3(m_val, 1, 1), dim3(384, 1, 1), dev)
        .config({.use_pdl = kUsePDL})(
            kRedKernel,
            partials_ptr,
            out_ptr,
            inject_ptr,
            m_val,
            static_cast<uint32_t>(split_k),
            r_val,
            static_cast<uint32_t>(hc_count),
            row_stride,
            inv_hc);
  }
};

template <uint32_t kKChunks, bool kUsePDL>
struct HcUpGateMixSm100Kernel {
  static_assert(kKChunks >= 1u && kKChunks <= 5u, "kKChunks must be in [1, 5] (lowrank <= 320)");
  static_assert(sizeof(HcUpPersistentSmem<64, kKChunks>) <= kMaxDynamicSmemBytes);
  static_assert(sizeof(HcUpPrefillSmem<kKChunks>) <= kMaxDynamicSmemBytes);

  static void run(
      const tvm::ffi::TensorView lowrank_in,
      const tvm::ffi::TensorView w_up_interleaved,
      const tvm::ffi::TensorView x_normed,
      const tvm::ffi::TensorView out,
      int64_t max_ctas) {
    using namespace host;
    auto M = SymbolicSize{"M"};
    auto R = SymbolicSize{"R"};
    auto H = SymbolicSize{"H"};
    auto K = SymbolicSize{"K"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M, R}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(lowrank_in);
    TensorMatcher({K, R}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(w_up_interleaved);
    TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x_normed);
    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(out);

    const int64_t m_i64 = M.unwrap();
    const int64_t r_i64 = R.unwrap();
    const int64_t h_i64 = H.unwrap();
    const int64_t k_i64 = K.unwrap();
    CHECK_HOST(m_i64 >= 0) << "M must be non-negative, got " << m_i64;
    CHECK_HOST(r_i64 == static_cast<int64_t>(kKChunks * 64u))
        << "lowrank must equal " << kKChunks * 64u << ", got " << r_i64;
    CHECK_HOST(h_i64 > 0 && h_i64 % 32 == 0) << "H must be positive and divisible by 32, got " << h_i64;
    CHECK_HOST(k_i64 == 4 * h_i64) << "HC=4 required: K=" << k_i64 << " vs 4*H=" << 4 * h_i64;
    CHECK_HOST(max_ctas >= 1) << "max_ctas must be >= 1, got " << max_ctas;

    const uint32_t m_val = static_cast<uint32_t>(m_i64);
    const uint32_t r_val = static_cast<uint32_t>(r_i64);
    const uint32_t h_val = static_cast<uint32_t>(h_i64);
    const uint32_t k_val = static_cast<uint32_t>(k_i64);

    if (m_val == 0u) return;

    const DLDevice dev = device.unwrap();
    constexpr uint32_t kCtaM = 64;
    if (m_val > 192u && (h_val % 64u == 0u)) {
      constexpr uint32_t kPrefillM = 128;
      constexpr auto kPrefillKernel = hc_up_gate_mix_prefill_sm100_kernel<kKChunks, kUsePDL>;
      constexpr std::size_t kPrefillSmem = sizeof(HcUpPrefillSmem<kKChunks>);
      host::runtime::set_max_dynamic_smem_per_device<kPrefillKernel>(dev, kPrefillSmem);

      const CUtensorMap tmap_t = host::tma::make_map(
          lowrank_in.data_ptr(),
          CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
          {static_cast<cuuint64_t>(r_val), static_cast<cuuint64_t>(m_val)},
          {static_cast<cuuint64_t>(r_val * sizeof(bf16_t))},
          {64u, kPrefillM},
          {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});
      const CUtensorMap tmap_w = host::tma::make_map(
          w_up_interleaved.data_ptr(),
          CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
          {static_cast<cuuint64_t>(r_val), static_cast<cuuint64_t>(k_val)},
          {static_cast<cuuint64_t>(r_val * sizeof(bf16_t))},
          {64u, 128u},
          {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});
      const CUtensorMap tmap_x = host::tma::make_map(
          x_normed.data_ptr(),
          CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
          {static_cast<cuuint64_t>(h_val), 4ull, static_cast<cuuint64_t>(m_val)},
          {static_cast<cuuint64_t>(h_val * sizeof(bf16_t)), static_cast<cuuint64_t>(k_val * sizeof(bf16_t))},
          {64u, 1u, kPrefillM},
          {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B, .l2_promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B});

      const uint32_t num_n_tiles = h_val / 64u;
      const uint32_t num_m_tiles = host::div_ceil(m_val, kPrefillM);
      const uint32_t total_tiles = num_n_tiles * num_m_tiles;
      const uint32_t num_ctas =
          (total_tiles < static_cast<uint32_t>(max_ctas)) ? total_tiles : static_cast<uint32_t>(max_ctas);

      host::LaunchKernel(dim3(num_ctas, 1, 1), dim3(352, 1, 1), dev, kPrefillSmem)
          .config({.use_pdl = kUsePDL})(
              kPrefillKernel,
              tmap_t,
              tmap_w,
              tmap_x,
              static_cast<bf16_t*>(out.data_ptr()),
              m_val,
              h_val,
              num_n_tiles,
              total_tiles);
      return;
    }

    constexpr auto kKernel = hc_up_gate_mix_sm100_kernel<kCtaM, kKChunks, kUsePDL>;
    constexpr std::size_t kSmemBytes = sizeof(HcUpPersistentSmem<kCtaM, kKChunks>);
    host::runtime::set_max_dynamic_smem_per_device<kKernel>(dev, kSmemBytes);

    const CUtensorMap tmap_w = host::tma::make_map(
        w_up_interleaved.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        {static_cast<cuuint64_t>(r_val), static_cast<cuuint64_t>(k_val)},
        {static_cast<cuuint64_t>(r_val * sizeof(bf16_t))},
        {64u, 128u},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});
    const CUtensorMap tmap_t = host::tma::make_map(
        lowrank_in.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        {static_cast<cuuint64_t>(r_val), static_cast<cuuint64_t>(m_val)},
        {static_cast<cuuint64_t>(r_val * sizeof(bf16_t))},
        {64u, kCtaM},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});
    // View X[M, 4*H] as 3D [M, 4, H] (innermost first: H, 4, M) with exact 64B L2 promotion.
    const CUtensorMap tmap_x = host::tma::make_map(
        x_normed.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        {static_cast<cuuint64_t>(h_val), 4ull, static_cast<cuuint64_t>(m_val)},
        {static_cast<cuuint64_t>(h_val * sizeof(bf16_t)), static_cast<cuuint64_t>(k_val * sizeof(bf16_t))},
        {32u, 4u, kCtaM},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_NONE, .l2_promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_64B});

    const uint32_t num_n_tiles = h_val / 32u;
    const uint32_t num_m_tiles = host::div_ceil(m_val, kCtaM);
    const uint32_t total_tiles = num_n_tiles * num_m_tiles;
    const uint32_t num_ctas = (total_tiles < static_cast<uint32_t>(max_ctas)) ? total_tiles : static_cast<uint32_t>(max_ctas);

    host::LaunchKernel(dim3(num_ctas, 1, 1), dim3(192, 1, 1), dev, kSmemBytes)
        .config({.use_pdl = kUsePDL})(
            kKernel,
            tmap_w,
            tmap_t,
            tmap_x,
            static_cast<bf16_t*>(out.data_ptr()),
            m_val,
            h_val,
            num_m_tiles,
            total_tiles);
  }
};

}  // namespace hc_sm100

}  // namespace sglang
