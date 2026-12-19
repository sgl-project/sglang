// SM103a Split-K=2 2-CTA Cluster DSMEM MXFP8 wo_a_einsum kernel for
// DeepSeek-V4.1: [M, G=8, K=4096] x [G=8, N=1024, K=4096] ->
// MXFP8 [M, 8192] + FlashInfer 128x4 swizzled UE8M0 scale factors.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>

#include <cute/arch/copy_sm100.hpp>
#include <cute/arch/mma_sm100_umma.hpp>
#include <cute/atom/mma_traits_sm100.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/numeric_types.h>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>
#include <deep_gemm/ptx/utils.cuh>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cstring>
#include <cuda.h>
#include <cuda_bf16.h>

#if SGL_CUDA_ARCH != 1030
#error "wo_a_einsum_sm103: requires sm_103a"
#endif

namespace sglang::wo_a_einsum_sm103 {

using Barrier = cutlass::arch::ClusterTransactionBarrier;

template <uint32_t BLOCK_M, uint32_t kNumStages>
struct SmemStorage {
  static constexpr uint32_t BLOCK_N = 128u;
  static constexpr uint32_t BLOCK_K = 128u;
  static constexpr uint32_t kHalfPairs = ((BLOCK_M / 2u + 3u) & ~3u) / 2u;

  alignas(1024) cutlass::float_e4m3_t a[kNumStages][BLOCK_M * BLOCK_K];
  alignas(1024) cutlass::float_e4m3_t b[kNumStages][BLOCK_N * BLOCK_K];
  alignas(128) uint32_t sfa_all[16u][128u];
  alignas(128) uint32_t sfb_all[16u][128u];
  // Non-aliased DSMEM receive buffer eliminates the pre-push cluster barrier stall.
  alignas(128) uint32_t dst_buf[kHalfPairs][128u];
  Barrier full_barriers[kNumStages];
  Barrier empty_barriers[kNumStages];
  Barrier sfa_tma_barrier, sfb_tma_barrier, sf_ready_barrier, tmem_full_barrier, dsmem_bar;
  uint32_t tmem_ptr;
  alignas(16) uint8_t epi_sf[64u][4u];
};

static __device__ __forceinline__ uint32_t warp_reduce_max_abs_f32_bits(float const v) {
  uint32_t max_bits;
  asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(max_bits) : "r"(__float_as_uint(v) & 0x7fffffffu));
  return max_bits;
}

// Bit-identical to FlashInfer mxfp8_quantize / mxfp8_epilogue (subnormals included, clamped at 254).
static __device__ __forceinline__ void ue8m0_scale(float const amax, uint32_t& sf, float& inv) {
  uint32_t const bits = __float_as_uint(amax * (1.0f / 448.0f));
  uint32_t const exponent = bits >> 23;
  uint32_t const mantissa = bits & 0x7fffffu;
  bool const bump = (mantissa != 0u) && !(exponent == 0u && mantissa <= 0x400000u);
  sf = (bits == 0u) ? 0u : min(exponent + static_cast<uint32_t>(bump), 254u);
  inv = (bits == 0u) ? 0.0f : __uint_as_float((254u - sf) << 23);
}

static __device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float const a, float const b) {
  uint16_t out;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
  return out;
}

static __device__ __forceinline__ uint32_t cvt_f32x2_to_bf16x2_u32(float const a, float const b) {
  uint32_t out;
  asm volatile("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
  return out;
}

static __device__ __forceinline__ void cp_async_bulk_cta_to_cluster(
    uint32_t const dst_remote, uint32_t const src_local, uint32_t const remote_mbar, uint32_t const num_bytes) {
  asm volatile(
      "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst_remote),
      "r"(src_local),
      "r"(num_bytes),
      "r"(remote_mbar)
      : "memory");
}

template <uint32_t kNumRows>
static __device__ __forceinline__ void tmem_load(uint32_t const taddr, uint32_t* const dst) {
  static_assert(kNumRows == 4u || kNumRows == 8u);
  if constexpr (kNumRows == 8u) {
    cute::SM100_TMEM_LOAD_32dp32b8x::copy(taddr, dst[0], dst[1], dst[2], dst[3], dst[4], dst[5], dst[6], dst[7]);
  } else {
    cute::SM100_TMEM_LOAD_32dp32b4x::copy(taddr, dst[0], dst[1], dst[2], dst[3]);
  }
}

template <uint32_t kNumRows>
static __device__ __forceinline__ void
tmem_load_and_pack(uint32_t const taddr, uint32_t const r_off, uint32_t const n_local, uint32_t* const dst_u32) {
  uint32_t v[kNumRows];
  tmem_load<kNumRows>(taddr, v);
  cutlass::arch::fence_view_async_tmem_load();
#pragma unroll
  for (uint32_t p = 0u; p < kNumRows / 2u; ++p) {
    dst_u32[((r_off >> 1) + p) * 128u + n_local] =
        cvt_f32x2_to_bf16x2_u32(__uint_as_float(v[2u * p]), __uint_as_float(v[2u * p + 1u]));
  }
}

template <uint32_t kNumRows>
static __device__ __forceinline__ void quant_to_smem(
    uint32_t const* const own,
    uint32_t const r_off,
    uint32_t const n_local,
    uint32_t const w_in_wg,
    uint32_t const lane_idx,
    uint32_t const (*const dst_buf)[128u],
    uint8_t* const epi_y_u8,
    uint8_t (*const epi_sf)[4u]) {
  static_assert(kNumRows == 4u || kNumRows == 8u);
  float s[kNumRows], inv[kNumRows];
  uint32_t sf[kNumRows];
#pragma unroll
  for (uint32_t p = 0u; p < kNumRows / 2u; ++p) {
    uint32_t const packed = dst_buf[(r_off >> 1) + p][n_local];
    float2 const peer = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&packed));
    s[2u * p] = __uint_as_float(own[2u * p]) + peer.x;
    s[2u * p + 1u] = __uint_as_float(own[2u * p + 1u]) + peer.y;
  }
#pragma unroll
  for (uint32_t i = 0u; i < kNumRows; ++i) {
    ue8m0_scale(__uint_as_float(warp_reduce_max_abs_f32_bits(s[i])), sf[i], inv[i]);
  }
#pragma unroll
  for (uint32_t p = 0u; p < kNumRows / 2u; ++p) {
    // Upper clamp prevents NaN inputs from mapping to FP8 NaN; satfinite clamps +-inf.
    uint16_t const q =
        cvt_f32x2_to_e4m3x2(fminf(s[2u * p] * inv[2u * p], 448.0f), fminf(s[2u * p + 1u] * inv[2u * p + 1u], 448.0f));
    epi_y_u8[(r_off + 2u * p) * 128u + n_local] = static_cast<uint8_t>(q & 0xffu);
    epi_y_u8[(r_off + 2u * p + 1u) * 128u + n_local] = static_cast<uint8_t>(q >> 8);
  }
  if (lane_idx == 0u) {
#pragma unroll
    for (uint32_t i = 0u; i < kNumRows; ++i) {
      epi_sf[r_off + i][w_in_wg] = static_cast<uint8_t>(sf[i]);
    }
  }
}

static __device__ __forceinline__ uint32_t split_wg_rows(uint32_t const start, uint32_t const pad) {
  return (pad == 12u && (start & 7u) != 0u) ? 4u : (((pad >> 1) + 3u) & ~3u);
}

template <uint32_t BLOCK_M, uint32_t kNumStages>
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(256, 1) woa_sk2_mxfp8_kernel(
    uint32_t const shape_m,
    uint8_t* __restrict__ const y_out,
    uint32_t* __restrict__ const y_sf_out,
    __grid_constant__ cute::TmaDescriptor const tensor_map_a,
    __grid_constant__ cute::TmaDescriptor const tensor_map_b,
    __grid_constant__ cute::TmaDescriptor const tensor_map_sfa_bulk,
    __grid_constant__ cute::TmaDescriptor const tensor_map_sfb_bulk) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  using E4M3 = cutlass::float_e4m3_t;
  constexpr auto kMajorK = cute::UMMA::Major::K;
  static constexpr uint32_t BLOCK_N = 128u, BLOCK_K = 128u, UMMA_M = 128u, UMMA_N = BLOCK_M;
  static constexpr uint32_t kTmemStartColOfSFA = UMMA_N, kTmemStartColOfSFB = UMMA_N + 4u;
  static constexpr uint32_t kNumTmemCols = device::get_tmem_cols(UMMA_N + 8u);
  static constexpr uint64_t kHintA = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL);
  static constexpr uint64_t kHintB = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_FIRST);
  static constexpr uint32_t kPreB = 4u;
  static_assert(kNumStages >= kPreB, "kNumStages must cover weight-prefetch depth");

  extern __shared__ __align__(1024) uint8_t smem_buf[];
  auto& smem = *reinterpret_cast<SmemStorage<BLOCK_M, kNumStages>*>(smem_buf);

  uint32_t const warp_idx = threadIdx.x >> 5, lane_idx = threadIdx.x & 31u;
  uint32_t const wg = warp_idx >> 2, w_in_wg = warp_idx & 3u, n_local = w_in_wg * 32u + lane_idx;
  uint32_t const tile_id = blockIdx.x >> 1, rank = device::ptx::cluster_ctarank();
  uint32_t const g_idx = tile_id >> 3, n_offset = (tile_id & 7u) * 128u, kb_begin = rank * 16u;

  uint32_t const half_m = min(((shape_m >> 1) + 3u) & ~3u, shape_m);
  uint32_t const peer_m_start = (rank == 0u) ? half_m : 0u;
  uint32_t const peer_m_count = (rank == 0u) ? (shape_m - half_m) : half_m;
  uint32_t const own_m_start = (rank == 0u) ? 0u : half_m;
  uint32_t const own_m_count = (rank == 0u) ? half_m : (shape_m - half_m);
  uint32_t const peer_m_pad = (peer_m_count + 3u) & ~3u, own_m_pad = (own_m_count + 3u) & ~3u;

  if (warp_idx == 1u && cute::elect_one_sync()) {
#pragma unroll
    for (uint32_t i = 0u; i < kNumStages; ++i) {
      smem.full_barriers[i].init(1u);
      smem.empty_barriers[i].init(1u);
    }
    smem.sfa_tma_barrier.init(1u);
    smem.sfb_tma_barrier.init(1u);
    smem.sf_ready_barrier.init(1u);
    smem.tmem_full_barrier.init(1u);
    smem.dsmem_bar.init(1u);
    cutlass::arch::fence_barrier_init();
    if (own_m_count > 0u) {
      smem.dsmem_bar.arrive_and_expect_tx(own_m_pad * 256u);
    }
  } else if (warp_idx == 2u) {
    deep_gemm::ptx::Allocator1Sm().allocate(kNumTmemCols, &smem.tmem_ptr);
  }
  __syncthreads();
  device::ptx::bar_cluster_arrive_release();
  uint32_t const tmem_base = deep_gemm::ptx::ld_shared(&smem.tmem_ptr);

  uint32_t stage_idx = 0u, phase = 0u;
  auto advance = [&]() {
    stage_idx = (stage_idx == kNumStages - 1u) ? 0u : (stage_idx + 1u);
    phase ^= (stage_idx == 0u);
  };

  if (warp_idx == 0u && cute::elect_one_sync()) {
    uint32_t const ab_tx = BLOCK_M * BLOCK_K + BLOCK_N * BLOCK_K;
    auto load_a = [&](uint32_t const s, uint32_t const kb) {
      deep_gemm::tma::copy_nd<128u, BLOCK_M, 128u, E4M3, 3u, kHintA>(
          &tensor_map_a, &smem.full_barriers[s], smem.a[s], 1u, kb * 128u, 0u, g_idx);
    };
    auto load_b = [&](uint32_t const s, uint32_t const kb) {
      deep_gemm::tma::copy_nd<128u, 128u, 128u, E4M3, 3u, kHintB>(
          &tensor_map_b, &smem.full_barriers[s], smem.b[s], 1u, kb * 128u, n_offset, g_idx);
    };

    // Prefetch static weight scales and kPreB weight tiles before griddepcontrol.wait.
    deep_gemm::tma::copy_nd<128u, 16u, 0u, uint32_t, 3u, kHintB>(
        &tensor_map_sfb_bulk, &smem.sfb_tma_barrier, smem.sfb_all[0], 1u, n_offset, kb_begin, g_idx);
    smem.sfb_tma_barrier.arrive_and_expect_tx(8192u);
#pragma unroll
    for (uint32_t k_iter = 0u; k_iter < kPreB; ++k_iter) {
      load_b(k_iter, kb_begin + k_iter);
    }
    device::PDLWaitPrimary<true>();
    deep_gemm::tma::copy_nd<128u, 16u, 0u, uint32_t, 3u, kHintA>(
        &tensor_map_sfa_bulk, &smem.sfa_tma_barrier, smem.sfa_all[0], 1u, 0u, kb_begin, g_idx);
    smem.sfa_tma_barrier.arrive_and_expect_tx(8192u);
#pragma unroll
    for (uint32_t k_iter = 0u; k_iter < kPreB; ++k_iter) {
      load_a(stage_idx, kb_begin + k_iter);
      smem.full_barriers[stage_idx].arrive_and_expect_tx(ab_tx);
      advance();
    }
    for (uint32_t k_iter = kPreB; k_iter < 16u; ++k_iter) {
      uint32_t const kb = kb_begin + k_iter;
      smem.empty_barriers[stage_idx].wait(phase ^ 1u);
      load_a(stage_idx, kb);
      load_b(stage_idx, kb);
      smem.full_barriers[stage_idx].arrive_and_expect_tx(ab_tx);
      advance();
    }
  } else if (warp_idx == 1u) {
    auto const make_desc = [](cute::UMMA::LayoutType const layout, void const* const ptr, uint32_t const sbo) {
      cute::UMMA::SmemDescriptor d{};
      d.version_ = 1u;
      d.layout_type_ = static_cast<uint8_t>(layout);
      d.start_address_ = static_cast<uint16_t>(cute::cast_smem_ptr_to_uint(ptr) >> 4);
      d.stride_byte_offset_ = sbo >> 4;
      return d;
    };
    auto instr_desc = cute::UMMA::
        make_instr_desc_block_scaled<E4M3, E4M3, float, cutlass::float_ue8m0_t, UMMA_M, UMMA_N, kMajorK, kMajorK>();
    auto sf_desc = make_desc(cute::UMMA::LayoutType::SWIZZLE_NONE, nullptr, 128u);
    auto a_desc = make_desc(cute::UMMA::LayoutType::SWIZZLE_128B, smem.a[0], 1024u);
    auto b_desc = make_desc(cute::UMMA::LayoutType::SWIZZLE_128B, smem.b[0], 1024u);
    uint32_t const a_desc_lo_lane =
        (lane_idx < kNumStages) ? (a_desc.lo + lane_idx * static_cast<uint32_t>(sizeof(smem.a[0])) / 16u) : 0u;
    uint32_t const b_desc_lo_lane =
        (lane_idx < kNumStages) ? (b_desc.lo + lane_idx * static_cast<uint32_t>(sizeof(smem.b[0])) / 16u) : 0u;

    smem.sf_ready_barrier.wait(0u);
    smem.sfb_tma_barrier.wait(0u);
    deep_gemm::ptx::tcgen05_after_thread_sync();

    for (uint32_t k_iter = 0u; k_iter < 16u; ++k_iter) {
      uint32_t const a_base_lo = deep_gemm::ptx::exchange(a_desc_lo_lane, stage_idx);
      uint32_t const b_base_lo = deep_gemm::ptx::exchange(b_desc_lo_lane, stage_idx);
      smem.full_barriers[stage_idx].wait(phase);
      deep_gemm::ptx::tcgen05_after_thread_sync();
      if (cute::elect_one_sync()) {
        sf_desc.start_address_ = static_cast<uint16_t>(cute::cast_smem_ptr_to_uint(smem.sfa_all[k_iter]) >> 4);
        cute::SM100_UTCCP_4x32dp128bit_1cta::copy(sf_desc, tmem_base + kTmemStartColOfSFA);
        sf_desc.start_address_ = static_cast<uint16_t>(cute::cast_smem_ptr_to_uint(smem.sfb_all[k_iter]) >> 4);
        cute::SM100_UTCCP_4x32dp128bit_1cta::copy(sf_desc, tmem_base + kTmemStartColOfSFB);
#pragma unroll
        for (uint32_t uk = 0u; uk < 4u; ++uk) {
          auto d = instr_desc;
          d.a_sf_id_ = uk;
          d.b_sf_id_ = uk;
          uint64_t const rt_desc = static_cast<uint64_t>(static_cast<uint32_t>(d)) << 32;
          a_desc.lo = a_base_lo + uk * 2u;
          b_desc.lo = b_base_lo + uk * 2u;
          deep_gemm::ptx::SM100_MMA_MXF8F6F4_SS::fma(
              b_desc,
              a_desc,
              tmem_base,
              (uk > 0u || k_iter > 0u) ? 1u : 0u,
              rt_desc,
              tmem_base + kTmemStartColOfSFB,
              tmem_base + kTmemStartColOfSFA);
        }
        deep_gemm::ptx::umma_arrive_no_elect(smem.empty_barriers[stage_idx]);
        if (k_iter == 15u) {
          deep_gemm::ptx::umma_arrive_no_elect(smem.tmem_full_barrier);
        }
      }
      __syncwarp();
      advance();
    }
  } else if (warp_idx == 2u) {
    smem.sfa_tma_barrier.wait(0u);
#pragma unroll
    for (uint32_t k_iter = 0u; k_iter < 16u; ++k_iter) {
      uint32_t* const smem_ptr = smem.sfa_all[k_iter];
      uint32_t vals[4];
#pragma unroll
      for (uint32_t i = 0u; i < 4u; ++i) {
        vals[i] = deep_gemm::ptx::ld_shared(smem_ptr + i * 32u + lane_idx);
      }
      __syncwarp();
      deep_gemm::ptx::st_shared(smem_ptr + lane_idx * 4u, vals[0], vals[1], vals[2], vals[3]);
    }
    cutlass::arch::fence_view_async_shared();
    __syncwarp();
    if (lane_idx == 0u) {
      smem.sf_ready_barrier.arrive();
    }
  }

  smem.tmem_full_barrier.wait(0u);
  deep_gemm::ptx::tcgen05_after_thread_sync();
  device::PDLTriggerSecondary<true>();

  uint32_t* const src_u32 = reinterpret_cast<uint32_t*>(smem.b);
  uint8_t* const epi_y_u8 = reinterpret_cast<uint8_t*>(smem.a);

  uint32_t const p_split = split_wg_rows(peer_m_start, peer_m_pad);
  uint32_t const p_end = (wg == 0u) ? p_split : peer_m_pad;
  for (uint32_t r = (wg == 1u) ? p_split : 0u; r < p_end;) {
    uint32_t const col = peer_m_start + r;
    if (((col & 7u) == 0u) && (r + 8u <= p_end)) {
      tmem_load_and_pack<8u>(tmem_base + col, r, n_local, src_u32);
      r += 8u;
    } else {
      tmem_load_and_pack<4u>(tmem_base + col, r, n_local, src_u32);
      r += 4u;
    }
  }

  cutlass::arch::fence_view_async_shared();
  __syncthreads();
  device::ptx::bar_cluster_wait_acquire();

  if (threadIdx.x == 0u && peer_m_count > 0u) {
    cp_async_bulk_cta_to_cluster(
        device::ptx::mapa_shared(smem.dst_buf, rank ^ 1u),
        device::ptx::to_shared(src_u32),
        device::ptx::mapa_shared(&smem.dsmem_bar, rank ^ 1u),
        peer_m_pad * 256u);
  }

  // Overlap own-half TMEM loads with the peer DSMEM transfer.
  static constexpr uint32_t kPreChunks = (BLOCK_M <= 32u) ? 2u : 3u;
  uint32_t pre_v[kPreChunks][8], pre_r[kPreChunks];
  uint8_t pre_w[kPreChunks];
  uint32_t n_pre = 0u;

  uint32_t const o_split = split_wg_rows(own_m_start, own_m_pad);
  uint32_t const o_end = (wg == 0u) ? o_split : own_m_pad;
  uint32_t r = (wg == 1u) ? o_split : 0u;
  auto const emit_quant = [&](uint32_t const* const v, uint32_t const r_off, uint32_t const w) {
    if (w == 8u) {
      quant_to_smem<8u>(v, r_off, n_local, w_in_wg, lane_idx, smem.dst_buf, epi_y_u8, smem.epi_sf);
    } else {
      quant_to_smem<4u>(v, r_off, n_local, w_in_wg, lane_idx, smem.dst_buf, epi_y_u8, smem.epi_sf);
    }
  };
#pragma unroll
  for (uint32_t c = 0u; c < kPreChunks; ++c) {
    if (r < o_end) {
      uint32_t const col = own_m_start + r;
      bool const w8 = ((col & 7u) == 0u) && (r + 8u <= o_end);
      pre_r[c] = r;
      pre_w[c] = w8 ? 8u : 4u;
      if (w8) {
        tmem_load<8u>(tmem_base + col, pre_v[c]);
      } else {
        tmem_load<4u>(tmem_base + col, pre_v[c]);
      }
      r += pre_w[c];
      ++n_pre;
    }
  }
  if (n_pre > 0u) {
    cutlass::arch::fence_view_async_tmem_load();
  }
  if (own_m_count > 0u) {
    smem.dsmem_bar.wait(0u);
  }
  device::ptx::bar_cluster_arrive_release();
#pragma unroll
  for (uint32_t c = 0u; c < kPreChunks; ++c) {
    if (c < n_pre) {
      emit_quant(pre_v[c], pre_r[c], pre_w[c]);
    }
  }
  while (r < o_end) {
    uint32_t const col = own_m_start + r;
    bool const w8 = ((col & 7u) == 0u) && (r + 8u <= o_end);
    uint32_t v[8];
    if (w8) {
      tmem_load<8u>(tmem_base + col, v);
    } else {
      tmem_load<4u>(tmem_base + col, v);
    }
    cutlass::arch::fence_view_async_tmem_load();
    emit_quant(v, r, w8 ? 8u : 4u);
    r += w8 ? 8u : 4u;
  }
  __syncthreads();

  uint32_t const total_u4 = own_m_count * 8u;
  for (uint32_t i = threadIdx.x; i < total_u4; i += 256u) {
    uint32_t const row = i >> 3, c16 = (i & 7u) * 16u, m = own_m_start + row;
    *reinterpret_cast<uint4*>(y_out + static_cast<int64_t>(m) * 8192 + static_cast<int64_t>(tile_id) * 128 + c16) =
        *reinterpret_cast<uint4 const*>(epi_y_u8 + row * 128u + c16);
  }

  if (warp_idx == 1u) {
    deep_gemm::ptx::Allocator1Sm().free(tmem_base, kNumTmemCols);
  } else if (warp_idx == 0u) {
    for (uint32_t row = lane_idx; row < own_m_count; row += 32u) {
      uint32_t const m = own_m_start + row;
      uint32_t const packed =
          static_cast<uint32_t>(smem.epi_sf[row][0]) | (static_cast<uint32_t>(smem.epi_sf[row][1]) << 8) |
          (static_cast<uint32_t>(smem.epi_sf[row][2]) << 16) | (static_cast<uint32_t>(smem.epi_sf[row][3]) << 24);
      y_sf_out[(static_cast<int64_t>(tile_id) * 32 + (m & 31u)) * 4 + (m >> 5)] = packed;
    }
    if (rank == 1u) {
      for (uint32_t m = shape_m + lane_idx; m < 128u; m += 32u) {
        y_sf_out[(static_cast<int64_t>(tile_id) * 32 + (m & 31u)) * 4 + (m >> 5)] = 0u;
      }
    }
  }

  device::ptx::bar_cluster_wait_acquire();
#endif
}

template <uint32_t BLOCK_M, uint32_t kNumStages>
static inline void launch_kernel(
    tvm::ffi::TensorView const& o_fp8,
    tvm::ffi::TensorView const& o_s,
    tvm::ffi::TensorView const& w_fp8,
    tvm::ffi::TensorView const& w_sf_t,
    tvm::ffi::TensorView const& y_out,
    tvm::ffi::TensorView const& y_sf_out,
    DLDevice const device,
    bool const use_pdl) {
  using host::tma::make_map;
  using host::tma::TensorMapParams;
  constexpr TensorMapParams kSwz128{.swizzle = CU_TENSOR_MAP_SWIZZLE_128B};
  auto const to_desc = [](CUtensorMap const& map) {
    static_assert(sizeof(cute::TmaDescriptor) == sizeof(CUtensorMap));
    cute::TmaDescriptor desc{};
    std::memcpy(&desc, &map, sizeof(CUtensorMap));
    return desc;
  };
  cuuint64_t const m64 = static_cast<cuuint64_t>(o_fp8.size(0));
  auto const d_a = to_desc(make_map(
      o_fp8.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      {cuuint64_t{4096u}, m64, cuuint64_t{8u}},
      {static_cast<cuuint64_t>(o_fp8.stride(0)), static_cast<cuuint64_t>(o_fp8.stride(1))},
      {128u, BLOCK_M, 1u},
      kSwz128));
  auto const d_b = to_desc(make_map(
      w_fp8.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      {cuuint64_t{4096u}, cuuint64_t{1024u}, cuuint64_t{8u}},
      {static_cast<cuuint64_t>(w_fp8.stride(1)), static_cast<cuuint64_t>(w_fp8.stride(0))},
      {128u, 128u, 1u},
      kSwz128));
  auto const d_sfa = to_desc(make_map(
      o_s.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_INT32,
      {m64, cuuint64_t{32u}, cuuint64_t{8u}},
      {static_cast<cuuint64_t>(o_s.stride(2)) * 4u, static_cast<cuuint64_t>(o_s.stride(1)) * 4u},
      {128u, 16u, 1u}));
  auto const d_sfb = to_desc(make_map(
      w_sf_t.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_INT32,
      {cuuint64_t{1024u}, cuuint64_t{32u}, cuuint64_t{8u}},
      {static_cast<cuuint64_t>(w_sf_t.stride(2)) * 4u, static_cast<cuuint64_t>(w_sf_t.stride(0)) * 4u},
      {128u, 16u, 1u}));

  constexpr uint32_t kSmemBytes = static_cast<uint32_t>(sizeof(SmemStorage<BLOCK_M, kNumStages>));
  static_assert(kSmemBytes <= 232448u, "SMEM exceeds SM103 227 KB limit");
  constexpr auto fn = woa_sk2_mxfp8_kernel<BLOCK_M, kNumStages>;
  host::runtime::set_max_dynamic_smem_per_device<fn>(device, kSmemBytes);

  host::LaunchKernel(dim3(128u, 1u, 1u), dim3(256u, 1u, 1u), device, kSmemBytes)
      .config({.use_pdl = use_pdl, .cluster_dim = dim3{2u, 1u, 1u}})(
          fn,
          static_cast<uint32_t>(o_fp8.size(0)),
          static_cast<uint8_t*>(y_out.data_ptr()),
          static_cast<uint32_t*>(y_sf_out.data_ptr()),
          d_a,
          d_b,
          d_sfa,
          d_sfb);
}

}  // namespace sglang::wo_a_einsum_sm103

namespace sglang {

inline void wo_a_einsum_sm103_run(
    tvm::ffi::TensorView o_fp8,
    tvm::ffi::TensorView o_s,
    tvm::ffi::TensorView w_fp8,
    tvm::ffi::TensorView w_sf_t,
    tvm::ffi::TensorView y_out,
    tvm::ffi::TensorView y_sf_out,
    bool const use_pdl) {
  using namespace host;
  using wo_a_einsum_sm103::launch_kernel;

  SymbolicSize M{"num_tokens"}, o_s0{"o_s0"}, o_s1{"o_s1"}, os_s0{"os_s0"}, os_s1{"os_s1"}, os_s2{"os_s2"};
  SymbolicSize w_s0{"w_s0"}, w_s1{"w_s1"}, ws_s0{"ws_s0"}, ws_s2{"ws_s2"};
  SymbolicDevice dev;
  dev.set_options<kDLCUDA>();

  TensorMatcher({M, 8, 4096}).with_strides({o_s0, o_s1, 1}).with_dtype<fp8_e4m3_t>().with_device(dev).verify(o_fp8);
  TensorMatcher({M, 8, 32}).with_strides({os_s0, os_s1, os_s2}).with_dtype<int32_t>().with_device(dev).verify(o_s);
  TensorMatcher({8, 1024, 4096}).with_strides({w_s0, w_s1, 1}).with_dtype<fp8_e4m3_t>().with_device(dev).verify(w_fp8);
  TensorMatcher({8, 1024, 32}).with_strides({ws_s0, 1, ws_s2}).with_dtype<int32_t>().with_device(dev).verify(w_sf_t);
  TensorMatcher({M, 8192}).with_dtype<fp8_e4m3_t>().with_device(dev).verify(y_out);
  TensorMatcher({1, 64, 32, 4}).with_dtype<int32_t>().with_device(dev).verify(y_sf_out);

  int64_t const m = M.unwrap();
  DLDevice const device = dev.unwrap();
  auto const is_16b = [](void const* const p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; };
  CHECK_HOST(m >= 1 && m <= 128) << "wo_a_einsum_sm103 requires 1 <= M <= 128, got " << m;
  CHECK_HOST(
      o_s0.unwrap() > 0 && o_s1.unwrap() >= 4096 && ((o_s0.unwrap() | o_s1.unwrap()) & 15) == 0 &&
      is_16b(o_fp8.data_ptr()))
      << "invalid o_fp8";
  CHECK_HOST(
      os_s0.unwrap() == 1 && os_s2.unwrap() >= m && os_s1.unwrap() >= m &&
      ((os_s2.unwrap() | os_s1.unwrap()) & 3) == 0 && is_16b(o_s.data_ptr()))
      << "invalid o_s";
  CHECK_HOST(
      w_s0.unwrap() > 0 && w_s1.unwrap() >= 4096 && ((w_s0.unwrap() | w_s1.unwrap()) & 15) == 0 &&
      is_16b(w_fp8.data_ptr()))
      << "invalid w_fp8";
  CHECK_HOST(
      ws_s0.unwrap() >= 32 * ws_s2.unwrap() && ws_s2.unwrap() >= 1024 && ((ws_s0.unwrap() | ws_s2.unwrap()) & 3) == 0 &&
      is_16b(w_sf_t.data_ptr()))
      << "invalid w_sf_t";
  CHECK_HOST(is_16b(y_out.data_ptr())) << "y_out must be 16B-aligned";

  auto const run = [&]<uint32_t BM, uint32_t S>() {
    launch_kernel<BM, S>(o_fp8, o_s, w_fp8, w_sf_t, y_out, y_sf_out, device, use_pdl);
  };
  if (m <= 32) {
    run.template operator()<32u, 9u>();
  } else if (m <= 64) {
    run.template operator()<64u, 7u>();
  } else if (m <= 96) {
    run.template operator()<96u, 7u>();
  } else {
    run.template operator()<128u, 6u>();
  }
}

}  // namespace sglang
