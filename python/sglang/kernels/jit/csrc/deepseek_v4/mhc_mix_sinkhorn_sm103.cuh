// SM103a mHC projection (BF16 compensated TMA/UMMA GEMM) and Sinkhorn reduction.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>
#include <sgl_kernel/ptx/mma.cuh>
#include <sgl_kernel/ptx/tcgen05.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>

namespace sglang {

namespace mhc_mix_sm103 {

using tcgen05 = device::ptx::TCGen05<1>;

constexpr int32_t kHidden = 20480;
constexpr int32_t kSlices = 128;
constexpr int32_t kPerSlice = kHidden / kSlices;
constexpr int32_t kPaddedStride = kPerSlice + 8;
constexpr int32_t kSingleTileMaxRows = 256;
constexpr int32_t kMaxRows = 2048;
constexpr int32_t kGemmWarps = 6;
constexpr int32_t kReduceWarps = 16;
constexpr uint32_t kWBytes = static_cast<uint32_t>(48 * kPaddedStride * 2);
constexpr uint32_t kSmemWBytes = (kWBytes + 127u) & ~127u;

SGL_DEVICE float rcp_fast(float const x) {
  float out;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

SGL_DEVICE float ld_global_cg(float const* const ptr) {
  float val;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(ptr));
  return val;
}

SGL_DEVICE void ldmatrix_x2(void const* const smem_ptr, uint32_t (&r)[2]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(device::ptx::to_shared(smem_ptr)));
}

SGL_DEVICE void cp_async_commit_group() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int32_t kPendingGroups>
SGL_DEVICE void cp_async_wait_group() {
  asm volatile("cp.async.wait_group %0;" ::"n"(kPendingGroups) : "memory");
}

__global__ void __launch_bounds__(kGemmWarps * 32, 2) hc_gemm_tma_kernel(
    uint16_t const* __restrict__ const x_ptr,
    uint16_t const* __restrict__ const w_packed,
    float* __restrict__ const out_ptr,
    int32_t const m) {
  extern __shared__ uint8_t smem_raw[];
  uint64_t* const mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint16_t* const smem_w = reinterpret_cast<uint16_t*>(smem_raw + 128);
  uint16_t* const smem_x = reinterpret_cast<uint16_t*>(smem_raw + 128 + kSmemWBytes);

  int32_t const slice = static_cast<int32_t>(blockIdx.x);
  int32_t const tid = static_cast<int32_t>(threadIdx.x);
  int32_t const warp = tid >> 5;
  int32_t const lane = tid & 31;
  int32_t const m_pad = ((m + 15) / 16) * 16;

  // Overlap static weight TMA prefetch with any preceding PDL primary kernel.
  if (tid == 0) {
    device::ptx::mbar_init(mbar, 1u);
    device::ptx::fence_barrier_init();
    device::ptx::mbar_arrive_expect_tx(mbar, kWBytes);
    uint16_t const* const w_src = w_packed + static_cast<int64_t>(slice) * (48 * kPaddedStride);
    device::ptx::cp_async_bulk_g2s(smem_w, w_src, kWBytes, mbar);
  }

  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();

  constexpr int32_t kVecsPerRow = kPerSlice / 8;
  constexpr int32_t kNumThreads = kGemmWarps * 32;
  int32_t const total_vecs = m * kVecsPerRow;
  int32_t const k_offset = slice * kPerSlice;
  for (int32_t idx = tid; idx < total_vecs; idx += kNumThreads) {
    int32_t const row = idx / kVecsPerRow;
    int32_t const col = (idx - row * kVecsPerRow) * 8;
    uint16_t const* const src = x_ptr + static_cast<int64_t>(row) * kHidden + k_offset + col;
    device::ptx::cp_async_16B(smem_x + row * kPaddedStride + col, src);
  }

  int32_t const pad_vecs = (m_pad - m) * kVecsPerRow;
  for (int32_t idx = tid; idx < pad_vecs; idx += kNumThreads) {
    int32_t const row = m + idx / kVecsPerRow;
    int32_t const col = (idx - (row - m) * kVecsPerRow) * 8;
    *reinterpret_cast<uint4*>(smem_x + row * kPaddedStride + col) = make_uint4(0u, 0u, 0u, 0u);
  }

  device::ptx::cp_async_wait_all();
  if (tid == 0) {
    device::ptx::mbar_wait_parity(mbar, 0u);
  }
  __syncthreads();

  int32_t const m_tiles = m_pad / 16;
  int32_t const r0 = lane >> 2;
  int32_t const r1 = r0 + 8;
  int32_t const c0_idx = (lane & 3) * 2;
  int32_t const ld_row_a = lane & 15;
  int32_t const ld_col_a = (lane >> 4) * 8;
  int32_t const ld_row_b = lane & 7;
  int32_t const ld_col_b = ((lane >> 3) & 1) * 8;

  for (int32_t mt = warp; mt < m_tiles; mt += kGemmWarps) {
    int32_t const m0 = mt * 16;
    float h[3][4] = {};
    float ml[3][4] = {};
    float2 sq0 = make_float2(0.0f, 0.0f);
    float2 sq1 = make_float2(0.0f, 0.0f);

#pragma unroll
    for (int32_t kt = 0; kt < kPerSlice; kt += 16) {
      uint32_t a[4];
      device::ptx::ldmatrix_x4(smem_x + (m0 + ld_row_a) * kPaddedStride + kt + ld_col_a, a);

      float2 const v0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&a[0]));
      float2 const v1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&a[2]));
      float2 const v2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&a[1]));
      float2 const v3 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&a[3]));
      sq0 = device::math::fma_f32x2(v0, v0, sq0);
      sq0 = device::math::fma_f32x2(v1, v1, sq0);
      sq1 = device::math::fma_f32x2(v2, v2, sq1);
      sq1 = device::math::fma_f32x2(v3, v3, sq1);

#pragma unroll
      for (int32_t n = 0; n < 3; ++n) {
        uint32_t b[2];
        ldmatrix_x2(smem_w + (n * 8 + ld_row_b) * kPaddedStride + kt + ld_col_b, b);
        device::ptx::mma_m16n8k16_bf16(h[n], a, b);
      }
#pragma unroll
      for (int32_t n = 0; n < 3; ++n) {
        uint32_t b[2];
        ldmatrix_x2(smem_w + (24 + n * 8 + ld_row_b) * kPaddedStride + kt + ld_col_b, b);
        device::ptx::mma_m16n8k16_bf16(ml[n], a, b);
      }
    }

    float sq_r0 = sq0.x + sq0.y;
    float sq_r1 = sq1.x + sq1.y;
    sq_r0 += __shfl_xor_sync(0xffffffffu, sq_r0, 1);
    sq_r0 += __shfl_xor_sync(0xffffffffu, sq_r0, 2);
    sq_r1 += __shfl_xor_sync(0xffffffffu, sq_r1, 1);
    sq_r1 += __shfl_xor_sync(0xffffffffu, sq_r1, 2);

    auto store_row = [&](int32_t const row_idx, int32_t const acc_off, float const sq_val) {
      if (row_idx >= m) {
        return;
      }
      float* const dst = out_ptr + (static_cast<int64_t>(row_idx) * kSlices + slice) * 32;
#pragma unroll
      for (int32_t n = 0; n < 3; ++n) {
        *reinterpret_cast<float2*>(dst + c0_idx + n * 8) =
            make_float2(h[n][acc_off + 0] + ml[n][acc_off + 0], h[n][acc_off + 1] + ml[n][acc_off + 1]);
      }
      if ((lane & 3) == 0) {
        dst[24] = sq_val;
      }
    };
    store_row(m0 + r0, 0, sq_r0);
    store_row(m0 + r1, 2, sq_r1);
  }
}

template <int32_t kTileM>
constexpr std::size_t tiled_gemm_smem_bytes() {
  constexpr uint32_t kSmemXStageBytes = (static_cast<uint32_t>(kTileM * kPaddedStride * 2) + 127u) & ~127u;
  return static_cast<std::size_t>(128u + 2u * kSmemWBytes + 2u * kSmemXStageBytes);
}

template <int32_t kTileM, int32_t kSlicesPerCta, bool kEarlyPdl, bool kEvictFirst>
__global__ void __launch_bounds__((kTileM / 16) * 32, (kTileM == 64) ? 3 : ((kTileM == 96) ? 2 : 1))
    hc_gemm_tma_tiled_kernel(
        uint16_t const* __restrict__ const x_ptr,
        uint16_t const* __restrict__ const w_packed,
        float* __restrict__ const out_ptr,
        int32_t const m) {
  static_assert(kTileM % 16 == 0);
  static_assert(kSlices % kSlicesPerCta == 0);
  constexpr int32_t kSplits = kSlices / kSlicesPerCta;
  constexpr int32_t kTileWarps = kTileM / 16;
  constexpr int32_t kNumThreads = kTileWarps * 32;
  constexpr int32_t kVecsPerRow = kPerSlice / 8;
  constexpr int32_t kItersPerThread = (kTileM * kVecsPerRow) / kNumThreads;
  static_assert((kTileM * kVecsPerRow) % kNumThreads == 0);
  constexpr uint32_t kSmemXStageBytes = (static_cast<uint32_t>(kTileM * kPaddedStride * 2) + 127u) & ~127u;

  extern __shared__ uint8_t smem_raw[];
  uint64_t* const mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint16_t* const smem_w[2] = {
      reinterpret_cast<uint16_t*>(smem_raw + 128),
      reinterpret_cast<uint16_t*>(smem_raw + 128 + kSmemWBytes),
  };
  uint16_t* const smem_x[2] = {
      reinterpret_cast<uint16_t*>(smem_raw + 128 + 2u * kSmemWBytes),
      reinterpret_cast<uint16_t*>(smem_raw + 128 + 2u * kSmemWBytes + kSmemXStageBytes),
  };

  int32_t const split_idx = static_cast<int32_t>(blockIdx.x);
  int32_t const m_block = static_cast<int32_t>(blockIdx.y);
  int32_t const tid = static_cast<int32_t>(threadIdx.x);
  int32_t const warp = tid >> 5;
  int32_t const lane = tid & 31;

  int32_t const m_base = m_block * kTileM;
  int32_t const rows_in_tile = (m - m_base < kTileM) ? (m - m_base) : kTileM;
  int32_t const slice_start = split_idx * kSlicesPerCta;

  if (tid == 0) {
    device::ptx::mbar_init(&mbar[0], 1u);
    device::ptx::mbar_init(&mbar[1], 1u);
    device::ptx::fence_barrier_init();
    device::ptx::mbar_arrive_expect_tx(&mbar[0], kWBytes);
    uint16_t const* const w_src0 = w_packed + static_cast<int64_t>(slice_start) * (48 * kPaddedStride);
    device::ptx::cp_async_bulk_g2s(smem_w[0], w_src0, kWBytes, &mbar[0]);
  }

  if (rows_in_tile < kTileM) {
    int32_t const pad_vecs = (kTileM - rows_in_tile) * kVecsPerRow;
    for (int32_t idx = tid; idx < pad_vecs; idx += kNumThreads) {
      int32_t const row = rows_in_tile + idx / kVecsPerRow;
      int32_t const col = (idx - (row - rows_in_tile) * kVecsPerRow) * 8;
      *reinterpret_cast<uint4*>(smem_x[0] + row * kPaddedStride + col) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(smem_x[1] + row * kPaddedStride + col) = make_uint4(0u, 0u, 0u, 0u);
    }
  }

  uint64_t l2_policy = 0u;
  if constexpr (kEvictFirst) {
    l2_policy = device::ptx::createpolicy_evict_first();
  }

  int32_t const base_row = tid / kVecsPerRow;
  int32_t const base_col_vec = tid - base_row * kVecsPerRow;
  constexpr int32_t kRowStep = kNumThreads / kVecsPerRow;
  constexpr int32_t kColStep = kNumThreads - kRowStep * kVecsPerRow;

  auto load_x_stage = [&](uint16_t* const dst_smem, int32_t const slice_idx) {
    uint16_t const* const x_slice_base = x_ptr + static_cast<int64_t>(m_base) * kHidden + slice_idx * kPerSlice;
    int32_t row = base_row;
    int32_t col_v = base_col_vec;
    if (rows_in_tile == kTileM) {
#pragma unroll
      for (int32_t it = 0; it < kItersPerThread; ++it) {
        int32_t const col = col_v * 8;
        uint16_t const* const src = x_slice_base + static_cast<int64_t>(row) * kHidden + col;
        if constexpr (kEvictFirst) {
          device::ptx::cp_async_16B_hint(dst_smem + row * kPaddedStride + col, src, l2_policy);
        } else {
          device::ptx::cp_async_16B(dst_smem + row * kPaddedStride + col, src);
        }
        row += kRowStep;
        col_v += kColStep;
        if (col_v >= kVecsPerRow) {
          col_v -= kVecsPerRow;
          row += 1;
        }
      }
    } else {
#pragma unroll
      for (int32_t it = 0; it < kItersPerThread; ++it) {
        if (row < rows_in_tile) {
          int32_t const col = col_v * 8;
          uint16_t const* const src = x_slice_base + static_cast<int64_t>(row) * kHidden + col;
          if constexpr (kEvictFirst) {
            device::ptx::cp_async_16B_hint(dst_smem + row * kPaddedStride + col, src, l2_policy);
          } else {
            device::ptx::cp_async_16B(dst_smem + row * kPaddedStride + col, src);
          }
        }
        row += kRowStep;
        col_v += kColStep;
        if (col_v >= kVecsPerRow) {
          col_v -= kVecsPerRow;
          row += 1;
        }
      }
    }
  };

  device::PDLWaitPrimary<true>();
  if constexpr (kEarlyPdl) {
    device::PDLTriggerSecondary<true>();
  }

  load_x_stage(smem_x[0], slice_start);
  cp_async_commit_group();

  int32_t const m0 = warp * 16;
  bool const warp_active = (m0 < rows_in_tile);
  int32_t const ld_row_a = lane & 15;
  int32_t const ld_col_a = (lane >> 4) * 8;
  int32_t const ld_row_b = lane & 7;
  int32_t const ld_col_b = ((lane >> 3) & 1) * 8;

  float h[3][4] = {};
  float ml[3][4] = {};
  float2 sq0 = make_float2(0.0f, 0.0f);
  float2 sq1 = make_float2(0.0f, 0.0f);

  uint32_t parity[2] = {0u, 0u};

  for (int32_t local_s = 0; local_s < kSlicesPerCta; ++local_s) {
    int32_t const cur = local_s & 1;
    int32_t const nxt = cur ^ 1;

    if (local_s + 1 < kSlicesPerCta) {
      int32_t const next_slice = slice_start + local_s + 1;
      if (tid == 0) {
        device::ptx::mbar_arrive_expect_tx(&mbar[nxt], kWBytes);
        uint16_t const* const w_src = w_packed + static_cast<int64_t>(next_slice) * (48 * kPaddedStride);
        device::ptx::cp_async_bulk_g2s(smem_w[nxt], w_src, kWBytes, &mbar[nxt]);
      }
      load_x_stage(smem_x[nxt], next_slice);
      cp_async_commit_group();
      cp_async_wait_group<1>();
    } else {
      cp_async_wait_group<0>();
    }

    if (tid == 0) {
      device::ptx::mbar_wait_parity(&mbar[cur], parity[cur]);
    }
    parity[cur] ^= 1u;
    __syncthreads();

    if (warp_active) {
      uint16_t const* const cur_x = smem_x[cur] + (m0 + ld_row_a) * kPaddedStride + ld_col_a;
      uint16_t const* const cur_w = smem_w[cur] + ld_row_b * kPaddedStride + ld_col_b;
#pragma unroll
      for (int32_t kt = 0; kt < kPerSlice; kt += 16) {
        uint32_t a[4];
        device::ptx::ldmatrix_x4(cur_x + kt, a);

        float2 const v0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&a[0]));
        float2 const v1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&a[2]));
        float2 const v2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&a[1]));
        float2 const v3 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&a[3]));
        sq0 = device::math::fma_f32x2(v0, v0, sq0);
        sq0 = device::math::fma_f32x2(v1, v1, sq0);
        sq1 = device::math::fma_f32x2(v2, v2, sq1);
        sq1 = device::math::fma_f32x2(v3, v3, sq1);

#pragma unroll
        for (int32_t n = 0; n < 3; ++n) {
          uint32_t b[2];
          ldmatrix_x2(cur_w + n * 8 * kPaddedStride + kt, b);
          device::ptx::mma_m16n8k16_bf16(h[n], a, b);
        }
#pragma unroll
        for (int32_t n = 0; n < 3; ++n) {
          uint32_t b[2];
          ldmatrix_x2(cur_w + (24 + n * 8) * kPaddedStride + kt, b);
          device::ptx::mma_m16n8k16_bf16(ml[n], a, b);
        }
      }
    }

    if (local_s + 2 < kSlicesPerCta) {
      __syncthreads();
    }
  }

  if constexpr (!kEarlyPdl) {
    device::PDLTriggerSecondary<true>();
  }

  if (!warp_active) {
    return;
  }

  int32_t const r0 = lane >> 2;
  int32_t const r1 = r0 + 8;
  int32_t const c0_idx = (lane & 3) * 2;

  float sq_r0 = sq0.x + sq0.y;
  float sq_r1 = sq1.x + sq1.y;
  sq_r0 += __shfl_xor_sync(0xffffffffu, sq_r0, 1);
  sq_r0 += __shfl_xor_sync(0xffffffffu, sq_r0, 2);
  sq_r1 += __shfl_xor_sync(0xffffffffu, sq_r1, 1);
  sq_r1 += __shfl_xor_sync(0xffffffffu, sq_r1, 2);

  auto store_row = [&](int32_t const local_row, int32_t const acc_off, float const sq_val) {
    int32_t const row_idx = m_base + local_row;
    if (row_idx >= m) {
      return;
    }
    float* const dst = out_ptr + (static_cast<int64_t>(row_idx) * kSplits + split_idx) * 32;
#pragma unroll
    for (int32_t n = 0; n < 3; ++n) {
      *reinterpret_cast<float2*>(dst + c0_idx + n * 8) =
          make_float2(h[n][acc_off + 0] + ml[n][acc_off + 0], h[n][acc_off + 1] + ml[n][acc_off + 1]);
    }
    if ((lane & 3) == 0) {
      dst[24] = sq_val;
    }
  };
  store_row(m0 + r0, 0, sq_r0);
  store_row(m0 + r1, 2, sq_r1);
}

// SM103a tcgen05 BF16x3 UMMA kernel (BLOCK_K=64, 2D TMA SWIZZLE_128B) with overlapped row-sq warps.
constexpr uint32_t kUmmaBlockK = 64u;
constexpr uint32_t kUmmaK = 16u;
constexpr uint32_t kUmmaTotalKBlocks = static_cast<uint32_t>(kHidden) / kUmmaBlockK;
constexpr uint32_t kUmmaThreads = 6u * 32u;  // warps 0..3: SQ/epilogue, 4: TMA, 5: MMA

template <uint32_t kBlockM, uint32_t kBlockN, uint32_t kNumStages>
struct UmmaSmem {
  static constexpr uint32_t kXTileBytes = kBlockM * kUmmaBlockK * 2u;
  static constexpr uint32_t kWTileBytes = kBlockN * kUmmaBlockK * 2u;
  static constexpr uint32_t kTmemCols = 128u;
  static_assert(kXTileBytes % 1024u == 0u && kWTileBytes % 1024u == 0u);

  uint8_t x[kNumStages][kXTileBytes];
  uint8_t w_hi[kNumStages][kWTileBytes];
  uint8_t w_mid[kNumStages][kWTileBytes];
  uint8_t w_lo[kNumStages][kWTileBytes];
  uint64_t full_bar[kNumStages];
  uint64_t mma_empty_bar[kNumStages];
  uint64_t sq_empty_bar[kNumStages];
  uint64_t acc_full;
  uint32_t tmem_base;
};

template <uint32_t kBlockM, uint32_t kBlockN, uint32_t kNumStages, int32_t kSplits, bool kSwapGrid>
__global__ void __launch_bounds__(kUmmaThreads, 2) hc_gemm_umma_kernel(
    __grid_constant__ CUtensorMap const map_x,
    __grid_constant__ CUtensorMap const map_w_hi,
    __grid_constant__ CUtensorMap const map_w_mid,
    __grid_constant__ CUtensorMap const map_w_lo,
    float* __restrict__ const out_ptr,
    int32_t const m) {
  static_assert(kBlockM == 64u || kBlockM == 128u);
  static_assert(kUmmaTotalKBlocks % static_cast<uint32_t>(kSplits) == 0u);
  using Smem = UmmaSmem<kBlockM, kBlockN, kNumStages>;
  constexpr uint32_t kNumKBlocks = kUmmaTotalKBlocks / static_cast<uint32_t>(kSplits);
  constexpr uint32_t kTxBytes = Smem::kXTileBytes + 3u * Smem::kWTileBytes;

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  Smem& smem = *reinterpret_cast<Smem*>(smem_raw);

  uint32_t const warp_id = static_cast<uint32_t>(threadIdx.x >> 5);
  uint32_t const lane_id = static_cast<uint32_t>(threadIdx.x & 31);
  int32_t const split_idx = static_cast<int32_t>(kSwapGrid ? blockIdx.y : blockIdx.x);
  int32_t const m_base = static_cast<int32_t>(kSwapGrid ? blockIdx.x : blockIdx.y) * static_cast<int32_t>(kBlockM);
  uint32_t const k_block_start = static_cast<uint32_t>(split_idx) * kNumKBlocks;

  if (warp_id == 4u) {
    if (device::warp::elect_one_lane()) {
      device::ptx::prefetch_tensormap(&map_x);
      device::ptx::prefetch_tensormap(&map_w_hi);
      device::ptx::prefetch_tensormap(&map_w_mid);
      device::ptx::prefetch_tensormap(&map_w_lo);
#pragma unroll
      for (uint32_t s = 0u; s < kNumStages; ++s) {
        device::ptx::mbar_init(&smem.full_bar[s], 1u);
        device::ptx::mbar_init(&smem.mma_empty_bar[s], 1u);
        device::ptx::mbar_init(&smem.sq_empty_bar[s], 128u);
      }
      device::ptx::mbar_init(&smem.acc_full, 1u);
      device::ptx::fence_barrier_init();
    }
  } else if (warp_id == 5u) {
    tcgen05::alloc(&smem.tmem_base, Smem::kTmemCols);
    tcgen05::relinquish_alloc_permit();
    tcgen05::fence_before_thread_sync();
  }
  __syncthreads();

  if (warp_id == 4u) {
    if (device::warp::elect_one_lane()) {
      device::PDLWaitPrimary<true>();
      uint64_t const policy = device::ptx::createpolicy_evict_first();
      uint32_t stage = 0u;
      uint32_t phase = 0u;
      for (uint32_t kb = 0u; kb < kNumKBlocks; ++kb) {
        if (kb >= kNumStages) {
          device::ptx::mbar_wait_parity(&smem.mma_empty_bar[stage], phase ^ 1u);
          device::ptx::mbar_wait_parity(&smem.sq_empty_bar[stage], phase ^ 1u);
          device::ptx::fence_proxy_async_shared();
        }
        device::ptx::mbar_arrive_expect_tx(&smem.full_bar[stage], kTxBytes);
        int32_t const k_coord = static_cast<int32_t>((k_block_start + kb) * kUmmaBlockK);
        device::ptx::cp_async_bulk_tensor_2d_hint(
            smem.x[stage], &map_x, k_coord, m_base, &smem.full_bar[stage], policy);
        device::ptx::cp_async_bulk_tensor_2d(smem.w_hi[stage], &map_w_hi, k_coord, 0, &smem.full_bar[stage]);
        device::ptx::cp_async_bulk_tensor_2d(smem.w_mid[stage], &map_w_mid, k_coord, 0, &smem.full_bar[stage]);
        device::ptx::cp_async_bulk_tensor_2d(smem.w_lo[stage], &map_w_lo, k_coord, 0, &smem.full_bar[stage]);
        if (++stage == kNumStages) {
          stage = 0u;
          phase ^= 1u;
        }
      }
      device::PDLTriggerSecondary<true>();
    }
  } else if (warp_id == 5u) {
    tcgen05::fence_after_thread_sync();
    uint32_t const tmem_base = smem.tmem_base;
    if (device::warp::elect_one_lane()) {
      uint32_t const idesc = tcgen05::make_instr_desc_bf16<kBlockM, kBlockN>().bits;
      auto const desc_x = tcgen05::make_desc_kmajor_sw128(smem.x[0]);
      auto const desc_wh = tcgen05::make_desc_kmajor_sw128(smem.w_hi[0]);
      auto const desc_wm = tcgen05::make_desc_kmajor_sw128(smem.w_mid[0]);
      auto const desc_wl = tcgen05::make_desc_kmajor_sw128(smem.w_lo[0]);
      uint32_t stage = 0u;
      uint32_t phase = 0u;
      for (uint32_t kb = 0u; kb < kNumKBlocks; ++kb) {
        device::ptx::mbar_wait_parity(&smem.full_bar[stage], phase);
        tcgen05::fence_after_thread_sync();
#pragma unroll
        for (uint32_t k = 0u; k < kUmmaBlockK / kUmmaK; ++k) {
          auto const dx = desc_x.advance_bytes(stage * Smem::kXTileBytes + k * kUmmaK * 2u);
          auto const dwh = desc_wh.advance_bytes(stage * Smem::kWTileBytes + k * kUmmaK * 2u);
          auto const dwm = desc_wm.advance_bytes(stage * Smem::kWTileBytes + k * kUmmaK * 2u);
          auto const dwl = desc_wl.advance_bytes(stage * Smem::kWTileBytes + k * kUmmaK * 2u);
          uint32_t const accum = (kb | k) != 0u ? 1u : 0u;
          tcgen05::mma_f16_ss(tmem_base + 0u, dx.bits, dwh.bits, idesc, accum);
          tcgen05::mma_f16_ss(tmem_base + 32u, dx.bits, dwm.bits, idesc, accum);
          tcgen05::mma_f16_ss(tmem_base + 64u, dx.bits, dwl.bits, idesc, accum);
        }
        tcgen05::commit(&smem.mma_empty_bar[stage]);
        if (++stage == kNumStages) {
          stage = 0u;
          phase ^= 1u;
        }
      }
      tcgen05::commit(&smem.acc_full);
    }
  } else {
    // Warps 0..3 match TMEM lane quadrants 0..3.
    constexpr uint32_t kQuadRows = kBlockM / 4u;
    uint32_t const quad = warp_id;
    float2 sq0 = make_float2(0.0f, 0.0f);
    float2 sq1 = make_float2(0.0f, 0.0f);
    uint32_t stage = 0u;
    uint32_t phase = 0u;

    if constexpr (kBlockM == 128u) {
      uint32_t const row = quad * 32u + lane_id;
      for (uint32_t kb = 0u; kb < kNumKBlocks; ++kb) {
        device::ptx::mbar_wait_parity(&smem.full_bar[stage], phase);
#pragma unroll
        for (uint32_t c = 0u; c < 8u; ++c) {
          uint4 const v = *reinterpret_cast<uint4 const*>(smem.x[stage] + tcgen05::sw128_off(row, c));
          float2 const f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&v.x));
          float2 const f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&v.y));
          float2 const f2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&v.z));
          float2 const f3 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&v.w));
          sq0 = device::math::fma_f32x2(f0, f0, sq0);
          sq1 = device::math::fma_f32x2(f1, f1, sq1);
          sq0 = device::math::fma_f32x2(f2, f2, sq0);
          sq1 = device::math::fma_f32x2(f3, f3, sq1);
        }
        device::ptx::mbar_arrive(&smem.sq_empty_bar[stage]);
        if (++stage == kNumStages) {
          stage = 0u;
          phase ^= 1u;
        }
      }
    } else {
      uint32_t const row = quad * 16u + (lane_id & 15u);
      uint32_t const c_base = (lane_id >> 4) * 4u;
      for (uint32_t kb = 0u; kb < kNumKBlocks; ++kb) {
        device::ptx::mbar_wait_parity(&smem.full_bar[stage], phase);
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
          uint4 const v = *reinterpret_cast<uint4 const*>(smem.x[stage] + tcgen05::sw128_off(row, c_base + c));
          float2 const f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&v.x));
          float2 const f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&v.y));
          float2 const f2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&v.z));
          float2 const f3 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&v.w));
          sq0 = device::math::fma_f32x2(f0, f0, sq0);
          sq1 = device::math::fma_f32x2(f1, f1, sq1);
          sq0 = device::math::fma_f32x2(f2, f2, sq0);
          sq1 = device::math::fma_f32x2(f3, f3, sq1);
        }
        device::ptx::mbar_arrive(&smem.sq_empty_bar[stage]);
        if (++stage == kNumStages) {
          stage = 0u;
          phase ^= 1u;
        }
      }
    }

    float sq_val = (sq0.x + sq0.y) + (sq1.x + sq1.y);
    if constexpr (kBlockM == 64u) {
      sq_val += __shfl_xor_sync(0xffffffffu, sq_val, 16);
    }

    device::ptx::mbar_wait_parity(&smem.acc_full, 0u);
    tcgen05::fence_after_thread_sync();

    uint32_t const tmem_row = smem.tmem_base + ((quad * 32u) << 16);
    int32_t const global_row = m_base + static_cast<int32_t>(quad * kQuadRows + lane_id);
    bool const valid_row = (lane_id < kQuadRows) && (global_row < m);
    float* const dst = out_ptr + (static_cast<int64_t>(global_row) * kSplits + split_idx) * 32;

    float a0[16];
    float b0[16];
    tcgen05::ld_32x32b<16>(tmem_row + 0u, a0);
    tcgen05::ld_32x32b<16>(tmem_row + 32u, b0);
    tcgen05::wait_ld();
#pragma unroll
    for (int32_t i = 0; i < 16; ++i) {
      a0[i] += b0[i];
    }
    tcgen05::ld_32x32b<16>(tmem_row + 64u, b0);
    tcgen05::wait_ld();
#pragma unroll
    for (int32_t i = 0; i < 16; ++i) {
      a0[i] += b0[i];
    }
    if (valid_row) {
#pragma unroll
      for (int32_t c = 0; c < 4; ++c) {
        *reinterpret_cast<float4*>(dst + c * 4) =
            make_float4(a0[c * 4 + 0], a0[c * 4 + 1], a0[c * 4 + 2], a0[c * 4 + 3]);
      }
    }

    float a1[8];
    float b1[8];
    tcgen05::ld_32x32b<8>(tmem_row + 16u, a1);
    tcgen05::ld_32x32b<8>(tmem_row + 48u, b1);
    tcgen05::wait_ld();
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      a1[i] += b1[i];
    }
    tcgen05::ld_32x32b<8>(tmem_row + 80u, b1);
    tcgen05::wait_ld();
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      a1[i] += b1[i];
    }
    if (valid_row) {
      *reinterpret_cast<float4*>(dst + 16) = make_float4(a1[0], a1[1], a1[2], a1[3]);
      *reinterpret_cast<float4*>(dst + 20) = make_float4(a1[4], a1[5], a1[6], a1[7]);
      dst[24] = sq_val;
    }

    tcgen05::fence_before_thread_sync();
  }

  __syncthreads();
  if (warp_id == 5u) {
    tcgen05::fence_after_thread_sync();
    tcgen05::dealloc(smem.tmem_base, Smem::kTmemCols);
  }
}

SGL_DEVICE void warp_sinkhorn_epilogue(
    float const val,
    float const base_val,
    float const s_pre_raw,
    float const s_post_raw,
    float const s_comb_raw,
    float* __restrict__ const pre_out,
    float* __restrict__ const post_out,
    float* __restrict__ const comb_out,
    int32_t const row,
    int32_t const lane,
    float const inv_k,
    float const rms_eps,
    float const hc_eps) {
  float const sq = __shfl_sync(0xffffffffu, val, 24);
  float const inv_rms = rsqrtf(sq * inv_k + rms_eps);

  if (lane < 4) {
    float const logit = fmaf(val, s_pre_raw * inv_rms, base_val);
    pre_out[static_cast<int64_t>(row) * 4 + lane] = rcp_fast(1.0f + __expf(-logit)) + hc_eps;
  } else if (lane < 8) {
    float const logit = fmaf(val, s_post_raw * inv_rms, base_val);
    post_out[static_cast<int64_t>(row) * 4 + (lane - 4)] = 2.0f * rcp_fast(1.0f + __expf(-logit));
  }

  int32_t const src_lane = (lane & 15) + 8;
  float const comb_val = __shfl_sync(0xffffffffu, val, src_lane);
  float const comb_base = __shfl_sync(0xffffffffu, base_val, src_lane);
  float c = fmaf(comb_val, s_comb_raw * inv_rms, comb_base);

  // Match upstream 20-step Sinkhorn: initial row softmax + eps, col norm, then 19 (row, col) steps.
  float mx = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
  c = __expf(c - mx);

  float rs = c + __shfl_xor_sync(0xffffffffu, c, 1);
  rs += __shfl_xor_sync(0xffffffffu, rs, 2);
  c = fmaf(c, rcp_fast(rs), hc_eps);

  float cs = c + __shfl_xor_sync(0xffffffffu, c, 4);
  cs += __shfl_xor_sync(0xffffffffu, cs, 8);
  c *= rcp_fast(cs + hc_eps);

#pragma unroll
  for (int32_t it = 0; it < 19; ++it) {
    float rsum = c + __shfl_xor_sync(0xffffffffu, c, 1);
    rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
    c *= rcp_fast(rsum + hc_eps);

    float csum = c + __shfl_xor_sync(0xffffffffu, c, 4);
    csum += __shfl_xor_sync(0xffffffffu, csum, 8);
    c *= rcp_fast(csum + hc_eps);
  }

  if (lane < 16) {
    comb_out[static_cast<int64_t>(row) * 16 + lane] = c;
  }
}

__global__ void __launch_bounds__(kReduceWarps * 32) hc_reduce_sinkhorn_kernel(
    float const* __restrict__ const part,
    float const* __restrict__ const scale,
    float const* __restrict__ const base,
    float* __restrict__ const pre_out,
    float* __restrict__ const post_out,
    float* __restrict__ const comb_out,
    float const inv_k,
    float const rms_eps,
    float const hc_eps) {
  int32_t const row = static_cast<int32_t>(blockIdx.x);
  int32_t const tid = static_cast<int32_t>(threadIdx.x);
  int32_t const warp = tid >> 5;
  int32_t const lane = tid & 31;

  __shared__ float smem_red[kReduceWarps][32];

  float base_val = 0.0f;
  float s_pre_raw = 0.0f;
  float s_post_raw = 0.0f;
  float s_comb_raw = 0.0f;
  if (warp == 0) {
    if (lane < 24) {
      base_val = base[lane];
    }
    s_pre_raw = scale[0];
    s_post_raw = scale[1];
    s_comb_raw = scale[2];
  }

  device::PDLWaitPrimary<true>();

  float acc = 0.0f;
  if (lane < 25) {
    float const* const row_part = part + static_cast<int64_t>(row) * kSlices * 32;
#pragma unroll
    for (int32_t s = warp; s < kSlices; s += kReduceWarps) {
      acc += ld_global_cg(row_part + s * 32 + lane);
    }
  }
  smem_red[warp][lane] = acc;
  __syncthreads();

  if (warp == 0) {
    float val = 0.0f;
    if (lane < 25) {
#pragma unroll
      for (int32_t w = 0; w < kReduceWarps; ++w) {
        val += smem_red[w][lane];
      }
    }
    warp_sinkhorn_epilogue(
        val,
        base_val,
        s_pre_raw,
        s_post_raw,
        s_comb_raw,
        pre_out,
        post_out,
        comb_out,
        row,
        lane,
        inv_k,
        rms_eps,
        hc_eps);
  }

  device::PDLTriggerSecondary<true>();
}

template <int32_t kSplits, int32_t kRowsPerBlock>
__global__ void __launch_bounds__(kRowsPerBlock * 32) hc_reduce_sinkhorn_warp_kernel(
    float const* __restrict__ const part,
    float const* __restrict__ const scale,
    float const* __restrict__ const base,
    float* __restrict__ const pre_out,
    float* __restrict__ const post_out,
    float* __restrict__ const comb_out,
    int32_t const m,
    float const inv_k,
    float const rms_eps,
    float const hc_eps) {
  int32_t const tid = static_cast<int32_t>(threadIdx.x);
  int32_t const warp = tid >> 5;
  int32_t const lane = tid & 31;
  int32_t const row = static_cast<int32_t>(blockIdx.x) * kRowsPerBlock + warp;

  float const base_val = (lane < 24) ? base[lane] : 0.0f;
  float const s_pre_raw = scale[0];
  float const s_post_raw = scale[1];
  float const s_comb_raw = scale[2];

  device::PDLWaitPrimary<true>();

  if (row < m) {
    float val = 0.0f;
    if (lane < 25) {
      float const* const row_part = part + static_cast<int64_t>(row) * kSplits * 32;
#pragma unroll
      for (int32_t s = 0; s < kSplits; ++s) {
        val += ld_global_cg(row_part + s * 32 + lane);
      }
    }
    warp_sinkhorn_epilogue(
        val,
        base_val,
        s_pre_raw,
        s_post_raw,
        s_comb_raw,
        pre_out,
        post_out,
        comb_out,
        row,
        lane,
        inv_k,
        rms_eps,
        hc_eps);
  }

  device::PDLTriggerSecondary<true>();
}

inline int32_t select_tiled_splits_for_m(int32_t const m) {
  if (m <= kSingleTileMaxRows) {
    return kSlices;
  }
  return 32;
}

inline int32_t select_umma_splits_for_m(int32_t const m) {
  if (m <= 512) {
    return 32;
  }
  if (m <= 1024) {
    return 20;
  }
  return 16;
}

template <int32_t kTileM, int32_t kSlicesPerCta, bool kEarlyPdl, bool kEvictFirst>
inline void launch_tiled_pair(
    DLDevice const device,
    uint16_t const* const x_ptr,
    uint16_t const* const w_packed,
    float* const part_ptr,
    float const* const scale_ptr,
    float const* const base_ptr,
    float* const pre_ptr,
    float* const post_ptr,
    float* const comb_ptr,
    int32_t const m,
    float const inv_k,
    float const rms_eps,
    float const hc_eps) {
  constexpr int32_t kSplits = kSlices / kSlicesPerCta;
  constexpr int32_t kTileWarps = kTileM / 16;
  constexpr std::size_t kSmemBytes = tiled_gemm_smem_bytes<kTileM>();
  int32_t const grid_m = (m + kTileM - 1) / kTileM;

  host::runtime::set_max_dynamic_smem_per_device<
      hc_gemm_tma_tiled_kernel<kTileM, kSlicesPerCta, kEarlyPdl, kEvictFirst>>(device, kSmemBytes);

  host::LaunchKernel(
      dim3(static_cast<uint32_t>(kSplits), static_cast<uint32_t>(grid_m)),
      dim3(static_cast<uint32_t>(kTileWarps * 32)),
      device,
      kSmemBytes)
      .enable_pdl(true)(
          hc_gemm_tma_tiled_kernel<kTileM, kSlicesPerCta, kEarlyPdl, kEvictFirst>, x_ptr, w_packed, part_ptr, m);

  constexpr int32_t kRowsPerBlock = 4;
  int32_t const red_blocks = (m + kRowsPerBlock - 1) / kRowsPerBlock;
  host::LaunchKernel(dim3(static_cast<uint32_t>(red_blocks)), dim3(static_cast<uint32_t>(kRowsPerBlock * 32)), device)
      .enable_pdl(true)(
          hc_reduce_sinkhorn_warp_kernel<kSplits, kRowsPerBlock>,
          part_ptr,
          scale_ptr,
          base_ptr,
          pre_ptr,
          post_ptr,
          comb_ptr,
          m,
          inv_k,
          rms_eps,
          hc_eps);
}

template <uint32_t kBlockM, uint32_t kBlockN, uint32_t kNumStages, int32_t kSplits, bool kSwapGrid>
inline void launch_umma_pair(
    DLDevice const device,
    void const* const x_ptr,
    void const* const w_hi_ptr,
    void const* const w_mid_ptr,
    void const* const w_lo_ptr,
    float* const part_ptr,
    float const* const scale_ptr,
    float const* const base_ptr,
    float* const pre_ptr,
    float* const post_ptr,
    float* const comb_ptr,
    int32_t const m,
    float const inv_k,
    float const rms_eps,
    float const hc_eps) {
  using Smem = UmmaSmem<kBlockM, kBlockN, kNumStages>;
  constexpr std::size_t kSmemBytes = sizeof(Smem);
  auto const make_map = [](void const* const base, uint64_t const rows, uint32_t const box_rows) {
    return host::tma::make_map(
        base,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        {static_cast<uint64_t>(kHidden), rows},
        {static_cast<uint64_t>(kHidden) * sizeof(bf16_t)},
        {kUmmaBlockK, box_rows},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});
  };
  CUtensorMap const map_x = make_map(x_ptr, static_cast<uint64_t>(m), kBlockM);
  CUtensorMap const map_w_hi = make_map(w_hi_ptr, 24u, kBlockN);
  CUtensorMap const map_w_mid = make_map(w_mid_ptr, 24u, kBlockN);
  CUtensorMap const map_w_lo = make_map(w_lo_ptr, 24u, kBlockN);

  constexpr auto kernel = hc_gemm_umma_kernel<kBlockM, kBlockN, kNumStages, kSplits, kSwapGrid>;
  host::runtime::set_max_dynamic_smem_per_device<kernel>(device, kSmemBytes);

  int32_t const grid_m = (m + static_cast<int32_t>(kBlockM) - 1) / static_cast<int32_t>(kBlockM);
  dim3 const grid = kSwapGrid ? dim3(static_cast<uint32_t>(grid_m), static_cast<uint32_t>(kSplits))
                              : dim3(static_cast<uint32_t>(kSplits), static_cast<uint32_t>(grid_m));
  host::LaunchKernel(grid, dim3(kUmmaThreads), device, kSmemBytes)
      .enable_pdl(true)(kernel, map_x, map_w_hi, map_w_mid, map_w_lo, part_ptr, m);

  constexpr int32_t kRowsPerBlock = 4;
  int32_t const red_blocks = (m + kRowsPerBlock - 1) / kRowsPerBlock;
  host::LaunchKernel(dim3(static_cast<uint32_t>(red_blocks)), dim3(static_cast<uint32_t>(kRowsPerBlock * 32)), device)
      .enable_pdl(true)(
          hc_reduce_sinkhorn_warp_kernel<kSplits, kRowsPerBlock>,
          part_ptr,
          scale_ptr,
          base_ptr,
          pre_ptr,
          post_ptr,
          comb_ptr,
          m,
          inv_k,
          rms_eps,
          hc_eps);
}

}  // namespace mhc_mix_sm103

struct MhcMixSinkhornSm103 {
  static void run_gemm_tma_and_reduce(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView w_packed,
      tvm::ffi::TensorView part_buf,
      tvm::ffi::TensorView scale,
      tvm::ffi::TensorView base,
      tvm::ffi::TensorView pre_out,
      tvm::ffi::TensorView post_out,
      tvm::ffi::TensorView comb_out,
      float const inv_k,
      float const rms_eps,
      float const hc_eps) {
    using namespace host;
    using namespace mhc_mix_sm103;

    auto m_sym = SymbolicSize{"num_tokens"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    TensorMatcher({m_sym, kHidden}).with_dtype<bf16_t>().with_device(dev).verify(x);
    TensorMatcher({kSlices, 48, kPaddedStride}).with_dtype<bf16_t>().with_device(dev).verify(w_packed);
    TensorMatcher({3}).with_dtype<float>().with_device(dev).verify(scale);
    TensorMatcher({24}).with_dtype<float>().with_device(dev).verify(base);
    TensorMatcher({m_sym, 4}).with_dtype<float>().with_device(dev).verify(pre_out).verify(post_out);
    TensorMatcher({m_sym, 4, 4}).with_dtype<float>().with_device(dev).verify(comb_out);

    int64_t const m64 = m_sym.unwrap();
    if (m64 == 0) {
      return;
    }
    RuntimeCheck(m64 <= kMaxRows, "MhcMixSinkhornSm103 TMA GEMM requires num_tokens <= 2048");
    int32_t const m = static_cast<int32_t>(m64);
    int32_t const k_splits = select_tiled_splits_for_m(m);

    TensorMatcher({-1, k_splits, 32}).with_dtype<float>().with_device(dev).verify(part_buf);
    RuntimeCheck(part_buf.size(0) >= m64, "part_buf must have at least num_tokens rows");
    for (void const* const ptr :
         {x.data_ptr(), w_packed.data_ptr(), pre_out.data_ptr(), post_out.data_ptr(), comb_out.data_ptr()}) {
      CHECK_HOST(reinterpret_cast<uintptr_t>(ptr) % 16 == 0) << "tensor pointers must be 16-byte aligned";
    }

    DLDevice const device = dev.unwrap();
    uint16_t const* const x_ptr = static_cast<uint16_t const*>(x.data_ptr());
    uint16_t const* const w_ptr = static_cast<uint16_t const*>(w_packed.data_ptr());
    float* const part_ptr = static_cast<float*>(part_buf.data_ptr());
    float const* const scale_ptr = static_cast<float const*>(scale.data_ptr());
    float const* const base_ptr = static_cast<float const*>(base.data_ptr());
    float* const pre_ptr = static_cast<float*>(pre_out.data_ptr());
    float* const post_ptr = static_cast<float*>(post_out.data_ptr());
    float* const comb_ptr = static_cast<float*>(comb_out.data_ptr());

    if (m <= kSingleTileMaxRows) {
      int32_t const m_pad = ((m + 15) / 16) * 16;
      std::size_t const smem_bytes =
          static_cast<std::size_t>(128u + kSmemWBytes + static_cast<uint32_t>(m_pad * kPaddedStride * 2));
      constexpr std::size_t kMaxSmemBytes =
          static_cast<std::size_t>(128u + kSmemWBytes + static_cast<uint32_t>(kSingleTileMaxRows * kPaddedStride * 2));

      host::runtime::set_max_dynamic_smem_per_device<hc_gemm_tma_kernel>(device, kMaxSmemBytes);

      LaunchKernel(
          dim3(static_cast<uint32_t>(kSlices)), dim3(static_cast<uint32_t>(kGemmWarps * 32)), device, smem_bytes)
          .enable_pdl(true)(hc_gemm_tma_kernel, x_ptr, w_ptr, part_ptr, m);

      LaunchKernel(dim3(static_cast<uint32_t>(m)), dim3(static_cast<uint32_t>(kReduceWarps * 32)), device)
          .enable_pdl(true)(
              hc_reduce_sinkhorn_kernel,
              part_ptr,
              scale_ptr,
              base_ptr,
              pre_ptr,
              post_ptr,
              comb_ptr,
              inv_k,
              rms_eps,
              hc_eps);
      return;
    }

    launch_tiled_pair<64, 4, false, true>(
        device, x_ptr, w_ptr, part_ptr, scale_ptr, base_ptr, pre_ptr, post_ptr, comb_ptr, m, inv_k, rms_eps, hc_eps);
  }

  static void run_gemm_umma_and_reduce(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView w_hi,
      tvm::ffi::TensorView w_mid,
      tvm::ffi::TensorView w_lo,
      tvm::ffi::TensorView part_buf,
      tvm::ffi::TensorView scale,
      tvm::ffi::TensorView base,
      tvm::ffi::TensorView pre_out,
      tvm::ffi::TensorView post_out,
      tvm::ffi::TensorView comb_out,
      float const inv_k,
      float const rms_eps,
      float const hc_eps) {
    using namespace host;
    using namespace mhc_mix_sm103;

    auto m_sym = SymbolicSize{"num_tokens"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    TensorMatcher({m_sym, kHidden}).with_dtype<bf16_t>().with_device(dev).verify(x);
    TensorMatcher({24, kHidden}).with_dtype<bf16_t>().with_device(dev).verify(w_hi).verify(w_mid).verify(w_lo);
    TensorMatcher({3}).with_dtype<float>().with_device(dev).verify(scale);
    TensorMatcher({24}).with_dtype<float>().with_device(dev).verify(base);
    TensorMatcher({m_sym, 4}).with_dtype<float>().with_device(dev).verify(pre_out).verify(post_out);
    TensorMatcher({m_sym, 4, 4}).with_dtype<float>().with_device(dev).verify(comb_out);

    int64_t const m64 = m_sym.unwrap();
    if (m64 == 0) {
      return;
    }
    RuntimeCheck(m64 <= kMaxRows, "MhcMixSinkhornSm103 UMMA GEMM requires num_tokens <= 2048");
    int32_t const m = static_cast<int32_t>(m64);
    int32_t const k_splits = select_umma_splits_for_m(m);

    TensorMatcher({-1, k_splits, 32}).with_dtype<float>().with_device(dev).verify(part_buf);
    RuntimeCheck(part_buf.size(0) >= m64, "part_buf must have at least num_tokens rows");
    for (void const* const ptr : {
             x.data_ptr(),
             w_hi.data_ptr(),
             w_mid.data_ptr(),
             w_lo.data_ptr(),
             pre_out.data_ptr(),
             post_out.data_ptr(),
             comb_out.data_ptr(),
         }) {
      CHECK_HOST(reinterpret_cast<uintptr_t>(ptr) % 16 == 0) << "tensor pointers must be 16-byte aligned";
    }

    DLDevice const device = dev.unwrap();
    float* const part_ptr = static_cast<float*>(part_buf.data_ptr());
    float const* const scale_ptr = static_cast<float const*>(scale.data_ptr());
    float const* const base_ptr = static_cast<float const*>(base.data_ptr());
    float* const pre_ptr = static_cast<float*>(pre_out.data_ptr());
    float* const post_ptr = static_cast<float*>(post_out.data_ptr());
    float* const comb_ptr = static_cast<float*>(comb_out.data_ptr());

    if (m <= 512) {
      launch_umma_pair<64u, 24u, 4u, 32, false>(
          device,
          x.data_ptr(),
          w_hi.data_ptr(),
          w_mid.data_ptr(),
          w_lo.data_ptr(),
          part_ptr,
          scale_ptr,
          base_ptr,
          pre_ptr,
          post_ptr,
          comb_ptr,
          m,
          inv_k,
          rms_eps,
          hc_eps);
    } else if (m <= 1024) {
      launch_umma_pair<64u, 24u, 4u, 20, true>(
          device,
          x.data_ptr(),
          w_hi.data_ptr(),
          w_mid.data_ptr(),
          w_lo.data_ptr(),
          part_ptr,
          scale_ptr,
          base_ptr,
          pre_ptr,
          post_ptr,
          comb_ptr,
          m,
          inv_k,
          rms_eps,
          hc_eps);
    } else if (m <= 1536) {
      launch_umma_pair<64u, 24u, 4u, 16, false>(
          device,
          x.data_ptr(),
          w_hi.data_ptr(),
          w_mid.data_ptr(),
          w_lo.data_ptr(),
          part_ptr,
          scale_ptr,
          base_ptr,
          pre_ptr,
          post_ptr,
          comb_ptr,
          m,
          inv_k,
          rms_eps,
          hc_eps);
    } else {
      launch_umma_pair<128u, 32u, 4u, 16, false>(
          device,
          x.data_ptr(),
          w_hi.data_ptr(),
          w_mid.data_ptr(),
          w_lo.data_ptr(),
          part_ptr,
          scale_ptr,
          base_ptr,
          pre_ptr,
          post_ptr,
          comb_ptr,
          m,
          inv_k,
          rms_eps,
          hc_eps);
    }
  }
};

}  // namespace sglang
