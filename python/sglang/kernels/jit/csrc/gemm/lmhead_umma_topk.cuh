// Fused lm_head UMMA (tcgen05.mma) + block-level Top-K epilogue for SM100/SM103:
// Computes top-K candidates per tile directly from TMEM registers without writing
// the full [N, V] logits matrix to global memory. Uses 2-stage TMEM double buffering
// (2 * 256 = 512 TMEM cols) and streaming kChunk=16 register loads (zero register spill).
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

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>

namespace sglang {

namespace device::lmhead_umma_topk {

using tcgen05 = ptx::TCGen05<1>;

inline constexpr uint32_t BLOCK_K = 64;
inline constexpr uint32_t UMMA_K = 16;

enum Role { WARP_TMA = 0, WARP_MMA = 1, WARP_EPI_START = 2 };
inline constexpr uint32_t kNumThreads = (WARP_EPI_START + 4) * 32;

template <uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t kNumStages>
struct MMATrait {
  static_assert((BLOCK_M == 64 || BLOCK_M == 128) && BLOCK_N % 16 == 0 && BLOCK_N <= 256);
  static constexpr uint32_t kChunk = 16;
  static constexpr uint32_t kWTileBytes = BLOCK_N * BLOCK_K * 2;
  static constexpr uint32_t kXTileBytes = BLOCK_M * BLOCK_K * 2;
  static constexpr uint32_t kTmemBufCols = std::max(32u, std::bit_ceil(BLOCK_N));
  static constexpr uint32_t kTmemTotalCols = kTmemBufCols * 2;  // 2x double-buffered TMEM (<= 512)
  static_assert(kTmemTotalCols <= 512);
  static_assert(kWTileBytes % 1024 == 0 && kXTileBytes % 1024 == 0);
};

template <uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t kNumStages>
struct MMASmem {
  using Trait = MMATrait<BLOCK_M, BLOCK_N, kNumStages>;
  uint8_t w[kNumStages][Trait::kWTileBytes];
  uint8_t x[kNumStages][Trait::kXTileBytes];
  uint64_t full_bar[kNumStages];
  uint64_t empty_bar[kNumStages];
  uint64_t acc_full[2];
  uint64_t acc_empty[2];
  uint32_t tmem_base;
};

__device__ __forceinline__ bool better_cand(float va, int32_t ia, float vb, int32_t ib) {
  return (va > vb) || (va == vb && ia < ib);
}

template <uint32_t TOP_K>
__device__ __forceinline__ void insert_topk(
    float top_v[TOP_K], int32_t top_i[TOP_K], float& min_v, int32_t& min_i, uint32_t& min_pos, float v, int32_t id) {
  if (!better_cand(v, id, min_v, min_i)) return;
  top_v[min_pos] = v;
  top_i[min_pos] = id;
  float mv = top_v[0];
  int32_t mi = top_i[0];
  uint32_t mp = 0;
#pragma unroll
  for (uint32_t j = 1; j < TOP_K; ++j) {
    if (better_cand(mv, mi, top_v[j], top_i[j])) {
      mv = top_v[j];
      mi = top_i[j];
      mp = j;
    }
  }
  min_v = mv;
  min_i = mi;
  min_pos = mp;
}

template <uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t kNumStages, uint32_t TOP_K, bool kUsePDL>
__global__ void __launch_bounds__(kNumThreads, 1) lmhead_umma_topk_kernel(
    const __grid_constant__ CUtensorMap map_w,
    const __grid_constant__ CUtensorMap map_x,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    const uint32_t n_rows,
    const uint32_t num_org,
    const uint32_t num_k_blocks,
    const uint32_t num_tiles) {
  using Trait = MMATrait<BLOCK_M, BLOCK_N, kNumStages>;
  using Smem = MMASmem<BLOCK_M, BLOCK_N, kNumStages>;
  constexpr uint32_t kChunk = Trait::kChunk;
  constexpr uint32_t kQuadRows = BLOCK_M / 4;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  auto& smem = *reinterpret_cast<Smem*>(smem_raw);

  const auto warp_id = warp::reduce_max(threadIdx.x / 32);
  const auto lane_id = threadIdx.x % 32;
  const uint32_t active_epi_warps = (n_rows + kQuadRows - 1) / kQuadRows;

  if (warp_id == WARP_TMA) {
    if (warp::elect_one_lane()) {
      ptx::prefetch_tensormap(&map_w);
      ptx::prefetch_tensormap(&map_x);
      for (uint32_t s = 0; s < kNumStages; ++s) {
        ptx::mbar_init(&smem.full_bar[s], 1);
        ptx::mbar_init(&smem.empty_bar[s], 1);
      }
      for (uint32_t b = 0; b < 2; ++b) {
        ptx::mbar_init(&smem.acc_full[b], 1);
        ptx::mbar_init(&smem.acc_empty[b], active_epi_warps);
      }
      ptx::fence_barrier_init();
    }
  } else if (warp_id == WARP_MMA) {
    tcgen05::alloc(&smem.tmem_base, Trait::kTmemTotalCols);
    tcgen05::fence_before_thread_sync();
  }
  __syncthreads();

  if (warp_id == WARP_TMA) {
    if (warp::elect_one_lane()) {
      PDLWaitPrimary<kUsePDL>();
      const auto policy = ptx::createpolicy_evict_first();
      uint32_t stage = 0, phase = 0;
      for (uint32_t tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const auto row0 = tile * BLOCK_N;
        for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
          ptx::mbar_wait_parity(&smem.empty_bar[stage], phase ^ 1);
          ptx::mbar_arrive_expect_tx(&smem.full_bar[stage], Trait::kWTileBytes + Trait::kXTileBytes);
          const auto k = static_cast<int32_t>(kb * BLOCK_K);
          ptx::cp_async_bulk_tensor_2d_hint(
              smem.w[stage], &map_w, k, static_cast<int32_t>(row0), &smem.full_bar[stage], policy);
          ptx::cp_async_bulk_tensor_2d(smem.x[stage], &map_x, k, 0, &smem.full_bar[stage]);
          if (++stage == kNumStages) {
            stage = 0;
            phase ^= 1;
          }
        }
      }
    }
  } else if (warp_id == WARP_MMA) {
    if (warp::elect_one_lane()) {
      const auto tmem_base0 = smem.tmem_base;
      const auto idesc = tcgen05::make_instr_desc_bf16<BLOCK_M, BLOCK_N>().bits;
      const auto desc_w = tcgen05::make_desc_kmajor_sw128(smem.w[0]);
      const auto desc_x = tcgen05::make_desc_kmajor_sw128(smem.x[0]);
      uint32_t stage = 0, phase = 0;
      uint32_t acc_empty_phase[2] = {0, 0};
      for (uint32_t tile = blockIdx.x, iter = 0; tile < num_tiles; tile += gridDim.x, ++iter) {
        const uint32_t buf = iter & 1u;
        if (iter >= 2) {
          ptx::mbar_wait_parity(&smem.acc_empty[buf], acc_empty_phase[buf]);
          acc_empty_phase[buf] ^= 1u;
        }
        const auto tmem_base = tmem_base0 + buf * Trait::kTmemBufCols;
        for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
          ptx::mbar_wait_parity(&smem.full_bar[stage], phase);
          tcgen05::fence_after_thread_sync();
#pragma unroll
          for (uint32_t k = 0; k < BLOCK_K / UMMA_K; ++k) {
            const auto dw = desc_w.advance_bytes(stage * Trait::kWTileBytes + k * UMMA_K * 2);
            const auto dx = desc_x.advance_bytes(stage * Trait::kXTileBytes + k * UMMA_K * 2);
            tcgen05::mma_f16_ss(tmem_base, dx.bits, dw.bits, idesc, (kb | k) != 0 ? 1u : 0u);
          }
          tcgen05::commit(&smem.empty_bar[stage]);
          if (++stage == kNumStages) {
            stage = 0;
            phase ^= 1;
          }
        }
        tcgen05::commit(&smem.acc_full[buf]);
      }
    }
  } else {
    // IMPORTANT: warp w reads TMEM lane quadrant w % 4 (matches lmhead_umma.cuh!).
    const auto quad = warp_id % 4;
    if (quad * kQuadRows < n_rows) {
      const auto n = quad * kQuadRows + lane_id;
      const bool valid_row = (lane_id < kQuadRows && n < n_rows);
      float top_v[TOP_K];
      int32_t top_i[TOP_K];
#pragma unroll
      for (uint32_t j = 0; j < TOP_K; ++j) {
        top_v[j] = -INFINITY;
        top_i[j] = INT32_MAX;
      }
      float min_v = -INFINITY;
      int32_t min_i = INT32_MAX;
      uint32_t min_pos = 0;

      uint32_t acc_full_phase[2] = {0, 0};
      const auto tmem_base0 = smem.tmem_base;
      for (uint32_t tile = blockIdx.x, iter = 0; tile < num_tiles; tile += gridDim.x, ++iter) {
        const uint32_t buf = iter & 1u;
        ptx::mbar_wait_parity(&smem.acc_full[buf], acc_full_phase[buf]);
        acc_full_phase[buf] ^= 1u;
        tcgen05::fence_after_thread_sync();
        const auto tmem_addr = tmem_base0 + buf * Trait::kTmemBufCols + ((quad * 32) << 16);
        const uint32_t row0 = tile * BLOCK_N;

        // Stream kChunk=16 logits at a time from TMEM -> zero register spilling!
        for (uint32_t c = 0; c < BLOCK_N / kChunk; ++c) {
          float acc[kChunk];
          tcgen05::ld_32x32b<kChunk>(tmem_addr + c * kChunk, acc);
          tcgen05::wait_ld();
          if (valid_row) {
            const uint32_t base_id = row0 + c * kChunk;
            if (base_id < num_org) {
              const uint32_t lim = min(kChunk, num_org - base_id);
#pragma unroll
              for (uint32_t i = 0; i < kChunk; ++i) {
                if (i < lim) {
                  const float v = __bfloat162float(__float2bfloat16_rn(acc[i]));
                  // Rank NaNs above +inf by marking their IDs negative. Keep the
                  // ordinary value/ID comparison in both selection loops.
                  const int32_t id = static_cast<int32_t>(base_id + i);
                  const bool nan = isnan(v);
                  insert_topk<TOP_K>(
                      top_v, top_i, min_v, min_i, min_pos, nan ? INFINITY : v, nan ? INT32_MIN + id : id);
                }
              }
            }
          }
        }
        tcgen05::fence_before_thread_sync();
        __syncwarp();
        if (warp::elect_one_lane()) {
          ptx::mbar_arrive(&smem.acc_empty[buf]);
        }
      }

      if (valid_row) {
        const auto base = (static_cast<int64_t>(n) * gridDim.x + blockIdx.x) * TOP_K;
#pragma unroll
        for (uint32_t j = 0; j < TOP_K; ++j) {
          out_vals[base + j] = top_v[j];
          out_ids[base + j] = top_i[j];
        }
      }
    }
  }

  __syncthreads();
  if (warp_id == WARP_MMA) {
    tcgen05::fence_after_thread_sync();
    tcgen05::dealloc(smem.tmem_base, Trait::kTmemTotalCols);
  }
}

template <uint32_t TOP_K, uint32_t THREADS>
__global__ void merge_topk_kernel(
    const float* __restrict__ cand_vals,
    const int32_t* __restrict__ cand_ids,
    bf16_t* __restrict__ out_vals,
    int64_t* __restrict__ out_ids,
    const uint32_t num_cands) {
  const uint32_t row = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const float* rv = cand_vals + static_cast<int64_t>(row) * num_cands;
  const int32_t* ri = cand_ids + static_cast<int64_t>(row) * num_cands;

  constexpr uint32_t MAX_PER_THREAD = 16;
  float lv[MAX_PER_THREAD];
  int32_t li[MAX_PER_THREAD];
  uint32_t cnt = 0;
  for (uint32_t idx = tid; idx < num_cands; idx += THREADS) {
    lv[cnt] = rv[idx];
    li[cnt] = ri[idx];
    ++cnt;
  }

  __shared__ float smem_v[THREADS / 32];
  __shared__ int32_t smem_i[THREADS / 32];
  __shared__ float out_v_s[TOP_K];
  __shared__ int32_t out_i_s[TOP_K];

  const uint32_t warp_id = tid / 32;
  const uint32_t lane_id = tid % 32;

  for (uint32_t k = 0; k < TOP_K; ++k) {
    float bv = -INFINITY;
    int32_t bi = INT32_MAX;
    uint32_t bpos = MAX_PER_THREAD;
    for (uint32_t j = 0; j < cnt; ++j) {
      if (better_cand(lv[j], li[j], bv, bi)) {
        bv = lv[j];
        bi = li[j];
        bpos = j;
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      float ov = __shfl_down_sync(0xffffffff, bv, offset);
      int32_t oi = __shfl_down_sync(0xffffffff, bi, offset);
      if (better_cand(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane_id == 0) {
      smem_v[warp_id] = bv;
      smem_i[warp_id] = bi;
    }
    __syncthreads();
    if (warp_id == 0) {
      float wv = (lane_id < THREADS / 32) ? smem_v[lane_id] : -INFINITY;
      int32_t wi = (lane_id < THREADS / 32) ? smem_i[lane_id] : INT32_MAX;
#pragma unroll
      for (int offset = (THREADS / 64); offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, wv, offset);
        int32_t oi = __shfl_down_sync(0xffffffff, wi, offset);
        if (better_cand(ov, oi, wv, wi)) {
          wv = ov;
          wi = oi;
        }
      }
      if (lane_id == 0) {
        out_v_s[k] = wv;
        out_i_s[k] = wi;
      }
    }
    __syncthreads();
    const int32_t win_id = out_i_s[k];
    if (bpos < cnt && li[bpos] == win_id) {
      lv[bpos] = -INFINITY;
      li[bpos] = INT32_MAX;
    }
  }

  if (tid < TOP_K) {
    const int32_t id = out_i_s[tid];
    const auto dst = static_cast<int64_t>(row) * TOP_K + tid;
    out_vals[dst] = __float2bfloat16_rn(id < 0 ? NAN : out_v_s[tid]);
    out_ids[dst] = id & INT32_MAX;
  }
}

}  // namespace device::lmhead_umma_topk

template <uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t kNumStages, uint32_t TOP_K, bool kUsePDL>
struct LMHeadUMMATopKKernel {
  static constexpr auto kernel =
      device::lmhead_umma_topk::lmhead_umma_topk_kernel<BLOCK_M, BLOCK_N, kNumStages, TOP_K, kUsePDL>;
  static constexpr auto merge_kernel = device::lmhead_umma_topk::merge_topk_kernel<TOP_K, 256>;

  static void
  run(tvm::ffi::TensorView x,
      tvm::ffi::TensorView w,
      tvm::ffi::TensorView tmp_vals,
      tvm::ffi::TensorView tmp_ids,
      tvm::ffi::TensorView out_vals,
      tvm::ffi::TensorView out_ids,
      int64_t num_org,
      int64_t grid_ctas) {
    using namespace host;
    using namespace device::lmhead_umma_topk;
    using Trait = MMATrait<BLOCK_M, BLOCK_N, kNumStages>;
    constexpr uint32_t kSmemBytes = sizeof(MMASmem<BLOCK_M, BLOCK_N, kNumStages>);
    auto N = SymbolicSize{"num_rows"};
    auto K = SymbolicSize{"hidden"};
    auto W = SymbolicSize{"out_features"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({N, K}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(x);
    TensorMatcher({W, K}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(w);
    const auto n = static_cast<uint32_t>(N.unwrap());
    const auto k = static_cast<uint64_t>(K.unwrap());
    const auto w_rows = static_cast<uint32_t>(W.unwrap());
    if (n == 0) return;
    const uint32_t num_tiles = div_ceil(w_rows, BLOCK_N);
    const uint32_t ctas = std::min<uint32_t>(num_tiles, static_cast<uint32_t>(grid_ctas));
    const auto make_map = [k](const void* base, uint64_t rows, uint32_t box_rows) {
      return tma::make_map(
          base,
          CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
          {k, rows},
          {k * sizeof(bf16_t)},
          {BLOCK_K, box_rows},
          {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});
    };
    const auto map_w = make_map(w.data_ptr(), w_rows, BLOCK_N);
    const auto map_x = make_map(x.data_ptr(), n, BLOCK_M);
    runtime::set_max_dynamic_smem_per_device<kernel>(device_.unwrap(), kSmemBytes);
    LaunchKernel(ctas, kNumThreads, device_.unwrap(), kSmemBytes)
        .config({.use_pdl = kUsePDL})(
            kernel,
            map_w,
            map_x,
            static_cast<float*>(tmp_vals.data_ptr()),
            static_cast<int32_t*>(tmp_ids.data_ptr()),
            n,
            static_cast<uint32_t>(num_org),
            static_cast<uint32_t>(k / BLOCK_K),
            num_tiles);
    LaunchKernel(n, 256, device_.unwrap())(
        merge_kernel,
        static_cast<const float*>(tmp_vals.data_ptr()),
        static_cast<const int32_t*>(tmp_ids.data_ptr()),
        static_cast<bf16_t*>(out_vals.data_ptr()),
        static_cast<int64_t*>(out_ids.data_ptr()),
        ctas * TOP_K);
  }
};

}  // namespace sglang
