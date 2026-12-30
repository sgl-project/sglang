#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/distributed/communicator.cuh>
#include <sgl_kernel/distributed/ptx.cuh>
#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>
#include <sgl_kernel/ptx/tcgen05.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/stl.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <cstdint>
#include <utility>

namespace sglang {

namespace device::ptx {

// Runtime warp-group register-budget reallocation: widen the epilogue's
// per-thread budget (so it holds a larger primary array without spilling) by
// narrowing the mainloop warps, which need few registers.
//
// Both forms are `.sync.aligned`: all 128 threads of the issuing warp-group
// must execute the SAME instruction with the SAME N, from a warp-group
// boundary (issuing from only one warp of the group hangs). N in [24, 256],
// multiple of 8, per thread; the CTA total must satisfy
// sum(warp_group_threads * N) <= 64512 (the safe allocatable cap on B100/B300
// after ~1024 reserved regs). Caller owns the budgeting — there is no
// compile-time check, since N per warp-group is orthogonal.
//
// This pays only for ASYMMETRIC budgets that ptxas cannot infer from the
// source. For a symmetric cap, `__launch_bounds__(NUM_THREADS, 1)` is cleaner
// and measured faster on B100/B300.
template <int N>
SGL_DEVICE void setmaxnreg_dec() {
  static_assert(N >= 24 && N <= 256, "setmaxnreg N must be in [24, 256]");
  static_assert((N & 7) == 0, "setmaxnreg N must be a multiple of 8");
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(N));
}

template <int N>
SGL_DEVICE void setmaxnreg_inc() {
  static_assert(N >= 24 && N <= 256, "setmaxnreg N must be in [24, 256]");
  static_assert((N & 7) == 0, "setmaxnreg N must be a multiple of 8");
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(N));
}

}  // namespace device::ptx

struct AttnResTMAParams {
  const bf16_t* __restrict__ prefix_sum;  // [T, H]
  const bf16_t* __restrict__ bank;        // [T, NB_total, H]
  const bf16_t* __restrict__ cw;          // [H] score norm * proj weight
  const bf16_t* __restrict__ ow;          // [H] out norm weight
  bf16_t* __restrict__ out;               // [T, H]
  // Fused bank write (nullptr = off): per-token destination of the prefix
  // row snapshot, bank row nvb (strided by stride_bm like the read rows).
  // The kernel never reads row nvb, so the write races with nothing.
  bf16_t* __restrict__ prefix_dst;
  // Optional fused NVLS reduce-scatter / wave-pipelined pull AR fields.
  const uint8_t* input_mc;
  const bf16_t* residual;
  bf16_t* prefix_out;
  uint8_t* prefix_mc;  // multicast VA of full [T, H] prefix_out (may alias input_mc in-place)
  device::distributed::Semaphore* sem_local;
  device::distributed::Semaphore* sem_mc;
  uint8_t* output_mc;
  uint32_t* scratch;  // rank-local [>=128] u32 workspace for wave-pipelined pull AR
  uint32_t world_size;
  uint32_t rank;
  uint32_t token_start;         // first global token index (direct AG)
  uint32_t num_ar_blocks;       // Role-A NVLS pull CTA count (wave-pipelined pull AR)
  uint32_t num_macros;          // number of macro-waves (1..8)
  uint32_t macro_wave_ends[8];  // exclusive wave end index of each macro-wave
  int64_t stride_bm;            // bank stride along T (in elements)
  float eps;
  uint32_t num_tokens;
};

template <int64_t kDim_, uint32_t kNumBankRows_, uint32_t kChunkRows_, uint32_t kConsumerRegs_ = 0>
struct KimiK3AttnResTrait {
 public:
  static constexpr int64_t kDim = kDim_;
  static constexpr int64_t kTile = 1024;               // one warp-group-wide 16B sweep
  static constexpr uint32_t kNumRows = kNumBankRows_;  // bank rows; +1 prefix row
  static constexpr uint32_t kChunkRows = kChunkRows_;  // rows per chunk (one pull pair per chunk)
  // Chunk slots in the smem ring. Frozen at 2 (double buffering): 1 stalls
  // the producer behind the consumers (~10% slower), >2 gains nothing and
  // costs smem at small T.
  static constexpr uint32_t kNumStages = 2;
  static constexpr uint32_t kNumChunks = host::div_ceil(kNumRows + 1, kChunkRows);
  static constexpr uint32_t kNumConsumerWarps = 8;
  static constexpr uint32_t kConsumerRegs = kConsumerRegs_;
  static constexpr uint32_t kProducerRegs = 40;
  static constexpr uint32_t kNumProducerWarps = kConsumerRegs > 0 ? 4 : 1;
  static constexpr uint32_t kNumWarps = kNumConsumerWarps + kNumProducerWarps;
  static constexpr uint32_t kNumThreads = kNumWarps * device::kWarpThreads;
  static constexpr uint32_t kNumConsumerThreads = kNumConsumerWarps * device::kWarpThreads;
  static_assert(
      kConsumerRegs == 0 || (kConsumerRegs % 8 == 0 && 24 <= kConsumerRegs && kConsumerRegs <= 256 &&
                             2 * kConsumerRegs + kProducerRegs <= 512),
      "consumer register budget exceeds the SM sub-partition file");

  // Consumer tiling (v1 layout): two 128-thread warp groups; group g owns
  // tiles g, g + 2, ... of the row; each thread owns one 16B vector per tile.
  static constexpr uint32_t kNumGroups = 2;
  static constexpr uint32_t kGroupThreads = kNumConsumerThreads / kNumGroups;
  static constexpr uint32_t kVecElems = 16 / sizeof(bf16_t);  // smem ld/st are 16B max
  static constexpr uint32_t kNumTiles = kDim / kTile;
  static constexpr uint32_t kSlicesPerGroup = host::div_ceil(kNumTiles, kNumGroups);
  static constexpr uint32_t kAccPerThread = kSlicesPerGroup * kVecElems;

  // TMEM: per group, kTmemColsPerGroup columns of cw then of ow.
  static constexpr uint32_t kTmemColsPerGroup = 32;
  static constexpr uint32_t kTmemCols = 2 * kNumGroups * kTmemColsPerGroup;
  static constexpr uint32_t kConsumerBarId = 1;  // pull 0 stays __syncthreads'

  static_assert(kDim % kTile == 0, "kDim must be a whole number of tiles");
  static_assert(kTile == kGroupThreads * kVecElems, "a tile is one group-wide 16B sweep");
  static_assert(kNumTiles <= kNumGroups * kSlicesPerGroup, "slices must cover all tiles");
  static_assert(kSlicesPerGroup * kVecElems <= kTmemColsPerGroup, "weight slices must fit their TMEM columns");
  static_assert(kNumRows >= 1, "need at least one bank row");
  static_assert(kChunkRows >= 1, "need at least one chunk row");

  // Pure bank-row chunk count used when prefix is materialized in consumer registers (fused pull AR).
  static constexpr uint32_t kNumBankChunks = host::div_ceil(kNumRows, kChunkRows);

  struct Smem {
    uint64_t bar_full[kNumStages];
    uint64_t bar_free[kNumStages];
    float warp_rms[kNumConsumerWarps][kChunkRows];
    float warp_dot[kNumConsumerWarps][kChunkRows];
    // The out-norm reduction gets its own buffer: it can overlap the next
    // token's first score reduction.
    float warp_ssq[kNumConsumerWarps];
    uint32_t tmem_base;
    alignas(128) bf16_t buf[kNumStages][kChunkRows][kDim];
  };

  static SGL_DEVICE void forward(const AttnResTMAParams& params, Smem* smem);
  static SGL_DEVICE void forward_pull_ar(const AttnResTMAParams& params, Smem* smem);
};

template <int64_t kDim_, uint32_t kNumBankRows_, uint32_t kChunkRows_, uint32_t kConsumerRegs_>
SGL_DEVICE void KimiK3AttnResTrait<kDim_, kNumBankRows_, kChunkRows_, kConsumerRegs_>::forward(
    const AttnResTMAParams& params, Smem* smem) {
  using namespace device;
  using tcgen05 = ptx::TCGen05<1>;
  using row_vec_t = AlignedVector<bf16x2_t, kVecElems / 2>;  // 16 bytes
  const auto tx = threadIdx.x;
  const auto warp_id = tx / kWarpThreads;
  const auto lane_id = tx % kWarpThreads;

  if (warp_id == 0 && lane_id < kNumStages) {
    ptx::mbar_init(&smem->bar_full[lane_id], 1);
    ptx::mbar_init(&smem->bar_free[lane_id], kNumConsumerWarps * kWarpThreads);
    ptx::fence_barrier_init();
  } else if (warp_id == 1) {
    tcgen05::alloc(&smem->tmem_base, kTmemCols);
    tcgen05::relinquish_alloc_permit();
    tcgen05::fence_before_thread_sync();
  }

  __syncthreads();
  if (warp_id >= kNumConsumerWarps) {  // producer warp (group); first warp works
    if constexpr (kConsumerRegs > 0) ptx::setmaxnreg_dec<kProducerRegs>();
    // TODO(perf): reduce the register usage
    if (warp_id == kNumConsumerWarps && warp::elect_one_lane()) {
      uint32_t global_chunks = 0;
      constexpr uint32_t kRowBytes = kDim * sizeof(bf16_t);
      // The immediately-preceding kernel may write the bank too (a PP stage's entry copies the inherited rows
      // into it), so wait before this CTA's first load of anything.
      PDLWaitPrimary<true>();
      for (auto token = blockIdx.x; token < params.num_tokens; token += gridDim.x) {
#pragma unroll
        for (uint32_t ci = 0; ci < kNumChunks; ++ci, ++global_chunks) {
          const uint32_t base_row = ci * kChunkRows;
          const uint32_t an = (kNumRows + 1 - base_row) < kChunkRows ? (kNumRows + 1 - base_row) : kChunkRows;
          const auto slot = global_chunks % kNumStages;
          const auto phase = (global_chunks / kNumStages) & 1;
          if (global_chunks >= kNumStages) {
            ptx::mbar_wait_parity(&smem->bar_free[slot], phase ^ 1);
          }
          // One pull per chunk; each row still gets its own bulk copy.
          ptx::mbar_arrive_expect_tx(&smem->bar_full[slot], an * kRowBytes);
#pragma unroll
          for (uint32_t r = 0; r < an; ++r) {
            const auto row = base_row + r;
            const auto src = row == kNumRows ? params.prefix_sum + token * kDim  //
                                             : params.bank + token * params.stride_bm + row * kDim;
            ptx::cp_async_bulk_g2s(&smem->buf[slot][r], src, kRowBytes, &smem->bar_full[slot]);
          }
        }
      }
      PDLTriggerSecondary<true>();
    }
  } else {  // 2 consumer warp groups; one chunk per rendezvous
    if constexpr (kConsumerRegs > 0) ptx::setmaxnreg_inc<kConsumerRegs>();
    tcgen05::fence_after_thread_sync();
    const auto group = warp_id / (kNumConsumerWarps / kNumGroups);
    const auto tid_in_group = tx % kGroupThreads;
    // taddr bits 31-16 name the warp's own lane quadrant; ld/st must use it as the base lane (§9.7.18.8.1).
    const uint32_t tmem_lane = (__shfl_sync(0xffffffffu, warp_id, 0) % 4) * 32 << 16;
    const auto tmem_cw = smem->tmem_base + tmem_lane + group * kTmemColsPerGroup;
    const auto tmem_ow = tmem_cw + kNumGroups * kTmemColsPerGroup;

    // Stage this thread's cw / ow slices into TMEM (read once from gmem).
    // Read before any PDL wait, so the immediately-preceding kernel must not write them (K3 computes cw after load).
    {
      float staged[kAccPerThread];
#pragma unroll
      for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
        const auto tile = si * kNumGroups + group;
        if (tile >= kNumTiles) continue;
        const auto h_base = tile * kTile + tid_in_group * kVecElems;
#pragma unroll
        for (uint32_t j = 0; j < kVecElems; ++j) {
          staged[si * kVecElems + j] = __bfloat162float(params.cw[h_base + j]);
        }
      }
#pragma unroll
      for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
        tcgen05::st_32x32b<kVecElems>(tmem_cw + si * kVecElems, &staged[si * kVecElems]);
      }
#pragma unroll
      for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
        const auto tile = si * kNumGroups + group;
        if (tile >= kNumTiles) continue;
        const auto h_base = tile * kTile + tid_in_group * kVecElems;
#pragma unroll
        for (uint32_t j = 0; j < kVecElems; ++j) {
          staged[si * kVecElems + j] = __bfloat162float(params.ow[h_base + j]);
        }
      }
#pragma unroll
      for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
        tcgen05::st_32x32b<kVecElems>(tmem_ow + si * kVecElems, &staged[si * kVecElems]);
      }
      tcgen05::wait_st();
    }

    uint32_t global_chunks = 0;  // mirrors the producer's chunk counter
    for (auto token = blockIdx.x; token < params.num_tokens; token += gridDim.x) {
      float run_max = -FLT_MAX;  // online-softmax state
      float run_sum = 0.f;
      float2 acc[kAccPerThread / 2] = {};  // packed fp32x2 accumulator

#pragma unroll
      for (uint32_t ci = 0; ci < kNumChunks; ++ci, ++global_chunks) {
        const uint32_t base_row = ci * kChunkRows;
        // Active rows of this chunk; folds per unrolled iteration.
        const uint32_t an = (kNumRows + 1 - base_row) < kChunkRows ? (kNumRows + 1 - base_row) : kChunkRows;
        const auto slot = global_chunks % kNumStages;
        const auto phase = (global_chunks / kNumStages) & 1;
        ptx::mbar_wait_parity(&smem->bar_full[slot], phase);

        // Score pass: the cw slice is loaded once and reused across the
        // chunk's rows; each row's 16B slices land in registers. rms/dot
        // accumulate as packed fp32x2 lanes, folded to scalars just before
        // the warp reduction.
        row_vec_t rows[kSlicesPerGroup][kChunkRows];
        float2 acc_rms2[kChunkRows] = {};
        float2 acc_dot2[kChunkRows] = {};
#pragma unroll
        for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
          const auto tile = si * kNumGroups + group;
          if (tile >= kNumTiles) continue;
          float2 q2[kVecElems / 2];
          tcgen05::ld_32x32b<kVecElems>(tmem_cw + si * kVecElems, q2);
          const auto offset = tile * kTile + tid_in_group * kVecElems;
#pragma unroll
          for (uint32_t r = 0; r < an; ++r) {
            rows[si][r].load(&smem->buf[slot][r][offset]);
          }
#pragma unroll
          for (uint32_t r = 0; r < an; ++r) {
#pragma unroll
            for (uint32_t j = 0; j < kVecElems / 2; ++j) {
              const auto f = cast<float2>(rows[si][r][j]);
              acc_rms2[r] = math::fma_f32x2(f, f, acc_rms2[r]);
              acc_dot2[r] = math::fma_f32x2(f, q2[j], acc_dot2[r]);
            }
          }
        }
        ptx::mbar_arrive(&smem->bar_free[slot]);

        // Fused bank write: the prefix row (last row of the last chunk) is
        // already in registers; snapshot it to bank row nvb with plain
        // stores — the .write() copy kernel disappears. Placed after the
        // arrive so the slot handoff is not delayed.
        if (params.prefix_dst != nullptr && base_row + an == kNumRows + 1) {
          const uint32_t pr = kNumRows - base_row;
          const auto dst = params.prefix_dst + static_cast<int64_t>(token) * params.stride_bm;
#pragma unroll
          for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
            const auto tile = si * kNumGroups + group;
            if (tile >= kNumTiles) continue;
            rows[si][pr].store(dst, tile * (kTile / kVecElems) + tid_in_group);
          }
        }

        float acc_rms[kChunkRows];
        float acc_dot[kChunkRows];
#pragma unroll
        for (uint32_t r = 0; r < an; ++r) {
          acc_rms[r] = acc_rms2[r].x + acc_rms2[r].y;
          acc_dot[r] = acc_dot2[r].x + acc_dot2[r].y;
        }

#pragma unroll
        for (int n = 0; n < an; n++) {
          acc_rms[n] = warp::reduce_sum(acc_rms[n]);
          acc_dot[n] = warp::reduce_sum(acc_dot[n]);
        }
        // Every warp must finish reading the previous chunk's partials before any warp overwrites them;
        // the first chunk's slots were last read before the previous token's out-norm barrier.
        if (ci > 0) ptx::bar_sync(kConsumerBarId, kNumConsumerThreads);
        if (lane_id == 0) {
#pragma unroll
          for (uint32_t r = 0; r < an; ++r) {
            smem->warp_rms[warp_id][r] = acc_rms[r];
            smem->warp_dot[warp_id][r] = acc_dot[r];
          }
        }
        ptx::bar_sync(kConsumerBarId, kNumConsumerThreads);
#ifdef SGL_ATTN_RES_TEST_READ_DELAY_CYCLES
        // Test-only: warp 0 reads the partials late, so the other warps run ahead into the next chunk.
        if (warp_id == 0 && ci + 1 < kNumChunks) {
          const auto start = clock64();
          while (clock64() - start < SGL_ATTN_RES_TEST_READ_DELAY_CYCLES) {
          }
        }
#endif
        // Lane r totals row r, then broadcasts: an*16 smem loads per warp
        // instead of per thread.
        float lane_logit = 0.f;
        if (lane_id < an) {
          float total_rms = 0.f;
          float total_dot = 0.f;
#pragma unroll
          for (uint32_t w = 0; w < kNumConsumerWarps; ++w) {
            total_rms += smem->warp_rms[w][lane_id];
            total_dot += smem->warp_dot[w][lane_id];
          }
          constexpr float kScale = 1.f / static_cast<float>(kDim);
          lane_logit = total_dot * rsqrtf(total_rms * kScale + params.eps);
        }
        float logit[kChunkRows];
#pragma unroll
        for (uint32_t r = 0; r < an; ++r) {
          logit[r] = __shfl_sync(0xffffffffu, lane_logit, r);
        }

        // Online-softmax fold of the chunk into the running accumulator.
        float chunk_max = -FLT_MAX;
#pragma unroll
        for (uint32_t r = 0; r < an; ++r) {
          chunk_max = fmaxf(chunk_max, logit[r]);
        }
        const float new_max = fmaxf(run_max, chunk_max);
        const float correction = exp2f((run_max - new_max) * math::log2e);
        float weight[kChunkRows];
        float weight_sum = 0.f;
#pragma unroll
        for (uint32_t r = 0; r < an; ++r) {
          weight[r] = exp2f((logit[r] - new_max) * math::log2e);
          weight_sum += weight[r];
        }
        run_sum = run_sum * correction + weight_sum;
        run_max = new_max;

        // Fold the chunk into the packed accumulator (v1 loop order: scale
        // once, then rows outer / vector lanes inner, all fp32x2 FMAs).
        const float2 correction2 = make_float2(correction, correction);
        float2 weight2[kChunkRows];
#pragma unroll
        for (uint32_t r = 0; r < an; ++r) {
          weight2[r] = make_float2(weight[r], weight[r]);
        }
#pragma unroll
        for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
          const auto tile = si * kNumGroups + group;
          if (tile >= kNumTiles) continue;
          float2 a[kVecElems / 2];
#pragma unroll
          for (uint32_t j = 0; j < kVecElems / 2; ++j) {
            a[j] = math::mul_f32x2(acc[si * (kVecElems / 2) + j], correction2);
          }
#pragma unroll
          for (uint32_t r = 0; r < an; ++r) {
#pragma unroll
            for (uint32_t j = 0; j < kVecElems / 2; ++j) {
              a[j] = math::fma_f32x2(weight2[r], cast<float2>(rows[si][r][j]), a[j]);
            }
          }
#pragma unroll
          for (uint32_t j = 0; j < kVecElems / 2; ++j) {
            acc[si * (kVecElems / 2) + j] = a[j];
          }
        }
      }

      // Fused out norm: mixed = acc / run_sum, out = rmsnorm(mixed) * ow.
      const float inv_sum = 1.f / run_sum;
      float2 acc_sq2 = make_float2(0.f, 0.f);
#pragma unroll
      for (uint32_t j = 0; j < kAccPerThread / 2; ++j) {
        acc_sq2 = math::fma_f32x2(acc[j], acc[j], acc_sq2);
      }
      float acc_sq = warp::reduce_sum(acc_sq2.x + acc_sq2.y);
      if (lane_id == 0) smem->warp_ssq[warp_id] = acc_sq;
      ptx::bar_sync(kConsumerBarId, kNumConsumerThreads);
      float total_sq = 0.f;
#pragma unroll
      for (uint32_t w = 0; w < kNumConsumerWarps; ++w) {
        total_sq += smem->warp_ssq[w];
      }
      const float scale = inv_sum * rsqrtf(total_sq * inv_sum * inv_sum / static_cast<float>(kDim) + params.eps);
      const float2 scale2 = make_float2(scale, scale);

      const auto out_ptr = params.out + static_cast<int64_t>(token) * kDim;
#pragma unroll
      for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
        const auto tile = si * kNumGroups + group;
        if (tile >= kNumTiles) continue;
        float2 q2[kVecElems / 2];
        tcgen05::ld_32x32b<kVecElems>(tmem_ow + si * kVecElems, q2);
        row_vec_t out_vec;
#pragma unroll
        for (uint32_t j = 0; j < kVecElems / 2; ++j) {
          const auto scaled = math::mul_f32x2(acc[si * (kVecElems / 2) + j], scale2);
          out_vec[j] = cast<bf16x2_t>(math::mul_f32x2(scaled, q2[j]));
        }
        const auto row_vid = tile * (kTile / kVecElems) + tid_in_group;
        if (params.output_mc != nullptr) {
          const auto global_token = static_cast<int64_t>(params.token_start) + token;
          const auto global_vid = global_token * (kDim / kVecElems) + row_vid;
          ptx::st_multimem_16B(out_vec, params.output_mc, global_vid);
        } else {
          out_vec.store(out_ptr, row_vid);
        }
      }
    }
    tcgen05::wait_ld();
    tcgen05::fence_before_thread_sync();
    ptx::bar_sync(kConsumerBarId, kNumConsumerThreads);
    if (warp_id == 1) {
      tcgen05::fence_after_thread_sync();
      tcgen05::dealloc(smem->tmem_base, kTmemCols);
    }
  }
}

namespace device::ptx {

SGL_DEVICE uint32_t load_acquire_gpu(const uint32_t* ptr) {
  uint32_t val;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
  return val;
}

SGL_DEVICE void store_release_gpu(uint32_t* ptr, uint32_t val) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
}

}  // namespace device::ptx

// Scratch layout (rank-local u32 array, zero-initialized, reset by last exiting CTA):
inline constexpr uint32_t kPullArExitCntIdx = 0;
inline constexpr uint32_t kPullArWaveReadyIdx = 1;
inline constexpr uint32_t kPullArMaxMacros = 8;
inline constexpr uint32_t kPullArDefaultMaxBlocks = 12;
// Reserve 8 SMs (matching MXFP4 prefill MoE / FlashInfer TRT-LLM overlap headroom)
// so concurrent side-stream kernels (`alt_stream`, Green Context, multi-stream CUDA
// Graphs) never starve co-resident Role-A / Role-B CTAs.
inline constexpr uint32_t kPullArReservedSms = 8;

// Geometric macro-wave, single-multicast, SM-role-partitioned fused NVLS Pull AR + TMA AttnRes + RMSNorm.
//
// Why geometric macro-wave single-multicast overlap beats both sequential and dual-multicast:
//   - Standard NVLS 2-shot pull AR saturates NVLink 5 using only ~8-12 SMs (out of 148 on B300)
//     and issues 2x message traffic (1x ld_reduce + 1x multimem.st). Adding a second multicast
//     store for `out` increases NVLink traffic by 1.5x, erasing the HBM savings.
//   - Issuing a `multimem.red.release.sys` per 1-wave (~140 tokens) drains the NVLink pipeline
//     ~60 times at T=8192. Grouping waves into 1..4 shrinking geometric macro-waves (e.g.
//     35%/35%/20%/10% at T=8192) amortizes pipeline drains to <= 4 releases while shrinking the
//     final Role-B tail drain to <= 10% of bank HBM time and keeping all 8 bank rows hidden.
//   - Role A (blockIdx.x < num_ar_blocks): streams NVLS pull AR (ld_reduce + residual -> single
//     multimem.st into prefix_mc, optionally in-place on input_mc) and publishes each macro-wave
//     via `sem_mc[num_ar_blocks + m].put_release_multicast()`.
//   - Role B (blockIdx.x >= num_ar_blocks, up to SM - num_ar_blocks CTAs): starts TMA-loading
//     `bank[t, 0..nvb-1]` immediately at t=0 (zero barrier stall!), synchronizes only at the
//     start of each macro-wave (<= 4 times total), reads `prefix[t]` straight from local L2,
//     folds into the online-softmax accumulator, applies fused RMSNorm, and writes local `out`.
template <int64_t kDim_, uint32_t kNumBankRows_, uint32_t kChunkRows_, uint32_t kConsumerRegs_>
SGL_DEVICE void KimiK3AttnResTrait<kDim_, kNumBankRows_, kChunkRows_, kConsumerRegs_>::forward_pull_ar(
    const AttnResTMAParams& params, Smem* smem) {
  using namespace device;
  using tcgen05 = ptx::TCGen05<1>;
  using row_vec_t = AlignedVector<bf16x2_t, kVecElems / 2>;  // 16 bytes
  using SumOp = device::ReductionTrait<device::ReductionOp::SUM, bf16x2_t>;
  constexpr uint32_t kRowVecs = kDim / kVecElems;
  const auto tx = threadIdx.x;
  const auto warp_id = tx / kWarpThreads;
  const auto lane_id = tx % kWarpThreads;
  const uint32_t k_ar = params.num_ar_blocks;
  const uint32_t k_bank = gridDim.x - k_ar;
  const uint32_t num_waves = (params.num_tokens + k_bank - 1) / k_bank;
  const uint32_t num_macros = params.num_macros;

  if (blockIdx.x < k_ar) {
    // -----------------------------------------------------------------------
    // Role A: Dedicated NVLS Pull AllReduce CTAs (geometric macro-wave stream)
    // -----------------------------------------------------------------------
    const uint32_t ar_cta_id = blockIdx.x;
    constexpr uint32_t kPullUnroll = 4;
    constexpr uint32_t kNumWarpVecs = kPullUnroll * kWarpThreads;
    constexpr uint32_t kWarpsPerBlock = kNumThreads / kWarpThreads;
    const uint32_t global_warp_id = ar_cta_id + k_ar * warp_id;
    const uint32_t num_warps = k_ar * kWarpsPerBlock;
    const uint32_t global_tid = global_warp_id * kWarpThreads + lane_id;
    const uint32_t global_threads = num_warps * kWarpThreads;

    // Entry cross-rank barrier: ensures every rank finished writing input before ld_reduce.
    distributed::McBarrier(params.sem_local, params.sem_mc, params.world_size, ar_cta_id).arrive_relaxed();
    __syncthreads();

    uint32_t w_start = 0;
    for (uint32_t m = 0; m < num_macros; ++m) {
      const uint32_t w_end = params.macro_wave_ends[m];
      const uint32_t m_start = w_start * k_bank;
      const uint32_t m_end_raw = w_end * k_bank;
      const uint32_t m_end = m_end_raw < params.num_tokens ? m_end_raw : params.num_tokens;
      const uint32_t m_tokens = m_end - m_start;
      w_start = w_end;

      const uint32_t avg = m_tokens / params.world_size;
      const uint32_t rem = m_tokens % params.world_size;
      const uint32_t rank_tok_start = m_start + params.rank * avg + (params.rank < rem ? params.rank : rem);
      const uint32_t rank_tok_count = avg + (params.rank < rem ? 1u : 0u);
      const uint32_t num_vecs = rank_tok_count * kRowVecs;
      const int64_t base_vid = static_cast<int64_t>(rank_tok_start) * kRowVecs;

      const uint32_t num_whole_chunks = num_vecs / kNumWarpVecs;
      for (uint32_t chunk = global_warp_id; chunk < num_whole_chunks; chunk += num_warps) {
        row_vec_t vecs[kPullUnroll];
        const int64_t cbase = base_vid + static_cast<int64_t>(chunk) * kNumWarpVecs + lane_id;
#pragma unroll
        for (uint32_t i = 0; i < kPullUnroll; ++i) {
          ptx::ld_multimem_16B(vecs[i], params.input_mc, cbase + i * kWarpThreads);
        }
        if (params.residual != nullptr) {
          row_vec_t res[kPullUnroll];
#pragma unroll
          for (uint32_t i = 0; i < kPullUnroll; ++i) {
            res[i].load(params.residual, cbase + i * kWarpThreads);
          }
#pragma unroll
          for (uint32_t i = 0; i < kPullUnroll; ++i) {
#pragma unroll
            for (uint32_t j = 0; j < kVecElems / 2; ++j) {
              vecs[i][j] = SumOp::reduce(vecs[i][j], res[i][j]);
            }
          }
        }
#pragma unroll
        for (uint32_t i = 0; i < kPullUnroll; ++i) {
          ptx::st_multimem_16B(vecs[i], params.prefix_mc, cbase + i * kWarpThreads);
        }
      }

      const uint32_t chunk_offset = num_whole_chunks * kNumWarpVecs;
      for (uint32_t vid = chunk_offset + global_tid; vid < num_vecs; vid += global_threads) {
        row_vec_t vec;
        const int64_t gvid = base_vid + vid;
        ptx::ld_multimem_16B(vec, params.input_mc, gvid);
        if (params.residual != nullptr) {
          row_vec_t res;
          res.load(params.residual, gvid);
#pragma unroll
          for (uint32_t j = 0; j < kVecElems / 2; ++j) {
            vec[j] = SumOp::reduce(vec[j], res[j]);
          }
        }
        ptx::st_multimem_16B(vec, params.prefix_mc, gvid);
      }

      // Single non-blocking multicast release per macro-wave (<= 4 total!).
      __syncthreads();
      if (tx == 0) {
        params.sem_mc[k_ar + m].put_release_multicast();
      }
    }
    return;
  }

  // -------------------------------------------------------------------------
  // Role B: Warp-Specialized TMA Bank-Fold + L2 Prefix Fold + Fused RMSNorm
  // -------------------------------------------------------------------------
  const uint32_t bank_cta_id = blockIdx.x - k_ar;
  if (warp_id == 0 && lane_id < kNumStages) {
    ptx::mbar_init(&smem->bar_full[lane_id], 1);
    ptx::mbar_init(&smem->bar_free[lane_id], kNumConsumerWarps * kWarpThreads);
    ptx::fence_barrier_init();
  } else if (warp_id == 1) {
    tcgen05::alloc(&smem->tmem_base, kTmemCols);
    tcgen05::relinquish_alloc_permit();
    tcgen05::fence_before_thread_sync();
  }

  __syncthreads();
  if (warp_id >= kNumConsumerWarps) {
    if constexpr (kConsumerRegs > 0) ptx::setmaxnreg_dec<kProducerRegs>();
    if (warp_id == kNumConsumerWarps && warp::elect_one_lane()) {
      uint32_t global_chunks = 0;
      constexpr uint32_t kRowBytes = kDim * sizeof(bf16_t);
      for (uint32_t w = 0; w < num_waves; ++w) {
        const uint32_t token = w * k_bank + bank_cta_id;
        if (token >= params.num_tokens) break;
        const auto* const bank_tok = params.bank + static_cast<int64_t>(token) * params.stride_bm;
#pragma unroll
        for (uint32_t ci = 0; ci < kNumBankChunks; ++ci, ++global_chunks) {
          const uint32_t base_row = ci * kChunkRows;
          const uint32_t an = (kNumRows - base_row) < kChunkRows ? (kNumRows - base_row) : kChunkRows;
          const auto slot = global_chunks % kNumStages;
          const auto phase = (global_chunks / kNumStages) & 1;
          if (global_chunks >= kNumStages) {
            ptx::mbar_wait_parity(&smem->bar_free[slot], phase ^ 1);
          }
          ptx::mbar_arrive_expect_tx(&smem->bar_full[slot], an * kRowBytes);
#pragma unroll
          for (uint32_t r = 0; r < an; ++r) {
            ptx::cp_async_bulk_g2s(
                &smem->buf[slot][r], bank_tok + (base_row + r) * kDim, kRowBytes, &smem->bar_full[slot]);
          }
        }
      }
    }
  } else {
    if constexpr (kConsumerRegs > 0) ptx::setmaxnreg_inc<kConsumerRegs>();
    tcgen05::fence_after_thread_sync();
    const auto group = warp_id / (kNumConsumerWarps / kNumGroups);
    const auto tid_in_group = tx % kGroupThreads;
    const uint32_t tmem_lane = (__shfl_sync(0xffffffffu, warp_id, 0) % 4) * 32 << 16;
    const auto tmem_cw = smem->tmem_base + tmem_lane + group * kTmemColsPerGroup;
    const auto tmem_ow = tmem_cw + kNumGroups * kTmemColsPerGroup;

    // Stage cw and ow into TMEM (once per CTA, overlapped with Role A's entry barrier).
    {
      float staged[kAccPerThread];
#pragma unroll
      for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
        const auto tile = si * kNumGroups + group;
        if (tile >= kNumTiles) continue;
        const auto h_base = tile * kTile + tid_in_group * kVecElems;
#pragma unroll
        for (uint32_t j = 0; j < kVecElems; ++j) {
          staged[si * kVecElems + j] = __bfloat162float(params.cw[h_base + j]);
        }
      }
#pragma unroll
      for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
        tcgen05::st_32x32b<kVecElems>(tmem_cw + si * kVecElems, &staged[si * kVecElems]);
      }
#pragma unroll
      for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
        const auto tile = si * kNumGroups + group;
        if (tile >= kNumTiles) continue;
        const auto h_base = tile * kTile + tid_in_group * kVecElems;
#pragma unroll
        for (uint32_t j = 0; j < kVecElems; ++j) {
          staged[si * kVecElems + j] = __bfloat162float(params.ow[h_base + j]);
        }
      }
#pragma unroll
      for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
        tcgen05::st_32x32b<kVecElems>(tmem_ow + si * kVecElems, &staged[si * kVecElems]);
      }
      tcgen05::wait_st();
    }

    uint32_t global_chunks = 0;
    uint32_t cur_macro = 0;
    uint32_t next_macro_start = 0;
    for (uint32_t w = 0; w < num_waves; ++w) {
      const uint32_t token = w * k_bank + bank_cta_id;
      if (token >= params.num_tokens) break;
      float run_max = -FLT_MAX;
      float run_sum = 0.f;
      float2 acc[kAccPerThread / 2] = {};

      // 1. Stream and online-softmax fold all nvb bank rows (runs concurrently with Role A NVLink!).
#pragma unroll
      for (uint32_t ci = 0; ci < kNumBankChunks; ++ci, ++global_chunks) {
        const uint32_t base_row = ci * kChunkRows;
        const uint32_t an = (kNumRows - base_row) < kChunkRows ? (kNumRows - base_row) : kChunkRows;
        const auto slot = global_chunks % kNumStages;
        const auto phase = (global_chunks / kNumStages) & 1;
        ptx::mbar_wait_parity(&smem->bar_full[slot], phase);

        row_vec_t rows[kSlicesPerGroup][kChunkRows];
        float2 acc_rms2[kChunkRows] = {};
        float2 acc_dot2[kChunkRows] = {};
#pragma unroll
        for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
          const auto tile = si * kNumGroups + group;
          if (tile >= kNumTiles) continue;
          float2 q2[kVecElems / 2];
          tcgen05::ld_32x32b<kVecElems>(tmem_cw + si * kVecElems, q2);
          const auto offset = tile * kTile + tid_in_group * kVecElems;
#pragma unroll
          for (uint32_t r = 0; r < an; ++r) {
            rows[si][r].load(&smem->buf[slot][r][offset]);
          }
#pragma unroll
          for (uint32_t r = 0; r < an; ++r) {
#pragma unroll
            for (uint32_t j = 0; j < kVecElems / 2; ++j) {
              const auto f = cast<float2>(rows[si][r][j]);
              acc_rms2[r] = math::fma_f32x2(f, f, acc_rms2[r]);
              acc_dot2[r] = math::fma_f32x2(f, q2[j], acc_dot2[r]);
            }
          }
        }
        ptx::mbar_arrive(&smem->bar_free[slot]);

        float acc_rms[kChunkRows];
        float acc_dot[kChunkRows];
#pragma unroll
        for (uint32_t r = 0; r < an; ++r) {
          acc_rms[r] = warp::reduce_sum(acc_rms2[r].x + acc_rms2[r].y);
          acc_dot[r] = warp::reduce_sum(acc_dot2[r].x + acc_dot2[r].y);
        }
        if (ci > 0) ptx::bar_sync(kConsumerBarId, kNumConsumerThreads);
        if (lane_id == 0) {
#pragma unroll
          for (uint32_t r = 0; r < an; ++r) {
            smem->warp_rms[warp_id][r] = acc_rms[r];
            smem->warp_dot[warp_id][r] = acc_dot[r];
          }
        }
        ptx::bar_sync(kConsumerBarId, kNumConsumerThreads);

        float lane_logit = 0.f;
        if (lane_id < an) {
          float total_rms = 0.f;
          float total_dot = 0.f;
#pragma unroll
          for (uint32_t wp = 0; wp < kNumConsumerWarps; ++wp) {
            total_rms += smem->warp_rms[wp][lane_id];
            total_dot += smem->warp_dot[wp][lane_id];
          }
          constexpr float kScale = 1.f / static_cast<float>(kDim);
          lane_logit = total_dot * rsqrtf(total_rms * kScale + params.eps);
        }
        float logit[kChunkRows];
#pragma unroll
        for (uint32_t r = 0; r < an; ++r) {
          logit[r] = __shfl_sync(0xffffffffu, lane_logit, r);
        }

        float chunk_max = -FLT_MAX;
#pragma unroll
        for (uint32_t r = 0; r < an; ++r) {
          chunk_max = fmaxf(chunk_max, logit[r]);
        }
        const float new_max = fmaxf(run_max, chunk_max);
        const float correction = exp2f((run_max - new_max) * math::log2e);
        float weight[kChunkRows];
        float weight_sum = 0.f;
#pragma unroll
        for (uint32_t r = 0; r < an; ++r) {
          weight[r] = exp2f((logit[r] - new_max) * math::log2e);
          weight_sum += weight[r];
        }
        run_sum = run_sum * correction + weight_sum;
        run_max = new_max;

        const float2 correction2 = make_float2(correction, correction);
        float2 weight2[kChunkRows];
#pragma unroll
        for (uint32_t r = 0; r < an; ++r) {
          weight2[r] = make_float2(weight[r], weight[r]);
        }
#pragma unroll
        for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
          const auto tile = si * kNumGroups + group;
          if (tile >= kNumTiles) continue;
          float2 a[kVecElems / 2];
#pragma unroll
          for (uint32_t j = 0; j < kVecElems / 2; ++j) {
            a[j] = math::mul_f32x2(acc[si * (kVecElems / 2) + j], correction2);
          }
#pragma unroll
          for (uint32_t r = 0; r < an; ++r) {
#pragma unroll
            for (uint32_t j = 0; j < kVecElems / 2; ++j) {
              a[j] = math::fma_f32x2(weight2[r], cast<float2>(rows[si][r][j]), a[j]);
            }
          }
#pragma unroll
          for (uint32_t j = 0; j < kVecElems / 2; ++j) {
            acc[si * (kVecElems / 2) + j] = a[j];
          }
        }
      }

      // 2. Wait for all ranks' NVLS multicast stores for macro-wave `cur_macro` to land in local L2.
      //    Synchronizes at most `num_macros <= 4` times across the entire kernel!
      if (w == next_macro_start) {
        const uint32_t m = cur_macro;
        next_macro_start = params.macro_wave_ends[m];
        ++cur_macro;
        if (tx == 0) {
          if (bank_cta_id == 0) {
            params.sem_local[k_ar + m].take_acquire(params.world_size * k_ar);
            ptx::store_release_gpu(&params.scratch[kPullArWaveReadyIdx], m + 1u);
          } else {
            while (ptx::load_acquire_gpu(&params.scratch[kPullArWaveReadyIdx]) < m + 1u) {
              __nanosleep(64);
            }
          }
        }
      }
      ptx::bar_sync(kConsumerBarId, kNumConsumerThreads);

      // 3. Load prefix[token] straight from local L2 (bypassing SM L1 via ld.relaxed.sys),
      //    score against cw, and fold into (run_max, run_sum, acc).
      const int64_t row_base_vid = static_cast<int64_t>(token) * kRowVecs;
      row_vec_t prefix_v[kSlicesPerGroup];
      float2 pr_rms2 = make_float2(0.f, 0.f);
      float2 pr_dot2 = make_float2(0.f, 0.f);
#pragma unroll
      for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
        const auto tile = si * kNumGroups + group;
        if (tile >= kNumTiles) continue;
        const auto row_vid = tile * (kTile / kVecElems) + tid_in_group;
        ptx::ld_relaxed_16B(prefix_v[si], params.prefix_out, row_base_vid + row_vid);
        float2 q2[kVecElems / 2];
        tcgen05::ld_32x32b<kVecElems>(tmem_cw + si * kVecElems, q2);
#pragma unroll
        for (uint32_t j = 0; j < kVecElems / 2; ++j) {
          const auto f = cast<float2>(prefix_v[si][j]);
          pr_rms2 = math::fma_f32x2(f, f, pr_rms2);
          pr_dot2 = math::fma_f32x2(f, q2[j], pr_dot2);
        }
      }

      const float pr_rms = warp::reduce_sum(pr_rms2.x + pr_rms2.y);
      const float pr_dot = warp::reduce_sum(pr_dot2.x + pr_dot2.y);
      // bar_sync above already ensured prior bank chunk's warp_rms/warp_dot reads finished.
      if (lane_id == 0) {
        smem->warp_rms[warp_id][0] = pr_rms;
        smem->warp_dot[warp_id][0] = pr_dot;
      }
      ptx::bar_sync(kConsumerBarId, kNumConsumerThreads);
      float pr_logit = 0.f;
      if (lane_id == 0) {
        float tot_rms = 0.f, tot_dot = 0.f;
#pragma unroll
        for (uint32_t wp = 0; wp < kNumConsumerWarps; ++wp) {
          tot_rms += smem->warp_rms[wp][0];
          tot_dot += smem->warp_dot[wp][0];
        }
        constexpr float kScale = 1.f / static_cast<float>(kDim);
        pr_logit = tot_dot * rsqrtf(tot_rms * kScale + params.eps);
      }
      pr_logit = __shfl_sync(0xffffffffu, pr_logit, 0);

      const float new_max = fmaxf(run_max, pr_logit);
      const float correction = exp2f((run_max - new_max) * math::log2e);
      const float pr_weight = exp2f((pr_logit - new_max) * math::log2e);
      run_sum = run_sum * correction + pr_weight;
      const float2 correction2 = make_float2(correction, correction);
      const float2 pr_weight2 = make_float2(pr_weight, pr_weight);

      float2 acc_sq2 = make_float2(0.f, 0.f);
#pragma unroll
      for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
        const auto tile = si * kNumGroups + group;
        if (tile >= kNumTiles) continue;
#pragma unroll
        for (uint32_t j = 0; j < kVecElems / 2; ++j) {
          const uint32_t idx = si * (kVecElems / 2) + j;
          acc[idx] = math::fma_f32x2(pr_weight2, cast<float2>(prefix_v[si][j]), math::mul_f32x2(acc[idx], correction2));
          acc_sq2 = math::fma_f32x2(acc[idx], acc[idx], acc_sq2);
        }
      }

      // 4. Fused output RMSNorm + local store to out[token].
      const float inv_sum = 1.f / run_sum;
      const float acc_sq = warp::reduce_sum(acc_sq2.x + acc_sq2.y);
      if (lane_id == 0) smem->warp_ssq[warp_id] = acc_sq;
      ptx::bar_sync(kConsumerBarId, kNumConsumerThreads);
      float total_sq = 0.f;
#pragma unroll
      for (uint32_t wp = 0; wp < kNumConsumerWarps; ++wp) {
        total_sq += smem->warp_ssq[wp];
      }
      const float scale = inv_sum * rsqrtf(total_sq * inv_sum * inv_sum / static_cast<float>(kDim) + params.eps);
      const float2 scale2 = make_float2(scale, scale);

      const auto out_ptr = params.out + static_cast<int64_t>(token) * kDim;
#pragma unroll
      for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
        const auto tile = si * kNumGroups + group;
        if (tile >= kNumTiles) continue;
        float2 q2[kVecElems / 2];
        tcgen05::ld_32x32b<kVecElems>(tmem_ow + si * kVecElems, q2);
        row_vec_t out_vec;
#pragma unroll
        for (uint32_t j = 0; j < kVecElems / 2; ++j) {
          const auto scaled = math::mul_f32x2(acc[si * (kVecElems / 2) + j], scale2);
          out_vec[j] = cast<bf16x2_t>(math::mul_f32x2(scaled, q2[j]));
        }
        out_vec.store(out_ptr, tile * (kTile / kVecElems) + tid_in_group);
      }
    }
    tcgen05::wait_ld();
    tcgen05::fence_before_thread_sync();
    ptx::bar_sync(kConsumerBarId, kNumConsumerThreads);
    if (warp_id == 1) {
      tcgen05::fence_after_thread_sync();
      tcgen05::dealloc(smem->tmem_base, kTmemCols);
    }
  }
}

// kOccupancy > 1 caps the register budget (65536 / (kOccupancy * kNumThreads))
// so that many CTAs actually co-reside; smem must also fit kOccupancy copies.
template <typename Trait, uint32_t kOccupancy>
__global__ void __launch_bounds__(Trait::kNumThreads, kOccupancy)
    attn_res_fused_tma_kernel(const __grid_constant__ AttnResTMAParams params) {
  extern __shared__ char smem_raw[];
  Trait::forward(params, reinterpret_cast<typename Trait::Smem*>(smem_raw));
}

template <typename Trait, uint32_t kOccupancy>
__global__ void __launch_bounds__(Trait::kNumThreads, kOccupancy)
    attn_res_fused_pull_ar_kernel(const __grid_constant__ AttnResTMAParams params) {
  device::PDLWaitPrimary<true>();

  extern __shared__ char smem_raw[];
  Trait::forward_pull_ar(params, reinterpret_cast<typename Trait::Smem*>(smem_raw));

  // Reset rank-local scratch from the very last retiring CTA before hinting PDL secondary.
  __syncthreads();
  if (threadIdx.x == 0) {
    if (device::ptx::atomic_add_acq_rel_gpu(&params.scratch[kPullArExitCntIdx], 1u) + 1u == gridDim.x) {
      device::ptx::store_release_gpu(&params.scratch[kPullArWaveReadyIdx], 0u);
      device::ptx::store_release_gpu(&params.scratch[kPullArExitCntIdx], 0u);
      __threadfence();
      device::PDLTriggerSecondary<true>();
    }
  }
}

// Fused NVLS pull RS + local residual + attention-residual aggregation.
// The entry/exit barriers make local o_proj writes visible before the
// producer's multimem reduction and preserve the shared pull-semaphore
// protocol used by the neighboring K3 collectives.
template <typename Trait, uint32_t kOccupancy>
__global__ void __launch_bounds__(Trait::kNumThreads, kOccupancy)
    attn_res_fused_pull_rs_kernel(const __grid_constant__ AttnResTMAParams params) {
  device::PDLWaitPrimary<true>();
  device::distributed::McBarrier(params.sem_local, params.sem_mc, params.world_size).arrive_relaxed();
  __syncthreads();

  // Cooperative NVLS materialization: all TMA producer + consumer threads
  // participate, so the remote reduction exposes hundreds of outstanding
  // 16-byte loads per CTA instead of serializing the row through one warp.
  using pull_vec_t = device::AlignedVector<bf16x2_t, 4>;
  using SumOp = device::ReductionTrait<device::ReductionOp::SUM, bf16x2_t>;
  constexpr uint32_t kRowVecs = Trait::kDim * sizeof(bf16_t) / sizeof(pull_vec_t);
  for (auto token = blockIdx.x; token < params.num_tokens; token += gridDim.x) {
    auto* prefix = params.prefix_out + static_cast<int64_t>(token) * Trait::kDim;
    const auto* input_mc = params.input_mc + static_cast<int64_t>(token) * Trait::kDim * sizeof(bf16_t);
    const auto* residual =
        params.residual == nullptr ? nullptr : params.residual + static_cast<int64_t>(token) * Trait::kDim;
    for (uint32_t vid = threadIdx.x; vid < kRowVecs; vid += blockDim.x) {
      pull_vec_t vec;
      device::ptx::ld_multimem_16B(vec, input_mc, vid);
      if (residual != nullptr) {
        pull_vec_t res;
        res.load(residual, vid);
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          vec[j] = SumOp::reduce(vec[j], res[j]);
        }
      }
      vec.store(prefix, vid);
    }
  }
  __threadfence();
  __syncthreads();

  extern __shared__ char smem_raw[];
  Trait::forward(params, reinterpret_cast<typename Trait::Smem*>(smem_raw));

  __syncthreads();
  device::distributed::McBarrier(params.sem_local, params.sem_mc, params.world_size).arrive_rel_acq();
}

// Local attention-residual aggregation + direct AG epilogue. The consumer
// threads already hold each normalized 16B output vector in registers, so
// Trait::forward multicast-stores those vectors into every peer's symmetric
// full-token output instead of launching a separate all-gather.
template <typename Trait, uint32_t kOccupancy>
__global__ void __launch_bounds__(Trait::kNumThreads, kOccupancy)
    attn_res_fused_direct_ag_kernel(const __grid_constant__ AttnResTMAParams params) {
  device::distributed::McBarrier(params.sem_local, params.sem_mc, params.world_size).arrive_relaxed();
  __syncthreads();

  extern __shared__ char smem_raw[];
  Trait::forward(params, reinterpret_cast<typename Trait::Smem*>(smem_raw));

  __syncthreads();
  device::distributed::McBarrier(params.sem_local, params.sem_mc, params.world_size).arrive_rel_acq();
}
using host::distributed::CommunicatorRef;

// Host launcher: constexpr kernel table over nvb.

template <int64_t kDim, uint32_t kMaxBankRows, uint32_t kChunkRows, uint32_t kOccupancy, uint32_t kConsumerRegs>
struct AttnResFusedTmaKernel {
  using KernelFn = void (*)(const AttnResTMAParams);
  template <uint32_t kNvb>
  using Trait = KimiK3AttnResTrait<kDim, kNvb, kChunkRows, kConsumerRegs>;
  static constexpr uint32_t kNumThreads = Trait<1>::kNumThreads;
  static constexpr size_t kSmemBytes = sizeof(typename Trait<1>::Smem);
  // kOccupancy copies of the smem ring must fit one SM (228KB on SM100).
  static_assert(kOccupancy >= 1 && kOccupancy * kSmemBytes <= 233472 - 1024, "occupancy exceeds the smem budget");

  template <std::size_t... I>
  static constexpr auto make_table(std::index_sequence<I...>) {
    return std::array<KernelFn, kMaxBankRows + 1>{nullptr, attn_res_fused_tma_kernel<Trait<I + 1>, kOccupancy>...};
  }
  static constexpr auto kTable = make_table(std::make_index_sequence<kMaxBankRows>{});
  template <std::size_t... I>
  static constexpr auto make_pull_table(std::index_sequence<I...>) {
    return std::array<KernelFn, kMaxBankRows + 1>{nullptr, attn_res_fused_pull_rs_kernel<Trait<I + 1>, kOccupancy>...};
  }
  static constexpr auto kPullTable = make_pull_table(std::make_index_sequence<kMaxBankRows>{});
  template <std::size_t... I>
  static constexpr auto make_ag_table(std::index_sequence<I...>) {
    return std::array<KernelFn, kMaxBankRows + 1>{
        nullptr, attn_res_fused_direct_ag_kernel<Trait<I + 1>, kOccupancy>...};
  }
  static constexpr auto kAgTable = make_ag_table(std::make_index_sequence<kMaxBankRows>{});
  template <std::size_t... I>
  static constexpr auto make_pull_ar_table(std::index_sequence<I...>) {
    return std::array<KernelFn, kMaxBankRows + 1>{nullptr, attn_res_fused_pull_ar_kernel<Trait<I + 1>, kOccupancy>...};
  }
  static constexpr auto kPullArTable = make_pull_ar_table(std::make_index_sequence<kMaxBankRows>{});

  static void
  run(const tvm::ffi::TensorView prefix_sum,
      const tvm::ffi::TensorView bank,
      const tvm::ffi::TensorView cw,
      const tvm::ffi::TensorView ow,
      const tvm::ffi::TensorView out,
      int64_t nvb,
      double eps,
      bool write_prefix) {
    using namespace host;

    auto T_ = SymbolicSize{"num_tokens"};
    auto NB_ = SymbolicSize{"num_bank_slots"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({T_, kDim})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(prefix_sum)
        .verify(out);
    TensorMatcher({T_, NB_, kDim})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(bank);
    TensorMatcher({kDim})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(cw)
        .verify(ow);

    const auto num_tokens = static_cast<int64_t>(T_.unwrap());
    const auto NB = static_cast<int64_t>(NB_.unwrap());

    CHECK_HOST(1 <= nvb && nvb <= kMaxBankRows && nvb <= NB)
        << "attn_res_fused_tma: nvb must be in [1, " << kMaxBankRows << "] and <= NB, got nvb=" << nvb << " NB=" << NB;
    CHECK_HOST(!write_prefix || nvb < NB)
        << "attn_res_fused_tma: write_prefix targets bank row nvb, needs nvb < NB, got nvb=" << nvb << " NB=" << NB;

    if (num_tokens == 0) return;

    runtime::init_per_device(device.unwrap(), [] {
      for (uint32_t i = 1; i <= kMaxBankRows; ++i) {
        runtime::set_max_dynamic_smem(kTable[i], kSmemBytes);
      }
    });

    const auto num_sm = runtime::get_sm_count(device.unwrap().device_id);
    const auto grid = std::min<int64_t>(static_cast<int64_t>(num_sm) * kOccupancy, num_tokens);
    const auto params = AttnResTMAParams{
        .prefix_sum = static_cast<const bf16_t*>(prefix_sum.data_ptr()),
        .bank = static_cast<const bf16_t*>(bank.data_ptr()),
        .cw = static_cast<const bf16_t*>(cw.data_ptr()),
        .ow = static_cast<const bf16_t*>(ow.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .prefix_dst = write_prefix ? static_cast<bf16_t*>(bank.data_ptr()) + nvb * kDim : nullptr,
        .input_mc = nullptr,
        .residual = nullptr,
        .prefix_out = nullptr,
        .prefix_mc = nullptr,
        .sem_local = nullptr,
        .sem_mc = nullptr,
        .output_mc = nullptr,
        .scratch = nullptr,
        .world_size = 0,
        .rank = 0,
        .token_start = 0,
        .num_ar_blocks = 0,
        .num_macros = 0,
        .macro_wave_ends = {},
        .stride_bm = NB * kDim,
        .eps = static_cast<float>(eps),
        .num_tokens = static_cast<uint32_t>(num_tokens),
    };
    LaunchKernel(grid, kNumThreads, device.unwrap(), kSmemBytes).enable_pdl(true)(kTable[nvb], params);
  }

  static void run_pull_rs(
      CommunicatorRef ref,
      const tvm::ffi::TensorView input,
      std::optional<tvm::ffi::TensorView> residual,
      const tvm::ffi::TensorView bank,
      const tvm::ffi::TensorView cw,
      const tvm::ffi::TensorView ow,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView prefix_out,
      int64_t nvb,
      double eps,
      int64_t input_mc_ptr,
      int64_t max_blocks) {
    using namespace host;
    const auto& pull = ref.get()->get_pull_obj();
    auto GT_ = SymbolicSize{"global_tokens"};
    auto T_ = SymbolicSize{"local_tokens"};
    auto H_ = SymbolicSize{"hidden_size"};
    auto NB_ = SymbolicSize{"num_bank_slots"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({GT_, H_}).with_dtype<bf16_t>().with_device(device).verify(input);
    TensorMatcher({T_, H_}).with_dtype<bf16_t>().with_device(device).verify(out).verify(prefix_out);
    if (residual.has_value()) {
      TensorMatcher({T_, H_}).with_dtype<bf16_t>().with_device(device).verify(residual.value());
    }
    TensorMatcher({T_, NB_, H_}).with_dtype<bf16_t>().with_device(device).verify(bank);
    TensorMatcher({H_}).with_dtype<bf16_t>().with_device(device).verify(cw).verify(ow);

    const auto global_tokens = static_cast<int64_t>(GT_.unwrap());
    const auto num_tokens = static_cast<int64_t>(T_.unwrap());
    const auto H = static_cast<int64_t>(H_.unwrap());
    const auto NB = static_cast<int64_t>(NB_.unwrap());
    RuntimeCheck(pull.world_size > 1, "fused pull RS requires world_size > 1");
    RuntimeCheck(global_tokens == num_tokens * pull.world_size, "global tokens must equal local tokens * world size");
    RuntimeCheck(H == kDim, "fused pull RS: H must be ", kDim, ", got ", H);
    RuntimeCheck(1 <= nvb && nvb <= kMaxBankRows && nvb <= NB, "fused pull RS: invalid nvb=", nvb, " NB=", NB);
    RuntimeCheck(input_mc_ptr != 0, "fused pull RS requires multicast input");
    RuntimeCheck(pull.mc_semaphore != nullptr, "fused pull RS requires a multicast-capable pull plane");
    RuntimeCheck(max_blocks > 0, "fused pull RS requires max_blocks > 0");
    if (num_tokens == 0) return;

    [[maybe_unused]] static const bool attrs_set = [] {
      for (uint32_t i = 1; i <= kMaxBankRows; ++i) {
        RuntimeDeviceCheck(
            cudaFuncSetAttribute(kPullTable[i], cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
      }
      return true;
    }();

    const auto num_sm = runtime::get_sm_count(device.unwrap().device_id);
    const auto grid = std::min<int64_t>(
        {static_cast<int64_t>(num_sm) * kOccupancy,
         num_tokens,
         max_blocks,
         static_cast<int64_t>(ref.get()->get_pull_blocks())});
    const auto local_elems = num_tokens * H;
    const auto params = AttnResTMAParams{
        .prefix_sum = static_cast<const bf16_t*>(prefix_out.data_ptr()),
        .bank = static_cast<const bf16_t*>(bank.data_ptr()),
        .cw = static_cast<const bf16_t*>(cw.data_ptr()),
        .ow = static_cast<const bf16_t*>(ow.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .prefix_dst = nullptr,
        .input_mc = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(input_mc_ptr)) +
                    pull.rank * local_elems * sizeof(bf16_t),
        .residual = residual.has_value() ? static_cast<const bf16_t*>(residual.value().data_ptr()) : nullptr,
        .prefix_out = static_cast<bf16_t*>(prefix_out.data_ptr()),
        .prefix_mc = nullptr,
        .sem_local = pull.semaphores[pull.rank],
        .sem_mc = pull.mc_semaphore,
        .output_mc = nullptr,
        .scratch = nullptr,
        .world_size = pull.world_size,
        .rank = pull.rank,
        .token_start = 0,
        .num_ar_blocks = 0,
        .num_macros = 0,
        .macro_wave_ends = {},
        .stride_bm = NB * H,
        .eps = static_cast<float>(eps),
        .num_tokens = static_cast<uint32_t>(num_tokens),
    };
    LaunchKernel(grid, kNumThreads, device.unwrap(), kSmemBytes).enable_pdl(true)(kPullTable[nvb], params);
  }

  static void run_direct_ag(
      CommunicatorRef ref,
      const tvm::ffi::TensorView prefix_sum,
      const tvm::ffi::TensorView bank,
      const tvm::ffi::TensorView cw,
      const tvm::ffi::TensorView ow,
      const tvm::ffi::TensorView out,
      int64_t nvb,
      double eps,
      int64_t output_mc_ptr,
      int64_t max_blocks,
      bool write_prefix) {
    using namespace host;
    const auto& pull = ref.get()->get_pull_obj();
    auto T_ = SymbolicSize{"local_tokens"};
    auto GT_ = SymbolicSize{"global_tokens"};
    auto H_ = SymbolicSize{"hidden_size"};
    auto NB_ = SymbolicSize{"num_bank_slots"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({T_, H_}).with_dtype<bf16_t>().with_device(device).verify(prefix_sum);
    TensorMatcher({T_, NB_, H_}).with_dtype<bf16_t>().with_device(device).verify(bank);
    TensorMatcher({H_}).with_dtype<bf16_t>().with_device(device).verify(cw).verify(ow);
    TensorMatcher({GT_, H_}).with_dtype<bf16_t>().with_device(device).verify(out);

    const auto num_tokens = static_cast<int64_t>(T_.unwrap());
    const auto global_tokens = static_cast<int64_t>(GT_.unwrap());
    const auto H = static_cast<int64_t>(H_.unwrap());
    const auto NB = static_cast<int64_t>(NB_.unwrap());
    RuntimeCheck(pull.world_size > 1, "fused direct AG requires world_size > 1");
    RuntimeCheck(global_tokens == num_tokens * pull.world_size, "global tokens must equal local tokens * world size");
    RuntimeCheck(H == kDim, "fused direct AG: H must be ", kDim, ", got ", H);
    RuntimeCheck(1 <= nvb && nvb <= kMaxBankRows && nvb <= NB, "fused direct AG: invalid nvb=", nvb, " NB=", NB);
    RuntimeCheck(!write_prefix || nvb < NB, "fused direct AG: write_prefix targets bank row nvb, needs nvb < NB");
    RuntimeCheck(output_mc_ptr != 0, "fused direct AG requires multicast output");
    RuntimeCheck(pull.mc_semaphore != nullptr, "fused direct AG requires a multicast-capable pull plane");
    RuntimeCheck(max_blocks > 0, "fused direct AG requires max_blocks > 0");
    if (num_tokens == 0) return;

    [[maybe_unused]] static const bool attrs_set = [] {
      for (uint32_t i = 1; i <= kMaxBankRows; ++i) {
        RuntimeDeviceCheck(cudaFuncSetAttribute(kAgTable[i], cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
      }
      return true;
    }();

    const auto num_sm = runtime::get_sm_count(device.unwrap().device_id);
    const auto grid = std::min<int64_t>(
        {static_cast<int64_t>(num_sm) * kOccupancy,
         num_tokens,
         max_blocks,
         static_cast<int64_t>(ref.get()->get_pull_blocks())});
    const auto params = AttnResTMAParams{
        .prefix_sum = static_cast<const bf16_t*>(prefix_sum.data_ptr()),
        .bank = static_cast<const bf16_t*>(bank.data_ptr()),
        .cw = static_cast<const bf16_t*>(cw.data_ptr()),
        .ow = static_cast<const bf16_t*>(ow.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .prefix_dst = write_prefix ? static_cast<bf16_t*>(bank.data_ptr()) + nvb * H : nullptr,
        .input_mc = nullptr,
        .residual = nullptr,
        .prefix_out = nullptr,
        .prefix_mc = nullptr,
        .sem_local = pull.semaphores[pull.rank],
        .sem_mc = pull.mc_semaphore,
        .output_mc = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(output_mc_ptr)),
        .scratch = nullptr,
        .world_size = pull.world_size,
        .rank = pull.rank,
        .token_start = static_cast<uint32_t>(pull.rank * num_tokens),
        .num_ar_blocks = 0,
        .num_macros = 0,
        .macro_wave_ends = {},
        .stride_bm = NB * H,
        .eps = static_cast<float>(eps),
        .num_tokens = static_cast<uint32_t>(num_tokens),
    };
    LaunchKernel(grid, kNumThreads, device.unwrap(), kSmemBytes).enable_pdl(true)(kAgTable[nvb], params);
  }

  static void run_pull_ar(
      CommunicatorRef ref,
      const tvm::ffi::TensorView input,
      std::optional<tvm::ffi::TensorView> residual,
      const tvm::ffi::TensorView bank,
      const tvm::ffi::TensorView cw,
      const tvm::ffi::TensorView ow,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView prefix_out,
      const tvm::ffi::TensorView scratch,
      int64_t nvb,
      double eps,
      int64_t input_mc_ptr,
      int64_t prefix_mc_ptr,
      int64_t num_ar_blocks) {
    using namespace host;
    const auto& pull = ref.get()->get_pull_obj();
    auto GT_ = SymbolicSize{"global_tokens"};
    auto H_ = SymbolicSize{"hidden_size"};
    auto NB_ = SymbolicSize{"num_bank_slots"};
    auto S_ = SymbolicSize{"scratch_len"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({GT_, H_}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(input);
    TensorMatcher({GT_, H_}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(out).verify(
        prefix_out);
    if (residual.has_value()) {
      TensorMatcher({GT_, H_}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(residual.value());
    }
    TensorMatcher({GT_, NB_, H_}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(bank);
    TensorMatcher({H_}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(cw).verify(ow);
    TensorMatcher({S_}).with_dtype<int32_t>().with_device(device).verify(scratch);

    const auto global_tokens = static_cast<int64_t>(GT_.unwrap());
    const auto H = static_cast<int64_t>(H_.unwrap());
    const auto NB = static_cast<int64_t>(NB_.unwrap());
    RuntimeCheck(pull.world_size > 1, "fused pull AR requires world_size > 1");
    RuntimeCheck(H == kDim, "fused pull AR: H must be ", kDim, ", got ", H);
    RuntimeCheck(1 <= nvb && nvb <= kMaxBankRows && nvb <= NB, "fused pull AR: invalid nvb=", nvb, " NB=", NB);
    RuntimeCheck(input_mc_ptr != 0 && prefix_mc_ptr != 0, "fused pull AR requires multicast input & prefix ptrs");
    RuntimeCheck(pull.mc_semaphore != nullptr, "fused pull AR requires a multicast-capable pull plane");
    RuntimeCheck(static_cast<int64_t>(S_.unwrap()) >= 2, "fused pull AR scratch too small");
    RuntimeCheck(
        num_ar_blocks >= 0 && num_ar_blocks <= static_cast<int64_t>(kPullArDefaultMaxBlocks),
        "fused pull AR: num_ar_blocks must be in [0, ",
        kPullArDefaultMaxBlocks,
        "], got ",
        num_ar_blocks);
    if (global_tokens == 0) return;

    const void* in_ptr = input.data_ptr();
    const void* pref_ptr = prefix_out.data_ptr();
    const void* out_ptr = out.data_ptr();
    const void* res_ptr = residual.has_value() ? residual.value().data_ptr() : nullptr;
    RuntimeCheck(pref_ptr != res_ptr, "fused pull AR: prefix_out must not alias residual");
    RuntimeCheck(
        out_ptr != in_ptr && out_ptr != pref_ptr && out_ptr != res_ptr,
        "fused pull AR: out must not alias input, prefix_out, or residual");

    runtime::init_per_device(device.unwrap(), [] {
      for (uint32_t i = 1; i <= kMaxBankRows; ++i) {
        runtime::set_max_dynamic_smem(kPullArTable[i], kSmemBytes);
        const auto blocks_per_sm = runtime::get_blocks_per_sm(kPullArTable[i], kNumThreads, kSmemBytes);
        RuntimeCheck(
            blocks_per_sm >= 1u, "fused pull AR requires >= 1 active CTA per SM for co-residency, got ", blocks_per_sm);
      }
    });

    const auto num_sm = static_cast<uint32_t>(runtime::get_sm_count(device.unwrap().device_id));
    const auto cap = pull.capacity;
    RuntimeCheck(
        num_sm >= kPullArReservedSms + 2u && cap >= 2u,
        "fused pull AR requires >= ",
        kPullArReservedSms + 2u,
        " SMs (for ",
        kPullArReservedSms,
        "-SM overlap headroom) and >= 2 pull semaphores, got num_sm=",
        num_sm,
        " cap=",
        cap);
    const uint32_t active_sm = num_sm - kPullArReservedSms;
    const uint32_t default_ar = global_tokens <= 1024 ? kPullArDefaultMaxBlocks : 8u;
    const uint32_t req_ar = num_ar_blocks > 0 ? static_cast<uint32_t>(num_ar_blocks) : default_ar;
    const uint32_t max_ar_for_cap = cap > kPullArMaxMacros ? cap - kPullArMaxMacros : 1u;
    const uint32_t k_ar = std::max<uint32_t>(1u, std::min<uint32_t>({req_ar, active_sm / 2u, max_ar_for_cap}));
    const uint32_t k_bank =
        std::max<uint32_t>(1u, std::min<uint32_t>(active_sm - k_ar, static_cast<uint32_t>(global_tokens)));
    const uint32_t num_waves = (static_cast<uint32_t>(global_tokens) + k_bank - 1u) / k_bank;
    const uint32_t max_macros = std::min<uint32_t>({kPullArMaxMacros, cap - k_ar, num_waves});

    // Macro-wave schedule: balances early Role-B wakeup, L2 prefix residency,
    // multicast-release amortization, and low final Role-B tail drain.
    uint32_t num_macros = 1u;
    uint32_t macro_ends[8] = {num_waves, num_waves, num_waves, num_waves, num_waves, num_waves, num_waves, num_waves};
    if (num_waves >= 40u && max_macros >= 8u) {
      // 8 uniform macro-waves (~12.5% each): keeps prefix slice <= 15 MB (L2-resident) at T >= 8192
      num_macros = 8u;
      for (uint32_t i = 0; i < 7u; ++i) {
        const uint32_t target = ((i + 1u) * num_waves + 4u) / 8u;
        macro_ends[i] = i == 0 ? std::max<uint32_t>(1u, target) : std::max<uint32_t>(macro_ends[i - 1] + 1u, target);
      }
      macro_ends[7] = num_waves;
    } else if (num_waves >= 20u && max_macros >= 6u) {
      // 10% / 18% / 22% / 22% / 18% / 10% (T ~ 2800..5500, incl. 4096)
      num_macros = 6u;
      macro_ends[0] = std::max<uint32_t>(1u, (num_waves * 10u) / 100u);
      macro_ends[1] = std::max<uint32_t>(macro_ends[0] + 1u, (num_waves * 28u) / 100u);
      macro_ends[2] = std::max<uint32_t>(macro_ends[1] + 1u, (num_waves * 50u) / 100u);
      macro_ends[3] = std::max<uint32_t>(macro_ends[2] + 1u, (num_waves * 72u) / 100u);
      macro_ends[4] = std::max<uint32_t>(macro_ends[3] + 1u, (num_waves * 90u) / 100u);
      macro_ends[5] = num_waves;
    } else if (num_waves >= 9u && max_macros >= 4u) {
      // 15% / 35% / 35% / 15% (T ~ 1200..2800, incl. 2048)
      num_macros = 4u;
      macro_ends[0] = std::max<uint32_t>(1u, (num_waves * 15u) / 100u);
      macro_ends[1] = std::max<uint32_t>(macro_ends[0] + 1u, (num_waves * 50u) / 100u);
      macro_ends[2] = std::max<uint32_t>(macro_ends[1] + 1u, (num_waves * 85u) / 100u);
      macro_ends[3] = num_waves;
    } else if (num_waves >= 5u && max_macros >= 3u) {
      // 20% / 55% / 25% (T ~ 650..1200, incl. 1024)
      num_macros = 3u;
      macro_ends[0] = std::max<uint32_t>(1u, (num_waves * 20u) / 100u);
      macro_ends[1] = std::max<uint32_t>(macro_ends[0] + 1u, (num_waves * 75u) / 100u);
      macro_ends[2] = num_waves;
    } else if (num_waves >= 4u && max_macros >= 2u) {
      // 35% / 65% (T ~ 512)
      num_macros = 2u;
      macro_ends[0] = std::max<uint32_t>(1u, (num_waves * 35u) / 100u);
      macro_ends[1] = num_waves;
    }
    const uint32_t grid = k_ar + k_bank;
    RuntimeCheck(
        grid <= active_sm && k_ar + num_macros <= cap,
        "fused pull AR co-residency/semaphore bound violated: grid=",
        grid,
        " active_sm=",
        active_sm,
        " k_ar=",
        k_ar,
        " num_macros=",
        num_macros,
        " cap=",
        cap);

    const auto params = AttnResTMAParams{
        .prefix_sum = nullptr,
        .bank = static_cast<const bf16_t*>(bank.data_ptr()),
        .cw = static_cast<const bf16_t*>(cw.data_ptr()),
        .ow = static_cast<const bf16_t*>(ow.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .prefix_dst = nullptr,
        .input_mc = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(input_mc_ptr)),
        .residual = residual.has_value() ? static_cast<const bf16_t*>(residual.value().data_ptr()) : nullptr,
        .prefix_out = static_cast<bf16_t*>(prefix_out.data_ptr()),
        .prefix_mc = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(prefix_mc_ptr)),
        .sem_local = pull.semaphores[pull.rank],
        .sem_mc = pull.mc_semaphore,
        .output_mc = nullptr,
        .scratch = static_cast<uint32_t*>(scratch.data_ptr()),
        .world_size = pull.world_size,
        .rank = pull.rank,
        .token_start = 0,
        .num_ar_blocks = k_ar,
        .num_macros = num_macros,
        .macro_wave_ends =
            {macro_ends[0],
             macro_ends[1],
             macro_ends[2],
             macro_ends[3],
             macro_ends[4],
             macro_ends[5],
             macro_ends[6],
             macro_ends[7]},
        .stride_bm = NB * H,
        .eps = static_cast<float>(eps),
        .num_tokens = static_cast<uint32_t>(global_tokens),
    };
    LaunchKernel(grid, kNumThreads, device.unwrap(), kSmemBytes).enable_pdl(true)(kPullArTable[nvb], params);
  }
};

// ---------------------------------------------------------------------------
// Cluster-per-token fused Lamport AR + residual + attention-residual + RMSNorm.
// One 16B vector (8 bf16) per thread across a cluster of kClusterSize CTAs,
// ~256 B smem and ~48 regs/thread so the finish kernel co-resides on the same
// SMs as the push kernel via PDL.
// ---------------------------------------------------------------------------

// Threads per CTA of the cluster finish kernel: one 16 B vector each, a row split over kClusterSize CTAs.
template <int64_t kDim, uint32_t kClusterSize>
inline constexpr uint32_t kLamportClusterThreads =
    host::div_ceil(host::div_ceil(static_cast<uint32_t>(kDim / 8), kClusterSize), device::kWarpThreads) *
    device::kWarpThreads;

template <uint32_t kWorldSize>
struct AttnResLamportParams {
  const bf16_t* __restrict__ input;
  const bf16_t* __restrict__ residual;
  bf16_t* __restrict__ prefix_out;
  const bf16_t* __restrict__ bank;
  const bf16_t* __restrict__ cw;
  const bf16_t* __restrict__ ow;
  bf16_t* __restrict__ out;
  int64_t stride_bm;
  float eps;
  uint32_t rank;
  uint32_t num_tokens;
  uint32_t half_vecs;
  device::distributed::PushWorkSpace<kWorldSize> ws;
};

template <int64_t kDim, uint32_t kWorldSize, bool kTwoShot, bool kMcPush>
__global__ __launch_bounds__(128) void attn_res_lamport_push_kernel(
    const __grid_constant__ AttnResLamportParams<kWorldSize> params) {
  using namespace device;
  constexpr uint32_t kVecElems = 16 / sizeof(bf16_t);
  constexpr uint32_t kRowVecs = kDim / kVecElems;
  using vec_t = AlignedVector<bf16x2_t, kVecElems / 2>;
  using Lamport = distributed::LamportTrait<bf16_t, kVecElems, /*kAtom=*/4>;
  PDLWaitPrimary<true>();
  PDLTriggerSecondary<true>();
  const distributed::PushEpoch<kWorldSize> epoch{params.ws};
  const auto r = params.rank;
  const auto total = params.num_tokens * kRowVecs;
  if constexpr (!kTwoShot) {
    if constexpr (kMcPush) {
      auto* const mc_ptr = params.ws.mc_workspace + epoch.slot_offset(r);
      for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        vec_t vec;
        vec.load(params.input, i);
        Lamport::clear_pos_zero(vec.data());
        ptx::st_multimem_16B(vec, mc_ptr, i);
      }
    } else {
      void* push_ptrs[kWorldSize];
#pragma unroll
      for (uint32_t d = 0; d < kWorldSize; ++d) {
        push_ptrs[d] = epoch.slot_ptr(d, r);
      }
      for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        vec_t vec;
        vec.load(params.input, i);
        Lamport::clear_pos_zero(vec.data());
#pragma unroll
        for (uint32_t d = 0; d < kWorldSize; ++d) {
          ptx::st_relaxed_16B(vec, push_ptrs[d], i);
        }
      }
    }
  } else {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
      const auto token = i / kRowVecs;
      const auto owner = token % kWorldSize;
      if (owner == r) continue;
      const auto col = i - token * kRowVecs;
      vec_t vec;
      vec.load(params.input, i);
      Lamport::clear_pos_zero(vec.data());
      ptx::st_relaxed_16B(vec, epoch.slot_ptr(owner, r), (token / kWorldSize) * kRowVecs + col);
    }
  }
}

template <uint32_t kClusterSize, uint32_t kNumWarps, uint32_t kCount>
SGL_DEVICE void
cluster_reduce_sum(const float (&vals)[kCount], float (&warp_tmp)[kNumWarps][kCount], float* cta_arr, float* out_arr) {
  const auto tx = threadIdx.x;
  const auto warp_id = tx / device::kWarpThreads;
  const auto lane_id = tx % device::kWarpThreads;
#pragma unroll
  for (uint32_t k = 0; k < kCount; ++k) {
    const float wsum = device::warp::reduce_sum(vals[k]);
    if (lane_id == 0) warp_tmp[warp_id][k] = wsum;
  }
  __syncthreads();
  if (tx < kCount) {
    float s = 0.f;
#pragma unroll
    for (uint32_t w = 0; w < kNumWarps; ++w) {
      s += warp_tmp[w][tx];
    }
    (kClusterSize > 1 ? cta_arr : out_arr)[tx] = s;
  }
  if constexpr (kClusterSize > 1) {
    device::ptx::bar_cluster_sync();
    if (tx < kCount) {
      float total = 0.f;
#pragma unroll
      for (uint32_t c = 0; c < kClusterSize; ++c) {
        float v;
        asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(device::ptx::mapa_shared(&cta_arr[tx], c)));
        total += v;
      }
      out_arr[tx] = total;
    }
  }
  __syncthreads();
}

template <int64_t kDim, uint32_t kNvb, uint32_t kClusterSize, uint32_t kWorldSize, bool kTwoShot, bool kMcBcast>
__global__ __launch_bounds__(kLamportClusterThreads<kDim, kClusterSize>) void attn_res_fused_lamport_cluster_kernel(
    const __grid_constant__ AttnResLamportParams<kWorldSize> params) {
  using namespace device;
  constexpr uint32_t kVecElems = 16 / sizeof(bf16_t);
  constexpr uint32_t kRowVecs = kDim / kVecElems;
  constexpr uint32_t kBlockVecs = host::div_ceil(kRowVecs, kClusterSize);
  constexpr uint32_t kNumWarps = kLamportClusterThreads<kDim, kClusterSize> / kWarpThreads;
  constexpr uint32_t kFan = kWorldSize > 1 ? kWorldSize - 1 : 1;
  constexpr float kScale = 1.f / static_cast<float>(kDim);
  using vec_t = AlignedVector<bf16x2_t, kVecElems / 2>;
  using Lamport = distributed::LamportTrait<bf16_t, kVecElems, /*kAtom=*/4>;

  __shared__ float warp_bank[kNumWarps][2 * kNvb];
  __shared__ float cta_bank[2 * kNvb];
  __shared__ float cl_bank[2 * kNvb];
  __shared__ float warp_pr[kNumWarps][2];
  __shared__ float cta_pr[2];
  __shared__ float cl_pr[2];
  __shared__ float warp_ssq[kNumWarps][1];
  __shared__ float cta_ssq[1];
  __shared__ float cl_ssq[1];

  // Safe to read the epoch before PDLWaitPrimary (despite the general rule on
  // EpochCounter in communicator.cuh): the push kernel waits at PDLWaitPrimary
  // before triggering us, so any prior epoch.commit() has already finished.
  const distributed::PushEpoch<kWorldSize> epoch{params.ws};
  const auto r = params.rank;
  const auto cluster_id = blockIdx.x / kClusterSize;
  const auto cta_rank = blockIdx.x % kClusterSize;
  const auto n_own = (params.num_tokens + kWorldSize - 1 - r) / kWorldSize;
  uint32_t token = cluster_id;
  // Owner clusters take the lowest block indices so they are dispatched before
  // non-owner clusters that poll for their broadcast.
  if constexpr (kTwoShot) {
    if (cluster_id < n_own) {
      token = r + cluster_id * kWorldSize;
    } else {
      const auto j = cluster_id - n_own;
      const auto q = j / kFan;
      const auto rem = j - q * kFan;
      token = q * kWorldSize + rem + (rem >= r ? 1 : 0);
    }
  }

  const auto vid = cta_rank * kBlockVecs + threadIdx.x;
  const bool valid = (threadIdx.x < kBlockVecs) && (vid < kRowVecs);
  const auto owner = token % kWorldSize;
  const auto row_base = (token / kWorldSize) * kRowVecs;
  const auto global_vid = token * kRowVecs + vid;
  const auto poll_base = epoch.slot_ptr(r);
  const auto slot_vecs = params.ws.slot_bytes / static_cast<uint32_t>(sizeof(vec_t));
  vec_t pos_zero_vec;
  Lamport::fill_pos_zero(pos_zero_vec.data());

  auto finish_lamport = [&](vec_t& prefix_v) {
    if (!valid) return;
    vec_t sum;
    if constexpr (!kTwoShot) {
      vec_t parts[kWorldSize];
      bool pending;
      do {
        pending = false;
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          ptx::ld_relaxed_16B(parts[i], poll_base, i * slot_vecs + global_vid);
        }
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          pending |= Lamport::has_pos_zero(parts[i].data());
        }
      } while (pending);
      sum = device::reduce_vec(parts);
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        ptx::st_global_16B(pos_zero_vec, poll_base, i * slot_vecs + global_vid);
      }
    } else if (owner == r) {
      vec_t parts[kWorldSize];
      vec_t local_vec;
      local_vec.load(params.input, global_vid);
      bool pending;
      do {
        pending = false;
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          if (i != r) ptx::ld_relaxed_16B(parts[i], poll_base, i * slot_vecs + row_base + vid);
        }
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          if (i != r) pending |= Lamport::has_pos_zero(parts[i].data());
        }
      } while (pending);
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        if (i == r) parts[i] = local_vec;
      }
      sum = device::reduce_vec(parts);
      Lamport::clear_pos_zero(sum.data());
      if constexpr (kMcBcast) {
        ptx::st_multimem_16B(sum, params.ws.mc_workspace + epoch.slot_offset(r), params.half_vecs + row_base + vid);
      } else {
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          if (i != r) ptx::st_relaxed_16B(sum, epoch.slot_ptr(i, r), params.half_vecs + row_base + vid);
        }
      }
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        if (i != r) ptx::st_global_16B(pos_zero_vec, poll_base, i * slot_vecs + row_base + vid);
      }
    } else {
      auto* const src = epoch.slot_ptr(r, owner);
      do {
        ptx::ld_relaxed_16B(sum, src, params.half_vecs + row_base + vid);
      } while (Lamport::has_pos_zero(sum.data()));
      ptx::st_global_16B(pos_zero_vec, src, params.half_vecs + row_base + vid);
    }
    if (params.residual != nullptr) {
      vec_t res;
      res.load(params.residual, global_vid);
#pragma unroll
      for (uint32_t k = 0; k < kVecElems / 2; ++k) {
        sum[k] = cast<bf16x2_t>(math::add_f32x2(cast<float2>(sum[k]), cast<float2>(res[k])));
      }
    }
    sum.store(params.prefix_out, global_vid);
    prefix_v = sum;
  };

  // 1. In 2-shot mode, owner CTAs immediately reduce & multicast-broadcast.
  vec_t prefix_v;
  if constexpr (kTwoShot) {
    if (owner == r) finish_lamport(prefix_v);
  }

  // 2. Load cw, ow, and all bank rows into registers, score bank rows (overlapped behind NVLink).
  float2 cw2[kVecElems / 2] = {};
  float2 ow2[kVecElems / 2] = {};
  if (valid) {
    vec_t cw_v, ow_v;
    cw_v.load(params.cw, vid);
    ow_v.load(params.ow, vid);
#pragma unroll
    for (uint32_t j = 0; j < kVecElems / 2; ++j) {
      cw2[j] = cast<float2>(cw_v[j]);
      ow2[j] = cast<float2>(ow_v[j]);
    }
  }

  // Sum of squares and dot with cw over this thread's vector.
  const auto score = [&](const vec_t& v, float& ssq, float& dot) {
    float2 ssq2 = make_float2(0.f, 0.f);
    float2 dot2 = make_float2(0.f, 0.f);
#pragma unroll
    for (uint32_t j = 0; j < kVecElems / 2; ++j) {
      const auto f = cast<float2>(v[j]);
      ssq2 = math::fma_f32x2(f, f, ssq2);
      dot2 = math::fma_f32x2(f, cw2[j], dot2);
    }
    ssq = ssq2.x + ssq2.y;
    dot = dot2.x + dot2.y;
  };

  vec_t bank_v[kNvb];
  float bank_stats[2 * kNvb] = {};
  if (valid) {
    const auto* const bank_tok = params.bank + static_cast<int64_t>(token) * params.stride_bm;
#pragma unroll
    for (uint32_t b = 0; b < kNvb; ++b) {
      bank_v[b].load(bank_tok + static_cast<int64_t>(b) * kDim, vid);
      score(bank_v[b], bank_stats[b], bank_stats[kNvb + b]);
    }
  }
  cluster_reduce_sum<kClusterSize, kNumWarps, 2 * kNvb>(bank_stats, warp_bank, cta_bank, cl_bank);

  float logit[kNvb];
  float run_max = -FLT_MAX;
#pragma unroll
  for (uint32_t b = 0; b < kNvb; ++b) {
    logit[b] = cl_bank[kNvb + b] * rsqrtf(cl_bank[b] * kScale + params.eps);
    run_max = fmaxf(run_max, logit[b]);
  }
  float run_sum = 0.f;
  float2 acc[kVecElems / 2] = {};
#pragma unroll
  for (uint32_t b = 0; b < kNvb; ++b) {
    const float w = exp2f((logit[b] - run_max) * math::log2e);
    run_sum += w;
    if (valid) {
      const float2 w2 = make_float2(w, w);
#pragma unroll
      for (uint32_t j = 0; j < kVecElems / 2; ++j) {
        acc[j] = math::fma_f32x2(w2, cast<float2>(bank_v[b][j]), acc[j]);
      }
    }
  }

  // 3. Poll Lamport AR for non-owners (or all CTAs in 1-shot) straight into prefix_v.
  if constexpr (!kTwoShot) {
    finish_lamport(prefix_v);
  } else if (owner != r) {
    finish_lamport(prefix_v);
  }

  // 4. Score prefix_v, fold into softmax accumulator, and run fused output RMSNorm.
  float pr_stats[2] = {0.f, 0.f};
  if (valid) score(prefix_v, pr_stats[0], pr_stats[1]);
  cluster_reduce_sum<kClusterSize, kNumWarps, 2>(pr_stats, warp_pr, cta_pr, cl_pr);

  const float pr_logit = cl_pr[1] * rsqrtf(cl_pr[0] * kScale + params.eps);
  const float new_max = fmaxf(run_max, pr_logit);
  const float corr = exp2f((run_max - new_max) * math::log2e);
  const float pr_w = exp2f((pr_logit - new_max) * math::log2e);
  run_sum = run_sum * corr + pr_w;

  float ssq_arr[1] = {0.f};
  if (valid) {
    const float2 corr2 = make_float2(corr, corr);
    const float2 pr_w2 = make_float2(pr_w, pr_w);
    float2 ssq2 = make_float2(0.f, 0.f);
#pragma unroll
    for (uint32_t j = 0; j < kVecElems / 2; ++j) {
      acc[j] = math::fma_f32x2(pr_w2, cast<float2>(prefix_v[j]), math::mul_f32x2(acc[j], corr2));
      ssq2 = math::fma_f32x2(acc[j], acc[j], ssq2);
    }
    ssq_arr[0] = ssq2.x + ssq2.y;
  }
  cluster_reduce_sum<kClusterSize, kNumWarps, 1>(ssq_arr, warp_ssq, cta_ssq, cl_ssq);
  if constexpr (kClusterSize > 1) {
    // Arrive now (before out store + self-gather clear) to overlap cluster teardown.
    ptx::bar_cluster_arrive_relaxed();
  }

  if (valid) {
    const float inv_sum = 1.f / run_sum;
    const float scale = inv_sum * rsqrtf(cl_ssq[0] * inv_sum * inv_sum * kScale + params.eps);
    const float2 scale2 = make_float2(scale, scale);
    vec_t out_vec;
#pragma unroll
    for (uint32_t j = 0; j < kVecElems / 2; ++j) {
      out_vec[j] = cast<bf16x2_t>(math::mul_f32x2(math::mul_f32x2(acc[j], scale2), ow2[j]));
    }
    out_vec.store(params.out, global_vid);

    if constexpr (kTwoShot && kMcBcast) {
      if (owner == r) {
        vec_t got;
        do {
          ptx::ld_relaxed_16B(got, poll_base, r * slot_vecs + params.half_vecs + row_base + vid);
        } while (Lamport::has_pos_zero(got.data()));
        ptx::st_global_16B(pos_zero_vec, poll_base, r * slot_vecs + params.half_vecs + row_base + vid);
      }
    }
  }

  if constexpr (kClusterSize > 1) {
    ptx::bar_cluster_wait_acquire();
  }
  PDLWaitPrimary<true>();
  PDLTriggerSecondary<true>();
  __syncthreads();
  epoch.commit();
}

template <int64_t kDim, uint32_t kMaxBankRows, uint32_t kClusterSize, uint32_t kWorldSize, bool kTwoShot>
struct AttnResFusedLamportKernel {
  using KernelFn = void (*)(const AttnResLamportParams<kWorldSize>);
  static constexpr uint32_t kNumThreads = kLamportClusterThreads<kDim, kClusterSize>;

  template <bool kMc, std::size_t... I>
  static constexpr auto make_table(std::index_sequence<I...>) {
    return std::array<KernelFn, kMaxBankRows + 1>{
        nullptr, attn_res_fused_lamport_cluster_kernel<kDim, I + 1, kClusterSize, kWorldSize, kTwoShot, kMc>...};
  }
  // Multicast only changes the 2-shot finish and the 1-shot push, and needs 8+ ranks.
  static constexpr bool kMcFinish = kWorldSize >= 8 && kTwoShot;
  static constexpr bool kMcPush = kWorldSize >= 8 && !kTwoShot;
  static constexpr auto kTableMc = make_table<kMcFinish>(std::make_index_sequence<kMaxBankRows>{});
  static constexpr auto kTableUc = make_table<false>(std::make_index_sequence<kMaxBankRows>{});

  static void
  run(CommunicatorRef ref,
      const tvm::ffi::TensorView input,
      std::optional<tvm::ffi::TensorView> residual,
      const tvm::ffi::TensorView prefix_out,
      const tvm::ffi::TensorView bank,
      const tvm::ffi::TensorView cw,
      const tvm::ffi::TensorView ow,
      const tvm::ffi::TensorView out,
      int64_t nvb,
      double eps) {
    using namespace host;
    const auto& push = ref.get()->get_push_obj();
    RuntimeCheck(push.world_size == kWorldSize, "fused lamport: world_size mismatch");

    auto T_ = SymbolicSize{"num_tokens"};
    auto NB_ = SymbolicSize{"num_bank_slots"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({T_, kDim})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(input)
        .verify(prefix_out)
        .verify(out);
    if (residual.has_value()) {
      TensorMatcher({T_, kDim}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(residual.value());
    }
    TensorMatcher({T_, NB_, kDim}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(bank);
    TensorMatcher({kDim}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(cw).verify(ow);

    const auto num_tokens = static_cast<int64_t>(T_.unwrap());
    const auto NB = static_cast<int64_t>(NB_.unwrap());
    RuntimeCheck(1 <= nvb && nvb <= kMaxBankRows && nvb <= NB, "fused lamport: invalid nvb=", nvb, " NB=", NB);
    if (num_tokens == 0) return;

    constexpr uint32_t kRowVecs = kDim / 8;
    const auto half_vecs = div_ceil(static_cast<uint32_t>(num_tokens), kWorldSize) * kRowVecs;
    const int64_t need_bytes = kTwoShot ? int64_t{2} * half_vecs * 16 : num_tokens * kDim * sizeof(bf16_t);
    const auto ws = push.get_workspace<kWorldSize>(need_bytes);
    const bool multicast = kWorldSize >= 8 && ws.mc_workspace != nullptr;

    const auto params = AttnResLamportParams<kWorldSize>{
        .input = static_cast<const bf16_t*>(input.data_ptr()),
        .residual = residual.has_value() ? static_cast<const bf16_t*>(residual.value().data_ptr()) : nullptr,
        .prefix_out = static_cast<bf16_t*>(prefix_out.data_ptr()),
        .bank = static_cast<const bf16_t*>(bank.data_ptr()),
        .cw = static_cast<const bf16_t*>(cw.data_ptr()),
        .ow = static_cast<const bf16_t*>(ow.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .stride_bm = NB * kDim,
        .eps = static_cast<float>(eps),
        .rank = push.rank,
        .num_tokens = static_cast<uint32_t>(num_tokens),
        .half_vecs = half_vecs,
        .ws = ws,
    };

    const auto push_kernel = multicast ? attn_res_lamport_push_kernel<kDim, kWorldSize, kTwoShot, kMcPush>
                                       : attn_res_lamport_push_kernel<kDim, kWorldSize, kTwoShot, false>;
    const auto push_blocks =
        std::min(push.default_blocks, div_ceil(static_cast<uint32_t>(num_tokens) * kRowVecs, 128u));
    LaunchKernel(push_blocks, 128u, device.unwrap()).enable_pdl(true)(push_kernel, params);

    const auto finish_kernel = multicast ? kTableMc[nvb] : kTableUc[nvb];
    if constexpr (kClusterSize > 1) {
      LaunchKernel(num_tokens * kClusterSize, kNumThreads, device.unwrap())
          .config({.use_pdl = true, .cluster_dim = dim3(kClusterSize, 1, 1)})(finish_kernel, params);
    } else {
      LaunchKernel(num_tokens, kNumThreads, device.unwrap()).enable_pdl(true)(finish_kernel, params);
    }
  }
};

}  // namespace sglang
