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
  // Optional fused NVLS reduce-scatter source. When input_mc is non-null,
  // the producer warp materializes this rank's reduced token shard plus the
  // local residual into prefix_sum/prefix_out before TMA consumes it.
  const uint8_t* input_mc;
  const bf16_t* residual;
  bf16_t* prefix_out;
  device::distributed::Semaphore* sem_local;
  device::distributed::Semaphore* sem_mc;
  uint8_t* output_mc;
  uint32_t world_size;
  uint32_t rank;
  int64_t stride_bm;  // bank stride along T (in elements)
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
          const auto global_token = static_cast<int64_t>(params.rank) * params.num_tokens + token;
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

// kOccupancy > 1 caps the register budget (65536 / (kOccupancy * kNumThreads))
// so that many CTAs actually co-reside; smem must also fit kOccupancy copies.
template <typename Trait, uint32_t kOccupancy>
__global__ void __launch_bounds__(Trait::kNumThreads, kOccupancy)
    attn_res_fused_tma_kernel(const __grid_constant__ AttnResTMAParams params) {
  extern __shared__ char smem_raw[];
  Trait::forward(params, reinterpret_cast<typename Trait::Smem*>(smem_raw));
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
        .sem_local = nullptr,
        .sem_mc = nullptr,
        .output_mc = nullptr,
        .world_size = 0,
        .rank = 0,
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
        .sem_local = pull.semaphores[pull.rank],
        .sem_mc = pull.mc_semaphore,
        .output_mc = nullptr,
        .world_size = pull.world_size,
        .rank = pull.rank,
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
        .sem_local = pull.semaphores[pull.rank],
        .sem_mc = pull.mc_semaphore,
        .output_mc = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(output_mc_ptr)),
        .world_size = pull.world_size,
        .rank = pull.rank,
        .stride_bm = NB * H,
        .eps = static_cast<float>(eps),
        .num_tokens = static_cast<uint32_t>(num_tokens),
    };
    LaunchKernel(grid, kNumThreads, device.unwrap(), kSmemBytes).enable_pdl(true)(kAgTable[nvb], params);
  }
};

// ---------------------------------------------------------------------------
// Cluster-per-token fused Lamport AR + residual + attention-residual + RMSNorm.
// One 16B vector (8 bf16) per thread across a cluster of kClusterSize CTAs,
// ~256 B smem and ~48 regs/thread so the finish kernel co-resides on the same
// SMs as the push kernel via PDL.
// ---------------------------------------------------------------------------

template <uint32_t kWorldSize>
struct AttnResLamportParams {
  const bf16_t* __restrict__ input;
  const bf16_t* __restrict__ residual;
  bf16_t* __restrict__ prefix_out;
  const bf16_t* __restrict__ bank;
  const bf16_t* __restrict__ cw;
  const bf16_t* __restrict__ ow;
  bf16_t* __restrict__ out;
  bf16_t* __restrict__ prefix_dst;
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
    cta_arr[tx] = s;
  }
  __syncthreads();
  if constexpr (kClusterSize > 1) {
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (tx < kCount) {
      const uint32_t local_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&cta_arr[tx]));
      float total = 0.f;
#pragma unroll
      for (uint32_t c = 0; c < kClusterSize; ++c) {
        uint32_t peer_addr;
        float v;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(peer_addr) : "r"(local_addr), "r"(c));
        asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(peer_addr));
        total += v;
      }
      out_arr[tx] = total;
    }
    __syncthreads();
  } else {
    if (tx < kCount) out_arr[tx] = cta_arr[tx];
    __syncthreads();
  }
}

template <int64_t kDim, uint32_t kNvb, uint32_t kClusterSize, uint32_t kWorldSize, bool kTwoShot, bool kMcBcast>
__global__ __launch_bounds__(
    ((kDim / 8 + kClusterSize - 1) / kClusterSize + 31) / 32 *
    32) void attn_res_fused_lamport_cluster_kernel(const __grid_constant__ AttnResLamportParams<kWorldSize> params) {
  using namespace device;
  constexpr uint32_t kVecElems = 16 / sizeof(bf16_t);
  constexpr uint32_t kRowVecs = kDim / kVecElems;
  constexpr uint32_t kBlockVecs = host::div_ceil(kRowVecs, kClusterSize);
  constexpr uint32_t kNumThreads = host::div_ceil(kBlockVecs, kWarpThreads) * kWarpThreads;
  constexpr uint32_t kNumWarps = kNumThreads / kWarpThreads;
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

  PDLTriggerSecondary<true>();
  const distributed::PushEpoch<kWorldSize> epoch{params.ws};
  const auto r = params.rank;
  const auto cluster_id = blockIdx.x / kClusterSize;
  const auto cta_rank = blockIdx.x % kClusterSize;
  const auto n_own = (params.num_tokens + kWorldSize - 1 - r) / kWorldSize;
  uint32_t token = cluster_id;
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
          pending |= ((i != r) & Lamport::has_pos_zero(parts[i].data()));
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
        const auto [a0, a1] = cast<fp32x2_t>(sum[k]);
        const auto [b0, b1] = cast<fp32x2_t>(res[k]);
        sum[k] = cast<bf16x2_t>(fp32x2_t{a0 + b0, a1 + b1});
      }
    }
    sum.store(params.prefix_out, global_vid);
    if (params.prefix_dst != nullptr) {
      sum.store(params.prefix_dst + static_cast<int64_t>(token) * params.stride_bm, vid);
    }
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

  vec_t bank_v[kNvb];
  float bank_stats[2 * kNvb] = {};
  if (valid) {
    const auto* const bank_tok = params.bank + static_cast<int64_t>(token) * params.stride_bm;
#pragma unroll
    for (uint32_t b = 0; b < kNvb; ++b) {
      bank_v[b].load(bank_tok + static_cast<int64_t>(b) * kDim, vid);
      float2 rms2 = make_float2(0.f, 0.f);
      float2 dot2 = make_float2(0.f, 0.f);
#pragma unroll
      for (uint32_t j = 0; j < kVecElems / 2; ++j) {
        const auto f = cast<float2>(bank_v[b][j]);
        rms2 = math::fma_f32x2(f, f, rms2);
        dot2 = math::fma_f32x2(f, cw2[j], dot2);
      }
      bank_stats[b] = rms2.x + rms2.y;
      bank_stats[kNvb + b] = dot2.x + dot2.y;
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
  if (valid) {
    float2 rms2 = make_float2(0.f, 0.f);
    float2 dot2 = make_float2(0.f, 0.f);
#pragma unroll
    for (uint32_t j = 0; j < kVecElems / 2; ++j) {
      const auto f = cast<float2>(prefix_v[j]);
      rms2 = math::fma_f32x2(f, f, rms2);
      dot2 = math::fma_f32x2(f, cw2[j], dot2);
    }
    pr_stats[0] = rms2.x + rms2.y;
    pr_stats[1] = dot2.x + dot2.y;
  }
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
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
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
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  }
  PDLWaitPrimary<true>();
  __syncthreads();
  epoch.commit();
}

template <int64_t kDim, uint32_t kMaxBankRows, uint32_t kClusterSize, uint32_t kWorldSize, bool kTwoShot>
struct AttnResFusedLamportKernel {
  using KernelFn = void (*)(const AttnResLamportParams<kWorldSize>);
  static constexpr uint32_t kBlockVecs = host::div_ceil(static_cast<uint32_t>(kDim / 8), kClusterSize);
  static constexpr uint32_t kNumThreads = host::div_ceil(kBlockVecs, device::kWarpThreads) * device::kWarpThreads;

  template <bool kMc, std::size_t... I>
  static constexpr auto make_table(std::index_sequence<I...>) {
    return std::array<KernelFn, kMaxBankRows + 1>{
        nullptr, attn_res_fused_lamport_cluster_kernel<kDim, I + 1, kClusterSize, kWorldSize, kTwoShot, kMc>...};
  }
  static constexpr auto kTableMc = make_table<true>(std::make_index_sequence<kMaxBankRows>{});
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
      double eps,
      bool write_prefix) {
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
    TensorMatcher({kDim}).with_dtype<bf16_t>().with_device(device).verify(cw).verify(ow);

    const auto num_tokens = static_cast<int64_t>(T_.unwrap());
    const auto NB = static_cast<int64_t>(NB_.unwrap());
    RuntimeCheck(1 <= nvb && nvb <= kMaxBankRows && nvb <= NB, "fused lamport: invalid nvb=", nvb, " NB=", NB);
    RuntimeCheck(!write_prefix || nvb < NB, "fused lamport: write_prefix needs nvb < NB");
    if (num_tokens == 0) return;

    constexpr uint32_t kRowVecs = kDim / 8;
    const auto half_vecs = div_ceil(static_cast<uint32_t>(num_tokens), kWorldSize) * kRowVecs;
    const int64_t need_bytes = kTwoShot ? int64_t{2} * half_vecs * 16 : num_tokens * kDim * sizeof(bf16_t);
    const auto ws = push.get_workspace<kWorldSize>(need_bytes);
    const bool mc_bcast = (kWorldSize >= 8) && (ws.mc_workspace != nullptr);

    const auto params = AttnResLamportParams<kWorldSize>{
        .input = static_cast<const bf16_t*>(input.data_ptr()),
        .residual = residual.has_value() ? static_cast<const bf16_t*>(residual.value().data_ptr()) : nullptr,
        .prefix_out = static_cast<bf16_t*>(prefix_out.data_ptr()),
        .bank = static_cast<const bf16_t*>(bank.data_ptr()),
        .cw = static_cast<const bf16_t*>(cw.data_ptr()),
        .ow = static_cast<const bf16_t*>(ow.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .prefix_dst = write_prefix ? static_cast<bf16_t*>(bank.data_ptr()) + nvb * kDim : nullptr,
        .stride_bm = NB * kDim,
        .eps = static_cast<float>(eps),
        .rank = push.rank,
        .num_tokens = static_cast<uint32_t>(num_tokens),
        .half_vecs = half_vecs,
        .ws = ws,
    };

    const auto push_kernel = mc_bcast ? attn_res_lamport_push_kernel<kDim, kWorldSize, kTwoShot, true>
                                      : attn_res_lamport_push_kernel<kDim, kWorldSize, kTwoShot, false>;
    LaunchKernel(push.default_blocks, 128u, device.unwrap()).enable_pdl(true)(push_kernel, params);

    const auto finish_kernel = mc_bcast ? kTableMc[nvb] : kTableUc[nvb];
    if constexpr (kClusterSize > 1) {
      LaunchKernel(num_tokens * kClusterSize, kNumThreads, device.unwrap())
          .config({.use_pdl = true, .cluster_dim = dim3(kClusterSize, 1, 1)})(finish_kernel, params);
    } else {
      LaunchKernel(num_tokens, kNumThreads, device.unwrap()).enable_pdl(true)(finish_kernel, params);
    }
  }
};

}  // namespace sglang
