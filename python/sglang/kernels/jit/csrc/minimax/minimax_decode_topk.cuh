#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>
#if SGL_ARCH_BLACKWELL_OR_GREATER
#include <sgl_kernel/runtime.cuh>

#include <cooperative_groups.h>
#endif

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cfloat>
#include <cstdint>
#ifdef USE_ROCM
static constexpr unsigned long long kWarpSyncMask = 0xFFFFFFFFFFFFFFFFull;
// The JIT passes the wave size on wave32 GPUs (gfx1250); wave64 keeps this default.
#ifndef SGL_ROCM_WARP_SIZE
#define SGL_ROCM_WARP_SIZE 64
#endif
#else
#include <math_constants.h>
static constexpr unsigned int kWarpSyncMask = 0xFFFFFFFFu;
#endif

namespace sglang {

// Block top-k selection over a per-(head, batch) row of block scores, run by one
// CTA of TopKTrait::kCTASize threads. Picks the `topk` highest-scoring block ids
// (k_eff = min(topk, num_blocks)). Three size regimes, chosen by num_blocks:
//   * <= kSmallThreshold : O(n^2) rank-by-compare (no radix).
//   * <= kCTASize        : 4-pass 8-bit radix, one element per thread in a reg.
//   * <= kMaxNumBlocks   : 4-pass 8-bit radix, kIters elements per thread cached
//                          in registers (row read from global exactly once);
//                          liveness is a uint32_t bitmask, selection is an
//                          in-loop scatter -- nothing is cached in shared memory.
// The trivial case num_blocks <= topk (every block selected) is handled by the
// kernels below, outside the Trait.
//
// On ROCm every regime is replaced by rocm_hist_select over a packed
// (score, ~id) u64 total order: one coarse histogram round (256 bins for
// n <= 1024, else 2048), 11-bit refine rounds while > kRocmCap candidates
// remain, then a wave-0 bitonic-sort finish.
template <uint32_t kNumThreads = 512>
struct TopKTraitImpl {
  // Also sizes the kernels' smem staging for the ascending-order emit; the
  // block-id path's test contract goes up to topk == 64.
  static constexpr uint32_t kMaxTopK = 64;
  static constexpr uint32_t kCTASize = kNumThreads;
  static constexpr uint32_t kNumWarps = kCTASize / device::kWarpThreads;
  // Must match _MAX_NUM_BLOCKS in ops/attention/minimax_decode_topk.py.
  static constexpr uint32_t kMaxNumBlocks = 16384;  // block topk
#ifndef USE_ROCM
  // Smallest register bucket for the multi-element radix path; the launchers
  // instantiate larger ones on demand up to kMaxNumBlocks.
  static constexpr uint32_t kMinNumBlocksBucket = 4096;
#endif
  static constexpr uint32_t kSmallThreshold = 8 * kNumWarps;
  static constexpr uint32_t kRadixBits = 8;
  static constexpr uint32_t kRadixSize = 1 << kRadixBits;
  static constexpr float kNegInf = -std::numeric_limits<float>::infinity();
#ifdef USE_ROCM
  static constexpr uint32_t kWaveSize = SGL_ROCM_WARP_SIZE;  // physical wave, not the logical-32 kWarpThreads
  static constexpr uint32_t kNumWaves = kCTASize / kWaveSize;
  static constexpr uint32_t kRocmBins = 2048;          // refine rounds (11-bit); round 1 may use 256
  static constexpr uint32_t kRocmCap = 2 * kWaveSize;  // max candidates for the bitonic-sort finish
#endif

  struct Smem {
    uint32_t warp_sum[kNumWarps];
    alignas(128) uint32_t counter;
    alignas(128) uint32_t threshold_bin;
    uint32_t equal_count;
    uint32_t above_count;
    uint32_t histogram[2][kRadixSize];    // 8 bit radix
    float small_scores[kSmallThreshold];  // small (O(n^2)) path only
#ifdef USE_ROCM
    // Histogram-select path only.
    uint32_t rocm_hist[kRocmBins];
    uint32_t rocm_wave_sums[kNumWaves];
    uint32_t rocm_thr_bin;
    uint32_t rocm_above;  // count strictly above the threshold bin this round
    uint32_t rocm_equal;  // count inside the threshold bin this round
    uint32_t rocm_emit;   // output ticket counter for early (above-bin) emits
    uint32_t rocm_stage_count;
    uint64_t rocm_stage[kRocmCap];
#endif
  };

#ifdef USE_ROCM
  // Packed (score desc, block id asc) total order. High half: monotone
  // fp32->u32 key (NaN -> -inf); key(-inf) > 0, so packed == 0 is the "no
  // element" sentinel. The ~id low half makes packed values unique and lower
  // block ids win score ties.
  SGL_DEVICE static uint64_t pack_score_id(float x, uint32_t idx) {
    if (x != x) x = kNegInf;
    const uint32_t b = __float_as_uint(x);
    const uint32_t key = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return (static_cast<uint64_t>(key) << 32) | (0xFFFFFFFFu - idx);
  }

  // Find the bin holding the topk_remain-th largest element counted in
  // smem->rocm_hist[0..2^kBits) (thread tx owns kPer consecutive bins);
  // publishes the bin, the count strictly above it, and the count inside it.
  template <uint32_t kBits>
  SGL_DEVICE static void rocm_find_threshold(const uint32_t topk_remain, Smem* smem) {
    constexpr uint32_t kB = 1u << kBits;
    constexpr uint32_t kPer = kB >= kCTASize ? kB / kCTASize : 1;
    const uint32_t tx = threadIdx.x;
    const uint32_t wave = tx / kWaveSize;
    const uint32_t lane = tx % kWaveSize;
    const bool own = (kB >= kCTASize) || (tx < kB);

    uint32_t loc[kPer];
    uint32_t lsum = 0;
#pragma unroll
    for (uint32_t j = 0; j < kPer; ++j) {
      loc[j] = own ? smem->rocm_hist[tx * kPer + j] : 0;
      lsum += loc[j];
    }
    uint32_t inc = lsum;
#pragma unroll
    for (uint32_t offset = 1; offset < kWaveSize; offset <<= 1) {
      const uint32_t n = __shfl_up(inc, offset, kWaveSize);
      if (lane >= offset) inc += n;
    }
    if (lane == kWaveSize - 1) smem->rocm_wave_sums[wave] = inc;
    __syncthreads();
    uint32_t wave_prefix = 0;
    uint32_t total = 0;
#pragma unroll
    for (uint32_t w = 0; w < kNumWaves; ++w) {
      const uint32_t v = smem->rocm_wave_sums[w];
      total += v;
      wave_prefix += w < wave ? v : 0;
    }
    uint32_t prefix = wave_prefix + inc - lsum;  // count in bins before tx's first bin
#pragma unroll
    for (uint32_t j = 0; j < kPer; ++j) {
      const uint32_t above = total - (prefix + loc[j]);  // strictly above bin tx*kPer+j
      if (own && above < topk_remain && above + loc[j] >= topk_remain) {
        smem->rocm_thr_bin = tx * kPer + j;
        smem->rocm_above = above;
        smem->rocm_equal = loc[j];
      }
      prefix += loc[j];
    }
    __syncthreads();
  }

  // One histogram round over the live elements' key bits [shift, shift+kBits):
  // bins above the threshold bin are emitted immediately (ticket order; callers
  // re-sort), bins below die, the threshold bin survives to the next round.
  // Ends with a barrier: rocm_emit is re-armed next round.
  template <uint32_t kBits, uint32_t kSlots>
  SGL_DEVICE static void rocm_hist_round(
      uint64_t (&packed)[kSlots],
      bool (&live)[kSlots],
      const int shift,
      const uint32_t topk,
      uint32_t& topk_remain,
      uint32_t& cand_count,
      int32_t* __restrict__ topk_out,
      Smem* smem) {
    constexpr uint32_t kB = 1u << kBits;
    const uint32_t tx = threadIdx.x;
    for (uint32_t i = tx; i < kB; i += kCTASize)
      smem->rocm_hist[i] = 0;
    if (tx == 0) smem->rocm_emit = topk - topk_remain;
    __syncthreads();
#pragma unroll
    for (uint32_t s = 0; s < kSlots; ++s)
      if (live[s]) atomicAdd(&smem->rocm_hist[(packed[s] >> shift) & (kB - 1)], 1);
    __syncthreads();

    rocm_find_threshold<kBits>(topk_remain, smem);
    const uint32_t thr = smem->rocm_thr_bin;
    const uint32_t above = smem->rocm_above;
    const uint32_t equal = smem->rocm_equal;

#pragma unroll
    for (uint32_t s = 0; s < kSlots; ++s) {
      if (live[s]) {
        const uint32_t bin = (packed[s] >> shift) & (kB - 1);
        if (bin > thr) {
          const uint32_t p = atomicAdd(&smem->rocm_emit, 1);
          topk_out[p] = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(packed[s]));
          live[s] = false;
        } else if (bin < thr) {
          live[s] = false;
        }
      }
    }
    topk_remain -= above;
    cand_count = equal;
    __syncthreads();
  }

  // Stage the <= kRocmCap survivors to LDS; wave 0 bitonic-sorts all kRocmCap
  // slots (element e = lane + kWaveSize*r held as v0/v1, descending, sentinel-0
  // padded) and emits the first topk_remain elements in parallel.
  template <uint32_t kSlots>
  SGL_DEVICE static void rocm_sort_finish(
      uint64_t (&packed)[kSlots],
      bool (&live)[kSlots],
      const uint32_t topk,
      const uint32_t topk_remain,
      int32_t* __restrict__ topk_out,
      Smem* smem) {
    const uint32_t tx = threadIdx.x;
    const uint32_t wave = tx / kWaveSize;
    const uint32_t lane = tx % kWaveSize;
    if (tx == 0) smem->rocm_stage_count = 0;
    __syncthreads();
#pragma unroll
    for (uint32_t s = 0; s < kSlots; ++s) {
      if (live[s]) {
        const uint32_t p = atomicAdd(&smem->rocm_stage_count, 1);
        if (p < kRocmCap) smem->rocm_stage[p] = packed[s];
      }
    }
    __syncthreads();
    const uint32_t nc = smem->rocm_stage_count < kRocmCap ? smem->rocm_stage_count : kRocmCap;
    if (wave == 0) {
      static_assert(kRocmCap == 2 * kWaveSize);
      uint64_t v0 = lane < nc ? smem->rocm_stage[lane] : 0;
      uint64_t v1 = lane + kWaveSize < nc ? smem->rocm_stage[lane + kWaveSize] : 0;
#pragma unroll
      for (uint32_t kk = 2; kk <= 2 * kWaveSize; kk <<= 1) {
#pragma unroll
        for (uint32_t j = kWaveSize; j >= 1; j >>= 1) {
          if (j >= kk) continue;
          // element e is in a descending run iff (e & kk) == 0 (final pass kk=kRocmCap: all descending)
          if (j == kWaveSize) {  // widest exchange pairs v0 (e=lane) with v1 (e=lane+kWaveSize)
            const bool desc = ((lane & kk) == 0) || kk == 2 * kWaveSize;
            const uint64_t hi = v0 > v1 ? v0 : v1;
            const uint64_t lo = v0 > v1 ? v1 : v0;
            v0 = desc ? hi : lo;
            v1 = desc ? lo : hi;
          } else {
            const uint64_t o0 = __shfl_xor(v0, j, kWaveSize);
            const uint64_t o1 = __shfl_xor(v1, j, kWaveSize);
            const bool lower = (lane & j) == 0;
            const bool desc0 = ((lane & kk) == 0) || kk == 2 * kWaveSize;
            const bool desc1 = (((lane + kWaveSize) & kk) == 0) || kk == 2 * kWaveSize;
            const bool take_max0 = (lower == desc0);
            const bool take_max1 = (lower == desc1);
            v0 = (take_max0 == (o0 > v0)) ? o0 : v0;
            v1 = (take_max1 == (o1 > v1)) ? o1 : v1;
          }
        }
      }
      // descending order: e-th largest at e = lane (r = 0); topk_remain <= kMaxTopK
      const uint32_t base = topk - topk_remain;
      if (lane < topk_remain) topk_out[base + lane] = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(v0));
      if constexpr (kWaveSize < kMaxTopK) {  // wave32 holds the rest in v1
        const uint32_t e = lane + kWaveSize;
        if (e < topk_remain) topk_out[base + e] = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(v1));
      }
    }
  }

  // Round-1 bin count for a dispatch bucket: 256 bins up to 1024 rows, else 2048.
  static constexpr uint32_t round1_bits(uint32_t bucket_capacity) {
    return bucket_capacity <= 1024 ? 8 : 11;
  }

  // Load the row once into registers (wave-contiguous), run histogram rounds
  // until <= kRocmCap candidates remain (the shift ladder covers the whole
  // 64-bit key and keys are unique, so the loop terminates), then sort the
  // survivors on wave 0. topk_out[0, topk) holds the exact top-k set in
  // unspecified order. Callers guarantee num_blocks > topk.
  template <uint32_t kSlots, uint32_t kBits1>
  SGL_DEVICE static void rocm_hist_select(
      const float* __restrict__ scores,
      const uint32_t num_blocks,
      int32_t* __restrict__ topk_out,
      const uint32_t topk,
      Smem* smem) {
    const uint32_t tx = threadIdx.x;
    const uint32_t wave = tx / kWaveSize;
    const uint32_t lane = tx % kWaveSize;

    uint64_t packed[kSlots];
    bool live[kSlots];
#pragma unroll
    for (uint32_t s = 0; s < kSlots; ++s) {
      const uint32_t idx = (s * kNumWaves + wave) * kWaveSize + lane;
      const bool in = idx < num_blocks;
      packed[s] = in ? pack_score_id(scores[idx], idx) : 0;
      live[s] = in;
    }

    uint32_t topk_remain = topk;
    uint32_t cand_count = num_blocks;
    if (cand_count > kRocmCap) {
      rocm_hist_round<kBits1>(
          packed, live, 64 - static_cast<int>(kBits1), topk, topk_remain, cand_count, topk_out, smem);
      int shift = 64 - static_cast<int>(kBits1);
      // The shift ladder covers all 64 key bits in kMaxRefineRounds, and keys
      // are unique, so cand_count <= 1 by the last round; the explicit bound
      // makes a broken-invariant failure degrade to the sort-finish clamp
      // instead of a device hang.
      constexpr int kMaxRefineRounds = (64 + 10) / 11 + 1;
      for (int round = 0; round < kMaxRefineRounds && cand_count > kRocmCap; ++round) {
        shift -= 11;
        if (shift < 0) shift = 0;
        rocm_hist_round<11>(packed, live, shift, topk, topk_remain, cand_count, topk_out, smem);
      }
    }
    rocm_sort_finish(packed, live, topk, topk_remain, topk_out, smem);
  }
#endif  // USE_ROCM

  // kMaxBlocks is the CUDA register bucket; ROCm sizes its slots from
  // num_blocks at run time instead.
  template <uint32_t kMaxBlocks = kMaxNumBlocks>
  SGL_DEVICE static void forward(
      const float* __restrict__ scores,
      const uint32_t num_blocks,
      int32_t* __restrict__ topk_out,
      const uint32_t topk,
      Smem* smem) {
#ifdef USE_ROCM
    // Smallest register footprint that covers the row.
    if (num_blocks <= 1 * kCTASize) {
      rocm_hist_select<1, round1_bits(1 * kCTASize)>(scores, num_blocks, topk_out, topk, smem);
    } else if (num_blocks <= 2 * kCTASize) {
      rocm_hist_select<2, round1_bits(2 * kCTASize)>(scores, num_blocks, topk_out, topk, smem);
    } else if (num_blocks <= 4 * kCTASize) {
      rocm_hist_select<4, 11>(scores, num_blocks, topk_out, topk, smem);
    } else if (num_blocks <= 8 * kCTASize) {
      rocm_hist_select<8, 11>(scores, num_blocks, topk_out, topk, smem);
    } else if (num_blocks <= 16 * kCTASize) {
      rocm_hist_select<16, 11>(scores, num_blocks, topk_out, topk, smem);
    } else {
      // 32 slots are only needed (and only instantiated) when 16 * kCTASize
      // cannot reach kMaxNumBlocks.
      static_assert(16 * kCTASize >= kMaxNumBlocks || 32 * kCTASize >= kMaxNumBlocks);
      if constexpr (16 * kCTASize < kMaxNumBlocks) {
        rocm_hist_select<32, 11>(scores, num_blocks, topk_out, topk, smem);
      }
    }
    return;
#else
    using namespace device;
    const auto tx = threadIdx.x;
    __builtin_assume(tx < kCTASize);
    const auto warp_id = tx / kWarpThreads;
    const auto lane_id = tx % kWarpThreads;

    constexpr auto is_greater = [](float x, float y, int32_t delta) {
      return (x > y) || ((x == y) && delta < 0);  // lower block id wins
    };
    constexpr auto clip_nan = [](float x) { return x != x ? kNegInf : x; };
    constexpr auto score_to_key = [](float x) {
      uint32_t b = __float_as_uint(x);
      return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    };
    // Find the radix bin holding the topk_remain-th largest of `total_active`
    // elements currently counted in `histogram`. Writes threshold_bin (the bin),
    // above_count (elements strictly above it), equal_count (elements in it).
    const auto find_threshold = [&](uint32_t* histogram, uint32_t total_active, uint32_t topk_remain) {
      using namespace device;
      uint32_t hist_val = 0;
      uint32_t warp_inc = 0;
      if (tx < kRadixSize) {
        hist_val = histogram[tx];
        warp_inc = warp::inclusive_sum(hist_val, lane_id);
        if (lane_id == kWarpThreads - 1) smem->warp_sum[warp_id] = warp_inc;
      }
      __syncthreads();
      if (tx < kRadixSize) {
        const auto inter = warp::reduce_sum(lane_id < warp_id ? smem->warp_sum[lane_id] : 0);
        const auto prefix = inter + warp_inc;      // count in bins [0, tx]
        const auto above = total_active - prefix;  // count in bins ABOVE tx
        if (above < topk_remain && above + hist_val >= topk_remain) {
          smem->threshold_bin = tx;
          smem->above_count = above;
          smem->equal_count = hist_val;
        }
      }
      __syncthreads();
    };
    // Number of threads with a lower tx whose `flag` is set; called by the whole
    // CTA. Final-round ties are exactly equal scores; ranking them by block id
    // makes the selection deterministic (lower id wins, as in the small path).
    const auto block_rank = [&](bool flag) -> uint32_t {
      using namespace device;
      const uint32_t ballot = __ballot_sync(kWarpSyncMask, flag);
      if (lane_id == 0) smem->warp_sum[warp_id] = __popc(ballot);
      __syncthreads();
      uint32_t base = 0;
      for (uint32_t w = 0; w < warp_id; ++w)
        base += smem->warp_sum[w];
      __syncthreads();  // warp_sum is reused by the next call
      return base + __popc(ballot & ((1u << lane_id) - 1u));
    };

    if (num_blocks <= kSmallThreshold) {
      // O(n^2) compare: each block's rank = #blocks that outrank it; the ones
      // with rank < topk are selected (rank is its position in topk_out).
      static_assert(kSmallThreshold <= kCTASize);
      if (tx < num_blocks) smem->small_scores[tx] = clip_nan(scores[tx]);
      __syncthreads();
      constexpr uint32_t kNumCandidates = kSmallThreshold / kNumWarps;
      constexpr uint32_t kNumTargets = kSmallThreshold / kWarpThreads;
      float candidates[kNumCandidates];
      float target[kNumTargets];
#pragma unroll
      for (uint32_t i = 0; i < kNumTargets; ++i) {
        const auto idx = lane_id + i * kWarpThreads;
        target[i] = (idx < num_blocks) ? smem->small_scores[idx] : kNegInf;
      }
#pragma unroll
      for (uint32_t i = 0; i < kNumCandidates; ++i) {
        const auto idx = warp_id + i * kNumWarps;
        candidates[i] = (idx < num_blocks) ? smem->small_scores[idx] : kNegInf;
      }

#pragma unroll
      for (uint32_t i = 0; i < kNumCandidates; ++i) {
        const int32_t idx = warp_id + i * kNumWarps;
        if (idx >= static_cast<int32_t>(num_blocks)) break;
        uint32_t rank = 0;
#pragma unroll
        for (uint32_t j = 0; j < kNumTargets; ++j) {
          const int32_t delta = lane_id + j * kWarpThreads - idx;
          // partial rank = how many of this lane's targets outrank the candidate
          rank += is_greater(target[j], candidates[i], delta);
        }
        // full rank = sum of the per-lane partial ranks across the warp
        rank = warp::reduce_sum(rank);
        if (rank < topk) topk_out[rank] = idx;
      }
    } else if (num_blocks <= kCTASize) {
      // 4-pass 8-bit radix select, one element per thread held in a register.
      bool active = tx < num_blocks;
      const auto value = active ? clip_nan(scores[tx]) : kNegInf;
      const auto key = score_to_key(value);
      uint32_t topk_remain = topk;
      uint32_t write_pos = topk;  // sentinel: not selected
      if (tx < kRadixSize) smem->histogram[0][tx] = 0;
      if (tx == kRadixSize) smem->counter = 0;
      __syncthreads();
      uint32_t total_active = num_blocks;

#pragma unroll
      for (int round = 0; round < 4; round++) {
        const uint32_t shift = 24 - round * 8;
        const uint32_t bin = (key >> shift) & 0xFFu;
        const auto hist_idx = round % 2;
        const auto histogram = smem->histogram[hist_idx];

        if (active) atomicAdd(&histogram[bin], 1);
        if (round < 3 && tx < kRadixSize) smem->histogram[hist_idx ^ 1][tx] = 0;
        __syncthreads();

        find_threshold(histogram, total_active, topk_remain);

        const auto threshold_bin = smem->threshold_bin;
        const auto above_count = smem->above_count;
        const auto equal_count = smem->equal_count;

        if (round < 3) total_active = equal_count;
        topk_remain -= above_count;

        // scatter: above -> selected now; equal at the last pass -> lowest ids first
        if (active) {
          if (bin > threshold_bin) {
            write_pos = atomicAdd(&smem->counter, 1);
            active = false;
          } else if (bin < threshold_bin) {
            active = false;
          }
          // bin == threshold: stays active (for the next pass, or as a tie below)
        }
        if (round == 3) {
          if (equal_count <= topk_remain) {
            // Every tie is selected, so slot order is free (the output is sorted).
            if (active) write_pos = atomicAdd(&smem->counter, 1);
          } else {
            const auto rank = block_rank(active);
            if (active && rank < topk_remain) write_pos = topk - topk_remain + rank;
          }
        }

        if (round == 3 || topk_remain == 0) break;
      }

      if (write_pos < topk) topk_out[write_pos] = tx;
    } else {
      // num_blocks in (kCTASize, kMaxBlocks]: each thread caches its (up to
      // kIters) slice of the row in registers -- read from global exactly ONCE --
      // then runs the same 4-pass radix select as the single-element path looped
      // over those slots. Liveness is a uint32_t bitmask (bit i = slot i still in
      // the running set), so there is no per-element flag array; selection is an
      // in-loop scatter, so there is no per-element position array. Nothing is
      // cached in shared memory beyond the histogram.
      constexpr uint32_t kIters = kMaxBlocks / kCTASize;
      static_assert(kIters <= 32, "active liveness is packed into a uint32_t");
      static_assert(kMaxBlocks % kCTASize == 0, "bucket must be a multiple of kCTASize");
      uint32_t key[kIters];
      uint32_t active = 0;
#pragma unroll
      for (uint32_t i = 0; i < kIters; ++i) {
        const uint32_t idx = i * kCTASize + tx;
        if (idx < num_blocks) {
          key[i] = score_to_key(clip_nan(scores[idx]));
          active |= 1u << i;
        }
      }
      if (tx < kRadixSize) smem->histogram[0][tx] = 0;
      if (tx == kRadixSize) smem->counter = 0;
      __syncthreads();

      uint32_t topk_remain = topk;
      uint32_t total_active = num_blocks;

#pragma unroll
      for (int round = 0; round < 4; ++round) {
        const uint32_t shift = 24 - round * 8;
        const auto hb = round & 1;

#pragma unroll
        for (uint32_t i = 0; i < kIters; ++i)
          if (active & (1u << i)) atomicAdd(&smem->histogram[hb][(key[i] >> shift) & 0xFFu], 1);
        if (round < 3 && tx < kRadixSize) smem->histogram[hb ^ 1][tx] = 0;
        __syncthreads();

        find_threshold(smem->histogram[hb], total_active, topk_remain);
        const auto threshold_bin = smem->threshold_bin;
        const auto above_count = smem->above_count;
        const auto equal_count = smem->equal_count;

        if (round < 3) total_active = equal_count;
        topk_remain -= above_count;

#pragma unroll
        for (uint32_t i = 0; i < kIters; ++i) {
          if (active & (1u << i)) {
            const uint32_t bin = (key[i] >> shift) & 0xFFu;
            if (bin > threshold_bin) {
              topk_out[atomicAdd(&smem->counter, 1)] = i * kCTASize + tx;
              active &= ~(1u << i);
            } else if (bin < threshold_bin) {
              active &= ~(1u << i);
            }
            // bin == threshold: slot stays live (for the next pass, or as a tie below)
          }
        }
        if (round == 3 && equal_count <= topk_remain) {
          // Every tie is selected, so slot order is free (the output is sorted).
#pragma unroll
          for (uint32_t i = 0; i < kIters; ++i)
            if (active & (1u << i)) topk_out[atomicAdd(&smem->counter, 1)] = i * kCTASize + tx;
        } else if (round == 3) {
          // Ties in block-id order: slot i holds ids i * kCTASize + tx, so slots
          // are ranked in turn and each slot's ties by tx.
          uint32_t taken = 0;
          for (uint32_t i = 0; i < kIters && taken < topk_remain; ++i) {
            const bool tie = (active >> i) & 1u;
            const uint32_t num_ties = __syncthreads_count(tie);
            if (num_ties == 0) continue;
            const auto rank = taken + block_rank(tie);
            if (tie && rank < topk_remain) topk_out[topk - topk_remain + rank] = i * kCTASize + tx;
            taken += num_ties;
          }
        }

        if (round == 3 || topk_remain == 0) break;
      }
    }
#endif  // !USE_ROCM
  }
};

// CUDA uses only the 512-thread instantiation; ROCm launchers pick 1024
// threads when max_seqblock > 1024.
using TopKTrait = TopKTraitImpl<512>;
#ifdef USE_ROCM
using TopKTraitWide = TopKTraitImpl<1024>;
#else
// Smallest instantiated bucket covering max_seqblock, so a short row is not
// charged the register footprint of the largest one.
inline uint32_t topk_bucket_for(int max_seqblock) {
  const auto n = static_cast<uint32_t>(max_seqblock);
  if (n <= TopKTrait::kMinNumBlocksBucket) return TopKTrait::kMinNumBlocksBucket;          // 4096
  if (n <= 2 * TopKTrait::kMinNumBlocksBucket) return 2 * TopKTrait::kMinNumBlocksBucket;  // 8192
  return TopKTrait::kMaxNumBlocks;                                                         // 16384
}
#endif

// -------------------------------------------------------------------------
// Kernels: one CTA (kCTASize threads) per (head, batch) row. The trivial case
// num_blocks <= topk (every block selected) is special-judged here, outside the
// Trait; otherwise the Trait selects the top-k block ids.
// -------------------------------------------------------------------------

// Block-id output: topk_idx[h, b, 0:k_eff) = selected block ids (sorted
// ascending), [k_eff:topk) = -1. Ascending order is a hard requirement of the
// MSA fmha_sm100 consumer (kv_block_indexes must be strictly ascending; its
// sorted-order early-exit otherwise mis-masks the partial last block).
//
// kEarlyRelease (block-id output only): a trivial row reads no score, so it emits
// its identity list and exits before waiting on the score producer; a selecting
// CTA triggers its programmatic dependents right after that wait, so a PDL-launched
// consumer starts its producer-independent prologue while the selection runs (its
// griddepcontrol.wait still waits for this whole grid). Requires that seq_lens is
// not written by the score producer.
template <
    typename SeqLenT,
    bool kUsePDL,
    typename TopKTrait,
    uint32_t kMaxBlocks = TopKTrait::kMaxNumBlocks,
    bool kEarlyRelease = false>
__global__ void minimax_decode_topk_block_kernel(
    const float* __restrict__ score,
    const SeqLenT* __restrict__ seq_lens,
    int32_t* __restrict__ topk_idx,
    int batch,
    int num_heads,
    int max_seqblock,
    int block_size,
    int topk) {
  const int b = blockIdx.x;  // grid.x = batch
  const int h = blockIdx.y;  // grid.y = num_heads
  const int tx = threadIdx.x;

  // seq_lens is from an earlier kernel; prefetch it (and the cheap setup) before
  // waiting on the score producer so the prologue overlaps its tail (PDL).
  const int64_t seq_len = static_cast<int64_t>(seq_lens[b]);
  const int num_blocks_raw = static_cast<int>((seq_len + block_size - 1) / block_size);
  // Never scan past the materialized score columns.
  const int num_blocks = num_blocks_raw < max_seqblock ? num_blocks_raw : max_seqblock;
  int32_t* __restrict__ out = topk_idx + (static_cast<int64_t>(h) * batch + b) * topk;
  if constexpr (!kEarlyRelease) device::PDLWaitPrimary<kUsePDL>();

  if (num_blocks <= topk) {  // trivial: identity, -1 padded
    for (int i = tx; i < topk; i += TopKTrait::kCTASize)
      out[i] = (i < num_blocks) ? i : -1;
    return;
  }
  if constexpr (kEarlyRelease) {
    device::PDLWaitPrimary<kUsePDL>();
    device::PDLTriggerSecondary<kUsePDL>();
  }

  const float* __restrict__ row = score + (static_cast<int64_t>(h) * batch + b) * max_seqblock;
  __shared__ typename TopKTrait::Smem smem;
  __shared__ int32_t s_topk[TopKTrait::kMaxTopK];
  TopKTrait::template forward<kMaxBlocks>(
      row, static_cast<uint32_t>(num_blocks), s_topk, static_cast<uint32_t>(topk), &smem);
  __syncthreads();  // s_topk fully written before the sort reads it

  // Emit ascending: num_blocks > topk here, so all topk slots hold distinct
  // ids and rank(v) = |{x : x < v}| is a permutation. deepseek_v4
  // topk_impl.cuh warp sort (32x32 / 64x64 branches; topk <= kMaxTopK = 64):
  // lanes hold the elements in registers (INT32_MAX sentinel past topk), warp
  // w ranks targets {w, w + kNumWarps, ...} via ballot+popc, lane 0 emits.
  static_assert(TopKTrait::kMaxTopK <= 2 * device::kWarpThreads);
#ifdef USE_ROCM
  // Physical waves (not logical-32 warps) stride the targets. One ballot covers
  // topk <= kMaxTopK = 64 on wave64; on wave32 each lane holds two elements.
  {
    constexpr uint32_t kWave = TopKTrait::kWaveSize;
    static_assert(TopKTrait::kMaxTopK <= 64 && kWave >= 32);
    const uint32_t wave = tx / kWave;
    const uint32_t lane = tx % kWave;
    const int32_t tie = (lane < static_cast<uint32_t>(topk)) ? s_topk[lane] : INT32_MAX;
    for (uint32_t t = wave; t < static_cast<uint32_t>(topk); t += TopKTrait::kCTASize / kWave) {
      const int32_t target = s_topk[t];
      auto rank = __popcll(__ballot(tie < target));
      if constexpr (kWave < 64) {
        const int32_t tie_1 = (lane + kWave < static_cast<uint32_t>(topk)) ? s_topk[lane + kWave] : INT32_MAX;
        rank += __popcll(__ballot(tie_1 < target));
      }
      if (lane == 0) out[rank] = target;
    }
  }
#else
  const auto warp_id = tx / device::kWarpThreads;
  const auto lane_id = tx % device::kWarpThreads;
  const auto count_lt = [](int32_t x, int32_t v) { return __popc(__ballot_sync(kWarpSyncMask, x < v)); };
  if (topk <= static_cast<int>(device::kWarpThreads)) {  // 32 x 32
    const int32_t tie = (lane_id < static_cast<uint32_t>(topk)) ? s_topk[lane_id] : INT32_MAX;
    for (uint32_t t = warp_id; t < static_cast<uint32_t>(topk); t += TopKTrait::kNumWarps) {
      const int32_t target = s_topk[t];
      const auto rank = count_lt(tie, target);
      if (lane_id == 0) out[rank] = target;
    }
  } else {  // 64 x 64: each lane takes 2 elements
    const int32_t tie_0 = s_topk[lane_id];
    const int32_t tie_1 = (lane_id + device::kWarpThreads < static_cast<uint32_t>(topk))
                              ? s_topk[lane_id + device::kWarpThreads]
                              : INT32_MAX;
    for (uint32_t t = warp_id; t < static_cast<uint32_t>(topk); t += TopKTrait::kNumWarps) {
      const int32_t target = s_topk[t];
      const auto rank = count_lt(tie_0, target) + count_lt(tie_1, target);
      if (lane_id == 0) out[rank] = target;
    }
  }
#endif  // USE_ROCM
}

// Page-table output: for each (batch b, kv-head h) pseudo-request emit the
// trtllm/fa3 page table -- selected blocks sorted ascending (so the final partial
// block's pages land last), each expanded to its ppb = block_size/page_size pages
// via req_to_token -- plus the effective KV length seq_lens_out.
//
// DP attention (num_kv_heads > 1): each kv head selects its OWN blocks, so the
// per-request page table can't be shared across heads. We flatten (b, h) into
// num_heads*batch pseudo-requests laid out batch-major (row = b*num_heads + h,
// matching q.view(bs, nkv, gqa, d).reshape(bs*nkv, gqa, d)). seq_lens / slot_ids /
// req_to_token are per-batch (head-independent: a token's cache slot is the same
// for every head). The page index is head-encoded (head-minor) as
// base_page*num_heads + h, which is exactly the page index into an HND cache
// [num_pages, nkv, page_size, D] reshaped to [num_pages*nkv, 1, page_size, D] (a
// free view when the cache is contiguous HND). num_heads == 1 (h == 0) reproduces
// the single-kv-head TP>=4 behavior (page index == base_page).
template <typename SeqLenT, bool kUsePDL, typename TopKTrait, uint32_t kMaxBlocks = TopKTrait::kMaxNumBlocks>
__global__ void minimax_decode_topk_page_table_kernel(
    const float* __restrict__ score,
    const SeqLenT* __restrict__ seq_lens,
    const int32_t* __restrict__ req_to_token,
    const int64_t* __restrict__ slot_ids,
    int32_t* __restrict__ page_table,
    int32_t* __restrict__ seq_lens_out,
    int batch,
    int num_heads,
    int max_seqblock,
    int block_size,
    int topk,
    int page_size,
    int r2t_stride,
    int max_kv_len,
    int max_sparse_pages) {
  const int b = blockIdx.x;  // grid.x = batch
  const int h = blockIdx.y;  // grid.y = num_heads (kv head)
  const int tx = threadIdx.x;

  // Prefetch seq_lens / slot_ids (from earlier kernels) and the cheap setup
  // before waiting on the score producer, so the prologue overlaps its tail (PDL).
  const int64_t seq_len = static_cast<int64_t>(seq_lens[b]);
  const int num_blocks_raw = static_cast<int>((seq_len + block_size - 1) / block_size);
  const int num_blocks = num_blocks_raw < max_seqblock ? num_blocks_raw : max_seqblock;
  const int ppb = block_size / page_size;
  const int64_t out_row = static_cast<int64_t>(b) * num_heads + h;  // flattened pseudo-request
  int32_t* __restrict__ pt_row = page_table + out_row * max_sparse_pages;
  const int64_t r2t_base = static_cast<int64_t>(slot_ids[b]) * r2t_stride;
  device::PDLWaitPrimary<kUsePDL>();

  if (num_blocks <= topk) {  // trivial: every block selected, all tokens valid
    if (tx == 0) seq_lens_out[out_row] = static_cast<int>(seq_len);
    // block id == ascending slot, so the partial final block's pages land last
    const int total = num_blocks * ppb;
    for (int e = tx; e < total; e += TopKTrait::kCTASize) {
      const int slot = e / ppb;
      const int pp = e % ppb;
      int tok = slot * block_size + pp * page_size;
      if (tok >= max_kv_len) tok = max_kv_len - 1;
      pt_row[e] = req_to_token[r2t_base + tok] / page_size * num_heads + h;
    }
    return;
  }

  const int k_eff = topk;                                                                        // num_blocks > topk
  const float* __restrict__ row = score + (static_cast<int64_t>(h) * batch + b) * max_seqblock;  // head-major score
  __shared__ typename TopKTrait::Smem smem;
  __shared__ int32_t s_topk[TopKTrait::kMaxTopK];
  TopKTrait::template forward<kMaxBlocks>(
      row, static_cast<uint32_t>(num_blocks), s_topk, static_cast<uint32_t>(topk), &smem);
  __syncthreads();  // s_topk fully written before the transform reads it

  // Sort the selected block ids ascending (k_eff <= kMaxTopK is tiny) so the
  // partial final block lands last, accumulating the effective KV length in the
  // same pass: each selected block contributes min(block_size, seq_len - c*block)
  // valid tokens (only the final block can be partial).
  __shared__ int32_t s_sorted[TopKTrait::kMaxTopK];
  __shared__ int s_eff_kv;
  if (tx == 0) s_eff_kv = 0;
  __syncthreads();
  for (int slot = tx; slot < k_eff; slot += TopKTrait::kCTASize) {
    const int32_t v = s_topk[slot];
    int rank = 0;
    for (int j = 0; j < k_eff; ++j)
      rank += (s_topk[j] < v);
    s_sorted[rank] = v;
    const int rem = static_cast<int>(seq_len - static_cast<int64_t>(v) * block_size);
    atomicAdd(&s_eff_kv, rem < block_size ? rem : block_size);
  }
  __syncthreads();
  if (tx == 0) seq_lens_out[out_row] = s_eff_kv;

  // Parallel page emit: one thread per output page.
  const int total = k_eff * ppb;
  for (int e = tx; e < total; e += TopKTrait::kCTASize) {
    const int slot = e / ppb;
    const int pp = e % ppb;
    int tok = s_sorted[slot] * block_size + pp * page_size;
    if (tok >= max_kv_len) tok = max_kv_len - 1;
    pt_row[e] = req_to_token[r2t_base + tok] / page_size * num_heads + h;
  }
}

// -------------------------------------------------------------------------
// Blackwell (SM100/SM103) 1024-thread 11-bit radix + warp-bitonic + Cluster DSMEM
// -------------------------------------------------------------------------
#if SGL_ARCH_BLACKWELL_OR_GREATER

namespace msa_blackwell {

inline constexpr uint32_t kThreads = 1024;
inline constexpr uint32_t kWarps = kThreads / 32;
inline constexpr uint32_t kBits = 11;
inline constexpr uint32_t kBins = 1u << kBits;  // 2048 bins -> 2 bins/thread
inline constexpr uint32_t kCap = 64;            // 2 elements/lane in warp-0 bitonic sort

SGL_DEVICE uint32_t score_to_key(float x) {
  if (x != x) x = -std::numeric_limits<float>::infinity();
  const uint32_t b = __float_as_uint(x);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

SGL_DEVICE void find_threshold_2048(
    const uint32_t* hist,
    const uint32_t topk_remain,
    uint32_t* s_warp_sums,
    uint32_t* out_thr,
    uint32_t* out_above,
    uint32_t* out_equal) {
  constexpr uint32_t kPer = kBins / kThreads;  // 2
  const uint32_t tx = threadIdx.x;
  const uint32_t wid = tx >> 5;
  const uint32_t lane = tx & 31;

  uint32_t loc[kPer];
  uint32_t lsum = 0;
#pragma unroll
  for (uint32_t j = 0; j < kPer; ++j) {
    loc[j] = hist[tx * kPer + j];
    lsum += loc[j];
  }
  const uint32_t w_inc = device::warp::inclusive_sum(lsum, lane);
  if (lane == 31) s_warp_sums[wid] = w_inc;
  __syncthreads();
  if (wid == 0) {
    static_assert(kWarps == 32);
    uint32_t wv = s_warp_sums[lane];
    wv = device::warp::inclusive_sum(wv, lane);
    s_warp_sums[lane] = wv;
  }
  __syncthreads();
  const uint32_t total = s_warp_sums[kWarps - 1];
  const uint32_t w_base = (wid > 0) ? s_warp_sums[wid - 1] : 0u;
  uint32_t prefix = w_base + w_inc - lsum;
#pragma unroll
  for (uint32_t j = 0; j < kPer; ++j) {
    const uint32_t above = total - (prefix + loc[j]);
    if (above < topk_remain && above + loc[j] >= topk_remain) {
      *out_thr = tx * kPer + j;
      *out_above = above;
      *out_equal = loc[j];
    }
    prefix += loc[j];
  }
  __syncthreads();
}

SGL_DEVICE uint32_t block_exclusive_sum_1024(uint32_t val, uint32_t* s_warp_sums, uint32_t* out_total) {
  const uint32_t tx = threadIdx.x;
  const uint32_t wid = tx >> 5;
  const uint32_t lane = tx & 31;
  const uint32_t w_inc = device::warp::inclusive_sum(val, lane);
  if (lane == 31) s_warp_sums[wid] = w_inc;
  __syncthreads();
  if (wid == 0) {
    uint32_t wv = s_warp_sums[lane];
    wv = device::warp::inclusive_sum(wv, lane);
    s_warp_sums[lane] = wv;
  }
  __syncthreads();
  const uint32_t w_base = (wid > 0) ? s_warp_sums[wid - 1] : 0u;
  if (out_total != nullptr) *out_total = s_warp_sums[kWarps - 1];
  const uint32_t res = w_base + w_inc - val;
  __syncthreads();
  return res;
}

struct ClusterSmem {
  uint32_t hist[kBins];
  uint32_t warp_sums[kWarps];
  uint32_t thr;
  uint32_t above;
  uint32_t equal;
  uint32_t emit;
  uint32_t stage_cnt;
  uint32_t rank_ties;
  uint64_t stage[kCap];
  int32_t topk[TopKTrait::kMaxTopK];
};

// Cluster-cooperative 11-bit radix select + early 64-element warp-0 bitonic finish
// + exact lowest-id tie-break fallback. Writes the `topk` selected block ids
// (unspecified order) into Rank 0's `smem.topk[0..topk)`.
template <uint32_t kMaxBlocksPerCta, uint32_t kClusterSize>
SGL_DEVICE void
cluster_select_topk(const float* __restrict__ row, const uint32_t num_blocks, const uint32_t topk, ClusterSmem& smem) {
  namespace cg = cooperative_groups;
  auto cluster = cg::this_cluster();
  const uint32_t rank = (kClusterSize == 1) ? 0u : static_cast<uint32_t>(cluster.block_rank());
  const uint32_t tx = threadIdx.x;
  const uint32_t wid = tx >> 5;
  const uint32_t lane = tx & 31;

  constexpr uint32_t kIters = kMaxBlocksPerCta / kThreads;
  static_assert(kMaxBlocksPerCta % kThreads == 0 && kIters <= 32);

  uint32_t key[kIters];
  uint32_t active = 0;

  const uint32_t chunk = (((num_blocks + kClusterSize - 1) / kClusterSize) + 3u) & ~3u;
  const uint32_t r_start = min(rank * chunk, num_blocks);
  const uint32_t r_end = min(r_start + chunk, num_blocks);
  const uint32_t r_len = r_end - r_start;

#pragma unroll
  for (uint32_t j = 0; j < kBins / kThreads; ++j)
    smem.hist[j * kThreads + tx] = 0u;
  if (tx == 0) {
    smem.emit = 0u;
    smem.stage_cnt = 0u;
  }
  __syncthreads();

  const bool vec4_ok = ((reinterpret_cast<uintptr_t>(row + r_start) & 15u) == 0u) && ((kIters % 4) == 0);
  if (vec4_ok) {
    constexpr uint32_t kVecIters = kIters / 4;
    const float4* row4 = reinterpret_cast<const float4*>(row + r_start);
    const uint32_t r_len4 = r_len >> 2;
#pragma unroll
    for (uint32_t vi = 0; vi < kVecIters; ++vi) {
      const uint32_t off4 = vi * kThreads + tx;
      if (off4 < r_len4) {
        const float4 fv = row4[off4];
        const uint32_t k0 = score_to_key(fv.x);
        const uint32_t k1 = score_to_key(fv.y);
        const uint32_t k2 = score_to_key(fv.z);
        const uint32_t k3 = score_to_key(fv.w);
        key[4 * vi + 0] = k0;
        key[4 * vi + 1] = k1;
        key[4 * vi + 2] = k2;
        key[4 * vi + 3] = k3;
        active |= (0xFu << (4 * vi));
        atomicAdd(&smem.hist[k0 >> 21], 1u);
        atomicAdd(&smem.hist[k1 >> 21], 1u);
        atomicAdd(&smem.hist[k2 >> 21], 1u);
        atomicAdd(&smem.hist[k3 >> 21], 1u);
      } else if (off4 * 4u < r_len) {
#pragma unroll
        for (uint32_t u = 0; u < 4; ++u) {
          const uint32_t off = off4 * 4u + u;
          if (off < r_len) {
            const uint32_t k = score_to_key(row[r_start + off]);
            key[4 * vi + u] = k;
            active |= (1u << (4 * vi + u));
            atomicAdd(&smem.hist[k >> 21], 1u);
          }
        }
      }
    }
  } else {
#pragma unroll
    for (uint32_t i = 0; i < kIters; ++i) {
      const uint32_t off = i * kThreads + tx;
      if (off < r_len) {
        const uint32_t k = score_to_key(row[r_start + off]);
        key[i] = k;
        active |= (1u << i);
        atomicAdd(&smem.hist[k >> 21], 1u);
      }
    }
  }

  const auto idx_of = [&](uint32_t i) -> uint32_t {
    if (vec4_ok) {
      return r_start + ((i >> 2) * kThreads + tx) * 4u + (i & 3u);
    }
    return r_start + i * kThreads + tx;
  };
  const auto cbarrier = [&]() {
    if constexpr (kClusterSize > 1) {
      cluster.sync();
    } else {
      __syncthreads();
    }
  };

  uint32_t* r0_emit = (kClusterSize == 1) ? &smem.emit : cluster.map_shared_rank(&smem.emit, 0);
  int32_t* r0_topk = (kClusterSize == 1) ? smem.topk : cluster.map_shared_rank(smem.topk, 0);
  uint32_t* r0_stage_cnt = (kClusterSize == 1) ? &smem.stage_cnt : cluster.map_shared_rank(&smem.stage_cnt, 0);
  uint64_t* r0_stage = (kClusterSize == 1) ? smem.stage : cluster.map_shared_rank(smem.stage, 0);

  uint32_t topk_rem = topk;
  uint32_t cand_cnt = num_blocks;
  constexpr int kShifts[3] = {21, 10, 0};
  constexpr uint32_t kMasks[3] = {0x7FFu, 0x7FFu, 0x3FFu};

  for (int round = 0; round < 3 && topk_rem > 0; ++round) {
    if (round > 0) {
#pragma unroll
      for (uint32_t j = 0; j < kBins / kThreads; ++j)
        smem.hist[j * kThreads + tx] = 0u;
      __syncthreads();
      uint32_t m = active;
      while (m) {
        const int i = __ffs(m) - 1;
        m &= m - 1u;
        atomicAdd(&smem.hist[(key[i] >> kShifts[round]) & kMasks[round]], 1u);
      }
    }
    cbarrier();

    if (rank == 0) {
      if constexpr (kClusterSize > 1) {
#pragma unroll
        for (uint32_t j = 0; j < kBins / kThreads; ++j) {
          const uint32_t bidx = j * kThreads + tx;
          uint32_t sum = smem.hist[bidx];
#pragma unroll
          for (uint32_t c = 1; c < kClusterSize; ++c) {
            sum += cluster.map_shared_rank(smem.hist, c)[bidx];
          }
          smem.hist[bidx] = sum;
        }
        __syncthreads();
      }
      find_threshold_2048(smem.hist, topk_rem, smem.warp_sums, &smem.thr, &smem.above, &smem.equal);
      if constexpr (kClusterSize > 1) {
        if (tx == 0) {
          const uint32_t t = smem.thr, ab = smem.above, eq = smem.equal;
#pragma unroll
          for (uint32_t c = 1; c < kClusterSize; ++c) {
            *cluster.map_shared_rank(&smem.thr, c) = t;
            *cluster.map_shared_rank(&smem.above, c) = ab;
            *cluster.map_shared_rank(&smem.equal, c) = eq;
          }
        }
      }
    }
    cbarrier();

    const uint32_t thr = smem.thr, above = smem.above, equal = smem.equal;
    const int sh = kShifts[round];
    const uint32_t msk = kMasks[round];
    uint32_t m = active;
    while (m) {
      const int i = __ffs(m) - 1;
      m &= m - 1u;
      const uint32_t bin = (key[i] >> sh) & msk;
      if (bin > thr) {
        r0_topk[atomicAdd(r0_emit, 1u)] = static_cast<int32_t>(idx_of(i));
        active &= ~(1u << i);
      } else if (bin < thr) {
        active &= ~(1u << i);
      }
    }
    topk_rem -= above;
    cand_cnt = equal;
    if (cand_cnt <= kCap || topk_rem == 0) break;
    cbarrier();
  }

  if (topk_rem > 0) {
    if (cand_cnt <= kCap) {
      // Fast path: <= 64 survivors -> stage (key, ~idx) to Rank 0 DSMEM and warp-0 bitonic sort.
      uint32_t m = active;
      while (m) {
        const int i = __ffs(m) - 1;
        m &= m - 1u;
        const uint32_t idx = idx_of(i);
        const uint32_t p = atomicAdd(r0_stage_cnt, 1u);
        if (p < kCap) r0_stage[p] = (static_cast<uint64_t>(key[i]) << 32) | (0xFFFFFFFFu - idx);
      }
      cbarrier();
      if (rank == 0 && wid == 0) {
        const uint32_t nc = min(smem.stage_cnt, kCap);
        uint64_t v0 = (lane < nc) ? smem.stage[lane] : 0ull;
        uint64_t v1 = (lane + 32u < nc) ? smem.stage[lane + 32u] : 0ull;
#pragma unroll
        for (uint32_t kk = 2; kk <= 64; kk <<= 1) {
#pragma unroll
          for (uint32_t j = 32; j >= 1; j >>= 1) {
            if (j >= kk) continue;
            if (j == 32) {
              const bool desc = ((lane & kk) == 0) || (kk == 64);
              const uint64_t hi = (v0 > v1) ? v0 : v1;
              const uint64_t lo = (v0 > v1) ? v1 : v0;
              v0 = desc ? hi : lo;
              v1 = desc ? lo : hi;
            } else {
              const uint64_t o0 = __shfl_xor_sync(kWarpSyncMask, v0, j);
              const uint64_t o1 = __shfl_xor_sync(kWarpSyncMask, v1, j);
              const bool lower = (lane & j) == 0;
              const bool desc0 = ((lane & kk) == 0) || (kk == 64);
              const bool desc1 = (((lane + 32u) & kk) == 0) || (kk == 64);
              v0 = ((lower == desc0) == (o0 > v0)) ? o0 : v0;
              v1 = ((lower == desc1) == (o1 > v1)) ? o1 : v1;
            }
          }
        }
        const uint32_t base = topk - topk_rem;
        if (lane < topk_rem) smem.topk[base + lane] = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(v0));
        if (lane + 32u < topk_rem)
          smem.topk[base + lane + 32u] = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(v1));
      }
      if (rank == 0) __syncthreads();
    } else {
      // Exact tie-break path (> 64 elements share identical 32-bit score):
      // lowest block id wins, deterministic across ranks because rank slices are ordered.
      uint32_t local_total = 0;
      (void)block_exclusive_sum_1024(static_cast<uint32_t>(__popc(active)), smem.warp_sums, &local_total);
      if (tx == 0) smem.rank_ties = local_total;
      cbarrier();

      uint32_t rank_base = 0;
      if constexpr (kClusterSize > 1) {
#pragma unroll
        for (uint32_t c = 0; c < kClusterSize; ++c) {
          if (c < rank) rank_base += *cluster.map_shared_rank(&smem.rank_ties, c);
        }
      }
      if (rank_base < topk_rem) {
        const uint32_t need = topk_rem - rank_base;
        const uint32_t out_base = (topk - topk_rem) + rank_base;
        uint32_t taken = 0;
        if (vec4_ok) {
          constexpr uint32_t kVecIters = kIters / 4;
          for (uint32_t vi = 0; vi < kVecIters && taken < need; ++vi) {
            const uint32_t sub = (active >> (4 * vi)) & 0xFu;
            const uint32_t cnt = static_cast<uint32_t>(__popc(sub));
            uint32_t iter_total = 0;
            uint32_t pos = taken + block_exclusive_sum_1024(cnt, smem.warp_sums, &iter_total);
            if (cnt > 0 && pos < need) {
#pragma unroll
              for (uint32_t u = 0; u < 4; ++u) {
                if (((sub >> u) & 1u) && pos < need) {
                  r0_topk[out_base + pos] = static_cast<int32_t>(r_start + (vi * kThreads + tx) * 4u + u);
                  ++pos;
                }
              }
            }
            taken += iter_total;
          }
        } else {
          for (uint32_t i = 0; i < kIters && taken < need; ++i) {
            const uint32_t tie = (active >> i) & 1u;
            uint32_t iter_total = 0;
            const uint32_t pos = taken + block_exclusive_sum_1024(tie, smem.warp_sums, &iter_total);
            if (tie && pos < need) {
              r0_topk[out_base + pos] = static_cast<int32_t>(r_start + i * kThreads + tx);
            }
            taken += iter_total;
          }
        }
      }
      cbarrier();
    }
  } else {
    cbarrier();
  }
}

SGL_DEVICE void warp_ballot_sort_ascending(const int32_t* s_topk, int32_t* dst, const uint32_t topk) {
  const uint32_t tx = threadIdx.x;
  const uint32_t wid = tx >> 5;
  const uint32_t lane = tx & 31;
  const auto count_lt = [](int32_t x, int32_t v) { return __popc(__ballot_sync(kWarpSyncMask, x < v)); };
  if (topk <= 32u) {
    const int32_t tie = (lane < topk) ? s_topk[lane] : INT32_MAX;
    for (uint32_t t = wid; t < topk; t += kWarps) {
      const int32_t target = s_topk[t];
      const uint32_t r = count_lt(tie, target);
      if (lane == 0) dst[r] = target;
    }
  } else {
    const int32_t tie0 = s_topk[lane];
    const int32_t tie1 = (lane + 32u < topk) ? s_topk[lane + 32u] : INT32_MAX;
    for (uint32_t t = wid; t < topk; t += kWarps) {
      const int32_t target = s_topk[t];
      const uint32_t r = count_lt(tie0, target) + count_lt(tie1, target);
      if (lane == 0) dst[r] = target;
    }
  }
}

template <typename SeqLenT, bool kUsePDL, uint32_t kMaxBlocksPerCta, uint32_t kClusterSize, bool kEarlyRelease = false>
__global__ __cluster_dims__(1, 1, kClusterSize) __launch_bounds__(kThreads) void minimax_decode_topk_cluster_kernel(
    const float* __restrict__ score,
    const SeqLenT* __restrict__ seq_lens,
    int32_t* __restrict__ topk_idx,
    int batch,
    int num_heads,
    int max_seqblock,
    int block_size,
    int topk) {
  const int b = blockIdx.x;
  const int h = blockIdx.y;
  const uint32_t tx = threadIdx.x;
  const uint32_t rank =
      (kClusterSize == 1) ? 0u : static_cast<uint32_t>(cooperative_groups::this_cluster().block_rank());

  const int64_t seq_len = static_cast<int64_t>(seq_lens[b]);
  const int num_blocks_raw = static_cast<int>((seq_len + block_size - 1) / block_size);
  const int num_blocks = num_blocks_raw < max_seqblock ? num_blocks_raw : max_seqblock;
  int32_t* __restrict__ out = topk_idx + (static_cast<int64_t>(h) * batch + b) * topk;
  if constexpr (!kEarlyRelease) device::PDLWaitPrimary<kUsePDL>();

  if (num_blocks <= topk) {
    if (rank == 0) {
      for (int i = static_cast<int>(tx); i < topk; i += static_cast<int>(kThreads))
        out[i] = (i < num_blocks) ? i : -1;
    }
    return;
  }
  if constexpr (kEarlyRelease) {
    device::PDLWaitPrimary<kUsePDL>();
    device::PDLTriggerSecondary<kUsePDL>();
  }

  const float* __restrict__ row = score + (static_cast<int64_t>(h) * batch + b) * max_seqblock;
  __shared__ ClusterSmem smem;
  cluster_select_topk<kMaxBlocksPerCta, kClusterSize>(
      row, static_cast<uint32_t>(num_blocks), static_cast<uint32_t>(topk), smem);

  if (rank == 0) {
    warp_ballot_sort_ascending(smem.topk, out, static_cast<uint32_t>(topk));
  }
}

template <typename SeqLenT, bool kUsePDL, uint32_t kMaxBlocksPerCta, uint32_t kClusterSize>
__global__ __cluster_dims__(1, 1, kClusterSize)
    __launch_bounds__(kThreads) void minimax_decode_topk_page_table_cluster_kernel(
        const float* __restrict__ score,
        const SeqLenT* __restrict__ seq_lens,
        const int32_t* __restrict__ req_to_token,
        const int64_t* __restrict__ slot_ids,
        int32_t* __restrict__ page_table,
        int32_t* __restrict__ seq_lens_out,
        int batch,
        int num_heads,
        int max_seqblock,
        int block_size,
        int topk,
        int page_size,
        int r2t_stride,
        int max_kv_len,
        int max_sparse_pages) {
  const int b = blockIdx.x;
  const int h = blockIdx.y;
  const uint32_t tx = threadIdx.x;
  const uint32_t rank =
      (kClusterSize == 1) ? 0u : static_cast<uint32_t>(cooperative_groups::this_cluster().block_rank());

  const int64_t seq_len = static_cast<int64_t>(seq_lens[b]);
  const int num_blocks_raw = static_cast<int>((seq_len + block_size - 1) / block_size);
  const int num_blocks = num_blocks_raw < max_seqblock ? num_blocks_raw : max_seqblock;
  const int ppb = block_size / page_size;
  const int64_t out_row = static_cast<int64_t>(b) * num_heads + h;
  int32_t* __restrict__ pt_row = page_table + out_row * max_sparse_pages;
  const int64_t r2t_base = static_cast<int64_t>(slot_ids[b]) * r2t_stride;
  device::PDLWaitPrimary<kUsePDL>();

  if (num_blocks <= topk) {
    if (rank == 0) {
      if (tx == 0) seq_lens_out[out_row] = static_cast<int>(seq_len);
      const int total = num_blocks * ppb;
      for (int e = static_cast<int>(tx); e < total; e += static_cast<int>(kThreads)) {
        const int slot = e / ppb;
        const int pp = e % ppb;
        int tok = slot * block_size + pp * page_size;
        if (tok >= max_kv_len) tok = max_kv_len - 1;
        pt_row[e] = req_to_token[r2t_base + tok] / page_size * num_heads + h;
      }
    }
    return;
  }

  const float* __restrict__ row = score + (static_cast<int64_t>(h) * batch + b) * max_seqblock;
  __shared__ ClusterSmem smem;
  __shared__ int32_t s_sorted[TopKTrait::kMaxTopK];
  cluster_select_topk<kMaxBlocksPerCta, kClusterSize>(
      row, static_cast<uint32_t>(num_blocks), static_cast<uint32_t>(topk), smem);

  if (rank == 0) {
    warp_ballot_sort_ascending(smem.topk, s_sorted, static_cast<uint32_t>(topk));
    __syncthreads();

    // Warp-reduced effective KV length (replaces O(K^2) loop + atomicAdd).
    if (tx < 64u) {
      int contrib = 0;
      if (tx < static_cast<uint32_t>(topk)) {
        const int rem = static_cast<int>(seq_len - static_cast<int64_t>(s_sorted[tx]) * block_size);
        contrib = rem < block_size ? rem : block_size;
      }
      const int wsum = device::warp::reduce_sum(contrib);
      if ((tx & 31u) == 0u) smem.warp_sums[tx >> 5] = static_cast<uint32_t>(wsum);
    }
    __syncthreads();
    if (tx == 0) {
      seq_lens_out[out_row] = static_cast<int>(smem.warp_sums[0] + smem.warp_sums[1]);
    }

    const int total = topk * ppb;
    for (int e = static_cast<int>(tx); e < total; e += static_cast<int>(kThreads)) {
      const int slot = e / ppb;
      const int pp = e % ppb;
      int tok = s_sorted[slot] * block_size + pp * page_size;
      if (tok >= max_kv_len) tok = max_kv_len - 1;
      pt_row[e] = req_to_token[r2t_base + tok] / page_size * num_heads + h;
    }
  }
}

}  // namespace msa_blackwell

#endif  // SGL_ARCH_BLACKWELL_OR_GREATER

// -------------------------------------------------------------------------
// Launchers
// -------------------------------------------------------------------------
template <typename SeqLenT, bool kUsePDL, bool kEarlyRelease = false>
void minimax_decode_topk(
    tvm::ffi::TensorView score,     // [H, B, S] fp32
    tvm::ffi::TensorView seq_lens,  // [B] int32/int64
    tvm::ffi::TensorView topk_idx,  // [H, B, T] int32
    int64_t block_size,
    int64_t topk) {
  using namespace host;

  SymbolicSize H = {"num_heads"};
  SymbolicSize B = {"batch"};
  SymbolicSize S = {"max_seqblock"};
  SymbolicSize T = {"topk"};
  SymbolicDevice device_;
  device_.set_options<kDLGPU>();

  TensorMatcher({H, B, S}).with_dtype<fp32_t>().with_device(device_).verify(score);
  TensorMatcher({B}).with_dtype<SeqLenT>().with_device(device_).verify(seq_lens);
  TensorMatcher({H, B, T}).with_dtype<int32_t>().with_device(device_).verify(topk_idx);

  const int num_heads = static_cast<int>(H.unwrap());
  const int batch = static_cast<int>(B.unwrap());
  const int max_seqblock = static_cast<int>(S.unwrap());
  const int topk_i = static_cast<int>(T.unwrap());
  const DLDevice device = device_.unwrap();

  RuntimeCheck(
      static_cast<int64_t>(topk_i) == topk,
      "minimax_decode_topk: topk arg (",
      topk,
      ") must match topk_idx last dim (",
      topk_i,
      ")");
  RuntimeCheck(block_size > 0, "block_size must be > 0, got ", block_size);
  RuntimeCheck(
      topk >= 1 && topk <= static_cast<int64_t>(TopKTrait::kMaxTopK),
      "topk must be in [1, kMaxTopK] (ascending-sort smem buffer)");
  RuntimeCheck(
      max_seqblock <= static_cast<int>(TopKTrait::kMaxNumBlocks),
      "max_seqblock (",
      max_seqblock,
      ") exceeds kMaxNumBlocks (",
      TopKTrait::kMaxNumBlocks,
      ")");
  if (batch == 0 || num_heads == 0) return;

  const dim3 grid(static_cast<unsigned>(batch), static_cast<unsigned>(num_heads));
#ifdef USE_ROCM
  if (max_seqblock > 1024) {
    LaunchKernel(grid, TopKTraitWide::kCTASize, device, 0)
        .enable_pdl(kUsePDL)(
            minimax_decode_topk_block_kernel<
                SeqLenT,
                kUsePDL,
                TopKTraitWide,
                TopKTraitWide::kMaxNumBlocks,
                kEarlyRelease>,
            static_cast<const float*>(score.data_ptr()),
            static_cast<const SeqLenT*>(seq_lens.data_ptr()),
            static_cast<int32_t*>(topk_idx.data_ptr()),
            batch,
            num_heads,
            max_seqblock,
            static_cast<int>(block_size),
            topk_i);
    return;
  }
#endif
  auto launch = [&](auto kernel) {
    LaunchKernel(grid, TopKTrait::kCTASize, device, 0)
        .enable_pdl(kUsePDL)(
            kernel,
            static_cast<const float*>(score.data_ptr()),
            static_cast<const SeqLenT*>(seq_lens.data_ptr()),
            static_cast<int32_t*>(topk_idx.data_ptr()),
            batch,
            num_heads,
            max_seqblock,
            static_cast<int>(block_size),
            topk_i);
  };
#ifdef USE_ROCM
  launch(minimax_decode_topk_block_kernel<SeqLenT, kUsePDL, TopKTrait, TopKTrait::kMaxNumBlocks, kEarlyRelease>);
#else
#if SGL_ARCH_BLACKWELL_OR_GREATER
  if (max_seqblock > static_cast<int>(TopKTrait::kMinNumBlocksBucket)) {
    const uint64_t rows = static_cast<uint64_t>(batch) * static_cast<uint64_t>(num_heads);
    const uint32_t sm_count = runtime::get_sm_count(device.device_id);
    auto launch_bw = [&]<uint32_t kMaxPerCta, uint32_t kCluster>() {
      LaunchKernel(
          dim3(static_cast<unsigned>(batch), static_cast<unsigned>(num_heads), kCluster),
          msa_blackwell::kThreads,
          device,
          0)
          .enable_pdl(kUsePDL)(
              msa_blackwell::minimax_decode_topk_cluster_kernel<SeqLenT, kUsePDL, kMaxPerCta, kCluster, kEarlyRelease>,
              static_cast<const float*>(score.data_ptr()),
              static_cast<const SeqLenT*>(seq_lens.data_ptr()),
              static_cast<int32_t*>(topk_idx.data_ptr()),
              batch,
              num_heads,
              max_seqblock,
              static_cast<int>(block_size),
              topk_i);
    };
    if (max_seqblock > static_cast<int>(2 * TopKTrait::kMinNumBlocksBucket)) {
      if (rows * 4 <= sm_count) {
        launch_bw.template operator()<4096, 4>();
      } else if (rows * 2 <= sm_count) {
        launch_bw.template operator()<8192, 2>();
      } else {
        launch_bw.template operator()<16384, 1>();
      }
    } else {
      launch_bw.template operator()<8192, 1>();
    }
    return;
  }
#endif
  switch (topk_bucket_for(max_seqblock)) {
    case TopKTrait::kMinNumBlocksBucket:
      launch(
          minimax_decode_topk_block_kernel<SeqLenT, kUsePDL, TopKTrait, TopKTrait::kMinNumBlocksBucket, kEarlyRelease>);
      break;
    case 2 * TopKTrait::kMinNumBlocksBucket:
      launch(
          minimax_decode_topk_block_kernel<
              SeqLenT,
              kUsePDL,
              TopKTrait,
              2 * TopKTrait::kMinNumBlocksBucket,
              kEarlyRelease>);
      break;
    default:
      launch(minimax_decode_topk_block_kernel<SeqLenT, kUsePDL, TopKTrait, TopKTrait::kMaxNumBlocks, kEarlyRelease>);
      break;
  }
#endif
}

// Page-table variant: emit the per-(batch, kv-head) paged page table consumed by
// the dense backend (trtllm_mha / fa3) plus the effective KV length, instead of
// block ids. For DP attention (num_kv_heads > 1) each kv head selects its own
// blocks, so (b, h) pseudo-requests are flattened batch-major into the output
// (B*num_heads rows); num_heads == 1 is the TP>=4 single-kv-head case. The page
// index is head-encoded (head-minor) as base_page*num_heads + h -- the index into
// an HND cache [num_pages, nkv, ps, D] reshaped to [num_pages*nkv, 1, ps, D].
// page_table and seq_lens_out are allocated by the caller.
template <typename SeqLenT, bool kUsePDL>
void minimax_decode_topk_page_table(
    tvm::ffi::TensorView score,         // [H, B, S] fp32 (H = num_kv_heads)
    tvm::ffi::TensorView seq_lens,      // [B] int32/int64
    tvm::ffi::TensorView req_to_token,  // [max_reqs, max_kv_len] int32
    tvm::ffi::TensorView slot_ids,      // [B] int64 (req_pool_indices)
    tvm::ffi::TensorView page_table,    // [B*H, max_sparse_pages] int32 (out)
    tvm::ffi::TensorView seq_lens_out,  // [B*H] int32 (effective KV length, out)
    int64_t block_size,
    int64_t topk,
    int64_t page_size) {
  using namespace host;

  SymbolicSize H = {"num_heads"};
  SymbolicSize B = {"batch"};
  SymbolicSize S = {"max_seqblock"};
  SymbolicSize R = {"max_reqs"};
  SymbolicSize KV = {"max_kv_len"};
  SymbolicSize BH = {"batch_heads"};
  SymbolicSize P = {"max_sparse_pages"};
  SymbolicDevice device_;
  device_.set_options<kDLGPU>();

  TensorMatcher({H, B, S}).with_dtype<fp32_t>().with_device(device_).verify(score);
  TensorMatcher({B}).with_dtype<SeqLenT>().with_device(device_).verify(seq_lens);
  TensorMatcher({R, KV}).with_dtype<int32_t>().with_device(device_).verify(req_to_token);
  TensorMatcher({B}).with_dtype<int64_t>().with_device(device_).verify(slot_ids);
  TensorMatcher({BH, P}).with_dtype<int32_t>().with_device(device_).verify(page_table);
  TensorMatcher({BH}).with_dtype<int32_t>().with_device(device_).verify(seq_lens_out);

  const int num_heads = static_cast<int>(H.unwrap());
  const int batch = static_cast<int>(B.unwrap());
  const int max_seqblock = static_cast<int>(S.unwrap());
  const int max_kv_len = static_cast<int>(KV.unwrap());
  const int max_sparse_pages = static_cast<int>(P.unwrap());
  const int r2t_stride = static_cast<int>(req_to_token.stride(0));
  const DLDevice device = device_.unwrap();

  RuntimeCheck(
      BH.unwrap() == static_cast<int64_t>(batch) * num_heads,
      "page_table rows (",
      BH.unwrap(),
      ") must equal batch*num_heads (",
      static_cast<int64_t>(batch) * num_heads,
      ")");
  RuntimeCheck(
      block_size > 0 && page_size > 0 && block_size % page_size == 0,
      "block_size must be a positive multiple of page_size");
  RuntimeCheck(
      topk >= 1 && topk <= static_cast<int64_t>(TopKTrait::kMaxTopK),
      "topk must be in [1, kMaxTopK] for page-table mode");
  RuntimeCheck(
      max_seqblock <= static_cast<int>(TopKTrait::kMaxNumBlocks),
      "max_seqblock (",
      max_seqblock,
      ") exceeds kMaxNumBlocks (",
      TopKTrait::kMaxNumBlocks,
      ")");
  if (batch == 0 || num_heads == 0) return;

  const dim3 grid(static_cast<unsigned>(batch), static_cast<unsigned>(num_heads));
#ifdef USE_ROCM
  if (max_seqblock > 1024) {
    LaunchKernel(grid, TopKTraitWide::kCTASize, device, 0)
        .enable_pdl(kUsePDL)(
            minimax_decode_topk_page_table_kernel<SeqLenT, kUsePDL, TopKTraitWide>,
            static_cast<const float*>(score.data_ptr()),
            static_cast<const SeqLenT*>(seq_lens.data_ptr()),
            static_cast<const int32_t*>(req_to_token.data_ptr()),
            static_cast<const int64_t*>(slot_ids.data_ptr()),
            static_cast<int32_t*>(page_table.data_ptr()),
            static_cast<int32_t*>(seq_lens_out.data_ptr()),
            batch,
            num_heads,
            max_seqblock,
            static_cast<int>(block_size),
            static_cast<int>(topk),
            static_cast<int>(page_size),
            r2t_stride,
            max_kv_len,
            max_sparse_pages);
    return;
  }
#endif
  auto launch = [&](auto kernel) {
    LaunchKernel(grid, TopKTrait::kCTASize, device, 0)
        .enable_pdl(kUsePDL)(
            kernel,
            static_cast<const float*>(score.data_ptr()),
            static_cast<const SeqLenT*>(seq_lens.data_ptr()),
            static_cast<const int32_t*>(req_to_token.data_ptr()),
            static_cast<const int64_t*>(slot_ids.data_ptr()),
            static_cast<int32_t*>(page_table.data_ptr()),
            static_cast<int32_t*>(seq_lens_out.data_ptr()),
            batch,
            num_heads,
            max_seqblock,
            static_cast<int>(block_size),
            static_cast<int>(topk),
            static_cast<int>(page_size),
            r2t_stride,
            max_kv_len,
            max_sparse_pages);
  };
#ifdef USE_ROCM
  launch(minimax_decode_topk_page_table_kernel<SeqLenT, kUsePDL, TopKTrait>);
#else
#if SGL_ARCH_BLACKWELL_OR_GREATER
  if (max_seqblock > static_cast<int>(TopKTrait::kMinNumBlocksBucket)) {
    const uint64_t rows = static_cast<uint64_t>(batch) * static_cast<uint64_t>(num_heads);
    const uint32_t sm_count = runtime::get_sm_count(device.device_id);
    auto launch_bw = [&]<uint32_t kMaxPerCta, uint32_t kCluster>() {
      LaunchKernel(
          dim3(static_cast<unsigned>(batch), static_cast<unsigned>(num_heads), kCluster),
          msa_blackwell::kThreads,
          device,
          0)
          .enable_pdl(kUsePDL)(
              msa_blackwell::minimax_decode_topk_page_table_cluster_kernel<SeqLenT, kUsePDL, kMaxPerCta, kCluster>,
              static_cast<const float*>(score.data_ptr()),
              static_cast<const SeqLenT*>(seq_lens.data_ptr()),
              static_cast<const int32_t*>(req_to_token.data_ptr()),
              static_cast<const int64_t*>(slot_ids.data_ptr()),
              static_cast<int32_t*>(page_table.data_ptr()),
              static_cast<int32_t*>(seq_lens_out.data_ptr()),
              batch,
              num_heads,
              max_seqblock,
              static_cast<int>(block_size),
              static_cast<int>(topk),
              static_cast<int>(page_size),
              r2t_stride,
              max_kv_len,
              max_sparse_pages);
    };
    if (max_seqblock > static_cast<int>(2 * TopKTrait::kMinNumBlocksBucket)) {
      if (rows * 4 <= sm_count) {
        launch_bw.template operator()<4096, 4>();
      } else if (rows * 2 <= sm_count) {
        launch_bw.template operator()<8192, 2>();
      } else {
        launch_bw.template operator()<16384, 1>();
      }
    } else {
      launch_bw.template operator()<8192, 1>();
    }
    return;
  }
#endif
  switch (topk_bucket_for(max_seqblock)) {
    case TopKTrait::kMinNumBlocksBucket:
      launch(minimax_decode_topk_page_table_kernel<SeqLenT, kUsePDL, TopKTrait, TopKTrait::kMinNumBlocksBucket>);
      break;
    case 2 * TopKTrait::kMinNumBlocksBucket:
      launch(minimax_decode_topk_page_table_kernel<SeqLenT, kUsePDL, TopKTrait, 2 * TopKTrait::kMinNumBlocksBucket>);
      break;
    default:
      launch(minimax_decode_topk_page_table_kernel<SeqLenT, kUsePDL, TopKTrait, TopKTrait::kMaxNumBlocks>);
      break;
  }
#endif
}

}  // namespace sglang
