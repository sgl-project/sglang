// FP4 (MX e2m1) DSA prefill indexer with sampled-threshold candidate filtering, 32 or 64 heads (SM100).
//
// One CTA per SM runs two independent groups (FlashInfer-style overlap): each group has its own TMA warp, UMMA warp,
// KV ring, Q ring, TMEM accumulator, sample buffer and histograms, and pulls its own blocks (128 / heads rows: 4 at 32
// heads, 2 at 64) from a global block counter. Per group, 2 math warpgroups each own half of the block's rows, and a
// math thread owns one key of a 128-key tile (UMMA M128 x N128 x K128: 128 keys x (rows x heads), e2m1 x e2m1 with
// MX scales). The score is DeepGEMM's fp8_fp4_mqa_logits arithmetic with bf16 weights: relu of the head logits in
// bf16, a bf16 FMA chain.
//
// Per block: sample tiles (a strided key sample, stride 65 or wider) -> bf16 codes in shared memory + a level-0
// histogram; the math warps select each row's threshold T (2-level 256-bin select); the main tiles then emit every
// key with score >= T. Blocks whose rows all see at most kDenseLen keys take T = -inf and write every score in key
// order (layout 0, no index slab). Other rows emit into 4 banks of kBankCap entries, one per math warp of the
// warpgroup, each appended at a warp-uniform cursor: packed rows (keys <= kPackedMaxLen, layout 1) store
// {bf16 score << 16 | key - ks} in the index slab, wide rows (layout 2) the score and the index at the same position
// of the two slabs. `meta` holds the banks' counts (clipped to kBankCap) for the top-k. A row whose total exceeds the
// slab or whose fullest bank exceeds kBankCap is flagged overflow: its slab keeps a subset of the candidates.
//
// Short odd-wave launches where splitting saves a half-block wave: one block stream per CTA, each block's main tiles
// split over both groups (kSplit, 8 banks per row). For 32 heads, Fp4IndexerH32Impl (3-WG, 1 block/SM, 12 banks)
// handles wide contexts (> 65536 keys) and medium odd-wave launches where 12-bank staging applies (topk <= 512).
//
// Roles (640 threads): warps 0-15 math (8 per group), then per group a TMA warp and a UMMA warp.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>
#include <sgl_kernel/ptx/tcgen05.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <type_traits>

namespace sglang {

namespace device::ptx {

template <uint32_t kNumRegs>
SGL_DEVICE void setmaxnreg_inc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kNumRegs));
}
template <uint32_t kNumRegs>
SGL_DEVICE void setmaxnreg_dec() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kNumRegs));
}
SGL_DEVICE bf16x2_t cvt_relu_bf16x2_f32(float2 v) {
  bf16x2_t packed;
  asm volatile("cvt.rn.relu.bf16x2.f32 %0, %1, %2;" : "=r"(*reinterpret_cast<uint32_t*>(&packed)) : "f"(v.y), "f"(v.x));
  return packed;
}
// 2-row packed bf16 >= compare: returns 0xFFFF / 0x0000 in low/high 16 bits iff row 0 / row 1 >= threshold
SGL_DEVICE uint32_t set_ge_bf16x2(uint32_t a, uint32_t b) {
  uint32_t res;
  asm("set.ge.u32.bf16x2 %0, %1, %2;" : "=r"(res) : "r"(a), "r"(b));
  return res;
}
SGL_DEVICE void st_global_if(bool pred, void* addr, uint32_t value) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %0, 0;\n\t@p st.global.u32 [%1], %2;\n\t}" ::"r"(
                   static_cast<uint32_t>(pred)),
               "l"(addr),
               "r"(value)
               : "memory");
}
SGL_DEVICE void st_global_u16_if(bool pred, void* addr, uint32_t value) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %0, 0;\n\t@p st.global.u16 [%1], %2;\n\t}" ::"r"(
                   static_cast<uint32_t>(pred)),
               "l"(addr),
               "h"(static_cast<uint16_t>(value))
               : "memory");
}
SGL_DEVICE uint32_t lanemask_lt() {
  uint32_t m;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m));
  return m;
}
SGL_DEVICE uint32_t and_b32(uint32_t a, uint32_t b) {
  uint32_t res;
  asm("and.b32 %0, %1, %2;" : "=r"(res) : "r"(a), "r"(b));
  return res;
}

}  // namespace device::ptx

namespace device::fp4_indexer {

// a value ptxas cannot rematerialize (a shuffle from my own lane): keeps per-block constants in registers
SGL_DEVICE uint32_t opaque(uint32_t x, uint32_t lane) {
  return warp::broadcast(x, lane);
}
template <typename T>
SGL_DEVICE T* opaque_ptr(T* p, uint32_t lane) {
  const uint64_t v = reinterpret_cast<uint64_t>(p);
  return reinterpret_cast<T*>(
      static_cast<uint64_t>(opaque(static_cast<uint32_t>(v), lane)) |
      static_cast<uint64_t>(opaque(static_cast<uint32_t>(v >> 32), lane)) << 32);
}

}  // namespace device::fp4_indexer

struct Fp4IndexerParams {
  CUtensorMap tmap_q;              // q_fp4 as [rows * heads, 64] u8, 64 B swizzle, 128 rows per box
  CUtensorMap tmap_weights;        // weights as [rows, heads] bf16, 4 rows per box
  CUtensorMap tmap_kv;             // kv_fp4 as [keys, 64] u8, 64 B swizzle, 128 rows per box
  CUtensorMap tmap_kv_sf;          // kv_sf as [keys, 1] u32, 128 elements per box (h=32 main splits)
  CUtensorMap tmap_kv_strided[5];  // kv_fp4 as [keys / S, S, 64] per sample stride S, 128 rows of one phase per box
  const int32_t* __restrict__ q_sf;
  const int32_t* __restrict__ kv_sf;
  const int32_t* __restrict__ ks;
  const int32_t* __restrict__ ke;
  int32_t* __restrict__ cand_count;
  int32_t* __restrict__ cand_overflow;
  uint16_t* __restrict__ cand_scores;  // [rows, kCap] bf16 bits
  int32_t* __restrict__ cand_indices;  // [rows, kCap]
  int32_t* __restrict__ cand_layout;   // [rows] 0 key order (T = -inf dense), 1 banked packed, 2 banked wide
  int32_t* __restrict__ cand_meta;     // [rows, 16]: bank counts 0..7, spill 8 (0), bank cap 9, banks 10, banks 8..11
                                       // at 11..14
  float* __restrict__ row_thresholds;
  int32_t* __restrict__ row_samples;
  int32_t* __restrict__ fallback_rows;    // nullable [>= rows], rows needing exact fallback
  uint32_t* __restrict__ fallback_state;  // nullable [4]: {fallback_count, ...}
  uint32_t num_rows;
  uint32_t num_kv;
  uint32_t sample_limit[5];
  uint32_t topk;
  uint32_t* __restrict__ sched;  // the block counter (zero between launches)
  // Always 0, but a kernel parameter: the compiler cannot fold it. The interior tiles AND it into the last bf16 pack
  // to start the FMA chains, so every pack of a tile issues before the first FMA (ptxas reorders inside an
  // instruction stream and ignores source order; only this data dependency pins the pack-first schedule).
  uint32_t zero;
};

namespace device::fp4_indexer {

// kSplit few blocks: both groups of a CTA work on the same block stream; group 0's load warp takes the blocks and
//        publishes them to both groups' schedule rings, each group scans one half of the block's main tiles (both run
//        the block's sample tiles and select, which are identical), and the rows use 8 banks (group g: 4g..4g+3).
template <uint32_t kNumHeads_, bool kSplit>
struct Fp4IndexerImpl {
  static_assert(kNumHeads_ == 32 || kNumHeads_ == 64);
  static constexpr uint32_t kNumGroups = 2, kNumKVStages = 4;
  // 128 B columns per block (rows x heads), split over the group's 2 math warpgroups
  static constexpr uint32_t kNumHeads = kNumHeads_, BLOCK_Q = 128 / kNumHeads, kRowsPerWG = BLOCK_Q / 2;
  static constexpr uint32_t kHeadDim = 128, kKeyBytes = 64;
  static constexpr uint32_t UMMA_M = 128, UMMA_N = 128;
  static constexpr uint32_t kTileKeys = UMMA_M;
  static constexpr uint32_t kTileBytes = kTileKeys * kKeyBytes;
  static constexpr uint32_t kQBytes = UMMA_N * kKeyBytes;
  static constexpr uint32_t kNumQStages = 2;
  static constexpr uint32_t kCap = 12288;
  static constexpr uint32_t kDenseLen = 6144;
  static constexpr uint32_t kSampleCap = 5120;  // 40 sample tiles of 128 keys
  static constexpr uint32_t kSampleTilesMax = kSampleCap / kTileKeys;
  static constexpr uint32_t kMathWarps = 8;  // per group
  static constexpr uint32_t kMathThreads = kMathWarps * 32;
  static constexpr uint32_t kNumThreads = 640;
  static constexpr uint32_t kMathRegs = 104, kLowRegs = 64;
  static_assert(kNumGroups * kMathThreads * kMathRegs + 128 * kLowRegs == 61440);
  // TMEM columns per group: accumulator, Q scales (4 per Q stage), KV scales (4 per KV stage)
  static constexpr uint32_t kSfQCol = UMMA_N;
  static constexpr uint32_t kSfKvCol = kSfQCol + 4 * kNumQStages;
  static constexpr uint32_t kGroupCols = 256;
  static_assert(kSfKvCol + 4 * kNumKVStages <= kGroupCols);
  static constexpr uint32_t kNumTmemCols = kGroupCols * kNumGroups;
  static constexpr uint32_t kSchedDepth = 4, kSchedEnd = 0xffffffffu;
  static constexpr uint32_t kSchedConsumers = kMathWarps + 1;  // + the MMA warp
  static constexpr uint32_t kLoadCols = 32;                    // TMEM columns per tcgen05.ld in the math warps
  static constexpr uint32_t kBanks = kSplit ? 8 : 4, kBankCap = kCap / kBanks;
  static constexpr uint32_t kMetaStride = 16, kPackedMaxLen = 65536;
  enum class Emit { NONE, KEYORDER, PACKED, WIDE };
  using tcgen05 = device::ptx::TCGen05<1>;

  struct alignas(16) BlockPlan {
    uint32_t kv_base, span, num_tiles, num_samples;  // num_samples: 128-key sample tiles
    uint32_t sample_stride, sample_base, sample_map, sample_limit;
    uint32_t start[BLOCK_Q], len[BLOCK_Q];
    bool dense;
  };

  struct GroupSmem {
    alignas(1024) uint8_t kv[kNumKVStages][kTileBytes];
    alignas(1024) uint8_t q[kNumQStages][kQBytes];
    alignas(128) uint32_t sf_kv[kNumKVStages][kTileKeys];  // UTCCP layout (transposed on load)
    alignas(128) uint32_t sf_q[kNumQStages][UMMA_N];
    alignas(16) bf16x2_t weights[kNumQStages][BLOCK_Q * kNumHeads / 2];
    alignas(16) uint16_t samp[BLOCK_Q][kSampleCap];  // bf16 bits of the sample scores
    alignas(16) uint32_t hist[2][BLOCK_Q][256];
    float thr[BLOCK_Q];
    uint32_t cnt[2][BLOCK_Q];
    uint32_t fullest[2][BLOCK_Q];  // the rows' fullest bank
    uint32_t sched_ids[kSchedDepth];
    BlockPlan sched_plans[kSchedDepth];
    uint64_t sched_full[kSchedDepth], sched_empty[kSchedDepth];
    uint64_t full_q[kNumQStages], empty_q[kNumQStages];
    uint64_t full_kv[kNumKVStages], empty_kv[kNumKVStages];
    uint64_t full_tmem, empty_tmem;
  };
  struct Smem {
    GroupSmem g[kNumGroups];
    uint32_t tmem_base;
  };
  static constexpr uint32_t kSmemBytes = sizeof(Smem);
  static_assert(kSmemBytes + 1024 <= 233472);

  template <uint32_t kNumStages>
  struct Ring {
    uint32_t stage = 0, phase = 0;
    SGL_DEVICE void advance() {
      if (++stage == kNumStages) stage = 0, phase ^= 1u;
    }
  };

  // sample strides (odd), the narrowest one whose sample of the block's span fits kSampleCap
  static constexpr uint32_t kNumSampleStrides = 5;
  static constexpr uint32_t sample_stride(uint32_t m) {
    return m == 0 ? 65u : m == 1 ? 101u : m == 2 ? 129u : m == 3 ? 193u : 257u;
  }
  SGL_DEVICE static uint32_t sample_key(const BlockPlan& plan, uint32_t i) {
    return plan.sample_base + i * plan.sample_stride;
  }

  // The block's plan: its key range in 128-key tiles and its sample (stride, base, at most kSampleCap samples).
  SGL_DEVICE static BlockPlan make_block_plan(const Fp4IndexerParams& p, uint32_t block_idx) {
    BlockPlan plan;
    uint32_t lo = 0xffffffffu, hi = 0, max_len = 0;
#pragma unroll
    for (uint32_t i = 0; i < BLOCK_Q; ++i) {
      const uint32_t row = block_idx * BLOCK_Q + i;
      uint32_t s = 0, e = 0;
      if (row < p.num_rows) {
        s = static_cast<uint32_t>(__ldg(p.ks + row));
        e = max(static_cast<uint32_t>(__ldg(p.ke + row)), s);
      }
      plan.start[i] = s;
      plan.len[i] = e - s;
      lo = min(lo, s);
      hi = max(hi, e);
      max_len = max(max_len, e - s);
    }
    plan.kv_base = lo & ~3u;
    plan.span = hi > plan.kv_base ? hi - plan.kv_base : 0u;
    plan.num_tiles = div_ceil(plan.span, kTileKeys);
    plan.num_samples = 0;
    plan.sample_stride = 0;
    plan.sample_base = 0;
    plan.sample_map = 0;
    plan.sample_limit = 0;
    plan.dense = max_len <= kDenseLen;
    if (!plan.dense) {
      uint32_t m = 0;
      while (m + 1 < kNumSampleStrides && div_ceil(plan.span, sample_stride(m)) > kSampleCap) {
        ++m;
      }
      plan.sample_stride = sample_stride(m);
      plan.sample_map = m;
      plan.sample_limit = p.sample_limit[m];
      plan.sample_base = plan.kv_base + ((block_idx * 2654435761u) >> 8) % plan.sample_stride;
      const uint32_t n = plan.sample_base < hi ? div_ceil(hi - plan.sample_base, plan.sample_stride) : 1u;
      // samples past n lie past every row: ceil(n / 128) tiles hold the sample set
      plan.num_samples = min(div_ceil(n, kTileKeys), kSampleTilesMax);
    }
    return plan;
  }

  SGL_DEVICE static uint32_t sched_peek(GroupSmem& gs, uint32_t k) {
    ptx::mbar_wait_parity(&gs.sched_full[k % kSchedDepth], (k / kSchedDepth) & 1u);
    return gs.sched_ids[k % kSchedDepth];
  }
  SGL_DEVICE static uint32_t take_block(GroupSmem& gs, uint32_t k, uint32_t lane_id, BlockPlan& plan) {
    const uint32_t b = sched_peek(gs, k);
    if (b != kSchedEnd) plan = gs.sched_plans[k % kSchedDepth];
    __syncwarp();
    if (lane_id == 0) ptx::mbar_arrive(&gs.sched_empty[k % kSchedDepth]);
    return b;
  }

  struct BlockProducer {
    uint32_t* sched = nullptr;
    uint32_t published = 0, unit = 0, num_units = 0;
    bool forward = false, ended = false;
    GroupSmem* peer = nullptr;
    SGL_DEVICE void init(const Fp4IndexerParams& params, uint32_t num_blocks, uint32_t u, uint32_t nu) {
      sched = params.sched;
      unit = u;
      num_units = nu;
      forward = make_block_plan(params, 0).num_tiles > make_block_plan(params, num_blocks - 1).num_tiles;
    }
    SGL_DEVICE uint32_t block_at(uint32_t i, uint32_t num_blocks) const {
      return forward ? i : num_blocks - 1 - i;
    }
    SGL_DEVICE void
    publish_to(const Fp4IndexerParams& params, GroupSmem& gs, uint32_t j, uint32_t lane_id, uint32_t num_blocks) {
      for (; !ended && published <= j; ++published) {
        const uint32_t s = published % kSchedDepth;
        ptx::mbar_wait_parity(&gs.sched_empty[s], ((published / kSchedDepth) & 1u) ^ 1u);
        if constexpr (kSplit) {
          if (peer != nullptr) {
            ptx::mbar_wait_parity(&peer->sched_empty[s], ((published / kSchedDepth) & 1u) ^ 1u);
          }
        }
        uint32_t b = kSchedEnd;
        if (lane_id == 0) {
          const uint32_t i = published == 0 && unit < num_blocks ? unit : num_units + atomicAdd(sched, 1u);
          BlockPlan plan;
          if (i < num_blocks) {
            b = block_at(i, num_blocks);
            plan = make_block_plan(params, b);
          }
          if constexpr (kSplit) {
            if (peer != nullptr) {
              // group 0 scans main tiles [0, half), group 1 [half, num_tiles)
              const uint32_t half = (plan.num_tiles + 1) / 2;
              if (b != kSchedEnd) {
                BlockPlan p1 = plan;
                p1.kv_base += half * kTileKeys;
                p1.num_tiles -= half;
                peer->sched_plans[s] = p1;
                plan.num_tiles = half;
              }
              peer->sched_ids[s] = b;
              ptx::mbar_arrive(&peer->sched_full[s]);
            }
          }
          if (b != kSchedEnd) gs.sched_plans[s] = plan;
          gs.sched_ids[s] = b;
          ptx::mbar_arrive(&gs.sched_full[s]);
        }
        ended = warp::broadcast(b, 0) == kSchedEnd;
      }
    }
  };

  SGL_DEVICE static bool
  find_rank_bin(const uint32_t* hist, uint32_t rank, uint32_t lane_id, uint32_t& bin, uint32_t& rank_in_bin) {
    AlignedVector<uint32_t, 4> lo, hi;
    lo.load(hist + 8 * lane_id);
    hi.load(hist + 8 * lane_id + 4);
    uint32_t count[8];
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
      count[i] = lo[i];
      count[i + 4] = hi[i];
    }
    uint32_t local = 0;
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
      local += count[i];
    }
    uint32_t above = warp::inclusive_sum<32, 32, 1>(local, lane_id);
    const uint32_t total = warp::broadcast(above, 0);
    above -= local;
    if (rank > total || rank == 0) return false;
    const bool found = above < rank && rank <= above + local;
    uint32_t found_bin = 0, found_rank = 0;
    uint32_t c = above;
#pragma unroll
    for (int32_t j = 7; j >= 0; --j) {
      const uint32_t next = c + count[j];
      if (c < rank && rank <= next) {
        found_bin = 8 * lane_id + j;
        found_rank = rank - c;
      }
      c = next;
    }
    const uint32_t src = __ffs(__ballot_sync(warp::kFullMask, found)) - 1;
    bin = warp::broadcast(found_bin, src);
    rank_in_bin = warp::broadcast(found_rank, src);
    return true;
  }

  // a[i] for a runtime i without dynamic register indexing (which would put the array in local memory)
  SGL_DEVICE static uint32_t pick(const uint32_t (&a)[BLOCK_Q], uint32_t i) {
    uint32_t v = a[0];
#pragma unroll
    for (uint32_t j = 1; j < BLOCK_Q; ++j) {
      v = i == j ? a[j] : v;
    }
    return v;
  }

  SGL_DEVICE static uint32_t bf16_code(uint32_t h) {
    return h ^ ((h & 0x8000u) ? 0xffffu : 0x8000u);
  }

  SGL_DEVICE static void run(const Fp4IndexerParams& params, Smem& smem) {
    const uint32_t warp_id = warp::broadcast(threadIdx.x / kWarpThreads, 0);
    const uint32_t lane_id = warp::get_lane_id();
    const uint32_t num_blocks = div_ceil(params.num_rows, BLOCK_Q);
    constexpr uint32_t kNumMathWarpsAll = kMathWarps * kNumGroups;

    if (warp_id == 0) {
      tcgen05::alloc(&smem.tmem_base, kNumTmemCols);
      tcgen05::fence_before_thread_sync();
    } else if (warp_id == 1) {
#pragma unroll
      for (uint32_t g = 0; g < kNumGroups; ++g) {
        GroupSmem& gs = smem.g[g];
        if (lane_id < kNumQStages) {
          ptx::mbar_init(&gs.full_q[lane_id], 1);
          ptx::mbar_init(&gs.empty_q[lane_id], kMathWarps + 1);
        }
        if (lane_id < kNumKVStages) {
          ptx::mbar_init(&gs.full_kv[lane_id], 1);
          ptx::mbar_init(&gs.empty_kv[lane_id], 1);
        }
        if (lane_id == 0) {
          ptx::mbar_init(&gs.full_tmem, 1);
          ptx::mbar_init(&gs.empty_tmem, kMathWarps);
        }
        if (lane_id < kSchedDepth) {
          ptx::mbar_init(&gs.sched_full[lane_id], 1);
          ptx::mbar_init(&gs.sched_empty[lane_id], kSchedConsumers + (kSplit && g == 1 ? 1 : 0));
        }
        for (uint32_t i = lane_id; i < sizeof(gs.hist) / 4; i += kWarpThreads) {
          (&gs.hist[0][0][0])[i] = 0;
        }
        if (lane_id < 2 * BLOCK_Q) {
          (&gs.cnt[0][0])[lane_id] = 0;
          (&gs.fullest[0][0])[lane_id] = 0;
        }
      }
      ptx::fence_barrier_init();
    } else if (warp_id == 2 && lane_id == 0) {
      ptx::prefetch_tensormap(&params.tmap_q);
      ptx::prefetch_tensormap(&params.tmap_weights);
      ptx::prefetch_tensormap(&params.tmap_kv);
    }
    __syncthreads();
    tcgen05::fence_after_thread_sync();
    const uint32_t tmem_base = smem.tmem_base;

    if (warp_id >= kNumMathWarpsAll) {
      ptx::setmaxnreg_dec<kLowRegs>();
      const uint32_t w = warp_id - kNumMathWarpsAll;  // TMA 0, UMMA 0, TMA 1, UMMA 1
      const uint32_t g = w / 2;
      GroupSmem& gs = smem.g[g];
      if (w % 2 == 0) {
        if constexpr (kSplit) {
          load_warp(params, gs, lane_id, num_blocks, blockIdx.x, gridDim.x, g == 0 ? &smem.g[1] : nullptr, g == 0);
        } else {
          load_warp(
              params, gs, lane_id, num_blocks, blockIdx.x * kNumGroups + g, gridDim.x * kNumGroups, nullptr, true);
        }
      } else {
        mma_warp(gs, tmem_base + g * kGroupCols, lane_id);
        tcgen05::fence_before_thread_sync();
        ptx::bar_arrive(kNumGroups + 1, (kNumMathWarpsAll + kNumGroups) * 32);
      }
    } else {
      ptx::setmaxnreg_inc<kMathRegs>();
      const uint32_t g = warp_id / kMathWarps;
      math_warps(params, smem.g[g], smem.g[0], tmem_base + g * kGroupCols, warp_id % kMathWarps, lane_id, g);
      ptx::bar_sync(kNumGroups + 1, (kNumMathWarpsAll + kNumGroups) * 32);
      if (warp_id == 0) {
        tcgen05::fence_after_thread_sync();
        tcgen05::dealloc(tmem_base, kNumTmemCols);
      }
    }
  }

  SGL_DEVICE static void load_warp(
      const Fp4IndexerParams& params,
      GroupSmem& gs,
      uint32_t lane_id,
      uint32_t num_blocks,
      uint32_t unit,
      uint32_t num_units,
      GroupSmem* peer,  // kSplit, group 0: group 1's schedule ring, published with the second half of each block
      bool produce) {   // false: kSplit group 1, which consumes the ring group 0 publishes
    Ring<kNumQStages> q_ring;
    Ring<kNumKVStages> kv_ring;
    BlockProducer producer;
    producer.init(params, num_blocks, unit, num_units);
    producer.peer = peer;
    if (produce) producer.publish_to(params, gs, 0, lane_id, num_blocks);
    const auto load_q = [&](uint32_t block_idx) {
      ptx::mbar_wait_parity(&gs.empty_q[q_ring.stage], q_ring.phase ^ 1);
      const auto q_stage = q_ring.stage;
      const auto bar = &gs.full_q[q_stage];
      // Q scales into the UTCCP layout: column n = row * heads + head sits at word (n % 32) * 4 + n / 32
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const uint32_t r = j / (kNumHeads / 32), h = j % (kNumHeads / 32) * 32 + lane_id;
        const uint32_t row = min(block_idx * BLOCK_Q + r, params.num_rows - 1);
        ptx::cp_async_ca_4B(ptx::to_shared(&gs.sf_q[q_stage][lane_id * 4 + j]), params.q_sf + row * kNumHeads + h);
      }
      ptx::cp_async_mbarrier_arrive(bar);
      __syncwarp();
      if (warp::elect_one_lane()) {
        const auto row0 = static_cast<int32_t>(block_idx * BLOCK_Q);
        ptx::mbar_arrive_expect_tx(bar, kQBytes + sizeof(gs.weights[0]));
        ptx::cp_async_bulk_tensor_2d(ptx::to_shared(gs.q[q_stage]), &params.tmap_q, 0, row0 * kNumHeads, bar);
        ptx::cp_async_bulk_tensor_2d(ptx::to_shared(gs.weights[q_stage]), &params.tmap_weights, 0, row0, bar);
      }
      __syncwarp();
      q_ring.advance();
    };
    const auto prepare_next = [&](uint32_t k) {
      if (produce) producer.publish_to(params, gs, k + 1, lane_id, num_blocks);
      const auto next = sched_peek(gs, k + 1);
      if (next != kSchedEnd) load_q(next);
    };
    {
      const auto b0 = sched_peek(gs, 0);
      if (b0 != kSchedEnd) load_q(b0);
    }
    for (uint32_t k = 0, block_idx = sched_peek(gs, 0); block_idx != kSchedEnd; block_idx = sched_peek(gs, ++k)) {
      const BlockPlan plan = gs.sched_plans[k % kSchedDepth];
      if (!produce) {  // a consumer of the ring: release the slot once the plan is read
        __syncwarp();
        if (lane_id == 0) ptx::mbar_arrive(&gs.sched_empty[k % kSchedDepth]);
      }
      for (uint32_t t = 0; t < plan.num_samples; ++t) {
        ptx::mbar_wait_parity(&gs.empty_kv[kv_ring.stage], kv_ring.phase ^ 1);
        const auto stage = kv_ring.stage;
        const auto bar = &gs.full_kv[stage];
        // tile row r = 32 j + lane: its scale at word (r % 32) * 4 + r / 32
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          const uint32_t key = sample_key(plan, t * kTileKeys + j * 32 + lane_id);
          ptx::cp_async_ca_4B(
              ptx::to_shared(&gs.sf_kv[stage][lane_id * 4 + j]), params.kv_sf + (key < plan.sample_limit ? key : 0u));
        }
        ptx::cp_async_mbarrier_arrive(bar);
        __syncwarp();
        if (warp::elect_one_lane()) {
          ptx::mbar_arrive_expect_tx(bar, kTileBytes);
          const uint32_t key0 = sample_key(plan, t * kTileKeys);
          ptx::cp_async_bulk_tensor_3d(
              ptx::to_shared(gs.kv[stage]),
              &params.tmap_kv_strided[plan.sample_map],
              0,
              static_cast<int32_t>(key0 % plan.sample_stride),
              static_cast<int32_t>(key0 / plan.sample_stride),
              bar);
        }
        __syncwarp();
        kv_ring.advance();
      }
      for (uint32_t t = 0; t < plan.num_tiles; ++t) {
        ptx::mbar_wait_parity(&gs.empty_kv[kv_ring.stage], kv_ring.phase ^ 1);
        const auto stage = kv_ring.stage;
        const auto bar = &gs.full_kv[stage];
        const uint32_t key0 = plan.kv_base + t * kTileKeys;
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          const uint32_t key = key0 + j * 32 + lane_id;
          ptx::cp_async_ca_4B(
              ptx::to_shared(&gs.sf_kv[stage][lane_id * 4 + j]), params.kv_sf + (key < params.num_kv ? key : 0u));
        }
        ptx::cp_async_mbarrier_arrive(bar);
        __syncwarp();
        if (warp::elect_one_lane()) {
          ptx::mbar_arrive_expect_tx(bar, kTileBytes);
          ptx::cp_async_bulk_tensor_2d(
              ptx::to_shared(gs.kv[stage]), &params.tmap_kv, 0, static_cast<int32_t>(key0), bar);
        }
        __syncwarp();
        kv_ring.advance();
        if (t == 0) prepare_next(k);
      }
      if (plan.num_tiles == 0) prepare_next(k);
    }
    if (produce && lane_id == 0) {
      const uint32_t last = max(num_blocks, num_units);
      atomicCAS(params.sched, last, 0u);
    }
  }

  SGL_DEVICE static void mma_warp(GroupSmem& gs, uint32_t tmem, uint32_t lane_id) {
    Ring<kNumQStages> q_ring;
    Ring<kNumKVStages> kv_ring;
    uint32_t tmem_phase = 0;
    const uint32_t idesc_0 = tcgen05::make_instr_desc_mxf4<UMMA_M, UMMA_N>().with_sf_id(0).bits;
    const uint32_t idesc_1 = tcgen05::make_instr_desc_mxf4<UMMA_M, UMMA_N>().with_sf_id(2).bits;
    const auto a_desc_0 = tcgen05::make_desc_kmajor_sw64(gs.kv[0]);
    const auto b_desc_0 = tcgen05::make_desc_kmajor_sw64(gs.q[0]);
    BlockPlan plan;
    for (uint32_t k = 0, block_idx = take_block(gs, 0, lane_id, plan); block_idx != kSchedEnd;
         block_idx = take_block(gs, ++k, lane_id, plan)) {
      const uint32_t q_stage = q_ring.stage;
      ptx::mbar_wait_parity(&gs.full_q[q_stage], q_ring.phase);
      const uint32_t num_tiles = plan.num_samples + plan.num_tiles;
      if (num_tiles == 0) {
        __syncwarp();
        if (lane_id == 0) ptx::mbar_arrive(&gs.empty_q[q_stage]);
        q_ring.advance();
        continue;
      }
      tcgen05::fence_after_thread_sync();
      ptx::fence_proxy_async_shared();  // the cp.async scale words, for the UTCCP
      const uint32_t taddr_sfb = tmem + kSfQCol + q_stage * 4;
      if (warp::elect_one_lane()) {
        tcgen05::cp_32x128b_warpx4(taddr_sfb, tcgen05::make_desc_sf_chunk(gs.sf_q[q_stage]).bits);
      }
      __syncwarp();
      const auto b_0 = b_desc_0.advance_bytes(q_stage * kQBytes);
      const auto b_1 = b_0.advance_bytes(32);
      for (uint32_t t = 0; t < num_tiles; ++t) {
        const uint32_t stage = kv_ring.stage;
        ptx::mbar_wait_parity(&gs.full_kv[stage], kv_ring.phase);
        tcgen05::fence_after_thread_sync();
        ptx::fence_proxy_async_shared();
        const uint32_t taddr_sfa = tmem + kSfKvCol + stage * 4;
        if (warp::elect_one_lane()) {
          tcgen05::cp_32x128b_warpx4(taddr_sfa, tcgen05::make_desc_sf_chunk(gs.sf_kv[stage]).bits);
        }
        __syncwarp();
        ptx::mbar_wait_parity(&gs.empty_tmem, tmem_phase ^ 1);
        tcgen05::fence_after_thread_sync();
        if (warp::elect_one_lane()) {
          const auto a_0 = a_desc_0.advance_bytes(stage * kTileBytes);
          const auto a_1 = a_0.advance_bytes(32);
          tcgen05::mma_mxf4_ss(tmem, a_0.bits, b_0.bits, idesc_0, taddr_sfa, taddr_sfb, 0);
          tcgen05::mma_mxf4_ss(tmem, a_1.bits, b_1.bits, idesc_1, taddr_sfa, taddr_sfb, 1);
          tcgen05::commit(&gs.full_tmem);
          tcgen05::commit(&gs.empty_kv[stage]);
        }
        __syncwarp();
        tmem_phase ^= 1;
        kv_ring.advance();
      }
      if (warp::elect_one_lane()) tcgen05::commit(&gs.empty_q[q_stage]);
      __syncwarp();
      q_ring.advance();
    }
  }

  enum class Kind { SAMPLE, BOUND, INTERIOR };

  SGL_DEVICE static Emit block_emit(const BlockPlan& plan) {
    if (plan.dense) return Emit::KEYORDER;
    uint32_t m = 0;
#pragma unroll
    for (uint32_t r = 0; r < BLOCK_Q; ++r) {
      m = max(m, plan.len[r]);
    }
    return m <= kPackedMaxLen ? Emit::PACKED : Emit::WIDE;
  }

  SGL_DEVICE static void math_warps(
      const Fp4IndexerParams& params,
      GroupSmem& gs,
      GroupSmem& gs0,  // group 0's: kSplit keeps the block's row counters there
      uint32_t tmem,
      uint32_t mw,  // math warp within the group
      uint32_t lane_id,
      uint32_t g) {
    const uint32_t wg = mw / 4;
    const uint32_t r0 = kRowsPerWG * wg;  // my rows r0 .. r0 + kRowsPerWG - 1
    const uint32_t tile_pos = (mw % 4) * 32 + lane_id;
    const uint32_t taddr = tmem + (((mw % 4) * 32) << 16) + r0 * kNumHeads;
    const uint32_t bar_id = 1 + g;
    uint32_t tmem_phase = 0;
    BlockPlan plan;
    for (uint32_t k = 0, block_idx = take_block(gs, 0, lane_id, plan); block_idx != kSchedEnd;
         block_idx = take_block(gs, ++k, lane_id, plan)) {
      const uint32_t q_stage = k % kNumQStages, q_phase = (k / kNumQStages) & 1u;
      ptx::mbar_wait_parity(&gs.full_q[q_stage], q_phase);
      bf16x2_t w[kRowsPerWG][kNumHeads / 2];
#pragma unroll
      for (uint32_t i = 0; i < kRowsPerWG; ++i) {
#pragma unroll
        for (uint32_t j = 0; j < kNumHeads / 2; ++j) {
          w[i][j] = gs.weights[q_stage][(r0 + i) * (kNumHeads / 2) + j];
        }
      }
      __syncwarp();
      if (lane_id == 0) ptx::mbar_arrive(&gs.empty_q[q_stage]);
      float thr[kRowsPerWG];
      uint32_t cnt[kRowsPerWG] = {};
      uint32_t start[kRowsPerWG], len[kRowsPerWG];
#pragma unroll
      for (uint32_t i = 0; i < kRowsPerWG; ++i) {
        start[i] = pick(plan.start, r0 + i);
        len[i] = pick(plan.len, r0 + i);
      }
      const uint32_t par = k & 1u;
      // my bank of row r0 as a 32-bit element offset (row r0 + i at + i kCap)
      const uint32_t row_a = block_idx * BLOCK_Q + r0;
      const uint32_t bank = (kSplit ? 4 * g : 0u) + mw % 4;
      GroupSmem& gc = kSplit ? gs0 : gs;  // the block's row counters
      const uint32_t bank_off = row_a * kCap + bank * kBankCap;
      const uint32_t lt = opaque(ptx::lanemask_lt(), lane_id);
      // per row the base of my bank, fixed for the block
      int32_t* ibase[kRowsPerWG];
      uint16_t* sbase[kRowsPerWG];
      // rel = key - start per row, as a block constant plus t * kTileKeys
      uint32_t rel0[kRowsPerWG], lenv[kRowsPerWG];
#pragma unroll
      for (uint32_t i = 0; i < kRowsPerWG; ++i) {
        ibase[i] = params.cand_indices + bank_off + i * kCap;
        sbase[i] = params.cand_scores + bank_off + i * kCap;
        rel0[i] = plan.kv_base + tile_pos - start[i];
        lenv[i] = len[i];
      }
      uint32_t taddr_b = taddr;
      // the lane that releases the accumulator, chosen once per block (the tcgen05 ld / wait are .sync.aligned)
      const bool leader = opaque(lane_id, lane_id) == 0;
      // rel per row as a running value, advanced by kTileKeys every main tile (tiles run in order 0 .. num_tiles);
      // the opaque copies keep these per-block constants in registers
      uint32_t relc[kRowsPerWG];
      {
#pragma unroll
        for (uint32_t i = 0; i < kRowsPerWG; ++i) {
          ibase[i] = opaque_ptr(ibase[i], lane_id);
          sbase[i] = opaque_ptr(sbase[i], lane_id);
          rel0[i] = opaque(rel0[i], lane_id);
          lenv[i] = opaque(lenv[i], lane_id);
        }
        taddr_b = opaque(taddr, lane_id);
#pragma unroll
        for (uint32_t i = 0; i < kRowsPerWG; ++i) {
          relc[i] = rel0[i];
        }
      }

      // ph_t: -1 waits on tmem_phase; 0 / 1 waits on that parity as a constant (the caller knows tmem_phase)
      const auto tile_p = [&](uint32_t t, auto kind_t, auto emit_t, auto ph_t) {
        constexpr Kind kKind = decltype(kind_t)::value;
        constexpr Emit kEm = decltype(emit_t)::value;
        constexpr int kPh = decltype(ph_t)::value;
        if constexpr (kPh < 0) {
          ptx::mbar_wait_parity(&gs.full_tmem, tmem_phase);
        } else {
          ptx::mbar_wait_parity(&gs.full_tmem, static_cast<uint32_t>(kPh));
        }
        tmem_phase ^= 1;
        tcgen05::fence_after_thread_sync();
        float acc[kRowsPerWG * kNumHeads];
#pragma unroll
        for (uint32_t c = 0; c < kRowsPerWG * kNumHeads; c += kLoadCols) {
          tcgen05::ld_32x32b<kLoadCols>(taddr_b + c, acc + c);
        }
        tcgen05::wait_ld();
        tcgen05::fence_before_thread_sync();
        // leader (lane 0, kept opaque per block) releases TMEM after tcgen05::wait_ld (.sync.aligned)
        if (leader) ptx::mbar_arrive(&gs.empty_tmem);
        uint32_t bits[kRowsPerWG];
        // interior tiles: every row's packs first; the FMA chains start from +0 = (the last pack & params.zero)
        bf16x2_t a2[kRowsPerWG][kNumHeads / 2];
        uint32_t z = 0;
        if constexpr (kKind == Kind::INTERIOR && (kEm == Emit::PACKED || kEm == Emit::WIDE)) {
#pragma unroll
          for (uint32_t i = 0; i < kRowsPerWG; ++i) {
#pragma unroll
            for (uint32_t p = 0; p < kNumHeads / 2; ++p) {
              a2[i][p] =
                  ptx::cvt_relu_bf16x2_f32(make_float2(acc[i * kNumHeads + 2 * p], acc[i * kNumHeads + 2 * p + 1]));
            }
          }
          z = ptx::and_b32(*reinterpret_cast<const uint32_t*>(&a2[kRowsPerWG - 1][kNumHeads / 2 - 1]), params.zero);
        }
#pragma unroll
        for (uint32_t i = 0; i < kRowsPerWG; ++i) {
          const auto score = acc + i * kNumHeads;
          bf16x2_t sum_0 = __floats2bfloat162_rn(0.0f, 0.0f), sum_1 = sum_0;
          if constexpr (kKind == Kind::INTERIOR && (kEm == Emit::PACKED || kEm == Emit::WIDE)) {
            // the FMA chain starts from +0 = (last pack & zero), so every pack issues before the first FMA (a run of
            // packs, no pack / FMA alternation); same arithmetic as below
            const auto& a = a2[i];
            sum_0 = sum_1 = *reinterpret_cast<const bf16x2_t*>(&z);
#pragma unroll
            for (uint32_t p = 0; p < kNumHeads / 2; p += 2) {
              sum_0 = __hfma2(a[p + 0], w[i][p + 0], sum_0);
              sum_1 = __hfma2(a[p + 1], w[i][p + 1], sum_1);
            }
          } else {
#pragma unroll
            for (uint32_t p = 0; p < kNumHeads / 2; p += 2) {
              const auto a_0 = ptx::cvt_relu_bf16x2_f32(make_float2(score[2 * p + 0], score[2 * p + 1]));
              const auto a_1 = ptx::cvt_relu_bf16x2_f32(make_float2(score[2 * p + 2], score[2 * p + 3]));
              sum_0 = __hfma2(a_0, w[i][p + 0], sum_0);
              sum_1 = __hfma2(a_1, w[i][p + 1], sum_1);
            }
          }
          const auto sum = __hadd2_rn(sum_0, sum_1);
          const bf16x2_t total = __hadd2_rn(__low2bfloat162(sum), __high2bfloat162(sum));
          bits[i] = *reinterpret_cast<const uint32_t*>(&total);
        }
        if constexpr (kKind == Kind::SAMPLE) {
          const uint32_t idx = t * kTileKeys + tile_pos;
          const uint32_t key = sample_key(plan, idx);
#pragma unroll
          for (uint32_t i = 0; i < kRowsPerWG; ++i) {
            gs.samp[r0 + i][idx] = static_cast<uint16_t>(bits[i]);
            if (key - start[i] < len[i] && key < plan.sample_limit && ((bits[i] >> 16) & 0x7FFFu) <= 0x7F80u) {
              atomicAdd(&gs.hist[0][r0 + i][bf16_code(bits[i] >> 16) >> 8], 1u);
            }
          }
        } else {
          const uint32_t key = plan.kv_base + t * kTileKeys + tile_pos;
          if constexpr (kEm == Emit::KEYORDER) {  // T = -inf dense block: every score at key - start
#pragma unroll
            for (uint32_t i = 0; i < kRowsPerWG; ++i) {
              const uint32_t slot = key - start[i];
              ptx::st_global_u16_if(slot < len[i], params.cand_scores + (row_a * kCap + slot) + i * kCap, bits[i]);
            }
          } else {
            bool pass[kRowsPerWG];
            uint32_t m[kRowsPerWG];
            uint32_t rel[kRowsPerWG];
#pragma unroll
            for (uint32_t i = 0; i < kRowsPerWG; ++i) {
              rel[i] = relc[i];
              relc[i] += kTileKeys;
            }
#pragma unroll
            for (uint32_t i = 0; i < kRowsPerWG; ++i) {
              pass[i] = __uint_as_float(bits[i] & 0xffff0000u) >= thr[i];
              if constexpr (kKind == Kind::BOUND) {
                pass[i] = pass[i] && rel[i] < lenv[i];
              }
              m[i] = __ballot_sync(warp::kFullMask, pass[i]);
            }
            {
              // per row: skip when hit-free; else lane prefix, one store bounded by the bank cap, cursor add.
              // A bank that fills keeps counting; the block end flags the row overflow.
              uint32_t any = 0;
#pragma unroll
              for (uint32_t i = 0; i < kRowsPerWG; ++i) {
                any |= m[i];
              }
              if (any != 0) {
#pragma unroll
                for (uint32_t i = 0; i < kRowsPerWG; ++i) {
                  const uint32_t slot = cnt[i] + __popc(m[i] & lt);
                  const bool st = pass[i] && slot < kBankCap;
                  const uint64_t ia = reinterpret_cast<uint64_t>(ibase[i]) + static_cast<uint64_t>(slot << 2);
                  if constexpr (kEm == Emit::PACKED) {
                    ptx::st_global_if(st, reinterpret_cast<void*>(ia), __byte_perm(rel[i], bits[i], 0x7610));
                  } else {
                    ptx::st_global_if(st, reinterpret_cast<void*>(ia), rel[i]);
                    ptx::st_global_u16_if(st, sbase[i] + slot, bits[i]);
                  }
                  cnt[i] += __popc(m[i]);
                }
              }
            }
          }
        }
      };

      const auto tile = [&](uint32_t t, auto kind_t, auto emit_t) {
        tile_p(t, kind_t, emit_t, std::integral_constant<int, -1>{});
      };

      if (plan.dense) {
#pragma unroll
        for (uint32_t i = 0; i < kRowsPerWG; ++i) {
          thr[i] = -INFINITY;
        }
      } else {
#pragma unroll 1
        for (uint32_t t = 0; t < plan.num_samples; ++t) {
          tile(t, std::integral_constant<Kind, Kind::SAMPLE>{}, std::integral_constant<Emit, Emit::NONE>{});
        }
        ptx::bar_sync(bar_id, kMathThreads);
        select(params, gs, plan, block_idx, mw, lane_id, bar_id, g);
#pragma unroll
        for (uint32_t i = 0; i < kRowsPerWG; ++i) {
          thr[i] = gs.thr[r0 + i];
        }
      }
      // tiles [lo, hi) lie inside all of my rows
      uint32_t lo = plan.num_tiles, hi = plan.num_tiles;
      bool nonempty = true;
      uint32_t row_lo = 0, row_hi = 0xffffffffu;
#pragma unroll
      for (uint32_t i = 0; i < kRowsPerWG; ++i) {
        nonempty = nonempty && len[i] > 0;
        row_lo = max(row_lo, start[i]);
        row_hi = min(row_hi, start[i] + len[i]);
      }
      const uint32_t clamped_lo = max(row_lo, plan.kv_base);
      if (nonempty && row_hi > clamped_lo) {
        lo = min(div_ceil(clamped_lo - plan.kv_base, kTileKeys), plan.num_tiles);
        hi = max(min((row_hi - plan.kv_base) / kTileKeys, plan.num_tiles), lo);
      }
      const auto main_tiles = [&](auto emit_t) {
#pragma unroll 2
        for (uint32_t t = 0; t < lo; ++t) {
          tile(t, std::integral_constant<Kind, Kind::BOUND>{}, emit_t);
        }
        {
          // interior pairs start on parity 0 (peel one tile otherwise): the two waits per pair use constant parities
          using In = std::integral_constant<Kind, Kind::INTERIOR>;
          uint32_t t = lo;
          if (t < hi && tmem_phase != 0) tile(t++, In{}, emit_t);
#pragma unroll 1
          for (; t + 2 <= hi; t += 2) {
            tile_p(t, In{}, emit_t, std::integral_constant<int, 0>{});
            tile_p(t + 1, In{}, emit_t, std::integral_constant<int, 1>{});
          }
          if (t < hi) tile(t, In{}, emit_t);
        }
#pragma unroll 2
        for (uint32_t t = hi; t < plan.num_tiles; ++t) {
          tile(t, std::integral_constant<Kind, Kind::BOUND>{}, emit_t);
        }
      };
      const Emit emit = block_emit(plan);
      if (emit == Emit::KEYORDER) {
        main_tiles(std::integral_constant<Emit, Emit::KEYORDER>{});
      } else if (emit == Emit::PACKED) {
        main_tiles(std::integral_constant<Emit, Emit::PACKED>{});
      } else {
        main_tiles(std::integral_constant<Emit, Emit::WIDE>{});
      }
      if (lane_id == 0) {
#pragma unroll
        for (uint32_t i = 0; i < kRowsPerWG; ++i) {
          atomicAdd(&gc.cnt[par][r0 + i], cnt[i]);
        }
      }
      if (emit != Emit::KEYORDER && lane_id < kRowsPerWG) {
        uint32_t raw = cnt[0];
#pragma unroll
        for (uint32_t i = 1; i < kRowsPerWG; ++i) {
          raw = lane_id == i ? cnt[i] : raw;
        }
        const uint32_t c = min(raw, kBankCap);
        atomicMax(&gc.fullest[par][r0 + lane_id], raw);
        const uint32_t row = row_a + lane_id;
        if (row < params.num_rows) params.cand_meta[static_cast<int64_t>(row) * kMetaStride + bank] = c;
      }
      if constexpr (kSplit) {
        ptx::bar_sync(kNumGroups + 2, 2 * kMathThreads);  // both groups' counts are in
      } else {
        ptx::bar_sync(bar_id, kMathThreads);
      }
      if (mw == 0 && lane_id < BLOCK_Q && (!kSplit || g == 0)) {
        const uint32_t row = block_idx * BLOCK_Q + lane_id;
        uint32_t c = gc.cnt[par][lane_id];
        gc.cnt[par][lane_id] = 0;
        const uint32_t fullest = gc.fullest[par][lane_id];
        gc.fullest[par][lane_id] = 0;
        const uint32_t row_len = pick(plan.len, lane_id);
        if (emit == Emit::KEYORDER) c = row_len;
        // past the slab, or a bank that filled (the banks keep their first kBankCap entries)
        const bool overflow = c > kCap || (emit != Emit::KEYORDER && fullest > kBankCap);
        if (row < params.num_rows) {
          params.cand_layout[row] = emit == Emit::KEYORDER ? 0 : emit == Emit::PACKED ? 1 : 2;
          if (emit != Emit::KEYORDER) {
            int32_t* const meta = params.cand_meta + static_cast<int64_t>(row) * kMetaStride;
            meta[8] = 0;
            meta[9] = static_cast<int32_t>(kBankCap);
            meta[10] = static_cast<int32_t>(kBanks);
          }
        }
        if (row < params.num_rows) {
          params.cand_count[row] = static_cast<int32_t>(c);
          params.cand_overflow[row] = overflow ? 1 : 0;
          if (params.fallback_rows != nullptr && (overflow || c < min(params.topk, row_len))) {
            const uint32_t slot = atomicAdd(&params.fallback_state[0], 1u);
            params.fallback_rows[slot] = static_cast<int32_t>(row);
          }
          if (plan.dense) {
            params.row_thresholds[row] = -INFINITY;
            params.row_samples[row] = 0;
          }
        }
      }
    }
  }

  // The group's 8 math warps: warp mw takes row mw / kWarpsPerRow and part mw % kWarpsPerRow of its level-1 count;
  // the row's first warp finishes its threshold.
  SGL_DEVICE static void select(
      const Fp4IndexerParams& params,
      GroupSmem& gs,
      const BlockPlan& plan,
      uint32_t block_idx,
      uint32_t mw,
      uint32_t lane_id,
      uint32_t bar_id,
      uint32_t g) {
    constexpr uint32_t kWarpsPerRow = kMathWarps / BLOCK_Q;
    const uint32_t r = mw / kWarpsPerRow, h = mw % kWarpsPerRow;
    const uint32_t start = pick(plan.start, r), len = pick(plan.len, r);
    AlignedVector<uint32_t, 4> lo, hi;
    lo.load(&gs.hist[0][r][8 * lane_id]);
    hi.load(&gs.hist[0][r][8 * lane_id + 4]);
    uint32_t local = 0;
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      local += lo[j] + hi[j];
    }
    const uint32_t samples = warp::reduce_sum(local);
    uint32_t pivot = 0xffffffffu, pivot_rank = 0;
    if (len > params.topk && samples > 0) {
      const float j = static_cast<float>(params.topk) * static_cast<float>(samples) / static_cast<float>(len);
      const float alpha = 4.5f * sqrtf(2.0f / j);
      const uint32_t rank = static_cast<uint32_t>(ceilf((1.0f + alpha) * j));
      uint32_t bin = 0, rank_in_bin = 0;
      if (find_rank_bin(&gs.hist[0][r][0], rank, lane_id, bin, rank_in_bin)) {
        pivot = bin;
        pivot_rank = rank_in_bin;
      }
    }
    if (pivot != 0xffffffffu) {
      const uint32_t num_vec = plan.num_samples * (kTileKeys / 8);
      for (uint32_t v = h * 32 + lane_id; v < num_vec; v += 32 * kWarpsPerRow) {
        AlignedVector<uint32_t, 4> x;
        x.load(&gs.samp[r][8 * v]);
#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
          const uint32_t raw = (x[j / 2] >> (16 * (j % 2))) & 0xffffu;
          const uint32_t code = bf16_code(raw);
          const uint32_t key = sample_key(plan, 8 * v + j);
          if (key - start < len && key < plan.sample_limit && (raw & 0x7FFFu) <= 0x7F80u && (code >> 8) == pivot) {
            atomicAdd(&gs.hist[1][r][code & 0xffu], 1u);
          }
        }
      }
    }
    ptx::bar_sync(bar_id, kMathThreads);
    if (h == 0) {
      float thr = -INFINITY;
      uint32_t bin = 0, rank_in_bin = 0;
      if (pivot != 0xffffffffu && find_rank_bin(&gs.hist[1][r][0], pivot_rank, lane_id, bin, rank_in_bin)) {
        const uint32_t code = (pivot << 8) | bin;
        thr = __uint_as_float((code ^ ((code & 0x8000u) ? 0x8000u : 0xffffu)) << 16);
      }
      __syncwarp();
      AlignedVector<uint32_t, 4> zeros;
      zeros.fill(0);
#pragma unroll
      for (uint32_t level = 0; level < 2; ++level) {
#pragma unroll
        for (uint32_t v = lane_id; v < 256 / 4; v += kWarpThreads) {
          zeros.store(&gs.hist[level][r][v * 4]);
        }
      }
      if (lane_id == 0) {
        gs.thr[r] = thr;
        const uint32_t row = block_idx * BLOCK_Q + r;
        if ((!kSplit || g == 0) && row < params.num_rows) {
          params.row_thresholds[row] = thr;
          params.row_samples[row] = static_cast<int32_t>(samples);
        }
      }
    }
    ptx::bar_sync(bar_id, kMathThreads);
  }
};

// Unified 3-math-warpgroup, 3-TMEM-stage, SPLIT_KV=384 engine for 32-head long contexts (num_kv > 65536, BLOCK_Q = 4,
// 512 threads = 16 warps):
// - Warps 0..11 (3 math warpgroups, 152 regs/thread): warpgroup wg owns dedicated TMEM stage wg and processes all 4
//   rows of tiles t = wg, wg + 3, wg + 6, ... using LDTM.x16 interleaved with F2FP/HFMA2, packed HSET2 bf16x2
//   threshold tests, and a 1-slot per-lane packed register hit buffer (6 branchless LOP3s/tile, ~14 hits/flush)
//   emitting into 12 private warp banks (bank = warp_id, kBankCap = 1024; meta[0..7] + meta[11..14]).
// - Warp 12 (kv_tma_warp, 56 regs): dynamic block producer + TMA loads for Q, weights, and KV (384 keys/stage).
// - Warp 13 (utccp_warp, 56 regs): warp-transposes TMA-loaded kv_sf and issues 3x UTCCP per 384-key split.
// - Warp 14 (mma_warp, 56 regs): uniform-register UMMA issuer driving 3 TMEM stages per 384-key split.
// - Warp 15 (sf_tma_warp, 56 regs): TMA loads for main kv_sf (384 keys/stage) + cp.async for q_sf and sample kv_sf.
struct Fp4IndexerH32Impl {
  static constexpr uint32_t kNumHeads = 32, BLOCK_Q = 4;
  static constexpr uint32_t kHeadDim = 128, kKeyBytes = 64;
  static constexpr uint32_t UMMA_M = 128, UMMA_N = 128;
  static constexpr uint32_t kTileKeys = UMMA_M;
  static constexpr uint32_t kTileBytes = kTileKeys * kKeyBytes;
  static constexpr uint32_t kQBytes = UMMA_N * kKeyBytes;
  static constexpr uint32_t kNumQStages = 2, kNumKVStages = 6, kNumTmemStages = 3;
  static constexpr uint32_t kSplitKeys = kNumTmemStages * kTileKeys;  // 384 keys per KV stage
  static constexpr uint32_t kCap = 12288, kDenseLen = 6144;
  static constexpr uint32_t kSampleCap = 5120, kSampleTilesMax = kSampleCap / kTileKeys;
  static constexpr uint32_t kMathWarpGroups = 3, kMathWarps = kMathWarpGroups * 4;
  static constexpr uint32_t kMathThreads = kMathWarps * 32;
  static constexpr uint32_t kNumThreads = 512;
  static constexpr uint32_t kMathRegs = 152, kLowRegs = 56;
  static_assert(kMathThreads * kMathRegs + 128 * kLowRegs <= 65536);
  static_assert(3 * 32 * kMathRegs + 32 * kLowRegs <= 16384);
  // TMEM layout (512 cols total): 3 x 128 accumulators + 2 x 4 Q scales + 6 x 12 KV scales = 464 <= 512
  static constexpr uint32_t kSfQCol = kNumTmemStages * UMMA_N;
  static constexpr uint32_t kSfKvCol = kSfQCol + 4 * kNumQStages;
  static constexpr uint32_t kNumTmemCols = 512;
  static_assert(kSfKvCol + 4 * kNumTmemStages * kNumKVStages <= kNumTmemCols);
  static constexpr uint32_t kSchedDepth = 4, kSchedEnd = 0xffffffffu;
  static constexpr uint32_t kSchedConsumers = kMathWarps + 3;               // 12 math + utccp + mma + sf_tma
  static constexpr uint32_t kBanks = kMathWarps, kBankCap = kCap / kBanks;  // 12 private warp banks x 1024 entries
  static_assert(kCap == kBanks * kBankCap);
  static constexpr uint32_t kMetaStride = 16, kPackedMaxLen = 65536;
  enum class Emit { NONE, KEYORDER, PACKED, WIDE };
  using tcgen05 = device::ptx::TCGen05<1>;
  using Base = Fp4IndexerImpl<32, false>;
  using BlockPlan = typename Base::BlockPlan;
  static constexpr uint32_t kNumSampleStrides = Base::kNumSampleStrides;

  static constexpr uint32_t sample_stride(uint32_t m) {
    return Base::sample_stride(m);
  }
  SGL_DEVICE static uint32_t sample_key(const BlockPlan& plan, uint32_t i) {
    return Base::sample_key(plan, i);
  }

  struct Smem {
    alignas(1024) uint8_t kv[kNumKVStages][kNumTmemStages][kTileBytes];
    alignas(1024) uint8_t q[kNumQStages][kQBytes];
    alignas(128) uint32_t sf_kv[kNumKVStages][kNumTmemStages][kTileKeys];
    alignas(128) uint32_t sf_q[kNumQStages][UMMA_N];
    alignas(16) bf16x2_t weights[kNumQStages][BLOCK_Q * kNumHeads / 2];
    alignas(16) uint16_t samp[BLOCK_Q][kSampleCap];
    alignas(16) uint32_t hist[2][BLOCK_Q][256];
    float thr[BLOCK_Q];
    uint32_t bank_cnt[2][BLOCK_Q][kBanks];
    uint32_t sched_ids[kSchedDepth];
    BlockPlan sched_plans[kSchedDepth];
    uint64_t sched_full[kSchedDepth], sched_empty[kSchedDepth];
    uint64_t full_q[kNumQStages], empty_q[kNumQStages], full_sf_q[kNumQStages];
    uint64_t full_kv[kNumKVStages], empty_kv[kNumKVStages], full_sf_kv[kNumKVStages];
    uint64_t full_tmem[kNumTmemStages], empty_tmem[kNumTmemStages];
    uint32_t tmem_base;
  };
  static constexpr uint32_t kSmemBytes = sizeof(Smem);
  static_assert(kSmemBytes + 1024 <= 233472);

  template <uint32_t kNumStages>
  using Ring = typename Base::template Ring<kNumStages>;

  SGL_DEVICE static uint32_t sched_peek(Smem& smem, uint32_t k) {
    ptx::mbar_wait_parity(&smem.sched_full[k % kSchedDepth], (k / kSchedDepth) & 1u);
    return smem.sched_ids[k % kSchedDepth];
  }
  SGL_DEVICE static uint32_t take_block(Smem& smem, uint32_t k, uint32_t lane_id, BlockPlan& plan) {
    const uint32_t b = sched_peek(smem, k);
    if (b != kSchedEnd) plan = smem.sched_plans[k % kSchedDepth];
    __syncwarp();
    if (lane_id == 0) ptx::mbar_arrive(&smem.sched_empty[k % kSchedDepth]);
    return b;
  }

  SGL_DEVICE static Emit block_emit(const BlockPlan& plan) {
    if (plan.dense) return Emit::KEYORDER;
    uint32_t m = 0;
#pragma unroll
    for (uint32_t r = 0; r < BLOCK_Q; ++r) {
      m = max(m, plan.len[r]);
    }
    return m <= kPackedMaxLen ? Emit::PACKED : Emit::WIDE;
  }

  SGL_DEVICE static void run(const Fp4IndexerParams& params, Smem& smem) {
    const uint32_t warp_id = warp::broadcast(threadIdx.x / kWarpThreads, 0);
    const uint32_t lane_id = warp::get_lane_id();
    const uint32_t num_blocks = div_ceil(params.num_rows, BLOCK_Q);

    if (warp_id == 0) {
      tcgen05::alloc(&smem.tmem_base, kNumTmemCols);
      tcgen05::fence_before_thread_sync();
    } else if (warp_id == 1) {
      if (lane_id < kNumQStages) {
        ptx::mbar_init(&smem.full_q[lane_id], 2);
        ptx::mbar_init(&smem.empty_q[lane_id], kMathWarps + 1);
        ptx::mbar_init(&smem.full_sf_q[lane_id], 1);
      }
      if (lane_id < kNumKVStages) {
        ptx::mbar_init(&smem.full_kv[lane_id], 2);
        ptx::mbar_init(&smem.empty_kv[lane_id], 1);
        ptx::mbar_init(&smem.full_sf_kv[lane_id], 1);
      }
      if (lane_id < kNumTmemStages) {
        ptx::mbar_init(&smem.full_tmem[lane_id], 1);
        ptx::mbar_init(&smem.empty_tmem[lane_id], 4);
      }
      if (lane_id < kSchedDepth) {
        ptx::mbar_init(&smem.sched_full[lane_id], 1);
        ptx::mbar_init(&smem.sched_empty[lane_id], kSchedConsumers);
      }
      for (uint32_t i = lane_id; i < sizeof(smem.hist) / 4; i += kWarpThreads) {
        (&smem.hist[0][0][0])[i] = 0;
      }
      for (uint32_t i = lane_id; i < sizeof(smem.bank_cnt) / 4; i += kWarpThreads) {
        (&smem.bank_cnt[0][0][0])[i] = 0;
      }
      ptx::fence_barrier_init();
    } else if (warp_id == 2 && lane_id == 0) {
      ptx::prefetch_tensormap(&params.tmap_q);
      ptx::prefetch_tensormap(&params.tmap_weights);
      ptx::prefetch_tensormap(&params.tmap_kv);
      ptx::prefetch_tensormap(&params.tmap_kv_sf);
    }
    __syncthreads();
    tcgen05::fence_after_thread_sync();
    const uint32_t tmem_base = smem.tmem_base;

    enum Role {
      WARP_TMA = kMathWarps,
      WARP_UTCCP = kMathWarps + 1,
      WARP_MMA = kMathWarps + 2,
      WARP_SF_TMA = kMathWarps + 3,
    };
    if (warp_id >= kMathWarps) {
      ptx::setmaxnreg_dec<kLowRegs>();
      if (warp_id == WARP_TMA) {
        tma_warp(params, smem, lane_id, num_blocks);
      } else if (warp_id == WARP_UTCCP) {
        utccp_warp(smem, tmem_base, lane_id);
        tcgen05::fence_before_thread_sync();
        ptx::bar_arrive(2, (kMathWarps + 2) * 32);
      } else if (warp_id == WARP_MMA) {
        mma_warp(smem, tmem_base, lane_id);
        tcgen05::fence_before_thread_sync();
        ptx::bar_arrive(2, (kMathWarps + 2) * 32);
      } else {
        sf_tma_warp(params, smem, lane_id);
      }
    } else {
      ptx::setmaxnreg_inc<kMathRegs>();
      math_warps(params, smem, tmem_base, warp_id, lane_id);
      ptx::bar_sync(2, (kMathWarps + 2) * 32);
      if (warp_id == 0) {
        tcgen05::fence_after_thread_sync();
        tcgen05::dealloc(tmem_base, kNumTmemCols);
      }
    }
  }

  SGL_DEVICE static void tma_warp(const Fp4IndexerParams& params, Smem& smem, uint32_t lane_id, uint32_t num_blocks) {
    Ring<kNumQStages> q_ring;
    Ring<kNumKVStages> kv_ring;
    uint32_t published = 0;
    const uint32_t unit = blockIdx.x, num_units = gridDim.x;
    const bool forward =
        Base::make_block_plan(params, 0).num_tiles > Base::make_block_plan(params, num_blocks - 1).num_tiles;
    bool ended = false;
    const auto publish_to = [&](uint32_t j) {
      for (; !ended && published <= j; ++published) {
        const uint32_t s = published % kSchedDepth;
        ptx::mbar_wait_parity(&smem.sched_empty[s], ((published / kSchedDepth) & 1u) ^ 1u);
        uint32_t b = kSchedEnd;
        if (lane_id == 0) {
          const uint32_t i = published == 0 && unit < num_blocks ? unit : num_units + atomicAdd(params.sched, 1u);
          if (i < num_blocks) {
            b = forward ? i : num_blocks - 1 - i;
            smem.sched_plans[s] = Base::make_block_plan(params, b);
          }
          smem.sched_ids[s] = b;
          ptx::mbar_arrive(&smem.sched_full[s]);
        }
        ended = warp::broadcast(b, 0) == kSchedEnd;
      }
    };
    const auto load_q = [&](uint32_t block_idx) {
      ptx::mbar_wait_parity(&smem.empty_q[q_ring.stage], q_ring.phase ^ 1);
      const uint32_t q_stage = q_ring.stage;
      __syncwarp();
      if (warp::elect_one_lane()) {
        const auto row0 = static_cast<int32_t>(block_idx * BLOCK_Q);
        const auto bar = &smem.full_q[q_stage];
        ptx::mbar_arrive_expect_tx(bar, kQBytes + sizeof(smem.weights[0]));
        ptx::cp_async_bulk_tensor_2d(ptx::to_shared(smem.q[q_stage]), &params.tmap_q, 0, row0 * kNumHeads, bar);
        ptx::cp_async_bulk_tensor_2d(ptx::to_shared(smem.weights[q_stage]), &params.tmap_weights, 0, row0, bar);
      }
      __syncwarp();
      q_ring.advance();
    };
    const auto prepare_next = [&](uint32_t k) {
      publish_to(k + 1);
      const auto next = sched_peek(smem, k + 1);
      if (next != kSchedEnd) load_q(next);
    };

    publish_to(0);
    {
      const auto b0 = sched_peek(smem, 0);
      if (b0 != kSchedEnd) load_q(b0);
    }
    for (uint32_t k = 0, block_idx = sched_peek(smem, 0); block_idx != kSchedEnd; block_idx = sched_peek(smem, ++k)) {
      const BlockPlan plan = smem.sched_plans[k % kSchedDepth];
      for (uint32_t t0 = 0; t0 < plan.num_samples; t0 += kNumTmemStages) {
        const uint32_t cnt = min(kNumTmemStages, plan.num_samples - t0);
        ptx::mbar_wait_parity(&smem.empty_kv[kv_ring.stage], kv_ring.phase ^ 1);
        const uint32_t stage = kv_ring.stage;
        __syncwarp();
        if (warp::elect_one_lane()) {
          const auto bar = &smem.full_kv[stage];
          ptx::mbar_arrive_expect_tx(bar, cnt * kTileBytes);
          for (uint32_t s = 0; s < cnt; ++s) {
            const uint32_t key0 = sample_key(plan, (t0 + s) * kTileKeys);
            ptx::cp_async_bulk_tensor_3d(
                ptx::to_shared(smem.kv[stage][s]),
                &params.tmap_kv_strided[plan.sample_map],
                0,
                static_cast<int32_t>(key0 % plan.sample_stride),
                static_cast<int32_t>(key0 / plan.sample_stride),
                bar);
          }
        }
        __syncwarp();
        kv_ring.advance();
      }
      const uint32_t full_splits = plan.num_tiles / kNumTmemStages;
      const uint32_t rem = plan.num_tiles % kNumTmemStages;
      for (uint32_t sp = 0; sp < full_splits; ++sp) {
        ptx::mbar_wait_parity(&smem.empty_kv[kv_ring.stage], kv_ring.phase ^ 1);
        const uint32_t stage = kv_ring.stage;
        __syncwarp();
        if (warp::elect_one_lane()) {
          const auto bar = &smem.full_kv[stage];
          const uint32_t key0 = plan.kv_base + sp * kSplitKeys;
          ptx::mbar_arrive_expect_tx(bar, kNumTmemStages * kTileBytes);
#pragma unroll
          for (uint32_t s = 0; s < kNumTmemStages; ++s) {
            ptx::cp_async_bulk_tensor_2d(
                ptx::to_shared(smem.kv[stage][s]), &params.tmap_kv, 0, static_cast<int32_t>(key0 + s * kTileKeys), bar);
          }
        }
        __syncwarp();
        kv_ring.advance();
        if (sp == 0) prepare_next(k);
      }
      if (rem > 0) {
        ptx::mbar_wait_parity(&smem.empty_kv[kv_ring.stage], kv_ring.phase ^ 1);
        const uint32_t stage = kv_ring.stage;
        __syncwarp();
        if (warp::elect_one_lane()) {
          const auto bar = &smem.full_kv[stage];
          const uint32_t key0 = plan.kv_base + full_splits * kSplitKeys;
          ptx::mbar_arrive_expect_tx(bar, rem * kTileBytes);
          for (uint32_t s = 0; s < rem; ++s) {
            ptx::cp_async_bulk_tensor_2d(
                ptx::to_shared(smem.kv[stage][s]), &params.tmap_kv, 0, static_cast<int32_t>(key0 + s * kTileKeys), bar);
          }
        }
        __syncwarp();
        kv_ring.advance();
        if (full_splits == 0) prepare_next(k);
      }
      if (plan.num_tiles == 0) prepare_next(k);
    }
    if (lane_id == 0) {
      const uint32_t last = max(num_blocks, num_units);
      atomicCAS(params.sched, last, 0u);
    }
  }

  SGL_DEVICE static void sf_tma_warp(const Fp4IndexerParams& params, Smem& smem, uint32_t lane_id) {
    Ring<kNumQStages> q_ring;
    Ring<kNumKVStages> kv_ring;
    BlockPlan plan;
    for (uint32_t k = 0, block_idx = take_block(smem, 0, lane_id, plan); block_idx != kSchedEnd;
         block_idx = take_block(smem, ++k, lane_id, plan)) {
      const uint32_t q_stage = q_ring.stage;
      ptx::mbar_wait_parity(&smem.empty_q[q_stage], q_ring.phase ^ 1);
      const auto q_bar = &smem.full_sf_q[q_stage];
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const uint32_t row = min(block_idx * BLOCK_Q + j, params.num_rows - 1);
        ptx::cp_async_ca_4B(
            ptx::to_shared(&smem.sf_q[q_stage][lane_id * 4 + j]), params.q_sf + row * kNumHeads + lane_id);
      }
      ptx::cp_async_mbarrier_arrive(q_bar);
      __syncwarp();
      if (lane_id == 0) ptx::mbar_arrive(q_bar);
      q_ring.advance();

      for (uint32_t t0 = 0; t0 < plan.num_samples; t0 += kNumTmemStages) {
        const uint32_t cnt = min(kNumTmemStages, plan.num_samples - t0);
        const uint32_t stage = kv_ring.stage;
        ptx::mbar_wait_parity(&smem.empty_kv[stage], kv_ring.phase ^ 1);
        const auto bar = &smem.full_sf_kv[stage];
        for (uint32_t s = 0; s < cnt; ++s) {
#pragma unroll
          for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t key = sample_key(plan, (t0 + s) * kTileKeys + j * 32 + lane_id);
            ptx::cp_async_ca_4B(
                ptx::to_shared(&smem.sf_kv[stage][s][lane_id * 4 + j]),
                params.kv_sf + (key < plan.sample_limit ? key : 0u));
          }
        }
        ptx::cp_async_mbarrier_arrive(bar);
        __syncwarp();
        if (lane_id == 0) ptx::mbar_arrive(bar);
        kv_ring.advance();
      }
      const uint32_t full_splits = plan.num_tiles / kNumTmemStages;
      const uint32_t rem = plan.num_tiles % kNumTmemStages;
      for (uint32_t sp = 0; sp < full_splits; ++sp) {
        const uint32_t stage = kv_ring.stage;
        ptx::mbar_wait_parity(&smem.empty_kv[stage], kv_ring.phase ^ 1);
        __syncwarp();
        if (warp::elect_one_lane()) {
          const auto bar = &smem.full_sf_kv[stage];
          const uint32_t key0 = plan.kv_base + sp * kSplitKeys;
          ptx::mbar_arrive_expect_tx(bar, kNumTmemStages * kTileKeys * 4u);
#pragma unroll
          for (uint32_t s = 0; s < kNumTmemStages; ++s) {
            ptx::cp_async_bulk_tensor_2d(
                ptx::to_shared(smem.sf_kv[stage][s]),
                &params.tmap_kv_sf,
                static_cast<int32_t>(key0 + s * kTileKeys),
                0,
                bar);
          }
        }
        __syncwarp();
        kv_ring.advance();
      }
      if (rem > 0) {
        const uint32_t stage = kv_ring.stage;
        ptx::mbar_wait_parity(&smem.empty_kv[stage], kv_ring.phase ^ 1);
        __syncwarp();
        if (warp::elect_one_lane()) {
          const auto bar = &smem.full_sf_kv[stage];
          const uint32_t key0 = plan.kv_base + full_splits * kSplitKeys;
          ptx::mbar_arrive_expect_tx(bar, rem * kTileKeys * 4u);
          for (uint32_t s = 0; s < rem; ++s) {
            ptx::cp_async_bulk_tensor_2d(
                ptx::to_shared(smem.sf_kv[stage][s]),
                &params.tmap_kv_sf,
                static_cast<int32_t>(key0 + s * kTileKeys),
                0,
                bar);
          }
        }
        __syncwarp();
        kv_ring.advance();
      }
    }
  }

  SGL_DEVICE static void utccp_warp(Smem& smem, uint32_t tmem_base, uint32_t lane_id) {
    Ring<kNumQStages> q_ring;
    Ring<kNumKVStages> kv_ring;
    const auto transpose_128 = [&](uint32_t* ptr) {
      AlignedVector<uint32_t, 4> v;
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        v[i] = ptr[i * 32 + lane_id];
      }
      __syncwarp();
      v.store(ptr, lane_id);
    };
    BlockPlan plan;
    for (uint32_t k = 0, block_idx = take_block(smem, 0, lane_id, plan); block_idx != kSchedEnd;
         block_idx = take_block(smem, ++k, lane_id, plan)) {
      const uint32_t q_stage = q_ring.stage;
      ptx::mbar_wait_parity(&smem.full_sf_q[q_stage], q_ring.phase);
      tcgen05::fence_after_thread_sync();
      ptx::fence_proxy_async_shared();
      __syncwarp();
      if (warp::elect_one_lane()) {
        if (plan.num_samples + plan.num_tiles > 0) {
          tcgen05::cp_32x128b_warpx4(
              tmem_base + kSfQCol + q_stage * 4, tcgen05::make_desc_sf_chunk(smem.sf_q[q_stage]).bits);
          tcgen05::fence_before_thread_sync();
        }
        ptx::mbar_arrive(&smem.full_q[q_stage]);
      }
      __syncwarp();
      q_ring.advance();

      for (uint32_t t0 = 0; t0 < plan.num_samples; t0 += kNumTmemStages) {
        const uint32_t cnt = min(kNumTmemStages, plan.num_samples - t0);
        const uint32_t stage = kv_ring.stage;
        ptx::mbar_wait_parity(&smem.full_sf_kv[stage], kv_ring.phase);
        tcgen05::fence_after_thread_sync();
        ptx::fence_proxy_async_shared();
        __syncwarp();
        if (warp::elect_one_lane()) {
          const uint32_t taddr_sfa = tmem_base + kSfKvCol + stage * (4 * kNumTmemStages);
          for (uint32_t s = 0; s < cnt; ++s) {
            tcgen05::cp_32x128b_warpx4(taddr_sfa + s * 4, tcgen05::make_desc_sf_chunk(smem.sf_kv[stage][s]).bits);
          }
          tcgen05::fence_before_thread_sync();
          ptx::mbar_arrive(&smem.full_kv[stage]);
        }
        __syncwarp();
        kv_ring.advance();
      }
      const uint32_t full_splits = plan.num_tiles / kNumTmemStages;
      const uint32_t rem = plan.num_tiles % kNumTmemStages;
      for (uint32_t sp = 0; sp < full_splits; ++sp) {
        const uint32_t stage = kv_ring.stage;
        ptx::mbar_wait_parity(&smem.full_sf_kv[stage], kv_ring.phase);
        tcgen05::fence_after_thread_sync();
#pragma unroll
        for (uint32_t s = 0; s < kNumTmemStages; ++s) {
          transpose_128(smem.sf_kv[stage][s]);
        }
        ptx::fence_proxy_async_shared();
        __syncwarp();
        if (warp::elect_one_lane()) {
          const uint32_t taddr_sfa = tmem_base + kSfKvCol + stage * (4 * kNumTmemStages);
#pragma unroll
          for (uint32_t s = 0; s < kNumTmemStages; ++s) {
            tcgen05::cp_32x128b_warpx4(taddr_sfa + s * 4, tcgen05::make_desc_sf_chunk(smem.sf_kv[stage][s]).bits);
          }
          tcgen05::fence_before_thread_sync();
          ptx::mbar_arrive(&smem.full_kv[stage]);
        }
        __syncwarp();
        kv_ring.advance();
      }
      if (rem > 0) {
        const uint32_t stage = kv_ring.stage;
        ptx::mbar_wait_parity(&smem.full_sf_kv[stage], kv_ring.phase);
        tcgen05::fence_after_thread_sync();
        for (uint32_t s = 0; s < rem; ++s) {
          transpose_128(smem.sf_kv[stage][s]);
        }
        ptx::fence_proxy_async_shared();
        __syncwarp();
        if (warp::elect_one_lane()) {
          const uint32_t taddr_sfa = tmem_base + kSfKvCol + stage * (4 * kNumTmemStages);
          for (uint32_t s = 0; s < rem; ++s) {
            tcgen05::cp_32x128b_warpx4(taddr_sfa + s * 4, tcgen05::make_desc_sf_chunk(smem.sf_kv[stage][s]).bits);
          }
          tcgen05::fence_before_thread_sync();
          ptx::mbar_arrive(&smem.full_kv[stage]);
        }
        __syncwarp();
        kv_ring.advance();
      }
    }
  }

  SGL_DEVICE static void mma_warp(Smem& smem, uint32_t tmem_base, uint32_t lane_id) {
    Ring<kNumQStages> q_ring;
    Ring<kNumKVStages> kv_ring;
    uint32_t tmem_phase[kNumTmemStages] = {0, 0, 0};
    const uint32_t idesc_0 = tcgen05::make_instr_desc_mxf4<UMMA_M, UMMA_N>().with_sf_id(0).bits;
    const uint32_t idesc_1 = tcgen05::make_instr_desc_mxf4<UMMA_M, UMMA_N>().with_sf_id(2).bits;
    const auto a_desc_0 = tcgen05::make_desc_kmajor_sw64(smem.kv[0][0]);
    const auto b_desc_0 = tcgen05::make_desc_kmajor_sw64(smem.q[0]);
    BlockPlan plan;
    for (uint32_t k = 0, block_idx = take_block(smem, 0, lane_id, plan); block_idx != kSchedEnd;
         block_idx = take_block(smem, ++k, lane_id, plan)) {
      const uint32_t q_stage = q_ring.stage;
      ptx::mbar_wait_parity(&smem.full_q[q_stage], q_ring.phase);
      const uint32_t num_total = plan.num_samples + plan.num_tiles;
      if (num_total == 0) {
        __syncwarp();
        if (lane_id == 0) ptx::mbar_arrive(&smem.empty_q[q_stage]);
        q_ring.advance();
        continue;
      }
      tcgen05::fence_after_thread_sync();
      const uint32_t taddr_sfb = tmem_base + kSfQCol + q_stage * 4;
      const auto b_0 = b_desc_0.advance_bytes(q_stage * kQBytes);
      const auto b_1 = b_0.advance_bytes(32);

      const auto run_split_cnt = [&](uint32_t cnt) {
        const uint32_t stage = kv_ring.stage;
        ptx::mbar_wait_parity(&smem.full_kv[stage], kv_ring.phase);
        const uint32_t taddr_sfa0 = tmem_base + kSfKvCol + stage * (4 * kNumTmemStages);
        const auto a_stage = a_desc_0.advance_bytes(stage * kNumTmemStages * kTileBytes);
        for (uint32_t s = 0; s < cnt; ++s) {
          ptx::mbar_wait_parity(&smem.empty_tmem[s], tmem_phase[s] ^ 1);
          tcgen05::fence_after_thread_sync();
          if (warp::elect_one_lane()) {
            const auto a_0 = a_stage.advance_bytes(s * kTileBytes);
            const auto a_1 = a_0.advance_bytes(32);
            tcgen05::mma_mxf4_ss(tmem_base + s * UMMA_N, a_0.bits, b_0.bits, idesc_0, taddr_sfa0 + s * 4, taddr_sfb, 0);
            tcgen05::mma_mxf4_ss(tmem_base + s * UMMA_N, a_1.bits, b_1.bits, idesc_1, taddr_sfa0 + s * 4, taddr_sfb, 1);
            tcgen05::commit(&smem.full_tmem[s]);
          }
          __syncwarp();
          tmem_phase[s] ^= 1;
        }
        if (warp::elect_one_lane()) tcgen05::commit(&smem.empty_kv[stage]);
        __syncwarp();
        kv_ring.advance();
      };

      for (uint32_t t0 = 0; t0 < plan.num_samples; t0 += kNumTmemStages) {
        run_split_cnt(min(kNumTmemStages, plan.num_samples - t0));
      }
      const uint32_t full_splits = plan.num_tiles / kNumTmemStages;
      const uint32_t rem = plan.num_tiles % kNumTmemStages;
#pragma unroll 1
      for (uint32_t sp = 0; sp < full_splits; ++sp) {
        const uint32_t stage = kv_ring.stage;
        ptx::mbar_wait_parity(&smem.full_kv[stage], kv_ring.phase);
        const uint32_t taddr_sfa0 = tmem_base + kSfKvCol + stage * (4 * kNumTmemStages);
        const auto a_stage = a_desc_0.advance_bytes(stage * kNumTmemStages * kTileBytes);
#pragma unroll
        for (uint32_t s = 0; s < kNumTmemStages; ++s) {
          ptx::mbar_wait_parity(&smem.empty_tmem[s], tmem_phase[s] ^ 1);
          tcgen05::fence_after_thread_sync();
          if (warp::elect_one_lane()) {
            const auto a_0 = a_stage.advance_bytes(s * kTileBytes);
            const auto a_1 = a_0.advance_bytes(32);
            tcgen05::mma_mxf4_ss(tmem_base + s * UMMA_N, a_0.bits, b_0.bits, idesc_0, taddr_sfa0 + s * 4, taddr_sfb, 0);
            tcgen05::mma_mxf4_ss(tmem_base + s * UMMA_N, a_1.bits, b_1.bits, idesc_1, taddr_sfa0 + s * 4, taddr_sfb, 1);
            tcgen05::commit(&smem.full_tmem[s]);
          }
          __syncwarp();
          tmem_phase[s] ^= 1;
        }
        if (warp::elect_one_lane()) tcgen05::commit(&smem.empty_kv[stage]);
        __syncwarp();
        kv_ring.advance();
      }
      if (rem > 0) run_split_cnt(rem);

      if (warp::elect_one_lane()) tcgen05::commit(&smem.empty_q[q_stage]);
      __syncwarp();
      q_ring.advance();
    }
  }

  enum class Kind { SAMPLE, BOUND, INTERIOR };

  SGL_DEVICE static void select(
      const Fp4IndexerParams& params,
      Smem& smem,
      const BlockPlan& plan,
      uint32_t block_idx,
      uint32_t warp_id,
      uint32_t lane_id) {
    constexpr uint32_t kWarpsPerRow = kMathWarps / BLOCK_Q;  // 3 warps per row
    const uint32_t r = warp_id / kWarpsPerRow, h = warp_id % kWarpsPerRow;
    const uint32_t start = Base::pick(plan.start, r), len = Base::pick(plan.len, r);
    AlignedVector<uint32_t, 4> lo, hi;
    lo.load(&smem.hist[0][r][8 * lane_id]);
    hi.load(&smem.hist[0][r][8 * lane_id + 4]);
    uint32_t local = 0;
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      local += lo[j] + hi[j];
    }
    const uint32_t samples = warp::reduce_sum(local);
    uint32_t pivot = 0xffffffffu, pivot_rank = 0;
    if (len > params.topk && samples > 0) {
      const float j = static_cast<float>(params.topk) * static_cast<float>(samples) / static_cast<float>(len);
      const float alpha = 4.5f * sqrtf(2.0f / j);
      const uint32_t rank = static_cast<uint32_t>(ceilf((1.0f + alpha) * j));
      uint32_t bin = 0, rank_in_bin = 0;
      if (Base::find_rank_bin(&smem.hist[0][r][0], rank, lane_id, bin, rank_in_bin)) {
        pivot = bin;
        pivot_rank = rank_in_bin;
      }
    }
    if (pivot != 0xffffffffu) {
      const uint32_t num_vec = plan.num_samples * (kTileKeys / 8);
      for (uint32_t v = h * 32 + lane_id; v < num_vec; v += 32 * kWarpsPerRow) {
        AlignedVector<uint32_t, 4> x;
        x.load(&smem.samp[r][8 * v]);
#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
          const uint32_t raw = (x[j / 2] >> (16 * (j % 2))) & 0xffffu;
          const uint32_t code = Base::bf16_code(raw);
          const uint32_t key = sample_key(plan, 8 * v + j);
          if (key - start < len && key < plan.sample_limit && (raw & 0x7FFFu) <= 0x7F80u && (code >> 8) == pivot) {
            atomicAdd(&smem.hist[1][r][code & 0xffu], 1u);
          }
        }
      }
    }
    ptx::bar_sync(1, kMathThreads);
    if (h == 0) {
      float thr = -INFINITY;
      uint32_t bin = 0, rank_in_bin = 0;
      if (pivot != 0xffffffffu && Base::find_rank_bin(&smem.hist[1][r][0], pivot_rank, lane_id, bin, rank_in_bin)) {
        const uint32_t code = (pivot << 8) | bin;
        thr = __uint_as_float((code ^ ((code & 0x8000u) ? 0x8000u : 0xffffu)) << 16);
      }
      __syncwarp();
      AlignedVector<uint32_t, 4> zeros;
      zeros.fill(0);
#pragma unroll
      for (uint32_t level = 0; level < 2; ++level) {
#pragma unroll
        for (uint32_t v = lane_id; v < 256 / 4; v += kWarpThreads) {
          zeros.store(&smem.hist[level][r][v * 4]);
        }
      }
      if (lane_id == 0) {
        smem.thr[r] = thr;
        const uint32_t row = block_idx * BLOCK_Q + r;
        if (row < params.num_rows) {
          params.row_thresholds[row] = thr;
          params.row_samples[row] = static_cast<int32_t>(samples);
        }
      }
    }
    ptx::bar_sync(1, kMathThreads);
  }

  SGL_DEVICE static void
  math_warps(const Fp4IndexerParams& params, Smem& smem, uint32_t tmem_base, uint32_t warp_id, uint32_t lane_id) {
    const uint32_t wg = warp_id / 4;
    const uint32_t mw = warp_id % 4;
    const uint32_t bank = warp_id;
    const uint32_t tile_pos = mw * 32 + lane_id;
    const uint32_t taddr = tmem_base + wg * UMMA_N + ((mw * 32) << 16);
    uint32_t full_tmem_bar = ptx::to_shared(&smem.full_tmem[wg]);
    uint32_t empty_tmem_bar = ptx::to_shared(&smem.empty_tmem[wg]);
    asm("" : "+r"(full_tmem_bar), "+r"(empty_tmem_bar));
    uint32_t tmem_phase = 0;
    BlockPlan plan;
    for (uint32_t k = 0, block_idx = take_block(smem, 0, lane_id, plan); block_idx != kSchedEnd;
         block_idx = take_block(smem, ++k, lane_id, plan)) {
      const uint32_t q_stage = k % kNumQStages, q_phase = (k / kNumQStages) & 1u;
      ptx::mbar_wait_parity(&smem.full_q[q_stage], q_phase);
      bf16x2_t w[BLOCK_Q][kNumHeads / 2];
#pragma unroll
      for (uint32_t i = 0; i < BLOCK_Q; ++i) {
#pragma unroll
        for (uint32_t j = 0; j < kNumHeads / 2; ++j) {
          w[i][j] = smem.weights[q_stage][i * (kNumHeads / 2) + j];
        }
      }
      __syncwarp();
      if (lane_id == 0) ptx::mbar_arrive(&smem.empty_q[q_stage]);

      uint32_t thr_pair[2] = {0xff80ff80u, 0xff80ff80u};  // packed {thr[2p], thr[2p+1]} as bf16x2
      uint32_t start[BLOCK_Q], len[BLOCK_Q];
#pragma unroll
      for (uint32_t i = 0; i < BLOCK_Q; ++i) {
        start[i] = plan.start[i];
        len[i] = plan.len[i];
      }
      const uint32_t par = k & 1u;
      const uint32_t row0 = block_idx * BLOCK_Q;
      const uint32_t bank_off = row0 * kCap + bank * kBankCap;
      const uint32_t lt = opaque(ptx::lanemask_lt(), lane_id);
      uint32_t taddr_b = taddr;
      asm("" : "+r"(taddr_b));
      const bool leader = opaque(lane_id, lane_id) == 0;
      uint32_t cnt[BLOCK_Q] = {0, 0, 0, 0};
      // 1-slot per-lane register hit buffer: accumulates ~14 hits across 128 (lane, row) slots before flushing in a
      // single coalesced burst. Packing two 16-bit tile indices into buf_t01/buf_t23 (covers up to 65535*128 = 8.38M
      // keys) lets every per-tile update compile to just 6 branchless LOP3 instructions (zero SEL, zero ISETP, zero
      // VIADD).
      uint32_t buf_t01 = 0, buf_t23 = 0;
      uint32_t buf_sc01 = 0, buf_sc23 = 0;
      uint32_t buf_m01 = 0, buf_m23 = 0;

      const auto flush_buf = [&](auto emit_t) {
        constexpr Emit kEm = decltype(emit_t)::value;
        const uint32_t key_base = plan.kv_base + tile_pos;
#pragma unroll
        for (uint32_t i = 0; i < BLOCK_Q; ++i) {
          const bool hit = (((i < 2 ? buf_m01 : buf_m23) >> (16 * (i & 1u))) & 0xFFFFu) != 0;
          const uint32_t m = __ballot_sync(warp::kFullMask, hit);
          if (m != 0) {
            const uint32_t slot = cnt[i] + __popc(m & lt);
            cnt[i] += __popc(m);
            const bool st = hit && slot < kBankCap;
            const uint32_t ti = ((i < 2 ? buf_t01 : buf_t23) >> (16 * (i & 1u))) & 0xFFFFu;
            const uint32_t rel = key_base + (ti << 7) - start[i];
            const uint32_t sc = ((i < 2 ? buf_sc01 : buf_sc23) >> (16 * (i & 1u))) & 0xFFFFu;
            const uint64_t off = static_cast<uint64_t>(bank_off + i * kCap) + slot;
            if constexpr (kEm == Emit::PACKED) {
              ptx::st_global_if(st, params.cand_indices + off, (sc << 16) | (rel & 0xFFFFu));
            } else {
              ptx::st_global_if(st, params.cand_indices + off, rel);
              ptx::st_global_u16_if(st, params.cand_scores + off, sc);
            }
          }
        }
        buf_m01 = 0;
        buf_m23 = 0;
      };

      const auto tile_p = [&](uint32_t t, uint32_t t_x2, auto kind_t, auto emit_t, auto ph_t) {
        constexpr Kind kKind = decltype(kind_t)::value;
        constexpr Emit kEm = decltype(emit_t)::value;
        constexpr int kPh = decltype(ph_t)::value;
        if constexpr (kPh < 0) {
          ptx::mbar_wait_parity(full_tmem_bar, tmem_phase);
        } else {
          ptx::mbar_wait_parity(full_tmem_bar, static_cast<uint32_t>(kPh));
        }
        tmem_phase ^= 1;
        tcgen05::fence_after_thread_sync();

        bf16x2_t s0[BLOCK_Q], s1[BLOCK_Q];
#pragma unroll
        for (uint32_t i = 0; i < BLOCK_Q; ++i) {
          s0[i] = s1[i] = __floats2bfloat162_rn(0.0f, 0.0f);
        }
        // Chunk 0 (heads 0..15): no upfront wait_ld so Row 0 F2FP overlaps with Rows 1..3 LDTM
        {
          float x[BLOCK_Q][16];
#pragma unroll
          for (uint32_t i = 0; i < BLOCK_Q; ++i) {
            tcgen05::ld_32x32b<16>(taddr_b + i * kNumHeads, x[i]);
          }
#pragma unroll
          for (uint32_t h = 0; h < 16; h += 4) {
#pragma unroll
            for (uint32_t i = 0; i < BLOCK_Q; ++i) {
              const auto a0 = ptx::cvt_relu_bf16x2_f32(make_float2(x[i][h + 0], x[i][h + 1]));
              const auto a1 = ptx::cvt_relu_bf16x2_f32(make_float2(x[i][h + 2], x[i][h + 3]));
              s0[i] = __hfma2(a0, w[i][h / 2 + 0], s0[i]);
              s1[i] = __hfma2(a1, w[i][h / 2 + 1], s1[i]);
            }
          }
        }
        // Chunk 1 (heads 16..31): fill the ~20-cycle LDTM latency before wait_ld + empty_tmem arrive with Row 0's
        // F2FP + HFMA2 (zero delay to mma_warp, eliminates the dead NOP short_sb stall).
        {
          float x[BLOCK_Q][16];
#pragma unroll
          for (uint32_t i = 0; i < BLOCK_Q; ++i) {
            tcgen05::ld_32x32b<16>(taddr_b + i * kNumHeads + 16, x[i]);
          }
#pragma unroll
          for (uint32_t h = 0; h < 16; h += 4) {
            const auto a0 = ptx::cvt_relu_bf16x2_f32(make_float2(x[0][h + 0], x[0][h + 1]));
            const auto a1 = ptx::cvt_relu_bf16x2_f32(make_float2(x[0][h + 2], x[0][h + 3]));
            s0[0] = __hfma2(a0, w[0][8 + h / 2 + 0], s0[0]);
            s1[0] = __hfma2(a1, w[0][8 + h / 2 + 1], s1[0]);
          }
          tcgen05::wait_ld();
          tcgen05::fence_before_thread_sync();
          if (leader) ptx::mbar_arrive(empty_tmem_bar);
#pragma unroll
          for (uint32_t h = 0; h < 16; h += 4) {
#pragma unroll
            for (uint32_t i = 1; i < BLOCK_Q; ++i) {
              const auto a0 = ptx::cvt_relu_bf16x2_f32(make_float2(x[i][h + 0], x[i][h + 1]));
              const auto a1 = ptx::cvt_relu_bf16x2_f32(make_float2(x[i][h + 2], x[i][h + 3]));
              s0[i] = __hfma2(a0, w[i][8 + h / 2 + 0], s0[i]);
              s1[i] = __hfma2(a1, w[i][8 + h / 2 + 1], s1[i]);
            }
          }
        }
        bf16x2_t total[BLOCK_Q];
        uint32_t bits[BLOCK_Q];
#pragma unroll
        for (uint32_t i = 0; i < BLOCK_Q; ++i) {
          const auto sum = __hadd2_rn(s0[i], s1[i]);
          total[i] = __hadd2_rn(__low2bfloat162(sum), __high2bfloat162(sum));
          bits[i] = *reinterpret_cast<const uint32_t*>(&total[i]);
        }

        if constexpr (kKind == Kind::SAMPLE) {
          const uint32_t idx = t * kTileKeys + tile_pos;
          const uint32_t key = sample_key(plan, idx);
#pragma unroll
          for (uint32_t i = 0; i < BLOCK_Q; ++i) {
            smem.samp[i][idx] = static_cast<uint16_t>(bits[i]);
            if (key - start[i] < len[i] && key < plan.sample_limit && ((bits[i] >> 16) & 0x7FFFu) <= 0x7F80u) {
              atomicAdd(&smem.hist[0][i][Base::bf16_code(bits[i] >> 16) >> 8], 1u);
            }
          }
        } else if constexpr (kEm == Emit::KEYORDER) {
          const uint32_t kv_key = plan.kv_base + (t << 7) + tile_pos;
#pragma unroll
          for (uint32_t i = 0; i < BLOCK_Q; ++i) {
            const uint32_t slot = kv_key - start[i];
            ptx::st_global_u16_if(slot < len[i], params.cand_scores + (row0 * kCap + slot) + i * kCap, bits[i]);
          }
        } else {
          const uint32_t p01 = __byte_perm(bits[0], bits[1], 0x5410);
          const uint32_t p23 = __byte_perm(bits[2], bits[3], 0x5410);
          uint32_t m01 = ptx::set_ge_bf16x2(p01, thr_pair[0]);
          uint32_t m23 = ptx::set_ge_bf16x2(p23, thr_pair[1]);
          if constexpr (kKind == Kind::BOUND) {
            const uint32_t kv_key = plan.kv_base + (t << 7) + tile_pos;
            const uint32_t b01 =
                (kv_key - start[0] < len[0] ? 0x0000FFFFu : 0u) | (kv_key - start[1] < len[1] ? 0xFFFF0000u : 0u);
            const uint32_t b23 =
                (kv_key - start[2] < len[2] ? 0x0000FFFFu : 0u) | (kv_key - start[3] < len[3] ? 0xFFFF0000u : 0u);
            m01 &= b01;
            m23 &= b23;
          }
          if (__any_sync(warp::kFullMask, ((m01 & buf_m01) | (m23 & buf_m23)) != 0)) {
            flush_buf(emit_t);
          }
          // 6 branchless LOP3 instructions update all 4 scores, 4 tile indices, and 4 valid masks
          buf_sc01 = (buf_sc01 & ~m01) | (p01 & m01);
          buf_sc23 = (buf_sc23 & ~m23) | (p23 & m23);
          buf_t01 = (buf_t01 & ~m01) | (t_x2 & m01);
          buf_t23 = (buf_t23 & ~m23) | (t_x2 & m23);
          buf_m01 |= m01;
          buf_m23 |= m23;
        }
      };

      const auto tile = [&](uint32_t t, uint32_t t_x2, auto kind_t, auto emit_t) {
        tile_p(t, t_x2, kind_t, emit_t, std::integral_constant<int, -1>{});
      };

      if (!plan.dense) {
#pragma unroll 1
        for (uint32_t t = wg; t < plan.num_samples; t += kNumTmemStages) {
          tile(t, 0u, std::integral_constant<Kind, Kind::SAMPLE>{}, std::integral_constant<Emit, Emit::NONE>{});
        }
        ptx::bar_sync(1, kMathThreads);
        select(params, smem, plan, block_idx, warp_id, lane_id);
        const uint32_t t0 = __float_as_uint(smem.thr[0]) >> 16;
        const uint32_t t1 = __float_as_uint(smem.thr[1]) >> 16;
        const uint32_t t2 = __float_as_uint(smem.thr[2]) >> 16;
        const uint32_t t3 = __float_as_uint(smem.thr[3]) >> 16;
        thr_pair[0] = t0 | (t1 << 16);
        thr_pair[1] = t2 | (t3 << 16);
      }

      uint32_t lo = plan.num_tiles, hi = plan.num_tiles;
      bool nonempty = true;
      uint32_t row_lo = 0, row_hi = 0xffffffffu;
#pragma unroll
      for (uint32_t i = 0; i < BLOCK_Q; ++i) {
        nonempty = nonempty && len[i] > 0;
        row_lo = max(row_lo, start[i]);
        row_hi = min(row_hi, start[i] + len[i]);
      }
      const uint32_t clamped_lo = max(row_lo, plan.kv_base);
      if (nonempty && row_hi > clamped_lo) {
        lo = min(div_ceil(clamped_lo - plan.kv_base, kTileKeys), plan.num_tiles);
        hi = max(min((row_hi - plan.kv_base) / kTileKeys, plan.num_tiles), lo);
      }

      const auto main_tiles = [&](auto emit_t) {
        uint32_t t = wg;
        uint32_t t_x2 = wg * 0x00010001u;
#pragma unroll 1
        for (; t < lo; t += kNumTmemStages, t_x2 += kNumTmemStages * 0x00010001u) {
          tile(t, t_x2, std::integral_constant<Kind, Kind::BOUND>{}, emit_t);
        }
        {
          using In = std::integral_constant<Kind, Kind::INTERIOR>;
          if (t < hi && tmem_phase != 0) {
            tile(t, t_x2, In{}, emit_t);
            t += kNumTmemStages;
            t_x2 += kNumTmemStages * 0x00010001u;
          }
#pragma unroll 1
          for (; t + kNumTmemStages < hi; t += 2 * kNumTmemStages, t_x2 += 2 * kNumTmemStages * 0x00010001u) {
            tile_p(t, t_x2, In{}, emit_t, std::integral_constant<int, 0>{});
            tile_p(
                t + kNumTmemStages,
                t_x2 + kNumTmemStages * 0x00010001u,
                In{},
                emit_t,
                std::integral_constant<int, 1>{});
          }
          if (t < hi) {
            tile(t, t_x2, In{}, emit_t);
            t += kNumTmemStages;
            t_x2 += kNumTmemStages * 0x00010001u;
          }
        }
#pragma unroll 1
        for (; t < plan.num_tiles; t += kNumTmemStages, t_x2 += kNumTmemStages * 0x00010001u) {
          tile(t, t_x2, std::integral_constant<Kind, Kind::BOUND>{}, emit_t);
        }
        if constexpr (decltype(emit_t)::value != Emit::KEYORDER) {
          if (__any_sync(warp::kFullMask, (buf_m01 | buf_m23) != 0)) {
            flush_buf(emit_t);
          }
        }
      };

      const Emit emit = block_emit(plan);
      if (emit == Emit::KEYORDER) {
        main_tiles(std::integral_constant<Emit, Emit::KEYORDER>{});
      } else if (emit == Emit::PACKED) {
        main_tiles(std::integral_constant<Emit, Emit::PACKED>{});
      } else {
        main_tiles(std::integral_constant<Emit, Emit::WIDE>{});
      }

      if (lane_id == 0) {
#pragma unroll
        for (uint32_t i = 0; i < BLOCK_Q; ++i) {
          smem.bank_cnt[par][i][bank] = cnt[i];
        }
      }
      ptx::bar_sync(1, kMathThreads);
      if (warp_id == 0 && lane_id < BLOCK_Q) {
        const uint32_t row = row0 + lane_id;
        uint32_t b[kBanks];
        uint32_t total = 0, fullest = 0;
#pragma unroll
        for (uint32_t j = 0; j < kBanks; ++j) {
          b[j] = smem.bank_cnt[par][lane_id][j];
          total += b[j];
          fullest = max(fullest, b[j]);
        }
        const uint32_t row_len = Base::pick(plan.len, lane_id);
        const uint32_t c = emit == Emit::KEYORDER ? row_len : total;
        const bool overflow = c > kCap || (emit != Emit::KEYORDER && fullest > kBankCap);
        if (row < params.num_rows) {
          params.cand_layout[row] = emit == Emit::KEYORDER ? 0 : emit == Emit::PACKED ? 1 : 2;
          if (emit != Emit::KEYORDER) {
            int32_t* const meta = params.cand_meta + static_cast<int64_t>(row) * kMetaStride;
#pragma unroll
            for (uint32_t j = 0; j < 8; ++j) {
              meta[j] = static_cast<int32_t>(min(b[j], kBankCap));
            }
            meta[8] = 0;
            meta[9] = static_cast<int32_t>(kBankCap);
            meta[10] = static_cast<int32_t>(kBanks);
#pragma unroll
            for (uint32_t j = 8; j < kBanks; ++j) {
              meta[3 + j] = static_cast<int32_t>(min(b[j], kBankCap));
            }
          }
          params.cand_count[row] = static_cast<int32_t>(c);
          params.cand_overflow[row] = overflow ? 1 : 0;
          if (params.fallback_rows != nullptr && (overflow || c < min(params.topk, row_len))) {
            const uint32_t slot = atomicAdd(&params.fallback_state[0], 1u);
            params.fallback_rows[slot] = static_cast<int32_t>(row);
          }
          if (plan.dense) {
            params.row_thresholds[row] = -INFINITY;
            params.row_samples[row] = 0;
          }
        }
      }
    }
  }
};

template <typename Impl>
__global__ void __launch_bounds__(Impl::kNumThreads, 1)
    fp4_indexer_kernel(const __grid_constant__ Fp4IndexerParams params) {
  extern __shared__ __align__(1024) uint8_t smem_buffer[];
  Impl::run(params, *reinterpret_cast<typename Impl::Smem*>(smem_buffer));
}

}  // namespace device::fp4_indexer

template <uint32_t kNumHeads>
struct Fp4IndexerKernel {
  using Impl = device::fp4_indexer::Fp4IndexerImpl<kNumHeads, false>;
  using SplitImpl = device::fp4_indexer::Fp4IndexerImpl<kNumHeads, true>;
  // Wave-aware dispatch thresholds (SM-count-agnostic via runtime max_ctas):
  // - SplitImpl (1 block/SM across both groups, 8-bank) always pays off on 1-vs-2 / 3-vs-4 waves (25-50% saving),
  //   and up to 7-vs-8 waves once eff_kv > kMediumKv amortizes duplicated sample tiles and unstaged 8-bank top-k.
  // - For 32 heads, Fp4IndexerH32Impl (1 block/SM, 12-bank staged for topk <= 512) dominates wide contexts
  //   (eff_kv > kPackedMaxLen) and medium odd-wave launches (unsplit_waves in 4..12, topk <= 512).
  static constexpr uint32_t kMaxShortSplitWaves = 4;
  static constexpr uint32_t kMaxSplitUnsplitWaves = 8;
  static constexpr uint32_t kMaxH32OddWaves = 12;
  static constexpr uint32_t kMediumKv = 24576;

  static void
  run(tvm::ffi::TensorView q_fp4,
      tvm::ffi::TensorView q_sf,
      tvm::ffi::TensorView kv_fp4,
      tvm::ffi::TensorView kv_sf,
      tvm::ffi::TensorView weights,
      tvm::ffi::TensorView ks,
      tvm::ffi::TensorView ke,
      tvm::ffi::TensorView cand_scores,
      tvm::ffi::TensorView cand_indices,
      tvm::ffi::TensorView cand_count,
      tvm::ffi::TensorView cand_overflow,
      tvm::ffi::TensorView cand_layout,
      tvm::ffi::TensorView cand_meta,
      tvm::ffi::TensorView row_thresholds,
      tvm::ffi::TensorView row_samples,
      tvm::ffi::TensorView sched,
      const tvm::ffi::Optional<tvm::ffi::TensorView> fallback_rows,
      const tvm::ffi::Optional<tvm::ffi::TensorView> fallback_state,
      int64_t topk,
      int64_t num_ctas,
      int64_t max_len) {
    using namespace host;
    auto R = SymbolicSize{"rows"};
    auto N = SymbolicSize{"keys"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({R, kNumHeads, Impl::kKeyBytes})  //
        .with_dtype<int8_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(q_fp4);
    TensorMatcher({R, kNumHeads})  //
        .with_dtype<int32_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(q_sf);
    TensorMatcher({N, Impl::kKeyBytes})  //
        .with_dtype<int8_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(kv_fp4);
    TensorMatcher({N})  //
        .with_dtype<int32_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(kv_sf);
    TensorMatcher({R, kNumHeads})  //
        .with_dtype<bf16_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(weights);
    TensorMatcher({R})  //
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(ks)
        .verify(ke)
        .verify(cand_count)
        .verify(cand_overflow)
        .verify(cand_layout)
        .verify(row_samples);
    TensorMatcher({R})  //
        .with_dtype<fp32_t>()
        .with_device(device_)
        .verify(row_thresholds);
    TensorMatcher({R, Impl::kMetaStride})  //
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(cand_meta);
    TensorMatcher({R, Impl::kCap})  //
        .with_dtype<bf16_t>()
        .with_device(device_)
        .verify(cand_scores);
    TensorMatcher({R, Impl::kCap})  //
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(cand_indices);
    TensorMatcher({1})  //
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(sched);
    CHECK_HOST(fallback_rows.has_value() == fallback_state.has_value())
        << "fallback_rows and fallback_state must be provided together";
    if (fallback_rows.has_value()) {
      TensorMatcher({-1})  // fallback_rows
          .with_dtype<int32_t>()
          .with_device(device_)
          .verify(fallback_rows.value());
      TensorMatcher({4})  // fallback_state
          .with_dtype<int32_t>()
          .with_device(device_)
          .verify(fallback_state.value());
      CHECK_HOST(fallback_rows.value().size(0) >= R.unwrap()) << "fallback_rows too small";
    }
    const auto num_rows = static_cast<uint32_t>(R.unwrap());
    const auto num_kv = static_cast<uint32_t>(N.unwrap());
    const DLDevice device = device_.unwrap();
    CHECK_HOST(num_rows > 0 && num_kv > 0 && topk > 0);
    CHECK_HOST(max_len >= 0) << "max_len must be >= 0, got " << max_len;
    CHECK_HOST(num_rows <= 262144) << "num_rows must be <= 262144, got " << num_rows;
    CHECK_HOST(div_ceil(num_kv, Impl::kTileKeys) <= 65530) << "num_kv must be <= 8387840, got " << num_kv;
    const uint32_t num_blocks = div_ceil(num_rows, Impl::BLOCK_Q);

    Fp4IndexerParams params{};
    params.tmap_q = tma::make_map(
        q_fp4.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        {Impl::kKeyBytes, num_rows * kNumHeads},
        {Impl::kKeyBytes},
        {Impl::kKeyBytes, Impl::UMMA_N},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_64B});
    params.tmap_weights = tma::make_map(
        weights.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        {kNumHeads, num_rows},
        {kNumHeads * 2ull},
        {kNumHeads, Impl::BLOCK_Q});
    params.tmap_kv = tma::make_map(
        kv_fp4.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        {Impl::kKeyBytes, num_kv},
        {Impl::kKeyBytes},
        {Impl::kKeyBytes, Impl::kTileKeys},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_64B});
    for (uint32_t m = 0; m < Impl::kNumSampleStrides; ++m) {
      const uint64_t stride = Impl::sample_stride(m);
      params.tmap_kv_strided[m] = tma::make_map(
          kv_fp4.data_ptr(),
          CU_TENSOR_MAP_DATA_TYPE_UINT8,
          {Impl::kKeyBytes, stride, std::max<uint64_t>(num_kv / stride, 1)},
          {Impl::kKeyBytes, stride * Impl::kKeyBytes},
          {Impl::kKeyBytes, 1, Impl::kTileKeys},
          {.swizzle = CU_TENSOR_MAP_SWIZZLE_64B});
      params.sample_limit[m] = static_cast<uint32_t>(num_kv / stride * stride);
    }
    params.q_sf = static_cast<const int32_t*>(q_sf.data_ptr());
    params.kv_sf = static_cast<const int32_t*>(kv_sf.data_ptr());
    params.ks = static_cast<const int32_t*>(ks.data_ptr());
    params.ke = static_cast<const int32_t*>(ke.data_ptr());
    params.cand_count = static_cast<int32_t*>(cand_count.data_ptr());
    params.cand_overflow = static_cast<int32_t*>(cand_overflow.data_ptr());
    params.cand_scores = static_cast<uint16_t*>(cand_scores.data_ptr());
    params.cand_indices = static_cast<int32_t*>(cand_indices.data_ptr());
    params.cand_layout = static_cast<int32_t*>(cand_layout.data_ptr());
    params.cand_meta = static_cast<int32_t*>(cand_meta.data_ptr());
    params.row_thresholds = static_cast<float*>(row_thresholds.data_ptr());
    params.row_samples = static_cast<int32_t*>(row_samples.data_ptr());
    params.fallback_rows =
        fallback_rows.has_value() ? static_cast<int32_t*>(fallback_rows.value().data_ptr()) : nullptr;
    params.fallback_state =
        fallback_state.has_value() ? static_cast<uint32_t*>(fallback_state.value().data_ptr()) : nullptr;
    params.num_rows = num_rows;
    params.num_kv = num_kv;
    params.topk = static_cast<uint32_t>(topk);
    params.sched = static_cast<uint32_t*>(sched.data_ptr());
    params.zero = 0;

    const uint32_t max_ctas = num_ctas > 0 ? static_cast<uint32_t>(num_ctas) : runtime::get_sm_count(device.device_id);
    const uint32_t eff_kv = max_len > 0 ? static_cast<uint32_t>(std::min<int64_t>(max_len, num_kv)) : num_kv;
    const uint32_t split_waves = div_ceil(num_blocks, max_ctas);
    const uint32_t unsplit_waves = Impl::kNumGroups * div_ceil(num_blocks, max_ctas * Impl::kNumGroups);
    const bool odd_wave = split_waves < unsplit_waves;

    if constexpr (kNumHeads == 32) {
      const bool use_h32 = eff_kv > Impl::kPackedMaxLen || (odd_wave && topk <= 512 && eff_kv > kMediumKv &&
                                                            unsplit_waves > 2 && unsplit_waves <= kMaxH32OddWaves);
      if (use_h32) {
        using H32 = device::fp4_indexer::Fp4IndexerH32Impl;
        params.tmap_kv_sf = tma::make_map(
            kv_sf.data_ptr(),
            CU_TENSOR_MAP_DATA_TYPE_UINT32,
            {num_kv, 1},
            {div_ceil(num_kv * 4ull, 16ull) * 16ull},
            {H32::kTileKeys, 1});
        constexpr auto kernel = device::fp4_indexer::fp4_indexer_kernel<H32>;
        runtime::set_max_dynamic_smem_per_device<kernel>(device, H32::kSmemBytes);
        const uint32_t grid = std::min(max_ctas, num_blocks);
        LaunchKernel(grid, H32::kNumThreads, device, H32::kSmemBytes)(kernel, params);
        return;
      }
    }
    constexpr auto kernel = device::fp4_indexer::fp4_indexer_kernel<Impl>;
    constexpr auto split = device::fp4_indexer::fp4_indexer_kernel<SplitImpl>;
    runtime::set_max_dynamic_smem_per_device<kernel>(device, Impl::kSmemBytes);
    runtime::set_max_dynamic_smem_per_device<split>(device, SplitImpl::kSmemBytes);
    const bool use_split = odd_wave && (unsplit_waves <= kMaxShortSplitWaves ||
                                        (eff_kv > kMediumKv && unsplit_waves <= kMaxSplitUnsplitWaves));
    if (use_split) {
      LaunchKernel(std::min(max_ctas, num_blocks), SplitImpl::kNumThreads, device, SplitImpl::kSmemBytes)(
          split, params);
    } else {
      const uint32_t grid = std::min(max_ctas, div_ceil(num_blocks, Impl::kNumGroups));
      LaunchKernel(grid, Impl::kNumThreads, device, Impl::kSmemBytes)(kernel, params);
    }
  }
};

}  // namespace sglang
