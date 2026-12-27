// GLM LoopLM sparse MLA decode at 64 query heads per rank (DP attention) over an fp8 KV cache, on the SM10x
// tensor cores. A later cycle reads two banks -- bank A, the slot's Top-K over the prefix layer's cache, and
// bank B, the current layer's sliding window -- and this kernel runs both in one launch under one softmax. A
// single-bank call (bank A only) runs the same kernel.
//
// Numerics follow trtllm-gen's fp8 sparse MLA kernels: Q, K, V and P in e4m3, fp32 accumulation
// (tcgen05.mma kind::f8f6f4), bf16 output.
//
// =====================================================================================================
// Work distribution: clusters, CTAs, warps
// =====================================================================================================
//
// Grid (kSplits, 1, rows), cluster (kSplits, 1, 1): one cluster per query row, one CTA per cluster rank.
//
// A row's keys are cut into kSplits balanced shares of whole 4-key groups, one per rank. Rank r takes slots
// [4 floor(r (K / 4) / kSplits), 4 floor((r + 1) (K / 4) / kSplits)) of each bank's K slots, and walks them as
// one key list:
//
//     bank A slots (Top-K)   | rank 0 | rank 1 | ... | rank S-1 |
//     bank B slots (window)  |r0|r1| ... |rS-1|
//
//     rank r's key list      [ its bank A share | its bank B share | -1 up to a whole tile ]
//
// Each CTA runs a flash decode over its list for all 64 heads and keeps an unnormalized partial: O [64 x 512]
// and, per head, the running max and sum. The cluster then merges the partials. Rank r owns the 8-dim groups
// [r 64 / kSplits, (r + 1) 64 / kSplits) of the 512 output dims and combines every rank's partial over them:
//
//     rank 0 partial O  [ dims of rank 0 | dims of rank 1 | ... ]
//     rank 1 partial O  [ dims of rank 0 | dims of rank 1 | ... ]      rank r reads column block r of every
//     ...                      |                |                      rank's partial, weights it by that
//                              v                v                      rank's max and sum, and writes it
//     output row        [ rank 0 writes  | rank 1 writes  | ... ]
//
// The partials go through an L2 workspace from 8 ranks on, and are read straight from the peers' shared memory
// up to 6 ranks; each measured faster on B300 in its range.
//
// A CTA has 288 threads in three roles:
//
//     warps 0-3   softmax   thread i owns TMEM lane i: head i % 64 and half i / 64 of each tile's keys. Masks and
//                           exponentiates S into P (e4m3), keeps the head's max and sum, rescales O, then drains O
//                           columns 0-127 into the partial.
//     warp  4     MMA       loads Q by TMA, then issues S = Q K^T and O += P V (tcgen05.mma.ws, M = 64 heads)
//                           in the order their operands become ready. One elected lane polls and issues.
//     warps 5-8   loaders   per tile, each warp loads its slice of keys directly into swizzled shared memory with
//                           warp-uniform 32-lane coalesced cp.async.cg (512 B latent per key in one instruction,
//                           plus 8-key RoPE passes), avoiding TMA gather4 issue serialization. After the last
//                           tile they drain O columns 128-255.
//     all warps   merge     after a cluster barrier, every thread merges this rank's output dims.
//
// Setup: thread 0 starts two bulk copies of the CTA's key list (its share of each bank) into shared memory at
// entry, then initializes the mbarriers; the MMA warp allocates TMEM. Neither waits on the loaders.
//
// =====================================================================================================
// Pipeline: tile t uses stage t % kStages of the KV, S and P rings (drawn for 64-key tiles in 4 stages)
// =====================================================================================================
//
//     loaders --kv_full--> MMA: S = Q K^T --s_full--> softmax: mask, max, P = exp2(S scale - max)
//        ^                                               |  s_empty: S read, its TMEM stage is free
//        |                 MMA: O += P V <--p_full-------+
//        |                       |
//        +------kv_empty---------+--pv_done--> softmax of tile t + 1 (may rescale O, reuses the P stage)
//                                +--o_done---> epilogue, after the last tile
//
// Four warp-uniform cp.async.cg loader warps (one per SM subpartition) stream coalesced 512 B latent and 64 B RoPE
// rows directly into swizzled shared memory, keeping stages ahead of the MMA warp.
//
// The tile is a template parameter: kTileKeys keys (64 or 128), kStages tiles in flight.
//
// =====================================================================================================
// Tensor memory: 512 columns x 128 lanes
// =====================================================================================================
//
// An M = 64 .ws accumulator of width N puts columns [0, N/2) in lanes 0-63 and [N/2, N) in lanes 64-127, N/2
// columns wide, so lanes h and 64 + h both belong to head h:
//
//     columns   0-127   O dims   0-255   lanes 0-63: dims   0-127 | lanes 64-127: dims 128-255
//     columns 128-255   O dims 256-511   lanes 0-63: dims 256-383 | lanes 64-127: dims 384-511
//     columns 256-383   S, 32 per stage  lanes 0-63: keys   0-31  | lanes 64-127: keys  32-63
//
// Softmax thread i and its partner i ^ 64 hold the two halves of head i % 64: they agree on the max and add
// their sums through shared memory.
//
// =====================================================================================================
// Shared memory (sizes for 64-key tiles)
// =====================================================================================================
//
//     KV tile (36 KB)   4 blocks [64 keys x 128 B], 128 B swizzle   latent dims 0-511
//                       1 block  [64 keys x  64 B],  64 B swizzle   RoPE dims 512-575
//                       Written by cp.async.cg, read K-major as K by Q K^T and, the latent blocks, MN-major as V by
//                       P V. After the last tile the ring holds the bf16 partial O for the merge.
//     Q (36 KB)         the same layout with the 64 heads as rows.
//     P (4 KB / stage)  [64 heads x 64 keys] e4m3, 64 B swizzle.
//
// 128-key tiles in 3 stages need 285 KB: SM107's oversized shared memory, operands past 256 KiB included.
//
// =====================================================================================================
// TODO(yz-wqf): optimizations not tried yet
// =====================================================================================================
//
//   - Keep P in TMEM for P V, as trtllm-gen does (tcgen05.mma with A from TMEM), instead of storing it to shared
//     memory.
//   - Read the window bank once per request: a request's MTP rows share 125 of their 128 window keys.
//   - Shorten the epilogue: the partial's bulk store waits ~1.5 us for completion before the cluster barrier,
//     and the merge takes ~2 us at 8 rows.
//   - Split more than 32 rows over fewer ranks, or a persistent schedule, before handing them to trtllm-gen.
//   - A cheaper rescale. Threshold 0 costs 0.6-1.1 us per call over a lazy one, but on real inputs the median
//     relative L2 against fp32 attention with the same e4m3 query is 1.26% at 0, 1.38% at 2 and 2.09% at 8
//     (trtllm-gen 1.18%), and E2E TPOT did not separate 0 from 2. Investigate later.
//   - The dual bank stays above trtllm-gen at threshold 0 (1.52% vs 1.23% on real verify rows); the cluster merge of
//     bf16 partials is the first suspect.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>
#include <sgl_kernel/ptx/tcgen05.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <cuda_fp8.h>

namespace sglang {

namespace device::glm_loop_fp8_h64 {

using tcgen05 = ptx::TCGen05<1>;

// ---- shapes ---------------------------------------------------------------------------------------------------
inline constexpr int kHeads = 64;
inline constexpr int kKeyDim = 576;                    // latent 512 + RoPE 64, one e4m3 byte each
inline constexpr int kValueDim = 512;                  // V is the latent part of K
inline constexpr int kLatentBlocks = kValueDim / 128;  // 128 B swizzle blocks per key row

template <int kSplits>
inline constexpr int kMaxSlotsForSplits = kSplits == 1 ? 2304 : (kSplits == 2 ? 1152 : (kSplits == 3 ? 768 : 640));

// ---- shared-memory blocks -------------------------------------------------------------------------------------
inline constexpr int kQBlockBytes = kHeads * 128;  // one [64 heads x 128 B] block
inline constexpr int kQBytes = kLatentBlocks * kQBlockBytes + kHeads * 64;
inline constexpr int kPBlockBytes = kHeads * 64;  // one [64 heads x 64 keys] block of P

// ---- warp roles -----------------------------------------------------------------------------------------------
inline constexpr int kSoftmaxThreads = 128;  // warps 0-3
inline constexpr int kMmaWarp = 4;
inline constexpr int kFirstLoaderWarp = 5;
inline constexpr int kLoaderWarps = 4;
inline constexpr int kThreads = (kFirstLoaderWarp + kLoaderWarps) * 32;
inline constexpr uint32_t kSoftmaxBarrier = 1;  // named barrier of the softmax warps
inline constexpr uint32_t kDrainBarrier = 2;    // named barrier of the softmax and loader warps: O drained
inline constexpr int kDrainThreads = 256;

// ---- tensor memory --------------------------------------------------------------------------------------------
inline constexpr uint32_t kTmemO = 0;    // columns 0-255
inline constexpr uint32_t kTmemS = 256;  // columns 256-383, 32 per stage
inline constexpr uint32_t kTmemColumns = 512;

// ---- softmax --------------------------------------------------------------------------------------------------
inline constexpr float kNegInf = -__builtin_huge_valf();
// A head keeps its reference max until a tile's max exceeds it by more than this (log2 units). At 0, O is rescaled
// whenever the max rises and the largest P is 448, the closest to trtllm-gen's accuracy (see the TODO for 2 and 8).
inline constexpr float kRescaleThreshold = 0.f;
// P = exp2(s - ref + kPExponentBias) <= 448, e4m3's largest value, keeps small probabilities above e4m3's subnormal
// range, as trtllm-gen does; the bias scales O and the sum alike, so it cancels.
inline constexpr float kPExponentBias = 8.80735492f - kRescaleThreshold;  // log2(448) - threshold

struct Params {
  const uint8_t* __restrict__ q;  // [rows, 64, 576] e4m3, head stride 576
  int64_t q_row_stride;
  const uint8_t* __restrict__ kv_a_ptr;  // [slots_a, 576] e4m3, 16 B aligned
  int64_t kv_a_row_stride;
  int64_t kv_a_num_slots;
  const uint8_t* __restrict__ kv_b_ptr;  // [slots_b, 576] e4m3 (aliases kv_a_ptr without bank B)
  int64_t kv_b_row_stride;
  int64_t kv_b_num_slots;
  const int32_t* __restrict__ bank_a_slots;  // [rows, bank_a_count], -1 masked
  int64_t bank_a_row_stride;
  int32_t bank_a_count;
  const int32_t* __restrict__ bank_b_slots;  // [rows, bank_b_count], -1 masked
  int64_t bank_b_row_stride;
  int32_t bank_b_count;                    // 0 without bank B
  const uint8_t* __restrict__ valid_rows;  // nullptr, or 0 for a row whose output is zero
  bf16_t* __restrict__ out;                // [rows, 64, 512], head stride 512
  int64_t out_row_stride;
  bf16_t* __restrict__ partial_o;        // [rows, kSplits, 64, 512] unnormalized O (the L2 merge)
  float2* __restrict__ partial_max_sum;  // [rows, kSplits, 64] (max in log2 units, sum)
  float scale_log2;                      // sm_scale * log2(e)
};

struct TensorMaps {
  CUtensorMap q_latent, q_rope;  // [rows, 64, 576] u8, boxes 128 B / 64 B x 64 heads x 1 row
};

/// The sizes that follow from the tile: `kTileKeys` keys per tile (64 or 128), in rings of `kStages` stages.
template <int kTileKeys, int kStages, int kMaxSlots>
struct Tile {
  static_assert(kTileKeys == 64 || kTileKeys == 128);
  static_assert(kStages >= 2, "softmax stores P before waiting for the previous tile's P V");
  static constexpr int kKvBlockBytes = kTileKeys * 128;  // one [keys x 128 B] block
  static constexpr int kKvTileBytes = kLatentBlocks * kKvBlockBytes + kTileKeys * 64;
  static constexpr int kPStageBytes = (kTileKeys / 64) * kPBlockBytes;
  static constexpr int kKeysPerWarp = kTileKeys / kLoaderWarps;  // keys each loader warp streams per tile
  static constexpr int kGroupsPerWarp = kKeysPerWarp / 4;        // 4-key validity nibbles per loader warp
  static_assert(kKvTileBytes % 1024 == 0 && kQBytes % 1024 == 0 && kPStageBytes % 1024 == 0, "swizzle atoms align");
  static_assert(kKeysPerWarp <= 32 && kKeysPerWarp % 8 == 0, "loader warp owns 8..32 keys in 8-key RoPE steps");
  static_assert(kMaxSlots % kTileKeys == 0);
  static_assert(kTmemS + (kTileKeys / 2) * kStages <= kTmemColumns);
};

template <int kTileKeys, int kStages, int kMaxSlots>
struct alignas(1024) SharedStorage {
  static constexpr int kKvTileBytes = Tile<kTileKeys, kStages, kMaxSlots>::kKvTileBytes;
  static constexpr int kPStageBytes = Tile<kTileKeys, kStages, kMaxSlots>::kPStageBytes;
  uint8_t kv[kStages][kKvTileBytes];
  uint8_t q[kQBytes];
  uint8_t p[kStages][kPStageBytes];
  uint8_t key_valid[kStages][kTileKeys / 4];  // bit k of byte g: key 4 g + k of the tile has a slot
  int32_t key_slots[kMaxSlots];               // this CTA's key list: bank A's share, bank B's share, then -1
  float merge_weight[16][kHeads];             // weight of rank r's partial of each head, normalization included
  float2 staged_max_sum[kHeads];              // this CTA's (max, sum) per head, for the shared-memory merge
  float half_exchange[2][kSoftmaxThreads];    // a head's two softmax threads swap their max, then their sum
  uint64_t q_full;
  uint64_t kv_full[kStages], kv_empty[kStages], s_full[kStages], s_empty[kStages], p_full[kStages];
  uint64_t pv_done;
  uint64_t o_done;      // the last P V is in O (one phase per launch)
  uint64_t slots_full;  // the key list is in key_slots (one phase per launch)
  uint32_t tmem_base;
};

namespace ptx {

/// A bulk copy of `bytes` (a multiple of 16, 16 B aligned) from global into this CTA's shared memory.
SGL_DEVICE void bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                   device::ptx::to_shared(dst)),
               "l"(src),
               "r"(bytes),
               "r"(device::ptx::to_shared(bar))
               : "memory");
}

/// Async 16 B copy from global to shared memory bypassing L1 (L2-cached); when `valid` is false, zero-fills 16 B
/// without reading global memory.
SGL_DEVICE void cp_async_cg_16b(void* dst_smem, const void* src_gmem, bool valid) {
  const uint32_t smem_addr = device::ptx::to_shared(dst_smem);
  const int src_size = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_addr), "l"(src_gmem), "r"(src_size)
               : "memory");
}

/// Completes this thread's prior cp.async operations on `bar` (decrementing its arrival count).
SGL_DEVICE void cp_async_mbar_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(device::ptx::to_shared(bar)) : "memory");
}

/// D [+]= A x B on tcgen05.mma.ws, e4m3 x e4m3 -> f32, A and B from shared memory.
SGL_DEVICE void mma_ws_f8_ss(uint32_t taddr_d, uint64_t adesc, uint64_t bdesc, uint32_t idesc, uint32_t accumulate) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.ws.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t}" ::"r"(taddr_d),
      "l"(adesc),
      "l"(bdesc),
      "r"(idesc),
      "r"(accumulate)
      : "memory");
}

/// The same shared-memory offset in the window of cluster rank `rank`.
SGL_DEVICE uint32_t mapa_shared(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}

/// `bytes` from shared memory to global memory on the TMA unit, tracked by this thread's bulk group.
SGL_DEVICE void bulk_store(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes)
               : "memory");
}

/// Waits until this thread's committed bulk stores have been written.
SGL_DEVICE void bulk_store_commit_and_wait() {
  asm volatile("cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group 0;" ::: "memory");
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

SGL_DEVICE float4 ld_shared_cluster_v4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "r"(addr)
               : "memory");
  return v;
}

SGL_DEVICE float2 ld_shared_cluster_v2(uint32_t addr) {
  float2 v;
  asm volatile("ld.shared::cluster.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(addr) : "memory");
  return v;
}

SGL_DEVICE uint32_t cluster_ctarank() {
  uint32_t rank;
  asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  return rank;
}

SGL_DEVICE void barrier_cluster_arrive_release() {
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}

SGL_DEVICE void barrier_cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}

SGL_DEVICE void barrier_cluster_wait_acquire() {
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

SGL_DEVICE uint32_t e4m3x2_from_float2(float lo, float hi) {
  return __nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}

}  // namespace ptx

/// The parity of the `use`-th phase of an mbarrier.
SGL_DEVICE uint32_t phase_parity(int32_t use) {
  return static_cast<uint32_t>(use) & 1u;
}

/// Whether phase `parity` of `bar` has completed, without blocking.
SGL_DEVICE bool phase_done(uint64_t* bar, uint32_t parity) {
  uint32_t done;
  asm volatile(
      "{\n\t.reg .pred p;\n\tmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}"
      : "=r"(done)
      : "r"(device::ptx::to_shared(bar)), "r"(parity)
      : "memory");
  return done != 0;
}

/// Blocks until phase `parity` of `bar` has completed. The "memory" clobber keeps the shared-memory reads that
/// follow from being hoisted above the wait.
SGL_DEVICE void wait(uint64_t* bar, uint32_t parity) {
  while (true) {
    uint32_t done;
    asm volatile(
        "{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}"
        : "=r"(done)
        : "r"(device::ptx::to_shared(bar)), "r"(parity)
        : "memory");
    if (done) return;
  }
}

/// One CTA of a row's cluster: its share of the row's keys, and the work of each role on it.
template <int kSplits, int kTileKeys, int kStages, bool kUsePDL>
struct Cta {
  static constexpr int kMaxSlots = kMaxSlotsForSplits<kSplits>;
  using Shared = SharedStorage<kTileKeys, kStages, kMaxSlots>;
  static constexpr int kKvBlockBytes = Tile<kTileKeys, kStages, kMaxSlots>::kKvBlockBytes;
  static constexpr int kKeysPerWarp = Tile<kTileKeys, kStages, kMaxSlots>::kKeysPerWarp;
  static constexpr int kGroupsPerWarp = Tile<kTileKeys, kStages, kMaxSlots>::kGroupsPerWarp;
  static constexpr int kOutputGroups = kValueDim / 8;  // the merge hands out whole 8-dim groups
  // Measured on B300: reading the peers' shared memory merges faster up to 6 ranks, the L2 workspace from 8.
  static constexpr bool kMergeFromPeers = kSplits <= 6;
  static constexpr int kStagedRowElems = kValueDim + 8;  // bf16 per staged head row: 8 rows span the 32 banks
  static_assert(kHeads * kStagedRowElems * 2 <= sizeof(Shared::kv), "the staged partial O fits the ring");
  static_assert(kSplits <= 16, "merge_weight holds 16 ranks");
  static_assert(
      4 * ((2048 / 4 + kSplits - 1) / kSplits + (128 / 4 + kSplits - 1) / kSplits) <= kMaxSlots,
      "Top-K 2048 + window 128 share must fit in key_slots");

  const Params& params;
  Shared& smem;
  int32_t rank, row, num_tiles;
  int32_t bank_a_begin, bank_a_keys, bank_b_begin, bank_b_keys;  // this rank's share of each bank's slots

  /// Rank r's first slot of a bank of `count` slots, balanced in 4-key groups.
  SGL_DEVICE static int32_t share_begin(int32_t count, int32_t r) {
    return 4 * ((r * (count / 4)) / kSplits);
  }

  SGL_DEVICE Cta(const Params& p, Shared& s) : params(p), smem(s) {
    rank = kSplits == 1 ? 0 : static_cast<int32_t>(ptx::cluster_ctarank());
    row = blockIdx.z;
    bank_a_begin = share_begin(params.bank_a_count, rank);
    bank_a_keys = share_begin(params.bank_a_count, rank + 1) - bank_a_begin;
    bank_b_begin = share_begin(params.bank_b_count, rank);
    bank_b_keys = share_begin(params.bank_b_count, rank + 1) - bank_b_begin;
    num_tiles = (bank_a_keys + bank_b_keys + kTileKeys - 1) / kTileKeys;
  }

  // ---- loader warps ------------------------------------------------------------------------------------------

  static_assert(offsetof(Shared, key_slots) % 16 == 0, "bulk copies into key_slots need 16 B alignment");

  /// Thread 0, at kernel entry: the key list -- bank A's share, then bank B's -- by two bulk copies into
  /// key_slots, landing on slots_full. Under PDL the slots were written before the previous kernel started, so they
  /// are read before griddepcontrol.wait. Both shares are multiples of 4 keys (16 B), as are the slot rows.
  SGL_DEVICE void load_key_list() {
    device::ptx::mbar_init(&smem.slots_full, 1);
    device::ptx::fence_barrier_init();
    const uint32_t a_bytes = 4 * bank_a_keys, b_bytes = 4 * bank_b_keys;
    device::ptx::mbar_arrive_expect_tx(&smem.slots_full, a_bytes + b_bytes);
    if (a_bytes > 0)
      ptx::bulk_load(
          smem.key_slots,
          params.bank_a_slots + row * params.bank_a_row_stride + bank_a_begin,
          a_bytes,
          &smem.slots_full);
    if (b_bytes > 0)
      ptx::bulk_load(
          smem.key_slots + bank_a_keys,
          params.bank_b_slots + row * params.bank_b_row_stride + bank_b_begin,
          b_bytes,
          &smem.slots_full);
  }

  /// Direct global load of a single slot for tile 0 (-1 past the key list), avoiding a stall on the key list's
  /// bulk copy while later tiles read from `smem.key_slots`.
  SGL_DEVICE int32_t load_slot_direct(int32_t key) const {
    if (key < bank_a_keys) return __ldg(params.bank_a_slots + row * params.bank_a_row_stride + bank_a_begin + key);
    if (key < bank_a_keys + bank_b_keys)
      return __ldg(params.bank_b_slots + row * params.bank_b_row_stride + bank_b_begin + (key - bank_a_keys));
    return -1;
  }

  /// Slot -1 for key `i` past the key list in its last tile (i < kTileKeys covers it), before the setup barrier.
  SGL_DEVICE void fill_slot_tail(uint32_t i) {
    const int32_t key = bank_a_keys + bank_b_keys + static_cast<int32_t>(i);
    if (i < static_cast<uint32_t>(kTileKeys) && key < num_tiles * kTileKeys) smem.key_slots[key] = -1;
  }

  SGL_DEVICE void load_loop(uint32_t loader, uint32_t lane) {
    // Under PDL the previous kernel writes the current token's KV row, which bank B's window always holds and a
    // single-bank call's Top-K may; bank A of a later cycle is the prefix layer's, written before it started.
    const int32_t first_dependent_tile = params.bank_b_count > 0 ? bank_a_keys / kTileKeys : 0;
    const uint32_t k_base = loader * static_cast<uint32_t>(kKeysPerWarp);
    // All 32 lanes cooperate on one key's 512 B latent (4 blocks x 8 chunks of 16 B) per cp.async.cg instruction.
    const uint32_t b_idx = lane >> 3;     // 0..3
    const uint32_t c_in_blk = lane & 7u;  // 0..7
    const uint32_t lat_byte_off = lane * 16u;
    // Four lanes load one key's 64 B RoPE block, so a warp streams 8 keys per RoPE step.
    const uint32_t rope_k_sub = lane >> 2;  // 0..7
    const uint32_t rope_c = lane & 3u;      // 0..3

    for (int32_t tile = 0; tile < num_tiles; ++tile) {
      if (tile == first_dependent_tile) device::PDLWaitPrimary<kUsePDL>();
      const int32_t stage = tile % kStages;
      if (tile >= kStages) {
        wait(&smem.kv_empty[stage], phase_parity(tile / kStages - 1));
        // Order prior async-proxy P V reads of smem.kv[stage] before generic-proxy cp.async.cg overwrites.
        device::ptx::fence_proxy_async_shared();
      }
      if (tile == 1) wait(&smem.slots_full, 0);

      int32_t my_slot = -1;
      int32_t my_load_slot = -1;
      if (lane < static_cast<uint32_t>(kKeysPerWarp)) {
        const int32_t gk = tile * kTileKeys + static_cast<int32_t>(k_base + lane);
        my_slot = tile == 0 ? load_slot_direct(gk) : smem.key_slots[gk];
        const bool use_b = (params.bank_b_count > 0) && (gk >= bank_a_keys);
        const int64_t num_slots = use_b ? params.kv_b_num_slots : params.kv_a_num_slots;
        if (my_slot >= 0 && static_cast<int64_t>(my_slot) < num_slots) my_load_slot = my_slot;
      }
      const uint32_t valid_mask = __ballot_sync(0xffffffffu, my_slot >= 0);
      if (lane < static_cast<uint32_t>(kGroupsPerWarp)) {
        smem.key_valid[stage][loader * static_cast<uint32_t>(kGroupsPerWarp) + lane] =
            static_cast<uint8_t>((valid_mask >> (4u * lane)) & 0xfu);
      }
      // Generic-proxy release for key_valid writes; each lane's cp_async_mbar_arrive below completes its generic-proxy
      // cp.async.cg KV copies on kv_full before the MMA warp issues fence_proxy_async_shared().
      __syncwarp();
      if (lane == 0) device::ptx::mbar_arrive(&smem.kv_full[stage]);

      uint8_t* kv_tile = smem.kv[stage];
#pragma unroll
      for (uint32_t dk = 0; dk < static_cast<uint32_t>(kKeysPerWarp); ++dk) {
        const int32_t load_slot = __shfl_sync(0xffffffffu, my_load_slot, dk);
        const uint32_t lk = k_base + dk;
        const int32_t gk = tile * kTileKeys + static_cast<int32_t>(lk);
        const bool in_bounds = load_slot >= 0;
        const bool use_b = in_bounds && (params.bank_b_count > 0) && (gk >= bank_a_keys);
        const uint8_t* base_ptr = use_b ? params.kv_b_ptr : params.kv_a_ptr;
        const int64_t stride = use_b ? params.kv_b_row_stride : params.kv_a_row_stride;
        const uint8_t* src = base_ptr + static_cast<int64_t>(in_bounds ? load_slot : 0) * stride + lat_byte_off;
        uint8_t* dst = kv_tile + b_idx * kKvBlockBytes + tcgen05::sw128_off(lk, c_in_blk);
        ptx::cp_async_cg_16b(dst, src, in_bounds);
      }
#pragma unroll
      for (uint32_t dk = 0; dk < static_cast<uint32_t>(kKeysPerWarp); dk += 8) {
        const uint32_t lk = k_base + dk + rope_k_sub;
        const int32_t load_slot = __shfl_sync(0xffffffffu, my_load_slot, dk + rope_k_sub);
        const int32_t gk = tile * kTileKeys + static_cast<int32_t>(lk);
        const bool in_bounds = load_slot >= 0;
        const bool use_b = in_bounds && (params.bank_b_count > 0) && (gk >= bank_a_keys);
        const uint8_t* base_ptr = use_b ? params.kv_b_ptr : params.kv_a_ptr;
        const int64_t stride = use_b ? params.kv_b_row_stride : params.kv_a_row_stride;
        const uint8_t* src =
            base_ptr + static_cast<int64_t>(in_bounds ? load_slot : 0) * stride + kValueDim + rope_c * 16u;
        uint8_t* dst = kv_tile + kLatentBlocks * kKvBlockBytes + tcgen05::sw64_off(lk, rope_c);
        ptx::cp_async_cg_16b(dst, src, in_bounds);
      }
      ptx::cp_async_mbar_arrive(&smem.kv_full[stage]);
    }
    // With a single tile no loader waits for the key list; its copy must land before the CTA exits.
    if (num_tiles == 1) wait(&smem.slots_full, 0);
  }

  // ---- MMA warp (one elected lane runs it) -------------------------------------------------------------------

  /// Whether Q K^T of `tile` can be issued: its KV tile has landed and its S stage has been read.
  SGL_DEVICE bool qk_ready(int32_t tile) {
    const int32_t stage = tile % kStages;
    return phase_done(&smem.kv_full[stage], phase_parity(tile / kStages)) &&
           (tile < kStages || phase_done(&smem.s_empty[stage], phase_parity(tile / kStages - 1)));
  }

  /// S = Q K^T of `tile` into its TMEM stage: the four latent blocks, then the RoPE block.
  SGL_DEVICE void issue_qk(int32_t tile, uint32_t tmem) {
    const int32_t stage = tile % kStages;
    // Publish generic-proxy cp.async.cg KV writes in smem.kv[stage] to the async proxy for tcgen05.mma.ws.
    device::ptx::fence_proxy_async_shared();
    tcgen05::fence_after_thread_sync();
    const uint32_t instr_desc = tcgen05::make_instr_desc_f8<kHeads, kTileKeys>().bits;
    const uint32_t tmem_s = tmem + kTmemS + (kTileKeys / 2) * stage;
    uint32_t accumulate = 0;
#pragma unroll
    for (int block = 0; block <= kLatentBlocks; ++block) {
      const bool rope = block == kLatentBlocks;
      const auto q_desc = rope ? tcgen05::make_desc_kmajor_sw64(smem.q + kLatentBlocks * kQBlockBytes)
                               : tcgen05::make_desc_kmajor_sw128(smem.q + block * kQBlockBytes);
      const auto k_desc = rope ? tcgen05::make_desc_kmajor_sw64(smem.kv[stage] + kLatentBlocks * kKvBlockBytes)
                               : tcgen05::make_desc_kmajor_sw128(smem.kv[stage] + block * kKvBlockBytes);
      // 32 e4m3 of K per instruction: 4 per 128 B block, 2 for the 64 B RoPE block.
#pragma unroll
      for (int k = 0; k < (rope ? 2 : 4); ++k, accumulate = 1)
        ptx::mma_ws_f8_ss(
            tmem_s, q_desc.advance_bytes(32 * k).bits, k_desc.advance_bytes(32 * k).bits, instr_desc, accumulate);
    }
    tcgen05::commit(&smem.s_full[stage]);
  }

  /// O += P V of `tile`, as two N = 256 halves of the 512 V dims.
  SGL_DEVICE void issue_pv(int32_t tile, uint32_t tmem) {
    const int32_t stage = tile % kStages;
    tcgen05::fence_after_thread_sync();
    // B = V, the tile's latent blocks read MN-major: 8 keys per 1 KB swizzle atom along K, the next 128 dims one
    // block (kKvBlockBytes) along N. Bit 16 of the instruction descriptor marks B as MN-major.
    const uint32_t instr_desc = tcgen05::make_instr_desc_f8<kHeads, 256>().bits | (1u << 16);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const uint32_t tmem_o = tmem + kTmemO + 128 * half;
#pragma unroll
      for (int k = 0; k < kTileKeys / 32; ++k) {
        const auto p_desc =
            tcgen05::make_desc_kmajor_sw64(smem.p[stage] + (k / 2) * kPBlockBytes).advance_bytes(32 * (k % 2));
        auto v_desc = tcgen05::make_smem_desc(2, smem.kv[stage] + 2 * half * kKvBlockBytes + 32 / 8 * 1024 * k, 1024);
        v_desc.leading_byte_offset = kKvBlockBytes >> 4;
        ptx::mma_ws_f8_ss(tmem_o, p_desc.bits, v_desc.bits, instr_desc, tile > 0 || k > 0);
      }
    }
    tcgen05::commit(&smem.kv_empty[stage]);
    tcgen05::commit(&smem.pv_done);
    if (tile == num_tiles - 1) tcgen05::commit(&smem.o_done);
  }

  /// Issues Q K^T and P V in readiness order: P V of tile t - 1 must not wait behind Q K^T of tile t, which waits
  /// for tile t's rows, whose load waits for the KV stage P V of tile t - 2 frees. Every phase tested here follows
  /// one already seen complete, so a test cannot alias an older phase.
  SGL_DEVICE void mma_loop(const TensorMaps& maps, uint32_t tmem) {
    // Q is the previous kernel's output under PDL.
    device::PDLWaitPrimary<kUsePDL>();
    device::ptx::mbar_arrive_expect_tx(&smem.q_full, kQBytes);
#pragma unroll
    for (int block = 0; block < kLatentBlocks; ++block)
      device::ptx::cp_async_bulk_tensor_3d(
          device::ptx::to_shared(smem.q + block * kQBlockBytes), &maps.q_latent, 128 * block, 0, row, &smem.q_full);
    device::ptx::cp_async_bulk_tensor_3d(
        device::ptx::to_shared(smem.q + kLatentBlocks * kQBlockBytes), &maps.q_rope, kValueDim, 0, row, &smem.q_full);
    wait(&smem.q_full, 0);
    tcgen05::fence_after_thread_sync();
    int32_t next_qk = 0, next_pv = 0;
    while (next_pv < num_tiles) {
      if (next_pv < next_qk && phase_done(&smem.p_full[next_pv % kStages], phase_parity(next_pv / kStages))) {
        issue_pv(next_pv++, tmem);
      } else if (next_qk < num_tiles && qk_ready(next_qk)) {
        issue_qk(next_qk++, tmem);
      }
    }
  }

  // ---- softmax warps -----------------------------------------------------------------------------------------

  /// Multiplies this thread's 256 O columns by `factor`, double-buffering 32-column TMEM loads with FMUL2.
  SGL_DEVICE void rescale_o(uint32_t tmem_lane, float factor) {
    const float2 factor2 = make_float2(factor, factor);
    uint32_t buf[2][32];
    tcgen05::ld_32x32b<32>(tmem_lane + kTmemO, buf[0]);
#pragma unroll
    for (int step = 0; step < 8; ++step) {
      const int cur = step & 1;
      const int nxt = cur ^ 1;
      tcgen05::wait_ld();
      if (step + 1 < 8) {
        tcgen05::ld_32x32b<32>(tmem_lane + kTmemO + (step + 1) * 32, buf[nxt]);
      }
#pragma unroll
      for (int j = 0; j < 32; j += 2) {
        const float2 v = device::math::mul_f32x2(
            make_float2(__uint_as_float(buf[cur][j]), __uint_as_float(buf[cur][j + 1])), factor2);
        buf[cur][j] = __float_as_uint(v.x);
        buf[cur][j + 1] = __float_as_uint(v.y);
      }
      tcgen05::st_32x32b<32>(tmem_lane + kTmemO + step * 32, buf[cur]);
    }
    tcgen05::wait_st();
  }

  /// Runs the softmax of every tile. Returns, once the last P V is done, this CTA's reference max (log2 units)
  /// and exp sum of head tid % 64.
  SGL_DEVICE void softmax_loop(uint32_t tid, uint32_t tmem, float& max_out, float& sum_out) {
    const uint32_t head = tid % kHeads, half = tid / kHeads;
    const uint32_t tmem_lane = tmem + ((tid & ~31u) << 16);  // this warp's 32 lanes
    float ref_max = kNegInf, exp_sum = 0.f;
    for (int32_t tile = 0; tile < num_tiles; ++tile) {
      const int32_t stage = tile % kStages;
      wait(&smem.s_full[stage], phase_parity(tile / kStages));
      tcgen05::fence_after_thread_sync();
      constexpr int kKeys = kTileKeys / 2;  // keys of a tile per thread: lanes 0-63 the first half, 64-127 the rest
      uint32_t scores[kKeys];
      float tile_max = kNegInf;  // of this thread's raw scores; the positive scale commutes with the max
      if constexpr (tcgen05::kHasLdRed)
        tile_max = tcgen05::ld_red_32x32b<kKeys, ReductionOp::MAX>(tmem_lane + kTmemS + kKeys * stage, scores);
      else
        tcgen05::ld_32x32b<kKeys>(tmem_lane + kTmemS + kKeys * stage, scores);
      tcgen05::wait_ld();
      tcgen05::fence_before_thread_sync();
      device::ptx::mbar_arrive(&smem.s_empty[stage]);
      wait(&smem.kv_full[stage], phase_parity(tile / kStages));
      // This half's (kKeys / 4) four-key groups, one nibble each.
      const uint2* nibbles = reinterpret_cast<const uint2*>(&smem.key_valid[stage][(kKeys / 4) * half]);
      uint32_t valid[kKeys / 32];
      bool all_valid = true;
#pragma unroll
      for (int w = 0; w < kKeys / 32; ++w) {
        valid[w] = 0;
#pragma unroll
        for (int g = 0; g < 4; ++g)
          valid[w] |= ((nibbles[w].x >> (8 * g)) & 0xfu) << (4 * g) | ((nibbles[w].y >> (8 * g)) & 0xfu)
                                                                          << (16 + 4 * g);
        all_valid &= valid[w] == ~0u;
      }
      // A warp's lanes share `half`, so this branch is warp-uniform; most tiles have every key.
      if (!all_valid) {
#pragma unroll
        for (int c = 0; c < kKeys; ++c)
          if (!((valid[c / 32] >> (c % 32)) & 1)) scores[c] = __float_as_uint(kNegInf);
      }
      // The loaded max counts empty slots too, so a tile with one takes the max of the masked scores.
      if (!tcgen05::kHasLdRed || !all_valid) {
        tile_max = kNegInf;
#pragma unroll
        for (int c = 0; c < kKeys; c += 2)
          tile_max = fmaxf(tile_max, fmaxf(__uint_as_float(scores[c]), __uint_as_float(scores[c + 1])));
      }
      tile_max *= params.scale_log2;
      // Both halves of the head need the same reference max.
      smem.half_exchange[tile & 1][tid] = tile_max;
      device::ptx::bar_sync<false>(kSoftmaxBarrier, kSoftmaxThreads);
      tile_max = fmaxf(tile_max, smem.half_exchange[tile & 1][tid ^ 64]);
      // The reference max moves only past the threshold (both halves of a head agree).
      const bool move = tile_max > ref_max + kRescaleThreshold;
      const float new_max = move ? tile_max : ref_max;
      const float offset = new_max == kNegInf ? 0.f : new_max;
      const float o_factor = move ? exp2f(ref_max - offset) : 1.f;  // 0 on the first tile with keys (exp2(-inf))
      // p = exp2(s scale - offset + bias): one FFMA2 per key pair, sums in independent FADD2 chains, e4m3 packed in
      // pairs.
      const float2 scale2 = make_float2(params.scale_log2, params.scale_log2);
      const float2 neg_offset2 = make_float2(kPExponentBias - offset, kPExponentBias - offset);
      float2 partial_sums[4] = {};
      uint32_t p_e4m3[kKeys / 4];
#pragma unroll
      for (int c = 0; c < kKeys; c += 4) {
        float2 x0 = device::math::fma_f32x2(
            make_float2(__uint_as_float(scores[c]), __uint_as_float(scores[c + 1])), scale2, neg_offset2);
        float2 x1 = device::math::fma_f32x2(
            make_float2(__uint_as_float(scores[c + 2]), __uint_as_float(scores[c + 3])), scale2, neg_offset2);
        x0 = make_float2(exp2f(x0.x), exp2f(x0.y));
        x1 = make_float2(exp2f(x1.x), exp2f(x1.y));
        partial_sums[(c / 4) % 2] = device::math::add_f32x2(partial_sums[(c / 4) % 2], x0);
        partial_sums[2 + (c / 4) % 2] = device::math::add_f32x2(partial_sums[2 + (c / 4) % 2], x1);
        p_e4m3[c / 4] = ptx::e4m3x2_from_float2(x0.x, x0.y) | (ptx::e4m3x2_from_float2(x1.x, x1.y) << 16);
      }
      const float2 sum_pair = device::math::add_f32x2(
          device::math::add_f32x2(partial_sums[0], partial_sums[1]),
          device::math::add_f32x2(partial_sums[2], partial_sums[3]));
      exp_sum = exp_sum * o_factor + (sum_pair.x + sum_pair.y);
      // P is [64 heads][64 keys] e4m3 blocks, 64 B swizzle: this thread's keys start at kKeys half, 16 B chunks.
      // The stage's last reader, P V of tile - kStages, is done: the previous tile waited for P V of tile - 2.
      uint8_t* p = smem.p[stage];
#pragma unroll
      for (int k = 0; k < kKeys / 16; ++k) {
        const uint32_t first_key = kKeys * half + 16 * k;
        *reinterpret_cast<uint4*>(
            p + (first_key / 64) * kPBlockBytes + tcgen05::sw64_off(head, (first_key % 64) / 16)) =
            make_uint4(p_e4m3[4 * k], p_e4m3[4 * k + 1], p_e4m3[4 * k + 2], p_e4m3[4 * k + 3]);
      }
      // P V of the previous tile has finished: O can be rescaled.
      if (tile > 0) {
        wait(&smem.pv_done, phase_parity(tile - 1));
        tcgen05::fence_after_thread_sync();
      }
      // tcgen05.ld / st are warp-collective: a warp rescales when any of its heads' max moved.
      if (tile > 0 && __any_sync(0xffffffffu, o_factor != 1.f)) rescale_o(tmem_lane, o_factor);
      device::ptx::fence_proxy_async_shared();
      tcgen05::fence_before_thread_sync();
      device::ptx::mbar_arrive(&smem.p_full[stage]);
      ref_max = new_max;
    }
    if (num_tiles > 0) {
      wait(&smem.pv_done, phase_parity(num_tiles - 1));
      device::ptx::fence_proxy_async_shared();
      tcgen05::fence_after_thread_sync();
    }
    smem.half_exchange[num_tiles & 1][tid] = exp_sum;
    device::ptx::bar_sync<false>(kSoftmaxBarrier, kSoftmaxThreads);
    max_out = ref_max;
    sum_out = exp_sum + smem.half_exchange[num_tiles & 1][tid ^ 64];
  }

  // ---- epilogue: the partial ---------------------------------------------------------------------------------

  /// Index of rank `r`'s partial of `head` in the workspace.
  SGL_DEVICE int64_t partial_index(int32_t r, uint32_t head) const {
    return (static_cast<int64_t>(row) * kSplits + r) * kHeads + head;
  }

  /// O columns [first_column, end_column) of TMEM lane `tmem_lane_id` (0-127) into the staged partial, bf16
  /// [64 heads][512 dims] in the idle KV ring. A warp drains its own lane quadrant (warp % 4): the softmax warps
  /// take columns 0-127, the loader warps (quadrants 1, 2, 3, 0) columns 128-255.
  SGL_DEVICE void drain_o(uint32_t tmem_lane_id, uint32_t tmem, int first_column, int end_column) {
    const uint32_t head = tmem_lane_id % kHeads, half = tmem_lane_id / kHeads;
    const uint32_t tmem_lane = tmem + ((tmem_lane_id & ~31u) << 16);
    bf16_t* staged = reinterpret_cast<bf16_t*>(&smem.kv[0][0]);
    bf16_t* staged_row = staged + head * kStagedRowElems;
#pragma unroll 1
    for (int column = first_column; column < end_column; column += 64) {
      uint32_t o[64];
      if (num_tiles > 0) {
        tcgen05::ld_32x32b<64>(tmem_lane + kTmemO + column, o);
        tcgen05::wait_ld();
      } else {
#pragma unroll
        for (int j = 0; j < 64; ++j)
          o[j] = 0;
      }
      // Column c of lane head / 64 + head: dim c + 128 half (c < 128), else 256 + (c - 128) + 128 half.
      const int first_dim = column < 128 ? column + 128 * half : 256 + (column - 128) + 128 * half;
#pragma unroll
      for (int j = 0; j < 64; j += 8) {
        uint4 packed;
        bf16x2_t* pairs = reinterpret_cast<bf16x2_t*>(&packed);
#pragma unroll
        for (int e = 0; e < 4; ++e)
          pairs[e] = __floats2bfloat162_rn(__uint_as_float(o[j + 2 * e]), __uint_as_float(o[j + 2 * e + 1]));
        *reinterpret_cast<uint4*>(staged_row + first_dim + j) = packed;
      }
    }
  }

  SGL_DEVICE void
  drain_o_direct(uint32_t tmem_lane_id, uint32_t tmem, int first_column, int end_column, uint32_t drain_tid) {
    const uint32_t head = tmem_lane_id % kHeads, half = tmem_lane_id / kHeads;
    const uint32_t tmem_lane = tmem + ((tmem_lane_id & ~31u) << 16);
    const float inv_sum = smem.merge_weight[0][head];
    bf16_t* staged = reinterpret_cast<bf16_t*>(&smem.kv[0][0]);
    bf16_t* staged_row = staged + head * kStagedRowElems;
#pragma unroll 1
    for (int column = first_column; column < end_column; column += 64) {
      uint32_t o[64];
      if (num_tiles > 0 && inv_sum != 0.f) {
        tcgen05::ld_32x32b<64>(tmem_lane + kTmemO + column, o);
        tcgen05::wait_ld();
      } else {
#pragma unroll
        for (int j = 0; j < 64; ++j)
          o[j] = 0;
      }
      const int first_dim = column < 128 ? column + 128 * half : 256 + (column - 128) + 128 * half;
#pragma unroll
      for (int j = 0; j < 64; j += 8) {
        uint4 packed;
        bf16x2_t* pairs = reinterpret_cast<bf16x2_t*>(&packed);
#pragma unroll
        for (int e = 0; e < 4; ++e)
          pairs[e] = __floats2bfloat162_rn(
              __uint_as_float(o[j + 2 * e]) * inv_sum, __uint_as_float(o[j + 2 * e + 1]) * inv_sum);
        *reinterpret_cast<uint4*>(staged_row + first_dim + j) = packed;
      }
    }
    device::ptx::bar_sync<false>(kDrainBarrier, kDrainThreads);
    bf16_t* out = params.out + row * params.out_row_stride;
#pragma unroll 4
    for (int i = drain_tid; i < kHeads * kOutputGroups; i += kDrainThreads) {
      const int h = i / kOutputGroups;
      const int d = 8 * (i % kOutputGroups);
      *reinterpret_cast<uint4*>(out + h * kValueDim + d) =
          *reinterpret_cast<const uint4*>(staged + h * kStagedRowElems + d);
    }
  }

  /// Makes this CTA's partial readable by the cluster: its (max, sum) per head, and for the L2 merge the staged
  /// O by one TMA bulk store per head, once both drains are done.
  SGL_DEVICE void publish_partial(uint32_t tid, float head_max, float head_sum) {
    const uint32_t head = tid % kHeads, half = tid / kHeads;
    if (half == 0) {
      if constexpr (kMergeFromPeers)
        smem.staged_max_sum[head] = make_float2(head_max, head_sum);
      else
        __stcg(params.partial_max_sum + partial_index(rank, head), make_float2(head_max, head_sum));
    }
    if constexpr (!kMergeFromPeers) {
      device::ptx::fence_proxy_async_shared();
      device::ptx::bar_sync<false>(kDrainBarrier, kDrainThreads);
      if (half == 0) {
        const bf16_t* staged_row = reinterpret_cast<const bf16_t*>(&smem.kv[0][0]) + head * kStagedRowElems;
        ptx::bulk_store(
            params.partial_o + partial_index(rank, head) * kValueDim,
            device::ptx::to_shared(staged_row),
            kValueDim * 2);
        ptx::bulk_store_commit_and_wait();
      }
    }
  }

  // ---- cluster merge -----------------------------------------------------------------------------------------

  /// Merges this rank's output dims of the 64 heads from every rank's partial and writes them in bf16, on all
  /// kThreads threads. Every CTA of the cluster must have published its partial (a cluster barrier) first.
  SGL_DEVICE void merge(uint32_t tid) {
    // Threads 0-63: each rank's weight for head tid, normalization included.
    if (tid < kHeads) {
      const uint32_t head = tid;
      const bool row_valid = params.valid_rows == nullptr || params.valid_rows[row] != 0;
      float2 max_sum[kSplits];
#pragma unroll
      for (int r = 0; r < kSplits; ++r) {
        if constexpr (kMergeFromPeers)
          max_sum[r] =
              ptx::ld_shared_cluster_v2(ptx::mapa_shared(device::ptx::to_shared(&smem.staged_max_sum[head]), r));
        else
          max_sum[r] = __ldcg(params.partial_max_sum + partial_index(r, head));
      }
      float global_max = kNegInf;
#pragma unroll
      for (int r = 0; r < kSplits; ++r)
        global_max = fmaxf(global_max, max_sum[r].x);
      float weight[kSplits];
      float denominator = 0.f;
#pragma unroll
      for (int r = 0; r < kSplits; ++r) {
        weight[r] = max_sum[r].x == kNegInf ? 0.f : exp2f(max_sum[r].x - global_max);
        denominator += weight[r] * max_sum[r].y;
      }
      const float inv_denominator = (row_valid && denominator > 0.f) ? 1.f / denominator : 0.f;
#pragma unroll
      for (int r = 0; r < kSplits; ++r)
        smem.merge_weight[r][head] = weight[r] * inv_denominator;
    }
    __syncthreads();
    // This rank merges the 8-dim groups [first_group, first_group + num_groups), balanced over the ranks. Item i is
    // head i / num_groups, dims 8 (first_group + i % num_groups) .. +7.
    const int first_group = (rank * kOutputGroups) / kSplits;
    const int num_groups = ((rank + 1) * kOutputGroups) / kSplits - first_group;
    constexpr int64_t kRankStride = static_cast<int64_t>(kHeads) * kValueDim;
    const bf16_t* partials = params.partial_o + partial_index(0, 0) * kValueDim + 8 * first_group;
    bf16_t* out = params.out + row * params.out_row_stride + 8 * first_group;
#pragma unroll 2
    for (int i = tid; i < kHeads * num_groups; i += kThreads) {
      const int head = i / num_groups, dim = 8 * (i % num_groups);
      uint4 packed[kSplits];
#pragma unroll
      for (int r = 0; r < kSplits; ++r) {
        if constexpr (kMergeFromPeers) {
          const bf16_t* staged =
              reinterpret_cast<const bf16_t*>(&smem.kv[0][0]) + head * kStagedRowElems + 8 * first_group + dim;
          const float4 peer = ptx::ld_shared_cluster_v4(ptx::mapa_shared(device::ptx::to_shared(staged), r));
          packed[r] = *reinterpret_cast<const uint4*>(&peer);
        } else {
          packed[r] = __ldcg(reinterpret_cast<const uint4*>(partials + r * kRankStride + head * kValueDim + dim));
        }
      }
      float acc[8] = {};
#pragma unroll
      for (int r = 0; r < kSplits; ++r) {
        const float w = smem.merge_weight[r][head];
        const bf16x2_t* pairs = reinterpret_cast<const bf16x2_t*>(&packed[r]);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __bfloat1622float2(pairs[e]);
          acc[2 * e] += w * f.x;
          acc[2 * e + 1] += w * f.y;
        }
      }
      uint4 result;
      bf16x2_t* result_pairs = reinterpret_cast<bf16x2_t*>(&result);
#pragma unroll
      for (int e = 0; e < 4; ++e)
        result_pairs[e] = __floats2bfloat162_rn(acc[2 * e], acc[2 * e + 1]);
      *reinterpret_cast<uint4*>(out + head * kValueDim + dim) = result;
    }
  }
};

template <int kSplits, int kTileKeys, int kStages, bool kUsePDL>
__global__ void __launch_bounds__(kThreads, 1)
    fp8_dual_bank_decode_h64_kernel(const __grid_constant__ Params params, const __grid_constant__ TensorMaps maps) {
  using CtaT = Cta<kSplits, kTileKeys, kStages, kUsePDL>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  auto& smem = *reinterpret_cast<typename CtaT::Shared*>(smem_raw);
  const uint32_t tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  // A padding row zeroes its output and exits before any cluster barrier; the whole cluster takes this branch.
  // Its slots all point at the reserved slot 0, whose loads run slower than a real row's.
  const bool padding_row = params.valid_rows != nullptr && __ldg(params.valid_rows + blockIdx.z) == 0;
  CtaT cta(params, smem);

  if (padding_row) {
    device::PDLWaitPrimary<kUsePDL>();
    constexpr int kRowVectors = kHeads * kValueDim * 2 / 16;
    const int rank = kSplits == 1 ? 0 : static_cast<int>(ptx::cluster_ctarank());
    uint4* out = reinterpret_cast<uint4*>(params.out + blockIdx.z * params.out_row_stride);
    for (int i = rank * kRowVectors / kSplits + tid; i < (rank + 1) * kRowVectors / kSplits; i += kThreads)
      out[i] = make_uint4(0, 0, 0, 0);
    return;
  }

  // Setup: thread 0 starts the key list's copy and initializes the barriers, the MMA warp allocates TMEM, the
  // loaders fill the key list's tail.
  if (warp == kMmaWarp) {
    tcgen05::alloc(&smem.tmem_base, kTmemColumns);
    tcgen05::relinquish_alloc_permit();
  }
  if (warp >= kFirstLoaderWarp) cta.fill_slot_tail(tid - kFirstLoaderWarp * 32);
  if (tid == 0) {
    cta.load_key_list();
    device::ptx::mbar_init(&smem.q_full, 1);
    for (int stage = 0; stage < kStages; ++stage) {
      device::ptx::mbar_init(&smem.kv_full[stage], kLoaderWarps * 33);
      device::ptx::mbar_init(&smem.kv_empty[stage], 1);
      device::ptx::mbar_init(&smem.s_full[stage], 1);
      device::ptx::mbar_init(&smem.s_empty[stage], kSoftmaxThreads);
      device::ptx::mbar_init(&smem.p_full[stage], kSoftmaxThreads);
    }
    device::ptx::mbar_init(&smem.pv_done, 1);
    device::ptx::mbar_init(&smem.o_done, 1);
    device::ptx::fence_barrier_init();
    device::ptx::prefetch_tensormap(&maps.q_latent);
    device::ptx::prefetch_tensormap(&maps.q_rope);
  }
  tcgen05::fence_before_thread_sync();
  __syncthreads();
  tcgen05::fence_after_thread_sync();
  const uint32_t tmem = smem.tmem_base;

  // Main loop and the partial, by role.
  float head_max = kNegInf, head_sum = 0.f;
  if (warp < kSoftmaxThreads / 32) {
    cta.softmax_loop(tid, tmem, head_max, head_sum);
    if constexpr (kSplits == 1) {
      if (tid < kHeads) {
        const bool row_valid = params.valid_rows == nullptr || params.valid_rows[cta.row] != 0;
        smem.merge_weight[0][tid] = (row_valid && head_sum > 0.f) ? 1.f / head_sum : 0.f;
      }
      device::ptx::bar_sync<false>(kDrainBarrier, kDrainThreads);
      cta.drain_o_direct(tid, tmem, 0, 128, tid);
    } else {
      cta.drain_o(tid, tmem, 0, 128);
      cta.publish_partial(tid, head_max, head_sum);
    }
  } else if (warp == kMmaWarp) {
    // One lane runs the whole loop. ptxas then knows a single thread issues each tcgen05.mma; under a
    // `lane == 0` test it would wrap every MMA in a loop over the active lanes.
    if (device::warp::elect_one_lane()) cta.mma_loop(maps, tmem);
  } else {
    cta.load_loop(warp - kFirstLoaderWarp, lane);
    // The last P V is in O: drain the upper half of its columns.
    if (cta.num_tiles > 0) {
      wait(&smem.o_done, 0);
      device::ptx::fence_proxy_async_shared();
      tcgen05::fence_after_thread_sync();
    }
    if constexpr (kSplits == 1) {
      device::ptx::bar_sync<false>(kDrainBarrier, kDrainThreads);
      cta.drain_o_direct(32 * (warp % 4) + lane, tmem, 128, 256, 128 + (warp - kFirstLoaderWarp) * 32 + lane);
    } else {
      cta.drain_o(32 * (warp % 4) + lane, tmem, 128, 256);
      if constexpr (!CtaT::kMergeFromPeers) {
        device::ptx::fence_proxy_async_shared();
        device::ptx::bar_sync<false>(kDrainBarrier, kDrainThreads);
      }
    }
  }

  if constexpr (kSplits > 1) {
    // Every CTA of the cluster has published its partial.
    ptx::barrier_cluster_arrive_release();
    ptx::barrier_cluster_wait_acquire();
    cta.merge(tid);
    if constexpr (CtaT::kMergeFromPeers) {
      // No CTA exits (freeing its shared memory) while a peer still reads it. Each peer issues its arrive after the
      // output stores that consume its loads, so no release is needed; one would wait for those stores to drain.
      ptx::barrier_cluster_arrive_relaxed();
      ptx::barrier_cluster_wait_acquire();
    }
  }

  tcgen05::fence_before_thread_sync();
  __syncthreads();
  if (warp == kMmaWarp) {
    tcgen05::fence_after_thread_sync();
    tcgen05::dealloc(tmem, kTmemColumns);
  }
}

}  // namespace device::glm_loop_fp8_h64

/**
 * \brief One softmax over bank A (and bank B) of an FP8 MLA KV cache at 64 heads, few query rows.
 *
 * \tparam kSplits CTAs per row (one cluster), 1 .. 16; each bank's slot count must be a multiple of 4, and a
 *         rank's share of both banks must fit device::glm_loop_fp8_h64::kMaxSlots.
 * \tparam kTileKeys keys per tile, 64 or 128: a CTA runs its share in ceil(share / kTileKeys) tiles.
 * \tparam kStages tiles in flight (the KV, S and P rings).
 * \tparam kUsePDL launch with PDL: the setup and the key slot loads overlap the previous kernel, which must not
 *         write the slots; Q and any KV row it may write are read after it completes.
 */
template <int kSplits, int kTileKeys = 64, int kStages = 4, bool kUsePDL = false>
struct GlmLoopFp8DualBankDecodeH64 {
  static_assert(kSplits >= 1 && kSplits <= 16);
  static constexpr int kMaxSlots = device::glm_loop_fp8_h64::kMaxSlotsForSplits<kSplits>;
  static constexpr auto kKernel =
      device::glm_loop_fp8_h64::fp8_dual_bank_decode_h64_kernel<kSplits, kTileKeys, kStages, kUsePDL>;
  static constexpr std::size_t kSmemBytes =
      sizeof(device::glm_loop_fp8_h64::SharedStorage<kTileKeys, kStages, kMaxSlots>);
  static constexpr bool kOversizedSmem = kSmemBytes > 232448;  // over 227 KB: SM107's oversized mode
  static_assert(kSmemBytes <= 334848, "over SM107's 327 KB oversized shared-memory limit");

  /**
   * \param q               [rows, 64, 576] e4m3 query (latent then RoPE), last two dims contiguous
   * \param kv_a            [slots_a, 576] e4m3 at unit scale (V = first 512 dims), rows 16 B aligned
   * \param idx_a           [rows, topk_a] int32 slots of bank A, -1 masked
   * \param kv_b            optional bank B, as kv_a
   * \param idx_b           optional [rows, topk_b] int32 slots of bank B, -1 masked
   * \param valid_rows      optional [rows] uint8; rows with 0 write zeros
   * \param out             [rows, 64, 512] bf16, last two dims contiguous
   * \param partial_o       [rows * kSplits * 64 * 512] bf16 scratch
   * \param partial_max_sum [rows * kSplits * 64 * 2] fp32 scratch
   * \param sm_scale        softmax scale applied to q . k
   */
  static void
  run(tvm::ffi::TensorView q,
      tvm::ffi::TensorView kv_a,
      tvm::ffi::TensorView idx_a,
      tvm::ffi::Optional<tvm::ffi::TensorView> kv_b,
      tvm::ffi::Optional<tvm::ffi::TensorView> idx_b,
      tvm::ffi::Optional<tvm::ffi::TensorView> valid_rows,
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView partial_o,
      tvm::ffi::TensorView partial_max_sum,
      double sm_scale) {
    using namespace host;
    namespace kernel = device::glm_loop_fp8_h64;
    auto R = SymbolicSize{"rows"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({R, kernel::kHeads, kernel::kKeyDim})  //
        .with_strides({-1, kernel::kKeyDim, 1})
        .with_dtype<fp8_e4m3_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(q);
    TensorMatcher({R, kernel::kHeads, kernel::kValueDim})  //
        .with_strides({-1, kernel::kValueDim, 1})
        .with_dtype<bf16_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(out);
    auto Ka = SymbolicSize{"topk_a"};
    TensorMatcher({R, Ka})  //
        .with_strides({-1, 1})
        .with_dtype<int32_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(idx_a);
    const int64_t rows = R.unwrap();
    CHECK_HOST(Ka.unwrap() % 4 == 0) << "glm_loop_fp8_dual_bank_decode_h64: topk_a " << Ka.unwrap();
    // The key list is bulk-copied: slot rows start 16 B aligned.
    CHECK_HOST(idx_a.stride(0) % 4 == 0) << "glm_loop_fp8_dual_bank_decode_h64: idx_a row stride " << idx_a.stride(0);
    CHECK_HOST(kv_b.has_value() == idx_b.has_value())
        << "glm_loop_fp8_dual_bank_decode_h64: kv_b and idx_b go together";
    CHECK_HOST(rows <= 65535) << "glm_loop_fp8_dual_bank_decode_h64: rows " << rows;
    if constexpr (kSplits > 6) {
      TensorMatcher({rows * kSplits * kernel::kHeads * kernel::kValueDim})  //
          .with_dtype<bf16_t>()
          .with_device(device_)
          .ensure_alignment(16)
          .verify(partial_o);
      TensorMatcher({rows * kSplits * kernel::kHeads * 2})  //
          .with_dtype<fp32_t>()
          .with_device(device_)
          .ensure_alignment(16)
          .verify(partial_max_sum);
    }

    auto verify_kv = [&](tvm::ffi::TensorView kv) {
      TensorMatcher({-1, kernel::kKeyDim})  //
          .with_strides({-1, 1})
          .with_dtype<fp8_e4m3_t>()
          .with_device(device_)
          .ensure_alignment(16)
          .verify(kv);
      CHECK_HOST(kv.size(0) > 0) << "glm_loop_fp8_dual_bank_decode_h64: empty kv pool";
      CHECK_HOST(kv.stride(0) >= kernel::kKeyDim && kv.stride(0) % 16 == 0)
          << "glm_loop_fp8_dual_bank_decode_h64: kv row stride " << kv.stride(0);
    };
    verify_kv(kv_a);
    kernel::TensorMaps maps{};
    // A row's query as [64 heads, 576] bytes, one box per row: the four latent blocks and the RoPE block.
    auto q_map = [&](uint32_t box_bytes, CUtensorMapSwizzle swizzle) {
      return tma::make_map(
          q.data_ptr(),
          CU_TENSOR_MAP_DATA_TYPE_UINT8,
          {static_cast<cuuint64_t>(kernel::kKeyDim),
           static_cast<cuuint64_t>(kernel::kHeads),
           static_cast<cuuint64_t>(rows)},
          {static_cast<cuuint64_t>(kernel::kKeyDim), static_cast<cuuint64_t>(q.stride(0))},
          {box_bytes, static_cast<cuuint32_t>(kernel::kHeads), 1},
          {.swizzle = swizzle});
    };
    if (rows > 0) {
      maps.q_latent = q_map(128, CU_TENSOR_MAP_SWIZZLE_128B);
      maps.q_rope = q_map(64, CU_TENSOR_MAP_SWIZZLE_64B);
    }

    auto params = kernel::Params{
        .q = static_cast<const uint8_t*>(q.data_ptr()),
        .q_row_stride = q.stride(0),
        .kv_a_ptr = static_cast<const uint8_t*>(kv_a.data_ptr()),
        .kv_a_row_stride = kv_a.stride(0),
        .kv_a_num_slots = kv_a.size(0),
        .kv_b_ptr = static_cast<const uint8_t*>(kv_a.data_ptr()),
        .kv_b_row_stride = kv_a.stride(0),
        .kv_b_num_slots = kv_a.size(0),
        .bank_a_slots = static_cast<const int32_t*>(idx_a.data_ptr()),
        .bank_a_row_stride = idx_a.stride(0),
        .bank_a_count = static_cast<int32_t>(Ka.unwrap()),
        .bank_b_slots = nullptr,
        .bank_b_row_stride = 0,
        .bank_b_count = 0,
        .valid_rows = nullptr,
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .out_row_stride = out.stride(0),
        .partial_o = static_cast<bf16_t*>(partial_o.data_ptr()),
        .partial_max_sum = static_cast<float2*>(partial_max_sum.data_ptr()),
        .scale_log2 = static_cast<float>(sm_scale * 1.4426950408889634),
    };
    if (kv_b.has_value()) {
      verify_kv(kv_b.value());
      auto Kb = SymbolicSize{"topk_b"};
      TensorMatcher({R, Kb})  //
          .with_strides({-1, 1})
          .with_dtype<int32_t>()
          .with_device(device_)
          .ensure_alignment(16)
          .verify(idx_b.value());
      CHECK_HOST(Kb.unwrap() % 4 == 0) << "glm_loop_fp8_dual_bank_decode_h64: topk_b " << Kb.unwrap();
      CHECK_HOST(idx_b.value().stride(0) % 4 == 0)
          << "glm_loop_fp8_dual_bank_decode_h64: idx_b row stride " << idx_b.value().stride(0);
      params.kv_b_ptr = static_cast<const uint8_t*>(kv_b.value().data_ptr());
      params.kv_b_row_stride = kv_b.value().stride(0);
      params.kv_b_num_slots = kv_b.value().size(0);
      params.bank_b_slots = static_cast<const int32_t*>(idx_b.value().data_ptr());
      params.bank_b_row_stride = idx_b.value().stride(0);
      params.bank_b_count = static_cast<int32_t>(Kb.unwrap());
    }
    if (valid_rows.has_value()) {
      TensorMatcher({R})  //
          .with_dtype<uint8_t>()
          .with_device(device_)
          .verify(valid_rows.value());
      params.valid_rows = static_cast<const uint8_t*>(valid_rows.value().data_ptr());
    }
    // The largest share, rounded up to whole 4-key groups, must fit the key list.
    const int64_t max_share =
        4 * ((params.bank_a_count / 4 + kSplits - 1) / kSplits + (params.bank_b_count / 4 + kSplits - 1) / kSplits);
    CHECK_HOST(max_share <= kMaxSlots) << "glm_loop_fp8_dual_bank_decode_h64: " << max_share << " keys per CTA";
    if (rows == 0) return;

    const DLDevice device = device_.unwrap();
    if constexpr (kSplits > 8) {  // above the portable cluster size
      runtime::init_per_device<GlmLoopFp8DualBankDecodeH64>(device, [] {
        CHECK_CUDA(cudaFuncSetAttribute(
            reinterpret_cast<const void*>(kKernel), cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
      });
    }
    if constexpr (kOversizedSmem) {
#if CUDART_VERSION >= 13040
      int oversized_bytes = 0;
      CHECK_CUDA(cudaDeviceGetAttribute(&oversized_bytes, cudaDevAttrOversizedSharedMemoryPerBlock, device.device_id));
      CHECK_HOST(oversized_bytes >= static_cast<int>(kSmemBytes))
          << "glm_loop_fp8_dual_bank_decode_h64: " << kSmemBytes << " B of shared memory needs SM107";
      cudaLaunchAttribute attrs[3];
      int num_attrs = 0;
      if constexpr (kSplits > 1) {
        attrs[num_attrs].id = cudaLaunchAttributeClusterDimension;
        attrs[num_attrs].val.clusterDim.x = kSplits;
        attrs[num_attrs].val.clusterDim.y = 1;
        attrs[num_attrs].val.clusterDim.z = 1;
        ++num_attrs;
      }
      attrs[num_attrs].id = cudaLaunchAttributeSharedMemoryMode;
      attrs[num_attrs].val.sharedMemoryMode = cudaSharedMemoryModeAllowOversizedSharedMemory;
      ++num_attrs;
      if constexpr (kUsePDL) {
        attrs[num_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[num_attrs].val.programmaticStreamSerializationAllowed = 1;
        ++num_attrs;
      }
      cudaLaunchConfig_t config = {};
      config.gridDim = dim3{kSplits, 1, static_cast<uint32_t>(rows)};
      config.blockDim = dim3{kernel::kThreads};
      config.dynamicSmemBytes = kSmemBytes;
      config.stream = LaunchKernel::resolve_device(device);
      config.attrs = attrs;
      config.numAttrs = num_attrs;
      CHECK_CUDA(cudaLaunchKernelEx(&config, kKernel, params, maps));
#else
      CHECK_HOST(false) << "glm_loop_fp8_dual_bank_decode_h64: " << kSmemBytes << " B of shared memory needs CUDA 13.4";
#endif
      return;
    }
    runtime::set_max_dynamic_smem_per_device<kKernel>(device, kSmemBytes);
    if constexpr (kSplits == 1) {
      LaunchKernel(dim3{1, 1, static_cast<uint32_t>(rows)}, kernel::kThreads, device, kSmemBytes)
          .config({.use_pdl = kUsePDL})(kKernel, params, maps);
    } else {
      LaunchKernel(dim3{kSplits, 1, static_cast<uint32_t>(rows)}, kernel::kThreads, device, kSmemBytes)
          .config({.use_pdl = kUsePDL, .cluster_dim = dim3{kSplits}})(kKernel, params, maps);
    }
  }
};

}  // namespace sglang
