// SM100 / SM103 (B200 / B300 / GB300) prefill routed MoE kernel (TP/EP/full-expert shapes).
// MXFP4 weights (W13, W2) x MXFP8 activations with fused SiTU or clamped SwiGLU activation
// and MXFP8 requantization.
//
// Shape (template): E local experts (with EP expert_offset), top-k, hidden H, intermediate shard I.
//
// Architecture (7-kernel PDL chain, bitwise-deterministic output):
//   1. route_init_kernel:    multi-CTA STG.128 init of expert_counts[E] = 0 and permuted_to_token = -1
//   2. route_hist_kernel:    multi-CTA LDG.128 SMEM histogram -> L2 atomicAdd into expert_counts[E]
//   3. route_plan_kernel:    1 CTA (1024 threads, 1/expert), dynamic tile_N in {64, 128, 192},
//                            single paired uint64_t scan, expert-contiguous LPT queue, expert_cursor[E]
//   4. route_scatter_kernel: multi-CTA block-aggregated L2-atomic scatter (1 L2 atomicAdd/non-zero expert/CTA
//                            + scalar SMEM scatter, Phase 1 overlaps route_plan via late PDLWaitPrimary)
//   5. fc1_mxfp4_mxfp8_act:  2-CTA TCGen05<2> persistent (M=256, dynamic N in {64, 128, 192}, K=128),
//                            8-warp gather4 B, double-buffered SF (or M-chunk + SMEM s_xsf for large T),
//                            2-WG 16x128b.x8 epilogue, FP32 activation + SM100 cvt, STG.128 act + STG.U16 act_sf
//   6. fc2_mxfp4_mxfp8:      2-CTA TCGen05<2> persistent (M=256, dynamic N in {64, 128, 192}, K=128),
//                            2D 2-CTA TMA loads + double-buffered {128, 8} TMA 2D Bulk Store for gemm2_out
//   7. moe_finalize_fuse_shared (called from Python wrapper on gemm2_out + expanded_idx_to_permuted_idx)
#pragma once

#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>
#include <sgl_kernel/ptx/tcgen05.cuh>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace sglang {

namespace device::mxfp4_prefill_moe {

inline constexpr uint32_t kMaxTokens = 65536;

inline constexpr uint32_t kTileM = 256;  // 2-CTA M=256 (128 rows per CTA)
inline constexpr uint32_t kCtaM = 128;
inline constexpr uint32_t kMaxTileN = 192;
inline constexpr uint32_t kMaxHalfN = kMaxTileN / 2;  // 96 rows of B per CTA
inline constexpr uint32_t kTileK = 128;
inline constexpr uint32_t kAtomBytes = 512;              // one 128x4 UE8M0 scale atom
inline constexpr uint32_t kWeightBoxTx = 128 * 128 / 2;  // packed global bytes for 128x128 FP4 box
static_assert(kTileK == 128 && kCtaM == 128 && kMaxTileN == 192);

inline constexpr uint32_t kNumThreads = 256;
inline constexpr uint32_t kFc1EpiWgs = 2;
inline constexpr uint32_t kFc1LoadBWarps = 8;
inline constexpr uint32_t kFc1NumThreads = (4u + 4u * kFc1EpiWgs + kFc1LoadBWarps) * 32u;  // 640 (20 warps)
inline constexpr uint32_t kRouteThreads = 256;
inline constexpr uint32_t kRoutePlanThreads = 1024;
inline constexpr uint32_t kInfoDepth = 4;
inline constexpr uint32_t kStages = 7;
inline constexpr uint32_t kSmemBudget = 227 * 1024;
inline constexpr uint32_t kTmemCols = 512;
inline constexpr uint32_t kTmemSfBase = 384;  // 2 x 192 accumulator cols, then 7 x 16 = 112 SF cols (<= 512)
static_assert(2u * kMaxTileN <= kTmemSfBase && kTmemSfBase + kStages * 16u <= kTmemCols);
static_assert(kFc1LoadBWarps >= 1u && kFc1NumThreads == (4u + 4u * kFc1EpiWgs + kFc1LoadBWarps) * 32u);

template <uint32_t kNumExperts_, uint32_t kTopK_, uint32_t kHidden_, uint32_t kInter_>
struct PrefillShape {
  static constexpr uint32_t kNumExperts = kNumExperts_;
  static constexpr uint32_t kTopK = kTopK_;
  static constexpr uint32_t kHidden = kHidden_;
  static constexpr uint32_t kInter = kInter_;
  static constexpr uint32_t kTwoInter = 2u * kInter;

  static constexpr uint32_t kFc1MTiles = kTwoInter / kTileM;
  static constexpr uint32_t kFc2MTiles = kHidden / kTileM;
  static constexpr uint32_t kFc1KStages = kHidden / kTileK;
  static constexpr uint32_t kFc2KStages = kInter / kTileK;
  static constexpr uint32_t kSfChunks = kFc1KStages / 4u;
  static constexpr uint32_t kScatterIters = (kNumExperts + kRouteThreads - 1u) / kRouteThreads;

  static_assert(kNumExperts >= 1u && kNumExperts <= kRoutePlanThreads, "route_plan_kernel: 1 thread per expert");
  static_assert(kNumExperts % 4u == 0u, "route_init_kernel zeroes expert_counts in 16B vectors");
  static_assert(kTopK >= 1u && kTopK <= 32u, "top-k bounds");
  static_assert(kHidden % 512u == 0u, "WARP_SF loads 4 K-stages per 16B uint4 and FC2 uses 2-CTA M=256");
  static_assert(kInter % 128u == 0u, "FC1 uses 2-CTA M=256 (2*I) and FC2 uses K=128 stages");
  // Bounds guaranteeing route_plan_kernel's bit-packed uint64_t prefix scan never overflows up to kMaxTokens.
  static_assert(uint64_t(kMaxTokens) * kTopK + kNumExperts * 64ull < (1ull << 32));
  static_assert((uint64_t(kMaxTokens) * kTopK) / 96ull + kNumExperts < (1ull << 32));
  static_assert((uint64_t(kMaxTokens) * kTopK) / 64ull + kNumExperts < (1ull << 16));
  static_assert(kNumExperts < (1u << 16));
};

// Routing metadata emitted by route_plan_kernel (32 B; padded to 256 B in WorkspaceLayout).
struct alignas(16) RouteMeta {
  uint32_t num_tasks;
  uint32_t total_padded;
  uint32_t total_sf_atoms;
  uint32_t tot64;
  unsigned long long cursor_fc1;  // packed: head[31:0] | tail[63:32]
  unsigned long long cursor_fc2;  // packed: head[31:0] | tail[63:32]
};
static_assert(sizeof(RouteMeta) == 32);

using tcgen05 = device::ptx::TCGen05<2>;

// Compact 16-byte task descriptor emitted by route_plan_kernel in LPT order [192 -> 128 -> 64].
struct alignas(16) TaskDesc {
  uint32_t expert_id;      // 0..895
  uint32_t row_start;      // starting row in permuted act / gemm2_out (multiple of 64)
  uint32_t sf_atom_start;  // starting 128x4 atom index in act_sf (per K-group)
  uint16_t tile_n;         // 64, 128, or 192
  uint16_t valid_n;        // 1..tile_n
};
static_assert(sizeof(TaskDesc) == 16);

// 32-byte packet sent from CTA 0 scheduler warp to CTA 1 scheduler warp via DSMEM st.async.
struct alignas(16) SchedPkt {
  TaskDesc td;
  uint32_t m_tile;
  uint32_t active;  // 1 = valid work item, 0 = end-of-work sentinel
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(SchedPkt) == 32);

// Workspace byte layout for a given max_tokens ceiling (256B aligned, 64-bit offsets).
struct WorkspaceLayout {
  uint32_t max_tokens;
  uint32_t max_routes;
  uint32_t max_padded_rows;
  uint32_t max_tasks;
  uint32_t max_sf_atoms;

  size_t off_meta;
  size_t off_expert_counts;
  size_t off_expert_cursor;
  size_t off_tasks;
  size_t off_permuted_to_token;
  size_t off_act;
  size_t off_act_sf;
  size_t total_bytes;

  static SGL_DEVICE_HOST constexpr size_t align256(size_t x) {
    return (x + 255u) & ~size_t{255u};
  }

  template <class Sh>
  static SGL_DEVICE_HOST WorkspaceLayout compute(uint32_t max_tok) {
    WorkspaceLayout l{};
    l.max_tokens = max_tok;
    l.max_routes = max_tok * Sh::kTopK;
    l.max_padded_rows = max_tok * Sh::kTopK + Sh::kNumExperts * 64u;
    l.max_tasks = (max_tok * Sh::kTopK) / 64u + Sh::kNumExperts;
    l.max_sf_atoms = (max_tok * Sh::kTopK) / 96u + Sh::kNumExperts;

    size_t cur = 0;
    l.off_meta = cur;
    cur = align256(cur + sizeof(RouteMeta));
    l.off_expert_counts = cur;
    cur = align256(cur + size_t(Sh::kNumExperts) * sizeof(uint32_t));
    l.off_expert_cursor = cur;
    cur = align256(cur + size_t(Sh::kNumExperts) * sizeof(uint32_t));
    l.off_tasks = cur;
    cur = align256(cur + size_t(l.max_tasks) * sizeof(TaskDesc));
    l.off_permuted_to_token = cur;
    cur = align256(cur + size_t(l.max_padded_rows) * sizeof(int32_t));
    l.off_act = cur;
    cur = align256(cur + size_t(l.max_padded_rows) * Sh::kInter * sizeof(uint8_t));
    l.off_act_sf = cur;
    cur = align256(cur + size_t(Sh::kFc2KStages) * l.max_sf_atoms * kAtomBytes);
    l.total_bytes = cur;
    return l;
  }
};

// Contiguous token-aligned range [start, end) of flat top-k routes for histogram/scatter block b.
// tok_per_block is rounded up to a multiple of 4 so start = tok_start * kTopK is always 16B-aligned
// even for non-multiple-of-4 top-k (e.g., top_k = 6).
template <class Sh>
SGL_DEVICE_HOST void
hist_block_range(uint32_t b, uint32_t num_blocks, uint32_t num_tokens, uint32_t& start, uint32_t& end) {
  const uint32_t tok_per_block = (((num_tokens + num_blocks - 1u) / num_blocks) + 3u) & ~3u;
  const uint32_t tok_start = b * tok_per_block < num_tokens ? b * tok_per_block : num_tokens;
  const uint32_t tok_end = tok_start + tok_per_block < num_tokens ? tok_start + tok_per_block : num_tokens;
  start = tok_start * Sh::kTopK;
  end = tok_end * Sh::kTopK;
}

// Local 2-CTA and cluster PTX wrappers (self-contained across SGLang header revisions).
namespace ptx {

SGL_DEVICE uint32_t cluster_rank() {
  uint32_t r;
  asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

SGL_DEVICE uint32_t mapa_cta(const void* ptr, uint32_t rank) {
  const uint32_t local = device::ptx::to_shared(ptr);
  uint32_t res;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(res) : "r"(local), "r"(rank));
  return res;
}

SGL_DEVICE void mbar_wait_cluster(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "WAIT_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_%=;\n\t}\n" ::"r"(device::ptx::to_shared(bar)),
      "r"(parity)
      : "memory");
}

// Cluster-scope release for shared::cta/TMEM ops without emitting MEMBAR.ALL.GPU (PTX 8.6+ SM100/SM103 idiom).
SGL_DEVICE void mbar_arrive_cluster(uint32_t bar_cluster) {
  asm volatile(
      "fence.release.sync_restrict::shared::cta.cluster;\n\t"
      "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" ::"r"(bar_cluster)
      : "memory");
}

SGL_DEVICE void mbar_arrive_expect_tx_cluster(uint32_t bar_cluster, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;" ::"r"(bar_cluster),
               "r"(bytes)
               : "memory");
}

SGL_DEVICE void bar_cluster_sync_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

SGL_DEVICE void bar_cluster_sync_release() {
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

template <typename V>
SGL_DEVICE void st_async_16b_cluster(uint32_t dst_cluster, const V& value, uint32_t bar_cluster) {
  static_assert(sizeof(V) == 16);
  ulonglong2 packed;
  __builtin_memcpy(&packed, &value, sizeof(packed));
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b64 [%0], {%1, %2}, [%3];" ::"r"(dst_cluster),
               "l"(packed.x),
               "l"(packed.y),
               "r"(bar_cluster)
               : "memory");
}

SGL_DEVICE uint64_t make_evict_first_policy() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}

SGL_DEVICE void tma_load_2d_2cta(uint32_t dst, const CUtensorMap* tmap, int32_t x, int32_t y, uint32_t bar_cluster) {
  asm volatile(
      "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];" ::"r"(dst),
      "l"(tmap),
      "r"(x),
      "r"(y),
      "r"(bar_cluster)
      : "memory");
}

SGL_DEVICE void tma_load_2d_2cta_hint(
    uint32_t dst, const CUtensorMap* tmap, int32_t x, int32_t y, uint32_t bar_cluster, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], %5;" ::"r"(dst),
      "l"(tmap),
      "r"(x),
      "r"(y),
      "r"(bar_cluster),
      "l"(policy)
      : "memory");
}

SGL_DEVICE void tma_gather4_2cta(
    uint32_t dst,
    const CUtensorMap* tmap,
    int32_t x,
    int32_t r0,
    int32_t r1,
    int32_t r2,
    int32_t r3,
    uint32_t bar_cluster) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4.mbarrier::complete_tx::bytes.cta_group::2 "
      "[%0], [%1, {%2, %3, %4, %5, %6}], [%7];" ::"r"(dst),
      "l"(tmap),
      "r"(x),
      "r"(r0),
      "r"(r1),
      "r"(r2),
      "r"(r3),
      "r"(bar_cluster)
      : "memory");
}

SGL_DEVICE float tanh_approx(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

SGL_DEVICE void tcgen05_ld_16x128b_x8(uint32_t taddr, float (&r)[16]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.16x128b.x8.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
      : "=f"(r[0]),
        "=f"(r[1]),
        "=f"(r[2]),
        "=f"(r[3]),
        "=f"(r[4]),
        "=f"(r[5]),
        "=f"(r[6]),
        "=f"(r[7]),
        "=f"(r[8]),
        "=f"(r[9]),
        "=f"(r[10]),
        "=f"(r[11]),
        "=f"(r[12]),
        "=f"(r[13]),
        "=f"(r[14]),
        "=f"(r[15])
      : "r"(taddr));
}

SGL_DEVICE uint16_t cvt_ue8m0x2_rp_satfinite(float hi, float lo) {
  uint16_t res;
  asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(res) : "f"(hi), "f"(lo));
  return res;
}

SGL_DEVICE uint16_t cvt_e4m3x2_rn_satfinite(float hi, float lo) {
  uint16_t res;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(res) : "f"(hi), "f"(lo));
  return res;
}

SGL_DEVICE void tma_store_2d(const CUtensorMap* tmap, int32_t x, int32_t y, uint32_t src_smem) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%1, %2}], [%3];" ::"l"(tmap),
               "r"(x),
               "r"(y),
               "r"(src_smem)
               : "memory");
}

SGL_DEVICE void tma_store_commit() {
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

template <int N>
SGL_DEVICE void tma_store_wait_read() {
  asm volatile("cp.async.bulk.wait_group.read %0;" ::"n"(N) : "memory");
}

SGL_DEVICE void tma_store_wait_all() {
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}

}  // namespace ptx

template <uint32_t N>
struct Ring {
  uint32_t stage = 0;
  uint32_t phase = 0;
  SGL_DEVICE void advance() {
    if (++stage == N) {
      stage = 0;
      phase ^= 1u;
    }
  }
};

// ---- Step 1-4: L2-atomic 4-kernel routing chain ----------------------------------------------------------------

// Kernel 1: multi-CTA STG.128 init of expert_counts[E] = 0 and permuted_to_token[0..max_padded_rows) = -1.
template <class Sh, bool kUsePDL>
__global__ __launch_bounds__(kRouteThreads) void route_init_kernel(
    uint32_t* __restrict__ expert_counts, int32_t* __restrict__ permuted_to_token, uint32_t max_padded_rows) {
  const uint32_t tid = threadIdx.x;
  const uint32_t gtid = blockIdx.x * kRouteThreads + tid;
  const uint32_t stride = gridDim.x * kRouteThreads;

  PDLWaitPrimary<kUsePDL>();
  auto* ec = assume_global(expert_counts);
  auto* p2t = assume_global(permuted_to_token);

  if (blockIdx.x == 0u) {
    constexpr uint32_t kVecCnt4 = Sh::kNumExperts >> 2;
    for (uint32_t i = tid; i < kVecCnt4; i += kRouteThreads) {
      reinterpret_cast<uint4*>(ec)[i] = uint4{0u, 0u, 0u, 0u};
    }
  }
  const uint32_t n_vec4 = max_padded_rows >> 2;
  const uint4 neg1{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
  for (uint32_t i = gtid; i < n_vec4; i += stride) {
    reinterpret_cast<uint4*>(p2t)[i] = neg1;
  }
  const uint32_t tail_start = n_vec4 << 2;
  for (uint32_t i = tail_start + gtid; i < max_padded_rows; i += stride) {
    p2t[i] = -1;
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Kernel 2: multi-CTA LDG.128 block-privatized SMEM histogram -> L2 atomicAdd into expert_counts[E].
// When kPacked is true, topk_ids holds (expert_id << 16) | bf16(weight) and weights are unpacked to topk_weights.
template <class Sh, bool kUsePDL, bool kPacked>
__global__ __launch_bounds__(kRouteThreads) void route_hist_kernel(
    const int32_t* __restrict__ topk_ids,
    uint16_t* __restrict__ topk_weights,
    uint32_t* __restrict__ expert_counts,
    uint32_t num_tokens,
    uint32_t num_blocks,
    uint32_t expert_offset) {
  __shared__ uint32_t s_cnt[Sh::kNumExperts];
  const uint32_t tid = threadIdx.x;
  const uint32_t b = blockIdx.x;

  for (uint32_t i = tid; i < Sh::kNumExperts; i += kRouteThreads) {
    s_cnt[i] = 0u;
  }
  PDLWaitPrimary<kUsePDL>();
  __syncthreads();

  const auto* ids_g = assume_global(topk_ids);
  auto* w_g = kPacked ? assume_global(topk_weights) : nullptr;
  uint32_t start = 0;
  uint32_t end = 0;
  hist_block_range<Sh>(b, num_blocks, num_tokens, start, end);
  // start is always a multiple of 4 (16B vectorized loads, 8B weight stores); tail handles (end % 4) when kTopK % 4 !=
  // 0.
  const uint32_t vec_start = start >> 2;
  const uint32_t vec_end = end >> 2;
  for (uint32_t vi = vec_start + tid; vi < vec_end; vi += kRouteThreads) {
    AlignedVector<int32_t, 4> ids;
    ids.load(ids_g, vi);
    AlignedVector<uint16_t, 4> weights;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t raw = static_cast<uint32_t>(ids[j]);
      if constexpr (kPacked) {
        weights[j] = static_cast<uint16_t>(raw & 0xFFFFu);
      }
      const uint32_t e = (kPacked ? (raw >> 16) : raw) - expert_offset;
      if (e < Sh::kNumExperts) {
        atomicAdd(&s_cnt[e], 1u);
      }
    }
    if constexpr (kPacked) {
      weights.store(w_g, vi);
    }
  }
  if constexpr (Sh::kTopK % 4u != 0u) {
    const uint32_t tail_idx = (vec_end << 2) + tid;
    if (tail_idx < end) {
      const uint32_t raw = static_cast<uint32_t>(ids_g[tail_idx]);
      if constexpr (kPacked) {
        w_g[tail_idx] = static_cast<uint16_t>(raw & 0xFFFFu);
      }
      const uint32_t e = (kPacked ? (raw >> 16) : raw) - expert_offset;
      if (e < Sh::kNumExperts) {
        atomicAdd(&s_cnt[e], 1u);
      }
    }
  }
  __syncthreads();

  auto* ec = assume_global(expert_counts);
  for (uint32_t i = tid; i < Sh::kNumExperts; i += kRouteThreads) {
    const uint32_t c = s_cnt[i];
    if (c > 0u) {
      atomicAdd(&ec[i], c);
    }
  }
  PDLTriggerSecondary<kUsePDL>();
}

// Block-wide exclusive prefix sum for two bit-packed uint64_t lanes across 1024 threads (single __syncthreads).
SGL_DEVICE void block_excl_scan_1024_pair(
    uint64_t v0,
    uint64_t v1,
    uint32_t warp_id,
    uint32_t lane_id,
    uint64_t* s_scan0,
    uint64_t* s_scan1,
    uint64_t& out0,
    uint64_t& out1,
    uint64_t& tot0,
    uint64_t& tot1) {
  const uint64_t incl0 = warp::inclusive_sum(v0, lane_id);
  const uint64_t incl1 = warp::inclusive_sum(v1, lane_id);
  if (lane_id == 31u) {
    s_scan0[warp_id] = incl0;
    s_scan1[warp_id] = incl1;
  }
  __syncthreads();
  const uint64_t w_incl0 = warp::inclusive_sum(s_scan0[lane_id], lane_id);
  const uint64_t w_incl1 = warp::inclusive_sum(s_scan1[lane_id], lane_id);
  const int prev = warp_id > 0u ? static_cast<int>(warp_id - 1u) : 0;
  const uint64_t wp0 = warp_id > 0u ? __shfl_sync(warp::kFullMask, w_incl0, prev) : 0ull;
  const uint64_t wp1 = warp_id > 0u ? __shfl_sync(warp::kFullMask, w_incl1, prev) : 0ull;
  tot0 = __shfl_sync(warp::kFullMask, w_incl0, 31);
  tot1 = __shfl_sync(warp::kFullMask, w_incl1, 31);
  out0 = wp0 + incl0 - v0;
  out1 = wp1 + incl1 - v1;
}

// Kernel 3: 1 CTA (1024 threads, 1/expert) dynamic {64, 128, 192} tile planning + LPT TaskDesc queue.
template <class Sh, bool kUsePDL>
__global__ __launch_bounds__(kRoutePlanThreads, 1) void route_plan_kernel(
    const uint32_t* __restrict__ expert_counts,
    uint32_t* __restrict__ expert_cursor,
    TaskDesc* __restrict__ tasks,
    RouteMeta* __restrict__ meta) {
  __shared__ uint64_t s_scan0[32];
  __shared__ uint64_t s_scan1[32];
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane_id = get_lane_id();

  PDLWaitPrimary<kUsePDL>();

  const uint32_t m = (tid < Sh::kNumExperts) ? expert_counts[tid] : 0u;

  // Dynamic {64, 128, 192} tile planner.
  uint32_t n192 = 0u;
  uint32_t n128 = 0u;
  uint32_t n64 = 0u;
  if (m > 0u) {
    uint32_t r = m;
    if (r > 256u) {
      const uint32_t peel = (r - 257u) / 192u + 1u;
      n192 += peel;
      r -= peel * 192u;
    }
    if (r <= 64u) {
      n64 = 1u;
    } else if (r <= 128u) {
      n128 = 1u;
    } else if (r <= 192u) {
      n192 += 1u;
    } else {
      n128 = 2u;
    }
  }

  const uint32_t padded = n192 * 192u + n128 * 128u + n64 * 64u;
  const uint32_t sf_atoms = n192 * 2u + n128 + n64;

  const uint32_t nt = n192 + n128 + n64;
  const bool is_multi = (nt >= 2u);

  // Bit-packed 6-way exclusive scan in one __syncthreads:
  //   v0 = padded[31:0] | sf_atoms[63:32] (max totals <= 1.11M and <= 11.8K at T=65536)
  //   v1 = multi[15:0] | n192[31:16] | n128[47:32] | n64[63:48] (max totals <= 17.3K, 896, 896, 896 < 2^16)
  const uint64_t v0 = uint64_t(padded) | (uint64_t(sf_atoms) << 32);
  const uint64_t v1 = uint64_t(is_multi ? nt : 0u) | (uint64_t(!is_multi ? n192 : 0u) << 16) |
                      (uint64_t(!is_multi ? n128 : 0u) << 32) | (uint64_t(!is_multi ? n64 : 0u) << 48);
  uint64_t out0 = 0ull, out1 = 0ull, tot0 = 0ull, tot1 = 0ull;
  block_excl_scan_1024_pair(v0, v1, warp_id, lane_id, s_scan0, s_scan1, out0, out1, tot0, tot1);

  const uint32_t row_base = static_cast<uint32_t>(out0);
  const uint32_t sf_base = static_cast<uint32_t>(out0 >> 32);
  const uint32_t total_padded = static_cast<uint32_t>(tot0);
  const uint32_t total_sf = static_cast<uint32_t>(tot0 >> 32);

  const uint32_t off_multi = static_cast<uint32_t>(out1 & 0xFFFFu);
  const uint32_t off192 = static_cast<uint32_t>((out1 >> 16) & 0xFFFFu);
  const uint32_t off128 = static_cast<uint32_t>((out1 >> 32) & 0xFFFFu);
  const uint32_t off64 = static_cast<uint32_t>((out1 >> 48) & 0xFFFFu);
  const uint32_t tot_multi = static_cast<uint32_t>(tot1 & 0xFFFFu);
  const uint32_t tot192 = static_cast<uint32_t>((tot1 >> 16) & 0xFFFFu);
  const uint32_t tot128 = static_cast<uint32_t>((tot1 >> 32) & 0xFFFFu);
  const uint32_t tot64 = static_cast<uint32_t>((tot1 >> 48) & 0xFFFFu);

  if (tid < Sh::kNumExperts) {
    expert_cursor[tid] = row_base;

    // Emit TaskDesc queue in expert-contiguous LPT order:
    // [multi-tile experts (all tiles of e contiguous)] -> [single 192] -> [single 128] -> [single 64].
    if (m > 0u) {
      uint32_t row = row_base;
      uint32_t sfa = sf_base;
      uint32_t rem = m;
      uint32_t cur =
          is_multi ? off_multi : (tot_multi + (n192 ? off192 : (n128 ? (tot192 + off128) : (tot192 + tot128 + off64))));
      for (uint32_t i = 0; i < n192; ++i) {
        const uint32_t v = min(192u, rem);
        tasks[cur++] = TaskDesc{tid, row, sfa, 192u, static_cast<uint16_t>(v)};
        row += 192u;
        sfa += 2u;
        rem -= v;
      }
      for (uint32_t i = 0; i < n128; ++i) {
        const uint32_t v = min(128u, rem);
        tasks[cur++] = TaskDesc{tid, row, sfa, 128u, static_cast<uint16_t>(v)};
        row += 128u;
        sfa += 1u;
        rem -= v;
      }
      for (uint32_t i = 0; i < n64; ++i) {
        const uint32_t v = min(64u, rem);
        tasks[cur++] = TaskDesc{tid, row, sfa, 64u, static_cast<uint16_t>(v)};
        row += 64u;
        sfa += 1u;
        rem -= v;
      }
    }
  }

  if (tid == 0u) {
    meta->num_tasks = tot_multi + tot192 + tot128 + tot64;
    meta->total_padded = total_padded;
    meta->total_sf_atoms = total_sf;
    meta->tot64 = tot64;
    meta->cursor_fc1 = 0ull;
    meta->cursor_fc2 = 0ull;
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Kernel 4: multi-CTA block-aggregated L2-atomic scatter (1 L2 atomicAdd/non-zero expert/CTA + scalar SMEM scatter).
// Phase 1 reads external topk_ids only, overlapping route_plan_kernel's tail before PDLWaitPrimary.
template <class Sh, bool kUsePDL, bool kPacked>
__global__ __launch_bounds__(kRouteThreads) void route_scatter_kernel(
    const int32_t* __restrict__ topk_ids,
    uint32_t* __restrict__ expert_cursor,
    int32_t* __restrict__ permuted_to_token,
    int32_t* __restrict__ expanded_to_permuted,
    uint32_t num_tokens,
    uint32_t num_blocks,
    uint32_t expert_offset) {
  __shared__ uint32_t s_cnt[Sh::kNumExperts];
  const uint32_t tid = threadIdx.x;
  const uint32_t b = blockIdx.x;

  // Phase 1: zero SMEM s_cnt[E] and tally this CTA's [start, end) with LDG.128.
  for (uint32_t i = tid; i < Sh::kNumExperts; i += kRouteThreads) {
    s_cnt[i] = 0u;
  }
  __syncthreads();

  const auto* ids_g = assume_global(topk_ids);
  uint32_t start = 0;
  uint32_t end = 0;
  hist_block_range<Sh>(b, num_blocks, num_tokens, start, end);

  const uint32_t vec_start = start >> 2;
  const uint32_t vec_end = end >> 2;
  for (uint32_t vi = vec_start + tid; vi < vec_end; vi += kRouteThreads) {
    AlignedVector<int32_t, 4> ids;
    ids.load(ids_g, vi);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t raw = static_cast<uint32_t>(ids[j]);
      const uint32_t e = (kPacked ? (raw >> 16) : raw) - expert_offset;
      if (e < Sh::kNumExperts) {
        atomicAdd(&s_cnt[e], 1u);
      }
    }
  }
  if constexpr (Sh::kTopK % 4u != 0u) {
    const uint32_t tail_idx = (vec_end << 2) + tid;
    if (tail_idx < end) {
      const uint32_t raw = static_cast<uint32_t>(ids_g[tail_idx]);
      const uint32_t e = (kPacked ? (raw >> 16) : raw) - expert_offset;
      if (e < Sh::kNumExperts) {
        atomicAdd(&s_cnt[e], 1u);
      }
    }
  }

  // Wait for route_plan_kernel to publish expert_cursor[E] before Phase 2; syncs Phase 1 SMEM writes.
  PDLWaitPrimary<kUsePDL>();
  __syncthreads();

  // Phase 2: 1 returning L2 ATOMG per non-zero expert per CTA (unrolled across ceil(E / kRouteThreads)).
  constexpr uint32_t kIters = Sh::kScatterIters;
  auto* ec = assume_global(expert_cursor);
  uint32_t cnt_val[kIters];
  uint32_t base_res[kIters];
#pragma unroll
  for (uint32_t iter = 0u; iter < kIters; ++iter) {
    const uint32_t e = tid + iter * kRouteThreads;
    cnt_val[iter] = (e < Sh::kNumExperts) ? s_cnt[e] : 0u;
    base_res[iter] = 0u;
  }
#pragma unroll
  for (uint32_t iter = 0u; iter < kIters; ++iter) {
    if (cnt_val[iter] > 0u) {
      const uint32_t e = tid + iter * kRouteThreads;
      base_res[iter] = atomicAdd(&ec[e], cnt_val[iter]);
    }
  }
#pragma unroll
  for (uint32_t iter = 0u; iter < kIters; ++iter) {
    if (cnt_val[iter] > 0u) {
      const uint32_t e = tid + iter * kRouteThreads;
      s_cnt[e] = base_res[iter];
    }
  }
  __syncthreads();

  // Phase 3: local scatter via SMEM s_cnt[e] (zero L2 atomics, zero warp serial turns).
  auto* p2t = assume_global(permuted_to_token);
  auto* e2p = assume_global(expanded_to_permuted);
  for (uint32_t chunk = start; chunk < end; chunk += kRouteThreads) {
    const uint32_t idx = chunk + tid;
    if (idx < end) {
      const uint32_t raw = static_cast<uint32_t>(ids_g[idx]);
      const uint32_t e = (kPacked ? (raw >> 16) : raw) - expert_offset;
      if (e < Sh::kNumExperts) {
        const uint32_t perm_pos = atomicAdd(&s_cnt[e], 1u);
        e2p[idx] = static_cast<int32_t>(perm_pos);
        p2t[perm_pos] = static_cast<int32_t>(idx / Sh::kTopK);
      } else {
        e2p[idx] = -1;
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// ---- Step 5: 2-CTA Persistent FC1 (MXFP4 W13 x MXFP8 X -> SiTU -> MXFP8 act + 128x4 act_sf) --------------------

// Warp roles for FC1 (20 warps: MMA placed on warp 19 for SMSP issue priority; Load-B #7 takes warp 1).
enum Fc1Role {
  FC1_WARP_TMA = 0,
  FC1_WARP_LOAD_B_LAST = 1,
  FC1_WARP_SCHED = 2,
  FC1_WARP_SF = 3,
  FC1_WARP_EPI_START = 4,
  FC1_WARP_LOAD_B_START = 4 + 4 * kFc1EpiWgs,  // 12
  FC1_WARP_MMA = kFc1NumThreads / 32u - 1u,    // 19
};

// Warp roles for FC2 (8 warps).
enum Fc2Role {
  FC2_WARP_TMA = 0,
  FC2_WARP_MMA = 1,
  FC2_WARP_SCHED = 2,
  FC2_WARP_EPI_START = 4,
};
static_assert(FC1_WARP_EPI_START % 4u == 0u && FC2_WARP_EPI_START % 4u == 0u);

// Named barrier for FC2's 4 epilogue warps (FC1 uses per-WG barriers 1..6).
enum EpiBar {
  BAR_EPI_ALL = 3,
};

struct Fc1Params {
  const uint8_t* __restrict__ x_sf;               // [T, 112] UE8M0
  const int32_t* __restrict__ permuted_to_token;  // [max_padded_rows], -1 for padding
  const TaskDesc* __restrict__ tasks;             // [max_tasks]
  RouteMeta* __restrict__ meta;                   // [1]
  uint8_t* __restrict__ act;                      // [max_padded_rows, 3072] FP8 E4M3
  uint8_t* __restrict__ act_sf;                   // [24, max_sf_atoms, 512] UE8M0 128x4 atoms
  uint32_t max_sf_atoms;
};

template <bool kCacheXsf, uint32_t kFc1Stages, uint32_t kFc1KStages>
struct Fc1SlotStorage {
  static constexpr uint32_t kABoxBytes = kCtaM * kTileK;      // 16384 B
  static constexpr uint32_t kBBoxBytes = kMaxHalfN * kTileK;  // 12288 B
  static constexpr uint32_t kSlotBytes = 30720u;              // 16384 + 12288 + 512 + 1024 + 512 pad (1024B mult)
  static_assert(kSlotBytes % 1024 == 0);
  static_assert(kABoxBytes + kBBoxBytes + 3u * kAtomBytes <= kSlotBytes);

  uint8_t slots[kFc1Stages][kSlotBytes];

  SGL_DEVICE uint8_t* a(uint32_t s) {
    return slots[s];
  }
  SGL_DEVICE uint8_t* b(uint32_t s) {
    return slots[s] + kABoxBytes;
  }
  SGL_DEVICE uint8_t* sfa(uint32_t s) {
    return slots[s] + kABoxBytes + kBBoxBytes;
  }
  SGL_DEVICE uint8_t* sfb(uint32_t s, uint32_t /*st*/) {
    return slots[s] + kABoxBytes + kBBoxBytes + kAtomBytes;
  }
};

template <uint32_t kFc1Stages, uint32_t kFc1KStages>
struct Fc1SlotStorage<true, kFc1Stages, kFc1KStages> {
  static constexpr uint32_t kABoxBytes = kCtaM * kTileK;           // 16384 B
  static constexpr uint32_t kBBoxBytes = kMaxHalfN * kTileK;       // 12288 B
  static constexpr uint32_t kSlotBytes = kABoxBytes + kBBoxBytes;  // 28672 B (1024B mult)
  static_assert(kSlotBytes % 1024 == 0);

  uint8_t slots[kFc1Stages][kSlotBytes];
  alignas(128) uint8_t sfa_cached[kFc1Stages][kAtomBytes];
  alignas(128) uint8_t s_xsf[kFc1KStages][2u * kAtomBytes];  // persistent K-stage SFB cache

  SGL_DEVICE uint8_t* a(uint32_t s) {
    return slots[s];
  }
  SGL_DEVICE uint8_t* b(uint32_t s) {
    return slots[s] + kABoxBytes;
  }
  SGL_DEVICE uint8_t* sfa(uint32_t s) {
    return sfa_cached[s];
  }
  SGL_DEVICE uint8_t* sfb(uint32_t /*s*/, uint32_t st) {
    return s_xsf[st];
  }
};

template <bool kCacheXsf, uint32_t kFc1Stages, uint32_t kFc1KStages>
struct Fc1Smem : Fc1SlotStorage<kCacheXsf, kFc1Stages, kFc1KStages> {
  struct Info {
    TaskDesc td;
    uint32_t m_tile;
    uint32_t active;
    int32_t tok[kMaxTileN];
  };

  alignas(16) uint8_t epi_act[kFc1EpiWgs][32 * 64];  // 2 WGs x 32 tokens x 64 ch (64B swizzled) = 4 KiB
  alignas(16) float epi_amax[kFc1EpiWgs][4][4][8];   // [wg][q][tg][k] = 1 KiB
  alignas(16) uint8_t epi_sf[kFc1EpiWgs][2][32];     // [wg][blk][tok] = 128 B
  Info info[kInfoDepth];
  SchedPkt sched_pkt[kInfoDepth];
  uint64_t full[kFc1Stages];
  uint64_t empty[kFc1Stages];
  uint64_t tmem_full[2];
  uint64_t tmem_empty[2];
  uint64_t info_full[kInfoDepth];
  uint64_t info_empty[kInfoDepth];
  uint64_t sched_full[kInfoDepth];
  uint64_t sched_empty[kInfoDepth];
  uint32_t tmem_base;
};

template <uint32_t kFc1KStages>
constexpr uint32_t fc1_cache_xsf_stages() {
  for (uint32_t s = kStages; s >= 2u; --s) {
    if (s <= kFc1KStages && (s == 7u   ? (sizeof(Fc1Smem<true, 7u, kFc1KStages>) + 1024u <= kSmemBudget)
                             : s == 6u ? (sizeof(Fc1Smem<true, 6u, kFc1KStages>) + 1024u <= kSmemBudget)
                             : s == 5u ? (sizeof(Fc1Smem<true, 5u, kFc1KStages>) + 1024u <= kSmemBudget)
                             : s == 4u ? (sizeof(Fc1Smem<true, 4u, kFc1KStages>) + 1024u <= kSmemBudget)
                             : s == 3u ? (sizeof(Fc1Smem<true, 3u, kFc1KStages>) + 1024u <= kSmemBudget)
                                       : (sizeof(Fc1Smem<true, 2u, kFc1KStages>) + 1024u <= kSmemBudget))) {
      return s;
    }
  }
  return 0u;
}

template <class Sh, bool kUsePDL, uint32_t kMChunk, bool kCacheXsf, uint32_t kFc1Stages, auto kAct>
__global__ __launch_bounds__(kFc1NumThreads, 1) void fc1_mxfp4_mxfp8_act(
    const __grid_constant__ CUtensorMap tmap_w13,
    const __grid_constant__ CUtensorMap tmap_w13_sf,
    const __grid_constant__ CUtensorMap tmap_x,
    const Fc1Params p) {
  constexpr uint32_t kHidden = Sh::kHidden;
  constexpr uint32_t kInter = Sh::kInter;
  constexpr uint32_t kTwoInter = Sh::kTwoInter;
  constexpr uint32_t kFc1MTiles = Sh::kFc1MTiles;
  constexpr uint32_t kFc1KStages = Sh::kFc1KStages;
  static_assert(kFc1MTiles % kMChunk == 0u);
  static_assert(!kCacheXsf || (kMChunk > 1u && kFc1Stages <= kFc1KStages));
  static_assert(2u * kMaxTileN <= kTmemSfBase && kTmemSfBase + kFc1Stages * 16u <= kTmemCols);
  using Desc = device::ptx::TCGen05Common;
  using Smem = Fc1Smem<kCacheXsf, kFc1Stages, kFc1KStages>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  Smem& smem = *reinterpret_cast<Smem*>(smem_raw + ((1024u - (device::ptx::to_shared(smem_raw) & 1023u)) & 1023u));

  const uint32_t warp_id = __shfl_sync(warp::kFullMask, threadIdx.x >> 5, 0);
  const uint32_t lane_id = get_lane_id();
  const uint32_t cta_rank = __shfl_sync(warp::kFullMask, ptx::cluster_rank(), 0);
  const uint32_t cluster_id = blockIdx.x >> 1;
  const uint32_t num_clusters = gridDim.x >> 1;

  // Prologue: TMEM alloc (both CTAs), mbarrier init, tensormap prefetch.
  if (warp_id == 3u) {
    tcgen05::alloc(&smem.tmem_base, kTmemCols);
    tcgen05::relinquish_alloc_permit();
    tcgen05::fence_before_thread_sync();
  } else if (warp_id == 1u && lane_id == 0u) {
    for (uint32_t s = 0; s < kFc1Stages; ++s) {
      device::ptx::mbar_init(&smem.full[s], 4u + 2u * kFc1LoadBWarps);  // 2 TMA + 2*8 LoadB + 2 SF
      device::ptx::mbar_init(&smem.empty[s], 1u);                       // CTA0 MMA commit_multicast(0x3)
    }
    for (uint32_t i = 0; i < 2u; ++i) {
      device::ptx::mbar_init(&smem.tmem_full[i], 1u);                // CTA0 MMA commit_multicast(0x3)
      device::ptx::mbar_init(&smem.tmem_empty[i], 8u * kFc1EpiWgs);  // 4*kFc1EpiWgs epi warps x 2 CTAs
    }
    for (uint32_t i = 0; i < kInfoDepth; ++i) {
      device::ptx::mbar_init(&smem.info_full[i], 1u);
      device::ptx::mbar_init(&smem.info_empty[i], (cta_rank == 0u ? 3u : 2u) + kFc1EpiWgs + kFc1LoadBWarps);
      device::ptx::mbar_init(&smem.sched_full[i], 1u);
      device::ptx::mbar_init(&smem.sched_empty[i], 1u);
    }
    device::ptx::fence_barrier_init();
  } else if (warp_id == 0u && lane_id == 0u) {
    device::ptx::prefetch_tensormap(&tmap_w13);
    device::ptx::prefetch_tensormap(&tmap_w13_sf);
    device::ptx::prefetch_tensormap(&tmap_x);
  }

  PDLWaitPrimary<kUsePDL>();
  ptx::bar_cluster_sync_release();
  tcgen05::fence_after_thread_sync();
  constexpr uint32_t kChunksPerTask = kFc1MTiles / kMChunk;
  const uint32_t tmem_base = smem.tmem_base;
  const uint32_t num_tasks = p.meta->num_tasks;
  const uint32_t total_work = num_tasks * kChunksPerTask;

  if (warp_id == FC1_WARP_TMA) {
    const uint64_t evict_first = ptx::make_evict_first_policy();
    Ring<kFc1Stages> ring;
    Ring<kInfoDepth> iring;
    while (true) {
      device::ptx::mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
      const auto& inf = smem.info[iring.stage];
      if (inf.active == 0u) break;
      const uint32_t e = inf.td.expert_id;
      const uint32_t m_tile_base = inf.m_tile;
      __syncwarp();
      if (lane_id == 0u) {
        device::ptx::mbar_arrive(&smem.info_empty[iring.stage]);
      }
      iring.advance();
      const uint32_t tx_bytes = kWeightBoxTx + kAtomBytes;

      for (uint32_t m_sub = 0; m_sub < kMChunk; ++m_sub) {
        const uint32_t m_tile = m_tile_base + m_sub;
        const uint32_t m_128 = m_tile * 2u + cta_rank;
        const int32_t y_w = static_cast<int32_t>(e * kTwoInter + m_128 * kCtaM);
        const int32_t y_sf_base = static_cast<int32_t>((e * (kTwoInter / kCtaM) + m_128) * kFc1KStages);

        for (uint32_t st = 0; st < kFc1KStages; ++st) {
          ptx::mbar_wait_cluster(&smem.empty[ring.stage], ring.phase ^ 1u);
          __syncwarp();
          if (warp::elect_one_lane()) {
            const uint32_t bar0 = ptx::mapa_cta(&smem.full[ring.stage], 0u);
            const uint32_t a_dst = device::ptx::to_shared(smem.a(ring.stage));
            const uint32_t sfa_dst = device::ptx::to_shared(smem.sfa(ring.stage));
            const int32_t x_coord = static_cast<int32_t>(st * kTileK);

            ptx::mbar_arrive_expect_tx_cluster(bar0, tx_bytes);
            ptx::tma_load_2d_2cta_hint(a_dst, &tmap_w13, x_coord, y_w, bar0, evict_first);
            ptx::tma_load_2d_2cta_hint(
                sfa_dst, &tmap_w13_sf, 0, y_sf_base + static_cast<int32_t>(st), bar0, evict_first);
          }
          __syncwarp();
          ring.advance();
        }
      }
    }
  } else if (warp_id == FC1_WARP_SCHED) {
    Ring<kInfoDepth> iring;
    // Adaptive dual-pool head/tail scheduling: cold clusters pull 64-tile tail while hot clusters pull head.
    const uint32_t tot64 = p.meta->tot64;
    const bool enable_dp = (num_tasks > 0u) && (tot64 * 10u >= num_tasks) && (tot64 * 10u < 9u * num_tasks);
    const uint32_t k_cold =
        enable_dp ? min(num_clusters, min(48u, max(20u, (11u * num_clusters * tot64) / (10u * num_tasks)))) : 0u;
    const bool is_cold = (cluster_id >= num_clusters - k_cold);
    const unsigned long long inc = is_cold ? (1ull << 32) : 1ull;
    while (true) {
      SchedPkt pkt{};
      if (cta_rank == 0u) {
        if (warp::elect_one_lane()) {
          const uint64_t old = atomicAdd(&p.meta->cursor_fc1, inc);
          const uint32_t old_head = static_cast<uint32_t>(old & 0xFFFFFFFFull);
          const uint32_t old_tail = static_cast<uint32_t>(old >> 32);
          if (old_head + old_tail < total_work) {
            const uint32_t work = is_cold ? (total_work - 1u - old_tail) : old_head;
            const uint32_t task_id = work / kChunksPerTask;
            const uint32_t m_tile = (work % kChunksPerTask) * kMChunk;
            pkt.td = p.tasks[task_id];
            pkt.m_tile = m_tile;
            pkt.active = 1u;
          } else {
            pkt.active = 0u;
          }
          // Send SchedPkt to CTA 1 via DSMEM st.async.
          ptx::mbar_wait_cluster(&smem.sched_empty[iring.stage], iring.phase ^ 1u);
          const uint32_t remote_bar = ptx::mapa_cta(&smem.sched_full[iring.stage], 1u);
          const uint32_t remote_pkt = ptx::mapa_cta(&smem.sched_pkt[iring.stage], 1u);
          const uint4 hi{pkt.m_tile, pkt.active, 0u, 0u};
          ptx::mbar_arrive_expect_tx_cluster(remote_bar, sizeof(SchedPkt));
          ptx::st_async_16b_cluster(remote_pkt, pkt.td, remote_bar);
          ptx::st_async_16b_cluster(remote_pkt + 16u, hi, remote_bar);
          smem.sched_pkt[iring.stage].td = pkt.td;
          smem.sched_pkt[iring.stage].m_tile = pkt.m_tile;
          smem.sched_pkt[iring.stage].active = pkt.active;
        }
        __syncwarp();
        pkt = smem.sched_pkt[iring.stage];
      } else {
        ptx::mbar_wait_cluster(&smem.sched_full[iring.stage], iring.phase);
        pkt = smem.sched_pkt[iring.stage];
        __syncwarp();
        if (lane_id == 0u) {
          ptx::mbar_arrive_cluster(ptx::mapa_cta(&smem.sched_empty[iring.stage], 0u));
        }
      }

      device::ptx::mbar_wait_parity(&smem.info_empty[iring.stage], iring.phase ^ 1u);
      auto& inf = smem.info[iring.stage];
      if (lane_id == 0u) {
        inf.td = pkt.td;
        inf.m_tile = pkt.m_tile;
        inf.active = pkt.active;
      }
      if (pkt.active != 0u) {
        const uint32_t tile_n = pkt.td.tile_n;
        const uint32_t row_start = pkt.td.row_start;
        for (uint32_t i = lane_id; i < tile_n; i += 32u) {
          inf.tok[i] = p.permuted_to_token[row_start + i];
        }
      }
      __syncwarp();
      if (lane_id == 0u) {
        device::ptx::mbar_arrive(&smem.info_full[iring.stage]);
      }
      iring.advance();
      if (pkt.active == 0u) break;
    }
  } else if (warp_id == FC1_WARP_SF) {
    // Single SF warp with coalesced uint4 (STS.128) + uint2 (STS.64) SMEM writes into 128x4 atoms.
    Ring<kFc1Stages> ring;
    Ring<kInfoDepth> iring;
    while (true) {
      device::ptx::mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
      const auto& inf = smem.info[iring.stage];
      if (inf.active == 0u) break;
      const uint32_t tile_n = inf.td.tile_n;
      const uint32_t num_sub = tile_n >> 5;  // 2, 4, or 6 groups of 32 tokens
      int32_t tok[6];
#pragma unroll
      for (uint32_t g = 0; g < 6u; ++g) {
        tok[g] = (g < num_sub) ? inf.tok[(g << 5) + lane_id] : -1;
      }
      __syncwarp();
      if (lane_id == 0u) {
        device::ptx::mbar_arrive(&smem.info_empty[iring.stage]);
      }
      iring.advance();

      if constexpr (kCacheXsf) {
        // m_sub == 0: populate persistent smem.s_xsf[0..27] pipelined stage-by-stage (explicit sf0/sf1 ping-pong).
        AlignedVector<uint32_t, 4> sf0[6], sf1[6];
        auto load_chunk = [&](AlignedVector<uint32_t, 4>(&dst)[6], uint32_t ch_idx) {
#pragma unroll
          for (uint32_t g = 0; g < 6u; ++g) {
            if (g < num_sub && tok[g] >= 0) {
              dst[g].load(p.x_sf + size_t(tok[g]) * (kHidden / 32u), ch_idx);
            } else {
              dst[g].fill(0u);
            }
          }
        };
        uint8_t* xsf_dst = smem.sfb(0u, 0u) + lane_id * 16u;
        auto store_chunk = [&](const AlignedVector<uint32_t, 4>(&src)[6]) {
#pragma unroll
          for (uint32_t sub = 0; sub < 4u; ++sub) {
            ptx::mbar_wait_cluster(&smem.empty[ring.stage], ring.phase ^ 1u);
            if (num_sub >= 4u) {
              *reinterpret_cast<uint4*>(xsf_dst) = make_uint4(src[0][sub], src[1][sub], src[2][sub], src[3][sub]);
              if (num_sub == 6u) {
                *reinterpret_cast<uint2*>(xsf_dst + kAtomBytes) = make_uint2(src[4][sub], src[5][sub]);
              }
            } else {
              *reinterpret_cast<uint2*>(xsf_dst) = make_uint2(src[0][sub], src[1][sub]);
            }
            xsf_dst += 2u * kAtomBytes;
            device::ptx::fence_proxy_async_shared();
            __syncwarp();
            if (lane_id == 0u) {
              ptx::mbar_arrive_cluster(ptx::mapa_cta(&smem.full[ring.stage], 0u));
            }
            ring.advance();
          }
        };
        constexpr uint32_t kSfChunks = Sh::kSfChunks;
        load_chunk(sf0, 0u);
#pragma unroll 1
        for (uint32_t ch = 0u; ch < kSfChunks; ++ch) {
          const bool is_even = (ch & 1u) == 0u;
          if (ch + 1u < kSfChunks) {
            load_chunk(is_even ? sf1 : sf0, ch + 1u);
          }
          store_chunk(is_even ? sf0 : sf1);
        }

        // m_sub = 1..kMChunk-1: reuse cached smem.s_xsf with zero LDG/STS while staying locked to ring empty->full.
        constexpr uint32_t kSkipStages = (kMChunk - 1u) * kFc1KStages;
#pragma unroll 1
        for (uint32_t s = 0; s < kSkipStages; ++s) {
          ptx::mbar_wait_cluster(&smem.empty[ring.stage], ring.phase ^ 1u);
          __syncwarp();
          if (lane_id == 0u) {
            ptx::mbar_arrive_cluster(ptx::mapa_cta(&smem.full[ring.stage], 0u));
          }
          ring.advance();
        }
      } else {
        // 28 K-stages = 7 chunks of 4 stages (software-pipelined double-buffered 16B x_sf LDG).
        constexpr uint32_t kSfChunks = kFc1KStages / 4u;  // 7
        for (uint32_t m_sub = 0; m_sub < kMChunk; ++m_sub) {
          AlignedVector<uint32_t, 4> sf_buf[2][6];
#pragma unroll
          for (uint32_t g = 0; g < 6u; ++g) {
            if (g < num_sub && tok[g] >= 0) {
              sf_buf[0][g].load(p.x_sf + size_t(tok[g]) * (kHidden / 32u), 0u);
            } else {
              sf_buf[0][g].fill(0u);
            }
          }
          for (uint32_t ch = 0; ch < kSfChunks; ++ch) {
            const uint32_t cur = ch & 1u;
            const uint32_t nxt = cur ^ 1u;
            if (ch + 1u < kSfChunks) {
#pragma unroll
              for (uint32_t g = 0; g < 6u; ++g) {
                if (g < num_sub && tok[g] >= 0) {
                  sf_buf[nxt][g].load(p.x_sf + size_t(tok[g]) * (kHidden / 32u), ch + 1u);
                } else {
                  sf_buf[nxt][g].fill(0u);
                }
              }
            }
#pragma unroll
            for (uint32_t sub = 0; sub < 4u; ++sub) {
              ptx::mbar_wait_cluster(&smem.empty[ring.stage], ring.phase ^ 1u);
              uint8_t* dst_sfb = smem.sfb(ring.stage, 0u);
              if (num_sub >= 4u) {
                *reinterpret_cast<uint4*>(dst_sfb + lane_id * 16u) =
                    make_uint4(sf_buf[cur][0][sub], sf_buf[cur][1][sub], sf_buf[cur][2][sub], sf_buf[cur][3][sub]);
                if (num_sub == 6u) {
                  *reinterpret_cast<uint2*>(dst_sfb + kAtomBytes + lane_id * 16u) =
                      make_uint2(sf_buf[cur][4][sub], sf_buf[cur][5][sub]);
                }
              } else {
                *reinterpret_cast<uint2*>(dst_sfb + lane_id * 16u) =
                    make_uint2(sf_buf[cur][0][sub], sf_buf[cur][1][sub]);
              }
              device::ptx::fence_proxy_async_shared();
              __syncwarp();
              if (lane_id == 0u) {
                ptx::mbar_arrive_cluster(ptx::mapa_cta(&smem.full[ring.stage], 0u));
              }
              ring.advance();
            }
          }
        }
      }
    }
  } else if (warp_id == FC1_WARP_MMA) {
    // Only CTA 0 issues 2-CTA tcgen05.cp, tcgen05.mma, and commit_multicast.
    if (cta_rank == 0u) {
      Ring<kFc1Stages> ring;
      Ring<kInfoDepth> iring;
      Ring<2> acc;
      Desc::MxInstrDesc idesc_base{};
      idesc_base.a_format = 5;      // E2M1
      idesc_base.b_format = 0;      // E4M3
      idesc_base.scale_format = 1;  // UE8M0
      idesc_base.m_dim = kTileM >> 4;

      while (true) {
        device::ptx::mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
        const auto& inf = smem.info[iring.stage];
        if (inf.active == 0u) break;
        const uint32_t tile_n = inf.td.tile_n;
        __syncwarp();
        if (lane_id == 0u) {
          device::ptx::mbar_arrive(&smem.info_empty[iring.stage]);
        }
        iring.advance();

        Desc::MxInstrDesc idesc = idesc_base;
        idesc.n_dim = tile_n >> 3;
        const bool two_sfb = (tile_n == 192u);

        for (uint32_t m_sub = 0; m_sub < kMChunk; ++m_sub) {
          ptx::mbar_wait_cluster(&smem.tmem_empty[acc.stage], acc.phase ^ 1u);
          tcgen05::fence_after_thread_sync();
          const uint32_t taddr_d = tmem_base + acc.stage * kMaxTileN;

          for (uint32_t st = 0; st < kFc1KStages; ++st) {
            ptx::mbar_wait_cluster(&smem.full[ring.stage], ring.phase);
            tcgen05::fence_after_thread_sync();
            if (warp::elect_one_lane()) {
              const uint32_t sfa_col = tmem_base + kTmemSfBase + ring.stage * 16u;
              const uint32_t sfb_col = sfa_col + 8u;
              const uint8_t* sfb_ptr = smem.sfb(ring.stage, st);
              tcgen05::cp_32x128b_warpx4(sfa_col, Desc::make_desc_sf_chunk(smem.sfa(ring.stage)).bits);
              tcgen05::cp_32x128b_warpx4(sfb_col, Desc::make_desc_sf_chunk(sfb_ptr).bits);
              if (two_sfb) {
                tcgen05::cp_32x128b_warpx4(sfb_col + 4u, Desc::make_desc_sf_chunk(sfb_ptr + kAtomBytes).bits);
              }
              const auto a0 = Desc::make_desc_kmajor_sw128(smem.a(ring.stage));
              const auto b0 = Desc::make_desc_kmajor_sw128(smem.b(ring.stage));
#pragma unroll
              for (uint32_t kk = 0; kk < 4u; ++kk) {
                const auto a = a0.advance_bytes(kk * 32u);
                const auto b = b0.advance_bytes(kk * 32u);
                tcgen05::mma_mxf8_ss(
                    taddr_d, a.bits, b.bits, idesc.with_sf_id(kk).bits, sfa_col, sfb_col, (st | kk) != 0u);
              }
              tcgen05::commit_multicast(&smem.empty[ring.stage], 0x3u);
            }
            ring.advance();
          }
          if (warp::elect_one_lane()) {
            tcgen05::commit_multicast(&smem.tmem_full[acc.stage], 0x3u);
          }
          acc.advance();
        }
      }
    }
  } else if (warp_id >= FC1_WARP_EPI_START && warp_id < FC1_WARP_LOAD_B_START) {
    // 2-WG (8 epilogue warps 0..7): zero-SHFL-pairing 2x tcgen05.ld.16x128b.x8 + 3x shfl_xor(4,8,16) amax +
    // SM103 cvt.rp.satfinite.ue8m0x2 + cvt.rn.satfinite.e4m3x2 + 64B-swizzled STS.U16 + STG.128 + STG.U16.
    const uint32_t epi_w = warp_id - FC1_WARP_EPI_START;
    const uint32_t wg = epi_w >> 2;    // 0 or 1
    const uint32_t q = epi_w & 3u;     // 0..3 (matches TMEM quadrant warp_id % 4)
    const uint32_t blk = q >> 1;       // 0 or 1 (32-channel MXFP8 quant block)
    const uint32_t tg = lane_id & 3u;  // 0..3 (token offset within 4-token quad)
    const uint32_t cp = lane_id >> 2;  // 0..7 (adjacent channel pair ch0, ch0+1)
    const uint32_t ch0 = 16u * q + (cp << 1);
    const uint32_t epi_tid = (q << 5) + lane_id;
    const uint32_t flush_row = epi_tid >> 2;  // 0..31 (all 32 tokens in 1 wave!)
    const uint32_t flush_v16 = epi_tid & 3u;  // 0..3 (4 x 16B = 64B row)
    const uint32_t bar_pair = 1u + wg * 3u + blk;
    const uint32_t bar_all = 3u + wg * 3u;

    Ring<2> acc;
    Ring<kInfoDepth> iring;
    while (true) {
      device::ptx::mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
      const auto& inf = smem.info[iring.stage];
      const uint32_t active = inf.active;
      const TaskDesc td = inf.td;
      const uint32_t m_tile_base = inf.m_tile;
      device::ptx::bar_sync(bar_all, 128u);
      if (q == 0u && lane_id == 0u) {
        device::ptx::mbar_arrive(&smem.info_empty[iring.stage]);
      }
      iring.advance();
      if (active == 0u) break;

      const uint32_t valid_subs = (td.valid_n + 31u) >> 5;  // 1..6 subs of 32 tokens
      uint32_t my_last_valid_sub = 99u;
      for (uint32_t s = wg; s < valid_subs; s += kFc1EpiWgs) {
        my_last_valid_sub = s;
      }

      for (uint32_t m_sub = 0; m_sub < kMChunk; ++m_sub) {
        const uint32_t m_tile = m_tile_base + m_sub;
        ptx::mbar_wait_cluster(&smem.tmem_full[acc.stage], acc.phase);
        tcgen05::fence_after_thread_sync();
        const uint32_t taddr_q = tmem_base + acc.stage * kMaxTileN + ((q * 32u) << 16);
        const uint32_t ch_base = (m_tile * 2u + cta_rank) * 64u;

        if (my_last_valid_sub == 99u) {
          __syncwarp();
          if (lane_id == 0u) {
            ptx::mbar_arrive_cluster(ptx::mapa_cta(&smem.tmem_empty[acc.stage], 0u));
          }
        }

        for (uint32_t sub = wg; sub < valid_subs; sub += kFc1EpiWgs) {
          const uint32_t sub_base = sub << 5;
          const uint32_t valid_sub = min(32u, td.valid_n - sub_base);

          // Zero-SHFL TMEM load: 2 x 16x128b.x8 (s0 = even ch (up, gate), s1 = odd ch (up, gate)).
          float s0[16], s1[16];
          ptx::tcgen05_ld_16x128b_x8(taddr_q + sub_base, s0);
          ptx::tcgen05_ld_16x128b_x8(taddr_q + (16u << 16) + sub_base, s1);
          if (sub == my_last_valid_sub) {
            tcgen05::wait_ld();
            tcgen05::fence_before_thread_sync();
            if (lane_id == 0u) {
              ptx::mbar_arrive_cluster(ptx::mapa_cta(&smem.tmem_empty[acc.stage], 0u));
            }
          }

          // Pass 1: SiTU + 8-lane warp butterfly amax reduction (4 tokens/quad via shfl_xor 4, 8, 16).
          float y0[8], y1[8], lmax[8];
#pragma unroll
          for (uint32_t kg = 0; kg < 8u; kg += 4u) {
            if ((kg << 2) < valid_sub) {
              uint32_t my_r[4];
#pragma unroll
              for (uint32_t bi = 0; bi < 4u; ++bi) {
                const uint32_t k = kg + bi;
                const float v0 = kAct(s0[2u * k + 1u], s0[2u * k]);
                const float v1 = kAct(s1[2u * k + 1u], s1[2u * k]);
                y0[k] = v0;
                y1[k] = v1;
                const float m = warp::reduce_max<4, 32>(fmaxf(fabsf(v0), fabsf(v1)));
                lmax[k] = m;
                my_r[bi] = __float_as_uint(m);
              }
              if (lane_id < 4u) {
                *reinterpret_cast<uint4*>(&smem.epi_amax[wg][q][lane_id][kg]) =
                    make_uint4(my_r[0], my_r[1], my_r[2], my_r[3]);
              }
            }
          }
          device::ptx::bar_sync(bar_pair, 64u);

          // Pass 2: Partner merge + hardware cvt.ue8m0x2 + cvt.e4m3x2 + bank-conflict-free 64B-swizzled STS.U16.
          float pmax[8];
#pragma unroll
          for (uint32_t g = 0; g < 2u; ++g) {
            const uint4 v = *reinterpret_cast<const uint4*>(&smem.epi_amax[wg][q ^ 1u][tg][g << 2]);
            pmax[(g << 2) + 0u] = __uint_as_float(v.x);
            pmax[(g << 2) + 1u] = __uint_as_float(v.y);
            pmax[(g << 2) + 2u] = __uint_as_float(v.z);
            pmax[(g << 2) + 3u] = __uint_as_float(v.w);
          }

#pragma unroll
          for (uint32_t p_idx = 0; p_idx < 4u; ++p_idx) {
            const uint32_t k0 = p_idx << 1;
            const uint32_t k1 = k0 + 1u;
            if ((k0 << 2) < valid_sub) {
              const float a0 = fmaxf(lmax[k0], pmax[k0]) * (1.0f / 448.0f);
              const float a1 = fmaxf(lmax[k1], pmax[k1]) * (1.0f / 448.0f);
              const uint16_t sf_pair = ptx::cvt_ue8m0x2_rp_satfinite(a1, a0);
              const uint32_t c0 = min(static_cast<uint32_t>(sf_pair & 0xFFu), 254u);
              const uint32_t c1 = min(static_cast<uint32_t>(sf_pair >> 8), 254u);
              const float inv0 = (c0 < 254u) ? __uint_as_float((254u - c0) << 23) : __uint_as_float(0x00400000u);
              const float inv1 = (c1 < 254u) ? __uint_as_float((254u - c1) << 23) : __uint_as_float(0x00400000u);

              const uint32_t tok0 = (k0 << 2) + tg;
              const uint32_t tok1 = (k1 << 2) + tg;
              if ((q & 1u) == 0u && cp == 0u) {
                smem.epi_sf[wg][blk][tok0] = static_cast<uint8_t>(c0);
                smem.epi_sf[wg][blk][tok1] = static_cast<uint8_t>(c1);
              }
              const uint16_t fp8_0 = ptx::cvt_e4m3x2_rn_satfinite(y1[k0] * inv0, y0[k0] * inv0);
              const uint32_t swz0 = ((tok0 << 6) + ch0) ^ (((tok0 >> 1) & 3u) << 4);
              *reinterpret_cast<uint16_t*>(&smem.epi_act[wg][swz0]) = fp8_0;

              if ((k1 << 2) < valid_sub) {
                const uint16_t fp8_1 = ptx::cvt_e4m3x2_rn_satfinite(y1[k1] * inv1, y0[k1] * inv1);
                const uint32_t swz1 = ((tok1 << 6) + ch0) ^ (((tok1 >> 1) & 3u) << 4);
                *reinterpret_cast<uint16_t*>(&smem.epi_act[wg][swz1]) = fp8_1;
              }
            }
          }
          device::ptx::bar_sync(bar_all, 128u);

          // Pass 3: Coalesced STG.128 (p.act) + coalesced STG.U16 (p.act_sf), valid rows only.
          if (flush_row < valid_sub) {
            const uint32_t swz_v16 = flush_v16 ^ ((flush_row >> 1) & 3u);
            const uint4 vec = *reinterpret_cast<const uint4*>(&smem.epi_act[wg][(flush_row << 6) + (swz_v16 << 4)]);
            *reinterpret_cast<uint4*>(
                p.act + size_t(td.row_start + sub_base + flush_row) * kInter + ch_base + (flush_v16 << 4)) = vec;
          }
          if (q == 0u && lane_id < valid_sub) {
            const uint16_t sf_u16 = static_cast<uint16_t>(smem.epi_sf[wg][0][lane_id]) |
                                    (static_cast<uint16_t>(smem.epi_sf[wg][1][lane_id]) << 8);
            const uint32_t atom_local = sub >> 2;
            const uint32_t sub_q = sub & 3u;
            const size_t sf_off = (size_t(m_tile) * p.max_sf_atoms + td.sf_atom_start + atom_local) * kAtomBytes +
                                  size_t(lane_id) * 16u + sub_q * 4u + cta_rank * 2u;
            *reinterpret_cast<uint16_t*>(p.act_sf + sf_off) = sf_u16;
          }
          if (sub + kFc1EpiWgs < valid_subs) {
            device::ptx::bar_sync(bar_all, 128u);
          }
        }
        if constexpr (kMChunk > 1u) {
          if (m_sub + 1u < kMChunk) {
            device::ptx::bar_sync(bar_all, 128u);
          }
        }
        acc.advance();
      }
    }
  } else {
    // Dedicated Load-B warps (kFc1LoadBWarps = 8): split gather4 groups with converged inner elect.
    constexpr uint32_t kMaxGroupsPerWarp = (24u + kFc1LoadBWarps - 1u) / kFc1LoadBWarps;
    const uint32_t bw = (warp_id == FC1_WARP_LOAD_B_LAST) ? (kFc1LoadBWarps - 1u) : (warp_id - FC1_WARP_LOAD_B_START);
    Ring<kFc1Stages> ring;
    Ring<kInfoDepth> iring;
    while (true) {
      device::ptx::mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
      const auto& inf = smem.info[iring.stage];
      if (inf.active == 0u) break;
      const uint32_t tile_n = inf.td.tile_n;
      const uint32_t half_n = tile_n >> 1;
      const uint32_t col_off = cta_rank * half_n;
      const uint32_t num_groups = half_n >> 2;  // 8, 16, or 24
      int32_t r0[kMaxGroupsPerWarp], r1[kMaxGroupsPerWarp], r2[kMaxGroupsPerWarp], r3[kMaxGroupsPerWarp];
      uint32_t my_cnt = 0u;
#pragma unroll
      for (uint32_t i = 0; i < kMaxGroupsPerWarp; ++i) {
        const uint32_t g = bw + i * kFc1LoadBWarps;
        if (g < num_groups) {
          const uint32_t base = col_off + (g << 2);
          r0[i] = inf.tok[base + 0u];
          r1[i] = inf.tok[base + 1u];
          r2[i] = inf.tok[base + 2u];
          r3[i] = inf.tok[base + 3u];
          ++my_cnt;
        }
      }
      __syncwarp();
      if (lane_id == 0u) {
        device::ptx::mbar_arrive(&smem.info_empty[iring.stage]);
      }
      iring.advance();

      const uint32_t my_tx = my_cnt << 9;
      for (uint32_t m_sub = 0; m_sub < kMChunk; ++m_sub) {
        for (uint32_t st = 0; st < kFc1KStages; ++st) {
          ptx::mbar_wait_cluster(&smem.empty[ring.stage], ring.phase ^ 1u);
          __syncwarp();
          if (warp::elect_one_lane()) {
            const uint32_t bar0 = ptx::mapa_cta(&smem.full[ring.stage], 0u);
            const uint32_t b_dst = device::ptx::to_shared(smem.b(ring.stage));
            const int32_t x_coord = static_cast<int32_t>(st * kTileK);
            ptx::mbar_arrive_expect_tx_cluster(bar0, my_tx);
#pragma unroll
            for (uint32_t i = 0; i < kMaxGroupsPerWarp; ++i) {
              const uint32_t g = bw + i * kFc1LoadBWarps;
              if (g < num_groups) {
                ptx::tma_gather4_2cta(b_dst + (g << 9), &tmap_x, x_coord, r0[i], r1[i], r2[i], r3[i], bar0);
              }
            }
          }
          __syncwarp();
          ring.advance();
        }
      }
    }
  }

  // Teardown: cluster sync -> paired 2-CTA TMEM dealloc -> trailing cluster sync -> late PDL trigger.
  ptx::bar_cluster_sync_release();
  if (warp_id == 3u) {
    tcgen05::fence_after_thread_sync();
    tcgen05::dealloc(tmem_base, kTmemCols);
  }
  ptx::bar_cluster_sync_relaxed();
  PDLTriggerSecondary<kUsePDL>();
}

// ---- Step 6: 2-CTA Persistent FC2 (MXFP4 W2 x MXFP8 act -> BF16 gemm2_out) -------------------------------------

struct Fc2Params {
  const TaskDesc* __restrict__ tasks;  // [max_tasks]
  RouteMeta* __restrict__ meta;        // [1]
  uint32_t max_sf_atoms;
};

template <uint32_t kFc2Stages, uint32_t kFc2EpiSlice>
struct Fc2Smem {
  static constexpr uint32_t kABoxBytes = kCtaM * kTileK;      // 16384 B
  static constexpr uint32_t kBBoxBytes = kMaxHalfN * kTileK;  // 12288 B
  static constexpr uint32_t kSlotBytes = 30720u;              // 30 KiB (1024B mult)
  static_assert(kSlotBytes % 1024 == 0);
  static_assert(64u % kFc2EpiSlice == 0u);

  uint8_t slots[kFc2Stages][kSlotBytes];
  alignas(128) bf16_t epi_bf16[2][kFc2EpiSlice][kCtaM];  // double-buffered {128, kFc2EpiSlice} TMA store
  SchedPkt info[kInfoDepth];
  SchedPkt sched_pkt[kInfoDepth];
  uint64_t full[kFc2Stages];
  uint64_t empty[kFc2Stages];
  uint64_t tmem_full[2];
  uint64_t tmem_empty[2];
  uint64_t info_full[kInfoDepth];
  uint64_t info_empty[kInfoDepth];
  uint64_t sched_full[kInfoDepth];
  uint64_t sched_empty[kInfoDepth];
  uint32_t tmem_base;

  SGL_DEVICE uint8_t* a(uint32_t s) {
    return slots[s];
  }
  SGL_DEVICE uint8_t* b(uint32_t s) {
    return slots[s] + kABoxBytes;
  }
  SGL_DEVICE uint8_t* sfa(uint32_t s) {
    return slots[s] + kABoxBytes + kBBoxBytes;
  }
  SGL_DEVICE uint8_t* sfb(uint32_t s) {
    return slots[s] + kABoxBytes + kBBoxBytes + kAtomBytes;
  }
};
static_assert(sizeof(Fc2Smem<6u, 32u>) + 1024 <= kSmemBudget, "Fc2Smem<6, 32> exceeds 227 KiB budget");
static_assert(sizeof(Fc2Smem<7u, 16u>) + 1024 <= kSmemBudget, "Fc2Smem<7, 16> exceeds 227 KiB budget");

template <class Sh, bool kUsePDL, uint32_t kFc2Stages, uint32_t kFc2EpiSlice>
__global__ __launch_bounds__(kNumThreads, 1) void fc2_mxfp4_mxfp8(
    const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_w2_sf,
    const __grid_constant__ CUtensorMap tmap_act,
    const __grid_constant__ CUtensorMap tmap_act_sf,
    const __grid_constant__ CUtensorMap tmap_gemm2_out,
    const Fc2Params p) {
  constexpr uint32_t kHidden = Sh::kHidden;
  constexpr uint32_t kFc2MTiles = Sh::kFc2MTiles;
  constexpr uint32_t kFc2KStages = Sh::kFc2KStages;
  using Desc = device::ptx::TCGen05Common;
  using Smem = Fc2Smem<kFc2Stages, kFc2EpiSlice>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  Smem& smem = *reinterpret_cast<Smem*>(smem_raw + ((1024u - (device::ptx::to_shared(smem_raw) & 1023u)) & 1023u));

  const uint32_t warp_id = __shfl_sync(warp::kFullMask, threadIdx.x >> 5, 0);
  const uint32_t lane_id = get_lane_id();
  const uint32_t cta_rank = __shfl_sync(warp::kFullMask, ptx::cluster_rank(), 0);
  const uint32_t cluster_id = blockIdx.x >> 1;
  const uint32_t num_clusters = gridDim.x >> 1;

  if (warp_id == 3u) {
    tcgen05::alloc(&smem.tmem_base, kTmemCols);
    tcgen05::relinquish_alloc_permit();
    tcgen05::fence_before_thread_sync();
  } else if (warp_id == 1u && lane_id == 0u) {
    for (uint32_t s = 0; s < kFc2Stages; ++s) {
      device::ptx::mbar_init(&smem.full[s], 2u);   // CTA0 TMA + CTA1 TMA
      device::ptx::mbar_init(&smem.empty[s], 1u);  // CTA0 MMA commit_multicast(0x3)
    }
    for (uint32_t i = 0; i < 2u; ++i) {
      device::ptx::mbar_init(&smem.tmem_full[i], 1u);   // CTA0 MMA commit_multicast(0x3)
      device::ptx::mbar_init(&smem.tmem_empty[i], 8u);  // 4 epi warps CTA0 + 4 epi warps CTA1
    }
    for (uint32_t i = 0; i < kInfoDepth; ++i) {
      device::ptx::mbar_init(&smem.info_full[i], 1u);
      device::ptx::mbar_init(&smem.info_empty[i], cta_rank == 0u ? 3u : 2u);
      device::ptx::mbar_init(&smem.sched_full[i], 1u);
      device::ptx::mbar_init(&smem.sched_empty[i], 1u);
    }
    device::ptx::fence_barrier_init();
  } else if (warp_id == 0u && lane_id == 0u) {
    device::ptx::prefetch_tensormap(&tmap_w2);
    device::ptx::prefetch_tensormap(&tmap_w2_sf);
    device::ptx::prefetch_tensormap(&tmap_act);
    device::ptx::prefetch_tensormap(&tmap_act_sf);
    device::ptx::prefetch_tensormap(&tmap_gemm2_out);
  }

  PDLWaitPrimary<kUsePDL>();
  ptx::bar_cluster_sync_release();
  tcgen05::fence_after_thread_sync();
  const uint32_t tmem_base = smem.tmem_base;
  const uint32_t num_tasks = p.meta->num_tasks;
  const uint32_t total_work = num_tasks * kFc2MTiles;

  if (warp_id == FC2_WARP_TMA) {
    const uint64_t evict_first = ptx::make_evict_first_policy();
    Ring<kFc2Stages> ring;
    Ring<kInfoDepth> iring;
    while (true) {
      device::ptx::mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
      const SchedPkt inf = smem.info[iring.stage];
      if (inf.active == 0u) break;
      __syncwarp();
      if (lane_id == 0u) {
        device::ptx::mbar_arrive(&smem.info_empty[iring.stage]);
      }
      iring.advance();

      const uint32_t e = inf.td.expert_id;
      const uint32_t m_tile = inf.m_tile;
      const uint32_t tile_n = inf.td.tile_n;
      const uint32_t half_n = tile_n >> 1;       // 32, 64, or 96
      const uint32_t num_b_boxes = half_n >> 5;  // 1, 2, or 3 boxes of {128, 32}
      const bool two_sfb = (tile_n == 192u);
      const uint32_t num_sfb_atoms = two_sfb ? 2u : 1u;
      const uint32_t m_128 = m_tile * 2u + cta_rank;
      const int32_t y_w = static_cast<int32_t>(e * kHidden + m_128 * kCtaM);
      const int32_t y_sfa_base = static_cast<int32_t>((e * (kHidden / kCtaM) + m_128) * kFc2KStages);
      const int32_t y_act_base = static_cast<int32_t>(inf.td.row_start + cta_rank * half_n);
      const uint32_t tx_bytes = kWeightBoxTx + kAtomBytes + half_n * kTileK + num_sfb_atoms * kAtomBytes;

      for (uint32_t st = 0; st < kFc2KStages; ++st) {
        ptx::mbar_wait_cluster(&smem.empty[ring.stage], ring.phase ^ 1u);
        __syncwarp();
        if (warp::elect_one_lane()) {
          const uint32_t bar0 = ptx::mapa_cta(&smem.full[ring.stage], 0u);
          const uint32_t a_dst = device::ptx::to_shared(smem.a(ring.stage));
          const uint32_t b_dst = device::ptx::to_shared(smem.b(ring.stage));
          const uint32_t sfa_dst = device::ptx::to_shared(smem.sfa(ring.stage));
          const uint32_t sfb_dst = device::ptx::to_shared(smem.sfb(ring.stage));
          const int32_t x_coord = static_cast<int32_t>(st * kTileK);
          const int32_t y_sfb = static_cast<int32_t>(st * p.max_sf_atoms + inf.td.sf_atom_start);

          ptx::mbar_arrive_expect_tx_cluster(bar0, tx_bytes);
          ptx::tma_load_2d_2cta_hint(a_dst, &tmap_w2, x_coord, y_w, bar0, evict_first);
          ptx::tma_load_2d_2cta_hint(sfa_dst, &tmap_w2_sf, 0, y_sfa_base + static_cast<int32_t>(st), bar0, evict_first);
          for (uint32_t bb = 0; bb < num_b_boxes; ++bb) {
            ptx::tma_load_2d_2cta(
                b_dst + bb * (32u * kTileK), &tmap_act, x_coord, y_act_base + int32_t(bb * 32u), bar0);
          }
          ptx::tma_load_2d_2cta(sfb_dst, &tmap_act_sf, 0, y_sfb, bar0);
          if (two_sfb) {
            ptx::tma_load_2d_2cta(sfb_dst + kAtomBytes, &tmap_act_sf, 0, y_sfb + 1, bar0);
          }
        }
        __syncwarp();
        ring.advance();
      }
    }
  } else if (warp_id == FC2_WARP_SCHED) {
    Ring<kInfoDepth> iring;
    // Adaptive dual-pool head/tail scheduling (fc2 uses tighter cap 38 clusters for 14-m_tile tasks).
    const uint32_t tot64 = p.meta->tot64;
    const bool enable_dp = (num_tasks > 0u) && (tot64 * 10u >= num_tasks) && (tot64 * 10u < 9u * num_tasks);
    const uint32_t k_cold =
        enable_dp ? min(num_clusters, min(38u, max(24u, (5u * num_clusters * tot64) / (4u * num_tasks)))) : 0u;
    const bool is_cold = (cluster_id >= num_clusters - k_cold);
    const unsigned long long inc = is_cold ? (1ull << 32) : 1ull;
    while (true) {
      SchedPkt pkt{};
      if (cta_rank == 0u) {
        if (warp::elect_one_lane()) {
          const uint64_t old = atomicAdd(&p.meta->cursor_fc2, inc);
          const uint32_t old_head = static_cast<uint32_t>(old & 0xFFFFFFFFull);
          const uint32_t old_tail = static_cast<uint32_t>(old >> 32);
          if (old_head + old_tail < total_work) {
            const uint32_t work = is_cold ? (total_work - 1u - old_tail) : old_head;
            const uint32_t task_id = work / kFc2MTiles;
            const uint32_t m_tile = work % kFc2MTiles;
            pkt.td = p.tasks[task_id];
            pkt.m_tile = m_tile;
            pkt.active = 1u;
          } else {
            pkt.active = 0u;
          }
          ptx::mbar_wait_cluster(&smem.sched_empty[iring.stage], iring.phase ^ 1u);
          const uint32_t remote_bar = ptx::mapa_cta(&smem.sched_full[iring.stage], 1u);
          const uint32_t remote_pkt = ptx::mapa_cta(&smem.sched_pkt[iring.stage], 1u);
          const uint4 hi{pkt.m_tile, pkt.active, 0u, 0u};
          ptx::mbar_arrive_expect_tx_cluster(remote_bar, sizeof(SchedPkt));
          ptx::st_async_16b_cluster(remote_pkt, pkt.td, remote_bar);
          ptx::st_async_16b_cluster(remote_pkt + 16u, hi, remote_bar);
          smem.sched_pkt[iring.stage].td = pkt.td;
          smem.sched_pkt[iring.stage].m_tile = pkt.m_tile;
          smem.sched_pkt[iring.stage].active = pkt.active;
        }
        __syncwarp();
        pkt = smem.sched_pkt[iring.stage];
      } else {
        ptx::mbar_wait_cluster(&smem.sched_full[iring.stage], iring.phase);
        pkt = smem.sched_pkt[iring.stage];
        __syncwarp();
        if (lane_id == 0u) {
          ptx::mbar_arrive_cluster(ptx::mapa_cta(&smem.sched_empty[iring.stage], 0u));
        }
      }

      device::ptx::mbar_wait_parity(&smem.info_empty[iring.stage], iring.phase ^ 1u);
      if (lane_id == 0u) {
        smem.info[iring.stage] = pkt;
        device::ptx::mbar_arrive(&smem.info_full[iring.stage]);
      }
      iring.advance();
      if (pkt.active == 0u) break;
    }
  } else if (warp_id == FC2_WARP_MMA) {
    if (cta_rank == 0u) {
      Ring<kFc2Stages> ring;
      Ring<kInfoDepth> iring;
      Ring<2> acc;
      Desc::MxInstrDesc idesc_base{};
      idesc_base.a_format = 5;      // E2M1
      idesc_base.b_format = 0;      // E4M3
      idesc_base.scale_format = 1;  // UE8M0
      idesc_base.m_dim = kTileM >> 4;

      while (true) {
        device::ptx::mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
        const auto& inf = smem.info[iring.stage];
        if (inf.active == 0u) break;
        const uint32_t tile_n = inf.td.tile_n;
        __syncwarp();
        if (lane_id == 0u) {
          device::ptx::mbar_arrive(&smem.info_empty[iring.stage]);
        }
        iring.advance();

        ptx::mbar_wait_cluster(&smem.tmem_empty[acc.stage], acc.phase ^ 1u);
        tcgen05::fence_after_thread_sync();
        const uint32_t taddr_d = tmem_base + acc.stage * kMaxTileN;
        Desc::MxInstrDesc idesc = idesc_base;
        idesc.n_dim = tile_n >> 3;
        const bool two_sfb = (tile_n == 192u);

        for (uint32_t st = 0; st < kFc2KStages; ++st) {
          ptx::mbar_wait_cluster(&smem.full[ring.stage], ring.phase);
          tcgen05::fence_after_thread_sync();
          if (warp::elect_one_lane()) {
            const uint32_t sfa_col = tmem_base + kTmemSfBase + ring.stage * 16u;
            const uint32_t sfb_col = sfa_col + 8u;
            tcgen05::cp_32x128b_warpx4(sfa_col, Desc::make_desc_sf_chunk(smem.sfa(ring.stage)).bits);
            tcgen05::cp_32x128b_warpx4(sfb_col, Desc::make_desc_sf_chunk(smem.sfb(ring.stage)).bits);
            if (two_sfb) {
              tcgen05::cp_32x128b_warpx4(
                  sfb_col + 4u, Desc::make_desc_sf_chunk(smem.sfb(ring.stage) + kAtomBytes).bits);
            }
            const auto a0 = Desc::make_desc_kmajor_sw128(smem.a(ring.stage));
            const auto b0 = Desc::make_desc_kmajor_sw128(smem.b(ring.stage));
#pragma unroll
            for (uint32_t kk = 0; kk < 4u; ++kk) {
              const auto a = a0.advance_bytes(kk * 32u);
              const auto b = b0.advance_bytes(kk * 32u);
              tcgen05::mma_mxf8_ss(
                  taddr_d, a.bits, b.bits, idesc.with_sf_id(kk).bits, sfa_col, sfb_col, (st | kk) != 0u);
            }
            tcgen05::commit_multicast(&smem.empty[ring.stage], 0x3u);
          }
          ring.advance();
        }
        if (warp::elect_one_lane()) {
          tcgen05::commit_multicast(&smem.tmem_full[acc.stage], 0x3u);
        }
        acc.advance();
      }
    }
  } else if (warp_id >= FC2_WARP_EPI_START) {
    const uint32_t q = warp_id - FC2_WARP_EPI_START;  // 0..3
    const uint32_t local_o = 32u * q + 4u * (lane_id & 7u) + (lane_id >> 3);

    Ring<2> acc;
    Ring<kInfoDepth> iring;
    uint32_t sbuf = 0u;
    while (true) {
      device::ptx::mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
      const SchedPkt inf = smem.info[iring.stage];
      device::ptx::bar_sync(BAR_EPI_ALL, 128u);
      if (q == 0u && lane_id == 0u) {
        device::ptx::mbar_arrive(&smem.info_empty[iring.stage]);
      }
      iring.advance();
      if (inf.active == 0u) break;

      ptx::mbar_wait_cluster(&smem.tmem_full[acc.stage], acc.phase);
      tcgen05::fence_after_thread_sync();
      const uint32_t taddr_base = tmem_base + acc.stage * kMaxTileN + ((q * 32u) << 16);
      const uint32_t num_chunks = inf.td.tile_n >> 6;
      const uint32_t h_base = (inf.m_tile * 2u + cta_rank) * kCtaM;

      for (uint32_t chunk = 0; chunk < num_chunks; ++chunk) {
        const uint32_t chunk_base = chunk << 6;
        float d[64];
        tcgen05::ld_32x32b<64>(taddr_base + chunk_base, d);
        if (chunk + 1u == num_chunks) {
          tcgen05::wait_ld();
          tcgen05::fence_before_thread_sync();
          if (lane_id == 0u) {
            ptx::mbar_arrive_cluster(ptx::mapa_cta(&smem.tmem_empty[acc.stage], 0u));
          }
        }

        // Flush 64 tokens via double-buffered {128, kFc2EpiSlice} TMA 2D Bulk Store.
        // Safe for non-multiple-of-kFc2EpiSlice valid_n: row_start and tile_n are multiples of 64, so tail rows stay
        // strictly inside this task's disjoint padded range [row_start, row_start + tile_n) <= max_padded_rows.
        constexpr uint32_t kNumSlices = 64u / kFc2EpiSlice;
#pragma unroll
        for (uint32_t sl = 0; sl < kNumSlices; ++sl) {
          const uint32_t sl_base = chunk_base + sl * kFc2EpiSlice;
          if (sl_base >= inf.td.valid_n) break;
          if (q == 0u && warp::elect_one_lane()) {
            ptx::tma_store_wait_read<1>();
          }
          device::ptx::bar_sync(BAR_EPI_ALL, 128u);
#pragma unroll
          for (uint32_t n = 0; n < kFc2EpiSlice; ++n) {
            smem.epi_bf16[sbuf][n][local_o] = __float2bfloat16_rn(d[sl * kFc2EpiSlice + n]);
          }
          device::ptx::fence_proxy_async_shared();
          device::ptx::bar_sync(BAR_EPI_ALL, 128u);
          if (q == 0u && warp::elect_one_lane()) {
            ptx::tma_store_2d(
                &tmap_gemm2_out,
                static_cast<int32_t>(h_base),
                static_cast<int32_t>(inf.td.row_start + sl_base),
                device::ptx::to_shared(&smem.epi_bf16[sbuf][0][0]));
            ptx::tma_store_commit();
          }
          sbuf ^= 1u;
        }
      }
      acc.advance();
    }
    if (q == 0u && warp::elect_one_lane()) {
      ptx::tma_store_wait_all();
    }
  }

  ptx::bar_cluster_sync_release();
  if (warp_id == 3u) {
    tcgen05::fence_after_thread_sync();
    tcgen05::dealloc(tmem_base, kTmemCols);
  }
  ptx::bar_cluster_sync_relaxed();
  PDLTriggerSecondary<kUsePDL>();
}

}  // namespace device::mxfp4_prefill_moe

// Kimi-K3.1 SiTU: beta * tanh(gate / beta) * sigmoid(gate) * lb * tanh(up / lb)
template <float kBeta, float kLinearBeta>
SGL_DEVICE float situ(float gate, float up) {
  namespace ptx = device::mxfp4_prefill_moe::ptx;
  static_assert(kBeta > 0.0f && kLinearBeta > 0.0f);
  constexpr float kHalfBeta = 0.5f * kBeta, kInvBeta = 1.0f / kBeta, kInvLinearBeta = 1.0f / kLinearBeta;
  const float g = kHalfBeta * ptx::tanh_approx(gate * kInvBeta) * (1.0f + ptx::tanh_approx(gate * 0.5f));
  const float u = kLinearBeta * ptx::tanh_approx(up * kInvLinearBeta);
  return g * u;
}

// Clamped SwiGLU: silu(min(gate, L)) * clamp(up, -L, L) on the fp32 accumulator
template <float kLimit>
SGL_DEVICE float swiglu(float gate, float up) {
  static_assert(kLimit > 0.0f);
  const float g = fminf(gate, kLimit);
  const float u = fminf(fmaxf(up, -kLimit), kLimit);
  return __fdividef(g, 1.0f + __expf(-g)) * u;
}

// ---- TVM-FFI Host Wrapper --------------------------------------------------------------------------------------

template <uint32_t kNumExperts, uint32_t kTopK, uint32_t kHidden, uint32_t kInter, bool kUsePDL, auto kAct>
struct MXFP4PrefillMoE {
  using Sh = device::mxfp4_prefill_moe::PrefillShape<kNumExperts, kTopK, kHidden, kInter>;

 public:
  static void
  run(tvm::ffi::TensorView x,
      tvm::ffi::TensorView x_sf,
      tvm::ffi::TensorView topk_ids,
      tvm::ffi::TensorView w13,
      tvm::ffi::TensorView w13_sf,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView w2_sf,
      int64_t expert_offset,
      tvm::ffi::TensorView gemm2_out,
      tvm::ffi::TensorView expanded_idx,
      tvm::ffi::Optional<tvm::ffi::TensorView> topk_weights) {
    using namespace host;
    using namespace device::mxfp4_prefill_moe;
    auto T = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({T, Sh::kHidden})  // x (FP8 E4M3 bytes)
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(x);
    TensorMatcher({T, Sh::kHidden / 32})  // x_sf
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(x_sf);
    TensorMatcher({T, Sh::kTopK})  // topk_ids
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(topk_ids);
    CHECK_HOST(reinterpret_cast<uintptr_t>(topk_ids.data_ptr()) % 16 == 0) << "topk_ids is not 16-byte aligned";
    TensorMatcher({Sh::kNumExperts, Sh::kTwoInter, Sh::kHidden / 2})  // w13
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(w13);
    TensorMatcher({Sh::kNumExperts, Sh::kTwoInter, Sh::kHidden / 32})  // w13_sf
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(w13_sf);
    TensorMatcher({Sh::kNumExperts, Sh::kHidden, Sh::kInter / 2})  // w2
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(w2);
    TensorMatcher({Sh::kNumExperts, Sh::kHidden, Sh::kInter / 32})  // w2_sf
        .with_dtype<uint8_t>()
        .with_device(device)
        .verify(w2_sf);
    CHECK_HOST(reinterpret_cast<uintptr_t>(w2_sf.data_ptr()) % 16 == 0) << "w2_sf is not 16-byte aligned";
    TensorMatcher({-1, Sh::kHidden})  // gemm2_out
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(gemm2_out);
    TensorMatcher({-1})  // expanded_idx
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(expanded_idx);

    CHECK_HOST(T.unwrap() >= 1 && T.unwrap() <= kMaxTokens) << "num_tokens = " << T.unwrap();
    CHECK_HOST(expert_offset >= 0 && expert_offset < (int64_t{1} << 30)) << "expert_offset = " << expert_offset;
    const auto num_tokens = static_cast<uint32_t>(T.unwrap());
    const auto layout = WorkspaceLayout::compute<Sh>(num_tokens);
    CHECK_HOST(gemm2_out.size(0) >= static_cast<int64_t>(layout.max_padded_rows))
        << "gemm2_out holds " << gemm2_out.size(0) << " rows";
    CHECK_HOST(expanded_idx.size(0) == int64_t{num_tokens} * Sh::kTopK)
        << "expanded_idx holds " << expanded_idx.size(0);
    const bool packed = topk_weights.has_value();
    if (packed) {
      TensorMatcher({T, Sh::kTopK})  // topk_weights: written flat in 8-byte vectors
          .with_dtype<bf16_t>()
          .with_device(device)
          .verify(topk_weights.value());
      CHECK_HOST(reinterpret_cast<uintptr_t>(topk_weights.value().data_ptr()) % 8 == 0);
    }

    const auto dev = device.unwrap();
    const auto num_sm = runtime::get_sm_count(dev.device_id);
    // Reserve 8 SMs from the persistent 2-CTA FC1/FC2 grids (matching FlashInfer TRT-LLM's
    // overlap headroom) so concurrent multi-GPU side-stream collectives (e.g., K3's 4-CTA
    // all_reduce_low_sm / sp_reduce_scatter on alt_stream) always retain free SMs across
    // all ranks without cross-stream SM starvation deadlocks.
    constexpr uint32_t kReservedSms = 8u;
    const auto active_sm = (num_sm > kReservedSms) ? (num_sm - kReservedSms) : num_sm;
    const auto num_clusters = active_sm / 2u;
    CHECK_HOST(num_clusters >= 1u) << "2-CTA cluster requires at least 2 SMs";
    const auto grid = num_clusters * 2u;

    auto workspace = ffi::alloc_workspace_tensor(layout.total_bytes, dev);
    auto* ws = static_cast<uint8_t*>(workspace.data_ptr());
    CHECK_HOST(reinterpret_cast<uintptr_t>(ws) % 256 == 0) << "workspace is not 256-byte aligned";
    const Context ctx{
        .dev = dev,
        .num_sm = num_sm,
        .grid = grid,
        .num_tokens = num_tokens,
        .expert_offset = static_cast<uint32_t>(expert_offset),
        .layout = layout,
        .ws = ws,
    };
    auto* weights_ptr = packed ? static_cast<uint16_t*>(topk_weights.value().data_ptr()) : nullptr;
    route(
        ctx,
        static_cast<const int32_t*>(topk_ids.data_ptr()),
        weights_ptr,
        static_cast<int32_t*>(expanded_idx.data_ptr()),
        packed);
    fc1(ctx, x.data_ptr(), static_cast<const uint8_t*>(x_sf.data_ptr()), w13.data_ptr(), w13_sf.data_ptr());
    fc2(ctx, w2.data_ptr(), w2_sf.data_ptr(), gemm2_out.data_ptr());
  }

 private:
  struct Context {
    DLDevice dev;
    uint32_t num_sm;
    uint32_t grid;
    uint32_t num_tokens;
    uint32_t expert_offset;
    device::mxfp4_prefill_moe::WorkspaceLayout layout;
    uint8_t* ws;
  };

  static void
  route(const Context& ctx, const int32_t* topk_ids, uint16_t* topk_weights, int32_t* expanded_idx, bool packed) {
    using namespace host;
    using namespace device::mxfp4_prefill_moe;

    const auto meta = reinterpret_cast<RouteMeta*>(ctx.ws + ctx.layout.off_meta);
    const auto expert_counts = reinterpret_cast<uint32_t*>(ctx.ws + ctx.layout.off_expert_counts);
    const auto expert_cursor = reinterpret_cast<uint32_t*>(ctx.ws + ctx.layout.off_expert_cursor);
    const auto tasks = reinterpret_cast<TaskDesc*>(ctx.ws + ctx.layout.off_tasks);
    const auto permuted_to_token = reinterpret_cast<int32_t*>(ctx.ws + ctx.layout.off_permuted_to_token);

    const auto grid_init = std::min(ctx.num_sm, std::max(1u, div_ceil(ctx.layout.max_padded_rows >> 2, kRouteThreads)));
    const auto num_blocks = std::min(ctx.num_sm, std::max(1u, div_ceil(ctx.num_tokens * Sh::kTopK, 1024u)));

    LaunchKernel(grid_init, kRouteThreads, ctx.dev)
        .enable_pdl(kUsePDL)
        .launch(route_init_kernel<Sh, kUsePDL>, expert_counts, permuted_to_token, ctx.layout.max_padded_rows);
    const auto hist_kernel = packed ? route_hist_kernel<Sh, kUsePDL, true> : route_hist_kernel<Sh, kUsePDL, false>;
    LaunchKernel(num_blocks, kRouteThreads, ctx.dev)
        .enable_pdl(kUsePDL)
        .launch(hist_kernel, topk_ids, topk_weights, expert_counts, ctx.num_tokens, num_blocks, ctx.expert_offset);
    LaunchKernel(1, kRoutePlanThreads, ctx.dev)
        .enable_pdl(kUsePDL)
        .launch(route_plan_kernel<Sh, kUsePDL>, expert_counts, expert_cursor, tasks, meta);
    const auto scatter_kernel =
        packed ? route_scatter_kernel<Sh, kUsePDL, true> : route_scatter_kernel<Sh, kUsePDL, false>;
    LaunchKernel(num_blocks, kRouteThreads, ctx.dev)
        .enable_pdl(kUsePDL)
        .launch(
            scatter_kernel,
            topk_ids,
            expert_cursor,
            permuted_to_token,
            expanded_idx,
            ctx.num_tokens,
            num_blocks,
            ctx.expert_offset);
  }

  template <uint32_t kMChunk, bool kCacheXsf, uint32_t kFc1Stages>
  static void launch_fc1(
      const Context& ctx,
      const CUtensorMap& map_w13,
      const CUtensorMap& map_w13_sf,
      const CUtensorMap& map_x,
      const device::mxfp4_prefill_moe::Fc1Params& params) {
    using namespace host;
    using namespace device::mxfp4_prefill_moe;

    constexpr uint32_t kSmem = sizeof(Fc1Smem<kCacheXsf, kFc1Stages, Sh::kFc1KStages>) + 1024u;
    static_assert(kSmem <= kSmemBudget);
    constexpr auto kernel = fc1_mxfp4_mxfp8_act<Sh, kUsePDL, kMChunk, kCacheXsf, kFc1Stages, kAct>;
    runtime::set_max_dynamic_smem_per_device<kernel>(ctx.dev, kSmem);
    LaunchKernel(ctx.grid, kFc1NumThreads, ctx.dev, kSmem)
        .config({.use_pdl = kUsePDL, .cluster_dim = dim3(2, 1, 1)})
        .launch(kernel, map_w13, map_w13_sf, map_x, params);
  }

  static void fc1(const Context& ctx, const void* x, const uint8_t* x_sf, const void* w13, const void* w13_sf) {
    using namespace host;
    using namespace device::mxfp4_prefill_moe;

    constexpr uint64_t kW13SfAtoms = uint64_t(Sh::kNumExperts) * (Sh::kTwoInter / kCtaM) * Sh::kFc1KStages;
    const auto map_w13 = tma::make_map(
        w13,
        CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B,
        {Sh::kHidden, uint64_t(Sh::kNumExperts) * Sh::kTwoInter},
        {Sh::kHidden / 2},
        {kTileK, kCtaM},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});
    const auto map_w13_sf = tma::make_map(
        w13_sf,
        CU_TENSOR_MAP_DATA_TYPE_UINT32,
        {kAtomBytes / 4, kW13SfAtoms},
        {kAtomBytes},
        {kAtomBytes / 4, 1},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_NONE});
    const auto map_x = tma::make_map(
        x,
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        {Sh::kHidden, ctx.num_tokens},
        {Sh::kHidden},
        {kTileK, 1},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});

    const Fc1Params params{
        .x_sf = x_sf,
        .permuted_to_token = reinterpret_cast<const int32_t*>(ctx.ws + ctx.layout.off_permuted_to_token),
        .tasks = reinterpret_cast<const TaskDesc*>(ctx.ws + ctx.layout.off_tasks),
        .meta = reinterpret_cast<RouteMeta*>(ctx.ws + ctx.layout.off_meta),
        .act = ctx.ws + ctx.layout.off_act,
        .act_sf = ctx.ws + ctx.layout.off_act_sf,
        .max_sf_atoms = ctx.layout.max_sf_atoms,
    };

    // Large T (>8K) is compute/X-L2-bound: M-chunk + persistent SMEM s_xsf cache when enough M-tiles
    // remain to keep >= 2 chunks/task for load balance across clusters (e.g., C=6 for I=3072, C=3 for I=768).
    // Small/mid T (<=8K) is HBM-weight-bound: keep full 7-stage pipeline and fine-grained C=1 scheduling.
    constexpr uint32_t kLargeMChunk = (Sh::kFc1MTiles >= 12u && Sh::kFc1MTiles % 6u == 0u)  ? 6u
                                      : (Sh::kFc1MTiles >= 8u && Sh::kFc1MTiles % 4u == 0u) ? 4u
                                      : (Sh::kFc1MTiles >= 6u && Sh::kFc1MTiles % 3u == 0u) ? 3u
                                      : (Sh::kFc1MTiles >= 4u && Sh::kFc1MTiles % 2u == 0u) ? 2u
                                                                                            : 1u;
    constexpr uint32_t kCacheStages = fc1_cache_xsf_stages<Sh::kFc1KStages>();
    if constexpr (kLargeMChunk > 1u && kCacheStages >= 4u) {
      if (ctx.num_tokens > 8192u) {
        launch_fc1<kLargeMChunk, true, kCacheStages>(ctx, map_w13, map_w13_sf, map_x, params);
        return;
      }
    }
    launch_fc1<1u, false, kStages>(ctx, map_w13, map_w13_sf, map_x, params);
  }

  static void fc2(const Context& ctx, const void* w2, const void* w2_sf, void* gemm2_out) {
    using namespace host;
    using namespace device::mxfp4_prefill_moe;

    // Small-K sharded shapes (kFc2KStages <= 8, e.g. I=384/512/768) are epilogue-bound: use 6 pipeline
    // stages (still >= K-stages for I<=768) and 32-token TMA 2D bulk stores (4x fewer epilogue syncs).
    // Large-K shapes keep 7 stages and upgrade from 8-token to 16-token TMA stores (2x fewer syncs).
    constexpr uint32_t kFc2Stages = (Sh::kFc2KStages <= 8u) ? 6u : kStages;
    constexpr uint32_t kFc2EpiSlice = (Sh::kFc2KStages <= 8u) ? 32u : 16u;
    constexpr uint32_t kSmem = sizeof(Fc2Smem<kFc2Stages, kFc2EpiSlice>) + 1024u;
    static_assert(kSmem <= kSmemBudget);
    constexpr auto kernel = fc2_mxfp4_mxfp8<Sh, kUsePDL, kFc2Stages, kFc2EpiSlice>;
    runtime::set_max_dynamic_smem_per_device<kernel>(ctx.dev, kSmem);

    constexpr uint64_t kW2SfAtoms = uint64_t(Sh::kNumExperts) * (Sh::kHidden / kCtaM) * Sh::kFc2KStages;
    const auto act_sf_atoms = uint64_t(Sh::kFc2KStages) * ctx.layout.max_sf_atoms;
    const auto map_w2 = tma::make_map(
        w2,
        CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B,
        {Sh::kInter, uint64_t(Sh::kNumExperts) * Sh::kHidden},
        {Sh::kInter / 2},
        {kTileK, kCtaM},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});
    const auto map_w2_sf = tma::make_map(
        w2_sf,
        CU_TENSOR_MAP_DATA_TYPE_UINT32,
        {kAtomBytes / 4, kW2SfAtoms},
        {kAtomBytes},
        {kAtomBytes / 4, 1},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_NONE});
    const auto map_act = tma::make_map(
        ctx.ws + ctx.layout.off_act,
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        {Sh::kInter, ctx.layout.max_padded_rows},
        {Sh::kInter},
        {kTileK, 32},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});
    const auto map_act_sf = tma::make_map(
        ctx.ws + ctx.layout.off_act_sf,
        CU_TENSOR_MAP_DATA_TYPE_UINT32,
        {kAtomBytes / 4, act_sf_atoms},
        {kAtomBytes},
        {kAtomBytes / 4, 1},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_NONE});
    const auto map_gemm2_out = tma::make_map(
        gemm2_out,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        {Sh::kHidden, ctx.layout.max_padded_rows},
        {Sh::kHidden * sizeof(bf16_t)},
        {kCtaM, kFc2EpiSlice},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_NONE});

    const Fc2Params params{
        .tasks = reinterpret_cast<const TaskDesc*>(ctx.ws + ctx.layout.off_tasks),
        .meta = reinterpret_cast<RouteMeta*>(ctx.ws + ctx.layout.off_meta),
        .max_sf_atoms = ctx.layout.max_sf_atoms,
    };

    LaunchKernel(ctx.grid, kNumThreads, ctx.dev, kSmem)
        .config({.use_pdl = kUsePDL, .cluster_dim = dim3(2, 1, 1)})
        .launch(kernel, map_w2, map_w2_sf, map_act, map_act_sf, map_gemm2_out, params);
  }
};

}  // namespace sglang
