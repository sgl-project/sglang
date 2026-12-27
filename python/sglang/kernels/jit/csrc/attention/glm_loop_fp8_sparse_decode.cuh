// Fused sparse MLA decode over one or two FP8 KV banks for GLM LoopLM, at few query rows:
// one launch, no workspace. One thread-block cluster of kCluster (4, 8 or 16) CTAs per (row, head
// group); each CTA takes topk / kCluster keys of every bank, and the cluster merges its partial
// softmax states through distributed shared memory (st.async counted on the owner's
// transaction barrier).
//
// Two kernels on mma.m16n8k16 (bf16 in, fp32 accumulate), the Triton split-K's numerics:
//   8 heads per group:  S^T = K Q^T, O^T = V^T P^T, the heads as the MMA's N dimension.
//   16 heads per group: S = Q K^T, O = P V, the heads as the MMA's M dimension.
// FP8 K/V become bf16 operands with cvt.rn.bf16x2.e4m3x2 (exact; PTX ISA 9.2+, CUDA 13.2+; older
// toolchains go through f16x2, also exact);
// the k order inside each MMA makes every fragment one adjacent byte pair. Q is read as bf16
// unchanged and P is rounded to bf16.
// TODO(yz-wqf): try Q.K and P.V on the e4m3 MMA (mma.sync m16n8k32 e4m3.e4m3.f32) with Q and P
// quantized to e4m3: no K/V conversion and half the shared-memory reads, at some accuracy cost.
//
// ===============================================================================================
// Work distribution. Numbers are for the 8-head kernel with kCluster = 16, topk_a = 2048 and a
// 128-key bank-B window; the 16-head kernel differs only in the MMA roles (see its kernel).
// ===============================================================================================
//
// Grid: one cluster per (query row, head group); the cluster's CTAs split every bank's keys.
//
//   grid    = (kCluster, 1, rows * head_groups)          cluster = (kCluster, 1, 1)
//   blockIdx.z = row * head_groups + group  -> query row `row`, heads [8 group, 8 group + 8)
//   cluster rank r                          -> keys [r keys_a, (r + 1) keys_a) of bank A's Top-K,
//                                              keys [r keys_b, (r + 1) keys_b) of bank B's window
//
//   bank A Top-K (2048):   | rank 0: 128 | rank 1: 128 | ... | rank 15: 128 |
//   bank B window (128):   | rank 0:   8 | rank 1:   8 | ... | rank 15:   8 |
//
//   Single-bank calls (GLM LoopLM's prelude, loop cycle 0 and coda) have no bank B; dual-bank calls
//   (loop cycle 1) read the paired cycle-0 KV at its Top-K as bank A and their own recent window as
//   bank B, under one softmax.
//
// CTA: 288 threads = 9 warps, 144-row KV tiles in shared memory (one key per row, 576 fp8 bytes):
// two tile buffers in the 8-head kernel, one in the 16-head kernel. The CTA walks its keys tile by
// tile; rows past its keys are masked and zero-filled.
// Tiles per CTA = max(ceil(keys_a / 128), ceil(keys_b / 16)); with Top-K 2048 and a 128-key window:
//
//   kCluster   bank-A keys / CTA   bank-B keys / CTA   tiles / CTA   output dims merged / CTA
//      16             128                  8                1                 32
//       8             256                 16                2                 64
//       4             512                 32                4                128
//
//   tile row   0 ...................... 127 | 128 ........ 143
//   holds      bank-A keys [128 tile, +128)  | bank-B keys [16 tile, +16)    (of this CTA's share)
//
//   Q.K   each warp scores 16 rows x 8 heads, 36 MMA k-steps over the 576 dims:
//           warp   0    1    2    3    4    5    6    7   |   8
//           rows   0   16   32   48   64   80   96  112   |  128      (warp 8 = bank B)
//         the 8 lanes of one 16-byte shared-load phase read rows r and r + 4 of the warp's 16:
//         at the 592-byte row stride, r and r + 1 would collide in one bank group
//
//   P.V   warps 0..7 each own 64 output dims over all 144 rows; warp 8 owns none and waits:
//           warp   0       1        2      ...    7
//           dims   0..63   64..127  ...           448..511
//
//   Q.K and P.V split the tile differently (rows vs dims), so P goes through shared memory and
//   every warp's scores share one per-head max before P is formed.
//
// Per tile, all warps run the same phases in lockstep (no warp specialization):
//
//   wait kv_bar[tile % buffers] -> Q.K -> warp max --sync--> P to smem --sync--> P.V --+
//          ^                                                                           |
//          +-- sync, issue tile + buffers - 1 into the buffer the last tile used <-----+
//
//   The 8-head kernel issues tiles 0 and 1 up front, so with 2+ tiles per CTA the next tile's
//   gather overlaps this tile's compute. Its query is bulk-copied once per CTA (q_bar) and each
//   warp reads its Q^T fragments from those rows.
//
// Threads:
//   loads  thread 2r owns tile row r; the even thread issues the row's 576-byte bulk copy on
//          kv_bar and both threads zero-fill a masked row.
//   MMAs   lane = 4 lane_group + lane_in_group (PTX's groupID, threadID_in_group). In Q.K a lane
//          holds rows (16 warp + row_in_8, +8) x heads (2 lane_in_group, +1), row_in_8 the
//          lane_group permutation above (16-head kernel: the same rows as N); in P.V it holds
//          8 of its warp's 64 dims x the same two heads.
//
// Barriers:
//   kv_bar     CTA, per tile buffer, one phase per use (parity = (tile / buffers) & 1): 144
//              row-owner arrivals plus the bulk copies' bytes.
//   q_bar      CTA, 8-head kernel only, one phase: the query rows' bulk copies.
//   cluster    barrier.cluster arrive after barrier init, wait before the first push: no CTA writes
//              into another's shared memory before that CTA has started and initialized recv_bar.
//   recv_bar   CTA, one phase: one local arrival plus every byte the cluster pushes to this rank.
//
// Merge, after the last tile: rank r owns output dims [r 512 / kCluster, (r + 1) 512 / kCluster).
//
//   every rank's partial O [8 heads][512]  --st.async-->  the owner of each dim slice
//                                           (8-head kernel: straight from the P.V registers)
//   every rank's (max, sum) [8 heads]      --st.async-->  every rank
//   each rank waits on recv_bar for all kCluster contributions, rescales them, writes bf16 out:
//
//           rank 0       rank 1       ...   rank 15
//   out     dims 0..31   dims 32..63        dims 480..511       (128 dims per rank at kCluster 4)
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace sglang {

namespace device::glm_loop_fp8_decode {

inline constexpr uint32_t kDv = 512;   // V dims: the latent part of a KV row
inline constexpr uint32_t kDkv = 576;  // K dims: latent + RoPE
inline constexpr uint32_t kDrope = kDkv - kDv;
inline constexpr int kTileRowsA = 128;  // bank-A keys per tile, rows 0..127
inline constexpr int kTileRowsB = 16;   // bank-B keys per tile, rows 128..143
inline constexpr int kTileRows = kTileRowsA + kTileRowsB;
inline constexpr int kWarps = 9;    // Q.K: 16 rows per warp
inline constexpr int kPvWarps = 8;  // P.V: 64 dims per warp
inline constexpr int kThreads = kWarps * 32;
inline constexpr int kProbStride = kTileRows + 8;  // 16-bit elements per row of the P buffer
inline constexpr int kQkSteps = kDkv / 16;         // Q.K MMA k-steps
inline constexpr float kNegInf = -__builtin_huge_valf();
static_assert(2 * kTileRows == kThreads, "two threads per tile row");

struct Params {
  const bf16_t* __restrict__ q;
  int64_t q_row_stride, q_head_stride;
  const bf16_t* __restrict__ q_rope;
  int64_t q_rope_row_stride, q_rope_head_stride;
  const uint8_t* __restrict__ kv_a;
  int64_t kv_a_stride;  // bytes between consecutive KV slots
  const int32_t* __restrict__ idx_a;
  int64_t idx_a_stride;
  int keys_a;  // keys per CTA
  const uint8_t* __restrict__ kv_b;
  int64_t kv_b_stride;
  const int32_t* __restrict__ idx_b;
  int64_t idx_b_stride;
  int keys_b;
  const uint8_t* __restrict__ valid_rows;  // nullptr, or 0 for a row whose output is zero
  bf16_t* __restrict__ out;
  int64_t out_row_stride, out_head_stride;
  int head_groups;
  float scale_log2;  // sm_scale * log2(e)
};

namespace ptx {

#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)
inline constexpr bool kUseF16Mma = false;
#else
inline constexpr bool kUseF16Mma = true;
#endif

SGL_DEVICE uint32_t e4m3x2_to_mma_x2(uint16_t v) {  // exact
  uint32_t r;
  if constexpr (!kUseF16Mma) {
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
#endif
  } else {
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
  }
  return r;
}

SGL_DEVICE uint32_t bf16x2_to_mma_x2(uint32_t b) {
  if constexpr (!kUseF16Mma) {
    return b;
  } else {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
    const __half2 h = __float22half2_rn(f);
    return *reinterpret_cast<const uint32_t*>(&h);
  }
}

SGL_DEVICE uint16_t float_to_prob_u16(float p) {
  if constexpr (!kUseF16Mma) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(p));
  } else {
    return __half_as_ushort(__float2half_rn(p));
  }
}

SGL_DEVICE void
mma_m16n8k16_kv(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  if constexpr (!kUseF16Mma) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
}

SGL_DEVICE void ldmatrix_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

SGL_DEVICE uint32_t cluster_ctarank() {
  uint32_t rank;
  asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  return rank;
}

/// \brief The same shared-memory offset in the window of cluster rank `rank`.
SGL_DEVICE uint32_t mapa_shared(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}

/// \brief Remote store whose bytes are counted on the receiver's transaction barrier.
SGL_DEVICE void st_async_v4(uint32_t remote_addr, float4 v, uint32_t remote_bar) {
  asm volatile(
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(remote_addr),
      "f"(v.x),
      "f"(v.y),
      "f"(v.z),
      "f"(v.w),
      "r"(remote_bar)
      : "memory");
}

SGL_DEVICE void st_async_v2(uint32_t remote_addr, float2 v, uint32_t remote_bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" ::"r"(remote_addr),
               "f"(v.x),
               "f"(v.y),
               "r"(remote_bar)
               : "memory");
}

SGL_DEVICE void barrier_cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}

SGL_DEVICE void barrier_cluster_wait() {
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}

SGL_DEVICE void cp_async_commit_group() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

SGL_DEVICE void cp_async_wait_all() {
  asm volatile("cp.async.wait_group 0;" ::: "memory");
}

// The "memory" clobber keeps the shared-memory reads that follow from being hoisted above the
// wait; the shared ptx::mbar_wait_parity has none, and the merge reads straight after its wait.
SGL_DEVICE void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "WAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_%=;\n\t}\n" ::"r"(device::ptx::to_shared(bar)),
      "r"(parity)
      : "memory");
}

}  // namespace ptx

// The low / high fp8 pair of a 32-bit word as an MMA operand (bf16x2 on CUDA 13.2+, f16x2 on CUDA 13.0-13.1).
SGL_DEVICE uint32_t fp8_lo(uint32_t w) {
  return ptx::e4m3x2_to_mma_x2(static_cast<uint16_t>(w));
}

SGL_DEVICE uint32_t fp8_hi(uint32_t w) {
  return ptx::e4m3x2_to_mma_x2(static_cast<uint16_t>(w >> 16));
}

// One key per tile row, contiguous (one bulk copy per row), addressed in 16-byte chunks. Rows
// are padded by 16 bytes, an odd number of 16-byte units, so P.V's 32-bit column reads across
// consecutive rows are bank-conflict free.
struct KvLayout {
  static constexpr int kRowBytes = kDkv;
  static constexpr int kRowStride = kRowBytes + 16;
  static constexpr int kChunksPerRow = kRowBytes / 16;
  SGL_DEVICE static int offset(int row, int chunk) {
    return row * kRowStride + 16 * chunk;
  }
};
static_assert(KvLayout::kRowBytes % 16 == 0, "bulk copies move 16-byte units");

// P.V (8 heads): warp w owns chunks 4w .. 4w + 3 as pairs (4w + 2j, 4w + 2j + 1), j = 0, 1;
// lanes with lane_group < 4 read the first chunk of a pair, the others the second.
SGL_DEVICE int pv_chunk(int warp, int pair) {
  return 4 * warp + 2 * pair;
}

template <int kHeads, uint32_t kCluster>
struct SharedStorage {
  static_assert(kHeads == 8 || kHeads == 16);
  static constexpr int kSliceDims = kDv / kCluster;       // output dims each rank merges and stores
  static constexpr int kKvBuffers = kHeads == 8 ? 2 : 1;  // the 16-head layout has room for one
  // KV tiles; in the 16-head kernel kv_tile[0] holds this CTA's fp32 partial O [16][512] after the
  // last tile.
  uint8_t kv_tile[kKvBuffers][kTileRows * KvLayout::kRowStride];
  float recv_out[kCluster][kHeads][kSliceDims];  // every rank's partial O for this rank's dim slice
  float recv_max_sum[kCluster][kHeads][2];       // every rank's (max, sum) per head
  uint16_t probs[kHeads][kProbStride];           // P in bf16, [head][tile row]
  float warp_max[kWarps][kHeads];
  float warp_sum[kWarps][kHeads];
  uint8_t row_valid[kKvBuffers][kTileRows];
  uint8_t warp_has_valid[kWarps];
  // 16-head kernel: Q A-fragments, [k-step][lane] = {a0, a1, a2, a3}.
  uint4 q_frag[kHeads == 8 ? 1 : kQkSteps][32];
  // The bf16 query rows, padded by 16 bytes (16-head kernel: staged for the fragment reorder).
  alignas(16) bf16_t q_staging[kHeads][kDkv + 8];
  alignas(8) uint64_t kv_bar[kKvBuffers];  // one phase per use: every row owner arrives, bulk bytes land
  alignas(8) uint64_t q_bar;               // 8-head kernel: the query rows' bulk copies
  alignas(8) uint64_t recv_bar;            // completes once every rank's pushes to this CTA have landed
};
static_assert(
    kDv * sizeof(float) * 16 <= sizeof(SharedStorage<16, 16>::kv_tile[0]), "the partial must fit in the KV tile");

// A CTA's coordinates plus the steps both kernels share: barrier init, Q staging, KV tile loads
// and the cluster merge.
template <int kHeads, uint32_t kCluster>
struct CtaContext {
  using Storage = SharedStorage<kHeads, kCluster>;
  static constexpr int kSliceDims = Storage::kSliceDims;
  static constexpr uint32_t kRecvBytes = kCluster * (kHeads * kSliceDims * 4 + kHeads * 2 * 4);

  const Params& params;
  Storage& smem;
  int rank;        // cluster rank: which share of each bank's keys
  int row;         // query row
  int head_begin;  // first head of this CTA's group
  int tid, warp, lane;
  int lane_group;     // lane / 4, PTX's groupID in MMA fragments
  int lane_in_group;  // lane % 4, PTX's threadID_in_group
  int num_tiles;

  SGL_DEVICE CtaContext(const Params& p, Storage& s) : params(p), smem(s) {
    rank = static_cast<int>(ptx::cluster_ctarank());
    const int z = blockIdx.z;
    row = z / params.head_groups;
    head_begin = (z % params.head_groups) * kHeads;
    tid = threadIdx.x;
    warp = tid >> 5;
    lane = tid & 31;
    lane_group = lane >> 2;
    lane_in_group = lane & 3;
    num_tiles =
        max((params.keys_a + kTileRowsA - 1) / kTileRowsA,  //
            (params.keys_b + kTileRowsB - 1) / kTileRowsB);
  }

  // Tile `tile` holds bank-A keys [tile * kTileRowsA, ...) in rows 0..127 and bank-B keys
  // [tile * kTileRowsB, ...) in rows 128..143 of this CTA's share.
  SGL_DEVICE int bank_a_keys(int tile) const {
    return max(0, min(kTileRowsA, params.keys_a - tile * kTileRowsA));
  }
  SGL_DEVICE int bank_b_keys(int tile) const {
    return max(0, min(kTileRowsB, params.keys_b - tile * kTileRowsB));
  }

  // Merge receive barrier: one arrival (ours, now) plus the bytes every rank pushes here.
  // Every CTA of the cluster must be running, with its barriers initialized, before any
  // remote shared-memory access; the matching wait sits just before the merge's pushes.
  SGL_DEVICE void init_barriers() {
    if (tid == 0) {
      device::ptx::mbar_init(&smem.recv_bar, 1);
      device::ptx::mbar_init(&smem.q_bar, 1);
      for (int buffer = 0; buffer < Storage::kKvBuffers; ++buffer)
        device::ptx::mbar_init(&smem.kv_bar[buffer], kTileRows);
      device::ptx::mbar_arrive_expect_tx(&smem.recv_bar, kRecvBytes);
      device::ptx::fence_barrier_init();
    }
    ptx::barrier_cluster_arrive_relaxed();
    __syncthreads();
  }

  // The query does not depend on any index: 16-byte cp.async chunks into the bf16 staging
  // rows, reordered into MMA fragments while the KV rows are in flight.
  SGL_DEVICE void stage_query() {
    constexpr uint32_t kChunksPerHead = kDkv / 8;
    for (int chunk = tid; chunk < kHeads * (int)kChunksPerHead; chunk += kThreads) {
      const int head = chunk / kChunksPerHead, dim = (chunk % kChunksPerHead) * 8;
      const bf16_t* src = dim < (int)kDv
                              ? params.q + row * params.q_row_stride + (head_begin + head) * params.q_head_stride + dim
                              : params.q_rope + row * params.q_rope_row_stride +
                                    (head_begin + head) * params.q_rope_head_stride + (dim - (int)kDv);
      device::ptx::cp_async_16B(device::ptx::to_shared(&smem.q_staging[head][dim]), src);
    }
    ptx::cp_async_commit_group();
  }

  // Thread 2r owns tile row r: one bulk copy counted on kv_bar. A row without a key is
  // zero-filled by both threads of its pair, since stale bytes could decode to NaN and P.V
  // would turn 0 * NaN into NaN.
  // The KV slot of this thread's tile row, -1 if the row has no key.
  SGL_DEVICE int load_slot(int tile) const {
    const int r = tid >> 1;
    int slot = -1;
    if (r < kTileRowsA) {
      if (r < bank_a_keys(tile))
        slot = __ldg(params.idx_a + row * params.idx_a_stride + rank * params.keys_a + tile * kTileRowsA + r);
    } else if (r - kTileRowsA < bank_b_keys(tile)) {
      slot =
          __ldg(params.idx_b + row * params.idx_b_stride + rank * params.keys_b + tile * kTileRowsB + r - kTileRowsA);
    }
    return slot;
  }

  SGL_DEVICE void issue_tile(int tile) {
    issue_tile(tile, load_slot(tile));
  }

  // Tile `tile` goes into buffer tile % kKvBuffers.
  SGL_DEVICE void issue_tile(int tile, int slot) {
    const int r = tid >> 1;
    const bool is_bank_a = r < kTileRowsA;
    const bool has_key = slot >= 0;
    const int buffer = tile % Storage::kKvBuffers;
    uint8_t* dst = smem.kv_tile[buffer] + KvLayout::offset(r, 0);
    if ((tid & 1) == 0) {
      smem.row_valid[buffer][r] = has_key;
      if (has_key) {
        device::ptx::mbar_arrive_expect_tx(&smem.kv_bar[buffer], KvLayout::kRowBytes);
        const uint8_t* src = is_bank_a ? params.kv_a + static_cast<int64_t>(slot) * params.kv_a_stride
                                       : params.kv_b + static_cast<int64_t>(slot) * params.kv_b_stride;
        device::ptx::cp_async_bulk_g2s(dst, src, KvLayout::kRowBytes, &smem.kv_bar[buffer]);
      } else {
        device::ptx::mbar_arrive(&smem.kv_bar[buffer]);
      }
    }
    const bool warp_has_any = __any_sync(0xffffffffu, has_key);
    if (!has_key && warp_has_any) {
#pragma unroll
      for (int j = 0; j < KvLayout::kChunksPerRow / 2; ++j)
        *reinterpret_cast<uint4*>(dst + 16 * ((tid & 1) + 2 * j)) = make_uint4(0, 0, 0, 0);
    }
  }

  // Pushes float4 f of the partial O (head f / 128, dims 4 (f % 128) .. +3) to the rank owning
  // that dim slice.
  SGL_DEVICE void push_partial(const float* partial) {
    const uint32_t recv_bar = device::ptx::to_shared(&smem.recv_bar);
    for (int f = tid; f < kHeads * (int)kDv / 4; f += kThreads) {
      const int head = f / (kDv / 4), dim = 4 * (f % (kDv / 4));
      const int owner = dim / kSliceDims, slice_dim = dim % kSliceDims;
      ptx::st_async_v4(
          ptx::mapa_shared(device::ptx::to_shared(&smem.recv_out[rank][head][slice_dim]), owner),
          *reinterpret_cast<const float4*>(&partial[head * kDv + dim]),
          ptx::mapa_shared(recv_bar, owner));
    }
  }

  // Sends this CTA's (max, sum) of `head` to every rank; `max_sum` is one float2 (or, for two
  // adjacent heads, one float4) so each rank receives it in a single remote store.
  template <typename T>
  SGL_DEVICE void broadcast_max_sum(int head, T max_sum) {
    const uint32_t recv_bar = device::ptx::to_shared(&smem.recv_bar);
#pragma unroll
    for (int dst = 0; dst < (int)kCluster; ++dst) {
      const uint32_t addr = ptx::mapa_shared(device::ptx::to_shared(&smem.recv_max_sum[rank][head][0]), dst);
      if constexpr (sizeof(T) == sizeof(float4)) {
        ptx::st_async_v4(addr, max_sum, ptx::mapa_shared(recv_bar, dst));
      } else {
        ptx::st_async_v2(addr, max_sum, ptx::mapa_shared(recv_bar, dst));
      }
    }
  }

  // Waits for this CTA's slice from every rank, then writes dims
  // [rank * kSliceDims, (rank + 1) * kSliceDims) of all kHeads heads. No cluster-wide barrier:
  // every rank waits for all bytes addressed to it, so no CTA exits while a push to it is in flight.
  SGL_DEVICE void merge_and_store() {
    ptx::mbar_wait(&smem.recv_bar, 0);
    // An even power of two that divides kSliceDims, so a thread's dims stay in one head and
    // pair into bf16x2.
    constexpr int kDimsPerThread = kHeads * kSliceDims / kThreads >= 4 ? 4 : 2;
    static_assert(kSliceDims % kDimsPerThread == 0);
    const bool row_ok = params.valid_rows == nullptr || params.valid_rows[row] != 0;
    for (int flat = tid * kDimsPerThread; flat < kHeads * kSliceDims; flat += kThreads * kDimsPerThread) {
      const int head = flat / kSliceDims, slice_dim = flat % kSliceDims;
      float max_all = kNegInf;
#pragma unroll
      for (int src = 0; src < (int)kCluster; ++src)
        max_all = fmaxf(max_all, smem.recv_max_sum[src][head][0]);
      float weighted_out[kDimsPerThread] = {};
      float weight_sum = 0.f;
#pragma unroll
      for (int src = 0; src < (int)kCluster; ++src) {
        const float src_max = smem.recv_max_sum[src][head][0];
        const float weight = src_max == kNegInf ? 0.f : exp2f(src_max - max_all);
        weight_sum += weight * smem.recv_max_sum[src][head][1];
#pragma unroll
        for (int e = 0; e < kDimsPerThread; ++e)
          weighted_out[e] += weight * smem.recv_out[src][head][slice_dim + e];
      }
      const float inv = (row_ok && weight_sum > 0.f) ? 1.f / weight_sum : 0.f;
      bf16_t* out = params.out + row * params.out_row_stride + (head_begin + head) * params.out_head_stride +
                    rank * kSliceDims + slice_dim;
#pragma unroll
      for (int e = 0; e < kDimsPerThread; e += 2)
        *reinterpret_cast<bf16x2_t*>(out + e) = __floats2bfloat162_rn(weighted_out[e] * inv, weighted_out[e + 1] * inv);
    }
  }
};

/// \brief 8 heads per group: S^T = K Q^T and O^T = V^T P^T, the heads as the MMA's N.
//
// MMA roles (m16n8k16; M x K by K x N):
//   Q.K  A = K, 16 rows of the warp x 16 dims;  B = Q^T, 16 dims x 8 heads  -> S^T [16 rows][8 heads]
//   P.V  A = V^T, 16 dims x 16 rows;            B = P^T, 16 rows x 8 heads  -> O^T [16 dims][8 heads]
// so a lane's softmax state is heads 2 lane_in_group and 2 lane_in_group + 1 in both MMAs.
// The heads are N because 8 heads as M would leave half of every 16-row MMA as padding.
template <uint32_t kCluster>
__global__ void __launch_bounds__(kThreads) fp8_sparse_decode_h8_kernel(const __grid_constant__ Params params) {
  constexpr int kHeads = 8;
  using Context = CtaContext<kHeads, kCluster>;
  using Storage = typename Context::Storage;
  extern __shared__ __align__(128) uint8_t smem_raw[];
  Storage& smem = *reinterpret_cast<Storage*>(smem_raw);
  Context cta(params, smem);
  const int tid = cta.tid, warp = cta.warp, lane = cta.lane;
  const int lane_group = cta.lane_group, lane_in_group = cta.lane_in_group;

  // Initialize cluster barriers while the primary kernel (e.g. decode_prep) finishes under PDL,
  // then wait before touching global memory.
  cta.init_barriers();
  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();
  const int slot0 = cta.num_tiles > 0 ? cta.load_slot(0) : -1;
  const int slot1 = cta.num_tiles > 1 ? cta.load_slot(1) : -1;
  // The query, once per CTA: lanes 0..15 of warp 0 bulk-copy head h's latent (1024 B) and RoPE
  // (128 B) parts on q_bar.
  if (warp == 0) {
    if (lane == 0) device::ptx::mbar_arrive_expect_tx(&smem.q_bar, kHeads * kDkv * 2);
    __syncwarp();
    if (lane < 2 * kHeads) {
      const int head = lane >> 1;
      const bool rope = lane & 1;
      const bf16_t* src =
          rope
              ? params.q_rope + cta.row * params.q_rope_row_stride + (cta.head_begin + head) * params.q_rope_head_stride
              : params.q + cta.row * params.q_row_stride + (cta.head_begin + head) * params.q_head_stride;
      device::ptx::cp_async_bulk_g2s(
          &smem.q_staging[head][rope ? kDv : 0], src, rope ? kDrope * 2 : kDv * 2, &smem.q_bar);
    }
  }
  if (cta.num_tiles > 0) cta.issue_tile(0, slot0);
  if (cta.num_tiles > 1) cta.issue_tile(1, slot1);

  // ---- Q^T fragments (B operand), held in registers ----
  // k-step 4J + i covers dims D = 64J + 16 lane_in_group + 4i + {0..3}; k slots (2t, 2t+1) hold
  // (D, D+1) and (2t+8, 2t+9) hold (D+2, D+3), matching fp8_lo / fp8_hi of one K word. So
  // k-steps 4J .. 4J + 3 of a lane are dims [64J + 16t, +16) of head lane_group, in order.
  const float score_scale = params.scale_log2;
  uint32_t q_regs[kQkSteps][2];
  ptx::mbar_wait(&smem.q_bar, 0);
#pragma unroll
  for (int J = 0; J < 9; ++J) {
    const uint4* src = reinterpret_cast<const uint4*>(&smem.q_staging[lane_group][64 * J + 16 * lane_in_group]);
    const uint4 v0 = src[0], v1 = src[1];
    q_regs[4 * J + 0][0] = ptx::bf16x2_to_mma_x2(v0.x);
    q_regs[4 * J + 0][1] = ptx::bf16x2_to_mma_x2(v0.y);
    q_regs[4 * J + 1][0] = ptx::bf16x2_to_mma_x2(v0.z);
    q_regs[4 * J + 1][1] = ptx::bf16x2_to_mma_x2(v0.w);
    q_regs[4 * J + 2][0] = ptx::bf16x2_to_mma_x2(v1.x);
    q_regs[4 * J + 2][1] = ptx::bf16x2_to_mma_x2(v1.y);
    q_regs[4 * J + 3][0] = ptx::bf16x2_to_mma_x2(v1.z);
    q_regs[4 * J + 3][1] = ptx::bf16x2_to_mma_x2(v1.w);
  }

  // Online softmax state for heads 2 lane_in_group, +1 (the same in every lane with that
  // lane_in_group); run_sum covers only this lane's keys until the end.
  float run_max[2] = {kNegInf, kNegInf}, run_sum[2] = {0.f, 0.f};
  // O^T accumulators: m-tiles 2j and 2j + 1 come from chunk pair j; the partial store maps them to dims.
  float out_acc[4][4] = {};

  for (int tile = 0; tile < cta.num_tiles; ++tile) {
    const int keys_a = cta.bank_a_keys(tile), keys_b = cta.bank_b_keys(tile);
    // Tile + 1 goes into the buffer the previous tile used (tiles 0 and 1 were issued up front).
    if (tile > 0 && tile + 1 < cta.num_tiles) {
      __syncthreads();  // every warp is done reading the previous tile
      // Generic-proxy reads of the buffer must be ordered before the bulk copies' writes.
      device::ptx::fence_proxy_async_shared();
      cta.issue_tile(tile + 1);
    }
    const int buffer = tile % Storage::kKvBuffers;
    ptx::mbar_wait(&smem.kv_bar[buffer], (tile / Storage::kKvBuffers) & 1);
    __syncthreads();  // valid flags and zero-filled rows
    const uint8_t* kv = smem.kv_tile[buffer];

    // ---- Q.K: S^T = K Q^T for this warp's 16 rows (row_lo, row_hi = row_lo + 8 per lane) ----
    float score[4] = {0.f, 0.f, 0.f, 0.f};
    // Lane groups 2i and 2i + 1 share a 16-byte load phase: rows 4 apart keep it bank-conflict free.
    const int row_in_8 = (lane_group >> 1) | ((lane_group & 1) << 2);
    const int row_lo = 16 * warp + row_in_8, row_hi = row_lo + 8;
    const bool valid_lo = smem.row_valid[buffer][row_lo], valid_hi = smem.row_valid[buffer][row_hi];
    const bool warp_has_keys =
        (warp < kPvWarps ? 16 * warp < keys_a : keys_b > 0) && (__ballot_sync(0xffffffffu, valid_lo || valid_hi) != 0);
    if (lane == 0) smem.warp_has_valid[warp] = warp_has_keys;
    if (warp_has_keys) {
      float score_part[4][4] = {};  // independent accumulators keep each MMA dependency chain short
#pragma unroll
      for (int J = 0; J < 9; ++J) {  // 64 dims per J: 16-byte chunk 4J + lane_in_group of each row
        const uint4 k_lo = *reinterpret_cast<const uint4*>(kv + KvLayout::offset(row_lo, 4 * J + lane_in_group));
        const uint4 k_hi = *reinterpret_cast<const uint4*>(kv + KvLayout::offset(row_hi, 4 * J + lane_in_group));
        const uint32_t words_lo[4] = {k_lo.x, k_lo.y, k_lo.z, k_lo.w};
        const uint32_t words_hi[4] = {k_hi.x, k_hi.y, k_hi.z, k_hi.w};
#pragma unroll
        for (int i = 0; i < 4; ++i)
          ptx::mma_m16n8k16_kv(
              score_part[i],
              fp8_lo(words_lo[i]),
              fp8_lo(words_hi[i]),
              fp8_hi(words_lo[i]),
              fp8_hi(words_hi[i]),
              q_regs[4 * J + i][0],
              q_regs[4 * J + i][1]);
      }
#pragma unroll
      for (int e = 0; e < 4; ++e)
        score[e] = (score_part[0][e] + score_part[1][e]) + (score_part[2][e] + score_part[3][e]);
    }
    // score: [0] row_lo head 2t, [1] row_lo 2t+1, [2] row_hi 2t, [3] row_hi 2t+1 (t = lane_in_group).
    float logit[4];
    logit[0] = valid_lo ? score[0] * score_scale : kNegInf;
    logit[1] = valid_lo ? score[1] * score_scale : kNegInf;
    logit[2] = valid_hi ? score[2] * score_scale : kNegInf;
    logit[3] = valid_hi ? score[3] * score_scale : kNegInf;

    // ---- Softmax: tile max across all 9 warps, then P for this warp's rows ----
    // Every P must share one max: a P.V MMA sums over rows that different warps scored.
    {
      float max0 = fmaxf(logit[0], logit[2]), max1 = fmaxf(logit[1], logit[3]);
#pragma unroll
      for (int offset = 4; offset < 32; offset <<= 1) {  // across the 8 lane groups
        max0 = fmaxf(max0, __shfl_xor_sync(0xffffffffu, max0, offset));
        max1 = fmaxf(max1, __shfl_xor_sync(0xffffffffu, max1, offset));
      }
      if (lane_group == 0) {
        smem.warp_max[warp][2 * lane_in_group] = max0;
        smem.warp_max[warp][2 * lane_in_group + 1] = max1;
      }
    }
    __syncthreads();
    float alpha[2];  // rescale of the running state from the old max to the new one
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int head = 2 * lane_in_group + c;
      float tile_max = smem.warp_max[0][head];
#pragma unroll
      for (int w = 1; w < kWarps; ++w)
        tile_max = fmaxf(tile_max, smem.warp_max[w][head]);
      const float new_max = tile == 0 ? tile_max : fmaxf(run_max[c], tile_max);
      const float exp_ref = new_max == kNegInf ? 0.f : new_max;
      alpha[c] = tile == 0 ? 0.f : exp2f(run_max[c] - exp_ref);  // exp2(-inf) = 0
      const float p_lo = exp2f(logit[c] - exp_ref), p_hi = exp2f(logit[2 + c] - exp_ref);
      smem.probs[head][row_lo] = ptx::float_to_prob_u16(p_lo);
      smem.probs[head][row_hi] = ptx::float_to_prob_u16(p_hi);
      // Running sums stay per lane (alpha is the same in every lane); summed after the loop.
      run_sum[c] = tile == 0 ? (p_lo + p_hi) : (run_sum[c] * alpha[c] + (p_lo + p_hi));
      run_max[c] = new_max;
    }
    __syncthreads();  // P visible to every warp

    // ---- P.V: O^T += V^T P^T for this warp's 64 output dims (warps 0..7) ----
    if (tile > 0) {
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        out_acc[m][0] *= alpha[0];
        out_acc[m][1] *= alpha[1];
        out_acc[m][2] *= alpha[0];
        out_acc[m][3] *= alpha[1];
      }
    }
    // Skip 16-row slices whose keys are all masked (including empty bank-B on single-bank layers).
    if (warp < kPvWarps)
#pragma unroll
      for (int k_step = 0; k_step < kTileRows / 16; ++k_step) {  // 16 tile rows per MMA
        if (!smem.warp_has_valid[k_step]) continue;
        const int row0 = 16 * k_step;
        // B = P^T: rows (row0 + 2t, +1) and (row0 + 2t + 8, +9) of head lane_group.
        const uint32_t p_frag0 = *reinterpret_cast<const uint32_t*>(&smem.probs[lane_group][row0 + 2 * lane_in_group]);
        const uint32_t p_frag1 =
            *reinterpret_cast<const uint32_t*>(&smem.probs[lane_group][row0 + 2 * lane_in_group + 8]);
        const int r0 = row0 + 2 * lane_in_group, r8 = r0 + 8;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          // A = V^T: one 32-bit word = dims D .. D+3 of one row, feeding m-tiles 2j (D, D+1)
          // and 2j+1 (D+2, D+3).
          const int chunk = pv_chunk(warp, j) + (lane_group >> 2);
          const int byte = 4 * (lane_group & 3);
          const uint32_t v_r0 = *reinterpret_cast<const uint32_t*>(kv + KvLayout::offset(r0, chunk) + byte);
          const uint32_t v_r1 = *reinterpret_cast<const uint32_t*>(kv + KvLayout::offset(r0 + 1, chunk) + byte);
          const uint32_t v_r8 = *reinterpret_cast<const uint32_t*>(kv + KvLayout::offset(r8, chunk) + byte);
          const uint32_t v_r9 = *reinterpret_cast<const uint32_t*>(kv + KvLayout::offset(r8 + 1, chunk) + byte);
          // Byte order (row r dim d, row r+1 dim d, row r dim d+1, row r+1 dim d+1):
          // fp8_lo gives dim d over rows (r, r+1), fp8_hi dim d+1.
          const uint32_t d01_r01 = __byte_perm(v_r0, v_r1, 0x5140), d01_r89 = __byte_perm(v_r8, v_r9, 0x5140);
          const uint32_t d23_r01 = __byte_perm(v_r0, v_r1, 0x7362), d23_r89 = __byte_perm(v_r8, v_r9, 0x7362);
          ptx::mma_m16n8k16_kv(
              out_acc[2 * j], fp8_lo(d01_r01), fp8_hi(d01_r01), fp8_lo(d01_r89), fp8_hi(d01_r89), p_frag0, p_frag1);
          ptx::mma_m16n8k16_kv(
              out_acc[2 * j + 1], fp8_lo(d23_r01), fp8_hi(d23_r01), fp8_lo(d23_r89), fp8_hi(d23_r89), p_frag0, p_frag1);
        }
      }
  }

  // ---- Cluster merge ----
  // The partial O goes from the P.V registers to the rank owning each dim slice: per head
  // 2t + c, 4 dims of chunk pair j (elements c and c + 2 of out_acc[2j] and out_acc[2j + 1]).
  ptx::barrier_cluster_wait();
  if (warp < kPvWarps) {
    const uint32_t recv_bar = device::ptx::to_shared(&smem.recv_bar);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int dim = 16 * (pv_chunk(warp, j) + (lane_group >> 2)) + 4 * (lane_group & 3);
      const uint32_t owner = dim / Context::kSliceDims, slice_dim = dim % Context::kSliceDims;
#pragma unroll
      for (int c = 0; c < 2; ++c)
        ptx::st_async_v4(
            ptx::mapa_shared(device::ptx::to_shared(&smem.recv_out[cta.rank][2 * lane_in_group + c][slice_dim]), owner),
            make_float4(out_acc[2 * j][c], out_acc[2 * j][c + 2], out_acc[2 * j + 1][c], out_acc[2 * j + 1][c + 2]),
            ptx::mapa_shared(recv_bar, owner));
    }
  }
  // Per-head sums: across the 8 lane groups, then across warps.
#pragma unroll
  for (int c = 0; c < 2; ++c)
#pragma unroll
    for (int offset = 4; offset < 32; offset <<= 1)
      run_sum[c] += __shfl_xor_sync(0xffffffffu, run_sum[c], offset);
  if (lane_group == 0) {
    smem.warp_sum[warp][2 * lane_in_group] = run_sum[0];
    smem.warp_sum[warp][2 * lane_in_group + 1] = run_sum[1];
  }
  __syncthreads();
  // (max, sum) of heads 2t, 2t + 1 go to every rank, from warp 0's lanes with lane_group == 0.
  if (warp == 0 && lane_group == 0) {
    const int head_a = 2 * lane_in_group;
    float sum_a = 0.f, sum_b = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      sum_a += smem.warp_sum[w][head_a];
      sum_b += smem.warp_sum[w][head_a + 1];
    }
    cta.broadcast_max_sum(head_a, make_float4(run_max[0], sum_a, run_max[1], sum_b));
  }
  cta.merge_and_store();
}

/// \brief 16 heads per group: S = Q K^T and O = P V, the heads as the MMA's M.
//
// MMA roles (m16n8k16; M x K by K x N):
//   Q.K  A = Q, 16 heads x 16 dims;    B = K^T, 16 dims x 8 rows (2 N-tiles per warp) -> S [16 heads][8 rows]
//   P.V  A = P, 16 heads x 16 rows;    B = V, 16 rows x 8 dims (8 N-tiles per warp)   -> O [16 heads][8 dims]
// so a lane's softmax state is heads lane_group and lane_group + 8 in both MMAs.
// P.V reads P with ldmatrix.x4: every warp needs P for every row, since holding O for all
// 512 dims per warp would take 256 accumulator registers. Each warp's 64 V dims are 8 N-tiles,
// permuted so a lane owns 4 consecutive bytes per 32-dim group and one 32-bit load per row
// feeds 4 N-tiles.
template <uint32_t kCluster>
__global__ void __launch_bounds__(kThreads) fp8_sparse_decode_h16_kernel(const __grid_constant__ Params params) {
  constexpr int kHeads = 16;
  using Context = CtaContext<kHeads, kCluster>;
  using Storage = typename Context::Storage;
  extern __shared__ __align__(128) uint8_t smem_raw[];
  Storage& smem = *reinterpret_cast<Storage*>(smem_raw);
  Context cta(params, smem);
  const int tid = cta.tid, warp = cta.warp, lane = cta.lane;
  const int lane_group = cta.lane_group, lane_in_group = cta.lane_in_group;
  // Q A-fragments: q_a_frag[k_step][lane] = {a0, a1, a2, a3} (in the q_frag storage).
  uint4(*q_a_frag)[32] = reinterpret_cast<uint4(*)[32]>(&smem.q_frag[0][0]);

  cta.init_barriers();
  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();
  cta.stage_query();
  if (cta.num_tiles > 0) cta.issue_tile(0);

  // ---- Q A-fragments, reordered in shared memory ----
  // k-step 4J + i covers dims D = 64J + 16 lane_in_group + 4i + {0..3}: a0 / a2 = head g,
  // dims (D, D+1) / (D+2, D+3); a1 / a3 = head g + 8 (g = lane_group).
  ptx::cp_async_wait_all();
  __syncthreads();
  const float score_scale = params.scale_log2;
  {
    constexpr int kQPairs = kHeads * kDkv / 2;
    constexpr int kPairsPerThread = (kQPairs + kThreads - 1) / kThreads;
    uint32_t* q_frag_words = reinterpret_cast<uint32_t*>(&q_a_frag[0][0]);
#pragma unroll
    for (int k = 0; k < kPairsPerThread; ++k) {
      const int pair = tid + k * kThreads;
      if (pair < kQPairs) {
        const int head = pair / (kDkv / 2), dim = 2 * (pair % (kDkv / 2));
        const int k_step = 4 * (dim >> 6) + ((dim >> 2) & 3);
        const int dst_lane_in_group = (dim >> 4) & 3, hi_slot = (dim >> 1) & 1, upper_head = head >> 3;
        q_frag_words[(k_step * 32 + 4 * (head & 7) + dst_lane_in_group) * 4 + 2 * hi_slot + upper_head] =
            ptx::bf16x2_to_mma_x2(*reinterpret_cast<const uint32_t*>(&smem.q_staging[head][dim]));
      }
    }
  }
  __syncthreads();

  // Online softmax state for heads lane_group and lane_group + 8 (the same in every lane with
  // that lane_group); run_sum covers only this warp's keys until the end.
  float run_max[2] = {kNegInf, kNegInf}, run_sum[2] = {0.f, 0.f};
  float out_acc[8][4] = {};  // N-tile 4q + j: dims 64 warp + 32q + 4x + j for column x
  uint16_t* probs_u16 = &smem.probs[0][0];

  for (int tile = 0; tile < cta.num_tiles; ++tile) {
    const int keys_a = cta.bank_a_keys(tile), keys_b = cta.bank_b_keys(tile);
    if (tile > 0) {
      __syncthreads();
      device::ptx::fence_proxy_async_shared();
      cta.issue_tile(tile);
    }
    const int buffer = tile % Storage::kKvBuffers;
    ptx::mbar_wait(&smem.kv_bar[buffer], (tile / Storage::kKvBuffers) & 1);
    __syncthreads();
    const uint8_t* kv = smem.kv_tile[buffer];

    // ---- Q.K: S = Q K^T, this warp's rows 16 warp + 8 nt + {0..7} as N-tile nt ----
    float score[2][4] = {};
    // Rows 4 apart per 16-byte load phase, as in the 8-head kernel: column 2t of N-tile nt is
    // then row 16 warp + 8 nt + t and column 2t + 1 is that row + 4.
    const int row_lo = 16 * warp + ((lane_group >> 1) | ((lane_group & 1) << 2)), row_hi = row_lo + 8;
    const bool warp_has_keys = (warp < kPvWarps ? 16 * warp < keys_a : keys_b > 0) &&
                               (__ballot_sync(0xffffffffu, lane < 16 && smem.row_valid[buffer][16 * warp + lane]) != 0);
    if (lane == 0) smem.warp_has_valid[warp] = warp_has_keys;
    if (warp_has_keys) {
      float score_part[2][2][4] = {};  // [nt][i & 1]: two independent chains per N-tile
#pragma unroll
      for (int J = 0; J < 9; ++J) {
        const uint4 k_lo = *reinterpret_cast<const uint4*>(kv + KvLayout::offset(row_lo, 4 * J + lane_in_group));
        const uint4 k_hi = *reinterpret_cast<const uint4*>(kv + KvLayout::offset(row_hi, 4 * J + lane_in_group));
        const uint32_t words_lo[4] = {k_lo.x, k_lo.y, k_lo.z, k_lo.w};
        const uint32_t words_hi[4] = {k_hi.x, k_hi.y, k_hi.z, k_hi.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint4 qv = q_a_frag[4 * J + i][lane];
          ptx::mma_m16n8k16_kv(score_part[0][i & 1], qv.x, qv.y, qv.z, qv.w, fp8_lo(words_lo[i]), fp8_hi(words_lo[i]));
          ptx::mma_m16n8k16_kv(score_part[1][i & 1], qv.x, qv.y, qv.z, qv.w, fp8_lo(words_hi[i]), fp8_hi(words_hi[i]));
        }
      }
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e)
          score[nt][e] = score_part[nt][0][e] + score_part[nt][1][e];
    }
    // score[nt]: [0] head g row k(nt), [1] head g row k(nt)+4, [2] / [3] head g + 8;
    // k(nt) = 16 warp + 8 nt + lane_in_group.
    float logit[2][4];
    float max_lo_hi[2] = {kNegInf, kNegInf};
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int k = 16 * warp + 8 * nt + lane_in_group;
      const bool valid0 = smem.row_valid[buffer][k], valid1 = smem.row_valid[buffer][k + 4];
      logit[nt][0] = valid0 ? score[nt][0] * score_scale : kNegInf;
      logit[nt][1] = valid1 ? score[nt][1] * score_scale : kNegInf;
      logit[nt][2] = valid0 ? score[nt][2] * score_scale : kNegInf;
      logit[nt][3] = valid1 ? score[nt][3] * score_scale : kNegInf;
      max_lo_hi[0] = fmaxf(max_lo_hi[0], fmaxf(logit[nt][0], logit[nt][1]));
      max_lo_hi[1] = fmaxf(max_lo_hi[1], fmaxf(logit[nt][2], logit[nt][3]));
    }

    // ---- Softmax: tile max across all 9 warps, then P for this warp's rows ----
#pragma unroll
    for (int offset = 1; offset < 4; offset <<= 1) {  // across the 4 lanes of a lane group
      max_lo_hi[0] = fmaxf(max_lo_hi[0], __shfl_xor_sync(0xffffffffu, max_lo_hi[0], offset));
      max_lo_hi[1] = fmaxf(max_lo_hi[1], __shfl_xor_sync(0xffffffffu, max_lo_hi[1], offset));
    }
    if (lane_in_group == 0) {
      smem.warp_max[warp][lane_group] = max_lo_hi[0];
      smem.warp_max[warp][lane_group + 8] = max_lo_hi[1];
    }
    __syncthreads();
    float alpha[2];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int head = lane_group + 8 * c;
      float tile_max = smem.warp_max[0][head];
#pragma unroll
      for (int w = 1; w < kWarps; ++w)
        tile_max = fmaxf(tile_max, smem.warp_max[w][head]);
      const float new_max = fmaxf(run_max[c], tile_max);
      const float exp_ref = new_max == kNegInf ? 0.f : new_max;
      alpha[c] = exp2f(run_max[c] - exp_ref);
      float p_sum = 0.f;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const float p0 = exp2f(logit[nt][2 * c] - exp_ref), p1 = exp2f(logit[nt][2 * c + 1] - exp_ref);
        p_sum += p0 + p1;
        probs_u16[head * kProbStride + 16 * warp + 8 * nt + lane_in_group] = ptx::float_to_prob_u16(p0);
        probs_u16[head * kProbStride + 16 * warp + 8 * nt + lane_in_group + 4] = ptx::float_to_prob_u16(p1);
      }
#pragma unroll
      for (int offset = 1; offset < 4; offset <<= 1)
        p_sum += __shfl_xor_sync(0xffffffffu, p_sum, offset);
      run_sum[c] = run_sum[c] * alpha[c] + p_sum;
      run_max[c] = new_max;
    }
    __syncthreads();  // P visible to every warp

    // ---- P.V: O += P V for this warp's 64 dims (warps 0..7) ----
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      out_acc[m][0] *= alpha[0];
      out_acc[m][1] *= alpha[0];
      out_acc[m][2] *= alpha[1];
      out_acc[m][3] *= alpha[1];
    }
    const uint32_t probs_addr = device::ptx::to_shared(probs_u16) + 2 * ((lane & 15) * kProbStride + 8 * (lane >> 4));
    // Skip 16-row slices whose keys are all masked (including empty bank-B on single-bank layers).
    if (warp < kPvWarps)
#pragma unroll
      for (int k_step = 0; k_step < kTileRows / 16; ++k_step) {
        if (!smem.warp_has_valid[k_step]) continue;
        const int row0 = 16 * k_step;
        uint32_t a0, a1, a2, a3;
        ptx::ldmatrix_x4(probs_addr + 2 * row0, a0, a1, a2, a3);
        const int r0 = row0 + 2 * lane_in_group, r8 = r0 + 8;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          // Lane group g reads dims 64 warp + 32 q + 4g .. +3 of rows r0, r0 + 1, r8, r8 + 1.
          const int chunk = 4 * warp + 2 * q + (lane_group >> 2), byte = 4 * (lane_group & 3);
          const uint32_t v_r0 = *reinterpret_cast<const uint32_t*>(kv + KvLayout::offset(r0, chunk) + byte);
          const uint32_t v_r1 = *reinterpret_cast<const uint32_t*>(kv + KvLayout::offset(r0 + 1, chunk) + byte);
          const uint32_t v_r8 = *reinterpret_cast<const uint32_t*>(kv + KvLayout::offset(r8, chunk) + byte);
          const uint32_t v_r9 = *reinterpret_cast<const uint32_t*>(kv + KvLayout::offset(r8 + 1, chunk) + byte);
          // Byte order (row r dim d, row r+1 dim d, row r dim d+1, row r+1 dim d+1):
          // fp8_lo feeds N-tile j, fp8_hi N-tile j + 1.
          const uint32_t d01_r01 = __byte_perm(v_r0, v_r1, 0x5140), d01_r89 = __byte_perm(v_r8, v_r9, 0x5140);
          const uint32_t d23_r01 = __byte_perm(v_r0, v_r1, 0x7362), d23_r89 = __byte_perm(v_r8, v_r9, 0x7362);
          ptx::mma_m16n8k16_kv(out_acc[4 * q + 0], a0, a1, a2, a3, fp8_lo(d01_r01), fp8_lo(d01_r89));
          ptx::mma_m16n8k16_kv(out_acc[4 * q + 1], a0, a1, a2, a3, fp8_hi(d01_r01), fp8_hi(d01_r89));
          ptx::mma_m16n8k16_kv(out_acc[4 * q + 2], a0, a1, a2, a3, fp8_lo(d23_r01), fp8_lo(d23_r89));
          ptx::mma_m16n8k16_kv(out_acc[4 * q + 3], a0, a1, a2, a3, fp8_hi(d23_r01), fp8_hi(d23_r89));
        }
      }
  }

  // ---- This CTA's partial: per-head sums across warps, unnormalized O in the KV tile ----
  // out_acc[4q + j] = heads (g, g + 8) x dims 64 warp + 32q + 4 (2t) + j and
  // 64 warp + 32q + 4 (2t + 1) + j, i.e. 4 consecutive dims per (head, q, column) over j.
  if (lane_in_group == 0) {
    smem.warp_sum[warp][lane_group] = run_sum[0];
    smem.warp_sum[warp][lane_group + 8] = run_sum[1];
  }
  __syncthreads();
  float* partial = reinterpret_cast<float*>(smem.kv_tile[0]);  // [16][512]
  if (warp < kPvWarps) {
    const int head_lo = lane_group, head_hi = lane_group + 8;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int dim = 64 * warp + 32 * q + 8 * lane_in_group;
      *reinterpret_cast<float4*>(&partial[head_lo * kDv + dim]) =
          make_float4(out_acc[4 * q][0], out_acc[4 * q + 1][0], out_acc[4 * q + 2][0], out_acc[4 * q + 3][0]);
      *reinterpret_cast<float4*>(&partial[head_lo * kDv + dim + 4]) =
          make_float4(out_acc[4 * q][1], out_acc[4 * q + 1][1], out_acc[4 * q + 2][1], out_acc[4 * q + 3][1]);
      *reinterpret_cast<float4*>(&partial[head_hi * kDv + dim]) =
          make_float4(out_acc[4 * q][2], out_acc[4 * q + 1][2], out_acc[4 * q + 2][2], out_acc[4 * q + 3][2]);
      *reinterpret_cast<float4*>(&partial[head_hi * kDv + dim + 4]) =
          make_float4(out_acc[4 * q][3], out_acc[4 * q + 1][3], out_acc[4 * q + 2][3], out_acc[4 * q + 3][3]);
    }
  }
  __syncthreads();

  // ---- Cluster merge ----
  ptx::barrier_cluster_wait();
  cta.push_partial(partial);
  // (max, sum) of heads g and g + 8, from warp 0's lanes with lane_in_group == 0, to every rank.
  if (warp == 0 && lane_in_group == 0) {
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int head = lane_group + 8 * c;
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w)
        sum += smem.warp_sum[w][head];
      cta.broadcast_max_sum(head, make_float2(run_max[c], sum));
    }
  }
  cta.merge_and_store();
}

}  // namespace device::glm_loop_fp8_decode

/**
 * \brief One softmax over bank A (and bank B) of an FP8 MLA KV cache, for few query rows.
 *
 * \tparam kHeadsPerGroup 8 (heads as the MMA's N) or 16 (heads as the MMA's M); the local
 *         head count must be a multiple of it.
 * \tparam kCluster       CTAs per (row, head group), 4, 8 or 16; each bank's Top-K count must be
 *         a multiple of it. Fewer CTAs each take more key tiles, and more clusters fit in a wave.
 */
template <uint32_t kHeadsPerGroup, uint32_t kCluster>
struct GlmLoopFp8SparseDecode {
  static_assert(kHeadsPerGroup == 8 || kHeadsPerGroup == 16);
  static_assert(kCluster == 4 || kCluster == 8 || kCluster == 16);
  // if constexpr, not ?:, so a module instantiates (and compiles) only its own kernel.
  static constexpr auto pick_kernel() {
    if constexpr (kHeadsPerGroup == 8) {
      return device::glm_loop_fp8_decode::fp8_sparse_decode_h8_kernel<kCluster>;
    } else {
      return device::glm_loop_fp8_decode::fp8_sparse_decode_h16_kernel<kCluster>;
    }
  }
  static constexpr auto kKernel = pick_kernel();
  static constexpr std::size_t kSmemBytes =
      sizeof(device::glm_loop_fp8_decode::SharedStorage<kHeadsPerGroup, kCluster>);
  static_assert(kSmemBytes <= 232448, "over the 227 KB shared-memory limit");

  /**
   * \param q          [rows, H, 512] bf16 latent query, last dim contiguous
   * \param q_rope     [rows, H, 64] bf16 RoPE query, last dim contiguous
   * \param kv_a       [slots_a, 576] fp8 e4m3 at unit scale (V = first 512 dims), rows contiguous
   * \param idx_a      [rows, topk_a] int32 slots of bank A, -1 masked; topk_a % 16 == 0
   * \param kv_b       optional bank B, as kv_a
   * \param idx_b      optional [rows, topk_b] int32 slots of bank B; topk_b % 16 == 0
   * \param valid_rows optional [rows] uint8 (a bool view); rows with 0 write zeros
   * \param out        [rows, H, 512] bf16, last dim contiguous
   * \param sm_scale   softmax scale applied to q . k
   */
  static void
  run(tvm::ffi::TensorView q,
      tvm::ffi::TensorView q_rope,
      tvm::ffi::TensorView kv_a,
      tvm::ffi::TensorView idx_a,
      tvm::ffi::Optional<tvm::ffi::TensorView> kv_b,
      tvm::ffi::Optional<tvm::ffi::TensorView> idx_b,
      tvm::ffi::Optional<tvm::ffi::TensorView> valid_rows,
      tvm::ffi::TensorView out,
      double sm_scale) {
    using namespace host;
    namespace d = device::glm_loop_fp8_decode;
    auto R = SymbolicSize{"rows"};
    auto H = SymbolicSize{"heads"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    // 16-byte cp.async query chunks and 16-byte bulk copies of KV rows.
    TensorMatcher({R, H, d::kDv})  //
        .with_strides({-1, -1, 1})
        .with_dtype<bf16_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(q);
    TensorMatcher({R, H, d::kDrope})  //
        .with_strides({-1, -1, 1})
        .with_dtype<bf16_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(q_rope);
    TensorMatcher({R, H, d::kDv})  //
        .with_strides({-1, -1, 1})
        .with_dtype<bf16_t>()
        .with_device(device_)
        .ensure_alignment(4)
        .verify(out);
    TensorMatcher({-1, d::kDkv})  //
        .with_strides({-1, 1})
        .with_dtype<fp8_e4m3_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(kv_a);
    auto Ka = SymbolicSize{"topk_a"};
    TensorMatcher({R, Ka})  //
        .with_strides({-1, 1})
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(idx_a);

    const int64_t rows = R.unwrap(), heads = H.unwrap();
    CHECK_HOST(heads % kHeadsPerGroup == 0)
        << "glm_loop_fp8_sparse_decode: " << heads << " heads for groups of " << kHeadsPerGroup;
    CHECK_HOST(Ka.unwrap() % kCluster == 0) << "glm_loop_fp8_sparse_decode: topk_a " << Ka.unwrap();
    CHECK_HOST(kv_b.has_value() == idx_b.has_value()) << "glm_loop_fp8_sparse_decode: kv_b and idx_b go together";
    const int64_t z = rows * (heads / kHeadsPerGroup);
    CHECK_HOST(z <= 65535) << "glm_loop_fp8_sparse_decode: grid z " << z;

    auto params = d::Params{
        .q = static_cast<const bf16_t*>(q.data_ptr()),
        .q_row_stride = q.stride(0),
        .q_head_stride = q.stride(1),
        .q_rope = static_cast<const bf16_t*>(q_rope.data_ptr()),
        .q_rope_row_stride = q_rope.stride(0),
        .q_rope_head_stride = q_rope.stride(1),
        .kv_a = static_cast<const uint8_t*>(kv_a.data_ptr()),
        .kv_a_stride = kv_a.stride(0),
        .idx_a = static_cast<const int32_t*>(idx_a.data_ptr()),
        .idx_a_stride = idx_a.stride(0),
        .keys_a = static_cast<int>(Ka.unwrap() / kCluster),
        .kv_b = nullptr,
        .kv_b_stride = 0,
        .idx_b = nullptr,
        .idx_b_stride = 0,
        .keys_b = 0,
        .valid_rows = nullptr,
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .out_row_stride = out.stride(0),
        .out_head_stride = out.stride(1),
        .head_groups = static_cast<int>(heads / kHeadsPerGroup),
        .scale_log2 = static_cast<float>(sm_scale * 1.4426950408889634),
    };
    if (kv_b.has_value()) {
      auto Kb = SymbolicSize{"topk_b"};
      TensorMatcher({-1, d::kDkv})  //
          .with_strides({-1, 1})
          .with_dtype<fp8_e4m3_t>()
          .with_device(device_)
          .ensure_alignment(16)
          .verify(kv_b.value());
      TensorMatcher({R, Kb})  //
          .with_strides({-1, 1})
          .with_dtype<int32_t>()
          .with_device(device_)
          .verify(idx_b.value());
      CHECK_HOST(Kb.unwrap() % kCluster == 0) << "glm_loop_fp8_sparse_decode: topk_b " << Kb.unwrap();
      params.kv_b = static_cast<const uint8_t*>(kv_b.value().data_ptr());
      params.kv_b_stride = kv_b.value().stride(0);
      params.idx_b = static_cast<const int32_t*>(idx_b.value().data_ptr());
      params.idx_b_stride = idx_b.value().stride(0);
      params.keys_b = static_cast<int>(Kb.unwrap() / kCluster);
    }
    if (valid_rows.has_value()) {
      TensorMatcher({R})  //
          .with_dtype<uint8_t>()
          .with_device(device_)
          .verify(valid_rows.value());
      params.valid_rows = static_cast<const uint8_t*>(valid_rows.value().data_ptr());
    }
    if (rows == 0) return;

    const DLDevice device = device_.unwrap();
    runtime::set_max_dynamic_smem_per_device<kKernel>(device, kSmemBytes);
    if constexpr (kCluster > 8) {  // above the portable cluster size
      runtime::init_per_device<GlmLoopFp8SparseDecode>(device, [] {
        CHECK_CUDA(cudaFuncSetAttribute(
            reinterpret_cast<const void*>(kKernel), cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
      });
    }
    LaunchKernel(dim3{kCluster, 1, static_cast<uint32_t>(z)}, d::kThreads, device, kSmemBytes)
        .config({.use_pdl = true, .cluster_dim = dim3{kCluster}})(kKernel, params);
  }
};

}  // namespace sglang
