// SM120 direct-paged / flat bitmasked tile-union sparse GQA prefill for BF16 KV.
//
// Targets Qwen4-Exp / Qwen3.8 compressed QSA prefill (head_dim=256, G in {4, 8, 12, 16})
// where consecutive query tokens share overlapping 4-token compressed KV blocks.
// Reads directly from flat or paged KV storage via tile-union reuse and breaks the
// single-query-per-CTA L2 bandwidth wall via:
//   Stage 0 (plan_tiles): 256-thread parallel prefix scan over cu_seqlens_q (zero host sync).
//   Stage 1 (build_tile_union): 41 KB static-SMEM 4096-slot block hash table with 4-lane quad
//     coalescing, exact per-row duplicate detection, 1-pass occupied-list compaction (zero
//     empty-slot scanning), and logical-to-physical KV slot resolution.
//   Stage 2 (union_attn): Q-in-Registers SM120 mma.sync.m16n8k16 BF16 Tensor Core kernel
//     (0 B Q_smem, 16 KB double-buffered K/V SMEM with 128B XOR swizzle, 4 CTAs/SM for G=4,8
//     and 2 CTAs/SM for G=12,16, STACK=0, exact uint8_t bitmasking, occupancy-aware Split-K).
//   Stage 3 (merge_splits): fine-grained (max_tiles, H_kv, kTileQ) NaN-safe FP32 log2-LSE merge.
//   Stage 4 (overflow_rescue): exact per-query rescue for tiles that overflow workspace or
//     contain duplicate token indices within a query row (early-exits in ~2 us when unused).

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/mma.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>

namespace sglang {

namespace qsa_sm120_bf16 {

inline constexpr int kHashSize = 4096;
inline constexpr uint32_t kHashMask = kHashSize - 1;
inline constexpr uint32_t kEmptyKey = 0xFFFFFFFFu;
inline constexpr int kMaxProbe = 128;
inline constexpr int kBlockN = 16;
inline constexpr int kMaxSplitK = 16;
inline constexpr uint32_t kMaxUnionTokensPerTile = 16384;

// Non-.nc global loads: prevent ptxas from hoisting reads above PDL griddepcontrol.wait.
SGL_DEVICE int32_t ld_global_s32(const int32_t* ptr) {
  int32_t v;
  asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

SGL_DEVICE int64_t ld_global_s64(const int64_t* ptr) {
  int64_t v;
  asm volatile("ld.global.s64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
  return v;
}

SGL_DEVICE uint8_t ld_global_u8(const uint8_t* ptr) {
  uint16_t v;
  asm volatile("ld.global.u8 %0, [%1];" : "=h"(v) : "l"(ptr) : "memory");
  return static_cast<uint8_t>(v);
}

SGL_DEVICE float ld_global_f32(const float* ptr) {
  float v;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
  return v;
}

SGL_DEVICE uint4 ld_global_u4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

SGL_DEVICE void ldmatrix_x4_trans(const void* smem_ptr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(device::ptx::to_shared(smem_ptr)));
}

SGL_DEVICE uint32_t pack_bf16x2(float a, float b) {
  const bf16x2_t v = __float22bfloat162_rn(make_float2(a, b));
  uint32_t u;
  __builtin_memcpy(&u, &v, sizeof(u));
  return u;
}

SGL_DEVICE int swiz_c16(int row, int c16) {
  return (c16 & ~7) | ((c16 & 7) ^ (row & 7));
}

struct TileDesc {
  int32_t req_b;
  int32_t q_start;
  int32_t q_len;
};

SGL_DEVICE TileDesc load_tile_desc(const int32_t* tile_desc, int32_t tile) {
  const uint4 raw = ld_global_u4(tile_desc + static_cast<int64_t>(tile) * 4);
  return TileDesc{
      static_cast<int32_t>(raw.x),
      static_cast<int32_t>(raw.y),
      static_cast<int32_t>(raw.z),
  };
}

template <int kGroupSize>
struct TileTraits {
  static_assert(
      kGroupSize == 4 || kGroupSize == 8 || kGroupSize == 12 || kGroupSize == 16, "kGroupSize must be 4, 8, 12, or 16");
  static constexpr int kTileQ = (kGroupSize == 4) ? 8 : 4;
  static constexpr int kBlockM = kTileQ * kGroupSize;
  static constexpr int kNumWarps = kBlockM / 16;
  static constexpr int kNumThreads = kNumWarps * 32;
  static constexpr int kTargetBlocksPerSM = (kNumWarps == 2) ? 4 : 2;
};

// ============================================================================
// Stage 0: plan_tiles_kernel (1 CTA = 256 threads, parallel chunked scan)
// ============================================================================
template <int kTileQ, bool kUsePDL>
__global__ void __launch_bounds__(256, 1)
    plan_tiles_kernel(const int32_t* cu_seqlens_q, int32_t* tile_desc, int32_t num_reqs, int32_t max_tiles) {
  using namespace device;
  PDLWaitPrimary<kUsePDL>();

  __shared__ int32_t s_q_start[256];
  __shared__ int32_t s_len[256];
  __shared__ int32_t s_tile_ends[256];

  const int tid = static_cast<int>(threadIdx.x);
  int32_t base_tile = 0;

  for (int32_t chunk_b = 0; chunk_b < num_reqs; chunk_b += 256) {
    const int32_t b = chunk_b + tid;
    int32_t qs = 0;
    int32_t ql = 0;
    int32_t nt = 0;
    if (b < num_reqs) {
      qs = ld_global_s32(cu_seqlens_q + b);
      const int32_t qe = ld_global_s32(cu_seqlens_q + b + 1);
      ql = (qe > qs) ? (qe - qs) : 0;
      nt = (ql > 0) ? ((ql + kTileQ - 1) / kTileQ) : 0;
    }
    s_q_start[tid] = qs;
    s_len[tid] = ql;
    s_tile_ends[tid] = nt;
    __syncthreads();

    // Inclusive block-wide prefix scan over 256 elements.
#pragma unroll
    for (int offset = 1; offset < 256; offset <<= 1) {
      const int32_t val = (tid >= offset) ? s_tile_ends[tid - offset] : 0;
      __syncthreads();
      if (tid >= offset) {
        s_tile_ends[tid] += val;
      }
      __syncthreads();
    }

    const int32_t chunk_tiles = s_tile_ends[255];
    for (int32_t t_local = tid; t_local < chunk_tiles; t_local += 256) {
      int32_t lo = 0;
      int32_t hi = 255;
      while (lo < hi) {
        const int32_t mid = (lo + hi) >> 1;
        if (s_tile_ends[mid] > t_local) {
          hi = mid;
        } else {
          lo = mid + 1;
        }
      }
      const int32_t prev_end = (lo == 0) ? 0 : s_tile_ends[lo - 1];
      const int32_t local_idx = t_local - prev_end;
      const int32_t q0 = s_q_start[lo] + local_idx * kTileQ;
      const int32_t rem = s_len[lo] - local_idx * kTileQ;
      const int32_t qlen = (rem < kTileQ) ? rem : kTileQ;
      const int32_t out_t = base_tile + t_local;
      if (out_t < max_tiles) {
        int32_t* dst = tile_desc + static_cast<int64_t>(out_t) * 4;
        dst[0] = chunk_b + lo;
        dst[1] = q0;
        dst[2] = qlen;
        dst[3] = 0;
      }
    }
    base_tile += chunk_tiles;
    __syncthreads();
  }

  for (int32_t t = base_tile + tid; t < max_tiles; t += 256) {
    int32_t* dst = tile_desc + static_cast<int64_t>(t) * 4;
    dst[0] = 0;
    dst[1] = 0;
    dst[2] = 0;
    dst[3] = 0;
  }

  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// Stage 1: build_tile_union_kernel (1 CTA = 128 threads, 41 KB static SMEM)
// ============================================================================
struct BuildUnionParams {
  const int32_t* tile_desc;
  const int32_t* topk_indices;
  const int32_t* kv_lens;
  const int32_t* cu_seqlens_k;
  const int32_t* req_to_token;
  const void* req_indices;
  int32_t* union_slots;
  uint8_t* union_qmask;
  int32_t* tile_meta;
  int64_t stride_i0;
  int64_t req_stride0;
  int64_t req_to_token_rows;
  int64_t req_to_token_cols;
  int64_t num_kv_rows;
  int32_t topk;
  int32_t tile_cap_tokens;
};

SGL_DEVICE void insert_hash_block(
    uint32_t* ht_keys,
    uint32_t* ht_masks,
    uint16_t* occupied,
    uint32_t* num_occ,
    uint32_t* overflow_flag,
    uint32_t blk,
    uint32_t bit_mask) {
  uint32_t slot = (blk * 2654435761u) >> 20;
  for (int probe = 0; probe < kMaxProbe; ++probe) {
    const uint32_t old = atomicCAS(&ht_keys[slot], kEmptyKey, blk);
    if (old == kEmptyKey) {
      const uint32_t idx = atomicAdd(num_occ, 1u);
      if (idx < static_cast<uint32_t>(kHashSize)) {
        occupied[idx] = static_cast<uint16_t>(slot);
      } else {
        atomicExch(overflow_flag, 1u);
      }
      const uint32_t prev = atomicOr(&ht_masks[slot], bit_mask);
      if ((prev & bit_mask) != 0u) {
        atomicExch(overflow_flag, 1u);
      }
      return;
    }
    if (old == blk) {
      const uint32_t prev = atomicOr(&ht_masks[slot], bit_mask);
      if ((prev & bit_mask) != 0u) {
        atomicExch(overflow_flag, 1u);
      }
      return;
    }
    slot = (slot + 1u) & kHashMask;
  }
  atomicExch(overflow_flag, 1u);
}

template <int kTileQ, bool kIsPaged, bool kInt64ReqIdx, bool kUsePDL>
__global__ void __launch_bounds__(128, 2) build_tile_union_kernel(const __grid_constant__ BuildUnionParams p) {
  static_assert(kTileQ <= 8, "uint8_t union_qmask supports kTileQ <= 8");
  using namespace device;
  PDLWaitPrimary<kUsePDL>();

  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const TileDesc desc = load_tile_desc(p.tile_desc, tile);
  if (desc.q_len == 0) {
    if (tid == 0) {
      p.tile_meta[tile] = 0;
    }
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  __shared__ uint32_t ht_keys[kHashSize];
  __shared__ uint32_t ht_masks[kHashSize];
  __shared__ uint16_t occupied[kHashSize];
  __shared__ uint32_t num_occ;
  __shared__ uint32_t out_cnt;
  __shared__ uint32_t overflow_flag;

#pragma unroll 4
  for (int i = tid; i < kHashSize; i += 128) {
    ht_keys[i] = kEmptyKey;
    ht_masks[i] = 0u;
  }
  if (tid == 0) {
    num_occ = 0u;
    out_cnt = 0u;
    overflow_flag = 0u;
  }
  __syncthreads();

  const int32_t kv_len_raw = ld_global_s32(p.kv_lens + desc.req_b);
  const int32_t kv_len = (kv_len_raw > 0) ? kv_len_raw : 0;
  const int32_t chunks_per_row = (p.topk + 31) / 32;
  const int32_t total_chunks = desc.q_len * chunks_per_row;

  // Warp-uniform iteration across (row, 32-col chunk) so __shfl_sync never diverges.
  for (int32_t chunk = warp_id; chunk < total_chunks; chunk += 4) {
    const int32_t r = chunk / chunks_per_row;
    const int32_t c_base = (chunk - r * chunks_per_row) * 32;
    const int32_t c = c_base + lane;
    const int64_t row_off = static_cast<int64_t>(desc.q_start + r) * p.stride_i0;
    const int32_t tok = (c < p.topk) ? ld_global_s32(p.topk_indices + row_off + c) : -1;

    // Unconditional 4-lane quad exchange across all 32 lanes.
    const int32_t t0 = __shfl_sync(0xFFFFFFFFu, tok, 0, 4);
    const int32_t t1 = __shfl_sync(0xFFFFFFFFu, tok, 1, 4);
    const int32_t t2 = __shfl_sync(0xFFFFFFFFu, tok, 2, 4);
    const int32_t t3 = __shfl_sync(0xFFFFFFFFu, tok, 3, 4);
    const int32_t c_quad = c_base + (lane & ~3);
    const bool full_quad = (c_quad + 3 < p.topk) && (t0 >= 0) && ((t0 & 3) == 0) &&
                           (static_cast<int64_t>(t0) + 3 < static_cast<int64_t>(kv_len)) && (t1 == t0 + 1) &&
                           (t2 == t0 + 2) && (t3 == t0 + 3);

    if (full_quad) {
      if ((lane & 3) == 0) {
        const uint32_t b = 1u << r;
        const uint32_t mask4 = b | (b << 8) | (b << 16) | (b << 24);
        insert_hash_block(ht_keys, ht_masks, occupied, &num_occ, &overflow_flag, static_cast<uint32_t>(t0) >> 2, mask4);
      }
    } else if (tok >= 0 && tok < kv_len) {
      const uint32_t mask1 = (1u << r) << (8 * (tok & 3));
      insert_hash_block(ht_keys, ht_masks, occupied, &num_occ, &overflow_flag, static_cast<uint32_t>(tok) >> 2, mask1);
    }
  }

  __syncthreads();

  if (overflow_flag != 0u) {
    if (tid == 0) {
      p.tile_meta[tile] = -1;
    }
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  int32_t cu_k_b = 0;
  int64_t req_idx = -1;
  bool req_valid = false;
  if constexpr (!kIsPaged) {
    cu_k_b = ld_global_s32(p.cu_seqlens_k + desc.req_b);
  } else {
    if constexpr (kInt64ReqIdx) {
      req_idx = ld_global_s64(static_cast<const int64_t*>(p.req_indices) + desc.req_b);
    } else {
      req_idx = static_cast<int64_t>(ld_global_s32(static_cast<const int32_t*>(p.req_indices) + desc.req_b));
    }
    req_valid = (req_idx >= 0 && req_idx < p.req_to_token_rows);
  }

  // 1-pass compaction over occupied slots only (zero empty-slot scanning).
  const uint32_t n_occ = (num_occ < static_cast<uint32_t>(kHashSize)) ? num_occ : static_cast<uint32_t>(kHashSize);
  const int64_t tile_base = static_cast<int64_t>(tile) * p.tile_cap_tokens;
  for (uint32_t idx = static_cast<uint32_t>(tid); idx < n_occ; idx += 128u) {
    const uint32_t slot = occupied[idx];
    const uint32_t blk = ht_keys[slot];
    const uint32_t m32 = ht_masks[slot];
    const uint8_t subs[4] = {
        static_cast<uint8_t>(m32 & 0xFFu),
        static_cast<uint8_t>((m32 >> 8) & 0xFFu),
        static_cast<uint8_t>((m32 >> 16) & 0xFFu),
        static_cast<uint8_t>((m32 >> 24) & 0xFFu),
    };
    const uint32_t cnt = static_cast<uint32_t>(subs[0] != 0u) + static_cast<uint32_t>(subs[1] != 0u) +
                         static_cast<uint32_t>(subs[2] != 0u) + static_cast<uint32_t>(subs[3] != 0u);
    if (cnt == 0u) {
      continue;
    }
    uint32_t pos = atomicAdd(&out_cnt, cnt);
    if (pos + cnt > static_cast<uint32_t>(p.tile_cap_tokens)) {
      atomicExch(&overflow_flag, 1u);
      continue;
    }
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const uint8_t qm = subs[sub];
      if (qm != 0u) {
        const int64_t logical_tok = static_cast<int64_t>(blk) * 4 + sub;
        int32_t phys_slot = -1;
        if constexpr (!kIsPaged) {
          const int64_t s64 = static_cast<int64_t>(cu_k_b) + logical_tok;
          if (s64 >= 0 && s64 < p.num_kv_rows) {
            phys_slot = static_cast<int32_t>(s64);
          }
        } else {
          if (req_valid && logical_tok >= 0 && logical_tok < p.req_to_token_cols) {
            const int32_t s = ld_global_s32(p.req_to_token + req_idx * p.req_stride0 + logical_tok);
            if (s >= 0 && static_cast<int64_t>(s) < p.num_kv_rows) {
              phys_slot = s;
            }
          }
        }
        const int64_t dst_idx = tile_base + pos;
        p.union_slots[dst_idx] = phys_slot;
        p.union_qmask[dst_idx] = (phys_slot >= 0) ? qm : static_cast<uint8_t>(0u);
        ++pos;
      }
    }
  }

  __syncthreads();
  if (tid == 0) {
    p.tile_meta[tile] = (overflow_flag != 0u) ? -1 : static_cast<int32_t>(out_cnt);
  }
  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// Stage 2: union_attn_kernel (Q-in-Registers, 0 B Q_smem, 16 KB K/V SMEM)
// ============================================================================
struct UnionAttnParams {
  const bf16_t* q;
  const bf16_t* k;
  const bf16_t* v;
  bf16_t* out;
  float* partial_o;
  float* partial_lse;
  const int32_t* tile_desc;
  const int32_t* tile_meta;
  const int32_t* union_slots;
  const uint8_t* union_qmask;
  int64_t stride_q0;
  int64_t stride_q1;
  int64_t stride_k0;
  int64_t stride_k1;
  int64_t stride_v0;
  int64_t stride_v1;
  int64_t stride_o0;
  int64_t stride_o1;
  int64_t partial_o_split_stride;
  int64_t partial_lse_split_stride;
  int32_t num_q_heads;
  int32_t tile_cap_tokens;
  int32_t split_k;
  float scale_log2e;
};

template <int kHeadDim, int kNumThreads>
SGL_DEVICE void load_kv_tile_swizzled(
    bf16_t* dst_smem,
    const bf16_t* kv_base,
    int64_t stride_kv0,
    int64_t stride_kv1,
    int32_t kv_head,
    const int32_t* slots_buf,
    int tid) {
  static_assert(kHeadDim == 256, "load_kv_tile_swizzled assumes head_dim == 256");
  constexpr int kNumWarps = kNumThreads / 32;
  constexpr int kSteps = (kBlockN + kNumWarps - 1) / kNumWarps;
  const int warp_id = tid >> 5;
  const int c16 = tid & 31;
  const bf16_t* kv_col = kv_base + static_cast<int64_t>(kv_head) * stride_kv1 + c16 * 8;
#pragma unroll
  for (int step = 0; step < kSteps; ++step) {
    const int row = warp_id + step * kNumWarps;
    if (kBlockN % kNumWarps == 0 || row < kBlockN) {
      const int32_t slot = slots_buf[row];
      bf16_t* dst = dst_smem + row * kHeadDim + swiz_c16(row, c16) * 8;
      if (slot >= 0) {
        device::ptx::cp_async_16B(dst, kv_col + static_cast<int64_t>(slot) * stride_kv0);
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
}

template <int kHeadDim, int kGroupSize, bool kUsePDL>
__global__ void __launch_bounds__(TileTraits<kGroupSize>::kNumThreads, TileTraits<kGroupSize>::kTargetBlocksPerSM)
    sm120_qsa_bf16_union_attn_kernel(const __grid_constant__ UnionAttnParams p) {
  using namespace device;
  using Traits = TileTraits<kGroupSize>;
  constexpr int kBlockM = Traits::kBlockM;
  constexpr int kNumThreads = Traits::kNumThreads;
  constexpr int kDTiles = kHeadDim / 8;
  constexpr int kKSteps = kHeadDim / 16;

  PDLWaitPrimary<kUsePDL>();

  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  const int32_t kv_head = static_cast<int32_t>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const TileDesc desc_init = load_tile_desc(p.tile_desc, tile);
  if (desc_init.q_len == 0) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }
  const int32_t total_union = ld_global_s32(p.tile_meta + tile);
  if (total_union < 0) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  // Partition union tiles across split_k.
  const int32_t num_n_tiles = (total_union + kBlockN - 1) / kBlockN;
  const int32_t tiles_per_split = (num_n_tiles + p.split_k - 1) / p.split_k;
  const int32_t t_begin = static_cast<int32_t>(blockIdx.z) * tiles_per_split;
  const int32_t t_end = (t_begin + tiles_per_split < num_n_tiles) ? (t_begin + tiles_per_split) : num_n_tiles;

  float o[kDTiles][4];
#pragma unroll
  for (int dt = 0; dt < kDTiles; ++dt) {
    o[dt][0] = 0.0f;
    o[dt][1] = 0.0f;
    o[dt][2] = 0.0f;
    o[dt][3] = 0.0f;
  }
  float m_state[2] = {-INFINITY, -INFINITY};
  float l_state[2] = {0.0f, 0.0f};

  if (t_begin < t_end) {
    // 16 KB K/V staging buffer (reused in prologue to load Q into registers).
    __shared__ alignas(128) bf16_t kv_smem[2 * kBlockN * kHeadDim];
    __shared__ int32_t slots_smem[2 * kBlockN];
    __shared__ uint8_t qmask_smem[2 * kBlockN];
    bf16_t* K_smem = kv_smem;
    bf16_t* V_smem = kv_smem + kBlockN * kHeadDim;

    // Prologue: stage Q through kv_smem (32 rows per pass) into persistent q_reg[16][4].
    uint32_t q_reg[kKSteps][4];
    constexpr int kStageRows = 2 * kBlockN;  // 32 rows
    constexpr int kChunksPerRow = kHeadDim / 8;
    for (int row_base = 0; row_base < kBlockM; row_base += kStageRows) {
#pragma unroll
      for (int idx = tid; idx < kStageRows * kChunksPerRow; idx += kNumThreads) {
        const int lr = idx / kChunksPerRow;
        const int c16 = idx - lr * kChunksPerRow;
        const int gr = row_base + lr;
        bf16_t* dst = K_smem + lr * kHeadDim + swiz_c16(lr, c16) * 8;
        if (gr < kBlockM) {
          const int ql = gr / kGroupSize;
          const int hh = gr - ql * kGroupSize;
          if (ql < desc_init.q_len) {
            const bf16_t* src = p.q + static_cast<int64_t>(desc_init.q_start + ql) * p.stride_q0 +
                                static_cast<int64_t>(kv_head * kGroupSize + hh) * p.stride_q1 + c16 * 8;
            ptx::cp_async_16B(dst, src);
          } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
      ptx::cp_async_wait_all();
      __syncthreads();
      const int wr = warp_id * 16;
      if (wr >= row_base && wr < row_base + kStageRows) {
        const int local_wr = wr - row_base;
#pragma unroll
        for (int kk = 0; kk < kKSteps; ++kk) {
          const int a_row = local_wr + (lane & 15);
          const int a_c16 = swiz_c16(a_row, kk * 2 + (lane >> 4));
          ptx::ldmatrix_x4(K_smem + a_row * kHeadDim + a_c16 * 8, q_reg[kk]);
        }
      }
      __syncthreads();
    }

    // Pack per-row query bitmasks into 1 register and reload TileDesc in epilogue
    // to minimize loop-live register pressure and guarantee STACK=0 across all G.
    const int q0_init = (warp_id * 16 + (lane >> 2)) / kGroupSize;
    const int q1_init = (warp_id * 16 + 8 + (lane >> 2)) / kGroupSize;
    const uint32_t bit01 = ((q0_init < desc_init.q_len) ? (1u << q0_init) : 0u) |
                           (((q1_init < desc_init.q_len) ? (1u << q1_init) : 0u) << 8);

    if (tid < kBlockN) {
      const int32_t tok_idx = t_begin * kBlockN + tid;
      if (tok_idx < total_union) {
        const int64_t off = static_cast<int64_t>(tile) * p.tile_cap_tokens + tok_idx;
        slots_smem[tid] = ld_global_s32(p.union_slots + off);
        qmask_smem[tid] = ld_global_u8(p.union_qmask + off);
      } else {
        slots_smem[tid] = -1;
        qmask_smem[tid] = 0u;
      }
    }
    __syncthreads();

    load_kv_tile_swizzled<kHeadDim, kNumThreads>(K_smem, p.k, p.stride_k0, p.stride_k1, kv_head, slots_smem, tid);
    ptx::cp_async_wait_all();
    __syncthreads();

    int cur = 0;
    for (int32_t t = t_begin; t < t_end; ++t) {
      const int cur_off = cur * kBlockN;
      const int nxt_off = (1 - cur) * kBlockN;

      // Issue cp.async for V[t] into V_smem (overlaps Q @ K^T).
      load_kv_tile_swizzled<kHeadDim, kNumThreads>(
          V_smem, p.v, p.stride_v0, p.stride_v1, kv_head, slots_smem + cur_off, tid);

      // Prefetch slots & qmask for tile t + 1 into nxt buffer.
      if (t + 1 < t_end && tid < kBlockN) {
        const int32_t tok_idx = (t + 1) * kBlockN + tid;
        if (tok_idx < total_union) {
          const int64_t off = static_cast<int64_t>(tile) * p.tile_cap_tokens + tok_idx;
          slots_smem[nxt_off + tid] = ld_global_s32(p.union_slots + off);
          qmask_smem[nxt_off + tid] = ld_global_u8(p.union_qmask + off);
        } else {
          slots_smem[nxt_off + tid] = -1;
          qmask_smem[nxt_off + tid] = 0u;
        }
      }

      // Q @ K^T (16 x 256 x 16 -> 16 x 16) using register-resident q_reg.
      float s[2][4];
      s[0][0] = 0.0f;
      s[0][1] = 0.0f;
      s[0][2] = 0.0f;
      s[0][3] = 0.0f;
      s[1][0] = 0.0f;
      s[1][1] = 0.0f;
      s[1][2] = 0.0f;
      s[1][3] = 0.0f;

#pragma unroll
      for (int kk = 0; kk < kKSteps; ++kk) {
        const int k_row = ((lane >> 4) * 8) + (lane & 7);
        const int k_c16 = swiz_c16(k_row, kk * 2 + ((lane >> 3) & 1));
        uint32_t bf[4];
        ptx::ldmatrix_x4(K_smem + k_row * kHeadDim + k_c16 * 8, bf);
        const uint32_t b0[2] = {bf[0], bf[1]};
        const uint32_t b1[2] = {bf[2], bf[3]};
        ptx::mma_m16n8k16_bf16(s[0], q_reg[kk], b0);
        ptx::mma_m16n8k16_bf16(s[1], q_reg[kk], b1);
      }

      // Apply exact bitmask & FP32 scaling; pack validity bits into 1 uint32_t reg.
      uint32_t valid_bits = 0u;
      float tmax[2] = {-INFINITY, -INFINITY};
      const int col_off = (lane & 3) * 2;
      const uint32_t b0_m = bit01 & 0xFFu;
      const uint32_t b1_m = bit01 >> 8;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const uint32_t qm0 = qmask_smem[cur_off + nt * 8 + col_off];
        const uint32_t qm1 = qmask_smem[cur_off + nt * 8 + col_off + 1];
        const bool a0 = (qm0 & b0_m) != 0u;
        const bool a1 = (qm1 & b0_m) != 0u;
        const bool b0 = (qm0 & b1_m) != 0u;
        const bool b1 = (qm1 & b1_m) != 0u;
        valid_bits |= (static_cast<uint32_t>(a0) << (nt * 4 + 0)) | (static_cast<uint32_t>(a1) << (nt * 4 + 1)) |
                      (static_cast<uint32_t>(b0) << (nt * 4 + 2)) | (static_cast<uint32_t>(b1) << (nt * 4 + 3));

        s[nt][0] = a0 ? (s[nt][0] * p.scale_log2e) : -INFINITY;
        s[nt][1] = a1 ? (s[nt][1] * p.scale_log2e) : -INFINITY;
        s[nt][2] = b0 ? (s[nt][2] * p.scale_log2e) : -INFINITY;
        s[nt][3] = b1 ? (s[nt][3] * p.scale_log2e) : -INFINITY;

        tmax[0] = fmaxf(tmax[0], fmaxf(s[nt][0], s[nt][1]));
        tmax[1] = fmaxf(tmax[1], fmaxf(s[nt][2], s[nt][3]));
      }

      // Width-4 row-max reduction across lanes sharing each row.
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        tmax[rh] = fmaxf(tmax[rh], __shfl_xor_sync(0xFFFFFFFFu, tmax[rh], 1, 4));
        tmax[rh] = fmaxf(tmax[rh], __shfl_xor_sync(0xFFFFFFFFu, tmax[rh], 2, 4));
      }

      // Online softmax update & direct register handoff to pa[4].
      // Keep width-4 __shfl_xor_sync(0xFFFFFFFFu, ...) outside the per-row branch
      // so G=4 and G=12 warps (which span multiple queries) never diverge on shuffle.
      uint32_t pa[4];
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const bool row_has_keys = (tmax[rh] > -INFINITY);
        float l_tile = 0.0f;
        float m_new = m_state[rh];
        float alpha = 1.0f;
        if (row_has_keys) {
          const float m_old = m_state[rh];
          m_new = fmaxf(m_old, tmax[rh]);
          alpha = (m_old > -INFINITY) ? exp2f(m_old - m_new) : 0.0f;
          if (m_old > -INFINITY && alpha != 1.0f) {
#pragma unroll
            for (int dt = 0; dt < kDTiles; ++dt) {
              o[dt][rh * 2 + 0] *= alpha;
              o[dt][rh * 2 + 1] *= alpha;
            }
          }
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            const bool va = ((valid_bits >> (nt * 4 + rh * 2 + 0)) & 1u) != 0u;
            const bool vb = ((valid_bits >> (nt * 4 + rh * 2 + 1)) & 1u) != 0u;
            const float p0 = va ? exp2f(s[nt][rh * 2 + 0] - m_new) : 0.0f;
            const float p1 = vb ? exp2f(s[nt][rh * 2 + 1] - m_new) : 0.0f;
            l_tile += p0 + p1;
            pa[rh + (nt << 1)] = pack_bf16x2(p0, p1);
          }
        } else {
          // Explicitly zero inactive row-half fragments so P @ V never reads stale pa.
          pa[rh] = 0u;
          pa[rh + 2] = 0u;
        }
        l_tile += __shfl_xor_sync(0xFFFFFFFFu, l_tile, 1, 4);
        l_tile += __shfl_xor_sync(0xFFFFFFFFu, l_tile, 2, 4);
        if (row_has_keys) {
          l_state[rh] = l_state[rh] * alpha + l_tile;
          m_state[rh] = m_new;
        }
      }

      // V[t] ready, nxt slots/qmask visible, and all warps finished reading K_smem & cur_qmask.
      ptx::cp_async_wait_all();
      __syncthreads();

      // Issue cp.async for K[t + 1] into K_smem (overlaps P @ V[t]).
      if (t + 1 < t_end) {
        load_kv_tile_swizzled<kHeadDim, kNumThreads>(
            K_smem, p.k, p.stride_k0, p.stride_k1, kv_head, slots_smem + nxt_off, tid);
      }

      // P @ V (16 x 16 x 256 -> 16 x 256).
      // Full unroll over dn keeps o[32][4] strictly in registers (STACK=0, STL=0, LDL=0).
#pragma unroll
      for (int dn = 0; dn < kKSteps; ++dn) {
        const int v_row = (lane & 15);
        const int v_c16 = swiz_c16(v_row, dn * 2 + (lane >> 4));
        uint32_t vb[4];
        ldmatrix_x4_trans(V_smem + v_row * kHeadDim + v_c16 * 8, vb);
        const uint32_t b0[2] = {vb[0], vb[1]};
        const uint32_t b1[2] = {vb[2], vb[3]};
        ptx::mma_m16n8k16_bf16(o[dn * 2 + 0], pa, b0);
        ptx::mma_m16n8k16_bf16(o[dn * 2 + 1], pa, b1);
      }

      if (t + 1 < t_end) {
        ptx::cp_async_wait_all();
        __syncthreads();
        cur = 1 - cur;
      }
    }
  }

  // Epilogue: reload TileDesc and recompute (q_loc, g_loc) after main loop.
  const TileDesc desc = load_tile_desc(p.tile_desc, tile);
  const int r0 = warp_id * 16 + (lane >> 2);
  const int r1 = warp_id * 16 + 8 + (lane >> 2);
  const int q_locs[2] = {r0 / kGroupSize, r1 / kGroupSize};
  const int g_locs[2] = {r0 - q_locs[0] * kGroupSize, r1 - q_locs[1] * kGroupSize};
  const int d_col = (lane & 3) * 2;
  if (p.split_k == 1) {
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      if (q_locs[rh] < desc.q_len) {
        const float inv_l = (l_state[rh] > 0.0f) ? (1.0f / l_state[rh]) : 0.0f;
        bf16_t* out_row = p.out + static_cast<int64_t>(desc.q_start + q_locs[rh]) * p.stride_o0 +
                          static_cast<int64_t>(kv_head * kGroupSize + g_locs[rh]) * p.stride_o1;
#pragma unroll
        for (int dt = 0; dt < kDTiles; ++dt) {
          const uint32_t packed = pack_bf16x2(o[dt][rh * 2 + 0] * inv_l, o[dt][rh * 2 + 1] * inv_l);
          *reinterpret_cast<uint32_t*>(out_row + dt * 8 + d_col) = packed;
        }
      }
    }
  } else {
    const int32_t split_idx = static_cast<int32_t>(blockIdx.z);
    const int64_t split_o_off = static_cast<int64_t>(split_idx) * p.partial_o_split_stride;
    const int64_t split_lse_off = static_cast<int64_t>(split_idx) * p.partial_lse_split_stride;
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      if (q_locs[rh] < desc.q_len) {
        const int64_t row_idx =
            static_cast<int64_t>(desc.q_start + q_locs[rh]) * p.num_q_heads + (kv_head * kGroupSize + g_locs[rh]);
        const float inv_l = (l_state[rh] > 0.0f) ? (1.0f / l_state[rh]) : 0.0f;
        const float lse = (l_state[rh] > 0.0f) ? (m_state[rh] + log2f(l_state[rh])) : -INFINITY;
        if ((lane & 3) == 0) {
          p.partial_lse[split_lse_off + row_idx] = lse;
        }
        float* dst_row = p.partial_o + split_o_off + row_idx * kHeadDim;
#pragma unroll
        for (int dt = 0; dt < kDTiles; ++dt) {
          *reinterpret_cast<float2*>(dst_row + dt * 8 + d_col) =
              make_float2(o[dt][rh * 2 + 0] * inv_l, o[dt][rh * 2 + 1] * inv_l);
        }
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// Stage 3: merge_splits_kernel (Grid: (max_tiles, H_kv, kTileQ), Block: G*32)
// ============================================================================
struct MergeSplitsParams {
  const float* partial_o;
  const float* partial_lse;
  bf16_t* out;
  const int32_t* tile_desc;
  const int32_t* tile_meta;
  int64_t stride_o0;
  int64_t stride_o1;
  int64_t partial_o_split_stride;
  int64_t partial_lse_split_stride;
  int32_t num_q_heads;
  int32_t split_k;
};

template <int kHeadDim, int kGroupSize, bool kUsePDL>
__global__ void __launch_bounds__(kGroupSize * 32, 1) merge_splits_kernel(const __grid_constant__ MergeSplitsParams p) {
  using namespace device;
  PDLWaitPrimary<kUsePDL>();

  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  const int32_t kv_head = static_cast<int32_t>(blockIdx.y);
  const int32_t ql = static_cast<int32_t>(blockIdx.z);
  const int g = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;

  const TileDesc desc = load_tile_desc(p.tile_desc, tile);
  if (desc.q_len == 0 || ql >= desc.q_len) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }
  if (ld_global_s32(p.tile_meta + tile) < 0) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  constexpr int kElemsPerLane = kHeadDim / 32;  // 8 floats = 4 bf16x2 = 16 B
  const int32_t q_abs = desc.q_start + ql;
  const int32_t h_q = kv_head * kGroupSize + g;
  const int64_t flat_row = static_cast<int64_t>(q_abs) * p.num_q_heads + h_q;
  bf16_t* out_row = p.out + static_cast<int64_t>(q_abs) * p.stride_o0 + static_cast<int64_t>(h_q) * p.stride_o1;

  float m_max = -INFINITY;
  for (int s = 0; s < p.split_k; ++s) {
    const float lv = ld_global_f32(p.partial_lse + static_cast<int64_t>(s) * p.partial_lse_split_stride + flat_row);
    m_max = fmaxf(m_max, lv);
  }

  if (m_max == -INFINITY) {
    *reinterpret_cast<uint4*>(out_row + lane * kElemsPerLane) = make_uint4(0u, 0u, 0u, 0u);
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  float acc[kElemsPerLane];
#pragma unroll
  for (int e = 0; e < kElemsPerLane; ++e) {
    acc[e] = 0.0f;
  }
  float w_sum = 0.0f;
  for (int s = 0; s < p.split_k; ++s) {
    const float lv = ld_global_f32(p.partial_lse + static_cast<int64_t>(s) * p.partial_lse_split_stride + flat_row);
    if (lv > -INFINITY) {
      const float w = exp2f(lv - m_max);
      w_sum += w;
      const float* po_row =
          p.partial_o + static_cast<int64_t>(s) * p.partial_o_split_stride + flat_row * kHeadDim + lane * kElemsPerLane;
      const uint4 raw0 = ld_global_u4(po_row);
      const uint4 raw1 = ld_global_u4(po_row + 4);
      float vals[8];
      __builtin_memcpy(&vals[0], &raw0, 16);
      __builtin_memcpy(&vals[4], &raw1, 16);
#pragma unroll
      for (int e = 0; e < kElemsPerLane; ++e) {
        acc[e] = fmaf(w, vals[e], acc[e]);
      }
    }
  }

  const float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
  uint4 packed;
  packed.x = pack_bf16x2(acc[0] * inv_w, acc[1] * inv_w);
  packed.y = pack_bf16x2(acc[2] * inv_w, acc[3] * inv_w);
  packed.z = pack_bf16x2(acc[4] * inv_w, acc[5] * inv_w);
  packed.w = pack_bf16x2(acc[6] * inv_w, acc[7] * inv_w);
  *reinterpret_cast<uint4*>(out_row + lane * kElemsPerLane) = packed;

  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// Stage 4: overflow_rescue_kernel (Grid: (max_tiles, H_kv), Block: 256 threads)
// Handles overflowed or duplicate-index tiles with exact FP32 online softmax.
// ============================================================================
struct OverflowRescueParams {
  const bf16_t* q;
  const bf16_t* k;
  const bf16_t* v;
  bf16_t* out;
  const int32_t* tile_desc;
  const int32_t* tile_meta;
  const int32_t* topk_indices;
  const int32_t* kv_lens;
  const int32_t* cu_seqlens_k;
  const int32_t* req_to_token;
  const void* req_indices;
  int64_t stride_q0;
  int64_t stride_q1;
  int64_t stride_k0;
  int64_t stride_k1;
  int64_t stride_v0;
  int64_t stride_v1;
  int64_t stride_o0;
  int64_t stride_o1;
  int64_t stride_i0;
  int64_t req_stride0;
  int64_t req_to_token_rows;
  int64_t req_to_token_cols;
  int64_t num_kv_rows;
  int32_t topk;
  float scale_log2e;
};

SGL_DEVICE void unpack_bf16x8(const uint4& raw, float (&dst)[8]) {
  bf16x2_t p0, p1, p2, p3;
  __builtin_memcpy(&p0, &raw.x, 4);
  __builtin_memcpy(&p1, &raw.y, 4);
  __builtin_memcpy(&p2, &raw.z, 4);
  __builtin_memcpy(&p3, &raw.w, 4);
  const float2 f0 = __bfloat1622float2(p0);
  const float2 f1 = __bfloat1622float2(p1);
  const float2 f2 = __bfloat1622float2(p2);
  const float2 f3 = __bfloat1622float2(p3);
  dst[0] = f0.x;
  dst[1] = f0.y;
  dst[2] = f1.x;
  dst[3] = f1.y;
  dst[4] = f2.x;
  dst[5] = f2.y;
  dst[6] = f3.x;
  dst[7] = f3.y;
}

template <int kHeadDim, int kGroupSize, bool kIsPaged, bool kInt64ReqIdx, bool kUsePDL>
__global__ void __launch_bounds__(256, 1) overflow_rescue_kernel(const __grid_constant__ OverflowRescueParams p) {
  using namespace device;
  PDLWaitPrimary<kUsePDL>();

  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  const int32_t kv_head = static_cast<int32_t>(blockIdx.y);
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;

  const TileDesc desc = load_tile_desc(p.tile_desc, tile);
  if (desc.q_len == 0) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }
  if (ld_global_s32(p.tile_meta + tile) >= 0) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  constexpr int kHeadsPerPass = 4;
  static_assert(kGroupSize % kHeadsPerPass == 0);
  constexpr int kElemsPerLane = kHeadDim / 32;
  static_assert(kElemsPerLane == 8);

  const int32_t kv_len_raw = ld_global_s32(p.kv_lens + desc.req_b);
  const int32_t kv_len = (kv_len_raw > 0) ? kv_len_raw : 0;

  int32_t cu_k_b = 0;
  int64_t req_idx = -1;
  bool req_valid = false;
  if constexpr (!kIsPaged) {
    cu_k_b = ld_global_s32(p.cu_seqlens_k + desc.req_b);
  } else {
    if constexpr (kInt64ReqIdx) {
      req_idx = ld_global_s64(static_cast<const int64_t*>(p.req_indices) + desc.req_b);
    } else {
      req_idx = static_cast<int64_t>(ld_global_s32(static_cast<const int32_t*>(p.req_indices) + desc.req_b));
    }
    req_valid = (req_idx >= 0 && req_idx < p.req_to_token_rows);
  }

  for (int q_local = warp_id; q_local < desc.q_len; q_local += 8) {
    const int32_t q_abs = desc.q_start + q_local;
    const int32_t* idx_row = p.topk_indices + static_cast<int64_t>(q_abs) * p.stride_i0;

    for (int h_base = 0; h_base < kGroupSize; h_base += kHeadsPerPass) {
      float q_reg[kHeadsPerPass][8];
      float o_reg[kHeadsPerPass][8];
      float m_reg[kHeadsPerPass];
      float l_reg[kHeadsPerPass];

#pragma unroll
      for (int hi = 0; hi < kHeadsPerPass; ++hi) {
        const bf16_t* q_ptr = p.q + static_cast<int64_t>(q_abs) * p.stride_q0 +
                              static_cast<int64_t>(kv_head * kGroupSize + h_base + hi) * p.stride_q1 + lane * 8;
        unpack_bf16x8(ld_global_u4(q_ptr), q_reg[hi]);
        m_reg[hi] = -INFINITY;
        l_reg[hi] = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          o_reg[hi][e] = 0.0f;
        }
      }

      for (int32_t c0 = 0; c0 < p.topk; c0 += 32) {
        const int32_t c = c0 + lane;
        const int32_t tok = (c < p.topk) ? ld_global_s32(idx_row + c) : -1;
        int32_t slot_lane = -1;
        if (tok >= 0 && tok < kv_len) {
          if constexpr (!kIsPaged) {
            const int64_t s64 = static_cast<int64_t>(cu_k_b) + tok;
            if (s64 >= 0 && s64 < p.num_kv_rows) {
              slot_lane = static_cast<int32_t>(s64);
            }
          } else {
            if (req_valid && static_cast<int64_t>(tok) < p.req_to_token_cols) {
              const int32_t s = ld_global_s32(p.req_to_token + req_idx * p.req_stride0 + tok);
              if (s >= 0 && static_cast<int64_t>(s) < p.num_kv_rows) {
                slot_lane = s;
              }
            }
          }
        }

        const int32_t limit = (p.topk - c0 < 32) ? (p.topk - c0) : 32;
        for (int j = 0; j < limit; ++j) {
          const int32_t slot = __shfl_sync(0xFFFFFFFFu, slot_lane, j);
          if (slot < 0) {
            continue;
          }
          const bf16_t* k_ptr =
              p.k + static_cast<int64_t>(slot) * p.stride_k0 + static_cast<int64_t>(kv_head) * p.stride_k1 + lane * 8;
          const bf16_t* v_ptr =
              p.v + static_cast<int64_t>(slot) * p.stride_v0 + static_cast<int64_t>(kv_head) * p.stride_v1 + lane * 8;
          float k_f[8];
          float v_f[8];
          unpack_bf16x8(ld_global_u4(k_ptr), k_f);
          unpack_bf16x8(ld_global_u4(v_ptr), v_f);

#pragma unroll
          for (int hi = 0; hi < kHeadsPerPass; ++hi) {
            float dot = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              dot = fmaf(q_reg[hi][e], k_f[e], dot);
            }
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);

            const float score = dot * p.scale_log2e;
            const float m_old = m_reg[hi];
            const float m_new = fmaxf(m_old, score);
            const float alpha = (m_old > -INFINITY) ? exp2f(m_old - m_new) : 0.0f;
            const float prob = exp2f(score - m_new);
            l_reg[hi] = l_reg[hi] * alpha + prob;
            m_reg[hi] = m_new;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              o_reg[hi][e] = fmaf(prob, v_f[e], o_reg[hi][e] * alpha);
            }
          }
        }
      }

#pragma unroll
      for (int hi = 0; hi < kHeadsPerPass; ++hi) {
        const float inv_l = (l_reg[hi] > 0.0f) ? (1.0f / l_reg[hi]) : 0.0f;
        bf16_t* out_ptr = p.out + static_cast<int64_t>(q_abs) * p.stride_o0 +
                          static_cast<int64_t>(kv_head * kGroupSize + h_base + hi) * p.stride_o1 + lane * 8;
        uint4 packed;
        packed.x = pack_bf16x2(o_reg[hi][0] * inv_l, o_reg[hi][1] * inv_l);
        packed.y = pack_bf16x2(o_reg[hi][2] * inv_l, o_reg[hi][3] * inv_l);
        packed.z = pack_bf16x2(o_reg[hi][4] * inv_l, o_reg[hi][5] * inv_l);
        packed.w = pack_bf16x2(o_reg[hi][6] * inv_l, o_reg[hi][7] * inv_l);
        *reinterpret_cast<uint4*>(out_ptr) = packed;
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

}  // namespace qsa_sm120_bf16

// ============================================================================
// Host Entrypoint Struct (exported via load_jit: run_flat, run_paged_i32, run_paged_i64)
// ============================================================================
template <int kHeadDim, int kGroupSize, bool kUsePDL>
struct Sm120QsaBf16PrefillKernel {
  static_assert(kHeadDim == 256, "Sm120QsaBf16PrefillKernel currently supports head_dim == 256");
  static_assert(
      kGroupSize == 4 || kGroupSize == 8 || kGroupSize == 12 || kGroupSize == 16,
      "Sm120QsaBf16PrefillKernel supports group_size in {4, 8, 12, 16}");

  using Traits = qsa_sm120_bf16::TileTraits<kGroupSize>;

  template <bool kIsPaged, bool kInt64ReqIdx>
  static void run_impl(
      const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k,
      const tvm::ffi::TensorView v,
      const tvm::ffi::TensorView topk_indices,
      const tvm::ffi::TensorView cu_seqlens_q,
      const tvm::ffi::TensorView kv_lens,
      const tvm::ffi::TensorView kv_map_a,  // cu_seqlens_k (flat) or req_to_token (paged)
      const tvm::ffi::TensorView kv_map_b,  // unused dummy (flat) or req_indices (paged)
      const tvm::ffi::TensorView tile_desc,
      const tvm::ffi::TensorView tile_meta,
      const tvm::ffi::TensorView union_slots,
      const tvm::ffi::TensorView union_qmask,
      const tvm::ffi::TensorView partial_o,
      const tvm::ffi::TensorView partial_lse,
      const tvm::ffi::TensorView out,
      const int32_t split_k,
      const float scale) {
    using namespace host;
    using namespace qsa_sm120_bf16;

    auto total_q = SymbolicSize{"total_q"};
    auto num_q_heads = SymbolicSize{"num_q_heads"};
    auto num_kv_rows = SymbolicSize{"num_kv_rows"};
    auto num_kv_heads = SymbolicSize{"num_kv_heads"};
    auto topk = SymbolicSize{"topk"};
    auto batch_plus_1 = SymbolicSize{"batch_plus_1"};
    auto batch = SymbolicSize{"batch"};
    auto max_tiles = SymbolicSize{"max_tiles"};
    auto chunk_tiles = SymbolicSize{"chunk_tiles"};
    auto tile_cap = SymbolicSize{"tile_cap"};
    auto device = SymbolicDevice{};

    TensorMatcher({total_q, num_q_heads, kHeadDim})
        .with_strides({-1, -1, 1})
        .with_dtype<bf16_t>()
        .with_device<kDLGPU>(device)
        .ensure_alignment(16)
        .verify(q);
    TensorMatcher({num_kv_rows, num_kv_heads, kHeadDim})
        .with_strides({-1, -1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(k);
    TensorMatcher({num_kv_rows, num_kv_heads, kHeadDim})
        .with_strides({-1, -1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(v);
    TensorMatcher({total_q, topk}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device).verify(topk_indices);
    TensorMatcher({batch_plus_1}).with_strides({1}).with_dtype<int32_t>().with_device(device).verify(cu_seqlens_q);
    TensorMatcher({batch}).with_strides({1}).with_dtype<int32_t>().with_device(device).verify(kv_lens);
    TensorMatcher({max_tiles, 4})
        .with_strides({4, 1})
        .with_dtype<int32_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(tile_desc);
    TensorMatcher({chunk_tiles}).with_strides({1}).with_dtype<int32_t>().with_device(device).verify(tile_meta);
    TensorMatcher({chunk_tiles, tile_cap})
        .with_strides({-1, 1})
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(union_slots);
    TensorMatcher({chunk_tiles, tile_cap})
        .with_strides({-1, 1})
        .with_dtype<uint8_t>()
        .with_device(device)
        .verify(union_qmask);
    TensorMatcher({total_q, num_q_heads, kHeadDim})
        .with_strides({-1, -1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(out);

    const int64_t q_rows = total_q.unwrap();
    const int64_t hq = num_q_heads.unwrap();
    const int64_t hkv = num_kv_heads.unwrap();
    const int64_t b = batch.unwrap();
    const int64_t mt = max_tiles.unwrap();
    const int64_t ct = chunk_tiles.unwrap();
    const int64_t tc = tile_cap.unwrap();
    const int64_t tk = topk.unwrap();

    CHECK_HOST(batch_plus_1.unwrap() == b + 1) << "cu_seqlens_q length must be batch + 1";
    CHECK_HOST(hkv >= 1 && hkv <= 65535) << "num_kv_heads out of CUDA gridDim.y range: " << hkv;
    CHECK_HOST(hq == hkv * kGroupSize) << "num_q_heads must equal num_kv_heads * kGroupSize";
    CHECK_HOST(q.stride(0) % 8 == 0 && q.stride(1) % 8 == 0) << "q strides must be multiples of 8";
    CHECK_HOST(k.stride(0) % 8 == 0 && k.stride(1) % 8 == 0) << "k strides must be multiples of 8";
    CHECK_HOST(v.stride(0) % 8 == 0 && v.stride(1) % 8 == 0) << "v strides must be multiples of 8";
    CHECK_HOST(out.stride(0) % 8 == 0 && out.stride(1) % 8 == 0) << "out strides must be multiples of 8";
    CHECK_HOST(union_slots.stride(0) == tc && union_qmask.stride(0) == tc) << "union buffers must be contiguous";
    CHECK_HOST(split_k >= 1 && split_k <= kMaxSplitK) << "split_k out of range: " << split_k;
    CHECK_HOST(tk >= 1 && tk <= INT32_MAX) << "topk out of range: " << tk;
    CHECK_HOST(
        b <= INT32_MAX && mt >= 1 && mt <= INT32_MAX && ct >= 1 && ct <= mt && tc >= 32 &&
        tc <= static_cast<int64_t>(kMaxUnionTokensPerTile))
        << "invalid batch/tile geometry";

    if (q_rows == 0) {
      return;
    }
    CHECK_HOST(b > 0) << "batch size must be > 0 when total_q > 0";

    int64_t req_stride0 = 0;
    int64_t req_rows = 0;
    int64_t req_cols = 0;
    if constexpr (!kIsPaged) {
      TensorMatcher({batch_plus_1}).with_strides({1}).with_dtype<int32_t>().with_device(device).verify(kv_map_a);
    } else {
      auto r_rows = SymbolicSize{"req_to_token_rows"};
      auto r_cols = SymbolicSize{"req_to_token_cols"};
      TensorMatcher({r_rows, r_cols}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device).verify(kv_map_a);
      if constexpr (kInt64ReqIdx) {
        TensorMatcher({batch}).with_strides({1}).with_dtype<int64_t>().with_device(device).verify(kv_map_b);
      } else {
        TensorMatcher({batch}).with_strides({1}).with_dtype<int32_t>().with_device(device).verify(kv_map_b);
      }
      req_stride0 = kv_map_a.stride(0);
      req_rows = r_rows.unwrap();
      req_cols = r_cols.unwrap();
    }

    int64_t partial_o_split_stride = 0;
    int64_t partial_lse_split_stride = 0;
    if (split_k > 1) {
      TensorMatcher({split_k, total_q, num_q_heads, kHeadDim})
          .with_strides({-1, -1, kHeadDim, 1})
          .with_dtype<float>()
          .with_device(device)
          .ensure_alignment(16)
          .verify(partial_o);
      TensorMatcher({split_k, total_q, num_q_heads})
          .with_strides({-1, num_q_heads, 1})
          .with_dtype<float>()
          .with_device(device)
          .verify(partial_lse);
      CHECK_HOST(partial_o.stride(1) == hq * kHeadDim) << "partial_o must be contiguous";
      partial_o_split_stride = partial_o.stride(0);
      partial_lse_split_stride = partial_lse.stride(0);
    }

    const DLDevice dl_dev = device.unwrap();

    // Stage 0: plan_tiles over all max_tiles once.
    LaunchKernel(1, 256, dl_dev)
        .config({.use_pdl = kUsePDL})(
            plan_tiles_kernel<Traits::kTileQ, kUsePDL>,
            static_cast<const int32_t*>(cu_seqlens_q.data_ptr()),
            static_cast<int32_t*>(tile_desc.data_ptr()),
            static_cast<int32_t>(b),
            static_cast<int32_t>(mt));

    const float scale_log2e = scale * device::math::log2e;
    const int32_t* tile_desc_base = static_cast<const int32_t*>(tile_desc.data_ptr());

    // Process tiles in chunks of `ct` so workspace stays <= 128 MiB even for huge total_q
    // without shrinking tile_cap and triggering artificial Stage 4 rescue overflow.
    for (int64_t tile_off = 0; tile_off < mt; tile_off += ct) {
      const int64_t cur_tiles = (mt - tile_off < ct) ? (mt - tile_off) : ct;
      const int32_t* chunk_desc = tile_desc_base + tile_off * 4;

      // Stage 1: build_tile_union (41 KB static SMEM, zero opt-in needed)
      const BuildUnionParams union_params{
          .tile_desc = chunk_desc,
          .topk_indices = static_cast<const int32_t*>(topk_indices.data_ptr()),
          .kv_lens = static_cast<const int32_t*>(kv_lens.data_ptr()),
          .cu_seqlens_k = kIsPaged ? nullptr : static_cast<const int32_t*>(kv_map_a.data_ptr()),
          .req_to_token = kIsPaged ? static_cast<const int32_t*>(kv_map_a.data_ptr()) : nullptr,
          .req_indices = kIsPaged ? kv_map_b.data_ptr() : nullptr,
          .union_slots = static_cast<int32_t*>(union_slots.data_ptr()),
          .union_qmask = static_cast<uint8_t*>(union_qmask.data_ptr()),
          .tile_meta = static_cast<int32_t*>(tile_meta.data_ptr()),
          .stride_i0 = topk_indices.stride(0),
          .req_stride0 = req_stride0,
          .req_to_token_rows = req_rows,
          .req_to_token_cols = req_cols,
          .num_kv_rows = num_kv_rows.unwrap(),
          .topk = static_cast<int32_t>(tk),
          .tile_cap_tokens = static_cast<int32_t>(tc),
      };
      LaunchKernel(static_cast<uint32_t>(cur_tiles), 128, dl_dev)
          .config({.use_pdl = kUsePDL})(
              build_tile_union_kernel<Traits::kTileQ, kIsPaged, kInt64ReqIdx, kUsePDL>, union_params);

      // Stage 2: union_attn (16.5 KB static SMEM, Q in registers, 2-4 CTAs/SM)
      const UnionAttnParams attn_params{
          .q = static_cast<const bf16_t*>(q.data_ptr()),
          .k = static_cast<const bf16_t*>(k.data_ptr()),
          .v = static_cast<const bf16_t*>(v.data_ptr()),
          .out = static_cast<bf16_t*>(out.data_ptr()),
          .partial_o = (split_k > 1) ? static_cast<float*>(partial_o.data_ptr()) : nullptr,
          .partial_lse = (split_k > 1) ? static_cast<float*>(partial_lse.data_ptr()) : nullptr,
          .tile_desc = chunk_desc,
          .tile_meta = static_cast<const int32_t*>(tile_meta.data_ptr()),
          .union_slots = static_cast<const int32_t*>(union_slots.data_ptr()),
          .union_qmask = static_cast<const uint8_t*>(union_qmask.data_ptr()),
          .stride_q0 = q.stride(0),
          .stride_q1 = q.stride(1),
          .stride_k0 = k.stride(0),
          .stride_k1 = k.stride(1),
          .stride_v0 = v.stride(0),
          .stride_v1 = v.stride(1),
          .stride_o0 = out.stride(0),
          .stride_o1 = out.stride(1),
          .partial_o_split_stride = partial_o_split_stride,
          .partial_lse_split_stride = partial_lse_split_stride,
          .num_q_heads = static_cast<int32_t>(hq),
          .tile_cap_tokens = static_cast<int32_t>(tc),
          .split_k = split_k,
          .scale_log2e = scale_log2e,
      };
      const dim3 attn_grid(
          static_cast<uint32_t>(cur_tiles), static_cast<uint32_t>(hkv), static_cast<uint32_t>(split_k));
      LaunchKernel(attn_grid, Traits::kNumThreads, dl_dev)
          .config({.use_pdl = kUsePDL})(sm120_qsa_bf16_union_attn_kernel<kHeadDim, kGroupSize, kUsePDL>, attn_params);

      // Stage 3: merge_splits (only when split_k > 1)
      if (split_k > 1) {
        const MergeSplitsParams merge_params{
            .partial_o = static_cast<const float*>(partial_o.data_ptr()),
            .partial_lse = static_cast<const float*>(partial_lse.data_ptr()),
            .out = static_cast<bf16_t*>(out.data_ptr()),
            .tile_desc = chunk_desc,
            .tile_meta = static_cast<const int32_t*>(tile_meta.data_ptr()),
            .stride_o0 = out.stride(0),
            .stride_o1 = out.stride(1),
            .partial_o_split_stride = partial_o_split_stride,
            .partial_lse_split_stride = partial_lse_split_stride,
            .num_q_heads = static_cast<int32_t>(hq),
            .split_k = split_k,
        };
        const dim3 merge_grid(
            static_cast<uint32_t>(cur_tiles), static_cast<uint32_t>(hkv), static_cast<uint32_t>(Traits::kTileQ));
        LaunchKernel(merge_grid, kGroupSize * 32, dl_dev)
            .config({.use_pdl = kUsePDL})(merge_splits_kernel<kHeadDim, kGroupSize, kUsePDL>, merge_params);
      }

      // Stage 4: overflow_rescue (early-exits in ~2 us when no tile overflowed)
      const OverflowRescueParams rescue_params{
          .q = static_cast<const bf16_t*>(q.data_ptr()),
          .k = static_cast<const bf16_t*>(k.data_ptr()),
          .v = static_cast<const bf16_t*>(v.data_ptr()),
          .out = static_cast<bf16_t*>(out.data_ptr()),
          .tile_desc = chunk_desc,
          .tile_meta = static_cast<const int32_t*>(tile_meta.data_ptr()),
          .topk_indices = static_cast<const int32_t*>(topk_indices.data_ptr()),
          .kv_lens = static_cast<const int32_t*>(kv_lens.data_ptr()),
          .cu_seqlens_k = kIsPaged ? nullptr : static_cast<const int32_t*>(kv_map_a.data_ptr()),
          .req_to_token = kIsPaged ? static_cast<const int32_t*>(kv_map_a.data_ptr()) : nullptr,
          .req_indices = kIsPaged ? kv_map_b.data_ptr() : nullptr,
          .stride_q0 = q.stride(0),
          .stride_q1 = q.stride(1),
          .stride_k0 = k.stride(0),
          .stride_k1 = k.stride(1),
          .stride_v0 = v.stride(0),
          .stride_v1 = v.stride(1),
          .stride_o0 = out.stride(0),
          .stride_o1 = out.stride(1),
          .stride_i0 = topk_indices.stride(0),
          .req_stride0 = req_stride0,
          .req_to_token_rows = req_rows,
          .req_to_token_cols = req_cols,
          .num_kv_rows = num_kv_rows.unwrap(),
          .topk = static_cast<int32_t>(tk),
          .scale_log2e = scale_log2e,
      };
      const dim3 rescue_grid(static_cast<uint32_t>(cur_tiles), static_cast<uint32_t>(hkv), 1u);
      LaunchKernel(rescue_grid, 256, dl_dev)
          .config({.use_pdl = kUsePDL})(
              overflow_rescue_kernel<kHeadDim, kGroupSize, kIsPaged, kInt64ReqIdx, kUsePDL>, rescue_params);
    }
  }

  static void run_flat(
      const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k,
      const tvm::ffi::TensorView v,
      const tvm::ffi::TensorView topk_indices,
      const tvm::ffi::TensorView cu_seqlens_q,
      const tvm::ffi::TensorView kv_lens,
      const tvm::ffi::TensorView cu_seqlens_k,
      const tvm::ffi::TensorView tile_desc,
      const tvm::ffi::TensorView tile_meta,
      const tvm::ffi::TensorView union_slots,
      const tvm::ffi::TensorView union_qmask,
      const tvm::ffi::TensorView partial_o,
      const tvm::ffi::TensorView partial_lse,
      const tvm::ffi::TensorView out,
      const int32_t split_k,
      const float scale) {
    run_impl<false, false>(
        q,
        k,
        v,
        topk_indices,
        cu_seqlens_q,
        kv_lens,
        cu_seqlens_k,
        cu_seqlens_k,
        tile_desc,
        tile_meta,
        union_slots,
        union_qmask,
        partial_o,
        partial_lse,
        out,
        split_k,
        scale);
  }

  static void run_paged_i32(
      const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k,
      const tvm::ffi::TensorView v,
      const tvm::ffi::TensorView topk_indices,
      const tvm::ffi::TensorView cu_seqlens_q,
      const tvm::ffi::TensorView kv_lens,
      const tvm::ffi::TensorView req_to_token,
      const tvm::ffi::TensorView req_indices,
      const tvm::ffi::TensorView tile_desc,
      const tvm::ffi::TensorView tile_meta,
      const tvm::ffi::TensorView union_slots,
      const tvm::ffi::TensorView union_qmask,
      const tvm::ffi::TensorView partial_o,
      const tvm::ffi::TensorView partial_lse,
      const tvm::ffi::TensorView out,
      const int32_t split_k,
      const float scale) {
    run_impl<true, false>(
        q,
        k,
        v,
        topk_indices,
        cu_seqlens_q,
        kv_lens,
        req_to_token,
        req_indices,
        tile_desc,
        tile_meta,
        union_slots,
        union_qmask,
        partial_o,
        partial_lse,
        out,
        split_k,
        scale);
  }

  static void run_paged_i64(
      const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k,
      const tvm::ffi::TensorView v,
      const tvm::ffi::TensorView topk_indices,
      const tvm::ffi::TensorView cu_seqlens_q,
      const tvm::ffi::TensorView kv_lens,
      const tvm::ffi::TensorView req_to_token,
      const tvm::ffi::TensorView req_indices,
      const tvm::ffi::TensorView tile_desc,
      const tvm::ffi::TensorView tile_meta,
      const tvm::ffi::TensorView union_slots,
      const tvm::ffi::TensorView union_qmask,
      const tvm::ffi::TensorView partial_o,
      const tvm::ffi::TensorView partial_lse,
      const tvm::ffi::TensorView out,
      const int32_t split_k,
      const float scale) {
    run_impl<true, true>(
        q,
        k,
        v,
        topk_indices,
        cu_seqlens_q,
        kv_lens,
        req_to_token,
        req_indices,
        tile_desc,
        tile_meta,
        union_slots,
        union_qmask,
        partial_o,
        partial_lse,
        out,
        split_k,
        scale);
  }
};

}  // namespace sglang
