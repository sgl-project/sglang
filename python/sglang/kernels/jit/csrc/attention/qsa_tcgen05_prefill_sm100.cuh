// SPDX-License-Identifier: Apache-2.0
// Blackwell (SM100a/SM103a) warp-specialized tcgen05.mma Block-4 GQ=16 QSA
// sparse prefill attention (16 query heads, 2 KV heads, head_dim 256) with
// SWIZZLE_128B zero-bank-conflict SMEM layout, zero local stack spills, and
// optional fused strided-3D sigmoid output gate.
//
// Optimal for short/medium context & high-batch compressed-4 QSA prefills
// (max_kv <= 8192, e.g., 1K, 8K, bs=64x2K), achieving 1.9x-3.5x speedup over
// Triton mma.sync with BF16 1-ULP parity.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <limits>

namespace sglang::qsa_tcgen05_prefill_sm100 {

inline constexpr int kQueryHeads = 16;
inline constexpr int kKvHeads = 2;
inline constexpr int kGroup = 8;
inline constexpr int kGQ = 16;
inline constexpr int kTileM = 128;
inline constexpr int kTileN = 64;
inline constexpr int kTileBlocks = 16;
inline constexpr int kDim = 256;
inline constexpr uint32_t kLog2eBits = 0x3FB8AA3Bu;
inline constexpr int kUnionChunkBlocks = 32768;

__device__ __forceinline__ int swz128(int row, int col16) {
  return col16 ^ (row & 7);
}

__device__ __forceinline__ uint64_t
make_smem_desc(uint32_t smem_addr, uint32_t lbo, uint32_t sbo, uint32_t swizzle_type) {
  uint64_t d = 0;
  d |= (static_cast<uint64_t>(smem_addr >> 4) & 0x3FFFULL);
  d |= (static_cast<uint64_t>(lbo >> 4) & 0x3FFFULL) << 16;
  d |= (static_cast<uint64_t>(sbo >> 4) & 0x3FFFULL) << 32;
  d |= (1ULL << 46);
  d |= (static_cast<uint64_t>(swizzle_type) & 0x7ULL) << 61;
  return d;
}

__device__ __forceinline__ uint32_t make_idesc_bf16(int M, int N, bool a_mn, bool b_mn) {
  uint32_t d = 0;
  d |= (1u << 4);
  d |= (1u << 7);
  d |= (1u << 10);
  if (a_mn) d |= (1u << 15);
  if (b_mn) d |= (1u << 16);
  d |= (static_cast<uint32_t>(N >> 3) & 0x3Fu) << 17;
  d |= (static_cast<uint32_t>(M >> 4) & 0x1Fu) << 24;
  return d;
}

__device__ __forceinline__ void
tcgen05_mma_bf16(uint32_t taddr, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, bool accum) {
  if (accum) {
    asm volatile(
        "{ .reg .pred p; setp.eq.b32 p, 0, 0; "
        "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }" ::"r"(taddr),
        "l"(desc_a),
        "l"(desc_b),
        "r"(idesc));
  } else {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, 0, 0; "
        "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }" ::"r"(taddr),
        "l"(desc_a),
        "l"(desc_b),
        "r"(idesc));
  }
}

__device__ __forceinline__ void tcgen05_commit(uint32_t mbar_addr) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(mbar_addr));
}

__device__ __forceinline__ void mbar_init(uint32_t mbar_addr, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(mbar_addr), "r"(count));
}

__device__ __forceinline__ void mbar_arrive(uint32_t mbar_addr) {
  asm volatile("{ .reg .b64 state; mbarrier.arrive.shared::cta.b64 state, [%0]; }" ::"r"(mbar_addr));
}

__device__ __forceinline__ void mbar_wait(uint32_t mbar_addr, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "MW_%=:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 0x989680;\n\t"
      "@!p bra MW_%=;\n\t"
      "}" ::"r"(mbar_addr),
      "r"(parity));
}

__device__ __forceinline__ void tcgen05_ld_x32(uint32_t taddr, float r[32]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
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
        "=f"(r[15]),
        "=f"(r[16]),
        "=f"(r[17]),
        "=f"(r[18]),
        "=f"(r[19]),
        "=f"(r[20]),
        "=f"(r[21]),
        "=f"(r[22]),
        "=f"(r[23]),
        "=f"(r[24]),
        "=f"(r[25]),
        "=f"(r[26]),
        "=f"(r[27]),
        "=f"(r[28]),
        "=f"(r[29]),
        "=f"(r[30]),
        "=f"(r[31])
      : "r"(taddr));
  asm volatile("tcgen05.wait::ld.sync.aligned;");
}

__device__ __forceinline__ void tcgen05_st_x32(uint32_t taddr, const float r[32]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x32.b32 [%32], "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31};" ::"f"(r[0]),
      "f"(r[1]),
      "f"(r[2]),
      "f"(r[3]),
      "f"(r[4]),
      "f"(r[5]),
      "f"(r[6]),
      "f"(r[7]),
      "f"(r[8]),
      "f"(r[9]),
      "f"(r[10]),
      "f"(r[11]),
      "f"(r[12]),
      "f"(r[13]),
      "f"(r[14]),
      "f"(r[15]),
      "f"(r[16]),
      "f"(r[17]),
      "f"(r[18]),
      "f"(r[19]),
      "f"(r[20]),
      "f"(r[21]),
      "f"(r[22]),
      "f"(r[23]),
      "f"(r[24]),
      "f"(r[25]),
      "f"(r[26]),
      "f"(r[27]),
      "f"(r[28]),
      "f"(r[29]),
      "f"(r[30]),
      "f"(r[31]),
      "r"(taddr));
  asm volatile("tcgen05.wait::st.sync.aligned;");
}

__device__ __forceinline__ float exp2_approx(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ uint32_t pack_bf16(float hi, float lo) {
  uint32_t packed;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(hi), "f"(lo));
  return packed;
}

__device__ __forceinline__ void cp_async_16_cg(uint32_t dst, const void* src, uint32_t bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}

__global__ void build_block4_union_gq16_kernel(
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ cu_q,
    const int32_t* __restrict__ kv_lens,
    uint32_t* __restrict__ union_packed,
    int32_t* __restrict__ union_counts,
    int32_t topk,
    int32_t max_groups,
    int32_t max_union_blocks,
    int32_t smem_blocks) {
  extern __shared__ uint32_t smem_u32[];
  uint16_t* bitmap = reinterpret_cast<uint16_t*>(smem_u32);
  __shared__ int warp_counts[8];
  __shared__ int chunk_base_out;

  const int grp = static_cast<int>(blockIdx.x);
  const int seq = static_cast<int>(blockIdx.y);
  const int q_start = cu_q[seq];
  const int q_len = cu_q[seq + 1] - q_start;
  const int q_rel0 = grp * kGQ;
  if (q_rel0 >= q_len) return;

  const int kv_len = kv_lens[seq];
  const int num_blocks = (kv_len + 3) >> 2;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  uint32_t* out_row = union_packed + static_cast<int64_t>(seq * max_groups + grp) * max_union_blocks;
  if (tid == 0) chunk_base_out = 0;
  __syncthreads();

  for (int b_start = 0; b_start < num_blocks; b_start += smem_blocks) {
    const int b_len = min(smem_blocks, num_blocks - b_start);
    const int u32_len = (b_len + 1) >> 1;
    for (int i = tid; i < u32_len; i += 256)
      smem_u32[i] = 0u;
    __syncthreads();

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int qg = warp + pass * 8;
      const int q_rel = q_rel0 + qg;
      if (q_rel < q_len) {
        const int32_t* idx_row = indices + static_cast<int64_t>(q_start + q_rel) * topk;
        const uint32_t bit = 1u << qg;
        for (int c = lane; c < topk; c += 32) {
          const int pos = idx_row[c];
          if (pos >= 0 && pos < kv_len && (pos & 3) == 0) {
            const int b = pos >> 2;
            if (b >= b_start && b < b_start + b_len) {
              const int lb = b - b_start;
              const uint32_t val = bit << ((lb & 1) * 16);
              atomicOr(&smem_u32[lb >> 1], val);
            }
          }
        }
      }
    }
    __syncthreads();

    const int n_iters = (b_len + 255) >> 8;
    for (int it = 0; it < n_iters; ++it) {
      const int lb = it * 256 + tid;
      const uint16_t m = (lb < b_len) ? bitmap[lb] : 0;
      const bool active = (m != 0);
      const uint32_t ballot = __ballot_sync(0xffffffffu, active);
      const int lane_off = __popc(ballot & ((1u << lane) - 1u));
      if (lane == 0) warp_counts[warp] = __popc(ballot);
      __syncthreads();

      int warp_off = 0, total_step = 0;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        if (w < warp) warp_off += warp_counts[w];
        total_step += warp_counts[w];
      }
      const int base = chunk_base_out;
      if (active) {
        const int out_pos = base + warp_off + lane_off;
        if (out_pos < max_union_blocks) {
          out_row[out_pos] = (static_cast<uint32_t>(b_start + lb) << 16) | static_cast<uint32_t>(m);
        }
      }
      __syncthreads();
      if (tid == 0) chunk_base_out = base + total_step;
      __syncthreads();
    }
  }
  if (tid == 0) union_counts[seq * max_groups + grp] = min(chunk_base_out, max_union_blocks);
}

struct Params {
  const __nv_bfloat16* q;
  const uint8_t* k;
  const uint8_t* v;
  const __nv_bfloat16* gate;
  __nv_bfloat16* out;
  const uint32_t* union_packed;
  const int32_t* union_counts;
  const int32_t* cu_q;
  const int32_t* cu_k;
  const int32_t* kv_lens;
  int64_t gate_stride_row;
  int64_t gate_stride_head;
  float scale;
  int32_t max_groups;
  int32_t max_union_blocks;
};

struct alignas(128) SmemStorage {
  uint8_t sQ[4][128 * 128];       // 64 KB
  uint8_t sK[2][4][64 * 128];     // 64 KB
  uint8_t sV[2][4][64 * 128];     // 64 KB
  uint8_t sP[2][128 * 128];       // 32 KB
  uint32_t meta[4][kTileBlocks];  // 256 B
  uint64_t mbar_k_ready0, mbar_k_ready1;
  uint64_t mbar_v_ready0, mbar_v_ready1;
  uint64_t mbar_k_done0, mbar_k_done1;
  uint64_t mbar_v_done0, mbar_v_done1;
  uint64_t mbar_s_ready0, mbar_s_ready1;
  uint64_t mbar_s_cons0, mbar_s_cons1;
  uint64_t mbar_p_ready0, mbar_p_ready1;
  uint64_t mbar_pv_done0, mbar_pv_done1;
  uint32_t tmem_base;
};
static_assert(sizeof(SmemStorage) <= 232448, "SmemStorage exceeds 227KB");

__device__ __noinline__ void rescale_tmem_o(uint32_t taddr_o0, uint32_t taddr_o1, uint32_t row_off, float alpha) {
#pragma unroll 1
  for (int c = 0; c < 128; c += 32) {
    float o0[32], o1[32];
    tcgen05_ld_x32(taddr_o0 + row_off + c, o0);
    tcgen05_ld_x32(taddr_o1 + row_off + c, o1);
#pragma unroll
    for (int k = 0; k < 32; ++k) {
      o0[k] *= alpha;
      o1[k] *= alpha;
    }
    tcgen05_st_x32(taddr_o0 + row_off + c, o0);
    tcgen05_st_x32(taddr_o1 + row_off + c, o1);
  }
}

__global__ void __launch_bounds__(256, 1) tcgen05_gq16_prefill_kernel(const Params p) {
  extern __shared__ uint8_t raw_smem[];
  SmemStorage& smem = *reinterpret_cast<SmemStorage*>(raw_smem);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int grp = static_cast<int>(blockIdx.x);
  const int kv_h = static_cast<int>(blockIdx.y) % kKvHeads;
  const int seq = static_cast<int>(blockIdx.y) / kKvHeads;

  const int q_start = p.cu_q[seq];
  const int q_len = p.cu_q[seq + 1] - q_start;
  const int q_rel0 = grp * kGQ;
  if (q_rel0 >= q_len) return;

  const int64_t k_start = p.cu_k[seq];
  const int kv_len = p.kv_lens[seq];
  const int n_ublks = p.union_counts[seq * p.max_groups + grp];
  const int num_tiles = (n_ublks + kTileBlocks - 1) / kTileBlocks;

  if (num_tiles <= 0) {
    if (tid < 128) {
      const int qg = tid >> 3;
      const int h = tid & 7;
      const int q_rel = q_rel0 + qg;
      if (q_rel < q_len) {
        uint4* dst = reinterpret_cast<uint4*>(
            p.out + (static_cast<int64_t>(q_start + q_rel) * kQueryHeads + kv_h * kGroup + h) * kDim);
        for (int i = 0; i < 32; ++i)
          dst[i] = make_uint4(0, 0, 0, 0);
      }
    }
    return;
  }

  const uint32_t m_kr0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.mbar_k_ready0));
  const uint32_t m_kr1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.mbar_k_ready1));
  const uint32_t m_vr0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.mbar_v_ready0));
  const uint32_t m_vr1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.mbar_v_ready1));
  const uint32_t m_kd0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.mbar_k_done0));
  const uint32_t m_kd1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.mbar_k_done1));
  const uint32_t m_vd0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.mbar_v_done0));
  const uint32_t m_vd1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.mbar_v_done1));
  const uint32_t m_sr0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.mbar_s_ready0));
  const uint32_t m_sr1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.mbar_s_ready1));
  const uint32_t m_sc0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.mbar_s_cons0));
  const uint32_t m_sc1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.mbar_s_cons1));
  const uint32_t m_pr0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.mbar_p_ready0));
  const uint32_t m_pr1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.mbar_p_ready1));
  const uint32_t m_pvd0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.mbar_pv_done0));
  const uint32_t m_pvd1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.mbar_pv_done1));

  if (tid == 0) {
    mbar_init(m_kr0, 96);
    mbar_init(m_kr1, 96);
    mbar_init(m_vr0, 96);
    mbar_init(m_vr1, 96);
    mbar_init(m_kd0, 1);
    mbar_init(m_kd1, 1);
    mbar_init(m_vd0, 1);
    mbar_init(m_vd1, 1);
    mbar_init(m_sr0, 1);
    mbar_init(m_sr1, 1);
    mbar_init(m_sc0, 128);
    mbar_init(m_sc1, 128);
    mbar_init(m_pr0, 128);
    mbar_init(m_pr1, 128);
    mbar_init(m_pvd0, 1);
    mbar_init(m_pvd1, 1);
  }
  if (warp == 0) {
    uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.tmem_base));
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" ::"r"(dst));
  }

  {
    const float s_log2e = p.scale * __uint_as_float(kLog2eBits);
    for (int idx = tid; idx < 128 * 32; idx += 256) {
      const int row = idx >> 5;
      const int ch = idx & 31;
      const int sl = ch >> 3;
      const int c16 = ch & 7;
      const int qg = row >> 3;
      const int h = row & 7;
      const int q_rel = q_rel0 + qg;
      uint32_t* dst32 = reinterpret_cast<uint32_t*>(smem.sQ[sl] + row * 128 + swz128(row, c16) * 16);
      if (q_rel < q_len) {
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(
            p.q + (static_cast<int64_t>(q_start + q_rel) * kQueryHeads + kv_h * kGroup + h) * kDim + ch * 8);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint32_t raw = src32[i];
          const float lo = __uint_as_float((raw & 0xffffu) << 16) * s_log2e;
          const float hi = __uint_as_float(raw & 0xffff0000u) * s_log2e;
          dst32[i] = pack_bf16(hi, lo);
        }
      } else {
        dst32[0] = 0u;
        dst32[1] = 0u;
        dst32[2] = 0u;
        dst32[3] = 0u;
      }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();

  const uint32_t tmem_base = smem.tmem_base;
  const uint32_t taddr_s0 = tmem_base;
  const uint32_t taddr_s1 = tmem_base + 64;
  const uint32_t taddr_o0 = tmem_base + 128;
  const uint32_t taddr_o1 = tmem_base + 256;

  if (warp >= 5) {
    const int pwarp = warp - 5;
    const int b_beg = (pwarp == 0) ? 0 : (pwarp == 1 ? 5 : 10);
    const int b_end = (pwarp == 0) ? 5 : (pwarp == 1 ? 10 : 16);
    const uint8_t* const k_base = p.k + (k_start * kKvHeads + kv_h) * (kDim * 2);
    const uint8_t* const v_base = p.v + (k_start * kKvHeads + kv_h) * (kDim * 2);
    const uint32_t* const urow = p.union_packed + static_cast<int64_t>(seq * p.max_groups + grp) * p.max_union_blocks;

    const int sub_tok = lane >> 3;
    const int c16 = lane & 7;
    const uint32_t saK0 = static_cast<uint32_t>(__cvta_generic_to_shared(smem.sK[0][0]));
    const uint32_t saK1 = static_cast<uint32_t>(__cvta_generic_to_shared(smem.sK[1][0]));
    const uint32_t saV0 = static_cast<uint32_t>(__cvta_generic_to_shared(smem.sV[0][0]));
    const uint32_t saV1 = static_cast<uint32_t>(__cvta_generic_to_shared(smem.sV[1][0]));

    auto load_tile_pk = [&](int tile) -> uint32_t {
      uint32_t my_pk = 0u;
      if (lane < kTileBlocks) {
        const int g_idx = tile * kTileBlocks + lane;
        my_pk = (g_idx < n_ublks) ? urow[g_idx] : 0u;
        if (pwarp == 0) smem.meta[tile & 3][lane] = my_pk;
      }
      return my_pk;
    };

    auto issue_kv = [&](uint32_t sa_sl, const uint8_t* base_ptr, uint32_t my_pk) {
#pragma unroll
      for (int bi = 0; bi < 6; ++bi) {
        const int b_idx = b_beg + bi;
        if (b_idx < b_end) {
          const uint32_t pk = __shfl_sync(0xffffffffu, my_pk, b_idx);
          const int bid = (pk != 0u) ? static_cast<int>(pk >> 16) : -1;
          const int tok_local = b_idx * 4 + sub_tok;
          const int pos = (bid >= 0) ? (bid * 4 + sub_tok) : -1;
          const bool ok = (pos >= 0 && pos < kv_len);
          const uint8_t* row_src = base_ptr + static_cast<int64_t>(ok ? pos : 0) * (kKvHeads * kDim * 2) + c16 * 16;
          const uint32_t dst_off = tok_local * 128 + swz128(tok_local, c16) * 16;
          const uint32_t bytes = ok ? 16u : 0u;
          cp_async_16_cg(sa_sl + 0 * 8192 + dst_off, row_src + 0 * 128, bytes);
          cp_async_16_cg(sa_sl + 1 * 8192 + dst_off, row_src + 1 * 128, bytes);
          cp_async_16_cg(sa_sl + 2 * 8192 + dst_off, row_src + 2 * 128, bytes);
          cp_async_16_cg(sa_sl + 3 * 8192 + dst_off, row_src + 3 * 128, bytes);
        }
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    };

    uint32_t p_kd0 = 0, p_kd1 = 0, p_vd0 = 0, p_vd1 = 0;
    const uint32_t pk0 = load_tile_pk(0);
    issue_kv(saK0, k_base, pk0);
    issue_kv(saV0, v_base, pk0);

    if (num_tiles == 1) {
      asm volatile("cp.async.wait_group 1;" ::: "memory");
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      mbar_arrive(m_kr0);
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      mbar_arrive(m_vr0);
    } else {
      const uint32_t pk1 = load_tile_pk(1);
      issue_kv(saK1, k_base, pk1);
      asm volatile("cp.async.wait_group 2;" ::: "memory");
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      mbar_arrive(m_kr0);

      issue_kv(saV1, v_base, pk1);
      asm volatile("cp.async.wait_group 2;" ::: "memory");
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      mbar_arrive(m_vr0);

      for (int tile = 2; tile < num_tiles; ++tile) {
        const bool s1 = (tile & 1) != 0;
        const uint32_t pk_t = load_tile_pk(tile);
        if (!s1) {
          mbar_wait(m_kd0, p_kd0);
          p_kd0 ^= 1u;
          issue_kv(saK0, k_base, pk_t);
          asm volatile("cp.async.wait_group 2;" ::: "memory");
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          mbar_arrive(m_kr1);

          mbar_wait(m_vd0, p_vd0);
          p_vd0 ^= 1u;
          issue_kv(saV0, v_base, pk_t);
          asm volatile("cp.async.wait_group 2;" ::: "memory");
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          mbar_arrive(m_vr1);
        } else {
          mbar_wait(m_kd1, p_kd1);
          p_kd1 ^= 1u;
          issue_kv(saK1, k_base, pk_t);
          asm volatile("cp.async.wait_group 2;" ::: "memory");
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          mbar_arrive(m_kr0);

          mbar_wait(m_vd1, p_vd1);
          p_vd1 ^= 1u;
          issue_kv(saV1, v_base, pk_t);
          asm volatile("cp.async.wait_group 2;" ::: "memory");
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          mbar_arrive(m_vr0);
        }
      }

      const bool last_s1 = ((num_tiles - 1) & 1) != 0;
      asm volatile("cp.async.wait_group 1;" ::: "memory");
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      mbar_arrive(last_s1 ? m_kr1 : m_kr0);
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      mbar_arrive(last_s1 ? m_vr1 : m_vr0);
    }
  } else if (warp == 4) {
    if (lane == 0) {
      const uint32_t idesc_qk = make_idesc_bf16(128, 64, false, false);
      const uint32_t idesc_pv = make_idesc_bf16(128, 128, false, true);

      const uint32_t saQ0 = static_cast<uint32_t>(__cvta_generic_to_shared(smem.sQ[0]));
      const uint32_t saQ1 = static_cast<uint32_t>(__cvta_generic_to_shared(smem.sQ[1]));
      const uint32_t saQ2 = static_cast<uint32_t>(__cvta_generic_to_shared(smem.sQ[2]));
      const uint32_t saQ3 = static_cast<uint32_t>(__cvta_generic_to_shared(smem.sQ[3]));
      const uint32_t saP0 = static_cast<uint32_t>(__cvta_generic_to_shared(smem.sP[0]));
      const uint32_t saP1 = static_cast<uint32_t>(__cvta_generic_to_shared(smem.sP[1]));

      uint32_t p_kr0 = 0, p_kr1 = 0, p_vr0 = 0, p_vr1 = 0;
      uint32_t p_sc0 = 0, p_sc1 = 0, p_pr0 = 0, p_pr1 = 0;

      auto run_qk = [&](bool s1) {
        asm volatile("tcgen05.fence::before_thread_sync;");
        const uint32_t taddr = s1 ? taddr_s1 : taddr_s0;
        const uint32_t saK_base = static_cast<uint32_t>(__cvta_generic_to_shared(s1 ? smem.sK[1][0] : smem.sK[0][0]));
        constexpr uint32_t kSlabStride = 64 * 128;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          tcgen05_mma_bf16(
              taddr,
              make_smem_desc(saQ0 + ks * 32, 16, 1024, 2),
              make_smem_desc(saK_base + 0 * kSlabStride + ks * 32, 16, 1024, 2),
              idesc_qk,
              ks > 0);
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          tcgen05_mma_bf16(
              taddr,
              make_smem_desc(saQ1 + ks * 32, 16, 1024, 2),
              make_smem_desc(saK_base + 1 * kSlabStride + ks * 32, 16, 1024, 2),
              idesc_qk,
              true);
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          tcgen05_mma_bf16(
              taddr,
              make_smem_desc(saQ2 + ks * 32, 16, 1024, 2),
              make_smem_desc(saK_base + 2 * kSlabStride + ks * 32, 16, 1024, 2),
              idesc_qk,
              true);
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          tcgen05_mma_bf16(
              taddr,
              make_smem_desc(saQ3 + ks * 32, 16, 1024, 2),
              make_smem_desc(saK_base + 3 * kSlabStride + ks * 32, 16, 1024, 2),
              idesc_qk,
              true);
        }
        tcgen05_commit(s1 ? m_sr1 : m_sr0);
        tcgen05_commit(s1 ? m_kd1 : m_kd0);
      };

      mbar_wait(m_kr0, p_kr0);
      p_kr0 ^= 1u;
      run_qk(false);
      if (num_tiles > 1) {
        mbar_wait(m_kr1, p_kr1);
        p_kr1 ^= 1u;
        run_qk(true);
      }

      for (int tile = 0; tile < num_tiles; ++tile) {
        const bool s1 = (tile & 1) != 0;
        if (!s1) {
          mbar_wait(m_pr0, p_pr0);
          p_pr0 ^= 1u;
          mbar_wait(m_vr0, p_vr0);
          p_vr0 ^= 1u;
        } else {
          mbar_wait(m_pr1, p_pr1);
          p_pr1 ^= 1u;
          mbar_wait(m_vr1, p_vr1);
          p_vr1 ^= 1u;
        }
        asm volatile("tcgen05.fence::before_thread_sync;");
        const uint32_t saP = s1 ? saP1 : saP0;
        const uint32_t saV0 = static_cast<uint32_t>(__cvta_generic_to_shared(s1 ? smem.sV[1][0] : smem.sV[0][0]));
        const uint32_t saV2 = saV0 + 2 * 64 * 128;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const uint64_t da = make_smem_desc(saP + ks * 32, 16, 1024, 2);
          const uint64_t db0 = make_smem_desc(saV0 + ks * 2048, 8192, 1024, 2);
          const uint64_t db1 = make_smem_desc(saV2 + ks * 2048, 8192, 1024, 2);
          const bool acc = (tile > 0 || ks > 0);
          tcgen05_mma_bf16(taddr_o0, da, db0, idesc_pv, acc);
          tcgen05_mma_bf16(taddr_o1, da, db1, idesc_pv, acc);
        }
        tcgen05_commit(s1 ? m_pvd1 : m_pvd0);
        tcgen05_commit(s1 ? m_vd1 : m_vd0);

        if (tile + 2 < num_tiles) {
          if (!s1) {
            mbar_wait(m_kr0, p_kr0);
            p_kr0 ^= 1u;
            mbar_wait(m_sc0, p_sc0);
            p_sc0 ^= 1u;
            run_qk(false);
          } else {
            mbar_wait(m_kr1, p_kr1);
            p_kr1 ^= 1u;
            mbar_wait(m_sc1, p_sc1);
            p_sc1 ^= 1u;
            run_qk(true);
          }
        }
      }
    }
  } else {
    const int qg = tid >> 3;
    const int h = tid & 7;
    const int q_rel = q_rel0 + qg;
    const bool q_valid = (q_rel < q_len);
    const int q_visible = min(q_rel + (kv_len - q_len), kv_len - 1);
    const uint32_t q_bit = q_valid ? (1u << qg) : 0u;
    const uint32_t row_off = static_cast<uint32_t>(warp * 32) << 16;

    float m_cur = -INFINITY;
    float l_cur = 0.0f;
    uint32_t p_sr0 = 0, p_sr1 = 0, p_pvd0 = 0, p_pvd1 = 0;

    for (int tile = 0; tile < num_tiles; ++tile) {
      const bool s1 = (tile & 1) != 0;
      const int mslot = tile & 3;
      if (!s1) {
        mbar_wait(m_sr0, p_sr0);
        p_sr0 ^= 1u;
      } else {
        mbar_wait(m_sr1, p_sr1);
        p_sr1 ^= 1u;
      }
      asm volatile("tcgen05.fence::after_thread_sync;");

      float s[64];
      const uint32_t ts = (s1 ? taddr_s1 : taddr_s0) + row_off;
      tcgen05_ld_x32(ts, &s[0]);
      tcgen05_ld_x32(ts + 32, &s[32]);
      mbar_arrive(s1 ? m_sc1 : m_sc0);

      float rmax0 = -INFINITY, rmax1 = -INFINITY, rmax2 = -INFINITY, rmax3 = -INFINITY;
#pragma unroll
      for (int bi = 0; bi < kTileBlocks; ++bi) {
        const uint32_t pk = smem.meta[mslot][bi];
        const bool sel = ((pk & q_bit) != 0u);
        const int base_tok = static_cast<int>(pk >> 16) * 4;
        const float v0 = (sel && base_tok + 0 <= q_visible) ? s[bi * 4 + 0] : -INFINITY;
        const float v1 = (sel && base_tok + 1 <= q_visible) ? s[bi * 4 + 1] : -INFINITY;
        const float v2 = (sel && base_tok + 2 <= q_visible) ? s[bi * 4 + 2] : -INFINITY;
        const float v3 = (sel && base_tok + 3 <= q_visible) ? s[bi * 4 + 3] : -INFINITY;
        s[bi * 4 + 0] = v0;
        s[bi * 4 + 1] = v1;
        s[bi * 4 + 2] = v2;
        s[bi * 4 + 3] = v3;
        rmax0 = fmaxf(rmax0, v0);
        rmax1 = fmaxf(rmax1, v1);
        rmax2 = fmaxf(rmax2, v2);
        rmax3 = fmaxf(rmax3, v3);
      }
      const float row_max = fmaxf(fmaxf(rmax0, rmax1), fmaxf(rmax2, rmax3));

      const float m_new = fmaxf(m_cur, row_max);
      const bool changed = (m_new > m_cur) && (m_cur != -INFINITY);
      const float alpha = changed ? exp2_approx(m_cur - m_new) : 1.0f;

      const float neg_m = (m_new == -INFINITY) ? 0.0f : -m_new;
      float rsum0 = 0.0f, rsum1 = 0.0f;
      uint8_t* p_row_base = (s1 ? smem.sP[1] : smem.sP[0]) + tid * 128;
#pragma unroll
      for (int c16 = 0; c16 < 8; ++c16) {
        const int b = c16 * 8;
        const float p0 = exp2_approx(s[b + 0] + neg_m);
        const float p1 = exp2_approx(s[b + 1] + neg_m);
        const float p2 = exp2_approx(s[b + 2] + neg_m);
        const float p3 = exp2_approx(s[b + 3] + neg_m);
        const float p4 = exp2_approx(s[b + 4] + neg_m);
        const float p5 = exp2_approx(s[b + 5] + neg_m);
        const float p6 = exp2_approx(s[b + 6] + neg_m);
        const float p7 = exp2_approx(s[b + 7] + neg_m);
        rsum0 += (p0 + p1) + (p2 + p3);
        rsum1 += (p4 + p5) + (p6 + p7);
        *reinterpret_cast<uint4*>(p_row_base + swz128(tid, c16) * 16) =
            make_uint4(pack_bf16(p1, p0), pack_bf16(p3, p2), pack_bf16(p5, p4), pack_bf16(p7, p6));
      }

      l_cur = (m_cur == -INFINITY ? 0.0f : l_cur * alpha) + (rsum0 + rsum1);
      m_cur = m_new;

      if (tile > 0) {
        if (!s1) {
          mbar_wait(m_pvd1, p_pvd1);
          p_pvd1 ^= 1u;
        } else {
          mbar_wait(m_pvd0, p_pvd0);
          p_pvd0 ^= 1u;
        }
        asm volatile("tcgen05.fence::after_thread_sync;");
        if (__any_sync(0xffffffffu, changed)) {
          rescale_tmem_o(taddr_o0, taddr_o1, row_off, alpha);
        }
      }

      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      mbar_arrive(s1 ? m_pr1 : m_pr0);
    }

    const bool last_s1 = ((num_tiles - 1) & 1) != 0;
    mbar_wait(last_s1 ? m_pvd1 : m_pvd0, last_s1 ? p_pvd1 : p_pvd0);
    asm volatile("tcgen05.fence::after_thread_sync;");

    {
      const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
      const int64_t q_abs = static_cast<int64_t>(q_start + q_rel);
      const int head = kv_h * kGroup + h;
      __nv_bfloat16* out_ptr = q_valid ? (p.out + (q_abs * kQueryHeads + head) * kDim) : nullptr;
      const __nv_bfloat16* gate_ptr =
          (q_valid && p.gate) ? (p.gate + q_abs * p.gate_stride_row + head * p.gate_stride_head) : nullptr;

#pragma unroll 1
      for (int half = 0; half < 2; ++half) {
        const uint32_t tbase = (half == 0 ? taddr_o0 : taddr_o1) + row_off;
#pragma unroll 1
        for (int c = 0; c < 128; c += 32) {
          float o[32];
          tcgen05_ld_x32(tbase + c, o);
          if (q_valid) {
            uint4* dst128 = reinterpret_cast<uint4*>(out_ptr + half * 128 + c);
            if (gate_ptr != nullptr) {
              const uint4* g128 = reinterpret_cast<const uint4*>(gate_ptr + half * 128 + c);
              const uint4 gv0 = g128[0];
              const uint4 gv1 = g128[1];
              const uint4 gv2 = g128[2];
              const uint4 gv3 = g128[3];
              const uint32_t grs[16] = {
                  gv0.x,
                  gv0.y,
                  gv0.z,
                  gv0.w,
                  gv1.x,
                  gv1.y,
                  gv1.z,
                  gv1.w,
                  gv2.x,
                  gv2.y,
                  gv2.z,
                  gv2.w,
                  gv3.x,
                  gv3.y,
                  gv3.z,
                  gv3.w,
              };
              uint32_t out32[16];
#pragma unroll
              for (int k = 0; k < 16; ++k) {
                const uint32_t gr = grs[k];
                const float g0 = __uint_as_float((gr & 0xffffu) << 16);
                const float g1 = __uint_as_float(gr & 0xffff0000u);
                const float s0 = __fdividef(1.0f, 1.0f + __expf(-g0));
                const float s1_v = __fdividef(1.0f, 1.0f + __expf(-g1));
                const float a0 = __bfloat162float(__float2bfloat16_rn(o[2 * k] * inv_l));
                const float a1 = __bfloat162float(__float2bfloat16_rn(o[2 * k + 1] * inv_l));
                out32[k] = pack_bf16(a1 * s1_v, a0 * s0);
              }
              dst128[0] = make_uint4(out32[0], out32[1], out32[2], out32[3]);
              dst128[1] = make_uint4(out32[4], out32[5], out32[6], out32[7]);
              dst128[2] = make_uint4(out32[8], out32[9], out32[10], out32[11]);
              dst128[3] = make_uint4(out32[12], out32[13], out32[14], out32[15]);
            } else {
              uint32_t out32[16];
#pragma unroll
              for (int k = 0; k < 16; ++k) {
                out32[k] = pack_bf16(o[2 * k + 1] * inv_l, o[2 * k] * inv_l);
              }
              dst128[0] = make_uint4(out32[0], out32[1], out32[2], out32[3]);
              dst128[1] = make_uint4(out32[4], out32[5], out32[6], out32[7]);
              dst128[2] = make_uint4(out32[8], out32[9], out32[10], out32[11]);
              dst128[3] = make_uint4(out32[12], out32[13], out32[14], out32[15]);
            }
          }
        }
      }
    }
  }

  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" ::"r"(tmem_base));
  }
}

inline void
run(tvm::ffi::TensorView q,
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView v,
    tvm::ffi::TensorView gate,
    bool has_gate,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView cu_q,
    tvm::ffi::TensorView cu_k,
    tvm::ffi::TensorView kv_lens,
    tvm::ffi::TensorView union_packed,
    tvm::ffi::TensorView union_counts,
    double scale,
    int64_t max_q,
    int64_t max_kv) {
  using host::RuntimeCheck;
  const int64_t rows = q.size(0);
  if (rows == 0 || max_q <= 0 || max_kv <= 0) return;
  const int32_t num_seqs = static_cast<int32_t>(cu_q.size(0) - 1);
  const int32_t max_groups = static_cast<int32_t>((max_q + kGQ - 1) / kGQ);
  const int32_t topk = static_cast<int32_t>(indices.size(1));
  const int32_t num_blocks = static_cast<int32_t>((max_kv + 3) / 4);
  const int32_t max_union_blocks = static_cast<int32_t>(union_packed.size(2));
  const int32_t smem_blocks = std::min<int32_t>(num_blocks, kUnionChunkBlocks);

  RuntimeCheck(num_seqs > 0 && num_seqs <= 65535 / kKvHeads, "Unsupported batch size");
  RuntimeCheck(max_kv <= 262144, "max_kv exceeds packed block16 range");

  const size_t union_smem = static_cast<size_t>((smem_blocks + 1) / 2) * sizeof(uint32_t);
  cudaFuncSetAttribute(build_block4_union_gq16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, union_smem);
  host::LaunchKernel(
      dim3(static_cast<unsigned>(max_groups), static_cast<unsigned>(num_seqs)), dim3(256), q.device(), union_smem)
      .enable_pdl(false)(
          build_block4_union_gq16_kernel,
          static_cast<const int32_t*>(indices.data_ptr()),
          static_cast<const int32_t*>(cu_q.data_ptr()),
          static_cast<const int32_t*>(kv_lens.data_ptr()),
          reinterpret_cast<uint32_t*>(union_packed.data_ptr()),
          static_cast<int32_t*>(union_counts.data_ptr()),
          topk,
          max_groups,
          max_union_blocks,
          smem_blocks);

  constexpr size_t kAttnSmem = sizeof(SmemStorage);
  static bool smem_configured = false;
  if (!smem_configured) {
    cudaFuncSetAttribute(tcgen05_gq16_prefill_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kAttnSmem);
    smem_configured = true;
  }

  const Params params{
      .q = static_cast<const __nv_bfloat16*>(q.data_ptr()),
      .k = static_cast<const uint8_t*>(k.data_ptr()),
      .v = static_cast<const uint8_t*>(v.data_ptr()),
      .gate = has_gate ? static_cast<const __nv_bfloat16*>(gate.data_ptr()) : nullptr,
      .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
      .union_packed = reinterpret_cast<const uint32_t*>(union_packed.data_ptr()),
      .union_counts = static_cast<const int32_t*>(union_counts.data_ptr()),
      .cu_q = static_cast<const int32_t*>(cu_q.data_ptr()),
      .cu_k = static_cast<const int32_t*>(cu_k.data_ptr()),
      .kv_lens = static_cast<const int32_t*>(kv_lens.data_ptr()),
      .gate_stride_row = has_gate ? gate.stride(0) : 0,
      .gate_stride_head = has_gate ? gate.stride(1) : 0,
      .scale = static_cast<float>(scale),
      .max_groups = max_groups,
      .max_union_blocks = max_union_blocks,
  };
  host::LaunchKernel(
      dim3(static_cast<unsigned>(max_groups), static_cast<unsigned>(num_seqs * kKvHeads)),
      dim3(256),
      q.device(),
      kAttnSmem)
      .enable_pdl(false)(tcgen05_gq16_prefill_kernel, params);
}

}  // namespace sglang::qsa_tcgen05_prefill_sm100
